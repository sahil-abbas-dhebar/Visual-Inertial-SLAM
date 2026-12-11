"""Synthetic room with exact ground truth for the five handout experiments.

The simulator produces exactly the inputs the real pipeline consumes:
  * IMU at 400 Hz: gyroscope (bias + white noise), gravity-removed linear
    acceleration (bias + white + slowly varying error, mimicking Android fusion
    lag) and the gravity-direction channel;
  * marker detections: true corners projected with the real camera intrinsics
    (478x850, f = 734 px) + pixel noise, visibility (FOV, range, viewing angle),
    random detection drop-outs, then solved with the SAME IPPE PnP routine;
  * VO edges: true relative rotation + noise, occasional translation directions.
Everything then runs through the SAME estimator as the real data.

Experiments (see run_benchmark):
  E1 simple path       L-shaped walk along two walls, dense markers
  E2 marker loss       long segment facing a marker-free wall (~7 s)
  E3 closed loop       full loop around the room, start markers re-observed
  E4 repeat run        new walk relocalised against the E3 map (fixed map)
  E5 difficult         2 px noise, 50 % detection drop-out, 4 sparse markers,
                       1.6x faster motion
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from .aruco_frontend import marker_object_points, solve_marker_pose
from .dataio import ImuData
from .estimator import Options, Session, forward_filter, solve
from .evaluation import map_metrics, traj_metrics
from .geometry import exp_so3, inv_T, log_so3, make_T
from .imu import dead_reckon, preintegrate
from .relocalize import relocalize_session
from .vo_frontend import VOEdge

K_SIM = np.array([[733.3, 0, 239.0], [0, 734.8, 412.2], [0, 0, 1.0]])
DIST_SIM = np.zeros(5)
W_IMG, H_IMG = 478, 850
R_B_C = np.diag([1.0, -1.0, -1.0])
ROOM = (6.0, 4.0)  # x, y extents (m)
G = 9.81


def wall_marker(x, y, yaw_normal_deg, z=1.4):
    """Marker on a wall; its z axis (normal) points into the room at the given yaw."""
    n = np.array([np.cos(np.radians(yaw_normal_deg)), np.sin(np.radians(yaw_normal_deg)), 0.0])
    up = np.array([0, 0, 1.0])
    xa = np.cross(up, n)
    return make_T(np.column_stack([xa, up, n]), [x, y, z])


def room_markers(sparse=False):
    Wd, Hd = ROOM
    m = {
        0: wall_marker(2.0, 0.0, 90), 1: wall_marker(4.0, 0.0, 90),        # south wall (y=0)
        2: wall_marker(Wd, 1.3, 180), 3: wall_marker(Wd, 2.8, 180),        # east wall
        4: wall_marker(4.2, Hd, -90), 5: wall_marker(1.8, Hd, -90),        # north wall
        6: wall_marker(0.0, 2.7, 0), 7: wall_marker(0.0, 1.2, 0),          # west wall
    }
    if sparse:
        m = {i: m[i] for i in (0, 2, 4, 6)}
    return m


def camera_R(yaw, pitch=0.0, roll=0.0):
    """Camera looking horizontally at heading yaw (optical axis z_C), image y down."""
    zc = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    up = np.array([0, 0, 1.0])
    xc = np.cross(zc, up)
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R = np.column_stack([xc, yc, zc])
    return R @ exp_so3(np.array([0, 0, roll]))


def make_path(kind, speed=1.0, seed=0):
    """Waypoints (t, x, y, z, yaw_deg) -> smooth spline trajectory.
    The person looks at the nearest wall while walking around the room."""
    Wd, Hd = ROOM
    if kind == "L":
        pts = [(1.3, 1.1, -90), (3.0, 1.0, -90), (4.6, 1.1, -60), (4.9, 1.6, -10), (4.9, 2.9, 0)]
    elif kind == "loss":
        # walk along the south wall, then turn to face the north-west corner area
        # (markers 4-7 removed for this experiment => long marker-free segment)
        pts = [(2.0, 1.0, -90), (3.6, 1.0, -90), (4.7, 1.4, -20), (4.6, 2.6, 80), (3.4, 2.9, 110),
               (2.2, 2.8, 140), (1.4, 2.0, 200), (1.6, 1.1, 250), (2.2, 1.0, 270)]
    elif kind == "loop":
        pts = [(2.0, 1.0, -90), (4.0, 1.0, -90), (4.8, 1.4, -30), (4.9, 2.6, 0), (4.2, 3.0, 90),
               (1.8, 3.0, 90), (1.1, 2.6, 180), (1.1, 1.3, 180), (1.6, 0.95, 250), (2.1, 1.0, 270)]
    elif kind == "repeat":
        pts = [(4.5, 2.2, 0), (4.6, 1.3, -20), (3.9, 0.9, -90), (2.2, 1.0, -100), (1.2, 1.4, -170),
               (1.2, 2.6, -180), (2.0, 3.0, -270), (3.6, 3.0, -270)]
    else:
        raise ValueError(kind)
    pts = np.array(pts, float)
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    turn = np.abs(np.diff(pts[:, 2]))
    dur = (seg / 0.45 + turn / 40.0 + 0.6) / speed   # walking 0.45 m/s, turning 40 deg/s
    tk = np.concatenate([[0], np.cumsum(dur)]) + 1.0
    tk = np.concatenate([[0.0], tk, [tk[-1] + 1.0]])
    pts = np.vstack([pts[:1], pts, pts[-1:]])
    rng = np.random.default_rng(seed)
    z = 1.35 + 0.02 * rng.standard_normal(len(pts))
    sx = CubicSpline(tk, pts[:, 0], bc_type="clamped")
    sy = CubicSpline(tk, pts[:, 1], bc_type="clamped")
    sz = CubicSpline(tk, z, bc_type="clamped")
    syaw = CubicSpline(tk, np.radians(pts[:, 2]), bc_type="clamped")
    T = tk[-1]
    ph = rng.uniform(0, 6, 4)

    def pose(t):
        t = np.asarray(t, float)
        p = np.stack([sx(t), sy(t), sz(t) + 0.015 * np.sin(2 * np.pi * 1.8 * t + ph[0])], -1)
        yaw = syaw(t) + np.radians(2.0) * np.sin(2 * np.pi * 0.7 * t + ph[1])
        pitch = np.radians(-4 + 3 * np.sin(2 * np.pi * 0.4 * t + ph[2]))
        roll = np.radians(2 * np.sin(2 * np.pi * 0.5 * t + ph[3]))
        return p, yaw, pitch, roll

    return pose, T


def simulate(kind="loop", seed=0, speed=1.0, px_noise=0.5, p_detect=0.97, sparse=False, remove_ids=(),
             imu_rate=400.0, kf_rate=10.0, gyro_bias=(0.002, -0.003, 0.001), acc_bias=(0.03, -0.02, 0.04)):
    rng = np.random.default_rng(seed + 1000)
    pose, T = make_path(kind, speed, seed)
    markers = {i: M for i, M in room_markers(sparse).items() if i not in remove_ids}
    # --- IMU
    t = np.arange(0, T, 1 / imu_rate)
    h = 1e-3
    p, yaw, pit, rol = pose(t)
    R_WC = np.array([camera_R(a, b, c) for a, b, c in zip(yaw, pit, rol)])
    R_WB = R_WC @ R_B_C.T
    pp, yp, pip, rp = pose(t + h)
    pm, ym, pim, rm = pose(t - h)
    R_WBp = np.array([camera_R(a, b, c) for a, b, c in zip(yp, pip, rp)]) @ R_B_C.T
    w_B = log_so3(np.einsum("nji,njk->nik", R_WB, R_WBp)) / h
    a_W = (pp - 2 * p + pm) / (h * h)
    lin_B = np.einsum("nji,nj->ni", R_WB, a_W)
    g_B = np.einsum("nji,j->ni", R_WB, np.array([0, 0, G]))
    # colored error of the phone's gravity-removal filter: AR(1), tau = 1 s, stationary std 0.05 m/s^2
    a1 = np.exp(-1 / (imu_rate * 1.0))
    slow = np.zeros((len(t), 3))
    e = rng.normal(0, 0.05 * np.sqrt(1 - a1 * a1), (len(t), 3))
    for i in range(1, len(t)):
        slow[i] = a1 * slow[i - 1] + e[i]
    gyro = w_B + np.array(gyro_bias) + rng.normal(0, 0.008, w_B.shape)
    linacc = lin_B + np.array(acc_bias) + slow + rng.normal(0, 0.06, lin_B.shape)
    acc = linacc + g_B + rng.normal(0, 0.03, lin_B.shape)
    imu = ImuData(t=t, gyro=gyro, acc=acc, linacc=linacc, source="simulated")
    # --- keyframes, detections
    kf_t = np.arange(0.05, T - 0.05, 1 / kf_rate)
    pk, yk, pik, rk = pose(kf_t)
    R_k = np.array([camera_R(a, b, c) for a, b, c in zip(yk, pik, rk)])
    obj = marker_object_points(0.16)
    obs = []
    n_vis = n_det = 0
    for k in range(len(kf_t)):
        T_WC = make_T(R_k[k], pk[k])
        ang_rate = np.linalg.norm(log_so3(R_k[k].T @ R_k[min(k + 1, len(kf_t) - 1)])) * kf_rate
        for i, M in markers.items():
            T_CM = inv_T(T_WC) @ M
            if T_CM[2, 3] < 0.2 or T_CM[2, 3] > 3.5:
                continue
            view = -(T_CM[:3, :3] @ np.array([0, 0, 1.0]))  # marker normal in camera, flipped
            cosang = view @ (T_CM[:3, 3] / np.linalg.norm(T_CM[:3, 3]))
            if cosang < np.cos(np.radians(65)):
                continue
            rv, _ = cv2.Rodrigues(T_CM[:3, :3])
            uv, _ = cv2.projectPoints(obj, rv, T_CM[:3, 3], K_SIM, DIST_SIM)
            uv = uv.reshape(4, 2)
            if (uv[:, 0] < 5).any() or (uv[:, 0] > W_IMG - 5).any() or (uv[:, 1] < 5).any() or (uv[:, 1] > H_IMG - 5).any():
                continue
            side = np.mean(np.linalg.norm(uv - np.roll(uv, 1, 0), axis=1))
            if side < 18:
                continue
            n_vis += 1
            blur = 1.0 + 1.5 * ang_rate  # motion blur lowers detectability / accuracy
            if rng.random() > p_detect / (1 + 0.5 * max(ang_rate - 0.8, 0)):
                continue
            uvn = uv + rng.normal(0, px_noise * blur, uv.shape)
            sol = solve_marker_pose(uvn, K_SIM, DIST_SIM, 0.16)
            if sol is None:
                continue
            rvec, tvec, err, amb = sol
            n_det += 1
            obs.append(dict(k=k, id=i, R=exp_so3(rvec), t=tvec, amb=amb, corners=uvn, frame=k))
    # --- VO edges
    vo = []
    for k in range(len(kf_t) - 1):
        Rrel = R_k[k].T @ R_k[k + 1]
        Rm = Rrel @ exp_so3(rng.normal(0, np.radians(0.4), 3))
        c = R_k[k].T @ (pk[k + 1] - pk[k])
        dv = np.linalg.norm(c) > 0.03 and rng.random() < 0.3
        u = c / max(np.linalg.norm(c), 1e-9)
        u = exp_so3(rng.normal(0, np.radians(5), 3)) @ u
        vo.append(VOEdge(k, k + 1, kf_t[k], kf_t[k + 1], Rm, u if dv else np.zeros(3), True, bool(dv), 100, 80, 1.0))
    pre = preintegrate(imu, kf_t, 0.0)
    sess = Session(kf_t=kf_t, kf_frame=np.arange(len(kf_t)), pre=pre, R_B_C=R_B_C, obs=obs, vo=vo,
                   K=K_SIM, dist=DIST_SIM, marker_length=0.16, name=f"sim_{kind}")
    gt = {"p": pk, "R": R_k, "markers": markers, "t": kf_t,
          "detection_rate": n_det / max(n_vis, 1), "visible": n_vis, "detected": n_det}
    return sess, gt


def to_gt_frame(sol_map, anchor, gt_markers):
    """Estimated W is defined by the anchor marker (+gravity); map it onto the GT
    world using the anchor's true pose (yaw from marker, which is exact here)."""
    return gt_markers[anchor] @ inv_T(sol_map[anchor])


def run_methods(sess, gt, methods=("imu_only", "vio_no_markers", "filter", "vislam"), opt=None, fixed_map=None):
    opt = opt or Options()
    res = {}
    timing = {}
    if fixed_map is not None:
        opt = replace(opt, fixed_map=fixed_map)
    t0 = time.time()
    ff = forward_filter(sess, opt)
    timing["filter"] = time.time() - t0
    anchor = ff["anchor"]
    A = np.eye(4) if fixed_map is not None else to_gt_frame(ff["map"], anchor, gt["markers"])

    def tf(R, p):
        return A[:3, :3][None] @ R, p @ A[:3, :3].T + A[:3, 3]

    k0 = ff["first_k"]
    sl = slice(k0, None)
    if "filter" in methods:
        R, p = tf(ff["R"], ff["p"])
        res["filter"] = (R, p, {i: A @ T for i, T in ff["map"].items()})
    if "vislam" in methods:
        t0 = time.time()
        s = solve(sess, opt, init=ff)
        timing["vislam"] = time.time() - t0
        R, p = tf(s["R"], s["p"])
        res["vislam"] = (R, p, {i: A @ T for i, T in s["map"].items()})
    if "vio_no_markers" in methods and fixed_map is None:
        s = solve(sess, replace(opt, use_markers="init"))
        R, p = tf(s["R"], s["p"])
        res["vio_no_markers"] = (R, p, None)
    if "imu_only" in methods:
        v0 = ff["v"][min(k0 + 4, len(ff["v"]) - 1)]
        Rr, pr, _ = dead_reckon(sess.pre, sess.R_B_C, ff["R"][k0], ff["p"][k0], v0, k0)
        Rr = np.concatenate([np.repeat(Rr[:1], k0, 0), Rr])
        pr = np.concatenate([np.repeat(pr[:1], k0, 0), pr])
        R, p = tf(Rr, pr)
        res["imu_only"] = (R, p, None)
    out = {}
    from .geometry import align_yaw_translation
    for name, (R, p, mp) in list(res.items()):
        unal = traj_metrics(p[sl], gt["p"][sl])
        # standard VIO ATE protocol: 4-DoF (yaw + translation) alignment, no scale
        Ra, ta = align_yaw_translation(p[sl], gt["p"][sl])
        Aal = make_T(Ra, ta)
        R, p = Ra[None] @ R, p @ Ra.T + ta
        mp = None if mp is None else {i: Aal @ T for i, T in mp.items()}
        res[name] = (R, p, mp)
        m = traj_metrics(p[sl], gt["p"][sl], R[sl], gt["R"][sl], t=gt["t"][sl])
        m["ate_unaligned_rmse_m"] = unal["ate_rmse_m"]
        m["endpoint_drift_unaligned_m"] = unal["endpoint_drift_m"]
        if mp is not None:
            m.update(map_metrics(mp, gt["markers"]))
            m.pop("per_marker", None)
        out[name] = m
    traj = {name: res[name][1] for name in res}
    maps = {name: res[name][2] for name in res if res[name][2] is not None}
    return out, traj, maps, timing, k0


def run_benchmark(out_dir, seeds=(0, 1, 2, 3, 4), log=print):
    from . import plots

    out_dir = Path(out_dir)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    allres = {}
    examples = {}

    def agg(rows):
        keys = sorted({k for r in rows for k in r if isinstance(r[k], (int, float))})
        return {k: {"mean": float(np.mean([r[k] for r in rows if k in r and r[k] is not None])),
                    "std": float(np.std([r[k] for r in rows if k in r and r[k] is not None]))} for k in keys}

    # E1, E2, E5 ---------------------------------------------------------
    configs = {
        "E1_simple": dict(kind="L"),
        "E2_marker_loss": dict(kind="loss", remove_ids=(4, 5, 6, 7)),
        "E5_difficult": dict(kind="loop", px_noise=2.0, p_detect=0.5, sparse=True, speed=1.6),
    }
    for ename, cfg in configs.items():
        log(f"  {ename}")
        per = {}
        det = []
        for sd in seeds:
            sess, gt = simulate(seed=sd, **cfg)
            det.append(gt["detection_rate"])
            try:
                m, traj, maps, timing, k0 = run_methods(sess, gt)
            except Exception as exc:  # failure counts for the failure-rate metric
                per.setdefault("_failures", []).append(str(exc))
                continue
            for k, v in m.items():
                per.setdefault(k, []).append(v)
            if sd == seeds[0]:
                examples[ename] = (traj, maps, gt, k0)
                if ename == "E2_marker_loss":
                    # error growth during the marker-free segment
                    vis = np.zeros(len(gt["t"]), bool)
                    for o in sess.obs:
                        vis[o["k"]] = True
                    allres.setdefault("E2_error_vs_time", {})
                    for name, p in traj.items():
                        allres["E2_error_vs_time"][name] = np.linalg.norm(p - gt["p"], axis=1).tolist()
                    allres["E2_error_vs_time"]["t"] = gt["t"].tolist()
                    allres["E2_error_vs_time"]["marker_visible"] = vis.tolist()
        allres[ename] = {"methods": {k: agg(v) for k, v in per.items() if not k.startswith("_")},
                         "failures": len(per.get("_failures", [])), "runs": len(seeds),
                         "detection_rate": {"mean": float(np.mean(det)), "std": float(np.std(det))}}
        if ename == "E2_marker_loss":
            # marker-free duration
            sess, gt = simulate(seed=seeds[0], **cfg)
            ks = sorted({o["k"] for o in sess.obs})
            gaps = np.diff(gt["t"][ks]) if ks else [0]
            allres[ename]["longest_marker_free_s"] = float(np.max(gaps))

    # E3 closed loop + E4 repeat run ---------------------------------------
    log("  E3_closed_loop / E4_repeat_run")
    per3, per3o, per4, per4s = {}, {}, {}, {}
    reloc = []
    for sd in seeds:
        sess, gt = simulate(kind="loop", seed=sd)
        m, traj, maps, timing, k0 = run_methods(sess, gt)
        for k, v in m.items():
            per3.setdefault(k, []).append(v)
        # open loop: drop the re-observations of the start markers in the final 25 % of the run
        tcut = gt["t"][int(0.75 * len(gt["t"]))]
        first_ids = {o["id"] for o in sess.obs if gt["t"][o["k"]] < 6}
        sess_o = replace(sess, obs=[o for o in sess.obs if not (o["id"] in first_ids and gt["t"][o["k"]] > tcut)])
        mo, trajo, mapso, _, _ = run_methods(sess_o, gt, methods=("vislam",))
        # loop-closure residual: at each re-observation of a start marker, the gap between the camera
        # position of the trajectory and the position implied by that marker's map pose + the PnP
        # measurement. Open loop = before closure, full = after closure.
        def lc_res(traj_p, mp):
            r = []
            for o in sess.obs:
                if o["id"] in first_ids and gt["t"][o["k"]] > tcut and o["id"] in mp:
                    Tm = mp[o["id"]] @ inv_T(make_T(o["R"], o["t"]))
                    r.append(np.linalg.norm(traj_p[o["k"]] - Tm[:3, 3]))
            return float(np.sqrt(np.mean(np.square(r)))) if r else None
        mo["vislam"]["loop_closure_residual_m"] = lc_res(trajo["vislam"], mapso["vislam"])
        m["vislam"]["loop_closure_residual_m"] = lc_res(traj["vislam"], maps["vislam"])
        per3["vislam"][-1]["loop_closure_residual_m"] = m["vislam"]["loop_closure_residual_m"]
        per3o.setdefault("vislam_open_loop", []).append(mo["vislam"])
        if sd == seeds[0]:
            examples["E3_closed_loop"] = (traj, maps, gt, k0)
            examples["E3_open_loop"] = (trajo, mapso, gt, k0)
        # E4: relocalise a different walk against the E3 map (map expressed in GT frame for evaluation)
        saved_map = maps["vislam"]
        sess4, gt4 = simulate(kind="repeat", seed=sd + 50, gyro_bias=(-0.002, 0.002, 0.0), acc_bias=(-0.02, 0.03, 0.0))
        rows, rst = relocalize_session(sess4, saved_map)
        reloc.append(rst)
        single = [np.linalg.norm(r["T"][:3, 3] - gt4["p"][k]) for k, r in enumerate(rows) if r is not None]
        m4, traj4, maps4, _, k04 = run_methods(sess4, gt4, methods=("filter", "vislam"), fixed_map=saved_map)
        m4["single_frame_relocalization"] = {"ate_rmse_m": float(np.sqrt(np.mean(np.square(single)))),
                                             "ate_max_m": float(np.max(single))}
        for k, v in m4.items():
            per4.setdefault(k, []).append(v)
        if sd == seeds[0]:
            examples["E4_repeat_run"] = (traj4, {"vislam": saved_map}, gt4, k04)
    allres["E3_closed_loop"] = {"methods": {k: agg(v) for k, v in per3.items()},
                                "open_loop_ablation": {k: agg(v) for k, v in per3o.items()}, "runs": len(seeds)}
    allres["E4_repeat_run"] = {"methods": {k: agg(v) for k, v in per4.items()}, "runs": len(seeds),
                               "time_to_first_relocalization_s": agg([{"v": r["time_to_first_relocalization_s"]} for r in reloc])["v"],
                               "fraction_keyframes_with_marker_fix": agg([{"v": r["fraction_localized"]} for r in reloc])["v"]}

    # figures --------------------------------------------------------------
    for ename, (traj, maps, gt, k0) in examples.items():
        mp = maps.get("vislam") if maps else None
        show = [n for n in ["imu_only", "vio_no_markers", "filter", "vislam"] if n in traj]
        plots.floorplan(out_dir / "plots" / f"{ename}.png", traj, mp if mp else gt["markers"], None,
                        title=f"Simulation {ename.replace('_', ' ')} (seed 0)", gt=gt["p"], gt_map=gt["markers"], show=show)
    if "E2_error_vs_time" in allres:
        e = allres["E2_error_vs_time"]
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3.4), dpi=130)
        plots._style(ax)
        t = np.array(e["t"])
        vis = np.array(e["marker_visible"])
        for k in range(len(t) - 1):
            if not vis[k]:
                ax.axvspan(t[k], t[k + 1], color="#f47230", alpha=0.10, lw=0)
        for name in ["imu_only", "vio_no_markers", "filter", "vislam"]:
            if name in e:
                ax.plot(t, e[name], color=plots.PAL[name], lw=2 if name == "vislam" else 1.3, label=plots.LABEL[name])
        ax.set_ylim(0, 1.5)
        ax.set_xlabel("time [s]  (shaded = no marker detected)")
        ax.set_ylabel("position error [m]")
        ax.set_title("E2 marker-loss: error growth and recovery (simulation, seed 0)", fontsize=10, loc="left")
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(out_dir / "plots" / "E2_error_vs_time.png")
        plt.close(fig)
    (out_dir / "benchmark.json").write_text(json.dumps(allres, indent=1, default=float))
    return allres
