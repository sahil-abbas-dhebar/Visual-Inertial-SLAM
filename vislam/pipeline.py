"""End-to-end processing of one dataset.

    python -m vislam.pipeline --dataset datasets/my_session
    python -m vislam.pipeline --dataset datasets/repeat_session --relocalize-map results/my_session/map.json

Stages: intrinsics -> ArUco/PnP -> VO -> camera-IMU calibration -> IMU
preintegration -> VI-SLAM (batch) + baselines -> map persistence ->
evaluation -> figures -> results.json (consumed by the web app).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from . import plots
from .aruco_frontend import process_video
from .calibration import (R_B_C_ANDROID_REAR_PORTRAIT, estimate_R_B_C, estimate_time_offset_signed,
                          load_intrinsics)
from .dataio import PROJECT_ROOT, load_dataset
from .estimator import Options, Session, forward_filter, marker_covariances, solve
from .evaluation import (marker_intervals, outage_experiment, path_length, reprojection_rmse,
                         structural_consistency, summarize_outage)
from .geometry import exp_so3, inv_T, log_so3, make_T
from .imu import dead_reckon, preintegrate
from .mapio import build_map, load_map, save_map
from .relocalize import relocalize_session
from .vo_frontend import run_vo


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def yaw_of_camera(R):
    """Heading of the camera optical axis (z_C) in the horizontal plane, degrees."""
    z = R[:, :, 2]
    return np.degrees(np.arctan2(z[:, 1], z[:, 0]))


def build_session(ds, out, log=print, stride=3, annotate=True):
    cap = cv2.VideoCapture(str(ds.video_path))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    K, dist, kinfo = load_intrinsics(ds.calibration_path, w, h)
    log(f"[1/6] ArUco detection + PnP on {ds.video_path.name} ({w}x{h})")
    obs, frame_t, astats = process_video(ds.video_path, K, dist, ds.marker_length, ds.map_id, ds.dictionary,
                                         annotated_path=(out / "annotated.mp4") if annotate else None,
                                         max_time=ds.max_time_s)
    log(f"      {astats['observations']} observations in {astats['frames_with_detection']}/{astats['frames']} frames, "
        f"median reprojection {astats['median_reproj_px']:.2f}px")
    with open(out / "observations.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "t_cam_s", "map_id", "printed_id", "rvec_x", "rvec_y", "rvec_z", "tvec_x", "tvec_y",
                     "tvec_z", "distance_m", "reproj_px", "ambiguity", "side_px"])
        for o in obs:
            wr.writerow([o.frame, f"{o.t:.4f}", o.map_id, o.printed_id, *np.round(o.rvec, 6), *np.round(o.tvec, 6),
                         round(float(np.linalg.norm(o.tvec)), 4), round(o.reproj_px, 4), round(o.ambiguity, 4),
                         round(o.side_px, 2)])
    log("[2/6] Visual odometry (KLT tracks, rotation / essential-matrix models)")
    edges, kf_frame, kf_t, vstats = run_vo(ds.video_path, K, dist, stride=stride, max_time=ds.max_time_s)
    log(f"      {vstats['keyframes']} keyframes @ {vstats['keyframe_rate_hz']:.1f} Hz, rotation-valid edges "
        f"{vstats['rotation_valid_edges']}/{vstats['edges']}, direction-valid {vstats['direction_valid_edges']}")
    with open(out / "vo_edges.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["k0", "k1", "t0", "t1", "rot_x", "rot_y", "rot_z", "dir_x", "dir_y", "dir_z", "rot_valid",
                     "dir_valid", "tracks", "inliers", "parallax_deg"])
        for e in edges:
            wr.writerow([e.k0, e.k1, f"{e.t0:.4f}", f"{e.t1:.4f}", *np.round(log_so3(e.R), 6), *np.round(e.tdir, 5),
                         int(e.rot_valid), int(e.dir_valid), e.tracks, e.inliers, round(e.parallax_deg, 3)])
    fr2k = {int(f): k for k, f in enumerate(kf_frame)}
    sobs = [dict(k=fr2k[o.frame], id=o.map_id, R=exp_so3(o.rvec), t=o.tvec.copy(), amb=o.ambiguity,
                 corners=o.corners, frame=o.frame) for o in obs if o.frame in fr2k]

    # --- camera-IMU calibration
    calib = {"intrinsics": kinfo, "K": K.tolist(), "dist": dist.tolist()}
    pre = None
    R_B_C = R_B_C_ANDROID_REAR_PORTRAIT.copy()
    offset = 0.0
    if ds.imu is not None:
        log("[3/6] Camera-IMU calibration (time offset, rotation check)")
        cimu = ds.manifest.get("camera_imu", {})
        good = [e for e in edges if e.rot_valid]
        tm = np.array([(e.t0 + e.t1) / 2 for e in good])
        wc = np.array([log_so3(e.R) / (e.t1 - e.t0) for e in good])
        d, corr, cinfo = estimate_time_offset_signed(ds.imu.t, ds.imu.gyro, tm, wc, R_B_C)
        offset = d if cimu.get("time_offset_s", "auto") == "auto" else float(cimu["time_offset_s"])
        R_est, rinfo = estimate_R_B_C(ds.imu.t, ds.imu.gyro, np.zeros(3), offset,
                                      np.array([e.t0 for e in good]), np.array([e.t1 for e in good]),
                                      np.array([e.R for e in good]))
        # residual of the nominal rotation on the same edges
        calib.update({
            "time_offset_s": offset, "time_offset_corr": corr, "time_offset_estimated_s": d,
            "time_offset_half_split_s": cinfo["half_split_offsets_s"], "time_offset_edges": cinfo["edges_used"],
            "R_B_C_used": R_B_C.tolist(), "R_B_C_source": "Android rear camera, portrait (nominal)",
            "R_B_C_data_estimate": R_est.tolist(), "R_B_C_estimate_info": rinfo,
            "imu_rate_hz": ds.imu.rate_hz, "imu_source": ds.imu.source,
            "t_B_C_m": [0.0, 0.0, 0.0],
            "note": "Lever arm between camera and IMU (a few cm inside the phone) is neglected.",
        })
        plots.sync_plot(out / "plots" / "time_offset.png", np.array(cinfo["offsets"]), np.array(cinfo["corr"]), d)
        log(f"      time offset d = {offset*1000:.0f} ms (corr {corr:.2f}; half-split {cinfo['half_split_offsets_s']}), "
            f"R_B_C data-fit deviates {rinfo['deviation_from_nominal_deg']:.1f} deg from nominal")
        pre = preintegrate(ds.imu, kf_t, offset)
    sess = Session(kf_t=kf_t, kf_frame=kf_frame, pre=pre, R_B_C=R_B_C, obs=sobs, vo=edges, K=K, dist=dist,
                   marker_length=ds.marker_length, name=ds.name)
    if ds.imu is not None and ds.manifest.get("camera_imu", {}).get("time_offset_s", "auto") == "auto" and \
            len({o["id"] for o in sobs}) >= 1:
        # joint-cost refinement: the offset that makes IMU, gyro and marker factors most consistent
        log("      refining time offset by minimising the joint VI-SLAM cost ...")
        grid = list(np.arange(-0.30, 0.201, 0.05))
        costs = {}

        def jc(dd):
            if round(dd, 3) not in costs:
                s2 = replace(sess, pre=preintegrate(ds.imu, kf_t, dd))
                costs[round(dd, 3)] = solve(s2, Options(max_iter=25))["cost"]
            return costs[round(dd, 3)]
        best = min(grid, key=jc)
        fine = list(np.arange(best - 0.04, best + 0.041, 0.01))
        best = min(fine, key=jc)
        offset = float(best)
        cs = sorted(costs.items())
        calib["time_offset_s"] = offset
        calib["time_offset_method"] = "argmin of joint batch cost over a grid (coarse 50 ms, fine 10 ms)"
        calib["time_offset_cost_curve"] = cs
        plots.cost_curve(out / "plots" / "time_offset_cost.png", [c[0] for c in cs], [c[1] for c in cs], offset)
        log(f"      joint-cost time offset d = {offset*1000:.0f} ms")
        sess = replace(sess, pre=preintegrate(ds.imu, kf_t, offset))
    return sess, {"aruco": astats, "vo": vstats, "calibration": calib, "frame_times": frame_t}


def ref_errors(sess, R, p, map_ref):
    """Position/heading error vs the marker-anchored reference pose at every
    observation keyframe (reference = T_W_M(reference map) * (T_C_M)^-1)."""
    e_p, e_r, ts = [], [], []
    for o in sess.obs:
        if o["id"] not in map_ref:
            continue
        T = map_ref[o["id"]] @ inv_T(make_T(o["R"], o["t"]))
        e_p.append(np.linalg.norm(p[o["k"]] - T[:3, 3]))
        e_r.append(np.degrees(np.linalg.norm(log_so3(T[:3, :3].T @ R[o["k"]]))))
        ts.append(sess.kf_t[o["k"]])
    e_p, e_r = np.array(e_p), np.array(e_r)
    last = int(np.argmax(ts))
    return {"pos_rmse_m": float(np.sqrt(np.mean(e_p ** 2))), "pos_max_m": float(e_p.max()),
            "pos_final_m": float(e_p[last]), "rot_rmse_deg": float(np.sqrt(np.mean(e_r ** 2))),
            "rot_final_deg": float(e_r[last])}


def run(dataset, out_dir=None, opt=None, outage=True, log=print, relocalize_map=None, annotate=True):
    t_all = time.time()
    ds = load_dataset(dataset)
    out = Path(out_dir) if out_dir else PROJECT_ROOT / "results" / ds.name
    (out / "plots").mkdir(parents=True, exist_ok=True)
    opt = opt or Options()
    sess, info = build_session(ds, out, log, annotate=annotate)
    res = {"dataset": ds.name, "title": ds.manifest.get("title", ds.name), "manifest": ds.manifest,
           "frontend": {"aruco": info["aruco"], "vo": info["vo"]}, "calibration": info["calibration"]}
    traj, metrics = {}, {}

    fixed_map = None
    if relocalize_map:
        m, fixed_map = load_map(relocalize_map)
        res["relocalization_map"] = str(relocalize_map)
        rows, rstats = relocalize_session(sess, fixed_map)
        res["relocalization"] = rstats
        log(f"[4/6] Relocalisation against saved map: {rstats['localized_keyframes']}/{rstats['keyframes']} "
            f"keyframes, first fix after {rstats['time_to_first_relocalization_s']} s")
        opt = replace(opt, fixed_map=fixed_map)

    if sess.pre is None:
        log("      no IMU in this dataset: visual-only mode (VO rotation + constant-velocity prior)")
        opt = replace(opt, use_vo_rot=True, cv_prior=True, use_tilt=False)
    log("[4/6] VI-SLAM batch optimisation + baselines")
    ff = forward_filter(sess, opt)
    sol = solve(sess, opt, init=ff)
    log(f"      converged={sol['success']} ({sol['message']}), {sol['iterations']} LM iterations, "
        f"{sol['runtime_s']:.2f} s, {sol['n_params']} parameters, {sol['n_residuals']} residuals")
    covs, pos_cov = marker_covariances(sol) if sol["free_ids"] else ({}, {})
    map_T = sol["map"]
    traj["vislam"] = sol["p"]
    traj["filter"] = ff["p"]
    variants = {"vislam": sol, "filter": {"R": ff["R"], "p": ff["p"], "map": ff["map"]}}
    if sess.pre is not None and not fixed_map:
        s_vio = solve(sess, replace(opt, use_markers="init"))
        traj["vio_no_markers"] = s_vio["p"]
        variants["vio_no_markers"] = s_vio
        k0 = ff["first_k"]
        Rr, pr, vr = dead_reckon(sess.pre, sess.R_B_C, ff["R"][k0], ff["p"][k0], ff["v"][min(k0 + 4, len(ff["v"]) - 1)], k0)
        pad = k0
        Rr = np.concatenate([np.repeat(Rr[:1], pad, 0), Rr])
        pr = np.concatenate([np.repeat(pr[:1], pad, 0), pr])
        traj["imu_only"] = pr
        variants["imu_only"] = {"R": Rr, "p": pr}
        vis = replace(sess, pre=None)
        s_vis = solve(vis, replace(opt, use_imu=False, use_vo_rot=True, use_tilt=False, cv_prior=True))
        # express the visual-only solution in the same world frame (align at the anchor marker)
        a = s_vis["anchor"]
        A = map_T[a] @ inv_T(s_vis["map"][a])
        s_vis["p"] = s_vis["p"] @ A[:3, :3].T + A[:3, 3]
        s_vis["R"] = A[:3, :3][None] @ s_vis["R"]
        s_vis["map"] = {i: A @ T for i, T in s_vis["map"].items()}
        traj["visual_only"] = s_vis["p"]
        variants["visual_only"] = s_vis

    # ---------------- metrics
    L = path_length(sol["p"][sol["first_k"]:])
    for name, v in variants.items():
        m = {"path_length_m": path_length(v["p"][sol["first_k"]:])}
        m["vs_marker_reference"] = ref_errors(sess, v["R"], v["p"], map_T)
        own = v.get("map")
        if name == "vislam":
            m["reprojection"] = reprojection_rmse(sess, v["R"], v["p"], map_T)
        if own and len(own) > 1 and not fixed_map:
            m["structure"] = structural_consistency(own)
            if name != "vislam":
                common = sorted(set(own) & set(map_T))
                m["map_diff_vs_proposed_m"] = {int(i): float(np.linalg.norm(own[i][:3, 3] - map_T[i][:3, 3])) for i in common}
        metrics[name] = m
    if "imu_only" in metrics:
        d = metrics["imu_only"]["vs_marker_reference"]["pos_final_m"]
        metrics["imu_only"]["final_drift_per_m_pct"] = 100 * d / max(L, 1e-9)
    res["solver"] = {k: sol[k] for k in ["success", "message", "iterations", "nfev", "runtime_s", "cost0", "cost",
                                         "n_params", "n_residuals", "n_marker_factors", "residual_rms_init",
                                         "residual_rms_final"]}
    res["solver"]["gyro_bias_rad_s"] = sol["bg"]
    res["solver"]["acc_bias_m_s2"] = sol["ba"]
    res["options"] = {k: v for k, v in opt.__dict__.items() if k != "fixed_map"}
    res["metrics"] = metrics

    # outage experiment
    if outage and sess.pre is not None and not fixed_map:
        log("[5/6] Marker-outage experiments (withheld landmark factors)")
        rows = outage_experiment(sess, sol, opt=opt)
        res["outage"] = {"rows": rows, "summary": summarize_outage(rows)}
        with open(out / "outage_experiment.csv", "w", newline="") as f:
            keys = sorted({k for r in rows for k in r})
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
        plots.outage_plot(out / "plots" / "outage.png", res["outage"]["summary"])

    # intervals / gaps
    ints = marker_intervals(sess.obs, sess.kf_t)
    gaps = []
    for a, b in zip(ints[:-1], ints[1:]):
        gaps.append({"from_marker": int(a[0]), "to_marker": int(b[0]), "t0": float(sess.kf_t[a[2]]),
                     "t1": float(sess.kf_t[b[1]]), "duration_s": float(sess.kf_t[b[1]] - sess.kf_t[a[2]]),
                     "distance_m": float(np.linalg.norm(sol["p"][b[1]] - sol["p"][a[2]]))})
    res["visibility"] = {"intervals": [{"marker": int(i), "t0": float(sess.kf_t[a]), "t1": float(sess.kf_t[b])}
                                       for i, a, b in ints], "gaps": gaps}

    # ---------------- persist map
    counts = {}
    for o in sess.obs:
        counts[o["id"]] = counts.get(o["id"], 0) + 1
    if not fixed_map:
        mp = build_map(sol, sess.marker_length, ds.dictionary, counts, covs,
                       source={"dataset": ds.name, "method": "batch VI-SLAM", "keyframes": len(sess.kf_t)})
        saved = save_map(mp, out / "map.json")
        res["map_digest"] = saved["digest"]

    # ---------------- trajectories CSV
    with open(out / "trajectories.csv", "w", newline="") as f:
        wr = csv.writer(f)
        names = list(traj)
        wr.writerow(["k", "frame", "t_cam_s", "status"] + [f"{n}_{c}" for n in names for c in "xyz"] +
                    ["vislam_qx", "vislam_qy", "vislam_qz", "vislam_qw", "vislam_yaw_deg"])
        from scipy.spatial.transform import Rotation as Rot
        q = Rot.from_matrix(sol["R"]).as_quat()
        yaw = yaw_of_camera(sol["R"])
        for k in range(len(sess.kf_t)):
            wr.writerow([k, int(sess.kf_frame[k]), f"{sess.kf_t[k]:.4f}", int(ff["status"][k])] +
                        [f"{traj[n][k, c]:.5f}" for n in names for c in range(3)] + [*np.round(q[k], 6), round(float(yaw[k]), 3)])

    # ---------------- figures
    log("[6/6] Figures and results.json")
    pc = {i: covs[i][3:, 3:] for i in covs}
    plots.floorplan(out / "plots" / "floorplan.png", {"vislam": sol["p"]}, map_T, pc, status=ff["status"],
                    title=f"{ds.name}: ArUco map + VI-SLAM trajectory (2-sigma marker ellipses)", L=sess.marker_length)
    if len(traj) > 2:
        plots.floorplan(out / "plots" / "baselines.png", traj, map_T, None,
                        title="Trajectory comparison: proposed vs baselines", L=sess.marker_length,
                        show=[n for n in ["imu_only", "visual_only", "vio_no_markers", "filter", "vislam"] if n in traj])
        plots.bar_compare(out / "plots" / "reference_error.png", list(metrics),
                          [metrics[n]["vs_marker_reference"]["pos_rmse_m"] for n in metrics],
                          "position RMSE [m]", "Deviation from marker-anchored reference poses")
    plots.view3d(out / "plots" / "map3d.png", sol["p"], map_T, title="3D view", L=sess.marker_length)
    plots.timeline(out / "plots" / "timeline.png", sess.kf_t, ff["status"], sess.obs)

    # ---------------- web payload
    from scipy.spatial.transform import Rotation as Rot
    res["keyframes"] = {
        "t": sess.kf_t, "frame": sess.kf_frame, "status": ff["status"],
        "yaw_deg": yaw_of_camera(sol["R"]),
        "R": [r.ravel().round(5) for r in sol["R"]],
        "pos_sigma_m": [float(np.sqrt(np.trace(pos_cov[k]))) if pos_cov else None for k in range(len(sess.kf_t))],
    }
    res["trajectories"] = {n: p.round(4) for n, p in traj.items()}
    res["markers"] = {int(i): {"T_W_M": T.round(6), "cov_pos": None if i not in covs else covs[i][3:, 3:],
                               "observations": counts.get(i, 0), "anchor": i == sol["anchor"]}
                      for i, T in map_T.items()}
    res["observations"] = [{"k": o["k"], "frame": o["frame"], "id": o["id"], "dist": float(np.linalg.norm(o["t"]))}
                           for o in sess.obs]
    res["video"] = {"annotated": "annotated.mp4", "fps": info["aruco"]["fps"], "frames": info["aruco"]["frames"],
                    "width": info["aruco"]["width"], "height": info["aruco"]["height"]}
    res["runtime_total_s"] = time.time() - t_all
    res["plots"] = sorted(p.name for p in (out / "plots").glob("*.png"))
    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=1))
    log(f"Done in {res['runtime_total_s']:.1f} s -> {out}")
    return res, sess, sol


def main():
    ap = argparse.ArgumentParser(description="IE415 VI-SLAM pipeline")
    ap.add_argument("--dataset", required=True, help="dataset folder containing dataset.json and the recording files")
    ap.add_argument("--out", default=None)
    ap.add_argument("--relocalize-map", default=None, help="saved map.json to localise against (repeat run)")
    ap.add_argument("--no-outage", action="store_true")
    ap.add_argument("--sigma-bg", type=float, default=None)
    a = ap.parse_args()
    opt = Options()
    if a.sigma_bg:
        opt = replace(opt, sigma_bg=a.sigma_bg)
    run(a.dataset, a.out, opt, outage=not a.no_outage, relocalize_map=a.relocalize_map)


if __name__ == "__main__":
    main()
