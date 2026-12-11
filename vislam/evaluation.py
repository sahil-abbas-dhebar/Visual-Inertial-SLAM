"""Quantitative evaluation.

With ground truth (simulation, or a surveyed run):
    ATE  (RMSE of position error; optional rigid SE(3) alignment, never scale)
    RPE  (translation / rotation error over a fixed time delta)
    endpoint drift, drift per metre travelled, heading error
    marker position / orientation error, loop-closure residual
Without ground truth (real run):
    marker reprojection RMSE (pixels) of the estimated map + trajectory
    map structural consistency (wall orthogonality, marker tilt, heights)
    marker-outage experiments: withhold marker factors inside a visibility
    interval and compare the prediction with the marker-derived pose.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import inv_T, kabsch, log_so3, make_T
from .aruco_frontend import marker_object_points


def path_length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def traj_metrics(p_est, p_gt, R_est=None, R_gt=None, t=None, align=False, rpe_dt=1.0):
    p_est, p_gt = np.asarray(p_est), np.asarray(p_gt)
    if align:
        R, tt, _ = kabsch(p_est, p_gt)
        p_al = p_est @ R.T + tt
    else:
        p_al = p_est
    e = np.linalg.norm(p_al - p_gt, axis=1)
    L = path_length(p_gt)
    out = {
        "ate_rmse_m": float(np.sqrt(np.mean(e ** 2))),
        "ate_median_m": float(np.median(e)),
        "ate_max_m": float(e.max()),
        "endpoint_drift_m": float(np.linalg.norm(p_est[-1] - p_gt[-1])),
        "path_length_m": L,
        "drift_per_m_pct": float(100 * np.linalg.norm(p_est[-1] - p_gt[-1]) / max(L, 1e-9)),
    }
    if R_est is not None and R_gt is not None:
        ang = np.degrees(np.linalg.norm(log_so3(np.einsum("nji,njk->nik", R_gt, R_est)), axis=1))
        out["rot_rmse_deg"] = float(np.sqrt(np.mean(ang ** 2)))
        out["rot_max_deg"] = float(ang.max())
    if t is not None and len(t) > 2:
        t = np.asarray(t)
        dk = max(int(round(rpe_dt / np.median(np.diff(t)))), 1)
        if len(t) > dk:
            de = (p_est[dk:] - p_est[:-dk]) - (p_gt[dk:] - p_gt[:-dk])
            if R_gt is not None:
                # express in the GT frame of the first pose of each pair
                de = np.einsum("nji,nj->ni", R_gt[:-dk], de)
            out["rpe_trans_rmse_m"] = float(np.sqrt(np.mean(np.sum(de ** 2, 1))))
            if R_est is not None and R_gt is not None:
                a = np.einsum("nji,njk->nik", R_gt[:-dk], R_gt[dk:])
                b = np.einsum("nji,njk->nik", R_est[:-dk], R_est[dk:])
                ang = np.degrees(np.linalg.norm(log_so3(np.einsum("nji,njk->nik", a, b)), axis=1))
                out["rpe_rot_rmse_deg"] = float(np.sqrt(np.mean(ang ** 2)))
    return out


def map_metrics(map_est, map_gt):
    ids = sorted(set(map_est) & set(map_gt))
    pe = [np.linalg.norm(map_est[i][:3, 3] - map_gt[i][:3, 3]) for i in ids]
    re = [np.degrees(np.linalg.norm(log_so3(map_gt[i][:3, :3].T @ map_est[i][:3, :3]))) for i in ids]
    return {
        "markers_compared": len(ids),
        "marker_pos_rmse_m": float(np.sqrt(np.mean(np.square(pe)))) if ids else None,
        "marker_pos_max_m": float(np.max(pe)) if ids else None,
        "marker_rot_rmse_deg": float(np.sqrt(np.mean(np.square(re)))) if ids else None,
        "per_marker": {int(i): {"pos_err_m": float(a), "rot_err_deg": float(b)} for i, a, b in zip(ids, pe, re)},
    }


def reprojection_rmse(sess, R, p, map_T):
    """Pixel RMSE of predicted vs detected marker corners over all observations."""
    if sess.K is None:
        return None
    obj = marker_object_points(sess.marker_length)
    errs, per = [], {}
    for o in sess.obs:
        if o["id"] not in map_T or o.get("corners") is None:
            continue
        T_C_M = inv_T(make_T(R[o["k"]], p[o["k"]])) @ map_T[o["id"]]
        rv, _ = cv2.Rodrigues(T_C_M[:3, :3])
        proj, _ = cv2.projectPoints(obj, rv, T_C_M[:3, 3], sess.K, sess.dist)
        e = np.linalg.norm(proj.reshape(4, 2) - np.asarray(o["corners"]).reshape(4, 2), axis=1)
        errs.append(e)
        per.setdefault(o["id"], []).append(e)
    if not errs:
        return None
    errs = np.concatenate(errs)
    return {
        "rmse_px": float(np.sqrt(np.mean(errs ** 2))),
        "median_px": float(np.median(errs)),
        "p95_px": float(np.percentile(errs, 95)),
        "per_marker_rmse_px": {int(i): float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for i, v in per.items()},
    }


def structural_consistency(map_T):
    """Indoor-map sanity checks that do not need ground truth."""
    ids = sorted(map_T)
    normals = {i: map_T[i][:3, 2] for i in ids}
    tilt = {i: float(np.degrees(np.arcsin(np.clip(n[2], -1, 1)))) for i, n in normals.items()}
    yaw = {i: float(np.degrees(np.arctan2(n[1], n[0]))) for i, n in normals.items()}
    # group markers whose normals agree within 25 deg -> walls
    walls = []
    for i in ids:
        for w in walls:
            d = (yaw[i] - yaw[w[0]] + 180) % 360 - 180
            if abs(d) < 25:
                w.append(i)
                break
        else:
            walls.append([i])
    wall_yaw = []
    for w in walls:
        v = np.mean([[np.cos(np.radians(yaw[i])), np.sin(np.radians(yaw[i]))] for i in w], axis=0)
        wall_yaw.append(float(np.degrees(np.arctan2(v[1], v[0]))))
    # orthogonality: deviation of each wall-pair angle from the nearest multiple of 90
    dev = []
    for a in range(len(wall_yaw)):
        for b in range(a + 1, len(wall_yaw)):
            d = abs((wall_yaw[a] - wall_yaw[b] + 180) % 360 - 180)
            dev.append(abs(d - 90 * round(d / 90)))
    # coplanarity of markers sharing a wall: distance of centres along the wall normal
    coplanar = []
    for w, wy in zip(walls, wall_yaw):
        if len(w) > 1:
            n = np.array([np.cos(np.radians(wy)), np.sin(np.radians(wy)), 0])
            d = [map_T[i][:3, 3] @ n for i in w]
            coplanar.append(float(np.ptp(d)))
    z = [map_T[i][2, 3] for i in ids]
    return {
        "marker_tilt_from_vertical_deg": tilt,
        "marker_normal_yaw_deg": yaw,
        "walls": walls,
        "wall_normal_yaw_deg": wall_yaw,
        "wall_orthogonality_dev_deg": dev,
        "mean_orthogonality_dev_deg": float(np.mean(dev)) if dev else None,
        "same_wall_offset_m": coplanar,
        "marker_height_std_m": float(np.std(z)),
        "marker_heights_m": {i: float(map_T[i][2, 3]) for i in ids},
    }


def marker_intervals(obs, kf_t, gap_s=0.5):
    """Contiguous visibility intervals (keyframe index ranges) for each marker."""
    by = {}
    for o in obs:
        by.setdefault(o["id"], []).append(o["k"])
    out = []
    for i, ks in by.items():
        ks = sorted(set(ks))
        s = ks[0]
        for a, b in zip(ks[:-1], ks[1:]):
            if kf_t[b] - kf_t[a] > gap_s:
                out.append((i, s, a))
                s = b
        out.append((i, s, ks[-1]))
    return sorted(out, key=lambda x: x[1])


def outage_experiment(sess, sol, durations=(0.5, 1.0, 1.5, 2.0), starts_per=3, smoothing=True, opt=None):
    """Withhold marker information during [t_s, t_s + D] inside a visibility
    interval and measure the error of the predicted camera pose at the end of the
    window (causal) and in the middle of the window (batch smoothing), against the
    marker-derived pose T_W_M (T_C_M)^-1."""
    from .estimator import Options, solve
    from dataclasses import replace

    pre = sess.pre
    R_C_B = sess.R_B_C.T
    map_T = sol["map"]
    by_k = {}
    for o in sess.obs:
        by_k.setdefault(o["k"], []).append(o)

    def ref_pose(k, mp):
        o = [x for x in by_k.get(k, []) if x["id"] in mp]
        if not o:
            return None
        return mp[o[0]["id"]] @ inv_T(make_T(o[0]["R"], o[0]["t"]))

    rows = []
    for (mid, ka, kb) in marker_intervals(sess.obs, sess.kf_t):
        T_int = sess.kf_t[kb] - sess.kf_t[ka]
        for D in durations:
            if T_int < D + 0.2:
                continue
            nwin = max(int(round(D / np.median(np.diff(sess.kf_t)))), 1)
            span = kb - ka - nwin
            if span < 1:
                continue
            for s in np.unique(np.linspace(ka + 1, ka + span, starts_per).round().astype(int)):
                e = s + nwin
                Tr = ref_pose(e, map_T)
                if Tr is None:
                    continue
                R0, p0, v0 = sol["R"][s], sol["p"][s], sol["v"][s]
                # (a) IMU dead reckoning (gyro + accel), (b) gyro + constant velocity, (c) static
                R, p, v = R0, p0.copy(), v0.copy()
                Rc, pc = R0, p0.copy()
                for k in range(s, e):
                    dt = sess.kf_t[k + 1] - sess.kf_t[k]
                    RWB = R @ R_C_B
                    p = p + v * dt + RWB @ (pre.dp[k] + pre.Jp[k] @ sol["ba"])
                    v = v + RWB @ (pre.dv[k] + pre.Jv[k] @ sol["ba"])
                    dRc = R_C_B @ pre.dR[k] @ sess.R_B_C
                    R = R @ dRc
                    pc = pc + v0 * dt
                    Rc = Rc @ dRc
                err = lambda P, RR: (float(np.linalg.norm(P - Tr[:3, 3])),
                                     float(np.degrees(np.linalg.norm(log_so3(Tr[:3, :3].T @ RR)))))
                row = {"marker": int(mid), "duration_s": float(D), "k_start": int(s), "k_end": int(e)}
                row["imu_pos_err_m"], row["imu_rot_err_deg"] = err(p, R)
                row["cv_pos_err_m"], row["cv_rot_err_deg"] = err(pc, Rc)
                row["static_pos_err_m"], _ = err(p0, R0)
                if smoothing:
                    sub = replace(sess, obs=[o for o in sess.obs if not (s < o["k"] < e)])
                    o2 = replace(opt or Options(), max_iter=15)
                    s2 = solve(sub, o2)
                    km = (s + e) // 2
                    Tm = ref_pose(km, s2["map"])
                    if Tm is not None:
                        row["smooth_mid_pos_err_m"] = float(np.linalg.norm(s2["p"][km] - Tm[:3, 3]))
                        row["smooth_mid_rot_err_deg"] = float(np.degrees(np.linalg.norm(log_so3(Tm[:3, :3].T @ s2["R"][km]))))
                rows.append(row)
    return rows


def summarize_outage(rows):
    out = {}
    for D in sorted({r["duration_s"] for r in rows}):
        rs = [r for r in rows if r["duration_s"] == D]
        d = {"n": len(rs)}
        for key in ["imu_pos_err_m", "cv_pos_err_m", "static_pos_err_m", "smooth_mid_pos_err_m",
                    "imu_rot_err_deg", "smooth_mid_rot_err_deg"]:
            v = [r[key] for r in rs if key in r]
            if v:
                d[key.replace("_err", "_rmse")] = float(np.sqrt(np.mean(np.square(v))))
        out[str(D)] = d
    return out
