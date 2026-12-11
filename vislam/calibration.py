"""Camera intrinsics and camera-IMU calibration.

* Intrinsics: loaded from the checkerboard calibration NPZ and rescaled to the
  actual video resolution (aspect ratio must be preserved, otherwise the video
  was cropped and the calibration is invalid).
* Camera-IMU rotation R_B_C: nominal value from the Android sensor convention
  (device x right, y up, z out of the screen; OpenCV rear camera x right, y down,
  z forward), then *verified/estimated from data* by aligning visual-odometry
  rotation axes with gyroscope rotation axes (hand-eye rotation problem).
* Camera-IMU time offset: estimated by cross-correlating the angular-speed
  magnitude from the gyroscope with the angular speed implied by visual
  odometry (magnitudes are independent of R_B_C).
"""
from __future__ import annotations

import numpy as np

from .geometry import exp_so3, kabsch, log_so3

R_B_C_ANDROID_REAR_PORTRAIT = np.diag([1.0, -1.0, -1.0])


def load_intrinsics(npz_path, width: int, height: int):
    d = np.load(npz_path)
    K = d["camera_matrix"].astype(float).copy()
    dist = d["dist_coeffs"].astype(float).reshape(-1)
    cw, ch = int(d["image_width"]), int(d["image_height"])
    sx, sy = width / cw, height / ch
    if abs(sx - sy) / max(sx, sy) > 0.01:
        raise ValueError(
            f"Video {width}x{height} does not preserve the calibration aspect ratio {cw}x{ch}; "
            "recalibrate for this camera mode.")
    K[0, 0] *= sx
    K[0, 2] *= sx
    K[1, 1] *= sy
    K[1, 2] *= sy
    info = {
        "calibration_resolution": [cw, ch],
        "video_resolution": [width, height],
        "scale": [sx, sy],
        "rms_reprojection_px": float(d["rms_error"]) if "rms_error" in d.files else None,
        "checkerboard": d["checkerboard_inner_corners"].tolist() if "checkerboard_inner_corners" in d.files else None,
        "square_size_m": float(d["square_size_m"]) if "square_size_m" in d.files else None,
        "views": int(len(d["detected_times_s"])) if "detected_times_s" in d.files else None,
    }
    return K, dist, info


def integrate_gyro(t, gyro, bias, t_from, t_to):
    """Relative rotation R_Bfrom_Bto from gyroscope samples (midpoint rule)."""
    i0 = max(np.searchsorted(t, t_from) - 1, 0)
    i1 = min(np.searchsorted(t, t_to) + 1, len(t))
    ts = t[i0:i1]
    ws = gyro[i0:i1] - bias
    R = np.eye(3)
    for i in range(len(ts) - 1):
        a, b = max(ts[i], t_from), min(ts[i + 1], t_to)
        if b <= a:
            continue
        w = 0.5 * (ws[i] + ws[i + 1])
        R = R @ exp_so3(w * (b - a))
    return R


def gyro_rotation_table(t, gyro, bias):
    """Cumulative orientation R_B0_B(t_i) at every IMU sample (fast lookup)."""
    Rs = np.empty((len(t), 3, 3))
    Rs[0] = np.eye(3)
    w = 0.5 * (gyro[1:] + gyro[:-1]) - bias
    dR = exp_so3(w * np.diff(t)[:, None])
    for i in range(1, len(t)):
        Rs[i] = Rs[i - 1] @ dR[i - 1]
    return Rs


def rel_rot_from_table(t, Rs, ta, tb):
    """R_Ba_Bb using cumulative table with linear (SLERP-free, small step) lookup."""
    from scipy.spatial.transform import Rotation as Rot, Slerp

    sl = Slerp(t, Rot.from_matrix(Rs))
    Ra = sl(np.clip(ta, t[0], t[-1])).as_matrix()
    Rb = sl(np.clip(tb, t[0], t[-1])).as_matrix()
    return np.einsum("...ji,...jk->...ik", Ra, Rb)


def estimate_time_offset(imu_t, gyro, bias, vo_t0, vo_t1, vo_R, search=(-0.5, 0.5), step=0.005):
    """Offset d such that t_imu = t_cam + d, maximising the correlation between
    |gyro rotation| and |VO rotation| over each VO edge. Returns (d, corr, curve)."""
    from scipy.spatial.transform import Rotation as Rot, Slerp

    Rs = gyro_rotation_table(imu_t, gyro, bias)
    sl = Slerp(imu_t, Rot.from_matrix(Rs))
    vo_ang = np.linalg.norm(log_so3(vo_R), axis=1)
    offsets = np.arange(search[0], search[1] + 1e-9, step)
    corr = []
    for d in offsets:
        a = sl(np.clip(vo_t0 + d, imu_t[0], imu_t[-1])).as_matrix()
        b = sl(np.clip(vo_t1 + d, imu_t[0], imu_t[-1])).as_matrix()
        g = np.linalg.norm(log_so3(np.einsum("nji,njk->nik", a, b)), axis=1)
        corr.append(np.corrcoef(g, vo_ang)[0, 1])
    corr = np.array(corr)
    i = int(np.nanargmax(corr))
    # parabolic refinement
    d = offsets[i]
    if 0 < i < len(corr) - 1:
        y0, y1, y2 = corr[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12:
            d = d + 0.5 * step * (y0 - y2) / den
    return float(d), float(corr[i]), (offsets, corr)


def estimate_R_B_C(imu_t, gyro, bias, offset, vo_t0, vo_t1, vo_R, min_angle_deg=1.0):
    """Hand-eye rotation: rotation axes satisfy  phi_B = R_B_C phi_C.
    Solved with weighted Kabsch on the rotation vectors of informative edges."""
    from scipy.spatial.transform import Rotation as Rot, Slerp

    Rs = gyro_rotation_table(imu_t, gyro, bias)
    sl = Slerp(imu_t, Rot.from_matrix(Rs))
    a = sl(np.clip(vo_t0 + offset, imu_t[0], imu_t[-1])).as_matrix()
    b = sl(np.clip(vo_t1 + offset, imu_t[0], imu_t[-1])).as_matrix()
    phiB = log_so3(np.einsum("nji,njk->nik", a, b))
    phiC = log_so3(vo_R)
    ang = np.degrees(np.linalg.norm(phiC, axis=1))
    m = ang > min_angle_deg
    # robust: iterate with residual gating
    R = R_B_C_ANDROID_REAR_PORTRAIT.copy()
    for _ in range(3):
        res = np.linalg.norm(phiB[m] - phiC[m] @ R.T, axis=1)
        keep = res < max(np.radians(1.0), 3 * np.median(res))
        idx = np.where(m)[0][keep]
        H = phiC[idx].T @ phiB[idx]
        U, _, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
    res_deg = np.degrees(np.linalg.norm(phiB[m] - phiC[m] @ R.T, axis=1))
    dev = float(np.degrees(np.linalg.norm(log_so3(R.T @ R_B_C_ANDROID_REAR_PORTRAIT))))
    return R, {
        "edges_used": int(len(idx)),
        "median_axis_residual_deg": float(np.median(res_deg)),
        "deviation_from_nominal_deg": dev,
    }


def stationary_gyro_bias(imu, window_s=0.5, max_gyro=0.05, max_acc_dev=0.15):
    """Median gyro over windows where the device is still (low gyro & |acc|~g)."""
    t, g, a = imu.t, imu.gyro, imu.acc
    n = len(t)
    win = max(int(window_s * imu.rate_hz), 10)
    norms = np.linalg.norm(g, axis=1)
    accn = np.linalg.norm(a, axis=1)
    sel = np.zeros(n, bool)
    for s in range(0, n - win, win // 2):
        e = s + win
        if norms[s:e].max() < max_gyro and np.abs(accn[s:e] - 9.81).max() < 0.5:
            sel[s:e] = True
    if sel.sum() < win:
        # fall back to the quietest window
        best = min(range(0, n - win, win // 2), key=lambda s: norms[s:s + win].mean())
        sel[best:best + win] = True
        status = "fallback_quietest_window"
    else:
        status = "stationary_windows"
    return np.median(g[sel], axis=0), {"samples": int(sel.sum()), "status": status}


def estimate_time_offset_signed(imu_t, gyro, vo_tmid, vo_w_cam, R_B_C, search=(-0.6, 0.6), step=0.005, smooth_s=0.1):
    """Offset d (t_imu = t_cam + d) maximising the correlation of the signed
    body-frame angular velocity from VO (rotated by R_B_C) with the smoothed gyro
    signal, using all three axes. VO edges whose rate disagrees grossly with the
    gyro at the best offset are rejected and the search repeated once."""
    from scipy.ndimage import uniform_filter1d

    n = max(int(smooth_s / np.median(np.diff(imu_t))), 1)
    gs = uniform_filter1d(gyro, size=n, axis=0)
    wB = vo_w_cam @ R_B_C.T
    keep = np.ones(len(vo_tmid), bool)
    offsets = np.arange(search[0], search[1] + 1e-9, step)
    for _ in range(2):
        corr = []
        for d in offsets:
            g = np.column_stack([np.interp(vo_tmid[keep] + d, imu_t, gs[:, j]) for j in range(3)])
            corr.append(np.corrcoef(g.ravel(), wB[keep].ravel())[0, 1])
        corr = np.array(corr)
        i = int(np.nanargmax(corr))
        d = offsets[i]
        g = np.column_stack([np.interp(vo_tmid + d, imu_t, gs[:, j]) for j in range(3)])
        res = np.linalg.norm(g - wB, axis=1)
        keep = res < max(3 * np.median(res), 0.15)
    if 0 < i < len(corr) - 1:
        y0, y1, y2 = corr[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12:
            d = d + 0.5 * step * (y0 - y2) / den
    # half-split consistency check
    halves = []
    for m in [vo_tmid < np.median(vo_tmid), vo_tmid >= np.median(vo_tmid)]:
        mm = m & keep
        c = [np.corrcoef(np.column_stack([np.interp(vo_tmid[mm] + o, imu_t, gs[:, j]) for j in range(3)]).ravel(),
                         wB[mm].ravel())[0, 1] for o in offsets]
        halves.append(float(offsets[int(np.nanargmax(c))]))
    return float(d), float(corr[i]), {"offsets": offsets.tolist(), "corr": corr.tolist(),
                                      "edges_used": int(keep.sum()), "half_split_offsets_s": halves}
