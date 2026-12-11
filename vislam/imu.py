"""IMU preintegration between camera keyframes and inertial dead reckoning.

Body frame B = Android device frame. Camera frame C = OpenCV camera frame.
R_B_C maps camera coordinates into the body frame (nominal diag(1,-1,-1) for
the rear camera held in portrait).

Translational IMU input is the Android *linear acceleration* channel (specific
force with gravity removed by the phone's own attitude filter). Using it
decouples position integration from roll/pitch errors of our estimate: a 1 deg
attitude error would otherwise leak 0.17 m/s^2 of gravity into the
acceleration. The gravity channel (acc - linear acc) is used separately as a
tilt measurement.

For keyframes k -> k+1 (IMU time t_k + d, t_{k+1} + d) we preintegrate in the
body frame of keyframe k:
    dR  = prod Exp((w_i - bg) dt)
    dv  = sum dR_i (a_i - ba) dt
    dp  = sum dv_i dt + 1/2 dR_i (a_i - ba) dt^2
with first-order Jacobians d(dv)/d(ba), d(dp)/d(ba) and d(dR)/d(bg) ~ -dt I.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import exp_so3


@dataclass
class Preint:
    dt: np.ndarray      # (K-1,)
    dR: np.ndarray      # (K-1,3,3) R_Bk_Bk1
    dv: np.ndarray      # (K-1,3)
    dp: np.ndarray      # (K-1,3)
    Jv: np.ndarray      # (K-1,3,3)
    Jp: np.ndarray      # (K-1,3,3)
    gup: np.ndarray     # (K,3) unit "up" direction measured in body frame at each keyframe
    valid: np.ndarray   # (K-1,) bool: IMU samples covered the interval


def preintegrate(imu, kf_t_cam, offset, bg=np.zeros(3), ba=np.zeros(3)):
    t = imu.t
    tk = np.asarray(kf_t_cam) + offset
    n = len(tk)
    dts = np.diff(tk)
    dR = np.repeat(np.eye(3)[None], n - 1, 0)
    dv = np.zeros((n - 1, 3))
    dp = np.zeros((n - 1, 3))
    Jv = np.zeros((n - 1, 3, 3))
    Jp = np.zeros((n - 1, 3, 3))
    valid = np.zeros(n - 1, bool)
    for k in range(n - 1):
        a, b = tk[k], tk[k + 1]
        if a < t[0] or b > t[-1]:
            continue
        i0 = np.searchsorted(t, a)
        i1 = np.searchsorted(t, b)
        # sample grid: a, t[i0..i1-1], b
        ts = np.concatenate([[a], t[i0:i1], [b]])
        w = np.column_stack([np.interp(ts, t, imu.gyro[:, j]) for j in range(3)]) - bg
        acc = np.column_stack([np.interp(ts, t, imu.linacc[:, j]) for j in range(3)]) - ba
        R = np.eye(3)
        v = np.zeros(3)
        p = np.zeros(3)
        jv = np.zeros((3, 3))
        jp = np.zeros((3, 3))
        for i in range(len(ts) - 1):
            h = ts[i + 1] - ts[i]
            if h <= 0:
                continue
            am = 0.5 * (acc[i] + acc[i + 1])
            wm = 0.5 * (w[i] + w[i + 1])
            Rmid = R @ exp_so3(wm * h * 0.5)
            p = p + v * h + 0.5 * Rmid @ am * h * h
            jp = jp + jv * h - 0.5 * Rmid * h * h
            v = v + Rmid @ am * h
            jv = jv - Rmid * h
            R = R @ exp_so3(wm * h)
        dR[k], dv[k], dp[k], Jv[k], Jp[k] = R, v, p, jv, jp
        valid[k] = True
    gvec = imu.gravity
    gk = np.column_stack([np.interp(np.clip(tk, t[0], t[-1]), t, gvec[:, j]) for j in range(3)])
    gup = gk / np.linalg.norm(gk, axis=1, keepdims=True)
    return Preint(dts, dR, dv, dp, Jv, Jp, gup, valid)


def dead_reckon(pre: Preint, R_B_C, R_W_C0, p0, v0, k0=0, k1=None, gyro_only_rotation=True):
    """Propagate camera pose using only IMU increments from keyframe k0.
    Returns arrays (R_W_C, p, v) for keyframes k0..k1 (inclusive)."""
    R_C_B = R_B_C.T
    k1 = len(pre.dt) if k1 is None else k1
    Rs, ps, vs = [R_W_C0], [np.asarray(p0, float)], [np.asarray(v0, float)]
    R, p, v = R_W_C0, np.asarray(p0, float), np.asarray(v0, float)
    for k in range(k0, k1):
        RWB = R @ R_C_B
        p = p + v * pre.dt[k] + RWB @ pre.dp[k]
        v = v + RWB @ pre.dv[k]
        R = R @ (R_C_B @ pre.dR[k] @ R_B_C)
        Rs.append(R)
        ps.append(p)
        vs.append(v)
    return np.array(Rs), np.array(ps), np.array(vs)
