"""Rigid-body helpers.

Convention used everywhere in this package:
    T_A_B (4x4) maps homogeneous coordinates expressed in frame B into frame A.
    p_A = R_A_B p_B + t_A_B.
    The camera pose in the world is T_W_C; its translation is the camera centre.
    solvePnP returns T_C_M (marker frame -> camera frame).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Rot


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    return make_T(R.T, -R.T @ t)


def rvec_tvec_to_T(rvec, tvec) -> np.ndarray:
    return make_T(Rot.from_rotvec(np.asarray(rvec, float).reshape(3)).as_matrix(), tvec)


def T_to_rvec_tvec(T):
    return Rot.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3].copy()


def exp_so3(phi: np.ndarray) -> np.ndarray:
    """Batched Exp map: (...,3) -> (...,3,3)."""
    phi = np.asarray(phi, float)
    shape = phi.shape[:-1]
    return Rot.from_rotvec(phi.reshape(-1, 3)).as_matrix().reshape(*shape, 3, 3)


def log_so3(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, float)
    shape = R.shape[:-2]
    return Rot.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(*shape, 3)


def rot_angle_deg(R: np.ndarray) -> np.ndarray:
    return np.degrees(np.linalg.norm(log_so3(R), axis=-1))


def project_to_SO3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def gravity_aligned_frame(g_in_A: np.ndarray, x_hint_in_A: np.ndarray) -> np.ndarray:
    """Rotation R_W_A of a world frame W whose +z is opposite to gravity and whose
    +x is the horizontal projection of x_hint. g_in_A is the gravity vector
    (pointing down, i.e. the direction an object falls) expressed in frame A."""
    z = -np.asarray(g_in_A, float)
    z /= np.linalg.norm(z)
    x = np.asarray(x_hint_in_A, float)
    x = x - z * (x @ z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.9 else np.cross(z, [1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R_A_W = np.column_stack([x, y, z])  # columns are W axes expressed in A
    return R_A_W.T


def yaw_deg_of_vector(v: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(v[1], v[0])))


def kabsch(A: np.ndarray, B: np.ndarray, with_scale: bool = False):
    """Find R, t (and s) minimising ||B - (s R A + t)||, A,B are (N,3)."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    ca, cb = A.mean(0), B.mean(0)
    A0, B0 = A - ca, B - cb
    H = A0.T @ B0
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    s = 1.0
    if with_scale:
        s = (S * np.diag(D)).sum() / (A0 ** 2).sum()
    t = cb - s * R @ ca
    return R, t, s


def interp_rotations(times_src, R_src, times_q):
    """SLERP interpolation of a rotation sequence (clamped at the ends)."""
    from scipy.spatial.transform import Slerp

    times_src = np.asarray(times_src, float)
    tq = np.clip(np.asarray(times_q, float), times_src[0], times_src[-1])
    return Slerp(times_src, Rot.from_matrix(R_src))(tq).as_matrix()


def align_yaw_translation(A, B):
    """4-DoF alignment (rotation about z + translation) of points A onto B, the
    standard protocol for visual-inertial trajectories (roll/pitch observable)."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    ca, cb = A.mean(0), B.mean(0)
    a, b = A[:, :2] - ca[:2], B[:, :2] - cb[:2]
    th = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    t = cb - R @ ca
    return R, t
