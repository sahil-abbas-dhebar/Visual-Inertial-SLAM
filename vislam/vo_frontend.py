"""Monocular visual-odometry front end.

Keyframes are taken every ``stride`` video frames. Between consecutive
keyframes, Shi-Tomasi corners are tracked with pyramidal Lucas-Kanade
(forward-backward checked). Two motion models are fitted to the undistorted
bearing vectors:

1. rotation-only model (robust Kabsch on bearings, RANSAC) - always valid when
   enough tracks exist; used when parallax is too small for translation;
2. essential matrix + recoverPose (RANSAC) - gives rotation and a *unit*
   translation direction when the de-rotated parallax is large enough.

Output per edge (k -> k+1): R_Ck_Ck1, unit direction of camera k+1 centre in
camera k, validity flags, track/inlier counts and parallax.
Monocular VO has no metric scale: scale comes from the IMU and the markers.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from .aruco_frontend import frame_time

import cv2
import numpy as np


@dataclass
class VOEdge:
    k0: int
    k1: int
    t0: float
    t1: float
    R: np.ndarray          # R_C0_C1
    tdir: np.ndarray       # unit vector, camera-1 centre expressed in camera-0
    rot_valid: bool
    dir_valid: bool
    tracks: int
    inliers: int
    parallax_deg: float


def _bearings(pts, K, dist):
    u = cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)
    b = np.column_stack([u, np.ones(len(u))])
    return b / np.linalg.norm(b, axis=1, keepdims=True), u


def _rotation_ransac(b0, b1, iters=60, thr_deg=0.6, rng=None):
    rng = rng or np.random.default_rng(0)
    n = len(b0)
    best_in = None
    thr = np.radians(thr_deg)
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        H = b1[idx].T @ b0[idx]  # we want R with b0 = R b1  (R_C0_C1)
        H = b0[idx].T @ b1[idx]
        U, _, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ D @ Vt
        ang = np.arccos(np.clip(np.sum(b0 * (b1 @ R.T), axis=1), -1, 1))
        inl = ang < thr
        if best_in is None or inl.sum() > best_in.sum():
            best_in = inl
    H = b0[best_in].T @ b1[best_in]
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, best_in


def run_vo(video_path, K, dist, stride=3, max_time=None, min_tracks=25, parallax_thresh_deg=0.7, progress=None):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    edges, kf_frames, kf_times, kf_tracks = [], [], [], []
    prev_gray, prev_pts = None, None
    i = 0
    t_start = time.time()
    rng = np.random.default_rng(1)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = frame_time(cap, i, fps)
        if max_time is not None and t > max_time:
            break
        if i % stride == 0:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
            k = len(kf_frames)
            if prev_gray is not None and prev_pts is not None and len(prev_pts) >= 8:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None, **lk)
                p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **lk)
                fb = np.linalg.norm(prev_pts - p0b, axis=2).reshape(-1)
                good = (st.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < 1.0)
                a, b = prev_pts.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]
                R, tdir, rv, dv, inl, par = np.eye(3), np.zeros(3), False, False, 0, 0.0
                if len(a) >= min_tracks:
                    b0, u0 = _bearings(a, K, dist)
                    b1, u1 = _bearings(b, K, dist)
                    Rr, inl_r = _rotation_ransac(b0, b1, rng=rng)
                    # de-rotated parallax
                    ang = np.degrees(np.arccos(np.clip(np.sum(b0 * (b1 @ Rr.T), axis=1), -1, 1)))
                    par = float(np.median(ang))
                    R, rv, inl = Rr, inl_r.sum() >= min_tracks * 0.6, int(inl_r.sum())
                    if par > parallax_thresh_deg:
                        E, m = cv2.findEssentialMat(u0, u1, np.eye(3), cv2.RANSAC, 0.999, 1.5 / K[0, 0])
                        if E is not None and E.shape == (3, 3):
                            n_in, R21, t21, m2 = cv2.recoverPose(E, u0, u1, np.eye(3), mask=m)
                            if n_in >= min_tracks * 0.6:
                                R01 = R21.T
                                # agree with rotation-only model?
                                dang = np.degrees(np.linalg.norm(cv2.Rodrigues(R01.T @ Rr)[0]))
                                if dang < 3.0:
                                    R, rv, inl = R01, True, int(n_in)
                                    c1 = -R21.T @ t21.reshape(3)
                                    tdir = c1 / max(np.linalg.norm(c1), 1e-12)
                                    dv = True
                edges.append(VOEdge(k - 1, k, kf_times[-1], t, R, tdir, bool(rv), bool(dv), int(len(a)), inl, par))
            # (re)detect features on this keyframe
            mask = np.full(gray.shape, 255, np.uint8)
            pts = cv2.goodFeaturesToTrack(gray, 400, 0.01, 10, mask=mask, blockSize=7)
            kf_frames.append(i)
            kf_times.append(t)
            kf_tracks.append(0 if pts is None else len(pts))
            prev_gray, prev_pts = gray, pts
            if progress and k % 10 == 0:
                progress(i / max(nfr, 1))
        i += 1
    cap.release()
    dt = time.time() - t_start
    stats = {
        "keyframes": len(kf_frames),
        "stride": stride,
        "keyframe_rate_hz": (len(kf_times) - 1) / max(kf_times[-1] - kf_times[0], 1e-6) if len(kf_times) > 1 else 0.0,
        "edges": len(edges),
        "rotation_valid_edges": int(sum(e.rot_valid for e in edges)),
        "direction_valid_edges": int(sum(e.dir_valid for e in edges)),
        "median_tracks": float(np.median([e.tracks for e in edges])) if edges else 0,
        "processing_s": dt,
    }
    return edges, np.array(kf_frames), np.array(kf_times), stats
