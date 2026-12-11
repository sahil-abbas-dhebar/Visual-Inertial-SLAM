"""ArUco detection and camera-relative marker pose (PnP).

Marker frame: origin at the centre of the black square, x right, y up (as
printed), z out of the marker plane towards the viewer. Corners are ordered as
OpenCV returns them (top-left, top-right, bottom-right, bottom-left), which is
the ordering required by SOLVEPNP_IPPE_SQUARE.

For each detection the two IPPE solutions are computed; the ratio of their
reprojection errors is stored as an ambiguity indicator (planar pose flip).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class MarkerObs:
    frame: int
    t: float                  # camera-clock time (s)
    map_id: int
    printed_id: int
    rvec: np.ndarray          # T_C_M rotation vector
    tvec: np.ndarray          # T_C_M translation (m)
    reproj_px: float
    ambiguity: float          # err(best)/err(second); ~1 => ambiguous flip
    side_px: float            # mean side length in pixels
    corners: np.ndarray       # (4,2)

    def row(self):
        d = asdict(self)
        d["rvec"] = self.rvec.tolist()
        d["tvec"] = self.tvec.tolist()
        d["corners"] = self.corners.tolist()
        return d


def make_detector(dictionary="DICT_4X4_50"):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    if hasattr(cv2.aruco, "ArucoDetector"):
        det = cv2.aruco.ArucoDetector(d, p)
        return lambda g: det.detectMarkers(g)
    return lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)


def marker_object_points(L):
    return np.array([[-L / 2, L / 2, 0], [L / 2, L / 2, 0], [L / 2, -L / 2, 0], [-L / 2, -L / 2, 0]], np.float64)


def solve_marker_pose(corners, K, dist, L):
    obj = marker_object_points(L)
    img = np.asarray(corners, np.float64).reshape(4, 1, 2)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if n == 0:
        return None
    errs = np.asarray(errs).reshape(-1)
    order = np.argsort(errs)
    b = order[0]
    amb = float(errs[b] / errs[order[1]]) if n > 1 and errs[order[1]] > 1e-9 else 0.0
    rvec, tvec = np.asarray(rvecs[b]).reshape(3), np.asarray(tvecs[b]).reshape(3)
    return rvec, tvec, float(errs[b]), amb


def detect_frame(gray, detect, K, dist, L, frame_idx, t, id_mapper):
    corners, ids, _ = detect(gray)
    out, rejected = [], []
    if ids is None:
        return out, rejected
    ids = ids.reshape(-1)
    for c, pid in zip(corners, ids):
        mid = id_mapper(int(pid), t)
        if mid < 0:
            rejected.append(int(pid))
            continue
        sol = solve_marker_pose(c, K, dist, L)
        if sol is None:
            continue
        rvec, tvec, err, amb = sol
        if tvec[2] <= 0:
            continue
        cc = c.reshape(4, 2)
        side = float(np.mean(np.linalg.norm(cc - np.roll(cc, 1, axis=0), axis=1)))
        out.append(MarkerObs(frame_idx, t, mid, int(pid), rvec, tvec, err, amb, side, cc))
    # if the same map id appears twice in a frame, keep the larger one (duplicate print)
    best = {}
    for o in out:
        if o.map_id not in best or o.side_px > best[o.map_id].side_px:
            best[o.map_id] = o
    return list(best.values()), rejected


def draw_overlay(img, obs, K, dist, L, extra_text=None):
    for o in obs:
        c = o.corners.astype(int)
        cv2.polylines(img, [c.reshape(-1, 1, 2)], True, (0, 255, 0), 2)
        cv2.drawFrameAxes(img, K, dist, o.rvec, o.tvec, L * 0.6, 2)
        p = tuple(c[0])
        cv2.putText(img, f"M{o.map_id} {np.linalg.norm(o.tvec):.2f}m", (p[0], max(p[1] - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f"M{o.map_id} {np.linalg.norm(o.tvec):.2f}m", (p[0], max(p[1] - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 255, 255), 1, cv2.LINE_AA)
    if extra_text:
        y = 20
        for line in extra_text:
            cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            y += 20
    return img


class H264Writer:
    """Browser-playable H.264 MP4 writer using imageio-ffmpeg; falls back to mp4v."""

    def __init__(self, path, fps, size):
        self.path = str(path)
        self.size = size
        self.w = None
        try:
            import imageio_ffmpeg

            self.gen = imageio_ffmpeg.write_frames(self.path, size, fps=fps, codec="libx264",
                                                   pix_fmt_in="bgr24", quality=None, bitrate=None, macro_block_size=1,
                                                   output_params=["-crf", "26", "-preset", "veryfast",
                                                                  "-movflags", "+faststart"])
            self.gen.send(None)
        except Exception:
            self.gen = None
            self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, img):
        if img.shape[1] != self.size[0] or img.shape[0] != self.size[1]:
            img = cv2.resize(img, self.size)
        if self.gen is not None:
            self.gen.send(np.ascontiguousarray(img))
        else:
            self.w.write(img)

    def close(self):
        if self.gen is not None:
            self.gen.close()
        if self.w is not None:
            self.w.release()


def frame_time(cap, i, fps):
    """Constant-rate timestamps for normal phone MP4s; container timestamps when the
    reported fps is unusable (browser WebM recordings are variable-rate)."""
    if 1.0 < fps < 240.0:
        return i / fps
    return cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0


def process_video(video_path, K, dist, L, id_mapper, dictionary="DICT_4X4_50",
                  annotated_path=None, max_time=None, progress=None):
    """Detect markers in every frame. Returns (observations, frame_times, stats)."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    detect = make_detector(dictionary)
    writer = None
    obs, times, rejected_all = [], [], []
    frames_with_det = 0
    t0 = time.time()
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = frame_time(cap, i, fps)
        if max_time is not None and t > max_time:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        o, rej = detect_frame(gray, detect, K, dist, L, i, t, id_mapper)
        rejected_all += [(i, r) for r in rej]
        if o:
            frames_with_det += 1
        obs += o
        times.append(t)
        if annotated_path is not None:
            if writer is None:
                writer = H264Writer(annotated_path, fps, (img.shape[1], img.shape[0]))
            draw_overlay(img, o, K, dist, L, [f"t={t:5.2f}s  frame {i}", "markers: " + (", ".join(f"M{x.map_id}" for x in o) or "none")])
            writer.write(img)
        if progress and i % 30 == 0:
            progress(i / max(n_frames, 1))
        i += 1
    cap.release()
    if writer:
        writer.close()
    dt = time.time() - t0
    stats = {
        "frames": i,
        "fps": fps if 1.0 < fps < 240.0 else (i / max(times[-1], 1e-6) if times else 30.0),
        "width": int(gray.shape[1]) if i else 0,
        "height": int(gray.shape[0]) if i else 0,
        "frames_with_detection": frames_with_det,
        "observations": len(obs),
        "rejected_detections": len(rejected_all),
        "rejected_ids": sorted({r for _, r in rejected_all}),
        "processing_s": dt,
        "processing_fps": i / dt if dt > 0 else None,
        "median_reproj_px": float(np.median([o.reproj_px for o in obs])) if obs else None,
    }
    return obs, np.array(times), stats
