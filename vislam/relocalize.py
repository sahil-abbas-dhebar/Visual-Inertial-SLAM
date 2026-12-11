"""Map-based relocalisation.

Single-frame relocalisation (no prior):  T_W_C = T_W_M (T_C_M)^-1 for every
detected marker with a known map pose. With several markers the candidates are
fused by a robust medoid + consensus gate (translation < 0.15 m, rotation
< 10 deg) and averaged.

Continuous map-based localisation of a new run: the same back end as SLAM is
solved with all marker poses *fixed* to the saved map, so IMU/VO carry the pose
through marker-free segments.
"""
from __future__ import annotations

import numpy as np

from .geometry import inv_T, make_T, log_so3, project_to_SO3


def relocalize_frame(obs_list, map_T, t_gate=0.15, r_gate_deg=10.0):
    cands, ids = [], []
    for o in obs_list:
        if o["id"] in map_T:
            cands.append(map_T[o["id"]] @ inv_T(make_T(o["R"], o["t"])))
            ids.append(o["id"])
    if not cands:
        return None
    if len(cands) == 1:
        return {"T": cands[0], "ids": ids, "inliers": 1, "confidence": "single-marker"}
    P = np.array([c[:3, 3] for c in cands])
    D = np.linalg.norm(P[:, None] - P[None], axis=2).sum(1)
    med = cands[int(np.argmin(D))]
    inl = [c for c in cands
           if np.linalg.norm(c[:3, 3] - med[:3, 3]) < t_gate
           and np.degrees(np.linalg.norm(log_so3(med[:3, :3].T @ c[:3, :3]))) < r_gate_deg]
    p = np.mean([c[:3, 3] for c in inl], axis=0)
    R = project_to_SO3(np.mean([c[:3, :3] for c in inl], axis=0))
    return {"T": make_T(R, p), "ids": ids, "inliers": len(inl),
            "confidence": "multi-marker-consensus" if len(inl) > 1 else "multi-marker-disagree"}


def relocalize_session(sess, map_T):
    """Per-keyframe relocalisation against a saved map (no temporal prior)."""
    by_k = {}
    for o in sess.obs:
        by_k.setdefault(o["k"], []).append(o)
    rows = []
    first = None
    for k in range(len(sess.kf_t)):
        r = relocalize_frame(by_k.get(k, []), map_T)
        if r is not None and first is None:
            first = k
        rows.append(r)
    n_loc = sum(r is not None for r in rows)
    return rows, {
        "keyframes": len(rows),
        "localized_keyframes": n_loc,
        "fraction_localized": n_loc / max(len(rows), 1),
        "time_to_first_relocalization_s": None if first is None else float(sess.kf_t[first] - sess.kf_t[0]),
        "known_ids_seen": sorted({o["id"] for o in sess.obs if o["id"] in map_T}),
        "unknown_ids_seen": sorted({o["id"] for o in sess.obs if o["id"] not in map_T}),
    }
