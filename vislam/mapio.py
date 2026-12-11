"""Persistent marker map (JSON) with integrity digest.

Schema (version 3):
{
  "schema_version": 3, "frame": "W (gravity aligned, z up, origin = anchor marker centre)",
  "transform_convention": "T_W_M maps marker coordinates into W",
  "anchor_id": 0, "marker_length_m": 0.16, "dictionary": "DICT_4X4_50",
  "markers": {"<id>": {"T_W_M": 4x4, "cov_pos_m2": 3x3 | null, "cov_rot_rad2": 3x3 | null,
                        "observations": n, "status": "anchor|estimated"}},
  "source": {...}, "created": iso time, "digest": sha256 of the canonical content
}
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone

import numpy as np


def _canon(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def _check_T(T):
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9):
        raise ValueError("not a homogeneous 4x4 transform")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or np.linalg.det(R) < 0.99:
        raise ValueError("rotation block is not in SO(3)")
    return T


def build_map(sol, marker_length, dictionary, obs_counts, covs=None, source=None):
    markers = {}
    for i, T in sorted(sol["map"].items()):
        c = covs.get(i) if covs else None
        markers[str(int(i))] = {
            "T_W_M": np.round(np.asarray(T), 9).tolist(),
            "cov_rot_rad2": None if c is None else np.round(c[:3, :3], 12).tolist(),
            "cov_pos_m2": None if c is None else np.round(c[3:, 3:], 12).tolist(),
            "observations": int(obs_counts.get(i, 0)),
            "status": "anchor" if i == sol.get("anchor") else "estimated",
        }
    return {
        "schema_version": 3,
        "frame": "W: gravity aligned (z up), origin at anchor marker centre, x = horizontal projection of anchor x axis",
        "transform_convention": "T_W_M maps homogeneous marker-frame coordinates into W (metres)",
        "anchor_id": int(sol["anchor"]) if sol.get("anchor") is not None else None,
        "marker_length_m": float(marker_length),
        "dictionary": dictionary,
        "markers": markers,
        "source": source or {},
    }


def save_map(m, path):
    body = {k: v for k, v in m.items() if k not in ("digest", "created")}
    for v in body["markers"].values():
        _check_T(v["T_W_M"])
    out = dict(body)
    out["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out["digest"] = hashlib.sha256(_canon(body).encode()).hexdigest()
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, path)
    return out


def load_map(path, verify=True):
    with open(path) as f:
        m = json.load(f)
    if verify and "digest" in m:
        body = {k: v for k, v in m.items() if k not in ("digest", "created")}
        if hashlib.sha256(_canon(body).encode()).hexdigest() != m["digest"]:
            raise ValueError(f"Map digest mismatch: {path} was modified or corrupted")
    T = {int(i): _check_T(v["T_W_M"]) for i, v in m["markers"].items()}
    return m, T
