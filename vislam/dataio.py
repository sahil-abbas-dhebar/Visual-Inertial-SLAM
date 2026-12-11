"""Dataset loading.

A dataset is a folder containing a ``dataset.json`` manifest plus raw files.
Two raw formats are supported:

* ``phyphox`` – tab-separated CSVs exported by the phyphox app
  (Gyroscope.csv, Accelerometer.csv, Linear Acceleration.csv, time.csv) and a
  separately recorded video started at the same time.
* ``browser`` – files produced by the web app's phone-capture page
  (imu.csv with columns t,ax,ay,az,lax,lay,laz,gx,gy,gz and a video file whose
  first frame is at ``video_t0`` on the same browser clock).

Everything is converted to a common :class:`ImuData` structure in the Android
device frame (x right, y up, z out of the screen), SI units.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ImuData:
    t: np.ndarray            # (N,) seconds on the IMU clock
    gyro: np.ndarray         # (N,3) rad/s, device frame
    acc: np.ndarray          # (N,3) m/s^2 specific force incl. gravity
    linacc: np.ndarray       # (N,3) m/s^2 gravity-removed (resampled to t)
    source: str = ""

    @property
    def rate_hz(self) -> float:
        return float(1.0 / np.median(np.diff(self.t)))

    @property
    def gravity(self) -> np.ndarray:
        """Gravity-direction measurement (acc - linear acc), device frame."""
        return self.acc - self.linacc


@dataclass
class Dataset:
    root: Path
    manifest: dict
    imu: ImuData | None
    video_path: Path | None
    calibration_path: Path
    notes: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.manifest.get("name", self.root.name)

    @property
    def marker_length(self) -> float:
        return float(self.manifest.get("marker", {}).get("length_m", 0.16))

    @property
    def dictionary(self) -> str:
        return self.manifest.get("marker", {}).get("dictionary", "DICT_4X4_50")

    def map_id(self, printed_id: int, t: float) -> int:
        """Apply optional printed-ID -> map-ID remapping (legacy duplicate prints)."""
        for rule in self.manifest.get("marker", {}).get("id_remap", []):
            if int(rule["printed_id"]) == int(printed_id) and t >= float(rule.get("after_s", 0.0)):
                return int(rule["map_id"])
        allowed = self.manifest.get("marker", {}).get("valid_ids")
        if allowed is not None and int(printed_id) not in [int(a) for a in allowed]:
            return -1
        return int(printed_id)

    @property
    def max_time_s(self):
        v = self.manifest.get("max_time_s")
        return None if v is None else float(v)


def _read_phyphox(path: Path) -> np.ndarray:
    df = pd.read_csv(path, sep=None, engine="python")
    return df.to_numpy(dtype=float)


def _resample(t_src, x_src, t_dst):
    return np.column_stack([np.interp(t_dst, t_src, x_src[:, i]) for i in range(x_src.shape[1])])


def lowpass_gravity(t, acc, tau=0.5):
    """First-order complementary low-pass estimate of gravity (fallback when
    no linear-acceleration channel exists). Forward-backward to avoid lag."""
    g = acc.copy()
    for i in range(1, len(t)):
        a = (t[i] - t[i - 1]) / (tau + (t[i] - t[i - 1]))
        g[i] = g[i - 1] + a * (acc[i] - g[i - 1])
    gb = g.copy()
    for i in range(len(t) - 2, -1, -1):
        a = (t[i + 1] - t[i]) / (tau + (t[i + 1] - t[i]))
        gb[i] = gb[i + 1] + a * (g[i] - gb[i + 1])
    return gb


def load_imu_phyphox(root: Path, files: dict) -> ImuData:
    g = _read_phyphox(root / files.get("gyroscope", "Gyroscope.csv"))
    a = _read_phyphox(root / files.get("accelerometer", "Accelerometer.csv"))
    t = g[:, 0]
    acc = _resample(a[:, 0], a[:, 1:4], t)
    la_file = root / files.get("linear_acceleration", "Linear Acceleration.csv")
    if la_file.exists():
        la = _read_phyphox(la_file)
        linacc = _resample(la[:, 0], la[:, 1:4], t)
    else:
        linacc = acc - lowpass_gravity(t, acc)
    return ImuData(t=t, gyro=g[:, 1:4], acc=acc, linacc=linacc, source="phyphox")


def load_imu_browser(root: Path, files: dict) -> ImuData:
    df = pd.read_csv(root / files.get("imu", "imu.csv"))
    df = df.sort_values("t").drop_duplicates("t")
    t = df["t"].to_numpy(float)
    gyro = df[["gx", "gy", "gz"]].to_numpy(float)
    acc = df[["ax", "ay", "az"]].to_numpy(float)
    if {"lax", "lay", "laz"} <= set(df.columns) and np.isfinite(df[["lax", "lay", "laz"]].to_numpy()).all():
        linacc = df[["lax", "lay", "laz"]].to_numpy(float)
    else:
        linacc = acc - lowpass_gravity(t, acc)
    return ImuData(t=t, gyro=gyro, acc=acc, linacc=linacc, source="browser")


def load_dataset(root: str | Path) -> Dataset:
    root = Path(root).resolve()
    man_path = root / "dataset.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {"name": root.name}
    fmt = manifest.get("format", "phyphox")
    files = manifest.get("files", {})
    imu = None
    try:
        if fmt == "browser":
            imu = load_imu_browser(root, files)
        elif (root / files.get("gyroscope", "Gyroscope.csv")).exists():
            imu = load_imu_phyphox(root, files)
    except Exception as exc:  # keep visual-only datasets usable
        manifest.setdefault("load_warnings", []).append(f"IMU not loaded: {exc}")
    video = files.get("video")
    video_path = root / video if video else None
    if video_path is None or not video_path.exists():
        vids = sorted(list(root.glob("*.mp4")) + list(root.glob("*.webm")) + list(root.glob("*.mov")))
        video_path = vids[0] if vids else None
    calib = manifest.get("calibration", "calibration/camera_calibration.npz")
    calib_path = (PROJECT_ROOT / calib) if not Path(calib).is_absolute() else Path(calib)
    if not calib_path.exists():
        calib_path = root / Path(calib).name
    return Dataset(root=root, manifest=manifest, imu=imu, video_path=video_path, calibration_path=calib_path)


def list_datasets(base: Path | None = None) -> list[Path]:
    base = base or PROJECT_ROOT / "datasets"
    return sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith("."))
