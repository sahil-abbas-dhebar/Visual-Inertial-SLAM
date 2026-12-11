"""VI-SLAM Studio - web interface for the IE415 project.

    python webapp/server.py                 # http://localhost:5000
    python webapp/server.py --https         # also serves the phone-capture page over HTTPS

Tabs: Acquire (phone capture, live webcam, import) | Process | Map & replay |
Diagnostics | Relocalise | Benchmark | Requirements.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import socket
import sys
import threading
import time
import traceback
import uuid
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vislam.dataio import list_datasets, load_dataset  # noqa: E402
from vislam.estimator import Options  # noqa: E402

DATASETS = ROOT / "datasets"
RESULTS = ROOT / "results"
app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024
JOBS: dict[str, dict] = {}
SAFE = re.compile(r"^[A-Za-z0-9_.-]+$")


def safe_name(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(s).name).strip("._")
    return s or "dataset"


def check(name):
    if not SAFE.match(name or ""):
        abort(400, "bad name")
    return name


# ---------------------------------------------------------------- pages
@app.route("/")
def index():
    return send_from_directory(Path(__file__).parent / "templates", "index.html")


@app.route("/capture")
def capture_page():
    return send_from_directory(Path(__file__).parent / "templates", "capture.html")


@app.route("/results/<name>/<path:fn>")
def result_file(name, fn):
    check(name)
    return send_from_directory(RESULTS / name, fn, conditional=True)


@app.route("/dataset-file/<name>/<path:fn>")
def dataset_file(name, fn):
    check(name)
    return send_from_directory(DATASETS / name, fn, conditional=True)


# ---------------------------------------------------------------- datasets
def dataset_status(path: Path) -> dict:
    info = {"name": path.name, "files": sorted(p.name for p in path.iterdir() if p.is_file())}
    try:
        ds = load_dataset(path)
        info["title"] = ds.manifest.get("title", path.name)
        info["format"] = ds.manifest.get("format", "phyphox")
        info["device"] = ds.manifest.get("device")
        info["marker"] = ds.manifest.get("marker", {})
        if ds.imu is not None:
            imu = ds.imu
            info["imu"] = {"ok": True, "rate_hz": round(imu.rate_hz, 1), "samples": int(len(imu.t)),
                           "duration_s": round(float(imu.t[-1] - imu.t[0]), 2),
                           "gyro_rms_rad_s": round(float(np.sqrt(np.mean(imu.gyro ** 2))), 3),
                           "acc_norm_mean": round(float(np.mean(np.linalg.norm(imu.acc, axis=1))), 3),
                           "linear_acc": True}
        else:
            info["imu"] = {"ok": False}
        if ds.video_path is not None and ds.video_path.exists():
            import cv2
            cap = cv2.VideoCapture(str(ds.video_path))
            info["camera"] = {"ok": cap.isOpened(), "file": ds.video_path.name,
                              "width": int(cap.get(3)), "height": int(cap.get(4)),
                              "fps": round(cap.get(5), 2), "frames": int(cap.get(7)),
                              "duration_s": round(cap.get(7) / max(cap.get(5), 1e-6), 2)}
            cap.release()
        else:
            info["camera"] = {"ok": False}
        info["calibration"] = {"ok": ds.calibration_path.exists(), "file": str(ds.calibration_path.relative_to(ROOT))
                               if ds.calibration_path.exists() else None}
        if info["imu"].get("ok") and info["camera"].get("ok"):
            info["sync"] = {"imu_minus_video_duration_s": round(info["imu"]["duration_s"] - info["camera"]["duration_s"], 2)}
    except Exception as exc:
        info["error"] = str(exc)
    info["processed"] = (RESULTS / path.name / "results.json").exists()
    info["has_map"] = (RESULTS / path.name / "map.json").exists()
    return info


@app.route("/api/datasets")
def api_datasets():
    return jsonify([dataset_status(p) for p in list_datasets(DATASETS)])


@app.route("/api/maps")
def api_maps():
    return jsonify(sorted(p.parent.name for p in RESULTS.glob("*/map.json")))


@app.route("/api/results/<name>")
def api_results(name):
    check(name)
    f = RESULTS / name / "results.json"
    if not f.exists():
        abort(404)
    return Response(f.read_text(), mimetype="application/json")


@app.route("/api/benchmark")
def api_benchmark():
    out = {}
    f = RESULTS / "simulation" / "benchmark.json"
    if f.exists():
        out["simulation"] = json.loads(f.read_text())
    for n in ["screen_tests", "robustness"]:
        g = RESULTS / "detector" / f"{n}.json"
        if g.exists():
            out[n] = json.loads(g.read_text())
    for s in RESULTS.glob("*/sensitivity.json"):
        out["sensitivity"] = json.loads(s.read_text())
        break
    return jsonify(out)


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Create a dataset from uploaded files or a ZIP (zip-slip safe)."""
    name = safe_name(request.form.get("name") or f"upload_{time.strftime('%Y%m%d_%H%M%S')}")
    dest = DATASETS / name
    dest.mkdir(parents=True, exist_ok=True)
    allowed = {".csv", ".mp4", ".webm", ".mov", ".json", ".npz", ".txt"}
    saved = []
    for f in request.files.getlist("files"):
        fn = Path(f.filename or "").name
        if fn.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(f.read())) as z:
                for m in z.infolist():
                    base = Path(m.filename).name
                    if m.is_dir() or not base or Path(base).suffix.lower() not in allowed:
                        continue
                    target = (dest / base).resolve()
                    if dest.resolve() not in target.parents:
                        continue
                    target.write_bytes(z.read(m))
                    saved.append(base)
        elif Path(fn).suffix.lower() in allowed:
            f.save(dest / fn)
            saved.append(fn)
    man = dest / "dataset.json"
    if not man.exists():
        vids = [s for s in saved if Path(s).suffix.lower() in {".mp4", ".webm", ".mov"}]
        manifest = {"name": name, "title": request.form.get("title") or name,
                    "format": "browser" if "imu.csv" in saved else "phyphox",
                    "files": {"video": vids[0] if vids else None},
                    "calibration": "calibration/camera_calibration.npz",
                    "camera_imu": {"R_B_C": "android_rear_portrait", "time_offset_s": "auto"},
                    "marker": {"dictionary": "DICT_4X4_50", "length_m": float(request.form.get("marker_length") or 0.16),
                               "valid_ids": list(range(0, 10))}}
        man.write_text(json.dumps(manifest, indent=2))
    return jsonify({"dataset": name, "saved": saved})


@app.route("/api/capture/upload", methods=["POST"])
def api_capture_upload():
    """Receives a phone-browser recording: video blob + IMU CSV + metadata."""
    name = safe_name(request.form.get("name") or f"phone_{time.strftime('%Y%m%d_%H%M%S')}")
    dest = DATASETS / name
    dest.mkdir(parents=True, exist_ok=True)
    meta = json.loads(request.form.get("meta") or "{}")
    vid = request.files.get("video")
    vname = "video." + ("mp4" if "mp4" in (vid.mimetype or "") else "webm")
    vid.save(dest / vname)
    (dest / "imu.csv").write_text(request.form.get("imu", ""))
    manifest = {
        "name": name, "title": f"Phone browser capture {time.strftime('%Y-%m-%d %H:%M')}",
        "format": "browser", "device": meta.get("userAgent"),
        "files": {"video": vname, "imu": "imu.csv"},
        "calibration": "calibration/camera_calibration.npz",
        "camera_imu": {"R_B_C": "android_rear_portrait", "time_offset_s": "auto"},
        "marker": {"dictionary": "DICT_4X4_50", "length_m": float(meta.get("marker_length", 0.16)),
                   "valid_ids": list(range(0, 10))},
        "capture_meta": meta,
        "notes": "Captured with the VI-SLAM Studio phone page. IMU and video share the browser clock "
                 "(performance.now). Calibrate this phone's camera before metric use.",
    }
    (dest / "dataset.json").write_text(json.dumps(manifest, indent=2))
    return jsonify({"dataset": name, "imu_rows": manifest and len((dest / "imu.csv").read_text().splitlines()) - 1})


# ---------------------------------------------------------------- jobs
def _run_job(jid, dataset, relocalize_map=None, outage=True, sigma_bg=None):
    job = JOBS[jid]

    def log(msg):
        job["log"].append(f"{time.strftime('%H:%M:%S')}  {msg}")

    try:
        from vislam import pipeline
        opt = Options()
        if sigma_bg:
            opt = replace(opt, sigma_bg=float(sigma_bg))
        out = None
        if relocalize_map:
            out = RESULTS / f"{dataset}__reloc_{relocalize_map}"
        pipeline.run(DATASETS / dataset, out_dir=out, opt=opt, outage=outage, log=log,
                     relocalize_map=(RESULTS / relocalize_map / "map.json") if relocalize_map else None)
        job["result"] = out.name if out else dataset
        job["status"] = "done"
    except Exception as exc:
        log("ERROR: " + str(exc))
        job["log"].append(traceback.format_exc())
        job["status"] = "error"


@app.route("/api/process", methods=["POST"])
def api_process():
    body = request.get_json(force=True)
    dataset = check(body.get("dataset"))
    reloc = body.get("relocalize_map")
    if reloc:
        check(reloc)
    jid = uuid.uuid4().hex[:8]
    JOBS[jid] = {"id": jid, "dataset": dataset, "status": "running", "log": [], "started": time.time()}
    threading.Thread(target=_run_job, args=(jid, dataset, reloc, bool(body.get("outage", True)), body.get("sigma_bg")),
                     daemon=True).start()
    return jsonify({"job": jid})


@app.route("/api/jobs/<jid>")
def api_job(jid):
    if jid not in JOBS:
        abort(404)
    j = JOBS[jid]
    return jsonify({**j, "elapsed_s": round(time.time() - j["started"], 1)})


# ---------------------------------------------------------------- live webcam
class Live:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.frame = None
        self.state = {}
        self.map_T = None
        self.recording = None
        self.thread = None

    def start(self, cam_index=0, map_name=None, marker_length=0.16):
        if self.running:
            return
        self.map_T = None
        if map_name:
            from vislam.mapio import load_map
            _, self.map_T = load_map(RESULTS / map_name / "map.json")
        self.running = True
        self.thread = threading.Thread(target=self._loop, args=(cam_index, marker_length), daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def _loop(self, cam_index, L):
        import cv2
        from vislam.aruco_frontend import draw_overlay, make_detector, solve_marker_pose
        from vislam.geometry import exp_so3, inv_T, make_T
        from vislam.relocalize import relocalize_frame
        cap = cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            self.state = {"error": f"camera {cam_index} could not be opened"}
            self.running = False
            return
        det = make_detector("DICT_4X4_50")
        K = None
        n, t0 = 0, time.time()
        while self.running:
            ok, img = cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            h, w = img.shape[:2]
            if K is None:
                f = 0.9 * w  # approximate webcam focal length (~58 deg HFOV) unless calibrated
                K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
                dist = np.zeros(5)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            c, ids, _ = det(gray)
            obs = []
            from vislam.aruco_frontend import MarkerObs
            if ids is not None:
                for cc, i in zip(c, np.ravel(ids)):
                    s = solve_marker_pose(cc, K, dist, L)
                    if s:
                        obs.append(MarkerObs(n, time.time() - t0, int(i), int(i), s[0], s[1], s[2], s[3], 0, cc.reshape(4, 2)))
            draw_overlay(img, obs, K, dist, L, [f"live  {len(obs)} marker(s)"])
            pose = None
            if self.map_T and obs:
                r = relocalize_frame([dict(id=o.map_id, R=exp_so3(o.rvec), t=o.tvec) for o in obs], self.map_T)
                if r:
                    pose = {"xyz": r["T"][:3, 3].round(3).tolist(), "ids": r["ids"], "confidence": r["confidence"]}
            if self.recording is not None:
                self.recording["writer"].write(img)
                self.recording["frames"] += 1
            n += 1
            with self.lock:
                self.frame = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
                self.state = {"fps": round(n / max(time.time() - t0, 1e-6), 1), "frames": n,
                              "markers": [{"id": o.map_id, "dist_m": round(float(np.linalg.norm(o.tvec)), 3)} for o in obs],
                              "pose_in_map": pose, "recording": self.recording is not None,
                              "resolution": [w, h]}
        cap.release()
        if self.recording:
            self.stop_recording()

    def start_recording(self):
        import cv2
        if self.recording is not None or self.frame is None:
            return None
        name = f"webcam_{time.strftime('%Y%m%d_%H%M%S')}"
        d = DATASETS / name
        d.mkdir(parents=True, exist_ok=True)
        w, h = self.state.get("resolution", [640, 480])
        wr = cv2.VideoWriter(str(d / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        self.recording = {"name": name, "writer": wr, "frames": 0}
        (d / "dataset.json").write_text(json.dumps({"name": name, "title": "Laptop webcam recording (visual only)",
                                                    "format": "video_only", "files": {"video": "video.mp4"},
                                                    "marker": {"dictionary": "DICT_4X4_50", "length_m": 0.16}}, indent=2))
        return name

    def stop_recording(self):
        if self.recording:
            self.recording["writer"].release()
            n = self.recording["name"]
            self.recording = None
            return n


LIVE = Live()


@app.route("/api/live/start", methods=["POST"])
def live_start():
    b = request.get_json(force=True) or {}
    LIVE.start(int(b.get("camera", 0)), b.get("map"), float(b.get("marker_length", 0.16)))
    return jsonify({"ok": True})


@app.route("/api/live/stop", methods=["POST"])
def live_stop():
    LIVE.stop()
    return jsonify({"ok": True})


@app.route("/api/live/record", methods=["POST"])
def live_record():
    b = request.get_json(force=True) or {}
    if b.get("on"):
        return jsonify({"dataset": LIVE.start_recording()})
    return jsonify({"dataset": LIVE.stop_recording()})


@app.route("/api/live/state")
def live_state():
    return jsonify({"running": LIVE.running, **LIVE.state})


@app.route("/api/live/stream")
def live_stream():
    def gen():
        while LIVE.running:
            with LIVE.lock:
                f = LIVE.frame
            if f:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n"
            time.sleep(0.04)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/info")
def api_info():
    ip = "127.0.0.1"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
    except Exception:
        pass
    return jsonify({"lan_ip": ip, "https_port": app.config.get("HTTPS_PORT"), "port": app.config.get("PORT")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--https", action="store_true", help="serve over HTTPS (needed for phone camera/IMU access)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    app.config["PORT"] = a.port
    if not a.no_browser:
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f"{'https' if a.https else 'http'}://localhost:{a.port}")).start()
    if a.https:
        app.config["HTTPS_PORT"] = a.port
        app.run(host="0.0.0.0", port=a.port, ssl_context="adhoc", threaded=True)
    else:
        app.run(host="0.0.0.0", port=a.port, threaded=True)


if __name__ == "__main__":
    main()
