# Visual–Inertial SLAM with ArUco Landmark Anchors

An indoor visual–inertial SLAM project that combines camera observations, inertial measurements, and known-size ArUco landmarks to estimate camera motion and build a persistent landmark map.

The implementation includes a visual front end, IMU preintegration, landmark-based pose constraints, a batch visual–inertial optimiser, map persistence, relocalisation utilities, synthetic benchmarks, and a Flask-based interface.

![System architecture](docs/figures/architecture.png)

## What the system does

1. **Detects fiducial landmarks:** detects ArUco marker IDs and corners, then estimates marker-to-camera poses using IPPE-square PnP.
2. **Estimates visual motion:** detects Shi–Tomasi features, tracks them with pyramidal Lucas–Kanade optical flow, validates tracks with forward–backward error, and estimates relative camera motion.
3. **Processes inertial measurements:** aligns camera and IMU timing, preintegrates gyroscope and linear-acceleration measurements between keyframes, and retains bias-correction Jacobians.
4. **Optimises the trajectory and map:** combines visual, inertial, gravity/tilt, and marker-observation residuals in a batch least-squares estimator using Levenberg–Marquardt optimisation.
5. **Persists and reuses maps:** saves marker poses and uncertainty information in a versioned JSON map with an integrity digest; provides fixed-map relocalisation utilities.
6. **Evaluates performance:** includes baseline comparisons, marker-outage analysis, structural checks, and synthetic experiments with known ground truth.

## Repository layout

```text
vislam/                 Core estimation and SLAM modules
  geometry.py           SO(3)/SE(3) operations and coordinate transforms
  dataio.py             Phyphox and browser-capture dataset loaders
  calibration.py        Camera intrinsics and camera–IMU calibration utilities
  aruco_frontend.py     ArUco detection, IPPE-square PnP and annotations
  vo_frontend.py        KLT visual odometry and relative-motion estimation
  imu.py                IMU preintegration and inertial baselines
  estimator.py          Batch visual–inertial estimator and uncertainty
  mapio.py              Persistent map serialization and integrity checks
  relocalize.py         Fixed-map relocalisation
  evaluation.py         Trajectory, map and structural evaluation
  simulation.py         Synthetic scenes and ground-truth benchmarks
  pipeline.py           End-to-end processing pipeline
  plots.py              Result visualisation
webapp/                 Flask application and browser interface
markers/                Printable DICT_4X4_50 marker images (IDs 0–6)
calibration/             Example camera calibration file
datasets/                User-provided recordings (not included)
results/simulation/     Included synthetic benchmark results and plots
 tests/                  Self-contained regression tests
 tools/                  Synthetic benchmark runner
 docs/                   Technical notes and architecture figure
```

## Getting started

Python 3.10–3.13 is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the regression tests

```bash
python tests/run_tests.py
```

The tests cover coordinate transforms, marker PnP, IMU preintegration, a synthetic SLAM loop, map persistence and relocalisation. The web API test also checks the Flask interface when Flask is installed.

### Run the synthetic benchmark

```bash
python tools/run_benchmark.py 5
```

This runs the five synthetic experiment families across five seeds and writes outputs under `results/simulation/`.

### Start the web interface

```bash
python webapp/server.py
```

Then open `http://localhost:5000`. On Windows, `run_app.bat` creates a virtual environment, installs dependencies and starts the app.

The repository intentionally does not include the private camera/IMU recording used during development. The application will start without a dataset; add your own recording under `datasets/` to run the real-data pipeline.

## Processing your own recording

The pipeline accepts two dataset formats:

- **Phyphox:** separate gyroscope, accelerometer and optional linear-acceleration CSV exports, plus a video.
- **Browser capture:** a video and an `imu.csv` recorded by the phone-capture page using a common browser clock.

See [`datasets/README.md`](datasets/README.md) and the example manifests in [`docs/examples/`](docs/examples/). The processing command is:

```bash
python -m vislam.pipeline --dataset datasets/my_session
```

The example calibration in `calibration/camera_calibration.npz` is camera-mode specific. Replace it with a calibration for the camera, resolution, orientation and crop used in your recording. See [`calibration/README.md`](calibration/README.md).

## Results and limitations

The included benchmark outputs are **synthetic** and use simulated ground truth. A separate private real-world recording was also processed during development; its raw video, sensor logs, room-specific map, generated replay and course-submission documents have been omitted from this public copy for privacy. A summary of the real-data evaluation and its caveats is in [`docs/RESULTS_AND_LIMITATIONS.md`](docs/RESULTS_AND_LIMITATIONS.md).

Real-world position errors reported during development were measured against marker-derived reference poses, **not surveyed ground truth**. The real recording was an open-loop walk and did not demonstrate a physical revisit/loop closure. Synthetic loop-closure and repeat-run relocalisation results must not be presented as real-world trials.

## Privacy and safe use

- Raw videos, sensor CSVs, user-created datasets, local results, logs, and generated captures are excluded by `.gitignore`.
- Do not commit personal recordings, device identifiers, local IP addresses, Wi-Fi details, credentials, or private maps.
- The HTTPS capture page is intended for a trusted local network. The Flask development server has no authentication; do not expose it directly to the public internet.
- The repository does not include student names, student IDs, personal file paths, or course-submission PDFs.

## Notes

This repository does not include a `LICENSE` file. Add a license only after deciding which reuse permissions you want to grant.
