# Technical overview

## Coordinate frames and state

The estimator uses camera keyframes and marker landmarks. A keyframe carries orientation, position and velocity; shared state variables include gyroscope bias, accelerometer bias and marker poses in the world/map frame.

At keyframe \(k\), the motion state is represented conceptually as:

\[
 x_k = \{R_k, p_k, v_k\}
\]

where \(R_k\) is orientation, \(p_k\) is position and \(v_k\) is velocity. The full optimisation state also contains sensor biases and estimated marker poses.

## Processing stages

### 1. ArUco detection and PnP

The ArUco front end detects marker IDs and image corners. Known marker size and camera intrinsics provide the 3D-to-2D correspondences used by IPPE-square PnP to estimate the marker pose relative to the camera. Reprojection error and a pose-ambiguity measure are retained for weighting and diagnostics.

### 2. Visual odometry

The visual front end detects Shi–Tomasi corners and tracks them with pyramidal Lucas–Kanade optical flow. Forward–backward tracking checks reject inconsistent correspondences. The surviving tracks support relative rotation and translation-direction estimation. Monocular visual odometry alone does not determine metric translation scale.

### 3. Camera–IMU alignment and preintegration

Camera and IMU measurements are aligned in time and related through a camera-to-body rotation convention. Gyroscope samples are integrated into relative rotation. The gravity-removed linear-acceleration stream is integrated into velocity and position increments between keyframes. Bias Jacobians support first-order correction when the estimated biases change.

### 4. Batch visual–inertial estimation

The estimator builds residuals for inertial rotation, velocity and position, gravity/tilt, marker observations, visual translation direction and priors. It minimises a weighted nonlinear least-squares objective using Levenberg–Marquardt updates. A proposed update is accepted when it produces a finite, lower cost; otherwise it is rejected and the optimiser adjusts its damping and tries another step, subject to stopping criteria.

The implementation approximates state covariance from the weighted residual Jacobian. This is an approximate local covariance around the optimised solution, not a full IMU preintegration covariance propagation model.

### 5. Map persistence and relocalisation

Estimated marker poses are stored in a versioned JSON map. The map serialization includes an integrity digest to detect accidental modification. The relocalisation utility estimates a camera pose from observations of markers already present in a fixed map.

### 6. Evaluation and visualisation

The evaluation utilities compare the proposed estimator with inertial, visual-only and causal-filter baselines; inspect structural consistency; measure trajectory and map metrics; and evaluate marker-outage scenarios. Synthetic experiments are run with simulator ground truth. Real recordings can be processed separately by supplying a dataset.

## Main implementation files

| File | Responsibility |
|---|---|
| `vislam/geometry.py` | Rotation, rigid-transform and gravity-aligned-frame operations |
| `vislam/dataio.py` | Phyphox and browser-capture data loading |
| `vislam/calibration.py` | Camera intrinsics and camera–IMU timing/rotation calibration |
| `vislam/aruco_frontend.py` | Marker detection, PnP and annotation |
| `vislam/vo_frontend.py` | Feature detection, KLT tracking and visual odometry |
| `vislam/imu.py` | IMU preintegration and inertial baseline |
| `vislam/estimator.py` | State layout, residuals, weighted optimisation and covariance approximation |
| `vislam/mapio.py` | Persistent map save/load and integrity checking |
| `vislam/relocalize.py` | Fixed-map camera relocalisation |
| `vislam/evaluation.py` | Baselines, trajectory metrics and structural checks |
| `vislam/simulation.py` | Synthetic environment and benchmark experiments |
| `vislam/pipeline.py` | End-to-end processing orchestration |
| `webapp/server.py` | Flask API, capture, processing and result endpoints |

## Interpretation cautions

An implemented feature, a feature executed on a particular dataset, and a feature validated against independent ground truth are different claims. State the evidence category when presenting results. In particular, a marker-derived reference is not equivalent to surveyed ground truth, and a synthetic loop-closure experiment is not a physical revisit.
