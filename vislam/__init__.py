"""IE415 Visual-Inertial SLAM with ArUco landmark anchors.

Package layout
--------------
geometry      SO(3)/SE(3) helpers (vectorised, scipy Rotation based)
dataio        dataset loading (phyphox-style CSVs, video, dataset.json)
calibration   intrinsics scaling, camera-IMU time offset + rotation estimation
aruco_frontend ArUco detection, PnP, annotated video
vo_frontend   ORB monocular visual odometry (relative rotation + direction)
imu           bias/gravity estimation, preintegration, IMU-only baseline
estimator     sliding-batch factor-graph VI-SLAM with marker landmarks
mapio         persistent marker-map save/load (+ integrity digest)
relocalize    localisation of a new session against a saved map
evaluation    ATE/RPE/drift metrics, map-consistency, outage experiments
simulation    synthetic room with ground truth for the 5 handout experiments
pipeline      end-to-end orchestration (CLI: python -m vislam.pipeline)
"""

__version__ = "3.0.0"
