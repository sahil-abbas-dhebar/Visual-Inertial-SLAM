# Results and limitations

## Synthetic benchmark

The tracked `results/simulation/benchmark.json` contains five experiment families, each evaluated over five seeds with simulated ground truth. The table below reports the proposed VI-SLAM method's mean absolute trajectory error (ATE RMSE) and standard deviation across seeds.

| Experiment | Scenario | ATE RMSE (m), mean ± std |
|---|---|---:|
| E1 | Simple path | 0.109 ± 0.026 |
| E2 | Marker-loss path | 0.166 ± 0.049 |
| E3 | Closed loop with revisit | 0.136 ± 0.034 |
| E4 | Repeat run against a saved map | 0.171 ± 0.055 |
| E5 | Difficult sensing conditions | 0.213 ± 0.068 |

These are **simulation results**, not physical robot or phone trials. Their ground truth is available to the simulator and should not be compared directly with real-world marker-reference errors.

## Private real-recording summary

A separate indoor phone recording was processed during development. Its raw video, sensor logs, room-specific marker map, pose trajectory, annotated video and detailed per-frame outputs are intentionally not included in this public repository.

The development run reported 1,032 video frames, 344 camera keyframes, seven mapped markers and an estimated path length of approximately 6.96 m. The proposed estimator's position RMSE was approximately 0.029 m **against marker-derived reference poses**. This is not an independently surveyed ground-truth accuracy measurement; the same marker observations contribute to the estimator and to the reference construction.

The estimator also reported six marker-free intervals, with the longest approximately 3.9 s. Those results indicate how the implemented estimator behaved on that recording; they do not establish general performance across devices or environments.

## Limitations to state clearly

- No surveyed ground truth was available for the real recording.
- The real sequence was an open-loop walk; it did not demonstrate a physical revisit or real loop closure.
- The synthetic closed-loop and repeat-run experiments are simulation-only.
- Monocular visual odometry does not provide metric translation scale on its own. Metric constraints come from known-size markers and inertial modelling.
- The current inertial model uses the device-provided gravity-removed linear-acceleration channel for translational preintegration. Its filtering, lag and bias characteristics depend on the phone sensor stack.
- Camera–IMU lever-arm effects are neglected in the current model, and calibration quality affects the resulting trajectory.
- Reported state covariance is an approximation derived from the optimisation Jacobian, not a full propagated preintegration covariance model.

When presenting results, separate source-code implementation, successful execution, and experimental validation. An implemented experiment is not evidence that a corresponding physical trial was performed.
