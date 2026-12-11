# Local datasets

This directory is intentionally empty in the public repository. Add your own dataset as a subdirectory, for example `datasets/my_session/`.

Supported formats:

- **Phyphox:** `dataset.json`, a video file, `Gyroscope.csv`, `Accelerometer.csv`, and optionally `Linear Acceleration.csv`.
- **Browser capture:** `dataset.json`, a video file, and `imu.csv` with columns `t,ax,ay,az,lax,lay,laz,gx,gy,gz`.

See `docs/examples/` for manifest templates. The default `.gitignore` excludes dataset contents so personal recordings are not accidentally committed. Keep raw videos and sensor logs local unless you have deliberately anonymised them and have permission to publish them.
