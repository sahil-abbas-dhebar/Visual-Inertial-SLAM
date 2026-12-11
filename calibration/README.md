# Camera calibration

`camera_calibration.npz` is an example checkerboard calibration for one 1080×1920 camera mode. It contains intrinsic parameters and distortion coefficients only; capture timestamps have been removed from the public copy.

It is **not a universal calibration**. Recalibrate for the camera and mode used in your own dataset, especially if the lens, resolution, orientation, zoom, or crop differs. The pipeline checks the calibration aspect ratio before scaling the intrinsic matrix.
