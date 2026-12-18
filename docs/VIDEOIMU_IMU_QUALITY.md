# VideoIMUCapture IMU quality audit

This stage consumes the JSON report from \`src/import_videoimu_metadata.py\`.
It measures sample cadence and raw vector statistics. It does not integrate
the IMU into a trajectory and must not be treated as a camera-pose source.

## Run

    python -m src.import_videoimu_metadata --protobuf capture/video_meta.pb3 --output work/videoimu_metadata.json
    python -m src.analyze_videoimu_imu --metadata-report work/videoimu_metadata.json --output work/imu_quality.json

## Checks

- Strictly increasing timestamps and finite 3-axis gyro/accelerometer samples.
- Median, mean, 95th percentile and maximum sample intervals.
- Measured rate compared with the advertised rate, without silently replacing
  actual timestamps with a nominal fixed rate.
- Timestamp gaps detected relative to the median interval.
- Android gyro/accelerometer accuracy enum counts and low/unreliable warnings.
- Per-axis raw mean, population standard deviation, minimum and maximum.
- Non-overlapping Allan deviation at power-of-two cluster sizes, but only when
  the timestamps are sufficiently uniform and no gaps are detected.

Allan deviation retains the raw input units. The audit does not assume the
protobuf values have been bias-corrected or converted to SI units. Confirm
device-specific sensor units and calibration before using the result as a
noise model.

## Why this is not pose integration

OpenVINS and Kalibr calibration guidance require accurate timestamps, IMU
noise parameters, bias handling, camera intrinsics, camera-to-IMU spatial
extrinsics and temporal offset. Dynamic motion must sufficiently excite
rotation and translation for these quantities to be observable. Raw gyro and
accelerometer samples alone do not supply world orientation, gravity,
velocity, or camera pose.

This report is a data-quality gate for a later estimator. It deliberately
does not output a trajectory, interpolate gaps, infer gravity from arbitrary
motion, or convert accuracy enums into covariance values.

## Suggested capture-quality checks

- Record a stationary segment to characterize noise and bias stability.
- Record smooth rotations about multiple axes and translations while keeping
  the calibration target visible.
- Avoid motion blur and abrupt shocks at capture start/end.
- Inspect timestamp interval plots and all detected gaps.
- Run a dedicated camera-IMU calibration (for example Kalibr) on a suitable
  calibration-board dataset before visual-inertial fusion.
