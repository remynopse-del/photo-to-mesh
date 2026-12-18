# VideoIMUCapture protobuf metadata audit

This adapter targets the forked [VideoIMUCapture](https://github.com/remynopse-del/VideoIMUCapture) `video_meta.pb3` format. Its schema is vendored at `proto/videoimu/recording.proto` from upstream `protobuf/recording.proto`. The file contains a `VideoCaptureData` message with camera metadata, per-frame metadata and timestamped IMU samples.

## Generate the Python protobuf module

Install the compiler helper and generate the module from the vendored schema:

```bash
python -m pip install grpcio-tools protobuf
mkdir -p src/generated
python -m grpc_tools.protoc -I proto/videoimu --python_out=src/generated proto/videoimu/recording.proto
PYTHONPATH=src/generated:$PYTHONPATH python src/import_videoimu_metadata.py \
  --protobuf /path/to/recording/video_meta.pb3 \
  --output data/jobs/session/videoimu_metadata.json
```

## What the adapter preserves

- Camera intrinsics, distortion, resolution, sensor orientation, focus calibration, OIS/DVS and distortion-correction flags.
- Video frame number, nanosecond timestamp, exposure, frame duration/readout, ISO, focal/focus metadata and OIS samples.
- IMU timestamps, gyro, accelerometer, optional magnetometer, bias and sensor accuracy.
- Nearest-neighbour frame/IMU timestamp deltas as a diagnostic with a configurable tolerance.

## Important boundaries

This is deliberately a metadata audit, not an inertial odometry implementation. The protobuf does not contain a world-from-camera trajectory. IMU samples need calibrated camera-IMU extrinsics, time offset, bias and gravity handling before they can constrain camera poses. The adapter does not align the video to the existing sampled-frame manifest: original encoded frame numbers must first be matched to decoded MP4 frames. OIS/DVS warnings are surfaced because stabilization can change apparent camera geometry. Do not feed these metadata directly as COLMAP pose priors.
