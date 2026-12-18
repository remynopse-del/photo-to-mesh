#!/usr/bin/env python
"""Audit VideoIMUCapture video_meta.pb3 without inventing camera poses.

The upstream format stores synchronized camera/IMU timestamps, intrinsics,
OIS/DVS state and per-frame exposure/focus metadata. It does not store a
world-from-camera trajectory; this adapter therefore emits sensor evidence,
not a pose prior for COLMAP/VGGT.
"""
from __future__ import annotations
import argparse
import importlib
import json
import math
from pathlib import Path
from typing import Any

def _finite_vector(values: Any, size: int, label: str) -> list[float]:
    result = [float(v) for v in values]
    if len(result) != size or not all(math.isfinite(v) for v in result):
        raise ValueError(f"{label} must contain {size} finite values")
    return result

def summarize_recording(proto: Any, *, max_sync_delta_ms: float = 40.0) -> dict:
    """Validate and serialize a VideoCaptureData protobuf message."""
    if not math.isfinite(max_sync_delta_ms) or max_sync_delta_ms < 0:
        raise ValueError("max_sync_delta_ms must be finite and non-negative")
    camera = proto.camera_meta
    imu_meta = proto.imu_meta
    intrinsics = [float(v) for v in camera.intrinsic_params]
    if intrinsics and (len(intrinsics) < 4 or not all(math.isfinite(v) for v in intrinsics)):
        raise ValueError("camera intrinsic_params must contain at least fx, fy, cx, cy")
    if intrinsics and (intrinsics[0] <= 0 or intrinsics[1] <= 0):
        raise ValueError("camera focal lengths must be positive")
    distortion = [float(v) for v in camera.distortion_params]
    if not all(math.isfinite(v) for v in distortion):
        raise ValueError("camera distortion_params must be finite")
    width, height = int(camera.resolution.width), int(camera.resolution.height)
    if (width < 0 or height < 0) or ((width == 0) != (height == 0)):
        raise ValueError("camera resolution must be both zero or both positive")
    if not all(math.isfinite(float(v)) for v in (imu_meta.gyro_resolution, imu_meta.accel_resolution, imu_meta.sample_frequency, imu_meta.mag_resolution)):
        raise ValueError("IMU calibration metadata must be finite")
    frames = []
    previous_time = -1
    previous_number = -1
    for index, frame in enumerate(proto.video_meta):
        if frame.time_ns <= 0 or frame.time_ns <= previous_time:
            raise ValueError(f"video_meta[{index}] timestamps must be positive and strictly increasing")
        if frame.frame_number < 0 or frame.frame_number <= previous_number:
            raise ValueError(f"video_meta[{index}] frame numbers must be non-negative and strictly increasing")
        previous_time, previous_number = frame.time_ns, frame.frame_number
        if frame.exposure_time_ns < 0 or frame.frame_duration_ns < 0 or frame.frame_readout_ns < 0:
            raise ValueError(f"video_meta[{index}] has negative exposure/duration metadata")
        frame_scalars = (frame.focal_length_mm, frame.est_focal_length_pix, frame.focus_distance_diopters)
        if not all(math.isfinite(float(value)) for value in frame_scalars):
            raise ValueError(f"video_meta[{index}] contains non-finite camera metadata")
        ois = []
        for sample in frame.OIS_samples:
            if sample.time_ns <= 0 or not math.isfinite(sample.x_shift) or not math.isfinite(sample.y_shift):
                raise ValueError(f"video_meta[{index}] contains invalid OIS sample")
            ois.append({"time_ns": int(sample.time_ns), "x_shift": float(sample.x_shift), "y_shift": float(sample.y_shift)})
        frames.append({
            "time_ns": int(frame.time_ns), "frame_number": int(frame.frame_number),
            "exposure_time_ns": int(frame.exposure_time_ns), "frame_duration_ns": int(frame.frame_duration_ns),
            "frame_readout_ns": int(frame.frame_readout_ns), "iso": int(frame.iso),
            "focal_length_mm": float(frame.focal_length_mm),
            "estimated_focal_length_px": float(frame.est_focal_length_pix),
            "focus_distance_diopters": float(frame.focus_distance_diopters),
            "focus_locked": bool(frame.focus_locked), "ois_samples": ois,
        })
    imu = []
    previous_imu_time = -1
    for index, sample in enumerate(proto.imu):
        if sample.time_ns <= 0 or sample.time_ns <= previous_imu_time:
            raise ValueError(f"imu[{index}] timestamps must be positive and strictly increasing")
        previous_imu_time = sample.time_ns
        gyro = _finite_vector(sample.gyro, 3, f"imu[{index}].gyro")
        accel = _finite_vector(sample.accel, 3, f"imu[{index}].accel")
        gyro_drift = [float(v) for v in sample.gyro_drift]
        accel_bias = [float(v) for v in sample.accel_bias]
        mag = [float(v) for v in sample.mag]
        if not all(math.isfinite(v) for v in gyro_drift + accel_bias + mag):
            raise ValueError(f"imu[{index}] contains non-finite bias or magnetometer values")
        imu.append({
            "time_ns": int(sample.time_ns), "gyro": gyro, "gyro_drift": gyro_drift,
            "accel": accel, "accel_bias": accel_bias, "mag": mag,
            "gyro_accuracy": int(sample.gyro_accuracy), "accel_accuracy": int(sample.accel_accuracy),
            "mag_accuracy": int(sample.mag_accuracy),
        })
    warnings = []
    if camera.optical_image_stabilization:
        warnings.append("optical_image_stabilization_enabled: per-frame camera geometry may vary")
    if camera.video_stabilization:
        warnings.append("video_stabilization_enabled: frame warping may invalidate a single fixed camera model")
    if not intrinsics:
        warnings.append("camera_intrinsics_missing: calibrate the camera before metric reconstruction")
    if not frames or not imu:
        warnings.append("incomplete_recording: both video_meta and imu samples are required for sensor analysis")
    sync = []
    # Associate each video frame with its nearest IMU sample for a diagnostic only.
    imu_times = [item["time_ns"] for item in imu]
    import bisect
    for frame in frames:
        pos = bisect.bisect_left(imu_times, frame["time_ns"])
        candidates = [j for j in (pos - 1, pos) if 0 <= j < len(imu_times)]
        if candidates:
            nearest = min(candidates, key=lambda j: abs(imu_times[j] - frame["time_ns"]))
            delta = abs(imu_times[nearest] - frame["time_ns"]) / 1_000_000
            sync.append({"frame_number": frame["frame_number"], "imu_time_ns": imu_times[nearest],
                         "delta_ms": delta, "within_tolerance": delta <= max_sync_delta_ms})
    return {
        "schema_version": 1, "source_format": "videoimucapture-video-capture-data-v1",
        "camera": {
            "intrinsic_params_fx_fy_cx_cy_skew": intrinsics,
            "distortion_params": distortion,
            "resolution": {"width": width, "height": height},
            "optical_image_stabilization": bool(camera.optical_image_stabilization),
            "video_stabilization": bool(camera.video_stabilization),
            "distortion_correction": bool(camera.distortion_correction),
            "sensor_orientation": int(camera.sensor_orientation),
            "timestamp_source": int(camera.timestamp_source),
            "focus_calibration": int(camera.focus_calibration),
        },
        "imu_info": {"gyro_info": imu_meta.gyro_info, "gyro_resolution": float(imu_meta.gyro_resolution),
                     "accel_info": imu_meta.accel_info, "accel_resolution": float(imu_meta.accel_resolution),
                     "sample_frequency_hz": float(imu_meta.sample_frequency),
                     "mag_info": imu_meta.mag_info, "mag_resolution": float(imu_meta.mag_resolution)},
        "video_frames": frames, "imu_samples": imu, "frame_imu_sync": sync,
        "summary": {
            "video_frame_count": len(frames), "imu_sample_count": len(imu),
            "video_start_ns": frames[0]["time_ns"] if frames else None,
            "video_end_ns": frames[-1]["time_ns"] if frames else None,
            "imu_start_ns": imu[0]["time_ns"] if imu else None,
            "imu_end_ns": imu[-1]["time_ns"] if imu else None,
            "sync_within_tolerance_count": sum(item["within_tolerance"] for item in sync),
            "sync_pair_count": len(sync),
        },
        "warnings": warnings,
        "limitations": [
            "The protobuf contains camera/IMU timing and camera metadata, not a world-from-camera pose trajectory.",
            "IMU samples are preserved but are not integrated into poses; bias, gravity, camera-IMU extrinsics and time offset need calibration.",
            "Frame-to-IMU nearest-neighbour pairs are diagnostics, not a hardware synchronization proof.",
            "Video frame numbers must be matched to decoded MP4 frames before metadata can safely annotate extracted images.",
            "OIS/DVS and changing focus/intrinsics can invalidate a fixed pinhole camera model.",
        ],
    }

def read_recording(path: str | Path, proto_module: str = "recording_pb2") -> Any:
    try:
        module = importlib.import_module(proto_module)
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot import {proto_module}. Compile protobuf/recording.proto with "
            "'python -m grpc_tools.protoc -I. --python_out=src/generated protobuf/recording.proto' "
            "from the vendored proto/videoimu/recording.proto with "
            "'python -m pip install grpcio-tools protobuf && mkdir -p src/generated && "
            "python -m grpc_tools.protoc -I proto/videoimu --python_out=src/generated "
            "proto/videoimu/recording.proto', then add src/generated to PYTHONPATH."
        ) from exc
    message = module.VideoCaptureData()
    message.ParseFromString(Path(path).read_bytes())
    return message

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protobuf", required=True, help="VideoIMUCapture video_meta.pb3")
    parser.add_argument("--output", required=True, help="new JSON audit file")
    parser.add_argument("--proto-module", default="recording_pb2")
    parser.add_argument("--max-sync-delta-ms", type=float, default=40.0)
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        parser.error(f"refusing to overwrite {output}")
    report = summarize_recording(read_recording(args.protobuf, args.proto_module),
                                 max_sync_delta_ms=args.max_sync_delta_ms)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
if __name__ == "__main__":
    main()
