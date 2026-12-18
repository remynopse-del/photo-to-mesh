#!/usr/bin/env python3
"""Quality audit for raw VideoIMUCapture IMU samples; does not estimate poses."""
from __future__ import annotations
import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot compute quantile of empty data")
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def _axis_stats(samples: list[list[float]]) -> dict[str, list[float]]:
    columns = list(zip(*samples))
    return {
        "mean": [statistics.fmean(axis) for axis in columns],
        "population_stddev": [statistics.pstdev(axis) for axis in columns],
        "min": [min(axis) for axis in columns],
        "max": [max(axis) for axis in columns],
    }


def _allan_deviation(samples: list[list[float]], dt_seconds: float) -> list[dict[str, Any]]:
    """Non-overlapping Allan deviation for uniform samples, separately per axis."""
    n = len(samples)
    results = []
    max_m = n // 4
    cluster_sizes = []
    m = 1
    while m <= max_m:
        cluster_sizes.append(m)
        m *= 2
    for m in cluster_sizes:
        cluster_means = []
        for start in range(0, n - m + 1, m):
            block = samples[start:start + m]
            cluster_means.append([
                math.fsum(row[axis] for row in block) / m for axis in range(3)
            ])
        if len(cluster_means) < 2:
            continue
        variance = []
        for axis in range(3):
            diffs = [
                cluster_means[i + 1][axis] - cluster_means[i][axis]
                for i in range(len(cluster_means) - 1)
            ]
            variance.append(math.sqrt(0.5 * math.fsum(d * d for d in diffs) / len(diffs)))
        results.append({"averaging_time_seconds": m * dt_seconds,
                        "x": variance[0], "y": variance[1], "z": variance[2]})
    return results


def analyze_imu_report(report: dict[str, Any], *,
                       gap_factor: float = 1.5,
                       uniform_jitter_fraction: float = 0.05) -> dict[str, Any]:
    """Analyze timestamp cadence and raw vector statistics without unit guesses."""
    if not math.isfinite(gap_factor) or gap_factor <= 1:
        raise ValueError("gap_factor must be finite and greater than 1")
    if not math.isfinite(uniform_jitter_fraction) or not 0 <= uniform_jitter_fraction < 1:
        raise ValueError("uniform_jitter_fraction must be in [0, 1)")
    samples = report.get("imu_samples")
    if not isinstance(samples, list) or len(samples) < 2:
        raise ValueError("at least two imu_samples are required")
    times = []
    gyro = []
    accel = []
    gyro_accuracy = []
    accel_accuracy = []
    for i, sample in enumerate(samples):
        try:
            timestamp = int(sample["time_ns"])
            g = [float(v) for v in sample["gyro"]]
            a = [float(v) for v in sample["accel"]]
            ga, aa = int(sample["gyro_accuracy"]), int(sample["accel_accuracy"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"imu_samples[{i}] is missing valid timestamp/vector/accuracy fields") from exc
        if timestamp <= 0 or (times and timestamp <= times[-1]):
            raise ValueError(f"imu_samples[{i}] timestamps must be positive and strictly increasing")
        if len(g) != 3 or len(a) != 3 or not all(math.isfinite(v) for v in g + a):
            raise ValueError(f"imu_samples[{i}] gyro and accel must be finite 3-vectors")
        if ga not in range(4) or aa not in range(4):
            raise ValueError(f"imu_samples[{i}] accuracy must be Android enum value 0..3")
        times.append(timestamp)
        gyro.append(g)
        accel.append(a)
        gyro_accuracy.append(ga)
        accel_accuracy.append(aa)

    intervals = [(times[i] - times[i - 1]) / 1e9 for i in range(1, len(times))]
    median_dt = statistics.median(intervals)
    if median_dt <= 0:
        raise ValueError("median IMU sample interval must be positive")
    deviations = [abs(dt - median_dt) / median_dt for dt in intervals]
    gap_indices = [i + 1 for i, dt in enumerate(intervals) if dt > gap_factor * median_dt]
    expected_hz = report.get("imu_info", {}).get("sample_frequency_hz")
    expected_hz = float(expected_hz) if expected_hz is not None else None
    if expected_hz is not None and (not math.isfinite(expected_hz) or expected_hz <= 0):
        raise ValueError("advertised sample_frequency_hz must be positive and finite")
    measured_hz = 1.0 / median_dt
    uniform = not gap_indices and max(deviations) <= uniform_jitter_fraction
    warnings = []
    if gap_indices:
        warnings.append("imu_timestamp_gaps_detected")
    if not uniform:
        warnings.append("sampling_is_not_uniform_enough_for_allan_deviation")
    if expected_hz and abs(measured_hz - expected_hz) / expected_hz > 0.1:
        warnings.append("measured_sample_rate_differs_from_advertised_rate_by_more_than_10_percent")
    if 0 in gyro_accuracy or 0 in accel_accuracy:
        warnings.append("some_samples_report_unreliable_sensor_accuracy")
    if any(value < 2 for value in gyro_accuracy) or any(value < 2 for value in accel_accuracy):
        warnings.append("some_samples_have_low_or_unreliable_android_sensor_accuracy")

    gyro_stats = _axis_stats(gyro)
    accel_stats = _axis_stats(accel)
    gyro_norms = [math.sqrt(math.fsum(v * v for v in row)) for row in gyro]
    accel_norms = [math.sqrt(math.fsum(v * v for v in row)) for row in accel]
    allan = {
        "gyro": _allan_deviation(gyro, median_dt) if uniform else [],
        "accel": _allan_deviation(accel, median_dt) if uniform else [],
        "units": "raw protobuf sensor units; confirm device reporting units before physical interpretation",
        "method": "non-overlapping cluster Allan deviation; diagnostic only",
    }
    return {
        "schema_version": 1,
        "source_format": "videoimucapture-video-capture-data-v1",
        "sample_count": len(samples),
        "duration_seconds": (times[-1] - times[0]) / 1e9,
        "timestamp_cadence": {
            "median_interval_ms": median_dt * 1000,
            "mean_interval_ms": statistics.fmean(intervals) * 1000,
            "p95_interval_ms": _quantile(intervals, 0.95) * 1000,
            "max_interval_ms": max(intervals) * 1000,
            "measured_rate_hz": measured_hz,
            "advertised_rate_hz": expected_hz,
            "uniform_sampling": uniform,
            "max_relative_interval_deviation": max(deviations),
            "gap_factor": gap_factor,
            "gap_sample_indices": gap_indices,
            "gap_count": len(gap_indices),
        },
        "gyro": {**gyro_stats, "magnitude_mean": statistics.fmean(gyro_norms),
                 "magnitude_max": max(gyro_norms),
                 "accuracy_counts": {str(v): gyro_accuracy.count(v) for v in range(4)}},
        "accel": {**accel_stats, "magnitude_mean": statistics.fmean(accel_norms),
                  "magnitude_max": max(accel_norms),
                  "accuracy_counts": {str(v): accel_accuracy.count(v) for v in range(4)}},
        "allan_deviation": allan,
        "warnings": warnings,
        "limitations": [
            "No world-frame orientation, velocity, position, gravity alignment, or camera pose is estimated.",
            "Raw protobuf gyro and accelerometer values are not assumed to be bias-corrected or calibrated.",
            "Allan deviation is emitted only when timestamps are sufficiently uniform and contain no detected gaps.",
            "Allan deviation values retain the input sensor units; verify the device-specific sensor units and scale before using them as a noise model.",
            "A high Android accuracy enum is not a substitute for camera-IMU extrinsic or time-offset calibration.",
            "Camera stabilization, rolling shutter, camera intrinsics, IMU biases, gravity, and camera-IMU extrinsics require separate calibration.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-report", required=True, help="JSON from import_videoimu_metadata.py")
    parser.add_argument("--output", required=True, help="new IMU quality report")
    parser.add_argument("--gap-factor", type=float, default=1.5)
    parser.add_argument("--uniform-jitter-fraction", type=float, default=0.05)
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        parser.error(f"refusing to overwrite {output}")
    source = json.loads(Path(args.metadata_report).read_text(encoding="utf-8"))
    result = analyze_imu_report(source, gap_factor=args.gap_factor,
                                uniform_jitter_fraction=args.uniform_jitter_fraction)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(json.dumps({"sample_count": result["sample_count"],
                      "timestamp_cadence": result["timestamp_cadence"],
                      "warnings": result["warnings"]}, indent=2))


if __name__ == "__main__":
    main()
