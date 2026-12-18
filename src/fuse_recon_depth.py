#!/usr/bin/env python
"""Fuse imported 3d-recon ARCore depth keyframes into a metric PLY point cloud."""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _inside(root: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"{label} must be a non-empty relative path")
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"{label} escapes the job or points to a missing file")
    return path


def _load_frame(root: Path, record: dict, index: int, stride: int, max_depth_m: float,
                min_confidence: int = 0):
    image_path = _inside(root, record.get("output_path"), f"Frame {index} image")
    depth_path = _inside(root, record.get("depth_path"), f"Frame {index} depth")
    metadata = record.get("sensor_metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"Frame {index} has no sensor_metadata")
    pose = metadata.get("pose_world_from_camera")
    intr = metadata.get("intrinsics")
    if not isinstance(pose, dict) or not isinstance(intr, dict):
        raise ValueError(f"Frame {index} is missing pose or intrinsics")
    rotation = np.asarray(pose.get("R"), dtype=np.float64)
    translation = np.asarray(pose.get("t"), dtype=np.float64)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError(f"Frame {index} pose must contain a 3x3 R and 3-vector t")
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError(f"Frame {index} pose contains non-finite values")
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=0.05):
        raise ValueError(f"Frame {index} pose rotation is not orthonormal")
    determinant = float(np.linalg.det(rotation))
    if abs(determinant - 1.0) > 0.05:
        raise ValueError(f"Frame {index} pose rotation must have determinant +1")

    fx = _finite(intr.get("fx"), f"Frame {index} fx")
    fy = _finite(intr.get("fy"), f"Frame {index} fy")
    cx = _finite(intr.get("cx"), f"Frame {index} cx")
    cy = _finite(intr.get("cy"), f"Frame {index} cy")
    width, height = intr.get("width"), intr.get("height")
    if (not isinstance(width, int) or isinstance(width, bool) or width <= 0
            or not isinstance(height, int) or isinstance(height, bool) or height <= 0
            or fx <= 0 or fy <= 0):
        raise ValueError(f"Frame {index} has invalid camera intrinsics")

    with Image.open(depth_path) as depth_image:
        depth = np.asarray(depth_image)
    if depth.ndim != 2:
        raise ValueError(f"Frame {index} depth PNG must be single-channel 16-bit grayscale")
    if not np.issubdtype(depth.dtype, np.integer):
        raise ValueError(f"Frame {index} depth PNG must contain integer millimetres")
    if depth.size == 0 or int(depth.max(initial=0)) > 65535:
        raise ValueError(f"Frame {index} depth PNG has invalid values")
    depth = depth.astype(np.uint16, copy=False)
    confidence_path = record.get("depth_confidence_path")
    confidence = None
    if min_confidence > 0 and confidence_path is None:
        raise ValueError(f"Frame {index} has no confidence map; cannot apply --min-confidence")
    if confidence_path is not None:
        confidence_file = _inside(root, confidence_path, f"Frame {index} depth confidence")
        with Image.open(confidence_file) as confidence_image:
            confidence = np.asarray(confidence_image)
        if confidence.ndim != 2 or confidence.shape != depth.shape:
            raise ValueError(f"Frame {index} confidence image must be single-channel and match depth dimensions")
        if not np.issubdtype(confidence.dtype, np.integer) or confidence.size == 0:
            raise ValueError(f"Frame {index} confidence image must contain integer values")
        if int(confidence.min()) < 0 or int(confidence.max()) > 255:
            raise ValueError(f"Frame {index} confidence values must be in the 0..255 range")
        confidence = confidence.astype(np.uint8, copy=False)
    with Image.open(image_path) as rgb_image:
        rgb = np.asarray(rgb_image.convert("RGB"))

    depth_h, depth_w = depth.shape
    image_h, image_w = rgb.shape[:2]
    # The Android bundle stores intrinsics at the saved RGB resolution while
    # the aligned ARCore depth PNG can be lower resolution.
    sx, sy = depth_w / width, depth_h / height
    fx_d, fy_d, cx_d, cy_d = fx * sx, fy * sy, cx * sx, cy * sy
    if fx_d <= 0 or fy_d <= 0:
        raise ValueError(f"Frame {index} scaled focal lengths are invalid")

    v, u = np.mgrid[0:depth_h:stride, 0:depth_w:stride]
    z = depth[::stride, ::stride].astype(np.float64) / 1000.0
    valid = (z > 0.0) & (z <= max_depth_m)
    if confidence is not None:
        confidence_sampled = confidence[::stride, ::stride]
        # ARCore confidence zero denotes no usable raw-depth estimate.
        valid &= (confidence_sampled > 0) & (confidence_sampled >= min_confidence)
    if not np.any(valid):
        return (np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8),
                0, int(np.count_nonzero((z > 0.0) & (z <= max_depth_m)))
                if confidence is not None else None)

    u_valid = u[valid].astype(np.float64)
    v_valid = v[valid].astype(np.float64)
    z_valid = z[valid]
    camera = np.column_stack((
        (u_valid - cx_d) * z_valid / fx_d,
        -(v_valid - cy_d) * z_valid / fy_d,
        -z_valid,
    ))
    world = camera @ rotation.T + translation

    rgb_u = np.clip(np.rint(u_valid * image_w / depth_w), 0, image_w - 1).astype(np.int64)
    rgb_v = np.clip(np.rint(v_valid * image_h / depth_h), 0, image_h - 1).astype(np.int64)
    colors = rgb[rgb_v, rgb_u]
    return world.astype(np.float32), colors.astype(np.uint8), int(np.count_nonzero(valid)), (
        int(np.count_nonzero((z > 0.0) & (z <= max_depth_m))) if confidence is not None else None
    )


def _voxel_average(points: np.ndarray, colors: np.ndarray, voxel_size: float):
    if voxel_size <= 0 or len(points) == 0:
        return points, colors
    keys = np.floor(points.astype(np.float64) / voxel_size).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    count = np.bincount(inverse).astype(np.float64)
    xyz = np.column_stack([
        np.bincount(inverse, weights=points[:, axis], minlength=len(count)) / count
        for axis in range(3)
    ])
    rgb = np.column_stack([
        np.bincount(inverse, weights=colors[:, axis], minlength=len(count)) / count
        for axis in range(3)
    ])
    return xyz.astype(np.float32), np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _write_binary_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    vertices = np.empty(len(points), dtype=dtype)
    vertices["x"], vertices["y"], vertices["z"] = points[:, 0], points[:, 1], points[:, 2]
    vertices["red"], vertices["green"], vertices["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)


def fuse_recon_depth(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    stride: int = 2,
    max_depth_m: float = 8.0,
    voxel_size_m: float = 0.0,
    coordinate_segment: int | None = None,
    min_confidence: int = 0,
) -> dict:
    """Back-project one coordinate-consistent ARCore segment into metres."""
    manifest_file = Path(manifest_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(manifest_file)
    if output.suffix.lower() != ".ply":
        raise ValueError("Fused depth output must use .ply")
    report_path = output.with_suffix(output.suffix + ".fusion.json")
    if output in {manifest_file} or output.exists() or report_path.exists():
        raise FileExistsError(f"Refusing to overwrite manifest, output, or report: {output}")
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if not math.isfinite(max_depth_m) or max_depth_m <= 0:
        raise ValueError("max_depth_m must be positive and finite")
    if not math.isfinite(voxel_size_m) or voxel_size_m < 0:
        raise ValueError("voxel_size_m must be non-negative and finite")
    if not isinstance(min_confidence, int) or isinstance(min_confidence, bool) or not 0 <= min_confidence <= 255:
        raise ValueError("min_confidence must be an integer from 0 to 255")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    records = manifest.get("frames") if isinstance(manifest, dict) else None
    if not isinstance(records, list):
        raise ValueError("Manifest must contain a frames array")
    root = manifest_file.parent.resolve()
    selected_records = [
        record for record in records
        if isinstance(record, dict) and record.get("selected") is True and record.get("depth_path")
    ]
    available_segments = {
        (record.get("sensor_metadata") or {}).get("coordinate_segment", 0)
        for record in selected_records
    }
    if coordinate_segment is None and len(available_segments) > 1:
        raise ValueError(
            "Selected depth frames span multiple ARCore coordinate segments; "
            "rerun once per segment with --segment-id."
        )
    if coordinate_segment is not None and coordinate_segment not in available_segments:
        raise ValueError(f"No selected depth frames found for coordinate segment {coordinate_segment}")
    if coordinate_segment is None:
        coordinate_segment = next(iter(available_segments), 0)
    clouds, colors, used = [], [], []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or record.get("selected") is not True:
            continue
        record_segment = (record.get("sensor_metadata") or {}).get("coordinate_segment", 0)
        if record_segment != coordinate_segment or not record.get("depth_path"):
            continue
        points, frame_colors, accepted_count, candidate_count = _load_frame(
            root, record, index, stride, max_depth_m, min_confidence
        )
        used.append({"manifest_index": index, "timestamp_ns": record.get("timestamp_ns"),
                     "point_count": int(len(points)),
                     "confidence_candidate_count": candidate_count,
                     "confidence_accepted_count": accepted_count})
        if len(points):
            clouds.append(points)
            colors.append(frame_colors)
    if not clouds:
        raise ValueError("No selected frames contained usable depth samples and sensor metadata")
    merged_points = np.concatenate(clouds, axis=0)
    merged_colors = np.concatenate(colors, axis=0)
    merged_points, merged_colors = _voxel_average(merged_points, merged_colors, voxel_size_m)
    if not np.isfinite(merged_points).all():
        raise ValueError("Fused point cloud contains non-finite coordinates")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=output.name + ".", suffix=".tmp", dir=output.parent, delete=False
    ) as temporary:
        temporary_output = Path(temporary.name)
    try:
        _write_binary_ply(temporary_output, merged_points, merged_colors)
        temporary_output.replace(output)
    except Exception:
        temporary_output.unlink(missing_ok=True)
        raise
    report = {
        "schema_version": 1,
        "backend": "3d-recon-arcore-depth-fusion",
        "input_manifest": str(manifest_file),
        "output": str(output),
        "coordinate_frame": manifest.get("coordinate_frame"),
        "coordinate_segment": coordinate_segment,
        "coordinate_unit": "m",
        "input_frame_count": len(used),
        "input_frames": used,
        "raw_point_count": int(sum(item["point_count"] for item in used)),
        "output_point_count": int(len(merged_points)),
        "stride": stride,
        "max_depth_m": max_depth_m,
        "voxel_size_m": voxel_size_m,
        "min_confidence": min_confidence,
        "confidence_filtered_frame_count": sum(
            item["confidence_candidate_count"] is not None for item in used
        ),
        "confidence_candidate_point_count": sum(
            item["confidence_candidate_count"] or 0 for item in used
        ),
        "confidence_accepted_point_count": sum(item["point_count"] for item in used),
        "bounds_metres": [merged_points.min(axis=0).tolist(), merged_points.max(axis=0).tolist()],
        "limitations": [
            "Uses device ARCore depth and supplied camera poses; it does not correct pose drift or depth bias.",
            "Depth pixels are back-projected with the camera intrinsics scaled to the depth-map resolution.",
            "No cross-frame outlier rejection, loop closure, surface meshing or texture baking is performed.",
            "Each export contains exactly one coordinate segment; independently exported segments need validated registration before merging.",
            "Metric scale inherits ARCore's depth/pose calibration and must be checked against independent measurements.",
        ],
    }
    temporary_report_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=report_path.name + ".",
            suffix=".tmp", dir=report_path.parent, delete=False
        ) as temporary_report:
            temporary_report_path = Path(temporary_report.name)
            temporary_report.write(json.dumps(report, indent=2) + "\n")
        temporary_report_path.replace(report_path)
    except OSError:
        if temporary_report_path is not None:
            temporary_report_path.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
        raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-depth-m", type=float, default=8.0)
    parser.add_argument("--voxel-size-m", type=float, default=0.0)
    parser.add_argument("--segment-id", type=int, default=None,
                        help="coordinate segment to fuse when the bundle has relocalized")
    parser.add_argument("--min-confidence", type=int, default=0,
                        help="minimum ARCore raw-depth confidence value (0..255); requires confidence maps")
    args = parser.parse_args()
    print(json.dumps(fuse_recon_depth(
        args.manifest, args.output, stride=args.stride,
        max_depth_m=args.max_depth_m, voxel_size_m=args.voxel_size_m,
        coordinate_segment=args.segment_id, min_confidence=args.min_confidence,
    ), indent=2))


if __name__ == "__main__":
    main()
