#!/usr/bin/env python
"""Import a 3d-recon Android SessionBundle into the photo-to-mesh review workflow.

The importer preserves sensor poses/intrinsics as evidence; it does not silently
pretend that an image-only COLMAP/VGGT run consumes those measurements.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _validate_pose(pose: Any, index: int) -> dict:
    if not isinstance(pose, dict):
        raise ValueError(f"Keyframe {index} is missing pose metadata")
    rotation = pose.get("R")
    translation = pose.get("t")
    if not isinstance(rotation, list) or len(rotation) != 3 or any(
        not isinstance(row, list) or len(row) != 3 for row in rotation
    ):
        raise ValueError(f"Keyframe {index} pose.R must be a 3x3 matrix")
    r = [[_finite_number(v, f"Keyframe {index} pose.R") for v in row] for row in rotation]
    if not isinstance(translation, list) or len(translation) != 3:
        raise ValueError(f"Keyframe {index} pose.t must contain three values")
    t = [_finite_number(v, f"Keyframe {index} pose.t") for v in translation]
    # A valid rigid rotation has orthonormal rows and determinant +1.
    for i in range(3):
        for j in range(3):
            dot = sum(r[i][k] * r[j][k] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > 0.05:
                raise ValueError(f"Keyframe {index} pose.R is not orthonormal")
    det = (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )
    if abs(det - 1.0) > 0.05:
        raise ValueError(f"Keyframe {index} pose.R determinant must be approximately +1 (got {det:.4f})")
    return {"R": r, "t": t, "determinant": det}


def _validate_intrinsics(value: Any, index: int) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"Keyframe {index} is missing camera intrinsics")
    result = {}
    for key in ("fx", "fy", "cx", "cy"):
        result[key] = _finite_number(value.get(key), f"Keyframe {index} intrinsics.{key}")
    for key in ("width", "height"):
        dimension = value.get(key)
        if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
            raise ValueError(f"Keyframe {index} intrinsics.{key} must be a positive integer")
        result[key] = dimension
    if result["fx"] <= 0 or result["fy"] <= 0:
        raise ValueError(f"Keyframe {index} focal lengths must be positive")
    distortion = value.get("distortion", [])
    if not isinstance(distortion, list):
        raise ValueError(f"Keyframe {index} intrinsics.distortion must be an array")
    result["distortion"] = [_finite_number(v, f"Keyframe {index} distortion") for v in distortion]
    return result


def import_recon_bundle(
    bundle_dir: str | Path,
    job_dir: str | Path,
    *,
    min_blur_score: float = 0.0,
    max_exposure_clip_ratio: float = 1.0,
) -> dict:
    """Copy valid SessionBundle keyframes into a reviewable ingestion manifest.

    Relocalizing frames are rejected, and the next normally tracked frame
    begins a new coordinate segment. Segment IDs are preserved so downstream
    fusion cannot silently combine unrelated ARCore world frames.
    """
    source = Path(bundle_dir).expanduser().resolve()
    bundle_path = source / "bundle.json"
    if not bundle_path.is_file():
        raise FileNotFoundError(bundle_path)
    if not math.isfinite(min_blur_score) or min_blur_score < 0:
        raise ValueError("min_blur_score must be non-negative and finite")
    if not math.isfinite(max_exposure_clip_ratio) or not 0 <= max_exposure_clip_ratio <= 1:
        raise ValueError("max_exposure_clip_ratio must be between 0 and 1")

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict) or bundle.get("schema_version") != 1:
        raise ValueError("Unsupported or missing 3d-recon SessionBundle schema_version (expected 1)")
    frame = bundle.get("frame") or {}
    if not isinstance(frame, dict):
        raise ValueError("SessionBundle frame metadata must be an object")
    if (frame.get("handedness") != "right" or frame.get("up_axis") != "y_up"
            or frame.get("camera_forward") != "-z"):
        raise ValueError("Unsupported coordinate frame; expected right-handed, Y-up, camera forward -Z")
    keyframes = bundle.get("keyframes")
    if not isinstance(keyframes, list) or not keyframes:
        raise ValueError("SessionBundle must contain at least one keyframe")
    session_id = bundle.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("SessionBundle session_id must be a non-empty string")

    target = Path(job_dir).expanduser().resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Job directory must be separate from the source capture bundle")
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Job directory is not empty; refusing to mix jobs: {target}")

    validated = []
    seen_ids = set()
    seen_paths = set()
    previous_timestamp = -1
    pending_new_segment = False
    coordinate_segment = 0
    segment_counts: dict[int, int] = {}
    for index, record in enumerate(keyframes):
        if not isinstance(record, dict):
            raise ValueError(f"Keyframe {index} must be an object")
        key_id = record.get("id")
        rel_image = record.get("image")
        if not isinstance(key_id, str) or not key_id or key_id in seen_ids:
            raise ValueError(f"Keyframe {index} has a missing or duplicate id")
        if not isinstance(rel_image, str) or not rel_image:
            raise ValueError(f"Keyframe {index} has no image path")
        image_path = (source / rel_image).resolve()
        if source not in image_path.parents or not image_path.is_file():
            raise ValueError(f"Keyframe {index} image path escapes the bundle or is missing")
        if image_path in seen_paths:
            raise ValueError(f"Keyframe {index} reuses an image path")
        timestamp_ns = record.get("timestamp_ns")
        if not isinstance(timestamp_ns, int) or isinstance(timestamp_ns, bool) or timestamp_ns <= 0 or timestamp_ns <= previous_timestamp:
            raise ValueError(f"Keyframe {index} timestamps must be positive and strictly increasing")
        previous_timestamp = timestamp_ns
        pose = _validate_pose(record.get("pose"), index)
        intrinsics = _validate_intrinsics(record.get("intrinsics"), index)
        blur = _finite_number(record.get("blur_score"), f"Keyframe {index} blur_score")
        exposure = _finite_number(record.get("exposure_clip_ratio"), f"Keyframe {index} exposure_clip_ratio")
        if blur < 0 or not 0 <= exposure <= 1:
            raise ValueError(f"Keyframe {index} has invalid blur or exposure metadata")
        tracking = record.get("tracking_state")
        if tracking not in {"normal", "limited", "relocalizing"}:
            raise ValueError(f"Keyframe {index} has unsupported tracking_state")
        if tracking == "relocalizing":
            pending_new_segment = True
        elif tracking == "normal" and pending_new_segment:
            coordinate_segment += 1
            pending_new_segment = False
        reasons = []
        if tracking == "relocalizing":
            reasons.append("tracking_relocalizing")
        elif tracking == "limited":
            reasons.append("tracking_limited")
        segment_counts[coordinate_segment] = segment_counts.get(coordinate_segment, 0) + 1
        if blur < min_blur_score:
            reasons.append("below_min_blur_score")
        if exposure > max_exposure_clip_ratio:
            reasons.append("exposure_clipping")
        depth_rel = record.get("depth")
        depth_path = None
        if depth_rel is not None:
            if not isinstance(depth_rel, str) or not depth_rel:
                raise ValueError(f"Keyframe {index} depth path must be a non-empty relative path or null")
            depth_path = (source / depth_rel).resolve()
            if source not in depth_path.parents or not depth_path.is_file():
                raise ValueError(f"Keyframe {index} depth path escapes the bundle or is missing")
        confidence_rel = record.get("depth_confidence", record.get("confidence"))
        confidence_path = None
        if confidence_rel is not None:
            if not isinstance(confidence_rel, str) or not confidence_rel:
                raise ValueError(f"Keyframe {index} depth confidence path must be a non-empty relative path or null")
            if depth_path is None:
                raise ValueError(f"Keyframe {index} cannot provide depth confidence without a depth map")
            confidence_path = (source / confidence_rel).resolve()
            if source not in confidence_path.parents or not confidence_path.is_file():
                raise ValueError(f"Keyframe {index} confidence path escapes the bundle or is missing")
        seen_ids.add(key_id)
        seen_paths.add(image_path)
        validated.append({
            "id": key_id, "image": image_path, "depth": depth_path,
            "confidence": confidence_path,
            "timestamp_ns": timestamp_ns, "pose": pose, "intrinsics": intrinsics,
            "blur": blur, "exposure": exposure, "tracking": tracking,
            "coordinate_segment": coordinate_segment,
            "selected": not reasons, "rejection_reason": ",".join(reasons) if reasons else None,
            "heading_deg": record.get("heading_deg"),
        })

    target.mkdir(parents=True, exist_ok=True)
    frames_dir = target / "frames"
    frames_dir.mkdir()
    manifest = {
        "schema_version": 1,
        "job_id": target.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sampling_fps": None,
        "source_format": "3d-recon-session-bundle-v1",
        "coordinate_frame": frame,
        "capture": {
            "session_id": session_id,
            "device": bundle.get("device"),
            "capture_mode": bundle.get("capture_mode", "unknown"),
            "depth_self_test": bundle.get("depth_self_test"),
            "depth_frame_count": bundle.get("depth_frame_count", 0),
            "gravity": bundle.get("gravity"),
            "reference_measurements": bundle.get("reference_measurements", []),
            "floor_outline": bundle.get("floor_outline"),
            "skipped_shots": bundle.get("skipped_shots", []),
        },
        "sources": [{
            "source_type": "sensor_bundle",
            "source_name": source.name,
            "session_id": session_id,
            "sampled_count": len(validated),
            "selected_count": sum(item["selected"] for item in validated),
        }],
        "coordinate_segments": [
            {"segment_id": segment_id, "keyframe_count": count}
            for segment_id, count in sorted(segment_counts.items())
        ],
        "frames": [],
    }
    try:
        for index, item in enumerate(validated):
            name = f"frame_{index:05d}{item['image'].suffix.lower() or '.jpg'}"
            relative = f"frames/{name}"
            shutil.copy2(item["image"], target / relative)
            depth_relative = None
            confidence_relative = None
            if item["depth"] is not None:
                depth_name = f"depth_{index:05d}{item['depth'].suffix.lower() or '.png'}"
                depth_relative = f"depth/{depth_name}"
                depth_dir = target / "depth"
                depth_dir.mkdir(exist_ok=True)
                shutil.copy2(item["depth"], target / depth_relative)
            if item["confidence"] is not None:
                confidence_name = f"confidence_{index:05d}{item['confidence'].suffix.lower() or '.png'}"
                confidence_relative = f"confidence/{confidence_name}"
                confidence_dir = target / "confidence"
                confidence_dir.mkdir(exist_ok=True)
                shutil.copy2(item["confidence"], target / confidence_relative)
            timestamp_seconds = item["timestamp_ns"] / 1_000_000_000
            manifest["frames"].append({
                "source_type": "sensor_bundle",
                "clip_id": session_id,
                "source_name": source.name,
                "frame_index": index,
                "timestamp": timestamp_seconds,
                "timestamp_seconds": timestamp_seconds,
                "timestamp_ns": item["timestamp_ns"],
                "sharpness": item["blur"],
                "exposure_clip_ratio": item["exposure"],
                "perceptual_hash": None,
                "selected": item["selected"],
                "rejection_reason": item["rejection_reason"],
                "output_path": relative,
                "depth_path": depth_relative,
                "depth_confidence_path": confidence_relative,
                "sensor_metadata": {
                    "keyframe_id": item["id"],
                    "pose_world_from_camera": {"R": item["pose"]["R"], "t": item["pose"]["t"]},
                    "pose_determinant": item["pose"]["determinant"],
                    "intrinsics": item["intrinsics"],
                    "tracking_state": item["tracking"],
                    "coordinate_segment": item["coordinate_segment"],
                    "heading_deg": item["heading_deg"],
                    "coordinate_frame": frame,
                },
            })
        manifest_path = target / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, help="3d-recon capture bundle directory")
    parser.add_argument("--job-id", required=True, help="new isolated job directory name")
    parser.add_argument("--output", default="data/jobs", help="parent directory for imported jobs")
    parser.add_argument("--min-blur-score", type=float, default=0.0)
    parser.add_argument("--max-exposure-clip-ratio", type=float, default=1.0)
    args = parser.parse_args()
    output_root = Path(args.output).expanduser().resolve()
    if Path(args.job_id).name != args.job_id or args.job_id in {"", ".", ".."}:
        parser.error("--job-id must be a simple directory name")
    result = import_recon_bundle(
        args.bundle, output_root / args.job_id,
        min_blur_score=args.min_blur_score,
        max_exposure_clip_ratio=args.max_exposure_clip_ratio,
    )
    print(json.dumps({"job_id": result["job_id"], "frame_count": len(result["frames"]),
                      "selected_count": result["sources"][0]["selected_count"],
                      "manifest": str(output_root / args.job_id / "manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
