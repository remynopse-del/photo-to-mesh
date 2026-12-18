#!/usr/bin/env python3
"""Import Strata:3D capture folders or exported ZIPs (format v1 and v2).

Version 1 includes ARCore camera-to-world poses and optional raw depth/confidence.
Version 2 includes CameraX photos and device orientation but no camera poses.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from PIL import Image


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return float(value)


def _safe_relative(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{label} must be a non-empty POSIX relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{label} must not be absolute or contain traversal components")
    return path.as_posix()


def _quaternion_matrix(values: Any, label: str) -> list[list[float]]:
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError(f"{label} must be [x, y, z, w]")
    q = [_number(v, label) for v in values]
    norm = math.sqrt(sum(v * v for v in q))
    if norm < 1e-8:
        raise ValueError(f"{label} quaternion has zero length")
    x, y, z, w = [v / norm for v in q]
    return [
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ]


class _CaptureReader:
    def __init__(self, source: Path):
        self.source = source
        self.archive: zipfile.ZipFile | None = None
        self.root_prefix = ""
        if source.is_dir():
            self.directory = source.resolve()
        elif source.is_file() and zipfile.is_zipfile(source):
            self.directory = None
            self.archive = zipfile.ZipFile(source)
            names = [n for n in self.archive.namelist()
                     if PurePosixPath(n).name == "manifest.json"
                     and not n.endswith("/")]
            if len(names) != 1:
                raise ValueError("Capture ZIP must contain exactly one manifest.json")
            self.root_prefix = str(PurePosixPath(names[0]).parent)
            if self.root_prefix == ".":
                self.root_prefix = ""
        else:
            raise ValueError("Source must be a Strata capture folder or exported ZIP")

    def read(self, relative: str) -> bytes:
        safe = _safe_relative(relative, "capture file path")
        if self.archive is not None:
            archive_path = f"{self.root_prefix}/{safe}" if self.root_prefix else safe
            try:
                return self.archive.read(archive_path)
            except KeyError as exc:
                raise FileNotFoundError(f"Missing capture file: {safe}") from exc
        assert self.directory is not None
        path = (self.directory / safe).resolve()
        if self.directory not in path.parents or not path.is_file():
            raise FileNotFoundError(f"Capture path escapes source or is missing: {safe}")
        return path.read_bytes()

    def exists(self, relative: str) -> bool:
        try:
            self.read(relative)
            return True
        except (FileNotFoundError, ValueError):
            return False

    def close(self) -> None:
        if self.archive is not None:
            self.archive.close()


def import_strata_capture(
    capture_path: str | Path,
    job_dir: str | Path,
    *,
    min_sharpness: float = 0.0,
    import_depth: bool = True,
) -> dict:
    """Convert Strata v1/v2 into the shared review manifest."""
    source = Path(capture_path).expanduser().resolve()
    target = Path(job_dir).expanduser().resolve()
    if not math.isfinite(min_sharpness) or min_sharpness < 0:
        raise ValueError("min_sharpness must be finite and non-negative")
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Job directory must be separate from the capture source")
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Job directory is not empty: {target}")

    reader = _CaptureReader(source)
    try:
        manifest_source = json.loads(reader.read("manifest.json"))
        if not isinstance(manifest_source, dict) or manifest_source.get("format") != "strata3d-capture":
            raise ValueError("Not a Strata:3D capture manifest")
        version = manifest_source.get("version")
        if version not in {1, 2}:
            raise ValueError("Only Strata:3D capture versions 1 and 2 are supported")
        state = manifest_source.get("state", "unknown")
        if state not in {"recording", "complete", "interrupted"}:
            raise ValueError("Unsupported Strata capture state")
        camera = manifest_source.get("camera")
        if not isinstance(camera, dict):
            raise ValueError("Strata manifest is missing camera metadata")
        declared_width, declared_height = camera.get("imageWidth"), camera.get("imageHeight")
        if (not isinstance(declared_width, int) or isinstance(declared_width, bool) or declared_width <= 0
                or not isinstance(declared_height, int) or isinstance(declared_height, bool) or declared_height <= 0):
            raise ValueError("Strata camera imageWidth/imageHeight must be positive integers")

        if state == "recording":
            warnings.append("capture_state_was_recording_when_exported")
        elif state == "interrupted":
            warnings.append("capture_was_interrupted")
        if version == 2:
            warnings.append("camera_poses_are_not_present_in_strata_v2_and_must_be_estimated_from_images")
        lines = reader.read("frames.jsonl").decode("utf-8", errors="replace").splitlines()
        if not lines:
            raise ValueError("Strata capture has no frame records")
        parsed = []
        warnings = []
        seen_indices: set[int] = set()
        previous_timestamp = -1
        previous_index = -1
        coordinate_segment = 0
        had_active_tracking = False
        previous_tracking_active = False
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                warnings.append(f"skipped_damaged_frames_jsonl_line_{line_number}")
                continue
            if not isinstance(record, dict):
                warnings.append(f"skipped_non_object_frames_jsonl_line_{line_number}")
                continue
            index = record.get("index")
            timestamp = record.get("timestampNs")
            if (not isinstance(index, int) or isinstance(index, bool) or index <= 0
                    or index in seen_indices or index <= previous_index):
                raise ValueError(f"Frame line {line_number} has duplicate or non-increasing index")
            if (not isinstance(timestamp, int) or isinstance(timestamp, bool)
                    or timestamp <= 0 or timestamp <= previous_timestamp):
                raise ValueError(f"Frame line {line_number} has invalid/non-increasing timestampNs")
            image_rel = _safe_relative(record.get("image"), f"Frame {index} image")
            seen_indices.add(index)
            previous_index = index
            previous_timestamp = timestamp
            tracking = record.get("tracking")
            frame_segment = coordinate_segment
            if version == 1:
                tracking_active = tracking == "tracking"
                if tracking_active and had_active_tracking and not previous_tracking_active:
                    coordinate_segment += 1
                frame_segment = coordinate_segment
                if tracking_active:
                    had_active_tracking = True
                previous_tracking_active = tracking_active
            try:
                image_bytes = reader.read(image_rel)
            except FileNotFoundError:
                warnings.append(f"skipped_missing_image_frame_{index}")
                continue
            try:
                with Image.open(io.BytesIO(image_bytes)) as im:
                    image_width, image_height = im.size
                    im.verify()
            except Exception:
                warnings.append(f"skipped_unreadable_image_frame_{index}")
                continue
            intr = record.get("intrinsics")
            if not isinstance(intr, dict):
                raise ValueError(f"Frame {index} is missing intrinsics")
            intrinsics = {}
            for key in ("fx", "fy", "cx", "cy"):
                intrinsics[key] = _number(intr.get(key), f"Frame {index} intrinsics.{key}")
            width, height = intr.get("width"), intr.get("height")
            if (not isinstance(width, int) or isinstance(width, bool) or width <= 0
                    or not isinstance(height, int) or isinstance(height, bool) or height <= 0
                    or intrinsics["fx"] <= 0 or intrinsics["fy"] <= 0):
                raise ValueError(f"Frame {index} has invalid intrinsics dimensions/focal lengths")
            if (width, height) != (image_width, image_height):
                raise ValueError(f"Frame {index} intrinsics resolution does not match stored image dimensions")
            rotation_degrees = record.get("rotationDegrees", 0)
            if rotation_degrees not in {0, 90, 180, 270}:
                raise ValueError(f"Frame {index} rotationDegrees must be 0, 90, 180 or 270")
            sharpness = _number(record.get("sharpness", 0.0), f"Frame {index} sharpness")
            if sharpness < 0:
                raise ValueError(f"Frame {index} sharpness cannot be negative")

            orientation = record.get("orientation")
            orientation_matrix = None
            if orientation is not None:
                orientation_matrix = _quaternion_matrix(orientation, f"Frame {index} orientation")
            pose_matrix = None
            translation = None
            selected = sharpness >= min_sharpness
            reasons = []
            if version == 1:
                if tracking != "tracking":
                    selected = False
                    reasons.append("tracking_not_active")
                pose = record.get("pose")
                if pose is not None:
                    if not isinstance(pose, dict):
                        raise ValueError(f"Frame {index} pose must be an object")
                    pose_matrix = _quaternion_matrix(pose.get("q"), f"Frame {index} pose.q")
                    t = pose.get("t")
                    if not isinstance(t, list) or len(t) != 3:
                        raise ValueError(f"Frame {index} pose.t must contain three values")
                    translation = [_number(v, f"Frame {index} pose.t") for v in t]
                elif import_depth and record.get("depth") is not None:
                    warnings.append(f"frame_{index}_depth_omitted_because_pose_is_missing")
                if sharpness < min_sharpness:
                    reasons.append("below_min_sharpness")
            elif sharpness < min_sharpness:
                reasons.append("below_min_sharpness")

            depth_rel = None
            confidence_rel = None
            depth_info = record.get("depth") if version == 1 and import_depth else None
            if depth_info is not None and pose_matrix is not None and translation is not None:
                if not isinstance(depth_info, dict):
                    raise ValueError(f"Frame {index} depth metadata must be an object")
                depth_file = _safe_relative(depth_info.get("file"), f"Frame {index} depth file")
                depth_width, depth_height = depth_info.get("width"), depth_info.get("height")
                if (not isinstance(depth_width, int) or isinstance(depth_width, bool) or depth_width <= 0
                        or not isinstance(depth_height, int) or isinstance(depth_height, bool) or depth_height <= 0):
                    raise ValueError(f"Frame {index} depth dimensions must be positive integers")
                raw_depth = reader.read(depth_file)
                expected_depth_bytes = depth_width * depth_height * 2
                if len(raw_depth) != expected_depth_bytes:
                    raise ValueError(f"Frame {index} raw .d16 byte count does not match its dimensions")
                depth_array = np.frombuffer(raw_depth, dtype="<u2").reshape((depth_height, depth_width)).astype(np.uint16)
                depth_rel = f"depth/depth_{index:05d}.png"
                depth_png = io.BytesIO()
                Image.fromarray(depth_array).save(depth_png, format="PNG")
                confidence_file = depth_info.get("confidence")
                confidence_png_bytes = None
                if confidence_file:
                    confidence_file = _safe_relative(confidence_file, f"Frame {index} confidence file")
                    raw_confidence = reader.read(confidence_file)
                    if len(raw_confidence) != depth_width * depth_height:
                        raise ValueError(f"Frame {index} raw .c8 byte count does not match depth dimensions")
                    confidence_array = np.frombuffer(raw_confidence, dtype=np.uint8).reshape((depth_height, depth_width))
                    confidence_png = io.BytesIO()
                    Image.fromarray(confidence_array, mode="L").save(confidence_png, format="PNG")
                    confidence_png_bytes = confidence_png.getvalue()
                    confidence_rel = f"confidence/confidence_{index:05d}.png"
                parsed.append({
                    "index": index, "timestamp_ns": timestamp, "image_rel": image_rel,
                    "image_bytes": image_bytes, "intrinsics": intrinsics, "width": width, "height": height,
                    "rotation_degrees": rotation_degrees, "sharpness": sharpness, "orientation": orientation,
                    "orientation_matrix": orientation_matrix, "pose_matrix": pose_matrix, "translation": translation,
                    "tracking": tracking, "selected": selected, "reasons": reasons,
                    "coordinate_segment": frame_segment,
                    "depth_png": depth_png.getvalue(), "depth_rel": depth_rel,
                    "confidence_png": confidence_png_bytes, "confidence_rel": confidence_rel,
                    "exposure_ns": record.get("exposureNs"), "iso": record.get("iso"),
                    "focus_diopters": record.get("focusDiopters"), "manual": bool(record.get("manual", False)),
                })
            else:
                parsed.append({
                    "index": index, "timestamp_ns": timestamp, "image_rel": image_rel,
                    "image_bytes": image_bytes, "intrinsics": intrinsics, "width": width, "height": height,
                    "rotation_degrees": rotation_degrees, "sharpness": sharpness, "orientation": orientation,
                    "orientation_matrix": orientation_matrix, "pose_matrix": pose_matrix, "translation": translation,
                    "tracking": tracking, "selected": selected, "reasons": reasons,
                    "coordinate_segment": frame_segment,
                    "depth_png": None, "depth_rel": None, "confidence_png": None, "confidence_rel": None,
                    "exposure_ns": record.get("exposureNs"), "iso": record.get("iso"),
                    "focus_diopters": record.get("focusDiopters"), "manual": bool(record.get("manual", False)),
                })
        if not parsed:
            raise ValueError("No readable image frames found in Strata capture")
        declared_count = manifest_source.get("frameCount")
        if isinstance(declared_count, int) and not isinstance(declared_count, bool) and declared_count != len(parsed):
            warnings.append("declared_frame_count_differs_from_imported_readable_frames")
        target.mkdir(parents=True, exist_ok=True)
        (target / "frames").mkdir()
        manifest = {
            "schema_version": 1,
            "job_id": target.name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "sampling_fps": None,
            "source_format": f"strata3d-capture-v{version}",
            "capture": {
                "capture_id": manifest_source.get("id"),
                "name": manifest_source.get("name"),
                "state": state,
                "app_version": manifest_source.get("appVersion"),
                "device": manifest_source.get("device"),
                "camera": camera,
                "frame_count_declared": manifest_source.get("frameCount"),
                "coverage": manifest_source.get("coverage"),
                "target": manifest_source.get("target"),
                "object_tap": manifest_source.get("objectTap"),
                "intrinsics_source": camera.get("intrinsicsSource"),
            },
            "coordinate_frame": {
                "handedness": "right", "up_axis": "y_up", "camera_forward": "-z",
                "unit": "m" if version == 1 else None,
                "pose_convention": "camera_to_world" if version == 1 else None,
            },
            "sources": [{
                "source_type": "strata_capture",
                "source_name": source.name,
                "capture_id": manifest_source.get("id"),
                "capture_version": version,
                "sampled_count": len(parsed),
                "selected_count": sum(item["selected"] for item in parsed),
            }],
            "frames": [],
            "warnings": warnings,
        }
        try:
            for ordinal, item in enumerate(parsed, start=1):
                suffix = Path(item["image_rel"]).suffix.lower() or ".jpg"
                image_name = f"frame_{ordinal:05d}{suffix}"
                (target / "frames" / image_name).write_bytes(item["image_bytes"])
                if item["depth_png"] is not None:
                    depth_dir = target / "depth"
                    depth_dir.mkdir(exist_ok=True)
                    (target / item["depth_rel"]).write_bytes(item["depth_png"])
                if item["confidence_png"] is not None:
                    confidence_dir = target / "confidence"
                    confidence_dir.mkdir(exist_ok=True)
                    (target / item["confidence_rel"]).write_bytes(item["confidence_png"])
                sensor_metadata = {
                    "strata_capture_version": version,
                    "intrinsics": {**item["intrinsics"], "width": item["width"], "height": item["height"]},
                    "tracking_state": item["tracking"],
                    "rotation_degrees_clockwise": item["rotation_degrees"],
                    "coordinate_segment": item["coordinate_segment"] if version == 1 else None,
                    "device_orientation_to_world": item["orientation"],
                    "device_orientation_matrix": item["orientation_matrix"],
                }
                if item["pose_matrix"] is not None:
                    sensor_metadata["pose_world_from_camera"] = {
                        "R": item["pose_matrix"], "t": item["translation"]
                    }
                    sensor_metadata["coordinate_segment"] = item["coordinate_segment"]
                manifest["frames"].append({
                    "source_type": "strata_capture",
                    "clip_id": manifest_source.get("id"),
                    "source_name": source.name,
                    "frame_index": item["index"],
                    "timestamp_ns": item["timestamp_ns"],
                    "timestamp_seconds": item["timestamp_ns"] / 1e9,
                    "sharpness": item["sharpness"],
                    "selected": item["selected"],
                    "rejection_reason": ",".join(item["reasons"]) if item["reasons"] else None,
                    "output_path": f"frames/{image_name}",
                    "depth_path": item["depth_rel"],
                    "depth_confidence_path": item["confidence_rel"],
                    "sensor_metadata": sensor_metadata,
                    "exposure_ns": item["exposure_ns"],
                    "iso": item["iso"],
                    "focus_diopters": item["focus_diopters"],
                    "manual": item["manual"],
                })
            output_manifest = target / "manifest.json"
            temporary = output_manifest.with_name(output_manifest.name + ".tmp")
            try:
                temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                temporary.replace(output_manifest)
            finally:
                temporary.unlink(missing_ok=True)
            return manifest
        except Exception:
            shutil.rmtree(target, ignore_errors=True)
            raise
    finally:
        reader.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, help="Strata capture folder or exported ZIP")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", default="data/jobs")
    parser.add_argument("--min-sharpness", type=float, default=0.0)
    parser.add_argument("--no-depth", action="store_true", help="import photos/metadata only")
    args = parser.parse_args()
    if Path(args.job_id).name != args.job_id or args.job_id in {"", ".", ".."}:
        parser.error("--job-id must be a simple directory name")
    root = Path(args.output).expanduser().resolve()
    result = import_strata_capture(
        args.capture, root / args.job_id,
        min_sharpness=args.min_sharpness, import_depth=not args.no_depth,
    )
    print(json.dumps({
        "job_id": result["job_id"],
        "capture_version": result["sources"][0]["capture_version"],
        "frame_count": len(result["frames"]),
        "selected_count": result["sources"][0]["selected_count"],
        "depth_frame_count": sum(frame["depth_path"] is not None for frame in result["frames"]),
        "manifest": str(root / args.job_id / "manifest.json"),
        "warnings": result["warnings"],
    }, indent=2))


if __name__ == "__main__":
    main()
