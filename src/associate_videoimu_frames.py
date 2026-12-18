#!/usr/bin/env python3
"""Associate VideoIMUCapture protobuf frame metadata with decoded MP4 frames.

Upstream assigns frame_number from the encoded output-sample counter and writes
that counter beside the encoder presentation timestamp. Its recording writer
then joins that timestamp to Camera2 frame metadata within 10 microseconds.
This tool uses the frame counter as the primary key and independently checks
relative MP4 PTS timing; it never guesses a match from nominal FPS.
"""
from __future__ import annotations
import argparse
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any


def _pts_seconds(frame: dict[str, Any], index: int) -> float:
    raw = frame.get("best_effort_timestamp_time")
    if raw in (None, "N/A"):
        raw = frame.get("pkt_pts_time")
    if raw in (None, "N/A"):
        raise ValueError(f"decoded MP4 frame {index} has no usable presentation timestamp")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"decoded MP4 frame {index} has invalid PTS {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"decoded MP4 frame {index} has non-finite PTS")
    return value


def associate_frames(metadata_report: dict[str, Any], probe: dict[str, Any], *,
                     max_timing_residual_ms: float = 2.0) -> dict[str, Any]:
    """Build frame-index associations and report relative PTS/time consistency."""
    if not math.isfinite(max_timing_residual_ms) or max_timing_residual_ms < 0:
        raise ValueError("max_timing_residual_ms must be finite and non-negative")
    metadata_frames = metadata_report.get("video_frames")
    decoded_frames = probe.get("frames")
    if not isinstance(metadata_frames, list) or not isinstance(decoded_frames, list):
        raise ValueError("metadata report video_frames and ffprobe frames must be arrays")
    if not decoded_frames:
        raise ValueError("ffprobe returned no decoded video frames")
    pts = [_pts_seconds(frame, i) for i, frame in enumerate(decoded_frames)]
    for i in range(1, len(pts)):
        if pts[i] <= pts[i - 1]:
            raise ValueError(f"decoded MP4 PTS must be strictly increasing (frame {i})")
    seen: set[int] = set()
    rows: list[dict[str, Any]] = []
    previous_index = -1
    for item_index, item in enumerate(metadata_frames):
        if not isinstance(item, dict):
            raise ValueError(f"video_frames[{item_index}] must be an object")
        try:
            frame_number = int(item["frame_number"])
            time_ns = int(item["time_ns"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"video_frames[{item_index}] requires integer frame_number and time_ns") from exc
        if frame_number < 0 or frame_number >= len(pts):
            raise ValueError(f"frame_number {frame_number} is outside decoded MP4 range 0..{len(pts)-1}")
        if frame_number in seen:
            raise ValueError(f"duplicate frame_number {frame_number}")
        if frame_number <= previous_index:
            raise ValueError("metadata frame_number values must be strictly increasing")
        if time_ns <= 0:
            raise ValueError(f"frame_number {frame_number} has non-positive time_ns")
        seen.add(frame_number)
        previous_index = frame_number
        rows.append({"frame_number": frame_number, "decoded_frame_index": frame_number,
                     "camera_time_ns": time_ns, "mp4_pts_seconds": pts[frame_number]})
    if not rows:
        raise ValueError("metadata report contains no video frames to associate")
    offsets = [row["camera_time_ns"] / 1e9 - row["mp4_pts_seconds"] for row in rows]
    clock_offset_seconds = statistics.median(offsets)
    for row, offset in zip(rows, offsets):
        residual_ms = (offset - clock_offset_seconds) * 1000.0
        row["clock_offset_corrected_residual_ms"] = residual_ms
        row["timing_within_tolerance"] = abs(residual_ms) <= max_timing_residual_ms
    residuals = [abs(row["clock_offset_corrected_residual_ms"]) for row in rows]
    max_residual = max(residuals)
    unmatched_decoded = sorted(set(range(len(pts))) - seen)
    warnings = []
    if unmatched_decoded:
        warnings.append("some decoded MP4 frames have no protobuf camera metadata")
    if max_residual > max_timing_residual_ms:
        warnings.append("MP4 PTS and protobuf camera timestamps do not agree after constant clock-offset correction")
    return {
        "schema_version": 1,
        "association_method": "upstream_encoded_frame_counter_plus_mp4_presentation_timestamp_audit",
        "decoded_video_frame_count": len(pts),
        "protobuf_camera_frame_count": len(rows),
        "unmatched_decoded_frame_count": len(unmatched_decoded),
        "unmatched_decoded_frame_indices": unmatched_decoded,
        "estimated_camera_clock_minus_mp4_pts_offset_seconds": clock_offset_seconds,
        "max_clock_offset_corrected_residual_ms": max_residual,
        "median_clock_offset_corrected_residual_ms": statistics.median(residuals),
        "max_timing_residual_ms": max_timing_residual_ms,
        "timing_check_passed": max_residual <= max_timing_residual_ms,
        "associations": rows,
        "warnings": warnings,
        "limitations": [
            "The upstream frame counter is the primary association key; this assumes the MP4 is the exact paired recording and has not been trimmed, re-encoded, or had frames inserted/removed.",
            "A constant clock offset is estimated; this does not calibrate camera-to-IMU time offset or sensor extrinsics.",
            "A timing pass validates timestamp consistency, not camera pose accuracy, rolling-shutter correction, or metric reconstruction.",
            "Frames without protobuf metadata remain unannotated; they are not assigned interpolated camera metadata.",
        ],
    }


def probe_video(video_path: str | Path, ffprobe: str = "ffprobe") -> dict[str, Any]:
    command = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_frames",
               "-show_entries", "frame=best_effort_timestamp_time,pkt_pts_time",
               "-of", "json", str(Path(video_path).expanduser().resolve())]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"ffprobe executable not found: {ffprobe}") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffprobe failed: {exc.stderr.strip()}") from exc
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("ffprobe returned invalid JSON") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-report", required=True, help="JSON output from import_videoimu_metadata.py")
    parser.add_argument("--video", required=True, help="paired, untrimmed VideoIMUCapture MP4")
    parser.add_argument("--output", required=True, help="new association audit JSON")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--max-timing-residual-ms", type=float, default=2.0)
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        parser.error(f"refusing to overwrite {output}")
    metadata = json.loads(Path(args.metadata_report).read_text(encoding="utf-8"))
    report = associate_frames(metadata, probe_video(args.video, args.ffprobe),
                               max_timing_residual_ms=args.max_timing_residual_ms)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(json.dumps({"decoded_video_frame_count": report["decoded_video_frame_count"],
                      "protobuf_camera_frame_count": report["protobuf_camera_frame_count"],
                      "timing_check_passed": report["timing_check_passed"],
                      "max_clock_offset_corrected_residual_ms": report["max_clock_offset_corrected_residual_ms"],
                      "warnings": report["warnings"]}, indent=2))


if __name__ == "__main__":
    main()
