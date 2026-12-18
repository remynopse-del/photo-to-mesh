#!/usr/bin/env python
"""Pre-reconstruction diagnostics for a reference-ingestion manifest.

This module reports measurable capture coverage and data-integrity warnings.
It deliberately does not claim to estimate geometric accuracy or viewpoint
coverage from image metadata alone.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median
from typing import Any


def analyze_manifest(
    manifest_path: str | Path,
    *,
    min_selected_frames: int = 8,
    max_timestamp_gap_seconds: float = 3.0,
    min_sharpness: float = 0.0,
) -> dict[str, Any]:
    """Summarize selected reference frames and emit actionable warnings."""
    if min_selected_frames < 1:
        raise ValueError("min_selected_frames must be at least 1")
    if not math.isfinite(max_timestamp_gap_seconds) or max_timestamp_gap_seconds <= 0:
        raise ValueError("max_timestamp_gap_seconds must be positive and finite")
    if not math.isfinite(min_sharpness) or min_sharpness < 0:
        raise ValueError("min_sharpness must be non-negative and finite")

    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    frames = manifest.get("frames")
    if not isinstance(frames, list):
        raise ValueError("Manifest must contain a frames array")

    selected: list[dict[str, Any]] = []
    invalid_selected: list[int] = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict) or frame.get("selected") is not True:
            continue
        sharpness = frame.get("sharpness")
        if not isinstance(sharpness, (int, float)) or not math.isfinite(sharpness):
            invalid_selected.append(index)
            continue
        selected.append(frame)

    warnings: list[str] = []
    if invalid_selected:
        warnings.append(
            f"{len(invalid_selected)} selected frame record(s) have missing or invalid sharpness metadata."
        )
    if len(selected) < min_selected_frames:
        warnings.append(
            f"Only {len(selected)} usable selected frame(s); target at least {min_selected_frames}."
        )

    by_source: dict[str, list[dict[str, Any]]] = {}
    for frame in selected:
        source_id = str(frame.get("clip_id") or frame.get("photo_id") or frame.get("source_name") or "unknown")
        by_source.setdefault(source_id, []).append(frame)

    source_summaries = []
    all_gaps: list[float] = []
    timestamped_count = 0
    for source_id, source_frames in sorted(by_source.items()):
        times = [
            float(frame.get("timestamp_seconds", frame.get("timestamp")))
            for frame in source_frames
            if isinstance(frame.get("timestamp_seconds", frame.get("timestamp")), (int, float))
            and math.isfinite(frame.get("timestamp_seconds", frame.get("timestamp")))
        ]
        times.sort()
        gaps = [right - left for left, right in zip(times, times[1:])]
        all_gaps.extend(gaps)
        timestamped_count += len(times)
        largest_gap = max(gaps, default=None)
        if largest_gap is not None and largest_gap > max_timestamp_gap_seconds:
            warnings.append(
                f"Source {source_id} has a {largest_gap:.2f}s selected-frame gap "
                f"(limit {max_timestamp_gap_seconds:.2f}s)."
            )
        source_summaries.append({
            "source_id": source_id,
            "selected_frames": len(source_frames),
            "timestamped_frames": len(times),
            "time_span_seconds": round(times[-1] - times[0], 3) if len(times) > 1 else 0.0,
            "largest_gap_seconds": round(largest_gap, 3) if largest_gap is not None else None,
        })

    sharpness_values = [float(frame["sharpness"]) for frame in selected]
    below_threshold = sum(value < min_sharpness for value in sharpness_values)
    if below_threshold:
        warnings.append(
            f"{below_threshold} selected frame(s) fall below the requested sharpness threshold "
            f"of {min_sharpness:.2f}."
        )
    if selected and timestamped_count == 0:
        warnings.append("No selected frames have timestamps; temporal coverage cannot be assessed.")

    return {
        "schema_version": 1,
        "job_id": manifest.get("job_id"),
        "manifest": str(path),
        "selected_frame_count": len(selected),
        "source_count": len(manifest.get("sources")) if isinstance(manifest.get("sources"), list) else len(by_source),
        "sharpness": {
            "minimum": round(min(sharpness_values), 3) if sharpness_values else None,
            "median": round(median(sharpness_values), 3) if sharpness_values else None,
            "maximum": round(max(sharpness_values), 3) if sharpness_values else None,
            "below_threshold_count": below_threshold,
            "threshold": min_sharpness,
        },
        "timestamp_coverage": {
            "timestamped_frame_count": timestamped_count,
            "largest_gap_seconds": round(max(all_gaps), 3) if all_gaps else None,
            "max_gap_limit_seconds": max_timestamp_gap_seconds,
        },
        "sources": source_summaries,
        "warnings": warnings,
        "ready_for_reconstruction": bool(selected) and not invalid_selected and len(selected) >= min_selected_frames,
        "limitations": [
            "Sharpness is a focus proxy, not a measure of geometric accuracy.",
            "Timestamps are only as accurate as the source manifest; sampled video timestamps may be estimates.",
            "This report cannot infer 360-degree viewpoint coverage, hidden surfaces, scale accuracy, or scene rigidity.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="path to ingestion manifest.json")
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--max-gap", type=float, default=3.0)
    parser.add_argument("--min-sharpness", type=float, default=0.0)
    parser.add_argument("--output", default=None, help="optional JSON report path")
    args = parser.parse_args()
    report = analyze_manifest(
        args.manifest,
        min_selected_frames=args.min_frames,
        max_timestamp_gap_seconds=args.max_gap,
        min_sharpness=args.min_sharpness,
    )
    rendered = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).expanduser().write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
