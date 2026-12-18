#!/usr/bin/env python
"""Promote reviewed frames from an ingestion manifest into a reconstruction input folder.

Example:
  python src/prepare_reconstruction.py data/jobs/scan_01/manifest.json --all-selected
  python src/prepare_reconstruction.py data/jobs/scan_01/manifest.json --include 0 5 8
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def prepare_reconstruction(
    manifest_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    include_indices: list[int] | None = None,
    all_selected: bool = False,
) -> dict:
    manifest_file = Path(manifest_path).expanduser().resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(manifest_file)
    if include_indices is None and not all_selected:
        raise ValueError("Choose explicit --include indices or --all-selected.")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    records = manifest.get("frames")
    if not isinstance(records, list):
        raise ValueError("Manifest must contain a frames array.")

    requested = set(include_indices or [])
    if any(index < 0 or index >= len(records) for index in requested):
        raise IndexError("A requested frame index is outside the manifest.")
    selected = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        if all_selected and record.get("selected") is True:
            selected.append((index, record))
        elif index in requested:
            if record.get("selected") is not True:
                raise ValueError(f"Frame {index} was rejected during ingestion; it cannot be promoted.")
            selected.append((index, record))
    if not selected:
        raise ValueError("No frames were selected for reconstruction.")

    job_root = manifest_file.parent.resolve()
    target = Path(output_dir).expanduser().resolve() if output_dir else job_root / "reconstruction_input"
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty reconstruction folder: {target}")
    images_dir = target / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    promoted = []
    try:
        for ordinal, (manifest_index, record) in enumerate(selected, start=1):
            relative = record.get("output_path")
            if not isinstance(relative, str) or not relative:
                raise ValueError(f"Frame {manifest_index} has no output_path.")
            source = (job_root / relative).resolve()
            if job_root not in source.parents or not source.is_file():
                raise ValueError(f"Frame {manifest_index} points outside the job or to a missing file.")
            suffix = source.suffix.lower() or ".jpg"
            name = f"image_{ordinal:05d}{suffix}"
            shutil.copy2(source, images_dir / name)
            depth_file = record.get("depth_path")
            if depth_file is not None:
                if not isinstance(depth_file, str) or not depth_file:
                    raise ValueError(f"Frame {manifest_index} has an invalid depth_path.")
                depth_source = (job_root / depth_file).resolve()
                if job_root not in depth_source.parents or not depth_source.is_file():
                    raise ValueError(f"Frame {manifest_index} depth_path escapes the job or is missing.")
            confidence_file = record.get("depth_confidence_path")
            if confidence_file is not None:
                if not isinstance(confidence_file, str) or not confidence_file:
                    raise ValueError(f"Frame {manifest_index} has an invalid depth_confidence_path.")
                confidence_source = (job_root / confidence_file).resolve()
                if job_root not in confidence_source.parents or not confidence_source.is_file():
                    raise ValueError(f"Frame {manifest_index} depth_confidence_path escapes the job or is missing.")
                if depth_file is None:
                    raise ValueError(f"Frame {manifest_index} cannot include depth confidence without depth.")
            promoted.append({
                "manifest_index": manifest_index,
                "file": f"images/{name}",
                "clip_id": record.get("clip_id"),
                "source_name": record.get("source_name"),
                "frame_index": record.get("frame_index"),
                "timestamp_seconds": record.get("timestamp_seconds"),
                "timestamp_ns": record.get("timestamp_ns"),
                "coordinate_segment": (record.get("sensor_metadata") or {}).get("coordinate_segment"),
                "depth_file": depth_file,
                "depth_confidence_file": confidence_file,
                "sensor_metadata": record.get("sensor_metadata"),
            })
        result = {
            "schema_version": 1,
            "job_id": manifest.get("job_id"),
            "source_manifest": str(manifest_file),
            "image_count": len(promoted),
            "images": promoted,
        }
        (target / "reconstruction_input.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="path to manifest.json")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all-selected", action="store_true", help="promote all ingestion-selected frames")
    group.add_argument("--include", nargs="+", type=int, help="zero-based manifest frame indices to promote")
    parser.add_argument("--output", default=None, help="optional empty output folder")
    args = parser.parse_args()
    result = prepare_reconstruction(
        args.manifest, args.output, include_indices=args.include, all_selected=args.all_selected
    )
    print(f"Prepared {result['image_count']} images in {args.output or 'reconstruction_input'}")


if __name__ == "__main__":
    main()
