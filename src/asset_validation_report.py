#!/usr/bin/env python
"""Combine capture, scale-calibration, and mesh-integrity evidence in one report.

This is a read-only gate: it never modifies the reconstructed asset and never
claims that a clean mesh is geometrically accurate without ground-truth checks.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

try:
    from .mesh_quality import analyze_mesh
    from .reference_quality import analyze_manifest
except ImportError:  # direct script execution
    from mesh_quality import analyze_mesh
    from reference_quality import analyze_manifest


def _read_scale_report(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    report = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("Scale report must be a JSON object")
    scale = report.get("scale")
    if not isinstance(scale, dict):
        raise ValueError("Scale report must contain a scale calibration object")
    anchor_count = scale.get("anchor_count")
    if not isinstance(anchor_count, int) or isinstance(anchor_count, bool) or anchor_count < 1:
        raise ValueError("Scale report must contain at least one valid calibration anchor")
    if report.get("coordinate_unit") != "m":
        raise ValueError("Scale report must confirm metre coordinates")
    bounds = report.get("bounds_metres")
    if (not isinstance(bounds, list) or len(bounds) != 2
            or any(not isinstance(row, list) or len(row) != 3 for row in bounds)
            or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   for row in bounds for value in row)):
        raise ValueError("Scale report must contain finite 2x3 bounds in metres")
    return {"source": str(source), "anchor_count": anchor_count, "coordinate_unit": "m",
            "scale_factor": scale.get("scale_factor"),
            "max_relative_deviation": scale.get("max_relative_deviation"),
            "bounds_metres": bounds}


def build_asset_validation_report(manifest_path: str | Path, asset_path: str | Path, *,
                                  scale_report_path: str | Path | None = None,
                                  min_selected_frames: int = 8,
                                  max_timestamp_gap_seconds: float = 3.0,
                                  min_sharpness: float = 0.0,
                                  require_watertight: bool = False) -> dict[str, Any]:
    """Combine available validation evidence without altering the source asset."""
    manifest = Path(manifest_path).expanduser().resolve()
    asset = Path(asset_path).expanduser().resolve()
    if manifest == asset:
        raise ValueError("Manifest and asset paths must be different")
    capture = analyze_manifest(manifest, min_selected_frames=min_selected_frames,
                               max_timestamp_gap_seconds=max_timestamp_gap_seconds,
                               min_sharpness=min_sharpness)
    mesh = analyze_mesh(asset, require_watertight=require_watertight)
    scale = _read_scale_report(scale_report_path) if scale_report_path else None
    checks = {
        "capture_frame_threshold_met": bool(capture["ready_for_reconstruction"]),
        "mesh_integrity_warnings_absent": not bool(mesh["warnings"]),
        "measured_scale_audit_present": scale is not None,
        "watertightness_required": require_watertight,
    }
    missing = [name for name, passed in checks.items()
               if name != "watertightness_required" and not passed]
    warnings = list(capture["warnings"]) + list(mesh["warnings"])
    if scale is None:
        warnings.append("No scale-calibration sidecar supplied; dimensions are not certified in metres.")
    return {
        "schema_version": 1,
        "status": "ready_for_human_review" if not missing else "review_required",
        "checks": checks,
        "failed_or_missing_checks": missing,
        "capture": capture,
        "scale_calibration": scale,
        "mesh_integrity": mesh,
        "warnings": warnings,
        "limitations": [
            "Ready for human review is not a claim of geometric or dimensional accuracy.",
            "Independent measured dimensions or a ground-truth reference scan are still required to validate shape and scale.",
            "A clean mesh-integrity report cannot detect plausible but incorrect inferred or hidden geometry.",
            "Capture metadata cannot prove complete viewpoint coverage or scene rigidity.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--scale-report", default=None)
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--max-gap", type=float, default=3.0)
    parser.add_argument("--min-sharpness", type=float, default=0.0)
    parser.add_argument("--require-watertight", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    report = build_asset_validation_report(args.manifest, args.asset,
        scale_report_path=args.scale_report, min_selected_frames=args.min_frames,
        max_timestamp_gap_seconds=args.max_gap, min_sharpness=args.min_sharpness,
        require_watertight=args.require_watertight)
    rendered = json.dumps(report, indent=2)
    if args.output:
        output = Path(args.output).expanduser().resolve()
        if output in {Path(args.manifest).expanduser().resolve(), Path(args.asset).expanduser().resolve()}:
            parser.error("Output report must not overwrite the manifest or asset")
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            parser.error(f"Refusing to overwrite report: {output}")
        output.write_text(rendered + "\\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()