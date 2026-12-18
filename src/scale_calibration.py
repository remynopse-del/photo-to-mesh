#!/usr/bin/env python
"""Calibrate a reconstructed mesh to metres from one or more known distances.

Anchor endpoints are 3D coordinates in the unscaled reconstruction coordinate
system. A browser viewer can supply these after the user picks two points.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

UNIT_TO_METRES = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def _finite_vector(value: Any, label: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must contain exactly three coordinates")
    vector = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in vector):
        raise ValueError(f"{label} coordinates must be finite")
    return vector


def calculate_scale(
    anchors: list[dict[str, Any]],
    *,
    input_unit: str,
    consistency_tolerance: float = 0.03,
) -> dict[str, Any]:
    """Calculate a robust isotropic scale using median anchor ratios.

    Each anchor has point_a, point_b, measured_distance, and measured_unit.
    At least one independent known distance is required. Multiple anchors
    provide a consistency check; they do not magically correct bad point picks.
    """
    if input_unit not in UNIT_TO_METRES:
        raise ValueError("input_unit must be one of: m, cm, mm")
    if not isinstance(anchors, list) or not anchors:
        raise ValueError("At least one calibration anchor is required")
    if not math.isfinite(consistency_tolerance) or not 0 <= consistency_tolerance <= 0.25:
        raise ValueError("consistency_tolerance must be finite and between 0 and 0.25")

    ratios = []
    measurements = []
    for index, anchor in enumerate(anchors):
        if not isinstance(anchor, dict):
            raise ValueError(f"Anchor {index} must be an object")
        a = _finite_vector(anchor.get("point_a"), f"anchor {index} point_a")
        b = _finite_vector(anchor.get("point_b"), f"anchor {index} point_b")
        measured = float(anchor.get("measured_distance", 0))
        measured_unit = anchor.get("measured_unit")
        if measured_unit not in UNIT_TO_METRES:
            raise ValueError(f"Anchor {index} measured_unit must be m, cm, or mm")
        if not math.isfinite(measured) or measured <= 0:
            raise ValueError(f"Anchor {index} measured_distance must be positive and finite")
        observed = math.dist(a, b)
        if not math.isfinite(observed) or observed <= 1e-12:
            raise ValueError(f"Anchor {index} endpoints must be distinct")
        observed_metres = observed * UNIT_TO_METRES[input_unit]
        measured_metres = measured * UNIT_TO_METRES[measured_unit]
        ratios.append(measured_metres / observed_metres)
        measurements.append({
            "name": str(anchor.get("name") or f"anchor_{index + 1}"),
            "observed_distance_input_units": observed,
            "measured_distance": measured,
            "measured_unit": measured_unit,
            "scale_ratio_to_metres": ratios[-1],
        })

    ordered = sorted(ratios)
    middle = len(ordered) // 2
    scale = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    deviations = [abs(value - scale) / scale for value in ratios]
    max_deviation = max(deviations)
    if max_deviation > consistency_tolerance:
        raise ValueError(
            f"Calibration anchors disagree: maximum scale deviation "
            f"{max_deviation:.2%} exceeds tolerance {consistency_tolerance:.2%}"
        )
    return {
        "scale_factor": scale,
        "output_unit": "m",
        "anchor_count": len(anchors),
        "max_relative_deviation": max_deviation,
        "consistency_tolerance": consistency_tolerance,
        "anchors": measurements,
        "limitations": [
            "Calibration is isotropic and assumes the reconstruction has uniform scale error.",
            "Anchor endpoint selection error directly affects dimensional accuracy.",
            "A single anchor sets scale but cannot independently verify it.",
            "This does not validate hidden surfaces, shape accuracy, or camera geometry.",
        ],
    }


def scale_asset(
    input_path: str | Path,
    output_path: str | Path,
    calibration: dict[str, Any],
) -> dict[str, Any]:
    """Scale a Trimesh mesh/scene into metres and write a JSON audit sidecar."""
    try:
        import trimesh
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Install project dependencies (trimesh) to scale mesh assets") from exc

    source = Path(input_path).expanduser().resolve()
    target = Path(output_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == target:
        raise ValueError("Input and output paths must be different")
    if target.suffix.lower() not in {".glb", ".gltf", ".obj", ".stl", ".ply"}:
        raise ValueError("Output extension must be one of: .glb, .gltf, .obj, .stl, .ply")
    sidecar = target.with_suffix(target.suffix + ".scale.json")
    if target.exists() or sidecar.exists():
        raise FileExistsError(f"Refusing to overwrite calibrated output or sidecar: {target}")
    scale_factor = calibration.get("scale_factor")
    if not isinstance(scale_factor, (int, float)) or not math.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError("calibration scale_factor must be positive and finite")
    target.parent.mkdir(parents=True, exist_ok=True)

    geometry = trimesh.load(source, force="scene", process=False)
    if isinstance(geometry, trimesh.Scene):
        if not geometry.geometry:
            raise ValueError("Input scene contains no geometry")
        geometry.apply_scale(float(scale_factor))
        bounds = geometry.bounds
    else:  # defensive: force=scene normally returns a Scene
        geometry.apply_scale(float(scale_factor))
        bounds = geometry.bounds

    if bounds is None or not all(math.isfinite(float(v)) for v in bounds.flatten()):
        raise ValueError("Scaled asset has invalid or non-finite bounds")
    exported = geometry.export(file_type=target.suffix.lstrip("."))
    if isinstance(exported, str):
        target.write_text(exported, encoding="utf-8")
    else:
        target.write_bytes(exported)
    if not target.is_file() or target.stat().st_size == 0:
        raise RuntimeError(f"Mesh export did not produce a non-empty file: {target}")

    report = {
        "schema_version": 1,
        "input_file": str(source),
        "output_file": str(target),
        "coordinate_unit": "m",
        "scale": calibration,
        "bounds_metres": bounds.tolist(),
        "output_bytes": target.stat().st_size,
    }
    sidecar = target.with_suffix(target.suffix + ".scale.json")
    sidecar.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["sidecar_file"] = str(sidecar)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="input mesh file")
    parser.add_argument("--output", required=True, help="new output mesh path")
    parser.add_argument("--anchors", required=True, help="JSON file with anchor endpoints and known lengths")
    parser.add_argument("--input-unit", required=True, choices=sorted(UNIT_TO_METRES))
    parser.add_argument("--tolerance", type=float, default=0.03, help="maximum relative disagreement between anchors")
    args = parser.parse_args()
    anchors_data = json.loads(Path(args.anchors).expanduser().read_text(encoding="utf-8"))
    anchors = anchors_data.get("anchors") if isinstance(anchors_data, dict) else anchors_data
    calibration = calculate_scale(
        anchors, input_unit=args.input_unit, consistency_tolerance=args.tolerance
    )
    report = scale_asset(args.input, args.output, calibration)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
