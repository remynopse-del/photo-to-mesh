#!/usr/bin/env python
"""Refine alignment of two point clouds with Open3D point-to-point ICP.

ICP is a local optimizer: supply a rough source-to-target transform when the
clouds are not already close. It estimates rigid motion, never scale.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _validate_transform(value: Any) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Initial transform must be a finite 4x4 matrix")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("Initial transform must have homogeneous last row [0, 0, 0, 1]")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3):
        raise ValueError("Initial transform rotation must be orthonormal; ICP does not estimate scale")
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, rel_tol=1e-3, abs_tol=1e-3):
        raise ValueError("Initial transform rotation must have determinant +1")
    return matrix


def align_point_clouds(
    source_path: str | Path,
    target_path: str | Path,
    output_path: str | Path,
    *,
    initial_transform: Any = None,
    max_correspondence_distance: float = 0.02,
    max_iterations: int = 100,
    min_fitness: float = 0.25,
) -> dict[str, Any]:
    """Align source to target, save the aligned source, and return an audit report."""
    try:
        import open3d as o3d
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Install the project Open3D dependency to align point clouds") from exc

    source_file = Path(source_path).expanduser().resolve()
    target_file = Path(target_path).expanduser().resolve()
    output_file = Path(output_path).expanduser().resolve()
    if not source_file.is_file():
        raise FileNotFoundError(source_file)
    if not target_file.is_file():
        raise FileNotFoundError(target_file)
    if source_file == target_file or output_file in {source_file, target_file}:
        raise ValueError("Source, target, and output paths must be different")
    if output_file.exists():
        raise FileExistsError(f"Refusing to overwrite aligned cloud: {output_file}")
    if not math.isfinite(max_correspondence_distance) or max_correspondence_distance <= 0:
        raise ValueError("max_correspondence_distance must be positive and finite")
    if not isinstance(max_iterations, int) or not 1 <= max_iterations <= 5000:
        raise ValueError("max_iterations must be an integer between 1 and 5000")
    if not math.isfinite(min_fitness) or not 0 <= min_fitness <= 1:
        raise ValueError("min_fitness must be between 0 and 1")

    transform = _validate_transform(
        np.eye(4) if initial_transform is None else initial_transform
    )
    source = o3d.io.read_point_cloud(str(source_file))
    target = o3d.io.read_point_cloud(str(target_file))
    if source.is_empty() or target.is_empty():
        raise ValueError("Source and target point clouds must both contain points")
    if not np.isfinite(np.asarray(source.points)).all() or not np.isfinite(np.asarray(target.points)).all():
        raise ValueError("Point clouds contain non-finite coordinates")

    registration = o3d.pipelines.registration
    before = registration.evaluate_registration(
        source, target, max_correspondence_distance, transform
    )
    result = registration.registration_icp(
        source,
        target,
        max_correspondence_distance,
        transform,
        registration.TransformationEstimationPointToPoint(),
        registration.ICPConvergenceCriteria(max_iteration=max_iterations),
    )
    aligned = o3d.geometry.PointCloud(source)
    aligned.transform(result.transformation)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(output_file), aligned):
        raise RuntimeError(f"Open3D failed to write aligned point cloud: {output_file}")

    warnings = []
    if float(result.fitness) < min_fitness:
        warnings.append(
            f"Final overlap fitness {float(result.fitness):.4f} is below the configured "
            f"minimum {min_fitness:.4f}; inspect alignment and overlap."
        )
    if not output_file.is_file() or output_file.stat().st_size == 0:
        raise RuntimeError("Aligned point cloud output is missing or empty")

    report = {
        "schema_version": 1,
        "source": str(source_file),
        "target": str(target_file),
        "aligned_output": str(output_file),
        "method": "point_to_point_icp",
        "source_to_target_transform": np.asarray(result.transformation).tolist(),
        "initial_transform": transform.tolist(),
        "initial_fitness": float(before.fitness),
        "initial_inlier_rmse": float(before.inlier_rmse),
        "final_fitness": float(result.fitness),
        "final_inlier_rmse": float(result.inlier_rmse),
        "max_correspondence_distance": max_correspondence_distance,
        "max_iterations": max_iterations,
        "min_fitness": min_fitness,
        "source_point_count": len(source.points),
        "target_point_count": len(target.points),
        "warnings": warnings,
        "status": "review_required" if warnings else "passed_checks",
        "limitations": [
            "ICP is a local optimizer and needs a sufficiently good initial alignment.",
            "ICP estimates rigid rotation and translation only; it does not estimate or repair scale.",
            "Fitness and inlier RMSE describe overlap, not absolute geometric accuracy.",
            "Partial overlap, repeated geometry, moving objects, and outliers can produce misleading alignments.",
        ],
    }
    sidecar = output_file.with_suffix(output_file.suffix + ".alignment.json")
    if sidecar.exists():
        raise FileExistsError(f"Refusing to overwrite alignment report: {sidecar}")
    report["report_file"] = str(sidecar)
    sidecar.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--initial-transform", help="JSON file containing a 4x4 source-to-target matrix")
    parser.add_argument("--max-distance", type=float, default=0.02)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--min-fitness", type=float, default=0.25)
    args = parser.parse_args()
    initial = None
    if args.initial_transform:
        data = json.loads(Path(args.initial_transform).expanduser().read_text(encoding="utf-8"))
        initial = data.get("transform") if isinstance(data, dict) else data
    report = align_point_clouds(
        args.source, args.target, args.output,
        initial_transform=initial,
        max_correspondence_distance=args.max_distance,
        max_iterations=args.iterations,
        min_fitness=args.min_fitness,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
