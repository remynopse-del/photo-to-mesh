#!/usr/bin/env python
"""Find a rough point-cloud alignment with FPFH/RANSAC, then refine with ICP."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .pointcloud_alignment import _validate_transform
except ImportError:  # direct script execution
    from pointcloud_alignment import _validate_transform


def register_globally(
    source_path: str | Path,
    target_path: str | Path,
    output_path: str | Path,
    *,
    voxel_size: float = 0.02,
    ransac_iterations: int = 100000,
    confidence: float = 0.999,
    min_fitness: float = 0.15,
) -> dict[str, Any]:
    """Estimate source-to-target transform without an initial pose."""
    try:
        import open3d as o3d
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install the project Open3D dependency for global registration") from exc

    source_file = Path(source_path).expanduser().resolve()
    target_file = Path(target_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    report_path = output.with_suffix(output.suffix + ".global-registration.json")
    if not source_file.is_file():
        raise FileNotFoundError(source_file)
    if not target_file.is_file():
        raise FileNotFoundError(target_file)
    if source_file == target_file or output in {source_file, target_file}:
        raise ValueError("Source, target, and output paths must be different")
    if output.suffix.lower() not in {".ply", ".pcd", ".xyz", ".xyzn", ".xyzrgb", ".pts"}:
        raise ValueError("Output must use a supported point-cloud extension")
    if report_path in {source_file, target_file} or output.exists() or report_path.exists():
        raise FileExistsError(f"Refusing to overwrite an input, output, or report: {output}")
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be positive and finite")
    if not isinstance(ransac_iterations, int) or not 1 <= ransac_iterations <= 2_000_000:
        raise ValueError("ransac_iterations must be an integer between 1 and 2000000")
    if not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if not math.isfinite(min_fitness) or not 0 <= min_fitness <= 1:
        raise ValueError("min_fitness must be between 0 and 1")

    source = o3d.io.read_point_cloud(str(source_file))
    target = o3d.io.read_point_cloud(str(target_file))
    if source.is_empty() or target.is_empty():
        raise ValueError("Source and target point clouds must both contain points")
    if not np.isfinite(np.asarray(source.points)).all() or not np.isfinite(np.asarray(target.points)).all():
        raise ValueError("Point clouds contain non-finite coordinates")

    source_down = source.voxel_down_sample(voxel_size)
    target_down = target.voxel_down_sample(voxel_size)
    if len(source_down.points) < 10 or len(target_down.points) < 10:
        raise ValueError("Each cloud needs at least 10 points after voxel downsampling")
    normal_search = o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
    source_down.estimate_normals(normal_search)
    target_down.estimate_normals(normal_search)
    feature_search = o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100)
    source_feature = o3d.pipelines.registration.compute_fpfh_feature(source_down, feature_search)
    target_feature = o3d.pipelines.registration.compute_fpfh_feature(target_down, feature_search)

    registration = o3d.pipelines.registration
    global_distance = voxel_size * 1.5
    global_result = registration.registration_ransac_based_on_feature_matching(
        source_down,
        target_down,
        source_feature,
        target_feature,
        True,
        global_distance,
        registration.TransformationEstimationPointToPoint(False),
        3,
        [
            registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            registration.CorrespondenceCheckerBasedOnDistance(global_distance),
        ],
        registration.RANSACConvergenceCriteria(ransac_iterations, confidence),
    )
    initial_transform = _validate_transform(global_result.transformation)

    # Point-to-point refinement avoids assuming that estimated normals are reliable
    # on sparse, partial, or noisy phone captures.
    refine_distance = voxel_size * 0.75
    refined = registration.registration_icp(
        source,
        target,
        refine_distance,
        initial_transform,
        registration.TransformationEstimationPointToPoint(),
        registration.ICPConvergenceCriteria(max_iteration=100),
    )
    final_transform = _validate_transform(refined.transformation)
    aligned = o3d.geometry.PointCloud(source)
    aligned.transform(final_transform)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(output), aligned):
        raise RuntimeError(f"Open3D failed to write aligned point cloud: {output}")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Aligned point-cloud output is missing or empty")

    warnings = []
    if float(refined.fitness) < min_fitness:
        warnings.append(
            f"Final overlap fitness {float(refined.fitness):.4f} is below minimum {min_fitness:.4f}."
        )
    report = {
        "schema_version": 1,
        "source": str(source_file),
        "target": str(target_file),
        "aligned_output": str(output),
        "method": "fpfh_ransac_then_point_to_point_icp",
        "source_to_target_transform": final_transform.tolist(),
        "global_registration_fitness": float(global_result.fitness),
        "global_registration_inlier_rmse": float(global_result.inlier_rmse),
        "final_fitness": float(refined.fitness),
        "final_inlier_rmse": float(refined.inlier_rmse),
        "voxel_size": voxel_size,
        "global_correspondence_distance": global_distance,
        "refinement_correspondence_distance": refine_distance,
        "ransac_iterations": ransac_iterations,
        "ransac_confidence": confidence,
        "source_point_count": len(source.points),
        "target_point_count": len(target.points),
        "warnings": warnings,
        "status": "review_required" if warnings else "passed_thresholds_review_alignment",
        "limitations": [
            "Feature matching can fail on low-texture, repetitive, sparse, or heavily occluded geometry.",
            "RANSAC and ICP metrics measure correspondence quality, not physical dimensional accuracy.",
            "The estimated transform is rigid; it does not estimate or correct scale.",
            "Inspect alignment visually and verify with independent measurements before merging scans.",
        ],
    }
    report["report_file"] = str(report_path)
    try:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except OSError:
        output.unlink(missing_ok=True)
        raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--voxel-size", type=float, default=0.02)
    parser.add_argument("--ransac-iterations", type=int, default=100000)
    parser.add_argument("--confidence", type=float, default=0.999)
    parser.add_argument("--min-fitness", type=float, default=0.15)
    args = parser.parse_args()
    result = register_globally(
        args.source, args.target, args.output, voxel_size=args.voxel_size,
        ransac_iterations=args.ransac_iterations, confidence=args.confidence,
        min_fitness=args.min_fitness,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
