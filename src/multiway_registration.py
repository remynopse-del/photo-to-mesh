#!/usr/bin/env python
"""Optimize a multi-scan pose graph and export one merged point cloud.

Pairwise source-to-target rigid transforms must be supplied in a JSON manifest.
This stage optimizes their consistency globally; it does not invent missing
matches, estimate scale, or guarantee that a bad loop closure is correct.
"""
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


def _validate_manifest(data: Any) -> tuple[list[str], list[dict[str, Any]]]:
    if not isinstance(data, dict):
        raise ValueError("Pose-graph manifest must be a JSON object")
    clouds = data.get("clouds")
    edges = data.get("edges")
    if not isinstance(clouds, list) or len(clouds) < 2:
        raise ValueError("Manifest must list at least two point-cloud paths")
    if not all(isinstance(path, str) and path.strip() for path in clouds):
        raise ValueError("Every cloud path must be a non-empty string")
    if not isinstance(edges, list) or not edges:
        raise ValueError("Manifest must contain at least one pairwise edge")

    normalized = []
    seen = set()
    for index, edge in enumerate(edges):
        if not isinstance(edge, dict):
            raise ValueError(f"Edge {index} must be an object")
        source, target = edge.get("source"), edge.get("target")
        if (not isinstance(source, int) or isinstance(source, bool)
                or not isinstance(target, int) or isinstance(target, bool)):
            raise ValueError(f"Edge {index} source and target must be integer cloud indices")
        if source < 0 or target < 0 or source >= len(clouds) or target >= len(clouds):
            raise ValueError(f"Edge {index} references a cloud index outside the manifest")
        if source == target:
            raise ValueError(f"Edge {index} cannot connect a cloud to itself")
        pair = (source, target)
        if pair in seen or (target, source) in seen:
            raise ValueError(f"Duplicate or reversed edge for clouds {source} and {target}")
        seen.add(pair)
        transform = _validate_transform(edge.get("transformation"))
        uncertain = edge.get("uncertain", abs(source - target) != 1)
        if not isinstance(uncertain, bool):
            raise ValueError(f"Edge {index} uncertain must be boolean")
        normalized.append({
            "source": source,
            "target": target,
            "transformation": transform,
            "uncertain": uncertain,
        })
    return clouds, normalized


def _initial_node_poses(cloud_count: int, edges: list[dict[str, Any]]) -> list[np.ndarray]:
    """Propagate source-to-target constraints from fixed node zero."""
    adjacency: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(cloud_count)]
    for edge in edges:
        source, target, transform = edge["source"], edge["target"], edge["transformation"]
        adjacency[source].append((target, transform))
        adjacency[target].append((source, np.linalg.inv(transform)))

    poses: list[np.ndarray | None] = [None] * cloud_count
    poses[0] = np.eye(4)
    queue = [0]
    while queue:
        current = queue.pop(0)
        for neighbor, current_to_neighbor in adjacency[current]:
            if poses[neighbor] is None:
                poses[neighbor] = poses[current] @ np.linalg.inv(current_to_neighbor)
                queue.append(neighbor)
    missing = [index for index, pose in enumerate(poses) if pose is None]
    if missing:
        raise ValueError(f"Pose graph is disconnected; unreachable cloud indices: {missing}")
    return [pose for pose in poses if pose is not None]


def optimize_pose_graph(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    voxel_size: float = 0.005,
    max_correspondence_distance: float = 0.02,
    edge_prune_threshold: float = 0.25,
) -> dict[str, Any]:
    """Optimize supplied pairwise constraints, merge scans, and write an audit."""
    try:
        import open3d as o3d
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install the project Open3D dependency to optimize pose graphs") from exc

    manifest_file = Path(manifest_path).expanduser().resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(manifest_file)
    data = json.loads(manifest_file.read_text(encoding="utf-8"))
    cloud_names, edges = _validate_manifest(data)
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be positive and finite")
    if not math.isfinite(max_correspondence_distance) or max_correspondence_distance <= 0:
        raise ValueError("max_correspondence_distance must be positive and finite")
    if not math.isfinite(edge_prune_threshold) or not 0 <= edge_prune_threshold <= 1:
        raise ValueError("edge_prune_threshold must be between 0 and 1")

    base = manifest_file.parent
    cloud_paths = [
        (base / name).resolve() if not Path(name).expanduser().is_absolute()
        else Path(name).expanduser().resolve()
        for name in cloud_names
    ]
    if len(set(cloud_paths)) != len(cloud_paths):
        raise ValueError("Manifest must not list the same point-cloud file more than once")
    for path in cloud_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    output = Path(output_path).expanduser().resolve()
    report_path = output.with_suffix(output.suffix + ".posegraph.json")
    if output.suffix.lower() not in {".ply", ".pcd", ".xyz", ".xyzn", ".xyzrgb", ".pts"}:
        raise ValueError("Output must use a supported point-cloud extension: .ply, .pcd, .xyz, .xyzn, .xyzrgb, .pts")
    if output in cloud_paths or report_path in cloud_paths or output.exists() or report_path.exists():
        raise FileExistsError(f"Refusing to overwrite an input, output, or report: {output}")

    clouds = [o3d.io.read_point_cloud(str(path)) for path in cloud_paths]
    for index, cloud in enumerate(clouds):
        if cloud.is_empty():
            raise ValueError(f"Point cloud {index} is empty or unreadable")
        if not np.isfinite(np.asarray(cloud.points)).all():
            raise ValueError(f"Point cloud {index} contains non-finite coordinates")

    initial_poses = _initial_node_poses(len(clouds), edges)
    registration = o3d.pipelines.registration
    graph = registration.PoseGraph()
    for pose in initial_poses:
        graph.nodes.append(registration.PoseGraphNode(pose))

    edge_reports = []
    for edge in edges:
        source_id, target_id = edge["source"], edge["target"]
        transform = edge["transformation"]
        information = registration.get_information_matrix_from_point_clouds(
            clouds[source_id], clouds[target_id], max_correspondence_distance, transform
        )
        result = registration.evaluate_registration(
            clouds[source_id], clouds[target_id], max_correspondence_distance, transform
        )
        graph.edges.append(registration.PoseGraphEdge(
            source_id, target_id, transform, information, uncertain=edge["uncertain"]
        ))
        edge_reports.append({
            "source": source_id,
            "target": target_id,
            "uncertain_loop_closure": edge["uncertain"],
            "initial_fitness": float(result.fitness),
            "initial_inlier_rmse": float(result.inlier_rmse),
        })

    option = registration.GlobalOptimizationOption(
        max_correspondence_distance=max_correspondence_distance,
        edge_prune_threshold=edge_prune_threshold,
        reference_node=0,
    )
    registration.global_optimization(
        graph,
        registration.GlobalOptimizationLevenbergMarquardt(),
        registration.GlobalOptimizationConvergenceCriteria(),
        option,
    )

    merged = o3d.geometry.PointCloud()
    point_counts = []
    poses = []
    for index, cloud in enumerate(clouds):
        pose = np.asarray(graph.nodes[index].pose, dtype=float)
        cloud.transform(pose)
        merged += cloud
        point_counts.append(len(cloud.points))
        poses.append(pose.tolist())
    merged = merged.voxel_down_sample(voxel_size=voxel_size)

    output.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(output), merged):
        raise RuntimeError(f"Open3D failed to write merged point cloud: {output}")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Merged point-cloud output is missing or empty")

    warnings = []
    if any(edge["uncertain"] for edge in edges):
        warnings.append("Loop-closure edges are uncertain constraints; inspect their quality and the optimized result.")
    report = {
        "schema_version": 1,
        "manifest": str(manifest_file),
        "output": str(output),
        "method": "open3d_pose_graph_global_optimization",
        "optimizer": "Levenberg-Marquardt",
        "reference_cloud_index": 0,
        "clouds": [
            {"index": index, "path": str(path), "input_point_count": point_counts[index],
             "optimized_pose_to_global": poses[index]}
            for index, path in enumerate(cloud_paths)
        ],
        "edges": edge_reports,
        "input_point_count": sum(point_counts),
        "merged_point_count_after_voxel_downsample": len(merged.points),
        "voxel_size": voxel_size,
        "max_correspondence_distance": max_correspondence_distance,
        "edge_prune_threshold": edge_prune_threshold,
        "warnings": warnings,
        "status": "review_required" if warnings else "optimization_completed_review_required",
        "limitations": [
            "Pairwise transforms must be supplied; this tool does not discover correspondences.",
            "Global optimization can reduce loop-closure drift but cannot guarantee correct registration.",
            "ICP/global registration constraints are rigid; no scale estimation or correction is performed.",
            "All input point clouds must use compatible coordinate units and reconstruction scale.",
            "A visually coherent merged cloud is not proof of dimensional accuracy or complete surface coverage.",
        ],
    }
    report["report_file"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON cloud list and pairwise source-to-target transforms")
    parser.add_argument("--output", required=True, help="Merged point-cloud output path")
    parser.add_argument("--voxel-size", type=float, default=0.005)
    parser.add_argument("--max-distance", type=float, default=0.02)
    parser.add_argument("--edge-prune-threshold", type=float, default=0.25)
    args = parser.parse_args()
    result = optimize_pose_graph(
        args.manifest, args.output, voxel_size=args.voxel_size,
        max_correspondence_distance=args.max_distance,
        edge_prune_threshold=args.edge_prune_threshold,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
