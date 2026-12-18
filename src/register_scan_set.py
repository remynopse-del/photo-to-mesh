#!/usr/bin/env python
"""Register a set of scans pairwise, then reconcile them in one pose graph.

Adjacent scans are registered automatically. Optional loop-closure pairs can
connect non-adjacent scans when there is likely geometric overlap.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

try:
    from .global_pointcloud_registration import register_globally
    from .multiway_registration import optimize_pose_graph
except ImportError:  # direct script execution
    from global_pointcloud_registration import register_globally
    from multiway_registration import optimize_pose_graph


def _load_scan_manifest(path: str | Path) -> tuple[Path, list[str], list[tuple[int, int]]]:
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Scan-set manifest must be a JSON object")
    clouds = data.get("clouds")
    if not isinstance(clouds, list) or len(clouds) < 2:
        raise ValueError("Manifest must list at least two point-cloud paths")
    if not all(isinstance(item, str) and item.strip() for item in clouds):
        raise ValueError("Every cloud path must be a non-empty string")

    pairs = [(index, index + 1) for index in range(len(clouds) - 1)]
    loops = data.get("loop_closures", [])
    if not isinstance(loops, list):
        raise ValueError("loop_closures must be an array of [source, target] pairs")
    for index, pair in enumerate(loops):
        if (not isinstance(pair, list) or len(pair) != 2
                or any(not isinstance(value, int) or isinstance(value, bool) for value in pair)):
            raise ValueError(f"Loop closure {index} must be a two-integer array")
        source, target = pair
        if source < 0 or target < 0 or source >= len(clouds) or target >= len(clouds):
            raise ValueError(f"Loop closure {index} references an unknown cloud")
        if source == target:
            raise ValueError(f"Loop closure {index} cannot connect a cloud to itself")
        if any((source, target) == old or (target, source) == old for old in pairs):
            raise ValueError(f"Loop closure {index} duplicates an adjacent or existing pair")
        pairs.append((source, target))

    resolved = []
    for name in clouds:
        candidate = Path(name).expanduser()
        candidate = (manifest_path.parent / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        resolved.append(str(candidate))
    if len(set(resolved)) != len(resolved):
        raise ValueError("Manifest must not list the same point-cloud file more than once")
    return manifest_path, resolved, pairs


def register_scan_set(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    voxel_size: float = 0.02,
    ransac_iterations: int = 100000,
    min_fitness: float = 0.15,
    merge_voxel_size: float = 0.005,
    max_correspondence_distance: float = 0.02,
) -> dict[str, Any]:
    """Register adjacent scans and selected loop closures, then optimize globally."""
    if not math.isfinite(min_fitness) or not 0 <= min_fitness <= 1:
        raise ValueError("min_fitness must be between 0 and 1")
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be positive and finite")
    if not isinstance(ransac_iterations, int) or not 1 <= ransac_iterations <= 2_000_000:
        raise ValueError("ransac_iterations must be an integer between 1 and 2000000")
    if not math.isfinite(merge_voxel_size) or merge_voxel_size <= 0:
        raise ValueError("merge_voxel_size must be positive and finite")
    if not math.isfinite(max_correspondence_distance) or max_correspondence_distance <= 0:
        raise ValueError("max_correspondence_distance must be positive and finite")

    manifest_file, clouds, pairs = _load_scan_manifest(manifest_path)
    output = Path(output_path).expanduser().resolve()
    audit_path = output.with_suffix(output.suffix + ".scan-set.json")
    pairwise_dir = output.with_suffix(output.suffix + ".pairwise")
    if output.suffix.lower() not in {".ply", ".pcd", ".xyz", ".xyzn", ".xyzrgb", ".pts"}:
        raise ValueError("Output must use a supported point-cloud extension")
    if output in [Path(item) for item in clouds] or audit_path.exists() or output.exists() or pairwise_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an input, output, audit, or pairwise folder: {output}")

    pairwise_dir.mkdir(parents=True, exist_ok=False)
    edges = []
    pair_reports = []
    for source, target in pairs:
        aligned_path = pairwise_dir / f"aligned_{source:03d}_to_{target:03d}.ply"
        report = register_globally(
            clouds[source], clouds[target], aligned_path,
            voxel_size=voxel_size, ransac_iterations=ransac_iterations,
            min_fitness=min_fitness,
        )
        fitness = float(report.get("final_fitness", 0.0))
        if not math.isfinite(fitness) or fitness < min_fitness:
            raise RuntimeError(
                f"Pair {source}->{target} failed overlap threshold: "
                f"{fitness:.4f} < {min_fitness:.4f}. Pairwise artifacts were retained for review."
            )
        edges.append({
            "source": source,
            "target": target,
            "transformation": report["source_to_target_transform"],
            "uncertain": abs(source - target) != 1,
        })
        pair_reports.append({
            "source": source,
            "target": target,
            "aligned_cloud": str(aligned_path),
            "final_fitness": fitness,
            "final_inlier_rmse": report.get("final_inlier_rmse"),
            "status": report.get("status"),
            "report_file": report.get("report_file"),
        })

    graph_manifest = pairwise_dir / "posegraph.json"
    graph_manifest.write_text(
        json.dumps({"clouds": clouds, "edges": edges}, indent=2) + "\n",
        encoding="utf-8",
    )
    optimization = optimize_pose_graph(
        graph_manifest, output,
        voxel_size=merge_voxel_size,
        max_correspondence_distance=max_correspondence_distance,
    )
    result = {
        "schema_version": 1,
        "manifest": str(manifest_file),
        "output": str(output),
        "pairwise_directory": str(pairwise_dir),
        "pairwise_registrations": pair_reports,
        "pose_graph_report": optimization.get("report_file"),
        "merged_point_count": optimization.get("merged_point_count_after_voxel_downsample"),
        "status": "review_required",
        "limitations": [
            "Only adjacent pairs and explicitly listed loop closures are attempted; visual overlap is not inferred.",
            "A low overlap score can indicate missing overlap or failed registration; it is not safe to force the edge.",
            "Pairwise feature matching and pose-graph optimization are rigid and do not estimate scale.",
            "Review pairwise alignments and the merged cloud, then verify dimensions with independent measurements.",
        ],
    }
    audit_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON manifest containing cloud paths and optional loop_closures")
    parser.add_argument("--output", required=True, help="new merged point-cloud output path")
    parser.add_argument("--voxel-size", type=float, default=0.02)
    parser.add_argument("--ransac-iterations", type=int, default=100000)
    parser.add_argument("--min-fitness", type=float, default=0.15)
    parser.add_argument("--merge-voxel-size", type=float, default=0.005)
    parser.add_argument("--max-distance", type=float, default=0.02)
    args = parser.parse_args()
    result = register_scan_set(
        args.manifest, args.output, voxel_size=args.voxel_size,
        ransac_iterations=args.ransac_iterations, min_fitness=args.min_fitness,
        merge_voxel_size=args.merge_voxel_size,
        max_correspondence_distance=args.max_distance,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
