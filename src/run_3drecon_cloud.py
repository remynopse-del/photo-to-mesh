#!/usr/bin/env python
"""Run the forked 3d-recon DA3 cloud worker and convert its packed cloud to PLY.

This is an orchestration adapter: it executes the user's separate AGPL-3.0
3d-recon checkout rather than copying that project's reconstruction code here.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _write_ply(path: Path, packed_path: Path, count: int) -> None:
    expected = count * 15
    if packed_path.stat().st_size != expected:
        raise ValueError(
            f"3d-recon cloud size mismatch: expected {expected} bytes for {count} points, "
            f"got {packed_path.stat().st_size}"
        )
    xyz = np.fromfile(packed_path, dtype="<f4", count=count * 3, offset=0).reshape(-1, 3)
    rgb = np.fromfile(packed_path, dtype="u1", count=count * 3, offset=count * 12).reshape(-1, 3)
    if not np.isfinite(xyz).all():
        raise ValueError("3d-recon cloud contains non-finite coordinates")
    vertex_type = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    vertices = np.empty(count, dtype=vertex_type)
    vertices["x"], vertices["y"], vertices["z"] = xyz.T
    vertices["red"], vertices["green"], vertices["blue"] = rgb.T
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)


def run_3drecon_cloud(
    bundle_dir: str | Path,
    recon_repo: str | Path,
    output_path: str | Path,
    *,
    python_executable: str = sys.executable,
    variant: str = "small",
    max_points: int = 900_000,
    segments_path: str | Path | None = None,
    depth_cache: str | Path | None = None,
) -> dict[str, Any]:
    bundle = Path(bundle_dir).expanduser().resolve()
    repo = Path(recon_repo).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    script = repo / "scripts" / "capture" / "da3_cloud.py"
    if not (bundle / "bundle.json").is_file():
        raise FileNotFoundError(bundle / "bundle.json")
    if not script.is_file() or not (repo / "harness" / "recon").is_dir():
        raise FileNotFoundError(f"{repo} is not a usable 3d-recon checkout")
    if output.suffix.lower() != ".ply":
        raise ValueError("Output must use .ply")
    if output == bundle or bundle in output.parents:
        raise ValueError("Output must be outside the source capture bundle")
    report_path = output.with_suffix(output.suffix + ".recon.json")
    if output.exists() or report_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output} or {report_path}")
    if not isinstance(max_points, int) or isinstance(max_points, bool) or max_points < 1:
        raise ValueError("max_points must be a positive integer")
    if variant not in {"small", "large"}:
        raise ValueError("variant must be small or large")
    if not isinstance(python_executable, str) or not python_executable.strip():
        raise ValueError("python_executable must be a non-empty executable path")
    segments = Path(segments_path).expanduser().resolve() if segments_path else None
    if segments is not None and not segments.is_file():
        raise FileNotFoundError(segments)
    depth = Path(depth_cache).expanduser().resolve() if depth_cache else None
    if depth is not None and not depth.is_file():
        raise FileNotFoundError(depth)

    bundle_data = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    keyframes = bundle_data.get("keyframes") if isinstance(bundle_data, dict) else None
    if not isinstance(keyframes, list) or not keyframes:
        raise ValueError("3d-recon bundle.json must contain non-empty keyframes")
    frame_ids = {frame.get("id") for frame in keyframes if isinstance(frame, dict)}
    if len(frame_ids) != len(keyframes) or None in frame_ids:
        raise ValueError("3d-recon bundle has missing or duplicate keyframe IDs")

    def validate_cache(cache_path: Path, *, exact: bool, label: str) -> None:
        try:
            with np.load(cache_path, allow_pickle=False) as cache:
                cache_ids = set(cache.files) - {"model", "meta"}
        except Exception as exc:
            raise ValueError(f"Cannot read {label} NPZ cache: {exc}") from exc
        unknown = cache_ids - frame_ids
        missing = frame_ids - cache_ids
        if unknown or (exact and missing):
            raise ValueError(
                f"{label} cache does not match this capture "
                f"(unknown IDs: {sorted(unknown)}, missing IDs: {sorted(missing) if exact else []})"
            )

    if segments is not None:
        validate_cache(segments, exact=True, label="SAM segment")
    if depth is not None:
        validate_cache(depth, exact=False, label="DA3 depth")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="photo-to-mesh-3drecon-", dir=output.parent) as tmp:
        work = Path(tmp)
        packed = work / "cloud.bin"
        command = [
            python_executable, str(script), str(bundle), str(packed),
            variant, str(max_points),
        ]
        if depth is not None:
            command.extend(["--depth-cache", str(depth)])
        # Always override the worker's implicit out/segments.npz discovery:
        # stale masks from a previous capture must never be applied silently.
        command.extend(["--segments", str(segments) if segments else "none"])
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo / "harness") + os.pathsep + env.get("PYTHONPATH", "")
        completed = subprocess.run(
            command, cwd=repo, env=env, check=True, capture_output=True, text=True
        )
        metadata_path = packed.with_suffix(".json")
        if not packed.is_file() or not metadata_path.is_file():
            raise RuntimeError("3d-recon worker did not produce cloud.bin and cloud.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        count = metadata.get("count")
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("3d-recon cloud metadata has an invalid point count")
        temporary_ply = work / "converted.ply"
        _write_ply(temporary_ply, packed, count)
        temporary_ply.replace(output)
        report = {
            "schema_version": 1,
            "backend": "3d-recon-da3-cloud",
            "source_bundle": str(bundle),
            "recon_repository": str(repo),
            "worker_script": "scripts/capture/da3_cloud.py",
            "output": str(output),
            "point_count": count,
            "variant": variant,
            "max_points": max_points,
            "segments": str(segments) if segments else None,
            "depth_cache": str(depth) if depth else None,
            "worker_metadata": metadata,
            "worker_stdout": completed.stdout[-12000:],
            "worker_stderr": completed.stderr[-12000:],
            "limitations": [
                "Geometry and poses inherit the selected 3d-recon worker's model and capture assumptions.",
                "SAM segment alignment is used only when an explicit matching segment cache is supplied.",
                "The adapter does not establish absolute metric accuracy; validate against measured dimensions.",
                "The separate 3d-recon checkout is AGPL-3.0; review obligations before redistributing a combined service.",
            ],
        }
        try:
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        except OSError:
            output.unlink(missing_ok=True)
            raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--recon-repo", required=True, help="path to the separate 3d-recon checkout")
    parser.add_argument("--output", required=True, help="new output PLY path")
    parser.add_argument("--python", default=sys.executable, help="Python executable in the 3d-recon worker environment")
    parser.add_argument("--variant", choices=("small", "large"), default="small")
    parser.add_argument("--max-points", type=int, default=900_000)
    parser.add_argument("--segments", default=None, help="explicit SAM label-cache NPZ; omitted disables segments")
    parser.add_argument("--depth-cache", default=None, help="optional precomputed DA3 depth cache NPZ")
    args = parser.parse_args()
    report = run_3drecon_cloud(
        args.bundle, args.recon_repo, args.output,
        python_executable=args.python, variant=args.variant,
        max_points=args.max_points, segments_path=args.segments,
        depth_cache=args.depth_cache,
    )
    print(json.dumps({"point_count": report["point_count"], "output": report["output"]}, indent=2))


if __name__ == "__main__":
    main()
