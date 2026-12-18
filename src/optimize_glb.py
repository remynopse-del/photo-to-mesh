#!/usr/bin/env python3
"""Conservative GLB optimization using the forked glTF-Transform CLI.

Geometry simplification, quantization, flattening, joining, welding and mesh
compression are disabled by default to preserve measured geometry and scene
structure. The optional WebP mode is lossy texture compression.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence


def _run(command: Sequence[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Required executable not found: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f"Command failed ({command[0]}): {detail}") from exc


def optimize_glb(input_path: str | Path, output_path: str | Path, *,
                 cli: str = "gltf-transform", webp: bool = False) -> dict:
    source = Path(input_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() != ".glb" or output.suffix.lower() != ".glb":
        raise ValueError("Input and output must both be .glb files")
    if source == output:
        raise ValueError("Input and output paths must be different")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if not cli.strip():
        raise ValueError("CLI executable must be non-empty")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="glb-optimize-", dir=output.parent) as temp:
        candidate = Path(temp) / "candidate.glb"
        command = [
            cli, "optimize", str(source), str(candidate),
            "--instance", "false",
            "--palette", "false",
            "--simplify", "false",
            "--prune", "true",
            "--sparse", "true",
            "--compress", "false",
            "--texture-compress", "webp" if webp else "false",
            "--flatten", "false",
            "--join", "false",
            "--weld", "false",
            "--resample", "true",
        ]
        _run(command)
        if not candidate.is_file() or candidate.stat().st_size < 20:
            raise RuntimeError("glTF Transform did not produce a non-empty GLB")
        with candidate.open("rb") as stream:
            header = stream.read(12)
        declared_length = int.from_bytes(header[8:12], "little") if len(header) == 12 else -1
        if (len(header) != 12 or header[:4] != b"glTF"
                or int.from_bytes(header[4:8], "little") != 2
                or declared_length != candidate.stat().st_size):
            raise RuntimeError("Optimized output is not a valid GLB 2.0 container")
        _run([cli, "validate", str(candidate)])
        size_before = source.stat().st_size
        size_after = candidate.stat().st_size
        # Atomic rename ensures an interrupted optimization never leaves a partial target.
        candidate.replace(output)

    return {
        "schema_version": 1,
        "input": str(source),
        "output": str(output),
        "input_bytes": size_before,
        "output_bytes": size_after,
        "size_delta_bytes": size_after - size_before,
        "size_reduction_fraction": (size_before - size_after) / size_before if size_before else 0.0,
        "texture_mode": "webp_lossy" if webp else "preserve_original",
        "geometry_policy": "no_simplification_no_quantization_no_mesh_compression",
        "scene_policy": "preserve_hierarchy_no_flatten_no_join",
        "validation": "gltf-transform validate completed successfully",
        "limitations": [
            "GLB container validation does not prove geometric accuracy or visual equivalence.",
            "Deduplication, pruning, sparse storage and animation resampling may change file representation while intending to preserve scene meaning.",
            "WebP mode is lossy and can alter texture appearance; it is opt-in.",
            "No geometry simplification, quantization, welding, mesh compression, flattening or joining is requested.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cli", default="gltf-transform")
    parser.add_argument("--webp", action="store_true",
                        help="opt into lossy WebP texture compression")
    args = parser.parse_args()
    print(json.dumps(optimize_glb(args.input, args.output, cli=args.cli, webp=args.webp), indent=2))


if __name__ == "__main__":
    main()
