#!/usr/bin/env python3
"""Direct multi-view MapAnything inference using the Apache-licensed checkpoint."""
from __future__ import annotations
import argparse
import json
import subprocess
import numpy as np
import trimesh
from datetime import datetime, timezone
from pathlib import Path


def inspect_glb(path: Path) -> dict:
    """Load the exported GLB and reject empty or non-finite geometry."""
    scene = trimesh.load(path, force="scene", process=False)
    geometries = list(scene.geometry.values())
    if not geometries:
        raise RuntimeError("MapAnything GLB contains no geometry.")
    vertex_count = 0
    face_count = 0
    for geometry in geometries:
        vertices = np.asarray(getattr(geometry, "vertices", []))
        if vertices.size == 0 or vertices.ndim != 2 or vertices.shape[1] != 3:
            raise RuntimeError("MapAnything GLB contains an empty or invalid geometry primitive.")
        if not np.isfinite(vertices).all():
            raise RuntimeError("MapAnything GLB contains non-finite vertex coordinates.")
        vertex_count += len(vertices)
        faces = np.asarray(getattr(geometry, "faces", []))
        if faces.size:
            if faces.ndim != 2 or faces.shape[1] != 3:
                raise RuntimeError("MapAnything GLB contains a non-triangular face array.")
            face_count += len(faces)
    if vertex_count == 0:
        raise RuntimeError("MapAnything GLB contains no vertices.")
    return {"geometry_count": len(geometries), "vertex_count": vertex_count, "triangle_count": face_count}

def run_mapanything_direct(images_dir, output_dir, repository, *, python_executable="python", timeout_seconds=21600):
    images = Path(images_dir).expanduser().resolve()
    repo = Path(repository).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    script = repo / "scripts" / "demo_colmap.py"
    if not images.is_dir():
        raise NotADirectoryError(images)
    files = sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(files) < 2:
        raise ValueError("MapAnything multi-view reconstruction requires at least two still images.")
    if not script.is_file():
        raise FileNotFoundError(f"MapAnything demo script not found: {script}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    timeout = max(60, min(int(timeout_seconds), 86400))
    command = [python_executable, str(script), "--images_dir", str(images),
               "--output_dir", str(output), "--apache", "--save_glb"]
    completed = subprocess.run(command, cwd=repo, check=False, timeout=timeout)
    if completed.returncode != 0:
        raise subprocess.CalledProcessError(completed.returncode, command)
    glb = output / "dense_mesh.glb"
    if not glb.is_file() or glb.stat().st_size == 0:
        raise RuntimeError("MapAnything exited without producing a non-empty dense_mesh.glb.")
    sparse = output / "sparse"
    if not sparse.is_dir():
        raise RuntimeError("MapAnything GLB exists but COLMAP-format sparse output is missing.")
    geometry_report = inspect_glb(glb)
    report = {
        "schema_version": 1, "backend": "MapAnything",
        "geometry_validation": geometry_report,
        "checkpoint": "facebook/map-anything-apache", "checkpoint_license": "Apache-2.0",
        "input_image_count": len(files), "output_glb": str(glb),
        "output_sparse_dir": str(sparse),
        "geometry": "feed_forward_metric_multi_view_reconstruction",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "Metric reconstruction is model-estimated; validate dimensions against a known measurement.",
            "Inspect occlusions, thin structures, reflective surfaces and background leakage.",
            "The GLB may need mesh cleanup before fabrication."
        ]
    }
    report_path = output / "mapanything-report.json"
    temp = report_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(report_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--python", default="python")
    parser.add_argument("--timeout-seconds", type=int, default=21600)
    args = parser.parse_args()
    print(json.dumps(run_mapanything_direct(args.images, args.output, args.repository,
        python_executable=args.python, timeout_seconds=args.timeout_seconds), indent=2))


if __name__ == "__main__":
    main()
