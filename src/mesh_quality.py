#!/usr/bin/env python
"""Non-destructive mesh integrity and dimensional sanity report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _mesh_report(name: str, mesh: Any) -> dict[str, Any]:
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Geometry {name} is not a triangular mesh")
    finite_vertices = bool(np.isfinite(vertices).all())
    valid_indices = bool(faces.size == 0 or (faces.min() >= 0 and faces.max() < len(vertices)))
    if not valid_indices:
        raise ValueError(f"Geometry {name} contains invalid vertex indices")

    triangles = vertices[faces] if len(faces) else np.empty((0, 3, 3))
    areas = (
        0.5 * np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
            axis=1,
        )
        if len(faces) else np.array([])
    )
    extent_scale = float(np.max(np.ptp(vertices, axis=0))) if len(vertices) and finite_vertices else 0.0
    area_epsilon = max(np.finfo(float).tiny, np.finfo(float).eps * extent_scale * extent_scale * 16)
    degenerate = int(np.count_nonzero(areas <= area_epsilon))
    canonical_faces = np.sort(faces, axis=1) if len(faces) else np.empty((0, 3), dtype=int)
    duplicate_count = int(len(faces) - len(np.unique(canonical_faces, axis=0)))
    watertight = bool(mesh.is_watertight)
    winding_consistent = bool(mesh.is_winding_consistent)
    bounds = np.asarray(mesh.bounds) if len(vertices) else None
    bounds_valid = bounds is not None and bounds.shape == (2, 3) and bool(np.isfinite(bounds).all())
    return {
        "name": name,
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "finite_vertices": finite_vertices,
        "bounds_valid": bounds_valid,
        "bounds": bounds.tolist() if bounds_valid else None,
        "extents": (bounds[1] - bounds[0]).tolist() if bounds_valid else None,
        "surface_area": float(mesh.area) if finite_vertices else None,
        "watertight": watertight,
        "winding_consistent": winding_consistent,
        "euler_number": int(mesh.euler_number) if len(faces) else None,
        "connected_component_count": int(mesh.body_count) if len(faces) else 0,
        "degenerate_face_count": degenerate,
        "duplicate_face_count": duplicate_count,
        "volume": float(mesh.volume) if watertight and winding_consistent else None,
    }


def analyze_mesh(path: str | Path, *, require_watertight: bool = False) -> dict[str, Any]:
    """Inspect a mesh or scene without modifying it."""
    try:
        import trimesh
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install project dependencies (trimesh) to inspect meshes") from exc

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    loaded = trimesh.load(source, force="scene", process=False)
    if not isinstance(loaded, trimesh.Scene):
        geometries = {"mesh": loaded}
    else:
        geometries = loaded.geometry
    if not geometries:
        raise ValueError("Asset contains no mesh geometry")

    reports = [_mesh_report(str(name), mesh) for name, mesh in geometries.items()]
    warnings = []
    for report in reports:
        if not report["finite_vertices"] or not report["bounds_valid"]:
            warnings.append(f"{report['name']}: non-finite or invalid vertex bounds.")
        if report["degenerate_face_count"]:
            warnings.append(f"{report['name']}: {report['degenerate_face_count']} degenerate face(s).")
        if report["duplicate_face_count"]:
            warnings.append(f"{report['name']}: {report['duplicate_face_count']} duplicate face(s).")
        if not report["winding_consistent"]:
            warnings.append(f"{report['name']}: face winding is inconsistent.")
        if require_watertight and not report["watertight"]:
            warnings.append(f"{report['name']}: mesh is not watertight (required by this check).")
    total_faces = sum(item["face_count"] for item in reports)
    total_degenerate = sum(item["degenerate_face_count"] for item in reports)
    return {
        "schema_version": 1,
        "asset": str(source),
        "geometry_count": len(reports),
        "total_vertex_count": sum(item["vertex_count"] for item in reports),
        "total_face_count": total_faces,
        "total_degenerate_face_count": total_degenerate,
        "degenerate_face_ratio": total_degenerate / total_faces if total_faces else None,
        "require_watertight": require_watertight,
        "geometries": reports,
        "warnings": warnings,
        "status": "review_required" if warnings else "passed_checks",
        "limitations": [
            "A watertight mesh can still have inaccurate dimensions or incorrect shape.",
            "Open surfaces are not automatically defects for environments or scan-derived assets.",
            "This report does not detect hidden-surface hallucinations or compare against ground truth.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", help="mesh or scene file to inspect")
    parser.add_argument("--require-watertight", action="store_true")
    parser.add_argument("--output", default=None, help="optional JSON report path")
    args = parser.parse_args()
    report = analyze_mesh(args.asset, require_watertight=args.require_watertight)
    rendered = json.dumps(report, indent=2)
    if args.output:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            parser.error(f"Refusing to overwrite report: {output}")
        output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
