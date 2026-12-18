#!/usr/bin/env python
"""Run one explicit geometry backend against a reviewed reconstruction image set.

This orchestrator keeps heavy engines in separate processes, so a failed GPU
worker does not corrupt the mobile ingestion job or the original reference set.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

try:\n    from .common import list_images\nexcept ImportError:  # direct script execution\n    from common import list_images


def build_backend_command(
    backend: str,
    images_dir: str | Path,
    scene_dir: str | Path,
    *,
    masks_dir: str | Path | None = None,
    quality: str = "MEDIUM",
    colmap_executable: str = "colmap",
) -> list[str]:
    """Build a deterministic command for a supported geometry backend."""
    images = Path(images_dir).expanduser().resolve()
    scene = Path(scene_dir).expanduser().resolve()
    if backend == "vggt":
        command = [
            sys.executable, str(Path(__file__).resolve().with_name("pose_vggt.py")),
            "--images", str(images), "--scene", str(scene),
        ]
        if masks_dir is not None:
            command.extend(["--masks", str(Path(masks_dir).expanduser().resolve())])
        return command
    if backend == "colmap":
        return [
            sys.executable, str(Path(__file__).resolve().with_name("run_colmap.py")),
            "--images", str(images), "--workspace", str(scene),
            "--quality", quality, "--executable", colmap_executable,
        ]
    raise ValueError("backend must be 'vggt' or 'colmap'")


def run_reconstruction(
    backend: str,
    images_dir: str | Path,
    scene_dir: str | Path,
    *,
    masks_dir: str | Path | None = None,
    quality: str = "MEDIUM",
    colmap_executable: str = "colmap",
) -> dict:
    images = Path(images_dir).expanduser().resolve()
    scene = Path(scene_dir).expanduser().resolve()
    image_paths = list_images(images)
    if masks_dir is not None and not Path(masks_dir).expanduser().is_dir():
        raise NotADirectoryError(Path(masks_dir).expanduser())
    if scene.exists() and any(scene.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty scene folder: {scene}")

    command = build_backend_command(
        backend, images, scene, masks_dir=masks_dir,
        quality=quality, colmap_executable=colmap_executable,
    )
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise subprocess.CalledProcessError(completed.returncode, command)

    sparse_candidates = [scene / "sparse" / "0", scene / "sparse"]
    sparse_dir = next((candidate for candidate in sparse_candidates if candidate.is_dir()), None)
    if sparse_dir is None:
        raise RuntimeError(
            f"{backend} exited successfully but no sparse reconstruction directory was found in {scene}"
        )
    return {
        "schema_version": 1,
        "backend": backend,
        "images_dir": str(images),
        "image_count": len(image_paths),
        "scene_dir": str(scene),
        "sparse_dir": str(sparse_dir),
        "command": command,
        "status": "completed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=["vggt", "colmap"])
    parser.add_argument("--images", required=True, help="reviewed reconstruction_input/images directory")
    parser.add_argument("--scene", required=True, help="new, empty scene/workspace directory")
    parser.add_argument("--masks", default=None, help="optional complete SAM mask folder (VGGT only)")
    parser.add_argument("--quality", choices=["LOW", "MEDIUM", "HIGH", "EXTREME"], default="MEDIUM")
    parser.add_argument("--colmap-executable", default="colmap")
    parser.add_argument("--report", default=None, help="optional JSON result report path")
    args = parser.parse_args()
    if args.backend == "colmap" and args.masks:
        parser.error("--masks is currently supported only by the VGGT backend")
    result = run_reconstruction(
        args.backend, args.images, args.scene, masks_dir=args.masks,
        quality=args.quality, colmap_executable=args.colmap_executable,
    )
    rendered = json.dumps(result, indent=2)
    if args.report:
        Path(args.report).expanduser().write_text(rendered + "\\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
