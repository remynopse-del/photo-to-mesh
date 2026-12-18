#!/usr/bin/env python
"""Run MapAnything's COLMAP-conditioned dense reconstruction and GLB export.

MapAnything is a separate GPU post-processing stage. The Apache checkpoint is
selected by default so the workflow does not silently use the non-commercial
research checkpoint.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MODEL_FILE_SETS = (
    {"cameras.bin", "images.bin", "points3D.bin"},
    {"cameras.txt", "images.txt", "points3D.txt"},
)


def find_sparse_model(scene_dir: str | Path) -> Path:
    scene = Path(scene_dir).expanduser().resolve()
    for candidate in (scene / "sparse" / "0", scene / "sparse"):
        if candidate.is_dir():
            names = {item.name for item in candidate.iterdir() if item.is_file()}
            if any(required.issubset(names) for required in MODEL_FILE_SETS):
                return candidate
    raise FileNotFoundError(
        f"No valid COLMAP sparse model found under {scene} "
        "(expected cameras, images, and points3D files)"
    )


def prepare_mapanything_input(
    images_dir: str | Path,
    scene_dir: str | Path,
    staging_dir: str | Path,
) -> Path:
    """Build MapAnything's expected images/ + sparse/ directory layout."""
    images = Path(images_dir).expanduser().resolve()
    if not images.is_dir():
        raise NotADirectoryError(images)
    image_files = sorted(
        item for item in images.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        raise ValueError(f"No supported images found in {images}")

    sparse_source = find_sparse_model(scene_dir)
    staging = Path(staging_dir).expanduser().resolve()
    if staging.exists() and any(staging.iterdir()):
        raise FileExistsError(f"Staging directory is not empty: {staging}")
    staged_images = staging / "images"
    staged_sparse = staging / "sparse"
    staged_images.mkdir(parents=True, exist_ok=True)
    staged_sparse.mkdir(parents=True, exist_ok=True)

    for image in image_files:
        shutil.copy2(image, staged_images / image.name)
    for model_file in sparse_source.iterdir():
        if model_file.is_file():
            shutil.copy2(model_file, staged_sparse / model_file.name)
    return staging


def run_mapanything(
    images_dir: str | Path,
    scene_dir: str | Path,
    mapanything_repo: str | Path,
    output_dir: str | Path,
    *,
    python_executable: str = "python",
    stride: int = 1,
) -> Path:
    if stride < 1:
        raise ValueError("stride must be at least 1")
    repo = Path(mapanything_repo).expanduser().resolve()
    script = repo / "scripts" / "demo_inference_on_colmap_outputs.py"
    if not script.is_file():
        raise FileNotFoundError(
            f"MapAnything COLMAP demo not found: {script}. "
            "Use the path to your MapAnything checkout."
        )
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="mapanything-colmap-") as temp:
        staged = prepare_mapanything_input(images_dir, scene_dir, Path(temp) / "input")
        command = [
            python_executable, str(script),
            "--colmap_path", str(staged),
            "--stride", str(stride),
            "--apache",
            "--save_glb",
            "--output_directory", str(output),
        ]
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            raise subprocess.CalledProcessError(completed.returncode, command)

    glb = output / f"{output.name}_mapanything_colmap_output.glb"
    if not glb.is_file() or glb.stat().st_size == 0:
        raise RuntimeError(f"MapAnything finished without producing a non-empty GLB: {glb}")
    return glb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="reviewed reconstruction_input/images directory")
    parser.add_argument("--scene", required=True, help="COLMAP or VGGT scene containing sparse model files")
    parser.add_argument("--mapanything-repo", required=True, help="path to a MapAnything checkout")
    parser.add_argument("--output", required=True, help="new output directory for the GLB")
    parser.add_argument("--python", default="python", help="Python executable in the MapAnything environment")
    parser.add_argument("--stride", type=int, default=1, help="process every nth registered image")
    args = parser.parse_args()
    result = run_mapanything(
        args.images, args.scene, args.mapanything_repo, args.output,
        python_executable=args.python, stride=args.stride,
    )
    print(f"MapAnything GLB: {result}")


if __name__ == "__main__":
    main()
