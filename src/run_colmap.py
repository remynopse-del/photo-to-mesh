#!/usr/bin/env python
"""Optional classical COLMAP SfM/MVS backend for a reviewed image folder.

Requires a separately installed COLMAP executable. This script never installs
COLMAP and never modifies the source image folder.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def run_colmap(
    images_dir: str | Path,
    workspace_dir: str | Path,
    *,
    quality: str = "MEDIUM",
    data_type: str = "VIDEO",
    executable: str = "colmap",
) -> Path:
    images = Path(images_dir).expanduser().resolve()
    workspace = Path(workspace_dir).expanduser().resolve()
    if not images.is_dir():
        raise NotADirectoryError(images)
    if not any(p.is_file() for p in images.iterdir()):
        raise ValueError(f"No image files found in {images}")
    quality = quality.upper()
    data_type = data_type.upper()
    if quality not in {"LOW", "MEDIUM", "HIGH", "EXTREME"}:
        raise ValueError("quality must be LOW, MEDIUM, HIGH, or EXTREME")
    if data_type not in {"INDIVIDUAL", "VIDEO", "INTERNET"}:
        raise ValueError("data_type must be INDIVIDUAL, VIDEO, or INTERNET")
    binary = shutil.which(executable)
    if binary is None:
        raise RuntimeError(
            "COLMAP executable not found. Install COLMAP on the GPU worker; "
            "COLMAP is optional and is not an Android dependency."
        )
    if workspace.exists() and any(workspace.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty COLMAP workspace: {workspace}")
    workspace.mkdir(parents=True, exist_ok=True)
    command = [
        binary, "automatic_reconstructor",
        "--workspace_path", str(workspace),
        "--image_path", str(images),
        "--quality", quality,
        "--data_type", data_type,
    ]
    subprocess.run(command, check=True)
    return workspace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="reviewed image folder")
    parser.add_argument("--workspace", required=True, help="new, empty COLMAP workspace")
    parser.add_argument("--quality", choices=["LOW", "MEDIUM", "HIGH", "EXTREME"], default="MEDIUM")
    parser.add_argument("--data-type", choices=["INDIVIDUAL", "VIDEO", "INTERNET"], default="VIDEO")
    parser.add_argument("--executable", default="colmap")
    args = parser.parse_args()
    output = run_colmap(
        args.images, args.workspace, quality=args.quality,
        data_type=args.data_type, executable=args.executable,
    )
    print(f"COLMAP reconstruction workspace: {output}")


if __name__ == "__main__":
    main()
