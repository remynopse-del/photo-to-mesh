#!/usr/bin/env python
"""Run SAM 3D Objects on a GPU worker and preserve its Gaussian-splat output type.

Requires a separately installed upstream checkout, gated checkpoint access,
and the upstream SAM License. The exported PLY is a Gaussian-splat asset, not
a conventional mesh or generic point cloud.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def run_sam3d_objects(
    repository: str | Path,
    config_path: str | Path,
    image_path: str | Path,
    mask_path: str | Path,
    output_path: str | Path,
    *,
    seed: int = 42,
    acknowledge_license: bool = False,
) -> dict:
    repo = Path(repository).expanduser().resolve()
    config = Path(config_path).expanduser().resolve()
    image_file = Path(image_path).expanduser().resolve()
    mask_file = Path(mask_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    report_path = output.with_suffix(output.suffix + ".sam3d.json")
    if not acknowledge_license:
        raise ValueError("Pass --acknowledge-license only after reviewing the upstream SAM License.")
    if not repo.is_dir() or not (repo / "notebook" / "inference.py").is_file():
        raise NotADirectoryError(f"SAM 3D Objects repository not found: {repo}")
    for path in (config, image_file, mask_file):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output.suffix.lower() != ".ply":
        raise ValueError("SAM 3D Objects Gaussian-splat output must use .ply")
    if output in {image_file, mask_file, config} or output.exists() or report_path.exists():
        raise FileExistsError(f"Refusing to overwrite input, output, or report: {output}")
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "notebook"))
    if "CONDA_PREFIX" not in __import__("os").environ:
        raise RuntimeError("Activate the upstream SAM 3D Objects conda/mamba environment first.")
    try:
        import numpy as np
        from PIL import Image
        from inference import Inference
    except ImportError as exc:  # pragma: no cover - worker environment dependent
        raise RuntimeError(
            "Install the SAM 3D Objects environment from its upstream setup guide "
            "before running this GPU-worker adapter."
        ) from exc

    image = np.asarray(Image.open(image_file).convert("RGB"))
    mask = np.asarray(Image.open(mask_file).convert("L")) > 0
    if mask.shape != image.shape[:2]:
        raise ValueError("Mask dimensions must exactly match the input image.")
    inference = Inference(str(config), compile=False)
    result = inference(image, mask, seed=seed)
    gaussian = result.get("gs")
    if gaussian is None or not hasattr(gaussian, "save_ply"):
        raise RuntimeError("SAM 3D Objects returned no save_ply Gaussian-splat output.")
    output.parent.mkdir(parents=True, exist_ok=True)
    gaussian.save_ply(str(output))
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("SAM 3D Objects did not produce a non-empty PLY file.")
    report = {
        "schema_version": 1,
        "backend": "SAM 3D Objects",
        "input_image": str(image_file),
        "input_mask": str(mask_file),
        "output": str(output),
        "output_kind": "gaussian_splat_ply",
        "seed": seed,
        "license_note": "Code and checkpoints are under Meta's SAM License; review the exact terms before use or redistribution.",
        "limitations": [
            "This output is a Gaussian-splat representation, not an editable watertight mesh.",
            "Single-image reconstruction can infer occluded geometry and is not dimensional metrology.",
            "Upstream setup requires Linux and an NVIDIA GPU with at least 32 GB VRAM.",
            "Checkpoint access is gated and requires separate Hugging Face authentication.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--config", required=True, help="upstream pipeline.yaml")
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True, help="single-object binary mask image")
    parser.add_argument("--output", required=True, help="new Gaussian-splat .ply output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--acknowledge-license", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_sam3d_objects(
        args.repository, args.config, args.image, args.mask, args.output,
        seed=args.seed, acknowledge_license=args.acknowledge_license,
    ), indent=2))


if __name__ == "__main__":
    main()
