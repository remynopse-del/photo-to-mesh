#!/usr/bin/env python
"""Run the upstream TRELLIS.2 image-to-3D pipeline on a GPU worker.

Requires the TRELLIS.2 checkout and its CUDA dependencies to be installed
separately. This is a cloud-worker adapter, not an Android runtime.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def run_trellis2(
    repository: str | Path,
    image_path: str | Path,
    output_path: str | Path,
    *,
    model_id: str = "microsoft/TRELLIS.2-4B",
    decimation_target: int = 1_000_000,
    texture_size: int = 4096,
) -> dict:
    repo = Path(repository).expanduser().resolve()
    image_file = Path(image_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    report_path = output.with_suffix(output.suffix + ".trellis2.json")
    if not repo.is_dir() or not (repo / "trellis2").is_dir():
        raise NotADirectoryError(f"TRELLIS.2 repository not found: {repo}")
    if not image_file.is_file():
        raise FileNotFoundError(image_file)
    if output.suffix.lower() != ".glb":
        raise ValueError("TRELLIS.2 output must use .glb")
    if output == image_file or output.exists() or report_path.exists():
        raise FileExistsError(f"Refusing to overwrite input, output, or report: {output}")
    if not isinstance(decimation_target, int) or decimation_target < 1000:
        raise ValueError("decimation_target must be an integer of at least 1000")
    if not isinstance(texture_size, int) or texture_size < 256:
        raise ValueError("texture_size must be an integer of at least 256")

    try:
        import torch
        from PIL import Image
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        import o_voxel
    except ImportError as exc:  # pragma: no cover - worker environment dependent
        raise RuntimeError(
            "Install TRELLIS.2 in this GPU worker before running the adapter; "
            "the project does not install its CUDA extensions on Android."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("TRELLIS.2 requires a CUDA-capable GPU worker.")

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, str(repo))
    image = Image.open(image_file).convert("RGB")
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(model_id)
    pipeline.cuda()
    mesh = pipeline.run(image)[0]
    mesh.simplify(16_777_216)
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=mesh.layout,
        voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=decimation_target,
        texture_size=texture_size,
        remesh=True,
        remesh_band=1,
        remesh_project=0,
        verbose=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    glb.export(str(output), extension_webp=True)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("TRELLIS.2 did not produce a non-empty GLB file.")
    report = {
        "schema_version": 1,
        "backend": "TRELLIS.2",
        "model_id": model_id,
        "input_image": str(image_file),
        "output": str(output),
        "output_kind": "generative_textured_mesh",
        "coordinate_scale": "normalized_model_space_not_metric",
        "decimation_target": decimation_target,
        "texture_size": texture_size,
        "license_note": "Repository code is MIT; verify the selected model checkpoint and assets' terms separately.",
        "limitations": [
            "Single-image generation may infer unseen or occluded geometry.",
            "The exported model is not guaranteed to have real-world scale.",
            "The reference example requires a Linux NVIDIA GPU with at least 24 GB VRAM.",
            "Generated topology and materials require mesh QA before production or 3D printing.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, help="path to the TRELLIS.2 checkout")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True, help="new .glb output path")
    parser.add_argument("--model-id", default="microsoft/TRELLIS.2-4B")
    parser.add_argument("--decimation-target", type=int, default=1_000_000)
    parser.add_argument("--texture-size", type=int, default=4096)
    args = parser.parse_args()
    print(json.dumps(run_trellis2(
        args.repository, args.image, args.output, model_id=args.model_id,
        decimation_target=args.decimation_target, texture_size=args.texture_size,
    ), indent=2))


if __name__ == "__main__":
    main()
