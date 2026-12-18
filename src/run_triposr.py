#!/usr/bin/env python
"""Run the upstream TripoSR single-image reconstruction on a GPU worker."""
from __future__ import annotations
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

def run_triposr(repository: str | Path, image_path: str | Path, output_path: str | Path, *,
                model_id: str = "stabilityai/TripoSR", device: str = "cuda:0",
                chunk_size: int = 8192, mc_resolution: int = 256) -> dict:
    repo = Path(repository).expanduser().resolve()
    image = Path(image_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    report_path = output.with_suffix(output.suffix + ".triposr.json")
    if not (repo / "run.py").is_file() or not (repo / "tsr").is_dir():
        raise NotADirectoryError(f"TripoSR checkout not found or incomplete: {repo}")
    if not image.is_file():
        raise FileNotFoundError(image)
    if output.suffix.lower() not in {".glb", ".obj"}:
        raise ValueError("TripoSR output must use .glb or .obj")
    if output == image or output.exists() or report_path.exists():
        raise FileExistsError(f"Refusing to overwrite input, output, or report: {output}")
    if not model_id.strip() or not device.strip():
        raise ValueError("model_id and device must be non-empty")
    if not isinstance(chunk_size, int) or chunk_size < 0:
        raise ValueError("chunk_size must be a non-negative integer")
    if not isinstance(mc_resolution, int) or not 64 <= mc_resolution <= 1024:
        raise ValueError("mc_resolution must be between 64 and 1024")
    with tempfile.TemporaryDirectory(prefix="triposr-") as temp_dir:
        command = [sys.executable, str(repo / "run.py"), str(image),
                   "--output-dir", temp_dir, "--model-save-format", output.suffix[1:],
                   "--pretrained-model-name-or-path", model_id, "--device", device,
                   "--chunk-size", str(chunk_size), "--mc-resolution", str(mc_resolution)]
        subprocess.run(command, cwd=repo, check=True)
        generated = Path(temp_dir) / "0" / f"mesh{output.suffix.lower()}"
        if not generated.is_file() or generated.stat().st_size == 0:
            raise RuntimeError(f"TripoSR did not create the expected mesh: {generated}")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(generated, output)
    report = {"schema_version": 1, "backend": "TripoSR", "model_id": model_id,
              "input_image": str(image), "output": str(output),
              "output_kind": "generative_single_view_mesh",
              "coordinate_scale": "normalized_model_space_not_metric",
              "device": device, "chunk_size": chunk_size, "mc_resolution": mc_resolution,
              "limitations": [
                  "Single-image reconstruction infers unseen and occluded surfaces.",
                  "Output is not a dimensional measurement and requires independent scale calibration.",
                  "The upstream README documents approximately 6 GB VRAM for one image; actual needs depend on resolution and runtime.",
                  "Run mesh-integrity checks and visual inspection before production use.",
              ]}
    try:
        report_path.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    except OSError:
        output.unlink(missing_ok=True)
        raise
    return report

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-id", default="stabilityai/TripoSR")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--mc-resolution", type=int, default=256)
    args = parser.parse_args()
    print(json.dumps(run_triposr(args.repository, args.image, args.output,
        model_id=args.model_id, device=args.device, chunk_size=args.chunk_size,
        mc_resolution=args.mc_resolution), indent=2))

if __name__ == "__main__":
    main()