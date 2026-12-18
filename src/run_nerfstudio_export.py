#!/usr/bin/env python
"""Export geometry from an existing Nerfstudio training config."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def export_nerfstudio(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    method: str = "tsdf",
    executable: str = "ns-export",
    target_num_faces: int | None = None,
) -> dict:
    config = Path(config_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if not config.is_file():
        raise FileNotFoundError(config)
    if method not in {"pointcloud", "poisson", "tsdf"}:
        raise ValueError("method must be pointcloud, poisson, or tsdf")
    if target_num_faces is not None and (not isinstance(target_num_faces, int) or target_num_faces < 100):
        raise ValueError("target_num_faces must be an integer of at least 100")
    binary = shutil.which(executable)
    if binary is None:
        raise RuntimeError("ns-export was not found; install Nerfstudio in the GPU worker first.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty export directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    command = [
        binary, method,
        "--load-config", str(config),
        "--output-dir", str(output),
    ]
    if method == "poisson" and target_num_faces is not None:
        command.extend(["--target-num-faces", str(target_num_faces)])
    subprocess.run(command, check=True)
    files = sorted(
        path for path in output.rglob("*")
        if path.is_file() and path.suffix.lower() in {".ply", ".obj", ".glb"}
    )
    if not files:
        raise RuntimeError(f"Nerfstudio export completed without a recognized geometry file in {output}")
    report_path = output / "export_report.json"
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite export report: {report_path}")
    report = {
        "schema_version": 1,
        "backend": "Nerfstudio",
        "config": str(config),
        "method": method,
        "output_dir": str(output),
        "geometry_files": [str(path) for path in files],
        "output_kind": "point_cloud" if method == "pointcloud" else "mesh_candidate",
        "limitations": [
            "This adapter exports an existing trained NeRF; it does not train a model or process raw phone videos.",
            "Point-cloud and TSDF/Poisson exports depend on model quality, camera coverage, and training configuration.",
            "Nerfstudio coordinate transforms and scene scale depend on the dataset parser and capture pipeline.",
            "A generated mesh still requires independent scale calibration and mesh-integrity checks.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="existing Nerfstudio config.yml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", choices=["pointcloud", "poisson", "tsdf"], default="tsdf")
    parser.add_argument("--executable", default="ns-export")
    parser.add_argument("--target-num-faces", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(export_nerfstudio(
        args.config, args.output_dir, method=args.method,
        executable=args.executable, target_num_faces=args.target_num_faces,
    ), indent=2))


if __name__ == "__main__":
    main()
