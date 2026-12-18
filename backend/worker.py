#!/usr/bin/env python3
"""Single-process reconstruction worker for the Form3D Studio SQLite queue.

The worker supports COLMAP, VGGT and the explicit MapAnything adapter. Other generative models and sensor/depth-fusion routes remain separate until their runtime and output contracts are validated.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from backend import studio_api as store

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SUPPORTED_BACKENDS = {"colmap", "vggt", "mapanything", "triposr"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def claim_next_job() -> dict | None:
    """Atomically claim the oldest queued job; safe against competing workers."""
    with store.db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM jobs WHERE status='queued' ORDER BY created_at,id LIMIT 1"
        ).fetchone()
        if row is None:
            conn.commit()
            return None
        changed = conn.execute(
            "UPDATE jobs SET status='running',message=?,updated_at=? "
            "WHERE id=? AND status='queued'",
            ("Worker claimed job.", now(), row["id"]),
        ).rowcount
        conn.commit()
        if changed != 1:
            return None
        result = dict(row)
        result["status"] = "running"
        return result


def _load_assets(project_id: str) -> list[dict]:
    with store.db() as conn:
        rows = conn.execute(
            "SELECT * FROM assets WHERE project_id=? ORDER BY created_at,id",
            (project_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def _set_job(job_id: str, status: str, message: str, *, result_json: str | None = None) -> None:
    with store.db() as conn:
        conn.execute(
            "UPDATE jobs SET status=?,message=?,updated_at=? WHERE id=?",
            (status, message[:2000], now(), job_id),
        )
        conn.commit()
    if result_json is not None:
        result_path = store.DATA_ROOT / "jobs" / job_id / "result.json"
        result_path.parent.mkdir(parents=True, exist_ok=True)
        temp = result_path.with_suffix(".json.tmp")
        temp.write_text(result_json + "\n", encoding="utf-8")
        os.replace(temp, result_path)


def _stage_images(project_id: str, job_id: str, *, min_images: int = 2,
                  runner: Callable = subprocess.run, timeout_seconds: int = 21600) -> tuple[Path, int]:
    assets = _load_assets(project_id)
    photos = [a for a in assets if Path(a["stored_name"]).suffix.lower() in IMAGE_SUFFIXES
              and a["media_type"] == "image"]
    videos = [a for a in assets if Path(a["stored_name"]).suffix.lower() in {".mp4", ".mov", ".m4v"}
              and a["media_type"] == "video"]
    if min_images == 1 and not photos:
        raise ValueError("TripoSR requires at least one supported still photo; video-only input is not supported.")
    if min_images > 1 and len(photos) < min_images and not videos:
        raise ValueError("Multi-view reconstruction requires at least two still photos or at least one video clip.")
    root = store.DATA_ROOT / "jobs" / job_id
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    photo_paths = []
    video_paths = []
    for asset in photos:
        source = store.DATA_ROOT / "projects" / project_id / "assets" / asset["stored_name"]
        if not source.is_file():
            raise FileNotFoundError(f"Stored asset missing: {asset['id']}")
        target = raw_dir / f"{asset['id']}{Path(asset['stored_name']).suffix.lower()}"
        shutil.copyfile(source, target)
        photo_paths.append(target)
    for asset in videos:
        source = store.DATA_ROOT / "projects" / project_id / "assets" / asset["stored_name"]
        if not source.is_file():
            raise FileNotFoundError(f"Stored video missing: {asset['id']}")
        target = raw_dir / f"{asset['id']}{Path(asset['stored_name']).suffix.lower()}"
        shutil.copyfile(source, target)
        video_paths.append(target)

    if min_images > 1 and video_paths:
        ingest_output = root / "ingested"
        ingest_command = [
            sys.executable, str(Path(__file__).resolve().parents[1] / "src" / "reference_ingest.py"),
            *[str(path) for path in video_paths],
            "--photos", *[str(path) for path in photo_paths],
            "--job-id", job_id, "--output", str(ingest_output),
            "--fps", os.environ.get("STUDIO_VIDEO_FPS", "2.0"),
            "--max-frames-per-clip", os.environ.get("STUDIO_MAX_FRAMES_PER_CLIP", "60"),
        ]
        timeout = max(60, min(int(timeout_seconds), 24 * 60 * 60))
        ingested = runner(ingest_command, check=False, timeout=timeout, capture_output=True,
                          text=True, cwd=Path(__file__).resolve().parents[1])
        ingest_log = root / "ingestion.log"
        ingest_log.write_text(
            (ingested.stdout or "") + "\n" + (ingested.stderr or ""),
            encoding="utf-8",
        )
        if ingested.returncode != 0:
            detail = (ingested.stderr or ingested.stdout or "")[-1200:]
            raise RuntimeError("Video frame ingestion failed; check FFmpeg availability and source media. " + detail)
        manifest = ingest_output / job_id / "manifest.json"
        if not manifest.is_file():
            raise RuntimeError("Video ingestion completed without writing its frame manifest.")
        prepare_output = root / "input"
        prepare_command = [
            sys.executable, str(Path(__file__).resolve().parents[1] / "src" / "prepare_reconstruction.py"),
            str(manifest), "--all-selected", "--output", str(prepare_output),
        ]
        prepared = runner(prepare_command, check=False, timeout=timeout, capture_output=True,
                          text=True, cwd=Path(__file__).resolve().parents[1])
        with ingest_log.open("a", encoding="utf-8") as log:
            log.write("\n" + (prepared.stdout or "") + "\n" + (prepared.stderr or ""))
        if prepared.returncode != 0:
            detail = (prepared.stderr or prepared.stdout or "")[-1200:]
            raise RuntimeError("Selected video/photo frames could not be promoted for reconstruction. " + detail)
        image_dir = prepare_output / "images"
        selected = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if len(selected) < min_images:
            raise ValueError(f"Frame ingestion produced only {len(selected)} usable images; at least {min_images} are required.")
        return image_dir, len(selected)

    if len(photo_paths) < min_images:
        raise ValueError(f"This reconstruction route requires at least {min_images} supported still photo(s).")
    image_dir = root / "input" / "images"
    image_dir.mkdir(parents=True, exist_ok=False)
    for source in photo_paths:
        shutil.copyfile(source, image_dir / source.name)
    return image_dir, len(photo_paths)


def run_job(job: dict, *, timeout_seconds: int = 6 * 60 * 60,
            runner: Callable = subprocess.run) -> dict:
    job_id, project_id = job["id"], job["project_id"]
    backend = job["backend"]
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"Worker does not support backend '{backend}'.")
    options = json.loads(job["options_json"])
    quality = str(options.get("quality", "MEDIUM")).upper()
    if quality not in {"LOW", "MEDIUM", "HIGH", "EXTREME"}:
        raise ValueError("quality must be LOW, MEDIUM, HIGH, or EXTREME")
    min_images = 1 if backend == "triposr" else 2
    timeout = max(60, min(int(timeout_seconds), 24 * 60 * 60))
    image_dir, image_count = _stage_images(project_id, job_id, min_images=min_images, runner=runner, timeout_seconds=timeout)
    root = store.DATA_ROOT / "jobs" / job_id
    log_path = root / "worker.log"
    root.mkdir(parents=True, exist_ok=True)
    if backend == "triposr":
        repository = os.environ.get("TRIPOSR_REPO", "")
        if not repository:
            raise RuntimeError("Set TRIPOSR_REPO to the TripoSR checkout on this worker.")
        triposr_python = os.environ.get("TRIPOSR_PYTHON", sys.executable)
        first_image = sorted(image_dir.iterdir())[0]
        output_glb = root / "triposr" / "model.glb"
        command = [
            triposr_python, str(Path(__file__).resolve().parents[1] / "src" / "run_triposr.py"),
            "--repository", repository, "--image", str(first_image),
            "--output", str(output_glb),
            "--model-id", os.environ.get("TRIPOSR_MODEL_ID", "stabilityai/TripoSR"),
            "--device", os.environ.get("TRIPOSR_DEVICE", "cuda:0"),
        ]
        report_path = output_glb.with_suffix(output_glb.suffix + ".triposr.json")
        scene_relative = f"jobs/{job_id}/triposr"
    elif backend == "mapanything":
        repository = os.environ.get("MAPANYTHING_REPO", "")
        if not repository:
            raise RuntimeError("Set MAPANYTHING_REPO to the MapAnything checkout on this worker.")
        command = [
            sys.executable, str(Path(__file__).resolve().parents[1] / "src" / "run_mapanything_direct.py"),
            "--images", str(image_dir), "--output", str(root / "mapanything"),
            "--repository", repository,
            "--python", os.environ.get("MAPANYTHING_PYTHON", "python"),
            "--timeout-seconds", str(timeout),
        ]
        report_path = root / "mapanything" / "mapanything-report.json"
        scene_relative = f"jobs/{job_id}/mapanything"
    else:
        command = [
            sys.executable, str(Path(__file__).resolve().parents[1] / "src" / "run_reconstruction.py"),
            "--backend", backend, "--images", str(image_dir),
            "--scene", str(root / "scene"), "--quality", quality,
            "--report", str(root / "reconstruction-report.json"),
        ]
        if backend == "colmap":
            command.extend(["--colmap-executable", os.environ.get("COLMAP_EXECUTABLE", "colmap")])
        report_path = root / "reconstruction-report.json"
        scene_relative = f"jobs/{job_id}/scene"
    try:
        with log_path.open("w", encoding="utf-8") as log:
            completed = runner(command, check=False, timeout=timeout, stdout=log,
                               stderr=subprocess.STDOUT, cwd=Path(__file__).resolve().parents[1])
        if completed.returncode != 0:
            raise RuntimeError(f"{backend} process exited with code {completed.returncode}; inspect worker log.")
        if not report_path.is_file():
            raise RuntimeError(f"{backend} exited without a result report.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        geometry_validation = None
        if backend in {"mapanything", "triposr"}:
            glb = root / "mapanything" / "dense_mesh.glb" if backend == "mapanything" else root / "triposr" / "model.glb"
            if not glb.is_file() or glb.stat().st_size == 0:
                raise RuntimeError(f"{backend} report exists but GLB output is missing.")
            from src.run_mapanything_direct import inspect_glb
            geometry_validation = inspect_glb(glb)
        elif report.get("status") != "completed":
            raise RuntimeError("Reconstruction report did not confirm completion.")
        result = {
            "schema_version": 1, "job_id": job_id, "backend": backend,
            "image_count": image_count, "scene_relative_path": scene_relative,
            "report_relative_path": f"jobs/{job_id}/mapanything/mapanything-report.json" if backend == "mapanything" else f"jobs/{job_id}/reconstruction-report.json",
            "log_relative_path": f"jobs/{job_id}/worker.log",
            "ingestion_log_relative_path": f"jobs/{job_id}/ingestion.log" if (root / "ingestion.log").is_file() else None,
            "completed_at": now(),
            "note": "Dense MapAnything GLB; inspect geometry and validate dimensions before fabrication." if backend == "mapanything" else "Single-view TripoSR is generative, non-metric and infers unseen surfaces; validate carefully." if backend == "triposr" else "Sparse reconstruction output. Dense meshing, metric scale calibration and validated mesh export are separate stages.",
        }
        if backend == "mapanything":
            result["glb_relative_path"] = f"jobs/{job_id}/mapanything/dense_mesh.glb"
            result["geometry_validation"] = geometry_validation
        elif backend == "triposr":
            result["glb_relative_path"] = f"jobs/{job_id}/triposr/model.glb"
            result["geometry_validation"] = geometry_validation
        _set_job(job_id, "completed", "Reconstruction process completed; inspect its output and validate dimensions.",
                 result_json=json.dumps(result, indent=2))
        return result
    except subprocess.TimeoutExpired:
        _set_job(job_id, "failed", f"Worker timed out after {timeout} seconds.")
        raise
    except Exception as exc:
        _set_job(job_id, "failed", f"{type(exc).__name__}: {exc}")
        raise

def process_once(*, timeout_seconds: int = 6 * 60 * 60, runner: Callable = subprocess.run) -> dict | None:
    job = claim_next_job()
    if job is None:
        return None
    try:
        return run_job(job, timeout_seconds=timeout_seconds, runner=runner)
    except Exception as exc:
        _set_job(job["id"], "failed", f"{type(exc).__name__}: {exc}")
        return {"job_id": job["id"], "status": "failed", "message": str(exc)[:1000]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="process at most one queued job")
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument("--timeout-seconds", type=int, default=21600)
    args = parser.parse_args()
    if args.poll_seconds < 0.5:
        parser.error("--poll-seconds must be at least 0.5")
    while True:
        result = process_once(timeout_seconds=args.timeout_seconds)
        if result is not None:
            print(json.dumps(result, indent=2), flush=True)
        elif args.once:
            break
        else:
            time.sleep(args.poll_seconds)
        if args.once:
            break


if __name__ == "__main__":
    main()
