#!/usr/bin/env python3
"""Persistent API for the mobile 3D studio.

This API stores uploads outside the web root and never executes a user-supplied
command. Reconstruction jobs remain blocked until a separately configured worker
claims them; this avoids pretending that a GPU job ran when no worker exists.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

DATA_ROOT = Path(os.environ.get("STUDIO_DATA_ROOT", "./studio_data")).expanduser().resolve()
DB_PATH = DATA_ROOT / "studio.sqlite3"
MAX_UPLOAD_BYTES = int(os.environ.get("STUDIO_MAX_UPLOAD_BYTES", str(512 * 1024 * 1024)))
CHUNK_BYTES = 1024 * 1024
API_TOKEN = os.environ.get("STUDIO_API_TOKEN", "")
PROJECT_NAME_MAX = 100
ALLOWED_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".m4v", ".zip",
    ".d16", ".c8", ".json", ".pb", ".bin",
}
ADAPTERS = {"colmap", "vggt", "mapanything", "triposr"}

app = FastAPI(title="Form3D Studio API", version="0.1.0")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def db():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    with db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, subject_type TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS assets (
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            original_name TEXT NOT NULL, stored_name TEXT NOT NULL, media_type TEXT NOT NULL,
            size_bytes INTEGER NOT NULL, sha256 TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            backend TEXT NOT NULL, status TEXT NOT NULL, options_json TEXT NOT NULL,
            message TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS assets_project_idx ON assets(project_id);
        CREATE INDEX IF NOT EXISTS jobs_project_idx ON jobs(project_id);
        """)
        conn.commit()


@app.on_event("startup")
def startup() -> None:
    init_db()


def authorize(x_studio_token: Annotated[str | None, Header()] = None) -> None:
    # Tokenless mode is intended only for loopback development. Deployments
    # must set STUDIO_API_TOKEN and terminate TLS at a trusted reverse proxy.
    if API_TOKEN and x_studio_token != API_TOKEN:
        raise HTTPException(401, "A valid X-Studio-Token is required.")
    if not API_TOKEN and os.environ.get("STUDIO_ALLOW_INSECURE", "0") != "1":
        raise HTTPException(503, "Configure STUDIO_API_TOKEN, or explicitly enable loopback development mode.")
    

Auth = Annotated[None, Depends(authorize)]


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=PROJECT_NAME_MAX)
    subject_type: str = Field(default="object", max_length=40)


class JobCreate(BaseModel):
    backend: str
    options: dict = Field(default_factory=dict)


def project_or_404(project_id: str) -> sqlite3.Row:
    with db() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Project not found.")
    return row


def sniff_kind(suffix: str, head: bytes) -> str:
    if suffix in {".jpg", ".jpeg"} and head.startswith(b"\xff\xd8\xff"):
        return "image"
    if suffix == ".png" and head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image"
    if suffix == ".webp" and head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image"
    if suffix in {".mp4", ".mov", ".m4v"} and len(head) >= 12 and head[4:8] == b"ftyp":
        return "video"
    if suffix == ".zip" and head.startswith(b"PK\x03\x04"):
        return "bundle"
    if suffix in {".d16", ".c8", ".json", ".pb", ".bin"}:
        return "sensor_or_metadata"
    raise HTTPException(415, "File extension and signature are not an allowed supported media type.")


@app.get("/api/v1/health")
def health() -> dict:
    return {"status": "ok", "service": "form3d-studio-api", "version": app.version}


@app.post("/api/v1/projects", status_code=201, dependencies=[Depends(authorize)])
def create_project(payload: ProjectCreate) -> dict:
    name = payload.name.strip()
    if not name:
        raise HTTPException(422, "Project name cannot be blank.")
    project_id = uuid.uuid4().hex
    created = now()
    with db() as conn:
        conn.execute(
            "INSERT INTO projects(id,name,subject_type,created_at) VALUES(?,?,?,?)",
            (project_id, name, payload.subject_type, created),
        )
        conn.commit()
    (DATA_ROOT / "projects" / project_id / "assets").mkdir(parents=True, exist_ok=True)
    return {"id": project_id, "name": name, "subject_type": payload.subject_type, "created_at": created}


@app.get("/api/v1/projects", dependencies=[Depends(authorize)])
def list_projects() -> dict:
    with db() as conn:
        rows = conn.execute("""
            SELECT p.*, (SELECT COUNT(*) FROM assets a WHERE a.project_id=p.id) AS asset_count
            FROM projects p ORDER BY created_at DESC
        """).fetchall()
    return {"projects": [dict(row) for row in rows]}


@app.get("/api/v1/projects/{project_id}", dependencies=[Depends(authorize)])
def get_project(project_id: str) -> dict:
    project = dict(project_or_404(project_id))
    with db() as conn:
        project["asset_count"] = conn.execute(
            "SELECT COUNT(*) FROM assets WHERE project_id=?", (project_id,)
        ).fetchone()[0]
        project["jobs"] = [dict(r) for r in conn.execute(
            "SELECT id,backend,status,message,created_at,updated_at FROM jobs WHERE project_id=? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()]
    return project


@app.post("/api/v1/projects/{project_id}/assets", status_code=201, dependencies=[Depends(authorize)])
async def upload_asset(project_id: str, file: UploadFile = File(...)) -> dict:
    project_or_404(project_id)
    original = Path(file.filename or "upload").name
    if len(original) > 180 or original in {"", ".", ".."}:
        raise HTTPException(400, "Invalid filename.")
    suffix = Path(original).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(415, "Unsupported file extension.")
    asset_id = uuid.uuid4().hex
    project_dir = DATA_ROOT / "projects" / project_id / "assets"
    project_dir.mkdir(parents=True, exist_ok=True)
    temp_path = project_dir / f".{asset_id}.upload"
    final_path = project_dir / f"{asset_id}{suffix}"
    digest = hashlib.sha256()
    size = 0
    first = b""
    try:
        with temp_path.open("xb") as out:
            while chunk := await file.read(CHUNK_BYTES):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, f"Upload exceeds {MAX_UPLOAD_BYTES} bytes.")
                if len(first) < 32:
                    first += chunk[: 32 - len(first)]
                digest.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        media_type = sniff_kind(suffix, first)
        stored_name = f"{asset_id}{suffix}"
        os.replace(temp_path, final_path)
        created = now()
        with db() as conn:
            conn.execute(
                """INSERT INTO assets(id,project_id,original_name,stored_name,media_type,size_bytes,sha256,created_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (asset_id, project_id, original, stored_name, media_type, size, digest.hexdigest(), created),
            )
            conn.commit()
        return {"id": asset_id, "project_id": project_id, "original_name": original,
                "media_type": media_type, "size_bytes": size, "sha256": digest.hexdigest(), "created_at": created}
    except Exception:
        temp_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()


@app.get("/api/v1/projects/{project_id}/assets", dependencies=[Depends(authorize)])
def list_assets(project_id: str) -> dict:
    project_or_404(project_id)
    with db() as conn:
        rows = conn.execute(
            """SELECT id,original_name,media_type,size_bytes,sha256,created_at
               FROM assets WHERE project_id=? ORDER BY created_at""", (project_id,)
        ).fetchall()
    return {"assets": [dict(row) for row in rows]}


@app.get("/api/v1/projects/{project_id}/assets/{asset_id}/download", dependencies=[Depends(authorize)])
def download_asset(project_id: str, asset_id: str):
    with db() as conn:
        row = conn.execute(
            "SELECT stored_name,original_name FROM assets WHERE id=? AND project_id=?",
            (asset_id, project_id),
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Asset not found.")
    path = DATA_ROOT / "projects" / project_id / "assets" / row["stored_name"]
    if not path.is_file():
        raise HTTPException(410, "Stored asset is missing.")
    return FileResponse(path, filename=row["original_name"])


@app.post("/api/v1/projects/{project_id}/reconstruction-jobs", status_code=202, dependencies=[Depends(authorize)])
def create_job(project_id: str, payload: JobCreate) -> dict:
    project_or_404(project_id)
    backend = payload.backend.lower().strip()
    if backend not in ADAPTERS:
        raise HTTPException(422, f"Backend must be one of: {', '.join(sorted(ADAPTERS))}.")
    with db() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM assets WHERE project_id=? AND media_type='image' "
            "AND (lower(original_name) LIKE '%.jpg' OR lower(original_name) LIKE '%.jpeg' "
            "OR lower(original_name) LIKE '%.png')",
            (project_id,),
        ).fetchone()[0]
        video_count = conn.execute(
            "SELECT COUNT(*) FROM assets WHERE project_id=? AND media_type='video'",
            (project_id,),
        ).fetchone()[0]
    if backend == "triposr" and count < 1:
        raise HTTPException(409, "TripoSR requires at least one JPG, JPEG or PNG still image.")
    if backend != "triposr" and count < 2 and video_count < 1:
        raise HTTPException(409, f"{backend} requires at least two still photos or one video clip.")
    job_id, created = uuid.uuid4().hex, now()
    status = "queued"
    message = "Queued for the reconstruction worker. Processing has not started until a worker claims this job."
    with db() as conn:
        conn.execute(
            """INSERT INTO jobs(id,project_id,backend,status,options_json,message,created_at,updated_at)
               VALUES(?,?,?,?,?,?,?,?)""",
            (job_id, project_id, backend, json.dumps(payload.options, sort_keys=True), status, message, created, created),
        )
        conn.commit()
    return {"id": job_id, "project_id": project_id, "backend": backend, "status": status,
            "message": message, "created_at": created}


@app.get("/api/v1/jobs/{job_id}", dependencies=[Depends(authorize)])
def get_job(job_id: str) -> dict:
    with db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Job not found.")
    result = dict(row)
    result["options"] = json.loads(result.pop("options_json"))
    result_file = DATA_ROOT / "jobs" / job_id / "result.json"
    if result_file.is_file():
        result["result"] = json.loads(result_file.read_text(encoding="utf-8"))
    return result


@app.get("/api/v1/jobs/{job_id}/artifacts/{artifact_name}", dependencies=[Depends(authorize)])
def download_job_artifact(job_id: str, artifact_name: str):
    with db() as conn:
        row = conn.execute("SELECT backend,status FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Job not found.")
    artifact_paths = {
        "mapanything": ("dense_mesh.glb", "mapanything", "dense_mesh.glb"),
        "triposr": ("model.glb", "triposr", "model.glb"),
    }
    expected = artifact_paths.get(row["backend"])
    if expected is None or artifact_name != expected[0]:
        raise HTTPException(404, "Artifact not found.")
    if row["status"] != "completed":
        raise HTTPException(409, "The GLB is not ready yet.")
    path = DATA_ROOT / "jobs" / job_id / expected[1] / expected[2]
    if not path.is_file() or path.stat().st_size == 0:
        raise HTTPException(410, "The GLB artifact is missing.")
    return FileResponse(path, media_type="model/gltf-binary", filename=f"form3d-{job_id}.glb")
