import json
from pathlib import Path

from backend import studio_api
from backend import worker


def _setup(monkeypatch, tmp_path):
    monkeypatch.setattr(studio_api, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(studio_api, "DB_PATH", tmp_path / "studio.sqlite3")
    monkeypatch.setattr(studio_api, "API_TOKEN", "")
    monkeypatch.setenv("STUDIO_ALLOW_INSECURE", "1")
    studio_api.init_db()


def _project_with_images(tmp_path):
    import uuid
    pid = uuid.uuid4().hex
    (tmp_path / "projects" / pid / "assets").mkdir(parents=True)
    with studio_api.db() as conn:
        conn.execute("INSERT INTO projects VALUES(?,?,?,?)", (pid, "test", "object", "2026-01-01T00:00:00Z"))
        for index in range(2):
            aid = uuid.uuid4().hex
            name = f"{aid}.jpg"
            (tmp_path / "projects" / pid / "assets" / name).write_bytes(b"fake-jpeg-for-worker-stage")
            conn.execute(
                "INSERT INTO assets VALUES(?,?,?,?,?,?,?,?)",
                (aid, pid, f"{index}.jpg", name, "image", 25, f"hash{index}", f"2026-01-0{index+1}T00:00:00Z"),
            )
        jid = uuid.uuid4().hex
        conn.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?)",
            (jid, pid, "colmap", "queued", json.dumps({"quality":"LOW"}), "queued", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
        )
        conn.commit()
    return pid, jid


def test_claim_is_atomic_and_only_claims_queued(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    _, jid = _project_with_images(tmp_path)
    first = worker.claim_next_job()
    second = worker.claim_next_job()
    assert first["id"] == jid
    assert first["status"] == "running"
    assert second is None


def test_worker_stages_only_image_assets(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    pid, jid = _project_with_images(tmp_path)
    image_dir, count = worker._stage_images(pid, jid)
    assert count == 2
    assert len(list(image_dir.iterdir())) == 2
    assert all(p.suffix == ".jpg" for p in image_dir.iterdir())


def test_worker_marks_job_completed_only_after_real_report(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    _, jid = _project_with_images(tmp_path)
    job = worker.claim_next_job()
    def fake_runner(command, **kwargs):
        report = Path(command[command.index("--report") + 1])
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({"status":"completed","backend":"colmap"}))
        class Result:
            returncode = 0
        return Result()
    result = worker.run_job(job, runner=fake_runner)
    with studio_api.db() as conn:
        row = conn.execute("SELECT status FROM jobs WHERE id=?", (jid,)).fetchone()
    assert row["status"] == "completed"
    assert result["image_count"] == 2
    assert (tmp_path / "jobs" / jid / "result.json").is_file()


def test_worker_marks_unsupported_backend_failed(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    _, jid = _project_with_images(tmp_path)
    with studio_api.db() as conn:
        conn.execute("UPDATE jobs SET backend='triposr' WHERE id=?", (jid,))
        conn.commit()
    result = worker.process_once()
    with studio_api.db() as conn:
        row = conn.execute("SELECT status FROM jobs WHERE id=?", (jid,)).fetchone()
    assert result["status"] == "failed"
    assert row["status"] == "failed"


def test_mapanything_worker_requires_real_glb_and_records_path(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    _, jid = _project_with_images(tmp_path)
    monkeypatch.setenv("MAPANYTHING_REPO", str(tmp_path / "map-anything"))
    monkeypatch.setenv("MAPANYTHING_PYTHON", "python-mapanything")
    job = worker.claim_next_job()
    def fake_runner(command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        output.mkdir(parents=True, exist_ok=True)
        (output / "dense_mesh.glb").write_bytes(b"glTF")
        (output / "mapanything-report.json").write_text(json.dumps({"backend":"MapAnything"}))
        class Result:
            returncode = 0
        return Result()
    result = worker.run_job(job, runner=fake_runner)
    assert result["backend"] == "mapanything"
    assert result["glb_relative_path"].endswith("dense_mesh.glb")
    with studio_api.db() as conn:
        row = conn.execute("SELECT status FROM jobs WHERE id=?", (jid,)).fetchone()
    assert row["status"] == "completed"


def test_triposr_worker_accepts_one_photo_and_validates_glb(monkeypatch, tmp_path):
    import trimesh
    _setup(monkeypatch, tmp_path)
    pid, jid = _project_with_images(tmp_path)
    with studio_api.db() as conn:
        second = conn.execute("SELECT id,stored_name FROM assets WHERE project_id=? ORDER BY created_at DESC LIMIT 1", (pid,)).fetchone()
        conn.execute("DELETE FROM assets WHERE id=?", (second["id"],))
        conn.execute("UPDATE jobs SET backend='triposr' WHERE id=?", (jid,))
        conn.commit()
    (tmp_path / "projects" / pid / "assets" / second["stored_name"]).unlink()
    monkeypatch.setenv("TRIPOSR_REPO", str(tmp_path / "TripoSR"))
    monkeypatch.setenv("TRIPOSR_PYTHON", "python-triposr")
    job = worker.claim_next_job()
    def fake_runner(command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        output.parent.mkdir(parents=True, exist_ok=True)
        trimesh.creation.box().export(output)
        report = output.with_suffix(output.suffix + ".triposr.json")
        report.write_text(json.dumps({"backend":"TripoSR","coordinate_scale":"normalized"}))
        class Result:
            returncode = 0
        return Result()
    result = worker.run_job(job, runner=fake_runner)
    assert result["backend"] == "triposr"
    assert result["image_count"] == 1
    assert result["glb_relative_path"].endswith("model.glb")
    assert result["geometry_validation"]["triangle_count"] > 0


def test_worker_promotes_video_frames_through_ingestion_manifest(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    pid, jid = _project_with_images(tmp_path)
    video_id = "video-asset"
    video_name = video_id + ".mp4"
    (tmp_path / "projects" / pid / "assets" / video_name).write_bytes(b"fake-video")
    with studio_api.db() as conn:
        conn.execute(
            "INSERT INTO assets VALUES(?,?,?,?,?,?,?,?)",
            (video_id, pid, "clip.mp4", video_name, "video", 10, "videohash", "2026-01-03T00:00:00Z"),
        )
        conn.commit()
    def fake_runner(command, **kwargs):
        if command[1].endswith("reference_ingest.py"):
            output = Path(command[command.index("--output") + 1]) / command[command.index("--job-id") + 1]
            frames = output / "frames"
            frames.mkdir(parents=True)
            (frames / "frame.jpg").write_bytes(b"selected-frame")
            (output / "manifest.json").write_text(json.dumps({
                "job_id": jid,
                "frames": [{"selected": True, "output_path": "frames/frame.jpg"}],
            }))
        else:
            output = Path(command[command.index("--output") + 1]) / "images"
            output.mkdir(parents=True)
            (output / "image_00001.jpg").write_bytes(b"frame-a")
            (output / "image_00002.jpg").write_bytes(b"frame-b")
        class Result:
            returncode = 0
            stdout = ""
            stderr = ""
        return Result()
    image_dir, count = worker._stage_images(pid, jid, runner=fake_runner)
    assert count == 2
    assert len(list(image_dir.glob("*.jpg"))) == 2
