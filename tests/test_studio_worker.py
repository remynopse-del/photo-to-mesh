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
    pid, jid = _project_with_images(tmp_path)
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
    pid, jid = _project_with_images(tmp_path)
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
    pid, jid = _project_with_images(tmp_path)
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
