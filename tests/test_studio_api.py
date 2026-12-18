from fastapi.testclient import TestClient

from backend.studio_api import app
from backend import studio_api


def test_health():
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_project_upload_and_queued_job(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.studio_api.DATA_ROOT", tmp_path)
    monkeypatch.setattr("backend.studio_api.DB_PATH", tmp_path / "studio.sqlite3")
    monkeypatch.setattr("backend.studio_api.API_TOKEN", "")
    monkeypatch.setenv("STUDIO_ALLOW_INSECURE", "1")
    with TestClient(app) as client:
        project = client.post("/api/v1/projects", json={"name": "chair scan"})
        assert project.status_code == 201
        pid = project.json()["id"]
        for name in ("view-a.jpg", "view-b.jpg"):
            upload = client.post(
                f"/api/v1/projects/{pid}/assets",
                files={"file": (name, b"\xff\xd8\xff\xe0fake-jpeg", "image/jpeg")},
            )
            assert upload.status_code == 201
            assert upload.json()["media_type"] == "image"
        job = client.post(
            f"/api/v1/projects/{pid}/reconstruction-jobs",
            json={"backend": "colmap", "options": {"quality": "high"}},
        )
        assert job.status_code == 202
        assert job.json()["status"] == "queued"
        assert "worker claims" in job.json()["message"]
        assert client.get(f"/api/v1/jobs/{job.json()['id']}").json()["status"] == "queued"

def test_upload_rejects_fake_image_signature(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.studio_api.DATA_ROOT", tmp_path)
    monkeypatch.setattr("backend.studio_api.DB_PATH", tmp_path / "studio.sqlite3")
    monkeypatch.setenv("STUDIO_ALLOW_INSECURE", "1")
    with TestClient(app) as client:
        project = client.post("/api/v1/projects", json={"name": "bad upload"}).json()
        response = client.post(
            f"/api/v1/projects/{project['id']}/assets",
            files={"file": ("fake.jpg", b"not-an-image", "image/jpeg")},
        )
    assert response.status_code == 415


def test_mapanything_glb_artifact_download_is_gated_by_completion(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.studio_api.DATA_ROOT", tmp_path)
    monkeypatch.setattr("backend.studio_api.DB_PATH", tmp_path / "studio.sqlite3")
    monkeypatch.setattr("backend.studio_api.API_TOKEN", "")
    monkeypatch.setenv("STUDIO_ALLOW_INSECURE", "1")
    with TestClient(app) as client:
        project = client.post("/api/v1/projects", json={"name": "mapanything test"}).json()
        pid = project["id"]
        for name in ("a.jpg", "b.jpg"):
            client.post(
                f"/api/v1/projects/{pid}/assets",
                files={"file": (name, b"\xff\xd8\xff\xe0fake-jpeg", "image/jpeg")},
            )
        job = client.post(
            f"/api/v1/projects/{pid}/reconstruction-jobs",
            json={"backend": "mapanything"},
        ).json()
        jid = job["id"]
        path = tmp_path / "jobs" / jid / "mapanything" / "dense_mesh.glb"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"glTF")
        pending = client.get(f"/api/v1/jobs/{jid}/artifacts/dense_mesh.glb")
        assert pending.status_code == 409
        with studio_api.db() as conn:
            conn.execute("UPDATE jobs SET status='completed' WHERE id=?", (jid,))
            conn.commit()
        response = client.get(f"/api/v1/jobs/{jid}/artifacts/dense_mesh.glb")
        assert response.status_code == 200
        assert response.content == b"glTF"
        assert response.headers["content-type"].startswith("model/gltf-binary")


def test_triposr_accepts_one_photo_but_multiview_requires_two(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.studio_api.DATA_ROOT", tmp_path)
    monkeypatch.setattr("backend.studio_api.DB_PATH", tmp_path / "studio.sqlite3")
    monkeypatch.setattr("backend.studio_api.API_TOKEN", "")
    monkeypatch.setenv("STUDIO_ALLOW_INSECURE", "1")
    with TestClient(app) as client:
        project = client.post("/api/v1/projects", json={"name": "single image"}).json()
        pid = project["id"]
        client.post(
            f"/api/v1/projects/{pid}/assets",
            files={"file": ("front.jpg", b"\\xff\\xd8\\xff\\xe0fake-jpeg", "image/jpeg")},
        )
        triposr = client.post(
            f"/api/v1/projects/{pid}/reconstruction-jobs",
            json={"backend": "triposr"},
        )
        assert triposr.status_code == 202
        assert triposr.json()["status"] == "queued"
        mapanything = client.post(
            f"/api/v1/projects/{pid}/reconstruction-jobs",
            json={"backend": "mapanything"},
        )
        assert mapanything.status_code == 409


def test_multiview_job_can_be_queued_from_video_clip(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.studio_api.DATA_ROOT", tmp_path)
    monkeypatch.setattr("backend.studio_api.DB_PATH", tmp_path / "studio.sqlite3")
    monkeypatch.setattr("backend.studio_api.API_TOKEN", "")
    monkeypatch.setenv("STUDIO_ALLOW_INSECURE", "1")
    with TestClient(app) as client:
        project = client.post("/api/v1/projects", json={"name": "video scan"}).json()
        pid = project["id"]
        upload = client.post(
            f"/api/v1/projects/{pid}/assets",
            files={"file": ("turntable.mp4", b"\\x00\\x00\\x00\\x18ftypisom", "video/mp4")},
        )
        assert upload.status_code == 201
        assert upload.json()["media_type"] == "video"
        job = client.post(
            f"/api/v1/projects/{pid}/reconstruction-jobs",
            json={"backend": "colmap"},
        )
        assert job.status_code == 202
        assert job.json()["status"] == "queued"
