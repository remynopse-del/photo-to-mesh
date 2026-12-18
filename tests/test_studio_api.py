from fastapi.testclient import TestClient

from backend.studio_api import app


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
