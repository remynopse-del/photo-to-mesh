import trimesh

from src.run_mapanything_direct import run_mapanything_direct


def test_mapanything_direct_uses_apache_checkpoint_and_validates_glb(tmp_path, monkeypatch):
    repo = tmp_path / "map-anything"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "demo_colmap.py").write_text("pass", encoding="utf-8")
    images = tmp_path / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"a")
    (images / "b.png").write_bytes(b"b")
    output = tmp_path / "output"
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        output.mkdir(exist_ok=True)
        trimesh.creation.box().export(output / "dense_mesh.glb")
        (output / "sparse").mkdir(exist_ok=True)
        class Result:
            returncode = 0
        return Result()

    monkeypatch.setattr("src.run_mapanything_direct.subprocess.run", fake_run)
    report = run_mapanything_direct(images, output, repo)
    assert "--apache" in calls[0]
    assert "--save_glb" in calls[0]
    assert report["checkpoint"] == "facebook/map-anything-apache"
    assert report["input_image_count"] == 2
    assert report["geometry_validation"]["vertex_count"] > 0
    assert (output / "mapanything-report.json").is_file()


def test_mapanything_direct_rejects_one_view(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "demo_colmap.py").write_text("pass", encoding="utf-8")
    images = tmp_path / "images"
    images.mkdir()
    (images / "only.jpg").write_bytes(b"a")
    try:
        run_mapanything_direct(images, tmp_path / "out", repo)
    except ValueError as exc:
        assert "at least two" in str(exc)
    else:
        raise AssertionError("single image was accepted for multi-view MapAnything")


def test_mapanything_glb_inspector_rejects_invalid_file(tmp_path):
    from src.run_mapanything_direct import inspect_glb
    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"not-a-glb")
    try:
        inspect_glb(bad)
    except Exception:
        pass
    else:
        raise AssertionError("invalid GLB unexpectedly passed inspection")
