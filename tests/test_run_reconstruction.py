from pathlib import Path
from types import SimpleNamespace

import pytest

from src import run_reconstruction as runner
from src.run_reconstruction import build_backend_command, run_reconstruction


def test_vggt_command_includes_optional_masks(tmp_path):
    images = tmp_path / "images"
    scene = tmp_path / "scene"
    masks = tmp_path / "masks"
    command = build_backend_command("vggt", images, scene, masks_dir=masks)
    assert command[1].endswith("pose_vggt.py")
    assert "--masks" in command
    assert str(masks.resolve()) in command


def test_colmap_command_selects_quality_and_binary(tmp_path):
    command = build_backend_command(
        "colmap", tmp_path / "images", tmp_path / "scene",
        quality="HIGH", colmap_executable="/opt/colmap",
    )
    assert command[1].endswith("run_colmap.py")
    assert command[command.index("--quality") + 1] == "HIGH"
    assert command[command.index("--executable") + 1] == "/opt/colmap"


def test_unknown_backend_rejected(tmp_path):
    with pytest.raises(ValueError):
        build_backend_command("trellis", tmp_path / "images", tmp_path / "scene")


def test_masks_rejected_for_colmap(tmp_path):
    with pytest.raises(ValueError, match="VGGT"):
        build_backend_command("colmap", tmp_path / "images", tmp_path / "scene", masks_dir=tmp_path / "masks")


def test_run_requires_valid_sparse_model(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    (images / "one.jpg").write_bytes(b"image")
    scene = tmp_path / "scene"

    def fake_run(command, check):
        sparse = scene / "sparse" / "0"
        sparse.mkdir(parents=True)
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            (sparse / name).write_bytes(b"")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    report = run_reconstruction("colmap", images, scene)
    assert report["image_count"] == 1
    assert Path(report["sparse_dir"]) == scene / "sparse" / "0"
    assert report["status"] == "completed"


def test_run_rejects_success_without_sparse_model(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    (images / "one.jpg").write_bytes(b"image")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    with pytest.raises(RuntimeError, match="valid COLMAP sparse model"):
        run_reconstruction("vggt", images, tmp_path / "scene")


def test_run_refuses_nonempty_scene_before_subprocess(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    (images / "one.jpg").write_bytes(b"image")
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "keep.txt").write_text("keep")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(FileExistsError):
        run_reconstruction("vggt", images, scene)


def test_run_propagates_backend_failure(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    (images / "one.jpg").write_bytes(b"image")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=3))
    with pytest.raises(runner.subprocess.CalledProcessError):
        run_reconstruction("vggt", images, tmp_path / "scene")
