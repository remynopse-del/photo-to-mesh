from pathlib import Path

import pytest

import src.run_colmap as colmap


def test_colmap_requires_image_directory(tmp_path):
    with pytest.raises(NotADirectoryError):
        colmap.run_colmap(tmp_path / "missing", tmp_path / "workspace")


def test_colmap_rejects_empty_image_directory(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    with pytest.raises(ValueError, match="No image"):
        colmap.run_colmap(images, tmp_path / "workspace")


def test_colmap_validates_modes_before_binary_lookup(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "one.jpg").write_bytes(b"image")
    with pytest.raises(ValueError, match="quality"):
        colmap.run_colmap(images, tmp_path / "workspace", quality="ULTRA")


def test_colmap_refuses_nonempty_workspace(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    (images / "one.jpg").write_bytes(b"image")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "keep").write_text("safe")
    monkeypatch.setattr(colmap.shutil, "which", lambda _: "/usr/bin/colmap")
    with pytest.raises(FileExistsError):
        colmap.run_colmap(images, workspace)


def test_colmap_invokes_cli_with_video_data_type(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    (images / "one.jpg").write_bytes(b"image")
    calls = []
    monkeypatch.setattr(colmap.shutil, "which", lambda _: "/usr/bin/colmap")
    monkeypatch.setattr(colmap.subprocess, "run", lambda command, check: calls.append((command, check)))
    workspace = tmp_path / "workspace"
    result = colmap.run_colmap(images, workspace, quality="HIGH", data_type="VIDEO")
    assert result == workspace.resolve()
    command, check = calls[0]
    assert command[1] == "automatic_reconstructor"
    assert command[command.index("--data_type") + 1] == "VIDEO"
    assert check is True
