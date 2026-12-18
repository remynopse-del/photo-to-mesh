from pathlib import Path
from types import SimpleNamespace

import pytest

from src import run_mapanything as runner
from src.run_mapanything import find_sparse_model, prepare_mapanything_input, run_mapanything


def make_scene(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "view1.jpg").write_bytes(b"image")
    scene = tmp_path / "scene"
    sparse = scene / "sparse" / "0"
    sparse.mkdir(parents=True)
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        (sparse / name).write_bytes(b"model")
    return images, scene, sparse


def test_find_sparse_model_accepts_colmap_nested_layout(tmp_path):
    _, scene, sparse = make_scene(tmp_path)
    assert find_sparse_model(scene) == sparse


def test_prepare_input_normalizes_sparse_zero_layout(tmp_path):
    images, scene, _ = make_scene(tmp_path)
    staged = prepare_mapanything_input(images, scene, tmp_path / "stage")
    assert (staged / "images" / "view1.jpg").is_file()
    assert (staged / "sparse" / "cameras.bin").is_file()
    assert (staged / "sparse" / "images.bin").is_file()
    assert (staged / "sparse" / "points3D.bin").is_file()


def test_prepare_input_rejects_missing_sparse_model(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "view1.jpg").write_bytes(b"image")
    with pytest.raises(FileNotFoundError, match="sparse model"):
        prepare_mapanything_input(images, tmp_path / "empty_scene", tmp_path / "stage")


def test_run_mapanything_uses_apache_checkpoint_and_validates_glb(tmp_path, monkeypatch):
    images, scene, _ = make_scene(tmp_path)
    repo = tmp_path / "mapanything"
    script = repo / "scripts" / "demo_inference_on_colmap_outputs.py"
    script.parent.mkdir(parents=True)
    script.write_text("# test stub")
    output = tmp_path / "result"

    def fake_run(command, check):
        assert "--apache" in command
        assert "--save_glb" in command
        assert "--colmap_path" in command
        output.mkdir(exist_ok=True)
        (output / "result_mapanything_colmap_output.glb").write_bytes(b"glb")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    glb = run_mapanything(images, scene, repo, output)
    assert glb.is_file()


def test_run_mapanything_rejects_invalid_stride(tmp_path):
    with pytest.raises(ValueError, match="stride"):
        run_mapanything(tmp_path, tmp_path, tmp_path, tmp_path / "out", stride=0)
