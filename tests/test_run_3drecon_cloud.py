import json
import subprocess

import numpy as np
import pytest

from src.run_3drecon_cloud import run_3drecon_cloud


def _repo(tmp_path):
    repo = tmp_path / "3d-recon"
    script = repo / "scripts/capture/da3_cloud.py"
    script.parent.mkdir(parents=True)
    script.write_text("# worker placeholder")
    (repo / "harness/recon").mkdir(parents=True)
    return repo


def test_converts_worker_packed_cloud_to_ply(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "bundle.json").write_text(json.dumps({"keyframes": [{"id": "kf_0001"}]}))
    repo = _repo(tmp_path)

    def fake_run(command, *, cwd, env, check, capture_output, text):
        packed = __import__("pathlib").Path(command[3])
        xyz = np.array([[1, 2, 3], [4, 5, 6]], dtype="<f4")
        rgb = np.array([[255, 0, 0], [0, 255, 0]], dtype="u1")
        packed.write_bytes(xyz.tobytes() + rgb.tobytes())
        packed.with_suffix(".json").write_text(json.dumps({"count": 2, "model": "test-da3"}))
        return subprocess.CompletedProcess(command, 0, "worker ok", "")
    monkeypatch.setattr(subprocess, "run", fake_run)

    output = tmp_path / "out/cloud.ply"
    report = run_3drecon_cloud(bundle, repo, output)
    assert report["point_count"] == 2
    assert report["backend"] == "3d-recon-da3-cloud"
    header, payload = output.read_bytes().split(b"end_header\n", 1)
    assert b"element vertex 2" in header
    vertices = np.frombuffer(payload, dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    assert vertices["z"].tolist() == [3.0, 6.0]
    assert vertices["green"].tolist() == [0, 255]


def test_rejects_missing_explicit_segment_cache(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "bundle.json").write_text(json.dumps({"keyframes": [{"id": "kf_0001"}]}))
    repo = _repo(tmp_path)
    with pytest.raises(FileNotFoundError):
        run_3drecon_cloud(bundle, repo, tmp_path / "out.ply", segments_path=tmp_path / "missing.npz")


def test_refuses_to_overwrite_output(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "bundle.json").write_text("{}")
    repo = _repo(tmp_path)
    output = tmp_path / "out.ply"
    output.write_text("keep")
    with pytest.raises(FileExistsError):
        run_3drecon_cloud(bundle, repo, output)


def test_rejects_segment_cache_from_another_capture(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "bundle.json").write_text(json.dumps({"keyframes": [{"id": "kf_0001"}]}))
    repo = _repo(tmp_path)
    cache = tmp_path / "stale_segments.npz"
    np.savez_compressed(cache, kf_9999=np.zeros((2, 2), dtype=np.int16))
    with pytest.raises(ValueError, match="does not match this capture"):
        run_3drecon_cloud(bundle, repo, tmp_path / "out.ply", segments_path=cache)


def test_refuses_output_inside_source_bundle(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "bundle.json").write_text(json.dumps({"keyframes": [{"id": "kf_0001"}]}))
    repo = _repo(tmp_path)
    with pytest.raises(ValueError, match="outside the source capture"):
        run_3drecon_cloud(bundle, repo, bundle / "cloud.ply")
