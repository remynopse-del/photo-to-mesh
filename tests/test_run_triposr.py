import pytest
from src.run_triposr import run_triposr

def test_triposr_rejects_incomplete_checkout(tmp_path):
    with pytest.raises(NotADirectoryError, match="TripoSR"):
        run_triposr(tmp_path / "repo", tmp_path / "image.png", tmp_path / "mesh.glb")

def test_triposr_rejects_unsupported_output_format(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "run.py").write_text("")
    (repo / "tsr").mkdir()
    image = tmp_path / "image.png"
    image.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="glb or .obj"):
        run_triposr(repo, image, tmp_path / "mesh.ply")

def test_triposr_invokes_upstream_cli_and_copies_expected_mesh(tmp_path, monkeypatch):
    import json
    import subprocess

    repo = tmp_path / "repo"
    (repo / "tsr").mkdir(parents=True)
    (repo / "run.py").write_text("# upstream entrypoint")
    image = tmp_path / "input.png"
    image.write_bytes(b"image")
    output = tmp_path / "out/model.glb"

    def fake_run(command, *, cwd, check):
        assert cwd == repo
        assert command[1] == str(repo / "run.py")
        assert command[2] == str(image)
        assert "--model-save-format" in command
        assert command[command.index("--model-save-format") + 1] == "glb"
        destination = tmp_path / "temporary-output/0/mesh.glb"
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"glb-data")
        output_dir = command[command.index("--output-dir") + 1]
        assert output_dir == str(destination.parents[1])
        # The real CLI writes output_dir/0/mesh.glb.
        (Path(output_dir) / "0").mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "0/mesh.glb").write_bytes(b"glb-data")

    from pathlib import Path
    monkeypatch.setattr(subprocess, "run", fake_run)
    report = run_triposr(repo, image, output)
    assert output.read_bytes() == b"glb-data"
    assert report["coordinate_scale"] == "normalized_model_space_not_metric"
    sidecar = json.loads((tmp_path / "out/model.glb.triposr.json").read_text())
    assert sidecar["backend"] == "TripoSR"
