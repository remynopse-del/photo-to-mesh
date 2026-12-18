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