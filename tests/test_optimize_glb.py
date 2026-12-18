import subprocess

import pytest

from src.optimize_glb import optimize_glb


def _glb(path):
    path.write_bytes(b"glTF" + (2).to_bytes(4, "little") + (20).to_bytes(4, "little") + b"12345678")
    return path


def test_uses_conservative_geometry_preserving_options(tmp_path, monkeypatch):
    source = _glb(tmp_path / "source.glb")
    calls = []

    def fake_run(command):
        calls.append(command)
        if command[1] == "optimize":
            output = command[3]
            _glb(__import__("pathlib").Path(output))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("src.optimize_glb._run", fake_run)
    output = tmp_path / "optimized.glb"
    report = optimize_glb(source, output)
    assert output.is_file()
    assert report["geometry_policy"] == "no_simplification_no_quantization_no_mesh_compression"
    assert "--simplify" in calls[0] and calls[0][calls[0].index("--simplify") + 1] == "false"
    assert calls[0][calls[0].index("--compress") + 1] == "false"
    assert calls[1][1] == "validate"


def test_webp_is_explicit_opt_in(tmp_path, monkeypatch):
    source = _glb(tmp_path / "source.glb")
    def fake_run(command):
        if command[1] == "optimize":
            _glb(__import__("pathlib").Path(command[3]))
        return subprocess.CompletedProcess(command, 0, "", "")
    monkeypatch.setattr("src.optimize_glb._run", fake_run)
    report = optimize_glb(source, tmp_path / "webp.glb", webp=True)
    assert report["texture_mode"] == "webp_lossy"


def test_refuses_overwrite_and_same_path(tmp_path):
    source = _glb(tmp_path / "source.glb")
    with pytest.raises(ValueError, match="different"):
        optimize_glb(source, source)
    existing = _glb(tmp_path / "existing.glb")
    with pytest.raises(FileExistsError):
        optimize_glb(source, existing)


def test_rejects_non_glb_inputs(tmp_path):
    source = tmp_path / "source.obj"
    source.write_text("mesh")
    with pytest.raises(ValueError, match=".glb"):
        optimize_glb(source, tmp_path / "out.glb")


def test_missing_cli_is_clear_error(tmp_path, monkeypatch):
    source = _glb(tmp_path / "source.glb")
    def missing(command):
        raise RuntimeError("Required executable not found")
    monkeypatch.setattr("src.optimize_glb._run", missing)
    with pytest.raises(RuntimeError, match="not found"):
        optimize_glb(source, tmp_path / "out.glb")
