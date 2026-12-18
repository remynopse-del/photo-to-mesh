import json
from pathlib import Path

import pytest

import src.run_nerfstudio_export as nerf


def test_nerfstudio_export_builds_cli_and_audit(tmp_path, monkeypatch):
    config = tmp_path / "config.yml"
    config.write_text("pipeline: {}")
    calls = []
    monkeypatch.setattr(nerf.shutil, "which", lambda _: "/usr/bin/ns-export")
    monkeypatch.setattr(nerf.subprocess, "run", lambda command, check: calls.append((command, check)) or (tmp_path / "out").mkdir(exist_ok=True))
    output = tmp_path / "out"
    output.mkdir()
    (output / "tsdf_mesh.ply").write_text("mesh")
    result = nerf.export_nerfstudio(config, output, method="tsdf")
    command, check = calls[0]
    assert command[1] == "tsdf"
    assert check is True
    assert result["output_kind"] == "mesh_candidate"
    assert json.loads((output / "export_report.json").read_text())["method"] == "tsdf"


def test_nerfstudio_rejects_invalid_method(tmp_path):
    config = tmp_path / "config.yml"
    config.write_text("pipeline: {}")
    with pytest.raises(ValueError, match="method"):
        nerf.export_nerfstudio(config, tmp_path / "out", method="bad")
