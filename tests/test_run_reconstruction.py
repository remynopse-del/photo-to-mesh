from pathlib import Path

import pytest

from src.run_reconstruction import build_backend_command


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
