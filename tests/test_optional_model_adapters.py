import pytest

from src.run_sam3d_objects import run_sam3d_objects
from src.run_trellis2 import run_trellis2


def test_sam3d_requires_explicit_license_acknowledgment(tmp_path):
    with pytest.raises(ValueError, match="SAM License"):
        run_sam3d_objects(
            tmp_path / "repo", tmp_path / "config.yaml",
            tmp_path / "image.png", tmp_path / "mask.png",
            tmp_path / "output.ply",
        )


def test_trellis2_requires_upstream_checkout_before_loading_gpu_dependencies(tmp_path):
    with pytest.raises(NotADirectoryError, match="TRELLIS.2"):
        run_trellis2(
            tmp_path / "missing", tmp_path / "image.png",
            tmp_path / "output.glb",
        )
