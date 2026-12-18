import json

import numpy as np
import pytest
from PIL import Image

from src.fuse_recon_depth import fuse_recon_depth


def _job(tmp_path):
    job = tmp_path / "job"
    (job / "frames").mkdir(parents=True)
    (job / "depth").mkdir()
    rgb = np.array([
        [[255, 0, 0], [0, 255, 0]],
        [[0, 0, 255], [255, 255, 255]],
    ], dtype=np.uint8)
    depth = np.array([[1000, 1000], [1000, 0]], dtype=np.uint16)
    Image.fromarray(rgb).save(job / "frames/frame.jpg", quality=100)
    Image.fromarray(depth).save(job / "depth/depth.png")
    manifest = {
        "job_id": "job",
        "coordinate_frame": {"handedness": "right", "up_axis": "y_up", "camera_forward": "-z"},
        "frames": [{
            "selected": True,
            "output_path": "frames/frame.jpg",
            "depth_path": "depth/depth.png",
            "timestamp_ns": 1000000000,
            "sensor_metadata": {
                "pose_world_from_camera": {"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 0]},
                "intrinsics": {"fx": 1, "fy": 1, "cx": 0.5, "cy": 0.5, "width": 2, "height": 2},
            },
        }],
    }
    path = job / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_fuses_depth_into_metric_binary_ply(tmp_path):
    manifest = _job(tmp_path)
    output = tmp_path / "fused.ply"
    report = fuse_recon_depth(manifest, output, stride=1)
    assert report["coordinate_unit"] == "m"
    assert report["input_frame_count"] == 1
    assert report["output_point_count"] == 3
    raw = output.read_bytes()
    header, payload = raw.split(b"end_header\n", 1)
    assert b"format binary_little_endian 1.0" in header
    vertices = np.frombuffer(payload, dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    assert len(vertices) == 3
    assert np.allclose(vertices["z"], -1.0)


def test_voxel_size_reduces_duplicate_points(tmp_path):
    manifest = _job(tmp_path)
    data = json.loads(manifest.read_text())
    data["frames"].append(dict(data["frames"][0], timestamp_ns=2000000000))
    manifest.write_text(json.dumps(data))
    report = fuse_recon_depth(manifest, tmp_path / "voxel.ply", stride=1, voxel_size_m=0.01)
    assert report["raw_point_count"] == 6
    assert report["output_point_count"] == 3


def test_rejects_invalid_pose_determinant(tmp_path):
    manifest = _job(tmp_path)
    data = json.loads(manifest.read_text())
    data["frames"][0]["sensor_metadata"]["pose_world_from_camera"]["R"][0][0] = -1
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="determinant"):
        fuse_recon_depth(manifest, tmp_path / "bad.ply", stride=1)


def test_rejects_depth_path_traversal(tmp_path):
    manifest = _job(tmp_path)
    data = json.loads(manifest.read_text())
    data["frames"][0]["depth_path"] = "../outside.png"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="escapes"):
        fuse_recon_depth(manifest, tmp_path / "bad.ply", stride=1)


def test_rejects_non_ply_output(tmp_path):
    manifest = _job(tmp_path)
    with pytest.raises(ValueError, match="\.ply"):
        fuse_recon_depth(manifest, tmp_path / "out.obj")


def test_refuses_to_mix_relocalized_coordinate_segments(tmp_path):
    manifest = _job(tmp_path)
    data = json.loads(manifest.read_text())
    second = dict(data["frames"][0], timestamp_ns=2000000000)
    second["sensor_metadata"] = dict(second["sensor_metadata"], coordinate_segment=1)
    data["frames"][0]["sensor_metadata"]["coordinate_segment"] = 0
    data["frames"].append(second)
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="multiple ARCore coordinate segments"):
        fuse_recon_depth(manifest, tmp_path / "mixed.ply", stride=1)
    report = fuse_recon_depth(
        manifest, tmp_path / "segment-1.ply", stride=1, coordinate_segment=1
    )
    assert report["coordinate_segment"] == 1
    assert report["input_frame_count"] == 1


def test_failed_ply_write_leaves_no_partial_output(tmp_path, monkeypatch):
    manifest = _job(tmp_path)
    output = tmp_path / "partial.ply"

    def fail_write(*args, **kwargs):
        raise OSError("simulated disk failure")

    monkeypatch.setattr("src.fuse_recon_depth._write_binary_ply", fail_write)
    with pytest.raises(OSError, match="simulated disk failure"):
        fuse_recon_depth(manifest, output, stride=1)
    assert not output.exists()
    assert not list(tmp_path.glob("partial.ply.*.tmp"))


def test_confidence_map_filters_low_confidence_depth_pixels(tmp_path):
    manifest = _job(tmp_path)
    data = json.loads(manifest.read_text())
    confidence_dir = manifest.parent / "confidence"
    confidence_dir.mkdir()
    confidence = np.array([[255, 32], [128, 0]], dtype=np.uint8)
    Image.fromarray(confidence).save(confidence_dir / "confidence.png")
    data["frames"][0]["depth_confidence_path"] = "confidence/confidence.png"
    manifest.write_text(json.dumps(data))
    report = fuse_recon_depth(
        manifest, tmp_path / "confidence.ply", stride=1, min_confidence=128
    )
    assert report["output_point_count"] == 2
    assert report["confidence_filtered_frame_count"] == 1
    assert report["confidence_candidate_point_count"] == 3
    assert report["confidence_accepted_point_count"] == 2


def test_min_confidence_requires_confidence_map(tmp_path):
    manifest = _job(tmp_path)
    with pytest.raises(ValueError, match="no confidence map"):
        fuse_recon_depth(
            manifest, tmp_path / "no-confidence.ply", stride=1, min_confidence=1
        )


def test_rejects_confidence_shape_mismatch(tmp_path):
    manifest = _job(tmp_path)
    data = json.loads(manifest.read_text())
    confidence_dir = manifest.parent / "confidence"
    confidence_dir.mkdir()
    Image.fromarray(np.ones((1, 2), dtype=np.uint8) * 255).save(confidence_dir / "confidence.png")
    data["frames"][0]["depth_confidence_path"] = "confidence/confidence.png"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="match depth dimensions"):
        fuse_recon_depth(
            manifest, tmp_path / "bad-confidence.ply", stride=1, min_confidence=1
        )
