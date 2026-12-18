import json
import pytest

from src.prepare_reconstruction import prepare_reconstruction


def _make_manifest(tmp_path):
    job = tmp_path / "job"
    frames = job / "frames"
    frames.mkdir(parents=True)
    (frames / "a.jpg").write_bytes(b"a")
    (frames / "b.jpg").write_bytes(b"b")
    manifest = {
        "job_id": "job",
        "frames": [
            {"selected": True, "output_path": "frames/a.jpg", "clip_id": "clip_001",
             "source_name": "a.mp4", "frame_index": 4, "timestamp_seconds": 2.0},
            {"selected": False, "output_path": None, "clip_id": "clip_001"},
            {"selected": True, "output_path": "frames/b.jpg", "clip_id": "clip_002",
             "source_name": "b.mp4", "frame_index": 7, "timestamp_seconds": 3.5},
        ],
    }
    path = job / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_promotes_only_ingestion_selected_frames(tmp_path):
    manifest = _make_manifest(tmp_path)
    result = prepare_reconstruction(manifest, all_selected=True)
    target = manifest.parent / "reconstruction_input"
    assert result["image_count"] == 2
    assert (target / "images/image_00001.jpg").read_bytes() == b"a"
    assert (target / "images/image_00002.jpg").read_bytes() == b"b"
    metadata = json.loads((target / "reconstruction_input.json").read_text())
    assert metadata["images"][1]["timestamp_seconds"] == 3.5
    assert metadata["images"][1]["sensor_metadata"] is None


def test_rejects_attempt_to_promote_rejected_frame(tmp_path):
    manifest = _make_manifest(tmp_path)
    with pytest.raises(ValueError, match="was rejected"):
        prepare_reconstruction(manifest, include_indices=[1])


def test_requires_explicit_review_choice(tmp_path):
    manifest = _make_manifest(tmp_path)
    with pytest.raises(ValueError, match="Choose"):
        prepare_reconstruction(manifest)


def test_refuses_to_overwrite_existing_reconstruction_input(tmp_path):
    manifest = _make_manifest(tmp_path)
    target = manifest.parent / "reconstruction_input"
    target.mkdir()
    (target / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        prepare_reconstruction(manifest, all_selected=True)
    assert (target / "keep.txt").read_text() == "keep"


def test_blocks_manifest_path_traversal(tmp_path):
    manifest = _make_manifest(tmp_path)
    data = json.loads(manifest.read_text())
    data["frames"][0]["output_path"] = "../outside.jpg"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="outside the job"):
        prepare_reconstruction(manifest, all_selected=True)

def test_preserves_sensor_metadata_and_validates_depth_path(tmp_path):
    manifest = _make_manifest(tmp_path)
    data = json.loads(manifest.read_text())
    depth = manifest.parent / "frames/depth.png"
    depth.write_bytes(b"depth")
    data["frames"][0]["depth_path"] = "frames/depth.png"
    data["frames"][0]["timestamp_ns"] = 123456789
    data["frames"][0]["sensor_metadata"] = {"intrinsics": {"fx": 500}, "coordinate_segment": 2}
    manifest.write_text(json.dumps(data))
    result = prepare_reconstruction(manifest, all_selected=True)
    first = result["images"][0]
    assert first["depth_file"] == "frames/depth.png"
    assert first["timestamp_ns"] == 123456789
    assert first["sensor_metadata"]["intrinsics"]["fx"] == 500
    assert first["coordinate_segment"] == 2


def test_blocks_depth_path_traversal(tmp_path):
    manifest = _make_manifest(tmp_path)
    data = json.loads(manifest.read_text())
    data["frames"][0]["depth_path"] = "../outside.png"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="depth_path escapes"):
        prepare_reconstruction(manifest, all_selected=True)


def test_preserves_and_validates_depth_confidence_reference(tmp_path):
    manifest = _make_manifest(tmp_path)
    confidence = manifest.parent / "frames/confidence.png"
    confidence.write_bytes(b"confidence")
    data = json.loads(manifest.read_text())
    data["frames"][0]["depth_path"] = "frames/depth.png"
    (manifest.parent / "frames/depth.png").write_bytes(b"depth")
    data["frames"][0]["depth_confidence_path"] = "frames/confidence.png"
    manifest.write_text(json.dumps(data))
    result = prepare_reconstruction(manifest, all_selected=True)
    assert result["images"][0]["depth_confidence_file"] == "frames/confidence.png"


def test_blocks_depth_confidence_path_traversal(tmp_path):
    manifest = _make_manifest(tmp_path)
    data = json.loads(manifest.read_text())
    data["frames"][0]["depth_path"] = "frames/a.jpg"
    data["frames"][0]["depth_confidence_path"] = "../outside.png"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="depth_confidence_path escapes"):
        prepare_reconstruction(manifest, all_selected=True)
