import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from src.import_strata_capture import import_strata_capture


def _image_bytes(size=(4, 3)):
    stream = io.BytesIO()
    Image.new("RGB", size, (120, 80, 40)).save(stream, format="JPEG")
    return stream.getvalue()


def _capture(root, version=2, *, tracking="tracking", depth=True):
    (root / "images").mkdir(parents=True)
    (root / "depth").mkdir()
    image = _image_bytes()
    (root / "images/000001.jpg").write_bytes(image)
    record = {
        "index": 1, "image": "images/000001.jpg", "timestampNs": 1_000_000_000,
        "intrinsics": {"fx": 3.0, "fy": 3.0, "cx": 2.0, "cy": 1.5, "width": 4, "height": 3},
        "sharpness": 25.0, "rotationDegrees": 90,
    }
    if version == 1:
        record.update({
            "pose": {"t": [1.0, 2.0, 3.0], "q": [0.0, 0.0, 0.0, 1.0]},
            "tracking": tracking,
        })
        if depth:
            depth_array = np.array([[1000, 1000, 0, 1000], [1000, 1000, 1000, 1000], [0, 1000, 1000, 1000]], dtype="<u2")
            (root / "depth/000001.d16").write_bytes(depth_array.tobytes())
            (root / "depth/000001.c8").write_bytes(bytes([255, 200, 0, 100] * 3))
            record["depth"] = {
                "file": "depth/000001.d16", "confidence": "depth/000001.c8", "width": 4, "height": 3
            }
    else:
        record["orientation"] = [0.0, 0.0, 0.0, 1.0]
    manifest = {
        "format": "strata3d-capture", "version": version, "id": "capture-1",
        "name": "test", "state": "complete", "frameCount": 1, "coverage": 0.8,
        "device": {"manufacturer": "test", "model": "phone"},
        "camera": {"imageWidth": 4, "imageHeight": 3, "intrinsicsSource": "camera2"},
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "frames.jsonl").write_text(json.dumps(record) + "\n")
    return root


def test_imports_v2_camera_x_capture_without_inventing_pose(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=2)
    result = import_strata_capture(source, tmp_path / "job")
    frame = result["frames"][0]
    assert frame["selected"] is True
    assert frame["sensor_metadata"]["device_orientation_to_world"] == [0.0, 0.0, 0.0, 1.0]
    assert "pose_world_from_camera" not in frame["sensor_metadata"]
    assert frame["sensor_metadata"]["rotation_degrees_clockwise"] == 90


def test_imports_v1_raw_depth_pose_and_confidence(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=1)
    result = import_strata_capture(source, tmp_path / "job")
    frame = result["frames"][0]
    assert frame["sensor_metadata"]["pose_world_from_camera"]["t"] == [1.0, 2.0, 3.0]
    assert frame["depth_path"] == "depth/depth_00001.png"
    assert frame["depth_confidence_path"] == "confidence/confidence_00001.png"
    with Image.open(tmp_path / "job/depth/depth_00001.png") as image:
        assert np.asarray(image).dtype == np.uint16
        assert int(np.asarray(image)[0, 0]) == 1000
    with Image.open(tmp_path / "job/confidence/confidence_00001.png") as image:
        assert np.asarray(image).dtype == np.uint8


def test_non_tracking_v1_frame_is_preserved_but_not_selected(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=1, tracking="paused")
    result = import_strata_capture(source, tmp_path / "job")
    assert result["frames"][0]["selected"] is False
    assert "tracking_not_active" in result["frames"][0]["rejection_reason"]


def test_imports_exported_zip_with_nested_capture_root(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=2)
    archive = tmp_path / "capture.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in source.rglob("*"):
            if path.is_file():
                zf.write(path, f"exported/{path.relative_to(source).as_posix()}")
    result = import_strata_capture(archive, tmp_path / "job")
    assert result["sources"][0]["capture_version"] == 2
    assert (tmp_path / "job/frames/frame_00001.jpg").is_file()


def test_skips_damaged_jsonl_line_and_reports_warning(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=2)
    with (source / "frames.jsonl").open("a") as stream:
        stream.write("{damaged json\n")
    result = import_strata_capture(source, tmp_path / "job")
    assert len(result["frames"]) == 1
    assert "skipped_damaged_frames_jsonl_line_2" in result["warnings"]
    assert "camera_poses_are_not_present_in_strata_v2_and_must_be_estimated_from_images" in result["warnings"]


def test_rejects_zip_slip_frame_path(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=2)
    data = json.loads((source / "frames.jsonl").read_text())
    data["image"] = "../outside.jpg"
    (source / "frames.jsonl").write_text(json.dumps(data) + "\n")
    with pytest.raises(ValueError, match="traversal"):
        import_strata_capture(source, tmp_path / "job")


def test_rejects_wrong_depth_byte_count(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=1)
    (source / "depth/000001.d16").write_bytes(b"bad")
    with pytest.raises(ValueError, match="byte count"):
        import_strata_capture(source, tmp_path / "job")


def test_rejects_invalid_quaternion(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=1)
    data = json.loads((source / "frames.jsonl").read_text())
    data["pose"]["q"] = [0, 0, 0, 0]
    (source / "frames.jsonl").write_text(json.dumps(data) + "\n")
    with pytest.raises(ValueError, match="zero length"):
        import_strata_capture(source, tmp_path / "job")


def test_min_sharpness_marks_frame_for_review(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=2)
    result = import_strata_capture(source, tmp_path / "job", min_sharpness=50)
    assert result["frames"][0]["selected"] is False
    assert "below_min_sharpness" in result["frames"][0]["rejection_reason"]


def test_refuses_nonempty_job_directory(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=2)
    target = tmp_path / "job"
    target.mkdir()
    (target / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        import_strata_capture(source, target)


def test_splits_v1_coordinate_segments_after_tracking_pause(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=1, tracking="tracking", depth=False)
    record = json.loads((source / "frames.jsonl").read_text())
    record["index"] = 2
    record["timestampNs"] = 2_000_000_000
    record["tracking"] = "paused"
    with (source / "frames.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    record["index"] = 3
    record["timestampNs"] = 3_000_000_000
    record["tracking"] = "tracking"
    with (source / "frames.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    result = import_strata_capture(source, tmp_path / "job")
    assert [f["sensor_metadata"]["coordinate_segment"] for f in result["frames"]] == [0, 0, 1]
    assert [f["selected"] for f in result["frames"]] == [True, False, True]


def test_v1_imported_depth_cloud_uses_confidence_filter(tmp_path):
    from src.fuse_recon_depth import fuse_recon_depth
    source = tmp_path / "capture"
    source.mkdir()
    _capture(source, version=1)
    manifest = import_strata_capture(source, tmp_path / "job")
    output = tmp_path / "cloud.ply"
    report = fuse_recon_depth(
        tmp_path / "job/manifest.json", output, stride=1, min_confidence=128
    )
    assert report["input_frame_count"] == 1
    assert report["confidence_filtered_frame_count"] == 1
    assert report["confidence_accepted_point_count"] == 5
    assert output.is_file()
