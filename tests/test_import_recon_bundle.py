import json
import pytest

from src.import_recon_bundle import import_recon_bundle


def _bundle(tmp_path, *, tracking=None, frame=None):
    root = tmp_path / "capture"
    (root / "images").mkdir(parents=True)
    (root / "depth").mkdir()
    (root / "images/kf_0000.jpg").write_bytes(b"image-0")
    (root / "images/kf_0001.jpg").write_bytes(b"image-1")
    (root / "depth/kf_0000.png").write_bytes(b"depth-0")
    identity = {"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 0]}
    bundle = {
        "schema_version": 1,
        "session_id": "session-123",
        "device": {"model": "Android test", "os": "Android 13"},
        "capture_mode": "arcore_depth",
        "depth_self_test": "passed",
        "depth_frame_count": 1,
        "gravity": [0, -1, 0],
        "frame": frame or {"handedness": "right", "up_axis": "y_up", "camera_forward": "-z"},
        "reference_measurements": [{"type": "vio_scale", "measured_value_m": 1.0}],
        "keyframes": [
            {"id": "kf_0000", "image": "images/kf_0000.jpg", "depth": "depth/kf_0000.png",
             "timestamp_ns": 1000000000, "pose": identity,
             "intrinsics": {"fx": 500, "fy": 500, "cx": 320, "cy": 240, "width": 640, "height": 480},
             "tracking_state": "normal", "blur_score": 120, "exposure_clip_ratio": 0.01},
            {"id": "kf_0001", "image": "images/kf_0001.jpg", "depth": None,
             "timestamp_ns": 2000000000, "pose": identity,
             "intrinsics": {"fx": 500, "fy": 500, "cx": 320, "cy": 240, "width": 640, "height": 480},
             "tracking_state": tracking or "normal", "blur_score": 80, "exposure_clip_ratio": 0.02},
        ],
    }
    (root / "bundle.json").write_text(json.dumps(bundle))
    return root


def test_imports_images_depth_and_sensor_metadata(tmp_path):
    source = _bundle(tmp_path)
    result = import_recon_bundle(source, tmp_path / "job")
    assert result["sources"][0]["selected_count"] == 2
    assert (tmp_path / "job/frames/frame_00000.jpg").read_bytes() == b"image-0"
    assert (tmp_path / "job/depth/depth_00000.png").read_bytes() == b"depth-0"
    frame = result["frames"][0]
    assert frame["timestamp_ns"] == 1000000000
    assert frame["sensor_metadata"]["intrinsics"]["fx"] == 500
    assert frame["sensor_metadata"]["pose_world_from_camera"]["R"][0][0] == 1


def test_relocalization_starts_a_new_coordinate_segment(tmp_path):
    source = _bundle(tmp_path, tracking="relocalizing")
    data = json.loads((source / "bundle.json").read_text())
    data["keyframes"].append({
        "id": "kf_0002", "image": "images/kf_0000.jpg", "depth": None,
        "timestamp_ns": 3000000000,
        "pose": {"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [4, 0, 0]},
        "intrinsics": {"fx": 500, "fy": 500, "cx": 320, "cy": 240, "width": 640, "height": 480},
        "tracking_state": "normal", "blur_score": 90, "exposure_clip_ratio": 0.02,
    })
    # Use a distinct image path for the third keyframe.
    (source / "images/kf_0002.jpg").write_bytes(b"image-2")
    data["keyframes"][2]["image"] = "images/kf_0002.jpg"
    (source / "bundle.json").write_text(json.dumps(data))
    result = import_recon_bundle(source, tmp_path / "job")
    assert result["frames"][0]["selected"] is True
    assert result["frames"][1]["selected"] is False
    assert result["frames"][1]["rejection_reason"] == "tracking_relocalizing"
    assert result["frames"][2]["selected"] is True
    assert result["frames"][0]["sensor_metadata"]["coordinate_segment"] == 0
    assert result["frames"][2]["sensor_metadata"]["coordinate_segment"] == 1
    assert len(result["coordinate_segments"]) == 2


def test_limited_tracking_frames_are_preserved_but_not_promoted(tmp_path):
    source = _bundle(tmp_path, tracking="limited")
    result = import_recon_bundle(source, tmp_path / "job")
    assert result["frames"][1]["selected"] is False
    assert result["frames"][1]["rejection_reason"] == "tracking_limited"


def test_rejects_mirrored_pose(tmp_path):
    source = _bundle(tmp_path)
    data = json.loads((source / "bundle.json").read_text())
    data["keyframes"][0]["pose"]["R"][0][0] = -1
    (source / "bundle.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="determinant"):
        import_recon_bundle(source, tmp_path / "job")


def test_rejects_unknown_coordinate_convention(tmp_path):
    source = _bundle(tmp_path, frame={"handedness": "left", "up_axis": "y_up", "camera_forward": "-z"})
    with pytest.raises(ValueError, match="coordinate frame"):
        import_recon_bundle(source, tmp_path / "job")


def test_rejects_path_traversal(tmp_path):
    source = _bundle(tmp_path)
    data = json.loads((source / "bundle.json").read_text())
    data["keyframes"][0]["image"] = "../outside.jpg"
    (source / "bundle.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="escapes"):
        import_recon_bundle(source, tmp_path / "job")


def test_rejects_non_monotonic_timestamps(tmp_path):
    source = _bundle(tmp_path)
    data = json.loads((source / "bundle.json").read_text())
    data["keyframes"][1]["timestamp_ns"] = data["keyframes"][0]["timestamp_ns"]
    (source / "bundle.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="strictly increasing"):
        import_recon_bundle(source, tmp_path / "job")


def test_refuses_nonempty_job_folder(tmp_path):
    source = _bundle(tmp_path)
    target = tmp_path / "job"
    target.mkdir()
    (target / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        import_recon_bundle(source, target)
    assert (target / "keep.txt").read_text() == "keep"


def test_imports_optional_depth_confidence_map(tmp_path):
    source = _bundle(tmp_path)
    (source / "depth/confidence_0000.png").write_bytes(b"confidence")
    data = json.loads((source / "bundle.json").read_text())
    data["keyframes"][0]["depth_confidence"] = "depth/confidence_0000.png"
    (source / "bundle.json").write_text(json.dumps(data))
    result = import_recon_bundle(source, tmp_path / "job-confidence")
    frame = result["frames"][0]
    assert frame["depth_confidence_path"] == "confidence/confidence_00000.png"
    assert (tmp_path / "job-confidence/confidence/confidence_00000.png").read_bytes() == b"confidence"


def test_rejects_confidence_without_depth(tmp_path):
    source = _bundle(tmp_path)
    (source / "depth/confidence_0001.png").write_bytes(b"confidence")
    data = json.loads((source / "bundle.json").read_text())
    data["keyframes"][1]["depth_confidence"] = "depth/confidence_0001.png"
    (source / "bundle.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="without a depth map"):
        import_recon_bundle(source, tmp_path / "job-bad-confidence")
