import pytest
from src.associate_videoimu_frames import associate_frames


def _inputs():
    return (
        {"video_frames": [
            {"frame_number": 0, "time_ns": 1_000_000_000},
            {"frame_number": 1, "time_ns": 1_033_333_333},
            {"frame_number": 3, "time_ns": 1_100_000_000},
        ]},
        {"frames": [
            {"best_effort_timestamp_time": "0.000000"},
            {"best_effort_timestamp_time": "0.033333"},
            {"best_effort_timestamp_time": "0.066667"},
            {"best_effort_timestamp_time": "0.100000"},
        ]},
    )


def test_associates_by_encoded_frame_counter_and_audits_pts():
    metadata, probe = _inputs()
    report = associate_frames(metadata, probe, max_timing_residual_ms=1.0)
    assert [x["decoded_frame_index"] for x in report["associations"]] == [0, 1, 3]
    assert report["unmatched_decoded_frame_indices"] == [2]
    assert report["timing_check_passed"] is True
    assert report["association_method"].startswith("upstream_encoded_frame_counter")


def test_detects_pts_drift_after_constant_offset():
    metadata, probe = _inputs()
    probe["frames"][3]["best_effort_timestamp_time"] = "0.110000"
    report = associate_frames(metadata, probe, max_timing_residual_ms=2.0)
    assert report["timing_check_passed"] is False
    assert report["warnings"]


def test_rejects_duplicate_or_out_of_order_frame_numbers():
    metadata, probe = _inputs()
    metadata["video_frames"][1]["frame_number"] = 0
    with pytest.raises(ValueError, match="duplicate"):
        associate_frames(metadata, probe)


def test_rejects_out_of_range_frame_number():
    metadata, probe = _inputs()
    metadata["video_frames"][0]["frame_number"] = 4
    with pytest.raises(ValueError, match="outside decoded MP4 range"):
        associate_frames(metadata, probe)


def test_rejects_non_monotonic_mp4_pts():
    metadata, probe = _inputs()
    probe["frames"][2]["best_effort_timestamp_time"] = "0.020000"
    with pytest.raises(ValueError, match="strictly increasing"):
        associate_frames(metadata, probe)


def test_accepts_pkt_pts_fallback():
    metadata, probe = _inputs()
    for frame in probe["frames"]:
        frame["pkt_pts_time"] = frame.pop("best_effort_timestamp_time")
    assert associate_frames(metadata, probe)["timing_check_passed"] is True


def test_rejects_missing_pts():
    metadata, probe = _inputs()
    probe["frames"][1] = {"best_effort_timestamp_time": "N/A", "pkt_pts_time": "N/A"}
    with pytest.raises(ValueError, match="no usable presentation timestamp"):
        associate_frames(metadata, probe)
