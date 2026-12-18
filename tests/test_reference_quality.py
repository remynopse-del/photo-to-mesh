import json

import pytest

from src.reference_quality import analyze_manifest


def write_manifest(tmp_path, frames):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"job_id": "test", "frames": frames}), encoding="utf-8")
    return path


def frame(timestamp, sharpness=20.0, selected=True, clip="clip_001"):
    return {
        "selected": selected,
        "timestamp_seconds": timestamp,
        "sharpness": sharpness,
        "clip_id": clip,
    }


def test_reports_counts_sharpness_and_gap(tmp_path):
    path = write_manifest(tmp_path, [frame(0), frame(1), frame(5, clip="clip_002")])
    report = analyze_manifest(path, min_selected_frames=2, max_timestamp_gap_seconds=2)
    assert report["selected_frame_count"] == 3
    assert report["source_count"] == 2
    assert report["sharpness"]["median"] == 20.0
    assert report["ready_for_reconstruction"] is True
    assert any("gap" in warning for warning in report["warnings"])


def test_supports_legacy_timestamp_field_and_counts_empty_sources(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({
        "job_id": "legacy",
        "sources": [{"clip_id": "clip_001"}, {"clip_id": "clip_002"}],
        "frames": [
            {"selected": True, "timestamp": 0.0, "sharpness": 10.0, "clip_id": "clip_001"},
            {"selected": True, "timestamp": 4.0, "sharpness": 12.0, "clip_id": "clip_001"},
        ],
    }), encoding="utf-8")
    report = analyze_manifest(path, min_selected_frames=2, max_timestamp_gap_seconds=2.0)
    assert report["source_count"] == 2
    assert report["timestamp_coverage"]["largest_gap_seconds"] == 4.0
    assert any("gap" in warning for warning in report["warnings"])


def test_ignores_rejected_frames(tmp_path):
    path = write_manifest(tmp_path, [frame(0), frame(1, selected=False)])
    report = analyze_manifest(path, min_selected_frames=1)
    assert report["selected_frame_count"] == 1
    assert report["ready_for_reconstruction"] is True


def test_flags_low_frame_count(tmp_path):
    path = write_manifest(tmp_path, [frame(0)])
    report = analyze_manifest(path, min_selected_frames=8)
    assert report["ready_for_reconstruction"] is False
    assert any("at least 8" in warning for warning in report["warnings"])


def test_flags_invalid_sharpness_metadata(tmp_path):
    path = write_manifest(tmp_path, [{"selected": True, "timestamp_seconds": 0}])
    report = analyze_manifest(path, min_selected_frames=1)
    assert report["ready_for_reconstruction"] is False
    assert report["warnings"]


@pytest.mark.parametrize("kwargs", [
    {"min_selected_frames": 0},
    {"max_timestamp_gap_seconds": 0},
    {"max_timestamp_gap_seconds": float("nan")},
    {"min_sharpness": -1},
])
def test_rejects_invalid_thresholds(tmp_path, kwargs):
    path = write_manifest(tmp_path, [frame(0)])
    with pytest.raises(ValueError):
        analyze_manifest(path, **kwargs)


def test_requires_frames_array(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text('{"frames": null}', encoding="utf-8")
    with pytest.raises(ValueError):
        analyze_manifest(path)
