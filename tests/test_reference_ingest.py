from pathlib import Path

import pytest

from src.reference_ingest import _hamming_hex, ingest_references


def test_hamming_hex_counts_changed_bits():
    assert _hamming_hex("00", "00") == 0
    assert _hamming_hex("00", "01") == 1
    assert _hamming_hex("0f", "f0") == 8


def test_requires_at_least_one_video(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        ingest_references([], tmp_path / "job")


def test_refuses_nonempty_job_directory(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    (job / "keep.txt").write_text("do not overwrite")
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")
    with pytest.raises(FileExistsError, match="not empty"):
        ingest_references([source], job)


def test_validates_sampling_parameters(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        ingest_references(["unused.mp4"], tmp_path / "job", fps=0)


def test_rejects_missing_source_before_creating_job(tmp_path):
    job = tmp_path / "job"
    with pytest.raises(FileNotFoundError):
        ingest_references([tmp_path / "missing.mp4"], job)
    assert not job.exists()


def test_ingests_multiple_clips_into_unique_timestamped_frames(tmp_path, monkeypatch):
    import src.reference_ingest as ingest

    first = tmp_path / "front.mp4"
    second = tmp_path / "back.mp4"
    first.write_bytes(b"source one")
    second.write_bytes(b"source two")
    sampled = {}
    for clip, count in (("clip_001", 3), ("clip_002", 2)):
        folder = tmp_path / clip
        folder.mkdir()
        sampled[clip] = []
        for index in range(count):
            frame = folder / f"sample_{index:06d}.jpg"
            frame.write_bytes(f"{clip}-{index}".encode())
            sampled[clip].append(frame)

    monkeypatch.setattr(ingest, "_extract_sampled",
                        lambda video, output_dir, fps: sampled[output_dir.name])
    monkeypatch.setattr(ingest, "_probe_start_time", lambda video: 5.0)
    monkeypatch.setattr(ingest, "_sharpness",
                        lambda path: {"sample_000000.jpg": 1.0,
                                      "sample_000001.jpg": 9.0,
                                      "sample_000002.jpg": 3.0}[path.name])
    monkeypatch.setattr(ingest, "_dhash",
                        lambda path: f"{int(path.parent.name[-1]) * 100 + int(path.stem[-1]) + 1:016x}")

    job = tmp_path / "jobs" / "scan_01"
    result = ingest_references([first, second], job, fps=2, window=2,
                               duplicate_distance=0)

    selected = [frame for frame in result["frames"] if frame["selected"]]
    assert len(result["sources"]) == 2
    assert [frame["frame_index"] for frame in selected[:2]] == [1, 2]
    assert selected[0]["timestamp_seconds"] == 5.5
    assert all((job / frame["output_path"]).is_file() for frame in selected)
    assert len({frame["output_path"] for frame in selected}) == len(selected)
    assert (job / "manifest.json").is_file()


def test_manifest_records_perceptual_duplicates(tmp_path, monkeypatch):
    import src.reference_ingest as ingest

    source = tmp_path / "same.mp4"
    source.write_bytes(b"video")
    sample_dir = tmp_path / "clip_001"
    sample_dir.mkdir()
    frames = []
    for index in range(2):
        frame = sample_dir / f"sample_{index:06d}.jpg"
        frame.write_bytes(b"frame")
        frames.append(frame)

    monkeypatch.setattr(ingest, "_extract_sampled", lambda *args: frames)
    monkeypatch.setattr(ingest, "_probe_start_time", lambda video: 0.0)
    monkeypatch.setattr(ingest, "_sharpness", lambda path: 10.0)
    monkeypatch.setattr(ingest, "_dhash", lambda path: "0000000000000000")

    result = ingest_references([source], tmp_path / "job", fps=1, window=1,
                               duplicate_distance=0)
    assert sum(frame["selected"] for frame in result["frames"]) == 1
    rejected = [frame for frame in result["frames"] if not frame["selected"]]
    assert rejected[0]["rejection_reason"] == "perceptual_duplicate"


def test_hamming_hex_rejects_different_lengths():
    with pytest.raises(ValueError, match="equal-length"):
        _hamming_hex("00", "0000")


def test_rejects_non_finite_fps_and_invalid_duplicate_distance(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        ingest_references(["unused.mp4"], tmp_path / "nan", fps=float("nan"))
    with pytest.raises(ValueError, match="duplicate_distance"):
        ingest_references(["unused.mp4"], tmp_path / "distance", duplicate_distance=65)


def test_ingests_still_photos_without_video(tmp_path, monkeypatch):
    import src.reference_ingest as ingest

    photo = tmp_path / "front view.png"
    photo.write_bytes(b"photo")
    monkeypatch.setattr(ingest, "_sharpness", lambda path: 12.5)
    monkeypatch.setattr(ingest, "_dhash", lambda path: "0123456789abcdef")
    job = tmp_path / "jobs" / "photo_only"
    result = ingest_references([], job, photos=[photo])

    assert len(result["sources"]) == 1
    assert result["sources"][0]["source_type"] == "photo"
    frame = result["frames"][0]
    assert frame["selected"] is True
    assert frame["timestamp_seconds"] is None
    assert (job / frame["output_path"]).is_file()


def test_mixes_photo_and_video_frames_in_one_manifest(tmp_path, monkeypatch):
    import src.reference_ingest as ingest

    video = tmp_path / "turntable.mp4"
    photo = tmp_path / "detail.jpg"
    video.write_bytes(b"video")
    photo.write_bytes(b"photo")
    sampled_dir = tmp_path / "clip_001"
    sampled_dir.mkdir()
    sampled = sampled_dir / "sample_000000.jpg"
    sampled.write_bytes(b"frame")

    monkeypatch.setattr(ingest, "_extract_sampled", lambda *args: [sampled])
    monkeypatch.setattr(ingest, "_probe_start_time", lambda video: 0.0)
    monkeypatch.setattr(ingest, "_sharpness", lambda path: 10.0)
    hashes = iter(["0000000000000000", "ffffffffffffffff"])
    monkeypatch.setattr(ingest, "_dhash", lambda path: next(hashes))

    job = tmp_path / "jobs" / "mixed"
    result = ingest_references([video], job, photos=[photo])
    assert [source["source_type"] for source in result["sources"]] == ["video", "photo"]
    assert len([frame for frame in result["frames"] if frame["selected"]]) == 2
