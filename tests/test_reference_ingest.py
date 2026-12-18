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
    with pytest.raises(FileExistsError, match="not empty"):
        ingest_references(["unused.mp4"], job)


def test_validates_sampling_parameters(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        ingest_references(["unused.mp4"], tmp_path / "job", fps=0)


def test_rejects_missing_source_before_creating_job(tmp_path):
    job = tmp_path / "job"
    with pytest.raises(FileNotFoundError):
        ingest_references([tmp_path / "missing.mp4"], job)
    assert not job.exists()
