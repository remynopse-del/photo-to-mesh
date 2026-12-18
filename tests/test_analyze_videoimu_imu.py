import pytest
from src.analyze_videoimu_imu import analyze_imu_report


def _report(n=64):
    return {
        "imu_info": {"sample_frequency_hz": 100.0},
        "imu_samples": [
            {"time_ns": 1_000_000_000 + i * 10_000_000,
             "gyro": [0.01 * (i % 3), -0.02, 0.03],
             "accel": [0.1, 0.2, 9.7],
             "gyro_accuracy": 3, "accel_accuracy": 3}
            for i in range(n)
        ],
    }


def test_reports_rate_vector_statistics_and_allan_deviation():
    result = analyze_imu_report(_report())
    assert result["timestamp_cadence"]["measured_rate_hz"] == pytest.approx(100)
    assert result["timestamp_cadence"]["uniform_sampling"] is True
    assert result["gyro"]["accuracy_counts"]["3"] == 64
    assert result["allan_deviation"]["gyro"]
    assert "world-frame" in result["limitations"][0]


def test_detects_timestamp_gap_and_disables_allan():
    report = _report()
    report["imu_samples"][20]["time_ns"] += 100_000_000
    for item in report["imu_samples"][20:]:
        item["time_ns"] += 100_000_000
    result = analyze_imu_report(report)
    assert result["timestamp_cadence"]["gap_count"] == 1
    assert result["allan_deviation"]["gyro"] == []
    assert "imu_timestamp_gaps_detected" in result["warnings"]


def test_flags_advertised_rate_mismatch_and_low_accuracy():
    report = _report()
    report["imu_info"]["sample_frequency_hz"] = 200
    report["imu_samples"][5]["gyro_accuracy"] = 1
    result = analyze_imu_report(report)
    assert any("differs_from_advertised" in x for x in result["warnings"])
    assert any("low_or_unreliable" in x for x in result["warnings"])


def test_rejects_nonmonotonic_timestamp():
    report = _report()
    report["imu_samples"][3]["time_ns"] = report["imu_samples"][2]["time_ns"]
    with pytest.raises(ValueError, match="strictly increasing"):
        analyze_imu_report(report)


def test_rejects_nonfinite_vector():
    report = _report()
    report["imu_samples"][2]["gyro"][1] = float("nan")
    with pytest.raises(ValueError, match="finite 3-vectors"):
        analyze_imu_report(report)


def test_rejects_invalid_accuracy_enum():
    report = _report()
    report["imu_samples"][0]["accel_accuracy"] = 9
    with pytest.raises(ValueError, match="enum"):
        analyze_imu_report(report)


def test_rejects_invalid_thresholds():
    with pytest.raises(ValueError, match="gap_factor"):
        analyze_imu_report(_report(), gap_factor=1)
