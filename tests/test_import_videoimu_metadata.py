from types import SimpleNamespace as NS
import pytest
from src.import_videoimu_metadata import summarize_recording

def _proto():
    frame = NS(time_ns=1_000_000_000, frame_number=1, exposure_time_ns=8_000_000,
               frame_duration_ns=33_000_000, frame_readout_ns=1_000_000, iso=100,
               focal_length_mm=4.2, est_focal_length_pix=900.0, focus_distance_diopters=0.5,
               focus_locked=True, OIS_samples=[])
    imu = NS(time_ns=1_000_000_010, gyro=[0.1,0.2,0.3], gyro_drift=[0,0,0],
             accel=[0,0,9.8], accel_bias=[0,0,0], mag=[], gyro_accuracy=3,
             accel_accuracy=3, mag_accuracy=0)
    camera = NS(intrinsic_params=[900,900,640,360,0], distortion_params=[0,0,0,0,0],
                resolution=NS(width=1280,height=720), optical_image_stabilization=False,
                video_stabilization=False, distortion_correction=True, sensor_orientation=90,
                timestamp_source=1, focus_calibration=2)
    imu_meta = NS(gyro_info="gyro",gyro_resolution=0.01,accel_info="accel",
                  accel_resolution=0.01,sample_frequency=100,mag_info="",mag_resolution=0)
    return NS(camera_meta=camera,imu_meta=imu_meta,video_meta=[frame],imu=[imu])

def test_summarizes_real_schema_fields_and_sync():
    report=summarize_recording(_proto())
    assert report["summary"]["video_frame_count"] == 1
    assert report["summary"]["imu_sample_count"] == 1
    assert report["frame_imu_sync"][0]["within_tolerance"] is True
    assert report["camera"]["intrinsic_params_fx_fy_cx_cy_skew"][0] == 900

def test_rejects_non_monotonic_video_timestamps():
    p=_proto()
    p.video_meta.append(NS(**vars(p.video_meta[0])))
    with pytest.raises(ValueError, match="strictly increasing"):
        summarize_recording(p)

def test_rejects_bad_imu_vector():
    p=_proto()
    p.imu[0].gyro=[1,2]
    with pytest.raises(ValueError, match="gyro"):
        summarize_recording(p)

def test_flags_stabilization_risk():
    p=_proto()
    p.camera_meta.optical_image_stabilization=True
    assert any("optical_image_stabilization_enabled" in w for w in summarize_recording(p)["warnings"])
