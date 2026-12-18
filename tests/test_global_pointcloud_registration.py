import numpy as np
import pytest

o3d = pytest.importorskip("open3d")

from src.global_pointcloud_registration import register_globally


def write_cloud(path, points):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
    assert o3d.io.write_point_cloud(str(path), cloud)


def test_global_registration_refines_translated_clouds(tmp_path):
    rng = np.random.default_rng(12)
    points = rng.normal(size=(1200, 3)) * 0.15
    source = tmp_path / "source.ply"
    target = tmp_path / "target.ply"
    output = tmp_path / "aligned.ply"
    write_cloud(source, points)
    write_cloud(target, points + np.array([0.04, -0.02, 0.01]))
    report = register_globally(
        source, target, output, voxel_size=0.01,
        ransac_iterations=100000, min_fitness=0.5,
    )
    assert output.is_file()
    assert report["final_fitness"] > 0.5
    assert np.allclose(
        np.asarray(report["source_to_target_transform"])[:3, 3],
        [0.04, -0.02, 0.01], atol=0.02,
    )
    assert (tmp_path / "aligned.ply.global-registration.json").is_file()


def test_rejects_invalid_parameters_before_registration(tmp_path):
    source = tmp_path / "source.ply"
    target = tmp_path / "target.ply"
    write_cloud(source, np.random.default_rng(1).normal(size=(20, 3)))
    write_cloud(target, np.random.default_rng(2).normal(size=(20, 3)))
    with pytest.raises(ValueError, match="voxel_size"):
        register_globally(source, target, tmp_path / "out.ply", voxel_size=0)
    with pytest.raises(ValueError, match="confidence"):
        register_globally(source, target, tmp_path / "out.ply", confidence=1)
