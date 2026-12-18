import json

import numpy as np
import pytest

o3d = pytest.importorskip("open3d")

from src.pointcloud_alignment import align_point_clouds, _validate_transform


def write_cloud(path, points):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
    assert o3d.io.write_point_cloud(str(path), cloud)


def test_aligns_small_known_translation_and_writes_report(tmp_path):
    rng = np.random.default_rng(42)
    target_points = rng.normal(size=(500, 3)) * 0.1
    source_points = target_points + np.array([0.01, -0.005, 0.002])
    source = tmp_path / "source.ply"
    target = tmp_path / "target.ply"
    output = tmp_path / "aligned.ply"
    write_cloud(source, source_points)
    write_cloud(target, target_points)
    initial = np.eye(4)
    initial[:3, 3] = [-0.01, 0.005, -0.002]
    report = align_point_clouds(
        source, target, output, initial_transform=initial,
        max_correspondence_distance=0.05, min_fitness=0.9,
    )
    assert output.is_file()
    assert report["final_fitness"] > 0.99
    assert report["final_inlier_rmse"] < 1e-5
    sidecar = json.loads((tmp_path / "aligned.ply.alignment.json").read_text())
    assert sidecar["method"] == "point_to_point_icp"


@pytest.mark.parametrize("matrix", [
    np.eye(3).tolist(),
    (np.eye(4) * np.nan).tolist(),
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1]],
    [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
])
def test_rejects_invalid_initial_transform(matrix):
    with pytest.raises(ValueError):
        _validate_transform(matrix)


def test_refuses_overwrite_and_bad_parameters(tmp_path):
    cloud = tmp_path / "cloud.ply"
    write_cloud(cloud, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    with pytest.raises(ValueError, match="different"):
        align_point_clouds(cloud, cloud, tmp_path / "out.ply")
    target = tmp_path / "target.ply"
    write_cloud(target, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    with pytest.raises(ValueError, match="max_correspondence_distance"):
        align_point_clouds(cloud, target, tmp_path / "out.ply",
                           max_correspondence_distance=0)
