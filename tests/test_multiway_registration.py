import json

import numpy as np
import pytest

o3d = pytest.importorskip("open3d")

from src.multiway_registration import _initial_node_poses, _validate_manifest, optimize_pose_graph


def translation(x, y=0.0, z=0.0):
    matrix = np.eye(4)
    matrix[:3, 3] = [x, y, z]
    return matrix.tolist()


def write_cloud(path, points):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
    assert o3d.io.write_point_cloud(str(path), cloud)


def test_manifest_validation_and_connected_graph():
    data = {
        "clouds": ["a.ply", "b.ply", "c.ply"],
        "edges": [
            {"source": 0, "target": 1, "transformation": translation(1)},
            {"source": 1, "target": 2, "transformation": translation(1)},
        ],
    }
    clouds, edges = _validate_manifest(data)
    poses = _initial_node_poses(len(clouds), edges)
    assert np.allclose(poses[0], np.eye(4))
    assert np.allclose(poses[1], np.linalg.inv(np.asarray(translation(1))))
    assert np.allclose(poses[2], np.linalg.inv(np.asarray(translation(2))))


def test_rejects_disconnected_or_duplicate_edges():
    disconnected = {
        "clouds": ["a", "b", "c"],
        "edges": [{"source": 0, "target": 1, "transformation": translation(0)}],
    }
    clouds, edges = _validate_manifest(disconnected)
    with pytest.raises(ValueError, match="disconnected"):
        _initial_node_poses(len(clouds), edges)

    duplicate = {
        "clouds": ["a", "b"],
        "edges": [
            {"source": 0, "target": 1, "transformation": translation(0)},
            {"source": 1, "target": 0, "transformation": translation(0)},
        ],
    }
    with pytest.raises(ValueError, match="Duplicate"):
        _validate_manifest(duplicate)


def test_rejects_invalid_manifest_transform_and_edge_index():
    with pytest.raises(ValueError, match="outside"):
        _validate_manifest({"clouds": ["a", "b"], "edges": [
            {"source": 0, "target": 2, "transformation": np.eye(4).tolist()}
        ]})
    with pytest.raises(ValueError, match="finite 4x4"):
        _validate_manifest({"clouds": ["a", "b"], "edges": [
            {"source": 0, "target": 1, "transformation": [[1, 2], [3, 4]]}
        ]})


def test_optimizes_three_cloud_chain_and_writes_audit(tmp_path):
    rng = np.random.default_rng(8)
    base_points = rng.normal(size=(300, 3)) * 0.1
    paths = [tmp_path / f"cloud_{i}.ply" for i in range(3)]
    for index, path in enumerate(paths):
        write_cloud(path, base_points + np.array([index * 0.01, 0, 0]))
    manifest = tmp_path / "posegraph.json"
    manifest.write_text(json.dumps({
        "clouds": [path.name for path in paths],
        "edges": [
            {"source": 0, "target": 1, "transformation": translation(0.01)},
            {"source": 1, "target": 2, "transformation": translation(0.01)},
            {"source": 0, "target": 2, "transformation": translation(0.02), "uncertain": True},
        ],
    }))
    output = tmp_path / "merged.ply"
    report = optimize_pose_graph(
        manifest, output, voxel_size=0.001, max_correspondence_distance=0.03
    )
    assert output.is_file()
    assert report["clouds"][0]["optimized_pose_to_global"] == np.eye(4).tolist()
    assert report["merged_point_count_after_voxel_downsample"] > 0
    assert (tmp_path / "merged.ply.posegraph.json").is_file()


def test_refuses_overwrite_and_bad_settings(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "clouds": ["a.ply", "b.ply"],
        "edges": [{"source": 0, "target": 1, "transformation": translation(0)}],
    }))
    output = tmp_path / "merged.ply"
    output.write_text("existing")
    with pytest.raises(FileExistsError):
        optimize_pose_graph(manifest, output)
