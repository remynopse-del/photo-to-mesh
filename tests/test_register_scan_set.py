import json
from pathlib import Path

import numpy as np
import pytest

import src.register_scan_set as scan_set


def write_manifest(tmp_path, loop_closures=None):
    clouds = []
    for index in range(3):
        path = tmp_path / f"cloud_{index}.ply"
        path.write_text("placeholder")
        clouds.append(path.name)
    manifest = tmp_path / "scans.json"
    manifest.write_text(json.dumps({
        "clouds": clouds,
        "loop_closures": loop_closures or [],
    }), encoding="utf-8")
    return manifest


def test_scan_set_registers_chain_and_explicit_loop_closure(tmp_path, monkeypatch):
    manifest = write_manifest(tmp_path, [[0, 2]])
    calls = []

    def fake_register(source, target, output, **kwargs):
        calls.append((Path(source).name, Path(target).name))
        return {
            "final_fitness": 0.8,
            "final_inlier_rmse": 0.01,
            "source_to_target_transform": np.eye(4).tolist(),
            "status": "passed_thresholds_review_alignment",
            "report_file": str(output) + ".json",
        }

    def fake_optimize(graph_manifest, output, **kwargs):
        data = json.loads(Path(graph_manifest).read_text(encoding="utf-8"))
        assert [(edge["source"], edge["target"]) for edge in data["edges"]] == [(0, 1), (1, 2), (0, 2)]
        assert data["edges"][2]["uncertain"] is True
        return {"report_file": str(output) + ".posegraph.json", "merged_point_count_after_voxel_downsample": 123}

    monkeypatch.setattr(scan_set, "register_globally", fake_register)
    monkeypatch.setattr(scan_set, "optimize_pose_graph", fake_optimize)
    output = tmp_path / "merged.ply"
    result = scan_set.register_scan_set(manifest, output)
    assert len(calls) == 3
    assert result["status"] == "review_required"
    assert result["merged_point_count"] == 123
    assert (tmp_path / "merged.ply.scan-set.json").is_file()


def test_scan_set_stops_on_weak_pair_and_keeps_pairwise_folder(tmp_path, monkeypatch):
    manifest = write_manifest(tmp_path)

    def weak_register(*args, **kwargs):
        return {"final_fitness": 0.01, "source_to_target_transform": np.eye(4).tolist()}

    monkeypatch.setattr(scan_set, "register_globally", weak_register)
    with pytest.raises(RuntimeError, match="overlap threshold"):
        scan_set.register_scan_set(manifest, tmp_path / "merged.ply", min_fitness=0.2)
    assert (tmp_path / "merged.ply.pairwise").is_dir()


@pytest.mark.parametrize("loops", [[[0, 1]], [[0, 0]], [[0, 3]], [["0", 2]]])
def test_scan_set_rejects_invalid_loop_closures(tmp_path, loops):
    manifest = write_manifest(tmp_path, loops)
    with pytest.raises(ValueError):
        scan_set._load_scan_manifest(manifest)
