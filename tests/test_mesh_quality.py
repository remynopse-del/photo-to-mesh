import numpy as np
import pytest
import trimesh

from src.mesh_quality import analyze_mesh


def test_reports_watertight_box(tmp_path):
    asset = tmp_path / "box.glb"
    trimesh.creation.box().export(asset)
    report = analyze_mesh(asset, require_watertight=True)
    assert report["status"] == "passed_checks"
    assert report["geometry_count"] == 1
    assert report["geometries"][0]["watertight"] is True
    assert report["geometries"][0]["volume"] == pytest.approx(1.0)


def test_open_mesh_is_not_automatically_a_failure(tmp_path):
    asset = tmp_path / "plane.ply"
    trimesh.creation.box().as_open3d if False else None
    mesh = trimesh.creation.box()
    mesh.update_faces(np.arange(len(mesh.faces) - 2))
    mesh.export(asset)
    report = analyze_mesh(asset)
    assert report["status"] == "passed_checks"
    assert report["geometries"][0]["watertight"] is False
    assert report["geometries"][0]["volume"] is None


def test_require_watertight_adds_warning(tmp_path):
    asset = tmp_path / "plane.stl"
    mesh = trimesh.creation.box()
    mesh.update_faces(np.arange(len(mesh.faces) - 1))
    mesh.export(asset)
    report = analyze_mesh(asset, require_watertight=True)
    assert report["status"] == "review_required"
    assert any("not watertight" in warning for warning in report["warnings"])


def test_detects_duplicate_faces(tmp_path):
    asset = tmp_path / "duplicate.ply"
    mesh = trimesh.creation.box()
    mesh.faces = np.vstack([mesh.faces, mesh.faces[0]])
    mesh.export(asset)
    report = analyze_mesh(asset)
    assert report["geometries"][0]["duplicate_face_count"] >= 1


def test_rejects_missing_or_empty_asset(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze_mesh(tmp_path / "missing.glb")
    empty = tmp_path / "empty.obj"
    empty.write_text("")
    with pytest.raises((ValueError, Exception)):
        analyze_mesh(empty)
