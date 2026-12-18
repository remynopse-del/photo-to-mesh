import json
import pytest
from src.asset_validation_report import _read_scale_report, build_asset_validation_report

def test_scale_report_requires_metre_units_and_valid_anchors(tmp_path):
    path = tmp_path / "scale.json"
    path.write_text(json.dumps({"coordinate_unit":"m","scale":{"anchor_count":2,"scale_factor":0.5,"max_relative_deviation":0.01},"bounds_metres":[[0,0,0],[1,1,1]]}))
    result = _read_scale_report(path)
    assert result["coordinate_unit"] == "m"
    assert result["anchor_count"] == 2

def test_scale_report_rejects_non_metre_coordinates(tmp_path):
    path = tmp_path / "scale.json"
    path.write_text(json.dumps({"coordinate_unit":"cm","scale":{"anchor_count":1},"bounds_metres":[[0,0,0],[1,1,1]]}))
    with pytest.raises(ValueError, match="metre"):
        _read_scale_report(path)

def test_report_stays_review_required_without_scale_sidecar(tmp_path, monkeypatch):
    import src.asset_validation_report as module
    monkeypatch.setattr(module, "analyze_manifest", lambda *a, **k: {"ready_for_reconstruction":True,"warnings":[]})
    monkeypatch.setattr(module, "analyze_mesh", lambda *a, **k: {"warnings":[],"status":"passed_checks"})
    result = build_asset_validation_report(tmp_path/"manifest.json", tmp_path/"mesh.glb")
    assert result["status"] == "review_required"
    assert result["checks"]["measured_scale_audit_present"] is False

def test_report_ready_for_human_review_needs_all_evidence(tmp_path, monkeypatch):
    import src.asset_validation_report as module
    monkeypatch.setattr(module, "analyze_manifest", lambda *a, **k: {"ready_for_reconstruction":True,"warnings":[]})
    monkeypatch.setattr(module, "analyze_mesh", lambda *a, **k: {"warnings":[],"status":"passed_checks"})
    scale = tmp_path / "scale.json"
    scale.write_text(json.dumps({"coordinate_unit":"m","scale":{"anchor_count":2,"scale_factor":1.0,"max_relative_deviation":0.0},"bounds_metres":[[0,0,0],[1,1,1]]}))
    result = build_asset_validation_report(tmp_path/"manifest.json", tmp_path/"mesh.glb", scale_report_path=scale)
    assert result["status"] == "ready_for_human_review"
    assert result["checks"]["measured_scale_audit_present"] is True