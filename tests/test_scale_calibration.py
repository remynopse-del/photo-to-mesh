import json

import pytest

from src.scale_calibration import calculate_scale, scale_asset


def anchor(a, b, distance, unit="m", name="length"):
    return {"name": name, "point_a": a, "point_b": b,
            "measured_distance": distance, "measured_unit": unit}


def test_one_anchor_converts_input_units_to_metres():
    result = calculate_scale(
        [anchor([0, 0, 0], [100, 0, 0], 250, "mm")],
        input_unit="cm",
    )
    assert result["scale_factor"] == pytest.approx(0.25)
    assert result["output_unit"] == "m"
    assert result["anchor_count"] == 1


def test_multiple_anchors_use_median_and_check_consistency():
    result = calculate_scale(
        [
            anchor([0, 0, 0], [1, 0, 0], 2, "m", "height"),
            anchor([0, 0, 0], [0, 1, 0], 200, "cm", "width"),
            anchor([0, 0, 0], [0, 0, 1], 2.01, "m", "depth"),
        ],
        input_unit="m",
        consistency_tolerance=0.02,
    )
    assert result["scale_factor"] == pytest.approx(2.0)
    assert result["max_relative_deviation"] < 0.01


def test_rejects_inconsistent_anchors():
    with pytest.raises(ValueError, match="disagree"):
        calculate_scale(
            [anchor([0, 0, 0], [1, 0, 0], 1, "m"),
             anchor([0, 0, 0], [0, 1, 0], 2, "m")],
            input_unit="m",
        )


@pytest.mark.parametrize("bad", [
    {"point_a": [0, 0], "point_b": [1, 0, 0], "measured_distance": 1, "measured_unit": "m"},
    {"point_a": [0, 0, 0], "point_b": [0, 0, 0], "measured_distance": 1, "measured_unit": "m"},
    {"point_a": [0, 0, 0], "point_b": [1, 0, 0], "measured_distance": 0, "measured_unit": "m"},
    {"point_a": [0, 0, 0], "point_b": [1, 0, 0], "measured_distance": 1, "measured_unit": "inch"},
])
def test_rejects_invalid_anchor(bad):
    with pytest.raises(ValueError):
        calculate_scale([bad], input_unit="m")


def test_rejects_invalid_units_and_tolerance():
    with pytest.raises(ValueError, match="input_unit"):
        calculate_scale([anchor([0, 0, 0], [1, 0, 0], 1)], input_unit="inch")
    with pytest.raises(ValueError, match="tolerance"):
        calculate_scale([anchor([0, 0, 0], [1, 0, 0], 1)], input_unit="m", consistency_tolerance=0.5)


def test_scale_asset_writes_mesh_and_audit_sidecar(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    source = tmp_path / "cube.glb"
    target = tmp_path / "scaled.glb"
    trimesh.creation.box(extents=[100, 100, 100]).export(source)
    calibration = calculate_scale(
        [anchor([0, 0, 0], [100, 0, 0], 0.25, "m")],
        input_unit="m",
    )
    report = scale_asset(source, target, calibration)
    assert target.is_file() and target.stat().st_size > 0
    assert report["coordinate_unit"] == "m"
    assert report["bounds_metres"][0][0] == pytest.approx(-0.125)
    sidecar = json.loads((tmp_path / "scaled.glb.scale.json").read_text())
    assert sidecar["scale"]["anchor_count"] == 1


def test_scale_asset_refuses_input_overwrite(tmp_path):
    source = tmp_path / "mesh.obj"
    source.write_text("mesh")
    with pytest.raises(ValueError, match="different"):
        scale_asset(source, source, {"scale_factor": 1})


def test_scale_asset_refuses_existing_output_and_sidecar(tmp_path):
    source = tmp_path / "source.obj"
    source.write_text("v 0 0 0\\nf 1 1 1\\n")
    output = tmp_path / "output.obj"
    output.write_text("preserve")
    with pytest.raises(FileExistsError, match="overwrite"):
        scale_asset(source, output, {"scale_factor": 1.0})


@pytest.mark.parametrize("factor", [0, -1, float("nan"), float("inf")])
def test_scale_asset_rejects_invalid_factor(tmp_path, factor):
    source = tmp_path / "source.obj"
    source.write_text("v 0 0 0\\nf 1 1 1\\n")
    with pytest.raises(ValueError, match="scale_factor"):
        scale_asset(source, tmp_path / "output.obj", {"scale_factor": factor})
