# Unified asset validation report

The project now has a read-only report combining three independent evidence sources:

1. Capture manifest quality: selected frame count, sharpness and timestamp coverage.
2. Optional scale-calibration sidecar: metre units, calibration anchor count, scale factor and calibrated bounds.
3. Mesh integrity: topology, bounds, winding, degenerate/duplicate faces and optional watertightness.

Run after reconstruction and calibration:

    python src/asset_validation_report.py --manifest data/jobs/chair/manifest.json --asset data/jobs/chair/chair_scaled.glb --scale-report data/jobs/chair/chair_scaled.glb.scale.json --min-frames 12 --max-gap 2.0 --output data/jobs/chair/validation.json

Without a valid scale sidecar the report remains review_required. With all checks present it may say ready_for_human_review, not accurate or certified. Human inspection and independent measurements remain mandatory. The report never modifies the input asset.