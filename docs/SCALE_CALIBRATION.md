# Scale calibration

This module converts a reconstructed mesh from its declared input coordinate
unit into metres using one or more user-selected 3D point pairs and a known
real-world distance.

## Why this is separate from reconstruction

Photogrammetry and feed-forward reconstruction can recover shape while leaving
absolute scale ambiguous. A known physical length supplies the missing scale.
The project must not label an asset dimensionally accurate until this step and
independent checks have been completed.

## Anchor format

The viewer or operator supplies two 3D points in the *unscaled model coordinate
system*. The user measures the corresponding physical distance. Example:

```json
{
  "anchors": [
    {
      "name": "overall height",
      "point_a": [0.0, 0.0, 0.0],
      "point_b": [0.0, 100.0, 0.0],
      "measured_distance": 250,
      "measured_unit": "mm"
    }
  ]
}
```

The `--input-unit` flag declares the unit of the source model coordinates.
The result is scaled into metres, which is the standard linear unit for glTF/GLB.
A JSON sidecar records the source, scale factor, anchor evidence, output bounds,
and limitations. STL/OBJ/PLY formats do not reliably carry unit metadata across
all consumers; retain the sidecar when using those formats.

## Multiple anchors and confidence

With multiple independent known lengths, the tool computes a median scale ratio
and rejects anchors whose ratio differs from the median by more than the
configured relative tolerance (default 3%). This catches inconsistent point
picks or measurements; it is not a statistical confidence interval and cannot
prove the surface is accurate.

## Run

```bash
python src/scale_calibration.py \
  --input data/jobs/scan/mesh.glb \
  --output data/jobs/scan/mesh_scaled.glb \
  --anchors data/jobs/scan/anchors.json \
  --input-unit cm
```

## Accuracy limits

- At least one measured physical distance is required to establish absolute scale.
- Multiple anchors improve consistency checking but are only as good as the
  point picks and physical measurements.
- Isotropic scaling assumes a uniform scale error; it does not repair
  perspective distortion, anisotropic deformation, camera calibration errors,
  or poor reconstruction.
- A scale-calibrated model can still have incorrect local geometry or invisible
  surfaces. Compare independent dimensions and inspect mesh quality separately.
