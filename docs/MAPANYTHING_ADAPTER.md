# MapAnything COLMAP-to-GLB adapter

MapAnything is an optional GPU post-processing stage, not an Android dependency.
It consumes a COLMAP sparse reconstruction plus the corresponding source images
and produces a dense geometry GLB.

The adapter normalizes COLMAP's common `sparse/0` layout into the flat
`images/` + `sparse/` layout expected by MapAnything's upstream demo. It copies
inputs into a temporary staging folder and never edits the original scan.

## Requirements

- A separately installed MapAnything checkout with its dependencies installed.
- A GPU-capable Python environment with the MapAnything package and weights.
- A completed VGGT or COLMAP scene with `cameras`, `images`, and `points3D`
  model files.
- Use the Apache checkpoint by default. The upstream research checkpoint is
  CC-BY-NC 4.0; the Apache checkpoint is a distinct model release.

## Run

```bash
python src/run_mapanything.py \
  --images data/jobs/chair/reconstruction_input/images \
  --scene data/jobs/chair/scene \
  --mapanything-repo /opt/map-anything \
  --output data/jobs/chair/mapanything_glb \
  --python /opt/map-anything/.venv/bin/python
```

The expected output is
`<output-directory-name>_mapanything_colmap_output.glb` inside the output
directory. The adapter fails if the upstream process fails or the GLB is absent
or empty.

## Accuracy caveats

MapAnything's COLMAP demo marks COLMAP poses as non-metric scale. Its inferred
dense output is useful for a dense visual reconstruction, but this adapter does
not claim measured dimensions or certified metric scale. Calibrate against a
known reference length and validate geometry before using dimensions for
manufacturing, surveying, or other precision work. Single-view and occluded
surfaces remain inherently underconstrained.
