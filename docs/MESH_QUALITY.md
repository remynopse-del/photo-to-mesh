# Mesh quality inspection

`src/mesh_quality.py` produces a non-destructive report for GLB, OBJ, STL, and
PLY assets. It checks finite vertices and bounds, watertightness, winding
consistency, connected components, degenerate triangles, duplicate faces,
surface area, extents, and volume when a closed consistently wound mesh makes
volume meaningful.

## Run

```bash
python src/mesh_quality.py data/jobs/scan/mesh_scaled.glb
python src/mesh_quality.py data/jobs/scan/part.stl --require-watertight \
  --output data/jobs/scan/part_quality.json
```

Open surfaces are not automatically considered defective: environmental scans
and many raw reconstructions are intentionally incomplete. Use
`--require-watertight` only when the intended output (for example, a
3D-printable solid) actually needs a closed surface.

The report is a geometry-integrity screen, not a geometric-accuracy certificate.
It cannot compare the model to the real object, detect missing hidden surfaces,
or prove scale. Pair it with measured calibration and independent dimensions.
