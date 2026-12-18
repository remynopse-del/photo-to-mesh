# Multiway point-cloud registration

This stage combines multiple scans using Open3D pose-graph global optimization.
It consumes a set of pairwise source-to-target rigid transformations, builds a
connected graph, initializes node poses, optimizes the graph with
Levenberg-Marquardt, transforms all clouds into the reference frame, and writes
a merged point cloud plus an audit sidecar.

## Manifest format

Paths are relative to the manifest unless absolute. Every edge transformation
maps points from its `source` cloud coordinates into its `target` cloud
coordinates. Cloud zero anchors the global reference frame.

```json
{
  "clouds": ["scan_0.ply", "scan_1.ply", "scan_2.ply"],
  "edges": [
    {"source": 0, "target": 1, "transformation": [[1,0,0,0.01],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
    {"source": 1, "target": 2, "transformation": [[1,0,0,0.01],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
    {"source": 0, "target": 2, "transformation": [[1,0,0,0.02],[0,1,0,0],[0,0,1,0],[0,0,0,1]], "uncertain": true}
  ]
}
```

Adjacent/odometry edges default to certain; non-adjacent loop-closure edges
default to uncertain. Set `uncertain` explicitly when the capture graph differs
from sequential order. The graph must be connected. Duplicate and reversed
duplicate edges are rejected.

## Run

```bash
python src/multiway_registration.py \
  --manifest data/jobs/scan/posegraph.json \
  --output data/jobs/scan/merged.ply \
  --voxel-size 0.005 \
  --max-distance 0.02
```

The JSON sidecar records optimized poses, pairwise initial fitness/RMSE,
parameters, warnings, and limitations. The merged output is voxel-downsampled
to reduce duplicate density.

## Important

This implementation optimizes supplied constraints; it does not automatically
find pairwise matches. Use global registration (for example FPFH + RANSAC/FGR)
to initialize difficult pairs, then refine with ICP before adding their
transforms to the graph. Open3D documents loop-closure uncertainty and robust
pose-graph optimization; false loop closures can otherwise distort the result.

All scans must already share compatible units and scale. This tool does not
estimate scale, repair non-rigid deformation, or prove physical accuracy.
See the official
[Open3D multiway registration tutorial](https://www.open3d.org/docs/latest/tutorial/pipelines/multiway_registration.html)
and [global registration tutorial](https://www.open3d.org/docs/latest/tutorial/pipelines/global_registration.html).
