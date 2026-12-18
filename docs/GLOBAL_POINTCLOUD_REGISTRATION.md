# Global point-cloud registration

`src/global_pointcloud_registration.py` estimates a rigid source-to-target
transform without requiring a hand-supplied initial pose. It downsamples the
clouds, estimates normals and FPFH descriptors, finds a coarse alignment with
feature matching plus RANSAC, then refines it with point-to-point ICP.

## Run

```bash
python src/global_pointcloud_registration.py \
  --source scan_b.ply \
  --target scan_a.ply \
  --output scan_b_aligned.ply \
  --voxel-size 0.02
```

The JSON sidecar contains the final 4x4 source-to-target transformation and
global/refined fitness and RMSE. That transform can be copied into an edge in a
multiway pose-graph manifest.

## Limits

Global feature matching is a coarse initializer, not a guarantee. Repetitive
geometry, weak texture/shape features, sparse views, large occlusions, and
moving objects can defeat it. The final ICP step is local. Both stages estimate
rigid motion only and do not recover absolute scale. Review each pairwise result
before adding it to a multiway graph.

Open3D documents FPFH feature extraction and RANSAC as a global registration
method that can initialize tighter local registration:
[Global registration tutorial](https://www.open3d.org/docs/latest/tutorial/pipelines/global_registration.html).
