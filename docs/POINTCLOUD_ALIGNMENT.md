# Point-cloud alignment

`src/pointcloud_alignment.py` refines a source point cloud against a target
using Open3D point-to-point ICP. It writes an aligned copy and a JSON sidecar
with the source-to-target rigid transform, initial/final overlap fitness and
inlier RMSE.

## Example

```bash
python src/pointcloud_alignment.py \
  --source scan_b.ply \
  --target scan_a.ply \
  --output scan_b_aligned.ply \
  --initial-transform scan_b_to_a.json \
  --max-distance 0.02 \
  --iterations 100
```

The optional initial-transform JSON may contain a raw 4x4 matrix or an object
with a `transform` member. It maps source coordinates into target coordinates.
If omitted, identity is used, which is appropriate only when the clouds already
roughly overlap.

## Interpreting results

- `fitness` is the fraction of source points with a correspondence inside the
  configured distance threshold; higher usually indicates more overlap.
- `inlier_rmse` is the root-mean-square residual for accepted correspondences;
  lower is better only when comparing runs with the same units and threshold.
- The default minimum fitness is a review threshold, not a universal quality
  criterion. Partial scans can have legitimately low overlap.

## Important limitations

ICP is local and can converge to the wrong alignment when the initial pose is
poor, geometry is repetitive, or overlap is small. It estimates rigid motion
only: no scale correction is performed. Calibrate scale separately with
`src/scale_calibration.py`. A good ICP score is not proof that the scan matches
the physical object.

Open3D's documentation explicitly recommends a rough initial alignment and
defines fitness and inlier RMSE as overlap/residual measures, not dimensional
ground truth. See the official
[ICP tutorial](https://www.open3d.org/docs/latest/tutorial/t_pipelines/t_icp_registration.html).
