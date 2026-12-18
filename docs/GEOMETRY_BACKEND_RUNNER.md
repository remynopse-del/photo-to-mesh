# Geometry backend runner

After reviewing and promoting frames, run one explicit geometry backend:

```bash
# Learned feed-forward geometry (GPU worker)
python src/run_reconstruction.py --backend vggt \
  --images data/jobs/scan_01/reconstruction_input/images \
  --scene data/jobs/scan_01/scenes/vggt

# Classical SfM/MVS (COLMAP must be installed on the worker)
python src/run_reconstruction.py --backend colmap \
  --images data/jobs/scan_01/reconstruction_input/images \
  --scene data/jobs/scan_01/scenes/colmap --quality HIGH
```

The runner invokes each backend in a separate Python process, refuses to reuse a
non-empty output folder, checks the input image set, and writes a compact result
report when requested with `--report`. VGGT masks are optional, but when a mask
folder is supplied every image must have a corresponding mask; missing masks
cause a clear error instead of silently filtering those views out.

This is a geometry-stage runner, not the final end-to-end app service. It does
not yet invoke MapAnything, TRELLIS.2, SAM 3D, or Nerfstudio. Those remain
separate model/scene routes with different input and output contracts.
