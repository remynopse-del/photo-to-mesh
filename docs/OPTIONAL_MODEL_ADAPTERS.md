# Optional model adapters from the existing forks

These adapters make the existing model forks callable from a separate Linux/GPU worker. They do not install CUDA extensions or model weights on Android.

## TRELLIS.2

    python src/run_trellis2.py --repository /opt/TRELLIS.2 \
      --image data/jobs/object/image.jpg --output data/jobs/object/trellis.glb

The adapter follows the upstream pipeline and O-Voxel GLB export API. Upstream documents Linux and at least 24 GB NVIDIA VRAM; its benchmark timings are H100-specific and should not be assumed on free GPUs. The output is normalized generative geometry, not metric reconstruction. Repository code is MIT; model checkpoint and asset terms must be checked separately.

## SAM 3D Objects

    python src/run_sam3d_objects.py --repository /opt/sam-3d-objects \
      --config /opt/sam-3d-objects/checkpoints/hf/pipeline.yaml \
      --image data/jobs/object/image.jpg --mask data/jobs/object/mask.png \
      --output data/jobs/object/sam3d_splat.ply --acknowledge-license

The input mask must match the image dimensions. The output is a Gaussian-splat PLY, not a standard mesh or generic point cloud. Upstream setup requires Linux, at least 32 GB NVIDIA VRAM, a gated checkpoint download, and a SAM License review. Do not pass this output into the point-cloud registration tools as though it were an ordinary XYZ point cloud.

## Nerfstudio export

Train a Nerfstudio model separately, then export from its config:

    python src/run_nerfstudio_export.py --config outputs/scene/nerfacto/config.yml \
      --output-dir exports/scene --method tsdf

Supported methods are pointcloud, poisson, and tsdf, matching the upstream ns-export CLI. The adapter only exports an existing run; it does not ingest raw phone clips or train the model.

## Routing

- Use COLMAP/VGGT/MapAnything first when geometric consistency and measured scale matter.
- Use TRELLIS.2 or SAM 3D Objects as generative single-image routes; unseen surfaces are inferred.
- Use Nerfstudio for scene-level NeRF capture and export.
- Preserve backend provenance and output kind. Apply scale calibration and mesh QA where the output format supports them.
