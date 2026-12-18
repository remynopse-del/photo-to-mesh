# Reconstruction backend matrix

This is the current routing policy for the mobile reference studio. It separates
geometric reconstruction, generative asset creation, and scene rendering because
they solve different problems and produce different output guarantees.

| Backend | Best role | Input | Typical output | Current role |
|---|---|---|---|---|
| COLMAP (fork present) | Geometrically consistent multi-view reconstruction | Reviewed overlapping photos/frames | Camera poses, sparse/dense point clouds, workspace | CLI wrapper implemented; external binary required |
| VGGT (existing route) | Fast learned multi-view geometry and camera estimation | Multiple views | Camera poses, depth/point maps | Learned geometry candidate |
| SAM 3D Objects (fork present) | Single-image object reconstruction in clutter/occlusion | Image + object mask | Gaussian-splat PLY | Worker adapter implemented; gated checkpoint, SAM License, 32 GB VRAM |
| Hunyuan3D-2.1 / 2mv (existing photo-to-mesh engine) | Generative shape creation from one or several named views | Image or 1–4 named views | Mesh; optional generated materials | Main generative asset route |
| TRELLIS.2 (fork present) | High-detail image-to-3D with rich material attributes and complex topology | Image | Textured GLB / PBR attributes | Worker adapter implemented; Linux/NVIDIA GPU, 24 GB VRAM, checkpoint terms separate |
| TripoSR (recommended fork candidate) | Fast single-image object reconstruction | Single image | OBJ or GLB mesh | Worker adapter implemented; upstream documents about 6 GB VRAM for one image; MIT declared upstream |
| Nerfstudio (fork present) | Capturable scene representation and interactive NeRF workflows | Existing trained config | Point cloud, TSDF or Poisson mesh candidate | Export adapter implemented; data preparation/training remain external |
| MapAnything (fork present) | Unified metric multi-view geometry and depth/camera inference | Multiple images, optionally calibration/poses/depth | Metric geometry, camera and depth outputs; COLMAP-to-GLB demo | Adapter implemented for COLMAP staging and GLB export |

## Routing rules

1. **Known dimensions or real-world scale matter:** prefer overlapping multi-view
   geometry (COLMAP/VGGT/MapAnything) and calibrate with a known measurement.
   Generative single-view models are not a substitute for dimensional metrology.
2. **Single photo or severe occlusion:** use SAM 3D Objects or Hunyuan/TRELLIS
   as a plausible shape-generation path, label unseen geometry as inferred, and
   do not present it as measured.
3. **Several clean views of a mostly static object:** run a geometry route first;
   use generative reconstruction only to fill gaps or create a separate visual
   variant, not to silently replace measured geometry.
4. **Room, street, or environment capture:** use a scene representation route
   such as Nerfstudio / Gaussian splatting. Convert to a mesh only as a separate
   explicit stage because splats and NeRFs are not watertight meshes.
5. **Export:** preserve source reconstruction and generated variants separately.
   Validate scale, normals, connected components, watertightness (when required),
   texture/material links, and GLB round-trip before declaring an asset ready.

## Hardware and license guardrails

- TRELLIS.2 documents a 24 GB NVIDIA GPU minimum and has been tested on Linux
  with A100/H100-class hardware. Treat it as a cloud-worker option, not a phone
  runtime.
- Hunyuan3D-2.1 documents approximately 10 GB VRAM for shape, 21 GB for texture,
  and 29 GB for combined shape plus texture generation. Plan texture generation
  as an optional higher-memory stage.
- COLMAP code is BSD-3-Clause/new BSD; separately bundled dependencies retain their own licenses.
- MapAnything repository code is Apache-2.0, but model checkpoint terms differ; select the Apache-2.0 checkpoint where appropriate and verify exact model terms.
- SAM 3D Objects is distributed under Meta's SAM License (updated November 19, 2025), not a permissive OSI licence; review its restrictions before deployment.
- TRELLIS.2 repository code is MIT; verify model weights and assets independently.
- Nerfstudio repository code is Apache-2.0; plugins, datasets, and pretrained models may have separate terms.

## Implementation status

The current branch has multi-clip/photo ingestion, selected-frame handoff, capture-quality preflight, COLMAP and MapAnything adapters, measured scale calibration, mesh-integrity inspection, pairwise ICP, FPFH/RANSAC global pairwise registration, and multiway pose-graph optimization. SAM 3D Objects, TRELLIS.2, and TripoSR have optional single-image worker adapters; Nerfstudio has an export adapter for existing trained configs. Their GPU requirements, output types, model licensing, and remaining training/data-preparation work are documented in docs/OPTIONAL_MODEL_ADAPTERS.md and docs/TRIPOSR_ADAPTER.md. Global pairwise registration can estimate transforms for difficult scan pairs; the multiway optimizer consumes reviewed pairwise transforms. A mobile visual review interface and full cloud-job orchestration remain future work.


## Scan-set registration stage

`src/register_scan_set.py` connects the FPFH/RANSAC + ICP pairwise registration stage to the multiway pose-graph optimizer. It attempts adjacent scan pairs and optional user-declared loop closures, rejects low-fitness edges, and preserves pairwise outputs plus a scan-set audit. It does not infer overlap, estimate scale, or replace visual review. See [`docs/SCAN_SET_REGISTRATION.md`](SCAN_SET_REGISTRATION.md).
