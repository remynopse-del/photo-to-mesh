# Reconstruction backend matrix

This is the current routing policy for the mobile reference studio. It separates
geometric reconstruction, generative asset creation, and scene rendering because
they solve different problems and produce different output guarantees.

| Backend | Best role | Input | Typical output | Current role |
|---|---|---|---|---|
| COLMAP (fork present) | Geometrically consistent multi-view reconstruction | Reviewed overlapping photos/frames | Camera poses, sparse/dense point clouds, workspace | CLI wrapper implemented; external binary required |
| VGGT (existing route) | Fast learned multi-view geometry and camera estimation | Multiple views | Camera poses, depth/point maps | Learned geometry candidate |
| SAM 3D Objects (fork present) | Single-image object reconstruction in clutter/occlusion | Image + object mask | 3D object representation; example exports Gaussian-splat PLY | Research/worker route; adapter not yet implemented |
| Hunyuan3D-2.1 / 2mv (existing photo-to-mesh engine) | Generative shape creation from one or several named views | Image or 1–4 named views | Mesh; optional generated materials | Main generative asset route |
| TRELLIS.2 (fork present) | High-detail image-to-3D with rich material attributes and complex topology | Image | Textured mesh / PBR attributes | Research/worker route; adapter not yet implemented |
| Nerfstudio (fork present) | Capturable scene representation and interactive NeRF workflows | Multi-view images/video-derived frames | NeRF renderable scene; export depends on method | Research/worker route; adapter not yet implemented |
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
- MapAnything's code is Apache-2.0, but its default checkpoint is CC-BY-NC 4.0.
  The separate `facebook/map-anything-apache` checkpoint is Apache-2.0.
- SAM 3D Objects and other downloaded model weights have their own terms; inspect
  the exact model/checkpoint license before redistribution or commercial use.
- Nerfstudio's repository code is Apache-2.0; individual plugins, datasets, and
  pretrained models can have separate terms.

## Implementation status

The current branch has ingestion, manifest, selected-frame handoff, a quality
preflight report, and an optional COLMAP wrapper. This matrix is a routing design,
not a claim that all model adapters are already wired into a single running
service. The next engineering step is a common backend interface with explicit
input/output contracts, resource estimates, timeout handling, and artifact
validation.
