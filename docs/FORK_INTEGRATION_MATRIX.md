# Fork integration matrix

This is an integration map for the repositories already forked under `remynopse-del`. A fork is not automatically a dependency: keep each upstream in its own checkout and connect through file formats or explicit worker adapters. This avoids accidental license mixing and keeps Android free of heavy Python/CUDA packages.

| Fork | Best role in this studio | Integration approach | Main caveat |
|---|---|---|---|
| [photo-to-mesh](https://github.com/remynopse-del/photo-to-mesh) | Existing host workflow, multi-view ingest, geometry and mesh QA | Active `studio/mobile-reference-workflow` branch | Draft PR; validation still outstanding |
| [3d-recon](https://github.com/remynopse-del/3d-recon) | Advanced Android RGB-D capture plus DA3/SAM segment-aware point-cloud pipeline | SessionBundle importer, relocalization-safe segment splitting, direct ARCore depth fusion, and separate DA3 worker adapter `src/run_3drecon_cloud.py` | AGPL-3.0; execute in a separate checkout; SAM masks must match the exact capture; segment alignment is not proof of true object correspondence |
| [VideoIMUCapture](https://github.com/remynopse-del/VideoIMUCapture) | Camera2 video + synchronized IMU/protobuf capture | Vendored schema, metadata audit, and `src/associate_videoimu_frames.py` mapping using the upstream encoded-frame counter plus MP4 PTS audit | Requires exact untrimmed paired MP4; calibrated inertial pose integration remains future work; GPL-3.0 |
| [Splatman](https://github.com/remynopse-del/Splatman) | Offline Android Gaussian-splat capture/viewer concept | Research/reference only; no direct importer yet | Fork README is internally inconsistent about implemented viewer/export features; no GitHub releases found; verify build and actual formats before depending on it |
| [Strata-3D](https://github.com/remynopse-del/Strata-3D) | Phone photogrammetry and multi-format model viewer | Direct v1/v2 capture-folder and ZIP importer at `src/import_strata_capture.py`; v1 raw depth/confidence feeds ARCore fusion | AGPL-3.0; OpenMVS is also AGPL-3.0; no source copied |
| [COLMAP](https://github.com/remynopse-del/colmap) | Classical SfM/MVS baseline | Existing CLI adapter | Needs a Linux worker; image overlap and camera calibration affect results |
| [MapAnything](https://github.com/remynopse-del/map-anything) | Unified multi-view geometry and dense GLB | Direct worker route plus legacy COLMAP-conditioned adapter | Uses `facebook/map-anything-apache` checkpoint; code/checkpoint licenses are distinct |
| [VGGT](https://github.com/facebookresearch/vggt) via existing integration | Feed-forward camera/point-map estimates | Existing pose pipeline | Not a metric guarantee; calibrate scale independently |
| [DUSt3R / MASt3R](https://github.com/naver/mast3r) via dust3r-3dgs | Dense matching and multi-view alignment | Evaluate MASt3R export against COLMAP on same captures | Review code, weights and dataset terms separately |
| [dust3r-3dgs](https://github.com/remynopse-del/dust3r-3dgs) | MASt3R-to-COLMAP-to-Gaussian-splat experiment | Compare output COLMAP model with our reconstruction runner | Community pipeline; verify dependency versions and scale claims |
| [TRELLIS.2](https://github.com/remynopse-del/TRELLIS.2) | Generative textured mesh route | Existing worker adapter | GPU-only; inspect checkpoint terms separately |
| [TripoSR](https://github.com/remynopse-del/TripoSR) | Fast single-image mesh baseline | Worker route enabled; one-photo GLB output | Approximately 6 GB VRAM; normalized generative output is non-metric and inferred backside is not measured geometry |
| [SAM 3D Objects](https://github.com/remynopse-del/sam-3d-objects) | Single-object Gaussian-splat reconstruction | Existing optional adapter | Gated weights, separate license and substantial GPU memory |
| [Nerfstudio](https://github.com/remynopse-del/nerfstudio) | Scene reconstruction and point-cloud/mesh export | Existing export adapter | Export adapter consumes an already-trained config |
| [Open3D](https://github.com/remynopse-del/Open3D) | Point-cloud registration and geometry QA | Existing ICP, global registration and pose-graph adapters | Registration does not estimate metric scale |
| [MeshLab](https://github.com/remynopse-del/meshlab) | Manual/automated mesh cleanup | Future optional CLI worker | GPL-3.0; keep process boundary clear |
| [Google Model Viewer](https://github.com/remynopse-del/model-viewer) | Mobile browser GLB preview and AR | Web component in eventual phone UI | Browser support varies by Android/WebView version |
| [glTF Transform](https://github.com/remynopse-del/glTF-Transform) | GLB optimization and texture compression | Conservative wrapper at `src/optimize_glb.py`; glTF validation with geometry-altering transforms disabled by default | Lossy WebP is opt-in; inspect visual fidelity |
| [Three.js glTF Viewer](https://github.com/remynopse-del/three-gltf-viewer) | Viewer UX reference | Borrow interaction requirements, not assumed runtime dependency | Check license and current maintenance before embedding |

## Recommended data flow

```text
Android capture (3d-recon / VideoIMUCapture / Splatman / Strata)
        |
        +--> RGB frames + timestamps + calibration + poses + optional depth
                         |
                  canonical job manifest
                         |
             reviewed frame selection
                         |
       COLMAP / VGGT / MapAnything / MASt3R
                         |
             point cloud / candidate mesh
                         |
        Open3D registration + scale calibration
                         |
             mesh integrity + validation
                         |
       MeshLab cleanup / glTF Transform optimization
                         |
          GLB preview (model-viewer / Three.js)
```

## Priority decisions

1. Treat `3d-recon` as the leading capture and measured-depth route. Its separate DA3 worker also offers frame-aware voxel fusion and optional SAM segment alignment; run it only in its own AGPL-3.0 environment and preserve its per-capture caches.
2. Use `VideoIMUCapture` as a second capture path; protobuf metadata and MP4 frame association audits exist, but target-phone timing validation and calibrated camera-IMU pose estimation remain outstanding.
3. Keep Splatman/Gaussian splats as a parallel scene-preview path, not a replacement for mesh reconstruction.
4. Use Strata-3D's direct capture importer for existing datasets and as an on-device reference, but do not merge its AGPL/OpenMVS components into an MIT host without an explicit licensing decision.
5. Compare COLMAP, VGGT/MapAnything and MASt3R on the same reviewed frames and measured object dimensions. Select by held-out reprojection/measurement error, not by visual attractiveness alone.

All repositories and model weights must be reviewed at their own current revisions before redistribution. This matrix is an engineering plan, not a claim that all forks are integrated or buildable together.


### VideoIMUCapture frame association evidence

The upstream Android encoder increments a frame counter for each encoded sample
written to MP4 and records that counter with the encoder presentation timestamp.
Its protobuf writer joins the timestamp to Camera2 frame metadata within
10,000 ns and stores the counter as frame_number. The upstream calibration
converter also reads the MP4 sequentially and compares the decoded ordinal
index with frame_number. Our adapter now follows this evidence-backed path and
independently audits MP4 presentation timestamps for drift after a constant
clock offset. It does not extrapolate metadata for missing frames or claim to
estimate camera poses.


### VideoIMUCapture raw IMU quality stage

The protobuf metadata importer is now followed by
`src/analyze_videoimu_imu.py`, which checks timestamp cadence and gaps,
compares measured and advertised rates, summarizes Android accuracy flags
and raw gyro/accelerometer vectors, and calculates non-overlapping Allan
deviation only for sufficiently uniform, gap-free samples. Output retains raw
sensor units. It is explicitly not an IMU preintegrator or pose estimator.


### ARCore Raw Depth confidence

The 3d-recon SessionBundle importer now preserves optional per-keyframe raw-depth confidence PNGs. The depth fusion worker validates the 8-bit confidence image against depth dimensions and can filter points with `--min-confidence`; positive thresholds require confidence data for every selected depth frame. This is an optional data path and is not assumed present in every existing bundle.

### glTF-Transform packaging adapter

The `glTF-Transform` fork now has a conservative CLI wrapper at `src/optimize_glb.py`. It validates GLB output while disabling simplification, quantization, geometry compression, welding, flattening and joining by default. Lossy WebP is opt-in. This is a packaging/validation step, not a reconstruction backend.

### Strata:3D direct capture importer

The Strata:3D fork's documented `strata3d-capture` v1/v2 folder and ZIP formats are now accepted by `src/import_strata_capture.py`. V2 contributes CameraX photos, intrinsics and orientation metadata without fabricated poses. V1 contributes ARCore camera-to-world poses, raw `.d16` depth and optional `.c8` confidence converted for the existing depth-fusion worker. Tracking interruptions split coordinate segments conservatively. Strata remains a separate AGPL-3.0-or-later app; no Strata source has been copied into this repository.

### Model Viewer preview

The forked Model Viewer component is now used by a static phone-friendly preview at `web/preview/index.html`. It opens local GLB files with touch controls and does not upload the selected model. The component itself is loaded from the pinned Google CDN version 4.4.0.

### Splatman status check

The fork's README describes offline Android Gaussian-splat capture and PLY/SPLAT export, but its own development-status section still lists the renderer, optimization and export pipeline as planned, while other sections describe them as available. The fork currently has no GitHub releases. Treat it as experimental and do not route production jobs to it until a clean APK build, device test and real sample export have been verified.


### 2026 update: MapAnything and VGGT-Omega

- MapAnything's current upstream README exposes a direct `scripts/demo_colmap.py` image-only inference path, GLB export, and an Apache-2.0 model checkpoint. The worker now uses this direct path rather than requiring an existing COLMAP sparse model first. Code and checkpoint licensing are distinct; the adapter explicitly selects `facebook/map-anything-apache`. 
- Official VGGT's code/checkpoint terms are version-sensitive: the original checkpoint remains non-commercial while the newer VGGT-1B-Commercial checkpoint has an access/application gate. Confirm exact weights and license before commercial deployment.
- Official VGGT-Omega is a newer 2026 geometry model with public inference examples and checkpoint access gating. The existing MapAnything upstream README lists VGGT-Omega among optional external model integrations. It is a promising next fork/worker target, but is not yet wired into this worker. Check checkpoint access and license terms before deploying.

- VGGT licensing is version/checkpoint-sensitive: the official repository distinguishes the original research checkpoint from the newer `VGGT-1B-Commercial` checkpoint, which has an access/application gate. Verify the exact checkpoint license before commercial use; do not assume that a code-license update automatically relicenses older weights.
