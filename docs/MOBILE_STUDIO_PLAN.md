# Mobile 3D Reference Modeling Studio — Integration Plan

## Project goal

Turn phone-captured photos and video into inspectable, scale-calibrated 3D assets. The Android phone is the capture, review, and control surface; GPU-heavy reconstruction runs on a separate worker (local Linux/NVIDIA or an available cloud GPU). Audio is out of scope.

Supported asset classes: objects, characters, vehicles, buildings, and environments. Outputs: GLB, OBJ, STL, and PLY; Gaussian splats are an optional environment-preview format, not a substitute for an editable mesh.

## Existing foundation (this repository)

The current `photo-to-mesh` code already provides:

- Hunyuan3D single-image generation and 1–4 canonical-view generation (Route C).
- SAM 3 prompt masks with a `rembg` fallback.
- An experimental VGGT point-map / pose pipeline feeding Open3D Poisson meshing (Route A).
- An experimental 2D Gaussian Splatting route (Route B).
- Video frame extraction, scale calibration, GLB/OBJ/STL export, and a Gradio 3D preview.

Important current limitations found during source review:

1. The current video helper accepts one clip per invocation, samples at a fixed FPS, keeps the sharpest frame in each sampling window, and writes generic `img_####.jpg` names. It does not preserve clip identity or source timestamps in a manifest.
2. The shell pipeline accepts one `--video` argument and places extracted frames in the shared `data/images` directory. Repeated runs can mix or overwrite inputs unless the operator cleans the folder.
3. VGGT + Open3D and the 2DGS route are marked experimental in the repository README; they must not be presented as validated production reconstruction.
4. Hunyuan3D is generative: hidden surfaces are plausible completions, not measured geometry. Its 1–4 canonical views are not photogrammetric triangulation.
5. The documented inference setup expects Linux, Python 3.10–3.12, an NVIDIA CUDA GPU, substantial disk space, and large model checkpoints. Android is therefore the capture/client device, not the primary inference target.

## Target architecture

```
Android capture / browser UI
  ├─ multi-photo and multi-video upload
  ├─ capture notes, known dimensions, asset type
  ├─ frame review (blur / duplicate / coverage indicators)
  └─ job status + interactive model preview
             |
             v
Reference ingestion service
  ├─ per-project isolated input directories
  ├─ FFmpeg frame extraction with source timestamps
  ├─ duplicate / blur / exposure screening
  └─ immutable source-to-frame manifest
             |
             v
Reconstruction job router
  ├─ Generative single-view: Hunyuan3D / TRELLIS.2
  ├─ Multi-view generation: Hunyuan3D multi-view
  ├─ Geometric multi-view: VGGT (and later MapAnything / DUSt3R)
  └─ Scene capture: Nerfstudio / Gaussian splats
             |
             v
Geometry QA and export
  ├─ Open3D cleanup, normals, outlier removal, mesh repair
  ├─ optional MeshLab-compatible cleanup stage
  ├─ scale calibration from a user-entered measurement
  └─ GLB (metres), STL (millimetres), OBJ / PLY
```

## Implementation sequence

### P0 — Make reference ingestion safe and repeatable

- Add a project/job ID and isolate every upload and output directory.
- Support multiple video clips and photo folders in one job.
- Extract frames with original clip name, frame index, and timestamp (seconds) recorded in a JSON manifest.
- Filter exact/perceptual duplicates and low-sharpness frames; retain a review list instead of silently discarding all candidates.
- Never overwrite another job's images or outputs.

Acceptance: ingesting two clips produces one manifest with traceable frames, unique filenames, and no cross-job file collisions.

### P1 — Phone-first workflow

- Add responsive capture/upload and job-review screens suitable for Android Chrome.
- Keep GPU inference on the worker; the phone only uploads, reviews, and displays.
- Provide resumable uploads and clear handling of interrupted jobs.
- Show the user the selected frames before starting a costly reconstruction.

Acceptance: a user can submit a photo set and multiple clips from Android Chrome, review sampled frames, and retrieve the resulting GLB without SSH or a desktop GUI.

### P2 — Route selection and geometric reconstruction

- Keep generative and geometric outputs clearly distinguished in the UI.
- Route static multi-view scenes to VGGT + Open3D; retain Hunyuan3D / TRELLIS.2 as generative alternatives.
- Evaluate MapAnything, DUSt3R, and MASt3R as optional geometry backends rather than adding every model as a mandatory dependency.
- For environments, allow Nerfstudio / Gaussian-splat output alongside mesh reconstruction.
- Add explicit warnings for moving subjects, reflective/transparent surfaces, insufficient viewpoint coverage, and unknown scale.

Acceptance: every output records the engine, source images/frames, calibration input, and whether geometry was reconstructed or generatively completed.

### P3 — Quality assurance and export

- Validate empty meshes, non-finite vertices, disconnected components, normals, and bounding boxes.
- Preserve source and calibrated dimensions in a job report.
- Offer GLB, OBJ, STL, and PLY where supported; do not offer STL as a reliable watertight solid unless checks pass.
- Keep splats as a separate scene representation.

Acceptance: a completed job includes a preview, export files, scale report, and reconstruction limitations.

## Existing repositories to reuse

- `remynopse-del/photo-to-mesh`: primary integration base and existing GUI/pipeline.
- `remynopse-del/sam-3d-objects`: object reconstruction backend candidate; verify its runtime and model terms before wiring in.
- `remynopse-del/nerfstudio`: scene capture / radiance-field and splat workflows.
- `remynopse-del/TRELLIS.2`: alternative generative asset backend.

Do not vendor model weights into this repository. Each codebase and checkpoint keeps its own license and usage terms. In particular, verify the applicable terms for SAM, Hunyuan3D, TRELLIS.2, and any third-party model weights before redistribution or commercial use.

## Resource constraints

- The existing README documents CUDA/NVIDIA inference and large checkpoints; this is not an on-device Android inference pipeline.
- Free hosted GPU availability is variable and quota-limited. Design workers to be restartable and jobs to persist their inputs/metadata; do not promise always-on free compute.
- Keep the core UI and ingestion usable even when no GPU worker is currently available.

## Progress update — ingestion and reconstruction handoff added

A separate `src/reference_ingest.py` utility accepts multiple video paths and still photos in one job. It creates an isolated job directory, samples each clip independently, selects the sharpest frame per temporal window, applies optional sharpness and perceptual-duplicate filtering, and writes a JSON manifest with source names, estimated timestamps, frame indices, sharpness, hashes, selection decisions, and output paths.

A separate `src/prepare_reconstruction.py` utility now acts as an explicit review gate: it promotes only accepted frames (all accepted or a user-selected manifest index list) into an isolated `reconstruction_input/images` folder and blocks path traversal or overwriting existing outputs. The existing `src/pose_vggt.py` can consume that folder directly. An optional `src/run_colmap.py` wrapper provides a classical COLMAP comparison route on a separately provisioned worker. Tests cover ingestion, promotion safety, and COLMAP CLI argument construction. See [REFERENCE_INGESTION.md](REFERENCE_INGESTION.md) for usage.

The handoff is file-level, not a complete automated workflow: no visual Android frame-review screen exists yet, and COLMAP is not installed by this change. CI still has not reported a run for the open draft PR, so the tests are not claimed as passing.

## Immediate next coding targets

1. Validate the new ingestion utility in GitHub Actions and with real sample clips.
2. Improve timestamp extraction using per-frame media timestamps and preserve photo EXIF capture times where available.
3. Add a visual phone review interface for the manifest and frame selection.
4. Add a backend router to run VGGT/Open3D, optional COLMAP, or generative Hunyuan3D/TRELLIS.2 and keep result types clearly labeled.


## Progress update — relocalization-safe RGB-D and DA3 worker integration

The 3d-recon SessionBundle importer now assigns explicit coordinate-segment IDs. A frame marked `relocalizing` is not promoted; the next normally tracked frame starts a new segment. Limited-tracking frames remain in the audit manifest but are not selected by default. The ARCore depth fusion worker refuses to combine selected depth frames from different segments and can export one segment at a time. These separate outputs still require a measured/validated registration before merging.

A separate `src/run_3drecon_cloud.py` adapter now executes the user's 3d-recon checkout's DA3 cloud builder, converts its packed XYZ/RGB output into PLY, validates point count and binary size, and records the upstream metadata/logs. Optional SAM segment caches and DA3 depth caches are checked against the source bundle's keyframe IDs; stale caches are rejected. The worker checkout remains a separate AGPL-3.0 runtime, not code vendored into this repository.

VideoIMUCapture now has a protobuf schema and metadata audit adapter, but its frame-number-to-decoded-MP4 association and calibrated inertial pose integration remain unfinished.

Tests have been added for segment boundaries, limited tracking, cross-segment fusion rejection, DA3 worker conversion, and stale segment-cache rejection. They have not yet been executed in this environment.


## Progress update — VideoIMUCapture frame association

Inspected the upstream VideoIMUCapture Android writer and calibration converter.
The encoder records a monotonically increasing output-frame counter with each
MP4 presentation timestamp; the protobuf writer joins that timestamp to
Camera2 frame metadata within 10 microseconds and stores the same counter as
frame_number. The upstream converter then uses decoded MP4 ordinal frame index
to match frame_number. Based on that direct implementation evidence, added
src/associate_videoimu_frames.py: it maps frame_number to decoded frame index,
checks monotonic MP4 PTS, estimates a constant clock-origin offset, measures
timing residuals, and reports decoded frames lacking metadata. It refuses
invalid or out-of-range indices and does not interpolate missing metadata.

The paired MP4 must be the original, untrimmed recording. This association
does not integrate IMU into poses or estimate camera/IMU extrinsics. New unit
tests cover the mapping, timestamp drift, missing PTS, and invalid indices;
they have not yet been executed. GitHub Actions still reports no workflow run
for the latest commit, so no CI pass is claimed.


## Progress update — raw IMU quality gate

Added `src/analyze_videoimu_imu.py` and regression tests. The tool audits
timestamp cadence, dropped-sample gaps, measured-versus-advertised rate,
Android sensor accuracy enums, per-axis raw vector statistics, and
non-overlapping Allan deviation when timestamps are sufficiently uniform.
It retains raw units and refuses to claim pose integration or calibrated noise
parameters. This establishes a data-quality gate before future visual-inertial
calibration and estimation.


## Progress update — ARCore raw-depth confidence

Optional SessionBundle depth-confidence images are now imported alongside depth maps. Fusion can reject low-confidence pixels with an explicit 0–255 threshold and records candidate/accepted counts in the audit. This improves sample selection when the capture source actually provides the paired confidence image; it does not correct depth bias or ARCore pose drift.

## Progress update — export packaging

Added a conservative GLB optimization wrapper around the forked glTF-Transform CLI. It preserves measured geometry and scene hierarchy by disabling the CLI's default simplification and other geometry/structure transformations, validates a temporary GLB before atomic publication, and makes lossy WebP compression opt-in.

## Progress update — Strata:3D capture interoperability

Added a direct importer for Strata capture folder and ZIP exports, supporting both v1 ARCore and v2 CameraX formats. V1 raw little-endian depth and confidence payloads are converted into the existing depth fusion inputs, with pose and tracking metadata preserved. V2 preserves photo orientation and intrinsics but does not manufacture world poses. Tracking interruptions split v1 coordinate segments.

## Progress update — phone GLB preview

Added a static mobile preview page using the forked Model Viewer web component. It opens a local GLB in-browser, supports touch orbit/pan/zoom, reset, optional auto-rotation and full-screen, and does not upload model data. The component is CDN-loaded; this is a viewer utility, not the complete capture/reconstruction UI.