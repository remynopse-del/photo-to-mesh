# photo-to-mesh

[![CI](https://github.com/Hasasasaki/photo-to-mesh/actions/workflows/ci.yml/badge.svg)](https://github.com/Hasasasaki/photo-to-mesh/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10–3.12-blue.svg)

Turn photos of a real object into a **clean, scaled, downloadable 3D mesh** —
locally, in an interactive **web GUI**. Photograph a thing → download a
millimetre-correct `.stl` for your slicer (or a `.glb` for Blender/Unity/web).

<p align="center">
  <img src="assets/hero.gif" width="320" alt="Turntable of a 3D mesh of a spray bottle reconstructed from multiple photos">
  <br>
  <em>A few phone photos → a 3D mesh (Hunyuan3D multi-view), object isolated with SAM 3.</em>
</p>

What it adds over a stock image-to-3D demo:

- **Real-world scale** — type one known dimension (e.g. height = 255 mm) and
  export a GLB in mm/cm/m **plus an STL in mm** that drops straight into a slicer.
- **Text-prompted object isolation** — name the object (`"the blue spray bottle"`,
  SAM 3) or use `rembg`; no click-masking, no manual cropping.
- **Single image _and_ multi-view** — Hunyuan3D-2.1 from one photo, or
  Hunyuan3D-2mv fusing 1–4 canonical views.
- **Local and private** — open weights running on your GPU; no API keys, nothing uploaded.
- **Experimental photogrammetric routes** — VGGT → mesh / 2D Gaussian Splatting
  for true multi-view reconstruction (see [Experimental routes](#experimental-routes-photogrammetric-reconstruction)).

## Quickstart

```bash
git clone https://github.com/Hasasasaki/photo-to-mesh && cd photo-to-mesh
./setup.sh core      # uv venv + PyTorch (CUDA) + deps — no sudo needed
./setup.sh routeC    # Hunyuan3D-2.1, the core engine
./run_gui.sh         # → open http://localhost:7860
```

Upload a photo, click **Generate mesh**, orbit the result, download. The first
generate downloads the shape weights (~8 GB; multi-view adds ~5 GB on its first
use) — or pre-fetch with `./setup.sh download hunyuan-shape`.

> **SAM 3 masking is optional, and the gate is avoidable.** Its weights are gated
> on Hugging Face. Until you have access, pick **`rembg auto`** background removal
> (no account), or point **`SAM3_HF_REPO`** at an ungated mirror you trust to keep
> text-prompted masking — see [SAM 3 access](#sam-3-access-gated-weights).

## Requirements

| | |
|---|---|
| **GPU** | NVIDIA with CUDA. Validated on an **RTX 5090 (32 GB)**; other cards should work — CUDA builds auto-detect your arch via `nvidia-smi` (override with `TORCH_CUDA_ARCH_LIST`). **[Report what works on your card](../../issues/new?template=gpu_report.yml)** — it's the most useful contribution right now. |
| **VRAM** | Not yet profiled across cards. The fp16 shape checkpoint alone is 7.4 GB, so ~12 GB is a realistic floor for shape-only; the texture stage wants more. |
| **System RAM** | Works on a 30 GB box — large checkpoints are mmap-loaded to avoid doubling in CPU RAM. CPU-only inference is not practical. |
| **Disk** | ~8 GB (shape) / ~15 GB (shape + texture), +~5 GB for multi-view, +~5 GB for VGGT. Cached in `~/.cache`; everything is offline after the first run. |
| **OS / Python** | Linux (tested). Python 3.10–3.12, managed by `uv`. No sudo required anywhere. |
| **CUDA wheels** | `cu128` index by default (required for Blackwell/RTX 50xx, fine on Ampere+). Override: `CUDA_INDEX=https://download.pytorch.org/whl/cu124 ./setup.sh core`. |

## SAM 3 access (gated weights)

SAM 3's text-prompted masking is optional, but its weights are **gated** on
Hugging Face — and SAM 3.1's are gated identically, so a version bump does not
help here (SAM 3.1 is a video-tracking upgrade; this project only does
single-image masking). Three ways to proceed:

1. **Request access** (best if you can): `huggingface-cli login`, then accept the
   terms on the [facebook/sam3](https://huggingface.co/facebook/sam3) model page.
   Weights download on first run.
2. **Use rembg instead**: pick `rembg auto` in the GUI. No account, but it removes
   background by saliency — no text prompts.
3. **Point at an ungated mirror you trust**: set `SAM3_HF_REPO` (and `SAM3_CKPT`
   if the mirror renames the checkpoint, default `sam3.pt`):

   ```bash
   SAM3_HF_REPO=org/your-trusted-mirror ./run_gui.sh
   ```

   Community re-hosts exist (e.g. `1038lab/sam3`, `AEmotionStudio/sam3`) — **vet
   them yourself**. Two caveats: Meta's SAM License still governs use (a mirror
   does not relicense it), and a checkpoint is a pickle that runs code on load, so
   prefer a reputable publisher. Unset, the official `facebook/sam3` stays the
   default.

## The GUI

```bash
./run_gui.sh
# then open http://localhost:7860 in a browser
```

Two tabs, both with the same controls:

- **Single image (2.1)** — upload one photo → mesh.
- **Multi-view (2mv)** — fill **1–4 slots** (Front / Left / Back / Right) → fused mesh.
  Canonical order matters: front, left = 90° CW, back, right = 270°.

| Control | What it does |
|---|---|
| Background removal | `SAM 3 prompt` (name the object, e.g. `"the blue spray bottle"`), `rembg auto`, or `none` |
| Diffusion steps | quality vs speed (default 50) |
| Octree resolution | mesh detail (128–512, default 384) |
| Guidance scale | faithfulness to the image (default 7.5) |
| Seed | change for different plausible back-sides |
| Keep largest component | drops stray floaters |
| **Known real size** + unit + axis | impose metric scale, typed in the unit you measured in (see [Scale & resize](#scale--resize)) |
| **OBJ numbers unit** (`mm`/`cm`/`in`) | unit the OBJ's raw numbers are written in — the GLB is **always metres** (glTF standard) and the STL **always mm** (slicer standard) |
| **↺ Resize & re-export** | re-scale the *last* mesh instantly — **no GPU re-run** |

**Outputs** (in `data/output/`): an interactive orbit viewer plus downloads —
`gui_<mode>.glb` (metres), `gui_<mode>.stl` (mm), `gui_<mode>_<unit>.obj`.

## Scale & resize

Images carry **no absolute size**, so scale is *imposed*, not measured:

1. Measure one real dimension of the object (e.g. bottle height ≈ 25 cm).
2. Enter it as **Known real size**, pick the unit you measured in (`mm`/`cm`/`in`),
   and the axis (`tallest` is robust).
3. The readout echoes the result in **mm, cm and m** — if that doesn't match
   your ruler, the entry was wrong; fix it and hit **↺ Resize** (no GPU re-run).

Each download is written in the unit its consumers actually assume. In
particular, glTF has **no unit field** — the spec hard-defines 1 unit = 1 metre —
so "a GLB in cm" is not something Blender/Unity/three.js can ever read at the
right size (it imports 100× too big). That's why the GLB unit is not a choice:

| File | Numbers are in | Open it in |
|---|---|---|
| `.glb` | **metres** — fixed, the glTF standard | Blender / Unity / three.js / web viewers |
| `.stl` | **mm** — fixed, what slicers assume | any 3D-print slicer |
| `.obj` | **your choice** (default mm) | tools where you type/expect raw numbers |

> Until a real size is set, the mesh stays in Hunyuan's normalized units
> (longest axis ≈ 2.0). The GLB is still produced for viewing, but STL/OBJ are
> held back so a "2 mm bottle" never reaches a slicer by accident.

> **Note on the bounding box readout:** the three numbers are `mesh.extents`
> (`max−min` per axis) in normalized units; one is always ≈2.0 because Hunyuan fits
> the longest axis to the `[-1,1]` cube. The `W×H×D` labels assume the object is
> upright (height along Y) and can be mislabeled if it was photographed lying down —
> the *scaling itself* (via `tallest`) is unaffected.

## Mobile Reference Studio development workflow

The `studio/mobile-reference-workflow` branch adds a safe, separate ingestion and reconstruction handoff path without changing the existing GUI or legacy `run_pipeline.sh` behavior.

- [Mobile Studio architecture and roadmap](docs/MOBILE_STUDIO_PLAN.md)
- [Multi-video ingestion, manifest review, and reconstruction handoff](docs/REFERENCE_INGESTION.md)
- `src/reference_ingest.py` — isolate multiple video clips into a job folder and create a traceable frame manifest.
- `src/prepare_reconstruction.py` — explicitly promote reviewed frames into a reconstruction input folder.
- `src/run_colmap.py` — optional classical COLMAP baseline on a separately provisioned worker.
- `src/import_recon_bundle.py` — import pose-, intrinsics-, timestamp- and optional depth-aware bundles from the forked 3d-recon Android capture app.
- `src/fuse_recon_depth.py` — fuse the imported ARCore 16-bit millimetre depth maps through their calibrated camera poses into a metric PLY point cloud.
- [Fork integration matrix](docs/FORK_INTEGRATION_MATRIX.md) — roles, boundaries, licenses and next integration priorities for all current forks.

Example:

```bash
python src/reference_ingest.py front.mp4 back.mp4 --photos detail.jpg top.png --job-id object_001
python src/prepare_reconstruction.py data/jobs/object_001/manifest.json --all-selected
python src/pose_vggt.py \
  --images data/jobs/object_001/reconstruction_input/images \
  --scene data/jobs/object_001/scene
```

This is a worker-side developer workflow, not yet an Android app or hosted service. The phone UI, photo-folder ingestion, persistent job queue, and automatic reconstruction router remain future work.

For a 3d-recon Android capture, pull its `bundle_<uuid>` directory from the phone and import it before frame review:

```bash
python src/import_recon_bundle.py --bundle data/captures/bundle_<uuid> --job-id room_001 --output data/jobs
python src/reference_quality.py data/jobs/room_001/manifest.json
python src/prepare_reconstruction.py data/jobs/room_001/manifest.json --all-selected
```

The importer preserves sensor poses, intrinsics, optional depth maps and capture measurements. It rejects mirrored/invalid poses and marks frames after a tracking relocalization as unselected because their coordinate frame may have changed. The current VGGT/COLMAP image pipeline still does not consume those pose/depth priors; this is a safe import and evidence-preservation step, not sensor-fused reconstruction. See [the importer guide](docs/RECON_BUNDLE_IMPORT.md). The separate depth-fusion worker does consume the supplied depth, intrinsics and poses to build a metric point cloud: `python src/fuse_recon_depth.py --manifest data/jobs/room_001/manifest.json --output data/jobs/room_001/arcore_depth_cloud.ply --stride 2 --voxel-size-m 0.01`. See [ARCore depth fusion](docs/ARCORE_DEPTH_FUSION.md).

## CLI (no GUI)

```bash
source .venv/bin/activate
# single image
python routeC_feedforward/run_hunyuan.py \
    --image "data/images/your.jpg" --mask "data/masks/your.png" \
    --out data/output/mesh.glb --no-texture
# turntable preview of any mesh
python src/turntable.py data/output/mesh.glb --out data/output/mesh_turntable
```

> CLI exports are in Hunyuan's normalized units (no scaling step yet) — use the
> GUI for scaled, slicer-ready output.

## How it works — Hunyuan3D

**Hunyuan3D is a *generative* 3D model, not a photogrammetric one.** It was trained
on `(image → 3D asset)` pairs and learns a prior `P(shape | image)`. Given a photo,
a flow-matching **DiT** denoises a 3D latent conditioned on image tokens; a VAE
decodes it to an occupancy/SDF field, and marching cubes extracts the surface. The
unseen sides of the object are **plausibly invented** from the learned prior.

```
                         ┌─────────────────────────────────────────────┐
  photo(s) ──► SAM 3 ──► │  CORE: Hunyuan3D  (generative image → mesh)  │ ──► .glb / .stl
              (mask)     │   • Single image   (Hunyuan3D-2.1)           │
                         │   • Multi-view 1-4 (Hunyuan3D-2mv)           │
                         └─────────────────────────────────────────────┘
  many photos ─► SAM 3 ─► VGGT poses+pointmap ─► Open3D mesh  (Route A)  ──► .obj   (reconstruction)
                                              └─► 2D Gaussian Splatting  (Route B)  ──► .ply
```

Two variants are wired up:

| Mode | Checkpoint | Conditioner | Input |
|------|------------|-------------|-------|
| **Single image** | `tencent/Hunyuan3D-2.1` (`hunyuan3d-dit-v2-1`) | `SingleImageEncoder` | 1 image |
| **Multi-view** | `tencent/Hunyuan3D-2mv` (`hunyuan3d-dit-v2-mv`) | `DinoImageEncoderMV` (4 view embeddings) | 1–4 named views: front / left / back / right |

Multi-view still *generates*, but conditions on several views via per-view
embeddings (it does **not** triangulate — it has no camera poses). For true
geometry from many photos, use the VGGT routes below.

**Consequences worth knowing:**
- Output is in **normalized units** (object fit into a ~`[-1,1]` cube). There is no
  metric scale from images alone — you impose it (see [Scale & resize](#scale--resize)).
- Multi-view expects **canonical orthogonal views** (front, left = 90° CW, back,
  right = 270°). Feeding similar/oblique views degrades the result.
- Transparent/reflective parts (e.g. liquid) aren't physically reconstructed.

## Experimental routes (photogrammetric reconstruction)

> ⚠️ Implemented but **not yet validated end-to-end** — treat these as working
> starting points, and please report results. The same applies to the Hunyuan
> PBR **texture stage** (needs the `custom_rasterizer` CUDA build).

For genuine multi-view geometry from many photos (not generation):

```bash
source .venv/bin/activate
# Route A — VGGT point map -> Open3D mesh (fast, no extra build)
python src/mask_sam3.py --images data/images --out data/masks --prompt "the mug"
python src/pose_vggt.py  --images data/images --masks data/masks --scene data/output/scene
python routeA_photogrammetry/mesh_from_pointmap.py --scene data/output/scene --out data/output/mesh_A.obj

# Route B — VGGT poses -> 2D Gaussian Splatting -> TSDF mesh (needs ./setup.sh routeB)
routeB_2dgs/run_2dgs.sh data/output/scene data/output/2dgs
```

**VGGT** (feed-forward) replaces COLMAP for camera poses — no sudo, robust on few
photos. `run_pipeline.sh` drives the whole thing (video → frames → masks → routes).

## Project layout

```
photo-to-mesh/
├── app.py                     # the GUI (single + multi-view tabs, scale, resize)
├── run_gui.sh                 # launch the GUI
├── run_pipeline.sh            # CLI driver for the photogrammetric routes
├── setup.sh                   # uv env + deps (pinned) + model downloads
├── pyproject.toml             # uv-managed deps + ruff config
├── src/
│   ├── mask_sam3.py           # SAM 3 object masking (text/concept prompt)
│   ├── pose_vggt.py           # VGGT poses + point map -> COLMAP-format scene
│   ├── turntable.py           # headless GIF/MP4 turntable for any mesh
│   ├── frames_from_video.py   # video -> sharp frames
│   ├── mesh_units.py          # unit conversions for export (tested in CI)
│   └── common.py
├── routeC_feedforward/
│   ├── run_hunyuan.py         # CLI single-image Hunyuan
│   ├── hy3dgen_compat.py      # shim: aliases hy3dgen.shapegen -> hy3dshape (for 2mv ckpt)
│   └── Hunyuan3D-2.1/         # cloned by `setup.sh routeC` (pinned revision)
├── routeA_photogrammetry/mesh_from_pointmap.py
├── routeB_2dgs/{run_2dgs.sh, apply_masks.py}
├── space/                     # Hugging Face Space demo (see space/DEPLOY.md)
├── tests/                     # unit tests (run in CI)
└── data/{images, masks, output}/
```

## Troubleshooting & gotchas

Recorded while bringing the stack up on an **RTX 5090 (Blackwell, sm_120), 30 GB
RAM, no passwordless sudo** — the fixes are baked into the code/scripts:

- **CUDA wheels & arch**: torch installs from the `cu128` index (override with
  `CUDA_INDEX`); CUDA extension builds read your GPU arch from `nvidia-smi`
  (override with `TORCH_CUDA_ARCH_LIST`, e.g. `8.6` for Ampere).
- **Limited RAM**: the 7.4 GB fp16 checkpoint OOMs a naive `torch.load`. We patch
  `torch.load` to use `mmap=True` **for file paths only** (SAM 3 loads from a file
  object, where mmap is invalid — hence the path guard).
- **SAM 3** must run inside a `torch.autocast(cuda, bfloat16)` context, and its
  outputs are CUDA tensors (`.cpu()` before numpy).
- **Hunyuan offline loading** uses `~/.cache/hy3dgen`, not the standard HF cache;
  don't set `HF_HUB_OFFLINE=1` (its loader needs to resolve the snapshot).
- **Hunyuan3D-2mv** config targets the old `hy3dgen.shapegen.*` package; the 2.1
  repo renamed it to `hy3dshape`. `hy3dgen_compat.py` aliases them in `sys.modules`.
- The 2mv DiT borrows its **VAE from `tencent/Hunyuan3D-2`** — that VAE is fetched too.

## Status

| Piece | State |
|---|---|
| SAM 3 masking | ✅ working (gated weights; `rembg` fallback needs no account) |
| Hunyuan single-image (GUI + CLI) | ✅ working, validated on real photos |
| Hunyuan multi-view (2mv) | ✅ working, validated (1–4 views) |
| Scale / resize / unit export / STL | ✅ working |
| Turntable GIF/MP4 | ✅ working |
| Hunyuan PBR **texture** stage | 🧪 experimental — needs `custom_rasterizer` CUDA build; untested |
| Routes A/B (VGGT / 2DGS) | 🧪 experimental — implemented, not yet run end-to-end |
| GPUs other than RTX 5090 | ❓ should work (arch auto-detect) — [reports welcome](../../issues/new?template=gpu_report.yml) |

## Contributing

GPU compatibility reports, bug fixes, and route validation are all welcome —
see [CONTRIBUTING.md](CONTRIBUTING.md). Lint and tests run in CI (`ruff`,
`shellcheck`, `pytest`).

## License

This project's **code** is released under the **MIT License** (see `LICENSE`).

The **models it downloads at runtime keep their own licenses** — review them before
any commercial or redistribution use:
- **Hunyuan3D-2.1 / 2mv** — Tencent Hunyuan Community License (has usage
  restrictions; not a permissive OSS license).
- **SAM 3** — Meta's SAM license (gated download, research-oriented terms).
- **VGGT** — see its repository for terms.

No model weights are vendored in this repo; `setup.sh` fetches them from their
official sources at pinned revisions.

## Acknowledgements

Built on [Hunyuan3D](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1),
[SAM 3](https://github.com/facebookresearch/sam3),
[VGGT](https://github.com/facebookresearch/vggt),
[2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting), and
[Gradio](https://www.gradio.app/).


## Mobile reference capture preflight

The development branch also includes a multi-source ingestion and review handoff:

1. Ingest multiple video clips and still photos into an isolated job manifest.
2. Inspect selected/rejected frames and their sharpness/timestamp metadata.
3. Run a capture preflight report before reconstruction:

```bash
python src/reference_quality.py data/jobs/chair_scan_01/manifest.json \
  --min-frames 8 --max-gap 3.0 --output data/jobs/chair_scan_01/quality_report.json
```

4. Promote reviewed frames with `src/prepare_reconstruction.py`, then run the
   optional COLMAP wrapper or an existing learned reconstruction route.

The preflight reports capture metadata, not geometric accuracy. Inspect all
sides and important details manually; no metadata-only check can prove full
viewpoint coverage or reveal occluded surfaces. See
[`docs/REFERENCE_INGESTION.md`](docs/REFERENCE_INGESTION.md) and
[`docs/REFERENCE_QUALITY.md`](docs/REFERENCE_QUALITY.md).


Backend selection and model-specific limitations are documented in
[`docs/RECONSTRUCTION_BACKEND_MATRIX.md`](docs/RECONSTRUCTION_BACKEND_MATRIX.md).


## Geometry backend runner

Once the ingestion manifest has been reviewed and frames promoted, the new
runner provides one explicit entry point for the two current geometry engines:

```bash
python src/run_reconstruction.py --backend vggt \\
  --images data/jobs/scan_01/reconstruction_input/images \\
  --scene data/jobs/scan_01/scenes/vggt

python src/run_reconstruction.py --backend colmap \\
  --images data/jobs/scan_01/reconstruction_input/images \\
  --scene data/jobs/scan_01/scenes/colmap --quality HIGH
```

The runner uses separate processes, rejects non-empty output folders, and
checks that a sparse reconstruction was produced. See
[`docs/GEOMETRY_BACKEND_RUNNER.md`](docs/GEOMETRY_BACKEND_RUNNER.md).


## Measured scale calibration

Experimental reconstruction routes may recover shape without absolute scale. The
new `src/scale_calibration.py` utility applies a measured-distance calibration
to a mesh, converts its coordinates to metres, checks agreement between multiple
independent anchors, and writes a JSON audit sidecar. See
[`docs/SCALE_CALIBRATION.md`](docs/SCALE_CALIBRATION.md) for the anchor format,
assumptions, and CLI example. This step does not prove local shape accuracy or
recover hidden surfaces; independent measurements and mesh inspection remain
necessary.

## Mesh integrity checks

Use `python src/mesh_quality.py path/to/asset.glb` to inspect watertightness,
face winding, disconnected components, degenerate and duplicate triangles,
bounds, surface area, and valid volume. Open surfaces are allowed by default;
pass `--require-watertight` for outputs that must be closed solids. See
[`docs/MESH_QUALITY.md`](docs/MESH_QUALITY.md). This is an integrity screen,
not proof of dimensional or shape accuracy.


## Point-cloud alignment

Use `python src/pointcloud_alignment.py --source scan_b.ply --target scan_a.ply --output scan_b_aligned.ply` to refine a roughly aligned source scan against a target with Open3D ICP. The tool records the rigid transform, overlap fitness and inlier RMSE in an audit sidecar. It does not estimate scale; calibrate separately. See [`docs/POINTCLOUD_ALIGNMENT.md`](docs/POINTCLOUD_ALIGNMENT.md).


## Multiway scan registration

When multiple overlapping scans have pairwise source-to-target transforms, combine them with `python src/multiway_registration.py --manifest data/jobs/scan/posegraph.json --output data/jobs/scan/merged.ply`. The Open3D pose-graph optimizer refines all scan poses together, handles uncertain loop-closure edges, and writes a merged voxel-downsampled cloud plus a JSON audit. It requires a connected graph of supplied pairwise transforms; it does not discover matches or correct scale. See [`docs/MULTIWAY_REGISTRATION.md`](docs/MULTIWAY_REGISTRATION.md).


## Global and multiway point-cloud registration

For scans without a known initial pose, use `python src/global_pointcloud_registration.py --source scan_b.ply --target scan_a.ply --output scan_b_aligned.ply` to estimate a coarse FPFH/RANSAC transform and refine it with ICP. Add reviewed pairwise transforms to a connected graph, then run `python src/multiway_registration.py --manifest posegraph.json --output merged.ply` to optimize all scan poses together. Both stages write audit sidecars and preserve the distinction between rigid alignment and metric scale. See [`docs/GLOBAL_POINTCLOUD_REGISTRATION.md`](docs/GLOBAL_POINTCLOUD_REGISTRATION.md) and [`docs/MULTIWAY_REGISTRATION.md`](docs/MULTIWAY_REGISTRATION.md).


## Automated scan-set registration

For a set of overlapping point clouds, `src/register_scan_set.py` now connects global pairwise registration to multiway pose-graph optimization. It registers adjacent scans, optionally attempts explicitly listed loop closures, rejects weak pairwise matches, and preserves pairwise artifacts for review:

    python src/register_scan_set.py \\
      --manifest data/jobs/room/scans.json \\
      --output data/jobs/room/merged.ply \\
      --voxel-size 0.02 --min-fitness 0.15

See [`docs/SCAN_SET_REGISTRATION.md`](docs/SCAN_SET_REGISTRATION.md). Loop closures are user-specified rather than guessed; all alignment remains rigid and requires separate measured scale calibration.

 
## Optional GPU model adapters

The branch now includes worker-side adapters for the other existing model forks:

- src/run_trellis2.py: single-image textured GLB generation with TRELLIS.2 (Linux/NVIDIA GPU; upstream documents at least 24 GB VRAM).
- src/run_sam3d_objects.py: single-image Gaussian-splat PLY generation (upstream documents at least 32 GB VRAM, gated checkpoint access, and a separate SAM License).
- src/run_nerfstudio_export.py: point-cloud, TSDF, or Poisson export from an already trained Nerfstudio config.

See docs/OPTIONAL_MODEL_ADAPTERS.md. These are optional cloud-worker integrations, not Android dependencies. SAM 3D output is a Gaussian-splat PLY, not a normal mesh or XYZ point cloud; TRELLIS.2 single-image output is generative and not metric. Preserve backend provenance and run scale/mesh QA where appropriate.

 
## Unified asset validation

Run the read-only capture, scale, and mesh-integrity report after reconstruction:

    python src/asset_validation_report.py --manifest data/jobs/chair/manifest.json --asset data/jobs/chair/chair_scaled.glb --scale-report data/jobs/chair/chair_scaled.glb.scale.json --output data/jobs/chair/validation.json

Without a valid metre scale sidecar, the report remains review-required. A clean report is a gate for human review, not proof of geometric accuracy. See docs/ASSET_VALIDATION_REPORT.md.

## TripoSR worker adapter

The optional TripoSR adapter invokes the official single-image CLI and exports GLB or OBJ from a separately installed GPU worker. See docs/TRIPOSR_ADAPTER.md. TripoSR is a generative single-view route; use multi-view geometry and measured calibration when dimensional accuracy matters.


## ARCore SessionBundle depth import

The `3d-recon` phone capture fork can be imported with `python src/import_recon_bundle.py --bundle data/captures/session --job-id room_001`. Its selected depth frames can be back-projected into a metre-coordinate PLY with `python src/fuse_recon_depth.py --manifest data/jobs/room_001/manifest.json --output data/jobs/room_001/depth_cloud.ply`. See [the importer guide](docs/RECON_BUNDLE_IMPORT.md) and [depth-fusion guide](docs/ARCORE_DEPTH_FUSION.md). This produces a point cloud, not a mesh, and does not remove ARCore drift.

## VideoIMUCapture sensor metadata

The separate VideoIMUCapture fork records MP4 plus a protobuf3 stream of camera-frame and IMU samples. The vendored upstream schema is `proto/videoimu/recording.proto`. Compile it with grpcio-tools, then run `src/import_videoimu_metadata.py` to create a validated JSON audit of camera intrinsics, OIS/DVS state, exposure/focus metadata, IMU samples and timestamp-neighbour diagnostics. See [the adapter guide](docs/VIDEOIMU_METADATA_IMPORT.md). This does not invent camera poses or yet align protobuf frame numbers to sampled MP4 frames.


## Separate 3d-recon DA3 worker

For the fork's newer depth-edge filtering, frame-aware voxel fusion and optional SAM segment alignment, run the separate worker checkout through `src/run_3drecon_cloud.py`. It converts the worker's packed XYZ/RGB output into a standard PLY and records the original worker metadata:

```bash
python src/run_3drecon_cloud.py \
  --bundle /path/to/session_bundle \
  --recon-repo /path/to/3d-recon \
  --python /path/to/3d-recon/.venv/bin/python \
  --output data/jobs/room_001/da3_cloud.ply \
  --variant small --max-points 900000
```

Generate a SAM segment cache from the same capture in the 3d-recon checkout, then pass it with `--segments`. The adapter explicitly disables implicit cached-segment discovery when no path is supplied, preventing masks from an older scan from being applied accidentally. See [the worker guide](docs/3D_RECON_WORKER.md). The 3d-recon checkout is AGPL-3.0 and remains a separate runtime.

ARCore relocalization now creates separate coordinate-segment IDs. Relocalizing and limited-tracking frames are not promoted by default; depth fusion refuses to mix multiple segments and accepts `--segment-id` to export each one separately. Separate exports still require validated registration before merging.


### VideoIMUCapture synchronized video metadata

The forked VideoIMUCapture writer has now been inspected: it associates Camera2
metadata to encoded MP4 samples using the encoder output-frame counter and a
10-microsecond timestamp join. The new
[src/associate_videoimu_frames.py](src/associate_videoimu_frames.py) adapter
uses that verified frame counter to map metadata to decoded frames, then
checks MP4 presentation-timestamp consistency after estimating a constant
clock-origin offset. It refuses invalid indices and reports frames without
metadata. See [the frame-association guide](docs/VIDEOIMU_FRAME_ASSOCIATION.md).
This requires the original, untrimmed paired MP4 and ffprobe; it does not
integrate IMU samples into camera poses.


### VideoIMUCapture IMU quality audit

[src/analyze_videoimu_imu.py](src/analyze_videoimu_imu.py) audits raw IMU sample
cadence, timestamp gaps, advertised-versus-measured rate, Android accuracy
flags, per-axis vector statistics, and Allan deviation when sampling is
sufficiently uniform. It does not integrate sensor values into poses or
invent calibrated noise parameters. See
[the IMU quality guide](docs/VIDEOIMU_IMU_QUALITY.md).


ARCore raw-depth confidence is also preserved when a SessionBundle includes a per-keyframe `depth_confidence` (or `confidence`) PNG. Use `--min-confidence 128` in `src/fuse_recon_depth.py` to filter low-confidence samples; this requires aligned confidence images for all selected depth frames.

### Conservative GLB packaging

`src/optimize_glb.py` wraps the forked glTF-Transform CLI with geometry simplification, quantization, mesh compression, welding and scene flattening disabled by default. It validates the candidate GLB before publishing it. Lossy WebP texture compression is an explicit opt-in with `--webp`. See [docs/GLB_OPTIMIZATION.md](docs/GLB_OPTIMIZATION.md).

### Strata:3D capture import

`src/import_strata_capture.py` imports Strata:3D capture folders and ZIP exports, supporting both CameraX v2 photo datasets and ARCore v1 pose/depth/confidence datasets. Version 2 preserves orientation metadata without inventing camera poses; version 1 converts raw `.d16`/`.c8` payloads into the existing depth-fusion input format. See [docs/STRATA_CAPTURE_IMPORT.md](docs/STRATA_CAPTURE_IMPORT.md).

### Mobile GLB preview

A phone-friendly local GLB viewer is available at [web/preview](web/preview/) using the forked Model Viewer component. It supports touch orbit/pan/zoom, reset, optional auto-rotation and full-screen. The GLB stays local in the browser; only the viewer component is loaded from Google's CDN. See [docs/MOBILE_PREVIEW.md](docs/MOBILE_PREVIEW.md).

## Mobile 3D Studio UI

A phone-first browser studio prototype is available at [web/studio](web/studio/). It provides an overview/library, capture-mode selection, local photo/video/ZIP selection and review cards, local project drafts, a touch-enabled local GLB workspace, and responsive desktop/mobile navigation. It is explicitly a UI prototype: reconstruction, uploads, GPU jobs and exports are not yet connected. See [docs/MOBILE_STUDIO_UI.md](docs/MOBILE_STUDIO_UI.md) for its API integration contract and smoke-test checklist.


## Persistent mobile studio API

A first FastAPI backend is available in [backend/studio_api.py](backend/studio_api.py). It persists projects and asset metadata, streams and hashes uploads to storage outside the web root, and exposes project/asset/job status endpoints. Reconstruction jobs are queued for the separate worker and expose actual queued/running/completed/failed states; no GPU progress is simulated. See [docs/STUDIO_API.md](docs/STUDIO_API.md) for local startup, API routes, security requirements, and worker integration boundaries.


## Mobile studio worker

The API can now queue still-photo and video-based reconstruction jobs. Start the API and a separate worker against the same `STUDIO_DATA_ROOT`:

```bash
STUDIO_ALLOW_INSECURE=1 STUDIO_DATA_ROOT=./studio_data uvicorn backend.studio_api:app --host 127.0.0.1 --port 8000
STUDIO_ALLOW_INSECURE=1 STUDIO_DATA_ROOT=./studio_data python -m backend.worker
```

The worker supports COLMAP and VGGT sparse reconstruction, a direct MapAnything multi-view route that produces a dense GLB using the Apache-licensed checkpoint, and a TripoSR single-image generative GLB route. COLMAP/VGGT/MapAnything accept at least two supported still photos or one video clip; TripoSR accepts one still photo. It records actual queued/running/completed/failed states, captures a log and applies a process timeout. Configure the corresponding engine environment on the worker. Video uploads are sampled with the existing FFmpeg ingestion pipeline and promoted through its manifest; depth fusion, TRELLIS.2/SAM 3D jobs, scale calibration and fabrication-validated export remain separate stages. Install FFmpeg/ffprobe on the worker for video projects. Do not expose tokenless development mode outside loopback; use the authentication and TLS guidance in [docs/STUDIO_API.md](docs/STUDIO_API.md).


## MapAnything direct multi-view adapter

The worker offers a direct `mapanything` route using the existing `remynopse-del/map-anything` fork's `scripts/demo_colmap.py` interface. It runs the `facebook/map-anything-apache` checkpoint and requests both the COLMAP-format export and `dense_mesh.glb`. The adapter loads the GLB with Trimesh and checks that it contains finite, non-empty geometry before exposing a download. Configure `MAPANYTHING_REPO` and `MAPANYTHING_PYTHON` on the worker. This route does not require a prior COLMAP run; it is a separate feed-forward multi-view path. The generated GLB is a reconstruction result, not a fabrication-certified mesh: verify scale, occlusions, topology and thin features.


For TripoSR, configure `TRIPOSR_REPO` and `TRIPOSR_PYTHON`; this route accepts one still photo and produces a plausible, normalized-space AI mesh. It is not metric and unseen surfaces are inferred, so use multi-view reconstruction for accurate dimensions.
