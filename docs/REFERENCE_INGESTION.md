# Multi-clip reference ingestion

The new ingestion utility creates a self-contained job directory for one or more video references. It does not change the existing `frames_from_video.py` or `run_pipeline.sh` behavior.

## Example

```bash
source .venv/bin/activate
python src/reference_ingest.py \
  /path/to/turntable_front.mp4 \
  /path/to/turntable_back.mp4 \
  --photos /path/to/front.jpg /path/to/detail.png \
  --job-id object_scan_001 \
  --fps 2 \
  --max-frames-per-clip 60 \
  --window 3 \
  --output data/jobs
```

Still photos can be supplied with `--photos`; they are added to the same manifest and deduplicated against video-derived frames. A photo-only job is also valid:

\`\`\`bash
python src/reference_ingest.py --photos front.jpg side.jpg back.jpg --job-id photo_scan_001
\`\`\`

The result is written to `data/jobs/object_scan_001/`:

```text
object_scan_001/
  manifest.json
  frames/
    ref_00001_clip_001_f000000.jpg
    ref_00002_clip_001_f000003.jpg
    ref_00003_clip_002_f000001.jpg
```

## Manifest

Each reference has a record containing its source ID/type/name, frame index, timestamp when applicable, sharpness score, perceptual hash, selection status, rejection reason, and relative output path when selected. Still-photo timestamps are null because no capture timestamp normalization is performed yet. Source records include sampled and selected frame counts.

Timestamps are calculated from the container start time (when ffprobe is installed) plus sampled-frame index divided by the requested sampling FPS. They are sampling timestamps, not guaranteed camera exposure timestamps; variable-frame-rate media and unusual edit lists can introduce small timing differences.

## Selection behavior

- FFmpeg samples each clip independently at the requested FPS.
- Within each group of `--window` sampled frames, the sharpest is selected.
- `--max-frames-per-clip` caps the selected candidates for each clip.
- Optional `--min-sharpness` rejects candidates below a user-chosen Laplacian variance threshold. The default is zero because sharpness scales with image content/resolution.
- A perceptual difference hash removes near-duplicate selected frames across all clips. `--duplicate-distance` defaults to two differing bits.
- Rejected candidates remain in the manifest for auditability; only selected images are copied to the job's `frames/` folder.

## Safety and isolation

The utility refuses to reuse a non-empty job directory, validates all source files before creating the job, writes unique deterministic frame names, and never deletes or modifies source clips. Use a new `--job-id` for each capture session.

## Current limitations

This is a first ingestion stage, not a full capture-review UI. It does not yet score viewpoint coverage, detect moving objects, correct rolling shutter, or guarantee that selected frames are suitable for photogrammetry. The user should review the manifest and frames before starting a GPU reconstruction. Multi-clip ingestion is not yet wired into the legacy reconstruction shell pipeline.


## Review gate and reconstruction handoff

Ingestion deliberately does not launch GPU work automatically. First inspect the manifest and the selected frames. To promote every frame accepted by the ingestion filters:

```bash
python src/prepare_reconstruction.py data/jobs/object_scan_001/manifest.json --all-selected
```

Or promote only reviewed zero-based manifest record indices:

```bash
python src/prepare_reconstruction.py data/jobs/object_scan_001/manifest.json --include 0 5 8
```

The script creates `reconstruction_input/images/` and `reconstruction_input.json`. It refuses to overwrite a non-empty output folder, rejects frames marked as rejected by ingestion, and checks that frame paths remain inside the job directory.

The prepared images can be passed to the existing VGGT stage:

```bash
python src/pose_vggt.py \
  --images data/jobs/object_scan_001/reconstruction_input/images \
  --scene data/jobs/object_scan_001/scene
```

This handoff is a file-level integration with the existing VGGT script; it does not yet launch the complete mesh/export pipeline or provide a visual review page. For now, choose indices by inspecting `manifest.json` and the frame files.


## Optional classical photogrammetry baseline (COLMAP)

For a second reconstruction route, install COLMAP separately on the processing worker and run:

```bash
python src/run_colmap.py \
  --images data/jobs/object_scan_001/reconstruction_input/images \
  --workspace data/jobs/object_scan_001/colmap \
  --quality HIGH \
  --data-type VIDEO
```

COLMAP's automatic reconstructor performs feature extraction/matching, sparse camera/point reconstruction, and dense multi-view reconstruction where supported by the installed build and hardware. The wrapper refuses to overwrite a non-empty workspace and does not alter the reviewed source images.

Use this as a classical baseline to compare against VGGT. It is optional: it is not installed by this project change and is not expected to run on the Android phone itself. COLMAP can fail when images have too little overlap, little texture, motion, reflections, or inconsistent exposure. It is a reconstruction backend, not a guarantee of a complete watertight object.
