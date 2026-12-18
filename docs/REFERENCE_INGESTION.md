# Multi-clip reference ingestion

The new ingestion utility creates a self-contained job directory for one or more video references. It does not change the existing `frames_from_video.py` or `run_pipeline.sh` behavior.

## Example

```bash
source .venv/bin/activate
python src/reference_ingest.py   /path/to/turntable_front.mp4   /path/to/turntable_back.mp4   --job-id object_scan_001   --fps 2   --max-frames-per-clip 60   --window 3   --output data/jobs
```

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

Each sampled frame has a record containing its source clip ID/name, sampled frame index, estimated source timestamp, sharpness score, perceptual hash, selection status, rejection reason, and relative output path when selected. Source records include sampled and selected frame counts.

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
