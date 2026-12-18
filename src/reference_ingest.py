#!/usr/bin/env python
"""Multi-clip reference ingestion with isolated job folders and a traceable manifest.

Example:
    python src/reference_ingest.py clip_a.mp4 clip_b.mp4 --job-id chair_scan_01
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

def _probe_start_time(video: Path) -> float:
    """Return container start time, falling back to zero if ffprobe cannot report it."""
    if not shutil.which("ffprobe"):
        return 0.0
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=start_time",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
        check=True, capture_output=True, text=True,
    )
    try:
        return max(0.0, float(result.stdout.strip()))
    except (TypeError, ValueError):
        return 0.0


def _sharpness(image_path: Path) -> float:
    import cv2  # type: ignore
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return 0.0
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def _dhash(image_path: Path) -> str:
    import cv2  # type: ignore
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return ""
    small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    return "".join(f"{sum((int(small[y, x] > small[y, x + 1]) << x) for x in range(8)):02x}"
                   for y in range(8))


def _hamming_hex(left: str, right: str) -> int:
    if len(left) != len(right) or not left or any(ch not in "0123456789abcdefABCDEF" for ch in left + right):
        raise ValueError("Perceptual hashes must be equal-length hexadecimal strings.")
    return sum((int(a, 16) ^ int(b, 16)).bit_count() for a, b in zip(left, right))


def _extract_sampled(video: Path, output_dir: Path, fps: float) -> list[Path]:
    """Extract a regular frame sample to a temporary directory."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg was not found on PATH; install FFmpeg before ingesting videos.")
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = output_dir / "sample_%06d.jpg"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-vf", f"fps={fps}", "-q:v", "2", str(pattern)],
        check=True, capture_output=True,
    )
    return sorted(output_dir.glob("sample_*.jpg"))


def ingest_references(
    videos: list[str | Path] | None,
    job_dir: str | Path,
    *,
    photos: list[str | Path] | None = None,
    fps: float = 2.0,
    max_frames_per_clip: int = 60,
    window: int = 3,
    min_sharpness: float = 0.0,
    duplicate_distance: int = 2,
) -> dict:
    """Ingest multiple clips into one isolated job and write manifest.json.

    Within each temporal window, the sharpest frame is retained. Frames below
    min_sharpness or perceptual duplicates are recorded but not copied.
    """
    videos = videos or []
    photos = photos or []
    if not videos and not photos:
        raise ValueError("Provide at least one video clip or photo.")
    if not math.isfinite(fps) or fps <= 0 or max_frames_per_clip < 1 or window < 1:
        raise ValueError("fps, max_frames_per_clip, and window must be positive finite values.")
    if not math.isfinite(min_sharpness) or min_sharpness < 0:
        raise ValueError("min_sharpness must be a non-negative finite value.")
    if not 0 <= duplicate_distance <= 64:
        raise ValueError("duplicate_distance must be between 0 and 64.")
    sources = [Path(v).expanduser().resolve() for v in videos]
    photo_sources = [Path(p).expanduser().resolve() for p in photos]
    missing = [str(p) for p in sources + photo_sources if not p.is_file()]
    if missing:
        raise FileNotFoundError("Video file(s) not found: " + ", ".join(missing))

    root = Path(job_dir).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Job directory is not empty; refusing to mix jobs: {root}")
    root.mkdir(parents=True, exist_ok=True)
    frames_root = root / "frames"
    frames_root.mkdir(exist_ok=True)
    manifest = {
        "schema_version": 1,
        "job_id": root.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sampling_fps": fps,
        "sources": [],
        "frames": [],
    }
    seen_hashes: list[str] = []
    global_index = 0

    with tempfile.TemporaryDirectory(prefix="reference-ingest-") as temp:
        temp_root = Path(temp)
        for clip_index, source in enumerate(sources, start=1):
            clip_id = f"clip_{clip_index:03d}"
            source_start = _probe_start_time(source)
            sampled_dir = temp_root / clip_id
            sampled = _extract_sampled(source, sampled_dir, fps)
            clip_frames = []
            for frame_index, path in enumerate(sampled):
                clip_frames.append({
                    "path": path,
                    "frame_index": frame_index,
                    "timestamp_seconds": round(source_start + frame_index / fps, 6),
                    "sharpness": _sharpness(path),
                })

            candidates = []
            for offset in range(0, len(clip_frames), window):
                group = clip_frames[offset:offset + window]
                best = max(group, key=lambda item: item["sharpness"])
                candidates.append(best)
            if len(candidates) > max_frames_per_clip:
                step = len(candidates) / max_frames_per_clip
                candidates = [candidates[int(i * step)] for i in range(max_frames_per_clip)]
            chosen = {item["frame_index"] for item in candidates}

            source_record = {
                "clip_id": clip_id,
                "source_type": "video",
                "source_path": str(source),
                "source_name": source.name,
                "source_start_seconds": source_start,
                "sampled_frame_count": len(sampled),
                "selected_frame_count": 0,
            }
            manifest["sources"].append(source_record)

            for item in clip_frames:
                path = item["path"]
                reason = None
                dhash = _dhash(path)
                if item["frame_index"] not in chosen:
                    reason = "not_sharpest_in_window_or_over_frame_limit"
                elif not dhash:
                    reason = "unreadable_image"
                elif item["sharpness"] < min_sharpness:
                    reason = "below_min_sharpness"
                elif any(_hamming_hex(dhash, old) <= duplicate_distance for old in seen_hashes):
                    reason = "perceptual_duplicate"
                if reason is None:
                    global_index += 1
                    destination = frames_root / f"ref_{global_index:05d}_{clip_id}_f{item['frame_index']:06d}.jpg"
                    shutil.copy2(path, destination)
                    seen_hashes.append(dhash)
                    source_record["selected_frame_count"] += 1
                    output_path = str(destination.relative_to(root))
                else:
                    output_path = None
                manifest["frames"].append({
                    "clip_id": clip_id,
                    "source_type": "video",
                    "source_name": source.name,
                    "frame_index": item["frame_index"],
                    "timestamp_seconds": item["timestamp_seconds"],
                    "sharpness": round(item["sharpness"], 4),
                    "perceptual_hash": dhash,
                    "selected": reason is None,
                    "rejection_reason": reason,
                    "output_path": output_path,
                })

    # Still photos join the same frame pool and manifest as video-derived frames.
    for photo_index, source in enumerate(photo_sources, start=1):
        photo_id = f"photo_{photo_index:03d}"
        sharpness = _sharpness(source)
        dhash = _dhash(source)
        reason = None
        if not dhash:
            reason = "unreadable_image"
        elif sharpness < min_sharpness:
            reason = "below_min_sharpness"
        elif any(_hamming_hex(dhash, old) <= duplicate_distance for old in seen_hashes):
            reason = "perceptual_duplicate"
        output_path = None
        if reason is None:
            global_index += 1
            suffix = source.suffix.lower() or ".jpg"
            destination = frames_root / f"ref_{global_index:05d}_{photo_id}{suffix}"
            shutil.copy2(source, destination)
            seen_hashes.append(dhash)
            output_path = str(destination.relative_to(root))
        manifest["sources"].append({
            "clip_id": photo_id,
            "source_type": "photo",
            "source_path": str(source),
            "source_name": source.name,
            "source_start_seconds": None,
            "sampled_frame_count": 1,
            "selected_frame_count": int(reason is None),
        })
        manifest["frames"].append({
            "clip_id": photo_id,
            "source_type": "photo",
            "source_name": source.name,
            "frame_index": 0,
            "timestamp_seconds": None,
            "sharpness": round(sharpness, 4),
            "perceptual_hash": dhash,
            "selected": reason is None,
            "rejection_reason": reason,
            "output_path": output_path,
        })

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="*", help="zero or more video files")
    parser.add_argument("--photos", nargs="*", default=[], help="still photos to include in the same job")
    parser.add_argument("--job-id", required=True, help="unique job folder name")
    parser.add_argument("--output", default="data/jobs", help="parent directory for jobs")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--max-frames-per-clip", type=int, default=60)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--min-sharpness", type=float, default=0.0)
    parser.add_argument("--duplicate-distance", type=int, default=2)
    args = parser.parse_args()
    if Path(args.job_id).name != args.job_id or args.job_id in {"", ".", ".."}:
        parser.error("--job-id must be a simple folder name, not a path")
    result = ingest_references(
        args.videos, Path(args.output) / args.job_id, photos=args.photos, fps=args.fps,
        max_frames_per_clip=args.max_frames_per_clip, window=args.window,
        min_sharpness=args.min_sharpness, duplicate_distance=args.duplicate_distance,
    )
    selected = sum(frame["selected"] for frame in result["frames"])
    print(f"Job {result['job_id']}: selected {selected}/{len(result['frames'])} frames")
    print(f"Manifest: {Path(args.output) / args.job_id / 'manifest.json'}")


if __name__ == "__main__":
    main()
