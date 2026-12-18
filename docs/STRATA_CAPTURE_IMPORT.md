# Strata:3D capture import

The importer accepts either a Strata:3D capture folder or the exported ZIP.
It supports the upstream \`strata3d-capture\` format versions 1 and 2.

## Run

    python -m src.import_strata_capture --capture /path/to/capture-folder --job-id statue_001
    python -m src.import_strata_capture --capture /path/to/exported-capture.zip --job-id statue_002

The result is a standard project job manifest that can be reviewed and passed
to the existing reconstruction preparation workflow.

## Version 2 — CameraX

- Imports full-resolution JPEGs, per-frame pinhole intrinsics, timestamps,
  sharpness, exposure/focus metadata, sensor orientation quaternion and
  clockwise display rotation.
- Preserves the capture-level object tap and device metadata.
- Does not invent camera poses. COLMAP/VGGT or another SfM backend must
  estimate them from the images.
- The device orientation quaternion is retained as sensor evidence only; it
  is not silently converted into a camera pose prior.

## Version 1 — ARCore

- Imports camera-to-world quaternion/translation in metres, camera intrinsics,
  tracking state, raw depth and optional raw-depth confidence.
- Converts the little-endian uint16-millimetre \`.d16\` depth payload into a
  16-bit PNG and the uint8 \`.c8\` confidence payload into an 8-bit PNG, so the
  existing metric depth fusion stage can consume them.
- Paused/stopped tracking frames are preserved but not selected. If tracking
  resumes after an interruption, a new coordinate segment is started. This
  conservative split prevents accidental fusion across a potentially reset
  ARCore world frame.
- The raw depth/confidence dimensions and byte counts are checked before
  conversion.

## Safety and limitations

- Damaged JSONL lines and missing/unreadable images are skipped and reported.
  Invalid timestamps, duplicate/non-increasing frame indices, invalid
  intrinsics, malformed poses and raw depth byte-count mismatches fail the
  import.
- ZIP member paths and directory paths are checked against traversal.
- Intrinsics must match the stored image dimensions. The image is not rotated
  or rescaled; \`rotationDegrees\` is preserved as metadata because the
  intrinsics describe the stored image.
- Version 2 has no ARCore depth or world pose. Version 1 pose/depth accuracy
  inherits the original device's ARCore tracking and calibration.
- Strata:3D is AGPL-3.0-or-later. This importer reads its documented capture
  format and does not copy Strata application source into this repository.
