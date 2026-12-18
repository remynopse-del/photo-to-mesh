# Importing 3d-recon Android capture bundles

The account fork `remynopse-del/3d-recon` provides a phone-side capture application and a versioned `SessionBundle` format. Its Android client writes a `bundle.json` beside `images/` and optional `depth/` assets. Keyframes carry nanosecond timestamps, world-from-camera pose, calibrated intrinsics, tracking state, blur score, exposure clipping and optional aligned depth maps.

This project imports that bundle without copying upstream Android source or silently treating sensor metadata as ordinary image metadata.

## Import

Pull a capture bundle from the phone, then:

```bash
python src/import_recon_bundle.py \
  --bundle data/captures/bundle_<uuid> \
  --job-id room_001 \
  --output data/jobs

python src/reference_quality.py data/jobs/room_001/manifest.json
python src/prepare_reconstruction.py data/jobs/room_001/manifest.json --all-selected
```

The importer copies images and optional depth PNGs into an isolated job folder and writes the standard review manifest. Sensor evidence is preserved under each frame's `sensor_metadata` and session-level `capture` fields.

## Safety and coordinate checks

- Accepts schema version 1 only.
- Requires the canonical right-handed, Y-up, camera-forward -Z coordinate frame.
- Checks every world-from-camera rotation for finite values, approximate orthonormality and determinant +1. Mirrored or scaled transforms are rejected.
- Requires strictly increasing keyframe timestamps and safe relative image/depth paths contained within the source bundle.
- A keyframe marked `relocalizing` is rejected because its pose is not trusted. The next `normal` keyframe starts a new `coordinate_segment`; later normal frames remain usable in that segment until another relocalization.
- Frames marked `limited` are preserved for review but not selected for reconstruction by default.
- Every frame carries `sensor_metadata.coordinate_segment`, and the manifest lists segment counts. Segment IDs describe independent ARCore world frames; they are not a registration between those frames.
- Blur and exposure clipping remain visible review signals. The defaults do not automatically discard merely soft frames.

## What this does not do

The importer preserves pose, intrinsics, depth and reference measurements; it does **not** yet fuse ARCore depth maps or use the stored poses as COLMAP/VGGT camera priors. The existing reconstruction handoff currently stages reviewed RGB images. Do not claim that the geometry backend has consumed the sensor data just because the metadata is present.

The bundle's VIO scale prior and tape measurements are retained as evidence, but they are not automatically applied to a generated mesh: that requires a verified coordinate transform between the reconstruction output and the capture world frame.

## Upstream projects and licensing

- [3d-recon fork](https://github.com/remynopse-del/3d-recon): AGPL-3.0; it includes Android capture, pose/depth-aware reconstruction experiments and a documented coordinate convention.
- [VideoIMUCapture fork](https://github.com/remynopse-del/VideoIMUCapture): a separate Camera2/protobuf capture route with synchronized video and IMU metadata. It is not the same wire format as 3d-recon's JSON SessionBundle.
- [Splatman fork](https://github.com/remynopse-del/Splatman): Android Gaussian-splat capture/viewer; its current README describes an offline FOSS build.
- [Strata-3D fork](https://github.com/remynopse-del/Strata-3D): Android photogrammetry scanner and multi-format viewer; AGPL-3.0 and includes OpenMVS (AGPL-3.0).

These projects are integration references and separate forks, not dependencies installed by this Python project. Review each upstream and third-party license before combining or redistributing components.
