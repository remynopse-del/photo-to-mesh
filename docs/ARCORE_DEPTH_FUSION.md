# Metric point-cloud fusion from 3d-recon depth

The forked 3d-recon Android client writes ARCore depth maps as 16-bit grayscale PNG, with each pixel storing millimetres along the camera principal axis (camera-space Z), not radial distance along the pixel ray. This is confirmed by the [ARCore Depth API guide](https://developers.google.com/ar/develop/java/depth/developer-guide#understand_depth_values) and [ARCore frame reference](https://developers.google.com/ar/reference/java/com/google/ar/core/Frame.html#acquireDepthImage16Bits). Its SessionBundle stores per-keyframe world-from-camera rotation/translation and intrinsics for the saved RGB image. The importer preserves those records; this worker now back-projects the depth pixels into the capture's world frame.

## Run

```bash
python src/import_recon_bundle.py \
  --bundle data/captures/bundle_<uuid> \
  --job-id room_001 --output data/jobs

python src/fuse_recon_depth.py \
  --manifest data/jobs/room_001/manifest.json \
  --output data/jobs/room_001/arcore_depth_cloud.ply \
  --stride 2 --max-depth-m 8 --voxel-size-m 0.01 --min-confidence 128

# If the capture relocalized, export each coordinate segment separately:
python src/fuse_recon_depth.py \
  --manifest data/jobs/room_001/manifest.json \
  --output data/jobs/room_001/arcore_segment_1.ply \
  --segment-id 1
```

The output is a binary little-endian PLY point cloud in metres, plus a `.fusion.json` audit report. The intrinsics are scaled from the saved RGB resolution to the lower-resolution depth PNG before unprojection. The camera convention is right-handed, Y-up, camera-forward -Z; positive depth is therefore represented as negative camera Z and image-down is negative camera Y.

## Quality and limitations

- Only manifest frames marked selected and carrying a depth map are fused.
- Relocalizing frames and limited-tracking frames are not selected. The first normal frame after relocalization starts a new coordinate segment.
- Fusion refuses to combine selected depth frames from multiple coordinate segments. Pass `--segment-id` to export one segment at a time; independently exported segments still need a validated registration before they can be merged.
- Zero depth is invalid; samples beyond `--max-depth-m` are omitted.
- If the SessionBundle provides an aligned 8-bit grayscale `depth_confidence` (or `confidence`) path per keyframe, the importer preserves it and the fusion worker can filter pixels with `--min-confidence 0..255`. A positive threshold requires a confidence map on every selected depth frame. Confidence dimensions must exactly match the depth map. The report records candidate and accepted point counts. This follows ARCore Raw Depth's paired depth/confidence design; raw depth can be sparse, and confidence zero means no estimate.
- If no confidence map is present, default fusion remains backward-compatible and does not infer confidence from depth values. Do not treat a generated full-depth image as equivalent to a raw depth plus confidence pair.
- `--stride` trades density for memory/time. `--voxel-size-m` averages points and colors in each voxel.
- This is direct depth back-projection, not photogrammetric multi-view stereo. It does not correct ARCore drift, depth bias, rolling shutter, moving objects, or miscalibrated intrinsics.
- No surface mesh is produced. Use the point cloud as geometry evidence and run independent measured-dimension checks before treating its dimensions as ground truth.

The fusion stage is deliberately separate from COLMAP/VGGT. It consumes the phone's actual depth and pose records; the image-only backends do not automatically use these records as priors. Separate segment PLYs are not in a shared coordinate frame merely because they came from one capture session.


## Raw depth confidence

ARCore Raw Depth returns a depth image and a matching confidence image. This
project now imports an optional per-keyframe `depth_confidence` (or
`confidence`) image when the SessionBundle supplies one. The confidence PNG
must be single-channel 8-bit grayscale and match the depth-map dimensions.
Use `--min-confidence 128` as an example threshold; tune it against the
capture/device and inspect the point-count change rather than assuming one
threshold is universally optimal. A positive threshold fails closed if any
selected depth frame lacks its confidence map.

This is a quality filter, not a calibration correction. It cannot remove
systematic depth bias, ARCore pose drift, dynamic-scene errors, or bad
intrinsics.
