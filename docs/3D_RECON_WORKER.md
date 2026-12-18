# 3d-recon DA3 worker adapter

This project now has an orchestration adapter for the separate `remynopse-del/3d-recon` checkout. It runs that fork's own `scripts/capture/da3_cloud.py` worker and converts its packed XYZ/RGB output into a standard binary PLY. The reconstruction code is not copied into this MIT repository.

## Prepare the separate worker

Clone/fetch the user's 3d-recon fork and install its own environment as described by that repository. The worker requires the DA3 model dependencies and checkpoint; the phone app and Android client are not runtime dependencies of this adapter.

Optional SAM segmentation is a separate cached step:

```bash
cd /path/to/3d-recon
PYTHONPATH=harness python scripts/capture/sam_masks.py \
  /path/to/session_bundle /path/to/session_segments.npz
```

## Run from this project

```bash
python src/run_3drecon_cloud.py \
  --bundle /path/to/session_bundle \
  --recon-repo /path/to/3d-recon \
  --python /path/to/3d-recon/.venv/bin/python \
  --output data/jobs/room_001/da3_cloud.ply \
  --variant small --max-points 900000
```

To enable per-object segment alignment, pass the label cache generated from this exact bundle with `--segments /path/to/session_segments.npz`. To reuse a matching precomputed DA3 depth cache, pass `--depth-cache`. The adapter always explicitly disables the worker's implicit `out/segments.npz` auto-discovery when no cache is supplied, preventing stale labels from another capture being applied accidentally.

## What this does and does not guarantee

- Uses the fork's frame-aware depth-edge filtering, pose-based projection, voxel fusion and optional SAM segment alignment.
- Converts the worker's packed float32 XYZ plus uint8 RGB stream into PLY and checks the binary byte count against its metadata.
- Keeps the upstream worker metadata and logs in a JSON sidecar.
- Does not prove metric accuracy or fix a bad capture pose graph. Check dimensions against known measurements.
- Does not install or run GPU dependencies on Android. Run it in the separate worker environment.
- The upstream 3d-recon project is AGPL-3.0. This adapter executes a separate checkout and does not vendor its code; review the AGPL obligations before distributing a combined or network-hosted service.
