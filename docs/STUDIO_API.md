# Form3D Studio API

The first persistent backend boundary for the mobile studio lives in `backend/studio_api.py`.

## Start locally

Install the project and API dependencies:

```bash
python -m pip install -e .
STUDIO_ALLOW_INSECURE=1 STUDIO_DATA_ROOT=./studio_data \
  uvicorn backend.studio_api:app --host 127.0.0.1 --port 8000
```

Tokenless mode is intentionally restricted by configuration to an explicit development opt-in. Bind to loopback only. For a deployment, set a strong `STUDIO_API_TOKEN`, use HTTPS at a trusted reverse proxy, and send the token from a trusted client or proxy. Do not embed the token in the browser UI.

## API

- `GET /api/v1/health` — liveness.
- `POST /api/v1/projects` — create a project.
- `GET /api/v1/projects` — list projects and asset counts.
- `GET /api/v1/projects/{id}` — project summary and jobs.
- `POST /api/v1/projects/{id}/assets` — multipart upload.
- `GET /api/v1/projects/{id}/assets` — asset metadata.
- `GET /api/v1/projects/{id}/assets/{asset_id}/download` — authorized asset download.
- `POST /api/v1/projects/{id}/reconstruction-jobs` — create a worker-gated job record.
- `GET /api/v1/jobs/{id}` — inspect job status.
- `GET /api/v1/jobs/{id}/artifacts/dense_mesh.glb` — authenticated MapAnything GLB download after the job completes.

The current backend persists projects, assets and job records in SQLite. Asset bytes are stored outside the web root under `STUDIO_DATA_ROOT`. Filenames on disk are generated UUIDs; the original filename is metadata only. Uploads are streamed in 1 MiB chunks, SHA-256 hashed, size limited (512 MiB default), extension allowlisted, and checked against basic file signatures for JPEG/PNG/WebP/MP4/MOV/ZIP. Sensor sidecar extensions are accepted as opaque metadata and must be parsed by the relevant importer before use.

ZIP bundles are stored but **not extracted by the API**. Pass them to a sandboxed importer after adding archive entry-count, expanded-size, path-traversal and symlink checks. Do not execute content from uploaded archives.

## Job semantics (important)

The API creates `queued` jobs for COLMAP, VGGT, MapAnything and TripoSR. TripoSR accepts one supported still photo; the multi-view engines require at least two. COLMAP/VGGT/MapAnything require at least two JPG/JPEG/PNG still images or one video clip; TripoSR requires one still image. The browser project card can submit a job and poll its real status. Run the worker separately with `python -m backend.worker` (continuous polling) or `python -m backend.worker --once`. It atomically claims one queued job using a SQLite immediate transaction, stages uploaded photos/videos in an isolated per-job directory and sends video clips through FFmpeg frame sampling, sharpness/duplicate filtering and manifest-based frame promotion, invokes a fixed adapter argument list (never a user-provided shell command), applies a timeout, captures a worker log and marks jobs `completed` only after validating their expected output report/artifact. Failures become `failed` with a concise error. The job detail endpoint includes a result manifest after success. COLMAP/VGGT completion means a sparse reconstruction workspace, not a watertight or metrically calibrated mesh. MapAnything generates a dense GLB using its Apache-2.0 checkpoint; the adapter checks finite, non-empty geometry but does not certify dimensional accuracy or printability. Depth fusion, TRELLIS.2 and SAM 3D are not dispatched by this worker. Video frame sampling requires FFmpeg and ffprobe on the worker; sampled timestamps are approximate for variable-frame-rate sources.

The API accepts `colmap`, `vggt`, `mapanything` and `triposr`. COLMAP/VGGT run the reviewed-image sparse reconstruction orchestrator. MapAnything runs the direct multi-view demo and requires `MAPANYTHING_REPO` plus `MAPANYTHING_PYTHON` on the worker.

## Security and deployment requirements before internet exposure

- Configure authentication and TLS; tokenless mode is for loopback development only.
- Add per-user/project authorization and quotas before multi-user use.
- Add reverse-proxy request body limits, rate limits and upload timeouts.
- Keep upload storage outside the web root and on a quota-controlled volume.
- Add malware scanning and robust media decoding in an isolated worker.
- Add resumable multipart/chunk upload for large mobile videos.
- Add retention/deletion policy and backups for SQLite metadata.
- Do not expose raw filesystem paths or worker logs to clients.
- Keep model weights, credentials and GPU workers off the mobile client.

## Tests

The test suite includes API upload/job/artifact tests, worker queue/staging/video-promotion tests, MapAnything and TripoSR adapter/worker tests, and mobile UI structure checks. Run all tests with:

```bash
pytest -q
```

The tests are committed but have not yet been executed in this environment. The CI workflow installs the API dependencies and will run the test suite when GitHub Actions starts a run.


## Worker requirements

- The API and worker must share the same `STUDIO_DATA_ROOT` and SQLite database.
- Install COLMAP on the worker and set `COLMAP_EXECUTABLE` if its binary is not named `colmap`.
- VGGT requires its own Python environment and accessible checkpoint.
- MapAnything requires the user fork checkout plus `MAPANYTHING_REPO=/path/to/map-anything` and `MAPANYTHING_PYTHON=/path/to/mapanything/python`. Install its dependencies and use the Apache-2.0 checkpoint selected by the adapter.
- TripoSR requires `TRIPOSR_REPO=/path/to/TripoSR` and `TRIPOSR_PYTHON=/path/to/triposr/python`; optionally set `TRIPOSR_MODEL_ID` and `TRIPOSR_DEVICE`.
- Install FFmpeg and ffprobe for video jobs. Default sampling is 2 frames/second and at most 60 selected frames per clip; tune with `STUDIO_VIDEO_FPS` and `STUDIO_MAX_FRAMES_PER_CLIP`. Variable-frame-rate timestamps are estimated and may be approximate.
- Multi-view jobs accept at least two JPG/JPEG/PNG still images or one video clip. TripoSR accepts one still image; it is generative and non-metric.
- ZIP bundles are stored but not extracted by this worker. Depth maps and sensor metadata require their dedicated import/fusion routes and are not yet part of the worker job path.
- Start only one worker per SQLite-backed data root for this initial implementation. Atomic claims prevent duplicate simultaneous claims, but lease recovery, heartbeats, distributed coordination and cancellation are future hardening tasks.
- Worker logs and intermediate files stay in the job folder. Do not expose that folder directly as a public static directory.
