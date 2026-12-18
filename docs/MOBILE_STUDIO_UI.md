# Mobile 3D Studio UI

The phone-first studio prototype is served from `web/studio/index.html`.

## Design references and decisions

The flow borrows proven interaction patterns from established scanning products:
- Polycam's library-first navigation, explicit capture modes, project creation, and edit/export progression.
- RealityScan Mobile's guided capture, review step, reconstruction-region setup, processing state, and project cards.
- KIRI Engine's distinct photo-scan and video-based capture paths, plus in-app cleanup and output-quality choices.

This repository's UI is an original implementation; it does not copy proprietary assets or source code.

## Screens and current behavior

- Overview: project library, status panel, and recommended scan workflow.
- New capture: photo/video/scan-bundle mode selection, local file selection and drag/drop, reference thumbnails, project metadata, and local draft creation.
- Projects: locally saved project draft cards.
- Model workspace: opens a user-selected local GLB in the existing model-viewer component with touch controls.
- Exports: describes intended GLB/glTF, OBJ, STL, and PLY outputs.
- Settings: exposes the current prototype defaults and unconfigured worker state.
- Responsive navigation: desktop sidebar and phone bottom navigation.

The prototype uses browser-local project metadata only. It does not upload files, invoke Python reconstruction commands, call a backend API, or run GPU jobs. A saved draft is not a reconstructed model. The project draft list is stored in browser localStorage; imported media is only held in the current page session.

## Integration contract for the next stage

Keep the UI independent of reconstruction implementation. Add a versioned API adapter with:
1. `POST /api/v1/projects` to create a project and return a project ID.
2. `POST /api/v1/projects/{id}/assets` using multipart uploads with explicit source type and content hash.
3. `POST /api/v1/projects/{id}/preflight` to return frame candidates, blur/duplicate/coverage diagnostics, sensor metadata warnings, and review-required flags.
4. `POST /api/v1/projects/{id}/reconstruction-jobs` with a named backend and validated options.
5. `GET /api/v1/jobs/{id}` for queued/running/failed/completed state and progress events.
6. `GET /api/v1/projects/{id}/assets` and signed/local asset URLs for review and model preview.
7. `POST /api/v1/projects/{id}/exports` with format and validation policy.

Do not put GPU credentials or model weights in the browser. Uploads should be resumable, size-limited, type-checked, and isolated by project. Keep a provenance record for every input and derived output. Use explicit job states and surface actionable errors rather than simulated progress.

## Manual smoke test

1. Open `web/studio/index.html` in a modern mobile browser or desktop browser.
2. Switch between all navigation tabs.
3. Select multiple images, videos, or a ZIP bundle; verify thumbnails/cards appear and can be removed.
4. Save a local draft and reload the page; verify the draft card remains.
5. Open a local GLB in Model workspace; orbit, pan, and zoom with touch or mouse.
6. Verify the UI clearly states that reconstruction and export services are not connected.
7. Check the layout at narrow phone width and desktop width.

## Known limitations

- This is a browser UI prototype, not a native Android camera app.
- Browser media selection cannot create Strata/ARCore sensor bundles; those must be imported from a capture app or supplied by a future native capture bridge.
- No camera live preview, frame extraction, blur scoring, upload endpoint, reconstruction job, or real export is wired yet.
- Local draft metadata uses browser storage and is not synced between devices.
- Model Viewer is loaded from Google's CDN; a production/offline build should vendor a pinned reviewed package.

## Interaction-pattern references

- [Polycam getting started](https://learn.poly.cam/hc/en-us/articles/39279656782996-Getting-Started-with-Polycam): library, capture modes, guided capture, editing and export.
- [RealityScan Mobile step-by-step](https://dev.epicgames.com/documentation/realityscan-mobile/realityscan-step-by-step-guide): project creation, capture control, review, reconstruction-region setup, processing and project status.
- [KIRI Engine Photo Scan](https://www.kiriengine.app/features/photo-scan): photo-based capture, mesh editing and output-quality controls.

These are workflow references, not claims of feature parity. This prototype intentionally avoids copying proprietary UI artwork or claiming cloud reconstruction capabilities it does not have.

## Optional backend connection

The capture screen can upload to the persistent API when the page is deployed same-origin with the API or behind a trusted reverse proxy. Set `window.FORM3D_API_BASE = ''` before the studio script runs (empty string means same origin), or set it to the API base path such as `/studio-api` when the reverse proxy maps that prefix. The UI creates a project and uploads selected files sequentially, then reports upload failures with the remote project ID. It does not send API tokens; keep authentication at a trusted same-origin proxy/session layer. If no base is configured, the UI saves a clearly labeled local-only draft. The API currently stores assets and creates blocked job records; no reconstruction worker is wired yet.


The project library exposes a reconstruction action for photo projects. Choose COLMAP, VGGT, MapAnything or TripoSR, submit a job, and follow its server-reported status. MapAnything and TripoSR expose a GLB download link only after the corresponding worker reports completion. TripoSR accepts one photo; multi-view routes require at least two JPG/JPEG/PNG images. A TripoSR output is a generative preview, not a measured or dimensionally accurate scan.


Video capture uploads can now be processed by the worker: FFmpeg samples frames, the existing sharpness and perceptual-duplicate filter selects candidates, and the manifest promotion step prepares the reconstruction image set. This still does not provide an interactive frame-by-frame approval screen; that remains a UI milestone. Variable-frame-rate source timing is approximate in the current ingest adapter.
