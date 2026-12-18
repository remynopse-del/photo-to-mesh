# Mobile GLB preview

Open \`web/preview/index.html\` from a local HTTP server or publish the
\`web/preview\` directory with GitHub Pages.

The page uses the forked Google Model Viewer web component (Apache-2.0), pinned
to version 4.4.0. It accepts one local binary GLB file, creates a browser object
URL, and renders it with touch orbit, pinch zoom, pan, reset-view, optional
auto-rotation and full-screen controls. The selected model is not uploaded.

## Local testing

From the repository root:

    python -m http.server 8000

Open \`http://localhost:8000/web/preview/\` on the same computer. To test on an
Android phone, connect both devices to the same Wi-Fi network and open the
computer's LAN address, for example \`http://192.168.1.20:8000/web/preview/\`.
Use the actual LAN address of the computer running the server.

The page requires internet access to load the pinned Model Viewer JavaScript
component from Google's CDN. The selected GLB remains local to the browser.
This is a preview utility, not the full capture/reconstruction application and
not a substitute for the geometric validation report.
