# TripoSR worker adapter

The project includes an optional adapter for the official TripoSR checkout. The upstream CLI supports one or more image paths, OBJ or GLB export, optional texture baking, and a default single-image VRAM footprint around 6 GB according to its README.

    python src/run_triposr.py --repository /opt/TripoSR --image data/jobs/object.jpg --output data/jobs/object/triposr.glb

The adapter intentionally accepts one reference image per invocation. Its result is generative, normalized model-space geometry, not metric reconstruction. Use multi-view COLMAP/VGGT/MapAnything routes for dimensional consistency, then calibrate scale and inspect mesh quality.

The upstream TripoSR repository declares MIT for code and released pretrained models. Check upstream for any changes to model terms before redistributing a deployment.