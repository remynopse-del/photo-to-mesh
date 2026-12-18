# Reference quality report

Run this after ingestion and before promoting images to reconstruction:

```bash
python src/reference_quality.py data/jobs/chair_scan_01/manifest.json \
  --min-frames 8 --max-gap 3.0 --output data/jobs/chair_scan_01/quality_report.json
```

The report summarizes selected-frame count, source count, sharpness distribution,
timestamp coverage, and warnings. It is a preflight aid, not a geometric-accuracy
score. Sharpness cannot prove that the object is in focus everywhere, timestamps
may be estimates, and metadata cannot establish full azimuth/elevation coverage.

A report marked `ready_for_reconstruction` only means that the configured
minimum count and metadata checks passed. It does not guarantee a successful or
accurate reconstruction. Inspect the selected images and ensure they cover
front, rear, sides, top, bottom, and important details where visible before
running COLMAP or a learned reconstruction model.
