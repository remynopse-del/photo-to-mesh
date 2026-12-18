# Automated scan-set registration

This workflow connects the pairwise global-registration and multiway pose-graph stages.

## Input

Create a JSON file beside the point clouds:

    {
      "clouds": ["scan_01.ply", "scan_02.ply", "scan_03.ply"],
      "loop_closures": [[0, 2]]
    }

Cloud paths are relative to the manifest or absolute. Adjacent pairs are attempted automatically. The optional loop_closures array contains zero-based [source, target] pairs and should include only pairs with plausible geometric overlap.

## Run

    python src/register_scan_set.py \
      --manifest data/jobs/room/scans.json \
      --output data/jobs/room/merged.ply \
      --voxel-size 0.02 \
      --min-fitness 0.15

The workflow:
1. Runs FPFH/RANSAC plus ICP for each adjacent pair and requested loop closure.
2. Rejects a pair below the configured overlap-fitness threshold rather than silently adding a weak graph edge.
3. Writes measured source-to-target transforms into a pose-graph manifest.
4. Runs Open3D Levenberg-Marquardt multiway optimization.
5. Writes the merged cloud, Open3D pose-graph audit, pairwise artifacts, and a scan-set summary.

## Important limits

This tool does not infer loop closures or prove that two scans overlap. It does not estimate scale. Inspect pairwise artifacts and the merged cloud, then apply independent scale calibration and mesh/geometry QA. Fitness is a correspondence metric, not a dimensional-accuracy score.
