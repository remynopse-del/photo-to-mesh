# Conservative GLB optimization

The forked glTF-Transform CLI supports inspection, Khronos glTF validation,
mesh compression and texture optimization. Its convenience \`optimize\`
command enables mesh simplification by default, which is not acceptable as an
unreviewed default for measured reference models.

This wrapper explicitly disables geometry simplification, quantization, mesh
compression, welding, instancing, scene flattening and mesh joining. It keeps
the hierarchy and avoids geometry-changing operations by default, while still
allowing deduplication, pruning, sparse storage and lossless animation
resampling. It then validates the temporary GLB before atomically publishing
the output.

## Install and run

    npm install --global @gltf-transform/cli
    python -m src.optimize_glb --input model.glb --output model.optimized.glb

Optional lossy texture compression:

    python -m src.optimize_glb --input model.glb --output model.webp.glb --webp

The wrapper refuses to overwrite outputs, verifies the GLB 2.0 container
header, and runs \`gltf-transform validate\` before moving the candidate into
place. The report records input/output sizes and the selected policy.

## Important

A successful Khronos validator run means the file passes the CLI's glTF
validation step; it does not prove the geometry matches the real object.
WebP is explicitly opt-in because it is lossy. Always compare the optimized
model visually and re-run dimensional/mesh checks on the result before using
it as a measurement artifact.
