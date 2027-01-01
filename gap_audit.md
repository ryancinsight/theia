# Texture geometry audit

On `78fdf76c`, a face referencing vertex 3 of a three-vertex mesh panics. A triangle with edge length 2⁻²¹ facing away from the camera accepts all 36 covered samples on an 8×8 atlas. The public regression requires zero accepted samples on the back, 36 on the front, and typed errors for malformed connectivity and unrepresentable dimensions.

The caller-thread Mnemosyne probe holds the 8×8 image and three vertices fixed. Each additional face spans eight rows. The original test profile allocated 321,048 bytes in 12 calls for 1,000 faces. The candidate allocates 160,720 bytes in eight calls. Incremental storage falls from 320 to 160 bytes per face on this 64-bit host. This measures allocations during baking, excluding mesh construction and worker-thread storage.

Compacting the RGBA buffer in place avoids allocating a second image. The returned vector retains four bytes of capacity per pixel for three bytes of RGB data. For long-lived atlases this retains one extra byte per pixel. Gaia 0.17.2 supplies the triangle predicate. Its weighted vertex normal method requires mutable access, so the bake still accumulates incident face contributions and OBJ export still clones the mesh pending [Gaia #497](https://github.com/ryancinsight/gaia/issues/497).
