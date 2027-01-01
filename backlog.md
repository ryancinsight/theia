# Theia provider backlog

- [patch] Verify the MVS texture changes in #7 and #8 against Gaia geometry and both texture kernels.
- [minor] Adopt [Gaia #497](https://github.com/ryancinsight/gaia/issues/497) after release. Replace local normal accumulation and remove the mesh clone in OBJ export. Compare normals and OBJ bytes on degenerate and cancelling faces.
- [arch] Track [Atlas #1024](https://github.com/ryancinsight/atlas/issues/1024) for admission and an immutable member pin. Theia's own architecture decision covers vision responsibilities only.
- [patch] Verify shared depth addressing and projected pixel bounds on the integrated head after #9 (#10, #11).
