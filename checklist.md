# theia-mvs 0.1.2

- [x] [patch] Check depth addresses around 2³² against independent integer offsets (#10).
- [x] [patch] Compare both blend strategies and vertex colors for valid, absent and malformed maps and adjacent tolerance values (#10).
- [x] [patch] Check half-pixel ties and reject projected coordinates beyond the image before narrowing (#11).
- [ ] [patch] Integrate after #9 and verify hosted checks against main.

# theia-mvs 0.1.1

- [x] [patch] Verify the same front and back coverage for both blend strategies at three geometric scales (#7).
- [x] [patch] Reject invalid mesh and UV references before indexing, and reject unrepresentable atlas dimensions before allocating row storage (#7, #8).
- [x] [patch] Measure allocation growth on an eight-row atlas at fixed vertex count with 1, 100 and 1,000 faces.
- [ ] [patch] Confirm hosted Linux, Windows and macOS checks on the reviewed revision.
