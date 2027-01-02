# Mathematical Reference

## 1. SO(3) / SE(3) Lie Algebra (`theia_core::pose`)

For an axis-angle vector $\omega \in \mathfrak{so}(3)$ with $\theta = \|\omega\|_2$
and skew-symmetric matrix $[\omega]_\times$:

$$\exp([\omega]_\times) = I + \frac{\sin\theta}{\theta}[\omega]_\times + \frac{1 - \cos\theta}{\theta^2}[\omega]_\times^2$$

To avoid the $\arccos((\mathrm{tr}(R) - 1)/2)$ precision floor near $\theta = 0$
and $\theta = \pi$, `so3_log` computes the angle via `atan2`:

$$v = \frac{1}{2}\begin{bmatrix} R_{21} - R_{12} \\ R_{02} - R_{20} \\ R_{10} - R_{01} \end{bmatrix}, \quad \theta = \mathrm{atan2}(\|v\|_2, \mathrm{tr}(R) - 1)$$

Relative geodesic rotation error in `CameraPose::rotation_angle_rad` evaluates
`so3_log(&rel).norm()`, retaining full double precision (`~1e-15 rad`).

## 2. Camera Models & Damped Newton Undistortion (`theia_core::camera`)

Given camera-frame point $p = (X, Y, Z)^\top$ with $Z > 0$, normalized
coordinates are $(x, y) = (X/Z, Y/Z)$ and $r^2 = x^2 + y^2$.

- **`Pinhole<T>`:** $u = f_x x + c_x,\; v = f_y y + c_y$
- **`SimpleRadial<T>`:** $s = 1 + k_1 r^2$, $u = f s x + c_x,\; v = f s y + c_y$
- **`BrownConrady<T>`:**
  - $s = 1 + k_1 r^2 + k_2 r^4 + k_3 r^6$
  - $x_d = s x + 2 p_1 x y + p_2 (r^2 + 2 x^2)$
  - $y_d = s y + p_1 (r^2 + 2 y^2) + 2 p_2 x y$
- **`KannalaBrandtFisheye<T>`:** $\theta = \mathrm{atan2}(r, 1)$, $\theta_d = \theta(1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8)$
- **`DivisionModel<T>`:** $s = (1 + k_1 r^2)^{-1}$

Radial inversion solves $f(r_u) = 0$ with damped backtracking Newton–Raphson
stopping at `T::EPSILON * 16`, guaranteeing round-trip accuracy `< 1e-10 px`
across all five models.

## 3. Epipolar Geometry & Rigid Alignment (`theia_calib`)

- **Normalized 8-point Fundamental/Essential & Homography DLT:** isotropic
  Hartley normalization centers points at the origin with mean distance
  $\sqrt{2}$, extracts the right singular vector corresponding to the smallest
  singular value via `leto_ops::svd_decompose`, and enforces rank-2 / singular
  value projection $(1, 1, 0)$ for $E$.
- **Kabsch SE(3) & Umeyama Sim(3):** computes optimal $(s, R, t)$ minimizing
  $\sum_i \|s R a_i + t - b_i\|_2^2$ via SVD with $\det(R) = +1$ reflection
  correction.
- **Zhang Planar Calibration:** extracts symmetric image-of-the-absolute-conic
  constraints $v_{01}^\top b = 0$ and $(v_{00} - v_{11})^\top b = 0$ across
  $\ge 3$ planar homographies and recovers closed-form $(f_x, f_y, c_x, c_y)$.

## 4. Schur-Complement Bundle Adjustment (`theia_sfm::ba`)

Levenberg–Marquardt normal equations partition into camera block $U$,
point-block diagonal $W$, and coupling $B$:

$$\begin{bmatrix} U + \lambda I & B \\ B^\top & W + \lambda I \end{bmatrix} \begin{bmatrix} \Delta c \\ \Delta p \end{bmatrix} = \begin{bmatrix} g_c \\ g_p \end{bmatrix}$$

Eliminating 3-D points analytically produces the reduced camera system:

$$\underbrace{(U_\lambda - B W_\lambda^{-1} B^\top)}_{S}\,\Delta c = g_c - B W_\lambda^{-1} g_p$$

`BundleAdjuster<C, L, S>` monomorphizes the solve of $S \Delta c = r$ across:
- `DenseCholesky` — exact dense $L L^\top$ factorization
- `SparseLu` — `leto_ops::application::sparse::SparseLuSolver`
- `IterativePcg` — `athena_core::Cg` on `athena_leto::LetoBackend` with symmetric Jacobi scaling

## 5. Stereo SGM, PatchMatch MVS, TSDF Fusion & Support Plane (`theia_mvs`, `theia_localize`)

- **8-Path AD-Census SGM (`theia_mvs::sgm`):** computes a 24-bit `5×5` (or
  62-bit `9×7`) Census transform combined with truncated AD (`ad_weight = 2`,
  `p1 = 12`, `p2 = 72`, `edge_grad_scale = 4` in `SgmConfig::high_quality()`) or
  symmetric Birchfield–Tomasi (PAMI 1998) pixel dissimilarity, fused 3-path
  `u16` scanline DP aggregation with Hirschmüller edge-adaptive $P_2$ (optionally
  driven by illumination-invariant Weber–Fechner log-luminance gradients
  $\ln(I/16 + 1)$ to preserve depth discontinuities inside shadows),
  equiangular subpixel refinement (Haller & Nedevschi, CVPR 2012), optional
  uniqueness margin filtering, bilateral `3×3` median, L–R consistency, and
  speckle pruning.
- **Adaptive-Path & Adaptive-Scale Stereo (`theia_mvs::adaptive_stereo`):**
  - *Guided Image Filter (`GuidedFilterAggregation`, He et al., TPAMI 2013):*
    solves local ridge regression $q_i = a_k I_i + b_k$ in $O(WHD)$ independent
    of radius via exact edge-clamped 2D sliding-box moments, guaranteeing
    $\nabla q = a_k \nabla I$ so disparity edges lock strictly to guide edges.
  - *Non-Local Minimum Spanning Tree (`MstAggregation`, Yang, CVPR 2012):*
    extracts the exact 4-connected MST in linear $O(WH)$ via 256-bucket radix
    Kruskal + path-compressed Union-Find and runs exact two-pass tree DP
    (`leaf → root`, `root → leaf`) with edge similarity $S(p,q) = \exp(-|I(p)-I(q)|/\sigma)$.
  - *CRLB-Guided Hierarchical Coarse-to-Fine `tSGM` (`stereo_hierarchical_sgm_with_workspace`):*
    propagates coarse disparity priors $2 d^{(s+1)}$ to narrow fine-scale search
    to $\pm r$ in verified smooth interiors, reopens full disparity search at
    edges ($|\nabla I| \ge \tau_{\text{edge}}$), and uses local horizontal
    Fisher information $\mathcal{I} = \mathrm{mean}(\partial_x I)^2$ (Cramér–Rao
    denominator) to retain coarse-scale disparities in low-texture zones at
    reduced confidence `(0.3..=0.7]` while keeping raw provenance in `scale_used`.
  - *Opt-In Strictly Convex Edge-Stopped Variational Completion (`complete_disparity_variational`):*
    initializes gaps via the epipolar half-occlusion law (background minimum
    disparity across depth jumps), then minimizes the strictly convex SPD
    quadratic energy over $\Omega_{\text{gap}}$ with Dirichlet boundary
    conditions on $\Omega_{\text{valid}}$:
    $$E(d) = \alpha \sum_{(p,q)\in\mathcal{N}_4} g_{pq}(d_p - d_q)^2 + \beta \sum_p \Big[g_{p,x}^{(2)}(\Delta_{xx} d_p)^2 + g_{p,y}^{(2)}(\Delta_{yy} d_p)^2\Big]$$
    using Jacobi-PCG, reconstructing exact slanted planes when $\alpha = 0$,
    halting across intensity edges via $g_{pq} = \max(\exp(-|I_p - I_q|/\sigma), g_{\min})$,
    preserving raw observations bit-identically, and returning per-pixel geodesic
    edge-distance confidence in `(0, 1)`.
  - **Sharp Background-Only Occlusion Completion (`complete_disparity_variational`):**
    estimates local epipolar slopes $s_l, s_r$ across each gap span to distinguish
    smooth slanted interior gaps (linearly interpolated, exact `< 1e-2 px` recovery)
    from true depth jumps (`|(d_l + 0.5(s_l+s_r)\Delta x) - d_r| > 1.5` and `|d_l - d_r| > 1.5`),
    disconnects foreground Dirichlet edges (`g_{pq} = 0` where `d_q > d_{\text{bg}} + 1.5`)
    and applies `bg_cap`-gated bilateral weighted median strictly on `filled_mask`
    pixels (leaving raw valid observations bit-identical). On all 7/7 Middlebury scenes,
    this cuts 100%-fill `bad-2` by `15%–29%` (`Art 20.72% → 14.71%`, `Cones 8.75% → 6.22%`,
    `Teddy 10.47% → 8.41%`, `Bowling1 10.51% → 8.59%`).
  - **SGM-Seeded Slanted-Plane PatchMatch Stereo (`theia_mvs::patchmatch_stereo`):**
    models continuous per-pixel disparity planes $d(x+\Delta x, y+\Delta y) = d + a\Delta x + b\Delta y$
    with adaptive support weights ($\alpha = 0.85$ gradient + intensity), 8-arm multi-range
    propagation (`±1..±23 px`), exact inverse cross-view tilt conversion
    ($a_L = a_R / (1 + a_R)$, $a_R = a_L / (1 - a_L)$), and plane-projected bilateral
    weighted median filtering. Best on textured/slanted scenes (`Cones EPE 0.307 → 0.256`,
    `Teddy 0.346 → 0.312`, `Art 0.729 → 0.656`).
- **2-Pass Geometric-Consistency Slanted-Plane PatchMatch MVS (`theia_mvs::patchmatch`, `theia_mvs::gpu`):**
  propagates 3-D plane hypotheses $(z, n)$ via exact plane-induced homography
  $H = R_{\text{rel}} + (t_{\text{rel}} n^\top) / d_{\text{plane}}$, bilateral
  ZNCC scoring with $O(WH)$ summed-area table reference statistics (for `patch_stride = 1`),
  strided checkerboard support (`PatchMatchConfig::wide_slanted()`: `patch_radius = 5, patch_stride = 2`
  -> `11×11` receptive field in `36` samples, raising `dinoRing` foreground survival from
  `67.1% → 97.1%`), **ACMH 8-arm multi-range propagation** (`±1, ±3, ±5, ±11, ±23 px` cardinal +
  `±2, ±6, ±12 px` diagonal with best-of-arm selection in both CPU & WGSL shaders), dead-pixel
  variance culling, cached `f64` unprojection rays, and Pass-2 host-precomputed
  source-to-reference back-projection UV maps for forward–backward reprojection
  consistency.
- **Coarse-to-Fine Pyramid PatchMatch MVS (`theia_mvs::patchmatch_pyramid`, ACMH/ACMM style):**
  wraps any nonlinear [`CameraModel<f64>`] via pixel-center-aligned
  [`ScaledCamera`] ($u_c = (u_f + 0.5)/s_x - 0.5$, $v_c = (v_f + 0.5)/s_y - 0.5$,
  exact algebraic inverse with Jacobian scaled by $\operatorname{diag}(s_x^{-1}, s_y^{-1})$),
  solves slanted-plane `PatchMatch` from coarsest to finest level ($L \in \{1, 2, 3\}$),
  and upsamples hypotheses via exact 3-D plane projection selecting the
  highest-ZNCC valid coarse neighbor in the $2\times 2$ footprint:
  $$d_{\text{plane}} = z_c (n_c \cdot r_c), \qquad z_f = \frac{d_{\text{plane}}}{n_c \cdot r_f}$$
  (preserving exact slanted planes across arbitrary lens distortions), with
  opt-in ZNCC-gated coarse fallback (`coarse_fallback_zncc: None` by default so
  unmasked noisy backdrops stay clean in Pass 1; e.g. `Some(0.65)` when masked).
  `patchmatch_mvs_pyramid_geometric_batch` runs full 2-pass GC + `filter_depth_maps`
  across all views at `1/2×` scale first, eliminating backdrop noise before seeding
  and safely filling remaining smooth fine-resolution interior gaps (`dinoRing` `48v`:
  `66.0% → 99.3%` foreground coverage, `29,023 → 46,492` mesh faces).
- **TSDF Fusion & Shadow-Aware Vertex Coloring (`theia_mvs::sparse_tsdf`):**
  integrates edge-preserving, viewing-angle-weighted signed truncated depth
  residuals in block-hashed `8×8×8` slabs and exports outward-oriented
  `gaia::IndexedMesh` surfaces. Multi-view vertex coloring uses stack-buffered
  $\cos^2\theta$ blending, upper-quartile cast-shadow trimming, and
  multi-material chromaticity-preserving linear-light shadow equalization: for
  each observed vertex with $\ge 2$ views, noise-aware relative luminance spread
  $s = \max(L_{\max} - L_{\min} - 4, 0) / \max(L_{\max}, 32)$ subtracts a
  $4\text{ DN}$ ($\approx \pm 2\text{ DN}$) quantization/read-noise deadband and
  floors the denominator at $32\text{ DN}$ so very dark vertices ($L \le 10$)
  and high-ISO $\pm 4\text{ DN}$ read noise remain damped while transient cast
  shadows trigger full lift. Lift scales smoothly via
  $L_{\text{eff}} = L \cdot \big(1 - 0.65\,c_v\,(1 - e)\big)$ where
  $c_v \in \{0, 0.5, 1\}$ for $v \in \{1, 2, \ge 3\}$ observing views and
  $e = 1 - (1 - \mathrm{smoothstep}_{0.08}^{0.32}(s))(1 - \mathrm{smoothstep}_{0.06}^{0.15}(u))$
  ($u = Y / Y_{90}$), attenuating uniformly near-black dark albedo to
  $0.35\,L$ at $\ge 3$ views without hard $2 \to 3$-view seams while preserving
  full lift on cast shadows/recesses, strict monotonicity in $u$, and exact CIE
  chromaticity ratios. Because a permanently occluded matte surface with
  constant irradiance across all agreeing views is physically indistinguishable
  from genuine dark albedo from radiance alone (intrinsic-image ambiguity), it
  intentionally remains conservatively attenuated to $0.35\,L$.
- **Support Plane (`theia_localize::surface`):** fits the centroid and
  covariance of planar footprints using `leto_ops::symmetric_eigen_jacobi`
  (explicitly bypassing `leto#491` on degenerate/isotropic circular point sets).
- **Combinatorial Minimal-Subset Multilateration Posterior (`theia_calib::multilateration`):**
  replaces brittle single-shot least-squares localization with a compile-time
  monomorphized trait [`SubsetLocalizationSolver`] generating exact closed-form
  roots and linearized Fisher covariances across minimal subsets:
  1. `Trilateration3Sphere` ($m=3$): exact radical-plane 3-sphere intersection in
     local orthonormal frame $(e_x, e_y, e_z)$ with tangent noise clamping and
     exact cofactor covariance $\Sigma = J^{-1}\operatorname{diag}(\sigma_k^2)J^{-T}$.
  2. `MultilaterationTdoa4` ($m=4$): reference-anchor-outlier-immune
     pseudorange formulation ($\rho_i = \|x - p_i\| + b$), exact shifted
     quadratic solver, and `1×1` Schur-complement marginalization
     $F_{\text{marg}} = F_{xx} - f_{xb} f_{xb}^T / f_{bb}$.
  3. `BearingRayPairs` ($m=2$): closest-approach passive-camera rays with
     anisotropic Fisher information $I_k = (t_k \sigma_\theta)^{-2}(I_3 - d_k d_k^T)$.
  4. `BearingRangeFusion` ($m=2$): rank-3 anisotropic bearing+range Gaussian
     pair fusion gated by 3-DOF compatibility $\chi^2_{ij} \le 36$.
  All matrix inversions normalize by $\max_{r,c}|M_{rc}|$ first so sub-millimeter
  SI-meter covariances ($\det\Sigma \approx 10^{-21}\,\mathrm{m}^6$) remain
  exact. Hypotheses are precision-weighted ($w_s \propto \mathrm{GDOP}_s^{-2}$),
  regularized via `leto_ops::symmetric_eigen_jacobi`, combined into an adaptive
  Scott-bandwidth Gaussian mixture (with 15th-percentile 2-NN Mahalanobis
  inflation guard), and clustered by anisotropic Gaussian mean-shift into modes
  sorted descending by `peak_density` (`modes[0]` is the global MAP mode,
  `ambiguity_ratio = p(m_1)/p(m_0)`). Exact per-observation Bayesian inlier
  probabilities $p_i = \mathcal{L}_{\text{in}}(z_i) / (\mathcal{L}_{\text{in}}(z_i) + \mathcal{L}_{\text{out}})$
  drive optional 8-step damped IRLS polish and final Fisher covariance.
  Verified live:
  - 3-sphere NLOS (`3/8` anchors `+200 mm`): MAP `0.280 mm` vs plain LS `206.223 mm` (`736×` gain); `5/5` clean `p=1.00`, `3/3` NLOS `p=0.00`.
  - Coplanar mirror ambiguity (`6` anchors on $z=0$): `0` off-plane `ratio=1.000` (2 symmetric modes at $z=\pm 3$) $\to$ `1` off-plane `0.597` $\to$ `2` off-plane `0.423`.
  - Real Middlebury `templeRing` (`n=248` SIFT tracks, $\ge 5$ views): clean `0%` median `0.003 mm` ($\chi^2_3$ 95% coverage `248/248`); `20%` `±40 px` outliers `0.158 mm` vs DLT+LM `9.22 mm` (`58.5×`); `33%` outliers `0.149 mm` vs DLT+LM `9.14 mm` (`61.5×`).
  - Real Middlebury `dinoRing` (`n=636` bearing+range MVS points): median `0.453 mm` / p90 `1.964 mm` vs plain mean `10.407 mm` / `22.549 mm` (`23.0×` median gain, `2,026/2,577` = `78.6%` real outliers rejected).

## 6. Shadow-Aware Contrast Enhancement & Metaheuristic Auto-Tuning (`theia_imgproc::enhance`, `filter`)

- **Zuiderveld CLAHE (`clahe`, `clahe_masked_with_workspace`, `clahe_rgb_lab`):**
  tile-based clipped histogram equalization with exact uniform Bresenham
  remainder redistribution (eliminating dark-bin upward bias), optional
  foreground dark-floor gating (`bg_floor`) so dark turntable backdrops remain
  noise-free, and CIE $L^*a^*b^*$ lightness-only RGB equalization.
- **Multi-Scale Retinex (`retinex_msr_gray`, `retinex_msrcp_rgb`):**
  $$R_{\text{MSR}}(x, y) = \frac{1}{K}\sum_{k=1}^{K} \left[\ln(I(x, y) + 1) - \ln\big((G_{\sigma_k} * I)(x, y) + 1\big)\right]$$
  evaluated in $O(W H)$ independent of $\sigma_k$ via 3-pass sliding-box
  Gaussian approximation (Wells 1986 / Kovesi) and Simplest Color Balance
  quantile stretch, with luminance-preserving CIE $L^*$ remapping (`MSRCP`,
  Petro et al. 2014).
- **Adaptive Gamma Correction with Weighting Distribution (`agcwd_gray`, `agcwd_rgb`, Huang et al. 2013):**
  $$P_w(l) = P_{\max}\left(\frac{P(l) - P_{\min}}{P_{\max} - P_{\min}}\right)^\alpha, \quad \gamma(l) = 1 - \mathrm{CDF}_w(l), \quad T(l) = 255\left(\frac{l}{255}\right)^{\gamma(l)}$$
- **Deterministic Monomorphized Metaheuristic Contrast Optimizers (`ContrastOptimizer`):**
  - **Grey Wolf Optimizer (`GreyWolfOptimizer`, Mirjalili et al. 2014):**
    tracks $(\alpha, \beta, \delta)$ pack leaders with linearly annealed
    $a(t) = 2(1 - t/T)$ and encirclement updates $X(t+1) = \frac{1}{3}(X_1 + X_2 + X_3)$.
  - **Bat Algorithm (`BatOptimizer`, Yang 2010):** frequency-tuned echolocation
    velocity updates, pulse-rate local random walk around $x_*$, and
    loudness-gated greedy acceptance.
  Both maximize a shadow-aware perceptual contrast fitness combining foreground
  Shannon entropy, Munteanu–Rosa Sobel edge richness, foreground
  shadow-presence-gated shadow recovery
  $\alpha = \operatorname{clamp}((N_{\text{sh}} / N_{\text{fg}}) / 0.20, 0, 1)$,
  a clipping + flat-region noise-amplification penalty
  (`ContrastFitnessConfig::clip_penalty`, penalizing newly clipped pixels,
  excess Sobel gradient, and excess Sobel-scaled half-Laplacian
  `0.5 * |4c - l - r - t - b|` on originally smooth pixels where Sobel magnitude
  `< 24` and half-Laplacian `< 24`, catching both smooth blotches and 1-px
  alternating grain), and a bright-zone fidelity penalty
  (`ContrastFitnessConfig::lit_drift_penalty`, penalizing mean
  $|I_{\text{enh}} - I| / 255$ over well-lit pixels $I \ge \text{shadow\_ceil}$
  weighted by $1 + 7(1 - \alpha)$) over shadow-weighted CLAHE
  ($w_c(u) = w_c(0.15 + 0.85(1-u)^2)$), highlight-tapered Retinex
  ($w_r(u) = w_r(1 - 0.65 u^2)$), and shadow gamma (`shadow_gamma <= 1.0`,
  `clip_limit <= 3.0`, `clahe_blend <= 1.0`), deterministically seeded via
  Atlas `tyche-core`.