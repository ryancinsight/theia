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

## 5. Stereo SGM, TSDF Fusion & Support Plane (`theia_mvs`, `theia_localize`)

- **4-path Census SGM:** computes a 24-bit `5×5` Census transform per pixel,
  Hamming matching cost, and dynamic-programming path aggregation with
  penalties $(P_1, P_2)$, followed by parabolic subpixel disparity refinement.
- **TSDF Fusion:** integrates signed truncated depth residuals weighted per
  voxel and exports triangle surfaces via `gaia-mesh::IndexedMesh`.
- **Support Plane:** fits the centroid and covariance of planar footprints
  using `leto_ops::symmetric_eigen_jacobi` (explicitly bypassing `leto#491`
  on degenerate/isotropic circular point sets).