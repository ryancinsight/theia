//! Epipolar geometry: Nistér 5-pt Essential, Hartley normalized 7-pt & 8-pt Fundamental/Essential,
//! Essential decomposition, Sampson error, and 4-pt normalized DLT Homography.

use crate::triangulation::triangulate_two_view;
use leto::{Array2, FixedMatrix, Vector2, Vector3};
use leto_ops::svd_decompose;
use theia_core::{CameraPose, MinimalSolver, Msac, RansacConfig, run_ransac, skew};

/// Normalized point coordinates `p_norm = T * [x, y, 1]`.
fn hartley_normalize(pts: &[Vector2<f64>]) -> Option<(Vec<Vector2<f64>>, FixedMatrix<f64, 3, 3>)> {
    if pts.is_empty() {
        return None;
    }
    let inv_n = 1.0 / pts.len() as f64;
    let mean = pts.iter().copied().sum::<Vector2<f64>>() * inv_n;
    let mean_dist = pts.iter().map(|&p| (p - mean).norm()).sum::<f64>() * inv_n;
    if !mean.x.is_finite() || !mean.y.is_finite() || !mean_dist.is_finite() || mean_dist < 1e-12 {
        return None;
    }
    let s = core::f64::consts::SQRT_2 / mean_dist;
    let norm_pts = pts.iter().map(|&p| (p - mean) * s).collect();
    let t = FixedMatrix::from_rows([
        [s, 0.0, -s * mean.x],
        [0.0, s, -s * mean.y],
        [0.0, 0.0, 1.0],
    ]);
    Some((norm_pts, t))
}

/// Sampson epipolar distance squared for point pair `(x1, x2)` and matrix `F` (`x2ᵀ F x1 = 0`).
#[must_use]
pub fn sampson_distance_sq(f: &FixedMatrix<f64, 3, 3>, x1: Vector2<f64>, x2: Vector2<f64>) -> f64 {
    let p1 = Vector3::new(x1.x, x1.y, 1.0);
    let p2 = Vector3::new(x2.x, x2.y, 1.0);
    let fx1 = *f * p1;
    let ftx2 = f.transpose() * p2;
    let num = p2.dot(fx1);
    let denom = fx1.x * fx1.x + fx1.y * fx1.y + ftx2.x * ftx2.x + ftx2.y * ftx2.y;
    if denom < 1e-18 {
        f64::INFINITY
    } else {
        (num * num) / denom
    }
}

/// Compute Hartley normalized 8-point Fundamental matrix `F` satisfying `x2ᵀ F x1 = 0`.
#[must_use]
pub fn fundamental_8pt(
    pts1: &[Vector2<f64>],
    pts2: &[Vector2<f64>],
) -> Option<FixedMatrix<f64, 3, 3>> {
    if pts1.len() < 8 || pts1.len() != pts2.len() {
        return None;
    }
    let (n1, t1) = hartley_normalize(pts1)?;
    let (n2, t2) = hartley_normalize(pts2)?;
    let n = pts1.len();
    let pad_rows = n.max(9);
    let mut a = Vec::with_capacity(pad_rows * 9);
    for (&p1, &p2) in n1.iter().zip(n2.iter()) {
        a.extend_from_slice(&[
            p2.x * p1.x,
            p2.x * p1.y,
            p2.x,
            p2.y * p1.x,
            p2.y * p1.y,
            p2.y,
            p1.x,
            p1.y,
            1.0,
        ]);
    }
    // Zero-pad to >= 9 rows because `leto_ops::svd_decompose` returns a thin SVD.
    a.resize(pad_rows * 9, 0.0);
    let mat = Array2::from_shape_vec([pad_rows, 9], a).ok()?;
    let svd = svd_decompose(&mat.view()).ok()?;
    let v = &svd.right_singular_vectors;
    let f_raw = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| v[[r * 3 + c, 8]])
    }));
    // Enforce rank 2.
    let f_arr = Array2::from_shape_vec([3, 3], f_raw.iter().copied().collect()).ok()?;
    let f_svd = svd_decompose(&f_arr.view()).ok()?;
    let u = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| f_svd.left_singular_vectors[[r, c]])
    }));
    let vf = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| f_svd.right_singular_vectors[[r, c]])
    }));
    let vt = vf.transpose();
    let mut sig = FixedMatrix::<f64, 3, 3>::zeros();
    sig[(0, 0)] = f_svd.singular_values[0];
    sig[(1, 1)] = f_svd.singular_values[1];
    let f_rank2 = u * sig * vt;
    let f_out = t2.transpose() * f_rank2 * t1;
    let norm = f_out.iter().map(|v| v * v).sum::<f64>().sqrt();
    (norm > 1e-12).then_some(f_out * (1.0 / norm))
}

/// Real roots of `c3 x^3 + c2 x^2 + c1 x + c0 = 0` with Newton polishing.
fn solve_real_cubic(c0: f64, c1: f64, c2: f64, c3: f64) -> Vec<f64> {
    if !c0.is_finite() || !c1.is_finite() || !c2.is_finite() || !c3.is_finite() {
        return Vec::new();
    }
    let scale = c0.abs().max(c1.abs()).max(c2.abs()).max(c3.abs());
    if scale < 1e-30 {
        return Vec::new();
    }
    let (c0, c1, c2, c3) = (c0 / scale, c1 / scale, c2 / scale, c3 / scale);
    let mut roots = Vec::with_capacity(3);
    if c3.abs() < 1e-13 {
        if c2.abs() < 1e-13 {
            if c1.abs() >= 1e-13 {
                roots.push(-c0 / c1);
            }
        } else {
            let disc = c1 * c1 - 4.0 * c2 * c0;
            if disc >= -1e-14 {
                let sd = disc.max(0.0).sqrt();
                roots.push((-c1 - sd) / (2.0 * c2));
                if sd > 1e-14 {
                    roots.push((-c1 + sd) / (2.0 * c2));
                }
            }
        }
    } else {
        // Depressed cubic t^3 + p t + q = 0 where x = t - a / 3.
        let a = c2 / c3;
        let b = c1 / c3;
        let c = c0 / c3;
        let shift = a / 3.0;
        let p = b - a * a / 3.0;
        let q = (2.0 * a * a * a - 9.0 * a * b + 27.0 * c) / 27.0;
        let disc = 0.25 * q * q + (p * p * p) / 27.0;
        let disc_scale = (0.25 * q * q).max(p.abs().powi(3) / 27.0).max(1e-30);
        let disc_tol = 1e-14 * disc_scale;
        if disc > disc_tol {
            let sd = disc.sqrt();
            let u = (-0.5 * q + sd).cbrt();
            let v = (-0.5 * q - sd).cbrt();
            roots.push(u + v - shift);
        } else if disc < -disc_tol {
            let r = (-p / 3.0).max(0.0).sqrt();
            let cos_arg = if r > 1e-15 {
                (-0.5 * q / (r * r * r)).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let phi = cos_arg.acos();
            for k in 0..3 {
                let ang = (phi + 2.0 * core::f64::consts::PI * f64::from(k)) / 3.0;
                roots.push(2.0 * r * ang.cos() - shift);
            }
        } else {
            let u = (-0.5 * q).cbrt();
            roots.push(2.0 * u - shift);
            let dbl = -u - shift;
            if (dbl - roots[0]).abs() > 1e-12 * roots[0].abs().max(1.0) {
                roots.push(dbl);
            }
        }
    }
    // Polish each real root with up to 5 scale-guarded Newton iterations.
    for x in &mut roots {
        for _ in 0..5 {
            let f = ((c3 * *x + c2) * *x + c1) * *x + c0;
            let df = (3.0 * c3 * *x + 2.0 * c2) * *x + c1;
            if df.abs() < 1e-15 {
                break;
            }
            let step = f / df;
            let max_step = (*x).abs().max(1.0);
            if !step.is_finite() || step.abs() > max_step {
                break;
            }
            *x -= step;
            if step.abs() < 1e-15 * max_step {
                break;
            }
        }
    }
    roots.retain(|x| x.is_finite());
    roots
}

/// Exact multilinear coefficients `c0 + c1*a + c2*a^2 + c3*a^3 = det(A + a*B)`.
fn det_pencil_cubic(a: &FixedMatrix<f64, 3, 3>, b: &FixedMatrix<f64, 3, 3>) -> [f64; 4] {
    let col = |m: &FixedMatrix<f64, 3, 3>, j: usize| Vector3::new(m[(0, j)], m[(1, j)], m[(2, j)]);
    let det3 = |u: Vector3<f64>, v: Vector3<f64>, w: Vector3<f64>| u.dot(v.cross(w));
    let (a0, a1, a2) = (col(a, 0), col(a, 1), col(a, 2));
    let (b0, b1, b2) = (col(b, 0), col(b, 1), col(b, 2));
    let c0 = det3(a0, a1, a2);
    let c1 = det3(b0, a1, a2) + det3(a0, b1, a2) + det3(a0, a1, b2);
    let c2 = det3(b0, b1, a2) + det3(b0, a1, b2) + det3(a0, b1, b2);
    let c3 = det3(b0, b1, b2);
    [c0, c1, c2, c3]
}

/// Compute Hartley-normalized minimal 7-point Fundamental matrix hypotheses (`1` to `3` rank-2 solutions).
///
/// Solves the 2-D right null space `F = F2 + α (F1 - F2)` via exact multilinear determinant
/// expansion `det(F) = 0` (`cv2.findFundamentalMat(..., cv2.FM_7POINT)` equivalent).
#[must_use]
pub fn fundamental_7pt(
    pts1: &[Vector2<f64>],
    pts2: &[Vector2<f64>],
) -> Vec<FixedMatrix<f64, 3, 3>> {
    if pts1.len() != 7 || pts2.len() != 7 {
        return Vec::new();
    }
    let (Some((n1, t1)), Some((n2, t2))) = (hartley_normalize(pts1), hartley_normalize(pts2))
    else {
        return Vec::new();
    };
    let mut a = Vec::with_capacity(9 * 9);
    for (&p1, &p2) in n1.iter().zip(n2.iter()) {
        a.extend_from_slice(&[
            p2.x * p1.x,
            p2.x * p1.y,
            p2.x,
            p2.y * p1.x,
            p2.y * p1.y,
            p2.y,
            p1.x,
            p1.y,
            1.0,
        ]);
    }
    // Zero-pad 7x9 to 9x9 for thin SVD null-space extraction (columns 7 and 8).
    a.resize(9 * 9, 0.0);
    let Ok(mat) = Array2::from_shape_vec([9, 9], a) else {
        return Vec::new();
    };
    let Ok(svd) = svd_decompose(&mat.view()) else {
        return Vec::new();
    };
    // Reject underdetermined 7-pt configurations (duplicate points, planar homography, pure rotation).
    let s0 = svd.singular_values[0];
    let s6 = svd.singular_values[6];
    if !s0.is_finite() || s0 < 1e-12 || !s6.is_finite() || s6 <= 1e-9 * s0 {
        return Vec::new();
    }
    let v = &svd.right_singular_vectors;
    let f1 = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| v[[r * 3 + c, 7]])
    }));
    let f2 = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| v[[r * 3 + c, 8]])
    }));
    // Choose the best-conditioned pencil basis F = fa + alpha * fb maximizing |det(fb)|.
    let diff = f1 - f2;
    let (fa, fb) = [(f2, f1), (f1, f2), (f2, diff)]
        .into_iter()
        .max_by(|(_, b1), (_, b2)| b1.determinant().abs().total_cmp(&b2.determinant().abs()))
        .unwrap_or((f2, diff));
    let [c0, c1, c2, c3] = det_pencil_cubic(&fa, &fb);
    let max_coeff = c0.abs().max(c1.abs()).max(c2.abs()).max(c3.abs());
    if !max_coeff.is_finite() || max_coeff < 1e-30 {
        return Vec::new();
    }
    let roots = solve_real_cubic(c0, c1, c2, c3);
    let mut out: Vec<FixedMatrix<f64, 3, 3>> = Vec::with_capacity(3);
    let mut push_cand = |f_n: FixedMatrix<f64, 3, 3>| {
        // Verify candidate is genuinely rank 2 (not rank 1) in Hartley-normalized space.
        let Ok(fn_arr) = Array2::from_shape_vec([3, 3], f_n.iter().copied().collect()) else {
            return;
        };
        let Ok(fn_svd) = svd_decompose(&fn_arr.view()) else {
            return;
        };
        let fs0 = fn_svd.singular_values[0];
        let fs1 = fn_svd.singular_values[1];
        if !fs0.is_finite() || fs0 <= 1e-12 || !fs1.is_finite() || fs1 <= 1e-6 * fs0 {
            return;
        }
        let f_out = t2.transpose() * f_n * t1;
        let norm = f_out.iter().map(|val| val * val).sum::<f64>().sqrt();
        if !norm.is_finite() || norm <= 1e-12 {
            return;
        }
        let cand = f_out * (1.0 / norm);
        if !cand.iter().all(|val| val.is_finite()) {
            return;
        }
        // Deduplicate up to global sign ambiguity.
        let is_dup = out.iter().any(|prev| {
            let d_pos: f64 = prev
                .iter()
                .zip(cand.iter())
                .map(|(x, y)| (x - y).powi(2))
                .sum();
            let d_neg: f64 = prev
                .iter()
                .zip(cand.iter())
                .map(|(x, y)| (x + y).powi(2))
                .sum();
            d_pos.min(d_neg) < 1e-12
        });
        if !is_dup {
            out.push(cand);
        }
    };
    for alpha in roots {
        push_cand(fa + fb * alpha);
    }
    // Check projective root at infinity (det(fb) == 0 => F = fb is rank <= 2).
    if c3.abs() < 1e-13 * max_coeff {
        push_cand(fb);
    }
    out
}

/// Multiply two linear polynomials in `(x, y, z)`: `[cx, cy, cz, c1]`, returning quadratic coeffs
/// ordered `[x^2, y^2, xy, xz, yz, x, y, z^2, z, 1]`.
#[inline]
fn poly_mul_lin(a: [f64; 4], b: [f64; 4]) -> [f64; 10] {
    [
        a[0] * b[0],
        a[1] * b[1],
        a[0] * b[1] + a[1] * b[0],
        a[0] * b[2] + a[2] * b[0],
        a[1] * b[2] + a[2] * b[1],
        a[0] * b[3] + a[3] * b[0],
        a[1] * b[3] + a[3] * b[1],
        a[2] * b[2],
        a[2] * b[3] + a[3] * b[2],
        a[3] * b[3],
    ]
}

/// Accumulate `q * l` into a 20-term cubic polynomial in Nistér elimination order:
/// `[x^3, y^3, x^2 y, x y^2, x^2 z, x^2, y^2 z, y^2, x y z, x y, x z^2, x z, x, y z^2, y z, y, z^3, z^2, z, 1]`.
#[inline]
fn poly_mul_quad_lin_add(dst: &mut [f64; 20], q: [f64; 10], l: [f64; 4]) {
    dst[0] += q[0] * l[0];
    dst[2] += q[0] * l[1] + q[2] * l[0];
    dst[4] += q[0] * l[2] + q[3] * l[0];
    dst[5] += q[0] * l[3] + q[5] * l[0];

    dst[3] += q[1] * l[0] + q[2] * l[1];
    dst[1] += q[1] * l[1];
    dst[6] += q[1] * l[2] + q[4] * l[1];
    dst[7] += q[1] * l[3] + q[6] * l[1];

    dst[8] += q[2] * l[2] + q[3] * l[1] + q[4] * l[0];
    dst[9] += q[2] * l[3] + q[5] * l[1] + q[6] * l[0];

    dst[10] += q[3] * l[2] + q[7] * l[0];
    dst[11] += q[3] * l[3] + q[5] * l[2] + q[8] * l[0];
    dst[12] += q[5] * l[3] + q[9] * l[0];

    dst[13] += q[4] * l[2] + q[7] * l[1];
    dst[14] += q[4] * l[3] + q[6] * l[2] + q[8] * l[1];
    dst[15] += q[6] * l[3] + q[9] * l[1];

    dst[16] += q[7] * l[2];
    dst[17] += q[7] * l[3] + q[8] * l[2];
    dst[18] += q[8] * l[3] + q[9] * l[2];
    dst[19] += q[9] * l[3];
}

/// Multiply two univariate polynomials given in ascending degree order (`c[0] + c[1] z + ...`).
fn uni_poly_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        for (j, &bj) in b.iter().enumerate() {
            out[i + j] += ai * bj;
        }
    }
    out
}

/// Real roots of a univariate polynomial `coeffs[0] + coeffs[1] z + ... + coeffs[d] z^d = 0`
/// via Aberth–Ehrlich iteration with Newton polishing.
#[allow(clippy::too_many_lines)]
fn real_roots_aberth(raw_coeffs: &[f64]) -> Vec<f64> {
    let mut deg = raw_coeffs.len().saturating_sub(1);
    let max_c = raw_coeffs.iter().map(|c| c.abs()).fold(0.0_f64, f64::max);
    if !max_c.is_finite() || max_c < 1e-30 {
        return Vec::new();
    }
    while deg > 0 && raw_coeffs[deg].abs() <= 1e-14 * max_c {
        deg -= 1;
    }
    if deg == 0 {
        return Vec::new();
    }
    let lead = raw_coeffs[deg];
    let coeffs: Vec<f64> = raw_coeffs[..=deg].iter().map(|&c| c / lead).collect();
    if deg == 1 {
        return vec![-coeffs[0]];
    }
    if deg == 2 {
        let b = coeffs[1];
        let c = coeffs[0];
        let disc = b * b - 4.0 * c;
        if disc < -1e-14 {
            return Vec::new();
        }
        let sd = disc.max(0.0).sqrt();
        return if sd > 1e-14 {
            vec![0.5 * (-b - sd), 0.5 * (-b + sd)]
        } else {
            vec![-0.5 * b]
        };
    }

    // Factor out exact zero roots cleanly so Aberth operates on non-zero roots.
    let mut zero_count = 0usize;
    while zero_count < deg && coeffs[zero_count].abs() <= 1e-15 {
        zero_count += 1;
    }
    let mut roots = Vec::with_capacity(deg);
    if zero_count > 0 {
        roots.push(0.0);
    }
    let p = &coeffs[zero_count..];
    let d = p.len() - 1;
    if d == 1 {
        roots.push(-p[0]);
        return roots;
    }
    if d == 0 {
        return roots;
    }

    // Fujiwara upper bound for root modulus: 2 * max_{k=1..=d} |p[d - k]|^(1/k) (tighter than
    // Cauchy's 1 + max|p_k|, avoiding overflow in z^d when a polynomial has moderately large roots).
    let mut radius = 0.0_f64;
    for k in 1..=d {
        let coeff = p[d - k].abs();
        if coeff > 0.0 {
            let term = if k == d {
                (0.5 * coeff).powf(1.0 / k as f64)
            } else {
                coeff.powf(1.0 / k as f64)
            };
            radius = radius.max(term);
        }
    }
    let radius = (2.0 * radius).clamp(0.1, 1e12);
    let mut z: Vec<(f64, f64)> = (0..d)
        .map(|k| {
            let ang = 0.2731 + 2.0 * core::f64::consts::PI * (k as f64) / (d as f64);
            let r = radius * (0.65 + 0.35 * ((k as f64 * 1.618_033_988_7) % 1.0));
            (r * ang.cos(), r * ang.sin())
        })
        .collect();

    let eval_p_dp = |zr: f64, zi: f64| -> ((f64, f64), (f64, f64)) {
        let mut pr = p[d];
        let mut pi = 0.0_f64;
        let mut dpr = 0.0_f64;
        let mut dpi = 0.0_f64;
        for &c in p[..d].iter().rev() {
            let ndpr = dpr * zr - dpi * zi + pr;
            let ndpi = dpr * zi + dpi * zr + pi;
            dpr = ndpr;
            dpi = ndpi;
            let npr = pr * zr - pi * zi + c;
            let npi = pr * zi + pi * zr;
            pr = npr;
            pi = npi;
        }
        ((pr, pi), (dpr, dpi))
    };

    for _ in 0..100 {
        let mut max_step = 0.0_f64;
        for i in 0..d {
            let (zr, zi) = z[i];
            let ((pr, pi), (dpr, dpi)) = eval_p_dp(zr, zi);
            let dp2 = dpr * dpr + dpi * dpi;
            if dp2 < 1e-30 {
                continue;
            }
            // w_newton = p(z) / p'(z)
            let nr = (pr * dpr + pi * dpi) / dp2;
            let ni = (pi * dpr - pr * dpi) / dp2;
            // sum_{j != i} 1 / (z_i - z_j)
            let mut sr = 0.0_f64;
            let mut si = 0.0_f64;
            for (j, &(zjr, zji)) in z.iter().enumerate() {
                if i == j {
                    continue;
                }
                let xr = zr - zjr;
                let xi = zi - zji;
                let x2 = xr * xr + xi * xi;
                if x2 > 1e-30 {
                    sr += xr / x2;
                    si -= xi / x2;
                }
            }
            // denom = 1 - w_newton * sum
            let dr = 1.0 - (nr * sr - ni * si);
            let di = -(nr * si + ni * sr);
            let d2 = dr * dr + di * di;
            if d2 < 1e-30 {
                continue;
            }
            let step_r = (nr * dr + ni * di) / d2;
            let step_i = (ni * dr - nr * di) / d2;
            if step_r.is_finite() && step_i.is_finite() {
                z[i].0 -= step_r;
                z[i].1 -= step_i;
                max_step = max_step.max(step_r.hypot(step_i) / z[i].0.hypot(z[i].1).max(1.0));
            }
        }
        if max_step < 1e-14 {
            break;
        }
    }

    for (re, im) in z {
        if !re.is_finite() || !im.is_finite() || im.abs() > 1e-5 * re.abs().max(1.0) {
            continue;
        }
        let mut x = re;
        for _ in 0..8 {
            let mut fv = p[d];
            let mut df = 0.0_f64;
            for &c in p[..d].iter().rev() {
                df = df * x + fv;
                fv = fv * x + c;
            }
            if df.abs() < 1e-15 {
                break;
            }
            let step = fv / df;
            let lim = x.abs().max(1.0);
            if !step.is_finite() || step.abs() > lim {
                break;
            }
            x -= step;
            if step.abs() < 1e-15 * lim {
                break;
            }
        }
        if x.is_finite()
            && !roots
                .iter()
                .any(|&r| (r - x).abs() < 1e-9 * x.abs().max(1.0))
        {
            roots.push(x);
        }
    }
    roots
}

/// Core Nistér 5-pt algebraic solver given 4 null-space basis matrices `[X, Y, Z, W]`.
///
/// Returns `(candidates, piv_ratio, max_sv_defect)` where `piv_ratio = min_piv / max_piv` measures
/// the conditioning of the 10×10 leading Macaulay block and `max_sv_defect` is the worst
/// pre-projection Essential singular-value defect among accepted hypotheses.
#[allow(clippy::too_many_lines)]
fn essential_5pt_from_basis(
    basis: &[FixedMatrix<f64, 3, 3>; 4],
) -> (Vec<FixedMatrix<f64, 3, 3>>, f64, f64) {
    let e: [[[f64; 4]; 3]; 3] = core::array::from_fn(|r| {
        core::array::from_fn(|c| {
            [
                basis[0][(r, c)],
                basis[1][(r, c)],
                basis[2][(r, c)],
                basis[3][(r, c)],
            ]
        })
    });

    // EE^T (3x3 symmetric quadratic polynomials) and trace(EE^T).
    let mut eet = [[[0.0_f64; 10]; 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            let mut acc = [0.0_f64; 10];
            for (eik, ejk) in e[i].iter().zip(e[j].iter()) {
                let prod = poly_mul_lin(*eik, *ejk);
                for m in 0..10 {
                    acc[m] += prod[m];
                }
            }
            eet[i][j] = acc;
            eet[j][i] = acc;
        }
    }
    let mut trace = [0.0_f64; 10];
    for m in 0..10 {
        trace[m] = eet[0][0][m] + eet[1][1][m] + eet[2][2][m];
    }

    // M = 2 E E^T - tr(E E^T) I
    let mut mat_m = [[[0.0_f64; 10]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for m in 0..10 {
                mat_m[i][j][m] = 2.0 * eet[i][j][m] - if i == j { trace[m] } else { 0.0 };
            }
        }
    }

    // 10 cubic equations in 20 monomials: 9 Demazure equations (M * E = 0) + 1 det(E) = 0.
    let mut a = [[0.0_f64; 20]; 10];
    for i in 0..3 {
        for j in 0..3 {
            let row = &mut a[i * 3 + j];
            for (k, ek) in e.iter().enumerate() {
                poly_mul_quad_lin_add(row, mat_m[i][k], ek[j]);
            }
        }
    }
    // det(E) via cofactor expansion along row 2.
    {
        let p01 = poly_mul_lin(e[0][1], e[1][2]);
        let p02 = poly_mul_lin(e[0][2], e[1][1]);
        let c20: [f64; 10] = core::array::from_fn(|m| p01[m] - p02[m]);
        let q01 = poly_mul_lin(e[0][2], e[1][0]);
        let q02 = poly_mul_lin(e[0][0], e[1][2]);
        let c21: [f64; 10] = core::array::from_fn(|m| q01[m] - q02[m]);
        let r01 = poly_mul_lin(e[0][0], e[1][1]);
        let r02 = poly_mul_lin(e[0][1], e[1][0]);
        let c22: [f64; 10] = core::array::from_fn(|m| r01[m] - r02[m]);
        poly_mul_quad_lin_add(&mut a[9], c20, e[2][0]);
        poly_mul_quad_lin_add(&mut a[9], c21, e[2][1]);
        poly_mul_quad_lin_add(&mut a[9], c22, e[2][2]);
    }

    // Gauss–Jordan elimination on first 10 columns with partial pivoting.
    let mut min_piv = f64::INFINITY;
    let mut max_piv = 0.0_f64;
    for col in 0..10 {
        let mut piv_row = col;
        let mut piv_val = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val < 1e-13 {
            return (Vec::new(), 0.0, f64::INFINITY);
        }
        min_piv = min_piv.min(piv_val);
        max_piv = max_piv.max(piv_val);
        if piv_row != col {
            a.swap(col, piv_row);
        }
        let inv_piv = 1.0 / a[col][col];
        for v in &mut a[col][col..20] {
            *v *= inv_piv;
        }
        a[col][col] = 1.0;
        let piv_copy = a[col];
        for (r, row) in a.iter_mut().enumerate() {
            if r == col {
                continue;
            }
            let factor = row[col];
            if factor == 0.0 {
                continue;
            }
            for c in col..20 {
                row[c] -= factor * piv_copy[c];
            }
            row[col] = 0.0;
        }
    }

    // Form Nistér's 3x3 univariate polynomial matrix B(z) from rows (4,5), (6,7), (8,9).
    let pairs = [(4usize, 5usize), (6, 7), (8, 9)];
    let mut bx = [[0.0_f64; 4]; 3];
    let mut by = [[0.0_f64; 4]; 3];
    let mut b1 = [[0.0_f64; 5]; 3];
    for (i, &(rz, r1)) in pairs.iter().enumerate() {
        bx[i] = [
            a[rz][12],
            a[rz][11] - a[r1][12],
            a[rz][10] - a[r1][11],
            -a[r1][10],
        ];
        by[i] = [
            a[rz][15],
            a[rz][14] - a[r1][15],
            a[rz][13] - a[r1][14],
            -a[r1][13],
        ];
        b1[i] = [
            a[rz][19],
            a[rz][18] - a[r1][19],
            a[rz][17] - a[r1][18],
            a[rz][16] - a[r1][17],
            -a[r1][16],
        ];
    }

    // Exact degree-10 determinant det(B(z)) = b1[0]*(bx[1]*by[2] - by[1]*bx[2]) + ...
    let minor_xy = |r0: usize, r1: usize| -> Vec<f64> {
        let p = uni_poly_mul(&bx[r0], &by[r1]);
        let q = uni_poly_mul(&by[r0], &bx[r1]);
        p.into_iter().zip(q).map(|(u, v)| u - v).collect()
    };
    let d0 = uni_poly_mul(&b1[0], &minor_xy(1, 2));
    let d1 = uni_poly_mul(&b1[1], &minor_xy(0, 2));
    let d2 = uni_poly_mul(&b1[2], &minor_xy(0, 1));
    let mut det_poly = [0.0_f64; 11];
    for k in 0..11 {
        det_poly[k] = d0[k] - d1[k] + d2[k];
    }

    let z_roots = real_roots_aberth(&det_poly);
    let eval4 = |c: &[f64; 4], z: f64| ((c[3] * z + c[2]) * z + c[1]) * z + c[0];
    let eval5 = |c: &[f64; 5], z: f64| (((c[4] * z + c[3]) * z + c[2]) * z + c[1]) * z + c[0];

    let piv_ratio = if max_piv > 0.0 {
        min_piv / max_piv
    } else {
        0.0
    };
    let mut out = Vec::with_capacity(z_roots.len());
    let mut max_defect = 0.0_f64;
    for z in z_roots {
        let rows: [Vector3<f64>; 3] = core::array::from_fn(|i| {
            Vector3::new(eval4(&bx[i], z), eval4(&by[i], z), eval5(&b1[i], z))
        });
        let crosses = [
            rows[0].cross(rows[1]),
            rows[0].cross(rows[2]),
            rows[1].cross(rows[2]),
        ];
        let best_v = crosses
            .into_iter()
            .max_by(|u, v| u.norm_squared().total_cmp(&v.norm_squared()))
            .unwrap_or(Vector3::new(0.0, 0.0, 0.0));
        let v_norm = best_v.norm();
        if !v_norm.is_finite() || v_norm < 1e-18 || best_v.z.abs() < 1e-12 * v_norm {
            continue;
        }
        let x = best_v.x / best_v.z;
        let y = best_v.y / best_v.z;
        let e_raw = basis[0] * x + basis[1] * y + basis[2] * z + basis[3];
        let e_norm = e_raw.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !e_norm.is_finite() || e_norm < 1e-12 {
            continue;
        }
        let e_unit = e_raw * (1.0 / e_norm);
        let Ok(arr) = Array2::from_shape_vec([3, 3], e_unit.iter().copied().collect()) else {
            continue;
        };
        let Ok(svd) = svd_decompose(&arr.view()) else {
            continue;
        };
        let s0 = svd.singular_values[0];
        let s1 = svd.singular_values[1];
        let s2 = svd.singular_values[2];
        if !s0.is_finite() || s0 < 1e-12 {
            continue;
        }
        let defect = ((s0 - s1).abs() / s0).max(s2.abs() / s0);
        if !defect.is_finite() || defect > 1e-2 {
            continue;
        }
        max_defect = max_defect.max(defect);
        let u = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
            core::array::from_fn(|c| svd.left_singular_vectors[[r, c]])
        }));
        let v = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
            core::array::from_fn(|c| svd.right_singular_vectors[[r, c]])
        }));
        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
        let sig = FixedMatrix::from_rows([
            [inv_sqrt2, 0.0, 0.0],
            [0.0, inv_sqrt2, 0.0],
            [0.0, 0.0, 0.0],
        ]);
        let cand = u * sig * v.transpose();
        let is_dup = out.iter().any(|prev: &FixedMatrix<f64, 3, 3>| {
            let d_pos: f64 = prev
                .iter()
                .zip(cand.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            let d_neg: f64 = prev
                .iter()
                .zip(cand.iter())
                .map(|(a, b)| (a + b).powi(2))
                .sum();
            d_pos.min(d_neg) < 1e-10
        });
        if !is_dup {
            out.push(cand);
        }
    }
    (out, piv_ratio, max_defect)
}

/// Apply an orthogonal 4×4 rotation (product of Givens rotations) to the 4-D null-space basis
/// so axis-aligned motions (`R = I`, pure X/Y/Z translation) never align with `w = 0` or produce
/// zero pivots in the 10×20 Macaulay Gauss–Jordan elimination.
fn mix_null_basis(
    basis: &[FixedMatrix<f64, 3, 3>; 4],
    angles: [f64; 4],
) -> [FixedMatrix<f64, 3, 3>; 4] {
    let mut b = *basis;
    let pairs = [(0usize, 3usize), (1, 2), (0, 1), (2, 3)];
    for (&(i, j), &ang) in pairs.iter().zip(angles.iter()) {
        let (s, c) = ang.sin_cos();
        let bi = b[i];
        let bj = b[j];
        b[i] = bi * c + bj * s;
        b[j] = bj * c - bi * s;
    }
    b
}

/// Compute Nistér minimal 5-point Essential matrix hypotheses (`up to 10` calibrated solutions).
///
/// Works on both general 3-D and planar scenes (where uncalibrated 7-pt / 8-pt solvers are
/// degenerate), returning unit-Frobenius Essential matrices with singular values `(1/√2, 1/√2, 0)`
/// (`cv2.findEssentialMat(..., cv2.LMEDS / RANSAC)` minimal kernel equivalent).
#[must_use]
pub fn essential_5pt(x1: &[Vector2<f64>], x2: &[Vector2<f64>]) -> Vec<FixedMatrix<f64, 3, 3>> {
    if x1.len() != 5 || x2.len() != 5 {
        return Vec::new();
    }
    let mut a = Vec::with_capacity(9 * 9);
    for (&p1, &p2) in x1.iter().zip(x2.iter()) {
        if !p1.x.is_finite() || !p1.y.is_finite() || !p2.x.is_finite() || !p2.y.is_finite() {
            return Vec::new();
        }
        // Row-normalize by 1 / (||[p1,1]|| * ||[p2,1]||) for uniform conditioning across wide FOVs.
        let inv_n = 1.0
            / ((p1.x * p1.x + p1.y * p1.y + 1.0).sqrt() * (p2.x * p2.x + p2.y * p2.y + 1.0).sqrt());
        a.extend_from_slice(&[
            p2.x * p1.x * inv_n,
            p2.x * p1.y * inv_n,
            p2.x * inv_n,
            p2.y * p1.x * inv_n,
            p2.y * p1.y * inv_n,
            p2.y * inv_n,
            p1.x * inv_n,
            p1.y * inv_n,
            inv_n,
        ]);
    }
    a.resize(9 * 9, 0.0);
    let Ok(mat) = Array2::from_shape_vec([9, 9], a) else {
        return Vec::new();
    };
    let Ok(svd) = svd_decompose(&mat.view()) else {
        return Vec::new();
    };
    let s0 = svd.singular_values[0];
    let s4 = svd.singular_values[4];
    if !s0.is_finite() || s0 < 1e-12 || !s4.is_finite() || s4 <= 1e-10 * s0 {
        return Vec::new();
    }
    let v = &svd.right_singular_vectors;
    let basis: [FixedMatrix<f64, 3, 3>; 4] = core::array::from_fn(|k| {
        FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
            core::array::from_fn(|c| v[[r * 3 + c, 5 + k]])
        }))
    });
    // Mix basis with irrational-angle SO(4) rotations; retry alternate bases whenever the leading
    // 10×10 Macaulay block is poorly conditioned or pre-projection singular-value defect is large.
    let filter_sols = |mut sols: Vec<FixedMatrix<f64, 3, 3>>| -> Vec<FixedMatrix<f64, 3, 3>> {
        sols.retain(|e| {
            x1.iter().zip(x2.iter()).all(|(&p1, &p2)| {
                let v1 = Vector3::new(p1.x, p1.y, 1.0).normalize();
                let v2 = Vector3::new(p2.x, p2.y, 1.0).normalize();
                let alg = v2.dot(*e * v1).abs();
                let samp = sampson_distance_sq(e, p1, p2);
                alg < 1e-4 && (samp < 1e-6 || alg < 1e-8)
            })
        });
        sols
    };
    let angle_sets = [
        [0.731, 1.193, 0.417, 0.893],
        [1.412, 0.319, 1.071, 0.623],
        [0.293, 1.317, 0.829, 0.511],
    ];
    let mut best_sols: Vec<FixedMatrix<f64, 3, 3>> = Vec::new();
    let mut best_score = (0.0_f64, f64::INFINITY);
    for angles in angle_sets {
        let mixed = mix_null_basis(&basis, angles);
        let (raw_sols, piv_ratio, max_defect) = essential_5pt_from_basis(&mixed);
        let sols = filter_sols(raw_sols);
        let is_good = !sols.is_empty() && piv_ratio >= 1e-3 && max_defect <= 1e-5;
        if is_good {
            return sols;
        }
        if !sols.is_empty()
            && (best_sols.is_empty()
                || max_defect < best_score.1
                || ((max_defect - best_score.1).abs() <= 1e-12 && piv_ratio > best_score.0))
        {
            best_sols = sols;
            best_score = (piv_ratio, max_defect);
        }
    }
    best_sols
}

/// Compute normalized 8-point Essential matrix from normalized camera rays `(x1, x2)`.
#[must_use]
pub fn essential_8pt(x1: &[Vector2<f64>], x2: &[Vector2<f64>]) -> Option<FixedMatrix<f64, 3, 3>> {
    let f = fundamental_8pt(x1, x2)?;
    let arr = Array2::from_shape_vec([3, 3], f.iter().copied().collect()).ok()?;
    let svd = svd_decompose(&arr.view()).ok()?;
    if !svd.singular_values[1].is_finite() || svd.singular_values[1] <= 1e-12 {
        return None;
    }
    let u = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| svd.left_singular_vectors[[r, c]])
    }));
    let v = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| svd.right_singular_vectors[[r, c]])
    }));
    let vt = v.transpose();
    let avg = 0.5 * (svd.singular_values[0] + svd.singular_values[1]);
    let mut sig = FixedMatrix::<f64, 3, 3>::zeros();
    sig[(0, 0)] = avg;
    sig[(1, 1)] = avg;
    Some(u * sig * vt)
}

/// Decompose an Essential matrix into the 4 candidate `(R, t)` relative poses (`||t|| = 1`).
#[must_use]
pub fn decompose_essential(e: &FixedMatrix<f64, 3, 3>) -> Option<[CameraPose; 4]> {
    let arr = Array2::from_shape_vec([3, 3], e.iter().copied().collect()).ok()?;
    let svd = svd_decompose(&arr.view()).ok()?;
    if !svd.singular_values[1].is_finite() || svd.singular_values[1] <= 1e-12 {
        return None;
    }
    let mut u = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| svd.left_singular_vectors[[r, c]])
    }));
    let v = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| svd.right_singular_vectors[[r, c]])
    }));
    let mut vt = v.transpose();
    if u.determinant() < 0.0 {
        u = -u;
    }
    if vt.determinant() < 0.0 {
        vt = -vt;
    }
    let w = FixedMatrix::from_rows([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
    let r1 = u * w * vt;
    let r2 = u * w.transpose() * vt;
    let t = Vector3::new(u[(0, 2)], u[(1, 2)], u[(2, 2)]);
    Some([
        CameraPose::new(r1, t),
        CameraPose::new(r1, -t),
        CameraPose::new(r2, t),
        CameraPose::new(r2, -t),
    ])
}

/// Select the cheirality-consistent pose `(R, t)` among the 4 Essential decompositions.
#[must_use]
pub fn recover_pose_from_essential(
    e: &FixedMatrix<f64, 3, 3>,
    x1: &[Vector2<f64>],
    x2: &[Vector2<f64>],
) -> Option<(CameraPose, usize)> {
    let cands = decompose_essential(e)?;
    let p1 = CameraPose::identity();
    let mut best = (cands[0], 0usize);
    for pose in cands {
        let mut front = 0usize;
        for (&a, &b) in x1.iter().zip(x2.iter()) {
            if let Some(pw) = triangulate_two_view(&p1, a, &pose, b) {
                let c1 = p1.transform_point(pw);
                let c2 = pose.transform_point(pw);
                if c1.z > 0.0 && c2.z > 0.0 {
                    front += 1;
                }
            }
        }
        if front > best.1 {
            best = (pose, front);
        }
    }
    (best.1 > 0).then_some(best)
}

/// Build an Essential matrix `E = [t]ₓ R` from a pose (useful for analytical oracles).
#[must_use]
pub fn essential_from_pose(pose: &CameraPose) -> FixedMatrix<f64, 3, 3> {
    skew(pose.t) * pose.r
}

/// Compute normalized 4-point DLT Homography `H` satisfying `dst ~ H * src`.
#[must_use]
pub fn homography_dlt(
    src: &[Vector2<f64>],
    dst: &[Vector2<f64>],
) -> Option<FixedMatrix<f64, 3, 3>> {
    if src.len() < 4 || src.len() != dst.len() {
        return None;
    }
    let (ns, ts) = hartley_normalize(src)?;
    let (nd, td) = hartley_normalize(dst)?;
    let rows = src.len() * 2;
    let pad_rows = rows.max(9);
    let mut a = Vec::with_capacity(pad_rows * 9);
    for (&s, &d) in ns.iter().zip(nd.iter()) {
        a.extend_from_slice(&[-s.x, -s.y, -1.0, 0.0, 0.0, 0.0, d.x * s.x, d.x * s.y, d.x]);
        a.extend_from_slice(&[0.0, 0.0, 0.0, -s.x, -s.y, -1.0, d.y * s.x, d.y * s.y, d.y]);
    }
    // Zero-pad to >= 9 rows because `leto_ops::svd_decompose` returns a thin SVD.
    a.resize(pad_rows * 9, 0.0);
    let mat = Array2::from_shape_vec([pad_rows, 9], a).ok()?;
    let svd = svd_decompose(&mat.view()).ok()?;
    let v = &svd.right_singular_vectors;
    let h_n = FixedMatrix::<f64, 3, 3>::from_rows(core::array::from_fn(|r| {
        core::array::from_fn(|c| v[[r * 3 + c, 8]])
    }));
    if !h_n.iter().all(|val| val.is_finite()) || h_n.determinant().abs() < 1e-10 {
        return None;
    }
    let td_inv = td.try_inverse()?;
    let mut h = td_inv * h_n * ts;
    if !h.iter().all(|val| val.is_finite()) {
        return None;
    }
    if h[(2, 2)].abs() > 1e-12 {
        h = h * (1.0 / h[(2, 2)]);
    } else {
        let norm = h.iter().map(|val| val * val).sum::<f64>().sqrt();
        if !norm.is_finite() || norm <= 1e-12 {
            return None;
        }
        h *= 1.0 / norm;
    }
    Some(h)
}

/// RANSAC minimal solver for Nistér 5-point Essential matrix estimation (`up to 10` hypotheses).
pub struct Essential5PtSolver<'a> {
    /// Normalized ray coords `(x/z, y/z)` in view 1.
    pub x1: &'a [Vector2<f64>],
    /// Normalized ray coords `(x/z, y/z)` in view 2.
    pub x2: &'a [Vector2<f64>],
}

impl MinimalSolver for Essential5PtSolver<'_> {
    type Model = FixedMatrix<f64, 3, 3>;
    const MIN_SAMPLES: usize = 5;

    fn estimate(&self, sample: &[usize]) -> Vec<Self::Model> {
        let p1: Vec<_> = sample.iter().map(|&i| self.x1[i]).collect();
        let p2: Vec<_> = sample.iter().map(|&i| self.x2[i]).collect();
        essential_5pt(&p1, &p2)
    }

    fn error(&self, model: &Self::Model, idx: usize) -> f64 {
        sampson_distance_sq(model, self.x1[idx], self.x2[idx]).sqrt()
    }

    fn len(&self) -> usize {
        self.x1.len().min(self.x2.len())
    }
}

/// RANSAC minimal solver for normalized 8-point Essential matrix estimation.
pub struct Essential8PtSolver<'a> {
    /// Normalized ray coords `(x/z, y/z)` in view 1.
    pub x1: &'a [Vector2<f64>],
    /// Normalized ray coords `(x/z, y/z)` in view 2.
    pub x2: &'a [Vector2<f64>],
}

impl MinimalSolver for Essential8PtSolver<'_> {
    type Model = FixedMatrix<f64, 3, 3>;
    const MIN_SAMPLES: usize = 8;

    fn estimate(&self, sample: &[usize]) -> Vec<Self::Model> {
        let p1: Vec<_> = sample.iter().map(|&i| self.x1[i]).collect();
        let p2: Vec<_> = sample.iter().map(|&i| self.x2[i]).collect();
        essential_8pt(&p1, &p2).into_iter().collect()
    }

    fn error(&self, model: &Self::Model, idx: usize) -> f64 {
        sampson_distance_sq(model, self.x1[idx], self.x2[idx]).sqrt()
    }

    fn len(&self) -> usize {
        self.x1.len().min(self.x2.len())
    }
}

/// RANSAC minimal solver for 4-point Homography estimation.
pub struct HomographySolver<'a> {
    /// Source 2-D points.
    pub src: &'a [Vector2<f64>],
    /// Destination 2-D points.
    pub dst: &'a [Vector2<f64>],
}

impl MinimalSolver for HomographySolver<'_> {
    type Model = FixedMatrix<f64, 3, 3>;
    const MIN_SAMPLES: usize = 4;

    fn estimate(&self, sample: &[usize]) -> Vec<Self::Model> {
        let s: Vec<_> = sample.iter().map(|&i| self.src[i]).collect();
        let d: Vec<_> = sample.iter().map(|&i| self.dst[i]).collect();
        homography_dlt(&s, &d).into_iter().collect()
    }

    fn error(&self, model: &Self::Model, idx: usize) -> f64 {
        let s = self.src[idx];
        let d = self.dst[idx];
        let p = *model * Vector3::new(s.x, s.y, 1.0);
        if p.z.abs() < 1e-12 {
            return f64::INFINITY;
        }
        ((p.x / p.z - d.x).powi(2) + (p.y / p.z - d.y).powi(2)).sqrt()
    }

    fn len(&self) -> usize {
        self.src.len().min(self.dst.len())
    }
}

/// RANSAC minimal solver for normalized 8-point Fundamental matrix estimation.
pub struct Fundamental8PtSolver<'a> {
    /// Pixel coordinates in view 1.
    pub pts1: &'a [Vector2<f64>],
    /// Pixel coordinates in view 2.
    pub pts2: &'a [Vector2<f64>],
}

impl MinimalSolver for Fundamental8PtSolver<'_> {
    type Model = FixedMatrix<f64, 3, 3>;
    const MIN_SAMPLES: usize = 8;

    fn estimate(&self, sample: &[usize]) -> Vec<Self::Model> {
        let p1: Vec<_> = sample.iter().map(|&i| self.pts1[i]).collect();
        let p2: Vec<_> = sample.iter().map(|&i| self.pts2[i]).collect();
        fundamental_8pt(&p1, &p2).into_iter().collect()
    }

    fn error(&self, model: &Self::Model, idx: usize) -> f64 {
        sampson_distance_sq(model, self.pts1[idx], self.pts2[idx]).sqrt()
    }

    fn len(&self) -> usize {
        self.pts1.len().min(self.pts2.len())
    }
}

/// RANSAC minimal solver for minimal 7-point Fundamental matrix estimation (`1..=3` hypotheses).
pub struct Fundamental7PtSolver<'a> {
    /// Pixel coordinates in view 1.
    pub pts1: &'a [Vector2<f64>],
    /// Pixel coordinates in view 2.
    pub pts2: &'a [Vector2<f64>],
}

impl MinimalSolver for Fundamental7PtSolver<'_> {
    type Model = FixedMatrix<f64, 3, 3>;
    const MIN_SAMPLES: usize = 7;

    fn estimate(&self, sample: &[usize]) -> Vec<Self::Model> {
        let p1: Vec<_> = sample.iter().map(|&i| self.pts1[i]).collect();
        let p2: Vec<_> = sample.iter().map(|&i| self.pts2[i]).collect();
        fundamental_7pt(&p1, &p2)
    }

    fn error(&self, model: &Self::Model, idx: usize) -> f64 {
        sampson_distance_sq(model, self.pts1[idx], self.pts2[idx]).sqrt()
    }

    fn len(&self) -> usize {
        self.pts1.len().min(self.pts2.len())
    }
}

/// Robustly estimate a Fundamental matrix `F` via MSAC over minimal 7-point hypotheses.
///
/// Requires `>= 7` correspondences; refines on inliers with [`fundamental_8pt`] when `>= 8`
/// inliers are found.
#[must_use]
pub fn find_fundamental_7pt_ransac(
    pts1: &[Vector2<f64>],
    pts2: &[Vector2<f64>],
    threshold_px: f64,
    seed: u64,
) -> Option<(FixedMatrix<f64, 3, 3>, Vec<usize>)> {
    if pts1.len() != pts2.len() || pts1.len() < 7 {
        return None;
    }
    let res = run_ransac::<_, Msac>(
        &Fundamental7PtSolver { pts1, pts2 },
        RansacConfig {
            threshold: threshold_px,
            seed,
            ..RansacConfig::default()
        },
    )
    .ok()?;
    let in1: Vec<_> = res.inliers.iter().map(|&i| pts1[i]).collect();
    let in2: Vec<_> = res.inliers.iter().map(|&i| pts2[i]).collect();
    let t2 = threshold_px * threshold_px;
    let msac_cost = |f: &FixedMatrix<f64, 3, 3>| -> f64 {
        pts1.iter()
            .zip(pts2.iter())
            .map(|(&a, &b)| sampson_distance_sq(f, a, b).min(t2))
            .sum()
    };
    let refined = if in1.len() >= 8
        && let Some(cand) = fundamental_8pt(&in1, &in2)
        && msac_cost(&cand) <= msac_cost(&res.model) + 1e-12
    {
        cand
    } else {
        res.model
    };
    Some((refined, res.inliers))
}

/// Robustly estimate a Fundamental matrix `F` via MSAC over normalized 8-point hypotheses.
#[must_use]
pub fn find_fundamental_ransac(
    pts1: &[Vector2<f64>],
    pts2: &[Vector2<f64>],
    threshold_px: f64,
    seed: u64,
) -> Option<(FixedMatrix<f64, 3, 3>, Vec<usize>)> {
    let res = run_ransac::<_, Msac>(
        &Fundamental8PtSolver { pts1, pts2 },
        RansacConfig {
            threshold: threshold_px,
            seed,
            ..RansacConfig::default()
        },
    )
    .ok()?;
    let in1: Vec<_> = res.inliers.iter().map(|&i| pts1[i]).collect();
    let in2: Vec<_> = res.inliers.iter().map(|&i| pts2[i]).collect();
    let refined = fundamental_8pt(&in1, &in2).unwrap_or(res.model);
    Some((refined, res.inliers))
}

/// Robustly estimate an Essential matrix `E` via MSAC over Nistér 5-point hypotheses.
///
/// Works on both general 3-D and planar scenes (`>= 5` correspondences). Optionally polishes on
/// inliers with [`essential_8pt`] only when `>= 8` inliers are found and the MSAC cost does not
/// increase (protecting planar scenes where 8-pt is degenerate).
#[must_use]
pub fn find_essential_5pt_ransac(
    x1: &[Vector2<f64>],
    x2: &[Vector2<f64>],
    threshold_norm: f64,
    seed: u64,
) -> Option<(FixedMatrix<f64, 3, 3>, Vec<usize>)> {
    if x1.len() != x2.len() || x1.len() < 5 {
        return None;
    }
    let res = run_ransac::<_, Msac>(
        &Essential5PtSolver { x1, x2 },
        RansacConfig {
            threshold: threshold_norm,
            seed,
            ..RansacConfig::default()
        },
    )
    .ok()?;
    let in1: Vec<_> = res.inliers.iter().map(|&i| x1[i]).collect();
    let in2: Vec<_> = res.inliers.iter().map(|&i| x2[i]).collect();
    let t2 = threshold_norm * threshold_norm;
    let msac_cost = |e: &FixedMatrix<f64, 3, 3>| -> f64 {
        x1.iter()
            .zip(x2.iter())
            .map(|(&a, &b)| sampson_distance_sq(e, a, b).min(t2))
            .sum()
    };
    let refined = if in1.len() >= 8
        && let Some(cand) = essential_8pt(&in1, &in2)
        && msac_cost(&cand) <= msac_cost(&res.model) + 1e-12
    {
        cand
    } else {
        res.model
    };
    Some((refined, res.inliers))
}

/// Robustly estimate an Essential matrix `E` via MSAC over normalized 8-point hypotheses.
#[must_use]
pub fn find_essential_ransac(
    x1: &[Vector2<f64>],
    x2: &[Vector2<f64>],
    threshold_norm: f64,
    seed: u64,
) -> Option<(FixedMatrix<f64, 3, 3>, Vec<usize>)> {
    let res = run_ransac::<_, Msac>(
        &Essential8PtSolver { x1, x2 },
        RansacConfig {
            threshold: threshold_norm,
            seed,
            ..RansacConfig::default()
        },
    )
    .ok()?;
    let in1: Vec<_> = res.inliers.iter().map(|&i| x1[i]).collect();
    let in2: Vec<_> = res.inliers.iter().map(|&i| x2[i]).collect();
    let refined = essential_8pt(&in1, &in2).unwrap_or(res.model);
    Some((refined, res.inliers))
}

/// Robustly estimate a projective Homography `H` via MSAC over 4-point DLT hypotheses.
#[must_use]
pub fn find_homography_ransac(
    src: &[Vector2<f64>],
    dst: &[Vector2<f64>],
    threshold_px: f64,
    seed: u64,
) -> Option<(FixedMatrix<f64, 3, 3>, Vec<usize>)> {
    let res = run_ransac::<_, Msac>(
        &HomographySolver { src, dst },
        RansacConfig {
            threshold: threshold_px,
            seed,
            ..RansacConfig::default()
        },
    )
    .ok()?;
    let ins: Vec<_> = res.inliers.iter().map(|&i| src[i]).collect();
    let ind: Vec<_> = res.inliers.iter().map(|&i| dst[i]).collect();
    let refined = homography_dlt(&ins, &ind).unwrap_or(res.model);
    Some((refined, res.inliers))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::so3_exp;

    #[test]
    fn minimal_8pt_essential_4pt_homography_and_ransac_never_panic() {
        let gt_pose = CameraPose::new(
            so3_exp(Vector3::new(0.05, -0.18, 0.04)),
            Vector3::new(0.8, -0.15, 0.2).normalize(),
        );
        let pts = [
            Vector3::new(-1.0, -0.8, 4.0),
            Vector3::new(1.1, -0.7, 4.5),
            Vector3::new(-0.9, 0.9, 5.0),
            Vector3::new(1.0, 0.85, 4.2),
            Vector3::new(0.1, 0.2, 6.0),
            Vector3::new(-0.4, 0.3, 3.8),
            Vector3::new(0.5, -0.5, 5.5),
            Vector3::new(0.2, 0.7, 4.7),
        ];
        let x1: Vec<_> = pts
            .iter()
            .map(|p| Vector2::new(p.x / p.z, p.y / p.z))
            .collect();
        let x2: Vec<_> = pts
            .iter()
            .map(|&p| {
                let q = gt_pose.transform_point(p);
                Vector2::new(q.x / q.z, q.y / q.z)
            })
            .collect();
        assert!(essential_8pt(&x1, &x2).is_some());
        assert!(fundamental_8pt(&x1, &x2).is_some());
        assert!(find_essential_ransac(&x1, &x2, 1e-3, 11).is_some());
        assert!(find_fundamental_ransac(&x1, &x2, 1e-3, 11).is_some());

        let h_gt =
            FixedMatrix::from_rows([[1.1, 0.05, 10.0], [-0.03, 0.95, -5.0], [0.0005, 0.0, 1.0]]);
        let src = [
            Vector2::new(0.0, 0.0),
            Vector2::new(100.0, 0.0),
            Vector2::new(100.0, 80.0),
            Vector2::new(0.0, 80.0),
        ];
        let dst: Vec<_> = src
            .iter()
            .map(|s| {
                let p = h_gt * Vector3::new(s.x, s.y, 1.0);
                Vector2::new(p.x / p.z, p.y / p.z)
            })
            .collect();
        let h_est = homography_dlt(&src, &dst).unwrap();
        assert!((h_est[(0, 2)] - 10.0).abs() < 1e-9);
        assert!(find_homography_ransac(&src, &dst, 1.0, 7).is_some());
    }

    #[test]
    fn essential_8pt_recovers_pose_from_synthetic_points() {
        let gt_pose = CameraPose::new(
            so3_exp(Vector3::new(0.05, -0.18, 0.04)),
            Vector3::new(0.8, -0.15, 0.2).normalize(),
        );
        let pts3d = [
            Vector3::new(-1.2, -0.9, 4.2),
            Vector3::new(1.1, -0.8, 5.1),
            Vector3::new(-1.0, 1.0, 4.8),
            Vector3::new(1.3, 0.9, 3.9),
            Vector3::new(-0.3, -0.4, 3.5),
            Vector3::new(0.4, 0.2, 6.0),
            Vector3::new(-0.8, 0.3, 5.5),
            Vector3::new(0.7, -0.6, 4.6),
            Vector3::new(0.0, 0.8, 3.7),
            Vector3::new(-0.5, 0.6, 6.2),
        ];
        let x1: Vec<_> = pts3d
            .iter()
            .map(|p| Vector2::new(p.x / p.z, p.y / p.z))
            .collect();
        let x2: Vec<_> = pts3d
            .iter()
            .map(|&p| {
                let q = gt_pose.transform_point(p);
                Vector2::new(q.x / q.z, q.y / q.z)
            })
            .collect();
        let e = essential_8pt(&x1, &x2).unwrap();
        let (est, front) = recover_pose_from_essential(&e, &x1, &x2).unwrap();
        assert_eq!(front, pts3d.len());
        let rot_err = est.rotation_angle_rad(&gt_pose);
        let t_err = (est.t.normalize() - gt_pose.t.normalize()).norm();
        assert!(
            rot_err < 1e-8,
            "rot_err={rot_err}, t_err={t_err}, front={front}"
        );
        assert!(t_err < 1e-8, "t_err={t_err}");
    }

    #[test]
    fn homography_dlt_exact_recovery() {
        let h_gt =
            FixedMatrix::from_rows([[1.2, -0.3, 15.0], [0.2, 0.95, -8.0], [0.001, -0.002, 1.0]]);
        let src = [
            Vector2::new(0.0, 0.0),
            Vector2::new(100.0, 0.0),
            Vector2::new(100.0, 80.0),
            Vector2::new(0.0, 80.0),
            Vector2::new(50.0, 40.0),
        ];
        let dst: Vec<_> = src
            .iter()
            .map(|s| {
                let p = h_gt * Vector3::new(s.x, s.y, 1.0);
                Vector2::new(p.x / p.z, p.y / p.z)
            })
            .collect();
        let est = homography_dlt(&src, &dst).unwrap();
        for (&s, &d) in src.iter().zip(dst.iter()) {
            let p = est * Vector3::new(s.x, s.y, 1.0);
            let err = ((p.x / p.z - d.x).powi(2) + (p.y / p.z - d.y).powi(2)).sqrt();
            assert!(err < 1e-9, "homography err {err}");
        }
        assert!(decompose_essential(&FixedMatrix::zeros()).is_none());
        // Round 5 bug fix: collinear 4-point homography must return None instead of singular H.
        let col_src = [
            Vector2::new(0.0, 0.0),
            Vector2::new(10.0, 0.0),
            Vector2::new(20.0, 0.0),
            Vector2::new(10.0, 5.0),
        ];
        let col_dst = [
            Vector2::new(0.0, 0.0),
            Vector2::new(20.0, 0.0),
            Vector2::new(40.0, 0.0),
            Vector2::new(50.0, 0.0),
        ];
        assert!(homography_dlt(&col_src, &col_dst).is_none());
    }

    #[test]
    fn fundamental_7pt_recovers_exact_epipolar_geometry_and_ransac_rejects_outliers() {
        let k = FixedMatrix::from_rows([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]]);
        let gt_pose = CameraPose::new(
            so3_exp(Vector3::new(0.08, -0.21, 0.05)),
            Vector3::new(0.75, -0.2, 0.3),
        );
        let pts3d = [
            Vector3::new(-1.3, -0.8, 4.1),
            Vector3::new(1.2, -0.9, 5.3),
            Vector3::new(-1.1, 1.1, 4.7),
            Vector3::new(1.0, 0.85, 3.8),
            Vector3::new(-0.2, -0.35, 3.4),
            Vector3::new(0.55, 0.25, 6.1),
            Vector3::new(-0.75, 0.45, 5.4),
            Vector3::new(0.85, -0.5, 4.4),
            Vector3::new(0.1, 0.9, 3.9),
            Vector3::new(-0.5, 0.65, 6.0),
            Vector3::new(0.3, -0.1, 4.9),
            Vector3::new(-0.9, -0.2, 5.8),
        ];
        let proj = |p: Vector3<f64>| -> Vector2<f64> {
            let u = k * Vector3::new(p.x / p.z, p.y / p.z, 1.0);
            Vector2::new(u.x, u.y)
        };
        let pts1: Vec<_> = pts3d.iter().map(|&p| proj(p)).collect();
        let pts2: Vec<_> = pts3d
            .iter()
            .map(|&p| proj(gt_pose.transform_point(p)))
            .collect();

        // Wrong counts must return empty.
        assert!(fundamental_7pt(&pts1[..6], &pts2[..6]).is_empty());
        assert!(fundamental_7pt(&pts1[..8], &pts2[..8]).is_empty());

        // Minimal 7-point call returns 1..=3 rank-2 solutions, one matching all 12 scene points.
        let cands = fundamental_7pt(&pts1[..7], &pts2[..7]);
        assert!(
            !cands.is_empty() && cands.len() <= 3,
            "expected 1..=3 solutions, got {}",
            cands.len()
        );
        for f in &cands {
            assert!(f.determinant().abs() < 1e-10, "det={}", f.determinant());
            for i in 0..7 {
                let d = sampson_distance_sq(f, pts1[i], pts2[i]).sqrt();
                assert!(d < 1e-8, "7-pt residual at {i}: {d}");
            }
        }
        let best_all12 = cands
            .iter()
            .map(|f| {
                pts1.iter()
                    .zip(pts2.iter())
                    .map(|(&a, &b)| sampson_distance_sq(f, a, b).sqrt())
                    .fold(0.0_f64, f64::max)
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            best_all12 < 1e-7,
            "none of 7-pt candidates matched held-out points: best={best_all12}"
        );

        // 7-point RANSAC with 25% severe outliers.
        let mut r1 = pts1.clone();
        let mut r2 = pts2.clone();
        r1.extend_from_slice(&[
            Vector2::new(50.0, 420.0),
            Vector2::new(580.0, 40.0),
            Vector2::new(120.0, 90.0),
            Vector2::new(500.0, 410.0),
        ]);
        r2.extend_from_slice(&[
            Vector2::new(600.0, 30.0),
            Vector2::new(30.0, 450.0),
            Vector2::new(510.0, 390.0),
            Vector2::new(80.0, 60.0),
        ]);
        let (f_ransac, inliers) = find_fundamental_7pt_ransac(&r1, &r2, 1.0, 123).unwrap();
        assert_eq!(inliers.len(), 12, "inliers={inliers:?}");
        for &idx in &inliers {
            assert!(sampson_distance_sq(&f_ransac, r1[idx], r2[idx]).sqrt() < 1e-6);
        }
    }

    #[test]
    fn cubic_clustered_large_roots_and_7pt_rejects_degenerate_configs() {
        // Clustered 3 real roots: (x - 1)(x - 1.005)(x - 0.995) = x^3 - 3 x^2 + 2.999975 x - 0.999975
        let mut r_clust = solve_real_cubic(-0.999_975, 2.999_975, -3.0, 1.0);
        r_clust.sort_by(f64::total_cmp);
        assert_eq!(r_clust.len(), 3, "missed clustered roots: {r_clust:?}");
        assert!((r_clust[0] - 0.995).abs() < 1e-9);
        assert!((r_clust[1] - 1.0).abs() < 1e-9);
        assert!((r_clust[2] - 1.005).abs() < 1e-9);

        // Large root: (x - 10000)(x - 1)(x + 2) = x^3 - 9999 x^2 - 10002 x + 20000
        let mut r_large = solve_real_cubic(20_000.0, -10_002.0, -9_999.0, 1.0);
        r_large.sort_by(f64::total_cmp);
        assert_eq!(r_large.len(), 3, "missed large roots: {r_large:?}");
        assert!((r_large[0] + 2.0).abs() < 1e-8);
        assert!((r_large[1] - 1.0).abs() < 1e-8);
        assert!((r_large[2] - 10_000.0).abs() < 1e-6);

        let k = FixedMatrix::from_rows([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]]);
        let proj = |p: Vector3<f64>| -> Vector2<f64> {
            let u = k * Vector3::new(p.x / p.z, p.y / p.z, 1.0);
            Vector2::new(u.x, u.y)
        };
        let pose = CameraPose::new(
            so3_exp(Vector3::new(0.1, -0.2, 0.05)),
            Vector3::new(0.6, -0.2, 0.3),
        );
        // Planar scene (rank 6) must return empty.
        let planar3d = [
            Vector3::new(-1.0, -0.8, 5.0),
            Vector3::new(1.0, -0.7, 5.0),
            Vector3::new(-0.9, 0.9, 5.0),
            Vector3::new(1.1, 0.8, 5.0),
            Vector3::new(0.1, 0.2, 5.0),
            Vector3::new(-0.4, 0.4, 5.0),
            Vector3::new(0.6, -0.3, 5.0),
        ];
        let pl1: Vec<_> = planar3d.iter().map(|&p| proj(p)).collect();
        let pl2: Vec<_> = planar3d
            .iter()
            .map(|&p| proj(pose.transform_point(p)))
            .collect();
        assert!(fundamental_7pt(&pl1, &pl2).is_empty());

        // Duplicate correspondence must return empty.
        let mut dup1 = pl1.clone();
        let mut dup2 = pl2.clone();
        dup1[6] = dup1[0];
        dup2[6] = dup2[0];
        assert!(fundamental_7pt(&dup1, &dup2).is_empty());

        // Pure rotation (t = 0) must return empty.
        let pts3d = [
            Vector3::new(-1.2, -0.8, 4.1),
            Vector3::new(1.1, -0.9, 5.3),
            Vector3::new(-1.0, 1.0, 4.7),
            Vector3::new(1.0, 0.85, 3.8),
            Vector3::new(-0.2, -0.35, 3.4),
            Vector3::new(0.55, 0.25, 6.1),
            Vector3::new(-0.75, 0.45, 5.4),
        ];
        let rot_only = CameraPose::new(
            so3_exp(Vector3::new(0.12, -0.18, 0.04)),
            Vector3::new(0.0, 0.0, 0.0),
        );
        let r1: Vec<_> = pts3d.iter().map(|&p| proj(p)).collect();
        let r2: Vec<_> = pts3d
            .iter()
            .map(|&p| proj(rot_only.transform_point(p)))
            .collect();
        assert!(fundamental_7pt(&r1, &r2).is_empty());

        // 5 collinear points in both views (degenerate rank-1 / rank-6) must return empty.
        let mut col1 = r1.clone();
        let mut col2 = r2.clone();
        for i in 0..5 {
            col1[i] = Vector2::new(100.0 + 40.0 * i as f64, 200.0);
            col2[i] = Vector2::new(120.0 + 40.0 * i as f64, 210.0);
        }
        assert!(fundamental_7pt(&col1, &col2).is_empty());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn essential_5pt_recovers_general_3d_planar_and_ransac_with_outliers() {
        let gt_pose = CameraPose::new(
            so3_exp(Vector3::new(0.09, -0.22, 0.06)),
            Vector3::new(0.7, -0.25, 0.35).normalize(),
        );
        let pts3d = [
            Vector3::new(-1.2, -0.9, 4.1),
            Vector3::new(1.3, -0.7, 5.2),
            Vector3::new(-1.0, 1.1, 4.6),
            Vector3::new(1.1, 0.85, 3.8),
            Vector3::new(-0.2, -0.35, 3.5),
            Vector3::new(0.55, 0.25, 6.0),
            Vector3::new(-0.75, 0.45, 5.3),
            Vector3::new(0.85, -0.5, 4.4),
            Vector3::new(0.1, 0.9, 3.9),
            Vector3::new(-0.5, 0.65, 5.9),
        ];
        let x1: Vec<_> = pts3d
            .iter()
            .map(|p| Vector2::new(p.x / p.z, p.y / p.z))
            .collect();
        let x2: Vec<_> = pts3d
            .iter()
            .map(|&p| {
                let q = gt_pose.transform_point(p);
                Vector2::new(q.x / q.z, q.y / q.z)
            })
            .collect();

        // Wrong lengths rejected.
        assert!(essential_5pt(&x1[..4], &x2[..4]).is_empty());
        assert!(essential_5pt(&x1[..6], &x2[..6]).is_empty());

        // Minimal 5-pt returns 1..=10 Essential hypotheses, one exact on all 10 points.
        let cands = essential_5pt(&x1[..5], &x2[..5]);
        assert!(
            !cands.is_empty() && cands.len() <= 10,
            "expected 1..=10 hypotheses, got {}",
            cands.len()
        );
        let mut best_rot = f64::INFINITY;
        let mut best_t = f64::INFINITY;
        for e in &cands {
            if let Some((pose, front)) = recover_pose_from_essential(e, &x1, &x2)
                && front == pts3d.len()
            {
                let re = pose.rotation_angle_rad(&gt_pose);
                let te = (pose.t.normalize() - gt_pose.t.normalize()).norm();
                if re < best_rot {
                    best_rot = re;
                    best_t = te;
                }
            }
        }
        assert!(
            best_rot < 1e-8 && best_t < 1e-8,
            "5-pt missed GT pose: best_rot={best_rot}, best_t={best_t}"
        );

        // Planar scene: 7-pt F fails (rank 6), whereas Nistér 5-pt Essential still recovers exact pose!
        let planar3d = [
            Vector3::new(-1.1, -0.8, 5.0),
            Vector3::new(1.2, -0.7, 5.0),
            Vector3::new(-0.9, 1.0, 5.0),
            Vector3::new(1.0, 0.9, 5.0),
            Vector3::new(0.15, -0.1, 5.0),
            Vector3::new(-0.4, 0.35, 5.0),
            Vector3::new(0.6, -0.4, 5.0),
            Vector3::new(-0.2, -0.6, 5.0),
        ];
        let px1: Vec<_> = planar3d
            .iter()
            .map(|p| Vector2::new(p.x / p.z, p.y / p.z))
            .collect();
        let px2: Vec<_> = planar3d
            .iter()
            .map(|&p| {
                let q = gt_pose.transform_point(p);
                Vector2::new(q.x / q.z, q.y / q.z)
            })
            .collect();
        let (e_pl, inl_pl) = find_essential_5pt_ransac(&px1, &px2, 1e-3, 19).unwrap();
        assert_eq!(inl_pl.len(), planar3d.len());
        let (pose_pl, front_pl) = recover_pose_from_essential(&e_pl, &px1, &px2).unwrap();
        assert_eq!(front_pl, planar3d.len());
        assert!(
            pose_pl.rotation_angle_rad(&gt_pose) < 1e-6,
            "planar 5-pt rot_err={}",
            pose_pl.rotation_angle_rad(&gt_pose)
        );
        assert!((pose_pl.t.normalize() - gt_pose.t.normalize()).norm() < 1e-6);

        // 5-pt RANSAC with 33% severe outliers.
        let mut r1 = x1.clone();
        let mut r2 = x2.clone();
        r1.extend_from_slice(&[
            Vector2::new(-0.4, 0.45),
            Vector2::new(0.45, -0.35),
            Vector2::new(-0.3, -0.4),
            Vector2::new(0.35, 0.4),
            Vector2::new(0.05, -0.42),
        ]);
        r2.extend_from_slice(&[
            Vector2::new(0.42, -0.38),
            Vector2::new(-0.4, 0.35),
            Vector2::new(0.38, 0.42),
            Vector2::new(-0.35, -0.35),
            Vector2::new(-0.32, 0.41),
        ]);
        let (e_r, inl_r) = find_essential_5pt_ransac(&r1, &r2, 1e-3, 99).unwrap();
        assert_eq!(inl_r.len(), 10, "inl={inl_r:?}");
        let (pose_r, _) = recover_pose_from_essential(&e_r, &x1, &x2).unwrap();
        assert!(pose_r.rotation_angle_rad(&gt_pose) < 1e-7);
        assert!((pose_r.t.normalize() - gt_pose.t.normalize()).norm() < 1e-7);

        // Duplicate correspondence rejected.
        let mut dup1 = x1[..5].to_vec();
        let mut dup2 = x2[..5].to_vec();
        dup1[4] = dup1[0];
        dup2[4] = dup2[0];
        assert!(essential_5pt(&dup1, &dup2).is_empty());
    }

    #[test]
    fn essential_5pt_handles_pure_axis_translations_planar_and_non_finite() {
        let pts3d = [
            Vector3::new(-1.1, -0.8, 4.2),
            Vector3::new(1.2, -0.7, 5.1),
            Vector3::new(-0.9, 1.0, 4.7),
            Vector3::new(1.0, 0.85, 3.9),
            Vector3::new(0.25, -0.3, 5.8),
            Vector3::new(-0.5, 0.4, 3.6),
            Vector3::new(0.65, 0.2, 6.1),
        ];
        // Pure sideways (X) and pure forward (Z) translation with R = I (axis-aligned E!).
        for gt_t in [
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(0.0, -1.0, 0.0),
        ] {
            let gt = CameraPose::new(FixedMatrix::identity(), gt_t);
            let x1: Vec<_> = pts3d
                .iter()
                .map(|p| Vector2::new(p.x / p.z, p.y / p.z))
                .collect();
            let x2: Vec<_> = pts3d
                .iter()
                .map(|&p| {
                    let q = gt.transform_point(p);
                    Vector2::new(q.x / q.z, q.y / q.z)
                })
                .collect();
            let cands = essential_5pt(&x1[..5], &x2[..5]);
            assert!(!cands.is_empty(), "empty for pure translation {gt_t:?}");
            let e_gt = essential_from_pose(&gt);
            let e_gt_n = e_gt * (1.0 / e_gt.iter().map(|v| v * v).sum::<f64>().sqrt());
            let best_dist = cands
                .iter()
                .map(|e| {
                    let d_pos: f64 = e
                        .iter()
                        .zip(e_gt_n.iter())
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let d_neg: f64 = e
                        .iter()
                        .zip(e_gt_n.iter())
                        .map(|(a, b)| (a + b).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    d_pos.min(d_neg)
                })
                .fold(f64::INFINITY, f64::min);
            assert!(
                best_dist < 1e-7,
                "pure axis translation {gt_t:?} missed GT E: best_dist={best_dist}"
            );
        }

        // Non-finite input must return empty cleanly.
        let mut bad = vec![Vector2::new(0.1, 0.2); 5];
        bad[2] = Vector2::new(f64::NAN, 0.1);
        assert!(essential_5pt(&bad, &bad).is_empty());
    }

    #[test]
    fn essential_5pt_retries_ill_conditioned_planar_basis() {
        // Regression test: ill-conditioned mixed1 planar configuration where Gauss-Jordan pivot
        // conditioning triggers SO(4) basis retry (improves accuracy from ~2e-3 to <1e-9).
        let x1_pl = [
            Vector2::new(-0.119_989_623_898_547_66, -0.007_808_847_018_585_59),
            Vector2::new(0.025_686_376_347_249_97, -0.114_256_473_800_683_04),
            Vector2::new(-0.037_725_072_649_452_6, 0.001_353_950_039_459_857_7),
            Vector2::new(0.076_261_757_334_706_86, -0.022_343_974_355_081_54),
            Vector2::new(-0.160_222_458_895_780_02, 0.017_282_104_137_342_328),
        ];
        let x2_pl = [
            Vector2::new(-0.218_044_218_804_853_72, 0.425_170_586_954_106_9),
            Vector2::new(-0.065_816_987_790_310_92, 0.259_781_625_261_619_9),
            Vector2::new(-0.122_150_775_351_604_43, 0.412_785_561_560_081_3),
            Vector2::new(0.005_078_717_860_350_075, 0.352_071_299_416_576_83),
            Vector2::new(-0.262_208_333_103_861_7, 0.467_406_765_125_751_1),
        ];
        let e_gt_pl = FixedMatrix::from_rows([
            [
                -0.051_900_553_136_740_73,
                0.114_695_587_088_041_45,
                0.525_770_230_104_225_9,
            ],
            [
                -0.239_998_580_811_283_75,
                -0.148_710_379_299_913_54,
                0.429_610_728_199_609_3,
            ],
            [
                -0.390_481_123_093_978_37,
                -0.523_376_792_316_106_3,
                -0.130_532_265_389_806_14,
            ],
        ]);
        let pl_sols = essential_5pt(&x1_pl, &x2_pl);
        let best_pl = pl_sols
            .iter()
            .map(|e| {
                let dp: f64 = e
                    .iter()
                    .zip(e_gt_pl.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let dn: f64 = e
                    .iter()
                    .zip(e_gt_pl.iter())
                    .map(|(a, b)| (a + b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                dp.min(dn)
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            best_pl < 1e-8,
            "ill-conditioned planar 5-pt missed exact GT: best_pl={best_pl:.3e}"
        );
    }
}
