//! Generalized `moirai`-parallel ZNCC multiview plane-sweep depth estimation.
//!
//! Replaces hardcoded subject masks and `"jaw or scalp"` ROI constants (`ritk#1869`).

use leto::Point2;
use theia_core::{CameraModel, CameraPose, GrayImage, MaskPredicate};

/// Parametric world-space depth sweep bounds (replaces hardcoded ROI padding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoiConfig {
    /// Minimum camera Z-depth.
    pub min_depth: f64,
    /// Maximum camera Z-depth.
    pub max_depth: f64,
    /// Number of discrete depth hypotheses.
    pub depth_samples: usize,
    /// Half-size of square ZNCC patch window.
    pub patch_radius: isize,
    /// Minimum ZNCC score to accept a depth hypothesis.
    pub min_zncc: f64,
}

impl Default for RoiConfig {
    fn default() -> Self {
        Self {
            min_depth: 0.5,
            max_depth: 10.0,
            depth_samples: 32,
            patch_radius: 2,
            min_zncc: 0.6,
        }
    }
}

/// Zero-mean normalized cross-correlation (ZNCC) between two patches sampled bilinearly.
#[must_use]
pub fn zncc_patch(
    ref_img: &GrayImage,
    src_img: &GrayImage,
    p_ref: [f64; 2],
    p_src: [f64; 2],
    radius: isize,
) -> Option<f64> {
    if radius < 0
        || ref_img.width() < 2
        || ref_img.height() < 2
        || src_img.width() < 2
        || src_img.height() < 2
    {
        return None;
    }
    let side = (2 * radius + 1) as usize;
    let n = side.checked_mul(side)?;
    if n == 0 {
        return None;
    }
    if n <= 256 {
        let mut vals_r = [0.0_f64; 256];
        let mut vals_s = [0.0_f64; 256];
        return zncc_patch_into(
            ref_img,
            src_img,
            p_ref,
            p_src,
            radius,
            &mut vals_r[..n],
            &mut vals_s[..n],
        );
    }
    let mut vals_r = vec![0.0_f64; n];
    let mut vals_s = vec![0.0_f64; n];
    zncc_patch_into(
        ref_img,
        src_img,
        p_ref,
        p_src,
        radius,
        &mut vals_r,
        &mut vals_s,
    )
}

#[inline]
fn sample_bilinear(img: &GrayImage, x: f64, y: f64) -> Option<f64> {
    if !x.is_finite()
        || !y.is_finite()
        || x < 0.0
        || y < 0.0
        || x >= f64::from(img.width() - 1)
        || y >= f64::from(img.height() - 1)
    {
        return None;
    }
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let fx = x - f64::from(x0);
    let fy = y - f64::from(y0);
    let a = f64::from(img.pixel(x0, y0)?[0]);
    let b = f64::from(img.pixel(x0 + 1, y0)?[0]);
    let c = f64::from(img.pixel(x0, y0 + 1)?[0]);
    let d = f64::from(img.pixel(x0 + 1, y0 + 1)?[0]);
    Some((a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy)
}

fn zncc_patch_into(
    ref_img: &GrayImage,
    src_img: &GrayImage,
    p_ref: [f64; 2],
    p_src: [f64; 2],
    radius: isize,
    vals_r: &mut [f64],
    vals_s: &mut [f64],
) -> Option<f64> {
    let mut k = 0usize;
    let mut sum_r = 0.0_f64;
    let mut sum_s = 0.0_f64;
    for dy in -radius..=radius {
        let dyf = dy as f64;
        for dx in -radius..=radius {
            let dxf = dx as f64;
            let vr = sample_bilinear(ref_img, p_ref[0] + dxf, p_ref[1] + dyf)?;
            let vs = sample_bilinear(src_img, p_src[0] + dxf, p_src[1] + dyf)?;
            vals_r[k] = vr;
            vals_s[k] = vs;
            sum_r += vr;
            sum_s += vs;
            k += 1;
        }
    }
    let inv = 1.0 / k as f64;
    let mr = sum_r * inv;
    let ms = sum_s * inv;
    let (mut num, mut vr, mut vs) = (0.0, 0.0, 0.0);
    for (&a, &b) in vals_r[..k].iter().zip(&vals_s[..k]) {
        let da = a - mr;
        let db = b - ms;
        num += da * db;
        vr += da * da;
        vs += db * db;
    }
    let denom = (vr * vs).sqrt();
    (denom > 1e-6).then_some(num / denom)
}

#[inline]
fn sample_centered_ref_patch(
    ref_img: &GrayImage,
    xf: f64,
    yf: f64,
    radius: isize,
    inv_patch_n: f64,
    ref_centered: &mut [f64],
) -> Option<f64> {
    let mut idx = 0usize;
    let mut sum_r = 0.0_f64;
    for dy in -radius..=radius {
        let ry = yf + dy as f64;
        for dx in -radius..=radius {
            let vr = sample_bilinear(ref_img, xf + dx as f64, ry)?;
            ref_centered[idx] = vr;
            sum_r += vr;
            idx += 1;
        }
    }
    let mr = sum_r * inv_patch_n;
    let mut var_r = 0.0_f64;
    for v in ref_centered.iter_mut() {
        let da = *v - mr;
        *v = da;
        var_r += da * da;
    }
    (var_r > 1e-12).then_some(var_r)
}

#[inline]
fn score_src_patch(
    src_img: &GrayImage,
    p_src: [f64; 2],
    radius: isize,
    inv_patch_n: f64,
    ref_centered: &[f64],
    var_r: f64,
    src_buf: &mut [f64],
) -> Option<f64> {
    let mut sidx = 0usize;
    let mut sum_s = 0.0_f64;
    for dy in -radius..=radius {
        let py = p_src[1] + dy as f64;
        for dx in -radius..=radius {
            let vs = sample_bilinear(src_img, p_src[0] + dx as f64, py)?;
            src_buf[sidx] = vs;
            sum_s += vs;
            sidx += 1;
        }
    }
    let ms = sum_s * inv_patch_n;
    let (mut num, mut var_s) = (0.0_f64, 0.0_f64);
    for (&da, &b) in ref_centered.iter().zip(src_buf.iter()) {
        let db = b - ms;
        num += da * db;
        var_s += db * db;
    }
    let denom = (var_r * var_s).sqrt();
    (denom > 1e-6).then_some(num / denom)
}

/// Plane-sweep ZNCC depth estimation for a reference view against a source view,
/// monomorphized over [`CameraModel`] and [`MaskPredicate`] and parallelized via **`moirai`**.
///
/// Writes true camera **Z-depth** (`pc.z`), matching [`crate::TsdfVolume::integrate`].
#[must_use]
pub fn depth_sweep_zncc<C: CameraModel<f64>, M: MaskPredicate>(
    cam: &C,
    ref_img: &GrayImage,
    ref_pose: &CameraPose,
    src_img: &GrayImage,
    src_pose: &CameraPose,
    mask: &M,
    roi: RoiConfig,
) -> Vec<f32> {
    let w = ref_img.width() as usize;
    let h = ref_img.height() as usize;
    if w == 0
        || h == 0
        || ref_img.width() < 2
        || ref_img.height() < 2
        || src_img.width() < 2
        || src_img.height() < 2
        || roi.patch_radius < 0
        || !(roi.min_depth > 0.0
            && roi.max_depth >= roi.min_depth
            && roi.min_depth.is_finite()
            && roi.max_depth.is_finite())
    {
        return Vec::new();
    }
    let side = (2 * roi.patch_radius + 1) as usize;
    let Some(patch_n) = side.checked_mul(side) else {
        return Vec::new();
    };
    if patch_n == 0 {
        return Vec::new();
    }
    let mut depth = vec![f32::NAN; w * h];
    let steps = roi.depth_samples.max(2);
    let inv_steps = 1.0 / (steps - 1) as f64;
    let origin = ref_pose.center();
    let wf = w as f64;
    let hf = h as f64;
    let inv_patch_n = 1.0 / patch_n as f64;
    let radius = roi.patch_radius;

    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        &mut depth,
        w,
        |y, row_slice| {
            let yf = y as f64;
            let mut ref_stack = [0.0_f64; 256];
            let mut src_stack = [0.0_f64; 256];
            let mut ref_heap: Vec<f64> = if patch_n > 256 {
                vec![0.0_f64; patch_n]
            } else {
                Vec::new()
            };
            let mut src_heap: Vec<f64> = if patch_n > 256 {
                vec![0.0_f64; patch_n]
            } else {
                Vec::new()
            };
            let (ref_centered, src_buf): (&mut [f64], &mut [f64]) = if patch_n <= 256 {
                (&mut ref_stack[..patch_n], &mut src_stack[..patch_n])
            } else {
                (&mut ref_heap[..patch_n], &mut src_heap[..patch_n])
            };

            for (x, slot) in row_slice.iter_mut().enumerate() {
                let xf = x as f64;
                if !mask.contains(xf, yf, wf, hf) {
                    continue;
                }
                let Some(ray_cam) = cam.unproject(Point2::new(xf, yf)) else {
                    continue;
                };
                if ray_cam.z <= 1e-6 {
                    continue;
                }
                let Some(var_r) =
                    sample_centered_ref_patch(ref_img, xf, yf, radius, inv_patch_n, ref_centered)
                else {
                    continue;
                };
                // Scale unit ray so camera Z coordinate equals hypothesis `z` exactly.
                let ray_dir_z = ref_pose.ray_to_world(ray_cam * (1.0 / ray_cam.z));
                let mut best_score = roi.min_zncc;
                let mut best_d = f32::NAN;
                for k in 0..steps {
                    let t = k as f64 * inv_steps;
                    let z = roi.min_depth + t * (roi.max_depth - roi.min_depth);
                    let pw = origin + ray_dir_z * z;
                    let Some(uv_src) = cam.project(src_pose.transform_point(pw)) else {
                        continue;
                    };
                    if let Some(score) = score_src_patch(
                        src_img,
                        [uv_src.x, uv_src.y],
                        radius,
                        inv_patch_n,
                        ref_centered,
                        var_r,
                        src_buf,
                    ) && score > best_score
                    {
                        best_score = score;
                        best_d = z as f32;
                    }
                }
                *slot = best_d;
            }
        },
    );
    depth
}

/// Helper to colorize a floating-point depth map using **`iris`** (`CoolWarm` colormap).
#[must_use]
pub fn colorize_depth_iris(depth: &[f32], min_d: f32, max_d: f32) -> Vec<[u8; 4]> {
    use iris::color::Normalized;
    use iris::color::map::{ColorMap, CoolWarm};
    let span = (max_d - min_d).max(1e-6);
    depth
        .iter()
        .map(|&d| {
            if !d.is_finite() {
                return [0, 0, 0, 0];
            }
            let t = ((d - min_d) / span).clamp(0.0, 1.0);
            let norm = Normalized::new(t).unwrap_or_else(|_| Normalized::from_u8(0));
            CoolWarm.sample(norm).to_rgba8()
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use leto::Vector3;
    use theia_core::{FullFrame, Pinhole};

    #[test]
    fn zncc_guards_and_off_axis_z_depth_recovery() {
        let empty = GrayImage::try_new(0, 0).unwrap();
        assert!(zncc_patch(&empty, &empty, [0.0, 0.0], [0.0, 0.0], 1).is_none());

        let (w, h) = (64u32, 48u32);
        let cam = Pinhole::try_new(60.0, 60.0, 32.0, 24.0).unwrap();
        let ref_pose = CameraPose::identity();
        let src_pose = CameraPose::new(leto::FixedMatrix::identity(), Vector3::new(-0.3, 0.0, 0.0));
        // Textured frontoparallel plane at true Z = 2.0 (off-axis rays have ray_cam.z < 1).
        let tex = |x: f64, y: f64| -> u8 {
            let v =
                127.0 + 70.0 * (x * 4.5).sin() * (y * 4.1).cos() + 40.0 * (x * 7.3 + y * 5.2).cos();
            v.round().clamp(0.0, 255.0) as u8
        };
        let render = |pose: &CameraPose| -> GrayImage {
            let mut raw = vec![0u8; (w * h) as usize];
            for y in 0..h {
                for x in 0..w {
                    let ray = pose.ray_to_world(
                        cam.unproject(Point2::new(f64::from(x), f64::from(y)))
                            .unwrap(),
                    );
                    let orig = pose.center();
                    let t = (2.0 - orig.z) / ray.z;
                    let pw = orig + ray * t;
                    raw[(y * w + x) as usize] = tex(pw.x, pw.y);
                }
            }
            GrayImage::from_raw(w, h, raw).unwrap()
        };
        let ref_img = render(&ref_pose);
        let src_img = render(&src_pose);
        assert!(zncc_patch(&ref_img, &src_img, [32.0, 24.0], [32.0, 24.0], -1).is_none());

        let roi = RoiConfig {
            min_depth: 1.5,
            max_depth: 2.5,
            depth_samples: 21,
            patch_radius: 2,
            min_zncc: 0.7,
        };
        let depth = depth_sweep_zncc(
            &cam, &ref_img, &ref_pose, &src_img, &src_pose, &FullFrame, roi,
        );
        // Check off-axis pixel (48, 10) (projects cleanly in-bounds in src_img)
        // recovers true camera Z ≈ 2.0 (NOT Euclidean ray range).
        let d_off = depth[(10 * w + 48) as usize];
        assert!(
            d_off.is_finite() && (d_off - 2.0).abs() < 0.08,
            "d_off={d_off}"
        );
        // Verify hoisted reference-patch path matches direct per-hypothesis `zncc_patch` identically.
        for y in (8..h - 8).step_by(4) {
            for x in (8..w - 8).step_by(4) {
                let xf = f64::from(x);
                let yf = f64::from(y);
                let ray_cam = cam.unproject(Point2::new(xf, yf)).unwrap();
                let ray_dir_z = ref_pose.ray_to_world(ray_cam * (1.0 / ray_cam.z));
                let mut best_sc = roi.min_zncc;
                let mut best_d = f32::NAN;
                for k in 0..roi.depth_samples {
                    let t = k as f64 / (roi.depth_samples - 1) as f64;
                    let z = roi.min_depth + t * (roi.max_depth - roi.min_depth);
                    let pw = ref_pose.center() + ray_dir_z * z;
                    let Some(uv) = cam.project(src_pose.transform_point(pw)) else {
                        continue;
                    };
                    if let Some(sc) =
                        zncc_patch(&ref_img, &src_img, [xf, yf], [uv.x, uv.y], roi.patch_radius)
                        && sc > best_sc
                    {
                        best_sc = sc;
                        best_d = z as f32;
                    }
                }
                let got = depth[(y * w + x) as usize];
                assert_eq!(got.is_finite(), best_d.is_finite(), "({x},{y})");
                if got.is_finite() {
                    assert!((got - best_d).abs() < 1e-6, "({x},{y}): {got} vs {best_d}");
                }
            }
        }
        let rgba = colorize_depth_iris(&depth, 1.5, 2.5);
        assert_eq!(rgba.len(), depth.len());
    }
}
