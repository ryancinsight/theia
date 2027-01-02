//! 2-D image processing, bounded EXIF capture, color spaces, resampling, filters, warps, and contours.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::indexing_slicing
)]

pub mod capture;
pub mod color;
pub mod contours;
pub mod enhance;
pub mod filter;
pub mod formats;
pub mod resize;
pub mod segmentation;
pub mod warp;

pub use consus_raster::DecodeLimits;

pub use capture::{
    DecodeOptions, DensityUnit, FocalEstimate, FocalEstimateSource, OpticalExif, Orientation,
    OrientationPolicy, Photo, SensorDatabase, apply_orientation_rgb, encode_jpeg_gray,
    encode_png_rgb, extract_exif_app1, parse_optical_exif,
};
pub use color::{
    demosaic_bayer_rggb, hsv_to_rgb, lab_to_rgb, linear_to_srgb, rgb_to_gray_rec709,
    rgb_to_gray_rec709_f32, rgb_to_hsv, rgb_to_lab, rgb_to_ycbcr, rgb_to_ycrcb, srgb_to_linear,
};
pub use contours::{
    RegionProps, adaptive_threshold_mean, connected_components, convex_hull, douglas_peucker,
    hough_lines, hu_moments, otsu_threshold, threshold_binary,
};
pub use enhance::{
    AutoEnhanceReport, BatOptimizer, ContrastFitnessConfig, ContrastOptimizer, EnhanceWorkspace,
    GreyWolfOptimizer, OptimizationResult, RetinexConfig, ShadowEnhanceParams, agcwd_gray,
    agcwd_lut, agcwd_rgb, apply_shadow_enhance_gray, apply_shadow_enhance_rgb,
    auto_enhance_contrast_with, auto_enhance_contrast_with_workspace, auto_enhance_rgb_with,
    auto_enhance_rgb_with_workspace, contrast_fitness, retinex_msr_gray,
    retinex_msr_gray_with_workspace, retinex_msrcp_rgb,
};
pub use filter::{
    ClaheWorkspace, GradientKernel3x3, Prewitt3x3, Scharr3x3, Sobel3x3, bilateral_filter,
    box_filter, canny, clahe, clahe_masked_with_workspace, clahe_rgb_lab, clahe_with_workspace,
    gaussian_blur, gaussian_blur_f32, gaussian_kernel_1d, gradient_3x3, median_filter, scharr_3x3,
    sobel_3x3,
};
pub use formats::{
    ImageFormat, decode_bmp_rgb, decode_netpbm_rgb, decode_png_rgb, decode_tiff_rgb,
    extract_png_exif, sanitize_jpeg_for_fallback,
};
pub use resize::{
    AreaOr, BicubicKeys, ResampleKernel, gaussian_pyramid, resize, resize_area_gray,
    resize_area_rgb, resize_bicubic_rgb, resize_bilinear_rgb, resize_nearest_gray,
    resize_nearest_rgb, resize_triangle_gray, resize_triangle_rgb,
};
pub use segmentation::{
    BackgroundMaskConfig, ForegroundMaskResult, ForegroundSpace, GraySpace, LabColorSpace,
    estimate_foreground_mask, estimate_foreground_mask_gray, estimate_foreground_mask_rgb,
};
pub use warp::{
    AffineInv, CoordSource, HomographyInv, LookupMap, WarpSampler, init_undistort_rectify_map,
    remap, remap_gray, warp_affine, warp_affine_gray, warp_perspective, warp_perspective_gray,
    warp_with,
};

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use consus_raster::exif::Orientation;
    use leto::FixedMatrix;
    use theia_core::{GrayImage, Pinhole, Reflect101, RgbImage, SimpleRadial};

    #[test]
    fn canny_detects_diagonal_edges_continuously() {
        let (w, h) = (48u32, 48u32);
        let mut raw = vec![20u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                if x > y {
                    raw[(y * w + x) as usize] = 230;
                }
            }
        }
        let img = GrayImage::from_raw(w, h, raw).unwrap();
        let edges = canny(&img, 40.0, 100.0, 1.0);
        let diag_hits = (8..40)
            .filter(|&i| ((i - 1)..=(i + 1)).any(|x| edges.pixel(x, i).is_some_and(|p| p[0] > 0)))
            .count();
        assert!(
            diag_hits >= 28,
            "diagonal edge broken: diag_hits={diag_hits}"
        );
    }

    #[test]
    fn ycbcr_ycrcb_and_bayer_border_parity() {
        let ycb = rgb_to_ycbcr(200, 100, 50);
        let ycr = rgb_to_ycrcb(200, 100, 50);
        assert!((ycb[0] - ycr[0]).abs() < 1e-12);
        assert!((ycb[1] - ycr[2]).abs() < 1e-12);
        assert!((ycb[2] - ycr[1]).abs() < 1e-12);

        // Constant RGB color (R=200, G=120, B=60) in RGGB mosaic must demosaic cleanly even on borders.
        let (w, h) = (8u32, 8u32);
        let mut raw = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                raw[(y * w + x) as usize] = match (y % 2, x % 2) {
                    (0, 0) => 200,
                    (1, 1) => 60,
                    _ => 120,
                };
            }
        }
        let rgb = demosaic_bayer_rggb(&GrayImage::from_raw(w, h, raw).unwrap()).unwrap();
        for y in 0..h {
            for x in 0..w {
                let p = rgb.pixel(x, y).unwrap();
                assert_eq!(p, &[200, 120, 60], "parity mismatch at ({x}, {y}): {p:?}");
            }
        }
    }

    #[test]
    fn filters_warps_contours_and_capture_smoke() {
        let (w, h) = (32u32, 32u32);
        let raw: Vec<u8> = (0..(w * h))
            .map(|i| ((i % w) * 7 + (i / w) * 3) as u8)
            .collect();
        let img = GrayImage::from_raw(w, h, raw).unwrap();
        assert_eq!(median_filter::<Reflect101>(&img, 0).as_raw(), img.as_raw());
        let bx = box_filter::<Reflect101>(&img, 3);
        assert_eq!(bx.dimensions(), (w, h));
        let bl = bilateral_filter::<Reflect101>(&img, 1, 20.0, 1.5);
        assert_eq!(bl.dimensions(), (w, h));
        let cl = clahe(&img, 3, 3, 2.0);
        assert_eq!(cl.dimensions(), (w, h));

        let mut bm = GrayImage::try_new(w, h).unwrap();
        for x in 4..28 {
            bm.set_pixel(x, 12, &[255]);
        }
        let (_labels, props) = connected_components(&bm);
        assert_eq!(props.len(), 1);
        assert_eq!(props[0].area, 24);
        let dp = douglas_peucker(&[[0.0, 0.0], [5.0, 0.1], [10.0, 0.0]], 0.5);
        assert_eq!(dp.len(), 2);
        let hl = hough_lines(&bm, 36, 10);
        assert!(!hl.is_empty());

        let src_cam = SimpleRadial::try_new(50.0, 16.0, 16.0, -0.05).unwrap();
        let dst_cam = Pinhole::try_new(50.0, 50.0, 16.0, 16.0).unwrap();
        let (mx, my) =
            init_undistort_rectify_map(&src_cam, &FixedMatrix::identity(), &dst_cam, w, h);
        let remapped = remap_gray::<Reflect101>(&img, &mx, &my, w, h);
        assert_eq!(remapped.dimensions(), (w, h));
        let singular_h =
            FixedMatrix::from_rows([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]);
        let wp = warp_perspective_gray::<Reflect101>(&img, &singular_h, w, h);
        assert_eq!(wp.dimensions(), (w, h));

        let mut rgb = RgbImage::try_new(4, 2).unwrap();
        rgb.set_pixel(0, 0, &[255, 0, 0]);
        let rot = apply_orientation_rgb(&rgb, Orientation::RotateClockwise).unwrap();
        assert_eq!(rot.dimensions(), (2, 4));
        let png = encode_png_rgb(&rgb).unwrap();
        assert!(png.starts_with(b"\x89PNG"));
    }
}
