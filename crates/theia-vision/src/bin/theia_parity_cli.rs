//! JSON CLI bridge invoking `theia` algorithms for live `OpenCV` / scikit-image parity tests.

#![allow(clippy::print_stdout, clippy::too_many_lines, clippy::type_complexity)]

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use leto::{FixedMatrix, Point2, Vector2, Vector3};
use serde::{Deserialize, Serialize};
use std::io::{self, Read};
use theia::calib::{
    calibrate_camera_brown_conrady, calibrate_pinhole_zhang, calibration::PlanarView,
    essential_5pt, essential_8pt, find_essential_5pt_ransac, find_fundamental_7pt_ransac,
    find_fundamental_ransac, find_homography_ransac, fundamental_7pt, fundamental_8pt,
    homography_dlt, kabsch_rigid, p3p_grunert, pnp_dlt, pnp_epnp, pnp_ippe, pnp_planar_homography,
    recover_pose_from_essential, refine_pnp_lm, stereo_rectify_rotations, triangulate_two_view,
    umeyama_similarity,
};
use theia::core::{
    BrownConrady, CameraModel, CameraPose, FullFrame, GrayImage, Pinhole, Reflect101, RgbImage,
    so3_exp,
};
use theia::features::{
    DisConfig, FarnebackConfig, FloatPlane, calc_optical_flow_dis, calc_optical_flow_farneback,
    calc_optical_flow_pyr_lk, corner_subpix, detect_fast9, shi_tomasi_corners,
};
use theia::imgproc::{
    bilateral_filter, canny, clahe, connected_components, convex_hull, demosaic_bayer_rggb,
    douglas_peucker, gaussian_blur, hu_moments, median_filter, otsu_threshold, resize_area_gray,
    resize_bicubic_rgb, resize_bilinear_rgb, resize_nearest_rgb, rgb_to_gray_rec709, rgb_to_hsv,
    rgb_to_lab, rgb_to_ycrcb, scharr_3x3, sobel_3x3, warp_affine_gray, warp_perspective_gray,
};
use theia::markers::{
    ARUCO_4X4_SAMPLE_DICT, ARUCO_DICT_4X4_50, CharucoBoard, detect_apriltag_36h11,
    detect_aruco_4x4_markers, detect_charuco_corners,
};
use theia::mvs::{SgmConfig, stereo_sgm};

#[allow(clippy::unnecessary_wraps)]
const fn default_lr_check() -> Option<f32> {
    Some(1.5)
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    RgbToGray {
        w: u32,
        h: u32,
        data: Vec<u8>,
    },
    RgbToHsv {
        rgb: Vec<[f64; 3]>,
    },
    RgbToLab {
        rgb: Vec<[f64; 3]>,
    },
    RgbToYcrcb {
        rgb: Vec<[u8; 3]>,
    },
    DemosaicBayerRggb {
        w: u32,
        h: u32,
        data: Vec<u8>,
    },
    GaussianBlur {
        w: u32,
        h: u32,
        data: Vec<u8>,
        sigma: f32,
        ksize: usize,
    },
    Sobel {
        w: u32,
        h: u32,
        data: Vec<u8>,
    },
    Scharr {
        w: u32,
        h: u32,
        data: Vec<u8>,
    },
    Canny {
        w: u32,
        h: u32,
        data: Vec<u8>,
        low: f32,
        high: f32,
        sigma: f32,
    },
    Median {
        w: u32,
        h: u32,
        data: Vec<u8>,
        radius: isize,
    },
    Bilateral {
        w: u32,
        h: u32,
        data: Vec<u8>,
        radius: isize,
        sigma_color: f32,
        sigma_space: f32,
    },
    Clahe {
        w: u32,
        h: u32,
        data: Vec<u8>,
        grid_x: u32,
        grid_y: u32,
        clip_limit: f32,
    },
    ResizeAreaGray {
        w: u32,
        h: u32,
        data: Vec<u8>,
        new_w: u32,
        new_h: u32,
    },
    ResizeNearestRgb {
        w: u32,
        h: u32,
        data: Vec<u8>,
        new_w: u32,
        new_h: u32,
    },
    ResizeBilinearRgb {
        w: u32,
        h: u32,
        data: Vec<u8>,
        new_w: u32,
        new_h: u32,
    },
    ResizeBicubicRgb {
        w: u32,
        h: u32,
        data: Vec<u8>,
        new_w: u32,
        new_h: u32,
    },
    WarpAffine {
        w: u32,
        h: u32,
        data: Vec<u8>,
        m: [[f64; 3]; 2],
        out_w: u32,
        out_h: u32,
    },
    WarpPerspective {
        w: u32,
        h: u32,
        data: Vec<u8>,
        h_mat: [[f64; 3]; 3],
        out_w: u32,
        out_h: u32,
    },
    Otsu {
        w: u32,
        h: u32,
        data: Vec<u8>,
    },
    ConnectedComponents {
        w: u32,
        h: u32,
        data: Vec<u8>,
    },
    ConvexHull {
        points: Vec<[f64; 2]>,
    },
    DouglasPeucker {
        points: Vec<[f64; 2]>,
        epsilon: f64,
    },
    HuMoments {
        w: u32,
        h: u32,
        data: Vec<u8>,
    },
    Fast9 {
        w: u32,
        h: u32,
        data: Vec<u8>,
        threshold: u8,
    },
    ShiTomasi {
        w: u32,
        h: u32,
        data: Vec<u8>,
        max_corners: usize,
        quality_level: f32,
        min_distance: f64,
    },
    PyrLk {
        w: u32,
        h: u32,
        prev: Vec<u8>,
        next: Vec<u8>,
        points: Vec<[f64; 2]>,
    },
    FarnebackFlow {
        w: u32,
        h: u32,
        prev: Vec<u8>,
        next: Vec<u8>,
        levels: usize,
        winsize: usize,
        iterations: usize,
        poly_n: usize,
        poly_sigma: f32,
    },
    DisFlow {
        w: u32,
        h: u32,
        prev: Vec<u8>,
        next: Vec<u8>,
        patch_size: usize,
        patch_stride: usize,
        gd_iterations: usize,
        variational_iterations: usize,
    },
    CornerSubpix {
        w: u32,
        h: u32,
        data: Vec<u8>,
        points: Vec<[f64; 2]>,
        radius: isize,
        max_iter: usize,
    },
    Homography {
        src: Vec<[f64; 2]>,
        dst: Vec<[f64; 2]>,
    },
    FindHomographyRansac {
        src: Vec<[f64; 2]>,
        dst: Vec<[f64; 2]>,
        threshold_px: f64,
        seed: u64,
    },
    Fundamental {
        pts1: Vec<[f64; 2]>,
        pts2: Vec<[f64; 2]>,
    },
    Fundamental7pt {
        pts1: Vec<[f64; 2]>,
        pts2: Vec<[f64; 2]>,
    },
    FindFundamentalRansac {
        pts1: Vec<[f64; 2]>,
        pts2: Vec<[f64; 2]>,
        threshold_px: f64,
        seed: u64,
    },
    FindFundamental7ptRansac {
        pts1: Vec<[f64; 2]>,
        pts2: Vec<[f64; 2]>,
        threshold_px: f64,
        seed: u64,
    },
    Essential {
        x1: Vec<[f64; 2]>,
        x2: Vec<[f64; 2]>,
    },
    Essential5pt {
        x1: Vec<[f64; 2]>,
        x2: Vec<[f64; 2]>,
    },
    FindEssential5ptRansac {
        x1: Vec<[f64; 2]>,
        x2: Vec<[f64; 2]>,
        threshold_norm: f64,
        seed: u64,
    },
    Pnp {
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        world: Vec<[f64; 3]>,
        pixels: Vec<[f64; 2]>,
    },
    P3pGrunert {
        world: [[f64; 3]; 3],
        rays: [[f64; 3]; 3],
    },
    PnpPlanarHomography {
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        world: Vec<[f64; 3]>,
        pixels: Vec<[f64; 2]>,
    },
    PnpIppe {
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        world: Vec<[f64; 3]>,
        pixels: Vec<[f64; 2]>,
    },
    PnpEpnp {
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        world: Vec<[f64; 3]>,
        pixels: Vec<[f64; 2]>,
    },
    StereoRectify {
        r: [f64; 3],
        t: [f64; 3],
    },
    CalibrateBrownConrady {
        views: Vec<(Vec<[f64; 2]>, Vec<[f64; 2]>)>,
        max_iter: usize,
    },
    DetectAruco4x4 {
        w: u32,
        h: u32,
        data: Vec<u8>,
        max_hamming: u32,
        #[serde(default)]
        dict: Option<Vec<(u32, u16)>>,
    },
    DetectApriltag36h11 {
        w: u32,
        h: u32,
        data: Vec<u8>,
        max_hamming: u32,
    },
    DetectCharuco {
        w: u32,
        h: u32,
        data: Vec<u8>,
        squares_x: u32,
        squares_y: u32,
        square_mm: f64,
        marker_mm: f64,
        max_hamming: u32,
        #[serde(default)]
        use_opencv_dict: bool,
    },
    Triangulate {
        r1: [f64; 3],
        t1: [f64; 3],
        r2: [f64; 3],
        t2: [f64; 3],
        x1: [f64; 2],
        x2: [f64; 2],
    },
    UndistortBrownConrady {
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k1: f64,
        k2: f64,
        p1: f64,
        p2: f64,
        k3: f64,
        pixels: Vec<[f64; 2]>,
    },
    ZhangCalib {
        views: Vec<(Vec<[f64; 2]>, Vec<[f64; 2]>)>,
    },
    Kabsch {
        src: Vec<[f64; 3]>,
        dst: Vec<[f64; 3]>,
    },
    Umeyama {
        src: Vec<[f64; 3]>,
        dst: Vec<[f64; 3]>,
    },
    Sgm {
        w: u32,
        h: u32,
        left: Vec<u8>,
        right: Vec<u8>,
        num_disp: usize,
        #[serde(default)]
        min_disp: usize,
        #[serde(default = "default_lr_check")]
        lr_check_max_diff: Option<f32>,
    },
}

#[derive(Serialize)]
#[serde(untagged)]
enum Response {
    GrayU8 {
        data: Vec<u8>,
    },
    RgbU8 {
        data: Vec<u8>,
    },
    Grad {
        gx: Vec<f32>,
        gy: Vec<f32>,
    },
    Triplets {
        values: Vec<[f64; 3]>,
    },
    ScalarU8 {
        value: u8,
    },
    Components {
        count: usize,
        areas: Vec<usize>,
    },
    Points2 {
        points: Vec<[f64; 2]>,
    },
    Point3 {
        point: [f64; 3],
    },
    Moments {
        hu: [f64; 7],
    },
    Mat3 {
        matrix: [[f64; 3]; 3],
    },
    Mat3List {
        matrices: Vec<[[f64; 3]; 3]>,
    },
    Pose {
        r: [[f64; 3]; 3],
        t: [f64; 3],
        inliers: usize,
        scale: Option<f64>,
        rms_px: Option<f64>,
    },
    Intrinsics {
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
    },
    Disparity {
        values: Vec<Option<f32>>,
    },
    Flow {
        points: Vec<Option<[f64; 2]>>,
    },
    DenseFlow {
        flow: Vec<[f32; 2]>,
    },
    Mat3Inliers {
        matrix: [[f64; 3]; 3],
        inliers: Vec<usize>,
    },
    PoseList {
        poses: Vec<PoseItem>,
    },
    Rectify {
        r1: [[f64; 3]; 3],
        r2: [[f64; 3]; 3],
    },
    BrownConradyCalib {
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k1: f64,
        k2: f64,
        p1: f64,
        p2: f64,
        k3: f64,
        rms_px: f64,
    },
    Markers {
        markers: Vec<MarkerItem>,
    },
    CharucoCorners {
        corners: Vec<CharucoCornerItem>,
    },
}

#[derive(Serialize)]
struct CharucoCornerItem {
    id: u32,
    pixel: [f64; 2],
    supporting_markers: usize,
}

#[derive(Serialize)]
struct PoseItem {
    r: [[f64; 3]; 3],
    t: [f64; 3],
}

#[derive(Serialize)]
struct MarkerItem {
    id: u32,
    corners: [[f64; 2]; 4],
    hamming_errors: u32,
}

fn mat_to_arr(m: &FixedMatrix<f64, 3, 3>) -> [[f64; 3]; 3] {
    [
        [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
        [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
        [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
    ]
}

fn gray(w: u32, h: u32, data: Vec<u8>) -> Result<GrayImage, String> {
    GrayImage::from_raw(w, h, data).map_err(|e| e.to_string())
}

fn rgb(w: u32, h: u32, data: Vec<u8>) -> Result<RgbImage, String> {
    RgbImage::from_raw(w, h, data).map_err(|e| e.to_string())
}

fn v2(pts: &[[f64; 2]]) -> Vec<Vector2<f64>> {
    pts.iter().map(|p| Vector2::new(p[0], p[1])).collect()
}

fn v3(pts: &[[f64; 3]]) -> Vec<Vector3<f64>> {
    pts.iter().map(|p| Vector3::new(p[0], p[1], p[2])).collect()
}

fn dispatch(req: Request) -> Result<Response, String> {
    match req {
        Request::RgbToGray { w, h, data } => Ok(Response::GrayU8 {
            data: rgb_to_gray_rec709(&rgb(w, h, data)?)
                .map_err(|e| e.to_string())?
                .into_raw(),
        }),
        Request::RgbToHsv { rgb: vals } => Ok(Response::Triplets {
            values: vals
                .into_iter()
                .map(|c| rgb_to_hsv(c[0], c[1], c[2]))
                .collect(),
        }),
        Request::RgbToLab { rgb: vals } => Ok(Response::Triplets {
            values: vals
                .into_iter()
                .map(|c| rgb_to_lab(c[0], c[1], c[2]))
                .collect(),
        }),
        Request::RgbToYcrcb { rgb: vals } => Ok(Response::Triplets {
            values: vals
                .into_iter()
                .map(|c| rgb_to_ycrcb(c[0], c[1], c[2]))
                .collect(),
        }),
        Request::DemosaicBayerRggb { w, h, data } => Ok(Response::RgbU8 {
            data: demosaic_bayer_rggb(&gray(w, h, data)?)
                .map_err(|e| e.to_string())?
                .into_raw(),
        }),
        Request::GaussianBlur {
            w,
            h,
            data,
            sigma,
            ksize,
        } => Ok(Response::GrayU8 {
            data: gaussian_blur::<Reflect101>(&gray(w, h, data)?, sigma, ksize).into_raw(),
        }),
        Request::Sobel { w, h, data } => {
            let (gx, gy) = sobel_3x3::<Reflect101>(&gray(w, h, data)?);
            Ok(Response::Grad {
                gx: gx.into_raw(),
                gy: gy.into_raw(),
            })
        }
        Request::Scharr { w, h, data } => {
            let (gx, gy) = scharr_3x3::<Reflect101>(&gray(w, h, data)?);
            Ok(Response::Grad {
                gx: gx.into_raw(),
                gy: gy.into_raw(),
            })
        }
        Request::Canny {
            w,
            h,
            data,
            low,
            high,
            sigma,
        } => Ok(Response::GrayU8 {
            data: canny(&gray(w, h, data)?, low, high, sigma).into_raw(),
        }),
        Request::Median { w, h, data, radius } => Ok(Response::GrayU8 {
            data: median_filter::<Reflect101>(&gray(w, h, data)?, radius).into_raw(),
        }),
        Request::Bilateral {
            w,
            h,
            data,
            radius,
            sigma_color,
            sigma_space,
        } => Ok(Response::GrayU8 {
            data: bilateral_filter::<Reflect101>(
                &gray(w, h, data)?,
                radius,
                sigma_color,
                sigma_space,
            )
            .into_raw(),
        }),
        Request::Clahe {
            w,
            h,
            data,
            grid_x,
            grid_y,
            clip_limit,
        } => Ok(Response::GrayU8 {
            data: clahe(&gray(w, h, data)?, grid_x, grid_y, clip_limit).into_raw(),
        }),
        Request::ResizeAreaGray {
            w,
            h,
            data,
            new_w,
            new_h,
        } => Ok(Response::GrayU8 {
            data: resize_area_gray(&gray(w, h, data)?, new_w, new_h).into_raw(),
        }),
        Request::ResizeNearestRgb {
            w,
            h,
            data,
            new_w,
            new_h,
        } => Ok(Response::RgbU8 {
            data: resize_nearest_rgb(&rgb(w, h, data)?, new_w, new_h).into_raw(),
        }),
        Request::ResizeBilinearRgb {
            w,
            h,
            data,
            new_w,
            new_h,
        } => Ok(Response::RgbU8 {
            data: resize_bilinear_rgb(&rgb(w, h, data)?, new_w, new_h).into_raw(),
        }),
        Request::ResizeBicubicRgb {
            w,
            h,
            data,
            new_w,
            new_h,
        } => Ok(Response::RgbU8 {
            data: resize_bicubic_rgb(&rgb(w, h, data)?, new_w, new_h).into_raw(),
        }),
        Request::WarpAffine {
            w,
            h,
            data,
            m,
            out_w,
            out_h,
        } => Ok(Response::GrayU8 {
            data: warp_affine_gray::<Reflect101>(&gray(w, h, data)?, m, out_w, out_h).into_raw(),
        }),
        Request::WarpPerspective {
            w,
            h,
            data,
            h_mat,
            out_w,
            out_h,
        } => {
            let hm = FixedMatrix::from_rows(h_mat);
            Ok(Response::GrayU8 {
                data: warp_perspective_gray::<Reflect101>(&gray(w, h, data)?, &hm, out_w, out_h)
                    .into_raw(),
            })
        }
        Request::Otsu { w, h, data } => Ok(Response::ScalarU8 {
            value: otsu_threshold(&gray(w, h, data)?),
        }),
        Request::ConnectedComponents { w, h, data } => {
            let (_labels, props) = connected_components(&gray(w, h, data)?);
            let mut areas: Vec<usize> = props.into_iter().map(|p| p.area).collect();
            areas.sort_unstable();
            Ok(Response::Components {
                count: areas.len(),
                areas,
            })
        }
        Request::ConvexHull { points } => Ok(Response::Points2 {
            points: convex_hull(&points),
        }),
        Request::DouglasPeucker { points, epsilon } => Ok(Response::Points2 {
            points: douglas_peucker(&points, epsilon),
        }),
        Request::HuMoments { w, h, data } => Ok(Response::Moments {
            hu: hu_moments(&gray(w, h, data)?),
        }),
        Request::Fast9 {
            w,
            h,
            data,
            threshold,
        } => {
            let im = gray(w, h, data)?;
            let kps = detect_fast9(&im, threshold, &FullFrame);
            Ok(Response::Points2 {
                points: kps.into_iter().map(|k| [k.x, k.y]).collect(),
            })
        }
        Request::ShiTomasi {
            w,
            h,
            data,
            max_corners,
            quality_level,
            min_distance,
        } => {
            let im = gray(w, h, data)?;
            let kps = shi_tomasi_corners(&im, max_corners, quality_level, min_distance, &FullFrame);
            Ok(Response::Points2 {
                points: kps.into_iter().map(|k| [k.x, k.y]).collect(),
            })
        }
        Request::PyrLk {
            w,
            h,
            prev,
            next,
            points,
        } => {
            let p_pyr = FloatPlane::from_gray(&gray(w, h, prev)?).build_pyramid(4);
            let n_pyr = FloatPlane::from_gray(&gray(w, h, next)?).build_pyramid(4);
            let out = points
                .into_iter()
                .map(|pt| calc_optical_flow_pyr_lk(&p_pyr, &n_pyr, pt, pt))
                .collect();
            Ok(Response::Flow { points: out })
        }
        Request::FarnebackFlow {
            w,
            h,
            prev,
            next,
            levels,
            winsize,
            iterations,
            poly_n,
            poly_sigma,
        } => {
            let flow = calc_optical_flow_farneback(
                &gray(w, h, prev)?,
                &gray(w, h, next)?,
                FarnebackConfig {
                    levels,
                    winsize,
                    iterations,
                    poly_n,
                    poly_sigma,
                },
            );
            Ok(Response::DenseFlow { flow })
        }
        Request::DisFlow {
            w,
            h,
            prev,
            next,
            patch_size,
            patch_stride,
            gd_iterations,
            variational_iterations,
        } => {
            let flow = calc_optical_flow_dis(
                &gray(w, h, prev)?,
                &gray(w, h, next)?,
                DisConfig {
                    patch_size,
                    patch_stride,
                    gradient_descent_iterations: gd_iterations,
                    variational_refinement_iterations: variational_iterations,
                    ..DisConfig::default()
                },
            );
            Ok(Response::DenseFlow { flow })
        }
        Request::CornerSubpix {
            w,
            h,
            data,
            points,
            radius,
            max_iter,
        } => {
            let im = gray(w, h, data)?;
            let out = points
                .into_iter()
                .map(|pt| corner_subpix(&im, pt, radius, max_iter))
                .collect();
            Ok(Response::Points2 { points: out })
        }
        Request::Homography { src, dst } => {
            let hm = homography_dlt(&v2(&src), &v2(&dst)).ok_or("homography_dlt failed")?;
            Ok(Response::Mat3 {
                matrix: mat_to_arr(&hm),
            })
        }
        Request::FindHomographyRansac {
            src,
            dst,
            threshold_px,
            seed,
        } => {
            let (hm, inliers) = find_homography_ransac(&v2(&src), &v2(&dst), threshold_px, seed)
                .ok_or("find_homography_ransac failed")?;
            Ok(Response::Mat3Inliers {
                matrix: mat_to_arr(&hm),
                inliers,
            })
        }
        Request::Fundamental { pts1, pts2 } => {
            let fm = fundamental_8pt(&v2(&pts1), &v2(&pts2)).ok_or("fundamental_8pt failed")?;
            Ok(Response::Mat3 {
                matrix: mat_to_arr(&fm),
            })
        }
        Request::Fundamental7pt { pts1, pts2 } => {
            let matrices = fundamental_7pt(&v2(&pts1), &v2(&pts2))
                .iter()
                .map(mat_to_arr)
                .collect();
            Ok(Response::Mat3List { matrices })
        }
        Request::FindFundamentalRansac {
            pts1,
            pts2,
            threshold_px,
            seed,
        } => {
            let (fm, inliers) = find_fundamental_ransac(&v2(&pts1), &v2(&pts2), threshold_px, seed)
                .ok_or("find_fundamental_ransac failed")?;
            Ok(Response::Mat3Inliers {
                matrix: mat_to_arr(&fm),
                inliers,
            })
        }
        Request::FindFundamental7ptRansac {
            pts1,
            pts2,
            threshold_px,
            seed,
        } => {
            let (fm, inliers) =
                find_fundamental_7pt_ransac(&v2(&pts1), &v2(&pts2), threshold_px, seed)
                    .ok_or("find_fundamental_7pt_ransac failed")?;
            Ok(Response::Mat3Inliers {
                matrix: mat_to_arr(&fm),
                inliers,
            })
        }
        Request::Essential { x1, x2 } => {
            let p1 = v2(&x1);
            let p2 = v2(&x2);
            let em = essential_8pt(&p1, &p2).ok_or("essential_8pt failed")?;
            let (pose, inliers) =
                recover_pose_from_essential(&em, &p1, &p2).ok_or("recover_pose failed")?;
            Ok(Response::Pose {
                r: mat_to_arr(&pose.r),
                t: [pose.t.x, pose.t.y, pose.t.z],
                inliers,
                scale: None,
                rms_px: None,
            })
        }
        Request::Essential5pt { x1, x2 } => {
            let matrices = essential_5pt(&v2(&x1), &v2(&x2))
                .iter()
                .map(mat_to_arr)
                .collect();
            Ok(Response::Mat3List { matrices })
        }
        Request::FindEssential5ptRansac {
            x1,
            x2,
            threshold_norm,
            seed,
        } => {
            let (em, inliers) = find_essential_5pt_ransac(&v2(&x1), &v2(&x2), threshold_norm, seed)
                .ok_or("find_essential_5pt_ransac failed")?;
            Ok(Response::Mat3Inliers {
                matrix: mat_to_arr(&em),
                inliers,
            })
        }
        Request::Pnp {
            fx,
            fy,
            cx,
            cy,
            world,
            pixels,
        } => {
            let cam = Pinhole::try_new(fx, fy, cx, cy).map_err(|e| e.to_string())?;
            let w_pts = v3(&world);
            let px_pts = v2(&pixels);
            let init = pnp_dlt(&cam, &w_pts, &px_pts).ok_or("pnp_dlt failed")?;
            let (pose, rms) = refine_pnp_lm(&cam, &w_pts, &px_pts, init, 2.0, 30)
                .ok_or("refine_pnp_lm failed")?;
            Ok(Response::Pose {
                r: mat_to_arr(&pose.r),
                t: [pose.t.x, pose.t.y, pose.t.z],
                inliers: w_pts.len(),
                scale: None,
                rms_px: Some(rms),
            })
        }
        Request::P3pGrunert { world, rays } => {
            let w_arr = [
                Vector3::new(world[0][0], world[0][1], world[0][2]),
                Vector3::new(world[1][0], world[1][1], world[1][2]),
                Vector3::new(world[2][0], world[2][1], world[2][2]),
            ];
            let r_arr = [
                Vector3::new(rays[0][0], rays[0][1], rays[0][2]),
                Vector3::new(rays[1][0], rays[1][1], rays[1][2]),
                Vector3::new(rays[2][0], rays[2][1], rays[2][2]),
            ];
            let poses = p3p_grunert(w_arr, r_arr)
                .into_iter()
                .map(|p| PoseItem {
                    r: mat_to_arr(&p.r),
                    t: [p.t.x, p.t.y, p.t.z],
                })
                .collect();
            Ok(Response::PoseList { poses })
        }
        Request::PnpPlanarHomography {
            fx,
            fy,
            cx,
            cy,
            world,
            pixels,
        } => {
            let cam = Pinhole::try_new(fx, fy, cx, cy).map_err(|e| e.to_string())?;
            let w_pts = v3(&world);
            let px_pts = v2(&pixels);
            let (pose, rms) = pnp_planar_homography(&cam, &w_pts, &px_pts)
                .ok_or("pnp_planar_homography failed")?;
            Ok(Response::Pose {
                r: mat_to_arr(&pose.r),
                t: [pose.t.x, pose.t.y, pose.t.z],
                inliers: w_pts.len(),
                scale: None,
                rms_px: Some(rms),
            })
        }
        Request::PnpIppe {
            fx,
            fy,
            cx,
            cy,
            world,
            pixels,
        } => {
            let cam = Pinhole::try_new(fx, fy, cx, cy).map_err(|e| e.to_string())?;
            let w_pts = v3(&world);
            let px_pts = v2(&pixels);
            let poses = pnp_ippe(&cam, &w_pts, &px_pts)
                .into_iter()
                .map(|(p, _)| PoseItem {
                    r: mat_to_arr(&p.r),
                    t: [p.t.x, p.t.y, p.t.z],
                })
                .collect();
            Ok(Response::PoseList { poses })
        }
        Request::PnpEpnp {
            fx,
            fy,
            cx,
            cy,
            world,
            pixels,
        } => {
            let cam = Pinhole::try_new(fx, fy, cx, cy).map_err(|e| e.to_string())?;
            let w_pts = v3(&world);
            let px_pts = v2(&pixels);
            let pose = pnp_epnp(&cam, &w_pts, &px_pts).ok_or("pnp_epnp failed")?;
            Ok(Response::Pose {
                r: mat_to_arr(&pose.r),
                t: [pose.t.x, pose.t.y, pose.t.z],
                inliers: w_pts.len(),
                scale: None,
                rms_px: None,
            })
        }
        Request::StereoRectify { r, t } => {
            let rel = CameraPose::new(
                so3_exp(Vector3::new(r[0], r[1], r[2])),
                Vector3::new(t[0], t[1], t[2]),
            );
            let (r1, r2) =
                stereo_rectify_rotations(&rel).ok_or("stereo_rectify_rotations failed")?;
            Ok(Response::Rectify {
                r1: mat_to_arr(&r1),
                r2: mat_to_arr(&r2),
            })
        }
        Request::CalibrateBrownConrady { views, max_iter } => {
            let owned: Vec<(Vec<Vector2<f64>>, Vec<Vector2<f64>>)> =
                views.into_iter().map(|(b, i)| (v2(&b), v2(&i))).collect();
            let refs: Vec<PlanarView<'_>> = owned
                .iter()
                .map(|(b, i)| (b.as_slice(), i.as_slice()))
                .collect();
            let (cam, _poses, rms_px) = calibrate_camera_brown_conrady(&refs, max_iter)
                .ok_or("calibrate_camera_brown_conrady failed")?;
            Ok(Response::BrownConradyCalib {
                fx: cam.fx,
                fy: cam.fy,
                cx: cam.cx,
                cy: cam.cy,
                k1: cam.k1,
                k2: cam.k2,
                p1: cam.p1,
                p2: cam.p2,
                k3: cam.k3,
                rms_px,
            })
        }
        Request::DetectAruco4x4 {
            w,
            h,
            data,
            max_hamming,
            dict,
        } => {
            let im = gray(w, h, data)?;
            let markers = match dict {
                Some(ref d) => detect_aruco_4x4_markers(&im, d, max_hamming),
                None => detect_aruco_4x4_markers(&im, ARUCO_4X4_SAMPLE_DICT, max_hamming),
            };
            Ok(Response::Markers {
                markers: markers
                    .into_iter()
                    .map(|m| MarkerItem {
                        id: m.id,
                        corners: m.corners,
                        hamming_errors: m.hamming_errors,
                    })
                    .collect(),
            })
        }
        Request::DetectApriltag36h11 {
            w,
            h,
            data,
            max_hamming,
        } => {
            let im = gray(w, h, data)?;
            let markers = detect_apriltag_36h11(&im, max_hamming);
            Ok(Response::Markers {
                markers: markers
                    .into_iter()
                    .map(|m| MarkerItem {
                        id: m.id,
                        corners: m.corners,
                        hamming_errors: m.hamming_errors,
                    })
                    .collect(),
            })
        }
        Request::DetectCharuco {
            w,
            h,
            data,
            squares_x,
            squares_y,
            square_mm,
            marker_mm,
            max_hamming,
            use_opencv_dict,
        } => {
            let im = gray(w, h, data)?;
            let dict = if use_opencv_dict {
                ARUCO_DICT_4X4_50
            } else {
                ARUCO_4X4_SAMPLE_DICT
            };
            let board = CharucoBoard::try_new(
                squares_x,
                squares_y,
                Length::from_unit::<Millimeter>(square_mm),
                Length::from_unit::<Millimeter>(marker_mm),
                dict,
            )
            .ok_or("invalid CharucoBoard parameters")?;
            let corners = detect_charuco_corners(&im, &board, max_hamming);
            Ok(Response::CharucoCorners {
                corners: corners
                    .into_iter()
                    .map(|c| CharucoCornerItem {
                        id: c.id,
                        pixel: c.pixel,
                        supporting_markers: c.supporting_markers,
                    })
                    .collect(),
            })
        }
        Request::Triangulate {
            r1,
            t1,
            r2,
            t2,
            x1,
            x2,
        } => {
            let p1 = CameraPose::new(
                so3_exp(Vector3::new(r1[0], r1[1], r1[2])),
                Vector3::new(t1[0], t1[1], t1[2]),
            );
            let p2 = CameraPose::new(
                so3_exp(Vector3::new(r2[0], r2[1], r2[2])),
                Vector3::new(t2[0], t2[1], t2[2]),
            );
            let pt = triangulate_two_view(
                &p1,
                Vector2::new(x1[0], x1[1]),
                &p2,
                Vector2::new(x2[0], x2[1]),
            )
            .ok_or("triangulate failed")?;
            Ok(Response::Point3 {
                point: [pt.x, pt.y, pt.z],
            })
        }
        Request::UndistortBrownConrady {
            fx,
            fy,
            cx,
            cy,
            k1,
            k2,
            p1,
            p2,
            k3,
            pixels,
        } => {
            if fx <= 0.0 || fy <= 0.0 {
                return Err("focal lengths must be positive".to_string());
            }
            let cam = BrownConrady {
                fx,
                fy,
                cx,
                cy,
                k1,
                k2,
                p1,
                p2,
                k3,
            };
            let pts = pixels
                .into_iter()
                .map(|p| {
                    cam.unproject(Point2::new(p[0], p[1]))
                        .map_or([f64::NAN, f64::NAN], |ray| [ray.x / ray.z, ray.y / ray.z])
                })
                .collect();
            Ok(Response::Points2 { points: pts })
        }
        Request::ZhangCalib { views } => {
            let owned: Vec<(Vec<Vector2<f64>>, Vec<Vector2<f64>>)> =
                views.into_iter().map(|(b, i)| (v2(&b), v2(&i))).collect();
            let refs: Vec<PlanarView<'_>> = owned
                .iter()
                .map(|(b, i)| (b.as_slice(), i.as_slice()))
                .collect();
            let cam = calibrate_pinhole_zhang(&refs).ok_or("zhang calibration failed")?;
            Ok(Response::Intrinsics {
                fx: cam.fx,
                fy: cam.fy,
                cx: cam.cx,
                cy: cam.cy,
            })
        }
        Request::Kabsch { src, dst } => {
            let pose = kabsch_rigid(&v3(&src), &v3(&dst)).ok_or("kabsch failed")?;
            Ok(Response::Pose {
                r: mat_to_arr(&pose.r),
                t: [pose.t.x, pose.t.y, pose.t.z],
                inliers: src.len(),
                scale: Some(1.0),
                rms_px: None,
            })
        }
        Request::Umeyama { src, dst } => {
            let (s, pose) = umeyama_similarity(&v3(&src), &v3(&dst)).ok_or("umeyama failed")?;
            Ok(Response::Pose {
                r: mat_to_arr(&pose.r),
                t: [pose.t.x, pose.t.y, pose.t.z],
                inliers: src.len(),
                scale: Some(s),
                rms_px: None,
            })
        }
        Request::Sgm {
            w,
            h,
            left,
            right,
            num_disp,
            min_disp,
            lr_check_max_diff,
        } => {
            let disp = stereo_sgm(
                &gray(w, h, left)?,
                &gray(w, h, right)?,
                SgmConfig {
                    min_disp,
                    num_disp,
                    lr_check_max_diff,
                    ..SgmConfig::default()
                },
            );
            Ok(Response::Disparity {
                values: disp
                    .into_iter()
                    .map(|v| v.is_finite().then_some(v))
                    .collect(),
            })
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let req: Request = serde_json::from_str(&input)?;
    let resp = dispatch(req).map_err(io::Error::other)?;
    println!("{}", serde_json::to_string(&resp)?);
    Ok(())
}
