//! Cross-vendor `hephaestus-wgpu` WGSL GPU compute acceleration for `N`-view slanted-plane
//! `PatchMatch` MVS ([`GpuMvsContext::patchmatch_mvs`]) and multi-view geometric depth-map
//! filtering ([`GpuMvsContext::filter_depth_maps`]).
//!
//! Gated behind the optional `gpu` Cargo feature so default `theia-mvs` builds carry zero GPU
//! dependencies while enabling portable Metal, Vulkan, and DX12 compute through Atlas
//! `hephaestus-wgpu`.

use crate::depth_filter::{DepthFilterConfig, DepthView, filter_depth_maps};
use crate::patchmatch::{
    GeometricConsistencyPass, PatchMatchConfig, PatchMatchResult, PatchMatchWorkspace, SourceView,
    patchmatch_mvs_geometric_with_workspace, patchmatch_mvs_with_workspace,
};
use core::num::NonZeroU64;
use eunomia::{Pod, Zeroable};
use hephaestus_wgpu::{ComputeDevice, WgpuBuffer, WgpuDevice, wgpu};
use leto::Point2;
use theia_core::{
    BrownConrady, CameraModel, CameraPose, DivisionModel, GrayImage, KannalaBrandtFisheye,
    MaskPredicate, Pinhole, Result, SimpleRadial, TheiaError,
};

const MAX_GPU_SOURCES: usize = 16;
const MAX_GPU_FILTER_VIEWS: usize = 32;
const WORKGROUP_SIZE: u32 = 8;

/// Camera model kind tag shared between host Rust and WGSL shaders.
const CAM_KIND_PINHOLE: u32 = 0;
const CAM_KIND_SIMPLE_RADIAL: u32 = 1;
const CAM_KIND_BROWN_CONRADY: u32 = 2;
const CAM_KIND_KANNALA_BRANDT: u32 = 3;
const CAM_KIND_DIVISION: u32 = 4;

/// GPU-uploadable intrinsic + distortion parameter block (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuCameraParams {
    /// `[fx, fy, cx, cy]`
    pub intrinsics: [f32; 4],
    /// `[k1, k2, p1, p2]`
    pub dist0: [f32; 4],
    /// `[k3, k4, 0.0, 0.0]`
    pub dist1: [f32; 4],
    /// `[kind, 0, 0, 0]`
    pub kind_pad: [u32; 4],
}

/// Trait implemented by `theia-core` camera models whose projection/unprojection is
/// natively supported inside `hephaestus` WGSL compute shaders.
pub trait GpuProjectableCamera: CameraModel<f64> {
    /// Encode camera intrinsics and distortion parameters into the 16-byte-aligned WGSL layout.
    fn to_gpu_params(&self) -> GpuCameraParams;
}

impl GpuProjectableCamera for Pinhole<f64> {
    fn to_gpu_params(&self) -> GpuCameraParams {
        GpuCameraParams {
            intrinsics: [
                self.fx as f32,
                self.fy as f32,
                self.cx as f32,
                self.cy as f32,
            ],
            dist0: [0.0; 4],
            dist1: [0.0; 4],
            kind_pad: [CAM_KIND_PINHOLE, 0, 0, 0],
        }
    }
}

impl GpuProjectableCamera for SimpleRadial<f64> {
    fn to_gpu_params(&self) -> GpuCameraParams {
        GpuCameraParams {
            intrinsics: [self.f as f32, self.f as f32, self.cx as f32, self.cy as f32],
            dist0: [self.k1 as f32, 0.0, 0.0, 0.0],
            dist1: [0.0; 4],
            kind_pad: [CAM_KIND_SIMPLE_RADIAL, 0, 0, 0],
        }
    }
}

impl GpuProjectableCamera for BrownConrady<f64> {
    fn to_gpu_params(&self) -> GpuCameraParams {
        GpuCameraParams {
            intrinsics: [
                self.fx as f32,
                self.fy as f32,
                self.cx as f32,
                self.cy as f32,
            ],
            dist0: [
                self.k1 as f32,
                self.k2 as f32,
                self.p1 as f32,
                self.p2 as f32,
            ],
            dist1: [self.k3 as f32, 0.0, 0.0, 0.0],
            kind_pad: [CAM_KIND_BROWN_CONRADY, 0, 0, 0],
        }
    }
}

impl GpuProjectableCamera for KannalaBrandtFisheye<f64> {
    fn to_gpu_params(&self) -> GpuCameraParams {
        GpuCameraParams {
            intrinsics: [
                self.fx as f32,
                self.fy as f32,
                self.cx as f32,
                self.cy as f32,
            ],
            dist0: [self.k1 as f32, self.k2 as f32, 0.0, 0.0],
            dist1: [self.k3 as f32, self.k4 as f32, 0.0, 0.0],
            kind_pad: [CAM_KIND_KANNALA_BRANDT, 0, 0, 0],
        }
    }
}

impl GpuProjectableCamera for DivisionModel<f64> {
    fn to_gpu_params(&self) -> GpuCameraParams {
        GpuCameraParams {
            intrinsics: [self.f as f32, self.f as f32, self.cx as f32, self.cy as f32],
            dist0: [self.lambda as f32, 0.0, 0.0, 0.0],
            dist1: [0.0; 4],
            kind_pad: [CAM_KIND_DIVISION, 0, 0, 0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct GpuSourceMeta {
    rel_r_row0_tx: [f32; 4],
    rel_r_row1_ty: [f32; 4],
    rel_r_row2_tz: [f32; 4],
    dims_off: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct GpuPlaneState {
    depth_score: [f32; 4],
    normal_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct PatchMatchUniforms {
    cam: GpuCameraParams,
    dims_cfg: [u32; 4],
    phase_seed: [u32; 4],
    depth_cfg: [f32; 4],
    /// `[inv_bilateral_gamma, min_patch_std, 0.0, 0.0]`
    bilateral_cfg: [f32; 4],
    /// `[gc_weight, gc_max_reproj, has_init, 0.0]`
    gc_cfg: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct GpuDepthViewMeta {
    cam: GpuCameraParams,
    r_row0_tx: [f32; 4],
    r_row1_ty: [f32; 4],
    r_row2_tz: [f32; 4],
    dims_offs: [u32; 4],
    flags_pad: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct DepthFilterUniforms {
    indices: [u32; 4],
    thresholds: [f32; 4],
}

/// Shared WGSL camera parameter struct and lean 5-model projective warp (`project_cam`).
const WGSL_COMMON_PROJECT: &str = r"
struct GpuCameraParams {
    intrinsics: vec4<f32>,
    dist0: vec4<f32>,
    dist1: vec4<f32>,
    kind_pad: vec4<u32>,
};

fn project_cam(cam: GpuCameraParams, p: vec3<f32>) -> vec3<f32> {
    if (!(p.z > 1e-6)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let fx = cam.intrinsics.x;
    let fy = cam.intrinsics.y;
    let cx = cam.intrinsics.z;
    let cy = cam.intrinsics.w;
    let kind = cam.kind_pad.x;
    let x = p.x / p.z;
    let y = p.y / p.z;
    if (kind == 0u) {
        return vec3<f32>(fx * x + cx, fy * y + cy, 1.0);
    }
    if (kind == 1u) {
        let r2 = x * x + y * y;
        let d = 1.0 + cam.dist0.x * r2;
        return vec3<f32>(fx * x * d + cx, fy * y * d + cy, 1.0);
    }
    if (kind == 2u) {
        let r2 = x * x + y * y;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let rad = 1.0 + cam.dist0.x * r2 + cam.dist0.y * r4 + cam.dist1.x * r6;
        let p1 = cam.dist0.z;
        let p2 = cam.dist0.w;
        let xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        let yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        return vec3<f32>(fx * xd + cx, fy * yd + cy, 1.0);
    }
    if (kind == 3u) {
        let r = sqrt(x * x + y * y);
        if (r <= 1e-7) {
            return vec3<f32>(cx, cy, 1.0);
        }
        let theta = atan2(r, 1.0);
        let t2 = theta * theta;
        let t4 = t2 * t2;
        let t6 = t4 * t2;
        let t8 = t4 * t4;
        let td = theta * (1.0 + cam.dist0.x * t2 + cam.dist0.y * t4 + cam.dist1.x * t6 + cam.dist1.y * t8);
        let scale = td / r;
        return vec3<f32>(fx * x * scale + cx, fy * y * scale + cy, 1.0);
    }
    // Division model (kind == 4u)
    let r2 = x * x + y * y;
    let lam = cam.dist0.x;
    var scale = 1.0;
    if (abs(lam) > 1e-7 && r2 > 1e-7) {
        let disc = 1.0 - 4.0 * lam * r2;
        if (!(disc > 0.0)) {
            return vec3<f32>(0.0, 0.0, 0.0);
        }
        scale = 2.0 / (1.0 + sqrt(disc));
    }
    return vec3<f32>(fx * x * scale + cx, fy * y * scale + cy, 1.0);
}
";

/// Shared WGSL 5-model inverse projection (`unproject_cam_z1`), compiled only into
/// `depth_filter` and the lazy Pass-2 geometric-consistency `PatchMatch` pipeline.
const WGSL_COMMON_UNPROJECT: &str = r"
fn unproject_cam_z1(cam: GpuCameraParams, u: f32, v: f32) -> vec4<f32> {
    let fx = cam.intrinsics.x;
    let fy = cam.intrinsics.y;
    let cx = cam.intrinsics.z;
    let cy = cam.intrinsics.w;
    let kind = cam.kind_pad.x;
    let xd = (u - cx) / fx;
    let yd = (v - cy) / fy;
    if (kind == 0u) {
        return vec4<f32>(xd, yd, 1.0, 1.0);
    }
    if (kind == 1u) {
        let k1 = cam.dist0.x;
        let rd = sqrt(xd * xd + yd * yd);
        if (rd <= 1e-7 || abs(k1) <= 1e-7) {
            return vec4<f32>(xd, yd, 1.0, 1.0);
        }
        var r_upper = 1e6;
        if (k1 < 0.0) {
            r_upper = sqrt(1.0 / (-3.0 * k1)) * 0.999;
            let rd_max = r_upper * (1.0 + k1 * r_upper * r_upper);
            if (rd > rd_max + 1e-5) {
                return vec4<f32>(0.0, 0.0, 0.0, 0.0);
            }
        }
        var r = min(rd, r_upper * 0.95);
        for (var it = 0u; it < 16u; it = it + 1u) {
            let r2 = r * r;
            let f = r * (1.0 + k1 * r2) - rd;
            if (abs(f) <= 1e-5 * (1.0 + rd)) {
                break;
            }
            let df = 1.0 + 3.0 * k1 * r2;
            if (df <= 1e-6) {
                return vec4<f32>(0.0, 0.0, 0.0, 0.0);
            }
            let step = f / df;
            var alpha = 1.0;
            let f_abs = abs(f);
            var improved = false;
            for (var bt = 0u; bt < 8u; bt = bt + 1u) {
                let cand = clamp(r - alpha * step, 0.0, r_upper);
                let cf = abs(cand * (1.0 + k1 * cand * cand) - rd);
                if (cf < f_abs) {
                    r = cand;
                    improved = true;
                    break;
                }
                alpha = alpha * 0.5;
            }
            if (!improved) {
                break;
            }
        }
        let res = abs(r * (1.0 + k1 * r * r) - rd);
        if (!(res <= 1e-4 * (1.0 + rd))) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        let s = r / rd;
        return vec4<f32>(xd * s, yd * s, 1.0, 1.0);
    }
    if (kind == 2u) {
        var xu = xd;
        var yu = yd;
        let k1 = cam.dist0.x;
        let k2 = cam.dist0.y;
        let p1 = cam.dist0.z;
        let p2 = cam.dist0.w;
        let k3 = cam.dist1.x;
        let rd_norm = sqrt(xd * xd + yd * yd);
        for (var it = 0u; it < 16u; it = it + 1u) {
            let r2 = xu * xu + yu * yu;
            let r4 = r2 * r2;
            let r6 = r4 * r2;
            let rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
            let fxv = xu * rad + 2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu) - xd;
            let fyv = yu * rad + p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu - yd;
            let err2 = fxv * fxv + fyv * fyv;
            if (err2 <= 1e-10) {
                break;
            }
            let drad = 2.0 * k1 + 4.0 * k2 * r2 + 6.0 * k3 * r4;
            let j00 = rad + xu * xu * drad + 2.0 * p1 * yu + 6.0 * p2 * xu;
            let j01 = xu * yu * drad + 2.0 * p1 * xu + 2.0 * p2 * yu;
            let j10 = j01;
            let j11 = rad + yu * yu * drad + 6.0 * p1 * yu + 2.0 * p2 * xu;
            let det = j00 * j11 - j01 * j10;
            if (abs(det) < 1e-9) {
                return vec4<f32>(0.0, 0.0, 0.0, 0.0);
            }
            let dx = (j11 * fxv - j01 * fyv) / det;
            let dy = (-j10 * fxv + j00 * fyv) / det;
            var alpha = 1.0;
            var improved = false;
            for (var bt = 0u; bt < 8u; bt = bt + 1u) {
                let nx = xu - alpha * dx;
                let ny = yu - alpha * dy;
                let nr2 = nx * nx + ny * ny;
                let nr4 = nr2 * nr2;
                let nr6 = nr4 * nr2;
                let nrad = 1.0 + k1 * nr2 + k2 * nr4 + k3 * nr6;
                let nfx = nx * nrad + 2.0 * p1 * nx * ny + p2 * (nr2 + 2.0 * nx * nx) - xd;
                let nfy = ny * nrad + p1 * (nr2 + 2.0 * ny * ny) + 2.0 * p2 * nx * ny - yd;
                if (nfx * nfx + nfy * nfy < err2) {
                    xu = nx;
                    yu = ny;
                    improved = true;
                    break;
                }
                alpha = alpha * 0.5;
            }
            if (!improved) {
                break;
            }
        }
        let r2 = xu * xu + yu * yu;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
        let fxv = xu * rad + 2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu) - xd;
        let fyv = yu * rad + p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu - yd;
        let res = sqrt(fxv * fxv + fyv * fyv);
        if (!(res <= 1e-4 * (1.0 + rd_norm))) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        return vec4<f32>(xu, yu, 1.0, 1.0);
    }
    if (kind == 3u) {
        let rd = sqrt(xd * xd + yd * yd);
        if (rd <= 1e-7) {
            return vec4<f32>(0.0, 0.0, 1.0, 1.0);
        }
        var th = min(rd, 1.5);
        for (var it = 0u; it < 16u; it = it + 1u) {
            let t2 = th * th;
            let t4 = t2 * t2;
            let t6 = t4 * t2;
            let t8 = t4 * t4;
            let f = th * (1.0 + cam.dist0.x * t2 + cam.dist0.y * t4 + cam.dist1.x * t6 + cam.dist1.y * t8) - rd;
            if (abs(f) <= 1e-5 * (1.0 + rd)) {
                break;
            }
            let df = 1.0 + 3.0 * cam.dist0.x * t2 + 5.0 * cam.dist0.y * t4 + 7.0 * cam.dist1.x * t6 + 9.0 * cam.dist1.y * t8;
            if (abs(df) < 1e-6) {
                return vec4<f32>(0.0, 0.0, 0.0, 0.0);
            }
            let step = f / df;
            var alpha = 1.0;
            let f_abs = abs(f);
            var improved = false;
            for (var bt = 0u; bt < 8u; bt = bt + 1u) {
                let cand = clamp(th - alpha * step, 0.0, 1.568);
                let ct2 = cand * cand;
                let ct4 = ct2 * ct2;
                let ct6 = ct4 * ct2;
                let ct8 = ct4 * ct4;
                let cf = abs(cand * (1.0 + cam.dist0.x * ct2 + cam.dist0.y * ct4 + cam.dist1.x * ct6 + cam.dist1.y * ct8) - rd);
                if (cf < f_abs) {
                    th = cand;
                    improved = true;
                    break;
                }
                alpha = alpha * 0.5;
            }
            if (!improved) {
                break;
            }
        }
        let t2 = th * th;
        let t4 = t2 * t2;
        let t6 = t4 * t2;
        let t8 = t4 * t4;
        let td = th * (1.0 + cam.dist0.x * t2 + cam.dist0.y * t4 + cam.dist1.x * t6 + cam.dist1.y * t8);
        if (!(th < 1.568 && abs(td - rd) <= 1e-4 * (1.0 + rd))) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        let s = tan(th) / rd;
        return vec4<f32>(xd * s, yd * s, 1.0, 1.0);
    }
    let rd2 = xd * xd + yd * yd;
    let denom = 1.0 + cam.dist0.x * rd2;
    if (denom <= 1e-6) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    return vec4<f32>(xd / denom, yd / denom, 1.0, 1.0);
}
";

/// Shared WGSL structs, bindings `0..=6`, PRNG, bilinear sampler, and shifted-data ZNCC evaluator
/// for both Pass-1 photometric and Pass-2 geometric-consistency `PatchMatch` shaders.
const WGSL_PATCHMATCH_COMMON: &str = r"
struct GpuSourceMeta {
    rel_r_row0_tx: vec4<f32>,
    rel_r_row1_ty: vec4<f32>,
    rel_r_row2_tz: vec4<f32>,
    dims_off: vec4<u32>,
};

struct GpuPlaneState {
    depth_score: vec4<f32>,
    normal_pad: vec4<f32>,
};

struct PatchMatchUniforms {
    cam: GpuCameraParams,
    dims_cfg: vec4<u32>,
    phase_seed: vec4<u32>,
    depth_cfg: vec4<f32>,
    bilateral_cfg: vec4<f32>,
    gc_cfg: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> ref_img: array<u32>;
@group(0) @binding(1) var<storage, read> src_imgs: array<u32>;
@group(0) @binding(2) var<storage, read> src_views: array<GpuSourceMeta>;
@group(0) @binding(3) var<storage, read> rays: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> state_in: array<GpuPlaneState>;
@group(0) @binding(5) var<storage, read_write> state_out: array<GpuPlaneState>;
@group(0) @binding(6) var<uniform> params: PatchMatchUniforms;

fn read_u8_ref(idx: u32) -> f32 {
    let word = ref_img[idx >> 2u];
    let shift = (idx & 3u) * 8u;
    return f32((word >> shift) & 0xFFu);
}

fn read_u8_src(idx: u32) -> f32 {
    let word = src_imgs[idx >> 2u];
    let shift = (idx & 3u) * 8u;
    return f32((word >> shift) & 0xFFu);
}

fn sample_bilinear_src(byte_off: u32, w: u32, h: u32, x: f32, y: f32) -> vec2<f32> {
    if (!(x >= 0.0 && y >= 0.0 && w >= 2u && h >= 2u && x < f32(w - 1u) && y < f32(h - 1u))) {
        return vec2<f32>(0.0, 0.0);
    }
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let fx = x - f32(x0);
    let fy = y - f32(y0);
    let row0 = byte_off + y0 * w + x0;
    let row1 = row0 + w;
    let a = read_u8_src(row0);
    let b = read_u8_src(row0 + 1u);
    let c = read_u8_src(row1);
    let d = read_u8_src(row1 + 1u);
    let val = (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy;
    return vec2<f32>(val, 1.0);
}

fn pcg_next(state: ptr<function, u32>) -> f32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    let res = (word >> 22u) ^ word;
    return f32(res) * (1.0 / 4294967296.0);
}

fn pixel_rng_seed(x: u32, y: u32, phase: u32, seed_lo: u32, seed_hi: u32) -> u32 {
    var h = seed_lo ^ (seed_hi * 0x9E3779B9u);
    h = (h ^ (phase * 0x85EBCA6Bu)) * 0xC2B2AE35u;
    h = (h ^ (y * 0x27D4EB2Fu)) * 0x165667B1u;
    h = (h ^ (x * 0x9E3779B1u)) * 0x85EBCA6Bu;
    return h ^ (h >> 16u);
}

fn eval_zncc_single(
    src_idx: u32,
    cx: i32,
    cy: i32,
    d_plane: f32,
    normal: vec3<f32>
) -> vec2<f32> {
    let w = i32(params.dims_cfg.x);
    let h = i32(params.dims_cfg.y);
    let rad = i32(params.dims_cfg.w);
    let stride = max(i32(params.bilateral_cfg.z + 0.5), 1);
    let sv = src_views[src_idx];
    let sw = sv.dims_off.x;
    let sh = sv.dims_off.y;
    let soff = sv.dims_off.z;

    let inv_gamma = params.bilateral_cfg.x;
    let use_bilat = inv_gamma > 0.0;
    let center_i = read_u8_ref(u32(cy) * params.dims_cfg.x + u32(cx));

    // Exact 3x3 plane-induced homography H = R_rel + (t_rel * n^T) / d_plane (matches CPU patchmatch.rs).
    let inv_d = 1.0 / d_plane;
    let ns = normal * inv_d;
    let t = vec3<f32>(sv.rel_r_row0_tx.w, sv.rel_r_row1_ty.w, sv.rel_r_row2_tz.w);
    let h0 = sv.rel_r_row0_tx.xyz + ns * t.x;
    let h1 = sv.rel_r_row1_ty.xyz + ns * t.y;
    let h2 = sv.rel_r_row2_tz.xyz + ns * t.z;

    var sum_w = 0.0;
    var sum_r = 0.0;
    var sum_s = 0.0;
    var sum_rr = 0.0;
    var sum_ss = 0.0;
    var sum_rs = 0.0;
    var vr0 = 0.0;
    var vs0 = 0.0;
    var count = 0u;

    for (var dy = -rad; dy <= rad; dy = dy + stride) {
        let py = cy + dy;
        if (py < 0 || py >= h) {
            return vec2<f32>(0.0, 0.0);
        }
        let row_off = u32(py) * params.dims_cfg.x;
        for (var dx = -rad; dx <= rad; dx = dx + stride) {
            let px = cx + dx;
            if (px < 0 || px >= w) {
                return vec2<f32>(0.0, 0.0);
            }
            let pidx = row_off + u32(px);
            let r_packed = rays[pidx];
            if (r_packed.z <= 0.0) {
                return vec2<f32>(0.0, 0.0);
            }
            let ray_p = r_packed.xyz;
            let denom = dot(normal, ray_p);
            if (denom >= -1e-5) {
                return vec2<f32>(0.0, 0.0);
            }
            let p_src = vec3<f32>(dot(h0, ray_p), dot(h1, ray_p), dot(h2, ray_p));
            let uv = project_cam(params.cam, p_src);
            if (uv.z < 0.5) {
                return vec2<f32>(0.0, 0.0);
            }
            let samp = sample_bilinear_src(soff, sw, sh, uv.x, uv.y);
            if (samp.y < 0.5) {
                return vec2<f32>(0.0, 0.0);
            }
            let vr_raw = read_u8_ref(pidx);
            let vs_raw = samp.x;
            if (count == 0u) {
                vr0 = vr_raw;
                vs0 = vs_raw;
            }
            let vr = vr_raw - vr0;
            let vs = vs_raw - vs0;
            var wt = 1.0;
            if (use_bilat) {
                wt = exp(-abs(vr_raw - center_i) * inv_gamma);
            }
            sum_w = sum_w + wt;
            sum_r = sum_r + wt * vr;
            sum_s = sum_s + wt * vs;
            sum_rr = sum_rr + wt * vr * vr;
            sum_ss = sum_ss + wt * vs * vs;
            sum_rs = sum_rs + wt * vr * vs;
            count = count + 1u;
        }
    }
    if (count < 4u || sum_w <= 1e-6) {
        return vec2<f32>(0.0, 0.0);
    }
    let inv_w = 1.0 / sum_w;
    let mean_r = sum_r * inv_w;
    let mean_s = sum_s * inv_w;
    let var_r = max(sum_rr * inv_w - mean_r * mean_r, 0.0);
    let var_s = max(sum_ss * inv_w - mean_s * mean_s, 0.0);
    let min_std = params.bilateral_cfg.y;
    if (var_r <= min_std * min_std) {
        return vec2<f32>(0.0, 0.0);
    }
    let cov = sum_rs * inv_w - mean_r * mean_s;
    let denom = sqrt(var_r * var_s);
    if (denom <= 1e-4) {
        return vec2<f32>(0.0, 0.0);
    }
    return vec2<f32>(clamp(cov / denom, -1.0, 1.0), 1.0);
}
";

/// Lean Pass-1 photometric score evaluator (zero `src_depths` binding, zero `unproject_cam_z1`).
const WGSL_PM_SCORE_PHOTO: &str = r"
fn eval_source_score(
    src_idx: u32,
    cx: u32,
    cy: u32,
    z: f32,
    ray0: vec3<f32>,
    d_plane: f32,
    normal: vec3<f32>
) -> vec2<f32> {
    return eval_zncc_single(src_idx, i32(cx), i32(cy), d_plane, normal);
}
";

/// Pass-2 COLMAP geometric-consistency score evaluator using host-precomputed exact `f64`
/// back-projection lookup (`@binding(7)` `src_back_uvs`, zero `unproject_cam_z1` in shader).
const WGSL_PM_SCORE_GC: &str = r"
@group(0) @binding(7) var<storage, read> src_back_uvs: array<vec2<f32>>;

fn sample_src_back_uv(off: u32, w: u32, h: u32, x: f32, y: f32) -> vec3<f32> {
    if (off == 0xFFFFFFFFu || w == 0u || h == 0u || !(x >= 0.0 && y >= 0.0)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let wf = f32(w - 1u);
    let hf = f32(h - 1u);
    if (x > wf || y > hf) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let p00 = src_back_uvs[off + y0 * w + x0];
    let p10 = src_back_uvs[off + y0 * w + x1];
    let p01 = src_back_uvs[off + y1 * w + x0];
    let p11 = src_back_uvs[off + y1 * w + x1];
    if (p00.x > -1e8 && p10.x > -1e8 && p01.x > -1e8 && p11.x > -1e8) {
        let fx = x - f32(x0);
        let fy = y - f32(y0);
        let top = p00 * (1.0 - fx) + p10 * fx;
        let bot = p01 * (1.0 - fx) + p11 * fx;
        let uv = top * (1.0 - fy) + bot * fy;
        return vec3<f32>(uv.x, uv.y, 1.0);
    }
    let nx = u32(clamp(round(x), 0.0, wf));
    let ny = u32(clamp(round(y), 0.0, hf));
    let pn = src_back_uvs[off + ny * w + nx];
    if (pn.x > -1e8) {
        return vec3<f32>(pn.x, pn.y, 1.0);
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn eval_source_score(
    src_idx: u32,
    cx: u32,
    cy: u32,
    z: f32,
    ray0: vec3<f32>,
    d_plane: f32,
    normal: vec3<f32>
) -> vec2<f32> {
    let photo = eval_zncc_single(src_idx, i32(cx), i32(cy), d_plane, normal);
    if (photo.y < 0.5) {
        return photo;
    }
    let gc_w = params.gc_cfg.x;
    if (!(gc_w > 0.0)) {
        return photo;
    }
    let max_reproj = params.gc_cfg.y;
    let sv = src_views[src_idx];
    let p_ref = ray0 * z;
    let p_src = vec3<f32>(
        dot(sv.rel_r_row0_tx.xyz, p_ref) + sv.rel_r_row0_tx.w,
        dot(sv.rel_r_row1_ty.xyz, p_ref) + sv.rel_r_row1_ty.w,
        dot(sv.rel_r_row2_tz.xyz, p_ref) + sv.rel_r_row2_tz.w
    );
    var err = max_reproj;
    let uv_s = project_cam(params.cam, p_src);
    if (uv_s.z > 0.5) {
        let uv_b = sample_src_back_uv(sv.dims_off.w, sv.dims_off.x, sv.dims_off.y, uv_s.x, uv_s.y);
        if (uv_b.z > 0.5) {
            let diff = uv_b.xy - vec2<f32>(f32(cx), f32(cy));
            err = min(length(diff), max_reproj);
        }
    }
    return vec2<f32>(photo.x - gc_w * err, 1.0);
}
";

/// Shared `PatchMatch` multi-view aggregation and `pm_init`/`pm_step` entry points.
const WGSL_PATCHMATCH_KERNELS: &str = r"
fn eval_zncc_multiview(cx: u32, cy: u32, z: f32, normal: vec3<f32>) -> vec2<f32> {
    if (!(z > 1e-5)) {
        return vec2<f32>(0.0, 0.0);
    }
    let ray0 = rays[cy * params.dims_cfg.x + cx].xyz;
    let denom0 = dot(normal, ray0);
    if (denom0 >= -0.1 * length(ray0)) {
        return vec2<f32>(0.0, 0.0);
    }
    let d_plane = z * denom0;
    let n_src = params.dims_cfg.z;
    if (n_src == 1u) {
        return eval_source_score(0u, cx, cy, z, ray0, d_plane, normal);
    }
    var scores: array<f32, 16>;
    var len = 0u;
    for (var si = 0u; si < n_src; si = si + 1u) {
        let sc = eval_source_score(si, cx, cy, z, ray0, d_plane, normal);
        if (sc.y > 0.5) {
            // Insertion sort descending so top-half aggregation is exact.
            var pos = len;
            while (pos > 0u && scores[pos - 1u] < sc.x) {
                scores[pos] = scores[pos - 1u];
                pos = pos - 1u;
            }
            scores[pos] = sc.x;
            len = len + 1u;
        }
    }
    if (len == 0u) {
        return vec2<f32>(0.0, 0.0);
    }
    let keep = max((len + 1u) / 2u, 1u);
    var sum = 0.0;
    for (var k = 0u; k < keep; k = k + 1u) {
        sum = sum + scores[k];
    }
    return vec2<f32>(sum / f32(keep), 1.0);
}

fn ref_patch_has_texture(cx: i32, cy: i32) -> bool {
    let w = i32(params.dims_cfg.x);
    let h = i32(params.dims_cfg.y);
    let rad = i32(params.dims_cfg.w);
    if (cx - rad < 0 || cx + rad >= w || cy - rad < 0 || cy + rad >= h) {
        return false;
    }
    let inv_gamma = params.bilateral_cfg.x;
    let use_bilat = inv_gamma > 0.0;
    let center_i = read_u8_ref(u32(cy) * params.dims_cfg.x + u32(cx));
    var sum_w = 0.0;
    var sum_r = 0.0;
    var sum_rr = 0.0;
    var vr0 = 0.0;
    var count = 0u;
    let stride = max(i32(params.bilateral_cfg.z + 0.5), 1);
    for (var dy = -rad; dy <= rad; dy = dy + stride) {
        let row_off = u32(cy + dy) * params.dims_cfg.x;
        for (var dx = -rad; dx <= rad; dx = dx + stride) {
            let pidx = row_off + u32(cx + dx);
            let r_packed = rays[pidx];
            if (r_packed.z <= 0.0) {
                return false;
            }
            let vr_raw = read_u8_ref(pidx);
            if (count == 0u) {
                vr0 = vr_raw;
            }
            let vr = vr_raw - vr0;
            var wt = 1.0;
            if (use_bilat) {
                wt = exp(-abs(vr_raw - center_i) * inv_gamma);
            }
            sum_w = sum_w + wt;
            sum_r = sum_r + wt * vr;
            sum_rr = sum_rr + wt * vr * vr;
            count = count + 1u;
        }
    }
    if (count < 4u || sum_w <= 1e-6) {
        return false;
    }
    let inv_w = 1.0 / sum_w;
    let mean_r = sum_r * inv_w;
    let var_r = max(sum_rr * inv_w - mean_r * mean_r, 0.0);
    let min_std = params.bilateral_cfg.y;
    return var_r > min_std * min_std;
}

@compute @workgroup_size(8, 8, 1)
fn pm_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims_cfg.x;
    let h = params.dims_cfg.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    var best = GpuPlaneState(vec4<f32>(0.0, -2.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, -1.0, 0.0));
    let r_packed = rays[idx];
    if (r_packed.w < 0.5 || !ref_patch_has_texture(i32(gid.x), i32(gid.y))) {
        best.depth_score.z = -1.0;
        state_out[idx] = best;
        return;
    }
    let min_d = params.depth_cfg.x;
    let max_d = params.depth_cfg.y;
    let span = max_d - min_d;
    if (params.gc_cfg.z > 0.5) {
        let init_st = state_in[idx];
        let zi = init_st.depth_score.x;
        let ni = init_st.normal_pad.xyz;
        let n_len = length(ni);
        if (init_st.depth_score.y > -1.5 && zi >= min_d && zi <= max_d && n_len > 1e-5) {
            let nu = ni / n_len;
            let sc = eval_zncc_multiview(gid.x, gid.y, zi, nu);
            if (sc.y > 0.5) {
                best = GpuPlaneState(vec4<f32>(zi, sc.x, 0.0, 0.0), vec4<f32>(nu, 0.0));
            }
        }
    }
    var rng = pixel_rng_seed(gid.x, gid.y, 0u, params.phase_seed.z, params.phase_seed.w);
    for (var k = 0u; k < 3u; k = k + 1u) {
        let z = min_d + pcg_next(&rng) * span;
        let nx = (pcg_next(&rng) * 2.0 - 1.0) * 0.75;
        let ny = (pcg_next(&rng) * 2.0 - 1.0) * 0.75;
        let nz = -0.35 - pcg_next(&rng) * 0.65;
        let n = normalize(vec3<f32>(nx, ny, nz));
        let sc = eval_zncc_multiview(gid.x, gid.y, z, n);
        if (sc.y > 0.5 && sc.x > best.depth_score.y) {
            best = GpuPlaneState(vec4<f32>(z, sc.x, 0.0, 0.0), vec4<f32>(n, 0.0));
        }
    }
    state_out[idx] = best;
}

@compute @workgroup_size(8, 8, 1)
fn pm_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims_cfg.x;
    let h = params.dims_cfg.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    var cur = state_in[idx];
    let r_packed = rays[idx];
    let parity = params.phase_seed.x;
    if (r_packed.w < 0.5 || cur.depth_score.z < -0.5 || ((gid.x + gid.y) & 1u) != parity) {
        state_out[idx] = cur;
        return;
    }

    let rad = i32(params.dims_cfg.w);
    let x_end = i32(w) - rad;
    let y_end = i32(h) - rad;
    let ray0 = r_packed.xyz;
    let min_d = params.depth_cfg.x;
    let max_d = params.depth_cfg.y;
    let span = max_d - min_d;

    // ACMH 8-arm multi-range 3-D plane propagation (matches CPU patchmatch.rs).
    var card_dirs = array<vec2<i32>, 4>(
        vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1)
    );
    var card_steps = array<i32, 5>(1, 3, 5, 11, 23);
    for (var di = 0u; di < 4u; di = di + 1u) {
        var best_nb = 0u;
        var best_sc = -1.5;
        for (var si = 0u; si < 5u; si = si + 1u) {
            let st = card_steps[si];
            let nx = i32(gid.x) + card_dirs[di].x * st;
            let ny = i32(gid.y) + card_dirs[di].y * st;
            if (nx < rad || ny < rad || nx >= x_end || ny >= y_end) {
                break;
            }
            let nb_idx = u32(ny) * w + u32(nx);
            let nb = state_in[nb_idx];
            if (nb.depth_score.y <= -1.5) {
                continue;
            }
            if (si == 0u) {
                let ray_nb_p = rays[nb_idx];
                if (ray_nb_p.z > 0.0) {
                    let nb_n = nb.normal_pad.xyz;
                    let denom = dot(nb_n, ray0);
                    if (denom < -1e-5) {
                        let z_prop = (nb.depth_score.x * dot(nb_n, ray_nb_p.xyz)) / denom;
                        if (z_prop >= min_d && z_prop <= max_d) {
                            let sc = eval_zncc_multiview(gid.x, gid.y, z_prop, nb_n);
                            if (sc.y > 0.5 && sc.x > cur.depth_score.y) {
                                cur = GpuPlaneState(vec4<f32>(z_prop, sc.x, 0.0, 0.0), vec4<f32>(nb_n, 0.0));
                            }
                        }
                    }
                }
            } else if (nb.depth_score.y > best_sc) {
                best_sc = nb.depth_score.y;
                best_nb = nb_idx;
            }
        }
        if (best_sc > -1.5) {
            let nb = state_in[best_nb];
            let ray_nb_p = rays[best_nb];
            if (ray_nb_p.z > 0.0) {
                let nb_n = nb.normal_pad.xyz;
                let denom = dot(nb_n, ray0);
                if (denom < -1e-5) {
                    let z_prop = (nb.depth_score.x * dot(nb_n, ray_nb_p.xyz)) / denom;
                    if (z_prop >= min_d && z_prop <= max_d) {
                        let sc = eval_zncc_multiview(gid.x, gid.y, z_prop, nb_n);
                        if (sc.y > 0.5 && sc.x > cur.depth_score.y) {
                            cur = GpuPlaneState(vec4<f32>(z_prop, sc.x, 0.0, 0.0), vec4<f32>(nb_n, 0.0));
                        }
                    }
                }
            }
        }
    }
    var diag_dirs = array<vec2<i32>, 4>(
        vec2<i32>(-1, -1), vec2<i32>(1, -1), vec2<i32>(-1, 1), vec2<i32>(1, 1)
    );
    var diag_steps = array<i32, 3>(2, 6, 12);
    for (var di = 0u; di < 4u; di = di + 1u) {
        var best_nb = 0u;
        var best_sc = -1.5;
        for (var si = 0u; si < 3u; si = si + 1u) {
            let st = diag_steps[si];
            let nx = i32(gid.x) + diag_dirs[di].x * st;
            let ny = i32(gid.y) + diag_dirs[di].y * st;
            if (nx < rad || ny < rad || nx >= x_end || ny >= y_end) {
                break;
            }
            let nb_idx = u32(ny) * w + u32(nx);
            let nb = state_in[nb_idx];
            if (nb.depth_score.y > best_sc) {
                best_sc = nb.depth_score.y;
                best_nb = nb_idx;
            }
        }
        if (best_sc > -1.5) {
            let nb = state_in[best_nb];
            let ray_nb_p = rays[best_nb];
            if (ray_nb_p.z > 0.0) {
                let nb_n = nb.normal_pad.xyz;
                let denom = dot(nb_n, ray0);
                if (denom < -1e-5) {
                    let z_prop = (nb.depth_score.x * dot(nb_n, ray_nb_p.xyz)) / denom;
                    if (z_prop >= min_d && z_prop <= max_d) {
                        let sc = eval_zncc_multiview(gid.x, gid.y, z_prop, nb_n);
                        if (sc.y > 0.5 && sc.x > cur.depth_score.y) {
                            cur = GpuPlaneState(vec4<f32>(z_prop, sc.x, 0.0, 0.0), vec4<f32>(nb_n, 0.0));
                        }
                    }
                }
            }
        }
    }

    var rng = pixel_rng_seed(gid.x, gid.y, params.phase_seed.y, params.phase_seed.z, params.phase_seed.w);
    var dz_max = 0.25 * span;
    var dn_max = 0.5;
    let ray0_len = length(ray0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        var cur_z = min_d + 0.5 * span;
        if (cur.depth_score.y > -1.5) {
            cur_z = cur.depth_score.x;
        }
        let z_cand = clamp(cur_z + (pcg_next(&rng) * 2.0 - 1.0) * dz_max, min_d, max_d);
        let dn = vec3<f32>(
            (pcg_next(&rng) * 2.0 - 1.0) * dn_max,
            (pcg_next(&rng) * 2.0 - 1.0) * dn_max,
            (pcg_next(&rng) * 2.0 - 1.0) * dn_max
        );
        let n_raw = cur.normal_pad.xyz + dn;
        let n_len = length(n_raw);
        if (n_len > 1e-5) {
            var n_cand = n_raw / n_len;
            if (dot(n_cand, ray0) >= -0.1 * ray0_len) {
                n_cand = -n_cand;
            }
            let sc = eval_zncc_multiview(gid.x, gid.y, z_cand, n_cand);
            if (sc.y > 0.5 && sc.x > cur.depth_score.y) {
                cur = GpuPlaneState(vec4<f32>(z_cand, sc.x, 0.0, 0.0), vec4<f32>(n_cand, 0.0));
            }
        }
        dz_max = dz_max * 0.5;
        dn_max = dn_max * 0.5;
    }

    state_out[idx] = cur;
}
";

fn pm_photo_wgsl() -> String {
    format!(
        "{WGSL_COMMON_PROJECT}\n{WGSL_PATCHMATCH_COMMON}\n{WGSL_PM_SCORE_PHOTO}\n{WGSL_PATCHMATCH_KERNELS}"
    )
}

fn pm_gc_wgsl() -> String {
    format!(
        "{WGSL_COMMON_PROJECT}\n{WGSL_PATCHMATCH_COMMON}\n{WGSL_PM_SCORE_GC}\n{WGSL_PATCHMATCH_KERNELS}"
    )
}

fn depth_filter_wgsl() -> String {
    format!("{WGSL_COMMON_PROJECT}\n{WGSL_COMMON_UNPROJECT}\n{WGSL_DEPTH_FILTER_BODY}")
}

const WGSL_DEPTH_FILTER_BODY: &str = r"
struct GpuDepthViewMeta {
    cam: GpuCameraParams,
    r_row0_tx: vec4<f32>,
    r_row1_ty: vec4<f32>,
    r_row2_tz: vec4<f32>,
    dims_offs: vec4<u32>,
    flags_pad: vec4<u32>,
};

struct DepthFilterUniforms {
    indices: vec4<u32>,
    thresholds: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> all_depths: array<f32>;
@group(0) @binding(1) var<storage, read> all_normals: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> view_metas: array<GpuDepthViewMeta>;
@group(0) @binding(3) var<storage, read_write> out_all_depths: array<f32>;
@group(0) @binding(4) var<uniform> params: DepthFilterUniforms;

fn transform_world_to_cam(vm: GpuDepthViewMeta, pw: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(vm.r_row0_tx.xyz, pw) + vm.r_row0_tx.w,
        dot(vm.r_row1_ty.xyz, pw) + vm.r_row1_ty.w,
        dot(vm.r_row2_tz.xyz, pw) + vm.r_row2_tz.w
    );
}

fn transform_cam_to_world(vm: GpuDepthViewMeta, pc: vec3<f32>) -> vec3<f32> {
    let q = pc - vec3<f32>(vm.r_row0_tx.w, vm.r_row1_ty.w, vm.r_row2_tz.w);
    return vec3<f32>(
        vm.r_row0_tx.x * q.x + vm.r_row1_ty.x * q.y + vm.r_row2_tz.x * q.z,
        vm.r_row0_tx.y * q.x + vm.r_row1_ty.y * q.y + vm.r_row2_tz.y * q.z,
        vm.r_row0_tx.z * q.x + vm.r_row1_ty.z * q.y + vm.r_row2_tz.z * q.z
    );
}

fn rotate_cam_to_world(vm: GpuDepthViewMeta, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        vm.r_row0_tx.x * v.x + vm.r_row1_ty.x * v.y + vm.r_row2_tz.x * v.z,
        vm.r_row0_tx.y * v.x + vm.r_row1_ty.y * v.y + vm.r_row2_tz.y * v.z,
        vm.r_row0_tx.z * v.x + vm.r_row1_ty.z * v.y + vm.r_row2_tz.z * v.z
    );
}

fn sample_depth_view(vm: GpuDepthViewMeta, x: f32, y: f32) -> vec2<f32> {
    let w = vm.dims_offs.x;
    let h = vm.dims_offs.y;
    let off = vm.dims_offs.z;
    if (w == 0u || h == 0u || !(x >= 0.0 && y >= 0.0)) {
        return vec2<f32>(0.0, 0.0);
    }
    let wf = f32(w - 1u);
    let hf = f32(h - 1u);
    if (x > wf || y > hf) {
        return vec2<f32>(0.0, 0.0);
    }
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let d00 = all_depths[off + y0 * w + x0];
    let d10 = all_depths[off + y0 * w + x1];
    let d01 = all_depths[off + y1 * w + x0];
    let d11 = all_depths[off + y1 * w + x1];
    if (d00 > 0.0 && d10 > 0.0 && d01 > 0.0 && d11 > 0.0) {
        let fx = x - f32(x0);
        let fy = y - f32(y0);
        let top = d00 * (1.0 - fx) + d10 * fx;
        let bot = d01 * (1.0 - fx) + d11 * fx;
        return vec2<f32>(top * (1.0 - fy) + bot * fy, 1.0);
    }
    let nx = u32(clamp(round(x), 0.0, wf));
    let ny = u32(clamp(round(y), 0.0, hf));
    let dn = all_depths[off + ny * w + nx];
    if (dn > 0.0) {
        return vec2<f32>(dn, 1.0);
    }
    return vec2<f32>(0.0, 0.0);
}

fn sample_normal_world(vm: GpuDepthViewMeta, x: u32, y: u32) -> vec4<f32> {
    if (vm.flags_pad.x == 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let w = vm.dims_offs.x;
    let n_raw = all_normals[vm.dims_offs.w + y * w + x];
    if (n_raw.w < 0.5) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let len = length(n_raw.xyz);
    if (len <= 1e-6) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    return vec4<f32>(rotate_cam_to_world(vm, n_raw.xyz / len), 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn depth_filter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ref_idx = params.indices.x;
    let num_views = params.indices.y;
    let min_consistent = params.indices.z;
    let rv = view_metas[ref_idx];
    let rw = rv.dims_offs.x;
    let rh = rv.dims_offs.y;
    if (gid.x >= rw || gid.y >= rh) {
        return;
    }
    let global_idx = rv.dims_offs.z + gid.y * rw + gid.x;
    out_all_depths[global_idx] = -1.0;

    let d_ref = all_depths[global_idx];
    if (!(d_ref > 0.0)) {
        return;
    }
    let xf = f32(gid.x);
    let yf = f32(gid.y);
    let ray_ref = unproject_cam_z1(rv.cam, xf, yf);
    if (ray_ref.w < 0.5) {
        return;
    }
    let p_ref = ray_ref.xyz * d_ref;
    let p_world = transform_cam_to_world(rv, p_ref);
    let n_ref_w = sample_normal_world(rv, gid.x, gid.y);

    let max_rel = params.thresholds.x;
    let max_reproj_sq = params.thresholds.y;
    let min_norm_cos = params.thresholds.z;

    var samples: array<f32, 32>;
    samples[0] = d_ref;
    var n_samp = 1u;
    var consistent = 0u;

    for (var vj = 0u; vj < num_views; vj = vj + 1u) {
        if (vj == ref_idx) {
            continue;
        }
        let sv = view_metas[vj];
        let sw = sv.dims_offs.x;
        let sh = sv.dims_offs.y;
        if (sw == 0u || sh == 0u) {
            continue;
        }
        let p_src = transform_world_to_cam(sv, p_world);
        if (!(p_src.z > 1e-6)) {
            continue;
        }
        let uv_s = project_cam(sv.cam, p_src);
        if (uv_s.z < 0.5) {
            continue;
        }
        let d_s_res = sample_depth_view(sv, uv_s.x, uv_s.y);
        if (d_s_res.y < 0.5) {
            continue;
        }
        let d_src = d_s_res.x;
        let rel_err = abs(p_src.z - d_src) / p_src.z;
        if (rel_err > max_rel) {
            continue;
        }
        let ray_src = unproject_cam_z1(sv.cam, uv_s.x, uv_s.y);
        if (ray_src.w < 0.5) {
            continue;
        }
        let pw_est = transform_cam_to_world(sv, ray_src.xyz * d_src);
        let pr_est = transform_world_to_cam(rv, pw_est);
        if (!(pr_est.z > 1e-6)) {
            continue;
        }
        let uv_back = project_cam(rv.cam, pr_est);
        if (uv_back.z < 0.5) {
            continue;
        }
        let dx = uv_back.x - xf;
        let dy = uv_back.y - yf;
        if (dx * dx + dy * dy > max_reproj_sq) {
            continue;
        }
        if (n_ref_w.w > 0.5) {
            let nx = u32(clamp(round(uv_s.x), 0.0, f32(sw - 1u)));
            let ny = u32(clamp(round(uv_s.y), 0.0, f32(sh - 1u)));
            let n_src_w = sample_normal_world(sv, nx, ny);
            if (n_src_w.w > 0.5 && dot(n_ref_w.xyz, n_src_w.xyz) < min_norm_cos) {
                continue;
            }
        }
        consistent = consistent + 1u;
        if (n_samp < 32u) {
            // Insertion sort ascending for median calculation.
            var pos = n_samp;
            while (pos > 0u && samples[pos - 1u] > pr_est.z) {
                samples[pos] = samples[pos - 1u];
                pos = pos - 1u;
            }
            samples[pos] = pr_est.z;
            n_samp = n_samp + 1u;
        }
    }

    if (consistent >= min_consistent) {
        let mid = n_samp / 2u;
        var med = samples[mid];
        if ((n_samp & 1u) == 0u) {
            med = 0.5 * (samples[mid - 1u] + samples[mid]);
        }
        out_all_depths[global_idx] = med;
    }
}
";

fn pack_u8_to_u32(bytes: &[u8], out: &mut Vec<u32>) {
    let mut i = 0usize;
    while i < bytes.len() {
        let b0 = u32::from(bytes[i]);
        let b1 = if i + 1 < bytes.len() {
            u32::from(bytes[i + 1])
        } else {
            0
        };
        let b2 = if i + 2 < bytes.len() {
            u32::from(bytes[i + 2])
        } else {
            0
        };
        let b3 = if i + 3 < bytes.len() {
            u32::from(bytes[i + 3])
        } else {
            0
        };
        out.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        i += 4;
    }
}

fn upload_pooled_slab<T: Pod>(device: &WgpuDevice, data: &[T]) -> Result<WgpuBuffer<T>> {
    let buf = device
        .allocate_uninitialized_slab::<T>(data.len())
        .map_err(|_| TheiaError::Numerical("hephaestus storage slab allocation failed"))?;
    device
        .write_sub_buffer(&buf, 0, data)
        .map_err(|_| TheiaError::Numerical("hephaestus storage slab upload failed"))?;
    Ok(buf)
}

fn storage_layout_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn dynamic_uniform_layout_entry(binding: u32, min_size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(min_size),
        },
        count: None,
    }
}

#[derive(Default)]
struct GpuPmSlabCache {
    ref_buf: Option<(WgpuBuffer<u32>, usize)>,
    src_buf: Option<(WgpuBuffer<u32>, usize)>,
    meta_buf: Option<(WgpuBuffer<GpuSourceMeta>, usize)>,
    ray_buf: Option<(WgpuBuffer<[f32; 4]>, usize)>,
    src_back_uv_buf: Option<(WgpuBuffer<[f32; 2]>, usize)>,
    state_a: Option<(WgpuBuffer<GpuPlaneState>, usize)>,
    state_b: Option<(WgpuBuffer<GpuPlaneState>, usize)>,
    bg_ba: Option<wgpu::BindGroup>,
    bg_ab: Option<wgpu::BindGroup>,
    bg_gc_ba: Option<wgpu::BindGroup>,
    bg_gc_ab: Option<wgpu::BindGroup>,
    uniform_gen: u64,
}

fn ensure_upload_slab<T: Pod>(
    device: &WgpuDevice,
    slot: &mut Option<(WgpuBuffer<T>, usize)>,
    data: &[T],
) -> Result<bool> {
    let need = data.len().max(1);
    let reallocated = slot.as_ref().is_none_or(|(_, cap)| *cap < need);
    if reallocated {
        if let Some((old, _)) = slot.take() {
            device.recycle_storage_buffer(old);
        }
        let buf = device.allocate_uninitialized_slab::<T>(need).map_err(|_| {
            TheiaError::Numerical("hephaestus cached storage slab allocation failed")
        })?;
        device
            .write_sub_buffer(&buf, 0, data)
            .map_err(|_| TheiaError::Numerical("hephaestus cached storage slab upload failed"))?;
        *slot = Some((buf, need));
    } else if let Some((buf, _)) = slot.as_ref() {
        device
            .write_sub_buffer(buf, 0, data)
            .map_err(|_| TheiaError::Numerical("hephaestus cached storage slab update failed"))?;
    }
    Ok(reallocated)
}

fn ensure_state_slab(
    device: &WgpuDevice,
    slot: &mut Option<(WgpuBuffer<GpuPlaneState>, usize)>,
    n_pix: usize,
) -> Result<bool> {
    let reallocated = slot.as_ref().is_none_or(|(_, cap)| *cap != n_pix);
    if reallocated {
        if let Some((old, _)) = slot.take() {
            device.recycle_storage_buffer(old);
        }
        let buf = device
            .allocate_uninitialized_slab::<GpuPlaneState>(n_pix)
            .map_err(|_| TheiaError::Numerical("GPU slab alloc of plane state failed"))?;
        *slot = Some((buf, n_pix));
    }
    Ok(reallocated)
}

#[derive(Default)]
struct GpuMvsHostScratch {
    cached_rays_key: Option<([u8; 64], usize, usize)>,
    /// Compact 16-byte/pixel `z=1` unprojection ray cache (`[f64::NAN, f64::NAN]` = invalid).
    cached_rays_f64: Vec<[f64; 2]>,
    rays: Vec<[f32; 4]>,
    ref_packed: Vec<u32>,
    src_packed: Vec<u32>,
    src_back_uvs: Vec<[f32; 2]>,
    init_states: Vec<GpuPlaneState>,
    src_metas: Vec<GpuSourceMeta>,
    step_uniforms: Vec<PatchMatchUniforms>,
    uniform_bytes: Vec<u8>,
    pm_uniform_buf: Option<(wgpu::Buffer, usize)>,
    pm_uniform_gen: u64,
    pm_slabs: GpuPmSlabCache,
    all_depths: Vec<f32>,
    all_normals: Vec<[f32; 4]>,
    df_metas: Vec<GpuDepthViewMeta>,
    df_uniforms: Vec<DepthFilterUniforms>,
    df_uniform_buf: Option<(wgpu::Buffer, usize)>,
}

impl core::fmt::Debug for GpuMvsHostScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GpuMvsHostScratch")
            .field("rays_cap", &self.rays.capacity())
            .field("pm_uniform_cap", &self.pm_uniform_buf.as_ref().map(|b| b.1))
            .field("df_uniform_cap", &self.df_uniform_buf.as_ref().map(|b| b.1))
            .finish_non_exhaustive()
    }
}

fn write_dynamic_uniform_buffer<T: Pod>(
    device: &WgpuDevice,
    label: &str,
    items: &[T],
    stride: usize,
    packed: &mut Vec<u8>,
    slot: &mut Option<(wgpu::Buffer, usize)>,
) -> bool {
    let total_bytes = (items.len() * stride).max(stride);
    packed.resize(total_bytes, 0);
    let elem_bytes = core::mem::size_of::<T>();
    for (i, item) in items.iter().enumerate() {
        let src = eunomia::layout::bytes_of(item);
        let off = i * stride;
        packed[off..off + elem_bytes].copy_from_slice(src);
    }
    let needs_new = slot.as_ref().is_none_or(|(_, cap)| *cap < total_bytes);
    if needs_new {
        let buffer = device.inner().create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: total_bytes as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        *slot = Some((buffer, total_bytes));
    }
    if let Some((buffer, _)) = slot.as_ref() {
        device.queue().write_buffer(buffer, 0, packed);
    }
    needs_new
}

/// Reusable cross-vendor `hephaestus-wgpu` compute context with precompiled single-submit batched
/// WGSL pipelines for slanted-plane `PatchMatch` MVS and multi-view geometric depth-map filtering.
#[derive(Debug)]
pub struct GpuMvsContext {
    device: WgpuDevice,
    pm_layout: wgpu::BindGroupLayout,
    pm_init: wgpu::ComputePipeline,
    pm_step: wgpu::ComputePipeline,
    pm_gc: std::sync::OnceLock<(
        wgpu::BindGroupLayout,
        wgpu::ComputePipeline,
        wgpu::ComputePipeline,
    )>,
    df_layout: wgpu::BindGroupLayout,
    depth_filter: wgpu::ComputePipeline,
    uniform_stride_pm: usize,
    uniform_stride_df: usize,
    scratch: std::sync::Mutex<GpuMvsHostScratch>,
}

impl GpuMvsContext {
    /// Acquire the default high-performance `hephaestus-wgpu` compute device (Metal, Vulkan, or
    /// DX12) and compile the MVS WGSL pipelines once.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if no suitable GPU adapter/device is available or shader
    /// compilation fails.
    pub fn try_new() -> Result<Self> {
        let device = WgpuDevice::try_default_with_limits("theia-mvs-gpu", wgpu::Limits::default())
            .map_err(|_| TheiaError::Numerical("hephaestus-wgpu device acquisition failed"))?;
        Self::from_device(device)
    }

    /// Build an MVS compute context on an already-acquired `hephaestus-wgpu` device (allowing
    /// callers such as `metis` or `opensdt` to share one GPU device with zero duplicate contexts).
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if the device supports fewer than 6 storage buffers per
    /// shader stage or WGSL pipeline compilation fails.
    #[allow(clippy::too_many_lines)]
    pub fn from_device(device: WgpuDevice) -> Result<Self> {
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 6 {
            return Err(TheiaError::Numerical(
                "hephaestus-wgpu device requires >= 6 storage buffers per shader stage",
            ));
        }
        let align = (limits.min_uniform_buffer_offset_alignment as usize).max(64);
        let uniform_stride_pm = core::mem::size_of::<PatchMatchUniforms>()
            .next_multiple_of(align)
            .max(align);
        let uniform_stride_df = core::mem::size_of::<DepthFilterUniforms>()
            .next_multiple_of(align)
            .max(align);

        let pm_source = pm_photo_wgsl();
        let pm_shader = device
            .inner()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("theia-mvs-patchmatch"),
                source: wgpu::ShaderSource::Wgsl(pm_source.into()),
            });
        let pm_layout = device
            .inner()
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("theia-mvs-pm-layout"),
                entries: &[
                    storage_layout_entry(0, true),
                    storage_layout_entry(1, true),
                    storage_layout_entry(2, true),
                    storage_layout_entry(3, true),
                    storage_layout_entry(4, true),
                    storage_layout_entry(5, false),
                    dynamic_uniform_layout_entry(
                        6,
                        core::mem::size_of::<PatchMatchUniforms>() as u64,
                    ),
                ],
            });
        let pm_pipe_layout =
            device
                .inner()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("theia-mvs-pm-pipe-layout"),
                    bind_group_layouts: &[Some(&pm_layout)],
                    immediate_size: 0,
                });
        let pm_init = device
            .inner()
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("theia-mvs-pm-init"),
                layout: Some(&pm_pipe_layout),
                module: &pm_shader,
                entry_point: Some("pm_init"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let pm_step = device
            .inner()
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("theia-mvs-pm-step"),
                layout: Some(&pm_pipe_layout),
                module: &pm_shader,
                entry_point: Some("pm_step"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let df_source = depth_filter_wgsl();
        let df_shader = device
            .inner()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("theia-mvs-depth-filter"),
                source: wgpu::ShaderSource::Wgsl(df_source.into()),
            });
        let df_layout = device
            .inner()
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("theia-mvs-df-layout"),
                entries: &[
                    storage_layout_entry(0, true),
                    storage_layout_entry(1, true),
                    storage_layout_entry(2, true),
                    storage_layout_entry(3, false),
                    dynamic_uniform_layout_entry(
                        4,
                        core::mem::size_of::<DepthFilterUniforms>() as u64,
                    ),
                ],
            });
        let df_pipe_layout =
            device
                .inner()
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("theia-mvs-df-pipe-layout"),
                    bind_group_layouts: &[Some(&df_layout)],
                    immediate_size: 0,
                });
        let depth_filter =
            device
                .inner()
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("theia-mvs-depth-filter"),
                    layout: Some(&df_pipe_layout),
                    module: &df_shader,
                    entry_point: Some("depth_filter"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });

        Ok(Self {
            device,
            pm_layout,
            pm_init,
            pm_step,
            pm_gc: std::sync::OnceLock::new(),
            df_layout,
            depth_filter,
            uniform_stride_pm,
            uniform_stride_df,
            scratch: std::sync::Mutex::new(GpuMvsHostScratch::default()),
        })
    }

    fn ensure_pm_gc_pipelines(
        &self,
    ) -> Result<&(
        wgpu::BindGroupLayout,
        wgpu::ComputePipeline,
        wgpu::ComputePipeline,
    )> {
        if self.device.limits().max_storage_buffers_per_shader_stage < 7 {
            return Err(TheiaError::Numerical(
                "hephaestus-wgpu device requires >= 7 storage buffers for geometric PatchMatch",
            ));
        }
        Ok(self.pm_gc.get_or_init(|| {
            let src = pm_gc_wgsl();
            let shader = self
                .device
                .inner()
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("theia-mvs-patchmatch-gc"),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
            let layout =
                self.device
                    .inner()
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("theia-mvs-pm-gc-layout"),
                        entries: &[
                            storage_layout_entry(0, true),
                            storage_layout_entry(1, true),
                            storage_layout_entry(2, true),
                            storage_layout_entry(3, true),
                            storage_layout_entry(4, true),
                            storage_layout_entry(5, false),
                            dynamic_uniform_layout_entry(
                                6,
                                core::mem::size_of::<PatchMatchUniforms>() as u64,
                            ),
                            storage_layout_entry(7, true),
                        ],
                    });
            let pipe_layout =
                self.device
                    .inner()
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("theia-mvs-pm-gc-pipe-layout"),
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    });
            let init_pipe =
                self.device
                    .inner()
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("theia-mvs-pm-init-gc"),
                        layout: Some(&pipe_layout),
                        module: &shader,
                        entry_point: Some("pm_init"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    });
            let step_pipe =
                self.device
                    .inner()
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("theia-mvs-pm-step-gc"),
                        layout: Some(&pipe_layout),
                        module: &shader,
                        entry_point: Some("pm_step"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    });
            (layout, init_pipe, step_pipe)
        }))
    }

    /// Borrow the underlying `hephaestus-wgpu` device.
    #[must_use]
    pub fn device(&self) -> &WgpuDevice {
        &self.device
    }

    /// GPU-accelerated red-black checkerboard `N`-view slanted-plane `PatchMatch` MVS via
    /// `hephaestus-wgpu` WGSL compute shaders, recording initialization and all red-black
    /// propagation/refinement iterations into a single GPU command submission with persistent
    /// cached device slabs and ping-pong bind groups.
    ///
    /// For `sources.len() > 16`, automatically delegates to the exact CPU `moirai` implementation
    /// so no source view is ever silently dropped.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if buffer allocation, GPU dispatch, or readback fails.
    pub fn patchmatch_mvs<C: GpuProjectableCamera + Sync, M: MaskPredicate + Sync>(
        &self,
        cam: &C,
        ref_img: &GrayImage,
        ref_pose: &CameraPose,
        sources: &[SourceView<'_>],
        mask: &M,
        cfg: PatchMatchConfig,
    ) -> Result<PatchMatchResult> {
        if sources.len() > MAX_GPU_SOURCES {
            let mut ws = PatchMatchWorkspace::new();
            return Ok(patchmatch_mvs_with_workspace(
                cam, ref_img, ref_pose, sources, mask, cfg, &mut ws,
            ));
        }
        let views: Vec<(SourceView<'_>, Option<&[f32]>)> =
            sources.iter().map(|&sv| (sv, None)).collect();
        self.patchmatch_mvs_impl(
            cam,
            SourceView {
                image: ref_img,
                pose: *ref_pose,
            },
            &views,
            mask,
            cfg,
            (None, 0.0, 0.0),
        )
    }

    /// GPU-accelerated COLMAP-style 2nd-pass geometric-consistency `PatchMatch` MVS reusing
    /// persistent cached device slabs and pass-1 neighbor depths.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if buffer allocation, GPU dispatch, or readback fails.
    pub fn patchmatch_mvs_geometric<C: GpuProjectableCamera + Sync, M: MaskPredicate + Sync>(
        &self,
        cam: &C,
        ref_view: SourceView<'_>,
        pass: GeometricConsistencyPass<'_>,
        mask: &M,
        cfg: PatchMatchConfig,
    ) -> Result<PatchMatchResult> {
        if pass.sources.len() > MAX_GPU_SOURCES {
            let mut ws = PatchMatchWorkspace::new();
            return Ok(patchmatch_mvs_geometric_with_workspace(
                cam, ref_view, pass, mask, cfg, &mut ws,
            ));
        }
        let views: Vec<(SourceView<'_>, Option<&[f32]>)> = pass
            .sources
            .iter()
            .map(|gv| {
                let n_px = (gv.view.image.width() as usize)
                    .saturating_mul(gv.view.image.height() as usize);
                (
                    gv.view,
                    (gv.depth.len() >= n_px).then_some(&gv.depth[..n_px]),
                )
            })
            .collect();
        let gc_w = if pass.config.weight.is_finite() && pass.config.weight > 0.0 {
            pass.config.weight
        } else {
            0.0
        };
        let gc_max =
            if pass.config.max_reproj_error.is_finite() && pass.config.max_reproj_error > 0.0 {
                pass.config.max_reproj_error
            } else {
                3.0
            };
        self.patchmatch_mvs_impl(cam, ref_view, &views, mask, cfg, (pass.init, gc_w, gc_max))
    }

    #[allow(clippy::too_many_lines)]
    fn patchmatch_mvs_impl<C: GpuProjectableCamera + Sync, M: MaskPredicate + Sync>(
        &self,
        cam: &C,
        ref_view: SourceView<'_>,
        sources: &[(SourceView<'_>, Option<&[f32]>)],
        mask: &M,
        cfg: PatchMatchConfig,
        gc: (Option<&PatchMatchResult>, f64, f64),
    ) -> Result<PatchMatchResult> {
        let ref_img = ref_view.image;
        let ref_pose = &ref_view.pose;
        let (init, gc_weight, gc_max_reproj) = gc;
        let w = ref_img.width() as usize;
        let h = ref_img.height() as usize;
        let empty = PatchMatchResult {
            width: ref_img.width(),
            height: ref_img.height(),
            depth: vec![f32::NAN; w * h],
            normals: vec![[f32::NAN; 3]; w * h],
            scores: vec![-1.0_f32; w * h],
        };
        if w < 4
            || h < 4
            || sources.is_empty()
            || cfg.patch_radius < 1
            || cfg.iterations == 0
            || !cfg.min_zncc.is_finite()
            || !(cfg.min_depth > 0.0
                && cfg.max_depth > cfg.min_depth
                && cfg.min_depth.is_finite()
                && cfg.max_depth.is_finite())
        {
            return Ok(empty);
        }

        let n_pix = w * h;
        let wf = w as f64;
        let hf = h as f64;
        let rad = cfg.patch_radius as usize;
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let GpuMvsHostScratch {
            cached_rays_key,
            cached_rays_f64,
            rays,
            ref_packed,
            src_packed,
            src_back_uvs,
            init_states,
            src_metas,
            step_uniforms,
            uniform_bytes,
            pm_uniform_buf,
            pm_uniform_gen,
            pm_slabs,
            ..
        } = &mut *scratch;
        let gpu_cam_params = cam.to_gpu_params();
        let mut cam_key_bytes = [0u8; 64];
        cam_key_bytes.copy_from_slice(eunomia::layout::bytes_of(&gpu_cam_params));
        let desired_ray_key = (cam_key_bytes, w, h);
        if *cached_rays_key != Some(desired_ray_key) {
            cached_rays_f64.clear();
            cached_rays_f64.resize(n_pix, [f64::NAN, f64::NAN]);
            moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
                cached_rays_f64,
                w,
                |y, row_out| {
                    let yf = y as f64;
                    for (x, slot) in row_out.iter_mut().enumerate() {
                        if let Some(r) = cam.unproject(Point2::new(x as f64, yf))
                            && r.x.is_finite()
                            && r.y.is_finite()
                            && r.z.is_finite()
                            && r.z > 1e-6
                        {
                            let inv_z = 1.0 / r.z;
                            *slot = [r.x * inv_z, r.y * inv_z];
                        }
                    }
                },
            );
            *cached_rays_key = Some(desired_ray_key);
        }
        rays.clear();
        rays.resize(n_pix, [0.0_f32; 4]);
        for y in 0..h {
            let yf = y as f64;
            let row = y * w;
            let y_in = y >= rad && y + rad < h;
            for x in 0..w {
                let [rx, ry] = cached_rays_f64[row + x];
                if rx.is_finite() {
                    let active =
                        if y_in && x >= rad && x + rad < w && mask.contains(x as f64, yf, wf, hf) {
                            1.0_f32
                        } else {
                            0.0_f32
                        };
                    rays[row + x] = [rx as f32, ry as f32, 1.0_f32, active];
                }
            }
        }

        ref_packed.clear();
        ref_packed.reserve(n_pix.div_ceil(4).max(1));
        pack_u8_to_u32(ref_img.as_raw(), ref_packed);
        if ref_packed.is_empty() {
            ref_packed.push(0);
        }

        let total_src_words: usize = sources
            .iter()
            .map(|(sv, _)| sv.image.as_raw().len().div_ceil(4))
            .sum();
        src_packed.clear();
        src_packed.reserve(total_src_words.max(1));
        let use_gc = gc_weight > 0.0;
        src_back_uvs.clear();
        if use_gc {
            let total_d: usize = sources.iter().map(|(_, d)| d.map_or(0, <[f32]>::len)).sum();
            src_back_uvs.reserve(total_d.max(1));
        }
        src_metas.clear();
        src_metas.reserve(sources.len());
        for (sv, opt_depth) in sources {
            let byte_off = u32::try_from(src_packed.len() * 4)
                .map_err(|_| TheiaError::Numerical("GPU source image buffer overflow"))?;
            pack_u8_to_u32(sv.image.as_raw(), src_packed);
            let rel_r = sv.pose.r * ref_pose.r.transpose();
            let rel_t = sv.pose.t - rel_r * ref_pose.t;
            let back_off = if use_gc {
                if let Some(d_slice) = opt_depth {
                    let off = u32::try_from(src_back_uvs.len())
                        .map_err(|_| TheiaError::Numerical("GPU source back-UV buffer overflow"))?;
                    let sw = sv.image.width() as usize;
                    let sh = sv.image.height() as usize;
                    let sn = sw.saturating_mul(sh);
                    let start = src_back_uvs.len();
                    src_back_uvs.resize(start + sn, [-1e9_f32, -1e9_f32]);
                    let rel_r_t = rel_r.transpose();
                    let same_dims = sw == w && sh == h;
                    let cached_ref: &[[f64; 2]] = cached_rays_f64;
                    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
                        &mut src_back_uvs[start..start + sn],
                        sw.max(1),
                        |sy, out_row| {
                            let yf = sy as f64;
                            let row = sy * sw;
                            for (sx, slot) in out_row.iter_mut().enumerate().take(sw) {
                                let d_src = d_slice[row + sx];
                                if !d_src.is_finite() || d_src <= 0.0 {
                                    continue;
                                }
                                let ray_xy = if same_dims {
                                    let r = cached_ref[row + sx];
                                    r[0].is_finite().then_some(r)
                                } else {
                                    cam.unproject(Point2::new(sx as f64, yf))
                                        .filter(|r| {
                                            r.x.is_finite()
                                                && r.y.is_finite()
                                                && r.z.is_finite()
                                                && r.z > 1e-6
                                        })
                                        .map(|r| [r.x / r.z, r.y / r.z])
                                };
                                if let Some([rx, ry]) = ray_xy {
                                    let d = f64::from(d_src);
                                    let p_s = leto::Vector3::new(rx * d, ry * d, d);
                                    let p_back = rel_r_t * (p_s - rel_t);
                                    if let Some(uv_b) = cam.project(p_back)
                                        && uv_b.x.is_finite()
                                        && uv_b.y.is_finite()
                                    {
                                        *slot = [uv_b.x as f32, uv_b.y as f32];
                                    }
                                }
                            }
                        },
                    );
                    off
                } else {
                    u32::MAX
                }
            } else {
                u32::MAX
            };
            src_metas.push(GpuSourceMeta {
                rel_r_row0_tx: [
                    rel_r[(0, 0)] as f32,
                    rel_r[(0, 1)] as f32,
                    rel_r[(0, 2)] as f32,
                    rel_t.x as f32,
                ],
                rel_r_row1_ty: [
                    rel_r[(1, 0)] as f32,
                    rel_r[(1, 1)] as f32,
                    rel_r[(1, 2)] as f32,
                    rel_t.y as f32,
                ],
                rel_r_row2_tz: [
                    rel_r[(2, 0)] as f32,
                    rel_r[(2, 1)] as f32,
                    rel_r[(2, 2)] as f32,
                    rel_t.z as f32,
                ],
                dims_off: [sv.image.width(), sv.image.height(), byte_off, back_off],
            });
        }
        if src_packed.is_empty() {
            src_packed.push(0);
        }
        if src_back_uvs.is_empty() {
            src_back_uvs.push([-1e9_f32, -1e9_f32]);
        }

        let mut dirty_bg = false;
        dirty_bg |= ensure_upload_slab(&self.device, &mut pm_slabs.ref_buf, ref_packed)?;
        dirty_bg |= ensure_upload_slab(&self.device, &mut pm_slabs.src_buf, src_packed)?;
        dirty_bg |= ensure_upload_slab(&self.device, &mut pm_slabs.meta_buf, src_metas)?;
        dirty_bg |= ensure_upload_slab(&self.device, &mut pm_slabs.ray_buf, rays)?;
        let mut dirty_gc_bg = dirty_bg;
        if use_gc {
            dirty_gc_bg |=
                ensure_upload_slab(&self.device, &mut pm_slabs.src_back_uv_buf, src_back_uvs)?;
        }
        let state_dirty = ensure_state_slab(&self.device, &mut pm_slabs.state_a, n_pix)?
            | ensure_state_slab(&self.device, &mut pm_slabs.state_b, n_pix)?;
        dirty_bg |= state_dirty;
        dirty_gc_bg |= state_dirty;

        let has_init = if let Some(init_res) = init
            && init_res.depth.len() == n_pix
            && init_res.normals.len() == n_pix
            && let Some((state_b, _)) = pm_slabs.state_b.as_ref()
        {
            init_states.clear();
            init_states.reserve(n_pix);
            for i in 0..n_pix {
                let d = init_res.depth[i];
                let n = init_res.normals[i];
                let ok = d.is_finite() && d > 0.0 && n.iter().all(|c| c.is_finite());
                if ok {
                    init_states.push(GpuPlaneState {
                        depth_score: [d, 0.0, 0.0, 0.0],
                        normal_pad: [n[0], n[1], n[2], 0.0],
                    });
                } else {
                    init_states.push(GpuPlaneState {
                        depth_score: [0.0, -2.0, 0.0, 0.0],
                        normal_pad: [0.0, 0.0, -1.0, 0.0],
                    });
                }
            }
            self.device
                .write_sub_buffer(state_b, 0, init_states)
                .map_err(|_| TheiaError::Numerical("GPU init state upload failed"))?;
            1.0_f32
        } else {
            0.0_f32
        };

        let seed_lo = (cfg.seed & 0xFFFF_FFFF) as u32;
        let seed_hi = (cfg.seed >> 32) as u32;
        let inv_gamma = if cfg.bilateral_gamma.is_finite() && cfg.bilateral_gamma > 0.0 {
            (1.0 / cfg.bilateral_gamma) as f32
        } else {
            0.0_f32
        };
        let min_std = if cfg.min_patch_std.is_finite() && cfg.min_patch_std >= 0.0 {
            cfg.min_patch_std as f32
        } else {
            1e-3_f32
        };
        let base_uniform = PatchMatchUniforms {
            cam: gpu_cam_params,
            dims_cfg: [
                ref_img.width(),
                ref_img.height(),
                sources.len() as u32,
                cfg.patch_radius as u32,
            ],
            phase_seed: [0, 0, seed_lo, seed_hi],
            depth_cfg: [
                cfg.min_depth as f32,
                cfg.max_depth as f32,
                cfg.min_zncc as f32,
                0.0,
            ],
            bilateral_cfg: [inv_gamma, min_std, cfg.patch_stride.max(1) as f32, 0.0],
            gc_cfg: [gc_weight as f32, gc_max_reproj as f32, has_init, 0.0],
        };
        let total_steps = 1usize
            .checked_add(cfg.iterations.saturating_mul(2))
            .ok_or(TheiaError::Numerical("PatchMatch iteration overflow"))?;
        step_uniforms.clear();
        step_uniforms.reserve(total_steps);
        step_uniforms.push(base_uniform);
        for iter in 0..cfg.iterations {
            for parity in 0..2u32 {
                let mut u = base_uniform;
                u.phase_seed[0] = parity;
                u.phase_seed[1] = 1 + (iter as u32) * 2 + parity;
                step_uniforms.push(u);
            }
        }
        if write_dynamic_uniform_buffer(
            &self.device,
            "theia-mvs-pm-uniforms",
            step_uniforms,
            self.uniform_stride_pm,
            uniform_bytes,
            pm_uniform_buf,
        ) {
            *pm_uniform_gen = pm_uniform_gen.wrapping_add(1);
        }
        if pm_slabs.uniform_gen != *pm_uniform_gen {
            dirty_bg = true;
            dirty_gc_bg = true;
            pm_slabs.uniform_gen = *pm_uniform_gen;
        }
        if dirty_bg {
            pm_slabs.bg_ba = None;
            pm_slabs.bg_ab = None;
        }
        if dirty_gc_bg {
            pm_slabs.bg_gc_ba = None;
            pm_slabs.bg_gc_ab = None;
        }

        let Some((uniform_buf, _)) = pm_uniform_buf.as_ref() else {
            return Err(TheiaError::Numerical("PatchMatch uniform buffer missing"));
        };
        let Some((ref_buf, _)) = pm_slabs.ref_buf.as_ref() else {
            return Err(TheiaError::Numerical("PatchMatch ref buffer missing"));
        };
        let Some((src_buf, _)) = pm_slabs.src_buf.as_ref() else {
            return Err(TheiaError::Numerical("PatchMatch src buffer missing"));
        };
        let Some((meta_buf, _)) = pm_slabs.meta_buf.as_ref() else {
            return Err(TheiaError::Numerical("PatchMatch meta buffer missing"));
        };
        let Some((ray_buf, _)) = pm_slabs.ray_buf.as_ref() else {
            return Err(TheiaError::Numerical("PatchMatch ray buffer missing"));
        };
        let Some((state_a, _)) = pm_slabs.state_a.as_ref() else {
            return Err(TheiaError::Numerical("PatchMatch state_a buffer missing"));
        };
        let Some((state_b, _)) = pm_slabs.state_b.as_ref() else {
            return Err(TheiaError::Numerical("PatchMatch state_b buffer missing"));
        };

        let uniform_elem_size = NonZeroU64::new(core::mem::size_of::<PatchMatchUniforms>() as u64);
        let gx = ref_img.width().div_ceil(WORKGROUP_SIZE);
        let gy = ref_img.height().div_ceil(WORKGROUP_SIZE);

        self.device
            .flush_batch()
            .map_err(|_| TheiaError::Numerical("hephaestus batch flush failed"))?;

        if use_gc {
            let (gc_layout, gc_init_pipe, gc_step_pipe) = self.ensure_pm_gc_pipelines()?;
            let Some((src_back_uv_buf, _)) = pm_slabs.src_back_uv_buf.as_ref() else {
                return Err(TheiaError::Numerical(
                    "PatchMatch src_back_uv buffer missing",
                ));
            };
            if pm_slabs.bg_gc_ba.is_none() || pm_slabs.bg_gc_ab.is_none() {
                let make_gc_bg =
                    |label,
                     read_state: &WgpuBuffer<GpuPlaneState>,
                     write_state: &WgpuBuffer<GpuPlaneState>| {
                        self.device
                            .inner()
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some(label),
                                layout: gc_layout,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: ref_buf.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: src_buf.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: meta_buf.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: ray_buf.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 4,
                                        resource: read_state.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 5,
                                        resource: write_state.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 6,
                                        resource: wgpu::BindingResource::Buffer(
                                            wgpu::BufferBinding {
                                                buffer: uniform_buf,
                                                offset: 0,
                                                size: uniform_elem_size,
                                            },
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 7,
                                        resource: src_back_uv_buf.logical_binding(),
                                    },
                                ],
                            })
                    };
                pm_slabs.bg_gc_ba = Some(make_gc_bg("theia-mvs-pm-gc-bg-ba", state_b, state_a));
                pm_slabs.bg_gc_ab = Some(make_gc_bg("theia-mvs-pm-gc-bg-ab", state_a, state_b));
            }
            let (Some(bg_ba), Some(bg_ab)) =
                (pm_slabs.bg_gc_ba.as_ref(), pm_slabs.bg_gc_ab.as_ref())
            else {
                return Err(TheiaError::Numerical("PatchMatch GC bind groups missing"));
            };
            // Single-encoder batched submit (matches Pass-1 now that `unproject_cam_z1` is gone).
            let mut encoder =
                self.device
                    .inner()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("theia-mvs-pm-gc-encoder"),
                    });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("theia-mvs-pm-gc-init-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(gc_init_pipe);
                pass.set_bind_group(0, bg_ba, &[0]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            for step_idx in 1..total_steps {
                let dyn_off = u32::try_from(step_idx * self.uniform_stride_pm).map_err(|_| {
                    TheiaError::Numerical("PatchMatch uniform dynamic offset overflow")
                })?;
                let bg = if step_idx % 2 == 1 { bg_ab } else { bg_ba };
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("theia-mvs-pm-gc-step-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(gc_step_pipe);
                pass.set_bind_group(0, bg, &[dyn_off]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            self.device.queue().submit(Some(encoder.finish()));
        } else {
            if pm_slabs.bg_ba.is_none() || pm_slabs.bg_ab.is_none() {
                let make_bg =
                    |label,
                     read_state: &WgpuBuffer<GpuPlaneState>,
                     write_state: &WgpuBuffer<GpuPlaneState>| {
                        self.device
                            .inner()
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some(label),
                                layout: &self.pm_layout,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: ref_buf.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: src_buf.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: meta_buf.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: ray_buf.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 4,
                                        resource: read_state.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 5,
                                        resource: write_state.logical_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 6,
                                        resource: wgpu::BindingResource::Buffer(
                                            wgpu::BufferBinding {
                                                buffer: uniform_buf,
                                                offset: 0,
                                                size: uniform_elem_size,
                                            },
                                        ),
                                    },
                                ],
                            })
                    };
                pm_slabs.bg_ba = Some(make_bg("theia-mvs-pm-bg-ba", state_b, state_a));
                pm_slabs.bg_ab = Some(make_bg("theia-mvs-pm-bg-ab", state_a, state_b));
            }
            let (Some(bg_ba), Some(bg_ab)) = (pm_slabs.bg_ba.as_ref(), pm_slabs.bg_ab.as_ref())
            else {
                return Err(TheiaError::Numerical("PatchMatch bind groups missing"));
            };
            let mut encoder =
                self.device
                    .inner()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("theia-mvs-pm-encoder"),
                    });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("theia-mvs-pm-init-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pm_init);
                pass.set_bind_group(0, bg_ba, &[0]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            for step_idx in 1..total_steps {
                let dyn_off = u32::try_from(step_idx * self.uniform_stride_pm).map_err(|_| {
                    TheiaError::Numerical("PatchMatch uniform dynamic offset overflow")
                })?;
                let bg = if step_idx % 2 == 1 { bg_ab } else { bg_ba };
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("theia-mvs-pm-step-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pm_step);
                pass.set_bind_group(0, bg, &[dyn_off]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            self.device.queue().submit(Some(encoder.finish()));
        }

        let host_state = self
            .device
            .download_owned(state_a)
            .map_err(|_| TheiaError::Numerical("GPU PatchMatch readback failed"))?;

        let min_keep = (cfg.min_zncc - 0.5 * gc_weight * gc_max_reproj) as f32;
        let mut out_depth = Vec::with_capacity(n_pix);
        let mut out_normals = Vec::with_capacity(n_pix);
        let mut out_scores = Vec::with_capacity(n_pix);
        for st in &host_state {
            let sc = st.depth_score[1];
            let d = st.depth_score[0];
            if sc.is_finite() && d.is_finite() && d > 0.0 && sc >= min_keep {
                out_depth.push(d);
                out_normals.push([st.normal_pad[0], st.normal_pad[1], st.normal_pad[2]]);
                out_scores.push(sc);
            } else {
                out_depth.push(f32::NAN);
                out_normals.push([f32::NAN; 3]);
                out_scores.push(-1.0_f32);
            }
        }

        Ok(PatchMatchResult {
            width: ref_img.width(),
            height: ref_img.height(),
            depth: out_depth,
            normals: out_normals,
            scores: out_scores,
        })
    }

    /// GPU-accelerated multi-view geometric depth-map consistency filtering via `hephaestus-wgpu`.
    ///
    /// Uploads all views' depths, optional normals, and camera/pose metadata once, dispatches all
    /// views in a single batched command submission, and performs a single readback. Automatically
    /// delegates to CPU [`filter_depth_maps`] when `views.len() > 32`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if GPU allocation, dispatch, or readback fails.
    #[allow(clippy::too_many_lines)]
    pub fn filter_depth_maps<C: GpuProjectableCamera + Sync>(
        &self,
        views: &[DepthView<'_, C>],
        cfg: DepthFilterConfig,
    ) -> Result<Vec<Vec<f32>>> {
        if views.is_empty() {
            return Ok(Vec::new());
        }
        if views.len() > MAX_GPU_FILTER_VIEWS {
            return Ok(filter_depth_maps(views, cfg));
        }

        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let GpuMvsHostScratch {
            all_depths,
            all_normals,
            df_metas: metas,
            df_uniforms: uniforms,
            uniform_bytes,
            df_uniform_buf,
            ..
        } = &mut *scratch;
        let total_expected: usize = views
            .iter()
            .map(|v| (v.width as usize).saturating_mul(v.height as usize))
            .sum();
        all_depths.clear();
        all_depths.reserve(total_expected);
        all_normals.clear();
        all_normals.reserve(total_expected.max(1));
        metas.clear();
        metas.reserve(views.len());

        for v in views {
            let n_pix = (v.width as usize).saturating_mul(v.height as usize);
            let valid = v.width > 0 && v.height > 0 && v.depth.len() >= n_pix;
            let depth_off = u32::try_from(all_depths.len())
                .map_err(|_| TheiaError::Numerical("GPU depth buffer overflow"))?;
            let normal_off = u32::try_from(all_normals.len())
                .map_err(|_| TheiaError::Numerical("GPU normal buffer overflow"))?;
            let mut has_normals = 0u32;
            if valid {
                for &d in &v.depth[..n_pix] {
                    all_depths.push(if d.is_finite() && d > 0.0 { d } else { -1.0 });
                }
                if let Some(norms) = v.normals
                    && norms.len() >= n_pix
                {
                    has_normals = 1;
                    for &n in &norms[..n_pix] {
                        let ok = n[0].is_finite() && n[1].is_finite() && n[2].is_finite();
                        all_normals.push(if ok {
                            [n[0], n[1], n[2], 1.0]
                        } else {
                            [0.0; 4]
                        });
                    }
                }
            }
            metas.push(GpuDepthViewMeta {
                cam: v.cam.to_gpu_params(),
                r_row0_tx: [
                    v.pose.r[(0, 0)] as f32,
                    v.pose.r[(0, 1)] as f32,
                    v.pose.r[(0, 2)] as f32,
                    v.pose.t.x as f32,
                ],
                r_row1_ty: [
                    v.pose.r[(1, 0)] as f32,
                    v.pose.r[(1, 1)] as f32,
                    v.pose.r[(1, 2)] as f32,
                    v.pose.t.y as f32,
                ],
                r_row2_tz: [
                    v.pose.r[(2, 0)] as f32,
                    v.pose.r[(2, 1)] as f32,
                    v.pose.r[(2, 2)] as f32,
                    v.pose.t.z as f32,
                ],
                dims_offs: [
                    if valid { v.width } else { 0 },
                    if valid { v.height } else { 0 },
                    depth_off,
                    normal_off,
                ],
                flags_pad: [has_normals, 0, 0, 0],
            });
        }
        let total_valid_depth_len = all_depths.len();
        if total_valid_depth_len == 0 {
            return Ok(views
                .iter()
                .map(|v| vec![f32::NAN; (v.width as usize).saturating_mul(v.height as usize)])
                .collect());
        }
        if all_normals.is_empty() {
            all_normals.push([0.0; 4]);
        }

        let depths_buf = upload_pooled_slab(&self.device, all_depths)?;
        let normals_buf = upload_pooled_slab(&self.device, all_normals)?;
        let metas_buf = upload_pooled_slab(&self.device, metas)?;
        let out_all_buf = self
            .device
            .allocate_uninitialized_slab::<f32>(total_valid_depth_len)
            .map_err(|_| TheiaError::Numerical("GPU slab alloc of filtered depths failed"))?;

        let max_rel = cfg.max_rel_depth_err.max(1e-6) as f32;
        let max_reproj_sq = cfg.max_reproj_px.max(0.0).powi(2) as f32;
        let min_norm_cos = cfg.min_normal_cos as f32;
        let min_consistent = cfg.min_consistent_views.min(u32::MAX as usize) as u32;

        uniforms.clear();
        uniforms.reserve(views.len());
        for vi in 0..views.len() {
            uniforms.push(DepthFilterUniforms {
                indices: [vi as u32, views.len() as u32, min_consistent, 0],
                thresholds: [max_rel, max_reproj_sq, min_norm_cos, 0.0],
            });
        }
        let _ = write_dynamic_uniform_buffer(
            &self.device,
            "theia-mvs-df-uniforms",
            uniforms,
            self.uniform_stride_df,
            uniform_bytes,
            df_uniform_buf,
        );
        let Some((uniform_buf, _)) = df_uniform_buf.as_ref() else {
            return Err(TheiaError::Numerical("DepthFilter uniform buffer missing"));
        };
        let uniform_elem_size = NonZeroU64::new(core::mem::size_of::<DepthFilterUniforms>() as u64);

        let bind_group = self
            .device
            .inner()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("theia-mvs-df-bg"),
                layout: &self.df_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: depths_buf.logical_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: normals_buf.logical_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: metas_buf.logical_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_all_buf.logical_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: uniform_buf,
                            offset: 0,
                            size: uniform_elem_size,
                        }),
                    },
                ],
            });

        self.device
            .flush_batch()
            .map_err(|_| TheiaError::Numerical("hephaestus batch flush failed"))?;
        let mut encoder =
            self.device
                .inner()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("theia-mvs-df-encoder"),
                });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("theia-mvs-df-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.depth_filter);
            for (vi, meta) in metas.iter().enumerate() {
                if meta.dims_offs[0] == 0 || meta.dims_offs[1] == 0 {
                    continue;
                }
                let dyn_off = u32::try_from(vi * self.uniform_stride_df)
                    .map_err(|_| TheiaError::Numerical("DepthFilter uniform offset overflow"))?;
                pass.set_bind_group(0, &bind_group, &[dyn_off]);
                pass.dispatch_workgroups(
                    meta.dims_offs[0].div_ceil(WORKGROUP_SIZE),
                    meta.dims_offs[1].div_ceil(WORKGROUP_SIZE),
                    1,
                );
            }
        }
        self.device.queue().submit(Some(encoder.finish()));

        let host_all = self
            .device
            .download_owned(&out_all_buf)
            .map_err(|_| TheiaError::Numerical("GPU DepthFilter readback failed"))?;

        self.device.recycle_storage_buffer(depths_buf);
        self.device.recycle_storage_buffer(normals_buf);
        self.device.recycle_storage_buffer(metas_buf);
        self.device.recycle_storage_buffer(out_all_buf);

        let mut results = Vec::with_capacity(views.len());
        for (vi, v) in views.iter().enumerate() {
            let n_pix = (v.width as usize).saturating_mul(v.height as usize);
            if metas[vi].dims_offs[0] == 0 || metas[vi].dims_offs[1] == 0 {
                results.push(vec![f32::NAN; n_pix]);
                continue;
            }
            let off = metas[vi].dims_offs[2] as usize;
            let mut slice = Vec::with_capacity(n_pix);
            for &d in &host_all[off..off + n_pix] {
                slice.push(if d.is_finite() && d > 0.0 {
                    d
                } else {
                    f32::NAN
                });
            }
            results.push(slice);
        }
        Ok(results)
    }
}

/// Convenience wrapper that runs [`GpuMvsContext::patchmatch_mvs`] if a GPU context is supplied
/// and succeeds, otherwise falls back transparently to CPU [`patchmatch_mvs_with_workspace`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn patchmatch_mvs_gpu_or_cpu<C: GpuProjectableCamera + Sync, M: MaskPredicate + Sync>(
    gpu: Option<&GpuMvsContext>,
    cam: &C,
    ref_img: &GrayImage,
    ref_pose: &CameraPose,
    sources: &[SourceView<'_>],
    mask: &M,
    cfg: PatchMatchConfig,
    ws: &mut PatchMatchWorkspace,
) -> PatchMatchResult {
    if let Some(ctx) = gpu
        && let Ok(res) = ctx.patchmatch_mvs(cam, ref_img, ref_pose, sources, mask, cfg)
    {
        return res;
    }
    patchmatch_mvs_with_workspace(cam, ref_img, ref_pose, sources, mask, cfg, ws)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::patchmatch::patchmatch_mvs;
    use leto::Vector3;
    use theia_core::{DeterministicRng, FullFrame, so3_exp};

    fn synth_textured_plane_views<C: CameraModel<f64>>(
        cam: &C,
        w: u32,
        h: u32,
        plane_n: Vector3<f64>,
        plane_z0: f64,
        poses: &[CameraPose],
    ) -> Vec<GrayImage> {
        let n = plane_n.normalize();
        let d_plane = plane_z0 * n.z;
        let tex = |x: f64, y: f64| -> u8 {
            let v = 128.0
                + 45.0 * (x * 4.5).sin() * (y * 3.8).cos()
                + 35.0 * ((x + y) * 9.2).sin()
                + 25.0 * ((x - 1.3 * y) * 14.0).cos();
            v.round().clamp(10.0, 245.0) as u8
        };
        poses
            .iter()
            .map(|pose| {
                let inv_r = pose.r.transpose();
                let center = pose.center();
                let mut raw = vec![0u8; (w * h) as usize];
                for y in 0..h {
                    for x in 0..w {
                        if let Some(ray_c) = cam.unproject(Point2::new(f64::from(x), f64::from(y)))
                        {
                            let dir_w = inv_r * ray_c;
                            let denom = n.dot(dir_w);
                            if denom.abs() > 1e-6 {
                                let t = (d_plane - n.dot(center)) / denom;
                                if t > 0.1 {
                                    let pw = center + dir_w * t;
                                    raw[(y * w + x) as usize] = tex(pw.x, pw.y);
                                }
                            }
                        }
                    }
                }
                GrayImage::from_raw(w, h, raw).unwrap()
            })
            .collect()
    }

    #[test]
    fn gpu_patchmatch_recovers_slanted_plane_matching_cpu() {
        let Ok(ctx) = GpuMvsContext::try_new() else {
            return;
        };
        let cam = SimpleRadial::try_new(140.0, 48.0, 36.0, -0.04).unwrap();
        let (w, h) = (96u32, 72u32);
        let plane_n = Vector3::new(0.22, -0.15, -0.96).normalize();
        let plane_z0 = 4.0;
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.06, 0.0)),
                Vector3::new(0.35, 0.0, 0.02),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.06, 0.0)),
                Vector3::new(-0.35, 0.05, 0.01),
            ),
        ];
        let imgs = synth_textured_plane_views(&cam, w, h, plane_n, plane_z0, &poses);
        let sources = [
            SourceView {
                image: &imgs[1],
                pose: poses[1],
            },
            SourceView {
                image: &imgs[2],
                pose: poses[2],
            },
        ];
        let cfg = PatchMatchConfig {
            min_depth: 2.0,
            max_depth: 6.5,
            patch_radius: 3,
            iterations: 4,
            min_zncc: 0.7,
            seed: 77,
            ..PatchMatchConfig::default()
        };
        let gpu_res = ctx
            .patchmatch_mvs(&cam, &imgs[0], &poses[0], &sources, &FullFrame, cfg)
            .unwrap();
        let cpu_res = patchmatch_mvs(&cam, &imgs[0], &poses[0], &sources, &FullFrame, cfg);

        let d_plane = plane_z0 * plane_n.z;
        let mut gpu_errs = Vec::new();
        let mut cpu_errs = Vec::new();
        for y in 12..h - 12 {
            for x in 12..w - 12 {
                let idx = (y * w + x) as usize;
                let ray = cam
                    .unproject(Point2::new(f64::from(x), f64::from(y)))
                    .unwrap();
                let ray_z1 = ray * (1.0 / ray.z);
                let z_gt = d_plane / plane_n.dot(ray_z1);
                if gpu_res.depth[idx].is_finite() {
                    gpu_errs.push((f64::from(gpu_res.depth[idx]) - z_gt).abs());
                }
                if cpu_res.depth[idx].is_finite() {
                    cpu_errs.push((f64::from(cpu_res.depth[idx]) - z_gt).abs());
                }
            }
        }
        assert!(
            gpu_errs.len() > 2000,
            "expected high GPU coverage, got {}",
            gpu_errs.len()
        );
        gpu_errs.sort_by(f64::total_cmp);
        cpu_errs.sort_by(f64::total_cmp);
        let gpu_med = gpu_errs[gpu_errs.len() / 2];
        let cpu_med = cpu_errs[cpu_errs.len() / 2];
        assert!(
            gpu_med < 0.06,
            "GPU median depth error too high: {gpu_med:.4} (CPU={cpu_med:.4})"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn gpu_patchmatch_and_filter_work_with_fisheye_division_and_odd_dims() {
        let Ok(ctx) = GpuMvsContext::try_new() else {
            return;
        };
        let (w, h) = (53u32, 41u32); // Non-divisible-by-8 and non-divisible-by-4 dimensions.
        let plane_n = Vector3::new(0.1, -0.1, -0.99).normalize();
        let plane_z0 = 4.2;
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.05, 0.0)),
                Vector3::new(0.3, 0.0, 0.01),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.05, 0.0)),
                Vector3::new(-0.3, 0.02, 0.01),
            ),
        ];

        // 1. KannalaBrandtFisheye
        let kb = KannalaBrandtFisheye::try_new(90.0, 90.0, 26.5, 20.5, -0.04, 0.01, -0.002, 0.0)
            .unwrap();
        let imgs_kb = synth_textured_plane_views(&kb, w, h, plane_n, plane_z0, &poses);
        let srcs_kb = [
            SourceView {
                image: &imgs_kb[1],
                pose: poses[1],
            },
            SourceView {
                image: &imgs_kb[2],
                pose: poses[2],
            },
        ];
        let cfg = PatchMatchConfig {
            min_depth: 2.0,
            max_depth: 6.5,
            patch_radius: 3,
            iterations: 4,
            min_zncc: 0.65,
            seed: 19,
            ..PatchMatchConfig::default()
        };
        let kb_gpu = ctx
            .patchmatch_mvs(&kb, &imgs_kb[0], &poses[0], &srcs_kb, &FullFrame, cfg)
            .unwrap();
        let kb_valid = kb_gpu.depth.iter().filter(|d| d.is_finite()).count();
        assert!(kb_valid > 500, "fisheye GPU coverage too low: {kb_valid}");

        // Depth filter parity for KannalaBrandtFisheye
        let mut kb_depths = Vec::new();
        let d_plane = plane_z0 * plane_n.z;
        for pose in &poses {
            let mut d = vec![f32::NAN; (w * h) as usize];
            let inv_r = pose.r.transpose();
            let c = pose.center();
            for y in 0..h {
                for x in 0..w {
                    let ray = kb
                        .unproject(Point2::new(f64::from(x), f64::from(y)))
                        .unwrap();
                    let dir = inv_r * ray;
                    let t = (d_plane - plane_n.dot(c)) / plane_n.dot(dir);
                    let pw = c + dir * t;
                    d[(y * w + x) as usize] = pose.transform_point(pw).z as f32;
                }
            }
            kb_depths.push(d);
        }
        let kb_views: Vec<DepthView<'_, KannalaBrandtFisheye<f64>>> = poses
            .iter()
            .zip(&kb_depths)
            .map(|(&pose, d)| DepthView {
                cam: &kb,
                pose,
                width: w,
                height: h,
                depth: d,
                normals: None,
            })
            .collect();
        let kb_f_gpu = ctx
            .filter_depth_maps(&kb_views, DepthFilterConfig::default())
            .unwrap();
        let kb_f_cpu = filter_depth_maps(&kb_views, DepthFilterConfig::default());
        let mut kb_agreed = 0usize;
        for y in 8..h - 8 {
            for x in 8..w - 8 {
                let i = (y * w + x) as usize;
                assert!(kb_f_gpu[0][i].is_finite() && kb_f_cpu[0][i].is_finite());
                assert!((kb_f_gpu[0][i] - kb_f_cpu[0][i]).abs() < 2e-3);
                kb_agreed += 1;
            }
        }
        assert!(kb_agreed > 500);

        // 2. DivisionModel
        let dm = DivisionModel::try_new(95.0, 26.5, 20.5, -0.08).unwrap();
        let imgs_dm = synth_textured_plane_views(&dm, w, h, plane_n, plane_z0, &poses);
        let srcs_dm = [
            SourceView {
                image: &imgs_dm[1],
                pose: poses[1],
            },
            SourceView {
                image: &imgs_dm[2],
                pose: poses[2],
            },
        ];
        let dm_gpu = ctx
            .patchmatch_mvs(&dm, &imgs_dm[0], &poses[0], &srcs_dm, &FullFrame, cfg)
            .unwrap();
        let dm_valid = dm_gpu.depth.iter().filter(|d| d.is_finite()).count();
        assert!(dm_valid > 500, "division GPU coverage too low: {dm_valid}");

        let mut dm_depths = Vec::new();
        for pose in &poses {
            let mut d = vec![f32::NAN; (w * h) as usize];
            let inv_r = pose.r.transpose();
            let c = pose.center();
            for y in 0..h {
                for x in 0..w {
                    let ray = dm
                        .unproject(Point2::new(f64::from(x), f64::from(y)))
                        .unwrap();
                    let dir = inv_r * ray;
                    let t = (d_plane - plane_n.dot(c)) / plane_n.dot(dir);
                    let pw = c + dir * t;
                    d[(y * w + x) as usize] = pose.transform_point(pw).z as f32;
                }
            }
            dm_depths.push(d);
        }
        let dm_views: Vec<DepthView<'_, DivisionModel<f64>>> = poses
            .iter()
            .zip(&dm_depths)
            .map(|(&pose, d)| DepthView {
                cam: &dm,
                pose,
                width: w,
                height: h,
                depth: d,
                normals: None,
            })
            .collect();
        let dm_f_gpu = ctx
            .filter_depth_maps(&dm_views, DepthFilterConfig::default())
            .unwrap();
        let dm_f_cpu = filter_depth_maps(&dm_views, DepthFilterConfig::default());
        let mut dm_agreed = 0usize;
        for y in 8..h - 8 {
            for x in 8..w - 8 {
                let i = (y * w + x) as usize;
                assert!(dm_f_gpu[0][i].is_finite() && dm_f_cpu[0][i].is_finite());
                assert!((dm_f_gpu[0][i] - dm_f_cpu[0][i]).abs() < 2e-3);
                dm_agreed += 1;
            }
        }
        assert!(dm_agreed > 500);
    }

    #[test]
    fn gpu_depth_filter_rejects_uninvertible_barrel_distortion_corners_like_cpu() {
        let Ok(ctx) = GpuMvsContext::try_new() else {
            return;
        };
        // Strong negative k1 = -0.5 has folding radius r_u = 1/sqrt(1.5) ~= 0.816, rd_max ~= 0.544.
        // Corner pixel (0, 0) has rd = sqrt(2) * (16/16) = 1.414 > rd_max -> uninvertible!
        let cam = SimpleRadial::try_new(16.0, 16.0, 16.0, -0.5).unwrap();
        assert!(cam.unproject(Point2::new(0.0, 0.0)).is_none());
        let (w, h) = (32u32, 32u32);
        let d = vec![4.0_f32; (w * h) as usize];
        let views = [
            DepthView {
                cam: &cam,
                pose: CameraPose::identity(),
                width: w,
                height: h,
                depth: &d,
                normals: None,
            },
            DepthView {
                cam: &cam,
                pose: CameraPose::identity(),
                width: w,
                height: h,
                depth: &d,
                normals: None,
            },
        ];
        let cfg = DepthFilterConfig {
            min_consistent_views: 1,
            ..DepthFilterConfig::default()
        };
        let gpu_f = ctx.filter_depth_maps(&views, cfg).unwrap();
        let cpu_f = filter_depth_maps(&views, cfg);
        // Uninvertible corners must be rejected (NaN) on both GPU and CPU!
        assert!(!cpu_f[0][0].is_finite());
        assert!(
            !gpu_f[0][0].is_finite(),
            "GPU accepted uninvertible SimpleRadial corner: {}",
            gpu_f[0][0]
        );
        // Center pixel (16, 16) is well inside valid domain and must survive on both!
        let center = (16 * w + 16) as usize;
        assert!(cpu_f[0][center].is_finite() && gpu_f[0][center].is_finite());
    }

    #[test]
    fn gpu_boundary_handoff_16_vs_17_sources_and_32_vs_33_filter_views() {
        let Ok(ctx) = GpuMvsContext::try_new() else {
            return;
        };
        let cam = Pinhole::try_new(80.0, 80.0, 16.0, 16.0).unwrap();
        let (w, h) = (32u32, 32u32);
        let plane_n = Vector3::new(0.0, 0.0, -1.0);
        let poses: Vec<CameraPose> = (0..18)
            .map(|i| {
                CameraPose::new(
                    CameraPose::identity().r,
                    Vector3::new((f64::from(i) - 8.0) * 0.04, 0.0, 0.0),
                )
            })
            .collect();
        let imgs = synth_textured_plane_views(&cam, w, h, plane_n, 4.0, &poses);
        let all_srcs: Vec<SourceView<'_>> = (1..18)
            .map(|i| SourceView {
                image: &imgs[i],
                pose: poses[i],
            })
            .collect();
        let cfg = PatchMatchConfig {
            min_depth: 2.5,
            max_depth: 5.5,
            patch_radius: 2,
            iterations: 2,
            min_zncc: 0.6,
            seed: 5,
            ..PatchMatchConfig::default()
        };
        let r16 = ctx
            .patchmatch_mvs(&cam, &imgs[0], &poses[0], &all_srcs[..16], &FullFrame, cfg)
            .unwrap();
        let r17 = ctx
            .patchmatch_mvs(&cam, &imgs[0], &poses[0], &all_srcs[..17], &FullFrame, cfg)
            .unwrap();
        assert!(r16.depth.iter().filter(|d| d.is_finite()).count() > 200);
        assert!(r17.depth.iter().filter(|d| d.is_finite()).count() > 200);

        // 32 views (GPU path) vs 33 views (CPU delegation boundary)
        let d = vec![4.0_f32; 16 * 16];
        let views33: Vec<DepthView<'_, Pinhole<f64>>> = (0..33)
            .map(|_| DepthView {
                cam: &cam,
                pose: CameraPose::identity(),
                width: 16,
                height: 16,
                depth: &d,
                normals: None,
            })
            .collect();
        let f_cfg = DepthFilterConfig {
            min_consistent_views: 2,
            ..DepthFilterConfig::default()
        };
        let out32 = ctx.filter_depth_maps(&views33[..32], f_cfg).unwrap();
        let out33 = ctx.filter_depth_maps(&views33, f_cfg).unwrap();
        assert_eq!(out32.len(), 32);
        assert_eq!(out33.len(), 33);
        assert!((out32[0][8 * 16 + 8] - 4.0).abs() < 1e-3);
        assert!((out33[0][8 * 16 + 8] - 4.0).abs() < 1e-3);
    }

    #[test]
    fn gpu_depth_filter_matches_cpu_and_removes_floaters() {
        let Ok(ctx) = GpuMvsContext::try_new() else {
            return;
        };
        let cam = Pinhole::try_new(120.0, 120.0, 24.0, 24.0).unwrap();
        let (w, h) = (48u32, 48u32);
        let plane_z = 5.0_f64;
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.08, 0.0)),
                Vector3::new(0.4, 0.0, 0.02),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.08, 0.0)),
                Vector3::new(-0.4, 0.0, 0.02),
            ),
        ];

        let mut rng = DeterministicRng::new(0xDE74_F117);
        let mut depths = Vec::new();
        let mut is_floater = vec![false; (w * h) as usize];
        for (vi, pose) in poses.iter().enumerate() {
            let mut d = vec![f32::NAN; (w * h) as usize];
            let inv_r = pose.r.transpose();
            let c = pose.center();
            for y in 0..h {
                for x in 0..w {
                    let ray = cam
                        .unproject(Point2::new(f64::from(x), f64::from(y)))
                        .unwrap();
                    let dir = inv_r * ray;
                    let t = (plane_z - c.z) / dir.z;
                    let pw = c + dir * t;
                    let z_cam = pose.transform_point(pw).z;
                    let idx = (y * w + x) as usize;
                    if vi == 0 && (x % 5 == 0 && y % 5 == 0) {
                        d[idx] = (z_cam * (0.4 + 0.1 * rng.next_f64())) as f32;
                        is_floater[idx] = true;
                    } else {
                        d[idx] = z_cam as f32;
                    }
                }
            }
            depths.push(d);
        }

        let views: Vec<DepthView<'_, Pinhole<f64>>> = poses
            .iter()
            .zip(&depths)
            .map(|(&pose, d)| DepthView {
                cam: &cam,
                pose,
                width: w,
                height: h,
                depth: d,
                normals: None,
            })
            .collect();
        let cfg = DepthFilterConfig::default();
        let gpu_f = ctx.filter_depth_maps(&views, cfg).unwrap();
        let cpu_f = filter_depth_maps(&views, cfg);

        assert_eq!(gpu_f.len(), cpu_f.len());
        let mut floaters_removed = 0usize;
        let mut floaters_total = 0usize;
        let mut max_diff = 0.0_f32;
        let mut both_valid = 0usize;
        for y in 8..h - 8 {
            for x in 8..w - 8 {
                let idx = (y * w + x) as usize;
                if is_floater[idx] {
                    floaters_total += 1;
                    if !gpu_f[0][idx].is_finite() {
                        floaters_removed += 1;
                    }
                } else if gpu_f[0][idx].is_finite() && cpu_f[0][idx].is_finite() {
                    both_valid += 1;
                    max_diff = max_diff.max((gpu_f[0][idx] - cpu_f[0][idx]).abs());
                }
            }
        }
        assert!(floaters_total > 10);
        assert_eq!(floaters_removed, floaters_total);
        assert!(both_valid > 600);
        assert!(max_diff < 1e-3, "GPU vs CPU filter diff {max_diff}");
    }

    #[test]
    fn gpu_edge_cases_empty_and_tiny_inputs() {
        let Ok(ctx) = GpuMvsContext::try_new() else {
            return;
        };
        let cam = Pinhole::try_new(100.0, 100.0, 16.0, 16.0).unwrap();
        let tiny = GrayImage::try_new(2, 2).unwrap();
        let res = ctx
            .patchmatch_mvs(
                &cam,
                &tiny,
                &CameraPose::identity(),
                &[],
                &FullFrame,
                PatchMatchConfig::default(),
            )
            .unwrap();
        assert_eq!(res.depth.len(), 4);
        assert!(res.depth.iter().all(|d| !d.is_finite()));

        let empty_views: &[DepthView<'_, Pinhole<f64>>] = &[];
        let f_empty = ctx
            .filter_depth_maps(empty_views, DepthFilterConfig::default())
            .unwrap();
        assert!(f_empty.is_empty());

        // Verify fallback helper works with both `Some(&ctx)` and `None`.
        let mut ws = PatchMatchWorkspace::new();
        let fb_gpu = patchmatch_mvs_gpu_or_cpu(
            Some(&ctx),
            &cam,
            &tiny,
            &CameraPose::identity(),
            &[],
            &FullFrame,
            PatchMatchConfig::default(),
            &mut ws,
        );
        let fb_cpu = patchmatch_mvs_gpu_or_cpu(
            None,
            &cam,
            &tiny,
            &CameraPose::identity(),
            &[],
            &FullFrame,
            PatchMatchConfig::default(),
            &mut ws,
        );
        assert_eq!(fb_gpu.depth.len(), fb_cpu.depth.len());
    }

    #[test]
    fn gpu_depth_filter_brown_conrady_with_normals_matches_cpu() {
        let Ok(ctx) = GpuMvsContext::try_new() else {
            return;
        };
        let cam = BrownConrady::try_new(120.0, 118.0, 24.0, 24.0, -0.06, 0.01, 0.001, -0.001, 0.0)
            .unwrap();
        let (w, h) = (48u32, 48u32);
        let plane_z = 5.0_f64;
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.07, 0.0)),
                Vector3::new(0.35, 0.0, 0.01),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.07, 0.0)),
                Vector3::new(-0.35, 0.0, 0.01),
            ),
        ];
        let mut depths = Vec::new();
        let mut normals = Vec::new();
        let world_n = Vector3::new(0.0, 0.0, -1.0);
        for pose in &poses {
            let mut d = vec![f32::NAN; (w * h) as usize];
            let mut n = vec![[f32::NAN; 3]; (w * h) as usize];
            let inv_r = pose.r.transpose();
            let c = pose.center();
            let cam_n = pose.r * world_n;
            for y in 0..h {
                for x in 0..w {
                    let ray = cam
                        .unproject(Point2::new(f64::from(x), f64::from(y)))
                        .unwrap();
                    let dir = inv_r * ray;
                    let t = (plane_z - c.z) / dir.z;
                    let pw = c + dir * t;
                    let idx = (y * w + x) as usize;
                    d[idx] = pose.transform_point(pw).z as f32;
                    n[idx] = [cam_n.x as f32, cam_n.y as f32, cam_n.z as f32];
                }
            }
            depths.push(d);
            normals.push(n);
        }
        let views: Vec<DepthView<'_, BrownConrady<f64>>> = poses
            .iter()
            .enumerate()
            .map(|(i, &pose)| DepthView {
                cam: &cam,
                pose,
                width: w,
                height: h,
                depth: &depths[i],
                normals: Some(&normals[i]),
            })
            .collect();
        let cfg = DepthFilterConfig::default();
        let gpu_f = ctx.filter_depth_maps(&views, cfg).unwrap();
        let cpu_f = filter_depth_maps(&views, cfg);
        let mut agreed = 0usize;
        for y in 10..h - 10 {
            for x in 10..w - 10 {
                let idx = (y * w + x) as usize;
                assert!(
                    gpu_f[0][idx].is_finite() && cpu_f[0][idx].is_finite(),
                    "interior pixel ({x},{y}) should survive on both GPU and CPU"
                );
                assert!(
                    (gpu_f[0][idx] - cpu_f[0][idx]).abs() < 2e-3,
                    "BrownConrady GPU/CPU diff too large at ({x},{y})"
                );
                agreed += 1;
            }
        }
        assert!(agreed > 700);
    }

    #[test]
    fn gpu_camera_params_encode_all_five_models() {
        let p = Pinhole::try_new(100.0, 102.0, 50.0, 40.0)
            .unwrap()
            .to_gpu_params();
        assert_eq!(p.kind_pad[0], CAM_KIND_PINHOLE);
        let sr = SimpleRadial::try_new(100.0, 50.0, 40.0, -0.05)
            .unwrap()
            .to_gpu_params();
        assert_eq!(sr.kind_pad[0], CAM_KIND_SIMPLE_RADIAL);
        let bc = BrownConrady::try_new(100.0, 100.0, 50.0, 40.0, -0.1, 0.02, 0.001, -0.001, 0.0)
            .unwrap()
            .to_gpu_params();
        assert_eq!(bc.kind_pad[0], CAM_KIND_BROWN_CONRADY);
        let kb = KannalaBrandtFisheye::try_new(100.0, 100.0, 50.0, 40.0, 0.01, 0.0, 0.0, 0.0)
            .unwrap()
            .to_gpu_params();
        assert_eq!(kb.kind_pad[0], CAM_KIND_KANNALA_BRANDT);
        let dm = DivisionModel::try_new(100.0, 50.0, 40.0, -0.03)
            .unwrap()
            .to_gpu_params();
        assert_eq!(dm.kind_pad[0], CAM_KIND_DIVISION);
    }

    #[test]
    #[ignore = "live GPU vs CPU benchmark; run with --release --features gpu -- --ignored --nocapture"]
    #[allow(clippy::print_stdout)]
    fn bench_gpu_vs_cpu_patchmatch_320x240() {
        let ctx = GpuMvsContext::try_new().expect("GPU adapter required for benchmark");
        let cam = SimpleRadial::try_new(320.0, 160.0, 120.0, -0.04).unwrap();
        let (w, h) = (320u32, 240u32);
        let plane_n = Vector3::new(0.2, -0.15, -0.96).normalize();
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.06, 0.0)),
                Vector3::new(0.35, 0.0, 0.02),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.06, 0.0)),
                Vector3::new(-0.35, 0.05, 0.01),
            ),
        ];
        let imgs = synth_textured_plane_views(&cam, w, h, plane_n, 4.0, &poses);
        let sources = [
            SourceView {
                image: &imgs[1],
                pose: poses[1],
            },
            SourceView {
                image: &imgs[2],
                pose: poses[2],
            },
        ];
        let cfg = PatchMatchConfig {
            min_depth: 2.0,
            max_depth: 6.5,
            patch_radius: 3,
            iterations: 4,
            min_zncc: 0.6,
            seed: 42,
            ..PatchMatchConfig::default()
        };
        // Warmup GPU once.
        let _ = ctx
            .patchmatch_mvs(&cam, &imgs[0], &poses[0], &sources, &FullFrame, cfg)
            .unwrap();

        let t0 = std::time::Instant::now();
        let gpu_res = ctx
            .patchmatch_mvs(&cam, &imgs[0], &poses[0], &sources, &FullFrame, cfg)
            .unwrap();
        let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut ws = PatchMatchWorkspace::new();
        let t1 = std::time::Instant::now();
        let cpu_res = patchmatch_mvs_with_workspace(
            &cam, &imgs[0], &poses[0], &sources, &FullFrame, cfg, &mut ws,
        );
        let cpu_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let gpu_valid = gpu_res.depth.iter().filter(|d| d.is_finite()).count();
        let cpu_valid = cpu_res.depth.iter().filter(|d| d.is_finite()).count();
        println!(
            "[PatchMatch 320x240 2-src r=3 iter=4] GPU(hephaestus-wgpu)={gpu_ms:.2}ms ({gpu_valid} valid) | CPU(moirai)={cpu_ms:.2}ms ({cpu_valid} valid) | speedup={:.2}x",
            cpu_ms / gpu_ms.max(1e-6)
        );
        assert!(gpu_valid > 40_000 && cpu_valid > 40_000);
    }

    #[test]
    fn wgsl_shaders_validate_via_hephaestus_ssot() {
        use hephaestus_wgpu::{
            ShaderCapabilities, ShaderValidationCache, WgslTarget, validate_batch,
        };

        let pm_src = pm_photo_wgsl();
        let pm_gc_src = pm_gc_wgsl();
        let df_src = depth_filter_wgsl();
        let shaders = [
            ("theia-mvs-patchmatch", pm_src.as_str()),
            ("theia-mvs-patchmatch-gc", pm_gc_src.as_str()),
            ("theia-mvs-depth-filter", df_src.as_str()),
        ];

        let cache = ShaderValidationCache::new();
        let reports =
            validate_batch::<WgslTarget>(&shaders, ShaderCapabilities::baseline(), Some(&cache))
                .expect("theia-mvs WGSL shaders validate via hephaestus-wgpu");
        assert_eq!(reports.len(), 3);
        assert!(reports.iter().all(|r| r.entry_points >= 1));
        assert_eq!(cache.stats().entries, 3);

        // Second pass hits the zero-copy content-hashed cache without re-parsing.
        let cached =
            validate_batch::<WgslTarget>(&shaders, ShaderCapabilities::baseline(), Some(&cache))
                .expect("cached validation succeeds");
        assert_eq!(reports, cached);
        assert_eq!(cache.stats().hits, 3);
    }

    #[cfg(feature = "shader-validation")]
    #[test]
    fn wgsl_shaders_lower_via_hephaestus_portable_compute_targets() {
        use hephaestus_wgpu::{
            PortableComputeTargets, ShaderCapabilities, ShaderValidationCache, validate_batch,
        };

        let pm_src = pm_photo_wgsl();
        let pm_gc_src = pm_gc_wgsl();
        let df_src = depth_filter_wgsl();
        let shaders = [
            ("theia-mvs-patchmatch", pm_src.as_str()),
            ("theia-mvs-patchmatch-gc", pm_gc_src.as_str()),
            ("theia-mvs-depth-filter", df_src.as_str()),
        ];

        let cache = ShaderValidationCache::new();
        let caps = ShaderCapabilities::all_portable();
        let reports = validate_batch::<PortableComputeTargets>(&shaders, caps, Some(&cache))
            .expect("theia-mvs WGSL shaders lower to SPIR-V 1.3, HLSL SM 5.1/6.0, and MSL 2.3 via hephaestus-wgpu");
        assert_eq!(reports.len(), 3);
        for (label, report) in ["patchmatch", "patchmatch-gc", "depth-filter"]
            .into_iter()
            .zip(&reports)
        {
            assert!(report.spirv_words > 16, "{label} invalid SPIR-V output");
            assert!(report.hlsl_sm51_bytes > 0, "{label} empty HLSL SM 5.1");
            assert!(report.hlsl_sm60_bytes > 0, "{label} empty HLSL SM 6.0");
            assert!(report.msl_bytes > 0, "{label} empty MSL 2.3");
        }
        assert_eq!(cache.stats().entries, 3);

        let cached = validate_batch::<PortableComputeTargets>(&shaders, caps, Some(&cache))
            .expect("cached lowering succeeds");
        assert_eq!(reports, cached);
        assert_eq!(cache.stats().hits, 3);
    }

    #[test]
    fn gpu_patchmatch_slab_cache_reuse_matches_fresh_context() {
        let Ok(ctx) = GpuMvsContext::try_new() else {
            return;
        };
        let Ok(fresh_ctx) = GpuMvsContext::try_new() else {
            return;
        };
        let cam = Pinhole::try_new(110.0, 110.0, 32.0, 24.0).unwrap();
        let plane_n = Vector3::new(0.18, -0.12, -0.97).normalize();
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.05, 0.0)),
                Vector3::new(0.28, 0.0, 0.0),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.05, 0.0)),
                Vector3::new(-0.28, 0.0, 0.0),
            ),
        ];
        let cfg = PatchMatchConfig {
            min_depth: 2.0,
            max_depth: 6.0,
            patch_radius: 3,
            iterations: 2,
            min_zncc: 0.4,
            seed: 77,
            ..PatchMatchConfig::default()
        };
        let imgs_s = synth_textured_plane_views(&cam, 64, 48, plane_n, 4.0, &poses);
        let src_s = [
            SourceView {
                image: &imgs_s[1],
                pose: poses[1],
            },
            SourceView {
                image: &imgs_s[2],
                pose: poses[2],
            },
        ];
        // Reuse cached slabs 3x at same size, then larger, then smaller.
        let _r1 = ctx
            .patchmatch_mvs(&cam, &imgs_s[0], &poses[0], &src_s, &FullFrame, cfg)
            .unwrap();
        let _r2 = ctx
            .patchmatch_mvs(&cam, &imgs_s[0], &poses[0], &src_s, &FullFrame, cfg)
            .unwrap();
        let cam_l = Pinhole::try_new(130.0, 130.0, 40.0, 30.0).unwrap();
        let imgs_l = synth_textured_plane_views(&cam_l, 80, 60, plane_n, 4.0, &poses);
        let src_l = [
            SourceView {
                image: &imgs_l[1],
                pose: poses[1],
            },
            SourceView {
                image: &imgs_l[2],
                pose: poses[2],
            },
        ];
        let _rl = ctx
            .patchmatch_mvs(&cam_l, &imgs_l[0], &poses[0], &src_l, &FullFrame, cfg)
            .unwrap();
        let r_after = ctx
            .patchmatch_mvs(&cam, &imgs_s[0], &poses[0], &src_s, &FullFrame, cfg)
            .unwrap();
        let r_fresh = fresh_ctx
            .patchmatch_mvs(&cam, &imgs_s[0], &poses[0], &src_s, &FullFrame, cfg)
            .unwrap();
        for (&a, &b) in r_after.scores.iter().zip(&r_fresh.scores) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn gpu_patchmatch_geometric_matches_cpu() {
        let Ok(ctx) = GpuMvsContext::try_new() else {
            return;
        };
        let cam = Pinhole::try_new(110.0, 110.0, 32.0, 24.0).unwrap();
        let plane_n = Vector3::new(0.18, -0.12, -0.97).normalize();
        let poses = [
            CameraPose::identity(),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, -0.05, 0.0)),
                Vector3::new(0.28, 0.0, 0.0),
            ),
            CameraPose::new(
                so3_exp(Vector3::new(0.0, 0.05, 0.0)),
                Vector3::new(-0.28, 0.0, 0.0),
            ),
        ];
        let cfg = PatchMatchConfig {
            min_depth: 2.0,
            max_depth: 6.0,
            patch_radius: 3,
            iterations: 2,
            min_zncc: 0.4,
            seed: 77,
            ..PatchMatchConfig::default()
        };
        let imgs = synth_textured_plane_views(&cam, 64, 48, plane_n, 4.0, &poses);
        let sv = |i: usize| SourceView {
            image: &imgs[i],
            pose: poses[i],
        };
        let src_s = [sv(1), sv(2)];
        let r1 = ctx
            .patchmatch_mvs(&cam, &imgs[0], &poses[0], &src_s, &FullFrame, cfg)
            .unwrap();
        let d_src1 = ctx
            .patchmatch_mvs(&cam, &imgs[1], &poses[1], &[sv(0)], &FullFrame, cfg)
            .unwrap();
        let d_src2 = ctx
            .patchmatch_mvs(&cam, &imgs[2], &poses[2], &[sv(0)], &FullFrame, cfg)
            .unwrap();
        let gc_sources = [
            crate::patchmatch::GeometricSourceView {
                view: src_s[0],
                depth: &d_src1.depth,
            },
            crate::patchmatch::GeometricSourceView {
                view: src_s[1],
                depth: &d_src2.depth,
            },
        ];
        let pass = GeometricConsistencyPass {
            sources: &gc_sources,
            init: Some(&r1),
            config: crate::patchmatch::GeometricConsistencyConfig::default(),
        };
        let gc_gpu = ctx
            .patchmatch_mvs_geometric(&cam, sv(0), pass, &FullFrame, cfg)
            .unwrap();
        let gc_cpu =
            crate::patchmatch::patchmatch_mvs_geometric(&cam, sv(0), pass, &FullFrame, cfg);
        let (mut both_valid, mut sum_err) = (0usize, 0.0_f64);
        for (&dg, &dc) in gc_gpu.depth.iter().zip(&gc_cpu.depth) {
            if dg.is_finite() && dc.is_finite() {
                both_valid += 1;
                sum_err += f64::from((dg - dc).abs());
            }
        }
        assert!(both_valid > 1000, "both_valid={both_valid}");
        let mean_diff = sum_err / both_valid as f64;
        assert!(
            mean_diff < 0.08,
            "GPU vs CPU geometric PatchMatch diff={mean_diff:.4}"
        );
    }
}
