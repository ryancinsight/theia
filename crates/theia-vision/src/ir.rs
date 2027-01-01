//! Photogrammetry compute kernels built on Hephaestus Stage 3 (`hephaestus-ir 0.1.10`
//! via `hephaestus-wgpu 0.51.16`), emitting binary SPIR-V 1.3, WGSL, Apple Metal
//! MSL 2.3, DX12 HLSL SM 6.0, and NVIDIA PTX 7.8 directly over `mnemosyne-arena`
//! with **zero external shader-translator** dependencies.

pub use hephaestus_wgpu::ir::{
    AdaptiveKernelPlanner, AdaptiveKernelTuner, AdaptiveTunerStats, BinaryOp, BindingDecl,
    BindingId, BindingKind, BufferAccess, BuiltinId, CompareOp, CompiledArtifact,
    CompiledCacheStats, CompiledKernelCache, CompiledKernelKey, ComputeBuilder, ComputeModule,
    EmitWorkspace, FusedExprGraph, FusionPolicy, HlslTarget, Input, IrCapabilities, IrError,
    IrExpr, IrExprExt, IrModuleHash, IrScalar, IrTarget, IrType, KernelShapeHint,
    KernelSpecialization, LogicalOp, ModuleMetrics, MslTarget, MultiTargetReport, PtxTarget,
    ReduceOp, SPIRV_MAGIC, SPIRV_VERSION_1_3, ScalarType, SharedId, SpirvTarget, TypedValue,
    UnaryOp, UniformScalar, ValueId, VarId, WgslIrTarget, WorkgroupSize,
    build_box_filter_2d_f32_kernel, build_saxpy_f32_kernel, build_unary_map_f32_kernel,
    build_workgroup_reduce_sum_f32_kernel, compile_all_targets, synthesize_fused_elementwise,
    synthesize_fused_graph_elementwise, synthesize_fused_graph_map_reduce,
    synthesize_fused_map_reduce, verify_spirv_binary,
};
pub use hephaestus_wgpu::{
    DeviceProfile, MemoryRegulator, WgpuAdaptiveIrExecutor, WgpuDevice, WgpuIrCompiler,
    WgpuIrPipeline,
};

use eunomia::{Pod, Zeroable};

/// Uniform parameter block for [`build_depth_confidence_filter_kernel`] (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct DepthConfidenceFilterParams {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Minimum valid depth (inclusive).
    pub min_depth: f32,
    /// Maximum valid depth (inclusive).
    pub max_depth: f32,
    /// Minimum valid confidence / ZNCC score (inclusive).
    pub min_confidence: f32,
    /// Sentinel value written for rejected pixels (typically `0.0`).
    pub invalid_value: f32,
    /// Explicit padding to 32 bytes.
    pub pad0: u32,
    /// Explicit padding to 32 bytes.
    pub pad1: u32,
}

/// Build a 2-D photogrammetry depth-map confidence & range filter kernel in typed
/// `hephaestus-ir`.
///
/// For each pixel `(x, y)` in `0..width × 0..height`, keeps `depth[idx]` when
/// `min_depth <= depth <= max_depth && conf >= min_confidence`, and otherwise writes
/// `invalid_value`.
///
/// Bindings (`@group(0)`):
/// - `binding(0)`: `depth_in: array<f32>` (`ReadOnly`)
/// - `binding(1)`: `conf_in: array<f32>` (`ReadOnly`)
/// - `binding(2)`: `depth_out: array<f32>` (`ReadWrite`)
/// - `binding(3)`: `params: uniform DepthConfidenceFilterParams` (32 bytes)
///
/// # Errors
/// Returns [`IrError`] if workgroup dimensions are invalid.
pub fn build_depth_confidence_filter_kernel(
    workgroup_x: u32,
    workgroup_y: u32,
) -> core::result::Result<ComputeModule, IrError> {
    let mut b = ComputeBuilder::new(
        "depth_confidence_filter",
        WorkgroupSize::new_2d(workgroup_x, workgroup_y),
    );
    let depth_in = b.storage_buffer::<f32>("depth_in", 0, 0, BufferAccess::ReadOnly);
    let conf_in = b.storage_buffer::<f32>("conf_in", 0, 1, BufferAccess::ReadOnly);
    let depth_out = b.storage_buffer::<f32>("depth_out", 0, 2, BufferAccess::ReadWrite);
    let params = b.uniform_buffer(
        "params",
        0,
        3,
        &[
            ("width", IrType::Scalar(ScalarType::U32)),
            ("height", IrType::Scalar(ScalarType::U32)),
            ("min_depth", IrType::Scalar(ScalarType::F32)),
            ("max_depth", IrType::Scalar(ScalarType::F32)),
            ("min_confidence", IrType::Scalar(ScalarType::F32)),
            ("invalid_value", IrType::Scalar(ScalarType::F32)),
            ("pad0", IrType::Scalar(ScalarType::U32)),
            ("pad1", IrType::Scalar(ScalarType::U32)),
        ],
    );

    let gx = b.builtin(BuiltinId::GlobalIdX);
    let gy = b.builtin(BuiltinId::GlobalIdY);
    let width = b.load_uniform::<u32>(params, 0);
    let height = b.load_uniform::<u32>(params, 1);

    let oob_x = b.compare(CompareOp::Ge, gx, width);
    let oob_y = b.compare(CompareOp::Ge, gy, height);
    let oob = b.logical(LogicalOp::Or, oob_x, oob_y);
    b.if_then(oob, |b| {
        b.ret();
    });

    let row_off = b.mul(gy, width);
    let idx = b.add(row_off, gx);

    let d = b.load_storage::<f32>(depth_in, idx);
    let c = b.load_storage::<f32>(conf_in, idx);
    let min_d = b.load_uniform::<f32>(params, 2);
    let max_d = b.load_uniform::<f32>(params, 3);
    let min_c = b.load_uniform::<f32>(params, 4);
    let invalid_val = b.load_uniform::<f32>(params, 5);

    let ok_lo = b.compare(CompareOp::Ge, d, min_d);
    let ok_hi = b.compare(CompareOp::Le, d, max_d);
    let ok_conf = b.compare(CompareOp::Ge, c, min_c);
    let ok_depth = b.logical(LogicalOp::And, ok_lo, ok_hi);
    let keep = b.logical(LogicalOp::And, ok_depth, ok_conf);

    let filtered = b.select(keep, d, invalid_val);
    b.store_storage(depth_out, idx, filtered);
    b.build()
}

/// Build the 2-D grayscale clamped-border box filter kernel for photogrammetry
/// image pyramids and cost-volume smoothing.
///
/// # Errors
/// Returns [`IrError`] if workgroup dimensions are invalid.
pub fn build_image_box_filter_kernel(
    workgroup_x: u32,
    workgroup_y: u32,
) -> core::result::Result<ComputeModule, IrError> {
    build_box_filter_2d_f32_kernel(workgroup_x, workgroup_y)
}

/// Synthesize a **Themis**/**Mnemosyne**-specialized single-pass fused
/// photometric SSD (sum-of-squared-differences) map-reduce kernel in
/// `hephaestus-ir`.
///
/// Evaluates `sum((in_0[i] - in_1[i])^2)` using zero-sized monomorphized
/// [`IrExpr`] combinators and a shared-memory parallel tree reduction — eliminating
/// the intermediate difference/squared buffer across all five IR targets.
///
/// # Errors
/// Returns [`IrError`] if the specialized kernel fails IR validation.
pub fn build_adaptive_photometric_ssd_kernel(
    profile: Option<&DeviceProfile>,
    memory: Option<&dyn MemoryRegulator>,
    pixel_count: usize,
) -> core::result::Result<(KernelSpecialization, ComputeModule), IrError> {
    let hint = KernelShapeHint::map_reduce(pixel_count, 4).with_input_count(2);
    let spec = AdaptiveKernelPlanner::plan(profile, memory, hint);
    let expr = Input::<0, f32>::new().sub(Input::<1, f32>::new()).square();
    let module =
        synthesize_fused_map_reduce("photometric_ssd_reduce", expr, ReduceOp::Sum, 2, 0, spec)?;
    Ok((spec, module))
}

/// Direct-lowering catalog of `theia` photogrammetry IR kernels with reusable
/// `mnemosyne-arena` workspace and lock-sharded [`CompiledKernelCache`].
#[derive(Debug)]
pub struct PhotogrammetryIrCatalog {
    depth_confidence_filter: ComputeModule,
    image_box_filter: ComputeModule,
    workgroup_reduce_sum: ComputeModule,
    cache: CompiledKernelCache,
}

impl PhotogrammetryIrCatalog {
    /// Construct and validate the standard photogrammetry IR kernel catalog.
    ///
    /// # Errors
    /// Returns [`IrError`] if any kernel fails IR validation.
    pub fn new() -> core::result::Result<Self, IrError> {
        Ok(Self {
            depth_confidence_filter: build_depth_confidence_filter_kernel(8, 8)?,
            image_box_filter: build_image_box_filter_kernel(8, 8)?,
            workgroup_reduce_sum: build_workgroup_reduce_sum_f32_kernel(64)?,
            cache: CompiledKernelCache::new(),
        })
    }

    /// Borrow the depth-confidence filter IR module.
    #[inline]
    #[must_use]
    pub const fn depth_confidence_filter(&self) -> &ComputeModule {
        &self.depth_confidence_filter
    }

    /// Borrow the 2-D box filter IR module.
    #[inline]
    #[must_use]
    pub const fn image_box_filter(&self) -> &ComputeModule {
        &self.image_box_filter
    }

    /// Borrow the tiled shared-memory workgroup reduction IR module.
    #[inline]
    #[must_use]
    pub const fn workgroup_reduce_sum(&self) -> &ComputeModule {
        &self.workgroup_reduce_sum
    }

    /// Borrow the shared compiled-kernel cache.
    #[inline]
    #[must_use]
    pub const fn cache(&self) -> &CompiledKernelCache {
        &self.cache
    }

    /// Lower all catalog kernels across all five targets (SPIR-V 1.3, WGSL, MSL 2.3,
    /// HLSL SM 6.0, PTX 7.8) directly using `ws`.
    ///
    /// # Errors
    /// Returns [`IrError`] if any target emission fails.
    pub fn compile_all(
        &self,
        ws: &mut EmitWorkspace,
    ) -> core::result::Result<[MultiTargetReport; 3], IrError> {
        Ok([
            compile_all_targets(&self.depth_confidence_filter, ws)?,
            compile_all_targets(&self.image_box_filter, ws)?,
            compile_all_targets(&self.workgroup_reduce_sum, ws)?,
        ])
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;
    use hephaestus_wgpu::{ComputeDevice, wgpu};

    #[test]
    fn photogrammetry_ir_catalog_lowers_to_all_five_targets_directly() {
        let catalog = PhotogrammetryIrCatalog::new().unwrap();
        let mut ws = EmitWorkspace::with_capacity(1024, 8192);

        let reports = catalog.compile_all(&mut ws).unwrap();
        for rep in reports {
            assert!(rep.spirv_words > 24);
            assert!(rep.wgsl_bytes > 100);
            assert!(rep.msl_bytes > 100);
            assert!(rep.hlsl_bytes > 100);
            assert!(rep.ptx_bytes > 100);
        }

        // Verify zero-growth workspace reuse on repeated compilation
        let spv_cap = ws.spirv_capacity_words();
        let txt_cap = ws.text_capacity_bytes();
        let reports2 = catalog.compile_all(&mut ws).unwrap();
        assert_eq!(reports, reports2);
        assert_eq!(ws.spirv_capacity_words(), spv_cap);
        assert_eq!(ws.text_capacity_bytes(), txt_cap);

        // Verify lock-sharded cache hits
        let a1 = catalog
            .cache()
            .compile_cached::<SpirvTarget>(catalog.depth_confidence_filter(), &mut ws)
            .unwrap();
        let words = a1.as_spirv().unwrap();
        assert_eq!(words[0], SPIRV_MAGIC);
        verify_spirv_binary(words).unwrap();
        let a2 = catalog
            .cache()
            .compile_cached::<SpirvTarget>(catalog.depth_confidence_filter(), &mut ws)
            .unwrap();
        assert_eq!(a1, a2);
        assert_eq!(catalog.cache().stats().hits, 1);
    }

    #[test]
    fn live_gpu_depth_confidence_filter_matches_cpu_ground_truth() {
        let Ok(device) = WgpuDevice::try_default("theia-ir-depth-filter") else {
            return;
        };
        let catalog = PhotogrammetryIrCatalog::new().unwrap();
        let mut compiler = WgpuIrCompiler::new();
        let pipe = compiler
            .compile(&device, catalog.depth_confidence_filter())
            .unwrap();

        let (w, h) = (32usize, 24usize);
        let n = w * h;
        let depth_host: Vec<f32> = (0..n).map(|i| 0.5 + (i % 40) as f32 * 0.25).collect();
        let conf_host: Vec<f32> = (0..n).map(|i| ((i * 19) % 100) as f32 / 100.0).collect();
        let params = DepthConfidenceFilterParams {
            width: w as u32,
            height: h as u32,
            min_depth: 1.5,
            max_depth: 8.0,
            min_confidence: 0.55,
            invalid_value: -1.0,
            pad0: 0,
            pad1: 0,
        };
        let expected: Vec<f32> = depth_host
            .iter()
            .zip(&conf_host)
            .map(|(&d, &c)| {
                if d >= params.min_depth && d <= params.max_depth && c >= params.min_confidence {
                    d
                } else {
                    params.invalid_value
                }
            })
            .collect();

        let depth_buf = device.upload(&depth_host).unwrap();
        let conf_buf = device.upload(&conf_host).unwrap();
        let out_buf = device.alloc_zeroed::<f32>(n).unwrap();
        let u_bytes: &[u8] = eunomia::layout::cast_slice(core::slice::from_ref(&params));
        let u_buf = device.inner().create_buffer(&wgpu::BufferDescriptor {
            label: Some("depth-filter-params"),
            size: u_bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device.queue().write_buffer(&u_buf, 0, u_bytes);

        pipe.dispatch_sync(
            &device,
            &[depth_buf.raw(), conf_buf.raw(), out_buf.raw(), &u_buf],
            [(w as u32).div_ceil(8), (h as u32).div_ceil(8), 1],
        )
        .unwrap();

        let got = device.download_owned(&out_buf).unwrap();
        for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (g - e).abs() < 1e-6,
                "depth_confidence_filter mismatch at pixel {i}: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn adaptive_fused_photometric_ssd_lowers_and_matches_cpu_on_gpu() {
        let (spec, module) = build_adaptive_photometric_ssd_kernel(None, None, 4096).unwrap();
        assert!(spec.workgroup_size.x.is_power_of_two());
        let mut ws = EmitWorkspace::with_capacity(1024, 8192);
        let report = compile_all_targets(&module, &mut ws).unwrap();
        assert!(report.spirv_words > 32);
        assert!(report.wgsl_bytes > 100);
        assert!(report.msl_bytes > 100);
        assert!(report.hlsl_bytes > 100);
        assert!(report.ptx_bytes > 100);
        let spv = SpirvTarget::emit(&module, &mut ws).unwrap();
        verify_spirv_binary(spv).unwrap();

        let Ok(device) = WgpuDevice::try_default("theia-ir-adaptive-ssd") else {
            return;
        };
        let mut exec = WgpuAdaptiveIrExecutor::new();
        let expr = Input::<0, f32>::new().sub(Input::<1, f32>::new()).square();
        for n in [4096_usize, 4099_usize] {
            let ref_host: Vec<f32> = (0..n)
                .map(|i| 0.5 + 0.45 * (i as f32 * 0.0137).sin())
                .collect();
            let src_host: Vec<f32> = (0..n)
                .map(|i| 0.5 + 0.45 * (i as f32 * 0.0293).cos())
                .collect();
            let ref_buf = device.upload(&ref_host).unwrap();
            let src_buf = device.upload(&src_host).unwrap();
            let partials_buf = device.alloc_zeroed::<f32>(n).unwrap();

            let (_chosen, count) = exec
                .execute_fused_map_reduce(
                    &device,
                    "photometric_ssd_reduce",
                    expr,
                    ReduceOp::Sum,
                    &[&ref_buf, &src_buf],
                    &partials_buf,
                    &[],
                )
                .unwrap();
            let partials = device.download_owned(&partials_buf).unwrap();
            let gpu_ssd: f64 = partials[..count as usize]
                .iter()
                .map(|&v| f64::from(v))
                .sum();
            let cpu_ssd: f64 = ref_host
                .iter()
                .zip(&src_host)
                .map(|(&r, &s)| {
                    let d = f64::from(r) - f64::from(s);
                    d * d
                })
                .sum();
            let rel = (gpu_ssd - cpu_ssd).abs() / cpu_ssd.max(1.0);
            assert!(
                rel < 1e-5,
                "photometric SSD mismatch (n={n}): gpu={gpu_ssd} cpu={cpu_ssd} rel={rel}"
            );
        }
    }

    #[test]
    fn batched_photometric_normalization_and_dag_ssd_match_cpu_on_gpu() {
        let Ok(device) = WgpuDevice::try_default("theia-ir-batched-dag") else {
            return;
        };
        let n = 4099_usize;
        let ref_host: Vec<f32> = (0..n)
            .map(|i| 0.5 + 0.4 * (i as f32 * 0.0171).sin())
            .collect();
        let src_host: Vec<f32> = (0..n)
            .map(|i| 0.5 + 0.4 * (i as f32 * 0.0239).cos())
            .collect();
        let ref_buf = device.upload(&ref_host).unwrap();
        let src_buf = device.upload(&src_host).unwrap();
        let norm_ref_buf = device.alloc_zeroed::<f32>(n).unwrap();
        let norm_src_buf = device.alloc_zeroed::<f32>(n).unwrap();
        let partials_buf = device.alloc_zeroed::<f32>(n).unwrap();

        let pack2 = |gain: f32, bias: f32| -> [u8; 8] {
            let mut b = [0_u8; 8];
            b[0..4].copy_from_slice(&gain.to_le_bytes());
            b[4..8].copy_from_slice(&bias.to_le_bytes());
            b
        };
        let (g_ref, b_ref) = (1.15_f32, -0.08_f32);
        let (g_src, b_src) = (0.92_f32, 0.05_f32);
        let p_ref = pack2(g_ref, b_ref);
        let p_src = pack2(g_src, b_src);

        let affine = Input::<0, f32>::new()
            .mul(UniformScalar::<0, f32>::new())
            .add(UniformScalar::<1, f32>::new());
        let mut exec = WgpuAdaptiveIrExecutor::new();
        {
            let _batch = device.begin_batch();
            exec.execute_fused_elementwise_batched(
                &device,
                "photo_gain_bias",
                affine,
                &[&ref_buf],
                &norm_ref_buf,
                &p_ref,
            )
            .unwrap();
            exec.execute_fused_elementwise_batched(
                &device,
                "photo_gain_bias",
                affine,
                &[&src_buf],
                &norm_src_buf,
                &p_src,
            )
            .unwrap();
        }

        // Verify distinct pooled uniforms were retained safely through batch flush.
        let got_ref = device.download_owned(&norm_ref_buf).unwrap();
        let got_src = device.download_owned(&norm_src_buf).unwrap();
        for i in 0..n {
            let exp_ref = f64::from(ref_host[i]) * f64::from(g_ref) + f64::from(b_ref);
            let exp_src = f64::from(src_host[i]) * f64::from(g_src) + f64::from(b_src);
            assert!((f64::from(got_ref[i]) - exp_ref).abs() <= 1e-5);
            assert!((f64::from(got_src[i]) - exp_src).abs() <= 1e-5);
        }

        // Dynamic DAG map-reduce SSD over the batched normalized buffers.
        let mut g = FusedExprGraph::<f32>::new();
        let a = g.input(0);
        let b = g.input(1);
        let diff = g.binary(BinaryOp::Sub, a, b);
        let sq = g.binary(BinaryOp::Mul, diff, diff);
        let (_spec, count) = exec
            .execute_fused_graph_map_reduce(
                &device,
                "dag_norm_ssd",
                &g,
                sq,
                ReduceOp::Sum,
                &[&norm_ref_buf, &norm_src_buf],
                &partials_buf,
                &[],
            )
            .unwrap();
        let partials = device.download_owned(&partials_buf).unwrap();
        let gpu_ssd: f64 = partials[..count as usize]
            .iter()
            .map(|&v| f64::from(v))
            .sum();
        let cpu_ssd: f64 = (0..n)
            .map(|i| {
                let er = f64::from(ref_host[i]) * f64::from(g_ref) + f64::from(b_ref);
                let es = f64::from(src_host[i]) * f64::from(g_src) + f64::from(b_src);
                let d = er - es;
                d * d
            })
            .sum();
        let rel = (gpu_ssd - cpu_ssd).abs() / cpu_ssd.max(1.0);
        assert!(
            rel <= 1e-5,
            "batched DAG photometric SSD mismatch: gpu={gpu_ssd} cpu={cpu_ssd} rel={rel}"
        );
    }
}
