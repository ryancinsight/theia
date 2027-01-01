//! Heterogeneous multi-accelerator photogrammetry pipeline routing backed by
//! Hephaestus Stage 2 (`hephaestus-wgpu 0.51.4` / `hephaestus-core 0.53.2`).
//!
//! Routes the seven canonical photogrammetry stages across CPUs, discrete and
//! integrated GPUs (CUDA, `ROCm`, Vulkan, Metal, DX12), NPUs, TPUs, FPGAs, DSPs,
//! and custom AI ASICs using zero-sized monomorphized policies, shared
//! memory-domain pressure shedding, telemetry-epoch invalidation, and bounded
//! decision caching.

use std::sync::Arc;

pub use hephaestus_wgpu::{
    AcceleratorRouteRegistry, AcceleratorTopology, AdaptiveDispatchRegulator,
    CustomAcceleratorProperties, CustomAcceleratorTopology, DeviceInfo, DeviceKind, DeviceKindSet,
    DeviceLimits, DeviceLocality, DeviceProfile, DeviceVendor, DispatchProfile, DispatchTelemetry,
    ExecutionModel, ExecutionModelSet, HeterogeneousRouter, InterconnectKind, LaunchOverhead,
    LocalityFirstPolicy, LowLatencyPolicy, LowPowerPolicy, MemoryDomainId, MemoryDomainPolicy,
    MemoryPressure, MemoryProfile, MemoryRegulator, MoiraiDispatchExecutor, NpuDeviceProperties,
    NpuTopology, PciBusId, PipelineRoutePlan, PrecisionSet, RouteCacheStats, RouteConstraints,
    RoutingPolicy, StageAssignment, StageSpec, SystemMemoryRegulator, ThroughputPolicy,
    TransferPlan, WgpuDevice, WorkloadKind, WorkloadKindSet,
};

/// Canonical seven-stage photogrammetry execution graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum PhotogrammetryStage {
    /// Image decoding, color conversion, pyramids, and distortion correction.
    ImagePreprocess = 0,
    /// Classical or learned (SuperPoint/XFeat/ALIKED) keypoint extraction.
    FeatureExtraction = 1,
    /// Descriptor matching and learned matcher (`LightGlue`) inference.
    FeatureMatching = 2,
    /// Geometric verification, `PnP`, and incremental pose estimation.
    SparseSfmPose = 3,
    /// High-precision (`f64`) Schur bundle adjustment and intrinsics refinement.
    BundleAdjustment = 4,
    /// Slanted-plane `PatchMatch` MVS depth estimation and multi-view filtering.
    DenseMvs = 5,
    /// Sparse TSDF fusion, `gaia` mesh cleanup, UV parameterization, and baking.
    MeshAndTexture = 6,
}

impl PhotogrammetryStage {
    /// All seven stages in canonical topological order.
    pub const ALL: [Self; 7] = [
        Self::ImagePreprocess,
        Self::FeatureExtraction,
        Self::FeatureMatching,
        Self::SparseSfmPose,
        Self::BundleAdjustment,
        Self::DenseMvs,
        Self::MeshAndTexture,
    ];

    /// Numeric stage identifier (`0..=6`).
    #[must_use]
    pub const fn id(self) -> u32 {
        self as u32
    }

    /// Build a [`StageSpec`] encoding the natural precision, workload class,
    /// and dynamic-shape constraints of this photogrammetry stage.
    #[must_use]
    pub fn default_spec(
        self,
        work_items: usize,
        estimated_transfer_bytes: u64,
        predecessors: Vec<usize>,
    ) -> StageSpec {
        let (workload, constraints) = match self {
            Self::ImagePreprocess | Self::MeshAndTexture => (
                WorkloadKind::GeneralCompute,
                RouteConstraints::new()
                    .with_required_precision(PrecisionSet::F32)
                    .with_dynamic_shapes(true),
            ),
            Self::FeatureExtraction => (
                WorkloadKind::QuantizedInference,
                RouteConstraints::new().with_dynamic_shapes(false),
            ),
            Self::FeatureMatching => (
                WorkloadKind::TensorContraction,
                RouteConstraints::new().with_dynamic_shapes(false),
            ),
            Self::SparseSfmPose => (
                WorkloadKind::SparseLinearAlgebra,
                RouteConstraints::new()
                    .with_required_precision(PrecisionSet::F64)
                    .with_dynamic_shapes(true),
            ),
            Self::BundleAdjustment => (
                WorkloadKind::DenseLinearAlgebra,
                RouteConstraints::new()
                    .with_required_precision(PrecisionSet::F64)
                    .with_dynamic_shapes(true),
            ),
            Self::DenseMvs => (
                WorkloadKind::StencilPde,
                RouteConstraints::new()
                    .with_required_precision(PrecisionSet::F32)
                    .with_dynamic_shapes(false),
            ),
        };
        StageSpec::new(self.id(), workload, work_items)
            .with_transfer_bytes(estimated_transfer_bytes)
            .with_constraints(constraints)
            .with_predecessors(predecessors)
    }
}

/// High-level heterogeneous router for `theia` photogrammetry pipelines.
pub struct PhotogrammetryRouter {
    inner: HeterogeneousRouter,
    memory: Arc<dyn MemoryRegulator>,
    dispatch: Arc<AdaptiveDispatchRegulator>,
}

impl std::fmt::Debug for PhotogrammetryRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhotogrammetryRouter")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl PhotogrammetryRouter {
    /// Discover all live WGPU adapters on the current host (Metal, Vulkan, or
    /// DX12 when `gpu-dx12` is enabled) alongside the host CPU device.
    #[must_use]
    pub fn discover_host() -> Self {
        let mut registry =
            AcceleratorRouteRegistry::from_profiles(WgpuDevice::enumerate_device_profiles());
        let cpu_info = DeviceInfo {
            backend: "host",
            name: "Host CPU".to_owned(),
            vendor: DeviceVendor::HostCpu,
            vendor_id: None,
            device_id: None,
            kind: DeviceKind::Cpu,
            pci_bus_id: None,
            backend_ordinal: 0,
            driver: None,
        };
        let cpu_memory = MemoryProfile::from_device_info(&cpu_info, None);
        let cpu_dispatch = DispatchProfile::from_device_info(&cpu_info, None);
        let cpu_profile = DeviceProfile {
            info: cpu_info,
            topology: None,
            memory: cpu_memory,
            dispatch: cpu_dispatch,
            limits: None,
        };
        registry.register(cpu_profile, None);
        Self::from_registry(registry)
    }

    /// Construct a router from an explicit [`AcceleratorRouteRegistry`].
    #[must_use]
    pub fn from_registry(registry: AcceleratorRouteRegistry) -> Self {
        let memory: Arc<dyn MemoryRegulator> =
            Arc::new(SystemMemoryRegulator::from_profiles(registry.profiles()));
        let dispatch = Arc::new(AdaptiveDispatchRegulator::new());
        Self::with_regulators(registry, memory, dispatch)
    }

    /// Construct a router sharing caller-owned memory and dispatch regulators.
    #[must_use]
    pub fn with_regulators(
        registry: AcceleratorRouteRegistry,
        memory: Arc<dyn MemoryRegulator>,
        dispatch: Arc<AdaptiveDispatchRegulator>,
    ) -> Self {
        let inner = HeterogeneousRouter::with_regulators(
            registry,
            Arc::clone(&memory),
            Arc::clone(&dispatch),
        );
        Self {
            inner,
            memory,
            dispatch,
        }
    }

    /// Register an external accelerator (e.g. CUDA, `ROCm`, NPU, TPU, FPGA, DSP,
    /// or custom AI ASIC) and return its assigned device index.
    pub fn register_external_accelerator(
        &mut self,
        profile: DeviceProfile,
        weight_override: Option<u64>,
    ) -> usize {
        let mut registry = self.inner.registry().clone();
        let idx = registry.register(profile, weight_override);
        self.inner = HeterogeneousRouter::with_regulators(
            registry,
            Arc::clone(&self.memory),
            Arc::clone(&self.dispatch),
        );
        idx
    }

    /// Register a symmetric direct peer-to-peer link between devices `a` and
    /// `b` (e.g. `NVLink`, xGMI, ICI, or CXL).
    pub fn register_peer_link(&mut self, a: usize, b: usize) -> bool {
        let mut registry = self.inner.registry().clone();
        let ok = registry.register_peer_link(a, b);
        if ok {
            self.inner = HeterogeneousRouter::with_regulators(
                registry,
                Arc::clone(&self.memory),
                Arc::clone(&self.dispatch),
            );
        }
        ok
    }

    /// Route an arbitrary photogrammetry stage graph using policy `P` and the
    /// bounded decision cache.
    #[must_use]
    pub fn plan_pipeline<P: RoutingPolicy>(&self, stages: &[StageSpec]) -> PipelineRoutePlan {
        self.inner.route_pipeline_cached::<P>(stages)
    }

    /// Build and route the canonical seven-stage photogrammetry pipeline.
    #[must_use]
    pub fn plan_default_pipeline<P: RoutingPolicy>(
        &self,
        work_items: usize,
        estimated_transfer_bytes: u64,
    ) -> PipelineRoutePlan {
        let stages: Vec<StageSpec> = PhotogrammetryStage::ALL
            .iter()
            .enumerate()
            .map(|(idx, &stage)| {
                let preds = if idx == 0 { Vec::new() } else { vec![idx - 1] };
                let xfer = if idx == 0 {
                    0
                } else {
                    estimated_transfer_bytes
                };
                stage.default_spec(work_items, xfer, preds)
            })
            .collect();
        self.plan_pipeline::<P>(&stages)
    }

    /// Record runtime execution telemetry and invalidate stale cached routes.
    pub fn record_telemetry(&self, sample: DispatchTelemetry) {
        self.inner.record_telemetry(sample);
    }

    /// Snapshot cache statistics from the underlying router.
    #[must_use]
    pub fn cache_stats(&self) -> RouteCacheStats {
        self.inner.cache_stats()
    }

    /// Borrow the underlying [`HeterogeneousRouter`].
    #[must_use]
    pub const fn router(&self) -> &HeterogeneousRouter {
        &self.inner
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use core::num::{NonZeroU32, NonZeroU64};

    fn synth_profile(
        backend: &'static str,
        name: &str,
        vendor: DeviceVendor,
        kind: DeviceKind,
        pci: Option<&str>,
        ordinal: usize,
        total_bytes: u64,
    ) -> DeviceProfile {
        let info = DeviceInfo {
            backend,
            name: name.to_owned(),
            vendor,
            vendor_id: None,
            device_id: None,
            kind,
            pci_bus_id: pci.and_then(PciBusId::parse),
            backend_ordinal: ordinal,
            driver: None,
        };
        let topology = match kind {
            DeviceKind::Fpga | DeviceKind::Dsp | DeviceKind::Asic => {
                Some(AcceleratorTopology::Custom(
                    CustomAcceleratorTopology::from_provider(CustomAcceleratorProperties {
                        compute_units: NonZeroU32::new(8),
                        on_chip_sram_bytes: NonZeroU64::new(64 * 1024 * 1024),
                        memory_tier: MemoryProfile::from_device_info(&info, None).primary_tier,
                        memory_bytes: NonZeroU64::new(total_bytes),
                    }),
                ))
            }
            DeviceKind::Npu => Some(AcceleratorTopology::Npu(NpuTopology::from_provider(
                NpuDeviceProperties {
                    compute_cores: NonZeroU32::new(16),
                    matrix_tile_width: NonZeroU32::new(64),
                    on_chip_sram_bytes: NonZeroU64::new(32 * 1024 * 1024),
                    memory_tier: MemoryProfile::from_device_info(&info, None).primary_tier,
                    memory_bytes: NonZeroU64::new(total_bytes),
                },
            ))),
            _ => None,
        };
        let mut memory = MemoryProfile::from_device_info(&info, topology.as_ref());
        memory.total_bytes = Some(total_bytes);
        let dispatch = DispatchProfile::from_device_info(&info, topology.as_ref());
        DeviceProfile {
            info,
            topology,
            memory,
            dispatch,
            limits: None,
        }
    }

    fn seven_device_router() -> (PhotogrammetryRouter, Arc<SystemMemoryRegulator>) {
        let mut reg = AcceleratorRouteRegistry::new();
        // 0: CUDA discrete GPU
        let cuda0 = reg.register(
            synth_profile(
                "cuda",
                "RTX 5090",
                DeviceVendor::Nvidia,
                DeviceKind::DiscreteGpu,
                Some("0000:01:00.0"),
                0,
                32 * 1024 * 1024 * 1024,
            ),
            Some(4_000),
        );
        // 1: DX12 integrated GPU (HOST_UNIFIED)
        reg.register(
            synth_profile(
                "wgpu-dx12",
                "Intel Arc iGPU",
                DeviceVendor::Intel,
                DeviceKind::IntegratedGpu,
                None,
                0,
                16 * 1024 * 1024 * 1024,
            ),
            Some(800),
        );
        // 2: NPU (HOST_UNIFIED)
        reg.register(
            synth_profile(
                "npu",
                "Intel AI Boost",
                DeviceVendor::Intel,
                DeviceKind::Npu,
                None,
                0,
                16 * 1024 * 1024 * 1024,
            ),
            Some(1_200),
        );
        // 3: TPU
        let tpu0 = reg.register(
            synth_profile(
                "pjrt",
                "TPU v5e",
                DeviceVendor::Google,
                DeviceKind::Tpu,
                None,
                0,
                256 * 1024 * 1024 * 1024,
            ),
            Some(8_000),
        );
        // 4: FPGA
        reg.register(
            synth_profile(
                "xrt",
                "Alveo U250",
                DeviceVendor::Xilinx,
                DeviceKind::Fpga,
                Some("0000:06:00.0"),
                0,
                64 * 1024 * 1024 * 1024,
            ),
            Some(1_600),
        );
        // 5: AI ASIC
        reg.register(
            synth_profile(
                "neuron",
                "Trainium 2",
                DeviceVendor::Amazon,
                DeviceKind::Asic,
                None,
                0,
                96 * 1024 * 1024 * 1024,
            ),
            Some(6_000),
        );
        // 6: Host CPU (HOST_UNIFIED)
        reg.register(
            synth_profile(
                "host",
                "Host CPU",
                DeviceVendor::HostCpu,
                DeviceKind::Cpu,
                None,
                0,
                64 * 1024 * 1024 * 1024,
            ),
            Some(300),
        );
        let _ = (cuda0, tpu0);

        let memory = Arc::new(SystemMemoryRegulator::new());
        memory.register_domain(
            MemoryDomainId::HOST_UNIFIED,
            MemoryDomainPolicy {
                soft_limit_bytes: 512,
                hard_limit_bytes: 1_024,
            },
        );
        let dispatch = Arc::new(AdaptiveDispatchRegulator::new());
        let router = PhotogrammetryRouter::with_regulators(reg, Arc::clone(&memory) as _, dispatch);
        (router, memory)
    }

    #[test]
    fn discover_host_enumerates_cpu_and_live_adapters_and_caches() {
        let router = PhotogrammetryRouter::discover_host();
        assert!(!router.router().registry().is_empty());
        assert!(
            router
                .router()
                .registry()
                .profiles()
                .iter()
                .any(|p| p.info.kind.is_cpu())
        );

        let first = router.plan_default_pipeline::<ThroughputPolicy>(32_768, 4 * 1024 * 1024);
        assert_eq!(first.assignments.len(), 7);
        assert!(!first.cache_hit);

        let second = router.plan_default_pipeline::<ThroughputPolicy>(32_768, 4 * 1024 * 1024);
        assert!(second.cache_hit);
        assert_eq!(router.cache_stats().hits, 1);
    }

    #[test]
    fn seven_device_topology_routes_all_policies_and_respects_f64_and_pressure() {
        let (mut router, memory) = seven_device_router();

        // Throughput pipeline routes all 7 stages and keeps F64 BA strictly on CUDA (0) or CPU (6).
        let tp = router.plan_default_pipeline::<ThroughputPolicy>(65_536, 4 * 1024 * 1024);
        assert_eq!(tp.assignments.len(), 7);
        let ba_kind = router.router().registry().profiles()[tp.assignments[4].device_index]
            .info
            .kind;
        assert!(matches!(ba_kind, DeviceKind::DiscreteGpu | DeviceKind::Cpu));

        // LowPower prefers unified low-power accelerators (iGPU / NPU) for feature extraction.
        let fe_only = vec![PhotogrammetryStage::FeatureExtraction.default_spec(8_192, 0, vec![])];
        let lp = router.plan_pipeline::<LowPowerPolicy>(&fe_only);
        let lp_kind = router.router().registry().profiles()[lp.assignments[0].device_index]
            .info
            .kind;
        assert!(lp_kind.is_low_power_accelerator());

        // LowLatency picks CPU for tiny dynamic preprocessing.
        let tiny = vec![PhotogrammetryStage::ImagePreprocess.default_spec(32, 0, vec![])];
        let ll = router.plan_pipeline::<LowLatencyPolicy>(&tiny);
        assert_eq!(
            router.router().registry().profiles()[ll.assignments[0].device_index]
                .info
                .kind,
            DeviceKind::Cpu
        );

        // LocalityFirst avoids PCIe ping-pong across a heavy CUDA pipeline.
        let loc = router.plan_default_pipeline::<LocalityFirstPolicy>(32_768, 128 * 1024 * 1024);
        assert_eq!(loc.assignments.len(), 7);
        assert_eq!(
            loc.assignments[3].device_index,
            loc.assignments[4].device_index
        );

        // Driving HOST_UNIFIED to Critical sheds iGPU, NPU, and CPU together.
        let _hold = memory
            .admit_allocation(
                MemoryDomainId::HOST_UNIFIED,
                router.router().registry().profiles()[6].memory.primary_tier,
                1_024,
            )
            .unwrap();
        let shed = router.plan_pipeline::<LowPowerPolicy>(&fe_only);
        assert!(!shed.cache_hit);
        assert!(
            !router.router().registry().profiles()[shed.assignments[0].device_index]
                .memory
                .locality
                .unified_with_host
        );

        // Register explicit peer link between CUDA (0) and TPU (3) -> DirectPeer.
        assert!(router.register_peer_link(0, 3));
        assert_eq!(
            router.router().registry().transfer_plan(0, 3).path,
            InterconnectKind::DirectPeer
        );

        // Recording telemetry invalidates cache via epoch bump.
        let before_misses = router.cache_stats().misses;
        router.record_telemetry(DispatchTelemetry {
            device_index: 0,
            kind: WorkloadKind::GeneralCompute,
            items_processed: 0,
            elapsed_nanos: 0,
            failed: true,
        });
        let _after = router.plan_pipeline::<LowPowerPolicy>(&fe_only);
        assert_eq!(router.cache_stats().misses, before_misses + 1);
    }

    #[test]
    fn explicit_tpu_fpga_asic_and_zst_executor_contracts() {
        assert_eq!(std::mem::size_of::<MoiraiDispatchExecutor>(), 0);

        let (router, _memory) = seven_device_router();

        // TPU (index 3) wins large tensor contraction under ThroughputPolicy.
        let tpu_stage = vec![
            StageSpec::new(10, WorkloadKind::TensorContraction, 65_536).with_constraints(
                RouteConstraints::new().with_required_precision(PrecisionSet::BF16),
            ),
        ];
        let tpu_plan = router.plan_pipeline::<ThroughputPolicy>(&tpu_stage);
        assert_eq!(tpu_plan.assignments.len(), 1);
        assert_eq!(
            router.router().registry().profiles()[tpu_plan.assignments[0].device_index]
                .info
                .kind,
            DeviceKind::Tpu
        );

        // FPGA (index 4) selected under ExecutionModelSet::DATAFLOW + DeviceKindSet::FPGA.
        let fpga_stage = vec![
            StageSpec::new(11, WorkloadKind::StencilPde, 32_768).with_constraints(
                RouteConstraints::new()
                    .with_allowed_execution_models(ExecutionModelSet::DATAFLOW)
                    .with_allowed_kinds(DeviceKindSet::FPGA),
            ),
        ];
        let fpga_plan = router.plan_pipeline::<ThroughputPolicy>(&fpga_stage);
        assert_eq!(fpga_plan.assignments.len(), 1);
        assert_eq!(
            router.router().registry().profiles()[fpga_plan.assignments[0].device_index]
                .info
                .kind,
            DeviceKind::Fpga
        );
        assert!(!fpga_plan.assignments[0].fell_back);

        // ASIC (index 5) selected for GraphExecutable + DeviceKindSet::ASIC.
        let asic_stage = vec![
            StageSpec::new(12, WorkloadKind::GraphExecutable, 32_768)
                .with_constraints(RouteConstraints::new().with_allowed_kinds(DeviceKindSet::ASIC)),
        ];
        let asic_plan = router.plan_pipeline::<ThroughputPolicy>(&asic_stage);
        assert_eq!(asic_plan.assignments.len(), 1);
        assert_eq!(
            router.router().registry().profiles()[asic_plan.assignments[0].device_index]
                .info
                .kind,
            DeviceKind::Asic
        );
        assert!(!asic_plan.assignments[0].fell_back);
    }
}
