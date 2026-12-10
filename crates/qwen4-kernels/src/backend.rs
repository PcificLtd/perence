//! Compute backend abstraction, GB10 L2 persistence window configuration, exact CPU reference
//! backend, and native Rust CUDA Driver API / `cuBLASLt` / `cutile-rs` hooks
//! (`#[cfg(feature = "cuda")]`).

use qwen4_core::{
    GB10_L2_CACHE_BYTES, GB10_MAX_PERSISTING_L2_BYTES, GB10_SHARED_MEM_PER_SM_BYTES, GB10_SM_COUNT,
    HardwareProfile, RTX_PRO_6000_L2_CACHE_BYTES, RTX_PRO_6000_MAX_PERSISTING_L2_BYTES,
    RTX5090_L2_CACHE_BYTES, RTX5090_MAX_PERSISTING_L2_BYTES,
};

use crate::fused_ops::{
    LinearAttnBf16Io, LinearAttnIo, LinearAttnParams, Nvfp4WeightView, PartialRopeKvIo,
    PartialRopeKvParams, PleGateParams, QsaSparseAttnIo, QsaSparseAttnParams, RmsNormHcMixParams,
    fused_linear_attn_step, fused_linear_attn_step_bf16_state, fused_partial_rope_kv_scatter,
    fused_ple_gate_value, fused_rmsnorm_hc_mix, fused_swiglu_nvfp4_gemv, qsa_sparse_attention,
};
use crate::ptx_kernels::PdlConfig;
use crate::Result;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Maximum distinct CUDA kernel symbols tracked lock-free in [`KernelCoverageTable`].
pub const MAX_TRACKED_KERNELS: usize = 512;

/// One row in the runtime kernel launch coverage table (`GET /debug/kernel-coverage`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelCoverageEntry {
    pub name: String,
    pub launches: u64,
    pub min_grid_ctas: u64,
    pub max_grid_ctas: u64,
}

/// Snapshot of runtime performance-invariant and resource-hygiene counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeHealthSnapshot {
    pub graphed_decode_steps: u64,
    pub eager_decode_steps: u64,
    pub masked_eager_decode_steps: u64,
    pub cu_ctx_set_limit_calls: u64,
    pub cu_ctx_set_limit_during_dual_stream: u64,
    pub l2_persist_bytes_during_prefill_b64: u64,
    pub l2_persist_bytes_during_c1_decode: u64,
    pub l2_persist_releases: u64,
    pub l2_persist_restores: u64,
    pub active_kv_pages: u64,
    pub active_ssm_slots: u64,
    pub pending_deletion_queue_len: u64,
    pub zdr_unscrubbed_exits: u64,
}

struct CoverageSlot {
    name: OnceLock<String>,
    launches: AtomicU64,
    min_grid_ctas: AtomicU64,
    max_grid_ctas: AtomicU64,
}

impl CoverageSlot {
    fn new() -> Self {
        Self {
            name: OnceLock::new(),
            launches: AtomicU64::new(0),
            min_grid_ctas: AtomicU64::new(u64::MAX),
            max_grid_ctas: AtomicU64::new(0),
        }
    }
}

pub const GRAPH_BREAK_NONE: u64 = 0;
pub const GRAPH_BREAK_EAGER_FALLBACK: u64 = 1;
pub const GRAPH_BREAK_QSA_SHAPE_CHANGE: u64 = 2;
pub const GRAPH_BREAK_MASKED_VERIFY: u64 = 3;
pub const GRAPH_BREAK_CAPTURE_FAILED: u64 = 4;

pub fn graph_break_reason_str(code: u64) -> &'static str {
    match code {
        GRAPH_BREAK_EAGER_FALLBACK => "eager_fallback",
        GRAPH_BREAK_QSA_SHAPE_CHANGE => "qsa_shape_change",
        GRAPH_BREAK_MASKED_VERIFY => "masked_verify",
        GRAPH_BREAK_CAPTURE_FAILED => "capture_failed",
        _ => "",
    }
}

/// Lock-free, zero-GPU-sync runtime kernel launch coverage and driver health counter table.
///
/// Symbols are registered once at module load (`PtxModule::get_function`) into fixed atomic slots;
/// every launch (`CudaFunction::launch`, `launch_ex`, and `CapturedGraph::launch_on`) executes
/// only relaxed atomic updates with zero mutexes, allocations, or CUDA synchronization.
pub struct KernelCoverageTable {
    slots: Box<[CoverageSlot]>,
    next_slot: AtomicUsize,
    name_to_slot: Mutex<HashMap<String, usize>>,
    graphed_decode_steps: AtomicU64,
    eager_decode_steps: AtomicU64,
    masked_eager_decode_steps: AtomicU64,
    cuda_graph_recaptures: AtomicU64,
    cuda_graph_break_reason_code: AtomicU64,
    cu_ctx_set_limit_calls: AtomicU64,
    cu_ctx_set_limit_during_dual_stream: AtomicU64,
    dual_stream_active: AtomicBool,
    l2_persist_bytes_during_prefill_b64: AtomicU64,
    l2_persist_bytes_during_c1_decode: AtomicU64,
    l2_persist_releases: AtomicU64,
    l2_persist_restores: AtomicU64,
    active_kv_pages: AtomicU64,
    active_ssm_slots: AtomicU64,
    pending_deletion_queue_len: AtomicU64,
    zdr_unscrubbed_exits: AtomicU64,
}

impl Default for KernelCoverageTable {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelCoverageTable {
    pub fn new() -> Self {
        let slots: Vec<CoverageSlot> = (0..MAX_TRACKED_KERNELS)
            .map(|_| CoverageSlot::new())
            .collect();
        Self {
            slots: slots.into_boxed_slice(),
            next_slot: AtomicUsize::new(0),
            name_to_slot: Mutex::new(HashMap::new()),
            graphed_decode_steps: AtomicU64::new(0),
            eager_decode_steps: AtomicU64::new(0),
            masked_eager_decode_steps: AtomicU64::new(0),
            cuda_graph_recaptures: AtomicU64::new(0),
            cuda_graph_break_reason_code: AtomicU64::new(GRAPH_BREAK_NONE),
            cu_ctx_set_limit_calls: AtomicU64::new(0),
            cu_ctx_set_limit_during_dual_stream: AtomicU64::new(0),
            dual_stream_active: AtomicBool::new(false),
            l2_persist_bytes_during_prefill_b64: AtomicU64::new(0),
            l2_persist_bytes_during_c1_decode: AtomicU64::new(0),
            l2_persist_releases: AtomicU64::new(0),
            l2_persist_restores: AtomicU64::new(0),
            active_kv_pages: AtomicU64::new(0),
            active_ssm_slots: AtomicU64::new(0),
            pending_deletion_queue_len: AtomicU64::new(0),
            zdr_unscrubbed_exits: AtomicU64::new(0),
        }
    }

    /// Registers `name` once at module load and returns its fixed slot index (or `usize::MAX` if
    /// the fixed table is full).
    pub fn register(&self, name: &str) -> usize {
        let mut map = self
            .name_to_slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&idx) = map.get(name) {
            return idx;
        }
        let idx = self.next_slot.load(Ordering::Relaxed);
        if idx >= self.slots.len() {
            return usize::MAX;
        }
        let _ = self.slots[idx].name.set(name.to_string());
        self.next_slot.store(idx + 1, Ordering::Release);
        map.insert(name.to_string(), idx);
        idx
    }

    /// Lock-free single kernel launch recording.
    #[inline]
    pub fn record_launch(&self, slot: usize, grid_ctas: u64) {
        self.record_launch_n(slot, grid_ctas, 1);
    }

    /// Lock-free batched kernel launch recording (used by `CapturedGraph::launch_on`).
    #[inline]
    pub fn record_launch_n(&self, slot: usize, grid_ctas: u64, count: u64) {
        if count == 0 || slot >= self.slots.len() {
            return;
        }
        let s = &self.slots[slot];
        s.launches.fetch_add(count, Ordering::Relaxed);
        s.min_grid_ctas.fetch_min(grid_ctas, Ordering::Relaxed);
        s.max_grid_ctas.fetch_max(grid_ctas, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_decode_step(&self, graphed: bool) {
        self.record_decode_step_with_reason(
            graphed,
            if graphed {
                GRAPH_BREAK_NONE
            } else {
                GRAPH_BREAK_EAGER_FALLBACK
            },
        );
    }

    #[inline]
    pub fn record_decode_step_with_reason(&self, graphed: bool, reason_code: u64) {
        if graphed {
            self.graphed_decode_steps.fetch_add(1, Ordering::Relaxed);
        } else {
            self.eager_decode_steps.fetch_add(1, Ordering::Relaxed);
            if reason_code != GRAPH_BREAK_NONE {
                self.cuda_graph_break_reason_code
                    .store(reason_code, Ordering::Relaxed);
            }
        }
    }

    /// Records a decode step where Stage-2 LM-head verification fell back to `MaskedEager`
    /// while other stages replayed from CUDA graphs (tracked separately so it never hides
    /// inside `graphed_decode_steps`).
    #[inline]
    pub fn record_masked_eager_decode_step(&self) {
        self.masked_eager_decode_steps.fetch_add(1, Ordering::Relaxed);
        self.cuda_graph_break_reason_code
            .store(GRAPH_BREAK_MASKED_VERIFY, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_cuda_graph_recapture(&self) {
        self.cuda_graph_recaptures.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn cuda_graph_telemetry(&self) -> (u64, u64, u64, &'static str) {
        let hits = self.graphed_decode_steps.load(Ordering::Relaxed);
        let breaks = self
            .eager_decode_steps
            .load(Ordering::Relaxed)
            .saturating_add(self.masked_eager_decode_steps.load(Ordering::Relaxed));
        let recaptures = self.cuda_graph_recaptures.load(Ordering::Relaxed);
        let reason = if breaks == 0 {
            ""
        } else {
            graph_break_reason_str(self.cuda_graph_break_reason_code.load(Ordering::Relaxed))
        };
        (hits, breaks, recaptures, reason)
    }

    #[inline]
    pub fn set_dual_stream_active(&self, active: bool) {
        self.dual_stream_active.store(active, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_cu_ctx_set_limit(&self) {
        self.cu_ctx_set_limit_calls.fetch_add(1, Ordering::Relaxed);
        if self.dual_stream_active.load(Ordering::Relaxed) {
            self.cu_ctx_set_limit_during_dual_stream
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_l2_persist_prefill_b64(&self, bytes: u64) {
        self.l2_persist_bytes_during_prefill_b64
            .fetch_max(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_l2_persist_c1_decode(&self, bytes: u64) {
        self.l2_persist_bytes_during_c1_decode
            .fetch_max(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_l2_persist_release(&self) {
        self.l2_persist_releases.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_l2_persist_restore(&self) {
        self.l2_persist_restores.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn set_idle_hygiene(
        &self,
        active_kv_pages: u64,
        active_ssm_slots: u64,
        pending_deletion_queue_len: u64,
    ) {
        self.active_kv_pages.store(active_kv_pages, Ordering::Relaxed);
        self.active_ssm_slots
            .store(active_ssm_slots, Ordering::Relaxed);
        self.pending_deletion_queue_len
            .store(pending_deletion_queue_len, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_zdr_unscrubbed_exit(&self) {
        self.zdr_unscrubbed_exits.fetch_add(1, Ordering::Relaxed);
    }

    /// Resets launch counts and health counters while preserving all registered symbol slots so
    /// zero-hit kernels remain visible across per-phase measurements.
    pub fn reset_counts(&self) {
        let len = self.next_slot.load(Ordering::Acquire).min(self.slots.len());
        for s in &self.slots[..len] {
            s.launches.store(0, Ordering::Relaxed);
            s.min_grid_ctas.store(u64::MAX, Ordering::Relaxed);
            s.max_grid_ctas.store(0, Ordering::Relaxed);
        }
        self.graphed_decode_steps.store(0, Ordering::Relaxed);
        self.eager_decode_steps.store(0, Ordering::Relaxed);
        self.masked_eager_decode_steps.store(0, Ordering::Relaxed);
        self.cuda_graph_recaptures.store(0, Ordering::Relaxed);
        self.cuda_graph_break_reason_code
            .store(GRAPH_BREAK_NONE, Ordering::Relaxed);
        self.cu_ctx_set_limit_calls.store(0, Ordering::Relaxed);
        self.cu_ctx_set_limit_during_dual_stream
            .store(0, Ordering::Relaxed);
        self.l2_persist_bytes_during_prefill_b64
            .store(0, Ordering::Relaxed);
        self.l2_persist_bytes_during_c1_decode
            .store(0, Ordering::Relaxed);
        self.l2_persist_releases.store(0, Ordering::Relaxed);
        self.l2_persist_restores.store(0, Ordering::Relaxed);
        self.zdr_unscrubbed_exits.store(0, Ordering::Relaxed);
    }

    /// Returns a lock-free snapshot of all registered kernels sorted by `launches` descending,
    /// then `name` ascending.
    pub fn snapshot(&self) -> Vec<KernelCoverageEntry> {
        let len = self.next_slot.load(Ordering::Acquire).min(self.slots.len());
        let mut out = Vec::with_capacity(len);
        for s in &self.slots[..len] {
            let Some(name) = s.name.get() else {
                continue;
            };
            let launches = s.launches.load(Ordering::Relaxed);
            let min_raw = s.min_grid_ctas.load(Ordering::Relaxed);
            let max_grid_ctas = s.max_grid_ctas.load(Ordering::Relaxed);
            out.push(KernelCoverageEntry {
                name: name.clone(),
                launches,
                min_grid_ctas: if launches == 0 || min_raw == u64::MAX {
                    0
                } else {
                    min_raw
                },
                max_grid_ctas,
            });
        }
        out.sort_by(|a, b| b.launches.cmp(&a.launches).then_with(|| a.name.cmp(&b.name)));
        out
    }

    pub fn health_snapshot(&self) -> RuntimeHealthSnapshot {
        RuntimeHealthSnapshot {
            graphed_decode_steps: self.graphed_decode_steps.load(Ordering::Relaxed),
            eager_decode_steps: self.eager_decode_steps.load(Ordering::Relaxed),
            masked_eager_decode_steps: self.masked_eager_decode_steps.load(Ordering::Relaxed),
            cu_ctx_set_limit_calls: self.cu_ctx_set_limit_calls.load(Ordering::Relaxed),
            cu_ctx_set_limit_during_dual_stream: self
                .cu_ctx_set_limit_during_dual_stream
                .load(Ordering::Relaxed),
            l2_persist_bytes_during_prefill_b64: self
                .l2_persist_bytes_during_prefill_b64
                .load(Ordering::Relaxed),
            l2_persist_bytes_during_c1_decode: self
                .l2_persist_bytes_during_c1_decode
                .load(Ordering::Relaxed),
            l2_persist_releases: self.l2_persist_releases.load(Ordering::Relaxed),
            l2_persist_restores: self.l2_persist_restores.load(Ordering::Relaxed),
            active_kv_pages: self.active_kv_pages.load(Ordering::Relaxed),
            active_ssm_slots: self.active_ssm_slots.load(Ordering::Relaxed),
            pending_deletion_queue_len: self.pending_deletion_queue_len.load(Ordering::Relaxed),
            zdr_unscrubbed_exits: self.zdr_unscrubbed_exits.load(Ordering::Relaxed),
        }
    }
}

/// Process-wide lock-free kernel launch coverage & runtime health table.
pub fn global_kernel_coverage() -> &'static KernelCoverageTable {
    static TABLE: OnceLock<KernelCoverageTable> = OnceLock::new();
    TABLE.get_or_init(KernelCoverageTable::new)
}

/// CUDA 12.4+/13.0 Driver API launch attribute ID enabling Programmatic Dependent Launch (PDL)
/// stream overlap (`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6` in `cuda.h`).
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: u32 = 0x0000_0006;

/// Host-side launch attributes for Blackwell Programmatic Dependent Launch (PDL) passed to
/// `cuLaunchKernelEx` via `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdlLaunchAttrs {
    pub attribute_id: u32,
    pub programmatic_stream_serialization_allowed: bool,
}

impl PdlLaunchAttrs {
    pub fn from_config(config: PdlConfig) -> Self {
        let allow = config.enabled && (config.wait_on_primary || config.launch_dependents);
        Self {
            attribute_id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            programmatic_stream_serialization_allowed: allow,
        }
    }

    pub fn enabled() -> Self {
        Self {
            attribute_id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            programmatic_stream_serialization_allowed: true,
        }
    }

    pub fn disabled() -> Self {
        Self {
            attribute_id: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            programmatic_stream_serialization_allowed: false,
        }
    }

    pub fn is_enabled(self) -> bool {
        self.programmatic_stream_serialization_allowed
    }

    pub fn raw_value(self) -> i32 {
        i32::from(self.programmatic_stream_serialization_allowed)
    }
}

/// Hardware cache eviction policy matching CUDA Driver API's `CUaccessProperty`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum L2CachePolicy {
    /// Standard LRU/normal L2 cache residency (`CU_ACCESS_PROPERTY_NORMAL`).
    Normal = 0,
    /// Streaming evict-first policy (`CU_ACCESS_PROPERTY_STREAMING`) so one-shot streaming reads
    /// and writes never evict pinned hot state.
    EvictFirst = 1,
    /// Persisting L2 residency (`CU_ACCESS_PROPERTY_PERSISTING`).
    Persisting = 2,
}

/// Configured persisting L2 cache window for GB10 (`sm_121`, 24 MiB L2, 18 MiB max persisting).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L2PersistenceWindow {
    pub base_ptr: u64,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: L2CachePolicy,
    pub miss_prop: L2CachePolicy,
}

impl L2PersistenceWindow {
    /// Build a persisting L2 window clamped to an explicit `max_persisting_bytes` hardware limit,
    /// clamping `hit_ratio` to `[0.0, 1.0]`, and setting `Persisting` hits with `Normal` misses
    /// (avoiding `EvictFirst`, which degrades non-pinned KV/SSM/router reads on GB10).
    pub fn for_limit(
        base_ptr: u64,
        requested_bytes: usize,
        max_persisting_bytes: usize,
        hit_ratio: f32,
    ) -> Self {
        let num_bytes = requested_bytes.min(max_persisting_bytes);
        Self {
            base_ptr,
            num_bytes,
            hit_ratio: if num_bytes == 0 || hit_ratio.is_nan() {
                0.0
            } else {
                hit_ratio.clamp(0.0, 1.0)
            },
            hit_prop: L2CachePolicy::Persisting,
            miss_prop: L2CachePolicy::Normal,
        }
    }

    /// Build a persisting L2 window sized to the ceiling of `profile` (e.g. 18 MiB on GB10 or
    /// up to 64+ MiB on RTX 5090 so the full 30 MiB SSM recurrent state stays pinned in L2).
    pub fn for_profile(
        profile: &HardwareProfile,
        base_ptr: u64,
        requested_bytes: usize,
        hit_ratio: f32,
    ) -> Self {
        Self::for_limit(
            base_ptr,
            requested_bytes,
            profile.max_persisting_l2_bytes,
            hit_ratio,
        )
    }

    /// Build a GB10 persisting L2 window, clamping size to `GB10_MAX_PERSISTING_L2_BYTES` (18 MiB),
    /// clamping `hit_ratio` to `[0.0, 1.0]`, and setting `Persisting` hits with `Normal` misses.
    pub fn for_gb10(base_ptr: u64, requested_bytes: usize, hit_ratio: f32) -> Self {
        Self::for_limit(
            base_ptr,
            requested_bytes,
            GB10_MAX_PERSISTING_L2_BYTES,
            hit_ratio,
        )
    }

    /// Return a copy of this window clamped to `max_persisting_bytes` and a valid `[0.0, 1.0]` ratio.
    pub fn clamped_to_limit(self, max_persisting_bytes: usize) -> Self {
        let num_bytes = self.num_bytes.min(max_persisting_bytes);
        Self {
            base_ptr: self.base_ptr,
            num_bytes,
            hit_ratio: if num_bytes == 0 || self.hit_ratio.is_nan() {
                0.0
            } else {
                self.hit_ratio.clamp(0.0, 1.0)
            },
            hit_prop: self.hit_prop,
            miss_prop: self.miss_prop,
        }
    }

    /// Return a copy of this window clamped to GB10's 18 MiB persisting ceiling and valid ratio.
    pub fn clamped_for_gb10(self) -> Self {
        self.clamped_to_limit(GB10_MAX_PERSISTING_L2_BYTES)
    }
}

/// Clamp a requested persisting L2 window size to GB10's 18 MiB hardware ceiling.
pub fn clamp_l2_window_bytes(requested_bytes: usize) -> usize {
    requested_bytes.min(GB10_MAX_PERSISTING_L2_BYTES)
}

/// Hardware properties exposed by a [`ComputeBackend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProperties {
    pub name: String,
    pub sm_major: u32,
    pub sm_minor: u32,
    pub sm_count: usize,
    pub l2_cache_bytes: usize,
    pub max_persisting_l2_bytes: usize,
    pub shared_mem_per_sm_bytes: usize,
    pub unified_memory: bool,
    /// `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES` (`100`): GPU accesses
    /// host `mmap` page tables directly via ATS (NVIDIA GB10 / Grace Blackwell).
    pub uses_host_page_tables: bool,
    /// `CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED` (`102`).
    pub vmm_supported: bool,
    /// `CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` (`141`): supports
    /// `CU_MEM_LOCATION_TYPE_HOST_NUMA` zero-copy CPU+GPU VMM (~235 GB/s GPU / 110 GB/s CPU).
    pub host_numa_vmm_supported: bool,
    /// `CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED` (`103`): supports
    /// `cuMemExportToShareableHandle` over POSIX FDs for VMM weight-keeper warm restarts.
    pub posix_fd_export_supported: bool,
}

impl DeviceProperties {
    /// Derives a [`HardwareProfile`] tuned to this device's live compute capability, L2 capacity,
    /// and discrete-vs-unified memory subsystem.
    pub fn hardware_profile(&self) -> HardwareProfile {
        HardwareProfile::from_cuda_props(
            self.sm_major,
            self.sm_minor,
            self.sm_count,
            self.l2_cache_bytes,
            self.max_persisting_l2_bytes,
            self.unified_memory,
        )
    }
}

/// Unified execution backend trait for Qwen4-35B-A3B fused kernels.
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn is_cuda(&self) -> bool;
    fn device_properties(&self) -> DeviceProperties;
    fn configure_l2_persistence(&self, window: L2PersistenceWindow) -> Result<L2PersistenceWindow>;

    fn fused_rmsnorm_hc_mix(
        &self,
        params: &RmsNormHcMixParams,
        streams: &[f32],
        hc_weights: &[f32],
        norm_weight: &[f32],
        out: &mut [f32],
    ) -> Result<()>;

    fn fused_ple_gate_value(
        &self,
        params: &PleGateParams,
        gate: &[f32],
        value: &[f32],
        out: &mut [f32],
    ) -> Result<()>;

    fn fused_partial_rope_kv_scatter(
        &self,
        params: &PartialRopeKvParams,
        io: &mut PartialRopeKvIo<'_>,
    ) -> Result<()>;

    fn fused_swiglu_nvfp4_gemv(
        &self,
        x: &[f32],
        gate_proj: &Nvfp4WeightView<'_>,
        up_proj: &Nvfp4WeightView<'_>,
        out: &mut [f32],
    ) -> Result<()>;

    fn fused_linear_attn_step(
        &self,
        params: &LinearAttnParams,
        io: &mut LinearAttnIo<'_>,
    ) -> Result<()>;

    fn fused_linear_attn_step_bf16_state(
        &self,
        params: &LinearAttnParams,
        io: &mut LinearAttnBf16Io<'_>,
    ) -> Result<()>;

    fn qsa_sparse_attention(
        &self,
        params: &QsaSparseAttnParams,
        io: &mut QsaSparseAttnIo<'_>,
    ) -> Result<Vec<usize>>;
}

/// Always-available exact CPU reference backend for deterministic numerical TDD and non-CUDA hosts.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu-reference"
    }

    fn is_cuda(&self) -> bool {
        false
    }

    fn device_properties(&self) -> DeviceProperties {
        DeviceProperties {
            name: "CPU Reference (GB10 sm_121 model)".to_string(),
            sm_major: 12,
            sm_minor: 1,
            sm_count: GB10_SM_COUNT,
            l2_cache_bytes: GB10_L2_CACHE_BYTES,
            max_persisting_l2_bytes: GB10_MAX_PERSISTING_L2_BYTES,
            shared_mem_per_sm_bytes: GB10_SHARED_MEM_PER_SM_BYTES,
            unified_memory: true,
            uses_host_page_tables: false,
            vmm_supported: false,
            host_numa_vmm_supported: false,
            posix_fd_export_supported: false,
        }
    }

    fn configure_l2_persistence(&self, window: L2PersistenceWindow) -> Result<L2PersistenceWindow> {
        Ok(window.clamped_for_gb10())
    }

    fn fused_rmsnorm_hc_mix(
        &self,
        params: &RmsNormHcMixParams,
        streams: &[f32],
        hc_weights: &[f32],
        norm_weight: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        fused_rmsnorm_hc_mix(params, streams, hc_weights, norm_weight, out)
    }

    fn fused_ple_gate_value(
        &self,
        params: &PleGateParams,
        gate: &[f32],
        value: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        fused_ple_gate_value(params, gate, value, out)
    }

    fn fused_partial_rope_kv_scatter(
        &self,
        params: &PartialRopeKvParams,
        io: &mut PartialRopeKvIo<'_>,
    ) -> Result<()> {
        fused_partial_rope_kv_scatter(params, io)
    }

    fn fused_swiglu_nvfp4_gemv(
        &self,
        x: &[f32],
        gate_proj: &Nvfp4WeightView<'_>,
        up_proj: &Nvfp4WeightView<'_>,
        out: &mut [f32],
    ) -> Result<()> {
        fused_swiglu_nvfp4_gemv(x, gate_proj, up_proj, out)
    }

    fn fused_linear_attn_step(
        &self,
        params: &LinearAttnParams,
        io: &mut LinearAttnIo<'_>,
    ) -> Result<()> {
        fused_linear_attn_step(params, io)
    }

    fn fused_linear_attn_step_bf16_state(
        &self,
        params: &LinearAttnParams,
        io: &mut LinearAttnBf16Io<'_>,
    ) -> Result<()> {
        fused_linear_attn_step_bf16_state(params, io)
    }

    fn qsa_sparse_attention(
        &self,
        params: &QsaSparseAttnParams,
        io: &mut QsaSparseAttnIo<'_>,
    ) -> Result<Vec<usize>> {
        qsa_sparse_attention(params, io)
    }
}

/// Platform-independent 2 MiB VMM chunk planner for [`ElasticVmmKvPool`]: tracks a fixed virtual
/// address reservation (preserving permanent pointers for CUDA graphs) and decides which 2 MiB
/// physical chunks must be mapped on demand or unmapped to reclaim idle memory.
/// Minimum 2 MiB page granularity for CUDA VMM huge-page TLB backing on Blackwell / GB10.
pub const VMM_2MIB_GRANULARITY: usize = 2 * 1024 * 1024;

/// Rounds `bytes` up to a multiple of `granularity.max(VMM_2MIB_GRANULARITY)` for 2 MiB VMM
/// allocations (`cuMemCreate` + `cuMemAddressReserve`). Returns `None` on overflow.
pub fn vmm_2mib_align_bytes(bytes: usize, granularity: usize) -> Option<usize> {
    let gran = granularity.max(VMM_2MIB_GRANULARITY);
    let rounded = bytes.max(1).checked_add(gran - 1)? / gran;
    rounded.checked_mul(gran)
}

/// Returns `true` when an allocation should use 2 MiB CUDA VMM backing to reduce GPU TLB pressure
/// (requires driver VMM support and an allocation of at least 2 MiB so tiny control/flag buffers
/// do not waste 2 MiB padding).
pub fn should_use_2mib_vmm_backing(bytes: usize, vmm_supported: bool) -> bool {
    vmm_supported && bytes >= VMM_2MIB_GRANULARITY
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElasticVmmChunkPlan {
    pub granularity: usize,
    pub total_chunks: usize,
    pub mapped_chunks: usize,
    pub min_resident_chunks: usize,
    pub pinned_tail_chunks: usize,
}

impl ElasticVmmChunkPlan {
    pub fn new(total_bytes: usize, granularity: usize, min_resident_bytes: usize) -> Self {
        let gran = granularity.max(2 * 1024 * 1024);
        let total_chunks = total_bytes.div_ceil(gran);
        let min_resident_chunks = min_resident_bytes.div_ceil(gran).min(total_chunks);
        Self {
            granularity: gran,
            total_chunks,
            mapped_chunks: 0,
            min_resident_chunks,
            pinned_tail_chunks: 0,
        }
    }

    /// Reserves `elastic_bytes` rounded up to `granularity` for on-demand elastic KV pages PLUS
    /// one permanently mapped tail chunk at `[total_chunks * gran .. (total_chunks + 1) * gran)`
    /// for padded CUDA graph dummy KV pages (`dummy_kv_page_id`), keeping the tail disjoint from
    /// elastic growth and idle reclamation.
    pub fn new_with_pinned_tail(
        elastic_bytes: usize,
        granularity: usize,
        min_resident_bytes: usize,
    ) -> Self {
        let mut plan = Self::new(elastic_bytes, granularity, min_resident_bytes);
        plan.pinned_tail_chunks = 1;
        plan
    }

    pub fn pinned_tail_byte_offset(&self) -> Option<usize> {
        (self.pinned_tail_chunks > 0).then(|| self.total_chunks.saturating_mul(self.granularity))
    }

    pub fn reserved_bytes(&self) -> usize {
        self.total_chunks
            .saturating_add(self.pinned_tail_chunks)
            .saturating_mul(self.granularity)
    }

    pub fn mapped_bytes(&self) -> usize {
        self.mapped_chunks
            .saturating_add(self.pinned_tail_chunks)
            .saturating_mul(self.granularity)
    }

    /// Returns the half-open chunk range `start..end` that must be newly mapped so `[0..needed_bytes)`
    /// is physically backed, or `None` if already covered.
    pub fn chunks_to_map_for(&self, needed_bytes: usize) -> Option<std::ops::Range<usize>> {
        let target = needed_bytes
            .div_ceil(self.granularity)
            .max(self.min_resident_chunks)
            .min(self.total_chunks);
        (target > self.mapped_chunks).then_some(self.mapped_chunks..target)
    }

    /// Returns the half-open chunk range `target..mapped_chunks` that can be unmapped to reclaim
    /// idle physical memory above `active_bytes` (never dropping below `min_resident_chunks`).
    pub fn chunks_to_reclaim_above(&self, active_bytes: usize) -> Option<std::ops::Range<usize>> {
        let keep = active_bytes
            .div_ceil(self.granularity)
            .max(self.min_resident_chunks)
            .min(self.total_chunks);
        (self.mapped_chunks > keep).then_some(keep..self.mapped_chunks)
    }
}

/// Spatial SM partition plan for CUDA Green Contexts (`exp-035` 1.90x compute/BW overlap on
/// 48-SM GB10: 32 SMs for compute-bound ViT / QSA prefill + 16 SMs for BW-bound decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GreenContextPartitionPlan {
    pub compute_sms: u32,
    pub decode_sms: u32,
}

impl GreenContextPartitionPlan {
    /// Plans a compute + decode SM split for `sm_count` (returns `None` on `< 16` SMs).
    /// On 48-SM GB10, returns `32-SM` compute + `16-SM` decode (`exp-036`: 4-16 SMs saturate the
    /// full 242-252 GB/s LPDDR5X bus).
    pub fn for_sm_count(sm_count: usize) -> Option<Self> {
        if sm_count < 16 {
            return None;
        }
        let decode_sms = (sm_count / 3).clamp(8, 32) as u32;
        // Align to 8 SMs for Blackwell SM partition granularity.
        let decode_sms = (decode_sms / 8).max(1) * 8;
        let compute_sms = (sm_count as u32).saturating_sub(decode_sms);
        (compute_sms >= 8 && decode_sms >= 8).then_some(Self {
            compute_sms,
            decode_sms,
        })
    }
}

/// Strict safety gate for CUDA Green Context spatial partitioning:
/// - Requires explicit runtime opt-in (`QWEN4_GREEN_CTX_OVERLAP=1`).
/// - Forbidden whenever any participating kernel retains a 128-CTA spinlock (deadlock risk).
/// - Forbidden during BW-bound prefill MoE (`lanes_vmm_sweep.csv`: BW+BW contention hurts 3.3x).
pub fn should_enable_green_context_overlap(
    flag_enabled: bool,
    sm_count: usize,
    kernel_has_spinlock: bool,
    is_bw_bound_prefill_moe: bool,
) -> bool {
    flag_enabled
        && !kernel_has_spinlock
        && !is_bw_bound_prefill_moe
        && GreenContextPartitionPlan::for_sm_count(sm_count).is_some()
}

/// CUDA primary context scheduling flags (`CUctx_flags`).
pub const CU_CTX_SCHED_SPIN: u32 = 0x01;
pub const CU_CTX_SCHED_YIELD: u32 = 0x02;
pub const CU_CTX_SCHED_BLOCKING_SYNC: u32 = 0x04;

/// Resolves the CUDA primary-context sync scheduling flag.
///
/// On integrated unified-memory SoCs (such as GB10 Spark), the GPU worker is pinned onto an
/// isolated P-core with zero peer threads in its runqueue, so `CU_CTX_SCHED_YIELD` returns
/// immediately in a 3.9 GHz spin loop. Defaulting to `CU_CTX_SCHED_BLOCKING_SYNC` lets the
/// core sleep in WFI during 10-20 ms decode and 50-500 ms prefill waits (~3-5 W SoC savings).
pub fn resolve_cuda_ctx_sched_flag(
    integrated: bool,
    sched_mode_env: Option<&str>,
    legacy_yield_env: Option<&str>,
) -> Option<u32> {
    if let Some(mode) = sched_mode_env
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
    {
        return match mode.as_str() {
            "blocking" | "block" | "blocking_sync" => Some(CU_CTX_SCHED_BLOCKING_SYNC),
            "yield" => Some(CU_CTX_SCHED_YIELD),
            "spin" => Some(CU_CTX_SCHED_SPIN),
            "auto" | "default" | "none" | "0" | "off" => None,
            _ => integrated.then_some(CU_CTX_SCHED_BLOCKING_SYNC),
        };
    }
    match legacy_yield_env.map(str::trim) {
        Some("0" | "false" | "off") => None,
        Some("1" | "true" | "on") => Some(CU_CTX_SCHED_YIELD),
        _ => integrated.then_some(CU_CTX_SCHED_BLOCKING_SYNC),
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::{
    CapturedGraph, CuTileKernelSpec, CudaBackend, CudaEvent, CudaFunction, CudaGreenContextPair,
    CudaLaunchAttribute, CudaStream, DeviceBuffer, ElasticVmmKvPool, HostNumaVmmBuffer,
    ManagedBuffer, PinnedHostBuffer, PinnedMappedBuffer, PtxModule, UmaDeviceOrVmmBuffer,
    VmmDeviceBuffer,
};

#[cfg(feature = "cuda")]
mod cuda_impl {
    use std::ffi::{CString, c_char, c_int, c_uint, c_void};
    use std::marker::PhantomData;
    use std::ptr;
    use std::sync::{Arc, OnceLock};

    use crate::KernelError;
    use crate::ptx_kernels::{all_kernel_specs, recommended_swizzle_group_m};

    use super::*;

    type CuResult = c_int;
    type CuDevice = c_int;
    type CuDevicePtr = u64;
    type CuContext = *mut c_void;
    type CuModule = *mut c_void;
    type CuFunction = *mut c_void;
    type CuStream = *mut c_void;
    type CuEvent = *mut c_void;
    type CuMemGenericAllocationHandle = u64;
    type CublasLtHandle = *mut c_void;
    type CublasStatus = c_int;

    const CUDA_SUCCESS: CuResult = 0;
    const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
    const CU_MEM_ATTACH_GLOBAL: c_uint = 0x01;
    const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
    const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
    const CU_MEM_ALLOCATION_TYPE_PINNED: c_uint = 0x01;
    const CU_MEM_HANDLE_TYPE_NONE: c_uint = 0x00;
    const CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: c_uint = 0x01;
    const CU_MEM_LOCATION_TYPE_DEVICE: c_uint = 0x01;
    const CU_MEM_LOCATION_TYPE_HOST_NUMA: c_uint = 0x03;
    const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_uint = 0x03;
    const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_uint = 0x00;
    const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: c_uint = 0x01;
    const CU_DEV_RESOURCE_TYPE_SM: c_uint = 1;
    const CU_GREEN_CTX_DEFAULT_STREAM: c_uint = 0x01;
    const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
    const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;
    const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_uint = 1;
    const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_uint = 0x06;

    const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
    const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
    const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
    const CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: c_int = 41;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
    const CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY: c_int = 83;
    const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
    const CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES: c_int = 100;
    const CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED: c_int = 102;
    const CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED: c_int = 103;
    const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;
    const CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int = 141;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuAccessPolicyWindow {
        base_ptr: *mut c_void,
        num_bytes: usize,
        hit_ratio: f32,
        hit_prop: c_uint,
        miss_prop: c_uint,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union CuStreamAttrValue {
        access_policy_window: CuAccessPolicyWindow,
        _pad: [u64; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union CuLaunchAttributeValue {
        programmatic_stream_serialization_allowed: c_int,
        _pad: [u64; 8],
    }

    /// CUDA Driver API `CUlaunchAttribute` (`#[repr(C)]`, 72 bytes on 64-bit targets) used by
    /// `cuLaunchKernelEx` to pass PDL stream serialization attributes.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CudaLaunchAttribute {
        id: c_uint,
        _pad: [u8; 4],
        value: CuLaunchAttributeValue,
    }

    impl CudaLaunchAttribute {
        pub fn from_pdl(attrs: PdlLaunchAttrs) -> Self {
            // Zero-initialize the entire 64-byte union before setting the active field so no
            // uninitialized padding bytes cross the CUDA Driver FFI boundary.
            let mut value = CuLaunchAttributeValue { _pad: [0; 8] };
            value.programmatic_stream_serialization_allowed = attrs.raw_value() as c_int;
            Self {
                id: attrs.attribute_id as c_uint,
                _pad: [0; 4],
                value,
            }
        }

        pub fn id(self) -> u32 {
            self.id
        }

        pub fn programmatic_stream_serialization_allowed(self) -> i32 {
            // SAFETY: `CudaLaunchAttribute` is always constructed with the
            // `programmatic_stream_serialization_allowed` field initialized.
            unsafe { self.value.programmatic_stream_serialization_allowed }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuMemLocation {
        location_type: c_uint,
        id: c_int,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuMemAllocationPropAllocFlags {
        compression_type: u8,
        gpu_direct_rdma_capable: u8,
        usage: u16,
        reserved: [u8; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuMemAllocationProp {
        alloc_type: c_uint,
        requested_handle_types: c_uint,
        location: CuMemLocation,
        win32_handle_metadata: *mut c_void,
        alloc_flags: CuMemAllocationPropAllocFlags,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuMemAccessDesc {
        location: CuMemLocation,
        flags: c_uint,
    }

    type FnCuMemGetAllocationGranularity =
        unsafe extern "C" fn(*mut usize, *const CuMemAllocationProp, c_uint) -> CuResult;
    type FnCuMemCreate = unsafe extern "C" fn(
        *mut CuMemGenericAllocationHandle,
        usize,
        *const CuMemAllocationProp,
        u64,
    ) -> CuResult;
    type FnCuMemRelease = unsafe extern "C" fn(CuMemGenericAllocationHandle) -> CuResult;
    type FnCuMemAddressReserve =
        unsafe extern "C" fn(*mut CuDevicePtr, usize, usize, CuDevicePtr, u64) -> CuResult;
    type FnCuMemAddressFree = unsafe extern "C" fn(CuDevicePtr, usize) -> CuResult;
    type FnCuMemMap = unsafe extern "C" fn(
        CuDevicePtr,
        usize,
        usize,
        CuMemGenericAllocationHandle,
        u64,
    ) -> CuResult;
    type FnCuMemUnmap = unsafe extern "C" fn(CuDevicePtr, usize) -> CuResult;
    type FnCuMemSetAccess =
        unsafe extern "C" fn(CuDevicePtr, usize, *const CuMemAccessDesc, usize) -> CuResult;
    type FnCuMemExportToShareableHandle = unsafe extern "C" fn(
        *mut c_void,
        CuMemGenericAllocationHandle,
        c_uint,
        u64,
    ) -> CuResult;
    type FnCuMemImportFromShareableHandle = unsafe extern "C" fn(
        *mut CuMemGenericAllocationHandle,
        *mut c_void,
        c_uint,
    ) -> CuResult;

    type CuGreenCtx = *mut c_void;
    type CuDevResourceDesc = *mut c_void;

    /// Exact CUDA 13.0 `CUdevResource` C ABI (`type` + `_internal_padding[92]` + `_oversize[48]` = 144 B).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CuDevResource {
        res_type: c_uint,
        _internal_padding: [u8; 92],
        data: [u8; 48],
    }

    impl CuDevResource {
        fn zeroed() -> Self {
            Self {
                res_type: 0,
                _internal_padding: [0; 92],
                data: [0; 48],
            }
        }

        fn sm_count(&self) -> u32 {
            u32::from_ne_bytes([self.data[0], self.data[1], self.data[2], self.data[3]])
        }
    }

    type FnCuDeviceGetDevResource =
        unsafe extern "C" fn(CuDevice, *mut CuDevResource, c_uint) -> CuResult;
    type FnCuDevSmResourceSplitByCount = unsafe extern "C" fn(
        *mut CuDevResource,
        *mut c_uint,
        *const CuDevResource,
        *mut CuDevResource,
        c_uint,
        c_uint,
    ) -> CuResult;
    type FnCuDevResourceGenerateDesc =
        unsafe extern "C" fn(*mut CuDevResourceDesc, *mut CuDevResource, c_uint) -> CuResult;
    type FnCuGreenCtxCreate =
        unsafe extern "C" fn(*mut CuGreenCtx, CuDevResourceDesc, CuDevice, c_uint) -> CuResult;
    type FnCuGreenCtxDestroy = unsafe extern "C" fn(CuGreenCtx) -> CuResult;
    type FnCuGreenCtxStreamCreate =
        unsafe extern "C" fn(*mut CuStream, CuGreenCtx, c_uint, c_int) -> CuResult;

    #[repr(C)]
    struct CuLaunchConfig {
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        shared_mem_bytes: c_uint,
        h_stream: CuStream,
        attrs: *mut CudaLaunchAttribute,
        num_attrs: c_uint,
    }

    impl PdlLaunchAttrs {
        /// Build a `#[repr(C)]` CUDA `CUlaunchAttribute` ready for `cuLaunchKernelEx`.
        pub fn to_cuda_launch_attribute(self) -> CudaLaunchAttribute {
            CudaLaunchAttribute::from_pdl(self)
        }
    }

    type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
    type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
    type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
    type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
    type FnCuDevicePrimaryCtxRetain =
        unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult;
    type FnCuDevicePrimaryCtxSetFlags = unsafe extern "C" fn(CuDevice, c_uint) -> CuResult;
    type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CuDevice) -> CuResult;
    type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
    type FnCuCtxSetLimit = unsafe extern "C" fn(c_uint, usize) -> CuResult;
    type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
    type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> CuResult;
    type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
    type FnCuStreamSetAttribute =
        unsafe extern "C" fn(CuStream, c_uint, *const CuStreamAttrValue) -> CuResult;
    type FnCuEventCreate = unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult;
    type FnCuEventDestroy = unsafe extern "C" fn(CuEvent) -> CuResult;
    type FnCuEventRecord = unsafe extern "C" fn(CuEvent, CuStream) -> CuResult;
    type FnCuEventSynchronize = unsafe extern "C" fn(CuEvent) -> CuResult;
    type FnCuEventQuery = unsafe extern "C" fn(CuEvent) -> CuResult;
    type FnCuStreamWaitEvent = unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult;
    const CUDA_ERROR_NOT_READY: CuResult = 600;
    type FnCuMemAllocManaged =
        unsafe extern "C" fn(*mut CuDevicePtr, usize, c_uint) -> CuResult;
    type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult;
    type FnCuMemHostGetDevicePointer =
        unsafe extern "C" fn(*mut CuDevicePtr, *mut c_void, c_uint) -> CuResult;
    type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CuResult;
    type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
    type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
    type FnCuMemcpyHtoD = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
    type FnCuMemcpyHtoDAsync =
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
    type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
    type FnCuMemsetD8 = unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult;
    type FnCuMemsetD8Async = unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult;
    type CuGraph = *mut c_void;
    type CuGraphExec = *mut c_void;
    type FnCuStreamBeginCapture = unsafe extern "C" fn(CuStream, c_int) -> CuResult;
    type FnCuStreamEndCapture = unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult;
    type FnCuGraphInstantiateWithFlags =
        unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
    type FnCuGraphLaunch = unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult;
    type FnCuGraphExecDestroy = unsafe extern "C" fn(CuGraphExec) -> CuResult;
    type FnCuGraphDestroy = unsafe extern "C" fn(CuGraph) -> CuResult;
    type FnCuGraphUpload = unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult;
    type FnCuModuleLoadDataEx = unsafe extern "C" fn(
        *mut CuModule,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> CuResult;
    type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
    type FnCuModuleGetFunction =
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
    type FnCuModuleGetGlobal =
        unsafe extern "C" fn(*mut CuDevicePtr, *mut usize, CuModule, *const c_char) -> CuResult;
    type FnCuLaunchKernel = unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult;
    type FnCuLaunchKernelEx = unsafe extern "C" fn(
        *const CuLaunchConfig,
        CuFunction,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult;

    type FnCublasLtCreate = unsafe extern "C" fn(*mut CublasLtHandle) -> CublasStatus;
    type FnCublasLtDestroy = unsafe extern "C" fn(CublasLtHandle) -> CublasStatus;

    fn check_cu(call: &'static str, code: CuResult) -> Result<()> {
        if code == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(KernelError::CudaDriver { call, code })
        }
    }

    fn check_cublas(call: &'static str, code: CublasStatus) -> Result<()> {
        if code == CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(KernelError::CublasLt { call, code })
        }
    }

    unsafe fn load_symbol<T: Copy>(lib: *mut c_void, name: &str) -> Result<T> {
        let c_name = CString::new(name).map_err(|_| {
            KernelError::InvalidArgument(format!("symbol name contains NUL: {name}"))
        })?;
        // SAFETY: `lib` is a valid dlopen handle and `c_name` is a NUL-terminated symbol name.
        let sym = unsafe { libc::dlsym(lib, c_name.as_ptr()) };
        if sym.is_null() {
            return Err(KernelError::CudaUnavailable(format!(
                "missing symbol `{name}` in shared library"
            )));
        }
        // SAFETY: `T` is a C function pointer matching the requested CUDA/cuBLASLt symbol ABI.
        Ok(unsafe { std::mem::transmute_copy(&sym) })
    }

    fn open_any_library(candidates: &[&str]) -> Result<*mut c_void> {
        for &candidate in candidates {
            let Ok(c_path) = CString::new(candidate) else {
                continue;
            };
            // SAFETY: `c_path` is a valid NUL-terminated library soname.
            let handle =
                unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(handle);
            }
        }
        Err(KernelError::CudaUnavailable(format!(
            "none of {candidates:?} could be loaded on this host"
        )))
    }

    struct CudaDriverApi {
        lib_handle: *mut c_void,
        cu_init: FnCuInit,
        cu_device_get: FnCuDeviceGet,
        cu_device_get_name: FnCuDeviceGetName,
        cu_device_get_attribute: FnCuDeviceGetAttribute,
        cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
        cu_device_primary_ctx_set_flags: Option<FnCuDevicePrimaryCtxSetFlags>,
        cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
        cu_ctx_set_current: FnCuCtxSetCurrent,
        cu_ctx_set_limit: FnCuCtxSetLimit,
        cu_stream_create: FnCuStreamCreate,
        cu_stream_destroy: FnCuStreamDestroy,
        cu_stream_synchronize: FnCuStreamSynchronize,
        cu_stream_set_attribute: FnCuStreamSetAttribute,
        cu_event_create: FnCuEventCreate,
        cu_event_destroy: FnCuEventDestroy,
        cu_event_record: FnCuEventRecord,
        cu_event_synchronize: FnCuEventSynchronize,
        cu_event_query: Option<FnCuEventQuery>,
        cu_stream_wait_event: FnCuStreamWaitEvent,
        cu_mem_alloc_managed: FnCuMemAllocManaged,
        cu_mem_host_alloc: FnCuMemHostAlloc,
        cu_mem_host_get_device_pointer: FnCuMemHostGetDevicePointer,
        cu_mem_free_host: FnCuMemFreeHost,
        cu_mem_alloc: FnCuMemAlloc,
        cu_mem_free: FnCuMemFree,
        cu_memcpy_htod: FnCuMemcpyHtoD,
        cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
        cu_memcpy_dtoh: FnCuMemcpyDtoH,
        cu_memset_d8: FnCuMemsetD8,
        cu_memset_d8_async: FnCuMemsetD8Async,
        cu_stream_begin_capture: FnCuStreamBeginCapture,
        cu_stream_end_capture: FnCuStreamEndCapture,
        cu_graph_instantiate: FnCuGraphInstantiateWithFlags,
        cu_graph_upload: Option<FnCuGraphUpload>,
        cu_graph_launch: FnCuGraphLaunch,
        cu_graph_exec_destroy: FnCuGraphExecDestroy,
        cu_graph_destroy: FnCuGraphDestroy,
        cu_module_load_data_ex: FnCuModuleLoadDataEx,
        cu_module_unload: FnCuModuleUnload,
        cu_module_get_function: FnCuModuleGetFunction,
        cu_module_get_global: FnCuModuleGetGlobal,
        cu_launch_kernel: FnCuLaunchKernel,
        cu_launch_kernel_ex: Option<FnCuLaunchKernelEx>,
        cu_mem_get_allocation_granularity: Option<FnCuMemGetAllocationGranularity>,
        cu_mem_create: Option<FnCuMemCreate>,
        cu_mem_release: Option<FnCuMemRelease>,
        cu_mem_address_reserve: Option<FnCuMemAddressReserve>,
        cu_mem_address_free: Option<FnCuMemAddressFree>,
        cu_mem_map: Option<FnCuMemMap>,
        cu_mem_unmap: Option<FnCuMemUnmap>,
        cu_mem_set_access: Option<FnCuMemSetAccess>,
        cu_mem_export_to_shareable_handle: Option<FnCuMemExportToShareableHandle>,
        cu_mem_import_from_shareable_handle: Option<FnCuMemImportFromShareableHandle>,
        cu_device_get_dev_resource: Option<FnCuDeviceGetDevResource>,
        cu_dev_sm_resource_split_by_count: Option<FnCuDevSmResourceSplitByCount>,
        cu_dev_resource_generate_desc: Option<FnCuDevResourceGenerateDesc>,
        cu_green_ctx_create: Option<FnCuGreenCtxCreate>,
        cu_green_ctx_destroy: Option<FnCuGreenCtxDestroy>,
        cu_green_ctx_stream_create: Option<FnCuGreenCtxStreamCreate>,
    }

    // SAFETY: Function pointers inside `libcuda.so` are immutable process-global addresses.
    unsafe impl Send for CudaDriverApi {}
    // SAFETY: CUDA Driver API calls are thread-safe once a context is current.
    unsafe impl Sync for CudaDriverApi {}

    struct DlHandleGuard(*mut c_void);

    impl DlHandleGuard {
        fn into_raw(self) -> *mut c_void {
            let raw = self.0;
            std::mem::forget(self);
            raw
        }
    }

    impl Drop for DlHandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was opened by `dlopen` and has not been transferred.
                unsafe {
                    libc::dlclose(self.0);
                }
            }
        }
    }

    impl CudaDriverApi {
        fn load() -> Result<Self> {
            let guard = DlHandleGuard(open_any_library(&["libcuda.so.1", "libcuda.so"])?);
            let lib = guard.0;
            // SAFETY: Symbols correspond to the standard CUDA 13.0 Driver API ABI.
            let api = unsafe {
                Self {
                    lib_handle: lib,
                    cu_init: load_symbol(lib, "cuInit")?,
                    cu_device_get: load_symbol(lib, "cuDeviceGet")?,
                    cu_device_get_name: load_symbol(lib, "cuDeviceGetName")?,
                    cu_device_get_attribute: load_symbol(lib, "cuDeviceGetAttribute")?,
                    cu_device_primary_ctx_retain: load_symbol(lib, "cuDevicePrimaryCtxRetain")?,
                    cu_device_primary_ctx_set_flags: load_symbol(
                        lib,
                        "cuDevicePrimaryCtxSetFlags_v2",
                    )
                    .or_else(|_| load_symbol(lib, "cuDevicePrimaryCtxSetFlags"))
                    .ok(),
                    cu_device_primary_ctx_release: load_symbol(
                        lib,
                        "cuDevicePrimaryCtxRelease_v2",
                    )
                    .or_else(|_| load_symbol(lib, "cuDevicePrimaryCtxRelease"))?,
                    cu_ctx_set_current: load_symbol(lib, "cuCtxSetCurrent")?,
                    cu_ctx_set_limit: load_symbol(lib, "cuCtxSetLimit")?,
                    cu_stream_create: load_symbol(lib, "cuStreamCreate")?,
                    cu_stream_destroy: load_symbol(lib, "cuStreamDestroy_v2")
                        .or_else(|_| load_symbol(lib, "cuStreamDestroy"))?,
                    cu_stream_synchronize: load_symbol(lib, "cuStreamSynchronize")?,
                    cu_stream_set_attribute: load_symbol(lib, "cuStreamSetAttribute")?,
                    cu_event_create: load_symbol(lib, "cuEventCreate")?,
                    cu_event_destroy: load_symbol(lib, "cuEventDestroy_v2")
                        .or_else(|_| load_symbol(lib, "cuEventDestroy"))?,
                    cu_event_record: load_symbol(lib, "cuEventRecord")?,
                    cu_event_synchronize: load_symbol(lib, "cuEventSynchronize")?,
                    cu_event_query: load_symbol(lib, "cuEventQuery").ok(),
                    cu_stream_wait_event: load_symbol(lib, "cuStreamWaitEvent")?,
                    cu_mem_alloc_managed: load_symbol(lib, "cuMemAllocManaged")?,
                    cu_mem_host_alloc: load_symbol(lib, "cuMemHostAlloc")?,
                    cu_mem_host_get_device_pointer: load_symbol(
                        lib,
                        "cuMemHostGetDevicePointer_v2",
                    )
                    .or_else(|_| load_symbol(lib, "cuMemHostGetDevicePointer"))?,
                    cu_mem_free_host: load_symbol(lib, "cuMemFreeHost")?,
                    cu_mem_alloc: load_symbol(lib, "cuMemAlloc_v2")
                        .or_else(|_| load_symbol(lib, "cuMemAlloc"))?,
                    cu_mem_free: load_symbol(lib, "cuMemFree_v2")
                        .or_else(|_| load_symbol(lib, "cuMemFree"))?,
                    cu_memcpy_htod: load_symbol(lib, "cuMemcpyHtoD_v2")
                        .or_else(|_| load_symbol(lib, "cuMemcpyHtoD"))?,
                    cu_memcpy_htod_async: load_symbol(lib, "cuMemcpyHtoDAsync_v2")
                        .or_else(|_| load_symbol(lib, "cuMemcpyHtoDAsync"))?,
                    cu_memcpy_dtoh: load_symbol(lib, "cuMemcpyDtoH_v2")
                        .or_else(|_| load_symbol(lib, "cuMemcpyDtoH"))?,
                    cu_memset_d8: load_symbol(lib, "cuMemsetD8_v2")
                        .or_else(|_| load_symbol(lib, "cuMemsetD8"))?,
                    cu_memset_d8_async: load_symbol(lib, "cuMemsetD8Async")?,
                    cu_stream_begin_capture: load_symbol(lib, "cuStreamBeginCapture_v2")
                        .or_else(|_| load_symbol(lib, "cuStreamBeginCapture"))?,
                    cu_stream_end_capture: load_symbol(lib, "cuStreamEndCapture")?,
                    cu_graph_instantiate: load_symbol(lib, "cuGraphInstantiateWithFlags")?,
                    cu_graph_upload: load_symbol(lib, "cuGraphUpload").ok(),
                    cu_graph_launch: load_symbol(lib, "cuGraphLaunch")?,
                    cu_graph_exec_destroy: load_symbol(lib, "cuGraphExecDestroy")?,
                    cu_graph_destroy: load_symbol(lib, "cuGraphDestroy")?,
                    cu_module_load_data_ex: load_symbol(lib, "cuModuleLoadDataEx")?,
                    cu_module_unload: load_symbol(lib, "cuModuleUnload")?,
                    cu_module_get_function: load_symbol(lib, "cuModuleGetFunction")?,
                    cu_module_get_global: load_symbol(lib, "cuModuleGetGlobal_v2")
                        .or_else(|_| load_symbol(lib, "cuModuleGetGlobal"))?,
                    cu_launch_kernel: load_symbol(lib, "cuLaunchKernel")?,
                    cu_launch_kernel_ex: load_symbol(lib, "cuLaunchKernelEx").ok(),
                    cu_mem_get_allocation_granularity: load_symbol(
                        lib,
                        "cuMemGetAllocationGranularity",
                    )
                    .ok(),
                    cu_mem_create: load_symbol(lib, "cuMemCreate").ok(),
                    cu_mem_release: load_symbol(lib, "cuMemRelease").ok(),
                    cu_mem_address_reserve: load_symbol(lib, "cuMemAddressReserve").ok(),
                    cu_mem_address_free: load_symbol(lib, "cuMemAddressFree").ok(),
                    cu_mem_map: load_symbol(lib, "cuMemMap").ok(),
                    cu_mem_unmap: load_symbol(lib, "cuMemUnmap").ok(),
                    cu_mem_set_access: load_symbol(lib, "cuMemSetAccess").ok(),
                    cu_mem_export_to_shareable_handle: load_symbol(
                        lib,
                        "cuMemExportToShareableHandle",
                    )
                    .ok(),
                    cu_mem_import_from_shareable_handle: load_symbol(
                        lib,
                        "cuMemImportFromShareableHandle",
                    )
                    .ok(),
                    cu_device_get_dev_resource: load_symbol(lib, "cuDeviceGetDevResource").ok(),
                    cu_dev_sm_resource_split_by_count: load_symbol(
                        lib,
                        "cuDevSmResourceSplitByCount",
                    )
                    .ok(),
                    cu_dev_resource_generate_desc: load_symbol(lib, "cuDevResourceGenerateDesc")
                        .ok(),
                    cu_green_ctx_create: load_symbol(lib, "cuGreenCtxCreate").ok(),
                    cu_green_ctx_destroy: load_symbol(lib, "cuGreenCtxDestroy").ok(),
                    cu_green_ctx_stream_create: load_symbol(lib, "cuGreenCtxStreamCreate").ok(),
                }
            };
            let _ = guard.into_raw();
            Ok(api)
        }
    }

    impl Drop for CudaDriverApi {
        fn drop(&mut self) {
            if !self.lib_handle.is_null() {
                // SAFETY: `self.lib_handle` was opened by `dlopen` and is closed once on drop.
                unsafe {
                    libc::dlclose(self.lib_handle);
                }
            }
        }
    }

    struct CublasLtApi {
        lib_handle: *mut c_void,
        handle: CublasLtHandle,
        destroy: FnCublasLtDestroy,
    }

    // SAFETY: cuBLASLt handle is owned exclusively by `CudaBackend` and used with external sync.
    unsafe impl Send for CublasLtApi {}
    // SAFETY: Access to the raw handle is read-only metadata or synchronized via CUDA streams.
    unsafe impl Sync for CublasLtApi {}

    impl CublasLtApi {
        fn load() -> Result<Self> {
            let guard = DlHandleGuard(open_any_library(&[
                "libcublasLt.so.13",
                "libcublasLt.so.12",
                "libcublasLt.so",
            ])?);
            let lib = guard.0;
            // SAFETY: Symbols match NVIDIA cuBLASLt 13.0 C ABI.
            let create: FnCublasLtCreate = unsafe { load_symbol(lib, "cublasLtCreate")? };
            // SAFETY: Symbols match NVIDIA cuBLASLt 13.0 C ABI.
            let destroy: FnCublasLtDestroy = unsafe { load_symbol(lib, "cublasLtDestroy")? };
            let mut handle: CublasLtHandle = ptr::null_mut();
            // SAFETY: `handle` points to valid stack storage.
            check_cublas("cublasLtCreate", unsafe { create(&mut handle) })?;
            Ok(Self {
                lib_handle: guard.into_raw(),
                handle,
                destroy,
            })
        }

        fn raw_handle(&self) -> CublasLtHandle {
            self.handle
        }
    }

    impl Drop for CublasLtApi {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was created by `cublasLtCreate`.
                unsafe {
                    let _ = (self.destroy)(self.handle);
                }
            }
            if !self.lib_handle.is_null() {
                // SAFETY: `self.lib_handle` was opened by `dlopen`.
                unsafe {
                    libc::dlclose(self.lib_handle);
                }
            }
        }
    }

    /// Descriptor connecting our `sm_121` PTX kernels to `NVIDIA/cuda-rust` (`cutile-rs`) tile
    /// scheduling metadata.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct CuTileKernelSpec {
        pub entry: &'static str,
        pub target_arch: &'static str,
        pub tile_m: u32,
        pub tile_n: u32,
        pub tile_k: u32,
        pub swizzle_group_m: u32,
    }

    /// Unified-memory buffer allocated via `cuMemAllocManaged` for zero-copy host/GPU access on
    /// GB10's 121 GiB unified LPDDR5X subsystem.
    pub struct ManagedBuffer<T: bytemuck::Pod> {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        ptr: CuDevicePtr,
        len: usize,
        _marker: PhantomData<T>,
    }

    // SAFETY: Unified memory pointer can be transferred across threads when uniquely owned.
    unsafe impl<T: bytemuck::Pod + Send> Send for ManagedBuffer<T> {}
    // SAFETY: Shared references only permit immutable slice views.
    unsafe impl<T: bytemuck::Pod + Sync> Sync for ManagedBuffer<T> {}

    impl<T: bytemuck::Pod> ManagedBuffer<T> {
        pub fn device_ptr(&self) -> u64 {
            self.ptr
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn as_slice(&self) -> &[T] {
            if self.len == 0 {
                return &[];
            }
            // SAFETY: `self.ptr` was allocated via `cuMemAllocManaged` with `CU_MEM_ATTACH_GLOBAL`
            // for `self.len * size_of::<T>()` bytes and zero-initialized.
            unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.len) }
        }

        pub fn as_mut_slice(&mut self) -> &mut [T] {
            if self.len == 0 {
                return &mut [];
            }
            // SAFETY: `&mut self` guarantees exclusive host access to the managed allocation.
            unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len) }
        }
    }

    impl<T: bytemuck::Pod> Drop for ManagedBuffer<T> {
        fn drop(&mut self) {
            if self.ptr != 0 {
                // SAFETY: Best-effort bind context and free `self.ptr` allocated by `cuMemAllocManaged`.
                unsafe {
                    let _ = (self.driver.cu_ctx_set_current)(self.context);
                    let _ = (self.driver.cu_mem_free)(self.ptr);
                }
            }
        }
    }

    /// Architecture A: Zero-Copy `HOST_NUMA` VMM buffer accessible simultaneously from BOTH the
    /// Grace/Arm CPU (~110 GB/s) and Blackwell GPU (~235 GB/s on GB10) with zero copy-engine
    /// transfers, zero `cudaMallocManaged` page migration, and zero hardware compression overhead.
    pub struct HostNumaVmmBuffer {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        va_ptr: CuDevicePtr,
        handle: CuMemGenericAllocationHandle,
        mapped_bytes: usize,
        logical_bytes: usize,
    }

    // SAFETY: `HostNumaVmmBuffer` owns a unique VMM reservation + physical handle freed once on drop.
    unsafe impl Send for HostNumaVmmBuffer {}
    unsafe impl Sync for HostNumaVmmBuffer {}

    impl HostNumaVmmBuffer {
        pub fn device_ptr(&self) -> u64 {
            self.va_ptr
        }

        pub fn len(&self) -> usize {
            self.logical_bytes
        }

        pub fn is_empty(&self) -> bool {
            self.logical_bytes == 0
        }

        pub fn mapped_bytes(&self) -> usize {
            self.mapped_bytes
        }

        pub fn as_slice(&self) -> &[u8] {
            if self.logical_bytes == 0 {
                return &[];
            }
            // SAFETY: `self.va_ptr` is mapped with `HOST_NUMA` read-write access for `mapped_bytes >= logical_bytes`.
            unsafe { std::slice::from_raw_parts(self.va_ptr as *const u8, self.logical_bytes) }
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            if self.logical_bytes == 0 {
                return &mut [];
            }
            // SAFETY: `&mut self` guarantees exclusive host access to the mapped VMM region.
            unsafe { std::slice::from_raw_parts_mut(self.va_ptr as *mut u8, self.logical_bytes) }
        }
    }

    impl Drop for HostNumaVmmBuffer {
        fn drop(&mut self) {
            if self.va_ptr != 0 && self.mapped_bytes > 0 {
                // SAFETY: Reverses `cuMemMap`, `cuMemRelease`, and `cuMemAddressFree` once on drop.
                unsafe {
                    let _ = (self.driver.cu_ctx_set_current)(self.context);
                    if let Some(unmap) = self.driver.cu_mem_unmap {
                        let _ = unmap(self.va_ptr, self.mapped_bytes);
                    }
                    if let Some(release) = self.driver.cu_mem_release {
                        let _ = release(self.handle);
                    }
                    if let Some(free) = self.driver.cu_mem_address_free {
                        let _ = free(self.va_ptr, self.mapped_bytes);
                    }
                }
            }
        }
    }

    /// Unified buffer that uses zero-copy `HOST_NUMA` VMM (~235 GB/s GPU / 110 GB/s CPU) on GB10
    /// and standard `DeviceBuffer` on discrete GPUs, allowing per-step metadata and readbacks to
    /// bypass the 53 GB/s copy engine automatically on UMA SoCs.
    pub enum UmaDeviceOrVmmBuffer {
        HostNumaVmm(HostNumaVmmBuffer),
        Device(DeviceBuffer),
    }

    impl UmaDeviceOrVmmBuffer {
        pub fn device_ptr(&self) -> u64 {
            match self {
                Self::HostNumaVmm(b) => b.device_ptr(),
                Self::Device(b) => b.device_ptr(),
            }
        }

        pub fn bytes(&self) -> usize {
            match self {
                Self::HostNumaVmm(b) => b.len(),
                Self::Device(b) => b.bytes(),
            }
        }

        pub fn is_host_numa_vmm(&self) -> bool {
            matches!(self, Self::HostNumaVmm(_))
        }

        pub fn host_slice(&self) -> Option<&[u8]> {
            match self {
                Self::HostNumaVmm(b) => Some(b.as_slice()),
                Self::Device(_) => None,
            }
        }

        pub fn host_mut_slice(&mut self) -> Option<&mut [u8]> {
            match self {
                Self::HostNumaVmm(b) => Some(b.as_mut_slice()),
                Self::Device(_) => None,
            }
        }
    }

    /// 2 MiB CUDA Virtual Memory Management (VMM) device buffer supporting both:
    /// - Architecture F POSIX FD export/import (`CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`) for
    ///   sub-second `.q4bin` weight handoff via `qwen4_weight_keeper`, and
    /// - Elastic multi-chunk growth via [`Self::grow`] without copying existing device pages.
    pub struct VmmDeviceBuffer {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        device_ordinal: c_int,
        va_ptr: CuDevicePtr,
        plan: VmmAllocationPlan,
        mapped_bytes: usize,
        logical_bytes: usize,
        chunks: Vec<(usize, CuMemGenericAllocationHandle)>,
        posix_exportable: bool,
    }

    // SAFETY: `VmmDeviceBuffer` uniquely owns its VA reservation and physical VMM handles.
    unsafe impl Send for VmmDeviceBuffer {}
    // SAFETY: Device pointer reads are synchronized externally via CUDA streams.
    unsafe impl Sync for VmmDeviceBuffer {}

    impl VmmDeviceBuffer {
        pub fn device_ptr(&self) -> u64 {
            self.va_ptr
        }

        pub fn bytes(&self) -> usize {
            self.logical_bytes
        }

        pub fn mapped_bytes(&self) -> usize {
            self.mapped_bytes
        }

        pub fn reserved_bytes(&self) -> usize {
            self.plan.virtual_reserve_bytes
        }

        pub fn granularity(&self) -> usize {
            self.plan.granularity
        }

        pub fn is_posix_exportable(&self) -> bool {
            self.posix_exportable
        }

        /// Exports the physical VMM allocation handle as a Linux POSIX file descriptor
        /// (`cuMemExportToShareableHandle`, ~0.075 ms on GB10). Caller owns the returned FD.
        pub fn export_posix_fd(&self) -> Result<i32> {
            if !self.posix_exportable || self.chunks.len() != 1 {
                return Err(KernelError::CudaUnavailable(
                    "VmmDeviceBuffer was not created as a single POSIX FD exportable chunk".into(),
                ));
            }
            let Some(export_fn) = self.driver.cu_mem_export_to_shareable_handle else {
                return Err(KernelError::CudaUnavailable(
                    "cuMemExportToShareableHandle symbol unavailable".into(),
                ));
            };
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            let mut fd: c_int = -1;
            let handle = self.chunks[0].1;
            // SAFETY: For `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`, `shareableHandle` is `*mut c_int`.
            check_cu("cuMemExportToShareableHandle", unsafe {
                export_fn(
                    ptr::from_mut(&mut fd).cast::<c_void>(),
                    handle,
                    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                    0,
                )
            })?;
            Ok(fd)
        }

        /// Elastically backs additional 2 MiB physical chunks so `[0..target_bytes)` is mapped.
        pub fn grow(&mut self, target_bytes: usize) -> Result<usize> {
            let Some(delta) = self.plan.growth_bytes_needed(self.mapped_bytes, target_bytes) else {
                return Err(KernelError::OutOfBounds {
                    name: "VmmDeviceBuffer::grow",
                    index: target_bytes,
                    limit: self.plan.virtual_reserve_bytes,
                });
            };
            if delta == 0 {
                return Ok(self.mapped_bytes);
            }
            let (Some(cu_create), Some(cu_map), Some(cu_set_access), Some(cu_release), Some(cu_unmap)) = (
                self.driver.cu_mem_create,
                self.driver.cu_mem_map,
                self.driver.cu_mem_set_access,
                self.driver.cu_mem_release,
                self.driver.cu_mem_unmap,
            ) else {
                return Err(KernelError::CudaUnavailable(
                    "CUDA VMM driver symbols unavailable".into(),
                ));
            };
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            let prop = CuMemAllocationProp {
                alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
                requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.device_ordinal,
                },
                win32_handle_metadata: ptr::null_mut(),
                alloc_flags: CuMemAllocationPropAllocFlags {
                    compression_type: 0,
                    gpu_direct_rdma_capable: 0,
                    usage: 0,
                    reserved: [0; 4],
                },
            };
            let mut handle: CuMemGenericAllocationHandle = 0;
            // SAFETY: `prop` matches CUDA VMM `CUmemAllocationProp` ABI; `delta` is granularity-aligned.
            check_cu("cuMemCreate", unsafe { cu_create(&mut handle, delta, &prop, 0) })?;
            let map_addr = self.va_ptr + self.mapped_bytes as u64;
            if let Err(err) = check_cu("cuMemMap", unsafe { cu_map(map_addr, delta, 0, handle, 0) })
            {
                unsafe {
                    let _ = cu_release(handle);
                }
                return Err(err);
            }
            let access = CuMemAccessDesc {
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.device_ordinal,
                },
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            if let Err(err) = check_cu("cuMemSetAccess", unsafe {
                cu_set_access(map_addr, delta, &access, 1)
            }) {
                unsafe {
                    let _ = cu_unmap(map_addr, delta);
                    let _ = cu_release(handle);
                }
                return Err(err);
            }
            self.chunks.push((delta, handle));
            self.mapped_bytes += delta;
            self.logical_bytes = self.logical_bytes.max(self.mapped_bytes);
            Ok(self.mapped_bytes)
        }
    }

    impl Drop for VmmDeviceBuffer {
        fn drop(&mut self) {
            if self.va_ptr == 0 {
                return;
            }
            // SAFETY: Reverses `cuMemMap`, `cuMemRelease`, and `cuMemAddressFree` once on drop.
            unsafe {
                let _ = (self.driver.cu_ctx_set_current)(self.context);
                if let (Some(cu_unmap), Some(cu_release)) =
                    (self.driver.cu_mem_unmap, self.driver.cu_mem_release)
                {
                    let mut off = 0usize;
                    for &(len, handle) in &self.chunks {
                        let _ = cu_unmap(self.va_ptr + off as u64, len);
                        let _ = cu_release(handle);
                        off += len;
                    }
                }
                if let Some(cu_free_va) = self.driver.cu_mem_address_free {
                    let _ = cu_free_va(self.va_ptr, self.plan.virtual_reserve_bytes);
                }
            }
        }
    }

    /// Architecture F: Elastic 2 MiB VMM KV cache pool with a fixed virtual address reservation
    /// (`cuMemAddressReserve`) so CUDA graphs keep permanent virtual pointers while idle physical
    /// 2 MiB chunks are unmapped and released on demand (reclaiming 5-8 GiB of idle unified memory).
    pub struct ElasticVmmKvPool {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        device: CuDevice,
        va_base: CuDevicePtr,
        plan: ElasticVmmChunkPlan,
        handles: Vec<CuMemGenericAllocationHandle>,
        pinned_tail_handle: Option<CuMemGenericAllocationHandle>,
    }

    // SAFETY: `ElasticVmmKvPool` uniquely owns its fixed VA reservation and chunk handles.
    unsafe impl Send for ElasticVmmKvPool {}
    unsafe impl Sync for ElasticVmmKvPool {}

    impl ElasticVmmKvPool {
        pub fn device_ptr(&self) -> u64 {
            self.va_base
        }

        pub fn reserved_bytes(&self) -> usize {
            self.plan.reserved_bytes()
        }

        pub fn mapped_bytes(&self) -> usize {
            self.plan.mapped_bytes()
        }

        pub fn granularity(&self) -> usize {
            self.plan.granularity
        }

        /// Ensures at least `needed_bytes` from `va_base` are physically mapped in 2 MiB chunks.
        /// Returns the number of newly mapped bytes.
        pub fn ensure_mapped(&mut self, needed_bytes: usize) -> Result<usize> {
            let Some(range) = self.plan.chunks_to_map_for(needed_bytes) else {
                return Ok(0);
            };
            let (Some(create_fn), Some(map_fn), Some(access_fn), Some(release_fn)) = (
                self.driver.cu_mem_create,
                self.driver.cu_mem_map,
                self.driver.cu_mem_set_access,
                self.driver.cu_mem_release,
            ) else {
                return Err(KernelError::CudaUnavailable(
                    "CUDA VMM symbols unavailable for ElasticVmmKvPool".into(),
                ));
            };
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            let prop = CuMemAllocationProp {
                alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
                requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.device,
                },
                win32_handle_metadata: ptr::null_mut(),
                alloc_flags: CuMemAllocationPropAllocFlags {
                    compression_type: 0,
                    gpu_direct_rdma_capable: 0,
                    usage: 0,
                    reserved: [0; 4],
                },
            };
            let access = CuMemAccessDesc {
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.device,
                },
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            let gran = self.plan.granularity;
            let mut added = 0usize;
            for chunk_idx in range {
                let mut handle: CuMemGenericAllocationHandle = 0;
                // SAFETY: `prop` is zero-initialized with compression disabled and valid device id.
                check_cu("cuMemCreate", unsafe { create_fn(&mut handle, gran, &prop, 0) })?;
                let chunk_va = self.va_base + (chunk_idx * gran) as u64;
                if let Err(err) = check_cu("cuMemMap", unsafe { map_fn(chunk_va, gran, 0, handle, 0) }) {
                    unsafe {
                        let _ = release_fn(handle);
                    }
                    return Err(err);
                }
                if let Err(err) =
                    check_cu("cuMemSetAccess", unsafe { access_fn(chunk_va, gran, &access, 1) })
                {
                    unsafe {
                        if let Some(unmap_fn) = self.driver.cu_mem_unmap {
                            let _ = unmap_fn(chunk_va, gran);
                        }
                        let _ = release_fn(handle);
                    }
                    return Err(err);
                }
                self.handles.push(handle);
                self.plan.mapped_chunks += 1;
                added += gran;
            }
            Ok(added)
        }

        /// Unmaps and releases idle physical 2 MiB chunks above `active_bytes` (never below
        /// `min_resident_chunks`), keeping `va_base` unchanged so captured CUDA graphs remain valid.
        /// Returns the number of reclaimed physical bytes.
        pub fn reclaim_idle_above(&mut self, active_bytes: usize) -> Result<usize> {
            let Some(range) = self.plan.chunks_to_reclaim_above(active_bytes) else {
                return Ok(0);
            };
            let (Some(unmap_fn), Some(release_fn)) =
                (self.driver.cu_mem_unmap, self.driver.cu_mem_release)
            else {
                return Err(KernelError::CudaUnavailable(
                    "CUDA VMM unmap/release symbols unavailable".into(),
                ));
            };
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            let gran = self.plan.granularity;
            let mut reclaimed = 0usize;
            for chunk_idx in range.rev() {
                let chunk_va = self.va_base + (chunk_idx * gran) as u64;
                // SAFETY: `chunk_idx` was previously mapped at `chunk_va` with size `gran`.
                check_cu("cuMemUnmap", unsafe { unmap_fn(chunk_va, gran) })?;
                if let Some(handle) = self.handles.pop() {
                    check_cu("cuMemRelease", unsafe { release_fn(handle) })?;
                }
                self.plan.mapped_chunks -= 1;
                reclaimed += gran;
            }
            Ok(reclaimed)
        }
    }

    impl Drop for ElasticVmmKvPool {
        fn drop(&mut self) {
            if self.va_base != 0 {
                // SAFETY: Unmaps every live chunk, releases every handle, and frees the VA range.
                unsafe {
                    let _ = (self.driver.cu_ctx_set_current)(self.context);
                    let gran = self.plan.granularity;
                    for (idx, handle) in self.handles.drain(..).enumerate() {
                        let chunk_va = self.va_base + (idx * gran) as u64;
                        if let Some(unmap_fn) = self.driver.cu_mem_unmap {
                            let _ = unmap_fn(chunk_va, gran);
                        }
                        if let Some(release_fn) = self.driver.cu_mem_release {
                            let _ = release_fn(handle);
                        }
                    }
                    if let (Some(tail_off), Some(handle)) =
                        (self.plan.pinned_tail_byte_offset(), self.pinned_tail_handle.take())
                    {
                        let tail_va = self.va_base + tail_off as u64;
                        if let Some(unmap_fn) = self.driver.cu_mem_unmap {
                            let _ = unmap_fn(tail_va, gran);
                        }
                        if let Some(release_fn) = self.driver.cu_mem_release {
                            let _ = release_fn(handle);
                        }
                    }
                    if let Some(free_fn) = self.driver.cu_mem_address_free {
                        let _ = free_fn(self.va_base, self.plan.reserved_bytes());
                    }
                }
            }
        }
    }

    /// Spatially partitioned CUDA 13.0 Green Context pair (`compute_ctx` for 32-SM ViT/QSA
    /// prefill + `decode_ctx` for 16-SM BW-bound decode) with dedicated non-blocking streams.
    /// Streams are always destroyed before their owning Green Contexts per CUDA 13.0 rules.
    pub struct CudaGreenContextPair {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        compute_ctx: CuGreenCtx,
        decode_ctx: CuGreenCtx,
        compute_stream: CuStream,
        decode_stream: CuStream,
        compute_sms: u32,
        decode_sms: u32,
    }

    // SAFETY: Green Context and stream handles are uniquely owned and destroyed once on drop.
    unsafe impl Send for CudaGreenContextPair {}
    unsafe impl Sync for CudaGreenContextPair {}

    impl CudaGreenContextPair {
        pub fn compute_stream_raw(&self) -> *mut c_void {
            self.compute_stream
        }

        pub fn decode_stream_raw(&self) -> *mut c_void {
            self.decode_stream
        }

        pub fn compute_sms(&self) -> u32 {
            self.compute_sms
        }

        pub fn decode_sms(&self) -> u32 {
            self.decode_sms
        }
    }

    impl Drop for CudaGreenContextPair {
        fn drop(&mut self) {
            // SAFETY: Destroys streams first, then green contexts, matching CUDA 13.0 contract.
            unsafe {
                let _ = (self.driver.cu_ctx_set_current)(self.context);
                if !self.compute_stream.is_null() {
                    let _ = (self.driver.cu_stream_destroy)(self.compute_stream);
                }
                if !self.decode_stream.is_null() {
                    let _ = (self.driver.cu_stream_destroy)(self.decode_stream);
                }
                if let Some(destroy_gc) = self.driver.cu_green_ctx_destroy {
                    if !self.compute_ctx.is_null() {
                        let _ = destroy_gc(self.compute_ctx);
                    }
                    if !self.decode_ctx.is_null() {
                        let _ = destroy_gc(self.decode_ctx);
                    }
                }
            }
        }
    }

    /// Raw GPU device memory allocation (`cuMemAlloc_v2`) with explicit host<->device copies.
    pub struct DeviceBuffer {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        ptr: CuDevicePtr,
        bytes: usize,
        vmm_backing: Option<VmmDeviceBuffer>,
    }

    // SAFETY: `DeviceBuffer` owns a unique GPU allocation freed once on drop.
    unsafe impl Send for DeviceBuffer {}
    unsafe impl Sync for DeviceBuffer {}

    impl DeviceBuffer {
        pub fn device_ptr(&self) -> u64 {
            self.ptr
        }

        pub fn bytes(&self) -> usize {
            self.bytes
        }

        pub fn is_vmm_2mib(&self) -> bool {
            self.vmm_backing.is_some()
        }

        pub fn copy_from_host(&mut self, src: &[u8]) -> Result<()> {
            if src.len() > self.bytes {
                return Err(KernelError::OutOfBounds {
                    name: "DeviceBuffer::copy_from_host",
                    index: src.len(),
                    limit: self.bytes,
                });
            }
            if src.is_empty() {
                return Ok(());
            }
            // SAFETY: `self.context` is a valid retained primary context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            // SAFETY: `self.ptr` holds at least `src.len()` bytes of valid device memory.
            check_cu("cuMemcpyHtoD_v2", unsafe {
                (self.driver.cu_memcpy_htod)(self.ptr, src.as_ptr().cast(), src.len())
            })
        }

        pub fn copy_from_host_at(&mut self, dst_offset: usize, src: &[u8]) -> Result<()> {
            let end = dst_offset.checked_add(src.len()).ok_or_else(|| {
                KernelError::InvalidArgument("DeviceBuffer offset overflow".into())
            })?;
            if end > self.bytes {
                return Err(KernelError::OutOfBounds {
                    name: "DeviceBuffer::copy_from_host_at",
                    index: end,
                    limit: self.bytes,
                });
            }
            if src.is_empty() {
                return Ok(());
            }
            // SAFETY: `self.context` is a valid retained primary context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            // SAFETY: `[self.ptr + dst_offset .. self.ptr + end]` is within allocation bounds.
            check_cu("cuMemcpyHtoD_v2", unsafe {
                (self.driver.cu_memcpy_htod)(
                    self.ptr + dst_offset as u64,
                    src.as_ptr().cast(),
                    src.len(),
                )
            })
        }

        pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
            if dst.len() > self.bytes {
                return Err(KernelError::OutOfBounds {
                    name: "DeviceBuffer::copy_to_host",
                    index: dst.len(),
                    limit: self.bytes,
                });
            }
            if dst.is_empty() {
                return Ok(());
            }
            // SAFETY: `self.context` is a valid retained primary context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            // SAFETY: `self.ptr` holds at least `dst.len()` bytes of valid device memory.
            check_cu("cuMemcpyDtoH_v2", unsafe {
                (self.driver.cu_memcpy_dtoh)(dst.as_mut_ptr().cast(), self.ptr, dst.len())
            })
        }
    }

    impl Drop for DeviceBuffer {
        fn drop(&mut self) {
            if self.vmm_backing.is_some() {
                // Physical handles and VA reservation are released cleanly by `VmmDeviceBuffer::drop`.
                return;
            }
            if self.ptr != 0 {
                // SAFETY: Best-effort bind context and free `self.ptr` allocated by `cuMemAlloc_v2`.
                unsafe {
                    let _ = (self.driver.cu_ctx_set_current)(self.context);
                    let _ = (self.driver.cu_mem_free)(self.ptr);
                }
            }
        }
    }

    /// Page-locked host buffer allocated via `cuMemHostAlloc` for maximum PCIe 5.0 async HtoD DMA.
    pub struct PinnedHostBuffer {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        ptr: *mut u8,
        len: usize,
    }

    // SAFETY: `PinnedHostBuffer` uniquely owns its page-locked host allocation.
    unsafe impl Send for PinnedHostBuffer {}
    // SAFETY: Shared references only expose immutable slices.
    unsafe impl Sync for PinnedHostBuffer {}

    impl PinnedHostBuffer {
        pub fn as_ptr(&self) -> *const u8 {
            self.ptr
        }

        pub fn as_mut_ptr(&mut self) -> *mut u8 {
            self.ptr
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn as_slice(&self) -> &[u8] {
            if self.len == 0 {
                return &[];
            }
            // SAFETY: `self.ptr` is a valid page-locked host allocation of `self.len` bytes.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            if self.len == 0 {
                return &mut [];
            }
            // SAFETY: Unique `&mut self` grants exclusive host write access to `self.len` bytes.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    impl AsRef<[u8]> for PinnedHostBuffer {
        fn as_ref(&self) -> &[u8] {
            self.as_slice()
        }
    }

    impl AsMut<[u8]> for PinnedHostBuffer {
        fn as_mut(&mut self) -> &mut [u8] {
            self.as_mut_slice()
        }
    }

    impl Drop for PinnedHostBuffer {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: Best-effort bind context and free `self.ptr` allocated via `cuMemHostAlloc`.
                unsafe {
                    let _ = (self.driver.cu_ctx_set_current)(self.context);
                    let _ = (self.driver.cu_mem_free_host)(self.ptr.cast());
                }
            }
        }
    }

    /// Zero-copy host-mapped pinned buffer allocated with
    /// `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP` and mapped via
    /// `cuMemHostGetDevicePointer_v2`, so the GPU can publish verify/token outputs directly into
    /// host-readable RAM via `st.release.sys.global.u32` with minimal CPU-GPU sync latency.
    pub struct PinnedMappedBuffer {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        host_ptr: *mut u8,
        dev_ptr: CuDevicePtr,
        len: usize,
    }

    // SAFETY: `PinnedMappedBuffer` uniquely owns its page-locked mapped host allocation.
    unsafe impl Send for PinnedMappedBuffer {}
    // SAFETY: Atomic/read-only accessors are safe across threads with proper GPU release/acquire ordering.
    unsafe impl Sync for PinnedMappedBuffer {}

    impl PinnedMappedBuffer {
        pub fn host_ptr(&self) -> *const u8 {
            self.host_ptr
        }

        pub fn host_mut_ptr(&mut self) -> *mut u8 {
            self.host_ptr
        }

        pub fn device_ptr(&self) -> u64 {
            self.dev_ptr
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        pub fn as_slice(&self) -> &[u8] {
            if self.len == 0 {
                return &[];
            }
            // SAFETY: `self.host_ptr` is a valid page-locked host allocation of `self.len` bytes.
            unsafe { std::slice::from_raw_parts(self.host_ptr, self.len) }
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            if self.len == 0 {
                return &mut [];
            }
            // SAFETY: Unique `&mut self` grants exclusive host write access to `self.len` bytes.
            unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len) }
        }

        /// Acquire-ordered 32-bit host read pairing with GPU `st.release.sys.global.u32`.
        pub fn read_u32_acquire(&self, byte_offset: usize) -> Result<u32> {
            if !byte_offset.is_multiple_of(4) || byte_offset.saturating_add(4) > self.len {
                return Err(KernelError::OutOfBounds {
                    name: "PinnedMappedBuffer::read_u32_acquire",
                    index: byte_offset,
                    limit: self.len,
                });
            }
            // SAFETY: Range and 4-byte alignment verified above on a live host-mapped allocation.
            let atom = unsafe {
                &*(self.host_ptr.add(byte_offset) as *const std::sync::atomic::AtomicU32)
            };
            Ok(atom.load(std::sync::atomic::Ordering::Acquire))
        }

        /// Release-ordered 32-bit host write visible to GPU kernels reading `device_ptr()`.
        pub fn write_u32_release(&mut self, byte_offset: usize, val: u32) -> Result<()> {
            if !byte_offset.is_multiple_of(4) || byte_offset.saturating_add(4) > self.len {
                return Err(KernelError::OutOfBounds {
                    name: "PinnedMappedBuffer::write_u32_release",
                    index: byte_offset,
                    limit: self.len,
                });
            }
            // SAFETY: Range and 4-byte alignment verified above on a live host-mapped allocation.
            let atom = unsafe {
                &*(self.host_ptr.add(byte_offset) as *const std::sync::atomic::AtomicU32)
            };
            atom.store(val, std::sync::atomic::Ordering::Release);
            Ok(())
        }
    }

    impl Drop for PinnedMappedBuffer {
        fn drop(&mut self) {
            if !self.host_ptr.is_null() {
                // SAFETY: Best-effort bind context and free host-mapped memory allocated by `cuMemHostAlloc`.
                unsafe {
                    let _ = (self.driver.cu_ctx_set_current)(self.context);
                    let _ = (self.driver.cu_mem_free_host)(self.host_ptr.cast());
                }
            }
        }
    }

    /// Owned non-blocking CUDA stream (`CUstream`) for overlapping async DMA and compute.
    pub struct CudaStream {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        stream: CuStream,
    }

    // SAFETY: CUDA stream handles can be moved and synchronized across threads in the same context.
    unsafe impl Send for CudaStream {}
    // SAFETY: Operations bind the primary context and delegate synchronization to the CUDA driver.
    unsafe impl Sync for CudaStream {}

    impl CudaStream {
        /// Expose the raw `CUstream` handle for kernel launches and async copies.
        pub fn raw(&self) -> *mut c_void {
            self.stream
        }

        /// Block the calling host thread until all queued work on this stream completes.
        pub fn synchronize(&self) -> Result<()> {
            // SAFETY: `self.context` is a valid retained primary context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            // SAFETY: `self.stream` is a live CUDA stream owned by `self`.
            check_cu("cuStreamSynchronize", unsafe {
                (self.driver.cu_stream_synchronize)(self.stream)
            })
        }

        /// Make this stream wait on `event` without stalling the host CPU.
        pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
            event.wait_on_stream(self)
        }
    }

    impl Drop for CudaStream {
        fn drop(&mut self) {
            if !self.stream.is_null() {
                // SAFETY: Best-effort bind context and destroy the owned CUDA stream once.
                unsafe {
                    let _ = (self.driver.cu_ctx_set_current)(self.context);
                    let _ = (self.driver.cu_stream_destroy)(self.stream);
                }
            }
        }
    }

    /// Owned CUDA event (`CUevent`) for lightweight cross-stream GPU dependencies.
    pub struct CudaEvent {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        event: CuEvent,
    }

    // SAFETY: CUDA event handles remain valid across threads in the same primary context.
    unsafe impl Send for CudaEvent {}
    // SAFETY: Driver-side event recording and stream waits are thread-safe.
    unsafe impl Sync for CudaEvent {}

    impl CudaEvent {
        /// Expose the raw `CUevent` handle.
        pub fn raw(&self) -> *mut c_void {
            self.event
        }

        /// Record this event on `stream` (signals once all prior work on `stream` finishes).
        pub fn record_on(&self, stream: &CudaStream) -> Result<()> {
            // SAFETY: `stream.raw()` is a live `CUstream` owned by `stream`.
            unsafe { self.record_on_raw(stream.raw()) }
        }

        /// Enqueue a GPU-side dependency making `stream` wait until this event has been signaled.
        pub fn wait_on_stream(&self, stream: &CudaStream) -> Result<()> {
            // SAFETY: `stream.raw()` is a live `CUstream` owned by `stream`.
            unsafe { self.wait_on_raw_stream(stream.raw()) }
        }

        /// Record this event on a raw `CUstream` (for example `CudaBackend::raw_stream()`).
        ///
        /// # Safety
        /// `stream` must be a valid `CUstream` handle (or null for the default stream) belonging
        /// to the same CUDA context.
        pub unsafe fn record_on_raw(&self, stream: *mut c_void) -> Result<()> {
            // SAFETY: `self.context` is a valid retained primary context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            // SAFETY: `self.event` is a valid CUDA event and caller guarantees `stream` is valid.
            check_cu("cuEventRecord", unsafe {
                (self.driver.cu_event_record)(self.event, stream)
            })
        }

        /// Block the calling host thread until this CUDA event has been signaled.
        pub fn synchronize(&self) -> Result<()> {
            // SAFETY: `self.context` is a valid retained primary context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            // SAFETY: `self.event` is a valid CUDA event owned by `self`.
            check_cu("cuEventSynchronize", unsafe {
                (self.driver.cu_event_synchronize)(self.event)
            })
        }

        /// Non-blocking check (`cuEventQuery`) returning `true` when all work recorded before this
        /// event has completed, or `false` while work is still executing on the GPU.
        pub fn is_ready(&self) -> Result<bool> {
            let Some(query) = self.driver.cu_event_query else {
                self.synchronize()?;
                return Ok(true);
            };
            // SAFETY: `self.context` is a valid retained primary context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            // SAFETY: `self.event` is a valid CUDA event owned by `self`.
            let rc = unsafe { query(self.event) };
            if rc == CUDA_SUCCESS {
                Ok(true)
            } else if rc == CUDA_ERROR_NOT_READY {
                Ok(false)
            } else {
                check_cu("cuEventQuery", rc)?;
                Ok(true)
            }
        }

        /// Enqueue a GPU-side dependency making a raw `CUstream` wait until this event is signaled.
        ///
        /// # Safety
        /// `stream` must be a valid `CUstream` handle (or null for the default stream) belonging
        /// to the same CUDA context.
        pub unsafe fn wait_on_raw_stream(&self, stream: *mut c_void) -> Result<()> {
            // SAFETY: `self.context` is a valid retained primary context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            // SAFETY: `self.event` is a valid CUDA event and caller guarantees `stream` is valid.
            check_cu("cuStreamWaitEvent", unsafe {
                (self.driver.cu_stream_wait_event)(stream, self.event, 0)
            })
        }
    }

    impl Drop for CudaEvent {
        fn drop(&mut self) {
            if !self.event.is_null() {
                // SAFETY: Best-effort bind context and destroy the owned CUDA event once.
                unsafe {
                    let _ = (self.driver.cu_ctx_set_current)(self.context);
                    let _ = (self.driver.cu_event_destroy)(self.event);
                }
            }
        }
    }

    thread_local! {
        static GRAPH_CAPTURE_LAUNCHES: std::cell::RefCell<Option<Vec<(usize, u64)>>> =
            const { std::cell::RefCell::new(None) };
    }

    #[inline]
    fn record_cuda_function_launch(slot: usize, grid_dim: (u32, u32, u32)) {
        let ctas = u64::from(grid_dim.0)
            .saturating_mul(u64::from(grid_dim.1))
            .saturating_mul(u64::from(grid_dim.2));
        let captured = GRAPH_CAPTURE_LAUNCHES.with(|cell| {
            let mut guard = cell.borrow_mut();
            if let Some(buf) = guard.as_mut() {
                buf.push((slot, ctas));
                true
            } else {
                false
            }
        });
        if !captured {
            super::global_kernel_coverage().record_launch(slot, ctas);
        }
    }

    fn collapse_captured_launches(raw: Vec<(usize, u64)>) -> Vec<(usize, u64, u64)> {
        let mut counts: std::collections::HashMap<(usize, u64), u64> =
            std::collections::HashMap::new();
        for (slot, ctas) in raw {
            *counts.entry((slot, ctas)).or_insert(0) += 1;
        }
        counts
            .into_iter()
            .map(|((slot, ctas), n)| (slot, ctas, n))
            .collect()
    }

    /// Instantiated executable CUDA Graph (`CUgraphExec`) for single-call multi-layer replay.
    pub struct CapturedGraph {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        exec: CuGraphExec,
        replay_entries: Vec<(usize, u64, u64)>,
    }

    // SAFETY: `CUgraphExec` is owned exclusively and launched on a synchronized CUDA stream.
    unsafe impl Send for CapturedGraph {}
    unsafe impl Sync for CapturedGraph {}

    impl CapturedGraph {
        /// Replay the captured CUDA graph on `backend`'s stream with a single driver call.
        pub fn launch_on(&self, backend: &CudaBackend) -> Result<()> {
            backend.make_current()?;
            let cov = super::global_kernel_coverage();
            for &(slot, ctas, count) in &self.replay_entries {
                cov.record_launch_n(slot, ctas, count);
            }
            // SAFETY: `self.exec` is a valid instantiated graph and `backend.raw_stream()` is valid.
            let stream = backend.raw_stream();
            check_cu("cuGraphLaunch", unsafe {
                (self.driver.cu_graph_launch)(self.exec, stream)
            })
        }
    }

    impl Drop for CapturedGraph {
        fn drop(&mut self) {
            if !self.exec.is_null() {
                // SAFETY: Best-effort bind context and destroy `self.exec`.
                unsafe {
                    let _ = (self.driver.cu_ctx_set_current)(self.context);
                    let _ = (self.driver.cu_graph_exec_destroy)(self.exec);
                }
            }
        }
    }

    /// Loaded `sm_121` PTX module managed by the CUDA Driver API.
    pub struct PtxModule {
        driver: Arc<CudaDriverApi>,
        context: CuContext,
        module: CuModule,
    }

    // SAFETY: Loaded CUDA module handles remain valid across threads in the same context.
    unsafe impl Send for PtxModule {}
    // SAFETY: Resolving entry points from a loaded CUDA module is thread-safe.
    unsafe impl Sync for PtxModule {}

    impl PtxModule {
        /// Resolve a `.visible .entry` kernel function from this PTX module.
        pub fn get_function(&self, entry_name: &str) -> Result<CudaFunction> {
            // SAFETY: `self.context` is a valid retained primary context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            let c_name = CString::new(entry_name).map_err(|_| {
                KernelError::InvalidArgument(format!("entry name contains NUL: {entry_name}"))
            })?;
            let mut func: CuFunction = ptr::null_mut();
            // SAFETY: `self.module` is a valid loaded `CUmodule` and `c_name` is NUL-terminated.
            check_cu("cuModuleGetFunction", unsafe {
                (self.driver.cu_module_get_function)(&mut func, self.module, c_name.as_ptr())
            })?;
            let coverage_slot = super::global_kernel_coverage().register(entry_name);
            Ok(CudaFunction {
                driver: Arc::clone(&self.driver),
                func,
                coverage_slot,
            })
        }

        /// Resolves a `__device__` global of this module to `(device_ptr, size_bytes)`, so the
        /// host can bind it (e.g. `g_perence_trace_ring`) with a plain `cuMemcpyHtoD`.
        pub fn get_global(&self, name: &str) -> Result<(u64, usize)> {
            // SAFETY: `self.context` is a valid retained primary context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })?;
            let c_name = CString::new(name).map_err(|_| {
                KernelError::InvalidArgument(format!("global name contains NUL: {name}"))
            })?;
            let mut dptr: CuDevicePtr = 0;
            let mut bytes = 0usize;
            // SAFETY: `self.module` is a valid loaded `CUmodule`, both out-pointers are valid
            // stack locals, and `c_name` is NUL-terminated.
            check_cu("cuModuleGetGlobal_v2", unsafe {
                (self.driver.cu_module_get_global)(
                    &mut dptr,
                    &mut bytes,
                    self.module,
                    c_name.as_ptr(),
                )
            })?;
            Ok((dptr, bytes))
        }
    }

    impl Drop for PtxModule {
        fn drop(&mut self) {
            if !self.module.is_null() {
                // SAFETY: Best-effort bind context and unload `self.module`.
                unsafe {
                    let _ = (self.driver.cu_ctx_set_current)(self.context);
                    let _ = (self.driver.cu_module_unload)(self.module);
                }
            }
        }
    }

    /// Callable kernel handle resolved from a [`PtxModule`].
    pub struct CudaFunction {
        driver: Arc<CudaDriverApi>,
        func: CuFunction,
        coverage_slot: usize,
    }

    // SAFETY: `CUfunction` handles are immutable opaque pointers owned by the CUDA context.
    unsafe impl Send for CudaFunction {}
    // SAFETY: Launching a `CUfunction` on synchronized streams is thread-safe.
    unsafe impl Sync for CudaFunction {}

    impl CudaFunction {
        /// Launch this PTX kernel on `stream` with raw kernel parameter pointers.
        ///
        /// # Safety
        /// `kernel_params` must point to an array of pointers matching the exact parameter layout
        /// of the `.entry` signature in PTX.
        pub unsafe fn launch(
            &self,
            grid_dim: (u32, u32, u32),
            block_dim: (u32, u32, u32),
            shared_mem_bytes: u32,
            stream: *mut c_void,
            kernel_params: &mut [*mut c_void],
        ) -> Result<()> {
            record_cuda_function_launch(self.coverage_slot, grid_dim);
            // SAFETY: Caller upholds ABI match between `kernel_params` and the PTX entry signature.
            check_cu("cuLaunchKernel", unsafe {
                (self.driver.cu_launch_kernel)(
                    self.func,
                    grid_dim.0,
                    grid_dim.1,
                    grid_dim.2,
                    block_dim.0,
                    block_dim.1,
                    block_dim.2,
                    shared_mem_bytes,
                    stream,
                    kernel_params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            })
        }

        /// Launch this PTX kernel via `cuLaunchKernelEx` with Blackwell PDL launch attributes so
        /// consecutive kernels on the same stream can overlap tail cleanup with next-kernel setup.
        ///
        /// # Safety
        /// `kernel_params` must point to an array of pointers matching the exact parameter layout
        /// of the `.entry` signature in PTX.
        pub unsafe fn launch_ex(
            &self,
            grid_dim: (u32, u32, u32),
            block_dim: (u32, u32, u32),
            shared_mem_bytes: u32,
            stream: *mut c_void,
            pdl_attrs: PdlLaunchAttrs,
            kernel_params: &mut [*mut c_void],
        ) -> Result<()> {
            if !pdl_attrs.is_enabled() {
                // SAFETY: Caller upholds ABI match between `kernel_params` and the PTX entry signature.
                return unsafe {
                    self.launch(grid_dim, block_dim, shared_mem_bytes, stream, kernel_params)
                };
            }
            let Some(launch_ex_fn) = self.driver.cu_launch_kernel_ex else {
                return Err(KernelError::CudaUnavailable(
                    "cuLaunchKernelEx symbol unavailable in loaded libcuda".to_string(),
                ));
            };
            let mut attr = pdl_attrs.to_cuda_launch_attribute();
            let config = CuLaunchConfig {
                grid_dim_x: grid_dim.0,
                grid_dim_y: grid_dim.1,
                grid_dim_z: grid_dim.2,
                block_dim_x: block_dim.0,
                block_dim_y: block_dim.1,
                block_dim_z: block_dim.2,
                shared_mem_bytes,
                h_stream: stream,
                attrs: ptr::from_mut(&mut attr),
                num_attrs: 1,
            };
            record_cuda_function_launch(self.coverage_slot, grid_dim);
            // SAFETY: `config` and `attr` live for the duration of the `cuLaunchKernelEx` call and
            // caller guarantees `kernel_params` matches the PTX entry signature.
            check_cu("cuLaunchKernelEx", unsafe {
                launch_ex_fn(&config, self.func, kernel_params.as_mut_ptr(), ptr::null_mut())
            })
        }
    }

    /// Native Rust CUDA Driver API + `cuBLASLt` + PTX (`sm_121`) backend targeting NVIDIA GB10.
    pub struct CudaBackend {
        driver: Arc<CudaDriverApi>,
        device: CuDevice,
        context: CuContext,
        stream: CuStream,
        active_stream_override: std::sync::atomic::AtomicPtr<c_void>,
        cublas_lt: OnceLock<Option<CublasLtApi>>,
        ptx_rmsnorm_hc_mix: OnceLock<PtxModule>,
        ptx_ple_gate_value: OnceLock<PtxModule>,
        props: DeviceProperties,
    }

    // SAFETY: Context and stream handles are owned by `CudaBackend` and synchronized on access.
    unsafe impl Send for CudaBackend {}
    // SAFETY: Context activation and driver API calls synchronize through CUDA stream semantics.
    unsafe impl Sync for CudaBackend {}

    impl CudaBackend {
        /// Initialize the CUDA Driver API on `device_ordinal`, retain the primary context, create
        /// a non-blocking stream, query GB10 properties, and opportunistically initialize cuBLASLt.
        pub fn new(device_ordinal: i32) -> Result<Self> {
            let driver = Arc::new(CudaDriverApi::load()?);
            // SAFETY: `cuInit(0)` initializes the CUDA driver once per process.
            check_cu("cuInit", unsafe { (driver.cu_init)(0) })?;

            let mut device: CuDevice = 0;
            // SAFETY: `device` points to valid stack storage.
            check_cu("cuDeviceGet", unsafe {
                (driver.cu_device_get)(&mut device, device_ordinal)
            })?;

            // On integrated unified-memory SoCs (e.g. GB10 Spark), default to
            // `CU_CTX_SCHED_BLOCKING_SYNC` so the isolated GPU worker P-core sleeps in WFI
            // during stream/event waits instead of spinning at 3.9 GHz under `CU_CTX_SCHED_YIELD`.
            // Override with `QWEN4_CUDA_SCHED_MODE=blocking|yield|spin|auto` (or legacy
            // `QWEN4_CUDA_SCHED_YIELD=0|1`). Must be set before retaining the primary context.
            if let Some(set_flags) = driver.cu_device_primary_ctx_set_flags {
                let mut integrated: c_int = 0;
                // SAFETY: `integrated` points to valid stack storage.
                let _ = unsafe {
                    (driver.cu_device_get_attribute)(
                        &mut integrated,
                        CU_DEVICE_ATTRIBUTE_INTEGRATED,
                        device,
                    )
                };
                let sched_mode_env = std::env::var("QWEN4_CUDA_SCHED_MODE").ok();
                let legacy_yield_env = std::env::var("QWEN4_CUDA_SCHED_YIELD").ok();
                if let Some(flag) = resolve_cuda_ctx_sched_flag(
                    integrated != 0,
                    sched_mode_env.as_deref(),
                    legacy_yield_env.as_deref(),
                ) {
                    // Best-effort: returns CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE if already active.
                    // SAFETY: `device` is a valid CUDA device handle.
                    unsafe {
                        let _ = set_flags(device, flag as c_uint);
                    }
                }
            }

            let mut context: CuContext = ptr::null_mut();
            // SAFETY: Retains the primary context for `device`.
            check_cu("cuDevicePrimaryCtxRetain", unsafe {
                (driver.cu_device_primary_ctx_retain)(&mut context, device)
            })?;
            // SAFETY: Activates the retained primary context on the calling thread.
            if let Err(err) = check_cu("cuCtxSetCurrent", unsafe {
                (driver.cu_ctx_set_current)(context)
            }) {
                // SAFETY: Releases the primary context retained above on init failure.
                unsafe {
                    let _ = (driver.cu_device_primary_ctx_release)(device);
                }
                return Err(err);
            }

            let mut stream: CuStream = ptr::null_mut();
            // SAFETY: Creates a non-blocking CUDA stream in the current context.
            if let Err(err) = check_cu("cuStreamCreate", unsafe {
                (driver.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING)
            }) {
                // SAFETY: Releases the primary context retained above on init failure.
                unsafe {
                    let _ = (driver.cu_device_primary_ctx_release)(device);
                }
                return Err(err);
            }

            let props = match Self::query_device_properties(&driver, device) {
                Ok(props) => props,
                Err(err) => {
                    // SAFETY: Destroy created stream and release retained primary context on failure.
                    unsafe {
                        let _ = (driver.cu_stream_destroy)(stream);
                        let _ = (driver.cu_device_primary_ctx_release)(device);
                    }
                    return Err(err);
                }
            };
            let cublas_lt = OnceLock::new();
            let ptx_rmsnorm_hc_mix = OnceLock::new();
            let ptx_ple_gate_value = OnceLock::new();

            Ok(Self {
                driver,
                device,
                context,
                stream,
                active_stream_override: std::sync::atomic::AtomicPtr::new(ptr::null_mut()),
                cublas_lt,
                ptx_rmsnorm_hc_mix,
                ptx_ple_gate_value,
                props,
            })
        }

        fn query_device_properties(
            driver: &CudaDriverApi,
            device: CuDevice,
        ) -> Result<DeviceProperties> {
            let mut name_buf = [0u8; 256];
            // SAFETY: `name_buf` is 256 writable bytes for the NUL-terminated device name.
            check_cu("cuDeviceGetName", unsafe {
                (driver.cu_device_get_name)(
                    name_buf.as_mut_ptr().cast::<c_char>(),
                    name_buf.len() as c_int,
                    device,
                )
            })?;
            let nul_pos = name_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_buf.len());
            let name = String::from_utf8_lossy(&name_buf[..nul_pos]).into_owned();

            let attr = |code: c_int| -> Result<c_int> {
                let mut val: c_int = 0;
                // SAFETY: `val` is valid stack storage.
                check_cu("cuDeviceGetAttribute", unsafe {
                    (driver.cu_device_get_attribute)(&mut val, code, device)
                })?;
                Ok(val)
            };

            let sm_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?.max(0) as u32;
            let sm_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?.max(0) as u32;
            let sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?.max(0) as usize;
            let l2_cache_bytes = attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?.max(0) as usize;
            // `CU_DEVICE_ATTRIBUTE_INTEGRATED` (18) distinguishes unified SoCs like GB10 (`1`)
            // from discrete GPUs with dedicated VRAM like RTX 5090 (`0`).
            let integrated = attr(CU_DEVICE_ATTRIBUTE_INTEGRATED).unwrap_or(0) != 0;
            let unified_addressing = attr(CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING).unwrap_or(0) != 0;
            let managed_memory = attr(CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY).unwrap_or(0) != 0;
            let unified_memory = integrated && (unified_addressing || managed_memory);
            let default_persisting_l2 = default_persisting_l2_bytes(l2_cache_bytes, unified_memory);
            let raw_persisting_l2 = attr(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)
                .ok()
                .filter(|&v| v > 0)
                .map(|v| v as usize)
                .unwrap_or(default_persisting_l2);
            let max_persisting_l2_bytes = if l2_cache_bytes > 0 {
                raw_persisting_l2.min(l2_cache_bytes)
            } else {
                raw_persisting_l2
            };
            let shared_mem_per_sm_bytes =
                attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
                    .unwrap_or(GB10_SHARED_MEM_PER_SM_BYTES as c_int)
                    .max(0) as usize;
            let uses_host_page_tables =
                attr(CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES)
                    .unwrap_or(0)
                    != 0;
            let vmm_supported =
                attr(CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED).unwrap_or(0) != 0;
            let host_numa_vmm_supported =
                attr(CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)
                    .unwrap_or(0)
                    != 0;
            let posix_fd_export_supported =
                attr(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED).unwrap_or(0)
                    != 0;

            Ok(DeviceProperties {
                name,
                sm_major,
                sm_minor,
                sm_count,
                l2_cache_bytes,
                max_persisting_l2_bytes,
                shared_mem_per_sm_bytes,
                unified_memory,
                uses_host_page_tables,
                vmm_supported,
                host_numa_vmm_supported,
                posix_fd_export_supported,
            })
        }

        /// Bind this backend's primary CUDA context to the calling thread.
        pub fn make_current(&self) -> Result<()> {
            // SAFETY: `self.context` is a retained primary CUDA context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })
        }

        /// Synchronize the currently active CUDA stream (or primary stream when no override is set).
        pub fn synchronize(&self) -> Result<()> {
            self.synchronize_raw_stream(self.raw_stream())
        }

        /// Synchronize an explicit raw `CUstream` (e.g. a Green Context decode or compute stream).
        pub fn synchronize_raw_stream(&self, raw_stream: *mut c_void) -> Result<()> {
            self.make_current()?;
            let target = if raw_stream.is_null() {
                self.stream
            } else {
                raw_stream
            };
            // SAFETY: `target` is a valid CUDA stream in this context.
            check_cu("cuStreamSynchronize", unsafe {
                (self.driver.cu_stream_synchronize)(target)
            })
        }

        /// Allocate unified memory (`cuMemAllocManaged`) zero-initialized for `len` elements.
        pub fn alloc_managed<T: bytemuck::Pod>(&self, len: usize) -> Result<ManagedBuffer<T>> {
            self.make_current()?;
            let bytes = len
                .checked_mul(std::mem::size_of::<T>())
                .ok_or_else(|| KernelError::InvalidArgument("managed allocation overflow".into()))?;
            if bytes == 0 {
                return Ok(ManagedBuffer {
                    driver: Arc::clone(&self.driver),
                    context: self.context,
                    ptr: 0,
                    len: 0,
                    _marker: PhantomData,
                });
            }
            let mut ptr: CuDevicePtr = 0;
            // SAFETY: `ptr` points to valid stack storage and `bytes > 0`.
            check_cu("cuMemAllocManaged", unsafe {
                (self.driver.cu_mem_alloc_managed)(&mut ptr, bytes, CU_MEM_ATTACH_GLOBAL)
            })?;
            // SAFETY: `ptr` is valid managed host-accessible memory of `bytes` length.
            unsafe {
                ptr::write_bytes(ptr as *mut u8, 0, bytes);
            }
            Ok(ManagedBuffer {
                driver: Arc::clone(&self.driver),
                context: self.context,
                ptr,
                len,
                _marker: PhantomData,
            })
        }

        /// Allocate unified memory (`cuMemAllocManaged`) for `bytes` raw bytes without an eager
        /// single-threaded zero-fill pass (ideal when parallel `O_DIRECT` or 20-core packing
        /// immediately initializes every byte in parallel).
        pub fn alloc_managed_bytes_raw(&self, bytes: usize) -> Result<ManagedBuffer<u8>> {
            self.make_current()?;
            if bytes == 0 {
                return Ok(ManagedBuffer {
                    driver: Arc::clone(&self.driver),
                    context: self.context,
                    ptr: 0,
                    len: 0,
                    _marker: PhantomData,
                });
            }
            let mut ptr: CuDevicePtr = 0;
            // SAFETY: `ptr` points to valid stack storage and `bytes > 0`.
            check_cu("cuMemAllocManaged", unsafe {
                (self.driver.cu_mem_alloc_managed)(&mut ptr, bytes, CU_MEM_ATTACH_GLOBAL)
            })?;
            Ok(ManagedBuffer {
                driver: Arc::clone(&self.driver),
                context: self.context,
                ptr,
                len: bytes,
                _marker: PhantomData,
            })
        }

        /// JIT-load a `sm_121` PTX module via `cuModuleLoadDataEx`.
        pub fn load_ptx_module(&self, ptx_source: &str) -> Result<PtxModule> {
            self.make_current()?;
            let c_ptx = CString::new(ptx_source).map_err(|_| {
                KernelError::InvalidArgument("PTX source contains interior NUL byte".into())
            })?;
            let mut module: CuModule = ptr::null_mut();
            // SAFETY: `c_ptx` is NUL-terminated PTX source passed with 0 JIT options.
            check_cu("cuModuleLoadDataEx", unsafe {
                (self.driver.cu_module_load_data_ex)(
                    &mut module,
                    c_ptx.as_ptr().cast::<c_void>(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            })?;
            Ok(PtxModule {
                driver: Arc::clone(&self.driver),
                context: self.context,
                module,
            })
        }

        /// Load a pre-compiled `sm_121` CUBIN binary via `cuModuleLoadDataEx`.
        pub fn load_cubin_module(&self, cubin: &[u8]) -> Result<PtxModule> {
            self.make_current()?;
            if cubin.is_empty() {
                return Err(KernelError::InvalidArgument("empty cubin image".into()));
            }
            let mut module: CuModule = ptr::null_mut();
            // SAFETY: `cubin` is a valid ELF cubin byte slice.
            check_cu("cuModuleLoadDataEx", unsafe {
                (self.driver.cu_module_load_data_ex)(
                    &mut module,
                    cubin.as_ptr().cast::<c_void>(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            })?;
            Ok(PtxModule {
                driver: Arc::clone(&self.driver),
                context: self.context,
                module,
            })
        }

        /// Allocate GPU-native device memory (`cuMemAlloc_v2`) WITHOUT an eager zeroing pass
        /// (returns in ~1 ms for 21 GiB when immediately filled by overlapped `O_DIRECT` chunks).
        pub fn alloc_device_bytes_raw(&self, bytes: usize) -> Result<DeviceBuffer> {
            self.make_current()?;
            if bytes == 0 {
                return Ok(DeviceBuffer {
                    driver: Arc::clone(&self.driver),
                    context: self.context,
                    ptr: 0,
                    bytes: 0,
                    vmm_backing: None,
                });
            }
            let mut ptr: CuDevicePtr = 0;
            // SAFETY: `bytes > 0` and `ptr` points to valid stack storage.
            check_cu("cuMemAlloc_v2", unsafe {
                (self.driver.cu_mem_alloc)(&mut ptr, bytes)
            })?;
            Ok(DeviceBuffer {
                driver: Arc::clone(&self.driver),
                context: self.context,
                ptr,
                bytes,
                vmm_backing: None,
            })
        }

        /// Allocates GPU device memory backed by 2 MiB CUDA VMM huge pages whenever VMM is
        /// supported and `bytes >= 2 MiB` (dramatically reducing GPU TLB misses on large weights,
        /// KV slabs, and scratch buffers), falling back cleanly to `cuMemAlloc_v2` otherwise.
        pub fn alloc_device_bytes_vmm_or_raw(&self, bytes: usize) -> Result<DeviceBuffer> {
            if super::should_use_2mib_vmm_backing(bytes, self.props.vmm_supported)
                && let Ok(vmm) = self.alloc_vmm_device_bytes(bytes, false)
            {
                let ptr = vmm.device_ptr();
                return Ok(DeviceBuffer {
                    driver: Arc::clone(&self.driver),
                    context: self.context,
                    ptr,
                    bytes,
                    vmm_backing: Some(vmm),
                });
            }
            self.alloc_device_bytes_raw(bytes)
        }

        /// `true` when this device and loaded CUDA driver support zero-copy `HOST_NUMA` VMM
        /// (`CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 1`).
        pub fn supports_host_numa_vmm(&self) -> bool {
            self.props.host_numa_vmm_supported
                && self.driver.cu_mem_create.is_some()
                && self.driver.cu_mem_address_reserve.is_some()
                && self.driver.cu_mem_map.is_some()
                && self.driver.cu_mem_set_access.is_some()
                && self.driver.cu_mem_get_allocation_granularity.is_some()
        }

        /// Allocates zero-initialized zero-copy `HOST_NUMA` VMM memory accessible at full UMA
        /// bandwidth (~235 GB/s GPU / 110 GB/s CPU on GB10) with both DEVICE and HOST_NUMA RW
        /// access enabled. Never enables hardware compression (`compressionType = 0`).
        pub fn alloc_host_numa_vmm(&self, bytes: usize) -> Result<HostNumaVmmBuffer> {
            self.make_current()?;
            if bytes == 0 {
                return Ok(HostNumaVmmBuffer {
                    driver: Arc::clone(&self.driver),
                    context: self.context,
                    va_ptr: 0,
                    handle: 0,
                    mapped_bytes: 0,
                    logical_bytes: 0,
                });
            }
            let (
                Some(gran_fn),
                Some(create_fn),
                Some(reserve_fn),
                Some(map_fn),
                Some(access_fn),
                Some(release_fn),
                Some(free_fn),
            ) = (
                self.driver.cu_mem_get_allocation_granularity,
                self.driver.cu_mem_create,
                self.driver.cu_mem_address_reserve,
                self.driver.cu_mem_map,
                self.driver.cu_mem_set_access,
                self.driver.cu_mem_release,
                self.driver.cu_mem_address_free,
            )
            else {
                return Err(KernelError::CudaUnavailable(
                    "CUDA VMM symbols unavailable for HOST_NUMA allocation".into(),
                ));
            };

            let prop = CuMemAllocationProp {
                alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
                requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_HOST_NUMA,
                    id: 0,
                },
                win32_handle_metadata: ptr::null_mut(),
                alloc_flags: CuMemAllocationPropAllocFlags {
                    compression_type: 0,
                    gpu_direct_rdma_capable: 0,
                    usage: 0,
                    reserved: [0; 4],
                },
            };
            let mut gran: usize = 0;
            // SAFETY: `gran` and `prop` are valid stack values.
            check_cu("cuMemGetAllocationGranularity", unsafe {
                gran_fn(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
            })?;
            let gran = gran.max(2 * 1024 * 1024);
            let mapped_bytes = bytes
                .div_ceil(gran)
                .checked_mul(gran)
                .ok_or_else(|| KernelError::InvalidArgument("HOST_NUMA VMM size overflow".into()))?;

            let mut handle: CuMemGenericAllocationHandle = 0;
            check_cu("cuMemCreate", unsafe {
                create_fn(&mut handle, mapped_bytes, &prop, 0)
            })?;

            let mut va_ptr: CuDevicePtr = 0;
            if let Err(err) = check_cu("cuMemAddressReserve", unsafe {
                reserve_fn(&mut va_ptr, mapped_bytes, gran, 0, 0)
            }) {
                unsafe {
                    let _ = release_fn(handle);
                }
                return Err(err);
            }

            if let Err(err) = check_cu("cuMemMap", unsafe {
                map_fn(va_ptr, mapped_bytes, 0, handle, 0)
            }) {
                unsafe {
                    let _ = free_fn(va_ptr, mapped_bytes);
                    let _ = release_fn(handle);
                }
                return Err(err);
            }

            let accesses = [
                CuMemAccessDesc {
                    location: CuMemLocation {
                        location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                        id: self.device,
                    },
                    flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                },
                CuMemAccessDesc {
                    location: CuMemLocation {
                        location_type: CU_MEM_LOCATION_TYPE_HOST_NUMA,
                        id: 0,
                    },
                    flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                },
            ];
            if let Err(err) = check_cu("cuMemSetAccess", unsafe {
                access_fn(va_ptr, mapped_bytes, accesses.as_ptr(), accesses.len())
            }) {
                unsafe {
                    if let Some(unmap_fn) = self.driver.cu_mem_unmap {
                        let _ = unmap_fn(va_ptr, mapped_bytes);
                    }
                    let _ = free_fn(va_ptr, mapped_bytes);
                    let _ = release_fn(handle);
                }
                return Err(err);
            }

            // SAFETY: `va_ptr` has `HOST_NUMA` RW access for `mapped_bytes >= bytes`.
            unsafe {
                ptr::write_bytes(va_ptr as *mut u8, 0, bytes);
            }

            Ok(HostNumaVmmBuffer {
                driver: Arc::clone(&self.driver),
                context: self.context,
                va_ptr,
                handle,
                mapped_bytes,
                logical_bytes: bytes,
            })
        }

        /// Allocates a zero-copy `HOST_NUMA` VMM buffer on UMA devices that support it (GB10),
        /// falling back cleanly to a zeroed `DeviceBuffer` on discrete GPUs.
        pub fn alloc_uma_or_device_bytes(&self, bytes: usize) -> Result<UmaDeviceOrVmmBuffer> {
            if self.supports_host_numa_vmm()
                && let Ok(vmm) = self.alloc_host_numa_vmm(bytes)
            {
                return Ok(UmaDeviceOrVmmBuffer::HostNumaVmm(vmm));
            }
            let dev = self.alloc_device_bytes(bytes)?;
            Ok(UmaDeviceOrVmmBuffer::Device(dev))
        }

        /// Allocates a 2 MiB VMM `DEVICE` buffer (optionally exportable as a POSIX FD for the
        /// Architecture F weight-keeper daemon).
        pub fn alloc_vmm_device_bytes(
            &self,
            bytes: usize,
            posix_exportable: bool,
        ) -> Result<VmmDeviceBuffer> {
            self.make_current()?;
            let (
                Some(gran_fn),
                Some(create_fn),
                Some(reserve_fn),
                Some(map_fn),
                Some(access_fn),
                Some(release_fn),
                Some(free_fn),
            ) = (
                self.driver.cu_mem_get_allocation_granularity,
                self.driver.cu_mem_create,
                self.driver.cu_mem_address_reserve,
                self.driver.cu_mem_map,
                self.driver.cu_mem_set_access,
                self.driver.cu_mem_release,
                self.driver.cu_mem_address_free,
            )
            else {
                return Err(KernelError::CudaUnavailable(
                    "CUDA VMM symbols unavailable for VmmDeviceBuffer".into(),
                ));
            };

            let handle_type = if posix_exportable {
                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            } else {
                CU_MEM_HANDLE_TYPE_NONE
            };
            let prop = CuMemAllocationProp {
                alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
                requested_handle_types: handle_type,
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.device,
                },
                win32_handle_metadata: ptr::null_mut(),
                alloc_flags: CuMemAllocationPropAllocFlags {
                    compression_type: 0,
                    gpu_direct_rdma_capable: 0,
                    usage: 0,
                    reserved: [0; 4],
                },
            };
            let mut gran: usize = 0;
            check_cu("cuMemGetAllocationGranularity", unsafe {
                gran_fn(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
            })?;
            let gran = gran.max(super::VMM_2MIB_GRANULARITY);
            let mapped_bytes = super::vmm_2mib_align_bytes(bytes, gran)
                .ok_or_else(|| KernelError::InvalidArgument("VMM device size overflow".into()))?;

            let mut handle: CuMemGenericAllocationHandle = 0;
            check_cu("cuMemCreate", unsafe {
                create_fn(&mut handle, mapped_bytes, &prop, 0)
            })?;

            let mut va_ptr: CuDevicePtr = 0;
            if let Err(err) = check_cu("cuMemAddressReserve", unsafe {
                reserve_fn(&mut va_ptr, mapped_bytes, gran, 0, 0)
            }) {
                unsafe {
                    let _ = release_fn(handle);
                }
                return Err(err);
            }

            if let Err(err) = check_cu("cuMemMap", unsafe {
                map_fn(va_ptr, mapped_bytes, 0, handle, 0)
            }) {
                unsafe {
                    let _ = free_fn(va_ptr, mapped_bytes);
                    let _ = release_fn(handle);
                }
                return Err(err);
            }

            let access = CuMemAccessDesc {
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.device,
                },
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            if let Err(err) = check_cu("cuMemSetAccess", unsafe {
                access_fn(va_ptr, mapped_bytes, &access, 1)
            }) {
                unsafe {
                    if let Some(unmap_fn) = self.driver.cu_mem_unmap {
                        let _ = unmap_fn(va_ptr, mapped_bytes);
                    }
                    let _ = free_fn(va_ptr, mapped_bytes);
                    let _ = release_fn(handle);
                }
                return Err(err);
            }

            Ok(VmmDeviceBuffer {
                driver: Arc::clone(&self.driver),
                context: self.context,
                device_ordinal: self.device,
                va_ptr,
                plan: VmmAllocationPlan::new(mapped_bytes, mapped_bytes, gran),
                mapped_bytes,
                logical_bytes: bytes,
                chunks: vec![(mapped_bytes, handle)],
                posix_exportable,
            })
        }

        /// Imports a POSIX file descriptor exported by another process's [`VmmDeviceBuffer`]
        /// (`cuMemImportFromShareableHandle`) and maps it into this process's GPU VA space.
        pub fn import_vmm_device_from_posix_fd(
            &self,
            fd: i32,
            logical_bytes: usize,
            mapped_bytes: usize,
        ) -> Result<VmmDeviceBuffer> {
            self.make_current()?;
            let (
                Some(import_fn),
                Some(reserve_fn),
                Some(map_fn),
                Some(access_fn),
                Some(release_fn),
                Some(free_fn),
            ) = (
                self.driver.cu_mem_import_from_shareable_handle,
                self.driver.cu_mem_address_reserve,
                self.driver.cu_mem_map,
                self.driver.cu_mem_set_access,
                self.driver.cu_mem_release,
                self.driver.cu_mem_address_free,
            )
            else {
                return Err(KernelError::CudaUnavailable(
                    "CUDA VMM import symbols unavailable".into(),
                ));
            };
            if fd < 0 || mapped_bytes == 0 {
                return Err(KernelError::InvalidArgument(format!(
                    "invalid VMM POSIX FD import args (fd={fd}, mapped_bytes={mapped_bytes})"
                )));
            }

            let mut handle: CuMemGenericAllocationHandle = 0;
            // SAFETY: For `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`, `osHandle` is `(void*)(uintptr_t)fd`.
            check_cu("cuMemImportFromShareableHandle", unsafe {
                import_fn(
                    &mut handle,
                    (fd as usize) as *mut c_void,
                    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                )
            })?;

            let align = 2 * 1024 * 1024;
            let mut va_ptr: CuDevicePtr = 0;
            if let Err(err) = check_cu("cuMemAddressReserve", unsafe {
                reserve_fn(&mut va_ptr, mapped_bytes, align, 0, 0)
            }) {
                unsafe {
                    let _ = release_fn(handle);
                }
                return Err(err);
            }
            if let Err(err) = check_cu("cuMemMap", unsafe {
                map_fn(va_ptr, mapped_bytes, 0, handle, 0)
            }) {
                unsafe {
                    let _ = free_fn(va_ptr, mapped_bytes);
                    let _ = release_fn(handle);
                }
                return Err(err);
            }
            let access = CuMemAccessDesc {
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.device,
                },
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            if let Err(err) = check_cu("cuMemSetAccess", unsafe {
                access_fn(va_ptr, mapped_bytes, &access, 1)
            }) {
                unsafe {
                    if let Some(unmap_fn) = self.driver.cu_mem_unmap {
                        let _ = unmap_fn(va_ptr, mapped_bytes);
                    }
                    let _ = free_fn(va_ptr, mapped_bytes);
                    let _ = release_fn(handle);
                }
                return Err(err);
            }

            Ok(VmmDeviceBuffer {
                driver: Arc::clone(&self.driver),
                context: self.context,
                device_ordinal: self.device,
                va_ptr,
                plan: VmmAllocationPlan::new(mapped_bytes, mapped_bytes, align),
                mapped_bytes,
                logical_bytes,
                chunks: vec![(mapped_bytes, handle)],
                posix_exportable: true,
            })
        }

        /// Creates a spatially partitioned [`CudaGreenContextPair`] splitting the device SMs into
        /// a `plan.decode_sms` decode partition (e.g. 16 SMs on GB10) and a remainder compute
        /// partition (e.g. 32 SMs on GB10 for ViT / QSA prefill).
        pub fn create_green_context_pair(
            &self,
            plan: GreenContextPartitionPlan,
        ) -> Result<CudaGreenContextPair> {
            self.make_current()?;
            let (
                Some(get_res),
                Some(split_sm),
                Some(gen_desc),
                Some(create_gc),
                Some(destroy_gc),
                Some(create_stream),
            ) = (
                self.driver.cu_device_get_dev_resource,
                self.driver.cu_dev_sm_resource_split_by_count,
                self.driver.cu_dev_resource_generate_desc,
                self.driver.cu_green_ctx_create,
                self.driver.cu_green_ctx_destroy,
                self.driver.cu_green_ctx_stream_create,
            )
            else {
                return Err(KernelError::CudaUnavailable(
                    "CUDA 13.0 Green Context symbols unavailable in libcuda".into(),
                ));
            };

            let mut total_res = CuDevResource::zeroed();
            check_cu("cuDeviceGetDevResource", unsafe {
                get_res(self.device, &mut total_res, CU_DEV_RESOURCE_TYPE_SM)
            })?;

            let mut decode_res = CuDevResource::zeroed();
            let mut compute_res = CuDevResource::zeroed();
            let mut nb_groups: c_uint = 1;
            // On 188-SM Blackwell (188 % 8 == 4), when `plan.compute_sms` is a clean 8-SM multiple
            // (e.g. 16..128) while `plan.decode_sms` is not (172..60), splitting compute first
            // preserves exact 8-SM ladder rungs (`16/172` .. `128/60`) with zero rounding collapse.
            // If the driver rejects a remainder below its minimum (e.g. rem=60), gracefully fall
            // back to splitting decode first (e.g. 64 decode / 124 compute).
            let compute_first = plan.compute_sms >= 8
                && plan.compute_sms.is_multiple_of(8)
                && !plan.decode_sms.is_multiple_of(8);
            if compute_first {
                let first_res = check_cu("cuDevSmResourceSplitByCount(compute_first)", unsafe {
                    split_sm(
                        &mut compute_res,
                        &mut nb_groups,
                        &total_res,
                        &mut decode_res,
                        0,
                        plan.compute_sms,
                    )
                });
                if first_res.is_err() || decode_res.sm_count() < 8 {
                    decode_res = CuDevResource::zeroed();
                    compute_res = CuDevResource::zeroed();
                    nb_groups = 1;
                    check_cu("cuDevSmResourceSplitByCount", unsafe {
                        split_sm(
                            &mut decode_res,
                            &mut nb_groups,
                            &total_res,
                            &mut compute_res,
                            0,
                            plan.decode_sms.max(64),
                        )
                    })?;
                }
            } else {
                check_cu("cuDevSmResourceSplitByCount", unsafe {
                    split_sm(
                        &mut decode_res,
                        &mut nb_groups,
                        &total_res,
                        &mut compute_res,
                        0,
                        plan.decode_sms,
                    )
                })?;
            }

            let mut decode_desc: CuDevResourceDesc = ptr::null_mut();
            let mut compute_desc: CuDevResourceDesc = ptr::null_mut();
            check_cu("cuDevResourceGenerateDesc(decode)", unsafe {
                gen_desc(&mut decode_desc, &mut decode_res, 1)
            })?;
            check_cu("cuDevResourceGenerateDesc(compute)", unsafe {
                gen_desc(&mut compute_desc, &mut compute_res, 1)
            })?;

            let mut decode_ctx: CuGreenCtx = ptr::null_mut();
            let mut compute_ctx: CuGreenCtx = ptr::null_mut();
            check_cu("cuGreenCtxCreate(decode)", unsafe {
                create_gc(&mut decode_ctx, decode_desc, self.device, CU_GREEN_CTX_DEFAULT_STREAM)
            })?;
            if let Err(err) = check_cu("cuGreenCtxCreate(compute)", unsafe {
                create_gc(
                    &mut compute_ctx,
                    compute_desc,
                    self.device,
                    CU_GREEN_CTX_DEFAULT_STREAM,
                )
            }) {
                unsafe {
                    let _ = destroy_gc(decode_ctx);
                }
                return Err(err);
            }

            let mut decode_stream: CuStream = ptr::null_mut();
            let mut compute_stream: CuStream = ptr::null_mut();
            if let Err(err) = check_cu("cuGreenCtxStreamCreate(decode)", unsafe {
                create_stream(&mut decode_stream, decode_ctx, CU_STREAM_NON_BLOCKING, 0)
            }) {
                unsafe {
                    let _ = destroy_gc(compute_ctx);
                    let _ = destroy_gc(decode_ctx);
                }
                return Err(err);
            }
            if let Err(err) = check_cu("cuGreenCtxStreamCreate(compute)", unsafe {
                create_stream(&mut compute_stream, compute_ctx, CU_STREAM_NON_BLOCKING, 0)
            }) {
                unsafe {
                    let _ = (self.driver.cu_stream_destroy)(decode_stream);
                    let _ = destroy_gc(compute_ctx);
                    let _ = destroy_gc(decode_ctx);
                }
                return Err(err);
            }

            Ok(CudaGreenContextPair {
                driver: Arc::clone(&self.driver),
                context: self.context,
                compute_ctx,
                decode_ctx,
                compute_stream,
                decode_stream,
                compute_sms: compute_res.sm_count(),
                decode_sms: decode_res.sm_count(),
            })
        }

        /// Creates an [`ElasticVmmKvPool`] reserving `total_bytes` of permanent virtual address
        /// space and initially mapping `initial_mapped_bytes` in 2 MiB chunks.
        pub fn alloc_elastic_vmm_kv_pool(
            &self,
            total_bytes: usize,
            min_resident_bytes: usize,
            initial_mapped_bytes: usize,
        ) -> Result<ElasticVmmKvPool> {
            self.alloc_elastic_vmm_kv_pool_inner(
                total_bytes,
                min_resident_bytes,
                initial_mapped_bytes,
                false,
            )
        }

        /// Allocates an [`ElasticVmmKvPool`] with an extra permanently mapped 2 MiB tail chunk
        /// at `plan.pinned_tail_byte_offset()` so padded CUDA graph dummy KV pages are always
        /// writable without pinning the entire elastic KV range.
        pub fn alloc_elastic_vmm_kv_pool_with_pinned_tail(
            &self,
            elastic_bytes: usize,
            min_resident_bytes: usize,
            initial_mapped_bytes: usize,
        ) -> Result<ElasticVmmKvPool> {
            self.alloc_elastic_vmm_kv_pool_inner(
                elastic_bytes,
                min_resident_bytes,
                initial_mapped_bytes,
                true,
            )
        }

        fn alloc_elastic_vmm_kv_pool_inner(
            &self,
            elastic_bytes: usize,
            min_resident_bytes: usize,
            initial_mapped_bytes: usize,
            pin_tail: bool,
        ) -> Result<ElasticVmmKvPool> {
            self.make_current()?;
            let (Some(gran_fn), Some(reserve_fn)) = (
                self.driver.cu_mem_get_allocation_granularity,
                self.driver.cu_mem_address_reserve,
            ) else {
                return Err(KernelError::CudaUnavailable(
                    "CUDA VMM symbols unavailable for ElasticVmmKvPool".into(),
                ));
            };
            let prop = CuMemAllocationProp {
                alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
                requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.device,
                },
                win32_handle_metadata: ptr::null_mut(),
                alloc_flags: CuMemAllocationPropAllocFlags {
                    compression_type: 0,
                    gpu_direct_rdma_capable: 0,
                    usage: 0,
                    reserved: [0; 4],
                },
            };
            let mut gran: usize = 0;
            check_cu("cuMemGetAllocationGranularity", unsafe {
                gran_fn(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
            })?;
            let plan = if pin_tail {
                ElasticVmmChunkPlan::new_with_pinned_tail(elastic_bytes, gran, min_resident_bytes)
            } else {
                ElasticVmmChunkPlan::new(elastic_bytes, gran, min_resident_bytes)
            };
            let reserved = plan.reserved_bytes();
            let mut va_base: CuDevicePtr = 0;
            check_cu("cuMemAddressReserve", unsafe {
                reserve_fn(&mut va_base, reserved, plan.granularity, 0, 0)
            })?;
            let mut pool = ElasticVmmKvPool {
                driver: Arc::clone(&self.driver),
                context: self.context,
                device: self.device,
                va_base,
                plan,
                handles: Vec::new(),
                pinned_tail_handle: None,
            };
            if let Some(tail_off) = pool.plan.pinned_tail_byte_offset() {
                let (Some(create_fn), Some(map_fn), Some(access_fn), Some(release_fn)) = (
                    self.driver.cu_mem_create,
                    self.driver.cu_mem_map,
                    self.driver.cu_mem_set_access,
                    self.driver.cu_mem_release,
                ) else {
                    return Err(KernelError::CudaUnavailable(
                        "CUDA VMM symbols unavailable for ElasticVmmKvPool pinned tail".into(),
                    ));
                };
                let mut handle: CuMemGenericAllocationHandle = 0;
                check_cu("cuMemCreate", unsafe {
                    create_fn(&mut handle, pool.plan.granularity, &prop, 0)
                })?;
                let tail_va = pool.va_base + tail_off as u64;
                if let Err(err) = check_cu("cuMemMap", unsafe {
                    map_fn(tail_va, pool.plan.granularity, 0, handle, 0)
                }) {
                    unsafe {
                        let _ = release_fn(handle);
                    }
                    return Err(err);
                }
                let access = CuMemAccessDesc {
                    location: CuMemLocation {
                        location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                        id: self.device,
                    },
                    flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                };
                if let Err(err) = check_cu("cuMemSetAccess", unsafe {
                    access_fn(tail_va, pool.plan.granularity, &access, 1)
                }) {
                    unsafe {
                        if let Some(unmap_fn) = self.driver.cu_mem_unmap {
                            let _ = unmap_fn(tail_va, pool.plan.granularity);
                        }
                        let _ = release_fn(handle);
                    }
                    return Err(err);
                }
                pool.pinned_tail_handle = Some(handle);
            }
            pool.ensure_mapped(initial_mapped_bytes)?;
            Ok(pool)
        }

        /// Allocates a 2 MiB VMM-backed device buffer reserving `max_bytes` of contiguous GPU VA
        /// space and initially backing `initial_bytes` with 2 MiB physical chunks (`cuMemCreate`).
        pub fn alloc_vmm_bytes(
            &self,
            initial_bytes: usize,
            max_bytes: usize,
        ) -> Result<VmmDeviceBuffer> {
            self.make_current()?;
            let (Some(cu_gran), Some(cu_reserve), Some(cu_free_va)) = (
                self.driver.cu_mem_get_allocation_granularity,
                self.driver.cu_mem_address_reserve,
                self.driver.cu_mem_address_free,
            ) else {
                return Err(KernelError::CudaUnavailable(
                    "CUDA VMM driver symbols unavailable".into(),
                ));
            };
            let prop = CuMemAllocationProp {
                alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
                requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
                location: CuMemLocation {
                    location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.device,
                },
                win32_handle_metadata: ptr::null_mut(),
                alloc_flags: CuMemAllocationPropAllocFlags {
                    compression_type: 0,
                    gpu_direct_rdma_capable: 0,
                    usage: 0,
                    reserved: [0; 4],
                },
            };
            let mut gran: usize = VMM_DEFAULT_GRANULARITY_BYTES;
            check_cu("cuMemGetAllocationGranularity", unsafe {
                cu_gran(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
            })?;
            let plan = VmmAllocationPlan::new(initial_bytes, max_bytes, gran);
            let mut va_ptr: CuDevicePtr = 0;
            check_cu("cuMemAddressReserve", unsafe {
                cu_reserve(
                    &mut va_ptr,
                    plan.virtual_reserve_bytes,
                    plan.granularity,
                    0,
                    0,
                )
            })?;
            let mut buf = VmmDeviceBuffer {
                driver: Arc::clone(&self.driver),
                context: self.context,
                device_ordinal: self.device,
                va_ptr,
                plan,
                mapped_bytes: 0,
                logical_bytes: initial_bytes,
                chunks: Vec::new(),
                posix_exportable: false,
            };
            if plan.initial_mapped_bytes > 0
                && let Err(err) = buf.grow(plan.initial_mapped_bytes)
            {
                let _ = cu_free_va;
                return Err(err);
            }
            Ok(buf)
        }

        /// Copies `dst.len()` bytes from raw device pointer `src_ptr` into host memory.
        ///
        /// # Safety
        /// `src_ptr` must be valid device memory of at least `dst.len()` bytes in this context.
        pub unsafe fn copy_dtoh_raw(&self, dst: &mut [u8], src_ptr: u64) -> Result<()> {
            if dst.is_empty() {
                return Ok(());
            }
            self.make_current()?;
            check_cu("cuMemcpyDtoH_v2", unsafe {
                (self.driver.cu_memcpy_dtoh)(dst.as_mut_ptr().cast(), src_ptr, dst.len())
            })
        }

        /// Allocate page-locked host memory (`cuMemHostAlloc`) for peak PCIe 5.0 async HtoD DMA.
        pub fn alloc_pinned_host_bytes(&self, bytes: usize) -> Result<PinnedHostBuffer> {
            self.make_current()?;
            if bytes == 0 {
                return Ok(PinnedHostBuffer {
                    driver: Arc::clone(&self.driver),
                    context: self.context,
                    ptr: ptr::null_mut(),
                    len: 0,
                });
            }
            let mut raw: *mut c_void = ptr::null_mut();
            // SAFETY: `raw` points to valid stack storage and `bytes > 0`.
            check_cu("cuMemHostAlloc", unsafe {
                (self.driver.cu_mem_host_alloc)(&mut raw, bytes, CU_MEMHOSTALLOC_PORTABLE)
            })?;
            Ok(PinnedHostBuffer {
                driver: Arc::clone(&self.driver),
                context: self.context,
                ptr: raw.cast::<u8>(),
                len: bytes,
            })
        }

        /// Allocate zero-copy host-mapped pinned memory (`CU_MEMHOSTALLOC_PORTABLE |
        /// CU_MEMHOSTALLOC_DEVICEMAP` + `cuMemHostGetDevicePointer_v2`) zero-initialized on the host.
        pub fn alloc_pinned_mapped_bytes(&self, bytes: usize) -> Result<PinnedMappedBuffer> {
            self.make_current()?;
            if bytes == 0 {
                return Ok(PinnedMappedBuffer {
                    driver: Arc::clone(&self.driver),
                    context: self.context,
                    host_ptr: ptr::null_mut(),
                    dev_ptr: 0,
                    len: 0,
                });
            }
            let mut raw: *mut c_void = ptr::null_mut();
            // SAFETY: `raw` points to valid stack storage and `bytes > 0`.
            check_cu("cuMemHostAlloc", unsafe {
                (self.driver.cu_mem_host_alloc)(
                    &mut raw,
                    bytes,
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                )
            })?;
            let mut dev_ptr: CuDevicePtr = 0;
            if let Err(err) = check_cu("cuMemHostGetDevicePointer_v2", unsafe {
                (self.driver.cu_mem_host_get_device_pointer)(&mut dev_ptr, raw, 0)
            }) {
                // SAFETY: Free host allocation on device-pointer query failure.
                unsafe {
                    let _ = (self.driver.cu_mem_free_host)(raw);
                }
                return Err(err);
            }
            // SAFETY: `raw` is a newly allocated writable host buffer of `bytes` bytes.
            unsafe {
                ptr::write_bytes(raw.cast::<u8>(), 0, bytes);
            }
            Ok(PinnedMappedBuffer {
                driver: Arc::clone(&self.driver),
                context: self.context,
                host_ptr: raw.cast::<u8>(),
                dev_ptr,
                len: bytes,
            })
        }

        /// Asynchronously zero-initialize a `DeviceBuffer` on the backend's primary stream via
        /// `cuMemsetD8Async` (avoids host stalls during cold KV/scratch initialization).
        pub fn memset_zero_async(&self, buf: &DeviceBuffer) -> Result<()> {
            if buf.bytes == 0 || buf.ptr == 0 {
                return Ok(());
            }
            self.make_current()?;
            // SAFETY: `buf.ptr` is a valid device allocation of `buf.bytes` bytes and `self.stream` is live.
            check_cu("cuMemsetD8Async", unsafe {
                (self.driver.cu_memset_d8_async)(buf.ptr, 0, buf.bytes, self.stream)
            })
        }

        /// Asynchronously zero-initialize a `DeviceBuffer` on an explicit `CudaStream`.
        pub fn memset_zero_async_on_stream(
            &self,
            buf: &DeviceBuffer,
            stream: &CudaStream,
        ) -> Result<()> {
            if buf.bytes == 0 || buf.ptr == 0 {
                return Ok(());
            }
            self.make_current()?;
            // SAFETY: `buf.ptr` and `stream.raw()` are valid in the current primary context.
            check_cu("cuMemsetD8Async", unsafe {
                (self.driver.cu_memset_d8_async)(buf.ptr, 0, buf.bytes, stream.raw())
            })
        }

        /// Asynchronously zero-initialize `[ptr .. ptr + bytes)` on a raw `CUstream`.
        ///
        /// # Safety
        /// `ptr` must reference at least `bytes` bytes of valid device memory and `stream` must
        /// be a valid stream in this context.
        pub unsafe fn memset_zero_raw_async(
            &self,
            ptr: u64,
            bytes: usize,
            stream: *mut c_void,
        ) -> Result<()> {
            if bytes == 0 || ptr == 0 {
                return Ok(());
            }
            self.make_current()?;
            // SAFETY: Caller guarantees `ptr`, `bytes`, and `stream` are valid in this context.
            check_cu("cuMemsetD8Async", unsafe {
                (self.driver.cu_memset_d8_async)(ptr, 0, bytes, stream)
            })
        }

        /// Create a dedicated non-blocking CUDA stream for overlapping async HtoD DMA with compute.
        pub fn create_stream(&self) -> Result<CudaStream> {
            self.make_current()?;
            let mut stream: CuStream = ptr::null_mut();
            // SAFETY: Creates a non-blocking stream in the retained primary context.
            check_cu("cuStreamCreate", unsafe {
                (self.driver.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING)
            })?;
            Ok(CudaStream {
                driver: Arc::clone(&self.driver),
                context: self.context,
                stream,
            })
        }

        /// Alias for [`CudaBackend::create_stream`] emphasizing `CU_STREAM_NON_BLOCKING`.
        pub fn create_nonblocking_stream(&self) -> Result<CudaStream> {
            self.create_stream()
        }

        /// Create a lightweight CUDA event (`CU_EVENT_DISABLE_TIMING`) for cross-stream signaling.
        pub fn create_event(&self) -> Result<CudaEvent> {
            self.make_current()?;
            let mut event: CuEvent = ptr::null_mut();
            // SAFETY: Creates a timing-disabled CUDA event in the retained primary context.
            check_cu("cuEventCreate", unsafe {
                (self.driver.cu_event_create)(&mut event, CU_EVENT_DISABLE_TIMING)
            })?;
            Ok(CudaEvent {
                driver: Arc::clone(&self.driver),
                context: self.context,
                event,
            })
        }

        /// Enqueue an asynchronous HtoD DMA copy from page-locked `src_pinned` into device pointer
        /// `dst_dev` on `stream`.
        ///
        /// # Safety
        /// Caller must ensure `dst_dev` references at least `src_pinned.len()` valid device bytes,
        /// `stream` is a valid `CUstream`, and `src_pinned`'s backing memory remains alive and
        /// unmodified until the async copy on `stream` completes.
        pub unsafe fn copy_htod_async_on_stream(
            &self,
            dst_dev: u64,
            src_pinned: &[u8],
            stream: *mut c_void,
        ) -> Result<()> {
            if src_pinned.is_empty() {
                return Ok(());
            }
            self.make_current()?;
            // SAFETY: Caller guarantees valid device range, valid stream, and pinned source lifetime.
            check_cu("cuMemcpyHtoDAsync_v2", unsafe {
                (self.driver.cu_memcpy_htod_async)(
                    dst_dev,
                    src_pinned.as_ptr().cast(),
                    src_pinned.len(),
                    stream,
                )
            })
        }

        /// Thread-safe HtoD copy into a disjoint offset of a `DeviceBuffer` (binds the CUDA
        /// primary context on worker threads so 16 `O_DIRECT` readers overlap DMA cleanly).
        ///
        /// # Safety
        /// Caller must ensure `[dst_base_ptr + dst_offset .. + src.len()]` is a valid, disjoint
        /// region of an active `DeviceBuffer`.
        pub unsafe fn copy_htod_disjoint(
            &self,
            dst_base_ptr: u64,
            dst_offset: usize,
            src: &[u8],
        ) -> Result<()> {
            if src.is_empty() {
                return Ok(());
            }
            self.make_current()?;
            // SAFETY: Caller guarantees disjoint valid range inside a live `DeviceBuffer`.
            check_cu("cuMemcpyHtoD_v2", unsafe {
                (self.driver.cu_memcpy_htod)(
                    dst_base_ptr + dst_offset as u64,
                    src.as_ptr().cast(),
                    src.len(),
                )
            })
        }

        /// Allocate device memory (`cuMemAlloc_v2`) zeroed for static weights and scratch buffers.
        pub fn alloc_device_bytes(&self, bytes: usize) -> Result<DeviceBuffer> {
            self.make_current()?;
            if bytes == 0 {
                return Ok(DeviceBuffer {
                    driver: Arc::clone(&self.driver),
                    context: self.context,
                    ptr: 0,
                    bytes: 0,
                    vmm_backing: None,
                });
            }
            let mut ptr: CuDevicePtr = 0;
            // SAFETY: `bytes > 0` and `ptr` points to valid stack storage.
            check_cu("cuMemAlloc_v2", unsafe {
                (self.driver.cu_mem_alloc)(&mut ptr, bytes)
            })?;
            if let Err(err) = check_cu("cuMemsetD8_v2", unsafe {
                (self.driver.cu_memset_d8)(ptr, 0, bytes)
            }) {
                unsafe {
                    let _ = (self.driver.cu_mem_free)(ptr);
                }
                return Err(err);
            }
            Ok(DeviceBuffer {
                driver: Arc::clone(&self.driver),
                context: self.context,
                ptr,
                bytes,
                vmm_backing: None,
            })
        }

        /// Begin CUDA Graph capture on `self.raw_stream()` (`CU_STREAM_CAPTURE_MODE_GLOBAL = 0` on
        /// primary stream, `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1` on Green Context override streams
        /// so concurrent prefill on a sibling Green Context is unaffected).
        pub fn begin_graph_capture(&self) -> Result<()> {
            self.make_current()?;
            let stream = self.raw_stream();
            let mode = if stream == self.stream { 0 } else { 1 };
            // SAFETY: `stream` is a valid non-default CUDA stream (primary or Green Context decode).
            let res = check_cu("cuStreamBeginCapture_v2", unsafe {
                (self.driver.cu_stream_begin_capture)(stream, mode)
            });
            if res.is_ok() {
                GRAPH_CAPTURE_LAUNCHES.with(|cell| {
                    *cell.borrow_mut() = Some(Vec::with_capacity(64));
                });
            }
            res
        }

        /// End CUDA Graph capture on `self.raw_stream()` and instantiate an executable
        /// `CapturedGraph` for 1-call replay.
        pub fn end_graph_capture(&self) -> Result<CapturedGraph> {
            self.make_current()?;
            let stream = self.raw_stream();
            let captured_raw = GRAPH_CAPTURE_LAUNCHES
                .with(|cell| cell.borrow_mut().take())
                .unwrap_or_default();
            let mut graph: CuGraph = ptr::null_mut();
            // SAFETY: `stream` is currently capturing.
            check_cu("cuStreamEndCapture", unsafe {
                (self.driver.cu_stream_end_capture)(stream, &mut graph)
            })?;
            let mut exec: CuGraphExec = ptr::null_mut();
            let inst_res = check_cu("cuGraphInstantiateWithFlags", unsafe {
                (self.driver.cu_graph_instantiate)(&mut exec, graph, 0)
            });
            // SAFETY: destroy graph template after instantiation (exec owns the compiled nodes).
            unsafe {
                let _ = (self.driver.cu_graph_destroy)(graph);
            }
            inst_res?;
            if let Some(upload) = self.driver.cu_graph_upload {
                // Pre-upload graph allocations right after instantiation so low-VRAM GPUs (e.g.
                // 32 GiB discrete cards) fail gracefully into eager fallback rather than OOM mid-launch.
                if let Err(err) = check_cu("cuGraphUpload", unsafe { upload(exec, stream) }) {
                    // SAFETY: `exec` was instantiated above and is destroyed on upload failure.
                    unsafe {
                        let _ = (self.driver.cu_graph_exec_destroy)(exec);
                    }
                    return Err(err);
                }
            }
            Ok(CapturedGraph {
                driver: Arc::clone(&self.driver),
                context: self.context,
                exec,
                replay_entries: collapse_captured_launches(captured_raw),
            })
        }

        /// Lazily load `libcublasLt.so` on first call and expose the raw `cublasLtHandle_t` if
        /// available on this host (avoids ~150+ ms eager `dlopen` boot overhead when unused).
        pub fn cublaslt_handle(&self) -> Option<*mut c_void> {
            self.cublas_lt
                .get_or_init(|| {
                    let _ = self.make_current();
                    CublasLtApi::load().ok()
                })
                .as_ref()
                .map(CublasLtApi::raw_handle)
        }

        fn cached_ptx_module<'a>(
            &self,
            slot: &'a OnceLock<PtxModule>,
            ptx_source: &str,
        ) -> Result<&'a PtxModule> {
            if let Some(m) = slot.get() {
                return Ok(m);
            }
            let loaded = self.load_ptx_module(ptx_source)?;
            let _ = slot.set(loaded);
            Ok(slot.get().expect("ptx module slot initialized"))
        }

        /// Expose the currently active raw `CUstream` handle (Green Context override when set,
        /// otherwise the primary non-blocking stream).
        pub fn raw_stream(&self) -> *mut c_void {
            let ov = self
                .active_stream_override
                .load(std::sync::atomic::Ordering::Acquire);
            if ov.is_null() { self.stream } else { ov }
        }

        /// Expose the primary (full-GPU) raw `CUstream` handle regardless of active overrides.
        pub fn primary_raw_stream(&self) -> *mut c_void {
            self.stream
        }

        /// Swap the active stream override (`null` restores the primary full-GPU stream) and
        /// return the previous override handle.
        pub fn set_stream_override(&self, raw_stream: *mut c_void) -> *mut c_void {
            self.active_stream_override
                .swap(raw_stream, std::sync::atomic::Ordering::AcqRel)
        }

        /// Configure an explicit raw `CUstream` (e.g., a prefill Green Context stream) with
        /// `CU_ACCESS_PROPERTY_STREAMING` (evict-first) over `[base_ptr, base_ptr + num_bytes)`
        /// so cold weight sweeps do not evict another stream's persisting L2 arena.
        pub fn set_raw_stream_l2_streaming(
            &self,
            raw_stream: *mut c_void,
            base_ptr: u64,
            num_bytes: usize,
        ) -> Result<()> {
            self.make_current()?;
            let target = if raw_stream.is_null() {
                self.stream
            } else {
                raw_stream
            };
            // CUDA caps `accessPolicyWindow.num_bytes` to the device's `maxAccessPolicyWindowSize`
            // (typically 128 MiB-4 GiB; clamp cleanly to 128 MiB so drivers never reject it).
            let win_bytes = num_bytes.min(128 * 1024 * 1024);
            let mut attr = CuStreamAttrValue { _pad: [0; 8] };
            attr.access_policy_window = if win_bytes == 0 || base_ptr == 0 {
                CuAccessPolicyWindow {
                    base_ptr: ptr::null_mut(),
                    num_bytes: 0,
                    hit_ratio: 0.0,
                    hit_prop: L2CachePolicy::Normal as c_uint,
                    miss_prop: L2CachePolicy::Normal as c_uint,
                }
            } else {
                CuAccessPolicyWindow {
                    base_ptr: base_ptr as *mut c_void,
                    num_bytes: win_bytes,
                    hit_ratio: 1.0,
                    hit_prop: L2CachePolicy::EvictFirst as c_uint,
                    miss_prop: L2CachePolicy::EvictFirst as c_uint,
                }
            };
            // SAFETY: `attr` matches CUDA 13.0 `CUstreamAttrValue` ABI for access policy windows.
            check_cu("cuStreamSetAttribute(streaming)", unsafe {
                (self.driver.cu_stream_set_attribute)(
                    target,
                    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                    &attr,
                )
            })
        }

        /// Sets a persisting L2 access policy window on `raw_stream` WITHOUT calling
        /// `cuCtxSetLimit` (which is a context-wide synchronizing operation that would drain
        /// concurrent Green Context streams). Caller relies on boot-time `cuCtxSetLimit`.
        pub fn set_raw_stream_l2_persist_only(
            &self,
            raw_stream: *mut c_void,
            base_ptr: u64,
            num_bytes: usize,
        ) -> Result<usize> {
            self.make_current()?;
            let target = if raw_stream.is_null() {
                self.stream
            } else {
                raw_stream
            };
            let hw_cap = self.props.max_persisting_l2_bytes;
            let effective_bytes = if hw_cap > 0 { num_bytes.min(hw_cap) } else { 0 };
            if effective_bytes == 0 || base_ptr == 0 {
                return Ok(0);
            }
            let mut attr = CuStreamAttrValue { _pad: [0; 8] };
            attr.access_policy_window = CuAccessPolicyWindow {
                base_ptr: base_ptr as *mut c_void,
                num_bytes: effective_bytes,
                hit_ratio: 1.0,
                hit_prop: L2CachePolicy::Persisting as c_uint,
                miss_prop: L2CachePolicy::Normal as c_uint,
            };
            // SAFETY: `attr` matches CUDA 13.0 `CUstreamAttrValue` ABI for access policy windows.
            check_cu("cuStreamSetAttribute(persist_only)", unsafe {
                (self.driver.cu_stream_set_attribute)(
                    target,
                    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                    &attr,
                )
            })?;
            Ok(effective_bytes)
        }

        /// Return `NVIDIA/cuda-rust` (`cutile-rs`) tile launch descriptors for all 6 `sm_121` kernels.
        pub fn cutile_specs(&self) -> Vec<CuTileKernelSpec> {
            all_kernel_specs()
                .into_iter()
                .map(|spec| CuTileKernelSpec {
                    entry: spec.entry_name,
                    target_arch: spec.target_arch,
                    tile_m: spec.tile_shape.m,
                    tile_n: spec.tile_shape.n,
                    tile_k: spec.tile_shape.k,
                    swizzle_group_m: recommended_swizzle_group_m(
                        spec.tile_shape.m.max(1),
                        spec.tile_shape.n.max(1),
                    ),
                })
                .collect()
        }

        /// Apply a persisting L2 cache window via `cuCtxSetLimit` + `cuStreamSetAttribute`,
        /// clamping to this GPU's live `max_persisting_l2_bytes` ceiling (e.g. 18 MiB on GB10 or
        /// up to 64+ MiB on RTX 5090) with `evict_first` streaming miss policy.
        pub fn set_stream_l2_window(
            &self,
            window: L2PersistenceWindow,
        ) -> Result<L2PersistenceWindow> {
            self.make_current()?;
            let hw_cap = self.props.max_persisting_l2_bytes;
            let clamped = window.clamped_to_limit(hw_cap);
            let effective_bytes = clamped.num_bytes;
            if effective_bytes > 0 && clamped.base_ptr == 0 {
                return Err(KernelError::InvalidArgument(
                    "L2PersistenceWindow requires non-null base_ptr when num_bytes > 0".into(),
                ));
            }

            if hw_cap > 0 {
                super::global_kernel_coverage().record_cu_ctx_set_limit();
                // SAFETY: Reserves up to `hw_cap` bytes of device L2 cache for persisting accesses.
                check_cu("cuCtxSetLimit", unsafe {
                    (self.driver.cu_ctx_set_limit)(
                        CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                        effective_bytes,
                    )
                })?;
            }

            // Zero-initialize full 64-byte union before writing active field so no uninitialized
            // padding crosses the CUDA Driver FFI boundary. When `effective_bytes == 0`, CUDA
            // requires `hit_ratio == 0.0` (and null `base_ptr`) to reset the access policy window.
            let mut attr = CuStreamAttrValue { _pad: [0; 8] };
            attr.access_policy_window = if effective_bytes == 0 {
                CuAccessPolicyWindow {
                    base_ptr: ptr::null_mut(),
                    num_bytes: 0,
                    hit_ratio: 0.0,
                    hit_prop: L2CachePolicy::Normal as c_uint,
                    miss_prop: L2CachePolicy::Normal as c_uint,
                }
            } else {
                CuAccessPolicyWindow {
                    base_ptr: clamped.base_ptr as *mut c_void,
                    num_bytes: effective_bytes,
                    hit_ratio: clamped.hit_ratio,
                    hit_prop: clamped.hit_prop as c_uint,
                    miss_prop: clamped.miss_prop as c_uint,
                }
            };
            // SAFETY: `attr` matches CUDA 13.0 `CUstreamAttrValue` ABI for access policy windows.
            check_cu("cuStreamSetAttribute", unsafe {
                (self.driver.cu_stream_set_attribute)(
                    self.raw_stream(),
                    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                    &attr,
                )
            })?;

            Ok(L2PersistenceWindow {
                num_bytes: effective_bytes,
                ..clamped
            })
        }

        /// Pin a device memory range `[ptr, ptr + bytes)` in persisting L2 cache on this backend's
        /// stream using `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)` (gracefully ignoring
        /// non-zero status on older/unsupported drivers) + `cuStreamSetAttribute`
        /// (`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1`, `CU_ACCESS_PROPERTY_PERSISTING`,
        /// `CU_ACCESS_PROPERTY_NORMAL`).
        pub fn set_stream_l2_persist_window(
            &self,
            ptr: u64,
            bytes: usize,
            hit_ratio: f32,
        ) -> Result<()> {
            self.make_current()?;
            let hw_cap = self.props.max_persisting_l2_bytes;
            let effective_bytes = if hw_cap > 0 { bytes.min(hw_cap) } else { 0 };
            if effective_bytes > 0 && ptr == 0 {
                return Err(KernelError::InvalidArgument(
                    "set_stream_l2_persist_window requires non-null ptr when bytes > 0".into(),
                ));
            }

            if effective_bytes > 0 {
                super::global_kernel_coverage().record_cu_ctx_set_limit();
                // SAFETY: Best-effort L2 persisting reservation; ignore non-zero return on older drivers.
                let _ = unsafe {
                    (self.driver.cu_ctx_set_limit)(
                        CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                        effective_bytes,
                    )
                };
            }

            let clamped_ratio = if effective_bytes == 0 || hit_ratio.is_nan() {
                0.0
            } else {
                hit_ratio.clamp(0.0, 1.0)
            };

            let mut attr = CuStreamAttrValue { _pad: [0; 8] };
            attr.access_policy_window = if effective_bytes == 0 {
                CuAccessPolicyWindow {
                    base_ptr: ptr::null_mut(),
                    num_bytes: 0,
                    hit_ratio: 0.0,
                    hit_prop: L2CachePolicy::Normal as c_uint,
                    miss_prop: L2CachePolicy::Normal as c_uint,
                }
            } else {
                CuAccessPolicyWindow {
                    base_ptr: ptr as *mut c_void,
                    num_bytes: effective_bytes,
                    hit_ratio: clamped_ratio,
                    hit_prop: L2CachePolicy::Persisting as c_uint,
                    miss_prop: L2CachePolicy::Normal as c_uint,
                }
            };
            // SAFETY: `attr` matches CUDA Driver API `CUstreamAttrValue` ABI for access policy windows.
            check_cu("cuStreamSetAttribute", unsafe {
                (self.driver.cu_stream_set_attribute)(
                    self.raw_stream(),
                    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                    &attr,
                )
            })
        }

        /// Clear the active persisting L2 access policy window on this backend's stream and reset
        /// `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` to 0 (ignoring driver errors on the limit reset).
        pub fn reset_stream_l2_persist_window(&self) -> Result<()> {
            self.make_current()?;
            let mut attr = CuStreamAttrValue { _pad: [0; 8] };
            attr.access_policy_window = CuAccessPolicyWindow {
                base_ptr: ptr::null_mut(),
                num_bytes: 0,
                hit_ratio: 0.0,
                hit_prop: L2CachePolicy::Normal as c_uint,
                miss_prop: L2CachePolicy::Normal as c_uint,
            };
            // SAFETY: Resets stream access policy window to Normal / 0 bytes.
            check_cu("cuStreamSetAttribute", unsafe {
                (self.driver.cu_stream_set_attribute)(
                    self.raw_stream(),
                    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                    &attr,
                )
            })?;
            // SAFETY: Best-effort release of persisting L2 reservation; ignore unsupported-driver status.
            let _ = unsafe {
                (self.driver.cu_ctx_set_limit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 0)
            };
            Ok(())
        }
    }

    impl Drop for CudaBackend {
        fn drop(&mut self) {
            let _ = self.make_current();
            // Unload cached PTX modules and cuBLASLt handle while the primary CUDA context is active.
            let _ = self.ptx_rmsnorm_hc_mix.take();
            let _ = self.ptx_ple_gate_value.take();
            let _ = self.cublas_lt.take();
            if !self.stream.is_null() {
                // SAFETY: `self.stream` was created by `cuStreamCreate`.
                unsafe {
                    let _ = (self.driver.cu_stream_destroy)(self.stream);
                }
            }
            // SAFETY: Releases the primary context retained in `CudaBackend::new`.
            unsafe {
                let _ = (self.driver.cu_device_primary_ctx_release)(self.device);
            }
        }
    }

    impl ComputeBackend for CudaBackend {
        fn name(&self) -> &'static str {
            "cuda-sm121-driver"
        }

        fn is_cuda(&self) -> bool {
            true
        }

        fn device_properties(&self) -> DeviceProperties {
            self.props.clone()
        }

        fn configure_l2_persistence(
            &self,
            window: L2PersistenceWindow,
        ) -> Result<L2PersistenceWindow> {
            self.set_stream_l2_window(window)
        }

        fn fused_rmsnorm_hc_mix(
            &self,
            params: &RmsNormHcMixParams,
            streams: &[f32],
            hc_weights: &[f32],
            norm_weight: &[f32],
            out: &mut [f32],
        ) -> Result<()> {
            if params.hidden_size == qwen4_core::HIDDEN_SIZE && params.hc_count == qwen4_core::HC_COUNT
            {
                let h = params.hidden_size;
                let hc = params.hc_count;
                if streams.len() != params.num_tokens * hc * h {
                    return Err(KernelError::ShapeMismatch {
                        name: "streams",
                        expected: params.num_tokens * hc * h,
                        actual: streams.len(),
                    });
                }
                if hc_weights.len() != params.num_tokens * hc {
                    return Err(KernelError::ShapeMismatch {
                        name: "hc_weights",
                        expected: params.num_tokens * hc,
                        actual: hc_weights.len(),
                    });
                }
                if norm_weight.len() != h {
                    return Err(KernelError::ShapeMismatch {
                        name: "norm_weight",
                        expected: h,
                        actual: norm_weight.len(),
                    });
                }
                if out.len() != params.num_tokens * h {
                    return Err(KernelError::ShapeMismatch {
                        name: "out",
                        expected: params.num_tokens * h,
                        actual: out.len(),
                    });
                }
                if params.num_tokens == 0 {
                    return Ok(());
                }
                let module = self.cached_ptx_module(
                    &self.ptx_rmsnorm_hc_mix,
                    crate::ptx_kernels::PTX_FUSED_RMSNORM_HC_MIX,
                )?;
                let func = module.get_function("fused_rmsnorm_hc_mix_h2048")?;

                let mut d_streams = self.alloc_managed::<f32>(streams.len())?;
                d_streams.as_mut_slice().copy_from_slice(streams);
                let mut d_hc = self.alloc_managed::<f32>(hc_weights.len())?;
                d_hc.as_mut_slice().copy_from_slice(hc_weights);
                let mut d_norm = self.alloc_managed::<f32>(norm_weight.len())?;
                d_norm.as_mut_slice().copy_from_slice(norm_weight);
                let d_out = self.alloc_managed::<f32>(out.len())?;

                let mut p_streams = d_streams.device_ptr();
                let mut p_hc = d_hc.device_ptr();
                let mut p_norm = d_norm.device_ptr();
                let mut p_out = d_out.device_ptr();
                let mut eps = params.eps;

                let mut args: [*mut c_void; 5] = [
                    ptr::from_mut(&mut p_streams).cast(),
                    ptr::from_mut(&mut p_hc).cast(),
                    ptr::from_mut(&mut p_norm).cast(),
                    ptr::from_mut(&mut p_out).cast(),
                    ptr::from_mut(&mut eps).cast(),
                ];
                // SAFETY: Parameter types match `fused_rmsnorm_hc_mix_h2048` PTX signature.
                unsafe {
                    func.launch(
                        (params.num_tokens as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        self.stream,
                        &mut args,
                    )?;
                }
                self.synchronize()?;
                out.copy_from_slice(d_out.as_slice());
                return Ok(());
            }
            Err(KernelError::Unsupported(format!(
                "CudaBackend::fused_rmsnorm_hc_mix requires hidden_size={} and hc_count={} (got {}, {}); use CpuBackend for reference shapes",
                qwen4_core::HIDDEN_SIZE,
                qwen4_core::HC_COUNT,
                params.hidden_size,
                params.hc_count
            )))
        }

        fn fused_ple_gate_value(
            &self,
            params: &PleGateParams,
            gate: &[f32],
            value: &[f32],
            out: &mut [f32],
        ) -> Result<()> {
            if params.hidden_size == qwen4_core::HIDDEN_SIZE {
                if params.eps <= 0.0 {
                    return Err(KernelError::InvalidArgument(
                        "hidden_size must be non-zero and eps > 0".to_string(),
                    ));
                }
                let total = params.num_tokens * params.hidden_size;
                if gate.len() != total {
                    return Err(KernelError::ShapeMismatch {
                        name: "gate",
                        expected: total,
                        actual: gate.len(),
                    });
                }
                if value.len() != total {
                    return Err(KernelError::ShapeMismatch {
                        name: "value",
                        expected: total,
                        actual: value.len(),
                    });
                }
                if out.len() != total {
                    return Err(KernelError::ShapeMismatch {
                        name: "out",
                        expected: total,
                        actual: out.len(),
                    });
                }
                if params.num_tokens == 0 {
                    return Ok(());
                }
                let module = self.cached_ptx_module(
                    &self.ptx_ple_gate_value,
                    crate::ptx_kernels::PTX_FUSED_PLE_GATE_VALUE,
                )?;
                let func = module.get_function("fused_ple_gate_value_h2048")?;

                let mut d_gate = self.alloc_managed::<f32>(gate.len())?;
                d_gate.as_mut_slice().copy_from_slice(gate);
                let mut d_val = self.alloc_managed::<f32>(value.len())?;
                d_val.as_mut_slice().copy_from_slice(value);
                let d_out = self.alloc_managed::<f32>(out.len())?;

                let mut p_gate = d_gate.device_ptr();
                let mut p_val = d_val.device_ptr();
                let mut p_out = d_out.device_ptr();
                let mut eps = params.eps;

                let mut args: [*mut c_void; 4] = [
                    ptr::from_mut(&mut p_gate).cast(),
                    ptr::from_mut(&mut p_val).cast(),
                    ptr::from_mut(&mut p_out).cast(),
                    ptr::from_mut(&mut eps).cast(),
                ];
                // SAFETY: Parameter types match `fused_ple_gate_value_h2048` PTX signature.
                unsafe {
                    func.launch(
                        (params.num_tokens as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        self.stream,
                        &mut args,
                    )?;
                }
                self.synchronize()?;
                out.copy_from_slice(d_out.as_slice());
                return Ok(());
            }
            Err(KernelError::Unsupported(format!(
                "CudaBackend::fused_ple_gate_value requires hidden_size={} (got {}); use CpuBackend for reference shapes",
                qwen4_core::HIDDEN_SIZE,
                params.hidden_size
            )))
        }

        fn fused_partial_rope_kv_scatter(
            &self,
            _params: &PartialRopeKvParams,
            _io: &mut PartialRopeKvIo<'_>,
        ) -> Result<()> {
            Err(KernelError::Unsupported(
                "CudaBackend::fused_partial_rope_kv_scatter is not implemented on the host-slice trait; dispatch precompiled qwen4_sm120.cubin kernels or use CpuBackend".into(),
            ))
        }

        fn fused_swiglu_nvfp4_gemv(
            &self,
            _x: &[f32],
            _gate_proj: &Nvfp4WeightView<'_>,
            _up_proj: &Nvfp4WeightView<'_>,
            _out: &mut [f32],
        ) -> Result<()> {
            Err(KernelError::Unsupported(
                "CudaBackend::fused_swiglu_nvfp4_gemv is not implemented on the host-slice trait; dispatch precompiled qwen4_sm120.cubin kernels or use CpuBackend".into(),
            ))
        }

        fn fused_linear_attn_step(
            &self,
            _params: &LinearAttnParams,
            _io: &mut LinearAttnIo<'_>,
        ) -> Result<()> {
            Err(KernelError::Unsupported(
                "CudaBackend::fused_linear_attn_step is not implemented on the host-slice trait; dispatch precompiled qwen4_sm120.cubin kernels or use CpuBackend".into(),
            ))
        }

        fn fused_linear_attn_step_bf16_state(
            &self,
            _params: &LinearAttnParams,
            _io: &mut LinearAttnBf16Io<'_>,
        ) -> Result<()> {
            Err(KernelError::Unsupported(
                "CudaBackend::fused_linear_attn_step_bf16_state is not implemented on the host-slice trait; dispatch precompiled qwen4_sm120.cubin kernels or use CpuBackend".into(),
            ))
        }

        fn qsa_sparse_attention(
            &self,
            _params: &QsaSparseAttnParams,
            _io: &mut QsaSparseAttnIo<'_>,
        ) -> Result<Vec<usize>> {
            Err(KernelError::Unsupported(
                "CudaBackend::qsa_sparse_attention is not implemented on the host-slice trait; dispatch precompiled qwen4_sm120.cubin kernels or use CpuBackend".into(),
            ))
        }
    }
}

/// Canonical `nvcc` argument list for compiling `qwen4_sm120.cu` to a Blackwell `.cubin`.
///
/// Uses `-gencode arch=compute_121a,code=sm_121a` on GB10 (`sm_121a`) instead of `-arch=sm_121a`
/// because CUDA 13.0 rejects `-arch=sm_121a` for `mma.sync.aligned.block_scale` PTX instructions.
/// Passes `-DQWEN4_ENABLE_PDL` so `sm_120a` emits `GRIDDEPCONTROL` while `qwen4_sm120.cu`
/// excludes `__CUDA_ARCH__ == 1210` in its PDL helper macros.
pub fn nvcc_cubin_args(sm_major: u32, sm_minor: u32) -> Vec<String> {
    let gencode = if sm_major == 12 && sm_minor >= 1 {
        "arch=compute_121a,code=sm_121a"
    } else {
        "arch=compute_120a,code=sm_120a"
    };
    vec![
        "-O3".to_string(),
        "-gencode".to_string(),
        gencode.to_string(),
        "--use_fast_math".to_string(),
        "-DQWEN4_ENABLE_PDL".to_string(),
        "-cubin".to_string(),
    ]
}

/// 2 MiB CUDA Virtual Memory Management (VMM) physical backing granularity.
pub const VMM_DEFAULT_GRANULARITY_BYTES: usize = 2 * 1024 * 1024;

/// Pure geometry planner for 2 MiB CUDA VMM (`cuMemAddressReserve` / `cuMemCreate`) allocations,
/// enabling elastic KV/SSM backing growth without reallocating or copying existing device pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmmAllocationPlan {
    pub granularity: usize,
    pub virtual_reserve_bytes: usize,
    pub initial_mapped_bytes: usize,
}

impl VmmAllocationPlan {
    pub fn new(initial_bytes: usize, max_bytes: usize, granularity: usize) -> Self {
        let gran = granularity.max(VMM_DEFAULT_GRANULARITY_BYTES);
        let align = |n: usize| n.div_ceil(gran).saturating_mul(gran);
        let initial_mapped_bytes = if initial_bytes == 0 { 0 } else { align(initial_bytes) };
        let virtual_reserve_bytes = align(max_bytes.max(initial_bytes).max(gran));
        Self {
            granularity: gran,
            virtual_reserve_bytes,
            initial_mapped_bytes,
        }
    }

    /// Bytes to map in an additional `cuMemCreate` chunk to cover `target_bytes`.
    pub fn growth_bytes_needed(&self, current_mapped_bytes: usize, target_bytes: usize) -> Option<usize> {
        if target_bytes <= current_mapped_bytes {
            return Some(0);
        }
        let needed_total = target_bytes.div_ceil(self.granularity).checked_mul(self.granularity)?;
        if needed_total > self.virtual_reserve_bytes {
            return None;
        }
        Some(needed_total - current_mapped_bytes)
    }
}

/// Persisting-L2 ceiling used when the driver does not report
/// `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`: 96 MiB on RTX PRO 6000 class L2 (128 MiB),
/// 64 MiB on RTX 5090 class L2 (96 MiB), otherwise the GB10 18 MiB ceiling clamped to the L2 size.
pub fn default_persisting_l2_bytes(l2_cache_bytes: usize, unified_memory: bool) -> usize {
    if !unified_memory && l2_cache_bytes >= RTX_PRO_6000_L2_CACHE_BYTES {
        RTX_PRO_6000_MAX_PERSISTING_L2_BYTES
    } else if !unified_memory && l2_cache_bytes >= RTX5090_L2_CACHE_BYTES {
        RTX5090_MAX_PERSISTING_L2_BYTES
    } else {
        GB10_MAX_PERSISTING_L2_BYTES.min(l2_cache_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qwen4_core::{
        HardwareProfile, RTX5090_SHARED_MEM_PER_SM_BYTES, RTX5090_SM_COUNT,
    };

    #[test]
    fn l2_persistence_window_respects_rtx5090_limit_and_profile() {
        let ssm_30_mib = 30 * 1024 * 1024;
        let rtx = HardwareProfile::rtx_5090();
        let gb10 = HardwareProfile::gb10_spark();

        // RTX 5090 must NOT clamp 30 MiB SSM state to GB10's 18 MiB ceiling.
        let w_rtx = L2PersistenceWindow::for_profile(&rtx, 0x1000, ssm_30_mib, 1.0);
        assert_eq!(w_rtx.num_bytes, ssm_30_mib);
        assert_eq!(w_rtx.hit_prop, L2CachePolicy::Persisting);
        assert_eq!(w_rtx.miss_prop, L2CachePolicy::Normal);

        // Requesting beyond RTX 5090 ceiling clamps to 64 MiB.
        let w_rtx_over =
            L2PersistenceWindow::for_profile(&rtx, 0x2000, 80 * 1024 * 1024, 1.5);
        assert_eq!(w_rtx_over.num_bytes, RTX5090_MAX_PERSISTING_L2_BYTES);
        assert_eq!(w_rtx_over.hit_ratio, 1.0);

        // Explicit limit helper clamps cleanly and handles NaN hit_ratio.
        let w_lim = L2PersistenceWindow::for_limit(0x3000, 50 * 1024 * 1024, 48 * 1024 * 1024, f32::NAN);
        assert_eq!(w_lim.num_bytes, 48 * 1024 * 1024);
        assert_eq!(w_lim.hit_ratio, 0.0);

        // GB10 profile and for_gb10 still clamp to 18 MiB.
        let w_gb10 = L2PersistenceWindow::for_profile(&gb10, 0x4000, ssm_30_mib, 0.8);
        assert_eq!(w_gb10.num_bytes, GB10_MAX_PERSISTING_L2_BYTES);
        assert_eq!(w_gb10, L2PersistenceWindow::for_gb10(0x4000, ssm_30_mib, 0.8));
    }

    #[test]
    fn l2_persistence_window_clamps_rtx_pro_6000_to_96_mib() {
        let pro = HardwareProfile::rtx_pro_6000();
        let w_pro = L2PersistenceWindow::for_profile(&pro, 0x1000, 120 * 1024 * 1024, 1.0);
        assert_eq!(w_pro.num_bytes, RTX_PRO_6000_MAX_PERSISTING_L2_BYTES);
        assert_eq!(w_pro.num_bytes, 96 * 1024 * 1024);

        let w_rtx = L2PersistenceWindow::for_profile(
            &HardwareProfile::rtx_5090(),
            0x2000,
            120 * 1024 * 1024,
            1.0,
        );
        assert_eq!(w_rtx.num_bytes, RTX5090_MAX_PERSISTING_L2_BYTES);
        assert_eq!(w_rtx.num_bytes, 60 * 1024 * 1024);

        let w_gb10 = L2PersistenceWindow::for_profile(
            &HardwareProfile::gb10_spark(),
            0x3000,
            120 * 1024 * 1024,
            1.0,
        );
        assert_eq!(w_gb10.num_bytes, 18 * 1024 * 1024);
    }

    #[test]
    fn default_persisting_l2_fallback_selects_per_device_ceiling() {
        assert_eq!(
            default_persisting_l2_bytes(RTX_PRO_6000_L2_CACHE_BYTES, false),
            RTX_PRO_6000_MAX_PERSISTING_L2_BYTES
        );
        assert_eq!(
            default_persisting_l2_bytes(RTX5090_L2_CACHE_BYTES, false),
            RTX5090_MAX_PERSISTING_L2_BYTES
        );
        assert_eq!(
            default_persisting_l2_bytes(GB10_L2_CACHE_BYTES, true),
            GB10_MAX_PERSISTING_L2_BYTES
        );
        // Unified memory never takes the discrete ceilings, even with a large L2.
        assert_eq!(
            default_persisting_l2_bytes(RTX_PRO_6000_L2_CACHE_BYTES, true),
            GB10_MAX_PERSISTING_L2_BYTES
        );
        // Small discrete L2 clamps the GB10 fallback to the L2 size.
        assert_eq!(default_persisting_l2_bytes(8 * 1024 * 1024, false), 8 * 1024 * 1024);
    }

    #[test]
    fn device_properties_derives_hardware_profile_for_gb10_and_rtx5090() {
        let cpu = CpuBackend;
        let gb10_props = cpu.device_properties();
        assert_eq!(gb10_props.hardware_profile(), HardwareProfile::gb10_spark());

        let rtx_props = DeviceProperties {
            name: "NVIDIA GeForce RTX 5090".to_string(),
            sm_major: 12,
            sm_minor: 0,
            sm_count: RTX5090_SM_COUNT,
            l2_cache_bytes: RTX5090_L2_CACHE_BYTES,
            max_persisting_l2_bytes: RTX5090_MAX_PERSISTING_L2_BYTES,
            shared_mem_per_sm_bytes: RTX5090_SHARED_MEM_PER_SM_BYTES,
            unified_memory: false,
            uses_host_page_tables: false,
            vmm_supported: false,
            host_numa_vmm_supported: false,
            posix_fd_export_supported: false,
        };
        let profile = rtx_props.hardware_profile();
        assert_eq!(profile, HardwareProfile::rtx_5090());
        assert_eq!(profile.target_arch, "sm_120a");
        assert!(!profile.unified_memory);
        assert!(profile.pin_ssm_in_l2);
        assert!(!profile.trim_engram_page_cache);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_pinned_stream_event_api_types_and_traits() {
        fn assert_send_sync<T: Send + Sync>() {}
        fn assert_buf_traits<T: AsRef<[u8]> + AsMut<[u8]> + Send + Sync>() {}

        assert_buf_traits::<PinnedHostBuffer>();
        assert_send_sync::<CudaStream>();
        assert_send_sync::<CudaEvent>();

        // Verify method signatures compile cleanly against the CUDA driver backend.
        let _alloc: fn(&CudaBackend, usize) -> Result<PinnedHostBuffer> =
            CudaBackend::alloc_pinned_host_bytes;
        let _mk_stream: fn(&CudaBackend) -> Result<CudaStream> = CudaBackend::create_stream;
        let _mk_event: fn(&CudaBackend) -> Result<CudaEvent> = CudaBackend::create_event;
        let _copy: unsafe fn(&CudaBackend, u64, &[u8], *mut std::ffi::c_void) -> Result<()> =
            CudaBackend::copy_htod_async_on_stream;
        let _rec: fn(&CudaEvent, &CudaStream) -> Result<()> = CudaEvent::record_on;
        let _wait: fn(&CudaEvent, &CudaStream) -> Result<()> = CudaEvent::wait_on_stream;
        let _rec_raw: unsafe fn(&CudaEvent, *mut std::ffi::c_void) -> Result<()> =
            CudaEvent::record_on_raw;
        let _wait_raw: unsafe fn(&CudaEvent, *mut std::ffi::c_void) -> Result<()> =
            CudaEvent::wait_on_raw_stream;
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_ptx_module_exposes_device_globals_as_ptr_and_size() {
        // `cuModuleGetGlobal_v2` resolves a `__device__` variable (e.g. `g_perence_trace_ring`)
        // to its `(CUdeviceptr, bytes)` pair so the host can bind it with one `cuMemcpyHtoD`.
        let _get_global: fn(&PtxModule, &str) -> Result<(u64, usize)> = PtxModule::get_global;
    }

    #[test]
    fn elastic_vmm_chunk_plan_maps_on_demand_and_reclaims_idle_above_floor() {
        let mib = 1024 * 1024;
        let mut plan = ElasticVmmChunkPlan::new(16 * mib, 2 * mib, 4 * mib);
        assert_eq!(plan.reserved_bytes(), 16 * mib);
        assert_eq!(plan.mapped_bytes(), 0);

        assert_eq!(plan.chunks_to_map_for(mib), Some(0..2));
        plan.mapped_chunks = 2;
        assert_eq!(plan.chunks_to_map_for(3 * mib), None);

        assert_eq!(plan.chunks_to_map_for(11 * mib), Some(2..6));
        plan.mapped_chunks = 6;
        assert_eq!(plan.mapped_bytes(), 12 * mib);

        assert_eq!(plan.chunks_to_reclaim_above(5 * mib), Some(3..6));
        plan.mapped_chunks = 3;

        assert_eq!(plan.chunks_to_reclaim_above(0), Some(2..3));
        plan.mapped_chunks = 2;
        assert_eq!(plan.chunks_to_reclaim_above(0), None);
    }

    #[test]
    fn elastic_vmm_chunk_plan_supports_disjoint_pinned_tail_chunk_for_dummy_kv_page() {
        let mib = 1024 * 1024;
        // 384 MiB elastic KV pool + 1 permanently pinned 2 MiB tail chunk for dummy_kv_page_id.
        let mut plan = ElasticVmmChunkPlan::new_with_pinned_tail(384 * mib, 2 * mib, 8 * mib);
        assert_eq!(plan.total_chunks, 192);
        assert_eq!(plan.pinned_tail_chunks, 1);
        assert_eq!(plan.reserved_bytes(), 386 * mib);
        assert_eq!(plan.pinned_tail_byte_offset(), Some(384 * mib));
        // Growing elastic pages to full 384 MiB maps chunks 0..192 and NEVER touches chunk 192.
        assert_eq!(plan.chunks_to_map_for(384 * mib), Some(0..192));
        plan.mapped_chunks = 192;
        assert_eq!(plan.chunks_to_map_for(386 * mib), None);
        // Reclaiming idle memory shrinks elastic chunks down to floor 4..192 and preserves tail.
        assert_eq!(plan.chunks_to_reclaim_above(0), Some(4..192));
        plan.mapped_chunks = 4;
        assert_eq!(plan.pinned_tail_chunks, 1);
        assert_eq!(plan.mapped_bytes(), 10 * mib);
    }

    #[test]
    fn green_context_partition_plan_and_safety_gates_prevent_spinlock_and_bw_contention() {
        let gb10 = GreenContextPartitionPlan::for_sm_count(GB10_SM_COUNT).unwrap();
        assert_eq!(gb10.compute_sms, 32);
        assert_eq!(gb10.decode_sms, 16);
        assert_eq!(GreenContextPartitionPlan::for_sm_count(8), None);

        // Must be gated OFF when flag is off, when 128-CTA spinlock is active, or during BW prefill MoE.
        assert!(!should_enable_green_context_overlap(false, 48, false, false));
        assert!(!should_enable_green_context_overlap(true, 48, true, false));
        assert!(!should_enable_green_context_overlap(true, 48, false, true));
        // Only enabled when explicitly opted in, spinlock removed, and compute+BW (not BW+BW).
        assert!(should_enable_green_context_overlap(true, 48, false, false));
    }

    #[test]
    fn v15_b7_vmm_2mib_alignment_granularity_and_fallback_policy() {
        const TWO_MIB: usize = 2 * 1024 * 1024;
        assert_eq!(vmm_2mib_align_bytes(0, TWO_MIB), Some(TWO_MIB));
        assert_eq!(vmm_2mib_align_bytes(1, TWO_MIB), Some(TWO_MIB));
        assert_eq!(vmm_2mib_align_bytes(TWO_MIB, TWO_MIB), Some(TWO_MIB));
        assert_eq!(vmm_2mib_align_bytes(TWO_MIB + 1, TWO_MIB), Some(2 * TWO_MIB));
        assert_eq!(vmm_2mib_align_bytes(3 * 1024 * 1024, 4 * 1024 * 1024), Some(4 * 1024 * 1024));
        assert_eq!(vmm_2mib_align_bytes(usize::MAX, TWO_MIB), None);

        assert!(!should_use_2mib_vmm_backing(TWO_MIB, false));
        assert!(!should_use_2mib_vmm_backing(TWO_MIB - 1, true));
        assert!(should_use_2mib_vmm_backing(TWO_MIB, true));
        assert!(should_use_2mib_vmm_backing(21 * 1024 * 1024 * 1024, true));
    }

    #[test]
    fn integrated_soc_defaults_to_blocking_sync_and_honors_overrides() {
        // Integrated unified-memory SoCs (GB10 Spark) pin the GPU worker onto an isolated P-core
        // with zero peer threads, so `CU_CTX_SCHED_YIELD` still spins at 100% / 3.9 GHz. Default
        // to `CU_CTX_SCHED_BLOCKING_SYNC` (0x04) so the core sleeps in WFI during GPU waits.
        assert_eq!(
            resolve_cuda_ctx_sched_flag(true, None, None),
            Some(CU_CTX_SCHED_BLOCKING_SYNC)
        );
        // Discrete GPUs keep the driver default unless explicitly overridden.
        assert_eq!(resolve_cuda_ctx_sched_flag(false, None, None), None);

        // Explicit `QWEN4_CUDA_SCHED_MODE` overrides win over legacy env and hardware default.
        assert_eq!(
            resolve_cuda_ctx_sched_flag(true, Some("spin"), None),
            Some(CU_CTX_SCHED_SPIN)
        );
        assert_eq!(
            resolve_cuda_ctx_sched_flag(true, Some("yield"), None),
            Some(CU_CTX_SCHED_YIELD)
        );
        assert_eq!(
            resolve_cuda_ctx_sched_flag(false, Some("blocking"), None),
            Some(CU_CTX_SCHED_BLOCKING_SYNC)
        );
        assert_eq!(resolve_cuda_ctx_sched_flag(true, Some("auto"), None), None);

        // Legacy `QWEN4_CUDA_SCHED_YIELD` still works when `QWEN4_CUDA_SCHED_MODE` is unset.
        assert_eq!(resolve_cuda_ctx_sched_flag(true, None, Some("0")), None);
        assert_eq!(
            resolve_cuda_ctx_sched_flag(false, None, Some("1")),
            Some(CU_CTX_SCHED_YIELD)
        );
    }
}
