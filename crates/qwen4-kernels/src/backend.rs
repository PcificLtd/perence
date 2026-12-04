//! Compute backend abstraction, GB10 L2 persistence window configuration, exact CPU reference
//! backend, and native Rust CUDA Driver API / `cuBLASLt` / `cutile-rs` hooks
//! (`#[cfg(feature = "cuda")]`).

use qwen4_core::{
    GB10_L2_CACHE_BYTES, GB10_MAX_PERSISTING_L2_BYTES, GB10_SHARED_MEM_PER_SM_BYTES, GB10_SM_COUNT,
};

use crate::fused_ops::{
    LinearAttnBf16Io, LinearAttnIo, LinearAttnParams, Nvfp4WeightView, PartialRopeKvIo,
    PartialRopeKvParams, PleGateParams, QsaSparseAttnIo, QsaSparseAttnParams, RmsNormHcMixParams,
    fused_linear_attn_step, fused_linear_attn_step_bf16_state, fused_partial_rope_kv_scatter,
    fused_ple_gate_value, fused_rmsnorm_hc_mix, fused_swiglu_nvfp4_gemv, qsa_sparse_attention,
};
use crate::ptx_kernels::PdlConfig;
use crate::Result;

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
    /// Build a GB10 persisting L2 window, clamping size to `GB10_MAX_PERSISTING_L2_BYTES` (18 MiB),
    /// clamping `hit_ratio` to `[0.0, 1.0]`, and setting `Persisting` hits with `EvictFirst`
    /// streaming misses.
    pub fn for_gb10(base_ptr: u64, requested_bytes: usize, hit_ratio: f32) -> Self {
        Self {
            base_ptr,
            num_bytes: clamp_l2_window_bytes(requested_bytes),
            hit_ratio: if hit_ratio.is_nan() {
                0.0
            } else {
                hit_ratio.clamp(0.0, 1.0)
            },
            hit_prop: L2CachePolicy::Persisting,
            miss_prop: L2CachePolicy::EvictFirst,
        }
    }

    /// Return a copy of this window clamped to GB10's 18 MiB persisting ceiling and valid ratio.
    pub fn clamped_for_gb10(self) -> Self {
        Self {
            base_ptr: self.base_ptr,
            num_bytes: clamp_l2_window_bytes(self.num_bytes),
            hit_ratio: if self.hit_ratio.is_nan() {
                0.0
            } else {
                self.hit_ratio.clamp(0.0, 1.0)
            },
            hit_prop: self.hit_prop,
            miss_prop: self.miss_prop,
        }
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

#[cfg(feature = "cuda")]
pub use cuda_impl::{
    CapturedGraph, CuTileKernelSpec, CudaBackend, CudaFunction, CudaLaunchAttribute, DeviceBuffer,
    ManagedBuffer, PtxModule,
};

#[cfg(feature = "cuda")]
mod cuda_impl {
    use std::ffi::{CString, c_char, c_int, c_uint, c_void};
    use std::marker::PhantomData;
    use std::ptr;
    use std::sync::Arc;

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
    type CublasLtHandle = *mut c_void;
    type CublasStatus = c_int;

    const CUDA_SUCCESS: CuResult = 0;
    const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
    const CU_MEM_ATTACH_GLOBAL: c_uint = 0x01;
    const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
    const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_uint = 1;
    const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_uint = 0x06;

    const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
    const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
    const CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY: c_int = 83;
    const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
    const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: c_int = 108;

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
    type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CuDevice) -> CuResult;
    type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
    type FnCuCtxSetLimit = unsafe extern "C" fn(c_uint, usize) -> CuResult;
    type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
    type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> CuResult;
    type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
    type FnCuStreamSetAttribute =
        unsafe extern "C" fn(CuStream, c_uint, *const CuStreamAttrValue) -> CuResult;
    type FnCuMemAllocManaged =
        unsafe extern "C" fn(*mut CuDevicePtr, usize, c_uint) -> CuResult;
    type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
    type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
    type FnCuMemcpyHtoD = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
    type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
    type FnCuMemsetD8 = unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult;
    type CuGraph = *mut c_void;
    type CuGraphExec = *mut c_void;
    type FnCuStreamBeginCapture = unsafe extern "C" fn(CuStream, c_int) -> CuResult;
    type FnCuStreamEndCapture = unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult;
    type FnCuGraphInstantiateWithFlags =
        unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
    type FnCuGraphLaunch = unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult;
    type FnCuGraphExecDestroy = unsafe extern "C" fn(CuGraphExec) -> CuResult;
    type FnCuGraphDestroy = unsafe extern "C" fn(CuGraph) -> CuResult;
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
            let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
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
        cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
        cu_ctx_set_current: FnCuCtxSetCurrent,
        cu_ctx_set_limit: FnCuCtxSetLimit,
        cu_stream_create: FnCuStreamCreate,
        cu_stream_destroy: FnCuStreamDestroy,
        cu_stream_synchronize: FnCuStreamSynchronize,
        cu_stream_set_attribute: FnCuStreamSetAttribute,
        cu_mem_alloc_managed: FnCuMemAllocManaged,
        cu_mem_alloc: FnCuMemAlloc,
        cu_mem_free: FnCuMemFree,
        cu_memcpy_htod: FnCuMemcpyHtoD,
        cu_memcpy_dtoh: FnCuMemcpyDtoH,
        cu_memset_d8: FnCuMemsetD8,
        cu_stream_begin_capture: FnCuStreamBeginCapture,
        cu_stream_end_capture: FnCuStreamEndCapture,
        cu_graph_instantiate: FnCuGraphInstantiateWithFlags,
        cu_graph_launch: FnCuGraphLaunch,
        cu_graph_exec_destroy: FnCuGraphExecDestroy,
        cu_graph_destroy: FnCuGraphDestroy,
        cu_module_load_data_ex: FnCuModuleLoadDataEx,
        cu_module_unload: FnCuModuleUnload,
        cu_module_get_function: FnCuModuleGetFunction,
        cu_launch_kernel: FnCuLaunchKernel,
        cu_launch_kernel_ex: Option<FnCuLaunchKernelEx>,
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
                    cu_mem_alloc_managed: load_symbol(lib, "cuMemAllocManaged")?,
                    cu_mem_alloc: load_symbol(lib, "cuMemAlloc_v2")
                        .or_else(|_| load_symbol(lib, "cuMemAlloc"))?,
                    cu_mem_free: load_symbol(lib, "cuMemFree_v2")
                        .or_else(|_| load_symbol(lib, "cuMemFree"))?,
                    cu_memcpy_htod: load_symbol(lib, "cuMemcpyHtoD_v2")
                        .or_else(|_| load_symbol(lib, "cuMemcpyHtoD"))?,
                    cu_memcpy_dtoh: load_symbol(lib, "cuMemcpyDtoH_v2")
                        .or_else(|_| load_symbol(lib, "cuMemcpyDtoH"))?,
                    cu_memset_d8: load_symbol(lib, "cuMemsetD8_v2")
                        .or_else(|_| load_symbol(lib, "cuMemsetD8"))?,
                    cu_stream_begin_capture: load_symbol(lib, "cuStreamBeginCapture_v2")
                        .or_else(|_| load_symbol(lib, "cuStreamBeginCapture"))?,
                    cu_stream_end_capture: load_symbol(lib, "cuStreamEndCapture")?,
                    cu_graph_instantiate: load_symbol(lib, "cuGraphInstantiateWithFlags")?,
                    cu_graph_launch: load_symbol(lib, "cuGraphLaunch")?,
                    cu_graph_exec_destroy: load_symbol(lib, "cuGraphExecDestroy")?,
                    cu_graph_destroy: load_symbol(lib, "cuGraphDestroy")?,
                    cu_module_load_data_ex: load_symbol(lib, "cuModuleLoadDataEx")?,
                    cu_module_unload: load_symbol(lib, "cuModuleUnload")?,
                    cu_module_get_function: load_symbol(lib, "cuModuleGetFunction")?,
                    cu_launch_kernel: load_symbol(lib, "cuLaunchKernel")?,
                    cu_launch_kernel_ex: load_symbol(lib, "cuLaunchKernelEx").ok(),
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
                // SAFETY: `self.ptr` was allocated by `cuMemAllocManaged`.
                unsafe {
                    let _ = (self.driver.cu_mem_free)(self.ptr);
                }
            }
        }
    }

    /// Raw GPU device memory allocation (`cuMemAlloc_v2`) with explicit host<->device copies.
    pub struct DeviceBuffer {
        driver: Arc<CudaDriverApi>,
        ptr: CuDevicePtr,
        bytes: usize,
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
            // SAFETY: `self.ptr` holds at least `dst.len()` bytes of valid device memory.
            check_cu("cuMemcpyDtoH_v2", unsafe {
                (self.driver.cu_memcpy_dtoh)(dst.as_mut_ptr().cast(), self.ptr, dst.len())
            })
        }
    }

    impl Drop for DeviceBuffer {
        fn drop(&mut self) {
            if self.ptr != 0 {
                // SAFETY: `self.ptr` was allocated by `cuMemAlloc_v2` and is freed once.
                unsafe {
                    let _ = (self.driver.cu_mem_free)(self.ptr);
                }
            }
        }
    }

    /// Instantiated executable CUDA Graph (`CUgraphExec`) for single-call multi-layer replay.
    pub struct CapturedGraph {
        driver: Arc<CudaDriverApi>,
        exec: CuGraphExec,
    }

    // SAFETY: `CUgraphExec` is owned exclusively and launched on a synchronized CUDA stream.
    unsafe impl Send for CapturedGraph {}
    unsafe impl Sync for CapturedGraph {}

    impl CapturedGraph {
        /// Replay the captured CUDA graph on `backend`'s stream with a single driver call.
        pub fn launch_on(&self, backend: &CudaBackend) -> Result<()> {
            backend.make_current()?;
            // SAFETY: `self.exec` is a valid instantiated graph and `backend.stream` is valid.
            check_cu("cuGraphLaunch", unsafe {
                (self.driver.cu_graph_launch)(self.exec, backend.stream)
            })
        }
    }

    impl Drop for CapturedGraph {
        fn drop(&mut self) {
            if !self.exec.is_null() {
                // SAFETY: `self.exec` was created by `cuGraphInstantiateWithFlags`.
                unsafe {
                    let _ = (self.driver.cu_graph_exec_destroy)(self.exec);
                }
            }
        }
    }

    /// Loaded `sm_121` PTX module managed by the CUDA Driver API.
    pub struct PtxModule {
        driver: Arc<CudaDriverApi>,
        module: CuModule,
    }

    // SAFETY: Loaded CUDA module handles remain valid across threads in the same context.
    unsafe impl Send for PtxModule {}
    // SAFETY: Resolving entry points from a loaded CUDA module is thread-safe.
    unsafe impl Sync for PtxModule {}

    impl PtxModule {
        /// Resolve a `.visible .entry` kernel function from this PTX module.
        pub fn get_function(&self, entry_name: &str) -> Result<CudaFunction> {
            let c_name = CString::new(entry_name).map_err(|_| {
                KernelError::InvalidArgument(format!("entry name contains NUL: {entry_name}"))
            })?;
            let mut func: CuFunction = ptr::null_mut();
            // SAFETY: `self.module` is a valid loaded `CUmodule` and `c_name` is NUL-terminated.
            check_cu("cuModuleGetFunction", unsafe {
                (self.driver.cu_module_get_function)(&mut func, self.module, c_name.as_ptr())
            })?;
            Ok(CudaFunction {
                driver: Arc::clone(&self.driver),
                func,
            })
        }
    }

    impl Drop for PtxModule {
        fn drop(&mut self) {
            if !self.module.is_null() {
                // SAFETY: `self.module` was loaded via `cuModuleLoadDataEx`.
                unsafe {
                    let _ = (self.driver.cu_module_unload)(self.module);
                }
            }
        }
    }

    /// Callable kernel handle resolved from a [`PtxModule`].
    pub struct CudaFunction {
        driver: Arc<CudaDriverApi>,
        func: CuFunction,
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
        cublas_lt: Option<CublasLtApi>,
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
            let cublas_lt = CublasLtApi::load().ok();

            Ok(Self {
                driver,
                device,
                context,
                stream,
                cublas_lt,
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

            let sm_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? as u32;
            let sm_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)? as u32;
            let sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize;
            let l2_cache_bytes = attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)? as usize;
            let max_persisting_l2_bytes = attr(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)
                .unwrap_or(GB10_MAX_PERSISTING_L2_BYTES as c_int)
                as usize;
            let shared_mem_per_sm_bytes =
                attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
                    .unwrap_or(GB10_SHARED_MEM_PER_SM_BYTES as c_int) as usize;
            let unified_memory = attr(CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY).unwrap_or(0) != 0;

            Ok(DeviceProperties {
                name,
                sm_major,
                sm_minor,
                sm_count,
                l2_cache_bytes,
                max_persisting_l2_bytes: clamp_l2_window_bytes(max_persisting_l2_bytes),
                shared_mem_per_sm_bytes,
                unified_memory,
            })
        }

        /// Bind this backend's primary CUDA context to the calling thread.
        pub fn make_current(&self) -> Result<()> {
            // SAFETY: `self.context` is a retained primary CUDA context.
            check_cu("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })
        }

        /// Synchronize the backend's CUDA stream.
        pub fn synchronize(&self) -> Result<()> {
            self.make_current()?;
            // SAFETY: `self.stream` is a valid CUDA stream.
            check_cu("cuStreamSynchronize", unsafe {
                (self.driver.cu_stream_synchronize)(self.stream)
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
                    ptr: 0,
                    bytes: 0,
                });
            }
            let mut ptr: CuDevicePtr = 0;
            // SAFETY: `bytes > 0` and `ptr` points to valid stack storage.
            check_cu("cuMemAlloc_v2", unsafe {
                (self.driver.cu_mem_alloc)(&mut ptr, bytes)
            })?;
            Ok(DeviceBuffer {
                driver: Arc::clone(&self.driver),
                ptr,
                bytes,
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
                    ptr: 0,
                    bytes: 0,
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
                ptr,
                bytes,
            })
        }

        /// Begin CUDA Graph capture (`CU_STREAM_CAPTURE_MODE_GLOBAL = 0`) on the backend stream.
        pub fn begin_graph_capture(&self) -> Result<()> {
            self.make_current()?;
            // SAFETY: `self.stream` is a valid non-default CUDA stream.
            check_cu("cuStreamBeginCapture_v2", unsafe {
                (self.driver.cu_stream_begin_capture)(self.stream, 0)
            })
        }

        /// End CUDA Graph capture and instantiate an executable `CapturedGraph` for 1-call replay.
        pub fn end_graph_capture(&self) -> Result<CapturedGraph> {
            self.make_current()?;
            let mut graph: CuGraph = ptr::null_mut();
            // SAFETY: stream is currently capturing.
            check_cu("cuStreamEndCapture", unsafe {
                (self.driver.cu_stream_end_capture)(self.stream, &mut graph)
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
            Ok(CapturedGraph {
                driver: Arc::clone(&self.driver),
                exec,
            })
        }

        /// Expose the raw `cublasLtHandle_t` if `libcublasLt.so` is available on this host.
        pub fn cublaslt_handle(&self) -> Option<*mut c_void> {
            self.cublas_lt.as_ref().map(CublasLtApi::raw_handle)
        }

        /// Expose the raw `CUstream` handle for direct PTX kernel launches.
        pub fn raw_stream(&self) -> *mut c_void {
            self.stream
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

        /// Apply a GB10 persisting L2 cache window via `cuCtxSetLimit` + `cuStreamSetAttribute`,
        /// enforcing the 18 MiB ceiling and `evict_first` streaming miss policy.
        pub fn set_stream_l2_window(
            &self,
            window: L2PersistenceWindow,
        ) -> Result<L2PersistenceWindow> {
            self.make_current()?;
            let clamped = window.clamped_for_gb10();
            let hw_cap = self.props.max_persisting_l2_bytes.min(GB10_MAX_PERSISTING_L2_BYTES);
            let effective_bytes = clamped.num_bytes.min(hw_cap);

            // SAFETY: Reserves up to 18 MiB of GB10's 24 MiB L2 cache for persisting accesses.
            check_cu("cuCtxSetLimit", unsafe {
                (self.driver.cu_ctx_set_limit)(
                    CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                    effective_bytes,
                )
            })?;

            // Zero-initialize full 64-byte union before writing active field so no uninitialized
            // padding crosses the CUDA Driver FFI boundary.
            let mut attr = CuStreamAttrValue { _pad: [0; 8] };
            attr.access_policy_window = CuAccessPolicyWindow {
                base_ptr: clamped.base_ptr as *mut c_void,
                num_bytes: effective_bytes,
                hit_ratio: clamped.hit_ratio,
                hit_prop: clamped.hit_prop as c_uint,
                miss_prop: clamped.miss_prop as c_uint,
            };
            // SAFETY: `attr` matches CUDA 13.0 `CUstreamAttrValue` ABI for access policy windows.
            check_cu("cuStreamSetAttribute", unsafe {
                (self.driver.cu_stream_set_attribute)(
                    self.stream,
                    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                    &attr,
                )
            })?;

            Ok(L2PersistenceWindow {
                num_bytes: effective_bytes,
                ..clamped
            })
        }
    }

    impl Drop for CudaBackend {
        fn drop(&mut self) {
            let _ = self.make_current();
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
                let module = self.load_ptx_module(crate::ptx_kernels::PTX_FUSED_RMSNORM_HC_MIX)?;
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
            fused_rmsnorm_hc_mix(params, streams, hc_weights, norm_weight, out)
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
                let module = self.load_ptx_module(crate::ptx_kernels::PTX_FUSED_PLE_GATE_VALUE)?;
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
}
