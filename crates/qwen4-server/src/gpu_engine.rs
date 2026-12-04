//! Live 40-layer NVFP4 + Shipped MTP + SSD Engram + Vision GPU serving engine for
//! `Qwen4-35B-A3B-NVFP4` on NVIDIA GB10 (`sm_121`).
//!
//! Executes the exact 40-layer Qwen4 mathematical forward pass:
//! - Multimodal embedding splice (`embed_tokens_with_mm_to_hc4`) for ViT image tokens
//! - Layer-1 SSD-offloaded PLE/Engram (`fused_ple_engram_layer1_exact_4x2048`, `dilation=3`, `k=4`,
//!   signed-sqrt gate, pre-conv GemmaRMSNorm, overlapped NVMe prefetch during Layer 0)
//! - 30 GatedDeltaNet linear-attention layers with exact causal depthwise conv1d + SiLU
//!   (`gdn_conv1d_silu_8192`) and exact non-shifted `norm_w` (`fused_linear_attn_smem_d128`)
//! - 10 race-free full-attention QSA layers with 3D interleaved mRoPE and full context
//!   (`full_attn_prep_mrope_kv_d256` -> `full_attn_flash_d256`)
//! - 256-expert NVFP4 Top-8 MoE + shared expert + 4-stream Hyper-Connections
//! - Optional 100%-lossless shipped NVFP4 MTP speculative decoding with exact GDN/PLE state rollback.

use std::path::PathBuf;

use crate::qwen4_sampler::SamplingParams;
use crate::qwen4_vision::PreprocessedImage;

/// Configuration for initializing [`LiveQwen4Engine`].
#[derive(Debug, Clone)]
pub struct LiveEngineConfig {
    pub checkpoint_dir: PathBuf,
    pub cache_image: Option<PathBuf>,
    pub cubin_path: PathBuf,
    /// `"nvfp4-dense"` | `"fp8-dense"` | `"stock"`.
    pub precision: String,
    /// `"warm"` (OS page cache) | `"direct"` (`O_DIRECT` cold load).
    pub load_mode: String,
    pub enable_mtp: bool,
    /// Number of speculative MTP draft tokens per verification step (`0`, `1`, `2`, or `3`).
    pub mtp_steps: usize,
    pub enable_ssd_engram: bool,
    pub enable_vision: bool,
    /// Maximum sequence length for BF16 KV caches across all 10 full-attention layers.
    pub max_seq_len: usize,
    /// Maximum pixel budget per image passed to the Qwen3-VL preprocessor.
    pub max_image_pixels: u64,
}

impl Default for LiveEngineConfig {
    fn default() -> Self {
        Self {
            checkpoint_dir: PathBuf::from(
                "/home/maximillan/models/qwen4-35b-a3b/RadixArk--Qwen4-35B-A3B-NVFP4",
            ),
            cache_image: None,
            cubin_path: PathBuf::from("target/qwen4_sm121.cubin"),
            precision: "nvfp4-dense".to_string(),
            load_mode: "warm".to_string(),
            enable_mtp: false,
            mtp_steps: 0,
            enable_ssd_engram: true,
            enable_vision: true,
            max_seq_len: 65_536,
            max_image_pixels: 1_048_576,
        }
    }
}

/// Prepared prompt tokens, 3D mRoPE positions, preprocessed images, and sampling settings
/// passed into [`LiveQwen4Engine::generate_stream`].
#[derive(Debug, Clone)]
pub struct GenerateInput {
    pub prompt_tokens: Vec<i32>,
    pub pos_t: Vec<i32>,
    pub pos_h: Vec<i32>,
    pub pos_w: Vec<i32>,
    pub images: Vec<PreprocessedImage>,
    pub sampling: SamplingParams,
    pub max_tokens: usize,
}

/// Telemetry and termination summary returned by [`LiveQwen4Engine::generate_stream`].
#[derive(Debug, Clone, Default)]
pub struct GenerateSummary {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: &'static str,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub decode_tps: f64,
    pub mtp_drafts: usize,
    pub mtp_accepted: usize,
}

#[cfg(feature = "cuda")]
pub use cuda_engine::LiveQwen4Engine;

#[cfg(feature = "cuda")]
mod cuda_engine {
    use std::collections::{BTreeMap, HashMap, VecDeque};
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::{Context, Result, anyhow, bail};
    use qwen4_core::{
        FULL_ATTENTION_INTERVAL, HC_COUNT, HC_LOWRANK, HIDDEN_SIZE, NUM_EXPERTS, NUM_LAYERS,
        VOCAB_SIZE,
    };
    use qwen4_kernels::{
        CudaBackend, CudaFunction, DeviceBuffer, L2PersistenceWindow, PtxModule, encode_fp8_e4m3,
        encode_nvfp4_e2m1,
    };
    use qwen4_weights::{
        FlatDType, FlatImageHeader, FlatImageLayout, FlatTensorMeta, LoadFilter, MmapHugeAnon,
        SafetensorsIndex, SsdEngramRuntime, WeightsError, read_flat_image_header,
        save_flat_payload_atomic, stream_flat_payload_parallel,
    };
    use serde::Deserialize;
    use tracing::info;

    use super::{GenerateInput, GenerateSummary, LiveEngineConfig};
    use crate::qwen4_sampler::{SamplingParams, TokenDistribution, TokenSampler};
    use crate::qwen4_tokenizer::{ENDOFTEXT_ID, IM_END_ID, IMAGE_PAD_ID, Qwen4Tokenizer};
    use crate::qwen4_vision::VisionEncoderGpu;

    const MAX_PREFILL_CHUNK: usize = 256;
    const GDN_CONV_WEIGHT_BYTES: usize = 8192 * 4 * 2; // [8192, 4] BF16
    const GDN_CONV_STATE_BYTES: usize = 8192 * 3 * 4; // [8192, 3] F32
    const GDN_SSM_STATE_BYTES: usize = 32 * 128 * 128 * 2; // [32, 128, 128] BF16 (1 MiB)
    const PLE_CONV_STATE_BYTES: usize = 8192 * 9 * 4; // [8192, 9] F32 (dilation=3, k=4)
    const HC_STREAM_BYTES: usize = HC_COUNT * HIDDEN_SIZE * 4; // 8192 * 4 = 32 KiB
    const ENGRAM_TRIM_INTERVAL: usize = 256;

    type FnCuMemsetD8Async = unsafe extern "C" fn(u64, u8, usize, *mut c_void) -> c_int;
    type FnCuMemcpyDtoDAsync = unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> c_int;
    type FnCuMemcpyHtoDAsync = unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> c_int;

    type CublasGemmExFn = unsafe extern "C" fn(
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> c_int;
    type CublasDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    const RTLD_NOW: c_int = 2;

    /// Stream-ordered async CUDA Driver memory helpers (`cuMemsetD8Async`, `cuMemcpyDtoDAsync_v2`,
    /// `cuMemcpyHtoDAsync_v2`) loaded dynamically from `libcuda.so.1`.
    struct CudaMemOps {
        lib: *mut c_void,
        memset_d8_async: FnCuMemsetD8Async,
        memcpy_dtod_async: FnCuMemcpyDtoDAsync,
        memcpy_htod_async: FnCuMemcpyHtoDAsync,
    }

    impl CudaMemOps {
        fn load() -> Result<Self> {
            let mut lib = std::ptr::null_mut();
            for cand in ["libcuda.so.1", "libcuda.so"] {
                let c = CString::new(cand)?;
                // SAFETY: `c` is a valid NUL-terminated soname.
                lib = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                bail!("failed to dlopen libcuda.so.1 / libcuda.so");
            }
            // SAFETY: `lib` is a valid dlopen handle for the CUDA driver.
            let load_sym = |names: &[&str]| -> Option<*mut c_void> {
                for &name in names {
                    let Ok(c) = CString::new(name) else {
                        continue;
                    };
                    let ptr = unsafe { dlsym(lib, c.as_ptr()) };
                    if !ptr.is_null() {
                        return Some(ptr);
                    }
                }
                None
            };
            let p_memset = load_sym(&["cuMemsetD8Async"]);
            let p_dtod = load_sym(&["cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync"]);
            let p_htod = load_sym(&["cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync"]);
            let (Some(p_memset), Some(p_dtod), Some(p_htod)) = (p_memset, p_dtod, p_htod) else {
                // SAFETY: `lib` was opened above.
                unsafe {
                    let _ = dlclose(lib);
                }
                bail!("missing required async memcpy/memset symbols in libcuda");
            };
            // SAFETY: Symbols match CUDA Driver API C signatures.
            unsafe {
                Ok(Self {
                    lib,
                    memset_d8_async: std::mem::transmute::<*mut c_void, FnCuMemsetD8Async>(
                        p_memset,
                    ),
                    memcpy_dtod_async: std::mem::transmute::<*mut c_void, FnCuMemcpyDtoDAsync>(
                        p_dtod,
                    ),
                    memcpy_htod_async: std::mem::transmute::<*mut c_void, FnCuMemcpyHtoDAsync>(
                        p_htod,
                    ),
                })
            }
        }

        fn memset_zero_async(&self, dst: u64, bytes: usize, stream: *mut c_void) -> Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: Caller passes a valid device pointer and byte count on `stream`.
            let rc = unsafe { (self.memset_d8_async)(dst, 0, bytes, stream) };
            if rc != 0 {
                bail!("cuMemsetD8Async failed with CUDA status {rc}");
            }
            Ok(())
        }

        fn memcpy_dtod_async(
            &self,
            dst: u64,
            src: u64,
            bytes: usize,
            stream: *mut c_void,
        ) -> Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: Caller passes valid device pointers and byte count on `stream`.
            let rc = unsafe { (self.memcpy_dtod_async)(dst, src, bytes, stream) };
            if rc != 0 {
                bail!("cuMemcpyDtoDAsync_v2 failed with CUDA status {rc}");
            }
            Ok(())
        }

        fn memcpy_htod_async(&self, dst: u64, src: &[u8], stream: *mut c_void) -> Result<()> {
            if src.is_empty() {
                return Ok(());
            }
            // SAFETY: `src` is valid readable host memory and `dst` holds at least `src.len()` bytes.
            let rc =
                unsafe { (self.memcpy_htod_async)(dst, src.as_ptr().cast(), src.len(), stream) };
            if rc != 0 {
                bail!("cuMemcpyHtoDAsync_v2 failed with CUDA status {rc}");
            }
            Ok(())
        }
    }

    impl Drop for CudaMemOps {
        fn drop(&mut self) {
            if !self.lib.is_null() {
                // SAFETY: `self.lib` was opened by `dlopen`.
                unsafe {
                    let _ = dlclose(self.lib);
                }
            }
        }
    }

    /// Runtime `dlopen` wrapper for NVIDIA `libcublas.so.13` (Blackwell `sm_121` BF16 Tensor Cores).
    struct CublasTensorCore {
        lib: *mut c_void,
        handle: *mut c_void,
        gemm_ex: CublasGemmExFn,
        destroy: CublasDestroyFn,
    }

    impl CublasTensorCore {
        fn new(stream: *mut c_void) -> Option<Self> {
            let mut lib = std::ptr::null_mut();
            for cand in ["libcublas.so.13", "libcublas.so.12", "libcublas.so"] {
                let c = CString::new(cand).ok()?;
                // SAFETY: `c` is a valid NUL-terminated library soname.
                lib = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }
            // SAFETY: Symbols match NVIDIA cuBLAS C ABI.
            unsafe {
                let load = |name: &str| -> *mut c_void {
                    let c = CString::new(name).expect("valid C symbol name");
                    dlsym(lib, c.as_ptr())
                };
                let p_create = load("cublasCreate_v2");
                let p_set_stream = load("cublasSetStream_v2");
                let p_gemm_ex = load("cublasGemmEx");
                let p_destroy = load("cublasDestroy_v2");
                if p_create.is_null()
                    || p_set_stream.is_null()
                    || p_gemm_ex.is_null()
                    || p_destroy.is_null()
                {
                    let _ = dlclose(lib);
                    return None;
                }
                let create = std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut *mut c_void) -> c_int,
                >(p_create);
                let set_stream = std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
                >(p_set_stream);
                let mut handle = std::ptr::null_mut();
                if create(&mut handle) != 0 || set_stream(handle, stream) != 0 {
                    let _ = dlclose(lib);
                    return None;
                }
                Some(Self {
                    lib,
                    handle,
                    gemm_ex: std::mem::transmute::<*mut c_void, CublasGemmExFn>(p_gemm_ex),
                    destroy: std::mem::transmute::<*mut c_void, CublasDestroyFn>(p_destroy),
                })
            }
        }

        /// Computes row-major `Y[B, N] (F32) = X[B, K] (BF16) * W[N, K]^T (BF16)` on Tensor Cores.
        fn gemm_bf16_f32(
            &self,
            w_bf16: u64,
            x_bf16: u64,
            y_f32: u64,
            dims: (i32, i32, i32),
        ) -> Result<()> {
            const CUBLAS_OP_N: c_int = 0;
            const CUBLAS_OP_T: c_int = 1;
            const CUDA_R_32F: c_int = 0;
            const CUDA_R_16BF: c_int = 14;
            const CUBLAS_COMPUTE_32F: c_int = 68;
            const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;
            let (n, b, k) = dims;
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            // SAFETY: Device pointers and dimensions match cuBLAS column-major transposed layout.
            let status = unsafe {
                (self.gemm_ex)(
                    self.handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n,
                    b,
                    k,
                    (&alpha as *const f32).cast(),
                    w_bf16 as *const c_void,
                    CUDA_R_16BF,
                    k,
                    x_bf16 as *const c_void,
                    CUDA_R_16BF,
                    k,
                    (&beta as *const f32).cast(),
                    y_f32 as *mut c_void,
                    CUDA_R_32F,
                    n,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            };
            if status != 0 {
                bail!("cublasGemmEx failed with status {status}");
            }
            Ok(())
        }
    }

    impl Drop for CublasTensorCore {
        fn drop(&mut self) {
            // SAFETY: `self.handle` and `self.lib` were initialized in `CublasTensorCore::new`.
            unsafe {
                let _ = (self.destroy)(self.handle);
                let _ = dlclose(self.lib);
            }
        }
    }

    #[inline]
    fn bf16_to_f32(raw: &[u8], idx: usize) -> f32 {
        let bits = u16::from_le_bytes([raw[idx * 2], raw[idx * 2 + 1]]);
        f32::from_bits(u32::from(bits) << 16)
    }

    #[inline]
    fn i32_slice_as_bytes(s: &[i32]) -> &[u8] {
        // SAFETY: `i32` has no padding bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
    }

    #[inline]
    fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
        // SAFETY: `f32` has no padding bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
    }

    #[inline]
    fn f32_slice_as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
        // SAFETY: `f32` has no padding bytes and accepts all bit patterns.
        unsafe {
            std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(s))
        }
    }

    struct DeviceFlatWeights {
        header: FlatImageHeader,
        index: HashMap<String, usize>,
        buf: DeviceBuffer,
    }

    impl DeviceFlatWeights {
        fn new(header: FlatImageHeader, buf: DeviceBuffer) -> Self {
            let mut index = HashMap::with_capacity(header.tensors.len());
            for (i, t) in header.tensors.iter().enumerate() {
                index.insert(t.name.clone(), i);
            }
            Self { header, index, buf }
        }

        fn contains(&self, name: &str) -> bool {
            self.index.contains_key(name)
        }

        fn data_len(&self) -> usize {
            self.header.data_len as usize
        }

        fn tensor_ptr(&self, name: &str) -> Result<(u64, &FlatTensorMeta)> {
            let i = *self
                .index
                .get(name)
                .ok_or_else(|| anyhow!("missing tensor `{name}` in GPU weight image"))?;
            let meta = &self.header.tensors[i];
            Ok((self.buf.device_ptr() + meta.offset, meta))
        }
    }

    #[derive(Clone, Copy)]
    struct GpuView {
        ptr: u64,
    }

    impl GpuView {
        #[inline]
        fn device_ptr(&self) -> u64 {
            self.ptr
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum DensePrecision {
        StockBf16,
        Fp8Dense,
        Nvfp4Dense,
    }

    impl DensePrecision {
        fn parse(s: &str) -> Result<Self> {
            match s {
                "stock" => Ok(Self::StockBf16),
                "fp8-dense" => Ok(Self::Fp8Dense),
                "nvfp4-dense" => Ok(Self::Nvfp4Dense),
                other => bail!(
                    "unsupported precision {other:?}: expected \"nvfp4-dense\", \"fp8-dense\", or \"stock\""
                ),
            }
        }

        fn as_str(self) -> &'static str {
            match self {
                Self::StockBf16 => "stock",
                Self::Fp8Dense => "fp8-dense",
                Self::Nvfp4Dense => "nvfp4-dense",
            }
        }
    }

    enum DenseWeight {
        Bf16 {
            buf: GpuView,
            n: i32,
            k: i32,
        },
        Fp8 {
            w: GpuView,
            scales: GpuView,
            n: i32,
            k: i32,
        },
        Nvfp4 {
            w: GpuView,
            scales: GpuView,
            tensor_scale: f32,
            n: i32,
            k: i32,
        },
    }

    struct HcWeightsGpu {
        hc_norm: GpuView,
        down: DenseWeight,
        up: DenseWeight,
        inject: Option<DenseWeight>,
    }

    struct LinearAttnGpu {
        in_proj_qkv: DenseWeight,
        in_proj_z: DenseWeight,
        in_proj_a: DenseWeight,
        in_proj_b: DenseWeight,
        conv1d_w: GpuView,        // [8192, 4] BF16
        a_log: GpuView,           // [32] BF16
        dt_bias: GpuView,         // [32] BF16
        norm: GpuView,            // [128] BF16
        out_proj: DenseWeight,
        conv_state: DeviceBuffer, // [8192, 3] F32
        ssm_state: DeviceBuffer,  // [32, 128, 128] BF16
    }

    struct FullAttnGpu {
        q_proj: DenseWeight,
        k_proj: DenseWeight,
        v_proj: DenseWeight,
        o_proj: DenseWeight,
        q_norm: GpuView,
        k_norm: GpuView,
        k_cache: DeviceBuffer, // [max_seq_len, 2, 256] BF16
        v_cache: DeviceBuffer, // [max_seq_len, 2, 256] BF16
    }

    enum AttnGpu {
        Linear(LinearAttnGpu),
        Full(FullAttnGpu),
    }

    struct MoeGpu {
        router_gate: DenseWeight,
        gate_u8: GpuView,
        gate_sc: GpuView,
        gate_ts: GpuView,
        up_u8: GpuView,
        up_sc: GpuView,
        up_ts: GpuView,
        down_u8: GpuView,
        down_sc: GpuView,
        down_ts: GpuView,
        shared_gate_proj: DenseWeight,
        shared_up_proj: DenseWeight,
        shared_down_proj: DenseWeight,
        shared_gate_w: DenseWeight,
    }

    struct LayerGpu {
        attn_hc: HcWeightsGpu,
        attn: AttnGpu,
        mlp_hc: HcWeightsGpu,
        moe: MoeGpu,
    }

    struct PleLayer1Gpu {
        key_proj: DenseWeight,
        value_proj: DenseWeight,
        norm_query: GpuView,
        norm_key: GpuView,
        norm_conv: GpuView,
        conv1d: GpuView,
        conv_state: DeviceBuffer, // [8192, 9] F32 (dilation=3, k=4)
    }

    struct MtpGpu {
        pre_fc_norm_embedding: GpuView,
        pre_fc_norm_hidden: GpuView,
        fc_embedding: DenseWeight,
        fc_hidden: DenseWeight,
        layer0: LayerGpu,
        final_hc: HcWeightsGpu,
    }

    /// GPU-side snapshot of all 30 GDN recurrent states + Layer-1 PLE conv state for exact
    /// lossless rollback when an MTP speculative draft token is rejected.
    struct StateSnapshot {
        gdn_ssm_backup: DeviceBuffer,
        gdn_conv_backup: DeviceBuffer,
        ple_conv_backup: Option<DeviceBuffer>,
    }

    impl StateSnapshot {
        fn new(backend: &CudaBackend, num_linear_layers: usize, has_ple: bool) -> Result<Self> {
            let gdn_ssm_backup = backend
                .alloc_device_bytes_raw(num_linear_layers * GDN_SSM_STATE_BYTES)
                .context("alloc GDN ssm snapshot")?;
            let gdn_conv_backup = backend
                .alloc_device_bytes_raw(num_linear_layers * GDN_CONV_STATE_BYTES)
                .context("alloc GDN conv snapshot")?;
            let ple_conv_backup = if has_ple {
                Some(
                    backend
                        .alloc_device_bytes_raw(PLE_CONV_STATE_BYTES)
                        .context("alloc PLE conv snapshot")?,
                )
            } else {
                None
            };
            Ok(Self {
                gdn_ssm_backup,
                gdn_conv_backup,
                ple_conv_backup,
            })
        }

        fn save_from(
            &self,
            mem: &CudaMemOps,
            stream: *mut c_void,
            layers: &[LayerGpu],
            ple: Option<&PleLayer1Gpu>,
        ) -> Result<()> {
            let mut lin_idx = 0usize;
            for layer in layers {
                if let AttnGpu::Linear(la) = &layer.attn {
                    let ssm_dst =
                        self.gdn_ssm_backup.device_ptr() + (lin_idx * GDN_SSM_STATE_BYTES) as u64;
                    let conv_dst =
                        self.gdn_conv_backup.device_ptr() + (lin_idx * GDN_CONV_STATE_BYTES) as u64;
                    mem.memcpy_dtod_async(
                        ssm_dst,
                        la.ssm_state.device_ptr(),
                        GDN_SSM_STATE_BYTES,
                        stream,
                    )?;
                    mem.memcpy_dtod_async(
                        conv_dst,
                        la.conv_state.device_ptr(),
                        GDN_CONV_STATE_BYTES,
                        stream,
                    )?;
                    lin_idx += 1;
                }
            }
            if let (Some(ple_gpu), Some(ple_bak)) = (ple, &self.ple_conv_backup) {
                mem.memcpy_dtod_async(
                    ple_bak.device_ptr(),
                    ple_gpu.conv_state.device_ptr(),
                    PLE_CONV_STATE_BYTES,
                    stream,
                )?;
            }
            Ok(())
        }

        fn restore_to(
            &self,
            mem: &CudaMemOps,
            stream: *mut c_void,
            layers: &[LayerGpu],
            ple: Option<&PleLayer1Gpu>,
        ) -> Result<()> {
            let mut lin_idx = 0usize;
            for layer in layers {
                if let AttnGpu::Linear(la) = &layer.attn {
                    let ssm_src =
                        self.gdn_ssm_backup.device_ptr() + (lin_idx * GDN_SSM_STATE_BYTES) as u64;
                    let conv_src =
                        self.gdn_conv_backup.device_ptr() + (lin_idx * GDN_CONV_STATE_BYTES) as u64;
                    mem.memcpy_dtod_async(
                        la.ssm_state.device_ptr(),
                        ssm_src,
                        GDN_SSM_STATE_BYTES,
                        stream,
                    )?;
                    mem.memcpy_dtod_async(
                        la.conv_state.device_ptr(),
                        conv_src,
                        GDN_CONV_STATE_BYTES,
                        stream,
                    )?;
                    lin_idx += 1;
                }
            }
            if let (Some(ple_gpu), Some(ple_bak)) = (ple, &self.ple_conv_backup) {
                mem.memcpy_dtod_async(
                    ple_gpu.conv_state.device_ptr(),
                    ple_bak.device_ptr(),
                    PLE_CONV_STATE_BYTES,
                    stream,
                )?;
            }
            Ok(())
        }
    }

    struct Kernels {
        _module: PtxModule,
        gemv_bf16_b1: CudaFunction,
        gemv_bf16_b1_small_n: CudaFunction,
        gemv_bf16_b8: CudaFunction,
        gemv_bf16_b16: CudaFunction,
        gemv_fp8_b1: CudaFunction,
        gemv_fp8_b1_small_n: CudaFunction,
        gemv_fp8_b8: CudaFunction,
        gemv_fp8_b16: CudaFunction,
        gemv_nvfp4_b1: CudaFunction,
        gemv_nvfp4_b1_small_n: CudaFunction,
        gemv_nvfp4_b2: CudaFunction,
        gemv_nvfp4_b4: CudaFunction,
        gemv_nvfp4_b8_bf16x2: CudaFunction,
        grouped_gemma_rmsnorm_8192: CudaFunction,
        gemma_rmsnorm_2048: CudaFunction,
        mtp_broadcast_add_4x2048: CudaFunction,
        fused_ple_engram_layer1_exact_4x2048: CudaFunction,
        gdn_conv1d_silu_8192: CudaFunction,
        full_attn_prep_mrope_kv_d256: CudaFunction,
        full_attn_flash_d256: CudaFunction,
        hc_silu_div4: CudaFunction,
        hc_mix_reduce_4x2048: CudaFunction,
        hc_combine_4x2048: CudaFunction,
        fused_hc_up_mix_bf16: CudaFunction,
        fused_hc_up_mix_fp8: CudaFunction,
        fused_hc_up_mix_nvfp4: CudaFunction,
        hc_inject_splitk32_bf16: CudaFunction,
        fused_hc_combine_from_splitk32_4x2048: CudaFunction,
        fused_shared_gate_up_swiglu_bf16: CudaFunction,
        fused_shared_gate_up_swiglu_fp8: CudaFunction,
        fused_shared_gate_up_swiglu_nvfp4: CudaFunction,
        fused_linear_attn_smem_d128: CudaFunction,
        moe_router_top8_256: CudaFunction,
        moe_group_experts: CudaFunction,
        moe_init_shared_out: CudaFunction,
        moe_nvfp4_gate_up_swiglu: CudaFunction,
        moe_nvfp4_down_reduce: CudaFunction,
        moe_nvfp4_gate_up_swiglu_b1: CudaFunction,
        moe_nvfp4_down_reduce_b1: CudaFunction,
        swiglu_vec: CudaFunction,
        embed_tokens_to_hc4: CudaFunction,
        embed_tokens_with_mm_to_hc4: CudaFunction,
        f32_to_bf16_vec: CudaFunction,
    }

    impl Kernels {
        fn load(backend: &CudaBackend, cubin_path: &Path) -> Result<Self> {
            let cubin = std::fs::read(cubin_path)
                .with_context(|| format!("failed to read cubin at {}", cubin_path.display()))?;
            let module = backend
                .load_cubin_module(&cubin)
                .with_context(|| format!("failed to load sm_121 cubin {}", cubin_path.display()))?;
            let get = |name: &str| -> Result<CudaFunction> {
                module
                    .get_function(name)
                    .with_context(|| format!("missing CUDA kernel `{name}` in cubin"))
            };
            Ok(Self {
                gemv_bf16_b1: get("gemv_bf16_b1")?,
                gemv_bf16_b1_small_n: get("gemv_bf16_b1_small_n")?,
                gemv_bf16_b8: get("gemv_bf16_b8")?,
                gemv_bf16_b16: get("gemv_bf16_b16")?,
                gemv_fp8_b1: get("gemv_fp8_b1")?,
                gemv_fp8_b1_small_n: get("gemv_fp8_b1_small_n")?,
                gemv_fp8_b8: get("gemv_fp8_b8")?,
                gemv_fp8_b16: get("gemv_fp8_b16")?,
                gemv_nvfp4_b1: get("gemv_nvfp4_b1")?,
                gemv_nvfp4_b1_small_n: get("gemv_nvfp4_b1_small_n")?,
                gemv_nvfp4_b2: get("gemv_nvfp4_b2")?,
                gemv_nvfp4_b4: get("gemv_nvfp4_b4")?,
                gemv_nvfp4_b8_bf16x2: get("gemv_nvfp4_b8_bf16x2")?,
                grouped_gemma_rmsnorm_8192: get("grouped_gemma_rmsnorm_8192")?,
                gemma_rmsnorm_2048: get("gemma_rmsnorm_2048")?,
                mtp_broadcast_add_4x2048: get("mtp_broadcast_add_4x2048")?,
                fused_ple_engram_layer1_exact_4x2048: get("fused_ple_engram_layer1_exact_4x2048")?,
                gdn_conv1d_silu_8192: get("gdn_conv1d_silu_8192")?,
                full_attn_prep_mrope_kv_d256: get("full_attn_prep_mrope_kv_d256")?,
                full_attn_flash_d256: get("full_attn_flash_d256")?,
                hc_silu_div4: get("hc_silu_div4")?,
                hc_mix_reduce_4x2048: get("hc_mix_reduce_4x2048")?,
                hc_combine_4x2048: get("hc_combine_4x2048")?,
                fused_hc_up_mix_bf16: get("fused_hc_up_mix_bf16")?,
                fused_hc_up_mix_fp8: get("fused_hc_up_mix_fp8")?,
                fused_hc_up_mix_nvfp4: get("fused_hc_up_mix_nvfp4")?,
                hc_inject_splitk32_bf16: get("hc_inject_splitk32_bf16")?,
                fused_hc_combine_from_splitk32_4x2048: get(
                    "fused_hc_combine_from_splitk32_4x2048",
                )?,
                fused_shared_gate_up_swiglu_bf16: get("fused_shared_gate_up_swiglu_bf16")?,
                fused_shared_gate_up_swiglu_fp8: get("fused_shared_gate_up_swiglu_fp8")?,
                fused_shared_gate_up_swiglu_nvfp4: get("fused_shared_gate_up_swiglu_nvfp4")?,
                fused_linear_attn_smem_d128: get("fused_linear_attn_smem_d128")?,
                moe_router_top8_256: get("moe_router_top8_256")?,
                moe_group_experts: get("moe_group_experts")?,
                moe_init_shared_out: get("moe_init_shared_out")?,
                moe_nvfp4_gate_up_swiglu: get("moe_nvfp4_gate_up_swiglu")?,
                moe_nvfp4_down_reduce: get("moe_nvfp4_down_reduce")?,
                moe_nvfp4_gate_up_swiglu_b1: get("moe_nvfp4_gate_up_swiglu_b1")?,
                moe_nvfp4_down_reduce_b1: get("moe_nvfp4_down_reduce_b1")?,
                swiglu_vec: get("swiglu_vec")?,
                embed_tokens_to_hc4: get("embed_tokens_to_hc4")?,
                embed_tokens_with_mm_to_hc4: get("embed_tokens_with_mm_to_hc4")?,
                f32_to_bf16_vec: get("f32_to_bf16_vec")?,
                _module: module,
            })
        }
    }

    struct ScratchGpu {
        token_ids: DeviceBuffer,       // [MAX_B] i32
        mm_slot_for_tok: DeviceBuffer, // [MAX_B] i32
        pos_t: DeviceBuffer,           // [MAX_B] i32
        pos_h: DeviceBuffer,           // [MAX_B] i32
        pos_w: DeviceBuffer,           // [MAX_B] i32
        hc_streams: DeviceBuffer,      // [MAX_B, 8192] f32
        hc_normed: DeviceBuffer,       // [MAX_B, 8192] f32
        hc_low: DeviceBuffer,          // [MAX_B, 256] f32
        hc_up: DeviceBuffer,           // [MAX_B, 8192] f32
        hc_inject: DeviceBuffer,       // [MAX_B, 4] f32
        last_hc_streams: DeviceBuffer, // [1, 8192] f32
        mtp_saved_hc: DeviceBuffer,    // [4, 8192] f32
        x_in: DeviceBuffer,            // [MAX_B, 2048] f32
        block_out: DeviceBuffer,       // [MAX_B, 2048] f32
        qkv_buf: DeviceBuffer,         // [MAX_B, 8192] f32
        q_rot_buf: DeviceBuffer,       // [MAX_B, 4096] f32
        gate_buf: DeviceBuffer,        // [MAX_B, 4096] f32
        z_buf: DeviceBuffer,           // [MAX_B, 4096] f32
        a_buf: DeviceBuffer,           // [MAX_B, 32] f32
        b_buf: DeviceBuffer,           // [MAX_B, 32] f32
        k_buf: DeviceBuffer,           // [MAX_B, 512] f32
        v_buf: DeviceBuffer,           // [MAX_B, 512] f32
        attn_out: DeviceBuffer,        // [MAX_B, 4096] f32
        router_logits: DeviceBuffer,   // [MAX_B, 256] f32
        topk_ids: DeviceBuffer,        // [MAX_B, 8] i32
        topk_weights: DeviceBuffer,    // [MAX_B, 8] f32
        expert_counts: DeviceBuffer,   // [256] i32
        expert_offsets: DeviceBuffer,  // [257] i32
        sorted_tok_slot: DeviceBuffer, // [MAX_B * 8] i32
        active_experts: DeviceBuffer,  // [257] i32
        moe_mid: DeviceBuffer,         // [MAX_B, 8, 512] bf16 (allocated as f32 headroom)
        sh_gate: DeviceBuffer,         // [MAX_B, 512] f32
        sh_up: DeviceBuffer,           // [MAX_B, 512] f32
        sh_out: DeviceBuffer,          // [MAX_B, 2048] f32
        sh_gate_scalar: DeviceBuffer,  // [MAX_B] f32
        logits: DeviceBuffer,          // [4, VOCAB_SIZE] f32
        x_bf16_tmp: DeviceBuffer,      // [MAX_B, 8192] bf16
        ple_engram_in: DeviceBuffer,   // [MAX_B, 2048] f32
        mm_embeds_buf: Option<DeviceBuffer>,
    }

    impl ScratchGpu {
        fn new(backend: &CudaBackend, max_b: usize) -> Result<Self> {
            let f = |n: usize| backend.alloc_device_bytes(n * 4).context("alloc GPU scratch");
            Ok(Self {
                token_ids: f(max_b)?,
                mm_slot_for_tok: f(max_b)?,
                pos_t: f(max_b)?,
                pos_h: f(max_b)?,
                pos_w: f(max_b)?,
                hc_streams: f(max_b * HC_COUNT * HIDDEN_SIZE)?,
                hc_normed: f(max_b * HC_COUNT * HIDDEN_SIZE)?,
                hc_low: f(max_b * HC_LOWRANK)?,
                hc_up: f(max_b * HC_COUNT * HIDDEN_SIZE)?,
                hc_inject: f(max_b * HC_COUNT)?,
                last_hc_streams: f(HC_COUNT * HIDDEN_SIZE)?,
                mtp_saved_hc: f(4 * HC_COUNT * HIDDEN_SIZE)?,
                x_in: f(max_b * HIDDEN_SIZE)?,
                block_out: f(max_b * HIDDEN_SIZE)?,
                qkv_buf: f(max_b * 8192)?,
                q_rot_buf: f(max_b * 4096)?,
                gate_buf: f(max_b * 4096)?,
                z_buf: f(max_b * 4096)?,
                a_buf: f(max_b * 32)?,
                b_buf: f(max_b * 32)?,
                k_buf: f(max_b * 512)?,
                v_buf: f(max_b * 512)?,
                attn_out: f(max_b * 4096)?,
                router_logits: f(max_b * NUM_EXPERTS)?,
                topk_ids: f(max_b * 8)?,
                topk_weights: f(max_b * 8)?,
                expert_counts: f(NUM_EXPERTS)?,
                expert_offsets: f(NUM_EXPERTS + 1)?,
                sorted_tok_slot: f(max_b * 8)?,
                active_experts: f(NUM_EXPERTS + 1)?,
                moe_mid: f(max_b * 8 * 512)?,
                sh_gate: f(max_b * 512)?,
                sh_up: f(max_b * 512)?,
                sh_out: f(max_b * HIDDEN_SIZE)?,
                sh_gate_scalar: f(max_b)?,
                logits: f(4 * VOCAB_SIZE)?,
                x_bf16_tmp: backend
                    .alloc_device_bytes(max_b * 8192 * 2)
                    .context("alloc x_bf16_tmp")?,
                ple_engram_in: f(max_b * HIDDEN_SIZE)?,
                mm_embeds_buf: None,
            })
        }

        fn upload_mm_embeds(
            &mut self,
            backend: &CudaBackend,
            mem: &CudaMemOps,
            stream: *mut c_void,
            embeds: &[f32],
        ) -> Result<u64> {
            let needed = std::mem::size_of_val(embeds);
            let realloc = self
                .mm_embeds_buf
                .as_ref()
                .is_none_or(|b| b.bytes() < needed);
            if realloc {
                let buf = backend
                    .alloc_device_bytes_raw(needed.max(4096))
                    .context("alloc mm_embeds_buf")?;
                self.mm_embeds_buf = Some(buf);
            }
            let ptr = self
                .mm_embeds_buf
                .as_ref()
                .expect("allocated above")
                .device_ptr();
            mem.memcpy_htod_async(ptr, f32_slice_as_bytes(embeds), stream)?;
            Ok(ptr)
        }
    }

    fn effective_dense_prec(k: usize, prec: DensePrecision, allow_nvfp4: bool) -> DensePrecision {
        match prec {
            DensePrecision::StockBf16 => DensePrecision::StockBf16,
            DensePrecision::Fp8Dense => {
                if k.is_multiple_of(16) {
                    DensePrecision::Fp8Dense
                } else {
                    DensePrecision::StockBf16
                }
            }
            DensePrecision::Nvfp4Dense => {
                if allow_nvfp4 && k.is_multiple_of(32) {
                    DensePrecision::Nvfp4Dense
                } else if k.is_multiple_of(16) {
                    DensePrecision::Fp8Dense
                } else {
                    DensePrecision::StockBf16
                }
            }
        }
    }

    enum PackTask {
        CopyRaw {
            src_name: String,
            dst_off: usize,
            len: usize,
        },
        QuantFp8 {
            src_name: String,
            n: usize,
            k: usize,
            w_off: usize,
            s_off: usize,
        },
        QuantNvfp4 {
            src_name: String,
            n: usize,
            k: usize,
            w_off: usize,
            s_off: usize,
            ts_off: usize,
        },
        PackExperts {
            layer: usize,
            proj: &'static str,
            u8_per_e: usize,
            sc_per_e: usize,
            u8_off: usize,
            sc_off: usize,
            ts_off: usize,
        },
        PackMtpGateUpToNvfp4 {
            e_start: usize,
            e_end: usize,
            g_u8_off: usize,
            g_sc_off: usize,
            g_ts_off: usize,
            u_u8_off: usize,
            u_sc_off: usize,
            u_ts_off: usize,
        },
        PackMtpDownToNvfp4 {
            e_start: usize,
            e_end: usize,
            u8_off: usize,
            sc_off: usize,
            ts_off: usize,
        },
    }

    fn quantize_bf16_matrix_to_nvfp4(
        raw: &[u8],
        n: usize,
        k: usize,
        dst_u8: &mut [u8],
        dst_sc: &mut [u8],
    ) -> f32 {
        let mut gmax = 0.0f32;
        for i in 0..(n * k) {
            let v = bf16_to_f32(raw, i).abs();
            if v > gmax {
                gmax = v;
            }
        }
        let ts = if gmax > 0.0 { gmax / (6.0 * 64.0) } else { 1.0 };
        let groups_per_row = k / 16;
        for r in 0..n {
            let row_base = r * k;
            let p_row = &mut dst_u8[r * (k / 2)..(r + 1) * (k / 2)];
            let s_row = &mut dst_sc[r * groups_per_row..(r + 1) * groups_per_row];
            for (g, sc_slot) in s_row.iter_mut().enumerate() {
                let base = row_base + g * 16;
                let mut bmax = 0.0f32;
                for j in 0..16 {
                    let v = bf16_to_f32(raw, base + j).abs();
                    if v > bmax {
                        bmax = v;
                    }
                }
                let raw_sc = if bmax > 0.0 { bmax / (6.0 * ts) } else { 0.0 };
                let sc_byte = encode_fp8_e4m3(raw_sc);
                *sc_slot = sc_byte;
                let eff_sc = qwen4_kernels::decode_fp8_e4m3(sc_byte) * ts;
                let inv = if eff_sc > 0.0 { 1.0 / eff_sc } else { 0.0 };
                for j in 0..8 {
                    let lo = encode_nvfp4_e2m1(bf16_to_f32(raw, base + j * 2) * inv);
                    let hi = encode_nvfp4_e2m1(bf16_to_f32(raw, base + j * 2 + 1) * inv);
                    p_row[g * 8 + j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                }
            }
        }
        ts
    }

    fn build_device_weights_parallel(
        backend: &CudaBackend,
        idx: &SafetensorsIndex,
        prec: DensePrecision,
        include_ple: bool,
        include_mtp: bool,
        save_cache: Option<&Path>,
    ) -> Result<DeviceFlatWeights> {
        let mut layout = FlatImageLayout::new();
        let mut tasks: Vec<PackTask> = Vec::with_capacity(2048);

        let reserve_raw =
            |layout: &mut FlatImageLayout, tasks: &mut Vec<PackTask>, name: &str| -> Result<()> {
                let meta = idx
                    .tensor_meta(name)
                    .ok_or_else(|| anyhow!("missing raw tensor `{name}` in safetensors"))?;
                let len = meta.byte_len;
                let off =
                    layout.reserve(name, len, meta.shape.clone(), FlatDType::Bf16, 1.0) as usize;
                tasks.push(PackTask::CopyRaw {
                    src_name: name.to_string(),
                    dst_off: off,
                    len,
                });
                Ok(())
            };

        let reserve_dense = |layout: &mut FlatImageLayout,
                             tasks: &mut Vec<PackTask>,
                             name: &str,
                             p: DensePrecision,
                             allow_nvfp4: bool|
         -> Result<()> {
            let meta = idx
                .tensor_meta(name)
                .ok_or_else(|| anyhow!("missing dense tensor `{name}` in safetensors"))?;
            let n = meta.shape[0];
            let k = meta.shape[1];
            match effective_dense_prec(k, p, allow_nvfp4) {
                DensePrecision::StockBf16 => {
                    let off = layout.reserve(name, meta.byte_len, vec![n, k], FlatDType::Bf16, 1.0)
                        as usize;
                    tasks.push(PackTask::CopyRaw {
                        src_name: name.to_string(),
                        dst_off: off,
                        len: meta.byte_len,
                    });
                }
                DensePrecision::Fp8Dense => {
                    let w_off = layout.reserve(name, n * k, vec![n, k], FlatDType::Fp8E4M3, 1.0)
                        as usize;
                    let s_off = layout.reserve(
                        format!("{name}.fp8_scale"),
                        n * 4,
                        vec![n],
                        FlatDType::F32,
                        1.0,
                    ) as usize;
                    tasks.push(PackTask::QuantFp8 {
                        src_name: name.to_string(),
                        n,
                        k,
                        w_off,
                        s_off,
                    });
                }
                DensePrecision::Nvfp4Dense => {
                    let w_off = layout.reserve(
                        name,
                        n * (k / 2),
                        vec![n, k],
                        FlatDType::Nvfp4Packed,
                        1.0,
                    ) as usize;
                    let s_off = layout.reserve(
                        format!("{name}.nvfp4_scale"),
                        n * (k / 16),
                        vec![n, k / 16],
                        FlatDType::Fp8E4M3,
                        1.0,
                    ) as usize;
                    let ts_off = layout.reserve(
                        format!("{name}.nvfp4_ts"),
                        4,
                        vec![1],
                        FlatDType::F32,
                        1.0,
                    ) as usize;
                    tasks.push(PackTask::QuantNvfp4 {
                        src_name: name.to_string(),
                        n,
                        k,
                        w_off,
                        s_off,
                        ts_off,
                    });
                }
            }
            Ok(())
        };

        let reserve_hc = |layout: &mut FlatImageLayout,
                          tasks: &mut Vec<PackTask>,
                          prefix: &str,
                          with_inject: bool,
                          p: DensePrecision|
         -> Result<()> {
            reserve_raw(layout, tasks, &format!("{prefix}.hc_norm.weight"))?;
            reserve_dense(
                layout,
                tasks,
                &format!("{prefix}.input_mix_weight_down.weight"),
                p,
                true,
            )?;
            reserve_dense(
                layout,
                tasks,
                &format!("{prefix}.input_mix_weight_up.weight"),
                p,
                true,
            )?;
            if with_inject {
                reserve_dense(
                    layout,
                    tasks,
                    &format!("{prefix}.block_inject_weight.weight"),
                    DensePrecision::StockBf16,
                    false,
                )?;
            }
            Ok(())
        };

        reserve_raw(
            &mut layout,
            &mut tasks,
            "model.language_model.embed_tokens.weight",
        )?;
        reserve_dense(&mut layout, &mut tasks, "lm_head.weight", prec, false)?;
        reserve_hc(
            &mut layout,
            &mut tasks,
            "model.language_model.hyper_connection_mixer",
            false,
            prec,
        )?;

        for l in 0..NUM_LAYERS {
            let pfx = format!("model.language_model.layers.{l}");
            reserve_hc(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.attn_hyper_connection"),
                true,
                prec,
            )?;
            reserve_hc(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.mlp_hyper_connection"),
                true,
                prec,
            )?;

            if (l + 1).is_multiple_of(FULL_ATTENTION_INTERVAL) {
                reserve_dense(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.self_attn.q_proj.weight"),
                    prec,
                    true,
                )?;
                reserve_dense(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.self_attn.k_proj.weight"),
                    prec,
                    true,
                )?;
                reserve_dense(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.self_attn.v_proj.weight"),
                    prec,
                    true,
                )?;
                reserve_dense(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.self_attn.o_proj.weight"),
                    prec,
                    true,
                )?;
                reserve_raw(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.self_attn.q_norm.weight"),
                )?;
                reserve_raw(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.self_attn.k_norm.weight"),
                )?;
            } else {
                reserve_dense(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.linear_attn.in_proj_qkv.weight"),
                    prec,
                    true,
                )?;
                reserve_dense(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.linear_attn.in_proj_z.weight"),
                    prec,
                    true,
                )?;
                reserve_dense(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.linear_attn.in_proj_a.weight"),
                    DensePrecision::StockBf16,
                    false,
                )?;
                reserve_dense(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.linear_attn.in_proj_b.weight"),
                    DensePrecision::StockBf16,
                    false,
                )?;
                reserve_raw(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.linear_attn.conv1d.weight"),
                )?;
                reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.linear_attn.A_log"))?;
                reserve_raw(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.linear_attn.dt_bias"),
                )?;
                reserve_raw(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.linear_attn.norm.weight"),
                )?;
                reserve_dense(
                    &mut layout,
                    &mut tasks,
                    &format!("{pfx}.linear_attn.out_proj.weight"),
                    prec,
                    true,
                )?;
            }

            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.mlp.gate.weight"),
                DensePrecision::StockBf16,
                false,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.mlp.shared_expert.gate_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.mlp.shared_expert.up_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.mlp.shared_expert.down_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.mlp.shared_expert_gate.weight"),
                DensePrecision::StockBf16,
                false,
            )?;

            for &(proj, u8_per_e, sc_per_e) in &[
                ("gate_proj", 512 * 1024, 512 * 128),
                ("up_proj", 512 * 1024, 512 * 128),
                ("down_proj", 2048 * 256, 2048 * 32),
            ] {
                let u8_off = layout.reserve(
                    format!("{pfx}.mlp.packed.{proj}.u8"),
                    NUM_EXPERTS * u8_per_e,
                    vec![NUM_EXPERTS, u8_per_e],
                    FlatDType::U8,
                    1.0,
                ) as usize;
                let sc_off = layout.reserve(
                    format!("{pfx}.mlp.packed.{proj}.sc"),
                    NUM_EXPERTS * sc_per_e,
                    vec![NUM_EXPERTS, sc_per_e],
                    FlatDType::Fp8E4M3,
                    1.0,
                ) as usize;
                let ts_off = layout.reserve(
                    format!("{pfx}.mlp.packed.{proj}.ts"),
                    NUM_EXPERTS * 4,
                    vec![NUM_EXPERTS],
                    FlatDType::F32,
                    1.0,
                ) as usize;
                tasks.push(PackTask::PackExperts {
                    layer: l,
                    proj,
                    u8_per_e,
                    sc_per_e,
                    u8_off,
                    sc_off,
                    ts_off,
                });
            }
        }

        if include_ple {
            let pfx = "model.language_model.layers.1.ple";
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.key_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{pfx}.value_proj.weight"),
                prec,
                true,
            )?;
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.norm_query.weight"))?;
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.norm_key.weight"))?;
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.norm_conv.weight"))?;
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.conv1d.weight"))?;
        }

        if include_mtp {
            reserve_raw(&mut layout, &mut tasks, "mtp.pre_fc_norm_embedding.weight")?;
            reserve_raw(&mut layout, &mut tasks, "mtp.pre_fc_norm_hidden.weight")?;
            reserve_dense(&mut layout, &mut tasks, "mtp.fc_embedding.weight", prec, true)?;
            reserve_dense(&mut layout, &mut tasks, "mtp.fc_hidden.weight", prec, true)?;
            reserve_hc(&mut layout, &mut tasks, "mtp.hyper_connection_mixer", false, prec)?;

            let mp = "mtp.layers.0";
            reserve_hc(
                &mut layout,
                &mut tasks,
                &format!("{mp}.attn_hyper_connection"),
                true,
                prec,
            )?;
            reserve_hc(
                &mut layout,
                &mut tasks,
                &format!("{mp}.mlp_hyper_connection"),
                true,
                prec,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{mp}.self_attn.q_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{mp}.self_attn.k_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{mp}.self_attn.v_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{mp}.self_attn.o_proj.weight"),
                prec,
                true,
            )?;
            reserve_raw(
                &mut layout,
                &mut tasks,
                &format!("{mp}.self_attn.q_norm.weight"),
            )?;
            reserve_raw(
                &mut layout,
                &mut tasks,
                &format!("{mp}.self_attn.k_norm.weight"),
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{mp}.mlp.gate.weight"),
                DensePrecision::StockBf16,
                false,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{mp}.mlp.shared_expert.gate_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{mp}.mlp.shared_expert.up_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{mp}.mlp.shared_expert.down_proj.weight"),
                prec,
                true,
            )?;
            reserve_dense(
                &mut layout,
                &mut tasks,
                &format!("{mp}.mlp.shared_expert_gate.weight"),
                DensePrecision::StockBf16,
                false,
            )?;

            let g_u8_off = layout.reserve(
                "mtp.layers.0.mlp.packed.gate_proj.u8",
                NUM_EXPERTS * 512 * 1024,
                vec![NUM_EXPERTS, 512 * 1024],
                FlatDType::U8,
                1.0,
            ) as usize;
            let g_sc_off = layout.reserve(
                "mtp.layers.0.mlp.packed.gate_proj.sc",
                NUM_EXPERTS * 512 * 128,
                vec![NUM_EXPERTS, 512 * 128],
                FlatDType::Fp8E4M3,
                1.0,
            ) as usize;
            let g_ts_off = layout.reserve(
                "mtp.layers.0.mlp.packed.gate_proj.ts",
                NUM_EXPERTS * 4,
                vec![NUM_EXPERTS],
                FlatDType::F32,
                1.0,
            ) as usize;
            let u_u8_off = layout.reserve(
                "mtp.layers.0.mlp.packed.up_proj.u8",
                NUM_EXPERTS * 512 * 1024,
                vec![NUM_EXPERTS, 512 * 1024],
                FlatDType::U8,
                1.0,
            ) as usize;
            let u_sc_off = layout.reserve(
                "mtp.layers.0.mlp.packed.up_proj.sc",
                NUM_EXPERTS * 512 * 128,
                vec![NUM_EXPERTS, 512 * 128],
                FlatDType::Fp8E4M3,
                1.0,
            ) as usize;
            let u_ts_off = layout.reserve(
                "mtp.layers.0.mlp.packed.up_proj.ts",
                NUM_EXPERTS * 4,
                vec![NUM_EXPERTS],
                FlatDType::F32,
                1.0,
            ) as usize;
            let d_u8_off = layout.reserve(
                "mtp.layers.0.mlp.packed.down_proj.u8",
                NUM_EXPERTS * 2048 * 256,
                vec![NUM_EXPERTS, 2048 * 256],
                FlatDType::U8,
                1.0,
            ) as usize;
            let d_sc_off = layout.reserve(
                "mtp.layers.0.mlp.packed.down_proj.sc",
                NUM_EXPERTS * 2048 * 32,
                vec![NUM_EXPERTS, 2048 * 32],
                FlatDType::Fp8E4M3,
                1.0,
            ) as usize;
            let d_ts_off = layout.reserve(
                "mtp.layers.0.mlp.packed.down_proj.ts",
                NUM_EXPERTS * 4,
                vec![NUM_EXPERTS],
                FlatDType::F32,
                1.0,
            ) as usize;

            for chunk in 0..16 {
                let e_start = chunk * 16;
                let e_end = e_start + 16;
                tasks.push(PackTask::PackMtpGateUpToNvfp4 {
                    e_start,
                    e_end,
                    g_u8_off,
                    g_sc_off,
                    g_ts_off,
                    u_u8_off,
                    u_sc_off,
                    u_ts_off,
                });
                tasks.push(PackTask::PackMtpDownToNvfp4 {
                    e_start,
                    e_end,
                    u8_off: d_u8_off,
                    sc_off: d_sc_off,
                    ts_off: d_ts_off,
                });
            }
        }

        let data_len = layout.padded_data_len();
        let mut backing = MmapHugeAnon::new(data_len).context("alloc 2MiB staging buffer")?;
        let base_addr = backing.as_mut_ptr() as usize;
        let num_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(16)
            .clamp(1, 20);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);

        std::thread::scope(|scope| {
            for _ in 0..num_workers {
                let tasks_ref = &tasks;
                let next_ref = &next_idx;
                scope.spawn(move || {
                    loop {
                        let ti = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if ti >= tasks_ref.len() {
                            break;
                        }
                        match &tasks_ref[ti] {
                            PackTask::CopyRaw {
                                src_name,
                                dst_off,
                                len,
                            } => {
                                let src = idx.tensor_bytes(src_name).expect("raw tensor bytes");
                                // SAFETY: Layout guarantees disjoint `[dst_off, dst_off + len)`.
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *dst_off) as *mut u8,
                                        *len,
                                    )
                                };
                                dst.copy_from_slice(src);
                            }
                            PackTask::QuantFp8 {
                                src_name,
                                n,
                                k,
                                w_off,
                                s_off,
                            } => {
                                let raw = idx.tensor_bytes(src_name).expect("fp8 src bytes");
                                let n = *n;
                                let k = *k;
                                // SAFETY: Disjoint reserved slices in `backing`.
                                let dst_w = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *w_off) as *mut u8,
                                        n * k,
                                    )
                                };
                                let dst_s = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *s_off) as *mut u8,
                                        n * 4,
                                    )
                                };
                                for r in 0..n {
                                    let row_base = r * k;
                                    let mut amax = 0.0f32;
                                    for c in 0..k {
                                        let v = bf16_to_f32(raw, row_base + c).abs();
                                        if v > amax {
                                            amax = v;
                                        }
                                    }
                                    let sc = if amax > 0.0 { amax / 448.0 } else { 1.0 };
                                    let inv = 1.0 / sc;
                                    dst_s[r * 4..(r + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                                    let w_row = &mut dst_w[row_base..row_base + k];
                                    for (c, slot) in w_row.iter_mut().enumerate() {
                                        *slot =
                                            encode_fp8_e4m3(bf16_to_f32(raw, row_base + c) * inv);
                                    }
                                }
                            }
                            PackTask::QuantNvfp4 {
                                src_name,
                                n,
                                k,
                                w_off,
                                s_off,
                                ts_off,
                            } => {
                                let raw = idx.tensor_bytes(src_name).expect("nvfp4 src bytes");
                                let n = *n;
                                let k = *k;
                                // SAFETY: Disjoint reserved slices in `backing`.
                                let dst_w = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *w_off) as *mut u8,
                                        n * (k / 2),
                                    )
                                };
                                let dst_s = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *s_off) as *mut u8,
                                        n * (k / 16),
                                    )
                                };
                                let ts = quantize_bf16_matrix_to_nvfp4(raw, n, k, dst_w, dst_s);
                                let dst_ts = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *ts_off) as *mut u8,
                                        4,
                                    )
                                };
                                dst_ts.copy_from_slice(&ts.to_le_bytes());
                            }
                            PackTask::PackExperts {
                                layer,
                                proj,
                                u8_per_e,
                                sc_per_e,
                                u8_off,
                                sc_off,
                                ts_off,
                            } => {
                                // SAFETY: Disjoint reserved slices in `backing`.
                                let dst_u8 = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *u8_off) as *mut u8,
                                        NUM_EXPERTS * *u8_per_e,
                                    )
                                };
                                let dst_sc = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *sc_off) as *mut u8,
                                        NUM_EXPERTS * *sc_per_e,
                                    )
                                };
                                let dst_ts = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *ts_off) as *mut u8,
                                        NUM_EXPERTS * 4,
                                    )
                                };
                                for e in 0..NUM_EXPERTS {
                                    let base = format!(
                                        "model.language_model.layers.{layer}.mlp.experts.{e}.{proj}"
                                    );
                                    let u8_b =
                                        idx.tensor_bytes(&format!("{base}.weight")).expect("u8");
                                    let sc_b = idx
                                        .tensor_bytes(&format!("{base}.weight_scale"))
                                        .expect("sc");
                                    let ts_b = idx
                                        .tensor_bytes(&format!("{base}.weight_scale_2"))
                                        .expect("ts");
                                    dst_u8[e * *u8_per_e..(e + 1) * *u8_per_e]
                                        .copy_from_slice(u8_b);
                                    dst_sc[e * *sc_per_e..(e + 1) * *sc_per_e]
                                        .copy_from_slice(sc_b);
                                    dst_ts[e * 4..(e + 1) * 4].copy_from_slice(&ts_b[..4]);
                                }
                            }
                            PackTask::PackMtpGateUpToNvfp4 {
                                e_start,
                                e_end,
                                g_u8_off,
                                g_sc_off,
                                g_ts_off,
                                u_u8_off,
                                u_sc_off,
                                u_ts_off,
                            } => {
                                let raw_all = idx
                                    .tensor_bytes("mtp.layers.0.mlp.experts.gate_up_proj")
                                    .expect("mtp gate_up_proj");
                                let half_bytes = 512 * 2048 * 2;
                                let exp_bytes = half_bytes * 2;
                                let u8_per_e = 512 * 1024;
                                let sc_per_e = 512 * 128;
                                for e in *e_start..*e_end {
                                    let g_raw =
                                        &raw_all[e * exp_bytes..e * exp_bytes + half_bytes];
                                    let u_raw = &raw_all
                                        [e * exp_bytes + half_bytes..(e + 1) * exp_bytes];
                                    // SAFETY: Disjoint expert slices in `backing`.
                                    let g_u8 = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (base_addr + *g_u8_off + e * u8_per_e) as *mut u8,
                                            u8_per_e,
                                        )
                                    };
                                    let g_sc = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (base_addr + *g_sc_off + e * sc_per_e) as *mut u8,
                                            sc_per_e,
                                        )
                                    };
                                    let g_ts = quantize_bf16_matrix_to_nvfp4(
                                        g_raw, 512, 2048, g_u8, g_sc,
                                    );
                                    unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (base_addr + *g_ts_off + e * 4) as *mut u8,
                                            4,
                                        )
                                    }
                                    .copy_from_slice(&g_ts.to_le_bytes());

                                    let u_u8 = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (base_addr + *u_u8_off + e * u8_per_e) as *mut u8,
                                            u8_per_e,
                                        )
                                    };
                                    let u_sc = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (base_addr + *u_sc_off + e * sc_per_e) as *mut u8,
                                            sc_per_e,
                                        )
                                    };
                                    let u_ts = quantize_bf16_matrix_to_nvfp4(
                                        u_raw, 512, 2048, u_u8, u_sc,
                                    );
                                    unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (base_addr + *u_ts_off + e * 4) as *mut u8,
                                            4,
                                        )
                                    }
                                    .copy_from_slice(&u_ts.to_le_bytes());
                                }
                            }
                            PackTask::PackMtpDownToNvfp4 {
                                e_start,
                                e_end,
                                u8_off,
                                sc_off,
                                ts_off,
                            } => {
                                let raw_all = idx
                                    .tensor_bytes("mtp.layers.0.mlp.experts.down_proj")
                                    .expect("mtp down_proj");
                                let exp_bytes = 2048 * 512 * 2;
                                let u8_per_e = 2048 * 256;
                                let sc_per_e = 2048 * 32;
                                for e in *e_start..*e_end {
                                    let d_raw = &raw_all[e * exp_bytes..(e + 1) * exp_bytes];
                                    // SAFETY: Disjoint expert slices in `backing`.
                                    let d_u8 = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (base_addr + *u8_off + e * u8_per_e) as *mut u8,
                                            u8_per_e,
                                        )
                                    };
                                    let d_sc = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (base_addr + *sc_off + e * sc_per_e) as *mut u8,
                                            sc_per_e,
                                        )
                                    };
                                    let d_ts = quantize_bf16_matrix_to_nvfp4(
                                        d_raw, 2048, 512, d_u8, d_sc,
                                    );
                                    unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (base_addr + *ts_off + e * 4) as *mut u8,
                                            4,
                                        )
                                    }
                                    .copy_from_slice(&d_ts.to_le_bytes());
                                }
                            }
                        }
                    }
                });
            }
        });

        let mut header = layout
            .build_header_for_payload(prec.as_str(), backing.as_slice())
            .context("build flat weight image header")?;
        let ts_map: HashMap<String, f32> = header
            .tensors
            .iter()
            .filter_map(|t| {
                t.name.strip_suffix(".nvfp4_ts").map(|base| {
                    let off = t.offset as usize;
                    let b = &backing.as_slice()[off..off + 4];
                    (
                        base.to_string(),
                        f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    )
                })
            })
            .collect();
        for t in &mut header.tensors {
            if let Some(&ts) = ts_map.get(&t.name) {
                t.tensor_scale = ts;
            }
        }

        if let Some(cache_path) = save_cache {
            let t_save = Instant::now();
            let written =
                save_flat_payload_atomic(&header, &backing.as_slice()[..data_len], cache_path)
                    .with_context(|| {
                        format!("failed to save .q4bin cache to {}", cache_path.display())
                    })?;
            info!(
                cache = %cache_path.display(),
                gb = format_args!("{:.2}", written as f64 / 1e9),
                secs = format_args!("{:.2}", t_save.elapsed().as_secs_f64()),
                "saved pre-packed .q4bin cache"
            );
        }

        let dev_buf = backend
            .alloc_device_bytes_raw(data_len)
            .context("alloc GPU-native DeviceBuffer for weights")?;
        let dev_ptr = dev_buf.device_ptr();
        let src_all = &backing.as_slice()[..data_len];
        let chunk = data_len.div_ceil(16);
        let first_err: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);
        std::thread::scope(|scope| {
            for t in 0..16 {
                let start = t * chunk;
                if start >= data_len {
                    break;
                }
                let end = (start + chunk).min(data_len);
                let part = &src_all[start..end];
                let err_ref = &first_err;
                scope.spawn(move || {
                    // SAFETY: Disjoint `[start, end)` region inside `dev_buf`.
                    if let Err(err) = unsafe { backend.copy_htod_disjoint(dev_ptr, start, part) } {
                        let mut guard = err_ref.lock().expect("lock upload error");
                        if guard.is_none() {
                            *guard = Some(anyhow!("parallel HtoD weight upload failed: {err}"));
                        }
                    }
                });
            }
        });
        if let Some(err) = first_err.into_inner().expect("unwrap upload error") {
            return Err(err);
        }
        drop(backing);
        Ok(DeviceFlatWeights::new(header, dev_buf))
    }

    #[derive(Deserialize)]
    struct IndexFile {
        weight_map: BTreeMap<String, String>,
    }

    #[derive(Deserialize)]
    struct RawTensorEntry {
        data_offsets: [u64; 2],
    }

    /// Loads the 30 small `linear_attn.conv1d.weight` tensors (`[8192, 4]` BF16 = 1.97 MB total)
    /// directly from `checkpoint_dir` in ~5 ms when an existing `.q4bin` omits them.
    fn load_conv1d_weights_fallback(
        checkpoint_dir: &Path,
        backend: &CudaBackend,
    ) -> Result<(DeviceBuffer, HashMap<usize, GpuView>)> {
        let mut linear_layers = Vec::with_capacity(30);
        for l in 0..NUM_LAYERS {
            if !(l + 1).is_multiple_of(FULL_ATTENTION_INTERVAL) {
                linear_layers.push(l);
            }
        }
        let mut host_buf = vec![0u8; linear_layers.len() * GDN_CONV_WEIGHT_BYTES];
        let index_path = checkpoint_dir.join("model.safetensors.index.json");

        if index_path.is_file() {
            let raw_idx = std::fs::read(&index_path)
                .with_context(|| format!("read {}", index_path.display()))?;
            let index: IndexFile = serde_json::from_slice(&raw_idx)
                .context("parse model.safetensors.index.json for conv1d fallback")?;
            let mut by_shard: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
            for (slot, &l) in linear_layers.iter().enumerate() {
                let name = format!("model.language_model.layers.{l}.linear_attn.conv1d.weight");
                let shard = index
                    .weight_map
                    .get(&name)
                    .ok_or_else(|| anyhow!("missing `{name}` in model.safetensors.index.json"))?;
                by_shard.entry(shard.clone()).or_default().push((slot, name));
            }
            for (shard_name, entries) in by_shard {
                let shard_path = checkpoint_dir.join(&shard_name);
                let mut file = File::open(&shard_path)
                    .with_context(|| format!("open shard {}", shard_path.display()))?;
                let mut len_buf = [0u8; 8];
                file.read_exact(&mut len_buf)?;
                let header_len = u64::from_le_bytes(len_buf);
                let mut hdr_bytes = vec![0u8; header_len as usize];
                file.read_exact(&mut hdr_bytes)?;
                let hdr: HashMap<String, serde_json::Value> =
                    serde_json::from_slice(&hdr_bytes).context("parse shard safetensors header")?;
                let data_base = 8 + header_len;
                for (slot, name) in entries {
                    let val = hdr.get(&name).ok_or_else(|| {
                        anyhow!("missing `{name}` in shard {}", shard_path.display())
                    })?;
                    let meta: RawTensorEntry = serde_json::from_value(val.clone())?;
                    let byte_len = (meta.data_offsets[1] - meta.data_offsets[0]) as usize;
                    if byte_len != GDN_CONV_WEIGHT_BYTES {
                        bail!(
                            "unexpected byte size for `{name}`: got {byte_len}, expected {GDN_CONV_WEIGHT_BYTES}"
                        );
                    }
                    file.seek(SeekFrom::Start(data_base + meta.data_offsets[0]))?;
                    file.read_exact(
                        &mut host_buf
                            [slot * GDN_CONV_WEIGHT_BYTES..(slot + 1) * GDN_CONV_WEIGHT_BYTES],
                    )?;
                }
            }
        } else {
            let idx = SafetensorsIndex::open_dir(
                checkpoint_dir,
                LoadFilter {
                    skip_visual: true,
                    skip_mtp: true,
                    skip_ple_table: true,
                },
            )
            .context("open safetensors for conv1d fallback")?;
            for (slot, &l) in linear_layers.iter().enumerate() {
                let name = format!("model.language_model.layers.{l}.linear_attn.conv1d.weight");
                let bytes = idx.tensor_bytes(&name)?;
                if bytes.len() != GDN_CONV_WEIGHT_BYTES {
                    bail!(
                        "unexpected byte size for `{name}`: got {}, expected {GDN_CONV_WEIGHT_BYTES}",
                        bytes.len()
                    );
                }
                host_buf[slot * GDN_CONV_WEIGHT_BYTES..(slot + 1) * GDN_CONV_WEIGHT_BYTES]
                    .copy_from_slice(bytes);
            }
        }

        let mut dev_buf = backend
            .alloc_device_bytes_raw(host_buf.len())
            .context("alloc GPU buffer for 30 GDN conv1d weights")?;
        dev_buf
            .copy_from_host(&host_buf)
            .context("upload 30 GDN conv1d weights to GPU")?;

        let mut views = HashMap::with_capacity(linear_layers.len());
        let base_ptr = dev_buf.device_ptr();
        for (slot, &l) in linear_layers.iter().enumerate() {
            views.insert(
                l,
                GpuView {
                    ptr: base_ptr + (slot * GDN_CONV_WEIGHT_BYTES) as u64,
                },
            );
        }
        Ok((dev_buf, views))
    }

    fn view_raw(img: &DeviceFlatWeights, name: &str) -> Result<GpuView> {
        let (ptr, _meta) = img.tensor_ptr(name)?;
        Ok(GpuView { ptr })
    }

    fn view_dense(img: &DeviceFlatWeights, name: &str) -> Result<DenseWeight> {
        let (ptr, meta) = img.tensor_ptr(name)?;
        let n = meta.shape[0] as i32;
        let k = meta.shape[1] as i32;
        let w = GpuView { ptr };
        match meta.dtype {
            FlatDType::Bf16 => Ok(DenseWeight::Bf16 { buf: w, n, k }),
            FlatDType::Fp8E4M3 => Ok(DenseWeight::Fp8 {
                w,
                scales: view_raw(img, &format!("{name}.fp8_scale"))?,
                n,
                k,
            }),
            FlatDType::Nvfp4Packed => Ok(DenseWeight::Nvfp4 {
                w,
                scales: view_raw(img, &format!("{name}.nvfp4_scale"))?,
                tensor_scale: meta.tensor_scale,
                n,
                k,
            }),
            other => bail!("unexpected dtype {other:?} for dense weight `{name}`"),
        }
    }

    fn view_hc(img: &DeviceFlatWeights, prefix: &str, with_inject: bool) -> Result<HcWeightsGpu> {
        Ok(HcWeightsGpu {
            hc_norm: view_raw(img, &format!("{prefix}.hc_norm.weight"))?,
            down: view_dense(img, &format!("{prefix}.input_mix_weight_down.weight"))?,
            up: view_dense(img, &format!("{prefix}.input_mix_weight_up.weight"))?,
            inject: if with_inject {
                Some(view_dense(
                    img,
                    &format!("{prefix}.block_inject_weight.weight"),
                )?)
            } else {
                None
            },
        })
    }

    struct DenseCtx<'a> {
        k: &'a Kernels,
        cublas: Option<&'a CublasTensorCore>,
        x_bf16_tmp: u64,
        stream: *mut c_void,
    }

    fn launch_dense(
        ctx: &DenseCtx<'_>,
        w: &DenseWeight,
        x_ptr: u64,
        y_ptr: u64,
        b: i32,
    ) -> Result<()> {
        let k = ctx.k;
        let stream = ctx.stream;
        let mut xp = x_ptr;
        match w {
            DenseWeight::Bf16 { buf, n, k: kdim } => {
                // Use Blackwell BF16 Tensor Core cuBLAS GemmEx for batched prefill (B >= 8).
                if b >= 8
                    && let Some(cb) = ctx.cublas
                {
                    let mut dst_bf16 = ctx.x_bf16_tmp;
                    let mut tot = b * (*kdim);
                    // SAFETY: Kernel arguments match `f32_to_bf16_vec`.
                    unsafe {
                        let mut args: [*mut c_void; 3] = [
                            (&mut xp as *mut u64).cast(),
                            (&mut dst_bf16 as *mut u64).cast(),
                            (&mut tot as *mut i32).cast(),
                        ];
                        k.f32_to_bf16_vec.launch(
                            ((tot as u32).div_ceil(256), 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                    cb.gemm_bf16_f32(buf.device_ptr(), ctx.x_bf16_tmp, y_ptr, (*n, b, *kdim))?;
                    return Ok(());
                }
                let mut wp = buf.device_ptr();
                let mut n_arg = *n;
                let mut k_arg = *kdim;
                let grid = ((n_arg as u32).div_ceil(8), 1, 1);
                let mut off = 0i32;
                while off < b {
                    let chunk = (b - off).min(16);
                    let mut c_xp = x_ptr + (off as u64) * (*kdim as u64) * 4;
                    let mut c_yp = y_ptr + (off as u64) * (*n as u64) * 4;
                    let mut c_b = chunk;
                    // SAFETY: Kernel arguments match `gemv_bf16_*`.
                    unsafe {
                        if chunk == 1 {
                            let mut args: [*mut c_void; 5] = [
                                (&mut wp as *mut u64).cast(),
                                (&mut c_xp as *mut u64).cast(),
                                (&mut c_yp as *mut u64).cast(),
                                (&mut n_arg as *mut i32).cast(),
                                (&mut k_arg as *mut i32).cast(),
                            ];
                            if n_arg <= 256 {
                                k.gemv_bf16_b1_small_n.launch(
                                    (n_arg as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut args,
                                )?;
                            } else {
                                k.gemv_bf16_b1.launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                            }
                        } else {
                            let func = if chunk <= 8 {
                                &k.gemv_bf16_b8
                            } else {
                                &k.gemv_bf16_b16
                            };
                            let mut args: [*mut c_void; 6] = [
                                (&mut wp as *mut u64).cast(),
                                (&mut c_xp as *mut u64).cast(),
                                (&mut c_yp as *mut u64).cast(),
                                (&mut n_arg as *mut i32).cast(),
                                (&mut k_arg as *mut i32).cast(),
                                (&mut c_b as *mut i32).cast(),
                            ];
                            func.launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                        }
                    }
                    off += chunk;
                }
            }
            DenseWeight::Fp8 {
                w: wbuf,
                scales,
                n,
                k: kdim,
            } => {
                // Exact F32-activation FP8 GEMV (zero static activation-scale clipping!).
                let mut wp = wbuf.device_ptr();
                let mut sp = scales.device_ptr();
                let mut n_arg = *n;
                let mut k_arg = *kdim;
                let grid = ((n_arg as u32).div_ceil(8), 1, 1);
                let mut off = 0i32;
                while off < b {
                    let chunk = (b - off).min(16);
                    let mut c_xp = x_ptr + (off as u64) * (*kdim as u64) * 4;
                    let mut c_yp = y_ptr + (off as u64) * (*n as u64) * 4;
                    let mut c_b = chunk;
                    // SAFETY: Kernel arguments match `gemv_fp8_*`.
                    unsafe {
                        if chunk == 1 {
                            let mut args: [*mut c_void; 6] = [
                                (&mut wp as *mut u64).cast(),
                                (&mut sp as *mut u64).cast(),
                                (&mut c_xp as *mut u64).cast(),
                                (&mut c_yp as *mut u64).cast(),
                                (&mut n_arg as *mut i32).cast(),
                                (&mut k_arg as *mut i32).cast(),
                            ];
                            if n_arg <= 256 {
                                k.gemv_fp8_b1_small_n.launch(
                                    (n_arg as u32, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut args,
                                )?;
                            } else {
                                k.gemv_fp8_b1.launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                            }
                        } else {
                            let func = if chunk <= 8 {
                                &k.gemv_fp8_b8
                            } else {
                                &k.gemv_fp8_b16
                            };
                            let mut args: [*mut c_void; 7] = [
                                (&mut wp as *mut u64).cast(),
                                (&mut sp as *mut u64).cast(),
                                (&mut c_xp as *mut u64).cast(),
                                (&mut c_yp as *mut u64).cast(),
                                (&mut n_arg as *mut i32).cast(),
                                (&mut k_arg as *mut i32).cast(),
                                (&mut c_b as *mut i32).cast(),
                            ];
                            func.launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                        }
                    }
                    off += chunk;
                }
            }
            DenseWeight::Nvfp4 {
                w: wbuf,
                scales,
                tensor_scale,
                n,
                k: kdim,
            } => {
                let mut wp = wbuf.device_ptr();
                let mut sp = scales.device_ptr();
                let mut ts = *tensor_scale;
                let mut n_arg = *n;
                let mut k_arg = *kdim;
                let grid = ((n_arg as u32).div_ceil(8), 1, 1);
                if b == 1 {
                    let mut c_xp = x_ptr;
                    let mut c_yp = y_ptr;
                    // SAFETY: Kernel arguments match `gemv_nvfp4_b1*`.
                    unsafe {
                        let mut args: [*mut c_void; 7] = [
                            (&mut wp as *mut u64).cast(),
                            (&mut sp as *mut u64).cast(),
                            (&mut ts as *mut f32).cast(),
                            (&mut c_xp as *mut u64).cast(),
                            (&mut c_yp as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                        ];
                        if n_arg <= 256 {
                            k.gemv_nvfp4_b1_small_n.launch(
                                (n_arg as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut args,
                            )?;
                        } else {
                            k.gemv_nvfp4_b1.launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                        }
                    }
                    return Ok(());
                }
                let mut dst_bf16 = ctx.x_bf16_tmp;
                let mut tot_x = b * (*kdim);
                // SAFETY: Kernel arguments match `f32_to_bf16_vec`.
                unsafe {
                    let mut args_c: [*mut c_void; 3] = [
                        (&mut xp as *mut u64).cast(),
                        (&mut dst_bf16 as *mut u64).cast(),
                        (&mut tot_x as *mut i32).cast(),
                    ];
                    k.f32_to_bf16_vec.launch(
                        ((tot_x as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args_c,
                    )?;
                }
                let mut off = 0i32;
                while off < b {
                    let chunk = (b - off).min(8);
                    let mut c_xp_bf = ctx.x_bf16_tmp + (off as u64) * (*kdim as u64) * 2;
                    let mut c_yp = y_ptr + (off as u64) * (*n as u64) * 4;
                    let mut c_b = chunk;
                    let func = if chunk <= 2 {
                        &k.gemv_nvfp4_b2
                    } else if chunk <= 4 {
                        &k.gemv_nvfp4_b4
                    } else {
                        &k.gemv_nvfp4_b8_bf16x2
                    };
                    // SAFETY: Kernel arguments match `gemv_nvfp4_b{2,4,8_bf16x2}`.
                    unsafe {
                        let mut args: [*mut c_void; 8] = [
                            (&mut wp as *mut u64).cast(),
                            (&mut sp as *mut u64).cast(),
                            (&mut ts as *mut f32).cast(),
                            (&mut c_xp_bf as *mut u64).cast(),
                            (&mut c_yp as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                            (&mut c_b as *mut i32).cast(),
                        ];
                        func.launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                    }
                    off += chunk;
                }
            }
        }
        Ok(())
    }

    fn launch_hc_mix(ctx: &DenseCtx<'_>, hc: &HcWeightsGpu, s: &ScratchGpu, b: i32) -> Result<()> {
        let k = ctx.k;
        let stream = ctx.stream;
        let mut p_x = s.hc_streams.device_ptr();
        let mut p_w = hc.hc_norm.device_ptr();
        let mut p_norm = s.hc_normed.device_ptr();
        let mut eps = 1e-6f32;
        let mut b_arg = b;
        // SAFETY: Kernel arguments match `grouped_gemma_rmsnorm_8192`.
        unsafe {
            let mut args: [*mut c_void; 5] = [
                (&mut p_x as *mut u64).cast(),
                (&mut p_w as *mut u64).cast(),
                (&mut p_norm as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            k.grouped_gemma_rmsnorm_8192.launch(
                (b as u32, 4, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )?;
        }
        launch_dense(
            ctx,
            &hc.down,
            s.hc_normed.device_ptr(),
            s.hc_low.device_ptr(),
            b,
        )?;
        if b == 1 {
            let mut p_low = s.hc_low.device_ptr();
            let mut p_out = s.x_in.device_ptr();
            match &hc.up {
                DenseWeight::Bf16 { buf, .. } => {
                    let mut pw = buf.device_ptr();
                    // SAFETY: Kernel arguments match `fused_hc_up_mix_bf16`.
                    unsafe {
                        let mut args: [*mut c_void; 5] = [
                            (&mut pw as *mut u64).cast(),
                            (&mut p_low as *mut u64).cast(),
                            (&mut p_norm as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        k.fused_hc_up_mix_bf16.launch(
                            (256, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                DenseWeight::Fp8 { w, scales, .. } => {
                    let mut pw = w.device_ptr();
                    let mut ps = scales.device_ptr();
                    // SAFETY: Kernel arguments match `fused_hc_up_mix_fp8`.
                    unsafe {
                        let mut args: [*mut c_void; 6] = [
                            (&mut pw as *mut u64).cast(),
                            (&mut ps as *mut u64).cast(),
                            (&mut p_low as *mut u64).cast(),
                            (&mut p_norm as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        k.fused_hc_up_mix_fp8.launch(
                            (128, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                DenseWeight::Nvfp4 {
                    w,
                    scales,
                    tensor_scale,
                    ..
                } => {
                    let mut pw = w.device_ptr();
                    let mut ps = scales.device_ptr();
                    let mut ts = *tensor_scale;
                    // SAFETY: Kernel arguments match `fused_hc_up_mix_nvfp4`.
                    unsafe {
                        let mut args: [*mut c_void; 7] = [
                            (&mut pw as *mut u64).cast(),
                            (&mut ps as *mut u64).cast(),
                            (&mut ts as *mut f32).cast(),
                            (&mut p_low as *mut u64).cast(),
                            (&mut p_norm as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        k.fused_hc_up_mix_nvfp4.launch(
                            (256, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
            }
            return Ok(());
        }
        let mut p_low = s.hc_low.device_ptr();
        let mut tot = b * HC_LOWRANK as i32;
        // SAFETY: Kernel arguments match `hc_silu_div4`.
        unsafe {
            let mut args: [*mut c_void; 2] =
                [(&mut p_low as *mut u64).cast(), (&mut tot as *mut i32).cast()];
            k.hc_silu_div4.launch(
                ((tot as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )?;
        }
        launch_dense(
            ctx,
            &hc.up,
            s.hc_low.device_ptr(),
            s.hc_up.device_ptr(),
            b,
        )?;
        let mut p_up = s.hc_up.device_ptr();
        let mut p_out = s.x_in.device_ptr();
        // SAFETY: Kernel arguments match `hc_mix_reduce_4x2048`.
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_norm as *mut u64).cast(),
                (&mut p_up as *mut u64).cast(),
                (&mut p_out as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            k.hc_mix_reduce_4x2048
                .launch((b as u32, 8, 1), (256, 1, 1), 0, stream, &mut args)?;
        }
        Ok(())
    }

    fn launch_hc_combine(
        ctx: &DenseCtx<'_>,
        hc: &HcWeightsGpu,
        s: &ScratchGpu,
        b: i32,
    ) -> Result<()> {
        let inject = hc
            .inject
            .as_ref()
            .ok_or_else(|| anyhow!("missing HC inject weights"))?;
        let mut b_arg = b;
        if b == 1
            && let DenseWeight::Bf16 { buf, .. } = inject
        {
            let mut pw = buf.device_ptr();
            let mut p_norm = s.hc_normed.device_ptr();
            let mut p_part = s.hc_up.device_ptr();
            let mut p_res = s.hc_streams.device_ptr();
            let mut p_bo = s.block_out.device_ptr();
            // SAFETY: Kernel arguments match split-K BF16 HC combine kernels.
            unsafe {
                let mut args1: [*mut c_void; 4] = [
                    (&mut pw as *mut u64).cast(),
                    (&mut p_norm as *mut u64).cast(),
                    (&mut p_part as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                ctx.k.hc_inject_splitk32_bf16.launch(
                    (32, 4, 1),
                    (32, 1, 1),
                    0,
                    ctx.stream,
                    &mut args1,
                )?;
                let mut args2: [*mut c_void; 4] = [
                    (&mut p_res as *mut u64).cast(),
                    (&mut p_bo as *mut u64).cast(),
                    (&mut p_part as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                ctx.k.fused_hc_combine_from_splitk32_4x2048.launch(
                    (1, 32, 1),
                    (64, 1, 1),
                    0,
                    ctx.stream,
                    &mut args2,
                )?;
            }
            return Ok(());
        }
        launch_dense(
            ctx,
            inject,
            s.hc_normed.device_ptr(),
            s.hc_inject.device_ptr(),
            b,
        )?;
        let mut p_res = s.hc_streams.device_ptr();
        let mut p_bo = s.block_out.device_ptr();
        let mut p_inj = s.hc_inject.device_ptr();
        // SAFETY: Kernel arguments match `hc_combine_4x2048`.
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_res as *mut u64).cast(),
                (&mut p_bo as *mut u64).cast(),
                (&mut p_inj as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            ctx.k
                .hc_combine_4x2048
                .launch((b as u32, 8, 1), (256, 1, 1), 0, ctx.stream, &mut args)?;
        }
        Ok(())
    }

    fn dispatch_ple_engram_layer1(
        ctx: &DenseCtx<'_>,
        ple: &PleLayer1Gpu,
        s: &ScratchGpu,
        b: i32,
    ) -> Result<()> {
        launch_dense(
            ctx,
            &ple.key_proj,
            s.ple_engram_in.device_ptr(),
            s.qkv_buf.device_ptr(),
            b,
        )?;
        launch_dense(
            ctx,
            &ple.value_proj,
            s.ple_engram_in.device_ptr(),
            s.block_out.device_ptr(),
            b,
        )?;
        let mut p_hc = s.hc_streams.device_ptr();
        let mut p_k = s.qkv_buf.device_ptr();
        let mut p_v = s.block_out.device_ptr();
        let mut p_nq = ple.norm_query.device_ptr();
        let mut p_nk = ple.norm_key.device_ptr();
        let mut p_nc = ple.norm_conv.device_ptr();
        let mut p_cw = ple.conv1d.device_ptr();
        let mut p_cs = ple.conv_state.device_ptr();
        let mut eps = 1e-6f32;
        let mut b_arg = b;
        // SAFETY: Kernel arguments match `fused_ple_engram_layer1_exact_4x2048` (`conv_state [8192, 9]`).
        unsafe {
            let mut args: [*mut c_void; 10] = [
                (&mut p_hc as *mut u64).cast(),
                (&mut p_k as *mut u64).cast(),
                (&mut p_v as *mut u64).cast(),
                (&mut p_nq as *mut u64).cast(),
                (&mut p_nk as *mut u64).cast(),
                (&mut p_nc as *mut u64).cast(),
                (&mut p_cw as *mut u64).cast(),
                (&mut p_cs as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            ctx.k.fused_ple_engram_layer1_exact_4x2048.launch(
                (4, 1, 1),
                (256, 1, 1),
                0,
                ctx.stream,
                &mut args,
            )?;
        }
        Ok(())
    }

    fn dispatch_layer(
        ctx: &DenseCtx<'_>,
        layer: &LayerGpu,
        s: &ScratchGpu,
        b: i32,
        start_pos: i32,
    ) -> Result<()> {
        let k = ctx.k;
        let stream = ctx.stream;
        let mut b_arg = b;

        launch_hc_mix(ctx, &layer.attn_hc, s, b)?;

        match &layer.attn {
            AttnGpu::Linear(la) => {
                launch_dense(
                    ctx,
                    &la.in_proj_qkv,
                    s.x_in.device_ptr(),
                    s.qkv_buf.device_ptr(),
                    b,
                )?;
                launch_dense(
                    ctx,
                    &la.in_proj_z,
                    s.x_in.device_ptr(),
                    s.z_buf.device_ptr(),
                    b,
                )?;
                launch_dense(
                    ctx,
                    &la.in_proj_a,
                    s.x_in.device_ptr(),
                    s.a_buf.device_ptr(),
                    b,
                )?;
                launch_dense(
                    ctx,
                    &la.in_proj_b,
                    s.x_in.device_ptr(),
                    s.b_buf.device_ptr(),
                    b,
                )?;

                // Exact GatedDeltaNet causal depthwise conv1d (k=4) + SiLU BEFORE delta-rule SSM!
                let mut p_qkv = s.qkv_buf.device_ptr();
                let mut p_cw = la.conv1d_w.device_ptr();
                let mut p_cs = la.conv_state.device_ptr();
                // SAFETY: Kernel arguments match `gdn_conv1d_silu_8192`.
                unsafe {
                    let mut args_conv: [*mut c_void; 4] = [
                        (&mut p_qkv as *mut u64).cast(),
                        (&mut p_cw as *mut u64).cast(),
                        (&mut p_cs as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    k.gdn_conv1d_silu_8192.launch(
                        (32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args_conv,
                    )?;
                }

                let mut p_z = s.z_buf.device_ptr();
                let mut p_a = s.a_buf.device_ptr();
                let mut p_b = s.b_buf.device_ptr();
                let mut p_alog = la.a_log.device_ptr();
                let mut p_dt = la.dt_bias.device_ptr();
                let mut p_nw = la.norm.device_ptr();
                let mut p_ssm = la.ssm_state.device_ptr();
                let mut p_out = s.attn_out.device_ptr();
                // SAFETY: Kernel arguments match `fused_linear_attn_smem_d128`.
                unsafe {
                    let mut args: [*mut c_void; 10] = [
                        (&mut p_qkv as *mut u64).cast(),
                        (&mut p_z as *mut u64).cast(),
                        (&mut p_a as *mut u64).cast(),
                        (&mut p_b as *mut u64).cast(),
                        (&mut p_alog as *mut u64).cast(),
                        (&mut p_dt as *mut u64).cast(),
                        (&mut p_nw as *mut u64).cast(),
                        (&mut p_ssm as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    k.fused_linear_attn_smem_d128.launch(
                        (32, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }

                launch_dense(
                    ctx,
                    &la.out_proj,
                    s.attn_out.device_ptr(),
                    s.block_out.device_ptr(),
                    b,
                )?;
            }
            AttnGpu::Full(fa) => {
                launch_dense(
                    ctx,
                    &fa.q_proj,
                    s.x_in.device_ptr(),
                    s.qkv_buf.device_ptr(),
                    b,
                )?;
                launch_dense(ctx, &fa.k_proj, s.x_in.device_ptr(), s.k_buf.device_ptr(), b)?;
                launch_dense(ctx, &fa.v_proj, s.x_in.device_ptr(), s.v_buf.device_ptr(), b)?;

                let mut p_qg = s.qkv_buf.device_ptr();
                let mut p_k = s.k_buf.device_ptr();
                let mut p_v = s.v_buf.device_ptr();
                let mut p_qn = fa.q_norm.device_ptr();
                let mut p_kn = fa.k_norm.device_ptr();
                let mut p_pt = s.pos_t.device_ptr();
                let mut p_ph = s.pos_h.device_ptr();
                let mut p_pw = s.pos_w.device_ptr();
                let mut p_qrot = s.q_rot_buf.device_ptr();
                let mut p_gate = s.gate_buf.device_ptr();
                let mut p_kc = fa.k_cache.device_ptr();
                let mut p_vc = fa.v_cache.device_ptr();
                let mut p_out = s.attn_out.device_ptr();
                let mut sp = start_pos;

                // Phase 1: Q/K GemmaRMSNorm + exact 3D interleaved mRoPE + KV cache write.
                // SAFETY: Kernel arguments match `full_attn_prep_mrope_kv_d256`.
                unsafe {
                    let mut args_prep: [*mut c_void; 14] = [
                        (&mut p_qg as *mut u64).cast(),
                        (&mut p_k as *mut u64).cast(),
                        (&mut p_v as *mut u64).cast(),
                        (&mut p_qn as *mut u64).cast(),
                        (&mut p_kn as *mut u64).cast(),
                        (&mut p_pt as *mut u64).cast(),
                        (&mut p_ph as *mut u64).cast(),
                        (&mut p_pw as *mut u64).cast(),
                        (&mut p_qrot as *mut u64).cast(),
                        (&mut p_gate as *mut u64).cast(),
                        (&mut p_kc as *mut u64).cast(),
                        (&mut p_vc as *mut u64).cast(),
                        (&mut sp as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    k.full_attn_prep_mrope_kv_d256.launch(
                        (16, b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args_prep,
                    )?;
                }

                // Phase 2: Race-free full-context causal FlashAttention over `0..=start_pos+t`.
                // SAFETY: Kernel arguments match `full_attn_flash_d256`.
                unsafe {
                    let mut args_flash: [*mut c_void; 7] = [
                        (&mut p_qrot as *mut u64).cast(),
                        (&mut p_gate as *mut u64).cast(),
                        (&mut p_kc as *mut u64).cast(),
                        (&mut p_vc as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut sp as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    k.full_attn_flash_d256.launch(
                        (16, b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args_flash,
                    )?;
                }

                launch_dense(
                    ctx,
                    &fa.o_proj,
                    s.attn_out.device_ptr(),
                    s.block_out.device_ptr(),
                    b,
                )?;
            }
        }

        launch_hc_combine(ctx, &layer.attn_hc, s, b)?;
        launch_hc_mix(ctx, &layer.mlp_hc, s, b)?;

        // MoE stage: Router Top-8 -> Shared Expert -> 8-of-256 NVFP4 Experts -> Combine
        let moe = &layer.moe;
        launch_dense(
            ctx,
            &moe.router_gate,
            s.x_in.device_ptr(),
            s.router_logits.device_ptr(),
            b,
        )?;
        {
            let mut p_rl = s.router_logits.device_ptr();
            let mut p_ids = s.topk_ids.device_ptr();
            let mut p_w = s.topk_weights.device_ptr();
            // SAFETY: Kernel arguments match `moe_router_top8_256`.
            unsafe {
                let mut args: [*mut c_void; 4] = [
                    (&mut p_rl as *mut u64).cast(),
                    (&mut p_ids as *mut u64).cast(),
                    (&mut p_w as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                k.moe_router_top8_256.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        if b == 1 {
            let mut p_x = s.x_in.device_ptr();
            let mut p_out = s.sh_gate.device_ptr();
            let mut n_arg = 512i32;
            let mut k_arg = HIDDEN_SIZE as i32;
            match (&moe.shared_gate_proj, &moe.shared_up_proj) {
                (DenseWeight::Bf16 { buf: wg, .. }, DenseWeight::Bf16 { buf: wu, .. }) => {
                    let mut pg = wg.device_ptr();
                    let mut pu = wu.device_ptr();
                    // SAFETY: Kernel arguments match `fused_shared_gate_up_swiglu_bf16`.
                    unsafe {
                        let mut args: [*mut c_void; 6] = [
                            (&mut pg as *mut u64).cast(),
                            (&mut pu as *mut u64).cast(),
                            (&mut p_x as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                        ];
                        k.fused_shared_gate_up_swiglu_bf16.launch(
                            (64, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                (
                    DenseWeight::Fp8 {
                        w: wg, scales: sg, ..
                    },
                    DenseWeight::Fp8 {
                        w: wu, scales: su, ..
                    },
                ) => {
                    let mut pg = wg.device_ptr();
                    let mut psg = sg.device_ptr();
                    let mut pu = wu.device_ptr();
                    let mut psu = su.device_ptr();
                    // SAFETY: Kernel arguments match `fused_shared_gate_up_swiglu_fp8`.
                    unsafe {
                        let mut args: [*mut c_void; 8] = [
                            (&mut pg as *mut u64).cast(),
                            (&mut psg as *mut u64).cast(),
                            (&mut pu as *mut u64).cast(),
                            (&mut psu as *mut u64).cast(),
                            (&mut p_x as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                        ];
                        k.fused_shared_gate_up_swiglu_fp8.launch(
                            (64, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                (
                    DenseWeight::Nvfp4 {
                        w: wg,
                        scales: sg,
                        tensor_scale: tsg,
                        ..
                    },
                    DenseWeight::Nvfp4 {
                        w: wu,
                        scales: su,
                        tensor_scale: tsu,
                        ..
                    },
                ) => {
                    let mut pg = wg.device_ptr();
                    let mut psg = sg.device_ptr();
                    let mut tg = *tsg;
                    let mut pu = wu.device_ptr();
                    let mut psu = su.device_ptr();
                    let mut tu = *tsu;
                    // SAFETY: Kernel arguments match `fused_shared_gate_up_swiglu_nvfp4`.
                    unsafe {
                        let mut args: [*mut c_void; 10] = [
                            (&mut pg as *mut u64).cast(),
                            (&mut psg as *mut u64).cast(),
                            (&mut tg as *mut f32).cast(),
                            (&mut pu as *mut u64).cast(),
                            (&mut psu as *mut u64).cast(),
                            (&mut tu as *mut f32).cast(),
                            (&mut p_x as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                        ];
                        k.fused_shared_gate_up_swiglu_nvfp4.launch(
                            (64, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                _ => {
                    launch_dense(
                        ctx,
                        &moe.shared_gate_proj,
                        s.x_in.device_ptr(),
                        s.sh_gate.device_ptr(),
                        b,
                    )?;
                    launch_dense(
                        ctx,
                        &moe.shared_up_proj,
                        s.x_in.device_ptr(),
                        s.sh_up.device_ptr(),
                        b,
                    )?;
                    let mut p_g = s.sh_gate.device_ptr();
                    let mut p_u = s.sh_up.device_ptr();
                    let mut tot = 512i32;
                    // SAFETY: Kernel arguments match `swiglu_vec`.
                    unsafe {
                        let mut args: [*mut c_void; 4] = [
                            (&mut p_g as *mut u64).cast(),
                            (&mut p_u as *mut u64).cast(),
                            (&mut p_g as *mut u64).cast(),
                            (&mut tot as *mut i32).cast(),
                        ];
                        k.swiglu_vec
                            .launch((2, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
                    }
                }
            }
        } else {
            launch_dense(
                ctx,
                &moe.shared_gate_proj,
                s.x_in.device_ptr(),
                s.sh_gate.device_ptr(),
                b,
            )?;
            launch_dense(
                ctx,
                &moe.shared_up_proj,
                s.x_in.device_ptr(),
                s.sh_up.device_ptr(),
                b,
            )?;
            let mut p_g = s.sh_gate.device_ptr();
            let mut p_u = s.sh_up.device_ptr();
            let mut tot = b * 512;
            // SAFETY: Kernel arguments match `swiglu_vec`.
            unsafe {
                let mut args: [*mut c_void; 4] = [
                    (&mut p_g as *mut u64).cast(),
                    (&mut p_u as *mut u64).cast(),
                    (&mut p_g as *mut u64).cast(),
                    (&mut tot as *mut i32).cast(),
                ];
                k.swiglu_vec.launch(
                    ((tot as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        launch_dense(
            ctx,
            &moe.shared_down_proj,
            s.sh_gate.device_ptr(),
            s.sh_out.device_ptr(),
            b,
        )?;
        launch_dense(
            ctx,
            &moe.shared_gate_w,
            s.x_in.device_ptr(),
            s.sh_gate_scalar.device_ptr(),
            b,
        )?;

        {
            let mut p_src = s.x_in.device_ptr();
            let mut p_dst = s.x_bf16_tmp.device_ptr();
            let mut tot = b * HIDDEN_SIZE as i32;
            // SAFETY: Kernel arguments match `f32_to_bf16_vec`.
            unsafe {
                let mut args: [*mut c_void; 3] = [
                    (&mut p_src as *mut u64).cast(),
                    (&mut p_dst as *mut u64).cast(),
                    (&mut tot as *mut i32).cast(),
                ];
                k.f32_to_bf16_vec.launch(
                    ((tot as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        if b == 1 {
            let mut p_gu8 = moe.gate_u8.device_ptr();
            let mut p_gsc = moe.gate_sc.device_ptr();
            let mut p_gts = moe.gate_ts.device_ptr();
            let mut p_uu8 = moe.up_u8.device_ptr();
            let mut p_usc = moe.up_sc.device_ptr();
            let mut p_uts = moe.up_ts.device_ptr();
            let mut p_ids = s.topk_ids.device_ptr();
            let mut p_x = s.x_bf16_tmp.device_ptr();
            let mut p_mid = s.moe_mid.device_ptr();
            // SAFETY: Kernel arguments match `moe_nvfp4_gate_up_swiglu_b1`.
            unsafe {
                let mut args: [*mut c_void; 9] = [
                    (&mut p_gu8 as *mut u64).cast(),
                    (&mut p_gsc as *mut u64).cast(),
                    (&mut p_gts as *mut u64).cast(),
                    (&mut p_uu8 as *mut u64).cast(),
                    (&mut p_usc as *mut u64).cast(),
                    (&mut p_uts as *mut u64).cast(),
                    (&mut p_ids as *mut u64).cast(),
                    (&mut p_x as *mut u64).cast(),
                    (&mut p_mid as *mut u64).cast(),
                ];
                k.moe_nvfp4_gate_up_swiglu_b1.launch(
                    (64, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
            let mut p_du8 = moe.down_u8.device_ptr();
            let mut p_dsc = moe.down_sc.device_ptr();
            let mut p_dts = moe.down_ts.device_ptr();
            let mut p_w = s.topk_weights.device_ptr();
            let mut p_sho = s.sh_out.device_ptr();
            let mut p_shg = s.sh_gate_scalar.device_ptr();
            let mut p_out = s.block_out.device_ptr();
            // SAFETY: Kernel arguments match `moe_nvfp4_down_reduce_b1`.
            unsafe {
                let mut args: [*mut c_void; 9] = [
                    (&mut p_du8 as *mut u64).cast(),
                    (&mut p_dsc as *mut u64).cast(),
                    (&mut p_dts as *mut u64).cast(),
                    (&mut p_ids as *mut u64).cast(),
                    (&mut p_w as *mut u64).cast(),
                    (&mut p_mid as *mut u64).cast(),
                    (&mut p_sho as *mut u64).cast(),
                    (&mut p_shg as *mut u64).cast(),
                    (&mut p_out as *mut u64).cast(),
                ];
                k.moe_nvfp4_down_reduce_b1.launch(
                    (256, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        } else {
            let max_active = ((b as u32) * 8).min(NUM_EXPERTS as u32);
            {
                let mut p_ids = s.topk_ids.device_ptr();
                let mut p_cnt = s.expert_counts.device_ptr();
                let mut p_off = s.expert_offsets.device_ptr();
                let mut p_srt = s.sorted_tok_slot.device_ptr();
                let mut p_act = s.active_experts.device_ptr();
                // SAFETY: Kernel arguments match `moe_group_experts`.
                unsafe {
                    let mut args: [*mut c_void; 6] = [
                        (&mut p_ids as *mut u64).cast(),
                        (&mut p_cnt as *mut u64).cast(),
                        (&mut p_off as *mut u64).cast(),
                        (&mut p_srt as *mut u64).cast(),
                        (&mut p_act as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    k.moe_group_experts
                        .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
                }
            }
            {
                let mut p_gu8 = moe.gate_u8.device_ptr();
                let mut p_gsc = moe.gate_sc.device_ptr();
                let mut p_gts = moe.gate_ts.device_ptr();
                let mut p_uu8 = moe.up_u8.device_ptr();
                let mut p_usc = moe.up_sc.device_ptr();
                let mut p_uts = moe.up_ts.device_ptr();
                let mut p_cnt = s.expert_counts.device_ptr();
                let mut p_off = s.expert_offsets.device_ptr();
                let mut p_srt = s.sorted_tok_slot.device_ptr();
                let mut p_act = s.active_experts.device_ptr();
                let mut p_x = s.x_bf16_tmp.device_ptr();
                let mut p_mid = s.moe_mid.device_ptr();
                // SAFETY: Kernel arguments match `moe_nvfp4_gate_up_swiglu`.
                unsafe {
                    let mut args: [*mut c_void; 12] = [
                        (&mut p_gu8 as *mut u64).cast(),
                        (&mut p_gsc as *mut u64).cast(),
                        (&mut p_gts as *mut u64).cast(),
                        (&mut p_uu8 as *mut u64).cast(),
                        (&mut p_usc as *mut u64).cast(),
                        (&mut p_uts as *mut u64).cast(),
                        (&mut p_cnt as *mut u64).cast(),
                        (&mut p_off as *mut u64).cast(),
                        (&mut p_srt as *mut u64).cast(),
                        (&mut p_act as *mut u64).cast(),
                        (&mut p_x as *mut u64).cast(),
                        (&mut p_mid as *mut u64).cast(),
                    ];
                    k.moe_nvfp4_gate_up_swiglu.launch(
                        (64, max_active, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            }
            {
                let mut p_sho = s.sh_out.device_ptr();
                let mut p_shg = s.sh_gate_scalar.device_ptr();
                let mut p_out = s.block_out.device_ptr();
                // SAFETY: Kernel arguments match `moe_init_shared_out`.
                unsafe {
                    let mut args: [*mut c_void; 4] = [
                        (&mut p_sho as *mut u64).cast(),
                        (&mut p_shg as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    k.moe_init_shared_out.launch(
                        (b as u32, 8, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            }
            {
                let mut p_du8 = moe.down_u8.device_ptr();
                let mut p_dsc = moe.down_sc.device_ptr();
                let mut p_dts = moe.down_ts.device_ptr();
                let mut p_cnt = s.expert_counts.device_ptr();
                let mut p_off = s.expert_offsets.device_ptr();
                let mut p_srt = s.sorted_tok_slot.device_ptr();
                let mut p_act = s.active_experts.device_ptr();
                let mut p_w = s.topk_weights.device_ptr();
                let mut p_mid = s.moe_mid.device_ptr();
                let mut p_out = s.block_out.device_ptr();
                // SAFETY: Kernel arguments match `moe_nvfp4_down_reduce`.
                unsafe {
                    let mut args: [*mut c_void; 10] = [
                        (&mut p_du8 as *mut u64).cast(),
                        (&mut p_dsc as *mut u64).cast(),
                        (&mut p_dts as *mut u64).cast(),
                        (&mut p_cnt as *mut u64).cast(),
                        (&mut p_off as *mut u64).cast(),
                        (&mut p_srt as *mut u64).cast(),
                        (&mut p_act as *mut u64).cast(),
                        (&mut p_w as *mut u64).cast(),
                        (&mut p_mid as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                    ];
                    k.moe_nvfp4_down_reduce.launch(
                        (128, max_active, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            }
        }

        launch_hc_combine(ctx, &layer.mlp_hc, s, b)?;
        Ok(())
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum LmHeadMode {
        Skip,
        LastToken,
        AllTokens,
    }

    struct ForwardStep<'a> {
        tokens: &'a [i32],
        pos_t: &'a [i32],
        pos_h: &'a [i32],
        pos_w: &'a [i32],
        mm_embeds_ptr: u64,
        mm_slots: Option<&'a [i32]>,
        engram_history: &'a [i32],
        engram_prefix_len: usize,
        start_pos: i32,
        lm_head_mode: LmHeadMode,
    }

    struct MtpBatchArgs<'a> {
        hc_src_ptr: u64,
        next_tokens: &'a [i32],
        pos_t: &'a [i32],
        pos_h: &'a [i32],
        pos_w: &'a [i32],
        kv_start_pos: i32,
        lm_head_mode: LmHeadMode,
    }

    struct MtpDraftRequest<'a> {
        hc_src_ptr: u64,
        sync_tokens: &'a [i32],
        kv_start_pos: i32,
        rope_start_pos: i32,
        num_drafts: usize,
        sampling: &'a SamplingParams,
        generated_tokens: &'a [i32],
    }

    struct VisionCacheEntry {
        hash: u64,
        grid_thw: (usize, usize, usize),
        embeds: Vec<f32>,
    }

    /// Live GPU-resident 40-layer Qwen4-35B-A3B-NVFP4 inference engine.
    pub struct LiveQwen4Engine {
        config: LiveEngineConfig,
        backend: Arc<CudaBackend>,
        mem_ops: CudaMemOps,
        cublas: Option<CublasTensorCore>,
        kernels: Kernels,
        _flat_img: DeviceFlatWeights,
        _conv1d_fallback_buf: Option<DeviceBuffer>,
        embed_tokens: GpuView,
        layers: Vec<LayerGpu>,
        ple_layer1: Option<PleLayer1Gpu>,
        final_hc: HcWeightsGpu,
        lm_head: DenseWeight,
        mtp: Option<MtpGpu>,
        state_snapshot: Option<StateSnapshot>,
        ssd_engram: Option<SsdEngramRuntime>,
        vision: Option<VisionEncoderGpu>,
        vision_cache: VecDeque<VisionCacheEntry>,
        tokenizer: Arc<Qwen4Tokenizer>,
        scratch: ScratchGpu,
        host_engram: Vec<f32>,
        host_logits: Vec<f32>,
        cur_pos: i32,
        next_rope_pos: i32,
    }

    impl LiveQwen4Engine {
        /// Loads all 40 layers, optional SSD Engram, optional shipped NVFP4 MTP, optional ViT
        /// vision encoder, and Qwen4 tokenizer onto GPU 0.
        pub fn load(config: LiveEngineConfig) -> Result<Self> {
            let t_total = Instant::now();
            let prec = DensePrecision::parse(&config.precision)?;
            let backend = Arc::new(CudaBackend::new(0).context("init GB10 CudaBackend")?);
            let mem_ops = CudaMemOps::load()?;
            let kernels = Kernels::load(&backend, &config.cubin_path)?;
            let tokenizer = Arc::new(
                Qwen4Tokenizer::from_dir(&config.checkpoint_dir)
                    .context("load Qwen4Tokenizer from checkpoint_dir")?,
            );

            let ssd_engram = if config.enable_ssd_engram {
                let t_eng = Instant::now();
                let rt = SsdEngramRuntime::open_from_safetensors_dir(&config.checkpoint_dir)
                    .context("open SSD Engram runtime")?;
                info!(
                    gb = format_args!("{:.2}", rt.total_table_bytes() as f64 / 1e9),
                    shards = rt.shards().len(),
                    ms = format_args!("{:.1}", t_eng.elapsed().as_secs_f64() * 1000.0),
                    "opened SSD Engram runtime"
                );
                Some(rt)
            } else {
                None
            };

            let vision = if config.enable_vision {
                let t_vis = Instant::now();
                let vit =
                    VisionEncoderGpu::load(&backend, &config.checkpoint_dir, &config.cubin_path)
                        .context("load Qwen3-VL VisionEncoderGpu")?;
                info!(
                    ms = format_args!("{:.1}", t_vis.elapsed().as_secs_f64() * 1000.0),
                    "loaded Qwen3-VL VisionEncoderGpu"
                );
                Some(vit)
            } else {
                None
            };

            let t_load = Instant::now();
            let flat_img: DeviceFlatWeights = if let Some(ref cache_path) = config.cache_image
                && cache_path.exists()
            {
                let header = read_flat_image_header(cache_path)
                    .with_context(|| format!("read .q4bin header {}", cache_path.display()))?;
                let dev_buf = backend
                    .alloc_device_bytes_raw(header.data_len as usize)
                    .context("alloc GPU-native DeviceBuffer for .q4bin")?;
                let dev_ptr = dev_buf.device_ptr();
                let use_o_direct = match config.load_mode.as_str() {
                    "direct" => true,
                    "warm" | "mmap" | "mmap-populate" => false,
                    other => bail!(
                        "unsupported load_mode {other:?}: expected \"warm\" or \"direct\""
                    ),
                };
                let stats = stream_flat_payload_parallel(
                    cache_path,
                    &header,
                    16,
                    use_o_direct,
                    |off, slice| {
                        // SAFETY: Disjoint `[off, off + slice.len())` inside `dev_buf`.
                        unsafe { backend.copy_htod_disjoint(dev_ptr, off, slice) }.map_err(|e| {
                            WeightsError::InvalidFlatImage(format!("HtoD failed: {e}"))
                        })
                    },
                )
                .with_context(|| format!("stream .q4bin payload {}", cache_path.display()))?;
                info!(
                    cache = %cache_path.display(),
                    gb = format_args!("{:.2}", stats.bytes_loaded as f64 / 1e9),
                    gb_s = format_args!("{:.2}", stats.gb_per_sec),
                    o_direct = stats.used_o_direct,
                    secs = format_args!("{:.2}", t_load.elapsed().as_secs_f64()),
                    "loaded GPU weight image from .q4bin"
                );
                DeviceFlatWeights::new(header, dev_buf)
            } else {
                let mut filter = LoadFilter::text_only_dflash2();
                filter.skip_ple_table = !config.enable_ssd_engram;
                filter.skip_mtp = !config.enable_mtp;
                let idx = SafetensorsIndex::open_dir(&config.checkpoint_dir, filter)
                    .context("open safetensors checkpoint directory")?;
                let img = build_device_weights_parallel(
                    &backend,
                    &idx,
                    prec,
                    config.enable_ssd_engram,
                    config.enable_mtp,
                    config.cache_image.as_deref(),
                )?;
                info!(
                    gb = format_args!("{:.2}", img.data_len() as f64 / 1e9),
                    secs = format_args!("{:.2}", t_load.elapsed().as_secs_f64()),
                    "packed GPU weight image from safetensors"
                );
                img
            };

            // Load 30 GDN `linear_attn.conv1d.weight` tensors from `.q4bin` if present, or fall back
            // to reading those 30 tiny tensors (1.97 MB total, ~5 ms) from `checkpoint_dir`.
            let (conv1d_fallback_buf, conv1d_fallback_views) =
                if flat_img.contains("model.language_model.layers.0.linear_attn.conv1d.weight") {
                    (None, HashMap::new())
                } else {
                    let t_c = Instant::now();
                    let (buf, views) =
                        load_conv1d_weights_fallback(&config.checkpoint_dir, &backend)?;
                    info!(
                        ms = format_args!("{:.1}", t_c.elapsed().as_secs_f64() * 1000.0),
                        "loaded 30 GDN conv1d.weight tensors from checkpoint safetensors fallback"
                    );
                    (Some(buf), views)
                };

            let embed_tokens = view_raw(&flat_img, "model.language_model.embed_tokens.weight")?;
            let lm_head = view_dense(&flat_img, "lm_head.weight")?;
            let final_hc = view_hc(
                &flat_img,
                "model.language_model.hyper_connection_mixer",
                false,
            )?;

            let max_seq_len = config.max_seq_len.max(64);
            let mut layers = Vec::with_capacity(NUM_LAYERS);
            let mut num_linear_layers = 0usize;

            for l in 0..NUM_LAYERS {
                let pfx = format!("model.language_model.layers.{l}");
                let attn_hc = view_hc(&flat_img, &format!("{pfx}.attn_hyper_connection"), true)?;
                let mlp_hc = view_hc(&flat_img, &format!("{pfx}.mlp_hyper_connection"), true)?;

                let attn = if (l + 1).is_multiple_of(FULL_ATTENTION_INTERVAL) {
                    AttnGpu::Full(FullAttnGpu {
                        q_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.q_proj.weight"))?,
                        k_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.k_proj.weight"))?,
                        v_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.v_proj.weight"))?,
                        o_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.o_proj.weight"))?,
                        q_norm: view_raw(&flat_img, &format!("{pfx}.self_attn.q_norm.weight"))?,
                        k_norm: view_raw(&flat_img, &format!("{pfx}.self_attn.k_norm.weight"))?,
                        k_cache: backend
                            .alloc_device_bytes(max_seq_len * 512 * 2)
                            .context("alloc full-attn k_cache")?,
                        v_cache: backend
                            .alloc_device_bytes(max_seq_len * 512 * 2)
                            .context("alloc full-attn v_cache")?,
                    })
                } else {
                    num_linear_layers += 1;
                    let conv1d_w = if let Some(&v) = conv1d_fallback_views.get(&l) {
                        v
                    } else {
                        view_raw(&flat_img, &format!("{pfx}.linear_attn.conv1d.weight"))?
                    };
                    AttnGpu::Linear(LinearAttnGpu {
                        in_proj_qkv: view_dense(
                            &flat_img,
                            &format!("{pfx}.linear_attn.in_proj_qkv.weight"),
                        )?,
                        in_proj_z: view_dense(
                            &flat_img,
                            &format!("{pfx}.linear_attn.in_proj_z.weight"),
                        )?,
                        in_proj_a: view_dense(
                            &flat_img,
                            &format!("{pfx}.linear_attn.in_proj_a.weight"),
                        )?,
                        in_proj_b: view_dense(
                            &flat_img,
                            &format!("{pfx}.linear_attn.in_proj_b.weight"),
                        )?,
                        conv1d_w,
                        a_log: view_raw(&flat_img, &format!("{pfx}.linear_attn.A_log"))?,
                        dt_bias: view_raw(&flat_img, &format!("{pfx}.linear_attn.dt_bias"))?,
                        norm: view_raw(&flat_img, &format!("{pfx}.linear_attn.norm.weight"))?,
                        out_proj: view_dense(
                            &flat_img,
                            &format!("{pfx}.linear_attn.out_proj.weight"),
                        )?,
                        conv_state: backend
                            .alloc_device_bytes(GDN_CONV_STATE_BYTES)
                            .context("alloc GDN conv_state")?,
                        ssm_state: backend
                            .alloc_device_bytes(GDN_SSM_STATE_BYTES)
                            .context("alloc GDN ssm_state")?,
                    })
                };

                let moe = MoeGpu {
                    router_gate: view_dense(&flat_img, &format!("{pfx}.mlp.gate.weight"))?,
                    gate_u8: view_raw(&flat_img, &format!("{pfx}.mlp.packed.gate_proj.u8"))?,
                    gate_sc: view_raw(&flat_img, &format!("{pfx}.mlp.packed.gate_proj.sc"))?,
                    gate_ts: view_raw(&flat_img, &format!("{pfx}.mlp.packed.gate_proj.ts"))?,
                    up_u8: view_raw(&flat_img, &format!("{pfx}.mlp.packed.up_proj.u8"))?,
                    up_sc: view_raw(&flat_img, &format!("{pfx}.mlp.packed.up_proj.sc"))?,
                    up_ts: view_raw(&flat_img, &format!("{pfx}.mlp.packed.up_proj.ts"))?,
                    down_u8: view_raw(&flat_img, &format!("{pfx}.mlp.packed.down_proj.u8"))?,
                    down_sc: view_raw(&flat_img, &format!("{pfx}.mlp.packed.down_proj.sc"))?,
                    down_ts: view_raw(&flat_img, &format!("{pfx}.mlp.packed.down_proj.ts"))?,
                    shared_gate_proj: view_dense(
                        &flat_img,
                        &format!("{pfx}.mlp.shared_expert.gate_proj.weight"),
                    )?,
                    shared_up_proj: view_dense(
                        &flat_img,
                        &format!("{pfx}.mlp.shared_expert.up_proj.weight"),
                    )?,
                    shared_down_proj: view_dense(
                        &flat_img,
                        &format!("{pfx}.mlp.shared_expert.down_proj.weight"),
                    )?,
                    shared_gate_w: view_dense(
                        &flat_img,
                        &format!("{pfx}.mlp.shared_expert_gate.weight"),
                    )?,
                };

                layers.push(LayerGpu {
                    attn_hc,
                    attn,
                    mlp_hc,
                    moe,
                });
            }

            let ple_layer1 = if config.enable_ssd_engram {
                let pfx = "model.language_model.layers.1.ple";
                if !flat_img.contains(&format!("{pfx}.key_proj.weight")) {
                    bail!(
                        ".q4bin cache does not contain Layer-1 PLE weights; rebuild cache or pass --no-ssd-engram"
                    );
                }
                Some(PleLayer1Gpu {
                    key_proj: view_dense(&flat_img, &format!("{pfx}.key_proj.weight"))?,
                    value_proj: view_dense(&flat_img, &format!("{pfx}.value_proj.weight"))?,
                    norm_query: view_raw(&flat_img, &format!("{pfx}.norm_query.weight"))?,
                    norm_key: view_raw(&flat_img, &format!("{pfx}.norm_key.weight"))?,
                    norm_conv: view_raw(&flat_img, &format!("{pfx}.norm_conv.weight"))?,
                    conv1d: view_raw(&flat_img, &format!("{pfx}.conv1d.weight"))?,
                    conv_state: backend
                        .alloc_device_bytes(PLE_CONV_STATE_BYTES)
                        .context("alloc PLE exact conv_state [8192, 9]")?,
                })
            } else {
                None
            };

            let mtp = if config.enable_mtp && config.mtp_steps > 0 {
                if !flat_img.contains("mtp.pre_fc_norm_embedding.weight") {
                    bail!(
                        ".q4bin cache does not contain MTP weights; rebuild cache or pass --no-mtp / --mtp-steps 0"
                    );
                }
                let mp = "mtp.layers.0";
                let mtp_fa = FullAttnGpu {
                    q_proj: view_dense(&flat_img, &format!("{mp}.self_attn.q_proj.weight"))?,
                    k_proj: view_dense(&flat_img, &format!("{mp}.self_attn.k_proj.weight"))?,
                    v_proj: view_dense(&flat_img, &format!("{mp}.self_attn.v_proj.weight"))?,
                    o_proj: view_dense(&flat_img, &format!("{mp}.self_attn.o_proj.weight"))?,
                    q_norm: view_raw(&flat_img, &format!("{mp}.self_attn.q_norm.weight"))?,
                    k_norm: view_raw(&flat_img, &format!("{mp}.self_attn.k_norm.weight"))?,
                    k_cache: backend
                        .alloc_device_bytes(max_seq_len * 512 * 2)
                        .context("alloc MTP k_cache")?,
                    v_cache: backend
                        .alloc_device_bytes(max_seq_len * 512 * 2)
                        .context("alloc MTP v_cache")?,
                };
                let mtp_moe = MoeGpu {
                    router_gate: view_dense(&flat_img, &format!("{mp}.mlp.gate.weight"))?,
                    gate_u8: view_raw(&flat_img, "mtp.layers.0.mlp.packed.gate_proj.u8")?,
                    gate_sc: view_raw(&flat_img, "mtp.layers.0.mlp.packed.gate_proj.sc")?,
                    gate_ts: view_raw(&flat_img, "mtp.layers.0.mlp.packed.gate_proj.ts")?,
                    up_u8: view_raw(&flat_img, "mtp.layers.0.mlp.packed.up_proj.u8")?,
                    up_sc: view_raw(&flat_img, "mtp.layers.0.mlp.packed.up_proj.sc")?,
                    up_ts: view_raw(&flat_img, "mtp.layers.0.mlp.packed.up_proj.ts")?,
                    down_u8: view_raw(&flat_img, "mtp.layers.0.mlp.packed.down_proj.u8")?,
                    down_sc: view_raw(&flat_img, "mtp.layers.0.mlp.packed.down_proj.sc")?,
                    down_ts: view_raw(&flat_img, "mtp.layers.0.mlp.packed.down_proj.ts")?,
                    shared_gate_proj: view_dense(
                        &flat_img,
                        &format!("{mp}.mlp.shared_expert.gate_proj.weight"),
                    )?,
                    shared_up_proj: view_dense(
                        &flat_img,
                        &format!("{mp}.mlp.shared_expert.up_proj.weight"),
                    )?,
                    shared_down_proj: view_dense(
                        &flat_img,
                        &format!("{mp}.mlp.shared_expert.down_proj.weight"),
                    )?,
                    shared_gate_w: view_dense(
                        &flat_img,
                        &format!("{mp}.mlp.shared_expert_gate.weight"),
                    )?,
                };
                Some(MtpGpu {
                    pre_fc_norm_embedding: view_raw(&flat_img, "mtp.pre_fc_norm_embedding.weight")?,
                    pre_fc_norm_hidden: view_raw(&flat_img, "mtp.pre_fc_norm_hidden.weight")?,
                    fc_embedding: view_dense(&flat_img, "mtp.fc_embedding.weight")?,
                    fc_hidden: view_dense(&flat_img, "mtp.fc_hidden.weight")?,
                    layer0: LayerGpu {
                        attn_hc: view_hc(&flat_img, &format!("{mp}.attn_hyper_connection"), true)?,
                        attn: AttnGpu::Full(mtp_fa),
                        mlp_hc: view_hc(&flat_img, &format!("{mp}.mlp_hyper_connection"), true)?,
                        moe: mtp_moe,
                    },
                    final_hc: view_hc(&flat_img, "mtp.hyper_connection_mixer", false)?,
                })
            } else {
                None
            };

            let state_snapshot = if mtp.is_some() {
                Some(StateSnapshot::new(
                    &backend,
                    num_linear_layers,
                    ple_layer1.is_some(),
                )?)
            } else {
                None
            };

            let scratch = ScratchGpu::new(&backend, MAX_PREFILL_CHUNK)?;
            let l2_win = L2PersistenceWindow::for_gb10(
                scratch.hc_streams.device_ptr(),
                8 * 1024 * 1024,
                1.0,
            );
            let _ = backend.set_stream_l2_window(l2_win);

            let cublas = CublasTensorCore::new(backend.raw_stream());

            info!(
                total_secs = format_args!("{:.2}", t_total.elapsed().as_secs_f64()),
                precision = prec.as_str(),
                max_seq_len,
                vision = vision.is_some(),
                ssd_engram = ssd_engram.is_some(),
                mtp = mtp.is_some(),
                mtp_steps = if mtp.is_some() { config.mtp_steps } else { 0 },
                cublas_bf16 = cublas.is_some(),
                "LiveQwen4Engine ready"
            );

            Ok(Self {
                config,
                backend,
                mem_ops,
                cublas,
                kernels,
                _flat_img: flat_img,
                _conv1d_fallback_buf: conv1d_fallback_buf,
                embed_tokens,
                layers,
                ple_layer1,
                final_hc,
                lm_head,
                mtp,
                state_snapshot,
                ssd_engram,
                vision,
                vision_cache: VecDeque::with_capacity(32),
                tokenizer,
                scratch,
                host_engram: vec![0.0f32; MAX_PREFILL_CHUNK * HIDDEN_SIZE],
                host_logits: vec![0.0f32; 4 * VOCAB_SIZE],
                cur_pos: 0,
                next_rope_pos: 0,
            })
        }

        pub fn tokenizer(&self) -> &Arc<Qwen4Tokenizer> {
            &self.tokenizer
        }

        pub fn config(&self) -> &LiveEngineConfig {
            &self.config
        }

        pub fn vision_enabled(&self) -> bool {
            self.vision.is_some()
        }

        pub fn mtp_enabled(&self) -> bool {
            self.mtp.is_some()
        }

        pub fn ssd_engram_enabled(&self) -> bool {
            self.ssd_engram.is_some()
        }

        /// Zeroes all 30 GDN `ssm_state`, 30 GDN `conv_state`, and Layer-1 PLE `conv_state`
        /// asynchronously on the engine's CUDA stream and resets sequence counters.
        pub fn reset_request_state(&mut self) -> Result<()> {
            self.backend.make_current()?;
            let stream = self.backend.raw_stream();
            for layer in &self.layers {
                if let AttnGpu::Linear(la) = &layer.attn {
                    self.mem_ops.memset_zero_async(
                        la.ssm_state.device_ptr(),
                        GDN_SSM_STATE_BYTES,
                        stream,
                    )?;
                    self.mem_ops.memset_zero_async(
                        la.conv_state.device_ptr(),
                        GDN_CONV_STATE_BYTES,
                        stream,
                    )?;
                }
            }
            if let Some(ref ple) = self.ple_layer1 {
                self.mem_ops.memset_zero_async(
                    ple.conv_state.device_ptr(),
                    PLE_CONV_STATE_BYTES,
                    stream,
                )?;
            }
            self.cur_pos = 0;
            self.next_rope_pos = 0;
            Ok(())
        }

        fn dense_ctx(&self) -> DenseCtx<'_> {
            DenseCtx {
                k: &self.kernels,
                cublas: self.cublas.as_ref(),
                x_bf16_tmp: self.scratch.x_bf16_tmp.device_ptr(),
                stream: self.backend.raw_stream(),
            }
        }

        fn dispatch_40_layers(&mut self, step: &ForwardStep<'_>) -> Result<()> {
            let b = step.tokens.len();
            if b == 0 || b > MAX_PREFILL_CHUNK {
                bail!("invalid forward batch size {b} (max {MAX_PREFILL_CHUNK})");
            }
            if (step.start_pos as usize) + b > self.config.max_seq_len {
                bail!(
                    "sequence position {} + {} exceeds max_seq_len {}",
                    step.start_pos,
                    b,
                    self.config.max_seq_len
                );
            }
            let stream = self.backend.raw_stream();
            let b_i32 = b as i32;

            // Upload token IDs and 3D mRoPE positions in stream order.
            self.mem_ops.memcpy_htod_async(
                self.scratch.token_ids.device_ptr(),
                i32_slice_as_bytes(step.tokens),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_t.device_ptr(),
                i32_slice_as_bytes(step.pos_t),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_h.device_ptr(),
                i32_slice_as_bytes(step.pos_h),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_w.device_ptr(),
                i32_slice_as_bytes(step.pos_w),
                stream,
            )?;

            // Prepare SSD Engram history slices and fire async NVMe prefetch BEFORE Layer 0!
            let engram_histories: Vec<&[i32]> =
                if self.ssd_engram.is_some() && self.ple_layer1.is_some() {
                    let h: Vec<&[i32]> = (0..b)
                        .map(|t| &step.engram_history[..step.engram_prefix_len + t + 1])
                        .collect();
                    if let Some(ref rt) = self.ssd_engram {
                        let _ = rt.prefetch_for_tokens(&h);
                    }
                    h
                } else {
                    Vec::new()
                };

            // 1. Embedding -> 4 HC streams (with multimodal splice when image tokens are present).
            let mut p_emb = self.embed_tokens.device_ptr();
            let mut p_tok = self.scratch.token_ids.device_ptr();
            let mut p_hc = self.scratch.hc_streams.device_ptr();
            let mut b_arg = b_i32;
            if let Some(slots) = step.mm_slots {
                self.mem_ops.memcpy_htod_async(
                    self.scratch.mm_slot_for_tok.device_ptr(),
                    i32_slice_as_bytes(slots),
                    stream,
                )?;
                let mut p_mm = step.mm_embeds_ptr;
                let mut p_slot = self.scratch.mm_slot_for_tok.device_ptr();
                // SAFETY: Kernel arguments match `embed_tokens_with_mm_to_hc4`.
                unsafe {
                    let mut args: [*mut c_void; 6] = [
                        (&mut p_emb as *mut u64).cast(),
                        (&mut p_tok as *mut u64).cast(),
                        (&mut p_mm as *mut u64).cast(),
                        (&mut p_slot as *mut u64).cast(),
                        (&mut p_hc as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    self.kernels.embed_tokens_with_mm_to_hc4.launch(
                        (b as u32, 8, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            } else {
                // SAFETY: Kernel arguments match `embed_tokens_to_hc4`.
                unsafe {
                    let mut args: [*mut c_void; 4] = [
                        (&mut p_emb as *mut u64).cast(),
                        (&mut p_tok as *mut u64).cast(),
                        (&mut p_hc as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    self.kernels.embed_tokens_to_hc4.launch(
                        (b as u32, 8, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            }

            // 2. Layer 0 runs on GPU while CPU reads prefetched NVMe Engram rows for Layer 1!
            let ctx = self.dense_ctx();
            dispatch_layer(&ctx, &self.layers[0], &self.scratch, b_i32, step.start_pos)?;

            // Overlap SSD Engram lookup + HtoD upload right before Layer 1.
            if let (Some(rt), Some(ple)) = (&self.ssd_engram, &self.ple_layer1) {
                let needed = b * HIDDEN_SIZE;
                let _ = rt.lookup_batch_f32(&engram_histories, &mut self.host_engram[..needed]);
                self.mem_ops.memcpy_htod_async(
                    self.scratch.ple_engram_in.device_ptr(),
                    f32_slice_as_bytes(&self.host_engram[..needed]),
                    stream,
                )?;
                let ctx = self.dense_ctx();
                dispatch_ple_engram_layer1(&ctx, ple, &self.scratch, b_i32)?;
            }

            // 3. Layers 1..40.
            let ctx = self.dense_ctx();
            for layer in &self.layers[1..] {
                dispatch_layer(&ctx, layer, &self.scratch, b_i32, step.start_pos)?;
            }

            // 4. Optional Final HC mixer + lm_head (leaves `scratch.hc_streams` intact for MTP!).
            match step.lm_head_mode {
                LmHeadMode::Skip => {}
                LmHeadMode::LastToken => {
                    launch_hc_mix(&ctx, &self.final_hc, &self.scratch, b_i32)?;
                    let last_x = self.scratch.x_in.device_ptr()
                        + ((b - 1) as u64) * (HIDDEN_SIZE as u64) * 4;
                    launch_dense(
                        &ctx,
                        &self.lm_head,
                        last_x,
                        self.scratch.logits.device_ptr(),
                        1,
                    )?;
                }
                LmHeadMode::AllTokens => {
                    if b > 4 {
                        bail!("AllTokens lm_head supports B <= 4, got {b}");
                    }
                    launch_hc_mix(&ctx, &self.final_hc, &self.scratch, b_i32)?;
                    launch_dense(
                        &ctx,
                        &self.lm_head,
                        self.scratch.x_in.device_ptr(),
                        self.scratch.logits.device_ptr(),
                        b_i32,
                    )?;
                }
            }

            Ok(())
        }

        fn dispatch_mtp_batch(&self, args: &MtpBatchArgs<'_>) -> Result<()> {
            let Some(ref mtp) = self.mtp else {
                return Ok(());
            };
            let b = args.next_tokens.len();
            if b == 0 || b > MAX_PREFILL_CHUNK {
                bail!("invalid MTP batch size {b}");
            }
            if (args.kv_start_pos as usize) + b > self.config.max_seq_len {
                bail!(
                    "MTP kv_start_pos {} + {} exceeds max_seq_len {}",
                    args.kv_start_pos,
                    b,
                    self.config.max_seq_len
                );
            }
            let stream = self.backend.raw_stream();
            let b_i32 = b as i32;
            let ctx = self.dense_ctx();

            self.mem_ops.memcpy_htod_async(
                self.scratch.token_ids.device_ptr(),
                i32_slice_as_bytes(args.next_tokens),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_t.device_ptr(),
                i32_slice_as_bytes(args.pos_t),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_h.device_ptr(),
                i32_slice_as_bytes(args.pos_h),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_w.device_ptr(),
                i32_slice_as_bytes(args.pos_w),
                stream,
            )?;

            // 1. Embed `next_tokens` into `qkv_buf [B, 4, 2048]` and extract stream 0 -> `[B, 2048]`.
            let mut p_emb = self.embed_tokens.device_ptr();
            let mut p_tok = self.scratch.token_ids.device_ptr();
            let mut p_tmp4 = self.scratch.qkv_buf.device_ptr();
            let mut b_arg = b_i32;
            // SAFETY: Kernel arguments match `embed_tokens_to_hc4`.
            unsafe {
                let mut k_args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut u64).cast(),
                    (&mut p_tok as *mut u64).cast(),
                    (&mut p_tmp4 as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.embed_tokens_to_hc4.launch(
                    (b as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }

            let mut emb_src_ptr = if b == 1 {
                self.scratch.qkv_buf.device_ptr()
            } else {
                let row_bytes = HIDDEN_SIZE * 4;
                for t in 0..b {
                    let dst = self.scratch.x_in.device_ptr() + (t * row_bytes) as u64;
                    let src = self.scratch.qkv_buf.device_ptr() + (t * HC_STREAM_BYTES) as u64;
                    self.mem_ops.memcpy_dtod_async(dst, src, row_bytes, stream)?;
                }
                self.scratch.x_in.device_ptr()
            };

            // pre_fc_norm_embedding -> fc_embedding -> block_out [B, 2048]
            let mut p_nw_e = mtp.pre_fc_norm_embedding.device_ptr();
            let mut p_norm_e = self.scratch.attn_out.device_ptr();
            let mut eps = 1e-6f32;
            // SAFETY: Kernel arguments match `gemma_rmsnorm_2048`.
            unsafe {
                let mut k_args: [*mut c_void; 5] = [
                    (&mut emb_src_ptr as *mut u64).cast(),
                    (&mut p_nw_e as *mut u64).cast(),
                    (&mut p_norm_e as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.gemma_rmsnorm_2048.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }
            launch_dense(
                &ctx,
                &mtp.fc_embedding,
                self.scratch.attn_out.device_ptr(),
                self.scratch.block_out.device_ptr(),
                b_i32,
            )?;

            // 2. pre_fc_norm_hidden on 4-stream hidden -> fc_hidden(B*4) -> hc_up [B, 4, 2048]
            let mut p_hc_src = args.hc_src_ptr;
            let mut p_nw_h = mtp.pre_fc_norm_hidden.device_ptr();
            let mut p_norm_h = self.scratch.hc_normed.device_ptr();
            // SAFETY: Kernel arguments match `grouped_gemma_rmsnorm_8192`.
            unsafe {
                let mut k_args: [*mut c_void; 5] = [
                    (&mut p_hc_src as *mut u64).cast(),
                    (&mut p_nw_h as *mut u64).cast(),
                    (&mut p_norm_h as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.grouped_gemma_rmsnorm_8192.launch(
                    (b as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }
            launch_dense(
                &ctx,
                &mtp.fc_hidden,
                self.scratch.hc_normed.device_ptr(),
                self.scratch.hc_up.device_ptr(),
                b_i32 * 4,
            )?;

            // 3. Broadcast-add `block_out [B, 2048]` + `hc_up [B, 4, 2048]` -> `hc_streams`.
            let mut p_fe = self.scratch.block_out.device_ptr();
            let mut p_fh = self.scratch.hc_up.device_ptr();
            let mut p_hc = self.scratch.hc_streams.device_ptr();
            // SAFETY: Kernel arguments match `mtp_broadcast_add_4x2048`.
            unsafe {
                let mut k_args: [*mut c_void; 4] = [
                    (&mut p_fe as *mut u64).cast(),
                    (&mut p_fh as *mut u64).cast(),
                    (&mut p_hc as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.mtp_broadcast_add_4x2048.launch(
                    (b as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }

            // 4. Run shipped `mtp.layers.0` (race-free mRoPE full-attn + 256 NVFP4 MoE + HC).
            dispatch_layer(&ctx, &mtp.layer0, &self.scratch, b_i32, args.kv_start_pos)?;

            // 5. Optional MTP final HC mixer + shared `lm_head`.
            match args.lm_head_mode {
                LmHeadMode::Skip => {}
                LmHeadMode::LastToken => {
                    launch_hc_mix(&ctx, &mtp.final_hc, &self.scratch, b_i32)?;
                    let last_x = self.scratch.x_in.device_ptr()
                        + ((b - 1) as u64) * (HIDDEN_SIZE as u64) * 4;
                    launch_dense(
                        &ctx,
                        &self.lm_head,
                        last_x,
                        self.scratch.logits.device_ptr(),
                        1,
                    )?;
                }
                LmHeadMode::AllTokens => {
                    launch_hc_mix(&ctx, &mtp.final_hc, &self.scratch, b_i32)?;
                    launch_dense(
                        &ctx,
                        &self.lm_head,
                        self.scratch.x_in.device_ptr(),
                        self.scratch.logits.device_ptr(),
                        b_i32,
                    )?;
                }
            }
            Ok(())
        }

        fn sync_and_read_logits(&mut self, rows: usize) -> Result<()> {
            self.backend.synchronize()?;
            let n_floats = rows * VOCAB_SIZE;
            self.scratch
                .logits
                .copy_to_host(f32_slice_as_bytes_mut(&mut self.host_logits[..n_floats]))
                .context("copy logits DtoH")?;
            Ok(())
        }

        /// Runs `sync_tokens` through MTP (updating MTP KV starting at `kv_start_pos`), then
        /// samples `num_drafts` speculative draft tokens + distributions.
        fn run_mtp_sync_and_draft(
            &mut self,
            req: &MtpDraftRequest<'_>,
            sampler: &mut TokenSampler,
        ) -> Result<(Vec<i32>, Vec<TokenDistribution>)> {
            let sync_b = req.sync_tokens.len();
            let pos_vec: Vec<i32> = (0..sync_b).map(|i| req.rope_start_pos + i as i32).collect();
            self.dispatch_mtp_batch(&MtpBatchArgs {
                hc_src_ptr: req.hc_src_ptr,
                next_tokens: req.sync_tokens,
                pos_t: &pos_vec,
                pos_h: &pos_vec,
                pos_w: &pos_vec,
                kv_start_pos: req.kv_start_pos,
                lm_head_mode: LmHeadMode::LastToken,
            })?;
            self.sync_and_read_logits(1)?;

            let mut draft_toks = Vec::with_capacity(req.num_drafts);
            let mut draft_dists = Vec::with_capacity(req.num_drafts);
            let mut gen_ext = req.generated_tokens.to_vec();

            let dist0 = sampler.build_distribution(
                &self.host_logits[..VOCAB_SIZE],
                req.sampling,
                &gen_ext,
            );
            let d0 = dist0.sample_with_u(sampler.next_f32());
            draft_toks.push(d0);
            draft_dists.push(dist0);
            gen_ext.push(d0);

            // Chain additional draft steps from MTP's own last hidden state (`hc_streams[sync_b - 1]`).
            let mut prev_hc_ptr =
                self.scratch.hc_streams.device_ptr() + ((sync_b - 1) * HC_STREAM_BYTES) as u64;
            for step in 1..req.num_drafts {
                let prev_tok = [*draft_toks.last().expect("at least 1 draft")];
                let step_kv = req.kv_start_pos + (sync_b as i32) + (step as i32) - 1;
                let step_rope = [req.rope_start_pos + (sync_b as i32) + (step as i32) - 1];
                self.dispatch_mtp_batch(&MtpBatchArgs {
                    hc_src_ptr: prev_hc_ptr,
                    next_tokens: &prev_tok,
                    pos_t: &step_rope,
                    pos_h: &step_rope,
                    pos_w: &step_rope,
                    kv_start_pos: step_kv,
                    lm_head_mode: LmHeadMode::AllTokens,
                })?;
                self.sync_and_read_logits(1)?;
                let dist = sampler.build_distribution(
                    &self.host_logits[..VOCAB_SIZE],
                    req.sampling,
                    &gen_ext,
                );
                let d = dist.sample_with_u(sampler.next_f32());
                draft_toks.push(d);
                draft_dists.push(dist);
                gen_ext.push(d);
                prev_hc_ptr = self.scratch.hc_streams.device_ptr();
            }

            Ok((draft_toks, draft_dists))
        }

        /// Runs chunked prefill followed by live token-by-token (or lossless MTP speculative)
        /// streaming decode. `on_token` is invoked immediately for each non-EOS token; returning
        /// `false` stops generation immediately.
        pub fn generate_stream<F>(
            &mut self,
            input: &GenerateInput,
            mut on_token: F,
        ) -> Result<GenerateSummary>
        where
            F: FnMut(i32) -> bool,
        {
            let prompt_len = input.prompt_tokens.len();
            if prompt_len == 0 {
                bail!("prompt_tokens must not be empty");
            }
            if input.pos_t.len() != prompt_len
                || input.pos_h.len() != prompt_len
                || input.pos_w.len() != prompt_len
            {
                bail!("mRoPE position vector lengths must match prompt_tokens length");
            }
            if prompt_len >= self.config.max_seq_len {
                bail!(
                    "prompt length {prompt_len} reaches or exceeds max_seq_len {}",
                    self.config.max_seq_len
                );
            }

            self.reset_request_state()?;
            let stream = self.backend.raw_stream();

            // 1. Encode images (if any) via ViT and build per-token multimodal slot map.
            let mut mm_embeds_ptr = 0u64;
            let mut mm_slots_all: Vec<i32> = Vec::new();
            if !input.images.is_empty() {
                let vit = self.vision.as_ref().ok_or_else(|| {
                    anyhow!(
                        "request contains {} image(s), but vision encoder is disabled",
                        input.images.len()
                    )
                })?;
                let expected_mm: usize = input.images.iter().map(|im| im.num_merged_tokens).sum();
                let mut mm_embeds = Vec::with_capacity(expected_mm * HIDDEN_SIZE);
                for img in &input.images {
                    let mut h: u64 = 0xcbf29ce484222325;
                    for &b in f32_slice_as_bytes(&img.patches_f32) {
                        h ^= u64::from(b);
                        h = h.wrapping_mul(0x100000001b3);
                    }
                    if let Some(pos) = self
                        .vision_cache
                        .iter()
                        .position(|e| e.hash == h && e.grid_thw == img.grid_thw)
                    {
                        if let Some(entry) = self.vision_cache.remove(pos) {
                            mm_embeds.extend_from_slice(&entry.embeds);
                            self.vision_cache.push_back(entry);
                        }
                    } else {
                        let enc = vit
                            .encode_images(&self.backend, std::slice::from_ref(img))
                            .context("encode multimodal image with VisionEncoderGpu")?;
                        mm_embeds.extend_from_slice(&enc);
                        if self.vision_cache.len() >= 32 {
                            self.vision_cache.pop_front();
                        }
                        self.vision_cache.push_back(VisionCacheEntry {
                            hash: h,
                            grid_thw: img.grid_thw,
                            embeds: enc,
                        });
                    }
                }
                if mm_embeds.len() != expected_mm * HIDDEN_SIZE {
                    bail!(
                        "vision encoder returned {} floats, expected {}",
                        mm_embeds.len(),
                        expected_mm * HIDDEN_SIZE
                    );
                }
                mm_embeds_ptr = self.scratch.upload_mm_embeds(
                    &self.backend,
                    &self.mem_ops,
                    stream,
                    &mm_embeds,
                )?;
                mm_slots_all.reserve(prompt_len);
                let mut cursor = 0i32;
                for &tok in &input.prompt_tokens {
                    if tok == IMAGE_PAD_ID {
                        mm_slots_all.push(cursor);
                        cursor += 1;
                    } else {
                        mm_slots_all.push(-1);
                    }
                }
                if cursor as usize != expected_mm {
                    bail!(
                        "prompt has {cursor} <|image_pad|> tokens, but vision encoder produced {expected_mm} tokens"
                    );
                }
            }

            // Compute next 1D text RoPE position strictly after all 3D mRoPE prompt positions.
            let max_mrope = input
                .pos_t
                .iter()
                .zip(&input.pos_h)
                .zip(&input.pos_w)
                .map(|((&t, &h), &w)| t.max(h).max(w))
                .max()
                .unwrap_or(-1);
            self.next_rope_pos = max_mrope + 1;

            let mtp_active = self.mtp.is_some() && self.config.mtp_steps > 0;
            let t_start = Instant::now();

            // 2. Chunked Prefill (`<= 256` tokens/chunk).
            let mut start = 0usize;
            while start < prompt_len {
                let end = (start + MAX_PREFILL_CHUNK).min(prompt_len);
                let b = end - start;
                let is_last = end == prompt_len;
                let chunk_mm_slots = if !mm_slots_all.is_empty()
                    && mm_slots_all[start..end].iter().any(|&s| s >= 0)
                {
                    Some(&mm_slots_all[start..end])
                } else {
                    None
                };

                self.dispatch_40_layers(&ForwardStep {
                    tokens: &input.prompt_tokens[start..end],
                    pos_t: &input.pos_t[start..end],
                    pos_h: &input.pos_h[start..end],
                    pos_w: &input.pos_w[start..end],
                    mm_embeds_ptr,
                    mm_slots: chunk_mm_slots,
                    engram_history: &input.prompt_tokens[..end],
                    engram_prefix_len: start,
                    start_pos: start as i32,
                    lm_head_mode: if is_last {
                        LmHeadMode::LastToken
                    } else {
                        LmHeadMode::Skip
                    },
                })?;

                // Sync shipped MTP KV cache during prefill so MTP starts decode 100% live!
                if mtp_active {
                    if is_last {
                        let last_hc_src = self.scratch.hc_streams.device_ptr()
                            + ((b - 1) * HC_STREAM_BYTES) as u64;
                        self.mem_ops.memcpy_dtod_async(
                            self.scratch.last_hc_streams.device_ptr(),
                            last_hc_src,
                            HC_STREAM_BYTES,
                            stream,
                        )?;
                        if b > 1 {
                            self.dispatch_mtp_batch(&MtpBatchArgs {
                                hc_src_ptr: self.scratch.hc_streams.device_ptr(),
                                next_tokens: &input.prompt_tokens[start + 1..end],
                                pos_t: &input.pos_t[start + 1..end],
                                pos_h: &input.pos_h[start + 1..end],
                                pos_w: &input.pos_w[start + 1..end],
                                kv_start_pos: start as i32,
                                lm_head_mode: LmHeadMode::Skip,
                            })?;
                        }
                    } else {
                        self.dispatch_mtp_batch(&MtpBatchArgs {
                            hc_src_ptr: self.scratch.hc_streams.device_ptr(),
                            next_tokens: &input.prompt_tokens[start + 1..end + 1],
                            pos_t: &input.pos_t[start + 1..end + 1],
                            pos_h: &input.pos_h[start + 1..end + 1],
                            pos_w: &input.pos_w[start + 1..end + 1],
                            kv_start_pos: start as i32,
                            lm_head_mode: LmHeadMode::Skip,
                        })?;
                    }
                }

                start = end;
            }

            self.cur_pos = prompt_len as i32;
            self.sync_and_read_logits(1)?;
            let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

            if input.max_tokens == 0 {
                if let Some(ref rt) = self.ssd_engram {
                    let _ = rt.trim_page_cache();
                }
                return Ok(GenerateSummary {
                    prompt_tokens: prompt_len,
                    completion_tokens: 0,
                    finish_reason: "length",
                    ttft_ms,
                    decode_ms: 0.0,
                    decode_tps: 0.0,
                    mtp_drafts: 0,
                    mtp_accepted: 0,
                });
            }

            let mut sampler = TokenSampler::new(input.sampling.seed);
            let mut generated_tokens: Vec<i32> = Vec::with_capacity(input.max_tokens.min(4096));
            let mut full_history: Vec<i32> = input.prompt_tokens.clone();

            let tok0 = sampler.sample(
                &self.host_logits[..VOCAB_SIZE],
                &input.sampling,
                &generated_tokens,
            );
            if tok0 == ENDOFTEXT_ID || tok0 == IM_END_ID {
                if let Some(ref rt) = self.ssd_engram {
                    let _ = rt.trim_page_cache();
                }
                return Ok(GenerateSummary {
                    prompt_tokens: prompt_len,
                    completion_tokens: 0,
                    finish_reason: "stop",
                    ttft_ms,
                    decode_ms: 0.0,
                    decode_tps: 0.0,
                    mtp_drafts: 0,
                    mtp_accepted: 0,
                });
            }

            generated_tokens.push(tok0);
            let mut finish_reason = "length";
            let mut stopped_early = !on_token(tok0);
            if stopped_early {
                finish_reason = "stop";
            }

            let t_decode = Instant::now();
            let mut mtp_drafts = 0usize;
            let mut mtp_accepted = 0usize;
            let mut tokens_since_trim = 0usize;

            if !stopped_early && generated_tokens.len() < input.max_tokens {
                if !mtp_active {
                    // Pure exact C=1 decode loop (~67 tok/s with zero speculation overhead).
                    let mut cur_tok = tok0;
                    while generated_tokens.len() < input.max_tokens
                        && (self.cur_pos as usize) < self.config.max_seq_len
                    {
                        full_history.push(cur_tok);
                        let pos_arr = [self.next_rope_pos];
                        let tok_arr = [cur_tok];
                        let prefix_len = full_history.len() - 1;
                        self.dispatch_40_layers(&ForwardStep {
                            tokens: &tok_arr,
                            pos_t: &pos_arr,
                            pos_h: &pos_arr,
                            pos_w: &pos_arr,
                            mm_embeds_ptr: 0,
                            mm_slots: None,
                            engram_history: &full_history,
                            engram_prefix_len: prefix_len,
                            start_pos: self.cur_pos,
                            lm_head_mode: LmHeadMode::AllTokens,
                        })?;
                        self.cur_pos += 1;
                        self.next_rope_pos += 1;
                        self.sync_and_read_logits(1)?;

                        let next_tok = sampler.sample(
                            &self.host_logits[..VOCAB_SIZE],
                            &input.sampling,
                            &generated_tokens,
                        );
                        if next_tok == ENDOFTEXT_ID || next_tok == IM_END_ID {
                            finish_reason = "stop";
                            break;
                        }
                        generated_tokens.push(next_tok);
                        if !on_token(next_tok) {
                            finish_reason = "stop";
                            break;
                        }
                        cur_tok = next_tok;

                        tokens_since_trim += 1;
                        if tokens_since_trim >= ENGRAM_TRIM_INTERVAL {
                            tokens_since_trim = 0;
                            if let Some(ref rt) = self.ssd_engram {
                                let _ = rt.trim_page_cache();
                            }
                        }
                    }
                } else {
                    // Lossless Shipped NVFP4 MTP Speculative Decode with exact GDN/PLE rollback.
                    let max_k = self.config.mtp_steps.clamp(1, 3);
                    let mut cur_tok = tok0;
                    let init_k = max_k
                        .min(input.max_tokens - generated_tokens.len())
                        .min(self.config.max_seq_len.saturating_sub(self.cur_pos as usize + 1));

                    let (mut draft_toks, mut draft_dists) = if init_k > 0 {
                        let sync_toks = [cur_tok];
                        self.run_mtp_sync_and_draft(
                            &MtpDraftRequest {
                                hc_src_ptr: self.scratch.last_hc_streams.device_ptr(),
                                sync_tokens: &sync_toks,
                                kv_start_pos: self.cur_pos - 1,
                                rope_start_pos: self.next_rope_pos,
                                num_drafts: init_k,
                                sampling: &input.sampling,
                                generated_tokens: &generated_tokens,
                            },
                            &mut sampler,
                        )?
                    } else {
                        (Vec::new(), Vec::new())
                    };

                    while generated_tokens.len() < input.max_tokens
                        && (self.cur_pos as usize) < self.config.max_seq_len
                    {
                        let remaining_budget = input.max_tokens - generated_tokens.len();
                        let remaining_seq =
                            self.config.max_seq_len.saturating_sub(self.cur_pos as usize);
                        let k = draft_toks
                            .len()
                            .min(remaining_budget)
                            .min(remaining_seq.saturating_sub(1));

                        if k == 0 {
                            // Final single-token boundary step (no room for extra speculative slot).
                            full_history.push(cur_tok);
                            let pos_arr = [self.next_rope_pos];
                            let tok_arr = [cur_tok];
                            let prefix_len = full_history.len() - 1;
                            self.dispatch_40_layers(&ForwardStep {
                                tokens: &tok_arr,
                                pos_t: &pos_arr,
                                pos_h: &pos_arr,
                                pos_w: &pos_arr,
                                mm_embeds_ptr: 0,
                                mm_slots: None,
                                engram_history: &full_history,
                                engram_prefix_len: prefix_len,
                                start_pos: self.cur_pos,
                                lm_head_mode: LmHeadMode::AllTokens,
                            })?;
                            self.cur_pos += 1;
                            self.next_rope_pos += 1;
                            self.sync_and_read_logits(1)?;
                            let next_tok = sampler.sample(
                                &self.host_logits[..VOCAB_SIZE],
                                &input.sampling,
                                &generated_tokens,
                            );
                            if next_tok == ENDOFTEXT_ID || next_tok == IM_END_ID {
                                finish_reason = "stop";
                            } else {
                                generated_tokens.push(next_tok);
                                if !on_token(next_tok) {
                                    finish_reason = "stop";
                                }
                            }
                            break;
                        }

                        // Snapshot all 30 GDN states + Layer-1 PLE state prior to verification.
                        if let Some(ref snap) = self.state_snapshot {
                            snap.save_from(
                                &self.mem_ops,
                                stream,
                                &self.layers,
                                self.ple_layer1.as_ref(),
                            )?;
                        }

                        let verify_b = k + 1;
                        let mut verify_tokens = Vec::with_capacity(verify_b);
                        verify_tokens.push(cur_tok);
                        verify_tokens.extend_from_slice(&draft_toks[..k]);
                        let verify_pos: Vec<i32> = (0..verify_b)
                            .map(|i| self.next_rope_pos + i as i32)
                            .collect();

                        // Small history window `[prev2, prev1, cur_tok, draft_0, ...]` for Engram.
                        let hist_tail_start = full_history.len().saturating_sub(2);
                        let engram_prefix_len = full_history.len() - hist_tail_start;
                        let mut engram_window = Vec::with_capacity(engram_prefix_len + verify_b);
                        engram_window.extend_from_slice(&full_history[hist_tail_start..]);
                        engram_window.extend_from_slice(&verify_tokens);

                        self.dispatch_40_layers(&ForwardStep {
                            tokens: &verify_tokens,
                            pos_t: &verify_pos,
                            pos_h: &verify_pos,
                            pos_w: &verify_pos,
                            mm_embeds_ptr: 0,
                            mm_slots: None,
                            engram_history: &engram_window,
                            engram_prefix_len,
                            start_pos: self.cur_pos,
                            lm_head_mode: LmHeadMode::AllTokens,
                        })?;

                        // Preserve verified Layer-39 HC streams before any rollback/MTP launch.
                        self.mem_ops.memcpy_dtod_async(
                            self.scratch.mtp_saved_hc.device_ptr(),
                            self.scratch.hc_streams.device_ptr(),
                            verify_b * HC_STREAM_BYTES,
                            stream,
                        )?;
                        self.sync_and_read_logits(verify_b)?;

                        // Exact lossless speculative verification (greedy & stochastic!).
                        let mut accepted = 0usize;
                        let mut rejected_corr: Option<i32> = None;
                        for j in 0..k {
                            mtp_drafts += 1;
                            let row = &self.host_logits[j * VOCAB_SIZE..(j + 1) * VOCAB_SIZE];
                            let target_dist = sampler.build_distribution(
                                row,
                                &input.sampling,
                                &generated_tokens,
                            );
                            let d_tok = draft_toks[j];
                            let p_t = target_dist.prob(d_tok);
                            let p_d = draft_dists[j].prob(d_tok);
                            let accept = if p_d <= 0.0 {
                                false
                            } else if p_t >= p_d {
                                true
                            } else {
                                sampler.next_f32() * p_d < p_t
                            };

                            if accept {
                                mtp_accepted += 1;
                                accepted += 1;
                                if d_tok == ENDOFTEXT_ID || d_tok == IM_END_ID {
                                    finish_reason = "stop";
                                    stopped_early = true;
                                    break;
                                }
                                generated_tokens.push(d_tok);
                                if !on_token(d_tok) {
                                    finish_reason = "stop";
                                    stopped_early = true;
                                    break;
                                }
                                if generated_tokens.len() >= input.max_tokens {
                                    finish_reason = "length";
                                    stopped_early = true;
                                    break;
                                }
                            } else {
                                let corr = target_dist.sample_residual(
                                    |id| draft_dists[j].prob(id),
                                    sampler.next_f32(),
                                );
                                rejected_corr = Some(corr);
                                break;
                            }
                        }

                        if stopped_early {
                            break;
                        }

                        let old_pos = self.cur_pos;
                        let old_rope = self.next_rope_pos;

                        if let Some(corr) = rejected_corr {
                            // Emit the exact corrected target token at rejection position `accepted`.
                            if corr == ENDOFTEXT_ID || corr == IM_END_ID {
                                finish_reason = "stop";
                                break;
                            }
                            generated_tokens.push(corr);
                            if !on_token(corr) {
                                finish_reason = "stop";
                                break;
                            }
                            if generated_tokens.len() >= input.max_tokens {
                                finish_reason = "length";
                                break;
                            }

                            // Exact rollback of GDN + PLE recurrent states to `old_pos`, then replay
                            // ONLY the accepted prefix `[cur_tok, draft_0..draft_{accepted-1}]`
                            // with `LmHeadMode::Skip` so recurrent states are 100% bit-exact!
                            if let Some(ref snap) = self.state_snapshot {
                                snap.restore_to(
                                    &self.mem_ops,
                                    stream,
                                    &self.layers,
                                    self.ple_layer1.as_ref(),
                                )?;
                            }
                            let adv = accepted + 1;
                            self.dispatch_40_layers(&ForwardStep {
                                tokens: &verify_tokens[..adv],
                                pos_t: &verify_pos[..adv],
                                pos_h: &verify_pos[..adv],
                                pos_w: &verify_pos[..adv],
                                mm_embeds_ptr: 0,
                                mm_slots: None,
                                engram_history: &engram_window[..engram_prefix_len + adv],
                                engram_prefix_len,
                                start_pos: old_pos,
                                lm_head_mode: LmHeadMode::Skip,
                            })?;
                            full_history.extend_from_slice(&verify_tokens[..adv]);
                            self.cur_pos = old_pos + adv as i32;
                            self.next_rope_pos = old_rope + adv as i32;
                            cur_tok = corr;

                            let next_k = max_k
                                .min(input.max_tokens - generated_tokens.len())
                                .min(
                                    self.config
                                        .max_seq_len
                                        .saturating_sub(self.cur_pos as usize + 1),
                                );
                            if next_k > 0 {
                                let mut sync_toks = Vec::with_capacity(adv);
                                sync_toks.extend_from_slice(&draft_toks[..accepted]);
                                sync_toks.push(corr);
                                let (nt, nd) = self.run_mtp_sync_and_draft(
                                    &MtpDraftRequest {
                                        hc_src_ptr: self.scratch.mtp_saved_hc.device_ptr(),
                                        sync_tokens: &sync_toks,
                                        kv_start_pos: old_pos,
                                        rope_start_pos: old_rope + 1,
                                        num_drafts: next_k,
                                        sampling: &input.sampling,
                                        generated_tokens: &generated_tokens,
                                    },
                                    &mut sampler,
                                )?;
                                draft_toks = nt;
                                draft_dists = nd;
                            } else {
                                draft_toks.clear();
                                draft_dists.clear();
                            }
                        } else {
                            // All `k` drafts accepted! Zero rollback needed; sample bonus token!
                            let bonus_row = &self.host_logits[k * VOCAB_SIZE..(k + 1) * VOCAB_SIZE];
                            let bonus =
                                sampler.sample(bonus_row, &input.sampling, &generated_tokens);
                            full_history.extend_from_slice(&verify_tokens);
                            self.cur_pos = old_pos + verify_b as i32;
                            self.next_rope_pos = old_rope + verify_b as i32;

                            if bonus == ENDOFTEXT_ID || bonus == IM_END_ID {
                                finish_reason = "stop";
                                break;
                            }
                            generated_tokens.push(bonus);
                            if !on_token(bonus) {
                                finish_reason = "stop";
                                break;
                            }
                            if generated_tokens.len() >= input.max_tokens {
                                finish_reason = "length";
                                break;
                            }
                            cur_tok = bonus;

                            let next_k = max_k
                                .min(input.max_tokens - generated_tokens.len())
                                .min(
                                    self.config
                                        .max_seq_len
                                        .saturating_sub(self.cur_pos as usize + 1),
                                );
                            if next_k > 0 {
                                let mut sync_toks = Vec::with_capacity(verify_b);
                                sync_toks.extend_from_slice(&draft_toks[..k]);
                                sync_toks.push(bonus);
                                let (nt, nd) = self.run_mtp_sync_and_draft(
                                    &MtpDraftRequest {
                                        hc_src_ptr: self.scratch.mtp_saved_hc.device_ptr(),
                                        sync_tokens: &sync_toks,
                                        kv_start_pos: old_pos,
                                        rope_start_pos: old_rope + 1,
                                        num_drafts: next_k,
                                        sampling: &input.sampling,
                                        generated_tokens: &generated_tokens,
                                    },
                                    &mut sampler,
                                )?;
                                draft_toks = nt;
                                draft_dists = nd;
                            } else {
                                draft_toks.clear();
                                draft_dists.clear();
                            }
                        }

                        tokens_since_trim += accepted + 1;
                        if tokens_since_trim >= ENGRAM_TRIM_INTERVAL {
                            tokens_since_trim = 0;
                            if let Some(ref rt) = self.ssd_engram {
                                let _ = rt.trim_page_cache();
                            }
                        }
                    }
                }
            }

            if let Some(ref rt) = self.ssd_engram {
                let _ = rt.trim_page_cache();
            }

            let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
            let completion_tokens = generated_tokens.len();
            let decode_toks = completion_tokens.saturating_sub(1);
            let decode_tps = if decode_ms > 0.0 && decode_toks > 0 {
                (decode_toks as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            };

            Ok(GenerateSummary {
                prompt_tokens: prompt_len,
                completion_tokens,
                finish_reason,
                ttft_ms,
                decode_ms,
                decode_tps,
                mtp_drafts,
                mtp_accepted,
            })
        }
    }
}
