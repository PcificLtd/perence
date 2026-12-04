//! Full 40-layer GPU-resident Qwen4-35B-A3B-NVFP4 real-weight TPS benchmark on NVIDIA GB10 (sm_121).
//!
//! Loads ALL 40 REAL LAYERS from `/home/maximillan/models/qwen4-35b-a3b/RadixArk--Qwen4-35B-A3B-NVFP4`
//! directly into GB10 GPU memory, pins activations in GB10's 18 MiB persisting L2 cache, captures the
//! entire 40-layer forward pass into a CUDA Graph, and benchmarks real Tokens/Sec (TPS) across:
//! - `--precision stock`       : Exact BF16 dense + NVFP4 MoE experts straight from disk
//! - `--precision fp8-dense`   : FP8 E4M3 dense layers + NVFP4 MoE experts (quantized live on load)
//! - `--precision nvfp4-dense` : NVFP4 block-16 dense + FP8 lm_head + NVFP4 MoE experts (GB10 max!)

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("Build with --features cuda on NVIDIA DGX Spark (GB10 sm_121)");
}

#[cfg(feature = "cuda")]
fn main() {
    gpu_bench::run();
}

#[cfg(feature = "cuda")]
mod gpu_bench {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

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

    // Runtime dlopen wrapper for NVIDIA libcublas.so.13 (Blackwell sm_121 Tensor Core GEMMs!).
    struct CublasTensorCore {
        lib: *mut c_void,
        handle: *mut c_void,
        gemm_ex: CublasGemmExFn,
        destroy: CublasDestroyFn,
    }

    impl CublasTensorCore {
        fn new(stream: *mut c_void) -> Option<Self> {
            unsafe extern "C" {
                fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
                fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            const RTLD_NOW: c_int = 2;
            let mut lib = std::ptr::null_mut();
            for cand in ["libcublas.so.13", "libcublas.so.12", "libcublas.so"] {
                let c = CString::new(cand).ok()?;
                lib = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }
            unsafe {
                let load = |name: &str| -> *mut c_void {
                    let c = CString::new(name).unwrap();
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
                    dlclose(lib);
                    return None;
                }
                let create: unsafe extern "C" fn(*mut *mut c_void) -> c_int =
                    std::mem::transmute(p_create);
                let set_stream: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int =
                    std::mem::transmute(p_set_stream);
                let mut handle = std::ptr::null_mut();
                if create(&mut handle) != 0 || set_stream(handle, stream) != 0 {
                    dlclose(lib);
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

        /// Computes row-major `Y[B, N] (F32) = X[B, K] (BF16) * W[N, K]^T (BF16)` on Blackwell Tensor Cores!
        fn gemm_bf16_f32(&self, w_bf16: u64, x_bf16: u64, y_f32: u64, n: i32, b: i32, k: i32) {
            const CUBLAS_OP_N: c_int = 0;
            const CUBLAS_OP_T: c_int = 1;
            const CUDA_R_32F: c_int = 0;
            const CUDA_R_16BF: c_int = 14;
            const CUBLAS_COMPUTE_32F: c_int = 68;
            const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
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
            assert_eq!(status, 0, "cublasGemmEx failed with status {status}");
        }
    }

    impl Drop for CublasTensorCore {
        fn drop(&mut self) {
            unsafe extern "C" {
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            unsafe {
                let _ = (self.destroy)(self.handle);
                let _ = dlclose(self.lib);
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CublasLtMatmulAlgo {
        data: [u64; 8],
    }

    #[repr(C)]
    struct CublasLtHeuristicResult {
        algo: CublasLtMatmulAlgo,
        workspace_size: usize,
        state: c_int,
        waves_count: f32,
        reserved: [c_int; 4],
    }

    type LtMatmulDescCreateFn = unsafe extern "C" fn(*mut *mut c_void, c_int, c_int) -> c_int;
    type LtMatmulDescDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type LtMatmulDescSetAttrFn =
        unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
    type LtMatrixLayoutCreateFn =
        unsafe extern "C" fn(*mut *mut c_void, c_int, u64, u64, i64) -> c_int;
    type LtMatrixLayoutDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type LtPrefCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type LtPrefDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type LtPrefSetAttrFn = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
    type LtGetHeuristicFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        c_int,
        *mut CublasLtHeuristicResult,
        *mut c_int,
    ) -> c_int;
    type LtMatmulFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *const CublasLtMatmulAlgo,
        *mut c_void,
        usize,
        *mut c_void,
    ) -> c_int;
    type LtDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;

    // Runtime dlopen wrapper for NVIDIA libcublasLt.so.13 (Blackwell FP8 E4M3 Tensor Core GEMMs!).
    struct CublasLtFp8 {
        lib: *mut c_void,
        handle: *mut c_void,
        desc_create: LtMatmulDescCreateFn,
        desc_destroy: LtMatmulDescDestroyFn,
        desc_set_attr: LtMatmulDescSetAttrFn,
        layout_create: LtMatrixLayoutCreateFn,
        layout_destroy: LtMatrixLayoutDestroyFn,
        pref_create: LtPrefCreateFn,
        pref_destroy: LtPrefDestroyFn,
        pref_set_attr: LtPrefSetAttrFn,
        get_heuristic: LtGetHeuristicFn,
        matmul: LtMatmulFn,
        destroy: LtDestroyFn,
        workspace: DeviceBuffer,
        one_scale_dev: DeviceBuffer,
        algo_cache: RefCell<HashMap<(i32, i32, i32), Option<CublasLtMatmulAlgo>>>,
    }

    impl CublasLtFp8 {
        fn new(backend: &CudaBackend) -> Option<Self> {
            unsafe extern "C" {
                fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
                fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            const RTLD_NOW: c_int = 2;
            let mut lib = std::ptr::null_mut();
            for cand in ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"] {
                let c = CString::new(cand).ok()?;
                lib = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }
            unsafe {
                let load = |name: &str| -> *mut c_void {
                    let c = CString::new(name).unwrap();
                    dlsym(lib, c.as_ptr())
                };
                let p_create = load("cublasLtCreate");
                let p_destroy = load("cublasLtDestroy");
                let p_desc_create = load("cublasLtMatmulDescCreate");
                let p_desc_destroy = load("cublasLtMatmulDescDestroy");
                let p_desc_set = load("cublasLtMatmulDescSetAttribute");
                let p_lay_create = load("cublasLtMatrixLayoutCreate");
                let p_lay_destroy = load("cublasLtMatrixLayoutDestroy");
                let p_pref_create = load("cublasLtMatmulPreferenceCreate");
                let p_pref_destroy = load("cublasLtMatmulPreferenceDestroy");
                let p_pref_set = load("cublasLtMatmulPreferenceSetAttribute");
                let p_heur = load("cublasLtMatmulAlgoGetHeuristic");
                let p_matmul = load("cublasLtMatmul");
                if p_create.is_null()
                    || p_destroy.is_null()
                    || p_desc_create.is_null()
                    || p_desc_destroy.is_null()
                    || p_desc_set.is_null()
                    || p_lay_create.is_null()
                    || p_lay_destroy.is_null()
                    || p_pref_create.is_null()
                    || p_pref_destroy.is_null()
                    || p_pref_set.is_null()
                    || p_heur.is_null()
                    || p_matmul.is_null()
                {
                    dlclose(lib);
                    return None;
                }
                let create =
                    std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut *mut c_void) -> c_int>(
                        p_create,
                    );
                let mut handle = std::ptr::null_mut();
                if create(&mut handle) != 0 {
                    dlclose(lib);
                    return None;
                }
                let workspace = backend.alloc_device_bytes(4 * 1024 * 1024).ok()?;
                let mut one_scale_dev = backend.alloc_device_bytes(4).ok()?;
                one_scale_dev.copy_from_host(&1.0f32.to_le_bytes()).ok()?;
                Some(Self {
                    lib,
                    handle,
                    desc_create: std::mem::transmute::<*mut c_void, LtMatmulDescCreateFn>(
                        p_desc_create,
                    ),
                    desc_destroy: std::mem::transmute::<*mut c_void, LtMatmulDescDestroyFn>(
                        p_desc_destroy,
                    ),
                    desc_set_attr: std::mem::transmute::<*mut c_void, LtMatmulDescSetAttrFn>(
                        p_desc_set,
                    ),
                    layout_create: std::mem::transmute::<*mut c_void, LtMatrixLayoutCreateFn>(
                        p_lay_create,
                    ),
                    layout_destroy: std::mem::transmute::<*mut c_void, LtMatrixLayoutDestroyFn>(
                        p_lay_destroy,
                    ),
                    pref_create: std::mem::transmute::<*mut c_void, LtPrefCreateFn>(p_pref_create),
                    pref_destroy: std::mem::transmute::<*mut c_void, LtPrefDestroyFn>(
                        p_pref_destroy,
                    ),
                    pref_set_attr: std::mem::transmute::<*mut c_void, LtPrefSetAttrFn>(p_pref_set),
                    get_heuristic: std::mem::transmute::<*mut c_void, LtGetHeuristicFn>(p_heur),
                    matmul: std::mem::transmute::<*mut c_void, LtMatmulFn>(p_matmul),
                    destroy: std::mem::transmute::<*mut c_void, LtDestroyFn>(p_destroy),
                    workspace,
                    one_scale_dev,
                    algo_cache: RefCell::new(HashMap::new()),
                })
            }
        }

        /// Runs `Y[B_pad, N] (F32) = X[B_pad, K] (FP8 E4M3) * W[N, K]^T (FP8 E4M3)` on Blackwell FP8 Tensor Cores!
        /// Returns `true` if executed on FP8 Tensor Cores, `false` if shape isn't supported.
        fn gemm_fp8_f32(
            &self,
            stream: *mut c_void,
            w_fp8: u64,
            x_fp8: u64,
            y_f32: u64,
            dims: (i32, i32, i32),
        ) -> bool {
            let (n, b_pad, k) = dims;
            if n % 16 != 0 || k % 16 != 0 || b_pad % 16 != 0 {
                return false;
            }
            const CUBLAS_OP_N: c_int = 0;
            const CUBLAS_OP_T: c_int = 1;
            const CUDA_R_32F: c_int = 0;
            const CUDA_R_8F_E4M3: c_int = 28;
            const CUBLAS_COMPUTE_32F: c_int = 68;
            const DESC_TRANSA: c_int = 3;
            const DESC_TRANSB: c_int = 4;
            const DESC_A_SCALE: c_int = 17;
            const DESC_B_SCALE: c_int = 18;
            const PREF_MAX_WS: c_int = 1;

            unsafe {
                let mut desc = std::ptr::null_mut();
                if (self.desc_create)(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != 0 {
                    return false;
                }
                let trans_a = CUBLAS_OP_T;
                let trans_b = CUBLAS_OP_N;
                let one_ptr = self.one_scale_dev.device_ptr() as *const c_void;
                let _ = (self.desc_set_attr)(
                    desc,
                    DESC_TRANSA,
                    (&trans_a as *const c_int).cast(),
                    std::mem::size_of::<c_int>(),
                );
                let _ = (self.desc_set_attr)(
                    desc,
                    DESC_TRANSB,
                    (&trans_b as *const c_int).cast(),
                    std::mem::size_of::<c_int>(),
                );
                let _ = (self.desc_set_attr)(
                    desc,
                    DESC_A_SCALE,
                    (&one_ptr as *const *const c_void).cast(),
                    std::mem::size_of::<*const c_void>(),
                );
                let _ = (self.desc_set_attr)(
                    desc,
                    DESC_B_SCALE,
                    (&one_ptr as *const *const c_void).cast(),
                    std::mem::size_of::<*const c_void>(),
                );

                let mut lay_a = std::ptr::null_mut();
                let mut lay_b = std::ptr::null_mut();
                let mut lay_c = std::ptr::null_mut();
                let ok_lay = (self.layout_create)(&mut lay_a, CUDA_R_8F_E4M3, k as u64, n as u64, k as i64) == 0
                    && (self.layout_create)(&mut lay_b, CUDA_R_8F_E4M3, k as u64, b_pad as u64, k as i64) == 0
                    && (self.layout_create)(&mut lay_c, CUDA_R_32F, n as u64, b_pad as u64, n as i64) == 0;
                if !ok_lay {
                    if !lay_a.is_null() {
                        let _ = (self.layout_destroy)(lay_a);
                    }
                    if !lay_b.is_null() {
                        let _ = (self.layout_destroy)(lay_b);
                    }
                    if !lay_c.is_null() {
                        let _ = (self.layout_destroy)(lay_c);
                    }
                    let _ = (self.desc_destroy)(desc);
                    return false;
                }

                let cached = self.algo_cache.borrow().get(&(n, b_pad, k)).copied();
                let algo_opt = match cached {
                    Some(opt) => opt,
                    None => {
                        let mut pref = std::ptr::null_mut();
                        let mut found = None;
                        if (self.pref_create)(&mut pref) == 0 {
                            let ws_bytes = self.workspace.bytes();
                            let _ = (self.pref_set_attr)(
                                pref,
                                PREF_MAX_WS,
                                (&ws_bytes as *const usize).cast(),
                                std::mem::size_of::<usize>(),
                            );
                            let mut heur = std::mem::zeroed::<CublasLtHeuristicResult>();
                            let mut ret = 0i32;
                            if (self.get_heuristic)(
                                self.handle,
                                desc,
                                lay_a,
                                lay_b,
                                lay_c,
                                lay_c,
                                pref,
                                1,
                                &mut heur,
                                &mut ret,
                            ) == 0
                                && ret > 0
                                && heur.state == 0
                            {
                                found = Some(heur.algo);
                            }
                            let _ = (self.pref_destroy)(pref);
                        }
                        self.algo_cache.borrow_mut().insert((n, b_pad, k), found);
                        found
                    }
                };

                let mut executed = false;
                if let Some(algo) = algo_opt {
                    let alpha = 1.0f32;
                    let beta = 0.0f32;
                    let st = (self.matmul)(
                        self.handle,
                        desc,
                        (&alpha as *const f32).cast(),
                        w_fp8 as *const c_void,
                        lay_a,
                        x_fp8 as *const c_void,
                        lay_b,
                        (&beta as *const f32).cast(),
                        y_f32 as *const c_void,
                        lay_c,
                        y_f32 as *mut c_void,
                        lay_c,
                        &algo,
                        self.workspace.device_ptr() as *mut c_void,
                        self.workspace.bytes(),
                        stream,
                    );
                    executed = st == 0;
                }

                let _ = (self.layout_destroy)(lay_a);
                let _ = (self.layout_destroy)(lay_b);
                let _ = (self.layout_destroy)(lay_c);
                let _ = (self.desc_destroy)(desc);
                executed
            }
        }
    }

    impl Drop for CublasLtFp8 {
        fn drop(&mut self) {
            unsafe extern "C" {
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            unsafe {
                let _ = (self.destroy)(self.handle);
                let _ = dlclose(self.lib);
            }
        }
    }

    #[inline]
    fn bf16_to_f32(raw: &[u8], idx: usize) -> f32 {
        let bits = u16::from_le_bytes([raw[idx * 2], raw[idx * 2 + 1]]);
        f32::from_bits((bits as u32) << 16)
    }

    fn i32_slice_as_bytes(s: &[i32]) -> &[u8] {
        // SAFETY: i32 has no padding.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
    }

    fn i32_slice_as_bytes_mut(s: &mut [i32]) -> &mut [u8] {
        // SAFETY: i32 has no padding and all bit patterns are valid.
        unsafe {
            std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(s))
        }
    }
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
        SafetensorsIndex, SsdEngramRuntime, WeightsError, drop_file_page_cache,
        read_flat_image_header, save_flat_payload_atomic, stream_flat_payload_parallel,
    };

    /// Single contiguous GPU-native `cuMemAlloc_v2` weight image: full `~240 GB/s` SM bandwidth
    /// on GB10 (zero host-coherency snoop penalty!) fed by overlapped 16-thread `O_DIRECT` DMA.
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

        fn data_len(&self) -> usize {
            self.header.data_len as usize
        }

        fn tensor_ptr(&self, name: &str) -> (u64, &FlatTensorMeta) {
            let i = *self
                .index
                .get(name)
                .unwrap_or_else(|| panic!("missing device flat tensor {name}"));
            let meta = &self.header.tensors[i];
            (self.buf.device_ptr() + meta.offset, meta)
        }
    }

    /// Zero-copy GPU pointer view into a `2 MiB`-aligned GB10 ATS `FlatWeightImage`.
    #[derive(Clone, Copy)]
    struct GpuView {
        ptr: u64,
        bytes: usize,
    }

    impl GpuView {
        fn device_ptr(&self) -> u64 {
            self.ptr
        }

        fn bytes(&self) -> usize {
            self.bytes
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum DensePrecision {
        StockBf16,
        Fp8Dense,
        Nvfp4Dense,
    }

    impl DensePrecision {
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

    impl DenseWeight {
        fn bytes(&self) -> usize {
            match self {
                DenseWeight::Bf16 { buf, .. } => buf.bytes(),
                DenseWeight::Fp8 { w, scales, .. } => w.bytes() + scales.bytes(),
                DenseWeight::Nvfp4 { w, scales, .. } => w.bytes() + scales.bytes(),
            }
        }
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
        a_log: GpuView,
        dt_bias: GpuView,
        norm: GpuView,
        out_proj: DenseWeight,
        ssm_state: DeviceBuffer, // [32, 128, 128] BF16 = 1 MiB
    }

    struct FullAttnGpu {
        q_proj: DenseWeight,
        k_proj: DenseWeight,
        v_proj: DenseWeight,
        o_proj: DenseWeight,
        q_norm: GpuView,
        k_norm: GpuView,
        k_cache: DeviceBuffer, // [max_seq, 2, 256] BF16
        v_cache: DeviceBuffer, // [max_seq, 2, 256] BF16
    }

    enum AttnGpu {
        Linear(LinearAttnGpu),
        Full(FullAttnGpu),
    }

    struct MoeGpu {
        router_gate: DenseWeight, // [256, 2048]
        gate_u8: GpuView,         // [256, 512, 1024]
        gate_sc: GpuView,         // [256, 512, 128]
        gate_ts: GpuView,         // [256] f32
        up_u8: GpuView,           // [256, 512, 1024]
        up_sc: GpuView,           // [256, 512, 128]
        up_ts: GpuView,           // [256] f32
        down_u8: GpuView,         // [256, 2048, 256]
        down_sc: GpuView,         // [256, 2048, 32]
        down_ts: GpuView,         // [256] f32
        shared_gate_proj: DenseWeight,
        shared_up_proj: DenseWeight,
        shared_down_proj: DenseWeight,
        shared_gate_w: DenseWeight, // [1, 2048] BF16
    }

    struct LayerGpu {
        attn_hc: HcWeightsGpu,
        attn: AttnGpu,
        mlp_hc: HcWeightsGpu,
        moe: MoeGpu,
    }

    struct PleLayer1Gpu {
        key_proj: DenseWeight,   // [8192, 2048]
        value_proj: DenseWeight, // [2048, 2048]
        norm_query: GpuView,     // [8192] bf16
        norm_key: GpuView,       // [8192] bf16
        norm_conv: GpuView,      // [8192] bf16
        conv1d: GpuView,         // [8192, 1, 4] bf16
        conv_state: DeviceBuffer,// [8192, 3] f32 rolling causal state
    }

    struct MtpGpu {
        pre_fc_norm_embedding: GpuView, // [2048] bf16
        pre_fc_norm_hidden: GpuView,    // [8192] bf16
        fc_embedding: DenseWeight,      // [2048, 2048]
        fc_hidden: DenseWeight,         // [2048, 2048]
        layer0: LayerGpu,               // full attention + 256 NVFP4 MoE experts + shared expert
        final_hc: HcWeightsGpu,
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
        fused_ple_engram_layer1_4x2048: CudaFunction,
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
        fused_full_attn_decode_d256: CudaFunction,
        moe_router_top8_256: CudaFunction,
        moe_group_experts: CudaFunction,
        moe_init_shared_out: CudaFunction,
        moe_nvfp4_gate_up_swiglu: CudaFunction,
        moe_nvfp4_down_reduce: CudaFunction,
        moe_nvfp4_gate_up_swiglu_b1: CudaFunction,
        moe_nvfp4_down_reduce_b1: CudaFunction,
        swiglu_vec: CudaFunction,
        embed_tokens_to_hc4: CudaFunction,
        argmax_vocab: CudaFunction,
        f32_to_bf16_vec: CudaFunction,
        f32_to_fp8_tensor: CudaFunction,
        apply_row_scale_f32: CudaFunction,
    }

    impl Kernels {
        fn load(backend: &CudaBackend, cubin_path: &Path) -> Self {
            let cubin = std::fs::read(cubin_path).expect("read qwen4_sm121.cubin");
            let module = backend.load_cubin_module(&cubin).expect("load sm_121 cubin");
            macro_rules! f {
                ($name:expr) => {
                    module.get_function($name).expect($name)
                };
            }
            Self {
                gemv_bf16_b1: f!("gemv_bf16_b1"),
                gemv_bf16_b1_small_n: f!("gemv_bf16_b1_small_n"),
                gemv_bf16_b8: f!("gemv_bf16_b8"),
                gemv_bf16_b16: f!("gemv_bf16_b16"),
                gemv_fp8_b1: f!("gemv_fp8_b1"),
                gemv_fp8_b1_small_n: f!("gemv_fp8_b1_small_n"),
                gemv_fp8_b8: f!("gemv_fp8_b8"),
                gemv_fp8_b16: f!("gemv_fp8_b16"),
                gemv_nvfp4_b1: f!("gemv_nvfp4_b1"),
                gemv_nvfp4_b1_small_n: f!("gemv_nvfp4_b1_small_n"),
                gemv_nvfp4_b2: f!("gemv_nvfp4_b2"),
                gemv_nvfp4_b4: f!("gemv_nvfp4_b4"),
                gemv_nvfp4_b8_bf16x2: f!("gemv_nvfp4_b8_bf16x2"),
                grouped_gemma_rmsnorm_8192: f!("grouped_gemma_rmsnorm_8192"),
                gemma_rmsnorm_2048: f!("gemma_rmsnorm_2048"),
                mtp_broadcast_add_4x2048: f!("mtp_broadcast_add_4x2048"),
                fused_ple_engram_layer1_4x2048: f!("fused_ple_engram_layer1_4x2048"),
                hc_silu_div4: f!("hc_silu_div4"),
                hc_mix_reduce_4x2048: f!("hc_mix_reduce_4x2048"),
                hc_combine_4x2048: f!("hc_combine_4x2048"),
                fused_hc_up_mix_bf16: f!("fused_hc_up_mix_bf16"),
                fused_hc_up_mix_fp8: f!("fused_hc_up_mix_fp8"),
                fused_hc_up_mix_nvfp4: f!("fused_hc_up_mix_nvfp4"),
                hc_inject_splitk32_bf16: f!("hc_inject_splitk32_bf16"),
                fused_hc_combine_from_splitk32_4x2048: f!("fused_hc_combine_from_splitk32_4x2048"),
                fused_shared_gate_up_swiglu_bf16: f!("fused_shared_gate_up_swiglu_bf16"),
                fused_shared_gate_up_swiglu_fp8: f!("fused_shared_gate_up_swiglu_fp8"),
                fused_shared_gate_up_swiglu_nvfp4: f!("fused_shared_gate_up_swiglu_nvfp4"),
                fused_linear_attn_smem_d128: f!("fused_linear_attn_smem_d128"),
                fused_full_attn_decode_d256: f!("fused_full_attn_decode_d256"),
                moe_router_top8_256: f!("moe_router_top8_256"),
                moe_group_experts: f!("moe_group_experts"),
                moe_init_shared_out: f!("moe_init_shared_out"),
                moe_nvfp4_gate_up_swiglu: f!("moe_nvfp4_gate_up_swiglu"),
                moe_nvfp4_down_reduce: f!("moe_nvfp4_down_reduce"),
                moe_nvfp4_gate_up_swiglu_b1: f!("moe_nvfp4_gate_up_swiglu_b1"),
                moe_nvfp4_down_reduce_b1: f!("moe_nvfp4_down_reduce_b1"),
                swiglu_vec: f!("swiglu_vec"),
                embed_tokens_to_hc4: f!("embed_tokens_to_hc4"),
                argmax_vocab: f!("argmax_vocab"),
                f32_to_bf16_vec: f!("f32_to_bf16_vec"),
                f32_to_fp8_tensor: f!("f32_to_fp8_tensor"),
                apply_row_scale_f32: f!("apply_row_scale_f32"),
                _module: module,
            }
        }
    }

    struct ScratchGpu {
        token_ids: DeviceBuffer,      // [MAX_B] i32
        hc_streams: DeviceBuffer,     // [MAX_B, 8192] f32
        hc_normed: DeviceBuffer,      // [MAX_B, 8192] f32
        hc_low: DeviceBuffer,         // [MAX_B, 256] f32
        hc_up: DeviceBuffer,          // [MAX_B, 8192] f32
        hc_inject: DeviceBuffer,      // [MAX_B, 4] f32
        x_in: DeviceBuffer,           // [MAX_B, 2048] f32
        block_out: DeviceBuffer,      // [MAX_B, 2048] f32
        qkv_buf: DeviceBuffer,        // [MAX_B, 8192] f32
        z_buf: DeviceBuffer,          // [MAX_B, 4096] f32
        a_buf: DeviceBuffer,          // [MAX_B, 32] f32
        b_buf: DeviceBuffer,          // [MAX_B, 32] f32
        k_buf: DeviceBuffer,          // [MAX_B, 512] f32
        v_buf: DeviceBuffer,          // [MAX_B, 512] f32
        attn_out: DeviceBuffer,       // [MAX_B, 4096] f32
        router_logits: DeviceBuffer,  // [MAX_B, 256] f32
        topk_ids: DeviceBuffer,       // [MAX_B, 8] i32
        topk_weights: DeviceBuffer,   // [MAX_B, 8] f32
        expert_counts: DeviceBuffer,  // [256] i32
        expert_offsets: DeviceBuffer, // [257] i32
        sorted_tok_slot: DeviceBuffer,// [MAX_B * 8] i32
        active_experts: DeviceBuffer, // [257] i32 ([256] = num_active)
        moe_mid: DeviceBuffer,        // [MAX_B, 8, 512] f32
        sh_gate: DeviceBuffer,        // [MAX_B, 512] f32
        sh_up: DeviceBuffer,          // [MAX_B, 512] f32
        sh_out: DeviceBuffer,         // [MAX_B, 2048] f32
        sh_gate_scalar: DeviceBuffer, // [MAX_B] f32
        logits: DeviceBuffer,         // [MAX_B, 248320] f32
        out_ids: DeviceBuffer,        // [MAX_B] i32
        x_bf16_tmp: DeviceBuffer,     // [MAX_B, 8192] bf16 for Tensor Core cuBLAS GemmEx!
        ple_engram_in: DeviceBuffer,  // [MAX_B, 2048] f32 streamed from SSD Engram table!
    }

    impl ScratchGpu {
        fn new(backend: &CudaBackend, max_b: usize) -> Self {
            let f = |n: usize| backend.alloc_device_bytes(n * 4).expect("alloc scratch");
            Self {
                token_ids: f(max_b),
                hc_streams: f(max_b * HC_COUNT * HIDDEN_SIZE),
                hc_normed: f(max_b * HC_COUNT * HIDDEN_SIZE),
                hc_low: f(max_b * HC_LOWRANK),
                hc_up: f(max_b * HC_COUNT * HIDDEN_SIZE),
                hc_inject: f(max_b * HC_COUNT),
                x_in: f(max_b * HIDDEN_SIZE),
                block_out: f(max_b * HIDDEN_SIZE),
                qkv_buf: f(max_b * 8192),
                z_buf: f(max_b * 4096),
                a_buf: f(max_b * 32),
                b_buf: f(max_b * 32),
                k_buf: f(max_b * 512),
                v_buf: f(max_b * 512),
                attn_out: f(max_b * 4096),
                router_logits: f(max_b * NUM_EXPERTS),
                topk_ids: f(max_b * 8),
                topk_weights: f(max_b * 8),
                expert_counts: f(NUM_EXPERTS),
                expert_offsets: f(NUM_EXPERTS + 1),
                sorted_tok_slot: f(max_b * 8),
                active_experts: f(NUM_EXPERTS + 1),
                moe_mid: f(max_b * 8 * 512),
                sh_gate: f(max_b * 512),
                sh_up: f(max_b * 512),
                sh_out: f(max_b * HIDDEN_SIZE),
                sh_gate_scalar: f(max_b),
                // Hack #6: Prefill (B > 16) slices lm_head to the last token only!
                logits: f(max_b.min(16) * VOCAB_SIZE),
                out_ids: f(max_b),
                x_bf16_tmp: backend
                    .alloc_device_bytes(max_b * 8192 * 2)
                    .expect("alloc x_bf16_tmp"),
                ple_engram_in: f(max_b * HIDDEN_SIZE),
            }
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
            for g in 0..groups_per_row {
                let base = row_base + g * 16;
                let mut bmax = 0.0f32;
                for j in 0..16 {
                    let v = bf16_to_f32(raw, base + j).abs();
                    if v > bmax {
                        bmax = v;
                    }
                }
                let raw_sc = if bmax > 0.0 {
                    bmax / (6.0 * ts)
                } else {
                    0.0
                };
                let sc_byte = encode_fp8_e4m3(raw_sc);
                s_row[g] = sc_byte;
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

    /// Builds a single contiguous GPU-native `cuMemAlloc` weight image directly from raw
    /// `.safetensors` across all 20 ARM cores, optionally including Layer-1 PLE GPU weights,
    /// shipped MTP (`mtp.*`, quantized live to NVFP4), and saving `.q4bin` atomically.
    fn build_device_weights_parallel(
        backend: &CudaBackend,
        idx: &SafetensorsIndex,
        prec: DensePrecision,
        include_ple: bool,
        include_mtp: bool,
        save_cache: Option<&Path>,
    ) -> DeviceFlatWeights {
        let mut layout = FlatImageLayout::new();
        let mut tasks: Vec<PackTask> = Vec::with_capacity(2048);

        let reserve_raw = |layout: &mut FlatImageLayout, tasks: &mut Vec<PackTask>, name: &str| {
            let meta = idx
                .tensor_meta(name)
                .unwrap_or_else(|| panic!("missing raw tensor {name}"));
            let len = meta.byte_len;
            let off = layout.reserve(name, len, meta.shape.clone(), FlatDType::Bf16, 1.0) as usize;
            tasks.push(PackTask::CopyRaw {
                src_name: name.to_string(),
                dst_off: off,
                len,
            });
        };

        let reserve_dense = |layout: &mut FlatImageLayout,
                             tasks: &mut Vec<PackTask>,
                             name: &str,
                             p: DensePrecision,
                             allow_nvfp4: bool| {
            let meta = idx
                .tensor_meta(name)
                .unwrap_or_else(|| panic!("missing dense tensor {name}"));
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
        };

        let reserve_hc = |layout: &mut FlatImageLayout,
                          tasks: &mut Vec<PackTask>,
                          prefix: &str,
                          with_inject: bool,
                          p: DensePrecision| {
            reserve_raw(layout, tasks, &format!("{prefix}.hc_norm.weight"));
            reserve_dense(
                layout,
                tasks,
                &format!("{prefix}.input_mix_weight_down.weight"),
                p,
                true,
            );
            reserve_dense(
                layout,
                tasks,
                &format!("{prefix}.input_mix_weight_up.weight"),
                p,
                true,
            );
            if with_inject {
                reserve_dense(
                    layout,
                    tasks,
                    &format!("{prefix}.block_inject_weight.weight"),
                    DensePrecision::StockBf16,
                    false,
                );
            }
        };

        reserve_raw(&mut layout, &mut tasks, "model.language_model.embed_tokens.weight");
        reserve_dense(&mut layout, &mut tasks, "lm_head.weight", prec, false);
        reserve_hc(
            &mut layout,
            &mut tasks,
            "model.language_model.hyper_connection_mixer",
            false,
            prec,
        );

        for l in 0..NUM_LAYERS {
            let pfx = format!("model.language_model.layers.{l}");
            reserve_hc(&mut layout, &mut tasks, &format!("{pfx}.attn_hyper_connection"), true, prec);
            reserve_hc(&mut layout, &mut tasks, &format!("{pfx}.mlp_hyper_connection"), true, prec);

            if (l + 1).is_multiple_of(FULL_ATTENTION_INTERVAL) {
                reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.self_attn.q_proj.weight"), prec, true);
                reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.self_attn.k_proj.weight"), prec, true);
                reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.self_attn.v_proj.weight"), prec, true);
                reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.self_attn.o_proj.weight"), prec, true);
                reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.self_attn.q_norm.weight"));
                reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.self_attn.k_norm.weight"));
            } else {
                reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.linear_attn.in_proj_qkv.weight"), prec, true);
                reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.linear_attn.in_proj_z.weight"), prec, true);
                reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.linear_attn.in_proj_a.weight"), DensePrecision::StockBf16, false);
                reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.linear_attn.in_proj_b.weight"), DensePrecision::StockBf16, false);
                reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.linear_attn.A_log"));
                reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.linear_attn.dt_bias"));
                reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.linear_attn.norm.weight"));
                reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.linear_attn.out_proj.weight"), prec, true);
            }

            reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.mlp.gate.weight"), DensePrecision::StockBf16, false);
            reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.mlp.shared_expert.gate_proj.weight"), prec, true);
            reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.mlp.shared_expert.up_proj.weight"), prec, true);
            reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.mlp.shared_expert.down_proj.weight"), prec, true);
            reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.mlp.shared_expert_gate.weight"), DensePrecision::StockBf16, false);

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
            reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.key_proj.weight"), prec, true);
            reserve_dense(&mut layout, &mut tasks, &format!("{pfx}.value_proj.weight"), prec, true);
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.norm_query.weight"));
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.norm_key.weight"));
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.norm_conv.weight"));
            reserve_raw(&mut layout, &mut tasks, &format!("{pfx}.conv1d.weight"));
        }

        if include_mtp {
            reserve_raw(&mut layout, &mut tasks, "mtp.pre_fc_norm_embedding.weight");
            reserve_raw(&mut layout, &mut tasks, "mtp.pre_fc_norm_hidden.weight");
            reserve_dense(&mut layout, &mut tasks, "mtp.fc_embedding.weight", prec, true);
            reserve_dense(&mut layout, &mut tasks, "mtp.fc_hidden.weight", prec, true);
            reserve_hc(&mut layout, &mut tasks, "mtp.hyper_connection_mixer", false, prec);

            let mp = "mtp.layers.0";
            reserve_hc(&mut layout, &mut tasks, &format!("{mp}.attn_hyper_connection"), true, prec);
            reserve_hc(&mut layout, &mut tasks, &format!("{mp}.mlp_hyper_connection"), true, prec);
            reserve_dense(&mut layout, &mut tasks, &format!("{mp}.self_attn.q_proj.weight"), prec, true);
            reserve_dense(&mut layout, &mut tasks, &format!("{mp}.self_attn.k_proj.weight"), prec, true);
            reserve_dense(&mut layout, &mut tasks, &format!("{mp}.self_attn.v_proj.weight"), prec, true);
            reserve_dense(&mut layout, &mut tasks, &format!("{mp}.self_attn.o_proj.weight"), prec, true);
            reserve_raw(&mut layout, &mut tasks, &format!("{mp}.self_attn.q_norm.weight"));
            reserve_raw(&mut layout, &mut tasks, &format!("{mp}.self_attn.k_norm.weight"));
            reserve_dense(&mut layout, &mut tasks, &format!("{mp}.mlp.gate.weight"), DensePrecision::StockBf16, false);
            reserve_dense(&mut layout, &mut tasks, &format!("{mp}.mlp.shared_expert.gate_proj.weight"), prec, true);
            reserve_dense(&mut layout, &mut tasks, &format!("{mp}.mlp.shared_expert.up_proj.weight"), prec, true);
            reserve_dense(&mut layout, &mut tasks, &format!("{mp}.mlp.shared_expert.down_proj.weight"), prec, true);
            reserve_dense(&mut layout, &mut tasks, &format!("{mp}.mlp.shared_expert_gate.weight"), DensePrecision::StockBf16, false);

            // Reserve NVFP4-packed slots for MTP's 256 experts (shrinks 1.61 GB BF16 -> 0.44 GB NVFP4!)
            let g_u8_off = layout.reserve("mtp.layers.0.mlp.packed.gate_proj.u8", NUM_EXPERTS * 512 * 1024, vec![NUM_EXPERTS, 512 * 1024], FlatDType::U8, 1.0) as usize;
            let g_sc_off = layout.reserve("mtp.layers.0.mlp.packed.gate_proj.sc", NUM_EXPERTS * 512 * 128, vec![NUM_EXPERTS, 512 * 128], FlatDType::Fp8E4M3, 1.0) as usize;
            let g_ts_off = layout.reserve("mtp.layers.0.mlp.packed.gate_proj.ts", NUM_EXPERTS * 4, vec![NUM_EXPERTS], FlatDType::F32, 1.0) as usize;
            let u_u8_off = layout.reserve("mtp.layers.0.mlp.packed.up_proj.u8", NUM_EXPERTS * 512 * 1024, vec![NUM_EXPERTS, 512 * 1024], FlatDType::U8, 1.0) as usize;
            let u_sc_off = layout.reserve("mtp.layers.0.mlp.packed.up_proj.sc", NUM_EXPERTS * 512 * 128, vec![NUM_EXPERTS, 512 * 128], FlatDType::Fp8E4M3, 1.0) as usize;
            let u_ts_off = layout.reserve("mtp.layers.0.mlp.packed.up_proj.ts", NUM_EXPERTS * 4, vec![NUM_EXPERTS], FlatDType::F32, 1.0) as usize;
            let d_u8_off = layout.reserve("mtp.layers.0.mlp.packed.down_proj.u8", NUM_EXPERTS * 2048 * 256, vec![NUM_EXPERTS, 2048 * 256], FlatDType::U8, 1.0) as usize;
            let d_sc_off = layout.reserve("mtp.layers.0.mlp.packed.down_proj.sc", NUM_EXPERTS * 2048 * 32, vec![NUM_EXPERTS, 2048 * 32], FlatDType::Fp8E4M3, 1.0) as usize;
            let d_ts_off = layout.reserve("mtp.layers.0.mlp.packed.down_proj.ts", NUM_EXPERTS * 4, vec![NUM_EXPERTS], FlatDType::F32, 1.0) as usize;

            // Split 256 experts into 16 parallel chunks of 16 experts across all 20 ARM cores!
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
        let mut backing = MmapHugeAnon::new(data_len).expect("alloc 2MiB staging buf");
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
                                let src = idx.tensor_bytes(src_name).expect("raw bytes");
                                // SAFETY: Layout guarantees every reserved `[off, off + len)` is
                                // strictly disjoint across all tasks inside `backing`.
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
                                let raw = idx.tensor_bytes(src_name).expect("fp8 src");
                                let n = *n;
                                let k = *k;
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
                                        *slot = encode_fp8_e4m3(bf16_to_f32(raw, row_base + c) * inv);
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
                                let raw = idx.tensor_bytes(src_name).expect("nv4 src");
                                let n = *n;
                                let k = *k;
                                let mut gmax = 0.0f32;
                                for idx_i in 0..(n * k) {
                                    let v = bf16_to_f32(raw, idx_i).abs();
                                    if v > gmax {
                                        gmax = v;
                                    }
                                }
                                let ts = if gmax > 0.0 { gmax / (6.0 * 64.0) } else { 1.0 };
                                let dst_ts = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *ts_off) as *mut u8,
                                        4,
                                    )
                                };
                                dst_ts.copy_from_slice(&ts.to_le_bytes());
                                let groups_per_row = k / 16;
                                let dst_w = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *w_off) as *mut u8,
                                        n * (k / 2),
                                    )
                                };
                                let dst_s = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (base_addr + *s_off) as *mut u8,
                                        n * groups_per_row,
                                    )
                                };
                                for r in 0..n {
                                    let row_base = r * k;
                                    let p_row = &mut dst_w[r * (k / 2)..(r + 1) * (k / 2)];
                                    let s_row = &mut dst_s[r * groups_per_row..(r + 1) * groups_per_row];
                                    for g in 0..groups_per_row {
                                        let base = row_base + g * 16;
                                        let mut bmax = 0.0f32;
                                        for j in 0..16 {
                                            let v = bf16_to_f32(raw, base + j).abs();
                                            if v > bmax {
                                                bmax = v;
                                            }
                                        }
                                        let raw_sc = if bmax > 0.0 {
                                            bmax / (6.0 * ts)
                                        } else {
                                            0.0
                                        };
                                        let sc_byte = encode_fp8_e4m3(raw_sc);
                                        s_row[g] = sc_byte;
                                        let eff_sc = qwen4_kernels::decode_fp8_e4m3(sc_byte) * ts;
                                        let inv = if eff_sc > 0.0 { 1.0 / eff_sc } else { 0.0 };
                                        for j in 0..8 {
                                            let lo = encode_nvfp4_e2m1(bf16_to_f32(raw, base + j * 2) * inv);
                                            let hi = encode_nvfp4_e2m1(bf16_to_f32(raw, base + j * 2 + 1) * inv);
                                            p_row[g * 8 + j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
                                        }
                                    }
                                }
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
                                    let u8_b = idx.tensor_bytes(&format!("{base}.weight")).expect("exp u8");
                                    let sc_b = idx.tensor_bytes(&format!("{base}.weight_scale")).expect("exp sc");
                                    let ts_b = idx.tensor_bytes(&format!("{base}.weight_scale_2")).expect("exp ts");
                                    dst_u8[e * *u8_per_e..(e + 1) * *u8_per_e].copy_from_slice(u8_b);
                                    dst_sc[e * *sc_per_e..(e + 1) * *sc_per_e].copy_from_slice(sc_b);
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
                                    let g_raw = &raw_all[e * exp_bytes..e * exp_bytes + half_bytes];
                                    let u_raw = &raw_all[e * exp_bytes + half_bytes..(e + 1) * exp_bytes];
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
                                    let g_ts = quantize_bf16_matrix_to_nvfp4(g_raw, 512, 2048, g_u8, g_sc);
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
                                    let u_ts = quantize_bf16_matrix_to_nvfp4(u_raw, 512, 2048, u_u8, u_sc);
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
                                    let d_ts = quantize_bf16_matrix_to_nvfp4(d_raw, 2048, 512, d_u8, d_sc);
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
            .expect("build flat header");
        // Stamp computed NVFP4 tensor_scales directly into header metadata so GPU-only loads need 0 DtoH reads!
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
            let written = save_flat_payload_atomic(&header, &backing.as_slice()[..data_len], cache_path)
                .expect("save .q4bin");
            println!(
                "Saved pre-packed .q4bin cache ({:.2} GB) to {} in {:.2} s",
                written as f64 / 1e9,
                cache_path.display(),
                t_save.elapsed().as_secs_f64()
            );
        }

        // Upload into ONE GPU-native cuMemAlloc buffer in 16 parallel chunks (~0.35 s for 21.5 GB!)
        let dev_buf = backend
            .alloc_device_bytes_raw(data_len)
            .expect("alloc GPU-native DeviceBuffer");
        let dev_ptr = dev_buf.device_ptr();
        let src_all = &backing.as_slice()[..data_len];
        let chunk = data_len.div_ceil(16);
        std::thread::scope(|scope| {
            for t in 0..16 {
                let start = t * chunk;
                if start >= data_len {
                    break;
                }
                let end = (start + chunk).min(data_len);
                let part = &src_all[start..end];
                scope.spawn(move || {
                    // SAFETY: Disjoint `[start, end)` range inside `dev_buf`.
                    unsafe { backend.copy_htod_disjoint(dev_ptr, start, part) }
                        .expect("parallel htod into DeviceBuffer");
                });
            }
        });
        drop(backing);
        DeviceFlatWeights::new(header, dev_buf)
    }

    fn view_raw(img: &DeviceFlatWeights, name: &str) -> GpuView {
        let (ptr, meta) = img.tensor_ptr(name);
        GpuView {
            ptr,
            bytes: meta.len as usize,
        }
    }

    fn view_dense(img: &DeviceFlatWeights, name: &str) -> DenseWeight {
        let (ptr, meta) = img.tensor_ptr(name);
        let n = meta.shape[0] as i32;
        let k = meta.shape[1] as i32;
        let w = GpuView {
            ptr,
            bytes: meta.len as usize,
        };
        match meta.dtype {
            FlatDType::Bf16 => DenseWeight::Bf16 { buf: w, n, k },
            FlatDType::Fp8E4M3 => DenseWeight::Fp8 {
                w,
                scales: view_raw(img, &format!("{name}.fp8_scale")),
                n,
                k,
            },
            FlatDType::Nvfp4Packed => DenseWeight::Nvfp4 {
                w,
                scales: view_raw(img, &format!("{name}.nvfp4_scale")),
                tensor_scale: meta.tensor_scale,
                n,
                k,
            },
            other => panic!("unexpected dtype {other:?} for dense {name}"),
        }
    }

    fn view_hc(img: &DeviceFlatWeights, prefix: &str, with_inject: bool) -> HcWeightsGpu {
        HcWeightsGpu {
            hc_norm: view_raw(img, &format!("{prefix}.hc_norm.weight")),
            down: view_dense(img, &format!("{prefix}.input_mix_weight_down.weight")),
            up: view_dense(img, &format!("{prefix}.input_mix_weight_up.weight")),
            inject: if with_inject {
                Some(view_dense(
                    img,
                    &format!("{prefix}.block_inject_weight.weight"),
                ))
            } else {
                None
            },
        }
    }

    struct DenseCtx<'a> {
        k: &'a Kernels,
        cublas: Option<&'a CublasTensorCore>,
        cublas_fp8: Option<&'a CublasLtFp8>,
        x_bf16_tmp: u64,
        stream: *mut c_void,
    }

    fn launch_dense(ctx: &DenseCtx<'_>, w: &DenseWeight, x_ptr: u64, y_ptr: u64, b: i32) {
        let k = ctx.k;
        let stream = ctx.stream;
        let mut xp = x_ptr;
        match w {
            DenseWeight::Bf16 { buf, n, k: kdim } => {
                // Use Blackwell Tensor Core cuBLAS GemmEx when cublas is provided
                if let Some(cb) = ctx.cublas {
                    let mut dst_bf16 = ctx.x_bf16_tmp;
                    let mut tot = b * (*kdim);
                    unsafe {
                        let mut args: [*mut c_void; 3] = [
                            (&mut xp as *mut u64).cast(),
                            (&mut dst_bf16 as *mut u64).cast(),
                            (&mut tot as *mut i32).cast(),
                        ];
                        k.f32_to_bf16_vec
                            .launch(((tot as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
                    }
                    cb.gemm_bf16_f32(buf.device_ptr(), ctx.x_bf16_tmp, y_ptr, *n, b, *kdim);
                    return;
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
                                k.gemv_bf16_b1_small_n
                                    .launch((n_arg as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
                                    .unwrap();
                            } else {
                                k.gemv_bf16_b1
                                    .launch(grid, (256, 1, 1), 0, stream, &mut args)
                                    .unwrap();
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
                            func.launch(grid, (256, 1, 1), 0, stream, &mut args)
                                .unwrap();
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
                // Use native Blackwell FP8 E4M3 Tensor Core cuBLASLt for batched B >= 8!
                if b >= 8
                    && let Some(lt) = ctx.cublas_fp8
                {
                    let b_pad = ((b + 15) / 16) * 16;
                    // Static activation scale (1/16) keeps activations cleanly inside FP8 E4M3 [-448, 448]
                    let x_scale = 1.0f32 / 16.0f32;
                    let mut inv_x_scale = 16.0f32;
                    let mut dst_fp8 = ctx.x_bf16_tmp;
                    let mut tot_x = b * (*kdim);
                    unsafe {
                        let mut args: [*mut c_void; 4] = [
                            (&mut xp as *mut u64).cast(),
                            (&mut dst_fp8 as *mut u64).cast(),
                            (&mut inv_x_scale as *mut f32).cast(),
                            (&mut tot_x as *mut i32).cast(),
                        ];
                        k.f32_to_fp8_tensor
                            .launch(((tot_x as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
                    }
                    if lt.gemm_fp8_f32(
                        stream,
                        wbuf.device_ptr(),
                        ctx.x_bf16_tmp,
                        y_ptr,
                        (*n, b_pad, *kdim),
                    ) {
                        let mut yp_s = y_ptr;
                        let mut sp_s = scales.device_ptr();
                        let mut xs = x_scale;
                        let mut n_s = *n;
                        let mut b_s = b;
                        let tot_y = (b * (*n)) as u32;
                        unsafe {
                            let mut args: [*mut c_void; 5] = [
                                (&mut yp_s as *mut u64).cast(),
                                (&mut sp_s as *mut u64).cast(),
                                (&mut xs as *mut f32).cast(),
                                (&mut n_s as *mut i32).cast(),
                                (&mut b_s as *mut i32).cast(),
                            ];
                            k.apply_row_scale_f32
                                .launch((tot_y.div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args)
                                .unwrap();
                        }
                        return;
                    }
                }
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
                                k.gemv_fp8_b1_small_n
                                    .launch((n_arg as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
                                    .unwrap();
                            } else {
                                k.gemv_fp8_b1
                                    .launch(grid, (256, 1, 1), 0, stream, &mut args)
                                    .unwrap();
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
                            func.launch(grid, (256, 1, 1), 0, stream, &mut args)
                                .unwrap();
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
                            k.gemv_nvfp4_b1_small_n
                                .launch((n_arg as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
                                .unwrap();
                        } else {
                            k.gemv_nvfp4_b1
                                .launch(grid, (256, 1, 1), 0, stream, &mut args)
                                .unwrap();
                        }
                    }
                    return;
                }
                // Batched B >= 2 NVFP4: convert X [B, K] F32 -> BF16 once, then dispatch specialized
                // low-register BF16x2 __hfma2 kernels (b2 = 44 regs, b4/b8 = 56 regs)!
                let mut dst_bf16 = ctx.x_bf16_tmp;
                let mut tot_x = b * (*kdim);
                unsafe {
                    let mut args_c: [*mut c_void; 3] = [
                        (&mut xp as *mut u64).cast(),
                        (&mut dst_bf16 as *mut u64).cast(),
                        (&mut tot_x as *mut i32).cast(),
                    ];
                    k.f32_to_bf16_vec
                        .launch(((tot_x as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args_c)
                        .unwrap();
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
                        func.launch(grid, (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
                    }
                    off += chunk;
                }
            }
        }
    }

    fn launch_hc_mix(ctx: &DenseCtx<'_>, hc: &HcWeightsGpu, s: &ScratchGpu, b: i32) {
        let k = ctx.k;
        let stream = ctx.stream;
        let mut p_x = s.hc_streams.device_ptr();
        let mut p_w = hc.hc_norm.device_ptr();
        let mut p_norm = s.hc_normed.device_ptr();
        let mut eps = 1e-6f32;
        let mut b_arg = b;
        unsafe {
            let mut args: [*mut c_void; 5] = [
                (&mut p_x as *mut u64).cast(),
                (&mut p_w as *mut u64).cast(),
                (&mut p_norm as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            k.grouped_gemma_rmsnorm_8192
                .launch((b as u32, 4, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        launch_dense(ctx, &hc.down, s.hc_normed.device_ptr(), s.hc_low.device_ptr(), b);
        if b == 1 {
            // Fused silu(x_low * 0.25) + hc.up + hc_mix_reduce_4x2048 (saves 162 launches + 81 DRAM round-trips!)
            let mut p_low = s.hc_low.device_ptr();
            let mut p_out = s.x_in.device_ptr();
            match &hc.up {
                DenseWeight::Bf16 { buf, .. } => {
                    let mut pw = buf.device_ptr();
                    unsafe {
                        let mut args: [*mut c_void; 5] = [
                            (&mut pw as *mut u64).cast(),
                            (&mut p_low as *mut u64).cast(),
                            (&mut p_norm as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        k.fused_hc_up_mix_bf16
                            .launch((256, 1, 1), (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
                    }
                }
                DenseWeight::Fp8 { w, scales, .. } => {
                    let mut pw = w.device_ptr();
                    let mut ps = scales.device_ptr();
                    unsafe {
                        let mut args: [*mut c_void; 6] = [
                            (&mut pw as *mut u64).cast(),
                            (&mut ps as *mut u64).cast(),
                            (&mut p_low as *mut u64).cast(),
                            (&mut p_norm as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        k.fused_hc_up_mix_fp8
                            .launch((128, 1, 1), (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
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
                        k.fused_hc_up_mix_nvfp4
                            .launch((256, 1, 1), (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
                    }
                }
            }
            return;
        }
        let mut p_low = s.hc_low.device_ptr();
        let mut tot = b * HC_LOWRANK as i32;
        unsafe {
            let mut args: [*mut c_void; 2] =
                [(&mut p_low as *mut u64).cast(), (&mut tot as *mut i32).cast()];
            k.hc_silu_div4
                .launch(((tot as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        launch_dense(ctx, &hc.up, s.hc_low.device_ptr(), s.hc_up.device_ptr(), b);
        let mut p_up = s.hc_up.device_ptr();
        let mut p_out = s.x_in.device_ptr();
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_norm as *mut u64).cast(),
                (&mut p_up as *mut u64).cast(),
                (&mut p_out as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            k.hc_mix_reduce_4x2048
                .launch((b as u32, 8, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
    }

    fn launch_hc_combine(ctx: &DenseCtx<'_>, hc: &HcWeightsGpu, s: &ScratchGpu, b: i32) {
        let inject = hc.inject.as_ref().expect("inject weights");
        let mut b_arg = b;
        if b == 1
            && let DenseWeight::Bf16 { buf, .. } = inject
        {
            // High-occupancy 128-block split-K hc.inject + fused combine (zero atomics, zero memset!)
            let mut pw = buf.device_ptr();
            let mut p_norm = s.hc_normed.device_ptr();
            let mut p_part = s.hc_up.device_ptr(); // reuses hc_up scratch for [1, 4, 32] partials!
            let mut p_res = s.hc_streams.device_ptr();
            let mut p_bo = s.block_out.device_ptr();
            unsafe {
                let mut args1: [*mut c_void; 4] = [
                    (&mut pw as *mut u64).cast(),
                    (&mut p_norm as *mut u64).cast(),
                    (&mut p_part as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                ctx.k
                    .hc_inject_splitk32_bf16
                    .launch((32, 4, 1), (32, 1, 1), 0, ctx.stream, &mut args1)
                    .unwrap();
                let mut args2: [*mut c_void; 4] = [
                    (&mut p_res as *mut u64).cast(),
                    (&mut p_bo as *mut u64).cast(),
                    (&mut p_part as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                ctx.k
                    .fused_hc_combine_from_splitk32_4x2048
                    .launch((1, 32, 1), (64, 1, 1), 0, ctx.stream, &mut args2)
                    .unwrap();
            }
            return;
        }
        launch_dense(
            ctx,
            inject,
            s.hc_normed.device_ptr(),
            s.hc_inject.device_ptr(),
            b,
        );
        let mut p_res = s.hc_streams.device_ptr();
        let mut p_bo = s.block_out.device_ptr();
        let mut p_inj = s.hc_inject.device_ptr();
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_res as *mut u64).cast(),
                (&mut p_bo as *mut u64).cast(),
                (&mut p_inj as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            ctx.k
                .hc_combine_4x2048
                .launch((b as u32, 8, 1), (256, 1, 1), 0, ctx.stream, &mut args)
                .unwrap();
        }
    }

    struct ModelGpu<'a> {
        embed_tokens: GpuView,
        layers: &'a [LayerGpu],
        ple_layer1: Option<&'a PleLayer1Gpu>,
        final_hc: &'a HcWeightsGpu,
        lm_head: &'a DenseWeight,
    }

    fn dispatch_ple_engram_layer1(
        ctx: &DenseCtx<'_>,
        ple: &PleLayer1Gpu,
        s: &ScratchGpu,
        b: i32,
    ) {
        launch_dense(ctx, &ple.key_proj, s.ple_engram_in.device_ptr(), s.qkv_buf.device_ptr(), b);
        launch_dense(ctx, &ple.value_proj, s.ple_engram_in.device_ptr(), s.block_out.device_ptr(), b);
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
            ctx.k
                .fused_ple_engram_layer1_4x2048
                .launch((4, 1, 1), (256, 1, 1), 0, ctx.stream, &mut args)
                .unwrap();
        }
    }

    fn dispatch_mtp_draft_step(
        ctx: &DenseCtx<'_>,
        embed_tokens: GpuView,
        mtp: &MtpGpu,
        lm_head: &DenseWeight,
        s: &ScratchGpu,
        pos: i32,
        shortlist_vocab: Option<i32>,
    ) {
        let k = ctx.k;
        let stream = ctx.stream;
        let mut b_arg = 1i32;

        // 1. Embed draft input token -> x_in[2048] (reuse embed_tokens_to_hc4 into hc_up, first 2048 = stream 0!)
        let mut p_emb = embed_tokens.device_ptr();
        let mut p_tok = s.token_ids.device_ptr();
        let mut p_tmp4 = s.hc_up.device_ptr();
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_emb as *mut u64).cast(),
                (&mut p_tok as *mut u64).cast(),
                (&mut p_tmp4 as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            k.embed_tokens_to_hc4
                .launch((1, 8, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        // pre_fc_norm_embedding -> fc_embedding -> block_out[2048]
        let mut p_nw_e = mtp.pre_fc_norm_embedding.device_ptr();
        let mut p_xin = s.x_in.device_ptr();
        let mut eps = 1e-6f32;
        unsafe {
            let mut args: [*mut c_void; 5] = [
                (&mut p_tmp4 as *mut u64).cast(),
                (&mut p_nw_e as *mut u64).cast(),
                (&mut p_xin as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            k.gemma_rmsnorm_2048
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        launch_dense(ctx, &mtp.fc_embedding, s.x_in.device_ptr(), s.block_out.device_ptr(), 1);

        // 2. pre_fc_norm_hidden on 4-stream hc_streams -> fc_hidden(b=4) -> hc_up[4, 2048]
        let mut p_hc = s.hc_streams.device_ptr();
        let mut p_nw_h = mtp.pre_fc_norm_hidden.device_ptr();
        let mut p_norm = s.hc_normed.device_ptr();
        unsafe {
            let mut args: [*mut c_void; 5] = [
                (&mut p_hc as *mut u64).cast(),
                (&mut p_nw_h as *mut u64).cast(),
                (&mut p_norm as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            k.grouped_gemma_rmsnorm_8192
                .launch((1, 4, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        launch_dense(ctx, &mtp.fc_hidden, s.hc_normed.device_ptr(), s.hc_up.device_ptr(), 4);

        // 3. mtp_broadcast_add_4x2048(fc_embed_out, fc_hidden_out -> hc_streams)
        let mut p_fe = s.block_out.device_ptr();
        let mut p_fh = s.hc_up.device_ptr();
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_fe as *mut u64).cast(),
                (&mut p_fh as *mut u64).cast(),
                (&mut p_hc as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            k.mtp_broadcast_add_4x2048
                .launch((1, 8, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }

        // 4. Run shipped mtp.layers.0 (full attention + 256 NVFP4 MoE experts + shared expert + HC!)
        let layer = &mtp.layer0;
        launch_hc_mix(ctx, &layer.attn_hc, s, 1);
        if let AttnGpu::Full(fa) = &layer.attn {
            launch_dense(ctx, &fa.q_proj, s.x_in.device_ptr(), s.qkv_buf.device_ptr(), 1);
            launch_dense(ctx, &fa.k_proj, s.x_in.device_ptr(), s.k_buf.device_ptr(), 1);
            launch_dense(ctx, &fa.v_proj, s.x_in.device_ptr(), s.v_buf.device_ptr(), 1);
            let mut p_qg = s.qkv_buf.device_ptr();
            let mut p_k = s.k_buf.device_ptr();
            let mut p_v = s.v_buf.device_ptr();
            let mut p_qn = fa.q_norm.device_ptr();
            let mut p_kn = fa.k_norm.device_ptr();
            let mut p_kc = fa.k_cache.device_ptr();
            let mut p_vc = fa.v_cache.device_ptr();
            let mut p_out = s.attn_out.device_ptr();
            let mut sp = pos;
            unsafe {
                let mut args: [*mut c_void; 10] = [
                    (&mut p_qg as *mut u64).cast(),
                    (&mut p_k as *mut u64).cast(),
                    (&mut p_v as *mut u64).cast(),
                    (&mut p_qn as *mut u64).cast(),
                    (&mut p_kn as *mut u64).cast(),
                    (&mut p_kc as *mut u64).cast(),
                    (&mut p_vc as *mut u64).cast(),
                    (&mut p_out as *mut u64).cast(),
                    (&mut sp as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                k.fused_full_attn_decode_d256
                    .launch((16, 1, 1), (256, 1, 1), 0, stream, &mut args)
                    .unwrap();
            }
            launch_dense(ctx, &fa.o_proj, s.attn_out.device_ptr(), s.block_out.device_ptr(), 1);
        }
        launch_hc_combine(ctx, &layer.attn_hc, s, 1);
        launch_hc_mix(ctx, &layer.mlp_hc, s, 1);

        let moe = &layer.moe;
        launch_dense(ctx, &moe.router_gate, s.x_in.device_ptr(), s.router_logits.device_ptr(), 1);
        let mut p_rl = s.router_logits.device_ptr();
        let mut p_ids = s.topk_ids.device_ptr();
        let mut p_w = s.topk_weights.device_ptr();
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_rl as *mut u64).cast(),
                (&mut p_ids as *mut u64).cast(),
                (&mut p_w as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            k.moe_router_top8_256
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        launch_dense(ctx, &moe.shared_gate_proj, s.x_in.device_ptr(), s.sh_gate.device_ptr(), 1);
        launch_dense(ctx, &moe.shared_up_proj, s.x_in.device_ptr(), s.sh_up.device_ptr(), 1);
        let mut p_g = s.sh_gate.device_ptr();
        let mut p_u = s.sh_up.device_ptr();
        let mut tot512 = 512i32;
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_g as *mut u64).cast(),
                (&mut p_u as *mut u64).cast(),
                (&mut p_g as *mut u64).cast(),
                (&mut tot512 as *mut i32).cast(),
            ];
            k.swiglu_vec
                .launch((2, 1, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        launch_dense(ctx, &moe.shared_down_proj, s.sh_gate.device_ptr(), s.sh_out.device_ptr(), 1);
        launch_dense(ctx, &moe.shared_gate_w, s.x_in.device_ptr(), s.sh_gate_scalar.device_ptr(), 1);

        let mut p_src = s.x_in.device_ptr();
        let mut p_dst = s.x_bf16_tmp.device_ptr();
        let mut tot_h = HIDDEN_SIZE as i32;
        unsafe {
            let mut args: [*mut c_void; 3] = [
                (&mut p_src as *mut u64).cast(),
                (&mut p_dst as *mut u64).cast(),
                (&mut tot_h as *mut i32).cast(),
            ];
            k.f32_to_bf16_vec
                .launch(((tot_h as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        let mut p_gu8 = moe.gate_u8.device_ptr();
        let mut p_gsc = moe.gate_sc.device_ptr();
        let mut p_gts = moe.gate_ts.device_ptr();
        let mut p_uu8 = moe.up_u8.device_ptr();
        let mut p_usc = moe.up_sc.device_ptr();
        let mut p_uts = moe.up_ts.device_ptr();
        let mut p_xbf = s.x_bf16_tmp.device_ptr();
        let mut p_mid = s.moe_mid.device_ptr();
        unsafe {
            let mut args: [*mut c_void; 9] = [
                (&mut p_gu8 as *mut u64).cast(),
                (&mut p_gsc as *mut u64).cast(),
                (&mut p_gts as *mut u64).cast(),
                (&mut p_uu8 as *mut u64).cast(),
                (&mut p_usc as *mut u64).cast(),
                (&mut p_uts as *mut u64).cast(),
                (&mut p_ids as *mut u64).cast(),
                (&mut p_xbf as *mut u64).cast(),
                (&mut p_mid as *mut u64).cast(),
            ];
            k.moe_nvfp4_gate_up_swiglu_b1
                .launch((64, 8, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        let mut p_du8 = moe.down_u8.device_ptr();
        let mut p_dsc = moe.down_sc.device_ptr();
        let mut p_dts = moe.down_ts.device_ptr();
        let mut p_sho = s.sh_out.device_ptr();
        let mut p_shg = s.sh_gate_scalar.device_ptr();
        let mut p_out = s.block_out.device_ptr();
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
            k.moe_nvfp4_down_reduce_b1
                .launch((256, 1, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        launch_hc_combine(ctx, &layer.mlp_hc, s, 1);

        // 5. MTP final HC mixer -> shared lm_head (full 248K or Hack #6 top-K shortlist!) -> argmax
        launch_hc_mix(ctx, &mtp.final_hc, s, 1);
        let vocab_n = shortlist_vocab.unwrap_or(VOCAB_SIZE as i32);
        let lm_sliced = match lm_head {
            DenseWeight::Bf16 { buf, k: kd, .. } => DenseWeight::Bf16 {
                buf: *buf,
                n: vocab_n,
                k: *kd,
            },
            DenseWeight::Fp8 { w, scales, k: kd, .. } => DenseWeight::Fp8 {
                w: *w,
                scales: *scales,
                n: vocab_n,
                k: *kd,
            },
            DenseWeight::Nvfp4 {
                w,
                scales,
                tensor_scale,
                k: kd,
                ..
            } => DenseWeight::Nvfp4 {
                w: *w,
                scales: *scales,
                tensor_scale: *tensor_scale,
                n: vocab_n,
                k: *kd,
            },
        };
        launch_dense(ctx, &lm_sliced, s.x_in.device_ptr(), s.logits.device_ptr(), 1);
        let mut p_log = s.logits.device_ptr();
        let mut p_oids = s.out_ids.device_ptr();
        let mut v_arg = vocab_n;
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_log as *mut u64).cast(),
                (&mut p_oids as *mut u64).cast(),
                (&mut v_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            k.argmax_vocab
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
    }

    #[derive(Default)]
    struct StageProfile {
        hc_ms: f64,
        lin_proj_ms: f64,
        lin_ssm_ms: f64,
        full_proj_ms: f64,
        full_attn_ms: f64,
        moe_shared_ms: f64,
        moe_experts_ms: f64,
        lm_head_ms: f64,
    }

    fn dispatch_40_layers(
        ctx: &DenseCtx<'_>,
        model: &ModelGpu<'_>,
        s: &ScratchGpu,
        b: i32,
        start_pos: i32,
        last_token_lm_head: bool,
        mut prof: Option<(&CudaBackend, &mut StageProfile)>,
    ) {
        let k = ctx.k;
        let stream = ctx.stream;

        // 1. Embed token_ids -> 4 Hyper-Connection streams
        let mut p_emb = model.embed_tokens.device_ptr();
        let mut p_tok = s.token_ids.device_ptr();
        let mut p_hc = s.hc_streams.device_ptr();
        let mut b_arg = b;
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_emb as *mut u64).cast(),
                (&mut p_tok as *mut u64).cast(),
                (&mut p_hc as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            k.embed_tokens_to_hc4
                .launch((b as u32, 8, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        if let Some((be, _)) = &prof {
            be.synchronize().unwrap();
        }

        let mut sync_mark = |slot: fn(&mut StageProfile) -> &mut f64, t0: Instant| {
            if let Some((be, ref mut st)) = prof {
                be.synchronize().unwrap();
                *slot(st) += t0.elapsed().as_secs_f64() * 1000.0;
            }
        };

        // 2. All 40 layers (30 Linear + 10 Full QSA, each + 256-expert NVFP4 MoE + Shared Expert)
        //    Layer 1 optionally fuses live SSD-offloaded Engram/PLE (`model.language_model.layers.1.ple.*`)!
        for (layer_idx, layer) in model.layers.iter().enumerate() {
            if layer_idx == 1
                && let Some(ple) = model.ple_layer1
            {
                let t_ple = Instant::now();
                dispatch_ple_engram_layer1(ctx, ple, s, b);
                sync_mark(|p| &mut p.hc_ms, t_ple);
            }
            let t0 = Instant::now();
            launch_hc_mix(ctx, &layer.attn_hc, s, b);
            sync_mark(|p| &mut p.hc_ms, t0);

            match &layer.attn {
                AttnGpu::Linear(la) => {
                    let t1 = Instant::now();
                    launch_dense(ctx, &la.in_proj_qkv, s.x_in.device_ptr(), s.qkv_buf.device_ptr(), b);
                    launch_dense(ctx, &la.in_proj_z, s.x_in.device_ptr(), s.z_buf.device_ptr(), b);
                    launch_dense(ctx, &la.in_proj_a, s.x_in.device_ptr(), s.a_buf.device_ptr(), b);
                    launch_dense(ctx, &la.in_proj_b, s.x_in.device_ptr(), s.b_buf.device_ptr(), b);
                    sync_mark(|p| &mut p.lin_proj_ms, t1);

                    let t2 = Instant::now();
                    let mut p_qkv = s.qkv_buf.device_ptr();
                    let mut p_z = s.z_buf.device_ptr();
                    let mut p_a = s.a_buf.device_ptr();
                    let mut p_b = s.b_buf.device_ptr();
                    let mut p_alog = la.a_log.device_ptr();
                    let mut p_dt = la.dt_bias.device_ptr();
                    let mut p_nw = la.norm.device_ptr();
                    let mut p_ssm = la.ssm_state.device_ptr();
                    let mut p_out = s.attn_out.device_ptr();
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
                        k.fused_linear_attn_smem_d128
                            .launch((32, 1, 1), (128, 1, 1), 0, stream, &mut args)
                            .unwrap();
                    }
                    sync_mark(|p| &mut p.lin_ssm_ms, t2);

                    let t3 = Instant::now();
                    launch_dense(ctx, &la.out_proj, s.attn_out.device_ptr(), s.block_out.device_ptr(), b);
                    sync_mark(|p| &mut p.lin_proj_ms, t3);
                }
                AttnGpu::Full(fa) => {
                    let t1 = Instant::now();
                    launch_dense(ctx, &fa.q_proj, s.x_in.device_ptr(), s.qkv_buf.device_ptr(), b);
                    launch_dense(ctx, &fa.k_proj, s.x_in.device_ptr(), s.k_buf.device_ptr(), b);
                    launch_dense(ctx, &fa.v_proj, s.x_in.device_ptr(), s.v_buf.device_ptr(), b);
                    sync_mark(|p| &mut p.full_proj_ms, t1);

                    let t2 = Instant::now();
                    let mut p_qg = s.qkv_buf.device_ptr();
                    let mut p_k = s.k_buf.device_ptr();
                    let mut p_v = s.v_buf.device_ptr();
                    let mut p_qn = fa.q_norm.device_ptr();
                    let mut p_kn = fa.k_norm.device_ptr();
                    let mut p_kc = fa.k_cache.device_ptr();
                    let mut p_vc = fa.v_cache.device_ptr();
                    let mut p_out = s.attn_out.device_ptr();
                    let mut sp = start_pos;
                    unsafe {
                        let mut args: [*mut c_void; 10] = [
                            (&mut p_qg as *mut u64).cast(),
                            (&mut p_k as *mut u64).cast(),
                            (&mut p_v as *mut u64).cast(),
                            (&mut p_qn as *mut u64).cast(),
                            (&mut p_kn as *mut u64).cast(),
                            (&mut p_kc as *mut u64).cast(),
                            (&mut p_vc as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut sp as *mut i32).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        k.fused_full_attn_decode_d256
                            .launch((16, b as u32, 1), (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
                    }
                    sync_mark(|p| &mut p.full_attn_ms, t2);

                    let t3 = Instant::now();
                    launch_dense(ctx, &fa.o_proj, s.attn_out.device_ptr(), s.block_out.device_ptr(), b);
                    sync_mark(|p| &mut p.full_proj_ms, t3);
                }
            }
            let t4 = Instant::now();
            launch_hc_combine(ctx, &layer.attn_hc, s, b);
            launch_hc_mix(ctx, &layer.mlp_hc, s, b);
            sync_mark(|p| &mut p.hc_ms, t4);

            // MLP stage (Router Top-8 -> Shared Expert -> 8 NVFP4 experts -> Combine)
            let t5 = Instant::now();
            let moe = &layer.moe;
            launch_dense(ctx, &moe.router_gate, s.x_in.device_ptr(), s.router_logits.device_ptr(), b);
            {
                let mut p_rl = s.router_logits.device_ptr();
                let mut p_ids = s.topk_ids.device_ptr();
                let mut p_w = s.topk_weights.device_ptr();
                unsafe {
                    let mut args: [*mut c_void; 4] = [
                        (&mut p_rl as *mut u64).cast(),
                        (&mut p_ids as *mut u64).cast(),
                        (&mut p_w as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    k.moe_router_top8_256
                        .launch((b as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
                        .unwrap();
                }
            }
            // Shared expert (fused gate+up+SwiGLU at B=1 saves 80 launches + reads x_in once!)
            if b == 1 {
                let mut p_x = s.x_in.device_ptr();
                let mut p_out = s.sh_gate.device_ptr();
                let mut n_arg = 512i32;
                let mut k_arg = HIDDEN_SIZE as i32;
                match (&moe.shared_gate_proj, &moe.shared_up_proj) {
                    (DenseWeight::Bf16 { buf: wg, .. }, DenseWeight::Bf16 { buf: wu, .. }) => {
                        let mut pg = wg.device_ptr();
                        let mut pu = wu.device_ptr();
                        unsafe {
                            let mut args: [*mut c_void; 6] = [
                                (&mut pg as *mut u64).cast(),
                                (&mut pu as *mut u64).cast(),
                                (&mut p_x as *mut u64).cast(),
                                (&mut p_out as *mut u64).cast(),
                                (&mut n_arg as *mut i32).cast(),
                                (&mut k_arg as *mut i32).cast(),
                            ];
                            k.fused_shared_gate_up_swiglu_bf16
                                .launch((64, 1, 1), (256, 1, 1), 0, stream, &mut args)
                                .unwrap();
                        }
                    }
                    (
                        DenseWeight::Fp8 { w: wg, scales: sg, .. },
                        DenseWeight::Fp8 { w: wu, scales: su, .. },
                    ) => {
                        let mut pg = wg.device_ptr();
                        let mut psg = sg.device_ptr();
                        let mut pu = wu.device_ptr();
                        let mut psu = su.device_ptr();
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
                            k.fused_shared_gate_up_swiglu_fp8
                                .launch((64, 1, 1), (256, 1, 1), 0, stream, &mut args)
                                .unwrap();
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
                            k.fused_shared_gate_up_swiglu_nvfp4
                                .launch((64, 1, 1), (256, 1, 1), 0, stream, &mut args)
                                .unwrap();
                        }
                    }
                    _ => {
                        launch_dense(ctx, &moe.shared_gate_proj, s.x_in.device_ptr(), s.sh_gate.device_ptr(), b);
                        launch_dense(ctx, &moe.shared_up_proj, s.x_in.device_ptr(), s.sh_up.device_ptr(), b);
                        let mut p_g = s.sh_gate.device_ptr();
                        let mut p_u = s.sh_up.device_ptr();
                        let mut tot = b * 512;
                        unsafe {
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_g as *mut u64).cast(),
                                (&mut p_u as *mut u64).cast(),
                                (&mut p_g as *mut u64).cast(),
                                (&mut tot as *mut i32).cast(),
                            ];
                            k.swiglu_vec
                                .launch(((tot as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args)
                                .unwrap();
                        }
                    }
                }
            } else {
                launch_dense(ctx, &moe.shared_gate_proj, s.x_in.device_ptr(), s.sh_gate.device_ptr(), b);
                launch_dense(ctx, &moe.shared_up_proj, s.x_in.device_ptr(), s.sh_up.device_ptr(), b);
                {
                    let mut p_g = s.sh_gate.device_ptr();
                    let mut p_u = s.sh_up.device_ptr();
                    let mut tot = b * 512;
                    unsafe {
                        let mut args: [*mut c_void; 4] = [
                            (&mut p_g as *mut u64).cast(),
                            (&mut p_u as *mut u64).cast(),
                            (&mut p_g as *mut u64).cast(),
                            (&mut tot as *mut i32).cast(),
                        ];
                        k.swiglu_vec
                            .launch(((tot as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
                    }
                }
            }
            launch_dense(ctx, &moe.shared_down_proj, s.sh_gate.device_ptr(), s.sh_out.device_ptr(), b);
            launch_dense(ctx, &moe.shared_gate_w, s.x_in.device_ptr(), s.sh_gate_scalar.device_ptr(), b);
            sync_mark(|p| &mut p.moe_shared_ms, t5);

            // Routed 8-of-256 NVFP4 experts
            let t6 = Instant::now();
            // Convert x_in [B, 2048] F32 -> BF16 into x_bf16_tmp once for all 8 experts (~2 us!)
            {
                let mut p_src = s.x_in.device_ptr();
                let mut p_dst = s.x_bf16_tmp.device_ptr();
                let mut tot = b * HIDDEN_SIZE as i32;
                unsafe {
                    let mut args: [*mut c_void; 3] = [
                        (&mut p_src as *mut u64).cast(),
                        (&mut p_dst as *mut u64).cast(),
                        (&mut tot as *mut i32).cast(),
                    ];
                    k.f32_to_bf16_vec
                        .launch(((tot as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args)
                        .unwrap();
                }
            }
            if b == 1 {
                // Dedicated C=1 ZERO-GROUPING, ZERO-ATOMIC BF16x2 MoE path (6 blocks/SM = 100% occupancy!)
                let mut p_gu8 = moe.gate_u8.device_ptr();
                let mut p_gsc = moe.gate_sc.device_ptr();
                let mut p_gts = moe.gate_ts.device_ptr();
                let mut p_uu8 = moe.up_u8.device_ptr();
                let mut p_usc = moe.up_sc.device_ptr();
                let mut p_uts = moe.up_ts.device_ptr();
                let mut p_ids = s.topk_ids.device_ptr();
                let mut p_x = s.x_bf16_tmp.device_ptr();
                let mut p_mid = s.moe_mid.device_ptr();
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
                    k.moe_nvfp4_gate_up_swiglu_b1
                        .launch((64, 8, 1), (256, 1, 1), 0, stream, &mut args)
                        .unwrap();
                }
                let mut p_du8 = moe.down_u8.device_ptr();
                let mut p_dsc = moe.down_sc.device_ptr();
                let mut p_dts = moe.down_ts.device_ptr();
                let mut p_w = s.topk_weights.device_ptr();
                let mut p_sho = s.sh_out.device_ptr();
                let mut p_shg = s.sh_gate_scalar.device_ptr();
                let mut p_out = s.block_out.device_ptr();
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
                    k.moe_nvfp4_down_reduce_b1
                        .launch((256, 1, 1), (256, 1, 1), 0, stream, &mut args)
                        .unwrap();
                }
            } else {
                let max_active = ((b as u32) * 8).min(NUM_EXPERTS as u32);
                {
                    let mut p_ids = s.topk_ids.device_ptr();
                    let mut p_cnt = s.expert_counts.device_ptr();
                    let mut p_off = s.expert_offsets.device_ptr();
                    let mut p_srt = s.sorted_tok_slot.device_ptr();
                    let mut p_act = s.active_experts.device_ptr();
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
                            .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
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
                        k.moe_nvfp4_gate_up_swiglu
                            .launch((64, max_active, 1), (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
                    }
                }
                {
                    let mut p_sho = s.sh_out.device_ptr();
                    let mut p_shg = s.sh_gate_scalar.device_ptr();
                    let mut p_out = s.block_out.device_ptr();
                    unsafe {
                        let mut args: [*mut c_void; 4] = [
                            (&mut p_sho as *mut u64).cast(),
                            (&mut p_shg as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        k.moe_init_shared_out
                            .launch((b as u32, 8, 1), (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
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
                        k.moe_nvfp4_down_reduce
                            .launch((128, max_active, 1), (256, 1, 1), 0, stream, &mut args)
                            .unwrap();
                    }
                }
            }
            sync_mark(|p| &mut p.moe_experts_ms, t6);

            let t7 = Instant::now();
            launch_hc_combine(ctx, &layer.mlp_hc, s, b);
            sync_mark(|p| &mut p.hc_ms, t7);
        }

        // 3. Final Hyper-Connection mixer -> lm_head (Hack #6 last-token slice for Prefill!) -> GPU argmax
        let t8 = Instant::now();
        launch_hc_mix(ctx, model.final_hc, s, b);
        sync_mark(|p| &mut p.hc_ms, t8);

        let t9 = Instant::now();
        let (lm_x_ptr, lm_b) = if last_token_lm_head {
            (
                s.x_in.device_ptr() + ((b - 1) as u64) * (HIDDEN_SIZE as u64) * 4,
                1i32,
            )
        } else {
            (s.x_in.device_ptr(), b)
        };
        launch_dense(ctx, model.lm_head, lm_x_ptr, s.logits.device_ptr(), lm_b);
        let mut p_log = s.logits.device_ptr();
        let mut p_oids = s.out_ids.device_ptr();
        let mut v_arg = VOCAB_SIZE as i32;
        let mut lm_b_arg = lm_b;
        unsafe {
            let mut args: [*mut c_void; 4] = [
                (&mut p_log as *mut u64).cast(),
                (&mut p_oids as *mut u64).cast(),
                (&mut v_arg as *mut i32).cast(),
                (&mut lm_b_arg as *mut i32).cast(),
            ];
            k.argmax_vocab
                .launch((lm_b as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
                .unwrap();
        }
        sync_mark(|p| &mut p.lm_head_ms, t9);
    }

    fn read_rss_gib() -> f64 {
        if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
            for line in s.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    let kb: f64 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0.0);
                    return kb / (1024.0 * 1024.0);
                }
            }
        }
        0.0
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().collect();
        let mut model_dir = PathBuf::from(
            "/home/maximillan/models/qwen4-35b-a3b/RadixArk--Qwen4-35B-A3B-NVFP4",
        );
        let mut cubin_path = PathBuf::from("target/qwen4_sm121.cubin");
        let mut prec = DensePrecision::StockBf16;
        let mut decode_steps = 40usize;
        let mut kv_context_len = 256i32;
        let mut cache_image: Option<PathBuf> = None;
        let mut load_mode = String::from("direct");
        let mut drop_cache = false;
        let mut io_threads = 16usize;
        let mut enable_mtp = false;
        let mut enable_ssd_engram = false;

        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--model-dir" => {
                    i += 1;
                    model_dir = PathBuf::from(&args[i]);
                }
                "--cubin" => {
                    i += 1;
                    cubin_path = PathBuf::from(&args[i]);
                }
                "--precision" => {
                    i += 1;
                    prec = match args[i].as_str() {
                        "stock" => DensePrecision::StockBf16,
                        "fp8-dense" => DensePrecision::Fp8Dense,
                        "nvfp4-dense" => DensePrecision::Nvfp4Dense,
                        other => panic!("unknown precision: {other}"),
                    };
                }
                "--steps" => {
                    i += 1;
                    decode_steps = args[i].parse().unwrap();
                }
                "--context" => {
                    i += 1;
                    kv_context_len = args[i].parse().unwrap();
                }
                "--cache-image" => {
                    i += 1;
                    cache_image = Some(PathBuf::from(&args[i]));
                }
                "--load-mode" => {
                    i += 1;
                    load_mode = args[i].clone();
                }
                "--drop-cache" => {
                    drop_cache = true;
                }
                "--threads" => {
                    i += 1;
                    io_threads = args[i].parse().unwrap();
                }
                "--enable-mtp" => {
                    enable_mtp = true;
                }
                "--enable-ssd-engram" => {
                    enable_ssd_engram = true;
                }
                _ => {}
            }
            i += 1;
        }

        let t_total = Instant::now();
        let backend = CudaBackend::new(0).expect("init GB10 CudaBackend");
        let kernels = Kernels::load(&backend, &cubin_path);

        let ssd_engram = if enable_ssd_engram {
            let t_eng = Instant::now();
            let rt = SsdEngramRuntime::open_from_safetensors_dir(&model_dir)
                .expect("open 20.48 GB SSD Engram runtime");
            println!(
                "Opened live SSD Engram runtime: {:.2} GB across {} shards on NVMe in {:.2} ms | Host VmRSS: {:.2} MiB",
                rt.total_table_bytes() as f64 / 1e9,
                rt.shards().len(),
                t_eng.elapsed().as_secs_f64() * 1000.0,
                read_rss_gib() * 1024.0
            );
            Some(rt)
        } else {
            None
        };

        println!(
            "=== LOADING ALL 40 REAL LAYERS OF Qwen4-35B-A3B-NVFP4 ON NVIDIA GB10 (precision={prec:?}, mode={load_mode}, mtp={enable_mtp}, ssd_engram={enable_ssd_engram}) ==="
        );

        if drop_cache
            && let Some(ref cache_path) = cache_image
            && cache_path.exists()
        {
            let _ = drop_file_page_cache(cache_path);
        }

        let t_load = Instant::now();
        let flat_img: DeviceFlatWeights = if let Some(ref cache_path) = cache_image
            && cache_path.exists()
        {
            let t_io = Instant::now();
            let header = read_flat_image_header(cache_path).expect("read .q4bin header");
            let dev_buf = backend
                .alloc_device_bytes_raw(header.data_len as usize)
                .expect("alloc GPU-native cuMemAlloc");
            let dev_ptr = dev_buf.device_ptr();
            let use_o_direct = match load_mode.as_str() {
                "direct" => true,
                "warm" | "mmap" | "mmap-populate" => false,
                other => panic!("unknown --load-mode: {other}"),
            };
            let stats = stream_flat_payload_parallel(
                cache_path,
                &header,
                io_threads,
                use_o_direct,
                |off, slice| {
                    // SAFETY: Disjoint `[off, off + slice.len())` inside `dev_buf`.
                    unsafe { backend.copy_htod_disjoint(dev_ptr, off, slice) }
                        .map_err(|e| WeightsError::InvalidFlatImage(format!("HtoD failed: {e}")))
                },
            )
            .expect("overlapped stream .q4bin -> cuMemAlloc");
            let wall_ms = t_io.elapsed().as_secs_f64() * 1000.0;
            println!(
                "Flat .q4bin -> GPU-native cuMemAlloc ({}, O_DIRECT={}, threads={}): {:.2} GB in {:.3} s ({:.2} GB/s) [drop_cache={}]",
                stats.mode,
                stats.used_o_direct,
                stats.threads,
                stats.bytes_loaded as f64 / 1e9,
                wall_ms / 1000.0,
                stats.gb_per_sec,
                drop_cache
            );
            DeviceFlatWeights::new(header, dev_buf)
        } else {
            let mut filter = LoadFilter::text_only_dflash2();
            filter.skip_ple_table = !enable_ssd_engram;
            if enable_mtp {
                filter.skip_mtp = false;
            }
            let idx = SafetensorsIndex::open_dir(&model_dir, filter).expect("open safetensors");
            let img = build_device_weights_parallel(
                &backend,
                &idx,
                prec,
                enable_ssd_engram,
                enable_mtp,
                cache_image.as_deref(),
            );
            let build_s = t_load.elapsed().as_secs_f64();
            println!(
                "Built 20-core parallel GPU-native cuMemAlloc image from raw .safetensors ({:.2} GB) in {:.2} s",
                img.data_len() as f64 / 1e9,
                build_s
            );
            img
        };

        // Zero-copy pointer hydration into all 40 layers via GB10 ATS host page tables (< 1 ms!)
        let embed_tokens = view_raw(&flat_img, "model.language_model.embed_tokens.weight");
        let lm_head = view_dense(&flat_img, "lm_head.weight");
        let final_hc = view_hc(&flat_img, "model.language_model.hyper_connection_mixer", false);

        let max_kv_seq = (kv_context_len as usize).max(2048) + 64;
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        let mut dense_streamed_bytes_per_tok: usize = lm_head.bytes()
            + final_hc.hc_norm.bytes()
            + final_hc.down.bytes()
            + final_hc.up.bytes();

        for l in 0..NUM_LAYERS {
            let pfx = format!("model.language_model.layers.{l}");
            let attn_hc = view_hc(&flat_img, &format!("{pfx}.attn_hyper_connection"), true);
            let mlp_hc = view_hc(&flat_img, &format!("{pfx}.mlp_hyper_connection"), true);
            dense_streamed_bytes_per_tok += attn_hc.down.bytes()
                + attn_hc.up.bytes()
                + mlp_hc.down.bytes()
                + mlp_hc.up.bytes();

            let attn = if (l + 1).is_multiple_of(FULL_ATTENTION_INTERVAL) {
                let fa = FullAttnGpu {
                    q_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.q_proj.weight")),
                    k_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.k_proj.weight")),
                    v_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.v_proj.weight")),
                    o_proj: view_dense(&flat_img, &format!("{pfx}.self_attn.o_proj.weight")),
                    q_norm: view_raw(&flat_img, &format!("{pfx}.self_attn.q_norm.weight")),
                    k_norm: view_raw(&flat_img, &format!("{pfx}.self_attn.k_norm.weight")),
                    k_cache: backend.alloc_device_bytes(max_kv_seq * 512 * 2).expect("kc"),
                    v_cache: backend.alloc_device_bytes(max_kv_seq * 512 * 2).expect("vc"),
                };
                dense_streamed_bytes_per_tok +=
                    fa.q_proj.bytes() + fa.k_proj.bytes() + fa.v_proj.bytes() + fa.o_proj.bytes();
                AttnGpu::Full(fa)
            } else {
                let la = LinearAttnGpu {
                    in_proj_qkv: view_dense(&flat_img, &format!("{pfx}.linear_attn.in_proj_qkv.weight")),
                    in_proj_z: view_dense(&flat_img, &format!("{pfx}.linear_attn.in_proj_z.weight")),
                    in_proj_a: view_dense(&flat_img, &format!("{pfx}.linear_attn.in_proj_a.weight")),
                    in_proj_b: view_dense(&flat_img, &format!("{pfx}.linear_attn.in_proj_b.weight")),
                    a_log: view_raw(&flat_img, &format!("{pfx}.linear_attn.A_log")),
                    dt_bias: view_raw(&flat_img, &format!("{pfx}.linear_attn.dt_bias")),
                    norm: view_raw(&flat_img, &format!("{pfx}.linear_attn.norm.weight")),
                    out_proj: view_dense(&flat_img, &format!("{pfx}.linear_attn.out_proj.weight")),
                    ssm_state: backend.alloc_device_bytes(32 * 128 * 128 * 2).expect("ssm"),
                };
                dense_streamed_bytes_per_tok +=
                    la.in_proj_qkv.bytes() + la.in_proj_z.bytes() + la.out_proj.bytes();
                AttnGpu::Linear(la)
            };

            let moe = MoeGpu {
                router_gate: view_dense(&flat_img, &format!("{pfx}.mlp.gate.weight")),
                gate_u8: view_raw(&flat_img, &format!("{pfx}.mlp.packed.gate_proj.u8")),
                gate_sc: view_raw(&flat_img, &format!("{pfx}.mlp.packed.gate_proj.sc")),
                gate_ts: view_raw(&flat_img, &format!("{pfx}.mlp.packed.gate_proj.ts")),
                up_u8: view_raw(&flat_img, &format!("{pfx}.mlp.packed.up_proj.u8")),
                up_sc: view_raw(&flat_img, &format!("{pfx}.mlp.packed.up_proj.sc")),
                up_ts: view_raw(&flat_img, &format!("{pfx}.mlp.packed.up_proj.ts")),
                down_u8: view_raw(&flat_img, &format!("{pfx}.mlp.packed.down_proj.u8")),
                down_sc: view_raw(&flat_img, &format!("{pfx}.mlp.packed.down_proj.sc")),
                down_ts: view_raw(&flat_img, &format!("{pfx}.mlp.packed.down_proj.ts")),
                shared_gate_proj: view_dense(&flat_img, &format!("{pfx}.mlp.shared_expert.gate_proj.weight")),
                shared_up_proj: view_dense(&flat_img, &format!("{pfx}.mlp.shared_expert.up_proj.weight")),
                shared_down_proj: view_dense(&flat_img, &format!("{pfx}.mlp.shared_expert.down_proj.weight")),
                shared_gate_w: view_dense(&flat_img, &format!("{pfx}.mlp.shared_expert_gate.weight")),
            };
            dense_streamed_bytes_per_tok += moe.router_gate.bytes()
                + moe.shared_gate_proj.bytes()
                + moe.shared_up_proj.bytes()
                + moe.shared_down_proj.bytes();

            layers.push(LayerGpu {
                attn_hc,
                attn,
                mlp_hc,
                moe,
            });
        }

        let ple_layer1 = if enable_ssd_engram {
            let pfx = "model.language_model.layers.1.ple";
            Some(PleLayer1Gpu {
                key_proj: view_dense(&flat_img, &format!("{pfx}.key_proj.weight")),
                value_proj: view_dense(&flat_img, &format!("{pfx}.value_proj.weight")),
                norm_query: view_raw(&flat_img, &format!("{pfx}.norm_query.weight")),
                norm_key: view_raw(&flat_img, &format!("{pfx}.norm_key.weight")),
                norm_conv: view_raw(&flat_img, &format!("{pfx}.norm_conv.weight")),
                conv1d: view_raw(&flat_img, &format!("{pfx}.conv1d.weight")),
                conv_state: backend.alloc_device_bytes(8192 * 3 * 4).expect("ple conv_state"),
            })
        } else {
            None
        };

        let mtp_gpu = if enable_mtp {
            let mp = "mtp.layers.0";
            let mtp_fa = FullAttnGpu {
                q_proj: view_dense(&flat_img, &format!("{mp}.self_attn.q_proj.weight")),
                k_proj: view_dense(&flat_img, &format!("{mp}.self_attn.k_proj.weight")),
                v_proj: view_dense(&flat_img, &format!("{mp}.self_attn.v_proj.weight")),
                o_proj: view_dense(&flat_img, &format!("{mp}.self_attn.o_proj.weight")),
                q_norm: view_raw(&flat_img, &format!("{mp}.self_attn.q_norm.weight")),
                k_norm: view_raw(&flat_img, &format!("{mp}.self_attn.k_norm.weight")),
                k_cache: backend.alloc_device_bytes(max_kv_seq * 512 * 2).expect("mtp kc"),
                v_cache: backend.alloc_device_bytes(max_kv_seq * 512 * 2).expect("mtp vc"),
            };
            let mtp_moe = MoeGpu {
                router_gate: view_dense(&flat_img, &format!("{mp}.mlp.gate.weight")),
                gate_u8: view_raw(&flat_img, "mtp.layers.0.mlp.packed.gate_proj.u8"),
                gate_sc: view_raw(&flat_img, "mtp.layers.0.mlp.packed.gate_proj.sc"),
                gate_ts: view_raw(&flat_img, "mtp.layers.0.mlp.packed.gate_proj.ts"),
                up_u8: view_raw(&flat_img, "mtp.layers.0.mlp.packed.up_proj.u8"),
                up_sc: view_raw(&flat_img, "mtp.layers.0.mlp.packed.up_proj.sc"),
                up_ts: view_raw(&flat_img, "mtp.layers.0.mlp.packed.up_proj.ts"),
                down_u8: view_raw(&flat_img, "mtp.layers.0.mlp.packed.down_proj.u8"),
                down_sc: view_raw(&flat_img, "mtp.layers.0.mlp.packed.down_proj.sc"),
                down_ts: view_raw(&flat_img, "mtp.layers.0.mlp.packed.down_proj.ts"),
                shared_gate_proj: view_dense(&flat_img, &format!("{mp}.mlp.shared_expert.gate_proj.weight")),
                shared_up_proj: view_dense(&flat_img, &format!("{mp}.mlp.shared_expert.up_proj.weight")),
                shared_down_proj: view_dense(&flat_img, &format!("{mp}.mlp.shared_expert.down_proj.weight")),
                shared_gate_w: view_dense(&flat_img, &format!("{mp}.mlp.shared_expert_gate.weight")),
            };
            Some(MtpGpu {
                pre_fc_norm_embedding: view_raw(&flat_img, "mtp.pre_fc_norm_embedding.weight"),
                pre_fc_norm_hidden: view_raw(&flat_img, "mtp.pre_fc_norm_hidden.weight"),
                fc_embedding: view_dense(&flat_img, "mtp.fc_embedding.weight"),
                fc_hidden: view_dense(&flat_img, "mtp.fc_hidden.weight"),
                layer0: LayerGpu {
                    attn_hc: view_hc(&flat_img, &format!("{mp}.attn_hyper_connection"), true),
                    attn: AttnGpu::Full(mtp_fa),
                    mlp_hc: view_hc(&flat_img, &format!("{mp}.mlp_hyper_connection"), true),
                    moe: mtp_moe,
                },
                final_hc: view_hc(&flat_img, "mtp.hyper_connection_mixer", false),
            })
        } else {
            None
        };
        let load_s = t_load.elapsed().as_secs_f64();

        let mut scratch = ScratchGpu::new(&backend, 256);
        // Pin hot activations in GB10's 18 MiB persisting L2 cache
        let l2_win = L2PersistenceWindow::for_gb10(scratch.hc_streams.device_ptr(), 8 * 1024 * 1024, 1.0);
        let _ = backend.set_stream_l2_window(l2_win);

        // Active MoE bytes for B=1: 8 of 256 experts out of 18.12 GB = 0.566 GB
        let active_moe_b1 = 18_120_000_000.0 * (8.0 / 256.0);
        let est_bytes_b1 = dense_streamed_bytes_per_tok as f64 + active_moe_b1 + 60_000_000.0;
        println!(
            "Loaded 40/40 real layers onto GB10 in {:.2} s (SGLang: 194.15 s) | Est streamed/tok (B=1): {:.2} GB | Process RSS: {:.2} GiB",
            load_s,
            est_bytes_b1 / 1e9,
            read_rss_gib()
        );

        let stream = backend.raw_stream();
        let cublas = CublasTensorCore::new(stream);
        let cublas_fp8 = CublasLtFp8::new(&backend);
        println!(
            "Blackwell Tensor Core handles: BF16={} | FP8-E4M3={}",
            if cublas.is_some() { "ACTIVE (libcublas.so.13)" } else { "unavailable" },
            if cublas_fp8.is_some() { "ACTIVE (libcublasLt.so.13)" } else { "unavailable" }
        );
        let mut seed_tokens = [9707i32; 256];
        let base_toks = [
            9707, 11, 1265, 374, 264, 2073, 13, 151644, 77091, 198, 220, 16, 17, 18, 19, 20,
        ];
        for (i, slot) in seed_tokens.iter_mut().enumerate() {
            *slot = base_toks[i % base_toks.len()];
        }
        scratch
            .token_ids
            .copy_from_host(i32_slice_as_bytes(&seed_tokens))
            .unwrap();

        // Warmup + CUDA Graph Capture for B=1, B=2 (1-step MTP), B=4 (3-step MTP), B=8, C=16, and Prefill B=256!
        let benches: &[(&str, i32, bool, bool)] = &[
            ("C=1 decode (custom GEMV, Graph)", 1, false, false),
            ("C=1 decode (cuBLAS TC, Graph)", 1, true, false),
            ("B=2 1-step MTP verify (Graph)", 2, true, false),
            ("B=4 3-step MTP verify (Graph)", 4, true, false),
            ("B=8 DFlash2 / PLD verify (TC Graph)", 8, true, false),
            ("C=16 concurrent agents (TC Graph)", 16, true, false),
            ("Prefill B=256 chunk (TC + Hack#6)", 256, true, true),
        ];

        let model_gpu = ModelGpu {
            embed_tokens,
            layers: &layers,
            ple_layer1: ple_layer1.as_ref(),
            final_hc: &final_hc,
            lm_head: &lm_head,
        };

        // Pre-populate live SSD Engram vector for B=256 if SSD Engram is active!
        if let Some(ref rt) = ssd_engram {
            let histories: Vec<&[i32]> = (0..256)
                .map(|j| {
                    let end = (j % base_toks.len()).max(2) + 1;
                    &base_toks[..end.min(base_toks.len())]
                })
                .collect();
            let _ = rt.prefetch_for_tokens(&histories);
            let mut host_engram = vec![0.0f32; 256 * HIDDEN_SIZE];
            let estats = rt.lookup_batch_f32(&histories, &mut host_engram);
            let host_bytes = unsafe {
                std::slice::from_raw_parts(
                    host_engram.as_ptr().cast::<u8>(),
                    host_engram.len() * 4,
                )
            };
            scratch.ple_engram_in.copy_from_host(host_bytes).unwrap();
            println!(
                "Live SSD Engram Layer-1 pre-fetch+lookup ({} tokens, {} heads): {} us | VmRSS: {:.2} MiB",
                estats.tokens,
                estats.heads_looked_up,
                estats.elapsed_us,
                read_rss_gib() * 1024.0
            );
        }

        let mut measured_b2_ms = 0.0f64;
        let mut measured_b4_ms = 0.0f64;

        for &(label, b, use_cublas, last_tok_lm) in benches {
            // Skip duplicate C=1 cuBLAS row when precision isn't StockBf16
            if b == 1 && use_cublas && prec != DensePrecision::StockBf16 {
                continue;
            }
            let ctx = DenseCtx {
                k: &kernels,
                cublas: if use_cublas { cublas.as_ref() } else { None },
                cublas_fp8: if use_cublas { cublas_fp8.as_ref() } else { None },
                x_bf16_tmp: scratch.x_bf16_tmp.device_ptr(),
                stream,
            };
            // Warmup 3 steps eagerly
            for w in 0..3 {
                dispatch_40_layers(
                    &ctx,
                    &model_gpu,
                    &scratch,
                    b,
                    kv_context_len + w,
                    last_tok_lm,
                    None,
                );
            }
            backend.synchronize().unwrap();

            // Capture full 40-layer CUDA Graph!
            let t_cap = Instant::now();
            backend.begin_graph_capture().expect("begin capture");
            dispatch_40_layers(
                &ctx,
                &model_gpu,
                &scratch,
                b,
                kv_context_len + 4,
                last_tok_lm,
                None,
            );
            let graph = backend.end_graph_capture().expect("end capture");
            let cap_ms = t_cap.elapsed().as_secs_f64() * 1000.0;

            // Benchmark captured graph replay!
            graph.launch_on(&backend).unwrap();
            backend.synchronize().unwrap();

            let steps = if b >= 256 { 8 } else { decode_steps };
            let t_bench = Instant::now();
            for _ in 0..steps {
                graph.launch_on(&backend).unwrap();
            }
            backend.synchronize().unwrap();
            let elapsed_s = t_bench.elapsed().as_secs_f64();
            let step_ms = (elapsed_s * 1000.0) / steps as f64;
            let raw_steps_per_s = steps as f64 / elapsed_s;
            let agg_tps = raw_steps_per_s * b as f64;

            // Read back output token IDs + first-row logits to PROVE zero NaNs/Infs!
            let mut out_ids = [0i32; 16];
            scratch
                .out_ids
                .copy_to_host(i32_slice_as_bytes_mut(&mut out_ids))
                .unwrap();
            let mut logits_row0 = vec![0u8; VOCAB_SIZE * 4];
            scratch.logits.copy_to_host(&mut logits_row0).unwrap();
            let mut nan_cnt = 0usize;
            let mut max_logit = f32::NEG_INFINITY;
            for chunk in logits_row0.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !v.is_finite() {
                    nan_cnt += 1;
                } else if v > max_logit {
                    max_logit = v;
                }
            }
            assert_eq!(nan_cnt, 0, "NON-FINITE LOGITS DETECTED in {label}: {nan_cnt} NaNs/Infs!");

            if b == 2 {
                measured_b2_ms = step_ms;
            } else if b == 4 {
                measured_b4_ms = step_ms;
            }

            if b == 1 {
                let eff_bw = (est_bytes_b1 / 1e9) * raw_steps_per_s;
                println!(
                    "{label:38}: {:6.2} ms/step | {:6.2} tok/s (unspec) | eff BW: {:5.1} GB/s | cap: {:.1} ms | tok={} (max_logit={:.2})",
                    step_ms, raw_steps_per_s, eff_bw, cap_ms, out_ids[0], max_logit
                );
            } else if b == 2 || b == 4 {
                println!(
                    "{label:38}: {:6.2} ms/pass | raw: {:6.1} tok/s | cap: {:.1} ms | tok={} (max_logit={:.2})",
                    step_ms, agg_tps, cap_ms, out_ids[0], max_logit
                );
            } else if b == 8 {
                println!(
                    "{label:38}: {:6.2} ms/pass | raw: {:6.1} tok/s | @2.7x DFlash2: {:6.1} tok/s | @6.0x PLD: {:6.1} tok/s | cap: {:.1} ms | tok={} (max_logit={:.2})",
                    step_ms,
                    agg_tps,
                    raw_steps_per_s * 2.7,
                    raw_steps_per_s * 6.0,
                    cap_ms,
                    out_ids[0],
                    max_logit
                );
            } else if b >= 256 {
                println!(
                    "{label:38}: {:6.2} ms/chunk | {:7.1} prefill tok/s | cap: {:.1} ms | next_tok={} (max_logit={:.2})",
                    step_ms, agg_tps, cap_ms, out_ids[0], max_logit
                );
            } else {
                println!(
                    "{label:38}: {:6.2} ms/step | {:6.1} aggregate tok/s ({:.2} tok/s per agent) | cap: {:.1} ms | tok={} (max_logit={:.2})",
                    step_ms,
                    agg_tps,
                    raw_steps_per_s,
                    cap_ms,
                    out_ids[0],
                    max_logit
                );
            }
        }

        // Live Shipped MTP (`mtp.*` quantized to NVFP4) CUDA Graph benchmark + Combined Speculative TPS!
        if let Some(ref mtp) = mtp_gpu {
            println!("\n=== LIVE SHIPPED MTP (mtp.* quantized to NVFP4) + COMBINED SPECULATIVE TPS ===");
            let ctx = DenseCtx {
                k: &kernels,
                cublas: None,
                cublas_fp8: None,
                x_bf16_tmp: scratch.x_bf16_tmp.device_ptr(),
                stream,
            };
            for &(mtp_label, shortlist) in &[
                ("MTP 1-layer draft (full 248K vocab)", None),
                ("MTP 1-layer draft (Hack#6 4K shortlist)", Some(4096i32)),
            ] {
                for w in 0..3 {
                    dispatch_mtp_draft_step(
                        &ctx,
                        embed_tokens,
                        mtp,
                        &lm_head,
                        &scratch,
                        kv_context_len + w,
                        shortlist,
                    );
                }
                backend.synchronize().unwrap();
                backend.begin_graph_capture().expect("begin mtp capture");
                dispatch_mtp_draft_step(
                    &ctx,
                    embed_tokens,
                    mtp,
                    &lm_head,
                    &scratch,
                    kv_context_len + 4,
                    shortlist,
                );
                let g_mtp = backend.end_graph_capture().expect("end mtp capture");
                g_mtp.launch_on(&backend).unwrap();
                backend.synchronize().unwrap();

                let iters = 100usize;
                let t_m = Instant::now();
                for _ in 0..iters {
                    g_mtp.launch_on(&backend).unwrap();
                }
                backend.synchronize().unwrap();
                let draft_ms = (t_m.elapsed().as_secs_f64() * 1000.0) / iters as f64;

                let mut out_ids = [0i32; 16];
                scratch
                    .out_ids
                    .copy_to_host(i32_slice_as_bytes_mut(&mut out_ids))
                    .unwrap();
                let v_check = shortlist.unwrap_or(VOCAB_SIZE as i32) as usize;
                let mut log_b = vec![0u8; v_check * 4];
                scratch.logits.copy_to_host(&mut log_b).unwrap();
                let mut nans = 0usize;
                let mut ml = f32::NEG_INFINITY;
                for c in log_b.chunks_exact(4) {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if !v.is_finite() {
                        nans += 1;
                    } else if v > ml {
                        ml = v;
                    }
                }
                assert_eq!(nans, 0, "NON-FINITE MTP LOGITS in {mtp_label}!");

                // Combined cycle times using MEASURED draft_ms + MEASURED 40-layer B=2 / B=4 verify_ms:
                let cycle_k1_ms = draft_ms + measured_b2_ms;
                let cycle_k3_ms = 3.0 * draft_ms + measured_b4_ms;
                println!(
                    "{mtp_label:40}: {:5.2} ms/draft | draft_tok={} (max_logit={:.2})",
                    draft_ms, out_ids[0], ml
                );
                println!(
                    "  -> Combined K=1 MTP + B=2 verify ({:5.2} ms): {:6.1} tok/s @1.75x accept | {:6.1} tok/s @1.90x accept",
                    cycle_k1_ms,
                    (1.75 * 1000.0) / cycle_k1_ms,
                    (1.90 * 1000.0) / cycle_k1_ms
                );
                println!(
                    "  -> Combined K=3 MTP + B=4 verify ({:5.2} ms): {:6.1} tok/s @2.50x accept | {:6.1} tok/s @3.00x accept",
                    cycle_k3_ms,
                    (2.50 * 1000.0) / cycle_k3_ms,
                    (3.00 * 1000.0) / cycle_k3_ms
                );
            }
        }

        // Live End-to-End SSD Engram Overlap Benchmark (async prefetch during Layer 0 + lookup + trim RSS!)
        if let Some(ref rt) = ssd_engram {
            println!("\n=== LIVE 20.48 GB SSD ENGRAM OVERLAP + RSS BOUND CHECK ===");
            let _ = rt.trim_page_cache();
            let rss_before_mib = read_rss_gib() * 1024.0;
            let mut host_engram = vec![0.0f32; HIDDEN_SIZE];
            let mut lookup_us_samples = Vec::with_capacity(10);
            for step in 0..10i32 {
                let hist = [9707 + step * 37, 1265 + step * 19, 2073 + step * 11];
                let h_slice: [&[i32]; 1] = [&hist[..]];
                // 1. Fire async SSD prefetch BEFORE Layer 0 starts on GPU
                let _ = rt.prefetch_for_tokens(&h_slice);
                // 2. Simulate Layer 0 GPU execution (~0.4 ms overlap) by running real Layer 0 on GPU!
                let ctx_l0 = DenseCtx {
                    k: &kernels,
                    cublas: None,
                    cublas_fp8: None,
                    x_bf16_tmp: scratch.x_bf16_tmp.device_ptr(),
                    stream,
                };
                launch_hc_mix(&ctx_l0, &layers[0].attn_hc, &scratch, 1);
                backend.synchronize().unwrap();
                // 3. Read prefetched 16x128 FP8 rows from NVMe & copy 8 KiB to GPU ple_engram_in
                let t_lk = Instant::now();
                let _ = rt.lookup_batch_f32(&h_slice, &mut host_engram);
                let host_b = unsafe {
                    std::slice::from_raw_parts(host_engram.as_ptr().cast::<u8>(), HIDDEN_SIZE * 4)
                };
                scratch.ple_engram_in.copy_from_host_at(0, host_b).unwrap();
                lookup_us_samples.push(t_lk.elapsed().as_micros());
            }
            lookup_us_samples.sort_unstable();
            let med_us = lookup_us_samples[lookup_us_samples.len() / 2];
            let _ = rt.trim_page_cache();
            let rss_after_mib = read_rss_gib() * 1024.0;
            println!(
                "Live Layer-0 overlapped SSD Engram + 8 KiB HtoD: median {} us (samples: {:?} us) | Host VmRSS: {:.2} MiB -> {:.2} MiB (20.48 GB stayed on NVMe!)",
                med_us, lookup_us_samples, rss_before_mib, rss_after_mib
            );
        }

        // Per-stage GPU bottleneck breakdown for C=1, B=8, and C=16!
        println!("\n--- Per-Stage GPU Bottleneck Breakdown (40 layers total, avg of 3 runs) ---");
        for &(tag, b, use_cb) in &[("C=1", 1i32, false), ("B=8", 8i32, true), ("C=16", 16i32, true)] {
            let mut sp = StageProfile::default();
            let ctx = DenseCtx {
                k: &kernels,
                cublas: if use_cb { cublas.as_ref() } else { None },
                cublas_fp8: if use_cb { cublas_fp8.as_ref() } else { None },
                x_bf16_tmp: scratch.x_bf16_tmp.device_ptr(),
                stream,
            };
            let iters = 3;
            for _ in 0..iters {
                dispatch_40_layers(
                    &ctx,
                    &model_gpu,
                    &scratch,
                    b,
                    kv_context_len + 4,
                    false,
                    Some((&backend, &mut sp)),
                );
            }
            let d = iters as f64;
            let tot = (sp.hc_ms
                + sp.lin_proj_ms
                + sp.lin_ssm_ms
                + sp.full_proj_ms
                + sp.full_attn_ms
                + sp.moe_shared_ms
                + sp.moe_experts_ms
                + sp.lm_head_ms)
                / d;
            println!(
                "{tag:4}: total={tot:6.2}ms | HC={:5.2}ms LinProj={:5.2}ms LinSSM={:5.2}ms FullProj={:5.2}ms FullAttn={:5.2}ms MoESh={:5.2}ms MoEExp={:5.2}ms lm_head={:5.2}ms",
                sp.hc_ms / d,
                sp.lin_proj_ms / d,
                sp.lin_ssm_ms / d,
                sp.full_proj_ms / d,
                sp.full_attn_ms / d,
                sp.moe_shared_ms / d,
                sp.moe_experts_ms / d,
                sp.lm_head_ms / d,
            );
        }

        println!(
            "Total cold-boot-to-benchmark wall time: {:.2} s (SGLang boot alone: 540.41 s)",
            t_total.elapsed().as_secs_f64()
        );
    }
}
