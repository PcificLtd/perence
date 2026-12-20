use std::ffi::c_int;

pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16BF: c_int = 14;
pub const CUDA_R_4F_E2M1: c_int = 33;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
pub const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
pub const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
pub const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
pub const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;
pub const CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3: c_int = 1;
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
pub const CUBLASLT_WORKSPACE_BYTES: usize = 16 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: c_int,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

pub fn fp4_gemm_eligible(m: i32, n: i32, k: i32) -> bool {
    m >= 16 && n > 0 && n % 16 == 0 && k > 0 && k % 32 == 0
}

pub fn bf16_gemm_eligible(m: i32, n: i32, k: i32) -> bool {
    m > 0 && n > 0 && k > 0 && k % 2 == 0
}

#[cfg(feature = "cuda")]
mod ffi {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::{c_void, CString};
    use std::sync::Mutex;

    use qwen4_kernels::backend::{CudaBackend, DeviceBuffer};

    use super::super::{GpuResult, InklingGpuEngine};

    unsafe extern "C" {
        fn dlopen(filename: *const std::ffi::c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    const RTLD_LAZY: c_int = 1;

    type FnCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type FnDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnDescCreate = unsafe extern "C" fn(*mut *mut c_void, c_int, c_int) -> c_int;
    type FnDescSetAttr = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
    type FnDescDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnLayoutCreate =
        unsafe extern "C" fn(*mut *mut c_void, c_int, u64, u64, i64) -> c_int;
    type FnLayoutDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnPrefCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type FnPrefSetAttr = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
    type FnPrefDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnAlgoGetHeuristic = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        c_int,
        *mut CublasLtMatmulHeuristicResult,
        *mut c_int,
    ) -> c_int;
    type FnMatmul = unsafe extern "C" fn(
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

    #[derive(Clone, Copy)]
    struct CachedPlan {
        op_desc: *mut c_void,
        a_desc: *mut c_void,
        b_desc: *mut c_void,
        c_desc: *mut c_void,
        algo: CublasLtMatmulAlgo,
        ws_bytes: usize,
    }

    type PlanKey = (i32, i32, i32, bool, bool);
    type PlanCache = Mutex<HashMap<PlanKey, Option<CachedPlan>>>;

    pub struct InklingCublasLt {
        lib: *mut c_void,
        handle: *mut c_void,
        workspace: DeviceBuffer,
        plan_cache: PlanCache,
        destroy: FnDestroy,
        desc_create: FnDescCreate,
        desc_set_attr: FnDescSetAttr,
        desc_destroy: FnDescDestroy,
        layout_create: FnLayoutCreate,
        layout_destroy: FnLayoutDestroy,
        pref_create: FnPrefCreate,
        pref_set_attr: FnPrefSetAttr,
        pref_destroy: FnPrefDestroy,
        algo_get_heuristic: FnAlgoGetHeuristic,
        matmul: FnMatmul,
    }

    unsafe impl Send for InklingCublasLt {}
    unsafe impl Sync for InklingCublasLt {}

    impl InklingCublasLt {
        pub fn new(backend: &CudaBackend) -> Option<Self> {
            let mut lib: *mut c_void = std::ptr::null_mut();
            for cand in ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"] {
                let Ok(c) = CString::new(cand) else {
                    continue;
                };
                lib = unsafe { dlopen(c.as_ptr(), RTLD_LAZY) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }
            unsafe {
                let load = |name: &str| -> *mut c_void {
                    let c = CString::new(name).expect("valid C symbol name");
                    dlsym(lib, c.as_ptr())
                };
                let p_create = load("cublasLtCreate");
                let p_destroy = load("cublasLtDestroy");
                let p_desc_create = load("cublasLtMatmulDescCreate");
                let p_desc_set = load("cublasLtMatmulDescSetAttribute");
                let p_desc_destroy = load("cublasLtMatmulDescDestroy");
                let p_layout_create = load("cublasLtMatrixLayoutCreate");
                let p_layout_destroy = load("cublasLtMatrixLayoutDestroy");
                let p_pref_create = load("cublasLtMatmulPreferenceCreate");
                let p_pref_set = load("cublasLtMatmulPreferenceSetAttribute");
                let p_pref_destroy = load("cublasLtMatmulPreferenceDestroy");
                let p_heur = load("cublasLtMatmulAlgoGetHeuristic");
                let p_matmul = load("cublasLtMatmul");
                if [
                    p_create,
                    p_destroy,
                    p_desc_create,
                    p_desc_set,
                    p_desc_destroy,
                    p_layout_create,
                    p_layout_destroy,
                    p_pref_create,
                    p_pref_set,
                    p_pref_destroy,
                    p_heur,
                    p_matmul,
                ]
                .iter()
                .any(|p| p.is_null())
                {
                    let _ = dlclose(lib);
                    return None;
                }
                let create: FnCreate = std::mem::transmute(p_create);
                let destroy: FnDestroy = std::mem::transmute(p_destroy);
                let mut handle: *mut c_void = std::ptr::null_mut();
                if create(&mut handle) != 0 {
                    let _ = dlclose(lib);
                    return None;
                }
                let Ok(workspace) = backend.alloc_device_bytes_raw(CUBLASLT_WORKSPACE_BYTES)
                else {
                    let _ = destroy(handle);
                    let _ = dlclose(lib);
                    return None;
                };
                Some(Self {
                    lib,
                    handle,
                    workspace,
                    plan_cache: Mutex::new(HashMap::new()),
                    destroy,
                    desc_create: std::mem::transmute::<*mut c_void, FnDescCreate>(p_desc_create),
                    desc_set_attr: std::mem::transmute::<*mut c_void, FnDescSetAttr>(p_desc_set),
                    desc_destroy: std::mem::transmute::<*mut c_void, FnDescDestroy>(p_desc_destroy),
                    layout_create: std::mem::transmute::<*mut c_void, FnLayoutCreate>(
                        p_layout_create,
                    ),
                    layout_destroy: std::mem::transmute::<*mut c_void, FnLayoutDestroy>(
                        p_layout_destroy,
                    ),
                    pref_create: std::mem::transmute::<*mut c_void, FnPrefCreate>(p_pref_create),
                    pref_set_attr: std::mem::transmute::<*mut c_void, FnPrefSetAttr>(p_pref_set),
                    pref_destroy: std::mem::transmute::<*mut c_void, FnPrefDestroy>(p_pref_destroy),
                    algo_get_heuristic: std::mem::transmute::<*mut c_void, FnAlgoGetHeuristic>(p_heur),
                    matmul: std::mem::transmute::<*mut c_void, FnMatmul>(p_matmul),
                })
            }
        }

        fn resolve_plan(
            &self,
            key: (i32, i32, i32, bool, bool),
            a_dtype: c_int,
            b_dtype: c_int,
            c_dtype: c_int,
            scale_ptrs: Option<(u64, u64)>,
        ) -> Option<CachedPlan> {
            let (m, n, k, _bf16_out, _is_fp4) = key;
            if m <= 0 || n <= 0 || k <= 0 {
                return None;
            }
            if let Some(&cached) = self
                .plan_cache
                .lock()
                .expect("cublaslt plan cache lock")
                .get(&key)
            {
                return cached;
            }
            let mut op_desc: *mut c_void = std::ptr::null_mut();
            let mut a_desc: *mut c_void = std::ptr::null_mut();
            let mut b_desc: *mut c_void = std::ptr::null_mut();
            let mut c_desc: *mut c_void = std::ptr::null_mut();
            let mut pref: *mut c_void = std::ptr::null_mut();
            let resolved = unsafe {
                (|| -> Option<CachedPlan> {
                    if (self.desc_create)(&mut op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != 0 {
                        return None;
                    }
                    let op_t = CUBLAS_OP_T;
                    let op_n = CUBLAS_OP_N;
                    let mut ok = (self.desc_set_attr)(
                        op_desc,
                        CUBLASLT_MATMUL_DESC_TRANSA,
                        std::ptr::from_ref(&op_t).cast(),
                        std::mem::size_of::<c_int>(),
                    ) == 0
                        && (self.desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_TRANSB,
                            std::ptr::from_ref(&op_n).cast(),
                            std::mem::size_of::<c_int>(),
                        ) == 0;
                    if let Some((a_sc, b_sc)) = scale_ptrs {
                        let scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                        let a_ptr = a_sc as *const c_void;
                        let b_ptr = b_sc as *const c_void;
                        ok = ok
                            && (self.desc_set_attr)(
                                op_desc,
                                CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                std::ptr::from_ref(&scale_mode).cast(),
                                std::mem::size_of::<c_int>(),
                            ) == 0
                            && (self.desc_set_attr)(
                                op_desc,
                                CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                std::ptr::from_ref(&scale_mode).cast(),
                                std::mem::size_of::<c_int>(),
                            ) == 0
                            && (self.desc_set_attr)(
                                op_desc,
                                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                std::ptr::from_ref(&a_ptr).cast(),
                                std::mem::size_of::<*const c_void>(),
                            ) == 0
                            && (self.desc_set_attr)(
                                op_desc,
                                CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                std::ptr::from_ref(&b_ptr).cast(),
                                std::mem::size_of::<*const c_void>(),
                            ) == 0;
                    }
                    if !ok {
                        return None;
                    }
                    if (self.layout_create)(&mut a_desc, a_dtype, k as u64, n as u64, k as i64)
                        != 0
                        || (self.layout_create)(
                            &mut b_desc,
                            b_dtype,
                            k as u64,
                            m as u64,
                            k as i64,
                        ) != 0
                        || (self.layout_create)(
                            &mut c_desc,
                            c_dtype,
                            n as u64,
                            m as u64,
                            n as i64,
                        ) != 0
                        || (self.pref_create)(&mut pref) != 0
                    {
                        return None;
                    }
                    let zero_ws: usize = 0;
                    let mut heur = std::mem::zeroed::<CublasLtMatmulHeuristicResult>();
                    let mut found: c_int = 0;
                    let ok_zero = (self.pref_set_attr)(
                        pref,
                        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                        std::ptr::from_ref(&zero_ws).cast(),
                        std::mem::size_of::<usize>(),
                    ) == 0
                        && (self.algo_get_heuristic)(
                            self.handle,
                            op_desc,
                            a_desc,
                            b_desc,
                            c_desc,
                            c_desc,
                            pref,
                            1,
                            &mut heur,
                            &mut found,
                        ) == 0
                        && found > 0
                        && heur.state == 0
                        && heur.workspace_size == 0;
                    if !ok_zero {
                        let max_ws = self.workspace.bytes();
                        if (self.pref_set_attr)(
                            pref,
                            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                            std::ptr::from_ref(&max_ws).cast(),
                            std::mem::size_of::<usize>(),
                        ) != 0
                        {
                            return None;
                        }
                        found = 0;
                        if (self.algo_get_heuristic)(
                            self.handle,
                            op_desc,
                            a_desc,
                            b_desc,
                            c_desc,
                            c_desc,
                            pref,
                            1,
                            &mut heur,
                            &mut found,
                        ) != 0
                            || found == 0
                            || heur.state != 0
                            || heur.workspace_size > self.workspace.bytes()
                        {
                            return None;
                        }
                    }
                    Some(CachedPlan {
                        op_desc,
                        a_desc,
                        b_desc,
                        c_desc,
                        algo: heur.algo,
                        ws_bytes: heur.workspace_size,
                    })
                })()
            };
            unsafe {
                if !pref.is_null() {
                    let _ = (self.pref_destroy)(pref);
                }
                if resolved.is_none() {
                    if !c_desc.is_null() {
                        let _ = (self.layout_destroy)(c_desc);
                    }
                    if !b_desc.is_null() {
                        let _ = (self.layout_destroy)(b_desc);
                    }
                    if !a_desc.is_null() {
                        let _ = (self.layout_destroy)(a_desc);
                    }
                    if !op_desc.is_null() {
                        let _ = (self.desc_destroy)(op_desc);
                    }
                }
            }
            self.plan_cache
                .lock()
                .expect("cublaslt plan cache lock")
                .insert(key, resolved);
            resolved
        }

        #[allow(clippy::too_many_arguments)]
        fn execute(
            &self,
            plan: &CachedPlan,
            a_ptr: u64,
            b_ptr: u64,
            c_ptr: u64,
            alpha: f32,
            scale_ptrs: Option<(u64, u64)>,
            stream: *mut c_void,
        ) -> bool {
            unsafe {
                if let Some((a_sc, b_sc)) = scale_ptrs {
                    let a_ptr_c = a_sc as *const c_void;
                    let b_ptr_c = b_sc as *const c_void;
                    if (self.desc_set_attr)(
                        plan.op_desc,
                        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                        std::ptr::from_ref(&a_ptr_c).cast(),
                        std::mem::size_of::<*const c_void>(),
                    ) != 0
                        || (self.desc_set_attr)(
                            plan.op_desc,
                            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                            std::ptr::from_ref(&b_ptr_c).cast(),
                            std::mem::size_of::<*const c_void>(),
                        ) != 0
                    {
                        return false;
                    }
                }
                let beta: f32 = 0.0;
                let rc = (self.matmul)(
                    self.handle,
                    plan.op_desc,
                    std::ptr::from_ref(&alpha).cast(),
                    a_ptr as *const c_void,
                    plan.a_desc,
                    b_ptr as *const c_void,
                    plan.b_desc,
                    std::ptr::from_ref(&beta).cast(),
                    c_ptr as *const c_void,
                    plan.c_desc,
                    c_ptr as *mut c_void,
                    plan.c_desc,
                    &plan.algo,
                    self.workspace.device_ptr() as *mut c_void,
                    plan.ws_bytes,
                    stream,
                );
                rc == 0
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn gemm_bf16_nt(
            &self,
            stream: *mut c_void,
            a_bf16: u64,
            b_bf16: u64,
            c_bf16: u64,
            m: i32,
            n: i32,
            k: i32,
        ) -> GpuResult<bool> {
            if !bf16_gemm_eligible(m, n, k) {
                return Ok(false);
            }
            let Some(plan) = self.resolve_plan(
                (m, n, k, true, false),
                CUDA_R_16BF,
                CUDA_R_16BF,
                CUDA_R_16BF,
                None,
            ) else {
                return Ok(false);
            };
            Ok(self.execute(&plan, b_bf16, a_bf16, c_bf16, 1.0, None, stream))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn gemm_bf16_nt_f32(
            &self,
            stream: *mut c_void,
            a_bf16: u64,
            b_bf16: u64,
            c_f32: u64,
            m: i32,
            n: i32,
            k: i32,
        ) -> GpuResult<bool> {
            if !bf16_gemm_eligible(m, n, k) {
                return Ok(false);
            }
            let Some(plan) = self.resolve_plan(
                (m, n, k, false, false),
                CUDA_R_16BF,
                CUDA_R_16BF,
                CUDA_R_32F,
                None,
            ) else {
                return Ok(false);
            };
            Ok(self.execute(&plan, b_bf16, a_bf16, c_f32, 1.0, None, stream))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn gemm_nvfp4_nt(
            &self,
            stream: *mut c_void,
            a_fp4: u64,
            a_scale_swizzled: u64,
            b_fp4: u64,
            b_scale_swizzled: u64,
            global_scale: f32,
            c_bf16: u64,
            m: i32,
            n: i32,
            k: i32,
        ) -> GpuResult<bool> {
            if !fp4_gemm_eligible(m, n, k) || !global_scale.is_finite() || global_scale == 0.0 {
                return Ok(false);
            }
            let Some(plan) = self.resolve_plan(
                (m, n, k, true, true),
                CUDA_R_4F_E2M1,
                CUDA_R_4F_E2M1,
                CUDA_R_16BF,
                Some((b_scale_swizzled, a_scale_swizzled)),
            ) else {
                return Ok(false);
            };
            Ok(self.execute(
                &plan,
                b_fp4,
                a_fp4,
                c_bf16,
                global_scale,
                Some((b_scale_swizzled, a_scale_swizzled)),
                stream,
            ))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn gemm_nvfp4_nt_f32(
            &self,
            stream: *mut c_void,
            a_fp4: u64,
            a_scale_swizzled: u64,
            b_fp4: u64,
            b_scale_swizzled: u64,
            global_scale: f32,
            c_f32: u64,
            m: i32,
            n: i32,
            k: i32,
        ) -> GpuResult<bool> {
            if !fp4_gemm_eligible(m, n, k) || !global_scale.is_finite() || global_scale == 0.0 {
                return Ok(false);
            }
            let Some(plan) = self.resolve_plan(
                (m, n, k, false, true),
                CUDA_R_4F_E2M1,
                CUDA_R_4F_E2M1,
                CUDA_R_32F,
                Some((b_scale_swizzled, a_scale_swizzled)),
            ) else {
                return Ok(false);
            };
            Ok(self.execute(
                &plan,
                b_fp4,
                a_fp4,
                c_f32,
                global_scale,
                Some((b_scale_swizzled, a_scale_swizzled)),
                stream,
            ))
        }
    }

    impl Drop for InklingCublasLt {
        fn drop(&mut self) {
            if let Ok(mut cache) = self.plan_cache.lock() {
                for (_, plan_opt) in cache.drain() {
                    if let Some(plan) = plan_opt {
                        unsafe {
                            let _ = (self.layout_destroy)(plan.c_desc);
                            let _ = (self.layout_destroy)(plan.b_desc);
                            let _ = (self.layout_destroy)(plan.a_desc);
                            let _ = (self.desc_destroy)(plan.op_desc);
                        }
                    }
                }
            }
            unsafe {
                let _ = (self.destroy)(self.handle);
                let _ = dlclose(self.lib);
            }
        }
    }

    impl InklingGpuEngine {
        pub(in crate::gpu_engine) fn launch_bf16_gemm_or_gemv(
            &self,
            stream: *mut c_void,
            req: &super::super::forward::GemvReq,
            rows: usize,
        ) -> GpuResult<()> {
            if rows > 8
                && let Some(lt) = &self.cublaslt
                && matches!(
                    lt.gemm_bf16_nt_f32(
                        stream,
                        req.x,
                        req.w,
                        req.y,
                        rows as i32,
                        req.n,
                        req.k,
                    ),
                    Ok(true)
                )
            {
                return Ok(());
            }
            self.gemv_bf16_chunked(stream, req, rows)
        }
    }
}

#[cfg(feature = "cuda")]
pub use ffi::InklingCublasLt;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cublaslt_abi_sizes_match_cuda_13() {
        assert_eq!(std::mem::size_of::<CublasLtMatmulAlgo>(), 64);
        assert_eq!(std::mem::size_of::<CublasLtMatmulHeuristicResult>(), 96);
    }

    #[test]
    fn cublaslt_constants_match_cuda_headers() {
        assert_eq!(CUDA_R_32F, 0);
        assert_eq!(CUDA_R_16BF, 14);
        assert_eq!(CUDA_R_4F_E2M1, 33);
        assert_eq!(CUBLAS_COMPUTE_32F, 68);
        assert_eq!(CUBLAS_OP_N, 0);
        assert_eq!(CUBLAS_OP_T, 1);
        assert_eq!(CUBLASLT_MATMUL_DESC_TRANSA, 3);
        assert_eq!(CUBLASLT_MATMUL_DESC_TRANSB, 4);
        assert_eq!(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, 17);
        assert_eq!(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, 18);
        assert_eq!(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, 31);
        assert_eq!(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, 32);
        assert_eq!(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, 1);
        assert_eq!(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, 1);
        assert_eq!(CUBLASLT_WORKSPACE_BYTES, 16 * 1024 * 1024);
    }

    #[test]
    fn gemm_eligibility_gates() {
        assert!(fp4_gemm_eligible(16, 3072, 2304));
        assert!(fp4_gemm_eligible(2048, 2304, 3072));
        assert!(!fp4_gemm_eligible(8, 3072, 2304));
        assert!(!fp4_gemm_eligible(16, 3071, 2304));
        assert!(!fp4_gemm_eligible(16, 3072, 2303));
        assert!(!fp4_gemm_eligible(16, 3072, 0));
        assert!(bf16_gemm_eligible(1, 24, 2304));
        assert!(bf16_gemm_eligible(2048, 200_058, 2304));
        assert!(!bf16_gemm_eligible(0, 24, 2304));
        assert!(!bf16_gemm_eligible(16, 24, 2303));
        assert!(!bf16_gemm_eligible(16, 24, 0));
    }
}
