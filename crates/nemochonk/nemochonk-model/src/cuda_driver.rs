use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use nemochonk_core::{Gb10GreenCtxLadder, MAX_L2_PERSIST_BYTES, STREAMING_WINDOW_BYTES};

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuDevicePtr = u64;
pub type CuMemGenericAllocationHandle = u64;
pub type CuDevResourceDesc = *mut c_void;
pub type CuGreenCtx = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;

const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

const RTLD_LAZY: c_int = 1;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_MEM_ALLOCATION_TYPE_PINNED: c_uint = 1;
const CU_MEM_LOCATION_TYPE_DEVICE: c_uint = 1;
const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_uint = 3;
const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_uint = 0;
const CU_DEV_RESOURCE_TYPE_SM: c_uint = 1;
const CU_GREEN_CTX_DEFAULT_STREAM: c_uint = 1;
const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_uint = 1;
const CU_ACCESS_PROPERTY_NORMAL: c_uint = 0;
const CU_ACCESS_PROPERTY_STREAMING: c_uint = 1;
const CU_ACCESS_PROPERTY_PERSISTING: c_uint = 2;
const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_uint = 6;
const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

const CUDA_R_32F: c_int = 0;
const CUDA_R_16BF: c_int = 14;
const CUDA_R_4F_E2M1: c_int = 33;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;
const CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3: c_int = 1;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
pub const CUBLASLT_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuMemLocation {
    loc_type: c_uint,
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
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CublasLtMatmulAlgo {
    data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CublasLtMatmulHeuristicResult {
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
    state: c_int,
    waves_count: f32,
    reserved: [c_int; 4],
}

type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(CuDevice) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuCtxSetLimit = unsafe extern "C" fn(c_uint, usize) -> CuResult;
type FnCuModuleLoad = unsafe extern "C" fn(*mut CuModule, *const c_char) -> CuResult;
type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuFuncSetAttribute = unsafe extern "C" fn(CuFunction, c_int, c_int) -> CuResult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CuStream) -> CuResult;
type FnCuStreamSetAttribute =
    unsafe extern "C" fn(CuStream, c_uint, *const CuStreamAttrValue) -> CuResult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult;
type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CuResult;
type FnCuMemcpyHtoDAsync =
    unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoHAsync =
    unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoDAsync =
    unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuMemsetD8Async = unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> CuResult;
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

type FnCuMemGetAllocGranularity =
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

type FnCuStreamBeginCapture = unsafe extern "C" fn(CuStream, c_uint) -> CuResult;
type FnCuStreamEndCapture = unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
type FnCuGraphLaunch = unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult;
type FnCuGraphDestroy = unsafe extern "C" fn(CuGraph) -> CuResult;
type FnCuGraphExecDestroy = unsafe extern "C" fn(CuGraphExec) -> CuResult;

type FnLtCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type FnLtDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnLtDescCreate = unsafe extern "C" fn(*mut *mut c_void, c_int, c_int) -> c_int;
type FnLtDescSetAttr = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
type FnLtDescDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnLtLayoutCreate = unsafe extern "C" fn(*mut *mut c_void, c_int, u64, u64, i64) -> c_int;
type FnLtLayoutDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnLtPrefCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type FnLtPrefSetAttr = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
type FnLtPrefDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnLtAlgoHeuristic = unsafe extern "C" fn(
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
type FnLtMatmul = unsafe extern "C" fn(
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

#[inline]
fn check_cu(op: &str, rc: CuResult) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        bail!("CUDA Driver error in {op}: code {rc}")
    }
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T> {
    let c = CString::new(name)?;
    let p = unsafe { dlsym(lib, c.as_ptr()) };
    if p.is_null() {
        bail!("missing CUDA symbol {name}");
    }
    Ok(unsafe { std::mem::transmute_copy(&p) })
}

unsafe fn try_load_sym<T>(lib: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = unsafe { dlsym(lib, c.as_ptr()) };
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy(&p) })
    }
}

#[derive(Clone, Copy)]
pub struct GraphExec(pub CuGraphExec);

unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

pub struct GreenCtxPair {
    pub compute_ctx: CuGreenCtx,
    pub decode_ctx: CuGreenCtx,
    pub compute_stream: CuStream,
    pub decode_stream: CuStream,
}

unsafe impl Send for GreenCtxPair {}
unsafe impl Sync for GreenCtxPair {}

pub struct VmmSlab {
    pub base_ptr: CuDevicePtr,
    pub reserved_bytes: usize,
    pub mapped_bytes: usize,
    pub granularity: usize,
    handles: Vec<(CuMemGenericAllocationHandle, usize)>,
}

impl VmmSlab {
    pub fn empty() -> Self {
        Self {
            base_ptr: 0,
            reserved_bytes: 0,
            mapped_bytes: 0,
            granularity: 0,
            handles: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct LtPlanKey {
    m: i32,
    n: i32,
    k: i32,
    out_ld: i32,
    out_f32: bool,
    is_fp4: bool,
}
type LtPlanCache = Mutex<HashMap<LtPlanKey, Option<CachedLtPlan>>>;

pub struct Fp4GemmSpec {
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub w_u8: CuDevicePtr,
    pub w_sc_swz: CuDevicePtr,
    pub x_u8: CuDevicePtr,
    pub x_sc_swz: CuDevicePtr,
    pub y_ptr: CuDevicePtr,
    pub alpha: f32,
    pub out_f32: bool,
}

pub struct Bf16GemmSpec {
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub out_ld: i32,
    pub w_bf16: CuDevicePtr,
    pub x_bf16: CuDevicePtr,
    pub y_ptr: CuDevicePtr,
    pub out_f32: bool,
}

#[derive(Clone, Copy)]
struct CachedLtPlan {
    op_desc: *mut c_void,
    a_desc: *mut c_void,
    b_desc: *mut c_void,
    c_desc: *mut c_void,
    algo: CublasLtMatmulAlgo,
    ws_bytes: usize,
}

pub struct CublasLt {
    _lib: *mut c_void,
    handle: *mut c_void,
    default_ws: CuDevicePtr,
    stream_workspaces: Mutex<HashMap<usize, CuDevicePtr>>,
    exec_mu: Mutex<()>,
    plan_cache: LtPlanCache,
    pub fp4_ok: AtomicU64,
    pub fp4_fail: AtomicU64,
    destroy: FnLtDestroy,
    desc_create: FnLtDescCreate,
    desc_set_attr: FnLtDescSetAttr,
    desc_destroy: FnLtDescDestroy,
    layout_create: FnLtLayoutCreate,
    layout_destroy: FnLtLayoutDestroy,
    pref_create: FnLtPrefCreate,
    pref_set_attr: FnLtPrefSetAttr,
    pref_destroy: FnLtPrefDestroy,
    algo_heuristic: FnLtAlgoHeuristic,
    matmul: FnLtMatmul,
}

unsafe impl Send for CublasLt {}
unsafe impl Sync for CublasLt {}

impl CublasLt {
    pub fn try_new(default_ws: CuDevicePtr) -> Option<Self> {
        let mut lib: *mut c_void = ptr::null_mut();
        for cand in ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"] {
            let c = CString::new(cand).ok()?;
            lib = unsafe { dlopen(c.as_ptr(), RTLD_LAZY) };
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return None;
        }
        unsafe {
            let create: FnLtCreate = try_load_sym(lib, "cublasLtCreate")?;
            let destroy: FnLtDestroy = try_load_sym(lib, "cublasLtDestroy")?;
            let desc_create: FnLtDescCreate = try_load_sym(lib, "cublasLtMatmulDescCreate")?;
            let desc_set_attr: FnLtDescSetAttr =
                try_load_sym(lib, "cublasLtMatmulDescSetAttribute")?;
            let desc_destroy: FnLtDescDestroy = try_load_sym(lib, "cublasLtMatmulDescDestroy")?;
            let layout_create: FnLtLayoutCreate =
                try_load_sym(lib, "cublasLtMatrixLayoutCreate")?;
            let layout_destroy: FnLtLayoutDestroy =
                try_load_sym(lib, "cublasLtMatrixLayoutDestroy")?;
            let pref_create: FnLtPrefCreate =
                try_load_sym(lib, "cublasLtMatmulPreferenceCreate")?;
            let pref_set_attr: FnLtPrefSetAttr =
                try_load_sym(lib, "cublasLtMatmulPreferenceSetAttribute")?;
            let pref_destroy: FnLtPrefDestroy =
                try_load_sym(lib, "cublasLtMatmulPreferenceDestroy")?;
            let algo_heuristic: FnLtAlgoHeuristic =
                try_load_sym(lib, "cublasLtMatmulAlgoGetHeuristic")?;
            let matmul: FnLtMatmul = try_load_sym(lib, "cublasLtMatmul")?;

            let mut handle = ptr::null_mut();
            if create(&mut handle) != 0 {
                let _ = dlclose(lib);
                return None;
            }
            Some(Self {
                _lib: lib,
                handle,
                default_ws,
                stream_workspaces: Mutex::new(HashMap::new()),
                exec_mu: Mutex::new(()),
                plan_cache: Mutex::new(HashMap::new()),
                fp4_ok: AtomicU64::new(0),
                fp4_fail: AtomicU64::new(0),
                destroy,
                desc_create,
                desc_set_attr,
                desc_destroy,
                layout_create,
                layout_destroy,
                pref_create,
                pref_set_attr,
                pref_destroy,
                algo_heuristic,
                matmul,
            })
        }
    }

    pub fn register_stream_workspace(&self, stream: CuStream, workspace_ptr: CuDevicePtr) {
        if workspace_ptr != 0
            && let Ok(mut map) = self.stream_workspaces.lock()
        {
            map.insert(stream as usize, workspace_ptr);
        }
    }

    fn workspace_for(&self, stream: CuStream) -> CuDevicePtr {
        if let Ok(map) = self.stream_workspaces.lock()
            && let Some(&ws) = map.get(&(stream as usize))
        {
            return ws;
        }
        self.default_ws
    }

    fn resolve_plan(
        &self,
        key: LtPlanKey,
        dummy_scale_ptrs: Option<(u64, u64)>,
    ) -> Option<CachedLtPlan> {
        if let Some(&cached) = self.plan_cache.lock().unwrap().get(&key) {
            return cached;
        }
        let LtPlanKey {
            m,
            n,
            k,
            out_ld,
            out_f32,
            is_fp4,
        } = key;
        let a_dt = if is_fp4 { CUDA_R_4F_E2M1 } else { CUDA_R_16BF };
        let b_dt = a_dt;
        let c_dt = if out_f32 { CUDA_R_32F } else { CUDA_R_16BF };

        let plan = unsafe {
            let mut op_desc = ptr::null_mut();
            let mut a_desc = ptr::null_mut();
            let mut b_desc = ptr::null_mut();
            let mut c_desc = ptr::null_mut();
            let mut pref = ptr::null_mut();
            let ok = (|| -> Option<CachedLtPlan> {
                if (self.desc_create)(&mut op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != 0 {
                    return None;
                }
                let op_t = CUBLAS_OP_T;
                let op_n = CUBLAS_OP_N;
                if (self.desc_set_attr)(
                    op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    (&op_t as *const c_int).cast(),
                    std::mem::size_of::<c_int>(),
                ) != 0
                {
                    return None;
                }
                if (self.desc_set_attr)(
                    op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    (&op_n as *const c_int).cast(),
                    std::mem::size_of::<c_int>(),
                ) != 0
                {
                    return None;
                }
                if let Some((a_sc, b_sc)) = dummy_scale_ptrs {
                    let sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                    let ap = a_sc as *const c_void;
                    let bp = b_sc as *const c_void;
                    if (self.desc_set_attr)(
                        op_desc,
                        CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                        (&sm as *const c_int).cast(),
                        std::mem::size_of::<c_int>(),
                    ) != 0
                        || (self.desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                            (&sm as *const c_int).cast(),
                            std::mem::size_of::<c_int>(),
                        ) != 0
                        || (self.desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                            (&ap as *const *const c_void).cast(),
                            std::mem::size_of::<*const c_void>(),
                        ) != 0
                        || (self.desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                            (&bp as *const *const c_void).cast(),
                            std::mem::size_of::<*const c_void>(),
                        ) != 0
                    {
                        return None;
                    }
                }
                if (self.layout_create)(&mut a_desc, a_dt, k as u64, n as u64, k as i64) != 0
                    || (self.layout_create)(&mut b_desc, b_dt, k as u64, m as u64, k as i64) != 0
                    || (self.layout_create)(&mut c_desc, c_dt, n as u64, m as u64, out_ld as i64)
                        != 0
                    || (self.pref_create)(&mut pref) != 0
                {
                    return None;
                }
                let ws_max = CUBLASLT_WORKSPACE_BYTES;
                if (self.pref_set_attr)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&ws_max as *const usize).cast(),
                    std::mem::size_of::<usize>(),
                ) != 0
                {
                    return None;
                }
                let mut heur = std::mem::zeroed::<CublasLtMatmulHeuristicResult>();
                let mut returned: c_int = 0;
                if (self.algo_heuristic)(
                    self.handle,
                    op_desc,
                    a_desc,
                    b_desc,
                    c_desc,
                    c_desc,
                    pref,
                    1,
                    &mut heur,
                    &mut returned,
                ) != 0
                    || returned == 0
                    || heur.state != 0
                {
                    return None;
                }
                let _ = (self.pref_destroy)(pref);
                pref = ptr::null_mut();
                Some(CachedLtPlan {
                    op_desc,
                    a_desc,
                    b_desc,
                    c_desc,
                    algo: heur.algo,
                    ws_bytes: heur.workspace_size.min(CUBLASLT_WORKSPACE_BYTES),
                })
            })();
            if ok.is_none() {
                if !pref.is_null() {
                    let _ = (self.pref_destroy)(pref);
                }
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
            ok
        };

        self.plan_cache.lock().unwrap().insert(key, plan);
        plan
    }

    pub fn gemm_fp4(&self, stream: CuStream, spec: &Fp4GemmSpec) -> bool {
        let &Fp4GemmSpec {
            m,
            n,
            k,
            w_u8,
            w_sc_swz,
            x_u8,
            x_sc_swz,
            y_ptr,
            alpha,
            out_f32,
        } = spec;
        if m < 16 || n % 16 != 0 || k % 32 != 0 || w_sc_swz == 0 || x_sc_swz == 0 {
            return false;
        }
        let Some(plan) = self.resolve_plan(
            LtPlanKey {
                m,
                n,
                k,
                out_ld: n,
                out_f32,
                is_fp4: true,
            },
            Some((w_sc_swz, x_sc_swz)),
        ) else {
            self.fp4_fail.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let beta: f32 = 0.0;
        let ap = w_sc_swz as *const c_void;
        let bp = x_sc_swz as *const c_void;
        let ws_ptr = self.workspace_for(stream);
        let _exec_guard = self.exec_mu.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if (self.desc_set_attr)(
                plan.op_desc,
                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                (&ap as *const *const c_void).cast(),
                std::mem::size_of::<*const c_void>(),
            ) != 0
                || (self.desc_set_attr)(
                    plan.op_desc,
                    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    (&bp as *const *const c_void).cast(),
                    std::mem::size_of::<*const c_void>(),
                ) != 0
            {
                self.fp4_fail.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            let ok = (self.matmul)(
                self.handle,
                plan.op_desc,
                (&alpha as *const f32).cast(),
                w_u8 as *const c_void,
                plan.a_desc,
                x_u8 as *const c_void,
                plan.b_desc,
                (&beta as *const f32).cast(),
                y_ptr as *const c_void,
                plan.c_desc,
                y_ptr as *mut c_void,
                plan.c_desc,
                &plan.algo,
                ws_ptr as *mut c_void,
                plan.ws_bytes,
                stream,
            ) == 0;
            if ok {
                self.fp4_ok.fetch_add(1, Ordering::Relaxed);
            } else {
                self.fp4_fail.fetch_add(1, Ordering::Relaxed);
            }
            ok
        }
    }

    pub fn gemm_bf16(&self, stream: CuStream, spec: &Bf16GemmSpec) -> bool {
        let &Bf16GemmSpec {
            m,
            n,
            k,
            out_ld,
            w_bf16,
            x_bf16,
            y_ptr,
            out_f32,
        } = spec;
        if m <= 0 || n <= 0 || k <= 0 || k % 2 != 0 {
            return false;
        }
        let Some(plan) = self.resolve_plan(
            LtPlanKey {
                m,
                n,
                k,
                out_ld: if out_ld > 0 { out_ld } else { n },
                out_f32,
                is_fp4: false,
            },
            None,
        ) else {
            return false;
        };
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let ws_ptr = self.workspace_for(stream);
        let _exec_guard = self.exec_mu.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            (self.matmul)(
                self.handle,
                plan.op_desc,
                (&alpha as *const f32).cast(),
                w_bf16 as *const c_void,
                plan.a_desc,
                x_bf16 as *const c_void,
                plan.b_desc,
                (&beta as *const f32).cast(),
                y_ptr as *const c_void,
                plan.c_desc,
                y_ptr as *mut c_void,
                plan.c_desc,
                &plan.algo,
                ws_ptr as *mut c_void,
                plan.ws_bytes,
                stream,
            ) == 0
        }
    }
}

impl Drop for CublasLt {
    fn drop(&mut self) {
        if let Ok(mut map) = self.plan_cache.lock() {
            for (_, plan_opt) in map.drain() {
                if let Some(p) = plan_opt {
                    unsafe {
                        let _ = (self.layout_destroy)(p.c_desc);
                        let _ = (self.layout_destroy)(p.b_desc);
                        let _ = (self.layout_destroy)(p.a_desc);
                        let _ = (self.desc_destroy)(p.op_desc);
                    }
                }
            }
        }
        unsafe {
            let _ = (self.destroy)(self.handle);
        }
    }
}

pub struct CudaDriver {
    _lib: *mut c_void,
    pub device: CuDevice,
    pub ctx: CuContext,
    pub main_stream: CuStream,
    module: CuModule,
    funcs: HashMap<String, CuFunction>,

    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_ctx_set_limit: FnCuCtxSetLimit,
    cu_module_unload: Option<FnCuModuleUnload>,
    cu_primary_ctx_release: Option<FnCuDevicePrimaryCtxRelease>,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_func_set_attribute: Option<FnCuFuncSetAttribute>,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_stream_set_attribute: Option<FnCuStreamSetAttribute>,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_mem_host_alloc: Option<FnCuMemHostAlloc>,
    cu_mem_free_host: Option<FnCuMemFreeHost>,
    cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    cu_memcpy_dtod_async: FnCuMemcpyDtoDAsync,
    cu_memset_d8_async: FnCuMemsetD8Async,
    cu_launch_kernel: FnCuLaunchKernel,

    cu_mem_get_granularity: Option<FnCuMemGetAllocGranularity>,
    cu_mem_create: Option<FnCuMemCreate>,
    cu_mem_release: Option<FnCuMemRelease>,
    cu_mem_address_reserve: Option<FnCuMemAddressReserve>,
    cu_mem_address_free: Option<FnCuMemAddressFree>,
    cu_mem_map: Option<FnCuMemMap>,
    cu_mem_unmap: Option<FnCuMemUnmap>,
    cu_mem_set_access: Option<FnCuMemSetAccess>,

    cu_device_get_dev_resource: Option<FnCuDeviceGetDevResource>,
    cu_dev_sm_split: Option<FnCuDevSmResourceSplitByCount>,
    cu_dev_res_gen_desc: Option<FnCuDevResourceGenerateDesc>,
    cu_green_ctx_create: Option<FnCuGreenCtxCreate>,
    cu_green_ctx_destroy: Option<FnCuGreenCtxDestroy>,
    cu_green_ctx_stream_create: Option<FnCuGreenCtxStreamCreate>,

    cu_stream_begin_capture: Option<FnCuStreamBeginCapture>,
    cu_stream_end_capture: Option<FnCuStreamEndCapture>,
    cu_graph_instantiate: Option<FnCuGraphInstantiateWithFlags>,
    cu_graph_launch: Option<FnCuGraphLaunch>,
    cu_graph_destroy: Option<FnCuGraphDestroy>,
    cu_graph_exec_destroy: Option<FnCuGraphExecDestroy>,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl CudaDriver {
    pub fn init(cubin_path: impl AsRef<Path>) -> Result<Self> {
        let lib_name = CString::new("libcuda.so.1")?;
        let lib = unsafe { dlopen(lib_name.as_ptr(), RTLD_LAZY) };
        if lib.is_null() {
            bail!("failed to dlopen libcuda.so.1");
        }
        unsafe {
            let cu_init: FnCuInit = load_sym(lib, "cuInit")?;
            let cu_device_get: FnCuDeviceGet = load_sym(lib, "cuDeviceGet")?;
            let cu_primary_set_flags: Option<unsafe extern "C" fn(CuDevice, c_uint) -> CuResult> =
                try_load_sym(lib, "cuDevicePrimaryCtxSetFlags_v2")
                    .or_else(|| try_load_sym(lib, "cuDevicePrimaryCtxSetFlags"));
            let cu_primary_retain: FnCuDevicePrimaryCtxRetain =
                load_sym(lib, "cuDevicePrimaryCtxRetain")?;
            let cu_ctx_set_current: FnCuCtxSetCurrent = load_sym(lib, "cuCtxSetCurrent")?;
            let cu_ctx_set_limit: FnCuCtxSetLimit = load_sym(lib, "cuCtxSetLimit")?;
            let cu_module_load: FnCuModuleLoad = load_sym(lib, "cuModuleLoad")?;
            let cu_module_get_function: FnCuModuleGetFunction =
                load_sym(lib, "cuModuleGetFunction")?;
            let cu_stream_create: FnCuStreamCreate = load_sym(lib, "cuStreamCreate")?;
            let cu_stream_destroy: FnCuStreamDestroy = load_sym(lib, "cuStreamDestroy_v2")
                .or_else(|_| load_sym(lib, "cuStreamDestroy"))?;
            let cu_stream_synchronize: FnCuStreamSynchronize =
                load_sym(lib, "cuStreamSynchronize")?;
            let cu_stream_set_attribute = try_load_sym(lib, "cuStreamSetAttribute");
            let cu_mem_alloc: FnCuMemAlloc =
                load_sym(lib, "cuMemAlloc_v2").or_else(|_| load_sym(lib, "cuMemAlloc"))?;
            let cu_mem_free: FnCuMemFree =
                load_sym(lib, "cuMemFree_v2").or_else(|_| load_sym(lib, "cuMemFree"))?;
            let cu_memcpy_htod_async: FnCuMemcpyHtoDAsync = load_sym(lib, "cuMemcpyHtoDAsync_v2")
                .or_else(|_| load_sym(lib, "cuMemcpyHtoDAsync"))?;
            let cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync = load_sym(lib, "cuMemcpyDtoHAsync_v2")
                .or_else(|_| load_sym(lib, "cuMemcpyDtoHAsync"))?;
            let cu_memcpy_dtod_async: FnCuMemcpyDtoDAsync = load_sym(lib, "cuMemcpyDtoDAsync_v2")
                .or_else(|_| load_sym(lib, "cuMemcpyDtoDAsync"))?;
            let cu_memset_d8_async: FnCuMemsetD8Async = load_sym(lib, "cuMemsetD8Async")?;
            let cu_launch_kernel: FnCuLaunchKernel = load_sym(lib, "cuLaunchKernel")?;

            check_cu("cuInit", cu_init(0))?;
            let mut device: CuDevice = 0;
            check_cu("cuDeviceGet", cu_device_get(&mut device, 0))?;
            if let Some(f) = cu_primary_set_flags {
                let _ = f(device, 0x02);
            }
            let mut ctx: CuContext = ptr::null_mut();
            check_cu("cuDevicePrimaryCtxRetain", cu_primary_retain(&mut ctx, device))?;
            check_cu("cuCtxSetCurrent", cu_ctx_set_current(ctx))?;

            let mut main_stream: CuStream = ptr::null_mut();
            check_cu(
                "cuStreamCreate",
                cu_stream_create(&mut main_stream, CU_STREAM_NON_BLOCKING),
            )?;

            let c_path = CString::new(
                cubin_path
                    .as_ref()
                    .to_str()
                    .context("non-utf8 cubin path")?,
            )?;
            let mut module: CuModule = ptr::null_mut();
            check_cu("cuModuleLoad", cu_module_load(&mut module, c_path.as_ptr()))?;

            let mut drv = Self {
                _lib: lib,
                device,
                ctx,
                main_stream,
                module,
                funcs: HashMap::new(),
                cu_ctx_set_current,
                cu_ctx_set_limit,
                cu_module_unload: try_load_sym(lib, "cuModuleUnload"),
                cu_primary_ctx_release: try_load_sym(lib, "cuDevicePrimaryCtxRelease_v2")
                    .or_else(|| try_load_sym(lib, "cuDevicePrimaryCtxRelease")),
                cu_module_get_function,
                cu_func_set_attribute: try_load_sym(lib, "cuFuncSetAttribute"),
                cu_stream_destroy,
                cu_stream_synchronize,
                cu_stream_set_attribute,
                cu_mem_alloc,
                cu_mem_free,
                cu_mem_host_alloc: try_load_sym(lib, "cuMemHostAlloc"),
                cu_mem_free_host: try_load_sym(lib, "cuMemFreeHost"),
                cu_memcpy_htod_async,
                cu_memcpy_dtoh_async,
                cu_memcpy_dtod_async,
                cu_memset_d8_async,
                cu_launch_kernel,
                cu_mem_get_granularity: try_load_sym(lib, "cuMemGetAllocationGranularity"),
                cu_mem_create: try_load_sym(lib, "cuMemCreate"),
                cu_mem_release: try_load_sym(lib, "cuMemRelease"),
                cu_mem_address_reserve: try_load_sym(lib, "cuMemAddressReserve"),
                cu_mem_address_free: try_load_sym(lib, "cuMemAddressFree"),
                cu_mem_map: try_load_sym(lib, "cuMemMap"),
                cu_mem_unmap: try_load_sym(lib, "cuMemUnmap"),
                cu_mem_set_access: try_load_sym(lib, "cuMemSetAccess"),
                cu_device_get_dev_resource: try_load_sym(lib, "cuDeviceGetDevResource"),
                cu_dev_sm_split: try_load_sym(lib, "cuDevSmResourceSplitByCount"),
                cu_dev_res_gen_desc: try_load_sym(lib, "cuDevResourceGenerateDesc"),
                cu_green_ctx_create: try_load_sym(lib, "cuGreenCtxCreate"),
                cu_green_ctx_destroy: try_load_sym(lib, "cuGreenCtxDestroy"),
                cu_green_ctx_stream_create: try_load_sym(lib, "cuGreenCtxStreamCreate"),
                cu_stream_begin_capture: try_load_sym(lib, "cuStreamBeginCapture_v2")
                    .or_else(|| try_load_sym(lib, "cuStreamBeginCapture")),
                cu_stream_end_capture: try_load_sym(lib, "cuStreamEndCapture"),
                cu_graph_instantiate: try_load_sym(lib, "cuGraphInstantiateWithFlags"),
                cu_graph_launch: try_load_sym(lib, "cuGraphLaunch"),
                cu_graph_destroy: try_load_sym(lib, "cuGraphDestroy"),
                cu_graph_exec_destroy: try_load_sym(lib, "cuGraphExecDestroy"),
            };

            for name in [
                "nc_embed_to_wide_streams",
                "nc_embed_single",
                "nc_embed_single_at",
                "nc_copy_slot_hidden",
                "nc_wide_read_dual_rmsnorm",
                "nc_wide_write_and_read",
                "nc_wide_write_and_dual_read",
                "nc_rmsnorm_bf16",
                "nc_residual_add_rmsnorm_bf16",
                "nc_mtp_fuse_eh",
                "nc_layernorm_bf16",
                "nc_clamped_relu2_bf16",
                "nc_quantize_bf16_to_nvfp4_swz",
                "nc_gemv_nvfp4_bf16_b1",
                "nc_gemv_nvfp4_bf16_b2",
                "nc_gemv_nvfp4_bf16_b4",
                "nc_gemv_nvfp4_bf16_b8",
                "nc_gemv_nvfp4_k3072_b1",
                "nc_gemv_nvfp4_k3072_b2",
                "nc_gemv_nvfp4_k3072_b4",
                "nc_gemv_nvfp4_k3072_b8",
                "nc_gemv_nvfp4_k3072_relu2_b1",
                "nc_gemv_nvfp4_k3072_relu2_b2",
                "nc_gemv_nvfp4_k3072_relu2_b4",
                "nc_gemv_nvfp4_k3072_relu2_b8",
                "nc_gemv_nvfp4_k1536_b1",
                "nc_gemv_nvfp4_k1536_b2",
                "nc_gemv_nvfp4_k1536_b4",
                "nc_gemv_nvfp4_k1536_b8",
                "nc_gemv_nvfp4_k768_b1",
                "nc_gemv_nvfp4_k768_b2",
                "nc_gemv_nvfp4_k768_b4",
                "nc_gemv_nvfp4_k768_b8",
                "nc_gemv_nvfp4_f32_b1",
                "nc_gemv_nvfp4_f32_b4",
                "nc_gemv_bf16_to_bf16",
                "nc_gemv_bf16_to_f32",
                "nc_lm_head_fp8_b1",
                "nc_lm_head_fp8_b2",
                "nc_lm_head_fp8_b4",
                "nc_lm_head_fp8_b8",
                "nc_lm_head_bnb_finalize",
                "nc_lm_head_q2_prep",
                "nc_lm_head_q2_eval_seeds",
                "nc_lm_head_q2_filter_ub",
                "nc_lm_head_q2_eval_cands",
                "nc_lm_head_build_r4_bnb",
                "nc_lm_head_r4_scan_b1",
                "nc_lm_head_r4_scan_b2",
                "nc_lm_head_r4_scan_b4",
                "nc_lm_head_r4_filter_minp",
                "nc_lm_head_r4_eval_minp_cands",
                "nc_dequant_nvfp4_to_bf16",
                "nc_dequant_fp8_block32_to_bf16",
                "nc_argmax_stage1_f32",
                "nc_argmax_stage2_f32",
                "nc_sample_stage1_top4",
                "nc_sample_stage2_256",
                "nc_gdp_conv1d_silu",
                "nc_gdp_recurrence",
                "nc_gdp_ssm_commit_all32",
                "nc_gdp_conv_commit_all32",
                "nc_gdp_o_norm_gated",
                "nc_dsa_write_kv_fp8",
                "nc_dsa_write_kv_bf16",
                "nc_dsa_idx_k_norm_write_fp8",
                "nc_dsa_indexer_score_fp8",
                "nc_dsa_indexer_score_fp8_tiled32",
                "nc_dsa_topk_select_2048",
                "nc_dsa_mqa_splitk_fp8",
                "nc_dsa_mqa_splitk_bf16",
                "nc_dsa_mqa_fused16_fp8",
                "nc_dsa_mqa_fused16_bf16",
                "nc_dsa_splitk_merge",
                "nc_moe_topk10_from_logits",
                "nc_moe_nvfp4_w1_decode",
                "nc_moe_group_pairs",
                "nc_moe_nvfp4_w1_grouped",
                "nc_moe_nvfp4_w1_grouped_b16",
                "nc_f32_to_rmsnorm_bf16",
                "nc_transpose_w2_nvfp4_col_major",
                "nc_moe_nvfp4_w2_colmajor_sparse",
                "nc_moe_nvfp4_w2_colmajor_grouped_b16",
            ] {
                let c_name = CString::new(name)?;
                let mut f: CuFunction = ptr::null_mut();
                check_cu(
                    name,
                    (drv.cu_module_get_function)(&mut f, drv.module, c_name.as_ptr()),
                )?;
                drv.funcs.insert(name.to_string(), f);
            }

            Ok(drv)
        }
    }

    pub fn make_current(&self) -> Result<()> {
        check_cu("cuCtxSetCurrent", unsafe { (self.cu_ctx_set_current)(self.ctx) })
    }

    pub fn func(&self, name: &str) -> CuFunction {
        *self
            .funcs
            .get(name)
            .unwrap_or_else(|| panic!("unknown CUDA kernel {name}"))
    }

    pub fn set_func_max_dynamic_smem(&self, func: CuFunction, bytes: usize) -> Result<()> {
        let f = self
            .cu_func_set_attribute
            .context("cuFuncSetAttribute unavailable for >48 KiB dynamic shared memory")?;
        check_cu("cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)", unsafe {
            f(
                func,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                i32::try_from(bytes).context("dynamic smem bytes overflow i32")?,
            )
        })
    }

    pub fn alloc(&self, bytes: usize) -> Result<CuDevicePtr> {
        let mut p: CuDevicePtr = 0;
        check_cu("cuMemAlloc", unsafe { (self.cu_mem_alloc)(&mut p, bytes.max(256)) })?;
        Ok(p)
    }

    pub fn free(&self, ptr: CuDevicePtr) {
        if ptr != 0 {
            let _ = unsafe { (self.cu_mem_free)(ptr) };
        }
    }

    pub fn alloc_pinned_host(&self, bytes: usize) -> Option<*mut u8> {
        let f = self.cu_mem_host_alloc?;
        let mut ptr = ptr::null_mut();
        let rc = unsafe { f(&mut ptr, bytes, 0) };
        if rc == 0 && !ptr.is_null() {
            Some(ptr.cast())
        } else {
            None
        }
    }

    pub fn free_pinned_host(&self, ptr: *mut u8) {
        if !ptr.is_null()
            && let Some(f) = self.cu_mem_free_host
        {
            unsafe {
                let _ = f(ptr.cast());
            }
        }
    }

    pub fn vmm_reserve_and_map(&self, reserve_bytes: usize, initial_bytes: usize) -> Result<VmmSlab> {
        let (Some(get_gran), Some(create), Some(reserve), Some(map), Some(set_acc)) = (
            self.cu_mem_get_granularity,
            self.cu_mem_create,
            self.cu_mem_address_reserve,
            self.cu_mem_map,
            self.cu_mem_set_access,
        ) else {
            let p = self.alloc(reserve_bytes)?;
            return Ok(VmmSlab {
                base_ptr: p,
                reserved_bytes: reserve_bytes,
                mapped_bytes: reserve_bytes,
                granularity: 2 * 1024 * 1024,
                handles: Vec::new(),
            });
        };

        let prop = CuMemAllocationProp {
            alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: 0,
            location: CuMemLocation {
                loc_type: CU_MEM_LOCATION_TYPE_DEVICE,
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
            get_gran(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
        })?;
        let gran = gran.max(2 * 1024 * 1024);
        let res_aligned = reserve_bytes.div_ceil(gran) * gran;
        let mut base_ptr: CuDevicePtr = 0;
        check_cu("cuMemAddressReserve", unsafe {
            reserve(&mut base_ptr, res_aligned, gran, 0, 0)
        })?;

        let mut slab = VmmSlab {
            base_ptr,
            reserved_bytes: res_aligned,
            mapped_bytes: 0,
            granularity: gran,
            handles: Vec::new(),
        };
        let init_aligned = initial_bytes.div_ceil(gran) * gran;
        if init_aligned > 0 {
            self.vmm_grow(&mut slab, init_aligned, &prop, create, map, set_acc)?;
        }
        Ok(slab)
    }

    pub fn vmm_ensure_mapped(&self, slab: &mut VmmSlab, target_bytes: usize) -> Result<()> {
        if target_bytes <= slab.mapped_bytes {
            return Ok(());
        }
        let (Some(create), Some(map), Some(set_acc)) =
            (self.cu_mem_create, self.cu_mem_map, self.cu_mem_set_access)
        else {
            return Ok(());
        };
        let prop = CuMemAllocationProp {
            alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: 0,
            location: CuMemLocation {
                loc_type: CU_MEM_LOCATION_TYPE_DEVICE,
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
        let aligned = target_bytes.div_ceil(slab.granularity) * slab.granularity;
        self.vmm_grow(slab, aligned, &prop, create, map, set_acc)
    }

    fn vmm_grow(
        &self,
        slab: &mut VmmSlab,
        target_aligned: usize,
        prop: &CuMemAllocationProp,
        create: FnCuMemCreate,
        map: FnCuMemMap,
        set_acc: FnCuMemSetAccess,
    ) -> Result<()> {
        let target = target_aligned.min(slab.reserved_bytes);
        if target <= slab.mapped_bytes {
            return Ok(());
        }
        const MAX_CHUNK: usize = 256 * 1024 * 1024;
        let acc = CuMemAccessDesc {
            location: CuMemLocation {
                loc_type: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.device,
            },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        while slab.mapped_bytes < target {
            let delta = (target - slab.mapped_bytes).min(MAX_CHUNK);
            let mut h: CuMemGenericAllocationHandle = 0;
            check_cu("cuMemCreate", unsafe { create(&mut h, delta, prop, 0) })?;
            let addr = slab.base_ptr + slab.mapped_bytes as u64;
            check_cu("cuMemMap", unsafe { map(addr, delta, 0, h, 0) })?;
            check_cu("cuMemSetAccess", unsafe { set_acc(addr, delta, &acc, 1) })?;
            slab.handles.push((h, delta));
            slab.mapped_bytes += delta;
        }
        Ok(())
    }

    pub fn free_vmm_slab(&self, mut slab: VmmSlab) {
        if slab.handles.is_empty() {
            self.free(slab.base_ptr);
            return;
        }
        if let (Some(unmap), Some(release), Some(addr_free)) = (
            self.cu_mem_unmap,
            self.cu_mem_release,
            self.cu_mem_address_free,
        ) {
            unsafe {
                let _ = unmap(slab.base_ptr, slab.mapped_bytes);
                for (h, _) in slab.handles.drain(..) {
                    let _ = release(h);
                }
                let _ = addr_free(slab.base_ptr, slab.reserved_bytes);
            }
        }
    }

    pub fn create_green_ctx_pair(&self, ladder: Gb10GreenCtxLadder) -> Result<GreenCtxPair> {
        let (compute_sms, decode_sms) = ladder.sm_split();
        if decode_sms == 0 {
            bail!("ladder {} is not a split rung", ladder.label());
        }
        let (Some(get_res), Some(split_sm), Some(gen_desc), Some(create_gc), Some(create_stream)) = (
            self.cu_device_get_dev_resource,
            self.cu_dev_sm_split,
            self.cu_dev_res_gen_desc,
            self.cu_green_ctx_create,
            self.cu_green_ctx_stream_create,
        ) else {
            bail!("CUDA 13.0 Green Context symbols unavailable");
        };

        let mut total_res = CuDevResource::zeroed();
        check_cu("cuDeviceGetDevResource", unsafe {
            get_res(self.device, &mut total_res, CU_DEV_RESOURCE_TYPE_SM)
        })?;
        let mut decode_res = CuDevResource::zeroed();
        let mut compute_res = CuDevResource::zeroed();
        let mut nb_groups: c_uint = 1;
        check_cu("cuDevSmResourceSplitByCount", unsafe {
            split_sm(
                &mut decode_res,
                &mut nb_groups,
                &total_res,
                &mut compute_res,
                0,
                decode_sms as c_uint,
            )
        })?;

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
        check_cu("cuGreenCtxCreate(compute)", unsafe {
            create_gc(&mut compute_ctx, compute_desc, self.device, CU_GREEN_CTX_DEFAULT_STREAM)
        })?;

        let mut decode_stream: CuStream = ptr::null_mut();
        let mut compute_stream: CuStream = ptr::null_mut();
        check_cu("cuGreenCtxStreamCreate(decode)", unsafe {
            create_stream(&mut decode_stream, decode_ctx, CU_STREAM_NON_BLOCKING, 0)
        })?;
        check_cu("cuGreenCtxStreamCreate(compute)", unsafe {
            create_stream(&mut compute_stream, compute_ctx, CU_STREAM_NON_BLOCKING, 0)
        })?;

        tracing::info!(
            ladder = ladder.label(),
            compute_sms,
            decode_sms,
            "created GB10 Green Context Split-SM pair"
        );
        Ok(GreenCtxPair {
            compute_ctx,
            decode_ctx,
            compute_stream,
            decode_stream,
        })
    }

    pub fn destroy_green_ctx_pair(&self, pair: GreenCtxPair) {
        unsafe {
            let _ = (self.cu_stream_destroy)(pair.compute_stream);
            let _ = (self.cu_stream_destroy)(pair.decode_stream);
            if let Some(destroy_gc) = self.cu_green_ctx_destroy {
                let _ = destroy_gc(pair.compute_ctx);
                let _ = destroy_gc(pair.decode_ctx);
            }
        }
    }

    pub fn set_l2_persist_limit(&self, bytes: usize) {
        let clamped = bytes.min(MAX_L2_PERSIST_BYTES);
        let _ = unsafe { (self.cu_ctx_set_limit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped) };
    }

    pub fn set_stream_l2_persist(&self, stream: CuStream, base_ptr: CuDevicePtr, num_bytes: usize) {
        let Some(set_attr) = self.cu_stream_set_attribute else {
            return;
        };
        let clamped = num_bytes.min(MAX_L2_PERSIST_BYTES);
        let mut val = CuStreamAttrValue { _pad: [0; 8] };
        val.access_policy_window = if clamped == 0 || base_ptr == 0 {
            CuAccessPolicyWindow {
                base_ptr: ptr::null_mut(),
                num_bytes: 0,
                hit_ratio: 0.0,
                hit_prop: CU_ACCESS_PROPERTY_NORMAL,
                miss_prop: CU_ACCESS_PROPERTY_NORMAL,
            }
        } else {
            CuAccessPolicyWindow {
                base_ptr: base_ptr as *mut c_void,
                num_bytes: clamped,
                hit_ratio: 1.0,
                hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
                miss_prop: CU_ACCESS_PROPERTY_NORMAL,
            }
        };
        let _ = unsafe { set_attr(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val) };
    }

    pub fn set_stream_streaming_gate(&self, stream: CuStream, base_ptr: CuDevicePtr, enable: bool) {
        let Some(set_attr) = self.cu_stream_set_attribute else {
            return;
        };
        let mut val = CuStreamAttrValue { _pad: [0; 8] };
        val.access_policy_window = if enable && base_ptr != 0 {
            CuAccessPolicyWindow {
                base_ptr: base_ptr as *mut c_void,
                num_bytes: STREAMING_WINDOW_BYTES,
                hit_ratio: 1.0,
                hit_prop: CU_ACCESS_PROPERTY_STREAMING,
                miss_prop: CU_ACCESS_PROPERTY_STREAMING,
            }
        } else {
            CuAccessPolicyWindow {
                base_ptr: ptr::null_mut(),
                num_bytes: 0,
                hit_ratio: 0.0,
                hit_prop: CU_ACCESS_PROPERTY_NORMAL,
                miss_prop: CU_ACCESS_PROPERTY_NORMAL,
            }
        };
        let _ = unsafe { set_attr(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &val) };
    }

    pub fn sync_stream(&self, stream: CuStream) -> Result<()> {
        check_cu("cuStreamSynchronize", unsafe {
            (self.cu_stream_synchronize)(stream)
        })
    }

    pub fn begin_capture(&self, stream: CuStream) -> Result<()> {
        let f = self
            .cu_stream_begin_capture
            .context("cuStreamBeginCapture unavailable")?;
        check_cu("cuStreamBeginCapture", unsafe {
            f(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        })
    }

    pub fn end_capture_instantiate(&self, stream: CuStream) -> Result<CuGraphExec> {
        let end_f = self
            .cu_stream_end_capture
            .context("cuStreamEndCapture unavailable")?;
        let inst_f = self
            .cu_graph_instantiate
            .context("cuGraphInstantiateWithFlags unavailable")?;
        let mut graph: CuGraph = ptr::null_mut();
        check_cu("cuStreamEndCapture", unsafe { end_f(stream, &mut graph) })?;
        let mut exec: CuGraphExec = ptr::null_mut();
        let rc = unsafe { inst_f(&mut exec, graph, 0) };
        if let Some(destroy_g) = self.cu_graph_destroy {
            unsafe {
                let _ = destroy_g(graph);
            }
        }
        check_cu("cuGraphInstantiateWithFlags", rc)?;
        Ok(exec)
    }

    pub fn launch_graph(&self, exec: CuGraphExec, stream: CuStream) -> Result<()> {
        let f = self.cu_graph_launch.context("cuGraphLaunch unavailable")?;
        check_cu("cuGraphLaunch", unsafe { f(exec, stream) })
    }

    pub fn destroy_graph_exec(&self, exec: CuGraphExec) {
        if !exec.is_null()
            && let Some(f) = self.cu_graph_exec_destroy
        {
            unsafe {
                let _ = f(exec);
            }
        }
    }

    pub fn htod_async(&self, dst: CuDevicePtr, src: &[u8], stream: CuStream) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        check_cu("cuMemcpyHtoDAsync", unsafe {
            (self.cu_memcpy_htod_async)(dst, src.as_ptr().cast(), src.len(), stream)
        })
    }

    pub fn dtoh_async(&self, dst: &mut [u8], src: CuDevicePtr, stream: CuStream) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        check_cu("cuMemcpyDtoHAsync", unsafe {
            (self.cu_memcpy_dtoh_async)(dst.as_mut_ptr().cast(), src, dst.len(), stream)
        })
    }

    pub fn dtod_async(
        &self,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        nbytes: usize,
        stream: CuStream,
    ) -> Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyDtoDAsync", unsafe {
            (self.cu_memcpy_dtod_async)(dst, src, nbytes, stream)
        })
    }

    pub fn memset_async(&self, dst: CuDevicePtr, val: u8, nbytes: usize, stream: CuStream) -> Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        check_cu("cuMemsetD8Async", unsafe {
            (self.cu_memset_d8_async)(dst, val, nbytes, stream)
        })
    }

    pub fn launch(
        &self,
        func: CuFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        check_cu("cuLaunchKernel", unsafe {
            (self.cu_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem_bytes,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        })
    }
}

impl Drop for CudaDriver {
    fn drop(&mut self) {
        unsafe {
            if !self.ctx.is_null() {
                let _ = (self.cu_ctx_set_current)(self.ctx);
            }
            if !self.main_stream.is_null() {
                let _ = (self.cu_stream_destroy)(self.main_stream);
                self.main_stream = ptr::null_mut();
            }
            if !self.module.is_null()
                && let Some(unload) = self.cu_module_unload
            {
                let _ = unload(self.module);
                self.module = ptr::null_mut();
            }
            if let Some(release) = self.cu_primary_ctx_release {
                let _ = release(self.device);
            }
            self.ctx = ptr::null_mut();
            if !self._lib.is_null() {
                let _ = dlclose(self._lib);
                self._lib = ptr::null_mut();
            }
        }
    }
}
