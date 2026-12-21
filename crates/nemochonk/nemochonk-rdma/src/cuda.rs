use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::ptr;

use crate::TpError;

const RTLD_LAZY: c_int = 1;
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;

pub type CuResult = c_int;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut c_int, c_int) -> CuResult;
type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut *mut c_void, c_int) -> CuResult;
type FnCuDevicePrimaryCtxRelease = unsafe extern "C" fn(c_int) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "C" fn(*mut c_void) -> CuResult;
type FnCuCtxGetCurrent = unsafe extern "C" fn(*mut *mut c_void) -> CuResult;
type FnCuModuleLoad = unsafe extern "C" fn(*mut CuModule, *const c_char) -> CuResult;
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
type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult;
type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CuResult;
type FnCuMemHostGetDevicePointer =
    unsafe extern "C" fn(*mut u64, *mut c_void, c_uint) -> CuResult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut u64, usize) -> CuResult;
type FnCuMemFree = unsafe extern "C" fn(u64) -> CuResult;
type FnCuMemsetD8 = unsafe extern "C" fn(u64, u8, usize) -> CuResult;
type FnCuMemcpyHtoD = unsafe extern "C" fn(u64, *const c_void, usize) -> CuResult;

fn sym<T>(lib: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = unsafe { dlsym(lib, c.as_ptr()) };
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
}

pub struct DeviceAlloc {
    pub ptr: u64,
    free_fn: Option<FnCuMemFree>,
}

unsafe impl Send for DeviceAlloc {}
unsafe impl Sync for DeviceAlloc {}

impl Drop for DeviceAlloc {
    fn drop(&mut self) {
        if let Some(f) = self.free_fn.take()
            && self.ptr != 0
        {
            unsafe {
                f(self.ptr);
            }
        }
    }
}

pub struct HostMapped {
    pub ptr: *mut c_void,
    pub dev_ptr: u64,
    free_fn: Option<FnCuMemFreeHost>,
}

unsafe impl Send for HostMapped {}
unsafe impl Sync for HostMapped {}

impl Drop for HostMapped {
    fn drop(&mut self) {
        if let Some(f) = self.free_fn.take()
            && !self.ptr.is_null()
        {
            unsafe {
                f(self.ptr);
            }
        }
    }
}

pub struct Cuda {
    _lib: *mut c_void,
    module: CuModule,
    fn_allreduce: CuFunction,
    fn_fused: CuFunction,
    fn_fused_wire_bf16: CuFunction,
    fn_rmsnorm: CuFunction,
    fn_fp8_blk32: CuFunction,
    fn_fp8_blk32_bf16: CuFunction,
    fn_fp8_blk32_f32_to_bf16: CuFunction,
    fn_allgather: CuFunction,
    fn_allgather_rows: CuFunction,
    fn_allgather_inline: CuFunction,
    cu_module_unload: FnCuModuleUnload,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_mem_host_alloc: FnCuMemHostAlloc,
    cu_mem_free_host: FnCuMemFreeHost,
    cu_mem_host_get_dev: FnCuMemHostGetDevicePointer,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_memset_d8: FnCuMemsetD8,
    cu_memcpy_htod: FnCuMemcpyHtoD,
    owned_device: Option<c_int>,
    cu_device_primary_ctx_release: Option<FnCuDevicePrimaryCtxRelease>,
}

unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

fn check_cu(name: &str, rc: CuResult) -> Result<(), TpError> {
    if rc == 0 {
        Ok(())
    } else {
        Err(TpError::Cuda {
            op: name.to_string(),
            code: rc,
        })
    }
}

pub enum LaunchOp {
    Allreduce {
        data_addr: u64,
        numel: u64,
        is_f32: bool,
        grid_blocks: u32,
    },
    Fused {
        dst_addr: u64,
        src_addr: u64,
        numel: u64,
        grid_blocks: u32,
    },
    FusedWireBf16 {
        dst_addr: u64,
        src_addr: u64,
        numel: u64,
        grid_blocks: u32,
    },
    Rmsnorm {
        dst_addr: u64,
        src_addr: u64,
        norm_w_addr: u64,
        rows: u64,
        dim: u64,
        eps: f32,
        is_src_f32: bool,
        grid_blocks: u32,
    },
    Fp8Blk32 {
        dst_addr: u64,
        src_addr: u64,
        numel: u64,
        grid_blocks: u32,
    },
    Fp8Blk32Bf16 {
        dst_addr: u64,
        src_addr: u64,
        numel: u64,
        grid_blocks: u32,
    },
    Fp8Blk32F32ToBf16 {
        dst_addr: u64,
        src_addr: u64,
        numel: u64,
        grid_blocks: u32,
    },
    Allgather {
        dst_addr: u64,
        src_addr: u64,
        numel: u64,
        rank: i32,
        grid_blocks: u32,
    },
    AllgatherRows {
        dst_addr: u64,
        src_addr: u64,
        rows: u64,
        local_cols: u64,
        rank: i32,
        grid_blocks: u32,
    },
    AllgatherInline {
        dst_addr: u64,
        src_addr: u64,
        bytes_per_rank: u64,
        rank: i32,
    },
}

pub struct LaunchParams {
    pub stream: CuStream,
    pub block_threads: u32,
    pub op: LaunchOp,
    pub ctrl_addr: u64,
    pub send_addr: u64,
    pub recv_addr: u64,
    pub devctrl_addr: u64,
    pub slot_stride: u64,
}

impl Cuda {
    pub fn load(cubin_path: &std::path::Path) -> Result<Self, TpError> {
        let lib_name = CString::new("libcuda.so.1").unwrap();
        let lib = unsafe { dlopen(lib_name.as_ptr(), RTLD_LAZY) };
        if lib.is_null() {
            return Err(TpError::CudaUnavailable(
                "failed to dlopen libcuda.so.1".into(),
            ));
        }
        let cu_init: FnCuInit =
            sym(lib, "cuInit").ok_or_else(|| TpError::CudaUnavailable("cuInit".into()))?;
        let cu_device_get: FnCuDeviceGet =
            sym(lib, "cuDeviceGet").ok_or_else(|| TpError::CudaUnavailable("cuDeviceGet".into()))?;
        let cu_primary_retain: FnCuDevicePrimaryCtxRetain = sym(lib, "cuDevicePrimaryCtxRetain")
            .ok_or_else(|| TpError::CudaUnavailable("cuDevicePrimaryCtxRetain".into()))?;
        let cu_primary_release: Option<FnCuDevicePrimaryCtxRelease> =
            sym(lib, "cuDevicePrimaryCtxRelease");
        let cu_ctx_set: FnCuCtxSetCurrent = sym(lib, "cuCtxSetCurrent")
            .ok_or_else(|| TpError::CudaUnavailable("cuCtxSetCurrent".into()))?;
        let cu_ctx_get: FnCuCtxGetCurrent = sym(lib, "cuCtxGetCurrent")
            .ok_or_else(|| TpError::CudaUnavailable("cuCtxGetCurrent".into()))?;
        let cu_module_load: FnCuModuleLoad = sym(lib, "cuModuleLoad")
            .ok_or_else(|| TpError::CudaUnavailable("cuModuleLoad".into()))?;
        let cu_module_unload: FnCuModuleUnload = sym(lib, "cuModuleUnload")
            .ok_or_else(|| TpError::CudaUnavailable("cuModuleUnload".into()))?;
        let cu_module_get_function: FnCuModuleGetFunction = sym(lib, "cuModuleGetFunction")
            .ok_or_else(|| TpError::CudaUnavailable("cuModuleGetFunction".into()))?;
        let cu_launch_kernel: FnCuLaunchKernel = sym(lib, "cuLaunchKernel")
            .ok_or_else(|| TpError::CudaUnavailable("cuLaunchKernel".into()))?;
        let cu_mem_host_alloc: FnCuMemHostAlloc = sym(lib, "cuMemHostAlloc")
            .ok_or_else(|| TpError::CudaUnavailable("cuMemHostAlloc".into()))?;
        let cu_mem_free_host: FnCuMemFreeHost = sym(lib, "cuMemFreeHost")
            .ok_or_else(|| TpError::CudaUnavailable("cuMemFreeHost".into()))?;
        let cu_mem_host_get_dev: FnCuMemHostGetDevicePointer =
            sym(lib, "cuMemHostGetDevicePointer_v2")
                .or_else(|| sym(lib, "cuMemHostGetDevicePointer"))
                .ok_or_else(|| TpError::CudaUnavailable("cuMemHostGetDevicePointer".into()))?;
        let cu_mem_alloc: FnCuMemAlloc =
            sym(lib, "cuMemAlloc_v2")
                .or_else(|| sym(lib, "cuMemAlloc"))
                .ok_or_else(|| TpError::CudaUnavailable("cuMemAlloc".into()))?;
        let cu_mem_free: FnCuMemFree =
            sym(lib, "cuMemFree_v2")
                .or_else(|| sym(lib, "cuMemFree"))
                .ok_or_else(|| TpError::CudaUnavailable("cuMemFree".into()))?;
        let cu_memset_d8: FnCuMemsetD8 =
            sym(lib, "cuMemsetD8_v2")
                .or_else(|| sym(lib, "cuMemsetD8"))
                .ok_or_else(|| TpError::CudaUnavailable("cuMemsetD8".into()))?;
        let cu_memcpy_htod: FnCuMemcpyHtoD =
            sym(lib, "cuMemcpyHtoD_v2")
                .or_else(|| sym(lib, "cuMemcpyHtoD"))
                .ok_or_else(|| TpError::CudaUnavailable("cuMemcpyHtoD".into()))?;

        unsafe {
            let _ = cu_init(0);
            let mut cur: *mut c_void = ptr::null_mut();
            check_cu("cuCtxGetCurrent", cu_ctx_get(&mut cur))?;
            let mut owned_device = None;
            if cur.is_null() {
                let mut dev: c_int = 0;
                check_cu("cuDeviceGet", cu_device_get(&mut dev, 0))?;
                let mut ctx: *mut c_void = ptr::null_mut();
                check_cu(
                    "cuDevicePrimaryCtxRetain",
                    cu_primary_retain(&mut ctx, dev),
                )?;
                check_cu("cuCtxSetCurrent", cu_ctx_set(ctx))?;
                owned_device = Some(dev);
            }
            let cpath = CString::new(cubin_path.to_string_lossy().as_bytes())
                .map_err(|_| TpError::InvalidConfig("cubin path contains NUL".into()))?;
            let mut module: CuModule = ptr::null_mut();
            check_cu("cuModuleLoad", cu_module_load(&mut module, cpath.as_ptr()))?;
            let load_fn = |name: &str| -> Result<CuFunction, TpError> {
                let fname = CString::new(name).unwrap();
                let mut function: CuFunction = ptr::null_mut();
                check_cu(
                    "cuModuleGetFunction",
                    cu_module_get_function(&mut function, module, fname.as_ptr()),
                )?;
                Ok(function)
            };
            let fn_allreduce = load_fn("tp_allreduce_sm121a_kernel")?;
            let fn_fused = load_fn("tp_allreduce_f32_to_bf16_kernel")?;
            let fn_fused_wire_bf16 = load_fn("tp_allreduce_f32_wire_bf16_kernel")?;
            let fn_rmsnorm = load_fn("tp_allreduce_bf16_rmsnorm_kernel")?;
            let fn_fp8_blk32 = load_fn("tp_allreduce_f32_wire_fp8_blk32_kernel")?;
            let fn_fp8_blk32_bf16 = load_fn("tp_allreduce_bf16_wire_fp8_blk32_kernel")?;
            let fn_fp8_blk32_f32_to_bf16 =
                load_fn("tp_allreduce_f32_to_bf16_wire_fp8_blk32_kernel")?;
            let fn_allgather = load_fn("tp_allgather_bf16_kernel")?;
            let fn_allgather_rows = load_fn("tp_allgather_bf16_rows_kernel")?;
            let fn_allgather_inline = load_fn("tp_allgather_inline_bytes_kernel")?;
            Ok(Self {
                _lib: lib,
                module,
                fn_allreduce,
                fn_fused,
                fn_fused_wire_bf16,
                fn_rmsnorm,
                fn_fp8_blk32,
                fn_fp8_blk32_bf16,
                fn_fp8_blk32_f32_to_bf16,
                fn_allgather,
                fn_allgather_rows,
                fn_allgather_inline,
                cu_module_unload,
                cu_launch_kernel,
                cu_mem_host_alloc,
                cu_mem_free_host,
                cu_mem_host_get_dev,
                cu_mem_alloc,
                cu_mem_free,
                cu_memset_d8,
                cu_memcpy_htod,
                owned_device,
                cu_device_primary_ctx_release: cu_primary_release,
            })
        }
    }

    pub fn host_alloc_mapped(&self, bytes: usize) -> Result<HostMapped, TpError> {
        let mut ptr_out: *mut c_void = ptr::null_mut();
        unsafe {
            check_cu(
                "cuMemHostAlloc",
                (self.cu_mem_host_alloc)(
                    &mut ptr_out,
                    bytes,
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                ),
            )?;
        }
        let mut dev_ptr: u64 = 0;
        let rc = unsafe { (self.cu_mem_host_get_dev)(&mut dev_ptr, ptr_out, 0) };
        if rc != 0 {
            unsafe {
                (self.cu_mem_free_host)(ptr_out);
            }
            return Err(TpError::Cuda {
                op: "cuMemHostGetDevicePointer".into(),
                code: rc,
            });
        }
        Ok(HostMapped {
            ptr: ptr_out,
            dev_ptr,
            free_fn: Some(self.cu_mem_free_host),
        })
    }

    pub fn alloc_device_zeroed(&self, bytes: usize) -> Result<DeviceAlloc, TpError> {
        let mut ptr: u64 = 0;
        unsafe {
            check_cu("cuMemAlloc", (self.cu_mem_alloc)(&mut ptr, bytes))?;
            let rc = (self.cu_memset_d8)(ptr, 0, bytes);
            if rc != 0 {
                (self.cu_mem_free)(ptr);
                return Err(TpError::Cuda {
                    op: "cuMemsetD8".into(),
                    code: rc,
                });
            }
        }
        Ok(DeviceAlloc {
            ptr,
            free_fn: Some(self.cu_mem_free),
        })
    }

    pub fn write_device_bytes(&self, dst: u64, data: &[u8]) -> Result<(), TpError> {
        let rc = unsafe { (self.cu_memcpy_htod)(dst, data.as_ptr().cast(), data.len()) };
        check_cu("cuMemcpyHtoD", rc)
    }

    pub fn launch(&self, p: &LaunchParams) -> Result<(), TpError> {
        let mut a0: u64;
        let mut a1: u64;
        let mut a2: u64;
        let mut a3: u64;
        let mut a4: u64;
        let mut a5: u64;
        let mut a6: u64;
        let mut a7: u64;
        let mut a8: u64 = 0;
        let mut a9: u64 = 0;
        let mut a10: u64 = 0;
        let mut a11: u64 = 0;
        let (function, grid_blocks) = match p.op {
            LaunchOp::Allreduce {
                data_addr,
                numel,
                is_f32,
                grid_blocks,
            } => {
                a0 = data_addr;
                a1 = numel;
                // i32 parameter occupies the low 4 little-endian bytes.
                a2 = if is_f32 { 1 } else { 0 };
                a3 = p.ctrl_addr;
                a4 = p.send_addr;
                a5 = p.recv_addr;
                a6 = p.devctrl_addr;
                a7 = p.slot_stride;
                (self.fn_allreduce, grid_blocks)
            }
            LaunchOp::Fused {
                dst_addr,
                src_addr,
                numel,
                grid_blocks,
            } => {
                a0 = dst_addr;
                a1 = src_addr;
                a2 = numel;
                a3 = p.ctrl_addr;
                a4 = p.send_addr;
                a5 = p.recv_addr;
                a6 = p.devctrl_addr;
                a7 = p.slot_stride;
                (self.fn_fused, grid_blocks)
            }
            LaunchOp::FusedWireBf16 {
                dst_addr,
                src_addr,
                numel,
                grid_blocks,
            } => {
                a0 = dst_addr;
                a1 = src_addr;
                a2 = numel;
                a3 = p.ctrl_addr;
                a4 = p.send_addr;
                a5 = p.recv_addr;
                a6 = p.devctrl_addr;
                a7 = p.slot_stride;
                (self.fn_fused_wire_bf16, grid_blocks)
            }
            LaunchOp::Rmsnorm {
                dst_addr,
                src_addr,
                norm_w_addr,
                rows,
                dim,
                eps,
                is_src_f32,
                grid_blocks,
            } => {
                a0 = dst_addr;
                a1 = src_addr;
                a2 = norm_w_addr;
                a3 = rows;
                a4 = dim;
                a5 = eps.to_bits() as u64;
                a6 = if is_src_f32 { 1 } else { 0 };
                a7 = p.ctrl_addr;
                a8 = p.send_addr;
                a9 = p.recv_addr;
                a10 = p.devctrl_addr;
                a11 = p.slot_stride;
                (self.fn_rmsnorm, grid_blocks)
            }
            LaunchOp::Fp8Blk32 {
                dst_addr,
                src_addr,
                numel,
                grid_blocks,
            } => {
                a0 = dst_addr;
                a1 = src_addr;
                a2 = numel;
                a3 = p.ctrl_addr;
                a4 = p.send_addr;
                a5 = p.recv_addr;
                a6 = p.devctrl_addr;
                a7 = p.slot_stride;
                (self.fn_fp8_blk32, grid_blocks)
            }
            LaunchOp::Fp8Blk32Bf16 {
                dst_addr,
                src_addr,
                numel,
                grid_blocks,
            } => {
                a0 = dst_addr;
                a1 = src_addr;
                a2 = numel;
                a3 = p.ctrl_addr;
                a4 = p.send_addr;
                a5 = p.recv_addr;
                a6 = p.devctrl_addr;
                a7 = p.slot_stride;
                (self.fn_fp8_blk32_bf16, grid_blocks)
            }
            LaunchOp::Fp8Blk32F32ToBf16 {
                dst_addr,
                src_addr,
                numel,
                grid_blocks,
            } => {
                a0 = dst_addr;
                a1 = src_addr;
                a2 = numel;
                a3 = p.ctrl_addr;
                a4 = p.send_addr;
                a5 = p.recv_addr;
                a6 = p.devctrl_addr;
                a7 = p.slot_stride;
                (self.fn_fp8_blk32_f32_to_bf16, grid_blocks)
            }
            LaunchOp::Allgather {
                dst_addr,
                src_addr,
                numel,
                rank,
                grid_blocks,
            } => {
                a0 = dst_addr;
                a1 = src_addr;
                a2 = numel;
                a3 = rank as i64 as u64;
                a4 = p.ctrl_addr;
                a5 = p.send_addr;
                a6 = p.recv_addr;
                a7 = p.devctrl_addr;
                a8 = p.slot_stride;
                (self.fn_allgather, grid_blocks)
            }
            LaunchOp::AllgatherRows {
                dst_addr,
                src_addr,
                rows,
                local_cols,
                rank,
                grid_blocks,
            } => {
                a0 = dst_addr;
                a1 = src_addr;
                a2 = rows;
                a3 = local_cols;
                a4 = rank as i64 as u64;
                a5 = p.ctrl_addr;
                a6 = p.send_addr;
                a7 = p.recv_addr;
                a8 = p.devctrl_addr;
                a9 = p.slot_stride;
                (self.fn_allgather_rows, grid_blocks)
            }
            LaunchOp::AllgatherInline {
                dst_addr,
                src_addr,
                bytes_per_rank,
                rank,
            } => {
                a0 = dst_addr;
                a1 = src_addr;
                a2 = bytes_per_rank;
                a3 = rank as i64 as u64;
                a4 = p.ctrl_addr;
                a5 = p.send_addr;
                a6 = p.recv_addr;
                a7 = p.devctrl_addr;
                a8 = p.slot_stride;
                (self.fn_allgather_inline, 1)
            }
        };
        let mut params: [*mut std::ffi::c_void; 12] = [
            (&mut a0 as *mut u64).cast(),
            (&mut a1 as *mut u64).cast(),
            (&mut a2 as *mut u64).cast(),
            (&mut a3 as *mut u64).cast(),
            (&mut a4 as *mut u64).cast(),
            (&mut a5 as *mut u64).cast(),
            (&mut a6 as *mut u64).cast(),
            (&mut a7 as *mut u64).cast(),
            (&mut a8 as *mut u64).cast(),
            (&mut a9 as *mut u64).cast(),
            (&mut a10 as *mut u64).cast(),
            (&mut a11 as *mut u64).cast(),
        ];
        let rc = unsafe {
            (self.cu_launch_kernel)(
                function,
                grid_blocks,
                1,
                1,
                p.block_threads,
                1,
                1,
                0,
                p.stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        check_cu("cuLaunchKernel", rc)
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        unsafe {
            (self.cu_module_unload)(self.module);
            if let Some(dev) = self.owned_device
                && let Some(rel) = self.cu_device_primary_ctx_release
            {
                rel(dev);
            }
        }
    }
}
