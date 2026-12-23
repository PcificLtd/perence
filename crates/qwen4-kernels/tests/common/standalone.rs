use qwen4_kernels::{ComputeBackend as _, CudaBackend};
use std::{ffi::c_void, path::Path, process::Command, time::Instant};

type AsyncCopy = unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> i32;

pub fn dtod() -> (*mut c_void, AsyncCopy) {
    let lib = unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW) };
    assert!(!lib.is_null());
    let symbol = unsafe { libc::dlsym(lib, c"cuMemcpyDtoDAsync_v2".as_ptr()) };
    assert!(!symbol.is_null());
    let copy = unsafe { std::mem::transmute::<*mut c_void, AsyncCopy>(symbol) };
    (lib, copy)
}

pub fn cubin(backend: &CudaBackend, name: &str) -> Vec<u8> {
    if let Some(path) = std::env::var_os("QWEN4_TEST_CUBIN") {
        return std::fs::read(path).expect("read QWEN4_TEST_CUBIN");
    }
    let props = backend.device_properties();
    let arch = if props.sm_major == 12 && props.sm_minor >= 1 {
        "sm_121a"
    } else {
        "sm_120a"
    };
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("kernels/sm120/{name}.cuh"));
    let out = std::env::temp_dir().join(format!("qwen4_{name}_{}.cubin", std::process::id()));
    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".into());
    let status = Command::new(nvcc)
        .args(["-O3", "-arch", arch, "-x", "cu", "-cubin"])
        .arg(source)
        .arg("-o")
        .arg(&out)
        .status()
        .expect("compile standalone kernel");
    assert!(status.success());
    let image = std::fs::read(&out).unwrap();
    std::fs::remove_file(out).unwrap();
    image
}

pub fn measure(backend: &CudaBackend, run: &dyn Fn()) -> f64 {
    run();
    backend.synchronize().unwrap();
    let start = Instant::now();
    for _ in 0..16 {
        run();
    }
    backend.synchronize().unwrap();
    start.elapsed().as_secs_f64() * 1e6 / 16.0
}
