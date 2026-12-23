#![cfg(all(feature = "cuda", target_os = "linux"))]

use qwen4_kernels::CudaBackend;
use std::ffi::c_void;

#[test]
fn synchronous_initialization_publishes_to_nonblocking_consumers_before_return() {
    let backend = CudaBackend::new(0).unwrap();
    let library = unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW) };
    assert!(!library.is_null());
    let symbol = unsafe { libc::dlsym(library, c"cuStreamQuery".as_ptr()) };
    assert!(!symbol.is_null());
    let query: unsafe extern "C" fn(*mut c_void) -> i32 = unsafe { std::mem::transmute(symbol) };
    let mut pending = [0; 4];
    let src = vec![0xa5u8; 4 << 20];
    let mut dst = backend.alloc_device_bytes_raw(src.len() + 4096).unwrap();
    for bytes in [65536, 81920, 131072, 262144, 524288, 1 << 20, 4 << 20] {
        let data = &src[..bytes];
        for _ in 0..8 {
            dst.copy_from_host(data).unwrap();
            pending[0] += usize::from(unsafe { query(std::ptr::null_mut()) } != 0);
            dst.copy_from_host_at(4096, data).unwrap();
            pending[1] += usize::from(unsafe { query(std::ptr::null_mut()) } != 0);
            unsafe { backend.copy_htod_disjoint(dst.device_ptr(), 0, data) }.unwrap();
            pending[2] += usize::from(unsafe { query(std::ptr::null_mut()) } != 0);
            let zeroed = backend.alloc_device_bytes(bytes).unwrap();
            pending[3] += usize::from(unsafe { query(std::ptr::null_mut()) } != 0);
            drop(zeroed);
        }
    }
    unsafe { libc::dlclose(library) };
    assert_eq!(pending, [0; 4], "default stream still busy at publication");
}
