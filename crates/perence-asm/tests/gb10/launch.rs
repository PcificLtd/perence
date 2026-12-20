use std::{
    ffi::{CString, c_char, c_int, c_uint, c_void},
    mem::size_of_val,
    ptr::{addr_of_mut, null_mut},
};

type Handle = *mut c_void;
#[link(name = "cuda")]
unsafe extern "C" {
    fn cuInit(flags: c_uint) -> c_int;
    fn cuDevicePrimaryCtxRetain(ctx: *mut Handle, device: c_int) -> c_int;
    fn cuCtxSetCurrent(ctx: Handle) -> c_int;
    fn cuModuleLoad(module: *mut Handle, path: *const c_char) -> c_int;
    fn cuModuleGetFunction(func: *mut Handle, module: Handle, name: *const c_char) -> c_int;
    fn cuMemAlloc_v2(ptr: *mut u64, size: usize) -> c_int;
    fn cuMemcpyHtoD_v2(dst: u64, src: *const c_void, size: usize) -> c_int;
    fn cuLaunchKernel(
        func: Handle,
        x: u32,
        y: u32,
        z: u32,
        tx: u32,
        ty: u32,
        tz: u32,
        shared: u32,
        stream: Handle,
        params: *mut Handle,
        extra: *mut Handle,
    ) -> c_int;
    fn cuMemcpyDtoH_v2(dst: Handle, src: u64, size: usize) -> c_int;
    fn cuMemFree_v2(ptr: u64) -> c_int;
    fn cuModuleUnload(module: Handle) -> c_int;
    fn cuDevicePrimaryCtxRelease_v2(device: c_int) -> c_int;
}

#[track_caller]
fn check(result: c_int) {
    assert_eq!(result, 0, "CUDA driver returned {result}");
}

fn main() {
    let mut ctx = null_mut();
    unsafe {
        check(cuInit(0));
        check(cuDevicePrimaryCtxRetain(&mut ctx, 0));
        check(cuCtxSetCurrent(ctx));
        for kernel in ["affine", "split"] {
            let mut module = null_mut();
            let mut func = null_mut();
            let path = CString::new(format!("{kernel}.cubin")).unwrap();
            let name = CString::new(kernel).unwrap();
            check(cuModuleLoad(&mut module, path.as_ptr()));
            check(cuModuleGetFunction(&mut func, module, name.as_ptr()));
            for n in [1u32, 31, 32, 33, 256, 1024] {
                let mut a = 1.0000001_f32;
                let mut b = -1.0_f32;
                let mut x: Vec<f32> = (0..n).map(|i| (i as f32 - 11.0) / 7.0).collect();
                x[0] = f32::from_bits(1f32.to_bits() - 1);
                let expected: Vec<_> = x
                    .iter()
                    .map(|v| {
                        if kernel == "affine" {
                            v.mul_add(a, b)
                        } else {
                            v * a + b
                        }
                    })
                    .collect();
                assert_ne!(x[0].mul_add(a, b), x[0] * a + b);
                let bytes = size_of_val(x.as_slice());
                let mut ptr = 0;
                check(cuMemAlloc_v2(&mut ptr, bytes));
                check(cuMemcpyHtoD_v2(ptr, x.as_ptr().cast(), bytes));
                let mut args = [
                    addr_of_mut!(ptr).cast(),
                    addr_of_mut!(a).cast(),
                    addr_of_mut!(b).cast(),
                ];
                check(cuLaunchKernel(
                    func,
                    1,
                    1,
                    1,
                    n,
                    1,
                    1,
                    0,
                    null_mut(),
                    args.as_mut_ptr(),
                    null_mut(),
                ));
                check(cuMemcpyDtoH_v2(x.as_mut_ptr().cast(), ptr, bytes));
                check(cuMemFree_v2(ptr));
                for (i, (actual, want)) in x.iter().zip(expected).enumerate() {
                    assert_eq!(actual.to_bits(), want.to_bits(), "{kernel} n={n} i={i}");
                }
                println!("{kernel} {n} threads matched, first={:08x}", x[0].to_bits());
            }
            check(cuModuleUnload(module));
        }
        check(cuDevicePrimaryCtxRelease_v2(0));
    }
}
