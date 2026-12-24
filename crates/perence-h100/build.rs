#[path = "../perence-a100/build_cuda.rs"]
mod build_cuda;
mod sm90;

fn main() {
    if std::env::var_os("CARGO_FEATURE_HOPPER").is_some() {
        println!("cargo:rerun-if-changed=sm90.rs");
        println!("cargo:rerun-if-changed=../perence-a100/kernels");
        build_cuda::compile("90a", "hopper", sm90::verify);
    }
}
