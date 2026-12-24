mod build_cuda;
mod sm80;

fn main() {
    if std::env::var_os("CARGO_FEATURE_AMPERE").is_some() {
        println!("cargo:rerun-if-changed=sm80.rs");
        build_cuda::compile("80", "ampere", sm80::verify);
    }
}
