use std::{env, path::PathBuf, process::Command};

mod sm80;

fn main() {
    if env::var_os("CARGO_FEATURE_AMPERE").is_none() {
        return;
    }
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=sm80.rs");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let object = out.join("engine.o");
    let compilation = Command::new(cuda.join("bin/nvcc"))
        .args([
            "-std=c++17",
            "-gencode=arch=compute_80,code=sm_80",
            "-O3",
            "-lineinfo",
            "-Xcompiler=-fPIC",
            "-Xptxas=-v",
            "-c",
            "kernels/engine.cu",
            "-o",
        ])
        .arg(&object)
        .output()
        .expect("CUDA compiler");
    let report = String::from_utf8_lossy(&compilation.stderr);
    eprint!("{report}");
    assert!(compilation.status.success(), "CUDA build failed");
    let dump = Command::new(cuda.join("bin/cuobjdump"))
        .arg("--dump-sass")
        .arg(&object)
        .output()
        .expect("CUDA disassembler");
    assert!(
        dump.status.success(),
        "cuobjdump failed: {}",
        String::from_utf8_lossy(&dump.stderr)
    );
    sm80::verify(&String::from_utf8_lossy(&dump.stdout), &report)
        .expect("Ampere instruction checks");
    let status = Command::new("ar")
        .arg("crs")
        .arg(out.join("libampere.a"))
        .arg(&object)
        .status()
        .expect("archiver");
    assert!(status.success(), "archiving failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static=ampere");
    for lib in ["cublas", "cudart", "cuda", "stdc++"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
}
