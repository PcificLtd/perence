use std::{env, path::PathBuf, process::Command};

pub fn compile(arch: &str, library: &str, verify: fn(&str, &str) -> Result<(), String>) {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=../perence-a100/instructions.rs");
    println!("cargo:rerun-if-changed=../perence-a100/build_cuda.rs");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let object = out.join("engine.o");
    let compilation = Command::new(cuda.join("bin/nvcc"))
        .args([
            "-std=c++17",
            &format!("-gencode=arch=compute_{arch},code=sm_{arch}"),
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
    std::fs::write(out.join("engine.sass"), &dump.stdout).expect("save device instructions");
    std::fs::write(out.join("ptxas.log"), &compilation.stderr).expect("save compiler report");
    verify(&String::from_utf8_lossy(&dump.stdout), &report).expect("device instruction checks");
    let status = Command::new("ar")
        .arg("crs")
        .arg(out.join(format!("lib{library}.a")))
        .arg(&object)
        .status()
        .expect("archiver");
    assert!(status.success(), "archiving failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static={library}");
    for lib in ["cublas", "cudart", "cuda", "stdc++"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
}
