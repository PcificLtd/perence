fn main() {
    println!("cargo:rerun-if-changed=kernels/sm120a/muse_glimmer_5090_live_engine.cu");
    println!("cargo:rerun-if-changed=kernels/sm120a/dflash2_sm120a.cuh");
    println!("cargo:rerun-if-changed=kernels/sm120a/mxf4_m16_sm120a.cuh");
    println!("cargo:rerun-if-changed=kernels/sm120a/vision_sm120a.cuh");
    #[cfg(feature = "cuda")]
    {
        use std::env;
        use std::path::PathBuf;
        use std::process::Command;

        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
        let obj = out_dir.join("muse_glimmer_5090_live_engine.o");
        let lib = out_dir.join("libmuse_glimmer_5090_sm120a.a");

        let nvcc = if PathBuf::from("/usr/local/cuda/bin/nvcc").exists() {
            "/usr/local/cuda/bin/nvcc"
        } else {
            "nvcc"
        };
        let status = Command::new(nvcc)
            .args([
                "-O3",
                "-std=c++17",
                "--expt-relaxed-constexpr",
                "-gencode=arch=compute_120a,code=sm_120a",
                "-Xptxas=-v,-warn-spills",
                "-c",
                "kernels/sm120a/muse_glimmer_5090_live_engine.cu",
                "-o",
            ])
            .arg(&obj)
            .status()
            .expect("failed to invoke nvcc for sm_120a Muse Glimmer live engine");
        assert!(
            status.success(),
            "nvcc sm_120a Muse Glimmer live engine compilation failed"
        );

        let ar_status = Command::new("ar")
            .args(["crus"])
            .arg(&lib)
            .arg(&obj)
            .status()
            .expect("failed to invoke ar");
        assert!(ar_status.success(), "ar failed");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=muse_glimmer_5090_sm120a");
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=cuda");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
