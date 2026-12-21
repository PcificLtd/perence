use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/tp_allreduce_sm121a.cu");
    println!("cargo:rerun-if-changed=csrc/build_cubin.sh");

    if !cfg!(target_os = "linux") {
        return;
    }

    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
    let probe = Command::new(&nvcc).arg("--version").output();
    match probe {
        Ok(out) if out.status.success() => {}
        _ => {
            println!("cargo:warning={} not found; skipping tp_allreduce cubin build", nvcc);
            return;
        }
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = manifest_dir.join("csrc/tp_allreduce_sm121a.cu");
    let target_dir = match env::var("CARGO_TARGET_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => {
            // OUT_DIR = <target>/<profile>/build/<pkg>[-<hash>]/out.
            // Locate the ancestor directory literally named "target".
            let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
            out_dir
                .ancestors()
                .find(|a| a.file_name().is_some_and(|n| n == "target"))
                .map(PathBuf::from)
                .unwrap_or_else(|| manifest_dir.join("../../target"))
        }
    };
    let out = target_dir.join("tp_allreduce_sm121a.cubin");
    if let Some(parent) = out.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = out.with_extension(format!("cubin.tmp.{}", std::process::id()));

    let mut cmd = Command::new(&nvcc);
    cmd.args([
        "-O3",
        "-arch=sm_121a",
        "--use_fast_math",
        "-cubin",
    ]);
    cmd.arg(&src);
    cmd.arg("-o").arg(&tmp);

    let status = cmd.status();
    let ok = matches!(&status, Ok(s) if s.success());
    if !ok {
        let mut cmd2 = Command::new(&nvcc);
        cmd2.args([
            "-O3",
            "-gencode",
            "arch=compute_121a,code=sm_121a",
            "--use_fast_math",
            "-cubin",
        ]);
        cmd2.arg(&src);
        cmd2.arg("-o").arg(&tmp);
        match cmd2.status() {
            Ok(s) if s.success() => {}
            Ok(s) => {
                println!("cargo:warning=nvcc cubin build failed with status {}", s);
                let _ = std::fs::remove_file(&tmp);
                return;
            }
            Err(e) => {
                println!("cargo:warning=nvcc cubin build failed: {}", e);
                let _ = std::fs::remove_file(&tmp);
                return;
            }
        }
    }
    let _ = std::fs::rename(&tmp, &out);
}
