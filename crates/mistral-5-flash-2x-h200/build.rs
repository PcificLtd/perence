use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;

fn check_hopper_code(mut command: Command) {
    let mut child = command
        .stdout(Stdio::piped())
        .spawn()
        .expect("cannot start cuobjdump");
    let mut symbols = 0;
    let mut arch = false;
    let mut function = String::new();
    let mut bad = Vec::new();
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let line = line.expect("cannot read Hopper instructions");
        let line = line.trim();
        if let Some(target) = line.strip_prefix("arch = ") {
            assert_eq!(target, "sm_90a", "unexpected CUDA target");
            arch = true;
        }
        if let Some(name) = line.strip_prefix("Function : ") {
            function = name.to_owned();
            symbols += 1;
        }
        if line
            .split_ascii_whitespace()
            .any(|word| matches!(word.split('.').next(), Some("STL" | "LDL")))
            && bad.last() != Some(&function)
        {
            bad.push(function.clone());
        }
    }
    assert!(child.wait().expect("cuobjdump failed").success());
    assert!(arch && symbols > 0, "no Hopper device code to check");
    assert!(bad.is_empty(), "local memory instructions in {bad:?}");
}

fn main() {
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=AR");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let kernel_dir = manifest_dir.join("kernels/sm90a");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed={}", kernel_dir.display());

    let mut entries = fs::read_dir(&kernel_dir)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", kernel_dir.display()))
        .map(|entry| {
            entry
                .expect("cannot read Hopper source directory entry")
                .path()
        })
        .collect::<Vec<_>>();
    entries.sort();

    let mut sources = Vec::new();
    for path in entries {
        let ext = path.extension().and_then(|value| value.to_str());
        if matches!(ext, Some("cu" | "cuh" | "h")) {
            println!("cargo:rerun-if-changed={}", path.display());
        }
        if ext == Some("cu") {
            sources.push(path);
        }
    }
    assert!(
        !sources.is_empty(),
        "no CUDA sources found in {}",
        kernel_dir.display()
    );

    let cuda_home = env::var_os("CUDA_HOME")
        .or_else(|| env::var_os("CUDA_PATH"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));

    let nvcc = env::var_os("NVCC").map(PathBuf::from).unwrap_or_else(|| {
        let installed = cuda_home.join("bin/nvcc");
        if installed.exists() {
            installed
        } else {
            PathBuf::from("nvcc")
        }
    });
    let release = env::var("PROFILE").as_deref() == Ok("release");
    let objects = sources
        .iter()
        .map(|source| {
            let mut object = out_dir.join(source.file_stem().expect("CUDA source name"));
            object.set_extension("o");
            object
        })
        .collect::<Vec<_>>();
    let workers = env::var("NUM_JOBS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, usize::from))
        .clamp(1, sources.len().min(6));
    let mut queue = sources.iter().zip(&objects).collect::<Vec<_>>();
    queue.sort_unstable_by_key(|(source, _)| source.metadata().map_or(0, |m| m.len()));
    let jobs = std::sync::Mutex::new(queue);
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let Some((source, object)) = jobs.lock().expect("CUDA job queue").pop() else {
                        break;
                    };
                    let mut compile = Command::new(&nvcc);
                    if release {
                        compile.arg("--compress-mode=size");
                    }
                    let status = compile
                        .args([
                            "-gencode=arch=compute_90a,code=sm_90a",
                            "-O3",
                            "-std=c++17",
                            "--expt-relaxed-constexpr",
                            "--Werror",
                            "all-warnings",
                            "-Xptxas=-v,--warn-on-spills,--warning-as-error",
                            "-lineinfo",
                            "-Xcompiler",
                            "-fPIC",
                            "-Xcompiler",
                            "-ffunction-sections,-fdata-sections",
                            "-c",
                        ])
                        .arg(source)
                        .arg("-o")
                        .arg(object)
                        .status()
                        .unwrap_or_else(|error| {
                            panic!("cannot invoke nvcc for {}: {error}", source.display())
                        });
                    assert!(status.success(), "nvcc failed for {}", source.display());
                }
            });
        }
    });

    let library = out_dir.join("libmistral_5_flash_2x_h200_sm90a.a");
    if library.exists() {
        fs::remove_file(&library).expect("cannot replace stale Hopper static library");
    }
    let ar = env::var_os("AR").unwrap_or_else(|| "ar".into());
    let mut archive = Command::new(ar);
    archive.arg("crs").arg(&library);
    for object in &objects {
        archive.arg(object);
    }
    let status = archive
        .status()
        .expect("cannot invoke ar for Hopper objects");
    assert!(status.success(), "ar failed for Hopper objects");

    let installed = cuda_home.join("bin/cuobjdump");
    let mut disassemble = Command::new(if installed.exists() {
        installed
    } else {
        PathBuf::from("cuobjdump")
    });
    disassemble.arg("--dump-sass").arg(&library);
    check_hopper_code(disassemble);

    let cuda_lib_dir = cuda_home.join("lib64");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    if cuda_lib_dir.exists() {
        println!("cargo:rustc-link-search=native={}", cuda_lib_dir.display());
    } else {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    }
    println!("cargo:rustc-link-lib=static=mistral_5_flash_2x_h200_sm90a");
    for library_name in ["cuda", "cudart", "cublasLt", "nccl", "nvjpeg"] {
        println!("cargo:rustc-link-lib=dylib={library_name}");
    }
    if env::var_os("CARGO_FEATURE_GDS").is_some() {
        println!("cargo:rustc-link-lib=dylib=cufile");
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=dl");
        if release {
            println!("cargo:rustc-link-arg-bins=-Wl,--strip-all");
        }
    }
}
