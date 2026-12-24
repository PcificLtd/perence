use std::path::Path;
use std::process::Command;

fn dry_run(target: &str) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = Command::new("bash")
        .current_dir(&root)
        .args(["scripts/quickstart.sh", "--dry-run", "--gpu", target])
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output.stderr);
    let plan = String::from_utf8(output.stdout).unwrap();
    let kernel = plan.lines().find(|line| line.starts_with("+ nvcc ")).unwrap();
    let source = kernel.split_whitespace().find(|s| s.ends_with(".cu")).unwrap();
    assert!(root.join(source).is_file(), "{source}");
    assert!(plan.contains("--dflash2-dir"));
    plan
}

#[test]
fn pro6000_has_a_distinct_image_and_uses_its_own_server() {
    let plan = dry_run("pro6000");
    for arg in [
        "--locked -p perence-pro6000",
        "--bin perence-pro6000",
        "-Xptxas=-warn-spills,-Werror",
        "arch=compute_120a,code=sm_120a",
        "crates/perence-pro6000/kernels/qwen4_pro6000_sm120a.cu",
        "-o target/qwen4_pro6000_sm120a.cubin",
        "./target/release/perence-pro6000",
        "--cubin target/qwen4_pro6000_sm120a.cubin",
        "--kv-dtype fp8",
        "--nvfp4-lm-head",
    ] {
        assert!(plan.contains(arg), "missing {arg} in {plan}");
    }
}

#[test]
fn precision_override_is_forwarded_once_and_rejects_lower_precision() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for dtype in ["fp8", "bf16", "fp4", "nvfp4", "int4"] {
        let output = Command::new("bash")
            .current_dir(&root)
            .args(["scripts/quickstart.sh", "--dry-run", "--gpu", "pro6000", "--kv-dtype", dtype])
            .output()
            .unwrap();
        if matches!(dtype, "bf16" | "fp8") {
            assert!(output.status.success(), "{:?}", output.stderr);
            let text = String::from_utf8(output.stdout).unwrap();
            assert_eq!(text.matches("--kv-dtype ").count(), 1);
            assert!(text.contains(&format!("--kv-dtype {dtype}")));
        } else {
            assert_eq!(output.status.code(), Some(2));
            assert!(!String::from_utf8_lossy(&output.stdout).contains("+ cargo"));
        }
    }
}

#[test]
fn other_blackwell_cards_keep_their_existing_targets() {
    for target in ["5090", "sm120", "sm_120a"] {
        let plan = dry_run(target);
        assert!(plan.contains("perence-5090/kernels/qwen4_rtx5090_sm120a.cu"));
        assert!(plan.contains("--cubin target/qwen4_sm120a.cubin"));
        assert!(plan.contains("./target/release/qwen4_live_server"));
    }
    let plan = dry_run("gb10");
    assert!(plan.contains("--cubin target/qwen4_sm121a.cubin"));
    assert!(plan.contains("arch=compute_121a,code=sm_121a"));
}
