use std::process::Command;

#[test]
fn tune_requires_ptx_oracle_runner_and_new_directory() {
    let output = Command::new(env!("CARGO_BIN_EXE_perence-asm"))
        .arg("tune")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("tune DOCUMENT_UP.ptx CUDA.cubin RUNNER OUT")
    );
}
