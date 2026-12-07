use std::process::Command;

#[test]
fn cli_enforces_reasoning_effort_runs_mock_mode_and_rescores_offline() {
    let bin = env!("CARGO_BIN_EXE_scenario-bench");
    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Refuses to start if reasoning_effort is missing.
    let missing = Command::new(bin)
        .args(["run", "--mock-engine", "--out", tmp.path().to_str().unwrap()])
        .output()
        .expect("run binary");
    assert!(
        !missing.status.success(),
        "CLI must refuse to start without --reasoning-effort"
    );

    // 2. Refuses to start if reasoning_effort is high.
    let high = Command::new(bin)
        .args([
            "run",
            "--mock-engine",
            "--reasoning-effort",
            "high",
            "--out",
            tmp.path().to_str().unwrap(),
        ])
        .output()
        .expect("run binary");
    assert!(
        !high.status.success(),
        "CLI must refuse to start with --reasoning-effort high"
    );

    // 3. Succeeds in mock-engine mode with explicit reasoning_effort=low and produces full bundle.
    let run_dir = tmp.path().join("mock_run");
    let ok = Command::new(bin)
        .args([
            "run",
            "--mock-engine",
            "--profile",
            "spark-default",
            "--reasoning-effort",
            "low",
            "--seed",
            "20261207",
            "--repeats",
            "2",
            "--time-scale",
            "0.001",
            "--web-search-sleep-scale",
            "0.0",
            "--idle-baseline-secs",
            "0",
            "--no-telemetry",
            "--out",
            run_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run mock-engine");
    assert!(
        ok.status.success(),
        "mock-engine CLI run failed: stdout={} stderr={}",
        String::from_utf8_lossy(&ok.stdout),
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(run_dir.join("results.json").exists());
    assert!(run_dir.join("summary.md").exists());
    assert!(run_dir.join("events_repeat_0.jsonl").exists());
    assert!(run_dir.join("events_repeat_1.jsonl").exists());

    // 4. Offline rescore works directly from saved event logs.
    let rescore_dir = tmp.path().join("rescored");
    let resc = Command::new(bin)
        .args([
            "rescore",
            "--events",
            run_dir.join("events_repeat_0.jsonl").to_str().unwrap(),
            run_dir.join("events_repeat_1.jsonl").to_str().unwrap(),
            "--out",
            rescore_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run rescore");
    assert!(
        resc.status.success(),
        "rescore CLI failed: stderr={}",
        String::from_utf8_lossy(&resc.stderr)
    );
    assert!(rescore_dir.join("rescored.json").exists());
}
