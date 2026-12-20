use std::path::Path;

fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()
}

#[test]
fn tdd_gpu_engine_stages_hot_htod_async_through_pinned_host_buffers() {
    let src = std::fs::read_to_string(
        workspace_root().join("nemochonk-model/src/gpu_engine.rs"),
    )
    .unwrap();
    assert!(src.contains("struct PinnedHostStaging"));
    assert!(src.contains("fn htod_async_staged"));

    let mut outside_calls = 0usize;
    for (idx, line) in src.lines().enumerate() {
        if line.contains(".htod_async(") {
            let line_no = idx + 1;
            let in_staged = src
                .find("fn htod_async_staged(")
                .map(|p| src[..p].lines().count() + 1)
                .unwrap_or(0);
            let in_stream = src
                .find("fn stream_ncbin_into_vmm(")
                .map(|p| src[..p].lines().count() + 1)
                .unwrap_or(0);
            let in_staged_fn = line_no >= in_staged && line_no < in_staged + 60;
            let in_stream_fn = line_no >= in_stream && line_no < in_stream + 120;
            if !in_staged_fn && !in_stream_fn {
                outside_calls += 1;
            }
        }
    }
    assert_eq!(
        outside_calls, 0,
        "found {outside_calls} raw .htod_async( calls outside htod_async_staged/stream_ncbin_into_vmm"
    );
}

#[test]
fn tdd_offline_w2_pretranspose_flag_and_boot_skip() {
    let ncbin_src = std::fs::read_to_string(
        workspace_root().join("nemochonk-weights/src/ncbin.rs"),
    )
    .unwrap();
    assert!(ncbin_src.contains("pub w2_col_major: bool"));
    assert!(ncbin_src.contains("pack_checkpoint_to_ncbin_with_opts"));

    let pack_bin = std::fs::read_to_string(
        workspace_root().join("nemochonk-weights/src/bin/pack_ncbin.rs"),
    )
    .unwrap();
    assert!(pack_bin.contains("--pretranspose-w2"));

    let engine_src = std::fs::read_to_string(
        workspace_root().join("nemochonk-model/src/gpu_engine.rs"),
    )
    .unwrap();
    assert!(
        engine_src.contains("if !manifest.w2_col_major"),
        "gpu_engine.rs must skip the 97.88 GiB boot-time W2 transpose when w2_col_major is true"
    );
}
