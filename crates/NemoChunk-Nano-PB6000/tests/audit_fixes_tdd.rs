use std::path::Path;

use nemochunk_nano_pb6000::long_context_watchdog::DEFAULT_WATCHDOG_ACTIVE_KERNEL;

fn manifest_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn tdd_watchdog_kernel_symbol_exists_in_live_engine() {
    let live_cu = std::fs::read_to_string(
        manifest_dir().join("kernels/sm120a/nemochonk_pro6000_live_engine.cu"),
    )
    .unwrap();
    assert_ne!(
        DEFAULT_WATCHDOG_ACTIVE_KERNEL,
        "nemochonk_gdp_householder3_decode_sm120a"
    );
    assert!(
        live_cu.contains(DEFAULT_WATCHDOG_ACTIVE_KERNEL),
        "watchdog kernel {DEFAULT_WATCHDOG_ACTIVE_KERNEL} must exist in nemochonk_pro6000_live_engine.cu"
    );
}

#[test]
fn tdd_server_zdr_ws_history_double_encode_prompt_cache_and_response_format() {
    let src = std::fs::read_to_string(manifest_dir().join("src/server.rs")).unwrap();

    let ws_start = src.find("async fn handle_responses_ws").unwrap();
    let ws_end = src[ws_start..].find("pub async fn run_server").unwrap() + ws_start;
    let ws_body = &src[ws_start..ws_end];
    let insert_pos = ws_body
        .find("history.insert(rid")
        .expect("history.insert present");
    let before = &ws_body[insert_pos.saturating_sub(320)..insert_pos];
    assert!(
        before.contains("if !zdr && !updated_msgs.is_empty() {"),
        "handle_responses_ws must guard per-socket history.insert inside if !zdr"
    );

    let cmd_pos = src.find("let reply = handle_ws_command").unwrap();
    let cmd_tail = &src[cmd_pos..cmd_pos + 220];
    assert!(
        !cmd_tail.contains("serde_json::to_string(&reply)"),
        "handle_ws_command reply must not be double-JSON-encoded"
    );

    let pc_pos = src.find("prompt_cache.lock()").unwrap();
    let pc_block = &src[pc_pos..pc_pos + 260];
    assert!(
        !(pc_block.contains("restore_prefix(") && pc_block.contains("prefill_prefix_only(")),
        "mock chat route must not double-count cache hits by calling restore_prefix + prefill_prefix_only"
    );

    assert!(
        !src.contains("messages.insert(0,"),
        "inject_response_format_instruction must append instead of prepending at messages[0]"
    );
}

#[test]
fn tdd_sm120a_pdl_guards_and_dead_cuda_backend_stubs_removed() {
    let sm_cu = std::fs::read_to_string(
        manifest_dir().join("kernels/sm120a/nemochonk_pro6000_sm120a.cu"),
    )
    .unwrap();
    for dead_helper in [
        "mbarrier_init_cta",
        "mbarrier_expect_tx_cta",
        "tma_cp_async_bulk_global_to_smem",
        "mbarrier_wait_parity_cta",
        "mbarrier_arrive_cta",
    ] {
        assert!(
            !sm_cu.contains(dead_helper),
            "dead TMA/mbarrier helper {dead_helper} should be removed from sm120a.cu"
        );
    }
    assert_eq!(
        sm_cu.matches("(__CUDA_ARCH__ != 1210)").count(),
        2,
        "both pdl_wait_prior and pdl_launch_dependents must guard __CUDA_ARCH__ != 1210"
    );

    let cb = std::fs::read_to_string(manifest_dir().join("src/cuda_backend.rs")).unwrap();
    for dead_sym in [
        "nemochonk_pro6000_sm120a_runtime_version",
        "pro6000_sm120a_kernel_specs",
        "Pro6000KernelManifest",
        "FusedGraphNodeInventory",
        "plan_moe_fp4_splitk_dispatch",
        "select_dense_linear_dispatch_sm120a",
        "wave_matched_pro6000_grid",
    ] {
        assert!(
            !cb.contains(dead_sym),
            "dead stub {dead_sym} should be removed from cuda_backend.rs"
        );
    }
}

#[test]
fn tdd_server_watches_peer_disconnect_during_prefill_and_decode() {
    let src = std::fs::read_to_string(manifest_dir().join("src/server.rs")).unwrap();
    for (fn_name, next_marker) in [
        (
            "async fn handle_live_gpu_chat(",
            "async fn handle_live_gpu_text_completion(",
        ),
        (
            "async fn handle_live_gpu_text_completion(",
            "fn convert_responses_content_to_chat(",
        ),
        (
            "async fn run_live_responses_stream(",
            "async fn handle_live_gpu_responses_http(",
        ),
    ] {
        let start = src
            .find(fn_name)
            .unwrap_or_else(|| panic!("missing {fn_name}"));
        let end = src[start..]
            .find(next_marker)
            .map(|rel| start + rel)
            .unwrap_or_else(|| panic!("missing marker {next_marker} after {fn_name}"));
        let body = &src[start..end];
        assert!(
            body.contains("recv_live_event_or_disconnect("),
            "{fn_name} must use recv_live_event_or_disconnect to cancel abandoned prefills"
        );
        assert!(
            !body.contains("rx.recv().await"),
            "{fn_name} must not block in bare rx.recv().await without watching peer disconnect"
        );
    }
    let resp_start = src.find("async fn run_live_responses_stream(").unwrap();
    let resp_end = src[resp_start..]
        .find("async fn handle_live_gpu_responses_http(")
        .unwrap()
        + resp_start;
    let resp_body = &src[resp_start..resp_end];
    assert!(
        resp_body.contains("let mut watch_disconnect = !ws_mode;"),
        "run_live_responses_stream must disable peek-based disconnect watching in ws_mode"
    );
}
