#[test]
fn machine_code_must_reject_local_loads_and_stores() {
    let build = include_str!("../build.rs");
    for required in [
        "cuobjdump",
        "--dump-sass",
        "\"STL\"",
        "\"LDL\"",
        "--warn-on-spills",
        "--warning-as-error",
    ] {
        assert!(build.contains(required), "missing {required}");
    }
}

#[test]
fn gathered_attention_has_space_and_no_abandoned_scratch() {
    let source = include_str!("../kernels/sm90a/flash422b_runtime_sm90a.cu");
    for removed in [
        "BatchRouted,",
        "BatchExpertInput,",
        "BatchExpertFloat,",
        "BatchExpertOutput,",
    ] {
        assert!(!source.contains(removed), "unused allocation {removed}");
    }
    assert!(!source.contains("BatchKvRows"));
    assert!(!source.contains("ScratchKvRows"));
    assert!(!source.contains("gather_kv_device_kernel"));
    assert!(source.contains("H200AttentionMode::OrderedBf16"));
}

#[test]
fn zero_retention_clears_reused_matmul_storage_and_host_buffers() {
    let source = include_str!("../kernels/sm90a/flash422b_runtime_sm90a.cu");
    let scrub = source
        .split("Flash422bStatus flash422b_scrub_slots(")
        .nth(1)
        .unwrap()
        .split("\n}\n")
        .next()
        .unwrap();
    for required in [
        "scrub_stream(state.stream",
        "scrub_stream(state.shortcut_stream",
        "state.pinned_mtp_output",
        "state.restore_staging",
        "state.pinned_restore_buf.ptr",
        "state.topk_batch_scores",
        "state.topk_batch_contexts",
        "state.mtp_batch_logprobs",
        "state.mtp_step_recurrent",
        "state.rollback_snapshots",
        "state.pinned_batch_rows",
        "state.pinned_mtp_verify_descs",
        "state.fp8_cache_src = nullptr",
        "ScratchLtUnitScale",
        "state.batch.storage",
        "state.scratch.storage",
    ] {
        assert!(scrub.contains(required), "uncovered {required}");
    }
}

#[test]
fn public_prefill_entry_remains_available_alongside_partial_chunks() {
    let source = include_str!("../src/flash422b_ffi.rs");
    assert!(source.contains("pub fn flash422b_prefill("));
    assert!(source.contains("fn flash422b_prefill_ex("));
}

#[test]
fn graph_allocations_release_after_graph_destruction_before_stream_destruction() {
    let source = include_str!("../kernels/sm90a/flash422b_runtime_sm90a.cu");
    let shutdown = source
        .split("Flash422bStatus destroy_state(State &state) {")
        .nth(1)
        .unwrap();
    let release = shutdown
        .find("scrub_stream(state.stream, true)")
        .expect("release scratch");
    assert!(release > shutdown.find("destroy_batch_graphs(state)").unwrap());
    assert!(release < shutdown.find("cudaStreamDestroy(state.stream)").unwrap());
}

#[test]
fn grouped_dispatch_preserves_original_activation_precision_by_default() {
    let source = include_str!("../kernels/sm90a/flash422b_runtime_sm90a.cu");
    assert!(source.contains("state.moe_wgmma_min_rows = 64;"));
    assert!(source.contains("rows >= state.moe_wgmma_min_rows"));
}

#[test]
fn keep_packed_weights_read_only_across_cold_and_repeated_keeper_bindings() {
    let source = include_str!("../kernels/sm90a/flash422b_runtime_sm90a.cu");
    let table = source
        .split("Flash422bStatus build_expert_table(")
        .nth(1)
        .unwrap()
        .split("Flash422bStatus build_core_expert_tables")
        .next()
        .unwrap();
    assert!(
        !table.contains("const_cast"),
        "expert table binding writes into immutable model data"
    );
    assert!(
        !source.contains("transpose_w2"),
        "row kernels need row-major W2 across all binds"
    );
    assert!(!source.contains("moe_ident_tables"));
    assert!(!source.contains("moe_nonzero_mask"));
    assert!(!source.contains("h200_mxfp4_w2_col_sparse"));
}

#[test]
fn ipc_completion_word_survives_payload_cleanup() {
    let source = include_str!("../kernels/sm90a/flash422b_runtime_sm90a.cu");
    let tp = include_str!("../kernels/sm90a/tp2_nvlink_sm90a.cu");
    assert!(
        !source.contains("add_buffer(state.local_ipc_buf)"),
        "destroyed live sequence counter"
    );
    assert!(source.contains("peer_payload_views(state.local_ipc_buf.ptr"));
    assert!(tp.contains("using h200_peer::kExchangeControlOffset"));
    let layout = include_str!("../kernels/sm90a/peer_layout_sm90a.cuh");
    assert!(layout.contains("{ptr, kHeaderOffset}"));
    assert!(layout.contains("kPayloadTailOffset = kExchangeControlEnd"));
}

#[test]
fn capture_uses_preallocated_expert_storage_even_on_first_call() {
    let runtime = include_str!("../kernels/sm90a/flash422b_runtime_sm90a.cu");
    let rows = runtime
        .split_once("Flash422bStatus moe_forward_rows(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(rows.contains("ScopedMoeWorkspace"));
    let scratch = include_str!("../kernels/sm90a/cublaslt_sm90a.cuh");
    let get = scratch
        .split_once("inline H200Status acquire_scratch(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(get.find("ScopedMoeWorkspace").unwrap() < get.find("cudaGetDevice").unwrap());
    assert!(scratch.contains("stream != stream_"));
    assert!(scratch.contains("Mxfp4ActScales"));
}
