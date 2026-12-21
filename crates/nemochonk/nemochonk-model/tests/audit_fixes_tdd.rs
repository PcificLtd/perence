use std::path::Path;

fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()
}

#[test]
fn tdd_cuda_driver_implements_drop_and_synchronizes_cublaslt() {
    let src = std::fs::read_to_string(
        workspace_root().join("nemochonk-model/src/cuda_driver.rs"),
    )
    .unwrap();
    assert!(
        src.contains("impl Drop for CudaDriver"),
        "CudaDriver must implement Drop to release stream, module, primary ctx, and dlclose"
    );
    assert!(
        src.contains("cu_module_unload") && src.contains("cu_primary_ctx_release"),
        "CudaDriver::drop must unload module and release retained primary context"
    );
    assert!(
        src.contains("cu_func_set_attribute"),
        "CudaDriver must support cuFuncSetAttribute for >48 KiB dynamic shared memory kernels"
    );
    assert!(
        src.contains("stream_workspaces") && src.contains("exec_mu"),
        "CublasLt must isolate per-stream workspaces and serialize op_desc mutation + matmul"
    );
}

#[test]
fn tdd_gpu_engine_routes_nvfp4_lm_head_to_existing_b1_b4_kernels() {
    let src = std::fs::read_to_string(
        workspace_root().join("nemochonk-model/src/gpu_engine.rs"),
    )
    .unwrap();
    assert!(
        !src.contains("\"nc_gemv_nvfp4_f32\""),
        "gpu_engine.rs must not call nonexistent nc_gemv_nvfp4_f32 kernel"
    );
    assert!(
        src.contains("\"nc_gemv_nvfp4_f32_b1\"") && src.contains("\"nc_gemv_nvfp4_f32_b4\""),
        "TargetLmHeadW::Nvfp4 must route to existing nc_gemv_nvfp4_f32_b1 / _b4 kernels"
    );
    assert!(
        src.contains("w.cols as usize != HIDDEN_SIZE"),
        "TargetLmHeadW::Nvfp4 must reject mismatched K != HIDDEN_SIZE loudly"
    );
}

#[test]
fn tdd_prefix_checkpoint_uses_exact_token_equality_and_non64_tails() {
    let src = std::fs::read_to_string(
        workspace_root().join("nemochonk-model/src/gpu_engine.rs"),
    )
    .unwrap();
    assert!(
        src.contains("prefix_index"),
        "gpu_engine.rs must delegate checkpoint matching/saving to PrefixIndex with exact token equality"
    );
    assert!(
        src.contains("copy_partial_tail_page"),
        "restoring a non-64-aligned prefix must CoW-copy the partial tail page to isolate concurrent slots"
    );
}

#[test]
fn tdd_tiled32_indexer_uses_dynamic_smem_not_over_48k_static() {
    let cuh = std::fs::read_to_string(
        workspace_root().join("nemochonk-model/kernels/dsa_sparse_mqa.cuh"),
    )
    .unwrap();
    let start = cuh
        .find("nc_dsa_indexer_score_fp8_tiled32")
        .expect("tiled32 kernel present");
    let end = cuh[start..]
        .find("nc_dsa_indexer_score_fp8(")
        .map(|off| start + off)
        .unwrap_or(cuh.len());
    let body = &cuh[start..end];
    assert!(
        body.contains("extern __shared__"),
        "nc_dsa_indexer_score_fp8_tiled32 must use dynamic extern __shared__ instead of 50,052 B static SMEM"
    );
    assert!(
        !body.contains("__shared__ uint32_t s_q[32][4 * 64]"),
        "static 32 KiB s_q declaration must be replaced by dynamic SMEM slice"
    );

    let engine = std::fs::read_to_string(
        workspace_root().join("nemochonk-model/src/gpu_engine.rs"),
    )
    .unwrap();
    assert!(
        engine.contains("DSA_TILED32_SMEM_BYTES"),
        "gpu_engine.rs must configure and pass DSA_TILED32_SMEM_BYTES when launching tiled32"
    );
}

#[test]
fn tdd_moe_group_pairs_guards_512_expert_single_cta_grid() {
    let cuh = std::fs::read_to_string(
        workspace_root().join("nemochonk-model/kernels/moe_latent_sm121a.cuh"),
    )
    .unwrap();
    assert!(
        cuh.contains("static_assert(NC_MOE_E == 512"),
        "nc_moe_group_pairs assumes blockDim.x == NC_MOE_E == 512 on a (1,1,1) grid; must guard with static_assert"
    );
    assert!(
        cuh.contains("if (tid < NC_MOE_E)"),
        "nc_moe_group_pairs must guard s_cnt[tid] indexing"
    );
}

#[test]
fn tdd_ncbin_open_manifest_single_fd_and_non_unix_read() {
    let src = std::fs::read_to_string(
        workspace_root().join("nemochonk-weights/src/ncbin.rs"),
    )
    .unwrap();
    assert!(
        !src.contains("file2"),
        "NcBinReader::open_manifest must reuse the opened File instead of reopening as file2"
    );
    let open_start = src.find("pub fn open_manifest").unwrap();
    let open_end = src[open_start..].find("pub fn manifest").unwrap() + open_start;
    let body = &src[open_start..open_end];
    assert!(
        body.contains("#[cfg(not(unix))]") && body.contains("read_exact(&mut json_buf)"),
        "non-unix path in open_manifest must read json_buf instead of leaving it zeroed"
    );
}

#[test]
fn tdd_nemochonk_release_profile_and_unused_deps_cleaned() {
    let root_toml = std::fs::read_to_string(workspace_root().join("Cargo.toml")).unwrap();
    for needle in [
        "lto = \"thin\"",
        "codegen-units = 1",
        "panic = \"abort\"",
        "strip = \"symbols\"",
    ] {
        assert!(
            root_toml.contains(needle),
            "nemochonk/Cargo.toml missing release tuning: {needle}"
        );
    }

    let srv_toml =
        std::fs::read_to_string(workspace_root().join("perence-nemochonk/Cargo.toml")).unwrap();
    for unused in ["bytemuck", "half", "nemochonk-weights", "thiserror"] {
        assert!(
            !srv_toml.contains(unused),
            "perence-nemochonk/Cargo.toml should remove unused dep: {unused}"
        );
    }

    let model_toml =
        std::fs::read_to_string(workspace_root().join("nemochonk-model/Cargo.toml")).unwrap();
    for unused in ["serde", "serde_json", "thiserror"] {
        assert!(
            !model_toml.contains(unused),
            "nemochonk-model/Cargo.toml should remove unused dep: {unused}"
        );
    }
}

#[test]
fn tdd_perence_nemochonk_server_appends_response_format_suffix() {
    let src = std::fs::read_to_string(
        workspace_root().join("perence-nemochonk/src/server.rs"),
    )
    .unwrap();
    assert!(
        !src.contains("messages.insert(\n                0,"),
        "perence-nemochonk/src/server.rs must not prepend response_format at messages[0] (busts prefix cache)"
    );
    assert!(
        src.contains("inject_response_format_instruction"),
        "perence-nemochonk/src/server.rs should factor response_format suffix injection for unit testing"
    );
}
