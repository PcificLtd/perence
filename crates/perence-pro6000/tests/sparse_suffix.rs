use qwen4_server::gpu_engine::{
    MAX_DECODE_BATCH, qsa_forward_plan_at, qsa_indexer_cache_bytes_fp8,
    qsa_indexer_cache_bytes_fp8_chunked, qsa_raw_key_slots, qsa_tc_score_grid_and_stride,
    should_use_v34_qsa_score_topk_tc,
};

#[test]
fn raw_keys_survive_chunk_edges_wraparound_and_draft_rejection() {
    for b in [1, 4, 8, 14, 2045, 2046, 4096, 10240, 16384, 65536] {
        let slots = qsa_raw_key_slots(b);
        assert!(slots.is_power_of_two());
        assert!(slots >= b.max(MAX_DECODE_BATCH) + 3);
        for start in [
            slots - 3,
            slots - 2,
            slots - 1,
            slots,
            slots + 1,
            slots * 3 + 3,
        ] {
            let mut keys = vec![usize::MAX; slots];
            for pos in start - 3..start + b {
                keys[pos & (slots - 1)] = pos;
            }
            for next in start..=start + b {
                for prev in next / 4 * 4..next {
                    assert_eq!(keys[prev & (slots - 1)], prev);
                }
            }
        }
    }
}

#[test]
fn oversized_chunks_keep_a_valid_device_mask_and_never_expand_past_context() {
    let tokens = 1_048_576;
    for chunk in [i32::MAX as usize, u32::MAX as usize, usize::MAX] {
        let slots = qsa_raw_key_slots(chunk);
        assert!(slots.is_power_of_two());
        assert!(u32::try_from(slots - 1).is_ok());
        assert_eq!(
            qsa_indexer_cache_bytes_fp8_chunked(tokens, chunk, 1),
            qsa_indexer_cache_bytes_fp8(tokens, 1)
        );
    }
}

#[test]
fn only_the_raw_staging_window_is_bounded() {
    let mib = 1024 * 1024;
    let large = 1_048_576;
    assert_eq!(qsa_raw_key_slots(10_240), 16_384);
    assert_eq!(
        qsa_indexer_cache_bytes_fp8_chunked(large, 10_240, 2 * mib),
        370 * mib
    );
    assert_eq!(qsa_indexer_cache_bytes_fp8(large, 2 * mib), 2890 * mib);
    for n in [0, 1, 2, 3, 4, 1023, 16384] {
        assert_eq!(
            qsa_indexer_cache_bytes_fp8_chunked(n, 10_240, 1),
            qsa_indexer_cache_bytes_fp8(n, 1)
        );
    }
}

#[test]
fn sparse_suffix_has_a_scorer_for_each_restored_prompt_size() {
    for rows in 1..=64 {
        let prefill = qsa_forward_plan_at(4112, 4112, rows, 1_048_576, 4096);
        let score = should_use_v34_qsa_score_topk_tc(true, rows as i32, true);
        assert_eq!(score, prefill == Some(true), "{rows} uncached tokens");
        assert_eq!(score, rows > MAX_DECODE_BATCH);
        assert!(!should_use_v34_qsa_score_topk_tc(false, rows as i32, true));
        assert!(!should_use_v34_qsa_score_topk_tc(true, rows as i32, false));
        if score && rows <= 16 {
            assert_eq!(
                qsa_tc_score_grid_and_stride(188, rows, 4112 + rows - 1, 262_144, 3008),
                (1, 1056)
            );
        }
    }
}

#[test]
fn oversized_prompt_positions_never_wrap_into_a_valid_sparse_plan() {
    assert_eq!(
        qsa_forward_plan_at(usize::MAX, usize::MAX - 4, 14, usize::MAX, 4096),
        None
    );
}

#[test]
fn sparse_matrix_loads_preserve_each_key_and_transposed_value_byte() {
    for warp in 0..4 {
        for lane in 0..32 {
            let group = lane / 4;
            let sub = lane % 4;
            for fragment in 0..4 {
                for byte in 0..4 {
                    let key_lane = 8 * fragment + group;
                    for half in 0..2 {
                        let d = (warp * 64 + half * 32 + (key_lane & 16)) ^ ((key_lane & 7) << 4);
                        let col = warp * 64 + half * 32 + 16 * (fragment / 2) + sub * 4 + byte;
                        let row = group + 8 * (fragment % 2);
                        assert_eq!(
                            (key_lane & 15, d + sub * 4 + byte),
                            (row, col ^ (row % 8 * 16))
                        );
                    }
                    let value_lane = (fragment / 2) * 16 + sub * 4 + byte;
                    for tile in 0..4 {
                        let d = (warp * 64 + tile * 16) ^ ((value_lane & 7) << 4);
                        let col = warp * 64 + tile * 16 + 8 * (fragment % 2) + (group & !3);
                        let row = sub * 4 + byte + 16 * (fragment / 2);
                        let old = (col ^ (row % 8 * 16)) + group % 4;
                        assert_eq!(d + 8 * (fragment % 2) + group, old);
                    }
                }
            }
        }
    }
    let kernel = include_str!("../../qwen4-kernels/kernels/sm120/qsa.cuh")
        .split_once("void full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(kernel.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"));
    assert!(kernel.contains("ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8"));
    let (_, pending) = kernel.split_once("cp.async.wait_group 1;").unwrap();
    let (last, tile) = pending.split_once("__syncthreads_and(tile_zero)").unwrap();
    assert!(last.contains("cp.async.wait_group 0;"));
    assert!(tile.contains("cp.async.wait_group 0;"));
}
