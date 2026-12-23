use std::collections::BTreeSet;

#[test]
fn mix_matrix_loads_match_each_packed_word_across_all_swizzles() {
    let source = include_str!("../../qwen4-kernels/kernels/sm120/hc_and_norms.cuh");
    let mix = source
        .split_once("void fused_hc_up_mix_bf16_v34_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(mix.contains("ldmatrix_m8n8_x4_bf16_v36(&s_a[kt]"));
    let offset = |r: usize, c: usize| r * 64 + (c ^ (((r >> 1) & 3) << 4));
    let mut touched = BTreeSet::new();
    for base in (0..64).step_by(16) {
        for half in [0, 32] {
            for lane in 0..32 {
                for word in 0..4 {
                    let src = word * 8 + lane / 4;
                    let addr = offset(base + (src & 15), half + (src & 16));
                    assert_eq!(addr % 16, 0);
                    let physical = addr + (lane % 4) * 4;
                    let row = base + lane / 4 + (word % 2) * 8;
                    let col = half + (lane % 4) * 4 + (word / 2) * 16;
                    assert_eq!(physical, offset(row, col));
                    assert!(touched.insert(physical));
                }
            }
        }
    }
    assert_eq!(touched.len(), 64 * 64 / 4);
}

#[test]
fn replay_warps_cover_the_entire_head_once_and_preserve_row_order() {
    let entry = include_str!("../kernels/qwen4_pro6000_sm120a.cu");
    assert!(entry.contains("gdn_replay.cuh"));
    let mut seen = [[0u8; 128]; 128];
    for thread in 0..256 {
        let first = thread / 32;
        let col = (thread % 32) * 4;
        for r in 0..16 {
            for n in &mut seen[first + 8 * r][col..col + 4] {
                *n += 1;
            }
        }
    }
    assert!(seen.iter().flatten().all(|&n| n == 1));
}

#[test]
fn split_k_lane_mapping_covers_all_channels_and_preserves_four_part_reduction() {
    let wide = include_str!("../../perence-5090/kernels/wide_sm120a.cuh");
    let name = "void gemv_nvfp4_tc_b8_splitk_pro6000_sm120a(";
    let source = wide.split_once(name).unwrap().1;
    assert!(source.contains("nvfp4_tc_accum_v17_sm120<false, 2>"));
    assert!(!source.contains("float partial[4]"));
    for slice in 0..4 {
        assert!(source.contains(&format!("tc_tile_sum_v17_sm120(scratch[{slice}], l, j)")));
    }
    let gdn = include_str!("../../qwen4-kernels/kernels/sm120/gdn.cuh");
    assert!(gdn.contains("nvfp4_tc_accum_v17_sm120<false, 2>"));
    for k in [1024, 1280, 2048, 3072, 4096, 8192] {
        let mut channels = vec![0; k];
        let mut output = [[0; 128]; 4];
        for thread in 0..512 {
            let rank = thread / 128;
            let tid = thread % 128;
            if tid % 32 == 0 {
                for tile in (tid / 32..k / 256).step_by(4) {
                    let start = rank * (k / 4) + tile * 64;
                    for v in &mut channels[start..start + 64] {
                        *v += 1;
                    }
                }
            }
            let lane = tid / 4;
            let word = tid % 4;
            let batch = 2 * (lane % 4) + (word % 2);
            let row = lane / 4 + (word / 2) * 8;
            output[rank][batch * 16 + row] += 1;
        }
        assert!(channels.iter().all(|&v| v == 1));
        assert_eq!(output, [[1; 128]; 4]);
    }
}

#[test]
fn down_projection_covers_all_8192_inputs_in_four_steps_per_warp() {
    let kernel = include_str!("../../perence-5090/kernels/wide_sm120a.cuh");
    assert!(kernel.contains("nvfp4_tc_accum_v17_sm120<false, 4>"));
    let mut hits = [0; 8192];
    for slice in 0..8 {
        for warp in 0..4 {
            for step in 0..4 {
                let start = slice * 1024 + (warp + 4 * step) * 64;
                for covered in &mut hits[start..start + 64] {
                    *covered += 1;
                }
            }
        }
    }
    assert!(hits.iter().all(|&v| v == 1));
}

#[test]
fn stream_values_are_loaded_after_the_dependency_and_before_the_tile_barrier() {
    let source = include_str!("../../perence-5090/kernels/wide_sm120a.cuh");
    let body = source
        .split_once("void fused_hc_down_up_mix_128_rtx5090_sm120a(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    let preload = body.find("stream_value[s] = col < B").unwrap();
    assert!(preload > body.find("pdl_wait_primary();").unwrap());
    assert!(preload < body.find("if (s_arrived == 7u)").unwrap());
    assert!(body.contains("fmaf(gate, stream_value[s], contrib)"));
    for batch in 1..=8 {
        let mut seen = vec![false; batch * 8192];
        for block in 0..128 {
            for thread in 0..128 {
                let lane = thread >> 2;
                let word = thread & 3;
                let col = ((lane & 3) << 1) | (word & 1);
                if col < batch {
                    let out = block * 16 + (lane >> 2) + ((word >> 1) << 3);
                    for stream in 0..4 {
                        let index = col * 8192 + stream * 2048 + out;
                        assert!(!std::mem::replace(&mut seen[index], true));
                    }
                }
            }
        }
        assert!(seen.into_iter().all(|hit| hit));
    }
}

#[test]
fn one_block_owns_an_entire_hyper_connection_stream() {
    let kernel = include_str!("../../perence-5090/kernels/wide_sm120a.cuh");
    assert!(kernel.contains("fused_hc_inject_rmsnorm_pro6000_sm120a("));
    assert!(kernel.contains("__launch_bounds__(512, 2)"));
    let mut inputs = BTreeSet::new();
    let mut columns = BTreeSet::new();
    for thread in 0..512 {
        let rank = thread / 128;
        let lane = thread % 128;
        for pass in 0..2 {
            let vec = 256 * rank + 128 * pass + lane;
            inputs.extend(8 * vec..8 * vec + 8);
        }
        let col = 4 * thread;
        assert_eq!(col, 512 * rank + 4 * lane);
        columns.extend(col..col + 4);
    }
    assert_eq!(inputs, (0..8192).collect());
    assert_eq!(columns, (0..2048).collect());
}

#[test]
fn partial_winner_preserves_score_order_and_prefers_lower_ids_on_ties() {
    let src = include_str!("../../qwen4-kernels/kernels/sm120/lmhead.cuh");
    assert_eq!(src.matches("topk_winner<16>(bv, bi, bt)").count(), 2);
    assert_eq!(src.matches("topk_winner<4>(wv, wi, wt)").count(), 2);
    let key = |v: f32| {
        let bits = v.to_bits() as i32;
        if bits < 0 { -(bits & i32::MAX) } else { bits }
    };
    let values = [
        f32::NEG_INFINITY,
        -f32::MAX,
        -0.25,
        -0.0,
        0.0,
        0.25,
        f32::MAX,
        f32::INFINITY,
    ];
    for a in values {
        for b in values {
            assert_eq!(key(a).cmp(&key(b)), a.partial_cmp(&b).unwrap());
        }
    }
    for count in [1, 8, 17, 31, 32] {
        for offset in 0..32 {
            let warp = std::array::from_fn::<_, 32, _>(|lane| {
                if lane < count {
                    (values[(lane + offset) % values.len()], 32 - lane)
                } else {
                    (f32::NEG_INFINITY, usize::MAX)
                }
            });
            let peak = warp.iter().map(|&(v, _)| key(v)).max().unwrap();
            let id = warp
                .iter()
                .filter_map(|&(v, i)| (key(v) == peak).then_some(i))
                .min()
                .unwrap();
            let mut best = warp[0];
            for &(v, i) in &warp[1..count] {
                if v > best.0 || v == best.0 && i < best.1 {
                    best = (v, i);
                }
            }
            assert_eq!(id, best.1);
        }
    }
}

#[test]
fn vocabulary_merge_preserves_ties_and_partial_warps() {
    let src = include_str!("../../qwen4-kernels/kernels/sm120/lmhead.cuh");
    let body = src
        .split_once("void gemv_nvfp4_lmhead_topk_fast_v19_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(body.contains("warp_topk32_merge_chunk_v36("));
    assert!(body.contains("lane <= fill_cnt"));
    for (n, blocks) in [
        (1, 1),
        (248, 1),
        (256, 1),
        (257, 1),
        (65537, 113),
        (248320, 376),
    ] {
        let score = |id: usize| (std::cmp::Reverse((id * 31 / 7) % 13), id);
        let stride = blocks * 8;
        for block in 0..blocks {
            let mut merged = Vec::new();
            for warp in 0..8 {
                let mut best = Vec::new();
                let first = block * 8 + warp;
                for (fill, row) in (first..n).step_by(stride).enumerate() {
                    let last = fill % 32;
                    if last == 31 || row + stride >= n {
                        best.extend((0..=last).map(|lane| score(row - (last - lane) * stride)));
                        best.sort_unstable();
                        best.truncate(32);
                    }
                }
                merged.extend(best);
            }
            merged.sort_unstable();
            merged.truncate(32);
            let mut direct: Vec<_> = (block * 8..n)
                .step_by(stride)
                .flat_map(|base| base..n.min(base + 8))
                .map(score)
                .collect();
            direct.sort_unstable();
            direct.truncate(32);
            assert_eq!(merged, direct);
        }
    }
}
