const COMMON: &str = include_str!("../../qwen4-kernels/kernels/sm120/common.cuh");
const MOE: &str = include_str!("../../qwen4-kernels/kernels/sm120/moe.cuh");
const CONFIG: &str = include_str!("../../qwen4-server/src/gpu_engine/config_and_types.rs");
const LAYERS: &str = include_str!("../../qwen4-server/src/gpu_engine/moe_and_layers.rs");
const WIDE: &str = include_str!("../../perence-5090/kernels/wide_sm120a.cuh");

fn body<'a>(src: &'a str, name: &str) -> &'a str {
    src.split_once(name).unwrap().1.split_once("\n}").unwrap().0
}

#[test]
fn warp_lookup_selects_the_last_equal_offset_including_empty_experts() {
    let lookup = body(COMMON, "int v34_bsearch_expert(");
    assert_eq!(lookup.matches("__ballot_sync(").count(), 2);
    for seed in 0..258 {
        let mut boundaries = [0; 257];
        for expert in 0..256 {
            let tiles = match seed {
                256 => (expert * 37 + 9) % 7,
                257 => usize::from(expert % 31 == 0) * 16,
                _ => usize::from(expert == seed),
            };
            boundaries[expert + 1] = boundaries[expert] + tiles;
        }
        for tile in 0..boundaries[256] {
            let group = (0..8).rfind(|i| boundaries[i * 32] <= tile).unwrap();
            let expert = (group * 32..group * 32 + 32)
                .rfind(|&i| boundaries[i] <= tile)
                .unwrap();
            assert_eq!(expert + 1, boundaries.partition_point(|&b| b <= tile));
        }
    }
}

#[test]
fn m16_directory_fits_with_skew_and_partial_last_tiles() {
    let planner = body(MOE, "void moe_w4a4_group_and_plan_m16_v34_sm120(");
    assert!(planner.contains("uint16_t"));
    for name in [
        "void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(",
        "void moe_w4a4_tma_down_reduce_m16_v34_sm120(",
    ] {
        assert!(body(MOE, name).contains("moe_m16_tile("));
    }
    for rows in 9usize..=511 {
        let count = rows * 8;
        let max_tiles = (count + 256 * 15) / 16;
        assert!(max_tiles <= 256 * 2);
        assert!(count.div_ceil(16) <= 256);
        for hot in [1, 8, 31, 127, 255, 256] {
            let mut seen = 0;
            let mut tiles = 0;
            for expert in 0..hot {
                let n = count / hot + usize::from(expert < count % hot);
                for index in 0..n.div_ceil(16) {
                    let packed = ((index << 8) | expert) as u16;
                    assert_eq!(usize::from(packed & 255), expert);
                    assert_eq!(usize::from(packed >> 8) * 16, index * 16);
                    seen += (n - index * 16).min(16);
                    tiles += 1;
                }
            }
            assert!(tiles <= max_tiles);
            assert_eq!(seen, count);
        }
    }
}

#[test]
fn standalone_grouping_publishes_four_warp_totals_after_the_input_wait() {
    let kernel = body(MOE, "void moe_build_expert_groups_v13_sm120(");
    let wait = kernel.find("pdl_wait_primary();").unwrap();
    let read = kernel.find("(i < total) ? topk_ids[i]").unwrap();
    let (pro, legacy) = kernel.split_once("#else").unwrap();
    let rank = pro.find("moe_decode_rank(e, i, warp_totals)").unwrap();
    assert!(wait < read && read < rank);
    assert!(pro.contains("__shared__ int32_t warp_totals[4];"));
    assert!(!pro[..rank].contains("__syncthreads()"));
    assert!(!pro.contains("s_ids["));
    assert!(legacy.contains("s_ids[i] = e;\n    __syncthreads();"));
    let helper = body(MOE, "int3 moe_decode_rank(");
    let write = helper
        .find("if (lane == 31) warp_totals[warp] = prefix;")
        .unwrap();
    let use_totals = helper.find("prefix += warp_totals[w];").unwrap();
    assert!(helper[write..use_totals].contains("__syncthreads();"));
}

#[test]
fn decode_warp_histograms_match_the_stable_reference() {
    use qwen4_kernels::fused_ops::moe_build_expert_groups_v13_ref;

    assert!(MOE.contains("int3 moe_decode_rank("));
    for symbol in [
        "void moe_build_expert_groups_v13_sm120(",
        "void fused_top8_groups_and_shared_down_v20_sm120(",
    ] {
        assert!(body(MOE, symbol).contains("moe_decode_rank("));
    }
    for rows in 1usize..=16 {
        for modulus in [1, 2, 3, 8, 31, 32, 33, 127, 128, 255, 256] {
            let ids: Vec<i32> = (0..rows * 8)
                .map(|i| 255 - ((i * 37 + (i / 8) * 7) % modulus) as i32)
                .collect();
            let expected = moe_build_expert_groups_v13_ref(&ids, rows).unwrap();
            let mut counts = [0u32; 256];
            for (slot, &e) in ids.iter().enumerate() {
                counts[e as usize] += 1 << ((slot >> 5) * 8);
            }
            let sum = |v: u32| v.to_le_bytes().into_iter().map(u32::from).sum::<u32>();
            let mut prefix = 0;
            let offsets = counts.map(|packed| {
                let pos = prefix;
                prefix += sum(packed) + (u32::from(packed != 0) << 16);
                pos
            });
            assert_eq!(expected.num_active, (prefix >> 16) as usize);
            for (slot, &e) in ids.iter().enumerate() {
                let warp = slot >> 5;
                let earlier = sum(counts[e as usize] & ((1 << (warp * 8)) - 1));
                let within = ids[warp * 32..slot].iter().filter(|&&id| id == e).count();
                let group = (offsets[e as usize] >> 16) as usize;
                let start = (offsets[e as usize] & 0xffff) as usize;
                assert_eq!(expected.active_experts[group], e);
                assert_eq!(expected.group_offsets[group], start as i32);
                assert_eq!(
                    expected.group_entries[start + earlier as usize + within],
                    slot as i32
                );
            }
        }
    }
}

#[test]
fn warp_max_preserves_underflow_zero_and_first_tie() {
    assert!(MOE.contains("__reduce_max_sync("));
    assert!(MOE.contains("__reduce_min_sync("));
    let candidates = [-2.0f32, 0.0, f32::MIN_POSITIVE, 0.125, 0.5, 0.50000006, 1.0];
    for &a in &candidates {
        for &b in &candidates {
            let bits = (a.to_bits() as i32).max(b.to_bits() as i32);
            let winner = if a.to_bits() as i32 == bits { 0 } else { 1 };
            assert_eq!(winner, usize::from(b > a));
            assert_eq!(f32::from_bits(bits as u32), a.max(b));
        }
    }
}

#[test]
fn warp_router_keeps_dynamic_winners_out_of_local_memory() {
    let router = body(MOE, "void moe_warp_top8(");
    assert!(router.contains("if (j * 32 + lane == bi) p[j] = -2.0f;"));
    for winner in 0..256 {
        let mut cleared = Vec::new();
        for lane in 0..32 {
            for j in 0..8 {
                if j * 32 + lane == winner {
                    cleared.push((j, lane));
                }
            }
        }
        assert_eq!(cleared, [(winner >> 5, winner & 31)]);
    }
}

#[test]
fn short_planner_keeps_scalar_loads_while_long_waves_use_four_ids() {
    let long = body(MOE, "void moe_group_and_plan_tiles_v34_sm120(");
    let short = body(MOE, "void moe_w4a4_group_and_plan_m16_v34_sm120(");
    assert_eq!(long.matches("moe_route_four<").count(), 2);
    assert!(!short.contains("moe_route_four<"));
    assert_eq!(short.matches("const int e = topk_ids[i];").count(), 2);
    for rows in [
        9, 12, 16, 31, 32, 33, 64, 127, 128, 129, 256, 384, 447, 448, 511, 512, 513, 639, 640, 641,
        1023, 1024, 2048, 4096, 10240, 16384,
    ] {
        let mut visits = vec![0u8; rows * 8];
        for thread in 0..256 {
            for i in (thread..rows * 2).step_by(256) {
                for x in &mut visits[i * 4..i * 4 + 4] {
                    *x += 1;
                }
            }
        }
        assert!(visits.iter().all(|&n| n == 1));
    }
}

#[test]
fn decode_scale_fetches_keep_both_bytes_in_their_original_pairs() {
    let load = body(MOE, "uint16_t moe_decode_scale(");
    assert!(load.contains("ld.global.nc.L1::no_allocate.L2::64B.u16"));
    assert!(load.contains("ld.global.nc.L1::no_allocate.L2::128B.u16"));
    assert!(!load.contains("ld.global.nc.L1::no_allocate.L2::256B.u16"));
    assert_eq!(load.matches("return __ldg(ptr);").count(), 1);
    assert!(load.contains("#else\n    return __ldg(ptr);"));
    let gate = body(MOE, "void moe_nvfp4_gate_up_swiglu_v33_sm120(");
    let down = body(MOE, "void moe_nvfp4_down_atomic_v32_sm120(");
    for ptr in ["gs_ptr", "us_ptr"] {
        for offset in ["", " + 32"] {
            assert!(gate.contains(&format!("moe_decode_scale<128>({ptr} + lane{offset})")));
        }
    }
    for offset in [0, 1] {
        assert!(down.contains(&format!("moe_decode_scale<64>(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + {offset}) * 32) + hl)")));
    }
    for width in [64, 128] {
        let lanes = width / 4;
        let mut visits = vec![0; width];
        for lane in 0..lanes {
            for pass in 0..2 {
                let offset = lane * 2 + pass * width / 2;
                visits[offset] += 1;
                visits[offset + 1] += 1;
            }
        }
        assert!(visits.iter().all(|&n| n == 1));
    }
}

#[test]
fn decode_gate_overlaps_x_staging_with_weight_reads_before_first_use() {
    let gate = body(MOE, "void moe_nvfp4_gate_up_swiglu_v33_sm120(");
    let start = gate
        .find("v9p_cp_async_ca_16(&s_x[t][sm_store_idx]")
        .unwrap();
    let issue = gate.find("v9p_cp_async_commit()").unwrap();
    let weights = gate.rfind("const uint4 gw0 = ld_l2_256b_u4_sm120").unwrap();
    let wait = gate.find("v9p_cp_async_wait<0>()").unwrap();
    let dot = gate
        .find("moe_gate_up_group_chunk_smem_v33_sm120<4>")
        .unwrap();
    assert!(start < issue && issue < weights && weights < wait);
    assert!(gate[wait..dot].contains("__syncthreads();"));
    assert!(gate[dot..].contains("if (base + 4 < end)"));
}

#[test]
fn wide_down_protects_the_last_token_read_before_reloading_tile_metadata() {
    let kernel = body(WIDE, "void moe_w4a4_tma_down_reduce_wide_l2_impl(");
    let tail = kernel.rsplit_once("s_tok[").unwrap().1;
    let guard = "if (work + gridDim.x < strip_work || strip + 1 < NUM_STRIPS) {";
    let before_next = tail.split_once(guard).unwrap().1;
    assert!(before_next.trim_start().starts_with("__syncthreads();"));
    for strips in [1, 2, 4] {
        for count in [1, 563, 564, 565, 1128, 1149] {
            for block in 0..564 {
                let sequence = (0..strips)
                    .flat_map(|strip| (block..count).step_by(564).map(move |work| (strip, work)))
                    .collect::<Vec<_>>();
                for (step, &(strip, work)) in sequence.iter().enumerate() {
                    assert_eq!(
                        work + 564 < count || strip + 1 < strips,
                        step + 1 < sequence.len()
                    );
                }
            }
        }
    }
}

#[test]
fn partitioned_plan_scatter_offsets_are_disjoint_even_for_skew_and_partial_blocks() {
    let planner = body(MOE, "void moe_group_and_plan_tiles_v34_sm120(");
    assert!(planner.contains("if (blockIdx.x == 0)"));
    assert!(planner.contains("s_cur[tid] = off + previous;"));
    let helper = body(MOE, "void moe_route_four(");
    assert!(helper.contains("i < first ? earlier : counts"));
    for rows in [512usize, 513, 1024, 4097, 10240, 16385] {
        let ids: Vec<_> = (0..rows * 8)
            .map(|n| {
                if n & 3 == 0 {
                    7
                } else {
                    (n * 53 + n / 19) & 255
                }
            })
            .collect();
        for parts in [1, 2, 3, 7, 16, 31] {
            let step = rows.div_ceil(parts) * 8;
            let mut output = vec![usize::MAX; ids.len()];
            for block in 0..parts {
                let begin = (step * block).min(ids.len());
                let end = (begin + step).min(ids.len());
                let mut before = [0usize; 256];
                let mut after = [0usize; 256];
                for &expert in &ids[..begin] {
                    before[expert] += 1;
                }
                for &expert in &ids[begin..] {
                    after[expert] += 1;
                }
                let mut total = 0;
                let mut cursor = std::array::from_fn::<_, 256, _>(|e| {
                    let slot = total + before[e];
                    total += before[e] + after[e];
                    slot
                });
                assert_eq!(total, ids.len());
                for index in (begin..end).rev() {
                    let position = &mut cursor[ids[index]];
                    assert_eq!(output[*position], usize::MAX);
                    output[*position] = index;
                    *position += 1;
                }
            }
            assert!(output.iter().all(|&i| i < ids.len()));
            assert!(output.windows(2).all(|pair| {
                let key = |slot: usize| (ids[slot], slot / step);
                key(pair[0]) <= key(pair[1])
            }));
        }
    }
}

#[test]
fn wide_down_staging_keeps_all_tensor_operands_in_distinct_shared_banks() {
    let kernel = body(WIDE, "void moe_w4a4_tma_down_reduce_wide_l2_impl(");
    assert!(kernel.contains("s_a_full[4][64][64]"));
    assert!(kernel.contains("s_a_full[kt][ar][sw_ac]"));
    assert!(kernel.contains("s_asc_full[ar][sc ^ (((ar >> 2) & 3) << 3)]"));
    assert!(kernel.contains("((lr & 3) << 3)"));
    let disjoint = |words: Vec<usize>| {
        let mut banks = [None; 32];
        for address in words {
            let bank = &mut banks[address & 31];
            assert!(bank.is_none() || *bank == Some(address));
            *bank = Some(address);
        }
    };
    for kt in 0..4 {
        for base in (0..64).step_by(16) {
            for col in (0..64).step_by(16) {
                disjoint(
                    (0..32)
                        .map(|lane| {
                            let row = base + lane / 4;
                            let offset = (col + (lane & 3) * 4) ^ (((row >> 1) & 3) << 4);
                            (kt * 4096 + row * 64 + offset) >> 2
                        })
                        .collect(),
                );
            }
            for sub in 0..2 {
                disjoint(
                    (0..32)
                        .map(|lane| {
                            let row = base + lane / 4 + ((lane & 1) << 3);
                            let offset = (kt * 8 + sub * 4) ^ (((row >> 2) & 3) << 3);
                            (row * 32 + offset) >> 2
                        })
                        .collect(),
                );
            }
        }
    }
    for nw in 0..4 {
        for nt in 0..2 {
            for half in [0, 16] {
                let mut stores = Vec::new();
                for lane in half..half + 16 {
                    let g = lane >> 2;
                    let column = nw * 16 + nt * 8 + (lane & 3) * 2;
                    let physical = column ^ ((g & 3) << 3);
                    for row in [g, g + 8] {
                        assert_eq!(physical ^ ((row & 3) << 3), column);
                    }
                    stores.extend([g * 64 + physical, g * 64 + physical + 1]);
                }
                disjoint(stores);
            }
        }
    }
}

#[test]
fn m16_down_does_not_declare_cache_policy_for_an_inactive_variant() {
    let down = body(MOE, "void moe_w4a4_tma_down_reduce_m16_v34_sm120(");
    assert!(!down.contains("const bool cache_w = (e_cnt > 16);"));
    assert!(down.contains("if (e_cnt > 16)"));
}

#[test]
fn gate_scale_staging_covers_whole_cache_sectors_and_distinct_shared_banks() {
    let gate = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120(");
    let setup = gate.split_once("v9p_cp_async_commit();").unwrap().0;
    assert_eq!(setup.matches("for (int q = 0; q < 4; ++q)").count(), 2);
    assert_eq!(setup.matches("const int group = q * 4 + t;").count(), 2);
    assert_eq!(
        setup
            .matches("const int dst = moe_scale_offset(ar, group);")
            .count(),
        2
    );
    assert!(gate.contains("s_asc[64][128]"));
    assert!(gate.contains("s_gsc[64][128]"));
    assert!(gate.contains("s_usc[64][128]"));
    assert!(gate.contains("moe_scale_offset(sr, kt)"));
    assert!(gate.contains("moe_scale_offset(n, kt)"));
    let issue = gate.find("v9p_cp_async_commit();").unwrap();
    let wait = gate.find("v9p_cp_async_wait<0>();").unwrap();
    let start = gate.find("for (int kt = 0; kt < 16; ++kt)").unwrap();
    assert!(issue < start && start < wait);
    let offset = |row: usize, group: usize| (group ^ ((row & 3) << 2) ^ ((row >> 2) & 3)) * 8;
    let mut storage = [[usize::MAX; 16]; 64];
    for wave in 0..16 {
        for quarter in 0..4 {
            let mut banks = [false; 16];
            for tid in wave * 16..wave * 16 + 16 {
                let row = tid >> 2;
                let group = (tid & 3) + quarter * 4;
                let index = offset(row, group) / 8;
                assert_eq!(storage[row][index], usize::MAX);
                assert!(!banks[index]);
                banks[index] = true;
                storage[row][index] = group * 8;
            }
        }
    }
    for base in (0..64).step_by(16) {
        for kt in 0..16 {
            let mut banks = [false; 16];
            for (row, values) in storage.iter().enumerate().skip(base).take(16) {
                let index = offset(row, kt) / 8;
                assert!(!banks[index]);
                banks[index] = true;
                assert_eq!(values[index], kt * 8);
            }
        }
    }
}

#[test]
fn multi_block_launch_requires_the_partitioned_kernel_symbol() {
    let legacy = "moe_group_and_plan_tiles_v34_sm120";
    let partitioned = "moe_plan_two_widths_pro6000_sm120a";
    let signature = |name: &str| {
        MOE.split_once(&format!("void {name}("))
            .unwrap()
            .1
            .split_once(')')
            .unwrap()
            .0
    };
    assert_eq!(signature(legacy).split(',').count(), 7);
    assert_eq!(signature(legacy), signature(partitioned));
    let negotiation = CONFIG.split_once("let pro6000_moe_plan = ").unwrap().1;
    let negotiation = negotiation.split_once("};").unwrap().0;
    assert!(negotiation.contains(&format!("if let Some(plan) = opt(\"{partitioned}\")")));
    assert!(negotiation.contains("v34[V34_MOE_GROUP_AND_PLAN].replace(plan).is_some()"));
    assert!(negotiation.contains("true"));
    assert!(negotiation.contains("false"));
    let launch = body(LAYERS, "fn dispatch_moe_w4a4_prefill(");
    assert!(launch.contains("let dual = !short_down && k.pro6000_moe_plan;"));
    assert!(launch.contains("let plan_blocks = if dual { 32 } else { 1 };"));
    assert!(launch.contains("launch(plan, plan_blocks, 256, &mut plan_args)"));
    assert!(launch.contains("let mut p_down_tiles = if dual { p_act } else { p_tiles };"));
    assert!(
        launch.contains("let mut p_gate_tiles = if short_gate { p_tiles } else { p_down_tiles };")
    );
    assert_eq!(launch.matches("v34_tma_moe_seed_ptrs(").count(), 1);
    assert_eq!(launch.matches("V34_KERNEL_ABI[").count(), 3);
}

#[test]
fn expert_image_uses_one_architecture_switch_for_the_measured_kernels() {
    for source in [MOE, COMMON, WIDE] {
        assert!(source.contains("#if defined(QWEN4_PRO6000_SM120A)"));
        for name in source.split("QWEN4_PRO6000_").skip(1) {
            assert!(
                name.starts_with("SM120A)"),
                "unexpected experiment {}",
                name.lines().next().unwrap()
            );
        }
    }
}

#[test]
fn m16_prefetch_preserves_the_previous_scale_until_all_its_reads_finish() {
    let gate = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(");
    let down = body(MOE, "void moe_w4a4_tma_down_reduce_m16_v34_sm120(");
    assert!(gate.contains("s_gsc[5][64][8]"));
    assert!(!gate.contains("uint8_t s_wg[3][64][64];"));
    assert!(!gate.contains("uint8_t s_wu[3][64][64];"));
    assert!(gate.contains("s_usc[5][64][8]"));
    assert!(gate.contains("const int dst = (kt + t) % 5;"));
    assert!(down.contains("s_wsc[4][64][8]"));
    assert!(down.contains("uint8_t s_a[2][16][64];"));
    assert!(down.contains("uint8_t s_w[2][64][64];"));
    assert_eq!(down.matches("const int st = kt & 1;").count(), 3);
    for kernel in [gate, down] {
        assert!(kernel.contains("cp_async_8_zfill_v26("));
        assert!(kernel.contains("wr0 ^ (t << 2)"));
        assert!(kernel.contains("[sc_stage][n ^ sc_mask][so]"));
    }
    let mut slots = [None; 5];
    for kt in 0..16 {
        if kt % 4 == 0 {
            for t in 0..4 {
                let dst = (kt + t) % 5;
                assert!(slots[dst].is_none());
                slots[dst] = Some(kt + t);
            }
        }
        if kt > 0 {
            assert_eq!(slots[(kt - 1) % 5].take(), Some(kt - 1));
        }
    }
    assert_eq!(slots[0].take(), Some(15));
    for block in 0..8 {
        let mut banks = [false; 16];
        for tid in block * 16..block * 16 + 16 {
            let row = tid >> 2;
            let subgroup = tid & 3;
            let physical = row ^ (subgroup << 2);
            assert!(!banks[physical & 15]);
            banks[physical & 15] = true;
            assert_eq!(physical ^ (subgroup << 2), row);
            assert_eq!((physical + 32) ^ (subgroup << 2), row + 32);
        }
    }
}

#[test]
fn wide_output_reuses_weight_storage_after_the_last_weight_barrier() {
    let kernel = body(WIDE, "void moe_w4a4_tma_down_reduce_wide_l2_impl(");
    assert!(kernel.contains("union __align__(128) WideScratch"));
    assert!(kernel.contains("float out[32][64]"));
    assert!(kernel.contains("s_wsc[4][64][8]"));
    let weights = kernel.rfind("lds_b32_v26(&s_w[").unwrap();
    let write = kernel.find("&s_out[out_row][lc]").unwrap();
    assert!(kernel[weights..write].contains("__syncthreads();"));
    let end = kernel.rsplit_once("&s_out[lr][").unwrap().1;
    assert!(end.contains("M_STEPS == 2 && ng + 1 < N_GROUP"));
    for rows in 1..=64 {
        for steps in [1, 2] {
            let mut hits = [[0; 64]; 64];
            for half in 0..2 {
                for first in (0..2).step_by(steps) {
                    let base = half * 32 + first * 16;
                    if base >= rows {
                        continue;
                    }
                    for warp in 0..8 {
                        for row in (warp..(rows - base).min(16 * steps)).step_by(8) {
                            let source = half * 32 + (first + row / 16) * 16 + row % 16;
                            assert_eq!(source, base + row);
                            for lane in 0..32 {
                                let physical = (lane * 2) ^ ((row & 3) << 3);
                                hits[source][physical] += 1;
                                hits[source][physical + 1] += 1;
                            }
                        }
                    }
                }
            }
            for (row, touched) in hits.iter().enumerate() {
                assert_eq!(touched, &[i32::from(row < rows); 64]);
            }
        }
    }
}

#[test]
fn decode_activation_staging_covers_only_live_tokens_and_drains_before_compute() {
    let gate = body(MOE, "void moe_nvfp4_gate_up_swiglu_v33_sm120(");
    assert!(gate.contains("if (t != 0 && t >= n) continue;"));
    let dot = body(COMMON, "void moe_gate_up_group_chunk_smem_v33_sm120(");
    assert!(dot.contains("t == 0 || t < n"));
    let down = body(MOE, "void moe_nvfp4_down_atomic_v32_sm120(");
    let first = down.find("stage_mid(beg);").unwrap();
    let weights = down.find("const uint4 w0_raw =").unwrap();
    let wait = down.find("v9p_cp_async_wait<0>();").unwrap();
    let sync = down[wait..].find("__syncthreads();").unwrap() + wait;
    let read = down.find("const uint4 mr0 = s_mid[k]").unwrap();
    let refill = down.find("stage_mid(base + 4);").unwrap();
    assert!(first < weights && weights < wait && wait < sync && sync < read && read < refill);
    assert!(down[read..refill].contains("__syncthreads();"));
    for count in 1usize..=16 {
        let mut loaded = vec![0; count];
        for base in (0..count).step_by(4) {
            let n = (count - base).min(4);
            for t in 0..4 {
                if t == 0 || t < n {
                    loaded[base + t] += 1;
                }
            }
        }
        assert!(loaded.into_iter().all(|hits| hits == 1));
    }
}

#[test]
fn grouped_down_reads_live_scales_with_the_first_warp_after_the_weight_fetch() {
    let down = body(MOE, "void moe_nvfp4_down_atomic_v32_sm120(");
    let weights = down.find("const uint4 w0_raw =").unwrap();
    let write = down.find("if (tid < chunk_n)").unwrap();
    let sync = down.find("v9p_cp_async_wait<0>();").unwrap();
    assert!(weights < write && write < sync);
    assert!(down[write..sync].contains("s_ent[tid] = ent;"));
    assert!(down[write..sync].contains("s_wscale[tid] = topk_weights[ent] * dts;"));
    assert!(!down.contains("staged_entry"));
}

#[test]
fn padded_decode_metadata_allows_parallel_loads_for_inactive_groups() {
    for name in [
        "void moe_build_expert_groups_v13_sm120(",
        "void fused_top8_groups_and_shared_down_v20_sm120(",
    ] {
        let producer = body(MOE, name);
        assert!(producer.contains("active_experts[i] = -1;"));
        assert!(producer.contains("group_entries[i] = -1;"));
        assert_eq!(producer.matches("group_entries[i] =").count(), 1);
        assert!(producer.contains("group_offsets[i] = total;"));
        assert!(producer.contains("group_offsets[128] = total;"));
    }
    for name in [
        "void moe_nvfp4_gate_up_swiglu_v33_sm120(",
        "void moe_nvfp4_down_atomic_v32_sm120(",
    ] {
        let consumer = body(MOE, name);
        let guard = consumer.find("if (g >= 128 ||").unwrap();
        let expert = consumer.find("const int e = active_experts[g];").unwrap();
        let check = consumer.find("if ((beg >= end) | (e < 0))").unwrap();
        assert!(guard < expert && expert < check);
    }
    for slots in (8..=128).step_by(8) {
        for live in 1..=slots {
            let mut offsets = [slots; 129];
            let mut experts = [-1; 128];
            for i in 0..live {
                offsets[i] = i * slots / live;
                experts[i] = i as i32;
            }
            for i in 0..128 {
                let inactive = (offsets[i] >= offsets[i + 1]) | (experts[i] < 0);
                assert_eq!(inactive, i >= live);
            }
        }
    }
}

#[test]
fn decode_split_grid_covers_each_row_and_preserves_the_original_grid() {
    let down = body(MOE, "void moe_nvfp4_down_atomic_v32_sm120(");
    assert!(down.contains("const int row_base = blockIdx.x * 32 + hw * 2;"));
    assert!(down.contains("constexpr int outputs = 2;"));
    assert!(down.contains("#pragma unroll 1\n        for (int r = 0; r < outputs; ++r)"));
    assert!(down.contains("const uint4 wr = r == 0 ? w0_raw : w1_raw;"));
    let last = down
        .split_once("if (chunk_n == 1)")
        .unwrap()
        .1
        .split_once("break;")
        .unwrap()
        .0;
    assert!(last.contains("dot(w0_raw, sc0, 0)"));
    assert!(last.contains("dot(w1_raw, sc1, 0)"));
    assert_eq!(last.matches("red.relaxed.gpu.global.add.v2.f32").count(), 1);
    for blocks in [32, 64] {
        let rows = 128 / blocks;
        let mut seen = [false; 2048];
        for block in 0..blocks {
            for hw in 0..16 {
                let start = (block * 16 + hw) * rows;
                if blocks == 32 {
                    assert_eq!(start, block * 64 + hw * 4);
                }
                assert_eq!(start % rows, 0);
                for row in &mut seen[start..start + rows] {
                    assert!(!*row);
                    *row = true;
                }
            }
        }
        assert!(seen.iter().all(|hit| *hit));
    }
}

#[test]
fn decode_warp_router_replays_the_four_original_reductions_bit_for_bit() {
    let route = body(MOE, "void moe_decode_warp_top8(");
    assert!(route.contains("sum[j] = p[j] + p[j + 4];"));
    assert!(route.contains("((sum[0] + sum[1]) + sum[2]) + sum[3]"));
    assert!(route.contains("sum[j] += __shfl_xor_sync("));
    assert!(route.contains("moe_warp_top8("));
    for seed in 0..32 {
        let values = std::array::from_fn::<_, 256, _>(|i| {
            let bits = (i * 17 + seed * 37) % 80;
            (1.0 + (i as f32 * 0.003)) * 2f32.powi(-(bits as i32))
        });
        let mut expected = [0.0; 4];
        let mut replay = [[0.0; 32]; 4];
        for w in 0..4 {
            let mut group = [0.0; 32];
            for lane in 0..32 {
                group[lane] = values[32 * w + lane] + values[32 * w + lane + 128];
            }
            replay[w] = group;
            for shift in [16, 8, 4, 2, 1] {
                let old = replay[w];
                for lane in 0..32 {
                    replay[w][lane] += old[lane ^ shift];
                }
                for lane in 0..shift {
                    group[lane] += group[lane + shift];
                }
            }
            expected[w] = group[0];
        }
        let total: f32 = expected.iter().sum();
        for lane in 0..32 {
            let sum: f32 = replay.iter().map(|row| row[lane]).sum();
            assert_eq!(sum.to_bits(), total.to_bits());
        }
    }
}

#[test]
fn one_decode_block_routes_up_to_eight_tokens_without_a_global_counter() {
    let route = body(MOE, "void fused_top8_groups_and_shared_down_v20_sm120(");
    assert!(route.contains("for (int tok = warp_id; tok < B; tok += 4)"));
    assert!(!MOE.contains("fused_top8_groups_eight_"));
    assert!(route.contains("if (tid >= B * 8) s_ids[tid] = 0x7fffffff;"));
    let path = route
        .split_once("if (blockIdx.x != 0)")
        .unwrap()
        .1
        .split_once("const int tok = blockIdx.x;")
        .unwrap()
        .0;
    assert!(!path.contains("router_done"));
    assert!(path.contains("__syncthreads();"));
    for batch in 1..=8 {
        let mut writes = [0; 128];
        for warp in 0..4 {
            for token in (warp..batch).step_by(4) {
                for lane in 0..8 {
                    writes[token * 8 + lane] += 1;
                }
            }
        }
        for n in &mut writes[batch * 8..] {
            *n += 1;
        }
        assert_eq!(writes, [1; 128]);
    }
}

#[test]
fn shared_projection_reuses_one_aligned_tile_across_both_widths() {
    let tile = body(MOE, "struct __align__(16) MoeSharedTile {");
    assert!(tile.contains("__nv_bfloat16 x[32][V28_X_LD];"));
    assert!(tile.contains("uint8_t weights[128][V28_W_LD];"));
    assert!(tile.contains("uint8_t scales[128][4];"));
    assert!(COMMON.contains("#define V28_X_LD 72"));
    assert!(COMMON.contains("#define V28_W_LD 48"));
    let mut bytes = 0;
    for size in [32 * 72 * 2, 128 * 48, 128 * 4] {
        assert_eq!(bytes % 16, 0);
        bytes += size;
    }
    assert_eq!(bytes, 11_264);
    let launch = body(MOE, "void shared_down_bf16_tc_gated_v34_sm120(");
    let block = body(MOE, "void shared_down_projection(");
    assert_eq!(launch.matches("__shared__ MoeSharedTile tile;").count(), 1);
    assert_eq!(launch.matches("M, N, K, tile);").count(), 3);
    assert!(!block.contains("__shared__"));
    assert!(block.contains("if (col0 < N) {"));
}

#[test]
fn shared_projection_columns_are_written_once_after_the_primary_wait() {
    let launch = body(MOE, "void shared_down_bf16_tc_gated_v34_sm120(");
    let wait = launch.find("pdl_wait_primary();").unwrap();
    let wide = launch.find("shared_down_projection<128>(").unwrap();
    let narrow = launch.find("shared_down_projection<64>(").unwrap();
    let publish = launch.find("pdl_launch_dependents();").unwrap();
    assert!(wait < wide && wide < narrow && narrow < publish);
    assert!(launch[wait..wide].contains("gridDim.x * 128u == (unsigned)N"));
    let kernel = body(MOE, "void shared_down_projection(");
    assert!(kernel.contains("N_TILE == 128"));
    assert!(kernel.contains("warp * warp_n_stride + nt * 8 + 2 * tq"));
    for n in (16usize..=2048).step_by(16) {
        for tile in [64, 128] {
            if tile == 128 && n % 128 != 0 {
                continue;
            }
            let grid = n.div_ceil(tile);
            assert_eq!(grid * 128 == n, tile == 128);
            let mut visits = vec![0; n];
            for block in 0..grid {
                for warp in 0..4 {
                    for nt in 0..tile / 32 {
                        for tq in 0..4 {
                            let column = block * tile + warp * (tile / 4) + nt * 8 + 2 * tq;
                            if column < n {
                                visits[column] += 1;
                                visits[column + 1] += 1;
                            }
                        }
                    }
                }
            }
            assert!(visits.iter().all(|&writes| writes == 1));
        }
    }
}

#[test]
fn shared_projection_matrix_loads_match_all_padded_bfloat_pairs() {
    let kernel = body(MOE, "void shared_down_projection(");
    let read = kernel.find("reinterpret_cast<const float4*>(X +").unwrap();
    let fill = kernel
        .find(": make_float4(0.0f, 0.0f, 0.0f, 0.0f)")
        .unwrap();
    let first = kernel
        .find("ldmatrix_m8n8_x4_bf16_v36(&s_x[mr][mc]")
        .unwrap();
    let second = kernel
        .find("ldmatrix_m8n8_x4_bf16_v36(&s_x[mr + 16][mc]")
        .unwrap();
    assert!(read < fill && fill < first && first < second);
    assert!(kernel.contains("const int mr = lane & 15;"));
    assert!(kernel.contains("const int mc = (kb << 4) + ((lane & 16) >> 1);"));
    assert!(COMMON.contains("#define V28_X_LD 72"));
    for tile in 0..2 {
        for kb in 0..4 {
            for part in 0..4 {
                let mut banks = [false; 32];
                for g in 0..8 {
                    let provider = part * 8 + g;
                    let row = tile * 16 + (provider & 15);
                    let col = kb * 16 + ((provider & 16) >> 1);
                    let base = row * 72 + col;
                    assert_eq!(base % 8, 0);
                    for t in 0..4 {
                        let bank = (base / 2 + t) % 32;
                        assert!(!banks[bank]);
                        banks[bank] = true;
                        assert_eq!(row, tile * 16 + g + (part & 1) * 8);
                        assert_eq!(col + 2 * t, kb * 16 + (part >> 1) * 8 + 2 * t);
                    }
                }
            }
        }
    }
}

#[test]
fn shared_projection_prefetch_is_read_only_until_the_barrier() {
    let kernel = body(MOE, "void shared_down_projection(");
    let put = kernel.find("commit_tile();").unwrap();
    let prefetch = kernel.find("prefetch_tile(kt + 1);").unwrap();
    let read = kernel.find("for (int kb = 0; kb < 4; ++kb)").unwrap();
    let next = kernel
        .split_once("auto prefetch_tile =")
        .unwrap()
        .1
        .split_once("auto commit_tile =")
        .unwrap()
        .0;
    assert!(put < prefetch && prefetch < read);
    assert!(!next.contains("s_x[") && !next.contains("s_w[") && !next.contains("s_wsc["));
    assert!(kernel[put..prefetch].contains("__syncthreads();"));
    assert!(kernel[read..].contains("__syncthreads();"));
    assert!(kernel.contains("fp4x2_scaled_bf16x2_v28(s_w[nr][b_off], sc)"));
    assert!(kernel.contains("fp4x2_scaled_bf16x2_v28(s_w[nr][b_off + 4], sc)"));
    assert!(!kernel.contains("__hmul2"));
}

#[test]
fn shared_down_waits_for_the_router_and_scales_before_conversion() {
    let route = body(MOE, "void fused_top8_groups_and_shared_down_v20_sm120(");
    let wait = route.rfind("pdl_wait_primary();").unwrap();
    let read = route
        .find("reinterpret_cast<const float4*>(sh_mid")
        .unwrap();
    let max = route
        .find("const float wm = warp_reduce_max_sm120(")
        .unwrap();
    let inverse = route.find("s_inv[tid] =").unwrap();
    let scale = route.find("const float inv = s_inv[b];").unwrap();
    let convert = route
        .find("__floats2half2_rn(m.x * inv, m.y * inv)")
        .unwrap();
    let project = route
        .find("nvfp4_tc_accum_v17_sm120(st, &s_mid[0][0]")
        .unwrap();
    assert!(wait < read && read < max && max < inverse);
    assert!(inverse < scale && scale < convert && convert < project);
    for (start, end) in [(max, inverse), (inverse, scale), (convert, project)] {
        assert!(route[start..end].contains("__syncthreads();"));
    }
    assert!(!route[wait..project].contains("float4 values[8]"));
}

#[test]
fn router_split_geometry_follows_the_loaded_symbol_and_keeps_the_base_fallback() {
    use qwen4_server::gpu_engine::{
        v18_router_shared_gu_launch, v18_router_shared_gu_splitk_launch,
    };

    let launch = body(LAYERS, "fn launch_v18_router_shared_gu(");
    let lookup = CONFIG
        .split_once("router_shared_gu_splitk: opt(")
        .unwrap()
        .1;
    let local = lookup
        .find("fused_router_and_shared_gate_up_pro6000_sm120a")
        .unwrap();
    let cluster = lookup
        .find("fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a")
        .unwrap();
    assert!(local < cluster);
    assert!(lookup[local..cluster].contains(".map(|f| (f, true))"));
    assert!(lookup[local..cluster].contains(".or_else(||"));
    assert!(lookup[cluster..].contains(".map(|f| (f, false))"));
    assert!(launch.contains("ctx.sm_grid.sm_count >= 120"));
    assert!(launch.contains("(k_arg & 255) == 0"));
    assert!(launch.contains("ctx.k.router_shared_gu_splitk.as_ref()"));
    assert!(launch.contains("v18_router_shared_gu_splitk_launch(n_sh as usize, *single_block)"));
    assert!(launch.contains("(func, v18_router_shared_gu_launch(n_sh as usize))"));
    for n in [1usize, 15, 16, 17, 511, 512, 513] {
        let tiles = 17 + (n as u32).div_ceil(16);
        let base = v18_router_shared_gu_launch(n);
        let local = v18_router_shared_gu_splitk_launch(n, true);
        let cluster = v18_router_shared_gu_splitk_launch(n, false);
        assert_eq!(base, ((tiles, 1, 1), (128, 1, 1)));
        assert_eq!(local, ((tiles, 1, 1), (512, 1, 1)));
        assert_eq!(cluster, ((tiles * 4, 1, 1), (128, 1, 1)));
    }
}

#[test]
fn local_expert_projection_preserves_four_split_order_and_one_writer_per_score() {
    let alternate = "fused_router_and_shared_gate_up_pro6000_sm120a";
    let original = "fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a";
    let signature = |name| {
        WIDE.split_once(&format!("void {name}("))
            .unwrap()
            .1
            .split_once(')')
            .unwrap()
            .0
            .trim()
    };
    assert_eq!(signature(alternate), signature(original));
    assert!(WIDE.contains("#if defined(QWEN4_PRO6000_SM120A)\nextern \"C\" __global__ __launch_bounds__(512, 1)\nvoid fused_router_and_shared_gate_up_pro6000_sm120a("));
    let route = body(WIDE, &format!("void {original}("));
    for line in [
        "const int cluster_id = blockIdx.x;",
        "const int rank = threadIdx.x >> 7;",
        "const int tid = threadIdx.x & 127;",
        "float scratch[4][4][32][4];",
        "float gates[4][8][4];",
        "auto& s_red = scratch[rank];",
        "auto& s_g = gates[rank];",
        "const float sum = (partial(0) + partial(1)) + (partial(2) + partial(3));",
        "(tc_tile_sum_v17_sm120(scratch[0], l, j) + tc_tile_sum_v17_sm120(scratch[1], l, j))",
        "(tc_tile_sum_v17_sm120(scratch[2], l, j) + tc_tile_sum_v17_sm120(scratch[3], l, j))",
    ] {
        assert!(route.contains(line), "missing {line}");
    }
    let wait = route.find("pdl_wait_primary();").unwrap();
    let read = route.find("reinterpret_cast<const float4*>(x_f32").unwrap();
    let score = route
        .rfind("router_logits[(size_t)col * 256 + row_base + local_row]")
        .unwrap();
    let release = route.rfind("pdl_launch_dependents();").unwrap();
    assert!(wait < read && score < release);
    for batch in 1..=8 {
        let mut partials = [[[0u8; 16]; 8]; 4];
        for thread in 0..512 {
            let rank = thread >> 7;
            let tid = thread & 127;
            let l = tid >> 2;
            let j = tid & 3;
            let col = ((l & 3) << 1) | (j & 1);
            let row = (l >> 2) + ((j >> 1) << 3);
            if col < batch {
                partials[rank][col][row] += 1;
            }
        }
        for split in partials {
            for (col, rows) in split.into_iter().enumerate() {
                assert_eq!(rows, [u8::from(col < batch); 16]);
            }
        }
    }
}

#[test]
fn direct_projection_barrier_joins_only_the_eight_projection_warps() {
    let kernel = body(MOE, "void moe_router_top8_projected_pro6000_sm120a(");
    let partial = kernel.find("partial = moe_shared_gate_partials(").unwrap();
    let barrier = kernel.find("bar.sync 1, 256;").unwrap();
    let result = kernel
        .find("projected[b] = moe_shared_gate_sum(partial);")
        .unwrap();
    assert!(partial < barrier && barrier < result);
    let block = kernel.find("if (threadIdx.x < 32)").unwrap();
    let projection = kernel[block..partial].find("} else {").unwrap() + block;
    assert!(block < projection && projection < partial);
    assert!(!kernel[projection..barrier].contains("return;"));
}

#[test]
fn warp_top8_breaks_ties_by_global_index_across_all_lanes() {
    let router = body(MOE, "void moe_warp_top8(");
    assert!(!router.contains("for (int j = 7; j >= 0; --j)"));
    assert!(router.contains("const int2 candidate = better("));
    assert!(router.contains("__reduce_max_sync("));
    assert!(router.contains("__reduce_min_sync("));
    let prefill = body(MOE, "void moe_router_top8_256_prefill_warp_v34_sm120(");
    assert!(prefill.contains("moe_warp_top8(p, lane, my_sel_v, my_sel_i);"));
    for bins in [1, 2, 3, 8, 17, 255, 256] {
        let mut values = std::array::from_fn::<_, 256, _>(|i| ((i * 179 + 71) % bins) as f32);
        let mut order = (0..256).collect::<Vec<_>>();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        for expected in order.iter().take(8) {
            let maximum = values.iter().map(|p| p.to_bits() as i32).max().unwrap();
            let mut chosen = usize::MAX;
            for lane in 0..32 {
                let mut candidate = usize::MAX;
                for j in (0..8).rev() {
                    let index = lane + j * 32;
                    if values[index].to_bits() as i32 == maximum {
                        candidate = index;
                    }
                }
                chosen = chosen.min(candidate);
            }
            assert_eq!(chosen, *expected);
            values[chosen] = -2.0;
        }
    }
}

#[test]
fn double_activation_gate_matches_shared_slot_and_scale_indices_on_partial_tiles() {
    let gate = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120(");
    for marker in [
        "uint8_t act_stages[2][64][64];",
        "const int source_row = (mg << 5) + lane;",
        "sorted_tok_slot[e_off + row0 + source_row]",
        "__shfl_sync(0xffffffffu, lane_slot, ar & 31)",
        "__shfl_sync(0xffffffffu, lane_slot, r & 31)",
        "__shfl_sync(0xffffffffu, lane_scale, r & 31)",
        "auto& s_a = act_stages[kt & 1];",
        "stage_activation(0);",
        "stage_activation(kt + 1);",
    ] {
        assert!(gate.contains(marker), "missing {marker}");
    }
    assert!(gate.contains("cp_async_cg_16b_l2_256b_zero_sm120a(dst, src, live_ar);"));
    for live in 1..=64 {
        let slot = |row: usize| {
            if row < live {
                (row * 173 + live) as i32
            } else {
                -1
            }
        };
        for warp in 0..8 {
            let group = (warp >> 2) * 32;
            let lanes = std::array::from_fn::<_, 32, _>(|lane| slot(group + lane));
            for lane in 0..32 {
                let tid = warp * 32 + lane;
                let ar = tid >> 2;
                assert_eq!(lanes[ar & 31], slot(ar));
                for mt in 0..2 {
                    for half in 0..2 {
                        let r = group + mt * 16 + half * 8 + (lane >> 2);
                        assert_eq!(lanes[r & 31], slot(r));
                    }
                }
            }
        }
    }
}

#[test]
fn gate_weight_buffers_are_reused_only_after_the_previous_tile_is_done() {
    let gate = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120(");
    let bytes = 3 * 2 * 64 * 64 + 3 * 64 * 128;
    assert_eq!(bytes, 49_152);
    for name in ["gate_stages", "up_stages"] {
        assert!(gate.contains(&format!("uint8_t {name}[2][64][64];")));
        assert!(gate.contains(&format!("&{name}[stage][ar][sw_ac]")));
        assert!(gate.contains(&format!("{name}[kt & 1];")));
    }
    let prime = gate.find("stage_gate_weights(0);").unwrap();
    let slots = gate
        .find("sorted_tok_slot[e_off + row0 + source_row]")
        .unwrap();
    let scales = gate.find("cp_async_8_zfill_v26(&s_asc[").unwrap();
    let first = gate.find("v9p_cp_async_commit();").unwrap();
    let stage = gate.find("stage_gate_weights(kt + 1);").unwrap();
    let commit = gate.rfind("v9p_cp_async_commit();").unwrap();
    let wait = gate.rfind("v9p_cp_async_wait<1>();").unwrap();
    let drain = gate.rfind("v9p_cp_async_wait<0>();").unwrap();
    let load = gate.find("ldmatrix_m8n8_x4_bf16_v36(").unwrap();
    let act = gate.find("stage_activation(0);").unwrap();
    let next = gate.find("stage_activation(kt + 1);").unwrap();
    assert_eq!(gate.matches("v9p_cp_async_wait<0>();").count(), 1);
    assert!(prime < slots && slots < act && act < scales && scales < first);
    assert!(first < stage && stage < next && next < commit && commit < wait);
    assert!(wait < drain && drain < load && gate[drain..load].contains("__syncthreads();"));
    assert!(gate.contains("#if defined(QWEN4_PRO6000_SM120A)\n        #pragma unroll 2"));
    let unroll = 2;
    let mut buffers = [Some(0), None];
    for outer in (0..16).step_by(unroll) {
        for kt in outer..outer + unroll {
            if kt < 15 {
                assert!(buffers[(kt + 1) % 2].replace(kt + 1).is_none());
            }
            assert_eq!(buffers[kt % 2].take(), Some(kt));
        }
    }
    assert_eq!(buffers, [None; 2]);
}

#[test]
fn legacy_gate_register_prefetch_loads_partials_before_using_the_next_tile() {
    let gate = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120(");
    let loop_body = gate
        .split_once("for (int kt = 0; kt < 16; ++kt)")
        .unwrap()
        .1;
    let store = loop_body.find("s_a[ar][sw_ac]) = p_a;").unwrap();
    let fetch = loop_body.find("if (kt + 1 < 16)").unwrap();
    let load = loop_body.find("act_packed + a_row_off + nk").unwrap();
    let read = loop_body.find("lds_b32_v26(&s_a[").unwrap();
    assert!(store < fetch && fetch < load && load < read);
    assert!(loop_body[store..fetch].contains("__syncthreads();"));
    let end = loop_body.rfind("mma_nvfp4_m16n8k64_v26(").unwrap();
    let output = loop_body.find("const int blk_idx").unwrap();
    assert!(loop_body[end..output].contains("__syncthreads();"));
}

#[test]
fn paired_down_negotiates_the_wider_grid_only_with_the_matching_symbol() {
    let legacy = "moe_nvfp4_down_atomic_v32_sm120";
    let paired = "moe_nvfp4_down_atomic_pair_pro6000_sm120a";
    let declaration = format!("void {paired}(");
    assert_eq!(MOE.matches(&declaration).count(), 1);
    let head = MOE
        .split_once(&declaration)
        .unwrap()
        .0
        .rsplit_once("__global__")
        .unwrap()
        .1;
    assert!(head.contains("__launch_bounds__(256, 4)"));
    let signature = |name: &str| {
        MOE.split_once(&format!("void {name}("))
            .unwrap()
            .1
            .split_once(')')
            .unwrap()
            .0
    };
    assert_eq!(signature(legacy).split(',').count(), 10);
    assert_eq!(signature(legacy), signature(paired));
    assert!(CONFIG.contains(&format!("let pro6000_down = opt(\"{paired}\");")));
    assert!(CONFIG.contains("moe_down_grid_x: if pro6000_down.is_some() { 64 } else { 32 },"));
    assert!(CONFIG.contains("pro6000_down.or_else(|| opt(super::V32_MOE_DOWN_ATOMIC))"));
    let launch = body(LAYERS, "fn launch_v19_moe_down_atomic(");
    assert!(launch.contains("let grid = (ctx.k.moe_down_grid_x, v19_grid.1, 1);"));
}

#[test]
fn gate_retains_each_output_slot_while_staging_activations() {
    let gate = body(MOE, "void moe_nvfp4_gate_up_swiglu_v33_sm120(");
    assert!(gate.contains("slots |= uint32_t(ent_t) << (8 * t);"));
    assert!(gate.contains("const int slot = (slots >> (8 * t)) & 255;"));
    for count in 1..=4 {
        for seed in 0..128usize {
            let entries = (0..count)
                .map(|i| (seed + i * 59) % 128)
                .collect::<Vec<_>>();
            let slots = entries
                .iter()
                .enumerate()
                .fold(0u32, |word, (t, &ent)| word | ((ent as u32) << (8 * t)));
            for (t, &entry) in entries.iter().enumerate() {
                assert_eq!((slots >> (8 * t)) & 255, entry as u32);
            }
        }
    }
}

#[test]
fn gate_matrix_loads_route_the_same_four_registers_without_bank_conflicts() {
    let gate = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120(");
    assert_eq!(gate.matches("ldmatrix_m8n8_x4_bf16_v36(").count(), 2);
    assert!(gate.contains("&s_a[mr][v26_swz64(mr, mc)]"));
    assert!(gate.contains("const uint8_t* src = (lane & 16) ? &s_wu[wr][wc] : &s_wg[wr][wc];"));
    let offset = |row: usize, col: usize| row * 64 + (col ^ (((row >> 1) & 3) << 4));
    for ks in 0..2 {
        for warp in 0..8 {
            for tile in 0..2 {
                let a_base = 32 * (warp / 4) + 16 * tile;
                let w_base = 16 * (warp % 4) + 8 * tile;
                let activation = |lane: usize| offset(a_base + (lane & 15), ks * 32 + (lane & 16));
                let weight = |lane: usize| {
                    4096 * (lane / 16) + offset(w_base + (lane & 7), ks * 32 + (lane & 8) * 2)
                };
                for register in 0..4 {
                    let mut a_banks = 0;
                    let mut w_banks = 0;
                    for row in 0..8 {
                        let lane = 8 * register + row;
                        a_banks |= 1 << ((activation(lane) / 16) % 8);
                        w_banks |= 1 << ((weight(lane) / 16) % 8);
                        for t in 0..4 {
                            let bo = ks * 32 + t * 4;
                            let a =
                                offset(a_base + row + 8 * (register % 2), bo + 16 * (register / 2));
                            let w = 4096 * (register / 2)
                                + offset(w_base + row, bo + 16 * (register % 2));
                            assert_eq!(activation(lane) + t * 4, a);
                            assert_eq!(weight(lane) + t * 4, w);
                        }
                    }
                    assert_eq!(a_banks, 255);
                    assert_eq!(w_banks, 255);
                }
            }
        }
    }
}

#[test]
fn short_tiles_cover_both_output_stripes_with_one_weight_matrix_load() {
    let gate = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(");
    let down = body(MOE, "void moe_w4a4_tma_down_reduce_m16_v34_sm120(");
    for kernel in [gate, down] {
        assert_eq!(kernel.matches("ldmatrix_m8n8_x4_bf16_v36(").count(), 2);
        assert!(kernel.contains("const int mr = lane & 15;"));
        assert!(kernel.contains("const int mc = (ks << 5) + (lane & 16);"));
    }
    assert!(gate.contains("(lane & 16) ? &s_wu[stage][wr][col] : &s_wg[stage][wr][col]"));
    assert!(down.contains("bf[0][0], bf[0][1], bf[1][0], bf[1][1]"));
    for warp in 0..4 {
        for ks in 0..2 {
            for provider in 0..32 {
                let wr = (warp << 4) + ((provider & 16) >> 1) + (provider & 7);
                let col = (ks << 5) + ((provider & 8) << 1);
                for byte in 0..16 {
                    let nt = provider / 16;
                    let lane = (provider % 8) * 4 + byte / 4;
                    let row = 16 * warp + 8 * nt + lane / 4;
                    let shift = 32 * ks + (lane % 4) * 4 + 16 * ((provider / 8) % 2);
                    assert_eq!((wr, col + byte), (row, shift + byte % 4));
                }
            }
        }
    }
}

#[test]
fn each_activation_row_publishes_one_token_and_scale_before_output() {
    let kernel = body(WIDE, "void moe_w4a4_tma_down_reduce_wide_l2_impl(");
    let slots = kernel.find("sorted_tok_slot[e_off + row0 + ar]").unwrap();
    let write = kernel.find("s_tok[ar] = valid ? (ts >> 3) : -1;").unwrap();
    let scale = kernel
        .find("s_scale[ar] = valid ? (mid_gs[ts] * d_ts * topk_weights[ts]) : 0.0f;")
        .unwrap();
    let first = kernel.find("v9p_cp_async_wait<0>();").unwrap();
    let read = kernel.find("s_scale[r0]").unwrap();
    assert!(slots < write && write < scale && scale < first && first < read);
    assert!(kernel[slots..write].contains("if (t == 0)"));
    assert!(!kernel[slots..scale].contains("__syncthreads();"));
    assert!(kernel.contains(
        "#if !defined(QWEN4_PRO6000_SM120A)\n    __shared__ __align__(16) int32_t s_ts[64];"
    ));
    assert!(kernel[first..read].contains("__syncthreads();"));
    for live in 1..=64 {
        let mut rows = [None; 64];
        let mut writes = [0; 64];
        for tid in 0..256 {
            let ar = tid >> 2;
            let slot = (ar < live).then_some(ar * 257 + live);
            if tid & 3 == 0 {
                writes[ar] += 1;
                rows[ar] = slot;
            }
            assert_eq!(rows[ar], slot);
        }
        assert_eq!(writes, [1; 64]);
    }
}

#[test]
fn wide_down_uses_matrix_loads_on_every_warp_before_reusing_shared_scratch() {
    let kernel = body(WIDE, "void moe_w4a4_tma_down_reduce_wide_l2_impl(");
    assert_eq!(kernel.matches("ldmatrix_m8n8_x4_bf16_v36(").count(), 2);
    assert_eq!(kernel.matches("&s_w[st][ar][sw_ac]").count(), 2);
    let activation = kernel.find("const uint4 av = live_ar").unwrap();
    let scale = kernel.find("const uint2 asv = live_ar").unwrap();
    assert_eq!(kernel.matches("stage_w(").count(), 2);
    let prime = kernel.find("stage_w(nb, 0);").unwrap();
    let stage = kernel.find("stage_w(nb, kt + 1);").unwrap();
    let wait = kernel.find("v9p_cp_async_wait<1>();").unwrap();
    let drain = kernel.find("v9p_cp_async_wait<0>();").unwrap();
    assert!(activation < scale && scale < prime && prime < stage);
    assert!(stage < wait && wait < drain);
    let weights = kernel.find("ldmatrix_m8n8_x4_bf16_v36(&s_w[st]").unwrap();
    let activation = kernel
        .find("ldmatrix_m8n8_x4_bf16_v36(&s_a_full[kt]")
        .unwrap();
    let first = weights.min(activation);
    let last = weights.max(activation);
    let mma = kernel.find("mma_nvfp4_m16n8k64_v26(").unwrap();
    let write = kernel.find("&s_out[out_row][lc]").unwrap();
    assert!(stage < first && last < mma && mma < write);
    assert!(kernel[drain..first].contains("__syncthreads();"));
    assert!(kernel[mma..write].contains("__syncthreads();"));
    assert!(!kernel[first..mma].contains("if ("));
    assert!(kernel.contains("const int mr = (mg << 5) + (mt << 4) + (lane & 15);"));
    assert!(kernel.contains("const int wr = (nw << 4) + ((lane & 16) >> 1) + (lane & 7);"));
    assert!(kernel.contains("bf[0][0], bf[0][1], bf[1][0], bf[1][1]"));
}

#[test]
fn wide_four_element_reductions_cover_partial_rows_in_aligned_sectors() {
    let kernel = body(WIDE, "void moe_w4a4_tma_down_reduce_wide_l2_impl(");
    assert!(kernel.contains("red.relaxed.gpu.global.add.v4.f32"));
    assert!(kernel.contains("const int col4 = (lane & 15) << 2;"));
    assert!(kernel.contains("for (int lr = tid >> 4; lr < lim; lr += 16)"));
    for limit in 1..=32 {
        let mut visits = [[0; 64]; 32];
        for tid in 0..256 {
            let col = (tid % 16) * 4;
            for row in (tid / 16..limit).step_by(16) {
                let offset = col ^ ((row % 4) * 8);
                assert_eq!(offset % 4, 0);
                for i in 0..4 {
                    assert_eq!((offset + i) ^ ((row % 4) * 8), col + i);
                    visits[row][col + i] += 1;
                }
            }
        }
        for (i, row) in visits.iter().enumerate() {
            assert_eq!(row, &[i32::from(i < limit); 64]);
        }
    }
}

#[test]
fn wide_expert_output_requires_atomic_updates_in_both_strip_counts() {
    for source in [MOE, WIDE, CONFIG, LAYERS] {
        assert!(!source.contains("moe_down_slots_"));
        assert!(!source.contains("moe_sum_slots_"));
    }
    for strips in [1, 2] {
        let suffix = if strips == 1 { "" } else { "2strip_" };
        let name = format!("moe_w4a4_tma_down_reduce_{suffix}rtx5090_sm120a");
        let wrapper = body(WIDE, &format!("void {name}("));
        assert!(wrapper.contains(&format!("moe_w4a4_tma_down_reduce_wide_l2_impl<{strips}>(")));
        assert!(wrapper.contains("mid_scales, mid_gs, block_out"));
        assert!(CONFIG.contains(&format!("opt(\"{name}\")")));
    }
    let down = body(WIDE, "void moe_w4a4_tma_down_reduce_wide_l2_impl(");
    assert!(down.contains("red.relaxed.gpu.global.add.v4.f32"));
    assert!(down.contains("s_tok[tid] = valid ? (ts >> 3) : -1;"));
    assert!(down.contains("mid_gs[ts] * d_ts * topk_weights[ts]"));
    assert!(down.contains("block_out + (size_t)tok * 2048ULL + n_base + col4;"));
    let launch = body(LAYERS, "fn dispatch_moe_w4a4_prefill(");
    assert!(launch.contains("p_down_tiles, p_srt, p_w, p_mpk, p_msc, p_mgs, p_out"));
    assert!(!launch.contains("launch_ordered_sum("));
}

#[test]
fn mixed_planner_tracks_two_tile_prefixes_without_a_carry() {
    let planner = body(MOE, "void moe_plan_two_widths_pro6000_sm120a(");
    assert!(planner.contains("const bool mixed = B <= 2048;"));
    assert!(!MOE.contains("moe_group_and_plan_tiles_pro6000_sm120a("));
    assert!(planner.contains("active_experts[tid] = mixed ? toff & 65535 : toff;"));
    assert!(planner.contains("tile_offsets[tid] = toff >> 16;"));
    assert!(
        planner.contains("active_experts[256] = mixed ? (tbase + tincl) & 65535 : tbase + tincl;")
    );
    assert!(planner.contains("tile_offsets[256] = (tbase + tincl) >> 16;"));
    let gate = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(");
    assert!(gate.contains("if (blk_idx == 0) mid_gs[ts] = 1.0f;"));
    for rows in [
        256usize, 320, 384, 448, 480, 511, 512, 513, 1024, 1216, 1536, 2048,
    ] {
        for live in [1, 8, 13, 63, 127, 255, 256] {
            let mut prefix = 0;
            let mut wide = 0;
            let mut short = 0;
            for expert in 0..256 {
                let slots = if expert < live {
                    rows * 8 / live + usize::from(expert < (rows * 8 % live))
                } else {
                    0
                };
                let low = slots.div_ceil(64);
                let high = slots.div_ceil(16);
                prefix += (high << 16) | low;
                wide += low;
                short += high;
                assert!(prefix <= i32::MAX as usize);
                assert_eq!((prefix >> 16, prefix & 65535), (short, wide));
            }
        }
    }
}

#[test]
fn v34_selects_both_widths_only_when_enabled_and_loaded() {
    use qwen4_server::gpu_engine::{V34MoeTiles::*, v34_moe_tiles};
    let on = (true, true);
    for b in [
        -1, 0, 1, 8, 9, 16, 255, 256, 447, 448, 511, 512, 1024, 1025, 1152, 1280, 1920, 1952, 2048,
        2049, 10240, 12288,
    ] {
        let small = (9..=511).contains(&b).then_some(M16);
        let large = (b >= 512).then_some(M64);
        assert_eq!(v34_moe_tiles(b, on, on, false), small.or(large));
        for off in [(false, true), (true, false), (false, false)] {
            for dual in [false, true] {
                assert_eq!(v34_moe_tiles(b, on, off, dual), small);
                assert_eq!(v34_moe_tiles(b, off, on, dual), large);
                assert_eq!(v34_moe_tiles(b, off, off, dual), None);
            }
        }
        let expect = match b {
            ..=8 => None,
            9..=447 => Some(M16),
            448..=1024 => Some(M16GateM64Down),
            1025.. => Some(M64),
        };
        assert_eq!(v34_moe_tiles(b, on, on, true), expect);
    }
}

#[test]
fn decode_stages_activations_before_weight_reads_in_fixed_groups() {
    let gate = body(MOE, "void moe_nvfp4_gate_up_swiglu_v33_sm120(");
    let entries = gate
        .find("const int ent_t = group_entries[base + t];")
        .unwrap();
    let issued = gate.find("v9p_cp_async_commit();").unwrap();
    let weights = gate.find("const uint4 uw1 = ld_l2_256b_u4_sm120").unwrap();
    assert!(entries < issued && issued < weights);
    assert!(gate.contains("blockIdx.x * 8 + warp_id"));
    assert!(!gate.contains("blockDim.x"));
    assert!(!body(MOE, "void moe_nvfp4_down_atomic_v32_sm120(").contains("blockDim.x"));
}

#[test]
fn short_tile_weight_copy_starts_before_indirect_activation_addresses() {
    for name in [
        "void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(",
        "void moe_w4a4_tma_down_reduce_m16_v34_sm120(",
    ] {
        let kernel = body(MOE, name);
        let early = kernel.find("stage_weight(0);").unwrap();
        let schedule = kernel.find("sorted_tok_slot[e_off + row0 + tid]").unwrap();
        let next = kernel.find("stage_weight(kt);").unwrap();
        let commit = kernel.find("cp.async.commit_group;").unwrap();
        let wait = kernel.find("cp.async.wait_group 1;").unwrap();
        assert!(early < schedule && schedule < next && next < commit && commit < wait);
        assert!(kernel[schedule..next].contains("if (kt != 0)"));
        assert!(!kernel[..early].contains("cp_async_8_zfill_v26("));
        assert!(kernel.contains("#pragma unroll 4"));
        assert_eq!(kernel.matches("cp.async.commit_group;").count(), 1);
        let mma = kernel.rfind("mma_nvfp4_m16n8k64_v26(").unwrap();
        assert_eq!(kernel[mma..].matches("__syncthreads();").count(), 2);
    }
    for stages in [4, 16] {
        for factor in [1, 4] {
            let mut slots = [None; 2];
            slots[0] = Some(0);
            for base in (0..stages).step_by(factor) {
                for k in base..base + factor {
                    if k + 1 < stages {
                        assert!(slots[(k + 1) % 2].replace(k + 1).is_none());
                    }
                    assert_eq!(slots[k % 2].take(), Some(k));
                }
            }
            assert!(slots.iter().all(Option::is_none));
        }
    }
}

#[test]
fn measured_direct_variants_share_the_same_architecture_guard() {
    let router = body(MOE, "void moe_router_top8_256_fast_hist_v13_sm120(");
    let gate = body(MOE, "void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(");
    let down = body(MOE, "void moe_direct_down(");
    let pro = router
        .split_once("#if defined(QWEN4_PRO6000_SM120A)")
        .unwrap()
        .1
        .split_once("#else")
        .unwrap()
        .0;
    assert!(pro.contains("moe_decode_warp_top8<8>("));
    assert!(!pro.contains("__shared__"));
    assert!(gate.contains("if (aligned_32)"));
    assert!(gate.contains("s_x[smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3)] = x_u4[u0]"));
    assert!(!gate.contains("cp_async"));
    assert!(!down.contains("cp_async"));
    assert!(down.contains("constexpr int shared_stride = 36;"));
    assert!(down.contains("constexpr int shared_stride = 32;"));
}

#[test]
fn direct_shared_expert_vectors_use_all_eight_banks() {
    let down = body(MOE, "void moe_direct_down(");
    assert!(down.contains("s_sh_mid + hl * shared_stride"));
    for word in 0..8 {
        for base in [0, 8] {
            let mut banks = 0;
            for lane in base..base + 8 {
                let stored = lane * 8 + word + lane;
                let read = lane * 36 + word * 4;
                assert_eq!(stored * 4, read);
                assert!(read + 4 <= 16 * 36);
                banks |= 1 << (stored % 8);
            }
            assert_eq!(banks, 255);
        }
    }
}

#[test]
fn direct_experts_wait_before_the_first_input_read() {
    for (name, first_read) in [
        (
            "void moe_router_top8_256_fast_hist_v13_sm120(",
            "logits[(size_t)b * 256 + e]",
        ),
        (
            "void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(",
            "topk_ids[slot]",
        ),
        ("void moe_direct_down(", "ld_l2_normal_u4_sm120("),
    ] {
        let kernel = body(MOE, name);
        assert_eq!(kernel.matches("pdl_wait_primary();").count(), 1);
        assert!(kernel.find("pdl_wait_primary();").unwrap() < kernel.find(first_read).unwrap());
    }
}

#[test]
fn register_only_direct_router_preserves_eight_partial_sums_in_order() {
    let route = body(MOE, "void moe_router_top8_256_fast_hist_v13_sm120(");
    assert!(route.contains("if (warp_id != 0) return;"));
    assert!(route.contains("moe_decode_warp_top8<8>("));
    let warp = body(MOE, "void moe_decode_warp_top8(");
    assert!(warp.contains("sum[j] = p[j];"));
    assert!(warp.contains("for (int j = 4; j < 8; ++j) total += sum[j];"));
    assert!(warp.contains("hist_layer + index"));
    assert!(warp.contains("shared_ids[lane] = index;"));
    for seed in 0..128 {
        let weights = std::array::from_fn::<_, 256, _>(|i| {
            let scale = (i * 13 + seed * 149) % 67;
            (0.75 + i as f32 * 0.00125) * 2.0_f32.powi(-(scale as i32))
        });
        let mut reference = 0.0_f32;
        let mut total = [0.0_f32; 32];
        for &chunk in weights.as_chunks::<32>().0 {
            let mut table = chunk;
            let mut lanes = table;
            for offset in [16, 8, 4, 2, 1] {
                for lane in 0..offset {
                    table[lane] += table[lane + offset];
                }
                let prev = lanes;
                for lane in 0..32 {
                    lanes[lane] += prev[lane ^ offset];
                }
            }
            reference += table[0];
            for lane in 0..32 {
                total[lane] += lanes[lane];
            }
        }
        assert!(
            total
                .iter()
                .all(|value| value.to_bits() == reference.to_bits())
        );
    }
}

#[test]
fn direct_down_decodes_each_packed_byte_in_original_bf16_accumulation_order() {
    let direct = body(MOE, "void moe_direct_down(");
    assert!(direct.contains("moe_direct_weights(lo, hi);"));
    assert!(direct.contains("return s_fp4_bf16_lut[uint8_t("));
    assert!(direct.contains("__floats2bfloat162_rn(values.x, values.y)"));
    assert!(direct.contains("return __bfloat1622float2(acc);"));
    let mut pos = 0;
    for i in 0..8 {
        let op = if i == 0 { "__hmul2" } else { "__hfma2" };
        let needle = format!("{op}(pair({i}), m{}[{}]", i / 4, i % 4);
        pos += direct[pos..].find(&needle).unwrap() + needle.len();
    }
    assert!(direct.contains("dot16(raw.x, raw.y, m0r, m1r);"));
    assert!(direct.contains("dot16(raw.z, raw.w, m2r, m3r);"));
    assert!(direct.contains("fmaf(f1.x + f1.y, sc.y, v);"));
    assert!(direct.contains("moe_direct_weights(sh_w.x, sh_w.y)"));
    assert!(direct.contains("moe_direct_weights(sh_w.z, sh_w.w)"));
    let grouped = body(MOE, "void moe_nvfp4_down_atomic_v32_sm120(");
    assert!(!grouped.contains("moe_down_dot16("));
    assert!(grouped.contains("fmaf(f0.x + f0.y, scf.x, (f1.x + f1.y) * scf.y);"));
    let (a, b) = (-20.5f32, 1.0f32 / 7.0);
    let (c, d) = (23.0f32, 1.0f32 / 8.0);
    assert_ne!(a.mul_add(b, c * d), c.mul_add(d, a * b));
}

#[test]
fn m16_activation_pack_combines_four_neighbor_bytes_with_exact_word_order() {
    let pack = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(");
    assert!(pack.contains("uint32_t(b0) | (uint32_t(b1) << 8)"));
    assert!(pack.contains("__shfl_xor_sync(0xffffffffu, both, 1) << 16"));
    assert!(pack.contains("__shfl_xor_sync(0xffffffffu, pair, 2)"));
    assert!(pack.contains("__byte_perm(pair, other, 0x6420)"));
    assert!(pack.contains("__byte_perm(pair, other, 0x7531)"));
    let encode = pack.find("const uint8_t b1 =").unwrap();
    let pair = pack.find("const uint32_t pair =").unwrap();
    let write = pack.find("if (live_r && t == 0)").unwrap();
    let store = pack
        .find("reinterpret_cast<uint2*>(mid_packed + dst_pk) = make_uint2(w0, w1);")
        .unwrap();
    assert!(encode < pair && pair < write && write < store);
    for seed in 0u32..256 {
        let a = std::array::from_fn::<_, 4, _>(|i| (seed + 29 * i as u32) as u8);
        let b = std::array::from_fn::<_, 4, _>(|i| (seed * 11 + 73 * i as u32) as u8);
        let bytes =
            std::array::from_fn::<_, 8, _>(|i| if i % 2 == 0 { a[i / 2] } else { b[i / 2] });
        let permute =
            |mask| u32::from_le_bytes(std::array::from_fn(|i| bytes[(mask >> (4 * i)) & 7]));
        assert_eq!(permute(0x6420usize), u32::from_le_bytes(a));
        assert_eq!(permute(0x7531usize), u32::from_le_bytes(b));
    }
}

#[test]
fn gate_tile_widths_remain_sixteen_or_sixty_four() {
    let short = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(");
    assert_eq!(short.matches("__shfl_xor_sync(0xffffffffu,").count(), 4);
    assert!(short.contains("const int row0 = tile.y * 16;"));
    let wide = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120(");
    assert!(wide.contains("const int row0 = local_tile * 64;"));
    assert_eq!(wide.matches("mt < 2").count(), 4);
    assert_eq!(wide.matches("(mg << 5) + (mt << 4)").count(), 3);
}

#[test]
fn shared_gate_projects_once_with_the_same_lane_words_and_summation_tree() {
    let router = body(MOE, "void moe_router_top8_projected_pro6000_sm120a(");
    assert_eq!(router.split_once(')').unwrap().0.split(',').count(), 8);
    let wait = router.find("pdl_wait_primary();").unwrap();
    let read = router.find("ld_l2_normal_u4_sm120(").unwrap();
    assert!(!router.contains("__shared__"));
    let partial = router.find("partial = moe_shared_gate_partials(").unwrap();
    let barrier = router.find("bar.sync 1, 256;").unwrap();
    assert!(!router.contains("__syncthreads();"));
    let result = router
        .find("if (threadIdx.x == 32) projected[b] = moe_shared_gate_sum(")
        .unwrap();
    assert!(wait < read && read < partial && partial < barrier && barrier < result);
    assert!(router.contains("const int tid = threadIdx.x - 32;"));
    let down = body(MOE, "void moe_nvfp4_down_projected_pro6000_sm120a(");
    assert_eq!(down.split_once(')').unwrap().0.split(',').count(), 12);
    assert!(down.contains("moe_direct_down<true>("));
    let legacy = body(MOE, "void moe_nvfp4_down_shared_gated_reduce_v14_sm120(");
    assert_eq!(legacy.split_once(')').unwrap().0.split(',').count(), 13);
    assert!(legacy.contains("moe_direct_down<false>("));
    assert!(body(MOE, "void moe_direct_down(").contains("Projected ? projected[tok]"));
    let dot = body(MOE, "const float* moe_shared_gate_partials(");
    assert!(dot.contains("__shared__ float partial[8];"));
    assert!(dot.contains("if ((tid & 31) == 0) partial[tid >> 5] = sum;"));
    let direct = body(MOE, "void moe_direct_down(");
    assert!(direct.contains("moe_shared_gate_partials(gw, x_in"));
    assert!(!direct.contains("__shared__ float s_gate_red"));
    assert_eq!(dot.matches("fmaf(").count(), 7);
    assert!(dot.contains("const float sum = warp_reduce_sum(d);"));
    assert!(dot.contains("return partial;"));
    let sum = body(MOE, "float moe_shared_gate_sum(");
    assert!(sum.contains("dot += partial[w];"));
    assert!(sum.contains("return sigmoid_f(dot);"));
    let mut covered = [false; 2048];
    for tid in 32..288 {
        for word in 0..8 {
            let i = (tid - 32) * 8 + word;
            assert!(!covered[i]);
            covered[i] = true;
            assert_eq!((tid - 32) / 32, i / 256);
        }
    }
    assert!(covered.into_iter().all(|b| b));
}

#[test]
fn short_tile_weights_prefetch_full_cache_lines_at_every_step() {
    for name in [
        "void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(",
        "void moe_w4a4_tma_down_reduce_m16_v34_sm120(",
    ] {
        let k = body(MOE, name);
        assert!(k.contains("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"));
        assert!(k.contains("const int wr0 = tid >> 2;"));
        assert!(k.contains("const int wc = (tid & 3) << 4;"));
    }
    for bytes in [256, 1024] {
        for row in 0..64 {
            let mut touched = vec![0; bytes];
            let mut regions = vec![false; bytes / 256];
            for kt in 0..bytes / 64 {
                for thread in 0..128 {
                    if (thread >> 2) != row % 32 {
                        continue;
                    }
                    let begin = 64 * kt + (thread & 3) * 16;
                    if kt & 3 == 0 {
                        regions[begin / 256] = true;
                    }
                    assert!(regions[begin / 256]);
                    for x in &mut touched[begin..begin + 16] {
                        *x += 1;
                    }
                }
            }
            assert!(touched.into_iter().all(|n| n == 1));
        }
    }
}

#[test]
fn direct_gate_pairs_keep_the_original_order_for_both_alignment_paths() {
    let gate = body(MOE, "void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(");
    assert_eq!(gate.matches("dot16_pre_h2_v15_sm120(").count(), 4);
    assert_eq!(gate.matches("moe_direct_weights(").count(), 4);
    assert!(gate.contains("consume((lane << 1) + h,"));
    assert!(gate.contains("const int i = lane + iter * 32;"));
    assert!(gate.contains("consume(i,"));
    assert!(gate.contains("return s_x[smem_x_swiz_u4_sm120(chunk, part)];"));
    let dot = body(COMMON, "float dot16_pre_h2_v15_sm120(");
    assert_eq!(dot.matches("__hmul2(").count(), 1);
    assert_eq!(dot.matches("__hfma2(").count(), 7);
    assert!(dot.contains("return f.x + f.y;"));
    for aligned in [false, true] {
        let mut reads = [0; 2048];
        for lane in 0..32 {
            let mut sequence = vec![];
            for i in 0..2 {
                let chunk = if aligned { 2 * lane + i } else { lane + i * 32 };
                for part in 0..4 {
                    for word in 0..8 {
                        let value = 8 * ((chunk << 2) + part) + word;
                        reads[value] += 1;
                        sequence.push(value);
                    }
                }
            }
            for (j, v) in sequence.into_iter().enumerate() {
                let expected = if aligned {
                    64 * lane + j
                } else {
                    32 * lane + (j % 32) + (j / 32) * 1024
                };
                assert_eq!(v, expected);
            }
        }
        assert_eq!(reads, [1; 2048]);
    }
}

#[test]
fn projected_pair_requires_the_legacy_histogram_route_and_an_exact_shared_shape() {
    let load = CONFIG
        .split_once("let projected_moe = match (")
        .unwrap()
        .1
        .split_once("};")
        .unwrap()
        .0;
    assert!(load.contains(r#"opt("moe_router_top8_projected_pro6000_sm120a")"#));
    assert!(load.contains(r#"opt("moe_nvfp4_down_projected_pro6000_sm120a")"#));
    assert!(load.contains("(Some(router), Some(down)) => Some((router, down))"));
    assert!(load.contains("(None, None) => None"));
    assert!(load.contains("_ => bail!"));
    let dispatch = body(LAYERS, "fn dispatch_moe_block(");
    let set = dispatch.find("let mut projected_down = None;").unwrap();
    let normal = dispatch
        .find("(hist_row, &k.moe_router_top8_256_fast_hist_v13_sm120)")
        .unwrap();
    let pair = dispatch
        .find("(v14_gated, &k.projected_moe, shared_gate_w_ptr)")
        .unwrap();
    let ready = dispatch.find("projected_down = Some(down);").unwrap();
    let use_down = dispatch.find("if let Some(down) = projected_down").unwrap();
    assert!(set < normal && normal < pair && pair < ready && ready < use_down);
    assert!(dispatch[pair..ready].contains("(288, 1, 1)"));
    assert!(
        dispatch[pair..ready]
            .contains("p_rl, p_ids, p_w, p_hist, b_arg, p_gate_w, p_x_in, p_scalar")
    );
    assert!(dispatch[normal..use_down].contains("(256, 1, 1)"));
    assert!(dispatch[use_down..].contains("p_sh_mid, p_scalar, p_out"));
    assert!(dispatch[use_down..].contains("p_sh_mid, p_gate_w, p_x_in, p_out"));
    assert_eq!(
        dispatch
            .matches("let mut p_scalar = s.sh_gate_scalar.device_ptr();")
            .count(),
        2
    );
}

#[test]
fn native_unpack_extracts_each_four_byte_group_in_slot_order() {
    let unpack = body(MOE, "Fp4GroupH2V15 moe_direct_weights(");
    assert!(unpack.contains("return decode_fp4_group_h2_v15_sm120(w_lo, w_hi);"));
    let grouped = body(COMMON, "void moe_gate_up_group_chunk_smem_v33_sm120(");
    assert_eq!(grouped.matches("decode_fp4_group_h2_v15_sm120(").count(), 2);
    assert!(!MOE.contains("moe_bf16_four("));
    assert!(!MOE.contains("moe_bf16_dot16("));
    assert!(unpack.contains("mov.b32 {a, b, c, d}, %4;"));
    for (index, byte) in ["a", "b", "c", "d"].iter().enumerate() {
        assert!(unpack.contains(&format!("cvt.rn.f16x2.e2m1x2 %{index}, {byte};")));
    }
    assert_eq!(unpack.matches("cvt.rn.f16x2.e2m1x2").count(), 4);
    assert!(unpack.contains("unpack(w_lo, g.w);"));
    assert!(unpack.contains("unpack(w_hi, g.w + 4);"));
    assert!(unpack.contains("!defined(QWEN4_FP4_USE_REG_DECODE)"));
    for seed in 0u32..256 {
        let weights: [u8; 8] = std::array::from_fn(|i| ((seed + 73 * i as u32) & 255) as u8);
        let words = u64::from_le_bytes(weights);
        let native = [words as u32, (words >> 32) as u32].map(u32::to_le_bytes);
        for index in 0..16 {
            let nibble = (native[index / 8][index / 2 % 4] >> (index % 2 * 4)) & 15;
            assert_eq!(u64::from(nibble), (words >> (4 * index)) & 15);
        }
    }
}

#[test]
fn direct_gate_reads_expert_scales_before_the_activation_barrier() {
    let gate = body(MOE, "void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(");
    let wait = gate.find("pdl_wait_primary();").unwrap();
    let id = gate.find("const int e = topk_ids[slot];").unwrap();
    let scale = gate.find("const float uts = up_ts[e];").unwrap();
    let sync = gate.find("__syncthreads();").unwrap();
    assert!(wait < id && id < scale && scale < sync);
    let down = body(MOE, "void moe_direct_down(");
    let wait = down.find("pdl_wait_primary();").unwrap();
    let scalar = down
        .find("const float gate_scalar = Projected ? projected[tok] : 0.0f;")
        .unwrap();
    let sync = down.find("__syncthreads();").unwrap();
    assert!(wait < scalar && scalar < sync);
}

#[test]
fn wide_gate_prefetches_both_weight_scale_sets_while_resolving_token_rows() {
    let gate = body(MOE, "void moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120(");
    let guard = gate.find("if (tile_m <= 0) continue;").unwrap();
    let gate_scales = gate.find("cp_async_8_zfill_v26(&s_gsc[").unwrap();
    let up_scales = gate.find("cp_async_8_zfill_v26(&s_usc[").unwrap();
    assert_eq!(gate.matches("cp_async_8_zfill_v26(&s_gsc[").count(), 1);
    assert_eq!(gate.matches("cp_async_8_zfill_v26(&s_usc[").count(), 1);
    assert_eq!(gate.matches("const size_t sc_row_off =").count(), 1);
    let slots = gate
        .find("sorted_tok_slot[e_off + row0 + source_row]")
        .unwrap();
    let act_scales = gate.find("cp_async_8_zfill_v26(&s_asc[").unwrap();
    let commit = gate.find("v9p_cp_async_commit();").unwrap();
    let wait = gate.find("v9p_cp_async_wait<0>();").unwrap();
    let compute = gate.find("mma_nvfp4_m16n8k64_v26(").unwrap();
    assert!(guard < gate_scales && gate_scales < up_scales && up_scales < slots);
    assert!(slots < act_scales && act_scales < commit && commit < wait && wait < compute);
    assert_eq!(gate.matches("v9p_cp_async_commit();").count(), 2);
    assert!(gate[wait..compute].contains("__syncthreads();"));
    assert!(gate[compute..].contains("__syncthreads();"));
}

#[test]
fn decode_visits_each_expert_contiguously_in_grid_order() {
    for kernel in [
        "void moe_nvfp4_gate_up_swiglu_v33_sm120(",
        "void moe_nvfp4_down_atomic_v32_sm120(",
    ] {
        let k = body(MOE, kernel);
        assert!(k.contains("const int g = blockIdx.y;"));
        assert!(k.contains("const int e = active_experts[g];"));
        assert!(k.contains("const int beg = group_offsets[g];"));
        assert!(k.contains("const int end = group_offsets[g + 1];"));
    }
}

#[test]
fn wide_down_strips_visit_every_output_column_once_at_partial_tile_counts() {
    let down = body(WIDE, "void moe_w4a4_tma_down_reduce_wide_l2_impl(");
    let large = body(WIDE, "void moe_w4a4_tma_down_reduce_4strip_pro6000_sm120a(");
    let regular = body(WIDE, "void moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a(");
    assert!(large.contains("moe_w4a4_tma_down_reduce_wide_l2_impl<4>("));
    assert_eq!(large.replace("_impl<4>", "_impl<2>"), regular);
    assert!(!down.contains("expert_offsets[255]"));
    assert!(!down.contains("expert_counts[255]"));
    let wait = down.find("pdl_wait_primary();").unwrap();
    let total = down
        .find("const int total_tiles = tile_offsets[256];")
        .unwrap();
    assert!(wait < total);
    assert!(down.contains("constexpr int N_BLOCKS_PER_STRIP = 32 / NUM_STRIPS;"));
    assert!(down.contains("constexpr int N_GROUPS_PER_STRIP = N_BLOCKS_PER_STRIP / N_GROUP;"));
    assert!(down.contains("const int tile_id = work / N_GROUPS_PER_STRIP;"));
    assert!(down.contains("const int grp = work & G_MASK;"));
    assert!(down.contains("constexpr int N_GROUP = 4;"));
    assert!(down.contains("const int nb_grp0 = nb_base + (grp << 2);"));
    for strips in [1, 2, 4] {
        let blocks = 32 / strips;
        let groups = blocks / 4;
        for tiles in [1, 127, 255, 256, 261, 564, 565, 1536, 2048] {
            let mut visited = vec![[0u8; 32]; tiles];
            for strip in 0..strips {
                for cta in 0..564 {
                    for work in (cta..tiles * groups).step_by(564) {
                        let tile_id = work / groups;
                        let group = work & (groups - 1);
                        let begin = strip * blocks + group * 4;
                        for hits in &mut visited[tile_id][begin..begin + 4] {
                            *hits += 1;
                        }
                    }
                }
            }
            assert!(visited.into_iter().all(|blocks| blocks == [1; 32]));
        }
    }
}

#[test]
fn down_keeps_legacy_strip_sizes_and_uses_four_only_with_the_dual_planner() {
    use qwen4_server::gpu_engine::{v34_moe_down_strips, wide_l2_moe_down_use_1strip};
    let dispatch = body(LAYERS, "fn dispatch_moe_w4a4_prefill(");
    let four = "moe_w4a4_tma_down_reduce_4strip_pro6000_sm120a";
    assert!(CONFIG.contains(&format!("opt(\"{four}\")")));
    assert!(dispatch.contains("v34_moe_down_strips(b, ctx.l2_cache_bytes, dual)"));
    assert!(dispatch.contains(&format!("4 => k.{four}.as_ref().or(two).or(one)")));
    assert!(dispatch.contains("2 => two.or(one)"));
    assert!(dispatch.contains("_ => one"));
    for b in [
        4095, 4096, 4097, 5119, 5120, 5121, 6144, 7168, 8191, 8192, 8193, 9216, 10240, 10241, 12288,
    ] {
        for capacity in [96, 127, 128, 144] {
            let l2 = capacity * 1024 * 1024;
            assert_eq!(
                v34_moe_down_strips(b, l2, false),
                if wide_l2_moe_down_use_1strip(b, l2) {
                    1
                } else {
                    2
                }
            );
            let threshold = if capacity < 128 { 4096 } else { 5120 };
            let expected = if b >= 8192 {
                4
            } else if b > threshold {
                2
            } else {
                1
            };
            assert_eq!(v34_moe_down_strips(b, l2, true), expected);
        }
    }
}

#[test]
fn local_router_tournament_keeps_every_probability_bit_and_global_tie_order() {
    let router = body(MOE, "void moe_warp_top8(");
    assert!(router.contains("a.x >= b.x ? a.y : b.y"));
    assert!(router.contains("const int2 candidate = better(better(a, b), better(c, d));"));
    assert!(router.contains("candidate.x == best ? candidate.y : 0x7fffffff"));
    let better = |a: (i32, usize), b: (i32, usize)| if a.0 >= b.0 { a } else { b };
    for seed in 0..64 {
        let mut p = std::array::from_fn::<_, 256, _>(|i| {
            let rank = ((i + 73 * seed) * 157) % 256;
            let bits = match seed % 5 {
                0 => 0u32,
                1 => u32::from(rank < (seed / 8 + 1)) << 29,
                2 => 0x3e80_0000 + (rank % 3) as u32,
                3 => 0x3e80_0000 + rank as u32,
                _ => rank as u32 * 0x3f_8000,
            };
            bits as i32
        });
        let mut expected = (0..256).collect::<Vec<_>>();
        expected.sort_by_key(|&i| std::cmp::Reverse(p[i]));
        for &id in expected.iter().take(8) {
            let candidates = std::array::from_fn::<_, 32, _>(|lane| {
                let leaf = |i: usize| (p[i * 32 + lane], i * 32 + lane);
                let a = better(leaf(0), leaf(1));
                let b = better(leaf(2), leaf(3));
                let c = better(leaf(4), leaf(5));
                let d = better(leaf(6), leaf(7));
                better(better(a, b), better(c, d))
            });
            let max = candidates.iter().map(|p| p.0).max().unwrap();
            let chosen = candidates
                .iter()
                .filter(|c| c.0 == max)
                .map(|p| p.1)
                .min()
                .unwrap();
            assert_eq!(chosen, id);
            p[id] = (-2.0f32).to_bits() as i32;
        }
    }
}
