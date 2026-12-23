const SIDE: usize = 64;
type Matrix = [[f32; SIDE]; SIDE];

fn input(len: usize, mut seed: u32) -> Matrix {
    std::array::from_fn(|row| {
        std::array::from_fn(|col| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if row >= len || col >= row {
                return 0.0;
            }
            if seed.is_multiple_of(47) {
                return -0.0;
            }
            if seed.is_multiple_of(17) {
                return 0.0;
            }
            (seed as i32 as f32) * (0.25 / i32::MAX as f32)
        })
    })
}

fn serial(mut matrix: Matrix, len: usize) -> Matrix {
    for i in 0..len {
        let source = matrix[i];
        matrix[i][i] = 1.0;
        for j in 0..i {
            let mut value = source[j];
            for k in j + 1..i {
                value = source[k].mul_add(matrix[k][j], value);
            }
            matrix[i][j] = -value;
        }
    }
    matrix
}

fn warp_columns(matrix: &Matrix, len: usize) -> Matrix {
    let mut out = [[f32::NAN; SIDE]; SIDE];
    for warp in 0..4 {
        for pass in 0..4 {
            let first = 16 * pass + 4 * if pass % 2 == 0 { warp } else { 3 - warp };
            for col in first..first + 4 {
                let mut sums = [[0.0f32; 8]; 8];
                for (lane, pending) in sums.iter_mut().enumerate() {
                    for (panel, value) in pending.iter_mut().enumerate() {
                        *value = matrix[panel * 8 + lane][col];
                    }
                }
                for panel in 0..8 {
                    let lower = (panel * 8).max(first + 1);
                    let upper = (panel * 8 + 8).min(len - 1);
                    for pivot in lower..upper {
                        let solved = -sums[pivot & 7][panel];
                        for (lane, pending) in sums.iter_mut().enumerate() {
                            for (tile, value) in pending.iter_mut().enumerate().skip(panel) {
                                let row = tile * 8 + lane;
                                if pivot > col && row > pivot {
                                    *value = matrix[row][pivot].mul_add(solved, *value);
                                }
                            }
                        }
                    }
                }
                for (lane, values) in sums.iter().enumerate() {
                    for (panel, &value) in values.iter().enumerate() {
                        let row = panel * 8 + lane;
                        assert!(out[row][col].is_nan());
                        out[row][col] = if row >= len || row < col {
                            0.0
                        } else if row == col {
                            1.0
                        } else {
                            -value
                        };
                    }
                }
            }
        }
    }
    out
}

#[test]
fn independent_columns_keep_every_fused_product_in_order_even_in_partial_chunks() {
    for len in 1..=SIDE {
        for seed in [0, len as u32, u32::MAX] {
            let matrix = input(len, seed);
            let expected = serial(matrix, len);
            let columns = warp_columns(&matrix, len);
            for (i, row) in columns.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        expected[i][j].to_bits(),
                        "len={len}, i={i}, j={j}, seed={seed}"
                    );
                }
            }
        }
    }
}

fn solver_source() -> &'static str {
    include_str!("../kernels/sm120/gdn.cuh")
        .split_once("void gdn_solve_column(")
        .unwrap()
        .1
        .split_once("#endif")
        .unwrap()
        .0
}

#[test]
fn both_tiles_share_the_ordered_column_solve_with_a_compile_time_exchange_width() {
    let solver = solver_source();
    assert!(solver.contains("constexpr int lanes = Rows / 8"));
    assert!(solver.contains("constexpr bool explicit_unit = Rows == 32"));
    assert!(solver.contains("explicit_unit ? 0.0f : matrix[row][v9p_swz_f32_m(row, col)]"));
    assert!(solver.contains("first + (explicit_unit ? 0 : 1)"));
    assert!(solver.contains("explicit_unit && col == pivot ? 1.0f : -sums[panel]"));
    assert!(solver.contains("__shfl_sync(0xffffffffu, value, pivot & (lanes - 1), lanes)"));
    assert!(solver.contains("(explicit_unit ? col <= pivot : col < pivot) && pivot < row"));
    assert!(solver.contains("explicit_unit ? pivot : v9p_swz_f32_m(row, pivot)"));
    assert!(solver.contains("fmaf(matrix[row][index], solved, sums[tile])"));
    assert!(!solver.contains("__syncthreads()"));
}

#[test]
fn wy_prep_uses_eight_lane_column_exchanges_without_block_barriers_in_the_solve() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let body = source
        .split_once("void gdn_prefill_wy_chunk64_prep_sm120(")
        .unwrap()
        .1
        .split_once("void gdn_prefill_wy_chunk64_recur_out_sm120(")
        .unwrap()
        .0;
    let solve = body
        .split("#if defined(QWEN4_PRO6000_SM120A)")
        .find(|part| part.contains("gdn_solve_column(s_M"))
        .unwrap()
        .split_once("#else")
        .unwrap()
        .0;
    assert!(!solve.contains("s_row["));
    assert!(!solve.contains("__syncthreads()"));
    assert!(solve.contains("gdn_solve_column(s_M, first, col, row_lane, c_len, sums)"));
    assert!(body.contains("v9p_pdl_wait_primary()"));
    assert!(body.contains("v9p_pdl_launch_dependents()"));
}

#[test]
fn chunk32_solve_retains_the_explicit_unit_product_and_scales_only_after_the_final_sum() {
    let mut expected = [[0.0f32; 32]; 32];
    let mut actual = [[0.0f32; 32]; 32];
    for len in 1..=32 {
        for seed in [0, len as u32, 0x4000_1111] {
            let x = input(len, seed);
            let beta = |i: usize| (i as f32 + 0.25) / 32.0;
            for row in 0..32 {
                for col in 0..32 {
                    let mut value = if row == col { 1.0 } else { 0.0 };
                    if row > col {
                        let mut sum = 0.0f32;
                        for m in col..row {
                            sum = x[row][m].mul_add(expected[m][col], sum);
                        }
                        value = -sum;
                    }
                    expected[row][col] = value;
                    actual[row][col] = f32::NAN;
                }
            }
            for warp in 0..2 {
                for pass in 0..2 {
                    let first = pass * 16 + (warp ^ pass) * 8;
                    for group in 0..8 {
                        let col = first + group;
                        let mut sums = [[0.0f32; 8]; 4];
                        for panel in 0..8 {
                            for pivot in (panel * 4).max(first)..(panel * 4 + 4).min(len - 1) {
                                let solved = if col == pivot {
                                    1.0
                                } else {
                                    -sums[pivot & 3][panel]
                                };
                                for (lane, pending) in sums.iter_mut().enumerate() {
                                    for (tile, value) in pending.iter_mut().enumerate().skip(panel)
                                    {
                                        let row = tile * 4 + lane;
                                        if col <= pivot && pivot < row {
                                            *value = x[row][pivot].mul_add(solved, *value);
                                        }
                                    }
                                }
                            }
                        }
                        for (lane, values) in sums.iter().enumerate() {
                            for (tile, &sum) in values.iter().enumerate() {
                                let row = tile * 4 + lane;
                                assert!(actual[row][col].is_nan());
                                let v = if row > col {
                                    -sum
                                } else if row == col {
                                    1.0
                                } else {
                                    0.0
                                };
                                actual[row][col] = if row < len && col < len {
                                    v * beta(col)
                                } else {
                                    0.0
                                };
                            }
                        }
                    }
                }
            }
            for row in 0..32 {
                for col in 0..32 {
                    let value = if row < len && col < len {
                        expected[row][col] * beta(col)
                    } else {
                        0.0
                    };
                    assert_eq!(
                        value.to_bits(),
                        actual[row][col].to_bits(),
                        "len={len}, row={row}, col={col}"
                    );
                }
            }
        }
    }
}

#[test]
fn chunk32_uses_all_four_warps_and_keeps_unit_products_in_the_shuffle() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let solve = source
        .split_once("void gdn_prepare32(")
        .unwrap()
        .1
        .split_once("#if defined(QWEN4_PRO6000_SM120A)")
        .unwrap()
        .1
        .split_once("#else")
        .unwrap()
        .0;
    assert!(solve.contains("head = warp / (warps / 2)"));
    assert!(solve.contains("gdn_solve_column(s_L[head], first, col, tq, c_len, sums)"));
    assert!(!solve.contains("__syncthreads()"));
    assert!(!solve.contains("s_buf.tmat"));
}

#[test]
fn grouped_gate_reuses_one_warp_of_math_per_head_with_the_legacy_entry_intact() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let helper = source
        .split_once("void gdn_gate_quant_warp(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(helper.contains("const int lane = threadIdx.x & 31"));
    assert!(helper.contains("warp_reduce_sum(sq)"));
    assert!(helper.contains("pdl_wait_primary()"));
    assert!(helper.contains("pdl_launch_dependents()"));
    assert!(!helper.contains("__syncthreads()"));
    let variants = source
        .split_once("void gdn_gate_quant_warp(")
        .unwrap()
        .1
        .split_once("#if defined(QWEN4_PRO6000_SM120A)")
        .unwrap()
        .1;
    let (pro, legacy) = variants.split_once("#else").unwrap();
    assert!(pro.contains("void gdn_gate_quant_pro6000_sm120a("));
    assert!(pro.contains("blockIdx.x * 8 + (threadIdx.x >> 5)"));
    assert!(!pro.contains("gridDim.x"));
    assert!(!pro.contains("blockDim.x"));
    assert!(
        legacy
            .split_once("#endif")
            .unwrap()
            .0
            .contains("void gdn_rmsnorm_silu_gate_bf16io_quant_v34_sm120(")
    );
    for kernel in [
        "gdn_rmsnorm_silu_gate_bf16io_quant_v34_sm120",
        "gdn_gate_quant_pro6000_sm120a",
    ] {
        let entry = source
            .split_once(&format!("void {kernel}("))
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0;
        assert_eq!(entry.matches("gdn_gate_quant_warp(").count(), 1);
    }
}

#[test]
fn gate_warps_touch_each_packed_byte_and_each_swizzled_scale_once() {
    for padded in [16, 64, 128, 144, 384] {
        let rows = (padded + 127) & !127;
        for warps in [1, 8] {
            let mut packed = vec![false; padded * 2048];
            let mut scales = vec![false; rows * 256];
            for row in 0..rows {
                for x in 0..(32 / warps) {
                    for warp in 0..warps {
                        let head = x * warps + warp;
                        for lane in 0..32 {
                            let k = 8 * head + (lane >> 2);
                            if lane & 3 == 0 {
                                let index = ((row >> 7) * 64 + (k >> 2)) * 512
                                    + (row & 31) * 16
                                    + ((row & 127) >> 5) * 4
                                    + (k & 3);
                                assert!(!std::mem::replace(&mut scales[index], true));
                            }
                            if row < padded {
                                let offset = 2048 * row + 64 * head + lane * 2;
                                for slot in &mut packed[offset..offset + 2] {
                                    assert!(!std::mem::replace(slot, true));
                                }
                            }
                        }
                    }
                }
            }
            assert!(packed.into_iter().chain(scales).all(|v| v));
        }
    }
}

#[test]
fn pro_convolution_unrolls_the_bounded_window_without_changing_the_causal_state() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    for (kernel, precision) in [
        ("gdn_conv1d_silu_bf16_io_v34_sm120", "true"),
        ("gdn_conv_f32_pro6000_sm120a", "false"),
    ] {
        let body = source
            .split_once(&format!("void {kernel}("))
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0;
        assert!(body.contains(&format!(
            "gdn_conv_window8<{precision}>(qkv_in, conv_w, conv_state, qkv_out, B);"
        )));
        assert!(body.find("pdl_wait_primary();").unwrap() < body.find("gdn_conv_window8").unwrap());
        assert!(
            body.find("gdn_conv_window8").unwrap() < body.find("pdl_launch_dependents();").unwrap()
        );
    }
    let body = source
        .split_once("void gdn_conv_window(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(body.contains("#if defined(QWEN4_PRO6000_SM120A)\n    #pragma unroll 8"));
    assert!(body.contains("t_end = min(B, t0 + window)"));
    assert!(body.contains("t < t_end"));
    for len in 1..=130 {
        let state = [-0.0_f32, 0.625, -0.875];
        let source = (0..len)
            .map(|i| ((i * 17) % 23) as f32 * 0.03125)
            .collect::<Vec<_>>();
        let prefix = [state.as_slice(), &source].concat();
        let conv = |a: f32, b: f32, c: f32, d: f32| {
            a.mul_add(0.4, b.mul_add(-0.3, c.mul_add(0.5, d * 0.6)))
        };
        let expected = prefix
            .windows(4)
            .map(|v| conv(v[0], v[1], v[2], v[3]))
            .collect::<Vec<_>>();
        let mut actual = Vec::new();
        for t in (0..len).step_by(8) {
            let mut last = if t == 0 {
                state
            } else {
                [source[t - 3], source[t - 2], source[t - 1]]
            };
            for &next in &source[t..len.min(t + 8)] {
                actual.push(conv(last[0], last[1], last[2], next));
                last = [last[1], last[2], next];
            }
        }
        assert_eq!(actual, expected);
        let updated = [
            if len >= 3 {
                source[len - 3]
            } else {
                state[len]
            },
            if len >= 2 { source[len - 2] } else { state[2] },
            source[len - 1],
        ];
        assert_eq!(updated, prefix[len..]);
    }
}

#[test]
fn read_ahead_retains_transposed_keys_and_waits_for_both_warps_before_each_reuse() {
    let body = include_str!("../kernels/sm120/gdn.cuh")
        .split_once("void gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    let start = body.find("stage_kq(0);").unwrap();
    let wait = body.find("cp.async.wait_group 0;").unwrap();
    let capture = body.find("transposed[mt][0] = load_transpose").unwrap();
    let exchange = body.find("s_pq[warp][0][lane]").unwrap();
    let next = body.find("stage_kq(c + 1);").unwrap();
    let matrix_read = body.rfind("ldmatrix_m8n8_x4_bf16_v36(&s_mqkh[").unwrap();
    let next_matrix = body.find("stage_solve(c + 1);").unwrap();
    let apply = body.rfind("transposed[mt][1]").unwrap();
    assert!(start < wait && wait < capture && capture < exchange && exchange < next);
    assert!(body[exchange..next].contains("__syncthreads()"));
    assert!(next < matrix_read && matrix_read < next_matrix && next_matrix < apply);
    assert!(body[matrix_read..next_matrix].contains("__syncthreads()"));
    assert!(body.contains("c + 1 < num_chunks && B - t0 > V36_GDN_CK"));
    for rows in 1_usize..=257 {
        let total = rows.div_ceil(32);
        for limit in [1, total, total + 1, total + 3] {
            let mut queued = vec![0];
            for c in 0..limit {
                if c * 32 >= rows {
                    break;
                }
                assert_eq!(queued[c], c);
                if c + 1 < limit && rows - c * 32 > 32 {
                    queued.push(c + 1);
                }
            }
            assert_eq!(queued.len(), total.min(limit));
        }
    }
}

#[test]
fn pro_chunk32_waits_before_reading_key_and_value_tiles() {
    let src = include_str!("../kernels/sm120/gdn.cuh");
    let kernel = src
        .split_once("void gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(kernel.contains("float4 s_peer[tiles][2][3][32]"));
    assert!(kernel.contains("s_values[V36_GDN_CK][32]"));
    for term in [
        "stage_values",
        "cp.async.wait_group 1;",
        "ldmatrix_m8n8_x4_bf16_v36(&s_kh",
        "cp.async.wait_group 0;",
        "ldmatrix_m8n8_x4_bf16_v36(&s_values[lane]",
    ] {
        assert!(kernel.contains(term), "missing {term}");
    }
    let (first, rest) = kernel.split_once("cp.async.wait_group 1;").unwrap();
    assert!(first.contains("stage_values"));
    let (keys, body) = rest.split_once("ldmatrix_m8n8_x4_bf16_v36(&s_kh").unwrap();
    assert!(keys.contains("__syncthreads()"));
    let data = body.split_once("cp.async.wait_group 0;").unwrap().1;
    assert!(data.find("__syncthreads()").unwrap() < data.find("s_values[lane]").unwrap());
    assert!(src.contains("const bool active = row < rows;"));
}

#[test]
fn both_warps_load_the_same_value_pairs_and_receive_their_active_query_rows() {
    for len in 1..=32 {
        for warp in 0..2 {
            let peer = warp ^ 1;
            let peer_tile = 1 - peer;
            assert_eq!(peer_tile, warp);
            let mut counts = [[0; 8]; 32];
            for lane in 0..32 {
                for fragment in 0..4 {
                    let row = (lane >> 2) + fragment * 8;
                    let col = 2 * (lane & 3);
                    let src_row = if row < len { row } else { 0 };
                    assert!(src_row < len);
                    if row < len {
                        counts[row][col] += 1;
                        counts[row][col + 1] += 1;
                    }
                }
            }
            for (i, row) in counts.iter().enumerate() {
                assert_eq!(*row, [usize::from(i < len); 8]);
            }
        }
    }
}

#[test]
fn chunk32_solve_and_query_tiles_cover_all_eight_shared_banks_per_matrix_load() {
    let text = include_str!("../kernels/sm120/gdn.cuh");
    let offset = text
        .split_once("int gdn_solve_offset_v36(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(offset.contains("col ^= (row & 6) << 2;"));
    let kernel = text
        .split_once("void gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120(")
        .unwrap()
        .1;
    assert!(kernel.contains("solve_c = gdn_solve_offset_v36(norm_r, norm_c)"));
    assert!(kernel.contains("shared_j = gdn_solve_offset_v36(i, j8)"));
    for tile in ["s_solh", "s_mqkh"] {
        assert!(kernel.contains(&format!("&{tile}[i][shared_j]")));
        assert!(kernel.contains(&format!("&{tile}[norm_r][solve_c]")));
        assert!(kernel.contains(&format!("&{tile}[16 + norm_r][solve_c]")));
        assert!(kernel.contains(&format!("&{tile}[16 + norm_r][solve_c ^ 16]")));
    }
    let index = |row: usize, col: usize| col ^ ((row & 6) << 2);
    for base in (0..32).step_by(8) {
        for col in (0..32).step_by(8) {
            let mut used = [false; 8];
            for row in base..base + 8 {
                let write = index(row, col);
                let read = index(row % 16, col % 16) ^ (col & 16);
                assert_eq!(read, write);
                assert_eq!(write % 8, 0);
                assert!(write + 8 <= 32);
                assert_eq!(index(row, read), col);
                assert!(!std::mem::replace(
                    &mut used[(row * 4 + read / 8) % 8],
                    true
                ));
            }
            assert!(used.into_iter().all(|v| v));
        }
    }
}

#[test]
fn four_value_tiles_share_each_key_and_solve_read_but_never_overlap_state() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    assert!(
        source.contains("__launch_bounds__(256, 1) void gdn_recur_quad_chunk32_pro6000_sm120a(")
    );
    assert!(source.contains("const int warp = (tid >> 5) & 1;"));
    assert!(source.contains("const int v_tile = blockIdx.x * tiles + (threadIdx.x >> 6);"));
    assert!(source.contains("s_values[lane][gdn_v_col(lane, tid >> 6)]"));
    assert!(source.contains("s_peer[threadIdx.x >> 6]"));
    let shared = 2 * 32 * 128 * 2 + 2 * 32 * 32 * 2 + 4 * 2 * 3 * 32 * 16 + 32 * 32 * 2 + 32 * 4;
    assert_eq!(shared, 34_944);
    assert!((shared + 1024_usize).next_multiple_of(256) * 2 <= 100 * 1024);
    assert!(source.contains("for (int u = tid; u < 128; u += threads)"));
    for tiles in [1, 2, 4] {
        let threads = 64 * tiles;
        for count in [512, 128] {
            let mut visits = vec![0; count];
            for tid in 0..threads {
                for u in (tid..count).step_by(threads) {
                    visits[u] += 1;
                }
            }
            assert!(visits.into_iter().all(|v| v == 1));
        }
        let mut state = vec![false; 128 * 128];
        for x in 0..(16 / tiles) {
            for tid in 0..threads {
                let tile = x * tiles + (tid >> 6);
                let warp = (tid >> 5) & 1;
                let group = (tid & 31) >> 2;
                for y in 0..8 {
                    let row = warp * 64 + y * 8 + group;
                    let col = tile * 8 + (tid & 3) * 2;
                    let offset = row * 128 + col;
                    for word in &mut state[offset..offset + 2] {
                        assert!(!std::mem::replace(word, true));
                    }
                }
            }
        }
        assert!(state.into_iter().all(|v| v));
    }
}

#[test]
fn wy_tensor_loads_preserve_all_original_pairs_for_row_and_column_inputs() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let helper = source
        .split_once("void gdn_wy_mma(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(helper.contains("ldmatrix_m8n8_x4_bf16_v36("));
    assert!(helper.contains("ldmatrix_m8n8_x4_trans_bf16_v36("));
    assert!(helper.contains("transpose_b ? b.z : b.y"));
    assert!(helper.contains("transpose_b ? b.y : b.z"));
    assert!(source.contains("gdn_wy_mma<true>(s_kv, s_kv"));
    assert!(source.contains("gdn_wy_mma<false>(s_T_bf, s_kv"));
    for transpose in [true, false] {
        for lane in 0..32 {
            let group = lane >> 2;
            let pair = (lane & 3) * 2;
            for col in 0..2 {
                for half in 0..2 {
                    let register = if transpose {
                        2 * half + col
                    } else {
                        2 * col + half
                    };
                    let tile_row = 8 * (register & 1);
                    let tile_col = 8 * (register >> 1);
                    for i in 0..2 {
                        let (row, column) = if transpose {
                            (tile_row + group, tile_col + pair + i)
                        } else {
                            (tile_row + pair + i, tile_col + group)
                        };
                        let expected = if transpose {
                            (8 * col + group, 8 * half + pair + i)
                        } else {
                            (8 * half + pair + i, 8 * col + group)
                        };
                        assert_eq!((row, column), expected);
                        let swizzled = (tile_col ^ ((row & 7) << 3)) + column % 8;
                        assert_eq!(swizzled, column ^ ((row & 7) << 3));
                    }
                }
            }
        }
    }
}

#[test]
fn wy_writers_split_normalization_evenly_and_clear_all_partial_chunk_rows_once() {
    let body = include_str!("../kernels/sm120/gdn.cuh")
        .split_once("void gdn_prefill_wy_chunk64_prep_sm120(")
        .unwrap()
        .1
        .split_once("void gdn_prefill_wy_chunk64_recur_out_sm120(")
        .unwrap()
        .0;
    assert!(body.contains("const bool write_kq = ((vh ^ (i / warps)) & 1) == 0;"));
    assert_eq!(body.matches("#pragma unroll 4").count(), 2);
    for warps in [4, 8] {
        for len in 1..=64 {
            for kh in 0..16 {
                let mut owners = [None; 64];
                for warp in 0..warps {
                    for vh in 2 * kh..2 * kh + 2 {
                        let mut owned = 0;
                        for i in (warp..64).step_by(warps) {
                            if ((vh ^ (i / warps)) & 1) == 0 {
                                assert_eq!(owners[i].replace((vh >> 1, i < len)), None);
                                owned += 1;
                            }
                        }
                        assert_eq!(owned, 32 / warps);
                    }
                }
                for (i, owner) in owners.into_iter().enumerate() {
                    assert_eq!(owner, Some((kh, i < len)));
                }
            }
        }
    }
}

#[test]
fn wy_wide_preparation_solves_each_column_and_projects_every_tile_once() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    assert!(source.contains("__launch_bounds__(256, 2) void gdn_wy_prep_wide_pro6000_sm120a("));
    let body = source
        .split_once("void gdn_prefill_wy_chunk64_prep_sm120(")
        .unwrap()
        .1
        .split_once("void gdn_prefill_wy_chunk64_recur_out_sm120(")
        .unwrap()
        .0;
    assert!(body.contains("constexpr int warps = 8;"));
    assert!(body.contains("const int m_base = (warp_id & 3) * 16;"));
    assert!(body.contains("n_half = warp_id >> 2; n_half < 2; n_half += groups"));
    assert!(body.contains("d_tile = warp_id >> 2; d_tile < 4; d_tile += groups"));
    assert!(body.contains("pass * warps + ((pass & 1) ? warps - 1 - warp_id : warp_id)"));
    assert!(body.contains("idx += warps * 32"));
    for warps in [4, 8] {
        let groups = warps / 4;
        let mut covariance = [[0; 2]; 4];
        let mut projection = [[0; 4]; 4];
        let mut columns = [0; 64];
        let mut scaling = [0; 4096];
        for warp in 0..warps {
            let block = warp & 3;
            for half in (warp >> 2..2).step_by(groups) {
                covariance[block][half] += 1;
            }
            for quarter in (warp >> 2..4).step_by(groups) {
                projection[block][quarter] += 1;
            }
            for pass in 0..16 / warps {
                let first = (pass * warps
                    + if pass & 1 == 0 {
                        warp
                    } else {
                        warps - 1 - warp
                    })
                    * 4;
                for c in &mut columns[first..first + 4] {
                    *c += 1;
                }
            }
            for lane in 0..32 {
                for i in (warp * 32 + lane..4096).step_by(32 * warps) {
                    scaling[i] += 1;
                }
            }
        }
        assert_eq!(covariance, [[1; 2]; 4]);
        assert_eq!(projection, [[1; 4]; 4]);
        assert_eq!(columns, [1; 64]);
        assert_eq!(scaling, [1; 4096]);
    }
}

#[test]
fn wy_recurrent_inputs_preserve_chunk_order_and_tiled_query_key_products() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let recur = source
        .split_once("void gdn_prefill_wy_chunk64_recur_out_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert_eq!(recur.matches("gdn_wy_mma<true>(").count(), 3);
    assert_eq!(recur.matches("gdn_wy_mma<transpose_state>(").count(), 2);
    assert!(recur.contains("s_A.a64x128, s_aux.k_half, m_base, 0, d_off + k0, lane, acc_m"));
    assert!(recur.contains("s_A.at128x64, s_Ucorr_T, warp_id * 32 + mt * 16, 0, k0, lane, acc_s"));
    assert!(recur.contains("s_aux.m_bf, s_Ucorr_T, m_base, 0, k0, lane, o_inter"));
    assert!(source.contains("const int rhs_k = k % right_stride;"));
    assert!(source.contains("if (tiles == 8 && nt * 8 > row + 15) continue;"));
    for warp in 0..4 {
        let row = warp * 16;
        let mut trace: [[Vec<usize>; 2]; 4] = Default::default();
        for k_half in 0..2 {
            for k in (0..64).step_by(16) {
                for (nt, pair) in trace.iter_mut().enumerate() {
                    if nt * 16 > row + 15 {
                        continue;
                    }
                    let lhs = k_half * 64 + k;
                    let rhs = lhs % 64;
                    for tile in pair {
                        for i in 0..16 {
                            assert_eq!(rhs + i, k + i);
                            tile.push(lhs + i);
                        }
                    }
                }
            }
        }
        for (tile, calls) in trace.into_iter().flatten().enumerate() {
            let end = if tile * 8 <= row + 15 { 128 } else { 0 };
            assert_eq!(calls, (0..end).collect::<Vec<_>>());
        }
    }
}

#[test]
fn wy_recurrent_state_stays_in_ordered_pairs_across_every_value_tile() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let recur = source
        .split_once("void gdn_prefill_wy_chunk64_recur_out_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(recur.contains("float2 local_state[4][4];"));
    assert!(recur.contains("const int last_chunk = min(num_chunks - 1, (B - 1) / 64);"));
    assert!(recur.contains("if (c == last_chunk)"));
    for rows in 1..=260 {
        for chunks in 1..=7 {
            let last = (chunks - 1).min((rows - 1) / 64);
            assert_eq!((0..chunks).rfind(|i| i * 64 < rows), Some(last));
        }
    }
    assert!(recur.contains("const int ki = warp_id * 32 + stripe * 8 + group_id;"));
    assert!(recur.contains("fmaf(lo.x, dec_last, acc_s[nt][0])"));
    assert!(recur.contains("fmaf(hi.y, dec_last, acc_s[nt][3])"));
    assert!(source.contains("col ^ ((row & 6) << 2)"));
    let mut visits = vec![0u8; 128 * 128];
    for tile in 0..4 {
        for warp in 0..4 {
            for stripe in 0..4 {
                for nt in 0..4 {
                    let mut banks = [false; 32];
                    for lane in 0..32 {
                        let row = warp * 32 + stripe * 8 + (lane >> 2);
                        let col = nt * 8 + (lane & 3) * 2;
                        let address = row * 128 + tile * 32 + col;
                        visits[address] += 1;
                        visits[address + 1] += 1;
                        let swizzle = col ^ ((row & 6) << 2);
                        assert!(swizzle < 32);
                        let bank = (row * 16 + swizzle / 2) % 32;
                        assert!(!std::mem::replace(&mut banks[bank], true));
                        for i in 0..2 {
                            let ldmatrix = ((nt * 8) ^ ((row & 6) << 2)) + (lane & 3) * 2 + i;
                            assert_eq!(swizzle + i, ldmatrix);
                        }
                    }
                }
            }
        }
    }
    assert!(visits.into_iter().all(|n| n == 1));
}

#[test]
fn projected_rows_reconstruct_each_filter_input_and_checkpoint_before_publishing_state() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let body = source
        .split_once("void fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    let epilogue = body
        .split_once("tc_tile_stash_v17_sm120(s_red, acc, tid);")
        .unwrap()
        .1
        .split_once("#else")
        .unwrap()
        .0;
    assert!(body.contains("!is_qkv || conv_state == nullptr"));
    assert!(body.contains("nvfp4_tc_accum_v17_sm120<false, 2>"));
    assert!(epilogue.contains("const int t = lane & 7;"));
    assert!(
        epilogue.contains("const int r = (warp_id << 1) | ((lane >> 3) & 1) | ((lane >> 4) << 3);")
    );
    assert_eq!(epilogue.matches("__syncthreads();").count(), 1);
    assert_eq!(
        epilogue.matches("__shfl_up_sync(0xffffffffu, cur,").count(),
        3
    );
    assert!(epilogue.contains("tc_tile_at_v18_sm120(s_red, r, t) * qkv_tensor_scale"));
    assert!(epilogue.contains("t + 1 == B"));
    assert!(epilogue.contains("conv_ckpt_slot_stride_elems"));
    for channels in 1..=16 {
        for batch in 1..=8 {
            let stride = 3 * channels + 17;
            let mut projected = vec![None; channels * batch];
            let mut history = vec![None; batch * stride];
            for warp in 0..4 {
                let mut banks = [false; 32];
                for lane in 0..32 {
                    let t = lane & 7;
                    let row = (warp << 1) | ((lane >> 3) & 1) | ((lane >> 4) << 3);
                    let l = ((row & 7) << 2) | (t >> 1);
                    let j = ((row >> 3) << 1) | (t & 1);
                    let bank = (l * 4 + j) % 32;
                    assert!(!std::mem::replace(&mut banks[bank], true));
                    if t >= batch || row >= channels {
                        continue;
                    }
                    let current = row * 11 + t + 3;
                    let prior = |delta: usize| {
                        if t < delta {
                            row * 11 + 3 + t - delta
                        } else {
                            let src = lane - delta;
                            let channel = (warp << 1) | ((src >> 3) & 1) | ((src >> 4) << 3);
                            channel * 11 + (src & 7) + 3
                        }
                    };
                    let filter = [prior(3), prior(2), prior(1), current];
                    assert_eq!(projected[t * channels + row].replace(filter), None);
                    for (old, val) in history[t * stride + row * 3..][..3]
                        .iter_mut()
                        .zip(&filter[1..])
                    {
                        assert_eq!(old.replace(*val), None);
                    }
                }
            }
            for t in 0..batch {
                for row in 0..channels {
                    let base = 11 * row + t;
                    assert_eq!(
                        projected[t * channels + row],
                        Some([base, base + 1, base + 2, base + 3])
                    );
                    assert_eq!(
                        &history[t * stride + row * 3..][..3],
                        &[Some(base + 1), Some(base + 2), Some(base + 3)]
                    );
                }
                assert!(
                    history[t * stride + channels * 3..(t + 1) * stride]
                        .iter()
                        .all(Option::is_none)
                );
            }
        }
    }
}

#[test]
fn projection_grid_fits_one_pro_wave_at_five_blocks_per_sm() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    assert!(source.contains("static constexpr int gdn_4way_blocks = 5;"));
    assert!(source.contains("static constexpr int gdn_4way_blocks = 4;"));
    assert!(source.contains(
        "__launch_bounds__(128, gdn_4way_blocks) void fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120("
    ));
    let blocks = (8192 + 4096) / 16 + 2 * 32;
    let resident = |regs: usize| 65536 / (regs * 32).next_multiple_of(256) / 4;
    let waves = |regs| usize::div_ceil(blocks, 188 * resident(regs));
    assert_eq!(resident(109), 4);
    assert_eq!(waves(109), 2);
    assert_eq!(resident(96), 5);
    assert_eq!(waves(96), 1);
}

#[test]
fn tc16_reuses_the_rounded_key_pair_in_the_transposed_state_update() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let body = source
        .split_once("void gdn_prefill_tc_chunk16_recur_v28_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(body.contains("gdn_tc16_load_transposed(s_kh, mt, lane, ah);"));
    assert!(body.contains("gdn_tc16_load_transposed(s_kl, mt, lane, al);"));
    assert!(source.contains("frag[0], frag[2], frag[1], frag[3]"));
    assert!(body.contains(
        "#if !defined(QWEN4_PRO6000_SM120A)\n    __shared__ __align__(16) __nv_bfloat16 s_kth"
    ));
    let mut visited = vec![false; 16 * 128];
    for mt in 0..8 {
        for lane in 0..32 {
            let g = lane >> 2;
            let tq = lane & 3;
            for (dst, slot) in [0, 2, 1, 3].into_iter().enumerate() {
                let d = mt * 16 + 8 * (slot >> 1) + g;
                let t = 8 * (slot & 1) + 2 * tq;
                assert_eq!(d, mt * 16 + 8 * (dst & 1) + g);
                assert_eq!(t, 8 * (dst >> 1) + 2 * tq);
                for src in &mut visited[d * 16 + t..][..2] {
                    assert!(!std::mem::replace(src, true));
                }
            }
        }
        for part in 0..4 {
            let mut banks = [false; 32];
            for lane in 0..8 {
                let t = lane + 8 * (part & 1);
                let d = mt * 16 + 8 * (part >> 1);
                let base = (t * 136 + d) / 2;
                for word in base..base + 4 {
                    assert!(!std::mem::replace(&mut banks[word % 32], true));
                }
            }
        }
    }
    assert!(visited.into_iter().all(|v| v));
}

#[test]
fn precise_preparation_reads_all_pairwise_rows_without_shared_bank_conflicts() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let body = source
        .split_once("void gdn_prefill_tc_chunk16_prep_v27_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert_eq!(body.matches("gdn_tc16_f32_index(").count(), 5);
    assert!(body.contains("const int dst = gdn_tc16_f32_index(i, lane << 2);"));
    assert!(source.contains("return d ^ (((row >> 1) ^ ((row & 1) << 2)) << 2);"));
    let index = |r: usize, d: usize| d ^ (((r >> 1) ^ ((r & 1) << 2)) << 2);
    for row in 0..16 {
        let mut used = [false; 128];
        for lane in 0..32 {
            let dst = index(row, lane * 4);
            assert_eq!(dst % 4, 0);
            for i in 0..4 {
                assert!(!std::mem::replace(&mut used[dst + i], true));
                assert_eq!(index(row, lane * 4 + i), dst + i);
            }
        }
        assert!(used.into_iter().all(|v| v));
    }
    for warp in 0..4 {
        for d in 0..128 {
            let mut banks = [[None; 32]; 3];
            for lane in 0..32 {
                let i = warp * 4 + lane / 8;
                let j0 = (lane % 8) * 2;
                for (access, r) in [i, j0, j0 + 1].into_iter().enumerate() {
                    let bank = index(r, d) % 32;
                    if let Some(prior) = banks[access][bank].replace(r) {
                        assert_eq!(r, prior);
                    }
                }
            }
        }
    }
}

#[test]
fn precise_recurrence_loads_aligned_fragments_for_solve_matrices_and_qk() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let body = source
        .split_once("void gdn_prefill_tc_chunk16_recur_v28_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert_eq!(body.matches("gdn_tc16_load_pair(").count(), 4);
    assert!(body.contains("gdn_tc16_load_pair(s_solh, s_soll, 0, lane, ah, al);"));
    assert!(body.contains("gdn_tc16_load_pair(s_mqkh, s_mqkl, 0, lane, ah, al);"));
    let helper = source
        .split_once("void gdn_tc16_load_pair(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(helper.contains("ldmatrix_m8n8_x4_bf16_v36(&hi[t][d], ah[0], ah[1], ah[2], ah[3])"));
    assert!(helper.contains("ldmatrix_m8n8_x4_bf16_v36(&lo[t][d], al[0], al[1], al[2], al[3])"));
    for (stride, ntiles) in [(136, 8), (24, 1)] {
        for tile in 0..ntiles {
            for reg in 0..4 {
                let mut used = [false; 32];
                for lane in 0..32 {
                    let load_lane = (reg * 8) + (lane >> 2);
                    let t = load_lane & 15;
                    let col = tile * 16 + ((load_lane >> 4) << 3);
                    assert_eq!((t * stride + col) % 8, 0);
                    let offset = t * stride + col + ((lane & 3) << 1);
                    let expected = (lane / 4 + (reg % 2) * 8) * stride
                        + tile * 16
                        + (reg / 2) * 8
                        + (lane % 4) * 2;
                    assert_eq!(offset, expected);
                    assert!(!std::mem::replace(&mut used[(offset / 2) % 32], true));
                }
            }
        }
    }
}

#[test]
fn full_precision_gates_preserve_every_warp_reduction_and_vector_address_in_place() {
    let src = include_str!("../kernels/sm120/gdn.cuh");
    let body = src
        .split_once("void gdn_gate_f32_pro6000_sm120a(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(body.contains("const int vh = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);"));
    assert!(body.contains("const int lane = threadIdx.x & 31;"));
    assert_eq!(body.matches("sigmoid_f(").count(), 4);
    assert!(body.contains("sq = warp_reduce_sum(sq);"));
    let launch = body.find("pdl_wait_primary();").unwrap();
    let load = body.find("raw_out + base").unwrap();
    let write = body.find("out + base) = res").unwrap();
    assert!(launch < load && load < write);
    for warps in [1, 2, 4, 8] {
        let mut visits = [false; 1024];
        for block in 0..32 / warps {
            for tid in 0..32 * warps {
                let head = block * warps + (tid >> 5);
                let lane = tid & 31;
                let offset = head * 128 + lane * 4;
                assert!(offset + 4 <= 4096);
                assert!(!std::mem::replace(&mut visits[offset / 4], true));
            }
        }
        assert!(visits.into_iter().all(|v| v));
    }
}

#[test]
fn eight_row_convolutions_keep_distinct_activations_and_one_owner_of_all_history() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let legacy = source
        .split_once("void gdn_conv1d_silu_prefill_2d_sm120(")
        .unwrap();
    assert!(legacy.0.ends_with(
        "#if !defined(QWEN4_PRO6000_SM120A)\nextern \"C\" __global__ __launch_bounds__(256, 4) "
    ));
    assert!(
        legacy
            .1
            .split_once("#endif")
            .unwrap()
            .0
            .contains("void gdn_conv1d_update_state_sm120(")
    );
    let pro = source
        .split_once("void gdn_conv_f32_pro6000_sm120a(")
        .unwrap();
    assert!(pro.0.ends_with(
        "#if defined(QWEN4_PRO6000_SM120A)\nextern \"C\" __global__ __launch_bounds__(256, 6) "
    ));
    let body = source
        .split_once("void gdn_conv_window(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(body.contains("if constexpr (bf16_io)"));
    assert!(body.contains("__float2bfloat16_rn(y * sigmoid_f(y))"));
    assert!(body.contains("v9p_silu_f(y)"));
    assert!(body.contains("fmaf(x_m3, w01.x, fmaf(x_m2, w01.y, fmaf(x_m1, w23.x, x_0 * w23.y)))"));
    assert_eq!(body.matches("if (t0 == 0)").count(), 2);
    let sections = body.split("if (t0 == 0) {").collect::<Vec<_>>();
    assert_eq!(sections.len(), 3);
    assert!(!sections[0].contains("conv_state["));
    for area in &sections[1..] {
        let (inside, rest) = area.split_once('}').unwrap();
        assert_eq!(inside.matches("conv_state[").count(), 3);
        assert!(!rest.contains("conv_state["));
    }
    for len in 1usize..=257 {
        let mut writes = vec![0; len];
        for tile in (0..len.div_ceil(8)).rev() {
            let start = tile * 8;
            let mut history = [start, start + 1, start + 2];
            for (t, count) in writes.iter_mut().enumerate().skip(start).take(8) {
                assert_eq!(history, [t, t + 1, t + 2]);
                history = [history[1], history[2], t + 3];
                *count += 1;
            }
        }
        assert!(writes.into_iter().all(|v| v == 1));
    }
}
#[test]
fn both_slot_precisions_order_history_reads_and_last_writer_across_all_blocks() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    for name in [
        "gdn_decode_multi_slot_bf16io_v34_sm120",
        "gdn_decode_multi_slot_v13_sm120",
    ] {
        let body = source
            .split_once(&format!("void {name}("))
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0;
        assert!(!body.contains("atomicAdd(conv_tickets"));
        let last_read = body
            .find("gdn_shift_conv_silu_v13_sm120(st, conv_w, ch_k")
            .unwrap();
        let sync = body.find("__syncthreads();").unwrap();
        let ticket = body.find("atom.acq_rel.gpu.global.add.u32").unwrap();
        let publish = body.find("if (s_last_reader)").unwrap();
        let reset = body
            .find("if (tid == 0) conv_tickets[c * 16 + kh] = 0u;")
            .unwrap();
        assert!(last_read < sync && sync < ticket && ticket < publish && publish < reset);
        assert!(body[ticket..publish].contains("\"memory\""));
        assert!(body[ticket..publish].contains("old_ticket == 15u"));
        let write = body.find("publish_conv();").unwrap_or(publish);
        assert!(body[ticket..write].contains("__syncthreads();"));
    }
}
#[test]
fn optional_half_gate_keeps_unrounded_full_output_and_converts_each_pair_once() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let body = source
        .split_once("void gdn_gate_f16_pro6000_sm120a(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(body.contains("const int vh = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);"));
    assert!(body.contains("const int lane = threadIdx.x & 31;"));
    let mut rest = body;
    for marker in [
        "pdl_wait_primary();",
        "raw_out + base",
        "sq = warp_reduce_sum(sq);",
        "res.w = y.w * inv_rms * nw23.y * sigmoid_f(zv.w);",
        "reinterpret_cast<float4*>(out + base) = res;",
        "if (out_fp16 != nullptr)",
        "__floats2half2_rn(res.x, res.y)",
        "__floats2half2_rn(res.z, res.w)",
        "reinterpret_cast<uint2*>(out_fp16 + base)",
        "pdl_launch_dependents();",
    ] {
        rest = rest
            .split_once(marker)
            .unwrap_or_else(|| panic!("missing {marker}"))
            .1;
    }
    let old = source
        .split_once("void gdn_rmsnorm_silu_gate_fp16_d128(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(old.contains("if (out_fp16 != nullptr)"));
}
#[test]
fn paired_slot_lanes_own_each_recurrent_value_once_and_publish_after_eight_reads() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    for (name, narrow) in [
        ("gdn_decode_slots_pair_pro6000_sm120a", false),
        ("gdn_decode_slots_pair_bf16_pro6000_sm120a", true),
    ] {
        let entry = source
            .split_once(&format!("void {name}("))
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0;
        assert!(entry.contains(&format!("gdn_decode_slot_pairs<{narrow}>(")));
    }
    let body = source
        .split_once("void gdn_decode_slot_pairs(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    let mut rest = body;
    for marker in [
        "col_tile >= 4",
        "dv_base = col_tile << 5",
        "pdl_wait_primary();",
        "ssm_state_ptrs[c]",
        "head_ptr + dv_base + 2 * col",
        "packed[r] = head[(k_grp + (r << 3)) * 64];",
        "if (tid < 32)",
        "gdn_shift_conv_silu_v13_sm120(st, conv_w, ch_v",
        "__syncthreads();",
        "atom.acq_rel.gpu.global.add.u32",
        "old_ticket == 7u",
        "__syncthreads();",
        "if (s_last_reader)",
        "conv_tickets[c * 16 + kh] = 0u;",
        "fmaf(s_reg[r].x, s_k[ki], pred.x)",
        "fmaf(s_reg[r].y, s_k[ki], pred.y)",
        "__shfl_xor_sync(0xffffffffu, pred.x, 16)",
        "__shfl_xor_sync(0xffffffffu, pred.y, 16)",
        "__syncthreads();",
        "s_v[2 * col]",
        "s_v[2 * col + 1]",
        "fmaf(s_k[ki], delta.x, s_reg[r].x)",
        "fmaf(s_k[ki], delta.y, s_reg[r].y)",
        "head[ki * 64] = __floats2bfloat162_rn(",
        "__syncthreads();",
        "__floats2bfloat162_rn(out.x, out.y)",
        "reinterpret_cast<float2*>",
    ] {
        rest = rest
            .split_once(marker)
            .unwrap_or_else(|| panic!("missing {marker}"))
            .1;
    }
    let mut writes = vec![false; 128 * 128];
    let mut output = [false; 128];
    let mut tickets = [0u8; 16];
    for tile in 0..4 {
        for head in 0..32 {
            tickets[head / 2] += 1;
        }
        for tid in 0..128 {
            let group = tid >> 4;
            for component in 0..2 {
                let col = tile * 32 + 2 * (tid & 15) + component;
                if tid < 16 {
                    assert!(!std::mem::replace(&mut output[col], true));
                }
                for step in 0..16 {
                    let row = group + step * 8;
                    let offset = 128 * row + col;
                    assert_eq!(offset, (row * 64 + tile * 16 + (tid & 15)) * 2 + component);
                    assert!(!std::mem::replace(&mut writes[offset], true));
                }
            }
        }
    }
    assert!(writes.into_iter().chain(output).all(|x| x));
    assert_eq!(tickets, [8; 16]);
}
#[test]
fn pro_images_exclude_both_legacy_slot_entries_and_share_the_half_gate_body() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    for name in [
        "gdn_decode_multi_slot_v13_sm120",
        "gdn_decode_multi_slot_bf16io_v34_sm120",
    ] {
        let (before, after) = source.split_once(&format!("void {name}(")).unwrap();
        assert!(before.ends_with(
            "#if !defined(QWEN4_PRO6000_SM120A)\nextern \"C\" __global__ __launch_bounds__(128, 8) "
        ));
        assert!(after.split_once("\n}").unwrap().1.starts_with("\n#endif"));
    }
    let gate = source
        .split_once("void gdn_gate_f16_pro6000_sm120a(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(gate.contains("#else\nextern \"C\" __global__ __launch_bounds__(32, 16) void gdn_rmsnorm_silu_gate_fp16_d128("));
    assert_eq!(gate.matches("__floats2half2_rn(").count(), 2);
}

#[test]
fn value_fetches_join_four_adjacent_tiles_with_single_owner_and_distinct_shared_banks() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    for term in [
        "return (tile ^ ((row >> 1) & 3)) << 3;",
        "const int row = tid >> 2;",
        "const int tile = tid & 3;",
        "const bool active = row < rows;",
        "v_head - (tq << 1) - (tid >> 6) * 8",
        "src + (size_t)(active ? row : 0) * 8192 + tile * 8",
        "&values[row][gdn_v_col(row, tile)]",
        "&s_values[lane][gdn_v_col(lane, tid >> 6)]",
    ] {
        assert!(source.contains(term), "missing {term}");
    }
    let index = |row: usize, tile: usize| row * 32 + ((tile ^ ((row >> 1) & 3)) << 3);
    for len in 1..=32 {
        let mut packed = [None; 32 * 32];
        for tid in 0..128 {
            let row = tid >> 2;
            let tile = tid & 3;
            for j in 0..8 {
                let p = index(row, tile) + j;
                let value = (row < len).then_some(row * 8192 + tile * 8 + j);
                assert!(packed[p].replace(value).is_none());
            }
        }
        for tile in 0..4 {
            for base in (0..32).step_by(8) {
                let mut banks = [false; 32];
                for lane in base..base + 8 {
                    for j in 0..8 {
                        let p = index(lane, tile) + j;
                        assert_eq!(
                            packed[p],
                            Some((lane < len).then_some(lane * 8192 + tile * 8 + j))
                        );
                        if j % 2 == 0 {
                            assert!(!std::mem::replace(&mut banks[p / 2 % 32], true));
                        }
                    }
                }
                assert!(banks.iter().all(|&touched| touched));
            }
        }
    }
}

#[test]
fn fused_conv32_assigns_every_channel_once_and_normalizes_after_the_shared_write() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let body = source
        .split_once("void gdn_prepare32(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    let wait = body.find("pdl_wait_primary();").unwrap();
    let conv = body.find("gdn_conv_window<true, 32>").unwrap();
    let ready = body.find("__syncthreads();").unwrap();
    let normalize = body.find("const uint2 qraw").unwrap();
    assert!(wait < conv && conv < ready && ready < normalize);
    assert!(body.contains("s_buf.qk.q[i]") && body.contains("s_buf.qk.k[i]"));
    assert!(source.contains("void gdn_conv_prep32_dual_pro6000_sm120a("));
    assert!(source.contains("gdn_prepare32<false>("));
    assert!(source.contains("gdn_prepare32<true>("));
    assert!(body.contains("4096 + (kh - 16) * 256 + tid"));
    assert!(body.contains("kh * 128 + group * 2048 + (tid & 127)"));
    assert!(body.contains("fused ? 32 : 16"));
    let mut seen = [false; 8192];
    for head in 0..32 {
        for tid in 0..256 {
            let d = if head < 16 {
                head * 128 + (tid >> 7) * 2048 + (tid & 127)
            } else {
                4096 + (head - 16) * 256 + tid
            };
            assert!(!std::mem::replace(&mut seen[d], true));
        }
    }
    assert!(seen.into_iter().all(|x| x));
    for rows in 1..=257usize {
        let source = (0..rows)
            .map(|i| (((i * 73) % 37) as f32 - 18.) / 16.)
            .collect::<Vec<_>>();
        let start = [-0.5f32, -0.0, 1.0];
        let all = [start.as_slice(), &source].concat();
        let window = |width: usize| {
            let mut outputs = vec![None; rows];
            let mut history = start;
            for base in (0..rows).step_by(width) {
                let mut state = if base == 0 {
                    history
                } else {
                    source[base - 3..base].try_into().unwrap()
                };
                for t in base..rows.min(base + width) {
                    let v = state[0].mul_add(
                        -0.375,
                        state[1].mul_add(0.25, state[2].mul_add(0.5, source[t] * 0.875)),
                    );
                    assert!(outputs[t].replace(v.to_bits()).is_none());
                    state = [state[1], state[2], source[t]];
                }
                if base == 0 {
                    history = std::array::from_fn(|i| all[rows + i]);
                }
            }
            (outputs, history.map(f32::to_bits))
        };
        assert_eq!(window(8), window(32));
    }
}

#[test]
fn chunk32_wide_and_legacy_warps_own_identical_query_and_solve_matrices() {
    let src = include_str!("../kernels/sm120/gdn.cuh");
    for token in [
        "__launch_bounds__(256, 2) void gdn_conv_prep32_dual_pro6000_sm120a(",
        "constexpr int warps = fused ? 8 : 4;",
        "constexpr int columns = 8 / warps;",
        "const int wm = warp / (warps / 2);",
        "const int wn = warp % (warps / 2);",
        "const int c_base = wn * columns * 8;",
        "((warp & 3) ^ (3 * head)) * 8",
    ] {
        assert!(src.contains(token), "missing {token}");
    }
    for warps in [4, 8] {
        let mut product = [[0; 32]; 32];
        let mut solve = [[[0; 32]; 32]; 2];
        for warp in 0..warps {
            let head = warp / (warps / 2);
            let columns = 8 / warps;
            for lane in 0..32 {
                let g = lane >> 2;
                let q = lane & 3;
                for pass in 0..columns {
                    let base = ((warp % (warps / 2)) * columns + pass) * 8;
                    for row in [head * 16 + g, head * 16 + g + 8] {
                        product[row][base + 2 * q] += 1;
                        product[row][base + 2 * q + 1] += 1;
                    }
                    let first = if warps == 8 {
                        ((warp & 3) ^ (3 * head)) * 8
                    } else {
                        pass * 16 + ((warp ^ pass) & 1) * 8
                    };
                    for row in (q..32).step_by(4) {
                        solve[head][row][first + g] += 1;
                    }
                }
            }
        }
        assert_eq!(product, [[1; 32]; 32]);
        assert_eq!(solve, [[[1; 32]; 32]; 2]);
    }
}

#[test]
fn gate_reads_the_recent_rows_first_only_when_both_inputs_span_the_pro_cache() {
    let source = include_str!("../kernels/sm120/gdn.cuh");
    let entry = source
        .split_once("void gdn_gate_quant_pro6000_sm120a(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(entry.contains("B >= 8192 ? gridDim.y - 1 - blockIdx.y : blockIdx.y"));
    assert!(entry.contains("M_padded, vh, row)"));
    for active in [1usize, 4507, 8191, 8192, 8193, 10240] {
        let rows = active.next_multiple_of(128);
        let mut seen = vec![false; rows];
        for y in 0..rows {
            let row = if active * 4096 * 2 * 2 >= 128 << 20 {
                rows - 1 - y
            } else {
                y
            };
            assert_eq!(row, if active < 8192 { y } else { rows - y - 1 });
            assert!(!std::mem::replace(&mut seen[row], true));
        }
        assert!(seen.into_iter().all(|x| x));
    }
}
