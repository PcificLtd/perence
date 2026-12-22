const TP: &str = include_str!("../kernels/sm90a/tp2_nvlink_sm90a.cu");
const LAYOUT: &str = include_str!("../kernels/sm90a/peer_layout_sm90a.cuh");

#[test]
fn residual_addition_follows_the_unfused_rank_invariant_order() {
    let a = 16_777_216.0f32;
    let b = -16_777_216.0f32;
    let x = 1.0f32;
    assert_eq!((a + x) + b, 0.0);
    assert_eq!((b + x) + a, 1.0);
    assert_eq!((a + b) + x, (b + a) + x);
    assert!(TP.contains("add_float4(sum, residual[i])"));
}

#[test]
fn each_sequence_has_one_writer_and_a_strictly_older_receive_bank() {
    fn explore(progress: [u8; 2], publish: [u8; 2], banks: [[u8; 2]; 2]) -> usize {
        if progress == [5, 5] {
            return 1;
        }
        let mut reached = 0;
        for rank in 0..2 {
            let peer = rank ^ 1;
            let mut step = progress;
            let mut sent = publish;
            let mut data = banks;
            if progress[rank] == 5 {
                continue;
            }
            let n = progress[rank] + 1;
            let slot = usize::from(n & 1);
            if publish[rank] < n {
                assert!(data[peer][slot] <= progress[peer]);
                data[peer][slot] = n;
                sent[rank] = n;
            } else if publish[peer] >= n {
                assert_eq!(data[rank][slot], n);
                step[rank] = n;
            } else {
                continue;
            }
            reached += explore(step, sent, data);
        }
        assert!(reached > 0, "waiting on a transfer neither rank can issue");
        reached
    }
    assert!(explore([0; 2], [0; 2], [[0; 2]; 2]) > 100);
    for target in [0, 1, u32::MAX - 1, u32::MAX] {
        for offset in -2..=1 {
            let seen = target.wrapping_add_signed(offset);
            assert_eq!((seen.wrapping_sub(target) as i32) >= 0, offset >= 0);
        }
    }
    assert!(TP.contains("st.release.sys.global.u32"));
    assert!(TP.contains("ld.acquire.sys.global.u32"));
    assert!(TP.contains("seq & 1u"));
}

#[test]
fn stripe_ownership_is_stable_across_batch_and_sm_limit_changes() {
    let bank = (8 << 20) / 16;
    let half = bank / 2;
    let owner = |pos: usize| (pos % bank / half) * 128 + (pos / 256) % 128;
    for vectors in [
        1,
        32,
        255,
        256,
        257,
        1408,
        14336,
        16400,
        49152,
        half - 1,
        half,
        half + 1,
        458752,
        bank - 1,
        bank,
        bank + 1,
        2 * bank + 3,
        3 * bank + 70000,
    ] {
        let tiled = vectors > half;
        let stripes = if tiled {
            256
        } else {
            128usize.min(usize::div_ceil(vectors, 256))
        };
        let mut expected = vec![0usize; stripes];
        for grid in [1, 3, 7, 16, 28, 64, 128, 256] {
            let mut visited = vec![0u8; vectors];
            let mut tickets = vec![0usize; stripes];
            for block in 0..grid {
                for stripe in (block..stripes).step_by(grid) {
                    let start = if tiled { stripe / 128 * half } else { 0 };
                    for offset in (0..vectors).step_by(bank) {
                        let limit = vectors.min(offset + start + half);
                        let first = offset + start + stripe % 128 * 256;
                        if first >= limit {
                            break;
                        }
                        tickets[stripe] += 1;
                        for base in (first..limit).step_by(128 * 256) {
                            assert_eq!(owner(base), stripe);
                            for seen in visited[base..limit].iter_mut().take(256) {
                                *seen += 1;
                            }
                        }
                    }
                }
            }
            assert!(visited.iter().all(|&n| n == 1));
            if grid == 1 {
                expected = tickets;
            } else {
                assert_eq!(tickets, expected);
            }
        }
    }
    assert!(TP.contains("constexpr uint32_t width = kExchangeStripes / 2"));
    assert!(TP.contains("Tiled ? (stripe / width) * (step / 2) : 0"));
    assert!(TP.contains("start + (stripe % width) * kThreads"));
    assert!(TP.contains("vectors > kExchangeBankBytes / (2 * sizeof(float4))"));
    assert!(LAYOUT.contains("kExchangeStripes = 256"));
    assert!(LAYOUT.contains("kProtocol = 0x48583203u"));
    assert!(TP.contains("if (first_vector >= count) break"));
    assert!(TP.contains("offset += step"));
    assert!(TP.contains("while (Tiled && offset < n)"));
    assert!(TP.contains("* kThreads : stripe * kThreads;"));
    assert!(TP.contains("Gather ? offset * 2u : offset"));
    assert!(LAYOUT.contains("kExchangeControlEnd"));
    assert!(TP.contains("stripe += gridDim.x"));
    assert!(TP.contains("width * kThreads"));
}

#[test]
fn two_small_banks_cover_full_rows_and_tile_image_and_vocabulary_transfers() {
    let bank = 8 << 20;
    assert!(LAYOUT.contains("kExchangeBankBytes = 8u * 1024u * 1024u"));
    assert!(TP.contains("residual ? residual + offset : nullptr"));
    for (width, rows, gather) in [
        (5632usize, 256usize, false),
        (7168, 256, false),
        (2048, 12100, false),
        (131072, 129, true),
        (131072, 256, true),
        (4096, 256, true),
        (32, 256, true),
    ] {
        let total = width * rows;
        let unit = if gather { width } else { 4 };
        let cap = bank / (4 * unit);
        let mut covered = 0;
        for chunk in (0..total / unit).step_by(cap) {
            let units = cap.min(total / unit - chunk);
            assert_eq!(chunk * unit, covered);
            assert!(units * unit * 4 <= bank);
            if gather {
                assert_eq!((chunk * unit) % width, 0);
            }
            covered += units * unit;
        }
        assert_eq!(covered, total);
        if !gather && rows <= 256 {
            assert!(total * 4 <= bank);
        }
    }
}

#[test]
fn publish_writes_the_local_gather_lane_and_finish_writes_only_the_other_rank() {
    for width in [32usize, 4096, 8192, 131072] {
        let shift = width.trailing_zeros() - 2;
        for rank in 0..=1 {
            let mut visits = vec![0u8; 2 * 17 * (width / 4)];
            for i in 0..17 * (width / 4) {
                let base = i + ((i >> shift) << shift);
                let local = base + (rank << shift);
                let peer = base + ((1 - rank) << shift);
                assert_eq!(local / (width / 4), 2 * (i / (width / 4)) + rank);
                assert_eq!(peer / (width / 4), 2 * (i / (width / 4)) + 1 - rank);
                visits[local] += 1;
                visits[peer] += 1;
            }
            assert!(visits.iter().all(|&n| n == 1));
        }
    }
    assert!(TP.contains("exchange_publish("));
    let body = TP
        .split_once("void exchange_finish(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(!body.contains("] = local;"));
}

#[test]
fn direct_transfers_require_symmetric_hardware_support_and_the_current_peer_layout() {
    let runtime = include_str!("../kernels/sm90a/flash422b_runtime_sm90a.cu");
    for required in [
        "h200_query_nvlink_peer(",
        "cudaDevAttrCooperativeLaunch",
        "cudaDevP2PAttrNativeAtomicSupported",
        "cuMemGetAddressRange(",
        "h200_peer::compatible(",
        "state.peer_exchange_ready",
        "h200_tp2_exchange_p2p_ctx(",
        "h200_tp2_all_reduce_p2p_ctx(",
        "ncclAllGather(",
    ] {
        assert!(
            runtime.contains(required),
            "missing preflight or fallback {required}"
        );
    }
    for removed in [
        "FLASH422B_AR_BF16",
        "all_reduce_lamport",
        "all_reduce_offset_residual",
        "all_reduce_p2p_bf16",
    ] {
        assert!(!TP.contains(removed));
        assert!(!runtime.contains(removed));
    }
    assert!(LAYOUT.contains("static_assert(!compatible("));
    assert!(LAYOUT.contains("kExchangeControlOffset - sizeof(Contract)"));
}

#[test]
fn peer_rebind_releases_old_graph_pointers_before_closing_mappings() {
    let runtime = include_str!("../kernels/sm90a/flash422b_runtime_sm90a.cu");
    let body = runtime
        .split_once("Flash422bStatus release_peer_bindings(State &state)")
        .expect("missing synchronized rebind")
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    let sync = body.find("cudaStreamSynchronize").unwrap();
    let close = body.find("close_opened_peer_ipc").unwrap();
    for drop in [
        "destroy_decode_graph",
        "destroy_mtp_verify_graph",
        "destroy_mtp_draft_graphs",
        "destroy_batch_graphs",
    ] {
        let position = body.find(drop).unwrap();
        assert!(sync < position && position < close);
    }
    assert_eq!(runtime.matches("release_peer_bindings(state)").count(), 3);
}

#[test]
fn simultaneous_device_discovery_cannot_tear_down_a_live_nvml_probe() {
    let source = include_str!("../kernels/sm90a/engine_sm90a.cu");
    for name in ["void query_nvml(", "H200Status h200_query_nvlink_peer("] {
        let body = source
            .split_once(name)
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0;
        let first_call = body.find("dlopen(").unwrap();
        let held = body
            .find("std::lock_guard<std::mutex> lock(nvml_mutex);")
            .unwrap();
        assert!(held < first_call);
        assert!(body.rfind("dlclose(").unwrap() < body.rfind("#else").unwrap());
    }
    assert_eq!(source.matches("std::mutex nvml_mutex;").count(), 1);
}
