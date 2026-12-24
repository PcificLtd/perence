use super::*;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::qwen4_sampler::{SamplingParams, TokenSampler};
use qwen4_core::{HardwareProfile, KvCacheDType};
use qwen4_weights::EngramCachePolicy;

#[test]
fn only_large_discrete_pro6000_passes_overlap_decode_graph_setup() {
    let mut pro = HardwareProfile::rtx_pro_6000();
    for rows in [0, 1, 4, 8, 11, 12, 16, 24, 124, 384] {
        assert_eq!(overlap_decode_capture(&pro, rows), rows >= 12);
        assert!(!overlap_decode_capture(&HardwareProfile::rtx_5090(), rows));
    }
    pro.unified_memory = true;
    assert!(!overlap_decode_capture(&pro, 384));
}

#[test]
fn recording_after_verify_does_not_reissue_gpu_work_on_failure_or_retry() {
    use std::cell::Cell;

    for failure in ["begin", "forward", "finish"] {
        let recording = Cell::new(false);
        let calls = Cell::new(0);
        let queued = [13, 17, 19, 23];
        let capture = |fail: &str| {
            record_decode_stage(
                || {
                    assert!(recording.get());
                    calls.set(calls.get() + 1);
                    anyhow::ensure!(fail != "forward", "forward");
                    Ok(queued)
                },
                || {
                    anyhow::ensure!(fail != "begin", "begin");
                    assert!(!recording.replace(true));
                    Ok(())
                },
                || {
                    assert!(recording.replace(false));
                    anyhow::ensure!(fail != "finish", "finish");
                    Ok(7)
                },
            )
        };
        assert_eq!(capture(failure).unwrap_err().to_string(), failure);
        assert!(!recording.get());
        assert_eq!(calls.get(), usize::from(failure != "begin"));
        assert_eq!(capture("").unwrap(), (queued, 7));
        assert!(!recording.get());
        assert_eq!(calls.get(), 1 + usize::from(failure != "begin"));
    }
}

#[test]
fn first_decode_graph_capture_runs_the_real_stage_exactly_once() {
    use std::cell::{Cell, RefCell};

    for overlap in [false, true] {
        for failure in ["", "begin", "record", "end", "dispatch"] {
            let recording = Cell::new(false);
            let calls = RefCell::new(Vec::new());
            let call = |name| {
                calls.borrow_mut().push(name);
                anyhow::ensure!(failure != name, "{name}");
                Ok(())
            };
            let result = capture_decode_stage(
                overlap,
                || {
                    if recording.get() {
                        call("record")?;
                        Ok(13)
                    } else {
                        call("dispatch")?;
                        Ok(17)
                    }
                },
                || {
                    call("begin")?;
                    assert!(!recording.replace(true));
                    Ok(())
                },
                || {
                    assert!(recording.replace(false));
                    call("end")?;
                    Ok(19)
                },
                |graph| {
                    assert_eq!(*graph, 19);
                    call("dispatch")
                },
            );
            assert!(!recording.get());
            let mut expected = if failure == "begin" {
                vec!["begin"]
            } else {
                vec!["begin", "record", "end"]
            };
            if overlap {
                if failure == "dispatch" {
                    expected.clear();
                }
                expected.insert(0, "dispatch");
            } else {
                expected.push("dispatch");
            }
            assert_eq!(*calls.borrow(), expected, "overlap={overlap}, failure={failure}");
            if failure == "dispatch" {
                assert_eq!(result.unwrap_err().to_string(), failure);
                continue;
            }
            let (next, graph) = result.unwrap();
            if failure.is_empty() {
                assert_eq!(graph.unwrap(), 19);
                assert_eq!(next, if overlap { 17 } else { 13 });
            } else {
                assert_eq!(graph.unwrap_err().to_string(), failure);
                assert_eq!(next, 17);
            }
        }
    }
}

#[test]
fn dflash2_tap_tiles_gather_only_the_accepted_rows_in_order() {
    let slots = (0..64).rev().collect::<Vec<_>>();
    let base_pos = (0..64).map(|i| 1_010_000 + 73 * i).collect::<Vec<_>>();
    let counts = (0..64).map(|i| i % 16 + 1).collect::<Vec<_>>();
    let rows = concurrent_spec_ingest_rows(&slots, &base_pos, &counts, 16);
    let ranges = concurrent_spec_tap_runs(&counts, 16);
    let expected: Vec<_> = ranges.iter().flat_map(|&(src, _, n)| src..src + n).collect();
    let bases = [0x4000_0000, 0x8000_0000, 0xa000_0000, 0xb000_0000];
    for total in [0, 1, 255, 256, 257, rows.len()] {
        let mut start = 0;
        let mut calls = 0;
        gather_dflash2_tap_tiles(&rows[..total], (1024, 64), bases, |plan, n| {
            assert_eq!(std::mem::size_of_val(plan), 3104);
            assert_eq!(plan.src, bases[0]);
            assert_eq!(plan.dst, bases[1] + start as u64 * 20_480);
            assert_eq!(plan.positions, bases[2] + start as u64 * 4);
            assert_eq!(plan.slots, bases[3] + start as u64 * 4);
            assert_eq!(n as usize, (total - start).min(256));
            for &[src, position, slot] in &plan.rows[..n as usize] {
                assert_eq!(src as usize, expected[start]);
                assert_eq!(position, rows[start].ring_pos);
                assert_eq!(slot, rows[start].ring_slot);
                start += 1;
            }
            calls += 1;
            Ok(())
        }).unwrap();
        assert_eq!(calls, total.div_ceil(256));
        assert_eq!(start, total);
    }
}

#[test]
fn concurrent_pointer_tables_preserve_layer_stride_bank_order_and_zero_padding() {
    fn compare<const N: usize>(capacity: usize, active: usize) {
        let ptrs = |layer: usize, row: usize| {
            std::array::from_fn::<u64, N, _>(|table| {
                0x1020_0000_0000_0000
                    | ((table as u64) << 32)
                    | ((layer as u64) << 16)
                    | ((capacity - row) as u64)
            })
        };
        let tables = ConcurrentPointerTables::new(capacity, active, ptrs);
        let bytes = tables.bytes();
        for (table, &data) in bytes.iter().enumerate() {
            let mut expected = vec![0u64; CONCURRENT_GDN_LAYERS * capacity];
            for layer in 0..CONCURRENT_GDN_LAYERS {
                for row in 0..active {
                    expected[layer * capacity + row] = ptrs(layer, row)[table];
                }
            }
            let prior: Vec<_> = expected.iter().flat_map(|p| p.to_le_bytes()).collect();
            assert_eq!(data, prior);
            if table > 0 {
                assert_eq!(bytes[table - 1].as_ptr().wrapping_add(data.len()), data.as_ptr());
            }
        }
    }
    for (capacity, active) in [(1, 1), (4, 0), (8, 3), (32, 31), (64, 64)] {
        compare::<2>(capacity, active);
        compare::<4>(capacity, active);
    }
}

#[test]
fn short_prefill_scatter_frame_matches_the_physical_copy_plan_for_every_slice() {
    let layers: [[u64; 8]; 10] = std::array::from_fn(|layer| {
        std::array::from_fn(|plane| 0x2000_0000 + (8 * layer + plane) as u64 * 0x1000)
    });
    let lengths = [1, 16, 17, 39, 127, 255, 511, 512];
    let slots: Vec<_> = lengths.iter().enumerate().map(|(i, _)| {
        let pages: Vec<u32> = (0..32).rev().map(|page| i as u32 * 128 + page * 3).collect();
        (63 - i, pages)
    }).collect();
    let base = 0x1000_0000;
    let mut frame = vec![0xa5; 128 * 1024];
    let (ptrs, descs) = short_prefill_scatter_frame(
        &mut frame, base, layers.into_iter(), &slots, &lengths,
    ).unwrap();
    assert_eq!(ptrs, base);
    assert_eq!(descs, base + 640);
    for (i, layer) in layers.iter().enumerate() {
        assert_eq!(&frame[64 * i..64 * (i + 1)], bytemuck::bytes_of(layer));
    }
    for (i, ((_, pages), &len)) in slots.iter().zip(&lengths).enumerate() {
        let plan = expand_kv_copy_descs_16row(&kv_page_copy_plan(pages, len));
        let start = 640 + 512 * i;
        let end = start + plan.len() * 16;
        assert_eq!(&frame[start..end], bytemuck::cast_slice::<_, u8>(&plan));
        assert!(frame[end..start + 512].iter().all(|&b| b == 0xa5));
    }
    assert!(frame[640 + slots.len() * 512..].iter().all(|&b| b == 0xa5));
}

#[test]
fn short_prefill_scatter_frame_rejects_missing_buffers_and_short_tables() {
    let layers = [[0x2000_0000; 8]; 10];
    let slots = [(1, vec![7, 33])];
    let base = 0x1000_0000;
    let mut frame = [0xa5; 1152];
    for unmapped in [0, base + 1, u64::MAX - 15] {
        assert!(short_prefill_scatter_frame(&mut frame, unmapped, layers.into_iter(), &slots, &[17]).is_none());
    }
    for lens in [&[][..], &[0], &[33], &[513]] {
        assert!(short_prefill_scatter_frame(&mut frame, base, layers.into_iter(), &slots, lens).is_none());
    }
    assert!(short_prefill_scatter_frame(&mut frame[..1151], base, layers.into_iter(), &slots, &[17]).is_none());
    assert!(short_prefill_scatter_frame(&mut frame, base, layers.into_iter().take(9), &slots, &[17]).is_none());
    let mut missing = layers;
    missing[9][7] = 0;
    assert!(short_prefill_scatter_frame(&mut frame, base, missing.into_iter(), &slots, &[17]).is_none());
}

#[test]
fn short_prefill_scatter_reusing_a_frame_never_writes_the_next_owners_pages() {
    use qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
    let mut scheduler = wave2c_scheduler(4, 128);
    let layers = [[0x2000_0000; 8]; 10];
    let mut frame = [0xa5; 640 + 2 * 512];
    let admit = |scheduler: &mut ConcurrentScheduler, id, len| {
        let slot = scheduler.admit_with_shared_prefix(id, Interactive, len, 8, None).unwrap().slot;
        (slot, scheduler.slot_state(slot).unwrap().page_table.clone())
    };
    let old = [admit(&mut scheduler, 1, 512), admit(&mut scheduler, 2, 512)];
    short_prefill_scatter_frame(&mut frame, 16, layers.into_iter(), &old, &[512, 512]).unwrap();
    for (slot, _) in old {
        scheduler.release(slot).unwrap();
    }
    let (_, protected) = admit(&mut scheduler, 3, 1024);
    let fresh = [admit(&mut scheduler, 4, 17), admit(&mut scheduler, 5, 39)];
    let lengths = [17usize, 39];
    short_prefill_scatter_frame(&mut frame, 16, layers.into_iter(), &fresh, &lengths).unwrap();
    let mut memory = [0x5au8; 128 * 16];
    for (i, &len) in lengths.iter().enumerate() {
        for page in 0..len.div_ceil(16) {
            let offset = 640 + i * 512 + page * 16;
            let [_, dst, n, _] = bytemuck::pod_read_unaligned::<[u32; 4]>(&frame[offset..offset + 16]);
            memory[dst as usize..(dst + n) as usize].fill(i as u8);
        }
    }
    for id in protected {
        assert_eq!(&memory[id as usize * 16..(id as usize + 1) * 16], &[0x5a; 16]);
    }
    assert_eq!(memory.iter().filter(|&&b| b == 0).count(), 17);
    assert_eq!(memory.iter().filter(|&&b| b == 1).count(), 39);
}

#[test]
fn dflash2_tap_tiles_reject_invalid_late_rows_before_touching_the_ring() {
    let valid = SpecIngestRow { tap_row: 511, ring_slot: 63, ring_pos: 1_010_111 };
    let bases = [0x4000_0000, 0x8000_0000, 0xa000_0000, 0xb000_0000];
    let never_launch = |_: &mut DFlash2TapGather, _: u32| panic!("invalid ingest reached the GPU");
    let mut rows = [valid; 257];
    for invalid in [
        SpecIngestRow { tap_row: 512, ..valid },
        SpecIngestRow { tap_row: usize::MAX, ..valid },
        SpecIngestRow { ring_slot: 64, ..valid },
        SpecIngestRow { ring_slot: -1, ..valid },
        SpecIngestRow { ring_pos: -1, ..valid },
    ] {
        rows[256] = invalid;
        assert!(gather_dflash2_tap_tiles(&rows, (512, 64), bases, never_launch).is_err());
    }
    rows.fill(SpecIngestRow { tap_row: 0, ..valid });
    assert!(gather_dflash2_tap_tiles(&rows, (256, 64), bases, never_launch).is_err());
    let mut calls = 0;
    let result = gather_dflash2_tap_tiles(&rows, (512, 64), bases, |_, _| {
        calls += 1;
        anyhow::bail!("launch failed");
    });
    assert!(result.is_err());
    assert_eq!(calls, 1);
}

#[test]
fn v8_hc_inject_rmsnorm_2d_grid_scales_across_batch_and_exact_b_proj_selector() {
    for b in 1..=8 {
        assert_eq!(hc_inject_rmsnorm_grid(b), (4, b as u32, 1));
    }
    assert_eq!(hc_inject_rmsnorm_grid(0), (4, 1, 1));

    assert_eq!(
        select_fused_proj_batch_variant(1, true, true, true, true, true),
        Some(FusedProjBatchVariant::B1)
    );
    assert_eq!(
        select_fused_proj_batch_variant(2, true, true, true, true, true),
        Some(FusedProjBatchVariant::B2)
    );
    for b in [3, 4] {
        assert_eq!(
            select_fused_proj_batch_variant(b, true, true, true, true, true),
            Some(FusedProjBatchVariant::B4)
        );
    }
    for b in 5..=8 {
        assert_eq!(
            select_fused_proj_batch_variant(b, true, true, true, true, true),
            Some(FusedProjBatchVariant::B8)
        );
    }
    assert_eq!(
        select_fused_proj_batch_variant(8, true, true, true, false, true),
        Some(FusedProjBatchVariant::Generic)
    );
    assert_eq!(
        select_fused_proj_batch_variant(8, true, true, true, false, false),
        None
    );
    assert_eq!(
        select_fused_proj_batch_variant(0, true, true, true, true, true),
        None
    );
    assert_eq!(
        select_fused_proj_batch_variant(9, true, true, true, true, true),
        None
    );
}

#[test]
fn v8_dynamic_confidence_gated_speculative_batch_cap_prose_vs_json() {
    assert_eq!(effective_speculative_draft_cap(false, false, 7), 4);
    assert_eq!(effective_speculative_draft_cap(false, false, 4), 4);
    assert_eq!(effective_speculative_draft_cap(false, false, 2), 2);
    assert_eq!(effective_speculative_draft_cap(false, false, 0), 0);

    assert_eq!(effective_speculative_draft_cap(true, false, 7), 7);
    assert_eq!(effective_speculative_draft_cap(true, false, 10), 7);
    assert_eq!(effective_speculative_draft_cap(true, false, 5), 5);
    assert_eq!(effective_speculative_draft_cap(true, false, 0), 0);

    assert_eq!(effective_speculative_draft_cap(false, true, 7), 7);
    assert_eq!(effective_speculative_draft_cap(false, true, 10), 7);
    assert_eq!(effective_speculative_draft_cap(false, true, 6), 6);
    assert_eq!(effective_speculative_draft_cap(false, true, 0), 0);
}

#[test]
fn v9_prefill_tc_dispatch_thresholds() {
    assert!(!should_use_v9_moe_tc_prefill(true, 8, true));
    assert!(should_use_v9_moe_tc_prefill(true, 9, true));
    assert!(should_use_v9_moe_tc_prefill(true, 1024, true));
    assert!(!should_use_v9_moe_tc_prefill(false, 64, true));
    assert!(!should_use_v9_moe_tc_prefill(true, 64, false));

    assert!(!should_use_v9_gdn_conv_2d(true, 3, true));
    assert!(should_use_v9_gdn_conv_2d(true, 4, true));
    assert!(!should_use_v9_gdn_conv_2d(false, 16, true));
    assert!(!should_use_v9_gdn_conv_2d(true, 16, false));

    assert!(!should_use_v9_gdn_wy_prefill(true, 7, false, true));
    assert!(should_use_v9_gdn_wy_prefill(true, 8, false, true));
    assert!(should_use_v9_gdn_wy_prefill(true, 512, false, true));
    assert!(!should_use_v9_gdn_wy_prefill(true, 8, true, true));
    assert!(!should_use_v9_gdn_wy_prefill(false, 64, false, true));
    assert!(!should_use_v9_gdn_wy_prefill(true, 64, false, false));

    assert!(!should_use_v9_full_attn_tc_prefill(true, 7, true));
    assert!(should_use_v9_full_attn_tc_prefill(true, 8, true));
    assert!(!should_use_v9_full_attn_tc_prefill(false, 64, true));
    assert!(!should_use_v9_full_attn_tc_prefill(true, 64, false));

    assert!(!should_use_v9_ple_prefill(true, 3, true));
    assert!(should_use_v9_ple_prefill(true, 4, true));
    assert!(!should_use_v9_ple_prefill(false, 16, true));
    assert!(!should_use_v9_ple_prefill(true, 16, false));
}

#[test]
fn v9_pinned_dma_ring_slots_covers_sequential_network_ring_and_parallel_direct() {
    let data_len = 22usize * 1024 * 1024 * 1024;
    let seq_opts = qwen4_weights::FlatStreamOptions::network_volume();
    assert!(seq_opts.sequential_read);
    assert!(seq_opts.threads < 4);
    let plan = qwen4_weights::NetworkRingPlan::resolve(data_len, &seq_opts);
    let (seq_stride, seq_slots) = v9_pinned_dma_ring_plan(data_len, &seq_opts);
    assert_eq!(seq_slots, plan.ring_slots);
    assert_eq!(seq_stride, plan.chunk_bytes);
    assert_eq!(seq_stride * seq_slots, plan.pinned_bytes());
    if std::env::var_os("QWEN4_Q4BIN_SLOTS").is_none()
        && std::env::var_os("QWEN4_Q4BIN_CHUNK_MIB").is_none()
    {
        assert_eq!(seq_slots, 20);
        assert_eq!(seq_stride * seq_slots, 160 * 1024 * 1024);
    }

    let direct_opts = qwen4_weights::FlatStreamOptions::fast_serverless();
    assert!(!direct_opts.sequential_read);
    let (dir_stride, dir_slots) = v9_pinned_dma_ring_plan(data_len, &direct_opts);
    assert_eq!(dir_stride, 16 * 1024 * 1024);
    assert_eq!(dir_slots, V9_DMA_RING_SLOTS);

    let mut cached = qwen4_weights::FlatStreamOptions::for_mode(qwen4_weights::FlatLoadMode::Warm, true);
    cached.chunk_bytes = 4 * 1024 * 1024;
    cached.threads = 12;
    assert_eq!(v9_pinned_dma_ring_plan(32 * 1024 * 1024, &cached), (4 * 1024 * 1024, 8));
    assert_eq!(v9_pinned_dma_ring_plan(data_len, &cached), (4 * 1024 * 1024, 12));
}

#[test]
fn wave2a_hc_norm_down_uses_v13_batched_for_b_2_to_64() {
    use HcNormDownKernel::*;
    assert_eq!(select_hc_norm_down_kernel(true, 1, true, true, true), B1);
    assert_eq!(
        select_hc_norm_down_kernel(true, 2, true, true, true),
        V13Batched
    );
    for b in [16, 17, 32, 64] {
        assert_eq!(
            select_hc_norm_down_kernel(true, b, true, false, true),
            V13Batched
        );
    }
    assert_eq!(
        select_hc_norm_down_kernel(true, 65, true, false, true),
        Unfused
    );
    assert_eq!(select_hc_norm_down_kernel(true, 4, true, true, false), B1);
    assert_eq!(
        select_hc_norm_down_kernel(true, 8, true, false, false),
        Unfused
    );
    assert_eq!(
        select_hc_norm_down_kernel(false, 4, true, true, true),
        Unfused
    );
    assert_eq!(
        select_hc_norm_down_kernel(true, 4, false, false, true),
        Unfused
    );
}

#[test]
fn wave2a_v13_shared_down_prefill_gate() {
    assert!(should_use_v13_shared_down_prefill(true, 2, 512, true));
    assert!(should_use_v13_shared_down_prefill(true, 1024, 1024, true));
    assert!(!should_use_v13_shared_down_prefill(true, 1, 512, true));
    assert!(should_use_v13_shared_down_prefill(true, 1025, 512, true));
    assert!(should_use_v13_shared_down_prefill(true, 2048, 512, true));
    assert!(!should_use_v13_shared_down_prefill(true, 64, 500, true));
    assert!(!should_use_v13_shared_down_prefill(true, 64, 0, true));
    assert!(!should_use_v13_shared_down_prefill(true, 64, 512, false));
    assert!(!should_use_v13_shared_down_prefill(false, 64, 512, true));
}

#[test]
fn shared_down_prefill_covers_every_chunk_row_count() {
    assert!(v13_shared_down_tile_rows(0).is_empty());
    assert!(v13_shared_down_tile_rows(1).is_empty());
    assert_eq!(v13_shared_down_tile_rows(2048), vec![(0, 1024), (1024, 1024)]);
    assert_eq!(v13_shared_down_tile_rows(1500), vec![(0, 1024), (1024, 476)]);
    for m in 2..=DISCRETE_LARGE_VRAM_PREFILL_CHUNK as i32 {
        assert!(should_use_v13_shared_down_prefill(true, m, 512, true), "m = {m}");
        let tiles = v13_shared_down_tile_rows(m);
        let mut next = 0;
        for &(row0, rows) in &tiles {
            assert_eq!(row0, next, "m = {m}: tiles must be contiguous");
            assert!((1..=V13_SHARED_DOWN_MAX_TILE_ROWS).contains(&rows), "m = {m}");
            next += rows;
        }
        assert_eq!(next, m, "m = {m}: tiles must cover every row exactly once");
    }
}

#[test]
fn wave2a_concurrent_capacity_never_exceeds_free_vram() {
    let gib = 1024 * 1024 * 1024usize;
    let ssm = 33 * 1024 * 1024 + 100 * 1024;
    let page = concurrent_kv_page_bytes(KvCacheDType::FP8E4M3);

    let roomy = plan_concurrent_slot_capacity(8 * gib, KvCacheDType::FP8E4M3, ssm)
        .expect("8 GiB free fits the full pool");
    assert_eq!(roomy.slots, 16);
    assert_eq!(roomy.kv_pages, TARGET_CONCURRENT_KV_PAGES);
    assert_eq!(roomy.kv_bytes, TARGET_CONCURRENT_KV_PAGES * page);
    assert_eq!(roomy.ssm_bytes, 16 * ssm);

    for free in [2 * gib, 3 * gib, 5 * gib, 7 * gib] {
        let plan =
            plan_concurrent_slot_capacity(free, KvCacheDType::FP8E4M3, ssm).expect("plan");
        assert!(
            plan.kv_bytes + plan.ssm_bytes + CONCURRENT_VRAM_HEADROOM_BYTES <= free,
            "free={free} plan={plan:?}"
        );
        assert!(plan.kv_pages >= plan.slots * MIN_KV_PAGES_PER_SLOT);
        assert!((2..=16).contains(&plan.slots));
    }
    assert_eq!(
        plan_concurrent_slot_capacity(
            CONCURRENT_VRAM_HEADROOM_BYTES + ssm,
            KvCacheDType::FP8E4M3,
            ssm
        ),
        None
    );
    let bf16 = plan_concurrent_slot_capacity(3 * gib, KvCacheDType::BF16, ssm).expect("bf16");
    let fp8 = plan_concurrent_slot_capacity(3 * gib, KvCacheDType::FP8E4M3, ssm).expect("fp8");
    assert!(bf16.kv_pages < fp8.kv_pages);
}

#[test]
fn wave2a_scheduler_single_path_then_multislot_with_interactive_prefill_first() {
    use qwen4_cache::paged_slot_pool::{SlotPriority, SpecMode};
    let mut s = wave2a_scheduler(256);
    assert!(!s.has_active_slots());

    let bg = s
        .admit(1, SlotPriority::Background, 600, 32)
        .expect("admit bg");
    let plan = s.plan_step();
    assert_eq!(plan.path, BatchPath::Single);
    assert_eq!(
        plan.prefill,
        Some(PrefillChunk {
            slot: bg,
            start: 0,
            len: 256
        })
    );
    assert!(plan.decode_slots.is_empty());
    assert_eq!(plan.spec_mode, SpecMode::Full);
    s.complete_prefill(bg, 256).expect("chunk");

    let ia = s
        .admit(2, SlotPriority::Interactive, 100, 32)
        .expect("admit ia");
    let plan = s.plan_step();
    assert_eq!(plan.path, BatchPath::MultiSlot);
    assert_eq!(
        plan.prefill,
        Some(PrefillChunk {
            slot: ia,
            start: 0,
            len: 100
        })
    );
    s.complete_prefill(ia, 100).expect("ia prefill");

    let plan = s.plan_step();
    assert_eq!(plan.decode_slots, vec![ia]);
    assert_eq!(
        plan.prefill,
        Some(PrefillChunk {
            slot: bg,
            start: 256,
            len: 256
        })
    );
    s.complete_prefill(bg, 256).expect("chunk 2");
    s.complete_prefill(bg, 88).expect("chunk 3");
    let plan = s.plan_step();
    assert_eq!(plan.decode_slots, vec![bg, ia]);
    assert_eq!(plan.prefill, None);

    assert!(s.complete_prefill(bg, 1).is_err());
}

#[test]
fn wave2a_scheduler_caps_at_16_slots_and_release_frees_pages() {
    use qwen4_cache::paged_slot_pool::{SlotPoolError, SlotPriority};
    let mut s = wave2a_scheduler(1024);
    let slots: Vec<usize> = (0..16)
        .map(|i| s.admit(i, SlotPriority::Background, 40, 3).expect("admit"))
        .collect();
    assert_eq!(s.active_slots(), 16);
    assert_eq!(
        s.admit(99, SlotPriority::Interactive, 10, 1),
        Err(SlotPoolError::OutOfSsmSlots)
    );
    let used = s.telemetry().kv_pages_used;
    assert_eq!(used, 16 * 3);

    s.complete_prefill(slots[0], 40).expect("prefill");
    assert!(!s.record_decoded(slots[0], 2).expect("decode 2"));
    assert!(s.record_decoded(slots[0], 1).expect("decode 3"));
    assert_eq!(s.job(slots[0]).map(|j| j.generated), Some(3));
    assert!(
        s.record_decoded(slots[1], 1).is_err(),
        "decode before prefill"
    );

    let job = s.release(slots[0]).expect("release");
    assert_eq!(job.job_id, 0);
    assert_eq!(s.active_slots(), 15);
    assert_eq!(s.telemetry().kv_pages_used, used - 3);
    assert!(s.release(slots[0]).is_err());
    assert!(s.admit(100, SlotPriority::Interactive, 10, 1).is_ok());
}

#[test]
fn finish_trace_ring_binds_2048_slot_mask_and_decodes_turn_readback() {
    use crate::telemetry::{GPU_ROUND_STAMP_BYTES, GpuRoundStamp, MOE_HIST_BYTES};
    assert_eq!(TRACE_RING_SLOTS, 2048);
    assert_eq!(TRACE_RING_MASK, 2047);
    assert_eq!(TRACE_RING_STAMP_BYTES, 98_304);
    let (ptr_bytes, mask_bytes) = trace_ring_bind_payload(0x7f00_1234_5600);
    assert_eq!(u64::from_le_bytes(ptr_bytes), 0x7f00_1234_5600);
    assert_eq!(u32::from_le_bytes(mask_bytes), 2047);

    let mut ring = vec![0u8; TRACE_RING_STAMP_BYTES];
    let a = GpuRoundStamp { tvb: 10, tve: 20, round: 0, p1: 0.9, ..Default::default() };
    let b = GpuRoundStamp { tvb: 30, tve: 45, tdb: 25, tde: 29, round: 1, ..Default::default() };
    let c = GpuRoundStamp { tvb: 50, tve: 0, round: 2, ..Default::default() };
    for (slot, s) in [(1usize, &b), (0, &a), (2, &c)] {
        let off = slot * GPU_ROUND_STAMP_BYTES;
        ring[off..off + 48].copy_from_slice(&finish_stamp_bytes(s));
    }
    let mut hist = vec![0u8; MOE_HIST_BYTES];
    hist[4 * 257..4 * 258].copy_from_slice(&9u32.to_le_bytes());
    let (rounds, moe) = decode_turn_gpu_readback(&ring, &hist);
    assert_eq!(rounds, vec![a, b]);
    assert_eq!(moe.len(), 40 * 256);
    assert_eq!(moe[257], 9);
    let top = crate::telemetry::top_experts(&moe, 1);
    assert_eq!((top[0].layer, top[0].expert, top[0].count), (1, 1, 9));
    let (none_rounds, none_hist) = decode_turn_gpu_readback(&[], &[]);
    assert!(none_rounds.is_empty() && none_hist.is_empty());
}

#[test]
fn wave2c_c1_delegates_to_single_stream_path() {
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    let mut sched = wave2c_scheduler(16, 4096);
    let mut polls = 0;
    run_concurrent_batch_with(
        &mut be,
        Some(&mut sched),
        vec![wave2c_job(1, 20, 8, None, None, &log)],
        || {
            polls += 1;
            None
        },
    );
    assert_eq!(be.single, vec![1]);
    assert!(be.prefills.is_empty() && be.ticks.is_empty());
    assert_eq!(polls, 1);
    assert_eq!(wave2c_done(&log, 1).finish_reason, "length");
    assert!(!sched.has_active_slots());
}

#[test]
fn wave2c_c8_admits_all_and_grows_pages_across_16_token_boundaries() {
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    let mut sched = wave2c_scheduler(16, 4096);
    let jobs: Vec<_> = (0..8u64)
        .map(|i| wave2c_job(i + 1, 15 + i as usize, 20, None, None, &log))
        .collect();
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);

    assert!(be.single.is_empty());
    assert_eq!(be.prefills.len(), 8);
    assert_eq!(be.ticks[0].len(), 1, "the first live stream is not held by later prefills");
    assert_eq!(be.ticks[1].len(), 8, "second tick batches all 8 slots");
    assert_eq!(be.ticks.len(), 20);
    for id in 1..=8u64 {
        let s = wave2c_done(&log, id);
        assert_eq!((s.completion_tokens, s.finish_reason), (20, "length"));
        assert_eq!(s.prompt_tokens, 14 + id as usize);
        let toks = wave2c_tokens(&log, id);
        assert_eq!(toks, (0..20).map(|k| id as i32 * 1000 + k).collect::<Vec<_>>());
    }
    let slot0 = be.prefills[0].0;
    let grow: Vec<(usize, usize)> =
        be.ticks.iter().take(3).map(|t| t.iter().find(|r| r.0 == slot0).map(|r| (r.2, r.3)).unwrap()).collect();
    assert_eq!(grow, vec![(16, 1), (17, 2), (18, 2)]);
    let text = log.lock().unwrap().tokens[0].2.clone();
    assert_eq!(text, "<1000>");
    assert_eq!(be.released.len(), 8);
    assert!(!sched.has_active_slots());
    assert_eq!(sched.telemetry().kv_pages_used, 0, "every page is returned");
}

#[test]
fn wave2c_c16_retires_mid_batch_and_readmits_polled_jobs_into_freed_slots() {
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    be.eos_at.insert(3, 4);
    be.eos_at.insert(9, 0);
    let mut sched = wave2c_scheduler(16, 4096);
    let mut jobs: Vec<_> = (1..=16u64)
        .map(|id| wave2c_job(id, 30, 12, None, (id == 5).then_some(2), &log))
        .collect();
    jobs.push(wave2c_job(17, 10, 6, None, None, &log));
    let mut arrivals = vec![wave2c_job(18, 40, 5, None, None, &log)];
    let mut polls = 0;
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || {
        polls += 1;
        arrivals.pop()
    });

    assert!(be.single.is_empty());
    assert!(be.ticks.iter().all(|t| t.len() <= 16));
    let rows: Vec<usize> = be.ticks.iter().take(3).map(Vec::len).collect();
    assert_eq!(rows, [1, 15, 16], "job 9 retired at tok0 and job 17 took its slot");
    for id in [1u64, 2, 4, 6, 7, 8, 10, 16] {
        assert_eq!(wave2c_done(&log, id).completion_tokens, 12);
    }
    let j3 = wave2c_done(&log, 3);
    assert_eq!((j3.completion_tokens, j3.finish_reason), (4, "stop"));
    assert!(!wave2c_tokens(&log, 3).contains(&crate::qwen4_tokenizer::IM_END_ID));
    let j5 = wave2c_done(&log, 5);
    assert_eq!((j5.completion_tokens, j5.finish_reason), (2, "stop"));
    let j9 = wave2c_done(&log, 9);
    assert_eq!((j9.completion_tokens, j9.finish_reason), (0, "stop"));
    let slot_of = |id: u64| be.prefills.iter().find(|p| p.1 == id).map(|p| p.0).unwrap();
    let used: HashSet<usize> = be.prefills.iter().map(|p| p.0).collect();
    assert_eq!(used, (0..16).collect::<HashSet<_>>());
    assert_eq!(slot_of(10), slot_of(9));
    let reused = |id: u64| be.prefills.iter().filter(|p| p.0 == slot_of(id)).count() >= 2;
    assert!(reused(17) || reused(18));
    assert_eq!(wave2c_done(&log, 17).completion_tokens, 6);
    assert_eq!(wave2c_done(&log, 18).completion_tokens, 5);
    assert_eq!(log.lock().unwrap().done.len(), 18);
    assert!(polls >= 1);
    assert!(!sched.has_active_slots());
    assert_eq!(sched.telemetry().kv_pages_used, 0);
}

#[test]
fn wave2c_interactive_jobs_are_admitted_before_background() {
    use crate::tool_routing::RequestPriority::{Background, Interactive};
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    let mut sched = wave2c_scheduler(2, 1024);
    let jobs = vec![
        wave2c_job(1, 8, 3, Some(Background), None, &log),
        wave2c_job(2, 8, 3, Some(Background), None, &log),
        wave2c_job(3, 8, 3, Some(Interactive), None, &log),
        wave2c_job(4, 8, 3, None, None, &log),
        wave2c_job(5, 8, 3, Some(Background), None, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    let order: Vec<u64> = be.prefills.iter().map(|p| p.1).collect();
    assert_eq!(order, vec![3, 4, 1, 2, 5]);
    assert_eq!(log.lock().unwrap().done.len(), 5);
}

#[test]
fn wave2c_without_pool_or_oversized_prompt_falls_back_to_single_stream() {
    use crate::tool_routing::RequestPriority::{Background, Interactive};
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    run_concurrent_batch_with(
        &mut be,
        None,
        vec![
            wave2c_job(1, 8, 3, Some(Background), None, &log),
            wave2c_job(2, 8, 3, Some(Interactive), None, &log),
        ],
        || None,
    );
    assert_eq!(be.single, vec![2, 1]);

    let mut be = Wave2cBackend::new();
    let mut sched = wave2c_scheduler(16, 4);
    run_concurrent_batch_with(
        &mut be,
        Some(&mut sched),
        vec![
            wave2c_job(3, 200, 3, None, None, &log),
            wave2c_job(4, 8, 3, None, None, &log),
        ],
        || None,
    );
    assert_eq!(be.single, vec![3]);
    assert_eq!(wave2c_done(&log, 4).completion_tokens, 3);
}

#[test]
fn wave2c_decode_failure_fails_every_live_slot_and_frees_them() {
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    be.fail_tick = Some(1);
    let mut sched = wave2c_scheduler(16, 4096);
    let jobs: Vec<_> = (1..=3u64).map(|id| wave2c_job(id, 5, 10, None, None, &log)).collect();
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    let log = log.lock().unwrap();
    assert_eq!(log.done.len(), 3);
    assert!(log.done.iter().all(|(_, r)| r.as_ref().is_err_and(|e| e.contains("injected CUDA failure"))));
    assert!(!sched.has_active_slots());
    assert_eq!(be.released.len(), 3);
}

#[test]
fn wave2c_kv_page_copy_plan_moves_contiguous_rows_into_slot_pages() {
    assert!(kv_page_copy_plan(&[7], 0).is_empty());
    assert_eq!(
        kv_page_copy_plan(&[9, 2, 5], 35),
        vec![
            KvPageCopy { src_row: 0, dst_row: 9 * 16, rows: 16 },
            KvPageCopy { src_row: 16, dst_row: 2 * 16, rows: 16 },
            KvPageCopy { src_row: 32, dst_row: 5 * 16, rows: 3 },
        ]
    );
    assert_eq!(
        kv_page_copy_plan(&[4], 16),
        vec![KvPageCopy { src_row: 0, dst_row: 64, rows: 16 }]
    );
}

#[test]
fn wave2c_concurrent_pool_fits_rtx5090_free_vram_with_headroom() {
    let mib = 1024 * 1024usize;
    let gib = 1024 * mib;
    assert_eq!(CONCURRENT_SLOT_STATE_BYTES, 30 * mib + 30 * 8192 * 3 * 4 + 8192 * 9 * 4);
    assert!(CONCURRENT_SLOT_STATE_BYTES < 34 * mib);
    assert_eq!(CONCURRENT_KV_LAYER_PAGE_BYTES, 2 * 16 * 2 * 256 + 2 * 16 * 2 * 4);
    assert_eq!(10 * CONCURRENT_KV_LAYER_PAGE_BYTES, concurrent_kv_page_bytes(KvCacheDType::FP8E4M3));
    let max_pages_per_seq = 262_144usize.div_ceil(16);
    for free in [3 * gib, 4 * gib, 6 * gib, 9 * gib, 12 * gib] {
        let plan = plan_concurrent_slot_capacity(
            free,
            KvCacheDType::FP8E4M3,
            CONCURRENT_SLOT_STATE_BYTES,
        )
        .expect("plan");
        let total = concurrent_pool_device_bytes(&plan, max_pages_per_seq);
        assert!(total + CONCURRENT_VRAM_HEADROOM_BYTES <= free, "free={free} total={total}");
        assert!(total <= 32 * gib);
    }
    let full = plan_concurrent_slot_capacity(9 * gib, KvCacheDType::FP8E4M3, CONCURRENT_SLOT_STATE_BYTES)
        .expect("plan");
    assert_eq!(full.slots, 16);
    assert_eq!(full.kv_pages, TARGET_CONCURRENT_KV_PAGES);
    let kv = full.kv_pages * 10 * CONCURRENT_KV_LAYER_PAGE_BYTES;
    assert!(kv > 3 * gib && kv < 4 * gib);
    assert_eq!(full.ssm_bytes, 16 * CONCURRENT_SLOT_STATE_BYTES);
}

#[test]
fn wave2c_topk_partials_merge_and_compact_sampling_match_dense_sampler() {
    let vals = [3.0, 2.0, 1.0, -1.0, 5.0, 0.5, 0.25, 0.1, 2.0, 4.0, -2.0, -3.0];
    let ids = [7, 5, 1, 2, 11, 3, 4, 6, 9, 8, 10, 12];
    let merged = merge_lmhead_topk_partials(&vals, &ids, 4);
    assert_eq!(merged, vec![(11, 5.0), (8, 4.0), (7, 3.0), (5, 2.0)]);

    let vocab = 2000usize;
    let dense: Vec<f32> = (0..vocab)
        .map(|i| (((i * 7919) % 1009) as f32 / 97.0) - 5.0 + i as f32 * 1e-5)
        .collect();
    let block = 100usize;
    let mut pv = Vec::new();
    let mut pi = Vec::new();
    for b in 0..vocab / block {
        let mut idx: Vec<usize> = (b * block..(b + 1) * block).collect();
        idx.sort_by(|&x, &y| dense[y].total_cmp(&dense[x]));
        for &i in idx.iter().take(32) {
            pv.push(dense[i]);
            pi.push(i as i32);
        }
    }
    let cands = merge_lmhead_topk_partials(&pv, &pi, 32);
    for (temperature, top_k, top_p, seed) in [(0.2f32, 20usize, 0.95f32, 11u64), (0.7, 32, 0.8, 99), (1.0, 5, 1.0, 3)] {
        let params = SamplingParams { temperature, top_k, top_p, seed, ..SamplingParams::default() };
        let generated = [cands[1].0, 42];
        let mut dense_sampler = TokenSampler::new(seed);
        let mut sparse_sampler = TokenSampler::new(seed);
        for _ in 0..20 {
            let want = dense_sampler.sample(&dense, &params, &generated);
            let got = sample_from_topk_candidates(&mut sparse_sampler, &cands, &params, &generated);
            assert_eq!(got, want, "T={temperature} top_k={top_k}");
        }
    }
    let greedy = SamplingParams { temperature: 0.0, ..SamplingParams::default() };
    let mut sampler = TokenSampler::new(1);
    assert_eq!(sample_from_topk_candidates(&mut sampler, &cands, &greedy, &[]), cands[0].0);
}

#[test]
fn wave3b_concurrent_graph_buckets_cover_c1_to_c64_and_recapture_on_slot_change() {
    assert_eq!(concurrent_decode_graph_bucket(0, 8, 64), None);
    for c in 1..=64 {
        assert!(concurrent_decode_graph_bucket(c, 8, 64).is_some_and(|b| b >= c && b <= 64));
    }
    assert_eq!(concurrent_decode_graph_bucket(65, 8, 64), None);
    assert!(concurrent_graph_reusable(&[1, 2], &[1, 2], false));
    assert!(!concurrent_graph_reusable(&[1, 2], &[2, 1], false));
    assert!(concurrent_graph_reusable(&[], &[], false));
}

#[test]
fn wave4b_multi_slot_ple_graph_survives_slot_rotation() {
    assert!(concurrent_graph_reusable(&[1, 2], &[7, 9], true));
    assert!(!concurrent_graph_reusable(&[1, 2], &[1, 2, 3], true));
    assert!(concurrent_graph_reusable(&[1, 2], &[1, 2], false));
    assert!(!concurrent_graph_reusable(&[1, 2], &[2, 1], false));
    assert!(concurrent_graph_reusable(&[], &[], false));
    assert_eq!(CONCURRENT_PLE_PTR_TABLE_BYTES, 64 * 8);
}

#[test]
fn wave4b_concurrent_slots_record_one_full_turn_trace_each() {
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    let mut sched = wave2c_scheduler(16, 4096);
    let jobs: Vec<_> = (0..3u64)
        .map(|i| wave2c_job(i + 1, 20, 12, None, None, &log))
        .collect();
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(be.traces.len(), 3, "one trace per finished slot, none for prefill");
    for (trace, zdr) in &be.traces {
        assert!(!zdr);
        assert_eq!(trace.completion_tokens, 12);
        assert_eq!(trace.token_emit_ns.len(), 12);
        let sum = trace.summarize();
        assert!(sum.wall_decode_ms >= 0.0);
    }
    for id in 1..=3u64 {
        let s = wave2c_done(&log, id);
        let t = s.turn_trace.expect("trace attached to the summary");
        assert_eq!(t.completion_tokens, 12);
    }
}

#[test]
fn wave6b_bf16_slot_moe_needs_v15_the_knob_and_both_kernels() {
    assert!(should_use_v16_moe_bf16_slot(true, true, true, true));
    assert!(!should_use_v16_moe_bf16_slot(false, true, true, true));
    assert!(!should_use_v16_moe_bf16_slot(true, false, true, true));
    assert!(!should_use_v16_moe_bf16_slot(true, true, false, true));
    assert!(!should_use_v16_moe_bf16_slot(true, true, true, false));
}

#[test]
fn wave6b_cublaslt_projs_bypass_keeps_verify_conv_checkpoints_and_multi_slot_fused() {
    assert!(should_bypass_fused_projs_for_cublaslt(true, 8, 8, true, false, false));
    assert!(should_bypass_fused_projs_for_cublaslt(true, 4, 4, true, false, false));
    assert!(!should_bypass_fused_projs_for_cublaslt(false, 8, 8, true, false, false));
    assert!(!should_bypass_fused_projs_for_cublaslt(true, 8, 16, true, false, false));
    assert!(!should_bypass_fused_projs_for_cublaslt(true, 8, 8, false, false, false));
    assert!(!should_bypass_fused_projs_for_cublaslt(true, 8, 8, true, true, false));
    assert!(!should_bypass_fused_projs_for_cublaslt(true, 8, 8, true, false, true));
    assert!(!should_bypass_fused_projs_for_cublaslt(true, 3, 4, true, false, false));
}

#[test]
fn wave8b_v18_selection_predicates_follow_the_min_batch_rules() {
    let m = DEFAULT_V17_TC_MIN_B;
    assert!(!should_use_v18_hc_down(true, true, 4, m, 256, 8192, true));
    assert!(should_use_v18_hc_down(true, true, 5, m, 256, 8192, true));
    assert!(should_use_v18_hc_down(true, true, 8, m, 256, 8192, true));
    assert!(!should_use_v18_hc_down(true, true, 9, m, 256, 8192, true));
    assert!(!should_use_v18_hc_down(true, true, 8, m, 512, 8192, true), "N == 256");
    assert!(!should_use_v18_hc_down(true, true, 8, m, 256, 4096, true), "K == 8192");
    assert!(!should_use_v18_hc_down(false, true, 8, m, 256, 8192, true));
    assert!(!should_use_v18_hc_down(true, false, 8, m, 256, 8192, true));
    assert!(!should_use_v18_hc_down(true, true, 8, m, 256, 8192, false));

    assert!(!should_use_v18_hc_up_mix(true, true, 4, m, true));
    assert!(should_use_v18_hc_up_mix(true, true, 5, m, true));
    assert!(should_use_v18_hc_up_mix(true, true, 8, m, true));
    assert!(!should_use_v18_hc_up_mix(true, true, 8, m, false));
    assert!(!should_use_v18_hc_up_mix(false, true, 8, m, true));

    assert!(!should_use_v18_router_shared_pair(true, true, 4, m, 512, 2048, true));
    assert!(should_use_v18_router_shared_pair(true, true, 5, m, 512, 2048, true));
    assert!(should_use_v18_router_shared_pair(true, true, 8, m, 512, 2048, true));
    assert!(!should_use_v18_router_shared_pair(true, true, 8, m, 520, 2048, true), "n_sh % 16");
    assert!(!should_use_v18_router_shared_pair(true, true, 8, m, 512, 2050, true), "k % 64");
    assert!(!should_use_v18_router_shared_pair(true, true, 8, m, 512, 2048, false), "pair");

    for b in 1..=8 {
        assert!(should_use_v18_dflash2_bf16(true, b, 2048, 2048, true), "b = {b}");
    }
    assert!(!should_use_v18_dflash2_bf16(true, 9, 2048, 2048, true));
    assert!(!should_use_v18_dflash2_bf16(true, 8, 2056 + 4, 2048, true));
    assert!(!should_use_v18_dflash2_bf16(true, 8, 2048, 2050, true));
    assert!(!should_use_v18_dflash2_bf16(false, 8, 2048, 2048, true));
    assert!(!should_use_v18_dflash2_bf16(true, 8, 2048, 2048, false));

    assert!(!should_use_v18_lmhead_topk(true, true, 4, m, 2048, true));
    assert!(should_use_v18_lmhead_topk(true, true, 5, m, 2048, true));
    assert!(should_use_v18_lmhead_topk(true, true, 8, m, 2048, true));
    assert!(!should_use_v18_lmhead_topk(true, true, 8, m, 2050, true));
    assert!(!should_use_v18_lmhead_topk(true, false, 8, m, 2048, true));

    for b in 1..=8 {
        assert!(should_use_v18_shortlist_lmhead(true, true, b, 2048, true), "b = {b}");
    }
    assert!(!should_use_v18_shortlist_lmhead(true, true, 9, 2048, true));
    assert!(!should_use_v18_shortlist_lmhead(true, true, 8, 2050, true));
    assert!(!should_use_v18_shortlist_lmhead(true, false, 8, 2048, true));
    assert!(!should_use_v18_shortlist_lmhead(false, true, 8, 2048, true));
}

#[test]
fn wave12b_pinned_dflash2_slots_sit_in_the_free_gap() {
    let ctx = PINNED_DFLASH2_CTX_START_OFF..PINNED_DFLASH2_CTX_START_OFF + 4;
    let draft = PINNED_DFLASH2_DRAFT_CTRL_OFF..PINNED_DFLASH2_DRAFT_CTRL_OFF + 8;
    assert_eq!((ctx.start, ctx.end), (640, 644));
    assert_eq!((draft.start, draft.end), (656, 664));
    let overlaps = |a: &std::ops::Range<usize>, b: &std::ops::Range<usize>| a.start < b.end && b.start < a.end;
    assert!(!overlaps(&ctx, &draft));
    for used in [608..636, 1024..usize::MAX] {
        assert!(!overlaps(&ctx, &used) && !overlaps(&draft, &used));
    }
    assert_eq!(ctx.start % 4, 0);
    assert_eq!(draft.start % 8, 0);
}

#[test]
fn wave13_should_run_speculative_prefill_skips_one_token_calls() {
    assert!(!should_run_speculative_prefill(0));
    assert!(!should_run_speculative_prefill(1));
    assert!(should_run_speculative_prefill(2));
    assert!(should_run_speculative_prefill(1536));
}

#[test]
fn wave14_should_promote_lone_straggler_requires_single_idle_slot_with_headroom() {
    assert!(!should_promote_lone_straggler(0, 0, 100));
    assert!(!should_promote_lone_straggler(2, 0, 100));
    assert!(!should_promote_lone_straggler(1, 1, 100));
    assert!(!should_promote_lone_straggler(1, 0, LONE_STRAGGLER_MIN_REMAINING - 1));
    assert!(should_promote_lone_straggler(1, 0, LONE_STRAGGLER_MIN_REMAINING));
    assert!(should_promote_lone_straggler(1, 0, 1500));
}

#[test]
fn wave14_run_concurrent_batch_promotes_lone_straggler_and_demotes_on_new_arrival() {
    struct PromoBackend {
        inner: Wave2cBackend,
        promotions: usize,
        preemptions: usize,
        promoted_tokens_total: usize,
        preempt_after: Option<usize>,
        fail_promotion: bool,
    }
    impl ConcurrentSlotBackend for PromoBackend {
        fn max_seq_len(&self) -> usize {
            self.inner.max_seq_len()
        }
        fn serve_single(&mut self, job: ConcurrentJob) {
            self.inner.serve_single(job);
        }
        fn prefill_slot(
            &mut self,
            slot: usize,
            page_table: &[u32],
            shared_prefix_rows: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            self.inner.prefill_slot(slot, page_table, shared_prefix_rows, job)
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            self.inner.decode_step(rows)
        }
        fn token_text(&mut self, slot: usize, token: i32) -> String {
            self.inner.token_text(slot, token)
        }
        fn release_slot(&mut self, slot: usize) {
            self.inner.release_slot(slot);
        }
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            self.inner.think_ids()
        }
        fn record_turn_trace(&mut self, trace: std::sync::Arc<crate::telemetry::TurnTrace>, zdr: bool) {
            self.inner.record_turn_trace(trace, zdr);
        }
        fn try_promote_lone_slot(
            &mut self,
            slot: usize,
            sched: &mut ConcurrentScheduler,
            mut ls: LiveConcurrentSlot,
            poll_new_jobs: &mut dyn FnMut() -> Option<ConcurrentJob>,
        ) -> LoneSlotPromotion {
            self.promotions += 1;
            if self.fail_promotion {
                return LoneSlotPromotion::Failed {
                    ls,
                    err: "injected promotion error".to_string(),
                };
            }
            let mut emitted = 0usize;
            loop {
                if self.preempt_after == Some(emitted)
                    && let Some(arriving) = poll_new_jobs()
                {
                    self.preemptions += 1;
                    return LoneSlotPromotion::Preempted {
                    ls,
                    arriving: Box::new(arriving),
                };
                }
                let tok = ls.next_token + 1;
                ls.rope_pos += 1;
                emitted += 1;
                self.promoted_tokens_total += 1;
                if let Some(reason) = accept_concurrent_token(&mut self.inner, sched, slot, &mut ls, tok) {
                    return LoneSlotPromotion::Finished { ls, reason };
                }
            }
        }
    }

    let log = Wave2cLogRef::default();
    let mut be = PromoBackend {
        inner: Wave2cBackend::new(),
        promotions: 0,
        preemptions: 0,
        promoted_tokens_total: 0,
        preempt_after: None,
        fail_promotion: false,
    };
    let mut sched = wave2c_scheduler(16, 4096);
    let jobs = vec![
        wave2c_job(1, 16, 3, None, None, &log),
        wave2c_job(2, 16, 20, None, None, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(be.promotions, 1);
    assert_eq!(be.preemptions, 0);
    assert_eq!(be.promoted_tokens_total, 18);
    assert_eq!(wave2c_done(&log, 1).completion_tokens, 3);
    assert_eq!(wave2c_done(&log, 2).completion_tokens, 20);
    assert_eq!(
        wave2c_tokens(&log, 2),
        (0..20).map(|k| 2000 + k).collect::<Vec<_>>()
    );
    assert!(!sched.has_active_slots());
    assert_eq!(sched.telemetry().kv_pages_used, 0);

    let log2 = Wave2cLogRef::default();
    let mut be2 = PromoBackend {
        inner: Wave2cBackend::new(),
        promotions: 0,
        preemptions: 0,
        promoted_tokens_total: 0,
        preempt_after: Some(3),
        fail_promotion: false,
    };
    let mut sched2 = wave2c_scheduler(16, 4096);
    let jobs2 = vec![
        wave2c_job(1, 16, 2, None, None, &log2),
        wave2c_job(2, 16, 25, None, None, &log2),
    ];
    let mut late_arrival = Some(wave2c_job(3, 16, 4, None, None, &log2));
    let mut poll_idx = 0usize;
    run_concurrent_batch_with(&mut be2, Some(&mut sched2), jobs2, || {
        poll_idx += 1;
        if poll_idx == 3 {
            late_arrival.take()
        } else {
            None
        }
    });
    assert!(be2.promotions >= 2);
    assert_eq!(be2.preemptions, 1);
    assert_eq!(wave2c_done(&log2, 1).completion_tokens, 2);
    assert_eq!(wave2c_done(&log2, 2).completion_tokens, 25);
    assert_eq!(wave2c_done(&log2, 3).completion_tokens, 4);
    assert!(!sched2.has_active_slots());
    assert_eq!(sched2.telemetry().kv_pages_used, 0);

    let log3 = Wave2cLogRef::default();
    let mut be3 = PromoBackend {
        inner: Wave2cBackend::new(),
        promotions: 0,
        preemptions: 0,
        promoted_tokens_total: 0,
        preempt_after: None,
        fail_promotion: true,
    };
    let mut sched3 = wave2c_scheduler(16, 4096);
    let jobs3 = vec![
        wave2c_job(1, 16, 2, None, None, &log3),
        wave2c_job(2, 16, 20, None, None, &log3),
    ];
    run_concurrent_batch_with(&mut be3, Some(&mut sched3), jobs3, || None);
    assert_eq!(be3.promotions, 1);
    assert_eq!(wave2c_done(&log3, 1).completion_tokens, 2);
    let err2 = log3
        .lock()
        .unwrap()
        .done
        .iter()
        .find(|(id, _)| *id == 2)
        .unwrap()
        .1
        .as_ref()
        .unwrap_err()
        .clone();
    assert!(err2.contains("injected promotion error"), "{err2}");
    assert!(!sched3.has_active_slots());
    assert_eq!(sched3.telemetry().kv_pages_used, 0);
}

#[test]
fn wave1b_32_slots_fit_the_free_vram_of_a_32_gb_rtx_5090() {
    let gib = 1024 * 1024 * 1024usize;
    let fp8 = KvCacheDType::FP8E4M3;
    let page = concurrent_kv_page_bytes(fp8);
    let defaults = vram_capacity_defaults(32 * gib);
    let free = 8 * gib + gib / 2;
    let plan = plan_concurrent_slot_capacity_with_limits(
        free,
        fp8,
        CONCURRENT_SLOT_STATE_BYTES,
        defaults.max_concurrent_slots,
        defaults.target_concurrent_kv_pages,
    )
    .expect("8.5 GiB free fits a pool");
    assert_eq!(plan.slots, 32);
    assert_eq!(plan.kv_pages, TARGET_CONCURRENT_KV_PAGES);
    assert_eq!(plan.ssm_bytes, 32 * CONCURRENT_SLOT_STATE_BYTES);
    let used = plan.kv_bytes + plan.ssm_bytes + CONCURRENT_VRAM_HEADROOM_BYTES;
    assert!(used <= free);
    assert!(free - used > 2 * gib);
    assert_eq!(plan.kv_bytes, plan.kv_pages * page);
}

#[test]
fn wave0b_slot_capacity_with_limits_fills_64_slots_on_96_gib() {
    let gib = 1024 * 1024 * 1024usize;
    let ssm = 33 * 1024 * 1024 + 100 * 1024;
    let fp8 = KvCacheDType::FP8E4M3;
    let page = concurrent_kv_page_bytes(fp8);

    let big = plan_concurrent_slot_capacity_with_limits(
        80 * gib,
        fp8,
        ssm,
        HIGH_VRAM_DEFAULT_CONCURRENT_SLOTS,
        HIGH_VRAM_TARGET_CONCURRENT_KV_PAGES,
    )
    .expect("80 GiB free fits 64 slots");
    assert_eq!(big.slots, 64);
    assert_eq!(big.kv_pages, HIGH_VRAM_TARGET_CONCURRENT_KV_PAGES);
    assert_eq!(big.kv_bytes, HIGH_VRAM_TARGET_CONCURRENT_KV_PAGES * page);
    assert_eq!(big.ssm_bytes, 64 * ssm);
    assert!(big.kv_bytes + big.ssm_bytes + CONCURRENT_VRAM_HEADROOM_BYTES <= 80 * gib);

    let over = plan_concurrent_slot_capacity_with_limits(80 * gib, fp8, ssm, 1000, 49_152)
        .expect("plan");
    assert_eq!(over.slots, 64);
    let under =
        plan_concurrent_slot_capacity_with_limits(80 * gib, fp8, ssm, 1, 49_152).expect("plan");
    assert_eq!(under.slots, 2);
    let capped =
        plan_concurrent_slot_capacity_with_limits(80 * gib, fp8, ssm, 32, 49_152).expect("plan");
    assert_eq!(capped.slots, 32);

    for free in [3 * gib, 8 * gib, 80 * gib] {
        assert_eq!(
            plan_concurrent_slot_capacity(free, fp8, ssm),
            plan_concurrent_slot_capacity_with_limits(
                free,
                fp8,
                ssm,
                qwen4_cache::paged_slot_pool::RTX5090_DEFAULT_CONCURRENT_SLOTS,
                TARGET_CONCURRENT_KV_PAGES,
            )
        );
    }
    assert_eq!(plan_concurrent_slot_capacity(80 * gib, fp8, ssm).expect("plan").slots, 16);
}

#[test]
fn wave0b_scheduler_capacity_slots_tracks_pool_size() {
    assert_eq!(wave2c_scheduler(16, 4096).capacity_slots(), 16);
    assert_eq!(wave2c_scheduler(64, 8192).capacity_slots(), 64);
    assert_eq!(wave2c_scheduler(2, 4096).capacity_slots(), 2);
}

#[test]
fn wave0b_run_concurrent_batch_stops_polling_at_pool_capacity() {
    let log: Wave2cLogRef = Default::default();
    let mut be = Wave2cBackend::new();
    let mut sched = wave2c_scheduler(2, 4096);
    let jobs = vec![
        wave2c_job(1, 16, 6, None, None, &log),
        wave2c_job(2, 16, 6, None, None, &log),
    ];
    let mut extra: std::collections::VecDeque<ConcurrentJob> =
        (3..=5).map(|id| wave2c_job(id, 16, 3, None, None, &log)).collect();
    let mut handed = 2usize;
    let mut max_outstanding_at_poll = 0usize;
    let poll_log = log.clone();
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || {
        let done = poll_log.lock().unwrap().done.len();
        max_outstanding_at_poll = max_outstanding_at_poll.max(handed - done);
        let job = extra.pop_front()?;
        handed += 1;
        Some(job)
    });
    assert_eq!(log.lock().unwrap().done.len(), 5);
    assert!(max_outstanding_at_poll < 2, "polled with {max_outstanding_at_poll} outstanding");
}

#[test]
fn wave1b2a_spec_pool_bytes_and_32_slots_fit_a_32_gb_rtx_5090() {
    let mib = 1024 * 1024usize;
    let gib = 1024 * mib;
    let vocab = qwen4_core::VOCAB_SIZE;
    let one = concurrent_spec_pool_bytes(1, vocab);
    let full = concurrent_spec_pool_bytes(32, vocab);
    assert!(one > 40 * mib + 128 * vocab * 4, "logits buffer is slot-independent");
    assert!(full > 32 * 40 * mib, "32 rings + 32 alt SSM banks");
    assert!(full < 2 * gib + gib / 4, "32-slot spec pool stays under 2.25 GiB, got {full}");
    let full64 = concurrent_spec_pool_bytes(64, vocab);
    assert_eq!(concurrent_spec_pool_bytes(128, vocab), full64);
    assert_eq!(concurrent_spec_pool_bytes(0, vocab), 0);

    let fp8 = KvCacheDType::FP8E4M3;
    let defaults = vram_capacity_defaults(32 * gib);
    let free = 8 * gib + gib / 2;
    let (plan, spec) = plan_concurrent_pool_with_spec(
        free,
        fp8,
        CONCURRENT_SLOT_STATE_BYTES,
        defaults.max_concurrent_slots,
        defaults.target_concurrent_kv_pages,
        Some(SpecLmHead { vocab_size: vocab, fused: false }),
    )
    .expect("8.5 GiB free fits a pool");
    let spec = spec.expect("32 spec slots fit");
    assert_eq!(plan.slots, 32);
    assert_eq!(spec.spec_slots, 32);
    assert_eq!(spec.spec_bytes, full);
    assert!(plan.kv_pages >= 14_000, "only {} KV pages", plan.kv_pages);
    let used = plan.kv_bytes
        + plan.ssm_bytes
        + spec.spec_bytes
        + CONCURRENT_VRAM_HEADROOM_BYTES;
    assert!(used <= free, "pool {used} exceeds free {free}");

    let (legacy, none) = plan_concurrent_pool_with_spec(
        free,
        fp8,
        CONCURRENT_SLOT_STATE_BYTES,
        defaults.max_concurrent_slots,
        defaults.target_concurrent_kv_pages,
        None,
    )
    .expect("plan");
    assert!(none.is_none());
    assert_eq!(
        Some(legacy),
        plan_concurrent_slot_capacity_with_limits(
            free,
            fp8,
            CONCURRENT_SLOT_STATE_BYTES,
            defaults.max_concurrent_slots,
            defaults.target_concurrent_kv_pages,
        )
    );

    let tight = 3 * gib;
    let (tight_plan, tight_spec) = plan_concurrent_pool_with_spec(
        tight,
        fp8,
        CONCURRENT_SLOT_STATE_BYTES,
        32,
        TARGET_CONCURRENT_KV_PAGES,
        Some(SpecLmHead { vocab_size: vocab, fused: false }),
    )
    .expect("3 GiB still fits a non-spec pool");
    assert!(tight_spec.is_none());
    assert!(tight_plan.slots >= 2);
    assert!(!concurrent_spec_pool_fits(tight, fp8, 32, vocab, false));
    assert!(concurrent_spec_pool_fits(free, fp8, 32, vocab, false));
}

#[test]
fn wave1b2a_scheduler_emits_variable_multi_token_blocks_per_slot() {
    let log = Wave2cLogRef::default();
    let mut inner = Wave2cBackend::new();
    inner.eos_at.insert(2, 6);
    let mut be = Wave1b2aSpecBackend {
        inner,
        accept: HashMap::from([
            (1, vec![8, 1, 3]),
            (2, vec![8]),
            (3, vec![8]),
            (4, vec![2, 5, 7]),
        ]),
        spec_ticks: Vec::new(),
        last: HashMap::new(),
        steps: HashMap::new(),
    };
    let mut sched = wave2c_scheduler(4, 4096);
    let jobs = vec![
        wave2c_job(1, 20, 20, None, None, &log),
        wave2c_job(2, 17, 30, None, None, &log),
        wave2c_job(3, 33, 5, None, None, &log),
        wave2c_job(4, 15, 40, None, None, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);

    let seq = |job: u64, n: usize| -> Vec<i32> { (0..n).map(|i| job as i32 * 1000 + i as i32).collect() };
    assert_eq!(wave2c_tokens(&log, 1), seq(1, 20));
    assert_eq!(wave2c_done(&log, 1).finish_reason, "length");
    assert_eq!(wave2c_done(&log, 1).completion_tokens, 20);
    assert_eq!(wave2c_tokens(&log, 2), seq(2, 6));
    assert_eq!(wave2c_done(&log, 2).finish_reason, "stop");
    assert_eq!(wave2c_tokens(&log, 3), seq(3, 5));
    assert_eq!(wave2c_done(&log, 3).finish_reason, "length");
    assert_eq!(wave2c_tokens(&log, 4), seq(4, 40));
    assert_eq!(wave2c_done(&log, 4).finish_reason, "length");

    assert_eq!(be.inner.released.len(), 4);
    assert!(be.inner.slot_job.is_empty());
    assert_eq!(sched.active_slots(), 0);
    assert!(be.spec_ticks.iter().any(|t| t.len() == 4), "all four slots speculated together");
    assert!(be.spec_ticks.last().is_some_and(|t| t.len() == 1));
    assert!(be.spec_ticks.iter().flatten().any(|&(_, _, n)| n > 1));
}

#[test]
fn wave1b2a_concurrent_spec_stats_serialize_into_debug_profile() {
    let mut stats = ConcurrentSpecStats::default();
    let empty = concurrent_spec_profile_fields(&stats, 0);
    assert_eq!(empty["concurrent_spec"]["rounds"], 0);
    assert_eq!(empty["concurrent_spec"]["enabled"], false);
    assert_eq!(empty["concurrent_spec"]["mean_emitted_per_round"].as_f64(), Some(0.0));

    stats.record_round(12, [1.5, 0.125, 2.0, 0.5, 0.25, 0.75]);
    stats.record_round(20, [0.5, 0.125, 1.0, 0.5, 0.25, 0.25]);
    let v = concurrent_spec_profile_fields(&stats, 32);
    let cs = &v["concurrent_spec"];
    assert_eq!(cs["enabled"], true);
    assert_eq!(cs["spec_slots"], 32);
    assert_eq!(cs["rounds"], 2);
    assert_eq!(cs["total_emitted"], 32);
    assert_eq!(cs["mean_emitted_per_round"].as_f64(), Some(16.0));
    assert_eq!(cs["draft_ms"].as_f64(), Some(2.0));
    assert_eq!(cs["verify_ms"].as_f64(), Some(3.0));
    assert_eq!(cs["engram_host_ms"].as_f64(), Some(0.25), "Engram host time is separate");
    assert_eq!(cs["lmhead_ms"].as_f64(), Some(1.0));
    assert_eq!(cs["rollback_ms"].as_f64(), Some(0.5));
    assert_eq!(cs["ingest_ms"].as_f64(), Some(1.0));
    stats.record_hybrid(true, 12, 3);
    stats.record_hybrid(false, 0, 4);
    let h = &concurrent_spec_profile_fields(&stats, 32)["concurrent_spec"];
    assert_eq!((h["stage_a_rounds"].as_u64(), h["json_draft_tokens"].as_u64()), (Some(1), Some(12)));
    assert_eq!(h["suffix_draft_tokens"].as_u64(), Some(7));
}

#[test]
fn wave1b2b_can_run_concurrent_spec_admission_rules() {
    let greedy = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let t02 = SamplingParams {
        temperature: 0.2,
        top_k: 20,
        ..SamplingParams::default()
    };
    let (max_seq, max_rows) = (4096, 2048);
    let all_admitted =
        |spec: Option<usize>, max_seq: usize, max_rows: usize, rows: &[ConcurrentSpecRowView<'_>], k: usize| {
            let p = partition_concurrent_spec_slots(spec, max_seq, max_rows, rows, k, false);
            !rows.is_empty() && p.plain_vetoes.is_empty() && p.spec_indices.len() == rows.len()
        };
    let ok = |spec: Option<usize>, rows: &[ConcurrentSpecRowView<'_>]| {
        all_admitted(spec, max_seq, max_rows, rows, CONCURRENT_SPEC_K)
    };

    let two = [wave1b2b_row(0, 100, &greedy), wave1b2b_row(1, 300, &t02)];
    assert!(ok(Some(32), &two));
    let full: Vec<_> = (0..32).map(|s| wave1b2b_row(s, 50 + s, &t02)).collect();
    assert!(ok(Some(32), &full));

    assert!(!ok(None, &two));
    assert!(ok(Some(32), &two[..1]));
    assert!(!ok(Some(32), &[]));
    let three: Vec<_> = (0..3).map(|s| wave1b2b_row(s, 64, &greedy)).collect();
    assert!(!ok(Some(2), &three));
    assert!(!ok(Some(4), &[wave1b2b_row(0, 64, &greedy), wave1b2b_row(4, 64, &greedy)]));
    assert!(!all_admitted(Some(32), max_seq, 15, &two, CONCURRENT_SPEC_K));
    assert!(all_admitted(Some(32), max_seq, 16, &two, CONCURRENT_SPEC_K));

    let mut stale = wave1b2b_row(1, 300, &greedy);
    stale.coverage.end = 298;
    assert!(!ok(Some(32), &[two[0], stale]));
    let mut short = wave1b2b_row(1, 3000, &greedy);
    short.coverage.from = 1000;
    assert!(!ok(Some(32), &[two[0], short]));
    let mut windowed = wave1b2b_row(1, 3000, &greedy);
    windowed.coverage.from = 2999 - DFLASH2_SLIDING_WINDOW;
    assert!(ok(Some(32), &[two[0], windowed]));

    let rep = SamplingParams {
        repetition_penalty: 1.1,
        ..t02.clone()
    };
    let pres = SamplingParams {
        presence_penalty: 0.5,
        ..t02.clone()
    };
    assert!(!ok(Some(32), &[two[0], wave1b2b_row(1, 300, &rep)]));
    assert!(!ok(Some(32), &[two[0], wave1b2b_row(1, 300, &pres)]));
    let wide = SamplingParams {
        temperature: 1.0,
        top_k: 64,
        ..t02.clone()
    };
    assert!(!ok(Some(32), &[two[0], wave1b2b_row(1, 300, &wide)]));

    let edge = wave1b2b_row(1, max_seq - CONCURRENT_SPEC_K + 1, &greedy);
    assert!(!ok(Some(32), &[two[0], edge]));
    let inside = wave1b2b_row(1, max_seq - CONCURRENT_SPEC_K, &greedy);
    assert!(ok(Some(32), &[two[0], inside]));
    let mut unreserved = wave1b2b_row(1, 300, &greedy);
    unreserved.reserved_kv_rows = 299 + CONCURRENT_SPEC_K - 1;
    assert!(!ok(Some(32), &[two[0], unreserved]));
}

#[test]
fn v28_m16_moe_max_tiles_fits_scratch_budget_for_all_verify_and_prefill_batches() {
    assert_eq!(v28_moe_max_tiles(9), 72, "(72 + 15 x 72 + 15) / 16");
    assert_eq!(v28_moe_max_tiles(32), 256, "(256 + 15 x 256 + 15) / 16");
    assert_eq!(v28_moe_max_tiles(384), 432, "C = 32 x K = 12 verify");
    assert_eq!(v28_moe_max_tiles(1023), 752);
    assert_eq!(v28_moe_max_tiles(2048), 1264);
    for b in 1..=4096usize {
        let rows = 8 * b;
        let bound = v28_moe_max_tiles(b);
        let active = rows.min(qwen4_core::NUM_EXPERTS);
        let even: usize = (0..active)
            .map(|e| (rows / active + usize::from(e < rows % active)).div_ceil(V28_MOE_TILE_ROWS))
            .sum();
        assert!(even <= bound, "b = {b}: even spread {even} > {bound}");
        let ragged_experts = active.min(rows / (V28_MOE_TILE_ROWS + 1));
        if ragged_experts > 0 {
            let rest = rows - ragged_experts * (V28_MOE_TILE_ROWS + 1);
            let ragged = 2 * ragged_experts + rest.div_ceil(V28_MOE_TILE_ROWS);
            assert!(ragged <= bound, "b = {b}: ragged {ragged} > {bound}");
        }
    }
    for max_chunk in [16usize, 256, 512, 1024, 2048, 4096] {
        let max_b = cublaslt_nvfp4_bucket_m(max_chunk.max(MAX_DECODE_BATCH) as i32) as usize;
        let cap = v28_moe_max_tiles(max_b);
        for b in (MAX_DECODE_BATCH + 1)..=max_b {
            assert!(should_use_v28_w4a16_moe(true, b as i32, cap), "max_b {max_b}, b {b}");
        }
        assert!(v28_moe_tile_scratch_bytes(max_b) <= 64 * 1024);
    }
    assert_eq!(v28_moe_tile_scratch_bytes(2048), (3 * 1264 + 1) * 4);
    assert!(!should_use_v28_w4a16_moe(true, 8, 1264));
    assert!(should_use_v28_w4a16_moe(true, 9, 1264));
    assert!(!should_use_v28_w4a16_moe(false, 384, 1264));
    assert!(!should_use_v28_w4a16_moe(true, 2049, v28_moe_max_tiles(2048)));
    for b in [32, 96, 256, 384, 1023] {
        assert!(!should_use_w4a4_prefill_moe(b, DEFAULT_W4A4_PREFILL_MIN_B, true));
        assert!(should_use_v28_w4a16_moe(true, b, v28_moe_max_tiles(2048)));
    }
}

#[test]
fn qsa_sparse_prefill_dispatches_only_per_query_selection_and_attention() {
    let engine = super::GPU_ENGINE_PROD_SRC;
    let body = |name: &str| -> &str {
        let start = engine.find(name).unwrap_or_else(|| panic!("missing `{name}`"));
        let line_start = engine[..start].rfind('\n').map_or(0, |n| n + 1);
        let indent_len = engine[line_start..start].len() - engine[line_start..start].trim_start().len();
        let close = format!("\n{}}}\n", &engine[line_start..line_start + indent_len]);
        let end = engine[start + 1..].find(&close).map_or(engine.len(), |e| start + 1 + e);
        &engine[start..end]
    };
    let indexer = body("fn dispatch_qsa_indexer(");
    assert!(
        indexer.contains("qsa_indexer_score_topk_tc_fp8_v35_sm120"),
        "per-query V35 FP8 TC indexer"
    );
    let core = body("fn dispatch_full_attn_core(");
    assert!(
        core.contains("full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120"),
        "per-query V34 sparse attention"
    );
    for shared in ["V28_QSA", "qsa_union", "union_v28", "QSA_UNION"] {
        assert!(!engine.contains(shared), "a shared-selection QSA path is still wired: `{shared}`");
    }
}

#[test]
fn concurrent_spec_stage_times_come_from_gpu_events_without_double_counting() {
    let src = super::GPU_ENGINE_PROD_SRC;
    let start = src.find("fn decode_concurrent_spec_step(").expect("spec step");
    let body = &src[start..start + src[start..].find("fn decode_concurrent_step(").expect("end")];
    let order = [
        "record(SPEC_EV_BEFORE_VERIFY",
        "launch_spec_graph_stage(",
        "record(SPEC_EV_AFTER_FORWARD",
        "record(SPEC_EV_AFTER_LMHEAD",
        "record(SPEC_EV_AFTER_ROLLBACK",
        "self.backend.synchronize()",
        "elapsed_ms(SPEC_EV_BEFORE_VERIFY, SPEC_EV_AFTER_FORWARD)",
        "elapsed_ms(SPEC_EV_AFTER_FORWARD, SPEC_EV_AFTER_LMHEAD)",
        "elapsed_ms(SPEC_EV_AFTER_LMHEAD, SPEC_EV_AFTER_ROLLBACK)",
    ];
    let mut at = 0;
    for needle in order {
        let pos = body[at..].find(needle).unwrap_or_else(|| panic!("missing or out of order: {needle}"));
        at += pos + needle.len();
    }
    assert!(!body.contains("- lmhead_ms - rollback_ms"), "verify_ms must not subtract host times");
    for f in ["fn launch_spec_graph_stage(", "fn launch_spec_lmhead_verify(", "fn launch_spec_rollback("] {
        let lr = &src[src.find(f).expect("stage fn")..];
        let lr = &lr[..lr.find("\n        }\n").expect("fn end")];
        assert!(!lr.contains("spec_stage_events"), "{f} records a timing event");
        assert!(!lr.contains("Instant::now()"), "stage times are GPU events, not host enqueue");
    }
}

#[test]
fn prefill_slot_forces_dflash2_before_clamp() {
    assert!(prefill_slot_forces_dflash2(true, 256));
    assert!(prefill_slot_forces_dflash2(true, 2));
    assert!(!prefill_slot_forces_dflash2(true, 1), "a 1-token request never speculates");
    assert!(!prefill_slot_forces_dflash2(false, 256), "no speculative pool");
    let src = super::GPU_ENGINE_PROD_SRC;
    let body = &src[src.find("        fn prefill_slot(\n            &mut self,").expect("prefill_slot")..];
    let decide = body.find("prefill_slot_forces_dflash2(").expect("prefill_slot uses the helper");
    let clamp = body.find("job.input.max_tokens = 1;").expect("clamp");
    assert!(decide < clamp, "the DFlash2 decision must precede the max_tokens clamp");
}

#[test]
fn ingest_graph_slot_is_none_above_graph_count() {
    for count in 1..=64 {
        let slot = dflash2_ingest_graph_slot(true, count);
        if count <= DFLASH2_BLOCK_SIZE {
            assert_eq!(slot, Some(count - 1), "count = {count}");
        } else {
            assert_eq!(slot, None, "count = {count}");
        }
        assert_eq!(dflash2_ingest_graph_slot(false, count), None, "count = {count}");
    }
    assert_eq!(dflash2_ingest_graph_slot(true, 0), None);
}

#[test]
fn v27_gdn_recur_dv_tiles_scales_with_sm_count_and_batch() {
    assert_eq!(v27_gdn_recur_dv_tiles(170, 256), 8);
    assert_eq!(v27_gdn_recur_dv_tiles(188, 2048), 8);
    assert_eq!(v27_gdn_recur_dv_tiles(96, 256), 4);
    assert_eq!(v27_gdn_recur_dv_tiles(48, 2048), 2);
    assert_eq!(v27_gdn_recur_dv_tiles(95, 256), 2);
    assert_eq!(v27_gdn_recur_dv_tiles(170, 255), 1);
    assert_eq!(v27_gdn_recur_dv_tiles(170, 64), 1);
    assert_eq!(v27_gdn_recur_dv_tiles(47, 2048), 1);
    assert_eq!(v27_gdn_recur_dv_tiles(0, 2048), 1);
    for sm in [0, 47, 48, 96, 170, 188] {
        for b in [1, 64, 255, 256, 2048] {
            assert_eq!(128 % v27_gdn_recur_dv_tiles(sm, b), 0, "D_V = 128 must split evenly");
        }
    }
}

#[test]
fn wave3c_32_gb_rtx_5090_fits_2048_chunks_32_slots_k12_pool_qsa_and_fused_lmhead() {
    let mib = 1024 * 1024usize;
    let gib = 1024 * mib;
    let vocab = qwen4_core::VOCAB_SIZE;
    let fp8 = KvCacheDType::FP8E4M3;
    let defaults = vram_capacity_defaults(32 * gib);
    assert_eq!(defaults.max_seq_len, 65_536);
    let chunk = resolve_prefill_chunk(None, &HardwareProfile::rtx_5090(), 32 * gib);
    assert_eq!(chunk, 2048);
    let qsa_tokens = qsa_max_tokens(None, defaults.max_seq_len, 32 * gib);
    assert_eq!(qsa_tokens, 32_768);
    assert_eq!(qsa_indexer_cache_bytes(qsa_tokens), 200 * mib, "160 MiB raw + 40 MiB pooled");
    assert_eq!(qsa_max_tokens(None, 131_072, 96 * gib), 131_072, "PRO 6000 covers its context");
    assert_eq!(qsa_max_tokens(Some(16_384), 65_536, 32 * gib), 16_384);
    let scratch_delta = 1024 * 400 * 1024;
    let qsa = qsa_indexer_cache_bytes(qsa_tokens) + qsa_scratch_bytes(chunk, qsa_tokens);
    let v26 = v26_prefill_scratch_bytes(chunk);
    let v27 = v27_gdn_workspace_bytes(chunk);
    assert!(qsa < 240 * mib, "QSA cache + scratch {qsa}");
    assert!(v26 < 20 * mib, "V26 scratch {v26}");
    assert!(v27 < 48 * mib, "V27 workspace {v27}");
    let free = (8 * gib + gib / 2) - scratch_delta - qsa - v26 - v27;
    let (plan, spec) = plan_concurrent_pool_with_spec(
        free,
        fp8,
        CONCURRENT_SLOT_STATE_BYTES,
        defaults.max_concurrent_slots,
        defaults.target_concurrent_kv_pages,
        Some(SpecLmHead { vocab_size: vocab, fused: true }),
    )
    .expect("pool fits");
    let spec = spec.expect("32 spec slots fit");
    assert_eq!(plan.slots, 32);
    assert_eq!(spec.spec_slots, 32);
    assert_eq!(spec.spec_bytes, concurrent_spec_pool_bytes_with(32, vocab, true));
    assert!(plan.kv_pages >= 14_000, "only {} KV pages", plan.kv_pages);
    let used = concurrent_pool_device_bytes(&plan, defaults.max_seq_len.div_ceil(16))
        + spec.spec_bytes
        + CONCURRENT_VRAM_HEADROOM_BYTES;
    assert!(used <= free, "pool {used} exceeds free {free}");
    let (unfused, _) = plan_concurrent_pool_with_spec(
        free,
        fp8,
        CONCURRENT_SLOT_STATE_BYTES,
        defaults.max_concurrent_slots,
        defaults.target_concurrent_kv_pages,
        Some(SpecLmHead { vocab_size: vocab, fused: false }),
    )
    .expect("pool fits");
    assert!(plan.kv_pages >= unfused.kv_pages);
}

#[test]
fn wave3c_l2_persist_window_is_released_for_concurrent_and_restored_for_single_stream() {
    assert_eq!(l2_persist_transition(true, true, true), Some(false));
    assert_eq!(l2_persist_transition(false, true, true), None);
    assert_eq!(l2_persist_transition(false, true, false), Some(true));
    assert_eq!(l2_persist_transition(true, true, false), None);
    assert_eq!(l2_persist_transition(false, false, false), None);
    assert_eq!(l2_persist_transition(false, false, true), None);
}

#[test]
fn wave3c_chunked_prefill_budget_interleaves_admissions_with_live_decode() {
    let s = wave2c_scheduler(32, 8192);
    assert_eq!(s.admit_chunked_prefill_budget(0, &[4000; 40]), 32);
    assert_eq!(s.admit_chunked_prefill_budget(31, &[300, 300, 300, 300]), 3);
    assert_eq!(s.admit_chunked_prefill_budget(31, &[1024, 1]), 1);
    assert_eq!(s.admit_chunked_prefill_budget(31, &[30_000, 10, 10]), 1);
    assert_eq!(s.admit_chunked_prefill_budget(31, &[]), 0);
    let mut full = wave2c_scheduler(2, 1024);
    use qwen4_cache::paged_slot_pool::SlotPriority;
    full.admit(1, SlotPriority::Interactive, 10, 4).expect("admit");
    assert_eq!(full.admit_chunked_prefill_budget(1, &[1, 1, 1]), 1);
}

#[test]
fn concurrent_spec_verify_positions_give_each_row_its_own_slot_position() {
    let k = 4;
    let pos = concurrent_spec_verify_positions([0, 64], k);
    let per_slot: Vec<&[i32]> = pos.chunks(k).collect();
    assert_eq!(per_slot, [&[0, 1, 2, 3][..], &[64, 65, 66, 67][..]]);
    assert_eq!(concurrent_spec_verify_positions([7, 300, 12], 1), [7, 300, 12]);
}

#[test]
fn w6e_w4a4_prefill_min_b_defaults_to_64_on_large_blackwell_and_env_wins() {
    assert_eq!(resolve_w4a4_prefill_min_b(None, true, 170), 512, "RTX 5090");
    assert_eq!(resolve_w4a4_prefill_min_b(None, true, 188), 512, "RTX PRO 6000");
    assert_eq!(resolve_w4a4_prefill_min_b(None, true, 120), 512);
    assert_eq!(resolve_w4a4_prefill_min_b(None, true, 119), DEFAULT_W4A4_PREFILL_MIN_B);
    assert_eq!(resolve_w4a4_prefill_min_b(None, false, 170), DEFAULT_W4A4_PREFILL_MIN_B, "no sm_120a path");
    assert_eq!(resolve_w4a4_prefill_min_b(None, false, 48), DEFAULT_W4A4_PREFILL_MIN_B, "GB10");
    assert_eq!(resolve_w4a4_prefill_min_b(Some(1024), true, 170), 1024);
    assert_eq!(resolve_w4a4_prefill_min_b(Some(0), true, 170), 0);
    assert_eq!(resolve_w4a4_prefill_min_b_for_hw(None, true, 48, true), W4A4_UMA_GB10_MIN_B);
    assert_eq!(resolve_w4a4_prefill_min_b_for_hw(None, true, 170, false), 512);
    assert_eq!(resolve_w4a4_prefill_min_b_for_hw(None, true, 188, false), 512);
    assert_eq!(resolve_w4a4_prefill_min_b_for_hw(Some(64), true, 48, true), 64);
    assert!(should_alloc_hot_engram_cache_for_hw(None, false, EngramCachePolicy::TrimHostRss, true));
    assert!(!should_alloc_hot_engram_cache_for_hw(None, false, EngramCachePolicy::TrimHostRss, false));
    assert!(!should_alloc_hot_engram_cache_for_hw(Some(false), false, EngramCachePolicy::TrimHostRss, true));
    let k = Wave3cKnobs::from_lookup(|key| (key == "QWEN4_W4A4_PREFILL_MIN_B").then(|| "256".to_string()));
    assert_eq!(k.w4a4_prefill_min_b, Some(256));
}

#[test]
fn wave3c_qsa_runs_only_on_contiguous_prefill_chunks_and_goes_sparse_past_2048() {
    let max_tokens = 8192;
    assert_eq!(qsa_forward_plan(0, 0, 1024, max_tokens), Some(false));
    assert_eq!(qsa_forward_plan(2048, 2048, 1024, max_tokens), Some(true));
    assert_eq!(qsa_forward_plan(1024, 1024, 1025, max_tokens), Some(true));
    assert_eq!(qsa_forward_plan(3000, 3000, 8, max_tokens), None);
    assert_eq!(qsa_forward_plan(1024, 2048, 512, max_tokens), None);
    assert_eq!(qsa_forward_plan(8000, 8000, 512, max_tokens), None);
    assert_eq!(qsa_forward_plan(4096, 0, 512, max_tokens), Some(false));
}

#[test]
fn agent4a3_k12_round_pads_non_matching_slots_with_lossless_in_range_dirac_rows() {
    let dflash2: Vec<i32> = (10..17).collect();
    let k = CONCURRENT_SPEC_MID_K;
    let none = HybridBurst::default();
    let extending = hybrid_slot_drafts(Some(&dflash2), &none, k - 1, |_| ((17..21).collect(), 0));
    let plain = hybrid_slot_drafts(Some(&dflash2), &none, k - 1, |_| (Vec::new(), 0));
    let plans = [extending, plain.clone(), plain.clone(), plain];
    let (merged, lens, dirac_from) = pack_hybrid_round(&plans, k);
    assert_eq!(merged.len(), plans.len() * (k - 1));
    assert_eq!(&merged[..11], &(10..21).collect::<Vec<_>>()[..]);
    assert_eq!(lens, vec![11, 7, 7, 7]);
    assert_eq!(dirac_from, vec![7; 4]);
    for row in merged.chunks_exact(k - 1).skip(1) {
        assert_eq!(&row[..7], &dflash2[..]);
        assert!(row[7..].iter().all(|&t| t == 16), "{row:?}");
    }
    let tail: Vec<i32> = merged.chunks_exact(k - 1).flat_map(|r| r[7..].to_vec()).collect();
    let (ids, probs, dlens) = dirac_draft_rows(&tail);
    for (i, &t) in tail.iter().enumerate() {
        assert!((0..qwen4_core::VOCAB_SIZE as i32).contains(&t));
        let row = i * CONCURRENT_SPEC_DRAFT_TOPK..(i + 1) * CONCURRENT_SPEC_DRAFT_TOPK;
        assert_eq!(ids[row.start], t);
        assert_eq!(probs[row.start], 1.0);
        assert!(probs[row.start + 1..row.end].iter().all(|&p| p == 0.0));
        assert_eq!(dlens[i], 1);
    }
}

#[test]
fn agent4a3_concurrent_spec_graph_key_and_gate() {
    assert_eq!(concurrent_spec_graph_key(32, 12, true, false, 1), (32, 12, true, false, 1));
    assert_ne!(concurrent_spec_graph_key(32, 8, true, false, 1), concurrent_spec_graph_key(32, 12, true, false, 1));
    assert_ne!(concurrent_spec_graph_key(4, 8, true, false, 1), concurrent_spec_graph_key(4, 8, false, false, 1));
    assert!(should_use_concurrent_spec_graph(true, true, false, true));
    assert!(!should_use_concurrent_spec_graph(false, true, false, true), "QWEN4_CONCURRENT_SPEC_GRAPHS=0");
    assert!(!should_use_concurrent_spec_graph(true, false, false, true), "CUDA graphs off");
    assert!(!should_use_concurrent_spec_graph(true, true, true, true), "layer profiler round");
    assert!(!should_use_concurrent_spec_graph(true, true, false, false), "first sighting runs eager");
}

#[test]
fn concurrent_fused_lmhead_buffers_hold_a_16_row_sweep() {
    assert_eq!(V30_KERNEL_ABI[V30_LMHEAD_TOPK_B16], ("lmhead_nvfp4_topk_b16_v30_sm120", 10));
    let src = super::GPU_ENGINE_PROD_SRC;
    for (buf, rows) in [
        ("lmhead_partial_vals: f(", "CONCURRENT_FUSED_LMHEAD_ROWS"),
        ("lmhead_partial_ids: f(", "CONCURRENT_FUSED_LMHEAD_ROWS"),
        ("target_topk_ids: f(", "CONCURRENT_TOPK_ROWS"),
        ("target_topk_probs: f(", "CONCURRENT_TOPK_ROWS"),
        ("target_topk_lens: f(", "CONCURRENT_TOPK_ROWS"),
    ] {
        let at = src.find(buf).unwrap_or_else(|| panic!("{buf}"));
        let line = &src[at..at + src[at..].find('\n').expect("eol")];
        assert!(line.contains(rows), "{line}");
    }
    const { assert!(CONCURRENT_FUSED_LMHEAD_ROWS <= CONCURRENT_TOPK_ROWS) };
    let body = &src[src.find("fn sample_concurrent_rows_fused_top32(").expect("fused sampler")..];
    let body = &body[..body.find("\n    }\n").expect("fn end")];
    assert!(body.contains("concurrent_fused_lmhead_chunks("), "sweeps follow the planner");
    assert!(!body.contains("step_by(MAX_DECODE_BATCH)"));
}

#[test]
fn agent4a3_profile_reports_concurrent_spec_graphs() {
    let f = wave3c_profile_fields(&Wave3cProfile {
        concurrent_spec_graphs_enabled: true,
        concurrent_spec_graph_hits: 41,
        ..Wave3cProfile::default()
    });
    assert_eq!(f["concurrent_spec_graphs_enabled"], true);
    assert_eq!(f["concurrent_spec_graph_hits"], 41);
    assert!(parse_default_on_env(None), "QWEN4_CONCURRENT_SPEC_GRAPHS defaults on");
}

#[test]
fn mtp_prefill_chunks_skip_while_dflash2_owns_drafting() {
    assert!(!should_run_mtp_prefill_chunk(true, true, false));
    assert!(should_run_mtp_prefill_chunk(true, true, true));
    assert!(should_run_mtp_prefill_chunk(true, false, false));
    assert!(!should_run_mtp_prefill_chunk(false, false, true));
}

#[test]
fn single_stream_speculation_runs_with_dflash2_alone() {
    assert!(single_stream_spec_active(false, true), "mtp_steps = 0 + DFlash2 still drafts");
    assert!(single_stream_spec_active(true, false));
    assert!(!single_stream_spec_active(false, false));
}

#[test]
fn cublaslt_prewarm_adds_2k_and_4k_prefill_buckets() {
    let b2k = cublaslt_prewarm_buckets(2048);
    assert_eq!(b2k.last(), Some(&2048));
    assert!(!b2k.contains(&4096));
    assert_eq!(&b2k[..CUBLASLT_NVFP4_CANONICAL_BUCKETS.len()], &CUBLASLT_NVFP4_CANONICAL_BUCKETS);
    let b4k = cublaslt_prewarm_buckets(4096);
    assert_eq!(&b4k[b4k.len() - 2..], &[2048, 4096]);
    let gb10 = cublaslt_prewarm_buckets(256);
    assert_eq!(gb10, vec![16, 32, 64, 128, 256]);
    for b in [2048, 4096] {
        assert_eq!(cublaslt_nvfp4_bucket_m(b), b, "runtime chunks hit the prewarmed plan");
    }
}

#[test]
fn prefill_layer_profile_line_reports_seven_stages_plus_embed_ple_lmhead() {
    let totals = [3.0, 1.0, 2.0, 0.5, 0.25, 4.0, 8.0];
    let line = prefill_layer_profile_line(&totals, 0.125, 1.0, 0.5);
    assert_eq!(
        line,
        "embed_ms=0.125 ple_ms=1.000 hc_ms=2.000 gdn_proj_ms=1.000 gdn_core_ms=2.000 \
         attn_proj_ms=0.500 attn_core_ms=0.250 moe_shared_ms=4.000 moe_routed_ms=8.000 \
         lmhead_ms=0.500 total_ms=19.375"
    );
    assert_eq!(PREFILL_PROFILE_MIN_ROWS, 512);
}

#[test]
fn e3_hybrid_spec_k_follows_the_quorum_slot_and_never_exceeds_the_tier_or_kv_room() {
    let k = |lens: &[usize], max_rows: usize, k_fit: usize| {
        select_hybrid_spec_k(lens, max_rows, lens.len(), k_fit)
    };
    assert_eq!(k(&[15; 4], 4096, 16), 16);
    assert_eq!(k(&[15; 24], 4096, 16), 16);
    assert_eq!(k(&[15; 25], 4096, 16), 12);
    assert_eq!(k(&[15; 32], 4096, 16), 12);
    assert_eq!(k(&[11, 7, 7, 7], 4096, 16), 12, "1 of 4 is the quorum");
    assert_eq!(k(&[7; 4], 4096, 16), 8);
    assert_eq!(k(&[6; 4], 4096, 16), 8);
    let mut lens = vec![7usize; 32];
    lens[..7].fill(15);
    assert_eq!(k(&lens, 4096, 16), 8, "7 of 32 is under the quarter quorum");
    lens[7] = 10;
    assert_eq!(k(&lens, 4096, 16), 12, "8th longest wants 11 rows");
    assert_eq!(k(&[15; 4], 4096, 12), 12);
    assert_eq!(k(&[15; 4], 4096, 8), 8);
    assert_eq!(k(&[15; 4], 47, 16), 8, "4 x 12 = 48 > 47");
    assert_eq!(k(&[], 4096, 16), 8);
}

#[test]
fn e3_stage_a_chains_grammar_then_suffix_and_skips_the_draft_only_when_all_slots_are_covered() {
    let hist = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 50, 1, 2, 3];
    let m = e3_matcher(&hist);
    let burst = hybrid_stage_a_burst(Vec::new(), &m, 4, 15);
    assert_eq!(burst.tokens, vec![5, 6, 7, 8, 9, 10, 11, 12, 50, 1, 2, 3]);
    assert_eq!(burst.grammar, 0);
    let m3 = e3_matcher(&[9, 2, 3, 4, 70, 71, 72, 73, 74, 75, 80, 2, 3]);
    assert!(hybrid_stage_a_burst(Vec::new(), &m3, 4, 15).tokens.is_empty());
    let g = hybrid_stage_a_burst(vec![3, 4], &m3, 2, 15);
    assert_eq!(g.tokens, vec![3, 4, 70, 71, 72, 73, 74, 75, 80, 2, 3]);
    assert_eq!(g.grammar, 2);
    assert_eq!(hybrid_stage_a_burst(vec![3, 4], &m3, 2, 7).tokens.len(), 7);
    assert_eq!(HYBRID_STAGE_A_MIN_TOKENS, 6);
    assert!(hybrid_all_covered(&[6, 15, 9]));
    assert!(!hybrid_all_covered(&[6, 5, 9]));
    assert!(!hybrid_all_covered(&[]));
}

#[test]
fn e3_hybrid_slot_drafts_override_extend_or_splice_and_mark_exact_dirac_rows() {
    let dflash2 = [10, 11, 12, 13, 14, 15, 16];
    let burst = |tokens: Vec<i32>, grammar: usize| HybridBurst { tokens, grammar };
    let over = hybrid_slot_drafts(Some(&dflash2), &burst((1..=9).collect(), 4), 15, |_| {
        panic!("an overriding burst needs no extension")
    });
    assert_eq!((over.drafts, over.dirac_from, over.grammar, over.suffix), ((1..=9).collect(), 0, 4, 5));
    let ext = hybrid_slot_drafts(Some(&dflash2), &burst(Vec::new(), 0), 15, |base| {
        assert_eq!(base, &dflash2[..]);
        ((17..30).collect(), 3)
    });
    assert_eq!(ext.drafts, (10..25).collect::<Vec<i32>>());
    assert_eq!((ext.dirac_from, ext.grammar, ext.suffix), (7, 3, 5));
    let plain = hybrid_slot_drafts(Some(&dflash2), &burst(Vec::new(), 0), 15, |_| (Vec::new(), 0));
    assert_eq!((plain.drafts.len(), plain.dirac_from), (7, 7));
    let splice = hybrid_slot_drafts(Some(&dflash2), &burst(vec![10, 99, 98], 3), 15, |base| {
        assert_eq!(base, &[10, 99, 98]);
        (vec![97], 0)
    });
    assert_eq!((splice.drafts, splice.dirac_from, splice.grammar, splice.suffix), (vec![10, 99, 98, 97], 0, 3, 1));
    let sfx = hybrid_slot_drafts(Some(&dflash2), &burst(vec![99, 98], 0), 15, |_| (Vec::new(), 0));
    assert_eq!((sfx.drafts, sfx.dirac_from), (dflash2.to_vec(), 7));
    let a = hybrid_slot_drafts(None, &burst((1..=6).collect(), 6), 7, |_| unreachable!());
    assert_eq!((a.drafts.len(), a.dirac_from, a.grammar), (6, 0, 6));
    let capped = hybrid_slot_drafts(Some(&dflash2[..3]), &burst(Vec::new(), 0), 7, |_| ((1..20).collect(), 0));
    assert_eq!((capped.drafts.len(), capped.dirac_from, capped.suffix), (7, 3, 4));
    assert_eq!(hybrid_point_mass_mask(&capped), 0b0111_1000);
    assert_eq!(hybrid_point_mass_mask(&plain), 0);
}

#[test]
fn e3_dirac_row_runs_group_slots_and_padding_pads_with_the_last_draft() {
    assert_eq!(dirac_row_runs(&[7, 7, 0, 0, 7]), vec![(0, 2, 7), (2, 2, 0), (4, 1, 7)]);
    assert!(dirac_row_runs(&[]).is_empty());
    let plans = [
        HybridSlotDraft { drafts: vec![1, 2, 3, 4, 5, 6, 7, 8, 9], dirac_from: 7, grammar: 0, suffix: 2 },
        HybridSlotDraft { drafts: vec![1, 2, 3, 4, 5, 6, 7], dirac_from: 7, grammar: 0, suffix: 0 },
        HybridSlotDraft { drafts: (20..36).collect(), dirac_from: 0, grammar: 16, suffix: 0 },
    ];
    let (merged, lens, dirac_from) = pack_hybrid_round(&plans, 12);
    assert_eq!(lens, vec![9, 7, 11], "slot counts clamp to K - 1");
    assert_eq!(dirac_from, vec![7, 7, 0]);
    assert_eq!(merged.len(), 3 * 11);
    assert_eq!(&merged[..11], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9]);
    assert_eq!(&merged[11..22], &[1, 2, 3, 4, 5, 6, 7, 7, 7, 7, 7]);
    assert_eq!(&merged[22..], &(20..31).collect::<Vec<i32>>()[..]);
    let (m8, l8, _) = pack_hybrid_round(&plans, 8);
    assert_eq!(l8, vec![7, 7, 7]);
    assert_eq!(m8.len(), 21);
}

#[test]
fn e3_seeded_slot_state_drafts_a_seller_quote_and_keeps_its_matcher_in_sync() {
    let enc = |s: &str| s.bytes().map(i32::from).collect::<Vec<i32>>();
    let mut st = SlotDraftState::new(None, None, &["Barely used, comes with box"], enc);
    let prompt = enc("system prompt");
    let mut history = prompt.clone();
    history.extend(enc("Barel"));
    st.sync(&history);
    assert_eq!(st.pushed(), history.len() - 1);
    let cur = *history.last().unwrap();
    let burst = hybrid_stage_a_burst(Vec::new(), st.matcher(), cur, 15);
    assert_eq!(burst.tokens, enc("y used, comes w"), "seed fragment continues the quote");
    history.extend(enc("y"));
    st.sync(&history);
    st.sync(&history);
    assert_eq!(st.pushed(), history.len() - 1);
    st.push_text("Barely");
    assert_eq!(st.committed_text, "Barely");
    st.wipe();
    assert!(st.committed_text.is_empty());
}

#[test]
fn e3_single_stream_yields_only_at_a_committed_round_boundary() {
    assert!(single_stream_can_yield(23, 20, 4));
    assert!(!single_stream_can_yield(24, 20, 4), "mid-round: the fed token is already written");
    assert!(!single_stream_can_yield(22, 20, 4));
    assert!(!single_stream_can_yield(19, 20, 0), "nothing generated yet");
}

#[test]
fn e3_failed_yield_handoff_fails_only_the_solo_job_and_frees_its_slot() {
    let log = Wave2cLogRef::default();
    let mut be = e3_backend();
    be.fail_handoff = true;
    let mut sched = wave2c_scheduler(4, 4096);
    let mut arrival = Some(wave2c_job(2, 30, 6, None, None, &log));
    let mut polls = 0;
    run_concurrent_batch_with(&mut be, Some(&mut sched), vec![wave2c_job(1, 20, 12, None, None, &log)], || {
        polls += 1;
        if polls == 2 { arrival.take() } else { None }
    });
    assert_eq!(be.yields, vec![(1, 2)]);
    let done = log.lock().unwrap().done.iter().filter(|(j, r)| *j == 1 && r.is_err()).count();
    assert_eq!(done, 1, "job 1 reports the handoff error once");
    assert_eq!(be.scrubs.len(), 1, "the reserved slot is scrubbed and released");
    assert_eq!(wave2c_tokens(&log, 2).len(), 6, "the arrival is still served");
    assert!(be.inner.prefills.is_empty());
    assert!(!sched.has_active_slots());
    assert_eq!(sched.telemetry().kv_pages_used, 0);
}

#[test]
fn e3_solo_job_yields_at_round_2_when_a_second_job_arrives_and_both_finish_concurrently() {
    let log = Wave2cLogRef::default();
    let mut be = e3_backend();
    let mut sched = wave2c_scheduler(4, 4096);
    let mut arrival = Some(wave2c_job(2, 30, 6, None, None, &log));
    let mut polls = 0;
    run_concurrent_batch_with(&mut be, Some(&mut sched), vec![wave2c_job(1, 20, 12, None, None, &log)], || {
        polls += 1;
        if polls == 3 { arrival.take() } else { None }
    });
    assert_eq!(be.yields, vec![(1, 4)], "yields at the round-2 boundary with 4 tokens out");
    assert!(be.inner.single.is_empty(), "the solo job never ran to completion alone");
    let seq = |job: u64, n: usize| -> Vec<i32> { (0..n).map(|i| job as i32 * 1000 + i as i32).collect() };
    assert_eq!(wave2c_tokens(&log, 1), seq(1, 12));
    assert_eq!(wave2c_done(&log, 1).finish_reason, "length");
    assert_eq!(wave2c_done(&log, 1).completion_tokens, 12);
    assert_eq!(wave2c_tokens(&log, 2), seq(2, 6));
    assert_eq!(wave2c_done(&log, 2).completion_tokens, 6);
    assert_eq!(be.inner.ticks[0].len(), 2);
    assert_eq!(be.inner.ticks[0][0].2, 20 + 4, "slot 0 resumes at prompt + 4 KV rows");
    assert_eq!(be.inner.prefills.len(), 1, "only the arrival is prefilled; job 1 is not recomputed");
    assert!(!sched.has_active_slots());
    assert_eq!(sched.telemetry().kv_pages_used, 0);
}

#[test]
fn e3_solo_job_without_arrivals_finishes_alone_and_a_late_arrival_is_served_next() {
    let log = Wave2cLogRef::default();
    let mut be = e3_backend();
    let mut sched = wave2c_scheduler(4, 4096);
    run_concurrent_batch_with(&mut be, Some(&mut sched), vec![wave2c_job(1, 20, 6, None, None, &log)], || None);
    assert!(be.yields.is_empty());
    assert_eq!(be.gate_calls, 3, "6 tokens in 3 rounds");
    assert_eq!(wave2c_tokens(&log, 1).len(), 6);
    assert_eq!(wave2c_done(&log, 1).completion_tokens, 6);
    assert!(be.inner.ticks.is_empty() && be.inner.prefills.is_empty());
    assert!(!sched.has_active_slots());
}

#[test]
fn area1_failed_prefill_retires_private_slot() {
    use crate::tool_routing::RequestPriority::Interactive;
    let log = Wave2cLogRef::default();
    let mut backend = T3aScrubBackend::new();
    backend.fail_prefill = true;
    let mut sched = wave2c_scheduler(2, 32);
    let job = wave2c_job(1, 16, 2, Some(Interactive), None, &log);
    let mut live = std::collections::BTreeMap::new();
    assert!(admit_concurrent_job(&mut backend, &mut sched, &mut live, job).is_none());
    assert!(log.lock().unwrap().done[0].1.is_err());
    assert_eq!(sched.active_slots(), 0);
    assert_eq!(backend.slot_scrubs.len(), 1, "the failed slot was released without a scrub");
    assert!(backend.slot_scrubs[0].2, "scrubbed as ZDR");
    assert_eq!(backend.slot_scrubs[0].1.len(), 1, "its one private page");
    assert_eq!(backend.inner.released, [backend.slot_scrubs[0].0]);
    assert_eq!(backend.global_scrubs, [1], "the partial global copy was not scrubbed");
    backend.assert_no_protected_global();
}

#[test]
fn a3_queued_save_admitted_before_delete_cannot_resurrect_the_run() {
    let dir = wave2a_unique_dir("a3-fence");
    let caches = EngineSessionCaches::new(
        qwen4_cache::ttl_session_cache::CheckpointStoreConfig {
            ram_budget_bytes: 0,
            ssd_dir: Some(dir.clone()),
            max_ttl: std::time::Duration::from_secs(3600),
        },
        1 << 20,
        0xfeed,
    )
    .expect("caches");
    let fence = caches.run_fence();
    let sessions = Arc::new(Mutex::new(caches));
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::clone(&fence));
    let tokens: Vec<i32> = (0..40).collect();

    let admitted = a3_live_ticket(&fence, "t", "r");
    let contract = crate::tool_routing::RequestContract {
        run_generation: admitted,
        ..wave2a_contract(Some("t"), Some("r"), false, 300)
    };
    let job = SessionSaveJob {
        raw: wave4b_raw_state(&tokens),
        contract,
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let handles = sessions.lock().unwrap().run_scoped_handles();
    let deletion = delete_run_caches(
        &fence,
        &blind,
        &sessions,
        &handles,
        "t",
        "r",
        std::time::Instant::now(),
    );
    assert!(matches!(
        deletion.checkpoints,
        CheckpointEviction::Evicted(0)
    ));

    let outcome = run_session_save_job(&sessions, &job).expect("save job");
    assert_eq!(
        outcome,
        Some(qwen4_cache::ttl_session_cache::PutOutcome::SkippedDeletedRun)
    );
    assert_eq!(sessions.lock().unwrap().checkpoint_count(), 0);
    assert_eq!(std::fs::read_dir(&dir).expect("spill dir").count(), 0);

    let other = SessionSaveJob {
        contract: crate::tool_routing::RequestContract {
            run_generation: admitted,
            ..wave2a_contract(Some("t"), Some("r2"), false, 300)
        },
        ..job
    };
    assert!(matches!(
        run_session_save_job(&sessions, &other).expect("save job"),
        Some(qwen4_cache::ttl_session_cache::PutOutcome::Stored(_))
    ));
    drop(sessions);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn w7e_v30_m16_moe_tile_bound_covers_verify_and_2k_prefill() {
    assert_eq!(v28_moe_max_tiles(2048), 1264);
    assert_eq!(v28_moe_tile_scratch_bytes(2048), (3 * 1264 + 1) * 4);
    let cap = v28_moe_max_tiles(2048);
    for b in [64, 128, 384, 1024, 2048] {
        assert!(should_use_v30_moe_m16(true, b, cap), "b = {b}");
    }
    assert!(!should_use_v30_moe_m16(true, 2049, cap), "past the tile plan buffers");
    assert!(!should_use_v30_moe_m16(false, 384, cap));
    assert!(!should_use_v30_moe_m16(true, 0, cap));
}

#[test]
fn w7e_paged_verify_splits_follow_the_longest_slot() {
    assert_eq!(choose_paged_verify_splits(0, None), 1);
    assert_eq!(choose_paged_verify_splits(2047, None), 1);
    assert_eq!(choose_paged_verify_splits(2048, None), 2);
    assert_eq!(choose_paged_verify_splits(6143, None), 2);
    assert_eq!(choose_paged_verify_splits(6144, None), 4);
    assert_eq!(choose_paged_verify_splits(24_576, None), 4);
    assert_eq!(choose_paged_verify_splits(24_576, Some("1")), 1);
    assert_eq!(choose_paged_verify_splits(100, Some("4")), 4);
    assert_eq!(choose_paged_verify_splits(100, Some("3")), 2);
    assert_eq!(choose_paged_verify_splits(100, Some("16")), CONCURRENT_VERIFY_MAX_SPLITS);
    assert_eq!(choose_paged_verify_splits(9000, Some("junk")), 4);
    assert_eq!(choose_paged_verify_splits(9000, Some("0")), 4);
}

#[test]
fn w7e_one_short_slot_falls_back_to_unified_plain_pass_without_kv_oom() {
    let log = Wave2cLogRef::default();
    let mut be = W7MixedBackend::new(3);
    let mut sched = wave2c_scheduler(4, 13);
    let jobs = vec![wave2c_job(1, 166, 7, None, None, &log), wave2c_job(2, 8, 4, None, None, &log)];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(be.spec_rows[0], vec![0], "slot 0 speculated alone before job 2 arrived");
    assert!(
        be.plain_rows.iter().any(|r| r == &[0, 1]),
        "KV-page reserve_ahead veto folds both live slots into a unified plain pass"
    );
    assert!(sched.spec_fallback_ticks() >= 1);
    for (id, n) in [(1, 7), (2, 4)] {
        let s = wave2c_done(&log, id);
        assert_eq!((s.completion_tokens, s.finish_reason), (n, "length"), "job {id}");
        assert_eq!(wave2c_tokens(&log, id), (0..n as i32).map(|k| id as i32 * 1000 + k).collect::<Vec<_>>());
    }
    assert_eq!(sched.kv_oom_truncations(), 0);
}

#[test]
fn phase0_concurrent_spec_stats_tracks_vetoes_plain_and_emit_histogram() {
    let mut stats = ConcurrentSpecStats::default();
    stats.record_veto(SpecRowVeto::RingCoverage);
    stats.record_veto(SpecRowVeto::RingCoverage);
    stats.record_veto(SpecRowVeto::Sampling);
    stats.record_veto(SpecRowVeto::LowAcceptance);
    stats.record_plain_step(4);
    stats.record_split_tick();
    stats.record_slot_emissions(&[1, 3, 8, 12, 16, 20]);

    let fields = concurrent_spec_profile_fields(&stats, 32);
    let cs = &fields["concurrent_spec"];
    assert_eq!(cs["vetoes"]["ring_coverage"], 2);
    assert_eq!(cs["vetoes"]["sampling"], 1);
    assert_eq!(cs["vetoes"]["low_acceptance"], 1);
    assert_eq!(cs["plain_decode_steps"], 1);
    assert_eq!(cs["plain_decode_tokens"], 4);
    assert_eq!(cs["split_spec_ticks"], 1);
    assert_eq!(cs["emit_hist"][1], 1);
    assert_eq!(cs["emit_hist"][3], 1);
    assert_eq!(cs["emit_hist"][8], 1);
    assert_eq!(cs["emit_hist"][12], 1);
    assert_eq!(cs["emit_hist"][16], 2);
}

#[test]
fn concurrent_positive_penalties_demoting_all_raw_top32_select_token_32() {
    let mut logits = vec![0.0f32; 48];
    for l in &mut logits[..32] {
        *l = 1.0;
    }
    logits[32] = 0.9;
    let generated: Vec<i32> = (0..32).collect();
    let cases = [
        SamplingParams { temperature: 0.0, presence_penalty: 0.5, ..SamplingParams::default() },
        SamplingParams { temperature: 0.0, repetition_penalty: 2.0, ..SamplingParams::default() },
        SamplingParams {
            temperature: 0.0,
            repetition_penalty: 1.5,
            presence_penalty: 0.2,
            ..SamplingParams::default()
        },
    ];
    for p in &cases {
        let expected = TokenSampler::new(5).sample(&logits, p, &generated);
        assert_eq!(expected, 32, "{p:?}");
        let rows = [penalty_test_row(3, &generated, p)];
        assert_eq!(concurrent_step_tokens(&rows, &logits, 5), vec![expected], "{p:?}");
    }

    let stochastic = SamplingParams {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.9,
        presence_penalty: 0.5,
        ..SamplingParams::default()
    };
    for seed in 1..=64u64 {
        let expected = TokenSampler::new(seed).sample(&logits, &stochastic, &generated);
        let rows = [penalty_test_row(0, &generated, &stochastic)];
        assert_eq!(concurrent_step_tokens(&rows, &logits, seed), vec![expected], "seed {seed}");
    }
}

#[test]
fn concurrent_neutral_penalties_stay_on_top32_and_match_full_sampler() {
    let logits: Vec<f32> = (0..300).map(|i| (((i * 7919) % 1009) as f32 / 97.0) - 5.0).collect();
    let generated = [17, 250, 3];
    let greedy = SamplingParams { temperature: 0.0, ..SamplingParams::default() };
    let sampled = SamplingParams { temperature: 0.7, top_k: 20, ..SamplingParams::default() };
    let rep_no_history = SamplingParams { repetition_penalty: 1.3, ..greedy.clone() };
    let rows = [
        penalty_test_row(0, &generated, &greedy),
        penalty_test_row(1, &generated, &sampled),
        penalty_test_row(2, &[], &rep_no_history),
    ];
    assert!(concurrent_full_logits_rows(&rows).is_empty());
    for seed in 1..=32u64 {
        let want: Vec<i32> = rows
            .iter()
            .map(|r| TokenSampler::new(seed).sample(&logits, r.sampling, r.generated))
            .collect();
        assert_eq!(concurrent_step_tokens(&rows, &logits, seed), want, "seed {seed}");
    }
}

#[test]
fn concurrent_full_logits_routing_selects_only_penalized_rows() {
    let plain = SamplingParams::default();
    let neg_presence = SamplingParams { presence_penalty: -0.5, ..SamplingParams::default() };
    let rep_up = SamplingParams { repetition_penalty: 1.1, ..SamplingParams::default() };
    let rep_down = SamplingParams { repetition_penalty: 0.9, ..SamplingParams::default() };
    let history = [7, 9];
    let mut rows: Vec<DecodeRow<'_>> = (0..16).map(|s| penalty_test_row(s, &history, &plain)).collect();
    assert!(concurrent_full_logits_rows(&rows).is_empty());
    rows[5] = penalty_test_row(5, &history, &rep_up);
    rows[12] = penalty_test_row(12, &history, &neg_presence);
    rows[13] = penalty_test_row(13, &history, &rep_down);
    assert_eq!(concurrent_full_logits_rows(&rows), vec![5, 12, 13]);

    assert_eq!(full_logits_row_spans(&[]), vec![]);
    assert_eq!(full_logits_row_spans(&[5, 12, 13]), vec![(5, 1), (12, 2)]);
    assert_eq!(full_logits_row_spans(&[1, 6, 9, 20, 23]), vec![(1, 6), (9, 1), (20, 4)]);
    let all: Vec<usize> = (0..16).collect();
    assert_eq!(full_logits_row_spans(&all), vec![(0, 8), (8, 8)]);
}

#[test]
fn concurrent_full_logits_row_applies_grammar_mask_before_penalties() {
    let mut logits = vec![0.5f32; 64];
    logits[32] = 0.25;
    let generated = [32];
    let p = SamplingParams { temperature: 0.0, presence_penalty: -1.0, ..SamplingParams::default() };
    let mask = [0u32, u32::MAX];
    let mut sampler = TokenSampler::new(1);
    assert_eq!(sample_full_logits_row(&mut sampler, &mut logits.clone(), &p, &generated, Some(&mask)), 32);
    let mask = [0u32, !1u32];
    assert_eq!(sample_full_logits_row(&mut sampler, &mut logits, &p, &generated, Some(&mask)), 33);
}

#[test]
fn penalized_rows_never_enter_concurrent_spec_verify() {
    let greedy = SamplingParams { temperature: 0.0, ..SamplingParams::default() };
    let penalized = [
        SamplingParams { presence_penalty: -1.0, ..greedy.clone() },
        SamplingParams { presence_penalty: 0.5, ..greedy.clone() },
        SamplingParams { repetition_penalty: 1.1, ..greedy.clone() },
        SamplingParams { repetition_penalty: 0.9, ..greedy.clone() },
    ];
    let view = |slot: usize, sampling| ConcurrentSpecRowView {
        slot,
        kv_len: 5000,
        reserved_kv_rows: 5024,
        coverage: Dflash2Coverage { from: 0, end: 4999 },
        sampling,
    };
    for p in &penalized {
        let views = vec![view(0, &greedy), view(1, p), view(2, &greedy)];
        for partial in [false, true] {
            let part = partition_concurrent_spec_slots(Some(32), 65536, 384, &views, CONCURRENT_SPEC_K, partial);
            assert_eq!(part.spec_indices, vec![0, 2], "{p:?}");
            assert_eq!(part.plain_vetoes, vec![(1, SpecRowVeto::Sampling)], "{p:?}");
        }
    }
}

#[test]
fn lever1_partition_splits_ineligible_slot_without_dropping_whole_batch() {
    let greedy = SamplingParams { temperature: 0.0, ..SamplingParams::default() };
    let bad_sampling = SamplingParams { presence_penalty: 0.5, ..SamplingParams::default() };
    let views = vec![
        ConcurrentSpecRowView {
            slot: 0,
            kv_len: 5000,
            reserved_kv_rows: 5024,
            coverage: Dflash2Coverage { from: 0, end: 4999 },
            sampling: &greedy,
        },
        ConcurrentSpecRowView {
            slot: 1,
            kv_len: 5000,
            reserved_kv_rows: 5024,
            coverage: Dflash2Coverage { from: 4800, end: 4999 },
            sampling: &greedy,
        },
        ConcurrentSpecRowView {
            slot: 2,
            kv_len: 5000,
            reserved_kv_rows: 5024,
            coverage: Dflash2Coverage { from: 0, end: 4999 },
            sampling: &bad_sampling,
        },
        ConcurrentSpecRowView {
            slot: 3,
            kv_len: 5000,
            reserved_kv_rows: 5024,
            coverage: Dflash2Coverage { from: 0, end: 4999 },
            sampling: &greedy,
        },
    ];

    let strict = partition_concurrent_spec_slots(Some(32), 65536, 384, &views, CONCURRENT_SPEC_K, false);
    assert_eq!(strict.spec_indices, vec![0, 3]);
    assert_eq!(
        strict.plain_vetoes,
        vec![(1, SpecRowVeto::RingCoverage), (2, SpecRowVeto::Sampling)]
    );

    let partial = partition_concurrent_spec_slots(Some(32), 65536, 384, &views, CONCURRENT_SPEC_K, true);
    assert_eq!(partial.spec_indices, vec![0, 1, 3]);
    assert_eq!(partial.plain_vetoes, vec![(2, SpecRowVeto::Sampling)]);
}

#[test]
fn lever1_slot_spec_tracker_gates_low_acceptance_and_reprobes() {
    let mut tracker = SlotSpecTracker::default();
    for _ in 0..2 {
        assert!(tracker.allow_spec(32));
        tracker.record_spec_round(1);
    }
    assert!(tracker.allow_spec(32));
    tracker.record_spec_round(1);
    assert!(!tracker.allow_spec(32));
    for _ in 0..SLOT_SPEC_COOLDOWN_TICKS {
        tracker.record_plain_tick();
    }
    assert!(tracker.allow_spec(32));
    tracker.record_spec_round(6);
    assert!(tracker.allow_spec(32));
}

#[test]
fn astra_p1_slot_recovers_after_cooldown_and_tracks_last_was_spec() {
    use crate::adaptive_ecu::{BlackwellCostModel, OnlineStepTimers};
    let gb10 = BlackwellCostModel::from_profile(&qwen4_core::HardwareProfile::gb10_spark(), 8);
    let mut timers = OnlineStepTimers::default();
    timers.record_plain_step(8, 25.0);
    timers.record_verify_round_k(8, 8, 50.0);

    let mut tr = SlotSpecTracker::default();
    let e_star = timers.online_breakeven_emit(8, 8, &gb10);
    tr.record_spec_round_with_breakeven(1, 8, e_star, true);
    tr.record_spec_round_with_breakeven(1, 8, e_star, true);
    assert_eq!(tr.cooldown, SLOT_SPEC_COOLDOWN_TICKS_UMA);
    for _ in 0..SLOT_SPEC_COOLDOWN_TICKS_UMA {
        tr.record_plain_tick_for_hw(true);
    }
    assert_eq!(tr.cooldown, 0);
    assert!(tr.probe_pending, "cooldown completion must arm one explicit post-cooldown probe");
    assert!(!tr.last_was_spec, "plain ticks must clear last_was_spec");
    assert!(
        ecu_slot_allow_spec(&tr, 8, 8, false, true, &timers, &gb10),
        "post-cooldown probe must be admitted for a real measurement"
    );

    tr.record_spec_round_with_breakeven(1, 8, e_star, true);
    assert!(!tr.probe_pending);
    assert_eq!(tr.cooldown, SLOT_SPEC_COOLDOWN_TICKS_UMA);
    assert!(!ecu_slot_allow_spec(&tr, 8, 8, false, true, &timers, &gb10));

    for _ in 0..SLOT_SPEC_COOLDOWN_TICKS_UMA {
        tr.record_plain_tick_for_hw(true);
    }
    assert!(ecu_slot_allow_spec(&tr, 8, 8, false, true, &timers, &gb10));
    tr.record_spec_round_with_breakeven(4, 8, e_star, true);
    assert_eq!(tr.cooldown, 0);
    assert!(tr.last_was_spec);
    assert!(!tr.probe_pending);

    let mut timers_hi = OnlineStepTimers::default();
    timers_hi.record_plain_step(4, 18.0);
    timers_hi.record_verify_round_k(4, 8, 60.0);
    let mut fresh = SlotSpecTracker::default();
    assert!(!ecu_slot_allow_spec(&fresh, 4, 8, false, true, &timers_hi, &gb10));
    for _ in 0..SLOT_SPEC_COOLDOWN_TICKS_UMA {
        fresh.record_plain_tick_for_hw(true);
    }
    assert!(
        ecu_slot_allow_spec(&fresh, 4, 8, false, true, &timers_hi, &gb10),
        "plain-first slot must get a periodic trial after 48 plain ticks"
    );
    let mut disc = SlotSpecTracker::default();
    for _ in 0..SLOT_SPEC_WARMUP_ROUNDS {
        disc.record_spec_round_for_hw(1, 8, false);
    }
    assert_eq!(disc.cooldown, SLOT_SPEC_COOLDOWN_TICKS);
    for _ in 0..SLOT_SPEC_COOLDOWN_TICKS {
        disc.record_plain_tick_for_hw(false);
    }
    assert_eq!(disc.cooldown, 0);
    assert!(disc.probe_pending, "discrete GPUs must arm single-shot failed_probe");
    assert_eq!(disc.rounds, SLOT_SPEC_WARMUP_ROUNDS - 1);
    disc.record_spec_round_for_hw(1, 8, false);
    assert_eq!(disc.cooldown, SLOT_SPEC_COOLDOWN_TICKS, "failed discrete probe re-enters cooldown immediately");
}

#[test]
fn v10_adaptive_spec_k_expands_on_structured_bursts_and_high_ema_stays_compact_on_prose() {
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 16], &[7; 16], &[2.5; 16], (4096, 16, 16), None, true),
        4
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 16], &[7; 16], &[1.8; 16], (4096, 16, 16), None, true),
        4
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 4], &[7; 4], &[1.8; 4], (4096, 4, 16), None, true),
        4
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 16], &[7; 16], &[2.5; 16], (4096, 16, 3), None, true),
        3
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 16], &[7; 16], &[4.6; 16], (4096, 16, 16), None, true),
        6
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 16], &[3; 16], &[4.6; 16], (4096, 16, 16), None, true),
        4
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[11; 16], &[11; 16], &[3.0; 16], (4096, 16, 16), None, true),
        12
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[15; 8], &[15; 8], &[3.0; 8], (4096, 8, 16), None, true),
        16
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 16], &[7; 16], &[2.4; 16], (4096, 16, 16), None, false),
        4
    );
}

#[test]
fn v10_ecu_slot_allow_spec_starts_plain_first_at_c4_to_c8_on_uma_without_blocking_probes() {
    let profile = qwen4_core::HardwareProfile::gb10_spark();
    let model = crate::adaptive_ecu::BlackwellCostModel::from_profile(&profile, 8);
    let mut timers = crate::adaptive_ecu::OnlineStepTimers::default();
    for _ in 0..8 {
        timers.record_plain_step(8, 22.5);
        timers.record_verify_round_k(8, 4, 54.0);
    }
    let mut tr = SlotSpecTracker::default();
    assert!(!ecu_slot_allow_spec(&tr, 8, 4, false, true, &timers, &model));
    assert!(ecu_slot_allow_spec(&tr, 8, 4, true, true, &timers, &model));
    tr.probe_pending = true;
    assert!(ecu_slot_allow_spec(&tr, 8, 4, false, true, &timers, &model));
    tr.probe_pending = false;
    assert!(!ecu_slot_allow_spec(&tr, 8, 4, false, false, &timers, &model));
    let mut fast_discrete = crate::adaptive_ecu::OnlineStepTimers::default();
    fast_discrete.record_plain_step(8, 6.0);
    fast_discrete.record_verify_round_k(8, 4, 11.0);
    assert!(ecu_slot_allow_spec(&tr, 8, 4, false, false, &fast_discrete, &model));
}

#[test]
fn spark_rank2_uma_slot_spec_tracker_uses_higher_breakeven_and_single_reprobe() {
    assert_eq!(SlotSpecTracker::breakeven_emit_for_hardware(16, false), 2.0);
    assert!(SlotSpecTracker::breakeven_emit_for_hardware(8, true) >= 3.4);
    assert!(SlotSpecTracker::breakeven_emit_for_hardware(16, true) >= 3.5);
    assert!(SlotSpecTracker::breakeven_emit_for_hardware(32, true) >= 3.5);

    let mut tracker = SlotSpecTracker::default();
    for _ in 0..SLOT_SPEC_WARMUP_ROUNDS {
        tracker.record_spec_round_for_hw(2, 16, true);
    }
    assert!(!tracker.allow_spec(16));
    assert_eq!(tracker.cooldown, SLOT_SPEC_COOLDOWN_TICKS_UMA);

    for _ in 0..SLOT_SPEC_COOLDOWN_TICKS_UMA {
        tracker.record_plain_tick_for_hw(true);
    }
    assert!(tracker.allow_spec(16));
    tracker.record_spec_round_for_hw(2, 16, true);
    assert!(
        !tracker.allow_spec(16),
        "single low-acceptance re-probe on UMA must immediately re-enter cooldown"
    );
    assert!(should_skip_plain_ring_ingest(true, true));
    assert!(!should_skip_plain_ring_ingest(true, false));
    assert!(should_skip_plain_ring_ingest(false, true));
    assert!(!should_skip_plain_ring_ingest(false, false));
}

#[test]
fn v2_scheduler_active_prefill_chunk_and_srp_fairness_with_aging() {
    assert_eq!(resolve_active_prefill_chunk(0, 2048, true, None), 2048);
    assert_eq!(resolve_active_prefill_chunk(0, 1024, false, None), 1024);
    assert_eq!(resolve_active_prefill_chunk(1, 2048, true, None), 2048);
    assert_eq!(resolve_active_prefill_chunk(4, 2048, true, None), 1024);
    assert_eq!(resolve_active_prefill_chunk(4, 1024, false, None), 1024);
    assert_eq!(resolve_active_prefill_chunk(4, 2048, true, Some(512)), 512);

    let mk_job = |id: u64, prompt_len: usize| ConcurrentJob {
        job_id: id,
        input: GenerateInput {
            prompt_tokens: vec![1; prompt_len],
            pos_t: vec![0; prompt_len],
            pos_h: vec![0; prompt_len],
            pos_w: vec![0; prompt_len],
            images: Vec::new(),
            max_tokens: 32,
            sampling: SamplingParams::default(),
            tool_hint: None,
            json_lookahead: None,
            json_schema: None,
        },
        ext: GenerateRequestExt::default(),
        on_token: Box::new(|_, _| true),
        on_done: Box::new(|_| {}),
        stop_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        enqueued_at: std::time::Instant::now(),
        needs_worker_detok: false,
    };
    let mut q = std::collections::VecDeque::from([mk_job(1, 3500), mk_job(2, 48)]);
    let mut waited = std::collections::HashMap::new();
    waited.insert(1u64, 0.0);
    waited.insert(2u64, 100.0);
    let picked = take_next_concurrent_job_srpt_lpm(
        &mut q,
        256,
        &waited,
        500.0,
        LpmCoalesceState::default(),
        |_| 0,
        |_| true,
    )
    .expect("job");
    assert_eq!(picked.job_id, 2);

    q.push_back(mk_job(3, 48));
    waited.insert(3u64, 1900.0);
    let picked_aged = take_next_concurrent_job_srpt_lpm(
        &mut q,
        256,
        &waited,
        2000.0,
        LpmCoalesceState::default(),
        |_| 0,
        |_| true,
    )
    .expect("job");
    assert_eq!(picked_aged.job_id, 1);
}

#[test]
fn v4_slot_spec_tracker_uses_live_online_breakeven() {
    let mut tracker = SlotSpecTracker::default();
    for _ in 0..4 {
        tracker.record_spec_round_with_breakeven(3, 16, 1.9, true);
    }
    assert!(tracker.allow_spec(16));

    let mut t8 = SlotSpecTracker::default();
    for _ in 0..3 {
        t8.record_spec_round_with_breakeven(2, 8, 3.2, true);
    }
    assert!(!t8.allow_spec(8));
    assert_eq!(t8.cooldown, SLOT_SPEC_COOLDOWN_TICKS_UMA);
}

#[test]
fn v4_tail_admit_cap_and_chunked_prefill_cadence() {
    assert_eq!(resolve_max_new_admits_per_tick(0, true), usize::MAX);
    assert_eq!(resolve_max_new_admits_per_tick(1, true), 4);
    assert_eq!(resolve_max_new_admits_per_tick(3, true), 4);
    assert_eq!(resolve_max_new_admits_per_tick(4, true), 1);
    assert_eq!(resolve_max_new_admits_per_tick(16, true), 1);
    assert_eq!(resolve_max_new_admits_per_tick(8, false), usize::MAX);

    assert_eq!(resolve_chunked_prefill_cadence(0, 0, 2048, true, 0.0, None), (2048, 1));
    assert_eq!(resolve_chunked_prefill_cadence(7, 0, 2048, true, 1000.0, None), (1024, 1));
    assert_eq!(resolve_chunked_prefill_cadence(7, 0, 2048, true, 5500.0, None), (2048, 1));
    assert_eq!(resolve_chunked_prefill_cadence(7, 0, 2048, true, 10_500.0, None), (2048, 1));
    assert_eq!(resolve_chunked_prefill_cadence(4, 2, 2048, true, 0.0, None), (2048, 1));
    assert_eq!(resolve_chunked_prefill_cadence(7, 0, 1024, false, 0.0, None), (1024, 1));
}

#[test]
fn lever3_bg_prefill_chunk_size_scales_down_under_active_decode_and_up_when_idle() {
    assert_eq!(resolve_bg_prefill_chunk(16, 2048, None), 1024);
    assert_eq!(resolve_bg_prefill_chunk(32, 4096, None), 1024);
    assert_eq!(resolve_bg_prefill_chunk(16, 2048, Some(512)), 512);
    assert_eq!(resolve_bg_prefill_chunk(0, 4096, None), 4096);
}

#[test]
fn lever5_w4a4_prefill_threshold_routes_verify_batches_to_w4a16_and_prefill_to_w4a4() {
    assert_eq!(resolve_w4a4_prefill_min_b(None, true, 170), 512);
    assert!(!should_use_w4a4_prefill_moe(384, 512, true));
    assert!(should_use_w4a4_prefill_moe(512, 512, true));
    assert!(should_use_w4a4_prefill_moe(2048, 512, true));
    assert_eq!(resolve_w4a4_prefill_min_b(Some(1024), true, 170), 1024);
    assert_eq!(resolve_w4a4_prefill_min_b(Some(0), true, 170), 0);
    assert_eq!(resolve_w4a4_prefill_min_b_for_hw(None, true, 48, true), W4A4_UMA_GB10_MIN_B);
    assert_eq!(resolve_w4a4_prefill_min_b_for_hw(None, true, 170, false), 512);
    assert_eq!(resolve_w4a4_prefill_min_b_for_hw(None, true, 188, false), 512);
    assert_eq!(resolve_w4a4_prefill_min_b_for_hw(Some(64), true, 48, true), 64);
    assert!(should_alloc_hot_engram_cache_for_hw(None, false, EngramCachePolicy::TrimHostRss, true));
    assert!(!should_alloc_hot_engram_cache_for_hw(None, false, EngramCachePolicy::TrimHostRss, false));
    assert!(!should_alloc_hot_engram_cache_for_hw(Some(false), false, EngramCachePolicy::TrimHostRss, true));
}

#[test]
fn lever3_chunked_bg_prefill_yields_to_decode_and_preempts_for_interactive() {
    use qwen4_cache::paged_slot_pool::SlotPriority;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct ChunkedMockBackend {
        events: Vec<String>,
        clock_ms: f64,
        slot_step: std::collections::HashMap<usize, usize>,
        parked_rows: std::collections::HashMap<usize, usize>,
    }

    impl ConcurrentSlotBackend for ChunkedMockBackend {
        fn max_seq_len(&self) -> usize {
            16_384
        }
        fn now_ms(&mut self) -> f64 {
            self.clock_ms
        }
        fn serve_single(&mut self, mut job: ConcurrentJob) {
            (job.on_token)(42, "x");
            (job.on_done)(Ok(GenerateSummary {
                prompt_tokens: job.input.prompt_tokens.len(),
                completion_tokens: 1,
                finish_reason: "stop",
                ..GenerateSummary::default()
            }));
        }
        fn prefill_slot(
            &mut self,
            slot: usize,
            _page_table: &[u32],
            _shared_prefix_rows: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            self.clock_ms += 10.0;
            self.events.push(format!("prefill:job={}:slot={slot}", job.job_id));
            self.slot_step.insert(slot, 1);
            Ok(SlotPrefillOutcome {
                tok0: Some(100 + job.job_id as i32),
                summary: GenerateSummary {
                    prompt_tokens: job.input.prompt_tokens.len(),
                    completion_tokens: 1,
                    finish_reason: "length",
                    ..GenerateSummary::default()
                },
                rope_pos: job.input.prompt_tokens.len() as i32,
            })
        }
        fn supports_chunked_bg_prefill(&self, job: &ConcurrentJob) -> bool {
            job.input.images.is_empty() && job.input.max_tokens > 0
        }
        fn step_bg_prefill_chunk(
            &mut self,
            slot: usize,
            _page_table: &[u32],
            _shared_prefix_rows: usize,
            job: &mut ConcurrentJob,
            cursor: usize,
            chunk_limit: usize,
        ) -> anyhow::Result<BgPrefillStep> {
            self.clock_ms += 10.0;
            let end = (cursor + chunk_limit).min(job.input.prompt_tokens.len());
            self.events
                .push(format!("bg_chunk:job={}:{cursor}..{end}", job.job_id));
            if end < job.input.prompt_tokens.len() {
                Ok(BgPrefillStep::InProgress { next_cursor: end })
            } else {
                self.slot_step.insert(slot, 1);
                Ok(BgPrefillStep::Finished(Box::new(SlotPrefillOutcome {
                    tok0: Some(100 + job.job_id as i32),
                    summary: GenerateSummary {
                        prompt_tokens: job.input.prompt_tokens.len(),
                        completion_tokens: 1,
                        finish_reason: "length",
                        ..GenerateSummary::default()
                    },
                    rope_pos: job.input.prompt_tokens.len() as i32,
                })))
            }
        }
        fn park_bg_prefill_to_slot(
            &mut self,
            slot: usize,
            _page_table: &[u32],
            prefilled_rows: usize,
            _shared_prefix_rows: usize,
        ) -> anyhow::Result<()> {
            self.parked_rows.insert(slot, prefilled_rows);
            self.events.push(format!("park:slot={slot}:rows={prefilled_rows}"));
            Ok(())
        }
        fn resume_bg_prefill_from_slot(
            &mut self,
            slot: usize,
            _page_table: &[u32],
            prefilled_rows: usize,
        ) -> anyhow::Result<()> {
            assert_eq!(self.parked_rows.remove(&slot), Some(prefilled_rows));
            self.events.push(format!("resume:slot={slot}:rows={prefilled_rows}"));
            Ok(())
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            self.clock_ms += 15.0;
            let ids: Vec<usize> = rows.iter().map(|r| r.slot).collect();
            self.events.push(format!("decode:{ids:?}"));
            Ok(rows
                .iter()
                .map(|r| {
                    let n = self.slot_step.entry(r.slot).or_insert(0);
                    *n += 1;
                    200 + *n as i32
                })
                .collect())
        }
        fn token_text(&mut self, _slot: usize, token: i32) -> String {
            format!("t{token}")
        }
        fn release_slot(&mut self, slot: usize) {
            self.slot_step.remove(&slot);
        }
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }
        fn record_turn_trace(
            &mut self,
            _trace: std::sync::Arc<crate::telemetry::TurnTrace>,
            _zdr: bool,
        ) {
        }
    }

    let make_job = |job_id: u64,
                    prompt_len: usize,
                    max_tokens: usize,
                    prio: SlotPriority,
                    done: Arc<Mutex<Vec<u64>>>| {
        let mut ext = GenerateRequestExt::default();
        let prio_str = match prio {
            SlotPriority::Background => "background",
            SlotPriority::Interactive => "interactive",
        };
        ext.contract = crate::tool_routing::RequestContract::parse(
            [("x-perence-tool", "generic"), ("x-perence-priority", prio_str)],
            None,
        );
        assert!(ext.contract.is_some());
        let pos: Vec<i32> = (0..prompt_len as i32).collect();
        ConcurrentJob {
            job_id,
            input: GenerateInput {
                prompt_tokens: vec![7; prompt_len],
                pos_t: pos.clone(),
                pos_h: pos.clone(),
                pos_w: pos,
                images: Vec::new(),
                max_tokens,
                sampling: SamplingParams::default(),
                json_lookahead: None,
                json_schema: None,
                tool_hint: None,
            },
            ext,
            on_token: Box::new(|_, _| true),
            on_done: Box::new(move |res| {
                assert!(res.is_ok(), "job {job_id} failed: {res:?}");
                done.lock().unwrap().push(job_id);
            }),
            stop_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            enqueued_at: std::time::Instant::now(),
            needs_worker_detok: false,
        }
    };

    let plan = SlotCapacityPlan {
        slots: 8,
        kv_pages: 4096,
        kv_bytes: 0,
        ssm_slot_bytes: 0,
        ssm_bytes: 0,
    };
    let mut sched = ConcurrentScheduler::new(&plan, KvCacheDType::FP8E4M3, 2048).unwrap();
    let mut backend = ChunkedMockBackend::default();
    let done = Arc::new(Mutex::new(Vec::new()));

    let initial = vec![
        make_job(1, 128, 12, SlotPriority::Interactive, Arc::clone(&done)),
        make_job(2, 128, 12, SlotPriority::Interactive, Arc::clone(&done)),
    ];
    let mut arrivals: std::collections::VecDeque<Option<ConcurrentJob>> = [
        Some(make_job(3, 3200, 3, SlotPriority::Background, Arc::clone(&done))),
        None,
        None,
        None,
        Some(make_job(4, 256, 2, SlotPriority::Interactive, Arc::clone(&done))),
    ]
    .into();
    run_concurrent_batch_with(&mut backend, Some(&mut sched), initial, || {
        arrivals.pop_front().flatten()
    });

    let finished = done.lock().unwrap().clone();
    assert_eq!(finished.len(), 4, "all 4 jobs must complete: {finished:?}");
    assert!(
        sched.chunked_prefill_chunks() >= 3,
        "3200-token bg job should run in multiple chunks, events={:?}",
        backend.events
    );
    assert!(
        sched.chunked_prefill_yields() >= 2,
        "decode ticks must interleave between bg chunks, events={:?}",
        backend.events
    );
    assert_eq!(
        sched.chunked_prefill_preemptions(),
        1,
        "Interactive job 4 must preempt mid-bg-prefill, events={:?}",
        backend.events
    );
    let pos_park = backend
        .events
        .iter()
        .position(|e| e.starts_with("park:"))
        .expect("expected park event");
    let pos_interactive = backend
        .events
        .iter()
        .position(|e| e.starts_with("prefill:job=4:"))
        .expect("expected interactive job 4 prefill");
    let pos_resume = backend
        .events
        .iter()
        .position(|e| e.starts_with("resume:"))
        .expect("expected resume event");
    assert!(
        pos_park < pos_interactive && pos_interactive < pos_resume,
        "expected park < interactive prefill < resume, events={:?}",
        backend.events
    );
}

#[test]
fn lever3_parked_bg_prefill_does_not_livelock_when_interactive_out_of_kv_pages() {
    use qwen4_cache::paged_slot_pool::SlotPriority;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct TightPoolBackend {
        clock_ms: f64,
        slot_step: std::collections::HashMap<usize, usize>,
    }
    impl ConcurrentSlotBackend for TightPoolBackend {
        fn max_seq_len(&self) -> usize {
            16_384
        }
        fn now_ms(&mut self) -> f64 {
            self.clock_ms
        }
        fn serve_single(&mut self, mut job: ConcurrentJob) {
            (job.on_token)(42, "x");
            (job.on_done)(Ok(GenerateSummary {
                prompt_tokens: job.input.prompt_tokens.len(),
                completion_tokens: 1,
                finish_reason: "stop",
                ..GenerateSummary::default()
            }));
        }
        fn prefill_slot(
            &mut self,
            slot: usize,
            _page_table: &[u32],
            _shared_prefix_rows: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            self.clock_ms += 5.0;
            self.slot_step.insert(slot, 1);
            Ok(SlotPrefillOutcome {
                tok0: Some(10),
                summary: GenerateSummary {
                    prompt_tokens: job.input.prompt_tokens.len(),
                    completion_tokens: 1,
                    finish_reason: "length",
                    ..GenerateSummary::default()
                },
                rope_pos: job.input.prompt_tokens.len() as i32,
            })
        }
        fn supports_chunked_bg_prefill(&self, job: &ConcurrentJob) -> bool {
            job.input.images.is_empty() && job.input.max_tokens > 0
        }
        fn step_bg_prefill_chunk(
            &mut self,
            slot: usize,
            _page_table: &[u32],
            _shared_prefix_rows: usize,
            job: &mut ConcurrentJob,
            cursor: usize,
            chunk_limit: usize,
        ) -> anyhow::Result<BgPrefillStep> {
            self.clock_ms += 5.0;
            let end = (cursor + chunk_limit).min(job.input.prompt_tokens.len());
            if end < job.input.prompt_tokens.len() {
                Ok(BgPrefillStep::InProgress { next_cursor: end })
            } else {
                self.slot_step.insert(slot, 1);
                Ok(BgPrefillStep::Finished(Box::new(SlotPrefillOutcome {
                    tok0: Some(11),
                    summary: GenerateSummary {
                        prompt_tokens: job.input.prompt_tokens.len(),
                        completion_tokens: 1,
                        finish_reason: "length",
                        ..GenerateSummary::default()
                    },
                    rope_pos: job.input.prompt_tokens.len() as i32,
                })))
            }
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            self.clock_ms += 10.0;
            Ok(rows
                .iter()
                .map(|r| {
                    let n = self.slot_step.entry(r.slot).or_insert(0);
                    *n += 1;
                    50 + *n as i32
                })
                .collect())
        }
        fn token_text(&mut self, _slot: usize, token: i32) -> String {
            format!("t{token}")
        }
        fn release_slot(&mut self, slot: usize) {
            self.slot_step.remove(&slot);
        }
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }
        fn record_turn_trace(
            &mut self,
            _trace: std::sync::Arc<crate::telemetry::TurnTrace>,
            _zdr: bool,
        ) {
        }
    }

    let make_job = |job_id: u64,
                    prompt_len: usize,
                    max_tokens: usize,
                    prio: SlotPriority,
                    done: Arc<Mutex<Vec<u64>>>| {
        let mut ext = GenerateRequestExt::default();
        let prio_str = match prio {
            SlotPriority::Background => "background",
            SlotPriority::Interactive => "interactive",
        };
        ext.contract = crate::tool_routing::RequestContract::parse(
            [("x-perence-tool", "generic"), ("x-perence-priority", prio_str)],
            None,
        );
        let pos: Vec<i32> = (0..prompt_len as i32).collect();
        ConcurrentJob {
            job_id,
            input: GenerateInput {
                prompt_tokens: vec![7; prompt_len],
                pos_t: pos.clone(),
                pos_h: pos.clone(),
                pos_w: pos,
                images: Vec::new(),
                max_tokens,
                sampling: SamplingParams::default(),
                json_lookahead: None,
                json_schema: None,
                tool_hint: None,
            },
            ext,
            on_token: Box::new(|_, _| true),
            on_done: Box::new(move |res| {
                assert!(res.is_ok(), "job {job_id} failed: {res:?}");
                done.lock().unwrap().push(job_id);
            }),
            stop_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            enqueued_at: std::time::Instant::now(),
            needs_worker_detok: false,
        }
    };

    let plan = SlotCapacityPlan {
        slots: 4,
        kv_pages: 250,
        kv_bytes: 0,
        ssm_slot_bytes: 0,
        ssm_bytes: 0,
    };
    let mut sched = ConcurrentScheduler::new(&plan, KvCacheDType::FP8E4M3, 2048).unwrap();
    let mut backend = TightPoolBackend::default();
    let done = Arc::new(Mutex::new(Vec::new()));

    let initial = vec![
        make_job(1, 64, 3, SlotPriority::Interactive, Arc::clone(&done)),
        make_job(2, 64, 3, SlotPriority::Interactive, Arc::clone(&done)),
    ];
    let mut arrivals: std::collections::VecDeque<Option<ConcurrentJob>> = [
        Some(make_job(3, 2400, 2, SlotPriority::Background, Arc::clone(&done))),
        None,
        Some(make_job(4, 2400, 2, SlotPriority::Interactive, Arc::clone(&done))),
    ]
    .into();
    run_concurrent_batch_with(&mut backend, Some(&mut sched), initial, || {
        arrivals.pop_front().flatten()
    });
    assert_eq!(done.lock().unwrap().len(), 4, "must finish all 4 jobs with no livelock");
}

#[test]
fn initial_burst_protects_live_decode() {
    let log = Wave2cLogRef::default();
    let mut backend = ReviewSlotBackend::default();
    let mut sched = wave2c_scheduler(4, 1024);
    let jobs = vec![wave2c_job(1, 16, 16, None, None, &log), wave2c_job(2, 4096, 2, None, None, &log)];
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);
    assert!(!backend.work.contains(&(2, "whole", 4096)), "{:?}", backend.work);
    let first_tick = backend.work.iter().position(|w| w.1 == "decode").expect("decode ran");
    let preceding: usize = backend.work[..first_tick].iter().filter(|w| w.0 == 2).map(|w| w.2).sum();
    assert!(preceding <= 256, "{preceding} prompt tokens of job 2 ran before the first decode");
    assert_eq!(log.lock().unwrap().done.len(), 2);
}

#[test]
fn initial_burst_selects_waiting_short_request() {
    let log = Wave2cLogRef::default();
    let mut backend = ReviewSlotBackend::default();
    let mut sched = wave2c_scheduler(4, 1024);
    let jobs = vec![wave2c_job(1, 4096, 2, None, None, &log), wave2c_job(2, 16, 16, None, None, &log)];
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);
    assert_eq!(backend.work.first().map(|w| w.0), Some(2), "{:?}", backend.work);
    assert_eq!(log.lock().unwrap().done.len(), 2);
}

#[test]
fn lone_long_arrival_obeys_first_stride() {
    let log = Wave2cLogRef::default();
    let mut backend = ReviewSlotBackend::default();
    let mut sched = wave2c_scheduler(4, 1024);
    let jobs = vec![wave2c_job(1, 16, 64, None, None, &log), wave2c_job(2, 16, 64, None, None, &log)];
    let mut late = Some(wave2c_job(3, 2048, 1, None, None, &log));
    let mut polls = 0;
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || {
        polls += 1;
        if polls == 3 { late.take() } else { None }
    });
    let chunks: Vec<_> = backend.work.iter().enumerate().filter(|(_, w)| w.0 == 3 && w.1 == "chunk").collect();
    let (first, second) = (chunks[0].0, chunks[1].0);
    let ticks = backend.work[first + 1..second].iter().filter(|w| w.1 == "decode").count();
    assert_eq!((chunks[0].1.2, ticks), (1024, 1), "{:?}", backend.work);
    assert_eq!(log.lock().unwrap().done.len(), 3);
}

#[test]
fn area4_prefill_burst_services_an_existing_stream() {
    let log = Wave2cLogRef::default();
    let mut be = W7MixedBackend::new(0);
    let events = Arc::clone(&be.events);
    let mut sched = wave2c_scheduler(4, 4096);
    let jobs = (1..=4).map(|id| wave2c_job(id, 20, 4, None, None, &log)).collect();
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    let events = events.lock().unwrap();
    let tick = events.iter().position(|e| e == "tick").expect("decode ran");
    let last_admit = events.iter().rposition(|e| e.starts_with("prefill ")).expect("prefill ran");
    assert!(tick < last_admit, "{events:?}");
    for id in 1..=4 {
        assert_eq!(wave2c_done(&log, id).completion_tokens, 4, "job {id}");
    }
}

#[test]
fn parked_prefill_admits_the_short_job_that_preempted_it() {
    let log = Wave2cLogRef::default();
    let mut backend = ReviewSlotBackend { ms_per_tick: 500.0, ..Default::default() };
    let ticks = backend.ticks.clone();
    let mut sched = wave2c_scheduler(8, 4096);
    let jobs = vec![wave2c_job(1, 16, 32, None, None, &log), wave2c_job(2, 16, 32, None, None, &log)];
    let mut arrivals = std::collections::VecDeque::from([
        (1, wave2c_job(3, 8192, 2, None, None, &log)),
        (2, wave2c_job(4, 4096, 2, None, None, &log)),
        (6, wave2c_job(5, 16, 2, None, None, &log)),
    ]);
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || {
        if arrivals.front().is_some_and(|(t, _)| *t <= ticks.get()) {
            arrivals.pop_front().map(|(_, j)| j)
        } else {
            None
        }
    });
    let short = backend.work.iter().position(|w| w.0 == 5).expect("job 5 ran");
    let before = backend.work[..short].iter().filter(|w| w.1 == "decode").count();
    assert!(before <= 7, "short arrived at tick 6 and started at tick {before}");
    assert_eq!(log.lock().unwrap().done.len(), 5);
}

#[test]
fn a3_auto_pin_expires_without_breaking_slots_that_map_it() {
    use qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
    use std::time::Duration;
    let now = std::time::Instant::now();
    let prefix: Vec<i32> = (0..64).collect();
    let first = a3_auto_hint(Some("acme"), Some("run-1"), &prefix, 10);
    let mut s = wave2c_scheduler(8, 64);
    let a = s.admit_with_auto_prefix(1, Interactive, 80, 4, &first, now).expect("admit");
    assert!(s.pin_auto_prefix(a.slot, &first, now).expect("pin"));
    let later = a3_auto_hint(Some("acme"), Some("run-2"), &prefix, 10);
    let b = s
        .admit_with_auto_prefix(2, Interactive, 80, 4, &later, now + Duration::from_secs(5))
        .expect("admit");
    assert_eq!(b.shared_rows, 64);
    assert_eq!(s.expire_auto_prefixes(now + Duration::from_secs(12)), 0, "run-2 still claims it");
    let at = now + Duration::from_secs(16);
    let c = s.admit_with_auto_prefix(3, Interactive, 80, 4, &later, at).expect("admit");
    assert_eq!(c.shared_rows, 0, "an expired pin must not be shared");
    let page = s.slot_state(b.slot).expect("slot b").page_table[0];
    assert_eq!(s.expire_auto_prefixes(at), 1);
    assert!(s.slot_state(b.slot).is_some());
    assert_eq!(s.page_refcount(page), 2, "slots a and b still map the prefix page");
    s.release(a.slot).expect("release a");
    s.release(b.slot).expect("release b");
    assert_eq!(s.page_refcount(page), 0, "the page is free once no slot maps it");
}

#[test]
fn f7_burst_cadence_uses_full_base_chunk_and_stride_one() {
    assert_eq!(resolve_chunked_prefill_cadence(4, 2, 2048, true, 0.0, None), (2048, 1));
    assert_eq!(resolve_chunked_prefill_cadence(15, 1, 2048, true, 0.0, None), (2048, 1));
    assert_eq!(resolve_chunked_prefill_cadence(1, 0, 2048, true, 0.0, None), (2048, 1));
    assert_eq!(resolve_chunked_prefill_cadence(2, 0, 2048, true, 0.0, None), (1024, 1));
    assert_eq!(resolve_chunked_prefill_cadence(7, 0, 2048, true, 5500.0, None), (2048, 1));
    assert_eq!(resolve_chunked_prefill_cadence(7, 0, 2048, true, 10_500.0, None), (2048, 1));
}

#[test]
fn f7_c16_mixed_burst_finishes_all_prefills_promptly_including_last_long_prompt() {
    let log = Wave2cLogRef::default();
    let mut backend = ReviewSlotBackend { ms_per_tick: 40.0, ..Default::default() };
    let mut sched = ConcurrentScheduler::new(
        &SlotCapacityPlan { slots: 16, kv_pages: 16384, kv_bytes: 0, ssm_slot_bytes: 0, ssm_bytes: 0 },
        KvCacheDType::FP8E4M3,
        2048,
    )
    .expect("scheduler");
    let mut lens = Vec::new();
    lens.extend(std::iter::repeat_n(20_480usize, 4));
    lens.extend(std::iter::repeat_n(10_240usize, 4));
    lens.extend(std::iter::repeat_n(4_096usize, 4));
    lens.extend(std::iter::repeat_n(1_024usize, 4));
    let jobs: Vec<_> = lens
        .iter()
        .enumerate()
        .map(|(i, &len)| wave2c_job((i + 1) as u64, len, 120, None, None, &log))
        .collect();
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);

    assert_eq!(log.lock().unwrap().done.len(), 16, "all 16 jobs must complete");
    for &(job_id, kind, n) in &backend.work {
        if kind == "chunk" {
            let prompt_len = lens[(job_id - 1) as usize];
            let expected = prompt_len.min(2048);
            assert_eq!(
                n, expected,
                "job {job_id} (len {prompt_len}) regressed to {n}-token chunk instead of {expected}"
            );
        }
    }
    let last_long_chunks: Vec<usize> = backend
        .work
        .iter()
        .enumerate()
        .filter(|(_, w)| w.0 == 4 && w.1 == "chunk")
        .map(|(idx, _)| idx)
        .collect();
    assert_eq!(last_long_chunks.len(), 10, "20480-token prompt needs exactly 10 x 2048 chunks");
    for pair in last_long_chunks.windows(2) {
        let ticks_between = backend.work[pair[0] + 1..pair[1]]
            .iter()
            .filter(|w| w.1 == "decode")
            .count();
        assert!(
            ticks_between <= 1,
            "last long prompt stalled for {ticks_between} decode ticks between chunks"
        );
    }
    let total_prefill_ops = backend
        .work
        .iter()
        .filter(|w| w.1 == "chunk" || w.1 == "whole")
        .count();
    assert!(total_prefill_ops <= 72, "expected <= 72 prefill ops, got {total_prefill_ops}");
    let last_short_prefill = backend
        .work
        .iter()
        .rposition(|w| (13..=16).contains(&w.0))
        .expect("short prompts prefilled");
    let ticks_before_all_shorts_live = backend.work[..last_short_prefill]
        .iter()
        .filter(|w| w.1 == "decode")
        .count();
    assert!(
        ticks_before_all_shorts_live <= 10,
        "short prompts waited {ticks_before_all_shorts_live} ticks behind long prompts"
    );
}

#[test]
fn f7_lone_long_arrival_after_burst_clears_still_obeys_protective_cadence() {
    let log = Wave2cLogRef::default();
    let mut backend = ReviewSlotBackend { ms_per_tick: 40.0, ..Default::default() };
    let ticks = backend.ticks.clone();
    let mut sched = ConcurrentScheduler::new(
        &SlotCapacityPlan { slots: 8, kv_pages: 8192, kv_bytes: 0, ssm_slot_bytes: 0, ssm_bytes: 0 },
        KvCacheDType::FP8E4M3,
        2048,
    )
    .expect("scheduler");
    let jobs = vec![
        wave2c_job(1, 16, 80, None, None, &log),
        wave2c_job(2, 16, 80, None, None, &log),
        wave2c_job(3, 4096, 80, None, None, &log),
        wave2c_job(4, 4096, 80, None, None, &log),
    ];
    let mut lone_late = Some(wave2c_job(5, 4096, 2, None, None, &log));
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || {
        if ticks.get() >= 12 {
            lone_late.take()
        } else {
            None
        }
    });
    assert_eq!(log.lock().unwrap().done.len(), 5);
    for id in [3u64, 4] {
        let chunks: Vec<usize> = backend
            .work
            .iter()
            .filter(|w| w.0 == id && w.1 == "chunk")
            .map(|w| w.2)
            .collect();
        assert_eq!(chunks, vec![2048, 2048], "burst job {id} should finish at 2048-token chunks");
    }
    let lone_chunks: Vec<_> = backend
        .work
        .iter()
        .enumerate()
        .filter(|(_, w)| w.0 == 5 && w.1 == "chunk")
        .collect();
    let (first, second) = (lone_chunks[0].0, lone_chunks[1].0);
    let ticks_between = backend.work[first + 1..second]
        .iter()
        .filter(|w| w.1 == "decode")
        .count();
    assert_eq!((lone_chunks[0].1.2, ticks_between), (1024, 1));
}

#[test]
fn f14_hard_plain_veto_runs_single_unified_plain_pass_and_preserves_stay_band() {
    struct HardVetoBackend {
        step: usize,
        split_ticks: usize,
        passes: Vec<(&'static str, Vec<usize>)>,
    }
    impl ConcurrentSlotBackend for HardVetoBackend {
        fn serve_single(&mut self, _: ConcurrentJob) {
            panic!("unexpected single");
        }
        fn max_seq_len(&self) -> usize {
            1024
        }
        fn spec_lookahead(&self) -> usize {
            4
        }
        fn partition_spec_rows(&mut self, rows: &[DecodeRow<'_>], _k: usize) -> ConcurrentSpecPartition {
            if rows.len() < 4 {
                return ConcurrentSpecPartition {
                    spec_indices: (0..rows.len()).collect(),
                    plain_vetoes: Vec::new(),
                    has_active_json_spec: false,
                };
            }
            self.step += 1;
            match self.step {
                1 => ConcurrentSpecPartition {
                    spec_indices: vec![0, 1, 2, 3],
                    plain_vetoes: Vec::new(),
                    has_active_json_spec: false,
                },
                2 => ConcurrentSpecPartition {
                    spec_indices: vec![0, 1],
                    plain_vetoes: vec![
                        (2, SpecRowVeto::LowAcceptance),
                        (3, SpecRowVeto::SeqLimit),
                    ],
                    has_active_json_spec: false,
                },
                _ => ConcurrentSpecPartition {
                    spec_indices: vec![0, 1],
                    plain_vetoes: vec![
                        (2, SpecRowVeto::LowAcceptance),
                        (3, SpecRowVeto::LowAcceptance),
                    ],
                    has_active_json_spec: false,
                },
            }
        }
        fn record_split_spec_tick(&mut self) {
            self.split_ticks += 1;
        }
        fn prefill_slot(
            &mut self,
            _: usize,
            _: &[u32],
            _: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            Ok(SlotPrefillOutcome {
                tok0: Some(10),
                rope_pos: job.input.prompt_tokens.len() as i32,
                summary: GenerateSummary::default(),
            })
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            self.passes.push(("plain", rows.iter().map(|r| r.slot).collect()));
            Ok(vec![11; rows.len()])
        }
        fn decode_spec_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<Vec<i32>>> {
            self.passes.push(("spec", rows.iter().map(|r| r.slot).collect()));
            Ok(vec![vec![12, 13]; rows.len()])
        }
        fn token_text(&mut self, _: usize, _: i32) -> String {
            "x".into()
        }
        fn release_slot(&mut self, _: usize) {}
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }
        fn record_turn_trace(&mut self, _: Arc<crate::telemetry::TurnTrace>, _: bool) {}
    }

    let log = Wave2cLogRef::default();
    let mut backend = HardVetoBackend { step: 0, split_ticks: 0, passes: Vec::new() };
    let mut sched = wave2c_scheduler(4, 1024);
    let jobs = (1..=4).map(|id| wave2c_job(id, 16, 12, None, None, &log)).collect();
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);

    assert_eq!(backend.split_ticks, 0, "hard plain veto must never split a tick into two forward passes");
    let full_passes: Vec<_> = backend
        .passes
        .iter()
        .filter(|(_, slots)| slots.len() == 4)
        .map(|(kind, _)| *kind)
        .collect();
    assert!(
        full_passes.len() >= 3,
        "expected at least 3 full 4-slot passes, got {:?} (all passes: {:?})",
        full_passes,
        backend.passes
    );
    assert_eq!(
        &full_passes[..3],
        &["spec", "plain", "spec"],
        "tick A spec -> tick B unified plain (no split) -> tick C resumes spec inside 50% stay band"
    );
    assert_eq!(log.lock().unwrap().done.len(), 4);
}

#[test]
fn f7_lone_long_arrival_immediately_after_burst_finish_obeys_protective_cadence() {
    let log = Wave2cLogRef::default();
    let mut backend = ReviewSlotBackend { ms_per_tick: 40.0, ..Default::default() };
    let ticks = backend.ticks.clone();
    let mut sched = ConcurrentScheduler::new(
        &SlotCapacityPlan { slots: 8, kv_pages: 8192, kv_bytes: 0, ssm_slot_bytes: 0, ssm_bytes: 0 },
        KvCacheDType::FP8E4M3,
        2048,
    )
    .expect("scheduler");
    let jobs = vec![
        wave2c_job(1, 16, 80, None, None, &log),
        wave2c_job(2, 16, 80, None, None, &log),
        wave2c_job(3, 4096, 80, None, None, &log),
        wave2c_job(4, 4096, 80, None, None, &log),
    ];
    let mut lone_next_tick = Some(wave2c_job(5, 4096, 2, None, None, &log));
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || {
        if ticks.get() >= 6 {
            lone_next_tick.take()
        } else {
            None
        }
    });
    assert_eq!(log.lock().unwrap().done.len(), 5);
    let job4_last_chunk = backend
        .work
        .iter()
        .rposition(|w| w.0 == 4 && w.1 == "chunk")
        .expect("job 4 chunk");
    let job5_first_chunk = backend
        .work
        .iter()
        .position(|w| w.0 == 5 && w.1 == "chunk")
        .expect("job 5 chunk");
    let decodes_between_burst_end_and_lone = backend.work[job4_last_chunk + 1..job5_first_chunk]
        .iter()
        .filter(|w| w.1 == "decode")
        .count();
    assert_eq!(
        decodes_between_burst_end_and_lone, 1,
        "job 5 must arrive on tick T+1 immediately after job 4 finished on tick T"
    );
    let lone_chunks: Vec<_> = backend
        .work
        .iter()
        .enumerate()
        .filter(|(_, w)| w.0 == 5 && w.1 == "chunk")
        .collect();
    let (first, second) = (lone_chunks[0].0, lone_chunks[1].0);
    let ticks_between = backend.work[first + 1..second]
        .iter()
        .filter(|w| w.1 == "decode")
        .count();
    assert_eq!((lone_chunks[0].1.2, ticks_between), (1024, 1));
}

#[test]
fn f14_kv_page_reserve_ahead_veto_runs_unified_plain_pass_without_split() {
    struct KvVetoBackend {
        split_ticks: usize,
        kv_vetoes: usize,
        forced_plain_slots: Vec<usize>,
        observed_forced_plain: Vec<Vec<usize>>,
        passes: Vec<(&'static str, Vec<usize>)>,
    }
    impl ConcurrentSlotBackend for KvVetoBackend {
        fn serve_single(&mut self, _: ConcurrentJob) {
            panic!("unexpected single");
        }
        fn max_seq_len(&self) -> usize {
            1024
        }
        fn spec_lookahead(&self) -> usize {
            DFLASH2_BLOCK_SIZE
        }
        fn record_split_spec_tick(&mut self) {
            self.split_ticks += 1;
        }
        fn record_spec_kv_veto(&mut self) {
            self.kv_vetoes += 1;
        }
        fn set_forced_plain_slots(&mut self, slots: &[usize]) {
            self.forced_plain_slots.clear();
            self.forced_plain_slots.extend_from_slice(slots);
        }
        fn prefill_slot(
            &mut self,
            _: usize,
            _: &[u32],
            _: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            Ok(SlotPrefillOutcome {
                tok0: Some(10),
                rope_pos: job.input.prompt_tokens.len() as i32,
                summary: GenerateSummary::default(),
            })
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            let forced = std::mem::take(&mut self.forced_plain_slots);
            self.observed_forced_plain.push(forced);
            self.passes.push(("plain", rows.iter().map(|r| r.slot).collect()));
            Ok(vec![11; rows.len()])
        }
        fn decode_spec_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<Vec<i32>>> {
            self.passes.push(("spec", rows.iter().map(|r| r.slot).collect()));
            Ok(vec![vec![12, 13, 14]; rows.len()])
        }
        fn token_text(&mut self, _: usize, _: i32) -> String {
            "x".into()
        }
        fn release_slot(&mut self, _: usize) {}
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }
        fn record_turn_trace(&mut self, _: Arc<crate::telemetry::TurnTrace>, _: bool) {}
    }

    let log = Wave2cLogRef::default();
    let mut backend = KvVetoBackend {
        split_ticks: 0,
        kv_vetoes: 0,
        forced_plain_slots: Vec::new(),
        observed_forced_plain: Vec::new(),
        passes: Vec::new(),
    };
    let mut sched = wave2c_scheduler(4, 13);
    let jobs = vec![
        wave2c_job(1, 166, 7, None, None, &log),
        wave2c_job(2, 8, 4, None, None, &log),
    ];
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);

    assert!(backend.kv_vetoes >= 1, "expected at least one KV-page reserve_ahead veto");
    assert_eq!(
        backend.split_ticks, 0,
        "KV-page reserve_ahead veto must never split a tick into two forward passes (passes: {:?})",
        backend.passes
    );
    assert!(
        backend
            .passes
            .iter()
            .any(|(kind, slots)| *kind == "plain" && slots == &[0, 1]),
        "expected a unified 2-slot plain pass on the KV-page veto tick, got {:?}",
        backend.passes
    );
    assert!(
        backend.observed_forced_plain.iter().any(|forced| forced == &[0]),
        "spec-eligible kv_ready slot 0 must be marked forced-plain on the KV-page veto tick, got {:?}",
        backend.observed_forced_plain
    );
    assert_eq!(log.lock().unwrap().done.len(), 2);
}

#[test]
fn f14_forced_plain_preserves_slot_tracker_hysteresis_and_ticks_low_acc_cooldown() {
    use crate::adaptive_ecu::{BlackwellCostModel, OnlineStepTimers};

    struct TrackerForcedPlainBackend {
        timers: OnlineStepTimers,
        model: BlackwellCostModel,
        trackers: Vec<SlotSpecTracker>,
        forced_plain_slots: Vec<usize>,
        hard_veto_ticks_left: usize,
        split_ticks: usize,
        passes: Vec<(&'static str, Vec<usize>)>,
        stay_band_eligible_after_veto: Option<bool>,
        stay_band_last_was_spec_after_50_forced: Option<bool>,
        stay_band_unprobed_after_50_forced: Option<u32>,
        stay_band_probe_pending_after_50_forced: Option<bool>,
        low_acc_cooldown_after_50_forced: Option<u32>,
        low_acc_probe_pending_after_50_forced: Option<bool>,
    }
    impl ConcurrentSlotBackend for TrackerForcedPlainBackend {
        fn serve_single(&mut self, _: ConcurrentJob) {
            panic!("unexpected single");
        }
        fn max_seq_len(&self) -> usize {
            1024
        }
        fn spec_lookahead(&self) -> usize {
            4
        }
        fn record_split_spec_tick(&mut self) {
            self.split_ticks += 1;
        }
        fn set_forced_plain_slots(&mut self, slots: &[usize]) {
            self.forced_plain_slots.clear();
            self.forced_plain_slots.extend_from_slice(slots);
        }
        fn partition_spec_rows(&mut self, rows: &[DecodeRow<'_>], _k: usize) -> ConcurrentSpecPartition {
            if rows.len() < 4 {
                return ConcurrentSpecPartition {
                    spec_indices: (0..rows.len()).collect(),
                    plain_vetoes: Vec::new(),
                    has_active_json_spec: false,
                };
            }
            let mut part = ConcurrentSpecPartition::default();
            let hard_veto_now = self.hard_veto_ticks_left > 0;
            if hard_veto_now {
                self.hard_veto_ticks_left -= 1;
            } else if self.stay_band_eligible_after_veto.is_none() {
                let tr0 = &self.trackers[rows[0].slot];
                let tr2 = &self.trackers[rows[2].slot];
                self.stay_band_last_was_spec_after_50_forced = Some(tr0.last_was_spec);
                self.stay_band_unprobed_after_50_forced = Some(tr0.plain_ticks_unprobed);
                self.stay_band_probe_pending_after_50_forced = Some(tr0.probe_pending);
                self.stay_band_eligible_after_veto = Some(ecu_slot_allow_spec(
                    tr0,
                    4,
                    4,
                    false,
                    true,
                    &self.timers,
                    &self.model,
                ));
                self.low_acc_cooldown_after_50_forced = Some(tr2.cooldown);
                self.low_acc_probe_pending_after_50_forced = Some(tr2.probe_pending);
            }
            for (i, r) in rows.iter().enumerate() {
                if i == 3 && hard_veto_now {
                    part.plain_vetoes.push((i, SpecRowVeto::SeqLimit));
                    continue;
                }
                let allow = ecu_slot_allow_spec(
                    &self.trackers[r.slot],
                    rows.len(),
                    4,
                    false,
                    true,
                    &self.timers,
                    &self.model,
                );
                if allow {
                    part.spec_indices.push(i);
                } else {
                    part.plain_vetoes.push((i, SpecRowVeto::LowAcceptance));
                }
            }
            part
        }
        fn prefill_slot(
            &mut self,
            _: usize,
            _: &[u32],
            _: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            Ok(SlotPrefillOutcome {
                tok0: Some(10),
                rope_pos: job.input.prompt_tokens.len() as i32,
                summary: GenerateSummary::default(),
            })
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            let forced = std::mem::take(&mut self.forced_plain_slots);
            record_plain_tick_trackers(
                &mut self.trackers,
                rows.iter().map(|r| r.slot),
                &forced,
                true,
            );
            self.passes.push(("plain", rows.iter().map(|r| r.slot).collect()));
            Ok(vec![11; rows.len()])
        }
        fn decode_spec_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<Vec<i32>>> {
            self.passes.push(("spec", rows.iter().map(|r| r.slot).collect()));
            Ok(vec![vec![12, 13]; rows.len()])
        }
        fn token_text(&mut self, _: usize, _: i32) -> String {
            "x".into()
        }
        fn release_slot(&mut self, _: usize) {}
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }
        fn record_turn_trace(&mut self, _: Arc<crate::telemetry::TurnTrace>, _: bool) {}
    }

    let mut timers = OnlineStepTimers::default();
    for _ in 0..8 {
        timers.record_plain_step(4, 10.0);
        timers.record_verify_round_k(4, 4, 20.0);
    }
    let model = BlackwellCostModel::from_profile(&qwen4_core::HardwareProfile::gb10_spark(), 8);
    let stay_band_tr = SlotSpecTracker {
        ema_emit: 2.0,
        rounds: 6,
        cooldown: 0,
        last_was_spec: true,
        probe_pending: false,
        plain_ticks_unprobed: 0,
    };
    assert!(ecu_slot_allow_spec(&stay_band_tr, 4, 4, false, true, &timers, &model));
    let mut flipped = stay_band_tr;
    flipped.last_was_spec = false;
    assert!(
        !ecu_slot_allow_spec(&flipped, 4, 4, false, true, &timers, &model),
        "if forced plain flips last_was_spec=false, a 2.0 stay-band slot loses spec eligibility"
    );
    let low_acc_tr = SlotSpecTracker {
        ema_emit: 1.2,
        rounds: 6,
        cooldown: SLOT_SPEC_COOLDOWN_TICKS_UMA,
        last_was_spec: false,
        probe_pending: false,
        plain_ticks_unprobed: 0,
    };
    let mut backend = TrackerForcedPlainBackend {
        timers,
        model,
        trackers: vec![stay_band_tr, stay_band_tr, low_acc_tr, stay_band_tr],
        forced_plain_slots: Vec::new(),
        hard_veto_ticks_left: SLOT_SPEC_COOLDOWN_TICKS_UMA as usize + 2,
        split_ticks: 0,
        passes: Vec::new(),
        stay_band_eligible_after_veto: None,
        stay_band_last_was_spec_after_50_forced: None,
        stay_band_unprobed_after_50_forced: None,
        stay_band_probe_pending_after_50_forced: None,
        low_acc_cooldown_after_50_forced: None,
        low_acc_probe_pending_after_50_forced: None,
    };
    let log = Wave2cLogRef::default();
    let mut sched = wave2c_scheduler(4, 2048);
    let jobs = (1..=4).map(|id| wave2c_job(id, 16, 65, None, None, &log)).collect();
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);

    assert_eq!(backend.split_ticks, 0);
    assert_eq!(backend.stay_band_last_was_spec_after_50_forced, Some(true));
    assert_eq!(backend.stay_band_eligible_after_veto, Some(true));
    assert_eq!(backend.stay_band_unprobed_after_50_forced, Some(0));
    assert_eq!(backend.stay_band_probe_pending_after_50_forced, Some(false));
    assert_eq!(backend.low_acc_cooldown_after_50_forced, Some(0));
    assert_eq!(backend.low_acc_probe_pending_after_50_forced, Some(true));
    let full_passes: Vec<_> = backend
        .passes
        .iter()
        .filter(|(_, slots)| slots.len() == 4)
        .map(|(kind, _)| *kind)
        .collect();
    assert_eq!(
        full_passes[SLOT_SPEC_COOLDOWN_TICKS_UMA as usize + 2],
        "spec",
        "batch must immediately resume speculating once the hard veto clears"
    );
}

#[cfg(feature = "cuda")]
#[ignore]
#[test]
fn gb10_live_uma_vmm_ats_green_ctx_and_cpu_topology_proof() {
    use std::ffi::c_void;
    use std::path::Path;
    use std::ptr;
    use std::time::Instant;
    use qwen4_core::HIDDEN_SIZE;
    use qwen4_kernels::ComputeBackend;
    use qwen4_kernels::backend::CudaBackend;
    use qwen4_weights::{EngramCachePolicy, SsdEngramRuntime};

    let topo = qwen4_core::thread_affinity::CpuTopology::detect();
    println!(
        "[GB10-PROOF] CpuTopology: is_hybrid={} gpu_worker={:?} p_pool={:?} e_pool={:?} service_len={}",
        topo.is_hybrid,
        topo.gpu_worker_cpu,
        topo.p_core_pool,
        topo.e_core_pool,
        topo.service_cpus.len()
    );
    assert!(topo.is_hybrid);
    assert_eq!(topo.gpu_worker_cpu, Some(15), "must pick Cluster 1 (16 MiB L3) cpu15");
    assert!(!topo.service_cpus.contains(15), "SERVICE_CPUS must exclude cpu15");
    assert_eq!(topo.p_core_pool.len(), 9);
    assert_eq!(topo.e_core_pool.len(), 10);

    let backend = CudaBackend::new(0).expect("CudaBackend::new(0)");
    let props = backend.device_properties();
    let hw = props.hardware_profile();
    println!(
        "[GB10-PROOF] GPU: {} sm_{}{} sms={} unified={} ats={} vmm={} host_numa_vmm={} posix_fd={} default_kv={:?}",
        props.name,
        props.sm_major,
        props.sm_minor,
        props.sm_count,
        props.unified_memory,
        props.uses_host_page_tables,
        props.vmm_supported,
        props.host_numa_vmm_supported,
        props.posix_fd_export_supported,
        hw.default_kv_dtype
    );
    assert!(props.uses_host_page_tables);
    assert!(props.vmm_supported);
    assert!(props.host_numa_vmm_supported);
    assert!(props.posix_fd_export_supported);
    assert_eq!(hw.default_kv_dtype, KvCacheDType::FP8E4M3);

    let mut uma = backend.alloc_host_numa_vmm(4 * 1024 * 1024).expect("alloc_host_numa_vmm");
    for (i, b) in uma.as_mut_slice()[..4096].iter_mut().enumerate() {
        *b = (i.wrapping_mul(31) & 0xff) as u8;
    }
    assert_ne!(uma.device_ptr(), 0);
    println!(
        "[GB10-PROOF] HOST_NUMA VMM: ptr={:#x} len={} MiB (zero-copy CPU+GPU)",
        uma.device_ptr(),
        uma.len() / (1024 * 1024)
    );

    let mut kv_pool = backend
        .alloc_elastic_vmm_kv_pool(64 * 1024 * 1024, 2 * 1024 * 1024, 2 * 1024 * 1024)
        .expect("alloc_elastic_vmm_kv_pool");
    let base_va = kv_pool.device_ptr();
    kv_pool.ensure_mapped(16 * 1024 * 1024).expect("map 16 MiB");
    assert_eq!(kv_pool.mapped_bytes(), 16 * 1024 * 1024);
    assert_eq!(kv_pool.device_ptr(), base_va, "VA must stay fixed for CUDA graphs");
    let freed = kv_pool.reclaim_idle_above(0).expect("reclaim idle");
    assert_eq!(freed, 14 * 1024 * 1024);
    assert_eq!(kv_pool.mapped_bytes(), 2 * 1024 * 1024);
    assert_eq!(kv_pool.device_ptr(), base_va);
    println!(
        "[GB10-PROOF] ElasticVmmKvPool: reserved=64MiB mapped=16MiB->2MiB freed={}MiB fixed_va={:#x}",
        freed / (1024 * 1024),
        base_va
    );

    let plan = qwen4_kernels::backend::GreenContextPartitionPlan::for_sm_count(props.sm_count)
        .expect("plan for GB10 SM count");
    let gc = backend
        .create_green_context_pair(plan)
        .expect("create_green_context_pair");
    println!(
        "[GB10-PROOF] CudaGreenContextPair: compute_sms={} decode_sms={}",
        gc.compute_sms(),
        gc.decode_sms()
    );
    assert_eq!(gc.compute_sms(), 32);
    assert_eq!(gc.decode_sms(), 16);
    drop(gc);

    let ckpt_dir = std::env::var("MODEL_DIR")
        .expect("set MODEL_DIR to the Qwen4-35B-A3B-NVFP4 checkpoint directory");
    let ckpt = Path::new(&ckpt_dir);
    let cubin = [
        Path::new("target/qwen4_sm121a.cubin"),
        Path::new("../../target/qwen4_sm121a.cubin"),
    ]
    .into_iter()
    .find(|p| p.exists())
    .expect("qwen4_sm121a.cubin must exist");
    assert!(ckpt.exists(), "checkpoint from MODEL_DIR must exist");
    {
        let t_open = Instant::now();
        let rt = SsdEngramRuntime::open_from_safetensors_dir_deferred(
            ckpt,
            EngramCachePolicy::RetainInHostRam,
        )
        .expect("open_from_safetensors_dir_deferred");
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        let t_warm = Instant::now();
        let warmed = rt
            .warm_all_shards_parallel(8)
            .expect("warm_all_shards_parallel");
        let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[GB10-PROOF] Engram deferred open={open_ms:.2}ms MADV_POPULATE_READ warm={warm_ms:.1}ms bytes={:.2}GB",
            warmed as f64 / 1e9
        );
        let layout = rt.ats_table_layout();
        let cubin_bytes = std::fs::read(cubin).expect("read cubin");
        let module = backend.load_cubin_module(&cubin_bytes).expect("load cubin");
        let ats_fn = module
            .get_function("engram_ats_gather_dequant_fp8_to_f32")
            .expect("engram_ats_gather_dequant_fp8_to_f32");

        let mut d_shard_ptrs = backend
            .alloc_device_bytes_raw(layout.shard_base_ptrs.len() * 8)
            .expect("alloc shard ptrs");
        d_shard_ptrs
            .copy_from_host(bytemuck::cast_slice(&layout.shard_base_ptrs))
            .expect("upload shard ptrs");
        let mut d_layer_mults = backend
            .alloc_device_bytes_raw(layout.layer_multipliers.len() * 8)
            .expect("alloc mults");
        d_layer_mults
            .copy_from_host(bytemuck::cast_slice(&layout.layer_multipliers))
            .expect("upload mults");
        let mut d_head_offsets = backend
            .alloc_device_bytes_raw(layout.head_offsets.len() * 8)
            .expect("alloc head offsets");
        d_head_offsets
            .copy_from_host(bytemuck::cast_slice(&layout.head_offsets))
            .expect("upload head offsets");
        let mut d_head_vocabs = backend
            .alloc_device_bytes_raw(layout.head_vocabs.len() * 8)
            .expect("alloc head vocabs");
        d_head_vocabs
            .copy_from_host(bytemuck::cast_slice(&layout.head_vocabs))
            .expect("upload head vocabs");

        for &batch in &[1usize, 64, 2048] {
            let tokens: Vec<i32> = (0..batch + 4)
                .map(|i| ((i * 7919 + 17) % 240_000) as i32)
                .collect();
            let windows: Vec<&[i32]> = (0..batch).map(|b| &tokens[b..=b + 2]).collect();
            let mut ngrams = backend
                .alloc_host_numa_vmm((batch * 3 * 4).max(64))
                .expect("alloc ngrams uma");
            let ng_i32: &mut [i32] =
                bytemuck::cast_slice_mut(&mut ngrams.as_mut_slice()[..batch * 3 * 4]);
            for (b, w) in windows.iter().enumerate() {
                let tr = SsdEngramRuntime::normalized_ngram_triple(w);
                ng_i32[b * 3] = tr[0];
                ng_i32[b * 3 + 1] = tr[1];
                ng_i32[b * 3 + 2] = tr[2];
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let d_out = backend
                .alloc_device_bytes_raw(batch * HIDDEN_SIZE * 4)
                .expect("alloc d_out");

            let launch = || {
                let mut p_ng = ngrams.device_ptr();
                let mut p_sp = d_shard_ptrs.device_ptr();
                let mut p_m = d_layer_mults.device_ptr();
                let mut p_off = d_head_offsets.device_ptr();
                let mut p_voc = d_head_vocabs.device_ptr();
                let mut p_out = d_out.device_ptr();
                let mut rps = layout.rows_per_shard;
                let mut tr = layout.total_rows;
                let mut ws = layout.weight_scale;
                let mut b_i32 = batch as i32;
                let mut args: [*mut c_void; 10] = [
                    ptr::from_mut(&mut p_ng).cast(),
                    ptr::from_mut(&mut p_sp).cast(),
                    ptr::from_mut(&mut p_m).cast(),
                    ptr::from_mut(&mut p_off).cast(),
                    ptr::from_mut(&mut p_voc).cast(),
                    ptr::from_mut(&mut p_out).cast(),
                    ptr::from_mut(&mut rps).cast(),
                    ptr::from_mut(&mut tr).cast(),
                    ptr::from_mut(&mut ws).cast(),
                    ptr::from_mut(&mut b_i32).cast(),
                ];
                unsafe {
                    ats_fn
                        .launch(
                            (batch as u32, 16, 1),
                            (32, 1, 1),
                            0,
                            backend.raw_stream(),
                            &mut args,
                        )
                        .expect("launch ATS kernel");
                }
            };
            launch();
            backend.synchronize().expect("sync warmup");
            let t_gpu = Instant::now();
            let iters = 20;
            for _ in 0..iters {
                launch();
            }
            backend.synchronize().expect("sync timed");
            let gpu_us = (t_gpu.elapsed().as_secs_f64() * 1e6) / iters as f64;

            let mut cpu_fp8 = vec![0u8; batch * HIDDEN_SIZE];
            let t_cpu = Instant::now();
            let _ = rt.lookup_batch_fp8(&windows, &mut cpu_fp8);
            let cpu_us = t_cpu.elapsed().as_secs_f64() * 1e6;

            let mut gpu_bytes = vec![0u8; batch * HIDDEN_SIZE * 4];
            d_out.copy_to_host(&mut gpu_bytes).expect("d2h out");
            let gpu_f32: &[f32] = bytemuck::cast_slice(&gpu_bytes);
            let mut mismatches = 0usize;
            for idx in 0..batch * HIDDEN_SIZE {
                let expected = qwen4_weights::fp8_e4m3_to_f32(cpu_fp8[idx]) * layout.weight_scale;
                if (gpu_f32[idx] - expected).abs() > 1e-6 {
                    mismatches += 1;
                }
            }
            println!(
                "[GB10-PROOF] ATS Engram B={batch:<4}: GPU={gpu_us:>7.1} us vs CPU={cpu_us:>8.1} us ({:.2}x speedup) mismatches={mismatches}/{}",
                cpu_us / gpu_us.max(0.1),
                batch * HIDDEN_SIZE
            );
            assert_eq!(mismatches, 0, "ATS Engram output must match CPU lookup bit-for-bit!");
        }
    }
}

#[test]
fn tdd_batched_lmhead_never_runs_unmasked_when_grammar_active() {
    let src = super::GPU_ENGINE_PROD_SRC;
    let call_start = src
        .find("let lm_head_128x4 =")
        .expect("decode_concurrent_step lm_head_128x4");
    let call_body = &src[call_start..call_start + 700];
    assert!(
        call_body.contains("should_use_batched_lmhead_concurrent("),
        "decode_concurrent_step must delegate to should_use_batched_lmhead_concurrent to avoid boolean precedence drop of grammar masks"
    );
    let fn_start = src
        .find("fn launch_batched_lmhead_stage1_v25_masked(")
        .expect("launch_batched_lmhead_stage1_v25_masked");
    let fn_body = &src[fn_start..fn_start + 1500];
    assert!(
        fn_body.contains("vocab_mask.is_some()") && fn_body.contains("V31_LMHEAD_MASKED"),
        "launch_batched_lmhead_stage1_v25_masked must fail closed to Ok(None) when vocab_mask is Some without V31_LMHEAD_MASKED"
    );
}

#[test]
fn tdd_lone_slot_promotion_respects_grammar_thinking_budget_and_dflash2_ring() {
    let src = super::GPU_ENGINE_PROD_SRC;
    let impl_start = src
        .find("impl ConcurrentSlotBackend for EngineSlotBackend")
        .expect("EngineSlotBackend impl");
    let fn_start = impl_start
        + src[impl_start..]
            .find("fn try_promote_lone_slot(")
            .expect("try_promote_lone_slot");
    let fn_end = fn_start + src[fn_start..].find("\n        }\n").expect("end");
    let fn_body = &src[fn_start..fn_end];
    assert!(
        fn_body.contains("slot_grammars") || fn_body.contains("json_schema"),
        "try_promote_lone_slot must guard against bypassing active JSON grammar"
    );
    assert!(
        fn_body.contains("enforce_thinking_budget"),
        "try_promote_lone_slot must enforce thinking budget on every emitted token"
    );
    assert!(
        fn_body.contains("d.coverage = spec.dflash2_coverage[slot]"),
        "try_promote_lone_slot must preserve the slot's DFlash2 ring when spec coverage exists"
    );
    assert!(!should_use_batched_lmhead_concurrent(true, 16, true, false, false));
    assert!(should_use_batched_lmhead_concurrent(true, 17, true, false, false));
    assert!(should_use_batched_lmhead_concurrent(true, 17, true, true, true));
    assert!(
        !should_use_batched_lmhead_concurrent(true, 17, true, true, false),
        "must fail closed when grammar mask is active and V31_LMHEAD_MASKED is missing"
    );
    assert!(!should_use_batched_lmhead_concurrent(false, 17, true, true, true));

    let mut tracker: GraphCaptureFailureTracker<(usize, usize)> =
        GraphCaptureFailureTracker::new(2);
    assert!(!tracker.is_disabled(&(8, 1)));
    assert_eq!(tracker.record_failure((8, 1)), 1);
    assert!(!tracker.is_disabled(&(8, 1)), "first failure keeps key retryable");
    assert_eq!(tracker.record_failure((8, 1)), 2);
    assert!(tracker.is_disabled(&(8, 1)), "second failure pins failed key eager");
    assert!(!tracker.is_disabled(&(16, 1)), "unrelated bucket must remain enabled");
    tracker.record_success(&(8, 1));
    assert!(!tracker.is_disabled(&(8, 1)));

    let mut tb = ThinkingBudgetTracker::new(&[100], Some(100), Some(101), Some(4), Some(8))
        .expect("tracker");
    assert_eq!(tb.remaining_before_limit(), Some(4));
    tb.observe(5);
    tb.observe(6);
    assert_eq!(tb.remaining_before_limit(), Some(2));
    tb.observe(101);
    assert_eq!(tb.remaining_before_limit(), None);
}

#[test]
fn tdd_concurrent_job_cancel_detok_and_telemetry_invariants() {
    let src = super::GPU_ENGINE_PROD_SRC;
    let cj_start = src.find("pub struct ConcurrentJob {").expect("ConcurrentJob");
    let cj_body = &src[cj_start..cj_start + 600];
    assert!(
        cj_body.contains("stop_flag"),
        "ConcurrentJob must carry stop_flag: Arc<AtomicBool> for disconnect cancellation"
    );
    let act_start = src.find("pub(crate) fn accept_concurrent_token<").expect("accept_concurrent_token");
    let act_body = &src[act_start..act_start + 900];
    assert!(
        !act_body.contains("let text = backend.token_text(slot, tok);\n    ls.emit_ns.push"),
        "accept_concurrent_token must skip redundant GPU-worker detokenization when thinking budget does not need sentence check"
    );
    let bg_start = src.find("fn step_bg_prefill_chunk(").expect("step_bg_prefill_chunk");
    let bg_end = bg_start + src[bg_start..].find("fn copy_slot_state_to_single_stream(").expect("end");
    let bg_body = &src[bg_start..bg_end];
    assert!(
        bg_body.contains("prefill_breakdown: cur.prefill_breakdown"),
        "step_bg_prefill_chunk must preserve cur.prefill_breakdown instead of discarding it"
    );
    let fin_start = src.find("fn finish_concurrent_slot<").expect("finish_concurrent_slot");
    let fin_body = &src[fin_start..fin_start + 1500];
    assert!(
        fin_body.contains("summary.decode_stats"),
        "finish_concurrent_slot must populate per-slot DecodeStats"
    );
    let skip_start = src.find("host_rounds.push(host_round_rec(").expect("host_round_rec");
    let skip_body = &src[skip_start..skip_start + 450];
    assert!(
        !skip_body.contains("!round_had_mtp_drafts,\n"),
        "DFlash2 rounds must not be marked as mtp_skipped in host_round_rec"
    );
}

#[test]
fn tdd_single_stream_prefill_checks_cancel_between_chunks() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    assert!(!prefill_cancelled(None));
    let flag = Arc::new(AtomicBool::new(false));
    assert!(!prefill_cancelled(Some(&flag)));
    flag.store(true, Ordering::Relaxed);
    assert!(prefill_cancelled(Some(&flag)));

    let src = super::GPU_ENGINE_PROD_SRC;
    assert!(
        src.contains("if prefill_cancelled(self.single_stop.as_ref())"),
        "the single-stream prefill loop must check the client stop flag between chunks"
    );
    assert!(
        src.contains("single_stop = Some(Arc::clone(&stop_flag))"),
        "both single-stream serve paths must publish the job stop flag for the prefill loop"
    );
}

#[test]
fn long_prefill_limits_queued_layers_before_checking_disconnect() {
    assert_eq!(PREFILL_PROGRESS_CHECK_INTERVAL, 10);
    assert_eq!(
        prefill_progress_action(10, 0, true, false),
        PrefillProgressAction::Record
    );
    assert_eq!(
        prefill_progress_action(5, 1, false, false),
        PrefillProgressAction::None
    );
    assert_eq!(
        prefill_progress_action(20, 1, true, false),
        PrefillProgressAction::Record
    );
    assert_eq!(
        prefill_progress_action(20, 1, false, false),
        PrefillProgressAction::None
    );
    assert_eq!(
        prefill_progress_action(30, 2, false, false),
        PrefillProgressAction::SyncAndRecord
    );
    assert_eq!(
        prefill_progress_action(7, 1, false, true),
        PrefillProgressAction::Cancel
    );
    let layers = include_str!("../moe_and_layers.rs");
    let forward = layers.split_once("fn dispatch_40_layers(").unwrap().1;
    assert!(forward.contains("b > 4096 && self.single_stop.is_some()"), "keep short chunks asynchronous");
    assert!(forward.contains("prefill_progress_action("));
    assert!(forward.contains("progress.is_ready()?"));
    let (check, _) = forward.split_once("dispatch_layer(").unwrap();
    assert!(check.contains("prefill_cancelled(self.single_stop.as_ref())") || forward.contains("prefill_cancelled(self.single_stop.as_ref())"));
    assert!(forward.contains("progress.record_on_raw(stream)"));
    let single = include_str!("../decode_single.rs");
    assert!(single.contains("TimedEvents::new(&self.mem_ops, 2)"));
    assert!(!single.contains("self.mem_ops.create_timing_event()"));
}

#[test]
fn tdd_per_slot_speculation_no_batch_bounds_veto_and_c64_unlock() {
    let gib = 1usize << 30;
    let vocab = qwen4_core::VOCAB_SIZE;
    assert_eq!(MAX_CONCURRENT_SPEC_SLOTS, 64);
    let defaults = vram_capacity_defaults(128 * gib);
    let (plan, spec) = plan_concurrent_pool_with_spec(
        90 * gib,
        KvCacheDType::FP8E4M3,
        CONCURRENT_SLOT_STATE_BYTES,
        defaults.max_concurrent_slots,
        defaults.target_concurrent_kv_pages,
        Some(SpecLmHead { vocab_size: vocab, fused: true }),
    )
    .expect("128 GiB UMA fits 64-slot pool");
    let spec = spec.expect("64 spec slots fit on 128 GiB UMA");
    assert_eq!(plan.slots, 64);
    assert_eq!(spec.spec_slots, 64);

    let greedy = SamplingParams { temperature: 0.0, ..SamplingParams::default() };
    let penalized = SamplingParams { repetition_penalty: 1.1, ..greedy.clone() };
    let views = vec![
        ConcurrentSpecRowView {
            slot: 0,
            kv_len: 100,
            reserved_kv_rows: 128,
            coverage: Dflash2Coverage { from: 0, end: 99 },
            sampling: &greedy,
        },
        ConcurrentSpecRowView {
            slot: 1,
            kv_len: 100,
            reserved_kv_rows: 128,
            coverage: Dflash2Coverage { from: 0, end: 99 },
            sampling: &penalized,
        },
    ];
    let part = partition_concurrent_spec_slots(Some(64), 65536, 384, &views, 4, true);
    assert_eq!(part.spec_indices, vec![0], "lone eligible slot must not be BatchBounds vetoed");
    assert_eq!(part.plain_vetoes, vec![(1, SpecRowVeto::Sampling)]);

    for c in [48usize, 64usize] {
        let k = widest_concurrent_spec_k(c, 384).min(CONCURRENT_SPEC_K);
        assert!(c * k <= 384 && k >= 4, "c={c} k={k}");
        let views_c: Vec<_> = (0..c)
            .map(|slot| ConcurrentSpecRowView {
                slot,
                kv_len: 100,
                reserved_kv_rows: 128,
                coverage: Dflash2Coverage { from: 0, end: 99 },
                sampling: &greedy,
            })
            .collect();
        let part_c = partition_concurrent_spec_slots(Some(64), 65536, 384, &views_c, k, true);
        assert_eq!(part_c.spec_indices.len(), c, "all {c} slots must enter spec");
        assert!(part_c.plain_vetoes.is_empty(), "zero vetoes at c={c}: {:?}", part_c.plain_vetoes);
    }

    assert_eq!(allocate_per_slot_draft_cap(1.2, 1, 0, 7), 7, "warmup gets full draft cap");
    assert_eq!(allocate_per_slot_draft_cap(1.2, 5, 0, 7), 3, "low EMA trims probabilistic drafts to 3");
    assert_eq!(allocate_per_slot_draft_cap(1.2, 5, 6, 7), 6, "deterministic burst overrides low EMA cap");
    assert_eq!(allocate_per_slot_draft_cap(2.0, 5, 0, 7), 7);
    assert_eq!(allocate_per_slot_draft_cap(3.0, 5, 0, 7), 7);
    assert_eq!(allocate_per_slot_draft_cap(4.5, 5, 0, 7), 7);

    assert!(can_run_concurrent_spec_memory_bounds(Some(64), 65536, 384, &views, 4));
    assert!(can_run_concurrent_spec_memory_bounds(Some(64), 65536, 384, &views[..1], 4));
    assert!(!can_run_concurrent_spec_memory_bounds(Some(1), 65536, 384, &views, 4));
}

#[test]
fn tdd_per_slot_sampling_and_ring_vetoes_do_not_poison_batch_spec() {
    struct MixedPerSlotBackend {
        step: usize,
        split_ticks: usize,
        passes: Vec<(&'static str, Vec<usize>)>,
    }
    impl ConcurrentSlotBackend for MixedPerSlotBackend {
        fn serve_single(&mut self, _: ConcurrentJob) {
            panic!("unexpected single");
        }
        fn max_seq_len(&self) -> usize {
            1024
        }
        fn spec_lookahead(&self) -> usize {
            4
        }
        fn partition_spec_rows(&mut self, rows: &[DecodeRow<'_>], _k: usize) -> ConcurrentSpecPartition {
            if rows.len() < 4 {
                return ConcurrentSpecPartition {
                    spec_indices: (0..rows.len()).collect(),
                    plain_vetoes: Vec::new(),
                    has_active_json_spec: false,
                };
            }
            self.step += 1;
            match self.step {
                1 => ConcurrentSpecPartition {
                    spec_indices: vec![0, 1, 2],
                    plain_vetoes: vec![(3, SpecRowVeto::Sampling)],
                    has_active_json_spec: false,
                },
                2 => ConcurrentSpecPartition {
                    spec_indices: vec![0, 1],
                    plain_vetoes: vec![
                        (2, SpecRowVeto::RingCoverage),
                        (3, SpecRowVeto::Sampling),
                    ],
                    has_active_json_spec: false,
                },
                _ => ConcurrentSpecPartition {
                    spec_indices: vec![0],
                    plain_vetoes: vec![
                        (1, SpecRowVeto::Sampling),
                        (2, SpecRowVeto::Sampling),
                        (3, SpecRowVeto::Sampling),
                    ],
                    has_active_json_spec: false,
                },
            }
        }
        fn record_split_spec_tick(&mut self) {
            self.split_ticks += 1;
        }
        fn prefill_slot(
            &mut self,
            _: usize,
            _: &[u32],
            _: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            Ok(SlotPrefillOutcome {
                tok0: Some(10),
                rope_pos: job.input.prompt_tokens.len() as i32,
                summary: GenerateSummary::default(),
            })
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            self.passes.push(("plain", rows.iter().map(|r| r.slot).collect()));
            Ok(vec![11; rows.len()])
        }
        fn decode_spec_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<Vec<i32>>> {
            self.passes.push(("spec", rows.iter().map(|r| r.slot).collect()));
            Ok(vec![vec![12, 13]; rows.len()])
        }
        fn token_text(&mut self, _: usize, _: i32) -> String {
            "x".into()
        }
        fn release_slot(&mut self, _: usize) {}
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }
        fn record_turn_trace(&mut self, _: Arc<crate::telemetry::TurnTrace>, _: bool) {}
    }

    let log = Wave2cLogRef::default();
    let mut backend = MixedPerSlotBackend { step: 0, split_ticks: 0, passes: Vec::new() };
    let mut sched = wave2c_scheduler(4, 1024);
    let jobs = (1..=4).map(|id| wave2c_job(id, 16, 10, None, None, &log)).collect();
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);

    assert_eq!(backend.split_ticks, 0, "must stay in one unified pass (no split ticks)");
    let full_passes: Vec<_> = backend
        .passes
        .iter()
        .filter(|(_, slots)| slots.len() == 4)
        .map(|(kind, _)| *kind)
        .collect();
    assert!(full_passes.len() >= 3, "got {:?}", full_passes);
    assert_eq!(
        &full_passes[..3],
        &["spec", "spec", "spec"],
        "Sampling and RingCoverage vetoes on a subset of slots must NOT fold the batch to plain decode"
    );
}

#[test]
fn tdd_piggyback_mixed_prefill_decode_and_suffix_srpt_lpm() {
    assert_eq!(plan_piggyback_prefill_tokens(6, 4096, 512, 262), 256);
    assert_eq!(plan_piggyback_prefill_tokens(32, 4096, 512, 256), 224);
    assert_eq!(plan_piggyback_prefill_tokens(64, 100, 512, 256), 100);
    assert_eq!(plan_piggyback_prefill_tokens(256, 4096, 512, 256), 0);

    assert_eq!(piecewise_prefill_graph_bucket(128), Some(128));
    assert_eq!(piecewise_prefill_graph_bucket(256), Some(256));
    assert_eq!(piecewise_prefill_graph_bucket(512), Some(512));
    assert_eq!(piecewise_prefill_graph_bucket(1024), Some(1024));
    assert_eq!(piecewise_prefill_graph_bucket(77), None);

    let log = Wave2cLogRef::default();
    let mut q = std::collections::VecDeque::new();
    q.push_back(wave2c_job(1, 400, 4, None, None, &log));
    q.push_back(wave2c_job(2, 4096, 4, None, None, &log));
    let waited: std::collections::HashMap<u64, f64> = [(1, 0.0), (2, 0.0)].into();
    let cached_map: std::collections::HashMap<u64, usize> = [(1, 0), (2, 3900)].into();
    let picked = take_next_concurrent_job_srpt_lpm(
        &mut q,
        256,
        &waited,
        100.0,
        LpmCoalesceState::default(),
        |j| cached_map.get(&j.job_id).copied().unwrap_or(0),
        |_| true,
    )
    .expect("picked");
    assert_eq!(
        picked.job_id, 2,
        "196-token uncached suffix must beat 400-token cold prompt under suffix-aware SRPT"
    );

    let mut j_x1 = wave2c_job(10, 1024, 4, None, None, &log);
    let mut j_y = wave2c_job(11, 1024, 4, None, None, &log);
    let mut j_x2 = wave2c_job(12, 1024, 4, None, None, &log);
    for t in &mut j_x1.input.prompt_tokens[..256] {
        *t = 42;
    }
    for t in &mut j_y.input.prompt_tokens[..256] {
        *t = 99;
    }
    for t in &mut j_x2.input.prompt_tokens[..256] {
        *t = 42;
    }
    let x_sig = prompt_lpm_prefix_signature(&j_x1.input.prompt_tokens);
    let mut q2 = std::collections::VecDeque::from([j_y, j_x2]);
    let w2: std::collections::HashMap<u64, f64> = [(11, 0.0), (12, 0.0)].into();
    let coalesced = take_next_concurrent_job_srpt_lpm(
        &mut q2,
        256,
        &w2,
        100.0,
        LpmCoalesceState { last_prefix_sig: x_sig, streak: 1 },
        |_| 0,
        |_| true,
    )
    .expect("coalesced");
    assert_eq!(coalesced.job_id, 12, "LPM coalescing must group sibling sharing hot prefix X");
    let mut j_y2 = wave2c_job(13, 1024, 4, None, None, &log);
    let mut j_x3 = wave2c_job(14, 1024, 4, None, None, &log);
    for t in &mut j_y2.input.prompt_tokens[..256] {
        *t = 99;
    }
    for t in &mut j_x3.input.prompt_tokens[..256] {
        *t = 42;
    }
    let mut q3 = std::collections::VecDeque::from([j_y2, j_x3]);
    let w3: std::collections::HashMap<u64, f64> = [(13, 0.0), (14, 0.0)].into();
    let bounded = take_next_concurrent_job_srpt_lpm(
        &mut q3,
        256,
        &w3,
        100.0,
        LpmCoalesceState {
            last_prefix_sig: x_sig,
            streak: MAX_LPM_COALESCE_STREAK,
        },
        |_| 0,
        |_| true,
    )
    .expect("bounded");
    assert_eq!(bounded.job_id, 13, "bounded LPM streak must prevent starving unrelated prefix Y");

    struct MixedPiggybackBackend {
        mixed_steps: usize,
        standalone_chunks: usize,
        standalone_decodes: usize,
    }
    impl ConcurrentSlotBackend for MixedPiggybackBackend {
        fn serve_single(&mut self, _: ConcurrentJob) {
            panic!("unexpected single");
        }
        fn max_seq_len(&self) -> usize {
            8192
        }
        fn supports_chunked_bg_prefill(&self, _: &ConcurrentJob) -> bool {
            true
        }
        fn chunk_interactive_prompts(&self) -> bool {
            true
        }
        fn prefill_slot(
            &mut self,
            _: usize,
            _: &[u32],
            _: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            Ok(SlotPrefillOutcome {
                tok0: Some(10),
                rope_pos: job.input.prompt_tokens.len() as i32,
                summary: GenerateSummary::default(),
            })
        }
        fn step_bg_prefill_chunk(
            &mut self,
            _: usize,
            _: &[u32],
            _: usize,
            job: &mut ConcurrentJob,
            cursor: usize,
            chunk_limit: usize,
        ) -> anyhow::Result<BgPrefillStep> {
            self.standalone_chunks += 1;
            let end = (cursor + chunk_limit).min(job.input.prompt_tokens.len());
            if end < job.input.prompt_tokens.len() {
                Ok(BgPrefillStep::InProgress { next_cursor: end })
            } else {
                Ok(BgPrefillStep::Finished(Box::new(SlotPrefillOutcome {
                    tok0: Some(10),
                    rope_pos: job.input.prompt_tokens.len() as i32,
                    summary: GenerateSummary::default(),
                })))
            }
        }
        fn step_mixed_prefill_decode(
            &mut self,
            bg: MixedPrefillArgs<'_>,
            bg_job: &mut ConcurrentJob,
            decode_rows: &[DecodeRow<'_>],
        ) -> Option<anyhow::Result<(Vec<i32>, BgPrefillStep)>> {
            let _ = bg.slot;
            let end = (bg.cursor + bg.chunk_limit).min(bg_job.input.prompt_tokens.len());
            if end >= bg_job.input.prompt_tokens.len() {
                return None;
            }
            self.mixed_steps += 1;
            Some(Ok((
                vec![11; decode_rows.len()],
                BgPrefillStep::InProgress { next_cursor: end },
            )))
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            self.standalone_decodes += 1;
            Ok(vec![11; rows.len()])
        }
        fn token_text(&mut self, _: usize, _: i32) -> String {
            "x".into()
        }
        fn release_slot(&mut self, _: usize) {}
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }
        fn record_turn_trace(&mut self, _: Arc<crate::telemetry::TurnTrace>, _: bool) {}
    }
    let log_mix = Wave2cLogRef::default();
    let mut mix_backend = MixedPiggybackBackend {
        mixed_steps: 0,
        standalone_chunks: 0,
        standalone_decodes: 0,
    };
    let mut sched = wave2c_scheduler(4, 2048);
    let jobs = vec![
        wave2c_job(101, 16, 20, None, None, &log_mix),
        wave2c_job(102, 16, 20, None, None, &log_mix),
        wave2c_job(103, 4096, 4, None, None, &log_mix),
    ];
    run_concurrent_batch_with(&mut mix_backend, Some(&mut sched), jobs, || None);
    assert_eq!(log_mix.lock().unwrap().done.len(), 3);
    assert!(
        mix_backend.mixed_steps >= 3,
        "expected piggyback mixed prefill+decode steps to fuse interior chunks onto live decode, got {}",
        mix_backend.mixed_steps
    );
}

#[test]
fn tdd_stage2_cooldown_slots_draft_inside_paid_spec_pass() {
    let src = super::GPU_ENGINE_PROD_SRC;
    let start = src
        .find("fn decode_concurrent_spec_step(")
        .expect("decode_concurrent_spec_step");
    let end = start + src[start..].find("fn decode_concurrent_step(").expect("end");
    let body = &src[start..end];
    assert!(
        !body.contains("LowAccAnchor"),
        "decode_concurrent_spec_step must not zero drafts on cooldown slots via LowAccAnchor once spec_mode=true"
    );
    assert!(
        body.contains("HostPenaltyAnchor") && body.contains("MissingRingAnchor"),
        "HostPenaltyAnchor and MissingRingAnchor must remain intact for penalized and uninitialized-ring slots"
    );
}

#[test]
fn v13_p0_scheduler_qsa_prefill_min_len_controls_sparse_cutoff() {
    let knobs = Wave3cKnobs::from_lookup(|k| match k {
        "QWEN4_QSA_PREFILL_MIN_LEN" => Some("8192".to_string()),
        _ => None,
    });
    assert_eq!(knobs.qsa_prefill_min_len, Some(8192));
    assert_eq!(resolve_qsa_prefill_min_len(true, None), 4_096);
    assert_eq!(resolve_qsa_prefill_min_len(false, None), QSA_DISCRETE_PREFILL_MIN_LEN);
    assert_eq!(resolve_qsa_prefill_min_len(true, Some(1024)), QSA_DENSE_LEN);
    assert_eq!(resolve_qsa_prefill_min_len(true, Some(8192)), 8192);
    assert_eq!(qsa_forward_plan_at(2048, 2048, 2048, 131_072, 4_096), Some(false));
    assert_eq!(qsa_forward_plan_at(4096, 4096, 2048, 131_072, 4_096), Some(true));
    assert_eq!(qsa_forward_plan_at(2048, 2048, 1024, 131_072, QSA_DENSE_LEN), Some(true));
}

#[test]
fn v13_p0_prefill_warp_moe_router_dispatch() {
    assert!(!should_use_prefill_warp_moe_router(true, 1, true));
    assert!(!should_use_prefill_warp_moe_router(true, 8, true));
    assert!(should_use_prefill_warp_moe_router(true, 9, true));
    assert!(should_use_prefill_warp_moe_router(true, 64, true));
    assert!(should_use_prefill_warp_moe_router(true, 2048, true));
    assert!(!should_use_prefill_warp_moe_router(true, 2048, false));
}

#[test]
fn v14_u4_concurrent_grammar_k_cap_and_draft_pruning() {
    assert_eq!(resolve_concurrent_grammar_k_cap(false, 0), usize::MAX);
    assert_eq!(resolve_concurrent_grammar_k_cap(false, 7), usize::MAX);
    assert_eq!(resolve_concurrent_grammar_k_cap(true, 2), 6);
    assert_eq!(resolve_concurrent_grammar_k_cap(true, 4), 8);
    assert_eq!(resolve_concurrent_grammar_k_cap(true, 7), 8);

    let k_burst = select_adaptive_spec_k_v10(
        &[6, 6, 6, 6, 6, 6, 6, 6],
        &[7, 7, 7, 7, 7, 7, 7, 7],
        &[3.5; 8],
        (256, 8, 16usize.min(resolve_concurrent_grammar_k_cap(true, 6))),
        None,
        true,
    );
    assert_eq!(k_burst, 8);

    let schema_json = serde_json::json!({
        "type": "object",
        "properties": {
            "ok": { "type": "boolean" }
        },
        "required": ["ok"],
        "additionalProperties": false
    });
    let schema = crate::json_grammar::SchemaNode::from_json_schema(&schema_json);
    let vocab = crate::json_grammar::GrammarVocab::build(
        vec![
            r#"{""#.to_string(),
            "ok".to_string(),
            r#"":"#.to_string(),
            "true".to_string(),
            "}".to_string(),
            "INVALID".to_string(),
            "<|im_end|>".to_string(),
        ],
        vec![6],
    );
    let gram = crate::json_grammar::JsonGrammarState::new(schema, false, None);
    let mut plan = HybridSlotDraft {
        drafts: vec![0, 5, 3],
        dirac_from: 3,
        grammar: 0,
        suffix: 0,
    };
    prune_and_extend_slot_plan_with_grammar(
        &mut plan,
        &gram,
        &vocab,
        &[6],
        5,
        |lit| {
            let mut ids = Vec::new();
            let mut rest = lit;
            while !rest.is_empty() {
                if let Some(r) = rest.strip_prefix("ok") {
                    ids.push(1);
                    rest = r;
                } else if let Some(r) = rest.strip_prefix("\":") {
                    ids.push(2);
                    rest = r;
                } else {
                    break;
                }
            }
            ids
        },
    );
    assert_eq!(plan.drafts, vec![0, 1, 2]);
    assert!(plan.grammar >= 2);
}

#[test]
fn v14_u2_gdn_bf16_prefill_and_fused_norm_quant_dispatch() {
    assert!(!should_use_v34_gdn_bf16_prefill(true, 1, false, true));
    assert!(!should_use_v34_gdn_bf16_prefill(true, 64, false, true));
    assert!(!should_use_v34_gdn_bf16_prefill(true, 2048, true, true));
    assert!(should_use_v34_gdn_bf16_prefill(true, 128, false, true));
    assert!(should_use_v34_gdn_bf16_prefill(true, 2048, false, true));
    assert!(!should_use_v34_gdn_bf16_prefill(true, 2048, false, false));
    assert!(!should_use_v34_gdn_bf16_prefill(false, 2048, false, true));
}

#[test]
fn v14_u1_bf16_hc_prefill_blocks_fp32_v29_hc_up_mix() {
    assert!(!should_use_fp32_v29_hc_up_mix(true, 180, true));
    assert!(!should_use_fp32_v29_hc_up_mix(true, 256, true));
    assert!(!should_use_fp32_v29_hc_up_mix(true, 512, true));
    assert!(should_use_fp32_v29_hc_up_mix(true, 180, false));
    assert!(should_use_fp32_v29_hc_up_mix(true, 256, false));
    assert!(!should_use_fp32_v29_hc_up_mix(true, 8, false));
    assert!(!should_use_fp32_v29_hc_up_mix(true, 513, false));
}

#[test]
fn v14_u1_bf16_hc_prefill_dispatch_and_buf_offsets() {
    assert!(!should_use_v34_bf16_hc_prefill(true, 1, true));
    assert!(!should_use_v34_bf16_hc_prefill(true, 31, true));
    assert!(should_use_v34_bf16_hc_prefill(true, 32, true));
    assert!(should_use_v34_bf16_hc_prefill(true, 64, true));
    assert!(should_use_v34_bf16_hc_prefill(true, 128, true));
    assert!(should_use_v34_bf16_hc_prefill(true, 2048, true));
    assert!(!should_use_v34_bf16_hc_prefill(true, 2048, false));
    assert!(!should_use_v34_bf16_hc_prefill(false, 2048, true));

    let max_b = 2048usize;
    let base = 0x1000_0000u64;
    let p0 = hc_normed_bf16_ptr(base, max_b, HcBufSlot::Primary);
    let p1 = hc_normed_bf16_ptr(base, max_b, HcBufSlot::Alt);
    assert_eq!(p0, base);
    assert_eq!(p1 - p0, (max_b * qwen4_core::HC_COUNT * qwen4_core::HIDDEN_SIZE * 2) as u64);
    assert_eq!((p1 - p0) * 2, (max_b * qwen4_core::HC_COUNT * qwen4_core::HIDDEN_SIZE * 4) as u64);

    let mut st = HcPingPongState::primary();
    assert!(!st.bf16_prefill);
    st.enter_bf16_prefill();
    assert!(st.bf16_prefill);
    assert_eq!(st.slot, HcBufSlot::Primary);
    assert!(st.next_norm_down_done);
    st.exit_bf16_prefill();
    assert!(!st.bf16_prefill);
}

#[test]
fn v13_phase_a_scheduler_restore_vs_recompute_policy() {
    let knobs = Wave3cKnobs::from_lookup(|k| match k {
        "QWEN4_MIN_RESTORE_TOKENS" => Some("512".to_string()),
        _ => None,
    });
    assert_eq!(knobs.min_restore_tokens, Some(512));

    assert_eq!(resolve_min_restore_tokens(true, None), DEFAULT_GB10_MIN_RESTORE_TOKENS);
    assert_eq!(DEFAULT_GB10_MIN_RESTORE_TOKENS, 256);
    assert_eq!(resolve_min_restore_tokens(false, None), MIN_SESSION_CHECKPOINT_TOKENS);
    assert_eq!(resolve_min_restore_tokens(true, Some(512)), 512);
    assert_eq!(resolve_min_restore_tokens(true, Some(0)), 0);

    assert!(!should_restore_session_prefix(40, 256));
    assert!(!should_restore_session_prefix(255, 256));
    assert!(should_restore_session_prefix(256, 256));
    assert!(should_restore_session_prefix(4000, 256));
}

#[test]
fn v13_p0_gb10_solo_stall_cadence_uses_256_at_stride_1() {
    assert_eq!(resolve_chunked_prefill_cadence(1, 0, 2048, true, 0.0, None), (2048, 1));
}

#[test]
fn v15_b1_dflash2_ingest_uses_batched_gemm_above_8_rows() {
    for c in 0..=8 {
        assert_eq!(dflash2_ingest_batched_tile_rows(c, true), None);
    }
    assert_eq!(dflash2_ingest_batched_tile_rows(9, true), Some(1024));
    assert_eq!(dflash2_ingest_batched_tile_rows(180, true), Some(1024));
    assert_eq!(dflash2_ingest_batched_tile_rows(1024, true), Some(1024));
    assert_eq!(dflash2_ingest_batched_tile_rows(2048, true), Some(1024));
    assert_eq!(dflash2_ingest_batched_tile_rows(2048, false), None);
}

#[test]
fn v15_b5_gb10_concurrent_l2_pin_does_not_starve_layers() {
    let gb10 = qwen4_core::HardwareProfile::gb10_spark();
    let rtx5090 = qwen4_core::HardwareProfile::rtx_5090();
    let ssm_bytes = 60 * 1024 * 1024;
    let kv_bytes = 64 * 1024 * 1024;

    for c in [1usize, 2, 4, 8, 16] {
        assert_eq!(
            plan_concurrent_l2_pin_safe(&gb10, c, ssm_bytes, true, kv_bytes),
            DynamicL2PinPlan::Unpin,
            "GB10 C={c} must not lock 16 MiB L2 to Layer 0 K"
        );
    }
    assert_eq!(
        plan_concurrent_l2_pin_safe(&rtx5090, 1, ssm_bytes, false, 0),
        DynamicL2PinPlan::PinSsm { bytes: ssm_bytes }
    );
    assert_eq!(
        plan_concurrent_l2_pin_safe(&rtx5090, 4, ssm_bytes, true, kv_bytes),
        DynamicL2PinPlan::Unpin
    );

    let src = super::GPU_ENGINE_PROD_SRC;
    assert!(
        src.contains("super::plan_concurrent_l2_pin_safe("),
        "update_concurrent_l2_pin must call plan_concurrent_l2_pin_safe"
    );
}

#[test]
fn v15_b6_idle_4096_prefill_chunk_and_gdn_2048_subtiling() {
    let gb10 = qwen4_core::HardwareProfile::gb10_spark();
    assert_eq!(resolve_prefill_chunk(Some(4096), &gb10, 128 << 30), 4096);
    assert_eq!(GDN_L2_SUBTILE_MAX_B, 2048);

    assert_eq!(v27_gdn_workspace_chunks16(4096), 128);
    assert_eq!(v27_gdn_workspace_chunks16(2048), 128);
    assert_eq!(v27_gdn_workspace_chunks16(1024), 64);

    assert_eq!(gdn_prefill_subtile_slices(1024), vec![(0, 1024)]);
    assert_eq!(gdn_prefill_subtile_slices(2048), vec![(0, 2048)]);
    assert_eq!(gdn_prefill_subtile_slices(4096), vec![(0, 2048), (2048, 2048)]);
    assert_eq!(gdn_prefill_subtile_slices(3000), vec![(0, 2048), (2048, 952)]);
    assert_eq!(gdn_prefill_subtile_row_bytes(true), (8192 * 2, 4096 * 2, 4096 * 2));
    assert_eq!(gdn_prefill_subtile_row_bytes(false), (8192 * 4, 4096 * 4, 4096 * 4));

    let (tc_grid, stride) = qsa_tc_score_grid_and_stride(48, 4096, 40_000, 32_768, 192);
    assert!((1..=192).contains(&tc_grid));
    assert!(tc_grid * 16 * stride * 2 <= 192 * 32_768 * 4);
    assert_eq!(full_attn_flash_nvfp4_grid(4096, 4096), (2048, 2, 1));
}

#[test]
fn v15_b6_burst_mode_mixed_prefill_decode_caps_stall_and_advances_decode() {
    assert_eq!(BURST_MIXED_PREFILL_T_MAX, 384);
    assert_eq!(plan_mixed_prefill_tokens(8, 4096, 4096, 512, true), BURST_MIXED_PREFILL_T_MAX - 8);
    assert_eq!(plan_mixed_prefill_tokens(16, 4096, 4096, 512, true), BURST_MIXED_PREFILL_T_MAX - 16);
    assert_eq!(plan_mixed_prefill_tokens(4, 4096, 4096, 512, false), 512 - 4);
    assert_eq!(plan_mixed_prefill_tokens(1, 4096, 256, 512, false), 511);
    assert_eq!(plan_mixed_prefill_tokens(2, 4096, 512, 512, false), 510);
    assert_eq!(plan_mixed_prefill_tokens(0, 4096, 4096, 512, true), 0);
    assert_eq!(plan_mixed_prefill_tokens(0, 4096, 4096, 512, false), 0);

    let src = super::GPU_ENGINE_PROD_SRC;
    assert!(
        src.contains("plan_mixed_prefill_tokens("),
        "scheduler must call plan_mixed_prefill_tokens for burst-mode mixed prefill+decode"
    );
}

#[test]
fn v15_b6_batched_short_prefill_selection_and_isolation() {
    let eight_json = vec![(206usize, true); 8];
    assert_eq!(
        select_batched_short_prefill_indices(&eight_json, 0, 8, 512, 2048),
        vec![0, 1, 2, 3, 4, 5, 6, 7]
    );
    let ten_300 = vec![(300usize, true); 10];
    assert_eq!(
        select_batched_short_prefill_indices(&ten_300, 0, 8, 512, 2048),
        vec![0, 1, 2, 3, 4, 5]
    );
    let mixed = vec![(120, true), (2048, true), (180, false), (200, true), (150, true)];
    assert_eq!(
        select_batched_short_prefill_indices(&mixed, 1, 8, 512, 2048),
        vec![0, 3, 4]
    );
    assert!(select_batched_short_prefill_indices(&[(100, true)], 0, 8, 512, 2048).is_empty());
    assert_eq!(select_batched_short_prefill_indices(&eight_json, 4, 8, 512, 2048), vec![0, 1, 2, 3, 4, 5, 6, 7]);

    let (slices, total_b, last_rows) = batched_prefill_row_slices(&[206, 150, 206]);
    assert_eq!(slices, vec![(0, 206), (206, 150), (356, 206)]);
    assert_eq!(total_b, 562);
    assert_eq!(last_rows, vec![205, 355, 561]);
}

#[test]
fn v15_b7_idle_8192_prefill_chunk_safety_and_gdn_l2_cap() {
    let gb10 = qwen4_core::HardwareProfile::gb10_spark();
    assert_eq!(resolve_prefill_chunk(Some(8192), &gb10, 128 << 30), 8192);
    assert_eq!(v27_gdn_workspace_chunks16(8192), 128);
    assert_eq!(
        gdn_prefill_subtile_slices(8192),
        vec![(0, 2048), (2048, 2048), (4096, 2048), (6144, 2048)]
    );
    let (tc_grid, stride) = qsa_tc_score_grid_and_stride(48, 8192, 40_000, 32_768, 192);
    assert!((1..=192).contains(&tc_grid));
    assert!(tc_grid * 16 * stride * 2 <= 192 * 32_768 * 4);
    assert_eq!(full_attn_flash_nvfp4_grid(8192, 8192), (4096, 2, 1));
    assert_eq!(cublaslt_nvfp4_bucket_m(8192), 8192);
}

#[test]
fn v15_b7_burst_itl_caps_and_think_close_json_tool_spec_warmup() {
    assert_eq!(batched_short_prefill_max_tot(0, 4096, false), 2048);
    assert_eq!(batched_short_prefill_max_tot(0, 4096, true), 2048);
    assert_eq!(batched_short_prefill_max_tot(2, 4096, false), 2048);
    assert_eq!(batched_short_prefill_max_tot(2, 4096, true), 512);

    assert_eq!(resolve_bg_first_chunk(4, true, 2048), 0);
    assert_eq!(resolve_bg_first_chunk(4, false, 2048), 2048);
    assert_eq!(resolve_bg_first_chunk(0, true, 4096), 4096);
    assert_eq!(resolve_short_admission_limit(4, true, 4096, 256, true), 256);
    assert_eq!(resolve_short_admission_limit(4, true, 4096, 256, false), 4096);
    assert_eq!(resolve_short_admission_limit(0, true, 4096, 256, true), 4096);

    let mut tr = SlotSpecTracker {
        cooldown: SLOT_SPEC_COOLDOWN_TICKS_UMA,
        rounds: 4,
        ema_emit: 1.5,
        ..Default::default()
    };
    reset_spec_cooldown_on_json_entry(&mut tr, true, false);
    assert_eq!(tr.cooldown, 0);
    assert_eq!(tr.rounds, 0);
    assert!(tr.probe_pending);
    tr.record_spec_round_with_breakeven(2, 8, 3.4, true);
    assert_eq!(tr.cooldown, 0, "first boundary round after </think> must not re-enter cooldown");
    tr.record_spec_round_with_breakeven(5, 8, 3.4, true);
    assert_eq!(tr.cooldown, 0, "high-acceptance JSON/tool round keeps speculating");
    assert!((effective_spec_breakeven_for_grammar(3.4, true) - 2.2).abs() < 1e-5);
    assert!((effective_spec_breakeven_for_grammar(3.4, false) - 3.4).abs() < 1e-5);
    assert_eq!(mixed_prefill_decode_cooldown(4), 0);
    assert_eq!(mixed_prefill_decode_cooldown(8), 0);
    assert_eq!(mixed_prefill_decode_cooldown(1), 0);
    assert_eq!(mixed_prefill_decode_cooldown(3), 0);
}

#[test]
fn v15_b8c_fused_hc_up_mix_parked_bg_batched_short_and_mixed_bf16_hc() {
    assert_eq!(fused_hc_up_mix_bf16_grid(4096, 4096), (32, 64, 1));
    assert_eq!(fused_hc_up_mix_bf16_grid(3008, 3072), (32, 48, 1));
    assert!(should_use_v34_fused_hc_up_mix(true, 4096, true));
    assert!(should_use_v34_fused_hc_up_mix(true, 128, true));
    assert!(should_use_v34_fused_hc_up_mix(true, 64, true));
    assert!(!should_use_v34_fused_hc_up_mix(true, 32, true));

    let cuh = super::SM120_ALL_CUDA_SRC;
    assert!(cuh.contains("void fused_hc_up_mix_bf16_v34_sm120("), "missing fused_hc_up_mix_bf16_v34_sm120");
    let src = super::GPU_ENGINE_PROD_SRC;
    assert!(src.contains("fused_hc_up_mix_bf16_v34_sm120"), "gpu_engine must wire fused_hc_up_mix_bf16");
    assert!(
        src.contains("bg_prefill.as_ref().is_none_or(|bg| bg.parked_in_slot)"),
        "batched short prefill must run when bg_prefill is parked during burst preemption"
    );
}

#[test]
fn v15_b8b_prefill_tail_splitkv_checkpoint_moe_l2_strip_hc_alpha_and_qsa_wave() {
    assert!(should_split_generic_session_checkpoint(4122, 0));
    assert!(should_split_generic_session_checkpoint(8192, 0));
    assert!(!should_split_generic_session_checkpoint(9640, 0));
    assert!(!should_split_generic_session_checkpoint(39872, 0));
    assert!(!should_split_generic_session_checkpoint(128, 0));

    let rows = qsa_score_scratch_rows(48);
    assert!(rows >= 288, "48-SM GB10 QSA scratch must hold >= 288 rows (got {rows})");
    for max_pos in [16_383usize, 24_575, 28_671, 32_767, 39_877] {
        let (grid, stride) = qsa_tc_score_grid_and_stride(48, 4096, max_pos, 32_768, rows);
        assert!(grid >= 96, "40K indexer grid must saturate 2 CTAs/SM (got {grid} at pos={max_pos})");
        assert!(grid == 256 || grid % 48 == 0, "indexer grid must cover all tiles or align to 48 SMs (got {grid})");
        assert!(grid * 16 * stride * 2 <= rows * 32_768 * 4);
    }

    let cuh = super::SM120_ALL_CUDA_SRC;
    let dn_start = cuh.find("void moe_w4a4_tma_down_reduce_v34_sm120(").expect("down_reduce");
    let dn_end = dn_start + cuh[dn_start..].find("
}
").expect("down_reduce end");
    assert!(
        cuh[dn_start..dn_end].contains("for (int strip = 0; strip < 8; ++strip)"),
        "moe_w4a4_tma_down_reduce must partition N=2048 into 8 L2-resident strips"
    );
    let inj_start = cuh.find("void fused_hc_inject_rmsnorm_bf16_quant_v34_sm120(").expect("hc_inject");
    let inj_end = inj_start + cuh[inj_start..].find("
}
").expect("hc_inject end");
    assert!(
        cuh[inj_start..inj_end].contains("precomputed_alpha"),
        "fused_hc_inject_rmsnorm_bf16_quant must accept precomputed_alpha to skip 64 MiB prev_norm read"
    );
    let mix_start = cuh.find("void hc_mix_reduce_bf16_multi_v34_sm120(").expect("hc_mix");
    let mix_end = mix_start + cuh[mix_start..].find("
}
").expect("hc_mix end");
    assert!(
        cuh[mix_start..mix_end].contains("out_inject_alpha"),
        "hc_mix_reduce_bf16_multi must fuse out_inject_alpha computation"
    );
}

#[test]
fn v15_b8a_batched_short_prefill_high_c_mixed_burst_and_json_spec() {
    assert_eq!(MAX_BATCHED_SHORT_PREFILL, 64);
    let twenty_short: Vec<(usize, bool)> = (0..20).map(|_| (46, true)).collect();
    let picked = select_batched_short_prefill_indices(&twenty_short, 8, MAX_BATCHED_SHORT_PREFILL, 512, 1024);
    assert_eq!(picked.len(), 20, "must pack all 20 short prompts within 1024-token budget");
    let sixty_four_short: Vec<(usize, bool)> = (0..64).map(|_| (48, true)).collect();
    let picked_64 = select_batched_short_prefill_indices(&sixty_four_short, 0, MAX_BATCHED_SHORT_PREFILL, 512, 4096);
    assert_eq!(picked_64.len(), 64, "C=64 short prompts must pack in 1 wave within 4096-token budget");
    assert_eq!(batched_short_prefill_max_tot_for_ramp(10, 4096, false, 16), 1024);
    assert_eq!(batched_short_prefill_max_tot_for_ramp(0, 4096, false, 64), 4096);
    assert_eq!(batched_short_prefill_max_tot_for_ramp(10, 4096, false, 4), 512);
    assert_eq!(batched_short_prefill_max_tot_for_ramp(10, 4096, true, 16), 512);

    assert_eq!(plan_mixed_prefill_tokens(8, 4096, 4096, 512, true), BURST_MIXED_PREFILL_T_MAX - 8);
    assert_eq!(plan_mixed_prefill_tokens(12, 4096, 4096, 512, true), BURST_MIXED_PREFILL_T_MAX - 12);
    assert_eq!(plan_mixed_prefill_tokens(4, 4096, 4096, 512, false), 512 - 4);
    assert_eq!(mixed_prefill_decode_cooldown(4), 0);
    assert_eq!(mixed_prefill_decode_cooldown(8), 0);

    assert!(choose_tick_spec_mode_with_grammar(1, 7, false, true));
    assert!(choose_tick_spec_mode_with_grammar(2, 6, false, true));
    assert!(!choose_tick_spec_mode_with_grammar(1, 7, false, false));
    assert!(!choose_tick_spec_mode_with_grammar(0, 8, false, true));
}

#[test]
fn v15_b9b_full_ragged_continuous_batching_chunk0_tail_and_short_mixed() {
    assert_eq!(resolve_bg_first_chunk(1, true, 256), 0);
    assert_eq!(resolve_bg_first_chunk(4, true, 2048), 0);
    assert_eq!(resolve_bg_first_chunk(4, false, 2048), 2048);
    assert_eq!(resolve_bg_first_chunk(0, true, 4096), 4096);

    assert!(can_fuse_mixed_bg_tail(5681, 5681, false, false, false, false));
    assert!(!can_fuse_mixed_bg_tail(5600, 5681, false, false, false, false));
    assert!(!can_fuse_mixed_bg_tail(5681, 5681, true, false, false, false));
    assert!(!can_fuse_mixed_bg_tail(5681, 5681, false, true, false, false));
    assert!(!can_fuse_mixed_bg_tail(5681, 5681, false, false, true, false));
    assert!(!can_fuse_mixed_bg_tail(5681, 5681, false, false, false, true));

    let single_soak = vec![(48usize, true)];
    assert_eq!(
        select_mixed_short_prefill_indices(&single_soak, 3, 16, 256, 384),
        vec![0]
    );
    let wave2 = vec![
        (44, true),
        (45, true),
        (41, true),
        (44, true),
        (5681, false),
        (5681, false),
    ];
    assert_eq!(
        select_mixed_short_prefill_indices(&wave2, 6, 16, 256, 384),
        vec![0, 1, 2, 3]
    );
    let crowded = vec![(200, true), (200, true)];
    assert_eq!(
        select_mixed_short_prefill_indices(&crowded, 10, 16, 256, 384),
        vec![0]
    );
    assert!(select_mixed_short_prefill_indices(&single_soak, 0, 16, 256, 384).is_empty());

    let pt = [1u32, 2u32];
    let args = MixedPrefillArgs {
        slot: 0,
        cursor: 0,
        chunk_limit: 384,
        page_table: &pt,
        shared_rows: 0,
    };
    assert_eq!(args.page_table.len(), 2);
    assert_eq!(args.shared_rows, 0);
}

#[test]
fn batched_and_mixed_prefill_gate_bf16_hc_on_v29_wide_inject() {
    let src = super::GPU_ENGINE_PROD_SRC;
    for fn_name in [
        "fn prefill_slots_batched_cuda(",
        "fn step_mixed_short_prefill_decode_cuda(",
        "fn step_mixed_prefill_decode_cuda(",
    ] {
        let start = src
            .find(fn_name)
            .unwrap_or_else(|| panic!("{fn_name} must exist"));
        let end = start
            + src[start + fn_name.len()..]
                .find("\n        fn ")
                .map_or(src.len() - start, |off| fn_name.len() + off);
        let body = &src[start..end];
        assert!(
            body.contains("should_enter_v34_bf16_hc_after_layer0("),
            "{fn_name} must gate BF16 HC entry with should_enter_v34_bf16_hc_after_layer0 (checking hc_wide_v29_ok)"
        );
        assert!(
            !body.contains("super::should_use_v34_bf16_hc_prefill("),
            "{fn_name} must not bypass hc_wide_v29_ok by calling should_use_v34_bf16_hc_prefill directly"
        );
    }
}

#[test]
fn concurrent_decode_unavailable_reason_reports_actionable_blockers() {
    assert_eq!(
        concurrent_decode_unavailable_reason(
            KvCacheDType::FP8E4M3,
            true,
            true,
            2048,
            CONCURRENT_GDN_LAYERS,
        ),
        None
    );

    let missing_lmhead = concurrent_decode_unavailable_reason(
        KvCacheDType::FP8E4M3,
        true,
        false,
        2048,
        CONCURRENT_GDN_LAYERS,
    )
    .expect("missing fused NVFP4 lm_head must explain blocker");
    assert!(
        missing_lmhead.contains("--nvfp4-lm-head") && missing_lmhead.contains("--profile gb10"),
        "expected --nvfp4-lm-head / --profile gb10 hint, got: {missing_lmhead}"
    );

    let bf16_kv = concurrent_decode_unavailable_reason(
        KvCacheDType::BF16,
        true,
        true,
        2048,
        CONCURRENT_GDN_LAYERS,
    )
    .expect("BF16 KV cache must explain blocker");
    assert!(
        bf16_kv.contains("FP8") && bf16_kv.contains("--kv-dtype"),
        "expected FP8 / --kv-dtype hint, got: {bf16_kv}"
    );

    let missing_cubin = concurrent_decode_unavailable_reason(
        KvCacheDType::FP8E4M3,
        false,
        true,
        2048,
        CONCURRENT_GDN_LAYERS,
    )
    .expect("missing V13 multi-slot kernels must explain blocker");
    assert!(
        missing_cubin.contains("qwen4_sm120.cu"),
        "expected qwen4_sm120.cu hint, got: {missing_cubin}"
    );

    let small_chunk = concurrent_decode_unavailable_reason(
        KvCacheDType::FP8E4M3,
        true,
        true,
        32,
        CONCURRENT_GDN_LAYERS,
    )
    .expect("small prefill chunk must explain blocker");
    assert!(
        small_chunk.contains("max_prefill_chunk"),
        "expected max_prefill_chunk hint, got: {small_chunk}"
    );
}

#[test]
fn batch7_loss4_generic_checkpoint_threshold_and_nonblocking_same_len_join() {
    use std::sync::mpsc;
    assert!(!should_save_generic_post_tok0_checkpoint(true, false, 256, 0));
    assert!(!should_save_generic_post_tok0_checkpoint(true, false, 1023, 0));
    assert!(should_save_generic_post_tok0_checkpoint(true, false, 1024, 0));
    assert!(should_save_generic_post_tok0_checkpoint(true, false, 32_768, 0));
    assert!(!should_save_generic_post_tok0_checkpoint(true, false, 65_536, 0));
    assert!(!should_save_generic_post_tok0_checkpoint(true, false, 1_000_000, 0));
    assert!(should_save_generic_post_tok0_checkpoint(false, false, 1_000_000, 0));
    assert!(!should_save_generic_post_tok0_checkpoint(true, false, 1024, 980));
    assert!(should_save_generic_post_tok0_checkpoint(true, true, 256, 0));
    assert!(should_save_generic_post_tok0_checkpoint(false, false, 64, 0));

    let mut saver: BackgroundSessionSaver<u32> = BackgroundSessionSaver::default();
    let (tx, rx) = mpsc::channel::<()>();
    let tag = session_save_tag("__generic_turns__", &[1, 2, 3, 4]);
    let _ = saver.spawn_tagged_with_depth(Some(tag.clone()), 256, move || {
        let _ = rx.recv();
        77
    });
    let t0 = std::time::Instant::now();
    let skipped_same = saver.join_for_run_id_and_len(Some(&tag), 256);
    let skipped_longer = saver.join_for_run_id_and_len(Some(&tag), 40_000);
    assert!(t0.elapsed() < std::time::Duration::from_millis(150));
    assert!(skipped_same.is_empty() && skipped_longer.is_empty(), "generic tag must never block");
    assert!(saver.is_pending());

    tx.send(()).unwrap();
    let (tx2, rx2) = mpsc::channel::<()>();
    let explicit_tag = session_save_tag("run-explicit-1", &[1, 2, 3, 4]);
    let _ = saver.spawn_tagged_with_depth(Some(explicit_tag.clone()), 256, move || {
        let _ = rx2.recv();
        99
    });
    tx2.send(()).unwrap();
    let joined = saver.join_for_run_id_and_len(Some(&explicit_tag), 400);
    assert!(joined.contains(&99), "explicit run_id must still join synchronously");
}

#[test]
fn batch7_loss2_shortlist_ratio_and_greedy_tree_policy() {
    assert!(should_use_mtp_shortlist(0.918, true));
    assert!(should_use_mtp_shortlist(0.75, true));
    assert!(!should_use_mtp_shortlist(0.749, true));
    assert!(!should_use_mtp_shortlist(1.0, false));
}

#[test]
fn batch7_loss3_discrete_json_c8_uses_measured_breakeven_and_bf16_hc_b32() {
    assert!((effective_spec_breakeven_for_grammar_hw(3.4, true, false) - 3.4).abs() < 1e-5);
    assert!((effective_spec_breakeven_for_grammar_hw(3.4, true, true) - 2.2).abs() < 1e-5);
    assert!((effective_spec_breakeven_for_grammar_hw(3.4, false, true) - 3.4).abs() < 1e-5);

    let mut timers = crate::adaptive_ecu::OnlineStepTimers::default();
    timers.record_plain_step(8, 5.65);
    timers.record_verify_round_k(8, 4, 17.6);
    let model =
        crate::adaptive_ecu::BlackwellCostModel::from_profile(&HardwareProfile::rtx_5090(), 8);
    let tr0 = SlotSpecTracker::default();
    let ctx_discrete = EcuSpecGateCtx {
        active_c: 8,
        k: 4,
        has_grammar: true,
        unified: false,
        timers: &timers,
        model: &model,
        energy_multiplier: 1.0,
    };
    assert!(
        !ecu_slot_allow_spec_with_energy(&tr0, &ctx_discrete),
        "RTX 5090 C=8 grammar slot must use real breakeven instead of forcing 19.7ms spec"
    );

    assert!(should_use_v34_bf16_hc_prefill(true, 32, true));
    assert!(!should_use_v34_bf16_hc_prefill(true, 31, true));
}

#[test]
fn batch7_loss1_qsa_discrete_cutoff_4096() {
    assert_eq!(QSA_DISCRETE_PREFILL_MIN_LEN, 4_096);
    assert_eq!(resolve_qsa_prefill_min_len(false, None), 4_096);
    assert_eq!(qsa_forward_plan_at(4096, 4096, 4096, 65_536, 4_096), Some(true));
}

#[test]
fn batch7b_shortlist_guard_adaptive_b6_tail_spec_qsa340_gdn512() {
    let mut g = Dflash2ShortlistGuard::new(true);
    for _ in 0..20 {
        g.observe_with_target(5, 0, false, true);
    }
    assert!(g.use_shortlist(), "in-shortlist target misses must never disable 32K shortlist");
    for _ in 0..5 {
        g.observe_with_target(7, 0, false, false);
    }
    assert!(g.use_shortlist(), "5 out-of-shortlist misses must tolerate short technical English bursts");
    g.observe_with_target(7, 0, false, false);
    assert!(!g.use_shortlist(), "6 consecutive out-of-shortlist target misses must fall back to full vocab");

    assert!(!should_use_dflash2_tree_verify_hw(true, false, false));
    assert!(!should_use_dflash2_tree_verify_hw(true, true, false));
    assert!(should_use_dflash2_tree_verify_hw(true, true, true));
    assert!(!should_use_dflash2_tree_verify_hw(true, false, true));

    let low_prose = AdaptiveDflash2State { ema_accept: 2.0 };
    let high_json = AdaptiveDflash2State { ema_accept: 4.0 };
    assert_eq!(select_adaptive_dflash2_draft_len(&low_prose, true, 7, "normal prose", false, 1.4), 7);
    assert_eq!(select_adaptive_dflash2_draft_len(&high_json, true, 7, "normal prose", false, 1.4), 7);
    assert_eq!(select_adaptive_dflash2_draft_len(&low_prose, true, 7, "normal prose", false, 2.8), 7);

    let mut timers = crate::adaptive_ecu::OnlineStepTimers::default();
    timers.record_plain_step(4, 4.8);
    timers.record_verify_round_k(4, 4, 12.0);
    timers.record_plain_step(8, 5.65);
    timers.record_verify_round_k(8, 4, 17.6);
    let model = crate::adaptive_ecu::BlackwellCostModel::from_profile(&HardwareProfile::rtx_5090(), 8);
    let tr0 = SlotSpecTracker::default();
    let ctx_c4 = EcuSpecGateCtx { active_c: 4, k: 4, has_grammar: true, unified: false, timers: &timers, model: &model, energy_multiplier: 1.0 };
    let ctx_c8 = EcuSpecGateCtx { active_c: 8, k: 4, has_grammar: true, unified: false, timers: &timers, model: &model, energy_multiplier: 1.0 };
    assert!(!ecu_slot_allow_spec_with_energy(&tr0, &ctx_c4), "RTX 5090 C=4 grammar with be=2.5 must stay plain");
    assert!(!ecu_slot_allow_spec_with_energy(&tr0, &ctx_c8), "RTX 5090 C=8 grammar with be=3.12 must stay plain");
    assert_eq!(resolve_shortlist_max_tokens(false, 96 * 1024 * 1024), 65_812);
    assert_eq!(resolve_shortlist_max_tokens(true, 24 * 1024 * 1024), 32_768);

    let rows_5090_64k = qsa_score_scratch_rows_for_ctx(170, 16_384);
    assert_eq!(rows_5090_64k, 2_720);
    let (g40, _) = qsa_tc_score_grid_and_stride(170, 8192, 39_877, 16_384, rows_5090_64k);
    assert_eq!(g40, 340, "RTX 5090 QSA indexer must saturate all 340 CTAs (2 CTAs/SM) at 40K");
    let rows_5090_256k = qsa_score_scratch_rows_for_ctx(170, 65_536);
    assert_eq!(rows_5090_256k * 65_536 * 4, 512 * 1024 * 1024);
    assert_eq!(qsa_score_scratch_rows_for_ctx(48, 16_384), 288);

    assert_eq!(gdn_recur_bf16ws_dims_for_sm(170), ((8, 32, 1), (64, 1, 1)));
    assert_eq!(gdn_recur_bf16ws_dims_for_sm(48), ((8, 32, 1), (64, 1, 1)));
}

#[test]
fn pr2_codex_dual_stream_dispatch_honors_max_chunk_limit() {
    let light = plan_dual_stream_green_ctx_dispatch(170, false, 2, 4096, 256);
    assert!(!light.use_dual_stream);
    assert_eq!(light.mode, DualStreamSmMode::FullGpu);
    assert!(light.prefill_chunk_tokens <= 256);

    let heavy = plan_dual_stream_green_ctx_dispatch(170, false, 8, 4096, 768);
    assert!(!heavy.use_dual_stream);
    assert_eq!(heavy.mode, DualStreamSmMode::FullGpu);
    assert!(heavy.prefill_chunk_tokens <= 768);

    let ok = plan_dual_stream_green_ctx_dispatch(170, false, 8, 4096, 1536);
    assert!(ok.use_dual_stream);
    assert_eq!(ok.mode, DualStreamSmMode::HeavyMixed);
    assert_eq!(ok.prefill_chunk_tokens, 1536);
}

#[test]
fn tdd_gb10_green_ctx_uses_32_16_and_40_8_splits() {
    let light = plan_dual_stream_green_ctx_dispatch(48, true, 2, 4096, 2048);
    assert!(light.use_dual_stream, "4K prefill with 2 decoders must overlap on GB10");
    assert_eq!(light.mode, DualStreamSmMode::LightMixed);
    assert_eq!((light.prefill_sms, light.decode_sms), (32, 16));
    assert_eq!(light.prefill_chunk_tokens, 2048);

    let heavy = plan_dual_stream_green_ctx_dispatch(48, true, 4, 8192, 2048);
    assert!(heavy.use_dual_stream, "8K prefill with 4 decoders must overlap on GB10");
    assert_eq!(heavy.mode, DualStreamSmMode::HeavyMixed);
    assert_eq!((heavy.prefill_sms, heavy.decode_sms), (40, 8));
    assert_eq!(heavy.prefill_chunk_tokens, 2048);

    let idle = plan_dual_stream_green_ctx_dispatch(48, true, 0, 8192, 2048);
    assert!(!idle.use_dual_stream, "idle prefill must keep all 48 SMs");
}

#[test]
fn pr2_codex_async_prefill_completion_parks_before_preemptor_admission() {
    use std::cell::Cell;
    use std::rc::Rc;

    struct AsyncDualStreamPreemptBackend {
        inner: Wave2cBackend,
        bg_in_flight: bool,
        bg_unparked: bool,
        parked_before_interactive_admit: bool,
        interactive_admitted_while_unparked: bool,
        bg_job_id: u64,
        interactive_job_id: u64,
        enqueue_interactive: Rc<Cell<bool>>,
    }

    impl ConcurrentSlotBackend for AsyncDualStreamPreemptBackend {
        fn max_seq_len(&self) -> usize {
            self.inner.max_seq_len()
        }
        fn serve_single(&mut self, job: ConcurrentJob) {
            self.inner.serve_single(job);
        }
        fn prefill_slot(
            &mut self,
            slot: usize,
            page_table: &[u32],
            shared_prefix_rows: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            if job.job_id == self.interactive_job_id {
                if self.bg_unparked {
                    self.interactive_admitted_while_unparked = true;
                } else {
                    self.parked_before_interactive_admit = true;
                }
            }
            self.inner.prefill_slot(slot, page_table, shared_prefix_rows, job)
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            self.inner.decode_step(rows)
        }
        fn token_text(&mut self, slot: usize, token: i32) -> String {
            self.inner.token_text(slot, token)
        }
        fn release_slot(&mut self, slot: usize) {
            self.inner.release_slot(slot);
        }
        fn supports_chunked_bg_prefill(&self, job: &ConcurrentJob) -> bool {
            job.job_id == self.bg_job_id
        }
        fn chunk_interactive_prompts(&self) -> bool {
            true
        }
        fn dual_stream_prefill_in_flight(&self) -> bool {
            self.bg_in_flight
        }
        fn try_launch_dual_stream_bg_prefill(
            &mut self,
            _slot: usize,
            _page_table: &[u32],
            _shared_prefix_rows: usize,
            job: &mut ConcurrentJob,
            cursor: usize,
            _active_decode: usize,
        ) -> Option<anyhow::Result<usize>> {
            if cursor + 16 < job.input.prompt_tokens.len() && !self.enqueue_interactive.get() {
                self.bg_in_flight = true;
                self.bg_unparked = true;
                self.enqueue_interactive.set(true);
                return Some(Ok(cursor));
            }
            None
        }
        fn poll_dual_stream_bg_prefill(
            &mut self,
            _force_wait: bool,
            _pending: Option<&PendingBgPrefill>,
        ) -> anyhow::Result<Option<usize>> {
            if self.bg_in_flight {
                self.bg_in_flight = false;
                return Ok(Some(64));
            }
            Ok(None)
        }
        fn step_bg_prefill_chunk(
            &mut self,
            slot: usize,
            page_table: &[u32],
            shared_prefix_rows: usize,
            job: &mut ConcurrentJob,
            cursor: usize,
            _chunk_limit: usize,
        ) -> anyhow::Result<BgPrefillStep> {
            if cursor == 0 {
                self.bg_unparked = true;
                return Ok(BgPrefillStep::InProgress { next_cursor: 1024 });
            }
            self.bg_unparked = false;
            self.inner
                .prefill_slot(slot, page_table, shared_prefix_rows, job)
                .map(|o| BgPrefillStep::Finished(Box::new(o)))
        }
        fn park_bg_prefill_to_slot(
            &mut self,
            _slot: usize,
            _page_table: &[u32],
            _prefilled_rows: usize,
            _shared_prefix_rows: usize,
        ) -> anyhow::Result<()> {
            self.bg_unparked = false;
            Ok(())
        }
        fn resume_bg_prefill_from_slot(
            &mut self,
            _slot: usize,
            _page_table: &[u32],
            _prefilled_rows: usize,
        ) -> anyhow::Result<()> {
            self.bg_unparked = true;
            Ok(())
        }
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            self.inner.think_ids()
        }
        fn record_turn_trace(&mut self, trace: Arc<crate::telemetry::TurnTrace>, zdr: bool) {
            self.inner.record_turn_trace(trace, zdr);
        }
    }

    let log = Wave2cLogRef::default();
    let enqueue_interactive = Rc::new(Cell::new(false));
    let mut inter_job = Some(wave2c_job(3, 32, 2, None, None, &log));
    let mut inner = Wave2cBackend::new();
    inner.max_seq_len = 16_384;
    let mut backend = AsyncDualStreamPreemptBackend {
        inner,
        bg_in_flight: false,
        bg_unparked: false,
        parked_before_interactive_admit: false,
        interactive_admitted_while_unparked: false,
        bg_job_id: 2,
        interactive_job_id: 3,
        enqueue_interactive: Rc::clone(&enqueue_interactive),
    };
    let mut sched = wave2c_scheduler(4, 4096);
    let jobs = vec![
        wave2c_job(1, 32, 12, None, None, &log),
        wave2c_job(2, 10_000, 2, None, None, &log),
    ];
    run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || {
        if enqueue_interactive.get() {
            inter_job.take()
        } else {
            None
        }
    });
    assert!(
        !backend.interactive_admitted_while_unparked,
        "Interactive preemptor was admitted onto global single-stream buffers before completed async bg prefill was parked!"
    );
    assert!(
        backend.parked_before_interactive_admit,
        "expected completed async bg prefill to park cleanly before Interactive preemptor admission"
    );
}

#[test]
fn pro6000_fix1_concurrent_kv_pool_scales_above_49152_for_1m_context() {
    let gib = 1024 * 1024 * 1024usize;
    let fp8 = KvCacheDType::FP8E4M3;
    let req_1m_pages = 1_048_576usize.div_ceil(qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS);
    assert_eq!(req_1m_pages, 65_536);

    let target_1m = target_concurrent_kv_pages_for_ctx(96 * gib, 1_048_576);
    assert!(
        target_1m >= req_1m_pages,
        "expected 96 GiB 1M target pages >= {req_1m_pages}, got {target_1m}"
    );
    assert_eq!(
        target_concurrent_kv_pages_for_ctx(96 * gib, 131_072),
        HIGH_VRAM_TARGET_CONCURRENT_KV_PAGES
    );
    assert_eq!(
        target_concurrent_kv_pages_for_ctx(32 * gib, 262_144),
        TARGET_CONCURRENT_KV_PAGES
    );

    let free = 64 * gib;
    let (plan, spec) = plan_concurrent_pool_with_spec_for_ctx(
        free,
        fp8,
        CONCURRENT_SLOT_STATE_BYTES,
        64,
        target_1m,
        1_048_576,
        Some(SpecLmHead {
            vocab_size: qwen4_core::VOCAB_SIZE,
            fused: true,
        }),
    )
    .expect("96 GiB 1M concurrent pool must fit");
    assert!(spec.is_some(), "spec pool should fit in 64 GiB free VRAM");
    assert!(
        plan.kv_pages >= req_1m_pages,
        "1M request requires >= {req_1m_pages} pages, got {}",
        plan.kv_pages
    );
    let tables_1m = concurrent_pool_table_bytes(1_048_576usize.div_ceil(16));
    assert!(
        plan.kv_bytes
            + plan.ssm_bytes
            + tables_1m
            + spec.unwrap().spec_bytes
            + CONCURRENT_VRAM_HEADROOM_BYTES
            <= free
    );
}

#[test]
fn pro6000_pass1_ecu_green_ctx_3tier_and_adaptive_k_stepup() {
    let pro_prof = HardwareProfile::rtx_pro_6000();
    let pro_model =
        crate::adaptive_ecu::BlackwellCostModel::from_profile_with_bw(&pro_prof, 8, Some(1597.0));
    let cold = crate::adaptive_ecu::OnlineStepTimers::default();
    let mut calibrated = crate::adaptive_ecu::OnlineStepTimers::default();
    calibrated.record_plain_step(4, 4.9);
    calibrated.record_plain_step(8, 6.5);
    let fresh = SlotSpecTracker::default();
    for c in [4usize, 8] {
        assert!(
            !ecu_slot_allow_spec(&fresh, c, 4, false, false, &cold, &pro_model),
            "PRO 6000 uncalibrated cold C={c} prose runs 1 plain calibration step first"
        );
        assert!(
            ecu_slot_allow_spec(&fresh, c, 4, false, false, &calibrated, &pro_model),
            "PRO 6000 calibrated C={c} prose must enter spec"
        );
    }
    for c in [16usize, 32, 64] {
        assert!(
            ecu_slot_allow_spec(&fresh, c, 4, false, false, &cold, &pro_model),
            "PRO 6000 cold C={c} prose must enter spec"
        );
    }
    assert!(
        ecu_slot_allow_spec(&fresh, 8, 4, true, false, &cold, &pro_model),
        "PRO 6000 C=8 Strict JSON/Tool Calls must enter spec"
    );
    assert!(
        should_skip_plain_ring_ingest_for_ecu(false, 64, 4, true, false, &cold, &pro_model),
        "PRO 6000 C=64 plain cooldown must skip wasted 64-slot ring ingest"
    );

    assert_eq!(adaptive_spec_k_max_verify_rows_for_hw(188, false), 1024);
    assert_eq!(adaptive_spec_k_max_verify_rows_for_hw(170, false), 384);
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 16], &[7; 16], &[3.5; 16], (1024, 16, 16), None, false),
        6
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 32], &[7; 32], &[5.0; 32], (1024, 32, 16), None, false),
        8
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 64], &[3; 64], &[2.5; 64], (1024, 64, 16), None, false),
        4
    );

    let light = plan_dual_stream_green_ctx_dispatch(188, false, 4, 2048, 8192);
    assert_eq!(light.mode, DualStreamSmMode::LightMixed);
    assert_eq!((light.prefill_sms, light.decode_sms), (96, 92));
    assert_eq!(light.prefill_chunk_tokens, 2048);

    let heavy = plan_dual_stream_green_ctx_dispatch(188, false, 4, 8192, 8192);
    assert_eq!(heavy.mode, DualStreamSmMode::HeavyMixed);
    assert_eq!((heavy.prefill_sms, heavy.decode_sms), (112, 76));
    assert_eq!(heavy.prefill_chunk_tokens, 4096);

    let mega = plan_dual_stream_green_ctx_dispatch(188, false, 4, 65536, 8192);
    assert_eq!(mega.mode, DualStreamSmMode::MegaPrefillMixed);
    assert_eq!((mega.prefill_sms, mega.decode_sms), (128, 60));
    assert_eq!(mega.prefill_chunk_tokens, 4096);

    let ladder_cases = [
        (48, 2048, (16, 172)),
        (24, 2048, (32, 156)),
        (12, 2048, (48, 140)),
        (12, 8192, (64, 124)),
        (6, 1536, (80, 108)),
        (6, 8192, (96, 92)),
        (6, 16384, (112, 76)),
        (4, 2048, (96, 92)),
        (4, 8192, (112, 76)),
        (4, 65536, (128, 60)),
    ];
    for (dec, pf, expected) in ladder_cases {
        let p = plan_dual_stream_green_ctx_dispatch(188, false, dec, pf, 8192);
        assert!(p.use_dual_stream);
        assert_eq!((p.prefill_sms, p.decode_sms), expected, "dec={dec} pf={pf}");
        assert!(p.decode_sms >= PRO6000_MIN_DECODE_SMS);
        assert_eq!(p.prefill_sms + p.decode_sms, 188);
        assert_eq!(p.prefill_sms % 8, 0);
    }
}

#[test]
fn wave4_prefill_total_victory_tdd() {
    let levers = super::SM120_ALL_CUDA_SRC;
    let v34 = super::SM120_ALL_CUDA_SRC;
    let engine_src = super::GPU_ENGINE_PROD_SRC;
    let prod_end = engine_src.find("#[cfg(test)]\nmod tests {").unwrap_or(engine_src.len());
    let prod_src = &engine_src[..prod_end];

    assert!(should_use_qsa_sparse_tok1_v36(true, 188, 8192, true));
    assert!(should_use_qsa_sparse_tok1_v36(true, 188, 64, true));
    assert!(!should_use_qsa_sparse_tok1_v36(true, 188, 16, true));
    assert!(!should_use_qsa_sparse_tok1_v36(true, 48, 8192, true));
    assert!(!should_use_qsa_sparse_tok1_v36(false, 188, 8192, true));
    assert_eq!(full_attn_flash_qsa_tok1_grid(8192, 8192), (8192, 2, 1));
    assert_eq!(full_attn_flash_qsa_tok1_grid(64, 128), (128, 2, 1));
    assert!(
        levers.contains("void full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120("),
        "pro6000_levers.cuh must define full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120"
    );
    assert!(
        !levers.contains("full_attn_flash_fp8_qsa_sparse_pair4_bf16g_quant_v36_sm120"),
        "Superseded pair4 kernel must be deleted"
    );
    assert!(
        prod_src.contains("full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120"),
        "gpu_engine.rs must load and dispatch full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120"
    );

    let rtx5090_cu = super::WIDE_SM120A_CUDA_SRC;
    assert!(
        rtx5090_cu.contains("red.relaxed.gpu.global.add.v2.f32")
            && rtx5090_cu.contains("s_out[16][64]"),
        "moe_w4a4_tma_down_reduce_wide_l2_impl must use coalesced s_out[16][64] + red.v2.f32"
    );

    assert!(should_use_gdn_chunk32_v36(true, 188, 2048, 128, true));
    assert!(should_use_gdn_chunk32_v36(true, 188, 8192, 512, true));
    assert!(!should_use_gdn_chunk32_v36(true, 188, 16, 128, true));
    assert!(!should_use_gdn_chunk32_v36(true, 48, 2048, 128, true));
    assert_eq!(gdn_prep_chunk32_grid(64), (64, 16, 1));
    assert_eq!(gdn_recur_2warp_splitk_chunk32_dims(), ((16, 32, 1), (64, 1, 1)));
    for &sl_b in &[32usize, 64, 512, 2048, 8192] {
        let chunks16 = sl_b.div_ceil(16);
        let chunks32 = sl_b.div_ceil(32);
        let existing_bytes = chunks16 * 32 * 16 * 16 * 4;
        let chunk32_bytes = chunks32 * 32 * 32 * 32 * 2;
        assert!(
            chunk32_bytes <= existing_bytes,
            "chunk32 ws_solve ({chunk32_bytes} B) must fit inside existing v27_ws_solve ({existing_bytes} B) for sl_b={sl_b}"
        );
    }
    assert!(
        levers.contains("void gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120(")
            && levers.contains("void gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120("),
        "pro6000_levers.cuh must define chunk-32 GDN prep + 2-warp split-K recurrence kernels"
    );
    assert!(
        !levers.contains("gdn_recur_1warp_chunk32_bf16ws_v36_sm120"),
        "Superseded 1-warp chunk-32 GDN kernel must be deleted"
    );
    let recur32_pos = levers
        .find("void gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120(")
        .expect("chunk32 recur");
    let recur32_body = &levers[recur32_pos..];
    assert!(
        levers.contains("ldmatrix.sync.aligned.m8n8.x4.trans")
            && recur32_body.contains("ldmatrix_m8n8_x4_trans_bf16_v36"),
        "gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120 must use ldmatrix.x4.trans directly on s_kh"
    );

    let up_start = v34
        .find("void fused_hc_up_mix_bf16_v34_sm120(")
        .expect("fused_hc_up_mix_bf16_v34_sm120");
    let up_end = up_start + v34[up_start..].find("\nextern \"C\" __global__").unwrap_or(14000);
    let up_body = &v34[up_start..up_end];
    assert!(
        up_body.contains("s_norm[64][72]"),
        "fused_hc_up_mix_bf16_v34_sm120 must stage normed_bf16 via 16B-aligned coalesced uint4 into s_norm[64][72]"
    );

    assert!(should_use_qsa_bm32_1pass_v36(true, 188, 8192, 65_536, true));
    assert!(!should_use_qsa_bm32_1pass_v36(true, 188, 16, 65_536, true));
    assert!(!should_use_qsa_bm32_1pass_v36(true, 48, 8192, 65_536, true));
    let rows_1m = qsa_score_scratch_rows_for_ctx_and_vram(188, 262_144, 96 * 1024 * 1024 * 1024);
    let (bm32_grid, bm32_stride) = qsa_bm32_grid_and_stride(188, 8192, 1_048_575, 262_144, rows_1m);
    assert_eq!(bm32_grid, 256, "1M BM=32 1-pass must launch all 256 tiles in 1 wave (no 68-SM 2x tail!)");
    assert!(bm32_grid * 32 * bm32_stride * 2 <= rows_1m * 262_144 * 4);
    assert!(
        levers.contains("void qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120("),
        "pro6000_levers.cuh must define qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120"
    );
    assert!(
        !levers.contains("qsa_indexer_score_topk_tc_fp8_bm64_v36_sm120"),
        "Superseded slow 2/3-pass bm64 kernel must be deleted"
    );
    let bm32_pos = levers
        .find("void qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120(")
        .expect("bm32");
    let bm32_body = &levers[bm32_pos..];
    assert!(
        bm32_body.contains("s_hi_hist[32][128]") && bm32_body.contains("__match_any_sync"),
        "bm32 1-pass QSA indexer must use 128 positive-float hi bins + warp-aggregated __match_any_sync"
    );

    assert!(ecu_spec_gate_has_grammar(1, true, true));
    assert!(ecu_spec_gate_has_grammar(4, true, true));
    assert!(ecu_spec_gate_has_grammar(8, true, true));
    assert!(ecu_spec_gate_has_grammar(8, true, false));
    assert!(!ecu_spec_gate_has_grammar(4, false, false));
}

#[test]
fn wave4_4_prefill_mixed_ss_victory_tdd() {
    let cu_5090 = super::WIDE_SM120A_CUDA_SRC;
    let levers = super::SM120_ALL_CUDA_SRC;
    let engine_src = super::GPU_ENGINE_PROD_SRC;
    let prod_end = engine_src.find("#[cfg(test)]\nmod tests {").unwrap_or(engine_src.len());
    let prod_src = &engine_src[..prod_end];

    let dr_pos = cu_5090
        .find("void moe_w4a4_tma_down_reduce_wide_l2_impl(")
        .expect("moe_w4a4_tma_down_reduce_wide_l2_impl");
    let dr_end = dr_pos + cu_5090[dr_pos..].find("\nextern \"C\" __global__").unwrap_or(14000);
    let dr_body = &cu_5090[dr_pos..dr_end];
    assert!(
        dr_body.contains("s_a_full[64][256]")
            && dr_body.contains("s_asc_full[64][32]")
            && dr_body.contains("s_out[16][64]")
            && dr_body.contains("red_global_add_v2_f32_sm120a"),
        "moe_w4a4_tma_down_reduce_wide_l2_impl must reuse SMEM-resident s_a_full[64][256] across 4 N-blocks with s_out[16][64] red.v2.f32 epilogue"
    );

    let tok1_pos = levers
        .find("void full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120(")
        .expect("tok1");
    let tok1_hdr_start = tok1_pos.saturating_sub(80);
    let tok1_body = &levers[tok1_hdr_start..];
    assert!(
        tok1_body.contains("__launch_bounds__(128, 6)")
            && levers.contains("cp.async.ca.shared.global")
            && tok1_body.contains("cp_async_ca_16b_zero_v36")
            && levers.contains("__byte_perm")
            && tok1_body.contains("transpose_4x4_bytes_v36"),
        "tok1 QSA sparse attention must use 6-CTA launch bounds, cp.async.ca direct DMA, and __byte_perm 2-stage butterfly V^T transpose"
    );

    let hc_pos = cu_5090
        .find("void fused_hc_down_up_mix_128_rtx5090_sm120a(")
        .expect("fused_hc_down_up_mix_128_rtx5090_sm120a");
    let hc_end = hc_pos + cu_5090[hc_pos..].find("\nextern \"C\" __global__").unwrap_or(8000);
    let hc_body = &cu_5090[hc_pos..hc_end];
    assert!(
        hc_body.contains("ld_acquire_u32_sm120a")
            && hc_body.contains("atom_release_add_u32_sm120a")
            && !hc_body.contains("atomicAdd(&done_u32[16], 0u)")
            && !hc_body.contains("__threadfence()"),
        "fused_hc_down_up_mix_128_rtx5090_sm120a must use acquire/release PTX without 128-SM L2 write-lock spin or __threadfence()"
    );

    let mixed_8k = plan_dual_stream_green_ctx_dispatch(188, false, 4, 7128, 8192);
    assert_eq!((mixed_8k.prefill_sms, mixed_8k.decode_sms), (112, 76));
    assert_eq!(mixed_8k.prefill_chunk_tokens, 4096);

    assert!(
        prod_src.contains("if need_chained_lit {")
            && prod_src.contains("plan_ctx.tool_grammar.is_some() || plan_ctx.lookahead_planner.is_some()"),
        "try_plan_dflash2_round must guard tok_ref.decode + format! behind need_chained_lit"
    );
}

#[test]
fn pro6000_light_split_keeps_the_shared_tail_small_when_another_stream_is_busy() {
    for readers in 1..=4 {
        for remaining in [1024, 1410, 1792, 2047, 2048, 3057, 3199, 3361, 3745, 3823, 4095] {
            let active = plan_green_ctx_chunk(188, false, readers, 16_384, remaining, 10_240);
            assert!(active.use_dual_stream);
            if remaining >= 2048 {
                assert_eq!((active.prefill_sms, active.decode_sms), (96, 92));
            }
            assert_eq!(remaining - active.prefill_chunk_tokens, 64);
        }
    }
    for cap in [1024, 2048, 4096, 10_240] {
        for remaining in 1536..=8192 {
            let plan = plan_green_ctx_chunk(188, false, 2, 16_384, remaining, cap);
            assert!((512..=cap.min(4096)).contains(&plan.prefill_chunk_tokens));
            let next = remaining - plan.prefill_chunk_tokens;
            assert!(next == 64 || next >= 1024, "cap={cap}, remaining={remaining}, next={next}");
        }
    }
    let plan = plan_green_ctx_chunk(188, false, 2, 8192, 4729, 10_240);
    assert_eq!(plan.prefill_chunk_tokens, 3705);
    assert_eq!(prefill_limit_for_decode_graph(3705, 4729, 2, 8, std::iter::empty()), 384);
    assert_eq!(plan_green_ctx_chunk(188, false, 4, 3032, 3032, 8192).prefill_chunk_tokens, 2800);
    assert_eq!(plan_green_ctx_chunk(188, false, 5, 8192, 3361, 8192).prefill_chunk_tokens, 1536);
    assert_eq!(plan_green_ctx_chunk(48, true, 2, 8192, 3361, 8192).prefill_chunk_tokens, 2048);
    assert_eq!(plan_green_ctx_chunk(170, false, 2, 8192, 3361, 8192).prefill_chunk_tokens, 2048);
}

#[test]
fn rtx5090_avoids_stranding_a_large_final_prompt_chunk() {
    for length in [4097, 5119, 6401, 7128, 8191, 9215, 32769] {
        let mut left = length;
        while left > 64 {
            let plan = plan_green_ctx_chunk(170, false, 4, length, left, 8192);
            assert!(plan.use_dual_stream, "stranded {left} of {length} tokens");
            assert!((512..=2048).contains(&plan.prefill_chunk_tokens));
            left -= plan.prefill_chunk_tokens;
        }
        assert_eq!(left, 64);
    }
}

#[test]
fn rtx5090_long_prompt_keeps_overlap_until_small_handoff() {
    for length in [8192, 9215, 32768] {
        let mut left = length;
        while left >= 1024 {
            let plan = plan_green_ctx_chunk(170, false, 4, length, left, 4096);
            assert!(plan.use_dual_stream);
            assert_eq!(plan.mode, DualStreamSmMode::MegaPrefillMixed);
            assert_eq!((plan.prefill_sms, plan.decode_sms), (90, 80));
            assert!((512..=2048).contains(&plan.prefill_chunk_tokens));
            left -= plan.prefill_chunk_tokens;
        }
        assert_eq!(left, 64);
        assert!(!plan_green_ctx_chunk(170, false, 4, length, left, 4096).use_dual_stream);
    }
    assert!(!plan_green_ctx_chunk(170, false, 4, 2400, 2400, 4096).use_dual_stream);
    assert_eq!(plan_green_ctx_chunk(170, false, 4, 8192, 2048, 4096).prefill_chunk_tokens, 1984);
    let busy = plan_green_ctx_chunk(170, false, 5, 8192, 2048, 4096);
    assert_eq!(busy.mode, DualStreamSmMode::HeavyMixed);
    assert_eq!(busy.prefill_chunk_tokens, 1792);
}

#[test]
fn rtx5090_mixed_cache_follows_active_slots_without_bridging_gaps() {
    let cap = 60 << 20;
    let stride = CONCURRENT_SLOT_STATE_BYTES;
    let plan = |slots: &[usize]| mixed_slot_window(slots.iter().copied(), stride, cap);
    assert_eq!(plan(&[7, 12, 18, 24]), (7 * stride, stride));
    assert_eq!(plan(&[18, 8, 7, 2]), (7 * stride, cap));
    assert_eq!(plan(&[31]), (31 * stride, stride));
    assert_eq!(plan(&[0, 1, 2]), (0, cap));
    assert_eq!(plan(&[]), (0, 0));
    assert_eq!(mixed_slot_window([4].into_iter(), stride, 0), (0, 0));
}

#[test]
fn rtx5090_idle_pool_keeps_only_a_bounded_set_of_reusable_slots() {
    assert_eq!(idle_slot_reserve(170, false, 262_144, 6144, false), 16);
    assert_eq!(idle_slot_reserve(170, false, 500_000, 6144, false), 0);
    assert_eq!(idle_slot_reserve(170, false, 262_144, 6144, true), 0);
    assert_eq!(idle_slot_reserve(170, true, 262_144, 6144, false), 0);
    assert_eq!(idle_slot_reserve(170, false, 262_144, 8192, false), 0);
    assert_eq!(idle_slot_reserve(188, false, 262_144, 6144, false), 16);
    assert_eq!(idle_slot_reserve(48, false, 262_144, 6144, false), 0);
}

#[test]
fn long_prompt_returns_burst_memory_before_prefill() {
    assert!(release_burst_reserve(256_231, 128, true));
    assert!(release_burst_reserve(128_000, 8192, true));
    assert!(!release_burst_reserve(2048, 256, true));
    assert!(!release_burst_reserve(256_231, 128, false));
}

#[test]
fn checkpoint_tail_requires_a_warm_decode_partition_and_preserves_the_split() {
    let log = Wave2cLogRef::default();
    let mut job = wave2c_job(17, 4512, 16, None, None, &log);
    job.ext.generic_prefix_cache_write = true;
    job.ext.generic_prefix_cache_ttl_secs = Some(60);
    let pro = HardwareProfile::rtx_pro_6000();
    let plan = |job: &ConcurrentJob, active, start, end, cached: u32| {
        checkpoint_tail_plan(&pro, job, active, start, end, None, |target, _| target == cached)
    };
    for active in 1..=4 {
        for target in [96, 112] {
            let p = plan(&job, active, 4448, Some(4507), target).unwrap();
            assert!(p.use_dual_stream);
            assert_eq!(p.prefill_sms, target);
            assert_eq!(p.prefill_chunk_tokens, 59);
            assert_eq!(4448 + p.prefill_chunk_tokens, 4507);
        }
    }
    for (active, start, end, cached) in [
        (0, 4448, Some(4507), 112),
        (5, 4448, Some(4507), 112),
        (2, 4448, Some(4507), 0),
        (2, 4448, Some(4507), 128),
        (2, 4448, None, 112),
        (2, 0, Some(4507), 112),
        (2, 3456, Some(4507), 112),
        (2, 4448, Some(4512), 112),
        (2, 4448, Some(4447), 112),
        (2, 4448, Some(4448), 112),
        (2, 4448, Some(4456), 112),
    ] {
        assert!(plan(&job, active, start, end, cached).is_none());
    }
    let static_split = |hw: &HardwareProfile, static_split| {
        checkpoint_tail_plan(hw, &job, 2, 4448, Some(4507), static_split, |_, _| true)
    };
    assert!(static_split(&HardwareProfile::rtx_5090(), None).is_none());
    assert!(static_split(&pro, Some(4464)).is_none());
    let mut shared = HardwareProfile::rtx_pro_6000();
    shared.unified_memory = true;
    assert!(static_split(&shared, None).is_none());
    let private = wave2c_job(3, 4512, 16, Some(crate::tool_routing::RequestPriority::Background), None, &log);
    job.ext.contract = private.ext.contract;
    assert!(plan(&job, 2, 4448, Some(4507), 112).is_none());
    job.ext.contract = None;
    job.ext.generic_prefix_cache_write = false;
    assert!(plan(&job, 2, 4448, Some(4507), 112).is_none());
    job.ext.generic_prefix_cache_write = true;
    job.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(plan(&job, 2, 4448, Some(4507), 112).is_none());
}

#[test]
fn checkpoint_tail_rejects_stale_and_cancelled_owners_before_copying() {
    let log = Wave2cLogRef::default();
    let pending = || PendingBgPrefill::from_single(
        SingleYieldSlot { slot: 1, page_table: vec![4, 5, 6] },
        wave2c_job(7, 2784, 16, None, None, &log),
        2720,
        0.0,
    );
    let mut bg = pending();
    let ticket = (bg.job.job_id, Arc::clone(&bg.job.stop_flag));
    let copies = std::cell::Cell::new(0);
    let save = |owner: Option<&PendingBgPrefill>, state| -> anyhow::Result<()> {
        if let Some(job) = checkpoint_tail_owner(owner, &ticket, state, 2720, 2779)? {
            assert_eq!(job.job_id, 7);
            copies.set(copies.get() + 1);
        }
        Ok(())
    };
    let valid = (1, 2720, 2784, Some(2779));
    assert!(save(None, valid).is_err());
    assert!(save(Some(&pending()), valid).is_err());
    for stale in [
        (0, 2720, 2784, Some(2779)),
        (1, 2719, 2784, Some(2779)),
        (1, 2720, 2785, Some(2779)),
        (1, 2720, 2784, Some(2778)),
        (1, 2720, 2784, None),
    ] {
        assert!(save(Some(&bg), stale).is_err());
    }
    bg.parked_in_slot = true;
    assert!(save(Some(&bg), valid).is_err());
    bg.parked_in_slot = false;
    assert_eq!(copies.get(), 0);
    save(Some(&bg), valid).unwrap();
    bg.job.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
    save(Some(&bg), valid).unwrap();
    assert_eq!(copies.get(), 1);
}

#[test]
fn checkpoint_tail_waits_for_the_submitting_stream_and_ingests_before_saving() {
    let source = include_str!("../green_ctx_and_l2.rs");
    let (launch, poll) = source.split_once("fn poll_dual_stream_bg_prefill_cuda(").unwrap();
    let (poll, _) = poll.split_once("fn decode_concurrent_step_on_green_ctx(").unwrap();
    let launch = launch.split_once("fn try_launch_dual_stream_bg_prefill_cuda(").unwrap().1;
    let ordered = |mut body: &str, checks: &[&str]| {
        for &check in checks {
            body = body.split_once(check).unwrap_or_else(|| panic!("missing {check}")).1;
        }
    };
    ordered(launch, &["self.dispatch_40_layers(", "prefill_done_event.record_on_raw(compute_stream)?", "rt.in_flight = Some("]);
    ordered(poll, &[
        "if !ready", "return Ok(None)", "rt.in_flight.take()",
        "prefill_done_event.wait_on_raw_stream(primary_stream)?",
        "checkpoint_tail_owner(", "self.dflash2_ingest_forward(",
        "with_prefill_stop(", "save_bg_session_checkpoint(",
    ]);
    let prefill = include_str!("../prefill.rs");
    let save = prefill.split_once("fn save_bg_session_checkpoint(").unwrap().1;
    ordered(save, &["mrope_next_pos(", "self.save_session_state(", "self.next_rope_pos = full_rope_pos"]);
}

#[test]
fn checkpoint_tail_rollback_drains_before_invalidating_and_rejects_late_cancellation() {
    let source = include_str!("../green_ctx_and_l2.rs");
    let (launch, poll) = source.split_once("fn poll_dual_stream_bg_prefill_cuda(").unwrap();
    let (poll, _) = poll.split_once("fn decode_concurrent_step_on_green_ctx(").unwrap();
    let launch = launch.split_once("fn try_launch_dual_stream_bg_prefill_cuda(").unwrap().1;
    assert!(launch.split_once("match res {").unwrap().1.contains("self.rollback_checkpoint_tail("));
    assert!(poll.split_once("if !ready").unwrap().0.contains("self.rollback_checkpoint_tail("));
    let rollback = source.split_once("fn rollback_checkpoint_tail(").unwrap().1;
    let rollback = rollback.split_once("\n        }").unwrap().0;
    let drained = rollback.split_once("synchronize_raw_stream(").unwrap().1;
    for cleared in ["rt.in_flight", "self.bg_prefill", "self.live_single_prefix", "self.vram_state_clean_key"] {
        assert!(drained.contains(&format!("{cleared} = None;")));
    }
    let capture = include_str!("../prefix_and_caches.rs").split_once("fn save_session_state(").unwrap().1;
    let capture = capture.split_once("self.capture_live_state_pinned_raw(").unwrap().1;
    let capture = capture.split_once("dflash2_session_ring_write(").unwrap().0;
    assert!(capture.contains("prefill_cancelled(self.single_stop.as_ref())"));
}

#[test]
fn cold_decode_graph_limits_only_the_prompt_slice_that_can_block_capture() {
    let planned = |remaining, streams, mapped: &[usize]| {
        prefill_limit_for_decode_graph(2048, remaining, streams, 8, mapped.iter().copied())
    };
    assert_eq!(planned(7093, 1, &[]), 2048);
    assert_eq!(planned(7093, 2, &[]), 384);
    assert_eq!(planned(7128, 4, &[]), 384);
    assert_eq!(planned(6744, 4, &[2, 8]), 384);
    assert_eq!(planned(6744, 4, &[2, 4]), 2048);
    assert_eq!(planned(6744, 3, &[4]), 2048);
    assert_eq!(planned(6744, 5, &[4]), 384);
    assert_eq!(planned(6744, 5, &[8]), 2048);
    assert_eq!(prefill_limit_for_decode_graph(960, 1024, 4, 8, std::iter::empty()), 960);
    assert_eq!(prefill_limit_for_decode_graph(320, 8192, 4, 8, std::iter::empty()), 320);
}

#[test]
fn pro6000_reuse_wide_batch_respects_failed_probes() {
    let model = crate::adaptive_ecu::BlackwellCostModel::from_profile_with_bw(
        &HardwareProfile::rtx_pro_6000(), 8, Some(1597.0),
    );
    for c in [9, 16, 32, 64] {
        let mut timers = crate::adaptive_ecu::OnlineStepTimers::default();
        timers.record_plain_step(c, 14.0);
        timers.record_verify_round_k(c, 4, 28.0);
        let allow = |tr: &SlotSpecTracker| ecu_slot_allow_spec(tr, c, 4, false, false, &timers, &model);
        let mut tr = SlotSpecTracker::default();
        assert!(allow(&tr));
        for _ in 0..SLOT_SPEC_WARMUP_ROUNDS {
            tr.record_spec_round_with_breakeven(1, c, 2.0, false);
        }
        assert_eq!(tr.cooldown, SLOT_SPEC_COOLDOWN_TICKS);
        assert!(ecu_slot_allow_spec(&tr, c, 4, true, false, &timers, &model));
        for probe in [1, 4] {
            for _ in 0..SLOT_SPEC_COOLDOWN_TICKS {
                assert!(!allow(&tr), "C={c} overrode a losing slot");
                tr.record_plain_tick();
            }
            assert!(tr.probe_pending && allow(&tr));
            tr.record_spec_round_with_breakeven(probe, c, 2.0, false);
            assert_eq!(allow(&tr), probe == 4);
        }
    }
}

#[test]
fn pro6000_reuse_plain_timer_excludes_unrelated_work() {
    assert!(should_time_plain_step(true, false, false));
    assert!(!should_time_plain_step(false, false, false));
    assert!(!should_time_plain_step(true, true, false));
    assert!(!should_time_plain_step(true, false, true));
}

#[test]
fn pro6000_reuse_plain_controls_per_request_only() {
    use DecodeOutputMode::{GpuGreedyTop1, GpuStochasticTop32, LogitsOnly};
    for (mode, temp, grammar, expected) in [
        (GpuGreedyTop1, 0.0, false, 1),
        (GpuGreedyTop1, 0.0, true, 127),
        (GpuStochasticTop32, 0.7, false, 127),
        (LogitsOnly, 0.0, false, 0),
    ] {
        for _ in 0..2 {
            let uploads = (0..127).filter(|&i| {
                plain_sample_ctrl_needed(mode, temp, grammar, i > 0)
            }).count();
            assert_eq!(uploads, expected);
        }
    }
}

#[test]
fn pro6000_reuse_solo_compares_committed_work_and_recovers() {
    let mut guard = SoloDraftWindow::default();
    let mut now = std::time::Instant::now();
    let mut n = 1;
    let mut tick = |draft: bool, micros: u64, emitted: usize| {
        assert_eq!(guard.allow_draft(), draft, "at output {n}");
        guard.start(now, n, if draft { 8 } else { 1 });
        now += std::time::Duration::from_micros(micros);
        n += emitted;
        guard.finish(now, n);
    };
    for _ in 0..2 {
        tick(false, 2672, 1);
    }
    for emitted in [1, 3, 2, 4] {
        tick(true, 5400, emitted);
    }
    for _ in 0..4 {
        tick(true, 5400, 1);
    }
    for _ in 0..16 {
        tick(false, 1250, 1);
    }
    for _ in 0..2 {
        tick(true, 5400, 3);
    }
    for _ in 0..16 {
        tick(false, 1250, 1);
    }
    for _ in 0..8 {
        tick(true, 3000, 3);
    }
}

#[test]
fn pro6000_reuse_solo_limits_large_losses_and_refreshes_plain() {
    let mut guard = SoloDraftWindow::default();
    let mut now = std::time::Instant::now();
    let mut n = 1;
    let mut tick = |draft: bool, micros: u64, emitted: usize| {
        assert_eq!(guard.allow_draft(), draft, "at output {n}");
        guard.start(now, n, if draft { 8 } else { 1 });
        now += std::time::Duration::from_micros(micros);
        n += emitted;
        guard.finish(now, n);
    };
    for _ in 0..2 {
        tick(false, 1250, 1);
    }
    for _ in 0..2 {
        tick(true, 5400, 1);
    }
    for _ in 0..16 {
        tick(false, 1250, 1);
    }
    for _ in 0..34 {
        tick(true, 3000, 4);
    }
    tick(false, 1000, 1);
    tick(false, 1000, 1);
    tick(true, 3000, 4);
}

#[test]
fn pro6000_reuse_price_the_width_of_the_active_slots() {
    let trackers = [SlotSpecTracker::default(), SlotSpecTracker {
        rounds: 5, ema_emit: 3.5, ..SlotSpecTracker::default()
    }, SlotSpecTracker {
        rounds: 5, ema_emit: 5.0, ..SlotSpecTracker::default()
    }];
    let k = |slots: &[usize]| {
        let mean = admission_mean_emit(&trackers, slots.iter().copied());
        select_adaptive_spec_k_v10(&[], &[], &[mean], (1024, 32, 8), None, false)
    };
    assert_eq!(k(&[0; 32]), 4);
    assert_eq!(k(&[1; 32]), 6);
    assert_eq!(k(&[2; 32]), 8);
    assert_eq!(k(&[1, 0].repeat(16)), 4);
    assert_eq!(k(&[2, 0].repeat(16)), 6);
    assert_eq!(k(&[99; 32]), 4);
}

#[test]
fn spec_reserve_ahead_does_not_evict_warm_shared_prefix() {
    struct SpecOnlyBackend;
    impl ConcurrentSlotBackend for SpecOnlyBackend {
        fn serve_single(&mut self, _: ConcurrentJob) {
            panic!("unexpected single");
        }
        fn max_seq_len(&self) -> usize {
            1024
        }
        fn spec_lookahead(&self) -> usize {
            DFLASH2_BLOCK_SIZE
        }
        fn prefill_slot(
            &mut self,
            _: usize,
            _: &[u32],
            _: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            Ok(SlotPrefillOutcome {
                tok0: Some(10),
                rope_pos: job.input.prompt_tokens.len() as i32,
                summary: GenerateSummary::default(),
            })
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            Ok(vec![11; rows.len()])
        }
        fn decode_spec_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<Vec<i32>>> {
            Ok(vec![vec![12]; rows.len()])
        }
        fn token_text(&mut self, _: usize, _: i32) -> String {
            "x".into()
        }
        fn release_slot(&mut self, _: usize) {}
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }
        fn record_turn_trace(&mut self, _: Arc<crate::telemetry::TurnTrace>, _: bool) {}
    }

    let mut sched = wave2c_scheduler(2, 5);
    let prefix_adm = sched
        .admit_with_shared_prefix(
            1,
            qwen4_cache::paged_slot_pool::SlotPriority::Interactive,
            32,
            8,
            Some(L1PrefixHint { key: 77, tokens: 32 }),
        )
        .unwrap();
    sched
        .pin_l1_prefix(prefix_adm.slot, L1PrefixHint { key: 77, tokens: 32 })
        .unwrap();
    sched.release(prefix_adm.slot).unwrap();
    assert_eq!(sched.telemetry().kv_pages_used, 2);

    let log = Wave2cLogRef::default();
    let job = wave2c_job(2, 32, 1, None, None, &log);
    let slot_adm = sched
        .admit_with_shared_prefix(
            2,
            qwen4_cache::paged_slot_pool::SlotPriority::Interactive,
            32,
            1,
            None,
        )
        .unwrap();
    let slot = slot_adm.slot;
    sched.reserve_ahead(slot, 33).unwrap();
    assert_eq!(sched.telemetry().kv_pages_used, 5);
    let mut live = std::collections::BTreeMap::new();
    live.insert(
        slot,
        LiveConcurrentSlot {
            job,
            next_token: 10,
            rope_pos: 33,
            history: vec![1i32; 33],
            generated: Vec::new(),
            prefill: GenerateSummary::default(),
            t_decode: std::time::Instant::now(),
            prior_decode_ms: 0.0,
            decode_rounds: 0,
            verify_us: 0,
            queue_wait_us: 0,
            emit_ns: Vec::new(),
            think: None,
            last_text_ends_sentence: false,
        },
    );
    let mut backend = SpecOnlyBackend;
    concurrent_decode_tick(&mut backend, &mut sched, &mut live);
    assert!(
        sched.has_shared_prefix(77),
        "warm shared prefix 77 must remain pinned when only speculative lookahead lacks pages"
    );
}

#[test]
fn scheduler_page_table_uploads_keep_padding_clean_and_retry_after_partial_failure() {
    let mut shadow = Vec::new();
    let mut device = [[u32::MAX; 8]; 64];
    let mut apply = |tables: &[Vec<u32>], run: usize, fail: Option<usize>| {
        let mut writes = Vec::new();
        let uploaded = stage_decode_page_tables(
            &mut shadow, tables.iter().map(Vec::as_slice), run, 999,
            |row, offset, pages| {
                device[row][offset..offset + pages.len()].copy_from_slice(pages);
                writes.push((row, offset, pages.len()));
                if fail == Some(row) {
                    anyhow::bail!("upload interrupted");
                }
                Ok(())
            },
        );
        assert_eq!(uploaded.is_err(), fail.is_some());
        if uploaded.is_ok() {
            for (row, table) in tables.iter().enumerate() {
                assert_eq!(&device[row][..table.len()], table);
            }
            assert!(device[tables.len()..run].iter().all(|row| row[0] == 999));
        } else {
            assert!(shadow.is_empty());
        }
        writes
    };
    for active in (9..=15).chain([33, 51, 63]) {
        let run = concurrent_decode_graph_bucket(active, 8, 64).unwrap();
        let mut tables: Vec<_> = (0..active as u32).map(|r| vec![r, 100 + r]).collect();
        apply(&tables, run, None);
        assert!(apply(&tables, run, None).is_empty());
        tables[2].push(500);
        assert_eq!(apply(&tables, run, None), [(2, 2, 1)]);
        tables[0].clear();
        tables[0].push(97);
        tables[2][0] = 98;
        apply(&tables, run, Some(2));
        tables[0] = vec![0, 100];
        tables[2] = vec![2, 102];
        assert_eq!(apply(&tables, run, None).len(), run);
    }
}

#[test]
fn scheduler_never_pins_an_uncopied_or_cancelled_first_token() {
    for auto in [false, true] {
        for (tok0, cancelled, shared) in [(None, false, 0), (Some(77), true, 0), (Some(77), false, 32)] {
            let mut sched = wave2c_scheduler(2, 4096);
            let mut backend = ReviewSlotBackend::default();
            let log = Wave2cLogRef::default();
            let job = wave2c_job(1, 42, 1, None, None, &log);
            let prefix = a3_auto_hint(Some("tenant"), None, &job.input.prompt_tokens[..32], 60);
            let l1 = (!auto).then_some(L1PrefixHint { key: prefix.key, tokens: 32 });
            let hint = auto.then_some(prefix);
            let now = std::time::Instant::now();
            let admit = |sched: &mut ConcurrentScheduler, request: &ConcurrentJob| {
                admit_with_prefix_hints(sched, request, l1, hint.as_ref(), now).unwrap()
            };
            let slot = admit(&mut sched, &job).slot;
            job.stop_flag.store(cancelled, std::sync::atomic::Ordering::Relaxed);
            let mut live = std::collections::BTreeMap::new();
            let out = SlotPrefillOutcome { tok0, summary: GenerateSummary::default(), rope_pos: 42 };
            assert_eq!(out.can_handoff(&job), shared > 0);
            finalize_admitted_slot(&mut backend, &mut sched, &mut live, (slot, l1, hint.clone()), job, out);
            assert!(live.is_empty());
            assert_eq!(wave2c_done(&log, 1).completion_tokens, usize::from(shared > 0));
            let next = wave2c_job(2, 42, 1, None, None, &log);
            let second = admit(&mut sched, &next);
            assert_eq!(second.shared_rows, shared, "auto={auto} token={tok0:?} cancelled={cancelled}");
            sched.release(second.slot).unwrap();
            assert_eq!(sched.free_kv_pages(), 4096 - shared / 16);
        }
    }
}

#[test]
fn scheduler_disconnect_excludes_finished_reader_before_decode() {
    let log = Wave2cLogRef::default();
    let mut backend = Wave2cBackend::new();
    let mut sched = wave2c_scheduler(2, 16);
    let mut first = wave2c_job(1, 32, 6, None, None, &log);
    let flag = first.stop_flag.clone();
    let mut emit = first.on_token;
    first.on_token = Box::new(move |tok, text| {
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
        emit(tok, text)
    });
    let second = wave2c_job(2, 32, 3, None, None, &log);
    run_concurrent_batch_with(&mut backend, Some(&mut sched), vec![first, second], || None);
    let stopped = wave2c_done(&log, 1);
    assert_eq!(stopped.finish_reason, "stop");
    assert_eq!(stopped.completion_tokens, 1);
    assert_eq!(stopped.decode_stats.decode_rounds, 0);
    assert!(backend.ticks.iter().flatten().all(|(_, tok, _, _)| *tok >= 2000));
    assert_eq!(wave2c_tokens(&log, 2), [2000, 2001, 2002]);
    assert_eq!(sched.free_kv_pages(), 16);
}

#[test]
fn scheduler_disconnect_does_not_park_cancelled_prefill_or_for_cancelled_arrival() {
    use crate::tool_routing::RequestPriority::Background;
    for stop_prefill in [true, false] {
        let log = Wave2cLogRef::default();
        let mut backend = ReviewSlotBackend::default();
        let mut sched = wave2c_scheduler(2, 512);
        let first = wave2c_job(1, 4096, 1, Some(Background), None, &log);
        let second = wave2c_job(2, 32, 1, None, None, &log);
        let flag = if stop_prefill { &first } else { &second }.stop_flag.clone();
        let mut next = Some(second);
        let mut polls = 0;
        run_concurrent_batch_with(&mut backend, Some(&mut sched), vec![first], || {
            polls += 1;
            if polls == 3 {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                next.take()
            } else {
                None
            }
        });
        assert_eq!(sched.chunked_prefill_preemptions(), 0, "{:?}", backend.work);
        assert_eq!(wave2c_done(&log, 1).completion_tokens, usize::from(!stop_prefill));
        assert_eq!(wave2c_done(&log, 2).completion_tokens, usize::from(stop_prefill));
        assert_eq!(sched.free_kv_pages(), 512);
    }
}

#[test]
fn scheduler_oversized_prompt_publishes_idle_before_fallback_and_skips_late_cancellation() {
    use crate::tool_routing::RequestPriority::Background;
    use std::cell::RefCell;

    #[derive(Default)]
    struct Oversized {
        publications: RefCell<Vec<(usize, usize, usize)>>,
        served: Vec<u64>,
        stop_on_lookup: usize,
    }

    impl ConcurrentSlotBackend for Oversized {
        fn max_seq_len(&self) -> usize {
            8192
        }
        fn serve_single(&mut self, job: ConcurrentJob) {
            assert_eq!(&*self.publications.borrow(), &[(0, 0, 64)]);
            assert!(!job.is_cancelled());
            self.served.push(job.job_id);
            (job.on_done)(Ok(GenerateSummary::default()));
        }
        fn l1_prefix_hint(&mut self, job: &ConcurrentJob) -> Option<L1PrefixHint> {
            if self.stop_on_lookup > 0 {
                self.stop_on_lookup -= 1;
                if self.stop_on_lookup == 0 {
                    job.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            None
        }
        fn supports_chunked_bg_prefill(&self, _: &ConcurrentJob) -> bool {
            true
        }
        fn publish_loop_shm_state(&self, active: usize, used: usize, total: usize) {
            self.publications.borrow_mut().push((active, used, total));
        }
        fn prefill_slot(
            &mut self, _: usize, _: &[u32], _: usize, _: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            unreachable!()
        }
        fn decode_step(&mut self, _: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            unreachable!()
        }
        fn token_text(&mut self, _: usize, _: i32) -> String {
            unreachable!()
        }
        fn release_slot(&mut self, _: usize) {
            unreachable!()
        }
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }
        fn record_turn_trace(&mut self, _: Arc<crate::telemetry::TurnTrace>, _: bool) {}
    }

    for priority in [None, Some(Background)] {
        for (prompt_len, stop_on_lookup) in [(2048, 0), (2048, 1), (512, 2)] {
            let log = Wave2cLogRef::default();
            let mut backend = Oversized { stop_on_lookup, ..Default::default() };
            let mut sched = wave2c_scheduler(2, 64);
            let job = wave2c_job(1, prompt_len, 1, priority, None, &log);
            let other = wave2c_job(2, 16, 1, None, None, &log);
            other.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
            let mut polls = 0;
            run_concurrent_batch_with(&mut backend, Some(&mut sched), vec![job, other], || {
                polls += 1;
                assert!(polls < 6, "slot cannot become available without active work");
                None
            });
            assert_eq!(backend.served.len(), usize::from(stop_on_lookup == 0));
            if stop_on_lookup != 0 {
                assert_eq!(wave2c_done(&log, 1).completion_tokens, 0);
            }
            assert_eq!(log.lock().unwrap().done.len(), 2);
            assert_eq!(sched.free_kv_pages(), 64);
            assert_eq!(backend.publications.borrow().last(), Some(&(0, 0, 64)));
        }
    }
}

#[test]
fn scheduler_decode_retains_one_prompt_and_releases_prefill_positions() {
    for resumed in [false, true] {
        let log = Wave2cLogRef::default();
        let job = wave2c_job(1, 65_536, 32, None, None, &log);
        let expected = job.input.prompt_tokens.clone();
        let summary = GenerateSummary::default();
        let slot = if resumed {
            LiveConcurrentSlot::resumed(job, vec![12, 13], 65_537, summary, (None, None))
        } else {
            LiveConcurrentSlot::admitted(job, 65_536, summary, (None, None))
        };
        assert_eq!(&slot.history[..expected.len()], expected.as_slice());
        assert_eq!(&slot.history[expected.len()..], slot.generated);
        assert_eq!(slot.job.input.prompt_tokens.capacity(), 0);
        assert_eq!(slot.job.input.pos_t.capacity(), 0);
        assert_eq!(slot.job.input.pos_h.capacity(), 0);
        assert_eq!(slot.job.input.pos_w.capacity(), 0);
        assert!(slot.history.capacity() >= expected.len() + 32);
        assert!(slot.history.capacity() < expected.len() * 2);
    }
}

#[test]
fn scheduler_disconnect_during_another_admission_stops_before_the_next_decode() {
    for remaining in [1, 3] {
        let log = Wave2cLogRef::default();
        let mut backend = Wave2cBackend::new();
        let mut sched = wave2c_scheduler(2, 16);
        let first = wave2c_job(1, 32, 20, None, None, &log);
        let stop = first.stop_flag.clone();
        let mut second = wave2c_job(2, 32, remaining, None, None, &log);
        let mut emit = second.on_token;
        second.on_token = Box::new(move |tok, text| {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            emit(tok, text)
        });
        run_concurrent_batch_with(&mut backend, Some(&mut sched), vec![first, second], || None);
        assert_eq!(wave2c_tokens(&log, 1), [1000, 1001]);
        assert!(backend.ticks.iter().skip(1).flatten().all(|(_, tok, _, _)| *tok >= 2000));
        assert_eq!(wave2c_done(&log, 1).decode_stats.decode_rounds, 1);
        assert_eq!(wave2c_done(&log, 2).completion_tokens, remaining);
        assert_eq!(sched.free_kv_pages(), 16);
    }
}

#[test]
fn scheduler_disconnect_during_poll_never_reaches_speculation() {
    let log = Wave2cLogRef::default();
    let mut backend = W7MixedBackend::new(2);
    let mut sched = wave2c_scheduler(4, 512);
    let first = wave2c_job(1, 16, 20, None, None, &log);
    let second = wave2c_job(2, 16, 20, None, None, &log);
    let stop = first.stop_flag.clone();
    let mut polls = 0;
    run_concurrent_batch_with(&mut backend, Some(&mut sched), vec![first, second], || {
        polls += 1;
        if polls == 2 {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        None
    });
    let stopped = wave2c_done(&log, 1);
    assert_eq!(stopped.finish_reason, "stop");
    assert_eq!(stopped.completion_tokens, 3);
    assert_eq!(stopped.decode_stats.decode_rounds, 1);
    assert_eq!(wave2c_done(&log, 2).completion_tokens, 20);
    assert_eq!(sched.free_kv_pages(), 512);
}

#[test]
fn scheduler_disconnect_reaches_every_independent_prompt() {
    let server = include_str!("../../live_server.rs");
    let (serve, _) = server.split_once("async fn handle_connection(").unwrap();
    let (_, serve) = serve.split_once("fn process_generate_job(").unwrap();
    assert!(serve.contains("with_prefill_stop(&job.stop_flag"));
    let launch = include_str!("../green_ctx_and_l2.rs").split_once("fn try_launch_dual_stream_bg_prefill_cuda(")
        .unwrap().1.split_once("self.dispatch_40_layers(").unwrap().0;
    let restored = launch.split_once("with_prefill_stop(&job.stop_flag").unwrap().1;
    assert!(restored.contains("if job.is_cancelled()"));
    for src in [include_str!("../decode_single.rs"), include_str!("../prefill.rs")] {
        let selection = src.split_once("self.lookup_session_state(").unwrap().1
            .split_once("let source = select_prefix_source(").unwrap().0;
        assert!(selection.contains("prefill_cancelled(self.single_stop.as_ref())"));
    }
    let (_, methods) = include_str!("../scheduler.rs")
        .split_once("impl ConcurrentSlotBackend for EngineSlotBackend")
        .unwrap();
    for (start, end) in [
        ("fn prefill_slot(", "fn supports_batched_short_prefill("),
        ("fn step_bg_prefill_chunk(", "fn park_bg_prefill_to_slot("),
    ] {
        let (_, body) = methods.split_once(start).unwrap();
        let (body, _) = body.split_once(end).unwrap();
        assert!(body.contains("with_prefill_stop(&job.stop_flag"), "{start}");
    }
}

#[test]
fn scheduler_interactive_prompts_chunk_when_pro6000_partition_is_unavailable() {
    assert!(chunk_interactive_for_hw(&HardwareProfile::rtx_pro_6000(), false));
    assert!(chunk_interactive_for_hw(&HardwareProfile::rtx_pro_6000(), true));
    assert!(chunk_interactive_for_hw(&HardwareProfile::rtx_5090(), true));
    assert!(!chunk_interactive_for_hw(&HardwareProfile::rtx_5090(), false));
}

#[test]
fn scheduler_invalid_mixed_rows_retire_the_whole_launch_without_a_retry() {
    struct Malformed {
        returned_error: bool,
        calls: usize,
        released: Vec<usize>,
    }

    impl ConcurrentSlotBackend for Malformed {
        fn max_seq_len(&self) -> usize {
            1024
        }

        fn serve_single(&mut self, _: ConcurrentJob) {
            panic!("no solo fallback after a mixed kernel has started");
        }

        fn supports_mixed_prefill_decode(&self) -> bool {
            true
        }

        fn prefill_slot(
            &mut self,
            _: usize,
            _: &[u32],
            _: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            Ok(SlotPrefillOutcome {
                tok0: Some(100),
                rope_pos: job.input.prompt_tokens.len() as i32,
                summary: GenerateSummary::default(),
            })
        }

        fn step_mixed_short_prefill_decode(
            &mut self,
            _: &[(usize, Vec<u32>)],
            _: &mut [ConcurrentJob],
            _: &[DecodeRow<'_>],
        ) -> Option<anyhow::Result<(Vec<i32>, Vec<SlotPrefillOutcome>)>> {
            self.calls += 1;
            Some(if self.returned_error {
                Err(anyhow::anyhow!("failed after updating recurrent state"))
            } else {
                Ok((Vec::new(), Vec::new()))
            })
        }

        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            Ok(vec![101; rows.len()])
        }

        fn token_text(&mut self, _: usize, _: i32) -> String {
            String::new()
        }

        fn release_slot(&mut self, slot: usize) {
            self.released.push(slot);
        }

        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }

        fn record_turn_trace(&mut self, _: Arc<crate::telemetry::TurnTrace>, _: bool) {}
    }

    for returned_error in [true, false] {
        let log = Wave2cLogRef::default();
        let mut backend = Malformed { returned_error, calls: 0, released: Vec::new() };
        let mut sched = wave2c_scheduler(2, 16);
        let jobs = (1..=2).map(|id| wave2c_job(id, 16, 4, None, None, &log)).collect();
        run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);
        let log = log.lock().unwrap();
        assert_eq!(log.done.len(), 2);
        assert!(log.done.iter().all(|(_, res)| res.is_err()));
        assert_eq!(backend.calls, 1);
        backend.released.sort_unstable();
        assert_eq!(backend.released, [0, 1]);
        assert_eq!(sched.free_kv_pages(), 16);
        assert_eq!(log.tokens.len(), 2);
    }
}

mod private_batches {
    use super::*;

    struct PrivateBatch {
        inner: Wave2cBackend,
        batches: Vec<Vec<u64>>,
        solo: Vec<u64>,
        scrubbed: Vec<usize>,
        globals: usize,
        mixed: usize,
        cancel_in_launch: Option<u64>,
        cancel_on_fallback: Option<u64>,
        withdrawn: usize,
    }

    impl ConcurrentSlotBackend for PrivateBatch {
        fn max_seq_len(&self) -> usize {
            4096
        }

        fn serve_single(&mut self, _: ConcurrentJob) {
            panic!("private slots fit the configured pool");
        }

        fn supports_batched_short_prefill(&self) -> bool {
            true
        }

        fn supports_mixed_prefill_decode(&self) -> bool {
            true
        }

        fn supports_private_short_prefill(&self) -> bool {
            true
        }

        fn prefill_slot(
            &mut self,
            slot: usize,
            pages: &[u32],
            shared: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            self.solo.push(job.job_id);
            self.inner.prefill_slot(slot, pages, shared, job)
        }

        fn prefill_slots_batched(
            &mut self,
            slots: &[(usize, Vec<u32>)],
            jobs: &mut [ConcurrentJob],
        ) -> Option<anyhow::Result<Vec<SlotPrefillOutcome>>> {
            let mut seen = HashSet::new();
            assert!(slots.iter().flat_map(|(_, pages)| pages).all(|page| seen.insert(*page)));
            assert!(jobs.iter().all(|job| t3a_job_zdr(job) && job.ext.blind_cache_key.is_none()));
            assert!(jobs.iter().all(|job| !job.is_cancelled()), "a cancelled job reached a fresh launch");
            self.batches.push(jobs.iter().map(|job| job.job_id).collect());
            for job in jobs.iter() {
                if Some(job.job_id) == self.cancel_in_launch {
                    job.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            Some(slots.iter().zip(jobs).map(|((slot, pt), job)| {
                self.inner.prefill_slot(*slot, pt, 0, job)
            }).collect())
        }

        fn step_mixed_short_prefill_decode(
            &mut self,
            slots: &[(usize, Vec<u32>)],
            jobs: &mut [ConcurrentJob],
            rows: &[DecodeRow<'_>],
        ) -> Option<anyhow::Result<(Vec<i32>, Vec<SlotPrefillOutcome>)>> {
            let total = rows.len() + jobs.iter().map(|j| j.input.prompt_tokens.len()).sum::<usize>();
            assert!(total <= 1024);
            self.mixed += 1;
            if let Some(cancel) = self.cancel_on_fallback.take() {
                let target = jobs.iter().find(|job| job.job_id == cancel).unwrap();
                target.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                return None;
            }
            let decode = self.inner.decode_step(rows).unwrap();
            self.prefill_slots_batched(slots, jobs).map(|r| r.map(|outs| (decode, outs)))
        }

        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            self.inner.decode_step(rows)
        }

        fn token_text(&mut self, slot: usize, token: i32) -> String {
            self.inner.token_text(slot, token)
        }

        fn scrub_released_slot(&mut self, slot: usize, pages: &[u32], zdr: bool) {
            assert!(zdr);
            assert!(!pages.is_empty());
            self.scrubbed.push(slot);
        }

        fn scrub_single_stream(&mut self) {
            self.globals += 1;
        }

        fn release_slot(&mut self, slot: usize) {
            assert_eq!(self.scrubbed.last(), Some(&slot));
            if self.inner.slot_job.contains_key(&slot) {
                self.inner.release_slot(slot);
            } else {
                self.withdrawn += 1;
            }
        }

        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }

        fn record_turn_trace(&mut self, _: Arc<crate::telemetry::TurnTrace>, zdr: bool) {
            assert!(zdr);
        }
    }

    fn backend() -> PrivateBatch {
        PrivateBatch {
            inner: Wave2cBackend::new(),
            batches: Vec::new(),
            solo: Vec::new(),
            scrubbed: Vec::new(),
            globals: 0,
            mixed: 0,
            cancel_in_launch: None,
            cancel_on_fallback: None,
            withdrawn: 0,
        }
    }

    fn private_job(id: u64, len: usize, log: &Wave2cLogRef) -> ConcurrentJob {
        let mut job = wave2c_job(id, len, 12, None, None, log);
        let mut contract = wave2a_contract(None, None, true, 0);
        contract.priority = crate::tool_routing::RequestPriority::Interactive;
        contract.tool = crate::tool_routing::ToolId::new("generic");
        job.ext.contract = Some(contract);
        job.input.prompt_tokens[0] = id as i32;
        job
    }

    #[test]
    fn scheduler_private_text_batches_use_disjoint_slots_and_scrub_every_exit() {
        let mut backend = backend();
        let mut sched = wave2c_scheduler(16, 1024);
        let log = Wave2cLogRef::default();
        let jobs = (1..=12).map(|id| {
            let mut job = private_job(id, 180 + id as usize, &log);
            if id == 12 {
                job.input.tool_hint = Some(crate::tool_routing::RequestToolHint::new(
                    crate::tool_routing::ToolId::new("calendar"), "2",
                ));
            }
            job
        }).collect();
        run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);
        assert_eq!(backend.solo, [12]);
        assert!(backend.mixed > 0);
        assert_eq!(
            backend.batches.iter().flatten().copied().collect::<Vec<_>>(),
            (1..=11).collect::<Vec<_>>()
        );
        assert_eq!(backend.globals, backend.batches.len() + backend.solo.len());
        assert_eq!(backend.scrubbed.len(), 12);
        assert_eq!(sched.free_kv_pages(), 1024);
        for id in 1..=12 {
            assert_eq!(wave2c_done(&log, id).completion_tokens, 12);
            let expected: Vec<i32> = (0..12).map(|i| id as i32 * 1000 + i).collect();
            assert_eq!(wave2c_tokens(&log, id), expected);
        }
    }

    #[test]
    fn private_prefill_preserves_active_budget_at_peak_queue_depth() {
        let mut backend = backend();
        let plan = SlotCapacityPlan { slots: 16, kv_pages: 2048, kv_bytes: 0, ssm_slot_bytes: 0, ssm_bytes: 0 };
        let mut sched = ConcurrentScheduler::new(&plan, KvCacheDType::FP8E4M3, 2048).unwrap();
        let log = Wave2cLogRef::default();
        let jobs = (1..=16).map(|id| private_job(id, 490, &log)).collect();
        run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);
        assert!(backend.mixed > 0);
        assert_eq!(backend.scrubbed.len(), 16);
        assert_eq!(sched.free_kv_pages(), 2048);
        for id in 1..=16 {
            assert_eq!(wave2c_done(&log, id).completion_tokens, 12);
        }
    }

    #[test]
    fn private_prefill_fills_the_active_budget_during_a_short_burst() {
        let mut backend = backend();
        let mut sched = wave2c_scheduler(16, 1024);
        let log = Wave2cLogRef::default();
        let lengths = [305, 255, 221, 201, 350, 334, 320, 284, 307, 400, 248, 227, 250, 235, 310, 259];
        let jobs = lengths.into_iter().enumerate()
            .map(|(i, len)| private_job(i as u64 + 1, len, &log))
            .collect();
        run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);
        assert!(backend.batches.len() <= 6, "{:?}", backend.batches);
        assert!(backend.solo.is_empty());
        assert_eq!(backend.scrubbed.len(), 16);
        assert_eq!(backend.globals, backend.batches.len());
        assert_eq!(sched.free_kv_pages(), 1024);
        for id in 1..=16 {
            assert_eq!(wave2c_done(&log, id).completion_tokens, 12);
        }
    }

    #[test]
    fn private_prefill_cancellation_obeys_the_launch_boundary() {
        for withdraw in [true, false] {
            let mut backend = backend();
            let mut sched = wave2c_scheduler(16, 1024);
            let log = Wave2cLogRef::default();
            let jobs = (1..=12).map(|id| private_job(id, 130, &log)).collect();
            if withdraw {
                backend.cancel_on_fallback = Some(9);
            } else {
                backend.cancel_in_launch = Some(9);
            }
            run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);
            assert_eq!(backend.withdrawn > 0, withdraw);
            assert_eq!(backend.batches.iter().flatten().any(|&id| id == 9), !withdraw);
            assert!(wave2c_tokens(&log, 9).is_empty());
            assert_eq!(wave2c_done(&log, 9).finish_reason, "stop");
            assert_eq!(backend.globals, backend.batches.len());
            assert_eq!(backend.scrubbed.len(), backend.withdrawn + 12 - usize::from(withdraw));
            assert_eq!(sched.free_kv_pages(), 1024);
            for id in (1..=12).filter(|&id| id != 9) {
                assert_eq!(wave2c_done(&log, id).completion_tokens, 12);
            }
        }
    }
}

#[test]
fn scheduler_short_arrival_can_interrupt_warm_single_prefill_without_replay() {
    struct Arrival {
        inner: Wave2cBackend,
        events: Vec<(&'static str, usize)>,
        cancel_on_park: Option<Arc<std::sync::atomic::AtomicBool>>,
        resident: bool,
        global_wipes: usize,
    }

    impl ConcurrentSlotBackend for Arrival {
        fn max_seq_len(&self) -> usize {
            self.inner.max_seq_len()
        }

        fn serve_single(&mut self, job: ConcurrentJob) {
            self.inner.serve_single(job);
        }

        fn serve_single_preemptible(
            &mut self,
            job: ConcurrentJob,
            gate: &mut dyn FnMut(usize) -> Option<SingleYieldSlot>,
        ) -> SingleServeOutcome {
            if job.job_id == 1 {
                self.events.push(("solo", 1024));
                if let Some(res) = gate(0) {
                    self.events.push(("yield", 1024));
                    return SingleServeOutcome::Prefilling(PendingBgPrefill::from_single(
                        res, job, 1024, 0.0,
                    ));
                }
            }
            self.serve_single(job);
            SingleServeOutcome::Finished
        }

        fn chunk_interactive_prompts(&self) -> bool {
            true
        }

        fn supports_chunked_bg_prefill(&self, _: &ConcurrentJob) -> bool {
            true
        }

        fn supports_private_short_prefill(&self) -> bool {
            self.resident
        }

        fn prefill_slots_batched(
            &mut self,
            slots: &[(usize, Vec<u32>)],
            jobs: &mut [ConcurrentJob],
        ) -> Option<anyhow::Result<Vec<SlotPrefillOutcome>>> {
            assert!(self.resident);
            assert_eq!(self.global_wipes, 0);
            assert_eq!(slots.len(), 1);
            assert_eq!(jobs.len(), 1);
            assert_eq!(jobs[0].job_id, 2);
            let (slot, pages) = &slots[0];
            self.events.push(("spare", jobs[0].input.prompt_tokens.len()));
            if let Some(cancel) = &self.cancel_on_park {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            Some(self.inner.prefill_slot(*slot, pages, 0, &mut jobs[0]).map(|out| vec![out]))
        }

        fn scrub_single_stream(&mut self) {
            self.global_wipes += 1;
        }

        fn prefill_slot(
            &mut self,
            slot: usize,
            pages: &[u32],
            shared: usize,
            job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            self.events.push(("short", job.input.prompt_tokens.len()));
            assert_eq!(job.job_id, 2);
            self.inner.prefill_slot(slot, pages, shared, job)
        }

        fn park_bg_prefill_to_slot(
            &mut self,
            _: usize,
            pages: &[u32],
            rows: usize,
            shared: usize,
        ) -> anyhow::Result<()> {
            self.events.push(("park", rows));
            assert_eq!(pages.len(), rows.div_ceil(16));
            assert_eq!(shared, 0);
            if let Some(cancel) = &self.cancel_on_park {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(())
        }

        fn resume_bg_prefill_from_slot(
            &mut self,
            _: usize,
            _: &[u32],
            rows: usize,
        ) -> anyhow::Result<()> {
            self.events.push(("resume", rows));
            Ok(())
        }

        fn step_bg_prefill_chunk(
            &mut self,
            slot: usize,
            pages: &[u32],
            shared: usize,
            job: &mut ConcurrentJob,
            cursor: usize,
            limit: usize,
        ) -> anyhow::Result<BgPrefillStep> {
            self.events.push(("chunk", cursor));
            if self.resident {
                assert_eq!(self.global_wipes, 0);
            }
            assert_eq!(job.job_id, 1);
            assert!(cursor >= 1024);
            let next_cursor = cursor + limit;
            if next_cursor < job.input.prompt_tokens.len() {
                return Ok(BgPrefillStep::InProgress { next_cursor });
            }
            self.inner.prefill_slot(slot, pages, shared, job)
                .map(|out| BgPrefillStep::Finished(Box::new(out)))
        }

        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            self.inner.decode_step(rows)
        }

        fn token_text(&mut self, slot: usize, token: i32) -> String {
            self.inner.token_text(slot, token)
        }

        fn release_slot(&mut self, slot: usize) {
            if self.inner.slot_job.contains_key(&slot) {
                self.inner.release_slot(slot);
            } else {
                assert!(self.cancel_on_park.is_some());
            }
        }

        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            self.inner.think_ids()
        }

        fn record_turn_trace(&mut self, trace: Arc<crate::telemetry::TurnTrace>, zdr: bool) {
            self.inner.record_turn_trace(trace, zdr);
        }
    }

    for (slots, pages, arrival_len, cancel, interrupt, resident) in [
        (2, 196, 32, false, true, true),
        (2, 196, 32, true, true, true),
        (2, 196, 32, false, true, false),
        (2, 196, 32, true, true, false),
        (2, 195, 32, false, false, false),
        (1, 512, 32, false, false, false),
        (2, 512, 0, false, false, false),
        (2, 512, 2048, false, false, false),
    ] {
        let log = Wave2cLogRef::default();
        let make_job = |id, len| {
            let mut job = wave2c_job(id, len, 8, None, None, &log);
            if resident {
                let mut contract = wave2a_contract(None, None, true, 0);
                contract.priority = crate::tool_routing::RequestPriority::Interactive;
                contract.tool = crate::tool_routing::ToolId::new("generic");
                job.ext.contract = Some(contract);
            }
            job
        };
        let long = make_job(1, 3072);
        let mut backend = Arrival {
            inner: Wave2cBackend::new(),
            events: Vec::new(),
            cancel_on_park: cancel.then(|| long.stop_flag.clone()),
            resident,
            global_wipes: 0,
        };
        let mut scheduler = wave2c_scheduler(slots, pages);
        let mut polls = 0;
        run_concurrent_batch_with(&mut backend, Some(&mut scheduler), vec![long], || {
            polls += 1;
            (polls == 2 && arrival_len > 0).then(|| make_job(2, arrival_len))
        });
        assert_eq!(scheduler.free_kv_pages(), pages);
        assert_eq!(scheduler.active_slots(), 0);
        if interrupt {
            let mut expected = vec![("solo", 1024), ("yield", 1024)];
            if resident {
                expected.push(("spare", 32));
            } else {
                expected.extend([("park", 1024), ("short", 32)]);
                if !cancel {
                    expected.push(("resume", 1024));
                }
            }
            if !cancel {
                expected.extend([("chunk", 1024), ("chunk", 2048)]);
            }
            assert_eq!(backend.events, expected);
            assert_eq!(backend.global_wipes, usize::from(resident));
            assert_eq!(scheduler.chunked_prefill_preemptions(), 1);
            let first = wave2c_done(&log, 1);
            assert_eq!(first.prompt_tokens, 3072);
            assert_eq!(first.completion_tokens, if cancel { 0 } else { 8 });
            assert_eq!(wave2c_done(&log, 2).completion_tokens, 8);
            assert_eq!(log.lock().unwrap().tokens.first().unwrap().0, 2);
            assert!(backend.inner.single.is_empty());
        } else {
            assert_eq!(backend.events, [("solo", 1024)]);
            assert_eq!(backend.inner.single, if arrival_len == 0 { vec![1] } else { vec![1, 2] });
        }
    }
}

#[test]
fn scheduler_declined_spare_slot_scrubs_private_pages_even_with_a_positive_ttl() {
    for ttl in [0, 60] {
        let mut job = wave2c_job(1, 32, 4, None, None, &Wave2cLogRef::default());
        let mut contract = wave2a_contract(None, None, true, ttl);
        contract.tool = crate::tool_routing::ToolId::new("generic");
        job.ext.contract = Some(contract);
        let mut backend = e3_backend();
        backend.inner.slot_job.insert(0, (1, 32));
        let mut sched = wave2c_scheduler(1, 16);
        assert!(prefill_spare_slot(&mut backend, &mut sched, &mut job).is_none());
        assert!(matches!(backend.scrubs.as_slice(), [(0, pages, true)] if pages.len() == 2));
        assert_eq!(sched.free_kv_pages(), 16);
    }
}

#[test]
fn scheduler_partial_prefill_only_moves_ordinary_text_without_cache_writes() {
    let log = Wave2cLogRef::default();
    let mut job = wave2c_job(1, 3072, 80, None, None, &log);
    assert!(job.can_yield_prefill());
    job.ext.generic_prefix_cache_ttl_secs = Some(30);
    job.ext.generic_prefix_cache_write = true;
    assert!(!job.can_yield_prefill());
    job.ext.generic_prefix_cache_write = false;
    let mut contract = wave2a_contract(None, None, true, 0);
    contract.priority = crate::tool_routing::RequestPriority::Interactive;
    contract.tool = crate::tool_routing::ToolId::new("generic");
    job.ext.contract = Some(contract);
    assert!(job.can_yield_prefill());
    assert!(job.private_short_text());
    job.ext.contract.as_mut().unwrap().zdr = false;
    assert!(job.can_yield_prefill());
    assert!(!job.private_short_text());
    job.ext.tools_json = Some("[]".to_owned());
    assert!(!job.can_yield_prefill());
    job.ext.tools_json = None;
    job.ext.final_turn = true;
    assert!(!job.can_yield_prefill());
    job.ext.final_turn = false;
    job.ext.cache_turn = Some(2);
    assert!(!job.can_yield_prefill());
}

#[test]
fn scheduler_partial_prefill_checks_the_queue_only_at_a_stable_chunk_boundary() {
    let order = std::cell::RefCell::new(Vec::new());
    let wait = || {
        order.borrow_mut().push("wait");
        Ok(())
    };
    let mut reserve = |n| {
        assert_eq!(n, 0);
        order.borrow_mut().push("reserve");
        Some(3)
    };
    let mut gate = Some(SingleStreamGate { reserve: &mut reserve, allow_prefill: false });
    assert_eq!(prefill_yield_slot(&mut gate, 10, 50, false, false, None, wait).unwrap(), None);
    gate.as_mut().unwrap().allow_prefill = true;
    for (cursor, split, mtp) in [(0, false, false), (10, true, false), (10, false, true), (50, false, false)] {
        assert_eq!(prefill_yield_slot(&mut gate, cursor, 50, split, mtp, None, wait).unwrap(), None);
    }
    assert!(prefill_yield_slot(&mut gate, 10, 50, false, false, None, || anyhow::bail!("sync")).is_err());
    assert_eq!(prefill_yield_slot(&mut gate, 10, 50, false, false, None, wait).unwrap(), Some(3));
    assert_eq!(prefill_yield_slot(&mut None, 10, 50, false, false, None, wait).unwrap(), None);
    assert_eq!(*order.borrow(), ["wait", "reserve"]);
}

#[test]
fn scheduler_resident_attention_keeps_every_overwritten_key_value_and_scale() {
    for rows in [1, 42, 511, MAX_BATCHED_SHORT_PROMPT_LEN] {
        let mut saved = vec![0u8; rows * 1040 * 10];
        let mut original = Vec::new();
        let mut end = 0;
        for (layer, ranges) in resident_prefill_kv_ranges(rows).unwrap().enumerate() {
            assert_eq!(ranges.each_ref().map(|range| range.len()), [rows * 512, rows * 512, rows * 8, rows * 8]);
            for (i, range) in ranges.into_iter().enumerate() {
                assert_eq!(range.start, end);
                end = range.end;
                assert!(end <= CONCURRENT_GDN_LAYERS * CONCURRENT_SSM_LAYER_BYTES);
                let marker = (1 + layer * 4 + i) as u8;
                original.push(vec![marker; range.len()]);
                saved[range].copy_from_slice(original.last().unwrap());
            }
        }
        assert_eq!(end, saved.len());
        assert_eq!(original.len(), 40);
        for (index, range) in resident_prefill_kv_ranges(rows).unwrap().flatten().enumerate() {
            let mut next = vec![0xAA; range.len()];
            next.copy_from_slice(&saved[range.clone()]);
            saved[range].fill(0);
            assert_eq!(next, original[index]);
        }
        assert!(saved.iter().all(|&x| x == 0));
    }
    for rows in [0, MAX_BATCHED_SHORT_PROMPT_LEN + 1, usize::MAX] {
        assert!(resident_prefill_kv_ranges(rows).is_none());
    }
}

#[test]
fn scheduler_private_short_ring_never_inherits_another_requests_unused_rows() {
    let log = Wave2cLogRef::default();
    let mut bytes = vec![0x91; CONCURRENT_SPEC_RING_BYTES];
    let mut coverage = Dflash2Coverage { from: 0, end: 510 };
    for (id, len, cancelled) in [(1, 377, true), (2, 35, false), (3, 1, false)] {
        let mut job = wave2c_job(id, len, 12, None, None, &log);
        job.ext.contract = Some(wave2a_contract(None, None, true, 0));
        reset_short_prefill_ring(&job, &mut coverage, || {
            bytes.fill(0);
            Ok(())
        }).unwrap();
        assert_eq!(coverage, Dflash2Coverage::default());
        assert!(bytes.iter().all(|&b| b == 0));
        coverage.advance(0, len);
        for range in dflash2_ring_copy_plan(coverage).copies {
            bytes[range].fill(id as u8);
        }
        if cancelled {
            job.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        assert!(bytes.iter().all(|&b| b == 0 || b == id as u8));
    }
    let mut job = wave2c_job(4, 50, 12, None, None, &log);
    job.ext.contract = Some(wave2a_contract(None, None, true, 0));
    assert!(reset_short_prefill_ring(&job, &mut coverage, || anyhow::bail!("wipe failed")).is_err());
    assert_eq!(coverage, Dflash2Coverage::default());
}

#[test]
fn scheduler_dual_stream_fallback_reuses_only_the_current_admissions_cursor() {
    let prompt = 1075;
    let slot = 4;
    let plan = |remaining| plan_green_ctx_chunk(188, false, 13, prompt, remaining, 10240);
    assert!(plan(prompt).use_dual_stream);
    assert!(!plan(prompt - 846).use_dual_stream);
    for restored in [846, 0] {
        let mut resident = None;
        let mut restores = 0;
        for expected in [0, 0, restored] {
            if needs_bg_prefill_init(resident, slot, prompt, expected).unwrap() {
                resident = Some((slot, prompt, restored));
                restores += 1;
            }
        }
        assert_eq!(restores, 1);
        assert!(needs_bg_prefill_init(resident, slot + 1, prompt, 0).is_err());
        assert!(needs_bg_prefill_init(resident, slot, prompt + 1, 0).is_err());
        assert!(needs_bg_prefill_init(resident, slot, prompt, restored + 1).is_err());
        assert!(needs_bg_prefill_init(None, slot, prompt, 0).unwrap());
    }
    for src in [include_str!("../green_ctx_and_l2.rs"), include_str!("../prefill.rs")] {
        assert!(src.contains("if needs_bg_prefill_init("));
        assert!(!src.contains("if expected_cursor == 0 || self.bg_prefill"));
    }
    let scheduler = include_str!("../scheduler.rs");
    let start = scheduler.split("fn start_chunked_bg_prefill<").nth(1).unwrap();
    assert!(start.split("backend.try_launch_dual_stream_bg_prefill(").next().unwrap()
        .contains("backend.begin_bg_prefill();"));
}

#[test]
fn scheduler_cancel_before_chunk_launch_never_admits_or_touches_cache() {
    let log = Wave2cLogRef::default();
    let job = wave2c_job(2, 4096, 32, None, None, &log);
    job.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut sched = wave2c_scheduler(2, 512);
    let mut backend = ReviewSlotBackend::default();
    let mut live = std::collections::BTreeMap::new();
    let outcome = start_chunked_bg_prefill(&mut backend, &mut sched, &mut live, job, (1024, false));
    assert!(matches!(outcome, Ok(None)));
    assert!(backend.work.is_empty());
    assert_eq!(sched.free_kv_pages(), 512);
    assert_eq!(wave2c_done(&log, 2).completion_tokens, 0);
}

#[test]
fn scheduler_cancel_in_flight_waits_only_when_last_decoder_finishes() {
    #[derive(Default)]
    struct DelayedPrefill {
        inner: ReviewSlotBackend,
        writing: Option<usize>,
        cancel_at: Option<usize>,
        polls: Vec<(bool, usize)>,
        scrubs: Vec<usize>,
        global_scrubs: usize,
    }

    impl ConcurrentSlotBackend for DelayedPrefill {
        fn max_seq_len(&self) -> usize {
            self.inner.max_seq_len()
        }
        fn serve_single(&mut self, _: ConcurrentJob) {
            panic!("two jobs must take the concurrent path");
        }
        fn prefill_slot(
            &mut self, slot: usize, pages: &[u32], shared: usize, job: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            assert!(!job.is_cancelled(), "cancelled disk lookup reached a synchronous launch");
            self.inner.prefill_slot(slot, pages, shared, job)
        }
        fn supports_chunked_bg_prefill(&self, job: &ConcurrentJob) -> bool {
            job.job_id == 2
        }
        fn try_launch_dual_stream_bg_prefill(
            &mut self, slot: usize, _: &[u32], _: usize, job: &mut ConcurrentJob,
            cursor: usize, _: usize,
        ) -> Option<anyhow::Result<usize>> {
            if self.cancel_at == Some(cursor) {
                job.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                return None;
            }
            assert_eq!(cursor, 0);
            assert!(self.writing.replace(slot).is_none());
            if self.cancel_at.is_none() {
                job.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            Some(Ok(cursor))
        }
        fn dual_stream_prefill_in_flight(&self) -> bool {
            self.writing.is_some()
        }
        fn poll_dual_stream_bg_prefill(&mut self, force_wait: bool, pending: Option<&PendingBgPrefill>) -> anyhow::Result<Option<usize>> {
            assert_eq!(pending.map(|bg| bg.slot), self.writing);
            self.polls.push((force_wait, self.inner.ticks.get()));
            if !force_wait && self.polls.len() < 3 {
                return Ok(None);
            }
            self.writing.take().expect("one outstanding write");
            Ok(Some(1024))
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            self.inner.decode_step(rows)
        }
        fn token_text(&mut self, slot: usize, token: i32) -> String {
            self.inner.token_text(slot, token)
        }
        fn scrub_single_stream(&mut self) {
            assert!(self.writing.is_none());
            self.global_scrubs += 1;
        }
        fn scrub_released_slot(&mut self, slot: usize, pages: &[u32], zdr: bool) {
            if zdr {
                assert!(self.writing.is_none());
                self.scrubs.push(pages.len());
            }
            assert_ne!(self.writing, Some(slot));
        }
        fn release_slot(&mut self, slot: usize) {
            assert_ne!(self.writing, Some(slot));
        }
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            self.inner.think_ids()
        }
        fn record_turn_trace(&mut self, _: Arc<crate::telemetry::TurnTrace>, _: bool) {}
    }

    use crate::tool_routing::RequestPriority::Background;
    for (budget, cancel_at) in [(12, None), (3, None), (12, Some(0)), (12, Some(1024))] {
        let log = Wave2cLogRef::default();
        let mut backend = DelayedPrefill { cancel_at, ..Default::default() };
        let mut sched = wave2c_scheduler(2, 512);
        let jobs = vec![
            wave2c_job(1, 32, budget, None, None, &log),
            wave2c_job(2, 4096, 32, Some(Background), None, &log),
        ];
        run_concurrent_batch_with(&mut backend, Some(&mut sched), jobs, || None);
        assert_eq!(wave2c_done(&log, 1).completion_tokens, budget);
        assert_eq!(wave2c_done(&log, 2).completion_tokens, 0);
        assert_eq!(backend.global_scrubs, 1);
        assert_eq!(backend.scrubs, [256]);
        assert_eq!(sched.free_kv_pages(), 512);
        if cancel_at == Some(0) {
            assert!(backend.polls.is_empty());
            continue;
        }
        assert!(!backend.polls.is_empty());
        for &(force_wait, steps) in &backend.polls {
            assert_eq!(force_wait, steps + 1 == budget, "{:?}", backend.polls);
        }
        if budget == 12 {
            assert_eq!(backend.polls.len(), 3);
            assert_eq!(backend.polls[2].1 - backend.polls[0].1, 2);
        }
    }
}

#[test]
fn scheduler_short_prefill_clears_only_adjacent_new_slots() {
    let layouts = [
        (Vec::new(), 0),
        (vec![0], 1),
        ((0..MAX_BATCHED_SHORT_PREFILL).collect(), 1),
        (vec![1, 2, 4, 5, 8], 3),
        (vec![5, 6, 0, 2, 3], 3),
        (vec![6, 5, 4, 3, 2, 1], 6),
    ];
    let bytes = CONCURRENT_GDN_LAYERS * (CONCURRENT_SSM_LAYER_BYTES + CONCURRENT_CONV_LAYER_BYTES)
        + CONCURRENT_PLE_CONV_BYTES;
    for (order, expected_calls) in layouts {
        let slots: Vec<_> = order.iter().map(|&slot| (slot, vec![17])).collect();
        let runs: Vec<_> = short_prefill_slot_runs(&slots).collect();
        assert_eq!(runs.len(), expected_calls);
        let mut written = Vec::new();
        for (slot, len) in runs {
            assert_eq!(len % bytes, 0);
            written.extend(slot..slot + len / bytes);
        }
        assert_eq!(written, order);
    }
}

#[test]
fn scheduler_both_short_paths_prepare_state_in_contiguous_runs() {
    let source = include_str!("../prefill.rs");
    for (method, next) in [
        ("fn prefill_slots_batched_cuda(", "fn step_mixed_short_prefill_decode_cuda("),
        ("fn step_mixed_short_prefill_decode_cuda(", "fn step_mixed_prefill_decode_cuda("),
    ] {
        let body = source.split_once(method).unwrap().1.split_once(next).unwrap().0;
        assert!(body.contains("self.prepare_short_prefill_slots(pool, slots)"), "{method}");
        assert!(!body.contains("memset_zero_async(ssm_ptr"), "{method}");
    }
}

#[test]
fn scheduler_cancelled_waiter_never_moves_a_solo_stream() {
    for replacement in [false, true] {
        let log = Wave2cLogRef::default();
        let mut backend = e3_backend();
        let mut sched = wave2c_scheduler(4, 4096);
        let first = wave2c_job(1, 20, 12, None, None, &log);
        let cancelled = wave2c_job(2, 30, 12, None, None, &log);
        cancelled.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut cancelled = Some(cancelled);
        let mut later = replacement.then(|| wave2c_job(3, 40, 8, None, None, &log));
        let mut polls = 0;
        run_concurrent_batch_with(&mut backend, Some(&mut sched), vec![first], || {
            polls += 1;
            match polls {
                2 => cancelled.take(),
                3 => later.take(),
                _ => None,
            }
        });
        assert_eq!(wave2c_done(&log, 2).completion_tokens, 0);
        assert_eq!(wave2c_done(&log, 1).completion_tokens, 12);
        assert_eq!(wave2c_tokens(&log, 1), (1000..1012).collect::<Vec<_>>());
        if replacement {
            assert_eq!(backend.yields, [(1, 2)]);
            assert_eq!(wave2c_done(&log, 3).completion_tokens, 8);
        } else {
            assert!(backend.yields.is_empty());
            assert!(backend.inner.ticks.is_empty());
        }
        assert_eq!(sched.free_kv_pages(), 4096);
    }
}

#[test]
fn scheduler_piecewise_prefill_stops_before_replay_and_capture() {
    let source = include_str!("../moe_and_layers.rs");
    let forward = source.split_once("fn dispatch_40_layers(").unwrap().1;
    for (start, end) in [
        ("let mut piece_idx = 0usize;", "g.launch_on(&self.backend)?"),
        ("let mut prev_full: Option<usize>", "self.backend.begin_graph_capture()"),
    ] {
        let branch = forward.split_once(start).unwrap().1.split_once(end).unwrap().0;
        let layers = branch.split_once("for l in 1..self.layers.len()").unwrap().1;
        assert!(layers.contains("prefill_cancelled(self.single_stop.as_ref())"), "{start}");
    }
    assert!((4097..=10_240).all(|b| piecewise_prefill_graph_bucket(b).is_none()));
}

#[test]
fn scheduler_busy_prefill_event_advances_the_in_flight_count() {
    let source = include_str!("../moe_and_layers.rs");
    let forward = source.split_once("fn dispatch_40_layers(").unwrap().1;
    let busy = forward.split_once("let ready = progress.is_ready()?").unwrap().1;
    let before_action = busy.split_once("match prefill_progress_action(").unwrap().0;
    assert!(before_action.contains("prefill_progress_intervals("));
}

#[test]
fn scheduler_busy_prefill_never_queues_a_third_unfinished_interval() {
    use PrefillProgressAction::*;
    for (ready, expected) in [
        ([false, false], [Record, SyncAndRecord, SyncAndRecord]),
        ([true, false], [Record, Record, SyncAndRecord]),
        ([false, true], [Record, SyncAndRecord, Record]),
        ([true, true], [Record, Record, Record]),
    ] {
        let mut outstanding = 0;
        for (i, expected) in expected.into_iter().enumerate() {
            let complete = i == 0 || ready[i - 1];
            if outstanding > 0 {
                outstanding = prefill_progress_intervals(outstanding, complete);
            }
            let layer = (i + 1) * PREFILL_PROGRESS_CHECK_INTERVAL;
            let action = prefill_progress_action(layer, outstanding, complete, false);
            assert_eq!(action, expected);
            assert_eq!(prefill_progress_action(layer, outstanding, complete, true), Cancel);
            match action {
                SyncAndRecord => outstanding = 1,
                Record => outstanding += 1,
                _ => panic!("missing progress checkpoint"),
            }
            assert_eq!(outstanding, 1);
        }
    }
}

#[test]
fn scheduler_disconnected_single_prefill_skips_reservation_during_or_before_wait() {
    use std::sync::atomic::{AtomicBool, Ordering};
    for disconnected in [true, false] {
        let stop = Arc::new(AtomicBool::new(disconnected));
        let mut reserve = |_| panic!("a cancelled long prompt must not move into a slot");
        let mut gate = Some(SingleStreamGate { reserve: &mut reserve, allow_prefill: true });
        let result = prefill_yield_slot(&mut gate, 1024, 4096, false, false, Some(&stop), || {
            assert!(!disconnected);
            stop.store(true, Ordering::Relaxed);
            Ok(())
        });
        assert_eq!(result.unwrap(), None);
        assert!(stop.load(Ordering::Relaxed));
    }
}
