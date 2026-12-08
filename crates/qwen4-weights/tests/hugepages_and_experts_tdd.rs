use qwen4_core::{NUM_EXPERTS, NUM_LAYERS};
use qwen4_weights::{
    AlignedHugeBuffer, ExpertFrequencyTracker, ExpertPermutation, HUGE_PAGE_SIZE, Nvfp4Tensor,
    advise_hugepages, reorder_nvfp4_experts,
};

#[test]
fn hugepages_aligned_buffer_and_advise_report_2mib_alignment_and_contents() {
    assert_eq!(HUGE_PAGE_SIZE, 2 * 1024 * 1024);

    // Allocate 3 MiB logical bytes -> rounds capacity to 4 MiB (2 huge pages), 2 MiB aligned.
    let len = 3 * 1024 * 1024;
    let mut buf = AlignedHugeBuffer::new_zeroed(len).expect("allocate 2 MiB aligned buffer");
    assert_eq!(buf.len(), len);
    assert_eq!(buf.capacity_bytes(), 2 * HUGE_PAGE_SIZE);
    assert_eq!(buf.alignment(), HUGE_PAGE_SIZE);
    assert_eq!((buf.as_ptr() as usize) % HUGE_PAGE_SIZE, 0);
    assert!(buf.as_slice().iter().all(|&b| b == 0));

    let report = buf.hugepage_report();
    assert_eq!(report.requested_bytes, 2 * HUGE_PAGE_SIZE);
    assert_eq!(report.aligned_bytes, 2 * HUGE_PAGE_SIZE);
    assert_eq!(report.huge_pages_covered, 2);
    assert_eq!(report.platform_supported, cfg!(target_os = "linux"));
    assert_eq!(report.advised, cfg!(target_os = "linux"));

    // Write and verify data round-trip.
    buf[0] = 0xDE;
    buf[len - 1] = 0xAD;
    assert_eq!(buf[0], 0xDE);
    assert_eq!(buf[len - 1], 0xAD);

    // Direct advise_hugepages call on valid pointer and zero-length / null edge cases.
    let direct = advise_hugepages(buf.as_mut_ptr(), buf.len()).expect("advise_hugepages");
    assert_eq!(direct.requested_bytes, len);
    assert_eq!(direct.huge_pages_covered, 2);
    assert_eq!(direct.aligned_bytes, 2 * HUGE_PAGE_SIZE);

    let zero = advise_hugepages(std::ptr::null_mut(), 0).expect("zero-length advise");
    assert_eq!(zero.huge_pages_covered, 0);
    assert!(!zero.advised);

    assert!(advise_hugepages(std::ptr::null_mut(), 4096).is_err());

    // Empty AlignedHugeBuffer works cleanly without allocating.
    let empty = AlignedHugeBuffer::new_zeroed(0).expect("empty aligned buffer");
    assert!(empty.is_empty());
    assert_eq!(empty.capacity_bytes(), 0);
    assert!(empty.as_slice().is_empty());

    // from_slice copies exact payload into a 2 MiB-aligned buffer.
    let sample = vec![0x5Au8; 4096];
    let cloned = AlignedHugeBuffer::from_slice(&sample).expect("from_slice");
    assert_eq!((cloned.as_ptr() as usize) % HUGE_PAGE_SIZE, 0);
    assert_eq!(cloned.as_slice(), sample.as_slice());
}

#[test]
fn expert_frequency_tracker_and_permutation_place_hottest_experts_at_zero_to_topk_with_exact_inverse()
{
    let mut tracker = ExpertFrequencyTracker::for_qwen4();
    assert_eq!(tracker.num_layers(), NUM_LAYERS);
    assert_eq!(tracker.num_experts(), NUM_EXPERTS);

    // Simulate a coding workload on layer 7 where 12 experts dominate activations.
    let layer = 7usize;
    let hot_coding_experts: [(usize, u64); 12] = [
        (241, 9_500),
        (17, 8_200),
        (199, 7_400),
        (88, 6_100),
        (255, 5_800),
        (42, 4_900),
        (128, 4_300),
        (3, 3_700),
        (204, 3_100),
        (65, 2_600),
        (150, 2_100),
        (9, 1_800),
    ];

    for &(expert_id, count) in &hot_coding_experts {
        tracker
            .record_with_count(layer, expert_id, count)
            .expect("record hot expert");
    }
    // Warm background traffic on a few other experts.
    tracker
        .record_batch(layer, &[0, 1, 2, 100, 100, 101])
        .expect("record batch");

    let top_k = hot_coding_experts.len();
    let perm = tracker
        .compute_permutation(layer, top_k)
        .expect("compute permutation");

    assert_eq!(perm.num_experts(), NUM_EXPERTS);
    assert_eq!(perm.hot_count(), top_k);

    // 1. Verify logical_to_physical and physical_to_logical are exact inverses across all 256 experts.
    for e in 0..NUM_EXPERTS {
        let p = perm.logical_to_physical[e];
        assert_eq!(p, perm.physical_index(e).unwrap());
        assert_eq!(perm.physical_to_logical[p], e);
        assert_eq!(perm.logical_index(p).unwrap(), e);
    }
    for p in 0..NUM_EXPERTS {
        let e = perm.physical_to_logical[p];
        assert_eq!(perm.logical_to_physical[e], p);
    }

    // 2. Verify hottest top_k experts land contiguously at physical indices 0..top_k in descending order.
    let expected_hot_order: Vec<usize> = hot_coding_experts.iter().map(|&(id, _)| id).collect();
    assert_eq!(perm.hot_logical_experts(), expected_hot_order.as_slice());
    for (expected_phys, &(logical_id, _)) in hot_coding_experts.iter().enumerate() {
        assert_eq!(perm.logical_to_physical[logical_id], expected_phys);
        assert!(perm.is_hot(logical_id));
    }
    // Cold experts must reside at physical >= top_k.
    assert!(!perm.is_hot(100));
    assert!(perm.logical_to_physical[100] >= top_k);
}

#[test]
fn reorder_nvfp4_experts_preserves_bit_exact_values_through_logical_to_physical() {
    // Build 256 distinct NVFP4 experts (2 rows x 32 cols each -> 32 packed bytes + 4 scale bytes).
    let rows = 2usize;
    let cols = 32usize;
    let mut original_experts = Vec::with_capacity(NUM_EXPERTS);
    let mut original_dequant = Vec::with_capacity(NUM_EXPERTS);

    for e in 0..NUM_EXPERTS {
        let amp = 0.25 + ((e % 17) as f32) * 0.15;
        let sign = if e % 2 == 0 { 1.0 } else { -1.0 };
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let centered = ((i as f32) - 31.5) / 16.0;
                sign * amp * (centered + (e as f32) * 0.003)
            })
            .collect();
        let nv = Nvfp4Tensor::pack_f32(&vals, rows, cols).expect("pack expert NVFP4");
        original_dequant.push(nv.unpack_f32());
        original_experts.push(nv);
    }

    // Create skewed frequencies placing experts 250, 12, 137, 77, 0, 200, 99, 44 in hot 0..8.
    let mut counts = vec![1u64; NUM_EXPERTS];
    let hot_ids = [250usize, 12, 137, 77, 0, 200, 99, 44];
    for (rank, &id) in hot_ids.iter().enumerate() {
        counts[id] = 10_000 - (rank as u64) * 500;
    }

    let perm = ExpertPermutation::from_frequencies(&counts, hot_ids.len()).expect("permutation");
    let reordered = reorder_nvfp4_experts(&original_experts, &perm).expect("reorder experts");

    assert_eq!(reordered.num_experts(), NUM_EXPERTS);
    assert_eq!(reordered.rows_per_expert(), rows);
    assert_eq!(reordered.cols_per_expert(), cols);
    assert_eq!(reordered.packed_bytes_per_expert(), rows * cols / 2);
    assert_eq!(reordered.scales_per_expert(), rows * cols / 16);
    assert_eq!(
        reordered.hot_prefix_packed_bytes(),
        hot_ids.len() * (rows * cols / 2)
    );
    // Backing buffer is 2 MiB aligned for huge-page / L2 persistence compatibility.
    assert_eq!((reordered.packed_buffer().as_ptr() as usize) % HUGE_PAGE_SIZE, 0);

    // Every logical expert `e` accessed via `logical_to_physical[e]` must match bit-for-bit!
    for e in 0..NUM_EXPERTS {
        let phys = perm.logical_to_physical[e];
        let recovered = reordered.physical_expert(phys).expect("physical_expert");
        assert_eq!(recovered.packed, original_experts[e].packed);
        assert_eq!(recovered.block_scales, original_experts[e].block_scales);
        assert_eq!(
            recovered.tensor_scale.to_bits(),
            original_experts[e].tensor_scale.to_bits()
        );

        // Dequantized f32 values must be bit-exact identical to before reordering.
        let dequant_after = reordered
            .dequantize_logical_f32(e)
            .expect("dequantize_logical_f32");
        assert_eq!(dequant_after.len(), original_dequant[e].len());
        for (a, b) in dequant_after.iter().zip(original_dequant[e].iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "bit-exact mismatch for logical expert {e} at physical slot {phys}"
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn linux_aligned_huge_buffer_maps_real_2mib_anon_hugepages_unlike_alloc_zeroed_first() {
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    fn smaps_anon_hugepages_kb(addr: usize, len: usize) -> Option<usize> {
        let smaps = std::fs::read_to_string("/proc/self/smaps").ok()?;
        let end = addr.saturating_add(len);
        let mut in_range = false;
        let mut total_kb = 0usize;
        for line in smaps.lines() {
            if let Some(range) = line.split_whitespace().next()
                && let Some((lo_s, hi_s)) = range.split_once('-')
                && let (Ok(lo), Ok(hi)) = (
                    usize::from_str_radix(lo_s, 16),
                    usize::from_str_radix(hi_s, 16),
                )
            {
                in_range = hi > addr && lo < end;
                continue;
            }
            if in_range && let Some(rest) = line.strip_prefix("AnonHugePages:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                {
                    total_kb += kb;
                }
            }
        }
        Some(total_kb)
    }

    let size = 16 * 1024 * 1024usize;
    let layout = Layout::from_size_align(size, HUGE_PAGE_SIZE).unwrap();
    // Pre-fix pattern: alloc_zeroed faults 4 KiB base pages before madvise(MADV_HUGEPAGE).
    // SAFETY: valid 2 MiB-aligned 16 MiB layout.
    let pre_ptr = unsafe { alloc_zeroed(layout) };
    assert!(!pre_ptr.is_null());
    // Touch every 4 KiB page as pre-fix alloc_zeroed + write would before madvise.
    // SAFETY: pre_ptr is valid for `size` bytes.
    unsafe {
        for off in (0..size).step_by(4096) {
            std::ptr::write_volatile(pre_ptr.add(off), 0);
        }
    }
    let _ = advise_hugepages(pre_ptr, size).unwrap();
    let pre_thp_kb = smaps_anon_hugepages_kb(pre_ptr as usize, size).unwrap_or(0);
    // SAFETY: allocated with `layout`.
    unsafe { dealloc(pre_ptr, layout) };

    // Post-fix pattern: AlignedHugeBuffer issues MADV_HUGEPAGE before zero-fill page faults.
    let fixed = AlignedHugeBuffer::new_zeroed(size).expect("AlignedHugeBuffer::new_zeroed(16 MiB)");
    let post_thp_kb = smaps_anon_hugepages_kb(fixed.as_ptr() as usize, size).unwrap_or(0);
    let thp_mode = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
        .unwrap_or_default();
    eprintln!(
        "[BENCH_ITEM_G_HUGEPAGES] THP mode={} | pre-fix(alloc_zeroed->madvise) AnonHugePages={} KiB | post-fix(madvise->zero) AnonHugePages={} KiB",
        thp_mode.trim(),
        pre_thp_kb,
        post_thp_kb
    );
    if thp_mode.contains("[madvise]") {
        assert_eq!(
            pre_thp_kb, 0,
            "pre-fix alloc_zeroed-before-madvise should fault 4 KiB pages under [madvise] THP"
        );
        assert!(
            post_thp_kb >= 14 * 1024,
            "post-fix AlignedHugeBuffer must map 2 MiB hugepages under [madvise] THP, got {post_thp_kb} KiB"
        );
    }
}
