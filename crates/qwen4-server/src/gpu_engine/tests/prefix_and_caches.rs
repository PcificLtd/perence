use super::*;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::qwen4_sampler::SamplingParams;
use qwen4_core::{HardwareProfile, KvCacheDType};
use qwen4_weights::EngramCachePolicy;

#[cfg(feature = "cuda")]
#[test]
fn cuda_large_snapshot_capture_and_restore_round_trip() -> anyhow::Result<()> {
    let backend = qwen4_kernels::CudaBackend::new(0)?;
    let stream = backend.raw_stream();
    let n = 96 * 1024 * 1024 + 79;
    let bytes = (0..n).map(|i| (i * 73 + i / 4093) as u8).collect::<Vec<_>>();
    let mut device = backend.alloc_device_bytes(n)?;
    device.copy_from_host(&bytes)?;
    let mut pinned = backend.alloc_pinned_host_bytes(SNAPSHOT_BUFFER_BYTES)?;
    let src = device.device_ptr();
    let split = 80 * 1024 * 1024 + 17;
    let mut regions = [(split..n, src + split as u64), (0..split, src)];
    let payload = capture_snapshot_payload(
        pinned.as_mut(),
        &mut regions,
        n,
        || false,
        |dst, address| unsafe { backend.copy_dtoh_async_on_stream(dst, address, stream).map_err(Into::into) },
        || backend.synchronize().map_err(Into::into),
    )?;
    assert!(payload == bytes);
    let mut restored = vec![0; n];
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let aborted = upload_snapshot_region(
        Some(pinned.as_mut()),
        src,
        &restored,
        Some(&stop),
        |address, chunk| {
            unsafe { backend.copy_htod_async_on_stream(address, chunk, stream)? };
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        },
        || backend.synchronize().map_err(Into::into),
    );
    assert!(aborted.is_err());
    device.copy_to_host(&mut restored)?;
    let cut = 32 * 1024 * 1024;
    assert!(restored[..cut].iter().all(|&b| b == 0));
    assert!(restored[cut..] == bytes[cut..]);
    upload_snapshot_region(
        Some(pinned.as_mut()),
        src,
        &payload,
        None,
        |address, chunk| unsafe { backend.copy_htod_async_on_stream(address, chunk, stream).map_err(Into::into) },
        || backend.synchronize().map_err(Into::into),
    )?;
    device.copy_to_host(&mut restored)?;
    assert!(restored == bytes);
    Ok(())
}

#[test]
fn large_snapshot_capture_preserves_all_aligned_sections_and_sparse_keys() {
    let tokens = [3, 71, 42, 88, 105, 6, 0, 9, 10];
    for mtp in [false, true] {
        for ple_conv_bytes in [None, Some(43)] {
            for qsa in [None, Some(901)] {
                let sizes = CaptureSizes {
                    kv_layer_bytes: 257,
                    num_full_layers: 3,
                    mtp,
                    ssm_bytes: 315,
                    conv_bytes: 68,
                    ple_conv_bytes,
                    hc_bytes: 23,
                };
                let (spans, prompt) = plan_capture_layout(sizes, qsa, tokens.len(), Some(tokens.len()));
                let mut copies = [
                    Some(spans.full_k.clone()), Some(spans.full_v.clone()),
                    spans.mtp_k.clone(), spans.mtp_v.clone(), spans.mtp_last_hc.clone(),
                    Some(spans.ssm.clone()), Some(spans.conv.clone()), spans.ple_conv.clone(),
                    spans.qsa_pooled_k.clone(),
                ].into_iter().enumerate().filter_map(|(i, r)| r.map(|r| (r, (i as u64 + 1) << 16)))
                    .rev().collect::<Vec<_>>();
                let mut staging = [0x9c; 79];
                let mut expected = vec![0; spans.total];
                let byte = |address: u64| ((address >> 16) + address * 17) as u8;
                for (range, src) in &copies {
                    for (i, b) in expected[range.clone()].iter_mut().enumerate() {
                        *b = byte(src + i as u64);
                    }
                }
                let payload = capture_snapshot_payload(&mut staging, &mut copies, spans.total, || false, |dst, address| {
                    assert!(dst.len() <= 39);
                    for (i, b) in dst.iter_mut().enumerate() {
                        *b = byte(address + i as u64);
                    }
                    Ok(())
                }, || Ok(())).unwrap();
                assert_eq!(payload, expected);
                let raw = RawCapturedSessionState {
                    buf: payload,
                    spans,
                    tool_id: "session".into(),
                    release: "1".into(),
                    prompt_tokens: tokens.to_vec(),
                    next_rope_pos: 37,
                    kv_dtype: KvCacheDType::FP8E4M3,
                    num_full_layers: 3,
                    num_linear_layers: 7,
                    weights_fingerprint: 1234,
                };
                let expected = raw.build_memory_prefix().unwrap();
                let addr = raw.buf.as_ptr();
                let actual = raw.finish_memory_capture(prompt).unwrap();
                assert_eq!(actual.header(), expected.header());
                assert_eq!(actual.payload(), expected.payload());
                assert_eq!(actual.payload().as_ptr(), addr);
            }
        }
    }
}

#[test]
fn large_snapshot_capture_rejects_invalid_ranges_and_drains_failed_copies() {
    for mut copies in [vec![(0..3, 8), (2..4, 12)], vec![(1..5, 8)], vec![(0..4, u64::MAX)]] {
        assert!(capture_snapshot_payload(&mut [0; 8], &mut copies, 4, || false, |_, _| unreachable!(), || unreachable!()).is_err());
    }
    let mut waits = 0;
    let err = capture_snapshot_payload(&mut [0xff; 16], &mut [(0..31, 8)], 32, || false, |_, src| {
        anyhow::ensure!(src != 16, "copy failed");
        Ok(())
    }, || {
        waits += 1;
        Ok(())
    }).unwrap_err();
    assert_eq!(err.to_string(), "copy failed");
    assert_eq!(waits, 2);
}

#[test]
fn snapshot_capture_publishes_only_complete_initialized_bytes() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let bytes = vec![0x87; 8 * 1024 * 1024 + 37];
    let mut output = Vec::with_capacity(bytes.len() + 4);
    output.extend_from_slice(&[1, 2, 3, 4]);
    let ptr = output.as_ptr();
    let attempts = AtomicUsize::new(0);
    let cancelled = append_snapshot_chunk(&mut output, &bytes, &|| {
        attempts.fetch_add(1, Ordering::Relaxed) == 0
    });
    assert!(cancelled.unwrap_err().to_string().contains("cancelled"));
    assert_eq!(output, [1, 2, 3, 4]);
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = append_snapshot_chunk(&mut output, &bytes, &|| panic!("worker failed"));
    }));
    assert!(panic.is_err());
    assert_eq!(output, [1, 2, 3, 4]);
    append_snapshot_chunk(&mut output, &bytes, &|| false).unwrap();
    assert_eq!(output.as_ptr(), ptr);
    assert_eq!(&output[..4], &[1, 2, 3, 4]);
    assert_eq!(&output[4..], bytes);
    let too_many = output.capacity() - output.len() + 1;
    assert!(append_snapshot_chunk(&mut output, &bytes[..too_many], &|| false).is_err());
    assert_eq!(output.len(), bytes.len() + 4);
    assert!(capture_snapshot_payload(
        &mut [0; 8], &mut [], usize::MAX,
        || false, |_, _| unreachable!(), || unreachable!(),
    ).is_err());
}

#[test]
fn snapshot_huge_pages_stay_inside_the_uninitialized_payload() {
    use qwen4_weights::HUGE_PAGE_SIZE as PAGE;
    let mut bytes = Vec::<u8>::with_capacity(5 * PAGE);
    let spare = bytes.spare_capacity_mut();
    let offset = spare.as_ptr().align_offset(PAGE);
    let aligned = &mut spare[offset..offset + 4 * PAGE];
    let base = aligned.as_ptr() as usize;
    for (from, to, expected) in [
        (0, PAGE, Some((0, PAGE))),
        (0, PAGE - 1, None),
        (1, PAGE * 2 - 1, None),
        (1, PAGE * 2, Some((PAGE, PAGE))),
        (7, PAGE * 4 - 9, Some((PAGE, PAGE * 2))),
        (PAGE, PAGE * 4, Some((PAGE, PAGE * 3))),
    ] {
        let region = snapshot_huge_pages(&mut aligned[from..to]);
        assert_eq!(region.map(|s| (s.as_ptr() as usize - base, s.len())), expected);
    }
    assert!(bytes.is_empty());
}

#[test]
fn snapshot_memory_stays_within_the_reserved_payload_and_two_transfer_slices() {
    let mut oversized = [0xdd; 67];
    let (a, b) = split_snapshot_staging(&mut oversized, 17).unwrap();
    assert_eq!((a.len(), b.len()), (8, 8));
    a.fill(0x27);
    b.fill(0x42);
    assert_eq!(&oversized[16..], &[0xdd; 51]);
    assert!(split_snapshot_staging(&mut oversized, 1).is_err());

    let tile = 8 * 1024 * 1024;
    let mut staging = vec![0; 2 * tile + 1];
    let base = staging.as_ptr() as usize;
    let total = tile * 4 + 29;
    let mut reads = 0;
    let payload = capture_snapshot_payload(
        &mut staging,
        &mut [(0..total, 0)],
        total,
        || false,
        |dst, offset| {
            assert_eq!(dst.as_ptr() as usize, base + (reads % 2) * tile);
            assert_eq!(offset as usize, reads * tile);
            dst.fill(0x73 + reads as u8);
            reads += 1;
            Ok(())
        },
        || Ok(()),
    ).unwrap();
    assert_eq!(reads, 5);
    assert_eq!(payload.capacity(), total);
    assert_eq!(payload.len(), total);
    let mut writes = 0;
    upload_snapshot_region(
        Some(&mut staging),
        0,
        &payload,
        None,
        |offset, src| {
            assert_eq!(src.as_ptr() as usize, base + (writes % 2) * tile);
            assert_eq!(offset as usize, writes * tile);
            assert_eq!(src, &payload[writes * tile..writes * tile + src.len()]);
            assert_eq!(src[0], 0x73 + writes as u8);
            writes += 1;
            Ok(())
        },
        || Ok(()),
    ).unwrap();
    assert_eq!(writes, reads);
    assert_eq!(staging[2 * tile], 0);
}

#[test]
fn snapshot_capture_drains_inflight_bytes_on_cancellation_and_unwind() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    for panic in [false, true] {
        let reads = AtomicUsize::new(0);
        let mut waits = 0;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            capture_snapshot_payload(
                &mut [0; 16],
                &mut [(0..49, 7)],
                49,
                || {
                    let cancelled = reads.load(Ordering::Relaxed) >= 2;
                    assert!(!panic || !cancelled, "worker failed during transfer");
                    cancelled
                },
                |dst, _| {
                    reads.fetch_add(1, Ordering::Relaxed);
                    dst.fill(0x6a);
                    Ok(())
                },
                || {
                    waits += 1;
                    Ok(())
                },
            )
        }));
        if panic {
            assert!(result.is_err());
        } else {
            assert!(result.unwrap().is_err());
        }
        assert_eq!(waits, 2);
        assert_eq!(reads.into_inner(), 2);
    }
}

#[test]
fn large_snapshot_staging_keeps_protected_and_other_devices_unchanged() {
    let mut pro = HardwareProfile::rtx_pro_6000();
    let cap = 128 * 1024 * 1024;
    for bytes in [0, 1, cap - 1, cap, cap + 1, 6 * 1024 * 1024 * 1024] {
        assert_eq!(SnapshotStaging::new(&pro, false).capacity(bytes), bytes.min(cap));
        assert_eq!(SnapshotStaging::new(&pro, true).capacity(bytes), bytes);
        assert_eq!(SnapshotStaging::new(&HardwareProfile::rtx_5090(), false).capacity(bytes), bytes);
    }
    pro.unified_memory = true;
    assert_eq!(SnapshotStaging::new(&pro, false).capacity(2 * cap), 2 * cap);
}

#[test]
fn snapshot_worker_cap_grows_only_for_large_captures() {
    let mib = 1024 * 1024;
    for (bytes, capture, restore) in [
        (0, 1, 1),
        (8 * mib - 1, 1, 1),
        (8 * mib, 8, 8),
        (32 * mib, 8, 8),
        (64 * mib - 1, 8, 8),
        (64 * mib, 12, 8),
        (usize::MAX, 12, 8),
    ] {
        assert_eq!(snapshot_worker_cap(bytes, true), capture);
        assert_eq!(snapshot_worker_cap(bytes, false), restore);
    }
}

#[test]
fn ram_snapshot_parallel_copy_preserves_one_contiguous_upload_and_unused_tail() {
    let mut pro = HardwareProfile::rtx_pro_6000();
    let mode = SnapshotStaging::new(&pro, false);
    assert_eq!(mode, SnapshotStaging::Parallel);
    assert_eq!(SnapshotStaging::new(&pro, true), SnapshotStaging::Protected);
    assert_eq!(SnapshotStaging::new(&HardwareProfile::rtx_5090(), false), SnapshotStaging::Direct);
    pro.unified_memory = true;
    assert_eq!(SnapshotStaging::new(&pro, false), SnapshotStaging::Direct);
    let mut src = vec![0x37; 8 * 1024 * 1024 + 51];
    for (i, shard) in src.chunks_mut(4093).enumerate() {
        shard[0] = i as u8;
    }
    let mut dst = vec![0x89; src.len() + 33];
    let ptr = dst.as_ptr();
    let bytes = upload_via_staging(&mut dst, &src, mode, |staged| {
        assert_eq!(staged.as_ptr(), ptr);
        assert_eq!(staged, src);
        Ok(staged.len())
    }).unwrap();
    assert_eq!(bytes, src.len());
    assert!(dst[bytes..].iter().all(|&b| b == 0x89));
    assert!(upload_via_staging(&mut dst[..bytes - 1], &src, mode, |_| -> anyhow::Result<()> { unreachable!() }).is_err());
}

#[test]
fn panicking_snapshot_upload_drains_the_submitted_half_before_reuse() {
    let mut staging = [0x55; 16];
    let pending = std::cell::Cell::new(false);
    for fail_at in [0, 8, 16] {
        let mut waits = 0;
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            upload_snapshot_region(
                Some(&mut staging),
                0,
                &[0x71; 17],
                None,
                |offset, _| {
                    assert!(!pending.replace(true));
                    assert_ne!(offset, fail_at, "failure after asynchronous submission");
                    Ok(())
                },
                || {
                    assert!(pending.replace(false));
                    waits += 1;
                    Ok(())
                },
            )
        }));
        assert!(failed.is_err());
        assert!(!pending.get());
        assert_eq!(waits, fail_at / 8 + 1);
        let mut actual = Vec::new();
        upload_snapshot_region(
            Some(&mut staging),
            0,
            &[0x89; 17],
            None,
            |_, bytes| {
                actual.extend_from_slice(bytes);
                Ok(())
            },
            || Ok(()),
        ).unwrap();
        assert_eq!(actual, [0x89; 17]);
    }
}

#[test]
fn cancelled_snapshot_drains_pending_bytes_and_retries_every_boundary() {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, Ordering};
    let stop = Arc::new(AtomicBool::new(true));
    assert!(upload_snapshot_region(None, 3, &[7], Some(&stop), |_, _| unreachable!(), || unreachable!()).is_err());
    let mut staging = [0x91; 16];
    let mut output = [0x46; 35];
    let previous = [0x37; 35];
    let retry = [0x59; 35];
    for cancel_after in 0..=5 {
        let mut calls = 0;
        let pending = Cell::new(false);
        stop.store(cancel_after == 0, Ordering::Relaxed);
        let aborted = upload_snapshot_region(
            Some(&mut staging),
            0,
            &previous,
            Some(&stop),
            |offset, bytes| {
                assert!(!pending.replace(true));
                let start = offset as usize;
                output[start..start + bytes.len()].copy_from_slice(bytes);
                calls += 1;
                stop.store(calls == cancel_after, Ordering::Relaxed);
                Ok(())
            },
            || {
                assert!(pending.replace(false));
                Ok(())
            },
        );
        assert!(aborted.unwrap_err().to_string().contains("cancelled"));
        assert_eq!(calls, cancel_after);
        assert!(!pending.get());
        stop.store(false, Ordering::Relaxed);
        upload_snapshot_region(
            Some(&mut staging),
            0,
            &retry,
            Some(&stop),
            |offset, bytes| {
                let start = offset as usize;
                output[start..start + bytes.len()].copy_from_slice(bytes);
                Ok(())
            },
            || Ok(()),
        ).unwrap();
        assert_eq!(output, retry);
    }
}

#[test]
fn large_snapshot_upload_bounds_each_worker_batch_and_covers_odd_tails() {
    let block = 32 * 1024 * 1024;
    let mut staging = vec![0; 2 * (block + 1)];
    let mut src = vec![0x9e; block + 31];
    for (i, shard) in src.chunks_mut(4093).enumerate() {
        shard[0] = i as u8;
    }
    let mut seen = 0;
    let mut waits = 0;
    upload_snapshot_region(
        Some(&mut staging),
        235,
        &src,
        None,
        |address, bytes| {
            assert!(bytes.len() <= block);
            assert_eq!(address as usize, 235 + seen);
            assert_eq!(bytes, &src[seen..seen + bytes.len()]);
            seen += bytes.len();
            Ok(())
        },
        || {
            waits += 1;
            Ok(())
        },
    ).unwrap();
    assert_eq!(waits, 2);
    assert_eq!(seen, src.len());
    assert_eq!(&staging[block + 31..block + 37], &[0; 6]);
}

#[test]
fn large_snapshot_upload_ping_pongs_and_drains_the_final_transfer() {
    use std::cell::Cell;
    let payload: Vec<_> = (0..97_u8).collect();
    for len in [0, 1, 7, 8, 9, 16, 17, 97] {
        let mut staging = [0xff; 17];
        let mut output = [0xcd; 109];
        let pending = Cell::new(false);
        let base = staging.as_ptr() as usize;
        let mut calls = 0;
        upload_snapshot_region(
            Some(&mut staging),
            3,
            &payload[..len],
            None,
            |address, bytes| {
                assert!(!pending.replace(true));
                assert_eq!(bytes.as_ptr() as usize, base + calls % 2 * 8);
                assert!(!bytes.is_empty() && bytes.len() <= 8);
                let start = address as usize;
                output[start..start + bytes.len()].copy_from_slice(bytes);
                calls += 1;
                Ok(())
            },
            || {
                assert!(pending.replace(false));
                Ok(())
            },
        ).unwrap();
        assert!(!pending.get());
        assert_eq!(calls, len.div_ceil(8));
        assert_eq!(&output[3..3 + len], &payload[..len]);
        assert!(output[..3].iter().chain(&output[3 + len..]).all(|&b| b == 0xcd));
    }
    upload_snapshot_region(None, 19, &payload, None, |address, bytes| {
        assert_eq!(address, 19);
        assert_eq!(bytes.as_ptr(), payload.as_ptr());
        Ok(())
    }, || panic!("pinned input is synchronized once per snapshot")).unwrap();
    let mut waits = 0;
    let error = upload_snapshot_region(Some(&mut [0; 16]), 11, &payload, None, |address, _| {
        anyhow::ensure!(address != 19, "copy failed");
        Ok(())
    }, || {
        waits += 1;
        Ok(())
    });
    assert_eq!(error.unwrap_err().to_string(), "copy failed");
    assert_eq!(waits, 2);
    assert!(upload_snapshot_region(Some(&mut [0; 1]), 11, &payload, None, |_, _| unreachable!(), || unreachable!()).is_err());
}

#[test]
fn memory_only_static_prefixes_are_excluded_from_hibernation() {
    let dir = wave2a_unique_dir("private-prefix");
    let mut bank = qwen4_cache::ToolStateBank::open(&dir, 1 << 20).unwrap();
    let raw = t3a_blind_job(&[3, 4, 5], 0, false).raw;
    let expected = raw.build_state().unwrap();
    for (path, target) in [(Some(dir.as_path()), None), (None, Some(&bank))] {
        let durable = raw.build_static_prefix(path, target).unwrap();
        assert_eq!(durable, expected);
    }
    let protected = t3a_blind_job(&[3, 4, 5], 0, true).raw;
    assert!(protected.build_static_prefix(None, None).is_err());
    let state = raw.build_static_prefix(None, None).unwrap();
    assert_eq!(state.payload(), expected.payload());
    assert!(!state.header().has_payload_checksum());
    let mut cache = StaticPrefixStateCache::new(1);
    let now = std::time::Instant::now();
    cache.insert(None, &raw.prompt_tokens, Arc::new(state), now, 60);
    let stats = hibernate_static_cache_to_bank(&cache, &mut bank, now);
    assert_eq!(stats.skipped_states, 1);
    assert_eq!(stats.persisted_states, 0);
    assert_eq!(bank.discovered_count(), 0);
    cache.insert(None, &raw.prompt_tokens, Arc::new(expected), now, 60);
    assert_eq!(hibernate_static_cache_to_bank(&cache, &mut bank, now).persisted_states, 1);
    let mut reloaded = qwen4_cache::ToolStateBank::open(&dir, 1 << 20).unwrap();
    assert_eq!(reloaded.preload_all(true).unwrap(), 1);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn memory_only_radix_snapshot_preserves_every_section_of_a_durable_copy() {
    let mut raw = wave4b_raw_state(&(0..32).collect::<Vec<_>>());
    raw.weights_fingerprint = 77123;
    raw.tool_id = LCP_RADIX_TOOL_ID.into();
    for sparse in [false, true] {
        if sparse {
            let end = raw.buf.len();
            raw.buf.extend([73; 2112]);
            raw.spans.qsa_pooled_k = Some(end..raw.buf.len());
            raw.spans.qsa_valid_len = 32;
        }
        let durable = raw.build_state().unwrap();
        let radix = raw.build_memory_prefix().unwrap();
        assert_eq!(radix.payload(), durable.payload());
        assert_eq!(radix.prompt_tokens(), durable.prompt_tokens());
        assert_eq!(radix.qsa_valid_len(), durable.qsa_valid_len());
        assert_eq!(radix.header().weights_fingerprint, durable.header().weights_fingerprint);
        assert!(durable.header().payload_checksum_crc32c.is_some());
        assert_eq!(radix.header().payload_checksum_crc32c, None);
    }
}

#[test]
fn document_checkpoint_reuses_a_complete_page_before_the_question() {
    let mut prompt = vec![1; 3_138];
    prompt[3020] = 2;
    prompt[3117] = 2;
    prompt[3137] = 2;
    let first = document_checkpoint(&prompt, |token| token == 2).unwrap();
    assert_eq!(first, 3104);
    assert_eq!(first % qwen4_core::DEFAULT_PAGE_SIZE, 0);
    let mut follow_up = prompt[..3118].to_vec();
    follow_up.extend([7; 47]);
    assert_eq!(Some(first), document_checkpoint(&follow_up, |token| token == 2));
    assert_eq!(prompt[..first], follow_up[..first]);
}

#[test]
fn document_checkpoint_leaves_short_and_unstructured_text_unchanged() {
    for n in [0, 1, 512, 1023, LCP_RADIX_MAX_CAPTURED_TOKENS + 1] {
        assert_eq!(document_checkpoint(&vec![0; n], |_| true), None);
    }
    let mut prompt = vec![0; 1849];
    prompt[1024] = 3;
    assert_eq!(document_checkpoint(&prompt, |token| token == 3), None);
    assert_eq!(document_checkpoint(&prompt, |_| false), None);
}

#[test]
fn kv_snapshot_byte_layout_handles_bf16_and_fp8_scales() {
    assert_eq!(
        kv_layer_data_and_scale_bytes(100, KvCacheDType::BF16),
        (102_400, 0)
    );
    assert_eq!(kv_layer_snapshot_bytes(100, KvCacheDType::BF16), 102_400);

    assert_eq!(
        kv_layer_data_and_scale_bytes(100, KvCacheDType::FP8E4M3),
        (51_200, 800)
    );
    assert_eq!(kv_layer_snapshot_bytes(100, KvCacheDType::FP8E4M3), 52_000);
}

#[test]
fn snapshot_compatibility_enforces_mtp_last_hc_and_ple_conv_requirements() {
    use qwen4_cache::{SectionSpan, StateSnapshotHeader};

    let make_hdr =
        |has_mtp_kv: bool, has_ple_conv: bool, mtp_last_hc_len: usize| StateSnapshotHeader {
            version: 1,
            tool_id: "planner".to_string(),
            release: "2.0.0".to_string(),
            prompt_hash_fnv1a64: 0x1234,
            weights_fingerprint: 0,
            prompt_token_len: 4,
            next_rope_pos: 4,
            kv_dtype: KvCacheDType::FP8E4M3,
            num_full_layers: 10,
            has_mtp_kv,
            num_linear_layers: 30,
            has_ple_conv,
            full_k_bytes: SectionSpan::default(),
            full_v_bytes: SectionSpan::default(),
            mtp_k_bytes: SectionSpan::default(),
            mtp_v_bytes: SectionSpan::default(),
            mtp_last_hc_bytes: SectionSpan {
                offset: 0,
                len: mtp_last_hc_len,
            },
            ssm_bytes: SectionSpan::default(),
            conv_bytes: SectionSpan::default(),
            ple_conv_bytes: SectionSpan {
                offset: 0,
                len: if has_ple_conv { 8192 * 9 * 4 } else { 0 },
            },
            prompt_tokens_bytes: SectionSpan::default(),
            payload_checksum_fnv1a64: 0x5678,
            payload_checksum_crc32c: None,
            qsa_pooled_k_bytes: SectionSpan::default(),
            qsa_valid_len: 0,
        };

    let pos = [0, 1, 2, 3, 4, 5];
    let no_mm: &[i32] = &[];

    let legacy_no_hc = make_hdr(true, true, 0);
    assert!(!snapshot_is_compatible(
        &legacy_no_hc,
        &SnapshotCompatCtx {
            prompt_len: 6,
            kv_dtype: KvCacheDType::FP8E4M3,
            mtp_active: true,
            ple_active: true,
            mm_slots: no_mm,
            pos_t: &pos,
            pos_h: &pos,
            pos_w: &pos,
            weights_fingerprint: 0,
        },
    ));
    assert!(snapshot_is_compatible(
        &legacy_no_hc,
        &SnapshotCompatCtx {
            prompt_len: 6,
            kv_dtype: KvCacheDType::FP8E4M3,
            mtp_active: false,
            ple_active: true,
            mm_slots: no_mm,
            pos_t: &pos,
            pos_h: &pos,
            pos_w: &pos,
            weights_fingerprint: 0,
        },
    ));

    let full_hdr = make_hdr(true, true, 4 * 2048 * 4);
    assert!(snapshot_is_compatible(
        &full_hdr,
        &SnapshotCompatCtx {
            prompt_len: 6,
            kv_dtype: KvCacheDType::FP8E4M3,
            mtp_active: true,
            ple_active: true,
            mm_slots: no_mm,
            pos_t: &pos,
            pos_h: &pos,
            pos_w: &pos,
            weights_fingerprint: 0,
        },
    ));

    let no_ple = make_hdr(true, false, 4 * 2048 * 4);
    assert!(!snapshot_is_compatible(
        &no_ple,
        &SnapshotCompatCtx {
            prompt_len: 6,
            kv_dtype: KvCacheDType::FP8E4M3,
            mtp_active: true,
            ple_active: true,
            mm_slots: no_mm,
            pos_t: &pos,
            pos_h: &pos,
            pos_w: &pos,
            weights_fingerprint: 0,
        },
    ));

    let mm_in_prefix = [-1, -1, 0, -1, -1, -1];
    assert!(!snapshot_is_compatible(
        &full_hdr,
        &SnapshotCompatCtx {
            prompt_len: 6,
            kv_dtype: KvCacheDType::FP8E4M3,
            mtp_active: true,
            ple_active: true,
            mm_slots: &mm_in_prefix,
            pos_t: &pos,
            pos_h: &pos,
            pos_w: &pos,
            weights_fingerprint: 0,
        },
    ));
}

#[test]
fn tool_restore_planner_reuses_immutable_kv_prefix_on_warm_same_tool_requests() {
    use qwen4_cache::ToolStateKey;

    let planner_v2 = VramKvPrefixSig {
        key: ToolStateKey::new("planner", "2.0.0"),
        prompt_hash_fnv1a64: 0xaaaa,
        prompt_token_len: 1500,
        payload_checksum_fnv1a64: 0xbbbb,
    };
    let spark_v2 = VramKvPrefixSig {
        key: ToolStateKey::new("spark", "2.0.0"),
        prompt_hash_fnv1a64: 0xcccc,
        prompt_token_len: 900,
        payload_checksum_fnv1a64: 0xdddd,
    };

    assert_eq!(
        plan_tool_restore(None, &planner_v2, false),
        ToolRestoreMode::FullUpload
    );
    assert_eq!(
        plan_tool_restore(Some(&planner_v2), &planner_v2, false),
        ToolRestoreMode::FullUpload
    );
    assert_eq!(
        plan_tool_restore(Some(&planner_v2), &planner_v2, true),
        ToolRestoreMode::RecurrentOnlyDtod
    );
    assert_eq!(
        plan_tool_restore(Some(&planner_v2), &spark_v2, true),
        ToolRestoreMode::FullUpload
    );
}

#[test]
fn vision_batch_planner_batches_all_cache_misses_and_preserves_image_order() {
    let keys = vec![
        (101u64, (1, 16, 16)),
        (202u64, (1, 16, 16)),
        (303u64, (1, 24, 24)),
        (202u64, (1, 16, 16)),
        (404u64, (1, 16, 16)),
    ];
    let cached = [(101u64, (1, 16, 16)), (404u64, (1, 16, 16))];

    let plan = plan_vision_batch(&keys, |k| cached.contains(&k));
    assert_eq!(plan.unique_miss_indices, vec![1, 2]);
    assert_eq!(plan.slot_sources.len(), 5);
    assert_eq!(plan.slot_sources[0], VisionSlotSource::CacheHit(0));
    assert_eq!(plan.slot_sources[1], VisionSlotSource::EncodedMiss(0));
    assert_eq!(plan.slot_sources[2], VisionSlotSource::EncodedMiss(1));
    assert_eq!(plan.slot_sources[3], VisionSlotSource::EncodedMiss(0));
    assert_eq!(plan.slot_sources[4], VisionSlotSource::CacheHit(1));
}

#[test]
fn v7_vram_tool_bank_lru_tracks_multi_tool_hits_and_evicts_over_budget() {
    let mut lru = VramToolBankLru::new(150);
    assert_eq!(lru.budget_bytes(), 150);
    assert_eq!(DEFAULT_VRAM_TOOL_BANK_BYTES, 512 * 1024 * 1024);
    let k_planner = qwen4_cache::ToolStateKey::new("planner", "2.0.0");
    let k_safe = qwen4_cache::ToolStateKey::new("reviewer", "2.0.0");
    let k_ask = qwen4_cache::ToolStateKey::new("chat-assistant", "2.0.0");
    let k_extra = qwen4_cache::ToolStateKey::new("custom", "2.0.0");

    assert!(lru.insert(k_planner.clone(), 43).is_empty());
    assert!(lru.insert(k_safe.clone(), 43).is_empty());
    assert!(lru.insert(k_ask.clone(), 43).is_empty());
    assert_eq!(lru.used_bytes(), 129);
    assert!(lru.touch(&k_planner));
    assert!(lru.touch(&k_ask));

    let evicted = lru.insert(k_extra.clone(), 40);
    assert_eq!(evicted, vec![k_safe.clone()]);
    assert_eq!(lru.used_bytes(), 126);
    assert!(lru.contains(&k_planner));
    assert!(lru.contains(&k_ask));
    assert!(lru.contains(&k_extra));
    assert!(!lru.contains(&k_safe));
}

#[test]
fn v10_dual_bank_60mib_ssm_pool_and_engram_prefetch_policy() {
    let ssm_layer_bytes = 32 * 128 * 128 * 2;
    let num_linear_layers = 30;
    assert_eq!(
        v10_ssm_dual_pool_total_bytes(num_linear_layers, ssm_layer_bytes),
        60 * 1024 * 1024
    );
    assert_eq!(
        v10_ssm_dual_bank_span(0, num_linear_layers, ssm_layer_bytes),
        (0, 30 * 1024 * 1024)
    );
    assert_eq!(
        v10_ssm_dual_bank_span(1, num_linear_layers, ssm_layer_bytes),
        (30 * 1024 * 1024, 30 * 1024 * 1024)
    );
    assert_eq!(
        v10_ssm_dual_bank_span(2, num_linear_layers, ssm_layer_bytes),
        (0, 30 * 1024 * 1024)
    );
    assert_eq!(
        v10_ssm_dual_bank_span(3, num_linear_layers, ssm_layer_bytes),
        (30 * 1024 * 1024, 30 * 1024 * 1024)
    );

    assert!(!should_prefetch_engram_tokens_on_fs(
        EngramCachePolicy::RetainInHostRam,
        false
    ));
    assert!(should_prefetch_engram_tokens_on_fs(
        EngramCachePolicy::TrimHostRss,
        false
    ));
}

#[test]
fn tdd_serverless_prefill_ready_prewarm_and_host_ram_static_prefix_capacity() {
    use PrewarmTask::*;
    let plan = prewarm_plan();
    assert_eq!(PREFILL_READY_PREWARM_TASKS, 3);
    assert_eq!(
        &plan[..PREFILL_READY_PREWARM_TASKS],
        &[StateBankUpload, CublasLtPlans, QsaGraphs]
    );
    assert_eq!(
        &plan[PREFILL_READY_PREWARM_TASKS..CRITICAL_PREWARM_TASKS],
        &[StochasticGraph(1), StochasticGraph(4)]
    );

    let gib = 1024 * 1024 * 1024u64;
    assert_eq!(
        static_prefix_cache_capacity_for_host_ram(false, Some(32 * gib), Some(64 * gib)),
        16
    );
    assert_eq!(
        static_prefix_cache_capacity_for_host_ram(false, Some(32 * gib), Some(32 * gib)),
        8
    );
    assert_eq!(
        static_prefix_cache_capacity_for_host_ram(false, Some(32 * gib), Some(16 * gib)),
        4
    );
    assert_eq!(
        static_prefix_cache_capacity_for_host_ram(true, Some(128 * gib), Some(128 * gib)),
        16
    );
}

#[test]
fn tdd_multi_tenant_draft_resident_pool_isolates_tenants_and_evicts_lru_without_wiping_active_sessions() {
    let now = std::time::Instant::now();
    let mut pool = DraftResidentPool::<String>::new(2);

    assert!(
        pool.upsert(
            Some("tenant-a"),
            "ses_1",
            &[10, 20, 30, 40],
            "state-a-v1".to_string(),
            now,
            300,
        )
        .is_none()
    );
    assert!(
        pool.upsert(
            Some("tenant-b"),
            "ses_1",
            &[10, 20, 30, 40],
            "state-b-v1".to_string(),
            now,
            300,
        )
        .is_none()
    );
    assert_eq!(pool.len(), 2);

    assert_eq!(
        pool.lookup_longest_prefix(Some("tenant-a"), "ses_1", &[10, 20, 30, 40, 50], now),
        Some((4, &"state-a-v1".to_string()))
    );
    assert_eq!(
        pool.lookup_longest_prefix(Some("tenant-b"), "ses_1", &[10, 20, 30, 40, 99], now),
        Some((4, &"state-b-v1".to_string()))
    );
    assert_eq!(
        pool.lookup_longest_prefix(None, "ses_1", &[10, 20, 30, 40, 50], now),
        None
    );

    assert!(
        pool.upsert(
            Some("tenant-a"),
            "ses_1",
            &[10, 20, 30, 40, 50, 60],
            "state-a-v2".to_string(),
            now,
            300,
        )
        .is_none()
    );
    assert_eq!(pool.len(), 2);

    let evicted = pool.upsert(
        Some("tenant-c"),
        "ses_2",
        &[1, 2, 3],
        "state-c-v1".to_string(),
        now,
        300,
    );
    assert_eq!(evicted.as_deref(), Some("state-b-v1"));
    assert_eq!(pool.len(), 2);

    let promoted = pool.promote_and_take(
        Some("tenant-a"),
        "ses_1",
        &[10, 20, 30, 40, 50, 60, 70],
        now,
    );
    assert_eq!(promoted.as_deref(), Some("state-a-v2"));
    assert_eq!(pool.len(), 1);

    assert_eq!(WS_DRAFT_RADIX_CHECKPOINT_MIN_TOKENS, qwen4_core::DEFAULT_PAGE_SIZE);
}

#[test]
fn tdd_ws_prefill_multitenant_snapshots_compatible_under_dflash2_and_lookup_on_commit() {
    let now = std::time::Instant::now();
    let mut pool: DraftResidentPool<String> = DraftResidentPool::new(4);
    pool.upsert(
        Some("tenant-a"),
        "sess_a",
        &[10, 20, 30, 40, 50],
        "draft-a-5".to_string(),
        now,
        300,
    );
    pool.upsert(
        Some("tenant-b"),
        "sess_b",
        &[10, 20, 30, 40, 50, 60],
        "draft-b-6".to_string(),
        now,
        300,
    );

    assert_eq!(
        pool.lookup_longest_for_tenant(Some("tenant-a"), &[10, 20, 30, 40, 50, 60, 70], now),
        Some((5, &"draft-a-5".to_string()))
    );
    assert_eq!(
        pool.lookup_longest_for_tenant(Some("tenant-b"), &[10, 20, 30, 40, 50, 60, 70], now),
        Some((6, &"draft-b-6".to_string()))
    );
    assert_eq!(
        pool.lookup_longest_for_tenant(Some("tenant-a"), &[10, 20, 30, 40, 50], now),
        None
    );

    let src = super::GPU_ENGINE_PROD_SRC;
    let pf_start = src
        .find("pub fn prefill_prefix_only_ext(")
        .expect("prefill_prefix_only_ext");
    let pf_body = &src[pf_start..pf_start + 5500];
    assert!(
        !pf_body.contains("mtp_active: self.mtp.is_some() && self.config.mtp_steps > 0,"),
        "prefill_prefix_only_ext must use snapshot_requires_mtp_kv, not raw mtp_steps > 0"
    );
    assert!(
        pf_body.contains("super::snapshot_requires_mtp_kv("),
        "prefill_prefix_only_ext must compute compat_ctx.mtp_active via snapshot_requires_mtp_kv"
    );
}

#[test]
fn tdd_hibernate_persists_shared_tenant_prefixes_skips_run_scoped_and_reloads_cold() {
    use qwen4_cache::state_snapshot::{FrozenToolState, FrozenToolStateInput, ToolStateBank};
    use qwen4_core::KvCacheDType;

    let tmp = std::env::temp_dir().join(format!(
        "perence_hibernate_tdd_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let make_state = |tokens: &[i32]| {
        FrozenToolState::build(FrozenToolStateInput {
            tool_id: "ws_prefill".to_string(),
            release: "runtime".to_string(),
            prompt_tokens: tokens,
            next_rope_pos: tokens.len() as i32,
            kv_dtype: KvCacheDType::FP8E4M3,
            num_full_layers: 1,
            num_linear_layers: 1,
            full_k: &[1u8; 64],
            full_v: &[2u8; 64],
            mtp_k: None,
            mtp_v: None,
            mtp_last_hc: None,
            ssm: &[3u8; 64],
            conv: &[4u8; 64],
            ple_conv: None,
        })
        .expect("build state")
        .with_weights_fingerprint(0xCAFE_BABE_1234_5678)
    };

    let now = std::time::Instant::now();
    let shared_tokens: Vec<i32> = (100..132).collect();
    let secret_run_tokens: Vec<i32> = (200..232).collect();

    let mut cache = StaticPrefixStateCache::new(8);
    cache.insert(
        Some("pcific"),
        &shared_tokens,
        std::sync::Arc::new(make_state(&shared_tokens)),
        now,
        600,
    );
    cache.insert_with_run(
        Some("pcific"),
        Some("run-ephemeral-1"),
        &secret_run_tokens,
        std::sync::Arc::new(make_state(&secret_run_tokens)),
        now,
        600,
    );

    let mut bank = ToolStateBank::open(&tmp, 64 * 1024 * 1024).expect("open bank");
    let stats = hibernate_static_cache_to_bank(&cache, &mut bank, now);
    assert_eq!(stats.persisted_states, 1);
    assert_eq!(stats.failed_states, 0);
    drop(bank);

    let mut cold_bank = ToolStateBank::open(&tmp, 64 * 1024 * 1024).expect("reopen bank");
    assert_eq!(cold_bank.preload_all(true).expect("preload"), 1);

    let pcific_tool = hibernate_tool_id_for_tenant(Some("pcific"));
    let hit = cold_bank
        .resolve_for_request(Some(&pcific_tool), None, &shared_tokens)
        .expect("pcific hibernated state must reload on cold boot");
    assert_eq!(hit.header().weights_fingerprint, 0xCAFE_BABE_1234_5678);
    assert_eq!(hit.header().prompt_token_len, shared_tokens.len());

    let other_tool = hibernate_tool_id_for_tenant(Some("other-tenant"));
    assert_ne!(pcific_tool, other_tool);
    assert!(
        cold_bank
            .resolve_exact_tool(&other_tool, None, &shared_tokens)
            .is_none()
    );
    assert!(
        cold_bank
            .resolve_exact_tool(&pcific_tool, None, &secret_run_tokens)
            .is_none()
    );
    assert_eq!(
        parse_ws_contract_pair("pcific-listing:2.1.0"),
        Some(("pcific-listing", Some("2.1.0")))
    );
    assert_eq!(
        parse_ws_contract_pair("pcific-listing"),
        Some(("pcific-listing", None))
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn wave2a_zdr_session_checkpoint_writes_zero_bytes_anywhere() {
    let dir = wave2a_unique_dir("zdr");
    let mut caches = wave2a_caches(Some(dir.clone()));
    let zdr = wave2a_contract(Some("tenant"), Some("run"), true, 3600);
    let tokens: Vec<i32> = (0..64).collect();
    let out = caches
        .save_checkpoint(&zdr, &tokens, &[], &[], 64, &[7u8; 4096])
        .expect("save");
    assert_eq!(
        out,
        Some(qwen4_cache::ttl_session_cache::PutOutcome::SkippedZeroDataRetention)
    );
    assert_eq!(caches.checkpoint_count(), 0);
    assert_eq!(caches.checkpoint_ram_bytes(), 0);
    assert_eq!(caches.checkpoint_ssd_bytes(), 0);
    assert_eq!(std::fs::read_dir(&dir).expect("dir").count(), 0);
    assert!(
        caches
            .restore_checkpoint(&zdr, &tokens, &[], &[])
            .expect("restore")
            .is_none()
    );

    let emb = qwen4_cache::ttl_session_cache::VisionEmbedding {
        grid_thw: [1, 2, 2],
        num_tokens: 1,
        bf16_embeddings: vec![1, 2, 3, 4],
    };
    let out = caches.put_vision(&VisionCachePolicy::for_prewarm(Some(&zdr)), &[9u8; 32], emb).expect("put");
    assert_eq!(
        out,
        qwen4_cache::ttl_session_cache::PutOutcome::SkippedZeroDataRetention
    );
    assert_eq!(caches.vision_bytes(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wave2a_session_checkpoint_ttl_round_trip_and_tenant_isolation() {
    use qwen4_cache::ttl_session_cache::{CacheRetentionPolicy, PutOutcome, Tier};
    let mut caches = wave2a_caches(None);
    let a = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600);
    let tokens: Vec<i32> = (0..100).collect();
    assert_eq!(
        EngineSessionCaches::retention_policy(&a),
        CacheRetentionPolicy::EphemeralTtl(std::time::Duration::from_secs(600))
    );
    let out = caches
        .save_checkpoint(&a, &tokens, &[], &[], 64, &[3u8; 256])
        .expect("save");
    assert_eq!(out, Some(PutOutcome::Stored(Tier::HostRam)));
    assert_eq!(caches.checkpoint_ram_bytes(), 256);

    let mut longer = tokens.clone();
    longer.extend(100..140);
    let hit = caches
        .restore_checkpoint(&a, &longer, &[], &[])
        .expect("restore")
        .expect("hit");
    assert_eq!(hit.depth, 64);
    assert_eq!(&*hit.payload, &[3u8; 256][..]);

    let b = wave2a_contract(Some("tenant-b"), Some("run-1"), false, 600);
    assert!(
        caches
            .restore_checkpoint(&b, &longer, &[], &[])
            .expect("restore")
            .is_none()
    );
    let mut edited = longer.clone();
    edited[3] = 999;
    assert!(
        caches
            .restore_checkpoint(&a, &edited, &[], &[])
            .expect("restore")
            .is_none()
    );
    let anon = wave2a_contract(None, None, false, 600);
    assert_eq!(
        caches
            .save_checkpoint(&anon, &tokens, &[], &[], 64, &[1])
            .expect("save"),
        None
    );
    let zero = wave2a_contract(Some("tenant-a"), Some("run-2"), false, 0);
    assert_eq!(
        caches
            .save_checkpoint(&zero, &tokens, &[], &[], 64, &[1])
            .expect("save"),
        Some(PutOutcome::SkippedZeroDataRetention)
    );
    assert_eq!(caches.checkpoint_count(), 1);
}

#[test]
fn wave2a_vision_hash_lookup_is_scoped_per_tenant() {
    use qwen4_cache::ttl_session_cache::{PutOutcome, Tier, VisionEmbedding};
    let mut caches = wave2a_caches(None);
    let sha = [5u8; 32];
    let a = wave2a_contract(Some("tenant-a"), None, false, 300);
    let emb = VisionEmbedding {
        grid_thw: [1, 4, 4],
        num_tokens: 4,
        bf16_embeddings: vec![0; 16],
    };
    assert_eq!(
        caches.put_vision(&VisionCachePolicy::for_prewarm(Some(&a)), &sha, emb.clone()).expect("put"),
        PutOutcome::Stored(Tier::HostRam)
    );
    assert!(caches.lookup_vision_hash(Some("tenant-a"), &sha));
    assert!(!caches.lookup_vision_hash(Some("tenant-b"), &sha));
    assert!(!caches.lookup_vision_hash(None, &sha));
    assert_eq!(
        caches.put_vision(&VisionCachePolicy::for_prewarm(None), &sha, emb).expect("put"),
        PutOutcome::Stored(Tier::HostRam)
    );
    assert!(caches.lookup_vision_hash(None, &sha));
    assert!(!caches.lookup_vision_hash(Some("tenant-b"), &sha));
    assert_eq!(
        caches
            .lookup_vision(Some("tenant-a"), &sha)
            .map(|e| e.grid_thw),
        Some([1, 4, 4])
    );
    assert_eq!(caches.evict_expired().expect("evict"), 0);
}

#[test]
fn wave2a_vision_embedding_from_f32_packs_bf16_and_checks_shape() {
    let img = crate::qwen4_vision::PreprocessedImage {
        content_hash: 1,
        grid_thw: (1, 4, 2),
        num_patches: 8,
        num_merged_tokens: 2,
        patches_f32: Vec::new(),
        rope_cos: Vec::new(),
        rope_sin: Vec::new(),
    };
    let embeds = vec![1.0f32; 2 * qwen4_core::HIDDEN_SIZE];
    let emb = vision_embedding_from_f32(&img, &embeds).expect("pack");
    assert_eq!(emb.grid_thw, [1, 4, 2]);
    assert_eq!(emb.num_tokens, 2);
    assert_eq!(emb.bf16_embeddings.len(), 2 * qwen4_core::HIDDEN_SIZE);
    assert!(emb.bf16_embeddings.iter().all(|&h| h == 0x3f80));
    assert!(vision_embedding_from_f32(&img, &embeds[1..]).is_err());
}

#[test]
fn finish_session_key_inputs_mark_image_spans_and_mrope_positions() {
    const PAD: i32 = 248_056;
    let h1 = [1u8; 32];
    let h2 = [2u8; 32];
    let prompt = [5, PAD, PAD, 6, 7, PAD, 8];
    assert_eq!(
        image_hash_positions(&prompt, PAD, &[h1, h2]),
        Some(vec![(1, h1), (5, h2)])
    );
    assert_eq!(image_hash_positions(&[1, 2, 3], PAD, &[]), Some(Vec::new()));
    assert_eq!(image_hash_positions(&prompt, PAD, &[h1]), None);
    assert_eq!(image_hash_positions(&[1, 2], PAD, &[h1]), None);

    assert_eq!(
        mrope_positions(&[0, 1, 1], &[0, 1, 2], &[0, 2, 1]),
        vec![[0, 0, 0], [1, 1, 2], [1, 2, 1]]
    );
}

#[test]
fn finish_session_save_policy_enforces_zdr_zero_ttl_and_ids() {
    let ok = wave2a_contract(Some("t"), Some("r"), false, 3600);
    assert!(should_save_session_checkpoint(Some(&ok)));
    assert!(!should_save_session_checkpoint(None));
    assert!(!should_save_session_checkpoint(Some(&wave2a_contract(
        Some("t"),
        Some("r"),
        true,
        3600
    ))));
    assert!(!should_save_session_checkpoint(Some(&wave2a_contract(
        Some("t"),
        Some("r"),
        false,
        0
    ))));
    assert!(!should_save_session_checkpoint(Some(&wave2a_contract(
        None,
        Some("r"),
        false,
        3600
    ))));
    assert!(!should_save_session_checkpoint(Some(&wave2a_contract(
        Some("t"),
        None,
        false,
        3600
    ))));
}

#[test]
fn finish_prefix_source_picks_whichever_reuses_more_tokens() {
    assert_eq!(select_prefix_source(None, None, 100), PrefixSource::None);
    assert_eq!(select_prefix_source(Some(40), None, 100), PrefixSource::ToolBank(40));
    assert_eq!(select_prefix_source(None, Some(90), 100), PrefixSource::Session(90));
    assert_eq!(select_prefix_source(Some(40), Some(90), 100), PrefixSource::Session(90));
    assert_eq!(select_prefix_source(Some(40), Some(30), 100), PrefixSource::ToolBank(40));
    assert_eq!(select_prefix_source(Some(40), Some(40), 100), PrefixSource::ToolBank(40));
    assert_eq!(select_prefix_source(None, Some(100), 100), PrefixSource::None);
    assert_eq!(select_prefix_source(Some(10), Some(120), 100), PrefixSource::ToolBank(10));
    assert_eq!(select_prefix_source(None, Some(0), 100), PrefixSource::None);
}

#[test]
fn finish_session_payload_round_trips_live_state_bit_exactly() {
    let tokens: Vec<i32> = (0..24).map(|t| t * 7 + 1).collect();
    let full_k: Vec<u8> = (0..512u32).map(|v| (v % 251) as u8).collect();
    let full_v: Vec<u8> = (0..512u32).map(|v| (v % 13) as u8).collect();
    let ssm = vec![0xa5u8; 1024];
    let conv = vec![0x3cu8; 96];
    let ple = vec![0x11u8; 64];
    let hc = vec![0x22u8; 32];
    let mk = vec![1u8; 48];
    let mv = vec![2u8; 48];
    let with_mtp = qwen4_cache::FrozenToolState::build(qwen4_cache::FrozenToolStateInput {
        tool_id: SESSION_SNAPSHOT_TOOL_ID.to_string(),
        release: "run-1".to_string(),
        prompt_tokens: &tokens,
        next_rope_pos: 30,
        kv_dtype: KvCacheDType::FP8E4M3,
        num_full_layers: 10,
        num_linear_layers: 30,
        full_k: &full_k,
        full_v: &full_v,
        mtp_k: Some(&mk),
        mtp_v: Some(&mv),
        mtp_last_hc: Some(&hc),
        ssm: &ssm,
        conv: &conv,
        ple_conv: Some(&ple),
    })
    .expect("build")
    .with_weights_fingerprint(0xdead_beef);
    let bytes = encode_session_payload(&with_mtp);
    let back = decode_session_payload(&bytes).expect("decode");
    assert_eq!(back, with_mtp);
    assert_eq!(back.header().next_rope_pos, 30);

    let bare = qwen4_cache::FrozenToolState::build(qwen4_cache::FrozenToolStateInput {
        tool_id: SESSION_SNAPSHOT_TOOL_ID.to_string(),
        release: "run-2".to_string(),
        prompt_tokens: &tokens,
        next_rope_pos: 24,
        kv_dtype: KvCacheDType::BF16,
        num_full_layers: 10,
        num_linear_layers: 30,
        full_k: &full_k,
        full_v: &full_v,
        mtp_k: None,
        mtp_v: None,
        mtp_last_hc: None,
        ssm: &ssm,
        conv: &conv,
        ple_conv: None,
    })
    .expect("build");
    assert_eq!(
        decode_session_payload(&encode_session_payload(&bare)).expect("decode"),
        bare
    );

    assert!(decode_session_payload(&bytes[..bytes.len() - 1]).is_err());
    assert!(decode_session_payload(b"not a session payload").is_err());
    let mut tampered = bytes.clone();
    tampered.push(0);
    assert!(decode_session_payload(&tampered).is_err());
}

#[test]
fn finish_session_checkpoint_key_covers_images_and_mrope_positions() {
    let mut caches = wave2a_caches(None);
    let a = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600);
    let tokens: Vec<i32> = (0..80).collect();
    let imgs = [(3usize, [7u8; 32])];
    let mrope: Vec<[i32; 3]> = (0..80).map(|i| [i, i / 2, i % 5]).collect();
    caches
        .save_checkpoint(&a, &tokens, &imgs, &mrope, 64, &[1u8; 128])
        .expect("save");
    let hit = caches
        .restore_checkpoint(&a, &tokens, &imgs, &mrope)
        .expect("restore")
        .expect("hit");
    assert_eq!(hit.depth, 64);
    assert!(
        caches
            .restore_checkpoint(&a, &tokens, &[(3, [8u8; 32])], &mrope)
            .expect("restore")
            .is_none()
    );
    let text_only: Vec<[i32; 3]> = (0..80).map(|i| [i, i, i]).collect();
    assert!(
        caches
            .restore_checkpoint(&a, &tokens, &imgs, &text_only)
            .expect("restore")
            .is_none()
    );
}

#[test]
fn finish_session_snapshot_compat_allows_images_but_enforces_state_layout() {
    use qwen4_cache::{SectionSpan, StateSnapshotHeader};
    let hdr = |kv_dtype: KvCacheDType, has_ple_conv: bool| StateSnapshotHeader {
        version: 1,
        tool_id: SESSION_SNAPSHOT_TOOL_ID.to_string(),
        release: "run".to_string(),
        prompt_hash_fnv1a64: 0,
        weights_fingerprint: 0,
        prompt_token_len: 4,
        next_rope_pos: 9,
        kv_dtype,
        num_full_layers: 10,
        has_mtp_kv: false,
        num_linear_layers: 30,
        has_ple_conv,
        full_k_bytes: SectionSpan::default(),
        full_v_bytes: SectionSpan::default(),
        mtp_k_bytes: SectionSpan::default(),
        mtp_v_bytes: SectionSpan::default(),
        mtp_last_hc_bytes: SectionSpan::default(),
        ssm_bytes: SectionSpan::default(),
        conv_bytes: SectionSpan::default(),
        ple_conv_bytes: SectionSpan {
            offset: 0,
            len: if has_ple_conv { 8192 * 9 * 4 } else { 0 },
        },
        prompt_tokens_bytes: SectionSpan::default(),
        payload_checksum_fnv1a64: 0,
        payload_checksum_crc32c: None,
        qsa_pooled_k_bytes: SectionSpan::default(),
        qsa_valid_len: 0,
    };
    let mm = [-1, 0, 1, -1, -1, -1];
    let pos_t = [0, 1, 1, 3, 4, 5];
    let pos_h = [0, 1, 2, 3, 4, 5];
    let ctx = |kv_dtype, ple_active, mtp_active| SnapshotCompatCtx {
        prompt_len: 6,
        kv_dtype,
        mtp_active,
        ple_active,
        mm_slots: &mm,
        pos_t: &pos_t,
        pos_h: &pos_h,
        pos_w: &pos_h,
        weights_fingerprint: 0,
    };
    let good = hdr(KvCacheDType::FP8E4M3, true);
    assert!(!snapshot_is_compatible(&good, &ctx(KvCacheDType::FP8E4M3, true, false)));
    assert!(snapshot_state_is_compatible(&good, &ctx(KvCacheDType::FP8E4M3, true, false)));
    assert!(!snapshot_state_is_compatible(&good, &ctx(KvCacheDType::BF16, true, false)));
    assert!(!snapshot_state_is_compatible(
        &hdr(KvCacheDType::FP8E4M3, false),
        &ctx(KvCacheDType::FP8E4M3, true, false)
    ));
    assert!(!snapshot_state_is_compatible(&good, &ctx(KvCacheDType::FP8E4M3, true, true)));
}

#[test]
fn wave3b_vram_vision_cache_is_tenant_scoped_and_writes_through_to_l3() {
    let mut caches = wave2a_caches(None);
    let mut vram: HashSet<VramVisionKey> = HashSet::new();
    let sha = [0x5a; 32];
    let content_hash = 0xfeed_beef_u64;
    let b = wave2a_contract(Some("tenant-b"), None, false, 300);

    let (hit, writes) = wave3b_vision_trip(&mut vram, &mut caches, None, sha, content_hash);
    assert!(!hit);
    assert_eq!(writes, 1);
    assert!(caches.lookup_vision_hash(None, &sha));
    assert!(!caches.lookup_vision_hash(Some("tenant-b"), &sha));

    assert_ne!(
        vram_vision_key(None, Some(&sha), content_hash),
        vram_vision_key(Some("tenant-b"), Some(&sha), content_hash)
    );
    let (hit, writes) = wave3b_vision_trip(&mut vram, &mut caches, Some(&b), sha, content_hash);
    assert!(!hit, "tenant B must never hit the anonymous VRAM entry");
    assert_eq!(writes, 1);
    assert!(caches.lookup_vision_hash(Some("tenant-b"), &sha));
    assert!(!caches.lookup_vision_hash(Some("tenant-c"), &sha));

    let mut fresh_l3 = wave2a_caches(None);
    let (hit, writes) =
        wave3b_vision_trip(&mut vram, &mut fresh_l3, Some(&b), sha, content_hash);
    assert!(hit);
    assert_eq!(writes, 1, "VRAM hit must still populate the request's L3 scope");
    assert!(fresh_l3.lookup_vision_hash(Some("tenant-b"), &sha));

    let (_, writes) =
        wave3b_vision_trip(&mut vram, &mut fresh_l3, Some(&b), sha, content_hash);
    assert_eq!(writes, 0);
}

#[test]
fn wave3b_zdr_vision_writes_zero_l3_bytes_and_drops_its_vram_entry() {
    let mut caches = wave2a_caches(None);
    let mut vram: HashSet<VramVisionKey> = HashSet::new();
    let zdr = wave2a_contract(Some("tenant-z"), None, true, 3600);
    let (_, writes) = wave3b_vision_trip(&mut vram, &mut caches, Some(&zdr), [3; 32], 9);
    assert_eq!(writes, 0);
    assert_eq!(caches.vision_bytes(), 0);
    assert!(vram.is_empty(), "ZDR request must not leave a VRAM embedding behind");
}

#[test]
fn wave3b_vram_vision_key_falls_back_to_content_hash_without_sha() {
    let k = vram_vision_key(None, None, 0x0102_0304_0506_0708);
    assert_eq!(k.0, None);
    assert_eq!(&k.1[..8], &0x0102_0304_0506_0708u64.to_le_bytes());
    assert!(k.1[8..].iter().all(|&b| b == 0));
    let sha = [9u8; 32];
    assert_eq!(vram_vision_key(Some("t"), Some(&sha), 1), (Some("t".to_string()), sha));
    let key = vram_vision_key(None, Some(&sha), 1);
    let plan = plan_vision_l3_write_through(
        true,
        &[sha, sha],
        &[key.clone(), key],
        |_| true,
        |_| false,
    );
    assert_eq!(plan, vec![0]);
}

#[test]
fn wave3b_l1_bake_plan_requires_retainable_contract_bank_and_fitting_prompt() {
    let c = wave2a_contract(Some("t"), None, false, 300);
    let zdr = wave2a_contract(Some("t"), None, true, 300);
    assert_eq!(
        plan_l1_bake(Some(&c), true, 100, 4096),
        L1BakePlan::Bake(qwen4_cache::ToolStateKey::new("tool-a", "2.0.1"))
    );
    assert_eq!(plan_l1_bake(None, true, 100, 4096), L1BakePlan::Skip("no PERENCE tool contract"));
    assert_eq!(
        plan_l1_bake(Some(&zdr), true, 100, 4096),
        L1BakePlan::Skip("zero data retention")
    );
    assert_eq!(
        plan_l1_bake(Some(&c), false, 100, 4096),
        L1BakePlan::Skip("no tool state bank (state_dir unset)")
    );
    assert_eq!(plan_l1_bake(Some(&c), true, 0, 4096), L1BakePlan::Skip("empty prompt"));
    assert_eq!(
        plan_l1_bake(Some(&c), true, 4096, 4096),
        L1BakePlan::Skip("prompt reaches max_seq_len")
    );
}

#[test]
fn wave3b_l1_exact_hit_needs_same_length_tokens_dtype_and_weights() {
    let tokens: Vec<i32> = (0..32).collect();
    let hdr = |len: usize, fp: u64, dtype: KvCacheDType| L1StateFacts {
        prompt_token_len: len,
        matches_prefix: true,
        kv_dtype: dtype,
        weights_fingerprint: fp,
    };
    assert!(is_exact_l1_hit(&hdr(32, 7, KvCacheDType::FP8E4M3), &tokens, KvCacheDType::FP8E4M3, 7));
    assert!(!is_exact_l1_hit(&hdr(16, 7, KvCacheDType::FP8E4M3), &tokens, KvCacheDType::FP8E4M3, 7));
    assert!(!is_exact_l1_hit(&hdr(32, 8, KvCacheDType::FP8E4M3), &tokens, KvCacheDType::FP8E4M3, 7));
    assert!(!is_exact_l1_hit(&hdr(32, 7, KvCacheDType::BF16), &tokens, KvCacheDType::FP8E4M3, 7));
    let mut stale = hdr(32, 7, KvCacheDType::FP8E4M3);
    stale.matches_prefix = false;
    assert!(!is_exact_l1_hit(&stale, &tokens, KvCacheDType::FP8E4M3, 7));
}

#[test]
fn wave3b_concurrent_telemetry_falls_back_to_snapshot_while_pool_is_taken() {
    use qwen4_cache::paged_slot_pool::PoolTelemetry;
    let snap = PoolTelemetry {
        active_slots: 3,
        kv_pages_used: 40,
        kv_pages_total: 1000,
        kv_bytes_used: 0,
        kv_bytes_total: 0,
        ssm_slots_used: 3,
        ssm_slots_total: 16,
    };
    let live = PoolTelemetry {
        active_slots: 5,
        ..snap
    };
    assert_eq!(concurrent_pool_view(None, Some(snap)), Some(snap));
    assert_eq!(concurrent_pool_view(Some(live), Some(snap)), Some(live));
    assert_eq!(concurrent_pool_view(None, None), None);
    let cache = cache_snap_with_pool(crate::telemetry::CacheSnap::default(), Some(snap));
    assert_eq!((cache.kv_pages_total, cache.kv_pages_used, cache.active_slots), (1000, 40, 3));
}

#[test]
fn session_restore_borrows_all_legacy_and_compact_sections_after_validation() {
    for depth in [16, 17, 31, 32] {
        let mut raw = wave4b_raw_state(&(0..depth as i32).collect::<Vec<_>>());
        raw.weights_fingerprint = 101;
        let plan = QsaSnapshot::new(depth, 512, 2).unwrap();
        for sparse in [false, true] {
            if sparse {
                let start = raw.buf.len();
                raw.buf.extend((0..plan.bytes).map(|i| (i % 239) as u8));
                raw.spans.qsa_pooled_k = Some(start..raw.buf.len());
                raw.spans.qsa_valid_len = depth;
            }
            let encoded: Arc<[u8]> = raw.encode_ordinary_session().unwrap().into();
            let reference = decode_session_payload_ephemeral(&encoded).unwrap();
            let mut tokens = raw.prompt_tokens.clone();
            tokens.extend([5, 1]);
            let data = SessionRestore::from_payload(Arc::clone(&encoded), depth, &tokens)
                .unwrap().unwrap();
            let (h, bytes, sanitize) = data.parts();
            assert!(std::ptr::eq(bytes, &*encoded));
            assert!(!sanitize);
            assert_eq!(data.header().prompt_token_len, depth);
            assert_eq!(h.weights_fingerprint, 101);
            assert_eq!(h.next_rope_pos, raw.next_rope_pos);
            assert_eq!(data.mtp_last_hc(), reference.mtp_last_hc());
            let section = |s: qwen4_cache::SectionSpan| &bytes[s.offset..s.offset + s.len];
            for (span, expected) in [
                (h.prompt_tokens_bytes, reference.prompt_tokens_bytes()),
                (h.full_k_bytes, reference.full_k()),
                (h.full_v_bytes, reference.full_v()),
                (h.mtp_k_bytes, reference.mtp_k()),
                (h.mtp_v_bytes, reference.mtp_v()),
                (h.ssm_bytes, reference.ssm()),
                (h.conv_bytes, reference.conv()),
                (h.ple_conv_bytes, reference.ple_conv()),
                (h.qsa_pooled_k_bytes, reference.qsa_pooled_k()),
            ] {
                assert_eq!(section(span), expected);
            }
            let qsa = section(h.qsa_pooled_k_bytes);
            assert_eq!(plan.matches(depth, h.qsa_valid_len, qsa.len()), sparse);
            if sparse {
                for range in (0..2).flat_map(|layer| plan.ranges(layer)) {
                    assert_eq!(&qsa[range.clone()], &reference.qsa_pooled_k()[range]);
                }
            }
            let blind = SessionRestore::Snapshot(Arc::new(reference.with_zeroize_on_drop()));
            assert!(blind.parts().2);
            assert_eq!(blind.mtp_last_hc(), data.mtp_last_hc());
        }
    }
}

#[test]
fn session_restore_keeps_staged_disk_bytes_immutable_until_the_last_reader_releases_them() {
    use qwen4_cache::ttl_session_cache::{CheckpointStoreConfig, LookupStep};
    let dir = std::env::temp_dir().join(format!("qwen4_staged_ssd_{}", std::process::id()));
    let mut cache = EngineSessionCaches::new(
        CheckpointStoreConfig {
            ram_budget_bytes: 0,
            ssd_dir: Some(dir.clone()),
            max_ttl: std::time::Duration::from_secs(600),
        }, 4096, 0xABCD,
    ).unwrap();
    let contract = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 300);
    let tokens: Vec<i32> = (0..128).collect();
    let raw = wave4b_raw_state(&tokens);
    let bytes = raw.encode_ordinary_session().unwrap();
    cache.save_checkpoint(&contract, &tokens, &[], &[], tokens.len(), &bytes).unwrap();
    let Some(LookupStep::NeedSsdRead(pending)) =
        cache.restore_checkpoint_no_io(&contract, &tokens, &[], &[]).unwrap()
    else {
        panic!("checkpoint must be on disk");
    };
    let mut buf = Arc::new(vec![0x91; bytes.len() + 17]);
    let original = buf.as_ptr();
    let read = |buf: &mut Arc<Vec<u8>>| {
        SessionRestore::from_ssd(&pending, Some(buf), &tokens, || false).unwrap().unwrap()
    };
    let staged = read(&mut buf);
    assert_eq!(staged.parts().1.as_ptr(), original);
    assert_eq!(staged.parts().1, bytes);
    assert_eq!(staged.mtp_last_hc(), raw.build_state().unwrap().mtp_last_hc());
    assert!(Arc::get_mut(&mut buf).is_none());
    let other = read(&mut buf);
    assert_ne!(other.parts().1.as_ptr(), original);
    assert_eq!(staged.parts().1, other.parts().1);
    drop(staged);
    assert!(Arc::get_mut(&mut buf).is_some());
    assert_eq!(&buf[bytes.len()..], &[0x91; 17]);
    assert_eq!(read(&mut buf).parts().1.as_ptr(), original);
    assert_eq!(read(&mut Arc::new(vec![0; 16])).parts().1, bytes);
    assert!(SessionRestore::from_ssd(&pending, Some(&mut buf), &[0; 128], || false).unwrap().is_none());
    for cancel_at in 1..=4 {
        assert_eq!(read(&mut buf).parts().1.as_ptr(), original);
        let mut checks = 0;
        assert!(SessionRestore::from_ssd(&pending, Some(&mut buf), &tokens, || {
            checks += 1;
            checks == cancel_at
        }).unwrap().is_none());
        assert!(Arc::get_mut(&mut buf).is_some());
        assert!(buf[..bytes.len()].iter().all(|&b| b == 0));
        assert_eq!(&buf[bytes.len()..], &[0x91; 17]);
    }
    assert!(SessionRestore::from_ssd::<Vec<u8>>(&pending, None, &tokens, || true).unwrap().is_none());
    assert!(buf[..bytes.len()].iter().all(|&b| b == 0));
    assert_eq!(&buf[bytes.len()..], &[0x91; 17]);
    drop(cache);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn session_restore_requires_one_complete_kv_block_per_target_layer() {
    let raw = wave4b_raw_state(&[1, 2, 3]);
    let state = raw.build_state().unwrap();
    let h = state.header();
    assert!(validate_snapshot_layers(h, 2).is_ok());
    assert!(validate_snapshot_layers(h, 10).is_err());
    for number in [0, 1, usize::MAX] {
        let mut bad = h.clone();
        bad.num_full_layers = number;
        assert!(validate_snapshot_layers(&bad, 2).is_err());
    }
    let mut short = h.clone();
    short.full_v_bytes.len -= 1;
    assert!(validate_snapshot_layers(&short, 2).is_err());
}

#[test]
fn session_restore_rejects_a_wrong_prefix_or_malformed_sections_before_upload() {
    let tokens = vec![12, 13, -5, 717];
    let raw = wave4b_raw_state(&tokens);
    let bytes = raw.encode_ordinary_session().unwrap();
    let read = |data: &[u8], depth, prompt: &[i32]| {
        SessionRestore::from_payload(data.into(), depth, prompt)
    };
    assert!(read(&bytes, 3, &tokens).unwrap().is_none());
    assert!(read(&bytes, 4, &tokens[..3]).unwrap().is_none());
    assert!(read(&bytes, 4, &[12, 13, -5, 718]).unwrap().is_none());
    for len in [0, 7, 15, 48, bytes.len() - 1] {
        assert!(read(&bytes[..len], 4, &tokens).is_err());
    }
    let mut extra = bytes.clone();
    extra.extend([0; 17]);
    assert!(read(&extra, 4, &tokens).is_err());
    let mut corrupt = bytes.clone();
    corrupt[8..16].fill(0xff);
    assert!(read(&corrupt, 4, &tokens).is_err());
    let valid = read(&bytes, 4, &tokens).unwrap().unwrap();
    let k = valid.header().mtp_k_bytes;
    let mut missing = bytes;
    missing[k.offset - 8..k.offset].fill(0);
    missing.drain(k.offset..k.offset + k.len);
    assert!(read(&missing, 4, &tokens).is_err());
}

#[test]
fn ordinary_session_encoding_matches_durable_bytes_without_snapshot_padding() {
    for dtype in [KvCacheDType::FP8E4M3, KvCacheDType::BF16] {
        for (mtp, ple, sparse) in [
            (false, false, false),
            (true, false, false),
            (false, true, true),
            (true, true, true),
        ] {
            let mut raw = wave4b_raw_state(&[1, 0, i32::MIN, i32::MAX, -42]);
            raw.weights_fingerprint = u64::MAX;
            raw.next_rope_pos = -85;
            raw.kv_dtype = dtype;
            raw.release = "session\n\t\"/東京".into();
            if !mtp {
                raw.spans.mtp_k = None;
                raw.spans.mtp_v = None;
                raw.spans.mtp_last_hc = None;
            }
            if !ple {
                raw.spans.ple_conv = None;
            }
            if sparse {
                let start = raw.buf.len();
                raw.buf.extend([0xb5; 2112]);
                raw.spans.qsa_pooled_k = Some(start..raw.buf.len());
                raw.spans.qsa_valid_len = 5;
            }
            raw.buf.extend([0xab; 257]);
            let expected = raw.build_state().unwrap();
            let encoded = raw.encode_ordinary_session().unwrap();
            assert_eq!(encoded, encode_session_payload(&expected));
            assert_eq!(encoded.capacity(), encoded.len());
            assert_eq!(decode_session_payload(&encoded).unwrap(), expected);
        }
    }
}

#[test]
fn ordinary_session_direct_header_limit_fits_escaped_names_and_all_sections() {
    let span = qwen4_cache::SectionSpan { offset: usize::MAX, len: usize::MAX };
    let header = qwen4_cache::StateSnapshotHeader {
        version: u32::MAX,
        tool_id: "\u{1}".into(),
        release: "\u{1}".repeat(MAX_DIRECT_SESSION_ID_BYTES - 1),
        prompt_hash_fnv1a64: u64::MAX,
        prompt_token_len: usize::MAX,
        next_rope_pos: i32::MIN,
        kv_dtype: KvCacheDType::FP8E4M3,
        num_full_layers: usize::MAX,
        has_mtp_kv: false,
        num_linear_layers: usize::MAX,
        has_ple_conv: false,
        full_k_bytes: span,
        full_v_bytes: span,
        mtp_k_bytes: span,
        mtp_v_bytes: span,
        mtp_last_hc_bytes: span,
        ssm_bytes: span,
        conv_bytes: span,
        ple_conv_bytes: span,
        prompt_tokens_bytes: span,
        payload_checksum_fnv1a64: u64::MAX,
        payload_checksum_crc32c: Some(u32::MAX),
        weights_fingerprint: u64::MAX,
        qsa_pooled_k_bytes: span,
        qsa_valid_len: usize::MAX,
    };
    assert!(16 + header.to_json().len() <= qwen4_cache::HEADER_BOUNDARY_BYTES);
}

#[test]
fn ordinary_session_encoding_preserves_rejections_and_large_metadata() {
    for case in 0..6 {
        let mut raw = wave4b_raw_state(&[1, 3, 5]);
        match case {
            0 => raw.tool_id = "  ".into(),
            1 => raw.release.clear(),
            2 => raw.prompt_tokens.clear(),
            3 => raw.spans.mtp_k = None,
            4 => raw.spans.mtp_v = None,
            _ => raw.release = "\u{1}".repeat(700),
        }
        let expected = raw.build_state().unwrap_err();
        let actual = raw.encode_ordinary_session().unwrap_err();
        assert_eq!(actual.root_cause().to_string(), expected.root_cause().to_string());
    }
    let mut raw = wave4b_raw_state(&[1, 3, 5]);
    raw.release = "x".repeat(2500);
    let expected = raw.build_state().unwrap();
    assert_eq!(raw.encode_ordinary_session().unwrap(), encode_session_payload(&expected));
}

#[test]
fn wave4b_background_session_save_is_visible_to_the_next_lookup() {
    let caches = Arc::new(Mutex::new(wave2a_caches(None)));
    let contract = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600);
    let tokens: Vec<i32> = (0..40).collect();
    let raw = wave4b_raw_state(&tokens);
    let expected = raw.build_state().expect("state");

    let mut saver: BackgroundSessionSaver<Vec<u8>> = BackgroundSessionSaver::default();
    let job = SessionSaveJob {
        raw,
        contract: contract.clone(),
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let shared = Arc::clone(&caches);
    assert!(saver
        .spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            run_session_save_job(&shared, &job).expect("save");
            job.raw.buf
        })
        .is_none());
    assert!(saver.is_pending());

    let buf = saver.join().expect("worker returns the capture buffer");
    assert!(!saver.is_pending());
    assert_eq!(buf.len(), wave4b_raw_state(&tokens).spans.total, "buffer handed back intact");
    let hit = caches
        .lock()
        .unwrap()
        .restore_checkpoint(&contract, &tokens, &[], &[])
        .expect("lookup")
        .expect("checkpoint visible right after the join");
    assert_eq!(hit.depth, tokens.len());
    let state = decode_session_payload(&hit.payload).expect("decode");
    assert_eq!(state.payload(), expected.payload());
    assert_eq!(state.prompt_tokens(), tokens.as_slice());

    let job2 = SessionSaveJob {
        raw: wave4b_raw_state(&tokens[..20]),
        contract: contract.clone(),
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let shared = Arc::clone(&caches);
    saver.spawn(move || {
        run_session_save_job(&shared, &job2).expect("save");
        job2.raw.buf
    });
    drop(saver);
    let hit = caches
        .lock()
        .unwrap()
        .restore_checkpoint(&contract, &tokens[..20], &[], &[])
        .expect("lookup")
        .expect("dropped saver joined its worker");
    assert_eq!(hit.depth, 20);
}

#[test]
fn wave4b_zdr_background_save_writes_nothing() {
    let caches = Arc::new(Mutex::new(wave2a_caches(None)));
    let contract = wave2a_contract(Some("tenant-a"), Some("run-1"), true, 600);
    let tokens: Vec<i32> = (0..10).collect();
    let job = SessionSaveJob {
        raw: wave4b_raw_state(&tokens),
        contract: contract.clone(),
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let outcome = run_session_save_job(&caches, &job).expect("save");
    assert_eq!(
        outcome,
        Some(qwen4_cache::ttl_session_cache::PutOutcome::SkippedZeroDataRetention)
    );
}

#[test]
fn t3a_blind_and_zdr_runs_store_no_shared_draft_ring() {
    let now = std::time::Instant::now();
    let tokens: Vec<i32> = (0..32).collect();
    let plain = wave2a_contract(Some("t"), Some("r"), false, 300);
    let zdr = wave2a_contract(Some("t"), Some("r"), true, 300);
    let no_ttl = wave2a_contract(Some("t"), Some("r"), false, 0);
    let fence = qwen4_cache::RunDeletionFence::default();
    assert!(dflash2_session_ring_write(&fence, &plain, true, &tokens, &[], &[], now).is_none(), "blind");
    assert!(dflash2_session_ring_write(&fence, &zdr, false, &tokens, &[], &[], now).is_none(), "ZDR");
    assert!(dflash2_session_ring_write(&fence, &no_ttl, false, &tokens, &[], &[], now).is_none(), "TTL 0");
    let write = dflash2_session_ring_write(&fence, &plain, false, &tokens, &[], &[], now).expect("plain run");
    assert!(write.allow_host_spill);
    assert_eq!(write.expires_at, Some(now + std::time::Duration::from_secs(300)));
    assert_eq!(write.id.scope.owner_tenant(), Some("t"));
    assert_eq!(write.id.scope.owner_run(), Some("r"));
    let generation = match fence.admit("t", "r", now) {
        qwen4_cache::RunAdmission::Live(g) => g,
        qwen4_cache::RunAdmission::Deleted => panic!("live"),
    };
    let fenced_plain = crate::tool_routing::RequestContract { run_generation: generation, ..plain };
    fence.delete("t", "r", now);
    assert!(
        dflash2_session_ring_write(&fence, &fenced_plain, false, &tokens, &[], &[], now).is_none(),
        "deleted run must not snapshot a session draft ring"
    );
}

#[test]
fn t3a_ring_snapshot_keeps_only_covered_rows() {
    let now = std::time::Instant::now();
    let row = DFLASH2_RING_ROW_BYTES;
    assert_eq!(row * DFLASH2_SLIDING_WINDOW, DFLASH2_RING_KV_LAYER_BYTES);
    for (cov, covered) in [
        (Dflash2Coverage { from: 100, end: 300 }, [(100, 300), (0, 0)]),
        (Dflash2Coverage { from: 2000, end: 2100 }, [(2000, 2048), (0, 52)]),
    ] {
        let mut dev = T3aRingDevice::new(0x5a);
        let mut device_tier: Dflash2RingLru<T3aSnap> = Dflash2RingLru::new(1);
        let mut host_tier: Dflash2RingLru<Dflash2HostRingSnapshot> = Dflash2RingLru::new(1);
        let write = t3a_session_write("t", "r", &[1], false, None);
        dflash2_store_ring_snapshot(&mut dev, &mut device_tier, &mut host_tier, write.clone(), cov, now)
            .expect("store");
        let (snap, got) = device_tier.get(&write.id, now).expect("stored");
        assert_eq!(got, cov);
        let snap = snap.borrow();
        for region in 0..2 * DFLASH2_NUM_LAYERS {
            for slot in 0..DFLASH2_SLIDING_WINDOW {
                let at = region * DFLASH2_RING_KV_LAYER_BYTES + slot * row;
                let want = if covered.iter().any(|&(lo, hi)| (lo..hi).contains(&slot)) { 0x5a } else { 0 };
                assert!(
                    snap[at..at + row].iter().all(|b| *b == want),
                    "{cov:?}: region {region} slot {slot} should hold {want:#x}"
                );
            }
        }
    }
    let plan = dflash2_ring_copy_plan(Dflash2Coverage { from: 0, end: 5000 });
    assert!(!plan.zero_first);
    assert_eq!(plan.copies.len(), 1);
    assert_eq!(plan.copies[0], 0..dflash2_ring_kv_bytes());
}

#[test]
fn wave5b_dflash2_ring_snapshots_restore_only_the_exact_token_prefix() {
    let now = std::time::Instant::now();
    let toks: Vec<i32> = (0..300).collect();
    let id = |t: &[i32]| dflash2_tool_bank_ring_id(t);
    let mut lru: Dflash2RingLru<u32> = Dflash2RingLru::new(2);
    let key_a = id(&toks[..100]);
    lru.insert(ring_entry(key_a.clone(), Dflash2Coverage { from: 0, end: 100 }, false, None), 7, now);
    assert_eq!(lru.get(&id(&toks[..100]), now).map(|(v, c)| (*v, c)), Some((7, Dflash2Coverage { from: 0, end: 100 })));
    let mut other = toks[..100].to_vec();
    other[50] = -1;
    assert!(lru.get(&id(&other), now).is_none());
    assert!(lru.get(&id(&toks[..99]), now).is_none());
    lru.insert(ring_entry(id(&toks[..200]), Dflash2Coverage { from: 0, end: 200 }, false, None), 8, now);
    let _ = lru.get(&key_a, now);
    lru.insert(ring_entry(id(&toks[..300]), Dflash2Coverage { from: 0, end: 300 }, false, None), 9, now);
    assert!(lru.get(&key_a, now).is_some());
    assert!(lru.get(&id(&toks[..200]), now).is_none());
    assert_eq!(lru.len(), 2);
    lru.insert(ring_entry(key_a.clone(), Dflash2Coverage { from: 0, end: 100 }, false, None), 70, now);
    assert_eq!(lru.len(), 2);
    assert_eq!(lru.get(&key_a, now).map(|(v, _)| *v), Some(70));
    let mut lru1: Dflash2RingLru<u32> = Dflash2RingLru::new(1);
    assert!(lru1.insert(ring_entry(key_a.clone(), Dflash2Coverage::default(), false, None), 1, now).is_none());
    let evicted = lru1.insert(ring_entry(id(&toks[..5]), Dflash2Coverage::default(), false, None), 2, now);
    assert_eq!(evicted.map(|(e, v)| (e.id, v)), Some((key_a.clone(), 1)));
    assert_eq!(lru1.take_for_overwrite(&key_a, now).map(|(e, v)| (e.id, v)), Some((id(&toks[..5]), 2)));
    assert!(lru1.is_empty());
    assert!(lru1.take_for_overwrite(&key_a, now).is_none());
}

#[test]
fn wave6b_ring_snapshot_lru_keeps_three_l1_prefixes_next_to_thirteen_l2_sessions() {
    assert_eq!(DFLASH2_RING_SNAPSHOTS, 16);
    assert_eq!(DFLASH2_RING_SNAPSHOTS * dflash2_ring_kv_bytes(), 160 * 1024 * 1024);
    let now = std::time::Instant::now();
    let mut lru: Dflash2RingLru<u32> = Dflash2RingLru::new(DFLASH2_RING_SNAPSHOTS);
    let cov = Dflash2Coverage { from: 0, end: 10 };
    let l1: Vec<Vec<i32>> = (0..3).map(|t| vec![t, 1, 2]).collect();
    for (i, toks) in l1.iter().enumerate() {
        lru.insert(ring_entry(dflash2_tool_bank_ring_id(toks), cov, false, None), i as u32, now);
    }
    let contract = wave2a_contract(Some("t"), Some("run"), false, 300);
    for s in 0..13 {
        let id = dflash2_session_ring_id(&contract, &[100 + s, 7], &[], &[]).expect("id");
        lru.insert(ring_entry(id, cov, true, None), 10 + s as u32, now);
    }
    for toks in &l1 {
        assert!(lru.get(&dflash2_tool_bank_ring_id(toks), now).is_some(), "{toks:?} evicted");
    }
}

#[test]
fn wave7b_engram_prefetch_always_runs_on_network_filesystems() {
    assert!(should_prefetch_engram_tokens_on_fs(EngramCachePolicy::RetainInHostRam, true));
    assert!(!should_prefetch_engram_tokens_on_fs(EngramCachePolicy::RetainInHostRam, false));
    assert!(should_prefetch_engram_tokens_on_fs(EngramCachePolicy::TrimHostRss, false));
    assert!(should_prefetch_engram_tokens_on_fs(EngramCachePolicy::TrimHostRss, true));
    assert!(should_parallelize_engram_lookups(true, 2));
    assert!(should_parallelize_engram_lookups(true, 8));
    assert!(!should_parallelize_engram_lookups(true, 1));
    assert!(!should_parallelize_engram_lookups(false, 8));
}

#[test]
fn wave1b_engram_lookups_skip_fuse_io_once_warmup_holds_the_table_in_ram() {
    let retain = EngramCachePolicy::RetainInHostRam;
    assert_eq!(engram_lookup_io(retain, true, false, 8), (true, true));
    assert_eq!(engram_lookup_io(retain, true, true, 8), (false, false));
    assert_eq!(engram_lookup_io(retain, true, true, 1024), (false, false));
    assert_eq!(engram_lookup_io(retain, false, false, 8), (false, false));
    let trim = EngramCachePolicy::TrimHostRss;
    assert_eq!(engram_lookup_io(trim, false, false, 8), (true, false));
    assert_eq!(engram_lookup_io(trim, true, false, 1), (true, false));
}

#[test]
fn wave8b_ngram_key_matches_the_engram_runtime_bit_for_bit() {
    let eos = qwen4_weights::ssd_engram_runtime::PLE_DEFAULT_EOS_TOKEN_ID;
    assert_eq!(normalized_ngram_key_v18(&[]), [eos, eos, eos]);
    assert_eq!(normalized_ngram_key_v18(&[7]), [eos, eos, 7]);
    assert_eq!(normalized_ngram_key_v18(&[6, 7]), [eos, 6, 7]);
    assert_eq!(normalized_ngram_key_v18(&[5, 6, 7]), [5, 6, 7]);
    assert_eq!(normalized_ngram_key_v18(&[1, 2, 5, 6, 7]), [5, 6, 7]);
    assert_eq!(normalized_ngram_key_v18(&[5, eos, 7]), [eos, eos, 7]);
    assert_eq!(normalized_ngram_key_v18(&[eos, 6, 7]), [eos, 6, 7]);
    for h in [
        &[][..],
        &[3][..],
        &[3, 4][..],
        &[3, 4, 5][..],
        &[1, 2, 3, 4, 5][..],
        &[1, eos, 3][..],
        &[eos, 2, 3, 4][..],
        &[-1, 0, i32::MAX][..],
    ] {
        assert_eq!(normalized_ngram_key_v18(h), wave8b_reference_ngram_key(h, eos), "{h:?}");
    }
}

#[test]
fn wave8b_hot_engram_cache_hits_misses_rejects_collisions_and_overwrites() {
    let row = |v: u8| vec![v; 16];
    let mut c = HotEngramFp8Cache::new(4, 16);
    assert_eq!(c.capacity(), 4);
    assert_eq!(c.bytes(), 4 * 16);
    assert!(c.get([1, 2, 3]).is_none());
    c.insert([1, 2, 3], &row(9));
    assert_eq!(c.get([1, 2, 3]), Some(&row(9)[..]));
    c.insert([1, 2, 3], &row(4));
    assert_eq!(c.get([1, 2, 3]), Some(&row(4)[..]));

    let a = [10, 20, 30];
    let idx = HotEngramFp8Cache::mix_key(a) & 3;
    let b = (0..10_000)
        .map(|i| [i, 20, 30])
        .find(|k| *k != a && HotEngramFp8Cache::mix_key(*k) & 3 == idx)
        .expect("collision in 4 slots");
    let mut c = HotEngramFp8Cache::new(4, 16);
    c.insert(a, &row(1));
    assert!(c.get(b).is_none(), "same slot, different tag");
    c.insert(b, &row(2));
    assert_eq!(c.get(b), Some(&row(2)[..]));
    assert!(c.get(a).is_none(), "evicted by the colliding key");

    let c = HotEngramFp8Cache::new(4, 16);
    assert!(c.get([0, 0, 0]).is_none());

    assert_eq!(HOT_ENGRAM_CACHE_SLOTS, 131_072);
    assert_eq!(HOT_ENGRAM_CACHE_SLOTS * qwen4_core::HIDDEN_SIZE, 256 * 1024 * 1024);
}

#[test]
fn wave8b_hot_engram_fill_copies_hits_and_returns_only_misses() {
    let mut c = HotEngramFp8Cache::new(1024, 4);
    let slot = |k| HotEngramFp8Cache::mix_key(k) & 1023;
    assert_ne!(slot([0, 0, 1]), slot([0, 0, 3]), "the two cached keys keep their own slots");
    c.insert([0, 0, 1], &[1, 1, 1, 1]);
    c.insert([0, 0, 3], &[3, 3, 3, 3]);
    let keys = [[0, 0, 1], [0, 0, 2], [0, 0, 3], [0, 0, 4]];
    let mut out = vec![0xEEu8; 4 * 4];
    let misses = fill_hits_from_hot_engram_cache(&c, &keys, &mut out);
    assert_eq!(misses, vec![(1, [0, 0, 2]), (3, [0, 0, 4])]);
    assert_eq!(&out[0..4], &[1, 1, 1, 1]);
    assert_eq!(&out[4..8], &[0xEE; 4], "misses are left for the lookup");
    assert_eq!(&out[8..12], &[3, 3, 3, 3]);
    let misses = fill_hits_from_hot_engram_cache(&c, &keys[..1], &mut out);
    assert!(misses.is_empty());
}

#[test]
fn w6e_hot_engram_cache_on_network_fs_or_retain_in_host_ram_unless_overridden() {
    use EngramCachePolicy::*;
    assert!(should_alloc_hot_engram_cache(None, true, RetainInHostRam));
    assert!(should_alloc_hot_engram_cache(None, false, RetainInHostRam), "local SSD, RAM retained");
    assert!(should_alloc_hot_engram_cache(None, true, TrimHostRss), "network FS");
    assert!(!should_alloc_hot_engram_cache(None, false, TrimHostRss), "GB10 local NVMe");
    assert!(!should_alloc_hot_engram_cache(Some(false), true, RetainInHostRam), "env off");
    assert!(should_alloc_hot_engram_cache(Some(true), false, TrimHostRss), "env on");
}

#[test]
fn w6e_engram_fs_probe_path_follows_symlinked_model_views() {
    let root = wave2a_unique_dir("w6e-engram");
    let volume = root.join("volume");
    let view = root.join("view");
    std::fs::create_dir_all(&volume).unwrap();
    std::fs::create_dir_all(&view).unwrap();
    std::fs::write(volume.join("model-00007-of-00011.safetensors"), b"x").unwrap();
    std::fs::write(view.join("config.json"), b"{}").unwrap();
    std::os::unix::fs::symlink(
        volume.join("model-00007-of-00011.safetensors"),
        view.join("model-00007-of-00011.safetensors"),
    )
    .unwrap();
    let real = std::fs::canonicalize(volume.join("model-00007-of-00011.safetensors")).unwrap();
    assert_eq!(engram_fs_probe_path(&view), real);
    assert_eq!(engram_fs_probe_path(&volume.join("..").join("volume")), std::fs::canonicalize(&volume).unwrap().join("model-00007-of-00011.safetensors"));
    let empty = root.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    assert_eq!(engram_fs_probe_path(&empty), std::fs::canonicalize(&empty).unwrap());
    assert_eq!(engram_fs_probe_path(&root.join("missing")), root.join("missing"));
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn wave8b_knobs_parse_v18_and_engram_defaults() {
    let knobs = |vars: &'static [(&'static str, &'static str)]| {
        Wave8bKnobs::from_lookup(move |name| {
            vars.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_string())
        })
    };
    let none = knobs(&[]);
    assert!(!none.v18_lmhead_tc);
    assert!(none.v18_tc);
    assert_eq!(none.engram_ram_cache, None);
    assert_eq!(none.v17_tc_min_b, 5);
    assert!(knobs(&[("QWEN4_V18_LMHEAD_TC", "1")]).v18_lmhead_tc);
    assert!(!knobs(&[("QWEN4_V18_TC", "0")]).v18_tc);
    assert_eq!(knobs(&[("QWEN4_ENGRAM_RAM_CACHE", "off")]).engram_ram_cache, Some(false));
    assert_eq!(knobs(&[("QWEN4_ENGRAM_RAM_CACHE", "1")]).engram_ram_cache, Some(true));
    assert_eq!(knobs(&[("QWEN4_V17_TC_MIN_B", "3")]).v17_tc_min_b, 3);
    assert!(need_network_engram_io(true, false));
    assert!(!need_network_engram_io(true, true));
    assert!(!need_network_engram_io(false, false));
    assert!(!need_network_engram_io(false, true));
}

#[test]
fn wave13_dflash2_fp8_cache_roundtrip_and_invalidation() {
    let dir = std::env::temp_dir().join(format!(
        "qwen4_wave13_df2_cache_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(DFLASH2_FP8_CACHE_FILENAME);
    let cfg = Dflash2Config {
        target_layer_ids: DFLASH2_TARGET_LAYER_IDS,
        mask_token_id: DFLASH2_MASK_TOKEN_ID,
        block_size: DFLASH2_BLOCK_SIZE,
        rms_norm_eps: 1e-6,
        rope_theta: 1e7,
    };
    let compact_bf16 = vec![0x3Cu8, 0x00, 0x3D, 0x11, 0x40, 0x22, 0x41, 0x33];
    let fp8_weights = vec![0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC];
    let fp8_scales = vec![0.125f32, 0.25, 0.5];
    let fp = 0xDEAD_BEEF_CAFE_BABEu64;

    write_dflash2_fp8_cache(
        &path,
        fp,
        &cfg,
        &compact_bf16,
        &fp8_weights,
        &fp8_scales,
    )
    .expect("write cache");

    let hit = read_dflash2_fp8_cache(
        &path,
        fp,
        &cfg,
        compact_bf16.len(),
        fp8_weights.len(),
        fp8_scales.len(),
    )
    .expect("read valid cache")
    .expect("expected cache hit");
    assert_eq!(hit.compact_bf16, compact_bf16);
    assert_eq!(hit.fp8_weights, fp8_weights);
    assert_eq!(hit.fp8_scales, fp8_scales);

    assert!(
        read_dflash2_fp8_cache(
            &path,
            fp ^ 1,
            &cfg,
            compact_bf16.len(),
            fp8_weights.len(),
            fp8_scales.len(),
        )
        .expect("mismatch read")
        .is_none()
    );
    assert!(
        read_dflash2_fp8_cache(
            &path,
            fp,
            &cfg,
            compact_bf16.len(),
            fp8_weights.len() + 1,
            fp8_scales.len(),
        )
        .expect("size mismatch read")
        .is_none()
    );
    std::fs::write(&path, b"Q4DF2FP8short").unwrap();
    assert!(
        read_dflash2_fp8_cache(
            &path,
            fp,
            &cfg,
            compact_bf16.len(),
            fp8_weights.len(),
            fp8_scales.len(),
        )
        .expect("truncated read")
        .is_none()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wave13_background_session_saver_tagged_avoids_cross_run_stall() {
    use std::sync::mpsc;
    let mut saver: BackgroundSessionSaver<u32> = BackgroundSessionSaver::default();
    let (tx, rx) = mpsc::channel::<()>();
    let (done_tx, done_rx) = mpsc::channel::<()>();

    let reclaimed = saver.spawn_tagged(Some("run-a".to_string()), move || {
        let _ = rx.recv();
        101
    });
    assert!(reclaimed.is_empty());

    let reclaimed = saver.spawn_tagged(Some("run-b".to_string()), move || {
        let _ = done_tx.send(());
        202
    });
    assert!(reclaimed.is_empty());
    done_rx.recv().unwrap();

    let t0 = std::time::Instant::now();
    let got_c = saver.join_for_run_id(Some("run-c"));
    assert!(t0.elapsed() < std::time::Duration::from_millis(200));
    assert!(!got_c.contains(&101));

    tx.send(()).unwrap();
    let mut all = got_c;
    all.extend(saver.join_for_run_id(Some("run-a")));
    all.extend(saver.join_all());
    all.sort_unstable();
    assert_eq!(all, vec![101, 202]);
    assert!(!saver.is_pending());
}

#[test]
fn wave13_boot_stats_json_includes_dflash2_prepare_and_cache_hit() {
    let stats = BootStats {
        dflash2_load_ms: 22.5,
        dflash2_prepare_ms: 310.0,
        dflash2_fp8_cache_hit: true,
        ..BootStats::default()
    };
    let j = stats.to_json(None);
    assert_eq!(j["dflash2_load_ms"], 22.5);
    assert_eq!(j["dflash2_prepare_ms"], 310.0);
    assert_eq!(j["dflash2_fp8_cache_hit"], true);
}

#[test]
fn wave14_session_saver_allows_full_c16_burst_and_caps_idle_pinned_pool() {
    assert_eq!(SESSION_SAVER_MAX_INFLIGHT, qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS);
    let mut pool: Vec<u32> = Vec::new();
    for i in 0..10u32 {
        push_pinned_buf_capped(&mut pool, i, SESSION_PINNED_POOL_MAX_IDLE);
    }
    assert_eq!(pool.len(), SESSION_PINNED_POOL_MAX_IDLE);
    assert_eq!(pool, vec![0, 1, 2, 3]);
}

#[test]
fn need_network_engram_io_truth_table() {
    assert!(need_network_engram_io(true, false));
    assert!(!need_network_engram_io(true, true));
    assert!(!need_network_engram_io(false, false));
    assert!(!need_network_engram_io(false, true));
}

#[test]
fn wave3c_shortlist_updates_batch_into_one_rebuild_and_engram_windows_keep_3_tokens() {
    let base: Vec<i32> = (0..10).collect();
    let mut batched = DynamicShortlistAppendix::new(&base);
    let mut serial = DynamicShortlistAppendix::new(&base);
    for slot in 0..4 {
        batched.register_slot(slot, &[100 + slot as i32]);
        serial.register_slot(slot, &[100 + slot as i32]);
    }
    assert!(batched.take_dirty() && serial.take_dirty());
    let accepted: Vec<Vec<i32>> = (0..4).map(|s| vec![200 + s, 300 + s, 5]).collect();
    batched.add_tokens_for_slots((0..4).map(|s| (s, accepted[s].as_slice())));
    for (s, toks) in accepted.iter().enumerate() {
        serial.add_tokens_for_slots([(s, toks.as_slice())]);
    }
    assert_eq!(batched.tokens(), serial.tokens());
    assert!(batched.take_dirty());
    assert!(!batched.take_dirty(), "one upload per round");
    batched.add_tokens_for_slots((0..4).map(|s| (s, &accepted[s][1..2])));
    assert!(!batched.take_dirty());
    batched.add_tokens_for_slots([(0, &[5][..])]);
    assert!(!batched.take_dirty());

    let long: Vec<i32> = (0..50_000).collect();
    let short = [7, 8];
    let histories: Vec<&[i32]> = vec![&long, &short];
    let drafts: Vec<i32> = (1000..1022).collect();
    let mut buf = Vec::new();
    let ranges = engram_verify_windows(&histories, &drafts, 12, &mut buf);
    assert_eq!(ranges.len(), 24);
    assert_eq!(buf.len(), 3 + 11 + 2 + 11, "never the whole 50K history");
    assert_eq!(&buf[ranges[0].clone()], &[49_997, 49_998, 49_999]);
    assert_eq!(&buf[ranges[3].clone()], &[49_997, 49_998, 49_999, 1000, 1001, 1002]);
    assert_eq!(&buf[ranges[12].clone()], &[7, 8]);
    assert_eq!(*buf[ranges[23].clone()].last().expect("row"), 1021);
    for (ci, history) in histories.iter().enumerate() {
        for j in 0..12 {
            let full = [*history, &drafts[ci * 11..ci * 11 + j]].concat();
            let w = &buf[ranges[ci * 12 + j].clone()];
            let tail = |v: &[i32]| v[v.len().saturating_sub(3)..].to_vec();
            assert_eq!(tail(w), tail(&full), "slot {ci} row {j}");
        }
    }
}

#[test]
fn l1_cow_fresh_run_id_without_l2_checkpoint_is_eligible() {
    assert_eq!(l1_cow_prefix_tokens(Some(102_591), None, 110_000, false), Some(102_591));
    assert_eq!(l1_cow_prefix_tokens(Some(4096), Some(2048), 8192, false), Some(4096));
    assert_eq!(l1_cow_prefix_tokens(Some(4096), Some(4096), 8192, false), Some(4096));
}

#[test]
fn l1_cow_skipped_when_longer_l2_checkpoint_hits_or_images_present() {
    assert_eq!(l1_cow_prefix_tokens(Some(4096), Some(6000), 8192, false), None);
    assert_eq!(l1_cow_prefix_tokens(Some(4096), None, 8192, true), None);
    assert_eq!(l1_cow_prefix_tokens(None, None, 8192, false), None);
    assert_eq!(l1_cow_prefix_tokens(Some(8192), None, 8192, false), None);
}

#[test]
fn l1_cow_zdr_request_writes_zero_session_bytes() {
    let mut caches = wave2a_caches(None);
    let zdr = wave2a_contract(Some("tenant"), Some("run"), true, 3600);
    let tokens: Vec<i32> = (0..64).collect();
    assert!(!should_save_session_checkpoint(Some(&zdr)));
    let depth = caches
        .restore_checkpoint(&zdr, &tokens, &[], &[])
        .expect("lookup")
        .map(|hit| hit.depth);
    assert_eq!(depth, None);
    assert_eq!(l1_cow_prefix_tokens(Some(48), depth, 64, false), Some(48));
    assert_eq!(caches.checkpoint_count(), 0);
    assert_eq!(caches.checkpoint_ram_bytes(), 0);
    assert_eq!(caches.checkpoint_ssd_bytes(), 0);
}

#[test]
fn shared_prefix_peak_and_total_survive_slot_release() {
    use qwen4_cache::paged_slot_pool::SlotPriority;
    let mut s = wave2c_scheduler(8, 1024);
    let hint = L1PrefixHint { key: 0xC3, tokens: 64 };
    let a = s
        .admit_with_shared_prefix(1, SlotPriority::Interactive, 100, 8, Some(hint))
        .expect("admit a");
    assert!(s.pin_l1_prefix(a.slot, hint).expect("pin"));
    assert_eq!(s.shared_prefix_pages_saved_total(), 0, "first admission copies");
    let b = s
        .admit_with_shared_prefix(2, SlotPriority::Interactive, 90, 8, Some(hint))
        .expect("admit b");
    let c = s
        .admit_with_shared_prefix(3, SlotPriority::Interactive, 80, 8, Some(hint))
        .expect("admit c");
    assert_eq!(s.shared_prefix_pages_saved(), 8);
    for slot in [a.slot, b.slot, c.slot] {
        s.release(slot).expect("release");
    }
    assert_eq!(s.shared_prefix_pages_saved(), 0, "live gauge drops to zero");
    assert_eq!(s.shared_prefix_pages_saved_peak(), 8);
    assert_eq!(s.shared_prefix_pages_saved_total(), 8);
    let d = s
        .admit_with_shared_prefix(4, SlotPriority::Interactive, 70, 8, Some(hint))
        .expect("admit d");
    s.release(d.slot).expect("release d");
    assert_eq!(s.shared_prefix_pages_saved_peak(), 8);
    assert_eq!(s.shared_prefix_pages_saved_total(), 12);
}

#[test]
fn wave3c_l1_prefix_alignment_and_pad_hint() {
    assert!(!l1_prefix_is_page_aligned(0));
    assert!(l1_prefix_is_page_aligned(16));
    assert!(l1_prefix_is_page_aligned(4096));
    assert!(!l1_prefix_is_page_aligned(4100));
    assert_eq!(pad_l1_prompt_hint(4096), 0);
    assert_eq!(pad_l1_prompt_hint(4100), 12);
    assert_eq!(pad_l1_prompt_hint(1), 15);
}

#[test]
fn wave3c_scheduler_shares_pinned_l1_prefix_pages_aligned_and_unaligned() {
    use qwen4_cache::paged_slot_pool::SlotPriority;
    let mut s = wave2c_scheduler(8, 1024);
    let aligned = L1PrefixHint { key: 0xA1, tokens: 64 };
    let a = s
        .admit_with_shared_prefix(1, SlotPriority::Interactive, 100, 8, Some(aligned))
        .expect("admit a");
    assert_eq!((a.shared_rows, a.boundary_copy), (0, None));
    assert!(s.pin_l1_prefix(a.slot, aligned).expect("pin"));
    assert!(!s.pin_l1_prefix(a.slot, aligned).expect("pin twice"), "already pinned");
    let a_pages = s.slot_state(a.slot).expect("a").page_table.clone();
    let b = s
        .admit_with_shared_prefix(2, SlotPriority::Interactive, 90, 8, Some(aligned))
        .expect("admit b");
    assert_eq!((b.shared_rows, b.boundary_copy), (64, None));
    let b_pages = s.slot_state(b.slot).expect("b").page_table.clone();
    assert_eq!(b_pages.len(), 90usize.div_ceil(16));
    assert_eq!(b_pages[..4], a_pages[..4]);
    assert!(b_pages[4..].iter().all(|p| !a_pages.contains(p)));
    assert_eq!(s.shared_prefix_pages_saved(), 4);

    let unaligned = L1PrefixHint { key: 0xB2, tokens: 70 };
    let c = s
        .admit_with_shared_prefix(3, SlotPriority::Interactive, 120, 8, Some(unaligned))
        .expect("admit c");
    assert!(s.pin_l1_prefix(c.slot, unaligned).expect("pin unaligned"));
    let c_pages = s.slot_state(c.slot).expect("c").page_table.clone();
    let d = s
        .admit_with_shared_prefix(4, SlotPriority::Interactive, 75, 8, Some(unaligned))
        .expect("admit d");
    assert_eq!(d.shared_rows, 64);
    let copy = d.boundary_copy.expect("tail copy");
    assert_eq!((copy.src_page, copy.copy_tokens), (c_pages[4], 6));
    let d_pages = s.slot_state(d.slot).expect("d").page_table.clone();
    assert_eq!(d_pages[..4], c_pages[..4]);
    assert_eq!(d_pages[4], copy.dst_page);
    assert_ne!(d_pages[4], c_pages[4]);
    assert_eq!(s.shared_prefix_pages_saved(), 8);

    let e = s
        .admit_with_shared_prefix(5, SlotPriority::Interactive, 40, 8, Some(aligned))
        .expect("admit e");
    assert_eq!(e.shared_rows, 0);
    let f = s
        .admit_with_shared_prefix(6, SlotPriority::Interactive, 100, 8, Some(L1PrefixHint { key: 0xA1, tokens: 48 }))
        .expect("admit f");
    assert_eq!(f.shared_rows, 0);

    for slot in [a.slot, b.slot, c.slot, d.slot, e.slot, f.slot] {
        s.release(slot).expect("release");
    }
    assert_eq!(s.telemetry().kv_pages_used, 4 + 5, "pins hold 4 + ceil(70 / 16) pages");
    assert!(s.evict_lru_shared_prefix() && s.evict_lru_shared_prefix());
    assert!(!s.evict_lru_shared_prefix());
    assert_eq!(s.telemetry().kv_pages_used, 0);
}

#[test]
fn wave3c_driver_shares_l1_prefix_pages_and_interleaves_short_prompts() {
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    let hint = L1PrefixHint { key: 0x7001, tokens: 32 };
    for id in 1..=6u64 {
        be.l1_hints.insert(id, hint);
    }
    let mut sched = wave2c_scheduler(8, 4096);
    let jobs = vec![wave2c_job(1, 40, 6, None, None, &log), wave2c_job(2, 40, 6, None, None, &log)];
    let mut arrivals: Vec<_> = (3..=6u64).rev().map(|id| wave2c_job(id, 40, 4, None, None, &log)).collect();
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || arrivals.pop());

    assert!(be.single.is_empty());
    for id in 1..=6u64 {
        assert!(wave2c_done(&log, id).completion_tokens > 0, "job {id} finished");
    }
    assert_eq!(be.prefills.len(), 6);
    assert_eq!(be.prefill_shared[0], (1, 0));
    assert!(be.prefill_shared[1..].iter().all(|&(_, rows)| rows == 32), "{:?}", be.prefill_shared);
    assert!(sched.interleaved_prefill_admissions() >= 1, "arrivals were admitted mid-decode");
    assert_eq!(sched.telemetry().kv_pages_used, 2);
    assert!(sched.evict_lru_shared_prefix());
    assert!(!sched.evict_lru_shared_prefix());
    assert_eq!(sched.telemetry().kv_pages_used, 0);
}

#[test]
fn wave3c_shared_prefix_rows_are_never_copied_and_the_key_tracks_the_snapshot() {
    let pt = [7u32, 3, 9, 4];
    let all = kv_page_copy_plan(&pt, 60);
    assert_eq!(kv_page_copy_plan_after_shared(&pt, 60, 0), all);
    let tail = kv_page_copy_plan_after_shared(&pt, 60, 32);
    assert_eq!(
        tail,
        vec![
            KvPageCopy { src_row: 32, dst_row: 9 * 16, rows: 16 },
            KvPageCopy { src_row: 48, dst_row: 4 * 16, rows: 12 },
        ]
    );
    assert!(kv_page_copy_plan_after_shared(&pt, 60, 64).is_empty());

    use qwen4_cache::SectionSpan;
    let mut hdr = qwen4_cache::StateSnapshotHeader {
        version: 1,
        tool_id: "grep".into(),
        release: "r1".into(),
        prompt_hash_fnv1a64: 11,
        weights_fingerprint: 0,
        prompt_token_len: 40,
        next_rope_pos: 40,
        kv_dtype: KvCacheDType::FP8E4M3,
        num_full_layers: 10,
        has_mtp_kv: false,
        num_linear_layers: 30,
        has_ple_conv: false,
        full_k_bytes: SectionSpan::default(),
        full_v_bytes: SectionSpan::default(),
        mtp_k_bytes: SectionSpan::default(),
        mtp_v_bytes: SectionSpan::default(),
        mtp_last_hc_bytes: SectionSpan::default(),
        ssm_bytes: SectionSpan::default(),
        conv_bytes: SectionSpan::default(),
        ple_conv_bytes: SectionSpan::default(),
        prompt_tokens_bytes: SectionSpan::default(),
        payload_checksum_fnv1a64: 22,
        payload_checksum_crc32c: None,
        qsa_pooled_k_bytes: SectionSpan::default(),
        qsa_valid_len: 0,
    };
    let key = l1_prefix_key(&hdr);
    assert_eq!(key, l1_prefix_key(&hdr.clone()));
    hdr.payload_checksum_fnv1a64 = 23;
    assert_ne!(key, l1_prefix_key(&hdr));
    hdr.payload_checksum_fnv1a64 = 22;
    hdr.release = "r2".into();
    assert_ne!(key, l1_prefix_key(&hdr));
}

#[test]
fn agent4a3_spec_graph_cache_warms_then_captures_then_replays_and_stays_bounded() {
    let mut cache: SpecGraphCache<u32> = SpecGraphCache::default();
    let key = concurrent_spec_graph_key(8, 8, true, false, 1);
    let on = |cache: &mut SpecGraphCache<u32>, key| cache.action(key, true, true, false);
    assert_eq!(on(&mut cache, key), SpecGraphAction::Eager, "1st round warms plans eagerly");
    assert_eq!(on(&mut cache, key), SpecGraphAction::Capture, "2nd round captures");
    cache.insert(key, 7);
    assert_eq!(on(&mut cache, key), SpecGraphAction::Replay);
    assert_eq!(cache.get(key), Some(&7));
    assert_eq!(cache.action(key, true, true, true), SpecGraphAction::Eager);
    assert_eq!(cache.action(key, false, true, false), SpecGraphAction::Eager);
    assert_eq!(cache.action(key, true, false, false), SpecGraphAction::Eager);
    let bad = concurrent_spec_graph_key(16, 12, true, false, 1);
    assert_eq!(on(&mut cache, bad), SpecGraphAction::Eager);
    assert_eq!(on(&mut cache, bad), SpecGraphAction::Capture);
    cache.mark_failed(bad);
    assert_eq!(on(&mut cache, bad), SpecGraphAction::Eager);
    assert_eq!(on(&mut cache, bad), SpecGraphAction::Eager);
    for c in 2..2 + CONCURRENT_SPEC_GRAPH_CACHE_MAX {
        let k2 = concurrent_spec_graph_key(c, 12, false, false, 1);
        cache.insert(k2, c as u32);
        assert!(cache.len() <= CONCURRENT_SPEC_GRAPH_CACHE_MAX);
        assert_eq!(on(&mut cache, key), SpecGraphAction::Replay);
    }
    assert_eq!(cache.len(), CONCURRENT_SPEC_GRAPH_CACHE_MAX);
    assert_eq!(cache.get(key), Some(&7), "hot key survives");
    assert_eq!(cache.get(concurrent_spec_graph_key(2, 12, false, false, 1)), None, "LRU evicted");
}

#[test]
fn agent4a3_verify_plan_overlaps_engram_upload_with_layer0() {
    use SpecVerifyStage as S;
    let pos = |plan: &[S], s: S| plan.iter().position(|&x| x == s);
    let overlap = concurrent_spec_verify_plan(true, true);
    assert_eq!(
        overlap,
        vec![
            S::RecordBeforeVerify,
            S::VerifyLayer0,
            S::EngramUploadSide,
            S::WaitEngram,
            S::VerifyRest,
            S::RecordAfterForward,
            S::LmHeadVerify,
            S::RecordAfterLmhead,
            S::Rollback,
            S::RecordAfterRollback,
        ]
    );
    let sync = concurrent_spec_verify_plan(true, false);
    assert!(pos(&sync, S::VerifyLayer0) < pos(&sync, S::EngramUploadMain));
    assert!(pos(&sync, S::EngramUploadMain) < pos(&sync, S::VerifyRest));
    assert_eq!(pos(&sync, S::WaitEngram), None);
    assert_eq!(pos(&sync, S::EngramUploadSide), None);
    for side in [true, false] {
        let plan = concurrent_spec_verify_plan(false, side);
        assert!(!plan.iter().any(|s| matches!(s, S::EngramUploadMain | S::EngramUploadSide | S::WaitEngram)));
        assert_eq!(plan.len(), 8);
    }
    for plan in [overlap, sync] {
        assert!(pos(&plan, S::RecordBeforeVerify) < pos(&plan, S::VerifyLayer0));
        assert!(pos(&plan, S::VerifyRest) < pos(&plan, S::RecordAfterForward));
        assert!(pos(&plan, S::RecordAfterForward) < pos(&plan, S::LmHeadVerify));
        assert!(pos(&plan, S::LmHeadVerify) < pos(&plan, S::RecordAfterLmhead));
        assert!(pos(&plan, S::RecordAfterLmhead) < pos(&plan, S::Rollback));
        assert!(pos(&plan, S::Rollback) < pos(&plan, S::RecordAfterRollback));
    }
    assert_eq!(SpecVerifyStage::VerifyLayer0.graph_stage(), Some(0));
    assert_eq!(SpecVerifyStage::VerifyRest.graph_stage(), Some(1));
    assert_eq!(SpecVerifyStage::LmHeadVerify.graph_stage(), Some(2));
    assert_eq!(SpecVerifyStage::Rollback.graph_stage(), Some(3));
    assert_eq!(SpecVerifyStage::WaitEngram.graph_stage(), None);
}

#[test]
fn agent4a3_engram_rows_buffer_is_disjoint_from_layer0_inputs() {
    let src = super::GPU_ENGINE_PROD_SRC;
    let body = |name: &str| -> &str {
        let (start, line) = src
            .match_indices(name)
            .map(|(i, _)| (i, src[..i].rfind('\n').map_or(0, |n| n + 1)))
            .find(|&(i, line)| {
                let pre = src[line..i].trim_start();
                pre.is_empty() || pre == "pub(in crate::gpu_engine) "
            })
            .unwrap_or_else(|| panic!("missing {name}"));
        let indent_len = src[line..start].len() - src[line..start].trim_start().len();
        let end = format!("\n{}}}\n", &src[line..line + indent_len]);
        let rest = &src[start..];
        &rest[..rest.find(end.as_str()).expect("fn end")]
    };
    let reader = ["s.ple_engram", "_in.device_ptr()"].concat();
    assert_eq!(src.matches(reader.as_str()).count(), 1);
    assert!(body("fn launch_ple_projections(").contains(reader.as_str()));
    let engram = ["ple_", "engram"].concat();
    let ple = ["launch_ple", "_projections"].concat();
    for f in ["fn dispatch_layer(", "fn launch_spec_verify_layer0("] {
        let b = body(f);
        assert!(!b.contains(engram.as_str()), "{f} reads Engram rows");
        assert!(!b.contains(ple.as_str()), "{f} runs the PLE");
    }
    assert!(body("fn launch_spec_verify_rest(").contains(ple.as_str()));
    let up = body("fn upload_engram_rows_on_stream(");
    assert!(up.contains("ple_engram_fp8") && up.contains("ple_engram_in"));
    assert!(!up.contains("hc_streams") && !up.contains("qkv_buf") && !up.contains("d_tokens"));
}

#[test]
fn l1_prefix_sharing_only_checks_the_prefix_for_images() {
    let pad = 151_655;
    let prompt = [1, 2, 3, 4, pad, pad, 9];
    assert!(l1_prefix_is_text_only(&prompt, 4, pad), "image after the L1 prefix still shares");
    assert!(!l1_prefix_is_text_only(&prompt, 5, pad));
    assert!(l1_prefix_is_text_only(&prompt, 0, pad));
    assert!(!l1_prefix_is_text_only(&prompt, 99, pad), "clamped to the prompt");
}

#[test]
fn w6e_mrope_next_pos_of_a_checkpoint_prefix_ignores_the_rows_behind_it() {
    let t = [0, 1, 2, 3, 3, 3, 3, 5, 6];
    let h = [0, 1, 2, 3, 3, 4, 4, 5, 6];
    let w = [0, 1, 2, 3, 4, 3, 4, 5, 6];
    assert_eq!(mrope_next_pos(&t, &h, &w), 7);
    assert_eq!(mrope_next_pos(&t[..7], &h[..7], &w[..7]), 5);
    assert_eq!(mrope_next_pos(&[], &[], &[]), 0);
}

#[test]
fn w6e_safe_session_checkpoint_depth_ends_at_the_last_turn_boundary() {
    use crate::qwen4_tokenizer::IM_END_ID;
    let user1: Vec<i32> = (5_000..5_100).collect();
    let user2: Vec<i32> = (6_000..6_020).collect();
    let t1 = w6e_chat(true, &[("user", &user1)]);
    let d1 = safe_session_checkpoint_depth(&t1).expect("turn boundary");
    assert_eq!(t1[d1 - 1], IM_END_ID);
    assert_eq!(t1.len() - d1, 8, "newline + `<|im_start|>assistant\n<think>\n\n</think>\n`");
    let t2 = w6e_chat(true, &[("user", &user1), ("assistant", &[7_000]), ("user", &user2)]);
    assert_eq!(&t2[..d1], &t1[..d1], "turn 2 extends turn 1's checkpoint");
    let full_len_shared = t1.iter().zip(&t2).take_while(|(a, b)| a == b).count();
    assert!(full_len_shared < t1.len(), "a full-prompt checkpoint would miss");
    let d2 = safe_session_checkpoint_depth(&t2).unwrap();
    assert!(d2 > d1 && t2[d2 - 1] == IM_END_ID);
    let t1_on = w6e_chat(false, &[("user", &user1)]);
    let d1_on = safe_session_checkpoint_depth(&t1_on).unwrap();
    assert_eq!(t1_on.len() - d1_on, 5);
    let t2_on = w6e_chat(false, &[("user", &user1), ("assistant", &[7_000]), ("user", &user2)]);
    assert_eq!(&t2_on[..d1_on], &t1_on[..d1_on]);
    assert_eq!(&t1[..d1], &w6e_chat(true, &[("user", &user1)])[..d1]);
    let diverge = t1.iter().zip(&t1_on).take_while(|(a, b)| a == b).count();
    assert!(diverge < d1.min(d1_on));
    assert_eq!(safe_session_checkpoint_depth(&[1, 2, 3]), None);
    assert_eq!(safe_session_checkpoint_depth(&t1[..d1]), None);
    let short = [1, IM_END_ID, 198, 5];
    assert_eq!(safe_session_checkpoint_depth(&short), None);
    assert!(MIN_SESSION_CHECKPOINT_TOKENS > short.len());
}

#[test]
fn e3_released_slots_are_scrubbed_before_their_pages_return_with_the_zdr_flag() {
    let log = Wave2cLogRef::default();
    let mut be = e3_backend();
    let mut sched = wave2c_scheduler(4, 4096);
    let jobs = vec![
        wave2c_job(1, 20, 5, Some(crate::tool_routing::RequestPriority::Interactive), None, &log),
        wave2c_job(2, 40, 5, None, None, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(be.scrubs.len(), 2);
    let zdr: Vec<bool> = be.scrubs.iter().map(|s| s.2).collect();
    assert!(zdr.contains(&true) && zdr.contains(&false));
    for (_, pages, _) in &be.scrubs {
        assert!(!pages.is_empty(), "every private page is scrubbed");
    }
    let mut counts: Vec<usize> = be.scrubs.iter().map(|s| s.1.len()).collect();
    counts.sort_unstable();
    assert_eq!(counts, vec![2, 3]);
    assert_eq!(sched.telemetry().kv_pages_used, 0);
}

#[test]
fn t3a_yielded_zdr_job_scrubs_the_global_copy_on_handoff_and_on_failure() {
    use crate::tool_routing::RequestPriority::Interactive;
    for fail_handoff in [false, true] {
        let log = Wave2cLogRef::default();
        let mut be = e3_backend();
        be.fail_handoff = fail_handoff;
        let mut sched = wave2c_scheduler(4, 4096);
        let mut arrival = Some(wave2c_job(2, 30, 6, None, None, &log));
        let mut polls = 0;
        run_concurrent_batch_with(&mut be, Some(&mut sched), vec![wave2c_job(1, 20, 12, Some(Interactive), None, &log)], || {
            polls += 1;
            if polls == 2 { arrival.take() } else { None }
        });
        assert_eq!(be.yields, vec![(1, 2)]);
        assert_eq!(be.global_scrubs, 1, "fail_handoff={fail_handoff}: the yielded ZDR state stayed in the global copy");
        assert_eq!(sched.telemetry().kv_pages_used, 0);
    }
}

#[test]
fn t3a_zdr_completion_scrubs_each_slot_and_each_global_copy() {
    use crate::tool_routing::RequestPriority::Interactive;
    let log = Wave2cLogRef::default();
    let mut be = T3aScrubBackend::new();
    let mut sched = wave2c_scheduler(4, 4096);
    let jobs = vec![
        wave2c_job(1, 20, 3, Some(Interactive), None, &log),
        wave2c_job(2, 20, 3, Some(Interactive), None, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(be.slot_scrubs.len(), 2);
    assert!(be.slot_scrubs.iter().all(|s| s.2));
    assert_eq!((t3a_count(&be.global_scrubs, 1), t3a_count(&be.global_scrubs, 2)), (1, 1));
    be.assert_no_protected_global();
}

#[test]
fn t3a_promoted_zdr_straggler_scrubs_slot_and_global_on_every_exit() {
    use crate::tool_routing::RequestPriority::Interactive;
    let log = Wave2cLogRef::default();
    let mut be = T3aScrubBackend::new();
    be.promo = Some(T3aPromo::Finish);
    let mut sched = wave2c_scheduler(16, 4096);
    let jobs = vec![
        wave2c_job(1, 16, 3, Some(Interactive), None, &log),
        wave2c_job(2, 16, 20, Some(Interactive), None, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(be.promotions, 1);
    assert_eq!(wave2c_done(&log, 2).completion_tokens, 20);
    assert_eq!(be.slot_scrubs.len(), 2, "both slots scrubbed");
    assert_eq!(t3a_count(&be.global_scrubs, 2), 2, "prefill and promotion copies both scrubbed");
    be.assert_no_protected_global();
    assert_eq!(sched.telemetry().kv_pages_used, 0);

    let log = Wave2cLogRef::default();
    let mut be = T3aScrubBackend::new();
    be.promo = Some(T3aPromo::PreemptAfter(3));
    let mut sched = wave2c_scheduler(16, 4096);
    let jobs = vec![
        wave2c_job(1, 16, 2, Some(Interactive), None, &log),
        wave2c_job(2, 16, 25, Some(Interactive), None, &log),
    ];
    let mut late = Some(wave2c_job(3, 16, 4, Some(Interactive), None, &log));
    let mut poll = 0usize;
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || {
        poll += 1;
        if poll == 3 { late.take() } else { None }
    });
    assert_eq!(be.preemptions, 1);
    assert!(be.promotions >= 2);
    assert_eq!(wave2c_done(&log, 2).completion_tokens, 25);
    assert_eq!(wave2c_done(&log, 3).completion_tokens, 4);
    assert_eq!(
        t3a_count(&be.global_scrubs, 2),
        1 + be.promotions,
        "the preempted promotion's global copy was not scrubbed"
    );
    assert_eq!(be.slot_scrubs.len(), 3);
    be.assert_no_protected_global();

    let log = Wave2cLogRef::default();
    let mut be = T3aScrubBackend::new();
    be.promo = Some(T3aPromo::FailCopy);
    let mut sched = wave2c_scheduler(16, 4096);
    let jobs = vec![
        wave2c_job(1, 16, 2, Some(Interactive), None, &log),
        wave2c_job(2, 16, 20, Some(Interactive), None, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(be.promotions, 1);
    assert!(log.lock().unwrap().done.iter().any(|(j, r)| *j == 2 && r.is_err()));
    assert_eq!(be.slot_scrubs.len(), 2);
    assert_eq!(t3a_count(&be.global_scrubs, 2), 2, "the failed promotion's global copy was not scrubbed");
    be.assert_no_protected_global();
    assert_eq!(sched.telemetry().kv_pages_used, 0);
}

#[test]
fn t3a_scrub_all_setting_scrubs_global_copies_of_ordinary_requests() {
    for scrub_all in [true, false] {
        let log = Wave2cLogRef::default();
        let mut be = T3aScrubBackend::new();
        be.scrub_all = scrub_all;
        be.promo = Some(T3aPromo::Finish);
        let mut sched = wave2c_scheduler(16, 4096);
        let jobs = vec![wave2c_job(1, 16, 3, None, None, &log), wave2c_job(2, 16, 20, None, None, &log)];
        run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
        assert_eq!(be.promotions, 1);
        if scrub_all {
            assert_eq!(t3a_count(&be.global_scrubs, 1), 1);
            assert_eq!(t3a_count(&be.global_scrubs, 2), 2, "prefill and promoted copies");
            be.assert_no_protected_global();
        } else {
            assert!(be.global_scrubs.is_empty(), "ordinary requests keep their state for reuse");
        }
        assert_eq!(be.slot_scrubs.len(), 2, "slot scrubs are always offered, with the ZDR flag");
        assert!(be.slot_scrubs.iter().all(|s| !s.2));
    }
}

#[test]
fn t3a_chunked_prefill_scrubs_the_global_copy_when_it_finishes_or_fails() {
    use crate::tool_routing::RequestPriority::Background;
    for fail_chunk in [false, true] {
        let log = Wave2cLogRef::default();
        let mut be = T3aScrubBackend::new();
        be.chunked = true;
        be.fail_chunk = fail_chunk;
        let mut sched = wave2c_scheduler(4, 1024);
        let jobs = vec![wave2c_job(1, 4096, 2, Some(Background), None, &log)];
        run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
        assert_eq!(log.lock().unwrap().done[0].1.is_err(), fail_chunk);
        assert_eq!(be.global_scrubs, [1], "fail_chunk={fail_chunk}: the chunked global copy was not scrubbed");
        assert_eq!(be.slot_scrubs.len(), 1);
        be.assert_no_protected_global();
        assert_eq!(sched.telemetry().kv_pages_used, 0);
    }
}

#[test]
fn e3_vram_scrub_policy_and_page_runs() {
    assert!(should_scrub_slot_vram(true, false));
    assert!(should_scrub_slot_vram(false, true));
    assert!(!should_scrub_slot_vram(false, false));
    assert!(parse_scrub_vram_env(Some("1")));
    assert!(parse_scrub_vram_env(Some("true")));
    assert!(!parse_scrub_vram_env(Some("0")));
    assert!(!parse_scrub_vram_env(None));
    assert_eq!(coalesce_page_runs(&[4, 5, 6, 9, 10, 2]), vec![(4, 3), (9, 2), (2, 1)]);
    assert!(coalesce_page_runs(&[]).is_empty());
}

#[test]
fn e3_final_turn_and_no_cache_write_requests_save_no_l2_checkpoint() {
    let ok = wave2a_contract(Some("t"), Some("r"), false, 300);
    assert!(should_save_session_checkpoint(Some(&ok)));
    let privacy = |cache_write: bool, final_turn: bool| crate::tool_routing::PrivacyPolicy {
        zdr: false,
        cache_ttl_secs: 300,
        cache_write,
        final_turn,
        priority: None,
        cache_key: None,
        cache_key_rejected: false,
        cache_turn: None,
    };
    assert!(should_save_session_checkpoint_with_privacy(Some(&ok), Some(&privacy(true, false))));
    assert!(should_save_session_checkpoint_with_privacy(Some(&ok), None));
    assert!(!should_save_session_checkpoint_with_privacy(Some(&ok), Some(&privacy(true, true))));
    assert!(!should_save_session_checkpoint_with_privacy(Some(&ok), Some(&privacy(false, false))));
    let zdr = wave2a_contract(Some("t"), Some("r"), true, 300);
    assert!(!should_save_session_checkpoint_with_privacy(Some(&zdr), Some(&privacy(true, false))));
}

#[test]
fn track_g_blind_l2_seal_open_round_trip_and_fail_closed() {
    use qwen4_cache::{BlindCacheError, SealOutcome};
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let contract = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 300);
    let (key_a, key_b) = (track_g_key(0x11), track_g_key(0x22));
    let tokens: Vec<i32> = (0..24).map(|t| t * 3 + 1).collect();
    let state = track_g_state(&tokens);
    let payload = encode_session_payload(&state);

    let sealed = blind
        .seal_checkpoint(&key_a, &contract, Some(1), track_g_prefix(&tokens, &[]), &payload, TRACK_G_T0)
        .expect("seal");
    assert!(matches!(sealed, SealOutcome::Sealed { .. }), "{sealed:?}");
    let stats = blind.stats();
    assert_eq!((stats.active_runs, stats.seals, stats.hits), (1, 1, 0));
    assert!(stats.bytes >= payload.len(), "only ciphertext + tags are counted");

    let mut next_turn = tokens.clone();
    next_turn.extend([900, 901, 902]);
    let opened = blind
        .open_checkpoint(&key_a, &contract, Some(2), track_g_prefix(&next_turn, &[]), TRACK_G_T0 + 1)
        .expect("matching key opens");
    assert_eq!(opened, state);
    assert_eq!(blind.stats().hits, 1);

    assert_eq!(
        blind
            .open_checkpoint(&key_b, &contract, Some(2), track_g_prefix(&next_turn, &[]), TRACK_G_T0 + 1)
            .unwrap_err(),
        BlindCacheError::WrongKey
    );
    let other_tenant = wave2a_contract(Some("tenant-b"), Some("run-1"), false, 300);
    assert_eq!(
        blind
            .open_checkpoint(&key_a, &other_tenant, Some(2), track_g_prefix(&next_turn, &[]), TRACK_G_T0 + 1)
            .unwrap_err(),
        BlindCacheError::NotFound
    );
    let mut edited = next_turn.clone();
    edited[0] += 1;
    assert_eq!(
        blind
            .open_checkpoint(&key_a, &contract, Some(2), track_g_prefix(&edited, &[]), TRACK_G_T0 + 1)
            .unwrap_err(),
        BlindCacheError::NotFound
    );
    assert_eq!(blind.stats().hits, 1);

    assert!(!blind.delete_run("tenant-b", "run-1"));
    assert!(blind.delete_run("tenant-a", "run-1"));
    let stats = blind.stats();
    assert_eq!((stats.active_runs, stats.bytes, stats.deletes), (0, 0, 1));
    assert_eq!(
        blind
            .open_checkpoint(&key_a, &contract, Some(2), track_g_prefix(&next_turn, &[]), TRACK_G_T0 + 2)
            .unwrap_err(),
        BlindCacheError::RunClosed
    );
    assert_eq!(
        blind
            .seal_checkpoint(&key_a, &contract, Some(3), track_g_prefix(&tokens, &[]), &payload, TRACK_G_T0 + 2)
            .unwrap_err(),
        BlindCacheError::RunClosed
    );

    let zdr = wave2a_contract(Some("tenant-a"), Some("run-2"), true, 300);
    let no_ttl = wave2a_contract(Some("tenant-a"), Some("run-3"), false, 0);
    for c in [&zdr, &no_ttl] {
        assert_eq!(
            blind.seal_checkpoint(&key_a, c, None, track_g_prefix(&tokens, &[]), &payload, TRACK_G_T0),
            Ok(SealOutcome::SkippedZeroTtl)
        );
    }
    assert_eq!(blind.stats().active_runs, 0);
}

#[test]
fn track_g_blind_l2_checkpoint_is_bound_to_image_hashes() {
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let contract = wave2a_contract(Some("t"), Some("r"), false, 300);
    let key = track_g_key(0x33);
    let tokens: Vec<i32> = (0..16).collect();
    let payload = encode_session_payload(&track_g_state(&tokens));
    let image = [(4usize, [0xcdu8; 32])];
    blind
        .seal_checkpoint(&key, &contract, None, track_g_prefix(&tokens, &image), &payload, TRACK_G_T0)
        .expect("seal");
    assert!(
        blind
            .open_checkpoint(&key, &contract, None, track_g_prefix(&tokens, &image), TRACK_G_T0)
            .is_ok()
    );
    let other = [(4usize, [0xefu8; 32])];
    assert_eq!(
        blind
            .open_checkpoint(&key, &contract, None, track_g_prefix(&tokens, &other), TRACK_G_T0)
            .unwrap_err(),
        qwen4_cache::BlindCacheError::NotFound
    );
}

#[test]
fn track_g_delete_run_caches_shreds_blind_run_and_evicts_plaintext_checkpoints() {
    let sessions = Arc::new(Mutex::new(wave2a_caches(None)));
    let fence = sessions.lock().unwrap().run_fence();
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::clone(&fence));
    let key = track_g_key(0x44);
    let tokens: Vec<i32> = (0..12).collect();
    let payload = encode_session_payload(&track_g_state(&tokens));
    for run in ["r1", "r2"] {
        let c = wave2a_contract(Some("t"), Some(run), false, 300);
        sessions
            .lock()
            .unwrap()
            .save_checkpoint(&c, &tokens, &[], &[], tokens.len(), &payload)
            .expect("save");
        blind
            .seal_checkpoint(&key, &c, None, track_g_prefix(&tokens, &[]), &payload, TRACK_G_T0)
            .expect("seal");
    }

    let handles = sessions.lock().unwrap().run_scoped_handles();
    let deletion = delete_run_caches(
        &fence,
        &blind,
        &sessions,
        &handles,
        "t",
        "r1",
        std::time::Instant::now(),
    );
    assert!(deletion.blind_erased);
    assert!(matches!(deletion.checkpoints, CheckpointEviction::Evicted(1)));
    assert_eq!(sessions.lock().unwrap().checkpoint_count(), 1);
    assert_eq!(blind.stats().active_runs, 1);

    let held = sessions.lock().unwrap();
    let deletion = delete_run_caches(
        &fence,
        &blind,
        &sessions,
        &handles,
        "t",
        "r2",
        std::time::Instant::now(),
    );
    assert!(deletion.blind_erased);
    assert_eq!(blind.stats().active_runs, 0);
    let CheckpointEviction::Deferred(cleanup) = deletion.checkpoints else {
        panic!("store was locked, eviction must be deferred");
    };
    drop(held);
    cleanup.join().expect("deferred eviction");
    assert_eq!(sessions.lock().unwrap().checkpoint_count(), 0);
}

#[test]
fn track_g_final_turn_reads_blind_checkpoint_seals_nothing_and_closes_run() {
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let key = track_g_key(0x55);
    let tokens: Vec<i32> = (0..20).collect();
    let state = track_g_state(&tokens);
    let payload = encode_session_payload(&state);
    let turn1 = wave2a_contract(Some("t"), Some("r"), false, 300);
    blind
        .seal_checkpoint(&key, &turn1, Some(1), track_g_prefix(&tokens, &[]), &payload, TRACK_G_T0)
        .expect("seal");

    let final_ext = GenerateRequestExt {
        contract: Some(wave2a_contract(Some("t"), Some("r"), false, 0)),
        blind_cache_key: Some(key.clone()),
        cache_turn: Some(2),
        final_turn: true,
        ..GenerateRequestExt::default()
    };
    assert!(!session_checkpoint_save_allowed(&final_ext));
    let contract = final_ext.contract.as_ref().unwrap();
    let opened = blind
        .open_checkpoint(&key, contract, final_ext.cache_turn, track_g_prefix(&tokens, &[]), TRACK_G_T0 + 1)
        .expect("final turn may read");
    assert_eq!(opened, state);
    assert_eq!(blind.stats().seals, 1, "the final turn sealed nothing new");

    assert!(blind.close_run_after_final_turn(
        final_ext.contract.as_ref(),
        final_ext.blind_cache_key.as_ref(),
        final_ext.final_turn,
    ));
    assert_eq!(blind.stats().active_runs, 0);
    assert_eq!(
        blind
            .open_checkpoint(&key, contract, Some(3), track_g_prefix(&tokens, &[]), TRACK_G_T0 + 2)
            .unwrap_err(),
        qwen4_cache::BlindCacheError::RunClosed
    );

    let mid_ext = GenerateRequestExt {
        contract: Some(turn1.clone()),
        blind_cache_key: Some(key.clone()),
        ..GenerateRequestExt::default()
    };
    assert!(session_checkpoint_save_allowed(&mid_ext));
    assert!(!blind.close_run_after_final_turn(mid_ext.contract.as_ref(), Some(&key), false));
}

#[test]
fn track_g_plaintext_restore_falls_back_to_the_tenant_static_prefix() {
    use qwen4_cache::ttl_session_cache::TENANT_STATIC_PREFIX_RUN_ID;
    let mut caches = wave2a_caches(None);
    let tokens: Vec<i32> = (0..16).collect();
    let shared = wave2a_contract(Some("t"), Some(TENANT_STATIC_PREFIX_RUN_ID), false, 300);
    caches
        .save_checkpoint(&shared, &tokens, &[], &[], 10, b"tenant-prefix")
        .expect("save");
    let fresh_run = wave2a_contract(Some("t"), Some("brand-new-run"), false, 300);
    let hit = caches
        .restore_checkpoint(&fresh_run, &tokens, &[], &[])
        .expect("lookup")
        .expect("tenant prefix hit");
    assert_eq!((hit.depth, &*hit.payload), (10, &b"tenant-prefix"[..]));
    let other_tenant = wave2a_contract(Some("u"), Some("brand-new-run"), false, 300);
    assert!(caches.restore_checkpoint(&other_tenant, &tokens, &[], &[]).expect("lookup").is_none());
}

#[test]
fn track_g_blind_background_save_seals_ciphertext_and_skips_the_plaintext_store() {
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let key = track_g_key(0x66);
    let contract = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600);
    let tokens: Vec<i32> = (0..40).collect();
    let raw = wave4b_raw_state(&tokens);
    let expected = raw.build_state().expect("state");
    let job = SessionSaveJob {
        raw,
        contract: contract.clone(),
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let outcome = run_blind_session_save_job(&blind, &key, Some(1), &job).expect("seal");
    assert!(matches!(outcome, qwen4_cache::SealOutcome::Sealed { .. }), "{outcome:?}");
    let state = blind
        .open_checkpoint(&key, &contract, Some(2), track_g_prefix(&tokens, &[]), unix_now_secs())
        .expect("open");
    assert_eq!(state.payload(), expected.payload());
    assert_eq!(state.prompt_tokens(), tokens.as_slice());
}

#[test]
fn t3a_blind_save_returns_a_fully_zeroized_capture_buffer_to_the_pool() {
    let caches = Mutex::new(wave2a_caches(None));
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let key = track_g_key(0x66);
    let tokens: Vec<i32> = (0..40).collect();

    for (turn, extra) in [(1u64, 4096usize), (2, 64)] {
        let job = t3a_blind_job(&tokens[..40 - turn as usize * 8], extra, true);
        let total = job.raw.buf.as_ref().len();
        let buf = run_session_save_and_recycle(&caches, Some((&blind, &key, Some(turn))), job);
        assert_eq!(buf.len(), total, "the pool gets the same allocation back");
        assert!(buf.iter().all(|b| *b == 0), "turn {turn}: plaintext survived in the pooled buffer");
    }
    assert_eq!(blind.stats().seals, 2, "the checkpoints were still sealed");
    let mut plain = lock_session_caches(&caches);
    assert!(plain.restore_checkpoint(&wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600), &tokens, &[], &[])
        .expect("lookup")
        .is_none(), "a blind save never reaches the plaintext store");
}

#[test]
fn t3a_failed_blind_save_still_zeroizes_the_capture_buffer() {
    let caches = Mutex::new(wave2a_caches(None));
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let key = track_g_key(0x66);
    let mut job = t3a_blind_job(&(0..24).collect::<Vec<i32>>(), 512, true);
    job.contract = wave2a_contract(None, Some("run-1"), false, 600);
    let buf = run_session_save_and_recycle(&caches, Some((&blind, &key, Some(1))), job);
    assert_eq!(blind.stats().seals, 0);
    assert!(buf.iter().all(|b| *b == 0), "an error exit returned plaintext to the pool");
}

#[test]
fn t3a_panicking_blind_save_zeroizes_the_capture_buffer_before_freeing_it() {
    let zero_at_free = Arc::new(Mutex::new(None));
    let raw = wave4b_raw_state(&(0..16).collect::<Vec<i32>>());
    let mut spans = raw.spans.clone();
    spans.ssm = spans.total..spans.total + 1;
    let probe = T3aDropProbe {
        bytes: raw.buf.clone(),
        zero_at_free: Arc::clone(&zero_at_free),
    };
    let job = SessionSaveJob {
        raw: RawCapturedSessionState {
            buf: SanitizingCaptureBuf::new(probe, true),
            spans,
            tool_id: raw.tool_id.clone(),
            release: raw.release.clone(),
            prompt_tokens: raw.prompt_tokens.clone(),
            next_rope_pos: raw.next_rope_pos,
            kv_dtype: raw.kv_dtype,
            num_full_layers: raw.num_full_layers,
            num_linear_layers: raw.num_linear_layers,
            weights_fingerprint: raw.weights_fingerprint,
        },
        contract: wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600),
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let mut saver: BackgroundSessionSaver<T3aDropProbe> = BackgroundSessionSaver::default();
    assert!(saver
        .spawn(move || {
            let caches = Mutex::new(wave2a_caches(None));
            let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
            let key = track_g_key(0x66);
            run_session_save_and_recycle(&caches, Some((&blind, &key, Some(1))), job)
        })
        .is_none());
    assert!(saver.join().is_none(), "the worker panicked, so nothing returns to the pool");
    assert_eq!(*zero_at_free.lock().unwrap(), Some(true), "the buffer was freed holding plaintext");
}

#[test]
fn t3a_blind_restore_staging_is_zeroized_in_full_after_every_upload() {
    let mut staging = vec![T3A_SENTINEL; 256];
    let large: Vec<u8> = (0..200u8).map(|b| b | 1).collect();
    let small = vec![0x5au8; 48];

    for payload in [&large, &small] {
        let mut seen = Vec::new();
        upload_via_staging(&mut staging, payload, SnapshotStaging::Protected, |bytes| {
            seen = bytes.to_vec();
            Ok(())
        })
        .expect("upload");
        assert_eq!(&seen, payload, "the upload saw exactly the payload");
        assert!(staging.iter().all(|b| *b == 0), "plaintext survived in the staging buffer");
    }

    let err = upload_via_staging(&mut staging, &large, SnapshotStaging::Protected, |_| -> anyhow::Result<()> {
        anyhow::bail!("injected H2D failure")
    });
    assert!(err.is_err());
    assert!(staging.iter().all(|b| *b == 0), "an error exit left plaintext in staging");

    let mut staging = vec![T3A_SENTINEL; 64];
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = upload_via_staging(&mut staging, &small, SnapshotStaging::Protected, |_| -> anyhow::Result<()> {
            panic!("injected panic mid-upload")
        });
    }));
    assert!(unwound.is_err());
    assert!(staging.iter().all(|b| *b == 0), "a panic left plaintext in staging");

    let mut staging = vec![T3A_SENTINEL; 64];
    upload_via_staging(&mut staging, &small, SnapshotStaging::Direct, |_| Ok(())).expect("upload");
    assert_eq!(&staging[..48], small.as_slice());
    assert!(staging[48..].iter().all(|b| *b == T3A_SENTINEL));
}

#[test]
fn t3a_opened_blind_checkpoint_zeroizes_on_drop_and_plaintext_ones_do_not() {
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let key = track_g_key(0x66);
    let contract = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600);
    let tokens: Vec<i32> = (0..24).collect();
    let state = track_g_state(&tokens);
    let payload = encode_session_payload(&state);
    blind
        .seal_checkpoint(&key, &contract, Some(1), track_g_prefix(&tokens, &[]), &payload, unix_now_secs())
        .expect("seal");
    let opened = blind
        .open_checkpoint(&key, &contract, Some(2), track_g_prefix(&tokens, &[]), unix_now_secs())
        .expect("open");
    assert!(opened.zeroizes_on_drop(), "decrypted blind state must wipe itself");
    assert!(!decode_session_payload(&payload).expect("decode").zeroizes_on_drop());
}

#[test]
fn a3_blind_first_seal_admitted_before_delete_is_discarded() {
    let caches = wave2a_caches(None);
    let fence = caches.run_fence();
    let sessions = Arc::new(Mutex::new(caches));
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::clone(&fence));
    let key = track_g_key(0x77);
    let tokens: Vec<i32> = (0..40).collect();
    let admitted = a3_live_ticket(&fence, "tenant-a", "run-1");
    let job = SessionSaveJob {
        raw: wave4b_raw_state(&tokens),
        contract: crate::tool_routing::RequestContract {
            run_generation: admitted,
            ..wave2a_contract(Some("tenant-a"), Some("run-1"), false, 300)
        },
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let handles = sessions.lock().unwrap().run_scoped_handles();
    let deletion = delete_run_caches(
        &fence,
        &blind,
        &sessions,
        &handles,
        "tenant-a",
        "run-1",
        std::time::Instant::now(),
    );
    assert!(!deletion.blind_erased, "no run existed yet");
    let err = run_blind_session_save_job(&blind, &key, Some(1), &job).unwrap_err();
    assert!(err.to_string().contains("deleted"), "{err}");
    assert_eq!(blind.stats().active_runs, 0);
}

#[test]
fn a3_final_turn_finalizer_closes_on_every_exit_and_shuts_a_ttl_zero_pattern_ring() {
    let caches = wave2a_caches(None);
    let patterns = caches.session_patterns();
    let blind = Arc::new(EngineBlindCache::new(1 << 20, 0xfeed, caches.run_fence()));
    let key = track_g_key(0x31);
    let tokens: Vec<i32> = (0..20).collect();
    let payload = encode_session_payload(&track_g_state(&tokens));
    blind
        .seal_checkpoint(
            &key,
            &wave2a_contract(Some("t"), Some("r"), false, 300),
            Some(1),
            track_g_prefix(&tokens, &[]),
            &payload,
            unix_now_secs(),
        )
        .expect("seal");
    {
        let mut store = patterns.lock().unwrap();
        let k = store.derive_key(Some("t"), "r");
        store.begin_turn(
            k,
            Some(std::time::Duration::from_secs(300)),
            false,
            std::time::Instant::now(),
        );
        store.ingest(k, &[1, 2, 3, 4, 5], std::time::Instant::now());
        store.end_turn(k, false);
        assert_eq!(store.session_count(), 1);
    }

    let final_contract = wave2a_contract(Some("t"), Some("r"), false, 0);
    assert!(
        FinalTurnFinalizer::arm(&blind, &patterns, Some(&final_contract), Some(&key), false)
            .is_none()
    );
    let guard =
        FinalTurnFinalizer::arm(&blind, &patterns, Some(&final_contract), Some(&key), true)
            .expect("declared final turn arms the guard");
    assert_eq!(
        blind.stats().active_runs,
        1,
        "nothing closes before the request exits"
    );
    drop(guard);
    assert_eq!(blind.stats().active_runs, 0);
    assert_eq!(patterns.lock().unwrap().session_count(), 0);
}

#[test]
fn track_g_blind_cache_budget_reads_qwen4_blind_cache_mib() {
    assert_eq!(blind_cache_bytes_from_env(None), DEFAULT_BLIND_CACHE_BYTES);
    assert_eq!(blind_cache_bytes_from_env(Some("64")), 64 << 20);
    assert_eq!(blind_cache_bytes_from_env(Some("junk")), DEFAULT_BLIND_CACHE_BYTES);
    let stats = EngineBlindCache::new(1 << 20, 0, Arc::default()).stats();
    let json = stats.to_json();
    for field in [
        "blind_cache_active_runs",
        "blind_cache_bytes",
        "blind_cache_hits",
        "blind_cache_seals",
        "blind_cache_deletes",
    ] {
        assert_eq!(json[field], 0, "{field}");
    }
}

#[test]
fn w7e_graph_key_carries_the_split_count_and_the_cache_holds_64_shapes() {
    assert_eq!(CONCURRENT_SPEC_GRAPH_CACHE_MAX, 128);
    assert_ne!(
        concurrent_spec_graph_key(32, 12, true, false, 1),
        concurrent_spec_graph_key(32, 12, true, false, 4),
        "a round never replays a graph captured at another split count"
    );
    let mut cache = SpecGraphCache::<u32>::default();
    let mut evictions = 0;
    for splits in [1usize, 4] {
        for c in 1..=32 {
            for k in [8, 12] {
                evictions += usize::from(cache.insert(
                    concurrent_spec_graph_key(c, k, false, false, splits),
                    c as u32,
                ));
            }
        }
    }
    assert_eq!((cache.len(), evictions), (128, 0), "C = 1..=32 x K = 8/12 x splits = 1/4 never thrashes");
    let extra = concurrent_spec_graph_key(1, 16, false, false, 1);
    assert!(cache.insert(extra, 0), "the 129th shape evicts the LRU one");
    assert!(!cache.insert(extra, 1), "re-inserting a cached shape evicts nothing");
    assert_eq!(cache.len(), 128);
}

#[test]
fn w7e_lru_eviction_unpins_only_the_least_recently_used_prefix() {
    use qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
    let mut s = wave2c_scheduler(8, 1024);
    let a = L1PrefixHint { key: 0xA, tokens: 32 };
    let b = L1PrefixHint { key: 0xB, tokens: 48 };
    for (id, h) in [(1, a), (2, b)] {
        let adm = s.admit_with_shared_prefix(id, Interactive, 64, 4, Some(h)).expect("admit");
        assert!(s.pin_l1_prefix(adm.slot, h).expect("pin"));
        s.release(adm.slot).expect("release");
    }
    let hit = s.admit_with_shared_prefix(3, Interactive, 64, 4, Some(a)).expect("hit a");
    assert_eq!(hit.shared_rows, 32);
    s.release(hit.slot).expect("release");
    assert_eq!(s.telemetry().kv_pages_used, 2 + 3);
    assert!(s.evict_lru_shared_prefix());
    assert_eq!(s.telemetry().kv_pages_used, 2, "only `b` went");
    let miss = s.admit_with_shared_prefix(4, Interactive, 64, 4, Some(b)).expect("b gone");
    assert_eq!(miss.shared_rows, 0);
    s.release(miss.slot).expect("release");
    let still = s.admit_with_shared_prefix(5, Interactive, 64, 4, Some(a)).expect("a kept");
    assert_eq!(still.shared_rows, 32);
    s.release(still.slot).expect("release");
    assert!(s.evict_lru_shared_prefix());
    assert!(!s.evict_lru_shared_prefix(), "nothing left to evict");
    assert_eq!(s.telemetry().kv_pages_used, 0);
}

#[test]
fn w7e_decode_growth_evicts_an_lru_prefix_before_truncating() {
    use qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
    let mut s = wave2c_scheduler(4, 6);
    let h = L1PrefixHint { key: 0xC, tokens: 32 };
    let p = s.admit_with_shared_prefix(1, Interactive, 32, 1, Some(h)).expect("admit");
    assert!(s.pin_l1_prefix(p.slot, h).expect("pin"));
    s.release(p.slot).expect("release");
    let a = s.admit(2, Interactive, 64, 64).expect("admit a");
    s.complete_prefill(a, 64).expect("prefill");
    assert!(!s.record_decoded(a, 1).expect("row 65 evicts the pin"));
    assert_eq!(s.kv_oom_truncations(), 0);
    for n in 2..=32 {
        assert!(!s.record_decoded(a, 1).expect("rows up to 96 fit"), "token {n}");
    }
    assert!(s.record_decoded(a, 1).is_err(), "row 97 needs a 7th page");
    assert_eq!(s.kv_oom_truncations(), 1);
}

#[test]
fn w7e_auto_system_prefix_is_the_page_aligned_leading_system_block() {
    use crate::qwen4_tokenizer::{IMAGE_PAD_ID, IM_END_ID, IM_START_ID};
    const SYS: i32 = 9_001;
    const USER: i32 = 9_002;
    let role = [SYS];
    let prompt = |role_tok: i32, sys_len: usize, total: usize| -> Vec<i32> {
        let mut p = vec![IM_START_ID, role_tok];
        p.extend((0..sys_len).map(|i| 1000 + i as i32));
        p.push(IM_END_ID);
        let n = p.len();
        p.extend((n..total).map(|i| 50_000 + i as i32));
        p
    };
    assert_eq!(auto_system_prefix_tokens(&prompt(SYS, 600, 1200), &role), Some(592));
    assert_eq!(auto_system_prefix_tokens(&prompt(SYS, 254, 600), &role), Some(256));
    assert_eq!(auto_system_prefix_tokens(&prompt(SYS, 100, 1200), &role), None, "system block < 256");
    assert_eq!(auto_system_prefix_tokens(&prompt(SYS, 300, 511), &role), None, "prompt < 512");
    assert_eq!(auto_system_prefix_tokens(&prompt(USER, 600, 1200), &role), None, "first block is a user turn");
    let mut no_end = prompt(SYS, 600, 1200);
    no_end.retain(|&t| t != IM_END_ID);
    assert_eq!(auto_system_prefix_tokens(&no_end, &role), None);
    let mut image = prompt(SYS, 600, 1200);
    image[40] = IMAGE_PAD_ID;
    assert_eq!(auto_system_prefix_tokens(&image, &role), None, "text-only prefixes");
    assert_eq!(auto_system_prefix_tokens(&prompt(SYS, 600, 1200), &[]), None, "no role tokens");
    let p = prompt(SYS, 600, 1200);
    let q = prompt(SYS, 600, 900);
    assert_eq!(auto_system_prefix_key(None, &p[..592]), auto_system_prefix_key(None, &q[..592]));
    assert_ne!(auto_system_prefix_key(None, &p[..592]), auto_system_prefix_key(None, &p[..576]));
    let mut r = p.clone();
    r[100] += 1;
    assert_ne!(auto_system_prefix_key(None, &p[..592]), auto_system_prefix_key(None, &r[..592]));
    let mut two_sys = vec![IM_START_ID, SYS, 11, 12, 13, IM_END_ID, 198, IM_START_ID, SYS];
    two_sys.extend((0..500).map(|i| 2000 + i));
    two_sys.push(IM_END_ID);
    two_sys.push(198);
    two_sys.push(IM_START_ID);
    two_sys.push(USER);
    two_sys.extend((0..100).map(|i| 3000 + i));
    two_sys.push(IM_END_ID);
    assert_eq!(auto_system_prefix_tokens(&two_sys, &role), Some(496));
}

#[test]
fn w7e_auto_prefix_pins_never_touch_zdr_or_no_write_requests() {
    let ext = |contract, final_turn| GenerateRequestExt {
        contract,
        final_turn,
        ..GenerateRequestExt::default()
    };
    assert!(auto_prefix_pin_allowed(&ext(Some(w7e_contract(false, 3600)), false)));
    assert!(!auto_prefix_pin_allowed(&ext(Some(w7e_contract(true, 3600)), false)), "ZDR");
    assert!(!auto_prefix_pin_allowed(&ext(Some(w7e_contract(false, 0)), false)), "no cache TTL");
    assert!(!auto_prefix_pin_allowed(&ext(Some(w7e_contract(false, 3600)), true)), "final turn");
    assert!(!auto_prefix_pin_allowed(&ext(None, false)), "no privacy contract");
}

#[test]
fn w7e_driver_auto_pins_the_system_prefix_on_request_one_and_shares_it() {
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    be.auto_role = Some(vec![9_001]);
    let mut sched = wave2c_scheduler(8, 8192);
    let jobs = vec![
        w7e_job(1, w7e_system_prompt(70), 4, false, &log),
        w7e_job(2, w7e_system_prompt(71), 4, false, &log),
    ];
    let mut arrivals = vec![
        w7e_job(4, w7e_system_prompt(73), 4, true, &log),
        w7e_job(3, w7e_system_prompt(72), 4, false, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || arrivals.pop());
    for id in 1..=4 {
        assert_eq!(wave2c_done(&log, id).completion_tokens, 4, "job {id}");
    }
    let shared: HashMap<u64, usize> = be.prefill_shared.iter().copied().collect();
    assert_eq!(shared, HashMap::from([(1, 0), (2, 592), (3, 592), (4, 0)]));
    assert_eq!(sched.auto_prefix_pins(), 1);
    assert_eq!(sched.shared_prefix_pages_saved_total(), 2 * 37);
    assert_eq!(sched.telemetry().kv_pages_used, 37, "only the pin outlives the requests");
}

#[test]
fn spark_rank1_uma_effective_free_vram_recovers_reclaimable_page_cache() {
    let gib = 1024 * 1024 * 1024usize;
    assert_eq!(
        uma_effective_free_vram_bytes(false, 2 * gib, Some(90 * gib), None),
        2 * gib
    );
    assert_eq!(
        uma_effective_free_vram_bytes(true, 2 * gib, Some(80 * gib), None),
        72 * gib
    );
    assert_eq!(
        uma_effective_free_vram_bytes(true, 2 * gib, Some(80 * gib), Some(40 * gib)),
        32 * gib
    );
    assert_eq!(
        uma_effective_free_vram_bytes(true, 5 * gib, Some(6 * gib), None),
        5 * gib
    );
    assert_eq!(
        uma_effective_free_vram_bytes(true, 40 * gib, Some(80 * gib), Some(12 * gib)),
        4 * gib
    );
    let gib_u64 = 1024 * 1024 * 1024u64;
    assert_eq!(
        effective_host_ram_for_engram(Some(128 * gib_u64), Some(12 * gib_u64)),
        Some(12 * gib_u64)
    );
    assert_eq!(
        resolve_engram_cache_policy(
            &qwen4_core::HardwareProfile::gb10_spark(),
            effective_host_ram_for_engram(Some(128 * gib_u64), Some(12 * gib_u64)),
        ),
        qwen4_weights::EngramCachePolicy::TrimHostRss
    );
}

#[test]
fn v10_1_delete_run_and_evict_expired_wipe_session_patterns() {
    let dir = std::env::temp_dir().join(format!(
        "qwen4_v10_1_pat_evict_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = qwen4_cache::ttl_session_cache::CheckpointStoreConfig {
        ram_budget_bytes: 1024 * 1024,
        ssd_dir: Some(dir.clone()),
        max_ttl: std::time::Duration::from_secs(60),
    };
    let caches = EngineSessionCaches::new(cfg, 1024 * 1024, 0x1234).expect("caches");
    let pat_arc = caches.session_patterns();
    let fence = caches.run_fence();
    let sessions = std::sync::Arc::new(std::sync::Mutex::new(caches));
    let blind = EngineBlindCache::new(1024 * 1024, 0x1234, std::sync::Arc::clone(&fence));

    let now = std::time::Instant::now();
    let k1 = {
        let mut s = pat_arc.lock().unwrap();
        let k = s.derive_key(Some("acme"), "run-del");
        s.begin_turn(k, Some(std::time::Duration::from_secs(60)), false, now);
        s.ingest(k, &[1, 2, 3, 4, 5, 6], now);
        s.end_turn(k, false);
        assert_eq!(s.session_count(), 1);
        k
    };
    let handles = sessions.lock().unwrap().run_scoped_handles();
    let _ = delete_run_caches(&fence, &blind, &sessions, &handles, "acme", "run-del", now);
    assert_eq!(
        pat_arc.lock().unwrap().session_count(),
        0,
        "DELETE /v1/cache/run must immediately wipe SessionPatternStore"
    );
    assert!(pat_arc.lock().unwrap().propose(k1, &[1, 2, 3], 2, now).tokens.is_empty());

    {
        let mut s = pat_arc.lock().unwrap();
        let k2 = s.derive_key(Some("acme"), "run-exp");
        s.begin_turn(k2, Some(std::time::Duration::ZERO), false, now);
        s.ingest(k2, &[7, 8, 9, 10, 11], now);
        s.end_turn(k2, false);
        assert_eq!(s.session_count(), 1);
    }
    let evicted = sessions.lock().unwrap().evict_expired().expect("evict_expired");
    assert!(evicted >= 1);
    assert_eq!(pat_arc.lock().unwrap().session_count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v10_1_generic_prefix_cache_honors_tenant_header_isolation() {
    let tenant_a = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(1800),
        generic_prefix_cache_write: true,
        generic_prefix_cache_tenant: Some("tenant-a".to_string()),
        ..Default::default()
    };
    let tenant_b = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(1800),
        generic_prefix_cache_write: true,
        generic_prefix_cache_tenant: Some("tenant-b".to_string()),
        ..Default::default()
    };
    assert_eq!(
        resolve_static_prefix_policy(&tenant_a),
        Some((Some("tenant-a"), 1800, true))
    );
    assert_eq!(
        resolve_static_prefix_policy(&tenant_b),
        Some((Some("tenant-b"), 1800, true))
    );
}

#[test]
fn v10_slot_draft_state_extends_with_suffix_v10_and_session_patterns_and_wipes_zdr() {
    let mut store = qwen4_cache::SessionPatternStore::default();
    let now = std::time::Instant::now();
    let key = store.derive_key(Some("acme"), "session-1");
    store.begin_turn(key, None, false, now);
    store.ingest(key, &[10, 20, 30, 40, 50, 60, 70, 80], now);
    store.end_turn(key, false);

    let mut st = SlotDraftState::new(None, None, &[], |_| Vec::new());
    st.attach_session_pattern(key, false);
    let history = [10, 20, 30, 40];
    st.sync(&history);

    let mut drafts = Vec::new();
    let added = extend_drafts_with_v10_patterns(
        &mut drafts,
        &history,
        40,
        &st,
        Some(&store),
        (4, false),
        now,
    );
    assert_eq!(added, 4);
    assert_eq!(drafts, vec![50, 60, 70, 80]);

    st.wipe();
    assert!(st.suffix_v10().is_empty());
}

#[test]
fn v8_generic_non_zdr_prefix_cache_enabled_and_zdr_strictly_blocked() {
    let generic_ok = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(1800),
        generic_prefix_cache_write: true,
        ..Default::default()
    };
    assert!(auto_prefix_pin_allowed(&generic_ok));
    assert_eq!(
        resolve_static_prefix_policy(&generic_ok),
        Some((None, 1800, true))
    );
    let generic_job = ConcurrentJob {
        job_id: 1,
        input: GenerateInput {
            prompt_tokens: vec![1, 2],
            pos_t: vec![0, 1],
            pos_h: vec![0, 1],
            pos_w: vec![0, 1],
            images: Vec::new(),
            max_tokens: 4,
            sampling: SamplingParams::default(),
            json_lookahead: None,
            json_schema: None,
            tool_hint: None,
        },
        ext: generic_ok.clone(),
        on_token: Box::new(|_, _| true),
        on_done: Box::new(|_| {}),
        stop_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        enqueued_at: std::time::Instant::now(),
        needs_worker_detok: false,
    };
    assert_eq!(
        concurrent_job_priority(&generic_job),
        qwen4_cache::paged_slot_pool::SlotPriority::Interactive
    );

    let generic_zdr = GenerateRequestExt::default();
    assert!(!auto_prefix_pin_allowed(&generic_zdr));
    assert_eq!(resolve_static_prefix_policy(&generic_zdr), None);

    let generic_final = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(1800),
        generic_prefix_cache_write: true,
        final_turn: true,
        ..Default::default()
    };
    assert!(!auto_prefix_pin_allowed(&generic_final));
    assert_eq!(
        resolve_static_prefix_policy(&generic_final),
        Some((None, 1800, false))
    );

    let gib = 1024 * 1024 * 1024u64;
    assert_eq!(static_prefix_cache_capacity_for_hw(true, Some(128 * gib)), 16);
    assert_eq!(static_prefix_cache_capacity_for_hw(true, Some(32 * gib)), 4);
    assert_eq!(static_prefix_cache_capacity_for_hw(false, Some(128 * gib)), 4);
    assert_eq!(vision_vram_cache_limits(true), (256, 512 * 1024 * 1024));
    assert_eq!(vision_vram_cache_limits(false), (64, 192 * 1024 * 1024));
}

#[test]
fn lever4_static_system_prefix_state_cache_matches_exact_non_secret_prefix() {
    let mut cache: StaticPrefixStateCache<u32> = StaticPrefixStateCache::new(4);
    let now = std::time::Instant::now();
    let sys_prefix: Vec<i32> = (100..260).collect();
    cache.insert(Some("tenant-a"), &sys_prefix, 42, now, 60);
    let mut req_tokens = sys_prefix.clone();
    req_tokens.extend_from_slice(&[999, 1000, 1001]);
    assert_eq!(
        cache.lookup_prefix(Some("tenant-a"), &req_tokens, sys_prefix.len(), now),
        Some(&42)
    );
    assert_eq!(
        cache.lookup_prefix(Some("tenant-b"), &req_tokens, sys_prefix.len(), now),
        None
    );
    assert_eq!(
        cache.lookup_prefix(
            Some("tenant-a"),
            &req_tokens,
            sys_prefix.len(),
            now + std::time::Duration::from_secs(61)
        ),
        None
    );
    assert!(cache.is_empty());
    cache.insert(Some("tenant-a"), &sys_prefix, 42, now, 60);
    let mut bad = req_tokens.clone();
    bad[50] ^= 1;
    assert_eq!(
        cache.lookup_prefix(Some("tenant-a"), &bad, sys_prefix.len(), now),
        None
    );
}

#[test]
fn a3_lookup_finds_the_still_valid_shorter_system_prefix() {
    use crate::qwen4_tokenizer::{IM_END_ID, IM_START_ID};
    let block = |fill| {
        let mut tokens = vec![IM_START_ID, 7];
        tokens.resize(319, fill);
        tokens.push(IM_END_ID);
        tokens
    };
    let mut prompt = block(11);
    let now = std::time::Instant::now();
    let mut cache = StaticPrefixStateCache::new(2);
    cache.insert(Some("fixture"), &prompt, 320usize, now, 60);
    prompt.extend(block(12));
    prompt.extend([IM_START_ID, 8, 10, IM_END_ID]);
    let candidate = auto_system_prefix_tokens(&prompt, &[7]).unwrap();
    assert_eq!(cache.lookup_prefix(Some("fixture"), &prompt, candidate, now), Some(&320));
}

#[test]
fn a3_vision_policy_resolves_scope_and_write_permission_for_every_tier() {
    let generic = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(40),
        generic_prefix_cache_write: true,
        generic_prefix_cache_tenant: Some("acme".into()),
        generic_run_id: Some("run-1".into()),
        ..Default::default()
    };
    assert_eq!(
        VisionCachePolicy::for_request(&generic),
        VisionCachePolicy {
            tenant: Some("acme".into()),
            run_id: Some("run-1".into()),
            allow_read: true,
            write_ttl_secs: Some(40),
            run_generation: qwen4_cache::RunGeneration::default(),
        }
    );
    let read_only = GenerateRequestExt { generic_prefix_cache_write: false, ..generic.clone() };
    assert_eq!(VisionCachePolicy::for_request(&read_only).write_ttl_secs, None);
    let synth = a3_ext(Some(wave2a_contract(Some("acme"), Some("run-1"), false, 0)));
    let p = VisionCachePolicy::for_request(&synth);
    assert_eq!((p.tenant.as_deref(), p.write_ttl_secs), (Some("acme"), None));
    assert_eq!(VisionCachePolicy::for_request(&a3_ext(Some(wave2a_contract(Some("acme"), None, true, 60)))).write_ttl_secs, None, "ZDR");
    let ok = a3_ext(Some(wave2a_contract(Some("acme"), Some("run-1"), false, 60)));
    assert_eq!(VisionCachePolicy::for_request(&ok).write_ttl_secs, Some(60));
    let final_turn = GenerateRequestExt { final_turn: true, ..ok.clone() };
    assert_eq!(VisionCachePolicy::for_request(&final_turn).write_ttl_secs, None, "final turn");
    let blind = GenerateRequestExt {
        blind_cache_key: crate::tool_routing::BlindCacheKey::parse("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="),
        ..ok
    };
    assert_eq!(VisionCachePolicy::for_request(&blind).write_ttl_secs, None, "blind run");
    assert_eq!(VisionCachePolicy::for_request(&GenerateRequestExt::default()).write_ttl_secs, None);
}

#[test]
fn a3_vision_keys_take_the_resolved_generic_tenant() {
    let sha = [4u8; 32];
    let ext = GenerateRequestExt {
        generic_prefix_cache_tenant: Some("acme".into()),
        vision_inputs: Some(vec![crate::qwen4_vision::VisionImageInput::HashRef(sha)]),
        ..Default::default()
    };
    let policy = VisionCachePolicy::for_request(&ext);
    assert_eq!(vram_vision_key(policy.tenant.as_deref(), Some(&sha), 0), (Some("acme".into()), sha));
}

#[test]
fn p1_put_vision_fences_deleted_runs_under_lock() {
    let mut caches = wave2a_caches(None);
    let fence = caches.run_fence();
    let now = std::time::Instant::now();
    let admitted = a3_live_ticket(&fence, "acme", "run-del");
    fence.delete("acme", "run-del", now);
    let policy = VisionCachePolicy {
        tenant: Some("acme".into()),
        run_id: Some("run-del".into()),
        allow_read: true,
        write_ttl_secs: Some(60),
        run_generation: admitted,
    };
    assert!(
        policy.fenced_device_claim(&fence, now).is_none(),
        "device vision claim must also be fenced after DELETE"
    );
    let out = caches.put_vision(&policy, &[4; 32], wave3b_emb()).expect("put");
    assert_eq!(
        out,
        qwen4_cache::ttl_session_cache::PutOutcome::SkippedDeletedRun,
        "put_vision must reject a run deleted after admission"
    );
    assert_eq!(caches.vision_bytes(), 0);
}

#[test]
fn f9_stage2_capture_failure_preserves_cached_stages_0_1_3_and_counts_completion() {
    let mut cache = SpecGraphCache::<[Option<u32>; CONCURRENT_SPEC_GRAPH_STAGES]>::default();
    let key = concurrent_spec_graph_key(16, 4, true, true, 1);
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Eager);
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Capture);
    cache.insert(key, [Some(0), Some(1), None, Some(3)]);

    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Replay);
    let cached = *cache.get(key).expect("partial entry cached");
    assert_eq!(
        [0, 1, 2, 3].map(|g| plan_spec_stage_exec(
            SpecGraphAction::Replay,
            g,
            cached[g].is_some(),
            false,
            true,
            cache.is_stage2_failed(key),
        )),
        [SpecStageExec::Replay, SpecStageExec::Replay, SpecStageExec::Capture, SpecStageExec::Replay]
    );
    cache.mark_stage2_failed(key);
    assert!(cache.is_stage2_failed(key));

    assert_eq!(
        cache.action(key, true, true, false),
        SpecGraphAction::Replay,
        "stage-2 failure must keep the shape in Replay mode for stages 0/1/3"
    );
    let still_cached = *cache.get(key).expect("stages 0/1/3 must stay cached");
    assert_eq!(still_cached, [Some(0), Some(1), None, Some(3)]);
    assert_eq!(
        [0, 1, 2, 3].map(|g| plan_spec_stage_exec(
            SpecGraphAction::Replay,
            g,
            still_cached[g].is_some(),
            false,
            true,
            cache.is_stage2_failed(key),
        )),
        [SpecStageExec::Replay, SpecStageExec::Replay, SpecStageExec::Eager, SpecStageExec::Replay]
    );
    assert_eq!(
        [0, 1, 2, 3].map(|g| plan_spec_stage_exec(
            SpecGraphAction::Replay,
            g,
            still_cached[g].is_some(),
            true,
            true,
            cache.is_stage2_failed(key),
        )),
        [SpecStageExec::Replay, SpecStageExec::Replay, SpecStageExec::MaskedEager, SpecStageExec::Replay]
    );

    let src = super::GPU_ENGINE_PROD_SRC;
    let start = src.find("fn decode_concurrent_spec_step(").expect("spec step");
    let body = &src[start..start + src[start..].find("fn decode_concurrent_step(").expect("end")];
    let replay_arm = &body[body.find("SpecGraphAction::Replay => {").expect("replay arm")..];
    let replay_arm = &replay_arm[..replay_arm.find("SpecGraphAction::Capture => {").expect("capture arm")];
    assert!(
        !replay_arm.contains("mark_failed(graph_key)"),
        "stage-2 failure on an already-captured partial entry must NOT destroy stages 0/1/3 via mark_failed"
    );
    assert!(
        replay_arm.contains("mark_stage2_failed(graph_key)"),
        "stage-2 failure must isolate failure via mark_stage2_failed"
    );
    assert!(
        replay_arm.contains("concurrent_spec_graph_captures += 1"),
        "completing stage 2 into an existing partial entry must increment concurrent_spec_graph_captures"
    );
}

#[test]
fn f14_partial_ring_reanchors_after_cooldown_skip_ingest_or_prefix_miss() {
    let mut stale = Dflash2Coverage { from: 0, end: 500 };
    assert!(
        should_ingest_concurrent_ring_row(0, 32, Some(stale), 548, true),
        "V31 partial-ring mode must re-anchor a stale ring on the next ingested plain step"
    );
    assert!(
        !should_ingest_concurrent_ring_row(0, 32, Some(stale), 548, false),
        "legacy full-window mode must not ingest a gapped ring"
    );
    stale.advance(548, 1);
    assert_eq!(stale, Dflash2Coverage { from: 548, end: 549 });
    assert!(stale.is_partial_valid(549));
    assert_eq!(stale.ctx_from(DFLASH2_SLIDING_WINDOW, 549), 548);

    let mut empty = Dflash2Coverage::default();
    assert!(
        should_ingest_concurrent_ring_row(3, 32, Some(empty), 5120, true),
        "V31 partial-ring mode must seed an empty prefix-restored ring on its first plain step"
    );
    empty.advance(5120, 1);
    assert!(empty.is_partial_valid(5121));
    assert_eq!(empty.ctx_from(DFLASH2_SLIDING_WINDOW, 5121), 5120);

    assert!(!should_ingest_concurrent_ring_row(32, 32, Some(empty), 5121, true));
    assert!(!should_ingest_concurrent_ring_row(0, 32, None, 5121, true));

    let src = super::GPU_ENGINE_PROD_SRC;
    let start = src.find("fn ingest_concurrent_ring_rows(").expect("ingest fn");
    let body = &src[start..start + src[start..].find("fn decode_concurrent_step(").expect("end")];
    assert!(
        body.contains("should_ingest_concurrent_ring_row("),
        "ingest_concurrent_ring_rows must delegate to should_ingest_concurrent_ring_row"
    );
    assert!(
        body.contains("V34_DFLASH2_ATTN_SLIDING_1X_QKT"),
        "ingest_concurrent_ring_rows must pass allow_partial_ring from V34_DFLASH2_ATTN_SLIDING_1X_QKT"
    );
}

#[test]
fn cache_mem_vision_slab_alloc_free_coalesce_and_drop() {
    let slab = std::sync::Arc::new(std::sync::Mutex::new(VisionSlabAllocator::new(32 * 1024)));
    let base = 0x1000_0000u64;
    let a = VisionSlabAllocation::allocate(&slab, base, 6000).expect("alloc a (8 KiB aligned)");
    let b = VisionSlabAllocation::allocate(&slab, base, 12000).expect("alloc b (12 KiB)");
    let c = VisionSlabAllocation::allocate(&slab, base, 12000).expect("alloc c (12 KiB)");
    assert_eq!(a.bytes(), 6000);
    assert_eq!(a.device_ptr(), base);
    assert_eq!(b.device_ptr(), base + 8192);
    assert_eq!(c.device_ptr(), base + 20480);
    assert_eq!(slab.lock().unwrap().allocated_bytes(), 32 * 1024);
    assert!(
        VisionSlabAllocation::allocate(&slab, base, 4096).is_none(),
        "exhausted slab returns None"
    );
    drop(b);
    drop(a);
    drop(c);
    assert_eq!(slab.lock().unwrap().allocated_bytes(), 0);
    let full = VisionSlabAllocation::allocate(&slab, base, 32 * 1024)
        .expect("coalesced slab supports full allocation");
    assert_eq!(full.device_ptr(), base);
}

#[test]
fn cache_mem_device_vision_cache_dedup_expired_eviction_and_claim_max() {
    use std::time::{Duration, Instant};

    let now = Instant::now();
    let mut cache: DeviceVisionCache<u64> = DeviceVisionCache::new(2, 200);
    let k1: VramVisionKey = (Some("t1".into()), [1u8; 32]);
    let k2: VramVisionKey = (Some("t1".into()), [2u8; 32]);
    let k3: VramVisionKey = (Some("t1".into()), [3u8; 32]);

    cache.insert(
        k1.clone(),
        (1, 2, 2),
        10,
        100,
        Some(VisionRunClaim {
            run_id: Some("r1".into()),
            expires_at: now + Duration::from_secs(10),
        }),
    );
    cache.insert(
        k1.clone(),
        (1, 2, 2),
        11,
        100,
        Some(VisionRunClaim {
            run_id: Some("r1".into()),
            expires_at: now + Duration::from_secs(60),
        }),
    );
    assert_eq!(cache.bytes(), 100, "duplicate insert must not double-count bytes");

    cache.claim(
        &k1,
        (1, 2, 2),
        VisionRunClaim {
            run_id: Some("r1".into()),
            expires_at: now + Duration::from_secs(5),
        },
    );
    assert!(cache.contains(&k1, (1, 2, 2), now + Duration::from_secs(30)));

    cache.insert(
        k2.clone(),
        (1, 2, 2),
        20,
        100,
        Some(VisionRunClaim {
            run_id: Some("r2".into()),
            expires_at: now.checked_sub(Duration::from_secs(1)).unwrap_or(now),
        }),
    );
    cache.insert(
        k3.clone(),
        (1, 2, 2),
        30,
        100,
        Some(VisionRunClaim {
            run_id: Some("r3".into()),
            expires_at: now + Duration::from_secs(60),
        }),
    );
    assert!(
        cache.contains(&k1, (1, 2, 2), now),
        "live entry k1 must survive when expired entry k2 can be evicted"
    );
    assert!(cache.contains(&k3, (1, 2, 2), now));
    assert!(!cache.contains(&k2, (1, 2, 2), now));
}

#[test]
fn cache_mem_vision_policy_isolates_zdr_blind_and_scopes_prewarm() {
    let ext = GenerateRequestExt {
        generic_prefix_cache_tenant: Some("acme".into()),
        generic_prefix_cache_ttl_secs: Some(60),
        generic_prefix_cache_write: true,
        ..Default::default()
    };

    let p_plain = VisionCachePolicy::for_request(&ext);
    assert!(p_plain.allow_read);
    assert_eq!(p_plain.tenant.as_deref(), Some("acme"));
    assert_eq!(p_plain.write_ttl_secs, Some(60));

    let mut blind_ext = ext.clone();
    blind_ext.blind_cache_key = Some(
        crate::tool_routing::BlindCacheKey::parse(
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        )
        .unwrap(),
    );
    let p_blind = VisionCachePolicy::for_request(&blind_ext);
    assert!(!p_blind.allow_read);
    assert_eq!(p_blind.write_ttl_secs, None);
    assert_eq!(p_blind.tenant, None);

    let zdr_ext = GenerateRequestExt {
        contract: Some(crate::tool_routing::RequestContract {
            tool: crate::tool_routing::ToolId::new("chat"),
            release: "1".into(),
            run_id: Some("r1".into()),
            tenant_id: Some("acme".into()),
            priority: crate::tool_routing::RequestPriority::Interactive,
            zdr: true,
            cache_ttl_secs: 0,
            schema_hints: None,
            run_generation: qwen4_cache::RunGeneration::default(),
        }),
        ..Default::default()
    };
    let p_zdr = VisionCachePolicy::for_request(&zdr_ext);
    assert!(!p_zdr.allow_read);
    assert_eq!(p_zdr.write_ttl_secs, None);

    let p_prewarm = VisionCachePolicy::for_prewarm_scoped(
        None,
        Some("acme"),
        Some("run-9"),
        Some(120),
        qwen4_cache::RunGeneration::default(),
        false,
    );
    assert!(p_prewarm.allow_read);
    assert_eq!(p_prewarm.tenant.as_deref(), Some("acme"));
    assert_eq!(p_prewarm.run_id.as_deref(), Some("run-9"));
    assert_eq!(p_prewarm.write_ttl_secs, Some(120));

    let p_prewarm_blind = VisionCachePolicy::for_prewarm_scoped(
        None,
        Some("acme"),
        Some("run-9"),
        Some(120),
        qwen4_cache::RunGeneration::default(),
        true,
    );
    assert!(!p_prewarm_blind.allow_read);
    assert_eq!(p_prewarm_blind.write_ttl_secs, None);
}

#[test]
fn cache_mem_static_prefix_and_auto_hint_separate_read_from_write() {
    let mut ext = GenerateRequestExt {
        contract: Some(crate::tool_routing::RequestContract {
            tool: crate::tool_routing::ToolId::new("chat"),
            release: "1".into(),
            run_id: Some("run-1".into()),
            tenant_id: Some("acme".into()),
            priority: crate::tool_routing::RequestPriority::Interactive,
            zdr: false,
            cache_ttl_secs: 0,
            schema_hints: None,
            run_generation: qwen4_cache::RunGeneration::default(),
        }),
        ..Default::default()
    };
    let pol = resolve_static_prefix_policy(&ext);
    assert_eq!(pol, Some((Some("acme"), 0, false)));

    ext.contract.as_mut().unwrap().cache_ttl_secs = 3600;
    ext.final_turn = true;
    assert_eq!(resolve_static_prefix_policy(&ext), Some((Some("acme"), 3600, false)));

    ext.final_turn = false;
    assert_eq!(resolve_static_prefix_policy(&ext), Some((Some("acme"), 3600, true)));
}

#[test]
fn cache_mem_static_prefix_and_dflash2_ring_purge_deleted_runs() {
    use std::time::{Duration, Instant};

    let now = Instant::now();
    let mut sp = StaticPrefixStateCache::new(8);
    let prefix: Vec<i32> = (0..64).collect();
    let mut prompt = prefix.clone();
    prompt.push(999);
    sp.insert_with_run(Some("acme"), Some("run-A"), &prefix, 42u32, now, 60);
    assert!(sp.lookup_prefix(Some("acme"), &prompt, 64, now).is_some());
    assert_eq!(sp.release_run("acme", "run-A"), 1);
    assert!(sp.lookup_prefix(Some("acme"), &prompt, 64, now).is_none());

    sp.insert_with_run(Some("acme"), Some("run-B"), &prefix, 99u32, now, 10);
    assert_eq!(sp.prune_expired(now + Duration::from_secs(11)), 1);

    let mut lru: Dflash2RingLru<u32> = Dflash2RingLru::new(4);
    let id = dflash2_static_prefix_ring_id(Some("acme"), &prefix);
    let entry = Dflash2RingEntry {
        id: id.clone(),
        coverage: Dflash2Coverage { from: 0, end: 64 },
        allow_host_spill: true,
        expires_at: Some(now + Duration::from_secs(60)),
        run_claims: vec!["run-A".into()],
    };
    let _ = lru.insert(entry, 7u32, now);
    let purged = lru.purge_run("acme", "run-A");
    assert_eq!(purged.len(), 1);
    assert_eq!(purged[0].0.id, id);
}

#[test]
fn tdd_codex_2_ws_prefix_checkpoint_retains_run_claims_and_fences_deleted_runs() {
    use std::time::{Duration, Instant};

    let now = Instant::now();
    let tokens: Vec<i32> = (10..42).collect();

    let mut drafts: DraftResidentPool<u32> = DraftResidentPool::new(4);
    drafts.upsert_with_run((Some("acme"), Some("run-1"), "ses-a"), &tokens, 11, now, 60);
    drafts.upsert_with_run((Some("acme"), Some("run-2"), "ses-b"), &tokens, 22, now, 60);
    drafts.upsert_with_run((Some("other"), Some("run-1"), "ses-c"), &tokens, 33, now, 60);
    assert_eq!(drafts.release_run("acme", "run-1"), 1);
    assert!(drafts.lookup_longest_prefix(Some("acme"), "ses-a", &tokens, now).is_none());
    assert!(drafts.lookup_longest_prefix(Some("acme"), "ses-b", &tokens, now).is_some());
    assert!(drafts.lookup_longest_prefix(Some("other"), "ses-c", &tokens, now).is_some());

    let fence = qwen4_cache::RunDeletionFence::default();
    let run_gen = match fence.admit("acme", "run-1", now) {
        qwen4_cache::RunAdmission::Live(g) => g,
        qwen4_cache::RunAdmission::Deleted => panic!("fresh run must admit"),
    };
    assert!(ws_checkpoint_run_admitted(&fence, Some("acme"), Some("run-1"), run_gen));
    fence.delete("acme", "run-1", now + Duration::from_millis(1));
    assert!(!ws_checkpoint_run_admitted(&fence, Some("acme"), Some("run-1"), run_gen));
    assert!(ws_checkpoint_run_admitted(&fence, Some("acme"), None, run_gen));

    let mut sp: StaticPrefixStateCache<u32> = StaticPrefixStateCache::new(4);
    sp.insert_with_run(Some("acme"), Some("run-1"), &tokens, 77, now, 60);
    assert_eq!(sp.iter_unexpired_shared(now).count(), 0);
    assert_eq!(sp.release_run("acme", "run-1"), 1);

    let src = include_str!("../prefix_and_caches.rs");
    let fn_start = src
        .find("fn capture_ws_prefix_checkpoint(")
        .expect("capture_ws_prefix_checkpoint");
    let fn_header = &src[fn_start.saturating_sub(120)..fn_start];
    assert!(
        !fn_header.contains("allow(clippy::"),
        "capture_ws_prefix_checkpoint must not suppress clippy::too_many_arguments"
    );
    let fn_end = fn_start + src[fn_start..].find("pub fn hibernate_caches(").unwrap_or(4000);
    let body = &src[fn_start..fn_end];
    assert!(body.contains("ws_checkpoint_run_admitted"));
    assert!(body.contains("insert_with_run(\n                            spec.tenant_id,\n                            spec.run_id,") || body.contains("insert_with_run(spec.tenant_id, spec.run_id"));
    assert!(body.contains("upsert_with_run("));
    assert!(body.contains("(spec.tenant_id, spec.run_id)"));
}

#[test]
fn cache_mem_blind_cache_keeps_two_slots_and_skips_post_tok0_overwrite() {
    assert!(!should_skip_post_tok0_l2_save(Some(100), 0, false));
    assert!(should_skip_post_tok0_l2_save(Some(100), 0, true));
    assert!(
        should_skip_post_tok0_l2_save(Some(100), 100, false),
        "restored at safe_depth must skip post-tok0 overwrite with generation cue"
    );
    assert!(should_skip_post_tok0_l2_save(Some(100), 120, false));
    assert!(!should_skip_post_tok0_l2_save(None, 50, false));
    assert_eq!(BLIND_CHECKPOINT_SLOTS.len(), 2);
}

#[test]
fn cache_mem_unified_prefix_radix_cache_hits_isolates_and_evicts() {
    use std::time::{Duration, Instant};

    let now = Instant::now();
    let mut radix: UnifiedPrefixRadixCache<u64> = UnifiedPrefixRadixCache::new(16, 64, 2);
    let p1: Vec<i32> = (0..32).collect();
    let p2: Vec<i32> = (100..132).collect();
    let p3: Vec<i32> = (200..232).collect();

    assert!(radix.insert((Some("t1"), Some("r1")), &p1, vec![0, 1], 111, now, 60).is_none());
    let mut query = p1.clone();
    query.push(999);
    let hit = radix.lookup_longest(Some("t1"), &query, now).expect("t1 radix hit");
    assert_eq!(hit.matched_tokens, 32);
    assert_eq!(*hit.ssm_slot_data, 111);
    assert!(radix.lookup_longest(Some("t2"), &query, now).is_none());

    assert!(radix.insert((Some("t1"), Some("r2")), &p2, vec![2, 3], 222, now, 60).is_none());
    let _ = radix.lookup_longest(Some("t1"), &query, now);
    let evicted = radix.insert((Some("t1"), Some("r3")), &p3, vec![4, 5], 333, now, 60);
    assert_eq!(evicted.map(|(_, c)| c.ssm_slot_data), Some(222));

    let removed = radix.release_run("t1", "r1");
    assert_eq!(removed.len(), 1);
    assert_eq!(removed[0].1.ssm_slot_data, 111);

    let expired = radix.prune_expired(now + Duration::from_secs(61));
    assert_eq!(expired.len(), 1);
    assert!(radix.is_empty());
}

#[test]
fn cache_mem_dynamic_l2_pin_selects_ssm_c1_and_shared_kv_c4() {
    let gb10 = qwen4_core::HardwareProfile::gb10_spark();
    let rtx5090 = qwen4_core::HardwareProfile::rtx_5090();
    let ssm_bytes = 60 * 1024 * 1024;
    let kv_bytes = 64 * 1024 * 1024;

    assert_eq!(
        plan_dynamic_l2_pin(&gb10, 1, ssm_bytes, false, 0),
        DynamicL2PinPlan::Unpin
    );
    assert_eq!(
        plan_dynamic_l2_pin(&gb10, 2, ssm_bytes, true, kv_bytes),
        DynamicL2PinPlan::Unpin
    );
    assert_eq!(
        plan_dynamic_l2_pin(&gb10, 4, ssm_bytes, true, kv_bytes),
        DynamicL2PinPlan::PinSharedPrefixKv {
            bytes: 16 * 1024 * 1024
        }
    );
    assert_eq!(
        plan_dynamic_l2_pin(&rtx5090, 1, ssm_bytes, false, 0),
        DynamicL2PinPlan::PinSsm { bytes: ssm_bytes }
    );
}

#[test]
fn cache_mem_mapped_slice_packer_and_kv_16row_descs() {
    let mut arena = vec![0u8; 4096];
    let mut packer = MappedSlicePacker::new();
    assert!(packer.push(&mut arena, 0xAAAA_0000, &[1, 2, 3, 4]));
    assert!(packer.push(&mut arena, 0xBBBB_0000, &[5, 6, 7, 8, 9]));
    packer.write_headers(&mut arena);
    assert_eq!(packer.len(), 2);
    let slices: Vec<_> = packer.slices().collect();
    assert_eq!(slices[0].0, 0xAAAA_0000);
    assert_eq!(slices[0].1 % 16, 0);
    assert_eq!(&arena[slices[0].1..slices[0].1 + slices[0].2], &[1, 2, 3, 4]);
    assert_eq!(slices[1].0, 0xBBBB_0000);
    assert_eq!(slices[1].1 % 16, 0);
    assert_eq!(&arena[slices[1].1..slices[1].1 + slices[1].2], &[5, 6, 7, 8, 9]);

    let copies = vec![KvPageCopy {
        src_row: 16,
        dst_row: 64,
        rows: 40,
    }];
    let descs = expand_kv_copy_descs_16row(&copies);
    assert_eq!(
        descs,
        vec![[16, 64, 16, 0], [32, 80, 16, 0], [48, 96, 8, 0]]
    );
}

#[test]
fn pooled_sparse_snapshots_keep_partial_blocks_exact_on_both_sides_of_wrap() {
    let layers = 10;
    for slots in [16usize, 16384] {
        for valid in [1, 2, 3, 4, slots - 3, slots, slots + 1, slots + 2, slots + 3, slots * 3 + 1] {
            let plan = QsaSnapshot::new(valid, slots, layers).unwrap();
            let blocks = valid.div_ceil(4);
            let mut cursor = 0;
            for layer in 0..layers {
                let [keys, scales, tail] = plan.ranges(layer);
                assert_eq!(keys, cursor..cursor + blocks * 128);
                assert_eq!(scales, keys.end..keys.end + blocks * 4);
                assert_eq!(tail, scales.end..scales.end + valid % 4 * 256);
                assert_eq!(plan.tail_offset, (valid / 4 * 4 % slots) * 256);
                assert!(plan.tail_offset + tail.len() <= slots * 256);
                cursor = tail.end;
            }
            assert_eq!(cursor, plan.bytes);
            assert_ne!(plan.bytes, valid / 4 * layers * 256);
            assert!(plan.matches(valid, valid, cursor));
            assert!(!plan.matches(valid + 1, valid, cursor));
            assert!(!plan.matches(valid, valid - 1, cursor));
            assert!(!plan.matches(valid, valid, cursor - 1));
        }
    }
    for (n, slots, l) in [(0, 16, 10), (4, 0, 10), (14, 15, 10), (14, 2, 10),
                          (10, 16, 0), (usize::MAX, 16, 10), (16, 16, usize::MAX)] {
        assert!(QsaSnapshot::new(n, slots, l).is_none());
    }
}

#[test]
fn cache_mem_qsa_pooled_k_session_payload_roundtrip_and_spans() {
    let sizes = CaptureSizes {
        kv_layer_bytes: 32,
        num_full_layers: 10,
        mtp: false,
        ssm_bytes: 64,
        conv_bytes: 32,
        ple_conv_bytes: None,
        hc_bytes: 16,
    };
    let qsa_bytes = 10 * 4 * QSA_HEAD_DIM * 2;
    let spans = plan_capture_spans_with_qsa(sizes, Some(qsa_bytes), 16);
    assert_eq!(spans.qsa_valid_len, 16);
    assert_eq!(spans.qsa_pooled_k.as_ref().map(|r| r.len()), Some(qsa_bytes));

    let raw_buf = vec![0x5Au8; spans.total];
    let state = RawCapturedSessionState {
        buf: raw_buf,
        spans,
        tool_id: "sess".into(),
        release: "r1".into(),
        prompt_tokens: (0..16).collect(),
        next_rope_pos: 16,
        kv_dtype: KvCacheDType::FP8E4M3,
        num_full_layers: 10,
        num_linear_layers: 30,
        weights_fingerprint: 0xDEAD_BEEF_CAFE_BABEu64,
    }
    .build_state()
    .expect("build state with QSA");
    assert_eq!(state.qsa_valid_len(), 16);
    assert_eq!(state.qsa_pooled_k().len(), qsa_bytes);
    assert!(snapshot_weights_match(
        state.header(),
        0xDEAD_BEEF_CAFE_BABEu64
    ));

    let encoded = encode_session_payload(&state);
    let decoded = decode_session_payload(&encoded).expect("decode state with QSA");
    assert_eq!(decoded.qsa_valid_len(), 16);
    assert_eq!(decoded.qsa_pooled_k(), state.qsa_pooled_k());
    assert!(snapshot_weights_match(
        decoded.header(),
        0xDEAD_BEEF_CAFE_BABEu64
    ));
}

#[test]
fn cache_mem_vram_tool_bank_lru_remove_reclaims_bytes() {
    let mut lru = VramToolBankLru::new(1024);
    let k1 = qwen4_cache::ToolStateKey::new("t1", "1");
    let k2 = qwen4_cache::ToolStateKey::new("t2", "1");
    assert!(lru.insert(k1.clone(), 400).is_empty());
    assert!(lru.insert(k2.clone(), 400).is_empty());
    assert_eq!(lru.used_bytes, 800);
    assert!(lru.remove(&k1));
    assert_eq!(lru.used_bytes, 400);
    assert!(!lru.remove(&k1));
}

#[test]
fn cache_mem_cuda_engine_invariants_source_check() {
    let src = super::GPU_ENGINE_PROD_SRC;

    let r_start = src
        .find("fn resume_bg_prefill_from_slot(\n        &mut self,\n        pool: &ConcurrentGpuPool,")
        .expect("resume fn");
    let r_body = &src[r_start..r_start + 1200];
    assert!(r_body.contains("self.invalidate_qsa();"));
    assert!(r_body.contains("self.mtp_kv_valid_len = 0;"));

    let b_start = src.find("pub fn bake_tool_state(").expect("bake fn");
    let b_body = &src[b_start..b_start + 500];
    assert!(b_body.contains(".with_weights_fingerprint(self.weights_fingerprint)"));

    let g_start = src.find("fn capture_decode_graphs(&mut self, ssm_bank: usize)").expect("graph fn");
    let g_end = src[g_start..]
        .find("fn ensure_decode_step_pinned(")
        .expect("graph fn end");
    let g_body = &src[g_start..g_start + g_end];
    assert!(g_body.contains("self.linear_ckpt_ctx("));
    assert!(g_body.contains("tail_no_lmhead"));

    let v_start = src.find("pub fn lookup_vision_cache_hash(").expect("vision fn");
    let v_end = src[v_start..].find("pub fn reset_request_state(").expect("vision end");
    let v_body = &src[v_start..v_start + v_end];
    assert!(
        !v_body.contains("lock_session_caches("),
        "engine vision methods must lock run_scoped.vision directly, never session_caches"
    );

    let df_pos = src.find("engine.ensure_dflash2_graph(false);").expect("dflash2 capture");
    let pin_pos = src.find("engine.apply_boot_l2_pin();").expect("boot l2 pin");
    assert!(pin_pos > df_pos, "L2 pinning must occur after DFlash2 graph capture");

    let c_start = src.find("fn capture_live_state(").expect("capture fn");
    let c_body = &src[c_start..c_start + 1200];
    assert!(c_body.contains("push_pinned_buf_reaped("));

    let kv_start = src
        .find("fn try_launch_kv_ssm_transfer_fused(")
        .expect("kv transfer fn");
    let kv_end = src[kv_start..]
        .find("fn copy_prefill_state_to_slot(")
        .expect("kv transfer end");
    let kv_body = &src[kv_start..kv_start + kv_end];
    assert!(kv_body.contains("self.kv_transfer_in_flight"));
    assert!(kv_body.contains("ev.synchronize()?"));
    assert!(kv_body.contains("ev.record_on_raw(stream)"));

    let st_start = src
        .find("fn stage_concurrent_slot_tables(")
        .expect("stage fn");
    let st_end = src[st_start..]
        .find("fn partition_concurrent_spec_rows(")
        .expect("stage end");
    let st_body = &src[st_start..st_start + st_end];
    let val_pos = st_body.find("r.page_table.len() > pool.max_pages_per_seq").expect("pre-validate");
    let push_pos = st_body.find("push_mapped_ctrl_slice(").expect("push");
    let flush_pos = st_body.find("flush_mapped_ctrl_slices(stream)").expect("flush");
    let commit_pos = st_body.find("pool.row_slots = slots;").expect("commit");
    assert!(val_pos < push_pos && push_pos < flush_pos && flush_pos < commit_pos);

    let l2_start = src
        .find("fn restore_single_stream_l2_persist(")
        .expect("restore l2 fn");
    let l2_end = src[l2_start..].find("fn invalidate_qsa(").expect("restore l2 end");
    let l2_body = &src[l2_start..l2_start + l2_end];
    assert!(l2_body.contains("if desired == super::DynamicL2PinPlan::Unpin"));
    assert!(l2_body.contains("self.release_single_stream_l2_persist();"));
}

#[test]
fn opus_p1_3_blind_cache_slot_alternation_is_per_run_isolated() {
    let blind = EngineBlindCache::new(16 * 1024 * 1024, 0xABCD, Arc::default());
    let key_a = track_g_key(0x11);
    let key_b = track_g_key(0x22);
    let contract_a = wave2a_contract(Some("tenant-a"), Some("run-a"), false, 300);
    let contract_b = wave2a_contract(Some("tenant-b"), Some("run-b"), false, 300);

    let toks_a1: Vec<i32> = (0..16).collect();
    let toks_a2: Vec<i32> = (0..24).collect();
    let toks_b1: Vec<i32> = (100..116).collect();
    let p_a1 = encode_session_payload(&wave4b_raw_state(&toks_a1).build_state().unwrap());
    let p_a2 = encode_session_payload(&wave4b_raw_state(&toks_a2).build_state().unwrap());
    let p_b1 = encode_session_payload(&wave4b_raw_state(&toks_b1).build_state().unwrap());

    blind
        .seal_checkpoint(
            &key_a,
            &contract_a,
            Some(1),
            BlindPrefix {
                tokens: &toks_a1,
                image_hashes: &[],
                mrope_positions: &[],
            },
            &p_a1,
            1000,
        )
        .unwrap();
    blind
        .seal_checkpoint(
            &key_b,
            &contract_b,
            Some(1),
            BlindPrefix {
                tokens: &toks_b1,
                image_hashes: &[],
                mrope_positions: &[],
            },
            &p_b1,
            1001,
        )
        .unwrap();
    blind
        .seal_checkpoint(
            &key_a,
            &contract_a,
            Some(1),
            BlindPrefix {
                tokens: &toks_a2,
                image_hashes: &[],
                mrope_positions: &[],
            },
            &p_a2,
            1002,
        )
        .unwrap();

    let mut diverged = toks_a1.clone();
    diverged.extend_from_slice(&[999, 998, 997]);
    let hit_a1 = blind
        .open_checkpoint(
            &key_a,
            &contract_a,
            Some(1),
            BlindPrefix {
                tokens: &diverged,
                image_hashes: &[],
                mrope_positions: &[],
            },
            1003,
        )
        .expect("interleaved run-B must not cause run-A seal 2 to overwrite run-A slot 0");
    assert_eq!(hit_a1.header().prompt_token_len, 16);

    let mut extended = toks_a2.clone();
    extended.push(555);
    let hit_a2 = blind
        .open_checkpoint(
            &key_a,
            &contract_a,
            Some(1),
            BlindPrefix {
                tokens: &extended,
                image_hashes: &[],
                mrope_positions: &[],
            },
            1003,
        )
        .expect("run-A slot 1 must also exist");
    assert_eq!(hit_a2.header().prompt_token_len, 24);
}

#[test]
fn tdd_multimodal_chunked_prefill_and_async_vision_l3() {
    let src = super::GPU_ENGINE_PROD_SRC;
    let sup_start = src
        .find("fn supports_chunked_bg_prefill(&self, job: &ConcurrentJob) -> bool {")
        .expect("supports_chunked_bg_prefill");
    let sup_body = &src[sup_start..sup_start + 300];
    assert!(
        sup_body.contains("self.engine.vision.is_some()")
            && !sup_body.contains("&& job.input.images.is_empty()"),
        "multimodal prompts must enter chunked background prefill whenever vision encoder is present"
    );
    let cur_start = src.find("struct BgPrefillCursor {").expect("BgPrefillCursor");
    let cur_end = cur_start + src[cur_start..].find("\n    }").expect("BgPrefillCursor end");
    let cur_body = &src[cur_start..cur_end];
    assert!(
        cur_body.contains("mm_embeds_ptr") && cur_body.contains("mm_slots_all"),
        "BgPrefillCursor must keep VRAM vision embeddings and mm_slots across chunks"
    );
    let vis_start = src
        .find("fn store_new_vision_embeddings(")
        .expect("store_new_vision_embeddings");
    let vis_body = &src[vis_start..vis_start + 1500];
    assert!(
        !vis_body.contains("self.backend.synchronize()?;"),
        "store_new_vision_embeddings must copy asynchronously on a DMA stream off the TTFT/worker path"
    );
}

#[test]
fn tdd_stage2_dflash2_snapshot_compat_and_prefill_chunk_guards() {
    assert!(!snapshot_requires_mtp_kv(false, false, false));
    assert!(!snapshot_requires_mtp_kv(true, true, false));
    assert!(snapshot_requires_mtp_kv(true, false, false));
    assert!(snapshot_requires_mtp_kv(true, true, true));

    let src = super::GPU_ENGINE_PROD_SRC;
    let bg_start = src
        .find("fn step_bg_prefill_chunk(")
        .expect("step_bg_prefill_chunk");
    let bg_end = bg_start + 3500;
    let bg_body = &src[bg_start..bg_end];
    assert!(
        !bg_body.contains("let mtp_active = self.mtp.is_some() && self.config.mtp_steps > 0;"),
        "step_bg_prefill_chunk must not require has_mtp_kv when concurrent decode skips MTP prefill"
    );

    let l1_start = src
        .find("fn l1_prefix_hint(&mut self, job: &ConcurrentJob)")
        .expect("l1_prefix_hint");
    let l1_body = &src[l1_start..l1_start + 700];
    assert!(
        !l1_body.contains("mtp_active: engine.mtp.is_some() && engine.config.mtp_steps > 0,"),
        "l1_prefix_hint must check snapshot_requires_mtp_kv, not raw mtp_steps > 0"
    );

    let ap_start = src
        .find("fn active_prefill_chunk(&self, decoding: usize, base_chunk: usize) -> usize {")
        .expect("active_prefill_chunk");
    let ap_body = &src[ap_start..ap_start + 900];
    assert!(
        !ap_body.contains("plan_prefill_chunk("),
        "active_prefill_chunk must not shrink short-prompt threshold below base via plan_prefill_chunk"
    );

    let mix_start = src
        .find("let piggyback_p = plan_mixed_prefill_tokens_for_hw(")
        .expect("piggyback_p");
    let mix_body = &src[mix_start..mix_start + 220];
    assert!(
        mix_body.contains("bg.burst_mode"),
        "mixed prefill must pass bg.burst_mode to plan_mixed_prefill_tokens"
    );
}

#[test]
fn v13_p0_generic_session_save_tag_isolates_unrelated_prompts_but_joins_same_conversation() {
    let turn1: Vec<i32> = (100..500).collect();
    let mut turn2 = turn1.clone();
    turn2.extend(900..950);
    let unrelated: Vec<i32> = (5000..5400).collect();

    let tag_t1 = session_save_tag("__generic_turns__", &turn1);
    let tag_t2 = session_save_tag("__generic_turns__", &turn2);
    let tag_other = session_save_tag("__generic_turns__", &unrelated);
    assert_eq!(tag_t1, tag_t2, "multi-turn continuation must share tag to join Turn 1 save");
    assert_ne!(tag_t1, tag_other, "unrelated generic prompts must never block each other");
    assert_eq!(session_save_tag("explicit-run-42", &turn1), "explicit-run-42");
}

#[test]
fn v14_u3_live_single_prefix_match_invariants_and_isolation() {
    let mut ext = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(300),
        generic_prefix_cache_write: true,
        ..GenerateRequestExt::default()
    };
    assert!(can_read_live_single_prefix(&ext, false, false));
    assert_eq!(
        live_single_prefix_write_ttl(&ext, false, false),
        Some(std::time::Duration::from_secs(300))
    );
    assert!(!can_read_live_single_prefix(&ext, true, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, true, false), None);
    assert!(!can_read_live_single_prefix(&ext, false, true));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, true), None);

    ext.generic_prefix_cache_write = false;
    assert!(can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.generic_prefix_cache_write = true;
    ext.final_turn = true;
    assert!(can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.final_turn = false;

    ext.generic_prefix_cache_ttl_secs = Some(0);
    assert!(!can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.generic_prefix_cache_ttl_secs = Some(300);

    ext.blind_cache_key = Some(track_g_key(0x07));
    assert!(!can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.blind_cache_key = None;

    ext.contract = Some(wave2a_contract(Some("tenant-a"), Some("run-1"), true, 300));
    assert!(!can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.contract = Some(wave2a_contract(Some("tenant-a"), Some("run-1"), false, 0));
    assert!(can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.contract = Some(wave2a_contract(Some("tenant-a"), Some("run-1"), false, 300));
    assert!(can_read_live_single_prefix(&ext, false, false));
    assert_eq!(
        live_single_prefix_write_ttl(&ext, false, false),
        Some(std::time::Duration::from_secs(300))
    );
    assert_eq!(live_single_prefix_tenant_scope(&ext).as_deref(), Some("tenant-a"));

    let now = std::time::Instant::now();
    let live = LiveSinglePrefix {
        tokens: vec![10, 20, 30, 40, 50],
        next_rope_pos: 5,
        tenant_scope: Some("tenant-a".to_string()),
        run_id: None,
        weights_fingerprint: 0xDEAD_BEEF,
        expires_at: Some(now + std::time::Duration::from_secs(60)),
    };
    let next_prompt = vec![10, 20, 30, 40, 50, 60, 70];

    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-a"), 0xDEAD_BEEF, 5, 4, now),
        Some(5)
    );
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-a"), 0xDEAD_BEEF, 5, 5, now),
        Some(5)
    );
    assert_eq!(
        match_live_single_prefix(
            Some(&live),
            &next_prompt,
            Some("tenant-a"),
            0xDEAD_BEEF,
            5,
            0,
            now + std::time::Duration::from_secs(60),
        ),
        None
    );
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-a"), 0xDEAD_BEEF, 5, 6, now),
        None
    );
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-b"), 0xDEAD_BEEF, 5, 0, now),
        None
    );
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, None, 0xDEAD_BEEF, 5, 0, now),
        None
    );
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-a"), 0x1234, 5, 0, now),
        None
    );
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-a"), 0xDEAD_BEEF, 4, 0, now),
        None
    );
    assert_eq!(
        match_live_single_prefix(Some(&live), &[10, 20, 30, 40, 50], Some("tenant-a"), 0xDEAD_BEEF, 5, 0, now),
        None
    );
    assert_eq!(
        match_live_single_prefix(Some(&live), &[10, 20, 99, 40, 50, 60], Some("tenant-a"), 0xDEAD_BEEF, 5, 0, now),
        None
    );

    assert_eq!(spec_early_stop_commit_adv(3, true, 8), Some(3));
    assert_eq!(spec_early_stop_commit_adv(1, true, 8), Some(1));
    assert_eq!(spec_early_stop_commit_adv(2, false, 8), Some(3));
    assert_eq!(spec_early_stop_commit_adv(7, false, 8), Some(8));
    assert_eq!(spec_early_stop_commit_adv(8, false, 8), None);
    assert_eq!(spec_early_stop_commit_adv(0, true, 8), None);
}

#[test]
fn v15_b3_qsa_indexer_bf16_cache_bytes_and_dispatch() {
    let mib = 1024 * 1024;
    assert_eq!(qsa_indexer_cache_bytes_fp8(262_144, 1), 722 * mib + mib / 2);
    assert_eq!(qsa_indexer_cache_bytes_fp8(3, 1), 10 * (4 * 256 + 128 + 4));
    assert_eq!(qsa_indexer_cache_bytes_fp8(500_000, 2 * mib), 10 * (140 * mib + 500_000));
    assert_eq!(qsa_indexer_cache_bytes_bf16(131_072), 400 * mib);
    assert_eq!(qsa_indexer_cache_bytes_bf16(32_768), 100 * mib);
    assert_eq!(qsa_indexer_cache_bytes_bf16(32_768) * 2, qsa_indexer_cache_bytes(32_768));

    assert!(should_use_v34_qsa_bf16_cache(true, true, true));
    assert!(!should_use_v34_qsa_bf16_cache(false, true, true));
    assert!(!should_use_v34_qsa_bf16_cache(true, false, true));
    assert!(!should_use_v34_qsa_bf16_cache(true, true, false));

    let src = super::GPU_ENGINE_PROD_SRC;
    for sym in [
        "qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120",
        "qsa_indexer_score_topk_tc_fp8_v35_sm120",
        "qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120",
    ] {
        assert!(src.contains(sym), "gpu_engine.rs must wire {sym}");
    }
}

#[test]
fn v15_b5_decode_splitkv_48sm_and_uma_zero_copy_engram() {
    for b in 1..=4 {
        assert_eq!(decode_full_attn_tc_splits_for_hw(b, 48, true, true), 24);
    }
    for b in 5..=8 {
        assert_eq!(decode_full_attn_tc_splits_for_hw(b, 48, true, true), 16);
    }
    for b in 1..=4 {
        assert_eq!(decode_full_attn_tc_splits_for_hw(b, 170, false, true), 32);
    }
    for b in 5..=8 {
        assert_eq!(decode_full_attn_tc_splits_for_hw(b, 170, false, true), 16);
    }
    assert!(should_use_uma_zero_copy_engram(true, true));
    assert!(!should_use_uma_zero_copy_engram(true, false));
    assert!(!should_use_uma_zero_copy_engram(false, true));
    assert!(should_use_paged_multi_slot_out16(true));
    assert!(!should_use_paged_multi_slot_out16(false));
}

#[test]
fn wave4_11_total_victory_icache_router_shared_down_c4_and_ss_tdd() {
    let v33 = super::SM120_ALL_CUDA_SRC;
    let v31 = super::SM120_ALL_CUDA_SRC;
    let v30 = super::SM120_ALL_CUDA_SRC;
    let levers = super::SM120_ALL_CUDA_SRC;
    let prod_src = super::GPU_ENGINE_PROD_SRC;

    for (name, src, anchor) in [
        ("v33", &v33, "void dflash2_shortlist_lmhead_w4a4_v33_sm120("),
        ("v31", &v31, "void lmhead_nvfp4_w4a4_topk32_masked_v31_sm120("),
        ("v30", &v30, "void lmhead_nvfp4_w4a4_topk32_v30_sm120("),
    ] {
        let fn_body = &src[src.find(anchor).expect("lmhead anchor")..];
        let fn_end = fn_body.find("pdl_launch_dependents();\n}").unwrap_or(fn_body.len());
        let body = &fn_body[..fn_end];
        assert!(
            body.contains("#pragma unroll 1\n                for (int r = 0; r < WARP_ROWS; ++r)")
                || body.contains("#pragma unroll 1\n        for (int r = 0; r < WARP_ROWS; ++r)"),
            "{name} must use `#pragma unroll 1` on WARP_ROWS top-32 epilogue loop"
        );
        assert!(
            !body.contains("#pragma unroll\n                for (int r = 0; r < WARP_ROWS; ++r)"),
            "{name} must not fully unroll WARP_ROWS top-32 epilogue loop"
        );
        assert!(
            !body.contains("#pragma unroll\n        for (int r = 0; r < WARP_ROWS; ++r)"),
            "{name} must not fully unroll WARP_ROWS final sort loop"
        );
    }

    assert!(should_use_prefill_warp_moe_router(true, 9, true));
    assert!(should_use_prefill_warp_moe_router(true, 48, true));
    assert!(!should_use_prefill_warp_moe_router(true, 8, true));

    assert!(
        levers.contains("void shared_down_w4a4_gated_v36_sm120("),
        "pro6000 levers must define hardware W4A4 shared_down_w4a4_gated_v36_sm120"
    );
    assert!(
        should_use_small_n_w4a4_v36(48, 2048, 2048, 188, false),
        "PRO 6000 B=48 N=2048 must use single-pass BM<=64 W4A4 instead of 16-CTA cuBLASLt 128x128"
    );
    assert!(
        should_use_small_n_w4a4_v36(48, 4096, 2048, 188, false),
        "PRO 6000 B=48 N=4096 must use single-pass BM<=64 W4A4 instead of 32-CTA cuBLASLt 128x128"
    );
    assert!(
        !should_use_small_n_w4a4_v36(128, 2048, 2048, 188, false),
        "B >= 65 N >= 1024 stays on cuBLASLt W4A4"
    );

    let mut hp = HardwareProfile::rtx_5090();
    hp.sm_count = 188;
    let model = crate::adaptive_ecu::BlackwellCostModel::from_profile(&hp, 8);
    let mut timers = crate::adaptive_ecu::OnlineStepTimers::default();
    timers.record_plain_step(4, 4.45);
    timers.record_verify_round_k(4, 2, 7.3);
    let tr_cold = SlotSpecTracker::default();
    let ctx_plain = EcuSpecGateCtx {
        active_c: 4,
        k: 2,
        has_grammar: false,
        unified: false,
        timers: &timers,
        model: &model,
        energy_multiplier: 1.0,
    };
    assert!(
        !ecu_slot_allow_spec_with_energy(&tr_cold, &ctx_plain),
        "PRO 6000 plain C=4 with K=2 must stay on fast fused plain B=4 instead of slower K=2 spec"
    );
    let ctx_gram = EcuSpecGateCtx { has_grammar: true, ..ctx_plain };
    assert!(
        ecu_slot_allow_spec_with_energy(&tr_cold, &ctx_gram),
        "PRO 6000 grammar/tool C=4 with K=2 still uses B<=8 spec"
    );

    assert!(
        prod_src.contains("!is_in_think_prose(plan_ctx.lookahead_text, self.dflash2_pacing.think_open_at_start)"),
        "has_active_structured_c1 must exclude <think> prose so JSON C=1 uses fast B=4 during thinking"
    );

    let mut in_b4 = false;
    let prose = AdaptiveDflash2State { ema_accept: 1.4 };
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&prose, &mut in_b4, true, 7, "prose", false, (188, false, 128)),
        3,
        "PRO 6000 short-ctx prose with ema < 2.8 uses 4.08 ms B=4 (draft_len=3)"
    );
    let high = AdaptiveDflash2State { ema_accept: 2.4 };
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&high, &mut in_b4, true, 7, "prose", false, (188, false, 128)),
        7,
        "PRO 6000 high-accept streak (>= 3.3) promotes to full B=8"
    );
}

#[test]
fn pro6000_wave4_13_bitonic_topk_grammar_drain_c4_engram_and_zero_sync_tdd() {
    let prod_src = super::GPU_ENGINE_PROD_SRC;
    let v27 = super::SM120_ALL_CUDA_SRC;
    let v30 = super::SM120_ALL_CUDA_SRC;
    let v31 = super::SM120_ALL_CUDA_SRC;
    let v33 = super::SM120_ALL_CUDA_SRC;
    let levers = super::SM120_ALL_CUDA_SRC;

    assert!(
        v27.contains("warp_topk32_merge_chunk_v36("),
        "qwen4_sm120_v27_lmhead_gdn.cuh must define warp_topk32_merge_chunk_v36"
    );
    for (name, file, marker) in [
        ("v30", v30, "void lmhead_nvfp4_w4a4_topk32_v30_sm120("),
        ("v31", v31, "void lmhead_nvfp4_w4a4_topk32_masked_v31_sm120("),
        ("v33", v33, "void dflash2_shortlist_lmhead_w4a4_v33_sm120("),
    ] {
        let pos = file.find(marker).unwrap_or_else(|| panic!("{name} marker"));
        let end = pos + file[pos..].find("\nextern \"C\" __global__").unwrap_or(file.len() - pos);
        let body = &file[pos..end];
        assert!(
            body.contains("warp_topk32_merge_chunk_v36(") && !body.contains("warp_topk_insert_sm120("),
            "{name} must use parallel warp_topk32_merge_chunk_v36 instead of serial warp_topk_insert_sm120"
        );
    }

    let better = |av: f32, ai: i32, bv: f32, bi: i32| -> bool {
        av > bv || (av == bv && ai < bi)
    };
    let bitonic_merge_32 = |rv: &mut [f32; 32], ri: &mut [i32; 32], cv_in: &[f32; 32], ci_in: &[i32; 32]| {
        let mut cv = *cv_in;
        let mut ci = *ci_in;
        let mut k = 2usize;
        while k <= 32 {
            let mut j = k >> 1;
            while j > 0 {
                let prev_v = cv;
                let prev_i = ci;
                for lane in 0..32 {
                    let partner = lane ^ j;
                    let dir_asc = (lane & k) == 0;
                    let lane_is_lo = (lane & j) == 0;
                    let ov = prev_v[partner];
                    let oi = prev_i[partner];
                    let other_better = better(ov, oi, prev_v[lane], prev_i[lane]);
                    let want_better = lane_is_lo != dir_asc;
                    if if want_better { other_better } else { !other_better && (ov != prev_v[lane] || oi != prev_i[lane]) } {
                        cv[lane] = ov;
                        ci[lane] = oi;
                    }
                }
                j >>= 1;
            }
            k <<= 1;
        }
        for lane in 0..32 {
            if better(cv[lane], ci[lane], rv[lane], ri[lane]) {
                rv[lane] = cv[lane];
                ri[lane] = ci[lane];
            }
        }
        let mut j = 16usize;
        while j > 0 {
            let prev_v = *rv;
            let prev_i = *ri;
            for lane in 0..32 {
                let partner = lane ^ j;
                let lane_is_lo = (lane & j) == 0;
                let ov = prev_v[partner];
                let oi = prev_i[partner];
                let other_better = better(ov, oi, prev_v[lane], prev_i[lane]);
                if if lane_is_lo { other_better } else { !other_better && (ov != prev_v[lane] || oi != prev_i[lane]) } {
                    rv[lane] = ov;
                    ri[lane] = oi;
                }
            }
            j >>= 1;
        }
    };
    let mut rv = [f32::NEG_INFINITY; 32];
    let mut ri = [i32::MAX; 32];
    let mut all_valid = Vec::new();
    for chunk in 0..6usize {
        let mut cv = [f32::NEG_INFINITY; 32];
        let mut ci = [i32::MAX; 32];
        for lane in 0..32 {
            let vid = (chunk * 32 + lane) as i32;
            let allowed = (vid % 3 != 0) && (vid < 180);
            let raw = if vid == 17 { f32::NAN } else { ((vid * 37) % 23) as f32 - 10.0 };
            if allowed && !raw.is_nan() {
                cv[lane] = raw;
                ci[lane] = vid;
                all_valid.push((raw, vid));
            }
        }
        bitonic_merge_32(&mut rv, &mut ri, &cv, &ci);
    }
    all_valid.sort_by(|a, b| {
        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
    });
    for rank in 0..32 {
        assert_eq!((rv[rank], ri[rank]), all_valid[rank], "bitonic rank {rank} must match exact top-32");
    }

    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 4], &[7; 4], &[2.6; 4], (1024, 4, 16), None, false),
        2,
        "PRO 6000 C=4 drain stays inside B<=8 cliff (K=2)"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 2], &[7; 2], &[2.6; 2], (1024, 2, 16), None, false),
        4,
        "PRO 6000 C=2 drain stays inside B<=8 cliff (K=4)"
    );

    let lcf_pos = prod_src.find("fn launch_concurrent_forward(").expect("launch_concurrent_forward");
    let lcf_body = &prod_src[lcf_pos..lcf_pos + 3500];
    assert!(
        lcf_body.contains("launch_engram_gpu_gather_on_stream("),
        "launch_concurrent_forward must capture VRAM-resident engram_gather inside ConcurrentDecodeGraph"
    );
    assert!(
        prod_src.contains("ENGRAM_OFF"),
        "decode_concurrent_step must stage d_ngrams via pinned step_ctrl_pinned (ENGRAM_OFF)"
    );

    assert!(
        levers.contains("void pack_dflash2_verify_ctrl_v36_sm120("),
        "qwen4_sm120_pro6000_levers.cuh must define pack_dflash2_verify_ctrl_v36_sm120"
    );
    assert!(
        can_use_zero_sync_dflash2_verify((true, true, true, true), (false, false, true, true)),
        "plain single-stream VRAM-PLE captured graph with pack kernel must use zero-sync draft->verify"
    );
    assert!(
        !can_use_zero_sync_dflash2_verify((true, true, true, true), (true, false, true, true)),
        "grammar request must NOT bypass CPU grammar check via zero-sync verify"
    );
    assert!(
        !can_use_zero_sync_dflash2_verify((true, true, true, true), (false, false, false, true)),
        "deterministic suffix/grammar burst must NOT bypass hybrid draft packing"
    );
    assert!(
        should_skip_greedy_sample_ctrl_upload(0.0, true),
        "T=0.0 greedy must skip redundant sample_ctrl H2D after initial upload"
    );
    assert!(
        !should_skip_greedy_sample_ctrl_upload(0.2, true),
        "T=0.2 stochastic must keep updating RNG step counter"
    );
}

#[test]
fn pro6000_wave4_14_schema_hash_splits_and_pinned_engram_tdd() {
    let prod_src = super::GPU_ENGINE_PROD_SRC;

    let raw_a = serde_json::json!({
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "status": {"type": "string", "enum": ["approved", "flagged"]},
            "total_usd": {"type": "number"}
        },
        "required": ["order_id", "status", "total_usd"],
        "additionalProperties": false
    });
    let raw_b = raw_a.clone();
    let raw_c = serde_json::json!({
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "status": {"type": "string", "enum": ["approved", "rejected"]},
            "total_usd": {"type": "number"}
        },
        "required": ["order_id", "status", "total_usd"],
        "additionalProperties": false
    });
    let sa = std::sync::Arc::new(crate::json_grammar::SchemaNode::from_json_schema(&raw_a));
    let sb = std::sync::Arc::new(crate::json_grammar::SchemaNode::from_json_schema(&raw_b));
    let sc = std::sync::Arc::new(crate::json_grammar::SchemaNode::from_json_schema(&raw_c));
    assert_ne!(std::sync::Arc::as_ptr(&sa), std::sync::Arc::as_ptr(&sb));
    assert_eq!(sa.content_hash(), sb.content_hash(), "identical schemas must share MaskCache key");
    assert_ne!(sa.content_hash(), sc.content_hash(), "different enum schemas must have distinct keys");
    assert!(
        !prod_src.contains("Arc::as_ptr(schema)"),
        "schema_mask_caches must key by schema.content_hash(), never heap pointer Arc::as_ptr(schema)"
    );

    assert_eq!(choose_paged_verify_splits_for_sm(256, 188, None), 4);
    assert_eq!(choose_paged_verify_splits_for_sm(64, 188, None), 1);
    assert_eq!(choose_paged_verify_splits_for_sm(256, 170, None), 1);
    assert_eq!(choose_paged_verify_splits_for_sm(256, 48, None), 1);
    assert_eq!(choose_paged_verify_splits_for_sm(256, 188, Some("1")), 1);

    assert!(
        prod_src.contains("engram_ngrams_pinned"),
        "upload_engram_rows_on_stream must use dedicated pinned staging instead of extra ctrl_packer flush"
    );
    assert_eq!(
        concurrent_kv_initial_resident_bytes(544 * 1024 * 1024),
        64 * 1024 * 1024,
        "96 GB PRO 6000 (544 MiB/layer) must pre-map 64 MiB/layer (1.28 GiB total) to kill 396 us cuMemMap stalls"
    );
    assert_eq!(
        concurrent_kv_initial_resident_bytes(64 * 1024 * 1024),
        8 * 1024 * 1024,
        "smaller VRAM pools keep 8 MiB/layer initial ElasticVMM mapping"
    );
}

#[test]
fn live_prefix_skips_only_redundant_session_reads() {
    for (live, blind, saved, expected_read, probes) in [
        (Some(80), false, Some(80), false, 1),
        (Some(80), false, Some(64), false, 1),
        (Some(80), false, None, false, 1),
        (Some(80), false, Some(96), true, 1),
        (None, false, Some(64), true, 0),
        (Some(80), true, None, true, 0),
    ] {
        let mut calls = 0;
        let read = needs_session_restore_lookup(live, blind, || {
            calls += 1;
            saved
        });
        assert_eq!((read, calls), (expected_read, probes));
    }
}

#[test]
fn unified_radix_cache_normalizes_generic_tenant_and_prunes_tree_nodes() {
    let mut radix: UnifiedPrefixRadixCache<usize> = UnifiedPrefixRadixCache::new(16, 16, 2);
    let now = std::time::Instant::now();
    let p1: Vec<i32> = (0..32).collect();
    let p2: Vec<i32> = (100..132).collect();
    let p3: Vec<i32> = (200..232).collect();

    assert!(radix.insert((None, Some("r1")), &p1, vec![0, 1], 11, now, 60).is_none());
    assert!(radix.insert((Some(""), Some("r2")), &p2, vec![2, 3], 22, now, 60).is_none());
    let evicted = radix.insert((Some("__generic__"), Some("r3")), &p3, vec![4, 5], 33, now, 60);
    assert_eq!(evicted.map(|(_, c)| c.ssm_slot_data), Some(11));
    assert_eq!(radix.total_radix_pages(), 4);

    let released = radix.release_run("__generic__", "r2");
    assert_eq!(released.len(), 1);
    assert_eq!(released[0].1.ssm_slot_data, 22);
    assert_eq!(radix.total_radix_pages(), 2);

    let expired = radix.prune_expired(now + std::time::Duration::from_secs(61));
    assert_eq!(expired.len(), 1);
    assert_eq!(radix.total_radix_pages(), 0);
}

#[test]
fn persistent_session_cache_replays_host_ram_checkpoint_across_restart() {
    let dir = std::env::temp_dir().join(format!(
        "qwen4_srv_persist_ram_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = qwen4_cache::ttl_session_cache::CheckpointStoreConfig {
        ram_budget_bytes: 1 << 20,
        ssd_dir: Some(dir.clone()),
        max_ttl: qwen4_cache::ttl_session_cache::DEFAULT_MAX_TTL,
    };
    let tokens: Vec<i32> = (0..160).collect();
    let contract = wave2a_contract(Some("tenant-a"), Some("run-q4idx"), false, 600);
    let mut job = t3a_blind_job(&tokens[..128], 0, false);
    job.contract = contract.clone();
    {
        let caches = std::sync::Mutex::new(
            EngineSessionCaches::new_with_persistence(cfg.clone(), 4096, 0xABCD, true).unwrap(),
        );
        let outcome = run_session_save_job(&caches, &job).unwrap();
        assert_eq!(
            outcome,
            Some(qwen4_cache::ttl_session_cache::PutOutcome::Stored(
                qwen4_cache::ttl_session_cache::Tier::HostRam
            ))
        );
    }

    let mut reopened = EngineSessionCaches::new_with_persistence(cfg, 4096, 0xABCD, true).unwrap();
    let step = reopened
        .restore_checkpoint_no_io(&contract, &tokens, &[], &[])
        .unwrap()
        .expect("HostRam session checkpoint must survive clean restart");
    let hit = match step {
        qwen4_cache::ttl_session_cache::LookupStep::NeedSsdRead(pending) => {
            qwen4_cache::ttl_session_cache::ConversationCheckpointStore::execute_ssd_read(&pending)
                .unwrap()
        }
        qwen4_cache::ttl_session_cache::LookupStep::Hit(h) => h,
    };
    assert_eq!(hit.depth, 128);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lcp_radix_guards_prompts_above_32768_from_splitting_recording_and_restoring_without_qsa() {
    use qwen4_cache::{SectionSpan, StateSnapshotHeader};

    let mut recent = Vec::new();
    let over_cap: Vec<i32> = (0..32_769).collect();
    record_recent_prefix_prompt_into(&mut recent, Some("t"), Some("r1"), &over_cap);
    assert!(recent.is_empty());

    let at_cap: Vec<i32> = (0..32_768).collect();
    record_recent_prefix_prompt_into(&mut recent, Some("t"), Some("r1"), &at_cap);
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0].2.len(), 16_384);

    assert_eq!(
        compute_lcp_radix_split_depth(&recent, Some("t"), &at_cap, 0),
        Some(16_384)
    );
    assert_eq!(
        compute_lcp_radix_split_depth(&recent, Some("t"), &over_cap, 0),
        None
    );
    let mut long_533k = at_cap[..16_384].to_vec();
    long_533k.resize(533_000, 7);
    assert_eq!(
        compute_lcp_radix_split_depth(&recent, Some("t"), &long_533k, 0),
        None
    );

    let make_hdr = |tool_id: &str, qsa_valid_len: usize| StateSnapshotHeader {
        version: 1,
        tool_id: tool_id.to_string(),
        release: "runtime".to_string(),
        prompt_hash_fnv1a64: 0x1234,
        weights_fingerprint: 0,
        prompt_token_len: 16_384,
        next_rope_pos: 16_384,
        kv_dtype: KvCacheDType::FP8E4M3,
        num_full_layers: 10,
        has_mtp_kv: false,
        num_linear_layers: 30,
        has_ple_conv: false,
        full_k_bytes: SectionSpan::default(),
        full_v_bytes: SectionSpan::default(),
        mtp_k_bytes: SectionSpan::default(),
        mtp_v_bytes: SectionSpan::default(),
        mtp_last_hc_bytes: SectionSpan::default(),
        ssm_bytes: SectionSpan::default(),
        conv_bytes: SectionSpan::default(),
        ple_conv_bytes: SectionSpan::default(),
        prompt_tokens_bytes: SectionSpan::default(),
        payload_checksum_fnv1a64: 0x5678,
        payload_checksum_crc32c: None,
        qsa_pooled_k_bytes: SectionSpan::default(),
        qsa_valid_len,
    };

    let lcp_no_qsa = make_hdr(LCP_RADIX_TOOL_ID, 0);
    let lcp_with_qsa = make_hdr(LCP_RADIX_TOOL_ID, 16_384);
    let static_no_qsa = make_hdr("auto_static_system", 0);
    assert!(should_restore_radix_snapshot(32_768, &lcp_no_qsa));
    assert!(!should_restore_radix_snapshot(32_769, &lcp_no_qsa));
    assert!(!should_restore_radix_snapshot(533_000, &lcp_no_qsa));
    assert!(should_restore_radix_snapshot(533_000, &lcp_with_qsa));
    assert!(should_restore_radix_snapshot(533_000, &static_no_qsa));

    let decode_src = include_str!("../decode_single.rs");
    let prefill_src = include_str!("../prefill.rs");
    assert!(decode_src.contains("should_restore_radix_snapshot(prompt_len, st.header())"));
    assert!(prefill_src.contains("should_restore_radix_snapshot(prompt_len, st.header())"));
    assert!(prefill_src.contains("should_restore_radix_snapshot(tokens.len(), st.header())"));
}

#[test]
fn cancelled_prefill_scrub_wipes_private_bytes_only_where_mapped() {
    let pages = [4, 5, 6, 9, 10, 2];
    let runs = coalesce_page_runs(&pages);
    for width in [1usize, 4, 32] {
        for mapped in 0..=12 * width {
            let mut storage = vec![0x5a_u8; 13 * width];
            for &(first, count) in &runs {
                if let Some(bytes) = mapped_scrub_range(mapped, first as usize, count as usize, width) {
                    assert!(!bytes.is_empty());
                    assert!(bytes.end <= mapped);
                    storage[bytes].fill(0);
                }
            }
            for (offset, byte) in storage.iter().enumerate() {
                let private = pages.contains(&((offset / width) as u32));
                let sensitive = private && offset < mapped;
                assert_eq!(*byte, if sensitive { 0 } else { 0x5a });
            }
        }
    }
}

fn private_scrub_test_layers(pages: usize) -> [[(u64, usize); 4]; 10] {
    std::array::from_fn(|l| {
        std::array::from_fn(|i| {
            let ptr = (4 * l + i + 1) as u64 * (1 << 25);
            (ptr, pages * [8192, 8192, 128, 128][i])
        })
    })
}

#[test]
fn private_scrub_tiles_preserve_sparse_page_ids_and_cover_all_layers() {
    let layers = private_scrub_test_layers(1026);
    for (pages, launches) in [(1, 1), (256, 1), (257, 2), (513, 3)] {
        let ids = (0..pages).rev().map(|p| 2 * p + 1).collect::<Vec<u32>>();
        let mut submitted = Vec::new();
        let mut calls = 0;
        let fused = scrub_private_page_tiles(&ids, layers.into_iter(), |plan, count| {
            assert_eq!(std::mem::size_of_val(plan), 1344);
            assert_eq!(plan.layers, layers.map(|buffers| buffers.map(|(ptr, _)| ptr)));
            assert!((1..=256).contains(&count));
            submitted.extend_from_slice(&plan.pages[..count as usize]);
            calls += 1;
            Ok(())
        }).unwrap();
        assert!(fused);
        assert_eq!(calls, launches);
        assert_eq!(submitted, ids);
    }
}

#[test]
fn private_scrub_tiles_reject_every_partial_mapping_before_the_first_launch() {
    let full = private_scrub_test_layers(514);
    let ids = (0..257).map(|p| 2 * p + 1).collect::<Vec<u32>>();
    let never_launch = |_: &mut PrivateScrubPages, _: u32| panic!("unsafe page scrub");
    for layer in 0..10 {
        for region in 0..4 {
            let (ptr, bytes) = full[layer][region];
            for bad in [(ptr, bytes - 1), (0, bytes), (ptr + 1, bytes), (u64::MAX - 15, bytes)] {
                let mut partial = full;
                partial[layer][region] = bad;
                assert!(!scrub_private_page_tiles(&ids, partial.into_iter(), never_launch).unwrap());
            }
        }
    }
    let mut extra = full.to_vec();
    extra.push(full[0]);
    assert!(!scrub_private_page_tiles(&ids, extra.into_iter(), never_launch).unwrap());
    assert!(!scrub_private_page_tiles(&ids, full.into_iter().take(9), never_launch).unwrap());
    assert!(!scrub_private_page_tiles(&[u32::MAX], full.into_iter(), never_launch).unwrap());
    assert!(!scrub_private_page_tiles(&[], full.into_iter(), never_launch).unwrap());
}

#[test]
fn private_scrub_tiles_report_a_failed_launch_for_full_range_fallback() {
    let layers = private_scrub_test_layers(768);
    let pages: Vec<_> = (0..768u32).collect();
    let mut calls = 0;
    let result = scrub_private_page_tiles(&pages, layers.into_iter(), |_, _| {
        calls += 1;
        anyhow::ensure!(calls != 2, "second tile failed");
        Ok(())
    });
    assert_eq!(calls, 2);
    assert_eq!(result.unwrap_err().to_string(), "second tile failed");
}

#[test]
fn cancelled_prefill_scrub_covers_partial_recurrent_and_draft_allocations() {
    for stride in [
        CONCURRENT_SLOT_STATE_BYTES,
        CONCURRENT_GDN_LAYERS * CONCURRENT_SSM_LAYER_BYTES,
        CONCURRENT_SPEC_RING_BYTES,
    ] {
        let bytes = 8 * stride;
        assert_eq!(mapped_scrub_range(bytes, 8, 1, stride), None);
        assert_eq!(mapped_scrub_range(bytes + 13, 8, 1, stride), Some(bytes..bytes + 13));
        assert_eq!(mapped_scrub_range(bytes, 7, 1, stride), Some(7 * stride..bytes));
        assert_eq!(mapped_scrub_range(bytes, 7, 0, stride), None);
        assert_eq!(mapped_scrub_range(bytes, usize::MAX, 1, stride), None);
        assert_eq!(mapped_scrub_range(bytes, 7, usize::MAX, stride), Some(7 * stride..bytes));
    }
}

#[test]
fn cancelled_prefill_recycled_pages_are_scrubbed_by_physical_range() {
    use qwen4_cache::paged_slot_pool::{KV_PAGE_TOKENS, SlotPriority::Interactive};
    let mut sched = wave2c_scheduler(4, 69_632);
    for prompt in [51_728usize, 1_048_576] {
        let pages = prompt.div_ceil(KV_PAGE_TOKENS);
        for job in 1..=4 {
            let slot = sched.admit(job, Interactive, prompt, 64).unwrap();
            let table = &sched.slot_state(slot).unwrap().page_table;
            let contents = table.clone();
            let runs = private_scrub_page_runs(table);
            assert_eq!(runs.len(), 1, "{pages} recycled pages on round {job}");
            assert_eq!(runs[0], (0, pages as u32));
            assert_eq!(table, &contents);
            sched.release(slot).unwrap();
        }
    }
    let pages = [19, 17, 15, 14, 18, 1, 0, 4, 3];
    let runs = private_scrub_page_runs(&pages);
    assert_eq!(runs, [(0, 2), (3, 2), (14, 2), (17, 3)]);
    let mut memory = [0x7a_u8; 21];
    for (start, len) in runs {
        memory[start as usize..(start + len) as usize].fill(0);
    }
    for (i, value) in memory.into_iter().enumerate() {
        assert_eq!(value, if pages.contains(&(i as u32)) { 0 } else { 0x7a });
    }
}
