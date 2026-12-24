use std::fs;
use std::path::PathBuf;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

use qwen4_weights::flat_image::{FlatLoadMode, ShardUploadPlan};

struct TestFile(PathBuf);

impl TestFile {
    fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "perence-upload-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, bytes).unwrap();
        Self(path)
    }
}

impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn file_fragments_arrive_once_at_exact_table_offsets_even_at_unaligned_eof() {
    let bytes: Vec<_> = (0..(9 * 1024 * 1024 + 77))
        .map(|x| (x % 251) as u8)
        .collect();
    let a = TestFile::new(&bytes);
    let b = TestFile::new(b"abcdefghi");
    let spans = [
        (a.0.clone(), 4095, bytes.len() - 4095),
        (b.0.clone(), 1, 8),
        (a.0.clone(), 127, 8197),
    ];
    let expected = [&bytes[4095..], b"bcdefghi", &bytes[127..8324]].concat();
    for mode in [FlatLoadMode::Direct, FlatLoadMode::Warm, FlatLoadMode::Auto] {
        let plan = ShardUploadPlan::open(&spans, mode).unwrap();
        assert_eq!(
            plan.shard_offsets(),
            [0, bytes.len() - 4095, bytes.len() - 4087]
        );
        assert_eq!(plan.data_bytes(), expected.len());
        let mut staging = vec![0xa5; plan.staging_bytes() + 2];
        let output = Mutex::new(Vec::new());
        plan.stream(&mut staging[1..], |worker, offset, slice| {
            assert!(worker < plan.workers());
            assert!(!slice.is_empty());
            output.lock().unwrap().push((offset, slice.to_vec()));
            Ok(())
        })
        .unwrap();
        let mut chunks = output.into_inner().unwrap();
        chunks.sort_unstable_by_key(|(offset, _)| *offset);
        let mut cursor = 0;
        for (offset, data) in chunks {
            assert_eq!(offset, cursor);
            cursor += data.len();
            assert_eq!(data, &expected[offset..cursor]);
        }
        assert_eq!(cursor, expected.len());
        assert_eq!(staging[0], 0xa5);
        assert_eq!(staging[plan.staging_bytes() + 1], 0xa5);
    }
}

#[test]
fn upload_budget_stays_bounded_for_128_large_shards() {
    let path = TestFile::new(&[]);
    let len = 160_003_584;
    fs::File::options()
        .write(true)
        .open(&path.0)
        .unwrap()
        .set_len(len as u64)
        .unwrap();
    let spans = vec![(path.0.clone(), 0, len); 128];
    for mode in [FlatLoadMode::Direct, FlatLoadMode::Warm] {
        let plan = ShardUploadPlan::open(&spans, mode).unwrap();
        assert_eq!(plan.data_bytes(), 20_480_458_752);
        assert!((1..=16).contains(&plan.workers()));
        assert!(plan.staging_bytes() <= 129 * 1024 * 1024);
        if mode == FlatLoadMode::Warm {
            assert!(plan.staging_bytes() <= 32 * 1024 * 1024);
        }
    }
}

#[test]
fn empty_malformed_or_truncated_table_never_reaches_upload() {
    let file = TestFile::new(&[7; 128]);
    for spans in [
        vec![],
        vec![(file.0.clone(), 0, 0)],
        vec![(file.0.clone(), 5, 124)],
        vec![(file.0.clone(), u64::MAX, 5)],
        vec![(file.0.clone(), 1, usize::MAX)],
    ] {
        assert!(ShardUploadPlan::open(&spans, FlatLoadMode::Auto).is_err());
    }
    let plan = ShardUploadPlan::open(&[(file.0.clone(), 4, 124)], FlatLoadMode::Warm).unwrap();
    let mut staging = vec![0; plan.staging_bytes()];
    assert!(plan.stream(&mut staging[1..], |_, _, _| panic!()).is_err());
    fs::write(&file.0, [9; 120]).unwrap();
    assert!(plan.stream(&mut staging, |_, _, _| panic!()).is_err());
}

#[test]
fn upload_failure_cancels_readers_and_does_not_recycle_running_buffers() {
    let file = TestFile::new(&[1; 4096]);
    let spans = vec![(file.0.clone(), 0, 4096); 4096];
    let plan = ShardUploadPlan::open(&spans, FlatLoadMode::Warm).unwrap();
    let mut staging = vec![0; plan.staging_bytes()];
    let calls = AtomicUsize::new(0);
    let err = plan
        .stream(&mut staging, |_, _, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            anyhow::bail!("injected upload failure")
        })
        .unwrap_err();
    assert!(err.to_string().contains("injected upload failure"));
    assert!((1..=plan.workers()).contains(&calls.load(Ordering::Relaxed)));
    plan.stream(&mut staging, |_, _, bytes| {
        assert_eq!(bytes, [1; 4096]);
        Ok(())
    })
    .unwrap();
}

fn legacy_image() -> Vec<u8> {
    let hdr = br#"{"version":1,"precision":"nvfp4-dense","data_offset":2097152,"data_len":4096,"checksum_fnv1a64":3290672546510239448,"tensors":[{"name":"projection.weight","offset":0,"len":1024,"shape":[1,2048],"dtype":"Nvfp4Packed","tensor_scale":0.75},{"name":"projection.scale","offset":1024,"len":128,"shape":[1,128],"dtype":"Fp8E4M3","tensor_scale":1.0}]}"#;
    let mut bytes = b"Q4BIN001".to_vec();
    bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    bytes.extend_from_slice(hdr);
    bytes.resize(2_097_152, 0);
    bytes.extend((0..4096).map(|i| (i % 251) as u8));
    bytes
}

#[test]
fn original_q4bin_v1_streams_with_its_original_sample_checksum_and_scale() {
    use qwen4_weights::{
        FlatStreamOptions, MmapHugeAnon, read_flat_image_header, stream_flat_payload_pipelined,
    };
    let raw = legacy_image();
    let file = TestFile::new(&raw);
    let header = read_flat_image_header(&file.0).unwrap();
    assert_eq!(header.tensors[0].tensor_scale, 0.75);
    for mode in [FlatLoadMode::Direct, FlatLoadMode::Warm, FlatLoadMode::Auto] {
        let mut got = Vec::new();
        let stats = stream_flat_payload_pipelined(
            &file.0,
            &header,
            FlatStreamOptions::for_mode(mode, true),
            MmapHugeAnon::new,
            |off, data| {
                assert_eq!(off, got.len());
                got.extend_from_slice(data);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(stats.bytes_loaded, 4096);
        assert_eq!(got, raw[2_097_152..]);
    }
}

#[test]
fn invalid_image_offsets_are_rejected_before_any_device_allocation() {
    use qwen4_weights::read_flat_image_header;
    let mut raw = legacy_image();
    let mark = br#""offset":1024"#;
    let p = raw
        .windows(mark.len())
        .position(|chunk| chunk == mark)
        .unwrap();
    raw[p..p + mark.len()].copy_from_slice(br#""offset":4095"#);
    let file = TestFile::new(&raw);
    assert!(read_flat_image_header(&file.0).is_err());
    raw[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    fs::write(&file.0, raw).unwrap();
    assert!(read_flat_image_header(&file.0).is_err());
}

#[test]
fn in_place_pack_is_atomic_and_byte_identical_to_the_original_q4bin_v1() {
    use qwen4_weights::{flat_image::FlatPackBuffer, read_flat_image_header};
    use std::os::unix::fs::MetadataExt;
    let bytes = legacy_image();
    let original = TestFile::new(&bytes);
    let header = read_flat_image_header(&original.0).unwrap();
    for mapped in [false, true] {
        let target = TestFile::new(b"previous image");
        let mut stage = if mapped {
            FlatPackBuffer::mapped(4096, &target.0, None)
        } else {
            FlatPackBuffer::anonymous(4096, Some(&target.0))
        }
        .unwrap();
        let payload = stage.payload_mut();
        assert_eq!(payload, [0; 4096]);
        payload.copy_from_slice(&bytes[2_097_152..]);
        let ptr = payload.as_ptr();
        assert_eq!(fs::read(&target.0).unwrap(), b"previous image");
        let read_only = stage.publish(&header).unwrap();
        assert_eq!(read_only.as_ref().as_ptr(), ptr);
        assert_eq!(read_only.as_ref(), &bytes[2_097_152..]);
        assert_eq!(fs::read(&target.0).unwrap(), bytes);
        assert_eq!(fs::metadata(&target.0).unwrap().mode() & 0o077, 0);
    }
    let mut ram = FlatPackBuffer::anonymous(4096, None).unwrap();
    ram.payload_mut().copy_from_slice(&bytes[2_097_152..]);
    assert_eq!(ram.publish(&header).unwrap().as_ref(), &bytes[2_097_152..]);
}

#[test]
fn failed_or_dropped_pack_keeps_previous_image_and_releases_private_temp_file() {
    use qwen4_weights::{flat_image::FlatPackBuffer, read_flat_image_header};
    let bytes = legacy_image();
    let original = TestFile::new(&bytes);
    let header = read_flat_image_header(&original.0).unwrap();
    let dir = std::env::temp_dir().join(format!("perence-pack-abort-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("model.q4bin");
    fs::write(&path, b"old image").unwrap();
    assert!(FlatPackBuffer::mapped(usize::MAX, &path, None).is_err());
    assert!(FlatPackBuffer::mapped(0, &path, None).is_err());
    {
        let _pending = FlatPackBuffer::mapped(4096, &path, None).unwrap();
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
    }
    for (len, invalid) in [(4096, true), (8192, false), (4096, false)] {
        let mut corrupt = header.clone();
        let mut stage = FlatPackBuffer::mapped(len, &path, None).unwrap();
        if invalid {
            stage.payload_mut()[..4096].copy_from_slice(&bytes[2_097_152..]);
            corrupt.tensors[1].len = u64::MAX;
        }
        assert!(stage.publish(&corrupt).is_err());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        assert_eq!(fs::read(&path).unwrap(), b"old image");
    }
    fs::remove_file(&path).unwrap();
    fs::remove_dir(&dir).unwrap();
}

#[test]
fn existing_capture_buffer_splits_large_uploads_into_eight_wide_slots() {
    let file = TestFile::new(&[]);
    let len = 160_003_584;
    fs::File::options()
        .write(true)
        .open(&file.0)
        .unwrap()
        .set_len(len as u64 + 11)
        .unwrap();
    let spans = vec![(file.0.clone(), 11, len); 128];
    for (workers, offset) in [(4, 0), (8, 11)] {
        let descriptors = vec![(file.0.clone(), offset, len); 128];
        let available = workers * 16 * 1024 * 1024;
        for mode in [FlatLoadMode::Warm, FlatLoadMode::Direct] {
            let plan =
                ShardUploadPlan::open_reusing(&descriptors, mode, available, workers).unwrap();
            assert_eq!(plan.workers(), workers);
            assert_eq!(plan.staging_bytes(), available);
            assert_eq!(plan.data_bytes(), len * 128);
            assert_eq!(plan.shard_offsets()[127], len * 127);
        }
    }
    for available in [0, 7, 9_999, usize::MAX] {
        let small =
            ShardUploadPlan::open_reusing(&spans[..1], FlatLoadMode::Warm, available, 8).unwrap();
        assert!(small.staging_bytes() <= 32 * 1024 * 1024);
    }
}

#[test]
fn narrow_and_wide_slots_preserve_unaligned_boundaries_without_carrying_tail_bytes() {
    for (capacity, start, len) in [
        (128 << 20, 13, 17 * 1024 * 1024 + 118),
        (64 << 20, 27, 8 * 1024 * 1024 + 17),
    ] {
        let bytes: Vec<_> = (0..len + start)
            .map(|i| ((i * 7 + 5) % 251) as u8)
            .collect();
        let file = TestFile::new(&bytes);
        let spans = vec![(file.0.clone(), start as u64, len); 8];
        let mut storage = vec![0xa5; capacity + 2];
        for mode in [FlatLoadMode::Warm, FlatLoadMode::Direct] {
            let plan = ShardUploadPlan::open_reusing(&spans, mode, capacity, 8).unwrap();
            assert_eq!(plan.workers(), 8);
            assert_eq!(plan.staging_bytes(), capacity);
            let chunks = Mutex::new(std::collections::BTreeMap::new());
            plan.stream(&mut storage[1..], |slot, off, data| {
                assert!(slot < 8);
                let index = start + off % len;
                assert_eq!(data, &bytes[index..index + data.len()]);
                assert!(chunks.lock().unwrap().insert(off, data.len()).is_none());
                Ok(())
            })
            .unwrap();
            let delivered = chunks.into_inner().unwrap();
            assert_eq!(delivered.len(), 16);
            let mut end = 0;
            for (off, size) in delivered {
                assert_eq!(off, end);
                end += size;
            }
            assert_eq!(end, 8 * len);
            assert_eq!(end, plan.data_bytes());
            assert_eq!(storage[0], 0xa5);
            assert_eq!(storage[capacity + 1], 0xa5);
        }
    }
}

#[test]
fn failed_upload_clears_all_slots_before_a_new_table_can_reuse_them() {
    let bytes = vec![0x86; 32 * 1024 + 7];
    let file = TestFile::new(&bytes);
    let spans = vec![(file.0.clone(), 7, bytes.len() - 7); 128];
    let plan = ShardUploadPlan::open(&spans, FlatLoadMode::Warm).unwrap();
    let size = plan.staging_bytes();
    for failure in 0..3 {
        let mut memory = vec![0x63; size + 2];
        fs::write(&file.0, &bytes).unwrap();
        if failure == 2 {
            fs::write(&file.0, &bytes[..1024]).unwrap();
        }
        let result = plan.stream(&mut memory[1..], |_, _, data| {
            assert!(data.iter().all(|b| *b == 0x86));
            if failure == 1 {
                panic!("injected consumer panic");
            }
            anyhow::bail!("injected partial transfer")
        });
        assert!(result.is_err());
        assert!(memory[1..=size].iter().all(|b| *b == 0));
        assert_eq!(memory[0], 0x63);
        assert_eq!(memory[size + 1], 0x63);
        fs::write(&file.0, vec![0x97; bytes.len()]).unwrap();
        let copied = AtomicUsize::new(0);
        plan.stream(&mut memory[1..], |_, _, data| {
            assert!(data.iter().all(|b| *b == 0x97));
            copied.fetch_add(data.len(), Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
        assert_eq!(copied.load(Ordering::Relaxed), plan.data_bytes());
    }
}

#[test]
fn replacing_a_temporary_file_cannot_publish_or_remove_an_unrelated_image() {
    use qwen4_weights::{flat_image::FlatPackBuffer, read_flat_image_header};
    use std::os::unix::fs::PermissionsExt;
    let bytes = legacy_image();
    let original = TestFile::new(&bytes);
    let header = read_flat_image_header(&original.0).unwrap();
    let dir = std::env::temp_dir().join(format!("perence-pack-private-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("active.q4bin");
    fs::write(&path, b"old image").unwrap();
    let mut stage = FlatPackBuffer::mapped(4096, &path, None).unwrap();
    stage.payload_mut().copy_from_slice(&bytes[2_097_152..]);
    let temp = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p != &path)
        .unwrap();
    assert_eq!(fs::metadata(&temp).unwrap().permissions().mode() & 0o077, 0);
    fs::remove_file(&temp).unwrap();
    fs::write(&temp, b"separate writer").unwrap();
    assert!(stage.publish(&header).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"old image");
    assert_eq!(fs::read(&temp).unwrap(), b"separate writer");
    fs::remove_file(temp).unwrap();
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[test]
fn a_failed_staging_fence_aborts_before_the_next_read_or_callback_on_both_pipelines() {
    use qwen4_weights::flat_image::FlatReadBuffer;
    use qwen4_weights::{
        FlatDType, FlatImageLayout, FlatStreamOptions, WeightsError, stream_flat_payload_pipelined,
    };
    use std::sync::Arc;
    struct Buffer {
        storage: Vec<u8>,
        accesses: usize,
        fail_at: usize,
        released: Arc<AtomicUsize>,
    }
    impl FlatReadBuffer for Buffer {
        fn try_flat_buffer(&mut self) -> Result<&mut [u8], WeightsError> {
            self.accesses += 1;
            if self.accesses == self.fail_at {
                return Err(WeightsError::InvalidFlatImage("copy fence failed".into()));
            }
            Ok(&mut self.storage)
        }
    }
    impl Drop for Buffer {
        fn drop(&mut self) {
            self.released.fetch_add(1, Ordering::AcqRel);
        }
    }
    let data = vec![123; 1 << 20];
    let mut layout = FlatImageLayout::new();
    layout.reserve("a", data.len(), vec![data.len()], FlatDType::U8, 1.0);
    let header = layout
        .build_header_for_payload("nvfp4-dense", &data)
        .unwrap();
    let mut image = vec![0; header.data_offset as usize];
    image.extend(&data);
    let file = TestFile::new(&image);
    for sequential_read in [false, true] {
        for fail_at in 1..=4 {
            let options = FlatStreamOptions {
                sequential_read,
                threads: 1,
                parallel_readers: 1,
                chunk_bytes: 4096,
                ..FlatStreamOptions::default()
            };
            let released = Arc::new(AtomicUsize::new(0));
            let mut allocated = 0;
            let mut delivered = 0;
            let err = stream_flat_payload_pipelined(
                &file.0,
                &header,
                options,
                |bytes| {
                    allocated += 1;
                    Ok(Buffer {
                        storage: vec![0; bytes],
                        fail_at,
                        accesses: 0,
                        released: Arc::clone(&released),
                    })
                },
                |_, chunk| {
                    delivered += 1;
                    assert!(chunk.iter().all(|b| *b == 123));
                    Ok(())
                },
            )
            .unwrap_err();
            assert!(err.to_string().contains("copy fence failed"), "{err}");
            assert_eq!(allocated, released.load(Ordering::Acquire));
            assert!(delivered <= allocated);
            if fail_at < 4 {
                assert_eq!(delivered, 0);
            } else {
                assert!(delivered > 0);
            }
        }
    }
}

#[test]
fn newly_packed_weights_upload_from_the_published_mapping_with_an_exact_last_chunk() {
    use qwen4_weights::flat_image::stream_packed_payload;
    let raw = legacy_image();
    let file = TestFile::new(&raw);
    let header = qwen4_weights::read_flat_image_header(&file.0).unwrap();
    let target = TestFile::new(b"old image");
    let mut stage =
        qwen4_weights::flat_image::FlatPackBuffer::mapped(4096, &target.0, None).unwrap();
    stage.payload_mut().copy_from_slice(&raw[2_097_152..]);
    let published = stage.publish(&header).unwrap();
    let other = TestFile::new(b"replacement");
    fs::rename(&other.0, &target.0).unwrap();
    for workers in [1, 3, 8] {
        let stride = 371;
        let mut staging = vec![0u8; workers * stride];
        let start = staging.as_ptr() as usize;
        let mut observed = [0u8; 4096];
        let received = Mutex::new(Vec::new());
        stream_packed_payload(
            published.as_ref(),
            &mut staging,
            workers,
            |worker, off, bytes| {
                assert!(worker < workers);
                assert_eq!(bytes.as_ptr() as usize - start, worker * stride);
                received.lock().unwrap().push((off, bytes.to_vec()));
                Ok(())
            },
        )
        .unwrap();
        let mut chunks = received.into_inner().unwrap();
        chunks.sort_by_key(|(off, _)| *off);
        let mut end = 0;
        for (off, chunk) in chunks {
            assert_eq!(off, end);
            end += chunk.len();
            observed[off..end].copy_from_slice(&chunk);
        }
        assert_eq!(end, 4096);
        assert_eq!(observed, raw[2_097_152..]);
    }
}

#[test]
fn invalid_source_uploads_never_call_the_device_and_failed_workers_clear_staging() {
    use qwen4_weights::flat_image::stream_packed_payload;
    for (size, workers) in [(0, 1), (512, 0), (512, 3), (64, 65)] {
        let mut staging = vec![0x88; size];
        assert!(
            stream_packed_payload(&[1; 16], &mut staging, workers, |_, _, _| {
                panic!("invalid shape reached upload")
            })
            .is_err()
        );
    }
    let mut staging = [0x66; 1024];
    let error = stream_packed_payload(&[0xff; 8192], &mut staging, 8, |_, off, _| {
        if off == 256 {
            anyhow::bail!("destination unavailable");
        }
        Ok(())
    })
    .unwrap_err();
    assert_eq!(error.to_string(), "destination unavailable");
    assert_eq!(staging, [0; 1024]);
}

#[test]
fn partial_device_failure_waits_for_the_other_lane_and_preserves_the_published_cache() {
    use qwen4_weights::flat_image::{FlatPackBuffer, stream_packed_payload};
    let raw = legacy_image();
    let file = TestFile::new(&raw);
    let header = qwen4_weights::read_flat_image_header(&file.0).unwrap();
    let target = TestFile::new(b"old image");
    let mut stage = FlatPackBuffer::mapped(4096, &target.0, Some(0)).unwrap();
    stage.payload_mut().copy_from_slice(&raw[2_097_152..]);
    let published = stage.publish(&header).unwrap();
    let barrier = std::sync::Barrier::new(2);
    let finished = AtomicUsize::new(0);
    let mut slots = [0x7f; 4096];
    let result = stream_packed_payload(published.as_ref(), &mut slots, 2, |_, off, bytes| {
        barrier.wait();
        if off == 0 {
            anyhow::bail!("DMA completion failed")
        }
        assert_eq!(bytes, &raw[2_097_152 + off..]);
        finished.fetch_add(1, Ordering::Relaxed);
        Ok(())
    });
    assert_eq!(result.unwrap_err().to_string(), "DMA completion failed");
    assert_eq!(finished.load(Ordering::Relaxed), 1);
    assert_eq!(slots, [0; 4096]);
    assert_eq!(published.as_ref(), &raw[2_097_152..]);
    assert_eq!(fs::read(&target.0).unwrap(), raw);
}

#[test]
fn packing_reads_original_tensor_descriptors_without_touching_other_shards_or_guards() {
    use qwen4_core::DType;
    use qwen4_weights::{LoadFilter, SafetensorsIndex, write_safetensors_file};
    let dir = std::env::temp_dir().join(format!("perence-expert-read-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let make = |file: &std::path::Path, tensor: &str, bytes: &[u8]| {
        write_safetensors_file(file, &[(tensor, DType::U8, &[bytes.len()], bytes)]).unwrap();
    };
    let one = dir.join("first.safetensors");
    let two = dir.join("second.safetensors");
    let name = "model.language_model.layers.7.mlp.experts.11.gate_proj.weight";
    let raw: Vec<_> = (0..(512 * 1024)).map(|i| (i % 251) as u8).collect();
    make(&one, "visual.ignored", &[1; 8192]);
    write_safetensors_file(
        &two,
        &[
            ("scale", DType::U8, &[3], &[17, 21, 24]),
            (name, DType::U8, &[512, 1024], &raw),
        ],
    )
    .unwrap();
    let mmap = SafetensorsIndex::open_dir(&dir, LoadFilter::default()).unwrap();
    let direct = SafetensorsIndex::open_for_packing(&dir, LoadFilter::default()).unwrap();
    assert_eq!(mmap.report(), direct.report());
    let replacement = dir.join("replacement");
    make(&replacement, name, &vec![0; raw.len()]);
    fs::rename(&replacement, &two).unwrap();
    let mut scratch = Vec::new();
    let slot = direct
        .packing_bytes(name, &mut scratch, raw.len() - 1)
        .unwrap();
    assert_eq!(slot.as_ptr(), direct.tensor_bytes(name).unwrap().as_ptr());
    assert_eq!(scratch.capacity(), 0);
    let slot = mmap.packing_bytes(name, &mut scratch, raw.len()).unwrap();
    assert_eq!(slot.as_ptr(), mmap.tensor_bytes(name).unwrap().as_ptr());
    assert_eq!(scratch.capacity(), 0);
    let slot = direct.packing_bytes(name, &mut scratch, raw.len()).unwrap();
    assert_eq!(slot, raw);
    let ptr = slot.as_ptr();
    assert_eq!(ptr, scratch.as_ptr());
    assert_eq!(scratch.len(), raw.len());
    let small = direct
        .packing_bytes("scale", &mut scratch, raw.len())
        .unwrap();
    assert_eq!(small, [17, 21, 24]);
    assert_eq!(small.as_ptr(), ptr);
    let slot = direct.packing_bytes(name, &mut scratch, raw.len()).unwrap();
    assert_eq!(slot.as_ptr(), ptr);
    assert_eq!(slot, raw);
    let workers = [&mmap, &direct];
    std::thread::scope(|scope| {
        for index in workers.into_iter().cycle().take(6) {
            let raw = &raw;
            scope.spawn(move || {
                let mut dst = vec![0xaa; raw.len() + 2];
                assert!(index.read_tensor_into(name, &mut dst).is_err());
                assert!(
                    index
                        .read_tensor_into(name, &mut dst[1..raw.len()])
                        .is_err()
                );
                assert!(index.read_tensor_into("visual.ignored", &mut dst).is_err());
                assert!(dst.iter().all(|b| *b == 0xaa));
                index
                    .read_tensor_into(name, &mut dst[1..=raw.len()])
                    .unwrap();
                assert_eq!(&dst[1..=raw.len()], raw);
                assert_eq!(dst[0], 0xaa);
                assert_eq!(dst[raw.len() + 1], 0xaa);
                let mut small = [0; 3];
                index.read_tensor_into("scale", &mut small).unwrap();
                assert_eq!(small, [17, 21, 24]);
            });
        }
    });
    fs::remove_file(&one).unwrap();
    fs::remove_file(&two).unwrap();
    fs::remove_dir(&dir).unwrap();
}

#[test]
fn four_wide_readers_keep_offset_alignment_and_exact_snapshot_capacity() {
    let len = (32 << 20) + 17;
    let start = 13;
    let bytes: Vec<_> = (0..start + len)
        .map(|i| ((i * 5 + 3) % 251) as u8)
        .collect();
    let file = TestFile::new(&bytes);
    let spans = vec![(file.0.clone(), start as u64, len); 4];
    let capacity = 128 << 20;
    let mut staging = vec![0xac; capacity + 2];
    for mode in [FlatLoadMode::Warm, FlatLoadMode::Direct] {
        let plan = ShardUploadPlan::open_reusing(&spans, mode, capacity, 4).unwrap();
        assert_eq!(plan.workers(), 4);
        assert_eq!(plan.staging_bytes(), capacity);
        let count = AtomicUsize::new(0);
        plan.stream(&mut staging[1..], |worker, off, chunk| {
            assert!(worker < 4);
            let first = start + off % len;
            assert_eq!(chunk, &bytes[first..first + chunk.len()]);
            count.fetch_add(chunk.len(), Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
        assert_eq!(count.load(Ordering::Relaxed), len * 4);
        assert_eq!((staging[0], staging[capacity + 1]), (0xac, 0xac));
    }
}

#[test]
fn cache_publication_never_exposes_partial_or_interleaved_writer_bytes() {
    use qwen4_weights::flat_image::write_weight_cache_atomic;
    use std::sync::Barrier;

    let marker = TestFile::new(&[]);
    let dir = marker.0.with_extension("cache");
    fs::create_dir(&dir).unwrap();
    let dst = dir.join("image");
    fs::write(&dst, b"prior").unwrap();
    let failed = write_weight_cache_atomic(&dst, |w| {
        w.write_all(&[5; 9000])?;
        assert_eq!(fs::read(&dst)?, b"prior");
        Err(std::io::Error::other("injected error"))
    });
    assert!(failed.is_err());
    assert_eq!(fs::read(&dst).unwrap(), b"prior");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    let gate = Barrier::new(4);
    std::thread::scope(|scope| {
        for byte in 1..=4u8 {
            let gate = &gate;
            let dst = &dst;
            scope.spawn(move || {
                gate.wait();
                write_weight_cache_atomic(dst, |w| {
                    w.write_all(&[byte; 9000])?;
                    w.write_all(&[byte; 7000])
                })
                .unwrap();
            });
        }
    });
    let image = fs::read(&dst).unwrap();
    assert_eq!(image.len(), 16000);
    assert!((1..=4).contains(&image[0]));
    assert!(image.iter().all(|b| *b == image[0]));
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    fs::remove_file(dst).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[test]
fn failed_upload_callback_releases_waiting_reader_threads_on_unwind() {
    use qwen4_weights::{
        FlatDType, FlatImageLayout, FlatStreamOptions, stream_flat_payload_pipelined,
    };
    use std::sync::mpsc;
    use std::time::Duration;
    let (done, observed) = mpsc::channel();
    let loader = std::thread::spawn(move || {
        let data = vec![7u8; 1 << 20];
        let mut layout = FlatImageLayout::new();
        layout.reserve("weights", data.len(), vec![data.len()], FlatDType::U8, 1.);
        let header = layout
            .build_header_for_payload("nvfp4-dense", &data)
            .unwrap();
        let file = TestFile::new(&[vec![0; header.data_offset as usize], data].concat());
        for sequential_read in [false, true] {
            let options = FlatStreamOptions {
                sequential_read,
                threads: 1,
                parallel_readers: 1,
                chunk_bytes: 4096,
                ..FlatStreamOptions::default()
            };
            let failed = std::panic::catch_unwind(|| {
                stream_flat_payload_pipelined(
                    &file.0,
                    &header,
                    options,
                    |n| Ok(vec![0; n]),
                    |_, _| panic!("injected callback panic"),
                )
            });
            let panic = failed.unwrap_err();
            assert_eq!(
                panic.downcast_ref::<&str>().copied(),
                Some("injected callback panic")
            );
        }
        done.send(()).unwrap();
    });
    observed.recv_timeout(Duration::from_secs(4)).unwrap();
    loader.join().unwrap();
}

#[test]
fn tensor_directory_rejects_duplicate_descriptors_before_any_reads_and_skips_metadata() {
    use qwen4_weights::{LoadFilter, SafetensorsIndex};
    let dir = std::env::temp_dir().join(format!("perence-header-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("header.safetensors");
    let tensor = r#""weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}"#;
    let metadata = r#""__metadata__":{"dtype":"opaque","shape":"untouched","extra":[1,2]}"#;
    let open = |header: String| {
        fs::write(
            &path,
            [
                &(header.len() as u64).to_le_bytes()[..],
                header.as_bytes(),
                &[3, 5, 7, 9],
            ]
            .concat(),
        )
        .unwrap();
        SafetensorsIndex::open_for_packing(&dir, LoadFilter::all())
    };
    let clean = open(format!("{{{tensor},{metadata}}}   ")).unwrap();
    assert_eq!(clean.report().total_tensors_seen, 1);
    assert_eq!(clean.tensor_bytes("weight").unwrap(), [3, 5, 7, 9]);
    drop(clean);
    assert!(open(format!("{{{tensor},{metadata}}}true")).is_err());
    let duplicate = open(format!("{{{tensor},{metadata},{tensor}}}"));
    fs::remove_file(&path).unwrap();
    fs::remove_dir(dir).unwrap();
    assert!(
        duplicate
            .unwrap_err()
            .to_string()
            .contains("duplicate tensor")
    );
}

#[test]
fn owned_upload_survives_cache_replacement_and_releases_on_failure_for_both_backings() {
    use qwen4_weights::flat_image::FlatPackBuffer;
    let raw = legacy_image();
    let file = TestFile::new(&raw);
    let header = qwen4_weights::read_flat_image_header(&file.0).unwrap();
    for mapped in [false, true] {
        for fail in [false, true] {
            let target = TestFile::new(b"old image");
            let mut stage = if mapped {
                FlatPackBuffer::mapped(4096, &target.0, None)
            } else {
                FlatPackBuffer::anonymous(4096, Some(&target.0))
            }
            .unwrap();
            stage.payload_mut().copy_from_slice(&raw[2_097_152..]);
            let published = stage.publish(&header).unwrap();
            let replacement = TestFile::new(b"new image");
            fs::rename(&replacement.0, &target.0).unwrap();
            let mut slots = [0xaa; 113 * 3];
            let bytes = AtomicUsize::new(0);
            let result = published.stream(&mut slots, 3, |_, off, chunk| {
                if fail && off == 113 {
                    anyhow::bail!("upload stopped")
                }
                assert_eq!(chunk, &raw[2_097_152 + off..2_097_152 + off + chunk.len()]);
                bytes.fetch_add(chunk.len(), Ordering::Relaxed);
                Ok(())
            });
            if fail {
                assert_eq!(result.unwrap_err().to_string(), "upload stopped");
                assert_eq!(slots, [0; 113 * 3]);
            } else {
                result.unwrap();
                assert_eq!(bytes.load(Ordering::Relaxed), 4096);
            }
            assert_eq!(fs::read(&target.0).unwrap(), b"new image");
        }
    }
}
