use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use half::bf16;
use qwen4_core::{DType, NVFP4_GROUP_SIZE};
use qwen4_weights::{
    DEFAULT_TRIM_SLICE_BYTES, EngramTable, LoadFilter, MatrixView, NgramHasher, Nvfp4Tensor,
    OS_PAGE_SIZE, SafetensorsIndex, TensorCategory, coalesce_page_runs, e2m1_nibble_to_f32,
    f32_to_e2m1_nibble, f32_to_fp8_e4m3, fp8_e4m3_to_f32, fuse_gate_up_bf16, fuse_matrices_rowwise,
    fuse_nvfp4_rowwise, fuse_qkv_bf16, pages_for_rows, write_safetensors_file,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "qwen4_weights_{prefix}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bf16_to_le_bytes(vals: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn selective_safetensors_skips_visual_and_mtp_and_reports_exact_byte_savings() {
    let dir = TempDir::new("safetensors_multi_shard");

    // Shard 0: visual (should be skipped), self_attn (kept), ple (kept)
    let visual_bytes = vec![0xAAu8; 4096]; // 2048 BF16 elements = 4096 bytes
    let attn_vals: Vec<bf16> = (0..16).map(|i| bf16::from_f32(i as f32 * 0.25)).collect();
    let attn_bytes = bf16_to_le_bytes(&attn_vals); // 32 bytes
    let ple_bytes = vec![0x38u8; 256]; // 256 FP8 bytes

    write_safetensors_file(
        &dir.path().join("model-00001-of-00002.safetensors"),
        &[
            (
                "model.visual.blocks.0.attn.qkv.weight",
                DType::BF16,
                &[64, 32],
                &visual_bytes,
            ),
            (
                "model.layers.3.self_attn.q_proj.weight",
                DType::BF16,
                &[4, 4],
                &attn_bytes,
            ),
            (
                "model.layers.2.ple.ngram_table.weight",
                DType::FP8E4M3,
                &[16, 16],
                &ple_bytes,
            ),
        ],
    )
    .expect("write shard 1");

    // Shard 1: mtp (should be skipped), moe experts (kept), another visual tensor (skipped)
    let mtp_bytes = vec![0xBBu8; 8192]; // 8192 bytes
    let visual_proj_bytes = vec![0xCCu8; 1024]; // 1024 bytes
    let expert_packed = vec![0x21u8; 128]; // 128 U8 bytes (NVFP4 packed payload)
    let expert_scales = vec![0x3Cu8; 16]; // 16 FP8 scale bytes

    write_safetensors_file(
        &dir.path().join("model-00002-of-00002.safetensors"),
        &[
            ("mtp.layers.0.self_attn.q_proj.weight", DType::BF16, &[64, 64], &mtp_bytes),
            ("model.visual.merger.mlp.0.weight", DType::U8, &[1024], &visual_proj_bytes),
            (
                "model.layers.0.mlp.experts.0.gate_proj.weight",
                DType::U8,
                &[16, 8],
                &expert_packed,
            ),
            (
                "model.layers.0.mlp.experts.0.gate_proj.weight_scale",
                DType::FP8E4M3,
                &[16, 1],
                &expert_scales,
            ),
        ],
    )
    .expect("write shard 2");

    let index = SafetensorsIndex::open_dir(dir.path(), LoadFilter::text_only_dflash2())
        .expect("open selective safetensors index");

    assert_eq!(index.shard_paths().len(), 2);

    // Visual and MTP tensors must be skipped.
    assert!(!index.contains("model.visual.blocks.0.attn.qkv.weight"));
    assert!(!index.contains("model.visual.merger.mlp.0.weight"));
    assert!(!index.contains("mtp.layers.0.self_attn.q_proj.weight"));

    // Core attention, PLE, and MoE expert tensors must be present.
    assert!(index.contains("model.layers.3.self_attn.q_proj.weight"));
    assert!(index.contains("model.layers.2.ple.ngram_table.weight"));
    assert!(index.contains("model.layers.0.mlp.experts.0.gate_proj.weight"));
    assert!(index.contains("model.layers.0.mlp.experts.0.gate_proj.weight_scale"));

    // Verify categories.
    assert_eq!(
        index
            .tensor_meta("model.layers.3.self_attn.q_proj.weight")
            .unwrap()
            .category,
        TensorCategory::Attention
    );
    assert_eq!(
        index
            .tensor_meta("model.layers.2.ple.ngram_table.weight")
            .unwrap()
            .category,
        TensorCategory::PleNgram
    );
    assert_eq!(
        index
            .tensor_meta("model.layers.0.mlp.experts.0.gate_proj.weight")
            .unwrap()
            .category,
        TensorCategory::MoeExpert
    );

    // Verify exact byte savings and loaded byte counts.
    let report = index.report();
    assert_eq!(report.total_tensors_seen, 7);
    assert_eq!(report.loaded_tensors, 4);
    assert_eq!(report.skipped_visual_tensors, 2);
    assert_eq!(report.skipped_visual_bytes, 4096 + 1024);
    assert_eq!(report.skipped_mtp_tensors, 1);
    assert_eq!(report.skipped_mtp_bytes, 8192);
    assert_eq!(report.total_skipped_bytes(), 4096 + 1024 + 8192);
    assert_eq!(report.loaded_bytes, 32 + 256 + 128 + 16);

    // Verify zero-copy payload read matches exact written data.
    let decoded_attn = index
        .read_bf16("model.layers.3.self_attn.q_proj.weight")
        .expect("read bf16 tensor");
    assert_eq!(decoded_attn, attn_vals);
    assert_eq!(
        index
            .tensor_bytes("model.layers.0.mlp.experts.0.gate_proj.weight")
            .unwrap(),
        expert_packed.as_slice()
    );

    // Verify LoadFilter::all() loads everything with 0 skipped bytes.
    let full_index = SafetensorsIndex::open_dir(dir.path(), LoadFilter::all())
        .expect("open unfiltered index");
    assert_eq!(full_index.report().loaded_tensors, 7);
    assert_eq!(full_index.report().total_skipped_bytes(), 0);
}

#[test]
fn horizontal_fusion_qkv_and_gate_up_preserves_exact_bf16_values() {
    let cols = 8;
    let q_data: Vec<bf16> = (0..4 * cols).map(|i| bf16::from_f32(1.0 + i as f32 * 0.125)).collect();
    let k_data: Vec<bf16> = (0..2 * cols).map(|i| bf16::from_f32(-2.0 + i as f32 * 0.25)).collect();
    let v_data: Vec<bf16> = (0..2 * cols).map(|i| bf16::from_f32(10.0 + i as f32 * 0.5)).collect();

    let fused_qkv = fuse_qkv_bf16(
        MatrixView::new(&q_data, 4, cols),
        MatrixView::new(&k_data, 2, cols),
        MatrixView::new(&v_data, 2, cols),
    )
    .expect("fuse QKV");

    assert_eq!(fused_qkv.rows, 8);
    assert_eq!(fused_qkv.cols, cols);
    assert_eq!(fused_qkv.row_splits, vec![4, 2, 2]);
    assert_eq!(&fused_qkv.data[..4 * cols], q_data.as_slice());
    assert_eq!(&fused_qkv.data[4 * cols..6 * cols], k_data.as_slice());
    assert_eq!(&fused_qkv.data[6 * cols..8 * cols], v_data.as_slice());

    // Gate + Up fusion for MoE expert
    let gate_data: Vec<bf16> = (0..3 * cols).map(|i| bf16::from_f32(i as f32)).collect();
    let up_data: Vec<bf16> = (0..3 * cols).map(|i| bf16::from_f32(-(i as f32) - 0.5)).collect();

    let fused_gu = fuse_gate_up_bf16(
        MatrixView::new(&gate_data, 3, cols),
        MatrixView::new(&up_data, 3, cols),
    )
    .expect("fuse gate+up");

    assert_eq!(fused_gu.rows, 6);
    assert_eq!(fused_gu.cols, cols);
    assert_eq!(fused_gu.row_splits, vec![3, 3]);
    assert_eq!(&fused_gu.data[..3 * cols], gate_data.as_slice());
    assert_eq!(&fused_gu.data[3 * cols..], up_data.as_slice());

    // Mismatched column dimension must fail cleanly.
    let bad = fuse_matrices_rowwise(&[
        MatrixView::new(&gate_data, 3, cols),
        MatrixView::new(&up_data, 6, 4),
    ]);
    assert!(bad.is_err());
}

#[test]
fn nvfp4_e2m1_and_fp8_e4m3_block16_roundtrip_and_exact_byte_sizing() {
    // Verify exact E2M1 codebook values.
    let expected_pos = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for (code, &val) in expected_pos.iter().enumerate() {
        assert_eq!(e2m1_nibble_to_f32(code as u8), val);
        assert_eq!(f32_to_e2m1_nibble(val), code as u8);
        if val > 0.0 {
            let neg_code = (code as u8) | 0x08;
            assert_eq!(e2m1_nibble_to_f32(neg_code), -val);
            assert_eq!(f32_to_e2m1_nibble(-val), neg_code);
        }
    }

    // Verify exact FP8 E4M3FN encoding/decoding on key values.
    for &v in &[0.0f32, 0.5, 1.0, 1.5, 2.0, 8.0, 64.0, 448.0, -3.5, -448.0] {
        let bits = f32_to_fp8_e4m3(v);
        let decoded = fp8_e4m3_to_f32(bits);
        assert_eq!(decoded, v, "exact E4M3 round-trip failed for {v}");
    }

    // Exact byte sizing: 16 elements -> 8 packed bytes + 1 FP8 scale byte = 9 bytes.
    let single_block: Vec<f32> = vec![
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let packed_one = Nvfp4Tensor::pack_f32(&single_block, 1, NVFP4_GROUP_SIZE)
        .expect("pack 16-element NVFP4 block");
    assert_eq!(packed_one.packed.len(), 8);
    assert_eq!(packed_one.block_scales.len(), 1);
    assert_eq!(packed_one.storage_bytes(), 9);
    assert_eq!(packed_one.storage_bytes(), DType::NVFP4.storage_bytes(16));

    let unpacked_one = packed_one.unpack_f32();
    assert_eq!(unpacked_one.len(), 16);
    for (orig, recon) in single_block.iter().zip(unpacked_one.iter()) {
        assert!(
            (orig - recon).abs() < 1e-4,
            "codebook block mismatch: orig={orig}, recon={recon}"
        );
    }

    // Multi-row matrix with varied dynamic ranges per block-16.
    let rows = 4;
    let cols = 32; // 2 blocks per row -> 8 blocks total
    let mut matrix = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let block_amp = match r {
            0 => 0.25f32,
            1 => 2.0f32,
            2 => 16.0f32,
            _ => 0.0f32, // all-zero row must round-trip to exact zero
        };
        for c in 0..cols {
            let phase = ((c % 16) as f32 - 7.5) / 7.5;
            matrix.push(phase * block_amp);
        }
    }

    let nv = Nvfp4Tensor::pack_f32(&matrix, rows, cols).expect("pack multi-row NVFP4");
    assert_eq!(nv.packed.len(), rows * cols / 2);
    assert_eq!(nv.block_scales.len(), rows * cols / NVFP4_GROUP_SIZE);
    assert_eq!(nv.storage_bytes(), DType::NVFP4.storage_bytes(rows * cols));

    let recon = nv.unpack_f32();
    assert_eq!(recon.len(), matrix.len());
    // Compute relative L2 error across non-zero rows; NVFP4 block-16 should stay well under 15%.
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    for (&a, &b) in matrix.iter().zip(recon.iter()) {
        assert!(b.is_finite());
        sq_err += ((a - b) as f64).powi(2);
        sq_ref += (a as f64).powi(2);
    }
    let rel_l2 = (sq_err / sq_ref).sqrt();
    assert!(rel_l2 < 0.15, "NVFP4 relative L2 error too high: {rel_l2}");
    // All-zero row 3 must remain exact zero.
    assert!(recon[3 * cols..4 * cols].iter().all(|&v| v == 0.0));

    // Also verify NVFP4 horizontal fusion with different tensor scales preserves accuracy.
    let a_vals: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.1).collect();
    let b_vals: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 1.5).collect();
    let nv_a = Nvfp4Tensor::pack_f32(&a_vals, 2, 16).unwrap();
    let nv_b = Nvfp4Tensor::pack_f32(&b_vals, 2, 16).unwrap();
    let fused = fuse_nvfp4_rowwise(&[&nv_a, &nv_b]).expect("fuse nvfp4");
    assert_eq!(fused.rows, 4);
    assert_eq!(fused.cols, 16);
    let fused_unpacked = fused.unpack_f32();
    let ref_a = nv_a.unpack_f32();
    let ref_b = nv_b.unpack_f32();
    for (got, expected) in fused_unpacked[..32].iter().zip(ref_a.iter()) {
        assert!((got - expected).abs() < 0.25, "fused A mismatch: {got} vs {expected}");
    }
    for (got, expected) in fused_unpacked[32..].iter().zip(ref_b.iter()) {
        assert!((got - expected).abs() < 0.25, "fused B mismatch: {got} vs {expected}");
    }
}

#[test]
fn ssd_engram_table_lookup_page_dedup_prefetch_and_sliced_trim() {
    let dir = TempDir::new("engram_mmap");
    let table_path = dir.path().join("ple_ngram.fp8");

    // 64 rows * 2048 bytes/row (PLE_EMBED_DIM = 2048 FP8 bytes) = 131,072 bytes (32 x 4 KiB pages)
    let num_rows = 64usize;
    let row_bytes = 2048usize;
    let mut file = File::create(&table_path).expect("create engram file");
    for row in 0..num_rows {
        // Fill each row with a distinctive FP8 E4M3 pattern.
        let val = ((row % 16) as f32) * 0.5;
        let fp8 = f32_to_fp8_e4m3(val);
        let buf = vec![fp8; row_bytes];
        file.write_all(&buf).expect("write row");
    }
    file.sync_all().expect("sync engram file");
    drop(file);

    let table = EngramTable::open(&table_path, row_bytes).expect("open EngramTable");
    assert_eq!(table.num_rows(), num_rows);
    assert_eq!(table.row_bytes(), row_bytes);
    assert_eq!(table.byte_len(), num_rows * row_bytes);

    // N-gram hashing produces deterministic in-bounds row indices.
    let hasher = NgramHasher::new(3, 8, num_rows).expect("create hasher");
    let rows_a = hasher.hash_sequence(&[101, 2024, 3310, 42, 999]);
    let rows_b = hasher.hash_sequence(&[101, 2024, 3310, 42, 999]);
    assert_eq!(rows_a, rows_b);
    assert_eq!(rows_a.len(), 5 * 8);
    assert!(rows_a.iter().all(|&r| r < num_rows));

    // Verify exact lookup_row and lookup_row_f32 contents.
    for row in [0usize, 1, 15, 37, 63] {
        let raw = table.lookup_row(row).expect("lookup raw row");
        assert_eq!(raw.len(), row_bytes);
        let expected_val = ((row % 16) as f32) * 0.5;
        let expected_fp8 = f32_to_fp8_e4m3(expected_val);
        assert!(raw.iter().all(|&b| b == expected_fp8));

        let decoded = table.lookup_row_f32(row, 2.0).expect("lookup f32 row");
        assert_eq!(decoded.len(), row_bytes);
        assert!(decoded.iter().all(|&v| (v - expected_val * 2.0).abs() < 1e-6));
    }

    // Out-of-bounds row must error cleanly.
    assert!(table.lookup_row(num_rows).is_err());

    // Verify gather_rows copies exact bytes.
    let mut gathered = Vec::new();
    table.gather_rows(&[3, 19], &mut gathered).expect("gather");
    assert_eq!(gathered.len(), 2 * row_bytes);
    assert_eq!(&gathered[..row_bytes], table.lookup_row(3).unwrap());
    assert_eq!(&gathered[row_bytes..], table.lookup_row(19).unwrap());

    // Verify sorted, deduplicated 4 KiB page calculation:
    // At 2048 B/row, rows 0 & 1 share page 0; rows 2 & 3 share page 1; row 10 is page 5.
    let pages = pages_for_rows(&[10, 1, 0, 10, 3, 2], row_bytes, OS_PAGE_SIZE);
    assert_eq!(pages, vec![0, 1, 5]);
    assert_eq!(coalesce_page_runs(&pages), vec![(0, 2), (5, 1)]);

    // Also test rows larger than 4 KiB spanning multiple pages:
    // row_bytes = 6144: row 0 covers bytes 0..6144 -> pages 0, 1; row 1 covers 6144..12288 -> pages 1, 2.
    let multi_pages = pages_for_rows(&[1, 0], 6144, OS_PAGE_SIZE);
    assert_eq!(multi_pages, vec![0, 1, 2]);

    // Run prefetcher safely (Linux: posix_fadvise WILLNEED; macOS: safe no-op).
    let pf = table.prefetch_rows(&rows_a).expect("prefetch_rows");
    assert!(pf.pages_requested > 0);
    assert!(pf.syscall_runs > 0);
    assert_eq!(pf.advised_bytes, pf.pages_requested * OS_PAGE_SIZE);

    // Run default 1 GiB sliced trimmer and smaller multi-slice trimmer safely without crashing.
    assert_eq!(DEFAULT_TRIM_SLICE_BYTES, 1024 * 1024 * 1024);
    let trim_default = table.trim_rss().expect("trim_rss default 1 GiB");
    assert_eq!(trim_default.slices_trimmed, 1);
    assert_eq!(trim_default.total_bytes_trimmed, table.byte_len());

    // Multi-slice trim (64 KiB slices over 128 KiB table -> 2 slices on both 4 KiB and 16 KiB OS pages).
    let trim_sliced = table
        .trim_rss_with_slice_bytes(64 * 1024)
        .expect("trim_rss 64 KiB slices");
    assert_eq!(trim_sliced.slices_trimmed, 2);
    assert_eq!(trim_sliced.total_bytes_trimmed, table.byte_len());

    // Table remains readable after trimming.
    assert_eq!(table.lookup_row(7).unwrap().len(), row_bytes);
}
