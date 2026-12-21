use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use nemochonk_core::{LmHeadQuant, NemoChonkConfig};
use nemochonk_weights::WeightsError;
use nemochonk_weights::ncbin::{
    DATA_ALIGN, NcBinBuilder, NcBinDType, NcBinEntry, NcBinManifest, NcBinReader,
};
use nemochonk_weights::quant::{FP8_BLOCK_SIZE, NVFP4_GROUP_SIZE, swizzle_nvfp4_scales_128x4};
use nemochonk_weights::tp_shard::{
    TpShardOptions, parse_tp_replicate_groups, shard_ncbin_to_tp2, shard_ncbin_to_tp2_with_options,
};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "nemochonk_tp_shard_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct Loaded {
    manifest: NcBinManifest,
    data: Vec<u8>,
}

impl Loaded {
    fn open(path: &Path) -> Self {
        let reader = NcBinReader::open_manifest(path).unwrap();
        let manifest = reader.manifest().clone();
        let bytes = fs::read(path).unwrap();
        let start = manifest.data_offset as usize;
        let end = start + manifest.data_len as usize;
        Self {
            manifest,
            data: bytes[start..end].to_vec(),
        }
    }

    fn entry(&self, name: &str) -> &NcBinEntry {
        self.manifest
            .entries
            .iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("missing entry {name}"))
    }

    fn bytes(&self, name: &str) -> &[u8] {
        let e = self.entry(name);
        let start = e.offset as usize;
        &self.data[start..start + e.nbytes as usize]
    }
}

fn patterned(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| {
            (i as u8)
                .wrapping_mul(37)
                .wrapping_add((i >> 8) as u8)
                .wrapping_mul(11)
                .wrapping_add(seed)
        })
        .collect()
}

fn push_nvfp4(b: &mut NcBinBuilder, prefix: &str, rows: usize, cols: usize, scale: f32, seed: u8) {
    let u8_bytes = patterned(rows * (cols / 2), seed);
    let sc = patterned(rows * (cols / NVFP4_GROUP_SIZE), seed.wrapping_add(7));
    let swz = swizzle_nvfp4_scales_128x4(&sc, rows, cols / NVFP4_GROUP_SIZE);
    b.push_tensor(
        format!("{prefix}.u8"),
        NcBinDType::Nvfp4Data,
        vec![rows, cols / 2],
        &u8_bytes,
        scale,
    )
    .unwrap();
    b.push_tensor(
        format!("{prefix}.sc"),
        NcBinDType::Nvfp4ScalesLinear,
        vec![rows, cols / NVFP4_GROUP_SIZE],
        &sc,
        scale,
    )
    .unwrap();
    b.push_tensor(
        format!("{prefix}.sc_swz"),
        NcBinDType::Nvfp4ScalesSwizzled,
        vec![swz.len()],
        &swz,
        scale,
    )
    .unwrap();
}

fn push_bytes(b: &mut NcBinBuilder, name: &str, dtype: NcBinDType, shape: Vec<usize>, seed: u8) {
    let n: usize = shape.iter().product();
    let mult = match dtype {
        NcBinDType::Bf16 => 2,
        NcBinDType::F32 => 4,
        _ => 1,
    };
    let bytes = patterned(n * mult, seed);
    b.push_tensor(name, dtype, shape, &bytes, 1.0).unwrap();
}

fn small_config() -> NemoChonkConfig {
    let mut c = NemoChonkConfig::nano_95b_a7b();
    c.hidden_size = 32;
    c.vocab_size = 8;
    c.gdp_n_qk_heads = 4;
    c.gdp_n_v_heads = 4;
    c.gdp_qk_head_dim = 16;
    c.gdp_v_head_dim = 8;
    c.gdp_conv_kernel = 4;
    c.gdp_num_householder = 2;
    c.dsa_n_heads = 4;
    c.dsa_n_kv_heads = 1;
    c.dsa_head_dim = 32;
    c.dsa_indexer_n_heads = 2;
    c.dsa_indexer_head_dim = 16;
    c.dense_ffn_hidden_dim = 128;
    c.moe_num_experts = 4;
    c.moe_expert_hidden_dim = 64;
    c.moe_expert_latent_dim = 32;
    c
}

struct Geo {
    hidden: usize,
    q: usize,
    k: usize,
    v: usize,
    gate: usize,
    conv: usize,
    out: usize,
    nv: usize,
    dsa_q: usize,
    dsa_k: usize,
    dsa_v: usize,
    dense: usize,
    inter: usize,
    latent: usize,
    experts: usize,
    idx_k: usize,
    idx_wq_rows: usize,
    idx_wk_rows: usize,
    vocab: usize,
}

fn geo(cfg: &NemoChonkConfig) -> Geo {
    let q = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
    let k = cfg.gdp_num_householder * cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim;
    let v = cfg.gdp_num_householder * cfg.gdp_n_v_heads * cfg.gdp_v_head_dim;
    let gate = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim;
    let dsa_q = cfg.dsa_n_heads * cfg.dsa_head_dim;
    let dsa_k = cfg.dsa_n_kv_heads * cfg.dsa_head_dim;
    let dsa_v = dsa_k;
    Geo {
        hidden: cfg.hidden_size,
        q,
        k,
        v,
        gate,
        conv: q + k + v,
        out: gate,
        nv: cfg.gdp_n_v_heads,
        dsa_q,
        dsa_k,
        dsa_v,
        dense: cfg.dense_ffn_hidden_dim,
        inter: cfg.moe_expert_hidden_dim,
        latent: cfg.moe_expert_latent_dim,
        experts: cfg.moe_num_experts,
        idx_k: cfg.dsa_indexer_head_dim,
        idx_wq_rows: cfg.dsa_indexer_n_heads * cfg.dsa_indexer_head_dim,
        idx_wk_rows: cfg.dsa_indexer_head_dim + cfg.dsa_indexer_n_heads,
        vocab: cfg.vocab_size,
    }
}

fn push_block_ras_weights(b: &mut NcBinBuilder, bp: &str, hidden: usize, seed: u8) {
    push_bytes(
        b,
        &format!("{bp}.attn_read_logit"),
        NcBinDType::F32,
        vec![3],
        seed,
    );
    push_bytes(
        b,
        &format!("{bp}.attn_write_logit"),
        NcBinDType::F32,
        vec![3],
        seed + 1,
    );
    push_bytes(
        b,
        &format!("{bp}.attn_ret_logit"),
        NcBinDType::F32,
        vec![3],
        seed + 2,
    );
    push_bytes(
        b,
        &format!("{bp}.attn_norm"),
        NcBinDType::F32,
        vec![hidden],
        seed + 3,
    );
}

fn push_dsa_block(b: &mut NcBinBuilder, prefix: &str, g: &Geo, seed: u8) {
    push_nvfp4(
        b,
        &format!("{prefix}.wqkv"),
        g.dsa_q + g.dsa_k + g.dsa_v,
        g.hidden,
        0.5,
        seed,
    );
    push_nvfp4(
        b,
        &format!("{prefix}.wo"),
        g.hidden,
        g.dsa_q,
        0.75,
        seed + 1,
    );
    push_bytes(
        b,
        &format!("{prefix}.idx_q_norm_w"),
        NcBinDType::F32,
        vec![g.hidden],
        seed + 2,
    );
    push_bytes(
        b,
        &format!("{prefix}.idx_q_norm_b"),
        NcBinDType::F32,
        vec![g.hidden],
        seed + 3,
    );
    push_bytes(
        b,
        &format!("{prefix}.idx_k_norm_w"),
        NcBinDType::F32,
        vec![g.idx_k],
        seed + 4,
    );
    push_bytes(
        b,
        &format!("{prefix}.idx_k_norm_b"),
        NcBinDType::F32,
        vec![g.idx_k],
        seed + 5,
    );
    push_nvfp4(
        b,
        &format!("{prefix}.idx_wq_b"),
        g.idx_wq_rows,
        g.hidden,
        0.125,
        seed + 6,
    );
    push_bytes(
        b,
        &format!("{prefix}.idx_wk_wproj"),
        NcBinDType::Bf16,
        vec![g.idx_wk_rows, g.hidden],
        seed + 7,
    );
}

fn push_moe_block(
    b: &mut NcBinBuilder,
    prefix: &str,
    g: &Geo,
    hidden: usize,
    w2_col_major: bool,
    with_shortcut_logit: bool,
    seed: u8,
) {
    if with_shortcut_logit {
        push_bytes(
            b,
            &format!("{prefix}.shortcut_read_logit"),
            NcBinDType::F32,
            vec![3],
            seed,
        );
    }
    push_bytes(
        b,
        &format!("{prefix}.shortcut_norm"),
        NcBinDType::F32,
        vec![hidden],
        seed + 1,
    );
    push_bytes(
        b,
        &format!("{prefix}.gate"),
        NcBinDType::Bf16,
        vec![g.experts, hidden],
        seed + 2,
    );
    push_bytes(
        b,
        &format!("{prefix}.router_biases"),
        NcBinDType::F32,
        vec![g.experts],
        seed + 3,
    );
    push_nvfp4(
        b,
        &format!("{prefix}.latent_down"),
        g.latent,
        hidden,
        0.25,
        seed + 4,
    );
    push_bytes(
        b,
        &format!("{prefix}.latent_norm"),
        NcBinDType::F32,
        vec![g.latent],
        seed + 5,
    );
    push_nvfp4(
        b,
        &format!("{prefix}.latent_up"),
        hidden,
        g.latent,
        0.375,
        seed + 6,
    );
    push_nvfp4(
        b,
        &format!("{prefix}.shared_w1"),
        g.inter,
        hidden,
        0.625,
        seed + 7,
    );
    push_nvfp4(
        b,
        &format!("{prefix}.shared_w2"),
        hidden,
        g.inter,
        0.875,
        seed + 8,
    );
    push_bytes(
        b,
        &format!("{prefix}.w1_u8"),
        NcBinDType::Nvfp4Data,
        vec![g.experts, g.inter, g.latent / 2],
        seed + 9,
    );
    push_bytes(
        b,
        &format!("{prefix}.w1_sc"),
        NcBinDType::Nvfp4ScalesLinear,
        vec![g.experts, g.inter, g.latent / NVFP4_GROUP_SIZE],
        seed + 10,
    );
    push_bytes(
        b,
        &format!("{prefix}.w1_ts"),
        NcBinDType::F32,
        vec![g.experts],
        seed + 11,
    );
    if w2_col_major {
        push_bytes(
            b,
            &format!("{prefix}.w2_u8"),
            NcBinDType::Nvfp4Data,
            vec![g.experts, g.inter, g.latent / 2],
            seed + 12,
        );
        push_bytes(
            b,
            &format!("{prefix}.w2_sc"),
            NcBinDType::Nvfp4ScalesLinear,
            vec![g.experts, g.inter, g.latent / NVFP4_GROUP_SIZE],
            seed + 13,
        );
    } else {
        push_bytes(
            b,
            &format!("{prefix}.w2_u8"),
            NcBinDType::Nvfp4Data,
            vec![g.experts, g.latent, g.inter / 2],
            seed + 12,
        );
        push_bytes(
            b,
            &format!("{prefix}.w2_sc"),
            NcBinDType::Nvfp4ScalesLinear,
            vec![g.experts, g.latent, g.inter / NVFP4_GROUP_SIZE],
            seed + 13,
        );
    }
    push_bytes(
        b,
        &format!("{prefix}.w2_ts"),
        NcBinDType::F32,
        vec![g.experts],
        seed + 14,
    );
}

fn build_small_source(dir: &Path, w2_col_major: bool) -> (PathBuf, NemoChonkConfig) {
    let cfg = small_config();
    let g = geo(&cfg);
    let src = dir.join("single.ncbin");
    let mut b = NcBinBuilder::create(&src).unwrap();
    push_bytes(
        &mut b,
        "tok_embeddings",
        NcBinDType::Bf16,
        vec![g.vocab, g.hidden],
        1,
    );
    push_bytes(&mut b, "wide_residual_readout", NcBinDType::F32, vec![3], 2);
    push_bytes(&mut b, "final_norm", NcBinDType::F32, vec![g.hidden], 3);
    push_bytes(
        &mut b,
        "lm_head.bf16",
        NcBinDType::Bf16,
        vec![g.vocab, g.hidden],
        4,
    );

    let bp = "b0";
    push_block_ras_weights(&mut b, bp, g.hidden, 10);
    push_nvfp4(
        &mut b,
        &format!("{bp}.gdp.wqkv_gate"),
        g.q + g.k + g.v + g.gate,
        g.hidden,
        0.125,
        20,
    );
    push_nvfp4(&mut b, &format!("{bp}.gdp.wo"), g.hidden, g.out, 0.25, 21);
    push_bytes(
        &mut b,
        &format!("{bp}.gdp.w_decay_beta"),
        NcBinDType::Bf16,
        vec![(1 + cfg.gdp_num_householder) * g.nv, g.hidden],
        22,
    );
    push_bytes(
        &mut b,
        &format!("{bp}.gdp.conv1d"),
        NcBinDType::F32,
        vec![cfg.gdp_conv_kernel, g.conv],
        23,
    );
    push_bytes(
        &mut b,
        &format!("{bp}.gdp.a_log"),
        NcBinDType::F32,
        vec![g.nv],
        24,
    );
    push_bytes(
        &mut b,
        &format!("{bp}.gdp.dt_bias"),
        NcBinDType::F32,
        vec![g.nv],
        25,
    );
    push_bytes(
        &mut b,
        &format!("{bp}.gdp.o_norm"),
        NcBinDType::F32,
        vec![g.out],
        26,
    );

    push_dsa_block(&mut b, "b3.dsa", &g, 30);

    push_bytes(&mut b, "b1.ffn_norm", NcBinDType::F32, vec![g.hidden], 40);
    push_nvfp4(&mut b, "b1.dense.w1", g.dense, g.hidden, 0.5, 41);
    push_nvfp4(&mut b, "b1.dense.w2", g.hidden, g.dense, 0.625, 42);
    push_bytes(&mut b, "b1.ffn_read_logit", NcBinDType::F32, vec![3], 43);
    push_bytes(&mut b, "b1.ffn_write_logit", NcBinDType::F32, vec![3], 44);
    push_bytes(&mut b, "b1.ffn_ret_logit", NcBinDType::F32, vec![3], 45);

    push_moe_block(&mut b, "b2.moe", &g, g.hidden, w2_col_major, true, 50);

    push_bytes(&mut b, "mtp.norm_e", NcBinDType::F32, vec![g.hidden], 60);
    push_bytes(&mut b, "mtp.norm_h", NcBinDType::F32, vec![g.hidden], 61);
    push_bytes(&mut b, "mtp.norm", NcBinDType::F32, vec![g.hidden], 62);
    push_nvfp4(&mut b, "mtp.linear", g.hidden, g.hidden * 2, 0.5, 63);
    push_bytes(
        &mut b,
        "mtp.l0.attn_norm",
        NcBinDType::F32,
        vec![g.hidden],
        64,
    );
    push_dsa_block(&mut b, "mtp.l0.dsa", &g, 70);
    push_bytes(
        &mut b,
        "mtp.l0.ffn_norm",
        NcBinDType::F32,
        vec![g.hidden],
        80,
    );
    push_moe_block(&mut b, "mtp.l0.moe", &g, g.hidden, w2_col_major, false, 90);

    b.finish_with_layout(
        cfg.clone(),
        LmHeadQuant::Fp8TargetNvfp4Draft,
        true,
        w2_col_major,
    )
    .unwrap();
    (src, cfg)
}

fn rows_gather(src: &[u8], row_bytes: usize, spans: &[(usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(start, len) in spans {
        out.extend_from_slice(&src[start * row_bytes..(start + len) * row_bytes]);
    }
    out
}

fn col_half(src: &[u8], rows: usize, src_row_bytes: usize, rank: usize) -> Vec<u8> {
    let local_row_bytes = src_row_bytes / 2;
    let mut out = Vec::with_capacity(rows * local_row_bytes);
    for r in 0..rows {
        let off = r * src_row_bytes + rank * local_row_bytes;
        out.extend_from_slice(&src[off..off + local_row_bytes]);
    }
    out
}

fn expert_row_half(
    src: &[u8],
    experts: usize,
    src_rows: usize,
    src_row_bytes: usize,
    rank: usize,
) -> Vec<u8> {
    let local_rows = src_rows / 2;
    let src_expert = src_rows * src_row_bytes;
    let local_expert = local_rows * src_row_bytes;
    let mut out = Vec::with_capacity(experts * local_expert);
    for e in 0..experts {
        let off = e * src_expert + rank * local_expert;
        out.extend_from_slice(&src[off..off + local_expert]);
    }
    out
}

fn expert_col_half(
    src: &[u8],
    experts: usize,
    rows: usize,
    src_row_bytes: usize,
    rank: usize,
) -> Vec<u8> {
    let local_row_bytes = src_row_bytes / 2;
    let src_expert = rows * src_row_bytes;
    let mut out = Vec::with_capacity(experts * rows * local_row_bytes);
    for e in 0..experts {
        let base = e * src_expert;
        for r in 0..rows {
            let off = base + r * src_row_bytes + rank * local_row_bytes;
            out.extend_from_slice(&src[off..off + local_row_bytes]);
        }
    }
    out
}

fn expected_local_config(src: &NemoChonkConfig) -> NemoChonkConfig {
    let mut c = src.clone();
    c.gdp_n_qk_heads /= 2;
    c.gdp_n_v_heads /= 2;
    c.dsa_n_heads /= 2;
    c.dense_ffn_hidden_dim /= 2;
    c.moe_expert_hidden_dim /= 2;
    c
}

fn assert_replicated(src: &Loaded, out: &Loaded, name: &str) {
    assert_eq!(
        out.bytes(name),
        src.bytes(name),
        "replicated tensor {name} changed"
    );
}

#[test]
fn synthetic_small_tp2_shards_gdp_dsa_dense_moe_and_replicated() {
    let dir = temp_dir("small");
    let (src_path, cfg) = build_small_source(&dir, false);
    let out_dir = dir.join("out");
    let manifests = shard_ncbin_to_tp2(&src_path, &out_dir).unwrap();
    assert_eq!(manifests.len(), 2);
    let src = Loaded::open(&src_path);
    assert_eq!(manifests[0].entries.len(), src.manifest.entries.len());
    assert_eq!(manifests[1].entries.len(), src.manifest.entries.len());

    let rank0_path = out_dir.join("rank0.ncbin");
    let rank1_path = out_dir.join("rank1.ncbin");
    let r0 = Loaded::open(&rank0_path);
    let r1 = Loaded::open(&rank1_path);
    let g = geo(&cfg);
    let expected_cfg = expected_local_config(&cfg);

    for (rank, out) in [&r0, &r1].into_iter().enumerate() {
        assert_eq!(out.manifest.version, 1);
        assert_eq!(out.manifest.lm_head_quant, src.manifest.lm_head_quant);
        assert_eq!(out.manifest.include_mtp, src.manifest.include_mtp);
        assert_eq!(out.manifest.w2_col_major, src.manifest.w2_col_major);
        assert_eq!(out.manifest.data_offset, DATA_ALIGN as u64);
        assert_eq!(
            out.manifest.entries.len(),
            src.manifest.entries.len(),
            "entry count changed for rank {rank}"
        );
        assert_eq!(
            serde_json::to_value(&out.manifest.config).unwrap(),
            serde_json::to_value(&expected_cfg).unwrap()
        );
        assert_eq!(out.manifest.config.gdp_n_qk_heads, 2);
        assert_eq!(out.manifest.config.gdp_n_v_heads, 2);
        assert_eq!(out.manifest.config.dsa_n_heads, 2);
        assert_eq!(out.manifest.config.dense_ffn_hidden_dim, 64);
        assert_eq!(out.manifest.config.moe_expert_hidden_dim, 32);
        assert_eq!(out.manifest.config.moe_expert_latent_dim, g.latent);
        assert_eq!(out.manifest.config.moe_num_experts, g.experts);
        assert_eq!(out.manifest.config.dsa_n_kv_heads, 1);
        assert_eq!(out.manifest.config.dsa_indexer_n_heads, 2);
        assert_eq!(out.manifest.config.dsa_indexer_head_dim, 16);
        assert_eq!(out.manifest.config.hidden_size, g.hidden);
        assert_eq!(out.manifest.config.vocab_size, g.vocab);
        for (src_e, out_e) in src.manifest.entries.iter().zip(&out.manifest.entries) {
            assert_eq!(out_e.name, src_e.name);
            assert_eq!(out_e.dtype, src_e.dtype);
            assert_eq!(out_e.tensor_scale.to_bits(), src_e.tensor_scale.to_bits());
        }
    }

    // GDP wqkv_gate head slices + swizzle recompute.
    let qh = g.q / 2;
    let kh = g.k / 2;
    let vh = g.v / 2;
    let gh = g.gate / 2;
    let local_rows = qh + kh + vh + gh;
    let src_u8 = src.bytes("b0.gdp.wqkv_gate.u8");
    let src_sc = src.bytes("b0.gdp.wqkv_gate.sc");
    let row_bytes_u8 = g.hidden / 2;
    let row_bytes_sc = g.hidden / NVFP4_GROUP_SIZE;
    for rank in 0..2usize {
        let spans = [
            (rank * qh, qh),
            (g.q + rank * kh, kh),
            (g.q + g.k + rank * vh, vh),
            (g.q + g.k + g.v + rank * gh, gh),
        ];
        let out = if rank == 0 { &r0 } else { &r1 };
        assert_eq!(
            out.entry("b0.gdp.wqkv_gate.u8").shape,
            vec![local_rows, g.hidden / 2]
        );
        assert_eq!(
            out.bytes("b0.gdp.wqkv_gate.u8"),
            rows_gather(src_u8, row_bytes_u8, &spans).as_slice()
        );
        let local_sc = rows_gather(src_sc, row_bytes_sc, &spans);
        assert_eq!(
            out.entry("b0.gdp.wqkv_gate.sc").shape,
            vec![local_rows, g.hidden / NVFP4_GROUP_SIZE]
        );
        assert_eq!(out.bytes("b0.gdp.wqkv_gate.sc"), local_sc.as_slice());
        let swz = swizzle_nvfp4_scales_128x4(&local_sc, local_rows, g.hidden / NVFP4_GROUP_SIZE);
        assert_eq!(out.bytes("b0.gdp.wqkv_gate.sc_swz"), swz.as_slice());
        assert_eq!(out.entry("b0.gdp.wqkv_gate.sc_swz").shape, vec![swz.len()]);
        assert_eq!(out.entry("b0.gdp.wqkv_gate.u8").tensor_scale, 0.125);
    }

    // GDP wo column slice + swizzle recompute.
    let wo_src_u8 = src.bytes("b0.gdp.wo.u8");
    let wo_src_sc = src.bytes("b0.gdp.wo.sc");
    for rank in 0..2usize {
        let out = if rank == 0 { &r0 } else { &r1 };
        assert_eq!(out.entry("b0.gdp.wo.u8").shape, vec![g.hidden, g.out / 4]);
        assert_eq!(
            out.bytes("b0.gdp.wo.u8"),
            col_half(wo_src_u8, g.hidden, g.out / 2, rank).as_slice()
        );
        let local_sc = col_half(wo_src_sc, g.hidden, g.out / NVFP4_GROUP_SIZE, rank);
        assert_eq!(out.entry("b0.gdp.wo.sc").shape, vec![g.hidden, g.out / 32]);
        assert_eq!(out.bytes("b0.gdp.wo.sc"), local_sc.as_slice());
        let swz = swizzle_nvfp4_scales_128x4(&local_sc, g.hidden, g.out / 32);
        assert_eq!(out.bytes("b0.gdp.wo.sc_swz"), swz.as_slice());
        assert_eq!(out.entry("b0.gdp.wo.sc_swz").shape, vec![swz.len()]);
    }

    // GDP small per-head / conv / decay_beta slices.
    let src_alog = src.bytes("b0.gdp.a_log");
    let src_dt = src.bytes("b0.gdp.dt_bias");
    let src_onorm = src.bytes("b0.gdp.o_norm");
    let nv_local = g.nv / 2;
    for rank in 0..2usize {
        let out = if rank == 0 { &r0 } else { &r1 };
        assert_eq!(
            out.bytes("b0.gdp.a_log"),
            &src_alog[rank * nv_local * 4..(rank + 1) * nv_local * 4]
        );
        assert_eq!(
            out.bytes("b0.gdp.dt_bias"),
            &src_dt[rank * nv_local * 4..(rank + 1) * nv_local * 4]
        );
        let out_half = g.out / 2;
        assert_eq!(
            out.bytes("b0.gdp.o_norm"),
            &src_onorm[rank * out_half * 4..(rank + 1) * out_half * 4]
        );
        assert_eq!(out.entry("b0.gdp.o_norm").shape, vec![out_half]);
        assert_eq!(out.entry("b0.gdp.a_log").shape, vec![nv_local]);

        let beta_rows = cfg.gdp_num_householder * g.nv;
        let beta_local = beta_rows / 2;
        let spans = [
            (rank * nv_local, nv_local),
            (g.nv + rank * beta_local, beta_local),
        ];
        let src_db = src.bytes("b0.gdp.w_decay_beta");
        assert_eq!(
            out.bytes("b0.gdp.w_decay_beta"),
            rows_gather(src_db, g.hidden * 2, &spans).as_slice()
        );
        assert_eq!(
            out.entry("b0.gdp.w_decay_beta").shape,
            vec![nv_local + beta_local, g.hidden]
        );

        let ql = g.q / 2;
        let kl = g.k / 2;
        let vl = g.v / 2;
        let src_conv = src.bytes("b0.gdp.conv1d");
        let src_row_bytes = g.conv * 4;
        let mut expected_conv = Vec::new();
        for tap in 0..cfg.gdp_conv_kernel {
            let row = &src_conv[tap * src_row_bytes..(tap + 1) * src_row_bytes];
            for (start, len) in [
                (rank * ql, ql),
                (g.q + rank * kl, kl),
                (g.q + g.k + rank * vl, vl),
            ] {
                expected_conv.extend_from_slice(&row[start * 4..(start + len) * 4]);
            }
        }
        assert_eq!(out.bytes("b0.gdp.conv1d"), expected_conv.as_slice());
        assert_eq!(
            out.entry("b0.gdp.conv1d").shape,
            vec![cfg.gdp_conv_kernel, ql + kl + vl]
        );
    }

    // DSA wqkv / wo slices + swizzle, indexer replicated.
    let dsa_ql = g.dsa_q / 2;
    let dsa_local_rows = dsa_ql + g.dsa_k + g.dsa_v;
    let dsa_src_u8 = src.bytes("b3.dsa.wqkv.u8");
    let dsa_src_sc = src.bytes("b3.dsa.wqkv.sc");
    for rank in 0..2usize {
        let out = if rank == 0 { &r0 } else { &r1 };
        let spans = [
            (rank * dsa_ql, dsa_ql),
            (g.dsa_q, g.dsa_k),
            (g.dsa_q + g.dsa_k, g.dsa_v),
        ];
        assert_eq!(
            out.entry("b3.dsa.wqkv.u8").shape,
            vec![dsa_local_rows, g.hidden / 2]
        );
        assert_eq!(
            out.bytes("b3.dsa.wqkv.u8"),
            rows_gather(dsa_src_u8, g.hidden / 2, &spans).as_slice()
        );
        let local_sc = rows_gather(dsa_src_sc, g.hidden / NVFP4_GROUP_SIZE, &spans);
        assert_eq!(out.bytes("b3.dsa.wqkv.sc"), local_sc.as_slice());
        let swz =
            swizzle_nvfp4_scales_128x4(&local_sc, dsa_local_rows, g.hidden / NVFP4_GROUP_SIZE);
        assert_eq!(out.bytes("b3.dsa.wqkv.sc_swz"), swz.as_slice());
        assert_eq!(out.entry("b3.dsa.wqkv.sc_swz").shape, vec![swz.len()]);

        let dsa_wo_u8 = src.bytes("b3.dsa.wo.u8");
        let dsa_wo_sc = src.bytes("b3.dsa.wo.sc");
        assert_eq!(out.entry("b3.dsa.wo.u8").shape, vec![g.hidden, g.dsa_q / 4]);
        assert_eq!(
            out.bytes("b3.dsa.wo.u8"),
            col_half(dsa_wo_u8, g.hidden, g.dsa_q / 2, rank).as_slice()
        );
        let local_wo_sc = col_half(dsa_wo_sc, g.hidden, g.dsa_q / NVFP4_GROUP_SIZE, rank);
        assert_eq!(out.bytes("b3.dsa.wo.sc"), local_wo_sc.as_slice());
        let swz = swizzle_nvfp4_scales_128x4(&local_wo_sc, g.hidden, g.dsa_q / 32);
        assert_eq!(out.bytes("b3.dsa.wo.sc_swz"), swz.as_slice());
    }
    for name in [
        "b3.dsa.idx_q_norm_w",
        "b3.dsa.idx_q_norm_b",
        "b3.dsa.idx_k_norm_w",
        "b3.dsa.idx_k_norm_b",
        "b3.dsa.idx_wq_b.u8",
        "b3.dsa.idx_wq_b.sc",
        "b3.dsa.idx_wq_b.sc_swz",
        "b3.dsa.idx_wk_wproj",
    ] {
        assert_replicated(&src, &r0, name);
        assert_replicated(&src, &r1, name);
    }

    // Dense and shared FFN slices.
    for rank in 0..2usize {
        let out = if rank == 0 { &r0 } else { &r1 };
        let w1 = src.bytes("b1.dense.w1.u8");
        let w1_spans = [(rank * (g.dense / 2), g.dense / 2)];
        assert_eq!(
            out.bytes("b1.dense.w1.u8"),
            rows_gather(w1, g.hidden / 2, &w1_spans).as_slice()
        );
        assert_eq!(
            out.entry("b1.dense.w1.u8").shape,
            vec![g.dense / 2, g.hidden / 2]
        );
        let w1_sc = src.bytes("b1.dense.w1.sc");
        let local_sc = rows_gather(w1_sc, g.hidden / NVFP4_GROUP_SIZE, &w1_spans);
        let swz = swizzle_nvfp4_scales_128x4(&local_sc, g.dense / 2, g.hidden / NVFP4_GROUP_SIZE);
        assert_eq!(out.bytes("b1.dense.w1.sc"), local_sc.as_slice());
        assert_eq!(out.bytes("b1.dense.w1.sc_swz"), swz.as_slice());

        let w2 = src.bytes("b1.dense.w2.u8");
        assert_eq!(
            out.bytes("b1.dense.w2.u8"),
            col_half(w2, g.hidden, g.dense / 2, rank).as_slice()
        );
        assert_eq!(
            out.entry("b1.dense.w2.u8").shape,
            vec![g.hidden, g.dense / 4]
        );
        let w2_sc = src.bytes("b1.dense.w2.sc");
        let local_w2_sc = col_half(w2_sc, g.hidden, g.dense / NVFP4_GROUP_SIZE, rank);
        let swz = swizzle_nvfp4_scales_128x4(&local_w2_sc, g.hidden, g.dense / 32);
        assert_eq!(out.bytes("b1.dense.w2.sc"), local_w2_sc.as_slice());
        assert_eq!(out.bytes("b1.dense.w2.sc_swz"), swz.as_slice());

        let sw1 = src.bytes("b2.moe.shared_w1.u8");
        let sw1_spans = [(rank * (g.inter / 2), g.inter / 2)];
        assert_eq!(
            out.bytes("b2.moe.shared_w1.u8"),
            rows_gather(sw1, g.hidden / 2, &sw1_spans).as_slice()
        );
        let sw1_sc = src.bytes("b2.moe.shared_w1.sc");
        let local_sc = rows_gather(sw1_sc, g.hidden / NVFP4_GROUP_SIZE, &sw1_spans);
        let swz = swizzle_nvfp4_scales_128x4(&local_sc, g.inter / 2, g.hidden / NVFP4_GROUP_SIZE);
        assert_eq!(out.bytes("b2.moe.shared_w1.sc"), local_sc.as_slice());
        assert_eq!(out.bytes("b2.moe.shared_w1.sc_swz"), swz.as_slice());

        let sw2 = src.bytes("b2.moe.shared_w2.u8");
        assert_eq!(
            out.bytes("b2.moe.shared_w2.u8"),
            col_half(sw2, g.hidden, g.inter / 2, rank).as_slice()
        );
        assert_eq!(
            out.entry("b2.moe.shared_w2.u8").shape,
            vec![g.hidden, g.inter / 4]
        );
        let sw2_sc = src.bytes("b2.moe.shared_w2.sc");
        let local_sw2_sc = col_half(sw2_sc, g.hidden, g.inter / NVFP4_GROUP_SIZE, rank);
        let swz = swizzle_nvfp4_scales_128x4(&local_sw2_sc, g.hidden, g.inter / 32);
        assert_eq!(out.bytes("b2.moe.shared_w2.sc"), local_sw2_sc.as_slice());
        assert_eq!(out.bytes("b2.moe.shared_w2.sc_swz"), swz.as_slice());

        // MoE routed experts, non-col-major W2.
        let w1_u8 = src.bytes("b2.moe.w1_u8");
        assert_eq!(
            out.bytes("b2.moe.w1_u8"),
            expert_row_half(w1_u8, g.experts, g.inter, g.latent / 2, rank).as_slice()
        );
        assert_eq!(
            out.entry("b2.moe.w1_u8").shape,
            vec![g.experts, g.inter / 2, g.latent / 2]
        );
        let w1_sc = src.bytes("b2.moe.w1_sc");
        assert_eq!(
            out.bytes("b2.moe.w1_sc"),
            expert_row_half(w1_sc, g.experts, g.inter, g.latent / NVFP4_GROUP_SIZE, rank)
                .as_slice()
        );
        assert_eq!(
            out.entry("b2.moe.w1_sc").shape,
            vec![g.experts, g.inter / 2, g.latent / NVFP4_GROUP_SIZE]
        );
        let w2_u8 = src.bytes("b2.moe.w2_u8");
        assert_eq!(
            out.bytes("b2.moe.w2_u8"),
            expert_col_half(w2_u8, g.experts, g.latent, g.inter / 2, rank).as_slice()
        );
        assert_eq!(
            out.entry("b2.moe.w2_u8").shape,
            vec![g.experts, g.latent, g.inter / 4]
        );
        let w2_sc = src.bytes("b2.moe.w2_sc");
        assert_eq!(
            out.bytes("b2.moe.w2_sc"),
            expert_col_half(w2_sc, g.experts, g.latent, g.inter / NVFP4_GROUP_SIZE, rank)
                .as_slice()
        );
        assert_eq!(
            out.entry("b2.moe.w2_sc").shape,
            vec![g.experts, g.latent, g.inter / 32]
        );
        assert_eq!(out.entry("b2.moe.w1_u8").tensor_scale, 1.0);
    }

    // Replicated tensors byte-identical on both ranks.
    for name in [
        "tok_embeddings",
        "wide_residual_readout",
        "final_norm",
        "lm_head.bf16",
        "b0.attn_norm",
        "b0.attn_read_logit",
        "b1.ffn_norm",
        "b1.ffn_read_logit",
        "b2.moe.shortcut_norm",
        "b2.moe.shortcut_read_logit",
        "b2.moe.gate",
        "b2.moe.router_biases",
        "b2.moe.latent_down.u8",
        "b2.moe.latent_down.sc",
        "b2.moe.latent_down.sc_swz",
        "b2.moe.latent_norm",
        "b2.moe.latent_up.u8",
        "b2.moe.latent_up.sc",
        "b2.moe.latent_up.sc_swz",
        "b2.moe.w1_ts",
        "b2.moe.w2_ts",
        "mtp.norm_e",
        "mtp.norm_h",
        "mtp.norm",
        "mtp.linear.u8",
        "mtp.linear.sc",
        "mtp.linear.sc_swz",
        "mtp.l0.attn_norm",
        "mtp.l0.ffn_norm",
        "mtp.l0.dsa.idx_q_norm_w",
        "mtp.l0.dsa.idx_wk_wproj",
        "mtp.l0.moe.gate",
        "mtp.l0.moe.latent_down.sc_swz",
    ] {
        assert_replicated(&src, &r0, name);
        assert_replicated(&src, &r1, name);
    }

    // MTP DSA and MTP MoE follow the same sharding rules.
    for rank in 0..2usize {
        let out = if rank == 0 { &r0 } else { &r1 };
        let spans = [
            (rank * dsa_ql, dsa_ql),
            (g.dsa_q, g.dsa_k),
            (g.dsa_q + g.dsa_k, g.dsa_v),
        ];
        let mtp_src_u8 = src.bytes("mtp.l0.dsa.wqkv.u8");
        assert_eq!(
            out.bytes("mtp.l0.dsa.wqkv.u8"),
            rows_gather(mtp_src_u8, g.hidden / 2, &spans).as_slice()
        );
        let mtp_src_sc = src.bytes("mtp.l0.dsa.wqkv.sc");
        let local_sc = rows_gather(mtp_src_sc, g.hidden / NVFP4_GROUP_SIZE, &spans);
        let swz =
            swizzle_nvfp4_scales_128x4(&local_sc, dsa_local_rows, g.hidden / NVFP4_GROUP_SIZE);
        assert_eq!(out.bytes("mtp.l0.dsa.wqkv.sc_swz"), swz.as_slice());

        let mtp_wo = src.bytes("mtp.l0.dsa.wo.u8");
        assert_eq!(
            out.bytes("mtp.l0.dsa.wo.u8"),
            col_half(mtp_wo, g.hidden, g.dsa_q / 2, rank).as_slice()
        );

        let mtp_w1 = src.bytes("mtp.l0.moe.w1_u8");
        assert_eq!(
            out.bytes("mtp.l0.moe.w1_u8"),
            expert_row_half(mtp_w1, g.experts, g.inter, g.latent / 2, rank).as_slice()
        );
        let mtp_w2 = src.bytes("mtp.l0.moe.w2_u8");
        assert_eq!(
            out.bytes("mtp.l0.moe.w2_u8"),
            expert_col_half(mtp_w2, g.experts, g.latent, g.inter / 2, rank).as_slice()
        );
        let mtp_w2_sc = src.bytes("mtp.l0.moe.w2_sc");
        assert_eq!(
            out.bytes("mtp.l0.moe.w2_sc"),
            expert_col_half(
                mtp_w2_sc,
                g.experts,
                g.latent,
                g.inter / NVFP4_GROUP_SIZE,
                rank
            )
            .as_slice()
        );
        let mtp_sw2 = src.bytes("mtp.l0.moe.shared_w2.u8");
        assert_eq!(
            out.bytes("mtp.l0.moe.shared_w2.u8"),
            col_half(mtp_sw2, g.hidden, g.inter / 2, rank).as_slice()
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn synthetic_col_major_w2_slices_rows_and_copies_flag() {
    let dir = temp_dir("colmajor");
    let (src_path, cfg) = build_small_source(&dir, true);
    let out_dir = dir.join("out");
    let manifests = shard_ncbin_to_tp2(&src_path, &out_dir).unwrap();
    assert!(manifests.iter().all(|m| m.w2_col_major));
    let src = Loaded::open(&src_path);
    let r0 = Loaded::open(&out_dir.join("rank0.ncbin"));
    let r1 = Loaded::open(&out_dir.join("rank1.ncbin"));
    let g = geo(&cfg);
    assert_eq!(r0.manifest.config.moe_expert_hidden_dim, g.inter / 2);
    for rank in 0..2usize {
        let out = if rank == 0 { &r0 } else { &r1 };
        for prefix in ["b2.moe", "mtp.l0.moe"] {
            let w2_u8 = src.bytes(&format!("{prefix}.w2_u8"));
            assert_eq!(
                out.bytes(&format!("{prefix}.w2_u8")),
                expert_row_half(w2_u8, g.experts, g.inter, g.latent / 2, rank).as_slice()
            );
            assert_eq!(
                out.entry(&format!("{prefix}.w2_u8")).shape,
                vec![g.experts, g.inter / 2, g.latent / 2]
            );
            let w2_sc = src.bytes(&format!("{prefix}.w2_sc"));
            assert_eq!(
                out.bytes(&format!("{prefix}.w2_sc")),
                expert_row_half(w2_sc, g.experts, g.inter, g.latent / NVFP4_GROUP_SIZE, rank)
                    .as_slice()
            );
            assert_eq!(
                out.entry(&format!("{prefix}.w2_sc")).shape,
                vec![g.experts, g.inter / 2, g.latent / NVFP4_GROUP_SIZE]
            );
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn canonical_source_config_yields_locked_tp2_local_geometry() {
    let dir = temp_dir("canonical");
    let cfg = NemoChonkConfig::nano_95b_a7b();
    let src = dir.join("canonical_min.ncbin");
    let mut b = NcBinBuilder::create(&src).unwrap();
    push_bytes(&mut b, "final_norm", NcBinDType::F32, vec![3072], 7);
    push_bytes(&mut b, "wide_residual_readout", NcBinDType::F32, vec![3], 9);
    b.finish_with_layout(cfg.clone(), LmHeadQuant::Fp8TargetNvfp4Draft, true, false)
        .unwrap();
    let out_dir = dir.join("out");
    let manifests = shard_ncbin_to_tp2(&src, &out_dir).unwrap();
    for m in &manifests {
        let c = &m.config;
        assert_eq!(c.gdp_n_qk_heads, 12);
        assert_eq!(c.gdp_n_v_heads, 12);
        assert_eq!(c.dsa_n_heads, 8);
        assert_eq!(c.dense_ffn_hidden_dim, 6144);
        assert_eq!(c.moe_expert_hidden_dim, 2048);
        assert_eq!(c.dsa_n_kv_heads, 1);
        assert_eq!(c.dsa_indexer_n_heads, 4);
        assert_eq!(c.dsa_indexer_head_dim, 128);
        assert_eq!(c.moe_num_experts, 512);
        assert_eq!(c.moe_expert_latent_dim, 768);
        assert_eq!(c.hidden_size, 3072);
        assert_eq!(c.vocab_size, 262144);
        assert_eq!(c.blocks.len(), 40);
        assert_eq!(c.hybrid_layer_pattern, cfg.hybrid_layer_pattern);
        assert_eq!(c.num_sublayers, cfg.num_sublayers);
        assert_eq!(c.gdp_qk_head_dim, 128);
        assert_eq!(c.gdp_v_head_dim, 64);
        assert_eq!(c.gdp_conv_kernel, 4);
        assert_eq!(c.gdp_num_householder, 3);
        assert_eq!(m.version, 1);
        assert!(!m.w2_col_major);
        assert_eq!(m.entries.len(), 2);
        // Local derived dims locked by the board.
        assert_eq!(c.gdp_n_qk_heads * c.gdp_qk_head_dim, 1536);
        assert_eq!(
            c.gdp_num_householder * c.gdp_n_qk_heads * c.gdp_qk_head_dim,
            4608
        );
        assert_eq!(
            c.gdp_num_householder * c.gdp_n_v_heads * c.gdp_v_head_dim,
            2304
        );
        assert_eq!(c.gdp_conv_dim(), 8448);
        assert_eq!(c.gdp_output_dim(), 768);
        assert_eq!(c.dsa_n_heads * c.dsa_head_dim, 2048);
        assert_eq!(c.dsa_n_heads * c.dsa_head_dim + 2 * 256, 2560);
        assert_eq!(c.dense_ffn_hidden_dim, 6144);
        assert_eq!(c.moe_expert_hidden_dim, 2048);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unknown_names_and_bad_shapes_fail_closed() {
    let dir = temp_dir("failclosed");
    let cfg = small_config();
    let g = geo(&cfg);

    // Unknown tensor name.
    let bad_name = dir.join("bad_name.ncbin");
    let mut b = NcBinBuilder::create(&bad_name).unwrap();
    push_bytes(&mut b, "mystery_tensor", NcBinDType::F32, vec![4], 1);
    b.finish_with_layout(cfg.clone(), LmHeadQuant::Bf16, false, false)
        .unwrap();
    let err = shard_ncbin_to_tp2(&bad_name, &dir.join("out_bad_name")).unwrap_err();
    assert!(
        matches!(err, WeightsError::InvalidTensor { .. }),
        "got {err:?}"
    );
    assert!(!dir.join("out_bad_name/rank0.ncbin").exists());

    // Unknown block index.
    let bad_block = dir.join("bad_block.ncbin");
    let mut b = NcBinBuilder::create(&bad_block).unwrap();
    push_bytes(&mut b, "b99.gdp.o_norm", NcBinDType::F32, vec![g.out], 2);
    b.finish_with_layout(cfg.clone(), LmHeadQuant::Bf16, false, false)
        .unwrap();
    let err = shard_ncbin_to_tp2(&bad_block, &dir.join("out_bad_block")).unwrap_err();
    assert!(
        matches!(err, WeightsError::InvalidTensor { .. }),
        "got {err:?}"
    );

    // Shardable tensor with unsharded shape must not be silently copied.
    let bad_shape = dir.join("bad_shape.ncbin");
    let mut b = NcBinBuilder::create(&bad_shape).unwrap();
    push_bytes(
        &mut b,
        "b0.gdp.wo.u8",
        NcBinDType::Nvfp4Data,
        vec![g.hidden, g.out / 4],
        3,
    );
    b.finish_with_layout(cfg.clone(), LmHeadQuant::Bf16, false, false)
        .unwrap();
    let err = shard_ncbin_to_tp2(&bad_shape, &dir.join("out_bad_shape")).unwrap_err();
    assert!(
        matches!(err, WeightsError::InvalidTensor { .. }),
        "got {err:?}"
    );

    // Col-major flag mismatch on MoE w2 shape fails closed.
    let (src_ok, _) = build_small_source(&dir, false);
    let bad_flag = dir.join("bad_flag.ncbin");
    let loaded = Loaded::open(&src_ok);
    let mut b = NcBinBuilder::create(&bad_flag).unwrap();
    let e = loaded.entry("b2.moe.w2_u8");
    b.push_tensor(
        "b2.moe.w2_u8",
        e.dtype,
        e.shape.clone(),
        loaded.bytes("b2.moe.w2_u8"),
        1.0,
    )
    .unwrap();
    b.finish_with_layout(cfg.clone(), LmHeadQuant::Bf16, false, true)
        .unwrap();
    let err = shard_ncbin_to_tp2(&bad_flag, &dir.join("out_bad_flag")).unwrap_err();
    assert!(
        matches!(err, WeightsError::InvalidTensor { .. }),
        "got {err:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn full_nvfp4_lm_head_variants_replicate_and_validate() {
    let dir = temp_dir("lmhead");
    let cfg = small_config();
    let g = geo(&cfg);
    let src = dir.join("lmhead.ncbin");
    let mut b = NcBinBuilder::create(&src).unwrap();
    push_bytes(&mut b, "final_norm", NcBinDType::F32, vec![g.hidden], 1);
    push_bytes(
        &mut b,
        "lm_head.fp8_u8",
        NcBinDType::Fp8E4M3,
        vec![g.vocab, g.hidden],
        2,
    );
    push_bytes(
        &mut b,
        "lm_head.fp8_sc",
        NcBinDType::F32,
        vec![g.vocab, g.hidden / FP8_BLOCK_SIZE],
        3,
    );
    push_nvfp4(&mut b, "lm_head_draft.nvfp4", g.vocab, g.hidden, 0.0005, 4);
    b.push_tensor(
        "mtp.norm",
        NcBinDType::F32,
        vec![g.hidden],
        &patterned(g.hidden * 4, 9),
        1.0,
    )
    .unwrap();
    b.finish_with_layout(cfg, LmHeadQuant::Fp8TargetNvfp4Draft, true, false)
        .unwrap();
    let out_dir = dir.join("out");
    let manifests = shard_ncbin_to_tp2(&src, &out_dir).unwrap();
    assert_eq!(manifests[0].entries.len(), 7);
    let src_l = Loaded::open(&src);
    let r0 = Loaded::open(&out_dir.join("rank0.ncbin"));
    let r1 = Loaded::open(&out_dir.join("rank1.ncbin"));
    for name in [
        "final_norm",
        "lm_head.fp8_u8",
        "lm_head.fp8_sc",
        "lm_head_draft.nvfp4.u8",
        "lm_head_draft.nvfp4.sc",
        "lm_head_draft.nvfp4.sc_swz",
        "mtp.norm",
    ] {
        assert_replicated(&src_l, &r0, name);
        assert_replicated(&src_l, &r1, name);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replicated_dense_group_copies_full_dense_bytes_to_both_ranks() {
    let dir = temp_dir("rep_dense");
    let (src_path, cfg) = build_small_source(&dir, false);
    let out_dir = dir.join("out");
    let manifests = shard_ncbin_to_tp2_with_options(
        &src_path,
        &out_dir,
        TpShardOptions {
            replicate_groups: vec!["dense".into()],
            ..TpShardOptions::default()
        },
    )
    .unwrap();
    assert_eq!(manifests[0].tp_replicated_groups, vec!["dense"]);
    assert_eq!(manifests[1].tp_replicated_groups, vec!["dense"]);
    let src = Loaded::open(&src_path);
    let r0 = Loaded::open(&out_dir.join("rank0.ncbin"));
    let r1 = Loaded::open(&out_dir.join("rank1.ncbin"));
    let g = geo(&cfg);
    for out in [&r0, &r1] {
        assert_eq!(out.manifest.tp_replicated_groups, vec!["dense"]);
        assert_eq!(out.manifest.config.dense_ffn_hidden_dim, g.dense / 2);
        assert_eq!(out.manifest.config.moe_expert_hidden_dim, g.inter / 2);
        assert_eq!(out.manifest.config.gdp_n_qk_heads, cfg.gdp_n_qk_heads / 2);
        assert_eq!(out.manifest.config.dsa_n_heads, cfg.dsa_n_heads / 2);
        assert_eq!(out.manifest.entries.len(), src.manifest.entries.len());
        for prefix in ["b1.dense.w1", "b1.dense.w2"] {
            for suffix in ["u8", "sc", "sc_swz"] {
                let name = format!("{prefix}.{suffix}");
                assert_eq!(out.entry(&name).shape, src.entry(&name).shape, "{name}");
                assert_eq!(out.bytes(&name), src.bytes(&name), "{name}");
                assert_eq!(
                    out.entry(&name).tensor_scale.to_bits(),
                    src.entry(&name).tensor_scale.to_bits()
                );
            }
        }
        // Shared group not requested: still sharded to local half shapes.
        assert_eq!(
            out.entry("b2.moe.shared_w1.u8").shape,
            vec![g.inter / 2, g.hidden / 2]
        );
        assert_eq!(
            out.entry("b2.moe.shared_w2.u8").shape,
            vec![g.hidden, g.inter / 4]
        );
        assert_eq!(
            out.entry("mtp.l0.moe.shared_w1.u8").shape,
            vec![g.inter / 2, g.hidden / 2]
        );
        // Other tensors follow existing sharding.
        assert_eq!(out.entry("b0.gdp.wo.u8").shape, vec![g.hidden, g.out / 4]);
        assert_eq!(
            out.entry("b2.moe.w1_u8").shape,
            vec![g.experts, g.inter / 2, g.latent / 2]
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replicated_shared_group_copies_full_shared_bytes_including_mtp() {
    let dir = temp_dir("rep_shared");
    let (src_path, cfg) = build_small_source(&dir, false);
    let out_dir = dir.join("out");
    let manifests = shard_ncbin_to_tp2_with_options(
        &src_path,
        &out_dir,
        TpShardOptions {
            replicate_groups: vec!["shared".into()],
            ..TpShardOptions::default()
        },
    )
    .unwrap();
    assert_eq!(manifests[0].tp_replicated_groups, vec!["shared"]);
    assert_eq!(manifests[1].tp_replicated_groups, vec!["shared"]);
    let src = Loaded::open(&src_path);
    let r0 = Loaded::open(&out_dir.join("rank0.ncbin"));
    let r1 = Loaded::open(&out_dir.join("rank1.ncbin"));
    let g = geo(&cfg);
    for out in [&r0, &r1] {
        assert_eq!(out.manifest.tp_replicated_groups, vec!["shared"]);
        for prefix in [
            "b2.moe.shared_w1",
            "b2.moe.shared_w2",
            "mtp.l0.moe.shared_w1",
            "mtp.l0.moe.shared_w2",
        ] {
            for suffix in ["u8", "sc", "sc_swz"] {
                let name = format!("{prefix}.{suffix}");
                assert_eq!(out.entry(&name).shape, src.entry(&name).shape, "{name}");
                assert_eq!(out.bytes(&name), src.bytes(&name), "{name}");
                assert_eq!(
                    out.entry(&name).tensor_scale.to_bits(),
                    src.entry(&name).tensor_scale.to_bits()
                );
            }
        }
        // Dense group not requested: still sharded.
        assert_eq!(
            out.entry("b1.dense.w1.u8").shape,
            vec![g.dense / 2, g.hidden / 2]
        );
        assert_eq!(
            out.entry("b1.dense.w2.u8").shape,
            vec![g.hidden, g.dense / 4]
        );
        // Routed experts and other MoE tensors still sharded/replicated as before.
        assert_eq!(
            out.entry("b2.moe.w1_u8").shape,
            vec![g.experts, g.inter / 2, g.latent / 2]
        );
        assert_eq!(
            out.entry("mtp.l0.moe.w2_sc").shape,
            vec![g.experts, g.latent, g.inter / 32]
        );
        assert_eq!(out.manifest.config.dense_ffn_hidden_dim, g.dense / 2);
        assert_eq!(out.manifest.config.moe_expert_hidden_dim, g.inter / 2);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replicate_group_parse_both_groups_and_manifest_roundtrip() {
    assert!(parse_tp_replicate_groups("").unwrap().is_empty());
    assert_eq!(parse_tp_replicate_groups("shared").unwrap(), vec!["shared"]);
    assert_eq!(parse_tp_replicate_groups("dense").unwrap(), vec!["dense"]);
    assert_eq!(
        parse_tp_replicate_groups(" dense , shared ").unwrap(),
        vec!["shared", "dense"]
    );
    assert_eq!(
        parse_tp_replicate_groups("SHARED,DENSE,shared").unwrap(),
        vec!["shared", "dense"]
    );
    assert!(parse_tp_replicate_groups("bogus").is_err());
    assert!(TpShardOptions::from_groups_csv("shared,nope").is_err());
    assert_eq!(
        TpShardOptions::from_groups_csv("dense,shared")
            .unwrap()
            .replicate_groups,
        vec!["shared", "dense"]
    );

    let dir = temp_dir("rep_both");
    let (src_path, cfg) = build_small_source(&dir, false);
    let out_dir = dir.join("out");
    let opts = TpShardOptions::from_groups_csv("dense,shared").unwrap();
    let manifests = shard_ncbin_to_tp2_with_options(&src_path, &out_dir, opts).unwrap();
    assert_eq!(manifests[0].tp_replicated_groups, vec!["shared", "dense"]);
    assert_eq!(manifests[1].tp_replicated_groups, vec!["shared", "dense"]);
    let src = Loaded::open(&src_path);
    let g = geo(&cfg);
    for rank in 0..2usize {
        let reopened =
            NcBinReader::open_manifest(out_dir.join(format!("rank{rank}.ncbin"))).unwrap();
        assert_eq!(
            reopened.manifest().tp_replicated_groups,
            vec!["shared".to_string(), "dense".to_string()]
        );
        assert_eq!(reopened.manifest().config.dense_ffn_hidden_dim, g.dense / 2);
        assert_eq!(
            reopened.manifest().config.moe_expert_hidden_dim,
            g.inter / 2
        );
    }
    let r0 = Loaded::open(&out_dir.join("rank0.ncbin"));
    let r1 = Loaded::open(&out_dir.join("rank1.ncbin"));
    for out in [&r0, &r1] {
        for prefix in [
            "b1.dense.w1",
            "b1.dense.w2",
            "b2.moe.shared_w1",
            "b2.moe.shared_w2",
            "mtp.l0.moe.shared_w1",
            "mtp.l0.moe.shared_w2",
        ] {
            for suffix in ["u8", "sc", "sc_swz"] {
                let name = format!("{prefix}.{suffix}");
                assert_eq!(out.entry(&name).shape, src.entry(&name).shape, "{name}");
                assert_eq!(out.bytes(&name), src.bytes(&name), "{name}");
            }
        }
        assert_eq!(out.manifest.entries.len(), src.manifest.entries.len());
    }

    // Old manifest JSON without tp_replicated_groups defaults to empty.
    let mut val = serde_json::to_value(src.manifest.clone()).unwrap();
    val.as_object_mut().unwrap().remove("tp_replicated_groups");
    let parsed: NcBinManifest = serde_json::from_value(val).unwrap();
    assert!(parsed.tp_replicated_groups.is_empty());
    let mut legacy_roundtrip = serde_json::to_value(&parsed).unwrap();
    legacy_roundtrip
        .as_object_mut()
        .unwrap()
        .remove("tp_replicated_groups");
    let parsed_again: NcBinManifest = serde_json::from_value(legacy_roundtrip).unwrap();
    assert!(parsed_again.tp_replicated_groups.is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_replicate_groups_flag_parses_and_sets_manifest() {
    let dir = temp_dir("cli_groups");
    let (src_path, _cfg) = build_small_source(&dir, false);

    let out_dir = dir.join("cli_out");
    let output = Command::new(env!("CARGO_BIN_EXE_pack_ncbin_tp"))
        .arg("--src")
        .arg(&src_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .arg("--replicate-groups")
        .arg("dense,shared")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("PACKED TP2 OK:"), "{stdout}");
    assert!(
        stdout.contains("tp_replicated_groups=[shared, dense]"),
        "{stdout}"
    );
    for rank in 0..2usize {
        let m = NcBinReader::open_manifest(out_dir.join(format!("rank{rank}.ncbin"))).unwrap();
        assert_eq!(m.manifest().tp_replicated_groups, vec!["shared", "dense"]);
    }

    let out_empty = dir.join("cli_empty");
    let output_empty = Command::new(env!("CARGO_BIN_EXE_pack_ncbin_tp"))
        .arg("--src")
        .arg(&src_path)
        .arg("--out-dir")
        .arg(&out_empty)
        .arg("--replicate-groups=")
        .output()
        .unwrap();
    assert!(
        output_empty.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output_empty.stderr)
    );
    let stdout_empty = String::from_utf8_lossy(&output_empty.stdout);
    assert!(
        stdout_empty.contains("tp_replicated_groups=[(none)]"),
        "{stdout_empty}"
    );
    let m_empty = NcBinReader::open_manifest(out_empty.join("rank0.ncbin")).unwrap();
    assert!(m_empty.manifest().tp_replicated_groups.is_empty());

    let out_bad = dir.join("cli_bad");
    let output_bad = Command::new(env!("CARGO_BIN_EXE_pack_ncbin_tp"))
        .arg("--src")
        .arg(&src_path)
        .arg("--out-dir")
        .arg(&out_bad)
        .arg("--replicate-groups")
        .arg("bogus")
        .output()
        .unwrap();
    assert!(!output_bad.status.success());
    assert!(!out_bad.join("rank0.ncbin").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replicated_dense_group_rejects_unexpected_source_shape_and_bad_option() {
    let dir = temp_dir("rep_bad_shape");
    let cfg = small_config();
    let g = geo(&cfg);
    let src = dir.join("bad_dense_shape.ncbin");
    let mut b = NcBinBuilder::create(&src).unwrap();
    // Local half shape supplied where full source shape is required.
    push_bytes(
        &mut b,
        "b1.dense.w1.u8",
        NcBinDType::Nvfp4Data,
        vec![g.dense / 2, g.hidden / 2],
        5,
    );
    b.finish_with_layout(cfg.clone(), LmHeadQuant::Bf16, false, false)
        .unwrap();
    let out_dir = dir.join("out");
    let err = shard_ncbin_to_tp2_with_options(
        &src,
        &out_dir,
        TpShardOptions {
            replicate_groups: vec!["dense".into()],
            ..TpShardOptions::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(err, WeightsError::InvalidTensor { .. }),
        "got {err:?}"
    );
    assert!(!out_dir.join("rank0.ncbin").exists());

    // Unknown group passed through the Rust API must also fail closed.
    let (good_src, _) = build_small_source(&dir, false);
    let out_bad_opt = dir.join("out_bad_opt");
    let err = shard_ncbin_to_tp2_with_options(
        &good_src,
        &out_bad_opt,
        TpShardOptions {
            replicate_groups: vec!["bogus".into()],
            ..TpShardOptions::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(err, WeightsError::InvalidTensor { .. }),
        "got {err:?}"
    );
    assert!(!out_bad_opt.join("rank0.ncbin").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replicated_gdp_wo_group_copies_full_gdp_wo_bytes_to_both_ranks() {
    let dir = temp_dir("rep_gdp_wo");
    let (src_path, cfg) = build_small_source(&dir, false);
    let out_dir = dir.join("out");
    let manifests = shard_ncbin_to_tp2_with_options(
        &src_path,
        &out_dir,
        TpShardOptions {
            replicate_groups: vec!["gdp_wo".into()],
            ..TpShardOptions::default()
        },
    )
    .unwrap();
    assert_eq!(manifests[0].tp_replicated_groups, vec!["gdp_wo"]);
    assert_eq!(manifests[1].tp_replicated_groups, vec!["gdp_wo"]);
    let src = Loaded::open(&src_path);
    let r0 = Loaded::open(&out_dir.join("rank0.ncbin"));
    let r1 = Loaded::open(&out_dir.join("rank1.ncbin"));
    let g = geo(&cfg);
    for out in [&r0, &r1] {
        assert_eq!(out.manifest.tp_replicated_groups, vec!["gdp_wo"]);
        assert_eq!(out.manifest.config.gdp_n_qk_heads, cfg.gdp_n_qk_heads / 2);
        assert_eq!(out.manifest.config.gdp_n_v_heads, cfg.gdp_n_v_heads / 2);
        for suffix in ["u8", "sc", "sc_swz"] {
            let name = format!("b0.gdp.wo.{suffix}");
            assert_eq!(out.entry(&name).shape, src.entry(&name).shape, "{name}");
            assert_eq!(out.bytes(&name), src.bytes(&name), "{name}");
            assert_eq!(
                out.entry(&name).tensor_scale.to_bits(),
                src.entry(&name).tensor_scale.to_bits()
            );
        }
        assert_eq!(
            out.entry("b0.gdp.wo.u8").shape,
            vec![g.hidden, g.out / 2]
        );
        // Other groups remain sharded at local shapes.
        assert_eq!(
            out.entry("b3.dsa.wo.u8").shape,
            vec![g.hidden, g.dsa_q / 4]
        );
        assert_eq!(
            out.entry("mtp.l0.dsa.wo.u8").shape,
            vec![g.hidden, g.dsa_q / 4]
        );
        assert_eq!(
            out.entry("b1.dense.w1.u8").shape,
            vec![g.dense / 2, g.hidden / 2]
        );
        assert_eq!(
            out.entry("b2.moe.shared_w1.u8").shape,
            vec![g.inter / 2, g.hidden / 2]
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replicated_dsa_wo_group_copies_full_dsa_wo_including_mtp_bytes_to_both_ranks() {
    let dir = temp_dir("rep_dsa_wo");
    let (src_path, cfg) = build_small_source(&dir, false);
    let out_dir = dir.join("out");
    let manifests = shard_ncbin_to_tp2_with_options(
        &src_path,
        &out_dir,
        TpShardOptions {
            replicate_groups: vec!["dsa_wo".into()],
            ..TpShardOptions::default()
        },
    )
    .unwrap();
    assert_eq!(manifests[0].tp_replicated_groups, vec!["dsa_wo"]);
    assert_eq!(manifests[1].tp_replicated_groups, vec!["dsa_wo"]);
    let src = Loaded::open(&src_path);
    let r0 = Loaded::open(&out_dir.join("rank0.ncbin"));
    let r1 = Loaded::open(&out_dir.join("rank1.ncbin"));
    let g = geo(&cfg);
    for out in [&r0, &r1] {
        assert_eq!(out.manifest.tp_replicated_groups, vec!["dsa_wo"]);
        assert_eq!(out.manifest.config.dsa_n_heads, cfg.dsa_n_heads / 2);
        for prefix in ["b3.dsa.wo", "mtp.l0.dsa.wo"] {
            for suffix in ["u8", "sc", "sc_swz"] {
                let name = format!("{prefix}.{suffix}");
                assert_eq!(out.entry(&name).shape, src.entry(&name).shape, "{name}");
                assert_eq!(out.bytes(&name), src.bytes(&name), "{name}");
                assert_eq!(
                    out.entry(&name).tensor_scale.to_bits(),
                    src.entry(&name).tensor_scale.to_bits()
                );
            }
            assert_eq!(
                out.entry(&format!("{prefix}.u8")).shape,
                vec![g.hidden, g.dsa_q / 2]
            );
        }
        // GDP wo and dense/shared remain sharded at local shapes.
        assert_eq!(
            out.entry("b0.gdp.wo.u8").shape,
            vec![g.hidden, g.out / 4]
        );
        assert_eq!(
            out.entry("b1.dense.w1.u8").shape,
            vec![g.dense / 2, g.hidden / 2]
        );
        assert_eq!(
            out.entry("b2.moe.shared_w1.u8").shape,
            vec![g.inter / 2, g.hidden / 2]
        );
        // DSA wqkv row slicing unchanged.
        assert_eq!(
            out.entry("b3.dsa.wqkv.u8").shape,
            vec![g.dsa_q / 2 + g.dsa_k + g.dsa_v, g.hidden / 2]
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn replicate_group_parse_all_four_and_roundtrip_with_fail_closed() {
    assert_eq!(
        parse_tp_replicate_groups("shared,dense,gdp_wo,dsa_wo").unwrap(),
        vec!["shared", "dense", "gdp_wo", "dsa_wo"]
    );
    assert_eq!(
        parse_tp_replicate_groups("DSA_WO, gdp_wo").unwrap(),
        vec!["gdp_wo", "dsa_wo"]
    );
    assert_eq!(
        parse_tp_replicate_groups("dsa_wo,shared,dense,gdp_wo,shared").unwrap(),
        vec!["shared", "dense", "gdp_wo", "dsa_wo"]
    );
    assert!(parse_tp_replicate_groups("gdp").is_err());
    assert!(parse_tp_replicate_groups("wo").is_err());
    assert!(TpShardOptions::from_groups_csv("shared,gdp_wo,unknown").is_err());

    let dir = temp_dir("rep_all_four");
    let (src_path, cfg) = build_small_source(&dir, false);
    let out_dir = dir.join("out");
    let opts = TpShardOptions::from_groups_csv("dsa_wo,shared,dense,gdp_wo").unwrap();
    let manifests = shard_ncbin_to_tp2_with_options(&src_path, &out_dir, opts).unwrap();
    let expected_groups = vec!["shared", "dense", "gdp_wo", "dsa_wo"];
    assert_eq!(manifests[0].tp_replicated_groups, expected_groups);
    assert_eq!(manifests[1].tp_replicated_groups, expected_groups);
    let src = Loaded::open(&src_path);
    let r0 = Loaded::open(&out_dir.join("rank0.ncbin"));
    let r1 = Loaded::open(&out_dir.join("rank1.ncbin"));
    let g = geo(&cfg);
    for rank in 0..2usize {
        let reopened =
            NcBinReader::open_manifest(out_dir.join(format!("rank{rank}.ncbin"))).unwrap();
        let m = reopened.manifest();
        assert_eq!(
            m.tp_replicated_groups,
            vec![
                "shared".to_string(),
                "dense".to_string(),
                "gdp_wo".to_string(),
                "dsa_wo".to_string()
            ]
        );
        assert_eq!(m.config.gdp_n_qk_heads, cfg.gdp_n_qk_heads / 2);
        assert_eq!(m.config.gdp_n_v_heads, cfg.gdp_n_v_heads / 2);
        assert_eq!(m.config.dsa_n_heads, cfg.dsa_n_heads / 2);
        assert_eq!(m.config.dense_ffn_hidden_dim, g.dense / 2);
        assert_eq!(m.config.moe_expert_hidden_dim, g.inter / 2);
    }
    for out in [&r0, &r1] {
        for prefix in [
            "b1.dense.w1",
            "b1.dense.w2",
            "b2.moe.shared_w1",
            "b2.moe.shared_w2",
            "mtp.l0.moe.shared_w1",
            "mtp.l0.moe.shared_w2",
            "b0.gdp.wo",
            "b3.dsa.wo",
            "mtp.l0.dsa.wo",
        ] {
            for suffix in ["u8", "sc", "sc_swz"] {
                let name = format!("{prefix}.{suffix}");
                assert_eq!(out.entry(&name).shape, src.entry(&name).shape, "{name}");
                assert_eq!(out.bytes(&name), src.bytes(&name), "{name}");
            }
        }
        assert_eq!(out.manifest.entries.len(), src.manifest.entries.len());
    }

    // Full source shapes are required even when the group is replicated.
    let bad_gdp = dir.join("bad_gdp_wo.ncbin");
    let mut b = NcBinBuilder::create(&bad_gdp).unwrap();
    push_bytes(
        &mut b,
        "b0.gdp.wo.u8",
        NcBinDType::Nvfp4Data,
        vec![g.hidden, g.out / 4],
        5,
    );
    b.finish_with_layout(cfg.clone(), LmHeadQuant::Bf16, false, false)
        .unwrap();
    let err = shard_ncbin_to_tp2_with_options(
        &bad_gdp,
        &dir.join("out_bad_gdp"),
        TpShardOptions {
            replicate_groups: vec!["gdp_wo".into()],
            ..TpShardOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, WeightsError::InvalidTensor { .. }), "got {err:?}");

    let bad_dsa = dir.join("bad_dsa_wo.ncbin");
    let mut b = NcBinBuilder::create(&bad_dsa).unwrap();
    push_bytes(
        &mut b,
        "mtp.l0.dsa.wo.u8",
        NcBinDType::Nvfp4Data,
        vec![g.hidden, g.dsa_q / 4],
        6,
    );
    b.finish_with_layout(cfg.clone(), LmHeadQuant::Bf16, false, false)
        .unwrap();
    let err = shard_ncbin_to_tp2_with_options(
        &bad_dsa,
        &dir.join("out_bad_dsa"),
        TpShardOptions {
            replicate_groups: vec!["dsa_wo".into()],
            ..TpShardOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, WeightsError::InvalidTensor { .. }), "got {err:?}");
    let _ = fs::remove_dir_all(&dir);
}

fn dequant_nvfp4_mat(u8_bytes: &[u8], sc_bytes: &[u8], rows: usize, cols: usize, ts: f32) -> Vec<f32> {
    use nemochonk_weights::quant::{Nvfp4Matrix, dequantize_nvfp4_to_f32};
    dequantize_nvfp4_to_f32(&Nvfp4Matrix {
        rows,
        cols,
        data: u8_bytes.to_vec(),
        scales: sc_bytes.to_vec(),
        tensor_scale: ts,
    })
}

fn matvec_f32(mat: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), cols);
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += mat[r * cols + c] * x[c];
        }
        y[r] = acc;
    }
    y
}

fn clamped_relu2(v: f32) -> f32 {
    if v <= 0.0 {
        0.0
    } else {
        (v * v).min(256.0)
    }
}

fn max_rel_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1.0))
        .fold(0.0f32, f32::max)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn build_fp8_lm_head_source(dir: &Path, vocab: usize) -> (PathBuf, NemoChonkConfig) {
    let mut cfg = small_config();
    cfg.vocab_size = vocab;
    let g = geo(&cfg);
    let src = dir.join("fp8_lmhead.ncbin");
    let mut b = NcBinBuilder::create(&src).unwrap();
    push_bytes(
        &mut b,
        "tok_embeddings",
        NcBinDType::Bf16,
        vec![g.vocab, g.hidden],
        1,
    );
    push_bytes(&mut b, "final_norm", NcBinDType::F32, vec![g.hidden], 2);
    push_bytes(
        &mut b,
        "lm_head.fp8_u8",
        NcBinDType::Fp8E4M3,
        vec![g.vocab, g.hidden],
        3,
    );
    push_bytes(
        &mut b,
        "lm_head.fp8_sc",
        NcBinDType::F32,
        vec![g.vocab, g.hidden / FP8_BLOCK_SIZE],
        4,
    );
    push_nvfp4(&mut b, "lm_head_draft.nvfp4", g.vocab, g.hidden, 0.25, 5);
    push_moe_block(&mut b, "b2.moe", &g, g.hidden, false, true, 50);
    push_moe_block(&mut b, "mtp.l0.moe", &g, g.hidden, false, false, 90);
    b.finish_with_layout(cfg.clone(), LmHeadQuant::Fp8TargetNvfp4Draft, true, false)
        .unwrap();
    (src, cfg)
}

#[test]
fn pretranspose_w2_matches_full_transpose_byte_for_byte_and_sets_flag() {
    use nemochonk_weights::quant::transpose_w2_nvfp4_col_major;

    let dir = temp_dir("pretrans_w2");
    let (src_path, cfg) = build_small_source(&dir, false);
    let out_dir = dir.join("out");
    let opts = TpShardOptions {
        pretranspose_w2: true,
        ..TpShardOptions::default()
    };
    let manifests = shard_ncbin_to_tp2_with_options(&src_path, &out_dir, opts).unwrap();
    assert!(manifests.iter().all(|m| m.w2_col_major));

    let src = Loaded::open(&src_path);
    let r0 = Loaded::open(&out_dir.join("rank0.ncbin"));
    let r1 = Loaded::open(&out_dir.join("rank1.ncbin"));
    let g = geo(&cfg);

    for prefix in ["b2.moe", "mtp.l0.moe"] {
        let w2_u8 = src.bytes(&format!("{prefix}.w2_u8"));
        let w2_sc = src.bytes(&format!("{prefix}.w2_sc"));
        let e_u8_src = g.latent * (g.inter / 2);
        let e_sc_src = g.latent * (g.inter / NVFP4_GROUP_SIZE);
        let e_u8_tr = g.inter * (g.latent / 2);
        let e_sc_tr = g.inter * (g.latent / NVFP4_GROUP_SIZE);
        let mut full_tr_u8 = vec![0u8; g.experts * e_u8_tr];
        let mut full_tr_sc = vec![0u8; g.experts * e_sc_tr];
        for e in 0..g.experts {
            let (tu, ts) = transpose_w2_nvfp4_col_major(
                &w2_u8[e * e_u8_src..(e + 1) * e_u8_src],
                &w2_sc[e * e_sc_src..(e + 1) * e_sc_src],
                g.latent,
                g.inter,
            )
            .unwrap();
            full_tr_u8[e * e_u8_tr..(e + 1) * e_u8_tr].copy_from_slice(&tu);
            full_tr_sc[e * e_sc_tr..(e + 1) * e_sc_tr].copy_from_slice(&ts);
        }
        for rank in 0..2usize {
            let out = if rank == 0 { &r0 } else { &r1 };
            assert_eq!(
                out.entry(&format!("{prefix}.w2_u8")).shape,
                vec![g.experts, g.inter / 2, g.latent / 2]
            );
            assert_eq!(
                out.bytes(&format!("{prefix}.w2_u8")),
                expert_row_half(&full_tr_u8, g.experts, g.inter, g.latent / 2, rank).as_slice()
            );
            assert_eq!(
                out.bytes(&format!("{prefix}.w2_sc")),
                expert_row_half(
                    &full_tr_sc,
                    g.experts,
                    g.inter,
                    g.latent / NVFP4_GROUP_SIZE,
                    rank
                )
                .as_slice()
            );
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn shard_lm_head_contiguous_and_striped_and_latent_up_match_exact_cpu_reference() {
    use nemochonk_weights::tp_shard::lm_head_local_to_global;

    let dir = temp_dir("lmhead_shard");
    let vocab = 512usize;
    let (src_path, cfg) = build_fp8_lm_head_source(&dir, vocab);
    let src = Loaded::open(&src_path);
    let g = geo(&cfg);

    // 1. Contiguous V/2 + shard_latent_up
    let out_contig = dir.join("contig");
    shard_ncbin_to_tp2_with_options(
        &src_path,
        &out_contig,
        TpShardOptions {
            shard_lm_head: true,
            lm_head_stripe_rows: 0,
            shard_latent_up: true,
            ..TpShardOptions::default()
        },
    )
    .unwrap();
    let c0 = Loaded::open(&out_contig.join("rank0.ncbin"));
    let c1 = Loaded::open(&out_contig.join("rank1.ncbin"));
    assert_eq!(c0.manifest.config.vocab_size, vocab);
    assert_eq!(c0.manifest.tp_lm_head_stripe_rows, 0);
    assert_eq!(c1.manifest.tp_lm_head_stripe_rows, 0);
    assert_eq!(c0.entry("lm_head.fp8_u8").shape, vec![vocab / 2, g.hidden]);
    assert_eq!(
        c0.entry("lm_head.fp8_sc").shape,
        vec![vocab / 2, g.hidden / FP8_BLOCK_SIZE]
    );
    assert_eq!(
        c0.entry("lm_head_draft.nvfp4.u8").shape,
        vec![vocab / 2, g.hidden / 2]
    );
    assert_eq!(c0.bytes("tok_embeddings"), src.bytes("tok_embeddings"));
    let half_u8 = (vocab / 2) * g.hidden;
    assert_eq!(c0.bytes("lm_head.fp8_u8"), &src.bytes("lm_head.fp8_u8")[..half_u8]);
    assert_eq!(c1.bytes("lm_head.fp8_u8"), &src.bytes("lm_head.fp8_u8")[half_u8..]);
    let half_sc = (vocab / 2) * (g.hidden / FP8_BLOCK_SIZE) * 4;
    assert_eq!(c0.bytes("lm_head.fp8_sc"), &src.bytes("lm_head.fp8_sc")[..half_sc]);
    assert_eq!(c1.bytes("lm_head.fp8_sc"), &src.bytes("lm_head.fp8_sc")[half_sc..]);

    // Check latent_up col-half sharding + exact R0 + R1 == Unsharded matvec parity.
    for prefix in ["b2.moe.latent_up", "mtp.l0.moe.latent_up"] {
        assert_eq!(
            c0.entry(&format!("{prefix}.u8")).shape,
            vec![g.hidden, g.latent / 4]
        );
        let ts = src.entry(&format!("{prefix}.u8")).tensor_scale;
        let full_w = dequant_nvfp4_mat(
            src.bytes(&format!("{prefix}.u8")),
            src.bytes(&format!("{prefix}.sc")),
            g.hidden,
            g.latent,
            ts,
        );
        let w0 = dequant_nvfp4_mat(
            c0.bytes(&format!("{prefix}.u8")),
            c0.bytes(&format!("{prefix}.sc")),
            g.hidden,
            g.latent / 2,
            ts,
        );
        let w1 = dequant_nvfp4_mat(
            c1.bytes(&format!("{prefix}.u8")),
            c1.bytes(&format!("{prefix}.sc")),
            g.hidden,
            g.latent / 2,
            ts,
        );
        let x: Vec<f32> = (0..g.latent).map(|i| (i as f32 - 12.0) * 0.1).collect();
        let y_ref = matvec_f32(&full_w, g.hidden, g.latent, &x);
        let y0 = matvec_f32(&w0, g.hidden, g.latent / 2, &x[..g.latent / 2]);
        let y1 = matvec_f32(&w1, g.hidden, g.latent / 2, &x[g.latent / 2..]);
        let y_sum: Vec<f32> = y0.iter().zip(&y1).map(|(a, b)| a + b).collect();
        assert!(max_abs_diff(&y_ref, &y_sum) < 1e-4, "{prefix} mismatch");
        let swz0 = swizzle_nvfp4_scales_128x4(
            c0.bytes(&format!("{prefix}.sc")),
            g.hidden,
            g.latent / 32,
        );
        assert_eq!(c0.bytes(&format!("{prefix}.sc_swz")), swz0.as_slice());
    }

    // 2. Striped S=128 splits shortlist [0..128) and [0..256) 50/50 and reconstructs bit-for-bit.
    let out_stripe = dir.join("stripe128");
    shard_ncbin_to_tp2_with_options(
        &src_path,
        &out_stripe,
        TpShardOptions {
            shard_lm_head: true,
            lm_head_stripe_rows: 128,
            ..TpShardOptions::default()
        },
    )
    .unwrap();
    let s0 = Loaded::open(&out_stripe.join("rank0.ncbin"));
    let s1 = Loaded::open(&out_stripe.join("rank1.ncbin"));
    assert_eq!(s0.manifest.tp_lm_head_stripe_rows, 128);
    assert_eq!(s1.manifest.tp_lm_head_stripe_rows, 128);
    let src_fp8 = src.bytes("lm_head.fp8_u8");
    let src_fp8_sc = src.bytes("lm_head.fp8_sc");
    let src_dr = src.bytes("lm_head_draft.nvfp4.u8");
    let src_dr_sc = src.bytes("lm_head_draft.nvfp4.sc");
    let mut shortlist_seen = [0usize; 2];
    for (rank, out) in [(0usize, &s0), (1usize, &s1)] {
        let local_fp8 = out.bytes("lm_head.fp8_u8");
        let local_fp8_sc = out.bytes("lm_head.fp8_sc");
        let local_dr = out.bytes("lm_head_draft.nvfp4.u8");
        let local_dr_sc = out.bytes("lm_head_draft.nvfp4.sc");
        for local_r in 0..(vocab / 2) {
            let global_r = lm_head_local_to_global(local_r, rank, vocab / 2, 128);
            if global_r < 256 {
                shortlist_seen[rank] += 1;
            }
            assert_eq!(
                &local_fp8[local_r * g.hidden..(local_r + 1) * g.hidden],
                &src_fp8[global_r * g.hidden..(global_r + 1) * g.hidden]
            );
            let sc_rb = (g.hidden / FP8_BLOCK_SIZE) * 4;
            assert_eq!(
                &local_fp8_sc[local_r * sc_rb..(local_r + 1) * sc_rb],
                &src_fp8_sc[global_r * sc_rb..(global_r + 1) * sc_rb]
            );
            let dr_rb = g.hidden / 2;
            assert_eq!(
                &local_dr[local_r * dr_rb..(local_r + 1) * dr_rb],
                &src_dr[global_r * dr_rb..(global_r + 1) * dr_rb]
            );
            let dr_sc_rb = g.hidden / NVFP4_GROUP_SIZE;
            assert_eq!(
                &local_dr_sc[local_r * dr_sc_rb..(local_r + 1) * dr_sc_rb],
                &src_dr_sc[global_r * dr_sc_rb..(global_r + 1) * dr_sc_rb]
            );
        }
        let swz = swizzle_nvfp4_scales_128x4(local_dr_sc, vocab / 2, g.hidden / NVFP4_GROUP_SIZE);
        assert_eq!(out.bytes("lm_head_draft.nvfp4.sc_swz"), swz.as_slice());
    }
    assert_eq!(shortlist_seen, [128, 128]);

    // Invalid stripe fails closed.
    let err = shard_ncbin_to_tp2_with_options(
        &src_path,
        &dir.join("bad_stripe"),
        TpShardOptions {
            shard_lm_head: true,
            lm_head_stripe_rows: 192,
            ..TpShardOptions::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, WeightsError::CorruptImage(_)), "got {err:?}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn megatron_tp2_numerical_parity_dense_shared_wo_and_moe() {
    let dir = temp_dir("megatron_parity");
    let (src_path, cfg) = build_small_source(&dir, false);
    let out_dir = dir.join("out");
    shard_ncbin_to_tp2_with_options(
        &src_path,
        &out_dir,
        TpShardOptions {
            shard_lm_head: true,
            lm_head_stripe_rows: 0,
            shard_latent_up: true,
            pretranspose_w2: true,
            ..TpShardOptions::default()
        },
    )
    .unwrap();
    let src = Loaded::open(&src_path);
    let r0 = Loaded::open(&out_dir.join("rank0.ncbin"));
    let r1 = Loaded::open(&out_dir.join("rank1.ncbin"));
    let g = geo(&cfg);
    let x: Vec<f32> = (0..g.hidden).map(|i| ((i as f32) - 15.5) * 0.05).collect();

    // Dense FFN: W2_0 @ act(W1_0 @ x) + W2_1 @ act(W1_1 @ x) == W2 @ act(W1 @ x).
    let ts1 = src.entry("b1.dense.w1.u8").tensor_scale;
    let ts2 = src.entry("b1.dense.w2.u8").tensor_scale;
    let fw1 = dequant_nvfp4_mat(src.bytes("b1.dense.w1.u8"), src.bytes("b1.dense.w1.sc"), g.dense, g.hidden, ts1);
    let fw2 = dequant_nvfp4_mat(src.bytes("b1.dense.w2.u8"), src.bytes("b1.dense.w2.sc"), g.hidden, g.dense, ts2);
    let h_ref: Vec<f32> = matvec_f32(&fw1, g.dense, g.hidden, &x).into_iter().map(clamped_relu2).collect();
    let y_ref = matvec_f32(&fw2, g.hidden, g.dense, &h_ref);
    let mut y_tp2 = vec![0.0f32; g.hidden];
    for out in [&r0, &r1] {
        let lw1 = dequant_nvfp4_mat(out.bytes("b1.dense.w1.u8"), out.bytes("b1.dense.w1.sc"), g.dense / 2, g.hidden, ts1);
        let lw2 = dequant_nvfp4_mat(out.bytes("b1.dense.w2.u8"), out.bytes("b1.dense.w2.sc"), g.hidden, g.dense / 2, ts2);
        let lh: Vec<f32> = matvec_f32(&lw1, g.dense / 2, g.hidden, &x).into_iter().map(clamped_relu2).collect();
        let ly = matvec_f32(&lw2, g.hidden, g.dense / 2, &lh);
        for (dst, v) in y_tp2.iter_mut().zip(ly) {
            *dst += v;
        }
    }
    assert!(
        max_rel_diff(&y_ref, &y_tp2) < 1e-5,
        "dense rel_diff={} abs_diff={}",
        max_rel_diff(&y_ref, &y_tp2),
        max_abs_diff(&y_ref, &y_tp2)
    );

    // Shared + latent_up fused single all-reduce parity.
    let z: Vec<f32> = (0..g.latent).map(|i| ((i as f32) - 16.0) * 0.04).collect();
    let sw1_ts = src.entry("b2.moe.shared_w1.u8").tensor_scale;
    let sw2_ts = src.entry("b2.moe.shared_w2.u8").tensor_scale;
    let lu_ts = src.entry("b2.moe.latent_up.u8").tensor_scale;
    let fsw1 = dequant_nvfp4_mat(src.bytes("b2.moe.shared_w1.u8"), src.bytes("b2.moe.shared_w1.sc"), g.inter, g.hidden, sw1_ts);
    let fsw2 = dequant_nvfp4_mat(src.bytes("b2.moe.shared_w2.u8"), src.bytes("b2.moe.shared_w2.sc"), g.hidden, g.inter, sw2_ts);
    let flu = dequant_nvfp4_mat(src.bytes("b2.moe.latent_up.u8"), src.bytes("b2.moe.latent_up.sc"), g.hidden, g.latent, lu_ts);
    let sh_ref: Vec<f32> = matvec_f32(&fsw1, g.inter, g.hidden, &x).into_iter().map(clamped_relu2).collect();
    let sy_ref = matvec_f32(&fsw2, g.hidden, g.inter, &sh_ref);
    let ly_ref = matvec_f32(&flu, g.hidden, g.latent, &z);
    let combined_ref: Vec<f32> = sy_ref.iter().zip(&ly_ref).map(|(a, b)| a + b).collect();
    let mut combined_tp2 = vec![0.0f32; g.hidden];
    for (rank, out) in [&r0, &r1].into_iter().enumerate() {
        let lsw1 = dequant_nvfp4_mat(out.bytes("b2.moe.shared_w1.u8"), out.bytes("b2.moe.shared_w1.sc"), g.inter / 2, g.hidden, sw1_ts);
        let lsw2 = dequant_nvfp4_mat(out.bytes("b2.moe.shared_w2.u8"), out.bytes("b2.moe.shared_w2.sc"), g.hidden, g.inter / 2, sw2_ts);
        let llu = dequant_nvfp4_mat(out.bytes("b2.moe.latent_up.u8"), out.bytes("b2.moe.latent_up.sc"), g.hidden, g.latent / 2, lu_ts);
        let lsh: Vec<f32> = matvec_f32(&lsw1, g.inter / 2, g.hidden, &x).into_iter().map(clamped_relu2).collect();
        let lsy = matvec_f32(&lsw2, g.hidden, g.inter / 2, &lsh);
        let z_slice = &z[rank * (g.latent / 2)..(rank + 1) * (g.latent / 2)];
        let lly = matvec_f32(&llu, g.hidden, g.latent / 2, z_slice);
        for i in 0..g.hidden {
            combined_tp2[i] += lsy[i] + lly[i];
        }
    }
    assert!(
        max_rel_diff(&combined_ref, &combined_tp2) < 1e-5,
        "shared+latent_up rel_diff={} abs_diff={}",
        max_rel_diff(&combined_ref, &combined_tp2),
        max_abs_diff(&combined_ref, &combined_tp2)
    );

    // MoE routed experts (inter/2 across all experts, pretransposed col-major W2):
    // build finite NVFP4 weights so FP8 scale byte 0x7F/0xFF NaNs do not pollute cosine.
    {
        use nemochonk_weights::quant::quantize_f32_to_nvfp4;
        let m_dir = dir.join("moe_finite");
        fs::create_dir_all(&m_dir).unwrap();
        let m_src = m_dir.join("single.ncbin");
        let mut mb = NcBinBuilder::create(&m_src).unwrap();
        let mut state: u64 = 0xfeed_face_cafe_babe;
        let mut next_f32 = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((state >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0) * 0.4
        };
        let mut w1_u8 = Vec::new();
        let mut w1_sc = Vec::new();
        let mut w2_u8 = Vec::new();
        let mut w2_sc = Vec::new();
        let mut w1_ts = Vec::new();
        let mut w2_ts = Vec::new();
        for _ in 0..g.experts {
            let v1: Vec<f32> = (0..g.inter * g.latent).map(|_| next_f32()).collect();
            let q1 = quantize_f32_to_nvfp4(&v1, g.inter, g.latent).unwrap();
            w1_u8.extend_from_slice(&q1.data);
            w1_sc.extend_from_slice(&q1.scales);
            w1_ts.push(q1.tensor_scale);
            let v2: Vec<f32> = (0..g.latent * g.inter).map(|_| next_f32()).collect();
            let q2 = quantize_f32_to_nvfp4(&v2, g.latent, g.inter).unwrap();
            w2_u8.extend_from_slice(&q2.data);
            w2_sc.extend_from_slice(&q2.scales);
            w2_ts.push(q2.tensor_scale);
        }
        mb.push_tensor("b2.moe.w1_u8", NcBinDType::Nvfp4Data, vec![g.experts, g.inter, g.latent / 2], &w1_u8, 1.0).unwrap();
        mb.push_tensor("b2.moe.w1_sc", NcBinDType::Nvfp4ScalesLinear, vec![g.experts, g.inter, g.latent / NVFP4_GROUP_SIZE], &w1_sc, 1.0).unwrap();
        mb.push_tensor("b2.moe.w1_ts", NcBinDType::F32, vec![g.experts], bytemuck::cast_slice(&w1_ts), 1.0).unwrap();
        mb.push_tensor("b2.moe.w2_u8", NcBinDType::Nvfp4Data, vec![g.experts, g.latent, g.inter / 2], &w2_u8, 1.0).unwrap();
        mb.push_tensor("b2.moe.w2_sc", NcBinDType::Nvfp4ScalesLinear, vec![g.experts, g.latent, g.inter / NVFP4_GROUP_SIZE], &w2_sc, 1.0).unwrap();
        mb.push_tensor("b2.moe.w2_ts", NcBinDType::F32, vec![g.experts], bytemuck::cast_slice(&w2_ts), 1.0).unwrap();
        mb.finish_with_layout(cfg.clone(), LmHeadQuant::Bf16, false, false).unwrap();

        let m_out = m_dir.join("out");
        shard_ncbin_to_tp2_with_options(
            &m_src,
            &m_out,
            TpShardOptions {
                pretranspose_w2: true,
                ..TpShardOptions::default()
            },
        )
        .unwrap();
        let mr0 = Loaded::open(&m_out.join("rank0.ncbin"));
        let mr1 = Loaded::open(&m_out.join("rank1.ncbin"));
        let e_w1_u8 = g.inter * (g.latent / 2);
        let e_w1_sc = g.inter * (g.latent / NVFP4_GROUP_SIZE);
        let e_w2_u8 = g.latent * (g.inter / 2);
        let e_w2_sc = g.latent * (g.inter / NVFP4_GROUP_SIZE);
        let er_w1_u8 = (g.inter / 2) * (g.latent / 2);
        let er_w1_sc = (g.inter / 2) * (g.latent / NVFP4_GROUP_SIZE);
        let mut moe_ref = vec![0.0f32; g.latent];
        let mut moe_tp2 = vec![0.0f32; g.latent];
        for &(eid, wt) in &[(0usize, 0.35f32), (2usize, 0.65f32)] {
            let ew1 = dequant_nvfp4_mat(
                &w1_u8[eid * e_w1_u8..(eid + 1) * e_w1_u8],
                &w1_sc[eid * e_w1_sc..(eid + 1) * e_w1_sc],
                g.inter,
                g.latent,
                w1_ts[eid],
            );
            let ew2 = dequant_nvfp4_mat(
                &w2_u8[eid * e_w2_u8..(eid + 1) * e_w2_u8],
                &w2_sc[eid * e_w2_sc..(eid + 1) * e_w2_sc],
                g.latent,
                g.inter,
                w2_ts[eid],
            );
            let h: Vec<f32> = matvec_f32(&ew1, g.inter, g.latent, &z).into_iter().map(clamped_relu2).collect();
            let y = matvec_f32(&ew2, g.latent, g.inter, &h);
            for (dst, v) in moe_ref.iter_mut().zip(y) {
                *dst += wt * v;
            }
            for out in [&mr0, &mr1] {
                let lw1 = dequant_nvfp4_mat(
                    &out.bytes("b2.moe.w1_u8")[eid * er_w1_u8..(eid + 1) * er_w1_u8],
                    &out.bytes("b2.moe.w1_sc")[eid * er_w1_sc..(eid + 1) * er_w1_sc],
                    g.inter / 2,
                    g.latent,
                    w1_ts[eid],
                );
                let lw2t = dequant_nvfp4_mat(
                    &out.bytes("b2.moe.w2_u8")[eid * er_w1_u8..(eid + 1) * er_w1_u8],
                    &out.bytes("b2.moe.w2_sc")[eid * er_w1_sc..(eid + 1) * er_w1_sc],
                    g.inter / 2,
                    g.latent,
                    w2_ts[eid],
                );
                let lh: Vec<f32> = matvec_f32(&lw1, g.inter / 2, g.latent, &z)
                    .into_iter()
                    .map(clamped_relu2)
                    .collect();
                for (k, dst) in moe_tp2.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for (i, &hi) in lh.iter().enumerate() {
                        acc += hi * lw2t[i * g.latent + k];
                    }
                    *dst += wt * acc;
                }
            }
        }
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in moe_ref.iter().zip(&moe_tp2) {
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.98, "moe pretransposed TP2 cosine={cos}");
    }

    // GDP wo & DSA wo row-parallel parity.
    for (prefix, cols) in [("b0.gdp.wo", g.out), ("b3.dsa.wo", g.dsa_q)] {
        let ts = src.entry(&format!("{prefix}.u8")).tensor_scale;
        let full = dequant_nvfp4_mat(
            src.bytes(&format!("{prefix}.u8")),
            src.bytes(&format!("{prefix}.sc")),
            g.hidden,
            cols,
            ts,
        );
        let v: Vec<f32> = (0..cols).map(|i| ((i as f32) - 5.0) * 0.03).collect();
        let y_r = matvec_f32(&full, g.hidden, cols, &v);
        let mut y_t = vec![0.0f32; g.hidden];
        for (rank, out) in [&r0, &r1].into_iter().enumerate() {
            let lw = dequant_nvfp4_mat(
                out.bytes(&format!("{prefix}.u8")),
                out.bytes(&format!("{prefix}.sc")),
                g.hidden,
                cols / 2,
                ts,
            );
            let ly = matvec_f32(&lw, g.hidden, cols / 2, &v[rank * (cols / 2)..(rank + 1) * (cols / 2)]);
            for (d, val) in y_t.iter_mut().zip(ly) {
                *d += val;
            }
        }
        assert!(
            max_rel_diff(&y_r, &y_t) < 1e-5,
            "{prefix} rel_diff={} abs_diff={}",
            max_rel_diff(&y_r, &y_t),
            max_abs_diff(&y_r, &y_t)
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_new_flags_shard_lm_head_latent_up_and_pretranspose_w2() {
    let dir = temp_dir("cli_new_flags");
    let (src_path, _cfg) = build_fp8_lm_head_source(&dir, 512);
    let out_dir = dir.join("out");
    let output = Command::new(env!("CARGO_BIN_EXE_pack_ncbin_tp"))
        .arg("--src")
        .arg(&src_path)
        .arg("--out-dir")
        .arg(&out_dir)
        .arg("--shard-lm-head")
        .arg("--lm-head-stripe-rows")
        .arg("128")
        .arg("--shard-latent-up")
        .arg("--pretranspose-w2")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("PACKED TP2 OK:"), "{stdout}");
    assert!(stdout.contains("shard_lm_head=true"), "{stdout}");
    assert!(stdout.contains("lm_head_stripe_rows=128"), "{stdout}");
    assert!(stdout.contains("shard_latent_up=true"), "{stdout}");
    assert!(stdout.contains("pretranspose_w2=true"), "{stdout}");

    for rank in 0..2usize {
        let m = NcBinReader::open_manifest(out_dir.join(format!("rank{rank}.ncbin"))).unwrap();
        let man = m.manifest();
        assert!(man.w2_col_major);
        assert_eq!(man.tp_lm_head_stripe_rows, 128);
        assert_eq!(m.entry("lm_head.fp8_u8").unwrap().shape, vec![256, 32]);
        assert_eq!(m.entry("lm_head_draft.nvfp4.u8").unwrap().shape, vec![256, 16]);
        assert_eq!(m.entry("b2.moe.latent_up.u8").unwrap().shape, vec![32, 8]);
        assert_eq!(m.entry("b2.moe.w2_u8").unwrap().shape, vec![4, 32, 16]);
    }
    let _ = fs::remove_dir_all(&dir);
}
