use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Write;
use std::path::Path;

use nemochonk_core::NemoChonkConfig;

use crate::WeightsError;
use crate::ncbin::{
    DATA_ALIGN, DIRECT_BLOCK_SIZE, NcBinBuilder, NcBinDType, NcBinEntry, NcBinManifest,
    NcBinReader, TENSOR_ALIGN,
};
use crate::quant::{
    FP8_BLOCK_SIZE, NVFP4_GROUP_SIZE, swizzle_nvfp4_scales_128x4, transpose_w2_nvfp4_col_major,
};

const COPY_CHUNK_BYTES: usize = 8 * 1024 * 1024;
pub const DEFAULT_LM_HEAD_STRIPE_ROWS: usize = 128;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TpShardOptions {
    /// Replicated groups to keep at full source shape on both ranks.
    /// Any subset of `["shared", "dense", "gdp_wo", "dsa_wo"]`; empty means shard everything.
    pub replicate_groups: Vec<String>,
    /// Row-shard `lm_head.*` and `lm_head_draft.*` (`V/2 = 131,072` rows/rank).
    pub shard_lm_head: bool,
    /// Stripe height for sharded `lm_head` (`0` = contiguous `[0..V/2] | [V/2..V]`; `128` recommended).
    pub lm_head_stripe_rows: usize,
    /// Column-shard `*.moe.latent_up.*` (`latent/2 = 384` cols/rank) so it fuses into `shared_w2` AR.
    pub shard_latent_up: bool,
    /// Convert row-major MoE `w2` (`[E, latent, inter]`) to col-major (`[E, inter/2, latent]`) while sharding.
    pub pretranspose_w2: bool,
}

impl TpShardOptions {
    pub fn from_groups_csv(raw: &str) -> Result<Self, WeightsError> {
        Ok(Self {
            replicate_groups: parse_tp_replicate_groups(raw)?,
            ..Self::default()
        })
    }
}

/// Map a local row index on `rank` (`0` or `1`) back to its global vocab ID.
pub const fn lm_head_local_to_global(
    local: usize,
    rank: usize,
    half_vocab: usize,
    stripe_rows: usize,
) -> usize {
    match local.checked_div(stripe_rows) {
        Some(group) => group * (2 * stripe_rows) + rank * stripe_rows + (local % stripe_rows),
        None => rank * half_vocab + local,
    }
}

fn lm_head_row_spans(vocab: usize, stripe_rows: usize) -> Result<([Vec<Span>; 2], usize), WeightsError> {
    if vocab == 0 || !vocab.is_multiple_of(2) {
        return Err(WeightsError::CorruptImage(format!(
            "TP2 sharded lm_head requires even nonzero vocab_size, got {vocab}"
        )));
    }
    let half = vocab / 2;
    if stripe_rows == 0 {
        return Ok((
            [
                vec![Span { start: 0, len: half }],
                vec![Span { start: half, len: half }],
            ],
            half,
        ));
    }
    let pair = stripe_rows
        .checked_mul(2)
        .ok_or_else(|| WeightsError::CorruptImage("lm_head stripe_rows overflow".into()))?;
    if !vocab.is_multiple_of(pair) {
        return Err(WeightsError::CorruptImage(format!(
            "TP2 sharded lm_head vocab_size {vocab} must be divisible by 2 * stripe_rows ({pair})"
        )));
    }
    let num_pairs = vocab / pair;
    let mut spans0 = Vec::with_capacity(num_pairs);
    let mut spans1 = Vec::with_capacity(num_pairs);
    for p in 0..num_pairs {
        let base = p * pair;
        spans0.push(Span {
            start: base,
            len: stripe_rows,
        });
        spans1.push(Span {
            start: base + stripe_rows,
            len: stripe_rows,
        });
    }
    Ok(([spans0, spans1], half))
}

pub fn parse_tp_replicate_groups(raw: &str) -> Result<Vec<String>, WeightsError> {
    let mut want_shared = false;
    let mut want_dense = false;
    let mut want_gdp_wo = false;
    let mut want_dsa_wo = false;
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "shared" => want_shared = true,
            "dense" => want_dense = true,
            "gdp_wo" => want_gdp_wo = true,
            "dsa_wo" => want_dsa_wo = true,
            other => {
                return Err(invalid(
                    "--replicate-groups",
                    format!(
                        "unknown replicated group '{other}' (expected shared, dense, gdp_wo, dsa_wo)"
                    ),
                ));
            }
        }
    }
    let mut groups = Vec::new();
    if want_shared {
        groups.push("shared".to_string());
    }
    if want_dense {
        groups.push("dense".to_string());
    }
    if want_gdp_wo {
        groups.push("gdp_wo".to_string());
    }
    if want_dsa_wo {
        groups.push("dsa_wo".to_string());
    }
    Ok(groups)
}

fn normalize_replicate_groups(groups: &[String]) -> Result<Vec<String>, WeightsError> {
    let mut csv = String::new();
    for (i, g) in groups.iter().enumerate() {
        if i > 0 {
            csv.push(',');
        }
        csv.push_str(g);
    }
    parse_tp_replicate_groups(&csv)
}

#[derive(Debug, Clone, Copy, Default)]
struct ReplicatedGroups {
    shared: bool,
    dense: bool,
    gdp_wo: bool,
    dsa_wo: bool,
}

impl ReplicatedGroups {
    fn from_groups(groups: &[String]) -> Self {
        Self {
            shared: groups.iter().any(|g| g == "shared"),
            dense: groups.iter().any(|g| g == "dense"),
            gdp_wo: groups.iter().any(|g| g == "gdp_wo"),
            dsa_wo: groups.iter().any(|g| g == "dsa_wo"),
        }
    }
}

#[inline]
fn pad_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

fn swz_len(rows: usize, k_blocks: usize) -> usize {
    pad_up(rows, 128) * pad_up(k_blocks, 4)
}

fn invalid(name: &str, reason: impl Into<String>) -> WeightsError {
    WeightsError::InvalidTensor {
        name: name.to_string(),
        reason: reason.into(),
    }
}

fn shape_nbytes(dtype: NcBinDType, shape: &[usize]) -> Option<u64> {
    let numel = shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))?;
    let mult = match dtype {
        NcBinDType::Bf16 => 2u64,
        NcBinDType::F32 => 4u64,
        NcBinDType::U8
        | NcBinDType::Fp8E4M3
        | NcBinDType::Nvfp4Data
        | NcBinDType::Nvfp4ScalesLinear
        | NcBinDType::Nvfp4ScalesSwizzled => 1u64,
    };
    numel.checked_mul(mult)
}

fn validate_entry(
    entry: &NcBinEntry,
    dtype: NcBinDType,
    shape: &[usize],
) -> Result<(), WeightsError> {
    if entry.dtype != dtype {
        return Err(invalid(
            &entry.name,
            format!("expected dtype {dtype:?}, got {:?}", entry.dtype),
        ));
    }
    if entry.shape != shape {
        return Err(invalid(
            &entry.name,
            format!("expected shape {shape:?}, got {:?}", entry.shape),
        ));
    }
    let expected = shape_nbytes(dtype, shape)
        .ok_or_else(|| invalid(&entry.name, "shape byte-size overflow"))?;
    if entry.nbytes != expected {
        return Err(invalid(
            &entry.name,
            format!("nbytes {} != shape-expected {expected}", entry.nbytes),
        ));
    }
    Ok(())
}

struct Geo {
    hidden: usize,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    gate_dim: usize,
    conv_dim: usize,
    gdp_out_dim: usize,
    gdp_n_v_heads: usize,
    gdp_conv_kernel: usize,
    w_decay_rows: usize,
    dsa_q_dim: usize,
    dsa_k_dim: usize,
    dsa_v_dim: usize,
    dsa_qkv_rows: usize,
    dense_hidden: usize,
    moe_inter: usize,
    moe_latent: usize,
    moe_experts: usize,
    indexer_q_len: usize,
    indexer_k_len: usize,
    indexer_wq_rows: usize,
    indexer_wk_rows: usize,
    vocab: usize,
    streams: usize,
    mtp_linear_cols: usize,
}

fn build_geo(cfg: &NemoChonkConfig) -> Result<Geo, WeightsError> {
    let hidden = cfg.hidden_size;
    if hidden == 0 || !hidden.is_multiple_of(32) {
        return Err(WeightsError::CorruptImage(format!(
            "TP2 requires hidden_size divisible by 32, got {hidden}"
        )));
    }
    let nqk = cfg.gdp_n_qk_heads;
    let nv = cfg.gdp_n_v_heads;
    if nqk == 0 || !nqk.is_multiple_of(2) || nv == 0 || !nv.is_multiple_of(2) {
        return Err(WeightsError::CorruptImage(format!(
            "TP2 requires even GDP head counts, got qk={nqk} v={nv}"
        )));
    }
    if cfg.gdp_qk_head_dim == 0 || cfg.gdp_v_head_dim == 0 {
        return Err(WeightsError::CorruptImage(
            "TP2 requires nonzero GDP head dims".into(),
        ));
    }
    let q_dim = nqk
        .checked_mul(cfg.gdp_qk_head_dim)
        .ok_or_else(|| WeightsError::CorruptImage("GDP q_dim overflow".into()))?;
    let gdp_out_dim = nv
        .checked_mul(cfg.gdp_v_head_dim)
        .ok_or_else(|| WeightsError::CorruptImage("GDP out_dim overflow".into()))?;
    if gdp_out_dim == 0 || !gdp_out_dim.is_multiple_of(32) {
        return Err(WeightsError::CorruptImage(format!(
            "TP2 requires GDP output dim divisible by 32, got {gdp_out_dim}"
        )));
    }
    let k_dim = cfg
        .gdp_num_householder
        .checked_mul(q_dim)
        .ok_or_else(|| WeightsError::CorruptImage("GDP k_dim overflow".into()))?;
    let v_dim = cfg
        .gdp_num_householder
        .checked_mul(gdp_out_dim)
        .ok_or_else(|| WeightsError::CorruptImage("GDP v_dim overflow".into()))?;
    if k_dim == 0 || v_dim == 0 {
        return Err(WeightsError::CorruptImage(
            "TP2 requires nonzero gdp_num_householder".into(),
        ));
    }
    let gate_dim = gdp_out_dim;
    let conv_dim = q_dim
        .checked_add(k_dim)
        .and_then(|v| v.checked_add(v_dim))
        .ok_or_else(|| WeightsError::CorruptImage("GDP conv_dim overflow".into()))?;
    let w_decay_rows = (cfg.gdp_num_householder + 1)
        .checked_mul(nv)
        .ok_or_else(|| WeightsError::CorruptImage("w_decay_beta row overflow".into()))?;

    let dsa_n_heads = cfg.dsa_n_heads;
    if dsa_n_heads == 0 || !dsa_n_heads.is_multiple_of(2) || cfg.dsa_head_dim == 0 {
        return Err(WeightsError::CorruptImage(format!(
            "TP2 requires even nonzero DSA head count, got {dsa_n_heads} x {}",
            cfg.dsa_head_dim
        )));
    }
    let dsa_q_dim = dsa_n_heads
        .checked_mul(cfg.dsa_head_dim)
        .ok_or_else(|| WeightsError::CorruptImage("DSA q_dim overflow".into()))?;
    if !dsa_q_dim.is_multiple_of(32) {
        return Err(WeightsError::CorruptImage(format!(
            "TP2 requires DSA q_dim divisible by 32, got {dsa_q_dim}"
        )));
    }
    let dsa_kv_dim = cfg
        .dsa_n_kv_heads
        .checked_mul(cfg.dsa_head_dim)
        .ok_or_else(|| WeightsError::CorruptImage("DSA kv_dim overflow".into()))?;
    if dsa_kv_dim == 0 {
        return Err(WeightsError::CorruptImage(
            "TP2 requires nonzero DSA KV dim".into(),
        ));
    }
    let dsa_qkv_rows = dsa_q_dim
        .checked_add(2 * dsa_kv_dim)
        .ok_or_else(|| WeightsError::CorruptImage("DSA qkv row overflow".into()))?;

    let dense_hidden = cfg.dense_ffn_hidden_dim;
    if dense_hidden == 0 || !dense_hidden.is_multiple_of(32) {
        return Err(WeightsError::CorruptImage(format!(
            "TP2 requires dense_ffn_hidden_dim divisible by 32, got {dense_hidden}"
        )));
    }
    let moe_inter = cfg.moe_expert_hidden_dim;
    if moe_inter == 0 || !moe_inter.is_multiple_of(32) {
        return Err(WeightsError::CorruptImage(format!(
            "TP2 requires moe_expert_hidden_dim divisible by 32, got {moe_inter}"
        )));
    }
    let moe_latent = cfg.moe_expert_latent_dim;
    if moe_latent == 0 || !moe_latent.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(WeightsError::CorruptImage(format!(
            "TP2 requires moe_expert_latent_dim divisible by {NVFP4_GROUP_SIZE}, got {moe_latent}"
        )));
    }
    let moe_experts = cfg.moe_num_experts;
    if moe_experts == 0 {
        return Err(WeightsError::CorruptImage(
            "TP2 requires nonzero moe_num_experts".into(),
        ));
    }
    if cfg.dsa_indexer_head_dim == 0 || cfg.dsa_indexer_n_heads == 0 {
        return Err(WeightsError::CorruptImage(
            "TP2 requires nonzero DSA indexer geometry".into(),
        ));
    }
    let indexer_q_len = hidden;
    let indexer_k_len = cfg.dsa_indexer_head_dim;
    let indexer_wq_rows = cfg
        .dsa_indexer_n_heads
        .checked_mul(cfg.dsa_indexer_head_dim)
        .ok_or_else(|| WeightsError::CorruptImage("indexer wq row overflow".into()))?;
    let indexer_wk_rows = cfg
        .dsa_indexer_head_dim
        .checked_add(cfg.dsa_indexer_n_heads)
        .ok_or_else(|| WeightsError::CorruptImage("indexer wk row overflow".into()))?;
    let vocab = cfg.vocab_size;
    if vocab == 0 {
        return Err(WeightsError::CorruptImage(
            "TP2 requires nonzero vocab_size".into(),
        ));
    }
    let mtp_linear_cols = hidden
        .checked_mul(2)
        .ok_or_else(|| WeightsError::CorruptImage("mtp.linear column overflow".into()))?;
    let streams = cfg.wide_residual_num_streams;
    if streams == 0 {
        return Err(WeightsError::CorruptImage(
            "TP2 requires nonzero wide_residual_num_streams".into(),
        ));
    }
    Ok(Geo {
        hidden,
        q_dim,
        k_dim,
        v_dim,
        gate_dim,
        conv_dim,
        gdp_out_dim,
        gdp_n_v_heads: nv,
        gdp_conv_kernel: cfg.gdp_conv_kernel,
        w_decay_rows,
        dsa_q_dim,
        dsa_k_dim: dsa_kv_dim,
        dsa_v_dim: dsa_kv_dim,
        dsa_qkv_rows,
        dense_hidden,
        moe_inter,
        moe_latent,
        moe_experts,
        indexer_q_len,
        indexer_k_len,
        indexer_wq_rows,
        indexer_wk_rows,
        vocab,
        streams,
        mtp_linear_cols,
    })
}

fn make_local_config(src: &NemoChonkConfig) -> NemoChonkConfig {
    let mut c = src.clone();
    c.gdp_n_qk_heads /= 2;
    c.gdp_n_v_heads /= 2;
    c.dsa_n_heads /= 2;
    c.dense_ffn_hidden_dim /= 2;
    c.moe_expert_hidden_dim /= 2;
    c
}

#[derive(Debug, Clone, Copy)]
struct Span {
    start: usize,
    len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatrixByteKind {
    U8,
    Scales,
}

#[derive(Debug, Clone)]
struct MatrixShader {
    src_rows: usize,
    src_cols: usize,
    local_rows: usize,
    local_cols: usize,
    row_gathers: Option<[Vec<Span>; 2]>,
}

impl MatrixShader {
    fn row_gather(
        label: &str,
        src_rows: usize,
        src_cols: usize,
        spans0: Vec<Span>,
        spans1: Vec<Span>,
    ) -> Result<Self, WeightsError> {
        if src_rows == 0 || src_cols == 0 || !src_cols.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(WeightsError::CorruptImage(format!(
                "{label}: invalid row-gather source matrix {src_rows}x{src_cols}"
            )));
        }
        let local_rows: usize = spans0.iter().map(|s| s.len).sum();
        let local_rows1: usize = spans1.iter().map(|s| s.len).sum();
        if local_rows == 0 || local_rows != local_rows1 {
            return Err(WeightsError::CorruptImage(format!(
                "{label}: inconsistent local rows {local_rows} vs {local_rows1}"
            )));
        }
        for spans in [&spans0, &spans1] {
            for sp in spans {
                if sp.len == 0 {
                    return Err(WeightsError::CorruptImage(format!(
                        "{label}: empty row span"
                    )));
                }
                match sp.start.checked_add(sp.len) {
                    Some(end) if end <= src_rows => {}
                    _ => {
                        return Err(WeightsError::CorruptImage(format!(
                            "{label}: row span {}..+{} exceeds {src_rows}",
                            sp.start, sp.len
                        )));
                    }
                }
            }
        }
        Ok(Self {
            src_rows,
            src_cols,
            local_rows,
            local_cols: src_cols,
            row_gathers: Some([spans0, spans1]),
        })
    }

    fn col_half(label: &str, src_rows: usize, src_cols: usize) -> Result<Self, WeightsError> {
        if src_rows == 0 || src_cols == 0 || !src_cols.is_multiple_of(32) {
            return Err(WeightsError::CorruptImage(format!(
                "{label}: invalid column-slice source matrix {src_rows}x{src_cols}"
            )));
        }
        Ok(Self {
            src_rows,
            src_cols,
            local_rows: src_rows,
            local_cols: src_cols / 2,
            row_gathers: None,
        })
    }

    fn src_row_bytes(&self, kind: MatrixByteKind) -> usize {
        match kind {
            MatrixByteKind::U8 => self.src_cols / 2,
            MatrixByteKind::Scales => self.src_cols / NVFP4_GROUP_SIZE,
        }
    }

    fn local_row_bytes(&self, kind: MatrixByteKind) -> usize {
        match kind {
            MatrixByteKind::U8 => self.local_cols / 2,
            MatrixByteKind::Scales => self.local_cols / NVFP4_GROUP_SIZE,
        }
    }

    fn src_shape(&self, kind: MatrixByteKind) -> Vec<usize> {
        vec![self.src_rows, self.src_row_bytes(kind)]
    }

    fn local_shape(&self, kind: MatrixByteKind) -> Vec<usize> {
        vec![self.local_rows, self.local_row_bytes(kind)]
    }

    fn src_swz_len(&self) -> usize {
        swz_len(self.src_rows, self.src_cols / NVFP4_GROUP_SIZE)
    }

    fn local_swz_len(&self) -> usize {
        swz_len(self.local_rows, self.local_cols / NVFP4_GROUP_SIZE)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpertMode {
    RowHalf,
    ColHalf,
}

#[derive(Debug, Clone)]
struct ExpertShader {
    experts: usize,
    src_rows: usize,
    src_cols: usize,
    local_rows: usize,
    local_cols: usize,
    mode: ExpertMode,
}

impl ExpertShader {
    fn new(
        label: &str,
        experts: usize,
        src_rows: usize,
        src_cols: usize,
        row_half: bool,
    ) -> Result<Self, WeightsError> {
        if experts == 0 || src_rows == 0 || src_cols == 0 {
            return Err(WeightsError::CorruptImage(format!(
                "{label}: invalid expert geometry experts={experts} rows={src_rows} cols={src_cols}"
            )));
        }
        if !src_cols.is_multiple_of(NVFP4_GROUP_SIZE) {
            return Err(WeightsError::CorruptImage(format!(
                "{label}: expert cols {src_cols} must be divisible by {NVFP4_GROUP_SIZE}"
            )));
        }
        if row_half {
            if !src_rows.is_multiple_of(2) {
                return Err(WeightsError::CorruptImage(format!(
                    "{label}: expert rows {src_rows} must be even for TP2 row slice"
                )));
            }
            Ok(Self {
                experts,
                src_rows,
                src_cols,
                local_rows: src_rows / 2,
                local_cols: src_cols,
                mode: ExpertMode::RowHalf,
            })
        } else {
            if !src_cols.is_multiple_of(32) {
                return Err(WeightsError::CorruptImage(format!(
                    "{label}: expert cols {src_cols} must be divisible by 32 for TP2 column slice"
                )));
            }
            Ok(Self {
                experts,
                src_rows,
                src_cols,
                local_rows: src_rows,
                local_cols: src_cols / 2,
                mode: ExpertMode::ColHalf,
            })
        }
    }

    fn row_bytes(&self, kind: MatrixByteKind, local: bool) -> usize {
        let cols = if local {
            self.local_cols
        } else {
            self.src_cols
        };
        match kind {
            MatrixByteKind::U8 => cols / 2,
            MatrixByteKind::Scales => cols / NVFP4_GROUP_SIZE,
        }
    }

    fn src_shape(&self, kind: MatrixByteKind) -> Vec<usize> {
        vec![self.experts, self.src_rows, self.row_bytes(kind, false)]
    }

    fn local_shape(&self, kind: MatrixByteKind) -> Vec<usize> {
        vec![self.experts, self.local_rows, self.row_bytes(kind, true)]
    }
}

#[derive(Debug, Clone)]
struct ConvShader {
    taps: usize,
    src_cols: usize,
    local_cols: usize,
    spans: [Vec<Span>; 2],
}

#[derive(Debug, Clone)]
struct RowGatherOp {
    src_row_bytes: usize,
    spans: [Vec<Span>; 2],
}

#[derive(Debug, Clone)]
enum Op {
    Copy,
    Matrix {
        kind: MatrixByteKind,
        shader: MatrixShader,
    },
    MatrixSwz {
        shader: MatrixShader,
        sc_entry_idx: usize,
    },
    Expert {
        kind: MatrixByteKind,
        shader: ExpertShader,
    },
    ExpertPretransposeU8 {
        experts: usize,
        latent: usize,
        inter: usize,
        sc_entry_idx: usize,
        sc_name: String,
    },
    ExpertPretransposeSc {
        experts: usize,
        latent: usize,
        inter: usize,
    },
    Conv1d {
        shader: ConvShader,
    },
    RowGather {
        op: RowGatherOp,
    },
    HeadVec {
        half_elems: usize,
    },
}

struct PlannedEntry {
    src_idx: usize,
    name: String,
    dtype: NcBinDType,
    local_shape: Vec<usize>,
    tensor_scale: f32,
    op: Op,
}

fn replicated_entry(
    entry: &NcBinEntry,
    src_idx: usize,
    dtype: NcBinDType,
    shape: Vec<usize>,
) -> Result<PlannedEntry, WeightsError> {
    validate_entry(entry, dtype, &shape)?;
    Ok(PlannedEntry {
        src_idx,
        name: entry.name.clone(),
        dtype,
        local_shape: shape,
        tensor_scale: entry.tensor_scale,
        op: Op::Copy,
    })
}

fn plan_full_nvfp4(
    entry: &NcBinEntry,
    src_idx: usize,
    rows: usize,
    cols: usize,
    suffix: &str,
) -> Result<PlannedEntry, WeightsError> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(invalid(
            &entry.name,
            format!("invalid full NVFP4 matrix {rows}x{cols}"),
        ));
    }
    let (dtype, shape) = match suffix {
        "u8" => (NcBinDType::Nvfp4Data, vec![rows, cols / 2]),
        "sc" => (
            NcBinDType::Nvfp4ScalesLinear,
            vec![rows, cols / NVFP4_GROUP_SIZE],
        ),
        "sc_swz" => (
            NcBinDType::Nvfp4ScalesSwizzled,
            vec![swz_len(rows, cols / NVFP4_GROUP_SIZE)],
        ),
        other => {
            return Err(invalid(
                &entry.name,
                format!("unknown full NVFP4 suffix '{other}'"),
            ));
        }
    };
    validate_entry(entry, dtype, &shape)?;
    Ok(PlannedEntry {
        src_idx,
        name: entry.name.clone(),
        dtype,
        local_shape: shape,
        tensor_scale: entry.tensor_scale,
        op: Op::Copy,
    })
}

fn plan_sliced_nvfp4(
    entry: &NcBinEntry,
    src_idx: usize,
    shader: MatrixShader,
    suffix: &str,
    by_name: &HashMap<String, usize>,
    entries: &[NcBinEntry],
) -> Result<PlannedEntry, WeightsError> {
    match suffix {
        "u8" => {
            let src_shape = shader.src_shape(MatrixByteKind::U8);
            validate_entry(entry, NcBinDType::Nvfp4Data, &src_shape)?;
            let local_shape = shader.local_shape(MatrixByteKind::U8);
            Ok(PlannedEntry {
                src_idx,
                name: entry.name.clone(),
                dtype: NcBinDType::Nvfp4Data,
                local_shape,
                tensor_scale: entry.tensor_scale,
                op: Op::Matrix {
                    kind: MatrixByteKind::U8,
                    shader,
                },
            })
        }
        "sc" => {
            let src_shape = shader.src_shape(MatrixByteKind::Scales);
            validate_entry(entry, NcBinDType::Nvfp4ScalesLinear, &src_shape)?;
            let local_shape = shader.local_shape(MatrixByteKind::Scales);
            Ok(PlannedEntry {
                src_idx,
                name: entry.name.clone(),
                dtype: NcBinDType::Nvfp4ScalesLinear,
                local_shape,
                tensor_scale: entry.tensor_scale,
                op: Op::Matrix {
                    kind: MatrixByteKind::Scales,
                    shader,
                },
            })
        }
        "sc_swz" => {
            let src_shape = vec![shader.src_swz_len()];
            validate_entry(entry, NcBinDType::Nvfp4ScalesSwizzled, &src_shape)?;
            let base = entry
                .name
                .strip_suffix(".sc_swz")
                .ok_or_else(|| invalid(&entry.name, "swizzled entry must end with .sc_swz"))?;
            let sc_name = format!("{base}.sc");
            let &sc_idx = by_name
                .get(&sc_name)
                .ok_or_else(|| WeightsError::MissingTensor(sc_name.clone()))?;
            let sc_entry = &entries[sc_idx];
            let sc_shape = shader.src_shape(MatrixByteKind::Scales);
            validate_entry(sc_entry, NcBinDType::Nvfp4ScalesLinear, &sc_shape)?;
            if sc_entry.tensor_scale.to_bits() != entry.tensor_scale.to_bits() {
                return Err(invalid(
                    &entry.name,
                    "tensor_scale differs from sibling .sc entry",
                ));
            }
            let local_shape = vec![shader.local_swz_len()];
            Ok(PlannedEntry {
                src_idx,
                name: entry.name.clone(),
                dtype: NcBinDType::Nvfp4ScalesSwizzled,
                local_shape,
                tensor_scale: entry.tensor_scale,
                op: Op::MatrixSwz {
                    shader,
                    sc_entry_idx: sc_idx,
                },
            })
        }
        other => Err(invalid(
            &entry.name,
            format!("unknown sharded NVFP4 suffix '{other}'"),
        )),
    }
}

fn plan_expert_entry(
    entry: &NcBinEntry,
    src_idx: usize,
    kind: MatrixByteKind,
    shader: ExpertShader,
) -> Result<PlannedEntry, WeightsError> {
    let (dtype, src_shape, local_shape) = match kind {
        MatrixByteKind::U8 => (
            NcBinDType::Nvfp4Data,
            shader.src_shape(kind),
            shader.local_shape(kind),
        ),
        MatrixByteKind::Scales => (
            NcBinDType::Nvfp4ScalesLinear,
            shader.src_shape(kind),
            shader.local_shape(kind),
        ),
    };
    validate_entry(entry, dtype, &src_shape)?;
    Ok(PlannedEntry {
        src_idx,
        name: entry.name.clone(),
        dtype,
        local_shape,
        tensor_scale: entry.tensor_scale,
        op: Op::Expert { kind, shader },
    })
}

fn gdp_wqkv_shader(geo: &Geo) -> Result<MatrixShader, WeightsError> {
    let qh = geo.q_dim / 2;
    let kh = geo.k_dim / 2;
    let vh = geo.v_dim / 2;
    let gh = geo.gate_dim / 2;
    let spans0 = vec![
        Span { start: 0, len: qh },
        Span {
            start: geo.q_dim,
            len: kh,
        },
        Span {
            start: geo.q_dim + geo.k_dim,
            len: vh,
        },
        Span {
            start: geo.q_dim + geo.k_dim + geo.v_dim,
            len: gh,
        },
    ];
    let spans1 = vec![
        Span { start: qh, len: qh },
        Span {
            start: geo.q_dim + kh,
            len: kh,
        },
        Span {
            start: geo.q_dim + geo.k_dim + vh,
            len: vh,
        },
        Span {
            start: geo.q_dim + geo.k_dim + geo.v_dim + gh,
            len: gh,
        },
    ];
    MatrixShader::row_gather(
        "gdp.wqkv_gate",
        geo.q_dim + geo.k_dim + geo.v_dim + geo.gate_dim,
        geo.hidden,
        spans0,
        spans1,
    )
}

fn gdp_wo_shader(geo: &Geo) -> Result<MatrixShader, WeightsError> {
    MatrixShader::col_half("gdp.wo", geo.hidden, geo.gdp_out_dim)
}

fn dsa_wqkv_shader(geo: &Geo) -> Result<MatrixShader, WeightsError> {
    let qh = geo.dsa_q_dim / 2;
    let spans0 = vec![
        Span { start: 0, len: qh },
        Span {
            start: geo.dsa_q_dim,
            len: geo.dsa_k_dim,
        },
        Span {
            start: geo.dsa_q_dim + geo.dsa_k_dim,
            len: geo.dsa_v_dim,
        },
    ];
    let spans1 = vec![
        Span { start: qh, len: qh },
        Span {
            start: geo.dsa_q_dim,
            len: geo.dsa_k_dim,
        },
        Span {
            start: geo.dsa_q_dim + geo.dsa_k_dim,
            len: geo.dsa_v_dim,
        },
    ];
    MatrixShader::row_gather("dsa.wqkv", geo.dsa_qkv_rows, geo.hidden, spans0, spans1)
}

fn dsa_wo_shader(geo: &Geo) -> Result<MatrixShader, WeightsError> {
    MatrixShader::col_half("dsa.wo", geo.hidden, geo.dsa_q_dim)
}

fn dense_w1_shader(geo: &Geo) -> Result<MatrixShader, WeightsError> {
    let half = geo.dense_hidden / 2;
    MatrixShader::row_gather(
        "dense.w1",
        geo.dense_hidden,
        geo.hidden,
        vec![Span {
            start: 0,
            len: half,
        }],
        vec![Span {
            start: half,
            len: half,
        }],
    )
}

fn dense_w2_shader(geo: &Geo) -> Result<MatrixShader, WeightsError> {
    MatrixShader::col_half("dense.w2", geo.hidden, geo.dense_hidden)
}

fn shared_w1_shader(geo: &Geo) -> Result<MatrixShader, WeightsError> {
    let half = geo.moe_inter / 2;
    MatrixShader::row_gather(
        "moe.shared_w1",
        geo.moe_inter,
        geo.hidden,
        vec![Span {
            start: 0,
            len: half,
        }],
        vec![Span {
            start: half,
            len: half,
        }],
    )
}

fn shared_w2_shader(geo: &Geo) -> Result<MatrixShader, WeightsError> {
    MatrixShader::col_half("moe.shared_w2", geo.hidden, geo.moe_inter)
}

fn moe_w1_shader(geo: &Geo) -> Result<ExpertShader, WeightsError> {
    ExpertShader::new(
        "moe.w1",
        geo.moe_experts,
        geo.moe_inter,
        geo.moe_latent,
        true,
    )
}

fn moe_w2_shader(geo: &Geo, w2_col_major: bool) -> Result<ExpertShader, WeightsError> {
    if w2_col_major {
        ExpertShader::new(
            "moe.w2_col_major",
            geo.moe_experts,
            geo.moe_inter,
            geo.moe_latent,
            true,
        )
    } else {
        ExpertShader::new(
            "moe.w2",
            geo.moe_experts,
            geo.moe_latent,
            geo.moe_inter,
            false,
        )
    }
}

fn plan_head_vec(
    entry: &NcBinEntry,
    src_idx: usize,
    elems: usize,
) -> Result<PlannedEntry, WeightsError> {
    if elems == 0 || !elems.is_multiple_of(2) {
        return Err(invalid(
            &entry.name,
            format!("head-sliced vector length {elems} must be even and nonzero"),
        ));
    }
    let src_shape = vec![elems];
    validate_entry(entry, NcBinDType::F32, &src_shape)?;
    let half = elems / 2;
    Ok(PlannedEntry {
        src_idx,
        name: entry.name.clone(),
        dtype: NcBinDType::F32,
        local_shape: vec![half],
        tensor_scale: entry.tensor_scale,
        op: Op::HeadVec { half_elems: half },
    })
}

fn latent_up_shader(geo: &Geo) -> Result<MatrixShader, WeightsError> {
    MatrixShader::col_half("moe.latent_up", geo.hidden, geo.moe_latent)
}

fn lm_head_nvfp4_shader(
    label: &str,
    geo: &Geo,
    stripe_rows: usize,
) -> Result<MatrixShader, WeightsError> {
    let ([spans0, spans1], _) = lm_head_row_spans(geo.vocab, stripe_rows)?;
    MatrixShader::row_gather(label, geo.vocab, geo.hidden, spans0, spans1)
}

fn plan_lm_head_dense_rows(
    entry: &NcBinEntry,
    src_idx: usize,
    dtype: NcBinDType,
    cols: usize,
    row_elem_bytes: usize,
    ctx: &PlanCtx<'_>,
) -> Result<PlannedEntry, WeightsError> {
    let src_shape = vec![ctx.geo.vocab, cols];
    validate_entry(entry, dtype, &src_shape)?;
    if !ctx.shard_lm_head {
        return Ok(PlannedEntry {
            src_idx,
            name: entry.name.clone(),
            dtype,
            local_shape: src_shape,
            tensor_scale: entry.tensor_scale,
            op: Op::Copy,
        });
    }
    let (spans, local_rows) = lm_head_row_spans(ctx.geo.vocab, ctx.lm_head_stripe_rows)?;
    let src_row_bytes = cols
        .checked_mul(row_elem_bytes)
        .ok_or_else(|| invalid(&entry.name, "lm_head row byte size overflow"))?;
    Ok(PlannedEntry {
        src_idx,
        name: entry.name.clone(),
        dtype,
        local_shape: vec![local_rows, cols],
        tensor_scale: entry.tensor_scale,
        op: Op::RowGather {
            op: RowGatherOp {
                src_row_bytes,
                spans,
            },
        },
    })
}

fn plan_expert_pretranspose_u8(
    entry: &NcBinEntry,
    src_idx: usize,
    ctx: &PlanCtx<'_>,
) -> Result<PlannedEntry, WeightsError> {
    let experts = ctx.geo.moe_experts;
    let latent = ctx.geo.moe_latent;
    let inter = ctx.geo.moe_inter;
    if !latent.is_multiple_of(NVFP4_GROUP_SIZE) || !inter.is_multiple_of(32) {
        return Err(invalid(
            &entry.name,
            format!("pretranspose_w2 requires latent%{NVFP4_GROUP_SIZE}==0 and inter%32==0, got latent={latent} inter={inter}"),
        ));
    }
    validate_entry(entry, NcBinDType::Nvfp4Data, &[experts, latent, inter / 2])?;
    let base = entry
        .name
        .strip_suffix(".w2_u8")
        .ok_or_else(|| invalid(&entry.name, "pretranspose W2 entry must end with .w2_u8"))?;
    let sc_name = format!("{base}.w2_sc");
    let &sc_entry_idx = ctx
        .by_name
        .get(&sc_name)
        .ok_or_else(|| WeightsError::MissingTensor(sc_name.clone()))?;
    validate_entry(
        &ctx.entries[sc_entry_idx],
        NcBinDType::Nvfp4ScalesLinear,
        &[experts, latent, inter / NVFP4_GROUP_SIZE],
    )?;
    Ok(PlannedEntry {
        src_idx,
        name: entry.name.clone(),
        dtype: NcBinDType::Nvfp4Data,
        local_shape: vec![experts, inter / 2, latent / 2],
        tensor_scale: entry.tensor_scale,
        op: Op::ExpertPretransposeU8 {
            experts,
            latent,
            inter,
            sc_entry_idx,
            sc_name,
        },
    })
}

fn plan_expert_pretranspose_sc(
    entry: &NcBinEntry,
    src_idx: usize,
    ctx: &PlanCtx<'_>,
) -> Result<PlannedEntry, WeightsError> {
    let experts = ctx.geo.moe_experts;
    let latent = ctx.geo.moe_latent;
    let inter = ctx.geo.moe_inter;
    validate_entry(
        entry,
        NcBinDType::Nvfp4ScalesLinear,
        &[experts, latent, inter / NVFP4_GROUP_SIZE],
    )?;
    let base = entry
        .name
        .strip_suffix(".w2_sc")
        .ok_or_else(|| invalid(&entry.name, "pretranspose W2 scale entry must end with .w2_sc"))?;
    let u8_name = format!("{base}.w2_u8");
    let &u8_idx = ctx
        .by_name
        .get(&u8_name)
        .ok_or(WeightsError::MissingTensor(u8_name))?;
    validate_entry(
        &ctx.entries[u8_idx],
        NcBinDType::Nvfp4Data,
        &[experts, latent, inter / 2],
    )?;
    Ok(PlannedEntry {
        src_idx,
        name: entry.name.clone(),
        dtype: NcBinDType::Nvfp4ScalesLinear,
        local_shape: vec![experts, inter / 2, latent / NVFP4_GROUP_SIZE],
        tensor_scale: entry.tensor_scale,
        op: Op::ExpertPretransposeSc {
            experts,
            latent,
            inter,
        },
    })
}

struct PlanCtx<'a> {
    cfg: &'a NemoChonkConfig,
    geo: &'a Geo,
    w2_col_major: bool,
    pretranspose_w2: bool,
    shard_lm_head: bool,
    lm_head_stripe_rows: usize,
    shard_latent_up: bool,
    groups: ReplicatedGroups,
    by_name: &'a HashMap<String, usize>,
    entries: &'a [NcBinEntry],
}

fn plan_dsa_entry(
    entry: &NcBinEntry,
    src_idx: usize,
    rest: &str,
    ctx: &PlanCtx<'_>,
) -> Result<PlannedEntry, WeightsError> {
    if let Some(suffix) = rest.strip_prefix("wqkv.") {
        return plan_sliced_nvfp4(
            entry,
            src_idx,
            dsa_wqkv_shader(ctx.geo)?,
            suffix,
            ctx.by_name,
            ctx.entries,
        );
    }
    if let Some(suffix) = rest.strip_prefix("wo.") {
        if ctx.groups.dsa_wo {
            return plan_full_nvfp4(
                entry,
                src_idx,
                ctx.geo.hidden,
                ctx.geo.dsa_q_dim,
                suffix,
            );
        }
        return plan_sliced_nvfp4(
            entry,
            src_idx,
            dsa_wo_shader(ctx.geo)?,
            suffix,
            ctx.by_name,
            ctx.entries,
        );
    }
    if let Some(suffix) = rest.strip_prefix("idx_wq_b.") {
        return plan_full_nvfp4(
            entry,
            src_idx,
            ctx.geo.indexer_wq_rows,
            ctx.geo.hidden,
            suffix,
        );
    }
    match rest {
        "idx_q_norm_w" | "idx_q_norm_b" => {
            replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.indexer_q_len])
        }
        "idx_k_norm_w" | "idx_k_norm_b" => {
            replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.indexer_k_len])
        }
        "idx_wk_wproj" => replicated_entry(
            entry,
            src_idx,
            NcBinDType::Bf16,
            vec![ctx.geo.indexer_wk_rows, ctx.geo.hidden],
        ),
        _ => Err(invalid(&entry.name, "unknown DSA tensor name")),
    }
}

fn plan_moe_entry(
    entry: &NcBinEntry,
    src_idx: usize,
    rest: &str,
    ctx: &PlanCtx<'_>,
) -> Result<PlannedEntry, WeightsError> {
    if let Some(suffix) = rest.strip_prefix("latent_down.") {
        return plan_full_nvfp4(entry, src_idx, ctx.geo.moe_latent, ctx.geo.hidden, suffix);
    }
    if let Some(suffix) = rest.strip_prefix("latent_up.") {
        if ctx.shard_latent_up {
            return plan_sliced_nvfp4(
                entry,
                src_idx,
                latent_up_shader(ctx.geo)?,
                suffix,
                ctx.by_name,
                ctx.entries,
            );
        }
        return plan_full_nvfp4(entry, src_idx, ctx.geo.hidden, ctx.geo.moe_latent, suffix);
    }
    if let Some(suffix) = rest.strip_prefix("shared_w1.") {
        if ctx.groups.shared {
            return plan_full_nvfp4(entry, src_idx, ctx.geo.moe_inter, ctx.geo.hidden, suffix);
        }
        return plan_sliced_nvfp4(
            entry,
            src_idx,
            shared_w1_shader(ctx.geo)?,
            suffix,
            ctx.by_name,
            ctx.entries,
        );
    }
    if let Some(suffix) = rest.strip_prefix("shared_w2.") {
        if ctx.groups.shared {
            return plan_full_nvfp4(entry, src_idx, ctx.geo.hidden, ctx.geo.moe_inter, suffix);
        }
        return plan_sliced_nvfp4(
            entry,
            src_idx,
            shared_w2_shader(ctx.geo)?,
            suffix,
            ctx.by_name,
            ctx.entries,
        );
    }
    match rest {
        "w1_u8" => plan_expert_entry(entry, src_idx, MatrixByteKind::U8, moe_w1_shader(ctx.geo)?),
        "w1_sc" => plan_expert_entry(
            entry,
            src_idx,
            MatrixByteKind::Scales,
            moe_w1_shader(ctx.geo)?,
        ),
        "w2_u8" => {
            if ctx.pretranspose_w2 && !ctx.w2_col_major {
                plan_expert_pretranspose_u8(entry, src_idx, ctx)
            } else {
                plan_expert_entry(
                    entry,
                    src_idx,
                    MatrixByteKind::U8,
                    moe_w2_shader(ctx.geo, ctx.w2_col_major)?,
                )
            }
        }
        "w2_sc" => {
            if ctx.pretranspose_w2 && !ctx.w2_col_major {
                plan_expert_pretranspose_sc(entry, src_idx, ctx)
            } else {
                plan_expert_entry(
                    entry,
                    src_idx,
                    MatrixByteKind::Scales,
                    moe_w2_shader(ctx.geo, ctx.w2_col_major)?,
                )
            }
        }
        "w1_ts" | "w2_ts" => {
            replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.moe_experts])
        }
        "shortcut_read_logit" => {
            replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.streams])
        }
        "shortcut_norm" => replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.hidden]),
        "gate" => replicated_entry(
            entry,
            src_idx,
            NcBinDType::Bf16,
            vec![ctx.geo.moe_experts, ctx.geo.hidden],
        ),
        "router_biases" => {
            replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.moe_experts])
        }
        "latent_norm" => {
            replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.moe_latent])
        }
        _ => Err(invalid(&entry.name, "unknown MoE tensor name")),
    }
}

fn plan_dense_entry(
    entry: &NcBinEntry,
    src_idx: usize,
    rest: &str,
    ctx: &PlanCtx<'_>,
) -> Result<PlannedEntry, WeightsError> {
    if let Some(suffix) = rest.strip_prefix("w1.") {
        if ctx.groups.dense {
            return plan_full_nvfp4(entry, src_idx, ctx.geo.dense_hidden, ctx.geo.hidden, suffix);
        }
        return plan_sliced_nvfp4(
            entry,
            src_idx,
            dense_w1_shader(ctx.geo)?,
            suffix,
            ctx.by_name,
            ctx.entries,
        );
    }
    if let Some(suffix) = rest.strip_prefix("w2.") {
        if ctx.groups.dense {
            return plan_full_nvfp4(entry, src_idx, ctx.geo.hidden, ctx.geo.dense_hidden, suffix);
        }
        return plan_sliced_nvfp4(
            entry,
            src_idx,
            dense_w2_shader(ctx.geo)?,
            suffix,
            ctx.by_name,
            ctx.entries,
        );
    }
    Err(invalid(&entry.name, "unknown dense tensor name"))
}

fn plan_block_entry(
    entry: &NcBinEntry,
    src_idx: usize,
    rest: &str,
    ctx: &PlanCtx<'_>,
) -> Result<PlannedEntry, WeightsError> {
    match rest {
        "attn_read_logit" | "attn_write_logit" | "attn_ret_logit" | "ffn_read_logit"
        | "ffn_write_logit" | "ffn_ret_logit" => {
            return replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.streams]);
        }
        "attn_norm" | "ffn_norm" => {
            return replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.hidden]);
        }
        "gdp.w_decay_beta" => {
            let src_shape = vec![ctx.geo.w_decay_rows, ctx.geo.hidden];
            validate_entry(entry, NcBinDType::Bf16, &src_shape)?;
            let nv = ctx.geo.gdp_n_v_heads;
            let nv_local = nv / 2;
            let beta_rows = ctx.geo.w_decay_rows - nv;
            if !beta_rows.is_multiple_of(2) {
                return Err(invalid(
                    &entry.name,
                    "w_decay_beta beta rows must be even for TP2",
                ));
            }
            let beta_local = beta_rows / 2;
            let spans0 = vec![
                Span {
                    start: 0,
                    len: nv_local,
                },
                Span {
                    start: nv,
                    len: beta_local,
                },
            ];
            let spans1 = vec![
                Span {
                    start: nv_local,
                    len: nv_local,
                },
                Span {
                    start: nv + beta_local,
                    len: beta_local,
                },
            ];
            let local_rows = nv_local + beta_local;
            return Ok(PlannedEntry {
                src_idx,
                name: entry.name.clone(),
                dtype: NcBinDType::Bf16,
                local_shape: vec![local_rows, ctx.geo.hidden],
                tensor_scale: entry.tensor_scale,
                op: Op::RowGather {
                    op: RowGatherOp {
                        src_row_bytes: ctx.geo.hidden * 2,
                        spans: [spans0, spans1],
                    },
                },
            });
        }
        "gdp.conv1d" => {
            let src_shape = vec![ctx.geo.gdp_conv_kernel, ctx.geo.conv_dim];
            validate_entry(entry, NcBinDType::F32, &src_shape)?;
            let ql = ctx.geo.q_dim / 2;
            let kl = ctx.geo.k_dim / 2;
            let vl = ctx.geo.v_dim / 2;
            let local_cols = ql + kl + vl;
            let spans0 = vec![
                Span { start: 0, len: ql },
                Span {
                    start: ctx.geo.q_dim,
                    len: kl,
                },
                Span {
                    start: ctx.geo.q_dim + ctx.geo.k_dim,
                    len: vl,
                },
            ];
            let spans1 = vec![
                Span { start: ql, len: ql },
                Span {
                    start: ctx.geo.q_dim + kl,
                    len: kl,
                },
                Span {
                    start: ctx.geo.q_dim + ctx.geo.k_dim + vl,
                    len: vl,
                },
            ];
            return Ok(PlannedEntry {
                src_idx,
                name: entry.name.clone(),
                dtype: NcBinDType::F32,
                local_shape: vec![ctx.geo.gdp_conv_kernel, local_cols],
                tensor_scale: entry.tensor_scale,
                op: Op::Conv1d {
                    shader: ConvShader {
                        taps: ctx.geo.gdp_conv_kernel,
                        src_cols: ctx.geo.conv_dim,
                        local_cols,
                        spans: [spans0, spans1],
                    },
                },
            });
        }
        "gdp.a_log" | "gdp.dt_bias" => {
            return plan_head_vec(entry, src_idx, ctx.geo.gdp_n_v_heads);
        }
        "gdp.o_norm" => {
            return plan_head_vec(entry, src_idx, ctx.geo.gdp_out_dim);
        }
        _ => {}
    }

    if let Some(suffix) = rest.strip_prefix("gdp.wqkv_gate.") {
        return plan_sliced_nvfp4(
            entry,
            src_idx,
            gdp_wqkv_shader(ctx.geo)?,
            suffix,
            ctx.by_name,
            ctx.entries,
        );
    }
    if let Some(suffix) = rest.strip_prefix("gdp.wo.") {
        if ctx.groups.gdp_wo {
            return plan_full_nvfp4(
                entry,
                src_idx,
                ctx.geo.hidden,
                ctx.geo.gdp_out_dim,
                suffix,
            );
        }
        return plan_sliced_nvfp4(
            entry,
            src_idx,
            gdp_wo_shader(ctx.geo)?,
            suffix,
            ctx.by_name,
            ctx.entries,
        );
    }
    if let Some(dsa_rest) = rest.strip_prefix("dsa.") {
        return plan_dsa_entry(entry, src_idx, dsa_rest, ctx);
    }
    if let Some(dense_rest) = rest.strip_prefix("dense.") {
        return plan_dense_entry(entry, src_idx, dense_rest, ctx);
    }
    if let Some(moe_rest) = rest.strip_prefix("moe.") {
        return plan_moe_entry(entry, src_idx, moe_rest, ctx);
    }
    Err(invalid(&entry.name, "unknown block tensor name"))
}

fn parse_block_rest<'a>(
    name: &'a str,
    cfg: &NemoChonkConfig,
) -> Option<Result<&'a str, WeightsError>> {
    let after_b = name.strip_prefix('b')?;
    let (idx_str, rest) = after_b.split_once('.')?;
    if idx_str.is_empty() || !idx_str.bytes().all(|c| c.is_ascii_digit()) {
        return Some(Err(invalid(name, "invalid block index")));
    }
    let idx: usize = match idx_str.parse() {
        Ok(v) => v,
        Err(_) => return Some(Err(invalid(name, "block index out of range"))),
    };
    if idx >= cfg.blocks.len() {
        return Some(Err(invalid(
            name,
            format!(
                "block index {idx} out of range for {} configured blocks",
                cfg.blocks.len()
            ),
        )));
    }
    Some(Ok(rest))
}

fn plan_entry(
    entry: &NcBinEntry,
    src_idx: usize,
    ctx: &PlanCtx<'_>,
) -> Result<PlannedEntry, WeightsError> {
    let name = entry.name.as_str();
    if name == "tok_embeddings" {
        return replicated_entry(
            entry,
            src_idx,
            NcBinDType::Bf16,
            vec![ctx.geo.vocab, ctx.geo.hidden],
        );
    }
    if name == "wide_residual_readout" {
        return replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.streams]);
    }
    if name == "final_norm" {
        return replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.hidden]);
    }
    if name == "lm_head.bf16" {
        return plan_lm_head_dense_rows(entry, src_idx, NcBinDType::Bf16, ctx.geo.hidden, 2, ctx);
    }
    if name == "lm_head.fp8_u8" {
        return plan_lm_head_dense_rows(
            entry,
            src_idx,
            NcBinDType::Fp8E4M3,
            ctx.geo.hidden,
            1,
            ctx,
        );
    }
    if name == "lm_head.fp8_sc" {
        return plan_lm_head_dense_rows(
            entry,
            src_idx,
            NcBinDType::F32,
            ctx.geo.hidden / FP8_BLOCK_SIZE,
            4,
            ctx,
        );
    }
    if let Some(suffix) = name.strip_prefix("lm_head.nvfp4.") {
        if ctx.shard_lm_head {
            return plan_sliced_nvfp4(
                entry,
                src_idx,
                lm_head_nvfp4_shader("lm_head.nvfp4", ctx.geo, ctx.lm_head_stripe_rows)?,
                suffix,
                ctx.by_name,
                ctx.entries,
            );
        }
        return plan_full_nvfp4(entry, src_idx, ctx.geo.vocab, ctx.geo.hidden, suffix);
    }
    if let Some(suffix) = name.strip_prefix("lm_head_draft.nvfp4.") {
        if ctx.shard_lm_head {
            return plan_sliced_nvfp4(
                entry,
                src_idx,
                lm_head_nvfp4_shader("lm_head_draft.nvfp4", ctx.geo, ctx.lm_head_stripe_rows)?,
                suffix,
                ctx.by_name,
                ctx.entries,
            );
        }
        return plan_full_nvfp4(entry, src_idx, ctx.geo.vocab, ctx.geo.hidden, suffix);
    }
    if name == "mtp.norm_e" || name == "mtp.norm_h" || name == "mtp.norm" {
        return replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.hidden]);
    }
    if let Some(suffix) = name.strip_prefix("mtp.linear.") {
        return plan_full_nvfp4(
            entry,
            src_idx,
            ctx.geo.hidden,
            ctx.geo.mtp_linear_cols,
            suffix,
        );
    }
    if let Some(rest) = name.strip_prefix("mtp.l0.") {
        match rest {
            "attn_norm" | "ffn_norm" => {
                return replicated_entry(entry, src_idx, NcBinDType::F32, vec![ctx.geo.hidden]);
            }
            _ => {}
        }
        if let Some(dsa_rest) = rest.strip_prefix("dsa.") {
            return plan_dsa_entry(entry, src_idx, dsa_rest, ctx);
        }
        if let Some(dense_rest) = rest.strip_prefix("dense.") {
            return plan_dense_entry(entry, src_idx, dense_rest, ctx);
        }
        if let Some(moe_rest) = rest.strip_prefix("moe.") {
            return plan_moe_entry(entry, src_idx, moe_rest, ctx);
        }
        return Err(invalid(name, "unknown MTP layer tensor name"));
    }
    if name.starts_with("mtp.") {
        return Err(invalid(name, "unknown MTP tensor name"));
    }
    if let Some(parsed) = parse_block_rest(name, ctx.cfg) {
        let rest = parsed?;
        return plan_block_entry(entry, src_idx, rest, ctx);
    }
    Err(invalid(
        name,
        "unknown tensor naming pattern (refusing to copy blindly)",
    ))
}

fn validate_source_manifest(reader: &NcBinReader, file_len: u64) -> Result<(), WeightsError> {
    let manifest = reader.manifest();
    if manifest.version != 1 {
        return Err(WeightsError::CorruptImage(format!(
            "unsupported .ncbin version {} (expected 1)",
            manifest.version
        )));
    }
    if manifest.data_offset != DATA_ALIGN as u64 {
        return Err(WeightsError::CorruptImage(format!(
            "unexpected data_offset {} (expected {})",
            manifest.data_offset, DATA_ALIGN
        )));
    }
    let data_end = manifest
        .data_offset
        .checked_add(manifest.data_len)
        .ok_or_else(|| WeightsError::CorruptImage("data_offset + data_len overflow".into()))?;
    if data_end > file_len {
        return Err(WeightsError::CorruptImage(format!(
            "payload end {data_end} exceeds file size {file_len}"
        )));
    }
    let mut seen: HashSet<&str> = HashSet::with_capacity(manifest.entries.len());
    for entry in &manifest.entries {
        if !seen.insert(entry.name.as_str()) {
            return Err(WeightsError::CorruptImage(format!(
                "duplicate tensor name '{}' in source manifest",
                entry.name
            )));
        }
        let end = entry
            .offset
            .checked_add(entry.nbytes)
            .ok_or_else(|| invalid(&entry.name, "offset + nbytes overflow"))?;
        if end > manifest.data_len {
            return Err(WeightsError::CorruptImage(format!(
                "entry '{}' range {}..{end} exceeds data_len {}",
                entry.name, entry.offset, manifest.data_len
            )));
        }
        if entry.offset % TENSOR_ALIGN as u64 != 0 {
            return Err(WeightsError::CorruptImage(format!(
                "entry '{}' offset {} is not {TENSOR_ALIGN}-byte aligned",
                entry.name, entry.offset
            )));
        }
    }
    Ok(())
}

fn read_full_entry(
    reader: &NcBinReader,
    src_file: &File,
    entry: &NcBinEntry,
) -> Result<Vec<u8>, WeightsError> {
    let len = usize::try_from(entry.nbytes)
        .map_err(|_| invalid(&entry.name, "entry too large to buffer"))?;
    let mut buf = vec![0u8; len];
    reader.read_entry_range(src_file, entry, 0, &mut buf)?;
    Ok(buf)
}

fn copy_entry_range_buf(
    reader: &NcBinReader,
    src_file: &File,
    entry: &NcBinEntry,
    rel_off: u64,
    len: u64,
    out: &mut File,
    buf: &mut [u8],
) -> Result<(), WeightsError> {
    if len == 0 {
        return Ok(());
    }
    if buf.is_empty() {
        return Err(WeightsError::CorruptImage(
            "zero-length copy scratch buffer".into(),
        ));
    }
    let mut done = 0u64;
    while done < len {
        let n = ((len - done).min(buf.len() as u64).max(1)) as usize;
        reader.read_entry_range(src_file, entry, rel_off + done, &mut buf[..n])?;
        out.write_all(&buf[..n])?;
        done += n as u64;
    }
    Ok(())
}

fn copy_entry_range(
    reader: &NcBinReader,
    src_file: &File,
    entry: &NcBinEntry,
    rel_off: u64,
    len: u64,
    out: &mut File,
) -> Result<(), WeightsError> {
    if len == 0 {
        return Ok(());
    }
    let chunk = len.clamp(1, COPY_CHUNK_BYTES as u64) as usize;
    let mut buf = vec![0u8; chunk];
    copy_entry_range_buf(reader, src_file, entry, rel_off, len, out, &mut buf)
}

fn apply_matrix_shader_to_bytes(
    src: &[u8],
    shader: &MatrixShader,
    kind: MatrixByteKind,
    rank: usize,
) -> Result<Vec<u8>, WeightsError> {
    let src_rb = shader.src_row_bytes(kind);
    let dst_rb = shader.local_row_bytes(kind);
    let expected_src = shader
        .src_rows
        .checked_mul(src_rb)
        .ok_or_else(|| WeightsError::CorruptImage("matrix buffer size overflow".into()))?;
    if src.len() != expected_src {
        return Err(WeightsError::CorruptImage(format!(
            "matrix source buffer len {} != expected {expected_src}",
            src.len()
        )));
    }
    let expected_dst = shader
        .local_rows
        .checked_mul(dst_rb)
        .ok_or_else(|| WeightsError::CorruptImage("matrix output size overflow".into()))?;
    if let Some(gathers) = &shader.row_gathers {
        let mut out = Vec::with_capacity(expected_dst);
        for sp in &gathers[rank] {
            let start = sp.start * src_rb;
            let len = sp.len * src_rb;
            out.extend_from_slice(&src[start..start + len]);
        }
        if out.len() != expected_dst {
            return Err(WeightsError::CorruptImage(format!(
                "row gather produced {} bytes, expected {expected_dst}",
                out.len()
            )));
        }
        Ok(out)
    } else {
        let mut out = Vec::with_capacity(expected_dst);
        for r in 0..shader.src_rows {
            let off = r * src_rb + rank * dst_rb;
            out.extend_from_slice(&src[off..off + dst_rb]);
        }
        if out.len() != expected_dst {
            return Err(WeightsError::CorruptImage(format!(
                "column slice produced {} bytes, expected {expected_dst}",
                out.len()
            )));
        }
        Ok(out)
    }
}

struct PretransposedPair {
    u8_ranks: [Vec<u8>; 2],
    sc_ranks: [Vec<u8>; 2],
}

fn pretranspose_expert_pair(
    reader: &NcBinReader,
    src_file: &File,
    u8_entry: &NcBinEntry,
    sc_entry: &NcBinEntry,
    experts: usize,
    latent: usize,
    inter: usize,
) -> Result<PretransposedPair, WeightsError> {
    let half_inter = inter / 2;
    let src_u8_rb = inter / 2;
    let src_sc_rb = inter / NVFP4_GROUP_SIZE;
    let sub_u8_rb = half_inter / 2;
    let sub_sc_rb = half_inter / NVFP4_GROUP_SIZE;
    let src_u8_each = latent * src_u8_rb;
    let src_sc_each = latent * src_sc_rb;
    let dst_u8_each = half_inter * (latent / 2);
    let dst_sc_each = half_inter * (latent / NVFP4_GROUP_SIZE);

    let mut out_u8_0 = vec![0u8; experts * dst_u8_each];
    let mut out_u8_1 = vec![0u8; experts * dst_u8_each];
    let mut out_sc_0 = vec![0u8; experts * dst_sc_each];
    let mut out_sc_1 = vec![0u8; experts * dst_sc_each];

    let batch = 32usize.min(experts.max(1));
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(batch.max(1));

    let mut e0 = 0usize;
    while e0 < experts {
        let count = batch.min(experts - e0);
        let mut src_u8_buf = vec![0u8; count * src_u8_each];
        let mut src_sc_buf = vec![0u8; count * src_sc_each];
        reader.read_entry_range(src_file, u8_entry, (e0 * src_u8_each) as u64, &mut src_u8_buf)?;
        reader.read_entry_range(src_file, sc_entry, (e0 * src_sc_each) as u64, &mut src_sc_buf)?;

        let per_t = count.div_ceil(nthreads);
        let u0_slice = &mut out_u8_0[e0 * dst_u8_each..(e0 + count) * dst_u8_each];
        let u1_slice = &mut out_u8_1[e0 * dst_u8_each..(e0 + count) * dst_u8_each];
        let s0_slice = &mut out_sc_0[e0 * dst_sc_each..(e0 + count) * dst_sc_each];
        let s1_slice = &mut out_sc_1[e0 * dst_sc_each..(e0 + count) * dst_sc_each];

        std::thread::scope(|s| -> Result<(), WeightsError> {
            let mut handles = Vec::with_capacity(nthreads);
            for (t, (((cu0, cu1), cs0), cs1)) in u0_slice
                .chunks_mut(per_t * dst_u8_each)
                .zip(u1_slice.chunks_mut(per_t * dst_u8_each))
                .zip(s0_slice.chunks_mut(per_t * dst_sc_each))
                .zip(s1_slice.chunks_mut(per_t * dst_sc_each))
                .enumerate()
            {
                let local_base = t * per_t;
                let local_count = cs0.len() / dst_sc_each;
                let su_all = &src_u8_buf[local_base * src_u8_each..(local_base + local_count) * src_u8_each];
                let ss_all = &src_sc_buf[local_base * src_sc_each..(local_base + local_count) * src_sc_each];
                handles.push(s.spawn(move || -> Result<(), WeightsError> {
                    let mut sub_u8 = vec![0u8; latent * sub_u8_rb];
                    let mut sub_sc = vec![0u8; latent * sub_sc_rb];
                    for le in 0..local_count {
                        let eu = &su_all[le * src_u8_each..(le + 1) * src_u8_each];
                        let es = &ss_all[le * src_sc_each..(le + 1) * src_sc_each];
                        for rank in 0..2usize {
                            for r in 0..latent {
                                let u_off = r * src_u8_rb + rank * sub_u8_rb;
                                sub_u8[r * sub_u8_rb..(r + 1) * sub_u8_rb]
                                    .copy_from_slice(&eu[u_off..u_off + sub_u8_rb]);
                                let s_off = r * src_sc_rb + rank * sub_sc_rb;
                                sub_sc[r * sub_sc_rb..(r + 1) * sub_sc_rb]
                                    .copy_from_slice(&es[s_off..s_off + sub_sc_rb]);
                            }
                            let (tu, ts) = transpose_w2_nvfp4_col_major(
                                &sub_u8,
                                &sub_sc,
                                latent,
                                half_inter,
                            )?;
                            if rank == 0 {
                                cu0[le * dst_u8_each..(le + 1) * dst_u8_each].copy_from_slice(&tu);
                                cs0[le * dst_sc_each..(le + 1) * dst_sc_each].copy_from_slice(&ts);
                            } else {
                                cu1[le * dst_u8_each..(le + 1) * dst_u8_each].copy_from_slice(&tu);
                                cs1[le * dst_sc_each..(le + 1) * dst_sc_each].copy_from_slice(&ts);
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| {
                    WeightsError::CorruptImage("pretranspose_w2 worker thread panicked".into())
                })??;
            }
            Ok(())
        })?;
        e0 += count;
    }

    Ok(PretransposedPair {
        u8_ranks: [out_u8_0, out_u8_1],
        sc_ranks: [out_sc_0, out_sc_1],
    })
}

fn write_entry(
    builder: &mut NcBinBuilder,
    rank: usize,
    plan: &PlannedEntry,
    reader: &NcBinReader,
    src_file: &File,
) -> Result<(), WeightsError> {
    let src_entry = &reader.manifest().entries[plan.src_idx];
    let nbytes = shape_nbytes(plan.dtype, &plan.local_shape)
        .ok_or_else(|| invalid(&plan.name, "local shape byte-size overflow"))?;
    match &plan.op {
        Op::Copy => {
            builder.push_tensor_streaming(
                plan.name.clone(),
                plan.dtype,
                plan.local_shape.clone(),
                nbytes,
                plan.tensor_scale,
                |out| copy_entry_range(reader, src_file, src_entry, 0, nbytes, out),
            )?;
        }
        Op::Matrix { kind, shader } => {
            let src_rb = shader.src_row_bytes(*kind);
            let dst_rb = shader.local_row_bytes(*kind);
            if let Some(gathers) = &shader.row_gathers {
                let spans = &gathers[rank];
                builder.push_tensor_streaming(
                    plan.name.clone(),
                    plan.dtype,
                    plan.local_shape.clone(),
                    nbytes,
                    plan.tensor_scale,
                    |out| {
                        let max_span = spans.iter().map(|sp| sp.len * src_rb).max().unwrap_or(1);
                        let mut buf = vec![0u8; max_span.clamp(1, COPY_CHUNK_BYTES)];
                        for sp in spans {
                            copy_entry_range_buf(
                                reader,
                                src_file,
                                src_entry,
                                (sp.start * src_rb) as u64,
                                (sp.len * src_rb) as u64,
                                out,
                                &mut buf,
                            )?;
                        }
                        Ok(())
                    },
                )?;
            } else {
                let rows = shader.src_rows;
                builder.push_tensor_streaming(
                    plan.name.clone(),
                    plan.dtype,
                    plan.local_shape.clone(),
                    nbytes,
                    plan.tensor_scale,
                    |out| {
                        let batch = (COPY_CHUNK_BYTES / src_rb.max(1)).max(1).min(rows.max(1));
                        let mut sbuf = vec![0u8; batch * src_rb];
                        let mut dbuf = vec![0u8; batch * dst_rb];
                        let mut row0 = 0usize;
                        while row0 < rows {
                            let nrows = batch.min(rows - row0);
                            reader.read_entry_range(
                                src_file,
                                src_entry,
                                (row0 * src_rb) as u64,
                                &mut sbuf[..nrows * src_rb],
                            )?;
                            for rr in 0..nrows {
                                let so = rr * src_rb + rank * dst_rb;
                                let d0 = rr * dst_rb;
                                dbuf[d0..d0 + dst_rb].copy_from_slice(&sbuf[so..so + dst_rb]);
                            }
                            out.write_all(&dbuf[..nrows * dst_rb])?;
                            row0 += nrows;
                        }
                        Ok(())
                    },
                )?;
            }
        }
        Op::MatrixSwz {
            shader,
            sc_entry_idx,
        } => {
            let sc_entry = &reader.manifest().entries[*sc_entry_idx];
            let src_sc = read_full_entry(reader, src_file, sc_entry)?;
            let local_sc =
                apply_matrix_shader_to_bytes(&src_sc, shader, MatrixByteKind::Scales, rank)?;
            let kb = shader.local_cols / NVFP4_GROUP_SIZE;
            let swz = swizzle_nvfp4_scales_128x4(&local_sc, shader.local_rows, kb);
            if swz.len() as u64 != nbytes {
                return Err(invalid(
                    &plan.name,
                    format!(
                        "recomputed swizzled scale length {} != manifest nbytes {nbytes}",
                        swz.len()
                    ),
                ));
            }
            builder.push_tensor_streaming(
                plan.name.clone(),
                plan.dtype,
                plan.local_shape.clone(),
                nbytes,
                plan.tensor_scale,
                move |out| {
                    out.write_all(&swz)?;
                    Ok(())
                },
            )?;
        }
        Op::Expert { kind, shader } => {
            let src_rb = shader.row_bytes(*kind, false);
            let dst_rb = shader.row_bytes(*kind, true);
            let rows_src = shader.src_rows;
            let rows_dst = shader.local_rows;
            let experts = shader.experts;
            match shader.mode {
                ExpertMode::RowHalf => {
                    let src_expert = rows_src * src_rb;
                    let dst_expert = rows_dst * dst_rb;
                    builder.push_tensor_streaming(
                        plan.name.clone(),
                        plan.dtype,
                        plan.local_shape.clone(),
                        nbytes,
                        plan.tensor_scale,
                        |out| {
                            let mut buf = vec![0u8; dst_expert.clamp(1, COPY_CHUNK_BYTES)];
                            for e in 0..experts {
                                let rel = (e * src_expert + rank * dst_expert) as u64;
                                copy_entry_range_buf(
                                    reader,
                                    src_file,
                                    src_entry,
                                    rel,
                                    dst_expert as u64,
                                    out,
                                    &mut buf,
                                )?;
                            }
                            Ok(())
                        },
                    )?;
                }
                ExpertMode::ColHalf => {
                    let src_expert = rows_src * src_rb;
                    let dst_expert = rows_dst * dst_rb;
                    builder.push_tensor_streaming(
                        plan.name.clone(),
                        plan.dtype,
                        plan.local_shape.clone(),
                        nbytes,
                        plan.tensor_scale,
                        |out| {
                            let mut sbuf = vec![0u8; src_expert];
                            let mut dbuf = vec![0u8; dst_expert];
                            for e in 0..experts {
                                reader.read_entry_range(
                                    src_file,
                                    src_entry,
                                    (e * src_expert) as u64,
                                    &mut sbuf,
                                )?;
                                for rr in 0..rows_src {
                                    let so = rr * src_rb + rank * dst_rb;
                                    let d0 = rr * dst_rb;
                                    dbuf[d0..d0 + dst_rb].copy_from_slice(&sbuf[so..so + dst_rb]);
                                }
                                out.write_all(&dbuf)?;
                            }
                            Ok(())
                        },
                    )?;
                }
            }
        }
        Op::ExpertPretransposeU8 { .. } | Op::ExpertPretransposeSc { .. } => {
            return Err(invalid(
                &plan.name,
                "pretranspose W2 entry must be written through write_entry_pair",
            ));
        }
        Op::Conv1d { shader } => {
            let src_buf = read_full_entry(reader, src_file, src_entry)?;
            let src_rb = shader.src_cols * 4;
            let dst_rb = shader.local_cols * 4;
            let mut out_buf = Vec::with_capacity(shader.taps * dst_rb);
            for tap in 0..shader.taps {
                let base = tap * src_rb;
                for sp in &shader.spans[rank] {
                    let start = base + sp.start * 4;
                    let len = sp.len * 4;
                    out_buf.extend_from_slice(&src_buf[start..start + len]);
                }
            }
            builder.push_tensor_streaming(
                plan.name.clone(),
                plan.dtype,
                plan.local_shape.clone(),
                nbytes,
                plan.tensor_scale,
                move |out| {
                    out.write_all(&out_buf)?;
                    Ok(())
                },
            )?;
        }
        Op::RowGather { op } => {
            let spans = &op.spans[rank];
            let src_rb = op.src_row_bytes;
            builder.push_tensor_streaming(
                plan.name.clone(),
                plan.dtype,
                plan.local_shape.clone(),
                nbytes,
                plan.tensor_scale,
                |out| {
                    let max_span = spans.iter().map(|sp| sp.len * src_rb).max().unwrap_or(1);
                    let mut buf = vec![0u8; max_span.clamp(1, COPY_CHUNK_BYTES)];
                    for sp in spans {
                        copy_entry_range_buf(
                            reader,
                            src_file,
                            src_entry,
                            (sp.start * src_rb) as u64,
                            (sp.len * src_rb) as u64,
                            out,
                            &mut buf,
                        )?;
                    }
                    Ok(())
                },
            )?;
        }
        Op::HeadVec { half_elems } => {
            let rel_off = (rank * *half_elems * 4) as u64;
            builder.push_tensor_streaming(
                plan.name.clone(),
                plan.dtype,
                plan.local_shape.clone(),
                nbytes,
                plan.tensor_scale,
                |out| copy_entry_range(reader, src_file, src_entry, rel_off, nbytes, out),
            )?;
        }
    }
    Ok(())
}

fn config_matches(a: &NemoChonkConfig, b: &NemoChonkConfig) -> bool {
    match (serde_json::to_value(a), serde_json::to_value(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

struct ExpectedOutput<'a> {
    src_manifest: &'a NcBinManifest,
    plans: &'a [PlannedEntry],
    local_cfg: &'a NemoChonkConfig,
    replicated_groups: &'a [String],
    w2_col_major: bool,
    lm_head_stripe_rows: usize,
}

fn validate_output_file(
    path: &Path,
    rank: usize,
    exp: &ExpectedOutput<'_>,
) -> Result<(), WeightsError> {
    let src_manifest = exp.src_manifest;
    let plans = exp.plans;
    let local_cfg = exp.local_cfg;
    let expected_replicated_groups = exp.replicated_groups;
    let expected_w2_col_major = exp.w2_col_major;
    let expected_lm_head_stripe_rows = exp.lm_head_stripe_rows;
    let reader = NcBinReader::open_manifest(path)?;
    let m = reader.manifest();
    if m.version != 1 {
        return Err(WeightsError::CorruptImage(format!(
            "rank {rank}: output version {} != 1",
            m.version
        )));
    }
    if m.lm_head_quant != src_manifest.lm_head_quant {
        return Err(WeightsError::CorruptImage(format!(
            "rank {rank}: lm_head_quant not copied from source"
        )));
    }
    if m.include_mtp != src_manifest.include_mtp {
        return Err(WeightsError::CorruptImage(format!(
            "rank {rank}: include_mtp not copied from source"
        )));
    }
    if m.w2_col_major != expected_w2_col_major {
        return Err(WeightsError::CorruptImage(format!(
            "rank {rank}: w2_col_major {} != expected {expected_w2_col_major}",
            m.w2_col_major
        )));
    }
    if m.tp_replicated_groups != expected_replicated_groups {
        return Err(WeightsError::CorruptImage(format!(
            "rank {rank}: tp_replicated_groups {:?} != expected {:?}",
            m.tp_replicated_groups, expected_replicated_groups
        )));
    }
    if m.tp_lm_head_stripe_rows != expected_lm_head_stripe_rows {
        return Err(WeightsError::CorruptImage(format!(
            "rank {rank}: tp_lm_head_stripe_rows {} != expected {expected_lm_head_stripe_rows}",
            m.tp_lm_head_stripe_rows
        )));
    }
    if !config_matches(&m.config, local_cfg) {
        return Err(WeightsError::CorruptImage(format!(
            "rank {rank}: manifest config does not match requested TP2 local geometry"
        )));
    }
    if m.data_offset != DATA_ALIGN as u64 {
        return Err(WeightsError::CorruptImage(format!(
            "rank {rank}: output data_offset {} != {DATA_ALIGN}",
            m.data_offset
        )));
    }
    if m.data_len % DIRECT_BLOCK_SIZE as u64 != 0 {
        return Err(WeightsError::CorruptImage(format!(
            "rank {rank}: output data_len {} not {DIRECT_BLOCK_SIZE}-aligned",
            m.data_len
        )));
    }
    let file_len = std::fs::metadata(path)?.len();
    let expected_len = m
        .data_offset
        .checked_add(m.data_len)
        .ok_or_else(|| WeightsError::CorruptImage("output file length overflow".into()))?;
    if file_len != expected_len {
        return Err(WeightsError::CorruptImage(format!(
            "rank {rank}: file length {file_len} != data_offset+data_len {expected_len}"
        )));
    }
    if m.entries.len() != plans.len() || m.entries.len() != src_manifest.entries.len() {
        return Err(WeightsError::CorruptImage(format!(
            "rank {rank}: entry count {} != source {}",
            m.entries.len(),
            src_manifest.entries.len()
        )));
    }
    let mut seen: HashSet<&str> = HashSet::with_capacity(m.entries.len());
    for (i, (out_e, plan)) in m.entries.iter().zip(plans.iter()).enumerate() {
        if plan.src_idx != i {
            return Err(WeightsError::CorruptImage(format!(
                "rank {rank}: plan/entry order mismatch at {i}"
            )));
        }
        let src_e = &src_manifest.entries[plan.src_idx];
        if !seen.insert(out_e.name.as_str()) {
            return Err(WeightsError::CorruptImage(format!(
                "rank {rank}: duplicate output tensor '{}'",
                out_e.name
            )));
        }
        if out_e.name != plan.name || out_e.name != src_e.name {
            return Err(WeightsError::CorruptImage(format!(
                "rank {rank}: tensor name '{}' != expected '{}'",
                out_e.name, plan.name
            )));
        }
        if out_e.dtype != plan.dtype || out_e.dtype != src_e.dtype {
            return Err(invalid(
                &out_e.name,
                format!("rank {rank}: dtype {:?} mismatch", out_e.dtype),
            ));
        }
        if out_e.shape != plan.local_shape {
            return Err(invalid(
                &out_e.name,
                format!(
                    "rank {rank}: shape {:?} != expected local shape {:?}",
                    out_e.shape, plan.local_shape
                ),
            ));
        }
        if out_e.tensor_scale.to_bits() != src_e.tensor_scale.to_bits() {
            return Err(invalid(
                &out_e.name,
                format!("rank {rank}: tensor_scale not copied from source"),
            ));
        }
        let expected_nbytes = shape_nbytes(out_e.dtype, &out_e.shape)
            .ok_or_else(|| invalid(&out_e.name, "output shape byte-size overflow"))?;
        if out_e.nbytes != expected_nbytes {
            return Err(invalid(
                &out_e.name,
                format!(
                    "rank {rank}: nbytes {} != shape-expected {expected_nbytes}",
                    out_e.nbytes
                ),
            ));
        }
        if out_e.offset % TENSOR_ALIGN as u64 != 0 {
            return Err(WeightsError::CorruptImage(format!(
                "rank {rank}: tensor '{}' offset {} misaligned",
                out_e.name, out_e.offset
            )));
        }
        let end = out_e
            .offset
            .checked_add(out_e.nbytes)
            .ok_or_else(|| invalid(&out_e.name, "output offset + nbytes overflow"))?;
        if end > m.data_len {
            return Err(WeightsError::CorruptImage(format!(
                "rank {rank}: tensor '{}' range {}..{end} exceeds data_len {}",
                out_e.name, out_e.offset, m.data_len
            )));
        }
    }
    Ok(())
}

pub fn shard_ncbin_to_tp2(src: &Path, out_dir: &Path) -> Result<Vec<NcBinManifest>, WeightsError> {
    shard_ncbin_to_tp2_with_options(src, out_dir, TpShardOptions::default())
}

pub fn shard_ncbin_to_tp2_with_options(
    src: &Path,
    out_dir: &Path,
    opts: TpShardOptions,
) -> Result<Vec<NcBinManifest>, WeightsError> {
    if !opts.shard_lm_head && opts.lm_head_stripe_rows != 0 {
        return Err(WeightsError::CorruptImage(
            "lm_head_stripe_rows requires shard_lm_head=true".into(),
        ));
    }
    let replicate_groups = normalize_replicate_groups(&opts.replicate_groups)?;
    let groups = ReplicatedGroups::from_groups(&replicate_groups);
    let reader = NcBinReader::open_manifest(src)?;
    let src_file = reader.open_payload_file()?;
    let file_len = src_file.metadata()?.len();
    validate_source_manifest(&reader, file_len)?;
    let src_manifest = reader.manifest().clone();
    let geo = build_geo(&src_manifest.config)?;
    let effective_stripe_rows = if opts.shard_lm_head {
        let _ = lm_head_row_spans(geo.vocab, opts.lm_head_stripe_rows)?;
        opts.lm_head_stripe_rows
    } else {
        0
    };
    let out_w2_col_major = src_manifest.w2_col_major || opts.pretranspose_w2;
    let local_cfg = make_local_config(&src_manifest.config);
    let by_name: HashMap<String, usize> = src_manifest
        .entries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.name.clone(), i))
        .collect();
    let ctx = PlanCtx {
        cfg: &src_manifest.config,
        geo: &geo,
        w2_col_major: src_manifest.w2_col_major,
        pretranspose_w2: opts.pretranspose_w2,
        shard_lm_head: opts.shard_lm_head,
        lm_head_stripe_rows: effective_stripe_rows,
        shard_latent_up: opts.shard_latent_up,
        groups,
        by_name: &by_name,
        entries: &src_manifest.entries,
    };
    let mut plans = Vec::with_capacity(src_manifest.entries.len());
    for (i, entry) in src_manifest.entries.iter().enumerate() {
        plans.push(plan_entry(entry, i, &ctx)?);
    }

    std::fs::create_dir_all(out_dir)?;
    let tmp0 = out_dir.join("rank0.ncbin.tmp");
    let tmp1 = out_dir.join("rank1.ncbin.tmp");
    let final0 = out_dir.join("rank0.ncbin");
    let final1 = out_dir.join("rank1.ncbin");

    let result = (|| -> Result<Vec<NcBinManifest>, WeightsError> {
        let mut builders = [NcBinBuilder::create(&tmp0)?, NcBinBuilder::create(&tmp1)?];
        for builder in &mut builders {
            builder.set_tp_replicated_groups(replicate_groups.clone());
            builder.set_tp_lm_head_stripe_rows(effective_stripe_rows);
        }
        let mut pending_w2_sc: HashMap<String, [Vec<u8>; 2]> = HashMap::new();
        for plan in &plans {
            match &plan.op {
                Op::ExpertPretransposeU8 {
                    experts,
                    latent,
                    inter,
                    sc_entry_idx,
                    sc_name,
                } => {
                    let u8_entry = &src_manifest.entries[plan.src_idx];
                    let sc_entry = &src_manifest.entries[*sc_entry_idx];
                    let pair = pretranspose_expert_pair(
                        &reader,
                        &src_file,
                        u8_entry,
                        sc_entry,
                        *experts,
                        *latent,
                        *inter,
                    )?;
                    let nbytes = shape_nbytes(plan.dtype, &plan.local_shape)
                        .ok_or_else(|| invalid(&plan.name, "local shape byte-size overflow"))?;
                    for (rank, bytes) in pair.u8_ranks.into_iter().enumerate() {
                        builders[rank].push_tensor_streaming(
                            plan.name.clone(),
                            plan.dtype,
                            plan.local_shape.clone(),
                            nbytes,
                            plan.tensor_scale,
                            move |out| {
                                out.write_all(&bytes)?;
                                Ok(())
                            },
                        )?;
                    }
                    pending_w2_sc.insert(sc_name.clone(), pair.sc_ranks);
                }
                Op::ExpertPretransposeSc {
                    experts,
                    latent,
                    inter,
                } => {
                    let [s0, s1] = if let Some(pair) = pending_w2_sc.remove(&plan.name) {
                        pair
                    } else {
                        let base = plan.name.strip_suffix(".w2_sc").ok_or_else(|| {
                            invalid(&plan.name, "pretranspose W2 scale entry must end with .w2_sc")
                        })?;
                        let u8_name = format!("{base}.w2_u8");
                        let &u8_idx = by_name
                            .get(&u8_name)
                            .ok_or(WeightsError::MissingTensor(u8_name))?;
                        let u8_entry = &src_manifest.entries[u8_idx];
                        let sc_entry = &src_manifest.entries[plan.src_idx];
                        pretranspose_expert_pair(
                            &reader,
                            &src_file,
                            u8_entry,
                            sc_entry,
                            *experts,
                            *latent,
                            *inter,
                        )?
                        .sc_ranks
                    };
                    let nbytes = shape_nbytes(plan.dtype, &plan.local_shape)
                        .ok_or_else(|| invalid(&plan.name, "local shape byte-size overflow"))?;
                    for (rank, bytes) in [s0, s1].into_iter().enumerate() {
                        builders[rank].push_tensor_streaming(
                            plan.name.clone(),
                            plan.dtype,
                            plan.local_shape.clone(),
                            nbytes,
                            plan.tensor_scale,
                            move |out| {
                                out.write_all(&bytes)?;
                                Ok(())
                            },
                        )?;
                    }
                }
                _ => {
                    for (rank, builder) in builders.iter_mut().enumerate() {
                        write_entry(builder, rank, plan, &reader, &src_file)?;
                    }
                }
            }
        }
        let [b0, b1] = builders;
        let m0 = b0.finish_with_layout(
            local_cfg.clone(),
            src_manifest.lm_head_quant,
            src_manifest.include_mtp,
            out_w2_col_major,
        )?;
        let m1 = b1.finish_with_layout(
            local_cfg.clone(),
            src_manifest.lm_head_quant,
            src_manifest.include_mtp,
            out_w2_col_major,
        )?;
        let expected = ExpectedOutput {
            src_manifest: &src_manifest,
            plans: &plans,
            local_cfg: &local_cfg,
            replicated_groups: &replicate_groups,
            w2_col_major: out_w2_col_major,
            lm_head_stripe_rows: effective_stripe_rows,
        };
        validate_output_file(&tmp0, 0, &expected)?;
        validate_output_file(&tmp1, 1, &expected)?;
        std::fs::rename(&tmp0, &final0)?;
        std::fs::rename(&tmp1, &final1)?;
        Ok(vec![m0, m1])
    })();

    if result.is_err() {
        let _ = std::fs::remove_file(&tmp0);
        let _ = std::fs::remove_file(&tmp1);
    }
    result
}
