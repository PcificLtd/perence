use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
#[cfg(feature = "tp2")]
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use tracing::info;

use nemochonk_core::config::{
    DSA_HEAD_DIM, DSA_INDEXER_HEAD_DIM, DSA_INDEXER_N_HEADS, DSA_INDEXER_TOPK, FfnType,
    GDP_CONV_KERNEL, HIDDEN_SIZE, KvCacheDType, LocalTpGeo, MixerType, MOE_NUM_EXPERTS, MOE_TOP_K,
    NemoChonkConfig, TpConfig, VOCAB_SIZE,
};
#[cfg(test)]
use nemochonk_core::config::{
    GDP_N_V_HEADS, GDP_NUM_HOUSEHOLDER, GDP_QK_HEAD_DIM, GDP_V_HEAD_DIM, MOE_EXPERT_HIDDEN_DIM,
};
use nemochonk_core::{Gb10GreenCtxLadder, LmHeadQuant, MAX_L2_PERSIST_BYTES};
use nemochonk_weights::ncbin::{
    AlignedHostBuffer, DEFAULT_READERS, DirectReadPool, NcBinReader, ReadJob, StreamLoadOptions,
};

use crate::cuda_driver::{
    Bf16GemmSpec, CuDevicePtr, CuEvent, CuStream, CublasLt, CudaDriver, Fp4GemmSpec, GraphExec,
    GreenCtxPair, MappedHostBuffer, VmmHandlePrefetcher, VmmSlab,
};
use crate::prefix_cache::PrefixIndex;

macro_rules! tp_trace {
    ($engine:expr, $($arg:tt)*) => {
        if $engine.tp_trace {
            let seq = $engine.trace_seq.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "[TP_TRACE] rank={} seq={} {}",
                $engine.opts.tp_rank,
                seq,
                format_args!($($arg)*)
            );
        }
    };
}

const DSA_TILED32_SMEM_BYTES: usize = 50_176;

pub type MixedStepLogits = (Option<Vec<f32>>, Vec<Vec<f32>>);

#[derive(Clone, Copy)]
struct ForwardBatch {
    m: usize,
    num_seqs: usize,
    max_pos: usize,
    capture_ssm_snaps: bool,
    snap_stride: usize,
    score_stride_override: Option<usize>,
}

#[derive(Clone, Copy)]
struct DsaCacheView {
    kv_pool: CuDevicePtr,
    idx_k_pool: CuDevicePtr,
    pos_ptr: CuDevicePtr,
    kv_is_fp8: bool,
    score_stride_override: Option<usize>,
}

const PAGE_TOKENS: usize = 64;
const KV_FP8_ROW_BYTES: usize = 528;
const KV_BF16_ROW_BYTES: usize = 1024;
const IDX_FP8_ROW_BYTES: usize = 132;
#[cfg(test)]
const GDP_CONV_DIM: usize = 16_896;
const GDP_LAYERS: usize = 32;
#[cfg(test)]
const GDP_DB_DIM: usize = GDP_N_V_HEADS * (1 + GDP_NUM_HOUSEHOLDER);
#[cfg(test)]
const GDP_REPLAY_ROW_ELEMS: usize = GDP_CONV_DIM * 2 + GDP_DB_DIM;
#[cfg(test)]
const GDP_SSM_LAYER_BYTES: usize = GDP_N_V_HEADS * GDP_V_HEAD_DIM * GDP_QK_HEAD_DIM * 4;
#[cfg(test)]
const GDP_SSM_SLOT_BYTES: usize = GDP_LAYERS * GDP_SSM_LAYER_BYTES;
pub const MAX_PREFIX_CHECKPOINTS: usize = 32;
const MAX_PREFIX_CHECKPOINTS_HARD_CAP: usize = 128;

pub fn compute_max_prefix_checkpoints(env_opt: Option<usize>) -> usize {
    env_opt
        .unwrap_or(MAX_PREFIX_CHECKPOINTS)
        .clamp(MAX_PREFIX_CHECKPOINTS, MAX_PREFIX_CHECKPOINTS_HARD_CAP)
}

#[inline]
const fn default_tp_gdp_v4() -> bool {
    true
}

#[cfg(any(feature = "tp2", test))]
#[inline]
const fn default_tp_async_connect() -> bool {
    true
}

#[inline]
const fn default_moe_w1_mxf4_min_m() -> usize {
    64
}

#[inline]
const fn default_moe_w2_tc_min_m() -> usize {
    128
}

#[cfg(any(feature = "tp2", test))]
#[inline]
const fn default_tp_prefill_fp8_ar() -> bool {
    true
}

#[inline]
const fn default_gdp_affine_min_t() -> usize {
    256
}

#[inline]
const fn use_lm_head_r4_for(m: usize, has_r4: bool) -> bool {
    has_r4 && m > 0 && m <= MAX_MTP_WIN
}

#[cfg(any(feature = "tp2", test))]
#[inline]
fn fp8_blk32_chunk_elems(max_bytes: usize) -> usize {
    ((max_bytes / 34) * 32).max(32)
}

#[cfg(any(feature = "tp2", test))]
#[inline]
const fn use_fp8_wire_for(enabled: bool, m: usize, min_m: usize) -> bool {
    enabled && m >= min_m
}
pub const TP_AR_CHUNK_KIB_DEFAULT: usize = 768;
pub const TP_AR_CHUNK_KIB_MIN: usize = 512;
pub const TP_AR_CHUNK_KIB_MAX: usize = 8192;

pub fn compute_max_pages_total(
    max_seq_len: usize,
    tp_size: u32,
    env_total_tokens: Option<usize>,
) -> usize {
    let total_tokens = if let Some(toks) = env_total_tokens {
        toks.max(max_seq_len)
    } else if tp_size >= 2 {
        max_seq_len.saturating_mul(2).saturating_add(131_072)
    } else {
        max_seq_len.saturating_add(131_072)
    };
    total_tokens.div_ceil(PAGE_TOKENS)
}

pub fn compute_direct_io_ring_slots(
    num_chunks: usize,
    slot_bytes: usize,
    env_ring_mib: Option<usize>,
    tp_size: u32,
) -> usize {
    let target_mib = env_ring_mib
        .map(|m| m.clamp(64, 512))
        .unwrap_or(if tp_size >= 2 { 256 } else { 64 });
    let want_bytes = target_mib.saturating_mul(1024 * 1024);
    let max_slots = (want_bytes / slot_bytes.max(1)).clamp(1, 512);
    max_slots.min(num_chunks).max(1)
}

pub fn direct_io_event_stride(ring_slots: usize) -> u64 {
    ((ring_slots / 8) as u64).clamp(8, 32)
}

#[inline]
fn can_save_prefix_slot(
    active: bool,
    _slot: usize,
    seq_len: usize,
    page_tokens: usize,
    pages_len: usize,
) -> bool {
    active && seq_len > 0 && pages_len >= seq_len.div_ceil(page_tokens.max(1))
}

fn compute_prefix_state_digest(
    next_virgin_page: i32,
    free_pages: &[i32],
    page_refcounts: &[u32],
    index_digest: u64,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, next_virgin_page as u32 as u64);
    mix(&mut h, free_pages.len() as u64);
    for &p in free_pages {
        mix(&mut h, p as u32 as u64);
    }
    let used = (next_virgin_page.max(0) as usize).min(page_refcounts.len());
    mix(&mut h, used as u64);
    for (idx, &rc) in page_refcounts[..used].iter().enumerate() {
        if rc != 0 {
            mix(&mut h, idx as u64);
            mix(&mut h, rc as u64);
        }
    }
    mix(&mut h, index_digest);
    h
}

pub fn parse_tp_ar_chunk_kib(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(TP_AR_CHUNK_KIB_DEFAULT)
        .clamp(TP_AR_CHUNK_KIB_MIN, TP_AR_CHUNK_KIB_MAX)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TpReplicatedGroups {
    pub shared: bool,
    pub dense: bool,
    pub gdp_wo: bool,
    pub dsa_wo: bool,
}

impl TpReplicatedGroups {
    pub fn any(self) -> bool {
        self.shared || self.dense || self.gdp_wo || self.dsa_wo
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            shared: self.shared || other.shared,
            dense: self.dense || other.dense,
            gdp_wo: self.gdp_wo || other.gdp_wo,
            dsa_wo: self.dsa_wo || other.dsa_wo,
        }
    }
}

/// Parse the `PERENCE_TP_REPLICATED_GROUPS` env fallback. Unknown names are
/// ignored (legacy env behavior), while known round-6 wo groups are accepted.
pub fn parse_tp_replicated_env_flags(raw: &str) -> TpReplicatedGroups {
    let mut out = TpReplicatedGroups::default();
    for part in raw.split(',') {
        match part.trim().to_ascii_lowercase().as_str() {
            "shared" => out.shared = true,
            "dense" => out.dense = true,
            "gdp_wo" => out.gdp_wo = true,
            "dsa_wo" => out.dsa_wo = true,
            _ => {}
        }
    }
    out
}

pub fn parse_tp_replicated_groups(raw: &str) -> (bool, bool) {
    let f = parse_tp_replicated_env_flags(raw);
    (f.shared, f.dense)
}

/// Parse all manifest-declared replicated groups (fail closed on unknown names).
pub fn parse_tp_replicated_group_flags(groups: &[String]) -> Result<TpReplicatedGroups, String> {
    let mut out = TpReplicatedGroups::default();
    for raw in groups {
        match raw.trim().to_ascii_lowercase().as_str() {
            "shared" => out.shared = true,
            "dense" => out.dense = true,
            "gdp_wo" => out.gdp_wo = true,
            "dsa_wo" => out.dsa_wo = true,
            "" => {}
            other => return Err(format!("unknown replicated group '{other}'")),
        }
    }
    Ok(out)
}

/// Legacy tuple view of manifest-declared groups (shared, dense).
pub fn parse_tp_replicated_group_list(groups: &[String]) -> Result<(bool, bool), String> {
    let f = parse_tp_replicated_group_flags(groups)?;
    Ok((f.shared, f.dense))
}

/// Maximum number of token rows that fit in one row-interleaved BF16
/// all-gather payload (per-rank bytes = rows * local_cols * 2).
pub fn tp_allgather_max_rows(max_bytes: usize, local_cols: usize) -> usize {
    let row_bytes = local_cols.saturating_mul(2);
    max_bytes.checked_div(row_bytes).unwrap_or(1).max(1)
}

/// True when every `(rows, cols)` tuple is the full (unsharded) `wo` geometry
/// `[HIDDEN_SIZE, full_cols]`.
pub fn replicated_wo_shapes_match_full(
    shapes: &[(i32, i32)],
    expected_rows: usize,
    expected_cols: usize,
) -> bool {
    !shapes.is_empty()
        && shapes
            .iter()
            .all(|&(r, c)| r as usize == expected_rows && c as usize == expected_cols)
}

/// True when every `(w1_rows, w1_cols, w2_rows, w2_cols)` tuple is the full
/// (unsharded) dense-FFN or shared-expert geometry `[full_inter,3072]` /
/// `[3072,full_inter]`.
pub fn replicated_shapes_match_full(shapes: &[(i32, i32, i32, i32)], full_inter: usize) -> bool {
    !shapes.is_empty()
        && shapes.iter().all(|&(w1r, w1c, w2r, w2c)| {
            w1r as usize == full_inter
                && w1c as usize == HIDDEN_SIZE
                && w2r as usize == HIDDEN_SIZE
                && w2c as usize == full_inter
        })
}

pub fn detect_sharded_lm_head(
    target_rows: usize,
    draft_rows: Option<usize>,
    full_vocab: usize,
    tp_size: u32,
) -> Result<bool> {
    if tp_size <= 1 {
        if target_rows != full_vocab || draft_rows.is_some_and(|d| d != full_vocab) {
            bail!(
                "TP1 requires full lm_head rows={full_vocab} (got target={target_rows}, draft={draft_rows:?})"
            );
        }
        return Ok(false);
    }
    let half = full_vocab / tp_size as usize;
    if target_rows == full_vocab && draft_rows.is_none_or(|d| d == full_vocab) {
        return Ok(false);
    }
    if target_rows == half && draft_rows.is_none_or(|d| d == half) {
        return Ok(true);
    }
    bail!(
        "inconsistent or unsupported TP{tp_size} lm_head rows (expected full={full_vocab} or sharded={half}, got target={target_rows}, draft={draft_rows:?})"
    );
}

pub fn detect_sharded_latent_up(
    cols_list: &[i32],
    full_latent: usize,
    tp_size: u32,
) -> Result<bool> {
    if cols_list.is_empty() {
        return Ok(false);
    }
    if tp_size <= 1 {
        if cols_list.iter().any(|&c| c as usize != full_latent) {
            bail!("TP1 requires full moe.latent_up cols={full_latent}, got {cols_list:?}");
        }
        return Ok(false);
    }
    let half = full_latent / tp_size as usize;
    if cols_list.iter().all(|&c| c as usize == full_latent) {
        return Ok(false);
    }
    if cols_list.iter().all(|&c| c as usize == half) {
        return Ok(true);
    }
    bail!(
        "inconsistent or unsupported TP{tp_size} moe.latent_up cols (expected all {full_latent} or all {half}, first={:?})",
        cols_list.first()
    );
}

pub fn local_to_global_vocab_idx(
    local_idx: usize,
    local_vocab: usize,
    rank: u32,
    tp_size: u32,
    stripe_rows: usize,
) -> usize {
    if tp_size <= 1 {
        return local_idx;
    }
    if stripe_rows == 0 {
        return (rank as usize) * local_vocab + local_idx;
    }
    let tp = tp_size as usize;
    (local_idx / stripe_rows) * (stripe_rows * tp)
        + (rank as usize) * stripe_rows
        + (local_idx % stripe_rows)
}

pub fn compute_draft_shortlist_local(
    draft_vocab: usize,
    local_vocab: usize,
    rank: u32,
    tp_size: u32,
    stripe_rows: usize,
) -> usize {
    if tp_size <= 1 {
        return draft_vocab.min(local_vocab);
    }
    if stripe_rows == 0 {
        let start = (rank as usize) * local_vocab;
        return draft_vocab.saturating_sub(start).min(local_vocab);
    }
    let tp = tp_size as usize;
    let group = stripe_rows * tp;
    let full_groups = draft_vocab / group;
    let rem = draft_vocab % group;
    let rank_start = (rank as usize) * stripe_rows;
    let rank_rem = rem.saturating_sub(rank_start).min(stripe_rows);
    (full_groups * stripe_rows + rank_rem).min(local_vocab)
}

#[derive(Default)]
struct TpProfile {
    enabled: bool,
    row_gemv_calls: AtomicU64,
    row_gemv_ns: AtomicU64,
    row_cublas_calls: AtomicU64,
    row_cublas_ns: AtomicU64,
    row_cast_calls: AtomicU64,
    row_cast_ns: AtomicU64,
    ar_calls: AtomicU64,
    ar_ns: AtomicU64,
    ar_bytes: AtomicU64,
    ar_fused_calls: AtomicU64,
    ar_fused_ns: AtomicU64,
    ar_fused_bytes: AtomicU64,
    ar_bf16_calls: AtomicU64,
    ar_bf16_ns: AtomicU64,
    ar_bf16_bytes: AtomicU64,
    wo_ag_calls: AtomicU64,
    wo_ag_ns: AtomicU64,
    wo_ag_bytes: AtomicU64,
    moe_sum_calls: AtomicU64,
    moe_sum_ns: AtomicU64,
    moe_norm_calls: AtomicU64,
    moe_norm_ns: AtomicU64,
    decode_steps: AtomicU64,
    decode_ns: AtomicU64,
    mtp_steps: AtomicU64,
    mtp_ns: AtomicU64,
    mtp_depth_counts: [AtomicU64; MAX_MTP_DEPTH],
    prefill_calls: AtomicU64,
    prefill_ns: AtomicU64,
    last_report: Mutex<Option<Instant>>,
}

impl TpProfile {
    fn new() -> Self {
        let enabled = std::env::var("PERENCE_TP_PROFILE")
            .ok()
            .map(|v| !matches!(v.trim(), "" | "0" | "false" | "off" | "no"))
            .unwrap_or(false);
        Self {
            enabled,
            last_report: Mutex::new(enabled.then(Instant::now)),
            ..Self::default()
        }
    }

    fn record(calls: &AtomicU64, ns: &AtomicU64, elapsed: std::time::Duration) {
        calls.fetch_add(1, Ordering::Relaxed);
        ns.fetch_add(elapsed.as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
    }

    fn print_summary(&self, reason: &str, tp_stats: Option<&str>) {
        if !self.enabled {
            return;
        }
        let ms = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e6;
        let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let dec_n = n(&self.decode_steps).max(1);
        let mtp_n = n(&self.mtp_steps).max(1);
        let pf_n = n(&self.prefill_calls).max(1);
        let mut line = format!(
            "[TP_PROFILE] reason={reason} decode_steps={} decode_avg_ms={:.3} decode_total_ms={:.1} mtp_steps={} mtp_avg_ms={:.3} mtp_depths=d1:{},d2:{},d3:{},d4:{},d5:{} prefill_calls={} prefill_avg_ms={:.2} row_gemv={}/{:.1}ms row_cublas={}/{:.1}ms row_cast={}/{:.1}ms ar_f32={}/{:.1}ms/{}B ar_fused={}/{:.1}ms/{}B ar_bf16={}/{:.1}ms/{}B wo_ag={}/{:.1}ms/{}B moe_sum={}/{:.1}ms moe_norm={}/{:.1}ms",
            dec_n,
            ms(&self.decode_ns) / dec_n as f64,
            ms(&self.decode_ns),
            mtp_n,
            ms(&self.mtp_ns) / mtp_n as f64,
            n(&self.mtp_depth_counts[0]),
            n(&self.mtp_depth_counts[1]),
            n(&self.mtp_depth_counts[2]),
            n(&self.mtp_depth_counts[3]),
            n(&self.mtp_depth_counts[4]),
            pf_n,
            ms(&self.prefill_ns) / pf_n as f64,
            n(&self.row_gemv_calls),
            ms(&self.row_gemv_ns),
            n(&self.row_cublas_calls),
            ms(&self.row_cublas_ns),
            n(&self.row_cast_calls),
            ms(&self.row_cast_ns),
            n(&self.ar_calls),
            ms(&self.ar_ns),
            n(&self.ar_bytes),
            n(&self.ar_fused_calls),
            ms(&self.ar_fused_ns),
            n(&self.ar_fused_bytes),
            n(&self.ar_bf16_calls),
            ms(&self.ar_bf16_ns),
            n(&self.ar_bf16_bytes),
            n(&self.wo_ag_calls),
            ms(&self.wo_ag_ns),
            n(&self.wo_ag_bytes),
            n(&self.moe_sum_calls),
            ms(&self.moe_sum_ns),
            n(&self.moe_norm_calls),
            ms(&self.moe_norm_ns),
        );
        if let Some(stats) = tp_stats {
            line.push(' ');
            line.push_str(stats);
        }
        eprintln!("{line}");
    }

    fn maybe_periodic(&self, reason: &str, tp_stats: Option<&str>) {
        if !self.enabled {
            return;
        }
        let now = Instant::now();
        let due = match self.last_report.lock() {
            Ok(mut g) => match *g {
                Some(last) if now.duration_since(last).as_secs_f64() < 5.0 => false,
                _ => {
                    *g = Some(now);
                    true
                }
            },
            Err(_) => false,
        };
        if due {
            self.print_summary(reason, tp_stats);
        }
    }
}
const MAX_SPLIT_K: usize = 8;
const ACT_NVFP4_TS: f32 = 1.0 / 8.0;
const MAX_MTP_DEPTH: usize = 5;
const MAX_MTP_WIN: usize = MAX_MTP_DEPTH + 1;
#[cfg(test)]
const GDP_REPLAY_WIN_BYTES: usize = GDP_LAYERS * MAX_MTP_WIN * GDP_REPLAY_ROW_ELEMS * 2;

#[inline]
fn gdp_ssm_layer_bytes_for(geo: &LocalTpGeo) -> usize {
    geo.gdp_n_v_heads * geo.gdp_v_head_dim * geo.gdp_qk_head_dim * 4
}

#[inline]
fn gdp_ssm_slot_bytes_for(geo: &LocalTpGeo) -> usize {
    GDP_LAYERS * gdp_ssm_layer_bytes_for(geo)
}

#[inline]
fn gdp_conv_layer_bytes_for(geo: &LocalTpGeo) -> usize {
    (GDP_CONV_KERNEL - 1) * geo.gdp_conv_dim * 2
}

#[inline]
fn gdp_conv_slot_bytes_for(geo: &LocalTpGeo) -> usize {
    GDP_LAYERS * gdp_conv_layer_bytes_for(geo)
}

#[inline]
fn gdp_replay_row_elems_for(geo: &LocalTpGeo) -> usize {
    geo.gdp_conv_dim * 2 + geo.gdp_db_dim
}

#[inline]
fn gdp_replay_win_bytes_for(geo: &LocalTpGeo) -> usize {
    GDP_LAYERS * MAX_MTP_WIN * gdp_replay_row_elems_for(geo) * 2
}

#[inline]
fn gdp_affine_a_bytes_for(geo: &LocalTpGeo) -> usize {
    GDP_AFFINE_MAX_CHUNKS * geo.gdp_n_v_heads * 128 * 128 * 2
}

#[inline]
fn gdp_affine_b_bytes_for(geo: &LocalTpGeo) -> usize {
    GDP_AFFINE_MAX_CHUNKS * geo.gdp_n_v_heads * 64 * 128 * 2
}

#[inline]
fn gdp_affine_s_bytes_for(geo: &LocalTpGeo) -> usize {
    GDP_AFFINE_MAX_CHUNKS * geo.gdp_n_v_heads * 64 * 128 * 4
}

#[inline]
fn gdp_affine_qeff_bytes_for(geo: &LocalTpGeo) -> usize {
    GDP_AFFINE_WIN_TOKENS * geo.gdp_n_v_heads * 128 * 2
}
const DSA_STRIPE_CAP: usize = 2_560;
const DSA_STRIPE_MAX_Q_STRIPES: usize = 48;
const DSA_STRIPE_SMEM_BYTES: usize = 83_200;
const GDP_CHUNKWY_SMEM_BYTES: usize = 62_464;
const GDP_PCHUNK_WY_AB_SMEM_BYTES: usize = 96_896;
const GDP_AFFINE_MAX_CHUNKS: usize = 16;
const GDP_AFFINE_WIN_TOKENS: usize = GDP_AFFINE_MAX_CHUNKS * 128;
#[cfg(test)]
const GDP_AFFINE_A_BYTES: usize = GDP_AFFINE_MAX_CHUNKS * GDP_N_V_HEADS * 128 * 128 * 2;
#[cfg(test)]
const GDP_AFFINE_B_BYTES: usize = GDP_AFFINE_MAX_CHUNKS * GDP_N_V_HEADS * 64 * 128 * 2;
#[cfg(test)]
const GDP_AFFINE_S_BYTES: usize = GDP_AFFINE_MAX_CHUNKS * GDP_N_V_HEADS * 64 * 128 * 4;
#[cfg(test)]
const GDP_AFFINE_QEFF_BYTES: usize = GDP_AFFINE_WIN_TOKENS * GDP_N_V_HEADS * 128 * 2;
const MAX_DECODE_GRAPHS: usize = 128;
const MAX_MTP_GRAPHS: usize = 32;
const DEFAULT_MTP_STEP_MS: [f32; MAX_MTP_DEPTH] = [20.2, 23.8, 25.2, 26.8, 28.4];
const DEFAULT_MTP_COND_PRIOR: [f32; MAX_MTP_DEPTH] = [0.72, 0.58, 0.52, 0.45, 0.40];
const META_FIXED_SLOTS: usize = 64;
const META_FIXED_TOK_IDS_OFF: usize = 0;
const META_FIXED_TOK_SLOTS_OFF: usize = META_FIXED_SLOTS * 4;
const META_FIXED_TOK_POS_OFF: usize = META_FIXED_SLOTS * 8;
const META_FIXED_SEQ_STARTS_OFF: usize = META_FIXED_SLOTS * 12;
const META_FIXED_SEQ_SLOTS_OFF: usize = META_FIXED_SLOTS * 12 + 128 * 4;
const META_FIXED_TOTAL_BYTES: usize = META_FIXED_SEQ_SLOTS_OFF + META_FIXED_SLOTS * 4;
const META_FIXED_MTP_POS_OFF: usize = META_FIXED_TOTAL_BYTES;
const META_FIXED_MTP_TOTAL_BYTES: usize = META_FIXED_MTP_POS_OFF + MAX_MTP_DEPTH * 4;
const SAMPLE_FIXED_TEMPS_OFF: usize = 0;
const SAMPLE_FIXED_TOP_PS_OFF: usize = META_FIXED_SLOTS * 4;
const SAMPLE_FIXED_MIN_PS_OFF: usize = META_FIXED_SLOTS * 8;
const SAMPLE_FIXED_SEEDS_OFF: usize = META_FIXED_SLOTS * 12;
const SAMPLE_FIXED_TOTAL_BYTES: usize = META_FIXED_SLOTS * 12 + META_FIXED_SLOTS * 8;
const SAMPLE_FIXED_DRAFT_SEEDS_OFF: usize = SAMPLE_FIXED_TOTAL_BYTES;
const SAMPLE_FIXED_MTP_TOTAL_BYTES: usize = SAMPLE_FIXED_DRAFT_SEEDS_OFF + MAX_MTP_DEPTH * 8;

#[derive(Debug, Clone, Copy)]
struct PackedMetaLayout {
    tok_ids_off: usize,
    tok_slots_off: usize,
    tok_pos_off: usize,
    seq_starts_off: usize,
    seq_slots_off: usize,
    total_bytes: usize,
}

fn pack_decode_meta(
    out: &mut Vec<u8>,
    tok_ids: &[i32],
    tok_slots: &[i32],
    tok_pos: &[i32],
    seq_starts: &[i32],
    seq_slots: &[i32],
) -> PackedMetaLayout {
    out.clear();
    let tok_ids_off = out.len();
    out.extend_from_slice(bytemuck::cast_slice(tok_ids));
    let tok_slots_off = out.len();
    out.extend_from_slice(bytemuck::cast_slice(tok_slots));
    let tok_pos_off = out.len();
    out.extend_from_slice(bytemuck::cast_slice(tok_pos));
    let seq_starts_off = out.len();
    out.extend_from_slice(bytemuck::cast_slice(seq_starts));
    let seq_slots_off = out.len();
    out.extend_from_slice(bytemuck::cast_slice(seq_slots));
    PackedMetaLayout {
        tok_ids_off,
        tok_slots_off,
        tok_pos_off,
        seq_starts_off,
        seq_slots_off,
        total_bytes: out.len(),
    }
}

fn bucket_score_stride(
    max_pos: usize,
    page_tokens: usize,
    min_topk: usize,
    max_stride: usize,
) -> Option<usize> {
    if max_pos < min_topk {
        return None;
    }
    let min_bucket = (min_topk.saturating_mul(2)).max(page_tokens);
    let raw = (max_pos + 1).div_ceil(page_tokens) * page_tokens;
    let bucket = raw.max(min_bucket).next_power_of_two();
    Some(bucket.min(max_stride))
}

#[inline]
fn dsa_uses_fused16(m: usize, num_seqs: usize, fused16_min_m: usize) -> bool {
    (num_seqs == 1 && m >= 8) || m >= fused16_min_m
}

#[inline]
fn select_r4_scan_kernel(chunk: usize) -> &'static str {
    match chunk {
        1 => "nc_lm_head_r4_scan_b1",
        2 => "nc_lm_head_r4_scan_b2",
        3 => "nc_lm_head_r4_scan_b3",
        4 => "nc_lm_head_r4_scan_b4",
        5 => "nc_lm_head_r4_scan_b5",
        _ => "nc_lm_head_r4_scan_b6",
    }
}

#[inline]
fn select_lm_head_fp8_tc_kernel(m: usize) -> Option<&'static str> {
    match m {
        9..=16 => Some("nc_lm_head_fp8_tc_m16"),
        17..=32 => Some("nc_lm_head_fp8_tc_m32"),
        33..=64 => Some("nc_lm_head_fp8_tc_m64"),
        _ => None,
    }
}

#[inline]
fn use_bf16_r1_kernel(n: usize, m: usize, enabled: bool) -> bool {
    enabled && m <= 4 && n <= 512
}

#[inline]
fn select_lm_head_fp8_tc_fused_kernel(m: usize, greedy: bool) -> Option<(&'static str, i32)> {
    match (m, greedy) {
        (9..=16, true) => Some(("nc_lm_head_fp8_tc_m16_argmax", 192)),
        (17..=32, true) => Some(("nc_lm_head_fp8_tc_m32_argmax", 192)),
        (33..=64, true) => Some(("nc_lm_head_fp8_tc_m64_argmax", 192)),
        (9..=16, false) => Some(("nc_lm_head_fp8_tc_m16_top4", 768)),
        (17..=32, false) => Some(("nc_lm_head_fp8_tc_m32_top4", 768)),
        (33..=64, false) => Some(("nc_lm_head_fp8_tc_m64_top4", 768)),
        _ => None,
    }
}

#[inline]
fn select_lm_head_fp8_tc_pq_kernel(m: usize, greedy: bool) -> Option<(&'static str, i32)> {
    match (m, greedy) {
        (9..=16, true) => Some(("nc_lm_head_fp8_tc_pq_m16_argmax", 144)),
        (17..=32, true) => Some(("nc_lm_head_fp8_tc_pq_m32_argmax", 144)),
        (33..=64, true) => Some(("nc_lm_head_fp8_tc_pq_m64_argmax", 144)),
        (9..=16, false) => Some(("nc_lm_head_fp8_tc_pq_m16_top4", 576)),
        (17..=32, false) => Some(("nc_lm_head_fp8_tc_pq_m32_top4", 576)),
        (33..=64, false) => Some(("nc_lm_head_fp8_tc_pq_m64_top4", 576)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoeW2Kind {
    Sparse,
    SparseUnion,
    GroupedB16,
    GroupedTc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MoeGroupedPlan {
    tile_cap: i32,
    w1_kern: &'static str,
    w1_x_grid: u32,
    w2_kern: MoeW2Kind,
}

#[cfg(test)]
#[inline]
fn select_moe_grouped_plan(
    m: usize,
    w1_grouped_min_m: usize,
    w1_mxf4_min_m: usize,
    w2_grouped_min_m: usize,
    w2_tc_min_m: usize,
    use_w2_sparse_union: bool,
) -> Option<MoeGroupedPlan> {
    select_moe_grouped_plan_tp(
        m,
        (w1_grouped_min_m, w1_mxf4_min_m),
        (w2_grouped_min_m, w2_tc_min_m),
        use_w2_sparse_union,
        MOE_EXPERT_HIDDEN_DIM,
    )
}

#[inline]
fn select_moe_grouped_plan_tp(
    m: usize,
    w1_mins: (usize, usize),
    w2_mins: (usize, usize),
    use_w2_sparse_union: bool,
    moe_inter: usize,
) -> Option<MoeGroupedPlan> {
    let (w1_grouped_min_m, w1_mxf4_min_m) = w1_mins;
    let (w2_grouped_min_m, w2_tc_min_m) = w2_mins;
    if m < w1_grouped_min_m {
        return None;
    }
    if m >= w1_mxf4_min_m {
        return Some(MoeGroupedPlan {
            tile_cap: 64,
            w1_kern: "nc_moe_nvfp4_w1_grouped_b64_mxf4",
            w1_x_grid: (moe_inter / 64) as u32,
            w2_kern: if m >= w2_tc_min_m {
                MoeW2Kind::GroupedTc
            } else {
                MoeW2Kind::Sparse
            },
        });
    }
    if m >= 16 {
        return Some(MoeGroupedPlan {
            tile_cap: 16,
            w1_kern: "nc_moe_nvfp4_w1_grouped_b16",
            w1_x_grid: (moe_inter / 32) as u32,
            w2_kern: if m >= w2_grouped_min_m {
                MoeW2Kind::GroupedB16
            } else {
                MoeW2Kind::Sparse
            },
        });
    }
    Some(MoeGroupedPlan {
        tile_cap: 8,
        w1_kern: "nc_moe_nvfp4_w1_grouped",
        w1_x_grid: (moe_inter / 32) as u32,
        w2_kern: if use_w2_sparse_union {
            MoeW2Kind::SparseUnion
        } else {
            MoeW2Kind::Sparse
        },
    })
}

#[inline]
fn ssm_slot_bytes_for(geo: &LocalTpGeo, gdp_state_bf16: bool) -> usize {
    let slot = gdp_ssm_slot_bytes_for(geo);
    if gdp_state_bf16 { slot / 2 } else { slot }
}

#[inline]
fn use_gdp_fused_kernel(
    capture_ssm_snaps: bool,
    num_seqs: usize,
    use_gdp_fused: bool,
    fused_max_seqs: usize,
    use_chunkwy: bool,
    gdp_state_bf16: bool,
) -> bool {
    !gdp_state_bf16
        && use_gdp_fused
        && !use_chunkwy
        && (capture_ssm_snaps || num_seqs <= fused_max_seqs)
}

#[inline]
fn use_gdp_affine_scan(
    capture_ssm_snaps: bool,
    gdp_state_bf16: bool,
    has_affine_bufs: bool,
    num_seqs: usize,
    m: usize,
    affine_min_t: usize,
) -> bool {
    affine_min_t > 0
        && !capture_ssm_snaps
        && !gdp_state_bf16
        && has_affine_bufs
        && num_seqs == 1
        && m >= affine_min_t
}

#[inline]
fn dsa_stripe_plan(m: usize, max_pos: usize, min_pos: usize) -> Option<(usize, usize)> {
    if min_pos == 0 || m < 128 || max_pos < min_pos || max_pos < DSA_INDEXER_TOPK {
        return None;
    }
    let total_pages = (max_pos / PAGE_TOKENS) + 1;
    let (q_chunk, max_stripes) = if m >= 256 { (256usize, 24usize) } else { (128usize, 48usize) };
    let num_stripes = max_stripes.min(total_pages).max(1);
    Some((q_chunk, num_stripes))
}

#[inline]
fn use_gdp_v4_bf16_kernel(
    capture_ssm_snaps: bool,
    num_seqs: usize,
    use_gdp_fused: bool,
    fused_max_seqs: usize,
    use_chunkwy: bool,
    gdp_state_bf16: bool,
    has_gdp_v4_bf16: bool,
) -> bool {
    gdp_state_bf16
        && has_gdp_v4_bf16
        && !capture_ssm_snaps
        && use_gdp_fused
        && !use_chunkwy
        && num_seqs <= fused_max_seqs
}

#[inline]
fn select_nvfp4_gemv_ex(
    cols: i32,
    rows: i32,
    fuse_relu2: bool,
    m: usize,
    use_occ: bool,
    has_tp2_gemv: (bool, bool, bool),
) -> (&'static str, u32, u32) {
    let (has_k2048, has_k384, has_k6144) = has_tp2_gemv;
    if cols == 2048 && !fuse_relu2 && has_k2048 {
        return match m {
            1 => ("nc_gemv_nvfp4_k2048_b1", 8, 128),
            2 => ("nc_gemv_nvfp4_k2048_b2", 8, 128),
            3..=4 => ("nc_gemv_nvfp4_k2048_b4", 8, 128),
            5 => ("nc_gemv_nvfp4_k2048_b5", 8, 128),
            6 => ("nc_gemv_nvfp4_k2048_b6", 8, 128),
            _ => ("nc_gemv_nvfp4_k2048_b8", 8, 128),
        };
    }
    if cols == 384 && !fuse_relu2 && has_k384 {
        return match m {
            1 => ("nc_gemv_nvfp4_k384_b1", 16, 32),
            2 => ("nc_gemv_nvfp4_k384_b2", 16, 32),
            3..=4 => ("nc_gemv_nvfp4_k384_b4", 16, 32),
            5 => ("nc_gemv_nvfp4_k384_b5", 16, 32),
            6 => ("nc_gemv_nvfp4_k384_b6", 16, 32),
            _ => ("nc_gemv_nvfp4_k384_b8", 16, 32),
        };
    }
    if cols == 6144 && !fuse_relu2 && has_k6144 {
        return match m {
            1 => ("nc_gemv_nvfp4_k6144_b1", 4, 128),
            2 => ("nc_gemv_nvfp4_k6144_b2", 4, 128),
            3..=4 => ("nc_gemv_nvfp4_k6144_b4", 4, 128),
            5 => ("nc_gemv_nvfp4_k6144_b5", 4, 128),
            6 => ("nc_gemv_nvfp4_k6144_b6", 4, 128),
            _ => ("nc_gemv_nvfp4_k6144_b8", 4, 128),
        };
    }
    select_nvfp4_gemv(cols, rows, fuse_relu2, m, use_occ)
}

#[inline]
fn select_nvfp4_gemv(
    cols: i32,
    rows: i32,
    fuse_relu2: bool,
    m: usize,
    use_occ: bool,
) -> (&'static str, u32, u32) {
    match (cols, fuse_relu2, m) {
        (3072, true, 1) => ("nc_gemv_nvfp4_k3072_relu2_b1", 8, 128),
        (3072, true, 2) => ("nc_gemv_nvfp4_k3072_relu2_b2", 8, 128),
        (3072, true, 3..=4) => ("nc_gemv_nvfp4_k3072_relu2_b4", 8, 128),
        (3072, true, 5) => ("nc_gemv_nvfp4_k3072_relu2_b5", 8, 128),
        (3072, true, 6) => ("nc_gemv_nvfp4_k3072_relu2_b6", 8, 128),
        (3072, true, _) => ("nc_gemv_nvfp4_k3072_relu2_b8", 8, 128),
        (3072, false, 1) if use_occ && rows <= 1024 => ("nc_gemv_nvfp4_k3072_r4_b1", 4, 64),
        (3072, false, 2) if use_occ && rows <= 1024 => ("nc_gemv_nvfp4_k3072_r4_b2", 4, 64),
        (3072, false, 3..=4) if use_occ && rows <= 1024 => ("nc_gemv_nvfp4_k3072_r4_b4", 4, 64),
        (3072, false, 1) => ("nc_gemv_nvfp4_k3072_b1", 8, 128),
        (3072, false, 2) => ("nc_gemv_nvfp4_k3072_b2", 8, 128),
        (3072, false, 3..=4) => ("nc_gemv_nvfp4_k3072_b4", 8, 128),
        (3072, false, 5) => ("nc_gemv_nvfp4_k3072_b5", 8, 128),
        (3072, false, 6) => ("nc_gemv_nvfp4_k3072_b6", 8, 128),
        (3072, false, _) => ("nc_gemv_nvfp4_k3072_b8", 8, 128),
        (4096, false, 1) => ("nc_gemv_nvfp4_k4096_b1", 4, 128),
        (4096, false, 2) => ("nc_gemv_nvfp4_k4096_b2", 4, 128),
        (4096, false, 3..=4) => ("nc_gemv_nvfp4_k4096_b4", 4, 128),
        (4096, false, 5) => ("nc_gemv_nvfp4_k4096_b5", 4, 128),
        (4096, false, 6) => ("nc_gemv_nvfp4_k4096_b6", 4, 128),
        (1536, false, 1) if use_occ => ("nc_gemv_nvfp4_k1536_r8_b1", 8, 64),
        (1536, false, 2) if use_occ => ("nc_gemv_nvfp4_k1536_r8_b2", 8, 64),
        (1536, false, 3..=4) if use_occ => ("nc_gemv_nvfp4_k1536_r8_b4", 8, 64),
        (1536, false, 1) => ("nc_gemv_nvfp4_k1536_b1", 16, 128),
        (1536, false, 2) => ("nc_gemv_nvfp4_k1536_b2", 16, 128),
        (1536, false, 3..=4) => ("nc_gemv_nvfp4_k1536_b4", 16, 128),
        (1536, false, 5) => ("nc_gemv_nvfp4_k1536_b5", 16, 128),
        (1536, false, 6) => ("nc_gemv_nvfp4_k1536_b6", 16, 128),
        (1536, false, _) => ("nc_gemv_nvfp4_k1536_b8", 16, 128),
        (768, false, 1) if use_occ => ("nc_gemv_nvfp4_k768_r8_b1", 8, 32),
        (768, false, 2) if use_occ => ("nc_gemv_nvfp4_k768_r8_b2", 8, 32),
        (768, false, 3..=4) if use_occ => ("nc_gemv_nvfp4_k768_r8_b4", 8, 32),
        (768, false, 1) => ("nc_gemv_nvfp4_k768_b1", 32, 128),
        (768, false, 2) => ("nc_gemv_nvfp4_k768_b2", 32, 128),
        (768, false, 3..=4) => ("nc_gemv_nvfp4_k768_b4", 32, 128),
        (768, false, 5) => ("nc_gemv_nvfp4_k768_b5", 32, 128),
        (768, false, 6) => ("nc_gemv_nvfp4_k768_b6", 32, 128),
        (768, false, _) => ("nc_gemv_nvfp4_k768_b8", 32, 128),
        (_, _, 1) => ("nc_gemv_nvfp4_bf16_b1", 4, 128),
        (_, _, 2) => ("nc_gemv_nvfp4_bf16_b2", 4, 128),
        (_, _, 3..=4) => ("nc_gemv_nvfp4_bf16_b4", 4, 128),
        (_, _, 5) => ("nc_gemv_nvfp4_bf16_b5", 4, 128),
        (_, _, 6) => ("nc_gemv_nvfp4_bf16_b6", 4, 128),
        _ => ("nc_gemv_nvfp4_bf16_b8", 4, 128),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MtpDepthTracker {
    pub cond_k: [f32; MAX_MTP_DEPTH],
    unseen_steps: [u16; MAX_MTP_DEPTH],
}

impl Default for MtpDepthTracker {
    fn default() -> Self {
        Self {
            cond_k: DEFAULT_MTP_COND_PRIOR,
            unseen_steps: [0; MAX_MTP_DEPTH],
        }
    }
}

impl MtpDepthTracker {
    #[cfg(test)]
    fn from_survival(surv: [f32; MAX_MTP_DEPTH]) -> Self {
        let mut cond_k = [0.0f32; MAX_MTP_DEPTH];
        let mut prev = 1.0f32;
        for (i, &s) in surv.iter().enumerate() {
            let clamped = s.clamp(0.0, prev);
            cond_k[i] = if prev > 1e-5 { clamped / prev } else { 0.0 };
            prev = clamped;
        }
        Self {
            cond_k,
            unseen_steps: [0; MAX_MTP_DEPTH],
        }
    }

    pub fn survival(&self) -> [f32; MAX_MTP_DEPTH] {
        let mut surv = [0.0f32; MAX_MTP_DEPTH];
        let mut acc = 1.0f32;
        for (i, &c) in self.cond_k.iter().enumerate() {
            acc *= c.clamp(0.0, 1.0);
            surv[i] = acc;
        }
        surv
    }

    pub fn observe(&mut self, depth: usize, accepted_drafts: usize, _step_ms: f32) {
        for (i, &prior) in DEFAULT_MTP_COND_PRIOR.iter().enumerate() {
            if i < depth && accepted_drafts >= i {
                let hit = if accepted_drafts > i { 1.0f32 } else { 0.0f32 };
                self.cond_k[i] = 0.85 * self.cond_k[i] + 0.15 * hit;
                self.unseen_steps[i] = 0;
            } else {
                self.unseen_steps[i] = self.unseen_steps[i].saturating_add(1);
                if self.unseen_steps[i] >= 32 {
                    self.cond_k[i] = 0.95 * self.cond_k[i] + 0.05 * prior;
                    self.unseen_steps[i] = 0;
                }
            }
        }
    }
}

pub fn pick_optimal_mtp_depth(
    cap: usize,
    tracker: &MtpDepthTracker,
    step_ms: [f32; MAX_MTP_DEPTH],
) -> usize {
    let lim = cap.clamp(1, MAX_MTP_DEPTH);
    let surv = tracker.survival();
    let mut best_d = 1usize;
    let mut best_tps = -1.0f32;
    let mut emit = 1.0f32;
    for d in 1..=lim {
        emit += surv[d - 1];
        let tps = emit / step_ms[d - 1].max(1e-3);
        if tps > best_tps {
            best_tps = tps;
            best_d = d;
        }
    }
    best_d
}

/// Deterministic adaptive MTP depth selection. When `use_local_timing` is
/// false (mirrored TP ranks), the decision uses only synchronized tracker state
/// and the fixed default step profile; rank-local wall-clock timings must not
/// feed into it because both ranks need to execute the exact same collective
/// sequence and graph keys.
pub fn choose_mtp_depth_for_profile(
    cap: usize,
    adaptive: bool,
    tracker: &MtpDepthTracker,
    local_step_ms: [f32; MAX_MTP_DEPTH],
    use_local_timing: bool,
) -> usize {
    let lim = cap.clamp(1, MAX_MTP_DEPTH);
    if !adaptive {
        return lim;
    }
    let step_ms = if use_local_timing {
        local_step_ms
    } else {
        DEFAULT_MTP_STEP_MS
    };
    pick_optimal_mtp_depth(lim, tracker, step_ms)
}

#[cfg(test)]
fn speculative_verify_step(
    p_target: &[f32],
    q_draft: &[f32],
    draft_tok: usize,
    u_accept: f32,
    u_resample: f32,
) -> (usize, bool) {
    let p_d = p_target[draft_tok].max(0.0);
    let q_d = q_draft[draft_tok].max(0.0);
    let accept_prob = if q_d <= 0.0 {
        0.0
    } else {
        (p_d / q_d).min(1.0)
    };
    if u_accept < accept_prob {
        return (draft_tok, true);
    }
    let mut res_sum = 0.0f32;
    for (&p, &q) in p_target.iter().zip(q_draft.iter()) {
        res_sum += (p - q).max(0.0);
    }
    if res_sum <= 1e-12 {
        return (draft_tok, false);
    }
    let target = u_resample * res_sum;
    let mut acc = 0.0f32;
    for (i, (&p, &q)) in p_target.iter().zip(q_draft.iter()).enumerate() {
        let diff = (p - q).max(0.0);
        if diff > 0.0 {
            acc += diff;
            if acc >= target {
                return (i, false);
            }
        }
    }
    let fallback = p_target
        .iter()
        .zip(q_draft.iter())
        .enumerate()
        .filter(|(_, (p, q))| **p > **q)
        .map(|(i, _)| i)
        .next_back()
        .unwrap_or(draft_tok);
    (fallback, false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WeightLoadMode {
    Staged,
    VmmHostNuma,
    HostRegister,
    HostAlloc,
}

impl WeightLoadMode {
    fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "vmm_host_numa" | "host_numa" => Self::VmmHostNuma,
            "host_register" | "register" => Self::HostRegister,
            "host_alloc" | "mapped" => Self::HostAlloc,
            _ => Self::Staged,
        }
    }

    fn from_env() -> Self {
        std::env::var("PERENCE_WEIGHT_LOAD_MODE")
            .map(|v| Self::parse(&v))
            .unwrap_or(Self::Staged)
    }
}

enum WeightBacking {
    Vmm(VmmSlab),
    MappedHost(MappedHostBuffer),
    RegisteredHost {
        buf: AlignedHostBuffer,
        dev_ptr: CuDevicePtr,
    },
}

unsafe impl Send for WeightBacking {}

impl WeightBacking {
    fn base_ptr(&self) -> CuDevicePtr {
        match self {
            Self::Vmm(slab) => slab.base_ptr,
            Self::MappedHost(buf) => buf.device_ptr,
            Self::RegisteredHost { dev_ptr, .. } => *dev_ptr,
        }
    }

    fn release(&mut self, drv: &CudaDriver) {
        match std::mem::replace(self, Self::Vmm(VmmSlab::empty())) {
            Self::Vmm(slab) => drv.free_vmm_slab(slab),
            Self::MappedHost(buf) => {
                let _ = buf.len;
                drv.free_pinned_host(buf.host_ptr);
            }
            Self::RegisteredHost { buf, .. } => {
                unsafe {
                    let _ = drv.host_unregister(buf.as_ptr().cast_mut());
                }
                drop(buf);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SendEvent(CuEvent);

unsafe impl Send for SendEvent {}

struct AsyncPrefillState {
    slot: usize,
    new_seq_len: usize,
    has_sample: bool,
}

#[derive(Debug, Clone, Copy)]
struct EngineTuning {
    moe_w1_grouped_min_m: usize,
    moe_w2_grouped_min_m: usize,
    dsa_fused16_min_m: usize,
    dsa_tiled32_min_m: usize,
    lm_head_cublas_min_m: usize,
    dense_cublas_min_m: usize,
    max_graph_b: usize,
    mtp_max_depth_override: Option<usize>,
    draft_shortlist_override: Option<i32>,
    direct_io_readers: usize,
    direct_io_chunk_bytes: usize,
    weight_load_mode: WeightLoadMode,
    use_vmm_prefetch: bool,
    boot_preload_gib: usize,
    use_fp8_lm_head_tc: bool,
    use_sparse_minp: bool,
    use_bf16_r1: bool,
    use_gemv_occ: bool,
    use_quant_swz_v2: bool,
    use_fused_lm_head_tc: bool,
    use_pq_lm_head_tc: bool,
    use_spec_sample: bool,
    use_gdp_fused: bool,
    gdp_fused_max_seqs: usize,
    gdp_chunkwy_min_t: usize,
    gdp_affine_min_t: usize,
    gdp_state_bf16: bool,
    moe_w1_mxf4_min_m: usize,
    moe_w2_tc_min_m: usize,
    use_w2_sparse_union: bool,
    use_w2_qmma: bool,
    use_w2_split: bool,
    use_dsa_fused16_splitk: bool,
    dsa_stripe_min_pos: usize,
    tp_ar_chunk_kib: usize,
    #[cfg(feature = "tp2")]
    tp_use_fused_ar: bool,
    #[cfg(feature = "tp2")]
    tp_row_wire_bf16: bool,
    #[cfg(feature = "tp2")]
    tp_row_bf16_ar: bool,
    #[cfg(feature = "tp2")]
    tp_moe_fused_norm: bool,
    #[cfg(feature = "tp2")]
    tp_moe_bf16_ar: bool,
    #[cfg(feature = "tp2")]
    tp_fuse_latent_up: bool,
    #[cfg(feature = "tp2")]
    tp_prefill_fp8_ar: bool,
    #[cfg(feature = "tp2")]
    tp_prefill_fp8_ar_min_m: usize,
    #[cfg(feature = "tp2")]
    tp_async_connect: bool,
    tp_use_gdp_v4: bool,
    debug_force_f32_row: bool,
    debug_force_f32_moe: bool,
}

impl EngineTuning {
    fn from_env() -> Self {
        let env_usize = |k: &str, def: usize| -> usize {
            std::env::var(k)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(def)
        };
        let env_bool = |k: &str, def: bool| -> bool {
            std::env::var(k)
                .ok()
                .map(|v| !matches!(v.trim(), "0" | "false" | "off" | "no"))
                .unwrap_or(def)
        };
        let env_opt_usize = |k: &str| -> Option<usize> {
            std::env::var(k)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
        };
        let env_opt_i32 = |k: &str| -> Option<i32> {
            std::env::var(k)
                .ok()
                .and_then(|v| v.trim().parse::<i32>().ok())
        };
        let boot_preload_gib = env_usize("PERENCE_BOOT_PRELOAD_GIB", 0);
        Self {
            moe_w1_grouped_min_m: env_usize("PERENCE_MOE_W1_GROUPED_MIN_M", 4).max(2),
            moe_w2_grouped_min_m: env_usize("PERENCE_MOE_W2_GROUPED_MIN_M", 65).max(2),
            dsa_fused16_min_m: env_usize("PERENCE_DSA_FUSED16_MIN_M", 24).max(1),
            dsa_tiled32_min_m: env_usize("PERENCE_DSA_TILED32_MIN_M", 5).max(1),
            lm_head_cublas_min_m: env_usize("PERENCE_LM_HEAD_CUBLAS_MIN_M", 9).max(2),
            dense_cublas_min_m: env_usize("PERENCE_DENSE_CUBLAS_MIN_M", 9).max(2),
            max_graph_b: env_usize("PERENCE_MAX_GRAPH_B", 64),
            mtp_max_depth_override: env_opt_usize("PERENCE_MTP_MAX_DEPTH")
                .map(|v| v.clamp(1, MAX_MTP_DEPTH)),
            draft_shortlist_override: env_opt_i32("PERENCE_DRAFT_SHORTLIST")
                .map(|v| v.clamp(4096, VOCAB_SIZE as i32)),
            direct_io_readers: env_usize("PERENCE_DIRECT_IO_READERS", DEFAULT_READERS)
                .clamp(1, 32),
            direct_io_chunk_bytes: (env_usize("PERENCE_DIRECT_IO_CHUNK_MIB", 1).clamp(1, 32))
                * 1024
                * 1024,
            weight_load_mode: WeightLoadMode::from_env(),
            boot_preload_gib,
            use_vmm_prefetch: env_bool("PERENCE_USE_VMM_PREFETCH", true)
                && boot_preload_gib == 0
                && std::env::var("PERENCE_LARGE_ALLOC_MODE")
                    .map(|v| !v.trim().eq_ignore_ascii_case("cu_mem_alloc"))
                    .unwrap_or(true),
            use_fp8_lm_head_tc: env_bool("PERENCE_USE_FP8_LM_HEAD_TC", true),
            use_sparse_minp: env_bool("PERENCE_USE_SPARSE_MINP", true),
            use_bf16_r1: env_bool("PERENCE_USE_BF16_R1", true),
            use_gemv_occ: env_bool("PERENCE_USE_GEMV_OCC", true),
            use_quant_swz_v2: env_bool("PERENCE_USE_QUANT_SWZ_V2", true),
            use_fused_lm_head_tc: env_bool("PERENCE_USE_FUSED_LM_HEAD_TC", true),
            use_pq_lm_head_tc: env_bool("PERENCE_USE_PQ_LM_HEAD_TC", true),
            use_spec_sample: env_bool("PERENCE_USE_SPEC_SAMPLE", true),
            use_gdp_fused: env_bool("PERENCE_USE_GDP_FUSED", true),
            gdp_fused_max_seqs: env_usize("PERENCE_GDP_FUSED_MAX_SEQS", 8),
            gdp_chunkwy_min_t: env_usize("PERENCE_GDP_CHUNKWY_MIN_T", 0),
            gdp_affine_min_t: env_usize("PERENCE_GDP_AFFINE_MIN_T", default_gdp_affine_min_t()),
            gdp_state_bf16: env_bool("PERENCE_GDP_STATE_BF16", false),
            moe_w1_mxf4_min_m: env_usize("PERENCE_MOE_W1_MXF4_MIN_M", default_moe_w1_mxf4_min_m())
                .max(16),
            moe_w2_tc_min_m: env_usize("PERENCE_MOE_W2_TC_MIN_M", default_moe_w2_tc_min_m())
                .max(16),
            use_w2_sparse_union: env_bool("PERENCE_USE_W2_SPARSE_UNION", false),
            use_w2_qmma: env_bool("PERENCE_USE_W2_QMMA", false),
            use_w2_split: env_bool("PERENCE_USE_W2_SPLIT", false),
            use_dsa_fused16_splitk: env_bool("PERENCE_USE_DSA_FUSED16_SPLITK", true),
            dsa_stripe_min_pos: env_usize("PERENCE_DSA_STRIPE_MIN_POS", 999_999),
            tp_ar_chunk_kib: parse_tp_ar_chunk_kib(
                std::env::var("PERENCE_TP_AR_CHUNK_KIB").ok().as_deref(),
            ),
            #[cfg(feature = "tp2")]
            tp_use_fused_ar: !matches!(
                std::env::var("PERENCE_TP_FUSED_AR")
                    .ok()
                    .map(|v| v.trim().to_ascii_lowercase())
                    .as_deref(),
                Some("0") | Some("false") | Some("off") | Some("no")
            ),
            #[cfg(feature = "tp2")]
            tp_row_wire_bf16: env_bool("PERENCE_TP_ROW_WIRE_BF16", true),
            #[cfg(feature = "tp2")]
            tp_row_bf16_ar: env_bool("PERENCE_TP_ROW_BF16_AR", false),
            #[cfg(feature = "tp2")]
            tp_moe_fused_norm: env_bool("PERENCE_TP_MOE_FUSED_NORM", true),
            #[cfg(feature = "tp2")]
            tp_moe_bf16_ar: env_bool("PERENCE_TP_MOE_BF16_AR", false),
            #[cfg(feature = "tp2")]
            tp_fuse_latent_up: env_bool("PERENCE_TP_FUSE_LATENT_UP", true),
            #[cfg(feature = "tp2")]
            tp_prefill_fp8_ar: env_bool("PERENCE_TP_PREFILL_FP8_AR", default_tp_prefill_fp8_ar()),
            #[cfg(feature = "tp2")]
            tp_prefill_fp8_ar_min_m: env_usize("PERENCE_TP_PREFILL_FP8_AR_MIN_M", 128).max(1),
            #[cfg(feature = "tp2")]
            tp_async_connect: env_bool("PERENCE_TP_ASYNC_CONNECT", default_tp_async_connect()),
            tp_use_gdp_v4: env_bool("PERENCE_TP_GDP_V4", default_tp_gdp_v4()),
            debug_force_f32_row: env_bool("PERENCE_DEBUG_F32_ROW", false),
            debug_force_f32_moe: env_bool("PERENCE_DEBUG_F32_MOE", false),
        }
    }
}

struct PinnedI32Buf {
    ptr: *mut i32,
    cap: usize,
    fallback: Vec<i32>,
}

unsafe impl Send for PinnedI32Buf {}

impl PinnedI32Buf {
    fn new(drv: &CudaDriver, cap: usize) -> Self {
        let bytes = cap * std::mem::size_of::<i32>();
        match drv.alloc_pinned_host(bytes) {
            Some(p) => {
                unsafe { std::ptr::write_bytes(p, 0, bytes) };
                Self {
                    ptr: p.cast::<i32>(),
                    cap,
                    fallback: Vec::new(),
                }
            }
            None => Self {
                ptr: std::ptr::null_mut(),
                cap,
                fallback: vec![0i32; cap],
            },
        }
    }

    fn as_mut_bytes(&mut self, len: usize) -> &mut [u8] {
        let n = len.min(self.cap);
        if !self.ptr.is_null() {
            unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<u8>(), n * 4) }
        } else {
            bytemuck::cast_slice_mut(&mut self.fallback[..n])
        }
    }

    fn as_slice(&self, len: usize) -> &[i32] {
        let n = len.min(self.cap);
        if !self.ptr.is_null() {
            unsafe { std::slice::from_raw_parts(self.ptr, n) }
        } else {
            &self.fallback[..n]
        }
    }

    fn release(&mut self, drv: &CudaDriver) {
        if !self.ptr.is_null() {
            drv.free_pinned_host(self.ptr.cast::<u8>());
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
        }
    }
}

struct HotIoBuffers {
    decode_out_ids: PinnedI32Buf,
    mixed_decode_out_ids: PinnedI32Buf,
    mixed_prefill_out_id: PinnedI32Buf,
    prefill_out_ids: PinnedI32Buf,
    mtp_win_toks: PinnedI32Buf,
    mtp_target_ids: PinnedI32Buf,
    mtp_spec_acc: PinnedI32Buf,
    meta_fixed: [u8; META_FIXED_MTP_TOTAL_BYTES],
    sample_fixed: [u8; SAMPLE_FIXED_MTP_TOTAL_BYTES],
    meta_pack: Vec<u8>,
    tok_i32: Vec<i32>,
    slot_i32: Vec<i32>,
    pos_i32: Vec<i32>,
    seq_starts: Vec<i32>,
    seq_slots: Vec<i32>,
    temps: Vec<f32>,
    top_ps: Vec<f32>,
    min_ps: Vec<f32>,
    seeds: Vec<u64>,
    finals: Vec<(usize, usize, usize, GpuSampleReq)>,
}

impl HotIoBuffers {
    fn new(drv: &CudaDriver, max_slots: usize, max_prefill: usize) -> Self {
        let s_cap = max_slots.max(META_FIXED_SLOTS);
        let p_cap = max_prefill.max(512);
        Self {
            decode_out_ids: PinnedI32Buf::new(drv, s_cap),
            mixed_decode_out_ids: PinnedI32Buf::new(drv, s_cap),
            mixed_prefill_out_id: PinnedI32Buf::new(drv, 4),
            prefill_out_ids: PinnedI32Buf::new(drv, s_cap),
            mtp_win_toks: PinnedI32Buf::new(drv, MAX_MTP_WIN),
            mtp_target_ids: PinnedI32Buf::new(drv, MAX_MTP_WIN),
            mtp_spec_acc: PinnedI32Buf::new(drv, MAX_MTP_WIN),
            meta_fixed: [0u8; META_FIXED_MTP_TOTAL_BYTES],
            sample_fixed: [0u8; SAMPLE_FIXED_MTP_TOTAL_BYTES],
            meta_pack: Vec::with_capacity(p_cap * 16),
            tok_i32: Vec::with_capacity(p_cap),
            slot_i32: Vec::with_capacity(p_cap),
            pos_i32: Vec::with_capacity(p_cap),
            seq_starts: Vec::with_capacity(s_cap + 1),
            seq_slots: Vec::with_capacity(s_cap),
            temps: Vec::with_capacity(s_cap),
            top_ps: Vec::with_capacity(s_cap),
            min_ps: Vec::with_capacity(s_cap),
            seeds: Vec::with_capacity(s_cap),
            finals: Vec::with_capacity(s_cap),
        }
    }

    fn write_fixed_meta_from_scratch(&mut self) {
        let write_i32 = |dst: &mut [u8], off: usize, src: &[i32]| {
            let bytes: &[u8] = bytemuck::cast_slice(src);
            dst[off..off + bytes.len()].copy_from_slice(bytes);
        };
        write_i32(&mut self.meta_fixed, META_FIXED_TOK_IDS_OFF, &self.tok_i32);
        write_i32(&mut self.meta_fixed, META_FIXED_TOK_SLOTS_OFF, &self.slot_i32);
        write_i32(&mut self.meta_fixed, META_FIXED_TOK_POS_OFF, &self.pos_i32);
        write_i32(
            &mut self.meta_fixed,
            META_FIXED_SEQ_STARTS_OFF,
            &self.seq_starts,
        );
        write_i32(
            &mut self.meta_fixed,
            META_FIXED_SEQ_SLOTS_OFF,
            &self.seq_slots,
        );
    }

    fn write_fixed_samples_from_scratch(&mut self) {
        let tb: &[u8] = bytemuck::cast_slice(&self.temps);
        let tpb: &[u8] = bytemuck::cast_slice(&self.top_ps);
        let mpb: &[u8] = bytemuck::cast_slice(&self.min_ps);
        let sb: &[u8] = bytemuck::cast_slice(&self.seeds);
        self.sample_fixed[SAMPLE_FIXED_TEMPS_OFF..SAMPLE_FIXED_TEMPS_OFF + tb.len()]
            .copy_from_slice(tb);
        self.sample_fixed[SAMPLE_FIXED_TOP_PS_OFF..SAMPLE_FIXED_TOP_PS_OFF + tpb.len()]
            .copy_from_slice(tpb);
        self.sample_fixed[SAMPLE_FIXED_MIN_PS_OFF..SAMPLE_FIXED_MIN_PS_OFF + mpb.len()]
            .copy_from_slice(mpb);
        self.sample_fixed[SAMPLE_FIXED_SEEDS_OFF..SAMPLE_FIXED_SEEDS_OFF + sb.len()]
            .copy_from_slice(sb);
    }

    fn release(&mut self, drv: &CudaDriver) {
        self.decode_out_ids.release(drv);
        self.mixed_decode_out_ids.release(drv);
        self.mixed_prefill_out_id.release(drv);
        self.prefill_out_ids.release(drv);
        self.mtp_win_toks.release(drv);
        self.mtp_target_ids.release(drv);
        self.mtp_spec_acc.release(drv);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GpuSampleReq {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

#[inline]
fn kp<T>(v: &mut T) -> *mut c_void {
    std::ptr::from_mut(v).cast()
}

#[derive(Debug, Clone, Copy)]
struct Nvfp4DenseW {
    u8_ptr: CuDevicePtr,
    sc_ptr: CuDevicePtr,
    sc_swz_ptr: CuDevicePtr,
    tensor_scale: f32,
    rows: i32,
    cols: i32,
}

#[derive(Debug, Clone, Copy)]
struct GdpLayerW {
    wqkv_gate: Nvfp4DenseW,
    wo: Nvfp4DenseW,
    w_decay_beta: CuDevicePtr,
    conv1d: CuDevicePtr,
    a_log: CuDevicePtr,
    dt_bias: CuDevicePtr,
    o_norm: CuDevicePtr,
}

#[derive(Debug, Clone, Copy)]
struct DsaLayerW {
    wqkv: Nvfp4DenseW,
    wo: Nvfp4DenseW,
    has_indexer: bool,
    idx_q_norm_w: CuDevicePtr,
    idx_q_norm_b: CuDevicePtr,
    idx_k_norm_w: CuDevicePtr,
    idx_k_norm_b: CuDevicePtr,
    idx_wq_b: Nvfp4DenseW,
    idx_wk_wproj: CuDevicePtr,
}

#[derive(Debug, Clone, Copy)]
struct DenseFfnW {
    w1: Nvfp4DenseW,
    w2: Nvfp4DenseW,
}

#[derive(Debug, Clone, Copy)]
struct LatentMoeW {
    shortcut_read_logit: CuDevicePtr,
    shortcut_norm: CuDevicePtr,
    gate: CuDevicePtr,
    router_biases: CuDevicePtr,
    latent_down: Nvfp4DenseW,
    latent_norm: CuDevicePtr,
    latent_up: Nvfp4DenseW,
    shared_w1: Nvfp4DenseW,
    shared_w2: Nvfp4DenseW,
    w1_u8: CuDevicePtr,
    w1_sc: CuDevicePtr,
    w1_ts: CuDevicePtr,
    w2_u8: CuDevicePtr,
    w2_sc: CuDevicePtr,
    w2_ts: CuDevicePtr,
}

#[derive(Debug, Clone, Copy)]
enum MixerW {
    Gdp(GdpLayerW),
    Dsa(DsaLayerW),
}

#[derive(Debug, Clone, Copy)]
enum FfnW {
    None,
    Dense(DenseFfnW),
    Moe(LatentMoeW),
}

#[derive(Debug, Clone, Copy)]
struct BlockW {
    attn_read_logit: CuDevicePtr,
    attn_write_logit: CuDevicePtr,
    attn_ret_logit: CuDevicePtr,
    attn_norm: CuDevicePtr,
    mixer: MixerW,
    gdp_idx: Option<usize>,
    dsa_idx: Option<usize>,
    ffn_read_logit: CuDevicePtr,
    ffn_write_logit: CuDevicePtr,
    ffn_ret_logit: CuDevicePtr,
    ffn_norm: CuDevicePtr,
    ffn: FfnW,
}

#[derive(Debug, Clone, Copy)]
struct MtpW {
    norm_e: CuDevicePtr,
    norm_h: CuDevicePtr,
    norm_out: CuDevicePtr,
    linear: Nvfp4DenseW,
    attn_norm: CuDevicePtr,
    dsa: DsaLayerW,
    ffn_norm: CuDevicePtr,
    moe: LatentMoeW,
}

#[derive(Debug, Clone, Copy)]
enum TargetLmHeadW {
    Bf16(CuDevicePtr),
    Fp8Block32 {
        u8_ptr: CuDevicePtr,
        sc_ptr: CuDevicePtr,
    },
    Nvfp4(Nvfp4DenseW),
}

pub type RaggedChunkWithImages<'a> = (
    usize,
    &'a [u32],
    Option<GpuSampleReq>,
    Option<&'a nemochonk_core::ChunkImageEmbeds>,
);

struct EmbedOverride {
    d_rows: CuDevicePtr,
    d_offs: CuDevicePtr,
    num_rows: usize,
}

struct MtpVisSlices {
    boundary: Option<EmbedOverride>,
    body: Option<EmbedOverride>,
}

struct ScratchArena {
    max_tokens: usize,
    max_score_stride: usize,
    streams: CuDevicePtr,
    norm_a: CuDevicePtr,
    norm_b: CuDevicePtr,
    row_f32: CuDevicePtr,
    qkv_big: CuDevicePtr,
    conv_out: CuDevicePtr,
    decay_beta: CuDevicePtr,
    gdp_out: CuDevicePtr,
    gdp_normed: CuDevicePtr,
    mixer_out: CuDevicePtr,
    shared_mid: CuDevicePtr,
    shared_out: CuDevicePtr,
    latent_in: CuDevicePtr,
    latent_f32: CuDevicePtr,
    routed_out: CuDevicePtr,
    moe_mid: CuDevicePtr,
    top_ids: CuDevicePtr,
    top_w: CuDevicePtr,
    expert_offs: CuDevicePtr,
    sorted_pairs: CuDevicePtr,
    tile_expert: CuDevicePtr,
    tile_start: CuDevicePtr,
    tile_len: CuDevicePtr,
    num_tiles: CuDevicePtr,
    idx_q_in: CuDevicePtr,
    idx_q: CuDevicePtr,
    idx_kw: CuDevicePtr,
    idx_scores: CuDevicePtr,
    topk_idx: CuDevicePtr,
    partial_out: CuDevicePtr,
    partial_lse: CuDevicePtr,
    attn_out: CuDevicePtr,
    wo_gather: CuDevicePtr,
    act_fp4_u8: CuDevicePtr,
    act_fp4_sc: CuDevicePtr,
    deq_w_bf16: CuDevicePtr,
    d_meta_base: CuDevicePtr,
    d_tok_ids: CuDevicePtr,
    d_tok_slots: CuDevicePtr,
    d_tok_pos: CuDevicePtr,
    d_mtp_pos: CuDevicePtr,
    d_seq_starts: CuDevicePtr,
    d_seq_slots: CuDevicePtr,
    mtp_e: CuDevicePtr,
    mtp_eh: CuDevicePtr,
    mtp_res: CuDevicePtr,
    logits_f32: CuDevicePtr,
    argmax_ids: CuDevicePtr,
    sample_cand_v: CuDevicePtr,
    sample_cand_i: CuDevicePtr,
    d_sample_base: CuDevicePtr,
    d_temps: CuDevicePtr,
    d_top_ps: CuDevicePtr,
    d_min_ps: CuDevicePtr,
    d_seeds: CuDevicePtr,
    d_ss_h_norms: CuDevicePtr,
    d_bnb_best_keys: CuDevicePtr,
    d_bnb_stats: CuDevicePtr,
    d_q2_seed_rows: CuDevicePtr,
    d_q2_cand_rows: CuDevicePtr,
    d_q2_cand_cnt: CuDevicePtr,
    d_draft_q_probs: CuDevicePtr,
    d_draft_q_ids: CuDevicePtr,
    d_draft_seeds: CuDevicePtr,
    d_spec_accepted: CuDevicePtr,
    dsa_cand_sc: CuDevicePtr,
    dsa_cand_id: CuDevicePtr,
    dsa_stripe_cnt: CuDevicePtr,
    gdp_aff_a: CuDevicePtr,
    gdp_aff_b: CuDevicePtr,
    gdp_aff_s: CuDevicePtr,
    gdp_aff_qeff: CuDevicePtr,
    tp_lm_local_pairs: CuDevicePtr,
    tp_lm_gathered_pairs: CuDevicePtr,
    #[cfg(feature = "tp2")]
    tp_lm_logits_gather: CuDevicePtr,
    backing: CuDevicePtr,
}

impl ScratchArena {
    fn alloc(
        drv: &CudaDriver,
        geo: &LocalTpGeo,
        max_tokens: usize,
        max_logit_rows: usize,
        score_dims: (usize, usize),
        tp_flags: (bool, bool, bool, bool, bool),
    ) -> Result<Self> {
        let (max_score_stride, score_rows) = score_dims;
        let (replicated_dense, replicated_shared, replicated_gdp_wo, replicated_dsa_wo, sharded_lm_head) =
            tp_flags;
        let mut cursor = 0usize;
        let mut take = |bytes: usize| -> usize {
            let aligned = cursor.div_ceil(256) * 256;
            cursor = aligned + bytes.max(256);
            aligned
        };

        let m = max_tokens.div_ceil(16) * 16 + 16;
        let tp = geo.tp_size as usize;
        let dense_inter = if replicated_dense {
            geo.dense_ffn_hidden_dim * tp
        } else {
            geo.dense_ffn_hidden_dim
        };
        let moe_inter = if replicated_shared {
            geo.moe_expert_hidden_dim * tp
        } else {
            geo.moe_expert_hidden_dim
        };
        let wo_gather_full_cols = (geo.gdp_out_dim * tp).max(geo.dsa_wo_cols * tp);
        let want_wo_gather = replicated_gdp_wo || replicated_dsa_wo;
        let qkv_big_dim = geo
            .gdp_qkv_gate_dim
            .max(dense_inter)
            .max(moe_inter);
        let off_streams = take(m * 3 * HIDDEN_SIZE * 2);
        let off_norm_a = take(m * HIDDEN_SIZE * 2);
        let off_norm_b = take(m * HIDDEN_SIZE * 2);
        let off_row_f32 = take(m * HIDDEN_SIZE * 4);
        let off_qkv_big = take(m * qkv_big_dim * 2);
        let off_conv_out = take(m * geo.gdp_conv_dim * 2);
        let off_decay_beta = take(m * geo.gdp_db_dim * 2);
        let off_gdp_out = take(m * geo.gdp_out_dim * 2);
        let off_gdp_normed = take(m * geo.gdp_out_dim * 2);
        let off_mixer_out = take(m * HIDDEN_SIZE * 2);
        let off_shared_mid = take(m * moe_inter * 2);
        let off_shared_out = take(m * HIDDEN_SIZE * 2);
        let off_latent_in = take(m * geo.moe_expert_latent_dim * 2);
        let off_latent_f32 = take(m * MOE_TOP_K * geo.moe_expert_latent_dim * 4);
        let off_routed_out = take(m * HIDDEN_SIZE * 2);
        let off_moe_mid = take(m * MOE_TOP_K * geo.moe_expert_hidden_dim * 2);
        let off_top_ids = take(m * MOE_TOP_K * 4);
        let off_top_w = take(m * MOE_TOP_K * 4);

        let off_expert_offs = take((MOE_NUM_EXPERTS + 1) * 4);
        let off_sorted_pairs = take(m * MOE_TOP_K * 4);
        let max_tiles = m * MOE_TOP_K + MOE_NUM_EXPERTS;
        let off_tile_expert = take(max_tiles * 4);
        let off_tile_start = take(max_tiles * 4);
        let off_tile_len = take(max_tiles * 4);
        let off_num_tiles = take(16);

        let off_idx_q_in = take(m * HIDDEN_SIZE * 2);
        let off_idx_q = take(m * DSA_INDEXER_N_HEADS * DSA_INDEXER_HEAD_DIM * 2);
        let off_idx_kw = take(m * (DSA_INDEXER_HEAD_DIM + DSA_INDEXER_N_HEADS) * 2);
        let off_idx_scores = take(score_rows * max_score_stride * 4);
        let off_topk_idx = take(m * DSA_INDEXER_TOPK * 4);
        let off_partial_out = take(m * geo.dsa_n_heads * MAX_SPLIT_K * DSA_HEAD_DIM * 4);
        let off_partial_lse = take(m * geo.dsa_n_heads * MAX_SPLIT_K * 2 * 4);
        let off_attn_out = take(m * geo.dsa_n_heads * DSA_HEAD_DIM * 2);
        let off_wo_gather = if want_wo_gather {
            take(m * wo_gather_full_cols * 2)
        } else {
            0
        };

        let max_act_cols = dense_inter
            .max(moe_inter)
            .max(geo.dsa_wo_cols)
            .max(HIDDEN_SIZE)
            .max(wo_gather_full_cols);
        let off_act_fp4_u8 = take(m * (max_act_cols / 2));
        let m_pad = m.div_ceil(128) * 128;
        let kb_pad = (max_act_cols / 16).div_ceil(4) * 4;
        let off_act_fp4_sc = take(m_pad * kb_pad);
        let deq_rows = geo.gdp_qkv_gate_dim.max(16_384).max(dense_inter);
        let off_deq_w_bf16 = take(deq_rows * HIDDEN_SIZE * 2);

        let fixed_meta = max_tokens <= META_FIXED_SLOTS && max_logit_rows <= META_FIXED_SLOTS;
        let off_d_meta_base;
        let off_d_tok_ids;
        let off_d_tok_slots;
        let off_d_tok_pos;
        let off_d_seq_starts;
        let off_d_seq_slots;
        let off_d_mtp_pos;
        if fixed_meta {
            off_d_meta_base = take(META_FIXED_MTP_TOTAL_BYTES.max(META_FIXED_TOTAL_BYTES + 32));
            off_d_tok_ids = off_d_meta_base + META_FIXED_TOK_IDS_OFF;
            off_d_tok_slots = off_d_meta_base + META_FIXED_TOK_SLOTS_OFF;
            off_d_tok_pos = off_d_meta_base + META_FIXED_TOK_POS_OFF;
            off_d_seq_starts = off_d_meta_base + META_FIXED_SEQ_STARTS_OFF;
            off_d_seq_slots = off_d_meta_base + META_FIXED_SEQ_SLOTS_OFF;
            off_d_mtp_pos = off_d_meta_base + META_FIXED_MTP_POS_OFF;
        } else {
            off_d_meta_base = take(m * 12 + 256 * 4);
            off_d_tok_ids = off_d_meta_base;
            off_d_tok_slots = off_d_meta_base + m * 4;
            off_d_tok_pos = off_d_meta_base + m * 8;
            off_d_seq_starts = off_d_meta_base + m * 12;
            off_d_seq_slots = off_d_meta_base + m * 12 + 128 * 4;
            off_d_mtp_pos = take(32);
        }
        let off_mtp_e = take(m * HIDDEN_SIZE * 2);
        let off_mtp_eh = take(m * 2 * HIDDEN_SIZE * 2);
        let off_mtp_res = take(m * HIDDEN_SIZE * 2);

        let local_vocab = if sharded_lm_head {
            VOCAB_SIZE / tp
        } else {
            VOCAB_SIZE
        };
        let off_logits_f32 = take(max_logit_rows * local_vocab * 4);
        let off_argmax_ids = take(max_logit_rows * 4);
        let off_sample_cand_v = take(max_logit_rows * 1024 * 4);
        let off_sample_cand_i = take(max_logit_rows * 1024 * 4);
        let off_d_sample_base;
        let off_d_temps;
        let off_d_top_ps;
        let off_d_min_ps;
        let off_d_seeds;
        let off_d_draft_seeds;
        if fixed_meta {
            off_d_sample_base = take(SAMPLE_FIXED_MTP_TOTAL_BYTES);
            off_d_temps = off_d_sample_base + SAMPLE_FIXED_TEMPS_OFF;
            off_d_top_ps = off_d_sample_base + SAMPLE_FIXED_TOP_PS_OFF;
            off_d_min_ps = off_d_sample_base + SAMPLE_FIXED_MIN_PS_OFF;
            off_d_seeds = off_d_sample_base + SAMPLE_FIXED_SEEDS_OFF;
            off_d_draft_seeds = off_d_sample_base + SAMPLE_FIXED_DRAFT_SEEDS_OFF;
        } else {
            off_d_sample_base = take(max_logit_rows * 20);
            off_d_temps = off_d_sample_base;
            off_d_top_ps = off_d_sample_base + max_logit_rows * 4;
            off_d_min_ps = off_d_sample_base + max_logit_rows * 8;
            off_d_seeds = off_d_sample_base + max_logit_rows * 12;
            off_d_draft_seeds = take(MAX_MTP_DEPTH * 8);
        }
        let off_d_ss_h_norms = take(max_logit_rows * 16 * 8);
        let off_d_bnb_best_keys = take(max_logit_rows * 8);
        let off_d_bnb_stats = take(16);
        let off_d_q2_seed_rows = take(max_logit_rows * 384 * 4);
        let off_d_q2_cand_rows = take(max_logit_rows * 65_536 * 4);
        let off_d_q2_cand_cnt = take(max_logit_rows * 4);
        let off_d_draft_q_probs = take(MAX_MTP_DEPTH * 256 * 4);
        let off_d_draft_q_ids = take(MAX_MTP_DEPTH * 256 * 4);
        let off_d_spec_accepted = take(MAX_MTP_WIN * 4);
        let use_stripe_bufs = max_tokens > 64;
        let (off_dsa_cand_sc, off_dsa_cand_id, off_dsa_stripe_cnt) = if use_stripe_bufs {
            let slots = DSA_STRIPE_MAX_Q_STRIPES * 128;
            (
                take(slots * DSA_STRIPE_CAP * 4),
                take(slots * DSA_STRIPE_CAP * 4),
                take(slots * 4),
            )
        } else {
            (0, 0, 0)
        };
        let (off_gdp_aff_a, off_gdp_aff_b, off_gdp_aff_s, off_gdp_aff_qeff) = if use_stripe_bufs {
            (
                take(gdp_affine_a_bytes_for(geo)),
                take(gdp_affine_b_bytes_for(geo)),
                take(gdp_affine_s_bytes_for(geo)),
                take(gdp_affine_qeff_bytes_for(geo)),
            )
        } else {
            (0, 0, 0, 0)
        };

        let (off_tp_lm_local_pairs, off_tp_lm_gathered_pairs, _off_tp_lm_logits_gather) =
            if sharded_lm_head {
                (
                    take(max_logit_rows * 256 * 8),
                    take(max_logit_rows * 256 * 8 * tp),
                    take(local_vocab * 4 * tp),
                )
            } else {
                (0, 0, 0)
            };

        let backing = drv.alloc(cursor)?;
        let at = |o: usize| backing + o as u64;
        Ok(Self {
            max_tokens,
            max_score_stride,
            streams: at(off_streams),
            norm_a: at(off_norm_a),
            norm_b: at(off_norm_b),
            row_f32: at(off_row_f32),
            qkv_big: at(off_qkv_big),
            conv_out: at(off_conv_out),
            decay_beta: at(off_decay_beta),
            gdp_out: at(off_gdp_out),
            gdp_normed: at(off_gdp_normed),
            mixer_out: at(off_mixer_out),
            shared_mid: at(off_shared_mid),
            shared_out: at(off_shared_out),
            latent_in: at(off_latent_in),
            latent_f32: at(off_latent_f32),
            routed_out: at(off_routed_out),
            moe_mid: at(off_moe_mid),
            top_ids: at(off_top_ids),
            top_w: at(off_top_w),
            expert_offs: at(off_expert_offs),
            sorted_pairs: at(off_sorted_pairs),
            tile_expert: at(off_tile_expert),
            tile_start: at(off_tile_start),
            tile_len: at(off_tile_len),
            num_tiles: at(off_num_tiles),
            idx_q_in: at(off_idx_q_in),
            idx_q: at(off_idx_q),
            idx_kw: at(off_idx_kw),
            idx_scores: at(off_idx_scores),
            topk_idx: at(off_topk_idx),
            partial_out: at(off_partial_out),
            partial_lse: at(off_partial_lse),
            attn_out: at(off_attn_out),
            wo_gather: if want_wo_gather {
                at(off_wo_gather)
            } else {
                0
            },
            act_fp4_u8: at(off_act_fp4_u8),
            act_fp4_sc: at(off_act_fp4_sc),
            deq_w_bf16: at(off_deq_w_bf16),
            d_meta_base: at(off_d_meta_base),
            d_tok_ids: at(off_d_tok_ids),
            d_tok_slots: at(off_d_tok_slots),
            d_tok_pos: at(off_d_tok_pos),
            d_mtp_pos: at(off_d_mtp_pos),
            d_seq_starts: at(off_d_seq_starts),
            d_seq_slots: at(off_d_seq_slots),
            mtp_e: at(off_mtp_e),
            mtp_eh: at(off_mtp_eh),
            mtp_res: at(off_mtp_res),
            logits_f32: at(off_logits_f32),
            argmax_ids: at(off_argmax_ids),
            sample_cand_v: at(off_sample_cand_v),
            sample_cand_i: at(off_sample_cand_i),
            d_sample_base: at(off_d_sample_base),
            d_temps: at(off_d_temps),
            d_top_ps: at(off_d_top_ps),
            d_min_ps: at(off_d_min_ps),
            d_seeds: at(off_d_seeds),
            d_ss_h_norms: at(off_d_ss_h_norms),
            d_bnb_best_keys: at(off_d_bnb_best_keys),
            d_bnb_stats: at(off_d_bnb_stats),
            d_q2_seed_rows: at(off_d_q2_seed_rows),
            d_q2_cand_rows: at(off_d_q2_cand_rows),
            d_q2_cand_cnt: at(off_d_q2_cand_cnt),
            d_draft_q_probs: at(off_d_draft_q_probs),
            d_draft_q_ids: at(off_d_draft_q_ids),
            d_draft_seeds: at(off_d_draft_seeds),
            d_spec_accepted: at(off_d_spec_accepted),
            dsa_cand_sc: if use_stripe_bufs { at(off_dsa_cand_sc) } else { 0 },
            dsa_cand_id: if use_stripe_bufs { at(off_dsa_cand_id) } else { 0 },
            dsa_stripe_cnt: if use_stripe_bufs { at(off_dsa_stripe_cnt) } else { 0 },
            gdp_aff_a: if use_stripe_bufs { at(off_gdp_aff_a) } else { 0 },
            gdp_aff_b: if use_stripe_bufs { at(off_gdp_aff_b) } else { 0 },
            gdp_aff_s: if use_stripe_bufs { at(off_gdp_aff_s) } else { 0 },
            gdp_aff_qeff: if use_stripe_bufs { at(off_gdp_aff_qeff) } else { 0 },
            tp_lm_local_pairs: if sharded_lm_head {
                at(off_tp_lm_local_pairs)
            } else {
                0
            },
            tp_lm_gathered_pairs: if sharded_lm_head {
                at(off_tp_lm_gathered_pairs)
            } else {
                0
            },
            #[cfg(feature = "tp2")]
            tp_lm_logits_gather: if sharded_lm_head {
                at(_off_tp_lm_logits_gather)
            } else {
                0
            },
            backing,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TpTransportKind {
    #[default]
    Auto,
    Rdma,
    Tcp,
}

impl TpTransportKind {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "rdma" | "verbs" => Ok(Self::Rdma),
            "tcp" => Ok(Self::Tcp),
            other => bail!("unsupported --tp-transport '{other}' (expected auto|rdma|tcp)"),
        }
    }
}

/// Connection parameters for the `nemochonk-rdma` collective used by TP>1.
#[derive(Debug, Clone)]
pub struct TpOptions {
    pub tp_size: u32,
    pub tp_rank: u32,
    pub ip: Option<String>,
    pub peer: Option<String>,
    pub port: u16,
    pub rdma_dev: Option<String>,
    pub gid_index: Option<u32>,
    pub cubin: Option<PathBuf>,
    pub transport: TpTransportKind,
}

impl Default for TpOptions {
    fn default() -> Self {
        Self {
            tp_size: 1,
            tp_rank: 0,
            ip: None,
            peer: None,
            port: 18_765,
            rdma_dev: None,
            gid_index: None,
            cubin: None,
            transport: TpTransportKind::Auto,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub max_seq_len: usize,
    pub max_concurrent_slots: usize,
    pub max_prefill_chunk: usize,
    pub main_kv_dtype: KvCacheDType,
    pub mtp_enabled: bool,
    pub green_ctx_enabled: bool,
    pub l2_arena_bytes: usize,
    pub mtp_depth: usize,
    pub mtp_adaptive: bool,
    pub draft_shortlist_vocab: i32,
    pub mtp_use_fp8_lm_head: bool,
    pub cuda_graphs_enabled: bool,
    // Tensor parallel runtime options (TP1 defaults keep behavior unchanged).
    pub tp_size: u32,
    pub tp_rank: u32,
    pub tp_ip: Option<String>,
    pub tp_peer: Option<String>,
    pub tp_port: u16,
    pub tp_rdma_dev: Option<String>,
    pub tp_gid_index: Option<u32>,
    pub tp_cubin: Option<PathBuf>,
    pub tp_transport: TpTransportKind,
    pub tp_follower: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            max_seq_len: 1_048_576,
            max_concurrent_slots: 64,
            max_prefill_chunk: 2048,
            main_kv_dtype: KvCacheDType::Fp8E4M3,
            mtp_enabled: true,
            green_ctx_enabled: true,
            l2_arena_bytes: 12 * 1024 * 1024,
            mtp_depth: 3,
            mtp_adaptive: true,
            draft_shortlist_vocab: 65_536,
            mtp_use_fp8_lm_head: false,
            cuda_graphs_enabled: true,
            tp_size: 1,
            tp_rank: 0,
            tp_ip: None,
            tp_peer: None,
            tp_port: 18_765,
            tp_rdma_dev: None,
            tp_gid_index: None,
            tp_cubin: None,
            tp_transport: TpTransportKind::Auto,
            tp_follower: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SlotState {
    pub active: bool,
    pub seq_len: usize,
    pub mtp_kv_len: usize,
    pub pages: Vec<i32>,
    pub mtp_ema_k0: f32,
    pub mtp_ema_k1: f32,
    pub cached_prefix_tokens: usize,
    pub mtp_tracker: MtpDepthTracker,
}

#[derive(Debug, Clone)]
pub struct SpecDecodeOutcome {
    pub accepted_tokens: Vec<u32>,
    pub proposed_drafts: usize,
    pub accepted_drafts: usize,
}

#[derive(Debug, Clone, Default)]
pub struct BootTimings {
    pub weights_load_s: f64,
    pub cubin_load_s: f64,
    pub ready_s: f64,
    pub weights_bytes: usize,
    pub green_pairs_ready: Vec<String>,
    pub cublaslt_active: bool,
}

const HOST_STAGING_BYTES: usize = 1024 * 1024;
const HOST_STAGING_ALIGN: usize = 64;

struct PinnedHostStagingInner {
    ptr: *mut u8,
    cap: usize,
    cursor: usize,
    fallback: Vec<u8>,
}

unsafe impl Send for PinnedHostStagingInner {}

struct PinnedHostStaging {
    inner: std::sync::Mutex<PinnedHostStagingInner>,
}

impl PinnedHostStaging {
    fn new(drv: &CudaDriver, cap: usize) -> Self {
        let (ptr, actual_cap, fallback) = match drv.alloc_pinned_host(cap) {
            Some(p) => (p, cap, Vec::new()),
            None => (std::ptr::null_mut(), cap, vec![0u8; cap]),
        };
        Self {
            inner: std::sync::Mutex::new(PinnedHostStagingInner {
                ptr,
                cap: actual_cap,
                cursor: 0,
                fallback,
            }),
        }
    }

    fn release(&self, drv: &CudaDriver) {
        if let Ok(mut guard) = self.inner.lock()
            && !guard.ptr.is_null()
        {
            drv.free_pinned_host(guard.ptr);
            guard.ptr = std::ptr::null_mut();
            guard.cap = 0;
            guard.cursor = 0;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MtpGraphKey {
    depth: usize,
    greedy: bool,
    draft_vocab: i32,
    draft_fp8: bool,
    score_bucket: Option<usize>,
}

#[cfg(feature = "tp2")]
struct TpCollectiveHandle(nemochonk_rdma::TpCollective);

#[cfg(feature = "tp2")]
unsafe impl Send for TpCollectiveHandle {}

pub struct NemoChonkGpuEngine {
    pub config: NemoChonkConfig,
    pub opts: EngineOptions,
    pub boot_timings: BootTimings,
    geo: LocalTpGeo,
    replicated_dense: bool,
    replicated_shared: bool,
    replicated_gdp_wo: bool,
    replicated_dsa_wo: bool,
    sharded_lm_head: bool,
    local_vocab: usize,
    lm_head_stripe_rows: usize,
    sharded_latent_up: bool,
    has_k2048_gemv: bool,
    has_k384_gemv: bool,
    has_k6144_gemv: bool,
    has_k6144_f32_gemv: bool,
    has_gdp_v4: bool,
    has_gdp_v4_bf16: bool,
    has_gdp_pchunk_smem: bool,
    tp_ar_chunk_bytes: usize,
    profile: TpProfile,
    #[cfg(feature = "tp2")]
    tp: Option<TpCollectiveHandle>,

    drv: CudaDriver,
    cublaslt: Option<CublasLt>,
    cublaslt_ws: CuDevicePtr,
    cublaslt_compute_ws: CuDevicePtr,
    weight_backing: WeightBacking,

    tok_embeddings: CuDevicePtr,
    wide_residual_readout: CuDevicePtr,
    final_norm: CuDevicePtr,
    target_lm_head: TargetLmHeadW,
    lm_head_r4: CuDevicePtr,
    draft_lm_head: Option<Nvfp4DenseW>,
    blocks: Vec<BlockW>,
    mtp: Option<MtpW>,

    main_kv_pools: Vec<VmmSlab>,
    main_idx_pools: Vec<VmmSlab>,
    mtp_kv_pool: Option<VmmSlab>,
    mtp_idx_pool: Option<VmmSlab>,
    max_pages_total: usize,
    max_pages_per_slot: usize,
    free_pages: Vec<i32>,
    next_virgin_page: i32,
    page_refcounts: Vec<u32>,
    d_page_tables: CuDevicePtr,

    gdp_ssm_slab: CuDevicePtr,
    gdp_conv_slab: CuDevicePtr,
    gdp_ssm_snaps: CuDevicePtr,
    gdp_conv_snaps: CuDevicePtr,
    gdp_replay_buf: CuDevicePtr,
    gdp_a_logs: CuDevicePtr,
    gdp_dt_biases: CuDevicePtr,
    d_small_ints: CuDevicePtr,
    slot_last_hidden: CuDevicePtr,

    prefix_ssm_slab: CuDevicePtr,
    prefix_conv_slab: CuDevicePtr,
    prefix_last_hidden: CuDevicePtr,
    prefix_index: PrefixIndex<usize>,

    vis_rows_dev: CuDevicePtr,
    vis_rows_cap_bytes: usize,
    vis_offs_dev: CuDevicePtr,
    vis_offs_cap_bytes: usize,

    decode_ws: ScratchArena,
    compute_ws: ScratchArena,
    host_staging: PinnedHostStaging,
    compute_staging: PinnedHostStaging,
    compute_done_event: Option<SendEvent>,
    async_prefill: Option<AsyncPrefillState>,
    hot_io: HotIoBuffers,
    tuning: EngineTuning,

    graph_decode_batch: HashMap<(usize, bool, Option<usize>), GraphExec>,
    graph_mtp: HashMap<MtpGraphKey, GraphExec>,
    mtp_step_ms: [f32; MAX_MTP_DEPTH],
    mtp_step_ms_warmed: [bool; MAX_MTP_DEPTH],

    green_pairs: HashMap<&'static str, GreenCtxPair>,
    pub active_ladder: Gb10GreenCtxLadder,
    tp_trace: bool,
    trace_seq: AtomicU64,

    slots: Vec<SlotState>,
    pub mtp_total_proposed: u64,
    pub mtp_total_accepted_drafts: u64,
    pub mtp_total_steps: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cached_tokens_total: u64,
}

impl NemoChonkGpuEngine {
    pub fn load(
        ncbin_path: impl AsRef<Path>,
        cubin_path: impl AsRef<Path>,
        opts: EngineOptions,
    ) -> Result<Self> {
        Self::load_with_tp(ncbin_path, cubin_path, opts, None)
    }

    pub fn load_with_tp(
        ncbin_path: impl AsRef<Path>,
        cubin_path: impl AsRef<Path>,
        mut opts: EngineOptions,
        tp: Option<TpOptions>,
    ) -> Result<Self> {
        let eff_tp_size = tp.as_ref().map(|t| t.tp_size).unwrap_or(opts.tp_size);
        let eff_tp_rank = tp.as_ref().map(|t| t.tp_rank).unwrap_or(opts.tp_rank);
        if eff_tp_size != 1 && eff_tp_size != 2 {
            bail!("unsupported tp_size {eff_tp_size} (supported: 1, 2)");
        }
        if eff_tp_rank >= eff_tp_size {
            bail!("tp_rank {eff_tp_rank} out of range for tp_size {eff_tp_size}");
        }
        if eff_tp_size > 1 && !cfg!(feature = "tp2") {
            bail!(
                "tp_size={eff_tp_size} requested but nemochonk-model was built without the `tp2` feature (rebuild with --features cuda,tp2)"
            );
        }
        let tp_cfg = TpConfig::new(eff_tp_size, eff_tp_rank).map_err(|e| anyhow::anyhow!(e))?;
        let geo = LocalTpGeo::for_tp(tp_cfg.tp_size).map_err(|e| anyhow::anyhow!(e))?;
        opts.tp_size = eff_tp_size;
        opts.tp_rank = eff_tp_rank;
        let t_total = Instant::now();
        let tuning = EngineTuning::from_env();
        let t_cubin = Instant::now();
        let ncbin_ref = ncbin_path.as_ref();
        let cubin_ref = cubin_path.as_ref();
        let (drv_res, reader_res) = std::thread::scope(|s| {
            let r_handle = s.spawn(move || NcBinReader::open_manifest(ncbin_ref));
            let d = CudaDriver::init(cubin_ref);
            let r = r_handle
                .join()
                .map_err(|_| anyhow::anyhow!("manifest reader thread panicked"));
            (d, r)
        });
        let drv = drv_res?;
        let cubin_load_s = t_cubin.elapsed().as_secs_f64();
        let reader = reader_res??;

        #[cfg(feature = "tp2")]
        let tp_cfg_opt = if eff_tp_size > 1 {
            let tpo = tp.clone().unwrap_or_else(|| TpOptions {
                tp_size: eff_tp_size,
                tp_rank: eff_tp_rank,
                ip: opts.tp_ip.clone(),
                peer: opts.tp_peer.clone(),
                port: opts.tp_port,
                rdma_dev: opts.tp_rdma_dev.clone(),
                gid_index: opts.tp_gid_index,
                cubin: opts.tp_cubin.clone(),
                transport: opts.tp_transport,
            });
            let parse_opt_ip = |label: &str, raw: Option<&str>| -> Result<Option<IpAddr>> {
                match raw.map(str::trim) {
                    None | Some("") | Some("auto") => Ok(None),
                    Some(s) => s
                        .parse::<IpAddr>()
                        .map(Some)
                        .with_context(|| format!("invalid {label} '{s}'")),
                }
            };
            let bind_ip = parse_opt_ip("--tp-ip", tpo.ip.as_deref())?;
            let peer_ip = parse_opt_ip("--tp-peer", tpo.peer.as_deref())?;
            let cubin_path = tpo
                .cubin
                .clone()
                .or_else(|| opts.tp_cubin.clone())
                .unwrap_or_else(|| cubin_ref.to_path_buf());
            let max_bytes = (tuning.tp_ar_chunk_kib * 1024).max(256);
            let transport = match tpo.transport {
                TpTransportKind::Auto => nemochonk_rdma::TpTransport::Auto,
                TpTransportKind::Rdma => nemochonk_rdma::TpTransport::Rdma,
                TpTransportKind::Tcp => nemochonk_rdma::TpTransport::Tcp,
            };
            let ib_device = tpo
                .rdma_dev
                .clone()
                .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("auto"));
            Some(nemochonk_rdma::TpCollectiveConfig {
                rank: eff_tp_rank,
                size: eff_tp_size,
                bind_ip,
                peer_ip,
                tcp_port: tpo.port,
                ib_device,
                gid_index: tpo.gid_index,
                cubin_path,
                max_bytes,
                transport,
            })
        } else {
            None
        };
        #[cfg(feature = "tp2")]
        let tp_bg_handle = if tuning.tp_async_connect
            && let Some(cfg) = tp_cfg_opt.clone()
        {
            info!(
                rank = eff_tp_rank,
                size = eff_tp_size,
                port = cfg.tcp_port,
                max_bytes = cfg.max_bytes,
                "connecting TP collective asynchronously during boot"
            );
            Some(
                std::thread::Builder::new()
                    .name("tp-connect".into())
                    .spawn(move || {
                        nemochonk_rdma::TpCollective::connect(cfg)
                            .map_err(|e| anyhow::anyhow!("TP collective connect failed: {e}"))
                    })
                    .context("failed to spawn tp-connect thread")?,
            )
        } else {
            None
        };

        let l2_cap = opts.l2_arena_bytes.min(MAX_L2_PERSIST_BYTES);
        drv.set_l2_persist_limit(l2_cap);
        drv.set_func_max_dynamic_smem(
            drv.func("nc_dsa_indexer_score_fp8_tiled32"),
            DSA_TILED32_SMEM_BYTES,
        )?;
        drv.set_func_max_dynamic_smem(
            drv.func("nc_dsa_indexer_topk_fp8_q128_stripe"),
            DSA_STRIPE_SMEM_BYTES,
        )?;
        drv.set_func_max_dynamic_smem(
            drv.func("nc_gdp_prefill_chunkwy_tc"),
            GDP_CHUNKWY_SMEM_BYTES,
        )?;

        let cublaslt_ws = drv.alloc(crate::cuda_driver::CUBLASLT_WORKSPACE_BYTES)?;
        let cublaslt_compute_ws = drv.alloc(crate::cuda_driver::CUBLASLT_WORKSPACE_BYTES)?;
        let cublaslt = CublasLt::try_new(cublaslt_ws);
        if let Some(ref lt) = cublaslt {
            lt.register_stream_workspace(drv.main_stream, cublaslt_ws);
        }
        let cublaslt_active = cublaslt.is_some();

        let t_w = Instant::now();
        let manifest = reader.manifest().clone();
        let config = manifest.config.clone();
        geo.validate_config(&config).map_err(|e| anyhow::anyhow!(e))?;
        let data_len = manifest.data_len as usize;
        info!(
            gib = format!("{:.2}", data_len as f64 / (1024.0 * 1024.0 * 1024.0)),
            tensors = manifest.entries.len(),
            mode = ?tuning.weight_load_mode,
            readers = tuning.direct_io_readers,
            chunk_mib = tuning.direct_io_chunk_bytes / (1024 * 1024),
            "allocating weight slab and streaming .ncbin via O_DIRECT"
        );
        let io_pin_cpus = default_io_pin_cpus();
        let stream_opts = StreamLoadOptions {
            num_readers: tuning.direct_io_readers,
            chunk_bytes: tuning.direct_io_chunk_bytes,
            direct_io: true,
            pin_cpus: io_pin_cpus,
            use_fadvise_dontneed_before: false,
            use_fadvise_sequential: true,
        };
        let weight_backing = match tuning.weight_load_mode {
            WeightLoadMode::Staged => {
                let preload_len = boot_preload_bytes(tuning.boot_preload_gib, data_len);
                if preload_len > 0 {
                    let data_off = manifest.data_offset;
                    let (slab_res, pre_res) = std::thread::scope(|s| {
                        let pre_opts = &stream_opts;
                        let h = s.spawn(move || {
                            preload_ncbin_prefix_into_host(
                                ncbin_ref,
                                data_off,
                                preload_len,
                                pre_opts,
                            )
                        });
                        let sl = drv.vmm_reserve_and_map(data_len, data_len);
                        let pr = h
                            .join()
                            .map_err(|_| anyhow::anyhow!("preload thread panicked"));
                        (sl, pr)
                    });
                    let slab = slab_res?;
                    let mut start_off = 0usize;
                    let mut reg_buf: Option<AlignedHostBuffer> = None;
                    if let Ok(Ok((mut buf, read_ms))) = pre_res {
                        let t_reg = Instant::now();
                        match unsafe { drv.host_register_mapped(buf.as_mut_ptr(), preload_len) } {
                            Ok(src_dev) => {
                                let reg_ms = t_reg.elapsed().as_secs_f64() * 1000.0;
                                info!(
                                    preload_gib = format!("{:.2}", preload_len as f64 / (1024.0 * 1024.0 * 1024.0)),
                                    read_ms = format!("{read_ms:.1}"),
                                    reg_ms = format!("{reg_ms:.1}"),
                                    "preloaded .ncbin prefix during VMM reserve"
                                );
                                drv.dtod_async(slab.base_ptr, src_dev, preload_len, drv.main_stream)?;
                                start_off = preload_len;
                                reg_buf = Some(buf);
                            }
                            Err(e) => {
                                tracing::warn!(error = %e, "host_register_mapped failed for preload prefix; streaming full file");
                            }
                        }
                    }
                    let stream_res = stream_ncbin_into_vmm(
                        &drv,
                        &ncbin_path,
                        (manifest.data_offset, start_off, data_len),
                        slab.base_ptr,
                        &stream_opts,
                        eff_tp_size,
                        None,
                    );
                    if let Some(mut buf) = reg_buf {
                        let _ = unsafe { drv.host_unregister(buf.as_mut_ptr()) };
                    }
                    if let Err(e) = stream_res {
                        drv.free_vmm_slab(slab);
                        return Err(e);
                    }
                    WeightBacking::Vmm(slab)
                } else if tuning.use_vmm_prefetch {
                    let mut slab = drv.vmm_reserve_va(data_len)?;
                    let pf_res = (|| -> Result<()> {
                        let mut pf = drv.vmm_spawn_handle_prefetcher(&slab, data_len, 256 << 20)?;
                        stream_ncbin_into_vmm(
                            &drv,
                            &ncbin_path,
                            (manifest.data_offset, 0, data_len),
                            slab.base_ptr,
                            &stream_opts,
                            eff_tp_size,
                            Some((&mut slab, &mut pf)),
                        )?;
                        drv.vmm_map_through(&mut slab, &mut pf, data_len)
                    })();
                    if let Err(e) = pf_res {
                        drv.free_vmm_slab(slab);
                        return Err(e);
                    }
                    WeightBacking::Vmm(slab)
                } else {
                    let slab = drv.vmm_reserve_and_map(data_len, data_len)?;
                    stream_ncbin_into_vmm(
                        &drv,
                        &ncbin_path,
                        (manifest.data_offset, 0, data_len),
                        slab.base_ptr,
                        &stream_opts,
                        eff_tp_size,
                        None,
                    )?;
                    WeightBacking::Vmm(slab)
                }
            }
            WeightLoadMode::VmmHostNuma => {
                let slab = drv.vmm_reserve_and_map_host_numa(data_len, data_len)?;
                if slab.host_accessible {
                    unsafe {
                        reader.stream_payload_with_opts(
                            slab.base_ptr as *mut u8,
                            &stream_opts,
                            |_| {},
                        )?;
                    }
                } else {
                    stream_ncbin_into_vmm(
                        &drv,
                        &ncbin_path,
                        (manifest.data_offset, 0, data_len),
                        slab.base_ptr,
                        &stream_opts,
                        eff_tp_size,
                        None,
                    )?;
                }
                WeightBacking::Vmm(slab)
            }
            WeightLoadMode::HostAlloc => {
                let buf = drv.alloc_mapped_pinned_host(data_len)?;
                unsafe {
                    reader.stream_payload_with_opts(buf.host_ptr, &stream_opts, |_| {})?;
                }
                WeightBacking::MappedHost(buf)
            }
            WeightLoadMode::HostRegister => {
                let mut buf = AlignedHostBuffer::new(data_len)?;
                unsafe {
                    reader.stream_payload_with_opts(buf.as_mut_ptr(), &stream_opts, |_| {})?;
                }
                let dev_ptr = unsafe { drv.host_register_mapped(buf.as_mut_ptr(), data_len)? };
                WeightBacking::RegisteredHost { buf, dev_ptr }
            }
        };
        let weight_base = weight_backing.base_ptr();
        let weights_load_s = t_w.elapsed().as_secs_f64();
        info!(
            weights_load_s = format!("{weights_load_s:.2}s"),
            gb_s = format!("{:.2}", (data_len as f64 / 1e9) / weights_load_s.max(1e-3)),
            "loaded .ncbin weights into weight backing"
        );

        let ptr_of = |name: &str| -> Result<CuDevicePtr> {
            let e = reader.entry(name)?;
            Ok(weight_base + e.offset)
        };
        let nvfp4_of = |prefix: &str| -> Result<Nvfp4DenseW> {
            let eu = reader.entry(&format!("{prefix}.u8"))?;
            let es = reader.entry(&format!("{prefix}.sc"))?;
            let ez = reader.entry(&format!("{prefix}.sc_swz"))?;
            Ok(Nvfp4DenseW {
                u8_ptr: weight_base + eu.offset,
                sc_ptr: weight_base + es.offset,
                sc_swz_ptr: weight_base + ez.offset,
                tensor_scale: eu.tensor_scale,
                rows: eu.shape[0] as i32,
                cols: (eu.shape[1] * 2) as i32,
            })
        };

        let tok_embeddings = ptr_of("tok_embeddings")?;
        let wide_residual_readout = ptr_of("wide_residual_readout")?;
        let final_norm = ptr_of("final_norm")?;

        let (target_lm_head, draft_lm_head) = match manifest.lm_head_quant {
            LmHeadQuant::Bf16 => (TargetLmHeadW::Bf16(ptr_of("lm_head.bf16")?), None),
            LmHeadQuant::Fp8TargetNvfp4Draft => (
                TargetLmHeadW::Fp8Block32 {
                    u8_ptr: ptr_of("lm_head.fp8_u8")?,
                    sc_ptr: ptr_of("lm_head.fp8_sc")?,
                },
                Some(nvfp4_of("lm_head_draft.nvfp4")?),
            ),
            LmHeadQuant::Nvfp4 => {
                let w = nvfp4_of("lm_head.nvfp4")?;
                (TargetLmHeadW::Nvfp4(w), Some(w))
            }
        };

        let mut blocks = Vec::with_capacity(config.blocks.len());
        for blk in &config.blocks {
            let bp = format!("b{}", blk.block_idx);
            let mixer = match blk.mixer {
                MixerType::GdpLinear => MixerW::Gdp(GdpLayerW {
                    wqkv_gate: nvfp4_of(&format!("{bp}.gdp.wqkv_gate"))?,
                    wo: nvfp4_of(&format!("{bp}.gdp.wo"))?,
                    w_decay_beta: ptr_of(&format!("{bp}.gdp.w_decay_beta"))?,
                    conv1d: ptr_of(&format!("{bp}.gdp.conv1d"))?,
                    a_log: ptr_of(&format!("{bp}.gdp.a_log"))?,
                    dt_bias: ptr_of(&format!("{bp}.gdp.dt_bias"))?,
                    o_norm: ptr_of(&format!("{bp}.gdp.o_norm"))?,
                }),
                MixerType::DsaSparseMqa => MixerW::Dsa(DsaLayerW {
                    wqkv: nvfp4_of(&format!("{bp}.dsa.wqkv"))?,
                    wo: nvfp4_of(&format!("{bp}.dsa.wo"))?,
                    has_indexer: blk.has_indexer,
                    idx_q_norm_w: ptr_of(&format!("{bp}.dsa.idx_q_norm_w"))?,
                    idx_q_norm_b: ptr_of(&format!("{bp}.dsa.idx_q_norm_b"))?,
                    idx_k_norm_w: ptr_of(&format!("{bp}.dsa.idx_k_norm_w"))?,
                    idx_k_norm_b: ptr_of(&format!("{bp}.dsa.idx_k_norm_b"))?,
                    idx_wq_b: nvfp4_of(&format!("{bp}.dsa.idx_wq_b"))?,
                    idx_wk_wproj: ptr_of(&format!("{bp}.dsa.idx_wk_wproj"))?,
                }),
            };
            let (ffn_r, ffn_w, ffn_ret, ffn_n, ffn) = match blk.ffn {
                FfnType::None => (0, 0, 0, 0, FfnW::None),
                FfnType::Dense => (
                    ptr_of(&format!("{bp}.ffn_read_logit"))?,
                    ptr_of(&format!("{bp}.ffn_write_logit"))?,
                    ptr_of(&format!("{bp}.ffn_ret_logit"))?,
                    ptr_of(&format!("{bp}.ffn_norm"))?,
                    FfnW::Dense(DenseFfnW {
                        w1: nvfp4_of(&format!("{bp}.dense.w1"))?,
                        w2: nvfp4_of(&format!("{bp}.dense.w2"))?,
                    }),
                ),
                FfnType::LatentMoe => (
                    ptr_of(&format!("{bp}.ffn_read_logit"))?,
                    ptr_of(&format!("{bp}.ffn_write_logit"))?,
                    ptr_of(&format!("{bp}.ffn_ret_logit"))?,
                    ptr_of(&format!("{bp}.ffn_norm"))?,
                    FfnW::Moe(LatentMoeW {
                        shortcut_read_logit: ptr_of(&format!("{bp}.moe.shortcut_read_logit"))?,
                        shortcut_norm: ptr_of(&format!("{bp}.moe.shortcut_norm"))?,
                        gate: ptr_of(&format!("{bp}.moe.gate"))?,
                        router_biases: ptr_of(&format!("{bp}.moe.router_biases"))?,
                        latent_down: nvfp4_of(&format!("{bp}.moe.latent_down"))?,
                        latent_norm: ptr_of(&format!("{bp}.moe.latent_norm"))?,
                        latent_up: nvfp4_of(&format!("{bp}.moe.latent_up"))?,
                        shared_w1: nvfp4_of(&format!("{bp}.moe.shared_w1"))?,
                        shared_w2: nvfp4_of(&format!("{bp}.moe.shared_w2"))?,
                        w1_u8: ptr_of(&format!("{bp}.moe.w1_u8"))?,
                        w1_sc: ptr_of(&format!("{bp}.moe.w1_sc"))?,
                        w1_ts: ptr_of(&format!("{bp}.moe.w1_ts"))?,
                        w2_u8: ptr_of(&format!("{bp}.moe.w2_u8"))?,
                        w2_sc: ptr_of(&format!("{bp}.moe.w2_sc"))?,
                        w2_ts: ptr_of(&format!("{bp}.moe.w2_ts"))?,
                    }),
                ),
            };
            blocks.push(BlockW {
                attn_read_logit: ptr_of(&format!("{bp}.attn_read_logit"))?,
                attn_write_logit: ptr_of(&format!("{bp}.attn_write_logit"))?,
                attn_ret_logit: ptr_of(&format!("{bp}.attn_ret_logit"))?,
                attn_norm: ptr_of(&format!("{bp}.attn_norm"))?,
                mixer,
                gdp_idx: blk.gdp_idx,
                dsa_idx: blk.dsa_idx,
                ffn_read_logit: ffn_r,
                ffn_write_logit: ffn_w,
                ffn_ret_logit: ffn_ret,
                ffn_norm: ffn_n,
                ffn,
            });
        }

        let mtp = if manifest.include_mtp && opts.mtp_enabled {
            Some(MtpW {
                norm_e: ptr_of("mtp.norm_e")?,
                norm_h: ptr_of("mtp.norm_h")?,
                norm_out: ptr_of("mtp.norm")?,
                linear: nvfp4_of("mtp.linear")?,
                attn_norm: ptr_of("mtp.l0.attn_norm")?,
                dsa: DsaLayerW {
                    wqkv: nvfp4_of("mtp.l0.dsa.wqkv")?,
                    wo: nvfp4_of("mtp.l0.dsa.wo")?,
                    has_indexer: true,
                    idx_q_norm_w: ptr_of("mtp.l0.dsa.idx_q_norm_w")?,
                    idx_q_norm_b: ptr_of("mtp.l0.dsa.idx_q_norm_b")?,
                    idx_k_norm_w: ptr_of("mtp.l0.dsa.idx_k_norm_w")?,
                    idx_k_norm_b: ptr_of("mtp.l0.dsa.idx_k_norm_b")?,
                    idx_wq_b: nvfp4_of("mtp.l0.dsa.idx_wq_b")?,
                    idx_wk_wproj: ptr_of("mtp.l0.dsa.idx_wk_wproj")?,
                },
                ffn_norm: ptr_of("mtp.l0.ffn_norm")?,
                moe: LatentMoeW {
                    shortcut_read_logit: 0,
                    shortcut_norm: ptr_of("mtp.l0.moe.shortcut_norm")?,
                    gate: ptr_of("mtp.l0.moe.gate")?,
                    router_biases: ptr_of("mtp.l0.moe.router_biases")?,
                    latent_down: nvfp4_of("mtp.l0.moe.latent_down")?,
                    latent_norm: ptr_of("mtp.l0.moe.latent_norm")?,
                    latent_up: nvfp4_of("mtp.l0.moe.latent_up")?,
                    shared_w1: nvfp4_of("mtp.l0.moe.shared_w1")?,
                    shared_w2: nvfp4_of("mtp.l0.moe.shared_w2")?,
                    w1_u8: ptr_of("mtp.l0.moe.w1_u8")?,
                    w1_sc: ptr_of("mtp.l0.moe.w1_sc")?,
                    w1_ts: ptr_of("mtp.l0.moe.w1_ts")?,
                    w2_u8: ptr_of("mtp.l0.moe.w2_u8")?,
                    w2_sc: ptr_of("mtp.l0.moe.w2_sc")?,
                    w2_ts: ptr_of("mtp.l0.moe.w2_ts")?,
                },
            })
        } else {
            None
        };

        let max_pages_per_slot = opts.max_seq_len.div_ceil(PAGE_TOKENS) + 4;
        let max_total_tokens_env = std::env::var("PERENCE_MAX_TOTAL_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let max_pages_total =
            compute_max_pages_total(opts.max_seq_len, eff_tp_size, max_total_tokens_env);
        let kv_row_bytes = match opts.main_kv_dtype {
            KvCacheDType::Fp8E4M3 => KV_FP8_ROW_BYTES,
            KvCacheDType::Bf16 => KV_BF16_ROW_BYTES,
        };
        let kv_page_bytes = PAGE_TOKENS * kv_row_bytes;
        let idx_page_bytes = PAGE_TOKENS * IDX_FP8_ROW_BYTES;
        let init_pages = 512usize.min(max_pages_total);

        let t_kv = Instant::now();
        let num_dsa = config.num_dsa_blocks();
        let mut main_kv_pools = Vec::with_capacity(num_dsa);
        let mut main_idx_pools = Vec::with_capacity(num_dsa);
        for _ in 0..num_dsa {
            main_kv_pools.push(drv.vmm_reserve_and_map(
                max_pages_total * kv_page_bytes,
                init_pages * kv_page_bytes,
            )?);
            main_idx_pools.push(drv.vmm_reserve_and_map(
                max_pages_total * idx_page_bytes,
                init_pages * idx_page_bytes,
            )?);
        }
        let (mtp_kv_pool, mtp_idx_pool) = if mtp.is_some() {
            let mtp_kv_pb = PAGE_TOKENS * KV_BF16_ROW_BYTES;
            (
                Some(drv.vmm_reserve_and_map(
                    max_pages_total * mtp_kv_pb,
                    init_pages * mtp_kv_pb,
                )?),
                Some(drv.vmm_reserve_and_map(
                    max_pages_total * idx_page_bytes,
                    init_pages * idx_page_bytes,
                )?),
            )
        } else {
            (None, None)
        };

        let d_page_tables = drv.alloc(opts.max_concurrent_slots * max_pages_per_slot * 4)?;
        let vmm_kv_ms = t_kv.elapsed().as_secs_f64() * 1000.0;

        let replicated_env = std::env::var("PERENCE_TP_REPLICATED_GROUPS").unwrap_or_default();
        let env_groups = parse_tp_replicated_env_flags(&replicated_env);
        let manifest_groups = parse_tp_replicated_group_flags(&manifest.tp_replicated_groups)
            .map_err(|e| anyhow::anyhow!("manifest.tp_replicated_groups: {e}"))?;
        let requested_groups = env_groups.union(manifest_groups);
        if requested_groups.any() {
            info!(
                manifest_shared = manifest_groups.shared,
                manifest_dense = manifest_groups.dense,
                manifest_gdp_wo = manifest_groups.gdp_wo,
                manifest_dsa_wo = manifest_groups.dsa_wo,
                env_shared = !replicated_env.is_empty(),
                env_gdp_wo = env_groups.gdp_wo,
                env_dsa_wo = env_groups.dsa_wo,
                "TP replicated groups requested"
            );
        }
        let (replicated_dense, replicated_shared, replicated_gdp_wo, replicated_dsa_wo) =
            if eff_tp_size > 1 && requested_groups.any() {
                let tp_usize = eff_tp_size as usize;
                let full_dense = geo.dense_ffn_hidden_dim * tp_usize;
                let full_moe = geo.moe_expert_hidden_dim * tp_usize;
                let full_gdp_wo = geo.gdp_out_dim * tp_usize;
                let full_dsa_wo = geo.dsa_wo_cols * tp_usize;
                let mut dense_shapes: Vec<(i32, i32, i32, i32)> = Vec::new();
                let mut shared_shapes: Vec<(i32, i32, i32, i32)> = Vec::new();
                let mut gdp_wo_shapes: Vec<(i32, i32)> = Vec::new();
                let mut dsa_wo_shapes: Vec<(i32, i32)> = Vec::new();
                for blk in &blocks {
                    match blk.mixer {
                        MixerW::Gdp(ref g) => gdp_wo_shapes.push((g.wo.rows, g.wo.cols)),
                        MixerW::Dsa(ref d) => dsa_wo_shapes.push((d.wo.rows, d.wo.cols)),
                    }
                    match blk.ffn {
                        FfnW::Dense(ref d) => dense_shapes.push((
                            d.w1.rows,
                            d.w1.cols,
                            d.w2.rows,
                            d.w2.cols,
                        )),
                        FfnW::Moe(ref m) => shared_shapes.push((
                            m.shared_w1.rows,
                            m.shared_w1.cols,
                            m.shared_w2.rows,
                            m.shared_w2.cols,
                        )),
                        FfnW::None => {}
                    }
                }
                if let Some(ref m) = mtp {
                    shared_shapes.push((
                        m.moe.shared_w1.rows,
                        m.moe.shared_w1.cols,
                        m.moe.shared_w2.rows,
                        m.moe.shared_w2.cols,
                    ));
                    dsa_wo_shapes.push((m.dsa.wo.rows, m.dsa.wo.cols));
                }
                let dense_ok = replicated_shapes_match_full(&dense_shapes, full_dense);
                if requested_groups.dense && !dense_ok {
                    bail!(
                        "replicated group 'dense' requires full-shape dense.w1/w2 entries (expected w1=[{full_dense},{HIDDEN_SIZE}] w2=[{HIDDEN_SIZE},{full_dense}], first dense shapes={:?})",
                        dense_shapes.first()
                    );
                }
                let shared_ok = replicated_shapes_match_full(&shared_shapes, full_moe);
                if requested_groups.shared && !shared_ok {
                    bail!(
                        "replicated group 'shared' requires full-shape shared expert entries (incl MTP when loaded) (expected shared_w1=[{full_moe},{HIDDEN_SIZE}] shared_w2=[{HIDDEN_SIZE},{full_moe}], first shared shapes={:?})",
                        shared_shapes.first()
                    );
                }
                let gdp_wo_ok =
                    replicated_wo_shapes_match_full(&gdp_wo_shapes, HIDDEN_SIZE, full_gdp_wo);
                if requested_groups.gdp_wo && !gdp_wo_ok {
                    bail!(
                        "replicated group 'gdp_wo' requires full-shape gdp.wo entries (expected rows={HIDDEN_SIZE} cols={full_gdp_wo} u8_shape=[{HIDDEN_SIZE},{}], entries={}, first gdp.wo shapes={:?})",
                        full_gdp_wo / 2,
                        gdp_wo_shapes.len(),
                        gdp_wo_shapes.first()
                    );
                }
                let dsa_wo_ok =
                    replicated_wo_shapes_match_full(&dsa_wo_shapes, HIDDEN_SIZE, full_dsa_wo);
                if requested_groups.dsa_wo && !dsa_wo_ok {
                    bail!(
                        "replicated group 'dsa_wo' requires full-shape dsa.wo + mtp.l0.dsa.wo entries (expected rows={HIDDEN_SIZE} cols={full_dsa_wo} u8_shape=[{HIDDEN_SIZE},{}], entries={}, first dsa.wo shapes={:?})",
                        full_dsa_wo / 2,
                        dsa_wo_shapes.len(),
                        dsa_wo_shapes.first()
                    );
                }
                (
                    requested_groups.dense && dense_ok,
                    requested_groups.shared && shared_ok,
                    requested_groups.gdp_wo && gdp_wo_ok,
                    requested_groups.dsa_wo && dsa_wo_ok,
                )
            } else {
                (false, false, false, false)
            };
        if replicated_dense
            || replicated_shared
            || replicated_gdp_wo
            || replicated_dsa_wo
        {
            info!(
                replicated_dense,
                replicated_shared,
                replicated_gdp_wo,
                replicated_dsa_wo,
                "TP replicated tensor groups detected; skipping collectives for those projections"
            );
        }

        let t_state = Instant::now();
        let max_prefix_ckpts = compute_max_prefix_checkpoints(
            std::env::var("PERENCE_MAX_PREFIX_CKPTS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok()),
        );
        let ssm_slot_bytes = ssm_slot_bytes_for(&geo, tuning.gdp_state_bf16);
        let ssm_total = opts.max_concurrent_slots * ssm_slot_bytes;
        let gdp_conv_slot_bytes = gdp_conv_slot_bytes_for(&geo);
        let conv_total = opts.max_concurrent_slots * gdp_conv_slot_bytes;
        let gdp_ssm_slab = drv.alloc(ssm_total)?;
        let gdp_conv_slab = drv.alloc(conv_total)?;
        let gdp_ssm_snaps = drv.alloc(MAX_MTP_WIN * ssm_slot_bytes)?;
        let gdp_conv_snaps = drv.alloc(MAX_MTP_WIN * gdp_conv_slot_bytes)?;
        let gdp_replay_buf = drv.alloc(gdp_replay_win_bytes_for(&geo))?;
        let gdp_vec_bytes = GDP_LAYERS * geo.gdp_n_v_heads * 4;
        let gdp_a_logs = drv.alloc(gdp_vec_bytes)?;
        let gdp_dt_biases = drv.alloc(gdp_vec_bytes)?;
        let d_small_ints = drv.alloc(256)?;
        for blk in &blocks {
            if let (MixerW::Gdp(ref gdp), Some(g_idx)) = (blk.mixer, blk.gdp_idx) {
                let off = (g_idx * geo.gdp_n_v_heads * 4) as u64;
                drv.dtod_async(
                    gdp_a_logs + off,
                    gdp.a_log,
                    geo.gdp_n_v_heads * 4,
                    drv.main_stream,
                )?;
                drv.dtod_async(
                    gdp_dt_biases + off,
                    gdp.dt_bias,
                    geo.gdp_n_v_heads * 4,
                    drv.main_stream,
                )?;
            }
        }
        drv.memset_async(gdp_ssm_slab, 0, ssm_total, drv.main_stream)?;
        drv.memset_async(gdp_conv_slab, 0, conv_total, drv.main_stream)?;
        let slot_last_hidden = drv.alloc(opts.max_concurrent_slots * HIDDEN_SIZE * 2)?;

        let prefix_ssm_slab = drv.alloc(max_prefix_ckpts * ssm_slot_bytes)?;
        let prefix_conv_slab = drv.alloc(max_prefix_ckpts * gdp_conv_slot_bytes)?;
        let prefix_last_hidden = drv.alloc(max_prefix_ckpts * HIDDEN_SIZE * 2)?;
        let state_alloc_ms = t_state.elapsed().as_secs_f64() * 1000.0;

        let target_lm_rows = match target_lm_head {
            TargetLmHeadW::Bf16(_) => reader.entry("lm_head.bf16")?.shape[0],
            TargetLmHeadW::Fp8Block32 { .. } => reader.entry("lm_head.fp8_u8")?.shape[0],
            TargetLmHeadW::Nvfp4(w) => w.rows as usize,
        };
        let draft_lm_rows = draft_lm_head.map(|w| w.rows as usize);
        let sharded_lm_head =
            detect_sharded_lm_head(target_lm_rows, draft_lm_rows, VOCAB_SIZE, eff_tp_size)?;
        let local_vocab = if sharded_lm_head {
            VOCAB_SIZE / eff_tp_size as usize
        } else {
            VOCAB_SIZE
        };
        let lm_head_stripe_rows = if sharded_lm_head {
            let s = manifest.tp_lm_head_stripe_rows;
            if s != 0 && !local_vocab.is_multiple_of(s) {
                bail!(
                    "manifest.tp_lm_head_stripe_rows={s} does not evenly divide local_vocab={local_vocab}"
                );
            }
            s
        } else {
            0
        };
        let mut latent_up_cols: Vec<i32> = blocks
            .iter()
            .filter_map(|b| match b.ffn {
                FfnW::Moe(ref m) => Some(m.latent_up.cols),
                _ => None,
            })
            .collect();
        if let Some(ref m) = mtp {
            latent_up_cols.push(m.moe.latent_up.cols);
        }
        let sharded_latent_up =
            detect_sharded_latent_up(&latent_up_cols, geo.moe_expert_latent_dim, eff_tp_size)?;
        let has_k2048_gemv = drv.optional_func("nc_gemv_nvfp4_k2048_b1").is_some();
        let has_k384_gemv = drv.optional_func("nc_gemv_nvfp4_k384_b1").is_some();
        let has_k6144_gemv = drv.optional_func("nc_gemv_nvfp4_k6144_b1").is_some();
        let has_k6144_f32_gemv = drv.optional_func("nc_gemv_nvfp4_k6144_f32_b1").is_some();
        let has_gdp_v4 =
            eff_tp_size > 1 && drv.optional_func("nc_gdp_conv_recurrence_fused_v4").is_some();
        let has_gdp_v4_bf16 = drv
            .optional_func("nc_gdp_conv_recurrence_fused_v4_bf16state")
            .is_some();
        let has_gdp_pchunk_smem = match drv.optional_func("nc_gdp_pchunk_wy_ab_smem") {
            Some(f) => drv
                .set_func_max_dynamic_smem(f, GDP_PCHUNK_WY_AB_SMEM_BYTES)
                .is_ok(),
            None => false,
        };
        if sharded_lm_head {
            for req_kern in [
                "nc_lm_head_pack_argmax_pair",
                "nc_lm_head_reduce_argmax_tp2",
                "nc_lm_head_bnb_rekey_tp2",
                "nc_lm_head_bnb_reduce_tp2",
                "nc_sample_pack_top256_pairs_tp2",
                "nc_sample_merge_top256_pairs_tp2",
            ] {
                if drv.optional_func(req_kern).is_none() {
                    bail!("sharded lm_head requires TP=2 cubin kernel {req_kern}");
                }
            }
            info!(
                local_vocab,
                lm_head_stripe_rows,
                "vocab-parallel LM head active"
            );
        }
        if sharded_latent_up {
            info!(
                local_latent_up_cols = geo.moe_expert_latent_dim / eff_tp_size as usize,
                "column-sharded moe.latent_up active"
            );
        }

        let t_ws = Instant::now();
        let max_score_stride = (opts.max_seq_len + 1).div_ceil(PAGE_TOKENS) * PAGE_TOKENS;
        let decode_ws = ScratchArena::alloc(
            &drv,
            &geo,
            opts.max_concurrent_slots.max(64),
            64,
            (max_score_stride, MAX_MTP_WIN),
            (
                replicated_dense,
                replicated_shared,
                replicated_gdp_wo,
                replicated_dsa_wo,
                sharded_lm_head,
            ),
        )?;
        let compute_ws = ScratchArena::alloc(
            &drv,
            &geo,
            opts.max_prefill_chunk.max(512),
            opts.max_concurrent_slots.max(64),
            (max_score_stride, 32),
            (
                replicated_dense,
                replicated_shared,
                replicated_gdp_wo,
                replicated_dsa_wo,
                sharded_lm_head,
            ),
        )?;
        let ws_alloc_ms = t_ws.elapsed().as_secs_f64() * 1000.0;

        let t_green = Instant::now();
        let mut green_pairs = HashMap::new();
        let mut green_pairs_ready = Vec::new();
        if opts.green_ctx_enabled {
            for rung in [
                Gb10GreenCtxLadder::LightMixed,
                Gb10GreenCtxLadder::HeavyMixed,
                Gb10GreenCtxLadder::LongCtxFallback,
            ] {
                match drv.create_green_ctx_pair(rung) {
                    Ok(pair) => {
                        drv.set_stream_streaming_gate(pair.compute_stream, weight_base, true);
                        if let Some(ref lt) = cublaslt {
                            lt.register_stream_workspace(pair.decode_stream, cublaslt_ws);
                            lt.register_stream_workspace(pair.compute_stream, cublaslt_compute_ws);
                        }
                        green_pairs_ready.push(rung.label().to_string());
                        green_pairs.insert(rung.label(), pair);
                    }
                    Err(e) => {
                        tracing::warn!(rung = rung.label(), error = %e, "Green Context rung unavailable");
                    }
                }
            }
        }

        let green_ms = t_green.elapsed().as_secs_f64() * 1000.0;
        let t_r4 = Instant::now();
        let lm_head_r4 = match (target_lm_head, draft_lm_head) {
            (TargetLmHeadW::Fp8Block32 { u8_ptr, sc_ptr }, Some(draft)) => {
                let r4_ptr = drv.alloc(local_vocab * 4)?;
                let mut wu = u8_ptr;
                let mut ws = sc_ptr;
                let mut du = draft.u8_ptr;
                let mut ds = draft.sc_ptr;
                let mut dts = draft.tensor_scale;
                let mut dr4 = r4_ptr;
                let mut v_i32 = local_vocab as i32;
                drv.launch(
                    drv.func("nc_lm_head_build_r4_bnb"),
                    ((local_vocab as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    0,
                    drv.main_stream,
                    &mut [
                        kp(&mut wu),
                        kp(&mut ws),
                        kp(&mut du),
                        kp(&mut ds),
                        kp(&mut dts),
                        kp(&mut dr4),
                        kp(&mut v_i32),
                    ],
                )?;
                r4_ptr
            }
            _ => 0,
        };

        if !manifest.w2_col_major {
            let w2_u8_bytes =
                MOE_NUM_EXPERTS * geo.moe_expert_hidden_dim * (geo.moe_expert_latent_dim / 2);
            let w2_sc_bytes =
                MOE_NUM_EXPERTS * geo.moe_expert_hidden_dim * (geo.moe_expert_latent_dim / 16);
            let tmp_u8 = drv.alloc(w2_u8_bytes)?;
            let tmp_sc = drv.alloc(w2_sc_bytes)?;
            let mut moe_ptrs: Vec<(CuDevicePtr, CuDevicePtr)> = blocks
                .iter()
                .filter_map(|b| match b.ffn {
                    FfnW::Moe(ref m) => Some((m.w2_u8, m.w2_sc)),
                    _ => None,
                })
                .collect();
            if let Some(ref m) = mtp {
                moe_ptrs.push((m.moe.w2_u8, m.moe.w2_sc));
            }
            for (w2_u8, w2_sc) in moe_ptrs {
                let mut su = w2_u8;
                let mut ss = w2_sc;
                let mut du = tmp_u8;
                let mut ds = tmp_sc;
                drv.launch(
                    drv.func("nc_transpose_w2_nvfp4_col_major"),
                    ((geo.moe_expert_hidden_dim / 16) as u32, MOE_NUM_EXPERTS as u32, 1),
                    (256, 1, 1),
                    0,
                    drv.main_stream,
                    &mut [kp(&mut su), kp(&mut ss), kp(&mut du), kp(&mut ds)],
                )?;
                drv.dtod_async(w2_u8, tmp_u8, w2_u8_bytes, drv.main_stream)?;
                drv.dtod_async(w2_sc, tmp_sc, w2_sc_bytes, drv.main_stream)?;
            }
            drv.sync_stream(drv.main_stream)?;
            drv.free(tmp_u8);
            drv.free(tmp_sc);
        }

        let r4_ms = t_r4.elapsed().as_secs_f64() * 1000.0;
        let t_sync = Instant::now();
        drv.sync_stream(drv.main_stream)?;
        let sync_ms = t_sync.elapsed().as_secs_f64() * 1000.0;
        let t_tp = Instant::now();

        #[cfg(feature = "tp2")]
        let tp_handle = if let Some(h) = tp_bg_handle {
            let c = h
                .join()
                .map_err(|_| anyhow::anyhow!("tp-connect thread panicked"))??;
            Some(TpCollectiveHandle(c))
        } else if let Some(cfg) = tp_cfg_opt {
            info!(
                rank = eff_tp_rank,
                size = eff_tp_size,
                port = cfg.tcp_port,
                max_bytes = cfg.max_bytes,
                "connecting TP collective"
            );
            let c = nemochonk_rdma::TpCollective::connect(cfg)
                .map_err(|e| anyhow::anyhow!("TP collective connect failed: {e}"))?;
            Some(TpCollectiveHandle(c))
        } else {
            None
        };

        let slots = (0..opts.max_concurrent_slots)
            .map(|_| SlotState {
                active: false,
                seq_len: 0,
                mtp_kv_len: 0,
                pages: Vec::new(),
                mtp_ema_k0: 0.75,
                mtp_ema_k1: 0.50,
                cached_prefix_tokens: 0,
                mtp_tracker: MtpDepthTracker::default(),
            })
            .collect();

        let tp_connect_ms = t_tp.elapsed().as_secs_f64() * 1000.0;
        info!(
            vmm_kv_ms = format!("{vmm_kv_ms:.1}"),
            state_alloc_ms = format!("{state_alloc_ms:.1}"),
            ws_alloc_ms = format!("{ws_alloc_ms:.1}"),
            green_ms = format!("{green_ms:.1}"),
            r4_ms = format!("{r4_ms:.1}"),
            sync_ms = format!("{sync_ms:.1}"),
            tp_connect_ms = format!("{tp_connect_ms:.1}"),
            max_prefix_ckpts,
            "post-weight boot breakdown"
        );
        let ready_s = t_total.elapsed().as_secs_f64();
        let boot_timings = BootTimings {
            weights_load_s,
            cubin_load_s,
            ready_s,
            weights_bytes: data_len,
            green_pairs_ready,
            cublaslt_active,
        };
        info!(?boot_timings, ?tuning, "NemoChonk GB10 sm_121a engine ready");

        let host_staging = PinnedHostStaging::new(&drv, HOST_STAGING_BYTES);
        let compute_staging = PinnedHostStaging::new(&drv, HOST_STAGING_BYTES);
        let compute_done_event = drv.create_event(true).ok().map(SendEvent);
        let hot_io = HotIoBuffers::new(&drv, opts.max_concurrent_slots, opts.max_prefill_chunk);
        let engine = Self {
            config,
            opts,
            boot_timings,
            geo,
            replicated_dense,
            replicated_shared,
            replicated_gdp_wo,
            replicated_dsa_wo,
            sharded_lm_head,
            local_vocab,
            lm_head_stripe_rows,
            sharded_latent_up,
            has_k2048_gemv,
            has_k384_gemv,
            has_k6144_gemv,
            has_k6144_f32_gemv,
            has_gdp_v4,
            has_gdp_v4_bf16,
            has_gdp_pchunk_smem,
            tp_ar_chunk_bytes: tuning.tp_ar_chunk_kib * 1024,
            profile: TpProfile::new(),
            #[cfg(feature = "tp2")]
            tp: tp_handle,
            drv,
            cublaslt,
            cublaslt_ws,
            cublaslt_compute_ws,
            weight_backing,
            tok_embeddings,
            wide_residual_readout,
            final_norm,
            target_lm_head,
            lm_head_r4,
            draft_lm_head,
            blocks,
            mtp,
            main_kv_pools,
            main_idx_pools,
            mtp_kv_pool,
            mtp_idx_pool,
            max_pages_total,
            max_pages_per_slot,
            free_pages: Vec::new(),
            next_virgin_page: 0,
            page_refcounts: vec![0u32; max_pages_total],
            d_page_tables,
            gdp_ssm_slab,
            gdp_conv_slab,
            gdp_ssm_snaps,
            gdp_conv_snaps,
            gdp_replay_buf,
            gdp_a_logs,
            gdp_dt_biases,
            d_small_ints,
            slot_last_hidden,
            prefix_ssm_slab,
            prefix_conv_slab,
            prefix_last_hidden,
            prefix_index: PrefixIndex::new(max_prefix_ckpts, PAGE_TOKENS),
            decode_ws,
            compute_ws,
            host_staging,
            compute_staging,
            compute_done_event,
            async_prefill: None,
            hot_io,
            tuning,
            graph_decode_batch: HashMap::new(),
            graph_mtp: HashMap::new(),
            mtp_step_ms: DEFAULT_MTP_STEP_MS,
            mtp_step_ms_warmed: [false; MAX_MTP_DEPTH],
            green_pairs,
            active_ladder: Gb10GreenCtxLadder::FullGpu,
            tp_trace: std::env::var("PERENCE_TP_TRACE")
                .ok()
                .is_some_and(|v| !matches!(v.trim(), "" | "0" | "false" | "off" | "no")),
            trace_seq: AtomicU64::new(0),
            slots,
            mtp_total_proposed: 0,
            mtp_total_accepted_drafts: 0,
            mtp_total_steps: 0,
            prefix_cache_hits: 0,
            prefix_cached_tokens_total: 0,
            vis_rows_dev: 0,
            vis_rows_cap_bytes: 0,
            vis_offs_dev: 0,
            vis_offs_cap_bytes: 0,
        };
        let small_ints: [i32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        engine.htod_async_staged(
            engine.d_small_ints,
            bytemuck::cast_slice(&small_ints),
            engine.drv.main_stream,
        )?;
        engine.drv.sync_stream(engine.drv.main_stream)?;
        Ok(engine)
    }

    fn tp_allreduce_f32(&self, ptr: CuDevicePtr, numel: usize, stream: CuStream) -> Result<()> {
        if self.opts.tp_size <= 1 || numel == 0 {
            return Ok(());
        }
        tp_trace!(
            self,
            "ar_f32_begin ptr={} numel={} stream={} chunk_bytes={}",
            ptr,
            numel,
            stream as usize,
            self.tp_ar_chunk_bytes
        );
        let t0 = Instant::now();
        let res = self.tp_allreduce_f32_inner(ptr, numel, stream);
        match &res {
            Ok(()) => tp_trace!(self, "ar_f32_end numel={} stream={} ok", numel, stream as usize),
            Err(e) => tp_trace!(
                self,
                "ar_f32_end numel={} stream={} err={}",
                numel,
                stream as usize,
                e
            ),
        }
        TpProfile::record(&self.profile.ar_calls, &self.profile.ar_ns, t0.elapsed());
        self.profile
            .ar_bytes
            .fetch_add((numel * 4) as u64, Ordering::Relaxed);
        res
    }

    fn tp_allreduce_f32_inner(
        &self,
        ptr: CuDevicePtr,
        numel: usize,
        stream: CuStream,
    ) -> Result<()> {
        #[cfg(feature = "tp2")]
        {
            let handle = self
                .tp
                .as_ref()
                .context("TP allreduce requested without connected collective")?;
            let chunk_elems = (self.tp_ar_chunk_bytes / 4).max(1);
            for off in (0..numel).step_by(chunk_elems) {
                let n = (numel - off).min(chunk_elems);
                let p = ptr + (off * 4) as u64;
                tp_trace!(
                    self,
                    "ar_f32_chunk off={} n={} ptr={} stream={}",
                    off,
                    n,
                    p,
                    stream as usize
                );
                unsafe { handle.0.allreduce_sum_f32(p, n, stream) }
                    .map_err(|e| anyhow::anyhow!("TP allreduce f32 failed: {e}"))?;
            }
            Ok(())
        }
        #[cfg(not(feature = "tp2"))]
        {
            let _ = (ptr, numel, stream);
            bail!("TP allreduce requested but nemochonk-model was built without the `tp2` feature")
        }
    }

    fn tp_stats_summary(&self) -> Option<String> {
        #[cfg(feature = "tp2")]
        {
            self.tp.as_ref().map(|h| {
                let s = h.0.stats();
                format!(
                    "rdma_allreduces={} rdma_allgathers={} rdma_bytes={} rdma_max_enqueue_us={:.2} rdma_transport={}",
                    s.allreduces, s.allgathers, s.bytes, s.max_enqueue_us, s.transport
                )
            })
        }
        #[cfg(not(feature = "tp2"))]
        {
            None
        }
    }

    fn print_profile_summary(&self, reason: &str) {
        if !self.profile.enabled {
            return;
        }
        let stats = self.tp_stats_summary();
        self.profile
            .print_summary(reason, stats.as_deref());
    }

    fn maybe_profile_periodic(&self, reason: &str) {
        if !self.profile.enabled {
            return;
        }
        let stats = self.tp_stats_summary();
        self.profile
            .maybe_periodic(reason, stats.as_deref());
    }

    /// Elementwise FP32 -> BF16 conversion (one round-to-nearest-even step).
    fn cast_f32_to_bf16(
        &self,
        stream: CuStream,
        src: CuDevicePtr,
        dst: CuDevicePtr,
        elems: usize,
    ) -> Result<()> {
        if elems == 0 {
            return Ok(());
        }
        let mut s = src;
        let mut d = dst;
        let mut n = elems as i64;
        let t0 = Instant::now();
        let res = self.drv.launch(
            self.drv.func("nc_f32_to_bf16"),
            ((elems as u32).div_ceil(256).max(1), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [kp(&mut s), kp(&mut d), kp(&mut n)],
        );
        TpProfile::record(&self.profile.row_cast_calls, &self.profile.row_cast_ns, t0.elapsed());
        res
    }

    fn select_nvfp4_gemv_f32_ex(cols: i32, m: usize, has_k6144_f32: bool) -> (&'static str, u32, u32) {
        if cols == 6144 && has_k6144_f32 {
            let name = match m {
                1 => "nc_gemv_nvfp4_k6144_f32_b1",
                2 => "nc_gemv_nvfp4_k6144_f32_b2",
                3..=4 => "nc_gemv_nvfp4_k6144_f32_b4",
                5 => "nc_gemv_nvfp4_k6144_f32_b5",
                6 => "nc_gemv_nvfp4_k6144_f32_b6",
                _ => "nc_gemv_nvfp4_k6144_f32_b8",
            };
            return (name, 4, 128);
        }
        Self::select_nvfp4_gemv_f32(cols, m)
    }

    fn select_nvfp4_gemv_f32(cols: i32, m: usize) -> (&'static str, u32, u32) {
        let (family, rows_per_cta, threads): (&str, u32, u32) = match cols {
            768 => ("768", 32, 128),
            1536 => ("1536", 16, 128),
            2048 => ("2048", 8, 128),
            3072 => ("3072", 8, 128),
            4096 => ("4096", 4, 128),
            _ => ("any", 4, 128),
        };
        let bin = match m {
            1 => "b1",
            2 => "b2",
            3..=4 => "b4",
            5 => "b5",
            6 => "b6",
            _ => "b8",
        };
        let name = match (family, bin) {
            ("768", "b1") => "nc_gemv_nvfp4_k768_f32_b1",
            ("768", "b2") => "nc_gemv_nvfp4_k768_f32_b2",
            ("768", "b4") => "nc_gemv_nvfp4_k768_f32_b4",
            ("768", "b5") => "nc_gemv_nvfp4_k768_f32_b5",
            ("768", "b6") => "nc_gemv_nvfp4_k768_f32_b6",
            ("768", _) => "nc_gemv_nvfp4_k768_f32_b8",
            ("1536", "b1") => "nc_gemv_nvfp4_k1536_f32_b1",
            ("1536", "b2") => "nc_gemv_nvfp4_k1536_f32_b2",
            ("1536", "b4") => "nc_gemv_nvfp4_k1536_f32_b4",
            ("1536", "b5") => "nc_gemv_nvfp4_k1536_f32_b5",
            ("1536", "b6") => "nc_gemv_nvfp4_k1536_f32_b6",
            ("1536", _) => "nc_gemv_nvfp4_k1536_f32_b8",
            ("2048", "b1") => "nc_gemv_nvfp4_k2048_f32_b1",
            ("2048", "b2") => "nc_gemv_nvfp4_k2048_f32_b2",
            ("2048", "b4") => "nc_gemv_nvfp4_k2048_f32_b4",
            ("2048", "b5") => "nc_gemv_nvfp4_k2048_f32_b5",
            ("2048", "b6") => "nc_gemv_nvfp4_k2048_f32_b6",
            ("2048", _) => "nc_gemv_nvfp4_k2048_f32_b8",
            ("3072", "b1") => "nc_gemv_nvfp4_f32_b1",
            ("3072", "b2") => "nc_gemv_nvfp4_f32_b2",
            ("3072", "b4") => "nc_gemv_nvfp4_f32_b4",
            ("3072", "b5") => "nc_gemv_nvfp4_f32_b5",
            ("3072", "b6") => "nc_gemv_nvfp4_f32_b6",
            ("3072", _) => "nc_gemv_nvfp4_f32_b8",
            ("4096", "b1") => "nc_gemv_nvfp4_k4096_f32_b1",
            ("4096", "b2") => "nc_gemv_nvfp4_k4096_f32_b2",
            ("4096", "b4") => "nc_gemv_nvfp4_k4096_f32_b4",
            ("4096", "b5") => "nc_gemv_nvfp4_k4096_f32_b5",
            ("4096", "b6") => "nc_gemv_nvfp4_k4096_f32_b6",
            ("4096", _) => "nc_gemv_nvfp4_k4096_f32_b8",
            ("any", "b1") => "nc_gemv_nvfp4_f32_any_b1",
            ("any", "b2") => "nc_gemv_nvfp4_f32_any_b2",
            ("any", "b4") => "nc_gemv_nvfp4_f32_any_b4",
            ("any", "b5") => "nc_gemv_nvfp4_f32_any_b5",
            ("any", "b6") => "nc_gemv_nvfp4_f32_any_b6",
            _ => "nc_gemv_nvfp4_f32_any_b8",
        };
        (name, rows_per_cta, threads)
    }

    /// FP32-output NVFP4 projection: used by TP2 row-parallel projections so
    /// each rank's partial stays in FP32 through the cross-rank sum and is
    /// rounded to BF16 only once after reduction. Keeps the exact TP1 path
    /// (`dense_linear`) untouched for TP1.
    fn dense_linear_f32(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        w: &Nvfp4DenseW,
        x_bf16: CuDevicePtr,
        y_f32: CuDevicePtr,
        m: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if m < self.tuning.dense_cublas_min_m {
            let (kern, rows_per_cta, block_threads) =
                Self::select_nvfp4_gemv_f32_ex(w.cols, m, self.has_k6144_f32_gemv);
            let mut u8p = w.u8_ptr;
            let mut scp = w.sc_ptr;
            let mut ts = w.tensor_scale;
            let mut x = x_bf16;
            let mut y = y_f32;
            let mut n = w.rows;
            let mut k = w.cols;
            let mut m_i32 = m as i32;
            let t0 = Instant::now();
            let res = self.drv.launch(
                self.drv.func(kern),
                ((w.rows as u32).div_ceil(rows_per_cta), 1, 1),
                (block_threads, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut u8p),
                    kp(&mut scp),
                    kp(&mut ts),
                    kp(&mut x),
                    kp(&mut y),
                    kp(&mut n),
                    kp(&mut k),
                    kp(&mut m_i32),
                ],
            );
            TpProfile::record(&self.profile.row_gemv_calls, &self.profile.row_gemv_ns, t0.elapsed());
            res?;
            return Ok(());
        }
        let t_cublas = Instant::now();
        if let Some(ref lt) = self.cublaslt {
            if w.rows > 0
                && w.cols > 0
                && w.rows % 16 == 0
                && w.cols % 32 == 0
                && w.cols as usize <= self.geo.dense_ffn_hidden_dim.max(self.geo.dsa_wo_cols).max(HIDDEN_SIZE)
            {
                let m_pad = m.div_ceil(16) * 16;
                let mut x = x_bf16;
                let mut qu8 = ws.act_fp4_u8;
                let mut qsc = ws.act_fp4_sc;
                let mut ats = ACT_NVFP4_TS;
                let mut m_act_i32 = m as i32;
                let mut m_pad_i32 = m_pad as i32;
                let mut k_i32 = w.cols;
                let k_blocks = (w.cols as u32) / 16;
                let (q_fn, q_grid, q_block) = if self.tuning.use_quant_swz_v2 {
                    (
                        "nc_quantize_bf16_to_nvfp4_swz_v2",
                        (m_pad as u32, k_blocks.div_ceil(64), 1),
                        (64, 1, 1),
                    )
                } else {
                    (
                        "nc_quantize_bf16_to_nvfp4_swz",
                        (m_pad as u32, k_blocks.div_ceil(16), 1),
                        (256, 1, 1),
                    )
                };
                self.drv.launch(
                    self.drv.func(q_fn),
                    q_grid,
                    q_block,
                    0,
                    stream,
                    &mut [
                        kp(&mut x),
                        kp(&mut qu8),
                        kp(&mut qsc),
                        kp(&mut ats),
                        kp(&mut m_act_i32),
                        kp(&mut m_pad_i32),
                        kp(&mut k_i32),
                    ],
                )?;
                if lt.gemm_fp4(
                    stream,
                    &Fp4GemmSpec {
                        m: m_pad_i32,
                        n: w.rows,
                        k: w.cols,
                        w_u8: w.u8_ptr,
                        w_sc_swz: w.sc_swz_ptr,
                        x_u8: ws.act_fp4_u8,
                        x_sc_swz: ws.act_fp4_sc,
                        y_ptr: y_f32,
                        alpha: w.tensor_scale * ACT_NVFP4_TS,
                        out_f32: true,
                    },
                ) {
                    TpProfile::record(
                        &self.profile.row_cublas_calls,
                        &self.profile.row_cublas_ns,
                        t_cublas.elapsed(),
                    );
                    return Ok(());
                }
            }
            let t_deq = Instant::now();
            let rows = w.rows as usize;
            let cols = w.cols as usize;
            let deq_cap = self.geo.gdp_qkv_gate_dim.max(16_384) * HIDDEN_SIZE;
            if rows > 0 && cols > 0 && rows * cols <= deq_cap {
                let mut u8p = w.u8_ptr;
                let mut scp = w.sc_ptr;
                let mut ts = w.tensor_scale;
                let mut deq = ws.deq_w_bf16;
                let mut n = w.rows;
                let mut k = w.cols;
                let k_blocks = (w.cols as u32) / 16;
                self.drv.launch(
                    self.drv.func("nc_dequant_nvfp4_to_bf16"),
                    (w.rows as u32, k_blocks.div_ceil(16), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut u8p),
                        kp(&mut scp),
                        kp(&mut ts),
                        kp(&mut deq),
                        kp(&mut n),
                        kp(&mut k),
                    ],
                )?;
                if lt.gemm_bf16(
                    stream,
                    &Bf16GemmSpec {
                        m: m as i32,
                        n: w.rows,
                        k: w.cols,
                        out_ld: w.rows,
                        w_bf16: ws.deq_w_bf16,
                        x_bf16,
                        y_ptr: y_f32,
                        out_f32: true,
                    },
                ) {
                    TpProfile::record(
                        &self.profile.row_cublas_calls,
                        &self.profile.row_cublas_ns,
                        t_deq.elapsed(),
                    );
                    return Ok(());
                }
            }
        }
        bail!(
            "TP2 FP32 row-parallel projection requires cuBLASLt FP32-output support (rows={} cols={} m={m})",
            w.rows,
            w.cols
        );
    }

    #[cfg(feature = "tp2")]
    fn tp_allreduce_bf16(
        &self,
        ptr: CuDevicePtr,
        numel: usize,
        m: usize,
        stream: CuStream,
    ) -> Result<()> {
        if self.opts.tp_size <= 1 || numel == 0 {
            return Ok(());
        }
        let use_fp8 = use_fp8_wire_for(
            self.tuning.tp_prefill_fp8_ar,
            m,
            self.tuning.tp_prefill_fp8_ar_min_m,
        );
        let t0 = Instant::now();
        let res = self.tp_allreduce_bf16_inner(ptr, numel, use_fp8, stream);
        TpProfile::record(
            &self.profile.ar_bf16_calls,
            &self.profile.ar_bf16_ns,
            t0.elapsed(),
        );
        let wire_b = if use_fp8 {
            numel.div_ceil(32) * 34
        } else {
            numel * 2
        };
        self.profile
            .ar_bf16_bytes
            .fetch_add(wire_b as u64, Ordering::Relaxed);
        res
    }

    #[cfg(feature = "tp2")]
    fn tp_allreduce_bf16_inner(
        &self,
        ptr: CuDevicePtr,
        numel: usize,
        use_fp8: bool,
        stream: CuStream,
    ) -> Result<()> {
        let handle = self
            .tp
            .as_ref()
            .context("TP allreduce bf16 requested without connected collective")?;
        if use_fp8 {
            let chunk_elems = fp8_blk32_chunk_elems(self.tp_ar_chunk_bytes);
            for off in (0..numel).step_by(chunk_elems) {
                let n = (numel - off).min(chunk_elems);
                let p = ptr + (off * 2) as u64;
                unsafe { handle.0.allreduce_sum_bf16_wire_fp8_blk32(p, p, n, stream) }
                    .map_err(|e| anyhow::anyhow!("TP fp8_blk32 bf16 allreduce failed: {e}"))?;
            }
            return Ok(());
        }
        let chunk_elems = (self.tp_ar_chunk_bytes / 2).max(1);
        for off in (0..numel).step_by(chunk_elems) {
            let n = (numel - off).min(chunk_elems);
            let p = ptr + (off * 2) as u64;
            unsafe { handle.0.allreduce_sum_bf16(p, n, stream) }
                .map_err(|e| anyhow::anyhow!("TP allreduce bf16 failed: {e}"))?;
        }
        Ok(())
    }

    fn tp_allgather_lm_u64(
        &self,
        stream: CuStream,
        dst: CuDevicePtr,
        src: CuDevicePtr,
        numel_u64: usize,
    ) -> Result<()> {
        if self.opts.tp_size <= 1 || numel_u64 == 0 {
            return Ok(());
        }
        #[cfg(feature = "tp2")]
        {
            let handle = self
                .tp
                .as_ref()
                .context("TP LM-head allgather requested without connected collective")?;
            let bytes = numel_u64
                .checked_mul(8)
                .context("TP LM-head allgather byte overflow")?;
            if bytes <= 1024 {
                unsafe { handle.0.allgather_inline_bytes(dst, src, bytes, stream) }
                    .map_err(|e| anyhow::anyhow!("TP allgather_inline_bytes failed: {e}"))?;
            } else {
                unsafe { handle.0.allgather_bf16(dst, src, bytes / 2, stream) }
                    .map_err(|e| anyhow::anyhow!("TP allgather_bf16 failed: {e}"))?;
            }
            Ok(())
        }
        #[cfg(not(feature = "tp2"))]
        {
            let _ = (stream, dst, src, numel_u64);
            bail!("TP LM-head allgather requested without `tp2` feature")
        }
    }

    fn reduce_lm_head_argmax_tp2(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        parts: (CuDevicePtr, CuDevicePtr),
        out_ids: CuDevicePtr,
        m: usize,
        num_parts: usize,
    ) -> Result<()> {
        let (mut p_v, mut p_i) = parts;
        let mut local_p = ws.tp_lm_local_pairs;
        let mut m_i32 = m as i32;
        let mut np_i32 = num_parts as i32;
        let mut stripe_i32 = self.lm_head_stripe_rows as i32;
        let mut rank_i32 = self.opts.tp_rank as i32;
        let mut tp_i32 = self.opts.tp_size as i32;
        self.drv.launch(
            self.drv.func("nc_lm_head_pack_argmax_pair"),
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut p_v),
                kp(&mut p_i),
                kp(&mut local_p),
                kp(&mut m_i32),
                kp(&mut np_i32),
                kp(&mut stripe_i32),
                kp(&mut rank_i32),
                kp(&mut tp_i32),
            ],
        )?;
        self.tp_allgather_lm_u64(stream, ws.tp_lm_gathered_pairs, ws.tp_lm_local_pairs, m)?;
        let mut g_p = ws.tp_lm_gathered_pairs;
        let mut aptr = out_ids;
        self.drv.launch(
            self.drv.func("nc_lm_head_reduce_argmax_tp2"),
            ((m as u32).div_ceil(256).max(1), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [kp(&mut g_p), kp(&mut aptr), kp(&mut m_i32), kp(&mut tp_i32)],
        )
    }

    fn reduce_lm_head_topk_tp2(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        cv: CuDevicePtr,
        ci: CuDevicePtr,
        m: usize,
        num_parts: usize,
    ) -> Result<()> {
        let mut c_v = cv;
        let mut c_i = ci;
        let mut local_p = ws.tp_lm_local_pairs;
        let mut m_i32 = m as i32;
        let mut np_i32 = num_parts as i32;
        let mut stripe_i32 = self.lm_head_stripe_rows as i32;
        let mut rank_i32 = self.opts.tp_rank as i32;
        let mut tp_i32 = self.opts.tp_size as i32;
        self.drv.launch(
            self.drv.func("nc_sample_pack_top256_pairs_tp2"),
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut c_v),
                kp(&mut c_i),
                kp(&mut local_p),
                kp(&mut m_i32),
                kp(&mut np_i32),
                kp(&mut stripe_i32),
                kp(&mut rank_i32),
                kp(&mut tp_i32),
            ],
        )?;
        self.tp_allgather_lm_u64(
            stream,
            ws.tp_lm_gathered_pairs,
            ws.tp_lm_local_pairs,
            m * 256,
        )?;
        let mut g_p = ws.tp_lm_gathered_pairs;
        self.drv.launch(
            self.drv.func("nc_sample_merge_top256_pairs_tp2"),
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut g_p),
                kp(&mut c_v),
                kp(&mut c_i),
                kp(&mut m_i32),
                kp(&mut tp_i32),
            ],
        )
    }

    fn read_full_logits_rows(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        local_logits: CuDevicePtr,
        rows: usize,
    ) -> Result<Vec<f32>> {
        if !self.sharded_lm_head {
            let mut out = vec![0.0f32; rows * VOCAB_SIZE];
            self.drv
                .dtoh_async(bytemuck::cast_slice_mut(&mut out), local_logits, stream)?;
            self.drv.sync_stream(stream)?;
            return Ok(out);
        }
        #[cfg(feature = "tp2")]
        {
            let handle = self
                .tp
                .as_ref()
                .context("TP full-logit gather requested without connected collective")?;
            let tp = self.opts.tp_size as usize;
            let lv = self.local_vocab;
            let mut out = vec![0.0f32; rows * VOCAB_SIZE];
            let mut gathered = vec![0.0f32; lv * tp];
            let chunk_f32 = (self.tp_ar_chunk_bytes / 4).max(1);
            for r in 0..rows {
                let row_ptr = local_logits + (r * lv * 4) as u64;
                for off in (0..lv).step_by(chunk_f32) {
                    let n = (lv - off).min(chunk_f32);
                    let src = row_ptr + (off * 4) as u64;
                    unsafe { handle.0.allgather_bf16(ws.tp_lm_logits_gather, src, n * 2, stream) }
                        .map_err(|e| anyhow::anyhow!("TP logit allgather failed: {e}"))?;
                    for rank in 0..tp {
                        self.drv.dtoh_async(
                            bytemuck::cast_slice_mut(
                                &mut gathered[rank * lv + off..rank * lv + off + n],
                            ),
                            ws.tp_lm_logits_gather + (rank * n * 4) as u64,
                            stream,
                        )?;
                    }
                    self.drv.sync_stream(stream)?;
                }
                let row_out = &mut out[r * VOCAB_SIZE..(r + 1) * VOCAB_SIZE];
                for rank in 0..tp {
                    let src_slice = &gathered[rank * lv..(rank + 1) * lv];
                    for (local_idx, &val) in src_slice.iter().enumerate() {
                        let global_idx = local_to_global_vocab_idx(
                            local_idx,
                            lv,
                            rank as u32,
                            self.opts.tp_size,
                            self.lm_head_stripe_rows,
                        );
                        row_out[global_idx] = val;
                    }
                }
            }
            Ok(out)
        }
        #[cfg(not(feature = "tp2"))]
        {
            let _ = (ws, stream, local_logits, rows);
            bail!("TP full-logit gather requested without `tp2` feature")
        }
    }

    /// Row-parallel projection (col-sharded K dimension): partial output is
    /// computed in FP32, summed across ranks in FP32, then converted once to
    /// BF16 (or directly in BF16 via fast r4/r8 GEMVs when `PERENCE_TP_ROW_BF16_AR=1`).
    /// Falls back to the unchanged TP1 `dense_linear` path for TP1.
    fn dense_linear_row_parallel(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        w: &Nvfp4DenseW,
        x_bf16: CuDevicePtr,
        y_bf16: CuDevicePtr,
        m: usize,
    ) -> Result<()> {
        if self.opts.tp_size <= 1 && !self.tuning.debug_force_f32_row {
            return self.dense_linear(ws, stream, w, x_bf16, y_bf16, m);
        }
        #[cfg(feature = "tp2")]
        if self.opts.tp_size > 1 && self.tuning.tp_row_bf16_ar && !self.tuning.debug_force_f32_row {
            self.dense_linear(ws, stream, w, x_bf16, y_bf16, m)?;
            let out_elems = m * (w.rows as usize);
            return self.tp_allreduce_bf16(y_bf16, out_elems, m, stream);
        }
        self.dense_linear_f32(ws, stream, w, x_bf16, ws.row_f32, m)?;
        let out_elems = m * (w.rows as usize);
        if self.opts.tp_size > 1 {
            #[cfg(feature = "tp2")]
            if use_fp8_wire_for(
                self.tuning.tp_prefill_fp8_ar,
                m,
                self.tuning.tp_prefill_fp8_ar_min_m,
            ) {
                let handle = self
                    .tp
                    .as_ref()
                    .context("TP FP8 allreduce requested without connected collective")?;
                let chunk_elems = fp8_blk32_chunk_elems(self.tp_ar_chunk_bytes);
                let t0 = Instant::now();
                for off in (0..out_elems).step_by(chunk_elems) {
                    let n = (out_elems - off).min(chunk_elems);
                    let dst = y_bf16 + (off * 2) as u64;
                    let src = ws.row_f32 + (off * 4) as u64;
                    unsafe { handle.0.allreduce_sum_f32_to_bf16_wire_fp8_blk32(dst, src, n, stream) }
                        .map_err(|e| anyhow::anyhow!("TP fused f32->bf16 fp8_blk32 allreduce failed: {e}"))?;
                }
                TpProfile::record(
                    &self.profile.ar_fused_calls,
                    &self.profile.ar_fused_ns,
                    t0.elapsed(),
                );
                self.profile
                    .ar_fused_bytes
                    .fetch_add((out_elems.div_ceil(32) * 34) as u64, Ordering::Relaxed);
                return Ok(());
            }
            #[cfg(feature = "tp2")]
            if self.tuning.tp_use_fused_ar {
                let handle = self
                    .tp
                    .as_ref()
                    .context("TP allreduce requested without connected collective")?;
                let chunk_elems = (self.tp_ar_chunk_bytes
                    / if self.tuning.tp_row_wire_bf16 { 2 } else { 4 })
                .max(1);
                let t0 = Instant::now();
                for off in (0..out_elems).step_by(chunk_elems) {
                    let n = (out_elems - off).min(chunk_elems);
                    let dst = y_bf16 + (off * 2) as u64;
                    let src = ws.row_f32 + (off * 4) as u64;
                    if self.tuning.tp_row_wire_bf16 {
                        unsafe {
                            handle
                                .0
                                .allreduce_sum_f32_to_bf16_wire_bf16(dst, src, n, stream)
                        }
                        .map_err(|e| {
                            anyhow::anyhow!("TP fused allreduce f32->bf16(wire_bf16) failed: {e}")
                        })?;
                    } else {
                        unsafe { handle.0.allreduce_sum_f32_to_bf16(dst, src, n, stream) }
                            .map_err(|e| anyhow::anyhow!("TP fused allreduce f32->bf16 failed: {e}"))?;
                    }
                }
                TpProfile::record(
                    &self.profile.ar_fused_calls,
                    &self.profile.ar_fused_ns,
                    t0.elapsed(),
                );
                let bpe = if self.tuning.tp_row_wire_bf16 { 2 } else { 4 };
                self.profile
                    .ar_fused_bytes
                    .fetch_add((out_elems * bpe) as u64, Ordering::Relaxed);
                return Ok(());
            }
            self.tp_allreduce_f32(ws.row_f32, out_elems, stream)?;
            return self.cast_f32_to_bf16(stream, ws.row_f32, y_bf16, out_elems);
        }
        self.cast_f32_to_bf16(stream, ws.row_f32, y_bf16, out_elems)
    }

    /// Row-strided BF16 all-gather used by replicated GDP/DSA `wo`: each rank
    /// supplies `[rows, local_cols]` BF16, and `dst` receives `[rows,
    /// tp*local_cols]` with per-row `[rank0 local | rank1 local]` columns.
    /// Rows are chunked so each ring payload stays within `tp_ar_chunk_bytes`.
    fn tp_allgather_bf16_rows(
        &self,
        stream: CuStream,
        dst_bf16: CuDevicePtr,
        src_bf16: CuDevicePtr,
        rows: usize,
        local_cols: usize,
        site: &str,
    ) -> Result<()> {
        if rows == 0 || local_cols == 0 {
            return Ok(());
        }
        let full_cols = local_cols
            .checked_mul(self.geo.tp_size as usize)
            .context("TP allgather full_cols overflow")?;
        tp_trace!(
            self,
            "wo_ag_begin site={} rows={} local_cols={} full_cols={} dst={} src={} stream={}",
            site,
            rows,
            local_cols,
            full_cols,
            dst_bf16,
            src_bf16,
            stream as usize
        );
        let t0 = Instant::now();
        let res = self.tp_allgather_bf16_rows_inner(
            stream,
            dst_bf16,
            src_bf16,
            rows,
            local_cols,
            full_cols,
        );
        match &res {
            Ok(()) => tp_trace!(
                self,
                "wo_ag_end site={} rows={} local_cols={} stream={} ok",
                site,
                rows,
                local_cols,
                stream as usize
            ),
            Err(e) => tp_trace!(
                self,
                "wo_ag_end site={} rows={} local_cols={} stream={} err={}",
                site,
                rows,
                local_cols,
                stream as usize,
                e
            ),
        }
        TpProfile::record(
            &self.profile.wo_ag_calls,
            &self.profile.wo_ag_ns,
            t0.elapsed(),
        );
        self.profile
            .wo_ag_bytes
            .fetch_add((rows * local_cols * 2) as u64, Ordering::Relaxed);
        res
    }

    fn tp_allgather_bf16_rows_inner(
        &self,
        stream: CuStream,
        dst_bf16: CuDevicePtr,
        src_bf16: CuDevicePtr,
        rows: usize,
        local_cols: usize,
        full_cols: usize,
    ) -> Result<()> {
        #[cfg(feature = "tp2")]
        {
            if self.opts.tp_size <= 1 {
                return Ok(());
            }
            let handle = self
                .tp
                .as_ref()
                .context("TP allgather rows requested without connected collective")?;
            let row_bytes = local_cols * 2;
            let chunk_rows = tp_allgather_max_rows(self.tp_ar_chunk_bytes, local_cols);
            let full_row_bytes = full_cols * 2;
            let mut r0 = 0usize;
            let mut chunk_idx = 0usize;
            while r0 < rows {
                let n = (rows - r0).min(chunk_rows);
                let src = src_bf16 + (r0 * row_bytes) as u64;
                let dst = dst_bf16 + (r0 * full_row_bytes) as u64;
                tp_trace!(
                    self,
                    "wo_ag_chunk rows={} idx={} r0={} n={} local_cols={} dst={} src={} stream={}",
                    rows,
                    chunk_idx,
                    r0,
                    n,
                    local_cols,
                    dst,
                    src,
                    stream as usize
                );
                unsafe { handle.0.allgather_bf16_rows(dst, src, n, local_cols, stream) }
                    .map_err(|e| anyhow::anyhow!("TP allgather rows failed: {e}"))?;
                chunk_idx += 1;
                r0 += n;
            }
            Ok(())
        }
        #[cfg(not(feature = "tp2"))]
        {
            let _ = (stream, dst_bf16, src_bf16, rows, local_cols, full_cols);
            bail!(
                "TP allgather rows requested but nemochonk-model was built without the `tp2` feature"
            )
        }
    }

    fn debug_dump_ptr(
        &self,
        stream: CuStream,
        ptr: CuDevicePtr,
        bytes: usize,
        tag: &str,
    ) {
        let Ok(base) = std::env::var("PERENCE_DEBUG_DUMP_PATH") else {
            return;
        };
        if bytes == 0 {
            return;
        }
        let mut host = vec![0u8; bytes];
        if self
            .drv
            .dtoh_async(bytemuck::cast_slice_mut(&mut host), ptr, stream)
            .is_err()
        {
            return;
        }
        if self.drv.sync_stream(stream).is_err() {
            return;
        }
        let path = format!("{base}.{tag}");
        let _ = std::fs::write(path, &host);
    }

    fn debug_dump_enabled(&self, m: usize) -> bool {
        m == 23 && std::env::var_os("PERENCE_DEBUG_DUMP_PATH").is_some()
    }

    pub fn tp_size(&self) -> u32 {
        self.opts.tp_size
    }

    pub fn tp_rank(&self) -> u32 {
        self.opts.tp_rank
    }

    pub fn tp_ar_chunk_bytes(&self) -> usize {
        self.tp_ar_chunk_bytes
    }

    pub fn replicated_groups(&self) -> (bool, bool) {
        (self.replicated_dense, self.replicated_shared)
    }

    pub fn replicated_wo_groups(&self) -> (bool, bool) {
        (self.replicated_gdp_wo, self.replicated_dsa_wo)
    }

    fn htod_async_staged(&self, dst: CuDevicePtr, src: &[u8], stream: CuStream) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let is_compute = self.green_pairs.values().any(|p| p.compute_stream == stream);
        let staging = if is_compute {
            &self.compute_staging
        } else {
            &self.host_staging
        };
        let mut guard = staging
            .inner
            .lock()
            .map_err(|_| anyhow::anyhow!("pinned staging mutex poisoned"))?;
        if src.len() > guard.cap {
            let chunk_cap = guard.cap.max(1);
            let mut offset = 0usize;
            while offset < src.len() {
                let n = (src.len() - offset).min(chunk_cap);
                self.drv.sync_stream(stream)?;
                if !guard.ptr.is_null() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr().add(offset), guard.ptr, n);
                        let staged = std::slice::from_raw_parts(guard.ptr, n);
                        self.drv.htod_async(dst + offset as u64, staged, stream)?;
                    }
                } else {
                    guard.fallback[..n].copy_from_slice(&src[offset..offset + n]);
                    self.drv
                        .htod_async(dst + offset as u64, &guard.fallback[..n], stream)?;
                }
                offset += n;
            }
            self.drv.sync_stream(stream)?;
            guard.cursor = 0;
            return Ok(());
        }
        let aligned = src.len().div_ceil(HOST_STAGING_ALIGN) * HOST_STAGING_ALIGN;
        if guard.cursor + aligned > guard.cap {
            self.drv.sync_stream(stream)?;
            guard.cursor = 0;
        }
        let start = guard.cursor;
        guard.cursor += aligned;
        if !guard.ptr.is_null() {
            unsafe {
                let dst_host = guard.ptr.add(start);
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst_host, src.len());
                let staged = std::slice::from_raw_parts(dst_host, src.len());
                self.drv.htod_async(dst, staged, stream)
            }
        } else {
            let end = start + src.len();
            guard.fallback[start..end].copy_from_slice(src);
            self.drv.htod_async(dst, &guard.fallback[start..end], stream)
        }
    }

    pub fn active_kv_bytes(&self) -> usize {
        let pages_in_use = (self.next_virgin_page as usize).saturating_sub(self.free_pages.len());
        let bytes_per_tok = self
            .config
            .kv_and_indexer_bytes_per_token(self.opts.main_kv_dtype, self.mtp.is_some());
        pages_in_use * PAGE_TOKENS * bytes_per_tok
    }

    pub fn alloc_slot(&mut self) -> Result<usize> {
        let idx = self
            .slots
            .iter()
            .position(|s| !s.active)
            .context("all concurrent slots busy")?;
        tp_trace!(self, "alloc_slot slot={}", idx);
        self.slots[idx].active = true;
        self.slots[idx].seq_len = 0;
        self.slots[idx].mtp_kv_len = 0;
        self.slots[idx].pages.clear();
        self.slots[idx].mtp_ema_k0 = 0.75;
        self.slots[idx].mtp_ema_k1 = 0.50;
        self.slots[idx].cached_prefix_tokens = 0;
        self.slots[idx].mtp_tracker = MtpDepthTracker::default();
        self.zero_slot_gdp_state(idx, self.drv.main_stream)?;
        Ok(idx)
    }

    pub fn prefix_state_digest(&self) -> u64 {
        let idx_digest = self.prefix_index.state_digest_with(|m| m as u64);
        compute_prefix_state_digest(
            self.next_virgin_page,
            &self.free_pages,
            &self.page_refcounts,
            idx_digest,
        )
    }

    pub fn restore_cached_prefix(&mut self, slot: usize, prompt_tokens: &[u32]) -> Result<usize> {
        tp_trace!(
            self,
            "restore_begin slot={} prompt_len={}",
            slot,
            prompt_tokens.len()
        );
        if slot >= self.slots.len() || !self.slots[slot].active {
            bail!("restore_cached_prefix called on inactive slot {slot}");
        }
        let Some(matched) = self.prefix_index.find_longest_match(prompt_tokens) else {
            tp_trace!(self, "restore_miss slot={}", slot);
            return Ok(0);
        };
        let mut pages = matched.pages;
        let ckpt_slot = matched.meta;
        let prefix_len = matched.prefix_len;

        let shared_count = if matched.has_partial_tail {
            pages.len().saturating_sub(1)
        } else {
            pages.len()
        };
        let private_tail = if matched.has_partial_tail
            && let Some(&src_tail) = pages.last()
        {
            Some(self.copy_partial_tail_page(src_tail, self.drv.main_stream)?)
        } else {
            None
        };
        let dst_pt = self.d_page_tables + (slot * self.max_pages_per_slot * 4) as u64;
        if let Some(tail) = private_tail
            && let Some(last) = pages.last_mut()
        {
            *last = tail;
        }
        self.htod_async_staged(dst_pt, bytemuck::cast_slice(&pages), self.drv.main_stream)?;

        for &p in &pages[..shared_count] {
            let pu = p as usize;
            let next = self.page_refcounts[pu]
                .checked_add(1)
                .context("KV page refcount overflow on prefix restore")?;
            self.page_refcounts[pu] = next;
        }
        self.slots[slot].pages = pages;
        self.slots[slot].seq_len = prefix_len;
        self.slots[slot].cached_prefix_tokens = prefix_len;

        let ssm_slot_bytes = ssm_slot_bytes_for(&self.geo, self.tuning.gdp_state_bf16);
        let gdp_conv_slot_bytes = gdp_conv_slot_bytes_for(&self.geo);
        self.drv.dtod_async(
            self.gdp_ssm_slab + (slot * ssm_slot_bytes) as u64,
            self.prefix_ssm_slab + (ckpt_slot * ssm_slot_bytes) as u64,
            ssm_slot_bytes,
            self.drv.main_stream,
        )?;
        self.drv.dtod_async(
            self.gdp_conv_slab + (slot * gdp_conv_slot_bytes) as u64,
            self.prefix_conv_slab + (ckpt_slot * gdp_conv_slot_bytes) as u64,
            gdp_conv_slot_bytes,
            self.drv.main_stream,
        )?;
        self.drv.dtod_async(
            self.slot_last_hidden + (slot * HIDDEN_SIZE * 2) as u64,
            self.prefix_last_hidden + (ckpt_slot * HIDDEN_SIZE * 2) as u64,
            HIDDEN_SIZE * 2,
            self.drv.main_stream,
        )?;
        self.slots[slot].mtp_kv_len = prefix_len;
        self.prefix_cache_hits += 1;
        self.prefix_cached_tokens_total += prefix_len as u64;
        tp_trace!(
            self,
            "restore_done slot={} prefix_len={} ckpt_slot={}",
            slot,
            prefix_len,
            ckpt_slot
        );
        Ok(prefix_len)
    }

    pub fn save_prefix_checkpoint(
        &mut self,
        slot: usize,
        prompt_tokens: &[u32],
        stream: CuStream,
    ) -> Result<()> {
        let active = slot < self.slots.len() && self.slots[slot].active;
        let seq_len = if active { self.slots[slot].seq_len } else { 0 };
        let pages_len = if active { self.slots[slot].pages.len() } else { 0 };
        if !can_save_prefix_slot(active, slot, seq_len, PAGE_TOKENS, pages_len) {
            return Ok(());
        }
        let num_pages = seq_len.div_ceil(PAGE_TOKENS);
        let pages = self.slots[slot].pages[..num_pages].to_vec();
        let Some((victim, evicted)) = self
            .prefix_index
            .save(seq_len, prompt_tokens, pages.clone(), |v| v)
        else {
            return Ok(());
        };
        for &p in &pages {
            let pu = p as usize;
            let next = self.page_refcounts[pu]
                .checked_add(1)
                .context("KV page refcount overflow on prefix save")?;
            self.page_refcounts[pu] = next;
        }
        if let Some(old) = evicted {
            for p in old.pages {
                let pu = p as usize;
                if self.page_refcounts[pu] > 0 {
                    self.page_refcounts[pu] -= 1;
                    if self.page_refcounts[pu] == 0 {
                        self.free_pages.push(p);
                    }
                }
            }
        }
        let ssm_slot_bytes = ssm_slot_bytes_for(&self.geo, self.tuning.gdp_state_bf16);
        let gdp_conv_slot_bytes = gdp_conv_slot_bytes_for(&self.geo);
        self.drv.dtod_async(
            self.prefix_ssm_slab + (victim * ssm_slot_bytes) as u64,
            self.gdp_ssm_slab + (slot * ssm_slot_bytes) as u64,
            ssm_slot_bytes,
            stream,
        )?;
        self.drv.dtod_async(
            self.prefix_conv_slab + (victim * gdp_conv_slot_bytes) as u64,
            self.gdp_conv_slab + (slot * gdp_conv_slot_bytes) as u64,
            gdp_conv_slot_bytes,
            stream,
        )?;
        self.drv.dtod_async(
            self.prefix_last_hidden + (victim * HIDDEN_SIZE * 2) as u64,
            self.slot_last_hidden + (slot * HIDDEN_SIZE * 2) as u64,
            HIDDEN_SIZE * 2,
            stream,
        )?;
        Ok(())
    }

    pub fn cublaslt_fp4_stats(&self) -> (u64, u64) {
        if let Some(ref lt) = self.cublaslt {
            (
                lt.fp4_ok.load(std::sync::atomic::Ordering::Relaxed),
                lt.fp4_fail.load(std::sync::atomic::Ordering::Relaxed),
            )
        } else {
            (0, 0)
        }
    }

    pub fn choose_mtp_depth(&self, slot: usize) -> usize {
        let base_cap = self
            .tuning
            .mtp_max_depth_override
            .unwrap_or(self.opts.mtp_depth);
        choose_mtp_depth_for_profile(
            base_cap,
            self.opts.mtp_adaptive,
            &self.slots[slot].mtp_tracker,
            self.mtp_step_ms,
            self.opts.tp_size <= 1,
        )
    }

    pub fn free_slot(&mut self, slot: usize) {
        tp_trace!(
            self,
            "free_slot slot={} active={}",
            slot,
            slot < self.slots.len() && self.slots[slot].active
        );
        if slot >= self.slots.len() || !self.slots[slot].active {
            return;
        }
        self.slots[slot].active = false;
        self.slots[slot].seq_len = 0;
        self.slots[slot].mtp_kv_len = 0;
        let pages = std::mem::take(&mut self.slots[slot].pages);
        for p in pages {
            let pu = p as usize;
            if self.page_refcounts[pu] > 0 {
                self.page_refcounts[pu] -= 1;
                if self.page_refcounts[pu] == 0 {
                    self.free_pages.push(p);
                }
            }
        }
    }

    fn zero_slot_gdp_state(&self, slot: usize, stream: CuStream) -> Result<()> {
        let ssm_slot_bytes = ssm_slot_bytes_for(&self.geo, self.tuning.gdp_state_bf16);
        let gdp_conv_slot_bytes = gdp_conv_slot_bytes_for(&self.geo);
        self.drv.memset_async(
            self.gdp_ssm_slab + (slot * ssm_slot_bytes) as u64,
            0,
            ssm_slot_bytes,
            stream,
        )?;
        self.drv.memset_async(
            self.gdp_conv_slab + (slot * gdp_conv_slot_bytes) as u64,
            0,
            gdp_conv_slot_bytes,
            stream,
        )
    }

    fn alloc_fresh_page(&mut self) -> Result<i32> {
        let pid = if let Some(p) = self.free_pages.pop() {
            p
        } else {
            let p = self.next_virgin_page;
            if (p as usize) >= self.max_pages_total {
                bail!("KV page pool exhausted ({} pages)", self.max_pages_total);
            }
            self.next_virgin_page += 1;
            let target_pages = (self.next_virgin_page as usize).div_ceil(256) * 256;
            let kv_row_b = match self.opts.main_kv_dtype {
                KvCacheDType::Fp8E4M3 => KV_FP8_ROW_BYTES,
                KvCacheDType::Bf16 => KV_BF16_ROW_BYTES,
            };
            for slab in &mut self.main_kv_pools {
                self.drv
                    .vmm_ensure_mapped(slab, target_pages * PAGE_TOKENS * kv_row_b)?;
            }
            for slab in &mut self.main_idx_pools {
                self.drv
                    .vmm_ensure_mapped(slab, target_pages * PAGE_TOKENS * IDX_FP8_ROW_BYTES)?;
            }
            if let Some(ref mut slab) = self.mtp_kv_pool {
                self.drv
                    .vmm_ensure_mapped(slab, target_pages * PAGE_TOKENS * KV_BF16_ROW_BYTES)?;
            }
            if let Some(ref mut slab) = self.mtp_idx_pool {
                self.drv
                    .vmm_ensure_mapped(slab, target_pages * PAGE_TOKENS * IDX_FP8_ROW_BYTES)?;
            }
            p
        };
        self.page_refcounts[pid as usize] = 1;
        Ok(pid)
    }

    fn copy_partial_tail_page(&mut self, src_page: i32, stream: CuStream) -> Result<i32> {
        let dst_page = self.alloc_fresh_page()?;
        let kv_page_bytes = PAGE_TOKENS
            * match self.opts.main_kv_dtype {
                KvCacheDType::Fp8E4M3 => KV_FP8_ROW_BYTES,
                KvCacheDType::Bf16 => KV_BF16_ROW_BYTES,
            };
        let idx_page_bytes = PAGE_TOKENS * IDX_FP8_ROW_BYTES;
        let mtp_kv_page_bytes = PAGE_TOKENS * KV_BF16_ROW_BYTES;
        let src_u = src_page as usize;
        let dst_u = dst_page as usize;
        for slab in &self.main_kv_pools {
            self.drv.dtod_async(
                slab.base_ptr + (dst_u * kv_page_bytes) as u64,
                slab.base_ptr + (src_u * kv_page_bytes) as u64,
                kv_page_bytes,
                stream,
            )?;
        }
        for slab in &self.main_idx_pools {
            self.drv.dtod_async(
                slab.base_ptr + (dst_u * idx_page_bytes) as u64,
                slab.base_ptr + (src_u * idx_page_bytes) as u64,
                idx_page_bytes,
                stream,
            )?;
        }
        if let Some(ref slab) = self.mtp_kv_pool {
            self.drv.dtod_async(
                slab.base_ptr + (dst_u * mtp_kv_page_bytes) as u64,
                slab.base_ptr + (src_u * mtp_kv_page_bytes) as u64,
                mtp_kv_page_bytes,
                stream,
            )?;
        }
        if let Some(ref slab) = self.mtp_idx_pool {
            self.drv.dtod_async(
                slab.base_ptr + (dst_u * idx_page_bytes) as u64,
                slab.base_ptr + (src_u * idx_page_bytes) as u64,
                idx_page_bytes,
                stream,
            )?;
        }
        Ok(dst_page)
    }

    fn ensure_slot_pages(&mut self, slot: usize, target_tokens: usize, stream: CuStream) -> Result<()> {
        let needed_pages = target_tokens.div_ceil(PAGE_TOKENS);
        if needed_pages > self.max_pages_per_slot {
            bail!(
                "sequence length {target_tokens} exceeds max_seq_len {}",
                self.opts.max_seq_len
            );
        }
        let cur_pages = self.slots[slot].pages.len();
        if needed_pages <= cur_pages {
            return Ok(());
        }
        let mut newly_added = Vec::with_capacity(needed_pages - cur_pages);
        for _ in cur_pages..needed_pages {
            newly_added.push(self.alloc_fresh_page()?);
        }
        self.slots[slot].pages.extend_from_slice(&newly_added);
        let dst = self.d_page_tables + ((slot * self.max_pages_per_slot + cur_pages) * 4) as u64;
        self.htod_async_staged(dst, bytemuck::cast_slice(&newly_added), stream)?;
        Ok(())
    }

    pub fn select_streams(&mut self, ladder: Gb10GreenCtxLadder) -> (CuStream, CuStream) {
        if self.opts.tp_size > 1 {
            // TP collectives are tracked per CUDA stream (rdma has 2 ring groups),
            // while the scheduler can touch main/compute/decode streams; keep
            // every TP2 operation on the single main stream to stay within one
            // collective ring group (avoids TooManyStreams on concurrent
            // prefill+decode and keeps graph capture single-stream).
            self.active_ladder = Gb10GreenCtxLadder::FullGpu;
            let s = self.drv.main_stream;
            tp_trace!(
                self,
                "select_streams req={} tp={} -> tp2_main stream={} active=FullGpu",
                ladder.label(),
                self.opts.tp_size,
                s as usize
            );
            if self.opts.l2_arena_bytes > 0 {
                self.drv
                    .set_stream_l2_persist(s, self.gdp_ssm_slab, self.opts.l2_arena_bytes);
            } else {
                self.drv.set_stream_l2_persist(s, 0, 0);
            }
            return (s, s);
        }
        self.active_ladder = ladder;
        if ladder.is_split()
            && let Some(pair) = self.green_pairs.get(ladder.label())
        {
            self.drv.set_stream_l2_persist(pair.decode_stream, 0, 0);
            tp_trace!(
                self,
                "select_streams req={} tp={} -> split streams={}/{} active={}",
                ladder.label(),
                self.opts.tp_size,
                pair.compute_stream as usize,
                pair.decode_stream as usize,
                self.active_ladder.label()
            );
            return (pair.compute_stream, pair.decode_stream);
        }
        let s = self.drv.main_stream;
        if ladder == Gb10GreenCtxLadder::FullGpu && self.opts.l2_arena_bytes > 0 {
            self.drv
                .set_stream_l2_persist(s, self.gdp_ssm_slab, self.opts.l2_arena_bytes);
        } else {
            self.drv.set_stream_l2_persist(s, 0, 0);
        }
        tp_trace!(
            self,
            "select_streams req={} tp={} -> main stream={} active={}",
            ladder.label(),
            self.opts.tp_size,
            s as usize,
            self.active_ladder.label()
        );
        (s, s)
    }

    pub fn bind_current_thread(&self) -> Result<()> {
        self.drv.make_current()
    }

    pub fn step_mixed_prefill_and_decode(
        &mut self,
        ladder: Gb10GreenCtxLadder,
        prefill_slot: usize,
        prefill_tokens: &[u32],
        prefill_is_final: bool,
        decode_slot_tokens: &[(usize, u32)],
    ) -> Result<MixedStepLogits> {
        let (compute_stream, decode_stream) = self.select_streams(ladder);

        let p_start = self.slots[prefill_slot].seq_len;
        let pm = prefill_tokens.len();
        self.ensure_slot_pages(prefill_slot, p_start + pm, compute_stream)?;

        let db = decode_slot_tokens.len();
        let mut d_tok_i32 = Vec::with_capacity(db);
        let mut d_slot_i32 = Vec::with_capacity(db);
        let mut d_pos_i32 = Vec::with_capacity(db);
        let mut d_seq_starts = Vec::with_capacity(db + 1);
        let mut d_max_pos = 0usize;
        for (i, &(slot, tok)) in decode_slot_tokens.iter().enumerate() {
            let pos = self.slots[slot].seq_len;
            self.ensure_slot_pages(slot, pos + 1, decode_stream)?;
            d_tok_i32.push(tok as i32);
            d_slot_i32.push(slot as i32);
            d_pos_i32.push(pos as i32);
            d_seq_starts.push(i as i32);
            d_max_pos = d_max_pos.max(pos);
        }
        d_seq_starts.push(db as i32);

        let dws = &self.decode_ws as *const ScratchArena;
        unsafe {
            let ws = &*dws;
            self.htod_async_staged(ws.d_tok_ids, bytemuck::cast_slice(&d_tok_i32), decode_stream)?;
            self.htod_async_staged(ws.d_tok_slots, bytemuck::cast_slice(&d_slot_i32), decode_stream)?;
            self.htod_async_staged(ws.d_tok_pos, bytemuck::cast_slice(&d_pos_i32), decode_stream)?;
            self.htod_async_staged(ws.d_seq_starts, bytemuck::cast_slice(&d_seq_starts), decode_stream)?;
            self.htod_async_staged(ws.d_seq_slots, bytemuck::cast_slice(&d_slot_i32), decode_stream)?;
        }
        self.run_40_blocks(
            dws,
            decode_stream,
            ForwardBatch {
                m: db,
                num_seqs: db,
                max_pos: d_max_pos,
                capture_ssm_snaps: false,
                snap_stride: 0,
                score_stride_override: None,
            },
        )?;
        for (i, &(slot, _)) in decode_slot_tokens.iter().enumerate() {
            let src = unsafe { (*dws).norm_a } + (i * HIDDEN_SIZE * 2) as u64;
            self.drv.dtod_async(
                self.slot_last_hidden + (slot * HIDDEN_SIZE * 2) as u64,
                src,
                HIDDEN_SIZE * 2,
                decode_stream,
            )?;
            self.slots[slot].seq_len += 1;
        }
        self.run_target_lm_head(
            unsafe { &*dws },
            decode_stream,
            unsafe { (*dws).norm_a },
            unsafe { (*dws).logits_f32 },
            db,
        )?;
        let d_flat = if !self.sharded_lm_head {
            let mut v = vec![0.0f32; db * VOCAB_SIZE];
            self.drv.dtoh_async(
                bytemuck::cast_slice_mut(&mut v),
                unsafe { (*dws).logits_f32 },
                decode_stream,
            )?;
            v
        } else {
            Vec::new()
        };

        let p_tok_i32: Vec<i32> = prefill_tokens.iter().map(|&t| t as i32).collect();
        let p_slot_i32 = vec![prefill_slot as i32; pm];
        let p_pos_i32: Vec<i32> = (p_start..p_start + pm).map(|p| p as i32).collect();
        let p_seq_starts = [0i32, pm as i32];
        let p_seq_slots = [prefill_slot as i32];
        let cws = &self.compute_ws as *const ScratchArena;
        unsafe {
            let ws = &*cws;
            self.htod_async_staged(ws.d_tok_ids, bytemuck::cast_slice(&p_tok_i32), compute_stream)?;
            self.htod_async_staged(ws.d_tok_slots, bytemuck::cast_slice(&p_slot_i32), compute_stream)?;
            self.htod_async_staged(ws.d_tok_pos, bytemuck::cast_slice(&p_pos_i32), compute_stream)?;
            self.htod_async_staged(ws.d_seq_starts, bytemuck::cast_slice(&p_seq_starts), compute_stream)?;
            self.htod_async_staged(ws.d_seq_slots, bytemuck::cast_slice(&p_seq_slots), compute_stream)?;
        }
        self.run_40_blocks(
            cws,
            compute_stream,
            ForwardBatch {
                m: pm,
                num_seqs: 1,
                max_pos: p_start + pm - 1,
                capture_ssm_snaps: false,
                snap_stride: 0,
                score_stride_override: None,
            },
        )?;
        if self.mtp.is_some() && self.opts.mtp_enabled {
            self.prefill_mtp_chunk(
                unsafe { &*cws },
                prefill_slot,
                prefill_tokens,
                p_start,
                unsafe { (*cws).norm_a },
                compute_stream,
            )?;
            self.slots[prefill_slot].mtp_kv_len = (p_start + pm).saturating_sub(1).max(1);
        }
        self.slots[prefill_slot].seq_len = p_start + pm;

        let last_h = unsafe { (*cws).norm_a } + ((pm - 1) * HIDDEN_SIZE * 2) as u64;
        self.drv.dtod_async(
            self.slot_last_hidden + (prefill_slot * HIDDEN_SIZE * 2) as u64,
            last_h,
            HIDDEN_SIZE * 2,
            compute_stream,
        )?;
        let mut p_logits = None;
        if prefill_is_final {
            self.run_target_lm_head(unsafe { &*cws }, compute_stream, last_h, unsafe { (*cws).logits_f32 }, 1)?;
            if !self.sharded_lm_head {
                let mut v = vec![0.0f32; VOCAB_SIZE];
                self.drv.dtoh_async(
                    bytemuck::cast_slice_mut(&mut v),
                    unsafe { (*cws).logits_f32 },
                    compute_stream,
                )?;
                p_logits = Some(v);
            }
        }

        self.drv.sync_stream(decode_stream)?;
        self.drv.sync_stream(compute_stream)?;

        let d_flat = if self.sharded_lm_head {
            self.read_full_logits_rows(
                unsafe { &*dws },
                decode_stream,
                unsafe { (*dws).logits_f32 },
                db,
            )?
        } else {
            d_flat
        };
        if prefill_is_final && self.sharded_lm_head {
            p_logits = Some(self.read_full_logits_rows(
                unsafe { &*cws },
                compute_stream,
                unsafe { (*cws).logits_f32 },
                1,
            )?);
        }

        let d_out = d_flat
            .as_chunks::<VOCAB_SIZE>()
            .0
            .iter()
            .map(|c| c.to_vec())
            .collect();
        Ok((p_logits, d_out))
    }

    pub fn step_mixed_prefill_and_decode_gpu(
        &mut self,
        ladder: Gb10GreenCtxLadder,
        prefill_slot: usize,
        prefill_tokens: &[u32],
        prefill_final_sample: Option<GpuSampleReq>,
        decode_slot_tokens: &[(usize, u32)],
        decode_samples: &[GpuSampleReq],
    ) -> Result<(Option<u32>, Vec<u32>)> {
        let (compute_stream, decode_stream) = self.select_streams(ladder);

        let p_start = self.slots[prefill_slot].seq_len;
        let pm = prefill_tokens.len();
        self.ensure_slot_pages(prefill_slot, p_start + pm, compute_stream)?;

        let db = decode_slot_tokens.len();
        self.hot_io.tok_i32.clear();
        self.hot_io.slot_i32.clear();
        self.hot_io.pos_i32.clear();
        self.hot_io.seq_starts.clear();
        self.hot_io.seq_slots.clear();
        let mut d_max_pos = 0usize;
        for (i, &(slot, tok)) in decode_slot_tokens.iter().enumerate() {
            let pos = self.slots[slot].seq_len;
            self.ensure_slot_pages(slot, pos + 1, decode_stream)?;
            self.hot_io.tok_i32.push(tok as i32);
            self.hot_io.slot_i32.push(slot as i32);
            self.hot_io.pos_i32.push(pos as i32);
            self.hot_io.seq_starts.push(i as i32);
            self.hot_io.seq_slots.push(slot as i32);
            d_max_pos = d_max_pos.max(pos);
        }
        self.hot_io.seq_starts.push(db as i32);

        let dws = &self.decode_ws as *const ScratchArena;
        let d_meta_base = self.decode_ws.d_meta_base;
        let d_sample_base = self.decode_ws.d_sample_base;
        let d_argmax_ids = self.decode_ws.argmax_ids;
        let all_d_greedy = decode_samples.iter().all(|s| s.temperature <= 1e-5);
        self.hot_io.write_fixed_meta_from_scratch();
        self.htod_async_staged(d_meta_base, &self.hot_io.meta_fixed, decode_stream)?;
        if !all_d_greedy {
            self.hot_io.temps.clear();
            self.hot_io.top_ps.clear();
            self.hot_io.min_ps.clear();
            self.hot_io.seeds.clear();
            for r in decode_samples {
                self.hot_io.temps.push(r.temperature);
                self.hot_io.top_ps.push(r.top_p);
                self.hot_io.min_ps.push(r.min_p);
                self.hot_io.seeds.push(r.seed);
            }
            self.hot_io.write_fixed_samples_from_scratch();
            self.htod_async_staged(d_sample_base, &self.hot_io.sample_fixed, decode_stream)?;
        }
        self.run_decode_batch_body(dws, decode_stream, db, d_max_pos, all_d_greedy, None)?;
        for &(slot, _) in decode_slot_tokens {
            self.slots[slot].seq_len += 1;
        }
        self.drv.dtoh_async(
            self.hot_io.mixed_decode_out_ids.as_mut_bytes(db),
            d_argmax_ids,
            decode_stream,
        )?;

        self.hot_io.tok_i32.clear();
        self.hot_io.slot_i32.clear();
        self.hot_io.pos_i32.clear();
        self.hot_io.seq_starts.clear();
        self.hot_io.seq_slots.clear();
        for (j, &t) in prefill_tokens.iter().enumerate() {
            self.hot_io.tok_i32.push(t as i32);
            self.hot_io.slot_i32.push(prefill_slot as i32);
            self.hot_io.pos_i32.push((p_start + j) as i32);
        }
        self.hot_io.seq_starts.push(0);
        self.hot_io.seq_starts.push(pm as i32);
        self.hot_io.seq_slots.push(prefill_slot as i32);
        let cws = &self.compute_ws as *const ScratchArena;
        let layout = pack_decode_meta(
            &mut self.hot_io.meta_pack,
            &self.hot_io.tok_i32,
            &self.hot_io.slot_i32,
            &self.hot_io.pos_i32,
            &self.hot_io.seq_starts,
            &self.hot_io.seq_slots,
        );
        unsafe {
            let ws = &*cws;
            let pk = &self.hot_io.meta_pack;
            self.htod_async_staged(ws.d_tok_ids, &pk[layout.tok_ids_off..layout.tok_slots_off], compute_stream)?;
            self.htod_async_staged(ws.d_tok_slots, &pk[layout.tok_slots_off..layout.tok_pos_off], compute_stream)?;
            self.htod_async_staged(ws.d_tok_pos, &pk[layout.tok_pos_off..layout.seq_starts_off], compute_stream)?;
            self.htod_async_staged(ws.d_seq_starts, &pk[layout.seq_starts_off..layout.seq_slots_off], compute_stream)?;
            self.htod_async_staged(ws.d_seq_slots, &pk[layout.seq_slots_off..layout.total_bytes], compute_stream)?;
        }
        self.run_40_blocks(
            cws,
            compute_stream,
            ForwardBatch {
                m: pm,
                num_seqs: 1,
                max_pos: p_start + pm - 1,
                capture_ssm_snaps: false,
                snap_stride: 0,
                score_stride_override: None,
            },
        )?;
        if self.mtp.is_some() && self.opts.mtp_enabled {
            self.prefill_mtp_chunk(
                unsafe { &*cws },
                prefill_slot,
                prefill_tokens,
                p_start,
                unsafe { (*cws).norm_a },
                compute_stream,
            )?;
            self.slots[prefill_slot].mtp_kv_len = (p_start + pm).saturating_sub(1).max(1);
        }
        self.slots[prefill_slot].seq_len = p_start + pm;

        let last_h = unsafe { (*cws).norm_a } + ((pm - 1) * HIDDEN_SIZE * 2) as u64;
        self.drv.dtod_async(
            self.slot_last_hidden + (prefill_slot * HIDDEN_SIZE * 2) as u64,
            last_h,
            HIDDEN_SIZE * 2,
            compute_stream,
        )?;
        if let Some(psr) = prefill_final_sample {
            let ws = unsafe { &*cws };
            self.run_target_lm_head(ws, compute_stream, last_h, ws.logits_f32, 1)?;
            if psr.temperature <= 1e-5 {
                self.launch_parallel_argmax(ws, compute_stream, ws.logits_f32, ws.argmax_ids, self.local_vocab as i32, 1)?;
            } else {
                let t = [psr.temperature];
                let tp = [psr.top_p];
                let mp = [psr.min_p];
                let sd = [psr.seed];
                self.htod_async_staged(ws.d_temps, bytemuck::cast_slice(&t), compute_stream)?;
                self.htod_async_staged(ws.d_top_ps, bytemuck::cast_slice(&tp), compute_stream)?;
                self.htod_async_staged(ws.d_min_ps, bytemuck::cast_slice(&mp), compute_stream)?;
                self.htod_async_staged(ws.d_seeds, bytemuck::cast_slice(&sd), compute_stream)?;
                self.launch_gpu_sampler(ws, compute_stream, ws.logits_f32, ws.argmax_ids, 1)?;
            }
            self.drv.dtoh_async(
                self.hot_io.mixed_prefill_out_id.as_mut_bytes(1),
                ws.argmax_ids,
                compute_stream,
            )?;
        }

        self.drv.sync_stream(decode_stream)?;
        self.drv.sync_stream(compute_stream)?;

        let p_out = prefill_final_sample.map(|_| self.hot_io.mixed_prefill_out_id.as_slice(1)[0] as u32);
        let d_out = self
            .hot_io
            .mixed_decode_out_ids
            .as_slice(db)
            .iter()
            .map(|&x| x as u32)
            .collect();
        Ok((p_out, d_out))
    }

    pub fn launch_prefill_chunk_async(
        &mut self,
        ladder: Gb10GreenCtxLadder,
        prefill_slot: usize,
        prefill_tokens: &[u32],
        prefill_final_sample: Option<GpuSampleReq>,
    ) -> Result<()> {
        if self.async_prefill.is_some() {
            bail!("async prefill chunk already in flight");
        }
        if prefill_tokens.is_empty() {
            bail!("empty async prefill chunk");
        }
        let ev = self
            .compute_done_event
            .map(|e| e.0)
            .context("CUDA event unavailable for async prefill")?;
        let (compute_stream, _) = self.select_streams(ladder);
        let p_start = self.slots[prefill_slot].seq_len;
        let pm = prefill_tokens.len();
        tp_trace!(
            self,
            "launch_prefill_begin ladder={} slot={} p_start={} pm={} stream={} has_sample={} active_ladder={}",
            ladder.label(),
            prefill_slot,
            p_start,
            pm,
            compute_stream as usize,
            prefill_final_sample.is_some(),
            self.active_ladder.label()
        );
        self.ensure_slot_pages(prefill_slot, p_start + pm, compute_stream)?;

        self.hot_io.tok_i32.clear();
        self.hot_io.slot_i32.clear();
        self.hot_io.pos_i32.clear();
        self.hot_io.seq_starts.clear();
        self.hot_io.seq_slots.clear();
        for (j, &t) in prefill_tokens.iter().enumerate() {
            self.hot_io.tok_i32.push(t as i32);
            self.hot_io.slot_i32.push(prefill_slot as i32);
            self.hot_io.pos_i32.push((p_start + j) as i32);
        }
        self.hot_io.seq_starts.push(0);
        self.hot_io.seq_starts.push(pm as i32);
        self.hot_io.seq_slots.push(prefill_slot as i32);
        let cws = &self.compute_ws as *const ScratchArena;
        let layout = pack_decode_meta(
            &mut self.hot_io.meta_pack,
            &self.hot_io.tok_i32,
            &self.hot_io.slot_i32,
            &self.hot_io.pos_i32,
            &self.hot_io.seq_starts,
            &self.hot_io.seq_slots,
        );
        unsafe {
            let ws = &*cws;
            let pk = &self.hot_io.meta_pack;
            self.htod_async_staged(ws.d_tok_ids, &pk[layout.tok_ids_off..layout.tok_slots_off], compute_stream)?;
            self.htod_async_staged(ws.d_tok_slots, &pk[layout.tok_slots_off..layout.tok_pos_off], compute_stream)?;
            self.htod_async_staged(ws.d_tok_pos, &pk[layout.tok_pos_off..layout.seq_starts_off], compute_stream)?;
            self.htod_async_staged(ws.d_seq_starts, &pk[layout.seq_starts_off..layout.seq_slots_off], compute_stream)?;
            self.htod_async_staged(ws.d_seq_slots, &pk[layout.seq_slots_off..layout.total_bytes], compute_stream)?;
        }
        self.run_40_blocks(
            cws,
            compute_stream,
            ForwardBatch {
                m: pm,
                num_seqs: 1,
                max_pos: p_start + pm - 1,
                capture_ssm_snaps: false,
                snap_stride: 0,
                score_stride_override: None,
            },
        )?;
        tp_trace!(
            self,
            "launch_prefill_after_blocks slot={} p_start={} pm={} stream={}",
            prefill_slot,
            p_start,
            pm,
            compute_stream as usize
        );
        let ws = unsafe { &*cws };
        if self.mtp.is_some() && self.opts.mtp_enabled {
            self.prefill_mtp_chunk(ws, prefill_slot, prefill_tokens, p_start, ws.norm_a, compute_stream)?;
            self.slots[prefill_slot].mtp_kv_len = (p_start + pm).saturating_sub(1).max(1);
            tp_trace!(
                self,
                "launch_prefill_after_mtp slot={} mtp_len={}",
                prefill_slot,
                self.slots[prefill_slot].mtp_kv_len
            );
        }
        let last_h = ws.norm_a + ((pm - 1) * HIDDEN_SIZE * 2) as u64;
        self.drv.dtod_async(
            self.slot_last_hidden + (prefill_slot * HIDDEN_SIZE * 2) as u64,
            last_h,
            HIDDEN_SIZE * 2,
            compute_stream,
        )?;
        if let Some(psr) = prefill_final_sample {
            self.run_target_lm_head(ws, compute_stream, last_h, ws.logits_f32, 1)?;
            if psr.temperature <= 1e-5 {
                self.launch_parallel_argmax(ws, compute_stream, ws.logits_f32, ws.argmax_ids, self.local_vocab as i32, 1)?;
            } else {
                let t = [psr.temperature];
                let tp = [psr.top_p];
                let mp = [psr.min_p];
                let sd = [psr.seed];
                self.htod_async_staged(ws.d_temps, bytemuck::cast_slice(&t), compute_stream)?;
                self.htod_async_staged(ws.d_top_ps, bytemuck::cast_slice(&tp), compute_stream)?;
                self.htod_async_staged(ws.d_min_ps, bytemuck::cast_slice(&mp), compute_stream)?;
                self.htod_async_staged(ws.d_seeds, bytemuck::cast_slice(&sd), compute_stream)?;
                self.launch_gpu_sampler(ws, compute_stream, ws.logits_f32, ws.argmax_ids, 1)?;
            }
            self.drv.dtoh_async(
                self.hot_io.mixed_prefill_out_id.as_mut_bytes(1),
                ws.argmax_ids,
                compute_stream,
            )?;
        }
        self.drv.record_event(ev, compute_stream)?;
        self.async_prefill = Some(AsyncPrefillState {
            slot: prefill_slot,
            new_seq_len: p_start + pm,
            has_sample: prefill_final_sample.is_some(),
        });
        tp_trace!(
            self,
            "launch_prefill_done slot={} new_seq_len={} stream={} has_sample={}",
            prefill_slot,
            p_start + pm,
            compute_stream as usize,
            prefill_final_sample.is_some()
        );
        Ok(())
    }

    pub fn poll_prefill_done(&self) -> Result<bool> {
        if self.async_prefill.is_none() {
            tp_trace!(self, "poll_prefill no_inflight");
            return Ok(true);
        }
        let Some(SendEvent(ev)) = self.compute_done_event else {
            tp_trace!(self, "poll_prefill no_event");
            return Ok(true);
        };
        let res = self.drv.query_event(ev);
        match &res {
            Ok(done) => tp_trace!(self, "poll_prefill result={}", done),
            Err(e) => tp_trace!(self, "poll_prefill result_err={}", e),
        }
        res
    }

    pub fn step_decode_while_prefill_gpu(
        &mut self,
        ladder: Gb10GreenCtxLadder,
        decode_slot_tokens: &[(usize, u32)],
        decode_samples: &[GpuSampleReq],
    ) -> Result<Vec<u32>> {
        let (compute_stream, decode_stream) = self.select_streams(ladder);
        let all_greedy = decode_samples.iter().all(|s| s.temperature <= 1e-5);
        tp_trace!(
            self,
            "decode_while_prefill_begin ladder={} db={} greedy={} stream={}/{} active={} async={}",
            ladder.label(),
            decode_slot_tokens.len(),
            all_greedy,
            compute_stream as usize,
            decode_stream as usize,
            self.active_ladder.label(),
            self.async_prefill.is_some()
        );
        let res = self.decode_batch_gpu(
            decode_slot_tokens,
            if all_greedy { None } else { Some(decode_samples) },
            true,
        );
        match &res {
            Ok(toks) => tp_trace!(
                self,
                "decode_while_prefill_end db={} toks={:?}",
                decode_slot_tokens.len(),
                toks
            ),
            Err(e) => tp_trace!(
                self,
                "decode_while_prefill_end db={} err={}",
                decode_slot_tokens.len(),
                e
            ),
        }
        res
    }

    pub fn take_prefill_result(&mut self) -> Result<Option<(usize, usize, Option<u32>)>> {
        let Some(st) = self.async_prefill.take() else {
            tp_trace!(self, "take_prefill no_inflight");
            return Ok(None);
        };
        tp_trace!(
            self,
            "take_prefill_begin slot={} new_seq_len={} has_sample={}",
            st.slot,
            st.new_seq_len,
            st.has_sample
        );
        if let Some(SendEvent(ev)) = self.compute_done_event {
            tp_trace!(self, "take_prefill_before_sync_event stream={}", self.drv.main_stream as usize);
            self.drv.sync_event(ev)?;
            tp_trace!(self, "take_prefill_after_sync_event stream={}", self.drv.main_stream as usize);
            self.drv.stream_wait_event(self.drv.main_stream, ev)?;
            tp_trace!(self, "take_prefill_after_wait_event stream={}", self.drv.main_stream as usize);
        }
        self.slots[st.slot].seq_len = st.new_seq_len;
        let tok = if st.has_sample {
            Some(self.hot_io.mixed_prefill_out_id.as_slice(1)[0] as u32)
        } else {
            None
        };
        tp_trace!(
            self,
            "take_prefill_done slot={} new_seq_len={} tok={:?}",
            st.slot,
            st.new_seq_len,
            tok
        );
        Ok(Some((st.slot, st.new_seq_len, tok)))
    }

    pub fn checkpoint_slot_prefix(&mut self, slot: usize, prompt_tokens: &[u32]) -> Result<()> {
        let s = self.drv.main_stream;
        tp_trace!(
            self,
            "checkpoint_begin slot={} prompt_len={} stream={}",
            slot,
            prompt_tokens.len(),
            s as usize
        );
        let res = self.save_prefix_checkpoint(slot, prompt_tokens, s);
        match &res {
            Ok(()) => tp_trace!(
                self,
                "checkpoint_done slot={} prompt_len={}",
                slot,
                prompt_tokens.len()
            ),
            Err(e) => tp_trace!(
                self,
                "checkpoint_done slot={} prompt_len={} err={}",
                slot,
                prompt_tokens.len(),
                e
            ),
        }
        res
    }

    pub fn prefill_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        is_final_chunk: bool,
        use_compute_stream: bool,
    ) -> Result<Option<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let stream = if use_compute_stream && self.active_ladder.is_split() {
            self.green_pairs
                .get(self.active_ladder.label())
                .map(|p| p.compute_stream)
                .unwrap_or(self.drv.main_stream)
        } else {
            self.drv.set_stream_l2_persist(self.drv.main_stream, 0, 0);
            self.drv.main_stream
        };

        let start_pos = self.slots[slot].seq_len;
        let m = tokens.len();
        tp_trace!(
            self,
            "prefill_chunk_begin slot={} start={} m={} is_final={} use_compute={} active={} stream={}",
            slot,
            start_pos,
            m,
            is_final_chunk,
            use_compute_stream,
            self.active_ladder.label(),
            stream as usize
        );
        self.ensure_slot_pages(slot, start_pos + m, stream)?;

        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let slot_i32 = vec![slot as i32; m];
        let pos_i32: Vec<i32> = (start_pos..start_pos + m).map(|p| p as i32).collect();
        let seq_starts = [0i32, m as i32];
        let seq_slots = [slot as i32];

        let ws = &self.compute_ws;
        self.htod_async_staged(ws.d_tok_ids, bytemuck::cast_slice(&tok_i32), stream)?;
        self.htod_async_staged(ws.d_tok_slots, bytemuck::cast_slice(&slot_i32), stream)?;
        self.htod_async_staged(ws.d_tok_pos, bytemuck::cast_slice(&pos_i32), stream)?;
        self.htod_async_staged(ws.d_seq_starts, bytemuck::cast_slice(&seq_starts), stream)?;
        self.htod_async_staged(ws.d_seq_slots, bytemuck::cast_slice(&seq_slots), stream)?;

        let max_pos = start_pos + m - 1;
        self.run_40_blocks(
            ws as *const ScratchArena,
            stream,
            ForwardBatch {
                m,
                num_seqs: 1,
                max_pos,
                capture_ssm_snaps: false,
                snap_stride: 0,
                score_stride_override: None,
            },
        )?;

        if self.mtp.is_some() && self.opts.mtp_enabled {
            self.prefill_mtp_chunk(ws, slot, tokens, start_pos, ws.norm_a, stream)?;
            self.slots[slot].mtp_kv_len = (start_pos + m).saturating_sub(1).max(1);
        }

        self.slots[slot].seq_len = start_pos + m;

        let last_h_ptr = ws.norm_a + ((m - 1) * HIDDEN_SIZE * 2) as u64;
        self.drv.dtod_async(
            self.slot_last_hidden + (slot * HIDDEN_SIZE * 2) as u64,
            last_h_ptr,
            HIDDEN_SIZE * 2,
            stream,
        )?;

        if !is_final_chunk {
            tp_trace!(self, "prefill_chunk_sync slot={} stream={}", slot, stream as usize);
            self.drv.sync_stream(stream)?;
            tp_trace!(self, "prefill_chunk_done slot={} nonfinal", slot);
            return Ok(None);
        }

        self.run_target_lm_head(ws, stream, last_h_ptr, ws.logits_f32, 1)?;
        let logits = self.read_full_logits_rows(ws, stream, ws.logits_f32, 1)?;
        tp_trace!(self, "prefill_chunk_done slot={} final", slot);
        Ok(Some(logits))
    }

    fn ensure_vis_bufs(&mut self, rows_bytes: usize, offs_bytes: usize) -> Result<()> {
        if rows_bytes > self.vis_rows_cap_bytes {
            let new_cap = rows_bytes.max(self.vis_rows_cap_bytes.saturating_mul(2)).max(HIDDEN_SIZE * 2);
            let new_ptr = self.drv.alloc(new_cap)?;
            if self.vis_rows_dev != 0 {
                self.drv.free(self.vis_rows_dev);
            }
            self.vis_rows_dev = new_ptr;
            self.vis_rows_cap_bytes = new_cap;
        }
        if offs_bytes > self.vis_offs_cap_bytes {
            let new_cap = offs_bytes.max(self.vis_offs_cap_bytes.saturating_mul(2)).max(1024);
            let new_ptr = self.drv.alloc(new_cap)?;
            if self.vis_offs_dev != 0 {
                self.drv.free(self.vis_offs_dev);
            }
            self.vis_offs_dev = new_ptr;
            self.vis_offs_cap_bytes = new_cap;
        }
        Ok(())
    }

    fn launch_override_embed_streams(
        &self,
        stream: CuStream,
        vis: EmbedOverride,
        dst: CuDevicePtr,
        num_streams: i32,
        max_tok: usize,
    ) -> Result<()> {
        if vis.num_rows == 0 {
            return Ok(());
        }
        let func = self
            .drv
            .optional_func("nc_override_embed_streams")
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "image prefill requires cubin compiled with nc_override_embed_streams"
                )
            })?;
        let mut rptr = vis.d_rows;
        let mut optr = vis.d_offs;
        let mut dptr = dst;
        let mut n_i32 = vis.num_rows as i32;
        let mut ns_i32 = num_streams;
        let mut mt_i32 = max_tok as i32;
        self.drv.launch(
            func,
            (vis.num_rows as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut rptr),
                kp(&mut optr),
                kp(&mut dptr),
                kp(&mut n_i32),
                kp(&mut ns_i32),
                kp(&mut mt_i32),
            ],
        )
    }

    pub fn prefill_ragged_batch_gpu(
        &mut self,
        chunks: &[(usize, &[u32], Option<GpuSampleReq>)],
    ) -> Result<Vec<Option<u32>>> {
        self.prefill_ragged_batch_gpu_ex(chunks, false)
    }

    pub fn prefill_ragged_batch_gpu_ex(
        &mut self,
        chunks: &[(usize, &[u32], Option<GpuSampleReq>)],
        skip_mtp_prefill: bool,
    ) -> Result<Vec<Option<u32>>> {
        self.prefill_ragged_batch_inner(chunks, &[], skip_mtp_prefill)
    }

    pub fn prefill_ragged_batch_with_images(
        &mut self,
        chunks: &[RaggedChunkWithImages<'_>],
        skip_mtp_prefill: bool,
    ) -> Result<Vec<Option<u32>>> {
        let base: Vec<(usize, &[u32], Option<GpuSampleReq>)> =
            chunks.iter().map(|&(s, t, sr, _)| (s, t, sr)).collect();
        let imgs: Vec<Option<&nemochonk_core::ChunkImageEmbeds>> =
            chunks.iter().map(|&(_, _, _, im)| im).collect();
        self.prefill_ragged_batch_inner(&base, &imgs, skip_mtp_prefill)
    }

    fn prefill_ragged_batch_inner(
        &mut self,
        chunks: &[(usize, &[u32], Option<GpuSampleReq>)],
        chunk_images: &[Option<&nemochonk_core::ChunkImageEmbeds>],
        skip_mtp_prefill: bool,
    ) -> Result<Vec<Option<u32>>> {
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        let stream = self.drv.main_stream;
        self.drv.set_stream_l2_persist(stream, 0, 0);

        let num_seqs = chunks.len();
        let total_m: usize = chunks.iter().map(|(_, toks, _)| toks.len()).sum();
        if total_m == 0 {
            return Ok(vec![None; num_seqs]);
        }
        if total_m > self.compute_ws.max_tokens {
            bail!(
                "ragged prefill batch {total_m} exceeds compute_ws.max_tokens {}",
                self.compute_ws.max_tokens
            );
        }
        let has_any_images = chunk_images
            .iter()
            .any(|im| im.is_some_and(|c| !c.is_empty()));
        if has_any_images && self.drv.optional_func("nc_override_embed_streams").is_none() {
            bail!("image prefill requires cubin compiled with nc_override_embed_streams");
        }
        tp_trace!(
            self,
            "prefill_ragged_begin num_seqs={} total_m={} skip_mtp={} has_images={} stream={} active={}",
            num_seqs,
            total_m,
            skip_mtp_prefill,
            has_any_images,
            stream as usize,
            self.active_ladder.label()
        );

        self.hot_io.tok_i32.clear();
        self.hot_io.slot_i32.clear();
        self.hot_io.pos_i32.clear();
        self.hot_io.seq_starts.clear();
        self.hot_io.seq_slots.clear();
        self.hot_io.finals.clear();
        let mut max_pos = 0usize;
        let mut seq_meta: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(num_seqs);

        for (ci, &(slot, tokens, sample_opt)) in chunks.iter().enumerate() {
            let start_pos = self.slots[slot].seq_len;
            let len = tokens.len();
            self.ensure_slot_pages(slot, start_pos + len, stream)?;
            let tok_off = self.hot_io.tok_i32.len();
            self.hot_io.seq_starts.push(tok_off as i32);
            self.hot_io.seq_slots.push(slot as i32);
            for (j, &t) in tokens.iter().enumerate() {
                self.hot_io.tok_i32.push(t as i32);
                self.hot_io.slot_i32.push(slot as i32);
                let p = start_pos + j;
                self.hot_io.pos_i32.push(p as i32);
                max_pos = max_pos.max(p);
            }
            if let Some(sr) = sample_opt {
                self.hot_io
                    .finals
                    .push((ci, slot, self.hot_io.tok_i32.len() - 1, sr));
            }
            seq_meta.push((slot, start_pos, tok_off, len));
        }
        self.hot_io.seq_starts.push(self.hot_io.tok_i32.len() as i32);

        struct ChunkMtpVis {
            boundary_row_idx: Option<usize>,
            boundary_off_idx: Option<usize>,
            body_row_start: usize,
            body_off_start: usize,
            body_count: usize,
        }
        let mut vis_override: Option<EmbedOverride> = None;
        let mut mtp_vis_meta: Vec<Option<ChunkMtpVis>> = Vec::new();
        if has_any_images {
            let mut flat_offs: Vec<i32> = Vec::new();
            let mut flat_rows: Vec<u16> = Vec::new();
            let mut per_chunk_rows: Vec<(usize, &[u32])> = Vec::with_capacity(num_seqs);
            for (ci, &(_, start_pos, tok_off, len)) in seq_meta.iter().enumerate() {
                if let Some(Some(im)) = chunk_images.get(ci)
                    && !im.is_empty()
                {
                    if im.rows_bf16.len() != im.positions.len() * HIDDEN_SIZE {
                        bail!(
                            "chunk {ci} image rows len {} != positions {} * HIDDEN_SIZE {}",
                            im.rows_bf16.len(),
                            im.positions.len(),
                            HIDDEN_SIZE
                        );
                    }
                    let row_start = flat_offs.len();
                    for &lp in &im.positions {
                        if lp as usize >= len {
                            bail!("chunk {ci} image position {lp} >= chunk len {len}");
                        }
                        flat_offs.push((tok_off + lp as usize) as i32);
                    }
                    flat_rows.extend_from_slice(&im.rows_bf16);
                    per_chunk_rows.push((row_start, im.positions.as_slice()));
                    let _ = start_pos;
                } else {
                    per_chunk_rows.push((0, &[]));
                }
            }
            let n_main = flat_offs.len();
            mtp_vis_meta.reserve(num_seqs);
            for (ci, &(_, start_pos, _, _)) in seq_meta.iter().enumerate() {
                let (row_start, positions) = per_chunk_rows[ci];
                if positions.is_empty() {
                    mtp_vis_meta.push(None);
                    continue;
                }
                let mut boundary_row_idx = None;
                let mut boundary_off_idx = None;
                let mut body_row_start = row_start;
                let body_off_start = flat_offs.len();
                let mut body_count = 0usize;
                for (ri, &lp) in positions.iter().enumerate() {
                    if lp == 0 {
                        if start_pos > 0 {
                            boundary_row_idx = Some(row_start + ri);
                            boundary_off_idx = Some(flat_offs.len());
                            flat_offs.push(0);
                        }
                        body_row_start = row_start + ri + 1;
                    } else {
                        flat_offs.push((lp - 1) as i32);
                        body_count += 1;
                    }
                }
                mtp_vis_meta.push(Some(ChunkMtpVis {
                    boundary_row_idx,
                    boundary_off_idx,
                    body_row_start,
                    body_off_start,
                    body_count,
                }));
            }
            self.ensure_vis_bufs(flat_rows.len() * 2, flat_offs.len() * 4)?;
            self.htod_async_staged(
                self.vis_rows_dev,
                bytemuck::cast_slice(&flat_rows),
                stream,
            )?;
            self.htod_async_staged(
                self.vis_offs_dev,
                bytemuck::cast_slice(&flat_offs),
                stream,
            )?;
            vis_override = Some(EmbedOverride {
                d_rows: self.vis_rows_dev,
                d_offs: self.vis_offs_dev,
                num_rows: n_main,
            });
        }

        let ws_ptr = &self.compute_ws as *const ScratchArena;
        let layout = pack_decode_meta(
            &mut self.hot_io.meta_pack,
            &self.hot_io.tok_i32,
            &self.hot_io.slot_i32,
            &self.hot_io.pos_i32,
            &self.hot_io.seq_starts,
            &self.hot_io.seq_slots,
        );
        unsafe {
            let ws = &*ws_ptr;
            let pk = &self.hot_io.meta_pack;
            self.htod_async_staged(ws.d_tok_ids, &pk[layout.tok_ids_off..layout.tok_slots_off], stream)?;
            self.htod_async_staged(ws.d_tok_slots, &pk[layout.tok_slots_off..layout.tok_pos_off], stream)?;
            self.htod_async_staged(ws.d_tok_pos, &pk[layout.tok_pos_off..layout.seq_starts_off], stream)?;
            self.htod_async_staged(ws.d_seq_starts, &pk[layout.seq_starts_off..layout.seq_slots_off], stream)?;
            self.htod_async_staged(ws.d_seq_slots, &pk[layout.seq_slots_off..layout.total_bytes], stream)?;
        }

        self.run_40_blocks_with_vis(
            ws_ptr,
            stream,
            ForwardBatch {
                m: total_m,
                num_seqs,
                max_pos,
                capture_ssm_snaps: false,
                snap_stride: 0,
                score_stride_override: None,
            },
            vis_override,
        )?;

        if !skip_mtp_prefill && self.mtp.is_some() && self.opts.mtp_enabled {
            let ws = unsafe { &*ws_ptr };
            for (ci, &(slot, start_pos, tok_off, len)) in seq_meta.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let tokens = chunks[ci].1;
                let h_slice = ws.norm_a + (tok_off * HIDDEN_SIZE * 2) as u64;
                let mtp_vis = mtp_vis_meta.get(ci).and_then(Option::as_ref).map(|mv| {
                    let boundary = match (mv.boundary_row_idx, mv.boundary_off_idx) {
                        (Some(ri), Some(oi)) => Some(EmbedOverride {
                            d_rows: self.vis_rows_dev + (ri * HIDDEN_SIZE * 2) as u64,
                            d_offs: self.vis_offs_dev + (oi * 4) as u64,
                            num_rows: 1,
                        }),
                        _ => None,
                    };
                    let body = (mv.body_count > 0).then_some(EmbedOverride {
                        d_rows: self.vis_rows_dev + (mv.body_row_start * HIDDEN_SIZE * 2) as u64,
                        d_offs: self.vis_offs_dev + (mv.body_off_start * 4) as u64,
                        num_rows: mv.body_count,
                    });
                    MtpVisSlices { boundary, body }
                });
                self.prefill_mtp_chunk_with_vis(
                    ws,
                    (slot, start_pos),
                    tokens,
                    h_slice,
                    stream,
                    mtp_vis,
                )?;
                self.slots[slot].mtp_kv_len = (start_pos + len).saturating_sub(1).max(1);
            }
        }

        let ws = unsafe { &*ws_ptr };
        for &(slot, _, tok_off, len) in &seq_meta {
            if len > 0 {
                let last_h = ws.norm_a + ((tok_off + len - 1) * HIDDEN_SIZE * 2) as u64;
                self.drv.dtod_async(
                    self.slot_last_hidden + (slot * HIDDEN_SIZE * 2) as u64,
                    last_h,
                    HIDDEN_SIZE * 2,
                    stream,
                )?;
            }
            self.slots[slot].seq_len += len;
        }

        let mut out = vec![None; num_seqs];
        if self.hot_io.finals.is_empty() {
            tp_trace!(
                self,
                "prefill_ragged_sync no_finals stream={}",
                stream as usize
            );
            self.drv.sync_stream(stream)?;
            tp_trace!(self, "prefill_ragged_done no_finals");
            return Ok(out);
        }

        for (fi, &(_, _, tok_idx, _)) in self.hot_io.finals.iter().enumerate() {
            let src = ws.norm_a + (tok_idx * HIDDEN_SIZE * 2) as u64;
            self.drv.dtod_async(
                ws.norm_b + (fi * HIDDEN_SIZE * 2) as u64,
                src,
                HIDDEN_SIZE * 2,
                stream,
            )?;
        }

        let nf = self.hot_io.finals.len();
        let all_greedy = self.hot_io.finals.iter().all(|(_, _, _, sr)| sr.temperature <= 1e-5);
        if !all_greedy {
            self.hot_io.temps.clear();
            self.hot_io.top_ps.clear();
            self.hot_io.min_ps.clear();
            self.hot_io.seeds.clear();
            for &(_, _, _, sr) in &self.hot_io.finals {
                self.hot_io.temps.push(sr.temperature);
                self.hot_io.top_ps.push(sr.top_p);
                self.hot_io.min_ps.push(sr.min_p);
                self.hot_io.seeds.push(sr.seed);
            }
            self.htod_async_staged(ws.d_temps, bytemuck::cast_slice(&self.hot_io.temps), stream)?;
            self.htod_async_staged(ws.d_top_ps, bytemuck::cast_slice(&self.hot_io.top_ps), stream)?;
            self.htod_async_staged(ws.d_min_ps, bytemuck::cast_slice(&self.hot_io.min_ps), stream)?;
            self.htod_async_staged(ws.d_seeds, bytemuck::cast_slice(&self.hot_io.seeds), stream)?;
        }
        if use_lm_head_r4_for(nf, self.lm_head_r4 != 0) {
            if all_greedy {
                self.launch_lm_head_fp8_r4_bnb(ws, stream, ws.norm_b, ws.argmax_ids, nf, false)?;
            } else {
                self.launch_lm_head_fp8_r4_bnb_minp(ws, stream, ws.norm_b, ws.argmax_ids, nf, false)?;
            }
        } else if !self.try_launch_fused_lm_head_fp8_tc(ws, stream, ws.norm_b, ws.argmax_ids, nf, all_greedy)? {
            self.run_target_lm_head(ws, stream, ws.norm_b, ws.logits_f32, nf)?;
            if all_greedy {
                self.launch_parallel_argmax(ws, stream, ws.logits_f32, ws.argmax_ids, self.local_vocab as i32, nf)?;
            } else {
                self.launch_gpu_sampler(ws, stream, ws.logits_f32, ws.argmax_ids, nf)?;
            }
        }

        self.drv.dtoh_async(
            self.hot_io.prefill_out_ids.as_mut_bytes(nf),
            ws.argmax_ids,
            stream,
        )?;
        tp_trace!(
            self,
            "prefill_ragged_sync finals={} stream={}",
            nf,
            stream as usize
        );
        self.drv.sync_stream(stream)?;
        let ids = self.hot_io.prefill_out_ids.as_slice(nf);
        for (fi, &(ci, _, _, _)) in self.hot_io.finals.iter().enumerate() {
            out[ci] = Some(ids[fi] as u32);
        }
        tp_trace!(self, "prefill_ragged_done finals={}", nf);
        Ok(out)
    }

    pub fn prefill_full(&mut self, slot: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        let t0 = Instant::now();
        let r = self.prefill_full_inner(slot, tokens);
        TpProfile::record(
            &self.profile.prefill_calls,
            &self.profile.prefill_ns,
            t0.elapsed(),
        );
        self.maybe_profile_periodic("prefill_done");
        r
    }

    fn prefill_full_inner(&mut self, slot: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("empty prompt");
        }
        let chunk = self.opts.max_prefill_chunk.max(64);
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + chunk).min(tokens.len());
            let is_last = end == tokens.len();
            if let Some(logits) = self.prefill_chunk(slot, &tokens[off..end], is_last, false)? {
                return Ok(logits);
            }
            off = end;
        }
        unreachable!()
    }

    fn launch_parallel_argmax(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        logits: CuDevicePtr,
        out_ids: CuDevicePtr,
        vocab: i32,
        m: usize,
    ) -> Result<()> {
        let mut lptr = logits;
        let mut pv = ws.sample_cand_v;
        let mut pi = ws.sample_cand_i;
        let mut v_i32 = vocab;
        let mut m_i32 = m as i32;
        self.drv.launch(
            self.drv.func("nc_argmax_stage1_f32"),
            (64, m as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut lptr),
                kp(&mut pv),
                kp(&mut pi),
                kp(&mut v_i32),
                kp(&mut m_i32),
            ],
        )?;
        if self.sharded_lm_head {
            return self.reduce_lm_head_argmax_tp2(ws, stream, (pv, pi), out_ids, m, 64);
        }
        let mut aptr = out_ids;
        self.drv.launch(
            self.drv.func("nc_argmax_stage2_f32"),
            (m as u32, 1, 1),
            (64, 1, 1),
            0,
            stream,
            &mut [kp(&mut pv), kp(&mut pi), kp(&mut aptr), kp(&mut m_i32)],
        )
    }

    fn launch_lm_head_fp8_r4_bnb(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        x_bf16: CuDevicePtr,
        out_ids: CuDevicePtr,
        m: usize,
        record_stats: bool,
    ) -> Result<()> {
        let (TargetLmHeadW::Fp8Block32 { u8_ptr, sc_ptr }, Some(draft)) =
            (self.target_lm_head, self.draft_lm_head)
        else {
            self.run_target_lm_head(ws, stream, x_bf16, ws.logits_f32, m)?;
            return self.launch_parallel_argmax(ws, stream, ws.logits_f32, out_ids, self.local_vocab as i32, m);
        };
        let mut r0 = 0usize;
        while r0 < m {
            let chunk = (m - r0).min(MAX_MTP_WIN);
            let mut xp = x_bf16 + (r0 * HIDDEN_SIZE * 2) as u64;
            let mut hn = ws.d_ss_h_norms;
            let mut bk = ws.d_bnb_best_keys;
            let mut ccnt = ws.d_q2_cand_cnt;
            let mut st = if record_stats { ws.d_bnb_stats } else { 0u64 };
            let mut mi = chunk as i32;
            self.drv.launch(
                self.drv.func("nc_lm_head_q2_prep"),
                (chunk as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut xp),
                    kp(&mut hn),
                    kp(&mut bk),
                    kp(&mut ccnt),
                    kp(&mut st),
                    kp(&mut mi),
                ],
            )?;

            let mut d4u = draft.u8_ptr;
            let mut d4s = draft.sc_ptr;
            let mut dts = draft.tensor_scale;
            let mut r4p = self.lm_head_r4;
            let mut ub = ws.logits_f32;
            let mut seeds = ws.d_q2_seed_rows;
            let mut v_i32 = self.local_vocab as i32;
            let scan_fn = select_r4_scan_kernel(chunk);
            self.drv.launch(
                self.drv.func(scan_fn),
                (384, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut d4u),
                    kp(&mut d4s),
                    kp(&mut dts),
                    kp(&mut r4p),
                    kp(&mut xp),
                    kp(&mut hn),
                    kp(&mut ub),
                    kp(&mut seeds),
                    kp(&mut v_i32),
                    kp(&mut mi),
                ],
            )?;

            let mut wu = u8_ptr;
            let mut wsc = sc_ptr;
            let mut nseeds = 384i32;
            self.drv.launch(
                self.drv.func("nc_lm_head_q2_eval_seeds"),
                (48, chunk as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut wu),
                    kp(&mut wsc),
                    kp(&mut xp),
                    kp(&mut seeds),
                    kp(&mut bk),
                    kp(&mut nseeds),
                    kp(&mut mi),
                ],
            )?;

            let mut crows = ws.d_q2_cand_rows;
            self.drv.launch(
                self.drv.func("nc_lm_head_q2_filter_ub"),
                (48, chunk as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut ub),
                    kp(&mut bk),
                    kp(&mut crows),
                    kp(&mut ccnt),
                    kp(&mut v_i32),
                    kp(&mut mi),
                ],
            )?;

            self.drv.launch(
                self.drv.func("nc_lm_head_q2_eval_cands"),
                (48, chunk as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut wu),
                    kp(&mut wsc),
                    kp(&mut xp),
                    kp(&mut crows),
                    kp(&mut ccnt),
                    kp(&mut bk),
                    kp(&mut st),
                    kp(&mut v_i32),
                    kp(&mut mi),
                ],
            )?;

            let mut aptr = out_ids + (r0 * 4) as u64;
            if self.sharded_lm_head {
                let mut local_k = ws.tp_lm_local_pairs;
                let mut stripe_i32 = self.lm_head_stripe_rows as i32;
                let mut rank_i32 = self.opts.tp_rank as i32;
                let mut tp_i32 = self.opts.tp_size as i32;
                self.drv.launch(
                    self.drv.func("nc_lm_head_bnb_rekey_tp2"),
                    ((chunk as u32).div_ceil(256).max(1), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut bk),
                        kp(&mut local_k),
                        kp(&mut mi),
                        kp(&mut stripe_i32),
                        kp(&mut rank_i32),
                        kp(&mut tp_i32),
                    ],
                )?;
                self.tp_allgather_lm_u64(
                    stream,
                    ws.tp_lm_gathered_pairs,
                    ws.tp_lm_local_pairs,
                    chunk,
                )?;
                let mut g_k = ws.tp_lm_gathered_pairs;
                self.drv.launch(
                    self.drv.func("nc_lm_head_bnb_reduce_tp2"),
                    ((chunk as u32).div_ceil(256).max(1), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [kp(&mut g_k), kp(&mut aptr), kp(&mut mi), kp(&mut tp_i32)],
                )?;
            } else {
                self.drv.launch(
                    self.drv.func("nc_lm_head_bnb_finalize"),
                    (1, 1, 1),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut [kp(&mut bk), kp(&mut aptr), kp(&mut mi)],
                )?;
            }
            r0 += chunk;
        }
        Ok(())
    }

    fn try_launch_fused_lm_head_fp8_tc(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        x_bf16: CuDevicePtr,
        out_ids: CuDevicePtr,
        m: usize,
        greedy: bool,
    ) -> Result<bool> {
        let TargetLmHeadW::Fp8Block32 { u8_ptr, sc_ptr } = self.target_lm_head else {
            return Ok(false);
        };
        if !self.tuning.use_fused_lm_head_tc || m < self.tuning.lm_head_cublas_min_m {
            return Ok(false);
        }
        let Some((fused_fn, num_cands)) = select_lm_head_fp8_tc_fused_kernel(m, greedy) else {
            return Ok(false);
        };
        let mut u8p = u8_ptr;
        let mut scp = sc_ptr;
        let mut xp = x_bf16;
        let mut cv = ws.sample_cand_v;
        let mut ci = ws.sample_cand_i;
        let mut ni = self.local_vocab as i32;
        let mut ki = HIDDEN_SIZE as i32;
        let mut mi = m as i32;
        let num_cands = if self.tuning.use_pq_lm_head_tc
            && let Some((pq_fn, pq_cands)) = select_lm_head_fp8_tc_pq_kernel(m, greedy)
        {
            let mut x_fp8 = ws.act_fp4_u8;
            let mut x_sc = ws.act_fp4_sc;
            self.drv.launch(
                self.drv.func("nc_quant_x_bf16_to_fp8_blk32"),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut xp),
                    kp(&mut x_fp8),
                    kp(&mut x_sc),
                    kp(&mut ki),
                    kp(&mut mi),
                ],
            )?;
            self.drv.launch(
                self.drv.func(pq_fn),
                (144, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut u8p),
                    kp(&mut scp),
                    kp(&mut x_fp8),
                    kp(&mut x_sc),
                    kp(&mut cv),
                    kp(&mut ci),
                    kp(&mut ni),
                    kp(&mut ki),
                    kp(&mut mi),
                ],
            )?;
            pq_cands
        } else {
            self.drv.launch(
                self.drv.func(fused_fn),
                (192, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut u8p),
                    kp(&mut scp),
                    kp(&mut xp),
                    kp(&mut cv),
                    kp(&mut ci),
                    kp(&mut ni),
                    kp(&mut ki),
                    kp(&mut mi),
                ],
            )?;
            num_cands
        };
        let mut nc = num_cands;
        let mut aptr = out_ids;
        if greedy {
            if self.sharded_lm_head {
                return self
                    .reduce_lm_head_argmax_tp2(ws, stream, (cv, ci), out_ids, m, num_cands as usize)
                    .map(|()| true);
            }
            self.drv.launch(
                self.drv.func("nc_argmax_stage2_n"),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut cv),
                    kp(&mut ci),
                    kp(&mut aptr),
                    kp(&mut mi),
                    kp(&mut nc),
                ],
            )?;
        } else if self.sharded_lm_head {
            self.reduce_lm_head_topk_tp2(ws, stream, cv, ci, m, num_cands as usize)?;
            let mut dt = ws.d_temps;
            let mut dtp = ws.d_top_ps;
            let mut dmp = ws.d_min_ps;
            let mut ds = ws.d_seeds;
            self.drv.launch(
                self.drv.func("nc_sample_stage2_256"),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut cv),
                    kp(&mut ci),
                    kp(&mut dt),
                    kp(&mut dtp),
                    kp(&mut dmp),
                    kp(&mut ds),
                    kp(&mut aptr),
                    kp(&mut mi),
                ],
            )?;
        } else {
            let mut dt = ws.d_temps;
            let mut dtp = ws.d_top_ps;
            let mut dmp = ws.d_min_ps;
            let mut ds = ws.d_seeds;
            self.drv.launch(
                self.drv.func("nc_sample_stage2_n"),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut cv),
                    kp(&mut ci),
                    kp(&mut dt),
                    kp(&mut dtp),
                    kp(&mut dmp),
                    kp(&mut ds),
                    kp(&mut aptr),
                    kp(&mut mi),
                    kp(&mut nc),
                ],
            )?;
        }
        Ok(true)
    }

    fn launch_lm_head_fp8_r4_minp_chunk(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        x_bf16: CuDevicePtr,
        r0: usize,
        chunk: usize,
        record_stats: bool,
    ) -> Result<bool> {
        let (TargetLmHeadW::Fp8Block32 { u8_ptr, sc_ptr }, Some(draft)) =
            (self.target_lm_head, self.draft_lm_head)
        else {
            return Ok(false);
        };
        let mut xp = x_bf16 + (r0 * HIDDEN_SIZE * 2) as u64;
        let mut hn = ws.d_ss_h_norms;
        let mut bk = ws.d_bnb_best_keys;
        let mut ccnt = ws.d_q2_cand_cnt;
        let mut st = if record_stats { ws.d_bnb_stats } else { 0u64 };
        let mut mi = chunk as i32;
        self.drv.launch(
            self.drv.func("nc_lm_head_q2_prep"),
            (chunk as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut xp),
                kp(&mut hn),
                kp(&mut bk),
                kp(&mut ccnt),
                kp(&mut st),
                kp(&mut mi),
            ],
        )?;

        let mut d4u = draft.u8_ptr;
        let mut d4s = draft.sc_ptr;
        let mut dts = draft.tensor_scale;
        let mut r4p = self.lm_head_r4;
        let mut ub = ws.logits_f32;
        let mut seeds = ws.d_q2_seed_rows;
        let mut v_i32 = self.local_vocab as i32;
        let scan_fn = select_r4_scan_kernel(chunk);
        self.drv.launch(
            self.drv.func(scan_fn),
            (384, 1, 1),
            (128, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut d4u),
                kp(&mut d4s),
                kp(&mut dts),
                kp(&mut r4p),
                kp(&mut xp),
                kp(&mut hn),
                kp(&mut ub),
                kp(&mut seeds),
                kp(&mut v_i32),
                kp(&mut mi),
            ],
        )?;

        let mut wu = u8_ptr;
        let mut wsc = sc_ptr;
        let mut nseeds = 384i32;
        self.drv.launch(
            self.drv.func("nc_lm_head_q2_eval_seeds"),
            (48, chunk as u32, 1),
            (128, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut wu),
                kp(&mut wsc),
                kp(&mut xp),
                kp(&mut seeds),
                kp(&mut bk),
                kp(&mut nseeds),
                kp(&mut mi),
            ],
        )?;

        let mut dt = ws.d_temps + (r0 * 4) as u64;
        let mut dtp = ws.d_top_ps + (r0 * 4) as u64;
        let mut dmp = ws.d_min_ps + (r0 * 4) as u64;
        let mut crows = ws.d_q2_cand_rows;
        let filter_fn = if self.tuning.use_sparse_minp {
            "nc_lm_head_r4_filter_minp_sparse"
        } else {
            "nc_lm_head_r4_filter_minp"
        };
        self.drv.launch(
            self.drv.func(filter_fn),
            (48, chunk as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut ub),
                kp(&mut bk),
                kp(&mut dt),
                kp(&mut dtp),
                kp(&mut dmp),
                kp(&mut crows),
                kp(&mut ccnt),
                kp(&mut v_i32),
                kp(&mut mi),
            ],
        )?;

        self.drv.launch(
            self.drv.func("nc_lm_head_r4_eval_minp_cands"),
            (48, chunk as u32, 1),
            (128, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut wu),
                kp(&mut wsc),
                kp(&mut xp),
                kp(&mut crows),
                kp(&mut ccnt),
                kp(&mut ub),
                kp(&mut st),
                kp(&mut v_i32),
                kp(&mut mi),
            ],
        )?;

        let mut cv = ws.sample_cand_v;
        let mut ci = ws.sample_cand_i;
        let top4_fn = if self.tuning.use_sparse_minp {
            "nc_sample_sparse_cands_top4"
        } else {
            "nc_sample_stage1_top4"
        };
        if self.tuning.use_sparse_minp {
            self.drv.launch(
                self.drv.func(top4_fn),
                (64, chunk as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut ub),
                    kp(&mut crows),
                    kp(&mut ccnt),
                    kp(&mut cv),
                    kp(&mut ci),
                    kp(&mut v_i32),
                    kp(&mut mi),
                ],
            )?;
        } else {
            self.drv.launch(
                self.drv.func(top4_fn),
                (64, chunk as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut ub),
                    kp(&mut cv),
                    kp(&mut ci),
                    kp(&mut v_i32),
                    kp(&mut mi),
                ],
            )?;
        }
        if self.sharded_lm_head {
            self.reduce_lm_head_topk_tp2(ws, stream, cv, ci, chunk, 256)?;
        }
        Ok(true)
    }

    fn launch_lm_head_fp8_r4_bnb_minp(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        x_bf16: CuDevicePtr,
        out_ids: CuDevicePtr,
        m: usize,
        record_stats: bool,
    ) -> Result<()> {
        let mut r0 = 0usize;
        while r0 < m {
            let chunk = (m - r0).min(MAX_MTP_WIN);
            if !self.launch_lm_head_fp8_r4_minp_chunk(ws, stream, x_bf16, r0, chunk, record_stats)? {
                self.run_target_lm_head(ws, stream, x_bf16, ws.logits_f32, m)?;
                return self.launch_gpu_sampler(ws, stream, ws.logits_f32, out_ids, m);
            }
            let mut cv = ws.sample_cand_v;
            let mut ci = ws.sample_cand_i;
            let mut dt = ws.d_temps + (r0 * 4) as u64;
            let mut dtp = ws.d_top_ps + (r0 * 4) as u64;
            let mut dmp = ws.d_min_ps + (r0 * 4) as u64;
            let mut ds = ws.d_seeds + (r0 * 8) as u64;
            let mut aptr = out_ids + (r0 * 4) as u64;
            let mut mi = chunk as i32;
            self.drv.launch(
                self.drv.func("nc_sample_stage2_256"),
                (chunk as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut cv),
                    kp(&mut ci),
                    kp(&mut dt),
                    kp(&mut dtp),
                    kp(&mut dmp),
                    kp(&mut ds),
                    kp(&mut aptr),
                    kp(&mut mi),
                ],
            )?;
            r0 += chunk;
        }
        Ok(())
    }

    pub fn check_bnb_lm_head_parity(&self) -> Result<(u32, u32, u32, u32, f64)> {
        let ws = &self.decode_ws;
        let stream = self.drv.main_stream;
        self.run_target_lm_head(ws, stream, ws.norm_a, ws.logits_f32, 1)?;
        self.launch_parallel_argmax(ws, stream, ws.logits_f32, ws.argmax_ids, self.local_vocab as i32, 1)?;
        let mut full_id = [0i32; 1];
        self.drv.dtoh_async(bytemuck::cast_slice_mut(&mut full_id), ws.argmax_ids, stream)?;
        self.drv.sync_stream(stream)?;

        self.launch_lm_head_fp8_r4_bnb(ws, stream, ws.norm_a, ws.argmax_ids, 1, true)?;
        let mut bnb_id = [0i32; 1];
        let mut stats = [0u32; 2];
        let mut moe_mid_u16 = vec![0u16; MOE_TOP_K * self.geo.moe_expert_hidden_dim];
        self.drv.dtoh_async(bytemuck::cast_slice_mut(&mut bnb_id), ws.argmax_ids, stream)?;
        self.drv.dtoh_async(bytemuck::cast_slice_mut(&mut stats), ws.d_bnb_stats, stream)?;
        self.drv.dtoh_async(bytemuck::cast_slice_mut(&mut moe_mid_u16), ws.moe_mid, stream)?;
        self.drv.sync_stream(stream)?;
        let zeros = moe_mid_u16.iter().filter(|&&v| (v & 0x7FFF) == 0).count();
        let zero_pct = 100.0 * (zeros as f64) / (moe_mid_u16.len() as f64);
        Ok((full_id[0] as u32, bnb_id[0] as u32, stats[0], stats[1], zero_pct))
    }

    fn launch_gpu_sampler(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        logits: CuDevicePtr,
        out_ids: CuDevicePtr,
        m: usize,
    ) -> Result<()> {
        let mut lptr = logits;
        let mut cv = ws.sample_cand_v;
        let mut ci = ws.sample_cand_i;
        let mut v_i32 = self.local_vocab as i32;
        let mut m_i32 = m as i32;
        self.drv.launch(
            self.drv.func("nc_sample_stage1_top4"),
            (64, m as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut lptr),
                kp(&mut cv),
                kp(&mut ci),
                kp(&mut v_i32),
                kp(&mut m_i32),
            ],
        )?;
        if self.sharded_lm_head {
            self.reduce_lm_head_topk_tp2(ws, stream, cv, ci, m, 256)?;
        }
        let mut dt = ws.d_temps;
        let mut dtp = ws.d_top_ps;
        let mut dmp = ws.d_min_ps;
        let mut ds = ws.d_seeds;
        let mut aptr = out_ids;
        self.drv.launch(
            self.drv.func("nc_sample_stage2_256"),
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut cv),
                kp(&mut ci),
                kp(&mut dt),
                kp(&mut dtp),
                kp(&mut dmp),
                kp(&mut ds),
                kp(&mut aptr),
                kp(&mut m_i32),
            ],
        )
    }

    pub fn decode_batch_gpu(
        &mut self,
        slot_tokens: &[(usize, u32)],
        samples: Option<&[GpuSampleReq]>,
        use_decode_stream: bool,
    ) -> Result<Vec<u32>> {
        let t0 = Instant::now();
        let r = self.decode_batch_gpu_inner(slot_tokens, samples, use_decode_stream);
        TpProfile::record(&self.profile.decode_steps, &self.profile.decode_ns, t0.elapsed());
        self.maybe_profile_periodic("decode");
        r
    }

    fn decode_batch_gpu_inner(
        &mut self,
        slot_tokens: &[(usize, u32)],
        samples: Option<&[GpuSampleReq]>,
        use_decode_stream: bool,
    ) -> Result<Vec<u32>> {
        let b = slot_tokens.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        let greedy = samples.is_none();
        let on_split = use_decode_stream && self.active_ladder.is_split();
        let stream = if on_split {
            self.green_pairs
                .get(self.active_ladder.label())
                .map(|p| p.decode_stream)
                .unwrap_or(self.drv.main_stream)
        } else {
            self.drv.main_stream
        };
        tp_trace!(
            self,
            "decode_batch_stream b={} greedy={} use_decode_stream={} on_split={} active={} stream={} async={}",
            b,
            greedy,
            use_decode_stream,
            on_split,
            self.active_ladder.label(),
            stream as usize,
            self.async_prefill.is_some()
        );

        self.hot_io.tok_i32.clear();
        self.hot_io.slot_i32.clear();
        self.hot_io.pos_i32.clear();
        self.hot_io.seq_starts.clear();
        self.hot_io.seq_slots.clear();
        let mut max_pos = 0usize;

        for (i, &(slot, tok)) in slot_tokens.iter().enumerate() {
            let pos = self.slots[slot].seq_len;
            self.ensure_slot_pages(slot, pos + 1, stream)?;
            self.hot_io.tok_i32.push(tok as i32);
            self.hot_io.slot_i32.push(slot as i32);
            self.hot_io.pos_i32.push(pos as i32);
            self.hot_io.seq_starts.push(i as i32);
            self.hot_io.seq_slots.push(slot as i32);
            max_pos = max_pos.max(pos);
        }
        self.hot_io.seq_starts.push(b as i32);

        let ws_ptr = &self.decode_ws as *const ScratchArena;
        let d_meta_base = self.decode_ws.d_meta_base;
        let d_sample_base = self.decode_ws.d_sample_base;
        let d_argmax_ids = self.decode_ws.argmax_ids;
        let max_score_stride = self.decode_ws.max_score_stride;
        self.hot_io.write_fixed_meta_from_scratch();
        self.htod_async_staged(d_meta_base, &self.hot_io.meta_fixed, stream)?;
        if let Some(reqs) = samples {
            self.hot_io.temps.clear();
            self.hot_io.top_ps.clear();
            self.hot_io.min_ps.clear();
            self.hot_io.seeds.clear();
            for r in reqs {
                self.hot_io.temps.push(r.temperature);
                self.hot_io.top_ps.push(r.top_p);
                self.hot_io.min_ps.push(r.min_p);
                self.hot_io.seeds.push(r.seed);
            }
            self.hot_io.write_fixed_samples_from_scratch();
            self.htod_async_staged(d_sample_base, &self.hot_io.sample_fixed, stream)?;
        }

        let score_bucket = bucket_score_stride(max_pos, PAGE_TOKENS, DSA_INDEXER_TOPK, max_score_stride);
        let graph_ok = self.opts.cuda_graphs_enabled && !on_split && b <= self.tuning.max_graph_b;
        let gkey = (b, greedy, score_bucket);
        tp_trace!(
            self,
            "decode_batch_graph_plan b={} max_pos={} score_bucket={:?} graph_ok={} cached={} graphs={}",
            b,
            max_pos,
            score_bucket,
            graph_ok,
            self.graph_decode_batch.contains_key(&gkey),
            self.graph_decode_batch.len()
        );
        if graph_ok {
            if let Some(&exec) = self.graph_decode_batch.get(&gkey) {
                tp_trace!(self, "decode_graph_hit b={} stream={}", b, stream as usize);
                self.drv.launch_graph(exec.0, stream)?;
            } else if self.graph_decode_batch.len() < MAX_DECODE_GRAPHS {
                tp_trace!(
                    self,
                    "decode_graph_capture sync_begin b={} stream={} async={}",
                    b,
                    stream as usize,
                    self.async_prefill.is_some()
                );
                self.drv.sync_stream(stream)?;
                tp_trace!(
                    self,
                    "decode_graph_capture sync_end b={} stream={} async={}",
                    b,
                    stream as usize,
                    self.async_prefill.is_some()
                );
                let begin_ok = self.drv.begin_capture(stream).is_ok();
                tp_trace!(
                    self,
                    "decode_graph_capture begin_ok={} b={} stream={}",
                    begin_ok,
                    b,
                    stream as usize
                );
                if begin_ok {
                    let body_res = self.run_decode_batch_body(ws_ptr, stream, b, max_pos, greedy, score_bucket);
                    tp_trace!(
                        self,
                        "decode_graph_capture body_done b={} ok={}",
                        b,
                        body_res.is_ok()
                    );
                    match (body_res, self.drv.end_capture_instantiate(stream)) {
                        (Ok(()), Ok(exec)) => {
                            self.graph_decode_batch.insert(gkey, GraphExec(exec));
                            tp_trace!(self, "decode_graph_capture launch_new b={} stream={}", b, stream as usize);
                            self.drv.launch_graph(exec, stream)?;
                        }
                        (body_res, exec_res) => {
                            tp_trace!(
                                self,
                                "decode_graph_capture fallback b={} body_ok={} exec_ok={}",
                                b,
                                body_res.is_ok(),
                                exec_res.is_ok()
                            );
                            if body_res.is_ok() {
                                self.run_decode_batch_body(ws_ptr, stream, b, max_pos, greedy, score_bucket)?;
                            } else {
                                body_res?;
                            }
                        }
                    }
                } else {
                    tp_trace!(self, "decode_graph_capture begin_failed_fallback b={}", b);
                    self.run_decode_batch_body(ws_ptr, stream, b, max_pos, greedy, score_bucket)?;
                }
            } else {
                tp_trace!(self, "decode_graph_limit_fallback b={}", b);
                self.run_decode_batch_body(ws_ptr, stream, b, max_pos, greedy, None)?;
            }
        } else {
            tp_trace!(self, "decode_body_plain b={} stream={}", b, stream as usize);
            self.run_decode_batch_body(ws_ptr, stream, b, max_pos, greedy, None)?;
        }

        for &(slot, _) in slot_tokens {
            self.slots[slot].seq_len += 1;
        }
        self.drv.dtoh_async(
            self.hot_io.decode_out_ids.as_mut_bytes(b),
            d_argmax_ids,
            stream,
        )?;
        tp_trace!(
            self,
            "decode_batch_sync_begin b={} stream={} async={}",
            b,
            stream as usize,
            self.async_prefill.is_some()
        );
        self.drv.sync_stream(stream)?;
        tp_trace!(
            self,
            "decode_batch_sync_end b={} stream={} async={}",
            b,
            stream as usize,
            self.async_prefill.is_some()
        );
        Ok(self
            .hot_io
            .decode_out_ids
            .as_slice(b)
            .iter()
            .map(|&x| x as u32)
            .collect())
    }

    fn run_decode_batch_body(
        &self,
        ws_ptr: *const ScratchArena,
        stream: CuStream,
        b: usize,
        max_pos: usize,
        greedy: bool,
        score_stride_override: Option<usize>,
    ) -> Result<()> {
        let ws = unsafe { &*ws_ptr };
        self.run_40_blocks(
            ws_ptr,
            stream,
            ForwardBatch {
                m: b,
                num_seqs: b,
                max_pos,
                capture_ssm_snaps: false,
                snap_stride: 0,
                score_stride_override,
            },
        )?;
        let mut sp = self.slot_last_hidden;
        let mut na = ws.norm_a;
        let mut ds = ws.d_tok_slots;
        let mut off0 = 0i32;
        let mut to_slot = 1i32;
        self.drv.launch(
            self.drv.func("nc_copy_slot_hidden"),
            (b as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut sp),
                kp(&mut na),
                kp(&mut ds),
                kp(&mut off0),
                kp(&mut to_slot),
            ],
        )?;
        if use_lm_head_r4_for(b, self.lm_head_r4 != 0) {
            if greedy {
                self.launch_lm_head_fp8_r4_bnb(ws, stream, ws.norm_a, ws.argmax_ids, b, false)
            } else {
                self.launch_lm_head_fp8_r4_bnb_minp(ws, stream, ws.norm_a, ws.argmax_ids, b, false)
            }
        } else if self.try_launch_fused_lm_head_fp8_tc(ws, stream, ws.norm_a, ws.argmax_ids, b, greedy)? {
            Ok(())
        } else {
            self.run_target_lm_head(ws, stream, ws.norm_a, ws.logits_f32, b)?;
            if greedy {
                self.launch_parallel_argmax(ws, stream, ws.logits_f32, ws.argmax_ids, self.local_vocab as i32, b)
            } else {
                self.launch_gpu_sampler(ws, stream, ws.logits_f32, ws.argmax_ids, b)
            }
        }
    }

    pub fn decode_batch_greedy(
        &mut self,
        slot_tokens: &[(usize, u32)],
        use_decode_stream: bool,
    ) -> Result<Vec<u32>> {
        self.decode_batch_gpu(slot_tokens, None, use_decode_stream)
    }

    pub fn decode_speculative_mtp_c1_gpu(
        &mut self,
        slot: usize,
        cur_token: u32,
        sample: Option<GpuSampleReq>,
    ) -> Result<SpecDecodeOutcome> {
        let t0 = Instant::now();
        let r = self.decode_speculative_mtp_c1_gpu_inner(slot, cur_token, sample);
        TpProfile::record(&self.profile.mtp_steps, &self.profile.mtp_ns, t0.elapsed());
        self.maybe_profile_periodic("mtp_decode");
        r
    }

    fn decode_speculative_mtp_c1_gpu_inner(
        &mut self,
        slot: usize,
        cur_token: u32,
        sample: Option<GpuSampleReq>,
    ) -> Result<SpecDecodeOutcome> {
        let start_pos = self.slots[slot].seq_len;
        if self.mtp.is_none()
            || !self.opts.mtp_enabled
            || self.tuning.gdp_state_bf16
            || (start_pos > 1 && self.slots[slot].mtp_kv_len == 0)
        {
            tp_trace!(
                self,
                "mtp_fallback slot={} start_pos={} has_sample={} mtp_kv_len={} active={}",
                slot,
                start_pos,
                sample.is_some(),
                self.slots[slot].mtp_kv_len,
                self.active_ladder.label()
            );
            let next = if let Some(sr) = sample {
                self.decode_batch_gpu(&[(slot, cur_token)], Some(&[sr]), true)?[0]
            } else {
                self.decode_batch_greedy(&[(slot, cur_token)], true)?[0]
            };
            return Ok(SpecDecodeOutcome {
                accepted_tokens: vec![next],
                proposed_drafts: 0,
                accepted_drafts: 0,
            });
        }

        let greedy = sample.is_none();
        let on_split = self.active_ladder.is_split();
        let stream = if on_split {
            self.green_pairs
                .get(self.active_ladder.label())
                .map(|p| p.decode_stream)
                .unwrap_or(self.drv.main_stream)
        } else {
            self.drv.main_stream
        };

        let step_t0 = Instant::now();
        let depth = self.choose_mtp_depth(slot);
        self.profile.mtp_depth_counts[depth - 1].fetch_add(1, Ordering::Relaxed);
        let w = 1 + depth;
        tp_trace!(
            self,
            "mtp_begin slot={} start_pos={} depth={} greedy={} stream={} on_split={} active={} async={}",
            slot,
            start_pos,
            depth,
            greedy,
            stream as usize,
            on_split,
            self.active_ladder.label(),
            self.async_prefill.is_some()
        );
        self.ensure_slot_pages(slot, start_pos + w, stream)?;

        let mut win_pos = [0i32; MAX_MTP_WIN];
        let mut mtp_pos = [0i32; MAX_MTP_DEPTH];
        for (i, item) in win_pos.iter_mut().enumerate().take(w) {
            *item = (start_pos + i) as i32;
        }
        for (k, item) in mtp_pos.iter_mut().enumerate().take(depth) {
            *item = (start_pos.saturating_sub(1) + k) as i32;
        }
        self.hot_io.tok_i32.clear();
        self.hot_io.tok_i32.push(cur_token as i32);
        self.hot_io.slot_i32.clear();
        self.hot_io.slot_i32.resize(w, slot as i32);
        self.hot_io.pos_i32.clear();
        self.hot_io.pos_i32.extend_from_slice(&win_pos[..w]);
        self.hot_io.seq_starts.clear();
        self.hot_io.seq_starts.push(0);
        self.hot_io.seq_starts.push(w as i32);
        self.hot_io.seq_slots.clear();
        self.hot_io.seq_slots.push(slot as i32);
        self.hot_io.write_fixed_meta_from_scratch();

        let ws_ptr = &self.decode_ws as *const ScratchArena;
        let d_meta_base = self.decode_ws.d_meta_base;
        let d_sample_base = self.decode_ws.d_sample_base;
        let d_spec_accepted = self.decode_ws.d_spec_accepted;
        let d_tok_ids = self.decode_ws.d_tok_ids;
        let d_argmax_ids = self.decode_ws.argmax_ids;
        let max_score_stride = self.decode_ws.max_score_stride;
        let use_spec = !greedy && self.tuning.use_spec_sample;
        let mtp_pos_bytes: &[u8] = bytemuck::cast_slice(&mtp_pos[..depth]);
        self.hot_io.meta_fixed[META_FIXED_MTP_POS_OFF..META_FIXED_MTP_POS_OFF + mtp_pos_bytes.len()]
            .copy_from_slice(mtp_pos_bytes);
        self.htod_async_staged(
            d_meta_base,
            &self.hot_io.meta_fixed[..META_FIXED_MTP_POS_OFF + mtp_pos_bytes.len()],
            stream,
        )?;
        if let Some(sr) = sample {
            self.hot_io.temps.clear();
            self.hot_io.temps.resize(w, sr.temperature);
            self.hot_io.top_ps.clear();
            self.hot_io.top_ps.resize(w, sr.top_p);
            self.hot_io.min_ps.clear();
            self.hot_io.min_ps.resize(w, sr.min_p);
            self.hot_io.seeds.clear();
            let mut s_rng = sr.seed;
            for _ in 0..w {
                self.hot_io.seeds.push(s_rng);
                s_rng = s_rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            }
            self.hot_io.write_fixed_samples_from_scratch();
            if use_spec {
                let mut draft_seeds = [0u64; MAX_MTP_DEPTH];
                let mut d_rng = sr.seed ^ 0xA5A5_5A5A_1234_5678u64;
                for item in draft_seeds.iter_mut().take(depth) {
                    *item = d_rng;
                    d_rng = d_rng.wrapping_add(0xD1B5_4A32_D192_ED03u64);
                }
                let ds_bytes: &[u8] = bytemuck::cast_slice(&draft_seeds[..depth]);
                self.hot_io.sample_fixed
                    [SAMPLE_FIXED_DRAFT_SEEDS_OFF..SAMPLE_FIXED_DRAFT_SEEDS_OFF + ds_bytes.len()]
                    .copy_from_slice(ds_bytes);
                self.htod_async_staged(
                    d_sample_base,
                    &self.hot_io.sample_fixed[..SAMPLE_FIXED_DRAFT_SEEDS_OFF + ds_bytes.len()],
                    stream,
                )?;
            } else {
                self.htod_async_staged(
                    d_sample_base,
                    &self.hot_io.sample_fixed[..SAMPLE_FIXED_TOTAL_BYTES],
                    stream,
                )?;
            }
        }

        let max_pos = start_pos + w - 1;
        let score_bucket = bucket_score_stride(max_pos, PAGE_TOKENS, DSA_INDEXER_TOPK, max_score_stride);
        let graph_ok = self.opts.cuda_graphs_enabled && !on_split && depth <= MAX_MTP_DEPTH;
        let gkey = MtpGraphKey {
            depth,
            greedy,
            draft_vocab: self
                .tuning
                .draft_shortlist_override
                .unwrap_or(self.opts.draft_shortlist_vocab)
                .clamp(4096, VOCAB_SIZE as i32),
            draft_fp8: self.opts.mtp_use_fp8_lm_head,
            score_bucket,
        };
        let mut captured_now = false;
        tp_trace!(
            self,
            "mtp_graph_plan slot={} depth={} greedy={} max_pos={} score_bucket={:?} graph_ok={} cached={} graphs={} use_spec={}",
            slot,
            depth,
            greedy,
            max_pos,
            score_bucket,
            graph_ok,
            self.graph_mtp.contains_key(&gkey),
            self.graph_mtp.len(),
            use_spec
        );
        if graph_ok {
            if let Some(&exec) = self.graph_mtp.get(&gkey) {
                tp_trace!(self, "mtp_graph_hit slot={} depth={} stream={}", slot, depth, stream as usize);
                self.drv.launch_graph(exec.0, stream)?;
            } else if self.graph_mtp.len() < MAX_MTP_GRAPHS {
                captured_now = true;
                tp_trace!(
                    self,
                    "mtp_graph_capture_sync_begin slot={} depth={} stream={} async={}",
                    slot,
                    depth,
                    stream as usize,
                    self.async_prefill.is_some()
                );
                self.drv.sync_stream(stream)?;
                tp_trace!(
                    self,
                    "mtp_graph_capture_sync_end slot={} depth={} stream={} async={}",
                    slot,
                    depth,
                    stream as usize,
                    self.async_prefill.is_some()
                );
                let begin_ok = self.drv.begin_capture(stream).is_ok();
                tp_trace!(
                    self,
                    "mtp_graph_capture begin_ok={} slot={} depth={} stream={}",
                    begin_ok,
                    slot,
                    depth,
                    stream as usize
                );
                if begin_ok {
                    let body_res = self.run_mtp_draft_and_verify_body(ws_ptr, stream, depth, max_pos, greedy, score_bucket);
                    match (body_res, self.drv.end_capture_instantiate(stream)) {
                        (Ok(()), Ok(exec)) => {
                            self.graph_mtp.insert(gkey, GraphExec(exec));
                            tp_trace!(
                                self,
                                "mtp_graph_capture launch_new slot={} depth={} stream={}",
                                slot,
                                depth,
                                stream as usize
                            );
                            self.drv.launch_graph(exec, stream)?;
                        }
                        _ => {
                            tp_trace!(
                                self,
                                "mtp_graph_capture fallback slot={} depth={}",
                                slot,
                                depth
                            );
                            self.run_mtp_draft_and_verify_body(ws_ptr, stream, depth, max_pos, greedy, score_bucket)?;
                        }
                    }
                } else {
                    tp_trace!(self, "mtp_graph_capture begin_failed_fallback slot={}", slot);
                    self.run_mtp_draft_and_verify_body(ws_ptr, stream, depth, max_pos, greedy, score_bucket)?;
                }
            } else {
                tp_trace!(self, "mtp_graph_limit_fallback slot={} depth={}", slot, depth);
                self.run_mtp_draft_and_verify_body(ws_ptr, stream, depth, max_pos, greedy, None)?;
            }
        } else {
            tp_trace!(self, "mtp_body_plain slot={} depth={} stream={}", slot, depth, stream as usize);
            self.run_mtp_draft_and_verify_body(ws_ptr, stream, depth, max_pos, greedy, None)?;
        }

        self.drv.dtoh_async(
            self.hot_io.mtp_win_toks.as_mut_bytes(w),
            d_tok_ids,
            stream,
        )?;
        self.drv.dtoh_async(
            self.hot_io.mtp_target_ids.as_mut_bytes(w),
            d_argmax_ids,
            stream,
        )?;
        if use_spec {
            self.drv.dtoh_async(
                self.hot_io.mtp_spec_acc.as_mut_bytes(depth),
                d_spec_accepted,
                stream,
            )?;
        }
        tp_trace!(
            self,
            "mtp_sync_begin slot={} depth={} stream={} async={}",
            slot,
            depth,
            stream as usize,
            self.async_prefill.is_some()
        );
        self.drv.sync_stream(stream)?;
        tp_trace!(
            self,
            "mtp_sync_end slot={} depth={} stream={} async={}",
            slot,
            depth,
            stream as usize,
            self.async_prefill.is_some()
        );

        let win_slice = self.hot_io.mtp_win_toks.as_slice(w);
        let tgt_slice = self.hot_io.mtp_target_ids.as_slice(w);
        let mut accepted = Vec::with_capacity(w);
        accepted.push(tgt_slice[0] as u32);
        let mut accepted_drafts = 0usize;
        if use_spec {
            let acc_flags = self.hot_io.mtp_spec_acc.as_slice(depth);
            for (k, &flag) in acc_flags.iter().enumerate() {
                if flag != 0 {
                    accepted_drafts += 1;
                    accepted.push(tgt_slice[k + 1] as u32);
                } else {
                    break;
                }
            }
        } else {
            for k in 0..depth {
                if tgt_slice[k] == win_slice[k + 1] {
                    accepted_drafts += 1;
                    accepted.push(tgt_slice[k + 1] as u32);
                } else {
                    break;
                }
            }
        }
        let inputs_committed = 1 + accepted_drafts;
        tp_trace!(
            self,
            "mtp_end slot={} depth={} accepted_drafts={} inputs_committed={} accepted={:?}",
            slot,
            depth,
            accepted_drafts,
            inputs_committed,
            accepted
        );
        let step_ms = step_t0.elapsed().as_secs_f32() * 1000.0;
        if !captured_now && self.opts.tp_size <= 1 {
            if self.mtp_step_ms_warmed[depth - 1] {
                self.mtp_step_ms[depth - 1] = 0.85 * self.mtp_step_ms[depth - 1] + 0.15 * step_ms;
            } else {
                self.mtp_step_ms[depth - 1] = step_ms;
                self.mtp_step_ms_warmed[depth - 1] = true;
            }
        }

        {
            let sl = &mut self.slots[slot];
            let k0_hit = if accepted_drafts >= 1 { 1.0f32 } else { 0.0f32 };
            sl.mtp_ema_k0 = 0.85 * sl.mtp_ema_k0 + 0.15 * k0_hit;
            if depth >= 2 {
                let k1_hit = if accepted_drafts >= 2 { 1.0f32 } else { 0.0f32 };
                sl.mtp_ema_k1 = 0.85 * sl.mtp_ema_k1 + 0.15 * k1_hit;
            }
            sl.mtp_tracker.observe(depth, accepted_drafts, step_ms);
        }

        let norm_a_ptr = self.decode_ws.norm_a;
        self.drv.dtod_async(
            self.slot_last_hidden + (slot * HIDDEN_SIZE * 2) as u64,
            norm_a_ptr + ((inputs_committed - 1) * HIDDEN_SIZE * 2) as u64,
            HIDDEN_SIZE * 2,
            stream,
        )?;

        if accepted_drafts >= 1 {
            let n_acc = accepted_drafts;
            self.hot_io.tok_i32.clear();
            for &t in &accepted[..n_acc] {
                self.hot_io.tok_i32.push(t as i32);
            }
            self.hot_io.slot_i32.clear();
            self.hot_io.slot_i32.resize(n_acc, slot as i32);
            self.hot_io.pos_i32.clear();
            for p in start_pos..start_pos + n_acc {
                self.hot_io.pos_i32.push(p as i32);
            }
            self.hot_io.seq_starts.clear();
            self.hot_io.seq_slots.clear();
            self.hot_io.seq_slots.push(slot as i32);
            self.hot_io.write_fixed_meta_from_scratch();
            // Only tok_ids/tok_slots/tok_pos change; seq_slots[0] already holds `slot`.
            self.htod_async_staged(
                d_meta_base,
                &self.hot_io.meta_fixed[..META_FIXED_SEQ_STARTS_OFF],
                stream,
            )?;
            self.refresh_mtp_kv_from_target_h(&self.decode_ws, n_acc, norm_a_ptr, stream)?;
        }

        let ws = &self.decode_ws;
        if self.tuning.use_gdp_fused {
            let mut saved = self.gdp_replay_buf;
            let mut cslab = self.gdp_conv_slab;
            let mut alogs = self.gdp_a_logs;
            let mut dtb = self.gdp_dt_biases;
            let mut ssm = self.gdp_ssm_slab;
            let mut sslots = ws.d_seq_slots;
            let mut sacc = self.d_small_ints + (inputs_committed * 4) as u64;
            let mut nseq = 1i32;
            let mut sstride = w as i32;
            self.drv.launch(
                self.drv.func("nc_gdp_replay_commit_all32"),
                ((self.geo.gdp_n_v_heads * 2) as u32, GDP_LAYERS as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut saved),
                    kp(&mut cslab),
                    kp(&mut alogs),
                    kp(&mut dtb),
                    kp(&mut ssm),
                    kp(&mut sslots),
                    kp(&mut sacc),
                    kp(&mut nseq),
                    kp(&mut sstride),
                ],
            )?;
        } else if inputs_committed < w {
            let mut snaps = self.gdp_ssm_snaps;
            let mut ssm = self.gdp_ssm_slab;
            let mut sslots = ws.d_seq_slots;
            let mut sacc = self.d_small_ints + (inputs_committed * 4) as u64;
            let mut sstride = w as i32;
            self.drv.launch(
                self.drv.func("nc_gdp_ssm_commit_all32"),
                (self.geo.gdp_n_v_heads as u32, GDP_LAYERS as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut snaps),
                    kp(&mut ssm),
                    kp(&mut sslots),
                    kp(&mut sacc),
                    kp(&mut sstride),
                ],
            )?;
            let mut csnaps = self.gdp_conv_snaps;
            let mut cslab = self.gdp_conv_slab;
            let conv_u4_grid = ((3 * self.geo.gdp_conv_dim) / 8).div_ceil(256) as u32;
            self.drv.launch(
                self.drv.func("nc_gdp_conv_commit_all32"),
                (conv_u4_grid, GDP_LAYERS as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut csnaps),
                    kp(&mut cslab),
                    kp(&mut sslots),
                    kp(&mut sacc),
                    kp(&mut sstride),
                ],
            )?;
        }

        self.slots[slot].seq_len = start_pos + inputs_committed;
        self.mtp_total_steps += 1;
        self.mtp_total_proposed += depth as u64;
        self.mtp_total_accepted_drafts += accepted_drafts as u64;

        Ok(SpecDecodeOutcome {
            accepted_tokens: accepted,
            proposed_drafts: depth,
            accepted_drafts,
        })
    }

    pub fn decode_speculative_mtp_c1(
        &mut self,
        slot: usize,
        cur_token: u32,
        greedy: bool,
        _sample_fn: impl FnMut(&[f32]) -> u32,
    ) -> Result<SpecDecodeOutcome> {
        let req = if greedy {
            None
        } else {
            Some(GpuSampleReq {
                temperature: 0.2,
                top_p: 1.0,
                min_p: 0.005,
                seed: 42,
            })
        };
        self.decode_speculative_mtp_c1_gpu(slot, cur_token, req)
    }

    fn run_mtp_draft_and_verify_body(
        &self,
        ws_ptr: *const ScratchArena,
        stream: CuStream,
        depth: usize,
        max_pos: usize,
        greedy: bool,
        score_stride_override: Option<usize>,
    ) -> Result<()> {
        let ws = unsafe { &*ws_ptr };
        let w = 1 + depth;

        let mut sp = self.slot_last_hidden;
        let mut nb = ws.norm_b;
        let mut ds = ws.d_tok_slots;
        let mut off0 = 0i32;
        let mut to_slot0 = 0i32;
        self.drv.launch(
            self.drv.func("nc_copy_slot_hidden"),
            (1, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut sp),
                kp(&mut nb),
                kp(&mut ds),
                kp(&mut off0),
                kp(&mut to_slot0),
            ],
        )?;

        for k in 0..depth {
            self.run_mtp_one_step_chained(k, max_pos, greedy, score_stride_override, stream)?;
        }

        self.run_40_blocks(
            ws_ptr,
            stream,
            ForwardBatch {
                m: w,
                num_seqs: 1,
                max_pos,
                capture_ssm_snaps: true,
                snap_stride: w,
                score_stride_override,
            },
        )?;

        if !greedy && self.tuning.use_spec_sample {
            let mut cands_ok = false;
            if self.lm_head_r4 != 0 {
                cands_ok = self.launch_lm_head_fp8_r4_minp_chunk(ws, stream, ws.norm_a, 0, w, false)?;
            }
            if !cands_ok {
                self.run_target_lm_head(ws, stream, ws.norm_a, ws.logits_f32, w)?;
                let mut lptr = ws.logits_f32;
                let mut cv = ws.sample_cand_v;
                let mut ci = ws.sample_cand_i;
                let mut v_i32 = self.local_vocab as i32;
                let mut w_i32 = w as i32;
                self.drv.launch(
                    self.drv.func("nc_sample_stage1_top4"),
                    (64, w as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut lptr),
                        kp(&mut cv),
                        kp(&mut ci),
                        kp(&mut v_i32),
                        kp(&mut w_i32),
                    ],
                )?;
                if self.sharded_lm_head {
                    self.reduce_lm_head_topk_tp2(ws, stream, cv, ci, w, 256)?;
                }
            }
            let mut cv = ws.sample_cand_v;
            let mut ci = ws.sample_cand_i;
            let mut dids = ws.d_tok_ids + 4;
            let mut dqp = ws.d_draft_q_probs;
            let mut dqi = ws.d_draft_q_ids;
            let mut dt = ws.d_temps;
            let mut dtp = ws.d_top_ps;
            let mut dmp = ws.d_min_ps;
            let mut ds = ws.d_seeds;
            let mut out_ids = ws.argmax_ids;
            let mut out_acc = ws.d_spec_accepted;
            let mut d_i32 = depth as i32;
            let mut w_i32 = w as i32;
            return self.drv.launch(
                self.drv.func("nc_spec_verify_sample_256"),
                (w as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut cv),
                    kp(&mut ci),
                    kp(&mut dids),
                    kp(&mut dqp),
                    kp(&mut dqi),
                    kp(&mut dt),
                    kp(&mut dtp),
                    kp(&mut dmp),
                    kp(&mut ds),
                    kp(&mut out_ids),
                    kp(&mut out_acc),
                    kp(&mut d_i32),
                    kp(&mut w_i32),
                ],
            );
        }

        if self.lm_head_r4 != 0 {
            if greedy {
                self.launch_lm_head_fp8_r4_bnb(ws, stream, ws.norm_a, ws.argmax_ids, w, false)
            } else {
                self.launch_lm_head_fp8_r4_bnb_minp(ws, stream, ws.norm_a, ws.argmax_ids, w, false)
            }
        } else {
            self.run_target_lm_head(ws, stream, ws.norm_a, ws.logits_f32, w)?;
            if greedy {
                self.launch_parallel_argmax(ws, stream, ws.logits_f32, ws.argmax_ids, self.local_vocab as i32, w)
            } else {
                self.launch_gpu_sampler(ws, stream, ws.logits_f32, ws.argmax_ids, w)
            }
        }
    }

    fn run_mtp_one_step_chained(
        &self,
        tok_idx: usize,
        max_pos: usize,
        greedy: bool,
        score_stride_override: Option<usize>,
        stream: CuStream,
    ) -> Result<()> {
        let mtp = self.mtp.as_ref().context("MTP not loaded")?;
        let ws = &self.decode_ws;

        let mut emb = self.tok_embeddings;
        let mut tids = ws.d_tok_ids;
        let mut tidx = tok_idx as i32;
        let mut e_out = ws.mtp_e;
        let mut m1 = 1i32;
        self.drv.launch(
            self.drv.func("nc_embed_single_at"),
            (1, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [kp(&mut emb), kp(&mut tids), kp(&mut tidx), kp(&mut e_out)],
        )?;

        let mut h_in = ws.norm_b;
        let mut ne = mtp.norm_e;
        let mut nh = mtp.norm_h;
        let mut eh = ws.mtp_eh;
        self.drv.launch(
            self.drv.func("nc_mtp_fuse_eh"),
            (1, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut e_out),
                kp(&mut h_in),
                kp(&mut ne),
                kp(&mut nh),
                kp(&mut eh),
                kp(&mut m1),
            ],
        )?;

        self.dense_linear(ws, stream, &mtp.linear, ws.mtp_eh, ws.mtp_res, 1)?;

        self.launch_rmsnorm(stream, ws.mtp_res, mtp.attn_norm, ws.norm_a, HIDDEN_SIZE, 1)?;
        self.launch_rmsnorm(stream, ws.mtp_res, mtp.moe.shortcut_norm, ws.norm_b, HIDDEN_SIZE, 1)?;

        let mtp_kv = self.mtp_kv_pool.as_ref().unwrap().base_ptr;
        let mtp_idx = self.mtp_idx_pool.as_ref().unwrap().base_ptr;
        let pos_ptr = ws.d_mtp_pos + (tok_idx * 4) as u64;
        self.run_dsa_layer_at_pos(
            ws,
            stream,
            &mtp.dsa,
            DsaCacheView {
                kv_pool: mtp_kv,
                idx_k_pool: mtp_idx,
                pos_ptr,
                kv_is_fp8: false,
                score_stride_override,
            },
            (ws.norm_a, ws.mixer_out),
            (1, 1, max_pos),
        )?;

        let mut res = ws.mtp_res;
        let mut a = ws.mixer_out;
        let mut b_null: CuDevicePtr = 0;
        let mut fnw = mtp.ffn_norm;
        let mut na = ws.norm_a;
        let mut d_i32 = HIDDEN_SIZE as i32;
        let mut eps = nemochonk_core::NORM_EPS;
        self.drv.launch(
            self.drv.func("nc_residual_add_rmsnorm_bf16"),
            (1, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut res),
                kp(&mut a),
                kp(&mut b_null),
                kp(&mut fnw),
                kp(&mut na),
                kp(&mut d_i32),
                kp(&mut m1),
                kp(&mut eps),
            ],
        )?;

        let fused_shared = self.run_latent_moe(ws, stream, &mtp.moe, ws.norm_a, ws.norm_b, 1)?;

        let mut r_out = ws.routed_out;
        let mut s_out = if fused_shared { 0u64 } else { ws.shared_out };
        let mut nout = mtp.norm_out;
        let mut nb = ws.norm_b;
        self.drv.launch(
            self.drv.func("nc_residual_add_rmsnorm_bf16"),
            (1, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut res),
                kp(&mut r_out),
                kp(&mut s_out),
                kp(&mut nout),
                kp(&mut nb),
                kp(&mut d_i32),
                kp(&mut m1),
                kp(&mut eps),
            ],
        )?;

        let draft_v = self
            .tuning
            .draft_shortlist_override
            .unwrap_or(self.opts.draft_shortlist_vocab)
            .clamp(4096, VOCAB_SIZE as i32);
        let dst_tok = ws.d_tok_ids + ((tok_idx + 1) * 4) as u64;
        let sample_vocab = if !self.opts.mtp_use_fp8_lm_head
            && let Some(ref dw) = self.draft_lm_head
        {
            let n_usize = if self.sharded_lm_head {
                compute_draft_shortlist_local(
                    draft_v as usize,
                    dw.rows as usize,
                    self.opts.tp_rank,
                    self.opts.tp_size,
                    self.lm_head_stripe_rows,
                )
            } else {
                (draft_v as usize).min(dw.rows as usize)
            };
            let mut n = n_usize as i32;
            if n > 0 {
                let mut u8p = dw.u8_ptr;
                let mut scp = dw.sc_ptr;
                let mut ts = dw.tensor_scale;
                let mut x = ws.norm_b;
                let mut y = ws.logits_f32;
                let mut k = dw.cols;
                self.drv.launch(
                    self.drv.func("nc_gemv_nvfp4_f32_b1"),
                    ((n as u32).div_ceil(8), 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut u8p),
                        kp(&mut scp),
                        kp(&mut ts),
                        kp(&mut x),
                        kp(&mut y),
                        kp(&mut n),
                        kp(&mut k),
                        kp(&mut m1),
                    ],
                )?;
            }
            n
        } else {
            self.run_target_lm_head(ws, stream, ws.norm_b, ws.logits_f32, 1)?;
            self.local_vocab as i32
        };
        if !greedy && self.tuning.use_spec_sample {
            let mut cv = ws.sample_cand_v;
            let mut ci = ws.sample_cand_i;
            if sample_vocab > 0 {
                let mut lptr = ws.logits_f32;
                let mut v_i32 = sample_vocab;
                self.drv.launch(
                    self.drv.func("nc_sample_stage1_top4"),
                    (64, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut lptr),
                        kp(&mut cv),
                        kp(&mut ci),
                        kp(&mut v_i32),
                        kp(&mut m1),
                    ],
                )?;
                if self.sharded_lm_head {
                    self.reduce_lm_head_topk_tp2(ws, stream, cv, ci, 1, 256)?;
                }
            } else if self.sharded_lm_head {
                let sentinels = [0x7FFF_FFFF_FF7F_FFFFu64; 256];
                self.htod_async_staged(
                    ws.tp_lm_local_pairs,
                    bytemuck::cast_slice(&sentinels),
                    stream,
                )?;
                self.tp_allgather_lm_u64(
                    stream,
                    ws.tp_lm_gathered_pairs,
                    ws.tp_lm_local_pairs,
                    256,
                )?;
                let mut g_p = ws.tp_lm_gathered_pairs;
                let mut tp_i32 = self.opts.tp_size as i32;
                self.drv.launch(
                    self.drv.func("nc_sample_merge_top256_pairs_tp2"),
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut g_p),
                        kp(&mut cv),
                        kp(&mut ci),
                        kp(&mut m1),
                        kp(&mut tp_i32),
                    ],
                )?;
            }
            let mut dt = ws.d_temps + (tok_idx * 4) as u64;
            let mut dtp = ws.d_top_ps + (tok_idx * 4) as u64;
            let mut dmp = ws.d_min_ps + (tok_idx * 4) as u64;
            let mut dsd = ws.d_draft_seeds + (tok_idx * 8) as u64;
            let mut out_id = dst_tok;
            let mut out_qp_tok: CuDevicePtr = 0;
            let mut out_qp = ws.d_draft_q_probs + (tok_idx * 256 * 4) as u64;
            let mut out_qi = ws.d_draft_q_ids + (tok_idx * 256 * 4) as u64;
            self.drv.launch(
                self.drv.func("nc_sample_stage2_256_q"),
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut cv),
                    kp(&mut ci),
                    kp(&mut dt),
                    kp(&mut dtp),
                    kp(&mut dmp),
                    kp(&mut dsd),
                    kp(&mut out_id),
                    kp(&mut out_qp_tok),
                    kp(&mut out_qp),
                    kp(&mut out_qi),
                    kp(&mut m1),
                ],
            )?;
        } else if sample_vocab == 0 && self.sharded_lm_head {
            let sentinel = [0x7FFF_FFFF_FF7F_FFFFu64; 1];
            self.htod_async_staged(
                ws.tp_lm_local_pairs,
                bytemuck::cast_slice(&sentinel),
                stream,
            )?;
            self.tp_allgather_lm_u64(stream, ws.tp_lm_gathered_pairs, ws.tp_lm_local_pairs, 1)?;
            let mut g_p = ws.tp_lm_gathered_pairs;
            let mut aptr = dst_tok;
            let mut tp_i32 = self.opts.tp_size as i32;
            self.drv.launch(
                self.drv.func("nc_lm_head_reduce_argmax_tp2"),
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [kp(&mut g_p), kp(&mut aptr), kp(&mut m1), kp(&mut tp_i32)],
            )?;
        } else {
            self.launch_parallel_argmax(ws, stream, ws.logits_f32, dst_tok, sample_vocab, 1)?;
        }
        Ok(())
    }

    fn write_mtp_kv_rows(
        &self,
        ws: &ScratchArena,
        mtp: &MtpW,
        h_in_ptr: CuDevicePtr,
        n: usize,
        stream: CuStream,
    ) -> Result<()> {
        self.write_mtp_kv_rows_with_vis(ws, mtp, h_in_ptr, n, stream, None)
    }

    fn write_mtp_kv_rows_with_vis(
        &self,
        ws: &ScratchArena,
        mtp: &MtpW,
        h_in_ptr: CuDevicePtr,
        n: usize,
        stream: CuStream,
        vis_override: Option<EmbedOverride>,
    ) -> Result<()> {
        let mut emb = self.tok_embeddings;
        let mut tids = ws.d_tok_ids;
        let mut e_out = ws.mtp_e;
        let mut n_i32 = n as i32;
        self.drv.launch(
            self.drv.func("nc_embed_single"),
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [kp(&mut emb), kp(&mut tids), kp(&mut e_out), kp(&mut n_i32)],
        )?;
        if let Some(vis) = vis_override {
            self.launch_override_embed_streams(stream, vis, e_out, 1, n)?;
        }
        let mut h_in = h_in_ptr;
        let mut ne = mtp.norm_e;
        let mut nh = mtp.norm_h;
        let mut eh = ws.mtp_eh;
        self.drv.launch(
            self.drv.func("nc_mtp_fuse_eh"),
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut e_out),
                kp(&mut h_in),
                kp(&mut ne),
                kp(&mut nh),
                kp(&mut eh),
                kp(&mut n_i32),
            ],
        )?;
        self.dense_linear(ws, stream, &mtp.linear, ws.mtp_eh, ws.mtp_res, n)?;
        self.launch_rmsnorm(stream, ws.mtp_res, mtp.attn_norm, ws.norm_b, HIDDEN_SIZE, n)?;

        let mtp_kv = self.mtp_kv_pool.as_ref().unwrap().base_ptr;
        let mtp_idx = self.mtp_idx_pool.as_ref().unwrap().base_ptr;
        self.dense_linear(ws, stream, &mtp.dsa.wqkv, ws.norm_b, ws.qkv_big, n)?;
        let mut qkv = ws.qkv_big;
        let mut kvp = mtp_kv;
        let mut pt = self.d_page_tables;
        let mut tslots = ws.d_tok_slots;
        let mut tpos = ws.d_tok_pos;
        let mut mpps = self.max_pages_per_slot as i32;
        self.drv.launch(
            self.drv.func("nc_dsa_write_kv_bf16"),
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut qkv),
                kp(&mut kvp),
                kp(&mut pt),
                kp(&mut tslots),
                kp(&mut tpos),
                kp(&mut mpps),
                kp(&mut n_i32),
            ],
        )?;
        self.bf16_linear(
            stream,
            mtp.dsa.idx_wk_wproj,
            ws.norm_b,
            ws.idx_kw,
            (DSA_INDEXER_HEAD_DIM + DSA_INDEXER_N_HEADS, HIDDEN_SIZE, n),
        )?;
        let mut ikw = ws.idx_kw;
        let mut knw = mtp.dsa.idx_k_norm_w;
        let mut knb = mtp.dsa.idx_k_norm_b;
        let mut idxp = mtp_idx;
        self.drv.launch(
            self.drv.func("nc_dsa_idx_k_norm_write_fp8"),
            (n as u32, 1, 1),
            (128, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut ikw),
                kp(&mut knw),
                kp(&mut knb),
                kp(&mut idxp),
                kp(&mut pt),
                kp(&mut tslots),
                kp(&mut tpos),
                kp(&mut mpps),
                kp(&mut n_i32),
            ],
        )
    }

    fn refresh_mtp_kv_from_target_h(
        &self,
        ws: &ScratchArena,
        n: usize,
        h_in: CuDevicePtr,
        stream: CuStream,
    ) -> Result<()> {
        let Some(ref mtp) = self.mtp else {
            return Ok(());
        };
        if n == 0 {
            return Ok(());
        }
        self.write_mtp_kv_rows(ws, mtp, h_in, n, stream)
    }

    fn prefill_mtp_chunk(
        &self,
        ws: &ScratchArena,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        h_in: CuDevicePtr,
        stream: CuStream,
    ) -> Result<()> {
        self.prefill_mtp_chunk_with_vis(ws, (slot, start_pos), tokens, h_in, stream, None)
    }

    fn prefill_mtp_chunk_with_vis(
        &self,
        ws: &ScratchArena,
        slot_pos: (usize, usize),
        tokens: &[u32],
        h_in: CuDevicePtr,
        stream: CuStream,
        vis: Option<MtpVisSlices>,
    ) -> Result<()> {
        let (slot, start_pos) = slot_pos;
        let (boundary_vis, body_vis) = vis.map_or((None, None), |v| (v.boundary, v.body));
        let Some(ref mtp) = self.mtp else {
            return Ok(());
        };
        if !self.opts.mtp_enabled || tokens.is_empty() {
            return Ok(());
        }
        if start_pos > 0 {
            let b_tok = [tokens[0] as i32];
            let b_slot = [slot as i32];
            let b_pos = [(start_pos - 1) as i32];
            self.htod_async_staged(ws.d_tok_ids, bytemuck::cast_slice(&b_tok), stream)?;
            self.htod_async_staged(ws.d_tok_slots, bytemuck::cast_slice(&b_slot), stream)?;
            self.htod_async_staged(ws.d_tok_pos, bytemuck::cast_slice(&b_pos), stream)?;
            let prev_h = self.slot_last_hidden + (slot * HIDDEN_SIZE * 2) as u64;
            self.write_mtp_kv_rows_with_vis(ws, mtp, prev_h, 1, stream, boundary_vis)?;
        }
        if tokens.len() < 2 {
            return Ok(());
        }
        let n = tokens.len() - 1;
        let next_toks: Vec<i32> = tokens[1..].iter().map(|&t| t as i32).collect();
        let slot_arr = vec![slot as i32; n];
        let pos_arr: Vec<i32> = (start_pos..start_pos + n).map(|p| p as i32).collect();
        self.htod_async_staged(ws.d_tok_ids, bytemuck::cast_slice(&next_toks), stream)?;
        self.htod_async_staged(ws.d_tok_slots, bytemuck::cast_slice(&slot_arr), stream)?;
        self.htod_async_staged(ws.d_tok_pos, bytemuck::cast_slice(&pos_arr), stream)?;
        self.write_mtp_kv_rows_with_vis(ws, mtp, h_in, n, stream, body_vis)
    }

    fn run_40_blocks(
        &self,
        ws_ptr: *const ScratchArena,
        stream: CuStream,
        batch: ForwardBatch,
    ) -> Result<()> {
        self.run_40_blocks_with_vis(ws_ptr, stream, batch, None)
    }

    fn run_40_blocks_with_vis(
        &self,
        ws_ptr: *const ScratchArena,
        stream: CuStream,
        batch: ForwardBatch,
        vis_override: Option<EmbedOverride>,
    ) -> Result<()> {
        let ForwardBatch {
            m,
            max_pos,
            ..
        } = batch;
        let ws = unsafe { &*ws_ptr };
        let mut m_i32 = m as i32;

        let mut emb = self.tok_embeddings;
        let mut tids = ws.d_tok_ids;
        let mut st = ws.streams;
        self.drv.launch(
            self.drv.func("nc_embed_to_wide_streams"),
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [kp(&mut emb), kp(&mut tids), kp(&mut st), kp(&mut m_i32)],
        )?;
        if let Some(vis) = vis_override {
            self.launch_override_embed_streams(stream, vis, st, 3, m)?;
        }

        if self.debug_dump_enabled(m) {
            self.debug_dump_ptr(
                stream,
                ws.streams,
                m * 3 * HIDDEN_SIZE * 2,
                "blk00_in_streams",
            );
        }
        let main_kv_is_fp8 = self.opts.main_kv_dtype == KvCacheDType::Fp8E4M3;

        let next_reads = |next_idx: usize| -> (CuDevicePtr, CuDevicePtr, CuDevicePtr, CuDevicePtr, CuDevicePtr, CuDevicePtr) {
            if next_idx < self.blocks.len() {
                let nb = &self.blocks[next_idx];
                let (r2, n2, o2) = match nb.ffn {
                    FfnW::Moe(ref moe) => (moe.shortcut_read_logit, moe.shortcut_norm, ws.norm_b),
                    _ => (0u64, 0u64, 0u64),
                };
                (nb.attn_read_logit, nb.attn_norm, ws.norm_a, r2, n2, o2)
            } else {
                (self.wide_residual_readout, self.final_norm, ws.norm_a, 0u64, 0u64, 0u64)
            }
        };

        {
            let (mut ar, mut an, mut o1, mut r2, mut n2, mut o2) = next_reads(0);
            self.drv.launch(
                self.drv.func("nc_wide_read_dual_rmsnorm"),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut st),
                    kp(&mut ar),
                    kp(&mut an),
                    kp(&mut o1),
                    kp(&mut r2),
                    kp(&mut n2),
                    kp(&mut o2),
                    kp(&mut m_i32),
                ],
            )?;
        }

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            match blk.mixer {
                MixerW::Gdp(ref gdp) => {
                    let g_idx = blk.gdp_idx.unwrap();
                    self.run_gdp_layer(
                        ws,
                        stream,
                        gdp,
                        g_idx,
                        (ws.norm_a, ws.mixer_out),
                        batch,
                    )?;
                }
                MixerW::Dsa(ref dsa) => {
                    let d_idx = blk.dsa_idx.unwrap();
                    self.run_dsa_layer_at_pos(
                        ws,
                        stream,
                        dsa,
                        DsaCacheView {
                            kv_pool: self.main_kv_pools[d_idx].base_ptr,
                            idx_k_pool: self.main_idx_pools[d_idx].base_ptr,
                            pos_ptr: ws.d_tok_pos,
                            kv_is_fp8: main_kv_is_fp8,
                            score_stride_override: batch.score_stride_override,
                        },
                        (ws.norm_a, ws.mixer_out),
                        (m, batch.num_seqs, max_pos),
                    )?;
                }
            }
            if self.debug_dump_enabled(m) {
                self.debug_dump_ptr(
                    stream,
                    ws.mixer_out,
                    m * HIDDEN_SIZE * 2,
                    &format!("blk{:02}_mixer", blk_idx + 1),
                );
            }

            if matches!(blk.ffn, FfnW::None) {
                let mut up = ws.mixer_out;
                let mut ex_null = 0u64;
                let mut aw = blk.attn_write_logit;
                let mut aret = blk.attn_ret_logit;
                let (mut nr1, mut nn1, mut no1, mut nr2, mut nn2, mut no2) = next_reads(blk_idx + 1);
                self.drv.launch(
                    self.drv.func("nc_wide_write_and_dual_read"),
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut st),
                        kp(&mut up),
                        kp(&mut ex_null),
                        kp(&mut aw),
                        kp(&mut aret),
                        kp(&mut nr1),
                        kp(&mut nn1),
                        kp(&mut no1),
                        kp(&mut nr2),
                        kp(&mut nn2),
                        kp(&mut no2),
                        kp(&mut m_i32),
                    ],
                )?;
                if self.debug_dump_enabled(m) {
                    self.debug_dump_ptr(
                        stream,
                        ws.streams,
                        m * 3 * HIDDEN_SIZE * 2,
                        &format!("blk{:02}_streams", blk_idx + 1),
                    );
                }
                continue;
            }

            {
                let mut up = ws.mixer_out;
                let mut ex_null = 0u64;
                let mut aw = blk.attn_write_logit;
                let mut aret = blk.attn_ret_logit;
                let mut n_rl = blk.ffn_read_logit;
                let mut n_nw = blk.ffn_norm;
                let mut n_out = ws.norm_a;
                self.drv.launch(
                    self.drv.func("nc_wide_write_and_read"),
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut st),
                        kp(&mut up),
                        kp(&mut ex_null),
                        kp(&mut aw),
                        kp(&mut aret),
                        kp(&mut n_rl),
                        kp(&mut n_nw),
                        kp(&mut n_out),
                        kp(&mut m_i32),
                    ],
                )?;
            }

            let (mut fup, mut fex) = match blk.ffn {
                FfnW::None => unreachable!(),
                FfnW::Dense(ref dense) => {
                    self.dense_linear_ex(ws, stream, &dense.w1, (ws.norm_a, ws.qkv_big), m, true)?;
                    if self.replicated_dense {
                        self.dense_linear(ws, stream, &dense.w2, ws.qkv_big, ws.mixer_out, m)?;
                    } else {
                        self.dense_linear_row_parallel(
                            ws,
                            stream,
                            &dense.w2,
                            ws.qkv_big,
                            ws.mixer_out,
                            m,
                        )?;
                    }
                    (ws.mixer_out, 0u64)
                }
                FfnW::Moe(ref moe) => {
                    let fused_shared =
                        self.run_latent_moe(ws, stream, moe, ws.norm_a, ws.norm_b, m)?;
                    (ws.routed_out, if fused_shared { 0u64 } else { ws.shared_out })
                }
            };
            if self.debug_dump_enabled(m) {
                let b = m * HIDDEN_SIZE * 2;
                self.debug_dump_ptr(
                    stream,
                    fup,
                    b,
                    &format!("blk{:02}_ffn0", blk_idx + 1),
                );
                if fex != 0 {
                    self.debug_dump_ptr(
                        stream,
                        fex,
                        b,
                        &format!("blk{:02}_ffn1", blk_idx + 1),
                    );
                }
            }
            let mut fw = blk.ffn_write_logit;
            let mut fret = blk.ffn_ret_logit;
            let (mut nr1, mut nn1, mut no1, mut nr2, mut nn2, mut no2) = next_reads(blk_idx + 1);
            self.drv.launch(
                self.drv.func("nc_wide_write_and_dual_read"),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut st),
                    kp(&mut fup),
                    kp(&mut fex),
                    kp(&mut fw),
                    kp(&mut fret),
                    kp(&mut nr1),
                    kp(&mut nn1),
                    kp(&mut no1),
                    kp(&mut nr2),
                    kp(&mut nn2),
                    kp(&mut no2),
                    kp(&mut m_i32),
                ],
            )?;
            if self.debug_dump_enabled(m) {
                self.debug_dump_ptr(
                    stream,
                    ws.streams,
                    m * 3 * HIDDEN_SIZE * 2,
                    &format!("blk{:02}_streams", blk_idx + 1),
                );
            }
        }
        Ok(())
    }

    fn run_gdp_layer(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        gdp: &GdpLayerW,
        gdp_idx: usize,
        io: (CuDevicePtr, CuDevicePtr),
        batch: ForwardBatch,
    ) -> Result<()> {
        let (x_in, y_out) = io;
        let ForwardBatch {
            m,
            num_seqs,
            capture_ssm_snaps,
            snap_stride,
            ..
        } = batch;
        self.dense_linear(ws, stream, &gdp.wqkv_gate, x_in, ws.qkv_big, m)?;

        self.bf16_linear(
            stream,
            gdp.w_decay_beta,
            x_in,
            ws.decay_beta,
            (self.geo.gdp_db_dim, self.geo.hidden_size, m),
        )?;

        let mut qkv_g = ws.qkv_big;
        let mut cw = gdp.conv1d;
        let mut cslab = self.gdp_conv_slab;
        let mut cout = ws.conv_out;
        let mut sstarts = ws.d_seq_starts;
        let mut sslots = ws.d_seq_slots;
        let mut glayer = gdp_idx as i32;
        let mut nseq = num_seqs as i32;
        let mut sstride = snap_stride as i32;
        let mut db = ws.decay_beta;
        let mut al = gdp.a_log;
        let mut dtb = gdp.dt_bias;
        let mut ssm = self.gdp_ssm_slab;
        let mut gout = ws.gdp_out;
        let use_chunkwy = !capture_ssm_snaps
            && !self.tuning.gdp_state_bf16
            && self.tuning.gdp_chunkwy_min_t > 0
            && num_seqs > 0
            && m / num_seqs >= self.tuning.gdp_chunkwy_min_t;
        if use_gdp_affine_scan(
            capture_ssm_snaps,
            self.tuning.gdp_state_bf16,
            ws.gdp_aff_a != 0,
            num_seqs,
            m,
            self.tuning.gdp_affine_min_t,
        ) {
            let mut w_off = 0usize;
            while w_off < m {
                let win_len = (m - w_off).min(GDP_AFFINE_WIN_TOKENS);
                let num_chunks = win_len.div_ceil(128);
                let mut aff_a = ws.gdp_aff_a;
                let mut aff_b = ws.gdp_aff_b;
                let mut aff_s = ws.gdp_aff_s;
                let mut aff_q = ws.gdp_aff_qeff;
                let mut seq_idx = 0i32;
                let mut w_off_i32 = w_off as i32;
                let mut w_len_i32 = win_len as i32;
                let mut nch_i32 = num_chunks as i32;
                let mut wb = 1i32;
                let (wy_fn, wy_smem) = if self.has_gdp_pchunk_smem {
                    ("nc_gdp_pchunk_wy_ab_smem", GDP_PCHUNK_WY_AB_SMEM_BYTES as u32)
                } else {
                    ("nc_gdp_pchunk_wy_ab", 0u32)
                };
                self.drv.launch(
                    self.drv.func(wy_fn),
                    (self.geo.gdp_n_v_heads as u32, num_chunks as u32, 1),
                    (256, 1, 1),
                    wy_smem,
                    stream,
                    &mut [
                        kp(&mut qkv_g),
                        kp(&mut cw),
                        kp(&mut db),
                        kp(&mut al),
                        kp(&mut dtb),
                        kp(&mut cslab),
                        kp(&mut aff_a),
                        kp(&mut aff_b),
                        kp(&mut aff_q),
                        kp(&mut gout),
                        kp(&mut sstarts),
                        kp(&mut sslots),
                        kp(&mut glayer),
                        kp(&mut seq_idx),
                        kp(&mut w_off_i32),
                        kp(&mut w_len_i32),
                        kp(&mut nch_i32),
                    ],
                )?;
                self.drv.launch(
                    self.drv.func("nc_gdp_pchunk_scan_state"),
                    ((self.geo.gdp_n_v_heads * 2) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut aff_a),
                        kp(&mut aff_b),
                        kp(&mut aff_s),
                        kp(&mut ssm),
                        kp(&mut qkv_g),
                        kp(&mut cslab),
                        kp(&mut sstarts),
                        kp(&mut sslots),
                        kp(&mut glayer),
                        kp(&mut seq_idx),
                        kp(&mut w_off_i32),
                        kp(&mut w_len_i32),
                        kp(&mut nch_i32),
                        kp(&mut wb),
                    ],
                )?;
                self.drv.launch(
                    self.drv.func("nc_gdp_pchunk_add_inter"),
                    (self.geo.gdp_n_v_heads as u32, num_chunks as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut aff_s),
                        kp(&mut aff_q),
                        kp(&mut gout),
                        kp(&mut sstarts),
                        kp(&mut sslots),
                        kp(&mut seq_idx),
                        kp(&mut w_off_i32),
                        kp(&mut w_len_i32),
                        kp(&mut nch_i32),
                    ],
                )?;
                w_off += win_len;
            }
        } else if use_gdp_v4_bf16_kernel(
            capture_ssm_snaps,
            num_seqs,
            self.tuning.use_gdp_fused,
            self.tuning.gdp_fused_max_seqs,
            use_chunkwy,
            self.tuning.gdp_state_bf16,
            self.has_gdp_v4_bf16,
        ) {
            let mut saved = 0u64;
            let mut wb = 1i32;
            self.drv.launch(
                self.drv.func("nc_gdp_conv_recurrence_fused_v4_bf16state"),
                ((self.geo.gdp_n_v_heads * 4) as u32, num_seqs as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut qkv_g),
                    kp(&mut cw),
                    kp(&mut db),
                    kp(&mut al),
                    kp(&mut dtb),
                    kp(&mut cslab),
                    kp(&mut ssm),
                    kp(&mut saved),
                    kp(&mut gout),
                    kp(&mut sstarts),
                    kp(&mut sslots),
                    kp(&mut glayer),
                    kp(&mut nseq),
                    kp(&mut sstride),
                    kp(&mut wb),
                ],
            )?;
        } else if use_gdp_fused_kernel(
            capture_ssm_snaps,
            num_seqs,
            self.tuning.use_gdp_fused,
            self.tuning.gdp_fused_max_seqs,
            use_chunkwy,
            self.tuning.gdp_state_bf16,
        ) {
            let mut saved = if capture_ssm_snaps {
                self.gdp_replay_buf
            } else {
                0u64
            };
            let mut wb = if capture_ssm_snaps { 0i32 } else { 1i32 };
            let (gdp_fn, gdp_grid_x) = if self.has_gdp_v4 && self.tuning.tp_use_gdp_v4 {
                ("nc_gdp_conv_recurrence_fused_v4", (self.geo.gdp_n_v_heads * 4) as u32)
            } else {
                ("nc_gdp_conv_recurrence_fused", (self.geo.gdp_n_v_heads * 2) as u32)
            };
            self.drv.launch(
                self.drv.func(gdp_fn),
                (gdp_grid_x, num_seqs as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut qkv_g),
                    kp(&mut cw),
                    kp(&mut db),
                    kp(&mut al),
                    kp(&mut dtb),
                    kp(&mut cslab),
                    kp(&mut ssm),
                    kp(&mut saved),
                    kp(&mut gout),
                    kp(&mut sstarts),
                    kp(&mut sslots),
                    kp(&mut glayer),
                    kp(&mut nseq),
                    kp(&mut sstride),
                    kp(&mut wb),
                ],
            )?;
        } else {
            let mut csnaps = if capture_ssm_snaps {
                self.gdp_conv_snaps
            } else {
                0u64
            };
            let mut wb = 1i32;
            self.drv.launch(
                self.drv.func("nc_gdp_conv1d_silu"),
                ((self.geo.gdp_conv_dim as u32).div_ceil(256), num_seqs as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut qkv_g),
                    kp(&mut cw),
                    kp(&mut cslab),
                    kp(&mut csnaps),
                    kp(&mut cout),
                    kp(&mut sstarts),
                    kp(&mut sslots),
                    kp(&mut glayer),
                    kp(&mut nseq),
                    kp(&mut sstride),
                    kp(&mut wb),
                ],
            )?;

            let mut snaps = if capture_ssm_snaps {
                self.gdp_ssm_snaps
            } else {
                0u64
            };
            let (rec_fn, rec_threads, rec_smem) = if self.tuning.gdp_state_bf16 {
                ("nc_gdp_recurrence_bf16state", 256u32, 0u32)
            } else if use_chunkwy {
                ("nc_gdp_prefill_chunkwy_tc", 256u32, GDP_CHUNKWY_SMEM_BYTES as u32)
            } else {
                ("nc_gdp_recurrence", 256u32, 0u32)
            };
            self.drv.launch(
                self.drv.func(rec_fn),
                ((self.geo.gdp_n_v_heads * 2) as u32, num_seqs as u32, 1),
                (rec_threads, 1, 1),
                rec_smem,
                stream,
                &mut [
                    kp(&mut cout),
                    kp(&mut db),
                    kp(&mut al),
                    kp(&mut dtb),
                    kp(&mut ssm),
                    kp(&mut snaps),
                    kp(&mut gout),
                    kp(&mut sstarts),
                    kp(&mut sslots),
                    kp(&mut glayer),
                    kp(&mut nseq),
                    kp(&mut sstride),
                    kp(&mut wb),
                ],
            )?;
        }

        let mut onw = gdp.o_norm;
        let mut gnorm = ws.gdp_normed;
        let mut m_i32 = m as i32;
        self.drv.launch(
            self.drv.func("nc_gdp_o_norm_gated"),
            (m as u32, self.geo.gdp_n_v_heads as u32, 1),
            (64, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut gout),
                kp(&mut qkv_g),
                kp(&mut onw),
                kp(&mut gnorm),
                kp(&mut m_i32),
            ],
        )?;

        if self.replicated_gdp_wo {
            let local_cols = self.geo.gdp_out_dim;
            self.tp_allgather_bf16_rows(stream, ws.wo_gather, ws.gdp_normed, m, local_cols, "gdp_wo")?;
            self.dense_linear(ws, stream, &gdp.wo, ws.wo_gather, y_out, m)
        } else {
            self.dense_linear_row_parallel(ws, stream, &gdp.wo, ws.gdp_normed, y_out, m)
        }
    }

    fn run_dsa_layer_at_pos(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        dsa: &DsaLayerW,
        cache: DsaCacheView,
        io: (CuDevicePtr, CuDevicePtr),
        dims: (usize, usize, usize),
    ) -> Result<()> {
        let DsaCacheView {
            kv_pool,
            idx_k_pool,
            pos_ptr,
            kv_is_fp8,
            score_stride_override,
        } = cache;
        let (x_in, y_out) = io;
        let (m, num_seqs, max_pos) = dims;
        self.dense_linear(ws, stream, &dsa.wqkv, x_in, ws.qkv_big, m)?;

        let mut qkv = ws.qkv_big;
        let mut kvp = kv_pool;
        let mut pt = self.d_page_tables;
        let mut tslots = ws.d_tok_slots;
        let mut tpos = pos_ptr;
        let mut mpps = self.max_pages_per_slot as i32;
        let mut m_i32 = m as i32;
        if kv_is_fp8 {
            self.drv.launch(
                self.drv.func("nc_dsa_write_kv_fp8"),
                (m as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut qkv),
                    kp(&mut kvp),
                    kp(&mut pt),
                    kp(&mut tslots),
                    kp(&mut tpos),
                    kp(&mut mpps),
                    kp(&mut m_i32),
                ],
            )?;
        } else {
            self.drv.launch(
                self.drv.func("nc_dsa_write_kv_bf16"),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut qkv),
                    kp(&mut kvp),
                    kp(&mut pt),
                    kp(&mut tslots),
                    kp(&mut tpos),
                    kp(&mut mpps),
                    kp(&mut m_i32),
                ],
            )?;
        }

        if dsa.has_indexer {
            self.bf16_linear(
                stream,
                dsa.idx_wk_wproj,
                x_in,
                ws.idx_kw,
                (DSA_INDEXER_HEAD_DIM + DSA_INDEXER_N_HEADS, HIDDEN_SIZE, m),
            )?;
            let mut ikw = ws.idx_kw;
            let mut knw = dsa.idx_k_norm_w;
            let mut knb = dsa.idx_k_norm_b;
            let mut idxp = idx_k_pool;
            self.drv.launch(
                self.drv.func("nc_dsa_idx_k_norm_write_fp8"),
                (m as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut ikw),
                    kp(&mut knw),
                    kp(&mut knb),
                    kp(&mut idxp),
                    kp(&mut pt),
                    kp(&mut tslots),
                    kp(&mut tpos),
                    kp(&mut mpps),
                    kp(&mut m_i32),
                ],
            )?;

            if max_pos >= DSA_INDEXER_TOPK {
                let mut xin = x_in;
                let mut qnw = dsa.idx_q_norm_w;
                let mut qnb = dsa.idx_q_norm_b;
                let mut qin = ws.idx_q_in;
                let mut d_i32 = HIDDEN_SIZE as i32;
                let mut eps = nemochonk_core::DSA_INDEXER_NORM_EPS;
                self.drv.launch(
                    self.drv.func("nc_layernorm_bf16"),
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut xin),
                        kp(&mut qnw),
                        kp(&mut qnb),
                        kp(&mut qin),
                        kp(&mut d_i32),
                        kp(&mut m_i32),
                        kp(&mut eps),
                    ],
                )?;
                self.dense_linear(ws, stream, &dsa.idx_wq_b, ws.idx_q_in, ws.idx_q, m)?;

                if let Some((q_chunk, num_stripes)) = if ws.dsa_cand_sc != 0 && num_seqs == 1 {
                    dsa_stripe_plan(m, max_pos, self.tuning.dsa_stripe_min_pos)
                } else {
                    None
                } {
                    let mut q0 = 0usize;
                    while q0 < m {
                        let qn = (m - q0).min(q_chunk);
                        let q_tiles = qn.div_ceil(128) as u32;
                        let mut iq_ptr = ws.idx_q;
                        let mut ikw_ptr = ws.idx_kw;
                        let mut csc = ws.dsa_cand_sc;
                        let mut cid = ws.dsa_cand_id;
                        let mut scnt = ws.dsa_stripe_cnt;
                        let mut q_base_i32 = q0 as i32;
                        let mut m_tot_i32 = m as i32;
                        let mut ns_i32 = num_stripes as i32;
                        let mut cap_i32 = DSA_STRIPE_CAP as i32;
                        self.drv.launch(
                            self.drv.func("nc_dsa_indexer_topk_fp8_q128_stripe"),
                            (num_stripes as u32, q_tiles, 1),
                            (512, 1, 1),
                            DSA_STRIPE_SMEM_BYTES as u32,
                            stream,
                            &mut [
                                kp(&mut iq_ptr),
                                kp(&mut ikw_ptr),
                                kp(&mut idxp),
                                kp(&mut pt),
                                kp(&mut tslots),
                                kp(&mut tpos),
                                kp(&mut csc),
                                kp(&mut cid),
                                kp(&mut scnt),
                                kp(&mut mpps),
                                kp(&mut q_base_i32),
                                kp(&mut m_tot_i32),
                                kp(&mut ns_i32),
                                kp(&mut cap_i32),
                            ],
                        )?;
                        let mut out_tk = ws.topk_idx;
                        self.drv.launch(
                            self.drv.func("nc_dsa_indexer_topk_merge"),
                            (qn as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut [
                                kp(&mut csc),
                                kp(&mut cid),
                                kp(&mut scnt),
                                kp(&mut tpos),
                                kp(&mut out_tk),
                                kp(&mut q_base_i32),
                                kp(&mut m_tot_i32),
                                kp(&mut ns_i32),
                                kp(&mut cap_i32),
                            ],
                        )?;
                        q0 += qn;
                    }
                } else {
                    let use_tiled32 = num_seqs == 1 && m >= self.tuning.dsa_tiled32_min_m;
                    let tile_q = if use_tiled32 {
                        32.min(if ws.max_tokens > 64 { 32 } else { MAX_MTP_WIN })
                    } else if ws.max_tokens > 64 {
                        16
                    } else {
                        MAX_MTP_WIN.min(4)
                    };
                    let score_stride = score_stride_override
                        .unwrap_or_else(|| (max_pos + 1).div_ceil(PAGE_TOKENS) * PAGE_TOKENS)
                        .min(ws.max_score_stride);
                    let num_k_pages = score_stride / PAGE_TOKENS;
                    let mut q0 = 0usize;
                    while q0 < m {
                        let qn = (m - q0).min(tile_q);
                        let mut iq_sub = ws.idx_q + (q0 * DSA_INDEXER_N_HEADS * DSA_INDEXER_HEAD_DIM * 2) as u64;
                        let mut ikw_sub = ws.idx_kw + (q0 * (DSA_INDEXER_HEAD_DIM + DSA_INDEXER_N_HEADS) * 2) as u64;
                        let mut tslots_sub = ws.d_tok_slots + (q0 * 4) as u64;
                        let mut tpos_sub = pos_ptr + (q0 * 4) as u64;
                        let mut sc_buf = ws.idx_scores;
                        let mut sstride = score_stride as i32;
                        let mut qn_i32 = qn as i32;
                        if use_tiled32 {
                            self.drv.launch(
                                self.drv.func("nc_dsa_indexer_score_fp8_tiled32"),
                                (num_k_pages as u32, 1, 1),
                                (256, 1, 1),
                                DSA_TILED32_SMEM_BYTES as u32,
                                stream,
                                &mut [
                                    kp(&mut iq_sub),
                                    kp(&mut ikw_sub),
                                    kp(&mut idxp),
                                    kp(&mut pt),
                                    kp(&mut tslots_sub),
                                    kp(&mut tpos_sub),
                                    kp(&mut sc_buf),
                                    kp(&mut mpps),
                                    kp(&mut sstride),
                                    kp(&mut qn_i32),
                                ],
                            )?;
                        } else {
                            self.drv.launch(
                                self.drv.func("nc_dsa_indexer_score_fp8"),
                                (num_k_pages as u32, qn as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut [
                                    kp(&mut iq_sub),
                                    kp(&mut ikw_sub),
                                    kp(&mut idxp),
                                    kp(&mut pt),
                                    kp(&mut tslots_sub),
                                    kp(&mut tpos_sub),
                                    kp(&mut sc_buf),
                                    kp(&mut mpps),
                                    kp(&mut sstride),
                                    kp(&mut qn_i32),
                                ],
                            )?;
                        }
                        let mut tk_sub = ws.topk_idx + (q0 * DSA_INDEXER_TOPK * 4) as u64;
                        self.drv.launch(
                            self.drv.func("nc_dsa_topk_select_2048"),
                            (qn as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut [
                                kp(&mut sc_buf),
                                kp(&mut tpos_sub),
                                kp(&mut tk_sub),
                                kp(&mut sstride),
                                kp(&mut qn_i32),
                            ],
                        )?;
                        q0 += qn;
                    }
                }
            }
        }

        let mut tk = ws.topk_idx;
        let mut aout = ws.attn_out;
        if dsa_uses_fused16(m, num_seqs, self.tuning.dsa_fused16_min_m) {
            let fused_fn = if kv_is_fp8 {
                "nc_dsa_mqa_fused16_fp8"
            } else {
                "nc_dsa_mqa_fused16_bf16"
            };
            self.drv.launch(
                self.drv.func(fused_fn),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut qkv),
                    kp(&mut kvp),
                    kp(&mut pt),
                    kp(&mut tslots),
                    kp(&mut tpos),
                    kp(&mut tk),
                    kp(&mut aout),
                    kp(&mut mpps),
                    kp(&mut m_i32),
                ],
            )?;
        } else {
            let num_splits: usize = 4;
            let mut pout = ws.partial_out;
            let mut plse = ws.partial_lse;
            let mut nsp = num_splits as i32;
            let (attn_fn, attn_grid) = if self.tuning.use_dsa_fused16_splitk {
                (
                    if kv_is_fp8 {
                        "nc_dsa_mqa_fused16_splitk_fp8"
                    } else {
                        "nc_dsa_mqa_fused16_splitk_bf16"
                    },
                    (m as u32, num_splits as u32, 1),
                )
            } else {
                (
                    if kv_is_fp8 {
                        "nc_dsa_mqa_splitk_fp8"
                    } else {
                        "nc_dsa_mqa_splitk_bf16"
                    },
                    (self.geo.dsa_n_heads as u32, m as u32, num_splits as u32),
                )
            };
            self.drv.launch(
                self.drv.func(attn_fn),
                attn_grid,
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut qkv),
                    kp(&mut kvp),
                    kp(&mut pt),
                    kp(&mut tslots),
                    kp(&mut tpos),
                    kp(&mut tk),
                    kp(&mut pout),
                    kp(&mut plse),
                    kp(&mut mpps),
                    kp(&mut nsp),
                    kp(&mut m_i32),
                ],
            )?;
            self.drv.launch(
                self.drv.func("nc_dsa_splitk_merge"),
                (self.geo.dsa_n_heads as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut pout),
                    kp(&mut plse),
                    kp(&mut aout),
                    kp(&mut nsp),
                    kp(&mut m_i32),
                ],
            )?;
        }

        if self.replicated_dsa_wo {
            let local_cols = self.geo.dsa_wo_cols;
            self.tp_allgather_bf16_rows(stream, ws.wo_gather, ws.attn_out, m, local_cols, "dsa_wo")?;
            self.dense_linear(ws, stream, &dsa.wo, ws.wo_gather, y_out, m)
        } else {
            self.dense_linear_row_parallel(ws, stream, &dsa.wo, ws.attn_out, y_out, m)
        }
    }

    fn run_latent_moe(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        moe: &LatentMoeW,
        ffn_in: CuDevicePtr,
        shortcut_in: CuDevicePtr,
        m: usize,
    ) -> Result<bool> {
        let mut m_i32 = m as i32;
        #[cfg(feature = "tp2")]
        let fuse_shared_latent_up = self.opts.tp_size > 1
            && self.sharded_latent_up
            && !self.replicated_shared
            && self.tuning.tp_fuse_latent_up
            && self.drv.optional_func("nc_add_bf16_inplace").is_some();
        #[cfg(not(feature = "tp2"))]
        let fuse_shared_latent_up = false;

        self.dense_linear_ex(ws, stream, &moe.shared_w1, (ffn_in, ws.shared_mid), m, true)?;
        if self.replicated_shared || fuse_shared_latent_up {
            self.dense_linear(ws, stream, &moe.shared_w2, ws.shared_mid, ws.shared_out, m)?;
        } else {
            self.dense_linear_row_parallel(
                ws,
                stream,
                &moe.shared_w2,
                ws.shared_mid,
                ws.shared_out,
                m,
            )?;
        }

        self.bf16_linear_f32(
            stream,
            moe.gate,
            shortcut_in,
            ws.qkv_big,
            (MOE_NUM_EXPERTS, HIDDEN_SIZE, m),
        )?;
        let mut rlog = ws.qkv_big;
        let mut rb = moe.router_biases;
        let mut tids = ws.top_ids;
        let mut tw = ws.top_w;
        self.drv.launch(
            self.drv.func("nc_moe_topk10_from_logits"),
            (m as u32, 1, 1),
            (32, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut rlog),
                kp(&mut rb),
                kp(&mut tids),
                kp(&mut tw),
                kp(&mut m_i32),
            ],
        )?;

        self.dense_linear(ws, stream, &moe.latent_down, shortcut_in, ws.latent_in, m)?;

        let mut total_pairs = (m * MOE_TOP_K) as i32;
        let grouped_plan = select_moe_grouped_plan_tp(
            m,
            (
                self.tuning.moe_w1_grouped_min_m,
                self.tuning.moe_w1_mxf4_min_m,
            ),
            (self.tuning.moe_w2_grouped_min_m, self.tuning.moe_w2_tc_min_m),
            self.tuning.use_w2_sparse_union,
            self.geo.moe_expert_hidden_dim,
        );
        if let Some(plan) = grouped_plan {
            let mut tile_cap = plan.tile_cap;
            let mut eoffs = ws.expert_offs;
            let mut spairs = ws.sorted_pairs;
            let mut te = ws.tile_expert;
            let mut ts = ws.tile_start;
            let mut tl = ws.tile_len;
            let mut nt_ptr = ws.num_tiles;
            self.drv.launch(
                self.drv.func("nc_moe_group_pairs"),
                (1, 1, 1),
                (512, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut tids),
                    kp(&mut eoffs),
                    kp(&mut spairs),
                    kp(&mut te),
                    kp(&mut ts),
                    kp(&mut tl),
                    kp(&mut nt_ptr),
                    kp(&mut total_pairs),
                    kp(&mut tile_cap),
                ],
            )?;

            let grid_y = (m * MOE_TOP_K).min(512) as u32;
            let mut w1u = moe.w1_u8;
            let mut w1s = moe.w1_sc;
            let mut w1t = moe.w1_ts;
            let mut lin = ws.latent_in;
            let mut mid = ws.moe_mid;
            self.drv.launch(
                self.drv.func(plan.w1_kern),
                (plan.w1_x_grid, grid_y, 1),
                (128, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut w1u),
                    kp(&mut w1s),
                    kp(&mut w1t),
                    kp(&mut te),
                    kp(&mut ts),
                    kp(&mut tl),
                    kp(&mut spairs),
                    kp(&mut lin),
                    kp(&mut mid),
                    kp(&mut nt_ptr),
                ],
            )?;

            let mut w2u = moe.w2_u8;
            let mut w2s = moe.w2_sc;
            let mut w2t = moe.w2_ts;
            let mut lf32 = ws.latent_f32;
            match plan.w2_kern {
                MoeW2Kind::Sparse => {
                    self.drv.launch(
                        self.drv.func("nc_moe_nvfp4_w2_colmajor_sparse"),
                        (3, total_pairs as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            kp(&mut w2u),
                            kp(&mut w2s),
                            kp(&mut w2t),
                            kp(&mut tids),
                            kp(&mut tw),
                            kp(&mut mid),
                            kp(&mut lf32),
                            kp(&mut total_pairs),
                        ],
                    )?;
                }
                MoeW2Kind::SparseUnion => {
                    self.drv.launch(
                        self.drv.func("nc_moe_nvfp4_w2_colmajor_grouped_sparse_union"),
                        (6, grid_y, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut [
                            kp(&mut w2u),
                            kp(&mut w2s),
                            kp(&mut w2t),
                            kp(&mut te),
                            kp(&mut ts),
                            kp(&mut tl),
                            kp(&mut spairs),
                            kp(&mut tw),
                            kp(&mut mid),
                            kp(&mut lf32),
                            kp(&mut nt_ptr),
                        ],
                    )?;
                }
                MoeW2Kind::GroupedB16 => {
                    self.drv.launch(
                        self.drv.func("nc_moe_nvfp4_w2_colmajor_grouped_b16"),
                        (6, grid_y, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut [
                            kp(&mut w2u),
                            kp(&mut w2s),
                            kp(&mut w2t),
                            kp(&mut te),
                            kp(&mut ts),
                            kp(&mut tl),
                            kp(&mut spairs),
                            kp(&mut tw),
                            kp(&mut mid),
                            kp(&mut lf32),
                            kp(&mut nt_ptr),
                        ],
                    )?;
                }
                MoeW2Kind::GroupedTc => {
                    let w2_fn = if self.tuning.use_w2_qmma {
                        "nc_moe_nvfp4_w2_colmajor_grouped_qmma"
                    } else {
                        "nc_moe_nvfp4_w2_colmajor_grouped_tc"
                    };
                    self.drv.launch(
                        self.drv.func(w2_fn),
                        (6, grid_y, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            kp(&mut w2u),
                            kp(&mut w2s),
                            kp(&mut w2t),
                            kp(&mut te),
                            kp(&mut ts),
                            kp(&mut tl),
                            kp(&mut spairs),
                            kp(&mut tw),
                            kp(&mut mid),
                            kp(&mut lf32),
                            kp(&mut nt_ptr),
                        ],
                    )?;
                }
            }
        } else {
            let mut w1u = moe.w1_u8;
            let mut w1s = moe.w1_sc;
            let mut w1t = moe.w1_ts;
            let mut lin = ws.latent_in;
            let mut mid = ws.moe_mid;
            self.drv.launch(
                self.drv.func("nc_moe_nvfp4_w1_decode"),
                ((self.geo.moe_expert_hidden_dim / 32) as u32, MOE_TOP_K as u32, m as u32),
                (128, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut w1u),
                    kp(&mut w1s),
                    kp(&mut w1t),
                    kp(&mut tids),
                    kp(&mut lin),
                    kp(&mut mid),
                    kp(&mut m_i32),
                ],
            )?;

            let mut w2u = moe.w2_u8;
            let mut w2s = moe.w2_sc;
            let mut w2t = moe.w2_ts;
            let mut lf32 = ws.latent_f32;
            if self.tuning.use_w2_split {
                let mut col_splits = 2i32;
                self.drv.memset_async(
                    lf32,
                    0,
                    (total_pairs as usize) * self.geo.moe_expert_latent_dim * 4,
                    stream,
                )?;
                self.drv.launch(
                    self.drv.func("nc_moe_nvfp4_w2_colmajor_sparse_split"),
                    (3, total_pairs as u32, col_splits as u32),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut w2u),
                        kp(&mut w2s),
                        kp(&mut w2t),
                        kp(&mut tids),
                        kp(&mut tw),
                        kp(&mut mid),
                        kp(&mut lf32),
                        kp(&mut total_pairs),
                        kp(&mut col_splits),
                    ],
                )?;
            } else {
                self.drv.launch(
                    self.drv.func("nc_moe_nvfp4_w2_colmajor_sparse"),
                    (3, total_pairs as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut w2u),
                        kp(&mut w2s),
                        kp(&mut w2t),
                        kp(&mut tids),
                        kp(&mut tw),
                        kp(&mut mid),
                        kp(&mut lf32),
                        kp(&mut total_pairs),
                    ],
                )?;
            }
        }

        let mut lf32 = ws.latent_f32;
        let latent_dim = self.geo.moe_expert_latent_dim;
        let mut lnw = moe.latent_norm;
        let mut lout = ws.latent_in;
        let mut eps = nemochonk_core::NORM_EPS;
        if self.opts.tp_size > 1 || self.tuning.debug_force_f32_moe {
            let mut m_red = m as i32;
            let mut d_red = latent_dim as i32;
            #[cfg(feature = "tp2")]
            let mut moe_reduced = false;
            #[cfg(feature = "tp2")]
            if self.opts.tp_size > 1 && !self.tuning.debug_force_f32_moe {
                let handle = self
                    .tp
                    .as_ref()
                    .context("TP MoE collective requested without connected handle")?;
                let chunk_rows = (self.tp_ar_chunk_bytes / (latent_dim * 2)).max(1);
                if self.tuning.tp_moe_bf16_ar
                    && let Some(sum_bf16_fn) = self.drv.optional_func("nc_moe_sum_topk_bf16")
                {
                    let t_sum = Instant::now();
                    let sum_res = self.drv.launch(
                        sum_bf16_fn,
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            kp(&mut lf32),
                            kp(&mut lout),
                            kp(&mut d_red),
                            kp(&mut m_red),
                        ],
                    );
                    TpProfile::record(
                        &self.profile.moe_sum_calls,
                        &self.profile.moe_sum_ns,
                        t_sum.elapsed(),
                    );
                    sum_res?;
                    let t_ar = Instant::now();
                    for r0 in (0..m).step_by(chunk_rows) {
                        let rows = (m - r0).min(chunk_rows);
                        let ptr = lout + (r0 * latent_dim * 2) as u64;
                        unsafe {
                            handle.0.allreduce_sum_bf16_rmsnorm_bf16(
                                ptr,
                                ptr,
                                lnw,
                                nemochonk_rdma::RmsnormShape::new(rows, latent_dim, eps),
                                stream,
                            )
                        }
                        .map_err(|e| anyhow::anyhow!("TP MoE bf16+rmsnorm failed: {e}"))?;
                    }
                    TpProfile::record(
                        &self.profile.ar_fused_calls,
                        &self.profile.ar_fused_ns,
                        t_ar.elapsed(),
                    );
                    self.profile
                        .ar_fused_bytes
                        .fetch_add((m * latent_dim * 2) as u64, Ordering::Relaxed);
                    moe_reduced = true;
                } else if self.tuning.tp_moe_fused_norm {
                    let mut out_acc = ws.row_f32;
                    let t_sum = Instant::now();
                    let sum_res = self.drv.launch(
                        self.drv.func("nc_moe_sum_topk_f32"),
                        (m as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            kp(&mut lf32),
                            kp(&mut out_acc),
                            kp(&mut d_red),
                            kp(&mut m_red),
                        ],
                    );
                    TpProfile::record(
                        &self.profile.moe_sum_calls,
                        &self.profile.moe_sum_ns,
                        t_sum.elapsed(),
                    );
                    sum_res?;
                    let t_ar = Instant::now();
                    for r0 in (0..m).step_by(chunk_rows) {
                        let rows = (m - r0).min(chunk_rows);
                        let src = out_acc + (r0 * latent_dim * 4) as u64;
                        let dst = lout + (r0 * latent_dim * 2) as u64;
                        unsafe {
                            handle.0.allreduce_sum_f32_to_rmsnorm_bf16(
                                dst,
                                src,
                                lnw,
                                nemochonk_rdma::RmsnormShape::new(rows, latent_dim, eps),
                                stream,
                            )
                        }
                        .map_err(|e| anyhow::anyhow!("TP MoE f32->bf16+rmsnorm failed: {e}"))?;
                    }
                    TpProfile::record(
                        &self.profile.ar_fused_calls,
                        &self.profile.ar_fused_ns,
                        t_ar.elapsed(),
                    );
                    self.profile
                        .ar_fused_bytes
                        .fetch_add((m * latent_dim * 2) as u64, Ordering::Relaxed);
                    moe_reduced = true;
                }
            }
            #[cfg(not(feature = "tp2"))]
            let moe_reduced = false;
            if !moe_reduced {
                let mut out_acc = ws.row_f32;
                let t_sum = Instant::now();
                let sum_res = self.drv.launch(
                    self.drv.func("nc_moe_sum_topk_f32"),
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut lf32),
                        kp(&mut out_acc),
                        kp(&mut d_red),
                        kp(&mut m_red),
                    ],
                );
                TpProfile::record(
                    &self.profile.moe_sum_calls,
                    &self.profile.moe_sum_ns,
                    t_sum.elapsed(),
                );
                sum_res?;
                #[cfg(feature = "tp2")]
                if self.opts.tp_size > 1
                    && use_fp8_wire_for(
                        self.tuning.tp_prefill_fp8_ar,
                        m,
                        self.tuning.tp_prefill_fp8_ar_min_m,
                    )
                {
                    let handle = self
                        .tp
                        .as_ref()
                        .context("TP FP8 allreduce requested without connected handle")?;
                    let chunk_elems = fp8_blk32_chunk_elems(self.tp_ar_chunk_bytes);
                    let t_ar = Instant::now();
                    for off in (0..m * latent_dim).step_by(chunk_elems) {
                        let n = (m * latent_dim - off).min(chunk_elems);
                        let p = out_acc + (off * 4) as u64;
                        unsafe { handle.0.allreduce_sum_f32_wire_fp8_blk32(p, p, n, stream) }
                            .map_err(|e| anyhow::anyhow!("TP fp8_blk32 allreduce failed: {e}"))?;
                    }
                    TpProfile::record(&self.profile.ar_calls, &self.profile.ar_ns, t_ar.elapsed());
                    self.profile
                        .ar_bytes
                        .fetch_add(((m * latent_dim).div_ceil(32) * 34) as u64, Ordering::Relaxed);
                } else {
                    self.tp_allreduce_f32(out_acc, m * latent_dim, stream)?;
                }
                #[cfg(not(feature = "tp2"))]
                self.tp_allreduce_f32(out_acc, m * latent_dim, stream)?;
                let mut d_i32 = latent_dim as i32;
                let mut m_norm = m as i32;
                let t_norm = Instant::now();
                let norm_res = self.drv.launch(
                    self.drv.func("nc_f32_vec_to_rmsnorm_bf16"),
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [
                        kp(&mut out_acc),
                        kp(&mut lnw),
                        kp(&mut lout),
                        kp(&mut d_i32),
                        kp(&mut m_norm),
                        kp(&mut eps),
                    ],
                );
                TpProfile::record(
                    &self.profile.moe_norm_calls,
                    &self.profile.moe_norm_ns,
                    t_norm.elapsed(),
                );
                norm_res?;
            }
        } else {
            let mut d_i32 = latent_dim as i32;
            self.drv.launch(
                self.drv.func("nc_f32_to_rmsnorm_bf16"),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut lf32),
                    kp(&mut lnw),
                    kp(&mut lout),
                    kp(&mut d_i32),
                    kp(&mut m_i32),
                    kp(&mut eps),
                ],
            )?;
        }

        // Column-sharded moe.latent_up ([3072, latent_dim / tp]) reads each rank's
        // contiguous [m, local_cols] slice of the replicated [m, latent_dim] latent_in.
        // For m == 1, offset directly (zero copy, 256B aligned); for m > 1, compact into
        // ws.latent_f32 (already dead after the MoE top-k sum) via CUDA-graph-safe 2D memcpy.
        let x_latent = if self.sharded_latent_up {
            let local_cols = moe.latent_up.cols as usize;
            let row_slice_bytes = local_cols * 2;
            let rank_x_off = (self.opts.tp_rank as usize * row_slice_bytes) as u64;
            if m == 1 {
                ws.latent_in + rank_x_off
            } else {
                self.drv.dtod_2d_async(
                    (ws.latent_f32, row_slice_bytes),
                    (ws.latent_in + rank_x_off, latent_dim * 2),
                    row_slice_bytes,
                    m,
                    stream,
                )?;
                ws.latent_f32
            }
        } else {
            ws.latent_in
        };

        if fuse_shared_latent_up {
            #[cfg(feature = "tp2")]
            {
                self.dense_linear(ws, stream, &moe.latent_up, x_latent, ws.routed_out, m)?;
                let mut dst = ws.routed_out;
                let mut src = ws.shared_out;
                let n = m * HIDDEN_SIZE;
                let mut n_i64 = n as i64;
                let grid = ((n as u32).div_ceil(2048)).clamp(1, 256);
                self.drv.launch(
                    self.drv.func("nc_add_bf16_inplace"),
                    (grid, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [kp(&mut dst), kp(&mut src), kp(&mut n_i64)],
                )?;
                self.tp_allreduce_bf16(ws.routed_out, n, m, stream)?;
                return Ok(true);
            }
        }
        if self.sharded_latent_up {
            self.dense_linear_row_parallel(
                ws,
                stream,
                &moe.latent_up,
                x_latent,
                ws.routed_out,
                m,
            )?;
        } else {
            self.dense_linear(ws, stream, &moe.latent_up, x_latent, ws.routed_out, m)?;
        }
        Ok(false)
    }

    fn dense_linear(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        w: &Nvfp4DenseW,
        x_bf16: CuDevicePtr,
        y_bf16: CuDevicePtr,
        m: usize,
    ) -> Result<()> {
        self.dense_linear_ex(ws, stream, w, (x_bf16, y_bf16), m, false)
    }

    fn dense_linear_ex(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        w: &Nvfp4DenseW,
        io: (CuDevicePtr, CuDevicePtr),
        m: usize,
        fuse_relu2: bool,
    ) -> Result<()> {
        let (x_bf16, y_bf16) = io;
        if m < self.tuning.dense_cublas_min_m {
            let mut u8p = w.u8_ptr;
            let mut scp = w.sc_ptr;
            let mut ts = w.tensor_scale;
            let mut x = x_bf16;
            let mut y = y_bf16;
            let mut n = w.rows;
            let mut k = w.cols;
            let mut m_i32 = m as i32;
            let (kern, rows_per_cta, block_threads) = select_nvfp4_gemv_ex(
                w.cols,
                w.rows,
                fuse_relu2,
                m,
                self.tuning.use_gemv_occ,
                (self.has_k2048_gemv, self.has_k384_gemv, self.has_k6144_gemv),
            );
            self.drv.launch(
                self.drv.func(kern),
                ((w.rows as u32).div_ceil(rows_per_cta), 1, 1),
                (block_threads, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut u8p),
                    kp(&mut scp),
                    kp(&mut ts),
                    kp(&mut x),
                    kp(&mut y),
                    kp(&mut n),
                    kp(&mut k),
                    kp(&mut m_i32),
                ],
            )?;
            if fuse_relu2 && w.cols != 3072 {
                self.launch_clamped_relu2_bf16(stream, y_bf16, m * w.rows as usize)?;
            }
            return Ok(());
        }

        if let Some(ref lt) = self.cublaslt {
            if m > 8 && w.rows % 16 == 0 && w.cols % 32 == 0 {
                let m_pad = m.div_ceil(16) * 16;
                let mut x = x_bf16;
                let mut qu8 = ws.act_fp4_u8;
                let mut qsc = ws.act_fp4_sc;
                let mut ats = ACT_NVFP4_TS;
                let mut m_act_i32 = m as i32;
                let mut m_pad_i32 = m_pad as i32;
                let mut k_i32 = w.cols;
                let k_blocks = (w.cols as u32) / 16;
                let (q_fn, q_grid, q_block) = if self.tuning.use_quant_swz_v2 {
                    (
                        "nc_quantize_bf16_to_nvfp4_swz_v2",
                        (m_pad as u32, k_blocks.div_ceil(64), 1),
                        (64, 1, 1),
                    )
                } else {
                    (
                        "nc_quantize_bf16_to_nvfp4_swz",
                        (m_pad as u32, k_blocks.div_ceil(16), 1),
                        (256, 1, 1),
                    )
                };
                self.drv.launch(
                    self.drv.func(q_fn),
                    q_grid,
                    q_block,
                    0,
                    stream,
                    &mut [
                        kp(&mut x),
                        kp(&mut qu8),
                        kp(&mut qsc),
                        kp(&mut ats),
                        kp(&mut m_act_i32),
                        kp(&mut m_pad_i32),
                        kp(&mut k_i32),
                    ],
                )?;
                if lt.gemm_fp4(
                    stream,
                    &Fp4GemmSpec {
                        m: m_pad_i32,
                        n: w.rows,
                        k: w.cols,
                        w_u8: w.u8_ptr,
                        w_sc_swz: w.sc_swz_ptr,
                        x_u8: ws.act_fp4_u8,
                        x_sc_swz: ws.act_fp4_sc,
                        y_ptr: y_bf16,
                        alpha: w.tensor_scale * ACT_NVFP4_TS,
                        out_f32: false,
                    },
                ) {
                    if fuse_relu2 {
                        self.launch_clamped_relu2_bf16(stream, y_bf16, m * w.rows as usize)?;
                    }
                    return Ok(());
                }
            }

            let mut u8p = w.u8_ptr;
            let mut scp = w.sc_ptr;
            let mut ts = w.tensor_scale;
            let mut deq = ws.deq_w_bf16;
            let mut n = w.rows;
            let mut k = w.cols;
            let k_blocks = (w.cols as u32) / 16;
            self.drv.launch(
                self.drv.func("nc_dequant_nvfp4_to_bf16"),
                (w.rows as u32, k_blocks.div_ceil(16), 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut u8p),
                    kp(&mut scp),
                    kp(&mut ts),
                    kp(&mut deq),
                    kp(&mut n),
                    kp(&mut k),
                ],
            )?;
            if lt.gemm_bf16(
                stream,
                &Bf16GemmSpec {
                    m: m as i32,
                    n: w.rows,
                    k: w.cols,
                    out_ld: w.rows,
                    w_bf16: ws.deq_w_bf16,
                    x_bf16,
                    y_ptr: y_bf16,
                    out_f32: false,
                },
            ) {
                if fuse_relu2 {
                    self.launch_clamped_relu2_bf16(stream, y_bf16, m * w.rows as usize)?;
                }
                return Ok(());
            }
        }

        let mut r0 = 0usize;
        while r0 < m {
            let chunk = (m - r0).min(8);
            self.dense_linear_ex(
                ws,
                stream,
                w,
                (
                    x_bf16 + (r0 * w.cols as usize * 2) as u64,
                    y_bf16 + (r0 * w.rows as usize * 2) as u64,
                ),
                chunk,
                fuse_relu2,
            )?;
            r0 += chunk;
        }
        Ok(())
    }

    fn bf16_linear(
        &self,
        stream: CuStream,
        w_bf16: CuDevicePtr,
        x_bf16: CuDevicePtr,
        y_bf16: CuDevicePtr,
        dims: (usize, usize, usize),
    ) -> Result<()> {
        let (n, k, m) = dims;
        if m >= self.tuning.dense_cublas_min_m
            && let Some(ref lt) = self.cublaslt
            && lt.gemm_bf16(
                stream,
                &Bf16GemmSpec {
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                    out_ld: n as i32,
                    w_bf16,
                    x_bf16,
                    y_ptr: y_bf16,
                    out_f32: false,
                },
            )
        {
            return Ok(());
        }
        if use_bf16_r1_kernel(n, m, self.tuning.use_bf16_r1) {
            let mut wp = w_bf16;
            let mut xp = x_bf16;
            let mut yp = y_bf16;
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut mi = m as i32;
            return self.drv.launch(
                self.drv.func("nc_gemv_bf16_r1_to_bf16"),
                (n as u32, 1, 1),
                (64, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut wp),
                    kp(&mut xp),
                    kp(&mut yp),
                    kp(&mut ni),
                    kp(&mut ki),
                    kp(&mut mi),
                ],
            );
        }
        let mut r0 = 0usize;
        while r0 < m {
            let chunk = (m - r0).min(8);
            let mut wp = w_bf16;
            let mut xp = x_bf16 + (r0 * k * 2) as u64;
            let mut yp = y_bf16 + (r0 * n * 2) as u64;
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut mi = chunk as i32;
            self.drv.launch(
                self.drv.func("nc_gemv_bf16_to_bf16"),
                ((n as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut wp),
                    kp(&mut xp),
                    kp(&mut yp),
                    kp(&mut ni),
                    kp(&mut ki),
                    kp(&mut mi),
                ],
            )?;
            r0 += chunk;
        }
        Ok(())
    }

    fn bf16_linear_f32(
        &self,
        stream: CuStream,
        w_bf16: CuDevicePtr,
        x_bf16: CuDevicePtr,
        y_f32: CuDevicePtr,
        dims: (usize, usize, usize),
    ) -> Result<()> {
        let (n, k, m) = dims;
        if m >= self.tuning.dense_cublas_min_m
            && let Some(ref lt) = self.cublaslt
            && lt.gemm_bf16(
                stream,
                &Bf16GemmSpec {
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                    out_ld: n as i32,
                    w_bf16,
                    x_bf16,
                    y_ptr: y_f32,
                    out_f32: true,
                },
            )
        {
            return Ok(());
        }
        if use_bf16_r1_kernel(n, m, self.tuning.use_bf16_r1) {
            let mut wp = w_bf16;
            let mut xp = x_bf16;
            let mut yp = y_f32;
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut mi = m as i32;
            return self.drv.launch(
                self.drv.func("nc_gemv_bf16_r1_to_f32"),
                (n as u32, 1, 1),
                (64, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut wp),
                    kp(&mut xp),
                    kp(&mut yp),
                    kp(&mut ni),
                    kp(&mut ki),
                    kp(&mut mi),
                ],
            );
        }
        let mut r0 = 0usize;
        while r0 < m {
            let chunk = (m - r0).min(8);
            let mut wp = w_bf16;
            let mut xp = x_bf16 + (r0 * k * 2) as u64;
            let mut yp = y_f32 + (r0 * n * 4) as u64;
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut mi = chunk as i32;
            self.drv.launch(
                self.drv.func("nc_gemv_bf16_to_f32"),
                ((n as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [
                    kp(&mut wp),
                    kp(&mut xp),
                    kp(&mut yp),
                    kp(&mut ni),
                    kp(&mut ki),
                    kp(&mut mi),
                ],
            )?;
            r0 += chunk;
        }
        Ok(())
    }

    fn run_target_lm_head(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        x_bf16: CuDevicePtr,
        y_f32: CuDevicePtr,
        m: usize,
    ) -> Result<()> {
        match self.target_lm_head {
            TargetLmHeadW::Fp8Block32 { u8_ptr, sc_ptr } => {
                if self.tuning.use_fp8_lm_head_tc
                    && let Some(tc_fn) = select_lm_head_fp8_tc_kernel(m)
                {
                    let mut u8p = u8_ptr;
                    let mut scp = sc_ptr;
                    let mut xp = x_bf16;
                    let mut yp = y_f32;
                    let mut ni = self.local_vocab as i32;
                    let mut ki = HIDDEN_SIZE as i32;
                    let mut mi = m as i32;
                    return self.drv.launch(
                        self.drv.func(tc_fn),
                        ((self.local_vocab as u32).div_ceil(64), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            kp(&mut u8p),
                            kp(&mut scp),
                            kp(&mut xp),
                            kp(&mut yp),
                            kp(&mut ni),
                            kp(&mut ki),
                            kp(&mut mi),
                        ],
                    );
                }
                if m >= self.tuning.lm_head_cublas_min_m
                    && let Some(ref lt) = self.cublaslt
                {
                    const TILE_N: usize = 16_384;
                    let k_blk32 = HIDDEN_SIZE / 32;
                    let mut row0 = 0usize;
                    let mut all_ok = true;
                    while row0 < self.local_vocab {
                        let rows = (self.local_vocab - row0).min(TILE_N);
                        let mut u8p = u8_ptr + (row0 * HIDDEN_SIZE) as u64;
                        let mut scp = sc_ptr + (row0 * k_blk32 * 4) as u64;
                        let mut deq = ws.deq_w_bf16;
                        let mut ni = rows as i32;
                        let mut ki = HIDDEN_SIZE as i32;
                        self.drv.launch(
                            self.drv.func("nc_dequant_fp8_block32_to_bf16"),
                            (rows as u32, (k_blk32 as u32).div_ceil(8), 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut [kp(&mut u8p), kp(&mut scp), kp(&mut deq), kp(&mut ni), kp(&mut ki)],
                        )?;
                        if !lt.gemm_bf16(
                            stream,
                            &Bf16GemmSpec {
                                m: m as i32,
                                n: rows as i32,
                                k: HIDDEN_SIZE as i32,
                                out_ld: self.local_vocab as i32,
                                w_bf16: ws.deq_w_bf16,
                                x_bf16,
                                y_ptr: y_f32 + (row0 * 4) as u64,
                                out_f32: true,
                            },
                        ) {
                            all_ok = false;
                            break;
                        }
                        row0 += rows;
                    }
                    if all_ok {
                        return Ok(());
                    }
                }
                let mut r0 = 0usize;
                while r0 < m {
                    let chunk = (m - r0).min(8);
                    let mut u8p = u8_ptr;
                    let mut scp = sc_ptr;
                    let mut xp = x_bf16 + (r0 * HIDDEN_SIZE * 2) as u64;
                    let mut yp = y_f32 + (r0 * self.local_vocab * 4) as u64;
                    let mut ni = self.local_vocab as i32;
                    let mut ki = HIDDEN_SIZE as i32;
                    let mut mi = chunk as i32;
                    let lm_kern = match chunk {
                        1 => "nc_lm_head_fp8_b1",
                        2 => "nc_lm_head_fp8_b2",
                        3..=4 => "nc_lm_head_fp8_b4",
                        _ => "nc_lm_head_fp8_b8",
                    };
                    self.drv.launch(
                        self.drv.func(lm_kern),
                        ((self.local_vocab as u32).div_ceil(8), 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut [
                            kp(&mut u8p),
                            kp(&mut scp),
                            kp(&mut xp),
                            kp(&mut yp),
                            kp(&mut ni),
                            kp(&mut ki),
                            kp(&mut mi),
                        ],
                    )?;
                    r0 += chunk;
                }
            }
            TargetLmHeadW::Bf16(w_ptr) => {
                if m >= self.tuning.lm_head_cublas_min_m
                    && let Some(ref lt) = self.cublaslt
                    && lt.gemm_bf16(
                        stream,
                        &Bf16GemmSpec {
                            m: m as i32,
                            n: self.local_vocab as i32,
                            k: HIDDEN_SIZE as i32,
                            out_ld: self.local_vocab as i32,
                            w_bf16: w_ptr,
                            x_bf16,
                            y_ptr: y_f32,
                            out_f32: true,
                        },
                    )
                {
                    return Ok(());
                }
                let mut r0 = 0usize;
                while r0 < m {
                    let chunk = (m - r0).min(8);
                    let mut wp = w_ptr;
                    let mut xp = x_bf16 + (r0 * HIDDEN_SIZE * 2) as u64;
                    let mut yp = y_f32 + (r0 * self.local_vocab * 4) as u64;
                    let mut ni = self.local_vocab as i32;
                    let mut ki = HIDDEN_SIZE as i32;
                    let mut mi = chunk as i32;
                    self.drv.launch(
                        self.drv.func("nc_gemv_bf16_to_f32"),
                        ((self.local_vocab as u32).div_ceil(8), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [
                            kp(&mut wp),
                            kp(&mut xp),
                            kp(&mut yp),
                            kp(&mut ni),
                            kp(&mut ki),
                            kp(&mut mi),
                        ],
                    )?;
                    r0 += chunk;
                }
            }
            TargetLmHeadW::Nvfp4(w) => {
                if w.cols as usize != HIDDEN_SIZE {
                    bail!(
                        "NVFP4 target LM head requires K == HIDDEN_SIZE ({HIDDEN_SIZE}), got {}",
                        w.cols
                    );
                }
                let mut r0 = 0usize;
                while r0 < m {
                    let chunk = (m - r0).min(MAX_MTP_WIN);
                    let kern = match chunk {
                        1 => "nc_gemv_nvfp4_f32_b1",
                        2..=4 => "nc_gemv_nvfp4_f32_b4",
                        5 => "nc_gemv_nvfp4_f32_b5",
                        _ => "nc_gemv_nvfp4_f32_b6",
                    };
                    let mut u8p = w.u8_ptr;
                    let mut scp = w.sc_ptr;
                    let mut ts = w.tensor_scale;
                    let mut xp = x_bf16 + (r0 * HIDDEN_SIZE * 2) as u64;
                    let mut yp = y_f32 + (r0 * self.local_vocab * 4) as u64;
                    let mut ni = w.rows;
                    let mut ki = w.cols;
                    let mut mi = chunk as i32;
                    self.drv.launch(
                        self.drv.func(kern),
                        ((w.rows as u32).div_ceil(8), 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut [
                            kp(&mut u8p),
                            kp(&mut scp),
                            kp(&mut ts),
                            kp(&mut xp),
                            kp(&mut yp),
                            kp(&mut ni),
                            kp(&mut ki),
                            kp(&mut mi),
                        ],
                    )?;
                    r0 += chunk;
                }
            }
        }
        Ok(())
    }

    fn launch_clamped_relu2_bf16(
        &self,
        stream: CuStream,
        y_bf16: CuDevicePtr,
        elems: usize,
    ) -> Result<()> {
        let mut yp = y_bf16;
        let mut n_el = elems as i64;
        if elems.is_multiple_of(8) {
            self.drv.launch(
                self.drv.func("nc_clamped_relu2_bf16_vec8"),
                (((elems / 8) as u32).div_ceil(256).max(1), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [kp(&mut yp), kp(&mut n_el)],
            )
        } else {
            self.drv.launch(
                self.drv.func("nc_clamped_relu2_bf16"),
                ((elems as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut [kp(&mut yp), kp(&mut n_el)],
            )
        }
    }

    fn launch_rmsnorm(
        &self,
        stream: CuStream,
        x: CuDevicePtr,
        w: CuDevicePtr,
        out: CuDevicePtr,
        d: usize,
        m: usize,
    ) -> Result<()> {
        let mut xp = x;
        let mut wp = w;
        let mut op = out;
        let mut di = d as i32;
        let mut mi = m as i32;
        let mut eps = nemochonk_core::NORM_EPS;
        self.drv.launch(
            self.drv.func("nc_rmsnorm_bf16"),
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut [
                kp(&mut xp),
                kp(&mut wp),
                kp(&mut op),
                kp(&mut di),
                kp(&mut mi),
                kp(&mut eps),
            ],
        )
    }
}

impl Drop for NemoChonkGpuEngine {
    fn drop(&mut self) {
        self.print_profile_summary("drop");
        let _ = self.drv.sync_stream(self.drv.main_stream);
        for (_, exec) in self.graph_decode_batch.drain() {
            self.drv.destroy_graph_exec(exec.0);
        }
        for (_, exec) in self.graph_mtp.drain() {
            self.drv.destroy_graph_exec(exec.0);
        }
        for (_, pair) in self.green_pairs.drain() {
            self.drv.destroy_green_ctx_pair(pair);
        }
        self.host_staging.release(&self.drv);
        self.compute_staging.release(&self.drv);
        if let Some(SendEvent(ev)) = self.compute_done_event.take() {
            self.drv.destroy_event(ev);
        }
        self.hot_io.release(&self.drv);
        self.drv.free(self.decode_ws.backing);
        self.drv.free(self.compute_ws.backing);
        self.drv.free(self.d_page_tables);
        self.drv.free(self.slot_last_hidden);
        self.drv.free(self.gdp_ssm_slab);
        self.drv.free(self.gdp_conv_slab);
        self.drv.free(self.gdp_ssm_snaps);
        self.drv.free(self.gdp_conv_snaps);
        self.drv.free(self.gdp_replay_buf);
        self.drv.free(self.gdp_a_logs);
        self.drv.free(self.gdp_dt_biases);
        self.drv.free(self.d_small_ints);
        self.drv.free(self.prefix_ssm_slab);
        self.drv.free(self.prefix_conv_slab);
        self.drv.free(self.prefix_last_hidden);
        if self.vis_rows_dev != 0 {
            self.drv.free(self.vis_rows_dev);
        }
        if self.vis_offs_dev != 0 {
            self.drv.free(self.vis_offs_dev);
        }
        if self.lm_head_r4 != 0 {
            self.drv.free(self.lm_head_r4);
        }
        for slab in self.main_kv_pools.drain(..) {
            self.drv.free_vmm_slab(slab);
        }
        for slab in self.main_idx_pools.drain(..) {
            self.drv.free_vmm_slab(slab);
        }
        if let Some(slab) = self.mtp_kv_pool.take() {
            self.drv.free_vmm_slab(slab);
        }
        if let Some(slab) = self.mtp_idx_pool.take() {
            self.drv.free_vmm_slab(slab);
        }
        self.cublaslt.take();
        self.drv.free(self.cublaslt_ws);
        self.drv.free(self.cublaslt_compute_ws);
        self.weight_backing.release(&self.drv);
    }
}

#[cfg(any(target_os = "linux", test))]
fn boot_io_pin_cpus_for(num_cpus: usize) -> Vec<usize> {
    if num_cpus >= 20 {
        return (0..num_cpus).filter(|&c| c != 15).collect();
    }
    Vec::new()
}

fn default_io_pin_cpus() -> Vec<usize> {
    #[cfg(target_os = "linux")]
    {
        let n = std::thread::available_parallelism()
            .map(|x| x.get())
            .unwrap_or(0);
        return boot_io_pin_cpus_for(n);
    }
    #[cfg(not(target_os = "linux"))]
    Vec::new()
}

fn boot_preload_bytes(preload_gib: usize, data_len: usize) -> usize {
    if preload_gib == 0 || data_len <= (256 << 20) {
        return 0;
    }
    let want = preload_gib.saturating_mul(1usize << 30).min(data_len);
    want & !(1024 * 1024 - 1)
}

fn preload_ncbin_prefix_into_host(
    ncbin_path: &Path,
    data_offset: u64,
    preload_len: usize,
    opts: &StreamLoadOptions,
) -> Result<(AlignedHostBuffer, f64)> {
    let t0 = Instant::now();
    let mut buf = AlignedHostBuffer::new(preload_len)?;
    let pool = DirectReadPool::open(ncbin_path, opts.num_readers, opts.direct_io, &opts.pin_cpus)?;
    let chunk_bytes = opts.chunk_bytes.max(1024 * 1024);
    let num_chunks = preload_len.div_ceil(chunk_bytes);
    let max_inflight = 64usize.min(num_chunks);
    let base_ptr = buf.as_mut_ptr();
    let (mut next_off, mut inflight, mut completed) = (0usize, 0usize, 0usize);
    while completed < num_chunks {
        while next_off < preload_len && inflight < max_inflight {
            let len = (preload_len - next_off).min(chunk_bytes);
            unsafe {
                pool.submit(ReadJob {
                    dst_ptr: base_ptr.add(next_off),
                    file_offset: data_offset + next_off as u64,
                    len,
                    tag: 0,
                })?;
            }
            next_off += len;
            inflight += 1;
        }
        let comp = pool.recv()?;
        comp.result?;
        inflight -= 1;
        completed += 1;
    }
    Ok((buf, t0.elapsed().as_secs_f64() * 1000.0))
}

fn stream_ncbin_into_vmm(
    drv: &CudaDriver,
    ncbin_path: impl AsRef<Path>,
    range: (u64, usize, usize),
    dst_base: CuDevicePtr,
    opts: &StreamLoadOptions,
    tp_size: u32,
    mut vmm_pf: Option<(&mut VmmSlab, &mut VmmHandlePrefetcher)>,
) -> Result<()> {
    let (data_offset, start_off, data_len) = range;
    let tail_len = data_len.saturating_sub(start_off);
    if tail_len == 0 {
        return drv.sync_stream(drv.main_stream);
    }
    let slot_bytes = opts.chunk_bytes.max(1024 * 1024);
    let num_chunks = tail_len.div_ceil(slot_bytes);
    let env_ring_mib = std::env::var("PERENCE_DIRECT_IO_RING_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    let ring_slots = compute_direct_io_ring_slots(num_chunks, slot_bytes, env_ring_mib, tp_size);
    let ev_stride = direct_io_event_stride(ring_slots);
    let total_bytes = ring_slots * slot_bytes;
    let align_layout = std::alloc::Layout::from_size_align(total_bytes, 4096)?;
    let (slab_ptr, pinned) = match drv.alloc_pinned_host(total_bytes) {
        Some(p) => (p, true),
        None => {
            let p = unsafe { std::alloc::alloc(align_layout) };
            if p.is_null() {
                bail!("failed to allocate O_DIRECT ring buffer ({total_bytes} B)");
            }
            (p, false)
        }
    };
    let mut ev_ring: Vec<(CuEvent, u64)> = (0..16)
        .filter_map(|_| drv.create_event(true).ok().map(|e| (e, 0u64)))
        .collect();
    let res = (|| -> Result<()> {
        let pool = DirectReadPool::open(
            ncbin_path.as_ref(),
            opts.num_readers,
            opts.direct_io,
            &opts.pin_cpus,
        )?;
        let (mut next_off, mut completed, mut next_seq, mut synced_seq, mut ev_idx) =
            (start_off, 0usize, 1u64, 0u64, 0usize);
        let mut slot_seq = vec![0u64; ring_slots];
        let mut free_slots: VecDeque<usize> = (0..ring_slots).collect();
        while completed < num_chunks {
            while next_off < data_len
                && let Some(idx) = free_slots.pop_front()
            {
                let need = slot_seq[idx];
                if need > synced_seq {
                    match ev_ring
                        .iter()
                        .filter(|&&(_, s)| s >= need)
                        .min_by_key(|&&(_, s)| s)
                        .copied()
                    {
                        Some((ev, s)) => {
                            drv.sync_event(ev)?;
                            synced_seq = synced_seq.max(s);
                        }
                        None => {
                            drv.sync_stream(drv.main_stream)?;
                            synced_seq = next_seq.saturating_sub(1);
                        }
                    }
                }
                let len = (data_len - next_off).min(slot_bytes);
                let job = ReadJob {
                    dst_ptr: unsafe { slab_ptr.add(idx * slot_bytes) },
                    file_offset: data_offset + next_off as u64,
                    len,
                    tag: idx,
                };
                unsafe { pool.submit(job)? };
                next_off += len;
            }
            let comp = pool.recv()?;
            comp.result?;
            let idx = comp.tag;
            let host_slice = unsafe {
                std::slice::from_raw_parts(slab_ptr.add(idx * slot_bytes), comp.len)
            };
            let dst_off = (comp.file_offset - data_offset) as usize;
            if let Some((slab, pf)) = vmm_pf.as_mut() {
                drv.vmm_map_through(slab, pf, dst_off + comp.len)?;
            }
            drv.htod_async(dst_base + dst_off as u64, host_slice, drv.main_stream)?;
            slot_seq[idx] = next_seq;
            if next_seq.is_multiple_of(ev_stride) && !ev_ring.is_empty() {
                let (ev, s) = &mut ev_ring[ev_idx];
                drv.record_event(*ev, drv.main_stream)?;
                *s = next_seq;
                ev_idx = (ev_idx + 1) % ev_ring.len();
            }
            next_seq += 1;
            free_slots.push_back(idx);
            completed += 1;
        }
        drv.sync_stream(drv.main_stream)
    })();
    for (ev, _) in ev_ring {
        drv.destroy_event(ev);
    }
    if pinned {
        drv.free_pinned_host(slab_ptr);
    } else {
        unsafe { std::alloc::dealloc(slab_ptr, align_layout) };
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_mtp_depth_picks_expected_tps_optimum_and_recovers_on_switch() {
        let step_ms = [20.2f32, 23.8, 25.2, 26.8, 28.4];

        let btree = MtpDepthTracker::from_survival([0.52, 0.19, 0.05, 0.01, 0.0]);
        assert_eq!(pick_optimal_mtp_depth(3, &btree, step_ms), 1);

        let prose = MtpDepthTracker::from_survival([0.56, 0.21, 0.10, 0.04, 0.01]);
        assert_eq!(pick_optimal_mtp_depth(3, &prose, step_ms), 1);

        let rust_code = MtpDepthTracker::from_survival([0.71, 0.42, 0.25, 0.14, 0.07]);
        assert_eq!(pick_optimal_mtp_depth(3, &rust_code, step_ms), 3);

        let json_bp = MtpDepthTracker::from_survival([0.90, 0.80, 0.70, 0.60, 0.50]);
        assert_eq!(pick_optimal_mtp_depth(5, &json_bp, step_ms), 5);

        let mut tracker = MtpDepthTracker::default();
        for _ in 0..20 {
            tracker.observe(1, 0, 20.2);
        }
        assert_eq!(pick_optimal_mtp_depth(3, &tracker, step_ms), 1);
        for _ in 0..12 {
            tracker.observe(1, 1, 20.2);
        }
        assert!(
            pick_optimal_mtp_depth(3, &tracker, step_ms) >= 2,
            "switching from prose to predictable code must recover depth >= 2"
        );
    }

    #[test]
    fn score_stride_bucket_handles_sub_topk_and_pow2_buckets() {
        assert_eq!(bucket_score_stride(0, 64, 2048, 1_048_576), None);
        assert_eq!(bucket_score_stride(2047, 64, 2048, 1_048_576), None);
        assert_eq!(bucket_score_stride(2048, 64, 2048, 1_048_576), Some(4096));
        assert_eq!(bucket_score_stride(3584, 64, 2048, 1_048_576), Some(4096));
        assert_eq!(bucket_score_stride(4095, 64, 2048, 1_048_576), Some(4096));
        assert_eq!(bucket_score_stride(4096, 64, 2048, 1_048_576), Some(8192));
        assert_eq!(bucket_score_stride(10_000, 64, 2048, 12_288), Some(12_288));
    }

    #[test]
    fn speculative_rejection_sampling_preserves_exact_target_distribution() {
        let p = [0.35f32, 0.30, 0.20, 0.15];
        let q_stoch = [0.32f32, 0.34, 0.19, 0.15];
        let q_greedy = [1.0f32, 0.0, 0.0, 0.0];

        let trials = 200_000usize;
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_u = || -> f32 {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let sample_cat = |probs: &[f32], u: f32| -> usize {
            let mut acc = 0.0f32;
            for (i, &pr) in probs.iter().enumerate() {
                acc += pr;
                if u <= acc {
                    return i;
                }
            }
            probs.len() - 1
        };

        let mut counts_s = [0usize; 4];
        let mut acc_s = 0usize;
        let mut acc_g = 0usize;
        for _ in 0..trials {
            let d = sample_cat(&q_stoch, next_u());
            let (tok, accepted) =
                speculative_verify_step(&p, &q_stoch, d, next_u(), next_u());
            counts_s[tok] += 1;
            if accepted {
                acc_s += 1;
            }
            let dg = sample_cat(&q_greedy, next_u());
            let (_, accepted_g) =
                speculative_verify_step(&p, &q_greedy, dg, next_u(), next_u());
            if accepted_g {
                acc_g += 1;
            }
        }
        let tv: f32 = p
            .iter()
            .zip(counts_s.iter())
            .map(|(&pt, &c)| (pt - c as f32 / trials as f32).abs())
            .sum::<f32>()
            * 0.5;
        assert!(tv < 0.008, "TV distance {tv} too high");
        let rate_s = acc_s as f32 / trials as f32;
        let rate_g = acc_g as f32 / trials as f32;
        assert!(rate_s > 0.90, "stochastic accept rate {rate_s} should exceed 0.90");
        assert!(rate_g < 0.37, "greedy accept rate {rate_g} should be ~0.35");
    }

    #[test]
    fn dsa_uses_splitk_when_batched_decode_would_underfill_gb10_sms() {
        assert!(!dsa_uses_fused16(8, 8, 24));
        assert!(!dsa_uses_fused16(16, 16, 24));
        assert!(dsa_uses_fused16(8, 1, 24));
        assert!(dsa_uses_fused16(24, 24, 24));
    }

    #[test]
    fn packed_decode_meta_roundtrips_all_five_arrays() {
        let mut buf = Vec::new();
        let layout = pack_decode_meta(
            &mut buf,
            &[10, 20, 30],
            &[1, 2, 3],
            &[100, 101, 102],
            &[0, 1, 2, 3],
            &[1, 2, 3],
        );
        assert_eq!(layout.total_bytes, buf.len());
        let ints: &[i32] = bytemuck::cast_slice(&buf);
        assert_eq!(&ints[layout.tok_ids_off / 4..layout.tok_ids_off / 4 + 3], &[10, 20, 30]);
        assert_eq!(&ints[layout.tok_slots_off / 4..layout.tok_slots_off / 4 + 3], &[1, 2, 3]);
        assert_eq!(&ints[layout.tok_pos_off / 4..layout.tok_pos_off / 4 + 3], &[100, 101, 102]);
        assert_eq!(&ints[layout.seq_starts_off / 4..layout.seq_starts_off / 4 + 4], &[0, 1, 2, 3]);
        assert_eq!(&ints[layout.seq_slots_off / 4..layout.seq_slots_off / 4 + 3], &[1, 2, 3]);
    }

    #[test]
    fn weight_load_mode_parses_all_variants_and_defaults_to_staged() {
        assert_eq!(WeightLoadMode::parse("staged"), WeightLoadMode::Staged);
        assert_eq!(WeightLoadMode::parse("unknown"), WeightLoadMode::Staged);
        assert_eq!(
            WeightLoadMode::parse("vmm_host_numa"),
            WeightLoadMode::VmmHostNuma
        );
        assert_eq!(
            WeightLoadMode::parse("host_register"),
            WeightLoadMode::HostRegister
        );
        assert_eq!(
            WeightLoadMode::parse("host_alloc"),
            WeightLoadMode::HostAlloc
        );
    }

    #[test]
    fn select_nvfp4_gemv_routes_k4096_b5_b6_and_occ_variants() {
        assert_eq!(
            select_nvfp4_gemv(4096, 3072, false, 1, true),
            ("nc_gemv_nvfp4_k4096_b1", 4, 128)
        );
        assert_eq!(
            select_nvfp4_gemv(4096, 3072, false, 5, true),
            ("nc_gemv_nvfp4_k4096_b5", 4, 128)
        );
        assert_eq!(
            select_nvfp4_gemv(4096, 3072, false, 6, true),
            ("nc_gemv_nvfp4_k4096_b6", 4, 128)
        );
        assert_eq!(
            select_nvfp4_gemv(3072, 768, false, 1, true),
            ("nc_gemv_nvfp4_k3072_r4_b1", 4, 64)
        );
        assert_eq!(
            select_nvfp4_gemv(3072, 18432, false, 1, true),
            ("nc_gemv_nvfp4_k3072_b1", 8, 128)
        );
        assert_eq!(
            select_nvfp4_gemv(1536, 3072, false, 4, true),
            ("nc_gemv_nvfp4_k1536_r8_b4", 8, 64)
        );
        assert_eq!(
            select_nvfp4_gemv(768, 3072, false, 2, true),
            ("nc_gemv_nvfp4_k768_r8_b2", 8, 32)
        );
        assert_eq!(
            select_nvfp4_gemv(3072, 4096, true, 6, true),
            ("nc_gemv_nvfp4_k3072_relu2_b6", 8, 128)
        );
    }

    #[test]
    fn select_lm_head_tc_and_r4_scan_cover_full_batch_and_mtp_d5() {
        assert_eq!(select_r4_scan_kernel(1), "nc_lm_head_r4_scan_b1");
        assert_eq!(select_r4_scan_kernel(3), "nc_lm_head_r4_scan_b3");
        assert_eq!(select_r4_scan_kernel(5), "nc_lm_head_r4_scan_b5");
        assert_eq!(select_r4_scan_kernel(6), "nc_lm_head_r4_scan_b6");
        assert_eq!(select_lm_head_fp8_tc_kernel(8), None);
        assert_eq!(
            select_lm_head_fp8_tc_kernel(16),
            Some("nc_lm_head_fp8_tc_m16")
        );
        assert_eq!(
            select_lm_head_fp8_tc_kernel(32),
            Some("nc_lm_head_fp8_tc_m32")
        );
        assert_eq!(
            select_lm_head_fp8_tc_kernel(64),
            Some("nc_lm_head_fp8_tc_m64")
        );
        assert_eq!(select_lm_head_fp8_tc_kernel(65), None);
        assert!(use_bf16_r1_kernel(512, 1, true));
        assert!(use_bf16_r1_kernel(96, 4, true));
        assert!(!use_bf16_r1_kernel(512, 5, true));
    }

    #[test]
    fn round2_fused_lm_head_moe_dsa_and_gdp_replay_helpers() {
        assert_eq!(select_lm_head_fp8_tc_fused_kernel(8, true), None);
        assert_eq!(
            select_lm_head_fp8_tc_fused_kernel(16, true),
            Some(("nc_lm_head_fp8_tc_m16_argmax", 192))
        );
        assert_eq!(
            select_lm_head_fp8_tc_fused_kernel(32, true),
            Some(("nc_lm_head_fp8_tc_m32_argmax", 192))
        );
        assert_eq!(
            select_lm_head_fp8_tc_fused_kernel(64, true),
            Some(("nc_lm_head_fp8_tc_m64_argmax", 192))
        );
        assert_eq!(
            select_lm_head_fp8_tc_fused_kernel(16, false),
            Some(("nc_lm_head_fp8_tc_m16_top4", 768))
        );
        assert_eq!(
            select_lm_head_fp8_tc_fused_kernel(32, false),
            Some(("nc_lm_head_fp8_tc_m32_top4", 768))
        );
        assert_eq!(
            select_lm_head_fp8_tc_fused_kernel(64, false),
            Some(("nc_lm_head_fp8_tc_m64_top4", 768))
        );
        assert_eq!(select_lm_head_fp8_tc_fused_kernel(65, false), None);

        assert_eq!(
            select_moe_grouped_plan(3, 4, 64, 65, 64, true),
            None
        );
        assert_eq!(
            select_moe_grouped_plan(4, 4, 64, 65, 64, true),
            Some(MoeGroupedPlan {
                tile_cap: 8,
                w1_kern: "nc_moe_nvfp4_w1_grouped",
                w1_x_grid: (MOE_EXPERT_HIDDEN_DIM / 32) as u32,
                w2_kern: MoeW2Kind::SparseUnion,
            })
        );
        assert_eq!(
            select_moe_grouped_plan(8, 4, 64, 65, 64, false),
            Some(MoeGroupedPlan {
                tile_cap: 8,
                w1_kern: "nc_moe_nvfp4_w1_grouped",
                w1_x_grid: (MOE_EXPERT_HIDDEN_DIM / 32) as u32,
                w2_kern: MoeW2Kind::Sparse,
            })
        );
        assert_eq!(
            select_moe_grouped_plan(16, 4, 64, 65, 64, true),
            Some(MoeGroupedPlan {
                tile_cap: 16,
                w1_kern: "nc_moe_nvfp4_w1_grouped_b16",
                w1_x_grid: (MOE_EXPERT_HIDDEN_DIM / 32) as u32,
                w2_kern: MoeW2Kind::Sparse,
            })
        );
        assert_eq!(
            select_moe_grouped_plan(64, 4, 64, 65, 64, true),
            Some(MoeGroupedPlan {
                tile_cap: 64,
                w1_kern: "nc_moe_nvfp4_w1_grouped_b64_mxf4",
                w1_x_grid: (MOE_EXPERT_HIDDEN_DIM / 64) as u32,
                w2_kern: MoeW2Kind::GroupedTc,
            })
        );
        assert_eq!(
            select_moe_grouped_plan(64, 4, 128, 65, 128, true),
            Some(MoeGroupedPlan {
                tile_cap: 16,
                w1_kern: "nc_moe_nvfp4_w1_grouped_b16",
                w1_x_grid: (MOE_EXPERT_HIDDEN_DIM / 32) as u32,
                w2_kern: MoeW2Kind::Sparse,
            })
        );
        // Decoupled W1 MXF4 + W2 Sparse: keeps b64_mxf4 speedup without paying slow w2_tc.
        assert_eq!(
            select_moe_grouped_plan(64, 4, 64, 65, 128, true),
            Some(MoeGroupedPlan {
                tile_cap: 64,
                w1_kern: "nc_moe_nvfp4_w1_grouped_b64_mxf4",
                w1_x_grid: (MOE_EXPERT_HIDDEN_DIM / 64) as u32,
                w2_kern: MoeW2Kind::Sparse,
            })
        );

        assert_eq!(dsa_stripe_plan(64, 16_384, 8_192), None);
        assert_eq!(dsa_stripe_plan(128, 8_191, 8_192), None);
        let p128 = dsa_stripe_plan(128, 16_384, 8_192).unwrap();
        assert_eq!(p128, (128, 48));
        let p256 = dsa_stripe_plan(256, 16_384, 8_192).unwrap();
        assert_eq!(p256, (256, 24));
        assert!((p256.0 / 128) * p256.1 <= DSA_STRIPE_MAX_Q_STRIPES);

        assert_eq!(GDP_REPLAY_ROW_ELEMS, GDP_CONV_DIM * 2 + GDP_DB_DIM);
        assert_eq!(GDP_REPLAY_WIN_BYTES, 13_012_992);
        const { assert!(GDP_REPLAY_WIN_BYTES < 24 * 1024 * 1024) };
        assert_eq!(DSA_STRIPE_CAP, 2560);
    }

    #[test]
    fn boot_io_pin_cpus_spreads_across_non_gpu_cores() {
        assert!(boot_io_pin_cpus_for(8).is_empty());
        let cpus = boot_io_pin_cpus_for(20);
        assert_eq!(cpus.len(), 19);
        assert!(!cpus.contains(&15));
        assert!(cpus.contains(&0) && cpus.contains(&19));
    }

    #[test]
    fn gdp_dispatch_routes_large_batch_to_256t_and_supports_opt_in_bf16() {
        let geo_tp1 = LocalTpGeo::for_tp(1).unwrap();
        assert_eq!(ssm_slot_bytes_for(&geo_tp1, false), GDP_SSM_SLOT_BYTES);
        assert_eq!(ssm_slot_bytes_for(&geo_tp1, true), GDP_SSM_SLOT_BYTES / 2);
        assert!(use_gdp_fused_kernel(false, 1, true, 8, false, false));
        assert!(use_gdp_fused_kernel(false, 8, true, 8, false, false));
        assert!(!use_gdp_fused_kernel(false, 16, true, 8, false, false));
        assert!(!use_gdp_fused_kernel(false, 64, true, 8, false, false));
        assert!(use_gdp_fused_kernel(true, 1, true, 8, false, false));
        assert!(!use_gdp_fused_kernel(false, 1, true, 8, false, true));
        assert!(!use_gdp_fused_kernel(false, 1, true, 8, true, false));
        assert_eq!(select_lm_head_fp8_tc_pq_kernel(8, true), None);
        assert_eq!(
            select_lm_head_fp8_tc_pq_kernel(16, true),
            Some(("nc_lm_head_fp8_tc_pq_m16_argmax", 144))
        );
        assert_eq!(
            select_lm_head_fp8_tc_pq_kernel(32, false),
            Some(("nc_lm_head_fp8_tc_pq_m32_top4", 576))
        );
        assert_eq!(
            select_lm_head_fp8_tc_pq_kernel(64, true),
            Some(("nc_lm_head_fp8_tc_pq_m64_argmax", 144))
        );
        assert_eq!(
            select_lm_head_fp8_tc_pq_kernel(64, false),
            Some(("nc_lm_head_fp8_tc_pq_m64_top4", 576))
        );
        assert_eq!(select_lm_head_fp8_tc_pq_kernel(65, false), None);
        assert_eq!(boot_preload_bytes(0, 50 << 30), 0);
        assert_eq!(boot_preload_bytes(24, 128 << 20), 0);
        assert_eq!(boot_preload_bytes(24, 54 << 30), 24 << 30);
        assert_eq!(
            boot_preload_bytes(24, (10 << 30) + 12345),
            10 << 30
        );
        assert_eq!(
            GDP_AFFINE_A_BYTES + GDP_AFFINE_B_BYTES + GDP_AFFINE_S_BYTES + GDP_AFFINE_QEFF_BYTES,
            44_040_192
        );
        assert!(!use_gdp_affine_scan(false, false, true, 1, 2048, 0));
        assert!(use_gdp_affine_scan(false, false, true, 1, 2048, 256));
        assert!(!use_gdp_affine_scan(false, false, true, 1, 128, 256));
        assert!(!use_gdp_affine_scan(false, false, true, 2, 2048, 256));
        assert!(!use_gdp_affine_scan(false, true, true, 1, 2048, 256));
        assert!(!use_gdp_affine_scan(true, false, true, 1, 2048, 256));
        assert!(!use_gdp_affine_scan(false, false, false, 1, 2048, 256));
    }

    #[test]
    fn tp2_kv_pool_sizes_for_2x_1m_and_direct_io_ring_and_prefix_guards() {
        let one_m = 1_048_576usize;
        assert_eq!(
            compute_max_pages_total(one_m, 1, None),
            (one_m + 131_072).div_ceil(PAGE_TOKENS)
        );
        assert_eq!(
            compute_max_pages_total(one_m, 2, None),
            (2 * one_m + 131_072).div_ceil(PAGE_TOKENS)
        );
        assert_eq!(
            compute_max_pages_total(one_m, 2, Some(1_500_000)),
            1_500_000usize.div_ceil(PAGE_TOKENS)
        );
        assert_eq!(
            compute_max_pages_total(one_m, 2, Some(512)),
            one_m.div_ceil(PAGE_TOKENS)
        );

        assert_eq!(
            compute_direct_io_ring_slots(4096, 1 << 20, None, 1),
            64
        );
        assert_eq!(
            compute_direct_io_ring_slots(4096, 1 << 20, None, 2),
            256
        );
        assert_eq!(
            compute_direct_io_ring_slots(100, 1 << 20, None, 2),
            100
        );
        assert_eq!(
            compute_direct_io_ring_slots(4096, 1 << 20, Some(1024), 2),
            512
        );
        assert_eq!(
            compute_direct_io_ring_slots(4096, 4 << 20, None, 2),
            64
        );
        assert_eq!(direct_io_event_stride(64), 8);
        assert_eq!(direct_io_event_stride(256), 32);

        assert!(!can_save_prefix_slot(false, 0, 64, PAGE_TOKENS, 1));
        assert!(!can_save_prefix_slot(true, 0, 0, PAGE_TOKENS, 1));
        assert!(!can_save_prefix_slot(true, 0, 65, PAGE_TOKENS, 1));
        assert!(can_save_prefix_slot(true, 0, 65, PAGE_TOKENS, 2));

        let d1 = compute_prefix_state_digest(10, &[3, 7], &[1, 0, 2, 0], 0x1234);
        let d2 = compute_prefix_state_digest(10, &[3, 7], &[1, 0, 2, 0], 0x1234);
        let d3 = compute_prefix_state_digest(11, &[3, 7], &[1, 0, 2, 0], 0x1234);
        let d4 = compute_prefix_state_digest(10, &[7, 3], &[1, 0, 2, 0], 0x1234);
        assert_eq!(d1, d2);
        assert_ne!(d1, d3);
        assert_ne!(d1, d4);
    }

    #[test]
    fn sharded_lm_head_and_latent_up_shape_and_stripe_helpers() {
        assert!(!detect_sharded_lm_head(262_144, Some(262_144), 262_144, 1).unwrap());
        assert!(!detect_sharded_lm_head(262_144, Some(262_144), 262_144, 2).unwrap());
        assert!(detect_sharded_lm_head(131_072, Some(131_072), 262_144, 2).unwrap());
        assert!(detect_sharded_lm_head(131_072, None, 262_144, 2).unwrap());
        assert!(detect_sharded_lm_head(131_072, Some(262_144), 262_144, 2).is_err());
        assert!(detect_sharded_lm_head(100_000, Some(100_000), 262_144, 2).is_err());

        assert!(!detect_sharded_latent_up(&[768, 768], 768, 1).unwrap());
        assert!(!detect_sharded_latent_up(&[768, 768], 768, 2).unwrap());
        assert!(detect_sharded_latent_up(&[384, 384], 768, 2).unwrap());
        assert!(detect_sharded_latent_up(&[768, 384], 768, 2).is_err());

        // Contiguous (S=0): rank0 [0..131072), rank1 [131072..262144)
        assert_eq!(local_to_global_vocab_idx(5, 131_072, 0, 2, 0), 5);
        assert_eq!(local_to_global_vocab_idx(5, 131_072, 1, 2, 0), 131_077);
        assert_eq!(compute_draft_shortlist_local(65_536, 131_072, 0, 2, 0), 65_536);
        assert_eq!(compute_draft_shortlist_local(65_536, 131_072, 1, 2, 0), 0);

        // Striped (S=128): balanced 50/50 split for 65536 and 131072 draft shortlists
        assert_eq!(local_to_global_vocab_idx(0, 131_072, 0, 2, 128), 0);
        assert_eq!(local_to_global_vocab_idx(127, 131_072, 0, 2, 128), 127);
        assert_eq!(local_to_global_vocab_idx(0, 131_072, 1, 2, 128), 128);
        assert_eq!(local_to_global_vocab_idx(128, 131_072, 0, 2, 128), 256);
        assert_eq!(local_to_global_vocab_idx(128, 131_072, 1, 2, 128), 384);
        assert_eq!(compute_draft_shortlist_local(65_536, 131_072, 0, 2, 128), 32_768);
        assert_eq!(compute_draft_shortlist_local(65_536, 131_072, 1, 2, 128), 32_768);
        assert_eq!(compute_draft_shortlist_local(131_072, 131_072, 0, 2, 128), 65_536);
        assert_eq!(compute_draft_shortlist_local(131_072, 131_072, 1, 2, 128), 65_536);
        assert_eq!(compute_draft_shortlist_local(300, 131_072, 0, 2, 128), 172);
        assert_eq!(compute_draft_shortlist_local(300, 131_072, 1, 2, 128), 128);

        assert_eq!(
            select_nvfp4_gemv_ex(2048, 3072, false, 1, true, (true, true, true)),
            ("nc_gemv_nvfp4_k2048_b1", 8, 128)
        );
        assert_eq!(
            select_nvfp4_gemv_ex(2048, 3072, false, 4, true, (true, true, true)),
            ("nc_gemv_nvfp4_k2048_b4", 8, 128)
        );
        assert_eq!(
            select_nvfp4_gemv_ex(2048, 3072, false, 1, true, (false, true, true)),
            ("nc_gemv_nvfp4_bf16_b1", 4, 128)
        );
        assert_eq!(
            select_nvfp4_gemv_ex(384, 3072, false, 1, true, (true, true, true)),
            ("nc_gemv_nvfp4_k384_b1", 16, 32)
        );
        assert_eq!(
            select_nvfp4_gemv_ex(384, 3072, false, 4, true, (true, true, true)),
            ("nc_gemv_nvfp4_k384_b4", 16, 32)
        );
        assert_eq!(
            select_nvfp4_gemv_ex(384, 3072, false, 1, true, (true, false, true)),
            ("nc_gemv_nvfp4_bf16_b1", 4, 128)
        );
        const { assert!(MAX_DECODE_GRAPHS >= 128) };
    }

    #[test]
    fn r12_engine_defaults_and_lm_head_r4_routing() {
        assert!(default_tp_gdp_v4());
        assert!(use_lm_head_r4_for(1, true));
        assert!(use_lm_head_r4_for(4, true));
        assert!(use_lm_head_r4_for(6, true));
        assert!(!use_lm_head_r4_for(0, true));
        assert!(!use_lm_head_r4_for(7, true));
        assert!(!use_lm_head_r4_for(1, false));
        assert_eq!(compute_max_prefix_checkpoints(None), MAX_PREFIX_CHECKPOINTS);
        assert_eq!(compute_max_prefix_checkpoints(Some(16)), MAX_PREFIX_CHECKPOINTS);
        assert_eq!(compute_max_prefix_checkpoints(Some(64)), 64);
        assert_eq!(compute_max_prefix_checkpoints(Some(512)), 128);
        assert_eq!(META_FIXED_MTP_POS_OFF % 8, 0);
        assert_eq!(SAMPLE_FIXED_DRAFT_SEEDS_OFF % 8, 0);
        const {
            assert!(META_FIXED_MTP_TOTAL_BYTES >= META_FIXED_MTP_POS_OFF + MAX_MTP_DEPTH * 4);
            assert!(SAMPLE_FIXED_MTP_TOTAL_BYTES >= SAMPLE_FIXED_DRAFT_SEEDS_OFF + MAX_MTP_DEPTH * 8);
        }
    }

    #[test]
    fn fp8_blk32_chunking_and_threshold_respect_34b_per_32_elems() {
        assert_eq!(fp8_blk32_chunk_elems(8 * 1024 * 1024), 7_895_136);
        assert_eq!(fp8_blk32_chunk_elems(8 * 1024 * 1024) % 32, 0);
        assert!(fp8_blk32_chunk_elems(8 * 1024 * 1024).div_ceil(32) * 34 <= 8 * 1024 * 1024);
        assert_eq!(fp8_blk32_chunk_elems(34), 32);
        assert_eq!(fp8_blk32_chunk_elems(0), 32);
        assert!(use_fp8_wire_for(true, 128, 128));
        assert!(use_fp8_wire_for(true, 2048, 128));
        assert!(!use_fp8_wire_for(true, 64, 128));
        assert!(!use_fp8_wire_for(false, 2048, 128));
    }

    #[test]
    fn r13_k6144_gemv_and_gdp_smem_and_bf16_v4_routing() {
        assert_eq!(
            select_nvfp4_gemv_ex(6144, 3072, false, 1, true, (true, true, true)),
            ("nc_gemv_nvfp4_k6144_b1", 4, 128)
        );
        assert_eq!(
            select_nvfp4_gemv_ex(6144, 3072, false, 4, true, (true, true, true)),
            ("nc_gemv_nvfp4_k6144_b4", 4, 128)
        );
        assert_eq!(
            select_nvfp4_gemv_ex(6144, 3072, false, 8, true, (true, true, true)),
            ("nc_gemv_nvfp4_k6144_b8", 4, 128)
        );
        assert_eq!(
            select_nvfp4_gemv_ex(6144, 3072, false, 1, true, (true, true, false)),
            ("nc_gemv_nvfp4_bf16_b1", 4, 128)
        );
        assert_eq!(
            NemoChonkGpuEngine::select_nvfp4_gemv_f32_ex(6144, 1, true),
            ("nc_gemv_nvfp4_k6144_f32_b1", 4, 128)
        );
        assert_eq!(
            NemoChonkGpuEngine::select_nvfp4_gemv_f32_ex(6144, 4, true),
            ("nc_gemv_nvfp4_k6144_f32_b4", 4, 128)
        );
        assert_eq!(
            NemoChonkGpuEngine::select_nvfp4_gemv_f32_ex(6144, 1, false),
            ("nc_gemv_nvfp4_f32_any_b1", 4, 128)
        );
        assert_eq!(GDP_PCHUNK_WY_AB_SMEM_BYTES, 96_896);
        assert!(use_gdp_v4_bf16_kernel(false, 64, true, 64, false, true, true));
        assert!(!use_gdp_v4_bf16_kernel(false, 64, true, 64, false, false, true));
        assert!(!use_gdp_v4_bf16_kernel(false, 64, true, 64, false, true, false));
        assert!(!use_gdp_v4_bf16_kernel(true, 1, true, 64, false, true, true));
        assert!(!use_gdp_v4_bf16_kernel(false, 64, true, 8, false, true, true));
        assert!(default_tp_async_connect());
        assert_eq!(default_moe_w1_mxf4_min_m(), 64);
        assert_eq!(default_moe_w2_tc_min_m(), 128);
        assert!(default_tp_prefill_fp8_ar());
        assert_eq!(default_gdp_affine_min_t(), 256);
    }
}
