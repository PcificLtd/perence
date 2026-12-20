use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use tracing::info;

use nemochonk_core::config::{
    DSA_HEAD_DIM, DSA_INDEXER_HEAD_DIM, DSA_INDEXER_N_HEADS, DSA_INDEXER_TOPK, DSA_N_HEADS,
    FfnType, GDP_CONV_KERNEL, GDP_N_V_HEADS, GDP_NUM_HOUSEHOLDER, GDP_QK_HEAD_DIM, GDP_V_HEAD_DIM,
    HIDDEN_SIZE, KvCacheDType, MixerType, MOE_EXPERT_HIDDEN_DIM, MOE_EXPERT_LATENT_DIM,
    MOE_NUM_EXPERTS, MOE_TOP_K, NemoChonkConfig, VOCAB_SIZE,
};
use nemochonk_core::{Gb10GreenCtxLadder, LmHeadQuant, MAX_L2_PERSIST_BYTES};
use nemochonk_weights::ncbin::{DEFAULT_READERS, NcBinReader};

use crate::cuda_driver::{
    Bf16GemmSpec, CuDevicePtr, CuStream, CublasLt, CudaDriver, Fp4GemmSpec, GraphExec,
    GreenCtxPair, VmmSlab,
};
use crate::prefix_cache::PrefixIndex;

const DSA_TILED32_SMEM_BYTES: usize = 50_176;

pub type MixedStepLogits = (Option<Vec<f32>>, Vec<Vec<f32>>);

#[derive(Clone, Copy)]
struct ForwardBatch {
    m: usize,
    num_seqs: usize,
    max_pos: usize,
    capture_ssm_snaps: bool,
    snap_stride: usize,
}

#[derive(Clone, Copy)]
struct DsaCacheView {
    kv_pool: CuDevicePtr,
    idx_k_pool: CuDevicePtr,
    pos_ptr: CuDevicePtr,
    kv_is_fp8: bool,
}

const PAGE_TOKENS: usize = 64;
const KV_FP8_ROW_BYTES: usize = 528;
const KV_BF16_ROW_BYTES: usize = 1024;
const IDX_FP8_ROW_BYTES: usize = 132;
const GDP_CONV_DIM: usize = 16_896;
const GDP_OUT_DIM: usize = 1_536;
const GDP_QKV_GATE_DIM: usize = 18_432;
const GDP_LAYERS: usize = 32;
const GDP_SSM_LAYER_BYTES: usize = GDP_N_V_HEADS * GDP_V_HEAD_DIM * GDP_QK_HEAD_DIM * 4;
const GDP_SSM_SLOT_BYTES: usize = GDP_LAYERS * GDP_SSM_LAYER_BYTES;
const GDP_CONV_LAYER_BYTES: usize = (GDP_CONV_KERNEL - 1) * GDP_CONV_DIM * 2;
const GDP_CONV_SLOT_BYTES: usize = GDP_LAYERS * GDP_CONV_LAYER_BYTES;
const MAX_PREFIX_CKPTS: usize = 16;
const MAX_SPLIT_K: usize = 8;
const ACT_NVFP4_TS: f32 = 1.0 / 8.0;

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

struct ScratchArena {
    max_tokens: usize,
    max_score_stride: usize,
    streams: CuDevicePtr,
    norm_a: CuDevicePtr,
    norm_b: CuDevicePtr,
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
    act_fp4_u8: CuDevicePtr,
    act_fp4_sc: CuDevicePtr,
    deq_w_bf16: CuDevicePtr,
    d_tok_ids: CuDevicePtr,
    d_tok_slots: CuDevicePtr,
    d_tok_pos: CuDevicePtr,
    d_mtp_pos: CuDevicePtr,
    d_seq_starts: CuDevicePtr,
    d_seq_slots: CuDevicePtr,
    d_accepted: CuDevicePtr,
    mtp_e: CuDevicePtr,
    mtp_eh: CuDevicePtr,
    mtp_res: CuDevicePtr,
    logits_f32: CuDevicePtr,
    argmax_ids: CuDevicePtr,
    sample_cand_v: CuDevicePtr,
    sample_cand_i: CuDevicePtr,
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
    backing: CuDevicePtr,
}

impl ScratchArena {
    fn alloc(drv: &CudaDriver, max_tokens: usize, max_logit_rows: usize, max_score_stride: usize, score_rows: usize) -> Result<Self> {
        let mut cursor = 0usize;
        let mut take = |bytes: usize| -> usize {
            let aligned = cursor.div_ceil(256) * 256;
            cursor = aligned + bytes.max(256);
            aligned
        };

        let m = max_tokens.div_ceil(16) * 16 + 16;
        let off_streams = take(m * 3 * HIDDEN_SIZE * 2);
        let off_norm_a = take(m * HIDDEN_SIZE * 2);
        let off_norm_b = take(m * HIDDEN_SIZE * 2);
        let off_qkv_big = take(m * GDP_QKV_GATE_DIM * 2);
        let off_conv_out = take(m * GDP_CONV_DIM * 2);
        let off_decay_beta = take(m * (GDP_N_V_HEADS * (1 + GDP_NUM_HOUSEHOLDER)) * 2);
        let off_gdp_out = take(m * GDP_OUT_DIM * 2);
        let off_gdp_normed = take(m * GDP_OUT_DIM * 2);
        let off_mixer_out = take(m * HIDDEN_SIZE * 2);
        let off_shared_mid = take(m * MOE_EXPERT_HIDDEN_DIM * 2);
        let off_shared_out = take(m * HIDDEN_SIZE * 2);
        let off_latent_in = take(m * MOE_EXPERT_LATENT_DIM * 2);
        let off_latent_f32 = take(m * MOE_TOP_K * MOE_EXPERT_LATENT_DIM * 4);
        let off_routed_out = take(m * HIDDEN_SIZE * 2);
        let off_moe_mid = take(m * MOE_TOP_K * MOE_EXPERT_HIDDEN_DIM * 2);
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
        let off_partial_out = take(m * DSA_N_HEADS * MAX_SPLIT_K * DSA_HEAD_DIM * 4);
        let off_partial_lse = take(m * DSA_N_HEADS * MAX_SPLIT_K * 2 * 4);
        let off_attn_out = take(m * DSA_N_HEADS * DSA_HEAD_DIM * 2);

        let off_act_fp4_u8 = take(m * (12288 / 2));
        let m_pad = m.div_ceil(128) * 128;
        let kb_pad = (12288usize / 16).div_ceil(4) * 4;
        let off_act_fp4_sc = take(m_pad * kb_pad);
        let off_deq_w_bf16 = take(GDP_QKV_GATE_DIM * HIDDEN_SIZE * 2);

        let off_d_tok_ids = take(m * 4);
        let off_d_tok_slots = take(m * 4);
        let off_d_tok_pos = take(m * 4);
        let off_d_mtp_pos = take(16);
        let off_d_seq_starts = take(128 * 4);
        let off_d_seq_slots = take(128 * 4);
        let off_d_accepted = take(128 * 4);

        let off_mtp_e = take(m * HIDDEN_SIZE * 2);
        let off_mtp_eh = take(m * 2 * HIDDEN_SIZE * 2);
        let off_mtp_res = take(m * HIDDEN_SIZE * 2);

        let off_logits_f32 = take(max_logit_rows * VOCAB_SIZE * 4);
        let off_argmax_ids = take(max_logit_rows * 4);
        let off_sample_cand_v = take(max_logit_rows * 256 * 4);
        let off_sample_cand_i = take(max_logit_rows * 256 * 4);
        let off_d_temps = take(max_logit_rows * 4);
        let off_d_top_ps = take(max_logit_rows * 4);
        let off_d_min_ps = take(max_logit_rows * 4);
        let off_d_seeds = take(max_logit_rows * 8);
        let off_d_ss_h_norms = take(max_logit_rows * 16 * 8);
        let off_d_bnb_best_keys = take(max_logit_rows * 8);
        let off_d_bnb_stats = take(16);
        let off_d_q2_seed_rows = take(max_logit_rows * 384 * 4);
        let off_d_q2_cand_rows = take(max_logit_rows * 65_536 * 4);
        let off_d_q2_cand_cnt = take(max_logit_rows * 4);

        let backing = drv.alloc(cursor)?;
        let at = |o: usize| backing + o as u64;
        Ok(Self {
            max_tokens,
            max_score_stride,
            streams: at(off_streams),
            norm_a: at(off_norm_a),
            norm_b: at(off_norm_b),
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
            act_fp4_u8: at(off_act_fp4_u8),
            act_fp4_sc: at(off_act_fp4_sc),
            deq_w_bf16: at(off_deq_w_bf16),
            d_tok_ids: at(off_d_tok_ids),
            d_tok_slots: at(off_d_tok_slots),
            d_tok_pos: at(off_d_tok_pos),
            d_mtp_pos: at(off_d_mtp_pos),
            d_seq_starts: at(off_d_seq_starts),
            d_seq_slots: at(off_d_seq_slots),
            d_accepted: at(off_d_accepted),
            mtp_e: at(off_mtp_e),
            mtp_eh: at(off_mtp_eh),
            mtp_res: at(off_mtp_res),
            logits_f32: at(off_logits_f32),
            argmax_ids: at(off_argmax_ids),
            sample_cand_v: at(off_sample_cand_v),
            sample_cand_i: at(off_sample_cand_i),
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
            backing,
        })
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
            draft_shortlist_vocab: 32_768,
            mtp_use_fp8_lm_head: false,
            cuda_graphs_enabled: true,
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

pub struct NemoChonkGpuEngine {
    pub config: NemoChonkConfig,
    pub opts: EngineOptions,
    pub boot_timings: BootTimings,

    drv: CudaDriver,
    cublaslt: Option<CublasLt>,
    cublaslt_ws: CuDevicePtr,
    cublaslt_compute_ws: CuDevicePtr,
    weight_slab: VmmSlab,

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
    slot_last_hidden: CuDevicePtr,

    prefix_ssm_slab: CuDevicePtr,
    prefix_conv_slab: CuDevicePtr,
    prefix_index: PrefixIndex<usize>,

    decode_ws: ScratchArena,
    compute_ws: ScratchArena,
    host_staging: PinnedHostStaging,

    graph_decode_batch: HashMap<(usize, bool), GraphExec>,
    graph_mtp: HashMap<(usize, bool), GraphExec>,

    green_pairs: HashMap<&'static str, GreenCtxPair>,
    pub active_ladder: Gb10GreenCtxLadder,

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
        let t_total = Instant::now();
        let t_cubin = Instant::now();
        let drv = CudaDriver::init(&cubin_path)?;
        let cubin_load_s = t_cubin.elapsed().as_secs_f64();

        let l2_cap = opts.l2_arena_bytes.min(MAX_L2_PERSIST_BYTES);
        drv.set_l2_persist_limit(l2_cap);
        drv.set_func_max_dynamic_smem(
            drv.func("nc_dsa_indexer_score_fp8_tiled32"),
            DSA_TILED32_SMEM_BYTES,
        )?;

        let cublaslt_ws = drv.alloc(crate::cuda_driver::CUBLASLT_WORKSPACE_BYTES)?;
        let cublaslt_compute_ws = drv.alloc(crate::cuda_driver::CUBLASLT_WORKSPACE_BYTES)?;
        let cublaslt = CublasLt::try_new(cublaslt_ws);
        if let Some(ref lt) = cublaslt {
            lt.register_stream_workspace(drv.main_stream, cublaslt_ws);
        }
        let cublaslt_active = cublaslt.is_some();

        let t_w = Instant::now();
        let reader = NcBinReader::open_manifest(&ncbin_path)?;
        let manifest = reader.manifest().clone();
        let config = manifest.config.clone();
        let data_len = manifest.data_len as usize;
        info!(
            gib = format!("{:.2}", data_len as f64 / (1024.0 * 1024.0 * 1024.0)),
            tensors = manifest.entries.len(),
            "allocating VMM slab and streaming .ncbin via O_DIRECT"
        );
        let weight_slab = drv.vmm_reserve_and_map(data_len, data_len)?;

        stream_ncbin_into_vmm(&drv, &ncbin_path, manifest.data_offset, data_len, weight_slab.base_ptr)?;
        let weights_load_s = t_w.elapsed().as_secs_f64();
        info!(
            weights_load_s = format!("{weights_load_s:.2}s"),
            gb_s = format!("{:.2}", (data_len as f64 / 1e9) / weights_load_s.max(1e-3)),
            "loaded .ncbin weights into VMM slab"
        );

        let ptr_of = |name: &str| -> Result<CuDevicePtr> {
            let e = reader.entry(name)?;
            Ok(weight_slab.base_ptr + e.offset)
        };
        let nvfp4_of = |prefix: &str| -> Result<Nvfp4DenseW> {
            let eu = reader.entry(&format!("{prefix}.u8"))?;
            let es = reader.entry(&format!("{prefix}.sc"))?;
            let ez = reader.entry(&format!("{prefix}.sc_swz"))?;
            Ok(Nvfp4DenseW {
                u8_ptr: weight_slab.base_ptr + eu.offset,
                sc_ptr: weight_slab.base_ptr + es.offset,
                sc_swz_ptr: weight_slab.base_ptr + ez.offset,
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
        let max_pages_total = (opts.max_seq_len + 131_072).div_ceil(PAGE_TOKENS);
        let kv_row_bytes = match opts.main_kv_dtype {
            KvCacheDType::Fp8E4M3 => KV_FP8_ROW_BYTES,
            KvCacheDType::Bf16 => KV_BF16_ROW_BYTES,
        };
        let kv_page_bytes = PAGE_TOKENS * kv_row_bytes;
        let idx_page_bytes = PAGE_TOKENS * IDX_FP8_ROW_BYTES;
        let init_pages = 512usize.min(max_pages_total);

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

        let ssm_total = opts.max_concurrent_slots * GDP_SSM_SLOT_BYTES;
        let conv_total = opts.max_concurrent_slots * GDP_CONV_SLOT_BYTES;
        let gdp_ssm_slab = drv.alloc(ssm_total)?;
        let gdp_conv_slab = drv.alloc(conv_total)?;
        let gdp_ssm_snaps = drv.alloc(4 * GDP_SSM_SLOT_BYTES)?;
        let gdp_conv_snaps = drv.alloc(4 * GDP_CONV_SLOT_BYTES)?;
        drv.memset_async(gdp_ssm_slab, 0, ssm_total, drv.main_stream)?;
        drv.memset_async(gdp_conv_slab, 0, conv_total, drv.main_stream)?;
        let slot_last_hidden = drv.alloc(opts.max_concurrent_slots * HIDDEN_SIZE * 2)?;

        let prefix_ssm_slab = drv.alloc(MAX_PREFIX_CKPTS * GDP_SSM_SLOT_BYTES)?;
        let prefix_conv_slab = drv.alloc(MAX_PREFIX_CKPTS * GDP_CONV_SLOT_BYTES)?;

        let max_score_stride = (opts.max_seq_len + 1).div_ceil(PAGE_TOKENS) * PAGE_TOKENS;
        let decode_ws = ScratchArena::alloc(&drv, opts.max_concurrent_slots.max(64), 64, max_score_stride, 4)?;
        let compute_ws = ScratchArena::alloc(
            &drv,
            opts.max_prefill_chunk.max(512),
            opts.max_concurrent_slots.max(64),
            max_score_stride,
            32,
        )?;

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
                        drv.set_stream_streaming_gate(pair.compute_stream, weight_slab.base_ptr, true);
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

        let lm_head_r4 = match (target_lm_head, draft_lm_head) {
            (TargetLmHeadW::Fp8Block32 { u8_ptr, sc_ptr }, Some(draft)) => {
                let r4_ptr = drv.alloc(VOCAB_SIZE * 4)?;
                let mut wu = u8_ptr;
                let mut ws = sc_ptr;
                let mut du = draft.u8_ptr;
                let mut ds = draft.sc_ptr;
                let mut dts = draft.tensor_scale;
                let mut dr4 = r4_ptr;
                let mut v_i32 = VOCAB_SIZE as i32;
                drv.launch(
                    drv.func("nc_lm_head_build_r4_bnb"),
                    ((VOCAB_SIZE as u32).div_ceil(8), 1, 1),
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
            let w2_u8_bytes = MOE_NUM_EXPERTS * MOE_EXPERT_LATENT_DIM * (MOE_EXPERT_HIDDEN_DIM / 2);
            let w2_sc_bytes = MOE_NUM_EXPERTS * MOE_EXPERT_LATENT_DIM * (MOE_EXPERT_HIDDEN_DIM / 16);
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
                    ((MOE_EXPERT_HIDDEN_DIM / 16) as u32, MOE_NUM_EXPERTS as u32, 1),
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

        drv.sync_stream(drv.main_stream)?;

        let slots = (0..opts.max_concurrent_slots)
            .map(|_| SlotState {
                active: false,
                seq_len: 0,
                mtp_kv_len: 0,
                pages: Vec::new(),
                mtp_ema_k0: 0.75,
                mtp_ema_k1: 0.50,
                cached_prefix_tokens: 0,
            })
            .collect();

        let ready_s = t_total.elapsed().as_secs_f64();
        let boot_timings = BootTimings {
            weights_load_s,
            cubin_load_s,
            ready_s,
            weights_bytes: data_len,
            green_pairs_ready,
            cublaslt_active,
        };
        info!(?boot_timings, "NemoChonk GB10 sm_121a engine ready");

        let host_staging = PinnedHostStaging::new(&drv, HOST_STAGING_BYTES);
        Ok(Self {
            config,
            opts,
            boot_timings,
            drv,
            cublaslt,
            cublaslt_ws,
            cublaslt_compute_ws,
            weight_slab,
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
            slot_last_hidden,
            prefix_ssm_slab,
            prefix_conv_slab,
            prefix_index: PrefixIndex::new(MAX_PREFIX_CKPTS, PAGE_TOKENS),
            decode_ws,
            compute_ws,
            host_staging,
            graph_decode_batch: HashMap::new(),
            graph_mtp: HashMap::new(),
            green_pairs,
            active_ladder: Gb10GreenCtxLadder::FullGpu,
            slots,
            mtp_total_proposed: 0,
            mtp_total_accepted_drafts: 0,
            mtp_total_steps: 0,
            prefix_cache_hits: 0,
            prefix_cached_tokens_total: 0,
        })
    }

    fn htod_async_staged(&self, dst: CuDevicePtr, src: &[u8], stream: CuStream) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let mut guard = self
            .host_staging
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
        self.slots[idx].active = true;
        self.slots[idx].seq_len = 0;
        self.slots[idx].mtp_kv_len = 0;
        self.slots[idx].pages.clear();
        self.slots[idx].mtp_ema_k0 = 0.75;
        self.slots[idx].mtp_ema_k1 = 0.50;
        self.slots[idx].cached_prefix_tokens = 0;
        self.zero_slot_gdp_state(idx, self.drv.main_stream)?;
        Ok(idx)
    }

    pub fn restore_cached_prefix(&mut self, slot: usize, prompt_tokens: &[u32]) -> Result<usize> {
        let Some(matched) = self.prefix_index.find_longest_match(prompt_tokens) else {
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
        for &p in &pages[..shared_count] {
            self.page_refcounts[p as usize] += 1;
        }
        if matched.has_partial_tail
            && let Some(&src_tail) = pages.last()
        {
            let private_tail = self.copy_partial_tail_page(src_tail, self.drv.main_stream)?;
            if let Some(last) = pages.last_mut() {
                *last = private_tail;
            }
        }
        self.slots[slot].pages = pages.clone();
        self.slots[slot].seq_len = prefix_len;
        self.slots[slot].cached_prefix_tokens = prefix_len;
        let dst_pt = self.d_page_tables + (slot * self.max_pages_per_slot * 4) as u64;
        self.htod_async_staged(dst_pt, bytemuck::cast_slice(&pages), self.drv.main_stream)?;

        self.drv.dtod_async(
            self.gdp_ssm_slab + (slot * GDP_SSM_SLOT_BYTES) as u64,
            self.prefix_ssm_slab + (ckpt_slot * GDP_SSM_SLOT_BYTES) as u64,
            GDP_SSM_SLOT_BYTES,
            self.drv.main_stream,
        )?;
        self.drv.dtod_async(
            self.gdp_conv_slab + (slot * GDP_CONV_SLOT_BYTES) as u64,
            self.prefix_conv_slab + (ckpt_slot * GDP_CONV_SLOT_BYTES) as u64,
            GDP_CONV_SLOT_BYTES,
            self.drv.main_stream,
        )?;
        self.slots[slot].mtp_kv_len = prefix_len;
        self.prefix_cache_hits += 1;
        self.prefix_cached_tokens_total += prefix_len as u64;
        Ok(prefix_len)
    }

    pub fn save_prefix_checkpoint(
        &mut self,
        slot: usize,
        prompt_tokens: &[u32],
        stream: CuStream,
    ) -> Result<()> {
        let seq_len = self.slots[slot].seq_len;
        let num_pages = seq_len.div_ceil(PAGE_TOKENS);
        if seq_len == 0 || self.slots[slot].pages.len() < num_pages {
            return Ok(());
        }
        let pages = self.slots[slot].pages[..num_pages].to_vec();
        let Some((victim, evicted)) = self
            .prefix_index
            .save(seq_len, prompt_tokens, pages.clone(), |v| v)
        else {
            return Ok(());
        };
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
        for &p in &pages {
            self.page_refcounts[p as usize] += 1;
        }
        self.drv.dtod_async(
            self.prefix_ssm_slab + (victim * GDP_SSM_SLOT_BYTES) as u64,
            self.gdp_ssm_slab + (slot * GDP_SSM_SLOT_BYTES) as u64,
            GDP_SSM_SLOT_BYTES,
            stream,
        )?;
        self.drv.dtod_async(
            self.prefix_conv_slab + (victim * GDP_CONV_SLOT_BYTES) as u64,
            self.gdp_conv_slab + (slot * GDP_CONV_SLOT_BYTES) as u64,
            GDP_CONV_SLOT_BYTES,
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
        let cap = self.opts.mtp_depth.clamp(1, self.config.mtp_depth.min(3));
        if !self.opts.mtp_adaptive {
            return cap;
        }
        let s = &self.slots[slot];
        if s.mtp_ema_k0 < 0.56 {
            1
        } else if s.mtp_ema_k0 < 0.68 || s.mtp_ema_k1 < 0.36 {
            cap.min(2)
        } else {
            cap
        }
    }

    pub fn free_slot(&mut self, slot: usize) {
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
        self.drv.memset_async(
            self.gdp_ssm_slab + (slot * GDP_SSM_SLOT_BYTES) as u64,
            0,
            GDP_SSM_SLOT_BYTES,
            stream,
        )?;
        self.drv.memset_async(
            self.gdp_conv_slab + (slot * GDP_CONV_SLOT_BYTES) as u64,
            0,
            GDP_CONV_SLOT_BYTES,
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
        self.active_ladder = ladder;
        if ladder.is_split()
            && let Some(pair) = self.green_pairs.get(ladder.label())
        {
            self.drv.set_stream_l2_persist(pair.decode_stream, 0, 0);
            return (pair.compute_stream, pair.decode_stream);
        }
        let s = self.drv.main_stream;
        if ladder == Gb10GreenCtxLadder::FullGpu && self.opts.l2_arena_bytes > 0 {
            self.drv
                .set_stream_l2_persist(s, self.gdp_ssm_slab, self.opts.l2_arena_bytes);
        } else {
            self.drv.set_stream_l2_persist(s, 0, 0);
        }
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
        let mut d_flat = vec![0.0f32; db * VOCAB_SIZE];
        self.drv.dtoh_async(
            bytemuck::cast_slice_mut(&mut d_flat),
            unsafe { (*dws).logits_f32 },
            decode_stream,
        )?;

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
            },
        )?;
        if self.mtp.is_some() && self.opts.mtp_enabled {
            self.prefill_mtp_chunk(unsafe { &*cws }, prefill_slot, prefill_tokens, p_start, compute_stream)?;
            self.slots[prefill_slot].mtp_kv_len = (p_start + pm).saturating_sub(1).max(1);
        }
        self.slots[prefill_slot].seq_len = p_start + pm;

        let mut p_logits = None;
        if prefill_is_final {
            let last_h = unsafe { (*cws).norm_a } + ((pm - 1) * HIDDEN_SIZE * 2) as u64;
            self.drv.dtod_async(
                self.slot_last_hidden + (prefill_slot * HIDDEN_SIZE * 2) as u64,
                last_h,
                HIDDEN_SIZE * 2,
                compute_stream,
            )?;
            self.run_target_lm_head(unsafe { &*cws }, compute_stream, last_h, unsafe { (*cws).logits_f32 }, 1)?;
            let mut v = vec![0.0f32; VOCAB_SIZE];
            self.drv.dtoh_async(
                bytemuck::cast_slice_mut(&mut v),
                unsafe { (*cws).logits_f32 },
                compute_stream,
            )?;
            p_logits = Some(v);
        }

        self.drv.sync_stream(decode_stream)?;
        self.drv.sync_stream(compute_stream)?;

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
        let all_d_greedy = decode_samples.iter().all(|s| s.temperature <= 1e-5);
        unsafe {
            let ws = &*dws;
            self.htod_async_staged(ws.d_tok_ids, bytemuck::cast_slice(&d_tok_i32), decode_stream)?;
            self.htod_async_staged(ws.d_tok_slots, bytemuck::cast_slice(&d_slot_i32), decode_stream)?;
            self.htod_async_staged(ws.d_tok_pos, bytemuck::cast_slice(&d_pos_i32), decode_stream)?;
            self.htod_async_staged(ws.d_seq_starts, bytemuck::cast_slice(&d_seq_starts), decode_stream)?;
            self.htod_async_staged(ws.d_seq_slots, bytemuck::cast_slice(&d_slot_i32), decode_stream)?;
            if !all_d_greedy {
                let temps: Vec<f32> = decode_samples.iter().map(|r| r.temperature).collect();
                let top_ps: Vec<f32> = decode_samples.iter().map(|r| r.top_p).collect();
                let min_ps: Vec<f32> = decode_samples.iter().map(|r| r.min_p).collect();
                let seeds: Vec<u64> = decode_samples.iter().map(|r| r.seed).collect();
                self.htod_async_staged(ws.d_temps, bytemuck::cast_slice(&temps), decode_stream)?;
                self.htod_async_staged(ws.d_top_ps, bytemuck::cast_slice(&top_ps), decode_stream)?;
                self.htod_async_staged(ws.d_min_ps, bytemuck::cast_slice(&min_ps), decode_stream)?;
                self.htod_async_staged(ws.d_seeds, bytemuck::cast_slice(&seeds), decode_stream)?;
            }
        }
        self.run_decode_batch_body(dws, decode_stream, db, d_max_pos, all_d_greedy)?;
        for &(slot, _) in decode_slot_tokens {
            self.slots[slot].seq_len += 1;
        }
        let mut d_ids = vec![0i32; db];
        self.drv.dtoh_async(
            bytemuck::cast_slice_mut(&mut d_ids),
            unsafe { (*dws).argmax_ids },
            decode_stream,
        )?;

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
            },
        )?;
        if self.mtp.is_some() && self.opts.mtp_enabled {
            self.prefill_mtp_chunk(unsafe { &*cws }, prefill_slot, prefill_tokens, p_start, compute_stream)?;
            self.slots[prefill_slot].mtp_kv_len = (p_start + pm).saturating_sub(1).max(1);
        }
        self.slots[prefill_slot].seq_len = p_start + pm;

        let mut p_tok_buf = [0i32; 1];
        if let Some(psr) = prefill_final_sample {
            let ws = unsafe { &*cws };
            let last_h = ws.norm_a + ((pm - 1) * HIDDEN_SIZE * 2) as u64;
            self.drv.dtod_async(
                self.slot_last_hidden + (prefill_slot * HIDDEN_SIZE * 2) as u64,
                last_h,
                HIDDEN_SIZE * 2,
                compute_stream,
            )?;
            self.run_target_lm_head(ws, compute_stream, last_h, ws.logits_f32, 1)?;
            if psr.temperature <= 1e-5 {
                self.launch_parallel_argmax(ws, compute_stream, ws.logits_f32, ws.argmax_ids, VOCAB_SIZE as i32, 1)?;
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
            self.drv
                .dtoh_async(bytemuck::cast_slice_mut(&mut p_tok_buf), ws.argmax_ids, compute_stream)?;
        }

        self.drv.sync_stream(decode_stream)?;
        self.drv.sync_stream(compute_stream)?;

        let p_out = prefill_final_sample.map(|_| p_tok_buf[0] as u32);
        let d_out = d_ids.into_iter().map(|x| x as u32).collect();
        Ok((p_out, d_out))
    }

    pub fn checkpoint_slot_prefix(&mut self, slot: usize, prompt_tokens: &[u32]) -> Result<()> {
        let s = self.drv.main_stream;
        self.save_prefix_checkpoint(slot, prompt_tokens, s)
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
            },
        )?;

        if self.mtp.is_some() && self.opts.mtp_enabled {
            self.prefill_mtp_chunk(ws, slot, tokens, start_pos, stream)?;
            self.slots[slot].mtp_kv_len = (start_pos + m).saturating_sub(1).max(1);
        }

        self.slots[slot].seq_len = start_pos + m;

        if !is_final_chunk {
            self.drv.sync_stream(stream)?;
            return Ok(None);
        }

        let last_h_ptr = ws.norm_a + ((m - 1) * HIDDEN_SIZE * 2) as u64;
        self.drv.dtod_async(
            self.slot_last_hidden + (slot * HIDDEN_SIZE * 2) as u64,
            last_h_ptr,
            HIDDEN_SIZE * 2,
            stream,
        )?;

        self.run_target_lm_head(ws, stream, last_h_ptr, ws.logits_f32, 1)?;
        let mut logits = vec![0.0f32; VOCAB_SIZE];
        self.drv
            .dtoh_async(bytemuck::cast_slice_mut(&mut logits), ws.logits_f32, stream)?;
        self.drv.sync_stream(stream)?;
        Ok(Some(logits))
    }

    pub fn prefill_ragged_batch_gpu(
        &mut self,
        chunks: &[(usize, &[u32], Option<GpuSampleReq>)],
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

        let mut tok_i32 = Vec::with_capacity(total_m);
        let mut slot_i32 = Vec::with_capacity(total_m);
        let mut pos_i32 = Vec::with_capacity(total_m);
        let mut seq_starts = Vec::with_capacity(num_seqs + 1);
        let mut seq_slots = Vec::with_capacity(num_seqs);
        let mut max_pos = 0usize;
        let mut finals: Vec<(usize, usize, usize, GpuSampleReq)> = Vec::new();
        let mut single_mtp_start = 0usize;

        for (ci, &(slot, tokens, sample_opt)) in chunks.iter().enumerate() {
            let start_pos = self.slots[slot].seq_len;
            if ci == 0 {
                single_mtp_start = start_pos;
            }
            let len = tokens.len();
            self.ensure_slot_pages(slot, start_pos + len, stream)?;
            seq_starts.push(tok_i32.len() as i32);
            seq_slots.push(slot as i32);
            for (j, &t) in tokens.iter().enumerate() {
                tok_i32.push(t as i32);
                slot_i32.push(slot as i32);
                let p = start_pos + j;
                pos_i32.push(p as i32);
                max_pos = max_pos.max(p);
            }
            if let Some(sr) = sample_opt {
                finals.push((ci, slot, tok_i32.len() - 1, sr));
            }
        }
        seq_starts.push(tok_i32.len() as i32);

        let ws_ptr = &self.compute_ws as *const ScratchArena;
        unsafe {
            let ws = &*ws_ptr;
            self.htod_async_staged(ws.d_tok_ids, bytemuck::cast_slice(&tok_i32), stream)?;
            self.htod_async_staged(ws.d_tok_slots, bytemuck::cast_slice(&slot_i32), stream)?;
            self.htod_async_staged(ws.d_tok_pos, bytemuck::cast_slice(&pos_i32), stream)?;
            self.htod_async_staged(ws.d_seq_starts, bytemuck::cast_slice(&seq_starts), stream)?;
            self.htod_async_staged(ws.d_seq_slots, bytemuck::cast_slice(&seq_slots), stream)?;
        }

        self.run_40_blocks(
            ws_ptr,
            stream,
            ForwardBatch {
                m: total_m,
                num_seqs,
                max_pos,
                capture_ssm_snaps: false,
                snap_stride: 0,
            },
        )?;

        if num_seqs == 1 && self.mtp.is_some() && self.opts.mtp_enabled {
            let (slot, tokens, _) = chunks[0];
            self.prefill_mtp_chunk(unsafe { &*ws_ptr }, slot, tokens, single_mtp_start, stream)?;
            self.slots[slot].mtp_kv_len = (single_mtp_start + tokens.len()).saturating_sub(1).max(1);
        }

        for &(slot, tokens, _) in chunks {
            self.slots[slot].seq_len += tokens.len();
        }

        let mut out = vec![None; num_seqs];
        if finals.is_empty() {
            self.drv.sync_stream(stream)?;
            return Ok(out);
        }

        let ws = unsafe { &*ws_ptr };
        for (fi, &(_, slot, tok_idx, _)) in finals.iter().enumerate() {
            let src = ws.norm_a + (tok_idx * HIDDEN_SIZE * 2) as u64;
            self.drv.dtod_async(
                self.slot_last_hidden + (slot * HIDDEN_SIZE * 2) as u64,
                src,
                HIDDEN_SIZE * 2,
                stream,
            )?;
            self.drv.dtod_async(
                ws.norm_b + (fi * HIDDEN_SIZE * 2) as u64,
                src,
                HIDDEN_SIZE * 2,
                stream,
            )?;
        }

        let nf = finals.len();
        let all_greedy = finals.iter().all(|(_, _, _, sr)| sr.temperature <= 1e-5);
        if all_greedy && nf <= 4 && self.lm_head_r4 != 0 {
            self.launch_lm_head_fp8_r4_bnb(ws, stream, ws.norm_b, ws.argmax_ids, nf, false)?;
        } else {
            self.run_target_lm_head(ws, stream, ws.norm_b, ws.logits_f32, nf)?;
            if all_greedy {
                self.launch_parallel_argmax(ws, stream, ws.logits_f32, ws.argmax_ids, VOCAB_SIZE as i32, nf)?;
            } else {
                let temps: Vec<f32> = finals.iter().map(|(_, _, _, sr)| sr.temperature).collect();
                let top_ps: Vec<f32> = finals.iter().map(|(_, _, _, sr)| sr.top_p).collect();
                let min_ps: Vec<f32> = finals.iter().map(|(_, _, _, sr)| sr.min_p).collect();
                let seeds: Vec<u64> = finals.iter().map(|(_, _, _, sr)| sr.seed).collect();
                self.htod_async_staged(ws.d_temps, bytemuck::cast_slice(&temps), stream)?;
                self.htod_async_staged(ws.d_top_ps, bytemuck::cast_slice(&top_ps), stream)?;
                self.htod_async_staged(ws.d_min_ps, bytemuck::cast_slice(&min_ps), stream)?;
                self.htod_async_staged(ws.d_seeds, bytemuck::cast_slice(&seeds), stream)?;
                self.launch_gpu_sampler(ws, stream, ws.logits_f32, ws.argmax_ids, nf)?;
            }
        }

        let mut sampled_ids = vec![0i32; nf];
        self.drv.dtoh_async(
            bytemuck::cast_slice_mut(&mut sampled_ids),
            ws.argmax_ids,
            stream,
        )?;
        self.drv.sync_stream(stream)?;
        for (fi, &(ci, _, _, _)) in finals.iter().enumerate() {
            out[ci] = Some(sampled_ids[fi] as u32);
        }
        Ok(out)
    }

    pub fn prefill_full(&mut self, slot: usize, tokens: &[u32]) -> Result<Vec<f32>> {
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
            return self.launch_parallel_argmax(ws, stream, ws.logits_f32, out_ids, VOCAB_SIZE as i32, m);
        };
        let mut r0 = 0usize;
        while r0 < m {
            let chunk = (m - r0).min(4);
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
            let mut v_i32 = VOCAB_SIZE as i32;
            let scan_fn = match chunk {
                1 => "nc_lm_head_r4_scan_b1",
                2 => "nc_lm_head_r4_scan_b2",
                _ => "nc_lm_head_r4_scan_b4",
            };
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
            self.drv.launch(
                self.drv.func("nc_lm_head_bnb_finalize"),
                (1, 1, 1),
                (32, 1, 1),
                0,
                stream,
                &mut [kp(&mut bk), kp(&mut aptr), kp(&mut mi)],
            )?;
            r0 += chunk;
        }
        Ok(())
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
        let (TargetLmHeadW::Fp8Block32 { u8_ptr, sc_ptr }, Some(draft)) =
            (self.target_lm_head, self.draft_lm_head)
        else {
            self.run_target_lm_head(ws, stream, x_bf16, ws.logits_f32, m)?;
            return self.launch_gpu_sampler(ws, stream, ws.logits_f32, out_ids, m);
        };
        let mut r0 = 0usize;
        while r0 < m {
            let chunk = (m - r0).min(4);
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
            let mut v_i32 = VOCAB_SIZE as i32;
            let scan_fn = match chunk {
                1 => "nc_lm_head_r4_scan_b1",
                2 => "nc_lm_head_r4_scan_b2",
                _ => "nc_lm_head_r4_scan_b4",
            };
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
            self.drv.launch(
                self.drv.func("nc_lm_head_r4_filter_minp"),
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
            self.drv.launch(
                self.drv.func("nc_sample_stage1_top4"),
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
            let mut ds = ws.d_seeds + (r0 * 8) as u64;
            let mut aptr = out_ids + (r0 * 4) as u64;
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
        self.launch_parallel_argmax(ws, stream, ws.logits_f32, ws.argmax_ids, VOCAB_SIZE as i32, 1)?;
        let mut full_id = [0i32; 1];
        self.drv.dtoh_async(bytemuck::cast_slice_mut(&mut full_id), ws.argmax_ids, stream)?;
        self.drv.sync_stream(stream)?;

        self.launch_lm_head_fp8_r4_bnb(ws, stream, ws.norm_a, ws.argmax_ids, 1, true)?;
        let mut bnb_id = [0i32; 1];
        let mut stats = [0u32; 2];
        let mut moe_mid_u16 = vec![0u16; MOE_TOP_K * MOE_EXPERT_HIDDEN_DIM];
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
        let mut v_i32 = VOCAB_SIZE as i32;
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

        let mut tok_i32 = Vec::with_capacity(b);
        let mut slot_i32 = Vec::with_capacity(b);
        let mut pos_i32 = Vec::with_capacity(b);
        let mut seq_starts = Vec::with_capacity(b + 1);
        let mut max_pos = 0usize;

        for (i, &(slot, tok)) in slot_tokens.iter().enumerate() {
            let pos = self.slots[slot].seq_len;
            self.ensure_slot_pages(slot, pos + 1, stream)?;
            tok_i32.push(tok as i32);
            slot_i32.push(slot as i32);
            pos_i32.push(pos as i32);
            seq_starts.push(i as i32);
            max_pos = max_pos.max(pos);
        }
        seq_starts.push(b as i32);

        let ws_ptr = &self.decode_ws as *const ScratchArena;
        unsafe {
            let ws = &*ws_ptr;
            self.htod_async_staged(ws.d_tok_ids, bytemuck::cast_slice(&tok_i32), stream)?;
            self.htod_async_staged(ws.d_tok_slots, bytemuck::cast_slice(&slot_i32), stream)?;
            self.htod_async_staged(ws.d_tok_pos, bytemuck::cast_slice(&pos_i32), stream)?;
            self.htod_async_staged(ws.d_seq_starts, bytemuck::cast_slice(&seq_starts), stream)?;
            self.htod_async_staged(ws.d_seq_slots, bytemuck::cast_slice(&slot_i32), stream)?;
            if let Some(reqs) = samples {
                let temps: Vec<f32> = reqs.iter().map(|r| r.temperature).collect();
                let top_ps: Vec<f32> = reqs.iter().map(|r| r.top_p).collect();
                let min_ps: Vec<f32> = reqs.iter().map(|r| r.min_p).collect();
                let seeds: Vec<u64> = reqs.iter().map(|r| r.seed).collect();
                self.htod_async_staged(ws.d_temps, bytemuck::cast_slice(&temps), stream)?;
                self.htod_async_staged(ws.d_top_ps, bytemuck::cast_slice(&top_ps), stream)?;
                self.htod_async_staged(ws.d_min_ps, bytemuck::cast_slice(&min_ps), stream)?;
                self.htod_async_staged(ws.d_seeds, bytemuck::cast_slice(&seeds), stream)?;
            }
        }

        let graph_ok = self.opts.cuda_graphs_enabled && !on_split && b <= 8 && max_pos < DSA_INDEXER_TOPK;
        let gkey = (b, greedy);
        if graph_ok {
            if let Some(&exec) = self.graph_decode_batch.get(&gkey) {
                self.drv.launch_graph(exec.0, stream)?;
            } else {
                self.drv.sync_stream(stream)?;
                if self.drv.begin_capture(stream).is_ok() {
                    let body_res = self.run_decode_batch_body(ws_ptr, stream, b, max_pos, greedy);
                    match (body_res, self.drv.end_capture_instantiate(stream)) {
                        (Ok(()), Ok(exec)) => {
                            self.graph_decode_batch.insert(gkey, GraphExec(exec));
                            self.drv.launch_graph(exec, stream)?;
                        }
                        _ => {
                            self.run_decode_batch_body(ws_ptr, stream, b, max_pos, greedy)?;
                        }
                    }
                } else {
                    self.run_decode_batch_body(ws_ptr, stream, b, max_pos, greedy)?;
                }
            }
        } else {
            self.run_decode_batch_body(ws_ptr, stream, b, max_pos, greedy)?;
        }

        for &(slot, _) in slot_tokens {
            self.slots[slot].seq_len += 1;
        }
        let mut out_i32 = vec![0i32; b];
        self.drv.dtoh_async(
            bytemuck::cast_slice_mut(&mut out_i32),
            unsafe { (*ws_ptr).argmax_ids },
            stream,
        )?;
        self.drv.sync_stream(stream)?;
        Ok(out_i32.into_iter().map(|x| x as u32).collect())
    }

    fn run_decode_batch_body(
        &self,
        ws_ptr: *const ScratchArena,
        stream: CuStream,
        b: usize,
        max_pos: usize,
        greedy: bool,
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
        if b <= 4 && self.lm_head_r4 != 0 {
            if greedy {
                self.launch_lm_head_fp8_r4_bnb(ws, stream, ws.norm_a, ws.argmax_ids, b, false)
            } else {
                self.launch_lm_head_fp8_r4_bnb_minp(ws, stream, ws.norm_a, ws.argmax_ids, b, false)
            }
        } else {
            self.run_target_lm_head(ws, stream, ws.norm_a, ws.logits_f32, b)?;
            if greedy {
                self.launch_parallel_argmax(ws, stream, ws.logits_f32, ws.argmax_ids, VOCAB_SIZE as i32, b)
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
        let start_pos = self.slots[slot].seq_len;
        if self.mtp.is_none()
            || !self.opts.mtp_enabled
            || (start_pos > 1 && self.slots[slot].mtp_kv_len == 0)
        {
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

        let depth = self.choose_mtp_depth(slot);
        let w = 1 + depth;
        self.ensure_slot_pages(slot, start_pos + w, stream)?;

        let cur_i32 = [cur_token as i32];
        let win_slots = [slot as i32; 4];
        let mut win_pos = [0i32; 4];
        let mut mtp_pos = [0i32; 4];
        for (i, item) in win_pos.iter_mut().enumerate().take(w) {
            *item = (start_pos + i) as i32;
        }
        for (k, item) in mtp_pos.iter_mut().enumerate().take(depth) {
            *item = (start_pos.saturating_sub(1) + k) as i32;
        }
        let seq_starts = [0i32, w as i32];
        let seq_slots = [slot as i32];

        let ws_ptr = &self.decode_ws as *const ScratchArena;
        unsafe {
            let ws = &*ws_ptr;
            self.htod_async_staged(ws.d_tok_ids, bytemuck::cast_slice(&cur_i32), stream)?;
            self.htod_async_staged(ws.d_tok_slots, bytemuck::cast_slice(&win_slots[..w]), stream)?;
            self.htod_async_staged(ws.d_tok_pos, bytemuck::cast_slice(&win_pos[..w]), stream)?;
            self.htod_async_staged(ws.d_mtp_pos, bytemuck::cast_slice(&mtp_pos[..depth]), stream)?;
            self.htod_async_staged(ws.d_seq_starts, bytemuck::cast_slice(&seq_starts), stream)?;
            self.htod_async_staged(ws.d_seq_slots, bytemuck::cast_slice(&seq_slots), stream)?;
            if let Some(sr) = sample {
                let temps = [sr.temperature; 4];
                let top_ps = [sr.top_p; 4];
                let min_ps = [sr.min_p; 4];
                let mut seeds = [0u64; 4];
                let mut s_rng = sr.seed;
                for item in seeds.iter_mut().take(w) {
                    *item = s_rng;
                    s_rng = s_rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
                }
                self.htod_async_staged(ws.d_temps, bytemuck::cast_slice(&temps[..w]), stream)?;
                self.htod_async_staged(ws.d_top_ps, bytemuck::cast_slice(&top_ps[..w]), stream)?;
                self.htod_async_staged(ws.d_min_ps, bytemuck::cast_slice(&min_ps[..w]), stream)?;
                self.htod_async_staged(ws.d_seeds, bytemuck::cast_slice(&seeds[..w]), stream)?;
            }
        }

        let max_pos = start_pos + w - 1;
        let graph_ok = self.opts.cuda_graphs_enabled && !on_split && max_pos < DSA_INDEXER_TOPK;
        let gkey = (depth, greedy);
        if graph_ok {
            if let Some(&exec) = self.graph_mtp.get(&gkey) {
                self.drv.launch_graph(exec.0, stream)?;
            } else {
                self.drv.sync_stream(stream)?;
                if self.drv.begin_capture(stream).is_ok() {
                    let body_res = self.run_mtp_draft_and_verify_body(ws_ptr, stream, depth, max_pos, greedy);
                    match (body_res, self.drv.end_capture_instantiate(stream)) {
                        (Ok(()), Ok(exec)) => {
                            self.graph_mtp.insert(gkey, GraphExec(exec));
                            self.drv.launch_graph(exec, stream)?;
                        }
                        _ => {
                            self.run_mtp_draft_and_verify_body(ws_ptr, stream, depth, max_pos, greedy)?;
                        }
                    }
                } else {
                    self.run_mtp_draft_and_verify_body(ws_ptr, stream, depth, max_pos, greedy)?;
                }
            }
        } else {
            self.run_mtp_draft_and_verify_body(ws_ptr, stream, depth, max_pos, greedy)?;
        }

        let mut win_toks_out = [0i32; 4];
        let mut target_ids = [0i32; 4];
        unsafe {
            let ws = &*ws_ptr;
            self.drv.dtoh_async(bytemuck::cast_slice_mut(&mut win_toks_out[..w]), ws.d_tok_ids, stream)?;
            self.drv.dtoh_async(bytemuck::cast_slice_mut(&mut target_ids[..w]), ws.argmax_ids, stream)?;
        }
        self.drv.sync_stream(stream)?;

        let drafts: Vec<u32> = win_toks_out[1..w].iter().map(|&x| x as u32).collect();
        let target_toks: Vec<u32> = target_ids[..w].iter().map(|&x| x as u32).collect();

        let mut accepted = Vec::with_capacity(w);
        accepted.push(target_toks[0]);
        let mut accepted_drafts = 0usize;
        for k in 0..depth {
            if target_toks[k] == drafts[k] {
                accepted_drafts += 1;
                accepted.push(target_toks[k + 1]);
            } else {
                break;
            }
        }
        let inputs_committed = 1 + accepted_drafts;

        {
            let sl = &mut self.slots[slot];
            let k0_hit = if accepted_drafts >= 1 { 1.0f32 } else { 0.0f32 };
            sl.mtp_ema_k0 = 0.85 * sl.mtp_ema_k0 + 0.15 * k0_hit;
            if depth >= 2 {
                let k1_hit = if accepted_drafts >= 2 { 1.0f32 } else { 0.0f32 };
                sl.mtp_ema_k1 = 0.85 * sl.mtp_ema_k1 + 0.15 * k1_hit;
            }
        }

        let ws = &self.decode_ws;
        self.drv.dtod_async(
            self.slot_last_hidden + (slot * HIDDEN_SIZE * 2) as u64,
            ws.norm_a + ((inputs_committed - 1) * HIDDEN_SIZE * 2) as u64,
            HIDDEN_SIZE * 2,
            stream,
        )?;

        if accepted_drafts >= 1 {
            self.refresh_mtp_kv_from_target_h(
                ws,
                slot,
                &accepted[..accepted_drafts],
                start_pos,
                stream,
            )?;
        }

        if inputs_committed < w {
            let acc_arr = [inputs_committed as i32];
            self.htod_async_staged(ws.d_accepted, bytemuck::cast_slice(&acc_arr), stream)?;
            let mut snaps = self.gdp_ssm_snaps;
            let mut ssm = self.gdp_ssm_slab;
            let mut sslots = ws.d_seq_slots;
            let mut sacc = ws.d_accepted;
            let mut sstride = w as i32;
            self.drv.launch(
                self.drv.func("nc_gdp_ssm_commit_all32"),
                (GDP_N_V_HEADS as u32, GDP_LAYERS as u32, 1),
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
            let conv_u4_grid = ((3 * GDP_CONV_DIM) / 8).div_ceil(256) as u32;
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
            self.run_mtp_one_step_chained(k, max_pos, stream)?;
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
            },
        )?;

        if self.lm_head_r4 != 0 {
            if greedy {
                self.launch_lm_head_fp8_r4_bnb(ws, stream, ws.norm_a, ws.argmax_ids, w, false)
            } else {
                self.launch_lm_head_fp8_r4_bnb_minp(ws, stream, ws.norm_a, ws.argmax_ids, w, false)
            }
        } else {
            self.run_target_lm_head(ws, stream, ws.norm_a, ws.logits_f32, w)?;
            if greedy {
                self.launch_parallel_argmax(ws, stream, ws.logits_f32, ws.argmax_ids, VOCAB_SIZE as i32, w)
            } else {
                self.launch_gpu_sampler(ws, stream, ws.logits_f32, ws.argmax_ids, w)
            }
        }
    }

    fn run_mtp_one_step_chained(
        &self,
        tok_idx: usize,
        max_pos: usize,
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

        self.run_latent_moe(ws, stream, &mtp.moe, ws.norm_a, ws.norm_b, 1)?;

        let mut r_out = ws.routed_out;
        let mut s_out = ws.shared_out;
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

        let draft_v = self.opts.draft_shortlist_vocab.clamp(4096, VOCAB_SIZE as i32);
        let dst_tok = ws.d_tok_ids + ((tok_idx + 1) * 4) as u64;
        if !self.opts.mtp_use_fp8_lm_head
            && let Some(ref dw) = self.draft_lm_head
        {
            let mut u8p = dw.u8_ptr;
            let mut scp = dw.sc_ptr;
            let mut ts = dw.tensor_scale;
            let mut x = ws.norm_b;
            let mut y = ws.logits_f32;
            let mut n = draft_v.min(dw.rows);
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
            self.launch_parallel_argmax(ws, stream, ws.logits_f32, dst_tok, n, 1)?;
        } else {
            self.run_target_lm_head(ws, stream, ws.norm_b, ws.logits_f32, 1)?;
            self.launch_parallel_argmax(ws, stream, ws.logits_f32, dst_tok, VOCAB_SIZE as i32, 1)?;
        }
        Ok(())
    }

    fn refresh_mtp_kv_from_target_h(
        &self,
        ws: &ScratchArena,
        slot: usize,
        next_tokens: &[u32],
        start_pos: usize,
        stream: CuStream,
    ) -> Result<()> {
        let Some(ref mtp) = self.mtp else {
            return Ok(());
        };
        let n = next_tokens.len();
        if n == 0 {
            return Ok(());
        }
        let next_i32: Vec<i32> = next_tokens.iter().map(|&t| t as i32).collect();
        let slot_arr = vec![slot as i32; n];
        let pos_arr: Vec<i32> = (start_pos..start_pos + n).map(|p| p as i32).collect();
        self.htod_async_staged(ws.d_tok_ids, bytemuck::cast_slice(&next_i32), stream)?;
        self.htod_async_staged(ws.d_tok_slots, bytemuck::cast_slice(&slot_arr), stream)?;
        self.htod_async_staged(ws.d_tok_pos, bytemuck::cast_slice(&pos_arr), stream)?;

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
        let mut h_in = ws.norm_a;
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
        )?;
        Ok(())
    }

    fn prefill_mtp_chunk(
        &self,
        ws: &ScratchArena,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        stream: CuStream,
    ) -> Result<()> {
        let Some(ref mtp) = self.mtp else {
            return Ok(());
        };
        if !self.opts.mtp_enabled || tokens.len() < 2 {
            return Ok(());
        }
        let n = tokens.len() - 1;
        let next_toks: Vec<i32> = tokens[1..].iter().map(|&t| t as i32).collect();
        let slot_arr = vec![slot as i32; n];
        let pos_arr: Vec<i32> = (start_pos..start_pos + n).map(|p| p as i32).collect();
        self.htod_async_staged(ws.d_tok_ids, bytemuck::cast_slice(&next_toks), stream)?;
        self.htod_async_staged(ws.d_tok_slots, bytemuck::cast_slice(&slot_arr), stream)?;
        self.htod_async_staged(ws.d_tok_pos, bytemuck::cast_slice(&pos_arr), stream)?;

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

        let mut h_in = ws.norm_a;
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
        )?;
        Ok(())
    }

    fn run_40_blocks(
        &self,
        ws_ptr: *const ScratchArena,
        stream: CuStream,
        batch: ForwardBatch,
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
                        },
                        (ws.norm_a, ws.mixer_out),
                        (m, batch.num_seqs, max_pos),
                    )?;
                }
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
                    self.dense_linear(ws, stream, &dense.w2, ws.qkv_big, ws.mixer_out, m)?;
                    (ws.mixer_out, 0u64)
                }
                FfnW::Moe(ref moe) => {
                    self.run_latent_moe(ws, stream, moe, ws.norm_a, ws.norm_b, m)?;
                    (ws.routed_out, ws.shared_out)
                }
            };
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

        self.bf16_linear(stream, gdp.w_decay_beta, x_in, ws.decay_beta, (96, HIDDEN_SIZE, m))?;

        let mut qkv_g = ws.qkv_big;
        let mut cw = gdp.conv1d;
        let mut cslab = self.gdp_conv_slab;
        let mut csnaps = if capture_ssm_snaps {
            self.gdp_conv_snaps
        } else {
            0u64
        };
        let mut cout = ws.conv_out;
        let mut sstarts = ws.d_seq_starts;
        let mut sslots = ws.d_seq_slots;
        let mut glayer = gdp_idx as i32;
        let mut nseq = num_seqs as i32;
        let mut sstride = snap_stride as i32;
        let mut wb = 1i32;
        self.drv.launch(
            self.drv.func("nc_gdp_conv1d_silu"),
            ((GDP_CONV_DIM as u32).div_ceil(256), num_seqs as u32, 1),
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

        let mut db = ws.decay_beta;
        let mut al = gdp.a_log;
        let mut dtb = gdp.dt_bias;
        let mut ssm = self.gdp_ssm_slab;
        let mut snaps = if capture_ssm_snaps {
            self.gdp_ssm_snaps
        } else {
            0u64
        };
        let mut gout = ws.gdp_out;
        self.drv.launch(
            self.drv.func("nc_gdp_recurrence"),
            ((GDP_N_V_HEADS * 2) as u32, num_seqs as u32, 1),
            (128, 1, 1),
            0,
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

        let mut onw = gdp.o_norm;
        let mut gnorm = ws.gdp_normed;
        let mut m_i32 = m as i32;
        self.drv.launch(
            self.drv.func("nc_gdp_o_norm_gated"),
            (m as u32, GDP_N_V_HEADS as u32, 1),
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

        self.dense_linear(ws, stream, &gdp.wo, ws.gdp_normed, y_out, m)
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

                let use_tiled32 = ws.max_tokens > 64 && m > 4 && num_seqs == 1;
                let tile_q = if use_tiled32 { 32 } else if ws.max_tokens > 64 { 16 } else { 4 };
                let score_stride = (max_pos + 1).div_ceil(PAGE_TOKENS) * PAGE_TOKENS;
                let score_stride = score_stride.min(ws.max_score_stride);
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

        let mut tk = ws.topk_idx;
        let mut aout = ws.attn_out;
        if m >= 8 {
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
            let attn_fn = if kv_is_fp8 {
                "nc_dsa_mqa_splitk_fp8"
            } else {
                "nc_dsa_mqa_splitk_bf16"
            };
            self.drv.launch(
                self.drv.func(attn_fn),
                (DSA_N_HEADS as u32, m as u32, num_splits as u32),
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
                (DSA_N_HEADS as u32, m as u32, 1),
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

        self.dense_linear(ws, stream, &dsa.wo, ws.attn_out, y_out, m)
    }

    fn run_latent_moe(
        &self,
        ws: &ScratchArena,
        stream: CuStream,
        moe: &LatentMoeW,
        ffn_in: CuDevicePtr,
        shortcut_in: CuDevicePtr,
        m: usize,
    ) -> Result<()> {
        let mut m_i32 = m as i32;

        self.dense_linear_ex(ws, stream, &moe.shared_w1, (ffn_in, ws.shared_mid), m, true)?;
        self.dense_linear(ws, stream, &moe.shared_w2, ws.shared_mid, ws.shared_out, m)?;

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
        if m <= 3 {
            let mut w1u = moe.w1_u8;
            let mut w1s = moe.w1_sc;
            let mut w1t = moe.w1_ts;
            let mut lin = ws.latent_in;
            let mut mid = ws.moe_mid;
            self.drv.launch(
                self.drv.func("nc_moe_nvfp4_w1_decode"),
                ((MOE_EXPERT_HIDDEN_DIM / 32) as u32, MOE_TOP_K as u32, m as u32),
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
        } else {
            let use_b16 = m >= 16;
            let mut tile_cap = if use_b16 { 16i32 } else { 8i32 };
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
            let w1_kern = if use_b16 {
                "nc_moe_nvfp4_w1_grouped_b16"
            } else {
                "nc_moe_nvfp4_w1_grouped"
            };
            self.drv.launch(
                self.drv.func(w1_kern),
                ((MOE_EXPERT_HIDDEN_DIM / 32) as u32, grid_y, 1),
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
            if m <= 64 {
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
            } else {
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
        }

        let mut lf32 = ws.latent_f32;
        let mut lnw = moe.latent_norm;
        let mut lout = ws.latent_in;
        let mut d_i32 = MOE_EXPERT_LATENT_DIM as i32;
        let mut eps = nemochonk_core::NORM_EPS;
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

        self.dense_linear(ws, stream, &moe.latent_up, ws.latent_in, ws.routed_out, m)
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
        if m <= 8 {
            let mut u8p = w.u8_ptr;
            let mut scp = w.sc_ptr;
            let mut ts = w.tensor_scale;
            let mut x = x_bf16;
            let mut y = y_bf16;
            let mut n = w.rows;
            let mut k = w.cols;
            let mut m_i32 = m as i32;
            let (kern, rows_per_cta): (&str, u32) = match (w.cols, fuse_relu2, m) {
                (3072, true, 1) => ("nc_gemv_nvfp4_k3072_relu2_b1", 8),
                (3072, true, 2) => ("nc_gemv_nvfp4_k3072_relu2_b2", 8),
                (3072, true, 3..=4) => ("nc_gemv_nvfp4_k3072_relu2_b4", 8),
                (3072, true, _) => ("nc_gemv_nvfp4_k3072_relu2_b8", 8),
                (3072, false, 1) => ("nc_gemv_nvfp4_k3072_b1", 8),
                (3072, false, 2) => ("nc_gemv_nvfp4_k3072_b2", 8),
                (3072, false, 3..=4) => ("nc_gemv_nvfp4_k3072_b4", 8),
                (3072, false, _) => ("nc_gemv_nvfp4_k3072_b8", 8),
                (1536, false, 1) => ("nc_gemv_nvfp4_k1536_b1", 16),
                (1536, false, 2) => ("nc_gemv_nvfp4_k1536_b2", 16),
                (1536, false, 3..=4) => ("nc_gemv_nvfp4_k1536_b4", 16),
                (1536, false, _) => ("nc_gemv_nvfp4_k1536_b8", 16),
                (768, false, 1) => ("nc_gemv_nvfp4_k768_b1", 32),
                (768, false, 2) => ("nc_gemv_nvfp4_k768_b2", 32),
                (768, false, 3..=4) => ("nc_gemv_nvfp4_k768_b4", 32),
                (768, false, _) => ("nc_gemv_nvfp4_k768_b8", 32),
                (_, _, 1) => ("nc_gemv_nvfp4_bf16_b1", 4),
                (_, _, 2) => ("nc_gemv_nvfp4_bf16_b2", 4),
                (_, _, 3..=4) => ("nc_gemv_nvfp4_bf16_b4", 4),
                _ => ("nc_gemv_nvfp4_bf16_b8", 4),
            };
            self.drv.launch(
                self.drv.func(kern),
                ((w.rows as u32).div_ceil(rows_per_cta), 1, 1),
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
                    kp(&mut m_i32),
                ],
            )?;
            if fuse_relu2 && w.cols != 3072 {
                let mut yp = y_bf16;
                let mut n_el = (m * w.rows as usize) as i64;
                self.drv.launch(
                    self.drv.func("nc_clamped_relu2_bf16"),
                    ((n_el as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut [kp(&mut yp), kp(&mut n_el)],
                )?;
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
                self.drv.launch(
                    self.drv.func("nc_quantize_bf16_to_nvfp4_swz"),
                    (m_pad as u32, k_blocks.div_ceil(16), 1),
                    (256, 1, 1),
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
                        let mut yp = y_bf16;
                        let mut n_el = (m * w.rows as usize) as i64;
                        self.drv.launch(
                            self.drv.func("nc_clamped_relu2_bf16"),
                            ((n_el as u32).div_ceil(256), 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut [kp(&mut yp), kp(&mut n_el)],
                        )?;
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
                    let mut yp = y_bf16;
                    let mut n_el = (m * w.rows as usize) as i64;
                    self.drv.launch(
                        self.drv.func("nc_clamped_relu2_bf16"),
                        ((n_el as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut [kp(&mut yp), kp(&mut n_el)],
                    )?;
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
        if m > 8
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
        if m > 8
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
                if m > 8
                    && let Some(ref lt) = self.cublaslt
                {
                    const TILE_N: usize = 16_384;
                    let k_blk32 = HIDDEN_SIZE / 32;
                    let mut row0 = 0usize;
                    let mut all_ok = true;
                    while row0 < VOCAB_SIZE {
                        let rows = (VOCAB_SIZE - row0).min(TILE_N);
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
                                out_ld: VOCAB_SIZE as i32,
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
                    let mut yp = y_f32 + (r0 * VOCAB_SIZE * 4) as u64;
                    let mut ni = VOCAB_SIZE as i32;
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
                        ((VOCAB_SIZE as u32).div_ceil(8), 1, 1),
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
                if m > 8
                    && let Some(ref lt) = self.cublaslt
                    && lt.gemm_bf16(
                        stream,
                        &Bf16GemmSpec {
                            m: m as i32,
                            n: VOCAB_SIZE as i32,
                            k: HIDDEN_SIZE as i32,
                            out_ld: VOCAB_SIZE as i32,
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
                    let mut yp = y_f32 + (r0 * VOCAB_SIZE * 4) as u64;
                    let mut ni = VOCAB_SIZE as i32;
                    let mut ki = HIDDEN_SIZE as i32;
                    let mut mi = chunk as i32;
                    self.drv.launch(
                        self.drv.func("nc_gemv_bf16_to_f32"),
                        ((VOCAB_SIZE as u32).div_ceil(8), 1, 1),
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
                    let chunk = (m - r0).min(4);
                    let kern = if chunk == 1 {
                        "nc_gemv_nvfp4_f32_b1"
                    } else {
                        "nc_gemv_nvfp4_f32_b4"
                    };
                    let mut u8p = w.u8_ptr;
                    let mut scp = w.sc_ptr;
                    let mut ts = w.tensor_scale;
                    let mut xp = x_bf16 + (r0 * HIDDEN_SIZE * 2) as u64;
                    let mut yp = y_f32 + (r0 * VOCAB_SIZE * 4) as u64;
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
        self.drv.free(self.decode_ws.backing);
        self.drv.free(self.compute_ws.backing);
        self.drv.free(self.d_page_tables);
        self.drv.free(self.slot_last_hidden);
        self.drv.free(self.gdp_ssm_slab);
        self.drv.free(self.gdp_conv_slab);
        self.drv.free(self.gdp_ssm_snaps);
        self.drv.free(self.gdp_conv_snaps);
        self.drv.free(self.prefix_ssm_slab);
        self.drv.free(self.prefix_conv_slab);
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
        let slab = std::mem::replace(&mut self.weight_slab, VmmSlab::empty());
        self.drv.free_vmm_slab(slab);
    }
}

fn stream_ncbin_into_vmm(
    drv: &CudaDriver,
    ncbin_path: impl AsRef<Path>,
    data_offset: u64,
    data_len: usize,
    dst_base: CuDevicePtr,
) -> Result<()> {
    use std::os::unix::fs::FileExt;
    use std::sync::Arc;

    const STAGE_BYTES: usize = 64 * 1024 * 1024;
    let align = 4096usize;
    let layout = std::alloc::Layout::from_size_align(STAGE_BYTES, align)?;

    let mut bufs: [(*mut u8, bool); 2] = [(std::ptr::null_mut(), false); 2];
    for slot in &mut bufs {
        if let Some(p) = drv.alloc_pinned_host(STAGE_BYTES) {
            *slot = (p, true);
        } else {
            let p = unsafe { std::alloc::alloc(layout) };
            if p.is_null() {
                for &(prev, pin) in &bufs {
                    if !prev.is_null() {
                        if pin {
                            drv.free_pinned_host(prev);
                        } else {
                            unsafe { std::alloc::dealloc(prev, layout) };
                        }
                    }
                }
                bail!("failed to allocate 64 MiB O_DIRECT staging buffer");
            }
            *slot = (p, false);
        }
    }

    let mut fds = Vec::with_capacity(DEFAULT_READERS);
    for _ in 0..DEFAULT_READERS {
        #[cfg(target_os = "linux")]
        let f = {
            use std::fs::OpenOptions;
            use std::os::unix::fs::OpenOptionsExt;
            OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(ncbin_path.as_ref())
                .or_else(|_| std::fs::File::open(ncbin_path.as_ref()))?
        };
        #[cfg(not(target_os = "linux"))]
        let f = std::fs::File::open(ncbin_path.as_ref())?;
        fds.push(Arc::new(f));
    }

    let res = (|| -> Result<()> {
        let mut offset = 0usize;
        let mut buf_idx = 0usize;
        let mut dma_in_flight = false;
        while offset < data_len {
            let chunk = (data_len - offset).min(STAGE_BYTES);
            let sub_chunks = DEFAULT_READERS;
            let per_t = (chunk.div_ceil(sub_chunks)).div_ceil(4096) * 4096;
            let stage_addr = bufs[buf_idx].0 as usize;

            std::thread::scope(|s| -> Result<()> {
                let mut hs = Vec::with_capacity(sub_chunks);
                for (t, fd) in fds.iter().enumerate() {
                    let s0 = t * per_t;
                    if s0 >= chunk {
                        break;
                    }
                    let slen = (chunk - s0).min(per_t);
                    let foff = data_offset + (offset + s0) as u64;
                    let fd = Arc::clone(fd);
                    hs.push(s.spawn(move || -> Result<()> {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((stage_addr + s0) as *mut u8, slen)
                        };
                        fd.read_exact_at(dst, foff)?;
                        Ok(())
                    }));
                }
                for h in hs {
                    h.join().map_err(|_| anyhow::anyhow!("O_DIRECT reader panicked"))??;
                }
                Ok(())
            })?;

            if dma_in_flight {
                drv.sync_stream(drv.main_stream)?;
            }
            let host_slice = unsafe { std::slice::from_raw_parts(bufs[buf_idx].0, chunk) };
            drv.htod_async(dst_base + offset as u64, host_slice, drv.main_stream)?;
            dma_in_flight = true;
            buf_idx ^= 1;
            offset += chunk;
        }
        if dma_in_flight {
            drv.sync_stream(drv.main_stream)?;
        }
        Ok(())
    })();

    for &(p, pin) in &bufs {
        if !p.is_null() {
            if pin {
                drv.free_pinned_host(p);
            } else {
                unsafe { std::alloc::dealloc(p, layout) };
            }
        }
    }
    res
}
