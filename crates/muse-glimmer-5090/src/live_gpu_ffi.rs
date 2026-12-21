use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use anyhow::Result;
use tokio::sync::{mpsc as tmpsc, oneshot};

use crate::blind_cache::{RunDeletionFence, RunKey};
use crate::green_ctx_scheduler::{
    GreenCtxSchedulerBank, MixedDispatchMode, OverlapDecisionInputs,
};
use crate::host_caps::{detect_host_budget, pin_current_thread_to_best_dispatch_core};
use crate::l2_arena::{L2ArenaConfig, L2ResidencyDirective, plan_muse_l2_residency};
use crate::long_context_watchdog::{LiveLoopGuard, LoopGuardAction};
use crate::model_config::{
    DEFAULT_MIN_P, DEFAULT_REPETITION_PENALTY, DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P,
    DFLASH2_BLOCK_SIZE, EOM_TOKEN_ID, EOS_TOKEN_ID, EOT_TOKEN_ID, KvCacheDType,
};
use crate::tokenizer::fast_hash_bytes_runtime;

pub const PREFILL_INTERLEAVE_CHUNK: usize = 512;
pub const PREFIX_PAGE_TOKENS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixCacheMode {
    Gpu,
    Host,
    Off,
}

impl PrefixCacheMode {
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "gpu" => Some(Self::Gpu),
            "host" => Some(Self::Host),
            "off" | "none" => Some(Self::Off),
            _ => None,
        }
    }
}

#[inline]
pub const fn should_snapshot_prefix_boundary(pos: usize) -> bool {
    if pos == 0 || !pos.is_multiple_of(PREFIX_PAGE_TOKENS) {
        return false;
    }
    if pos <= 8_192 {
        pos.is_multiple_of(512)
    } else if pos <= 32_768 {
        pos.is_multiple_of(1_024)
    } else {
        pos.is_multiple_of(8_192)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillAttnTile {
    Auto = 0,
    Tile4 = 1,
    Tile8 = 2,
    Tile16 = 3,
    Tile8Fp8 = 4,
    Tile16Fp8 = 5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillPlan {
    pub chunk_cap: usize,
    pub attn_tile: PrefillAttnTile,
}

pub fn parse_prefill_tile_override(raw: &str) -> Option<PrefillAttnTile> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" | "0" => Some(PrefillAttnTile::Auto),
        "4" | "tile4" | "1" => Some(PrefillAttnTile::Tile4),
        "8" | "tile8" | "2" => Some(PrefillAttnTile::Tile8),
        "16" | "tile16" | "3" => Some(PrefillAttnTile::Tile16),
        "fp8" | "fp8_8" | "8fp8" | "tile8fp8" => Some(PrefillAttnTile::Tile8Fp8),
        "fp8_16" | "16fp8" | "tile16fp8" => Some(PrefillAttnTile::Tile16Fp8),
        _ => None,
    }
}

pub fn plan_prefill(
    active_decoders: usize,
    pos: usize,
    remaining_tokens: usize,
    free_vram_bytes: usize,
    max_prefill_tok: usize,
) -> PrefillPlan {
    let hw_cap = max_prefill_tok.max(512);
    if active_decoders > 0 {
        let cap = match active_decoders {
            1..=2 => 128,
            3..=8 => 128,
            _ => 128,
        };
        let eff_tok = remaining_tokens.min(cap.min(hw_cap));
        let attn_tile = if eff_tok >= 64 {
            PrefillAttnTile::Tile8Fp8
        } else {
            PrefillAttnTile::Tile4
        };
        return PrefillPlan {
            chunk_cap: cap.min(hw_cap),
            attn_tile,
        };
    }
    let mut cap = if pos < 300_000 {
        4_032
    } else if pos < 450_000 {
        2_048
    } else if pos < 760_000 {
        1_024
    } else {
        512
    };
    if free_vram_bytes < (1024usize << 20) {
        cap = cap.min(512);
    } else if free_vram_bytes < (1792usize << 20) {
        cap = cap.min(1_024);
    } else if free_vram_bytes < (2560usize << 20) {
        cap = cap.min(2_048);
    }
    cap = cap.min(hw_cap);
    let eff_tok = remaining_tokens.min(cap);
    let attn_tile = if eff_tok >= 256 {
        PrefillAttnTile::Tile16Fp8
    } else if eff_tok >= 128 {
        PrefillAttnTile::Tile8Fp8
    } else {
        PrefillAttnTile::Tile4
    };
    PrefillPlan {
        chunk_cap: cap,
        attn_tile,
    }
}

#[inline]
pub fn adaptive_prefill_chunk_cap_at_pos(active_decoders: usize, pos: usize) -> usize {
    plan_prefill(active_decoders, pos, 4_096, usize::MAX, 4_096).chunk_cap
}

#[inline]
pub const fn can_admit_with_kv_reserve(
    free_pages: usize,
    need_pages: usize,
    running_slots: usize,
    has_running: bool,
) -> bool {
    if !has_running {
        true
    } else {
        free_pages >= need_pages.saturating_add(running_slots.saturating_mul(4))
    }
}

pub const fn should_snapshot_decode_boundary(pos: usize, prompt_len: usize) -> bool {
    pos > prompt_len && pos.is_multiple_of(1024)
}

pub const fn snap_tc_bdf_k(k: usize) -> usize {
    if k >= 15 {
        15
    } else if k >= 11 {
        11
    } else if k >= 7 {
        7
    } else if k >= 3 {
        3
    } else if k >= 1 {
        1
    } else {
        0
    }
}

pub const fn batched_dflash_k_for_slots(n_slots: usize, max_b: usize) -> usize {
    if n_slots < 2 || n_slots > max_b || n_slots > 16 {
        return 0;
    }
    let max_l = 64 / n_slots;
    if max_l >= 16 {
        15
    } else if max_l >= 12 {
        11
    } else if max_l >= 8 {
        7
    } else if max_l >= 4 {
        3
    } else if max_l >= 2 {
        1
    } else {
        0
    }
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RequestPriority {
    Interactive = 0,
    Background = 1,
}

#[derive(Debug, Clone)]
pub struct VisionInputBatch {
    pub embeds_bf16: Arc<[u16]>,
    pub n_vis_tokens: usize,
    pub mm_pos_map: Vec<i32>,
}

impl VisionInputBatch {
    pub fn digest(&self) -> u64 {
        let mut h = splitmix64(self.n_vis_tokens as u64 ^ 0x5150_9001);
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.embeds_bf16.as_ptr() as *const u8,
                self.embeds_bf16.len() * 2,
            )
        };
        h = splitmix64(h ^ fast_hash_bytes_runtime(bytes));
        let map_bytes = unsafe {
            std::slice::from_raw_parts(
                self.mm_pos_map.as_ptr() as *const u8,
                self.mm_pos_map.len() * 4,
            )
        };
        splitmix64(h ^ fast_hash_bytes_runtime(map_bytes))
    }
}

pub fn rolling_tenant_prefix_hashes_64_vision(
    tenant_id: &str,
    tokens: &[u32],
    vision_digest: u64,
) -> Vec<u64> {
    let aligned = (tokens.len() / PREFIX_PAGE_TOKENS) * PREFIX_PAGE_TOKENS;
    let mut out = Vec::with_capacity(aligned / PREFIX_PAGE_TOKENS);
    let mut seed = fast_hash_bytes_runtime(tenant_id.as_bytes()) ^ 0x5090_0001;
    if vision_digest != 0 {
        seed ^= splitmix64(vision_digest ^ 0xA1B2_C3D4_E5F6_0718);
    }
    let mut h = splitmix64(seed);
    for (i, &t) in tokens[..aligned].iter().enumerate() {
        h = splitmix64(h ^ (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        if (i + 1) % PREFIX_PAGE_TOKENS == 0 {
            out.push(h);
        }
    }
    out
}

pub fn last_tenant_prefix_hash_64_vision(
    tenant_id: &str,
    tokens: &[u32],
    vision_digest: u64,
) -> Option<u64> {
    let aligned = (tokens.len() / PREFIX_PAGE_TOKENS) * PREFIX_PAGE_TOKENS;
    if aligned == 0 {
        return None;
    }
    let mut seed = fast_hash_bytes_runtime(tenant_id.as_bytes()) ^ 0x5090_0001;
    if vision_digest != 0 {
        seed ^= splitmix64(vision_digest ^ 0xA1B2_C3D4_E5F6_0718);
    }
    let mut h = splitmix64(seed);
    for &t in &tokens[..aligned] {
        h = splitmix64(h ^ (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }
    Some(h)
}

pub struct RollingPrefixHasher {
    state: u64,
    hashed_len: usize,
    aligned_state: Option<u64>,
}

impl RollingPrefixHasher {
    pub fn new(tenant_id: &str, vision_digest: u64) -> Self {
        let mut seed = fast_hash_bytes_runtime(tenant_id.as_bytes()) ^ 0x5090_0001;
        if vision_digest != 0 {
            seed ^= splitmix64(vision_digest ^ 0xA1B2_C3D4_E5F6_0718);
        }
        Self {
            state: splitmix64(seed),
            hashed_len: 0,
            aligned_state: None,
        }
    }

    pub fn from_aligned_checkpoint(state: u64, hashed_len: usize) -> Self {
        Self {
            state,
            hashed_len,
            aligned_state: (hashed_len > 0 && hashed_len.is_multiple_of(PREFIX_PAGE_TOKENS))
                .then_some(state),
        }
    }

    #[inline]
    pub fn hashed_tokens(&self) -> usize {
        self.hashed_len
    }

    #[inline]
    pub fn advance(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.state = splitmix64(self.state ^ (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            self.hashed_len += 1;
            if self.hashed_len.is_multiple_of(PREFIX_PAGE_TOKENS) {
                self.aligned_state = Some(self.state);
            }
        }
    }

    #[inline]
    pub fn last_aligned_hash(&self) -> Option<u64> {
        self.aligned_state
    }
}

pub const MAX_BATCH_SEEN_TOKENS: usize = 4096;

pub fn seen_tail_capped(prompt_tokens: &[u32], generated_tokens: &[u32], cap: usize) -> Vec<u32> {
    if cap == 0 {
        return Vec::new();
    }
    let g_take = generated_tokens.len().min(cap);
    let p_cap = cap - g_take;
    let p_take = prompt_tokens.len().min(p_cap);
    let mut out = Vec::with_capacity(p_take + g_take);
    out.extend_from_slice(&prompt_tokens[prompt_tokens.len() - p_take..]);
    out.extend_from_slice(&generated_tokens[generated_tokens.len() - g_take..]);
    out
}

pub fn rolling_tenant_prefix_hashes_64(
    tenant_id: &str,
    tokens: &[u32],
    _run_id: Option<&str>,
) -> Vec<u64> {
    rolling_tenant_prefix_hashes_64_vision(tenant_id, tokens, 0)
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub do_sample: bool,
    pub seed: u64,
    pub max_new_tokens: usize,
    pub stop_eos: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            top_k: DEFAULT_TOP_K,
            min_p: DEFAULT_MIN_P,
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            do_sample: true,
            seed: 42,
            max_new_tokens: 512,
            stop_eos: true,
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn effective_temperature(&self) -> f32 {
        if !self.do_sample || self.temperature <= 1e-5 {
            0.0
        } else {
            self.temperature
        }
    }

    #[inline]
    pub fn has_penalties(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() > 1e-5
            || self.frequency_penalty.abs() > 1e-5
            || self.presence_penalty.abs() > 1e-5
    }
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Start {
        cached_tokens: usize,
        restore_ms: f64,
        prefill_ms: f64,
    },
    Token {
        token_id: u32,
        dflash_accepted: usize,
        dflash_proposed: usize,
    },
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        dflash_accepted_total: u64,
        dflash_rounds_total: u64,
    },
    Error(String),
}

#[derive(Debug, Clone)]
pub struct WarmOutcome {
    pub status: &'static str,
    pub cached_tokens: usize,
    pub prefilled_tokens: usize,
    pub restore_ms: f64,
    pub prefill_ms: f64,
}

pub enum WorkerCommand {
    Generate {
        tenant_id: String,
        run_id: Option<String>,
        tokens: Vec<u32>,
        prefix_hashes: Option<Vec<u64>>,
        vision: Option<VisionInputBatch>,
        priority: RequestPriority,
        sampling: SamplingParams,
        allow_cache: bool,
        admitted_gen: Option<u64>,
        cancel: Arc<AtomicBool>,
        tx: tmpsc::Sender<WorkerEvent>,
    },
    WarmPrefix {
        tenant_id: String,
        run_id: Option<String>,
        tokens: Vec<u32>,
        prefix_hashes: Option<Vec<u64>>,
        ack: oneshot::Sender<WarmOutcome>,
    },
    DeleteRunCache {
        tenant_id: String,
        run_id: String,
        ack: oneshot::Sender<usize>,
    },
}

#[derive(Debug, Default, Clone)]
pub struct LiveTelemetrySnapshot {
    pub active_slots: usize,
    pub pending_gen: usize,
    pub pending_warm: usize,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub total_cancelled: u64,
    pub loop_breaks: u64,
    pub loop_stops: u64,
    pub dflash_accepted_tokens: u64,
    pub dflash_rounds: u64,
    pub sm_profile: i32,
    pub boot_total_ms: f64,
    pub boot_h2d_ms: f64,
    pub last_ttft_ms: f64,
    pub cached_snapshots: usize,
    pub max_host_snaps: usize,
    pub effective_cpus: usize,
    pub effective_ram_mib: usize,
    pub df_graph_hits: u64,
    pub df_graph_misses: u64,
    pub bdf_fallbacks: u64,
    pub ecu_regime: String,
}

#[derive(Clone)]
pub struct WorkerHandle {
    tx: mpsc::Sender<WorkerCommand>,
    pub stats: Arc<Mutex<LiveTelemetrySnapshot>>,
    pub engine: Arc<LiveGpuEngine>,
    pub fence: Arc<RunDeletionFence>,
}

impl WorkerHandle {
    #[allow(clippy::too_many_arguments)]
    pub fn submit_generate(
        &self,
        tenant_id: String,
        run_id: Option<String>,
        tokens: Vec<u32>,
        prefix_hashes: Option<Vec<u64>>,
        sampling: SamplingParams,
        allow_cache: bool,
        cancel: Arc<AtomicBool>,
    ) -> tmpsc::Receiver<WorkerEvent> {
        self.submit_generate_full(
            tenant_id,
            run_id,
            tokens,
            prefix_hashes,
            None,
            RequestPriority::Interactive,
            sampling,
            allow_cache,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_generate_full(
        &self,
        tenant_id: String,
        run_id: Option<String>,
        tokens: Vec<u32>,
        prefix_hashes: Option<Vec<u64>>,
        vision: Option<VisionInputBatch>,
        priority: RequestPriority,
        sampling: SamplingParams,
        allow_cache: bool,
        cancel: Arc<AtomicBool>,
    ) -> tmpsc::Receiver<WorkerEvent> {
        let admitted_gen = run_id
            .as_deref()
            .and_then(|r| self.fence.admit(RunKey::new(&tenant_id, r)));
        let (tx, rx) = tmpsc::channel(256);
        let _ = self.tx.send(WorkerCommand::Generate {
            tenant_id,
            run_id,
            tokens,
            prefix_hashes,
            vision,
            priority,
            sampling,
            allow_cache,
            admitted_gen,
            cancel,
            tx,
        });
        rx
    }

    pub fn warm_prefix(
        &self,
        tenant_id: String,
        run_id: Option<String>,
        tokens: Vec<u32>,
        prefix_hashes: Option<Vec<u64>>,
    ) -> oneshot::Receiver<WarmOutcome> {
        let (ack, rx) = oneshot::channel();
        let _ = self.tx.send(WorkerCommand::WarmPrefix {
            tenant_id,
            run_id,
            tokens,
            prefix_hashes,
            ack,
        });
        rx
    }

    pub fn delete_run_cache(&self, tenant_id: String, run_id: String) -> oneshot::Receiver<usize> {
        let (ack, rx) = oneshot::channel();
        let _ = self.tx.send(WorkerCommand::DeleteRunCache {
            tenant_id,
            run_id,
            ack,
        });
        rx
    }
}

#[cfg(feature = "cuda")]
mod ffi {
    use std::ffi::{c_char, c_void};

    unsafe extern "C" {
        pub fn mg5090_engine_create(
            mgbin_path: *const c_char,
            max_seq_len: i32,
            max_slots: i32,
            kv_bf16: i32,
            swa_bf16: i32,
            enable_dflash2: i32,
            boot_total_ms_out: *mut f64,
            boot_h2d_ms_out: *mut f64,
        ) -> *mut c_void;
        pub fn mg5090_engine_destroy(eng: *mut c_void);
        pub fn mg5090_engine_pin_numa(eng: *mut c_void) -> i32;
        pub fn mg5090_engine_green_ctx_ready(eng: *mut c_void) -> i32;
        pub fn mg5090_engine_set_green_profile(eng: *mut c_void, profile: i32);
        pub fn mg5090_engine_set_prefill_mode(eng: *mut c_void, tile_mode: i32);
        pub fn mg5090_engine_max_prefill_tok(eng: *mut c_void) -> i32;
        pub fn mg5090_engine_free_vram_bytes(eng: *mut c_void) -> usize;
        pub fn mg5090_engine_stats(
            eng: *mut c_void,
            df_g_hits: *mut u64,
            df_g_misses: *mut u64,
            bdf_fallbacks_out: *mut u64,
        );
        pub fn mg5090_engine_free_kv_pages(eng: *mut c_void) -> i32;
        pub fn mg5090_engine_sync_df_ctx(
            eng: *mut c_void,
            slots: *const i32,
            toks: *const u32,
            positions: *const i32,
            n_tok: i32,
        ) -> i32;
        pub fn mg5090_engine_set_l2_mode(
            eng: *mut c_void,
            active_slots: i32,
            slot_idx: i32,
            pin_target_and_draft_swa: i32,
        );
        pub fn mg5090_engine_reset_slot(eng: *mut c_void, slot: i32);
        pub fn mg5090_engine_prefill_chunk(
            eng: *mut c_void,
            slot: i32,
            tokens: *const u32,
            n_tok: i32,
            pos0: i32,
            use_pf_stream: i32,
            sample_last: i32,
            temp: f32,
            top_p: f32,
            top_k: i32,
            min_p: f32,
            rep_pen: f32,
            freq_pen: f32,
            pres_pen: f32,
            seen_toks: *const u32,
            n_seen: i32,
            seed: u64,
            out_tok: *mut u32,
        ) -> i32;
        pub fn mg5090_engine_decode_step(
            eng: *mut c_void,
            slot: i32,
            in_tok: u32,
            pos: i32,
            use_dec_stream: i32,
            temp: f32,
            top_p: f32,
            top_k: i32,
            min_p: f32,
            rep_pen: f32,
            freq_pen: f32,
            pres_pen: f32,
            seen_toks: *const u32,
            n_seen: i32,
            seed: u64,
            out_tok: *mut u32,
        ) -> i32;
        pub fn mg5090_engine_decode_dflash2_round(
            eng: *mut c_void,
            slot: i32,
            anchor_tok: u32,
            pos0: i32,
            max_draft: i32,
            temp: f32,
            top_p: f32,
            top_k: i32,
            min_p: f32,
            rep_pen: f32,
            freq_pen: f32,
            pres_pen: f32,
            seen_toks: *const u32,
            n_seen: i32,
            seed: u64,
            out_toks: *mut u32,
            n_emitted_out: *mut i32,
            n_accepted_out: *mut i32,
        ) -> i32;
        pub fn mg5090_engine_decode_dflash2_batch_round(
            eng: *mut c_void,
            slots: *const i32,
            anchors: *const u32,
            positions: *const i32,
            n_slots: i32,
            draft_k: i32,
            temps: *const f32,
            top_ps: *const f32,
            top_ks: *const i32,
            min_ps: *const f32,
            seeds: *const u64,
            rep_pens: *const f32,
            freq_pens: *const f32,
            pres_pens: *const f32,
            seen_toks_flat: *const u32,
            n_seen_arr: *const i32,
            seen_stride: i32,
            out_toks: *mut u32,
            n_emitted_out: *mut i32,
            n_accepted_out: *mut i32,
        ) -> i32;
        pub fn mg5090_engine_decode_batch_step(
            eng: *mut c_void,
            slots: *const i32,
            in_toks: *const u32,
            positions: *const i32,
            n_slots: i32,
            use_dec_stream: i32,
            temps: *const f32,
            top_ps: *const f32,
            top_ks: *const i32,
            min_ps: *const f32,
            seeds: *const u64,
            out_toks: *mut u32,
        ) -> i32;
        pub fn mg5090_engine_snapshot_slot(eng: *mut c_void, slot: i32, seq_len: i32) -> i32;
        pub fn mg5090_engine_restore_snapshot(
            eng: *mut c_void,
            slot: i32,
            snap_id: i32,
        ) -> i32;
        pub fn mg5090_engine_free_snapshot(eng: *mut c_void, snap_id: i32);
        pub fn mg5090_engine_swa_slot_bytes(eng: *mut c_void) -> usize;
        pub fn mg5090_engine_vis_loaded(eng: *mut c_void) -> i32;
        pub fn mg5090_engine_encode_vision(
            eng: *mut c_void,
            use_pf_stream: i32,
            patches_f32: *const f32,
            n_patches: i32,
            win_idx: *const i32,
            rev_idx: *const i32,
            shuf_idx: *const i32,
            cu_seq: *const i32,
            n_seq: i32,
            cu_win: *const i32,
            n_win: i32,
            pos_hw: *const i32,
            interp_idx: *const i32,
            interp_w: *const f32,
            out_bf16_host: *mut u16,
            out_merged_tokens: *mut i32,
        ) -> i32;
        pub fn mg5090_engine_prefill_chunk_mm(
            eng: *mut c_void,
            slot: i32,
            tokens: *const u32,
            n_tok: i32,
            pos0: i32,
            vis_embeds_bf16: *const u16,
            n_vis_tokens: i32,
            mm_pos_map: *const i32,
            use_pf_stream: i32,
            sample_last: i32,
            temp: f32,
            top_p: f32,
            top_k: i32,
            min_p: f32,
            rep_pen: f32,
            freq_pen: f32,
            pres_pen: f32,
            seen_toks: *const u32,
            n_seen: i32,
            seed: u64,
            out_tok: *mut u32,
        ) -> i32;
    }
}

pub struct LiveGpuEngine {
    #[cfg(feature = "cuda")]
    ptr: *mut std::ffi::c_void,
    pub max_slots: usize,
    pub max_seq_len: usize,
    pub swa_dtype: KvCacheDType,
    pub enable_dflash2: bool,
    pub boot_total_ms: f64,
    pub boot_h2d_ms: f64,
}

unsafe impl Send for LiveGpuEngine {}
unsafe impl Sync for LiveGpuEngine {}

impl LiveGpuEngine {
    #[cfg(feature = "cuda")]
    pub fn open(
        mgbin_path: &str,
        max_seq_len: usize,
        max_slots: usize,
        kv_dtype: KvCacheDType,
        swa_dtype: KvCacheDType,
        enable_dflash2: bool,
    ) -> Result<Self> {
        let c_path = std::ffi::CString::new(mgbin_path)?;
        let mut boot_total_ms = 0.0f64;
        let mut boot_h2d_ms = 0.0f64;
        let ptr = unsafe {
            ffi::mg5090_engine_create(
                c_path.as_ptr(),
                max_seq_len as i32,
                max_slots as i32,
                i32::from(kv_dtype == KvCacheDType::Bf16),
                i32::from(swa_dtype == KvCacheDType::Bf16),
                i32::from(enable_dflash2),
                &mut boot_total_ms,
                &mut boot_h2d_ms,
            )
        };
        if ptr.is_null() {
            anyhow::bail!("mg5090_engine_create failed for {mgbin_path}");
        }
        Ok(Self {
            ptr,
            max_slots,
            max_seq_len,
            swa_dtype,
            enable_dflash2,
            boot_total_ms,
            boot_h2d_ms,
        })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn open(
        _mgbin_path: &str,
        max_seq_len: usize,
        max_slots: usize,
        _kv_dtype: KvCacheDType,
        swa_dtype: KvCacheDType,
        enable_dflash2: bool,
    ) -> Result<Self> {
        Ok(Self {
            max_slots,
            max_seq_len,
            swa_dtype,
            enable_dflash2,
            boot_total_ms: 0.0,
            boot_h2d_ms: 0.0,
        })
    }

    pub fn pin_numa(&self) -> i32 {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_pin_numa(self.ptr)
        }
        #[cfg(not(feature = "cuda"))]
        {
            -1
        }
    }

    pub fn green_ctx_ready(&self) -> bool {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_green_ctx_ready(self.ptr) != 0
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    pub fn set_green_profile(&self, profile: i32) {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_set_green_profile(self.ptr, profile);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = profile;
    }

    pub fn set_prefill_mode(&self, tile: PrefillAttnTile) {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_set_prefill_mode(self.ptr, tile as i32);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = tile;
    }

    pub fn max_prefill_tok(&self) -> usize {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_max_prefill_tok(self.ptr).max(512) as usize
        }
        #[cfg(not(feature = "cuda"))]
        {
            4_096
        }
    }

    pub fn free_vram_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_free_vram_bytes(self.ptr)
        }
        #[cfg(not(feature = "cuda"))]
        {
            usize::MAX
        }
    }

    pub fn free_kv_pages(&self) -> usize {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_free_kv_pages(self.ptr).max(0) as usize
        }
        #[cfg(not(feature = "cuda"))]
        {
            usize::MAX / 2
        }
    }

    pub fn sync_df_ctx(&self, slots: &[i32], toks: &[u32], positions: &[i32]) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            if slots.is_empty() {
                return Ok(());
            }
            let rc = unsafe {
                ffi::mg5090_engine_sync_df_ctx(
                    self.ptr,
                    slots.as_ptr(),
                    toks.as_ptr(),
                    positions.as_ptr(),
                    slots.len() as i32,
                )
            };
            if rc != 0 {
                anyhow::bail!("mg5090_engine_sync_df_ctx error {rc}");
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slots, toks, positions);
            Ok(())
        }
    }

    pub fn reset_slot(&self, slot: usize) {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_reset_slot(self.ptr, slot as i32);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = slot;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunk(
        &self,
        slot: usize,
        tokens: &[u32],
        pos0: usize,
        use_pf_stream: bool,
        sample_last: bool,
        sampling: &SamplingParams,
        seen_toks: &[u32],
    ) -> Result<Option<u32>> {
        #[cfg(feature = "cuda")]
        {
            let mut out = 0u32;
            let use_seen = sampling.has_penalties() && !seen_toks.is_empty();
            let s_ptr = if use_seen {
                seen_toks.as_ptr()
            } else {
                std::ptr::null()
            };
            let s_len = if use_seen {
                seen_toks.len().min(4096) as i32
            } else {
                0
            };
            let rc = unsafe {
                ffi::mg5090_engine_prefill_chunk(
                    self.ptr,
                    slot as i32,
                    tokens.as_ptr(),
                    tokens.len() as i32,
                    pos0 as i32,
                    i32::from(use_pf_stream),
                    i32::from(sample_last),
                    sampling.effective_temperature(),
                    sampling.top_p,
                    sampling.top_k as i32,
                    sampling.min_p,
                    sampling.repetition_penalty,
                    sampling.frequency_penalty,
                    sampling.presence_penalty,
                    s_ptr,
                    s_len,
                    sampling.seed,
                    &mut out,
                )
            };
            if rc != 0 {
                anyhow::bail!("mg5090_engine_prefill_chunk error {rc}");
            }
            Ok(sample_last.then_some(out))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, tokens, pos0, use_pf_stream, sampling, seen_toks);
            Ok(sample_last.then_some(EOS_TOKEN_ID))
        }
    }

    pub fn decode_step(
        &self,
        slot: usize,
        in_tok: u32,
        pos: usize,
        use_dec_stream: bool,
        sampling: &SamplingParams,
        seen_toks: &[u32],
    ) -> Result<u32> {
        #[cfg(feature = "cuda")]
        {
            let mut out = 0u32;
            let use_seen = sampling.has_penalties() && !seen_toks.is_empty();
            let s_ptr = if use_seen {
                seen_toks.as_ptr()
            } else {
                std::ptr::null()
            };
            let s_len = if use_seen {
                seen_toks.len().min(4096) as i32
            } else {
                0
            };
            let rc = unsafe {
                ffi::mg5090_engine_decode_step(
                    self.ptr,
                    slot as i32,
                    in_tok,
                    pos as i32,
                    i32::from(use_dec_stream),
                    sampling.effective_temperature(),
                    sampling.top_p,
                    sampling.top_k as i32,
                    sampling.min_p,
                    sampling.repetition_penalty,
                    sampling.frequency_penalty,
                    sampling.presence_penalty,
                    s_ptr,
                    s_len,
                    sampling.seed.wrapping_add(pos as u64),
                    &mut out,
                )
            };
            if rc != 0 {
                anyhow::bail!("mg5090_engine_decode_step error {rc}");
            }
            Ok(out)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, in_tok, pos, use_dec_stream, sampling, seen_toks);
            Ok(EOS_TOKEN_ID)
        }
    }

    pub fn decode_dflash2_round(
        &self,
        slot: usize,
        anchor_tok: u32,
        pos0: usize,
        max_draft: usize,
        sampling: &SamplingParams,
        seen_toks: &[u32],
    ) -> Result<(Vec<u32>, usize)> {
        #[cfg(feature = "cuda")]
        {
            let mut out_toks = [0u32; DFLASH2_BLOCK_SIZE + 1];
            let mut n_emitted = 0i32;
            let mut n_accepted = 0i32;
            let use_seen = sampling.has_penalties() && !seen_toks.is_empty();
            let s_ptr = if use_seen {
                seen_toks.as_ptr()
            } else {
                std::ptr::null()
            };
            let s_len = if use_seen {
                seen_toks.len().min(4096) as i32
            } else {
                0
            };
            let rc = unsafe {
                ffi::mg5090_engine_decode_dflash2_round(
                    self.ptr,
                    slot as i32,
                    anchor_tok,
                    pos0 as i32,
                    max_draft.min(DFLASH2_BLOCK_SIZE) as i32,
                    sampling.effective_temperature(),
                    sampling.top_p,
                    sampling.top_k as i32,
                    sampling.min_p,
                    sampling.repetition_penalty,
                    sampling.frequency_penalty,
                    sampling.presence_penalty,
                    s_ptr,
                    s_len,
                    sampling.seed.wrapping_add(pos0 as u64),
                    out_toks.as_mut_ptr(),
                    &mut n_emitted,
                    &mut n_accepted,
                )
            };
            if rc != 0 {
                anyhow::bail!("mg5090_engine_decode_dflash2_round error {rc}");
            }
            let k = (n_emitted as usize).clamp(1, DFLASH2_BLOCK_SIZE + 1);
            Ok((out_toks[..k].to_vec(), (n_accepted.max(0)) as usize))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, anchor_tok, pos0, max_draft, sampling, seen_toks);
            Ok((vec![EOS_TOKEN_ID], 0))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_dflash2_batch_round(
        &self,
        slots: &[i32],
        anchors: &[u32],
        positions: &[i32],
        draft_k: usize,
        temps: &[f32],
        top_ps: &[f32],
        top_ks: &[i32],
        min_ps: &[f32],
        seeds: &[u64],
        rep_pens: &[f32],
        freq_pens: &[f32],
        pres_pens: &[f32],
        seen_toks_flat: &[u32],
        n_seen_arr: &[i32],
        seen_stride: usize,
    ) -> Result<(Vec<Vec<u32>>, Vec<usize>)> {
        #[cfg(feature = "cuda")]
        {
            let b = slots.len();
            let row_stride = draft_k + 1;
            let mut flat = vec![0u32; b * row_stride];
            let mut n_emit = vec![0i32; b];
            let mut n_acc = vec![0i32; b];
            let seen_ptr = if seen_stride > 0 && !seen_toks_flat.is_empty() {
                seen_toks_flat.as_ptr()
            } else {
                std::ptr::null()
            };
            let rc = unsafe {
                ffi::mg5090_engine_decode_dflash2_batch_round(
                    self.ptr,
                    slots.as_ptr(),
                    anchors.as_ptr(),
                    positions.as_ptr(),
                    b as i32,
                    draft_k as i32,
                    temps.as_ptr(),
                    top_ps.as_ptr(),
                    top_ks.as_ptr(),
                    min_ps.as_ptr(),
                    seeds.as_ptr(),
                    rep_pens.as_ptr(),
                    freq_pens.as_ptr(),
                    pres_pens.as_ptr(),
                    seen_ptr,
                    n_seen_arr.as_ptr(),
                    seen_stride as i32,
                    flat.as_mut_ptr(),
                    n_emit.as_mut_ptr(),
                    n_acc.as_mut_ptr(),
                )
            };
            if rc != 0 {
                anyhow::bail!("mg5090_engine_decode_dflash2_batch_round error {rc}");
            }
            let mut out = Vec::with_capacity(b);
            let mut acc_out = Vec::with_capacity(b);
            for i in 0..b {
                let ne = (n_emit[i] as usize).clamp(1, row_stride);
                out.push(flat[i * row_stride..i * row_stride + ne].to_vec());
                acc_out.push((n_acc[i] as usize).min(draft_k));
            }
            return Ok((out, acc_out));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                slots,
                anchors,
                positions,
                draft_k,
                temps,
                top_ps,
                top_ks,
                min_ps,
                seeds,
                rep_pens,
                freq_pens,
                pres_pens,
                seen_toks_flat,
                n_seen_arr,
                seen_stride,
            );
            anyhow::bail!("cuda disabled")
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_batch_step(
        &self,
        slots: &[i32],
        in_toks: &[u32],
        positions: &[i32],
        use_dec_stream: bool,
        temps: &[f32],
        top_ps: &[f32],
        top_ks: &[i32],
        min_ps: &[f32],
        seeds: &[u64],
    ) -> Result<Vec<u32>> {
        #[cfg(feature = "cuda")]
        {
            let mut out = vec![0u32; slots.len()];
            let rc = unsafe {
                ffi::mg5090_engine_decode_batch_step(
                    self.ptr,
                    slots.as_ptr(),
                    in_toks.as_ptr(),
                    positions.as_ptr(),
                    slots.len() as i32,
                    i32::from(use_dec_stream),
                    temps.as_ptr(),
                    top_ps.as_ptr(),
                    top_ks.as_ptr(),
                    min_ps.as_ptr(),
                    seeds.as_ptr(),
                    out.as_mut_ptr(),
                )
            };
            if rc != 0 {
                anyhow::bail!("mg5090_engine_decode_batch_step error {rc}");
            }
            Ok(out)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (in_toks, positions, use_dec_stream, temps, top_ps, top_ks, min_ps, seeds);
            Ok(vec![EOS_TOKEN_ID; slots.len()])
        }
    }

    pub fn snapshot_slot(&self, slot: usize, seq_len: usize) -> i32 {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_snapshot_slot(self.ptr, slot as i32, seq_len as i32)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, seq_len);
            -1
        }
    }

    pub fn restore_snapshot(&self, slot: usize, snap_id: i32) -> bool {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_restore_snapshot(self.ptr, slot as i32, snap_id) == 0
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, snap_id);
            false
        }
    }

    pub fn free_snapshot(&self, snap_id: i32) {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_free_snapshot(self.ptr, snap_id);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = snap_id;
    }

    pub fn swa_slot_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        unsafe {
            return ffi::mg5090_engine_swa_slot_bytes(self.ptr);
        }
        #[cfg(not(feature = "cuda"))]
        {
            crate::vram_planner::target_swa_ring_bytes(self.swa_dtype)
                + if self.enable_dflash2 {
                    crate::vram_planner::draft_swa_ring_bytes(self.swa_dtype)
                } else {
                    0
                }
        }
    }

    pub fn vis_loaded(&self) -> bool {
        #[cfg(feature = "cuda")]
        unsafe {
            return ffi::mg5090_engine_vis_loaded(self.ptr) != 0;
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    pub fn engine_stats(&self) -> (u64, u64, u64) {
        #[cfg(feature = "cuda")]
        unsafe {
            let (mut h, mut m, mut fb) = (0u64, 0u64, 0u64);
            ffi::mg5090_engine_stats(self.ptr, &mut h, &mut m, &mut fb);
            return (h, m, fb);
        }
        #[cfg(not(feature = "cuda"))]
        {
            (0, 0, 0)
        }
    }

    pub fn set_l2_pin_mode(&self, active_slots: usize, slot_idx: usize, pin_mode: i32) {
        #[cfg(feature = "cuda")]
        unsafe {
            ffi::mg5090_engine_set_l2_mode(
                self.ptr,
                active_slots as i32,
                slot_idx as i32,
                pin_mode,
            );
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (active_slots, slot_idx, pin_mode);
    }

    pub fn encode_vision(
        &self,
        patches_f32: &[f32],
        plan: &crate::vision::VisionPrepPlan,
        use_pf_stream: bool,
    ) -> Result<(Vec<u16>, usize)> {
        let n_patches = plan.window_index.len();
        let n_merged = n_patches / 4;
        #[cfg(feature = "cuda")]
        {
            let mut out = vec![0u16; n_merged * crate::model_config::HIDDEN_SIZE];
            let mut got_merged = 0i32;
            let rc = unsafe {
                ffi::mg5090_engine_encode_vision(
                    self.ptr,
                    i32::from(use_pf_stream),
                    patches_f32.as_ptr(),
                    n_patches as i32,
                    plan.window_index.as_ptr(),
                    plan.reverse_index.as_ptr(),
                    plan.pixel_shuffle_index.as_ptr(),
                    plan.cu_seqlens.as_ptr(),
                    (plan.cu_seqlens.len() - 1) as i32,
                    plan.cu_window_seqlens.as_ptr(),
                    (plan.cu_window_seqlens.len() - 1) as i32,
                    plan.pos_hw.as_ptr(),
                    plan.interp_indices.as_ptr(),
                    plan.interp_weights.as_ptr(),
                    out.as_mut_ptr(),
                    &mut got_merged,
                )
            };
            if rc != 0 {
                anyhow::bail!("mg5090_engine_encode_vision error {rc}");
            }
            Ok((out, got_merged as usize))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (patches_f32, use_pf_stream);
            Ok((vec![0u16; n_merged * crate::model_config::HIDDEN_SIZE], n_merged))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunk_mm(
        &self,
        slot: usize,
        tokens: &[u32],
        pos0: usize,
        vis: &VisionInputBatch,
        use_pf_stream: bool,
        sample_last: bool,
        sampling: &SamplingParams,
        seen_toks: &[u32],
    ) -> Result<Option<u32>> {
        #[cfg(feature = "cuda")]
        {
            let mut out = 0u32;
            let use_seen = sampling.has_penalties() && !seen_toks.is_empty();
            let s_ptr = if use_seen { seen_toks.as_ptr() } else { std::ptr::null() };
            let s_len = if use_seen { seen_toks.len().min(4096) as i32 } else { 0 };
            let rc = unsafe {
                ffi::mg5090_engine_prefill_chunk_mm(
                    self.ptr,
                    slot as i32,
                    tokens.as_ptr(),
                    tokens.len() as i32,
                    pos0 as i32,
                    vis.embeds_bf16.as_ptr(),
                    vis.n_vis_tokens as i32,
                    vis.mm_pos_map.as_ptr(),
                    i32::from(use_pf_stream),
                    i32::from(sample_last),
                    sampling.effective_temperature(),
                    sampling.top_p,
                    sampling.top_k as i32,
                    sampling.min_p,
                    sampling.repetition_penalty,
                    sampling.frequency_penalty,
                    sampling.presence_penalty,
                    s_ptr,
                    s_len,
                    sampling.seed,
                    &mut out,
                )
            };
            if rc != 0 {
                anyhow::bail!("mg5090_engine_prefill_chunk_mm error {rc}");
            }
            Ok(sample_last.then_some(out))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = vis;
            self.prefill_chunk(slot, tokens, pos0, use_pf_stream, sample_last, sampling, seen_toks)
        }
    }
}

#[cfg(feature = "cuda")]
impl Drop for LiveGpuEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                ffi::mg5090_engine_destroy(self.ptr);
            }
        }
    }
}

struct SnapMeta {
    snap_id: i32,
    tenant_id: String,
    run_id: Option<String>,
    prefix_len: usize,
    prefix_tokens: Vec<u32>,
    vision_digest: u64,
    is_pinned: bool,
    last_used: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct WidthStats {
    ema_ms_per_tok: f64,
    ema_committed: f64,
    rounds: u32,
    consecutive_losses: u8,
    paused_until_round: u64,
}

impl WidthStats {
    fn record(&mut self, alpha: f64, ms_per_tok: f64, committed: f64) {
        if self.rounds == 0 {
            self.ema_ms_per_tok = ms_per_tok;
            self.ema_committed = committed;
        } else {
            self.ema_ms_per_tok = (1.0 - alpha) * self.ema_ms_per_tok + alpha * ms_per_tok;
            self.ema_committed = (1.0 - alpha) * self.ema_committed + alpha * committed;
        }
        self.rounds = self.rounds.saturating_add(1);
    }
}

pub const BDF_K_CANDIDATES: [usize; 5] = [1, 3, 7, 11, 15];
const BDF_CONCURRENCY_SLOTS: usize = 15;
const BDF_PRIOR_K: [usize; BDF_CONCURRENCY_SLOTS] = [
    15, 7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 3, 3, 3,
];
const GOV_EXPLORE_ROUNDS: u32 = 2;
const GOV_PAUSE_LOSSES: u8 = 4;
const GOV_PAUSE_ROUNDS: u64 = 24;
const GOV_LOSS_MARGIN: f64 = 1.03;

#[derive(Debug, Clone)]
pub struct AdaptiveBdfController {
    max_b: usize,
    global_round: [u64; BDF_CONCURRENCY_SLOTS],
    stats: [[WidthStats; BDF_K_CANDIDATES.len()]; BDF_CONCURRENCY_SLOTS],
}

impl AdaptiveBdfController {
    pub fn new(start_slots: usize) -> Self {
        let _ = start_slots;
        Self {
            max_b: 16,
            global_round: [0; BDF_CONCURRENCY_SLOTS],
            stats: [[WidthStats::default(); BDF_K_CANDIDATES.len()]; BDF_CONCURRENCY_SLOTS],
        }
    }

    pub fn k_for_slots(&self, n_slots: usize, max_b: usize) -> usize {
        let eff_max = max_b.min(self.max_b);
        let cap = batched_dflash_k_for_slots(n_slots, eff_max);
        if cap == 0 || !(2..=16).contains(&n_slots) {
            return 0;
        }
        let c_idx = n_slots - 2;
        let now = self.global_round[c_idx];
        let row = &self.stats[c_idx];

        let mut best_wi: Option<usize> = None;
        let mut best_ms = f64::INFINITY;
        for (wi, &w) in BDF_K_CANDIDATES.iter().enumerate().rev() {
            if w > cap {
                continue;
            }
            let s = row[wi];
            if now < s.paused_until_round {
                continue;
            }
            if s.rounds >= GOV_EXPLORE_ROUNDS && s.ema_ms_per_tok < best_ms {
                best_ms = s.ema_ms_per_tok;
                best_wi = Some(wi);
            }
        }

        let Some(bwi) = best_wi else {
            let prior = BDF_PRIOR_K[c_idx].min(cap);
            if let Some(pwi) = BDF_K_CANDIDATES.iter().position(|&w| w == prior)
                && now >= row[pwi].paused_until_round
            {
                return prior;
            }
            for (wi, &w) in BDF_K_CANDIDATES.iter().enumerate().rev() {
                if w <= cap && now >= row[wi].paused_until_round {
                    return w;
                }
            }
            let mut fb_w = prior;
            let mut fb_ms = f64::INFINITY;
            for (wi, &w) in BDF_K_CANDIDATES.iter().enumerate().rev() {
                if w <= cap && row[wi].rounds > 0 && row[wi].ema_ms_per_tok < fb_ms {
                    fb_ms = row[wi].ema_ms_per_tok;
                    fb_w = w;
                }
            }
            return fb_w;
        };

        if bwi > 0 {
            let lower = bwi - 1;
            if now >= row[lower].paused_until_round && row[lower].rounds < GOV_EXPLORE_ROUNDS {
                return BDF_K_CANDIDATES[lower];
            }
        }
        if bwi + 1 < BDF_K_CANDIDATES.len() {
            let higher = bwi + 1;
            let hw = BDF_K_CANDIDATES[higher];
            if hw <= cap
                && now >= row[higher].paused_until_round
                && row[higher].rounds < GOV_EXPLORE_ROUNDS
            {
                return hw;
            }
        }
        BDF_K_CANDIDATES[bwi]
    }

    pub fn observe_batch_round(
        &mut self,
        n_slots: usize,
        proposed_k: usize,
        total_committed: usize,
        round_ms: f64,
    ) {
        if !(2..=16).contains(&n_slots) {
            return;
        }
        let Some(wi) = BDF_K_CANDIDATES.iter().position(|&w| w == proposed_k) else {
            return;
        };
        let cap = batched_dflash_k_for_slots(n_slots, self.max_b);
        if proposed_k > cap {
            return;
        }
        let c_idx = n_slots - 2;
        self.global_round[c_idx] = self.global_round[c_idx].saturating_add(1);
        let now = self.global_round[c_idx];
        let committed = total_committed.max(1) as f64;
        let ms_per_tok = round_ms.max(0.05) / committed;
        let row = &mut self.stats[c_idx];
        row[wi].record(0.25, ms_per_tok, committed);

        let mut best_other_ms = f64::INFINITY;
        for (j, &w) in BDF_K_CANDIDATES.iter().enumerate() {
            if j == wi || w > cap {
                continue;
            }
            if row[j].rounds >= GOV_EXPLORE_ROUNDS && now >= row[j].paused_until_round {
                best_other_ms = best_other_ms.min(row[j].ema_ms_per_tok);
            }
        }
        if best_other_ms.is_finite() && row[wi].ema_ms_per_tok > best_other_ms * GOV_LOSS_MARGIN {
            row[wi].consecutive_losses = row[wi].consecutive_losses.saturating_add(1);
            if row[wi].consecutive_losses >= GOV_PAUSE_LOSSES {
                row[wi].paused_until_round = now + GOV_PAUSE_ROUNDS;
                row[wi].consecutive_losses = 0;
            }
        } else {
            row[wi].consecutive_losses = 0;
        }
    }
}

pub const DFLASH_K_BUCKETS: [usize; 4] = [4, 8, 12, 15];

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveDFlashController {
    active_idx: usize,
    global_round: u64,
    stats: [WidthStats; 4],
}

impl AdaptiveDFlashController {
    pub fn new(start_k: usize) -> Self {
        let active_idx = DFLASH_K_BUCKETS
            .iter()
            .position(|&k| k >= start_k)
            .unwrap_or(DFLASH_K_BUCKETS.len() - 1);
        Self {
            active_idx,
            global_round: 0,
            stats: [WidthStats::default(); 4],
        }
    }

    pub fn current_k(&self) -> usize {
        DFLASH_K_BUCKETS[self.active_idx]
    }

    pub fn observe_round(
        &mut self,
        proposed: usize,
        accepted: usize,
        round_ms: f64,
        emitted_tokens: &[u32],
    ) {
        if proposed == 0 {
            return;
        }
        self.global_round = self.global_round.saturating_add(1);
        let now = self.global_round;
        let w_idx = DFLASH_K_BUCKETS
            .iter()
            .position(|&k| k >= proposed)
            .unwrap_or(DFLASH_K_BUCKETS.len() - 1);
        let committed = (accepted.min(proposed) + 1) as f64;
        let ms_per_tok = round_ms.max(0.05) / committed;
        self.stats[w_idx].record(0.30, ms_per_tok, committed);

        let mut best_other_ms = f64::INFINITY;
        for (j, st) in self.stats.iter().enumerate() {
            if j != w_idx && st.rounds >= GOV_EXPLORE_ROUNDS && now >= st.paused_until_round {
                best_other_ms = best_other_ms.min(st.ema_ms_per_tok);
            }
        }
        if best_other_ms.is_finite()
            && self.stats[w_idx].ema_ms_per_tok > best_other_ms * GOV_LOSS_MARGIN
        {
            self.stats[w_idx].consecutive_losses =
                self.stats[w_idx].consecutive_losses.saturating_add(1);
            if self.stats[w_idx].consecutive_losses >= GOV_PAUSE_LOSSES {
                self.stats[w_idx].paused_until_round = now + GOV_PAUSE_ROUNDS;
                self.stats[w_idx].consecutive_losses = 0;
            }
        } else {
            self.stats[w_idx].consecutive_losses = 0;
        }

        if emitted_tokens.contains(&EOM_TOKEN_ID) {
            for st in &mut self.stats {
                st.paused_until_round = 0;
                st.consecutive_losses = 0;
            }
            self.active_idx = if self.active_idx < 2 {
                2
            } else {
                (self.active_idx + 1).min(DFLASH_K_BUCKETS.len() - 1)
            };
            return;
        }

        let cur_paused = now < self.stats[self.active_idx].paused_until_round;
        let cur_ms = if self.stats[self.active_idx].rounds > 0 && !cur_paused {
            self.stats[self.active_idx].ema_ms_per_tok
        } else {
            f64::INFINITY
        };

        if cur_ms.is_finite() || cur_paused {
            let mut best_idx = self.active_idx;
            let mut best_ms = cur_ms;
            for (j, st) in self.stats.iter().enumerate() {
                if j == self.active_idx || st.rounds == 0 || now < st.paused_until_round {
                    continue;
                }
                let threshold = if cur_ms.is_finite() {
                    cur_ms * 0.97
                } else {
                    f64::INFINITY
                };
                if st.ema_ms_per_tok < best_ms && st.ema_ms_per_tok < threshold {
                    best_ms = st.ema_ms_per_tok;
                    best_idx = j;
                }
            }
            if best_idx != self.active_idx {
                self.active_idx = best_idx;
                return;
            }
        }

        if self.active_idx == 2
            && self.stats[3].rounds < GOV_EXPLORE_ROUNDS
            && now >= self.stats[3].paused_until_round
            && self.stats[2].ema_committed >= 4.0
        {
            self.active_idx = 3;
            return;
        }

        if self.active_idx > 0
            && self.stats[self.active_idx].rounds >= GOV_EXPLORE_ROUNDS
            && self.stats[self.active_idx - 1].rounds < GOV_EXPLORE_ROUNDS
            && now >= self.stats[self.active_idx - 1].paused_until_round
        {
            let probe_ceil = if self.active_idx >= 2 { 4.5 } else { 2.5 };
            if self.stats[self.active_idx].ema_committed <= probe_ceil {
                self.active_idx -= 1;
                return;
            }
        }

        if cur_paused {
            for &fallback in &[2usize, 1, 0, 3] {
                if now >= self.stats[fallback].paused_until_round {
                    self.active_idx = fallback;
                    break;
                }
            }
        }
    }
}

struct SlotState {
    slot: usize,
    tenant_id: String,
    run_id: Option<String>,
    prompt_tokens: Vec<u32>,
    prefix_hashes: Vec<u64>,
    vision_digest: u64,
    prefix_hasher: RollingPrefixHasher,
    vision: Option<VisionInputBatch>,
    priority: RequestPriority,
    admitted_gen: Option<u64>,
    generated_tokens: Vec<u32>,
    prefilled: usize,
    pos: usize,
    last_tok: u32,
    generated: usize,
    sampling: SamplingParams,
    allow_cache: bool,
    cancel: Arc<AtomicBool>,
    tx: tmpsc::Sender<WorkerEvent>,
    is_warm_only: bool,
    warm_ack: Option<oneshot::Sender<WarmOutcome>>,
    age_ticks: usize,
    t_start: Instant,
    reused_tokens: usize,
    restore_ms: f64,
    prefill_ms: f64,
    dflash_accepted_total: u64,
    dflash_rounds_total: u64,
    dflash_ctrl: AdaptiveDFlashController,
    loop_guard: LiveLoopGuard,
    pending_df_sync: Vec<(u32, i32)>,
}

impl SlotState {
    fn effective_sampling(&self) -> SamplingParams {
        let mut s = self.sampling.clone();
        if self.loop_guard.has_active_boost() {
            s.repetition_penalty = (s.repetition_penalty + self.loop_guard.rep_penalty_boost()).min(2.0);
            s.presence_penalty = (s.presence_penalty + self.loop_guard.presence_penalty_boost()).min(2.5);
            if s.do_sample {
                let base_t = if s.temperature <= 1e-5 { 0.4 } else { s.temperature };
                s.temperature = (base_t + self.loop_guard.temp_boost()).min(1.3);
            }
        }
        s
    }

    fn seen_tail(&self) -> Vec<u32> {
        if !self.sampling.has_penalties() && !self.loop_guard.has_active_boost() {
            return Vec::new();
        }
        seen_tail_capped(&self.prompt_tokens, &self.generated_tokens, 4096)
    }

    fn seen_tail_for_batch(&self) -> Vec<u32> {
        if !self.sampling.has_penalties() && !self.loop_guard.has_active_boost() {
            return Vec::new();
        }
        seen_tail_capped(&self.prompt_tokens, &self.generated_tokens, MAX_BATCH_SEEN_TOKENS)
    }
}

pub fn spawn_gpu_worker_with_mode(
    engine: Arc<LiveGpuEngine>,
    cache_mode: PrefixCacheMode,
) -> WorkerHandle {
    let (tx, rx) = mpsc::channel::<WorkerCommand>();
    let swa_slot_bytes = engine.swa_slot_bytes().max(1);
    let budget = detect_host_budget(swa_slot_bytes, true);
    let fence = Arc::new(RunDeletionFence::new());
    let stats = Arc::new(Mutex::new(LiveTelemetrySnapshot {
        boot_total_ms: engine.boot_total_ms,
        boot_h2d_ms: engine.boot_h2d_ms,
        max_host_snaps: budget.max_host_snaps,
        effective_cpus: budget.effective_cpus,
        effective_ram_mib: budget.effective_ram_bytes / (1024 * 1024),
        ..Default::default()
    }));
    let stats_c = Arc::clone(&stats);
    let engine_c = Arc::clone(&engine);
    let fence_c = Arc::clone(&fence);
    let max_snaps = if cache_mode == PrefixCacheMode::Off {
        0
    } else {
        budget.max_host_snaps
    };
    std::thread::Builder::new()
        .name("muse-5090-gpu-worker".to_string())
        .spawn(move || run_gpu_worker_loop(engine_c, rx, stats_c, fence_c, max_snaps, cache_mode))
        .expect("spawn muse-5090-gpu-worker");
    WorkerHandle {
        tx,
        stats,
        engine,
        fence,
    }
}

fn push_warm_dedup(queue: &mut Vec<WorkerCommand>, tenant_id: &str, cmd: WorkerCommand) {
    queue.retain(|existing| {
        if let WorkerCommand::WarmPrefix { tenant_id: t, .. } = existing {
            t != tenant_id
        } else {
            true
        }
    });
    queue.push(cmd);
}

fn insert_snap_lru(
    engine: &LiveGpuEngine,
    snaps: &mut HashMap<u64, SnapMeta>,
    max_snaps: usize,
    key: u64,
    meta: SnapMeta,
) {
    if let Some(prev) = snaps.remove(&key) {
        engine.free_snapshot(prev.snap_id);
    }
    while snaps.len() >= max_snaps {
        let victim_opt = snaps
            .iter()
            .filter(|(_, m)| !m.is_pinned)
            .min_by_key(|(_, m)| (m.last_used, usize::MAX - m.prefix_len))
            .or_else(|| {
                snaps
                    .iter()
                    .min_by_key(|(_, m)| (m.last_used, usize::MAX - m.prefix_len))
            })
            .map(|(&k, _)| k);
        let Some(victim_key) = victim_opt else {
            break;
        };
        if let Some(victim) = snaps.remove(&victim_key) {
            engine.free_snapshot(victim.snap_id);
        }
    }
    snaps.insert(key, meta);
}

fn run_gpu_worker_loop(
    engine: Arc<LiveGpuEngine>,
    rx: mpsc::Receiver<WorkerCommand>,
    stats: Arc<Mutex<LiveTelemetrySnapshot>>,
    fence: Arc<RunDeletionFence>,
    max_host_snaps: usize,
    cache_mode: PrefixCacheMode,
) {
    let dispatch_cpu = pin_current_thread_to_best_dispatch_core();
    let numa = engine.pin_numa();
    let target_swa_b = crate::vram_planner::target_swa_ring_bytes(engine.swa_dtype);
    let draft_swa_b = if engine.enable_dflash2 {
        crate::vram_planner::draft_swa_ring_bytes(engine.swa_dtype)
    } else {
        0
    };
    tracing::info!(
        dispatch_cpu,
        numa_node = numa,
        max_slots = engine.max_slots,
        max_seq_len = engine.max_seq_len,
        max_host_snaps,
        cache_mode = ?cache_mode,
        green_ctx_ready = engine.green_ctx_ready(),
        dflash2 = engine.enable_dflash2,
        vis_loaded = engine.vis_loaded(),
        "muse-5090-gpu-worker started"
    );

    let mut green_bank = GreenCtxSchedulerBank::preallocate_for_sm_count(crate::RTX5090_SM_COUNT);
    let l2_cfg = L2ArenaConfig::default();
    let mut free_slots: Vec<usize> = (0..engine.max_slots).rev().collect();
    let mut pending_gen: Vec<WorkerCommand> = Vec::new();
    let mut pending_warm: Vec<WorkerCommand> = Vec::new();
    let mut in_progress: Vec<SlotState> = Vec::new();
    let mut active: Vec<SlotState> = Vec::new();
    let mut snaps: HashMap<u64, SnapMeta> = HashMap::new();
    let mut clock: u64 = 0;
    let fixed_dflash_k = std::env::var("MG5090_FIXED_K")
        .map(|v| v == "1")
        .unwrap_or(false);
    let start_dflash_k = std::env::var("MG5090_DF_START_K")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(12)
        .clamp(if fixed_dflash_k { 1 } else { 4 }, DFLASH2_BLOCK_SIZE);
    let gov_log = std::env::var("MG5090_GOV_LOG")
        .map(|v| v == "1")
        .unwrap_or(false);
    let mut gov_rounds_seen = 0u64;
    let bdf_enabled = std::env::var("MG5090_BDF")
        .map(|v| v != "0")
        .unwrap_or(true);
    let bdf_max_b = std::env::var("MG5090_BDF_MAX_B")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|v| v.clamp(0, 16))
        .unwrap_or(16);
    let bdf_k_override = std::env::var("MG5090_BDF_K")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| (1..=15).contains(&v));
    let bdf_adapt = std::env::var("MG5090_BDF_ADAPT")
        .map(|v| v != "0")
        .unwrap_or(true);
    let overlap_enabled = std::env::var("MG5090_OVERLAP")
        .map(|v| v != "0")
        .unwrap_or(true);
    let bdf_split_32 = std::env::var("MG5090_BDF_SPLIT32")
        .map(|v| v != "0")
        .unwrap_or(false);
    let prefill_tile_override = std::env::var("MG5090_PREFILL_TILE")
        .ok()
        .and_then(|v| parse_prefill_tile_override(&v))
        .filter(|&t| t != PrefillAttnTile::Auto);
    let prefill_chunk_override = std::env::var("MG5090_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v >= 64);
    let hw_max_prefill_tok = engine.max_prefill_tok();
    let mut bdf_ctrl = AdaptiveBdfController::new(4);
    let ecu = crate::long_context_watchdog::Rtx5090TelemetryEcu::default();
    let ecu_temp = Arc::new(AtomicU32::new(0));
    let ecu_pwr_mw = Arc::new(AtomicU32::new(0));
    let ecu_lim_mw = Arc::new(AtomicU32::new((ecu.power_limit_w * 1000.0) as u32));
    let ecu_stop = Arc::new(AtomicBool::new(false));
    let _ecu_thread = {
        let t_a = Arc::clone(&ecu_temp);
        let p_a = Arc::clone(&ecu_pwr_mw);
        let l_a = Arc::clone(&ecu_lim_mw);
        let stop_a = Arc::clone(&ecu_stop);
        std::thread::Builder::new()
            .name("mg5090-nvml-ecu".to_string())
            .spawn(move || {
                let Some(nvml) = perence_probe::nvml::NvmlBackend::try_load() else {
                    return;
                };
                let mut prev_m = HashMap::new();
                let mut procs = Vec::new();
                while !stop_a.load(Ordering::Relaxed) {
                    let gm = nvml.sample(&mut prev_m, &mut procs, false);
                    if gm.available {
                        t_a.store(gm.temp_c.max(0.0) as u32, Ordering::Relaxed);
                        p_a.store((gm.power_w.max(0.0) * 1000.0) as u32, Ordering::Relaxed);
                        if let Some(lw) = gm.power_limit_w
                            && lw > 0.0
                        {
                            l_a.store((lw * 1000.0) as u32, Ordering::Relaxed);
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_secs(1));
                }
            })
            .ok()
    };
    let mut ecu_max_df_k = DFLASH2_BLOCK_SIZE;
    let mut last_ecu_check = Instant::now();
    let mut last_ecu_regime = String::from("FullPerformance");
    let mut last_ttft_ms = 0.0f64;

    let find_best_snap = |snaps: &mut HashMap<u64, SnapMeta>,
                          tenant_id: &str,
                          tokens: &[u32],
                          vision_digest: u64,
                          hashes: &[u64],
                          clock: &mut u64|
     -> Option<(usize, i32)> {
        for (idx, &h) in hashes.iter().enumerate().rev() {
            if let Some(m) = snaps.get_mut(&h) {
                let len = (idx + 1) * PREFIX_PAGE_TOKENS;
                if m.tenant_id == tenant_id
                    && m.vision_digest == vision_digest
                    && m.prefix_len == len
                    && len <= tokens.len()
                    && m.prefix_tokens.as_slice() == &tokens[..len]
                {
                    *clock += 1;
                    m.last_used = *clock;
                    return Some((len, m.snap_id));
                }
            }
        }
        None
    };

    loop {
        if pending_gen.is_empty()
            && pending_warm.is_empty()
            && in_progress.is_empty()
            && active.is_empty()
        {
            match rx.recv() {
                Ok(cmd) => match cmd {
                    WorkerCommand::Generate { .. } => pending_gen.push(cmd),
                    WorkerCommand::WarmPrefix { ref tenant_id, .. } => {
                        let t = tenant_id.clone();
                        push_warm_dedup(&mut pending_warm, &t, cmd);
                    }
                    WorkerCommand::DeleteRunCache {
                        tenant_id,
                        run_id,
                        ack,
                    } => {
                        let mut removed = 0usize;
                        snaps.retain(|_, m| {
                            let drop_it =
                                m.tenant_id == tenant_id && m.run_id.as_deref() == Some(&run_id);
                            if drop_it {
                                engine.free_snapshot(m.snap_id);
                                removed += 1;
                            }
                            !drop_it
                        });
                        let _ = ack.send(removed);
                    }
                },
                Err(_) => {
                    ecu_stop.store(true, Ordering::Relaxed);
                    break;
                }
            }
        }

        while let Ok(cmd) = rx.try_recv() {
            match cmd {
                WorkerCommand::Generate { .. } => pending_gen.push(cmd),
                WorkerCommand::WarmPrefix { ref tenant_id, .. } => {
                    let t = tenant_id.clone();
                    push_warm_dedup(&mut pending_warm, &t, cmd);
                }
                WorkerCommand::DeleteRunCache {
                    tenant_id,
                    run_id,
                    ack,
                } => {
                    let mut removed = 0usize;
                    snaps.retain(|_, m| {
                        let drop_it =
                            m.tenant_id == tenant_id && m.run_id.as_deref() == Some(&run_id);
                        if drop_it {
                            engine.free_snapshot(m.snap_id);
                            removed += 1;
                        }
                        !drop_it
                    });
                    let _ = ack.send(removed);
                }
            }
        }

        while !free_slots.is_empty() && !pending_gen.is_empty() {
            let pick_q = pending_gen
                .iter()
                .enumerate()
                .min_by_key(|(idx, cmd)| match cmd {
                    WorkerCommand::Generate { priority, .. } => (*priority as usize, *idx),
                    _ => (2, *idx),
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            if let Some(WorkerCommand::Generate { tokens, .. }) = pending_gen.get(pick_q) {
                let need_pages = tokens.len().div_ceil(PREFIX_PAGE_TOKENS);
                let has_running = !active.is_empty() || !in_progress.is_empty();
                let running_slots = active.len() + in_progress.len();
                if !can_admit_with_kv_reserve(
                    engine.free_kv_pages(),
                    need_pages,
                    running_slots,
                    has_running,
                ) {
                    break;
                }
            }
            let WorkerCommand::Generate {
                tenant_id,
                run_id,
                tokens,
                prefix_hashes,
                vision,
                priority,
                sampling,
                allow_cache,
                admitted_gen,
                cancel,
                tx,
            } = pending_gen.remove(pick_q)
            else {
                continue;
            };
            if cancel.load(Ordering::Relaxed) || tx.is_closed() {
                continue;
            }
            let eff_cache = allow_cache && cache_mode != PrefixCacheMode::Off;
            let vis_digest = vision.as_ref().map_or(0u64, VisionInputBatch::digest);
            let slot = free_slots.pop().unwrap();
            let hashes = if vis_digest != 0 {
                if eff_cache {
                    rolling_tenant_prefix_hashes_64_vision(&tenant_id, &tokens, vis_digest)
                } else {
                    Vec::new()
                }
            } else {
                prefix_hashes.unwrap_or_else(|| {
                    if eff_cache {
                        rolling_tenant_prefix_hashes_64(&tenant_id, &tokens, run_id.as_deref())
                    } else {
                        Vec::new()
                    }
                })
            };
            let mut reused = 0usize;
            let mut restore_ms = 0.0f64;
            if eff_cache
                && !hashes.is_empty()
                && let Some((len, sid)) =
                    find_best_snap(&mut snaps, &tenant_id, &tokens, vis_digest, &hashes, &mut clock)
            {
                let t0 = Instant::now();
                if len < tokens.len() && engine.restore_snapshot(slot, sid) {
                    reused = len;
                    restore_ms = t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
            if reused == 0 {
                engine.reset_slot(slot);
            }
            let prefix_hasher = if let Some(&last_h) = hashes.last() {
                let aligned = hashes.len() * PREFIX_PAGE_TOKENS;
                let mut h = RollingPrefixHasher::from_aligned_checkpoint(last_h, aligned);
                if aligned < tokens.len() {
                    h.advance(&tokens[aligned..]);
                }
                h
            } else {
                let mut h = RollingPrefixHasher::new(&tenant_id, vis_digest);
                h.advance(&tokens);
                h
            };
            in_progress.push(SlotState {
                slot,
                tenant_id,
                run_id,
                prompt_tokens: tokens,
                prefix_hashes: hashes,
                vision_digest: vis_digest,
                prefix_hasher,
                vision,
                priority,
                admitted_gen,
                generated_tokens: Vec::new(),
                prefilled: reused,
                pos: reused,
                last_tok: 0,
                generated: 0,
                sampling,
                allow_cache: eff_cache,
                cancel,
                tx,
                is_warm_only: false,
                warm_ack: None,
                age_ticks: 0,
                t_start: Instant::now(),
                reused_tokens: reused,
                restore_ms,
                prefill_ms: 0.0,
                dflash_accepted_total: 0,
                dflash_rounds_total: 0,
                dflash_ctrl: AdaptiveDFlashController::new(if fixed_dflash_k { DFLASH2_BLOCK_SIZE } else { start_dflash_k }),
                loop_guard: LiveLoopGuard::new(),
                pending_df_sync: Vec::new(),
            });
        }

        if pending_gen.is_empty() && !free_slots.is_empty() && !pending_warm.is_empty() {
            let WorkerCommand::WarmPrefix {
                tenant_id,
                run_id,
                tokens,
                prefix_hashes,
                ack,
            } = pending_warm.remove(0)
            else {
                continue;
            };
            if ack.is_closed() || tokens.len() < PREFIX_PAGE_TOKENS {
                let _ = ack.send(WarmOutcome {
                    status: "skipped",
                    cached_tokens: 0,
                    prefilled_tokens: 0,
                    restore_ms: 0.0,
                    prefill_ms: 0.0,
                });
            } else {
                let aligned = (tokens.len() / PREFIX_PAGE_TOKENS) * PREFIX_PAGE_TOKENS;
                let hashes = prefix_hashes.unwrap_or_else(|| {
                    rolling_tenant_prefix_hashes_64(
                        &tenant_id,
                        &tokens[..aligned],
                        run_id.as_deref(),
                    )
                });
                let slot = free_slots.pop().unwrap();
                let (dummy_tx, _) = tmpsc::channel(1);
                let mut reused = 0usize;
                let mut restore_ms = 0.0f64;
                if let Some((len, sid)) =
                    find_best_snap(&mut snaps, &tenant_id, &tokens[..aligned], 0, &hashes, &mut clock)
                {
                    let t0 = Instant::now();
                    if engine.restore_snapshot(slot, sid) {
                        reused = len.min(aligned);
                        restore_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                if reused == 0 {
                    engine.reset_slot(slot);
                }
                if reused == aligned {
                    engine.reset_slot(slot);
                    free_slots.push(slot);
                    let _ = ack.send(WarmOutcome {
                        status: "cache_hit",
                        cached_tokens: reused,
                        prefilled_tokens: 0,
                        restore_ms,
                        prefill_ms: 0.0,
                    });
                } else {
                    let prompt_aligned = tokens[..aligned].to_vec();
                    let prefix_hasher = if let Some(&last_h) = hashes.last() {
                        let h_len = hashes.len() * PREFIX_PAGE_TOKENS;
                        let mut h = RollingPrefixHasher::from_aligned_checkpoint(last_h, h_len);
                        if h_len < prompt_aligned.len() {
                            h.advance(&prompt_aligned[h_len..]);
                        }
                        h
                    } else {
                        let mut h = RollingPrefixHasher::new(&tenant_id, 0);
                        h.advance(&prompt_aligned);
                        h
                    };
                    in_progress.push(SlotState {
                        slot,
                        tenant_id,
                        run_id,
                        prompt_tokens: prompt_aligned,
                        prefix_hashes: hashes,
                        vision_digest: 0,
                        prefix_hasher,
                        vision: None,
                        priority: RequestPriority::Background,
                        admitted_gen: None,
                        generated_tokens: Vec::new(),
                        prefilled: reused,
                        pos: reused,
                        last_tok: 0,
                        generated: 0,
                        sampling: SamplingParams::default(),
                        allow_cache: true,
                        cancel: Arc::new(AtomicBool::new(false)),
                        tx: dummy_tx,
                        is_warm_only: true,
                        warm_ack: Some(ack),
                        age_ticks: 0,
                        t_start: Instant::now(),
                        reused_tokens: reused,
                        restore_ms,
                        prefill_ms: 0.0,
                        dflash_accepted_total: 0,
                        dflash_rounds_total: 0,
                        dflash_ctrl: AdaptiveDFlashController::new(if fixed_dflash_k { DFLASH2_BLOCK_SIZE } else { start_dflash_k }),
                        loop_guard: LiveLoopGuard::new(),
                        pending_df_sync: Vec::new(),
                    });
                }
            }
        }

        let mut cancelled_count = 0u64;
        in_progress.retain(|s| {
            let dead = !s.is_warm_only && (s.cancel.load(Ordering::Relaxed) || s.tx.is_closed());
            if dead {
                engine.reset_slot(s.slot);
                free_slots.push(s.slot);
                cancelled_count += 1;
            }
            !dead
        });
        active.retain(|s| {
            let dead = s.cancel.load(Ordering::Relaxed) || s.tx.is_closed();
            if dead {
                engine.reset_slot(s.slot);
                free_slots.push(s.slot);
                cancelled_count += 1;
            }
            !dead
        });

        let mut prompt_added = 0u64;
        let mut comp_added = 0u64;
        let mut loop_breaks_added = 0u64;
        let mut loop_stops_added = 0u64;
        let mut dflash_acc_added = 0u64;
        let mut dflash_rnd_added = 0u64;
        let mut ran_decode_overlap = false;

        if !in_progress.is_empty() {
            let pick = in_progress
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| {
                    let rem = s.prompt_tokens.len().saturating_sub(s.prefilled);
                    (
                        usize::from(s.is_warm_only),
                        s.priority as usize,
                        rem.saturating_sub(s.age_ticks * 256),
                    )
                })
                .map(|(i, _)| i)
                .unwrap();
            for (i, s) in in_progress.iter_mut().enumerate() {
                if i != pick {
                    s.age_ticks += 1;
                }
            }
            let mut st = in_progress.swap_remove(pick);
            let rem = st.prompt_tokens.len().saturating_sub(st.prefilled);
            let free_vram = if active.is_empty() {
                engine.free_vram_bytes()
            } else {
                usize::MAX
            };
            let mut plan = plan_prefill(
                active.len(),
                st.prefilled,
                rem,
                free_vram,
                hw_max_prefill_tok,
            );
            if let Some(c_ov) = prefill_chunk_override {
                plan.chunk_cap = c_ov.clamp(64, hw_max_prefill_tok);
            }
            if let Some(t_ov) = prefill_tile_override {
                plan.attn_tile = t_ov;
            }
            engine.set_prefill_mode(plan.attn_tile);
            let chunk_cap = plan.chunk_cap;
            let mut take = rem.min(chunk_cap);
            let end_pos = st.prefilled + take;
            let align_end = (end_pos / PREFIX_PAGE_TOKENS) * PREFIX_PAGE_TOKENS;
            let align_prev = align_end.saturating_sub(PREFIX_PAGE_TOKENS);
            let skip_tail_end = st.prompt_tokens.len().saturating_sub(align_end) <= 48;
            let force_tail_prev = st.allow_cache
                && !st.is_warm_only
                && end_pos == st.prompt_tokens.len()
                && align_prev > st.prefilled
                && align_prev >= 512;
            let force_tail_snap = st.allow_cache
                && !st.is_warm_only
                && !skip_tail_end
                && end_pos == st.prompt_tokens.len()
                && align_end > st.prefilled
                && align_end < end_pos
                && align_end >= PREFIX_PAGE_TOKENS;
            if force_tail_prev {
                take = align_prev - st.prefilled;
            } else if force_tail_snap {
                take = align_end - st.prefilled;
            }
            let is_last_chunk = st.prefilled + take == st.prompt_tokens.len();

            let decision = green_bank.decide(OverlapDecisionInputs {
                active_decode_slots: active.len(),
                prefill_tokens: rem,
                has_vision_vit: st.vision.is_some(),
            });
            let use_overlap = overlap_enabled
                && st.vision.is_none()
                && matches!(decision, MixedDispatchMode::GreenContextOverlap(_))
                && engine.green_ctx_ready()
                && !active.is_empty()
                && active.len() <= 32
                && rem >= PREFILL_INTERLEAVE_CHUNK;

            let pf_slice = &st.prompt_tokens[st.prefilled..st.prefilled + take];
            let pf_seen = st.seen_tail();
            let pf_res: Result<Option<u32>>;
            let t_pf = Instant::now();

            if use_overlap {
                ran_decode_overlap = true;
                let p_idx = match decision {
                    MixedDispatchMode::GreenContextOverlap(p) => {
                        GreenCtxSchedulerBank::profile_index(p)
                    }
                    _ => 0,
                };
                engine.set_green_profile(p_idx);
                let eng_ref = &engine;
                let st_slot = st.slot;
                let st_pos = st.prefilled;
                let st_samp = &st.sampling;
                let st_warm = st.is_warm_only;
                let mut pf_out: Result<Option<u32>> = Ok(None);
                let pf_done = AtomicBool::new(false);
                let active_len = active.len();
                let mut acc_outs: Vec<Vec<u32>> = Vec::new();
                let mut cur_toks: Vec<u32> = active.iter().map(|s| s.last_tok).collect();
                let mut cur_pos: Vec<i32> = active.iter().map(|s| s.pos as i32).collect();
                let slots_v: Vec<i32> = active.iter().map(|s| s.slot as i32).collect();
                let temps_v: Vec<f32> = active.iter().map(|s| s.sampling.effective_temperature()).collect();
                let top_ps_v: Vec<f32> = active.iter().map(|s| s.sampling.top_p).collect();
                let top_ks_v: Vec<i32> = active.iter().map(|s| s.sampling.top_k as i32).collect();
                let min_ps_v: Vec<f32> = active.iter().map(|s| s.sampling.min_p).collect();
                let base_seeds_v: Vec<u64> = active.iter().map(|s| s.sampling.seed).collect();
                let active_txs: Vec<tmpsc::Sender<WorkerEvent>> =
                    active.iter().map(|s| s.tx.clone()).collect();
                let active_stop_eos: Vec<bool> =
                    active.iter().map(|s| s.sampling.stop_eos).collect();
                let rem_caps: Vec<usize> = active
                    .iter()
                    .map(|s| s.sampling.max_new_tokens.saturating_sub(s.generated))
                    .collect();
                let min_cap = rem_caps.iter().copied().min().unwrap_or(1).clamp(1, 4);
                let mut sync_triples: Vec<(i32, u32, i32)> = Vec::new();
                let solo_samp = (active_len == 1).then(|| active[0].sampling.clone());
                let solo_seen = if active_len == 1 {
                    active[0].seen_tail()
                } else {
                    Vec::new()
                };

                std::thread::scope(|scope| {
                    let pf_done_ref = &pf_done;
                    let pf_h = scope.spawn(move || {
                        let r = eng_ref.prefill_chunk(
                            st_slot,
                            pf_slice,
                            st_pos,
                            true,
                            !st_warm && is_last_chunk,
                            st_samp,
                            &pf_seen,
                        );
                        pf_done_ref.store(true, Ordering::Release);
                        r
                    });
                    for step_idx in 0..min_cap {
                        if step_idx > 0 && pf_done.load(Ordering::Acquire) {
                            break;
                        }
                        if active_len == 1 {
                            match eng_ref.decode_step(
                                slots_v[0] as usize,
                                cur_toks[0],
                                cur_pos[0] as usize,
                                true,
                                solo_samp.as_ref().unwrap(),
                                &solo_seen,
                            ) {
                                Ok(tok) => {
                                    let _ = active_txs[0].try_send(WorkerEvent::Token {
                                        token_id: tok,
                                        dflash_accepted: 0,
                                        dflash_proposed: 0,
                                    });
                                    sync_triples.push((slots_v[0], cur_toks[0], cur_pos[0]));
                                    cur_toks[0] = tok;
                                    cur_pos[0] += 1;
                                    acc_outs.push(vec![tok]);
                                    if active_stop_eos[0] && (tok == EOS_TOKEN_ID || tok == EOT_TOKEN_ID) {
                                        break;
                                    }
                                }
                                Err(_) => break,
                            }
                        } else {
                            let seeds_v: Vec<u64> = base_seeds_v
                                .iter()
                                .zip(cur_pos.iter())
                                .map(|(&sd, &ps)| sd.wrapping_add(ps as u64))
                                .collect();
                            match eng_ref.decode_batch_step(
                                &slots_v,
                                &cur_toks,
                                &cur_pos,
                                true,
                                &temps_v,
                                &top_ps_v,
                                &top_ks_v,
                                &min_ps_v,
                                &seeds_v,
                            ) {
                                Ok(vs) => {
                                    let mut hit_eos = false;
                                    for (j, &t) in vs.iter().enumerate() {
                                        let _ = active_txs[j].try_send(WorkerEvent::Token {
                                            token_id: t,
                                            dflash_accepted: 0,
                                            dflash_proposed: 0,
                                        });
                                        sync_triples.push((slots_v[j], cur_toks[j], cur_pos[j]));
                                        cur_toks[j] = t;
                                        cur_pos[j] += 1;
                                        if active_stop_eos[j] && (t == EOS_TOKEN_ID || t == EOT_TOKEN_ID) {
                                            hit_eos = true;
                                        }
                                    }
                                    acc_outs.push(vs);
                                    if hit_eos {
                                        break;
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    pf_out = pf_h
                        .join()
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("pf thread panic")));
                });
                engine.set_green_profile(0);
                pf_res = pf_out;

                if !acc_outs.is_empty() {
                    let mut done_idx = Vec::new();
                    for outs in acc_outs {
                        let mut alive = vec![true; active.len()];
                        for &(di, _) in &done_idx {
                            alive[di] = false;
                        }
                        for (i, (&tok, s)) in outs.iter().zip(active.iter_mut()).enumerate() {
                            if !alive[i] {
                                continue;
                            }
                            s.last_tok = tok;
                            s.pos += 1;
                            s.generated += 1;
                            s.generated_tokens.push(tok);
                            comp_added += 1;
                            if (s.sampling.stop_eos
                                && (tok == EOS_TOKEN_ID || tok == EOT_TOKEN_ID))
                                || s.generated >= s.sampling.max_new_tokens
                            {
                                let reason = if s.sampling.stop_eos
                                    && (tok == EOS_TOKEN_ID || tok == EOT_TOKEN_ID)
                                {
                                    "stop"
                                } else {
                                    "length"
                                };
                                done_idx.push((i, reason));
                            } else {
                                match s.loop_guard.push(tok) {
                                    LoopGuardAction::HardStop => {
                                        loop_stops_added += 1;
                                        done_idx.push((i, "stop"));
                                    }
                                    LoopGuardAction::SoftBreak => {
                                        loop_breaks_added += 1;
                                    }
                                    LoopGuardAction::Continue => {}
                                }
                            }
                        }
                    }
                    done_idx.sort_by_key(|&(i, _)| i);
                    let mut dead_slots: Vec<i32> = Vec::with_capacity(done_idx.len());
                    for (i, reason) in done_idx.into_iter().rev() {
                        let f = active.remove(i);
                        dead_slots.push(f.slot as i32);
                        let _ = f.tx.try_send(WorkerEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: f.prompt_tokens.len(),
                            completion_tokens: f.generated,
                            dflash_accepted_total: f.dflash_accepted_total,
                            dflash_rounds_total: f.dflash_rounds_total,
                        });
                        engine.reset_slot(f.slot);
                        free_slots.push(f.slot);
                    }
                    if engine.enable_dflash2 && !sync_triples.is_empty() && !active.is_empty() {
                        for (sl, tk, po) in sync_triples {
                            if !dead_slots.contains(&sl)
                                && let Some(s) = active.iter_mut().find(|x| x.slot as i32 == sl)
                            {
                                s.pending_df_sync.push((tk, po));
                            }
                        }
                        let need_flush = active.iter().any(|s| s.pending_df_sync.len() >= 256);
                        if need_flush {
                            let mut s_sl = Vec::new();
                            let mut s_tk = Vec::new();
                            let mut s_po = Vec::new();
                            for s in active.iter_mut() {
                                for (tk, po) in s.pending_df_sync.drain(..) {
                                    s_sl.push(s.slot as i32);
                                    s_tk.push(tk);
                                    s_po.push(po);
                                }
                            }
                            if !s_sl.is_empty() {
                                let _ = engine.sync_df_ctx(&s_sl, &s_tk, &s_po);
                            }
                        }
                    }
                }
            } else if let Some(ref vis) = st.vision {
                let start = st.prefilled;
                let end = st.prefilled + take;
                let mut sub_map = vec![-1i32; take];
                if end <= vis.mm_pos_map.len() {
                    sub_map.copy_from_slice(&vis.mm_pos_map[start..end]);
                }
                let sub_vis = VisionInputBatch {
                    embeds_bf16: Arc::clone(&vis.embeds_bf16),
                    n_vis_tokens: vis.n_vis_tokens,
                    mm_pos_map: sub_map,
                };
                pf_res = engine.prefill_chunk_mm(
                    st.slot,
                    pf_slice,
                    st.prefilled,
                    &sub_vis,
                    false,
                    !st.is_warm_only && is_last_chunk,
                    &st.sampling,
                    &pf_seen,
                );
            } else {
                pf_res = engine.prefill_chunk(
                    st.slot,
                    pf_slice,
                    st.prefilled,
                    false,
                    !st.is_warm_only && is_last_chunk,
                    &st.sampling,
                    &pf_seen,
                );
            }
            st.prefill_ms += t_pf.elapsed().as_secs_f64() * 1000.0;

            match pf_res {
                Ok(opt_tok) => {
                    st.prefilled += take;
                    st.pos = st.prefilled;
                    let fence_ok = match (st.run_id.as_deref(), st.admitted_gen) {
                        (Some(rid), Some(g)) => fence.can_commit(RunKey::new(&st.tenant_id, rid), g),
                        _ => true,
                    };
                    let snap_here = st.allow_cache
                        && fence_ok
                        && max_host_snaps > 0
                        && st.prefilled.is_multiple_of(PREFIX_PAGE_TOKENS)
                        && st.prefilled > st.reused_tokens
                        && (should_snapshot_prefix_boundary(st.prefilled)
                            || (st.prefilled + 2 * PREFIX_PAGE_TOKENS > st.prompt_tokens.len()));
                    if snap_here {
                        let sid = engine.snapshot_slot(st.slot, st.prefilled);
                        if sid >= 0 {
                            let h_idx = st.prefilled / PREFIX_PAGE_TOKENS - 1;
                            if let Some(&h) = st.prefix_hashes.get(h_idx) {
                                clock += 1;
                                insert_snap_lru(
                                    &engine,
                                    &mut snaps,
                                    max_host_snaps,
                                    h,
                                    SnapMeta {
                                        snap_id: sid,
                                        tenant_id: st.tenant_id.clone(),
                                        run_id: st.run_id.clone(),
                                        prefix_len: st.prefilled,
                                        prefix_tokens: st.prompt_tokens[..st.prefilled].to_vec(),
                                        vision_digest: st.vision_digest,
                                        is_pinned: st.is_warm_only && st.prefilled <= 2048,
                                        last_used: clock,
                                    },
                                );
                            } else {
                                engine.free_snapshot(sid);
                            }
                        }
                    }
                    if is_last_chunk {
                        if st.is_warm_only {
                            if max_host_snaps > 0 && !snap_here {
                                let sid = engine.snapshot_slot(st.slot, st.prefilled);
                                if sid >= 0 {
                                    if let Some(&h) = st.prefix_hashes.last() {
                                        clock += 1;
                                        insert_snap_lru(
                                            &engine,
                                            &mut snaps,
                                            max_host_snaps,
                                            h,
                                            SnapMeta {
                                                snap_id: sid,
                                                tenant_id: st.tenant_id.clone(),
                                                run_id: st.run_id.clone(),
                                                prefix_len: st.prefilled,
                                                prefix_tokens: st.prompt_tokens[..st.prefilled].to_vec(),
                                                vision_digest: 0,
                                                is_pinned: st.prefilled <= 4096,
                                                last_used: clock,
                                            },
                                        );
                                    } else {
                                        engine.free_snapshot(sid);
                                    }
                                }
                            }
                            if let Some(ack) = st.warm_ack.take() {
                                let _ = ack.send(WarmOutcome {
                                    status: "warmed",
                                    cached_tokens: st.reused_tokens,
                                    prefilled_tokens: st.prefilled - st.reused_tokens,
                                    restore_ms: st.restore_ms,
                                    prefill_ms: st.prefill_ms,
                                });
                            }
                            engine.reset_slot(st.slot);
                            free_slots.push(st.slot);
                        } else {
                            let first_tok = opt_tok.unwrap_or(EOS_TOKEN_ID);
                            last_ttft_ms = st.t_start.elapsed().as_secs_f64() * 1000.0;
                            prompt_added += st.prompt_tokens.len() as u64;
                            comp_added += 1;
                            let _ = st.tx.try_send(WorkerEvent::Start {
                                cached_tokens: st.reused_tokens,
                                restore_ms: st.restore_ms,
                                prefill_ms: st.prefill_ms,
                            });
                            st.last_tok = first_tok;
                            st.generated = 1;
                            st.generated_tokens.push(first_tok);
                            let _ = st.tx.try_send(WorkerEvent::Token {
                                token_id: first_tok,
                                dflash_accepted: 0,
                                dflash_proposed: 0,
                            });
                            if (st.sampling.stop_eos
                                && (first_tok == EOS_TOKEN_ID || first_tok == EOT_TOKEN_ID))
                                || st.generated >= st.sampling.max_new_tokens
                            {
                                let reason = if st.sampling.stop_eos
                                    && (first_tok == EOS_TOKEN_ID || first_tok == EOT_TOKEN_ID)
                                {
                                    "stop"
                                } else {
                                    "length"
                                };
                                let _ = st.tx.try_send(WorkerEvent::Done {
                                    finish_reason: reason,
                                    prompt_tokens: st.prompt_tokens.len(),
                                    completion_tokens: st.generated,
                                    dflash_accepted_total: 0,
                                    dflash_rounds_total: 0,
                                });
                                engine.reset_slot(st.slot);
                                free_slots.push(st.slot);
                            } else {
                                active.push(st);
                            }
                        }
                    } else {
                        in_progress.push(st);
                    }
                }
                Err(e) => {
                    let _ = st.tx.try_send(WorkerEvent::Error(e.to_string()));
                    engine.reset_slot(st.slot);
                    free_slots.push(st.slot);
                }
            }
        }

        if !active.is_empty() {
            let shared_gkv = if active.len() >= 2 && !snaps.is_empty() {
                32 * 1024 * 1024
            } else {
                0
            };
            let dir = plan_muse_l2_residency(
                &l2_cfg,
                active.len(),
                target_swa_b,
                draft_swa_b,
                shared_gkv,
            );
            let pin_mode = match dir {
                L2ResidencyDirective::PinTargetAndDraftSwa { .. } => 1,
                L2ResidencyDirective::PinSharedPrefixGlobalKv { .. } => 2,
                L2ResidencyDirective::Unpinned { .. } => 0,
            };
            engine.set_l2_pin_mode(active.len(), active[0].slot, pin_mode);
        }

        if !ran_decode_overlap && engine.enable_dflash2 && !active.is_empty() {
            let max_rem_active = active
                .iter()
                .map(|s| s.sampling.max_new_tokens.saturating_sub(s.generated))
                .max()
                .unwrap_or(0);
            let any_pending = active.iter().any(|s| !s.pending_df_sync.is_empty());
            if any_pending && max_rem_active > 32 {
                let mut s_sl = Vec::new();
                let mut s_tk = Vec::new();
                let mut s_po = Vec::new();
                for s in active.iter_mut() {
                    for (tk, po) in s.pending_df_sync.drain(..) {
                        s_sl.push(s.slot as i32);
                        s_tk.push(tk);
                        s_po.push(po);
                    }
                }
                if !s_sl.is_empty() {
                    let _ = engine.sync_df_ctx(&s_sl, &s_tk, &s_po);
                }
            }
        }
        let coalesce_burst_prefill = !ran_decode_overlap
            && !in_progress.is_empty()
            && !active.is_empty()
            && active.len() < 32
            && active.iter().all(|s| s.generated <= 1 && s.t_start.elapsed().as_millis() < 250)
            && in_progress
                .iter()
                .any(|s| s.prompt_tokens.len().saturating_sub(s.prefilled) <= PREFILL_INTERLEAVE_CHUNK);
        if !coalesce_burst_prefill && !ran_decode_overlap && active.len() == 1 {
            let rem_tokens = active[0]
                .sampling
                .max_new_tokens
                .saturating_sub(active[0].generated);
            if engine.enable_dflash2
                && rem_tokens >= 2
                && !active[0].loop_guard.has_active_boost()
            {
                let eff_samp = active[0].effective_sampling();
                let seen = active[0].seen_tail();
                let s = &mut active[0];
                let ctrl_k = if fixed_dflash_k {
                    start_dflash_k.min(15)
                } else {
                    s.dflash_ctrl.current_k()
                };
                let draft_k = ctrl_k
                    .min(rem_tokens - 1)
                    .min(ecu_max_df_k)
                    .min(DFLASH2_BLOCK_SIZE);
                let t_df_round = Instant::now();
                match engine.decode_dflash2_round(
                    s.slot,
                    s.last_tok,
                    s.pos,
                    draft_k,
                    &eff_samp,
                    &seen,
                ) {
                    Ok((toks, accepted)) => {
                        let round_ms = t_df_round.elapsed().as_secs_f64() * 1000.0;
                        s.dflash_rounds_total += 1;
                        s.dflash_accepted_total += accepted as u64;
                        dflash_rnd_added += 1;
                        dflash_acc_added += accepted as u64;
                        let mut finished_reason: Option<&'static str> = None;
                        for (i, &t) in toks.iter().enumerate() {
                            s.last_tok = t;
                            s.pos += 1;
                            s.generated += 1;
                            s.generated_tokens.push(t);
                            comp_added += 1;
                            if s.allow_cache
                                && cache_mode != PrefixCacheMode::Off
                                && max_host_snaps > 0
                                && should_snapshot_decode_boundary(s.pos, s.prompt_tokens.len())
                            {
                                let fence_ok = match (s.run_id.as_deref(), s.admitted_gen) {
                                    (Some(rid), Some(g)) => {
                                        fence.can_commit(RunKey::new(&s.tenant_id, rid), g)
                                    }
                                    _ => true,
                                };
                                if fence_ok {
                                    let dec_n = s.pos - s.prompt_tokens.len();
                                    let already = s
                                        .prefix_hasher
                                        .hashed_tokens()
                                        .saturating_sub(s.prompt_tokens.len());
                                    if dec_n > already {
                                        s.prefix_hasher.advance(&s.generated_tokens[already..dec_n]);
                                    }
                                    let vis_d = s.vision_digest;
                                    if let Some(h) = s.prefix_hasher.last_aligned_hash() {
                                        let mut full = Vec::with_capacity(s.pos);
                                        full.extend_from_slice(&s.prompt_tokens);
                                        full.extend_from_slice(&s.generated_tokens[..dec_n]);
                                        let sid = engine.snapshot_slot(s.slot, s.pos);
                                        if sid >= 0 {
                                            clock += 1;
                                            insert_snap_lru(
                                                &engine,
                                                &mut snaps,
                                                max_host_snaps,
                                                h,
                                                SnapMeta {
                                                    snap_id: sid,
                                                    tenant_id: s.tenant_id.clone(),
                                                    run_id: s.run_id.clone(),
                                                    prefix_len: s.pos,
                                                    prefix_tokens: full,
                                                    vision_digest: vis_d,
                                                    is_pinned: false,
                                                    last_used: clock,
                                                },
                                            );
                                        }
                                    }
                                }
                            }
                            let _ = s.tx.try_send(WorkerEvent::Token {
                                token_id: t,
                                dflash_accepted: if i == 0 { accepted } else { 0 },
                                dflash_proposed: if i == 0 { draft_k } else { 0 },
                            });
                            if s.sampling.stop_eos && (t == EOS_TOKEN_ID || t == EOT_TOKEN_ID) {
                                finished_reason = Some("stop");
                                break;
                            }
                            if s.generated >= s.sampling.max_new_tokens {
                                finished_reason = Some("length");
                                break;
                            }
                            match s.loop_guard.push(t) {
                                LoopGuardAction::HardStop => {
                                    loop_stops_added += 1;
                                    finished_reason = Some("stop");
                                    break;
                                }
                                LoopGuardAction::SoftBreak => {
                                    loop_breaks_added += 1;
                                }
                                LoopGuardAction::Continue => {}
                            }
                        }
                        if !fixed_dflash_k && draft_k == ctrl_k {
                            s.dflash_ctrl.observe_round(draft_k, accepted, round_ms, &toks);
                            if gov_log {
                                gov_rounds_seen += 1;
                                if gov_rounds_seen.is_multiple_of(16) {
                                    eprintln!(
                                        "MG5090_GOV c=1 used={} acc={} ms={:.2} next={}",
                                        draft_k,
                                        accepted,
                                        round_ms,
                                        s.dflash_ctrl.current_k()
                                    );
                                }
                            }
                        }
                        if let Some(reason) = finished_reason {
                            let f = active.remove(0);
                            let _ = f.tx.try_send(WorkerEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: f.prompt_tokens.len(),
                                completion_tokens: f.generated,
                                dflash_accepted_total: f.dflash_accepted_total,
                                dflash_rounds_total: f.dflash_rounds_total,
                            });
                            engine.reset_slot(f.slot);
                            free_slots.push(f.slot);
                        }
                    }
                    Err(e) => {
                        let f = active.remove(0);
                        let _ = f.tx.try_send(WorkerEvent::Error(e.to_string()));
                        engine.reset_slot(f.slot);
                        free_slots.push(f.slot);
                    }
                }
            } else {
                let eff_samp = active[0].effective_sampling();
                let seen = active[0].seen_tail();
                let s = &mut active[0];
                let in_slot = s.slot as i32;
                let in_tok = s.last_tok;
                let in_pos = s.pos as i32;
                match engine.decode_step(s.slot, s.last_tok, s.pos, false, &eff_samp, &seen) {
                    Ok(tok) => {
                        s.last_tok = tok;
                        s.pos += 1;
                        s.generated += 1;
                        s.generated_tokens.push(tok);
                        comp_added += 1;
                        let _ = s.tx.try_send(WorkerEvent::Token {
                            token_id: tok,
                            dflash_accepted: 0,
                            dflash_proposed: 0,
                        });
                        let reason = if s.sampling.stop_eos
                            && (tok == EOS_TOKEN_ID || tok == EOT_TOKEN_ID)
                        {
                            Some("stop")
                        } else if s.generated >= s.sampling.max_new_tokens {
                            Some("length")
                        } else {
                            match s.loop_guard.push(tok) {
                                LoopGuardAction::HardStop => {
                                    loop_stops_added += 1;
                                    Some("stop")
                                }
                                LoopGuardAction::SoftBreak => {
                                    loop_breaks_added += 1;
                                    None
                                }
                                LoopGuardAction::Continue => None,
                            }
                        };
                        if let Some(r) = reason {
                            let f = active.remove(0);
                            let _ = f.tx.try_send(WorkerEvent::Done {
                                finish_reason: r,
                                prompt_tokens: f.prompt_tokens.len(),
                                completion_tokens: f.generated,
                                dflash_accepted_total: f.dflash_accepted_total,
                                dflash_rounds_total: f.dflash_rounds_total,
                            });
                            engine.reset_slot(f.slot);
                            free_slots.push(f.slot);
                        } else if engine.enable_dflash2 {
                            let _ = engine.sync_df_ctx(&[in_slot], &[in_tok], &[in_pos]);
                        }
                    }
                    Err(e) => {
                        let f = active.remove(0);
                        let _ = f.tx.try_send(WorkerEvent::Error(e.to_string()));
                        engine.reset_slot(f.slot);
                        free_slots.push(f.slot);
                    }
                }
            }
        } else if !coalesce_burst_prefill && !ran_decode_overlap && active.len() >= 2 {
            let slots: Vec<i32> = active.iter().map(|s| s.slot as i32).collect();
            let in_toks: Vec<u32> = active.iter().map(|s| s.last_tok).collect();
            let positions: Vec<i32> = active.iter().map(|s| s.pos as i32).collect();
            let eff_samps: Vec<SamplingParams> =
                active.iter().map(|s| s.effective_sampling()).collect();
            let temps: Vec<f32> = eff_samps
                .iter()
                .map(|sp| sp.effective_temperature())
                .collect();
            let top_ps: Vec<f32> = eff_samps.iter().map(|sp| sp.top_p).collect();
            let top_ks: Vec<i32> = eff_samps.iter().map(|sp| sp.top_k as i32).collect();
            let min_ps: Vec<f32> = eff_samps.iter().map(|sp| sp.min_p).collect();
            let rep_pens: Vec<f32> = eff_samps.iter().map(|sp| sp.repetition_penalty).collect();
            let freq_pens: Vec<f32> = eff_samps.iter().map(|sp| sp.frequency_penalty).collect();
            let pres_pens: Vec<f32> = eff_samps.iter().map(|sp| sp.presence_penalty).collect();
            let seeds: Vec<u64> = active
                .iter()
                .map(|s| s.sampling.seed.wrapping_add(s.pos as u64))
                .collect();
            let any_pen = eff_samps.iter().any(|sp| sp.has_penalties());
            let seen_stride = if any_pen { MAX_BATCH_SEEN_TOKENS } else { 0usize };
            let mut seen_toks_flat = if any_pen {
                vec![0u32; active.len() * seen_stride]
            } else {
                Vec::new()
            };
            let mut n_seen_arr = vec![0i32; active.len()];
            if any_pen {
                for (i, s) in active.iter().enumerate() {
                    let tail = s.seen_tail_for_batch();
                    let n = tail.len().min(seen_stride);
                    seen_toks_flat[i * seen_stride..i * seen_stride + n]
                        .copy_from_slice(&tail[tail.len() - n..]);
                    n_seen_arr[i] = n as i32;
                }
            }
            let max_rem = active
                .iter()
                .map(|s| s.sampling.max_new_tokens.saturating_sub(s.generated))
                .max()
                .unwrap_or(0);
            let split_bdf_groups: Vec<std::ops::Range<usize>> = if bdf_split_32
                && engine.enable_dflash2
                && bdf_enabled
                && max_rem >= 2
                && active.len() > 16
                && active.len() <= 32
            {
                vec![0..16, 16..active.len()]
            } else {
                Vec::new()
            };
            let mut bdf_k = if engine.enable_dflash2 && bdf_enabled && max_rem >= 2 {
                if !split_bdf_groups.is_empty() {
                    3
                } else if bdf_adapt {
                    bdf_ctrl.k_for_slots(active.len(), bdf_max_b)
                } else {
                    batched_dflash_k_for_slots(active.len(), bdf_max_b)
                }
            } else {
                0
            };
            if bdf_k > 0
                && let Some(ov) = bdf_k_override
                && active.len() * (ov + 1) <= 64
            {
                bdf_k = ov;
            }
            if bdf_k > 0 {
                let min_ctx_room = active
                    .iter()
                    .map(|s| engine.max_seq_len.saturating_sub(s.pos + 1))
                    .min()
                    .unwrap_or(0);
                let clamped = bdf_k.min(max_rem - 1).min(min_ctx_room);
                bdf_k = if clamped < bdf_k {
                    snap_tc_bdf_k(clamped)
                } else {
                    bdf_k
                };
            }
            if bdf_k >= 1 {
                let raw_bdf_k = bdf_k;
                let groups: Vec<std::ops::Range<usize>> = if split_bdf_groups.is_empty() {
                    std::iter::once(0..active.len()).collect()
                } else {
                    split_bdf_groups
                };
                let mut done_indices = Vec::new();
                let mut err_msg: Option<String> = None;
                for g in groups {
                    let t_bdf_round = Instant::now();
                    let flat_start = g.start * seen_stride;
                    let flat_end = g.end * seen_stride;
                    let g_len = g.end - g.start;
                    match engine.decode_dflash2_batch_round(
                        &slots[g.clone()],
                        &in_toks[g.clone()],
                        &positions[g.clone()],
                        bdf_k,
                        &temps[g.clone()],
                        &top_ps[g.clone()],
                        &top_ks[g.clone()],
                        &min_ps[g.clone()],
                        &seeds[g.clone()],
                        &rep_pens[g.clone()],
                        &freq_pens[g.clone()],
                        &pres_pens[g.clone()],
                        &seen_toks_flat[flat_start..flat_end],
                        &n_seen_arr[g.clone()],
                        seen_stride,
                    ) {
                        Ok((tok_vecs, acc_vec)) => {
                            let round_ms = t_bdf_round.elapsed().as_secs_f64() * 1000.0;
                            if bdf_adapt && bdf_k_override.is_none() && g_len <= 16 && !acc_vec.is_empty() && active.len() <= 16 {
                                let total_committed: usize =
                                    acc_vec.iter().map(|&a| a.min(bdf_k) + 1).sum();
                                bdf_ctrl.observe_batch_round(
                                    active.len(),
                                    raw_bdf_k,
                                    total_committed,
                                    round_ms,
                                );
                                if gov_log {
                                    gov_rounds_seen += 1;
                                    if gov_rounds_seen.is_multiple_of(16) {
                                        eprintln!(
                                            "MG5090_GOV c={} used={} comm={} ms={:.2} next={}",
                                            active.len(),
                                            bdf_k,
                                            total_committed,
                                            round_ms,
                                            bdf_ctrl.k_for_slots(active.len(), bdf_max_b)
                                        );
                                    }
                                }
                            }
                            for (local_i, ((toks, &acc), s)) in tok_vecs
                                .iter()
                                .zip(acc_vec.iter())
                                .zip(active[g.clone()].iter_mut())
                                .enumerate()
                            {
                                let i = g.start + local_i;
                                s.dflash_rounds_total += 1;
                                s.dflash_accepted_total += acc as u64;
                                dflash_rnd_added += 1;
                                dflash_acc_added += acc as u64;
                                let mut fin_reason: Option<&'static str> = None;
                                for (ti, &tok) in toks.iter().enumerate() {
                                    s.last_tok = tok;
                                    s.pos += 1;
                                    s.generated += 1;
                                    s.generated_tokens.push(tok);
                                    comp_added += 1;
                                    if s.allow_cache
                                        && cache_mode != PrefixCacheMode::Off
                                        && max_host_snaps > 0
                                        && should_snapshot_decode_boundary(s.pos, s.prompt_tokens.len())
                                    {
                                        let fence_ok = match (s.run_id.as_deref(), s.admitted_gen) {
                                            (Some(rid), Some(g)) => {
                                                fence.can_commit(RunKey::new(&s.tenant_id, rid), g)
                                            }
                                            _ => true,
                                        };
                                        if fence_ok {
                                            let dec_n = s.pos - s.prompt_tokens.len();
                                            let already = s
                                                .prefix_hasher
                                                .hashed_tokens()
                                                .saturating_sub(s.prompt_tokens.len());
                                            if dec_n > already {
                                                s.prefix_hasher
                                                    .advance(&s.generated_tokens[already..dec_n]);
                                            }
                                            let vis_d = s.vision_digest;
                                            if let Some(h) = s.prefix_hasher.last_aligned_hash() {
                                                let mut full = Vec::with_capacity(s.pos);
                                                full.extend_from_slice(&s.prompt_tokens);
                                                full.extend_from_slice(&s.generated_tokens[..dec_n]);
                                                let sid = engine.snapshot_slot(s.slot, s.pos);
                                                if sid >= 0 {
                                                    clock += 1;
                                                    insert_snap_lru(
                                                        &engine,
                                                        &mut snaps,
                                                        max_host_snaps,
                                                        h,
                                                        SnapMeta {
                                                            snap_id: sid,
                                                            tenant_id: s.tenant_id.clone(),
                                                            run_id: s.run_id.clone(),
                                                            prefix_len: s.pos,
                                                            prefix_tokens: full,
                                                            vision_digest: vis_d,
                                                            is_pinned: false,
                                                            last_used: clock,
                                                        },
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    let _ = s.tx.try_send(WorkerEvent::Token {
                                        token_id: tok,
                                        dflash_accepted: if ti == 0 { acc } else { 0 },
                                        dflash_proposed: if ti == 0 { bdf_k } else { 0 },
                                    });
                                    if s.sampling.stop_eos && (tok == EOS_TOKEN_ID || tok == EOT_TOKEN_ID)
                                    {
                                        fin_reason = Some("stop");
                                        break;
                                    }
                                    if s.generated >= s.sampling.max_new_tokens {
                                        fin_reason = Some("length");
                                        break;
                                    }
                                    match s.loop_guard.push(tok) {
                                        LoopGuardAction::HardStop => {
                                            loop_stops_added += 1;
                                            fin_reason = Some("stop");
                                            break;
                                        }
                                        LoopGuardAction::SoftBreak => {
                                            loop_breaks_added += 1;
                                        }
                                        LoopGuardAction::Continue => {}
                                    }
                                }
                                if let Some(reason) = fin_reason {
                                    done_indices.push((i, reason));
                                }
                            }
                        }
                        Err(e) => {
                            err_msg = Some(e.to_string());
                            break;
                        }
                    }
                }
                if let Some(msg) = err_msg {
                    for f in active.drain(..) {
                        let _ = f.tx.try_send(WorkerEvent::Error(msg.clone()));
                        engine.reset_slot(f.slot);
                        free_slots.push(f.slot);
                    }
                } else {
                    done_indices.sort_unstable_by_key(|&(i, _)| i);
                    for (i, reason) in done_indices.into_iter().rev() {
                        let f = active.remove(i);
                        let _ = f.tx.try_send(WorkerEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: f.prompt_tokens.len(),
                            completion_tokens: f.generated,
                            dflash_accepted_total: f.dflash_accepted_total,
                            dflash_rounds_total: f.dflash_rounds_total,
                        });
                        engine.reset_slot(f.slot);
                        free_slots.push(f.slot);
                    }
                }
            } else {
                match engine.decode_batch_step(
                    &slots,
                    &in_toks,
                    &positions,
                    false,
                    &temps,
                    &top_ps,
                    &top_ks,
                    &min_ps,
                    &seeds,
                ) {
                    Ok(out_toks) => {
                        let mut done_indices = Vec::new();
                        for (i, (&tok, s)) in out_toks.iter().zip(active.iter_mut()).enumerate() {
                            s.last_tok = tok;
                            s.pos += 1;
                            s.generated += 1;
                            s.generated_tokens.push(tok);
                            comp_added += 1;
                            let _ = s.tx.try_send(WorkerEvent::Token {
                                token_id: tok,
                                dflash_accepted: 0,
                                dflash_proposed: 0,
                            });
                            if (s.sampling.stop_eos && (tok == EOS_TOKEN_ID || tok == EOT_TOKEN_ID))
                                || s.generated >= s.sampling.max_new_tokens
                            {
                                let reason = if s.sampling.stop_eos
                                    && (tok == EOS_TOKEN_ID || tok == EOT_TOKEN_ID)
                                {
                                    "stop"
                                } else {
                                    "length"
                                };
                                done_indices.push((i, reason));
                            } else {
                                match s.loop_guard.push(tok) {
                                    LoopGuardAction::HardStop => {
                                        loop_stops_added += 1;
                                        done_indices.push((i, "stop"));
                                    }
                                    LoopGuardAction::SoftBreak => {
                                        loop_breaks_added += 1;
                                    }
                                    LoopGuardAction::Continue => {}
                                }
                            }
                        }
                        for (i, reason) in done_indices.into_iter().rev() {
                            let f = active.remove(i);
                            let _ = f.tx.try_send(WorkerEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: f.prompt_tokens.len(),
                                completion_tokens: f.generated,
                                dflash_accepted_total: f.dflash_accepted_total,
                                dflash_rounds_total: f.dflash_rounds_total,
                            });
                            engine.reset_slot(f.slot);
                            free_slots.push(f.slot);
                        }
                    }
                    Err(e) => {
                        for f in active.drain(..) {
                            let _ = f.tx.try_send(WorkerEvent::Error(e.to_string()));
                            engine.reset_slot(f.slot);
                            free_slots.push(f.slot);
                        }
                    }
                }
            }
        }

        if last_ecu_check.elapsed().as_secs() >= 1 {
            last_ecu_check = Instant::now();
            let d = ecu.evaluate(
                ecu_temp.load(Ordering::Relaxed) as u16,
                (ecu_pwr_mw.load(Ordering::Relaxed) as f64) / 1000.0,
                (ecu_lim_mw.load(Ordering::Relaxed) as f64) / 1000.0,
                DFLASH2_BLOCK_SIZE,
            );
            ecu_max_df_k = d.max_dflash_block;
            last_ecu_regime = format!("{:?}", d.regime);
        }
        let (df_g_hits, df_g_misses, bdf_fb) = engine.engine_stats();
        if let Ok(mut g) = stats.lock() {
            g.active_slots = active.len();
            g.pending_gen = pending_gen.len();
            g.pending_warm = pending_warm.len();
            g.total_prompt_tokens += prompt_added;
            g.total_completion_tokens += comp_added;
            g.total_cancelled += cancelled_count;
            g.loop_breaks += loop_breaks_added;
            g.loop_stops += loop_stops_added;
            g.dflash_accepted_tokens += dflash_acc_added;
            g.dflash_rounds += dflash_rnd_added;
            g.sm_profile = GreenCtxSchedulerBank::profile_index(green_bank.active_profile);
            g.last_ttft_ms = last_ttft_ms;
            g.cached_snapshots = snaps.len();
            g.df_graph_hits = df_g_hits;
            g.df_graph_misses = df_g_misses;
            g.bdf_fallbacks = bdf_fb;
            g.ecu_regime.clone_from(&last_ecu_regime);
        }
    }
}
