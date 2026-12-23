
use qwen4_core::{HardwareProfile, KvCacheDType};
use qwen4_weights::EngramCachePolicy;

#[cfg(any(feature = "cuda", test))]
use crate::qwen4_sampler::SamplingParams;
use crate::qwen4_sampler::TokenDistribution;
use crate::tool_routing::JsonSchemaLookahead;
use super::config_and_types::*;
use super::scheduler::*;
use super::prefix_and_caches::*;

pub(in crate::gpu_engine) const ENGRAM_RETAIN_MIN_HOST_RAM_BYTES: u64 = 64 * 1024 * 1024 * 1024;

#[inline]
pub fn should_prefetch_engram_tokens_on_fs(policy: EngramCachePolicy, on_network_fs: bool) -> bool {
    on_network_fs || policy != EngramCachePolicy::RetainInHostRam
}

#[inline]
pub fn should_parallelize_engram_lookups(on_network_fs: bool, b: usize) -> bool {
    on_network_fs && b >= 2
}

pub fn engram_lookup_io(
    policy: EngramCachePolicy,
    on_network_fs: bool,
    engram_warm_done: bool,
    b: usize,
) -> (bool, bool) {
    let network = need_network_engram_io(on_network_fs, engram_warm_done);
    (
        should_prefetch_engram_tokens_on_fs(policy, network),
        should_parallelize_engram_lookups(network, b),
    )
}

pub const ENGRAM_SSD_ONLY_MAX_RAM_BYTES: u64 = 32 * 1024 * 1024 * 1024;

pub const ENGRAM_RETAIN_MIN_UMA_RAM_BYTES: u64 = 96 * 1024 * 1024 * 1024;

pub fn effective_host_ram_for_engram(
    host_ram_bytes: Option<u64>,
    cgroup_avail_bytes: Option<u64>,
) -> Option<u64> {
    match (host_ram_bytes, cgroup_avail_bytes) {
        (Some(h), Some(c)) => Some(h.min(c)),
        (Some(h), None) => Some(h),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

pub fn resolve_engram_cache_policy(
    profile: &HardwareProfile,
    host_ram_bytes: Option<u64>,
) -> EngramCachePolicy {
    if host_ram_bytes.is_some_and(|b| b < ENGRAM_SSD_ONLY_MAX_RAM_BYTES) {
        return EngramCachePolicy::TrimHostRss;
    }
    let discrete_retain = !profile.trim_engram_page_cache
        && host_ram_bytes.is_none_or(|b| b >= ENGRAM_RETAIN_MIN_HOST_RAM_BYTES);
    let uma_retain = profile.unified_memory
        && host_ram_bytes.is_some_and(|b| b >= ENGRAM_RETAIN_MIN_UMA_RAM_BYTES);
    if discrete_retain || uma_retain {
        EngramCachePolicy::RetainInHostRam
    } else {
        EngramCachePolicy::TrimHostRss
    }
}

pub fn should_use_gpu_ats_engram(
    uses_host_page_tables: bool,
    engram_warm_done: bool,
    policy: EngramCachePolicy,
    host_ram_bytes: Option<u64>,
) -> bool {
    uses_host_page_tables
        && engram_warm_done
        && policy == EngramCachePolicy::RetainInHostRam
        && host_ram_bytes.is_some_and(|b| b >= ENGRAM_RETAIN_MIN_UMA_RAM_BYTES)
}

pub fn gpu_ats_engram_enabled_from_env(env: Option<&str>) -> bool {
    parse_default_off_env(env)
}

#[inline]
pub fn should_use_v34_dflash2_fp8_gemm(b: usize, has_kernel: bool) -> bool {
    has_kernel && b >= 128
}

#[inline]
pub fn snapshot_requires_mtp_kv(
    mtp_enabled: bool,
    has_dflash2: bool,
    dflash2_sync_mtp: bool,
) -> bool {
    should_run_mtp_prefill_chunk(mtp_enabled, has_dflash2, dflash2_sync_mtp)
}

pub fn merge_json_lookahead_drafts<F>(
    lookahead: Option<&JsonSchemaLookahead>,
    generated_prefix: &str,
    max_tokens: usize,
    encode: F,
    fallback_toks: &[i32],
    fallback_dists: &[TokenDistribution],
) -> (Vec<i32>, Vec<TokenDistribution>)
where
    F: FnOnce(&str) -> Vec<i32>,
{
    if let Some(planner) = lookahead
        && max_tokens > 0
    {
        let proposed = planner.propose_next_tokens(generated_prefix, max_tokens, encode);
        if !proposed.is_empty() {
            let dists = proposed
                .iter()
                .map(|&tok| TokenDistribution {
                    entries: vec![(tok, 1.0)],
                })
                .collect();
            return (proposed, dists);
        }
    }
    (fallback_toks.to_vec(), fallback_dists.to_vec())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramExtension {
    pub tokens: Vec<i32>,
    pub max_order: usize,
}

pub fn extend_drafts_with_prompt_ngram_with_order(
    history: &[i32],
    cur_tok: i32,
    existing_drafts: &[i32],
    max_total_drafts: usize,
) -> NgramExtension {
    let cap = max_total_drafts.min(MAX_VERIFY_DRAFTS);
    if existing_drafts.len() >= cap || history.len() < 3 {
        return NgramExtension {
            tokens: existing_drafts.to_vec(),
            max_order: 0,
        };
    }
    let n = history.len();
    let mut out = existing_drafts.to_vec();
    let need = cap - out.len();

    let total_virtual = n + 1 + existing_drafts.len();
    let tail_len = total_virtual.min(4);
    let mut tail = [0i32; 4];
    for (dst_idx, slot) in tail.iter_mut().take(tail_len).enumerate() {
        let virt_idx = total_virtual - tail_len + dst_idx;
        *slot = if virt_idx < n {
            history[virt_idx]
        } else if virt_idx == n {
            cur_tok
        } else {
            existing_drafts[virt_idx - n - 1]
        };
    }

    for order in [4usize, 3, 2] {
        if tail_len < order || n <= order {
            continue;
        }
        let needle = &tail[tail_len - order..tail_len];
        for idx in (0..=n - order - 1).rev() {
            if &history[idx..idx + order] == needle {
                let cont_start = idx + order;
                let cont_end = (cont_start + need).min(n);
                out.extend_from_slice(&history[cont_start..cont_end]);
                return NgramExtension {
                    tokens: out,
                    max_order: order,
                };
            }
        }
    }
    NgramExtension {
        tokens: out,
        max_order: 0,
    }
}

pub fn extend_drafts_with_prompt_ngram(
    history: &[i32],
    cur_tok: i32,
    existing_drafts: &[i32],
    max_total_drafts: usize,
) -> Vec<i32> {
    extend_drafts_with_prompt_ngram_with_order(history, cur_tok, existing_drafts, max_total_drafts)
        .tokens
}

pub fn extend_drafts_with_post_mtp_lookahead<D, E>(
    lookahead: Option<&JsonSchemaLookahead>,
    generated_prefix: &str,
    drafts: &[i32],
    max_total_drafts: usize,
    decode_tokens: D,
    encode: E,
) -> Vec<i32>
where
    D: FnOnce(&[i32]) -> String,
    E: FnOnce(&str) -> Vec<i32>,
{
    let cap = max_total_drafts.min(MAX_VERIFY_DRAFTS);
    if drafts.len() >= cap || drafts.is_empty() {
        return drafts[..drafts.len().min(cap)].to_vec();
    }
    let Some(planner) = lookahead else {
        return drafts.to_vec();
    };
    let candidate_suffix = decode_tokens(drafts);
    if candidate_suffix.is_empty() {
        return drafts.to_vec();
    }
    let Some(lit) = planner.next_literal_for_candidate(generated_prefix, &candidate_suffix) else {
        return drafts.to_vec();
    };
    let extra = encode(&lit);
    if extra.is_empty() {
        return drafts.to_vec();
    }
    let mut out = drafts.to_vec();
    let rem = cap - out.len();
    out.extend_from_slice(&extra[..extra.len().min(rem)]);
    out
}

pub const DEFAULT_V12_MTP_STEPS: usize = 3;

pub fn should_load_dflash2_spec(
    has_dir: bool,
    disabled: bool,
    v15_suite: bool,
    lm_head_topk: bool,
) -> bool {
    has_dir && !disabled && v15_suite && lm_head_topk
}

pub fn parse_mtp_steps_env(raw: Option<&str>) -> usize {
    match raw.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(0) => 0,
        Some(v) => v.clamp(1, 4),
        None => DEFAULT_V12_MTP_STEPS,
    }
}

#[cfg(any(feature = "cuda", test))]
pub fn initial_adaptive_mtp_steps(base_steps: usize) -> usize {
    base_steps.clamp(1, 4).min(3)
}

#[cfg(any(feature = "cuda", test))]
pub fn next_adaptive_mtp_steps(
    base_steps: usize,
    cur_steps: usize,
    last_emitted: usize,
    last_verify_b: usize,
    had_mtp_drafts: bool,
) -> usize {
    let base = base_steps.clamp(1, 4);
    if base <= 1 {
        return 1;
    }
    let floor = base.min(2);
    let cur = cur_steps.clamp(floor, base);
    if !had_mtp_drafts {
        cur
    } else if last_emitted == last_verify_b && last_verify_b >= 2 {
        (cur + 1).min(base)
    } else if last_emitted <= 1 {
        cur.saturating_sub(1).max(floor)
    } else {
        cur
    }
}

pub(in crate::gpu_engine) const MAX_PROSE_VERIFY_DRAFTS: usize = 4;

pub fn parse_max_prose_drafts_env(raw: Option<&str>) -> usize {
    match raw.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(v) => v.clamp(1, MAX_VERIFY_DRAFTS),
        None => MAX_PROSE_VERIFY_DRAFTS,
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn effective_speculative_draft_cap_with_prose_limit(
    has_json_schema_literal: bool,
    has_high_confidence_suffix: bool,
    max_budget: usize,
    max_prose_drafts: usize,
) -> usize {
    let cap = if has_json_schema_literal || has_high_confidence_suffix {
        MAX_VERIFY_DRAFTS
    } else {
        max_prose_drafts.clamp(1, MAX_VERIFY_DRAFTS)
    };
    max_budget.min(cap)
}

#[cfg(test)]
pub(in crate::gpu_engine) fn effective_speculative_draft_cap(
    has_json_schema_literal: bool,
    has_high_confidence_suffix: bool,
    max_budget: usize,
) -> usize {
    effective_speculative_draft_cap_with_prose_limit(
        has_json_schema_literal,
        has_high_confidence_suffix,
        max_budget,
        MAX_PROSE_VERIFY_DRAFTS,
    )
}

#[cfg(test)]
#[inline]
pub(in crate::gpu_engine) fn should_accept_ngram_extension(max_order: usize) -> bool {
    max_order >= 3
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn should_skip_mtp_lm_head(
    zero_cost_draft_len: usize,
    has_pre_json: bool,
    ngram_max_order: usize,
    gpu_fast_verify: bool,
) -> bool {
    gpu_fast_verify && zero_cost_draft_len >= 3 && (has_pre_json || ngram_max_order >= 3)
}

pub const WIDE_L2_SHORTLIST_MAX_TOKENS: usize =
    crate::qwen4_tokenizer::QWEN4_WIDE_SHORTLIST_MAX_TOKENS;

pub fn resolve_shortlist_max_tokens(unified_memory: bool, l2_cache_bytes: usize) -> usize {
    if !unified_memory && l2_cache_bytes >= 64 * 1024 * 1024 {
        WIDE_L2_SHORTLIST_MAX_TOKENS
    } else {
        V10_SHORTLIST_MAX_TOKENS
    }
}

#[cfg(any(feature = "cuda", test))]
pub const MTP_SHORTLIST_MIN_PROMPT_RATIO: f32 = 0.75;
#[cfg(any(feature = "cuda", test))]
#[inline]
pub(in crate::gpu_engine) fn shortlist_prompt_in_domain(prompt_tokens: &[i32]) -> bool {
    crate::qwen4_tokenizer::qwen4_shortlist_domain(prompt_tokens)
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn should_use_mtp_shortlist(prompt_shortlist_ratio: f32, has_device_shortlist: bool) -> bool {
    has_device_shortlist
        && prompt_shortlist_ratio.is_finite()
        && prompt_shortlist_ratio >= MTP_SHORTLIST_MIN_PROMPT_RATIO
}

#[cfg(any(feature = "cuda", test))]
pub fn should_use_dflash2_tree_verify_hw(
    v15_dflash2_tree: bool,
    is_stoch: bool,
    unified_memory: bool,
) -> bool {
    v15_dflash2_tree && is_stoch && unified_memory
}

pub const MAX_CONCURRENT_SPEC_SLOTS: usize = qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
pub const CONCURRENT_SPEC_MIN_KV_PAGES: usize = 4096;
pub const CONCURRENT_SPEC_SAFETY_BYTES: usize = 1024 * 1024 * 1024;
pub const CONCURRENT_SPEC_LOGITS_ROWS: usize = 128;
pub const CONCURRENT_SPEC_LMHEAD_BLOCKS: usize = 16;
pub const CONCURRENT_SPEC_PINNED_READBACK_BYTES: usize = 8192;
pub const DFLASH2_CTX_SHORTLIST_CAP: usize = 1024;
pub const CONCURRENT_SPEC_PROMPT_SHORTLIST_TOKENS: usize = 256;
pub const CONCURRENT_SPEC_RING_BYTES: usize = 5 * 2 * 2048 * 2 * 128 * 2;
pub const CONCURRENT_SPEC_GDN_CONV_HIST_ROWS: usize = CONCURRENT_SPEC_MAX_K + 3;
pub const CONCURRENT_SPEC_PLE_CONV_HIST_ROWS: usize = CONCURRENT_SPEC_MAX_K + 9;
pub const CONCURRENT_SPEC_REPLAY_ROWS: usize = CONCURRENT_SPEC_MAX_K - 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConcurrentSpecLayout {
    pub spec_slots: usize,
    pub b_max: usize,
    pub rings: usize,
    pub slot_state_alt: usize,
    pub gdn_conv_hist: usize,
    pub gdn_replay_kv: usize,
    pub gdn_replay_gb: usize,
    pub ple_conv_hist: usize,
    pub head_done: usize,
    pub verify_taps: usize,
    pub blk_row: usize,
    pub blk_qkv: usize,
    pub blk_mlp_gu: usize,
    pub blk_mlp_mid: usize,
    pub proj_hidden: usize,
    pub splitkv_out: usize,
    pub splitkv_ml: usize,
    pub draft_topk: usize,
    pub multi_slot_logits: usize,
    pub lmhead_stage1: usize,
    pub control: usize,
}

pub(in crate::gpu_engine) const CONCURRENT_SPEC_BLK_ROW_BUFFERS: usize = 6;

impl ConcurrentSpecLayout {
    pub fn new(spec_slots: usize, vocab_size: usize) -> Self {
        Self::with_lmhead(spec_slots, vocab_size, false)
    }

    pub fn with_lmhead(spec_slots: usize, vocab_size: usize, fused_lmhead: bool) -> Self {
        Self::with_lmhead_and_max_rows(
            spec_slots,
            vocab_size,
            fused_lmhead,
            ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS,
        )
    }

    pub fn with_lmhead_and_max_rows(
        spec_slots: usize,
        vocab_size: usize,
        fused_lmhead: bool,
        max_verify_rows: usize,
    ) -> Self {
        let s = spec_slots.min(MAX_CONCURRENT_SPEC_SLOTS);
        let b = (s * CONCURRENT_SPEC_MAX_K)
            .min(max_verify_rows.max(ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS))
            .max(s * CONCURRENT_SPEC_K);
        let gdn = CONCURRENT_GDN_LAYERS;
        let control = s * 4 * 4
            + b * 4
            + s * CONCURRENT_SPEC_REPLAY_ROWS * 4
            + b * 4
            + s * 4
            + s * 4
            + 2 * s * 3 * 4
            + 2 * s * 4 * 4
            + 2 * gdn * s * 8
            + 2 * b * 4
            + 2 * b * 4
            + DFLASH2_CTX_SHORTLIST_CAP * 4
            + 4;
        Self {
            spec_slots: s,
            b_max: b,
            rings: s * CONCURRENT_SPEC_RING_BYTES,
            slot_state_alt: s * gdn * CONCURRENT_SSM_LAYER_BYTES,
            gdn_conv_hist: gdn * (b + s * (CONCURRENT_SPEC_GDN_CONV_HIST_ROWS - CONCURRENT_SPEC_MAX_K)) * 8192 * 4,
            gdn_replay_kv: gdn * s * CONCURRENT_SPEC_REPLAY_ROWS * 48 * 128 * 2,
            gdn_replay_gb: gdn * s * CONCURRENT_SPEC_REPLAY_ROWS * 64 * 4,
            ple_conv_hist: (b + s * (CONCURRENT_SPEC_PLE_CONV_HIST_ROWS - CONCURRENT_SPEC_MAX_K)) * 8192 * 4,
            head_done: s * 32 * 4,
            verify_taps: b * 5 * 2048 * 4,
            blk_row: b * 2048 * 2,
            blk_qkv: b * 2560 * 2,
            blk_mlp_gu: b * 12288 * 2,
            blk_mlp_mid: b * 6144 * 2,
            proj_hidden: b * 256 * 2,
            splitkv_out: b * 16 * 16 * 128 * 4,
            splitkv_ml: b * 16 * 16 * 4,
            draft_topk: b * 32 * 4,
            multi_slot_logits: if s == 0 || fused_lmhead {
                0
            } else {
                CONCURRENT_SPEC_LOGITS_ROWS * vocab_size * 4
            },
            lmhead_stage1: if b == 0 {
                0
            } else {
                b.max(384) * V29_LMHEAD_V_BLOCKS * 32 * 4
            },
            control: if s == 0 { 0 } else { control },
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.rings
            + self.slot_state_alt
            + self.gdn_conv_hist
            + self.gdn_replay_kv
            + self.gdn_replay_gb
            + self.ple_conv_hist
            + self.head_done
            + self.verify_taps
            + CONCURRENT_SPEC_BLK_ROW_BUFFERS * self.blk_row
            + self.blk_qkv
            + self.blk_mlp_gu
            + self.blk_mlp_mid
            + self.proj_hidden
            + self.splitkv_out
            + 2 * self.splitkv_ml
            + 4 * self.draft_topk
            + self.multi_slot_logits
            + 2 * self.lmhead_stage1
            + self.control
    }
}

pub fn concurrent_spec_pool_bytes(spec_slots: usize, vocab_size: usize) -> usize {
    ConcurrentSpecLayout::new(spec_slots, vocab_size).total_bytes()
}

pub fn concurrent_spec_pool_bytes_with(spec_slots: usize, vocab_size: usize, fused_lmhead: bool) -> usize {
    ConcurrentSpecLayout::with_lmhead(spec_slots, vocab_size, fused_lmhead).total_bytes()
}

pub fn concurrent_spec_pool_fits(
    free_vram_bytes: usize,
    kv_dtype: KvCacheDType,
    spec_slots: usize,
    vocab_size: usize,
    fused_lmhead: bool,
) -> bool {
    let page = concurrent_kv_page_bytes(kv_dtype);
    let pool = concurrent_spec_pool_bytes_with(spec_slots, vocab_size, fused_lmhead);
    spec_slots > 0
        && free_vram_bytes.saturating_sub(pool)
            >= CONCURRENT_SPEC_MIN_KV_PAGES * page + CONCURRENT_SPEC_SAFETY_BYTES
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConcurrentSpecPlan {
    pub spec_slots: usize,
    pub spec_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecLmHead {
    pub vocab_size: usize,
    pub fused: bool,
}

pub const DYNAMIC_SPEC_KV_PAGE_CAP: usize = HIGH_VRAM_TARGET_CONCURRENT_KV_PAGES;

impl DynamicShortlistAppendix {
    pub fn new(base_shortlist: &[i32]) -> Self {
        Self {
            base: base_shortlist.iter().copied().collect(),
            base_len: base_shortlist.len(),
            ..Self::default()
        }
    }

    pub fn base_len(&self) -> usize {
        self.base_len
    }

    pub fn active_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn tokens(&self) -> &[i32] {
        &self.table
    }

    pub fn take_dirty(&mut self) -> bool {
        std::mem::take(&mut self.dirty)
    }

    pub fn register_slot(&mut self, slot: usize, tokens: &[i32]) {
        let fresh = self.latest_unique(tokens, &[]);
        self.slots.insert(slot, fresh);
        self.rebuild();
    }

    pub fn add_tokens_for_slots<'t>(&mut self, updates: impl IntoIterator<Item = (usize, &'t [i32])>) {
        let mut changed = false;
        for (slot, tokens) in updates {
            let prev = self.slots.get(&slot).map(Vec::as_slice).unwrap_or_default();
            let merged = self.latest_unique(tokens, prev);
            if merged != prev {
                self.slots.insert(slot, merged);
                changed = true;
            }
        }
        if changed {
            self.rebuild();
        }
    }

    pub fn release_slot(&mut self, slot: usize) {
        if self.slots.remove(&slot).is_some() {
            self.rebuild();
            self.dirty = true;
        }
    }

    pub fn device_payload(&self) -> Vec<i32> {
        let mut out = vec![0; DFLASH2_CTX_SHORTLIST_CAP];
        out[..self.table.len()].copy_from_slice(&self.table);
        out
    }

    pub(in crate::gpu_engine) fn latest_unique(&self, newest: &[i32], older: &[i32]) -> Vec<i32> {
        let mut seen = std::collections::HashSet::new();
        newest
            .iter()
            .rev()
            .chain(older)
            .copied()
            .filter(|t| !self.base.contains(t) && seen.insert(*t))
            .take(DFLASH2_CTX_SHORTLIST_CAP)
            .collect()
    }

    pub(in crate::gpu_engine) fn rebuild(&mut self) {
        let mut seen = std::collections::HashSet::new();
        let mut table = Vec::new();
        let depth = self.slots.values().map(Vec::len).max().unwrap_or(0);
        'fill: for i in 0..depth {
            for toks in self.slots.values() {
                if let Some(&t) = toks.get(i)
                    && seen.insert(t)
                {
                    table.push(t);
                    if table.len() == DFLASH2_CTX_SHORTLIST_CAP {
                        break 'fill;
                    }
                }
            }
        }
        if table != self.table {
            self.table = table;
            self.dirty = true;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub enum SpecRowVeto {
    NoPool,
    BatchBounds,
    RowCap,
    RingCoverage,
    Sampling,
    SeqLimit,
    KvPages,
    LowAcceptance,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConcurrentSpecPartition {
    pub spec_indices: Vec<usize>,
    pub plain_vetoes: Vec<(usize, SpecRowVeto)>,
    pub has_active_json_spec: bool,
}

pub const SLOT_SPEC_COOLDOWN_TICKS: u32 = 32;
pub const SLOT_SPEC_COOLDOWN_TICKS_UMA: u32 = 48;
pub const UMA_OS_RESERVE_BYTES: usize = 8 * 1024 * 1024 * 1024;

pub fn uma_effective_free_vram_bytes(
    unified_memory: bool,
    cuda_free: usize,
    proc_mem_available: Option<usize>,
    cgroup_avail: Option<usize>,
) -> usize {
    if !unified_memory {
        return cuda_free;
    }
    let host_recovered = match proc_mem_available {
        Some(p) => cuda_free.max(p.saturating_sub(UMA_OS_RESERVE_BYTES)),
        None => cuda_free,
    };
    match cgroup_avail {
        Some(cg) => host_recovered.min(cg.saturating_sub(UMA_OS_RESERVE_BYTES)),
        None => host_recovered,
    }
}

#[cfg(feature = "cuda")]
pub(in crate::gpu_engine) fn read_proc_mem_available_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").ok()?;
        qwen4_weights::flat_image::parse_proc_meminfo_available_bytes(&content)
            .and_then(|v| usize::try_from(v).ok())
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(feature = "cuda")]
pub(in crate::gpu_engine) fn read_cgroup_v2_available_bytes() -> Option<usize> {
    crate::adaptive_ecu::read_own_cgroup_v2_available_bytes()
}

pub fn should_skip_plain_ring_ingest(_unified_memory: bool, all_slots_in_cooldown: bool) -> bool {
    all_slots_in_cooldown
}

pub fn should_skip_plain_ring_ingest_for_ecu(
    unified_memory: bool,
    active_c: usize,
    k: usize,
    all_slots_in_cooldown: bool,
    any_grammar: bool,
    timers: &crate::adaptive_ecu::OnlineStepTimers,
    model: &crate::adaptive_ecu::BlackwellCostModel,
) -> bool {
    if unified_memory {
        return should_skip_plain_ring_ingest(unified_memory, all_slots_in_cooldown);
    }
    if any_grammar {
        return false;
    }
    if active_c > 8 {
        return model.sm_count >= 180 && all_slots_in_cooldown;
    }
    if all_slots_in_cooldown {
        return true;
    }
    if model.sm_count >= 180 && (2..=8).contains(&active_c) {
        return true;
    }
    (2..=8).contains(&active_c)
        && ((timers.plain_ms_for(active_c) > 0.0
            && timers.online_breakeven_emit(active_c, k, model) > 2.25)
            || (timers.plain_ms_for(4) > 0.0
                && active_c <= 4
                && timers.online_breakeven_emit(4, k, model) > 2.25))
}

pub fn select_dflash2_draft_block_size(initial_target_k: usize, any_grammar: bool) -> usize {
    if initial_target_k <= 4 && !any_grammar {
        4
    } else {
        CONCURRENT_SPEC_K
    }
}

pub fn should_record_ecu_verify_round(
    use_cuda_graphs: bool,
    spec_graphs_env: bool,
    is_replay: bool,
    has_host_penalty: bool,
) -> bool {
    if has_host_penalty {
        return false;
    }
    if use_cuda_graphs && spec_graphs_env {
        is_replay
    } else {
        true
    }
}
pub const SLOT_SPEC_WARMUP_ROUNDS: u32 = 3;
pub const DFLASH2_HOST_RING_SNAPSHOTS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlotSpecTracker {
    pub ema_emit: f32,
    pub rounds: u32,
    pub cooldown: u32,
    pub last_was_spec: bool,
    pub probe_pending: bool,
    pub plain_ticks_unprobed: u32,
}

impl Default for SlotSpecTracker {
    fn default() -> Self {
        Self {
            ema_emit: 4.0,
            rounds: 0,
            cooldown: 0,
            last_was_spec: false,
            probe_pending: false,
            plain_ticks_unprobed: 0,
        }
    }
}

impl SlotSpecTracker {
    pub fn breakeven_emit(active_slots: usize) -> f32 {
        Self::breakeven_emit_for_hardware(active_slots, false)
    }

    pub fn breakeven_emit_for_hardware(active_slots: usize, unified_memory: bool) -> f32 {
        if unified_memory {
            if active_slots >= 16 {
                3.5
            } else if active_slots >= 8 {
                3.4
            } else {
                3.2
            }
        } else if active_slots >= 16 {
            2.0
        } else {
            3.2
        }
    }

    pub fn allow_spec(&self, _active_slots: usize) -> bool {
        self.cooldown == 0
    }

    pub fn record_spec_round(&mut self, emitted: usize) {
        self.record_spec_round_for_hw(emitted, 16, false);
    }

    pub fn record_spec_round_for_c(&mut self, emitted: usize, active_slots: usize) {
        self.record_spec_round_for_hw(emitted, active_slots, false);
    }

    pub fn record_spec_round_for_hw(
        &mut self,
        emitted: usize,
        active_slots: usize,
        unified_memory: bool,
    ) {
        let breakeven = Self::breakeven_emit_for_hardware(active_slots, unified_memory);
        self.record_spec_round_exiting_below(emitted, active_slots, breakeven, breakeven, unified_memory);
    }

    pub fn record_spec_round_with_breakeven(
        &mut self,
        emitted: usize,
        active_slots: usize,
        breakeven: f32,
        unified_memory: bool,
    ) {
        let stay = breakeven * (1.0 - crate::adaptive_ecu::SPEC_SCHMITT_HYSTERESIS);
        self.record_spec_round_exiting_below(emitted, active_slots, breakeven, stay, unified_memory);
    }

    pub(in crate::gpu_engine) fn record_spec_round_exiting_below(
        &mut self,
        emitted: usize,
        active_slots: usize,
        breakeven: f32,
        exit_below: f32,
        unified_memory: bool,
    ) {
        let e = emitted.max(1) as f32;
        let was_probe = self.probe_pending;
        self.probe_pending = false;
        self.plain_ticks_unprobed = 0;
        self.last_was_spec = true;
        if self.rounds == 0 || (was_probe && e >= breakeven) {
            self.ema_emit = e;
        } else {
            self.ema_emit = 0.75 * self.ema_emit + 0.25 * e;
        }
        let prev_rounds = self.rounds;
        self.rounds = self.rounds.saturating_add(1);
        let warmup = if unified_memory && active_slots >= 8 {
            2
        } else {
            SLOT_SPEC_WARMUP_ROUNDS
        };
        let failed_probe = was_probe && prev_rounds > 0 && e < breakeven;
        if failed_probe || (self.rounds >= warmup && self.ema_emit < exit_below && e < breakeven) {
            self.cooldown = if unified_memory {
                SLOT_SPEC_COOLDOWN_TICKS_UMA
            } else {
                SLOT_SPEC_COOLDOWN_TICKS
            };
        } else {
            self.cooldown = 0;
        }
    }

    pub fn record_plain_tick(&mut self) {
        self.record_plain_tick_for_hw(false);
    }

    pub fn record_plain_tick_for_hw(&mut self, unified_memory: bool) {
        self.last_was_spec = false;
        let cooldown_ticks = if unified_memory {
            SLOT_SPEC_COOLDOWN_TICKS_UMA
        } else {
            SLOT_SPEC_COOLDOWN_TICKS
        };
        if self.cooldown > 0 {
            self.cooldown -= 1;
            if self.cooldown == 0 {
                self.rounds = SLOT_SPEC_WARMUP_ROUNDS.saturating_sub(1);
                self.probe_pending = true;
            }
        } else if !self.probe_pending {
            let unprobed_dwell = if unified_memory {
                cooldown_ticks
            } else {
                128
            };
            self.plain_ticks_unprobed = self.plain_ticks_unprobed.saturating_add(1);
            if self.plain_ticks_unprobed >= unprobed_dwell {
                self.plain_ticks_unprobed = 0;
                self.probe_pending = true;
            }
        }
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn record_plain_tick_trackers(
    trackers: &mut [SlotSpecTracker],
    slots: impl IntoIterator<Item = usize>,
    forced_plain_slots: &[usize],
    unified_memory: bool,
) {
    for slot in slots {
        if forced_plain_slots.contains(&slot) {
            continue;
        }
        if let Some(tr) = trackers.get_mut(slot) {
            tr.record_plain_tick_for_hw(unified_memory);
        }
    }
}

pub const fn classify_decode_workload_regime(active_c: usize) -> crate::adaptive_ecu::WorkloadRegime {
    if active_c == 0 {
        crate::adaptive_ecu::WorkloadRegime::Idle
    } else if active_c <= MAX_DECODE_BATCH {
        crate::adaptive_ecu::WorkloadRegime::MemBoundDecode
    } else {
        crate::adaptive_ecu::WorkloadRegime::HighBatchDecode
    }
}

pub fn ecu_slot_allow_spec(
    tr: &SlotSpecTracker,
    active_c: usize,
    k: usize,
    has_grammar: bool,
    unified: bool,
    timers: &crate::adaptive_ecu::OnlineStepTimers,
    model: &crate::adaptive_ecu::BlackwellCostModel,
) -> bool {
    ecu_slot_allow_spec_with_energy(
        tr,
        &EcuSpecGateCtx {
            active_c,
            k,
            has_grammar,
            unified,
            timers,
            model,
            energy_multiplier: 1.0,
        },
    )
}

pub struct EcuSpecGateCtx<'a> {
    pub active_c: usize,
    pub k: usize,
    pub has_grammar: bool,
    pub unified: bool,
    pub timers: &'a crate::adaptive_ecu::OnlineStepTimers,
    pub model: &'a crate::adaptive_ecu::BlackwellCostModel,
    pub energy_multiplier: f32,
}

pub fn ecu_slot_allow_spec_with_energy(tr: &SlotSpecTracker, ctx: &EcuSpecGateCtx<'_>) -> bool {
    let mult = ctx.energy_multiplier.max(1.0);
    if ctx.active_c <= 1 {
        return true;
    }
    let is_pro6000 = !ctx.unified && ctx.model.sm_count >= 180;
    if is_pro6000 && ctx.has_grammar {
        return true;
    }
    if !ctx.unified && !ctx.has_grammar && ctx.active_c <= MAX_DECODE_BATCH && ctx.k <= 2 {
        return false;
    }
    if is_pro6000 && tr.cooldown > 0 {
        return false;
    }
    if !ctx.unified && ctx.active_c > MAX_DECODE_BATCH {
        let be = ctx
            .timers
            .online_breakeven_emit(ctx.active_c, ctx.k, ctx.model)
            * mult;
        let max_be = if is_pro6000 { 2.65 } else { 2.15 };
        if be <= max_be {
            return true;
        }
    }
    if tr.cooldown > 0 {
        return false;
    }
    if tr.probe_pending {
        return true;
    }
    if tr.rounds == 0 {
        let plain_first_c = if ctx.unified {
            ctx.active_c >= 4
        } else {
            ctx.active_c >= 2
        };
        if plain_first_c && (!ctx.has_grammar || (!ctx.unified && !is_pro6000)) {
            if !ctx.unified
                && (!is_pro6000 || ctx.active_c <= MAX_DECODE_BATCH)
                && ctx.timers.plain_ms_for(ctx.active_c) <= 0.0
            {
                return false;
            }
            let max_start_breakeven = if is_pro6000 {
                if ctx.active_c <= MAX_DECODE_BATCH {
                    2.50
                } else {
                    3.00
                }
            } else if ctx.active_c <= 8 {
                2.15
            } else {
                2.6
            };
            ctx.timers
                .online_breakeven_emit(ctx.active_c, ctx.k, ctx.model)
                * mult
                <= max_start_breakeven
        } else {
            true
        }
    } else if ctx.has_grammar {
        let masked_overhead = if !ctx.unified && ctx.active_c >= 2 {
            if is_pro6000 {
                1.0
            } else {
                1.50
            }
        } else {
            1.0
        };
        let eff_be = effective_spec_breakeven_for_grammar_hw(
            ctx.timers
                .online_breakeven_emit(ctx.active_c, ctx.k, ctx.model)
                * masked_overhead,
            true,
            ctx.unified,
        ) * mult;
        let thresh = if tr.last_was_spec {
            eff_be * (1.0 - crate::adaptive_ecu::SPEC_SCHMITT_HYSTERESIS)
        } else {
            eff_be
        };
        tr.ema_emit >= thresh
    } else if (mult - 1.0).abs() <= f32::EPSILON {
        ctx.timers.schmitt_allow_spec(
            ctx.active_c,
            ctx.k,
            tr.ema_emit,
            tr.last_was_spec,
            ctx.model,
        )
    } else {
        let e_star = ctx
            .timers
            .online_breakeven_emit(ctx.active_c, ctx.k, ctx.model)
            * mult;
        if tr.last_was_spec {
            tr.ema_emit >= e_star * (1.0 - crate::adaptive_ecu::SPEC_SCHMITT_HYSTERESIS)
        } else {
            tr.ema_emit > e_star * (1.0 + crate::adaptive_ecu::SPEC_SCHMITT_HYSTERESIS)
        }
    }
}

pub const ACTIVE_JSON_SPEC_BREAKEVEN_CAP: f32 = 2.2;

pub fn effective_spec_breakeven_for_grammar_hw(
    raw_breakeven: f32,
    has_active_json: bool,
    unified_memory: bool,
) -> f32 {
    if has_active_json && unified_memory {
        raw_breakeven.min(ACTIVE_JSON_SPEC_BREAKEVEN_CAP)
    } else {
        raw_breakeven
    }
}

pub fn effective_spec_breakeven_for_grammar(raw_breakeven: f32, has_active_json: bool) -> f32 {
    effective_spec_breakeven_for_grammar_hw(raw_breakeven, has_active_json, true)
}

pub fn reset_spec_cooldown_on_json_entry(
    tr: &mut SlotSpecTracker,
    was_thinking: bool,
    now_thinking: bool,
) {
    if was_thinking && !now_thinking {
        tr.cooldown = 0;
        tr.plain_ticks_unprobed = 0;
        tr.rounds = 0;
        tr.ema_emit = 4.0;
        tr.probe_pending = true;
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct ConcurrentSpecStats {
    pub rounds: u64,
    pub total_emitted: u64,
    pub draft_ms: f64,
    pub engram_host_ms: f64,
    pub verify_ms: f64,
    pub lmhead_ms: f64,
    pub rollback_ms: f64,
    pub ingest_ms: f64,
    pub stage_a_rounds: u64,
    pub json_draft_tokens: u64,
    pub suffix_draft_tokens: u64,
    pub veto_no_pool: u64,
    pub veto_batch_bounds: u64,
    pub veto_row_cap: u64,
    pub veto_ring_coverage: u64,
    pub veto_sampling: u64,
    pub veto_seq_limit: u64,
    pub veto_kv_pages: u64,
    pub veto_low_acceptance: u64,
    pub plain_decode_steps: u64,
    pub plain_decode_tokens: u64,
    pub split_spec_ticks: u64,
    pub emit_hist: [u64; 17],
}

impl ConcurrentSpecStats {
    pub fn record_hybrid(&mut self, skipped_draft: bool, json_tokens: usize, suffix_tokens: usize) {
        self.stage_a_rounds += u64::from(skipped_draft);
        self.json_draft_tokens += json_tokens as u64;
        self.suffix_draft_tokens += suffix_tokens as u64;
    }

    pub fn record_round(&mut self, emitted: usize, stage_ms: [f64; 6]) {
        let [draft, engram_host, verify, lmhead, rollback, ingest] = stage_ms;
        self.rounds += 1;
        self.total_emitted += emitted as u64;
        self.draft_ms += draft;
        self.engram_host_ms += engram_host;
        self.verify_ms += verify;
        self.lmhead_ms += lmhead;
        self.rollback_ms += rollback;
        self.ingest_ms += ingest;
    }

    pub fn record_veto(&mut self, veto: SpecRowVeto) {
        match veto {
            SpecRowVeto::NoPool => self.veto_no_pool += 1,
            SpecRowVeto::BatchBounds => self.veto_batch_bounds += 1,
            SpecRowVeto::RowCap => self.veto_row_cap += 1,
            SpecRowVeto::RingCoverage => self.veto_ring_coverage += 1,
            SpecRowVeto::Sampling => self.veto_sampling += 1,
            SpecRowVeto::SeqLimit => self.veto_seq_limit += 1,
            SpecRowVeto::KvPages => self.veto_kv_pages += 1,
            SpecRowVeto::LowAcceptance => self.veto_low_acceptance += 1,
        }
    }

    pub fn record_plain_step(&mut self, tokens: usize) {
        self.plain_decode_steps += 1;
        self.plain_decode_tokens += tokens as u64;
    }

    pub fn record_split_tick(&mut self) {
        self.split_spec_ticks += 1;
    }

    pub fn record_slot_emissions(&mut self, counts: &[usize]) {
        for &n in counts {
            self.emit_hist[n.min(16)] += 1;
        }
    }

    pub fn mean_emitted_per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.total_emitted as f64 / self.rounds as f64
        }
    }
}

pub fn concurrent_spec_profile_fields(
    stats: &ConcurrentSpecStats,
    spec_slots: usize,
) -> serde_json::Value {
    serde_json::json!({
        "concurrent_spec": {
            "enabled": spec_slots > 0,
            "spec_slots": spec_slots,
            "rounds": stats.rounds,
            "total_emitted": stats.total_emitted,
            "mean_emitted_per_round": stats.mean_emitted_per_round(),
            "draft_ms": stats.draft_ms,
            "engram_host_ms": stats.engram_host_ms,
            "verify_ms": stats.verify_ms,
            "lmhead_ms": stats.lmhead_ms,
            "rollback_ms": stats.rollback_ms,
            "ingest_ms": stats.ingest_ms,
            "stage_a_rounds": stats.stage_a_rounds,
            "json_draft_tokens": stats.json_draft_tokens,
            "suffix_draft_tokens": stats.suffix_draft_tokens,
            "plain_decode_steps": stats.plain_decode_steps,
            "plain_decode_tokens": stats.plain_decode_tokens,
            "split_spec_ticks": stats.split_spec_ticks,
            "emit_hist": stats.emit_hist,
            "vetoes": {
                "no_pool": stats.veto_no_pool,
                "batch_bounds": stats.veto_batch_bounds,
                "row_cap": stats.veto_row_cap,
                "ring_coverage": stats.veto_ring_coverage,
                "sampling": stats.veto_sampling,
                "seq_limit": stats.veto_seq_limit,
                "kv_pages": stats.veto_kv_pages,
                "low_acceptance": stats.veto_low_acceptance,
            },
        }
    })
}

pub const CONCURRENT_SPEC_K: usize = DFLASH2_BLOCK_SIZE;

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConcurrentSpecRowView<'a> {
    pub slot: usize,
    pub kv_len: usize,
    pub reserved_kv_rows: usize,
    pub coverage: Dflash2Coverage,
    pub sampling: &'a SamplingParams,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn classify_concurrent_spec_row(
    spec_slots: usize,
    max_seq_len: usize,
    row: &ConcurrentSpecRowView<'_>,
    k: usize,
    allow_partial_ring: bool,
) -> Result<(), SpecRowVeto> {
    let Some(pos) = row.kv_len.checked_sub(1) else {
        return Err(SpecRowVeto::RingCoverage);
    };
    if row.slot >= spec_slots {
        return Err(SpecRowVeto::BatchBounds);
    }
    let ring_ok = if allow_partial_ring {
        row.coverage.is_partial_valid(pos)
    } else {
        row.coverage.is_valid(DFLASH2_SLIDING_WINDOW, pos)
    };
    if !ring_ok {
        return Err(SpecRowVeto::RingCoverage);
    }
    if !can_use_gpu_stochastic_sampling(row.sampling, true) {
        return Err(SpecRowVeto::Sampling);
    }
    if pos + k >= max_seq_len {
        return Err(SpecRowVeto::SeqLimit);
    }
    if row.reserved_kv_rows < pos + k {
        return Err(SpecRowVeto::KvPages);
    }
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn partition_concurrent_spec_slots(
    spec_slots: Option<usize>,
    max_seq_len: usize,
    max_rows: usize,
    rows: &[ConcurrentSpecRowView<'_>],
    k: usize,
    allow_partial_ring: bool,
) -> ConcurrentSpecPartition {
    let mut part = ConcurrentSpecPartition::default();
    let Some(spec_slots) = spec_slots else {
        for i in 0..rows.len() {
            part.plain_vetoes.push((i, SpecRowVeto::NoPool));
        }
        return part;
    };
    let max_spec_c = spec_slots.min(max_rows / k.max(1));
    for (i, r) in rows.iter().enumerate() {
        match classify_concurrent_spec_row(spec_slots, max_seq_len, r, k, allow_partial_ring) {
            Ok(()) if part.spec_indices.len() < max_spec_c => part.spec_indices.push(i),
            Ok(()) => part.plain_vetoes.push((i, SpecRowVeto::RowCap)),
            Err(veto) => part.plain_vetoes.push((i, veto)),
        }
    }
    part
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn can_run_concurrent_spec_memory_bounds(
    spec_slots: Option<usize>,
    max_seq_len: usize,
    max_rows: usize,
    rows: &[ConcurrentSpecRowView<'_>],
    k: usize,
) -> bool {
    let Some(spec_slots) = spec_slots else {
        return false;
    };
    let c = rows.len();
    k >= 2
        && (1..=spec_slots).contains(&c)
        && c * k <= max_rows
        && rows.iter().all(|r| {
            let Some(pos) = r.kv_len.checked_sub(1) else {
                return false;
            };
            r.slot < spec_slots && pos + k < max_seq_len && r.reserved_kv_rows >= pos + k
        })
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn allocate_per_slot_draft_cap(
    ema_emit: f32,
    rounds: u32,
    burst_len: usize,
    max_drafts: usize,
) -> usize {
    if max_drafts == 0 {
        return 0;
    }
    let base_dflash = DFLASH2_MAX_DRAFTS.min(max_drafts);
    let prob_cap = if rounds < 3 {
        max_drafts
    } else if ema_emit < 1.5 {
        3.min(max_drafts)
    } else {
        base_dflash
    };
    prob_cap.max(burst_len).min(max_drafts)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn dflash2_effective_draft_len(base_draft_len: usize, use_gpu_verify: bool) -> usize {
    if use_gpu_verify {
        base_draft_len
    } else {
        base_draft_len.min(3)
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn dflash2_needs_host_draft_dists(
    use_gpu_verify: bool,
    temperature: f32,
    dirac_from: usize,
) -> bool {
    !use_gpu_verify && temperature > 0.0 && dirac_from > 0
}

pub fn select_adaptive_spec_k_for_hw(
    lens: &[usize],
    max_rows: usize,
    c: usize,
    k_fit: usize,
    max_k_override: Option<usize>,
    unified_memory: bool,
) -> usize {
    if let Some(v) = max_k_override
        && v < CONCURRENT_SPEC_K
    {
        return v.clamp(2, CONCURRENT_SPEC_K).min(k_fit.max(2));
    }
    if max_k_override.is_none() && unified_memory && c >= 4 {
        return 4usize.min(k_fit.max(2));
    }
    let cap = match max_k_override {
        Some(v) => v.clamp(CONCURRENT_SPEC_K, CONCURRENT_SPEC_MAX_K),
        None if c >= 8 => CONCURRENT_SPEC_K,
        None => CONCURRENT_SPEC_MAX_K,
    };
    select_hybrid_spec_k(lens, max_rows, c, k_fit.min(cap))
}

pub fn resolve_concurrent_grammar_k_cap(any_active_grammar: bool, max_burst_len: usize) -> usize {
    if !any_active_grammar {
        usize::MAX
    } else if max_burst_len >= 4 {
        8
    } else {
        6
    }
}

pub fn prune_and_extend_slot_plan_with_grammar<F>(
    plan: &mut HybridSlotDraft,
    gram: &crate::json_grammar::JsonGrammarState,
    vocab: &crate::json_grammar::GrammarVocab,
    eos_ids: &[i32],
    slot_cap: usize,
    mut tokenize_forced: F,
) where
    F: FnMut(&str) -> Vec<i32>,
{
    if gram.is_in_thinking() || slot_cap == 0 {
        return;
    }
    let valid_prefix = crate::json_grammar::prune_drafts_against_grammar(
        gram,
        vocab,
        &plan.drafts,
        eos_ids,
    );
    if valid_prefix < plan.drafts.len() {
        plan.drafts.truncate(valid_prefix);
        plan.dirac_from = plan.dirac_from.min(valid_prefix);
        plan.grammar = plan.grammar.min(valid_prefix);
        plan.suffix = plan.suffix.min(valid_prefix);
    }
    if plan.drafts.len() >= slot_cap {
        return;
    }
    let mut sim = gram.clone();
    for &dtok in &plan.drafts {
        let is_eos = eos_ids.contains(&dtok);
        let raw = vocab.raw_piece(dtok);
        if !sim.advance_bytes(dtok, raw, is_eos) {
            return;
        }
    }
    if sim.is_in_thinking() {
        return;
    }
    if let Some(forced) = sim.deterministic_forced_text() {
        let forced_ids = tokenize_forced(&forced);
        if !forced_ids.is_empty() {
            let take = crate::json_grammar::prune_drafts_against_grammar(
                &sim,
                vocab,
                &forced_ids,
                eos_ids,
            )
            .min(slot_cap.saturating_sub(plan.drafts.len()));
            if take > 0 {
                plan.dirac_from = plan.dirac_from.min(plan.drafts.len());
                plan.drafts.extend_from_slice(&forced_ids[..take]);
                plan.grammar += take;
            }
        }
    }
}

pub fn select_adaptive_spec_k_v10(
    burst_lens: &[usize],
    lens: &[usize],
    slot_emas: &[f32],
    (max_rows, c, k_fit): (usize, usize, usize),
    max_k_override: Option<usize>,
    unified_memory: bool,
) -> usize {
    if max_k_override.is_some() {
        return select_adaptive_spec_k_for_hw(lens, max_rows, c, k_fit, max_k_override, unified_memory);
    }
    let is_pro6000_wide = !unified_memory && max_rows >= 1024;
    if is_pro6000_wide && c <= 4 {
        let cap_k = match c {
            0 | 1 => CONCURRENT_SPEC_K,
            2 => 4,
            _ => 2,
        };
        return cap_k.min(k_fit).min(max_rows / c.max(1)).max(1);
    }
    if c < 4 {
        return select_adaptive_spec_k_for_hw(lens, max_rows, c, k_fit, max_k_override, unified_memory);
    }
    let max_fit_rows = max_rows / c.max(1);
    let mut widest = widest_concurrent_spec_k_for_cap(c, max_rows, max_rows)
        .min(k_fit)
        .min(max_fit_rows);
    if is_pro6000_wide && c <= 8 {
        widest = widest.min(CONCURRENT_SPEC_K);
    }
    if widest < 2 {
        return widest.max(1);
    }
    let avg_ema = if slot_emas.is_empty() {
        2.5f32
    } else {
        slot_emas.iter().copied().sum::<f32>() / slot_emas.len() as f32
    };
    let n = c.min(burst_lens.len());
    if n > 0 && (c < 16 || avg_ema >= 2.8) {
        let mut sorted_bursts = burst_lens[..n].to_vec();
        sorted_bursts.sort_unstable_by(|a, b| b.cmp(a));
        let burst_need = sorted_bursts[adaptive_spec_k_quorum(n).min(n) - 1] + 1;
        if burst_need > 4 {
            return [6usize, CONCURRENT_SPEC_K, CONCURRENT_SPEC_MID_K, CONCURRENT_SPEC_MAX_K]
                .into_iter()
                .find(|&k| k >= burst_need && k <= widest)
                .unwrap_or(widest);
        }
    }
    if is_pro6000_wide && c <= 8 && avg_ema >= 2.2 && widest >= CONCURRENT_SPEC_K {
        return CONCURRENT_SPEC_K;
    }
    let step6_ema = if is_pro6000_wide && c <= 8 {
        2.2f32
    } else {
        3.25f32
    };
    if avg_ema >= step6_ema && widest >= 6 {
        let ln = c.min(lens.len());
        let lens_need = if ln == 0 || lens == burst_lens {
            if avg_ema >= 4.8 && widest >= CONCURRENT_SPEC_K {
                CONCURRENT_SPEC_K
            } else {
                6
            }
        } else {
            let mut sorted_lens = lens[..ln].to_vec();
            sorted_lens.sort_unstable_by(|a, b| b.cmp(a));
            sorted_lens[adaptive_spec_k_quorum(ln).min(ln) - 1] + 1
        };
        if avg_ema >= 4.8 && lens_need >= CONCURRENT_SPEC_K && widest >= CONCURRENT_SPEC_K {
            return CONCURRENT_SPEC_K;
        }
        if lens_need > 4 {
            return 6;
        }
    }
    4usize.min(widest)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn grouped_verify_width(
    streams: usize,
    k: usize,
    w4a4_min_b: usize,
    sm_count: usize,
    has_grammar: bool,
    max_k_override: Option<usize>,
) -> usize {
    if k == 4
        && streams > 96 / 4
        && max_k_override.is_none()
        && !has_grammar
        && use_rtx5090_grouped_fp16((streams * k) as i32, w4a4_min_b, sm_count)
    {
        3
    } else {
        k
    }
}

pub fn widest_concurrent_spec_k_for_cap(c: usize, max_rows: usize, verify_row_cap: usize) -> usize {
    let rows = max_rows.min(verify_row_cap);
    let c = c.max(1);
    [CONCURRENT_SPEC_MAX_K, CONCURRENT_SPEC_MID_K, CONCURRENT_SPEC_K, 6, 4, 2]
        .into_iter()
        .find(|&k| c * k <= rows)
        .unwrap_or(1)
}

pub fn widest_concurrent_spec_k(c: usize, max_rows: usize) -> usize {
    widest_concurrent_spec_k_for_cap(c, max_rows, ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS)
}

pub fn select_hybrid_spec_k(lens: &[usize], max_rows: usize, c: usize, k_fit: usize) -> usize {
    let widest = widest_concurrent_spec_k(c, max_rows).min(k_fit.max(2));
    let c = c.min(lens.len());
    if c == 0 {
        return widest.min(CONCURRENT_SPEC_K);
    }
    let mut sorted = lens[..c].to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let need = sorted[adaptive_spec_k_quorum(c).min(c) - 1] + 1;
    [CONCURRENT_SPEC_K, CONCURRENT_SPEC_MID_K, CONCURRENT_SPEC_MAX_K]
        .into_iter()
        .find(|&k| k >= need && k <= widest)
        .unwrap_or(widest)
}

pub const HYBRID_STAGE_A_MIN_TOKENS: usize = 6;
pub const HYBRID_LITERAL_MAX_CHARS: usize = 128;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HybridBurst {
    pub tokens: Vec<i32>,
    pub grammar: usize,
}

pub fn chain_grammar_and_suffix(
    drafts: &mut Vec<i32>,
    literal: &[i32],
    matcher: &crate::tool_routing::SuffixDraftMatcher,
    cur_tok: i32,
    cap: usize,
    grammar_ctx: bool,
) -> (usize, usize) {
    let take = literal.len().min(cap.saturating_sub(drafts.len()));
    drafts.extend_from_slice(&literal[..take]);
    let min_order = if grammar_ctx || take > 0 { 3 } else { 4 };
    let before = drafts.len();
    if drafts.len() < cap && matcher.peek_match_order(cur_tok, drafts) >= min_order {
        matcher.extend_drafts_in_place(cur_tok, drafts, cap);
    }
    (take, drafts.len() - before)
}

pub fn hybrid_stage_a_burst(
    literal: Vec<i32>,
    matcher: &crate::tool_routing::SuffixDraftMatcher,
    cur_tok: i32,
    cap: usize,
) -> HybridBurst {
    let mut tokens = Vec::with_capacity(cap);
    let (grammar, _) = chain_grammar_and_suffix(&mut tokens, &literal, matcher, cur_tok, cap, false);
    HybridBurst { tokens, grammar }
}

pub fn hybrid_all_covered(burst_lens: &[usize]) -> bool {
    !burst_lens.is_empty() && burst_lens.iter().all(|&n| n >= HYBRID_STAGE_A_MIN_TOKENS)
}

pub fn hybrid_all_covered_for_k(burst_lens: &[usize], target_k: usize) -> bool {
    let min_needed = target_k.saturating_sub(1).clamp(1, HYBRID_STAGE_A_MIN_TOKENS);
    !burst_lens.is_empty() && burst_lens.iter().all(|&n| n >= min_needed)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HybridSlotDraft {
    pub drafts: Vec<i32>,
    pub dirac_from: usize,
    pub grammar: usize,
    pub suffix: usize,
}

pub fn hybrid_slot_drafts<F>(
    dflash2: Option<&[i32]>,
    burst: &HybridBurst,
    cap: usize,
    extend: F,
) -> HybridSlotDraft
where
    F: FnOnce(&[i32]) -> (Vec<i32>, usize),
{
    let grammar_len = burst.grammar.min(burst.tokens.len());
    let dflash2 = match dflash2 {
        Some(d) if burst.tokens.len() < HYBRID_STAGE_A_MIN_TOKENS => d,
        _ => {
            let drafts = burst.tokens[..burst.tokens.len().min(cap)].to_vec();
            let grammar = grammar_len.min(drafts.len());
            return HybridSlotDraft {
                suffix: drafts.len() - grammar,
                drafts,
                dirac_from: 0,
                grammar,
            };
        }
    };
    let (mut drafts, dirac_from, mut grammar) = if grammar_len > 0 {
        let g = burst.tokens[..grammar_len.min(cap)].to_vec();
        let n = g.len();
        (g, 0, n)
    } else {
        let d = dflash2[..dflash2.len().min(cap)].to_vec();
        let n = d.len();
        (d, n, 0)
    };
    let mut suffix = 0;
    if drafts.len() < cap {
        let (ext, ext_grammar) = extend(&drafts);
        let take = ext.len().min(cap - drafts.len());
        drafts.extend_from_slice(&ext[..take]);
        let g_added = ext_grammar.min(take);
        grammar += g_added;
        suffix = take - g_added;
    }
    HybridSlotDraft {
        drafts,
        dirac_from,
        grammar,
        suffix,
    }
}

pub fn hybrid_point_mass_mask(plan: &HybridSlotDraft) -> u8 {
    (plan.dirac_from..plan.drafts.len().min(MAX_VERIFY_DRAFTS)).fold(0u8, |m, j| m | (1u8 << j))
}

pub fn pack_hybrid_round(plans: &[HybridSlotDraft], k: usize) -> (Vec<i32>, Vec<i32>, Vec<usize>) {
    let kd = k - 1;
    let mut merged = Vec::with_capacity(plans.len() * kd);
    let mut lens = Vec::with_capacity(plans.len());
    let mut dirac_from = Vec::with_capacity(plans.len());
    for p in plans {
        let n = p.drafts.len().min(kd);
        let pad = p.drafts[..n].last().copied().unwrap_or(0);
        merged.extend_from_slice(&p.drafts[..n]);
        merged.extend(std::iter::repeat_n(pad, kd - n));
        lens.push(n as i32);
        dirac_from.push(p.dirac_from.min(kd));
    }
    (merged, lens, dirac_from)
}

pub fn dirac_row_runs(dirac_from: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (c, &from) in dirac_from.iter().enumerate() {
        match runs.last_mut() {
            Some(run) if run.2 == from => run.1 += 1,
            _ => runs.push((c, 1, from)),
        }
    }
    runs
}

pub fn chained_literal_after(
    tool_grammar: Option<&crate::tool_routing::ToolCallGrammarDrafter>,
    json: Option<&JsonSchemaLookahead>,
    text: &str,
) -> Option<String> {
    if let Some(lit) = tool_grammar.and_then(|g| g.propose_chained_after(text, HYBRID_LITERAL_MAX_CHARS)) {
        return Some(lit);
    }
    let after_think = text.rfind("</think>").map_or(text, |idx| &text[idx + "</think>".len()..]);
    json.and_then(|j| j.propose_chained_after(after_think, HYBRID_LITERAL_MAX_CHARS))
}

#[derive(Debug, Clone)]
pub struct SlotDraftState {
    pub tool_grammar: Option<crate::tool_routing::ToolCallGrammarDrafter>,
    pub json_lookahead: Option<JsonSchemaLookahead>,
    pub committed_text: String,
    pub(in crate::gpu_engine) matcher: crate::tool_routing::SuffixDraftMatcher,
    pub(in crate::gpu_engine) suffix_v10: qwen4_cache::SuffixDrafter,
    pub(in crate::gpu_engine) session_key: Option<qwen4_cache::SessionPatternKey>,
    pub(in crate::gpu_engine) session_final_turn: bool,
    pub(in crate::gpu_engine) pushed: usize,
}

impl SlotDraftState {
    pub fn new<E>(
        tool_grammar: Option<crate::tool_routing::ToolCallGrammarDrafter>,
        json_lookahead: Option<JsonSchemaLookahead>,
        boilerplate: &[&str],
        mut encode: E,
    ) -> Self
    where
        E: FnMut(&str) -> Vec<i32>,
    {
        let mut matcher = crate::tool_routing::SuffixDraftMatcher::with_capacity(4096);
        for frag in boilerplate {
            matcher.seed_boilerplate(&encode(frag));
        }
        if let Some(g) = tool_grammar.as_ref() {
            g.seed_suffix_matcher(&mut matcher, &mut encode);
        }
        let seeds = tool_grammar
            .iter()
            .flat_map(|g| g.seed_fragments())
            .chain(json_lookahead.iter().flat_map(JsonSchemaLookahead::seed_fragments));
        for frag in seeds {
            matcher.seed_boilerplate(&encode(&frag));
        }
        Self {
            tool_grammar,
            json_lookahead,
            committed_text: String::new(),
            matcher,
            suffix_v10: qwen4_cache::SuffixDrafter::new(),
            session_key: None,
            session_final_turn: false,
            pushed: 0,
        }
    }

    pub fn attach_session_pattern(
        &mut self,
        key: qwen4_cache::SessionPatternKey,
        final_turn: bool,
    ) {
        self.session_key = Some(key);
        self.session_final_turn = final_turn;
    }

    pub fn session_pattern_binding(&self) -> Option<(qwen4_cache::SessionPatternKey, bool)> {
        self.session_key.map(|k| (k, self.session_final_turn))
    }

    pub fn suffix_v10(&self) -> &qwen4_cache::SuffixDrafter {
        &self.suffix_v10
    }

    pub fn sync(&mut self, history: &[i32]) {
        let live = history.len().saturating_sub(1);
        if live > self.pushed {
            let delta = &history[self.pushed..live];
            self.matcher.push_slice(delta);
            self.suffix_v10.ingest_tokens(delta);
            self.pushed = live;
        }
    }

    pub fn pushed(&self) -> usize {
        self.pushed
    }

    pub fn matcher(&self) -> &crate::tool_routing::SuffixDraftMatcher {
        &self.matcher
    }

    pub fn push_text(&mut self, text: &str) {
        self.committed_text.push_str(text);
    }

    pub fn literal_after(&self, text: &str) -> Option<String> {
        chained_literal_after(self.tool_grammar.as_ref(), self.json_lookahead.as_ref(), text)
    }

    pub fn wipe(&mut self) {
        let mut bytes = std::mem::take(&mut self.committed_text).into_bytes();
        bytes.fill(0);
        std::hint::black_box(&bytes);
        self.suffix_v10.clear();
        self.session_key = None;
    }
}

pub fn extend_drafts_with_v10_patterns(
    drafts: &mut Vec<i32>,
    history: &[i32],
    cur_tok: i32,
    st: &SlotDraftState,
    session_patterns: Option<&qwen4_cache::SessionPatternStore>,
    (cap, grammar_ctx): (usize, bool),
    now: std::time::Instant,
) -> usize {
    let remaining = cap.saturating_sub(drafts.len());
    if remaining == 0 {
        return 0;
    }
    let min_order = if grammar_ctx { 3 } else { 4 };
    let mut best_order = 0usize;
    let mut best_tokens: Vec<i32> = Vec::new();

    let mut extra = [0i32; 16];
    let elen = if drafts.len() < 16 {
        extra[0] = cur_tok;
        let take_d = drafts.len().min(15);
        extra[1..1 + take_d].copy_from_slice(&drafts[..take_d]);
        1 + take_d
    } else {
        extra.copy_from_slice(&drafts[drafts.len() - 16..]);
        16
    };
    let prop = st.suffix_v10().propose_after(&extra[..elen], remaining);
    if prop.match_order >= min_order && !prop.tokens.is_empty() {
        best_order = prop.match_order;
        best_tokens = prop.tokens;
    }

    if let (Some(store), Some((key, _))) = (session_patterns, st.session_pattern_binding()) {
        let mut tail = [0i32; 16];
        let mut tlen = 0usize;
        let hist_prefix = if history.last().copied() == Some(cur_tok) {
            &history[..history.len().saturating_sub(1)]
        } else {
            history
        };
        let total = hist_prefix.len() + 1 + drafts.len();
        let skip = total.saturating_sub(16);
        for (idx, &tok) in hist_prefix
            .iter()
            .chain(std::iter::once(&cur_tok))
            .chain(drafts.iter())
            .enumerate()
        {
            if idx >= skip && tlen < 16 {
                tail[tlen] = tok;
                tlen += 1;
            }
        }
        let prop = store.propose(key, &tail[..tlen], remaining, now);
        if prop.match_order >= min_order
            && !prop.tokens.is_empty()
            && (prop.match_order > best_order
                || (prop.match_order == best_order && prop.tokens.len() > best_tokens.len()))
        {
            best_tokens = prop.tokens;
        }
    }

    let take = best_tokens.len().min(remaining);
    drafts.extend_from_slice(&best_tokens[..take]);
    take
}

pub const CONCURRENT_SPEC_DRAFT_TOPK: usize = 32;

pub fn dirac_draft_rows(tokens: &[i32]) -> (Vec<i32>, Vec<f32>, Vec<i32>) {
    let n = tokens.len();
    let mut ids = vec![0i32; n * CONCURRENT_SPEC_DRAFT_TOPK];
    let mut probs = vec![0f32; n * CONCURRENT_SPEC_DRAFT_TOPK];
    for (i, &s) in tokens.iter().enumerate() {
        ids[i * CONCURRENT_SPEC_DRAFT_TOPK] = s;
        probs[i * CONCURRENT_SPEC_DRAFT_TOPK] = 1.0;
    }
    (ids, probs, vec![1; n])
}

pub fn gdn_conv_hist_layer_offset_bytes(lin: usize, c: usize, k: usize) -> usize {
    lin * c * (k + 3) * 8192 * 4
}

pub fn engram_verify_windows(
    histories: &[&[i32]],
    drafts: &[i32],
    k: usize,
    out: &mut Vec<i32>,
) -> Vec<std::ops::Range<usize>> {
    out.clear();
    let mut ranges = Vec::with_capacity(histories.len() * k);
    for (history, d) in histories.iter().zip(drafts.chunks_exact(k - 1)) {
        let start = out.len();
        let tail = &history[history.len().saturating_sub(qwen4_core::NGRAM_SIZE)..];
        out.extend_from_slice(tail);
        out.extend_from_slice(d);
        ranges.extend((0..k).map(|j| start..start + tail.len() + j));
    }
    ranges
}

pub fn spec_ssm_bank_ptrs(bank: u8, bank0_ptr: u64, bank1_ptr: u64) -> (u64, u64) {
    if bank & 1 == 0 {
        (bank0_ptr, bank1_ptr)
    } else {
        (bank1_ptr, bank0_ptr)
    }
}

pub fn flip_ssm_bank(bank: u8) -> u8 {
    (bank & 1) ^ 1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecIngestRow {
    pub ring_slot: i32,
    pub ring_pos: i32,
    pub tap_row: usize,
}

pub fn concurrent_spec_ingest_rows(
    slots: &[usize],
    base_pos: &[i32],
    num_accepted: &[usize],
    k: usize,
) -> Vec<SpecIngestRow> {
    slots
        .iter()
        .zip(base_pos)
        .zip(num_accepted)
        .enumerate()
        .flat_map(|(c, ((&slot, &pos), &n))| {
            (0..n.clamp(1, k)).map(move |j| SpecIngestRow {
                ring_slot: slot as i32,
                ring_pos: pos + j as i32,
                tap_row: c * k + j,
            })
        })
        .collect()
}

pub fn concurrent_spec_tap_runs(num_accepted: &[usize], k: usize) -> Vec<(usize, usize, usize)> {
    let mut dst = 0;
    num_accepted
        .iter()
        .enumerate()
        .map(|(c, &n)| {
            let n = n.clamp(1, k);
            let run = (c * k, dst, n);
            dst += n;
            run
        })
        .collect()
}

pub fn concurrent_spec_verify_tokens(anchors: &[i32], drafts: &[i32], k: usize) -> Vec<i32> {
    let d = k - 1;
    anchors
        .iter()
        .enumerate()
        .flat_map(|(c, &a)| std::iter::once(a).chain(drafts[c * d..(c + 1) * d].iter().copied()))
        .collect()
}

pub fn concurrent_spec_verify_positions(bases: impl IntoIterator<Item = i32>, k: usize) -> Vec<i32> {
    bases
        .into_iter()
        .flat_map(|base| (0..k as i32).map(move |j| base + j))
        .collect()
}

pub const V25_DFLASH2_EMBED: usize = 0;
pub const V25_DFLASH2_GEMM_FP8: usize = 1;
pub const V25_DFLASH2_GEMM_BF16: usize = 2;
pub const V25_DFLASH2_QK_NORM_ROPE: usize = 3;
pub const V25_DFLASH2_SELECTOR: usize = 4;
pub const V25_DFLASH2_GATHER_TAIL: usize = 5;
pub const V25_GDN_CONV: usize = 6;
pub const V25_GDN_CONV_ROLLBACK: usize = 7;
pub const V25_FULL_ATTN_PREP: usize = 8;
pub const V25_FULL_ATTN_VERIFY: usize = 9;
pub const V25_PLE_VERIFY: usize = 10;
pub const V25_PLE_ROLLBACK: usize = 11;

pub const CONCURRENT_BATCHED_LMHEAD_MIN_C: usize = 17;

impl ThinkingBudgetTracker {
    pub fn new(
        prompt: &[i32],
        think_open: Option<i32>,
        think_close: Option<i32>,
        soft: Option<usize>,
        hard: Option<usize>,
    ) -> Option<Self> {
        let (think_open, think_close) = (think_open?, think_close?);
        if soft.is_none() && hard.is_none() {
            return None;
        }
        let last_open = prompt.iter().rposition(|&t| t == think_open);
        let last_close = prompt.iter().rposition(|&t| t == think_close);
        Some(Self {
            think_open,
            think_close,
            soft,
            hard,
            in_think: last_open.is_some_and(|o| last_close.is_none_or(|c| o > c)),
            reasoning_tokens: 0,
            synced: 0,
        })
    }

    pub fn observe(&mut self, tok: i32) {
        if tok == self.think_close {
            self.in_think = false;
        } else if self.in_think {
            self.reasoning_tokens += 1;
        } else if tok == self.think_open {
            self.in_think = true;
        }
    }

    pub fn sync(&mut self, generated: &[i32]) {
        for &tok in generated.get(self.synced..).unwrap_or_default() {
            self.observe(tok);
        }
        self.synced = self.synced.max(generated.len());
    }

    pub fn in_think(&self) -> bool {
        self.in_think
    }

    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    pub fn think_close(&self) -> i32 {
        self.think_close
    }

    pub fn remaining_before_limit(&self) -> Option<usize> {
        if !self.in_think {
            return None;
        }
        let limit = match (self.soft, self.hard) {
            (Some(s), Some(h)) => s.min(h),
            (Some(s), None) => s,
            (None, Some(h)) => h,
            (None, None) => return None,
        };
        Some(limit.saturating_sub(self.reasoning_tokens))
    }

    pub fn needs_sentence_check(&self) -> bool {
        self.in_think && self.soft.is_some_and(|s| self.reasoning_tokens >= s)
    }

    pub fn needs_sentence_check_next(&self) -> bool {
        self.in_think
            && self
                .soft
                .is_some_and(|s| self.reasoning_tokens.saturating_add(1) >= s)
    }

    pub fn should_close_think(&self, last_tok_text_ends_sentence: bool) -> bool {
        self.in_think
            && (self.hard.is_some_and(|h| self.reasoning_tokens >= h)
                || (last_tok_text_ends_sentence && self.soft.is_some_and(|s| self.reasoning_tokens >= s)))
    }
}

pub fn text_ends_sentence(text: &str) -> bool {
    text.contains('\n') || text.trim_end().ends_with(['.', '!', '?'])
}

pub fn single_stream_think_override(
    tracker: &mut Option<ThinkingBudgetTracker>,
    generated: &[i32],
    tok: i32,
    last_text: impl FnOnce(i32) -> String,
) -> (i32, bool) {
    let Some(t) = tracker.as_mut() else {
        return (tok, false);
    };
    t.sync(generated);
    let ends_sentence = t.needs_sentence_check()
        && generated.last().is_some_and(|&last| text_ends_sentence(&last_text(last)));
    if t.should_close_think(ends_sentence) {
        (t.think_close, true)
    } else {
        (tok, false)
    }
}

pub fn build_tool_call_drafter(
    ext: &GenerateRequestExt,
) -> Option<crate::tool_routing::ToolCallGrammarDrafter> {
    let tools: serde_json::Value = serde_json::from_str(ext.tools_json.as_deref()?).ok()?;
    let drafter = crate::tool_routing::ToolCallGrammarDrafter::from_openai_tools(&tools)?;
    match ext.contract.as_ref().and_then(|c| c.schema_hints.as_ref()) {
        Some(hints) => Some(drafter.with_schema_hints(hints)),
        None => Some(drafter),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuralLiteral {
    pub text: String,
    pub from_tool_call: bool,
}

pub fn propose_structural_literal(
    tool_grammar: Option<&crate::tool_routing::ToolCallGrammarDrafter>,
    json: Option<&JsonSchemaLookahead>,
    generated_text: &str,
) -> Option<StructuralLiteral> {
    if let Some(text) = tool_grammar.and_then(|g| g.propose_next_literal(generated_text)) {
        return Some(StructuralLiteral {
            text,
            from_tool_call: true,
        });
    }
    let after_think = generated_text
        .rfind("</think>")
        .map_or(generated_text, |idx| &generated_text[idx + "</think>".len()..]);
    json?.next_literal(after_think).map(|text| StructuralLiteral {
        text,
        from_tool_call: false,
    })
}

pub fn count_reasoning_tokens(
    prompt: &[i32],
    generated: &[i32],
    think_open: Option<i32>,
    think_close: Option<i32>,
) -> usize {
    let (Some(open), Some(close)) = (think_open, think_close) else {
        return 0;
    };
    let last_open = prompt.iter().rposition(|&t| t == open);
    let last_close = prompt.iter().rposition(|&t| t == close);
    let prompt_left_open = match (last_open, last_close) {
        (Some(o), Some(c)) => o > c,
        (Some(_), None) => true,
        _ => false,
    };
    let start = if prompt_left_open {
        0
    } else {
        match generated.iter().position(|&t| t == open) {
            Some(idx) => idx + 1,
            None => return 0,
        }
    };
    generated[start..]
        .iter()
        .position(|&t| t == close)
        .unwrap_or(generated.len() - start)
}

pub const VISION_PREPROCESS_VERSION: u32 = 1;
pub const DEFAULT_SESSION_CHECKPOINT_RAM_BYTES: usize = 8 * 1024 * 1024 * 1024;
pub const DEFAULT_VISION_CACHE_RAM_BYTES: usize = 1024 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionCachePolicy {
    pub tenant: Option<String>,
    pub run_id: Option<String>,
    pub allow_read: bool,
    pub write_ttl_secs: Option<u64>,
    pub run_generation: qwen4_cache::RunGeneration,
}

impl DeferredGdnReplayTracker {
    pub fn new(spec_slots: usize) -> Self {
        Self {
            pending_adv: vec![0; spec_slots],
            pending_bank: vec![0; spec_slots],
        }
    }

    pub fn prepare_round(&self, slots: &[usize]) -> (Vec<i32>, Vec<u8>, Vec<u8>) {
        let mut prev_adv = Vec::with_capacity(slots.len());
        let mut prev_bank = Vec::with_capacity(slots.len());
        let mut out_bank = Vec::with_capacity(slots.len());
        for &slot in slots {
            let adv = self.pending_adv.get(slot).copied().unwrap_or(0);
            let pb = self.pending_bank.get(slot).copied().unwrap_or(0);
            let ob = if adv > 0 { pb ^ 1 } else { pb };
            prev_adv.push(adv);
            prev_bank.push(pb);
            out_bank.push(ob);
        }
        (prev_adv, prev_bank, out_bank)
    }

    pub fn finish_round(
        &mut self,
        slots: &[usize],
        out_banks: &[u8],
        accepted: &[usize],
        k: usize,
        ssm_bank: &mut [u8],
    ) {
        for ((&slot, &ob), &n) in slots.iter().zip(out_banks).zip(accepted) {
            if n >= k {
                ssm_bank[slot] = flip_ssm_bank(ssm_bank[slot]);
                if let Some(p) = self.pending_adv.get_mut(slot) {
                    *p = 0;
                }
            } else {
                if let Some(p) = self.pending_adv.get_mut(slot) {
                    *p = n as i32;
                }
                if let Some(b) = self.pending_bank.get_mut(slot) {
                    *b = ob;
                }
            }
        }
    }

    pub fn finish_round_always_deferred(
        &mut self,
        slots: &[usize],
        out_banks: &[u8],
        accepted: &[usize],
    ) {
        for ((&slot, &ob), &n) in slots.iter().zip(out_banks).zip(accepted) {
            if let Some(p) = self.pending_adv.get_mut(slot) {
                *p = n as i32;
            }
            if let Some(b) = self.pending_bank.get_mut(slot) {
                *b = ob;
            }
        }
    }

    pub fn dirty_slots_in(&self, slots: &[usize]) -> Vec<(usize, i32, u8)> {
        slots
            .iter()
            .filter_map(|&slot| {
                let adv = self.pending_adv.get(slot).copied().unwrap_or(0);
                (adv > 0).then(|| (slot, adv, self.pending_bank.get(slot).copied().unwrap_or(0)))
            })
            .collect()
    }

    pub fn mark_flushed(&mut self, slots: &[usize], ssm_bank: &mut [u8]) {
        for &slot in slots {
            if self.pending_adv.get(slot).copied().unwrap_or(0) > 0 {
                ssm_bank[slot] = flip_ssm_bank(ssm_bank[slot]);
                self.pending_adv[slot] = 0;
            }
        }
    }

    pub fn clear_slot(&mut self, slot: usize) {
        if let Some(p) = self.pending_adv.get_mut(slot) {
            *p = 0;
        }
        if let Some(b) = self.pending_bank.get_mut(slot) {
            *b = 0;
        }
    }
}

pub fn should_use_uma_zero_copy_engram(unified_memory: bool, supports_host_numa_vmm: bool) -> bool {
    unified_memory && supports_host_numa_vmm
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dflash2TreeOutcome {
    Primary(Vec<i32>),
    AltBranch([i32; 2]),
}

pub fn select_dflash2_tree_alt_candidate(
    primary_d0: i32,
    topk_ids: &[i32],
    topk_probs: &[f32],
    greedy: bool,
    eos_ids: &[i32],
) -> Option<i32> {
    if topk_ids.len() < 2 {
        return None;
    }
    if greedy {
        for &cid in topk_ids {
            if cid >= 0 && cid != primary_d0 && !eos_ids.contains(&cid) {
                return Some(cid);
            }
        }
        return None;
    }
    let n = topk_ids.len().min(topk_probs.len());
    let mut p_primary = 0.0f32;
    let mut best_alt: Option<(i32, f32)> = None;
    for i in 0..n {
        let cid = topk_ids[i];
        let p = topk_probs[i];
        if cid == primary_d0 {
            p_primary = p;
        } else if cid >= 0 && !eos_ids.contains(&cid) && best_alt.is_none_or(|(_, bp)| p > bp) {
            best_alt = Some((cid, p));
        }
    }
    let (alt_id, p_alt) = best_alt?;
    if p_primary < 0.70 && p_alt >= 0.18 {
        Some(alt_id)
    } else {
        None
    }
}

pub fn build_dflash2_tree_plan(
    anchor: i32,
    primary_drafts: &[i32],
    alt_d0: i32,
    rope_pos: i32,
) -> Dflash2TreePlan {
    debug_assert!(primary_drafts.len() >= 6);
    Dflash2TreePlan {
        verify_tokens: [
            anchor,
            primary_drafts[0],
            primary_drafts[1],
            primary_drafts[2],
            primary_drafts[3],
            primary_drafts[4],
            primary_drafts[5],
            alt_d0,
        ],
        verify_pos: [
            rope_pos,
            rope_pos + 1,
            rope_pos + 2,
            rope_pos + 3,
            rope_pos + 4,
            rope_pos + 5,
            rope_pos + 6,
            rope_pos + 1,
        ],
        alt_token: alt_d0,
        primary_len: 6,
    }
}

pub fn engram_tree_verify_windows(prefix_tail: &[i32], verify_tokens: &[i32; 8]) -> [Vec<i32>; 8] {
    let mut primary = Vec::with_capacity(prefix_tail.len() + 7);
    primary.extend_from_slice(prefix_tail);
    primary.extend_from_slice(&verify_tokens[..7]);
    let mut alt_win = Vec::with_capacity(prefix_tail.len() + 2);
    alt_win.extend_from_slice(prefix_tail);
    alt_win.push(verify_tokens[0]);
    alt_win.push(verify_tokens[7]);
    let p = prefix_tail.len();
    let tail3 = |slice: &[i32]| -> Vec<i32> {
        let start = slice.len().saturating_sub(3);
        slice[start..].to_vec()
    };
    [
        tail3(&primary[..p + 1]),
        tail3(&primary[..p + 2]),
        tail3(&primary[..p + 3]),
        tail3(&primary[..p + 4]),
        tail3(&primary[..p + 5]),
        tail3(&primary[..p + 6]),
        tail3(&primary[..p + 7]),
        tail3(&alt_win),
    ]
}

pub fn verify_dflash2_tree_greedy(
    plan: &Dflash2TreePlan,
    target_argmax: &[i32; 8],
) -> Dflash2TreeOutcome {
    let t0 = target_argmax[0];
    if t0 != plan.verify_tokens[1] {
        if t0 == plan.alt_token {
            return Dflash2TreeOutcome::AltBranch([t0, target_argmax[7]]);
        }
        return Dflash2TreeOutcome::Primary(vec![t0]);
    }
    let mut out = Vec::with_capacity(7);
    out.push(t0);
    for (j, &tj) in target_argmax
        .iter()
        .enumerate()
        .take(plan.primary_len)
        .skip(1)
    {
        out.push(tj);
        if tj != plan.verify_tokens[j + 1] {
            return Dflash2TreeOutcome::Primary(out);
        }
    }
    out.push(target_argmax[plan.primary_len]);
    Dflash2TreeOutcome::Primary(out)
}

pub(in crate::gpu_engine) fn sample_discrete_pairs(dist: &[(i32, f32)], u: f32) -> i32 {
    let mut acc = 0.0f32;
    for &(id, p) in dist {
        acc += p;
        if u < acc {
            return id;
        }
    }
    dist.last().map_or(0, |&(id, _)| id)
}

pub fn verify_dflash2_tree_row0_stochastic(
    candidates: (i32, i32),
    p0: &[(i32, f32)],
    q0: &[(i32, f32)],
    p_alt: &[(i32, f32)],
    uniforms: [f32; 3],
) -> (i32, Option<i32>) {
    let (primary_d0, alt_d0) = candidates;
    let [u_acc, u_res, u_alt] = uniforms;
    let pt = p0.iter().find(|&&(id, _)| id == primary_d0).map_or(0.0, |&(_, p)| p);
    let qd = q0.iter().find(|&&(id, _)| id == primary_d0).map_or(0.0, |&(_, p)| p);
    if qd > 0.0 && (pt >= qd || u_acc * qd < pt) {
        return (primary_d0, None);
    }
    let mut res = Vec::with_capacity(p0.len());
    let mut sum = 0.0f32;
    for &(id, p) in p0 {
        let q = q0.iter().find(|&&(qid, _)| qid == id).map_or(0.0, |&(_, qp)| qp);
        let d = (p - q).max(0.0);
        if d > 0.0 {
            res.push((id, d));
            sum += d;
        }
    }
    let t_res = if sum > 0.0 {
        for (_, d) in &mut res {
            *d /= sum;
        }
        sample_discrete_pairs(&res, u_res)
    } else {
        sample_discrete_pairs(p0, u_res)
    };
    if t_res == alt_d0 && !p_alt.is_empty() {
        (t_res, Some(sample_discrete_pairs(p_alt, u_alt)))
    } else {
        (t_res, None)
    }
}

pub fn verify_dflash2_tree_stochastic(
    plan: &Dflash2TreePlan,
    target_dists: &[Vec<(i32, f32)>; 8],
    draft_dists: &[Vec<(i32, f32)>; 6],
    mut next_u01: impl FnMut() -> f32,
) -> Dflash2TreeOutcome {
    let (t0, alt_next) = verify_dflash2_tree_row0_stochastic(
        (plan.verify_tokens[1], plan.alt_token),
        &target_dists[0],
        &draft_dists[0],
        &target_dists[7],
        [next_u01(), next_u01(), next_u01()],
    );
    if let Some(t1) = alt_next {
        return Dflash2TreeOutcome::AltBranch([t0, t1]);
    }
    if t0 != plan.verify_tokens[1] {
        return Dflash2TreeOutcome::Primary(vec![t0]);
    }
    let mut out = Vec::with_capacity(7);
    out.push(t0);
    for j in 1..plan.primary_len {
        let d_tok = plan.verify_tokens[j + 1];
        let p_j = &target_dists[j];
        let q_j = &draft_dists[j];
        let pt = p_j.iter().find(|&&(id, _)| id == d_tok).map_or(0.0, |&(_, p)| p);
        let qd = q_j.iter().find(|&&(id, _)| id == d_tok).map_or(0.0, |&(_, p)| p);
        let u_acc = next_u01();
        if qd > 0.0 && (pt >= qd || u_acc * qd < pt) {
            out.push(d_tok);
        } else {
            let mut res = Vec::with_capacity(p_j.len());
            let mut sum = 0.0f32;
            for &(id, p) in p_j {
                let q = q_j.iter().find(|&&(qid, _)| qid == id).map_or(0.0, |&(_, qp)| qp);
                let d = (p - q).max(0.0);
                if d > 0.0 {
                    res.push((id, d));
                    sum += d;
                }
            }
            let t_res = if sum > 0.0 {
                for (_, d) in &mut res {
                    *d /= sum;
                }
                sample_discrete_pairs(&res, next_u01())
            } else {
                sample_discrete_pairs(p_j, next_u01())
            };
            out.push(t_res);
            return Dflash2TreeOutcome::Primary(out);
        }
    }
    out.push(sample_discrete_pairs(&target_dists[plan.primary_len], next_u01()));
    Dflash2TreeOutcome::Primary(out)
}

pub fn batched_short_prefill_max_tot(
    decoding: usize,
    prefill_chunk: usize,
    burst_mode: bool,
) -> usize {
    batched_short_prefill_max_tot_for_ramp(decoding, prefill_chunk, burst_mode, 0)
}

pub fn batched_short_prefill_max_tot_for_ramp(
    decoding: usize,
    prefill_chunk: usize,
    burst_mode: bool,
    pending_len: usize,
) -> usize {
    if decoding > 0 && burst_mode {
        prefill_chunk.min(512)
    } else if decoding >= 4 {
        if pending_len > 16 {
            prefill_chunk.min(4096)
        } else if decoding <= 8 && pending_len >= 2 {
            prefill_chunk.min(2048)
        } else if pending_len >= 8 {
            prefill_chunk.min(1024)
        } else {
            prefill_chunk.min(512)
        }
    } else if pending_len > 16 {
        prefill_chunk.min(4096)
    } else {
        prefill_chunk.min(2048)
    }
}

pub const fn mixed_short_prefill_cap_for_ramp(
    decoding: usize,
    burst_mode: bool,
    pending_len: usize,
) -> usize {
    if !burst_mode && pending_len >= 8 {
        4096
    } else if !burst_mode && decoding <= 8 && pending_len >= 2 {
        2048
    } else {
        512
    }
}

pub fn resolve_bg_first_chunk(
    decoding: usize,
    supports_mixed: bool,
    cadence_chunk: usize,
) -> usize {
    if decoding > 0 && supports_mixed {
        0
    } else {
        cadence_chunk
    }
}

pub fn can_fuse_mixed_bg_tail(
    end: usize,
    prompt_len: usize,
    has_ckpt_split: bool,
    has_static_split: bool,
    has_mm: bool,
    has_grammar: bool,
) -> bool {
    end == prompt_len && !has_ckpt_split && !has_static_split && !has_mm && !has_grammar
}

pub fn select_mixed_short_prefill_indices(
    pending_lens_and_eligible: &[(usize, bool)],
    decoding: usize,
    max_batch: usize,
    max_prompt_len: usize,
    max_total_tokens: usize,
) -> Vec<usize> {
    if decoding == 0 || max_batch == 0 || pending_lens_and_eligible.is_empty() {
        return Vec::new();
    }
    let budget = max_total_tokens.saturating_sub(decoding);
    if budget == 0 {
        return Vec::new();
    }
    let mut selected = Vec::new();
    let mut tot = 0usize;
    for (idx, &(len, eligible)) in pending_lens_and_eligible.iter().enumerate() {
        if selected.len() >= max_batch {
            break;
        }
        if !eligible || len == 0 || len > max_prompt_len {
            continue;
        }
        if tot + len > budget {
            if selected.is_empty() {
                continue;
            }
            break;
        }
        tot += len;
        selected.push(idx);
    }
    selected
}

pub fn resolve_short_admission_limit(
    decoding: usize,
    prefill_burst_active: bool,
    prefill_chunk: usize,
    bg_chunk: usize,
    supports_mixed: bool,
) -> usize {
    if decoding > 0 && supports_mixed {
        bg_chunk
    } else if prefill_burst_active {
        prefill_chunk
    } else {
        bg_chunk
    }
}

pub const MAX_BATCHED_SHORT_PREFILL: usize = 64;

pub const MAX_BATCHED_SHORT_PROMPT_LEN: usize = 512;

pub fn select_batched_short_prefill_indices(
    pending_lens_and_eligible: &[(usize, bool)],
    _decoding: usize,
    max_batch: usize,
    max_prompt_len: usize,
    max_total_tokens: usize,
) -> Vec<usize> {
    if max_batch < 2 || max_total_tokens == 0 {
        return Vec::new();
    }
    let mut selected = Vec::with_capacity(max_batch);
    let mut total = 0usize;
    for (idx, &(len, eligible)) in pending_lens_and_eligible.iter().enumerate() {
        if !eligible || len == 0 || len > max_prompt_len {
            continue;
        }
        if total + len > max_total_tokens {
            continue;
        }
        selected.push(idx);
        total += len;
        if selected.len() >= max_batch {
            break;
        }
    }
    if selected.len() < 2 {
        selected.clear();
    }
    selected
}

pub fn batched_prefill_row_slices(lens: &[usize]) -> (Vec<(usize, usize)>, usize, Vec<usize>) {
    let mut slices = Vec::with_capacity(lens.len());
    let mut last_rows = Vec::with_capacity(lens.len());
    let mut off = 0usize;
    for &len in lens {
        slices.push((off, len));
        last_rows.push(off + len.saturating_sub(1));
        off += len;
    }
    (slices, off, last_rows)
}

#[derive(Debug, Default)]
pub struct MappedSlicePacker {
    pub(in crate::gpu_engine) dst_ptrs: Vec<u64>,
    pub(in crate::gpu_engine) src_offs: Vec<u32>,
    pub(in crate::gpu_engine) byte_lens: Vec<u32>,
    pub(in crate::gpu_engine) cursor: usize,
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_gpu_mtp_greedy_verify(
    sampling: &SamplingParams,
    has_argmax_kernels: bool,
    has_verify_kernel: bool,
) -> bool {
    has_verify_kernel && can_use_gpu_greedy_argmax(sampling, has_argmax_kernels)
}

#[cfg(any(feature = "cuda", test))]
#[inline]
pub(in crate::gpu_engine) fn should_use_v10_mtp_fc_add_hc_b1(sync_b: usize, has_b1: bool) -> bool {
    sync_b == 1 && has_b1
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const MTP_CTRL_BYTES: usize = 12;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const MTP_CTRL_TOK_BYTE_OFF: usize = 0;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const MTP_CTRL_ROPE_POS_BYTE_OFF: usize = 4;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const MTP_CTRL_KV_POS_BYTE_OFF: usize = 8;

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn pack_mtp_ctrl(tok_id: i32, rope_pos: i32, kv_pos: i32) -> [u8; MTP_CTRL_BYTES] {
    let mut out = [0u8; MTP_CTRL_BYTES];
    out[0..4].copy_from_slice(&tok_id.to_le_bytes());
    out[4..8].copy_from_slice(&rope_pos.to_le_bytes());
    out[8..12].copy_from_slice(&kv_pos.to_le_bytes());
    out
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_mtp_draft_graph(
    use_cuda_graphs: bool,
    kv_dtype: KvCacheDType,
    has_fp8_devpos_kernels: bool,
    gpu_greedy_argmax: bool,
) -> bool {
    use_cuda_graphs
        && kv_dtype == KvCacheDType::FP8E4M3
        && has_fp8_devpos_kernels
        && gpu_greedy_argmax
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_mtp_sync_graph(
    use_cuda_graphs: bool,
    kv_dtype: KvCacheDType,
    has_fp8_devpos_kernels: bool,
    gpu_greedy_argmax: bool,
    sync_b: usize,
) -> bool {
    (1..=MAX_DECODE_BATCH).contains(&sync_b)
        && can_use_mtp_draft_graph(
            use_cuda_graphs,
            kv_dtype,
            has_fp8_devpos_kernels,
            gpu_greedy_argmax,
        )
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn v14_round_from_plan(
    plan: &crate::tool_routing::V14DraftPlan,
    max_total_drafts: usize,
    max_mtp_k: usize,
) -> V14Round {
    let cap = max_total_drafts.min(MAX_VERIFY_DRAFTS);
    let prose = plan.draft_tokens.is_empty() && plan.mtp_budget > 0;
    let (target_batch_b, mtp_budget) = if prose {
        (1 + max_mtp_k, max_mtp_k)
    } else {
        (plan.target_batch_b, plan.mtp_budget)
    };
    let max_drafts = target_batch_b.saturating_sub(1).min(cap);
    let deterministic: Vec<i32> = plan.draft_tokens.iter().copied().take(max_drafts).collect();
    let room = max_drafts.saturating_sub(deterministic.len());
    let mtp_steps = if mtp_budget == 0 {
        0
    } else {
        mtp_budget.min(max_mtp_k).min(room.max(1)).min(cap)
    };
    V14Round {
        skip_mtp: mtp_steps == 0,
        deterministic,
        mtp_steps,
        max_drafts,
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn combine_v14_drafts(deterministic: &[i32], mtp: &[i32], max_drafts: usize) -> Vec<i32> {
    let d = deterministic.len();
    let mut out: Vec<i32> = if d == 0 || (mtp.len() > d && mtp.starts_with(deterministic)) {
        mtp.to_vec()
    } else {
        deterministic.to_vec()
    };
    out.truncate(max_drafts.min(MAX_VERIFY_DRAFTS));
    out
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn v14_point_mass_mask(det_len: usize, mtp_end: usize, total: usize) -> u8 {
    (0..total.min(MAX_VERIFY_DRAFTS))
        .filter(|&j| j < det_len || j >= mtp_end)
        .fold(0u8, |m, j| m | (1u8 << j))
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn host_round_rec(
    epoch: std::time::Instant,
    begin: std::time::Instant,
    end: std::time::Instant,
    verify_b: usize,
    drafted: usize,
    accepted: usize,
    mtp_skipped: bool,
) -> crate::telemetry::HostRoundRec {
    let ns = |t: std::time::Instant| t.saturating_duration_since(epoch).as_nanos() as u64;
    crate::telemetry::HostRoundRec {
        begin_ns: ns(begin),
        end_ns: ns(end),
        verify_b: verify_b as u32,
        drafted: drafted as u32,
        accepted: accepted as u32,
        emitted: accepted as u32 + 1,
        mtp_skipped,
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const MTP_NUM_ACCEPTED_BYTE_OFF: usize = MAX_DECODE_BATCH * 4;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const MTP_VERIFY_READBACK_BYTES: usize = MTP_NUM_ACCEPTED_BYTE_OFF + 4;

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn parse_mtp_verify_readback(raw: &[u8], k_drafts: usize) -> ([i32; MAX_DECODE_BATCH], usize) {
    let word = |off: usize| i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
    let mut ids = [0i32; MAX_DECODE_BATCH];
    for (i, slot) in ids.iter_mut().take(k_drafts + 1).enumerate() {
        *slot = word(i * 4);
    }
    let n = word(MTP_NUM_ACCEPTED_BYTE_OFF).clamp(1, (k_drafts + 1) as i32) as usize;
    (ids, n)
}

pub fn concurrent_decode_graph_bucket(c: usize, b_cliff: usize, max_slots: usize) -> Option<usize> {
    if c == 0 || c > max_slots {
        return None;
    }
    const BUCKETS: [usize; 10] = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64];
    for &b in &BUCKETS {
        if b < c || b > max_slots {
            continue;
        }
        if c <= b_cliff && b > b_cliff {
            return Some(c);
        }
        return Some(b);
    }
    Some(c)
}

pub const CONCURRENT_SPEC_GRAPH_CACHE_MAX: usize = 128;
pub const CONCURRENT_SPEC_GRAPH_STAGES: usize = 4;

pub type ConcurrentSpecGraphKey = (usize, usize, bool, bool, usize);

pub fn concurrent_spec_graph_key(
    c: usize,
    k: usize,
    ple_active: bool,
    w4a4_moe: bool,
    splits: usize,
) -> ConcurrentSpecGraphKey {
    (c, k, ple_active, w4a4_moe, splits)
}

pub const fn spec_graph_min_warm_rounds(c: usize) -> u32 {
    if c.is_power_of_two() || c <= 8 {
        1
    } else {
        4
    }
}

pub fn should_use_concurrent_spec_graph(
    enabled: bool,
    cuda_graphs: bool,
    profiling_layers: bool,
    warm_seen: bool,
) -> bool {
    enabled && cuda_graphs && !profiling_layers && warm_seen
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecGraphAction {
    Eager,
    Capture,
    Replay,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) struct SpecGraphCache<G> {
    pub(in crate::gpu_engine) graphs: Vec<(ConcurrentSpecGraphKey, G, u64)>,
    pub(in crate::gpu_engine) warm: std::collections::HashMap<ConcurrentSpecGraphKey, u32>,
    pub(in crate::gpu_engine) failed: std::collections::HashSet<ConcurrentSpecGraphKey>,
    pub(in crate::gpu_engine) stage2_failed: std::collections::HashSet<ConcurrentSpecGraphKey>,
    pub(in crate::gpu_engine) tick: u64,
}

#[cfg(any(feature = "cuda", test))]
impl<G> Default for SpecGraphCache<G> {
    fn default() -> Self {
        Self {
            graphs: Vec::new(),
            warm: std::collections::HashMap::new(),
            failed: std::collections::HashSet::new(),
            stage2_failed: std::collections::HashSet::new(),
            tick: 0,
        }
    }
}

#[cfg(any(feature = "cuda", test))]
impl<G> SpecGraphCache<G> {
    pub(crate) fn action(
        &mut self,
        key: ConcurrentSpecGraphKey,
        enabled: bool,
        cuda_graphs: bool,
        profiling_layers: bool,
    ) -> SpecGraphAction {
        let count = self.warm.entry(key).or_insert(0);
        let prev = *count;
        *count = prev.saturating_add(1);
        let warm_seen = prev >= spec_graph_min_warm_rounds(key.0);
        if !should_use_concurrent_spec_graph(enabled, cuda_graphs, profiling_layers, warm_seen)
            || self.failed.contains(&key)
        {
            return SpecGraphAction::Eager;
        }
        self.tick += 1;
        match self.graphs.iter_mut().find(|e| e.0 == key) {
            Some(entry) => {
                entry.2 = self.tick;
                SpecGraphAction::Replay
            }
            None => SpecGraphAction::Capture,
        }
    }

    pub(crate) fn insert(&mut self, key: ConcurrentSpecGraphKey, graph: G) -> bool {
        self.tick += 1;
        self.graphs.retain(|e| e.0 != key);
        let lru = (self.graphs.len() >= CONCURRENT_SPEC_GRAPH_CACHE_MAX)
            .then(|| self.graphs.iter().enumerate().min_by_key(|(_, e)| e.2).map(|(i, _)| i))
            .flatten();
        if let Some(lru) = lru {
            self.graphs.swap_remove(lru);
        }
        self.graphs.push((key, graph, self.tick));
        lru.is_some()
    }

    pub(crate) fn get(&self, key: ConcurrentSpecGraphKey) -> Option<&G> {
        self.graphs.iter().find(|e| e.0 == key).map(|e| &e.1)
    }

    pub(crate) fn get_mut(&mut self, key: ConcurrentSpecGraphKey) -> Option<&mut G> {
        self.graphs.iter_mut().find(|e| e.0 == key).map(|e| &mut e.1)
    }

    pub(crate) fn mark_failed(&mut self, key: ConcurrentSpecGraphKey) {
        self.failed.insert(key);
        self.graphs.retain(|e| e.0 != key);
    }

    pub(crate) fn mark_stage2_failed(&mut self, key: ConcurrentSpecGraphKey) {
        self.stage2_failed.insert(key);
    }

    pub(crate) fn is_stage2_failed(&self, key: ConcurrentSpecGraphKey) -> bool {
        self.stage2_failed.contains(&key)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.graphs.len()
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecStageExec {
    MaskedEager,
    Replay,
    Capture,
    Eager,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn plan_spec_stage_exec(
    action: SpecGraphAction,
    stage: usize,
    has_cached_stage: bool,
    masked_round: bool,
    capture_ok: bool,
    stage2_failed: bool,
) -> SpecStageExec {
    if stage == 2 && masked_round {
        return SpecStageExec::MaskedEager;
    }
    match action {
        SpecGraphAction::Replay => {
            if has_cached_stage {
                SpecStageExec::Replay
            } else if stage == 2 && capture_ok && !stage2_failed {
                SpecStageExec::Capture
            } else {
                SpecStageExec::Eager
            }
        }
        SpecGraphAction::Capture => {
            if capture_ok && !(stage == 2 && stage2_failed) {
                SpecStageExec::Capture
            } else {
                SpecStageExec::Eager
            }
        }
        SpecGraphAction::Eager => SpecStageExec::Eager,
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn spec_round_capture_complete(
    present: [bool; CONCURRENT_SPEC_GRAPH_STAGES],
    masked_round: bool,
) -> bool {
    present[0] && present[1] && present[3] && (masked_round || present[2])
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecVerifyStage {
    RecordBeforeVerify,
    VerifyLayer0,
    EngramUploadMain,
    EngramUploadSide,
    WaitEngram,
    VerifyRest,
    RecordAfterForward,
    LmHeadVerify,
    RecordAfterLmhead,
    Rollback,
    RecordAfterRollback,
}

#[cfg(any(feature = "cuda", test))]
impl SpecVerifyStage {
    pub(crate) fn graph_stage(self) -> Option<usize> {
        match self {
            Self::VerifyLayer0 => Some(0),
            Self::VerifyRest => Some(1),
            Self::LmHeadVerify => Some(2),
            Self::Rollback => Some(3),
            _ => None,
        }
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn concurrent_spec_verify_plan(ple_active: bool, engram_stream: bool) -> Vec<SpecVerifyStage> {
    use SpecVerifyStage as S;
    let mut plan = vec![S::RecordBeforeVerify, S::VerifyLayer0];
    match (ple_active, engram_stream) {
        (false, _) => {}
        (true, true) => plan.extend([S::EngramUploadSide, S::WaitEngram]),
        (true, false) => plan.push(S::EngramUploadMain),
    }
    plan.extend([
        S::VerifyRest,
        S::RecordAfterForward,
        S::LmHeadVerify,
        S::RecordAfterLmhead,
        S::Rollback,
        S::RecordAfterRollback,
    ]);
    plan
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const CONCURRENT_PLE_PTR_TABLE_BYTES: usize = qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS * 8;

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn concurrent_graph_reusable(
    captured_ple_states: &[u64],
    current_ple_states: &[u64],
    ple_ptrs_indirect: bool,
) -> bool {
    if ple_ptrs_indirect {
        captured_ple_states.len() == current_ple_states.len()
    } else {
        captured_ple_states == current_ple_states
    }
}

pub const DFLASH2_NUM_LAYERS: usize = 5;
pub const DFLASH2_BLOCK_SIZE: usize = 8;
pub const DFLASH2_MAX_DRAFTS: usize = DFLASH2_BLOCK_SIZE - 1;
pub const DFLASH2_MASK_TOKEN_ID: i32 = 248_077;
pub const DFLASH2_TARGET_LAYER_IDS: [usize; DFLASH2_NUM_LAYERS] = [19, 23, 27, 31, 35];
pub const DFLASH2_SLIDING_WINDOW: usize = 2048;
pub const DFLASH2_HIDDEN: usize = 2048;
pub const DFLASH2_INTERMEDIATE: usize = 6144;
pub const DFLASH2_NUM_Q_HEADS: usize = 16;
pub const DFLASH2_NUM_KV_HEADS: usize = 2;
pub const DFLASH2_HEAD_DIM: usize = 128;
pub const DFLASH2_SELECTOR_RANK: usize = 256;
pub const DFLASH2_SELECTOR_TOP_K: usize = 16;
pub const DFLASH2_TAP_ROW_ELEMS: usize = DFLASH2_NUM_LAYERS * DFLASH2_HIDDEN;
pub const DFLASH2_QKV_ROWS: usize =
    (DFLASH2_NUM_Q_HEADS + 2 * DFLASH2_NUM_KV_HEADS) * DFLASH2_HEAD_DIM;
pub const DFLASH2_KV_ROWS: usize = 2 * DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM;
pub const DFLASH2_KV_PROJ_BYTE_OFF: usize = DFLASH2_HIDDEN * DFLASH2_HIDDEN * 2;
pub const DFLASH2_RING_KV_LAYER_BYTES: usize =
    DFLASH2_SLIDING_WINDOW * DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM * 2;
pub const DFLASH2_SPLITKV_SPLITS: usize = 4;
pub const DFLASH2_SPLITKV_OUT_F32S: usize =
    DFLASH2_BLOCK_SIZE * DFLASH2_NUM_Q_HEADS * V21_DFLASH2_SPLITKV_SPLITS * DFLASH2_HEAD_DIM;
pub const DFLASH2_SPLITKV_ML_F32S: usize =
    DFLASH2_BLOCK_SIZE * DFLASH2_NUM_Q_HEADS * V21_DFLASH2_SPLITKV_SPLITS;
pub const DEFAULT_DFLASH2_DRAFT_LEN: usize = DFLASH2_MAX_DRAFTS;
pub const DEFAULT_CUBLASLT_MIN_B: i32 = 16;
pub const CUBLASLT_PAD_Y_MAX_N: usize = 16_384;
pub const CUBLASLT_PAD_Y_BYTES: usize = 16 * CUBLASLT_PAD_Y_MAX_N * 4;
pub const PROFILE_COMPONENT_BATCHES: [usize; 3] = [2, 4, 8];

#[derive(Debug, Clone, PartialEq)]
pub struct Dflash2Config {
    pub target_layer_ids: [usize; DFLASH2_NUM_LAYERS],
    pub mask_token_id: i32,
    pub block_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

impl Dflash2Config {
    pub fn load(dir: &std::path::Path) -> anyhow::Result<Self> {
        let path = dir.join("config.json");
        let raw = std::fs::read_to_string(&path)
            .map_err(|err| anyhow::anyhow!("read {}: {err}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> anyhow::Result<Self> {
        let v: serde_json::Value = serde_json::from_str(raw)
            .map_err(|err| anyhow::anyhow!("parse DFlash2 config.json: {err}"))?;
        let uint = |ptr: &str| -> anyhow::Result<u64> {
            v.pointer(ptr)
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| anyhow::anyhow!("DFlash2 config is missing integer `{ptr}`"))
        };
        let expect = |ptr: &str, want: u64| -> anyhow::Result<u64> {
            let got = uint(ptr)?;
            if got != want {
                anyhow::bail!("DFlash2 config `{ptr}` = {got}, expected {want}");
            }
            Ok(got)
        };
        expect("/num_hidden_layers", DFLASH2_NUM_LAYERS as u64)?;
        expect("/hidden_size", DFLASH2_HIDDEN as u64)?;
        expect("/intermediate_size", DFLASH2_INTERMEDIATE as u64)?;
        expect("/num_attention_heads", DFLASH2_NUM_Q_HEADS as u64)?;
        expect("/num_key_value_heads", DFLASH2_NUM_KV_HEADS as u64)?;
        expect("/head_dim", DFLASH2_HEAD_DIM as u64)?;
        expect("/sliding_window", DFLASH2_SLIDING_WINDOW as u64)?;
        if v.pointer("/is_causal").and_then(serde_json::Value::as_bool) != Some(true) {
            anyhow::bail!("DFlash2 config `/is_causal` must be true");
        }
        let block_size = expect("/dflash_config/block_size", DFLASH2_BLOCK_SIZE as u64)?;
        let mask = expect("/dflash_config/mask_token_id", DFLASH2_MASK_TOKEN_ID as u64)?;
        expect("/dflash_config/selector_rank", DFLASH2_SELECTOR_RANK as u64)?;
        expect("/dflash_config/selector_top_k", DFLASH2_SELECTOR_TOP_K as u64)?;
        let ids: Option<Vec<usize>> = v
            .pointer("/dflash_config/target_layer_ids")
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|x| x.as_u64().map(|n| n as usize))
                    .collect::<Option<Vec<usize>>>()
            })
            .unwrap_or(None);
        if ids.as_deref() != Some(&DFLASH2_TARGET_LAYER_IDS[..]) {
            anyhow::bail!(
                "DFlash2 config `/dflash_config/target_layer_ids` = {ids:?}, expected {DFLASH2_TARGET_LAYER_IDS:?}"
            );
        }
        let float = |ptr: &str, default: f64| {
            v.pointer(ptr)
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(default) as f32
        };
        Ok(Self {
            target_layer_ids: DFLASH2_TARGET_LAYER_IDS,
            mask_token_id: mask as i32,
            block_size: block_size as usize,
            rms_norm_eps: float("/rms_norm_eps", 1e-6),
            rope_theta: float("/rope_theta", 1e7),
        })
    }
}

pub fn dflash2_tap_index_for_layer(layer_idx: usize) -> Option<usize> {
    DFLASH2_TARGET_LAYER_IDS
        .iter()
        .position(|&t| t + 1 == layer_idx)
}

pub fn dflash2_tensor_specs() -> Vec<(String, Vec<usize>)> {
    let h = DFLASH2_HIDDEN;
    let mut v: Vec<(String, Vec<usize>)> = vec![
        ("fc.weight".into(), vec![h, DFLASH2_TAP_ROW_ELEMS]),
        ("hidden_norm.weight".into(), vec![h]),
        ("norm.weight".into(), vec![h]),
        (
            "candidate_selector.hidden_projection.weight".into(),
            vec![DFLASH2_SELECTOR_RANK, h],
        ),
        (
            "candidate_selector.predecessor_codebook".into(),
            vec![qwen4_core::VOCAB_SIZE, DFLASH2_SELECTOR_RANK],
        ),
        (
            "candidate_selector.successor_codebook".into(),
            vec![qwen4_core::VOCAB_SIZE, DFLASH2_SELECTOR_RANK],
        ),
    ];
    let kv = DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM;
    for l in 0..DFLASH2_NUM_LAYERS {
        let p = format!("layers.{l}");
        v.extend([
            (format!("{p}.input_layernorm.weight"), vec![h]),
            (format!("{p}.post_attention_layernorm.weight"), vec![h]),
            (format!("{p}.attention_conv.base_kernel"), vec![2, 2, h]),
            (format!("{p}.attention_conv.kernel_projection.weight"), vec![512, h]),
            (format!("{p}.mlp_conv.base_kernel"), vec![2, 2, h]),
            (format!("{p}.mlp_conv.kernel_projection.weight"), vec![512, h]),
            (format!("{p}.self_attn.q_norm.weight"), vec![DFLASH2_HEAD_DIM]),
            (format!("{p}.self_attn.k_norm.weight"), vec![DFLASH2_HEAD_DIM]),
            (format!("{p}.self_attn.q_proj.weight"), vec![h, h]),
            (format!("{p}.self_attn.k_proj.weight"), vec![kv, h]),
            (format!("{p}.self_attn.v_proj.weight"), vec![kv, h]),
            (format!("{p}.self_attn.o_proj.weight"), vec![h, h]),
            (format!("{p}.mlp.gate_proj.weight"), vec![DFLASH2_INTERMEDIATE, h]),
            (format!("{p}.mlp.up_proj.weight"), vec![DFLASH2_INTERMEDIATE, h]),
            (format!("{p}.mlp.down_proj.weight"), vec![h, DFLASH2_INTERMEDIATE]),
        ]);
    }
    v
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dflash2LayerOffsets {
    pub input_norm: usize,
    pub post_attn_norm: usize,
    pub attn_conv_base: usize,
    pub attn_conv_proj: usize,
    pub mlp_conv_base: usize,
    pub mlp_conv_proj: usize,
    pub q_norm: usize,
    pub k_norm: usize,
    pub qkv_proj: usize,
    pub kv_proj: usize,
    pub o_proj: usize,
    pub gate_up_proj: usize,
    pub down_proj: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dflash2Copy {
    pub name: String,
    pub dst: usize,
    pub bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dflash2Layout {
    pub total_bytes: usize,
    pub fc: usize,
    pub hidden_norm: usize,
    pub norm: usize,
    pub hidden_proj: usize,
    pub pred_codebook: usize,
    pub succ_codebook: usize,
    pub layers: [Dflash2LayerOffsets; DFLASH2_NUM_LAYERS],
    pub copies: Vec<Dflash2Copy>,
}

pub fn plan_dflash2_layout<F>(meta: F) -> anyhow::Result<Dflash2Layout>
where
    F: Fn(&str) -> Option<(qwen4_core::DType, Vec<usize>)>,
{
    let mut copies = Vec::with_capacity(81);
    let mut at: std::collections::HashMap<String, usize> =
        std::collections::HashMap::with_capacity(81);
    let mut cursor = 0usize;
    for (name, shape) in dflash2_tensor_specs() {
        let (dtype, got) =
            meta(&name).ok_or_else(|| anyhow::anyhow!("DFlash2 tensor `{name}` is missing"))?;
        if dtype != qwen4_core::DType::BF16 {
            anyhow::bail!("DFlash2 tensor `{name}` is {dtype:?}, expected BF16");
        }
        if got != shape {
            anyhow::bail!("DFlash2 tensor `{name}` has shape {got:?}, expected {shape:?}");
        }
        let bytes = shape.iter().product::<usize>() * 2;
        at.insert(name.clone(), cursor);
        copies.push(Dflash2Copy {
            name,
            dst: cursor,
            bytes,
        });
        cursor += bytes;
    }
    let off = |name: &str| at[name];
    let layers = std::array::from_fn(|l| {
        let p = format!("layers.{l}");
        let qkv = off(&format!("{p}.self_attn.q_proj.weight"));
        Dflash2LayerOffsets {
            input_norm: off(&format!("{p}.input_layernorm.weight")),
            post_attn_norm: off(&format!("{p}.post_attention_layernorm.weight")),
            attn_conv_base: off(&format!("{p}.attention_conv.base_kernel")),
            attn_conv_proj: off(&format!("{p}.attention_conv.kernel_projection.weight")),
            mlp_conv_base: off(&format!("{p}.mlp_conv.base_kernel")),
            mlp_conv_proj: off(&format!("{p}.mlp_conv.kernel_projection.weight")),
            q_norm: off(&format!("{p}.self_attn.q_norm.weight")),
            k_norm: off(&format!("{p}.self_attn.k_norm.weight")),
            qkv_proj: qkv,
            kv_proj: off(&format!("{p}.self_attn.k_proj.weight")),
            o_proj: off(&format!("{p}.self_attn.o_proj.weight")),
            gate_up_proj: off(&format!("{p}.mlp.gate_proj.weight")),
            down_proj: off(&format!("{p}.mlp.down_proj.weight")),
        }
    });
    Ok(Dflash2Layout {
        total_bytes: cursor,
        fc: off("fc.weight"),
        hidden_norm: off("hidden_norm.weight"),
        norm: off("norm.weight"),
        hidden_proj: off("candidate_selector.hidden_projection.weight"),
        pred_codebook: off("candidate_selector.predecessor_codebook"),
        succ_codebook: off("candidate_selector.successor_codebook"),
        layers,
        copies,
    })
}

pub fn dflash2_ring_kv_bytes() -> usize {
    DFLASH2_NUM_LAYERS * 2 * DFLASH2_RING_KV_LAYER_BYTES
}

pub fn dflash2_taps_bytes(max_tap_b: usize) -> usize {
    max_tap_b.max(DFLASH2_BLOCK_SIZE) * DFLASH2_TAP_ROW_ELEMS * 2
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dflash2IngestRange {
    pub row_offset: usize,
    pub start_pos: usize,
    pub count: usize,
}

pub fn dflash2_ingest_range(
    start_pos: usize,
    count: usize,
    seq_end: usize,
    window: usize,
) -> Option<Dflash2IngestRange> {
    let end = start_pos + count;
    let first = start_pos.max(seq_end.saturating_sub(window));
    (first < end).then(|| Dflash2IngestRange {
        row_offset: first - start_pos,
        start_pos: first,
        count: end - first,
    })
}

pub fn dflash2_gemv_chunks(count: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..count)
        .step_by(DFLASH2_BLOCK_SIZE)
        .map(move |off| (off, (count - off).min(DFLASH2_BLOCK_SIZE)))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dflash2Coverage {
    pub from: usize,
    pub end: usize,
}

impl Dflash2Coverage {
    pub fn advance(&mut self, start: usize, count: usize) {
        if count == 0 {
            return;
        }
        if start > self.end || start < self.from {
            self.from = start;
        }
        self.end = start + count;
    }

    pub fn is_valid(&self, window: usize, cur_pos: usize) -> bool {
        self.end == cur_pos && self.from <= self.end.saturating_sub(window)
    }

    pub fn is_partial_valid(&self, cur_pos: usize) -> bool {
        self.end == cur_pos && self.from < self.end
    }

    pub fn ctx_from(&self, window: usize, cur_pos: usize) -> usize {
        self.from.max(cur_pos.saturating_sub(window))
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

pub fn coalesce_spec_ingest_runs(tap_rows: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (dst, &src) in tap_rows.iter().enumerate() {
        if let Some(last) = runs.last_mut()
            && last.0 + last.2 == src
            && last.1 + last.2 == dst
        {
            last.2 += 1;
        } else {
            runs.push((src, dst, 1));
        }
    }
    runs
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn should_ingest_concurrent_ring_row(
    slot: usize,
    spec_slots: usize,
    coverage: Option<Dflash2Coverage>,
    pos: usize,
    allow_partial_ring: bool,
) -> bool {
    let Some(cov) = coverage else {
        return false;
    };
    slot < spec_slots && (allow_partial_ring || cov.end == pos)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dflash2RingKey {
    pub len: usize,
    pub digest: [u8; 32],
}

impl Dflash2RingKey {
    pub fn new(tokens: &[i32]) -> Self {
        Self::for_prefix(tokens, &[], &[]).expect("a text-only prefix is always well formed")
    }

    pub fn for_prefix(
        tokens: &[i32],
        image_hashes: &[(usize, [u8; 32])],
        mrope_positions: &[[i32; 3]],
    ) -> Option<Self> {
        let n = tokens.len();
        let images: Vec<(usize, [u8; 32])> =
            image_hashes.iter().filter(|(pos, _)| *pos < n).copied().collect();
        let mrope = &mrope_positions[..n.min(mrope_positions.len())];
        let key = qwen4_cache::ttl_session_cache::PrefixKeyInput {
            tenant_salt: b"perence.dflash2.ring",
            weights_fingerprint: 0,
            token_ids: tokens,
            image_hashes: &images,
            mrope_positions: mrope,
        }
        .key()
        .ok()?;
        Some(Self {
            len: n,
            digest: key.0,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Dflash2RingScope {
    ToolBank,
    StaticPrefix { tenant: Option<String> },
    Session { tenant: Option<String>, run: String },
}

impl Dflash2RingScope {
    pub fn owner_tenant(&self) -> Option<&str> {
        match self {
            Self::ToolBank => None,
            Self::StaticPrefix { tenant } | Self::Session { tenant, .. } => tenant.as_deref(),
        }
    }

    pub fn owner_run(&self) -> Option<&str> {
        match self {
            Self::Session { run, .. } => Some(run),
            Self::ToolBank | Self::StaticPrefix { .. } => None,
        }
    }

    pub fn is_run(&self, tenant_id: &str, run_id: &str) -> bool {
        matches!(self, Self::Session { tenant, run }
            if run == run_id && tenant.as_deref().unwrap_or("") == tenant_id)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Dflash2RingId {
    pub key: Dflash2RingKey,
    pub scope: Dflash2RingScope,
}

pub fn dflash2_tool_bank_ring_id(tokens: &[i32]) -> Dflash2RingId {
    Dflash2RingId {
        key: Dflash2RingKey::new(tokens),
        scope: Dflash2RingScope::ToolBank,
    }
}

pub fn dflash2_static_prefix_ring_id(tenant: Option<&str>, tokens: &[i32]) -> Dflash2RingId {
    Dflash2RingId {
        key: Dflash2RingKey::new(tokens),
        scope: Dflash2RingScope::StaticPrefix {
            tenant: tenant.map(str::to_owned),
        },
    }
}

pub fn dflash2_session_ring_id(
    contract: &crate::tool_routing::RequestContract,
    tokens: &[i32],
    image_hashes: &[(usize, [u8; 32])],
    mrope_positions: &[[i32; 3]],
) -> Option<Dflash2RingId> {
    Some(Dflash2RingId {
        key: Dflash2RingKey::for_prefix(tokens, image_hashes, mrope_positions)?,
        scope: Dflash2RingScope::Session {
            tenant: contract.tenant_id.clone(),
            run: contract.run_id.clone()?,
        },
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dflash2RingWrite {
    pub id: Dflash2RingId,
    pub allow_host_spill: bool,
    pub expires_at: Option<std::time::Instant>,
    pub run_claims: Vec<String>,
}

pub fn dflash2_session_ring_write(
    fence: &qwen4_cache::RunDeletionFence,
    contract: &crate::tool_routing::RequestContract,
    blind: bool,
    tokens: &[i32],
    image_hashes: &[(usize, [u8; 32])],
    mrope_positions: &[[i32; 3]],
    now: std::time::Instant,
) -> Option<Dflash2RingWrite> {
    if blind || contract.zdr || contract.cache_ttl_secs == 0 {
        return None;
    }
    if let (Some(tenant), Some(run_id)) = (contract.tenant_id.as_deref(), contract.run_id.as_deref())
        && !fence.admits(tenant, run_id, contract.run_generation)
    {
        return None;
    }
    Some(Dflash2RingWrite {
        id: dflash2_session_ring_id(contract, tokens, image_hashes, mrope_positions)?,
        allow_host_spill: true,
        expires_at: Some(now + std::time::Duration::from_secs(contract.cache_ttl_secs)),
        run_claims: Vec::new(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dflash2RingEntry {
    pub id: Dflash2RingId,
    pub coverage: Dflash2Coverage,
    pub allow_host_spill: bool,
    pub expires_at: Option<std::time::Instant>,
    pub run_claims: Vec<String>,
}

impl Dflash2RingEntry {
    pub fn is_expired(&self, now: std::time::Instant) -> bool {
        self.expires_at.is_some_and(|at| at <= now)
    }
}

pub fn dflash2_may_spill_displaced(
    displaced: &Dflash2RingEntry,
    incoming: &Dflash2RingWrite,
    now: std::time::Instant,
) -> bool {
    displaced.allow_host_spill && displaced.id != incoming.id && !displaced.is_expired(now)
}

pub const DFLASH2_RING_ROW_BYTES: usize = DFLASH2_RING_KV_LAYER_BYTES / DFLASH2_SLIDING_WINDOW;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dflash2RingCopyPlan {
    pub zero_first: bool,
    pub copies: Vec<std::ops::Range<usize>>,
}

pub fn dflash2_ring_copy_plan(coverage: Dflash2Coverage) -> Dflash2RingCopyPlan {
    let window = DFLASH2_SLIDING_WINDOW;
    let first = coverage.from.max(coverage.end.saturating_sub(window));
    let rows = coverage.end.saturating_sub(first);
    if rows >= window {
        return Dflash2RingCopyPlan {
            zero_first: false,
            copies: std::iter::once(0..dflash2_ring_kv_bytes()).collect(),
        };
    }
    let start = first & (window - 1);
    let tail = (start + rows).saturating_sub(window);
    let slot_runs = [(start, (start + rows).min(window)), (0, tail)];
    let copies = (0..2 * DFLASH2_NUM_LAYERS)
        .flat_map(|region| {
            let base = region * DFLASH2_RING_KV_LAYER_BYTES;
            slot_runs
                .into_iter()
                .filter(|(from, to)| from < to)
                .map(move |(from, to)| {
                    base + from * DFLASH2_RING_ROW_BYTES..base + to * DFLASH2_RING_ROW_BYTES
                })
        })
        .collect();
    Dflash2RingCopyPlan {
        zero_first: true,
        copies,
    }
}

#[derive(Debug)]
pub struct Dflash2RingLru<T> {
    pub(in crate::gpu_engine) cap: usize,
    pub(in crate::gpu_engine) tick: u64,
    pub(in crate::gpu_engine) entries: Vec<(Dflash2RingEntry, T, u64)>,
}

impl<T> Dflash2RingLru<T> {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            tick: 0,
            entries: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn take_for_overwrite(
        &mut self,
        id: &Dflash2RingId,
        now: std::time::Instant,
    ) -> Option<(Dflash2RingEntry, T)> {
        let idx = self
            .entries
            .iter()
            .position(|e| e.0.id == *id)
            .or_else(|| self.entries.iter().position(|e| e.0.is_expired(now)))
            .or_else(|| {
                (self.entries.len() >= self.cap).then(|| {
                    self.entries
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, e)| e.2)
                        .map_or(0, |(i, _)| i)
                })
            })?;
        let (entry, val, _) = self.entries.swap_remove(idx);
        Some((entry, val))
    }

    pub fn insert(
        &mut self,
        entry: Dflash2RingEntry,
        payload: T,
        now: std::time::Instant,
    ) -> Option<(Dflash2RingEntry, T)> {
        let old = self.take_for_overwrite(&entry.id, now);
        self.tick += 1;
        self.entries.push((entry, payload, self.tick));
        old
    }

    pub fn get(
        &mut self,
        id: &Dflash2RingId,
        now: std::time::Instant,
    ) -> Option<(&T, Dflash2Coverage)> {
        self.tick += 1;
        let tick = self.tick;
        let e = self
            .entries
            .iter_mut()
            .find(|e| e.0.id == *id && !e.0.is_expired(now))?;
        e.2 = tick;
        Some((&e.1, e.0.coverage))
    }

    pub fn purge_run(&mut self, tenant_id: &str, run_id: &str) -> Vec<(Dflash2RingEntry, T)> {
        let mut removed = Vec::new();
        let mut i = 0;
        while i < self.entries.len() {
            let entry = &mut self.entries[i].0;
            let doomed = if entry.id.scope.is_run(tenant_id, run_id) {
                true
            } else if let Dflash2RingScope::StaticPrefix { tenant } = &entry.id.scope
                && tenant.as_deref().unwrap_or("") == tenant_id
                && !entry.run_claims.is_empty()
                && entry.run_claims.iter().any(|r| r == run_id)
            {
                entry.run_claims.retain(|r| r != run_id);
                entry.run_claims.is_empty()
            } else {
                false
            };
            if doomed {
                let (e, val, _) = self.entries.swap_remove(i);
                removed.push((e, val));
            } else {
                i += 1;
            }
        }
        removed
    }

    pub fn purge_expired(&mut self, now: std::time::Instant) -> Vec<(Dflash2RingEntry, T)> {
        self.remove_where(|e| e.is_expired(now))
    }

    pub(in crate::gpu_engine) fn remove_where(
        &mut self,
        mut doomed: impl FnMut(&Dflash2RingEntry) -> bool,
    ) -> Vec<(Dflash2RingEntry, T)> {
        let mut removed = Vec::new();
        let mut i = 0;
        while i < self.entries.len() {
            if doomed(&self.entries[i].0) {
                let (entry, val, _) = self.entries.swap_remove(i);
                removed.push((entry, val));
            } else {
                i += 1;
            }
        }
        removed
    }
}

pub type Dflash2HostRingSnapshot = zeroize::Zeroizing<Vec<u8>>;

#[cfg(any(feature = "cuda", test))]
pub(crate) trait Dflash2RingDevice {
    type Snapshot;
    fn alloc_snapshot(&mut self) -> anyhow::Result<Self::Snapshot>;
    fn zero_snapshot(&mut self, snap: &Self::Snapshot) -> anyhow::Result<()>;
    fn copy_ring_bytes(
        &mut self,
        snap: &Self::Snapshot,
        range: std::ops::Range<usize>,
    ) -> anyhow::Result<()>;
    fn read_snapshot(&mut self, snap: &Self::Snapshot) -> anyhow::Result<Vec<u8>>;
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn dflash2_store_ring_snapshot<D: Dflash2RingDevice>(
    dev: &mut D,
    device_tier: &mut Dflash2RingLru<D::Snapshot>,
    host_tier: &mut Dflash2RingLru<Dflash2HostRingSnapshot>,
    write: Dflash2RingWrite,
    coverage: Dflash2Coverage,
    now: std::time::Instant,
) -> anyhow::Result<()> {
    let snap = match device_tier.take_for_overwrite(&write.id, now) {
        Some((old, buf)) => {
            if dflash2_may_spill_displaced(&old, &write, now)
                && let Ok(bytes) = dev.read_snapshot(&buf)
            {
                let _ = host_tier.insert(old, zeroize::Zeroizing::new(bytes), now);
            }
            buf
        }
        None => dev.alloc_snapshot()?,
    };
    let plan = dflash2_ring_copy_plan(coverage);
    if plan.zero_first {
        dev.zero_snapshot(&snap)?;
    }
    for range in plan.copies {
        dev.copy_ring_bytes(&snap, range)?;
    }
    let entry = Dflash2RingEntry {
        id: write.id,
        coverage,
        allow_host_spill: write.allow_host_spill,
        expires_at: write.expires_at,
        run_claims: write.run_claims,
    };
    let _ = device_tier.insert(entry, snap, now);
    Ok(())
}

#[derive(Debug, Default)]
pub struct Dflash2RingPurgeQueue {
    pub(in crate::gpu_engine) runs: std::sync::Mutex<Vec<(String, String)>>,
}

impl Dflash2RingPurgeQueue {
    pub fn push(&self, tenant_id: &str, run_id: &str) {
        self.runs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((tenant_id.to_owned(), run_id.to_owned()));
    }

    pub fn drain(&self) -> Vec<(String, String)> {
        std::mem::take(
            &mut *self
                .runs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }
}

pub fn parse_dflash2_draft_len_env(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| (3..=DFLASH2_MAX_DRAFTS).contains(n))
        .unwrap_or(DEFAULT_DFLASH2_DRAFT_LEN)
}

pub fn parse_cublaslt_min_b_env(raw: Option<&str>) -> i32 {
    raw.and_then(|v| v.trim().parse::<i32>().ok())
        .filter(|n| (4..=64).contains(n))
        .unwrap_or(DEFAULT_CUBLASLT_MIN_B)
}

pub fn cublaslt_y_needs_pad(b: i32, b_gemm: i32) -> bool {
    b_gemm > b
}

pub fn cublaslt_pad_fits(b_gemm: usize, n: usize) -> bool {
    b_gemm <= 16 && n <= CUBLASLT_PAD_Y_MAX_N
}

pub fn cublaslt_dense_needs_pad_buffer(b: i32, b_gemm: i32, n: i32) -> bool {
    cublaslt_y_needs_pad(b, b_gemm) && (b < 16 || n as usize > CUBLASLT_PAD_Y_MAX_N)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dflash2RoundKind {
    Deterministic,
    Dflash2,
    Legacy,
}

pub fn select_dflash2_round(ready: bool, gpu_verify: bool, deterministic: usize) -> Dflash2RoundKind {
    if !ready || !gpu_verify {
        Dflash2RoundKind::Legacy
    } else if deterministic >= 4 {
        Dflash2RoundKind::Deterministic
    } else {
        Dflash2RoundKind::Dflash2
    }
}

pub fn dflash2_draft_count(draft_len: usize, budget: usize) -> usize {
    draft_len.min(budget).min(MAX_VERIFY_DRAFTS)
}

pub const V15_DFLASH2_CAPTURE_TAP: &str = "dflash2_capture_tap_v15_sm120";
pub const V15_DFLASH2_EMBED_BLOCK: &str = "dflash2_embed_block_bf16_v15_sm120";
pub const V15_DFLASH2_GEMV_B8: &str = "dflash2_gemv_bf16_b8_v15_sm120";
pub const V15_DFLASH2_RMSNORM: &str = "dflash2_rmsnorm_bf16_v15_sm120";
pub const V15_DFLASH2_GROUPED_CONV: &str = "dflash2_grouped_conv_v15_sm120";
pub const V15_DFLASH2_SWIGLU: &str = "dflash2_swiglu_bf16_v15_sm120";
pub const V15_DFLASH2_QK_NORM_ROPE_KV: &str = "dflash2_qk_norm_rope_kv_write_v15_sm120";
pub const V15_DFLASH2_ATTN_SLIDING: &str = "dflash2_attn_sliding_bf16_v15_sm120";
pub const V15_DFLASH2_ATTN_REDUCE: &str = "dflash2_attn_splitkv_reduce_v15_sm120";
pub const V15_DFLASH2_BF16_TO_F32: &str = "dflash2_bf16_to_f32_v15_sm120";
pub const V15_DFLASH2_SELECTOR_WALK: &str = "dflash2_candidate_selector_walk_v15_sm120";
pub const V15_MOE_GATE_UP_EXPERT_MAJOR: &str = "moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120";
pub const V15_MOE_DOWN_EXPERT_MAJOR: &str = "moe_nvfp4_down_reduce_expert_major_v15_sm120";

pub const V15_KERNEL_ABI: [(&str, usize); 13] = [
    (V15_DFLASH2_CAPTURE_TAP, 5),
    (V15_DFLASH2_EMBED_BLOCK, 6),
    (V15_DFLASH2_GEMV_B8, 7),
    (V15_DFLASH2_RMSNORM, 8),
    (V15_DFLASH2_GROUPED_CONV, 7),
    (V15_DFLASH2_SWIGLU, 4),
    (V15_DFLASH2_QK_NORM_ROPE_KV, 13),
    (V15_DFLASH2_ATTN_SLIDING, 10),
    (V15_DFLASH2_ATTN_REDUCE, 6),
    (V15_DFLASH2_BF16_TO_F32, 3),
    (V15_DFLASH2_SELECTOR_WALK, 16),
    (V15_MOE_GATE_UP_EXPERT_MAJOR, 12),
    (V15_MOE_DOWN_EXPERT_MAJOR, 10),
];

pub type LaunchDims = ((u32, u32, u32), (u32, u32, u32));

pub(in crate::gpu_engine) const fn blocks_256(n: usize) -> u32 {
    n.div_ceil(256) as u32
}

pub fn v15_capture_tap_launch(b: usize) -> LaunchDims {
    ((blocks_256(DFLASH2_HIDDEN), b as u32, 1), (256, 1, 1))
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn admission_mean_emit(
    trackers: &[SlotSpecTracker],
    slots: impl Iterator<Item = usize>,
) -> f32 {
    let mut count = 0;
    let mut sum = 0.0;
    for slot in slots {
        sum += trackers.get(slot).map_or(2.5, effective_slot_ema_for_adaptive_k);
        count += 1;
    }
    if count == 0 { 2.5 } else { sum / count as f32 }
}

pub fn effective_slot_ema_for_adaptive_k(tr: &SlotSpecTracker) -> f32 {
    if tr.rounds == 0 { 2.5 } else { tr.ema_emit }
}

pub fn should_use_small_n_w4a4_v36(
    b: i32,
    n: i32,
    k: i32,
    sm_count: usize,
    unified_memory: bool,
) -> bool {
    if unified_memory || sm_count < W4A4_WIDE_GPU_MIN_SMS || n <= 0 || n % 8 != 0 || k <= 0 || k % 128 != 0 {
        return false;
    }
    if n <= 512 {
        (9..=512).contains(&b)
    } else if n <= 4096 {
        (9..=64).contains(&b)
    } else {
        false
    }
}

pub fn v15_embed_block_launch() -> LaunchDims {
    ((blocks_256(DFLASH2_HIDDEN), DFLASH2_BLOCK_SIZE as u32, 1), (256, 1, 1))
}

pub fn v15_gemv_b8_launch(n: usize) -> LaunchDims {
    ((n.div_ceil(8) as u32, 1, 1), (256, 1, 1))
}

pub fn v15_rmsnorm_launch(b: usize) -> LaunchDims {
    ((b as u32, 1, 1), (256, 1, 1))
}

pub fn v15_grouped_conv_launch(b: usize) -> LaunchDims {
    ((8, b as u32, 1), (256, 1, 1))
}

pub fn v15_swiglu_launch(b: usize) -> LaunchDims {
    ((blocks_256(DFLASH2_INTERMEDIATE), b as u32, 1), (256, 1, 1))
}

pub fn v15_qk_norm_rope_launch(b: usize, write_ctx: bool) -> LaunchDims {
    let heads = if write_ctx {
        DFLASH2_NUM_KV_HEADS
    } else {
        DFLASH2_NUM_Q_HEADS + DFLASH2_NUM_KV_HEADS
    };
    ((heads as u32, b as u32, 1), (128, 1, 1))
}

pub fn v15_attn_sliding_launch(b: usize) -> LaunchDims {
    (
        (DFLASH2_NUM_Q_HEADS as u32, DFLASH2_SPLITKV_SPLITS as u32, b as u32),
        (128, 1, 1),
    )
}

pub fn v15_attn_reduce_launch(b: usize) -> LaunchDims {
    ((DFLASH2_NUM_Q_HEADS as u32, b as u32, 1), (128, 1, 1))
}

pub fn v15_bf16_to_f32_launch(total: usize) -> LaunchDims {
    ((blocks_256(total), 1, 1), (256, 1, 1))
}

pub fn v15_selector_walk_launch() -> LaunchDims {
    ((1, 1, 1), (256, 1, 1))
}

pub fn v15_moe_gate_up_launch(b: i32) -> LaunchDims {
    ((64, (8 * b.max(1) as u32).min(128), 1), (256, 1, 1))
}

pub fn v15_moe_down_launch(b: i32) -> LaunchDims {
    ((256, (8 * b.max(1) as u32).min(128), 1), (256, 1, 1))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V15KernelsLoaded {
    pub moe_expert_major_v15: bool,
    pub dflash2_suite: bool,
}

pub fn dflash2_profile_fields(
    dflash2_loaded: bool,
    dflash2_graph_us: Option<f64>,
    v15: V15KernelsLoaded,
) -> serde_json::Value {
    serde_json::json!({
        "dflash2_loaded": dflash2_loaded,
        "dflash2_graph_us": dflash2_graph_us,
        "v15_kernels_loaded": v15,
    })
}

pub const DFLASH2_RING_SNAPSHOTS: usize = 16;

pub const V16_DFLASH2_GEMV_FP8_B8: &str = "dflash2_gemv_fp8_b8_v16_sm120";
pub const V16_SHORTLIST_LMHEAD_TOPK_B8: &str = "gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120";
pub const V33_SHORTLIST_LMHEAD_W4A4: &str = "dflash2_shortlist_lmhead_w4a4_v33_sm120";

pub fn v33_shortlist_nvb(b: usize, b_max: usize, unified_memory: bool) -> usize {
    v33_shortlist_nvb_for_sm(b, b_max, unified_memory, if unified_memory { 48 } else { 32 })
}

pub fn v33_shortlist_nvb_for_sm(
    b: usize,
    b_max: usize,
    unified_memory: bool,
    sm_count: usize,
) -> usize {
    let cap_slots = b_max.saturating_mul(V29_LMHEAD_V_BLOCKS);
    if b == 0 {
        return CONCURRENT_SPEC_LMHEAD_BLOCKS;
    }
    if !unified_memory && sm_count >= 120 {
        let two_waves = if sm_count >= 180 {
            (sm_count * 2).min(564)
        } else {
            sm_count.min(564)
        };
        let one_wave = sm_count.min(564);
        let half_wave = (sm_count / 2).max(64);
        for target in [two_waves, one_wave, 128, half_wave, 64, 32, CONCURRENT_SPEC_LMHEAD_BLOCKS] {
            if target >= CONCURRENT_SPEC_LMHEAD_BLOCKS && b.saturating_mul(target) <= cap_slots {
                return target;
            }
        }
        return CONCURRENT_SPEC_LMHEAD_BLOCKS;
    }
    let target = if unified_memory {
        if b <= 128 {
            48
        } else if b <= 256 {
            24
        } else {
            CONCURRENT_SPEC_LMHEAD_BLOCKS
        }
    } else {
        CONCURRENT_SPEC_LMHEAD_BLOCKS
    };
    if b.saturating_mul(target) <= cap_slots {
        target
    } else {
        CONCURRENT_SPEC_LMHEAD_BLOCKS
    }
}

pub const V16_SHORTLIST_LMHEAD_PARTIALS: usize = 170;

pub const DFLASH2_FP8_MAX: f32 = 448.0;

pub fn v16_dflash2_gemv_fp8_launch(n: usize) -> LaunchDims {
    ((n.div_ceil(8) as u32, 1, 1), (256, 1, 1))
}

pub fn v16_shortlist_lmhead_launch() -> LaunchDims {
    ((V16_SHORTLIST_LMHEAD_PARTIALS as u32, 1, 1), (256, 1, 1))
}

pub fn v16_shortlist_lmhead_launch_for_sm(sm_count: usize) -> LaunchDims {
    let partials = SmGridConfig::for_sm_count(sm_count).shortlist_v16_partials as u32;
    ((partials, 1, 1), (256, 1, 1))
}

pub const DFLASH2_FP8_CACHE_FILENAME: &str = "dflash2_fp8.q4bin";
pub(in crate::gpu_engine) const DFLASH2_FP8_CACHE_MAGIC: &[u8; 8] = b"Q4DF2FP8";
pub(in crate::gpu_engine) const DFLASH2_FP8_CACHE_VERSION: u32 = 1;

pub fn should_run_speculative_prefill(max_tokens: usize) -> bool {
    max_tokens > 1
}

#[derive(Debug, Clone, PartialEq)]
pub struct Dflash2Fp8CachePayload {
    pub compact_bf16: Vec<u8>,
    pub fp8_weights: Vec<u8>,
    pub fp8_scales: Vec<f32>,
}

pub fn dflash2_dir_source_fingerprint(dir: &std::path::Path) -> anyhow::Result<u64> {
    let mut entries: Vec<(String, u64)> = Vec::new();
    for entry in std::fs::read_dir(dir)
        .map_err(|err| anyhow::anyhow!("read DFlash2 dir {}: {err}", dir.display()))?
    {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == "config.json" || name.ends_with(".safetensors") {
            let meta = entry.path().metadata()?;
            entries.push((name, meta.len()));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (name, len) in entries {
        for b in name.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for b in len.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    Ok(h)
}

pub fn write_dflash2_fp8_cache(
    path: &std::path::Path,
    source_fingerprint: u64,
    cfg: &Dflash2Config,
    compact_bf16: &[u8],
    fp8_weights: &[u8],
    fp8_scales: &[f32],
) -> anyhow::Result<()> {
    qwen4_weights::flat_image::write_weight_cache_atomic(path, |f| {
        f.write_all(DFLASH2_FP8_CACHE_MAGIC)?;
        f.write_all(&DFLASH2_FP8_CACHE_VERSION.to_le_bytes())?;
        f.write_all(&source_fingerprint.to_le_bytes())?;
        f.write_all(&cfg.rms_norm_eps.to_bits().to_le_bytes())?;
        f.write_all(&cfg.rope_theta.to_bits().to_le_bytes())?;
        f.write_all(&(compact_bf16.len() as u64).to_le_bytes())?;
        f.write_all(&(fp8_weights.len() as u64).to_le_bytes())?;
        f.write_all(&(fp8_scales.len() as u64).to_le_bytes())?;
        f.write_all(compact_bf16)?;
        f.write_all(fp8_weights)?;
        f.write_all(bytemuck::cast_slice(fp8_scales))
    })?;
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
const DRAFT_STAGING_BYTES: usize = 8 << 20;

struct Dflash2CacheReader {
    file: std::fs::File,
    sizes: [usize; 3],
}

impl Dflash2CacheReader {
    fn open(
        path: &std::path::Path,
        expected_fingerprint: u64,
        expected_cfg: &Dflash2Config,
        expected_compact_bytes: usize,
        expected_fp8_weight_bytes: usize,
        expected_fp8_scales_len: usize,
    ) -> anyhow::Result<Option<Self>> {
        use std::io::Read as _;
        const HEADER_BYTES: usize = 8 + 4 + 8 + 4 + 4 + 8 + 8 + 8;
        let mut f = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(anyhow::anyhow!("open {}: {err}", path.display())),
        };
        let Some(scale_bytes) = expected_fp8_scales_len.checked_mul(4) else {
            return Ok(None);
        };
        let sizes = [
            expected_compact_bytes,
            expected_fp8_weight_bytes,
            scale_bytes,
        ];
        let expected_total = sizes.into_iter().try_fold(HEADER_BYTES, usize::checked_add);
        if expected_total.map(|bytes| bytes as u64) != Some(f.metadata()?.len()) {
            return Ok(None);
        }
        let mut hdr = [0u8; HEADER_BYTES];
        if f.read_exact(&mut hdr).is_err() {
            return Ok(None);
        }
        if &hdr[0..8] != DFLASH2_FP8_CACHE_MAGIC {
            return Ok(None);
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        let fp = u64::from_le_bytes(hdr[12..20].try_into().unwrap());
        let eps = u32::from_le_bytes(hdr[20..24].try_into().unwrap());
        let theta = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
        let c_len = u64::from_le_bytes(hdr[28..36].try_into().unwrap());
        let w_len = u64::from_le_bytes(hdr[36..44].try_into().unwrap());
        let s_len = u64::from_le_bytes(hdr[44..52].try_into().unwrap());
        if version != DFLASH2_FP8_CACHE_VERSION
            || fp != expected_fingerprint
            || eps != expected_cfg.rms_norm_eps.to_bits()
            || theta != expected_cfg.rope_theta.to_bits()
            || c_len != expected_compact_bytes as u64
            || w_len != expected_fp8_weight_bytes as u64
            || s_len != expected_fp8_scales_len as u64
        {
            return Ok(None);
        }
        Ok(Some(Self { file: f, sizes }))
    }

    fn read(mut self) -> anyhow::Result<Dflash2Fp8CachePayload> {
        use std::io::Read as _;
        let [compact, weights, scales] = self.sizes;
        let mut compact_bf16 = vec![0u8; compact];
        let mut fp8_weights = vec![0u8; weights];
        let mut fp8_scales = vec![0f32; scales / 4];
        self.file.read_exact(&mut compact_bf16)?;
        self.file.read_exact(&mut fp8_weights)?;
        self.file
            .read_exact(bytemuck::cast_slice_mut(&mut fp8_scales))?;
        #[cfg(target_endian = "big")]
        for x in &mut fp8_scales {
            *x = f32::from_bits(x.to_bits().swap_bytes());
        }
        Ok(Dflash2Fp8CachePayload {
            compact_bf16,
            fp8_weights,
            fp8_scales,
        })
    }

    #[cfg(any(feature = "cuda", test))]
    fn stream(
        mut self,
        mut copy: impl FnMut(usize, usize, &[u8]) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        use std::io::Read as _;
        let mut buf = vec![0; DRAFT_STAGING_BYTES.min(self.sizes.into_iter().max().unwrap_or(0))];
        for (part, len) in self.sizes.into_iter().enumerate() {
            for offset in (0..len).step_by(DRAFT_STAGING_BYTES) {
                let n = (len - offset).min(buf.len());
                self.file.read_exact(&mut buf[..n])?;
                copy(part, offset, &buf[..n])?;
            }
        }
        Ok(())
    }
}

pub fn read_dflash2_fp8_cache(
    path: &std::path::Path,
    expected_fingerprint: u64,
    expected_cfg: &Dflash2Config,
    expected_compact_bytes: usize,
    expected_fp8_weight_bytes: usize,
    expected_fp8_scales_len: usize,
) -> anyhow::Result<Option<Dflash2Fp8CachePayload>> {
    Dflash2CacheReader::open(
        path,
        expected_fingerprint,
        expected_cfg,
        expected_compact_bytes,
        expected_fp8_weight_bytes,
        expected_fp8_scales_len,
    )?
    .map(Dflash2CacheReader::read)
    .transpose()
}

#[cfg(any(feature = "cuda", test))]
enum Dflash2Source {
    Bf16(Vec<u8>),
    Fp8(std::sync::Arc<Dflash2Fp8CachePayload>),
    Cache(Dflash2CacheReader),
}

#[cfg(any(feature = "cuda", test))]
impl Dflash2Source {
    fn from_cache(reader: Dflash2CacheReader, bounded: bool) -> anyhow::Result<Self> {
        if bounded && cfg!(target_endian = "little") {
            Ok(Self::Cache(reader))
        } else {
            Ok(Self::Fp8(std::sync::Arc::new(reader.read()?)))
        }
    }

    fn has_fp8(&self) -> bool {
        !matches!(self, Self::Bf16(_))
    }

    fn copy_to(
        self,
        mut copy: impl FnMut(usize, usize, &[u8]) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        match self {
            Self::Bf16(bytes) => copy(0, 0, &bytes),
            Self::Fp8(data) => {
                copy(0, 0, &data.compact_bf16)?;
                copy(1, 0, &data.fp8_weights)?;
                copy(2, 0, bytemuck::cast_slice(&data.fp8_scales))
            }
            Self::Cache(reader) => reader.stream(copy),
        }
    }
}

#[inline]
pub(in crate::gpu_engine) fn bf16_max_abs(raw: &[u8]) -> f32 {
    let mut maximum = 0u16;
    for &pair in raw.as_chunks::<2>().0 {
        let abs = u16::from_le_bytes(pair) & 0x7fff;
        maximum = maximum.max(if abs <= 0x7f80 { abs } else { 0 });
    }
    f32::from_bits(u32::from(maximum) << 16)
}

#[inline]
fn draft_fp8_byte(value: f32) -> u8 {
    const DROP: u32 = 23 - 3;
    const HALF: u32 = 1 << (DROP - 1);
    const BIAS: u32 = (127 - 7) << 3;
    const SUBNORMAL_OFFSET: f32 = 16384.0;
    let bits = value.to_bits();
    let abs = bits & 0x7fff_ffff;
    let odd = (abs >> DROP) & 1;
    let rounded = (abs + (HALF - 1) + odd) >> DROP;
    let code = if abs < (1.0f32 / 64.0).to_bits() {
        (f32::from_bits(abs) + SUBNORMAL_OFFSET).to_bits() as u8
    } else {
        (rounded - BIAS).min(126) as u8
    };
    let sign = ((bits >> 24) & 0x80) as u8;
    if abs > f32::INFINITY.to_bits() {
        0x7f
    } else if code == 0 {
        0
    } else {
        code | sign
    }
}

#[cfg(any(feature = "cuda", test))]
fn quantize_draft_matrices(
    copies: &[Dflash2Copy],
    specs: &[(usize, usize, usize, usize, usize)],
    weights: &mut [u8],
    scales: &mut [f32],
    mut read: impl FnMut(&Dflash2Copy, &mut [u8]) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    const MAX_ELEMENTS: usize = 2 * DFLASH2_INTERMEDIATE * DFLASH2_HIDDEN;
    let mut capacity = 0;
    for &(start, rows, width, weight, scale) in specs {
        let count = rows
            .checked_mul(width)
            .filter(|n| (1..=MAX_ELEMENTS).contains(n))
            .ok_or_else(|| anyhow::anyhow!("invalid DFlash2 matrix shape {rows}x{width}"))?;
        anyhow::ensure!(
            start.checked_add(count * 2).is_some()
                && weight.checked_add(count).is_some_and(|end| end <= weights.len())
                && scale.checked_add(rows).is_some_and(|end| end <= scales.len()),
            "invalid DFlash2 matrix offsets at byte {start}"
        );
        capacity = capacity.max(count * 2);
    }
    let mut buf = vec![0u8; capacity];
    for &(start, rows, width, weight, scale) in specs {
        let src = &mut buf[..rows * width * 2];
        let first = copies.partition_point(|c| c.dst < start);
        let mut used = 0;
        for c in &copies[first..] {
            if used == src.len() {
                break;
            }
            anyhow::ensure!(
                c.dst == start + used && c.bytes <= src.len() - used,
                "inconsistent DFlash2 matrix source at {}",
                c.name
            );
            read(c, &mut src[used..used + c.bytes])?;
            used += c.bytes;
        }
        anyhow::ensure!(
            used == src.len(),
            "incomplete DFlash2 matrix at byte {start}"
        );
        quantize_dflash2_fp8_parallel(src, &[(0, rows, width, weight, scale)], weights, scales);
    }
    Ok(())
}

pub fn quantize_dflash2_fp8_parallel(
    src_bf16: &[u8],
    specs: &[(usize, usize, usize, usize, usize)],
    out_q: &mut [u8],
    out_scales: &mut [f32],
) {
    let total_rows: usize = specs.iter().map(|s| s.1).sum();
    if total_rows == 0 {
        return;
    }
    struct Fp8QuantChunk<'a> {
        src: &'a [u8],
        k: usize,
        q: &'a mut [u8],
        scales: &'a mut [f32],
    }

    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    let target_chunk_rows = total_rows.div_ceil(threads * 2).max(64);
    let mut work = Vec::with_capacity(threads * 2 + specs.len());
    let (mut q_rem, mut s_rem) = (out_q, out_scales);
    let (mut q_cursor, mut s_cursor) = (0, 0);
    for &(src_off, n, k, w_off, s_idx) in specs {
        if n == 0 {
            continue;
        }
        let (q_mat, q_rest) = q_rem[w_off - q_cursor..].split_at_mut(n * k);
        let (s_mat, s_rest) = s_rem[s_idx - s_cursor..].split_at_mut(n);
        (q_rem, s_rem) = (q_rest, s_rest);
        (q_cursor, s_cursor) = (w_off + n * k, s_idx + n);
        let src_mat = &src_bf16[src_off..src_off + n * k * 2];
        for ((src, q), scales) in src_mat
            .chunks(target_chunk_rows * k * 2)
            .zip(q_mat.chunks_mut(target_chunk_rows * k))
            .zip(s_mat.chunks_mut(target_chunk_rows))
        {
            work.push(Fp8QuantChunk { src, k, q, scales });
        }
    }

    let chunks_per_worker = work.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for batch in work.chunks_mut(chunks_per_worker) {
            scope.spawn(move || {
                for chunk in batch {
                    for ((src_row, q_row), scale_out) in chunk
                        .src
                        .chunks(chunk.k * 2)
                        .zip(chunk.q.chunks_mut(chunk.k))
                        .zip(chunk.scales.iter_mut())
                    {
                        let scale = (bf16_max_abs(src_row) / DFLASH2_FP8_MAX).max(1e-12);
                        for (dst, &pair) in q_row.iter_mut().zip(src_row.as_chunks::<2>().0) {
                            let bits = u32::from(u16::from_le_bytes(pair)) << 16;
                            *dst = draft_fp8_byte(f32::from_bits(bits) / scale);
                        }
                        *scale_out = scale;
                    }
                }
            });
        }
    });
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dflash2Fp8Mat {
    pub w_off: usize,
    pub s_off: usize,
    pub n: usize,
    pub k: usize,
}

impl Dflash2Fp8Mat {
    pub fn rows(&self, row0: usize, rows: usize) -> Self {
        debug_assert!(row0 + rows <= self.n);
        Self {
            w_off: self.w_off + row0 * self.k,
            s_off: self.s_off + row0 * 4,
            n: rows,
            k: self.k,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dflash2Fp8LayerOffsets {
    pub qkv: Dflash2Fp8Mat,
    pub o: Dflash2Fp8Mat,
    pub gate_up: Dflash2Fp8Mat,
    pub down: Dflash2Fp8Mat,
}

impl Dflash2Fp8LayerOffsets {
    pub fn kv(&self) -> Dflash2Fp8Mat {
        self.qkv.rows(DFLASH2_HIDDEN, DFLASH2_KV_ROWS)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dflash2Fp8Layout {
    pub weight_bytes: usize,
    pub scale_bytes: usize,
    pub layers: [Dflash2Fp8LayerOffsets; DFLASH2_NUM_LAYERS],
    pub fc: Dflash2Fp8Mat,
}

pub fn plan_dflash2_fp8_layout() -> Dflash2Fp8Layout {
    let (mut w, mut s) = (0usize, 0usize);
    let mut mat = |n: usize, k: usize| {
        let m = Dflash2Fp8Mat { w_off: w, s_off: s, n, k };
        w += n * k;
        s += n * 4;
        m
    };
    let mut layers = [Dflash2Fp8LayerOffsets::default(); DFLASH2_NUM_LAYERS];
    for l in &mut layers {
        *l = Dflash2Fp8LayerOffsets {
            qkv: mat(DFLASH2_QKV_ROWS, DFLASH2_HIDDEN),
            o: mat(DFLASH2_HIDDEN, DFLASH2_HIDDEN),
            gate_up: mat(2 * DFLASH2_INTERMEDIATE, DFLASH2_HIDDEN),
            down: mat(DFLASH2_HIDDEN, DFLASH2_INTERMEDIATE),
        };
    }
    let fc = mat(DFLASH2_HIDDEN, DFLASH2_TAP_ROW_ELEMS);
    Dflash2Fp8Layout {
        weight_bytes: w,
        scale_bytes: s,
        layers,
        fc,
    }
}

pub fn dflash2_is_fp8_linear(name: &str) -> bool {
    name == "fc.weight" || dflash2_is_nvfp4_linear(name)
}

pub fn dflash2_is_nvfp4_linear(name: &str) -> bool {
    name.starts_with("layers.")
        && [
            ".self_attn.q_proj.weight",
            ".self_attn.k_proj.weight",
            ".self_attn.v_proj.weight",
            ".self_attn.o_proj.weight",
            ".mlp.gate_proj.weight",
            ".mlp.up_proj.weight",
            ".mlp.down_proj.weight",
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix))
}

pub fn dflash2_drops_from_bf16(name: &str, include_fc: bool) -> bool {
    if include_fc {
        dflash2_is_fp8_linear(name)
    } else {
        dflash2_is_nvfp4_linear(name)
    }
}

pub fn compact_dflash2_layout_for_fp8(layout: &Dflash2Layout, include_fc: bool) -> Dflash2Layout {
    let mut moved = std::collections::HashMap::with_capacity(layout.copies.len());
    let mut copies = Vec::with_capacity(layout.copies.len());
    let mut cursor = 0usize;
    for c in layout.copies.iter().filter(|c| !dflash2_drops_from_bf16(&c.name, include_fc)) {
        moved.insert(c.dst, cursor);
        copies.push(Dflash2Copy {
            name: c.name.clone(),
            dst: cursor,
            bytes: c.bytes,
        });
        cursor += c.bytes;
    }
    let at = |old: usize| moved.get(&old).copied().unwrap_or(0);
    let fc = if include_fc { 0 } else { at(layout.fc) };
    let layers = layout.layers.map(|ly| Dflash2LayerOffsets {
        input_norm: at(ly.input_norm),
        post_attn_norm: at(ly.post_attn_norm),
        attn_conv_base: at(ly.attn_conv_base),
        attn_conv_proj: at(ly.attn_conv_proj),
        mlp_conv_base: at(ly.mlp_conv_base),
        mlp_conv_proj: at(ly.mlp_conv_proj),
        q_norm: at(ly.q_norm),
        k_norm: at(ly.k_norm),
        qkv_proj: 0,
        kv_proj: 0,
        o_proj: 0,
        gate_up_proj: 0,
        down_proj: 0,
    });
    Dflash2Layout {
        total_bytes: cursor,
        fc,
        hidden_norm: at(layout.hidden_norm),
        norm: at(layout.norm),
        hidden_proj: at(layout.hidden_proj),
        pred_codebook: at(layout.pred_codebook),
        succ_codebook: at(layout.succ_codebook),
        layers,
        copies,
    }
}

pub fn should_run_mtp_kv_sync(sync_mtp: bool, round: Dflash2RoundKind) -> bool {
    sync_mtp || round == Dflash2RoundKind::Legacy
}

pub fn select_dflash2_lmhead_shortlist(
    use_mtp_shortlist: bool,
    knob: bool,
    has_kernel: bool,
    has_shortlist_ids: bool,
) -> bool {
    use_mtp_shortlist && knob && has_kernel && has_shortlist_ids
}

pub fn should_use_v16_moe_bf16_slot(
    v15_active: bool,
    knob: bool,
    has_down: bool,
    has_reduce: bool,
) -> bool {
    v15_active && knob && has_down && has_reduce
}

pub fn should_bypass_fused_projs_for_cublaslt(
    knob: bool,
    b: i32,
    min_b: i32,
    has_cublaslt: bool,
    multi_slot: bool,
    records_conv_ckpts: bool,
) -> bool {
    knob && has_cublaslt
        && !multi_slot
        && !records_conv_ckpts
        && b >= min_b
        && b <= MAX_DECODE_BATCH as i32
}

pub fn v16_profile_fields(
    v16: V16KernelsLoaded,
    dflash2_fp8: bool,
    dflash2_graph_shortlist_us: Option<f64>,
    cublaslt_min_b: i32,
    cublaslt_projs: bool,
) -> serde_json::Value {
    serde_json::json!({
        "v16_kernels_loaded": v16,
        "dflash2_fp8": dflash2_fp8,
        "dflash2_graph_shortlist_us": dflash2_graph_shortlist_us,
        "cublaslt_min_b": cublaslt_min_b,
        "cublaslt_projs": cublaslt_projs,
    })
}

pub const V17_TC_GEMV_B8: &str = "gemv_nvfp4_tc_b8_v17_sm120";
pub const V36_TC_GEMV_B8_SPLITK_CLUSTER4: &str = "gemv_nvfp4_tc_b8_splitk_cluster4_rtx5090_sm120a";
pub const V17_GDN_4WAY_CONV_TC_B8: &str = "fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120";
pub const V17_QKV_3WAY_TC_B8: &str = "fused_qkv_proj_3way_tc_b8_v17_sm120";
pub const V17_HC_DOWN_K8192_B8: &str = "hc_down_nvfp4_k8192_b8_v17_sm120";
pub const V17_DFLASH2_GEMV_FP8_TC_B8: &str = "dflash2_gemv_fp8_tc_b8_v17_sm120";
pub const V17_TOP8_SHARED_DOWN: &str = "fused_top8_and_shared_down_v17_sm120";

pub const V17_KERNEL_ABI: [(&str, usize); 6] = [
    (V17_TC_GEMV_B8, 8),
    (V17_GDN_4WAY_CONV_TC_B8, 24),
    (V17_QKV_3WAY_TC_B8, 18),
    (V17_HC_DOWN_K8192_B8, 7),
    (V17_DFLASH2_GEMV_FP8_TC_B8, 8),
    (V17_TOP8_SHARED_DOWN, 11),
];

pub(in crate::gpu_engine) const V17_TC_ROWS_PER_BLOCK: u32 = 16;

pub fn v17_tc_gemv_launch(n: usize) -> LaunchDims {
    (((n as u32).div_ceil(V17_TC_ROWS_PER_BLOCK), 1, 1), (128, 1, 1))
}

pub fn v36_tc_gemv_splitk_cluster4_launch(n: usize) -> LaunchDims {
    (((n as u32).div_ceil(V17_TC_ROWS_PER_BLOCK) * 4, 1, 1), (128, 1, 1))
}

pub fn tc_gemv_splitk_launch(n: usize, single_block: bool) -> LaunchDims {
    if single_block {
        (((n as u32).div_ceil(V17_TC_ROWS_PER_BLOCK), 1, 1), (512, 1, 1))
    } else {
        v36_tc_gemv_splitk_cluster4_launch(n)
    }
}

pub fn v17_gdn_4way_tc_launch(n_qkv: usize, n_z: usize, n_a: usize, n_b: usize) -> LaunchDims {
    let tiles = (n_qkv as u32).div_ceil(V17_TC_ROWS_PER_BLOCK)
        + (n_z as u32).div_ceil(V17_TC_ROWS_PER_BLOCK);
    ((tiles + n_a as u32 + n_b as u32, 1, 1), (128, 1, 1))
}

pub fn v17_qkv_3way_tc_launch(n_q: usize, n_k: usize, n_v: usize) -> LaunchDims {
    let tiles = [n_q, n_k, n_v]
        .iter()
        .map(|&n| (n as u32).div_ceil(V17_TC_ROWS_PER_BLOCK))
        .sum::<u32>();
    ((tiles, 1, 1), (128, 1, 1))
}

pub fn v17_hc_down_launch(n: usize) -> LaunchDims {
    (((n as u32).div_ceil(2), 1, 1), (256, 1, 1))
}

pub fn v17_top8_shared_down_launch(b: usize) -> LaunchDims {
    ((b as u32 + 128, 1, 1), (128, 1, 1))
}

pub const DEFAULT_V17_TC_MIN_B: i32 = 5;

pub fn parse_v17_tc_min_b_env(raw: Option<&str>) -> i32 {
    raw.and_then(|v| v.trim().parse::<i32>().ok())
        .filter(|n| (2..=8).contains(n))
        .unwrap_or(DEFAULT_V17_TC_MIN_B)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V17TcGate {
    pub enabled: bool,
    pub min_b: i32,
}

pub fn should_use_v17_dflash2_fp8(v17_tc: bool, b: usize, n: usize, k: usize, has_kernel: bool) -> bool {
    v17_tc && has_kernel && (1..=8).contains(&b) && n.is_multiple_of(16) && k.is_multiple_of(64)
}

pub fn prefill_slot_forces_dflash2(spec_active: bool, requested_max_tokens: usize) -> bool {
    spec_active && requested_max_tokens > 1
}

pub fn need_network_engram_io(engram_on_network_fs: bool, engram_warm_done: bool) -> bool {
    engram_on_network_fs && !engram_warm_done
}
pub const V18_DFLASH2_GEMV_BF16_TC_B8: &str = "dflash2_gemv_bf16_tc_b8_v18_sm120";
pub const V18_SHORTLIST_LMHEAD_TOPK_TC_B8: &str = "gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120";

pub fn v18_dflash2_gemv_bf16_launch(n: usize) -> LaunchDims {
    (((n as u32).div_ceil(V17_TC_ROWS_PER_BLOCK), 1, 1), (128, 1, 1))
}

pub fn v18_shortlist_lmhead_launch() -> LaunchDims {
    ((V16_SHORTLIST_LMHEAD_PARTIALS as u32, 1, 1), (128, 1, 1))
}

pub fn v18_shortlist_lmhead_launch_for_sm(sm_count: usize) -> LaunchDims {
    let partials = SmGridConfig::for_sm_count(sm_count).shortlist_v16_partials as u32;
    ((partials, 1, 1), (128, 1, 1))
}

pub fn should_use_v18_dflash2_bf16(v18_tc: bool, b: usize, n: usize, k: usize, has_kernel: bool) -> bool {
    v18_tc && has_kernel && (1..=8).contains(&b) && n.is_multiple_of(16) && k.is_multiple_of(64)
}

pub fn should_use_v18_shortlist_lmhead(v18_tc: bool, use_sm120: bool, b: i32, k: i32, has_kernel: bool) -> bool {
    v18_tc && use_sm120 && has_kernel && (1..=8).contains(&b) && k % 64 == 0
}
pub const V19_DFLASH2_GEMV_NVFP4_TC_B8: &str = "dflash2_gemv_nvfp4_tc_b8_v19_sm120";
pub const V19_DFLASH2_GATE_UP_SWIGLU_NVFP4_TC_B8: &str = "dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_sm120";
pub const V19_DFLASH2_CONV_RMSNORM: &str = "dflash2_grouped_conv_rmsnorm_v19_sm120";

pub fn v19_dflash2_gemv_nvfp4_launch(n: usize) -> LaunchDims {
    (((n as u32).div_ceil(V17_TC_ROWS_PER_BLOCK), 1, 1), (128, 1, 1))
}

pub fn v19_dflash2_gate_up_swiglu_launch(inter: usize) -> LaunchDims {
    (((inter as u32).div_ceil(V17_TC_ROWS_PER_BLOCK), 1, 1), (128, 1, 1))
}

pub fn v19_dflash2_conv_rmsnorm_launch(blk: usize) -> LaunchDims {
    ((blk as u32, 1, 1), (256, 1, 1))
}

pub fn should_use_v19_dflash2_nvfp4(knob: bool, has_gemv: bool, has_gate_up: bool) -> bool {
    knob && has_gemv && has_gate_up
}

pub fn dflash2_component_counts(
    conv_rmsnorm_v19: bool,
    conv_proj_v21: bool,
) -> Vec<(&'static str, usize)> {
    let l = DFLASH2_NUM_LAYERS;
    let (rmsnorm, post) = if conv_rmsnorm_v19 {
        (1, "post_conv_rmsnorm")
    } else {
        (2 * l + 1, "grouped_conv_post")
    };
    let mut counts = vec![("embed", 1), ("rmsnorm", rmsnorm)];
    if conv_proj_v21 {
        counts.push(("conv_proj_grouped_conv", 2 * l));
    } else {
        counts.extend([("conv_proj", 2 * l), ("grouped_conv_pre", 2 * l)]);
    }
    counts.extend([
        ("qkv", l),
        ("qk_norm_rope", l),
        ("attn_sliding", l),
        ("attn_reduce", l),
        ("o_proj", l),
        (post, 2 * l),
        ("mlp_gate_up", l),
        ("mlp_down", l),
        ("hidden_proj", 1),
        ("bf16_to_f32", 1),
        ("shortlist_lmhead", 1),
        ("topk_reduce", 1),
        ("selector_walk", 1),
    ]);
    counts
}

pub fn dflash2_components_us(
    components: &[(&str, f64, usize)],
    graph_us: Option<f64>,
) -> serde_json::Value {
    let round2 = |x: f64| (x * 100.0).round() / 100.0;
    let mut out = serde_json::Map::new();
    let mut sum = 0.0;
    for &(name, per_launch_us, count) in components {
        let total_us = round2(per_launch_us * count as f64);
        sum += total_us;
        out.insert(
            name.to_string(),
            serde_json::json!({
                "per_launch_us": per_launch_us,
                "count": count,
                "total_us": total_us,
            }),
        );
    }
    let sum_us = round2(sum);
    out.insert("sum_us".to_string(), serde_json::json!(sum_us));
    out.insert("graph_us".to_string(), serde_json::json!(graph_us));
    out.insert(
        "gap_us".to_string(),
        serde_json::json!(graph_us.map(|g| round2(g - sum_us))),
    );
    serde_json::Value::Object(out)
}
pub const V21_DFLASH2_ATTN_SLIDING_BF16_TC_B8: &str = "dflash2_attn_sliding_bf16_tc_b8_v21_sm120";
pub const V21_SHORTLIST_LMHEAD_TOPK_FAST: &str = "gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120";
pub const V21_DFLASH2_CONV_PROJ_GROUPED_CONV: &str = "dflash2_conv_proj_and_grouped_conv_v21_sm120";

pub const V21_DFLASH2_SPLITKV_SPLITS: usize = 16;
pub const V21_SHORTLIST_LMHEAD_PARTIALS: usize = 340;

pub fn v21_dflash2_attn_tc_launch(blk: usize, num_splits: i32) -> LaunchDims {
    ((2, num_splits as u32, (blk as u32) / 2), (128, 1, 1))
}

pub fn v21_shortlist_lmhead_fast_launch() -> LaunchDims {
    ((V21_SHORTLIST_LMHEAD_PARTIALS as u32, 1, 1), (256, 1, 1))
}

pub fn v21_shortlist_lmhead_fast_launch_for_sm(sm_count: usize) -> LaunchDims {
    let partials = SmGridConfig::for_sm_count(sm_count).shortlist_v21_partials as u32;
    ((partials, 1, 1), (256, 1, 1))
}

pub fn v21_dflash2_conv_proj_launch(n: usize) -> LaunchDims {
    (((n as u32) / 16, 1, 1), (128, 1, 1))
}

pub fn should_use_v21_dflash2_attn(v21_dflash2: bool, blk: usize, has_kernel: bool) -> bool {
    v21_dflash2 && has_kernel && blk.is_multiple_of(2)
}

pub fn dflash2_attn_splits(v21_attn: bool) -> i32 {
    if v21_attn {
        V21_DFLASH2_SPLITKV_SPLITS as i32
    } else {
        DFLASH2_SPLITKV_SPLITS as i32
    }
}

pub fn should_use_v21_dflash2_shortlist(v21_dflash2: bool, has_kernel: bool) -> bool {
    v21_dflash2 && has_kernel
}

pub fn dflash2_shortlist_stage1_partials(v21_shortlist: bool) -> i32 {
    if v21_shortlist {
        V21_SHORTLIST_LMHEAD_PARTIALS as i32
    } else {
        V16_SHORTLIST_LMHEAD_PARTIALS as i32
    }
}

pub fn should_use_v21_dflash2_conv_proj(v21_dflash2: bool, has_kernel: bool) -> bool {
    v21_dflash2 && has_kernel
}
pub const V34_DFLASH2_GEMM_FP8_M16N8K32: usize = 7;
pub const V34_DFLASH2_GATE_UP_SWIGLU_FP8: usize = 8;
pub const V34_DFLASH2_ATTN_SLIDING_1X_QKT: usize = 9;

pub const DFLASH2_INGEST_BATCHED_GEMM_MAX_ROWS: usize = 1024;

pub fn dflash2_ingest_batched_tile_rows(count: usize, batched_gemm_loaded: bool) -> Option<usize> {
    (count > DFLASH2_BLOCK_SIZE && batched_gemm_loaded)
        .then_some(DFLASH2_INGEST_BATCHED_GEMM_MAX_ROWS)
}
pub const V29_DFLASH2_SHORTLIST_DYNLEN: usize = 3;

pub fn should_run_mtp_prefill_chunk(mtp_active: bool, dflash2_loaded: bool, sync_mtp: bool) -> bool {
    mtp_active && (!dflash2_loaded || sync_mtp)
}

pub fn single_stream_spec_active(mtp_active: bool, dflash2_loaded: bool) -> bool {
    mtp_active || dflash2_loaded
}

pub const CONCURRENT_SPEC_MAX_K: usize = 16;
pub const CONCURRENT_SPEC_MID_K: usize = 12;

pub const ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS: usize = 384;

pub const ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS_PRO6000: usize = 1024;

pub fn adaptive_spec_k_max_verify_rows_for_hw(sm_count: usize, unified_memory: bool) -> usize {
    if !unified_memory && sm_count >= 180 {
        ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS_PRO6000
    } else {
        ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS
    }
}

pub fn adaptive_spec_k_quorum(c: usize) -> usize {
    c.div_ceil(4).max(1)
}

pub const PINNED_DFLASH2_CTX_START_OFF: usize = 640;
pub const PINNED_DFLASH2_DRAFT_CTRL_OFF: usize = 656;

pub fn dflash2_ingest_is_decode_shape(row_offset: usize, count: usize) -> bool {
    row_offset == 0 && (1..=DFLASH2_BLOCK_SIZE).contains(&count)
}

pub fn should_use_dflash2_ingest_graph(
    use_graphs: bool,
    knob: bool,
    row_offset: usize,
    count: usize,
) -> bool {
    use_graphs && knob && dflash2_ingest_is_decode_shape(row_offset, count)
}

pub fn dflash2_ingest_graph_slot(use_graph: bool, count: usize) -> Option<usize> {
    if use_graph && (1..=DFLASH2_BLOCK_SIZE).contains(&count) {
        Some(count - 1)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dflash2Nvfp4Mat {
    pub w_off: usize,
    pub s_off: usize,
    pub ts: usize,
    pub n: usize,
    pub k: usize,
}

impl Dflash2Nvfp4Mat {
    pub fn rows(&self, row0: usize, rows: usize) -> Self {
        debug_assert!(row0 + rows <= self.n);
        Self {
            w_off: self.w_off + row0 * self.k / 2,
            s_off: self.s_off + row0 * self.k / 16,
            n: rows,
            ..*self
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Dflash2Nvfp4LayerOffsets {
    pub qkv: Dflash2Nvfp4Mat,
    pub o: Dflash2Nvfp4Mat,
    pub gate: Dflash2Nvfp4Mat,
    pub up: Dflash2Nvfp4Mat,
    pub down: Dflash2Nvfp4Mat,
}

impl Dflash2Nvfp4LayerOffsets {
    pub fn kv(&self) -> Dflash2Nvfp4Mat {
        self.qkv.rows(DFLASH2_HIDDEN, DFLASH2_KV_ROWS)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dflash2Nvfp4Layout {
    pub weight_bytes: usize,
    pub scale_bytes: usize,
    pub tensor_scales: usize,
    pub layers: [Dflash2Nvfp4LayerOffsets; DFLASH2_NUM_LAYERS],
}

pub fn plan_dflash2_nvfp4_layout() -> Dflash2Nvfp4Layout {
    let (mut w, mut s, mut ts) = (0usize, 0usize, 0usize);
    let mut mat = |n: usize, k: usize| {
        let m = Dflash2Nvfp4Mat { w_off: w, s_off: s, ts, n, k };
        w += n * k / 2;
        s += n * k / 16;
        ts += 1;
        m
    };
    let mut layers = [Dflash2Nvfp4LayerOffsets::default(); DFLASH2_NUM_LAYERS];
    for l in &mut layers {
        *l = Dflash2Nvfp4LayerOffsets {
            qkv: mat(DFLASH2_QKV_ROWS, DFLASH2_HIDDEN),
            o: mat(DFLASH2_HIDDEN, DFLASH2_HIDDEN),
            gate: mat(DFLASH2_INTERMEDIATE, DFLASH2_HIDDEN),
            up: mat(DFLASH2_INTERMEDIATE, DFLASH2_HIDDEN),
            down: mat(DFLASH2_HIDDEN, DFLASH2_INTERMEDIATE),
        };
    }
    Dflash2Nvfp4Layout {
        weight_bytes: w,
        scale_bytes: s,
        tensor_scales: ts,
        layers,
    }
}

pub fn quantize_rows_nvfp4_into(
    w_bf16: &[u8],
    k: usize,
    out_packed: &mut [u8],
    out_scales: &mut [u8],
) -> f32 {
    const GROUP: usize = 16;
    assert!(k.is_multiple_of(GROUP), "NVFP4 K {k} must be a multiple of {GROUP}");
    let rows = out_packed.len() / (k / 2);
    assert_eq!(w_bf16.len(), rows * k * 2, "BF16 source size");
    assert_eq!(out_packed.len(), rows * k / 2, "NVFP4 destination size");
    assert_eq!(out_scales.len(), rows * k / GROUP, "NVFP4 block-scale size");
    let val = |c: &[u8]| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let chunk_rows = rows.div_ceil(threads).max(1);
    let global_max = std::thread::scope(|scope| {
        let parts: Vec<_> = w_bf16
            .chunks(chunk_rows * k * 2)
            .map(|src| scope.spawn(move || src.chunks(2).fold(0.0f32, |m, c| m.max(val(c).abs()))))
            .collect();
        parts
            .into_iter()
            .map(|h| h.join().expect("NVFP4 absmax thread"))
            .fold(0.0f32, f32::max)
    });
    let tensor_scale = if global_max > 0.0 { global_max / (6.0 * 64.0) } else { 1.0 };
    std::thread::scope(|scope| {
        for ((src, packed), scales) in w_bf16
            .chunks(chunk_rows * k * 2)
            .zip(out_packed.chunks_mut(chunk_rows * k / 2))
            .zip(out_scales.chunks_mut(chunk_rows * k / GROUP))
        {
            scope.spawn(move || {
                for ((block, out), scale_out) in src
                    .chunks(GROUP * 2)
                    .zip(packed.chunks_mut(GROUP / 2))
                    .zip(scales.iter_mut())
                {
                    let block_max = block.chunks(2).fold(0.0f32, |m, c| m.max(val(c).abs()));
                    let fp8_scale = qwen4_kernels::encode_fp8_e4m3((block_max / 6.0) / tensor_scale);
                    *scale_out = fp8_scale;
                    let eff_scale = qwen4_kernels::decode_fp8_e4m3(fp8_scale) * tensor_scale;
                    let inv_scale = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };
                    for (dst, pair) in out.iter_mut().zip(block.chunks(4)) {
                        let lo = qwen4_kernels::encode_nvfp4_e2m1(val(&pair[..2]) * inv_scale);
                        let hi = qwen4_kernels::encode_nvfp4_e2m1(val(&pair[2..]) * inv_scale);
                        *dst = (lo & 0x0F) | ((hi & 0x0F) << 4);
                    }
                }
            });
        }
    });
    tensor_scale
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveDflash2State {
    pub ema_accept: f32,
}

impl Default for AdaptiveDflash2State {
    fn default() -> Self {
        Self { ema_accept: 5.0 }
    }
}

impl AdaptiveDflash2State {
    pub fn observe(&mut self, drafts_verified: usize, accepted: usize) {
        if drafts_verified > 0 && accepted >= drafts_verified {
            self.ema_accept = self.ema_accept.max(5.5);
        } else {
            self.ema_accept = 0.65 * self.ema_accept + 0.35 * accepted as f32;
        }
    }

    pub fn observe_discrete(&mut self, drafts_verified: usize, accepted: usize) {
        if drafts_verified >= 7 && accepted >= drafts_verified {
            self.ema_accept = self.ema_accept.max(5.5);
        } else {
            self.ema_accept = 0.65 * self.ema_accept + 0.35 * accepted as f32;
        }
    }
}

pub fn should_reclaim_idle_vmm(unified_memory: bool, total_vram_bytes: usize) -> bool {
    unified_memory || total_vram_bytes < HIGH_VRAM_THRESHOLD_BYTES
}

pub fn select_adaptive_dflash2_draft_len_discrete(
    state: &AdaptiveDflash2State,
    in_b4: &mut bool,
    enabled: bool,
    max_draft_len: usize,
    committed_text: &str,
    think_open_at_start: bool,
    (sm_count, unified_memory, cur_pos): (usize, bool, usize),
) -> usize {
    if !enabled || max_draft_len != 7 {
        *in_b4 = false;
        return max_draft_len;
    }
    if unified_memory || sm_count < W4A4_WIDE_GPU_MIN_SMS {
        let len = select_adaptive_dflash2_draft_len(
            state,
            enabled,
            max_draft_len,
            committed_text,
            think_open_at_start,
            adaptive_think_shrink_ema(sm_count),
        );
        *in_b4 = len == 3;
        return len;
    }
    if cur_pos >= 524_288 {
        *in_b4 = true;
        return 3;
    }
    let ema_emit = 1.0 + state.ema_accept;
    if sm_count == qwen4_core::RTX5090_SM_COUNT
        && cur_pos < 16_384
        && !is_in_think_prose(committed_text, think_open_at_start)
    {
        *in_b4 = ema_emit < if *in_b4 { 3.5 } else { 3.2 };
        return if *in_b4 { 3 } else { max_draft_len };
    }
    if sm_count >= 180 {
        if cur_pos >= 16_384 {
            *in_b4 = false;
            return max_draft_len;
        }
        if is_in_think_prose(committed_text, think_open_at_start) {
            if *in_b4 {
                if ema_emit >= 3.3 {
                    *in_b4 = false;
                    return max_draft_len;
                }
                return 3;
            }
            if ema_emit < 3.1 {
                *in_b4 = true;
                return 3;
            }
            return max_draft_len;
        }
        if *in_b4 {
            if ema_emit >= 3.3 {
                *in_b4 = false;
                return max_draft_len;
            }
            return 3;
        }
        if ema_emit < 3.1 {
            *in_b4 = true;
            return 3;
        }
        return max_draft_len;
    }
    if cur_pos >= 16_384 || !is_in_think_prose(committed_text, think_open_at_start) {
        *in_b4 = false;
        return max_draft_len;
    }
    if *in_b4 {
        if ema_emit >= 2.5 {
            *in_b4 = false;
            max_draft_len
        } else {
            3
        }
    } else if ema_emit < 2.2 {
        *in_b4 = true;
        3
    } else {
        max_draft_len
    }
}

pub fn can_use_zero_sync_dflash2_verify(
    (use_gpu_mtp_verify, use_fused_topk, vram_ple_ok, verify_graph_captured): (bool, bool, bool, bool),
    (has_single_grammar, need_chained_lit, no_deterministic_burst, has_pack_kernel): (bool, bool, bool, bool),
) -> bool {
    use_gpu_mtp_verify
        && use_fused_topk
        && vram_ple_ok
        && verify_graph_captured
        && !has_single_grammar
        && !need_chained_lit
        && no_deterministic_burst
        && has_pack_kernel
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn plain_sample_ctrl_needed(
    mode: DecodeOutputMode,
    temperature: f32,
    has_grammar: bool,
    uploaded: bool,
) -> bool {
    mode != DecodeOutputMode::LogitsOnly
        && (mode != DecodeOutputMode::GpuGreedyTop1
            || has_grammar
            || !should_skip_greedy_sample_ctrl_upload(temperature, uploaded))
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn should_time_plain_step(
    success: bool,
    shared_with_prefill: bool,
    grammar: bool,
) -> bool {
    success && !shared_with_prefill && !grammar
}

#[cfg(any(feature = "cuda", test))]
#[derive(Default)]
pub(in crate::gpu_engine) struct SoloDraftWindow {
    pending: Option<(std::time::Instant, usize, usize)>,
    overpriced_width: Option<usize>,
    plain_left: usize,
    plain_ns: u128,
    plain_count: usize,
    draft_ns: u128,
    tokens: usize,
    rounds: usize,
    retry: bool,
    winning_windows: usize,
}

#[cfg(any(feature = "cuda", test))]
impl SoloDraftWindow {
    pub(in crate::gpu_engine) fn allow_draft(&self) -> bool {
        self.plain_count >= 2 && self.plain_left == 0
    }

    pub(in crate::gpu_engine) fn start(
        &mut self,
        now: std::time::Instant,
        generated: usize,
        width: usize,
    ) {
        self.pending = Some((now, generated, width));
    }

    pub(in crate::gpu_engine) fn finish(&mut self, now: std::time::Instant, generated: usize) {
        let Some((start, before, width)) = self.pending.take() else {
            return;
        };
        let emitted = generated.saturating_sub(before);
        let ns = now.saturating_duration_since(start).as_nanos();
        if ns == 0 || emitted == 0 {
            return;
        }
        if width == 1 {
            if emitted == 1 {
                self.plain_left = self.plain_left.saturating_sub(1);
                self.plain_ns += ns;
                self.plain_count += 1;
            }
            return;
        }
        let overpriced = ns * self.plain_count as u128 > width as u128 * self.plain_ns;
        let cannot_win = overpriced && self.overpriced_width == Some(width);
        self.overpriced_width = overpriced.then_some(width);
        self.draft_ns += ns;
        self.tokens += emitted;
        self.rounds += 1;
        let window = if self.retry { 2 } else { 4 };
        let cost = self.draft_ns * self.plain_count as u128;
        let equivalent = self.tokens as u128 * self.plain_ns;
        if !cannot_win && self.rounds < window && cost < equivalent + 5 * self.plain_ns {
            return;
        }
        let wins = !cannot_win && equivalent * 100 >= cost * 105;
        if wins && !self.retry {
            self.winning_windows += 1;
        }
        self.retry = !wins;
        self.tokens = 0;
        self.draft_ns = 0;
        self.rounds = 0;
        if !wins || self.winning_windows >= 8 {
            self.winning_windows = 0;
            self.overpriced_width = None;
            self.plain_left = if wins {
                2
            } else if cannot_win {
                64
            } else {
                16
            };
            self.plain_count = 0;
            self.plain_ns = 0;
        }
    }
}

pub fn should_skip_greedy_sample_ctrl_upload(temperature: f32, already_uploaded: bool) -> bool {
    temperature <= 0.0 && already_uploaded
}

pub fn select_adaptive_dflash2_draft_len(
    state: &AdaptiveDflash2State,
    enabled: bool,
    max_draft_len: usize,
    committed_text: &str,
    think_open_at_start: bool,
    think_shrink_ema: f32,
) -> usize {
    if !enabled || max_draft_len != 7 || !is_in_think_prose(committed_text, think_open_at_start) {
        return max_draft_len;
    }
    if state.ema_accept < think_shrink_ema {
        3
    } else {
        max_draft_len
    }
}

pub const DEFAULT_THINK_SHRINK_EMA: f32 = 2.8;
pub const WIDE_GPU_THINK_SHRINK_EMA: f32 = 1.4;

pub fn adaptive_think_shrink_ema(sm_count: usize) -> f32 {
    if sm_count >= W4A4_WIDE_GPU_MIN_SMS {
        WIDE_GPU_THINK_SHRINK_EMA
    } else {
        DEFAULT_THINK_SHRINK_EMA
    }
}

#[derive(Debug, Clone)]
pub struct DraftCostEstimator {
    draft_ns: u64,
    verify_ns: [u64; 8],
}

impl Default for DraftCostEstimator {
    fn default() -> Self {
        Self::new(2_600_000, 900_000)
    }
}

pub fn parse_draft_cost_us(raw: Option<&str>, default_us: u64) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .map(|v| v.clamp(1, 1_000_000))
        .unwrap_or(default_us)
}

impl DraftCostEstimator {
    pub fn from_env() -> Self {
        let plain_us = parse_draft_cost_us(
            std::env::var("QWEN4_DRAFT_PLAIN_US").ok().as_deref(),
            2_600,
        );
        let draft_us = parse_draft_cost_us(
            std::env::var("QWEN4_DRAFT_INIT_US").ok().as_deref(),
            900,
        );
        Self::new(plain_us * 1_000, draft_us * 1_000)
    }

    pub fn new(plain_ns: u64, init_draft_ns: u64) -> Self {
        let base = plain_ns.max(1);
        let mut verify_ns = [base; 8];
        for (depth, slot) in verify_ns.iter_mut().enumerate().skip(1) {
            *slot = base + (base / 6) * depth as u64;
        }
        Self {
            draft_ns: init_draft_ns,
            verify_ns,
        }
    }

    pub fn observe_plain(&mut self, step_ns: u64) {
        let s = step_ns.max(1);
        self.verify_ns[0] = (self.verify_ns[0] * 3 + s) / 4;
    }

    pub fn observe_draft(&mut self, draft_ns: u64) {
        let d = draft_ns.max(1);
        self.draft_ns = (self.draft_ns * 3 + d) / 4;
    }

    pub fn observe_verify(&mut self, depth: usize, verify_ns: u64) {
        let idx = depth.clamp(1, 7);
        let v = verify_ns.max(1);
        self.verify_ns[idx] = (self.verify_ns[idx] * 3 + v) / 4;
    }

    pub fn plain_ns(&self) -> u64 {
        self.verify_ns[0]
    }

    pub fn draft_ns(&self) -> u64 {
        self.draft_ns
    }

    pub fn worth_starting(&self, max_depth: usize) -> bool {
        let mut survive = 1.0;
        let mut expected = 1.0;
        for &cost in self.verify_ns.iter().skip(1).take(max_depth.min(7)) {
            survive *= 0.75;
            expected += survive;
            if expected * self.verify_ns[0] as f64
                > 1.10 * cost.saturating_add(self.draft_ns) as f64
            {
                return true;
            }
        }
        false
    }
}

pub fn dflash2_pacing_sample(dflash2_rows: usize, verified: usize, accepted: usize) -> (usize, usize) {
    let rows = dflash2_rows.min(verified);
    (rows, accepted.min(rows))
}

pub fn should_save_mtp_verify_hc(mtp_loaded: bool) -> bool {
    mtp_loaded
}

pub fn select_dflash2_round_v17(
    ready: bool,
    gpu_verify: bool,
    deterministic: usize,
    grammar_count: usize,
) -> Dflash2RoundKind {
    match select_dflash2_round(ready, gpu_verify, deterministic) {
        Dflash2RoundKind::Dflash2 if grammar_count >= 3 => Dflash2RoundKind::Deterministic,
        round => round,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dflash2ShortlistGuard {
    pub(in crate::gpu_engine) use_shortlist: bool,
    pub(in crate::gpu_engine) misses_outside_think: usize,
    pub(in crate::gpu_engine) misses_anywhere: usize,
}

impl Dflash2ShortlistGuard {
    pub(in crate::gpu_engine) const FULL_DRAFT_LEN: usize = 7;
    pub(in crate::gpu_engine) const MISSES_OUTSIDE_THINK: usize = 3;
    pub(in crate::gpu_engine) const MISSES_ANYWHERE: usize = 4;
    pub(in crate::gpu_engine) const OUT_OF_SHORTLIST_STREAK_LIMIT: usize = 6;

    pub fn new(initial_use_shortlist: bool) -> Self {
        Self {
            use_shortlist: initial_use_shortlist,
            misses_outside_think: 0,
            misses_anywhere: 0,
        }
    }

    pub fn use_shortlist(&self) -> bool {
        self.use_shortlist
    }

    pub fn observe(&mut self, draft_len: usize, accepted: usize, in_think: bool) {
        if !self.use_shortlist || draft_len < Self::FULL_DRAFT_LEN {
            return;
        }
        self.observe_miss_streak(accepted, in_think);
    }

    pub fn observe_with_target(
        &mut self,
        draft_len: usize,
        accepted: usize,
        _in_think: bool,
        target_in_shortlist: bool,
    ) {
        if !self.use_shortlist || draft_len < 4 {
            return;
        }
        if target_in_shortlist || accepted > 1 {
            self.misses_outside_think = 0;
            self.misses_anywhere = 0;
            return;
        }
        self.misses_anywhere += 1;
        if self.misses_anywhere >= Self::OUT_OF_SHORTLIST_STREAK_LIMIT {
            self.use_shortlist = false;
        }
    }

    pub(in crate::gpu_engine) fn observe_miss_streak(&mut self, accepted: usize, in_think: bool) {
        if accepted > 1 {
            self.misses_outside_think = 0;
            self.misses_anywhere = 0;
            return;
        }
        self.misses_anywhere += 1;
        self.misses_outside_think = if in_think { 0 } else { self.misses_outside_think + 1 };
        if self.misses_outside_think >= Self::MISSES_OUTSIDE_THINK
            || self.misses_anywhere >= Self::MISSES_ANYWHERE
        {
            self.use_shortlist = false;
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_part {
    use super::*;
    use super::super::LiveQwen4Engine;
    use super::super::config_and_types::cuda_reexports::*;

    use super::super::moe_and_layers::*;

    use std::ffi::c_void;

    use std::path::Path;

    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::{Context, Result, bail};

    use qwen4_core::{
        HIDDEN_SIZE, VOCAB_SIZE,
    };
    use qwen4_kernels::backend::UmaDeviceOrVmmBuffer;
    use qwen4_kernels::{
        CapturedGraph, CudaBackend, CudaFunction, DeviceBuffer,
    };

    use qwen4_weights::{
        EngramCachePolicy, LoadFilter, SafetensorsIndex, SsdEngramRuntime,
    };

    use tracing::{info, warn};

    use crate::qwen4_sampler::{SamplingParams, TokenDistribution, TokenSampler};

    pub(in crate::gpu_engine) struct Dflash2Launch<'a> {
        pub(in crate::gpu_engine) k: Dflash2Kernels<'a>,
        pub(in crate::gpu_engine) stream: *mut c_void,
        pub(in crate::gpu_engine) eps: f32,
        pub(in crate::gpu_engine) use_pdl: bool,
        pub(in crate::gpu_engine) v19: bool,
        pub(in crate::gpu_engine) v21_dflash2: bool,
        pub(in crate::gpu_engine) v21_dflash2_conv: bool,
    }

    impl Dflash2Launch<'_> {
        pub(in crate::gpu_engine) fn attn_v21(&self) -> Option<&CudaFunction> {
            should_use_v21_dflash2_attn(self.v21_dflash2, DFLASH2_BLOCK_SIZE, true)
                .then_some(self.k.attn_sliding_v21)
        }

        pub(in crate::gpu_engine) fn conv_proj_v21(&self) -> Option<&CudaFunction> {
            self.k
                .conv_proj_v21
                .filter(|_| should_use_v21_dflash2_conv_proj(self.v21_dflash2_conv, true))
        }
    }

    pub(in crate::gpu_engine) struct Dflash2Fp8Weights {
        pub(in crate::gpu_engine) weights: DeviceBuffer,
        pub(in crate::gpu_engine) scales: DeviceBuffer,
        pub(in crate::gpu_engine) layout: Dflash2Fp8Layout,
    }

    impl Dflash2Fp8Weights {
        pub(in crate::gpu_engine) fn w(&self, m: Dflash2Fp8Mat) -> u64 {
            self.weights.device_ptr() + m.w_off as u64
        }

        pub(in crate::gpu_engine) fn s(&self, m: Dflash2Fp8Mat) -> u64 {
            self.scales.device_ptr() + m.s_off as u64
        }
    }

    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) enum Dflash2Proj {
        Qkv,
        Kv,
        O,
        GateUp,
        Down,
    }

    pub(in crate::gpu_engine) struct Dflash2Gpu {
        pub(in crate::gpu_engine) cfg: Dflash2Config,
        pub(in crate::gpu_engine) weights: DeviceBuffer,
        pub(in crate::gpu_engine) layout: Dflash2Layout,
        pub(in crate::gpu_engine) fp8: Option<Dflash2Fp8Weights>,
        pub(in crate::gpu_engine) ring: DeviceBuffer,
        pub(in crate::gpu_engine) taps: DeviceBuffer,
        pub(in crate::gpu_engine) max_tap_b: usize,
        pub(in crate::gpu_engine) ctx_hidden: DeviceBuffer,
        pub(in crate::gpu_engine) ctx_norm: DeviceBuffer,
        pub(in crate::gpu_engine) ctx_kv: DeviceBuffer,
        pub(in crate::gpu_engine) blk_h: DeviceBuffer,
        pub(in crate::gpu_engine) blk_res: DeviceBuffer,
        pub(in crate::gpu_engine) blk_norm: DeviceBuffer,
        pub(in crate::gpu_engine) blk_conv: DeviceBuffer,
        pub(in crate::gpu_engine) blk_coeffs: DeviceBuffer,
        pub(in crate::gpu_engine) blk_qkv: DeviceBuffer,
        pub(in crate::gpu_engine) blk_attn_out: DeviceBuffer,
        pub(in crate::gpu_engine) blk_mlp_gu: DeviceBuffer,
        pub(in crate::gpu_engine) blk_mlp_mid: DeviceBuffer,
        pub(in crate::gpu_engine) blk_proj_hidden: DeviceBuffer,
        pub(in crate::gpu_engine) splitkv_out: DeviceBuffer,
        pub(in crate::gpu_engine) splitkv_m: DeviceBuffer,
        pub(in crate::gpu_engine) splitkv_l: DeviceBuffer,
        pub(in crate::gpu_engine) conv_done: DeviceBuffer,
        pub(in crate::gpu_engine) d_ctrl: DeviceBuffer,
        pub(in crate::gpu_engine) d_cand_f32: DeviceBuffer,
        pub(in crate::gpu_engine) d_cand_u32: DeviceBuffer,
        pub(in crate::gpu_engine) cand_ids: DeviceBuffer,
        pub(in crate::gpu_engine) cand_probs: DeviceBuffer,
        pub(in crate::gpu_engine) cand_lens: DeviceBuffer,
        pub(in crate::gpu_engine) graph_full: Option<CapturedGraph>,
        pub(in crate::gpu_engine) graph_full_failed: bool,
        pub(in crate::gpu_engine) graph_shortlist: Option<CapturedGraph>,
        pub(in crate::gpu_engine) graph_shortlist_failed: bool,
        pub(in crate::gpu_engine) graph_shortlist_rows3: Option<CapturedGraph>,
        pub(in crate::gpu_engine) graph_shortlist_rows3_failed: bool,
        pub(in crate::gpu_engine) ingest_graphs: [Option<CapturedGraph>; DFLASH2_BLOCK_SIZE],
        pub(in crate::gpu_engine) ingest_graphs_failed: [bool; DFLASH2_BLOCK_SIZE],
        pub(in crate::gpu_engine) coverage: Dflash2Coverage,
        pub(in crate::gpu_engine) ring_snapshots: Dflash2RingLru<DeviceBuffer>,
        pub(in crate::gpu_engine) host_ring_snapshots: Dflash2RingLru<Dflash2HostRingSnapshot>,
        pub(in crate::gpu_engine) draft_len: usize,
    }

    pub(in crate::gpu_engine) struct CudaDflash2RingDevice<'a> {
        pub(in crate::gpu_engine) backend: &'a CudaBackend,
        pub(in crate::gpu_engine) mem_ops: &'a CudaMemOps,
        pub(in crate::gpu_engine) ring: u64,
    }

    impl Dflash2RingDevice for CudaDflash2RingDevice<'_> {
        type Snapshot = DeviceBuffer;

        fn alloc_snapshot(&mut self) -> Result<DeviceBuffer> {
            self.backend
                .alloc_device_bytes_raw(dflash2_ring_kv_bytes())
                .context("alloc DFlash2 ring snapshot")
        }

        fn zero_snapshot(&mut self, snap: &DeviceBuffer) -> Result<()> {
            self.mem_ops.memset_zero_async(
                snap.device_ptr(),
                dflash2_ring_kv_bytes(),
                self.backend.raw_stream(),
            )
        }

        fn copy_ring_bytes(&mut self, snap: &DeviceBuffer, range: std::ops::Range<usize>) -> Result<()> {
            self.mem_ops.memcpy_dtod_async(
                snap.device_ptr() + range.start as u64,
                self.ring + range.start as u64,
                range.len(),
                self.backend.raw_stream(),
            )
        }

        fn read_snapshot(&mut self, snap: &DeviceBuffer) -> Result<Vec<u8>> {
            let mut host = vec![0u8; dflash2_ring_kv_bytes()];
            self.mem_ops
                .memcpy_dtoh_async(&mut host, snap.device_ptr(), self.backend.raw_stream())?;
            self.backend.synchronize()?;
            Ok(host)
        }
    }

    pub(in crate::gpu_engine) type SpecDraftRound = (Vec<i32>, Vec<TokenDistribution>, bool);

    pub(in crate::gpu_engine) const DFLASH2_CTRL_PREFIX_BYTE_OFF: u64 = 4;
    pub(in crate::gpu_engine) const DFLASH2_CTRL_CTX_START_BYTE_OFF: u64 = 8;
    pub(in crate::gpu_engine) const DFLASH2_RNG_SUBSTREAM: u32 = 300;

    pub(in crate::gpu_engine) struct Dflash2HostPayload {
        cfg: Dflash2Config,
        layout: Dflash2Layout,
        source: Dflash2Source,
        pub(in crate::gpu_engine) prepare_ms: f64,
        pub(in crate::gpu_engine) fp8_cache_hit: bool,
    }

    impl Dflash2HostPayload {
        pub(in crate::gpu_engine) fn prepare(
            dir: &Path,
            fp8: bool,
            enable_fp8_cache: bool,
            bounded: bool,
        ) -> Result<Self> {
            let t0 = Instant::now();
            let cfg = Dflash2Config::load(dir)?;
            let source_fp = if fp8 && enable_fp8_cache {
                dflash2_dir_source_fingerprint(dir).ok()
            } else {
                None
            };
            let cache_path = dir.join(DFLASH2_FP8_CACHE_FILENAME);
            let idx = if bounded {
                SafetensorsIndex::open_for_packing(dir, LoadFilter::all())
            } else {
                SafetensorsIndex::open_dir(dir, LoadFilter::all())
            }
            .with_context(|| format!("open DFlash2 safetensors in {}", dir.display()))?;
            let layout = plan_dflash2_layout(|name| {
                idx.tensor_meta(name).map(|m| (m.dtype, m.shape.clone()))
            })?;

            if let Some(fp) = source_fp {
                let fp8_layout = plan_dflash2_fp8_layout();
                let compact = compact_dflash2_layout_for_fp8(&layout, true);
                let cached = Dflash2CacheReader::open(
                    &cache_path,
                    fp,
                    &cfg,
                    compact.total_bytes,
                    fp8_layout.weight_bytes,
                    fp8_layout.scale_bytes / 4,
                ).and_then(|reader| reader.map(|r| Dflash2Source::from_cache(r, bounded)).transpose());
                match cached {
                    Ok(Some(source)) => {
                        let prepare_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        info!(
                            path = %cache_path.display(),
                            ms = format_args!("{prepare_ms:.1}"),
                            streaming = matches!(source, Dflash2Source::Cache(_)),
                            "opened pre-packed DFlash2 FP8 cache"
                        );
                        return Ok(Self {
                            cfg,
                            layout: compact,
                            source,
                            prepare_ms,
                            fp8_cache_hit: true,
                        });
                    }
                    Ok(None) => {}
                    Err(err) => warn!(
                        path = %cache_path.display(),
                        error = %err,
                        "ignoring unreadable DFlash2 FP8 cache"
                    ),
                }
            }

            let read_layout = |plan: &Dflash2Layout| -> Result<_> {
                let mut bytes = vec![0; plan.total_bytes];
                for c in &plan.copies {
                    idx.read_tensor_into(&c.name, &mut bytes[c.dst..c.dst + c.bytes])?;
                }
                Ok(bytes)
            };
            let (layout, source) = if fp8 {
                let fp8_layout = plan_dflash2_fp8_layout();
                let mut q = vec![0u8; fp8_layout.weight_bytes];
                let mut sc = vec![0f32; fp8_layout.scale_bytes / 4];
                let mut specs: Vec<(usize, usize, usize, usize, usize)> =
                    Vec::with_capacity(DFLASH2_NUM_LAYERS * 4 + 1);
                for (ly, fl) in layout.layers.iter().zip(&fp8_layout.layers) {
                    for (src_off, m) in [
                        (ly.qkv_proj, fl.qkv),
                        (ly.o_proj, fl.o),
                        (ly.gate_up_proj, fl.gate_up),
                        (ly.down_proj, fl.down),
                    ] {
                        specs.push((src_off, m.n, m.k, m.w_off, m.s_off / 4));
                    }
                }
                specs.push((
                    layout.fc,
                    fp8_layout.fc.n,
                    fp8_layout.fc.k,
                    fp8_layout.fc.w_off,
                    fp8_layout.fc.s_off / 4,
                ));
                let compact = compact_dflash2_layout_for_fp8(&layout, true);
                let packed = if bounded {
                    quantize_draft_matrices(&layout.copies, &specs, &mut q, &mut sc, |c, dst| {
                        Ok(idx.read_tensor_into(&c.name, dst)?)
                    })?;
                    read_layout(&compact)?
                } else {
                    let host = read_layout(&layout)?;
                    quantize_dflash2_fp8_parallel(&host, &specs, &mut q, &mut sc);
                    let mut packed = vec![0u8; compact.total_bytes];
                    let kept = layout.copies.iter()
                        .filter(|c| !dflash2_drops_from_bf16(&c.name, true));
                    for (new, old) in compact.copies.iter().zip(kept) {
                        packed[new.dst..new.dst + new.bytes]
                            .copy_from_slice(&host[old.dst..old.dst + old.bytes]);
                    }
                    packed
                };
                let data = Arc::new(Dflash2Fp8CachePayload {
                    compact_bf16: packed,
                    fp8_weights: q,
                    fp8_scales: sc,
                });
                (compact, Dflash2Source::Fp8(data))
            } else {
                let host = read_layout(&layout)?;
                (layout, Dflash2Source::Bf16(host))
            };
            drop(idx);

            if let (Some(fp), Dflash2Source::Fp8(data)) = (source_fp, &source) {
                let cfg_bg = cfg.clone();
                let data = Arc::clone(data);
                let _ = std::thread::Builder::new()
                    .name("dflash2-fp8-cache-writer".to_string())
                    .spawn(move || match write_dflash2_fp8_cache(
                        &cache_path,
                        fp,
                        &cfg_bg,
                        &data.compact_bf16,
                        &data.fp8_weights,
                        &data.fp8_scales,
                    ) {
                        Ok(()) => info!(path = %cache_path.display(), "saved pre-packed DFlash2 FP8 cache"),
                        Err(err) => info!(path = %cache_path.display(), error = %err, "skipped saving DFlash2 FP8 cache"),
                    });
            }

            let prepare_ms = t0.elapsed().as_secs_f64() * 1000.0;
            Ok(Self {
                cfg,
                layout,
                source,
                prepare_ms,
                fp8_cache_hit: false,
            })
        }
    }

    impl Dflash2Gpu {
        pub(in crate::gpu_engine) fn from_host_payload(
            backend: &CudaBackend,
            payload: Dflash2HostPayload,
            max_tap_b: usize,
            draft_len: usize,
        ) -> Result<Self> {
            let Dflash2HostPayload {
                cfg,
                layout,
                source,
                ..
            } = payload;
            let mut weights = backend
                .alloc_device_bytes_raw(layout.total_bytes)
                .context("alloc DFlash2 weights")?;
            let mut fp8 = if source.has_fp8() {
                let layout = plan_dflash2_fp8_layout();
                Some(Dflash2Fp8Weights {
                    weights: backend.alloc_device_bytes_raw(layout.weight_bytes)
                        .context("alloc DFlash2 FP8 weights")?,
                    scales: backend.alloc_device_bytes_raw(layout.scale_bytes)
                        .context("alloc DFlash2 FP8 row scales")?,
                    layout,
                })
            } else {
                None
            };
            source.copy_to(|part, offset, bytes| {
                let dst = match (part, fp8.as_mut()) {
                    (0, _) => &mut weights,
                    (1, Some(buffers)) => &mut buffers.weights,
                    (2, Some(buffers)) => &mut buffers.scales,
                    _ => bail!("invalid DFlash2 upload section {part}"),
                };
                dst.copy_from_host_at(offset, bytes)
                    .with_context(|| format!("upload DFlash2 section {part} at byte {offset}"))
            })?;

            let max_tap_b = max_tap_b.max(DFLASH2_BLOCK_SIZE);
            let raw = |bytes: usize, what: &str| {
                backend
                    .alloc_device_bytes_raw(bytes)
                    .with_context(|| format!("alloc DFlash2 {what}"))
            };
            let blk = DFLASH2_BLOCK_SIZE;
            let mut d_cand_f32 = raw(GPU_SAMPLE_F32_BYTES, "d_cand_f32")?;
            d_cand_f32.copy_from_host(f32_slice_as_bytes(&[1.0f32, 1.0, 0.0]))?;
            let mut d_cand_u32 = raw(GPU_RNG_U32_BYTES, "d_cand_u32")?;
            d_cand_u32.copy_from_host(i32_slice_as_bytes(&[
                0,
                0,
                0,
                LMHEAD_TOPK_MAX_K as i32,
            ]))?;
            Ok(Self {
                cfg,
                weights,
                layout,
                fp8,
                ring: backend
                    .alloc_device_bytes(dflash2_ring_kv_bytes())
                    .context("alloc DFlash2 BF16 ring KV")?,
                taps: raw(dflash2_taps_bytes(max_tap_b), "taps")?,
                max_tap_b,
                ctx_hidden: raw(max_tap_b * DFLASH2_HIDDEN * 2, "ctx_hidden")?,
                ctx_norm: raw(max_tap_b * DFLASH2_HIDDEN * 2, "ctx_norm")?,
                ctx_kv: raw(max_tap_b * DFLASH2_KV_ROWS * 2, "ctx_kv")?,
                blk_h: raw(blk * DFLASH2_HIDDEN * 2, "blk_h")?,
                blk_res: raw(blk * DFLASH2_HIDDEN * 2, "blk_res")?,
                blk_norm: raw(blk * DFLASH2_HIDDEN * 2, "blk_norm")?,
                blk_conv: raw(blk * DFLASH2_HIDDEN * 2, "blk_conv")?,
                blk_coeffs: raw(blk * 512 * 2, "blk_coeffs")?,
                blk_qkv: raw(blk * DFLASH2_QKV_ROWS * 2, "blk_qkv")?,
                blk_attn_out: raw(blk * DFLASH2_HIDDEN * 2, "blk_attn_out")?,
                blk_mlp_gu: raw(blk * 2 * DFLASH2_INTERMEDIATE * 2, "blk_mlp_gu")?,
                blk_mlp_mid: raw(blk * DFLASH2_INTERMEDIATE * 2, "blk_mlp_mid")?,
                blk_proj_hidden: raw(blk * DFLASH2_SELECTOR_RANK * 2, "blk_proj_hidden")?,
                splitkv_out: raw(DFLASH2_SPLITKV_OUT_F32S * 4, "splitkv_out")?,
                splitkv_m: raw(DFLASH2_SPLITKV_ML_F32S * 4, "splitkv_m")?,
                splitkv_l: raw(DFLASH2_SPLITKV_ML_F32S * 4, "splitkv_l")?,
                conv_done: {
                    let mut buf = raw(4, "conv_done")?;
                    buf.copy_from_host(&[0u8; 4]).context("zero DFlash2 V21 conv_done")?;
                    buf
                },
                d_ctrl: backend
                    .alloc_device_bytes(16)
                    .context("alloc DFlash2 d_ctrl")?,
                d_cand_f32,
                d_cand_u32,
                cand_ids: raw(blk * LMHEAD_TOPK_MAX_K * 4, "cand_ids")?,
                cand_probs: raw(blk * LMHEAD_TOPK_MAX_K * 4, "cand_probs")?,
                cand_lens: raw(blk * 4, "cand_lens")?,
                graph_full: None,
                graph_full_failed: false,
                graph_shortlist: None,
                graph_shortlist_failed: false,
                graph_shortlist_rows3: None,
                graph_shortlist_rows3_failed: false,
                ingest_graphs: std::array::from_fn(|_| None),
                ingest_graphs_failed: [false; DFLASH2_BLOCK_SIZE],
                coverage: Dflash2Coverage::default(),
                ring_snapshots: Dflash2RingLru::new(DFLASH2_RING_SNAPSHOTS),
                host_ring_snapshots: Dflash2RingLru::new(DFLASH2_HOST_RING_SNAPSHOTS),
                draft_len,
            })
        }

        pub(in crate::gpu_engine) fn w(&self, off: usize) -> u64 {
            self.weights.device_ptr() + off as u64
        }

        pub(in crate::gpu_engine) fn k_ring(&self, l: usize) -> u64 {
            self.ring.device_ptr() + (2 * l * DFLASH2_RING_KV_LAYER_BYTES) as u64
        }

        pub(in crate::gpu_engine) fn v_ring(&self, l: usize) -> u64 {
            self.ring.device_ptr() + ((2 * l + 1) * DFLASH2_RING_KV_LAYER_BYTES) as u64
        }

        pub(in crate::gpu_engine) fn ctrl_ptr(&self, byte_off: u64) -> u64 {
            self.d_ctrl.device_ptr() + byte_off
        }
    }

    pub(in crate::gpu_engine) fn prefetch_engram_rows(rt: &SsdEngramRuntime, prefetch: bool, histories: &[&[i32]]) {
        if prefetch {
            let _ = rt.prefetch_for_tokens_with_policy(histories, EngramCachePolicy::TrimHostRss);
        }
    }

    pub(in crate::gpu_engine) fn dflash2_ring_ready(d: &Dflash2Gpu, cur_pos: i32) -> bool {
        d.coverage
            .is_valid(DFLASH2_SLIDING_WINDOW, cur_pos.max(0) as usize)
    }

    pub(in crate::gpu_engine) fn launch_v15(
        func: &CudaFunction,
        dims: LaunchDims,
        stream: *mut c_void,
        use_pdl: bool,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        unsafe { launch_pdl_if_supported(func, dims.0, dims.1, 0, stream, use_pdl, args) }
    }

    pub(in crate::gpu_engine) fn launch_dflash2_gemv(
        dl: &Dflash2Launch<'_>,
        w: u64,
        x: u64,
        y: u64,
        n: usize,
        k: usize,
        b: usize,
    ) -> Result<()> {
        let (mut pw, mut px, mut py) = (w, x, y);
        let (mut n_a, mut k_a, mut b_a, mut add) = (n as i32, k as i32, b as i32, 0i32);
        let mut args: [*mut c_void; 7] = [
            (&mut pw as *mut u64).cast(),
            (&mut px as *mut u64).cast(),
            (&mut py as *mut u64).cast(),
            (&mut n_a as *mut i32).cast(),
            (&mut k_a as *mut i32).cast(),
            (&mut b_a as *mut i32).cast(),
            (&mut add as *mut i32).cast(),
        ];
        let (func, dims) = (dl.k.gemv_bf16_tc_v18, v18_dflash2_gemv_bf16_launch(n));
        launch_v15(func, dims, dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_gemv_rows(
        dl: &Dflash2Launch<'_>,
        w: u64,
        x: u64,
        y: u64,
        n: usize,
        k: usize,
        rows: usize,
    ) -> Result<()> {
        for (off, cnt) in dflash2_gemv_chunks(rows) {
            launch_dflash2_gemv(
                dl,
                w,
                x + (off * k * 2) as u64,
                y + (off * n * 2) as u64,
                n,
                k,
                cnt,
            )?;
        }
        Ok(())
    }

    pub(in crate::gpu_engine) fn launch_dflash2_gemv_fp8(
        dl: &Dflash2Launch<'_>,
        kernel: (&CudaFunction, LaunchDims),
        w_and_scales: (u64, u64),
        x_and_y: (u64, u64),
        n: usize,
        k: usize,
        b: usize,
    ) -> Result<()> {
        let (mut pw, mut ps) = w_and_scales;
        let (mut px, mut py) = x_and_y;
        let (mut n_a, mut k_a, mut b_a, mut add) = (n as i32, k as i32, b as i32, 0i32);
        let mut args: [*mut c_void; 8] = [
            (&mut pw as *mut u64).cast(),
            (&mut ps as *mut u64).cast(),
            (&mut px as *mut u64).cast(),
            (&mut py as *mut u64).cast(),
            (&mut n_a as *mut i32).cast(),
            (&mut k_a as *mut i32).cast(),
            (&mut b_a as *mut i32).cast(),
            (&mut add as *mut i32).cast(),
        ];
        launch_v15(kernel.0, kernel.1, dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_mlp_gate_up_swiglu(
        dl: &Dflash2Launch<'_>,
        d: &Dflash2Gpu,
        l: usize,
        x: u64,
        mid: u64,
        blk: usize,
    ) -> Result<()> {
        launch_dflash2_proj(dl, d, l, Dflash2Proj::GateUp, x, d.blk_mlp_gu.device_ptr(), blk)?;
        let mut p_gu = d.blk_mlp_gu.device_ptr();
        let mut p_mid = mid;
        let mut b_a = blk as i32;
        let mut inter = DFLASH2_INTERMEDIATE as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut p_gu as *mut u64).cast(),
            (&mut p_mid as *mut u64).cast(),
            (&mut b_a as *mut i32).cast(),
            (&mut inter as *mut i32).cast(),
        ];
        launch_v15(dl.k.swiglu, v15_swiglu_launch(blk), dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_post_conv_rmsnorm(
        dl: &Dflash2Launch<'_>,
        func: &CudaFunction,
        x_coeffs_base: (u64, u64, u64),
        residual: u64,
        norm_w: u64,
        out_and_residual_out: (u64, u64),
        blk: usize,
    ) -> Result<()> {
        let (mut px, mut pc, mut pb) = x_coeffs_base;
        let (mut pr, mut pw) = (residual, norm_w);
        let (mut po, mut pro) = out_and_residual_out;
        let (mut b_a, mut blk_a, mut h_a, mut eps_a) =
            (blk as i32, blk as i32, DFLASH2_HIDDEN as i32, dl.eps);
        let mut args: [*mut c_void; 11] = [
            (&mut px as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut pr as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pro as *mut u64).cast(),
            (&mut b_a as *mut i32).cast(),
            (&mut blk_a as *mut i32).cast(),
            (&mut h_a as *mut i32).cast(),
            (&mut eps_a as *mut f32).cast(),
        ];
        launch_v15(func, v19_dflash2_conv_rmsnorm_launch(blk), dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_proj(
        dl: &Dflash2Launch<'_>,
        d: &Dflash2Gpu,
        l: usize,
        proj: Dflash2Proj,
        x: u64,
        y: u64,
        rows: usize,
    ) -> Result<()> {
        let (h, inter) = (DFLASH2_HIDDEN, DFLASH2_INTERMEDIATE);
        let (n, k) = match proj {
            Dflash2Proj::Qkv => (DFLASH2_QKV_ROWS, h),
            Dflash2Proj::Kv => (DFLASH2_KV_ROWS, h),
            Dflash2Proj::O => (h, h),
            Dflash2Proj::GateUp => (2 * inter, h),
            Dflash2Proj::Down => (h, inter),
        };
        let Some(fp8) = d.fp8.as_ref() else {
            let ly = &d.layout.layers[l];
            let off = match proj {
                Dflash2Proj::Qkv => ly.qkv_proj,
                Dflash2Proj::Kv => ly.kv_proj,
                Dflash2Proj::O => ly.o_proj,
                Dflash2Proj::GateUp => ly.gate_up_proj,
                Dflash2Proj::Down => ly.down_proj,
            };
            return launch_dflash2_gemv_rows(dl, d.w(off), x, y, n, k, rows);
        };
        let fl = &fp8.layout.layers[l];
        let m = match proj {
            Dflash2Proj::Qkv => fl.qkv,
            Dflash2Proj::Kv => fl.kv(),
            Dflash2Proj::O => fl.o,
            Dflash2Proj::GateUp => fl.gate_up,
            Dflash2Proj::Down => fl.down,
        };
        debug_assert_eq!((m.n, m.k), (n, k));
        launch_dflash2_gemv_fp8_rows(dl, fp8, m, x, y, rows)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_gemv_fp8_rows(
        dl: &Dflash2Launch<'_>,
        fp8: &Dflash2Fp8Weights,
        m: Dflash2Fp8Mat,
        x: u64,
        y: u64,
        rows: usize,
    ) -> Result<()> {
        let Some(tc) = dl.k.gemv_fp8_tc_v17 else {
            bail!("DFlash2 FP8 linears loaded without `dflash2_gemv_fp8_tc_b8_v17_sm120`");
        };
        let (n, k) = (m.n, m.k);
        let kernel = (tc, v17_tc_gemv_launch(n));
        for (off, cnt) in dflash2_gemv_chunks(rows) {
            launch_dflash2_gemv_fp8(
                dl,
                kernel,
                (fp8.w(m), fp8.s(m)),
                (x + (off * k * 2) as u64, y + (off * n * 2) as u64),
                n,
                k,
                cnt,
            )?;
        }
        Ok(())
    }

    pub(in crate::gpu_engine) fn launch_dflash2_rmsnorm(
        dl: &Dflash2Launch<'_>,
        x: u64,
        residual: u64,
        weight: u64,
        out: u64,
        residual_out: u64,
        b: usize,
    ) -> Result<()> {
        let (mut px, mut pr, mut pw, mut po, mut pro) = (x, residual, weight, out, residual_out);
        let (mut b_a, mut h_a, mut eps_a) = (b as i32, DFLASH2_HIDDEN as i32, dl.eps);
        let mut args: [*mut c_void; 8] = [
            (&mut px as *mut u64).cast(),
            (&mut pr as *mut u64).cast(),
            (&mut pw as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut pro as *mut u64).cast(),
            (&mut b_a as *mut i32).cast(),
            (&mut h_a as *mut i32).cast(),
            (&mut eps_a as *mut f32).cast(),
        ];
        launch_v15(dl.k.rmsnorm, v15_rmsnorm_launch(b), dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_grouped_conv(
        dl: &Dflash2Launch<'_>,
        x: u64,
        coeffs: u64,
        base_kernel: u64,
        out: u64,
        side: i32,
        blk: usize,
    ) -> Result<()> {
        let (mut px, mut pc, mut pb, mut po) = (x, coeffs, base_kernel, out);
        let (mut b_a, mut side_a, mut blk_a) = (blk as i32, side, blk as i32);
        let mut args: [*mut c_void; 7] = [
            (&mut px as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut b_a as *mut i32).cast(),
            (&mut side_a as *mut i32).cast(),
            (&mut blk_a as *mut i32).cast(),
        ];
        launch_v15(
            dl.k.grouped_conv,
            v15_grouped_conv_launch(blk),
            dl.stream,
            dl.use_pdl,
            &mut args,
        )
    }

    pub(in crate::gpu_engine) fn launch_dflash2_conv_pre(
        dl: &Dflash2Launch<'_>,
        d: &Dflash2Gpu,
        (proj_w, base_kernel): (u64, u64),
        (x, coeffs, out): (u64, u64, u64),
        blk: usize,
    ) -> Result<()> {
        const CONV_PROJ_N: usize = 512;
        let Some(func) = dl.conv_proj_v21() else {
            launch_dflash2_gemv(dl, proj_w, x, coeffs, CONV_PROJ_N, DFLASH2_HIDDEN, blk)?;
            return launch_dflash2_grouped_conv(dl, x, coeffs, base_kernel, out, 0, blk);
        };
        let (mut pw, mut px, mut pc, mut pb, mut po) = (proj_w, x, coeffs, base_kernel, out);
        let mut p_done = d.conv_done.device_ptr();
        let (mut n_a, mut k_a) = (CONV_PROJ_N as i32, DFLASH2_HIDDEN as i32);
        let (mut b_a, mut side_a, mut blk_a) = (blk as i32, 0i32, blk as i32);
        let mut args: [*mut c_void; 11] = [
            (&mut pw as *mut u64).cast(),
            (&mut px as *mut u64).cast(),
            (&mut pc as *mut u64).cast(),
            (&mut pb as *mut u64).cast(),
            (&mut po as *mut u64).cast(),
            (&mut p_done as *mut u64).cast(),
            (&mut n_a as *mut i32).cast(),
            (&mut k_a as *mut i32).cast(),
            (&mut b_a as *mut i32).cast(),
            (&mut side_a as *mut i32).cast(),
            (&mut blk_a as *mut i32).cast(),
        ];
        launch_v15(func, v21_dflash2_conv_proj_launch(CONV_PROJ_N), dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_qk_norm_rope(
        dl: &Dflash2Launch<'_>,
        d: &Dflash2Gpu,
        l: usize,
        buf: u64,
        start_pos_ptr: u64,
        b: usize,
        write_ctx: bool,
    ) -> Result<()> {
        let ly = &d.layout.layers[l];
        let mut p_buf = buf;
        let mut p_qn = if write_ctx { 0 } else { d.w(ly.q_norm) };
        let mut p_kn = d.w(ly.k_norm);
        let (mut p_kr, mut p_vr) = if write_ctx {
            (d.k_ring(l), d.v_ring(l))
        } else {
            (0, 0)
        };
        let mut p_pos = start_pos_ptr;
        let mut b_a = b as i32;
        let mut nq = DFLASH2_NUM_Q_HEADS as i32;
        let mut nkv = DFLASH2_NUM_KV_HEADS as i32;
        let mut hd = DFLASH2_HEAD_DIM as i32;
        let mut eps = d.cfg.rms_norm_eps;
        let mut theta = d.cfg.rope_theta;
        let mut wc = i32::from(write_ctx);
        let mut args: [*mut c_void; 13] = [
            (&mut p_buf as *mut u64).cast(),
            (&mut p_qn as *mut u64).cast(),
            (&mut p_kn as *mut u64).cast(),
            (&mut p_kr as *mut u64).cast(),
            (&mut p_vr as *mut u64).cast(),
            (&mut p_pos as *mut u64).cast(),
            (&mut b_a as *mut i32).cast(),
            (&mut nq as *mut i32).cast(),
            (&mut nkv as *mut i32).cast(),
            (&mut hd as *mut i32).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut theta as *mut f32).cast(),
            (&mut wc as *mut i32).cast(),
        ];
        launch_v15(
            dl.k.qk_norm_rope_kv,
            v15_qk_norm_rope_launch(b, write_ctx),
            dl.stream,
            dl.use_pdl,
            &mut args,
        )
    }

    pub(in crate::gpu_engine) fn launch_dflash2_embed(
        dl: &Dflash2Launch<'_>,
        d: &Dflash2Gpu,
        embed_tokens: u64,
        out: u64,
        blk: usize,
    ) -> Result<()> {
        let mut p_emb = embed_tokens;
        let mut p_anchor = d.ctrl_ptr(0);
        let mut mask = d.cfg.mask_token_id;
        let mut p_out = out;
        let mut bs = blk as i32;
        let mut hs = DFLASH2_HIDDEN as i32;
        let mut args: [*mut c_void; 6] = [
            (&mut p_emb as *mut u64).cast(),
            (&mut p_anchor as *mut u64).cast(),
            (&mut mask as *mut i32).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut bs as *mut i32).cast(),
            (&mut hs as *mut i32).cast(),
        ];
        launch_v15(dl.k.embed_block, v15_embed_block_launch(), dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_attn_sliding(
        dl: &Dflash2Launch<'_>,
        d: &Dflash2Gpu,
        l: usize,
        prefix_ptr: u64,
        blk: usize,
    ) -> Result<()> {
        let mut p_qkv = d.blk_qkv.device_ptr();
        let mut p_kr = d.k_ring(l);
        let mut p_vr = d.v_ring(l);
        let mut p_prefix = prefix_ptr;
        let mut p_out = d.blk_attn_out.device_ptr();
        let mut p_po = d.splitkv_out.device_ptr();
        let mut p_pm = d.splitkv_m.device_ptr();
        let mut p_pl = d.splitkv_l.device_ptr();
        let v21 = dl.attn_v21();
        let mut splits = dflash2_attn_splits(v21.is_some());
        let mut causal = 1i32;
        let mut args: [*mut c_void; 10] = [
            (&mut p_qkv as *mut u64).cast(),
            (&mut p_kr as *mut u64).cast(),
            (&mut p_vr as *mut u64).cast(),
            (&mut p_prefix as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_po as *mut u64).cast(),
            (&mut p_pm as *mut u64).cast(),
            (&mut p_pl as *mut u64).cast(),
            (&mut splits as *mut i32).cast(),
            (&mut causal as *mut i32).cast(),
        ];
        let (func, dims) = (dl.k.attn_sliding_v21, v21_dflash2_attn_tc_launch(blk, splits));
        launch_v15(func, dims, dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_attn_reduce(dl: &Dflash2Launch<'_>, d: &Dflash2Gpu, blk: usize) -> Result<()> {
        let mut p_out = d.blk_attn_out.device_ptr();
        let mut p_po = d.splitkv_out.device_ptr();
        let mut p_pm = d.splitkv_m.device_ptr();
        let mut p_pl = d.splitkv_l.device_ptr();
        let mut splits = dflash2_attn_splits(true);
        let mut b_a = blk as i32;
        let mut args: [*mut c_void; 6] = [
            (&mut p_po as *mut u64).cast(),
            (&mut p_pm as *mut u64).cast(),
            (&mut p_pl as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut splits as *mut i32).cast(),
            (&mut b_a as *mut i32).cast(),
        ];
        launch_v15(
            dl.k.attn_reduce,
            v15_attn_reduce_launch(blk),
            dl.stream,
            dl.use_pdl,
            &mut args,
        )
    }

    pub(in crate::gpu_engine) fn launch_dflash2_selector_walk(dl: &Dflash2Launch<'_>, d: &Dflash2Gpu, s: &ScratchGpu, rows: usize) -> Result<()> {
        let mut p_cand = d.cand_ids.device_ptr();
        let mut p_unary = d.cand_probs.device_ptr();
        let mut p_proj = d.blk_proj_hidden.device_ptr();
        let mut p_pred = d.w(d.layout.pred_codebook);
        let mut p_succ = d.w(d.layout.succ_codebook);
        let mut p_anchor = d.ctrl_ptr(0);
        let mut p_sf32 = s.d_sample_f32.device_ptr();
        let mut p_ru32 = s.d_rng_u32.device_ptr();
        let mut p_draft = s.mtp_draft_ids_dev.device_ptr();
        let mut p_tids = s.draft_topk_ids.device_ptr();
        let mut p_tprobs = s.draft_topk_probs.device_ptr();
        let mut p_tlens = s.draft_topk_lens.device_ptr();
        let mut steps = rows as i32;
        let mut top_k = DFLASH2_SELECTOR_TOP_K as i32;
        let mut stride = LMHEAD_TOPK_MAX_K as i32;
        let mut rank = DFLASH2_SELECTOR_RANK as i32;
        let mut args: [*mut c_void; 16] = [
            (&mut p_cand as *mut u64).cast(),
            (&mut p_unary as *mut u64).cast(),
            (&mut p_proj as *mut u64).cast(),
            (&mut p_pred as *mut u64).cast(),
            (&mut p_succ as *mut u64).cast(),
            (&mut p_anchor as *mut u64).cast(),
            (&mut p_sf32 as *mut u64).cast(),
            (&mut p_ru32 as *mut u64).cast(),
            (&mut p_draft as *mut u64).cast(),
            (&mut p_tids as *mut u64).cast(),
            (&mut p_tprobs as *mut u64).cast(),
            (&mut p_tlens as *mut u64).cast(),
            (&mut steps as *mut i32).cast(),
            (&mut top_k as *mut i32).cast(),
            (&mut stride as *mut i32).cast(),
            (&mut rank as *mut i32).cast(),
        ];
        launch_v15(dl.k.selector_walk, v15_selector_walk_launch(), dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_capture_tap(
        ctx: &DenseCtx<'_>,
        layer: &LayerGpu,
        s: &ScratchGpu,
        b: i32,
    ) -> Result<()> {
        let (Some(tap), Some(func)) = (layer.dflash2_tap, ctx.k.dflash2_capture_tap_v15_sm120.as_ref())
        else {
            return Ok(());
        };
        if ctx.dflash2_taps_bf16 == 0 {
            return Ok(());
        }
        let mut p_x = s.x_in.device_ptr();
        let mut p_taps = ctx.dflash2_taps_bf16;
        let mut b_a = b;
        let mut tap_a = tap as i32;
        let mut h_a = HIDDEN_SIZE as i32;
        let mut args: [*mut c_void; 5] = [
            (&mut p_x as *mut u64).cast(),
            (&mut p_taps as *mut u64).cast(),
            (&mut b_a as *mut i32).cast(),
            (&mut tap_a as *mut i32).cast(),
            (&mut h_a as *mut i32).cast(),
        ];
        launch_v15(func, v15_capture_tap_launch(b as usize), ctx.stream, ctx.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_fc(
        dl: &Dflash2Launch<'_>,
        d: &Dflash2Gpu,
        taps: u64,
        dst: u64,
        rows: usize,
    ) -> Result<()> {
        match d.fp8.as_ref() {
            Some(fp8) => launch_dflash2_gemv_fp8_rows(dl, fp8, fp8.layout.fc, taps, dst, rows),
            None => launch_dflash2_gemv_rows(
                dl,
                d.w(d.layout.fc),
                taps,
                dst,
                DFLASH2_HIDDEN,
                DFLASH2_TAP_ROW_ELEMS,
                rows,
            ),
        }
    }

    pub(in crate::gpu_engine) fn check_dflash2_ingest_rows(d: &Dflash2Gpu, row_offset: usize, count: usize) -> Result<()> {
        if row_offset + count > d.max_tap_b {
            bail!(
                "DFlash2 ingest rows {}..{} exceed taps capacity {}",
                row_offset,
                row_offset + count,
                d.max_tap_b
            );
        }
        Ok(())
    }

    pub(in crate::gpu_engine) fn emit_dflash2_ingest_kernels(
        dl: &Dflash2Launch<'_>,
        k: &Kernels,
        d: &Dflash2Gpu,
        row_offset: usize,
        count: usize,
    ) -> Result<()> {
        let taps = d.taps.device_ptr() + (row_offset * DFLASH2_TAP_ROW_ELEMS * 2) as u64;
        let has_fc_batched = match d.fp8.as_ref() {
            Some(_) => k.v25_multi_slot[V25_DFLASH2_GEMM_FP8].is_some(),
            None => k.v25_multi_slot[V25_DFLASH2_GEMM_BF16].is_some(),
        };
        if let Some(max_tile) = dflash2_ingest_batched_tile_rows(count, has_fc_batched) {
            let mut off = 0usize;
            while off < count {
                let tile = (count - off).min(max_tile);
                let x_tile = taps + (off * DFLASH2_TAP_ROW_ELEMS * 2) as u64;
                let y_tile = d.ctx_hidden.device_ptr() + (off * DFLASH2_HIDDEN * 2) as u64;
                if let Some(fp8) = d.fp8.as_ref() {
                    launch_v25_gemm_fp8(dl, k, fp8, fp8.layout.fc, (x_tile, y_tile), tile)?;
                } else {
                    launch_v25_gemm_bf16(
                        dl,
                        k,
                        d.w(d.layout.fc),
                        (x_tile, y_tile),
                        (DFLASH2_HIDDEN, DFLASH2_TAP_ROW_ELEMS),
                        tile,
                    )?;
                }
                off += tile;
            }
        } else {
            launch_dflash2_fc(dl, d, taps, d.ctx_hidden.device_ptr(), count)?;
        }
        launch_dflash2_rmsnorm(
            dl,
            d.ctx_hidden.device_ptr(),
            0,
            d.w(d.layout.hidden_norm),
            d.ctx_norm.device_ptr(),
            0,
            count,
        )?;
        let has_kv_batched = if d.fp8.is_some() {
            k.v25_multi_slot[V25_DFLASH2_GEMM_FP8].is_some()
        } else {
            k.v25_multi_slot[V25_DFLASH2_GEMM_BF16].is_some()
        };
        for l in 0..DFLASH2_NUM_LAYERS {
            if let Some(max_tile) = dflash2_ingest_batched_tile_rows(count, has_kv_batched) {
                let mut off = 0usize;
                while off < count {
                    let tile = (count - off).min(max_tile);
                    let x_tile = d.ctx_norm.device_ptr() + (off * DFLASH2_HIDDEN * 2) as u64;
                    let y_tile = d.ctx_kv.device_ptr() + (off * DFLASH2_KV_ROWS * 2) as u64;
                    if let Some(fp8) = d.fp8.as_ref() {
                        launch_v25_gemm_fp8(
                            dl,
                            k,
                            fp8,
                            fp8.layout.layers[l].kv(),
                            (x_tile, y_tile),
                            tile,
                        )?;
                    } else {
                        launch_v25_gemm_bf16(
                            dl,
                            k,
                            d.w(d.layout.layers[l].kv_proj),
                            (x_tile, y_tile),
                            (DFLASH2_KV_ROWS, DFLASH2_HIDDEN),
                            tile,
                        )?;
                    }
                    off += tile;
                }
            } else {
                launch_dflash2_proj(
                    dl,
                    d,
                    l,
                    Dflash2Proj::Kv,
                    d.ctx_norm.device_ptr(),
                    d.ctx_kv.device_ptr(),
                    count,
                )?;
            }
            launch_dflash2_qk_norm_rope(
                dl,
                d,
                l,
                d.ctx_kv.device_ptr(),
                d.ctrl_ptr(DFLASH2_CTRL_CTX_START_BYTE_OFF),
                count,
                true,
            )?;
        }
        Ok(())
    }

    pub(in crate::gpu_engine) fn launch_v25_gemm_fp8(
        dl: &Dflash2Launch<'_>,
        k: &Kernels,
        fp8: &Dflash2Fp8Weights,
        m: Dflash2Fp8Mat,
        (x, y): (u64, u64),
        b: usize,
    ) -> Result<()> {
        let (mut pw, mut ps, mut px, mut py) = (fp8.w(m), fp8.s(m), x, y);
        let (mut n_a, mut k_a, mut b_a, mut add) = (m.n as i32, m.k as i32, b as i32, 0i32);
        if super::should_use_v34_dflash2_fp8_gemm(b, k.v34[V34_DFLASH2_GEMM_FP8_M16N8K32].is_some()) {
            return launch_v34(
                k,
                V34_DFLASH2_GEMM_FP8_M16N8K32,
                ((m.n.div_ceil(32) as u32, b.div_ceil(32) as u32, 1), (128, 1, 1)),
                dl.stream,
                dl.use_pdl,
                &mut kernel_args![pw, ps, px, py, n_a, k_a, b_a, add],
            );
        }
        launch_v25(
            k,
            V25_DFLASH2_GEMM_FP8,
            (((m.n / 16) as u32, b.div_ceil(32) as u32, 1), (128, 1, 1)),
            dl.stream,
            dl.use_pdl,
            &mut kernel_args![pw, ps, px, py, n_a, k_a, b_a, add],
        )
    }

    pub(in crate::gpu_engine) fn launch_v25_gemm_bf16(
        dl: &Dflash2Launch<'_>,
        k: &Kernels,
        w: u64,
        (x, y): (u64, u64),
        (n, kdim): (usize, usize),
        b: usize,
    ) -> Result<()> {
        let (mut pw, mut px, mut py) = (w, x, y);
        let (mut n_a, mut k_a, mut b_a, mut add) = (n as i32, kdim as i32, b as i32, 0i32);
        launch_v25(
            k,
            V25_DFLASH2_GEMM_BF16,
            (((n / 16) as u32, b.div_ceil(32) as u32, 1), (128, 1, 1)),
            dl.stream,
            dl.use_pdl,
            &mut kernel_args![pw, px, py, n_a, k_a, b_a, add],
        )
    }

    pub(in crate::gpu_engine) fn launch_dflash2_grouped_conv_rows(
        dl: &Dflash2Launch<'_>,
        (x, coeffs, base_kernel, out): (u64, u64, u64, u64),
        side: i32,
        b: usize,
    ) -> Result<()> {
        let (mut px, mut pc, mut pb, mut po) = (x, coeffs, base_kernel, out);
        let (mut b_a, mut side_a, mut blk_a) = (b as i32, side, DFLASH2_BLOCK_SIZE as i32);
        let mut args: [*mut c_void; 7] = kernel_args![px, pc, pb, po, b_a, side_a, blk_a];
        launch_v15(dl.k.grouped_conv, v15_grouped_conv_launch(b), dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_conv_rmsnorm_rows(
        dl: &Dflash2Launch<'_>,
        func: &CudaFunction,
        (x, coeffs, base_kernel): (u64, u64, u64),
        (residual, norm_w): (u64, u64),
        (out, residual_out): (u64, u64),
        b: usize,
    ) -> Result<()> {
        let (mut px, mut pc, mut pb, mut pr, mut pw) = (x, coeffs, base_kernel, residual, norm_w);
        let (mut po, mut pro) = (out, residual_out);
        let (mut b_a, mut blk_a, mut h_a, mut eps_a) =
            (b as i32, DFLASH2_BLOCK_SIZE as i32, DFLASH2_HIDDEN as i32, dl.eps);
        let mut args: [*mut c_void; 11] =
            kernel_args![px, pc, pb, pr, pw, po, pro, b_a, blk_a, h_a, eps_a];
        launch_v15(func, v19_dflash2_conv_rmsnorm_launch(b), dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_swiglu_rows(dl: &Dflash2Launch<'_>, gate_up: u64, mid: u64, b: usize) -> Result<()> {
        let (mut p_gu, mut p_mid) = (gate_up, mid);
        let (mut b_a, mut inter) = (b as i32, DFLASH2_INTERMEDIATE as i32);
        let mut args: [*mut c_void; 4] = kernel_args![p_gu, p_mid, b_a, inter];
        launch_v15(dl.k.swiglu, v15_swiglu_launch(b), dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_dflash2_attn_reduce_rows(
        dl: &Dflash2Launch<'_>,
        (partial_out, partial_m, partial_l): (u64, u64, u64),
        out: u64,
        num_splits: i32,
        b: usize,
    ) -> Result<()> {
        let (mut p_po, mut p_pm, mut p_pl, mut p_out) = (partial_out, partial_m, partial_l, out);
        let (mut splits, mut b_a) = (num_splits, b as i32);
        let mut args: [*mut c_void; 6] = kernel_args![p_po, p_pm, p_pl, p_out, splits, b_a];
        launch_v15(dl.k.attn_reduce, v15_attn_reduce_launch(b), dl.stream, dl.use_pdl, &mut args)
    }

    pub(in crate::gpu_engine) fn launch_v25_qk_norm_rope(
        dl: &Dflash2Launch<'_>,
        k: &Kernels,
        d: &Dflash2Gpu,
        (l, rings): (usize, u64),
        (buf, row_slots, row_pos): (u64, u64, u64),
        rows: usize,
        write_ctx: bool,
    ) -> Result<()> {
        let ly = &d.layout.layers[l];
        let mut p_buf = buf;
        let mut p_qn = if write_ctx { 0 } else { d.w(ly.q_norm) };
        let mut p_kn = d.w(ly.k_norm);
        let mut p_kr = rings + (2 * l * DFLASH2_RING_KV_LAYER_BYTES) as u64;
        let mut p_vr = rings + ((2 * l + 1) * DFLASH2_RING_KV_LAYER_BYTES) as u64;
        let (mut p_slots, mut p_pos) = (row_slots, row_pos);
        let mut total = rows as i32;
        let (mut nq, mut nkv, mut hd) =
            (DFLASH2_NUM_Q_HEADS as i32, DFLASH2_NUM_KV_HEADS as i32, DFLASH2_HEAD_DIM as i32);
        let mut stride = (CONCURRENT_SPEC_RING_BYTES / 2) as i32;
        let (mut eps, mut theta) = (d.cfg.rms_norm_eps, d.cfg.rope_theta);
        let mut wc = i32::from(write_ctx);
        let heads = if write_ctx {
            DFLASH2_NUM_KV_HEADS
        } else {
            DFLASH2_NUM_Q_HEADS + DFLASH2_NUM_KV_HEADS
        };
        launch_v25(
            k,
            V25_DFLASH2_QK_NORM_ROPE,
            ((heads as u32, rows as u32, 1), (128, 1, 1)),
            dl.stream,
            dl.use_pdl,
            &mut kernel_args![
                p_buf, p_qn, p_kn, p_kr, p_vr, p_slots, p_pos, total, nq, nkv, hd, stride, eps,
                theta, wc
            ],
        )
    }

    pub(in crate::gpu_engine) struct ScratchGpu {
        pub(in crate::gpu_engine) max_b: usize,
        pub(in crate::gpu_engine) token_ids: DeviceBuffer,
        pub(in crate::gpu_engine) mm_slot_for_tok: DeviceBuffer,
        pub(in crate::gpu_engine) pos_t: DeviceBuffer,
        pub(in crate::gpu_engine) pos_h: DeviceBuffer,
        pub(in crate::gpu_engine) pos_w: DeviceBuffer,
        pub(in crate::gpu_engine) hc_streams: DeviceBuffer,
        pub(in crate::gpu_engine) hc_normed: DeviceBuffer,
        pub(in crate::gpu_engine) hc_normed_alt: DeviceBuffer,
        pub(in crate::gpu_engine) hc_streams_alt: DeviceBuffer,
        pub(in crate::gpu_engine) gdn_head_done: DeviceBuffer,
        pub(in crate::gpu_engine) hc_low_partials: DeviceBuffer,
        pub(in crate::gpu_engine) router_done: DeviceBuffer,
        pub(in crate::gpu_engine) hc_low_fp16: DeviceBuffer,
        pub(in crate::gpu_engine) hc_down_up_done: DeviceBuffer,
        pub(in crate::gpu_engine) hc_low: DeviceBuffer,
        pub(in crate::gpu_engine) hc_up: DeviceBuffer,
        pub(in crate::gpu_engine) hc_inject: DeviceBuffer,
        pub(in crate::gpu_engine) last_hc_streams: DeviceBuffer,
        pub(in crate::gpu_engine) mtp_saved_hc: DeviceBuffer,
        pub(in crate::gpu_engine) x_in: DeviceBuffer,
        pub(in crate::gpu_engine) block_out: DeviceBuffer,
        pub(in crate::gpu_engine) qkv_buf: DeviceBuffer,
        pub(in crate::gpu_engine) q_rot_buf: DeviceBuffer,
        pub(in crate::gpu_engine) gate_buf: DeviceBuffer,
        pub(in crate::gpu_engine) z_buf: DeviceBuffer,
        pub(in crate::gpu_engine) a_buf: DeviceBuffer,
        pub(in crate::gpu_engine) b_buf: DeviceBuffer,
        pub(in crate::gpu_engine) k_buf: DeviceBuffer,
        pub(in crate::gpu_engine) v_buf: DeviceBuffer,
        pub(in crate::gpu_engine) attn_out: DeviceBuffer,
        pub(in crate::gpu_engine) router_logits: DeviceBuffer,
        pub(in crate::gpu_engine) topk_ids: DeviceBuffer,
        pub(in crate::gpu_engine) topk_weights: DeviceBuffer,
        pub(in crate::gpu_engine) expert_counts: DeviceBuffer,
        pub(in crate::gpu_engine) expert_offsets: DeviceBuffer,
        pub(in crate::gpu_engine) sorted_tok_slot: DeviceBuffer,
        pub(in crate::gpu_engine) active_experts: DeviceBuffer,
        pub(in crate::gpu_engine) moe_mid: DeviceBuffer,
        pub(in crate::gpu_engine) sh_gate: DeviceBuffer,
        pub(in crate::gpu_engine) sh_up: DeviceBuffer,
        pub(in crate::gpu_engine) sh_out: DeviceBuffer,
        pub(in crate::gpu_engine) sh_gate_scalar: DeviceBuffer,
        pub(in crate::gpu_engine) hc_inject_alpha: DeviceBuffer,
        pub(in crate::gpu_engine) logits: DeviceBuffer,
        pub(in crate::gpu_engine) x_bf16_tmp: DeviceBuffer,
        pub(in crate::gpu_engine) ple_engram_in: DeviceBuffer,
        pub(in crate::gpu_engine) ple_engram_fp16: DeviceBuffer,
        pub(in crate::gpu_engine) ple_engram_fp8: DeviceBuffer,
        pub(in crate::gpu_engine) splitkv_out: DeviceBuffer,
        pub(in crate::gpu_engine) splitkv_m: DeviceBuffer,
        pub(in crate::gpu_engine) splitkv_l: DeviceBuffer,
        pub(in crate::gpu_engine) act_nvfp4_packed: DeviceBuffer,
        pub(in crate::gpu_engine) act_nvfp4_scales: DeviceBuffer,
        pub(in crate::gpu_engine) argmax_partial_vals: DeviceBuffer,
        pub(in crate::gpu_engine) argmax_partial_ids: DeviceBuffer,
        pub(in crate::gpu_engine) argmax_out_ids: DeviceBuffer,
        pub(in crate::gpu_engine) mtp_draft_ids_dev: DeviceBuffer,
        pub(in crate::gpu_engine) mtp_accepted_ids_dev: DeviceBuffer,
        pub(in crate::gpu_engine) d_decode_ctrl: DeviceBuffer,
        pub(in crate::gpu_engine) d_mtp_ctrl: DeviceBuffer,
        pub(in crate::gpu_engine) d_mtp_sync_ctrl: DeviceBuffer,
        pub(in crate::gpu_engine) d_sample_f32: DeviceBuffer,
        pub(in crate::gpu_engine) d_rng_u32: DeviceBuffer,
        pub(in crate::gpu_engine) lmhead_partial_vals: DeviceBuffer,
        pub(in crate::gpu_engine) lmhead_partial_ids: DeviceBuffer,
        pub(in crate::gpu_engine) concurrent_sampled_ids: DeviceBuffer,
        pub(in crate::gpu_engine) target_topk_ids: DeviceBuffer,
        pub(in crate::gpu_engine) target_topk_probs: DeviceBuffer,
        pub(in crate::gpu_engine) target_topk_lens: DeviceBuffer,
        pub(in crate::gpu_engine) draft_topk_ids: UmaDeviceOrVmmBuffer,
        pub(in crate::gpu_engine) draft_topk_probs: UmaDeviceOrVmmBuffer,
        pub(in crate::gpu_engine) draft_topk_lens: UmaDeviceOrVmmBuffer,
        pub(in crate::gpu_engine) mtp_step_topk_ids: DeviceBuffer,
        pub(in crate::gpu_engine) mtp_step_topk_probs: DeviceBuffer,
        pub(in crate::gpu_engine) mtp_step_topk_lens: DeviceBuffer,
        pub(in crate::gpu_engine) d_engram_fp8: UmaDeviceOrVmmBuffer,
        pub(in crate::gpu_engine) moe_slot_out_bf: DeviceBuffer,
        pub(in crate::gpu_engine) gdn_wy_w: DeviceBuffer,
        pub(in crate::gpu_engine) gdn_wy_u: DeviceBuffer,
        pub(in crate::gpu_engine) gdn_wy_k: DeviceBuffer,
        pub(in crate::gpu_engine) gdn_wy_q: DeviceBuffer,
        pub(in crate::gpu_engine) gdn_wy_g: DeviceBuffer,
        pub(in crate::gpu_engine) ple_gate_inv: DeviceBuffer,
        pub(in crate::gpu_engine) v26_x_packed: DeviceBuffer,
        pub(in crate::gpu_engine) v26_x_scales: DeviceBuffer,
        pub(in crate::gpu_engine) v26_x_gs: DeviceBuffer,
        pub(in crate::gpu_engine) v26_mid_packed: DeviceBuffer,
        pub(in crate::gpu_engine) v26_mid_scales: DeviceBuffer,
        pub(in crate::gpu_engine) v26_mid_gs: DeviceBuffer,
        pub(in crate::gpu_engine) v26_tile_offsets: DeviceBuffer,
        pub(in crate::gpu_engine) v27_ws_q: DeviceBuffer,
        pub(in crate::gpu_engine) v27_ws_k: DeviceBuffer,
        pub(in crate::gpu_engine) v27_ws_g: DeviceBuffer,
        pub(in crate::gpu_engine) v27_ws_solve: DeviceBuffer,
        pub(in crate::gpu_engine) v27_ws_mqk: DeviceBuffer,
        pub(in crate::gpu_engine) mm_embeds_buf: Option<DeviceBuffer>,
    }

    impl LiveQwen4Engine {

        pub(in crate::gpu_engine) fn ensure_vocab_mask_buf(&mut self, rows: usize) -> Result<(u64, usize)> {
            let mask_words = self.grammar_vocab.mask_words;
            let cap_rows = rows.max(ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS);
            let need_bytes = cap_rows * mask_words * 4;
            let realloc = self
                .d_vocab_mask
                .as_ref()
                .is_none_or(|buf| buf.bytes() < need_bytes);
            if realloc {
                let buf = self
                    .backend
                    .alloc_device_bytes_raw(need_bytes)
                    .context("alloc pre-top-32 grammar vocab bitmask")?;
                self.d_vocab_mask = Some(buf);
            }
            Ok((
                self.d_vocab_mask.as_ref().expect("allocated").device_ptr(),
                mask_words,
            ))
        }

        pub(in crate::gpu_engine) fn new_grammar_state(
            &mut self,
            schema: &Arc<crate::json_grammar::SchemaNode>,
            ext: &GenerateRequestExt,
            prompt_tokens: &[i32],
        ) -> crate::json_grammar::JsonGrammarState {
            let start_in_think = self.tokenizer.think_open_id().is_some_and(|open| {
                let close = self.tokenizer.think_close_id();
                let open_pos = prompt_tokens.iter().rposition(|&t| t == open);
                let close_pos = close.and_then(|c| prompt_tokens.iter().rposition(|&t| t == c));
                match (open_pos, close_pos) {
                    (Some(o), Some(c)) => o > c,
                    (Some(_), None) => true,
                    _ => false,
                }
            });
            let zdr = ext.contract.as_ref().is_some_and(|c| c.zdr);
            let tenant = VisionCachePolicy::for_request(ext)
                .tenant
                .unwrap_or_default();
            let unconstrained = matches!(
                &**schema,
                crate::json_grammar::SchemaNode::Any
            ) || matches!(
                &**schema,
                crate::json_grammar::SchemaNode::Object(spec) if spec.properties.is_empty()
            );
            if zdr || unconstrained {
                return crate::json_grammar::JsonGrammarState::new(
                    (**schema).clone(),
                    start_in_think,
                    self.tokenizer.think_close_id(),
                );
            }
            let bucket = if tenant.is_empty() {
                "__anon__".to_string()
            } else {
                tenant
            };
            let key = (bucket, schema.content_hash());
            if self.schema_mask_caches.len() >= 16 && !self.schema_mask_caches.contains_key(&key) {
                self.schema_mask_caches.clear();
            }
            let mc = Arc::clone(self.schema_mask_caches.entry(key).or_default());
            crate::json_grammar::JsonGrammarState::new_with_shared_cache(
                (**schema).clone(),
                start_in_think,
                self.tokenizer.think_close_id(),
                mc,
            )
        }

        pub(in crate::gpu_engine) fn upload_grammar_masks(
            &mut self,
            row_masks: &[Arc<[u32]>],
            stream: *mut c_void,
        ) -> Result<(u64, usize)> {
            let b = row_masks.len();
            let (mask_ptr, mask_words) = self.ensure_vocab_mask_buf(b)?;
            let byte_len = b * mask_words * 4;
            let need_pinned = self
                .vocab_mask_pinned
                .as_ref()
                .is_none_or(|p| p.len() < byte_len);
            if need_pinned {
                let cap_bytes = (b.max(ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS)) * mask_words * 4;
                let buf = self
                    .backend
                    .alloc_pinned_host_bytes(cap_bytes)
                    .context("alloc pinned grammar vocab bitmask staging")?;
                self.vocab_mask_pinned = Some(buf);
            }
            let pinned = self.vocab_mask_pinned.as_mut().expect("allocated");
            let dst = &mut pinned.as_mut_slice()[..byte_len];
            let mut off = 0usize;
            for m in row_masks {
                let bytes = u32_slice_as_bytes(m.as_ref());
                dst[off..off + bytes.len()].copy_from_slice(bytes);
                off += bytes.len();
            }
            self.mem_ops
                .memcpy_htod_async(mask_ptr, &pinned.as_slice()[..byte_len], stream)?;
            Ok((mask_ptr, mask_words))
        }

        pub(in crate::gpu_engine) fn sample_masked_from_x_in_row(
            &mut self,
            row_idx: usize,
            gram: &crate::json_grammar::JsonGrammarState,
            sampler: &mut TokenSampler,
            sampling: &SamplingParams,
            generated_tokens: &[i32],
        ) -> Result<i32> {
            let ctx = self.dense_ctx();
            let row_ptr = self.scratch.x_in.device_ptr() + (row_idx * HIDDEN_SIZE * 4) as u64;
            launch_dense(
                &ctx,
                &self.lm_head,
                row_ptr,
                self.scratch.logits.device_ptr(),
                1,
            )?;
            self.sync_and_read_logits(1)?;
            super::mask_host_logits(gram, &self.grammar_vocab, &mut self.host_logits[..VOCAB_SIZE]);
            Ok(sampler.sample(&self.host_logits[..VOCAB_SIZE], sampling, generated_tokens))
        }

        pub(in crate::gpu_engine) fn dispatch_mtp_batch(&self, args: &MtpBatchArgs<'_>) -> Result<()> {
            self.dispatch_mtp_batch_inner(args, None, None, false)
        }

        pub(in crate::gpu_engine) fn dispatch_mtp_batch_inner(
            &self,
            args: &MtpBatchArgs<'_>,
            device_token_ptr: Option<u64>,
            shortlist_out_id_ptr: Option<u64>,
            use_shortlist_for_topk: bool,
        ) -> Result<()> {
            let Some(ref mtp) = self.mtp else {
                return Ok(());
            };
            let b = if device_token_ptr.is_some() {
                1
            } else {
                args.next_tokens.len()
            };
            if b == 0 || b > self.max_prefill_chunk {
                bail!("invalid MTP batch size {b}");
            }
            if (args.kv_start_pos as usize) + b > self.config.max_seq_len {
                bail!(
                    "MTP kv_start_pos {} + {} exceeds max_seq_len {}",
                    args.kv_start_pos,
                    b,
                    self.config.max_seq_len
                );
            }
            let stream = self.backend.raw_stream();
            let b_i32 = b as i32;
            let ctx = self.dense_ctx();

            let mut p_tok = if let Some(dev_ptr) = device_token_ptr {
                dev_ptr
            } else {
                self.mem_ops.memcpy_htod_async(
                    self.scratch.token_ids.device_ptr(),
                    i32_slice_as_bytes(args.next_tokens),
                    stream,
                )?;
                self.scratch.token_ids.device_ptr()
            };
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_t.device_ptr(),
                i32_slice_as_bytes(args.pos_t),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_h.device_ptr(),
                i32_slice_as_bytes(args.pos_h),
                stream,
            )?;
            self.mem_ops.memcpy_htod_async(
                self.scratch.pos_w.device_ptr(),
                i32_slice_as_bytes(args.pos_w),
                stream,
            )?;

            let mut p_emb = self.embed_tokens.device_ptr();
            let mut p_tmp4 = self.scratch.qkv_buf.device_ptr();
            let mut b_arg = b_i32;
            unsafe {
                let mut k_args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut u64).cast(),
                    (&mut p_tok as *mut u64).cast(),
                    (&mut p_tmp4 as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.embed_tokens_to_hc4.launch(
                    (b as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }

            let mut emb_src_ptr = if b == 1 {
                self.scratch.qkv_buf.device_ptr()
            } else {
                self.mem_ops.memcpy_dtod_2d_async(
                    &hc_stream0_gather_2d(
                        self.scratch.x_in.device_ptr(),
                        self.scratch.qkv_buf.device_ptr(),
                        b,
                    ),
                    stream,
                )?;
                self.scratch.x_in.device_ptr()
            };

            let mut p_nw_e = mtp.pre_fc_norm_embedding.device_ptr();
            let mut p_norm_e = self.scratch.attn_out.device_ptr();
            let mut eps = 1e-6f32;
            unsafe {
                let mut k_args: [*mut c_void; 5] = [
                    (&mut emb_src_ptr as *mut u64).cast(),
                    (&mut p_nw_e as *mut u64).cast(),
                    (&mut p_norm_e as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.gemma_rmsnorm_2048.launch(
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }
            launch_dense(
                &ctx,
                &mtp.fc_embedding,
                self.scratch.attn_out.device_ptr(),
                self.scratch.block_out.device_ptr(),
                b_i32,
            )?;

            let mut p_hc_src = args.hc_src_ptr;
            let mut p_nw_h = mtp.pre_fc_norm_hidden.device_ptr();
            let mut p_norm_h = self.scratch.hc_normed.device_ptr();
            unsafe {
                let mut k_args: [*mut c_void; 5] = [
                    (&mut p_hc_src as *mut u64).cast(),
                    (&mut p_nw_h as *mut u64).cast(),
                    (&mut p_norm_h as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.grouped_gemma_rmsnorm_8192.launch(
                    (b as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }
            launch_mtp_fc_hidden(
                &ctx,
                &mtp.fc_hidden,
                self.scratch.hc_normed.device_ptr(),
                self.scratch.hc_up.device_ptr(),
                b_i32 * 4,
            )?;

            let mut p_fe = self.scratch.block_out.device_ptr();
            let mut p_fh = self.scratch.hc_up.device_ptr();
            let mut p_hc = self.scratch.hc_streams.device_ptr();
            unsafe {
                let mut k_args: [*mut c_void; 4] = [
                    (&mut p_fe as *mut u64).cast(),
                    (&mut p_fh as *mut u64).cast(),
                    (&mut p_hc as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.mtp_broadcast_add_4x2048.launch(
                    (b as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut k_args,
                )?;
            }

            let mut hc_state = HcPingPongState::primary();
            let fuse_final = matches!(args.lm_head_mode, LmHeadMode::AllTokens)
                || (matches!(
                    args.lm_head_mode,
                    LmHeadMode::LastToken | LmHeadMode::LastTokenGpuTopK { .. }
                ) && b == 1);
            let mtp_next_hc = if fuse_final {
                Some(&mtp.final_hc)
            } else {
                None
            };
            dispatch_layer(
                &ctx,
                &mtp.layer0,
                mtp_next_hc,
                &self.scratch,
                (b_i32, args.kv_start_pos),
                None,
                &mut hc_state,
            )?;

            match args.lm_head_mode {
                LmHeadMode::Skip => {}
                LmHeadMode::LastToken => {
                    let last_hc =
                        self.scratch.hc_streams.device_ptr() + ((b - 1) * HC_STREAM_BYTES) as u64;
                    let final_x_fp16 = launch_hc_mix_at(
                        &ctx,
                        &mtp.final_hc,
                        &self.scratch,
                        last_hc,
                        1,
                        &mut hc_state,
                    )?;
                    launch_dense_with_fp16x(
                        &ctx,
                        &self.lm_head,
                        self.scratch.x_in.device_ptr(),
                        final_x_fp16,
                        self.scratch.logits.device_ptr(),
                        1,
                    )?;
                    if let Some(out_id_ptr) = shortlist_out_id_ptr {
                        dispatch_gpu_argmax(&ctx, &self.scratch, out_id_ptr, 1)?;
                    }
                }
                LmHeadMode::LastTokenGpuTopK { top_k } => {
                    let last_hc =
                        self.scratch.hc_streams.device_ptr() + ((b - 1) * HC_STREAM_BYTES) as u64;
                    let final_x_fp16 = launch_hc_mix_at(
                        &ctx,
                        &mtp.final_hc,
                        &self.scratch,
                        last_hc,
                        1,
                        &mut hc_state,
                    )?;
                    let out_id_ptr = shortlist_out_id_ptr.unwrap_or(0u64);
                    let short_partials = if use_shortlist_for_topk
                        && let Some(short_dev) = self.lm_head_shortlist_ids.as_ref()
                    {
                        dispatch_shortlist_lmhead_topk_b8(
                            &ctx,
                            &self.lm_head,
                            &self.scratch,
                            (self.scratch.x_in.device_ptr(), final_x_fp16),
                            (short_dev.device_ptr(), self.shortlist_ids_host.len() as i32),
                            1,
                            top_k,
                        )?
                    } else {
                        None
                    };
                    let num_partials = if let Some(p) = short_partials {
                        p
                    } else {
                        let ok = dispatch_fused_lmhead_topk(
                            &ctx,
                            &self.lm_head,
                            &self.scratch,
                            (self.scratch.x_in.device_ptr(), final_x_fp16),
                            1,
                            top_k,
                        )?;
                        if !ok {
                            bail!(
                                "MTP eager LastTokenGpuTopK requires NVFP4 lm_head + V8 topk kernels"
                            );
                        }
                        ctx.sm_grid.full_lmhead_partials
                    };
                    dispatch_topk_softmax_filter_reduce(
                        &ctx,
                        &self.scratch,
                        num_partials,
                        top_k,
                        100,
                        (
                            self.scratch.mtp_step_topk_ids.device_ptr(),
                            self.scratch.mtp_step_topk_probs.device_ptr(),
                            self.scratch.mtp_step_topk_lens.device_ptr(),
                            out_id_ptr,
                        ),
                        1,
                    )?;
                }
                LmHeadMode::AllTokens => {
                    let final_x_fp16 =
                        launch_hc_mix(&ctx, &mtp.final_hc, &self.scratch, b_i32, &mut hc_state)?;
                    launch_dense_with_fp16x(
                        &ctx,
                        &self.lm_head,
                        self.scratch.x_in.device_ptr(),
                        final_x_fp16,
                        self.scratch.logits.device_ptr(),
                        b_i32,
                    )?;
                    if let Some(out_id_ptr) = shortlist_out_id_ptr {
                        dispatch_gpu_argmax(&ctx, &self.scratch, out_id_ptr, b_i32)?;
                    }
                }
            }
            debug_assert!(!hc_state.next_norm_down_done);
            Ok(())
        }

        pub(in crate::gpu_engine) fn sync_draft_overrides_to_dev(
            &mut self,
            original: &[i32],
            merged: &[i32],
            point_mass_mask: u8,
            is_stochastic: bool,
        ) -> Result<()> {
            const PINNED_DRAFT_IDS_OFF: usize = 512;
            const PINNED_PM_IDS_OFF: usize = 544;
            const PINNED_PM_PROBS_OFF: usize = 576;
            const PINNED_PM_LENS_OFF: usize = 608;

            if merged.is_empty() || (original == merged && (!is_stochastic || point_mass_mask == 0))
            {
                return Ok(());
            }
            self.ensure_decode_step_pinned()?;
            let count = merged.len().min(MAX_VERIFY_DRAFTS);
            let stream = self.backend.raw_stream();
            {
                let pinned = self
                    .decode_step_pinned
                    .as_mut()
                    .expect("decode_step_pinned allocated");
                let buf = pinned.as_mut_slice();
                if original != merged {
                    let id_bytes = i32_slice_as_bytes(&merged[..count]);
                    buf[PINNED_DRAFT_IDS_OFF..PINNED_DRAFT_IDS_OFF + id_bytes.len()]
                        .copy_from_slice(id_bytes);
                }
                if is_stochastic && point_mass_mask != 0 {
                    for (j, &tok) in merged.iter().take(count).enumerate() {
                        if (point_mass_mask & (1u8 << j)) != 0 {
                            let off_i = PINNED_PM_IDS_OFF + j * 4;
                            let off_p = PINNED_PM_PROBS_OFF + j * 4;
                            let off_l = PINNED_PM_LENS_OFF + j * 4;
                            buf[off_i..off_i + 4].copy_from_slice(&tok.to_le_bytes());
                            buf[off_p..off_p + 4].copy_from_slice(&1.0f32.to_le_bytes());
                            buf[off_l..off_l + 4].copy_from_slice(&1i32.to_le_bytes());
                        }
                    }
                }
            }
            let pinned = self
                .decode_step_pinned
                .as_ref()
                .expect("decode_step_pinned allocated");
            let raw = pinned.as_slice();
            if original != merged {
                unsafe {
                    self.backend.copy_htod_async_on_stream(
                        self.scratch.mtp_draft_ids_dev.device_ptr(),
                        &raw[PINNED_DRAFT_IDS_OFF..PINNED_DRAFT_IDS_OFF + count * 4],
                        stream,
                    )?;
                }
            }
            if is_stochastic && point_mass_mask != 0 {
                let ids_base = self.scratch.draft_topk_ids.device_ptr();
                let probs_base = self.scratch.draft_topk_probs.device_ptr();
                let lens_base = self.scratch.draft_topk_lens.device_ptr();
                for j in 0..count {
                    if (point_mass_mask & (1u8 << j)) != 0 {
                        let off_i = PINNED_PM_IDS_OFF + j * 4;
                        let off_p = PINNED_PM_PROBS_OFF + j * 4;
                        let off_l = PINNED_PM_LENS_OFF + j * 4;
                        let slot_stride = (j * LMHEAD_TOPK_MAX_K * 4) as u64;
                        unsafe {
                            self.backend.copy_htod_async_on_stream(
                                ids_base + slot_stride,
                                &raw[off_i..off_i + 4],
                                stream,
                            )?;
                            self.backend.copy_htod_async_on_stream(
                                probs_base + slot_stride,
                                &raw[off_p..off_p + 4],
                                stream,
                            )?;
                            self.backend.copy_htod_async_on_stream(
                                lens_base + (j * 4) as u64,
                                &raw[off_l..off_l + 4],
                                stream,
                            )?;
                        }
                    }
                }
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn run_mtp_kv_sync_only(
            &mut self,
            hc_src_ptr: u64,
            sync_tokens: &[i32],
            kv_start_pos: i32,
            rope_start_pos: i32,
        ) -> Result<()> {
            let sync_b = sync_tokens.len();
            let mut pos_arr = [0i32; MAX_DECODE_BATCH];
            let pos_vec: Vec<i32>;
            let pos_slice: &[i32] = if sync_b <= MAX_DECODE_BATCH {
                for (i, slot) in pos_arr.iter_mut().take(sync_b).enumerate() {
                    *slot = rope_start_pos + i as i32;
                }
                &pos_arr[..sync_b]
            } else {
                pos_vec = (0..sync_b).map(|i| rope_start_pos + i as i32).collect();
                &pos_vec
            };
            let want_graph = !self.mtp_draft_graph_failed
                && can_use_mtp_sync_graph(
                    self.use_cuda_graphs,
                    self.kv_cache_dtype,
                    self.kernels.supports_fp8_devpos(),
                    true,
                    sync_b,
                );
            if want_graph {
                let slot = sync_b - 1;
                if self.mtp_kv_sync_only_graphs[slot].is_none() {
                    match self.capture_mtp_sync_graph(sync_b, MtpGraphMode::KvSyncOnly) {
                        Ok(g) => {
                            self.mtp_kv_sync_only_graphs[slot] = Some(g);
                        }
                        Err(err) => {
                            warn!(error = %err, sync_b, "MTP KV-sync-only graph capture failed; falling back to eager");
                            self.mtp_draft_graph_failed = true;
                        }
                    }
                }
                if !self.mtp_draft_graph_failed && self.mtp_kv_sync_only_graphs[slot].is_some() {
                    let stream = self.backend.raw_stream();
                    if hc_src_ptr != self.scratch.hc_streams.device_ptr() {
                        self.mem_ops.memcpy_dtod_async(
                            self.scratch.hc_streams.device_ptr(),
                            hc_src_ptr,
                            sync_b * HC_STREAM_BYTES,
                            stream,
                        )?;
                    }
                    if sync_b == 1 {
                        self.upload_mtp_ctrl_slot(
                            0,
                            Some(sync_tokens[0]),
                            rope_start_pos,
                            kv_start_pos,
                        )?;
                    } else {
                        self.upload_mtp_sync_inputs(sync_tokens, pos_slice, kv_start_pos)?;
                    }
                    self.mtp_kv_sync_only_graphs[slot]
                        .as_ref()
                        .expect("kv_sync_only graph captured")
                        .launch_on(&self.backend)?;
                    return Ok(());
                }
            }
            self.dispatch_mtp_batch(&MtpBatchArgs {
                hc_src_ptr,
                next_tokens: sync_tokens,
                pos_t: pos_slice,
                pos_h: pos_slice,
                pos_w: pos_slice,
                kv_start_pos,
                lm_head_mode: LmHeadMode::Skip,
            })
        }

        pub(in crate::gpu_engine) fn copy_mtp_step_topk_to_draft_slot(&self, step: usize) -> Result<()> {
            let stream = self.backend.raw_stream();
            let slot_bytes = LMHEAD_TOPK_MAX_K * 4;
            let slot_off = (step * slot_bytes) as u64;
            self.mem_ops.memcpy_dtod_async(
                self.scratch.draft_topk_ids.device_ptr() + slot_off,
                self.scratch.mtp_step_topk_ids.device_ptr(),
                slot_bytes,
                stream,
            )?;
            self.mem_ops.memcpy_dtod_async(
                self.scratch.draft_topk_probs.device_ptr() + slot_off,
                self.scratch.mtp_step_topk_probs.device_ptr(),
                slot_bytes,
                stream,
            )?;
            self.mem_ops.memcpy_dtod_async(
                self.scratch.draft_topk_lens.device_ptr() + (step * 4) as u64,
                self.scratch.mtp_step_topk_lens.device_ptr(),
                4,
                stream,
            )?;
            Ok(())
        }

        pub(in crate::gpu_engine) fn run_mtp_sync_and_draft(
            &mut self,
            req: &MtpDraftRequest<'_>,
            sampler: &mut TokenSampler,
            gpu_rng_step: &mut u32,
        ) -> Result<(Vec<i32>, Vec<TokenDistribution>)> {
            let sync_b = req.sync_tokens.len();
            let mut pos_arr = [0i32; MAX_DECODE_BATCH];
            let pos_vec: Vec<i32>;
            let pos_slice: &[i32] = if sync_b <= MAX_DECODE_BATCH {
                for (i, slot) in pos_arr.iter_mut().take(sync_b).enumerate() {
                    *slot = req.rope_start_pos + i as i32;
                }
                &pos_arr[..sync_b]
            } else {
                pos_vec = (0..sync_b).map(|i| req.rope_start_pos + i as i32).collect();
                &pos_vec
            };

            if req.out_mode != DecodeOutputMode::LogitsOnly {
                let is_stochastic = req.out_mode == DecodeOutputMode::GpuStochasticTop32;
                let use_fused_topk = self.can_use_fused_nvfp4_lmhead_topk();
                let num_drafts = req.num_drafts.min(MAX_VERIFY_DRAFTS);
                let draft_base = self.scratch.mtp_draft_ids_dev.device_ptr();
                let use_shortlist = false;
                let graph_mode = match (is_stochastic, use_shortlist) {
                    (false, true) => MtpGraphMode::ShortlistGreedy,
                    (false, false) => MtpGraphMode::FullVocabGreedy,
                    (true, true) => MtpGraphMode::ShortlistStochastic,
                    (true, false) => MtpGraphMode::FullVocabStochastic,
                };

                let want_mtp_graph = !self.mtp_draft_graph_failed
                    && can_use_mtp_sync_graph(
                        self.use_cuda_graphs,
                        self.kv_cache_dtype,
                        self.kernels.supports_fp8_devpos(),
                        true,
                        sync_b,
                    );
                let can_chain_single_graph = want_mtp_graph
                    && (1..=4).contains(&num_drafts)
                    && self.kernels.mtp_advance_ctrl_sm120.is_some();

                if can_chain_single_graph
                    && self
                        .mtp_chained_graphs
                        .get(graph_mode, num_drafts, sync_b)
                        .is_none()
                {
                    match self.capture_mtp_chained_graph(sync_b, num_drafts, graph_mode) {
                        Ok(graph) => {
                            info!(
                                sync_b,
                                num_drafts,
                                shortlist = use_shortlist,
                                stochastic = is_stochastic,
                                "captured V9 single-graph multi-step MTP CUDA Graph"
                            );
                            self.mtp_chained_graphs
                                .set(graph_mode, num_drafts, sync_b, graph);
                        }
                        Err(err) => {
                            warn!(
                                error = %err,
                                sync_b,
                                num_drafts,
                                "V9 chained MTP CUDA Graph capture failed; falling back to per-step MTP graph"
                            );
                        }
                    }
                }

                if can_chain_single_graph
                    && self
                        .mtp_chained_graphs
                        .get(graph_mode, num_drafts, sync_b)
                        .is_some()
                {
                    let end_kv =
                        (req.kv_start_pos as usize) + sync_b + num_drafts.saturating_sub(1);
                    if end_kv > self.config.max_seq_len {
                        bail!(
                            "graphed MTP kv_start_pos {} + sync {} + drafts {} exceeds max_seq_len {}",
                            req.kv_start_pos,
                            sync_b,
                            num_drafts,
                            self.config.max_seq_len
                        );
                    }
                    let stream = self.backend.raw_stream();
                    if req.hc_src_ptr != self.scratch.hc_streams.device_ptr() {
                        self.mem_ops.memcpy_dtod_async(
                            self.scratch.hc_streams.device_ptr(),
                            req.hc_src_ptr,
                            sync_b * HC_STREAM_BYTES,
                            stream,
                        )?;
                    }
                    if use_fused_topk {
                        self.upload_gpu_sample_ctrl(0, req.sampling, req.req_seed, *gpu_rng_step)?;
                        *gpu_rng_step = gpu_rng_step.wrapping_add(1);
                    }
                    self.upload_mtp_ctrl_slot(
                        0,
                        Some(req.sync_tokens[0]),
                        req.rope_start_pos,
                        req.kv_start_pos,
                    )?;
                    if sync_b > 1 {
                        self.upload_mtp_sync_inputs(req.sync_tokens, pos_slice, req.kv_start_pos)?;
                    }
                    let chained = self
                        .mtp_chained_graphs
                        .get(graph_mode, num_drafts, sync_b)
                        .expect("chained MTP graph verified above");
                    chained.launch_on(&self.backend)?;
                    let raw_ids = self.sync_and_read_i32_ids(draft_base, num_drafts)?;
                    let draft_toks = raw_ids[..num_drafts].to_vec();
                    let draft_dists = draft_toks
                        .iter()
                        .map(|&tok| TokenDistribution {
                            entries: vec![(tok, 1.0)],
                        })
                        .collect();
                    return Ok((draft_toks, draft_dists));
                }

                if want_mtp_graph {
                    let sync_slot = sync_b - 1;
                    let has_sync = match graph_mode {
                        MtpGraphMode::ShortlistGreedy => {
                            self.mtp_sync_graphs_shortlist[sync_slot].is_some()
                        }
                        MtpGraphMode::FullVocabGreedy => {
                            self.mtp_sync_graphs_full[sync_slot].is_some()
                        }
                        MtpGraphMode::ShortlistStochastic => {
                            self.mtp_sync_graphs_shortlist_stoch[sync_slot].is_some()
                        }
                        MtpGraphMode::FullVocabStochastic => {
                            self.mtp_sync_graphs_full_stoch[sync_slot].is_some()
                        }
                        MtpGraphMode::KvSyncOnly => false,
                    };
                    if !has_sync {
                        match self.capture_mtp_sync_graph(sync_b, graph_mode) {
                            Ok(graph) => {
                                info!(
                                    sync_b,
                                    shortlist = use_shortlist,
                                    stochastic = is_stochastic,
                                    "captured single unbroken FP8 MTP sync+draft CUDA Graph"
                                );
                                match graph_mode {
                                    MtpGraphMode::ShortlistGreedy => {
                                        self.mtp_sync_graphs_shortlist[sync_slot] = Some(graph);
                                    }
                                    MtpGraphMode::FullVocabGreedy => {
                                        self.mtp_sync_graphs_full[sync_slot] = Some(graph);
                                    }
                                    MtpGraphMode::ShortlistStochastic => {
                                        self.mtp_sync_graphs_shortlist_stoch[sync_slot] =
                                            Some(graph);
                                    }
                                    MtpGraphMode::FullVocabStochastic => {
                                        self.mtp_sync_graphs_full_stoch[sync_slot] = Some(graph);
                                    }
                                    MtpGraphMode::KvSyncOnly => {}
                                }
                            }
                            Err(err) => {
                                warn!(
                                    error = %err,
                                    sync_b,
                                    "MTP sync+draft CUDA Graph capture failed; falling back to eager MTP draft"
                                );
                                self.mtp_draft_graph_failed = true;
                            }
                        }
                    }
                    let has_b1 = match graph_mode {
                        MtpGraphMode::ShortlistGreedy => {
                            self.mtp_sync_graphs_shortlist[0].is_some()
                        }
                        MtpGraphMode::FullVocabGreedy => self.mtp_sync_graphs_full[0].is_some(),
                        MtpGraphMode::ShortlistStochastic => {
                            self.mtp_sync_graphs_shortlist_stoch[0].is_some()
                        }
                        MtpGraphMode::FullVocabStochastic => {
                            self.mtp_sync_graphs_full_stoch[0].is_some()
                        }
                        MtpGraphMode::KvSyncOnly => false,
                    };
                    if !self.mtp_draft_graph_failed && num_drafts > 1 && sync_b > 1 && !has_b1 {
                        match self.capture_mtp_sync_graph(1, graph_mode) {
                            Ok(graph) => {
                                info!(
                                    sync_b = 1usize,
                                    shortlist = use_shortlist,
                                    stochastic = is_stochastic,
                                    "captured single unbroken FP8 MTP chain CUDA Graph"
                                );
                                match graph_mode {
                                    MtpGraphMode::ShortlistGreedy => {
                                        self.mtp_sync_graphs_shortlist[0] = Some(graph);
                                    }
                                    MtpGraphMode::FullVocabGreedy => {
                                        self.mtp_sync_graphs_full[0] = Some(graph);
                                    }
                                    MtpGraphMode::ShortlistStochastic => {
                                        self.mtp_sync_graphs_shortlist_stoch[0] = Some(graph);
                                    }
                                    MtpGraphMode::FullVocabStochastic => {
                                        self.mtp_sync_graphs_full_stoch[0] = Some(graph);
                                    }
                                    MtpGraphMode::KvSyncOnly => {}
                                }
                            }
                            Err(err) => {
                                warn!(
                                    error = %err,
                                    "MTP B=1 chain CUDA Graph capture failed; falling back to eager MTP draft"
                                );
                                self.mtp_draft_graph_failed = true;
                            }
                        }
                    }
                }

                let (sync_graph_ready, b1_graph_ready) = match graph_mode {
                    MtpGraphMode::ShortlistGreedy => (
                        self.mtp_sync_graphs_shortlist[sync_b - 1].is_some(),
                        self.mtp_sync_graphs_shortlist[0].is_some(),
                    ),
                    MtpGraphMode::FullVocabGreedy => (
                        self.mtp_sync_graphs_full[sync_b - 1].is_some(),
                        self.mtp_sync_graphs_full[0].is_some(),
                    ),
                    MtpGraphMode::ShortlistStochastic => (
                        self.mtp_sync_graphs_shortlist_stoch[sync_b - 1].is_some(),
                        self.mtp_sync_graphs_shortlist_stoch[0].is_some(),
                    ),
                    MtpGraphMode::FullVocabStochastic => (
                        self.mtp_sync_graphs_full_stoch[sync_b - 1].is_some(),
                        self.mtp_sync_graphs_full_stoch[0].is_some(),
                    ),
                    MtpGraphMode::KvSyncOnly => (false, false),
                };
                let use_graphed_mtp = want_mtp_graph
                    && !self.mtp_draft_graph_failed
                    && sync_graph_ready
                    && (num_drafts <= 1 || b1_graph_ready);

                if use_graphed_mtp {
                    let end_kv =
                        (req.kv_start_pos as usize) + sync_b + num_drafts.saturating_sub(1);
                    if end_kv > self.config.max_seq_len {
                        bail!(
                            "graphed MTP kv_start_pos {} + sync {} + drafts {} exceeds max_seq_len {}",
                            req.kv_start_pos,
                            sync_b,
                            num_drafts,
                            self.config.max_seq_len
                        );
                    }
                    let stream = self.backend.raw_stream();
                    let mtp_ctrl_tok_ptr =
                        self.scratch.d_mtp_ctrl.device_ptr() + MTP_CTRL_TOK_BYTE_OFF as u64;

                    if req.hc_src_ptr != self.scratch.hc_streams.device_ptr() {
                        self.mem_ops.memcpy_dtod_async(
                            self.scratch.hc_streams.device_ptr(),
                            req.hc_src_ptr,
                            sync_b * HC_STREAM_BYTES,
                            stream,
                        )?;
                    }

                    if use_fused_topk {
                        self.upload_gpu_sample_ctrl(0, req.sampling, req.req_seed, *gpu_rng_step)?;
                        *gpu_rng_step = gpu_rng_step.wrapping_add(1);
                    }

                    if sync_b == 1 {
                        self.upload_mtp_ctrl_slot(
                            0,
                            Some(req.sync_tokens[0]),
                            req.rope_start_pos,
                            req.kv_start_pos,
                        )?;
                        let g0 = match graph_mode {
                            MtpGraphMode::ShortlistGreedy => {
                                self.mtp_sync_graphs_shortlist[0].as_ref()
                            }
                            MtpGraphMode::FullVocabGreedy => self.mtp_sync_graphs_full[0].as_ref(),
                            MtpGraphMode::ShortlistStochastic => {
                                self.mtp_sync_graphs_shortlist_stoch[0].as_ref()
                            }
                            MtpGraphMode::FullVocabStochastic => {
                                self.mtp_sync_graphs_full_stoch[0].as_ref()
                            }
                            MtpGraphMode::KvSyncOnly => None,
                        }
                        .expect("mtp_sync_graphs[0] captured");
                        g0.launch_on(&self.backend)?;
                        self.mem_ops
                            .memcpy_dtod_async(draft_base, mtp_ctrl_tok_ptr, 4, stream)?;
                    } else {
                        self.upload_mtp_sync_inputs(req.sync_tokens, pos_slice, req.kv_start_pos)?;
                        let gs = match graph_mode {
                            MtpGraphMode::ShortlistGreedy => {
                                self.mtp_sync_graphs_shortlist[sync_b - 1].as_ref()
                            }
                            MtpGraphMode::FullVocabGreedy => {
                                self.mtp_sync_graphs_full[sync_b - 1].as_ref()
                            }
                            MtpGraphMode::ShortlistStochastic => {
                                self.mtp_sync_graphs_shortlist_stoch[sync_b - 1].as_ref()
                            }
                            MtpGraphMode::FullVocabStochastic => {
                                self.mtp_sync_graphs_full_stoch[sync_b - 1].as_ref()
                            }
                            MtpGraphMode::KvSyncOnly => None,
                        }
                        .expect("mtp_sync_graphs[sync_b - 1] captured");
                        gs.launch_on(&self.backend)?;
                    }
                    if is_stochastic {
                        self.copy_mtp_step_topk_to_draft_slot(0)?;
                    }

                    for step in 1..num_drafts {
                        let step_kv = req.kv_start_pos + (sync_b as i32) + (step as i32) - 1;
                        let step_rope = req.rope_start_pos + (sync_b as i32) + (step as i32) - 1;
                        if use_fused_topk {
                            self.upload_gpu_sample_ctrl(
                                step,
                                req.sampling,
                                req.req_seed,
                                *gpu_rng_step,
                            )?;
                            *gpu_rng_step = gpu_rng_step.wrapping_add(1);
                        }
                        self.upload_mtp_ctrl_slot(step, None, step_rope, step_kv)?;
                        let g0 = match graph_mode {
                            MtpGraphMode::ShortlistGreedy => {
                                self.mtp_sync_graphs_shortlist[0].as_ref()
                            }
                            MtpGraphMode::FullVocabGreedy => self.mtp_sync_graphs_full[0].as_ref(),
                            MtpGraphMode::ShortlistStochastic => {
                                self.mtp_sync_graphs_shortlist_stoch[0].as_ref()
                            }
                            MtpGraphMode::FullVocabStochastic => {
                                self.mtp_sync_graphs_full_stoch[0].as_ref()
                            }
                            MtpGraphMode::KvSyncOnly => None,
                        }
                        .expect("mtp_sync_graphs[0] captured");
                        g0.launch_on(&self.backend)?;
                        self.mem_ops.memcpy_dtod_async(
                            draft_base + (step * 4) as u64,
                            mtp_ctrl_tok_ptr,
                            4,
                            stream,
                        )?;
                        if is_stochastic {
                            self.copy_mtp_step_topk_to_draft_slot(step)?;
                        }
                    }
                } else {
                    let top_k = if is_stochastic {
                        LMHEAD_TOPK_MAX_K as i32
                    } else {
                        1i32
                    };
                    if use_fused_topk {
                        self.upload_gpu_sample_ctrl(0, req.sampling, req.req_seed, *gpu_rng_step)?;
                        *gpu_rng_step = gpu_rng_step.wrapping_add(1);
                    }
                    self.dispatch_mtp_batch_inner(
                        &MtpBatchArgs {
                            hc_src_ptr: req.hc_src_ptr,
                            next_tokens: req.sync_tokens,
                            pos_t: pos_slice,
                            pos_h: pos_slice,
                            pos_w: pos_slice,
                            kv_start_pos: req.kv_start_pos,
                            lm_head_mode: if use_fused_topk {
                                LmHeadMode::LastTokenGpuTopK { top_k }
                            } else {
                                LmHeadMode::LastToken
                            },
                        },
                        None,
                        if use_fused_topk || use_shortlist {
                            Some(draft_base)
                        } else {
                            None
                        },
                        use_shortlist,
                    )?;
                    if !use_fused_topk && !use_shortlist {
                        let ctx = self.dense_ctx();
                        dispatch_gpu_argmax(&ctx, &self.scratch, draft_base, 1)?;
                    }
                    if is_stochastic {
                        self.copy_mtp_step_topk_to_draft_slot(0)?;
                    }

                    let mut prev_hc_ptr = self.scratch.hc_streams.device_ptr()
                        + ((sync_b - 1) * HC_STREAM_BYTES) as u64;
                    for step in 1..num_drafts {
                        let prev_tok_dev_ptr = draft_base + ((step - 1) * 4) as u64;
                        let out_tok_ptr = draft_base + (step * 4) as u64;
                        let step_kv = req.kv_start_pos + (sync_b as i32) + (step as i32) - 1;
                        let step_rope = [req.rope_start_pos + (sync_b as i32) + (step as i32) - 1];
                        if use_fused_topk {
                            self.upload_gpu_sample_ctrl(
                                step,
                                req.sampling,
                                req.req_seed,
                                *gpu_rng_step,
                            )?;
                            *gpu_rng_step = gpu_rng_step.wrapping_add(1);
                        }
                        self.dispatch_mtp_batch_inner(
                            &MtpBatchArgs {
                                hc_src_ptr: prev_hc_ptr,
                                next_tokens: &[],
                                pos_t: &step_rope,
                                pos_h: &step_rope,
                                pos_w: &step_rope,
                                kv_start_pos: step_kv,
                                lm_head_mode: if use_fused_topk {
                                    LmHeadMode::LastTokenGpuTopK { top_k }
                                } else {
                                    LmHeadMode::AllTokens
                                },
                            },
                            Some(prev_tok_dev_ptr),
                            if use_fused_topk || use_shortlist {
                                Some(out_tok_ptr)
                            } else {
                                None
                            },
                            use_shortlist,
                        )?;
                        if !use_fused_topk && !use_shortlist {
                            let ctx = self.dense_ctx();
                            dispatch_gpu_argmax(&ctx, &self.scratch, out_tok_ptr, 1)?;
                        }
                        if is_stochastic {
                            self.copy_mtp_step_topk_to_draft_slot(step)?;
                        }
                        prev_hc_ptr = self.scratch.hc_streams.device_ptr();
                    }
                }

                let raw_ids = self.sync_and_read_i32_ids(draft_base, num_drafts)?;
                let draft_toks = raw_ids[..num_drafts].to_vec();
                let draft_dists = draft_toks
                    .iter()
                    .map(|&tok| TokenDistribution {
                        entries: vec![(tok, 1.0)],
                    })
                    .collect();
                return Ok((draft_toks, draft_dists));
            }

            self.dispatch_mtp_batch(&MtpBatchArgs {
                hc_src_ptr: req.hc_src_ptr,
                next_tokens: req.sync_tokens,
                pos_t: pos_slice,
                pos_h: pos_slice,
                pos_w: pos_slice,
                kv_start_pos: req.kv_start_pos,
                lm_head_mode: LmHeadMode::LastToken,
            })?;
            self.sync_and_read_logits(1)?;

            let mut draft_toks = Vec::with_capacity(req.num_drafts);
            let mut draft_dists = Vec::with_capacity(req.num_drafts);
            let mut gen_ext = req.generated_tokens.to_vec();

            let dist0 =
                sampler.build_distribution(&self.host_logits[..VOCAB_SIZE], req.sampling, &gen_ext);
            let d0 = dist0.sample_with_u(sampler.next_f32());
            draft_toks.push(d0);
            draft_dists.push(dist0);
            gen_ext.push(d0);

            let mut prev_hc_ptr =
                self.scratch.hc_streams.device_ptr() + ((sync_b - 1) * HC_STREAM_BYTES) as u64;
            for step in 1..req.num_drafts {
                let prev_tok = [*draft_toks.last().expect("at least 1 draft")];
                let step_kv = req.kv_start_pos + (sync_b as i32) + (step as i32) - 1;
                let step_rope = [req.rope_start_pos + (sync_b as i32) + (step as i32) - 1];
                self.dispatch_mtp_batch(&MtpBatchArgs {
                    hc_src_ptr: prev_hc_ptr,
                    next_tokens: &prev_tok,
                    pos_t: &step_rope,
                    pos_h: &step_rope,
                    pos_w: &step_rope,
                    kv_start_pos: step_kv,
                    lm_head_mode: LmHeadMode::AllTokens,
                })?;
                self.sync_and_read_logits(1)?;
                let dist = sampler.build_distribution(
                    &self.host_logits[..VOCAB_SIZE],
                    req.sampling,
                    &gen_ext,
                );
                let d = dist.sample_with_u(sampler.next_f32());
                draft_toks.push(d);
                draft_dists.push(dist);
                gen_ext.push(d);
                prev_hc_ptr = self.scratch.hc_streams.device_ptr();
            }

            Ok((draft_toks, draft_dists))
        }

        pub(in crate::gpu_engine) fn plan_v14_chained_round(
            &mut self,
            plan_ctx: &SpecDraftPlanCtx<'_>,
            sampler: &mut TokenSampler,
            gpu_rng_step: &mut u32,
            decode_stats: &mut DecodeStats,
            t_plan: Instant,
            is_stochastic: bool,
        ) -> Result<(Vec<i32>, Vec<TokenDistribution>, bool)> {
            let tok_ref = Arc::clone(&self.tokenizer);
            let plan = crate::tool_routing::plan_v14_chained_drafts(
                plan_ctx.lookahead_text,
                plan_ctx.cur_tok,
                plan_ctx.tool_grammar,
                plan_ctx.lookahead_planner,
                Some(plan_ctx.suffix_matcher),
                |lit| tok_ref.tokenize_segment(lit, false),
            );
            let round = v14_round_from_plan(&plan, plan_ctx.max_total_drafts, plan_ctx.max_mtp_k);
            let point_mass = |tok: i32| TokenDistribution {
                entries: vec![(tok, 1.0)],
            };
            let t_mtp = Instant::now();
            let (mtp_t, mtp_d) = if round.skip_mtp {
                decode_stats.mtp_skip_rounds += 1;
                let dflash2_ready = self
                    .dflash2
                    .as_ref()
                    .is_some_and(|d| dflash2_ring_ready(d, self.cur_pos));
                let dflash2_round = match select_dflash2_round_v17(
                    dflash2_ready,
                    plan_ctx.use_gpu_mtp_verify,
                    round.deterministic.len(),
                    plan.grammar_count.min(round.deterministic.len()),
                ) {
                    Dflash2RoundKind::Deterministic => Dflash2RoundKind::Deterministic,
                    _ => Dflash2RoundKind::Legacy,
                };
                if should_run_mtp_kv_sync(self.dflash2_sync_mtp, dflash2_round) {
                    self.run_mtp_kv_sync_only(
                        plan_ctx.hc_src_ptr,
                        plan_ctx.sync_tokens,
                        plan_ctx.kv_start_pos,
                        plan_ctx.rope_start_pos,
                    )?;
                }
                (Vec::new(), Vec::new())
            } else {
                self.run_mtp_sync_and_draft(
                    &MtpDraftRequest {
                        hc_src_ptr: plan_ctx.hc_src_ptr,
                        sync_tokens: plan_ctx.sync_tokens,
                        kv_start_pos: plan_ctx.kv_start_pos,
                        rope_start_pos: plan_ctx.rope_start_pos,
                        num_drafts: round.mtp_steps,
                        sampling: plan_ctx.sampling,
                        generated_tokens: plan_ctx.generated_tokens,
                        out_mode: plan_ctx.out_mode,
                        req_seed: plan_ctx.req_seed,
                    },
                    sampler,
                    gpu_rng_step,
                )?
            };
            let mtp_el = t_mtp.elapsed().as_micros() as u64;
            decode_stats.mtp_us += mtp_el;

            let mut drafts = combine_v14_drafts(&round.deterministic, &mtp_t, round.max_drafts);
            let det_len = if drafts.starts_with(&round.deterministic) {
                round.deterministic.len()
            } else {
                0
            };
            let grammar_kept = plan.grammar_count.min(det_len);
            decode_stats.json_draft_tokens += grammar_kept;
            decode_stats.suffix_draft_tokens += det_len - grammar_kept;
            let mtp_end = drafts.len();
            let post = crate::tool_routing::extend_v14_drafts_post_mtp(
                &mut drafts,
                crate::tool_routing::V14PostMtpCtx {
                    committed_text: plan_ctx.lookahead_text,
                    cur_tok: plan_ctx.cur_tok,
                    pre_grammar: plan.grammar_count > 0,
                    grammar: plan_ctx.tool_grammar,
                    json: plan_ctx.lookahead_planner,
                    suffix: plan_ctx.suffix_matcher,
                    max_total_drafts: plan_ctx.max_total_drafts.min(MAX_VERIFY_DRAFTS),
                    max_prose_drafts: self.max_prose_drafts,
                },
                |toks| tok_ref.decode(toks),
                |lit| tok_ref.tokenize_segment(lit, false),
            );
            decode_stats.json_draft_tokens += post.grammar_added;
            decode_stats.suffix_draft_tokens += post.suffix_added;
            let point_mass_mask = v14_point_mass_mask(det_len, mtp_end, drafts.len());
            let dists: Vec<TokenDistribution> = drafts
                .iter()
                .enumerate()
                .map(|(j, &tok)| match mtp_d.get(j) {
                    Some(dist) if (det_len..mtp_end).contains(&j) => dist.clone(),
                    _ => point_mass(tok),
                })
                .collect();
            self.sync_draft_overrides_to_dev(&mtp_t, &drafts, point_mass_mask, is_stochastic)?;
            decode_stats.host_us += (t_plan.elapsed().as_micros() as u64).saturating_sub(mtp_el);
            Ok((drafts, dists, !mtp_t.is_empty()))
        }

        pub(in crate::gpu_engine) fn plan_next_speculative_drafts_inner(
            &mut self,
            plan_ctx: &SpecDraftPlanCtx<'_>,
            sampler: &mut TokenSampler,
            gpu_rng_step: &mut u32,
            decode_stats: &mut DecodeStats,
        ) -> Result<(Vec<i32>, Vec<TokenDistribution>, bool)> {
            self.single_zero_sync_draft_k = None;
            let max_total_drafts = plan_ctx.max_total_drafts.min(MAX_VERIFY_DRAFTS);
            if max_total_drafts == 0 {
                return Ok((Vec::new(), Vec::new(), false));
            }
            let t_plan = Instant::now();
            let generated = plan_ctx.generated_tokens.len();
            if let Some(window) = self.dflash2_pacing.solo_window.as_mut() {
                window.finish(t_plan, generated);
            }
            if let Some(round) = self.try_plan_dflash2_round(plan_ctx, gpu_rng_step, decode_stats)? {
                if let Some(window) = self.dflash2_pacing.solo_window.as_mut() {
                    window.start(t_plan, generated, round.0.len() + 1);
                }
                return Ok(round);
            }
            let is_stochastic = plan_ctx.out_mode == DecodeOutputMode::GpuStochasticTop32;
            if self.v14_chained_drafts && plan_ctx.use_gpu_mtp_verify && self.mtp.is_some() {
                return self.plan_v14_chained_round(
                    plan_ctx,
                    sampler,
                    gpu_rng_step,
                    decode_stats,
                    t_plan,
                    is_stochastic,
                );
            }
            let tok_ref = Arc::clone(&self.tokenizer);
            let json_prefix = extract_json_prefix(plan_ctx.lookahead_text);

            let mut zero_cost: Vec<i32> = Vec::new();
            let mut has_pre_json = false;
            let mut pre_json_count = 0usize;
            let mut tool_literal: Option<Vec<i32>> = None;
            if let Some(lit) = propose_structural_literal(
                plan_ctx.tool_grammar,
                plan_ctx.lookahead_planner,
                plan_ctx.lookahead_text,
            ) {
                let lit_toks = tok_ref.tokenize_segment(&lit.text, false);
                if lit.from_tool_call && !lit_toks.is_empty() {
                    tool_literal = Some(lit_toks.clone());
                }
                let take = lit_toks.len().min(max_total_drafts);
                if take > 0 {
                    has_pre_json = true;
                    pre_json_count = take;
                    zero_cost.extend_from_slice(&lit_toks[..take]);
                }
            }
            let before_zero_suffix = zero_cost.len();
            let mut zero_suffix_max_order = 0usize;
            if plan_ctx.use_gpu_mtp_verify {
                let pre_suffix_order = plan_ctx
                    .suffix_matcher
                    .peek_match_order(plan_ctx.cur_tok, &zero_cost);
                let zero_cap = effective_speculative_draft_cap_with_prose_limit(
                    has_pre_json,
                    pre_suffix_order >= 3,
                    max_total_drafts,
                    self.max_prose_drafts,
                );
                zero_suffix_max_order = plan_ctx.suffix_matcher.extend_drafts_in_place(
                    plan_ctx.cur_tok,
                    &mut zero_cost,
                    zero_cap,
                );
            }
            let zero_suffix_added = zero_cost.len().saturating_sub(before_zero_suffix);

            if self.mtp.is_none() {
                decode_stats.json_draft_tokens += pre_json_count;
                decode_stats.suffix_draft_tokens += zero_suffix_added;
                let all_pm_mask = ((1u16 << zero_cost.len().min(MAX_VERIFY_DRAFTS)) - 1) as u8;
                self.sync_draft_overrides_to_dev(&[], &zero_cost, all_pm_mask, is_stochastic)?;
                decode_stats.host_us += t_plan.elapsed().as_micros() as u64;
                let dists = zero_cost
                    .iter()
                    .map(|&tok| TokenDistribution {
                        entries: vec![(tok, 1.0)],
                    })
                    .collect();
                if zero_cost.is_empty()
                    && let Some(window) = self.dflash2_pacing.solo_window.as_mut()
                {
                    window.start(t_plan, generated, 1);
                }
                return Ok((zero_cost, dists, false));
            }

            if should_skip_mtp_lm_head(
                zero_cost.len(),
                has_pre_json,
                zero_suffix_max_order,
                plan_ctx.use_gpu_mtp_verify,
            ) {
                decode_stats.mtp_skip_rounds += 1;
                decode_stats.json_draft_tokens += pre_json_count;
                decode_stats.suffix_draft_tokens += zero_suffix_added;
                let t_mtp = Instant::now();
                self.run_mtp_kv_sync_only(
                    plan_ctx.hc_src_ptr,
                    plan_ctx.sync_tokens,
                    plan_ctx.kv_start_pos,
                    plan_ctx.rope_start_pos,
                )?;
                let all_pm_mask = ((1u16 << zero_cost.len().min(MAX_VERIFY_DRAFTS)) - 1) as u8;
                self.sync_draft_overrides_to_dev(&[], &zero_cost, all_pm_mask, is_stochastic)?;
                let mtp_el = t_mtp.elapsed().as_micros() as u64;
                decode_stats.mtp_us += mtp_el;
                decode_stats.host_us +=
                    (t_plan.elapsed().as_micros() as u64).saturating_sub(mtp_el);
                let dists = zero_cost
                    .iter()
                    .map(|&tok| TokenDistribution {
                        entries: vec![(tok, 1.0)],
                    })
                    .collect();
                return Ok((zero_cost, dists, false));
            }

            let mtp_k = plan_ctx.max_mtp_k.min(max_total_drafts);
            let t_mtp = Instant::now();
            let (mtp_t, mtp_d) = self.run_mtp_sync_and_draft(
                &MtpDraftRequest {
                    hc_src_ptr: plan_ctx.hc_src_ptr,
                    sync_tokens: plan_ctx.sync_tokens,
                    kv_start_pos: plan_ctx.kv_start_pos,
                    rope_start_pos: plan_ctx.rope_start_pos,
                    num_drafts: mtp_k,
                    sampling: plan_ctx.sampling,
                    generated_tokens: plan_ctx.generated_tokens,
                    out_mode: plan_ctx.out_mode,
                    req_seed: plan_ctx.req_seed,
                },
                sampler,
                gpu_rng_step,
            )?;
            let mtp_el = t_mtp.elapsed().as_micros() as u64;
            decode_stats.mtp_us += mtp_el;

            let (mut mt, mut md) = merge_json_lookahead_drafts(
                plan_ctx.lookahead_planner,
                json_prefix,
                max_total_drafts,
                |lit| tok_ref.tokenize_segment(lit, false),
                &mtp_t,
                &mtp_d,
            );
            if let Some(ref toks) = tool_literal
                && mt == mtp_t
            {
                mt = toks[..toks.len().min(max_total_drafts)].to_vec();
                md = mt
                    .iter()
                    .map(|&tok| TokenDistribution {
                        entries: vec![(tok, 1.0)],
                    })
                    .collect();
            }
            let pre_json_overrode = has_pre_json && mt != mtp_t;
            if pre_json_overrode {
                decode_stats.json_draft_tokens += mt.len();
            }
            let mut point_mass_mask: u8 = if pre_json_overrode {
                ((1u16 << mt.len().min(MAX_VERIFY_DRAFTS)) - 1) as u8
            } else {
                0
            };
            if plan_ctx.use_gpu_mtp_verify {
                let len_before_post_mtp = mt.len();
                mt = extend_drafts_with_post_mtp_lookahead(
                    plan_ctx.lookahead_planner,
                    json_prefix,
                    &mt,
                    max_total_drafts,
                    |toks| tok_ref.decode(toks),
                    |lit| tok_ref.tokenize_segment(lit, false),
                );
                let post_json_added = mt.len().saturating_sub(len_before_post_mtp);
                decode_stats.json_draft_tokens += post_json_added;
                let has_json_literal = has_pre_json || post_json_added > 0;
                let len_before_suffix = mt.len();
                let post_suffix_order = plan_ctx
                    .suffix_matcher
                    .peek_match_order(plan_ctx.cur_tok, &mt);
                let suffix_cap = effective_speculative_draft_cap_with_prose_limit(
                    has_json_literal,
                    post_suffix_order >= 3,
                    max_total_drafts,
                    self.max_prose_drafts,
                );
                let _post_suffix_order = plan_ctx.suffix_matcher.extend_drafts_in_place(
                    plan_ctx.cur_tok,
                    &mut mt,
                    suffix_cap,
                );
                decode_stats.suffix_draft_tokens += mt.len().saturating_sub(len_before_suffix);
                for j in len_before_post_mtp..mt.len().min(MAX_VERIFY_DRAFTS) {
                    point_mass_mask |= 1u8 << j;
                }
                while md.len() < mt.len() {
                    let tok = mt[md.len()];
                    md.push(TokenDistribution {
                        entries: vec![(tok, 1.0)],
                    });
                }
                self.sync_draft_overrides_to_dev(&mtp_t, &mt, point_mass_mask, is_stochastic)?;
            }
            decode_stats.host_us += (t_plan.elapsed().as_micros() as u64).saturating_sub(mtp_el);
            let used_mtp_drafts = !mtp_t.is_empty();
            Ok((mt, md, used_mtp_drafts))
        }

        pub(in crate::gpu_engine) fn single_stream_think(&mut self, generated: &[i32], tok: i32) -> i32 {
            let (tok, forced) = single_stream_think_override(&mut self.single_think, generated, tok, |last| {
                self.tokenizer.decode(&[last])
            });
            self.single_thinking_closures += u64::from(forced);
            tok
        }
        pub(in crate::gpu_engine) fn dflash2_begin_request(&mut self, restored: Option<&Dflash2RingId>) -> Result<()> {
            self.dflash2_apply_ring_purges()?;
            let stream = self.backend.raw_stream();
            let Some(d) = self.dflash2.as_mut() else {
                return Ok(());
            };
            d.coverage.reset();
            let Some(id) = restored.filter(|id| id.key.len > 0) else {
                return Ok(());
            };
            let now = Instant::now();
            let ring = d.ring.device_ptr();
            if let Some((snap, cov)) = d.ring_snapshots.get(id, now) {
                self.mem_ops
                    .memcpy_dtod_async(ring, snap.device_ptr(), dflash2_ring_kv_bytes(), stream)?;
                d.coverage = cov;
            } else if let Some((host_snap, cov)) = d.host_ring_snapshots.get(id, now) {
                self.mem_ops.memcpy_htod_async(ring, host_snap, stream)?;
                d.coverage = cov;
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn dflash2_apply_ring_purges(&mut self) -> Result<usize> {
            let runs = self.draft_ring_purges.drain();
            let Some(d) = self.dflash2.as_mut() else {
                return Ok(0);
            };
            let now = Instant::now();
            let mut device = d.ring_snapshots.purge_expired(now);
            let mut host = d.host_ring_snapshots.purge_expired(now);
            for (tenant_id, run_id) in &runs {
                device.extend(d.ring_snapshots.purge_run(tenant_id, run_id));
                host.extend(d.host_ring_snapshots.purge_run(tenant_id, run_id));
            }
            if !device.is_empty() {
                let stream = self.backend.raw_stream();
                for (_, snap) in &device {
                    self.mem_ops
                        .memset_zero_async(snap.device_ptr(), dflash2_ring_kv_bytes(), stream)?;
                }
                self.backend.synchronize()?;
            }
            Ok(device.len() + host.len())
        }

        pub(in crate::gpu_engine) fn dflash2_ingest_forward(
            &mut self,
            start_pos: usize,
            count: usize,
            seq_end: usize,
        ) -> Result<()> {
            self.dflash2_ingest_forward_at_tap_row(start_pos, count, seq_end, 0)
        }

        pub(in crate::gpu_engine) fn dflash2_ingest_forward_at_tap_row(
            &mut self,
            start_pos: usize,
            count: usize,
            seq_end: usize,
            tap_base_row: usize,
        ) -> Result<()> {
            let _nvtx = crate::nvtx::range(c"ring_ingest");
            let Some(range) = dflash2_ingest_range(start_pos, count, seq_end, DFLASH2_SLIDING_WINDOW)
            else {
                return Ok(());
            };
            let tap_row_offset = range.row_offset + tap_base_row;
            let ctx_start_ptr = match self.dflash2_engine_launch() {
                Some((_, d)) => {
                    check_dflash2_ingest_rows(d, tap_row_offset, range.count)?;
                    d.ctrl_ptr(DFLASH2_CTRL_CTX_START_BYTE_OFF)
                }
                None => return Ok(()),
            };
            let ctx_start = [range.start_pos as i32];
            if tap_base_row == 0 && dflash2_ingest_is_decode_shape(range.row_offset, range.count) {
                self.upload_dflash2_ctrl_pinned(PINNED_DFLASH2_CTX_START_OFF, ctx_start_ptr, &ctx_start)?;
            } else {
                self.mem_ops.memcpy_htod_async(
                    ctx_start_ptr,
                    i32_slice_as_bytes(&ctx_start),
                    self.backend.raw_stream(),
                )?;
            }
            let use_graph = tap_base_row == 0
                && should_use_dflash2_ingest_graph(
                    self.use_cuda_graphs,
                    self.dflash2_ingest_graph,
                    range.row_offset,
                    range.count,
                )
                && self.ensure_dflash2_ingest_graph(range.count);
            let graph = dflash2_ingest_graph_slot(use_graph, range.count).and_then(|slot| {
                self.dflash2
                    .as_ref()
                    .and_then(|d| d.ingest_graphs[slot].as_ref())
            });
            match graph {
                Some(graph) => graph.launch_on(&self.backend)?,
                None => {
                    if let Some((dl, d)) = self.dflash2_engine_launch() {
                        emit_dflash2_ingest_kernels(&dl, &self.kernels, d, tap_row_offset, range.count)?;
                    }
                }
            }
            if let Some(d) = self.dflash2.as_mut() {
                d.coverage.advance(range.start_pos, range.count);
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn dflash2_engine_launch(&self) -> Option<(Dflash2Launch<'_>, &Dflash2Gpu)> {
            let (d, k) = (self.dflash2.as_ref()?, self.kernels.dflash2_kernels()?);
            let dl = Dflash2Launch {
                k,
                stream: self.backend.raw_stream(),
                eps: d.cfg.rms_norm_eps,
                use_pdl: self.use_pdl,
                v19: self.v19,
                v21_dflash2: self.v21_dflash2,
                v21_dflash2_conv: self.v21_dflash2_conv,
            };
            Some((dl, d))
        }

        pub(in crate::gpu_engine) fn upload_dflash2_ctrl_pinned(&mut self, pinned_off: usize, dst: u64, vals: &[i32]) -> Result<()> {
            self.ensure_decode_step_pinned()?;
            let bytes = i32_slice_as_bytes(vals);
            let slot = pinned_off..pinned_off + bytes.len();
            let stream = self.backend.raw_stream();
            let pinned = self
                .decode_step_pinned
                .as_mut()
                .expect("decode_step_pinned allocated");
            pinned.as_mut_slice()[slot.clone()].copy_from_slice(bytes);
            unsafe {
                self.backend
                    .copy_htod_async_on_stream(dst, &pinned.as_slice()[slot], stream)?;
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn ensure_dflash2_ingest_graph(&mut self, count: usize) -> bool {
            let Some(i) = count.checked_sub(1).filter(|&i| i < DFLASH2_BLOCK_SIZE) else {
                return false;
            };
            match self.dflash2.as_ref() {
                Some(d) if d.ingest_graphs[i].is_some() => return true,
                Some(d) if !d.ingest_graphs_failed[i] => {}
                _ => return false,
            }
            let captured = self.capture_dflash2_ingest_graph(count);
            let Some(d) = self.dflash2.as_mut() else {
                return false;
            };
            match captured {
                Ok(graph) => {
                    d.ingest_graphs[i] = Some(graph);
                    true
                }
                Err(err) => {
                    warn!(error = %err, count, "DFlash2 ingest graph capture failed; ingesting eagerly");
                    d.ingest_graphs_failed[i] = true;
                    false
                }
            }
        }

        pub(in crate::gpu_engine) fn capture_dflash2_ingest_graph(&self, count: usize) -> Result<CapturedGraph> {
            let Some((dl, d)) = self.dflash2_engine_launch() else {
                bail!("DFlash2 ingest graph requested without weights or V15 kernels");
            };
            check_dflash2_ingest_rows(d, 0, count)?;
            self.backend.synchronize()?;
            self.backend.begin_graph_capture()?;
            let res = emit_dflash2_ingest_kernels(&dl, &self.kernels, d, 0, count);
            let graph = self.backend.end_graph_capture()?;
            res?;
            Ok(graph)
        }

        pub(in crate::gpu_engine) fn dflash2_snapshot_ring(&mut self, write: Dflash2RingWrite) -> Result<()> {
            self.dflash2_apply_ring_purges()?;
            let allow_partial = self.kernels.v34[V34_DFLASH2_ATTN_SLIDING_1X_QKT].is_some();
            let Some(d) = self.dflash2.as_mut() else {
                return Ok(());
            };
            let len = write.id.key.len;
            let valid = if allow_partial {
                d.coverage.is_partial_valid(len)
            } else {
                d.coverage.is_valid(DFLASH2_SLIDING_WINDOW, len)
            };
            if !valid {
                return Ok(());
            }
            let mut dev = CudaDflash2RingDevice {
                backend: &self.backend,
                mem_ops: &self.mem_ops,
                ring: d.ring.device_ptr(),
            };
            dflash2_store_ring_snapshot(
                &mut dev,
                &mut d.ring_snapshots,
                &mut d.host_ring_snapshots,
                write,
                d.coverage,
                Instant::now(),
            )
        }

        pub(in crate::gpu_engine) fn dflash2_shortlist_ids(&self) -> Option<(u64, i32)> {
            self.lm_head_shortlist_ids
                .as_ref()
                .map(|b| (b.device_ptr(), self.shortlist_ids_host.len() as i32))
        }

        #[inline]
        pub(in crate::gpu_engine) fn token_in_shortlist(&self, tok: i32) -> bool {
            usize::try_from(tok).ok().is_some_and(|idx| {
                self.shortlist_ids_bitset
                    .get(idx >> 5)
                    .is_some_and(|&w| (w & (1u32 << (idx & 31))) != 0)
            })
        }

        pub(in crate::gpu_engine) fn dflash2_use_shortlist(&self, use_mtp_shortlist: bool) -> bool {
            select_dflash2_lmhead_shortlist(
                use_mtp_shortlist,
                self.dflash2_shortlist,
                self.kernels
                    .gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120
                    .is_some()
                    || self.kernels.dflash2_shortlist_lmhead_w4a4_v33_sm120.is_some(),
                self.lm_head_shortlist_ids.is_some(),
            )
        }

        pub(in crate::gpu_engine) fn ensure_dflash2_graph(&mut self, use_shortlist: bool) -> bool {
            self.ensure_dflash2_graph_rows(use_shortlist, DFLASH2_MAX_DRAFTS)
        }

        pub(in crate::gpu_engine) fn ensure_dflash2_graph_rows(&mut self, use_shortlist: bool, out_rows: usize) -> bool {
            let short3 = use_shortlist && out_rows <= 3;
            match self.dflash2.as_ref() {
                Some(d) if short3 && d.graph_shortlist_rows3.is_some() => return true,
                Some(d) if use_shortlist && !short3 && d.graph_shortlist.is_some() => return true,
                Some(d) if !use_shortlist && d.graph_full.is_some() => return true,
                Some(d) if short3 && !d.graph_shortlist_rows3_failed => {}
                Some(d) if use_shortlist && !short3 && !d.graph_shortlist_failed => {}
                Some(d) if !use_shortlist && !d.graph_full_failed => {}
                _ => return false,
            }
            let captured = self.capture_dflash2_draft_graph(
                use_shortlist,
                if short3 { 3 } else { DFLASH2_MAX_DRAFTS },
            );
            let Some(d) = self.dflash2.as_mut() else {
                return false;
            };
            match (captured, use_shortlist, short3) {
                (Ok(graph), true, true) => {
                    d.graph_shortlist_rows3 = Some(graph);
                    true
                }
                (Ok(graph), true, false) => {
                    d.graph_shortlist = Some(graph);
                    true
                }
                (Ok(graph), false, _) => {
                    d.graph_full = Some(graph);
                    true
                }
                (Err(err), shortlist, s3) => {
                    warn!(error = %err, shortlist, short3 = s3, "DFlash2 draft graph capture failed; drafting eagerly");
                    if s3 {
                        d.graph_shortlist_rows3_failed = true;
                    } else if shortlist {
                        d.graph_shortlist_failed = true;
                    } else {
                        d.graph_full_failed = true;
                    }
                    false
                }
            }
        }

        pub(in crate::gpu_engine) fn capture_dflash2_draft_graph(&self, use_shortlist: bool, out_rows: usize) -> Result<CapturedGraph> {
            self.backend.synchronize()?;
            let mut ctx = self.dense_ctx();
            ctx.cublas = None;
            ctx.cublaslt_nvfp4 = None;
            self.backend.begin_graph_capture()?;
            let res = self.emit_dflash2_draft_rows(&ctx, use_shortlist, DFLASH2_BLOCK_SIZE, out_rows);
            let graph = self.backend.end_graph_capture()?;
            res?;
            Ok(graph)
        }

        pub(in crate::gpu_engine) fn emit_dflash2_draft_rows(
            &self,
            ctx: &DenseCtx<'_>,
            use_shortlist: bool,
            blk: usize,
            out_rows: usize,
        ) -> Result<()> {
            let (Some(d), Some(k)) = (self.dflash2.as_ref(), self.kernels.dflash2_kernels())
            else {
                bail!("DFlash2 draft requested without weights or V15 kernels");
            };
            let stream = ctx.stream;
            let dl = Dflash2Launch {
                k,
                stream,
                eps: d.cfg.rms_norm_eps,
                use_pdl: ctx.use_pdl,
                v19: ctx.v19,
                v21_dflash2: ctx.v21_dflash2,
                v21_dflash2_conv: ctx.v21_dflash2_conv,
            };
            let s = &self.scratch;
            let h = DFLASH2_HIDDEN;
            let prefix_ptr = d.ctrl_ptr(DFLASH2_CTRL_PREFIX_BYTE_OFF);
            let (b_h, b_res, b_norm, b_conv) = (
                d.blk_h.device_ptr(),
                d.blk_res.device_ptr(),
                d.blk_norm.device_ptr(),
                d.blk_conv.device_ptr(),
            );
            let b_coeffs = d.blk_coeffs.device_ptr();

            launch_dflash2_embed(&dl, d, self.embed_tokens.device_ptr(), b_h, blk)?;

            let conv_rmsnorm = dl.k.conv_rmsnorm_v19.filter(|_| dl.v19);
            let mut x = b_h;
            let mut normed_by_prev = false;
            for l in 0..DFLASH2_NUM_LAYERS {
                let ly = &d.layout.layers[l];
                if !normed_by_prev {
                    let residual = if l == 0 { 0 } else { b_res };
                    launch_dflash2_rmsnorm(&dl, x, residual, d.w(ly.input_norm), b_norm, b_res, blk)?;
                }
                launch_dflash2_conv_pre(
                    &dl,
                    d,
                    (d.w(ly.attn_conv_proj), d.w(ly.attn_conv_base)),
                    (b_norm, b_coeffs, b_conv),
                    blk,
                )?;
                launch_dflash2_proj(&dl, d, l, Dflash2Proj::Qkv, b_conv, d.blk_qkv.device_ptr(), blk)?;
                launch_dflash2_qk_norm_rope(&dl, d, l, d.blk_qkv.device_ptr(), prefix_ptr, blk, false)?;
                launch_dflash2_attn_sliding(&dl, d, l, prefix_ptr, blk)?;
                launch_dflash2_attn_reduce(&dl, d, blk)?;
                launch_dflash2_proj(&dl, d, l, Dflash2Proj::O, d.blk_attn_out.device_ptr(), b_h, blk)?;
                if let Some(func) = conv_rmsnorm {
                    launch_dflash2_post_conv_rmsnorm(
                        &dl,
                        func,
                        (b_h, b_coeffs, d.w(ly.attn_conv_base)),
                        b_res,
                        d.w(ly.post_attn_norm),
                        (b_norm, b_res),
                        blk,
                    )?;
                } else {
                    launch_dflash2_grouped_conv(&dl, b_h, b_coeffs, d.w(ly.attn_conv_base), b_conv, 1, blk)?;
                    launch_dflash2_rmsnorm(&dl, b_conv, b_res, d.w(ly.post_attn_norm), b_norm, b_res, blk)?;
                }
                launch_dflash2_conv_pre(
                    &dl,
                    d,
                    (d.w(ly.mlp_conv_proj), d.w(ly.mlp_conv_base)),
                    (b_norm, b_coeffs, b_conv),
                    blk,
                )?;
                launch_dflash2_mlp_gate_up_swiglu(&dl, d, l, b_conv, d.blk_mlp_mid.device_ptr(), blk)?;
                launch_dflash2_proj(&dl, d, l, Dflash2Proj::Down, d.blk_mlp_mid.device_ptr(), b_h, blk)?;
                if let Some(func) = conv_rmsnorm {
                    let (norm_w, residual_out) = match d.layout.layers.get(l + 1) {
                        Some(next) => (d.w(next.input_norm), b_res),
                        None => (d.w(d.layout.norm), 0),
                    };
                    launch_dflash2_post_conv_rmsnorm(
                        &dl,
                        func,
                        (b_h, b_coeffs, d.w(ly.mlp_conv_base)),
                        b_res,
                        norm_w,
                        (b_norm, residual_out),
                        blk,
                    )?;
                    normed_by_prev = true;
                } else {
                    launch_dflash2_grouped_conv(&dl, b_h, b_coeffs, d.w(ly.mlp_conv_base), b_conv, 1, blk)?;
                    x = b_conv;
                }
            }
            if !normed_by_prev {
                launch_dflash2_rmsnorm(&dl, x, b_res, d.w(d.layout.norm), b_norm, 0, blk)?;
            }

            let rows = out_rows.clamp(1, blk.saturating_sub(1).clamp(1, DFLASH2_MAX_DRAFTS));
            let tail = b_norm + (h * 2) as u64;
            launch_dflash2_gemv(&dl, d.w(d.layout.hidden_proj), tail, d.blk_proj_hidden.device_ptr(), DFLASH2_SELECTOR_RANK, h, rows)?;
            let conv_fn = self
                .kernels
                .dflash2_bf16_to_fp16_v34_sm120
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("DFlash2 draft requires dflash2_bf16_to_fp16_v34_sm120"))?;
            let mut p_src = tail;
            let mut p_dst = s.x_bf16_tmp.device_ptr();
            let mut total = (rows * h) as i32;
            unsafe {
                let mut args = kernel_args![p_src, p_dst, total];
                launch_pdl_if_supported(
                    conv_fn,
                    ((rows * h).div_ceil(2048) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    dl.stream,
                    dl.use_pdl,
                    &mut args,
                )?;
            }
            let x_fp16_direct = Some(s.x_bf16_tmp.device_ptr());
            let stage1_partials = self.emit_dflash2_lmhead_topk(ctx, rows, use_shortlist, x_fp16_direct)?;
            self.emit_dflash2_topk_reduce(ctx, rows, stage1_partials)?;
            launch_dflash2_selector_walk(&dl, d, s, rows)?;
            Ok(())
        }

        pub(in crate::gpu_engine) fn emit_dflash2_lmhead_topk(
            &self,
            ctx: &DenseCtx<'_>,
            rows: usize,
            use_shortlist: bool,
            x_fp16_opt: Option<u64>,
        ) -> Result<i32> {
            let s = &self.scratch;
            Ok(if use_shortlist {
                let Some(short) = self.dflash2_shortlist_ids() else {
                    bail!("DFlash2 shortlist lm_head requested without shortlist ids");
                };
                let Some(partials) = dispatch_shortlist_lmhead_topk_b8(
                    ctx,
                    &self.lm_head,
                    s,
                    (s.x_in.device_ptr(), x_fp16_opt),
                    short,
                    rows as i32,
                    LMHEAD_TOPK_MAX_K as i32,
                )?
                else {
                    bail!("DFlash2 shortlist lm_head needs `{V16_SHORTLIST_LMHEAD_TOPK_B8}`");
                };
                partials
            } else {
                if !dispatch_fused_lmhead_topk(
                    ctx,
                    &self.lm_head,
                    s,
                    (s.x_in.device_ptr(), x_fp16_opt),
                    rows as i32,
                    LMHEAD_TOPK_MAX_K as i32,
                )? {
                    bail!("DFlash2 needs the NVFP4 lm_head Top-K kernel");
                }
                ctx.sm_grid.full_lmhead_partials
            })
        }

        pub(in crate::gpu_engine) fn emit_dflash2_topk_reduce(&self, ctx: &DenseCtx<'_>, rows: usize, stage1_partials: i32) -> Result<()> {
            let Some(d) = self.dflash2.as_ref() else {
                bail!("DFlash2 Top-K reduce requested without DFlash2");
            };
            let s = &self.scratch;
            let stream = ctx.stream;
            let Some(reduce_fn) = self.kernels.gpu_topk_softmax_filter_reduce.as_ref() else {
                bail!("DFlash2 needs `gpu_topk_softmax_filter_reduce`");
            };
            let mut p_pvals = s.lmhead_partial_vals.device_ptr();
            let mut p_pids = s.lmhead_partial_ids.device_ptr();
            let mut num_partials = stage1_partials;
            let mut ptk = LMHEAD_TOPK_MAX_K as i32;
            let mut p_sf32 = d.d_cand_f32.device_ptr();
            let mut p_ru32 = d.d_cand_u32.device_ptr();
            let mut substream = DFLASH2_RNG_SUBSTREAM;
            let mut p_oid = d.cand_ids.device_ptr();
            let mut p_oprob = d.cand_probs.device_ptr();
            let mut p_olen = d.cand_lens.device_ptr();
            let mut p_osamp = 0u64;
            let mut b_a = rows as i32;
            let mut args: [*mut c_void; 12] = [
                (&mut p_pvals as *mut u64).cast(),
                (&mut p_pids as *mut u64).cast(),
                (&mut num_partials as *mut i32).cast(),
                (&mut ptk as *mut i32).cast(),
                (&mut p_sf32 as *mut u64).cast(),
                (&mut p_ru32 as *mut u64).cast(),
                (&mut substream as *mut u32).cast(),
                (&mut p_oid as *mut u64).cast(),
                (&mut p_oprob as *mut u64).cast(),
                (&mut p_olen as *mut u64).cast(),
                (&mut p_osamp as *mut u64).cast(),
                (&mut b_a as *mut i32).cast(),
            ];
            unsafe {
                launch_pdl_if_supported(
                    reduce_fn,
                    (rows as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn dflash2_draft_launch_only(
            &mut self,
            anchor: i32,
            n: usize,
            use_shortlist: bool,
        ) -> Result<()> {
            let ctrl_ptr = match self.dflash2.as_ref() {
                Some(d) => d.d_ctrl.device_ptr(),
                None => bail!("dflash2_draft_launch_only called without DFlash2"),
            };
            if n == 0 {
                return Ok(());
            }
            self.upload_dflash2_ctrl_pinned(PINNED_DFLASH2_DRAFT_CTRL_OFF, ctrl_ptr, &[anchor, self.cur_pos])?;
            let short3 = use_shortlist && n <= 3;
            if self.use_cuda_graphs && self.ensure_dflash2_graph_rows(use_shortlist, n) {
                let graph = self.dflash2.as_ref().and_then(|d| {
                    if short3 {
                        d.graph_shortlist_rows3.as_ref()
                    } else if use_shortlist {
                        d.graph_shortlist.as_ref()
                    } else {
                        d.graph_full.as_ref()
                    }
                });
                if let Some(graph) = graph {
                    graph.launch_on(&self.backend)?;
                }
            } else {
                let ctx = self.dense_ctx();
                self.emit_dflash2_draft_rows(&ctx, use_shortlist, DFLASH2_BLOCK_SIZE, n)?;
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn dflash2_draft(
            &mut self,
            anchor: i32,
            budget: usize,
            draft_len: usize,
            use_shortlist: bool,
        ) -> Result<Vec<i32>> {
            let n = match self.dflash2.as_ref() {
                Some(_) => dflash2_draft_count(draft_len, budget),
                None => bail!("dflash2_draft called without DFlash2"),
            };
            if n == 0 {
                return Ok(Vec::new());
            }
            self.dflash2_draft_launch_only(anchor, n, use_shortlist)?;
            let ids = self.sync_and_read_i32_ids(self.scratch.mtp_draft_ids_dev.device_ptr(), n)?;
            Ok(ids[..n].to_vec())
        }

        pub(in crate::gpu_engine) fn try_plan_dflash2_round(
            &mut self,
            plan_ctx: &SpecDraftPlanCtx<'_>,
            gpu_rng_step: &mut u32,
            decode_stats: &mut DecodeStats,
        ) -> Result<Option<SpecDraftRound>> {
            let ready = self
                .dflash2
                .as_ref()
                .is_some_and(|d| dflash2_ring_ready(d, self.cur_pos));
            let can_dflash2_draft = ready && (plan_ctx.use_gpu_mtp_verify || self.can_use_fused_nvfp4_lmhead_topk());
            if !can_dflash2_draft {
                return Ok(None);
            }
            let tok_ref = Arc::clone(&self.tokenizer);
            let plan = crate::tool_routing::plan_v14_chained_drafts(
                plan_ctx.lookahead_text,
                plan_ctx.cur_tok,
                plan_ctx.tool_grammar,
                plan_ctx.lookahead_planner,
                Some(plan_ctx.suffix_matcher),
                |lit| tok_ref.tokenize_segment(lit, false),
            );
            let deterministic =
                v14_round_from_plan(&plan, plan_ctx.max_total_drafts, plan_ctx.max_mtp_k)
                    .deterministic
                    .len();
            let round = select_dflash2_round_v17(
                ready,
                can_dflash2_draft,
                deterministic,
                plan.grammar_count.min(deterministic),
            );
            if round != Dflash2RoundKind::Dflash2 {
                return Ok(None);
            }
            let worth_starting = self.dflash2_pacing.solo_window.as_ref().map_or_else(
                || self.dflash2_pacing.cost.worth_starting(plan_ctx.max_total_drafts.max(1)),
                SoloDraftWindow::allow_draft,
            );
            if !worth_starting {
                return Ok(None);
            }
            let t_mtp = Instant::now();
            if self.mtp.is_some() && should_run_mtp_kv_sync(self.dflash2_sync_mtp, round) {
                self.run_mtp_kv_sync_only(
                    plan_ctx.hc_src_ptr,
                    plan_ctx.sync_tokens,
                    plan_ctx.kv_start_pos,
                    plan_ctx.rope_start_pos,
                )?;
            }
            decode_stats.mtp_us += t_mtp.elapsed().as_micros() as u64;
            let t_draft = Instant::now();
            if !super::should_skip_greedy_sample_ctrl_upload(
                plan_ctx.sampling.temperature,
                self.single_greedy_ctrl_uploaded,
            ) {
                self.upload_gpu_sample_ctrl(1, plan_ctx.sampling, plan_ctx.req_seed, *gpu_rng_step)?;
                if plan_ctx.sampling.temperature <= 0.0 {
                    self.single_greedy_ctrl_uploaded = true;
                }
                *gpu_rng_step = gpu_rng_step.wrapping_add(1);
            }
            let use_shortlist = self.dflash2_use_shortlist(plan_ctx.use_mtp_shortlist)
                && self.dflash2_pacing.shortlist.use_shortlist();
            let base_draft_len = super::select_adaptive_dflash2_draft_len_discrete(
                &self.dflash2_pacing.adaptive,
                &mut self.dflash2_pacing.in_b4,
                self.adaptive_b,
                self.dflash2.as_ref().map_or(0, |d| d.draft_len),
                plan_ctx.lookahead_text,
                self.dflash2_pacing.think_open_at_start,
                (
                    self.sm_grid.sm_count,
                    self.hardware_profile.unified_memory,
                    self.cur_pos.max(0) as usize,
                ),
            );
            let has_active_structured_c1 = plan_ctx.lookahead_planner.is_some()
                || plan_ctx.tool_grammar.is_some();
            let base_draft_len = if has_active_structured_c1
                && (!is_in_think_prose(plan_ctx.lookahead_text, self.dflash2_pacing.think_open_at_start)
                    || (1.0 + self.dflash2_pacing.adaptive.ema_accept) >= 2.2)
            {
                self.dflash2.as_ref().map_or(base_draft_len, |d| d.draft_len)
            } else {
                base_draft_len
            };
            let draft_len = dflash2_effective_draft_len(base_draft_len, plan_ctx.use_gpu_mtp_verify);
            let need_chained_lit =
                plan_ctx.tool_grammar.is_some() || plan_ctx.lookahead_planner.is_some();
            let n_planned = dflash2_draft_count(draft_len, plan_ctx.max_total_drafts);
            let verify_b_planned = n_planned + 1;
            let tree_would_run = n_planned == MAX_VERIFY_DRAFTS
                && super::should_use_dflash2_tree_verify_hw(
                    self.v15_dflash2_tree,
                    plan_ctx.out_mode == DecodeOutputMode::GpuStochasticTop32,
                    self.hardware_profile.unified_memory,
                );
            let vram_ple_ok = self.ssd_engram.is_none()
                || self.ple_layer1.is_none()
                || self
                    .engram_ats_gpu
                    .as_ref()
                    .is_some_and(|d| d.vram_resident && verify_b_planned <= d.max_batch);
            let verify_graph_ready = n_planned > 0
                && self.has_captured_single_decode_graph(
                    self.active_ssm_bank & 1,
                    verify_b_planned,
                    plan_ctx.out_mode,
                    self.cur_pos,
                );
            let zero_sync_ok = n_planned > 0
                && !tree_would_run
                && self.supports_zero_rollback_ckpts()
                && super::can_use_zero_sync_dflash2_verify(
                    (
                        plan_ctx.use_gpu_mtp_verify,
                        self.can_use_fused_nvfp4_lmhead_topk(),
                        vram_ple_ok,
                        verify_graph_ready,
                    ),
                    (
                        plan_ctx.has_single_grammar,
                        need_chained_lit,
                        plan.draft_tokens.is_empty(),
                        self.kernels.pack_dflash2_verify_ctrl_v36_sm120.is_some(),
                    ),
                );
            if zero_sync_ok {
                self.dflash2_draft_launch_only(plan_ctx.cur_tok, n_planned, use_shortlist)?;
                decode_stats.dflash2_us += t_draft.elapsed().as_micros() as u64;
                decode_stats.dflash2_rounds += 1;
                if use_shortlist {
                    decode_stats.dflash2_shortlist_rounds += 1;
                    self.dflash2_shortlist_rounds_total =
                        self.dflash2_shortlist_rounds_total.saturating_add(1);
                } else {
                    decode_stats.dflash2_full_rounds += 1;
                    self.dflash2_full_rounds_total =
                        self.dflash2_full_rounds_total.saturating_add(1);
                }
                decode_stats.dflash2_draft_tokens += n_planned;
                self.dflash2_pacing.round_pending = Some(n_planned);
                self.single_zero_sync_draft_k = Some(n_planned);
                return Ok(Some((vec![0i32; n_planned], Vec::new(), false)));
            }
            let drafts = self.dflash2_draft(
                plan_ctx.cur_tok,
                plan_ctx.max_total_drafts,
                draft_len,
                use_shortlist,
            )?;
            let draft_ns = t_draft.elapsed().as_nanos() as u64;
            self.dflash2_pacing.cost.observe_draft(draft_ns);
            decode_stats.dflash2_us += draft_ns / 1_000;
            if drafts.is_empty() {
                return Ok(None);
            }
            decode_stats.dflash2_rounds += 1;
            if use_shortlist {
                decode_stats.dflash2_shortlist_rounds += 1;
                self.dflash2_shortlist_rounds_total =
                    self.dflash2_shortlist_rounds_total.saturating_add(1);
            } else {
                decode_stats.dflash2_full_rounds += 1;
                self.dflash2_full_rounds_total =
                    self.dflash2_full_rounds_total.saturating_add(1);
            }
            decode_stats.dflash2_draft_tokens += drafts.len();
            let cap = plan_ctx.max_total_drafts.min(MAX_VERIFY_DRAFTS);
            let burst = HybridBurst {
                tokens: plan.draft_tokens.clone(),
                grammar: plan.grammar_count,
            };
            let hybrid = hybrid_slot_drafts(Some(&drafts), &burst, cap, |base| {
                let literal = if need_chained_lit {
                    let text = format!("{}{}", plan_ctx.lookahead_text, tok_ref.decode(base));
                    chained_literal_after(plan_ctx.tool_grammar, plan_ctx.lookahead_planner, &text)
                        .map(|lit| tok_ref.tokenize_segment(&lit, false))
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let mut ext = base.to_vec();
                let (grammar, _) =
                    chain_grammar_and_suffix(&mut ext, &literal, plan_ctx.suffix_matcher, plan_ctx.cur_tok, cap, false);
                (ext.split_off(base.len()), grammar)
            });
            decode_stats.json_draft_tokens += hybrid.grammar;
            decode_stats.suffix_draft_tokens += hybrid.suffix;
            self.dflash2_pacing.round_pending = Some(hybrid.dirac_from);
            let pm_mask = hybrid_point_mass_mask(&hybrid);
            if plan_ctx.use_gpu_mtp_verify && (pm_mask != 0 || hybrid.drafts != drafts) {
                let is_stochastic = plan_ctx.out_mode == DecodeOutputMode::GpuStochasticTop32;
                self.sync_draft_overrides_to_dev(&drafts, &hybrid.drafts, pm_mask, is_stochastic)?;
            }
            let dists: Vec<TokenDistribution> = if dflash2_needs_host_draft_dists(
                plan_ctx.use_gpu_mtp_verify,
                plan_ctx.sampling.temperature,
                hybrid.dirac_from,
            ) {
                let n = hybrid.dirac_from.min(hybrid.drafts.len());
                let ids_bytes = n * LMHEAD_TOPK_MAX_K * 4;
                let probs_bytes = n * LMHEAD_TOPK_MAX_K * 4;
                let lens_bytes = n * 4;
                let (ids_i32, probs_f32, lens_i32): (Vec<i32>, Vec<f32>, Vec<i32>) =
                    if self.scratch.draft_topk_ids.is_host_numa_vmm()
                        && self.scratch.draft_topk_probs.is_host_numa_vmm()
                        && self.scratch.draft_topk_lens.is_host_numa_vmm()
                    {
                        self.backend.synchronize()?;
                        let raw_ids = &self.scratch.draft_topk_ids.host_slice().expect("UMA ids")[..ids_bytes];
                        let raw_probs = &self.scratch.draft_topk_probs.host_slice().expect("UMA probs")[..probs_bytes];
                        let raw_lens = &self.scratch.draft_topk_lens.host_slice().expect("UMA lens")[..lens_bytes];
                        (
                            raw_ids.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect(),
                            raw_probs.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
                            raw_lens.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect(),
                        )
                    } else {
                        let stream = self.backend.raw_stream();
                        let pinned = self
                            .decode_step_pinned
                            .as_mut()
                            .expect("decode_step_pinned allocated");
                        let total_rb = ids_bytes + probs_bytes + lens_bytes;
                        let buf = &mut pinned.as_mut_slice()[..total_rb];
                        let (ids_dst, rest) = buf.split_at_mut(ids_bytes);
                        let (probs_dst, lens_dst) = rest.split_at_mut(probs_bytes);
                        self.mem_ops.memcpy_dtoh_async(
                            ids_dst,
                            self.scratch.draft_topk_ids.device_ptr(),
                            stream,
                        )?;
                        self.mem_ops.memcpy_dtoh_async(
                            probs_dst,
                            self.scratch.draft_topk_probs.device_ptr(),
                            stream,
                        )?;
                        self.mem_ops.memcpy_dtoh_async(
                            lens_dst,
                            self.scratch.draft_topk_lens.device_ptr(),
                            stream,
                        )?;
                        self.backend.synchronize()?;
                        let rb = &pinned.as_slice()[..total_rb];
                        let raw_ids = &rb[..ids_bytes];
                        let raw_probs = &rb[ids_bytes..ids_bytes + probs_bytes];
                        let raw_lens = &rb[ids_bytes + probs_bytes..total_rb];
                        (
                            raw_ids.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect(),
                            raw_probs.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
                            raw_lens.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect(),
                        )
                    };
                let mut out = Vec::with_capacity(hybrid.drafts.len());
                for (r, &len) in lens_i32[..n].iter().enumerate() {
                    let len = (len.max(0) as usize).min(LMHEAD_TOPK_MAX_K);
                    let base = r * LMHEAD_TOPK_MAX_K;
                    let entries: Vec<(i32, f32)> = (0..len)
                        .map(|j| (ids_i32[base + j], probs_f32[base + j]))
                        .collect();
                    if entries.is_empty() {
                        out.push(TokenDistribution {
                            entries: vec![(hybrid.drafts[r], 1.0)],
                        });
                    } else {
                        out.push(TokenDistribution { entries });
                    }
                }
                for &tok in &hybrid.drafts[n..] {
                    out.push(TokenDistribution {
                        entries: vec![(tok, 1.0)],
                    });
                }
                out
            } else {
                hybrid
                    .drafts
                    .iter()
                    .map(|&tok| TokenDistribution {
                        entries: vec![(tok, 1.0)],
                    })
                    .collect()
            };
            Ok(Some((hybrid.drafts, dists, false)))
        }

        pub(in crate::gpu_engine) fn profile_dflash2_graph(&mut self, kv_pos: i32, use_shortlist: bool) -> Result<Option<f64>> {
            if !self.use_cuda_graphs || !self.ensure_dflash2_graph(use_shortlist) {
                return Ok(None);
            }
            let Some(d) = self.dflash2.as_ref() else {
                return Ok(None);
            };
            let stream = self.backend.raw_stream();
            let ctrl = [1i32, kv_pos, kv_pos, 0];
            self.mem_ops
                .memcpy_htod_async(d.d_ctrl.device_ptr(), i32_slice_as_bytes(&ctrl), stream)?;
            let graph = if use_shortlist {
                d.graph_shortlist.as_ref()
            } else {
                d.graph_full.as_ref()
            };
            let Some(graph) = graph else {
                return Ok(None);
            };
            let us = time_gpu_loop(&self.backend, 20, 50, || {
                graph.launch_on(&self.backend)?;
                Ok(())
            })?;
            Ok(Some(us))
        }

        pub(in crate::gpu_engine) fn profile_dflash2_ingest(&mut self, kv_pos: i32) -> Result<(Option<f64>, Option<f64>)> {
            const WARMUP: usize = 20;
            const ITERS: usize = 50;
            let blk = DFLASH2_BLOCK_SIZE;
            let Some(ctx_start_ptr) =
                self.dflash2.as_ref().map(|d| d.ctrl_ptr(DFLASH2_CTRL_CTX_START_BYTE_OFF))
            else {
                return Ok((None, None));
            };
            self.mem_ops.memcpy_htod_async(
                ctx_start_ptr,
                i32_slice_as_bytes(&[kv_pos]),
                self.backend.raw_stream(),
            )?;
            let use_graph =
                should_use_dflash2_ingest_graph(self.use_cuda_graphs, self.dflash2_ingest_graph, 0, blk)
                    && self.ensure_dflash2_ingest_graph(blk);
            let graph = self
                .dflash2
                .as_ref()
                .and_then(|d| d.ingest_graphs[blk - 1].as_ref())
                .filter(|_| use_graph);
            let graph_us = match graph {
                Some(graph) => Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                    graph.launch_on(&self.backend)?;
                    Ok(())
                })?),
                None => None,
            };
            let fc_us = match self.dflash2_engine_launch() {
                Some((dl, d)) => Some(time_gpu_loop(&self.backend, WARMUP, ITERS, || {
                    launch_dflash2_fc(&dl, d, d.taps.device_ptr(), d.ctx_hidden.device_ptr(), blk)
                })?),
                None => None,
            };
            Ok((graph_us, fc_us))
        }

        pub(in crate::gpu_engine) fn profile_dflash2_components(
            &self,
            kv_pos: i32,
            use_shortlist: bool,
            graph_us: Option<f64>,
        ) -> Result<Option<serde_json::Value>> {
            const WARMUP: usize = 10;
            const ITERS: usize = 30;
            let (Some(d), Some(k)) = (self.dflash2.as_ref(), self.kernels.dflash2_kernels()) else {
                return Ok(None);
            };
            let mut ctx = self.dense_ctx();
            ctx.cublas = None;
            ctx.cublaslt_nvfp4 = None;
            let stream = ctx.stream;
            let ctrl = [1i32, kv_pos, kv_pos, 0];
            self.mem_ops
                .memcpy_htod_async(d.d_ctrl.device_ptr(), i32_slice_as_bytes(&ctrl), stream)?;
            let dl = Dflash2Launch {
                k,
                stream,
                eps: d.cfg.rms_norm_eps,
                use_pdl: ctx.use_pdl,
                v19: ctx.v19,
                v21_dflash2: ctx.v21_dflash2,
                v21_dflash2_conv: ctx.v21_dflash2_conv,
            };
            let s = &self.scratch;
            let (blk, h, rows) = (DFLASH2_BLOCK_SIZE, DFLASH2_HIDDEN, DFLASH2_MAX_DRAFTS);
            let ly = &d.layout.layers[0];
            let prefix_ptr = d.ctrl_ptr(DFLASH2_CTRL_PREFIX_BYTE_OFF);
            let (b_h, b_res, b_norm, b_conv, b_coeffs) = (
                d.blk_h.device_ptr(),
                d.blk_res.device_ptr(),
                d.blk_norm.device_ptr(),
                d.blk_conv.device_ptr(),
                d.blk_coeffs.device_ptr(),
            );
            let (b_qkv, b_attn, b_mid) = (
                d.blk_qkv.device_ptr(),
                d.blk_attn_out.device_ptr(),
                d.blk_mlp_mid.device_ptr(),
            );
            let tail = b_norm + (h * 2) as u64;
            let conv_rmsnorm = dl.k.conv_rmsnorm_v19.filter(|_| dl.v19);
            let partials = self.emit_dflash2_lmhead_topk(&ctx, rows, use_shortlist, None)?;
            let counts = dflash2_component_counts(conv_rmsnorm.is_some(), dl.conv_proj_v21().is_some());
            let mut comps = Vec::with_capacity(counts.len());
            for (name, count) in counts {
                let us = time_gpu_loop(&self.backend, WARMUP, ITERS, || match name {
                    "embed" => launch_dflash2_embed(&dl, d, self.embed_tokens.device_ptr(), b_h, blk),
                    "rmsnorm" => launch_dflash2_rmsnorm(&dl, b_h, b_res, d.w(ly.input_norm), b_norm, b_res, blk),
                    "conv_proj" => launch_dflash2_gemv(&dl, d.w(ly.attn_conv_proj), b_norm, b_coeffs, 512, h, blk),
                    "grouped_conv_pre" => {
                        launch_dflash2_grouped_conv(&dl, b_norm, b_coeffs, d.w(ly.attn_conv_base), b_conv, 0, blk)
                    }
                    "conv_proj_grouped_conv" => launch_dflash2_conv_pre(
                        &dl,
                        d,
                        (d.w(ly.attn_conv_proj), d.w(ly.attn_conv_base)),
                        (b_norm, b_coeffs, b_conv),
                        blk,
                    ),
                    "qkv" => launch_dflash2_proj(&dl, d, 0, Dflash2Proj::Qkv, b_conv, b_qkv, blk),
                    "qk_norm_rope" => launch_dflash2_qk_norm_rope(&dl, d, 0, b_qkv, prefix_ptr, blk, false),
                    "attn_sliding" => launch_dflash2_attn_sliding(&dl, d, 0, prefix_ptr, blk),
                    "attn_reduce" => launch_dflash2_attn_reduce(&dl, d, blk),
                    "o_proj" => launch_dflash2_proj(&dl, d, 0, Dflash2Proj::O, b_attn, b_h, blk),
                    "post_conv_rmsnorm" => match conv_rmsnorm {
                        Some(func) => launch_dflash2_post_conv_rmsnorm(
                            &dl,
                            func,
                            (b_h, b_coeffs, d.w(ly.attn_conv_base)),
                            b_res,
                            d.w(ly.post_attn_norm),
                            (b_norm, b_res),
                            blk,
                        ),
                        None => bail!("DFlash2 post conv + RMSNorm timed without its kernel"),
                    },
                    "grouped_conv_post" => {
                        launch_dflash2_grouped_conv(&dl, b_h, b_coeffs, d.w(ly.attn_conv_base), b_conv, 1, blk)
                    }
                    "mlp_gate_up" => launch_dflash2_mlp_gate_up_swiglu(&dl, d, 0, b_conv, b_mid, blk),
                    "mlp_down" => launch_dflash2_proj(&dl, d, 0, Dflash2Proj::Down, b_mid, b_h, blk),
                    "hidden_proj" => launch_dflash2_gemv(
                        &dl,
                        d.w(d.layout.hidden_proj),
                        tail,
                        d.blk_proj_hidden.device_ptr(),
                        DFLASH2_SELECTOR_RANK,
                        h,
                        rows,
                    ),
                    "bf16_to_f32" => {
                        let conv_fn = self
                            .kernels
                            .dflash2_bf16_to_fp16_v34_sm120
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("missing dflash2_bf16_to_fp16_v34_sm120"))?;
                        let mut p_src = tail;
                        let mut p_dst = s.x_bf16_tmp.device_ptr();
                        let mut total = (rows * h) as i32;
                        unsafe {
                            let mut args = kernel_args![p_src, p_dst, total];
                            launch_pdl_if_supported(
                                conv_fn,
                                ((rows * h).div_ceil(2048) as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                dl.stream,
                                dl.use_pdl,
                                &mut args,
                            )
                        }
                    }
                    "shortlist_lmhead" => self.emit_dflash2_lmhead_topk(&ctx, rows, use_shortlist, None).map(drop),
                    "topk_reduce" => self.emit_dflash2_topk_reduce(&ctx, rows, partials),
                    "selector_walk" => launch_dflash2_selector_walk(&dl, d, s, rows),
                    other => bail!("unknown DFlash2 component `{other}`"),
                })?;
                comps.push((name, us, count));
            }
            Ok(Some(dflash2_components_us(&comps, graph_us)))
        }
    }
}
#[cfg(feature = "cuda")]
pub(super) mod cuda_reexports {
    pub(in crate::gpu_engine) use super::cuda_part::*;
}

#[cfg(test)]
mod draft_cache_tests {
    use super::*;

    fn with_cache(test: impl FnOnce(&std::path::Path, &Dflash2Config)) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let nonce = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("draft-cache-{}-{nonce}.q4bin", std::process::id()));
        let cfg = Dflash2Config {
            target_layer_ids: DFLASH2_TARGET_LAYER_IDS,
            mask_token_id: DFLASH2_MASK_TOKEN_ID,
            block_size: DFLASH2_BLOCK_SIZE,
            rms_norm_eps: 1e-6,
            rope_theta: 1e7,
        };
        test(&path, &cfg);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn bounded_draft_upload_reuses_one_buffer_preserving_the_legacy_cache_bytes() {
        with_cache(|path, cfg| {
            assert_eq!(DRAFT_STAGING_BYTES, 8 << 20);
            let mut compact = vec![81u8; DRAFT_STAGING_BYTES + 5];
            compact[DRAFT_STAGING_BYTES..].fill(231);
            let mut weights = vec![32u8; 2 * DRAFT_STAGING_BYTES + 21];
            weights[DRAFT_STAGING_BYTES..].fill(5);
            weights[2 * DRAFT_STAGING_BYTES..].fill(79);
            let scales = [0.125f32, -0.0, f32::from_bits(1), 16.0];
            write_dflash2_fp8_cache(path, 37, cfg, &compact, &weights, &scales).unwrap();
            let expected = [
                compact.as_slice(),
                weights.as_slice(),
                bytemuck::cast_slice(&scales),
            ];
            let mut next = [0; 3];
            let mut seen = Vec::new();
            let mut addr = None;
            let reader =
                Dflash2CacheReader::open(path, 37, cfg, compact.len(), weights.len(), scales.len())
                    .unwrap()
                    .unwrap();
            reader
                .stream(|part, offset, bytes| {
                    assert_eq!(offset, next[part]);
                    assert_eq!(bytes, &expected[part][offset..offset + bytes.len()]);
                    assert!((1..=DRAFT_STAGING_BYTES).contains(&bytes.len()));
                    assert_eq!(*addr.get_or_insert(bytes.as_ptr()), bytes.as_ptr());
                    next[part] += bytes.len();
                    seen.push(part);
                    Ok(())
                })
                .unwrap();
            assert_eq!(seen, [0, 0, 1, 1, 1, 2]);
            assert_eq!(next, expected.map(<[u8]>::len));
            let old =
                read_dflash2_fp8_cache(path, 37, cfg, compact.len(), weights.len(), scales.len())
                    .unwrap()
                    .unwrap();
            assert_eq!(old.compact_bf16, compact);
            assert_eq!(old.fp8_weights, weights);
            assert_eq!(old.fp8_scales, scales);
        });
    }

    #[test]
    fn bounded_draft_upload_stops_on_copy_or_read_error_and_rejects_invalid_lengths() {
        with_cache(|path, cfg| {
            write_dflash2_fp8_cache(path, 6, cfg, &[1, 4], &[3, 5, 8], &[0.25]).unwrap();
            let open = || {
                Dflash2CacheReader::open(path, 6, cfg, 2, 3, 1)
                    .unwrap()
                    .unwrap()
            };
            assert!(
                Dflash2CacheReader::open(path, 6, cfg, 2, 3, usize::MAX)
                    .unwrap()
                    .is_none()
            );
            assert!(
                Dflash2CacheReader::open(path, 6, cfg, usize::MAX, 3, 1)
                    .unwrap()
                    .is_none()
            );
            let mut writes = Vec::new();
            let failed = open().stream(|part, _, _| {
                writes.push(part);
                anyhow::ensure!(part != 1, "copy failed");
                Ok(())
            });
            assert_eq!(failed.unwrap_err().to_string(), "copy failed");
            assert_eq!(writes, [0, 1]);
            let ready = open();
            let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
            file.set_len(file.metadata().unwrap().len() - 1).unwrap();
            writes.clear();
            let failed = ready.stream(|part, _, bytes| {
                writes.push(part);
                assert_eq!(bytes, [&[1, 4][..], &[3, 5, 8][..]][part]);
                Ok(())
            });
            assert!(failed.is_err());
            assert_eq!(writes, [0, 1]);
            assert!(
                read_dflash2_fp8_cache(path, 6, cfg, 2, 3, 1)
                    .unwrap()
                    .is_none()
            );
        });
    }

    #[test]
    fn cached_and_new_draft_uploads_share_the_device_layout_without_an_extra_owned_copy() {
        with_cache(|path, cfg| {
            let data = std::sync::Arc::new(Dflash2Fp8CachePayload {
                compact_bf16: vec![1, 2, 3, 4],
                fp8_weights: vec![23, 56],
                fp8_scales: vec![1.0, -0.0],
            });
            write_dflash2_fp8_cache(
                path,
                8,
                cfg,
                &data.compact_bf16,
                &data.fp8_weights,
                &data.fp8_scales,
            )
            .unwrap();
            let read = |bounded| {
                Dflash2Source::from_cache(
                    Dflash2CacheReader::open(path, 8, cfg, 4, 2, 2)
                        .unwrap()
                        .unwrap(),
                    bounded,
                )
                .unwrap()
            };
            let prepared = Dflash2Source::Fp8(data.clone());
            assert_eq!(std::sync::Arc::strong_count(&data), 2);
            let expected = [
                data.compact_bf16.as_slice(),
                data.fp8_weights.as_slice(),
                bytemuck::cast_slice(&data.fp8_scales),
            ];
            let bounded = read(true);
            let fallback = read(false);
            assert_eq!(
                matches!(bounded, Dflash2Source::Cache(_)),
                cfg!(target_endian = "little")
            );
            assert!(matches!(fallback, Dflash2Source::Fp8(_)));
            for source in [prepared, bounded, fallback] {
                assert!(source.has_fp8());
                let mut actual = [vec![], vec![], vec![]];
                source
                    .copy_to(|part, offset, bytes| {
                        assert_eq!(actual[part].len(), offset);
                        actual[part].extend_from_slice(bytes);
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(actual.each_ref().map(Vec::as_slice), expected);
            }
            assert_eq!(std::sync::Arc::strong_count(&data), 1);
            let source = Dflash2Source::Bf16(vec![1, 7]);
            assert!(!source.has_fp8());
            let mut writes = 0;
            source
                .copy_to(|part, offset, bytes| {
                    assert_eq!((part, offset), (0, 0));
                    assert_eq!(bytes, [1, 7]);
                    writes += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(writes, 1);
        });
    }

    #[cfg(unix)]
    #[test]
    fn draft_cache_links_follow_target_lengths_and_reject_missing_targets() {
        use std::os::unix::fs::symlink;
        with_cache(|marker, _| {
            std::fs::write(marker, []).unwrap();
            let root = marker.with_extension("data");
            let links = marker.with_extension("links");
            std::fs::create_dir(&root).unwrap();
            std::fs::create_dir(&links).unwrap();
            let cfg = root.join("config.json");
            let weights = root.join("real.safetensors");
            std::fs::write(&cfg, b"{}").unwrap();
            std::fs::write(&weights, b"draft").unwrap();
            let linked_cfg = links.join("config.json");
            let linked_weights = links.join("real.safetensors");
            symlink(&cfg, &linked_cfg).unwrap();
            symlink(&weights, &linked_weights).unwrap();
            let original = dflash2_dir_source_fingerprint(&root).unwrap();
            let linked = dflash2_dir_source_fingerprint(&links).unwrap();
            std::fs::write(&weights, b"draft with a different length").unwrap();
            let changed = dflash2_dir_source_fingerprint(&links).unwrap();
            std::fs::remove_file(&weights).unwrap();
            let broken = dflash2_dir_source_fingerprint(&links);
            std::fs::remove_file(cfg).unwrap();
            std::fs::remove_file(linked_cfg).unwrap();
            std::fs::remove_file(linked_weights).unwrap();
            std::fs::remove_dir(root).unwrap();
            std::fs::remove_dir(links).unwrap();
            assert_eq!(original, linked);
            assert_ne!(changed, linked);
            assert!(broken.is_err());
        });
    }

    #[test]
    fn draft_rounding_preserves_table_ties_saturation_nonfinite_and_unsigned_zero() {
        let check = |x: f32| {
            assert_eq!(
                draft_fp8_byte(x),
                qwen4_weights::f32_to_fp8_e4m3(x),
                "{:#010x}",
                x.to_bits()
            );
        };
        for code in 0u8..126 {
            let a = qwen4_weights::fp8_e4m3_to_f32(code);
            let b = qwen4_weights::fp8_e4m3_to_f32(code + 1);
            let tie = (a + b) * 0.5;
            for v in [a, tie.next_down(), tie, tie.next_up(), b] {
                check(v);
                check(-v);
            }
        }
        for bits in 0..=u16::MAX {
            let x = f32::from_bits(u32::from(bits) << 16);
            check(x);
            check(x / 0.015625);
            check(x / 0.027351);
            check(x / 1e-12);
        }
    }

    #[test]
    fn draft_row_scale_handles_nonfinite_inputs_and_odd_widths_like_the_reference() {
        for width in [1usize, 7, 16, 31, 128, 501, 2048, 6144, 10240] {
            let mut source = vec![0; 5 * width * 2];
            for (i, pair) in source.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let x = match i / width {
                    0 => f32::from_bits(((i * 9187) as u32) << 16),
                    1 => -0.0,
                    2 => (i as f32 * 0.19).sin() * 0.075,
                    3 if i % 3 == 0 => f32::NAN,
                    3 => f32::NEG_INFINITY,
                    _ => f32::from_bits(0x8001_0000),
                };
                pair.copy_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
            }
            let mut expected = vec![0; 5 * width];
            let mut scales = vec![0f32; 5];
            for (row, src) in source.chunks_exact(width * 2).enumerate() {
                let values = src
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| f32::from_bits(u32::from(u16::from_le_bytes(*p)) << 16))
                    .collect::<Vec<_>>();
                scales[row] = (values.iter().fold(0f32, |m, x| m.max(x.abs())) / 448.).max(1e-12);
                for (col, v) in values.iter().enumerate() {
                    expected[row * width + col] = qwen4_weights::f32_to_fp8_e4m3(*v / scales[row]);
                }
            }
            let mut dst = vec![255; 5 * width + 6];
            let mut actual = [-1f32; 9];
            quantize_dflash2_fp8_parallel(&source, &[(0, 5, width, 3, 2)], &mut dst, &mut actual);
            assert_eq!(&dst[3..3 + 5 * width], expected);
            assert_eq!(&dst[..3], &[255; 3]);
            assert_eq!(&dst[3 + 5 * width..], &[255; 3]);
            assert_eq!(&actual[2..7], scales);
            assert_eq!(&actual[..2], &[-1.; 2]);
            assert_eq!(&actual[7..], &[-1.; 2]);
        }
    }

    #[test]
    fn draft_packing_reads_only_contiguous_parts_of_the_current_projection() {
        let copy = |dst: usize, bytes| Dflash2Copy {
            name: dst.to_string(),
            dst,
            bytes,
        };
        let copies = [
            copy(0, 8),
            copy(8, 6),
            copy(14, 4),
            copy(18, 8),
            copy(26, 12),
        ];
        let specs = [(14, 3, 2, 0, 0), (26, 2, 3, 6, 3), (0, 1, 4, 12, 5)];
        let input = (0..19)
            .flat_map(|i| (((i as f32 * 0.25 - 1.5).to_bits() >> 16) as u16).to_le_bytes())
            .collect::<Vec<_>>();
        let mut reference = ([0u8; 16], [0f32; 6]);
        quantize_dflash2_fp8_parallel(&input, &specs, &mut reference.0, &mut reference.1);
        let mut out = ([0u8; 16], [0f32; 6]);
        let mut reads = vec![];
        let mut addr = None;
        quantize_draft_matrices(&copies, &specs, &mut out.0, &mut out.1, |c, dst| {
            assert_eq!(c.bytes, dst.len());
            if c.dst != 18 {
                assert_eq!(*addr.get_or_insert(dst.as_ptr()), dst.as_ptr());
            }
            reads.push(c.dst);
            dst.copy_from_slice(&input[c.dst..c.dst + c.bytes]);
            Ok(())
        })
        .unwrap();
        assert_eq!(reads, [14, 18, 26, 0]);
        assert_eq!(reference, out);
        for bad in [&copies[0..3], &copies[1..], &copies[0..0]] {
            let err = quantize_draft_matrices(bad, &specs, &mut out.0, &mut out.1, |_, _| Ok(()));
            assert!(err.is_err());
        }
        let mut count = 0;
        let err = quantize_draft_matrices(&copies, &specs, &mut out.0, &mut out.1, |_, _| {
            count += 1;
            anyhow::ensure!(count != 2, "short source");
            Ok(())
        });
        assert_eq!(err.unwrap_err().to_string(), "short source");
        assert_eq!(count, 2);
    }

    #[cfg(unix)]
    #[test]
    fn draft_writer_never_follows_a_stale_temporary_link_and_publishes_owner_only() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        with_cache(|path, cfg| {
            let link = path.with_extension(format!("q4bin.tmp.{}", std::process::id()));
            let victim = path.with_extension("other");
            std::fs::write(&victim, b"unchanged").unwrap();
            symlink(&victim, &link).unwrap();
            write_dflash2_fp8_cache(path, 123, cfg, &[1, 2], &[3], &[-0., 0.125]).unwrap();
            let data = std::fs::read(&victim).unwrap();
            let published = std::fs::symlink_metadata(path).unwrap();
            let preserved = std::fs::read_link(&link).ok();
            let _ = std::fs::remove_file(&link);
            std::fs::remove_file(&victim).unwrap();
            assert_eq!(data, b"unchanged");
            assert_eq!(preserved, Some(victim));
            assert!(published.is_file());
            assert_eq!(published.permissions().mode() & 0o077, 0);
            let result = read_dflash2_fp8_cache(path, 123, cfg, 2, 1, 2)
                .unwrap()
                .unwrap();
            assert_eq!(result.fp8_scales[0].to_bits(), (-0f32).to_bits());
            assert_eq!(result.fp8_scales[1], 0.125);
        });
    }

    #[test]
    fn draft_packing_rejects_oversized_shapes_and_offsets_before_reading_or_mutating() {
        let copies = [Dflash2Copy {
            name: "first".into(),
            dst: 0,
            bytes: 2,
        }];
        for bad in [
            (0, usize::MAX, 2, 0, 0),
            (0, usize::MAX / 2, 2, 0, 0),
            (usize::MAX, 1, 1, 0, 0),
            (0, 1, 1, usize::MAX, 0),
            (0, 1, 1, 0, usize::MAX),
            (0, 1, 0, 0, 0),
            (0, 0, 1, 0, 0),
            (0, 1, 3, 0, 0),
            (0, 1, 1, 2, 0),
            (0, 1, 1, 0, 2),
        ] {
            let mut weights = [17; 2];
            let mut scales = [-3.; 2];
            let result = quantize_draft_matrices(
                &copies,
                &[(0, 1, 1, 0, 0), bad],
                &mut weights,
                &mut scales,
                |_, _| panic!("read before validating {bad:?}"),
            );
            assert!(result.is_err(), "{bad:?}");
            assert_eq!(weights, [17; 2]);
            assert_eq!(scales, [-3.; 2]);
        }
    }

    #[test]
    fn empty_projection_does_not_expand_or_advance_unrelated_row_ranges() {
        let src = [0, 0, 0, 64, 128, 63];
        let mut q = [9; 6];
        let mut s = [-1.; 6];
        let specs = [(4, 1, 1, 1, 1), (0, 0, usize::MAX, 2, 2), (2, 1, 1, 4, 3)];
        quantize_dflash2_fp8_parallel(&src, &specs, &mut q, &mut s);
        assert_eq!(q, [9, 126, 9, 9, 126, 9]);
        assert_eq!(s, [-1., 1. / 448., -1., 2. / 448., -1., -1.]);
    }
}
