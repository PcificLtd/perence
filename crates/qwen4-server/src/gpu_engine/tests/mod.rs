use super::*;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::qwen4_sampler::{SamplingParams, TokenSampler};
use crate::tool_routing::ToolId;
use qwen4_core::KvCacheDType;

pub(super) const GPU_ENGINE_PROD_SRC: &str = concat!(
    include_str!("../mod.rs"),
    "\n",
    include_str!("../config_and_types.rs"),
    "\n",
    include_str!("../scheduler.rs"),
    "\n",
    include_str!("../prefix_and_caches.rs"),
    "\n",
    include_str!("../spec_and_grammar.rs"),
    "\n",
    include_str!("../green_ctx_and_l2.rs"),
    "\n",
    include_str!("../boot_and_vmm.rs"),
    "\n",
    include_str!("../prefill.rs"),
    "\n",
    include_str!("../qsa.rs"),
    "\n",
    include_str!("../decode_single.rs"),
    "\n",
    include_str!("../decode_concurrent.rs"),
    "\n",
    include_str!("../moe_and_layers.rs")
);

pub(super) const SM120_ALL_CUDA_SRC: &str = concat!(
    include_str!("../../../../qwen4-kernels/kernels/sm120/common.cuh"),
    "\n",
    include_str!("../../../../qwen4-kernels/kernels/sm120/gemv_gemm.cuh"),
    "\n",
    include_str!("../../../../qwen4-kernels/kernels/sm120/hc_and_norms.cuh"),
    "\n",
    include_str!("../../../../qwen4-kernels/kernels/sm120/gdn.cuh"),
    "\n",
    include_str!("../../../../qwen4-kernels/kernels/sm120/attention.cuh"),
    "\n",
    include_str!("../../../../qwen4-kernels/kernels/sm120/qsa.cuh"),
    "\n",
    include_str!("../../../../qwen4-kernels/kernels/sm120/moe.cuh"),
    "\n",
    include_str!("../../../../qwen4-kernels/kernels/sm120/lmhead.cuh"),
    "\n",
    include_str!("../../../../qwen4-kernels/kernels/sm120/dflash2.cuh"),
    "\n",
    include_str!("../../../../qwen4-kernels/kernels/sm120/vision_and_ple.cuh"),
);

pub(super) const WIDE_SM120A_CUDA_SRC: &str = concat!(
    include_str!("../../../../perence-5090/kernels/qwen4_rtx5090_sm120a.cu"),
    "\n",
    include_str!("../../../../perence-5090/kernels/wide_sm120a.cuh"),
);

mod config_and_planning;
mod kernels_and_dispatch;
mod prefix_and_caches;
mod scheduler_and_batching;
mod spec_and_dflash2;


// ---------------------------------------------------------------------------------------
// Wave 2A
// ---------------------------------------------------------------------------------------

pub(in crate::gpu_engine) fn wave2a_contract(
    tenant: Option<&str>,
    run: Option<&str>,
    zdr: bool,
    ttl: u64,
) -> crate::tool_routing::RequestContract {
    crate::tool_routing::RequestContract {
        tool: ToolId::new("tool-a"),
        release: "2.0.1".into(),
        run_id: run.map(str::to_string),
        tenant_id: tenant.map(str::to_string),
        priority: crate::tool_routing::RequestPriority::Background,
        zdr,
        cache_ttl_secs: ttl,
        schema_hints: None,
        run_generation: Default::default(),
    }
}

pub(in crate::gpu_engine) fn wave2a_caches(ssd_dir: Option<std::path::PathBuf>) -> EngineSessionCaches {
    EngineSessionCaches::new(
        qwen4_cache::ttl_session_cache::CheckpointStoreConfig {
            ram_budget_bytes: 1 << 20,
            ssd_dir,
            max_ttl: std::time::Duration::from_secs(3600),
        },
        1 << 20,
        0xfeed,
    )
    .expect("caches")
}

pub(in crate::gpu_engine) fn wave2a_unique_dir(tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!(
        "perence-wave2a-{tag}-{}-{nanos}",
        std::process::id()
    ))
}

pub(in crate::gpu_engine) fn wave2a_scheduler(chunk: usize) -> ConcurrentScheduler {
    let plan = SlotCapacityPlan {
        slots: 16,
        kv_pages: 4096,
        kv_bytes: 0,
        ssm_slot_bytes: 0,
        ssm_bytes: 0,
    };
    ConcurrentScheduler::new(&plan, KvCacheDType::FP8E4M3, chunk).expect("scheduler")
}

pub(in crate::gpu_engine) fn wave2a_tools_json() -> String {
    serde_json::json!([
        {"type": "function", "function": {"name": "submit_check", "parameters": {
            "type": "object",
            "properties": {"verdict": {"type": "string", "enum": ["pass", "fail"]}},
            "required": ["verdict"]}}},
        {"type": "function", "function": {"name": "web_search", "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]}}}
    ])
    .to_string()
}

// ---------------------------------------------------------------------------------------
// Wave 2A-Finish: live %globaltimer trace ring, L2 session checkpoints, fused stoch verify.
// ---------------------------------------------------------------------------------------

pub(in crate::gpu_engine) fn finish_stamp_bytes(s: &crate::telemetry::GpuRoundStamp) -> [u8; 48] {
    let mut b = [0u8; 48];
    b[0..8].copy_from_slice(&s.tvb.to_le_bytes());
    b[8..16].copy_from_slice(&s.tve.to_le_bytes());
    b[16..24].copy_from_slice(&s.tdb.to_le_bytes());
    b[24..32].copy_from_slice(&s.tde.to_le_bytes());
    b[32..36].copy_from_slice(&s.p1.to_le_bytes());
    b[36..40].copy_from_slice(&s.margin.to_le_bytes());
    b[40..44].copy_from_slice(&s.ent.to_le_bytes());
    b[44..48].copy_from_slice(&s.round.to_le_bytes());
    b
}

// ========================================================================================
// Wave 2C: 16-slot iteration-level continuous batching driver (GPU-free mock backend).
// ========================================================================================

#[derive(Default)]
pub(in crate::gpu_engine) struct Wave2cLog {
    pub(in crate::gpu_engine) tokens: Vec<(u64, i32, String)>,
    pub(in crate::gpu_engine) done: Vec<(u64, Result<GenerateSummary, String>)>,
}

pub(in crate::gpu_engine) type Wave2cLogRef = std::sync::Arc<std::sync::Mutex<Wave2cLog>>;

pub(in crate::gpu_engine) fn wave2c_job(
    id: u64,
    prompt_len: usize,
    max_tokens: usize,
    priority: Option<crate::tool_routing::RequestPriority>,
    stop_after: Option<usize>,
    log: &Wave2cLogRef,
) -> ConcurrentJob {
    let contract = priority.map(|priority| crate::tool_routing::RequestContract {
        tool: crate::tool_routing::ToolId::new("chat-assistant"),
        release: "r1".into(),
        run_id: None,
        tenant_id: None,
        priority,
        zdr: true,
        cache_ttl_secs: 0,
        schema_hints: None,
        run_generation: Default::default(),
    });
    let prompt: Vec<i32> = (0..prompt_len as i32).map(|i| 100 + i).collect();
    let positions: Vec<i32> = (0..prompt_len as i32).collect();
    let (tok_log, done_log) = (log.clone(), log.clone());
    let mut emitted = 0usize;
    ConcurrentJob {
        job_id: id,
        input: GenerateInput {
            prompt_tokens: prompt,
            pos_t: positions.clone(),
            pos_h: positions.clone(),
            pos_w: positions,
            images: Vec::new(),
            sampling: SamplingParams {
                seed: id,
                ..SamplingParams::default()
            },
            max_tokens,
            tool_hint: None,
            json_lookahead: None,
            json_schema: None,
        },
        ext: GenerateRequestExt {
            contract,
            ..GenerateRequestExt::default()
        },
        on_token: Box::new(move |tok, text| {
            tok_log.lock().unwrap().tokens.push((id, tok, text.to_string()));
            emitted += 1;
            stop_after.is_none_or(|n| emitted < n)
        }),
        on_done: Box::new(move |res| {
            done_log
                .lock()
                .unwrap()
                .done
                .push((id, res.map_err(|e| format!("{e:#}"))));
        }),
        stop_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        enqueued_at: std::time::Instant::now(),
        needs_worker_detok: true,
    }
}

/// Mock GPU: job `id` emits `script(id)` (tok0, tok1, ...); checks the paged-KV invariants of
/// every row it is handed.
pub(in crate::gpu_engine) struct Wave2cBackend {
    pub(in crate::gpu_engine) max_seq_len: usize,
    pub(in crate::gpu_engine) eos_at: HashMap<u64, usize>,
    pub(in crate::gpu_engine) slot_job: HashMap<usize, (u64, usize)>,
    pub(in crate::gpu_engine) single: Vec<u64>,
    pub(in crate::gpu_engine) prefills: Vec<(usize, u64)>,
    pub(in crate::gpu_engine) ticks: Vec<Vec<(usize, i32, usize, usize)>>,
    pub(in crate::gpu_engine) released: Vec<usize>,
    pub(in crate::gpu_engine) fail_tick: Option<usize>,
    pub(in crate::gpu_engine) traces: Vec<(Arc<crate::telemetry::TurnTrace>, bool)>,
    /// L1 prefix each job's prefill restores (Wave 3C CoW tests).
    pub(in crate::gpu_engine) l1_hints: HashMap<u64, L1PrefixHint>,
    /// Per slot: KV rows mapped read-only from a pinned L1 prefix.
    pub(in crate::gpu_engine) shared_rows: HashMap<usize, usize>,
    /// `(job, shared rows)` of every prefill.
    pub(in crate::gpu_engine) prefill_shared: Vec<(u64, usize)>,
    /// `system` role tokens: when set, jobs get auto system-prefix hints (Track W7-E).
    pub(in crate::gpu_engine) auto_role: Option<Vec<i32>>,
    /// `(tenant, run)` deletions the next admission must apply to automatic prefix pins.
    pub(in crate::gpu_engine) deleted_runs: Vec<(String, String)>,
    /// When wrapped by a speculative backend (`k > 0`), `reserve_ahead` may have already
    /// allocated lookahead pages ahead of `kv_len.div_ceil(16)` before a unified plain pass.
    pub(in crate::gpu_engine) allow_reserved_ahead: bool,
}

impl Wave2cBackend {
    pub(in crate::gpu_engine) fn new() -> Self {
        Self {
            max_seq_len: 4096,
            eos_at: HashMap::new(),
            slot_job: HashMap::new(),
            single: Vec::new(),
            prefills: Vec::new(),
            ticks: Vec::new(),
            released: Vec::new(),
            fail_tick: None,
            traces: Vec::new(),
            l1_hints: HashMap::new(),
            shared_rows: HashMap::new(),
            prefill_shared: Vec::new(),
            auto_role: None,
            deleted_runs: Vec::new(),
            allow_reserved_ahead: false,
        }
    }

    pub(in crate::gpu_engine) fn token(&self, job: u64, idx: usize) -> i32 {
        if self.eos_at.get(&job) == Some(&idx) {
            crate::qwen4_tokenizer::IM_END_ID
        } else {
            (job as i32) * 1000 + idx as i32
        }
    }
}

impl ConcurrentSlotBackend for Wave2cBackend {
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn serve_single(&mut self, job: ConcurrentJob) {
        self.single.push(job.job_id);
        let summary = GenerateSummary {
            prompt_tokens: job.input.prompt_tokens.len(),
            finish_reason: "length",
            ..GenerateSummary::default()
        };
        (job.on_done)(Ok(summary));
    }

    fn prefill_slot(
        &mut self,
        slot: usize,
        page_table: &[u32],
        shared_prefix_rows: usize,
        job: &mut ConcurrentJob,
    ) -> anyhow::Result<SlotPrefillOutcome> {
        let prompt_len = job.input.prompt_tokens.len();
        assert_eq!(page_table.len(), prompt_len.div_ceil(16), "prompt pages reserved at admit");
        assert!(!self.slot_job.contains_key(&slot), "slot {slot} handed out twice");
        assert_eq!(shared_prefix_rows % 16, 0, "only whole pages are shared");
        self.shared_rows.insert(slot, shared_prefix_rows);
        self.prefill_shared.push((job.job_id, shared_prefix_rows));
        self.slot_job.insert(slot, (job.job_id, prompt_len));
        self.prefills.push((slot, job.job_id));
        let tok0 = self.token(job.job_id, 0);
        let eos = tok0 == crate::qwen4_tokenizer::IM_END_ID;
        Ok(SlotPrefillOutcome {
            tok0: (!eos).then_some(tok0),
            summary: GenerateSummary {
                prompt_tokens: prompt_len,
                completion_tokens: usize::from(!eos),
                finish_reason: if eos { "stop" } else { "length" },
                ttft_ms: 1.0,
                ..GenerateSummary::default()
            },
            rope_pos: prompt_len as i32,
        })
    }

    fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
        if self.fail_tick == Some(self.ticks.len()) {
            self.ticks.push(Vec::new());
            anyhow::bail!("injected CUDA failure");
        }
        assert!((1..=16).contains(&rows.len()));
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        let mut tick = Vec::new();
        for r in rows {
            assert!(seen.insert(r.slot), "slot {} twice in one tick", r.slot);
            let (job, prompt_len) = self.slot_job[&r.slot];
            // KV rows = prompt + generated (the fed token is the last generated one).
            assert_eq!(r.kv_len, prompt_len + r.generated.len());
            if self.allow_reserved_ahead {
                assert!(
                    r.page_table.len() >= r.kv_len.div_ceil(16),
                    "reserved-ahead page table must cover kv_len"
                );
            } else {
                assert_eq!(r.page_table.len(), r.kv_len.div_ceil(16), "page growth at 16-token boundaries");
            }
            assert_eq!(r.rope_pos as usize, r.kv_len - 1);
            assert_eq!(r.history.len(), r.kv_len);
            assert_eq!(r.history.last(), Some(&r.token));
            assert_eq!(r.generated.last(), Some(&r.token));
            assert_eq!(r.sampling.seed, job, "each row carries its own job's sampling params");
            tick.push((r.slot, r.token, r.kv_len, r.page_table.len()));
            out.push(self.token(job, r.generated.len()));
        }
        // Distinct slots never share a physical page outside a pinned L1 prefix.
        let mut pages = HashSet::new();
        for r in rows {
            let shared = self.shared_rows.get(&r.slot).copied().unwrap_or(0) / 16;
            for &p in &r.page_table[shared..] {
                assert!(pages.insert(p), "page {p} aliased across slots");
            }
        }
        self.ticks.push(tick);
        Ok(out)
    }

    fn token_text(&mut self, _slot: usize, token: i32) -> String {
        format!("<{token}>")
    }

    fn l1_prefix_hint(&mut self, job: &ConcurrentJob) -> Option<L1PrefixHint> {
        self.l1_hints.get(&job.job_id).copied()
    }

    fn auto_prefix_hint(&mut self, job: &ConcurrentJob) -> Option<AutoPrefixHint> {
        auto_system_prefix_hint(&job.input.prompt_tokens, &job.ext, self.auto_role.as_deref()?)
    }

    fn take_deleted_prefix_runs(&mut self) -> Vec<(String, String)> {
        std::mem::take(&mut self.deleted_runs)
    }

    fn release_slot(&mut self, slot: usize) {
        assert!(self.slot_job.remove(&slot).is_some(), "release of idle slot {slot}");
        self.shared_rows.remove(&slot);
        self.released.push(slot);
    }

    fn think_ids(&self) -> (Option<i32>, Option<i32>) {
        (None, None)
    }

    fn record_turn_trace(&mut self, trace: Arc<crate::telemetry::TurnTrace>, zdr: bool) {
        self.traces.push((trace, zdr));
    }
}

pub(in crate::gpu_engine) fn wave2c_scheduler(slots: usize, kv_pages: usize) -> ConcurrentScheduler {
    let plan = SlotCapacityPlan {
        slots,
        kv_pages,
        kv_bytes: 0,
        ssm_slot_bytes: 0,
        ssm_bytes: 0,
    };
    ConcurrentScheduler::new(&plan, KvCacheDType::FP8E4M3, 1024).expect("scheduler")
}

pub(in crate::gpu_engine) fn wave2c_done(log: &Wave2cLogRef, id: u64) -> GenerateSummary {
    let log = log.lock().unwrap();
    let hits: Vec<_> = log.done.iter().filter(|(j, _)| *j == id).collect();
    assert_eq!(hits.len(), 1, "job {id} must finish exactly once");
    hits[0].1.clone().expect("job ok")
}

pub(in crate::gpu_engine) fn wave2c_tokens(log: &Wave2cLogRef, id: u64) -> Vec<i32> {
    log.lock().unwrap().tokens.iter().filter(|(j, ..)| *j == id).map(|t| t.1).collect()
}

// ---------------------------------------------------------------------------------------
// Wave 3B: tenant-scoped VRAM vision cache, live L1 bake, V14 kernels, chained drafts,
// single verify readback, bucketed concurrent graphs.
// ---------------------------------------------------------------------------------------

pub(in crate::gpu_engine) fn wave3b_emb() -> qwen4_cache::ttl_session_cache::VisionEmbedding {
    qwen4_cache::ttl_session_cache::VisionEmbedding {
        grid_thw: [1, 4, 4],
        num_tokens: 4,
        bf16_embeddings: vec![7; 16],
    }
}

/// One simulated request through the VRAM cache + L3 write-through, mirroring
/// `generate_stream_ext`: scoped VRAM lookup, ViT on a miss, then the write-through plan.
pub(in crate::gpu_engine) fn wave3b_vision_trip(
    vram: &mut HashSet<VramVisionKey>,
    caches: &mut EngineSessionCaches,
    contract: Option<&crate::tool_routing::RequestContract>,
    sha: [u8; 32],
    content_hash: u64,
) -> (bool, usize) {
    let tenant = contract.and_then(|c| c.tenant_id.as_deref());
    let key = vram_vision_key(tenant, Some(&sha), content_hash);
    let vram_hit = vram.contains(&key);
    let before: HashSet<VramVisionKey> = vram.clone();
    if !vram_hit {
        vram.insert(key.clone());
    }
    let retain = !contract.is_some_and(|c| c.zdr || c.cache_ttl_secs == 0);
    let writes = plan_vision_l3_write_through(
        retain,
        &[sha],
        std::slice::from_ref(&key),
        |k| vram.contains(k),
        |s| caches.lookup_vision_hash(tenant, s),
    );
    for &i in &writes {
        let _ = i;
        caches.put_vision(&VisionCachePolicy::for_prewarm(contract), &sha, wave3b_emb()).expect("put");
    }
    if contract.is_some_and(|c| c.zdr) {
        vram.retain(|k| before.contains(k));
    }
    (vram_hit, writes.len())
}

/// Counts the parameters of `extern "C" __global__ ... void <name>(...)` in the cubin source.
pub(in crate::gpu_engine) fn wave3b_cu_param_count(name: &str) -> usize {
    let src = SM120_ALL_CUDA_SRC;
    let at = src
        .find(&format!("void {name}("))
        .unwrap_or_else(|| panic!("{name} not in SM120_ALL_CUDA_SRC"));
    let code: String = src[at..]
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect();
    let open = code.find('(').expect("(");
    let close = code.find(')').expect(")");
    code[open + 1..close]
        .split(',')
        .filter(|p| !p.trim().is_empty())
        .count()
}

pub(in crate::gpu_engine) fn wave3b_matcher(history: &[i32]) -> crate::tool_routing::SuffixDraftMatcher {
    let mut m = crate::tool_routing::SuffixDraftMatcher::with_capacity(256);
    m.push_slice(history);
    m
}

pub(in crate::gpu_engine) fn wave4b_raw_state(tokens: &[i32]) -> RawCapturedSessionState<Vec<u8>> {
    let kv_layer = kv_layer_snapshot_bytes(tokens.len(), KvCacheDType::FP8E4M3);
    let spans = plan_capture_spans(CaptureSizes {
        kv_layer_bytes: kv_layer,
        num_full_layers: 2,
        mtp: true,
        ssm_bytes: 4096,
        conv_bytes: 1024,
        ple_conv_bytes: Some(512),
        hc_bytes: 256,
    });
    let buf: Vec<u8> = (0..spans.total).map(|i| (i % 251) as u8).collect();
    RawCapturedSessionState {
        buf,
        spans,
        tool_id: SESSION_SNAPSHOT_TOOL_ID.to_string(),
        release: "run-1".into(),
        prompt_tokens: tokens.to_vec(),
        next_rope_pos: tokens.len() as i32,
        kv_dtype: KvCacheDType::FP8E4M3,
        num_full_layers: 2,
        num_linear_layers: 3,
        weights_fingerprint: 0,
    }
}

// ---------------------------------------------------------------------------------------
// Wave 5B: DFlash2 drafter integration + `B = 8` verify knobs.
// ---------------------------------------------------------------------------------------

pub(in crate::gpu_engine) fn wave5b_dflash2_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "num_hidden_layers": 5,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "sliding_window": 2048,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000000.0,
        "is_causal": true,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 248077,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "selector_rank": 256,
            "selector_top_k": 16
        }
    })
}

pub(in crate::gpu_engine) fn wave5b_meta(name: &str) -> Option<(qwen4_core::DType, Vec<usize>)> {
    dflash2_tensor_specs()
        .into_iter()
        .find(|(n, _)| n == name)
        .map(|(_, shape)| (qwen4_core::DType::BF16, shape))
}

/// Metadata of a ring snapshot entry for LRU tests.
pub(in crate::gpu_engine) fn ring_entry(
    id: Dflash2RingId,
    coverage: Dflash2Coverage,
    allow_host_spill: bool,
    expires_at: Option<std::time::Instant>,
) -> Dflash2RingEntry {
    Dflash2RingEntry {
        id,
        coverage,
        allow_host_spill,
        expires_at,
        run_claims: Vec::new(),
    }
}

/// Host-memory stand-in for the device side of ring snapshots. Freshly allocated snapshots
/// hold sentinel bytes, as reused VRAM would hold an earlier owner's rows, and every
/// device-to-host read is counted.
pub(in crate::gpu_engine) struct T3aRingDevice {
    pub(in crate::gpu_engine) ring: Vec<u8>,
    pub(in crate::gpu_engine) host_reads: usize,
}

pub(in crate::gpu_engine) type T3aSnap = std::rc::Rc<std::cell::RefCell<Vec<u8>>>;

impl T3aRingDevice {
    pub(in crate::gpu_engine) fn new(fill: u8) -> Self {
        Self {
            ring: vec![fill; dflash2_ring_kv_bytes()],
            host_reads: 0,
        }
    }
}

impl Dflash2RingDevice for T3aRingDevice {
    type Snapshot = T3aSnap;

    fn alloc_snapshot(&mut self) -> anyhow::Result<T3aSnap> {
        Ok(std::rc::Rc::new(std::cell::RefCell::new(vec![0xee; dflash2_ring_kv_bytes()])))
    }

    fn zero_snapshot(&mut self, snap: &T3aSnap) -> anyhow::Result<()> {
        snap.borrow_mut().fill(0);
        Ok(())
    }

    fn copy_ring_bytes(&mut self, snap: &T3aSnap, range: std::ops::Range<usize>) -> anyhow::Result<()> {
        snap.borrow_mut()[range.clone()].copy_from_slice(&self.ring[range]);
        Ok(())
    }

    fn read_snapshot(&mut self, snap: &T3aSnap) -> anyhow::Result<Vec<u8>> {
        self.host_reads += 1;
        Ok(snap.borrow().clone())
    }
}

pub(in crate::gpu_engine) fn t3a_session_write(
    tenant: &str,
    run: &str,
    tokens: &[i32],
    allow_host_spill: bool,
    expires_at: Option<std::time::Instant>,
) -> Dflash2RingWrite {
    let contract = wave2a_contract(Some(tenant), Some(run), false, 300);
    Dflash2RingWrite {
        id: dflash2_session_ring_id(&contract, tokens, &[], &[]).expect("id"),
        allow_host_spill,
        expires_at,
        run_claims: Vec::new(),
    }
}

pub(in crate::gpu_engine) fn wave6b_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

pub(in crate::gpu_engine) fn wave6b_bf16_round(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & 0xFFFF_0000)
}

// ---------------------------------------------------------------------------------------
// Wave 8B: warm Engram RAM cache, V17 TC min batch, independent V14 GDN fuse, V18 kernels.
// ---------------------------------------------------------------------------------------

pub(in crate::gpu_engine) fn tc(enabled: bool, min_b: i32) -> V17TcGate {
    V17TcGate { enabled, min_b }
}

/// Reference copy of `ssd_engram_runtime::normalized_ngram_key` (private there).
pub(in crate::gpu_engine) fn wave8b_reference_ngram_key(history: &[i32], eos: i32) -> [i32; 3] {
    let len = history.len();
    let tok_t = if len >= 1 { history[len - 1] } else { eos };
    let raw_prev1 = if len >= 2 { history[len - 2] } else { eos };
    let raw_prev2 = if len >= 3 { history[len - 3] } else { eos };
    let prev1 = raw_prev1;
    let prev2 = if raw_prev1 == eos || raw_prev2 == eos { eos } else { raw_prev2 };
    [prev2, prev1, tok_t]
}

/// Mock speculative GPU: forwards to [`Wave2cBackend`] and accepts a per-job cycle of
/// `1..=8` tokens per spec step.
pub(in crate::gpu_engine) struct Wave1b2aSpecBackend {
    pub(in crate::gpu_engine) inner: Wave2cBackend,
    pub(in crate::gpu_engine) accept: HashMap<u64, Vec<usize>>,
    pub(in crate::gpu_engine) spec_ticks: Vec<Vec<(usize, usize, usize)>>,
    pub(in crate::gpu_engine) last: HashMap<usize, (usize, usize)>,
    pub(in crate::gpu_engine) steps: HashMap<u64, usize>,
}

impl ConcurrentSlotBackend for Wave1b2aSpecBackend {
    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }
    fn serve_single(&mut self, job: ConcurrentJob) {
        self.inner.serve_single(job);
    }
    fn prefill_slot(
        &mut self,
        slot: usize,
        page_table: &[u32],
        shared_prefix_rows: usize,
        job: &mut ConcurrentJob,
    ) -> anyhow::Result<SlotPrefillOutcome> {
        self.last.remove(&slot);
        self.inner.prefill_slot(slot, page_table, shared_prefix_rows, job)
    }
    fn decode_step(&mut self, _rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
        panic!("spec backend must only see spec steps");
    }
    fn spec_lookahead(&self) -> usize {
        DFLASH2_BLOCK_SIZE
    }
    fn decode_spec_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<Vec<i32>>> {
        let mut out = Vec::new();
        let mut tick = Vec::new();
        for r in rows {
            let (job, prompt_len) = self.inner.slot_job[&r.slot];
            assert_eq!(r.kv_len, prompt_len + r.generated.len(), "seq_len tracks accepted");
            assert_eq!(r.rope_pos as usize, r.kv_len - 1);
            assert_eq!(r.history.last(), Some(&r.token));
            assert!(
                r.page_table.len() * 16 >= r.kv_len + DFLASH2_BLOCK_SIZE,
                "K = 8 rows pre-reserved: {} pages for kv_len {}",
                r.page_table.len(),
                r.kv_len
            );
            if let Some(&(prev_kv, prev_n)) = self.last.get(&r.slot) {
                assert_eq!(r.kv_len, prev_kv + prev_n, "advance by exact accepted count");
            }
            let step = self.steps.entry(job).or_default();
            let cycle = &self.accept[&job];
            let n = cycle[*step % cycle.len()];
            *step += 1;
            assert!((1..=8).contains(&n));
            let toks: Vec<i32> = (0..n)
                .map(|i| self.inner.token(job, r.generated.len() + i))
                .collect();
            self.last.insert(r.slot, (r.kv_len, n));
            tick.push((r.slot, r.kv_len, n));
            out.push(toks);
        }
        self.spec_ticks.push(tick);
        Ok(out)
    }
    fn token_text(&mut self, slot: usize, token: i32) -> String {
        self.inner.token_text(slot, token)
    }
    fn release_slot(&mut self, slot: usize) {
        self.last.remove(&slot);
        self.inner.release_slot(slot);
    }
    fn think_ids(&self) -> (Option<i32>, Option<i32>) {
        self.inner.think_ids()
    }
    fn record_turn_trace(&mut self, trace: Arc<crate::telemetry::TurnTrace>, zdr: bool) {
        self.inner.record_turn_trace(trace, zdr);
    }
}

// ========================================================================================
// Wave 1B-2b: concurrent speculative round admission, SSM bank selection, ingest compaction.
// ========================================================================================

pub(in crate::gpu_engine) fn wave1b2b_row(
    slot: usize,
    kv_len: usize,
    sampling: &SamplingParams,
) -> ConcurrentSpecRowView<'_> {
    ConcurrentSpecRowView {
        slot,
        kv_len,
        reserved_kv_rows: kv_len - 1 + CONCURRENT_SPEC_K,
        // A ring that ends at the fed token's position `kv_len - 1`, from position 0.
        coverage: Dflash2Coverage { from: 0, end: kv_len - 1 },
        sampling,
    }
}

// ========================================================================================
// Wave 3C: V26 / V27 dispatch, adaptive K = 8 / 12, 32 GB budget, CoW L1 prefix pages and
// interleaved chunked admission.
// ========================================================================================

/// `(name, parameter count)` of every `extern "C" __global__` kernel in a `.cuh` source, in
/// file order (line comments stripped, parameters counted by top-level commas).
pub(in crate::gpu_engine) fn wave3c_cuh_kernel_arg_counts(src: &str) -> Vec<(String, usize)> {
    let code: String = src
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    code.match_indices("extern \"C\" __global__")
        .map(|(i, _)| {
            let rest = &code[i..];
            let void = rest.find(" void ").expect("kernel returns void") + " void ".len();
            let open = void + rest[void..].find('(').expect("parameter list");
            let name = rest[void..open].trim().to_string();
            let close = open + rest[open..].find(')').expect("closing paren");
            let params = rest[open + 1..close].trim();
            let count = if params.is_empty() { 0 } else { params.split(',').count() };
            (name, count)
        })
        .collect()
}

/// Kernel names `Kernels::load` passes to `get(..)` / `opt(..)`, string literals and
/// `&str` constants resolved, plus the V25 / V26 / V27 / V28 ABI tables.
pub(in crate::gpu_engine) fn engine_loaded_kernel_names() -> Vec<String> {
    let src = GPU_ENGINE_PROD_SRC;
    let start = src
        .find("fn load(backend: &CudaBackend, cubin_path: &Path)")
        .expect("Kernels::load");
    let body = &src[start..];
    let body = &body[..body.find("\n            })\n").expect("Kernels::load body end")];
    let const_value = |ident: &str| -> String {
        let decl = format!("const {ident}: &str = \"");
        let at = src.find(&decl).unwrap_or_else(|| panic!("no &str const {ident}")) + decl.len();
        src[at..at + src[at..].find('"').expect("closing quote")].to_string()
    };
    let mut names = Vec::new();
    for opener in ["get(", "opt("] {
        let mut rest = body;
        while let Some(i) = rest.find(opener) {
            let arg = rest[i + opener.len()..].trim_start();
            rest = &rest[i + opener.len()..];
            if let Some(lit) = arg.strip_prefix('"') {
                names.push(lit[..lit.find('"').expect("closing quote")].to_string());
            } else {
                let ident: String =
                    arg.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
                if ident.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                    names.push(const_value(&ident));
                }
            }
        }
    }
    names.extend(V25_KERNEL_ABI.iter().map(|(n, _)| n.to_string()));
    names.extend(V26_KERNEL_ABI.iter().map(|(n, _)| n.to_string()));
    names.extend(V27_KERNEL_ABI.iter().map(|(n, _)| n.to_string()));
    names.extend(V28_KERNEL_ABI.iter().map(|(n, _)| n.to_string()));
    names.extend(V34_KERNEL_ABI.iter().map(|(n, _)| n.to_string()));
    names.sort();
    names.dedup();
    names
}

/// Output distribution of one speculative-sampling step with draft distribution `q` over the
/// target distribution `p` for a draft token `d` drawn from `q` (accept `d` with
/// `min(1, p(d) / q(d))`, else sample the normalised residual `(p - q)_+`).
pub(in crate::gpu_engine) fn wave3c_spec_step_output(p: &[f64], q: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; p.len()];
    for (d, &qd) in q.iter().enumerate() {
        if qd == 0.0 {
            continue;
        }
        let accept = (p[d] / qd).min(1.0);
        out[d] += qd * accept;
        let residual: Vec<f64> = p.iter().zip(q).map(|(pi, qi)| (pi - qi).max(0.0)).collect();
        let z: f64 = residual.iter().sum();
        if z > 0.0 {
            for (o, r) in out.iter_mut().zip(&residual) {
                *o += qd * (1.0 - accept) * r / z;
            }
        }
    }
    out
}

/// CPU model of `gpu_topk_softmax_filter_reduce` under [`concurrent_topk_reduce_sampling`]
/// for row `row`: cursor merge of `num_partials` sorted 32-entry lists, best value first and
/// the lower id on ties, ids `< 0` skipped, then a `T = 1` softmax, written in the readback
/// layout.
pub(in crate::gpu_engine) fn reference_topk_reduce(rb: &mut [u8], row: usize, vals: &[f32], ids: &[i32], num_partials: usize) {
    const K: usize = 32;
    let mut cur = vec![0usize; num_partials];
    let mut top: Vec<(i32, f32)> = Vec::new();
    for _ in 0..K {
        let mut best: Option<(usize, f32, i32)> = None;
        for (p, &c) in cur.iter().enumerate() {
            if c >= K || ids[p * K + c] < 0 {
                continue;
            }
            let (v, id) = (vals[p * K + c], ids[p * K + c]);
            if best.is_none_or(|(_, bv, bi)| v > bv || (v == bv && id < bi)) {
                best = Some((p, v, id));
            }
        }
        let Some((p, v, id)) = best else { break };
        cur[p] += 1;
        top.push((id, v));
    }
    let vmax = top[0].1;
    let e: Vec<f32> = top.iter().map(|t| (t.1 - vmax).exp()).collect();
    let sum: f32 = e.iter().sum();
    let [(ids_off, _), (probs_off, _), (lens_off, _)] = concurrent_topk_readback_spans(0);
    for j in 0..K {
        let (id, pr) = top.get(j).map_or((-1, 0.0), |t| (t.0, e[j] / sum));
        rb[ids_off + (row * K + j) * 4..][..4].copy_from_slice(&id.to_le_bytes());
        rb[probs_off + (row * K + j) * 4..][..4].copy_from_slice(&pr.to_le_bytes());
    }
    rb[lens_off + row * 4..][..4].copy_from_slice(&(top.len() as i32).to_le_bytes());
}

pub(in crate::gpu_engine) fn agent4a3_snapshot_header(weights_fingerprint: u64) -> qwen4_cache::StateSnapshotHeader {
    use qwen4_cache::SectionSpan;
    qwen4_cache::StateSnapshotHeader {
        version: 1,
        tool_id: "planner".to_string(),
        release: "2.0.0".to_string(),
        prompt_hash_fnv1a64: 0x1234,
        weights_fingerprint,
        prompt_token_len: 4,
        next_rope_pos: 4,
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
        qsa_valid_len: 0,
    }
}

pub(in crate::gpu_engine) fn e3_matcher(tokens: &[i32]) -> crate::tool_routing::SuffixDraftMatcher {
    let mut m = crate::tool_routing::SuffixDraftMatcher::with_capacity(64);
    m.push_slice(tokens);
    m
}

/// Token stream of a chat prompt as the live `chatcmpl-1` repro rendered it: every turn is
/// `<|im_start|>role\n ... <|im_end|>\n`, a historical assistant turn has no think block,
/// and the generation cue is `<|im_start|>assistant\n<think>` (plus `\n\n</think>\n`
/// when effort is off).
pub(in crate::gpu_engine) fn w6e_chat(effort_off: bool, turns: &[(&str, &[i32])]) -> Vec<i32> {
    use crate::qwen4_tokenizer::{IM_END_ID, IM_START_ID};
    const NL: i32 = 198;
    const THINK_OPEN: i32 = 248_068;
    const THINK_CLOSE: i32 = 248_069;
    let role = |r: &str| match r {
        "system" => 8_948,
        "user" => 872,
        _ => 77_091,
    };
    let effort_tok = if effort_off { 1_001 } else { 1_002 };
    let mut out = vec![IM_START_ID, role("system"), NL, 3_000, 3_001, effort_tok];
    out.extend((0..40).map(|i| 4_000 + i));
    out.extend([IM_END_ID, NL]);
    for (r, body) in turns {
        out.extend([IM_START_ID, role(r), NL]);
        out.extend_from_slice(body);
        out.extend([IM_END_ID, NL]);
    }
    out.extend([IM_START_ID, role("assistant"), NL, THINK_OPEN]);
    if effort_off {
        out.extend([271, THINK_CLOSE, NL]);
    }
    out
}

/// Exact probability that one speculative row emits `tok` when the drafter samples from
/// `q`, the target is `p`, and the row's proposal is DFlash2's `q` (rows `< dirac_from`) or a
/// Dirac point mass at the staged draft (rows `>= dirac_from`), enumerated over every
/// DFlash2 sample (accept `min(1, p / q_row)`, else resample `norm(max(0, p - q_row))`).
pub(in crate::gpu_engine) fn w6e_emit_prob(p: &[f64], q: &[f64], grammar_tok: i32, tok: usize) -> f64 {
    let burst = HybridBurst { tokens: vec![grammar_tok], grammar: 1 };
    let mut total = 0.0;
    for (x, &qx) in q.iter().enumerate() {
        let plan = hybrid_slot_drafts(Some(&[x as i32]), &burst, 1, |_| (Vec::new(), 0));
        let d = plan.drafts[0] as usize;
        let q_row: Vec<f64> = if plan.dirac_from == 0 {
            (0..p.len()).map(|v| if v == d { 1.0 } else { 0.0 }).collect()
        } else {
            q.to_vec()
        };
        let accept = (p[d] / q_row[d]).min(1.0);
        let resid: Vec<f64> = p.iter().zip(&q_row).map(|(a, b)| (a - b).max(0.0)).collect();
        let z: f64 = resid.iter().sum();
        let reject_to_tok = if z > 0.0 { resid[tok] / z } else { 0.0 };
        total += qx * ((if d == tok { accept } else { 0.0 }) + (1.0 - accept) * reject_to_tok);
    }
    total
}

/// Mock single-stream path that decodes 2 tokens per round and polls the yield gate at every
/// round boundary, then concurrent slots on [`Wave2cBackend`].
pub(in crate::gpu_engine) struct E3PreemptBackend {
    pub(in crate::gpu_engine) inner: Wave2cBackend,
    pub(in crate::gpu_engine) tokens_per_round: usize,
    pub(in crate::gpu_engine) yields: Vec<(u64, usize)>,
    pub(in crate::gpu_engine) gate_calls: usize,
    pub(in crate::gpu_engine) scrubs: Vec<(usize, Vec<u32>, bool)>,
    /// Simulates a failed state handoff into the reserved slot.
    pub(in crate::gpu_engine) fail_handoff: bool,
    /// Scrubs of the global single-stream copy.
    pub(in crate::gpu_engine) global_scrubs: usize,
}

impl ConcurrentSlotBackend for E3PreemptBackend {
    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }
    fn serve_single(&mut self, job: ConcurrentJob) {
        self.inner.serve_single(job);
    }
    fn serve_single_preemptible(
        &mut self,
        mut job: ConcurrentJob,
        yield_gate: &mut dyn FnMut(usize) -> Option<SingleYieldSlot>,
    ) -> SingleServeOutcome {
        let prompt_len = job.input.prompt_tokens.len();
        let mut generated: Vec<i32> = Vec::new();
        while generated.len() < job.input.max_tokens {
            if !generated.is_empty()
                && let Some(res) = yield_gate(generated.len())
            {
                self.yields.push((job.job_id, generated.len()));
                assert_eq!(res.page_table.len(), (prompt_len + generated.len()).div_ceil(16));
                self.inner.slot_job.insert(res.slot, (job.job_id, prompt_len));
                if self.fail_handoff {
                    (job.on_done)(Err(anyhow::anyhow!("injected handoff failure")));
                    return SingleServeOutcome::YieldFailed { slot: res.slot };
                }
                let summary = GenerateSummary {
                    prompt_tokens: prompt_len,
                    finish_reason: "length",
                    ..GenerateSummary::default()
                };
                let rope_pos = (prompt_len + generated.len() - 1) as i32;
                let ls = Box::new(LiveConcurrentSlot::resumed(job, generated, rope_pos, summary, (None, None)));
                return SingleServeOutcome::Yielded { slot: res.slot, ls };
            }
            self.gate_calls += 1;
            for _ in 0..self.tokens_per_round {
                if generated.len() == job.input.max_tokens {
                    break;
                }
                let tok = self.inner.token(job.job_id, generated.len());
                generated.push(tok);
                let _ = (job.on_token)(tok, &format!("<{tok}>"));
            }
        }
        let summary = GenerateSummary {
            prompt_tokens: prompt_len,
            completion_tokens: generated.len(),
            finish_reason: "length",
            ..GenerateSummary::default()
        };
        (job.on_done)(Ok(summary));
        SingleServeOutcome::Finished
    }
    fn prefill_slot(
        &mut self,
        slot: usize,
        page_table: &[u32],
        shared_prefix_rows: usize,
        job: &mut ConcurrentJob,
    ) -> anyhow::Result<SlotPrefillOutcome> {
        self.inner.prefill_slot(slot, page_table, shared_prefix_rows, job)
    }
    fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
        self.inner.decode_step(rows)
    }
    fn token_text(&mut self, slot: usize, token: i32) -> String {
        self.inner.token_text(slot, token)
    }
    fn release_slot(&mut self, slot: usize) {
        self.inner.release_slot(slot);
    }
    fn scrub_released_slot(&mut self, slot: usize, private_pages: &[u32], zdr: bool) {
        assert!(self.inner.slot_job.contains_key(&slot), "scrub runs before the release");
        self.scrubs.push((slot, private_pages.to_vec(), zdr));
    }
    fn scrub_single_stream(&mut self) {
        self.global_scrubs += 1;
    }
    fn think_ids(&self) -> (Option<i32>, Option<i32>) {
        self.inner.think_ids()
    }
    fn record_turn_trace(&mut self, trace: Arc<crate::telemetry::TurnTrace>, zdr: bool) {
        self.inner.record_turn_trace(trace, zdr);
    }
}

pub(in crate::gpu_engine) fn e3_backend() -> E3PreemptBackend {
    E3PreemptBackend {
        inner: Wave2cBackend::new(),
        tokens_per_round: 2,
        yields: Vec::new(),
        gate_calls: 0,
        scrubs: Vec::new(),
        fail_handoff: false,
        global_scrubs: 0,
    }
}

/// How the fake promotes a lone straggler onto the global single-stream buffers.
#[derive(Clone, Copy)]
pub(in crate::gpu_engine) enum T3aPromo {
    Finish,
    PreemptAfter(usize),
    FailCopy,
}

/// Fake backend that tracks which request's state the global single-stream buffers hold,
/// separately from slot scrubs. A protected copy (ZDR, or any request under the scrub-all
/// setting) that is still there when another request writes the buffers, or at the end, is
/// a leak.
pub(in crate::gpu_engine) struct T3aScrubBackend {
    pub(in crate::gpu_engine) inner: Wave2cBackend,
    pub(in crate::gpu_engine) scrub_all: bool,
    pub(in crate::gpu_engine) fail_prefill: bool,
    pub(in crate::gpu_engine) fail_chunk: bool,
    pub(in crate::gpu_engine) chunked: bool,
    pub(in crate::gpu_engine) promo: Option<T3aPromo>,
    pub(in crate::gpu_engine) promotions: usize,
    pub(in crate::gpu_engine) preemptions: usize,
    /// `(job, protected)` whose state the global buffers hold.
    pub(in crate::gpu_engine) global: Option<(u64, bool)>,
    pub(in crate::gpu_engine) slot_scrubs: Vec<(usize, Vec<u32>, bool)>,
    pub(in crate::gpu_engine) global_scrubs: Vec<u64>,
}

impl T3aScrubBackend {
    pub(in crate::gpu_engine) fn new() -> Self {
        Self {
            inner: Wave2cBackend::new(),
            scrub_all: false,
            fail_prefill: false,
            fail_chunk: false,
            chunked: false,
            promo: None,
            promotions: 0,
            preemptions: 0,
            global: None,
            slot_scrubs: Vec::new(),
            global_scrubs: Vec::new(),
        }
    }

    pub(in crate::gpu_engine) fn write_global(&mut self, job: u64, zdr: bool) {
        if let Some((held, true)) = self.global {
            assert_eq!(held, job, "job {held}'s protected state was still in the global copy when job {job} overwrote it");
        }
        self.global = Some((job, zdr || self.scrub_all));
    }

    pub(in crate::gpu_engine) fn assert_no_protected_global(&self) {
        assert!(
            !matches!(self.global, Some((_, true))),
            "protected state left in the global copy: {:?}",
            self.global
        );
    }
}

pub(in crate::gpu_engine) fn t3a_job_zdr(job: &ConcurrentJob) -> bool {
    job.ext.contract.as_ref().is_some_and(|c| c.zdr)
}

impl ConcurrentSlotBackend for T3aScrubBackend {
    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }
    fn serve_single(&mut self, job: ConcurrentJob) {
        self.inner.serve_single(job);
    }
    fn prefill_slot(
        &mut self,
        slot: usize,
        page_table: &[u32],
        shared_prefix_rows: usize,
        job: &mut ConcurrentJob,
    ) -> anyhow::Result<SlotPrefillOutcome> {
        self.write_global(job.job_id, t3a_job_zdr(job));
        if self.fail_prefill {
            // The copy into the slot failed part way: the slot holds some of the prompt.
            self.inner.slot_job.insert(slot, (job.job_id, job.input.prompt_tokens.len()));
            anyhow::bail!("injected prefill-copy error");
        }
        self.inner.prefill_slot(slot, page_table, shared_prefix_rows, job)
    }
    fn supports_chunked_bg_prefill(&self, _job: &ConcurrentJob) -> bool {
        self.chunked
    }
    fn step_bg_prefill_chunk(
        &mut self,
        slot: usize,
        page_table: &[u32],
        shared_prefix_rows: usize,
        job: &mut ConcurrentJob,
        cursor: usize,
        chunk_limit: usize,
    ) -> anyhow::Result<BgPrefillStep> {
        self.write_global(job.job_id, t3a_job_zdr(job));
        let len = job.input.prompt_tokens.len();
        let end = (cursor + chunk_limit).min(len);
        if self.fail_chunk && cursor > 0 {
            self.inner.slot_job.insert(slot, (job.job_id, len));
            anyhow::bail!("injected chunk error");
        }
        if end < len {
            return Ok(BgPrefillStep::InProgress { next_cursor: end });
        }
        self.inner
            .prefill_slot(slot, page_table, shared_prefix_rows, job)
            .map(|out| BgPrefillStep::Finished(Box::new(out)))
    }
    fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
        self.inner.decode_step(rows)
    }
    fn token_text(&mut self, slot: usize, token: i32) -> String {
        self.inner.token_text(slot, token)
    }
    fn release_slot(&mut self, slot: usize) {
        self.inner.release_slot(slot);
    }
    fn scrub_released_slot(&mut self, slot: usize, private_pages: &[u32], zdr: bool) {
        assert!(self.inner.slot_job.contains_key(&slot), "scrub runs before the release");
        self.slot_scrubs.push((slot, private_pages.to_vec(), zdr));
    }
    fn scrub_vram_on_release(&self) -> bool {
        self.scrub_all
    }
    fn scrub_single_stream(&mut self) {
        let held = self.global.take().expect("a global scrub with nothing in the global copy");
        self.global_scrubs.push(held.0);
    }
    fn think_ids(&self) -> (Option<i32>, Option<i32>) {
        self.inner.think_ids()
    }
    fn record_turn_trace(&mut self, trace: Arc<crate::telemetry::TurnTrace>, zdr: bool) {
        self.inner.record_turn_trace(trace, zdr);
    }
    fn try_promote_lone_slot(
        &mut self,
        slot: usize,
        sched: &mut ConcurrentScheduler,
        mut ls: LiveConcurrentSlot,
        poll_new_jobs: &mut dyn FnMut() -> Option<ConcurrentJob>,
    ) -> LoneSlotPromotion {
        let Some(promo) = self.promo else {
            return LoneSlotPromotion::Skipped(ls);
        };
        self.promotions += 1;
        self.write_global(ls.job.job_id, ls.zdr());
        if let T3aPromo::FailCopy = promo {
            return LoneSlotPromotion::Failed {
                ls,
                err: "injected copy failure".into(),
            };
        }
        let mut emitted = 0usize;
        loop {
            if let T3aPromo::PreemptAfter(n) = promo
                && emitted == n
                && let Some(arriving) = poll_new_jobs()
            {
                self.preemptions += 1;
                return LoneSlotPromotion::Preempted {
                    ls,
                    arriving: Box::new(arriving),
                };
            }
            let tok = ls.next_token + 1;
            ls.rope_pos += 1;
            emitted += 1;
            if let Some(reason) = accept_concurrent_token(&mut self.inner, sched, slot, &mut ls, tok) {
                return LoneSlotPromotion::Finished { ls, reason };
            }
        }
    }
}

pub(in crate::gpu_engine) fn t3a_count(scrubs: &[u64], job: u64) -> usize {
    scrubs.iter().filter(|j| **j == job).count()
}

// ---------------------------------------------------------------------------------------
// Track G: blind two-factor encrypted L2 + run deletion
// ---------------------------------------------------------------------------------------

pub(in crate::gpu_engine) const TRACK_G_T0: u64 = 1_800_000_000;

pub(in crate::gpu_engine) fn track_g_key(byte: u8) -> crate::tool_routing::BlindCacheKey {
    use base64::Engine as _;
    let raw = base64::engine::general_purpose::STANDARD.encode([byte; 32]);
    crate::tool_routing::BlindCacheKey::parse(&raw).expect("canonical key")
}

pub(in crate::gpu_engine) fn track_g_state(tokens: &[i32]) -> qwen4_cache::FrozenToolState {
    let full_k = vec![0x5au8; 320];
    let full_v = vec![0xa5u8; 320];
    let ssm = vec![0x42u8; 256];
    let conv = vec![0x24u8; 64];
    qwen4_cache::FrozenToolState::build(qwen4_cache::FrozenToolStateInput {
        tool_id: SESSION_SNAPSHOT_TOOL_ID.to_string(),
        release: "run-1".to_string(),
        prompt_tokens: tokens,
        next_rope_pos: tokens.len() as i32,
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
    .expect("build")
}

pub(in crate::gpu_engine) fn track_g_prefix<'a>(
    tokens: &'a [i32],
    image_hashes: &'a [(usize, [u8; 32])],
) -> BlindPrefix<'a> {
    BlindPrefix {
        tokens,
        image_hashes,
        mrope_positions: &[],
    }
}

/// Sentinel byte that fills fake transfer buffers, so any byte a wipe misses is visible.
pub(in crate::gpu_engine) const T3A_SENTINEL: u8 = 0xc3;

/// A fake transfer buffer that records, as it is freed, whether every byte was zero. It lets a
/// test prove a wipe happened before the free without ever reading freed memory.
pub(in crate::gpu_engine) struct T3aDropProbe {
    pub(in crate::gpu_engine) bytes: Vec<u8>,
    pub(in crate::gpu_engine) zero_at_free: Arc<Mutex<Option<bool>>>,
}

impl AsRef<[u8]> for T3aDropProbe {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl AsMut<[u8]> for T3aDropProbe {
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

impl Drop for T3aDropProbe {
    fn drop(&mut self) {
        *self.zero_at_free.lock().unwrap() = Some(self.bytes.iter().all(|b| *b == 0));
    }
}

/// A blind save job whose capture buffer is a reused pool buffer `extra` bytes larger than the
/// capture, with the capture prefix holding real state and the tail holding sentinel bytes left
/// by an earlier, larger capture.
pub(in crate::gpu_engine) fn t3a_blind_job(tokens: &[i32], extra: usize, sanitize: bool) -> SessionSaveJob<SanitizingCaptureBuf<Vec<u8>>> {
    let raw = wave4b_raw_state(tokens);
    let mut buf = raw.buf;
    buf.resize(raw.spans.total + extra, T3A_SENTINEL);
    SessionSaveJob {
        raw: RawCapturedSessionState {
            buf: SanitizingCaptureBuf::new(buf, sanitize),
            spans: raw.spans,
            tool_id: raw.tool_id,
            release: raw.release,
            prompt_tokens: raw.prompt_tokens,
            next_rope_pos: raw.next_rope_pos,
            kv_dtype: raw.kv_dtype,
            num_full_layers: raw.num_full_layers,
            num_linear_layers: raw.num_linear_layers,
            weights_fingerprint: raw.weights_fingerprint,
        },
        contract: wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600),
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    }
}

// ---------------------------------------------------------------------------------------
// Area 3: deletion fence, verified final-turn close, metadata-only checkpoint depth
// ---------------------------------------------------------------------------------------

pub(in crate::gpu_engine) fn a3_live_ticket(
    fence: &qwen4_cache::RunDeletionFence,
    tenant: &str,
    run: &str,
) -> qwen4_cache::RunGeneration {
    match fence.admit(tenant, run, std::time::Instant::now()) {
        qwen4_cache::RunAdmission::Live(generation) => generation,
        qwen4_cache::RunAdmission::Deleted => panic!("run {tenant}/{run} is tombstoned"),
    }
}

pub(in crate::gpu_engine) fn w7e_contract(zdr: bool, cache_ttl_secs: u64) -> crate::tool_routing::RequestContract {
    crate::tool_routing::RequestContract {
        tool: crate::tool_routing::ToolId::new("chat-assistant"),
        release: "r1".into(),
        run_id: None,
        tenant_id: None,
        priority: crate::tool_routing::RequestPriority::Interactive,
        zdr,
        cache_ttl_secs,
        schema_hints: None,
        run_generation: Default::default(),
    }
}

/// A Wave 2C job with `prompt` and a non-ZDR (or ZDR) contract that allows cache writes.
pub(in crate::gpu_engine) fn w7e_job(id: u64, prompt: Vec<i32>, max_tokens: usize, zdr: bool, log: &Wave2cLogRef) -> ConcurrentJob {
    let mut job = wave2c_job(id, prompt.len(), max_tokens, Some(crate::tool_routing::RequestPriority::Interactive), None, log);
    let positions: Vec<i32> = (0..prompt.len() as i32).collect();
    job.input.pos_t = positions.clone();
    job.input.pos_h = positions.clone();
    job.input.pos_w = positions;
    job.input.prompt_tokens = prompt;
    job.ext.contract = Some(w7e_contract(zdr, 3600));
    job
}

pub(in crate::gpu_engine) fn w7e_system_prompt(user_turn: i32) -> Vec<i32> {
    use crate::qwen4_tokenizer::{IM_END_ID, IM_START_ID};
    let mut p = vec![IM_START_ID, 9_001];
    p.extend((0..600).map(|i| 1000 + i));
    p.push(IM_END_ID);
    p.extend((0..100).map(|i| user_turn * 1000 + i));
    p
}

/// Mock GPU serving both speculative (`spec_n` tokens per row) and plain steps, with a fake
/// millisecond clock and an event log shared with the job poller.
pub(in crate::gpu_engine) struct W7MixedBackend {
    pub(in crate::gpu_engine) inner: Wave2cBackend,
    pub(in crate::gpu_engine) spec_n: usize,
    pub(in crate::gpu_engine) spec_rows: Vec<Vec<usize>>,
    pub(in crate::gpu_engine) plain_rows: Vec<Vec<usize>>,
    pub(in crate::gpu_engine) think: (Option<i32>, Option<i32>),
    pub(in crate::gpu_engine) fed: Vec<(usize, i32)>,
    pub(in crate::gpu_engine) clock_ms: f64,
    pub(in crate::gpu_engine) prefill_ms: f64,
    pub(in crate::gpu_engine) decode_ms: f64,
    pub(in crate::gpu_engine) events: Arc<Mutex<Vec<String>>>,
}

impl W7MixedBackend {
    pub(in crate::gpu_engine) fn new(spec_n: usize) -> Self {
        let mut inner = Wave2cBackend::new();
        inner.allow_reserved_ahead = spec_n > 0;
        Self {
            inner,
            spec_n,
            spec_rows: Vec::new(),
            plain_rows: Vec::new(),
            think: (None, None),
            fed: Vec::new(),
            clock_ms: 0.0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            events: Arc::default(),
        }
    }
}

impl ConcurrentSlotBackend for W7MixedBackend {
    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }
    fn serve_single(&mut self, job: ConcurrentJob) {
        self.inner.serve_single(job);
    }
    fn prefill_slot(
        &mut self,
        slot: usize,
        page_table: &[u32],
        shared_prefix_rows: usize,
        job: &mut ConcurrentJob,
    ) -> anyhow::Result<SlotPrefillOutcome> {
        self.clock_ms += self.prefill_ms;
        self.events.lock().unwrap().push(format!("prefill {}", job.job_id));
        self.inner.prefill_slot(slot, page_table, shared_prefix_rows, job)
    }
    fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
        self.clock_ms += self.decode_ms;
        self.events.lock().unwrap().push("tick".into());
        self.plain_rows.push(rows.iter().map(|r| r.slot).collect());
        self.fed.extend(rows.iter().map(|r| (r.slot, r.token)));
        self.inner.decode_step(rows)
    }
    fn spec_lookahead(&self) -> usize {
        if self.spec_n > 0 { DFLASH2_BLOCK_SIZE } else { 0 }
    }
    fn decode_spec_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<Vec<i32>>> {
        self.clock_ms += self.decode_ms;
        self.events.lock().unwrap().push("tick".into());
        self.spec_rows.push(rows.iter().map(|r| r.slot).collect());
        let mut out = Vec::new();
        for r in rows {
            let (job, prompt_len) = self.inner.slot_job[&r.slot];
            assert_eq!(r.kv_len, prompt_len + r.generated.len());
            assert_eq!(r.history.last(), Some(&r.token));
            assert!(r.page_table.len() * 16 >= r.kv_len + DFLASH2_BLOCK_SIZE, "K rows reserved");
            self.fed.push((r.slot, r.token));
            out.push((0..self.spec_n).map(|i| self.inner.token(job, r.generated.len() + i)).collect());
        }
        Ok(out)
    }
    fn token_text(&mut self, slot: usize, token: i32) -> String {
        self.inner.token_text(slot, token)
    }
    fn release_slot(&mut self, slot: usize) {
        self.inner.release_slot(slot);
    }
    fn think_ids(&self) -> (Option<i32>, Option<i32>) {
        self.think
    }
    fn record_turn_trace(&mut self, trace: Arc<crate::telemetry::TurnTrace>, zdr: bool) {
        self.inner.record_turn_trace(trace, zdr);
    }
    fn now_ms(&mut self) -> f64 {
        self.clock_ms
    }
}

// ---------------------------------------------------------------------------------------
// Concurrent sampling applies history penalties before any vocabulary truncation.
// ---------------------------------------------------------------------------------------

pub(in crate::gpu_engine) fn penalty_test_row<'a>(slot: usize, generated: &'a [i32], sampling: &'a SamplingParams) -> DecodeRow<'a> {
    DecodeRow {
        slot,
        token: generated.last().copied().unwrap_or(0),
        rope_pos: 0,
        kv_len: 1,
        page_table: &[],
        history: generated,
        generated,
        sampling,
    }
}

/// Host half of one concurrent plain step with `TokenSampler::new(seed)` per row: the rows
/// [`concurrent_full_logits_rows`] selects sample from full logits, the rest from the merged
/// raw top-32 (one partial block holding the whole test vocabulary).
pub(in crate::gpu_engine) fn concurrent_step_tokens(rows: &[DecodeRow<'_>], logits: &[f32], seed: u64) -> Vec<i32> {
    let full = concurrent_full_logits_rows(rows);
    let ids: Vec<i32> = (0..logits.len() as i32).collect();
    rows.iter()
        .enumerate()
        .map(|(i, r)| {
            let mut sampler = TokenSampler::new(seed);
            if full.contains(&i) {
                let mut row_logits = logits.to_vec();
                sample_full_logits_row(&mut sampler, &mut row_logits, r.sampling, r.generated, None)
            } else {
                let cands = merge_lmhead_topk_partials(logits, &ids, 32);
                sample_from_topk_candidates(&mut sampler, &cands, r.sampling, r.generated)
            }
        })
        .collect()
}

// ========================================================================================
// Prompt admission against live decode: scripted unified-memory backend with a logical
// clock that advances `ms_per_tick` per decode step, recording every unit of GPU work.
// ========================================================================================

#[derive(Default)]
pub(in crate::gpu_engine) struct ReviewSlotBackend {
    /// `(job, kind, size)`: `"whole"` one-shot prefill of `size` prompt tokens, `"chunk"`
    /// chunked prefill of `size` tokens, `"decode"` (job `0`) a decode step over `size` rows.
    pub(in crate::gpu_engine) work: Vec<(u64, &'static str, usize)>,
    pub(in crate::gpu_engine) ticks: std::rc::Rc<std::cell::Cell<usize>>,
    pub(in crate::gpu_engine) ms_per_tick: f64,
}

impl ConcurrentSlotBackend for ReviewSlotBackend {
    fn max_seq_len(&self) -> usize {
        8192
    }
    fn now_ms(&mut self) -> f64 {
        self.ticks.get() as f64 * self.ms_per_tick
    }
    fn serve_single(&mut self, job: ConcurrentJob) {
        self.work.push((job.job_id, "single", 0));
        (job.on_done)(Ok(GenerateSummary::default()));
    }
    /// Decodes one `"solo"` token per round and hands the live state to the reserved slot as
    /// soon as the yield gate offers one.
    fn serve_single_preemptible(
        &mut self,
        mut job: ConcurrentJob,
        yield_gate: &mut dyn FnMut(usize) -> Option<SingleYieldSlot>,
    ) -> SingleServeOutcome {
        let prompt_len = job.input.prompt_tokens.len();
        let mut generated = Vec::new();
        while generated.len() < job.input.max_tokens {
            if !generated.is_empty()
                && let Some(res) = yield_gate(generated.len())
            {
                let rope_pos = (prompt_len + generated.len() - 1) as i32;
                let summary = GenerateSummary::default();
                let ls = LiveConcurrentSlot::resumed(job, generated, rope_pos, summary, (None, None));
                return SingleServeOutcome::Yielded { slot: res.slot, ls: Box::new(ls) };
            }
            self.work.push((job.job_id, "solo", 1));
            generated.push(78);
            let _ = (job.on_token)(78, "x");
        }
        (job.on_done)(Ok(GenerateSummary::default()));
        SingleServeOutcome::Finished
    }
    fn supports_chunked_bg_prefill(&self, _: &ConcurrentJob) -> bool {
        true
    }
    fn chunk_interactive_prompts(&self) -> bool {
        true
    }
    fn active_prefill_chunk(&self, decoding: usize, base: usize) -> usize {
        resolve_active_prefill_chunk(decoding, base, true, None)
    }
    fn chunked_prefill_cadence(&self, decoding: usize, pending: usize, base: usize, age: f64) -> (usize, usize) {
        resolve_chunked_prefill_cadence(decoding, pending, base, true, age, None)
    }
    fn max_new_admits_per_tick(&self, decoding: usize) -> usize {
        resolve_max_new_admits_per_tick(decoding, true)
    }
    fn prefill_slot(
        &mut self,
        _: usize,
        _: &[u32],
        _: usize,
        job: &mut ConcurrentJob,
    ) -> anyhow::Result<SlotPrefillOutcome> {
        self.work.push((job.job_id, "whole", job.input.prompt_tokens.len()));
        Ok(SlotPrefillOutcome {
            tok0: Some(77),
            rope_pos: job.input.prompt_tokens.len() as i32,
            summary: GenerateSummary::default(),
        })
    }
    fn step_bg_prefill_chunk(
        &mut self,
        _: usize,
        _: &[u32],
        _: usize,
        job: &mut ConcurrentJob,
        cursor: usize,
        limit: usize,
    ) -> anyhow::Result<BgPrefillStep> {
        let end = (cursor + limit).min(job.input.prompt_tokens.len());
        self.work.push((job.job_id, "chunk", end - cursor));
        if end < job.input.prompt_tokens.len() {
            Ok(BgPrefillStep::InProgress { next_cursor: end })
        } else {
            Ok(BgPrefillStep::Finished(Box::new(SlotPrefillOutcome {
                tok0: Some(77),
                rope_pos: end as i32,
                summary: GenerateSummary::default(),
            })))
        }
    }
    fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
        self.ticks.set(self.ticks.get() + 1);
        self.work.push((0, "decode", rows.len()));
        Ok(vec![78; rows.len()])
    }
    fn token_text(&mut self, _: usize, _: i32) -> String {
        "x".into()
    }
    fn release_slot(&mut self, _: usize) {}
    fn think_ids(&self) -> (Option<i32>, Option<i32>) {
        (None, None)
    }
    fn record_turn_trace(&mut self, _: Arc<crate::telemetry::TurnTrace>, _: bool) {}
}

pub(in crate::gpu_engine) fn a3_auto_hint(tenant: Option<&str>, run: Option<&str>, prefix: &[i32], ttl_secs: u64) -> AutoPrefixHint {
    AutoPrefixHint {
        key: auto_system_prefix_key(tenant, prefix),
        tokens: prefix.len(),
        tenant: tenant.map(str::to_string),
        run_id: run.map(str::to_string),
        prefix: prefix.into(),
        ttl: std::time::Duration::from_secs(ttl_secs),
        run_generation: qwen4_cache::RunGeneration::default(),
        allow_pin: ttl_secs > 0,
    }
}

pub(in crate::gpu_engine) fn a3_ext(contract: Option<crate::tool_routing::RequestContract>) -> GenerateRequestExt {
    GenerateRequestExt { contract, ..Default::default() }
}
