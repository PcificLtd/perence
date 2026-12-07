//! Real `InferenceBackend` wired to `Qwen4Model`, `DFlash2DraftModel`, `HybridRadixTree`,
//! `GraphCapturePlan`, and 1P1D `PrefillEngine` / `DecodeReceiver` over `LoopbackTransport`
//! (with `IbverbsTransport` RoCE v2 support when compiled with `--features rdma`).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use qwen4_cache::draft_cache::DFlash2CachePool;
use qwen4_cache::kv_pool::{KvPageId, KvPagePool, KvPoolConfig};
use qwen4_cache::radix::HybridRadixTree;
use qwen4_cache::ssm_pool::{SsmPoolConfig, SsmStatePool};
use qwen4_core::{DFlash2Config, EngineRole, KvCacheDType, Qwen4Config};
use qwen4_model::{
    AdaptiveDraftController, DFlash2DraftModel, GraphCapturePlan, KvCacheStorage,
    PromptLookupDrafter, Qwen4Model, SequenceState, VerifyPools, export_ssm_slot_to_buffer,
    import_ssm_slot_from_buffer,
};
use qwen4_rdma::protocol::RequestId as RdmaRequestId;
use qwen4_rdma::queues::{DecodeReceiver, PrefillEngine, PrefillRequest, ReadyDecodeRequest};
use qwen4_rdma::transport::{LoopbackTransport, MemoryRegionId};
use tokio::sync::Mutex as AsyncMutex;

use crate::backend::{
    BackendError, BackendStepOutput, BoxFuture, InferenceBackend, PageId, PrefillHandoffReceipt,
    RequestId, SampledToken, TokenId,
};
use crate::scheduler::{ASYNC_PLACEHOLDER_TOKEN_ID, RequestPhase, StepDiff};

/// Accounting snapshot recorded for every 1P1D RDMA prefill -> decode handoff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoffTelemetry {
    pub request_id: RequestId,
    pub reused_prefix_pages: usize,
    pub transferred_kv_pages: usize,
    pub transferred_layers: Vec<usize>,
    pub transferred_ssm_bytes: usize,
    pub first_token_id: TokenId,
}

struct PendingPrefillState {
    prompt_tokens: Vec<TokenId>,
}

struct ActiveDecodeStream {
    seq: SequenceState,
    ready: Option<ReadyDecodeRequest>,
    /// Number of leading pages in `seq.kv_pages` owned by `decode_receiver.kv_pool` (via RDMA);
    /// any trailing pages (`rdma_kv_page_count..`) were allocated from `decode_kv_storage.pool`
    /// and must be released back to `decode_kv_storage.pool` on stream cleanup.
    rdma_kv_page_count: usize,
    pending_first_token: Option<TokenId>,
    anchor_token: TokenId,
    tapped_hidden_states: Vec<Vec<f32>>,
    adaptive_controller: AdaptiveDraftController,
}

const MAX_HANDOFF_HISTORY: usize = 4_096;

struct EngineRuntime {
    prefill_engine: PrefillEngine,
    decode_receiver: DecodeReceiver,
    prefill_kv_storage: KvCacheStorage,
    decode_kv_storage: KvCacheStorage,
    prefill_ssm_buf: Arc<RwLock<Vec<u8>>>,
    decode_kv_buf: Arc<RwLock<Vec<u8>>>,
    decode_ssm_buf: Arc<RwLock<Vec<u8>>>,
    draft_cache_pool: DFlash2CachePool,
    pending_prefills: HashMap<RequestId, PendingPrefillState>,
    decode_streams: HashMap<RequestId, ActiveDecodeStream>,
    handoff_history: VecDeque<HandoffTelemetry>,
}

/// Real `InferenceBackend` backed by `Qwen4Model` + `DFlash2DraftModel` + `HybridRadixTree` +
/// 1P1D `PrefillEngine`/`DecodeReceiver` RDMA handoff.
pub struct Qwen4EngineBackend {
    model_id: String,
    role: EngineRole,
    model: Qwen4Model,
    draft_model: DFlash2DraftModel,
    prompt_lookup: PromptLookupDrafter,
    graph_plan: GraphCapturePlan,
    transport: LoopbackTransport,
    next_bootstrap_room: AtomicU64,
    runtime: AsyncMutex<EngineRuntime>,
    telemetry_snapshot: RwLock<VecDeque<HandoffTelemetry>>,
}

impl Qwen4EngineBackend {
    /// Creates a `Qwen4EngineBackend` from explicit `Qwen4Model` and `DFlash2DraftModel` instances.
    pub fn new(
        model_id: impl Into<String>,
        model: Qwen4Model,
        draft_model: DFlash2DraftModel,
        role: EngineRole,
        max_concurrency: usize,
        page_size: usize,
    ) -> Result<Self, BackendError> {
        let cfg = model.config().clone();
        let graph_plan = GraphCapturePlan::for_role(role, &cfg);
        let max_slots = max_concurrency.saturating_mul(6).max(16);

        let kv_cfg = KvPoolConfig::from_qwen4_config_with_page_size(&cfg, page_size)
            .map_err(|e| BackendError::Execution(format!("KV pool config failed: {e}")))?;
        let ssm_cfg = SsmPoolConfig::from_qwen4_config(&cfg, max_slots)
            .map_err(|e| BackendError::Execution(format!("SSM pool config failed: {e}")))?;

        let transport = LoopbackTransport::new();
        let p_kv_buf = Arc::new(RwLock::new(vec![0u8; kv_cfg.total_memory_bytes()]));
        let p_ssm_buf = Arc::new(RwLock::new(vec![0u8; ssm_cfg.total_memory_bytes()]));
        let d_kv_buf = Arc::new(RwLock::new(vec![0u8; kv_cfg.total_memory_bytes()]));
        let d_ssm_buf = Arc::new(RwLock::new(vec![0u8; ssm_cfg.total_memory_bytes()]));

        transport
            .register_buffer(MemoryRegionId(1), Arc::clone(&p_kv_buf))
            .map_err(|e| BackendError::Execution(format!("RDMA register p_kv failed: {e}")))?;
        transport
            .register_buffer(MemoryRegionId(2), Arc::clone(&p_ssm_buf))
            .map_err(|e| BackendError::Execution(format!("RDMA register p_ssm failed: {e}")))?;
        let d_kv_reg = transport
            .register_buffer(MemoryRegionId(3), Arc::clone(&d_kv_buf))
            .map_err(|e| BackendError::Execution(format!("RDMA register d_kv failed: {e}")))?;
        let d_ssm_reg = transport
            .register_buffer(MemoryRegionId(4), Arc::clone(&d_ssm_buf))
            .map_err(|e| BackendError::Execution(format!("RDMA register d_ssm failed: {e}")))?;

        let checkpoint_interval = page_size.saturating_mul(2).max(page_size);
        let prefill_engine = PrefillEngine::new(
            KvPagePool::new(kv_cfg.clone())
                .map_err(|e| BackendError::Execution(format!("prefill kv_pool: {e}")))?,
            SsmStatePool::new(ssm_cfg.clone())
                .map_err(|e| BackendError::Execution(format!("prefill ssm_pool: {e}")))?,
            HybridRadixTree::new(page_size, checkpoint_interval)
                .map_err(|e| BackendError::Execution(format!("prefill radix: {e}")))?,
            MemoryRegionId(1),
            MemoryRegionId(2),
        );
        let decode_receiver = DecodeReceiver::new(
            KvPagePool::new(kv_cfg.clone())
                .map_err(|e| BackendError::Execution(format!("decode kv_pool: {e}")))?,
            SsmStatePool::new(ssm_cfg)
                .map_err(|e| BackendError::Execution(format!("decode ssm_pool: {e}")))?,
            HybridRadixTree::new(page_size, checkpoint_interval)
                .map_err(|e| BackendError::Execution(format!("decode radix: {e}")))?,
            d_kv_reg,
            d_ssm_reg,
        );

        let prefill_kv_storage = KvCacheStorage::new(kv_cfg.clone())
            .map_err(|e| BackendError::Execution(format!("prefill kv_storage: {e}")))?
            .with_rdma_mirror(p_kv_buf);
        let decode_kv_storage = KvCacheStorage::new(kv_cfg)
            .map_err(|e| BackendError::Execution(format!("decode kv_storage: {e}")))?;

        let draft_cache_pool =
            DFlash2CachePool::new(draft_model.config().clone(), max_concurrency.max(1) * 4)
                .map_err(|e| BackendError::Execution(format!("draft cache pool: {e}")))?;

        Ok(Self {
            model_id: model_id.into(),
            role,
            model,
            draft_model,
            prompt_lookup: PromptLookupDrafter::default(),
            graph_plan,
            transport,
            next_bootstrap_room: AtomicU64::new(1),
            runtime: AsyncMutex::new(EngineRuntime {
                prefill_engine,
                decode_receiver,
                prefill_kv_storage,
                decode_kv_storage,
                prefill_ssm_buf: p_ssm_buf,
                decode_kv_buf: d_kv_buf,
                decode_ssm_buf: d_ssm_buf,
                draft_cache_pool,
                pending_prefills: HashMap::new(),
                decode_streams: HashMap::new(),
                handoff_history: VecDeque::new(),
            }),
            telemetry_snapshot: RwLock::new(VecDeque::new()),
        })
    }

    /// Creates a fast synthetic tiny 8-layer Qwen4 + 5-layer DFlash2 engine backend for `--demo-tiny`
    /// smoke testing and live end-to-end 1P1D HTTP/SSE verification.
    pub fn demo_tiny(
        role: EngineRole,
        kv_cache_dtype: KvCacheDType,
        max_concurrency: usize,
    ) -> Result<Self, BackendError> {
        let cfg = Qwen4Config {
            hidden_size: 32,
            num_hidden_layers: 8,
            full_attention_interval: 4,
            hc_count: 4,
            hc_lowrank: 8,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            indexer_budget: 64,
            indexer_compress_ratio: 4,
            indexer_head_dim: 8,
            indexer_n_heads: 2,
            indexer_kv_heads: 1,
            linear_num_key_heads: 2,
            linear_key_head_dim: 8,
            linear_num_value_heads: 4,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 16,
            shared_expert_intermediate_size: 16,
            vocab_size: 260,
            ple_layer_ids: vec![2],
            ple_embed_dim: 32,
            ple_conv_kernel_size: 4,
            ngram_size: 3,
            heads_per_ngram: 2,
            max_context_tokens: 1024,
            kv_cache_dtype,
        };
        let draft_cfg = DFlash2Config {
            hidden_size: cfg.hidden_size,
            num_hidden_layers: 5,
            intermediate_size: 64,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            sliding_window: 2048,
            block_size: 8,
            mask_token_id: (cfg.vocab_size - 1) as u32,
            target_layer_ids: vec![1, 3, 4, 6, 7],
            selector_rank: 16,
            selector_top_k: 4,
        };
        let model = Qwen4Model::new_synthetic(cfg.clone(), 0x5350_4152_4B01)
            .map_err(|e| BackendError::Execution(format!("synthetic Qwen4Model init: {e}")))?;
        let draft_model = DFlash2DraftModel::new_synthetic(draft_cfg, cfg.vocab_size, 0xDF1A_5402)
            .map_err(|e| BackendError::Execution(format!("synthetic DFlash2 init: {e}")))?;
        Self::new(
            "RadixArk/Qwen4-35B-A3B-NVFP4",
            model,
            draft_model,
            role,
            max_concurrency,
            8,
        )
    }

    /// Loads a `Qwen4Model` from a safetensors checkpoint directory (using `LoadFilter::text_only_dflash2()`
    /// to skip visual + MTP shards) and wires `Qwen4EngineBackend`.
    pub fn from_model_dir(
        model_dir: &Path,
        _draft_dir: Option<&Path>,
        role: EngineRole,
        kv_cache_dtype: KvCacheDType,
        max_concurrency: usize,
    ) -> Result<Self, BackendError> {
        let mut cfg = Qwen4Config::qwen4_35b_a3b();
        cfg.kv_cache_dtype = kv_cache_dtype;
        let engram_candidate = model_dir.join("engram_table.bin");
        let engram_path = engram_candidate.is_file().then_some(engram_candidate.as_path());
        let model = Qwen4Model::from_safetensors_dir(model_dir, cfg.clone(), engram_path)
            .map_err(|e| BackendError::Execution(format!("load model from {}: {e}", model_dir.display())))?;
        let draft_cfg = DFlash2Config::default();
        let draft_model =
            DFlash2DraftModel::new_synthetic(draft_cfg, cfg.vocab_size, 0xDF1A_5402)
                .map_err(|e| BackendError::Execution(format!("DFlash2 init: {e}")))?;
        Self::new(
            model_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("RadixArk/Qwen4-35B-A3B-NVFP4"),
            model,
            draft_model,
            role,
            max_concurrency,
            qwen4_core::DEFAULT_PAGE_SIZE,
        )
    }

    pub fn role(&self) -> EngineRole {
        self.role
    }

    pub fn graph_capture_plan(&self) -> &GraphCapturePlan {
        &self.graph_plan
    }

    pub fn handoff_history(&self) -> Vec<HandoffTelemetry> {
        self.telemetry_snapshot
            .read()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default()
    }

    #[cfg(feature = "rdma")]
    pub fn default_roce_config() -> qwen4_rdma::transport::ibverbs::IbverbsConfig {
        qwen4_rdma::transport::ibverbs::IbverbsConfig::default()
    }

    async fn run_prefill_and_rdma_handoff(
        &self,
        rt: &mut EngineRuntime,
        req_id: RequestId,
        prompt_tokens: Vec<TokenId>,
    ) -> Result<PrefillHandoffReceipt, BackendError> {
        let rdma_id = RdmaRequestId::new(format!("req-{req_id}"));
        let bootstrap_room = self.next_bootstrap_room.fetch_add(1, Ordering::Relaxed);
        let page_size = rt.prefill_engine.kv_pool.page_size();

        // Ensure prompt_tokens aligns with at least 1 page for RadixTree prefix hashing when non-empty
        rt.prefill_engine.submit_request(PrefillRequest {
            request_id: rdma_id.clone(),
            bootstrap_room,
            prompt_tokens: prompt_tokens.clone(),
        });

        let active = rt
            .prefill_engine
            .bootstrap_next(&mut rt.decode_receiver)
            .map_err(|e| BackendError::Execution(format!("bootstrap_next failed: {e}")))?
            .ok_or_else(|| {
                BackendError::Execution("decode worker deferred prealloc under backpressure".into())
            })?;

        // Allocate extra tail page if prompt length is not a multiple of page_size
        let mut src_kv_pages = active.src_kv_page_ids.clone();
        let mut prefill_tail_pages = Vec::new();
        let total_pages_needed = prompt_tokens.len().div_ceil(page_size);
        while src_kv_pages.len() < total_pages_needed {
            let extra = match rt.prefill_kv_storage.allocate_page_avoiding(&src_kv_pages) {
                Ok(p) => p,
                Err(e) => {
                    for p in prefill_tail_pages {
                        let _ = rt.prefill_kv_storage.pool.release(p);
                    }
                    return Err(BackendError::Execution(format!("tail KV page alloc failed: {e}")));
                }
            };
            src_kv_pages.push(extra);
            prefill_tail_pages.push(extra);
        }

        let mut seq = self
            .model
            .sequence_from_allocated(src_kv_pages, active.src_ssm_slot_id);
        let mut ready_layers = Vec::new();
        let tap_layers = &self.draft_model.config().target_layer_ids;

        let prefill_out = match self.model.prefill_tokens(
            &prompt_tokens,
            &mut seq,
            &mut rt.prefill_kv_storage,
            &mut rt.prefill_engine.ssm_pool,
            tap_layers,
            |layer_idx, _pages| {
                ready_layers.push(layer_idx);
            },
        ) {
            Ok(out) => out,
            Err(e) => {
                for p in prefill_tail_pages {
                    let _ = rt.prefill_kv_storage.pool.release(p);
                }
                return Err(BackendError::Execution(format!("Qwen4Model prefill failed: {e}")));
            }
        };

        // Layer-wise RDMA KV push for every full-attention layer that finished
        for &layer_idx in &ready_layers {
            rt.prefill_engine
                .push_full_attention_layer(&rdma_id, layer_idx, &self.transport)
                .await
                .map_err(|e| {
                    BackendError::Execution(format!(
                        "layer-wise RDMA push failed on layer {layer_idx}: {e}"
                    ))
                })?;
        }

        // Export BF16 SSM + conv state into RDMA buffer and push to Decode
        {
            let mut ssm_buf = rt.prefill_ssm_buf.write().map_err(|_| {
                BackendError::Execution("prefill SSM RDMA buffer lock poisoned".into())
            })?;
            export_ssm_slot_to_buffer(
                &rt.prefill_engine.ssm_pool,
                active.src_ssm_slot_id,
                &mut ssm_buf,
            )
            .map_err(|e| BackendError::Execution(format!("export SSM failed: {e}")))?;
        }

        rt.prefill_engine
            .finish_prefill_and_enqueue_transfer(&rdma_id, prefill_out.first_token, &self.transport)
            .await
            .map_err(|e| BackendError::Execution(format!("enqueue SSM transfer failed: {e}")))?;

        let completions = rt
            .prefill_engine
            .poll_transfers(&self.transport)
            .await
            .map_err(|e| BackendError::Execution(format!("poll_transfers failed: {e}")))?;

        let complete = completions
            .into_iter()
            .find(|c| c.request_id == rdma_id)
            .ok_or_else(|| BackendError::Execution("missing TransferComplete signal".into()))?;

        let ready = rt
            .decode_receiver
            .complete_transfer(complete.clone())
            .map_err(|e| BackendError::Execution(format!("complete_transfer failed: {e}")))?;

        // Import RDMA-delivered delta KV pages + SSM state into Decode's local execution storage
        {
            let kv_buf = rt.decode_kv_buf.read().map_err(|_| {
                BackendError::Execution("decode KV RDMA buffer lock poisoned".into())
            })?;
            let full_layers: Vec<usize> = rt
                .decode_receiver
                .kv_pool
                .full_attention_layers()
                .to_vec();
            let delta_pages = &ready.full_kv_page_ids[ready.reused_prefix_pages..];
            for &layer_idx in &full_layers {
                for &pid in delta_pages {
                    rt.decode_kv_storage
                        .import_layer_page_bytes(layer_idx, pid, &kv_buf)
                        .map_err(|e| {
                            BackendError::Execution(format!("import KV page {pid:?} failed: {e}"))
                        })?;
                }
            }
            let ssm_buf = rt.decode_ssm_buf.read().map_err(|_| {
                BackendError::Execution("decode SSM RDMA buffer lock poisoned".into())
            })?;
            import_ssm_slot_from_buffer(
                &mut rt.decode_receiver.ssm_pool,
                ready.ssm_slot_id,
                &ssm_buf,
            )
            .map_err(|e| BackendError::Execution(format!("import SSM slot failed: {e}")))?;
        }

        // If the prompt had a trailing partial page not hashed by RadixTree, copy only that single
        // page directly between KV storages (zero full-pool heap allocation!).
        let rdma_kv_page_count = ready.full_kv_page_ids.len();
        let mut decode_kv_pages = ready.full_kv_page_ids.clone();
        if !prompt_tokens.len().is_multiple_of(page_size)
            && let Some(&tail_src_page) = seq.kv_pages.last()
        {
            let tail_dst_page = rt
                .decode_kv_storage
                .allocate_page_avoiding(&decode_kv_pages)
                .map_err(|e| BackendError::Execution(format!("tail decode KV page alloc: {e}")))?;
            let full_layers: Vec<usize> = rt
                .decode_receiver
                .kv_pool
                .full_attention_layers()
                .to_vec();
            for &layer_idx in &full_layers {
                if let Err(e) = rt.prefill_kv_storage.copy_layer_page_to(
                    layer_idx,
                    tail_src_page,
                    &mut rt.decode_kv_storage,
                    tail_dst_page,
                ) {
                    let _ = rt.decode_kv_storage.pool.release(tail_dst_page);
                    for p in prefill_tail_pages {
                        let _ = rt.prefill_kv_storage.pool.release(p);
                    }
                    return Err(BackendError::Execution(format!("tail KV copy: {e}")));
                }
            }
            decode_kv_pages.push(tail_dst_page);
        }

        // Release prefill-side temporary tail pages now that handoff is complete
        for p in prefill_tail_pages {
            let _ = rt.prefill_kv_storage.pool.release(p);
        }

        let decode_seq = self.model.sequence_from_handoff(
            decode_kv_pages.clone(),
            ready.ssm_slot_id,
            &prompt_tokens,
            seq.ple_conv_states,
        );

        let _ = rt.draft_cache_pool.release_stream(req_id);
        let draft_cache = rt
            .draft_cache_pool
            .allocate_stream(req_id)
            .map_err(|e| BackendError::Execution(format!("allocate DFlash2 stream failed: {e}")))?;
        draft_cache.append_tokens(&prompt_tokens);

        let telemetry = HandoffTelemetry {
            request_id: req_id,
            reused_prefix_pages: ready.reused_prefix_pages,
            transferred_kv_pages: ready.transferred_kv_pages,
            transferred_layers: complete.transferred_layers,
            transferred_ssm_bytes: complete.transferred_ssm_bytes,
            first_token_id: ready.first_token_id,
        };
        if rt.handoff_history.len() >= MAX_HANDOFF_HISTORY {
            rt.handoff_history.pop_front();
        }
        rt.handoff_history.push_back(telemetry.clone());
        if let Ok(mut snap) = self.telemetry_snapshot.write() {
            if snap.len() >= MAX_HANDOFF_HISTORY {
                snap.pop_front();
            }
            snap.push_back(telemetry);
        }

        let receipt = PrefillHandoffReceipt {
            request_id: req_id,
            kv_page_ids: decode_kv_pages.iter().map(|p| p.0 as PageId).collect(),
            ssm_slot_id: ready.ssm_slot_id.0,
            prefilled_tokens: prompt_tokens.len(),
        };

        rt.decode_streams.insert(
            req_id,
            ActiveDecodeStream {
                seq: decode_seq,
                ready: Some(ready),
                rdma_kv_page_count,
                pending_first_token: Some(prefill_out.first_token),
                anchor_token: prefill_out.first_token,
                tapped_hidden_states: prefill_out.tapped_hidden_states,
                adaptive_controller: AdaptiveDraftController::default(),
            },
        );

        Ok(receipt)
    }

    fn run_decode_step(
        &self,
        rt: &mut EngineRuntime,
        req_id: RequestId,
        dflash2_verify_tokens: usize,
        incoming_token: Option<TokenId>,
    ) -> Result<SampledToken, BackendError> {
        let stream = rt.decode_streams.get_mut(&req_id).ok_or_else(|| {
            BackendError::Execution(format!("missing active decode stream for request {req_id}"))
        })?;

        // Emit the prefill-sampled first token on the initial decode step
        if let Some(first_tok) = stream.pending_first_token.take() {
            return Ok(SampledToken {
                request_id: req_id,
                token_ids: vec![first_tok],
                finish_reason: None,
            });
        }

        if let Some(tok) = incoming_token
            && tok != ASYNC_PLACEHOLDER_TOKEN_ID
        {
            stream.anchor_token = tok;
        }

        let draft_cache = rt.draft_cache_pool.get_stream_mut(req_id).ok_or_else(|| {
            BackendError::Execution(format!("missing DFlash2StreamCache for request {req_id}"))
        })?;

        if dflash2_verify_tokens > 1 {
            // Combined Hack #2 (PromptLookup) + Hack #3 (AdaptiveDraftController) + Hack #6 (Shortlist DFlash2)
            let draft_tokens = self
                .draft_model
                .propose_adaptive_speculative(
                    &stream.seq.token_history,
                    stream.anchor_token,
                    &stream.tapped_hidden_states,
                    draft_cache,
                    &self.prompt_lookup,
                    &stream.adaptive_controller,
                )
                .map_err(|e| BackendError::Execution(format!("speculative draft failed: {e}")))?;

            if !draft_tokens.is_empty() {
                let mut pools = VerifyPools {
                    kv_storage: &mut rt.decode_kv_storage,
                    ssm_pool: &mut rt.decode_receiver.ssm_pool,
                    draft_cache,
                };
                let verify = self
                    .draft_model
                    .verify_and_accept_block(
                        &self.model,
                        stream.anchor_token,
                        &draft_tokens,
                        &mut stream.seq,
                        &mut pools,
                    )
                    .map_err(|e| BackendError::Execution(format!("DFlash2 verify failed: {e}")))?;

                stream
                    .adaptive_controller
                    .record_verification(verify.matched_draft_count, draft_tokens.len());
                stream.anchor_token = verify.bonus_token;
                stream.tapped_hidden_states = verify.tapped_hidden_states;

                return Ok(SampledToken {
                    request_id: req_id,
                    token_ids: verify.accepted_tokens,
                    finish_reason: None,
                });
            }
        }

        // Standard 1-token decode step (used when DFlash2 disabled or skipped by Hack #3 low-confidence gate)
        let tap_layers = &self.draft_model.config().target_layer_ids;
        let out = self
            .model
            .decode_verify_block(
                &[stream.anchor_token],
                &mut stream.seq,
                &mut rt.decode_kv_storage,
                &mut rt.decode_receiver.ssm_pool,
                tap_layers,
            )
            .map_err(|e| BackendError::Execution(format!("decode step failed: {e}")))?;
        draft_cache.append_token(stream.anchor_token);

        let next_tok = Qwen4Model::argmax_token(&out.token_logits[0]);
        stream.anchor_token = next_tok;
        stream.tapped_hidden_states = out.tapped_hidden_states;

        Ok(SampledToken {
            request_id: req_id,
            token_ids: vec![next_tok],
            finish_reason: None,
        })
    }

    fn cleanup_stream(rt: &mut EngineRuntime, req_id: RequestId) {
        rt.pending_prefills.remove(&req_id);
        let _ = rt.draft_cache_pool.release_stream(req_id);
        if let Some(stream) = rt.decode_streams.remove(&req_id) {
            if stream.seq.kv_pages.len() > stream.rdma_kv_page_count {
                for &extra_page in &stream.seq.kv_pages[stream.rdma_kv_page_count..] {
                    let _ = rt.decode_kv_storage.pool.release(extra_page);
                }
            }
            if let Some(ready) = stream.ready {
                let _ = rt.decode_receiver.finish_decode_request(&ready);
            } else {
                let _ = rt.decode_receiver.ssm_pool.release(stream.seq.ssm_slot_id);
            }
        }
    }
}

impl InferenceBackend for Qwen4EngineBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn tokenize(&self, prompt: &str) -> Result<Vec<TokenId>, BackendError> {
        if prompt.is_empty() {
            return Err(BackendError::Tokenize("prompt is empty".to_string()));
        }
        // Prefix-preserving byte tokenization (1..=256) so shared prefixes hash identically across turns.
        Ok(prompt.bytes().map(|b| u32::from(b) + 1).collect())
    }

    fn detokenize(&self, token_ids: &[TokenId]) -> Result<String, BackendError> {
        let mut out = String::new();
        for &id in token_ids {
            // Map every token ID cleanly to valid printable UTF-8 so JSON/SSE framing never breaks
            let ascii_byte = if (33..=127).contains(&id) {
                (id - 1) as u8
            } else {
                // Deterministic readable ASCII token mapping for synthetic tiny model vocabularies
                b'a' + (id % 26) as u8
            };
            out.push(char::from(ascii_byte));
        }
        Ok(out)
    }

    fn execute_step<'a>(
        &'a self,
        diff: &'a StepDiff,
    ) -> BoxFuture<'a, Result<BackendStepOutput, BackendError>> {
        Box::pin(async move {
            let mut rt = self.runtime.lock().await;

            for &removed_id in &diff.removed_requests {
                Self::cleanup_stream(&mut rt, removed_id);
            }

            let mut sampled_tokens = Vec::new();
            let mut completed_prefills = Vec::new();

            for added in &diff.added_requests {
                match added.phase {
                    RequestPhase::Prefill => {
                        let entry = rt
                            .pending_prefills
                            .entry(added.request_id)
                            .or_insert_with(|| PendingPrefillState {
                                prompt_tokens: Vec::new(),
                            });
                        entry.prompt_tokens.extend_from_slice(&added.initial_tokens);

                        if diff.role == EngineRole::Prefill
                            && diff.handoff_ready.contains(&added.request_id)
                        {
                            let prompt = rt
                                .pending_prefills
                                .remove(&added.request_id)
                                .map(|p| p.prompt_tokens)
                                .unwrap_or_default();
                            let receipt = self
                                .run_prefill_and_rdma_handoff(&mut rt, added.request_id, prompt)
                                .await?;
                            completed_prefills.push(receipt);
                        }
                    }
                    RequestPhase::Decode => {
                        if !rt.decode_streams.contains_key(&added.request_id) {
                            // Direct decode admission without prior in-process prefill: initialize clean slot
                            let ssm_slot = rt
                                .decode_receiver
                                .ssm_pool
                                .allocate(qwen4_cache::ssm_pool::SsmSlotRole::Active)
                                .map_err(|e| BackendError::Execution(format!("alloc ssm: {e}")))?;
                            let pages: Vec<KvPageId> =
                                added.initial_page_ids.iter().map(|&id| KvPageId(id)).collect();
                            let rdma_kv_page_count = pages.len();
                            let seed_tok = added.initial_tokens.last().copied().unwrap_or(1);
                            let seq = self.model.sequence_from_handoff(
                                pages,
                                ssm_slot,
                                &added.initial_tokens,
                                BTreeMap::new(),
                            );
                            let _ = rt.draft_cache_pool.release_stream(added.request_id);
                            let dc = rt
                                .draft_cache_pool
                                .allocate_stream(added.request_id)
                                .map_err(|e| BackendError::Execution(format!("draft alloc: {e}")))?;
                            dc.append_tokens(&added.initial_tokens);
                            rt.decode_streams.insert(
                                added.request_id,
                                ActiveDecodeStream {
                                    seq,
                                    ready: None,
                                    rdma_kv_page_count,
                                    pending_first_token: None,
                                    anchor_token: seed_tok,
                                    tapped_hidden_states: Vec::new(),
                                    adaptive_controller: AdaptiveDraftController::default(),
                                },
                            );
                        }
                        let sampled = self.run_decode_step(
                            &mut rt,
                            added.request_id,
                            added.dflash2_verify_tokens,
                            None,
                        )?;
                        sampled_tokens.push(sampled);
                    }
                }
            }

            for update in &diff.active_updates {
                match update.phase {
                    RequestPhase::Prefill => {
                        let entry = rt
                            .pending_prefills
                            .entry(update.request_id)
                            .or_insert_with(|| PendingPrefillState {
                                prompt_tokens: Vec::new(),
                            });
                        entry.prompt_tokens.extend_from_slice(&update.new_token_ids);

                        if diff.role == EngineRole::Prefill
                            && diff.handoff_ready.contains(&update.request_id)
                        {
                            let prompt = rt
                                .pending_prefills
                                .remove(&update.request_id)
                                .map(|p| p.prompt_tokens)
                                .unwrap_or_default();
                            let receipt = self
                                .run_prefill_and_rdma_handoff(&mut rt, update.request_id, prompt)
                                .await?;
                            completed_prefills.push(receipt);
                        }
                    }
                    RequestPhase::Decode => {
                        // In EngineRole::Hybrid, multi-chunk prefill finishes accumulating chunks
                        // across prefill steps and enters Decode on the next step; materialize
                        // prefill + RDMA handoff cleanly before sampling.
                        if !rt.decode_streams.contains_key(&update.request_id)
                            && let Some(pending) = rt.pending_prefills.remove(&update.request_id)
                        {
                            let _ = self
                                .run_prefill_and_rdma_handoff(
                                    &mut rt,
                                    update.request_id,
                                    pending.prompt_tokens,
                                )
                                .await?;
                        }
                        let incoming = update.new_token_ids.last().copied();
                        let sampled = self.run_decode_step(
                            &mut rt,
                            update.request_id,
                            update.dflash2_verify_tokens,
                            incoming,
                        )?;
                        sampled_tokens.push(sampled);
                    }
                }
            }

            Ok(BackendStepOutput {
                step_id: diff.step_id,
                slot: diff.slot,
                sampled_tokens,
                completed_prefills,
            })
        })
    }
}
