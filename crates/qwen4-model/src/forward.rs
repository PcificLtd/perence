//! Full Qwen4-35B-A3B forward pass: `Qwen4Model`, `KvCacheStorage`, `SequenceState`,
//! chunked prefill with layer-wise RDMA completion callbacks, single-pass DFlash2 block verify,
//! and BF16 SSM/conv rollback snapshots.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use half::bf16;
use qwen4_cache::kv_pool::{KvPageId, KvPagePool, KvPoolConfig};
use qwen4_cache::ssm_pool::{SsmSlotId, SsmSlotRole, SsmStatePool};
use qwen4_core::{KvCacheDType, LayerKind, NVFP4_GROUP_SIZE, Qwen4Config};
use qwen4_kernels::{decode_fp8_e4m3, encode_fp8_e4m3};
use qwen4_weights::{EngramTable, LoadFilter, SafetensorsIndex};
use tracing::info;

use crate::layers::{
    AttentionSublayer, DecoderLayer, DeterministicRng, FullAttnContext, matvec, rms_norm_vec,
};
use crate::{ModelError, Result};

/// Validated architecture geometry summary for any `Qwen4Config` (including full 40-layer 35B-A3B).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelGeometrySummary {
    pub num_layers: usize,
    pub num_linear_layers: usize,
    pub num_full_layers: usize,
    pub full_attention_layer_ids: Vec<usize>,
    pub linear_attention_layer_ids: Vec<usize>,
    pub ple_layer_ids: Vec<usize>,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub kv_bytes_per_token: usize,
    pub ssm_bytes_per_slot: usize,
    pub conv_bytes_per_slot: usize,
}

impl ModelGeometrySummary {
    pub fn from_config(config: &Qwen4Config) -> Result<Self> {
        validate_config(config)?;
        let mut full_attention_layer_ids = Vec::new();
        let mut linear_attention_layer_ids = Vec::new();
        for layer_idx in 0..config.num_hidden_layers {
            match config.layer_kind(layer_idx) {
                LayerKind::FullAttention => full_attention_layer_ids.push(layer_idx),
                LayerKind::LinearAttention => linear_attention_layer_ids.push(layer_idx),
            }
        }
        Ok(Self {
            num_layers: config.num_hidden_layers,
            num_linear_layers: linear_attention_layer_ids.len(),
            num_full_layers: full_attention_layer_ids.len(),
            full_attention_layer_ids,
            linear_attention_layer_ids,
            ple_layer_ids: config.ple_layer_ids.clone(),
            hc_count: config.hc_count,
            hc_lowrank: config.hc_lowrank,
            num_experts: config.num_experts,
            num_experts_per_tok: config.num_experts_per_tok,
            kv_bytes_per_token: config.kv_bytes_per_token(),
            ssm_bytes_per_slot: config.ssm_state_bytes_per_slot(),
            conv_bytes_per_slot: config.conv_state_bytes_per_slot(),
        })
    }
}

fn validate_config(config: &Qwen4Config) -> Result<()> {
    if config.hidden_size == 0 || !config.hidden_size.is_multiple_of(NVFP4_GROUP_SIZE) {
        return Err(ModelError::InvalidConfig(format!(
            "hidden_size ({}) must be non-zero and divisible by {NVFP4_GROUP_SIZE}",
            config.hidden_size
        )));
    }
    if config.moe_intermediate_size == 0
        || !config.moe_intermediate_size.is_multiple_of(NVFP4_GROUP_SIZE)
        || config.shared_expert_intermediate_size == 0
        || !config
            .shared_expert_intermediate_size
            .is_multiple_of(NVFP4_GROUP_SIZE)
    {
        return Err(ModelError::InvalidConfig(format!(
            "MoE intermediate sizes must be non-zero and divisible by {NVFP4_GROUP_SIZE}"
        )));
    }
    if config.num_hidden_layers == 0 || config.full_attention_interval == 0 {
        return Err(ModelError::InvalidConfig(
            "num_hidden_layers and full_attention_interval must be non-zero".to_string(),
        ));
    }
    if config.num_full_attention_layers() == 0 {
        return Err(ModelError::InvalidConfig(
            "config must include at least one full-attention layer".to_string(),
        ));
    }
    if config.hc_count == 0 || config.hc_lowrank == 0 {
        return Err(ModelError::InvalidConfig(
            "hc_count and hc_lowrank must be non-zero".to_string(),
        ));
    }
    if config.vocab_size == 0 {
        return Err(ModelError::InvalidConfig(
            "vocab_size must be non-zero".to_string(),
        ));
    }
    if config.num_experts == 0 || config.num_experts_per_tok == 0 {
        return Err(ModelError::InvalidConfig(
            "num_experts and num_experts_per_tok must be non-zero".to_string(),
        ));
    }
    if config.linear_conv_kernel_dim == 0 || config.ple_conv_kernel_size == 0 {
        return Err(ModelError::InvalidConfig(
            "linear_conv_kernel_dim and ple_conv_kernel_size must be non-zero".to_string(),
        ));
    }
    if config.indexer_compress_ratio == 0 {
        return Err(ModelError::InvalidConfig(
            "indexer_compress_ratio must be non-zero".to_string(),
        ));
    }
    Ok(())
}

/// Physical paged KV cache backing storage coupled with `qwen4_cache::KvPagePool`.
/// Supports zero-translation `fused_partial_rope_kv_scatter` / `qsa_sparse_attention` execution
/// and exact layer-major byte export/import into RDMA buffers matching `KvPagePool::page_layer_byte_offset`.
#[derive(Debug)]
pub struct KvCacheStorage {
    pub pool: KvPagePool,
    k_caches: Vec<Vec<bf16>>,
    v_caches: Vec<Vec<bf16>>,
    rdma_mirror: Option<Arc<RwLock<Vec<u8>>>>,
}

impl KvCacheStorage {
    pub fn new(config: KvPoolConfig) -> Result<Self> {
        let pool = KvPagePool::new(config)?;
        let num_full_layers = pool.full_attention_layers().len();
        let elems_per_layer = pool.total_pages()
            * pool.page_size()
            * pool.config().num_kv_heads
            * pool.config().head_dim;
        let k_caches = (0..num_full_layers)
            .map(|_| vec![bf16::from_f32(0.0); elems_per_layer])
            .collect();
        let v_caches = (0..num_full_layers)
            .map(|_| vec![bf16::from_f32(0.0); elems_per_layer])
            .collect();
        Ok(Self {
            pool,
            k_caches,
            v_caches,
            rdma_mirror: None,
        })
    }

    /// Attaches an RDMA-registered backing buffer that is automatically synced layer-by-layer
    /// right as each full-attention layer finishes KV scatter (before `on_kv_layer_ready` fires).
    pub fn with_rdma_mirror(mut self, rdma_buf: Arc<RwLock<Vec<u8>>>) -> Self {
        self.rdma_mirror = Some(rdma_buf);
        self
    }

    pub fn from_qwen4_config(config: &Qwen4Config, page_size: usize) -> Result<Self> {
        let pool_cfg = KvPoolConfig::from_qwen4_config_with_page_size(config, page_size)?;
        Self::new(pool_cfg)
    }

    pub fn page_size(&self) -> usize {
        self.pool.page_size()
    }

    pub fn kv_dtype(&self) -> KvCacheDType {
        self.pool.kv_dtype()
    }

    pub fn layer_kv_mut(&mut self, full_layer_slot: usize) -> Result<(&mut [bf16], &mut [bf16])> {
        if full_layer_slot >= self.k_caches.len() {
            return Err(ModelError::InvalidState(format!(
                "full_layer_slot {full_layer_slot} out of bounds ({})",
                self.k_caches.len()
            )));
        }
        Ok((
            &mut self.k_caches[full_layer_slot],
            &mut self.v_caches[full_layer_slot],
        ))
    }

    /// Allocates one physical page ID guaranteed not to collide with any page already in `existing`.
    pub fn allocate_page_avoiding(&mut self, existing: &[KvPageId]) -> Result<KvPageId> {
        let mut skipped = Vec::new();
        let res = loop {
            match self.pool.allocate_page() {
                Ok(candidate) => {
                    if !existing.contains(&candidate) {
                        break Ok(candidate);
                    }
                    skipped.push(candidate);
                }
                Err(err) => break Err(err.into()),
            }
        };
        // Always release skipped pages back (including on OOM) so no pool capacity leaks.
        for p in skipped {
            let _ = self.pool.release(p);
        }
        res
    }

    /// Copies a single physical KV page `(K, V)` for `model_layer_idx` directly into `dst`
    /// without allocating a full-pool intermediate buffer.
    pub fn copy_layer_page_to(
        &self,
        model_layer_idx: usize,
        src_page: KvPageId,
        dst: &mut KvCacheStorage,
        dst_page: KvPageId,
    ) -> Result<()> {
        let src_slot = self.pool.full_layer_slot(model_layer_idx)?;
        let dst_slot = dst.pool.full_layer_slot(model_layer_idx)?;
        let elems_per_page =
            self.pool.page_size() * self.pool.config().num_kv_heads * self.pool.config().head_dim;
        let dst_elems_per_page =
            dst.pool.page_size() * dst.pool.config().num_kv_heads * dst.pool.config().head_dim;
        if elems_per_page != dst_elems_per_page {
            return Err(ModelError::ShapeMismatch(format!(
                "KV page geometry mismatch: src={elems_per_page}, dst={dst_elems_per_page}"
            )));
        }
        let src_start = (src_page.0 as usize) * elems_per_page;
        let dst_start = (dst_page.0 as usize) * elems_per_page;
        if src_start + elems_per_page > self.k_caches[src_slot].len()
            || dst_start + elems_per_page > dst.k_caches[dst_slot].len()
        {
            return Err(ModelError::InvalidState(
                "KV page copy index out of bounds".to_string(),
            ));
        }
        dst.k_caches[dst_slot][dst_start..dst_start + elems_per_page]
            .copy_from_slice(&self.k_caches[src_slot][src_start..src_start + elems_per_page]);
        dst.v_caches[dst_slot][dst_start..dst_start + elems_per_page]
            .copy_from_slice(&self.v_caches[src_slot][src_start..src_start + elems_per_page]);
        Ok(())
    }

    /// Exports one physical page `(K | V)` of `model_layer_idx` into a contiguous RDMA buffer
    /// at the exact `KvPagePool::page_layer_byte_offset(model_layer_idx, page_id)` address.
    pub fn export_layer_page_bytes(
        &self,
        model_layer_idx: usize,
        page_id: KvPageId,
        rdma_buf: &mut [u8],
    ) -> Result<()> {
        let slot = self.pool.full_layer_slot(model_layer_idx)?;
        let offset = self.pool.page_layer_byte_offset(model_layer_idx, page_id)? as usize;
        let page_bytes = self.pool.config().bytes_per_page_per_layer();
        let half_bytes = page_bytes / 2;
        if offset + page_bytes > rdma_buf.len() {
            return Err(ModelError::ShapeMismatch(format!(
                "RDMA KV export out of bounds: offset={offset}, len={page_bytes}, buf={}",
                rdma_buf.len()
            )));
        }

        let elems_per_page =
            self.pool.page_size() * self.pool.config().num_kv_heads * self.pool.config().head_dim;
        let elem_start = (page_id.0 as usize) * elems_per_page;
        let k_slice = &self.k_caches[slot][elem_start..elem_start + elems_per_page];
        let v_slice = &self.v_caches[slot][elem_start..elem_start + elems_per_page];

        let (k_dst, v_dst) = rdma_buf[offset..offset + page_bytes].split_at_mut(half_bytes);

        match self.pool.kv_dtype() {
            KvCacheDType::BF16 => {
                for (i, &val) in k_slice.iter().enumerate() {
                    k_dst[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
                }
                for (i, &val) in v_slice.iter().enumerate() {
                    v_dst[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
                }
            }
            KvCacheDType::FP8E4M3 => {
                for (i, &val) in k_slice.iter().enumerate() {
                    k_dst[i] = encode_fp8_e4m3(val.to_f32());
                }
                for (i, &val) in v_slice.iter().enumerate() {
                    v_dst[i] = encode_fp8_e4m3(val.to_f32());
                }
            }
        }
        Ok(())
    }

    /// Imports one physical page `(K | V)` of `model_layer_idx` from a contiguous RDMA buffer
    /// written by `LoopbackTransport` / `IbverbsTransport`.
    pub fn import_layer_page_bytes(
        &mut self,
        model_layer_idx: usize,
        page_id: KvPageId,
        rdma_buf: &[u8],
    ) -> Result<()> {
        let slot = self.pool.full_layer_slot(model_layer_idx)?;
        let offset = self.pool.page_layer_byte_offset(model_layer_idx, page_id)? as usize;
        let page_bytes = self.pool.config().bytes_per_page_per_layer();
        let half_bytes = page_bytes / 2;
        if offset + page_bytes > rdma_buf.len() {
            return Err(ModelError::ShapeMismatch(format!(
                "RDMA KV import out of bounds: offset={offset}, len={page_bytes}, buf={}",
                rdma_buf.len()
            )));
        }

        let elems_per_page =
            self.pool.page_size() * self.pool.config().num_kv_heads * self.pool.config().head_dim;
        let elem_start = (page_id.0 as usize) * elems_per_page;
        let k_src = &rdma_buf[offset..offset + half_bytes];
        let v_src = &rdma_buf[offset + half_bytes..offset + page_bytes];

        let k_dst = &mut self.k_caches[slot][elem_start..elem_start + elems_per_page];
        let v_dst = &mut self.v_caches[slot][elem_start..elem_start + elems_per_page];

        match self.pool.kv_dtype() {
            KvCacheDType::BF16 => {
                for (i, dst) in k_dst.iter_mut().enumerate() {
                    *dst = bf16::from_le_bytes([k_src[i * 2], k_src[i * 2 + 1]]);
                }
                for (i, dst) in v_dst.iter_mut().enumerate() {
                    *dst = bf16::from_le_bytes([v_src[i * 2], v_src[i * 2 + 1]]);
                }
            }
            KvCacheDType::FP8E4M3 => {
                for (i, dst) in k_dst.iter_mut().enumerate() {
                    *dst = bf16::from_f32(decode_fp8_e4m3(k_src[i]));
                }
                for (i, dst) in v_dst.iter_mut().enumerate() {
                    *dst = bf16::from_f32(decode_fp8_e4m3(v_src[i]));
                }
            }
        }
        Ok(())
    }
}

/// Copies an active `SsmSlotId`'s BF16 recurrent state + conv window into a contiguous RDMA buffer
/// at the exact `SsmStatePool` byte offsets.
pub fn export_ssm_slot_to_buffer(
    ssm_pool: &SsmStatePool,
    slot_id: SsmSlotId,
    dst: &mut [u8],
) -> Result<()> {
    let ssm_off = ssm_pool.ssm_state_byte_offset(slot_id)? as usize;
    let conv_off = ssm_pool.conv_state_byte_offset(slot_id)? as usize;
    let ssm_len = ssm_pool.config().ssm_state_bytes;
    let conv_len = ssm_pool.config().conv_state_bytes;
    if ssm_off + ssm_len > dst.len() || conv_off + conv_len > dst.len() {
        return Err(ModelError::ShapeMismatch(format!(
            "RDMA SSM export buffer too small: len={}",
            dst.len()
        )));
    }
    if let Some(bytes) = ssm_pool.read_slot_bytes(slot_id)? {
        dst[ssm_off..ssm_off + ssm_len].copy_from_slice(bytes.ssm_state);
        dst[conv_off..conv_off + conv_len].copy_from_slice(bytes.conv_state);
    } else {
        dst[ssm_off..ssm_off + ssm_len].fill(0);
        dst[conv_off..conv_off + conv_len].fill(0);
    }
    Ok(())
}

/// Imports an RDMA-delivered BF16 SSM recurrent state + conv window from a contiguous RDMA buffer
/// into `SsmStatePool` at `slot_id`.
pub fn import_ssm_slot_from_buffer(
    ssm_pool: &mut SsmStatePool,
    slot_id: SsmSlotId,
    src: &[u8],
) -> Result<()> {
    let ssm_off = ssm_pool.ssm_state_byte_offset(slot_id)? as usize;
    let conv_off = ssm_pool.conv_state_byte_offset(slot_id)? as usize;
    let ssm_len = ssm_pool.config().ssm_state_bytes;
    let conv_len = ssm_pool.config().conv_state_bytes;
    if ssm_off + ssm_len > src.len() || conv_off + conv_len > src.len() {
        return Err(ModelError::ShapeMismatch(format!(
            "RDMA SSM import buffer too small: len={}",
            src.len()
        )));
    }
    ssm_pool.write_slot_bytes(
        slot_id,
        &src[ssm_off..ssm_off + ssm_len],
        &src[conv_off..conv_off + conv_len],
    )?;
    Ok(())
}

/// Per-request mutable execution state tracking paged KV handles, BF16 SSM slot,
/// token history (for PLE n-gram hashing), and PLE short-conv window state.
#[derive(Debug, Clone)]
pub struct SequenceState {
    pub kv_pages: Vec<KvPageId>,
    pub ssm_slot_id: SsmSlotId,
    pub seq_len: usize,
    pub token_history: Vec<u32>,
    pub ple_conv_states: BTreeMap<usize, Vec<f32>>,
}

/// Rollback snapshot captured immediately before speculative DFlash2 verification.
#[derive(Debug, Clone)]
pub struct RollbackCheckpoint {
    pub ssm_snapshot_slot: SsmSlotId,
    pub seq_len: usize,
    pub token_history_len: usize,
    pub kv_pages_len: usize,
    pub ple_conv_states: BTreeMap<usize, Vec<f32>>,
}

/// Output of `Qwen4Model::prefill_tokens`.
#[derive(Debug, Clone)]
pub struct PrefillOutput {
    pub first_token: u32,
    pub final_logits: Vec<f32>,
    pub tapped_hidden_states: Vec<Vec<f32>>,
    pub kv_layers_completed: Vec<usize>,
    /// Number of `lm_head` projections executed during prefill (strictly 1 via last-token slicing).
    pub lm_head_invocations: usize,
}

/// Output of `Qwen4Model::decode_verify_block`.
#[derive(Debug, Clone)]
pub struct DecodeBlockOutput {
    pub token_logits: Vec<Vec<f32>>,
    pub tapped_hidden_states: Vec<Vec<f32>>,
}

struct ForwardTokensOpts<'a> {
    target_tap_layers: &'a [usize],
    only_last_token_logits: bool,
}

struct ForwardPassResult {
    token_logits: Vec<Vec<f32>>,
    tapped_hidden_states: Vec<Vec<f32>>,
}

/// Complete Qwen4-35B-A3B hybrid model (`embed_tokens`, 3:1 linear/full decoder layers,
/// optional SSD-backed `EngramTable`, final RMSNorm, and `lm_head`).
#[derive(Debug)]
pub struct Qwen4Model {
    config: Qwen4Config,
    pub embed_tokens: Vec<f32>,
    pub layers: Vec<DecoderLayer>,
    pub final_norm_weight: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub engram_table: Option<EngramTable>,
    lm_head_invocations: AtomicUsize,
}

impl Qwen4Model {
    /// Builds a deterministic runnable `Qwen4Model` for any valid `Qwen4Config`.
    pub fn new_synthetic(config: Qwen4Config, seed: u64) -> Result<Self> {
        validate_config(&config)?;
        let mut rng = DeterministicRng::new(seed);
        let h = config.hidden_size;

        let embed_tokens = rng.matrix(config.vocab_size, h, 0.8);
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut linear_slot = 0usize;
        let mut full_slot = 0usize;

        for layer_idx in 0..config.num_hidden_layers {
            let layer = DecoderLayer::new_synthetic(
                layer_idx,
                linear_slot,
                full_slot,
                &config,
                &mut rng,
            )?;
            match layer.layer_kind() {
                LayerKind::LinearAttention => linear_slot += 1,
                LayerKind::FullAttention => full_slot += 1,
            }
            layers.push(layer);
        }

        let final_norm_weight = vec![1.0; h];
        let lm_head = rng.matrix(config.vocab_size, h, 0.8);

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm_weight,
            lm_head,
            engram_table: None,
            lm_head_invocations: AtomicUsize::new(0),
        })
    }

    /// Attaches an SSD-backed `qwen4_weights::EngramTable` mmap for layer-2 PLE n-gram lookups.
    pub fn with_engram_table(mut self, table: EngramTable) -> Result<Self> {
        if table.row_bytes() != self.config.ple_embed_dim {
            return Err(ModelError::ShapeMismatch(format!(
                "EngramTable row_bytes {} != config.ple_embed_dim {}",
                table.row_bytes(),
                self.config.ple_embed_dim
            )));
        }
        self.engram_table = Some(table);
        Ok(self)
    }

    /// Opens a safetensors checkpoint directory using `LoadFilter::text_only_dflash2()` (skipping
    /// `model.visual.*` and `mtp.*`) and optionally maps an SSD `EngramTable`.
    pub fn from_safetensors_dir(
        dir: &Path,
        config: Qwen4Config,
        engram_path: Option<&Path>,
    ) -> Result<Self> {
        validate_config(&config)?;
        let index = SafetensorsIndex::open_dir(dir, LoadFilter::text_only_dflash2())?;
        let report = index.report();
        info!(
            loaded_tensors = report.loaded_tensors,
            loaded_bytes = report.loaded_bytes,
            skipped_visual_bytes = report.skipped_visual_bytes,
            skipped_mtp_bytes = report.skipped_mtp_bytes,
            "indexed Qwen4 safetensors checkpoint"
        );

        let mut model = Self::new_synthetic(config.clone(), 0x5157_454E_3400)?;
        let load_f32_tensor = |candidates: &[&str], expected_shape: &[usize]| -> Result<Option<Vec<f32>>> {
            for &name in candidates {
                if let Some(meta) = index.tensor_meta(name)
                    && meta.shape.as_slice() == expected_shape
                {
                    let vals = match meta.dtype {
                        qwen4_core::DType::F32 => Some(index.read_f32(name)?),
                        qwen4_core::DType::BF16 => Some(
                            index
                                .read_bf16(name)?
                                .into_iter()
                                .map(bf16::to_f32)
                                .collect(),
                        ),
                        _ => None,
                    };
                    if vals.is_some() {
                        return Ok(vals);
                    }
                }
            }
            Ok(None)
        };

        // Hydrate embedding, final norm, and lm_head tensors (supporting both text-only and
        // multimodal `model.language_model.*` HuggingFace Qwen4 checkpoint prefixes + tied embeddings).
        let mut hydrated_embed = false;
        if let Some(embed) = load_f32_tensor(
            &[
                "model.embed_tokens.weight",
                "model.language_model.embed_tokens.weight",
            ],
            &[config.vocab_size, config.hidden_size],
        )? {
            model.embed_tokens = embed;
            hydrated_embed = true;
        }
        if let Some(norm) = load_f32_tensor(
            &["model.norm.weight", "model.language_model.norm.weight"],
            &[config.hidden_size],
        )? {
            model.final_norm_weight = norm;
        }
        if let Some(lm_head) = load_f32_tensor(
            &["lm_head.weight", "model.language_model.lm_head.weight"],
            &[config.vocab_size, config.hidden_size],
        )? {
            model.lm_head = lm_head;
        } else if hydrated_embed {
            model.lm_head = model.embed_tokens.clone();
        }
        if let Some(ep) = engram_path {
            let table = EngramTable::open(ep, config.ple_embed_dim)?;
            model = model.with_engram_table(table)?;
        }
        Ok(model)
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Total number of per-token `lm_head` projections executed by this model instance.
    pub fn lm_head_invocation_count(&self) -> usize {
        self.lm_head_invocations.load(Ordering::Relaxed)
    }

    pub fn geometry_summary(&self) -> Result<ModelGeometrySummary> {
        ModelGeometrySummary::from_config(&self.config)
    }

    fn init_ple_conv_states(&self) -> BTreeMap<usize, Vec<f32>> {
        let mut map = BTreeMap::new();
        for layer in &self.layers {
            if let Some(ple) = &layer.ple_engram {
                map.insert(layer.layer_idx, vec![0.0f32; ple.conv_state_len()]);
            }
        }
        map
    }

    /// Allocates a fresh `SequenceState` with an active BF16 SSM slot in `ssm_pool`.
    pub fn allocate_sequence(
        &self,
        _kv_storage: &mut KvCacheStorage,
        ssm_pool: &mut SsmStatePool,
    ) -> Result<SequenceState> {
        let ssm_slot_id = ssm_pool.allocate(SsmSlotRole::Active)?;
        let zero_ssm = vec![0u8; ssm_pool.config().ssm_state_bytes];
        let zero_conv = vec![0u8; ssm_pool.config().conv_state_bytes];
        ssm_pool.write_slot_bytes(ssm_slot_id, &zero_ssm, &zero_conv)?;
        Ok(SequenceState {
            kv_pages: Vec::new(),
            ssm_slot_id,
            seq_len: 0,
            token_history: Vec::new(),
            ple_conv_states: self.init_ple_conv_states(),
        })
    }

    /// Constructs a `SequenceState` bound to pre-allocated KV page IDs and SSM slot ID
    /// (used by 1P1D `PrefillEngine` after Bootstrap pre-allocation).
    pub fn sequence_from_allocated(
        &self,
        kv_pages: Vec<KvPageId>,
        ssm_slot_id: SsmSlotId,
    ) -> SequenceState {
        SequenceState {
            kv_pages,
            ssm_slot_id,
            seq_len: 0,
            token_history: Vec::new(),
            ple_conv_states: self.init_ple_conv_states(),
        }
    }

    /// Constructs a Decode-side `SequenceState` ready for zero-stall generation immediately after
    /// RDMA KV + SSM handoff from Spark-1 Prefill.
    pub fn sequence_from_handoff(
        &self,
        kv_pages: Vec<KvPageId>,
        ssm_slot_id: SsmSlotId,
        prompt_tokens: &[u32],
        ple_conv_states: BTreeMap<usize, Vec<f32>>,
    ) -> SequenceState {
        let states = if ple_conv_states.is_empty() {
            self.init_ple_conv_states()
        } else {
            ple_conv_states
        };
        SequenceState {
            kv_pages,
            ssm_slot_id,
            seq_len: prompt_tokens.len(),
            token_history: prompt_tokens.to_vec(),
            ple_conv_states: states,
        }
    }

    /// Captures an immutable rollback snapshot of SSM + conv + PLE state before DFlash2 verification.
    pub fn snapshot_sequence(
        &self,
        seq: &SequenceState,
        ssm_pool: &mut SsmStatePool,
    ) -> Result<RollbackCheckpoint> {
        let ssm_snapshot_slot =
            ssm_pool.snapshot_from(seq.ssm_slot_id, SsmSlotRole::RollbackSnapshot)?;
        Ok(RollbackCheckpoint {
            ssm_snapshot_slot,
            seq_len: seq.seq_len,
            token_history_len: seq.token_history.len(),
            kv_pages_len: seq.kv_pages.len(),
            ple_conv_states: seq.ple_conv_states.clone(),
        })
    }

    /// Restores SSM + conv + PLE state + logical sequence length from `checkpoint` and releases
    /// the temporary snapshot slot in `ssm_pool`.
    pub fn rollback_sequence(
        &self,
        seq: &mut SequenceState,
        checkpoint: RollbackCheckpoint,
        ssm_pool: &mut SsmStatePool,
    ) -> Result<()> {
        ssm_pool.restore_from_snapshot(seq.ssm_slot_id, checkpoint.ssm_snapshot_slot)?;
        ssm_pool.release(checkpoint.ssm_snapshot_slot)?;
        seq.seq_len = checkpoint.seq_len;
        seq.token_history.truncate(checkpoint.token_history_len);
        seq.ple_conv_states = checkpoint.ple_conv_states;
        Ok(())
    }

    /// Restores SSM + conv + PLE state + logical sequence length AND releases any KV pages
    /// speculatively allocated beyond `checkpoint.kv_pages_len` back to `kv_storage.pool`.
    pub fn rollback_sequence_with_kv(
        &self,
        seq: &mut SequenceState,
        checkpoint: RollbackCheckpoint,
        kv_storage: &mut KvCacheStorage,
        ssm_pool: &mut SsmStatePool,
    ) -> Result<()> {
        let extra_pages = if seq.kv_pages.len() > checkpoint.kv_pages_len {
            seq.kv_pages.split_off(checkpoint.kv_pages_len)
        } else {
            Vec::new()
        };
        for page_id in extra_pages {
            let _ = kv_storage.pool.release(page_id);
        }
        self.rollback_sequence(seq, checkpoint, ssm_pool)
    }

    /// Deterministic greedy argmax sampler (smallest token ID breaks ties).
    pub fn argmax_token(logits: &[f32]) -> u32 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = idx;
            }
        }
        best_idx as u32
    }

    /// Prefills a prompt chunk, firing `on_kv_layer_ready(layer_idx, pages)` immediately as each
    /// full-attention layer completes KV scatter, updating `kv_storage` and `ssm_pool`, and
    /// returning sampled token #1 plus tapped hidden states from `target_tap_layers`.
    pub fn prefill_tokens<F>(
        &self,
        token_ids: &[u32],
        seq: &mut SequenceState,
        kv_storage: &mut KvCacheStorage,
        ssm_pool: &mut SsmStatePool,
        target_tap_layers: &[usize],
        mut on_kv_layer_ready: F,
    ) -> Result<PrefillOutput>
    where
        F: FnMut(usize, &[KvPageId]),
    {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidConfig(
                "prefill_tokens requires at least one token".to_string(),
            ));
        }

        let mut kv_layers_completed = Vec::new();
        let before_lm_head = self.lm_head_invocation_count();
        let pass = self.forward_tokens(
            token_ids,
            seq,
            kv_storage,
            ssm_pool,
            ForwardTokensOpts {
                target_tap_layers,
                only_last_token_logits: true,
            },
            &mut |layer_idx, pages| {
                kv_layers_completed.push(layer_idx);
                on_kv_layer_ready(layer_idx, pages);
            },
        )?;
        let lm_head_invocations = self.lm_head_invocation_count() - before_lm_head;

        let final_logits = pass
            .token_logits
            .into_iter()
            .last()
            .ok_or_else(|| ModelError::InvalidState("missing final prefill logits".to_string()))?;
        let first_token = Self::argmax_token(&final_logits);

        Ok(PrefillOutput {
            first_token,
            final_logits,
            tapped_hidden_states: pass.tapped_hidden_states,
            kv_layers_completed,
            lm_head_invocations,
        })
    }

    /// Verifies 1 or more candidate tokens (e.g. an 8-token DFlash2 block) in a single forward pass,
    /// returning per-token logits and tapped hidden states from `target_tap_layers`.
    pub fn decode_verify_block(
        &self,
        token_ids: &[u32],
        seq: &mut SequenceState,
        kv_storage: &mut KvCacheStorage,
        ssm_pool: &mut SsmStatePool,
        target_tap_layers: &[usize],
    ) -> Result<DecodeBlockOutput> {
        if token_ids.is_empty() {
            return Err(ModelError::InvalidConfig(
                "decode_verify_block requires at least one token".to_string(),
            ));
        }

        let pass = self.forward_tokens(
            token_ids,
            seq,
            kv_storage,
            ssm_pool,
            ForwardTokensOpts {
                target_tap_layers,
                only_last_token_logits: false,
            },
            &mut |_, _| {},
        )?;

        Ok(DecodeBlockOutput {
            token_logits: pass.token_logits,
            tapped_hidden_states: pass.tapped_hidden_states,
        })
    }

    fn forward_tokens<F>(
        &self,
        token_ids: &[u32],
        seq: &mut SequenceState,
        kv_storage: &mut KvCacheStorage,
        ssm_pool: &mut SsmStatePool,
        opts: ForwardTokensOpts<'_>,
        on_kv_layer_ready: &mut F,
    ) -> Result<ForwardPassResult>
    where
        F: FnMut(usize, &[KvPageId]),
    {
        let target_tap_layers = opts.target_tap_layers;
        let only_last_token_logits = opts.only_last_token_logits;
        let num_tokens = token_ids.len();
        let h = self.config.hidden_size;
        let hc = self.config.hc_count;
        let page_size = kv_storage.page_size();
        let kv_dtype = kv_storage.kv_dtype();

        let new_total_len = seq.seq_len + num_tokens;
        let needed_pages = new_total_len.div_ceil(page_size);
        while seq.kv_pages.len() < needed_pages {
            let new_page = kv_storage.allocate_page_avoiding(&seq.kv_pages)?;
            seq.kv_pages.push(new_page);
        }

        let positions: Vec<u32> = (seq.seq_len..new_total_len).map(|p| p as u32).collect();
        let page_table: Vec<usize> = seq.kv_pages.iter().map(|p| p.0 as usize).collect();

        // Embed tokens and initialize the `hc_count` Hyper-Connection residual streams
        let mut streams = vec![0.0f32; num_tokens * hc * h];
        for (t, &tok_id) in token_ids.iter().enumerate() {
            let tid = (tok_id as usize) % self.config.vocab_size;
            let emb = &self.embed_tokens[tid * h..(tid + 1) * h];
            for s in 0..hc {
                let dst = &mut streams[(t * hc + s) * h..(t * hc + s + 1) * h];
                dst.copy_from_slice(emb);
            }
        }

        // Unpack BF16 SSM + conv state slices from `SsmStatePool`
        let num_linear = self.config.num_linear_attention_layers();
        let ssm_elems_per_layer = self.config.linear_num_value_heads
            * self.config.linear_key_head_dim
            * self.config.linear_value_head_dim;
        let qkv_dim = self.config.linear_num_key_heads * self.config.linear_key_head_dim * 2
            + self.config.linear_num_value_heads * self.config.linear_value_head_dim;
        let conv_k = self.config.linear_conv_kernel_dim;
        let conv_taps = conv_k.saturating_sub(1);
        let conv_elems_per_layer = qkv_dim * conv_k;
        let conv_stored_per_layer = qkv_dim * conv_taps;

        let mut ssm_all = vec![bf16::from_f32(0.0); num_linear * ssm_elems_per_layer];
        let mut conv_all = vec![bf16::from_f32(0.0); num_linear * conv_elems_per_layer];
        if let Some(slot_bytes) = ssm_pool.read_slot_bytes(seq.ssm_slot_id)? {
            let expected_ssm_bytes = ssm_all.len() * 2;
            let expected_conv_bytes = num_linear * conv_stored_per_layer * 4;
            if slot_bytes.ssm_state.len() != expected_ssm_bytes
                || slot_bytes.conv_state.len() != expected_conv_bytes
            {
                return Err(ModelError::ShapeMismatch(format!(
                    "SsmStatePool geometry mismatch: expected ssm={expected_ssm_bytes}/conv={expected_conv_bytes}, got {}/{}",
                    slot_bytes.ssm_state.len(),
                    slot_bytes.conv_state.len()
                )));
            }
            for (i, dst) in ssm_all.iter_mut().enumerate() {
                *dst = bf16::from_le_bytes([
                    slot_bytes.ssm_state[i * 2],
                    slot_bytes.ssm_state[i * 2 + 1],
                ]);
            }
            // Stored conv state matches live GPU layout: `[num_linear, qkv_dim, conv_k - 1]` F32.
            for lin_idx in 0..num_linear {
                let stored_layer_off = lin_idx * conv_stored_per_layer;
                let mem_layer_off = lin_idx * conv_elems_per_layer;
                for ch in 0..qkv_dim {
                    for tap in 0..conv_taps {
                        let byte_off = (stored_layer_off + ch * conv_taps + tap) * 4;
                        let val = f32::from_le_bytes([
                            slot_bytes.conv_state[byte_off],
                            slot_bytes.conv_state[byte_off + 1],
                            slot_bytes.conv_state[byte_off + 2],
                            slot_bytes.conv_state[byte_off + 3],
                        ]);
                        conv_all[mem_layer_off + ch * conv_k + tap + 1] = bf16::from_f32(val);
                    }
                }
            }
        }

        let mut tapped_map: BTreeMap<usize, Vec<f32>> = BTreeMap::new();

        for layer in &self.layers {
            // 1. Pre-attention Hyper-Connections gather + RMSNorm (`fused_rmsnorm_hc_mix`)
            let attn_gather = layer.pre_attn_hc.gather_and_norm(&streams, num_tokens)?;

            // 2. Hybrid Attention sublayer (3:1 LinearAttention vs FullAttention QSA)
            let mut attn_out = match &layer.attention {
                AttentionSublayer::Linear(lin) => {
                    let s_start = lin.linear_slot_idx * ssm_elems_per_layer;
                    let c_start = lin.linear_slot_idx * conv_elems_per_layer;
                    lin.forward(
                        &attn_gather.normed_input,
                        num_tokens,
                        &mut ssm_all[s_start..s_start + ssm_elems_per_layer],
                        &mut conv_all[c_start..c_start + conv_elems_per_layer],
                    )?
                }
                AttentionSublayer::Full(full) => {
                    let mut layer_ready = false;
                    let out = {
                        let (k_cache, v_cache) = kv_storage.layer_kv_mut(full.full_slot_idx)?;
                        let mut ctx = FullAttnContext {
                            positions: &positions,
                            page_table: &page_table,
                            kv_pages: &seq.kv_pages,
                            page_size,
                            kv_dtype,
                            k_cache,
                            v_cache,
                        };
                        full.forward(&attn_gather.normed_input, &mut ctx, &mut |_, _| {
                            layer_ready = true;
                        })?
                    };
                    if layer_ready {
                        if let Some(mirror) = kv_storage.rdma_mirror.clone() {
                            let mut buf = mirror.write().map_err(|_| {
                                ModelError::InvalidState("RDMA KV mirror lock poisoned".to_string())
                            })?;
                            for &pid in &seq.kv_pages {
                                kv_storage.export_layer_page_bytes(full.layer_idx, pid, &mut buf)?;
                            }
                        }
                        on_kv_layer_ready(full.layer_idx, &seq.kv_pages);
                    }
                    out
                }
            };

            // 3. Optional PLE / Engram n-gram lookup + fused gating + causal short 1D conv (layer 2)
            if let Some(ple) = &layer.ple_engram {
                let ple_state = seq
                    .ple_conv_states
                    .entry(layer.layer_idx)
                    .or_insert_with(|| vec![0.0f32; ple.conv_state_len()]);
                let ple_out = ple.forward(
                    &attn_gather.normed_input,
                    &seq.token_history,
                    token_ids,
                    ple_state,
                    self.engram_table.as_ref(),
                )?;
                for (a, p) in attn_out.iter_mut().zip(ple_out.iter()) {
                    *a += *p;
                }
            }

            // Distribute attention (+ PLE) update back across all `hc_count` residual streams
            layer
                .pre_attn_hc
                .distribute_update(&mut streams, &attn_gather, &attn_out, num_tokens)?;

            // 4. Pre-MoE Hyper-Connections gather + RMSNorm (`fused_rmsnorm_hc_mix`)
            let moe_gather = layer.pre_moe_hc.gather_and_norm(&streams, num_tokens)?;

            // 5. NVFP4 Sparse MoE (`fused_swiglu_nvfp4_gemv` top-k routed + shared expert)
            let moe_out = layer.moe.forward(&moe_gather.normed_input, num_tokens)?;

            // Distribute MoE update back across all `hc_count` residual streams
            layer
                .pre_moe_hc
                .distribute_update(&mut streams, &moe_gather, &moe_out, num_tokens)?;

            // Tap last token's collapsed hidden state if this layer is requested by DFlash2
            if target_tap_layers.contains(&layer.layer_idx) {
                let last_t = num_tokens - 1;
                let mut collapsed = vec![0.0f32; h];
                let inv_hc = 1.0 / (hc as f32);
                for s in 0..hc {
                    let src = &streams[(last_t * hc + s) * h..(last_t * hc + s + 1) * h];
                    for d in 0..h {
                        collapsed[d] += src[d] * inv_hc;
                    }
                }
                tapped_map.insert(layer.layer_idx, collapsed);
            }
        }

        // Write updated BF16 SSM + conv state back to `SsmStatePool`
        let mut ssm_bytes = vec![0u8; ssm_all.len() * 2];
        for (i, &val) in ssm_all.iter().enumerate() {
            ssm_bytes[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
        }
        let mut conv_bytes = vec![0u8; num_linear * conv_stored_per_layer * 4];
        for lin_idx in 0..num_linear {
            let stored_layer_off = lin_idx * conv_stored_per_layer;
            let mem_layer_off = lin_idx * conv_elems_per_layer;
            for ch in 0..qkv_dim {
                for tap in 0..conv_taps {
                    let val = conv_all[mem_layer_off + ch * conv_k + tap + 1].to_f32();
                    let byte_off = (stored_layer_off + ch * conv_taps + tap) * 4;
                    conv_bytes[byte_off..byte_off + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
        }
        ssm_pool.write_slot_bytes(seq.ssm_slot_id, &ssm_bytes, &conv_bytes)?;

        seq.seq_len = new_total_len;
        seq.token_history.extend_from_slice(token_ids);

        // Collapse 4 Hyper-Connection streams -> final RMSNorm -> `lm_head` logits.
        // During prefill (`only_last_token_logits = true`), slice strictly to token `N - 1` so we
        // never waste `lm_head` compute across prompt positions `0..N-2` (Hack #6).
        let logit_start = if only_last_token_logits {
            num_tokens - 1
        } else {
            0
        };
        let mut token_logits = Vec::with_capacity(num_tokens - logit_start);
        let mut collapsed = vec![0.0f32; h];
        let mut normed = vec![0.0f32; h];
        let inv_hc = 1.0 / (hc as f32);

        for t in logit_start..num_tokens {
            collapsed.fill(0.0);
            for s in 0..hc {
                let src = &streams[(t * hc + s) * h..(t * hc + s + 1) * h];
                for d in 0..h {
                    collapsed[d] += src[d] * inv_hc;
                }
            }
            rms_norm_vec(
                &collapsed,
                &self.final_norm_weight,
                self.config.rms_norm_eps,
                &mut normed,
            );
            let mut logits = vec![0.0f32; self.config.vocab_size];
            matvec(&self.lm_head, self.config.vocab_size, h, &normed, &mut logits);
            self.lm_head_invocations.fetch_add(1, Ordering::Relaxed);
            token_logits.push(logits);
        }

        let mut tapped_hidden_states = Vec::with_capacity(target_tap_layers.len());
        for &layer_idx in target_tap_layers {
            if let Some(h_vec) = tapped_map.remove(&layer_idx) {
                tapped_hidden_states.push(h_vec);
            }
        }

        Ok(ForwardPassResult {
            token_logits,
            tapped_hidden_states,
        })
    }
}
