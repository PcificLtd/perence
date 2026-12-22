use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_void};

#[cfg(feature = "cuda")]
use std::ffi::CString;

use anyhow::{Context, Result, bail, ensure};
use zeroize::Zeroizing;

use crate::cache::{L2ArenaPlanner, L2DeviceLimits};
use crate::contracts::{
    DcpPartial, DeviceInfo, ForwardBackend, GdpSlotHandle, ImageInput, KvPageHandle, KvPageWindow,
    PrefillSequence, SamplingRequest, TokenEvent, VisionEmbeddingOverride, VisionPatchBatch,
};
#[cfg(feature = "cuda")]
use crate::cuda_ffi::{H200DeviceInfoRaw, h200_query_device_info};
use crate::model_config::{
    DEFAULT_MAX_VIRTUAL_SLOTS, DEFAULT_WORKSPACE_BYTES, DraftKvPrecision, HIDDEN, KvDtype,
    MAX_MTP_DEPTH, MAX_POS, MODEL_ID, MTP_DEPTH, PAGE_TOKENS, ParallelMode, PrecisionProfile,
    TensorGroup, VISION_MAX_SIZE, VISION_MERGE, VISION_PATCH, VOCAB, VramBudget,
};
#[cfg(feature = "cuda")]
use crate::mxfp4::Sharding;
use crate::mxfp4::{
    Fp8ScaleMode, TargetDtype, TensorFamily, classify_tensor_name, fp8_scale_mode, target_dtype,
};
use crate::ncbin::{
    NCBIN_VERSION, NcbinManifest, Section, expected_byte_len, expected_scale_len_for,
};
#[cfg(feature = "cuda")]
use crate::preflight::clamp_l2_readback;

pub const FLASH422B_CORE_ENTRIES: usize = 38_220;
pub const FLASH422B_MTP_ENTRIES: usize = 1_048;
pub const FLASH422B_VISION_ENTRIES: usize = 276;
pub const FLASH422B_HYBRID_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flash422bStatus {
    Ok = 0,
    Invalid = 1,
    Cuda = 2,
    Unsupported = 3,
    Incomplete = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flash422bDtype {
    Bf16 = 0,
    F32 = 1,
    Fp8E4M3 = 2,
    Mxfp4E2M1 = 3,
    E8M0 = 4,
    U8 = 5,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flash422bParallelMode {
    Tp2 = 0,
    Dcp2 = 1,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flash422bSharding {
    Replicated = 0,
    Rows = 1,
    Cols = 2,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Flash422bIpcExport {
    pub data_handle: [u8; 64],
    pub doorbell_handle: [u8; 64],
}

impl Default for Flash422bIpcExport {
    fn default() -> Self {
        Self {
            data_handle: [0u8; 64],
            doorbell_handle: [0u8; 64],
        }
    }
}

#[cfg(feature = "cuda")]
#[repr(C)]
struct Flash422bPrompt {
    pages: *const u64,
    page_count: usize,
    tokens: *const u32,
    token_count: usize,
    generation: u64,
    slot: u32,
}

#[repr(C)]
pub struct Flash422bEngine {
    pub _private: [u8; 0],
}

pub const FLASH422B_OK: Flash422bStatus = Flash422bStatus::Ok;
pub const FLASH422B_ERR_INVALID: Flash422bStatus = Flash422bStatus::Invalid;
pub const FLASH422B_ERR_CUDA: Flash422bStatus = Flash422bStatus::Cuda;
pub const FLASH422B_ERR_UNSUPPORTED: Flash422bStatus = Flash422bStatus::Unsupported;
pub const FLASH422B_ERR_INCOMPLETE: Flash422bStatus = Flash422bStatus::Incomplete;
pub const FLASH422B_BF16: u32 = Flash422bDtype::Bf16 as u32;
pub const FLASH422B_F32: u32 = Flash422bDtype::F32 as u32;
pub const FLASH422B_FP8_E4M3: u32 = Flash422bDtype::Fp8E4M3 as u32;
pub const FLASH422B_MXFP4_E2M1: u32 = Flash422bDtype::Mxfp4E2M1 as u32;
pub const FLASH422B_E8M0: u32 = Flash422bDtype::E8M0 as u32;
pub const FLASH422B_U8: u32 = Flash422bDtype::U8 as u32;
pub const FLASH422B_TP2: u32 = Flash422bParallelMode::Tp2 as u32;
pub const FLASH422B_DCP2: u32 = Flash422bParallelMode::Dcp2 as u32;
pub const FLASH422B_REPLICATED: u32 = Flash422bSharding::Replicated as u32;
pub const FLASH422B_ROWS: u32 = Flash422bSharding::Rows as u32;
pub const FLASH422B_COLS: u32 = Flash422bSharding::Cols as u32;

#[repr(C)]
pub struct Flash422bTensorDesc {
    pub name: *const c_char,
    pub data: *const c_void,
    pub scales: *const c_void,
    pub byte_len: u64,
    pub scale_byte_len: u64,
    pub shape: [u64; 4],
    pub shape_count: u32,
    pub dtype: u32,
    pub sharding: u32,
    pub scale_mode: u32,
}

#[repr(C)]
pub struct Flash422bRankWeights {
    pub entries: *const Flash422bTensorDesc,
    pub count: usize,
    pub rank: u32,
    pub mode: u32,
    pub world_size: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct Flash422bPeerView {
    pub input: *const c_void,
    pub output: *mut c_void,
    pub doorbell: *mut u32,
}

#[repr(C)]
pub struct Flash422bConfig {
    pub device: i32,
    pub rank: i32,
    pub peer: i32,
    pub mode: u32,
    pub kv_dtype: u32,
    pub draft_kv_dtype: u32,
    pub max_virtual_slots: u32,
    pub hot_slots: u32,
    pub max_pages: u32,
    pub max_context: u32,
    pub page_tokens: u32,
    pub max_batch_tokens: u32,
    pub mtp_depth: u32,
    pub mtp_max_batch_seqs: u32,
    pub bootstrap_group: u32,
    pub workspace_bytes: u64,
    pub max_host_swap_bytes: u64,
    pub stream: *mut c_void,
    pub collective: *mut c_void,
    pub peer_view: Flash422bPeerView,
    pub local_doorbell: *mut u32,
    pub token_doorbell: *mut u32,
    pub physical_l2_bytes: u64,
    pub persisting_l2_max_bytes: u64,
    pub access_policy_max_window_bytes: u64,
}

#[repr(C)]
#[derive(Default)]
pub struct Flash422bL2Readback {
    pub physical_l2_bytes: u64,
    pub persisting_l2_limit_bytes: u64,
    pub access_policy_window_bytes: u64,
}

#[repr(C)]
pub struct Flash422bPartialView {
    pub indices: *mut u32,
    pub scores: *mut f32,
    pub output: *mut f32,
    pub max_logits: *mut f32,
    pub log_sum_exps: *mut f32,
    pub count: u32,
    pub capacity: u32,
    pub heads: u32,
    pub dim: u32,
    pub sequence_lse: f32,
    pub token: u32,
    pub logprob: f32,
    pub has_token: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct Flash422bSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub step: u64,
    pub mask: *const u64,
    pub mask_words: usize,
    pub greedy: u32,
    pub domain: u32,
    pub retire_draft: u32,
}

fn native_sampling(request: &SamplingRequest) -> Result<Flash422bSampling> {
    if let Some(mask) = &request.mask {
        ensure!(
            mask.len() == VOCAB.div_ceil(64),
            "grammar mask word count mismatch"
        );
    }
    Ok(Flash422bSampling {
        temperature: request.temperature,
        top_p: request.top_p,
        min_p: request.min_p,
        seed: request.seed,
        step: request.step,
        mask: request
            .mask
            .as_ref()
            .map_or(std::ptr::null(), |mask| mask.as_ptr()),
        mask_words: request.mask.as_ref().map_or(0, |mask| mask.len()),
        greedy: u32::from(request.greedy),
        domain: 0,
        retire_draft: 0,
    })
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn flash422b_create(
        config: *const Flash422bConfig,
        out: *mut *mut Flash422bEngine,
    ) -> Flash422bStatus;
    fn flash422b_destroy(engine: *mut Flash422bEngine) -> Flash422bStatus;
    fn flash422b_l2_readback(
        engine: *mut Flash422bEngine,
        out: *mut Flash422bL2Readback,
    ) -> Flash422bStatus;
    fn flash422b_set_l2_cap(
        engine: *mut Flash422bEngine,
        persisting_cap_bytes: u64,
    ) -> Flash422bStatus;
    fn flash422b_bind_peer_ipc(
        engine: *mut Flash422bEngine,
        peer_view: *const Flash422bPeerView,
        local_doorbell: *mut u32,
    ) -> Flash422bStatus;
    fn flash422b_export_peer_ipc(
        engine: *mut Flash422bEngine,
        out: *mut Flash422bIpcExport,
    ) -> Flash422bStatus;
    fn flash422b_open_peer_ipc(
        engine: *mut Flash422bEngine,
        peer_export: *const Flash422bIpcExport,
    ) -> Flash422bStatus;
    fn flash422b_set_green_ctx_split(
        engine: *mut Flash422bEngine,
        decode_sm_count: u32,
        prefill_sm_count: u32,
    ) -> Flash422bStatus;
    fn flash422b_decode_graph_capture(
        engine: *mut Flash422bEngine,
        slot: u32,
        page: u64,
        generation: u64,
        token: u32,
    ) -> Flash422bStatus;
    fn flash422b_decode_graph_launch(
        engine: *mut Flash422bEngine,
        slot: u32,
        page: u64,
        generation: u64,
        token: u32,
        next_token: *mut u32,
        logprob: *mut f32,
    ) -> Flash422bStatus;
    fn flash422b_bind_rank(
        engine: *mut Flash422bEngine,
        weights: *const Flash422bRankWeights,
    ) -> Flash422bStatus;
    fn flash422b_bind_mtp(
        engine: *mut Flash422bEngine,
        weights: *const Flash422bRankWeights,
    ) -> Flash422bStatus;
    fn flash422b_bind_vision(
        engine: *mut Flash422bEngine,
        weights: *const Flash422bRankWeights,
    ) -> Flash422bStatus;
    pub fn flash422b_prefill(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        pages: *const u64,
        page_count: usize,
        tokens: *const u32,
        token_count: usize,
        embedding_positions: *const u32,
        embedding_values: *const u16,
        embedding_count: usize,
    ) -> Flash422bStatus;
    fn flash422b_prefill_batch(
        engine: *mut Flash422bEngine,
        prompts: *const Flash422bPrompt,
        count: usize,
    ) -> Flash422bStatus;
    fn flash422b_prefill_ex(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        pages: *const u64,
        page_count: usize,
        tokens: *const u32,
        token_count: usize,
        embedding_positions: *const u32,
        embedding_values: *const u16,
        embedding_count: usize,
        emit_logits: u32,
    ) -> Flash422bStatus;
    pub fn flash422b_decode(
        engine: *mut Flash422bEngine,
        slot: u32,
        page: u64,
        generation: u64,
        token: u32,
        next_token: *mut u32,
        logprob: *mut f32,
    ) -> Flash422bStatus;
    fn flash422b_advance_token(
        engine: *mut Flash422bEngine,
        slot: u32,
        page: u64,
        generation: u64,
        token: u32,
    ) -> Flash422bStatus;
    fn flash422b_advance_with_draft(
        engine: *mut Flash422bEngine,
        slot: u32,
        page: u64,
        generation: u64,
        token: u32,
    ) -> Flash422bStatus;
    fn flash422b_sample_current(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        next_token: *mut u32,
        logprob: *mut f32,
    ) -> Flash422bStatus;
    fn flash422b_sample_current_with(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        sampling: *const Flash422bSampling,
        next_token: *mut u32,
        logprob: *mut f32,
    ) -> Flash422bStatus;
    fn flash422b_sample_host_current_with(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        logits: *const f32,
        logit_count: usize,
        sampling: *const Flash422bSampling,
        next_token: *mut u32,
        logprob: *mut f32,
    ) -> Flash422bStatus;
    fn flash422b_sample_current_partial(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        partial: *mut Flash422bPartialView,
    ) -> Flash422bStatus;
    fn flash422b_sample_current_partial_with(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        sampling: *const Flash422bSampling,
        partial: *mut Flash422bPartialView,
    ) -> Flash422bStatus;
    fn flash422b_commit_current(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        token: u32,
        logprob: f32,
    ) -> Flash422bStatus;
    fn flash422b_mtp(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        pages: *const u64,
        page_count: usize,
        depth: u8,
        tokens: *mut u32,
        token_count: *mut usize,
    ) -> Flash422bStatus;
    fn flash422b_decode_batch(
        engine: *mut Flash422bEngine,
        slots: *const u32,
        pages: *const u64,
        generations: *const u64,
        tokens: *const u32,
        count: usize,
        next_tokens: *mut u32,
        logprobs: *mut f32,
    ) -> Flash422bStatus;
    fn flash422b_decode_batch_sampled(
        engine: *mut Flash422bEngine,
        slots: *const u32,
        pages: *const u64,
        generations: *const u64,
        tokens: *const u32,
        samplings: *const Flash422bSampling,
        count: usize,
        next_tokens: *mut u32,
        logprobs: *mut f32,
    ) -> Flash422bStatus;
    fn flash422b_mtp_batch(
        engine: *mut Flash422bEngine,
        slots: *const u32,
        generations: *const u64,
        pages: *const *const u64,
        page_counts: *const usize,
        depths: *const u8,
        samplings: *const Flash422bSampling,
        count: usize,
        out_tokens: *mut u32,
        out_logprobs: *mut f32,
        out_stride: usize,
        out_counts: *mut usize,
    ) -> Flash422bStatus;
    fn flash422b_verify_drafts_with(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        pages: *const u64,
        page_count: usize,
        drafts: *const u32,
        draft_count: usize,
        sampling: *const Flash422bSampling,
        out_tokens: *mut u32,
        out_logprobs: *mut f32,
        out_count: *mut usize,
    ) -> Flash422bStatus;
    fn flash422b_verify_drafts_batch(
        engine: *mut Flash422bEngine,
        slots: *const u32,
        generations: *const u64,
        pages: *const *const u64,
        page_counts: *const usize,
        drafts: *const *const u32,
        draft_counts: *const usize,
        samplings: *const Flash422bSampling,
        count: usize,
        out_tokens: *mut u32,
        out_logprobs: *mut f32,
        out_stride: usize,
        out_counts: *mut usize,
    ) -> Flash422bStatus;
    pub fn flash422b_decode_partial(
        engine: *mut Flash422bEngine,
        slot: u32,
        page: u64,
        generation: u64,
        token: u32,
        partial: *mut Flash422bPartialView,
    ) -> Flash422bStatus;
    fn flash422b_dcp2_logits_combine(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        left_scores: *const f32,
        left_lse: f32,
        right_scores: *const f32,
        right_lse: f32,
        sampling: *const Flash422bSampling,
        token_out: *mut u32,
        logprob_out: *mut f32,
        sequence_lse_out: *mut f32,
    ) -> Flash422bStatus;
    fn flash422b_mtp_with(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        pages: *const u64,
        page_count: usize,
        depth: u8,
        sampling: *const Flash422bSampling,
        tokens: *mut u32,
        logprobs: *mut f32,
        token_count: *mut usize,
    ) -> Flash422bStatus;
    fn flash422b_snapshot_state(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        out: *mut u8,
        capacity: usize,
        out_bytes: *mut usize,
    ) -> Flash422bStatus;
    fn flash422b_restore_state(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        pages: *const u64,
        page_count: usize,
        data: *const u8,
        bytes: usize,
    ) -> Flash422bStatus;
    fn flash422b_restore_state_resident(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        pages: *const u64,
        page_count: usize,
        data: *const u8,
        bytes: usize,
    ) -> Flash422bStatus;
    fn flash422b_verify_state(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
        pages: *const u64,
        page_count: usize,
        data: *const u8,
        bytes: usize,
    ) -> Flash422bStatus;
    fn flash422b_swap_slot_out(engine: *mut Flash422bEngine, slot: u32) -> Flash422bStatus;
    fn flash422b_swap_slot_in(
        engine: *mut Flash422bEngine,
        slot: u32,
        hot_slot: u32,
    ) -> Flash422bStatus;
    fn flash422b_scrub_slot(
        engine: *mut Flash422bEngine,
        slot: u32,
        generation: u64,
    ) -> Flash422bStatus;
    fn flash422b_scrub_slots(
        engine: *mut Flash422bEngine,
        slots: *const u32,
        generations: *const u64,
        count: usize,
    ) -> Flash422bStatus;
    pub fn flash422b_bind_token_doorbell(
        engine: *mut Flash422bEngine,
        mapped_ptr: *mut u32,
    ) -> Flash422bStatus;
    fn flash422b_vision_encode(
        engine: *mut Flash422bEngine,
        patches: *const u16,
        positions: *const u32,
        patch_count: usize,
        output: *mut u16,
    ) -> Flash422bStatus;
    fn flash422b_scrub_vision(engine: *mut Flash422bEngine) -> Flash422bStatus;
    fn flash422b_synchronize(engine: *mut Flash422bEngine) -> Flash422bStatus;
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExpectedTensor {
    name: String,
    shape: Vec<u64>,
}

fn add(specs: &mut Vec<ExpectedTensor>, name: String, shape: &[u64]) {
    specs.push(ExpectedTensor {
        name,
        shape: shape.to_vec(),
    });
}

fn connection(specs: &mut Vec<ExpectedTensor>, prefix: &str) {
    add(
        specs,
        format!("{prefix}_connection.reader.read_logit"),
        &[3],
    );
    add(
        specs,
        format!("{prefix}_connection.writer.write_logit"),
        &[3],
    );
    add(
        specs,
        format!("{prefix}_connection.writer.discount.retention_logit"),
        &[3],
    );
}

fn attention_norm(specs: &mut Vec<ExpectedTensor>, sublayer: usize) {
    let prefix = format!("layers.{sublayer}");
    add(
        specs,
        format!("{prefix}.attention_norm.weight"),
        &[HIDDEN as u64],
    );
    connection(specs, &format!("{prefix}.attention"));
}

fn ffn_norm(specs: &mut Vec<ExpectedTensor>, sublayer: usize) {
    let prefix = format!("layers.{sublayer}");
    add(specs, format!("{prefix}.ffn_norm.weight"), &[HIDDEN as u64]);
    connection(specs, &format!("{prefix}.ffn"));
}

fn gdp(specs: &mut Vec<ExpectedTensor>, sublayer: usize) {
    let prefix = format!("layers.{sublayer}.attention");
    attention_norm(specs, sublayer);
    for (name, shape) in [
        ("wq.weight", vec![5_120, HIDDEN as u64]),
        ("wk.weight", vec![15_360, HIDDEN as u64]),
        ("wv.weight", vec![7_680, HIDDEN as u64]),
        ("wo_gate.weight", vec![2_560, HIDDEN as u64]),
        ("wo.weight", vec![HIDDEN as u64, 2_560]),
        ("w_decay.weight", vec![40, HIDDEN as u64]),
        ("w_beta.weight", vec![120, HIDDEN as u64]),
        ("q_conv1d.weight", vec![5_120, 4]),
        ("k_conv1d.weight", vec![15_360, 4]),
        ("v_conv1d.weight", vec![7_680, 4]),
        ("decay.A_log", vec![40]),
        ("decay.dt_bias", vec![40]),
        ("o_norm.weight", vec![2_560]),
    ] {
        add(specs, format!("{prefix}.{name}"), &shape);
    }
}

fn indexer(specs: &mut Vec<ExpectedTensor>, prefix: &str) {
    for name in ["q_input_norm.weight", "q_input_norm.bias"] {
        add(specs, format!("{prefix}.indexer.{name}"), &[HIDDEN as u64]);
    }
    for name in ["k_norm.weight", "k_norm.bias"] {
        add(specs, format!("{prefix}.indexer.{name}"), &[128]);
    }
    add(
        specs,
        format!("{prefix}.indexer.wq_b.weight"),
        &[1_024, HIDDEN as u64],
    );
    add(
        specs,
        format!("{prefix}.indexer.wk.weight"),
        &[128, HIDDEN as u64],
    );
    add(
        specs,
        format!("{prefix}.indexer.weights_proj.weight"),
        &[8, HIDDEN as u64],
    );
}

fn sparse(specs: &mut Vec<ExpectedTensor>, sublayer: usize) {
    let prefix = format!("layers.{sublayer}.attention");
    attention_norm(specs, sublayer);
    for (name, shape) in [
        ("wq.weight", vec![8_192, HIDDEN as u64]),
        ("wk.weight", vec![256, HIDDEN as u64]),
        ("wv.weight", vec![256, HIDDEN as u64]),
        ("wo.weight", vec![HIDDEN as u64, 8_192]),
    ] {
        add(specs, format!("{prefix}.{name}"), &shape);
    }
    indexer(specs, &prefix);
}

fn experts(specs: &mut Vec<ExpectedTensor>, prefix: &str) {
    for expert in 0..512 {
        add(
            specs,
            format!("{prefix}.experts.{expert}.w1.weight"),
            &[7_168, 1_536],
        );
        add(
            specs,
            format!("{prefix}.experts.{expert}.w2.weight"),
            &[1_536, 7_168],
        );
    }
}

fn moe(specs: &mut Vec<ExpectedTensor>, sublayer: usize) {
    let prefix = format!("layers.{sublayer}");
    ffn_norm(specs, sublayer);
    add(
        specs,
        format!("{prefix}.gate.weight"),
        &[512, HIDDEN as u64],
    );
    add(specs, format!("{prefix}.router_biases"), &[512]);
    add(
        specs,
        format!("{prefix}.routed_expert_down_proj.weight"),
        &[1_536, HIDDEN as u64],
    );
    add(
        specs,
        format!("{prefix}.routed_expert_up_proj.weight"),
        &[HIDDEN as u64, 1_536],
    );
    add(
        specs,
        format!("{prefix}.routed_expert_norm.weight"),
        &[1_536],
    );
    add(
        specs,
        format!("{prefix}.shortcut_moe_pre_norm.weight"),
        &[HIDDEN as u64],
    );
    add(
        specs,
        format!("{prefix}.shortcut_moe_reader.read_logit"),
        &[3],
    );
    add(
        specs,
        format!("{prefix}.shared_experts.w1.weight"),
        &[7_168, HIDDEN as u64],
    );
    add(
        specs,
        format!("{prefix}.shared_experts.w2.weight"),
        &[HIDDEN as u64, 7_168],
    );
    experts(specs, &prefix);
}

fn dense(specs: &mut Vec<ExpectedTensor>, sublayer: usize) {
    let prefix = format!("layers.{sublayer}");
    ffn_norm(specs, sublayer);
    add(
        specs,
        format!("{prefix}.ffn.ffn.w1.weight"),
        &[22_528, HIDDEN as u64],
    );
    add(
        specs,
        format!("{prefix}.ffn.ffn.w2.weight"),
        &[HIDDEN as u64, 22_528],
    );
}

fn core_specs() -> Vec<ExpectedTensor> {
    let mut specs = Vec::with_capacity(FLASH422B_CORE_ENTRIES);
    add(
        &mut specs,
        "tok_embeddings.weight".into(),
        &[262_144, HIDDEN as u64],
    );
    add(
        &mut specs,
        "output.weight".into(),
        &[262_144, HIDDEN as u64],
    );
    add(&mut specs, "norm.weight".into(), &[HIDDEN as u64]);
    add(&mut specs, "wide_residual_readout.read_logit".into(), &[3]);
    for (sublayer, symbol) in FLASH422B_HYBRID_PATTERN.chars().enumerate() {
        match symbol {
            'M' => gdp(&mut specs, sublayer),
            '*' => sparse(&mut specs, sublayer),
            'E' => moe(
                &mut specs,
                sublayer.checked_sub(1).expect("MoE follows mixer"),
            ),
            '-' => dense(&mut specs, sublayer),
            _ => unreachable!(),
        }
    }
    specs
}

fn mtp_specs() -> Vec<ExpectedTensor> {
    let mut specs = Vec::with_capacity(FLASH422B_MTP_ENTRIES);
    add(
        &mut specs,
        "mtp_linear.weight".into(),
        &[HIDDEN as u64, 2 * HIDDEN as u64],
    );
    for name in ["mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight"] {
        add(&mut specs, name.into(), &[HIDDEN as u64]);
    }
    let prefix = "mtp_layers.0";
    add(
        &mut specs,
        format!("{prefix}.attention_norm.weight"),
        &[HIDDEN as u64],
    );
    add(
        &mut specs,
        format!("{prefix}.ffn_norm.weight"),
        &[HIDDEN as u64],
    );
    for (name, shape) in [
        ("wq.weight", vec![8_192, HIDDEN as u64]),
        ("wk.weight", vec![256, HIDDEN as u64]),
        ("wv.weight", vec![256, HIDDEN as u64]),
        ("wo.weight", vec![HIDDEN as u64, 8_192]),
    ] {
        add(&mut specs, format!("{prefix}.attention.{name}"), &shape);
    }
    indexer(&mut specs, &format!("{prefix}.attention"));
    add(
        &mut specs,
        format!("{prefix}.gate.weight"),
        &[512, HIDDEN as u64],
    );
    add(&mut specs, format!("{prefix}.router_biases"), &[512]);
    add(
        &mut specs,
        format!("{prefix}.routed_expert_down_proj.weight"),
        &[1_536, HIDDEN as u64],
    );
    add(
        &mut specs,
        format!("{prefix}.routed_expert_up_proj.weight"),
        &[HIDDEN as u64, 1_536],
    );
    add(
        &mut specs,
        format!("{prefix}.routed_expert_norm.weight"),
        &[1_536],
    );
    add(
        &mut specs,
        format!("{prefix}.shared_experts.w1.weight"),
        &[7_168, HIDDEN as u64],
    );
    add(
        &mut specs,
        format!("{prefix}.shared_experts.w2.weight"),
        &[HIDDEN as u64, 7_168],
    );
    experts(&mut specs, prefix);
    specs
}

fn vision_specs() -> Vec<ExpectedTensor> {
    let mut specs = Vec::with_capacity(FLASH422B_VISION_ENTRIES);
    add(
        &mut specs,
        "vision_encoder.patch_conv.weight".into(),
        &[2_048, 3, 14, 14],
    );
    add(&mut specs, "vision_encoder.ln_pre.weight".into(), &[2_048]);
    for layer in 0..30 {
        let prefix = format!("vision_encoder.transformer.layers.{layer}");
        for name in ["wq", "wk", "wv", "wo"] {
            add(
                &mut specs,
                format!("{prefix}.attention.{name}.weight"),
                &[2_048, 2_048],
            );
        }
        for (name, shape) in [
            ("w1", vec![6_144, 2_048]),
            ("w2", vec![2_048, 6_144]),
            ("w3", vec![6_144, 2_048]),
        ] {
            add(
                &mut specs,
                format!("{prefix}.feed_forward.{name}.weight"),
                &shape,
            );
        }
        for name in ["attention_norm", "ffn_norm"] {
            add(&mut specs, format!("{prefix}.{name}.weight"), &[2_048]);
        }
    }
    add(&mut specs, "pre_mm_projector_norm.weight".into(), &[2_048]);
    add(
        &mut specs,
        "patch_merger.merging_layer.weight".into(),
        &[2_048, 8_192],
    );
    add(
        &mut specs,
        "vision_language_adapter.w_in.weight".into(),
        &[HIDDEN as u64, 2_048],
    );
    add(
        &mut specs,
        "vision_language_adapter.w_out.weight".into(),
        &[HIDDEN as u64, HIDDEN as u64],
    );
    specs
}

fn expected_specs(group: TensorGroup) -> Vec<ExpectedTensor> {
    match group {
        TensorGroup::Core => core_specs(),
        TensorGroup::Mtp => mtp_specs(),
        TensorGroup::Vision => vision_specs(),
    }
}

fn expected_count(group: TensorGroup) -> usize {
    match group {
        TensorGroup::Core => FLASH422B_CORE_ENTRIES,
        TensorGroup::Mtp => FLASH422B_MTP_ENTRIES,
        TensorGroup::Vision => FLASH422B_VISION_ENTRIES,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlashTensorView {
    pub data_address: usize,
    pub scale_address: Option<usize>,
    pub shape: Vec<u64>,
    pub dtype: TargetDtype,
    pub byte_len: u64,
    pub scale_byte_len: u64,
    pub scale_mode: Fp8ScaleMode,
}

impl FlashTensorView {
    pub const fn data_address(&self) -> usize {
        self.data_address
    }

    pub const fn scale_address(&self) -> Option<usize> {
        self.scale_address
    }

    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    pub const fn dtype(&self) -> TargetDtype {
        self.dtype
    }

    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    pub const fn scale_byte_len(&self) -> u64 {
        self.scale_byte_len
    }

    pub const fn scale_mode(&self) -> Fp8ScaleMode {
        self.scale_mode
    }
}

#[derive(Debug, Clone)]
pub struct FlashTensorTable {
    entries: HashMap<String, FlashTensorView>,
    rank: u32,
    world_size: u32,
    mode: ParallelMode,
    group: TensorGroup,
}

impl FlashTensorTable {
    pub fn bind_core(manifest: &NcbinManifest, base_address: usize) -> Result<Self> {
        Self::bind(manifest, base_address, TensorGroup::Core)
    }

    pub fn bind_mtp(manifest: &NcbinManifest, base_address: usize) -> Result<Self> {
        Self::bind(manifest, base_address, TensorGroup::Mtp)
    }

    pub fn bind_vision(manifest: &NcbinManifest, base_address: usize) -> Result<Self> {
        Self::bind(manifest, base_address, TensorGroup::Vision)
    }

    fn bind(manifest: &NcbinManifest, base_address: usize, group: TensorGroup) -> Result<Self> {
        ensure!(
            base_address != 0 && base_address.is_multiple_of(256),
            "tensor base address must be nonzero and 256-byte aligned"
        );
        ensure!(
            manifest.format_version == NCBIN_VERSION,
            "unsupported tensor manifest version"
        );
        ensure!(
            manifest.model_id == MODEL_ID,
            "tensor manifest model mismatch"
        );
        ensure!(
            manifest.rank < manifest.world_size,
            "tensor manifest rank is outside the world"
        );
        ensure!(
            manifest.world_size == 1 || manifest.world_size == 2,
            "only one-way and two-way tensor manifests are supported"
        );
        if group == TensorGroup::Vision {
            ensure!(
                matches!(manifest.section, Section::Vision | Section::Combined),
                "vision binder received the wrong manifest section"
            );
        } else {
            ensure!(
                manifest.world_size == 2,
                "core and MTP manifests require two ranks"
            );
            let valid_section = match group {
                TensorGroup::Core => manifest.section == Section::Main,
                TensorGroup::Mtp => manifest.section == Section::Mtp,
                TensorGroup::Vision => false,
            };
            ensure!(
                valid_section || manifest.section == Section::Combined,
                "tensor binder received the wrong manifest section"
            );
        }
        let payload_end = manifest
            .payload_offset
            .checked_add(manifest.payload_byte_len)
            .context("manifest payload range overflow")?;
        let specs = expected_specs(group);
        ensure!(
            specs.len() == expected_count(group),
            "tensor census mismatch: {} != {}",
            specs.len(),
            expected_count(group)
        );
        let expected = specs
            .iter()
            .map(|spec| (spec.name.as_str(), spec))
            .collect::<HashMap<_, _>>();
        let mut entries = HashMap::with_capacity(specs.len());
        let mut names = HashSet::with_capacity(manifest.entries.len());
        let mut intervals = Vec::with_capacity(manifest.entries.len() * 2);
        for entry in &manifest.entries {
            ensure!(
                names.insert(entry.name.as_str()),
                "duplicate tensor {}",
                entry.name
            );
            let classification = classify_tensor_name(&entry.name);
            ensure!(
                classification.family != TensorFamily::Unknown,
                "unknown tensor {}",
                entry.name
            );
            ensure!(
                entry.family == classification.family && entry.tensor_group == classification.group,
                "tensor family or group mismatch for {}",
                entry.name
            );
            if classification.group != group {
                continue;
            }
            let spec = expected
                .get(entry.name.as_str())
                .ok_or_else(|| anyhow::anyhow!("unknown tensor {}", entry.name))?;
            let dtype = target_dtype(classification.family, manifest.precision_profile);
            ensure!(entry.dtype == dtype, "dtype mismatch for {}", entry.name);
            let shape = crate::preflight::TensorShard::new(
                &spec.shape,
                classification.sharding,
                manifest.rank,
                manifest.world_size,
            )?
            .shape;
            ensure!(entry.shape == shape, "shape mismatch for {}", entry.name);
            let byte_len = expected_byte_len(dtype, &shape)?;
            ensure!(
                entry.byte_len == byte_len,
                "byte length mismatch for {}",
                entry.name
            );
            let scale_mode = fp8_scale_mode(classification.family, manifest.precision_profile);
            let scale_len = expected_scale_len_for(dtype, &shape, scale_mode)?;
            ensure!(
                entry.scale_byte_len == scale_len,
                "scale length mismatch for {}",
                entry.name
            );
            ensure!(
                entry.scale_offset.is_some() == scale_len.is_some(),
                "scale offset mismatch for {}",
                entry.name
            );
            let data_address = bind_region(
                base_address,
                manifest.payload_offset,
                payload_end,
                entry.offset,
                entry.byte_len,
                &entry.name,
            )?;
            intervals.push((entry.offset, entry.offset + entry.byte_len));
            let scale_address = match (entry.scale_offset, entry.scale_byte_len) {
                (Some(offset), Some(length)) => {
                    let address = bind_region(
                        base_address,
                        manifest.payload_offset,
                        payload_end,
                        offset,
                        length,
                        &entry.name,
                    )?;
                    intervals.push((offset, offset + length));
                    Some(address)
                }
                (None, None) => None,
                _ => bail!("incomplete scale range for {}", entry.name),
            };
            let previous = entries.insert(
                entry.name.clone(),
                FlashTensorView {
                    data_address,
                    scale_address,
                    shape: entry.shape.clone(),
                    dtype,
                    byte_len: entry.byte_len,
                    scale_byte_len: entry.scale_byte_len.unwrap_or(0),
                    scale_mode: if dtype == TargetDtype::Fp8E4M3 {
                        scale_mode
                    } else {
                        Fp8ScaleMode::None
                    },
                },
            );
            ensure!(previous.is_none(), "duplicate tensor {}", entry.name);
        }
        ensure!(
            entries.len() == specs.len(),
            "missing tensors for {} group",
            group.as_str()
        );
        for name in expected.keys() {
            ensure!(entries.contains_key(*name), "missing tensor {name}");
        }
        intervals.sort_unstable();
        for pair in intervals.windows(2) {
            ensure!(pair[0].1 <= pair[1].0, "overlapping tensor payload ranges");
        }
        Ok(Self {
            entries,
            rank: manifest.rank,
            world_size: manifest.world_size,
            mode: manifest.parallel_mode,
            group,
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub const fn rank(&self) -> u32 {
        self.rank
    }

    pub const fn world_size(&self) -> u32 {
        self.world_size
    }

    pub const fn mode(&self) -> ParallelMode {
        self.mode
    }

    pub const fn group(&self) -> TensorGroup {
        self.group
    }

    pub fn get(&self, name: &str) -> Option<&FlashTensorView> {
        self.entries.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &FlashTensorView)> {
        self.entries
            .iter()
            .map(|(name, view)| (name.as_str(), view))
    }
}

fn bind_region(
    base_address: usize,
    payload_offset: u64,
    payload_end: u64,
    offset: u64,
    byte_len: u64,
    name: &str,
) -> Result<usize> {
    ensure!(
        offset >= payload_offset,
        "tensor {name} precedes the payload"
    );
    ensure!(offset.is_multiple_of(256), "tensor {name} is not aligned");
    ensure!(
        payload_offset.is_multiple_of(256),
        "payload offset is not aligned"
    );
    let end = offset
        .checked_add(byte_len)
        .with_context(|| format!("tensor range overflow for {name}"))?;
    ensure!(end <= payload_end, "tensor {name} exceeds the payload");
    let relative =
        usize::try_from(offset - payload_offset).context("tensor offset does not fit usize")?;
    let address = base_address
        .checked_add(relative)
        .with_context(|| format!("tensor address overflow for {name}"))?;
    let length = usize::try_from(byte_len).context("tensor length does not fit usize")?;
    address
        .checked_add(length)
        .with_context(|| format!("tensor address range overflow for {name}"))?;
    Ok(address)
}

pub fn flash422b_gdp_state_bytes(mtp_depth: u8) -> Result<u64> {
    VramBudget::new(PrecisionProfile::Baseline, ParallelMode::Tp2).gdp_slot_bytes(mtp_depth)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Flash422bRuntimeConfig {
    pub device: i32,
    pub rank: i32,
    pub peer: i32,
    pub mode: ParallelMode,
    pub kv_dtype: KvDtype,
    pub draft_kv_dtype: DraftKvPrecision,
    pub max_virtual_slots: u32,
    pub hot_slots: u32,
    pub max_pages: u32,
    pub max_context: u32,
    pub page_tokens: u32,
    pub max_batch_tokens: u32,
    pub mtp_depth: u8,
    pub mtp_max_batch_seqs: u32,
    pub bootstrap_group: u32,
    pub workspace_bytes: u64,
    pub max_host_swap_bytes: u64,
    pub stream_address: usize,
    pub collective_address: usize,
    pub peer_input_address: usize,
    pub peer_output_address: usize,
    pub peer_doorbell_address: usize,
    pub local_doorbell_address: usize,
    pub l2_limits: Option<L2DeviceLimits>,
}

impl Default for Flash422bRuntimeConfig {
    fn default() -> Self {
        Self {
            device: 0,
            rank: 0,
            peer: 1,
            mode: ParallelMode::Tp2,
            kv_dtype: KvDtype::Fp8E4M3,
            draft_kv_dtype: DraftKvPrecision::Bf16,
            max_virtual_slots: DEFAULT_MAX_VIRTUAL_SLOTS as u32,
            hot_slots: 16,
            max_pages: (MAX_POS as u64 / PAGE_TOKENS) as u32,
            max_context: MAX_POS as u32,
            page_tokens: PAGE_TOKENS as u32,
            max_batch_tokens: 8_192,
            mtp_depth: MTP_DEPTH,
            mtp_max_batch_seqs: std::env::var("FLASH422B_MTP_MAX_BATCH_SEQS")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(16)
                .min(64),
            bootstrap_group: 0,
            workspace_bytes: DEFAULT_WORKSPACE_BYTES,
            max_host_swap_bytes: 16 * 1024 * 1024 * 1024,
            stream_address: 0,
            collective_address: 0,
            peer_input_address: 0,
            peer_output_address: 0,
            peer_doorbell_address: 0,
            local_doorbell_address: 0,
            l2_limits: None,
        }
    }
}

impl Flash422bRuntimeConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.device >= 0, "device index must be nonnegative");
        ensure!((0..2).contains(&self.rank), "rank must be zero or one");
        ensure!((0..2).contains(&self.peer), "peer must be zero or one");
        ensure!(self.rank != self.peer, "rank and peer must differ");
        let peer_addresses = [
            self.peer_input_address,
            self.peer_output_address,
            self.peer_doorbell_address,
            self.local_doorbell_address,
        ];
        let peer_any = peer_addresses.iter().any(|address| *address != 0);
        let peer_all = peer_addresses.iter().all(|address| *address != 0);
        ensure!(
            !peer_any || peer_all,
            "incomplete mapped IPC peer configuration"
        );
        ensure!(
            self.max_virtual_slots > 0 && self.max_virtual_slots <= 4_096,
            "virtual slot count must be between one and 4096"
        );
        ensure!(
            self.hot_slots > 0 && self.hot_slots <= self.max_virtual_slots,
            "hot slots must be nonzero and no greater than virtual slots"
        );
        ensure!(
            (1..=64).contains(&self.mtp_max_batch_seqs),
            "invalid MTP verification capacity"
        );
        ensure!(self.max_pages > 0, "page capacity must be nonzero");
        ensure!(
            self.max_context > 0 && self.max_context <= MAX_POS as u32,
            "invalid maximum context"
        );
        ensure!(self.page_tokens == PAGE_TOKENS as u32, "invalid page size");
        ensure!(
            self.max_batch_tokens > 0 && self.max_batch_tokens <= self.max_context,
            "invalid maximum batch token count"
        );
        ensure!(self.mtp_depth <= MAX_MTP_DEPTH, "invalid MTP depth");
        ensure!(
            self.workspace_bytes == DEFAULT_WORKSPACE_BYTES,
            "workspace must equal the native 256 MiB workspace"
        );
        let minimum_swap = flash422b_gdp_state_bytes(self.mtp_depth)?
            .checked_add(4 * HIDDEN as u64)
            .context("swap budget overflow")?;
        ensure!(
            self.max_host_swap_bytes >= minimum_swap,
            "aggregate host swap budget is too small"
        );
        if let Some(limits) = self.l2_limits {
            L2ArenaPlanner::new(limits)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn raw(&self) -> Result<Flash422bConfig> {
        let limits = self
            .l2_limits
            .context("native runtime requires preflighted L2 limits")?;
        Ok(Flash422bConfig {
            device: self.device,
            rank: self.rank,
            peer: self.peer,
            mode: parallel_mode_code(self.mode),
            kv_dtype: kv_dtype_code(self.kv_dtype),
            draft_kv_dtype: draft_dtype_code(self.draft_kv_dtype),
            max_virtual_slots: self.max_virtual_slots,
            hot_slots: self.hot_slots,
            max_pages: self.max_pages,
            max_context: self.max_context,
            page_tokens: self.page_tokens,
            max_batch_tokens: self.max_batch_tokens,
            mtp_depth: u32::from(self.mtp_depth),
            mtp_max_batch_seqs: self.mtp_max_batch_seqs,
            bootstrap_group: self.bootstrap_group,
            workspace_bytes: self.workspace_bytes,
            max_host_swap_bytes: self.max_host_swap_bytes,
            stream: self.stream_address as *mut c_void,
            collective: self.collective_address as *mut c_void,
            peer_view: Flash422bPeerView {
                input: self.peer_input_address as *const c_void,
                output: self.peer_output_address as *mut c_void,
                doorbell: self.peer_doorbell_address as *mut u32,
            },
            local_doorbell: self.local_doorbell_address as *mut u32,
            token_doorbell: std::ptr::null_mut(),
            physical_l2_bytes: limits.physical_l2_bytes,
            persisting_l2_max_bytes: limits.persisting_l2_max_bytes,
            access_policy_max_window_bytes: limits.access_policy_max_window_bytes,
        })
    }
}

#[cfg(feature = "cuda")]
const fn dtype_code(dtype: TargetDtype) -> u32 {
    match dtype {
        TargetDtype::Bf16 => FLASH422B_BF16,
        TargetDtype::F32 => FLASH422B_F32,
        TargetDtype::Fp8E4M3 => FLASH422B_FP8_E4M3,
        TargetDtype::Mxfp4E2M1 => FLASH422B_MXFP4_E2M1,
        TargetDtype::E8M0 => FLASH422B_E8M0,
        TargetDtype::U8 => FLASH422B_U8,
    }
}

#[cfg(feature = "cuda")]
const fn sharding_code(sharding: Sharding) -> u32 {
    match sharding {
        Sharding::Replicated => FLASH422B_REPLICATED,
        Sharding::Rows => FLASH422B_ROWS,
        Sharding::Cols => FLASH422B_COLS,
    }
}

#[cfg(feature = "cuda")]
const fn parallel_mode_code(mode: ParallelMode) -> u32 {
    match mode {
        ParallelMode::Tp2 => FLASH422B_TP2,
        ParallelMode::Dcp2 => FLASH422B_DCP2,
    }
}

#[cfg(feature = "cuda")]
const fn kv_dtype_code(dtype: KvDtype) -> u32 {
    match dtype {
        KvDtype::Bf16 => FLASH422B_BF16,
        KvDtype::Fp8E4M3 => FLASH422B_FP8_E4M3,
    }
}

#[cfg(feature = "cuda")]
const fn draft_dtype_code(dtype: DraftKvPrecision) -> u32 {
    match dtype {
        DraftKvPrecision::Bf16 => FLASH422B_BF16,
        DraftKvPrecision::Fp8 => FLASH422B_FP8_E4M3,
    }
}

#[cfg(feature = "cuda")]
fn check(status: Flash422bStatus) -> Result<()> {
    if status == FLASH422B_OK {
        Ok(())
    } else {
        bail!("Flash422b native call failed with status {}", status as i32)
    }
}

#[cfg(feature = "cuda")]
fn query_device(device: i32) -> Result<DeviceInfo> {
    let mut raw = H200DeviceInfoRaw::default();
    let status = unsafe { h200_query_device_info(device, &mut raw) };
    ensure!(status == 0, "CUDA device query failed with status {status}");
    let length = raw
        .name
        .iter()
        .position(|character| *character == 0)
        .unwrap_or(raw.name.len());
    let bytes = unsafe { std::slice::from_raw_parts(raw.name.as_ptr().cast::<u8>(), length) };
    Ok(DeviceInfo {
        name: String::from_utf8_lossy(bytes).into_owned(),
        compute_capability: (raw.compute_major, raw.compute_minor),
        total_memory_bytes: raw.total_memory_bytes,
        free_memory_bytes: raw.free_memory_bytes,
        sm_count: raw.sm_count,
        nvlink_peer: raw.nvlink_peer_access != 0,
        persisting_l2_max: raw.persisting_l2_max,
        green_ctx_sm_granularity: raw.green_ctx_sm_granularity,
        nvlink_peer_access: raw.nvlink_peer_access != 0,
        nvlink_multicast_capable: raw.nvlink_multicast_capable != 0,
        nvml_power_mw: (raw.nvml_power_valid != 0).then_some(raw.nvml_power_mw),
        jpeg_engine_count: raw.jpeg_engine_count,
        physical_l2_bytes: raw.physical_l2_bytes,
        access_policy_max_window_bytes: raw.access_policy_max_window_bytes,
        persisting_l2_limit_bytes: raw.persisting_l2_limit_bytes,
        access_policy_window_bytes: raw.access_policy_window_bytes,
    })
}

#[cfg(feature = "cuda")]
struct EngineHandle(*mut Flash422bEngine);

#[cfg(feature = "cuda")]
unsafe impl Send for EngineHandle {}

#[cfg(feature = "cuda")]
impl EngineHandle {
    fn close(&mut self) -> Result<()> {
        if self.0.is_null() {
            return Ok(());
        }
        let engine = std::mem::replace(&mut self.0, std::ptr::null_mut());
        check(unsafe { flash422b_destroy(engine) })
    }
}

#[cfg(feature = "cuda")]
impl Drop for EngineHandle {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(feature = "cuda")]
struct NativeWeightBundle {
    _names: Vec<CString>,
    _views: Vec<FlashTensorView>,
    descriptors: Vec<Flash422bTensorDesc>,
}

#[cfg(feature = "cuda")]
impl NativeWeightBundle {
    fn new(table: &FlashTensorTable) -> Result<Self> {
        let mut entries = table.entries.iter().collect::<Vec<_>>();
        entries.sort_unstable_by(|left, right| left.0.cmp(right.0));
        let names = entries
            .iter()
            .map(|(name, _)| {
                CString::new(name.as_str()).map_err(|_| anyhow::anyhow!("invalid tensor name"))
            })
            .collect::<Result<Vec<_>>>()?;
        let views = entries
            .iter()
            .map(|(_, view)| (*view).clone())
            .collect::<Vec<_>>();
        let descriptors = names
            .iter()
            .zip(&views)
            .map(|(name, view)| {
                ensure!(view.shape.len() <= 4, "tensor shape exceeds the C ABI");
                let mut shape = [0u64; 4];
                shape[..view.shape.len()].copy_from_slice(&view.shape);
                Ok(Flash422bTensorDesc {
                    name: name.as_ptr(),
                    data: view.data_address as *const c_void,
                    scales: view
                        .scale_address
                        .map_or(std::ptr::null(), |address| address as *const c_void),
                    byte_len: view.byte_len,
                    scale_byte_len: view.scale_byte_len,
                    shape,
                    shape_count: u32::try_from(view.shape.len())?,
                    dtype: dtype_code(view.dtype),
                    sharding: sharding_code(classify_tensor_name(name.to_str()?).sharding),
                    scale_mode: match (view.dtype, view.scale_mode) {
                        (TargetDtype::Fp8E4M3, Fp8ScaleMode::Block128x128) => 1,
                        (TargetDtype::Fp8E4M3, Fp8ScaleMode::Block32K) => 2,
                        _ => 0,
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            _names: names,
            _views: views,
            descriptors,
        })
    }

    fn weights(&self, table: &FlashTensorTable) -> Flash422bRankWeights {
        Flash422bRankWeights {
            entries: self.descriptors.as_ptr(),
            count: self.descriptors.len(),
            rank: table.rank,
            mode: parallel_mode_code(table.mode),
            world_size: table.world_size,
            reserved: 0,
        }
    }
}

pub fn flash422b_validate_tensor_table(
    config: &Flash422bRuntimeConfig,
    table: &FlashTensorTable,
    group: TensorGroup,
) -> Result<()> {
    ensure!(table.group == group, "tensor table group mismatch");
    ensure!(
        table.mode == config.mode,
        "tensor table parallel mode mismatch"
    );
    if group == TensorGroup::Vision && table.world_size == 1 {
        ensure!(table.rank == 0, "shared vision sidecar must use rank zero");
    } else {
        ensure!(table.world_size == 2, "tensor table world size mismatch");
        ensure!(
            i32::try_from(table.rank)? == config.rank,
            "tensor table rank mismatch"
        );
    }
    Ok(())
}

pub struct Flash422bRuntime {
    config: Flash422bRuntimeConfig,
    info: DeviceInfo,
    #[cfg(feature = "cuda")]
    engine: EngineHandle,
}

pub(crate) fn checkpoint_has_draft(snapshot: &[u8], position: u64) -> bool {
    const SWAP_MAGIC: u64 = 0x0046_5348_4232_3243;
    let Some(header) = snapshot.get(..32) else {
        return false;
    };
    header[..8] == SWAP_MAGIC.to_le_bytes()
        && header[16..24] == position.to_le_bytes()
        && header[24..32] == position.to_le_bytes()
}

pub(crate) trait NativePageRow {
    fn checked_ids(&self, slot: GdpSlotHandle) -> Result<Cow<'_, [u64]>>;
}

impl NativePageRow for &[KvPageHandle] {
    fn checked_ids(&self, slot: GdpSlotHandle) -> Result<Cow<'_, [u64]>> {
        ensure!(
            !self.is_empty()
                && self
                    .iter()
                    .all(|page| page.rank == slot.rank && page.generation == slot.generation),
            "page rank or generation mismatch"
        );
        Ok(Cow::Owned(self.iter().map(|page| page.page_id.0).collect()))
    }
}

impl NativePageRow for KvPageWindow {
    fn checked_ids(&self, slot: GdpSlotHandle) -> Result<Cow<'_, [u64]>> {
        self.ids_for(slot).map(Cow::Borrowed)
    }
}

struct PackedVisionRows {
    positions: Zeroizing<Vec<u32>>,
    values: Zeroizing<Vec<u16>>,
}

impl PackedVisionRows {
    fn new(token_count: usize, overrides: &[VisionEmbeddingOverride]) -> Result<Self> {
        let mut total = 0usize;
        let mut next_position = 0usize;
        for item in overrides {
            ensure!(
                !item.values.is_empty() && item.values.len().is_multiple_of(HIDDEN),
                "invalid vision embedding override length"
            );
            ensure!(
                item.token_position >= next_position,
                "vision embedding overrides overlap or are out of order"
            );
            let count = item.embedding_count();
            next_position = item
                .token_position
                .checked_add(count)
                .context("vision override range overflow")?;
            ensure!(
                next_position <= token_count && u32::try_from(next_position).is_ok(),
                "vision override exceeds prefill tokens"
            );
            total += count;
        }
        let elements = total
            .checked_mul(HIDDEN)
            .context("vision override length overflow")?;
        let mut positions = Zeroizing::new(Vec::with_capacity(total));
        let mut values = Zeroizing::new(Vec::with_capacity(elements));
        for item in overrides {
            let start = item.token_position;
            let end = start + item.embedding_count();
            positions.extend(start as u32..end as u32);
            values.extend_from_slice(&item.values);
        }
        Ok(Self { positions, values })
    }
}

impl Flash422bRuntime {
    pub fn create(config: Flash422bRuntimeConfig) -> Result<Self> {
        config.validate()?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = config;
            bail!("Flash422b native runtime is unavailable because this build lacks CUDA support")
        }
        #[cfg(feature = "cuda")]
        {
            let mut config = config;
            let requested = config
                .l2_limits
                .context("native runtime requires preflighted L2 limits")?;
            let raw = config.raw()?;
            let mut engine = std::ptr::null_mut();
            check(unsafe { flash422b_create(&raw, &mut engine) })?;
            ensure!(!engine.is_null(), "native runtime returned a null engine");
            let engine = EngineHandle(engine);
            let mut readback = Flash422bL2Readback::default();
            check(unsafe { flash422b_l2_readback(engine.0, &mut readback) })?;
            let mut info = query_device(config.device)?;
            let actual = L2DeviceLimits {
                physical_l2_bytes: readback.physical_l2_bytes,
                persisting_l2_max_bytes: readback.persisting_l2_limit_bytes,
                access_policy_max_window_bytes: if readback.access_policy_window_bytes > 0 {
                    readback.access_policy_window_bytes
                } else {
                    info.access_policy_max_window_bytes
                },
            };
            config.l2_limits = Some(clamp_l2_readback(requested, actual)?);
            info.physical_l2_bytes = actual.physical_l2_bytes;
            info.persisting_l2_limit_bytes = readback.persisting_l2_limit_bytes;
            info.access_policy_window_bytes = readback.access_policy_window_bytes;
            Ok(Self {
                config,
                info,
                engine,
            })
        }
    }

    pub fn new(config: Flash422bRuntimeConfig) -> Result<Self> {
        Self::create(config)
    }

    pub fn close(mut self) -> Result<()> {
        self.close_in_place()
    }

    pub fn close_in_place(&mut self) -> Result<()> {
        #[cfg(not(feature = "cuda"))]
        {
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            self.engine.close()
        }
    }

    pub const fn config(&self) -> &Flash422bRuntimeConfig {
        &self.config
    }

    pub fn l2_limits(&self) -> Result<L2DeviceLimits> {
        self.config
            .l2_limits
            .context("native runtime has no read back L2 limits")
    }

    #[cfg(not(feature = "cuda"))]
    fn unsupported<T>(&self) -> Result<T> {
        bail!(
            "Flash422b native execution is unavailable on device {} in this build",
            self.config.device
        )
    }

    fn validate_table(&self, table: &FlashTensorTable, group: TensorGroup) -> Result<()> {
        flash422b_validate_tensor_table(&self.config, table, group)
    }

    fn bind_table(&mut self, table: &FlashTensorTable, group: TensorGroup) -> Result<()> {
        self.validate_table(table, group)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = table;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let bundle = NativeWeightBundle::new(table)?;
            let weights = bundle.weights(table);
            let status = unsafe {
                match group {
                    TensorGroup::Core => flash422b_bind_rank(self.engine.0, &weights),
                    TensorGroup::Mtp => flash422b_bind_mtp(self.engine.0, &weights),
                    TensorGroup::Vision => flash422b_bind_vision(self.engine.0, &weights),
                }
            };
            check(status)
        }
    }

    pub fn bind_rank(&mut self, table: &FlashTensorTable) -> Result<()> {
        self.bind_table(table, TensorGroup::Core)
    }

    pub fn bind_mtp(&mut self, table: &FlashTensorTable) -> Result<()> {
        self.bind_table(table, TensorGroup::Mtp)
    }

    pub fn bind_vision(&mut self, table: &FlashTensorTable) -> Result<()> {
        self.bind_table(table, TensorGroup::Vision)
    }

    pub fn swap_slot_out(&mut self, slot: u32) -> Result<()> {
        ensure!(
            slot < self.config.max_virtual_slots,
            "virtual slot is out of range"
        );
        #[cfg(not(feature = "cuda"))]
        {
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            check(unsafe { flash422b_swap_slot_out(self.engine.0, slot) })
        }
    }

    pub fn swap_slot_in(&mut self, slot: u32, hot_slot: u32) -> Result<()> {
        ensure!(
            slot < self.config.max_virtual_slots,
            "virtual slot is out of range"
        );
        ensure!(hot_slot < self.config.hot_slots, "hot slot is out of range");
        #[cfg(not(feature = "cuda"))]
        {
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            check(unsafe { flash422b_swap_slot_in(self.engine.0, slot, hot_slot) })
        }
    }

    pub(crate) fn advance_native(
        &mut self,
        slot: GdpSlotHandle,
        page: KvPageHandle,
        token: u32,
        reprime: bool,
    ) -> Result<()> {
        self.validate_slot(slot)?;
        self.validate_pages(slot, &[page])?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (token, reprime);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let advance = if reprime {
                flash422b_advance_with_draft
            } else {
                flash422b_advance_token
            };
            check(unsafe {
                advance(
                    self.engine.0,
                    slot.slot,
                    page.page_id.0,
                    slot.generation,
                    token,
                )
            })
        }
    }

    pub(crate) fn scrub_batch_native(&mut self, handles: &[GdpSlotHandle]) -> Result<()> {
        let (slots, generations) = scrub_vectors(
            handles,
            self.config.rank as u32,
            self.config.max_virtual_slots,
        )?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slots, generations);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            check(unsafe {
                flash422b_scrub_slots(
                    self.engine.0,
                    slots.as_ptr(),
                    generations.as_ptr(),
                    slots.len(),
                )
            })
        }
    }

    pub fn scrub_slot(&mut self, slot: u32, generation: u64) -> Result<()> {
        ensure!(
            slot < self.config.max_virtual_slots,
            "virtual slot is out of range"
        );
        #[cfg(not(feature = "cuda"))]
        {
            let _ = generation;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            check(unsafe { flash422b_scrub_slot(self.engine.0, slot, generation) })
        }
    }

    pub fn prepare_vision(&mut self, images: Vec<ImageInput>) -> Result<Vec<VisionPatchBatch>> {
        crate::cuda_ffi::decode_and_patchify(images, self.config.device, self.config.stream_address)
    }

    pub fn vision_encode(&mut self, patches: &VisionPatchBatch, output: &mut [u16]) -> Result<()> {
        let result = self.vision_encode_inner(patches, output);
        let scrub = self.scrub_vision();
        match (result, scrub) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) => Err(error),
            (Ok(()), Err(error)) => Err(error),
            (Err(error), Err(scrub)) => {
                bail!("{error:#}; vision scrub failed: {scrub:#}")
            }
        }
    }

    fn vision_encode_inner(
        &mut self,
        patches: &VisionPatchBatch,
        output: &mut [u16],
    ) -> Result<()> {
        let patch_values = VISION_PATCH * VISION_PATCH * 3;
        ensure!(
            !patches.values.is_empty() && patches.values.len().is_multiple_of(patch_values),
            "invalid vision patch payload"
        );
        let patch_count = patches.values.len() / patch_values;
        let max_patches = (VISION_MAX_SIZE / VISION_PATCH).pow(2);
        ensure!(
            patch_count <= max_patches,
            "vision patch count exceeds the Pixtral grid"
        );
        ensure!(
            patches.positions.len()
                == patch_count
                    .checked_mul(2)
                    .context("vision position length overflow")?,
            "vision position count mismatch"
        );
        let merge = VISION_MERGE * VISION_MERGE;
        ensure!(
            patch_count.is_multiple_of(merge),
            "vision patch grid is not divisible by the spatial merge"
        );
        let output_len = (patch_count / merge)
            .checked_mul(HIDDEN)
            .context("vision output length overflow")?;
        ensure!(
            output_len
                == patches
                    .embedding_count()
                    .checked_mul(HIDDEN)
                    .context("vision output length overflow")?,
            "vision output geometry mismatch"
        );
        ensure!(
            output.len() >= output_len,
            "vision output buffer is too small"
        );
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (patches, output);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            check(unsafe {
                flash422b_vision_encode(
                    self.engine.0,
                    patches.values.as_ptr(),
                    patches.positions.as_ptr(),
                    patch_count,
                    output.as_mut_ptr(),
                )
            })
        }
    }

    pub fn scrub_vision(&mut self) -> Result<()> {
        #[cfg(not(feature = "cuda"))]
        {
            Ok(())
        }
        #[cfg(feature = "cuda")]
        {
            check(unsafe { flash422b_scrub_vision(self.engine.0) })
        }
    }

    pub fn set_l2_cap(&mut self, persisting_cap_bytes: u64) -> Result<()> {
        ensure!(
            persisting_cap_bytes > 0,
            "persisting L2 cap must be nonzero"
        );
        #[cfg(not(feature = "cuda"))]
        {
            let _ = persisting_cap_bytes;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            check(unsafe { flash422b_set_l2_cap(self.engine.0, persisting_cap_bytes) })
        }
    }

    pub fn bind_peer_ipc(
        &mut self,
        peer_input: usize,
        peer_output: usize,
        peer_doorbell: usize,
        local_doorbell: usize,
    ) -> Result<()> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (peer_input, peer_output, peer_doorbell, local_doorbell);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            if peer_input == 0 && peer_output == 0 && peer_doorbell == 0 {
                return check(unsafe {
                    flash422b_bind_peer_ipc(
                        self.engine.0,
                        std::ptr::null(),
                        local_doorbell as *mut u32,
                    )
                });
            }
            ensure!(
                peer_input != 0 && peer_output != 0 && peer_doorbell != 0 && local_doorbell != 0,
                "peer IPC addresses must all be nonzero or all peer addresses zero"
            );
            let view = Flash422bPeerView {
                input: peer_input as *const c_void,
                output: peer_output as *mut c_void,
                doorbell: peer_doorbell as *mut u32,
            };
            check(unsafe {
                flash422b_bind_peer_ipc(self.engine.0, &view, local_doorbell as *mut u32)
            })
        }
    }

    pub fn export_peer_ipc(&self) -> Result<Flash422bIpcExport> {
        #[cfg(not(feature = "cuda"))]
        {
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let mut exported = Flash422bIpcExport::default();
            check(unsafe { flash422b_export_peer_ipc(self.engine.0, &mut exported) })?;
            Ok(exported)
        }
    }

    pub fn open_peer_ipc(&mut self, peer_export: &Flash422bIpcExport) -> Result<()> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = peer_export;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            check(unsafe { flash422b_open_peer_ipc(self.engine.0, peer_export) })
        }
    }

    pub fn set_green_ctx_split(
        &mut self,
        decode_sm_count: u32,
        prefill_sm_count: u32,
    ) -> Result<()> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (decode_sm_count, prefill_sm_count);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            check(unsafe {
                flash422b_set_green_ctx_split(self.engine.0, decode_sm_count, prefill_sm_count)
            })
        }
    }

    pub fn decode_graph_capture(
        &mut self,
        slot: GdpSlotHandle,
        page: KvPageHandle,
        token: u32,
    ) -> Result<()> {
        self.validate_slot(slot)?;
        self.validate_pages(slot, &[page])?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = token;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            check(unsafe {
                flash422b_decode_graph_capture(
                    self.engine.0,
                    slot.slot,
                    page.page_id.0,
                    slot.generation,
                    token,
                )
            })
        }
    }

    pub fn decode_graph_launch(
        &mut self,
        slot: GdpSlotHandle,
        page: KvPageHandle,
        token: u32,
    ) -> Result<TokenEvent> {
        self.validate_slot(slot)?;
        self.validate_pages(slot, &[page])?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = token;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let mut next_token = 0u32;
            let mut logprob = 0.0f32;
            check(unsafe {
                flash422b_decode_graph_launch(
                    self.engine.0,
                    slot.slot,
                    page.page_id.0,
                    slot.generation,
                    token,
                    &mut next_token,
                    &mut logprob,
                )
            })?;
            ensure!(
                (next_token as usize) < VOCAB,
                "native graph token is outside the vocabulary"
            );
            ensure!(logprob.is_finite(), "invalid native graph logprob");
            Ok(TokenEvent::Token {
                token_id: next_token,
                text: String::new(),
                logprob: Some(logprob),
            })
        }
    }

    pub(crate) fn snapshot_len(&self, slot: GdpSlotHandle) -> Result<usize> {
        self.validate_slot(slot)?;
        #[cfg(not(feature = "cuda"))]
        {
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let mut required = 0usize;
            check(unsafe {
                flash422b_snapshot_state(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    std::ptr::null_mut(),
                    0,
                    &mut required,
                )
            })?;
            ensure!(required > 0, "native snapshot reported an empty buffer");
            Ok(required)
        }
    }

    pub(crate) fn read_snapshot_into(&self, slot: GdpSlotHandle, buffer: &mut [u8]) -> Result<()> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, buffer);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let mut written = 0usize;
            let result = check(unsafe {
                flash422b_snapshot_state(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    buffer.as_mut_ptr(),
                    buffer.len(),
                    &mut written,
                )
            });
            if let Err(error) = result {
                check(unsafe { flash422b_synchronize(self.engine.0) })?;
                return Err(error);
            }
            ensure!(
                written == buffer.len(),
                "snapshot size changed during readback"
            );
            Ok(())
        }
    }

    fn validate_slot(&self, slot: GdpSlotHandle) -> Result<()> {
        ensure!(slot.rank as i32 == self.config.rank, "slot rank mismatch");
        ensure!(
            slot.slot < self.config.max_virtual_slots,
            "slot is out of range"
        );
        Ok(())
    }

    fn validate_pages(&self, slot: GdpSlotHandle, pages: &[KvPageHandle]) -> Result<()> {
        ensure!(
            pages
                .iter()
                .all(|page| page.rank == slot.rank && page.generation == slot.generation),
            "page rank or generation mismatch"
        );
        Ok(())
    }

    pub fn prefill_with_logits(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
        emit_logits: bool,
    ) -> Result<()> {
        self.prefill_native_rows(slot, &pages, tokens, overrides, emit_logits)
    }

    pub(crate) fn prefill_batch_native(&mut self, prompts: &[PrefillSequence]) -> Result<()> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = prompts;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let rank = self.config.rank as usize;
            ensure!(rank < 2, "prefill rank mismatch");
            let rows = prompts
                .iter()
                .map(|prompt| {
                    let slot = prompt.slots[rank];
                    self.validate_slot(slot)?;
                    let ids = prompt.pages[rank].ids_for(slot)?;
                    Ok(Flash422bPrompt {
                        pages: ids.as_ptr(),
                        page_count: ids.len(),
                        tokens: prompt.tokens.as_ptr(),
                        token_count: prompt.tokens.len(),
                        generation: slot.generation,
                        slot: slot.slot,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            check(unsafe { flash422b_prefill_batch(self.engine.0, rows.as_ptr(), rows.len()) })
        }
    }

    pub(crate) fn prefill_native_rows(
        &mut self,
        slot: GdpSlotHandle,
        pages: &impl NativePageRow,
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
        emit_logits: bool,
    ) -> Result<()> {
        let result = self.prefill_native_inner(slot, pages, tokens, overrides, emit_logits);
        if overrides.is_empty() {
            return result;
        }
        let scrub = self.scrub_vision();
        match (result, scrub) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) => Err(error),
            (Ok(()), Err(error)) => Err(error),
            (Err(error), Err(scrub)) => {
                bail!("{error:#}; vision scrub failed: {scrub:#}")
            }
        }
    }

    pub(crate) fn prefill_native(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
    ) -> Result<()> {
        self.prefill_with_logits(slot, pages, tokens, overrides, true)
    }

    fn prefill_native_inner(
        &mut self,
        slot: GdpSlotHandle,
        pages: &impl NativePageRow,
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
        emit_logits: bool,
    ) -> Result<()> {
        self.validate_slot(slot)?;
        let pages = pages.checked_ids(slot)?;
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        let PackedVisionRows {
            positions: embedding_positions,
            values: embedding_values,
        } = PackedVisionRows::new(tokens.len(), overrides)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                pages,
                tokens,
                embedding_positions,
                embedding_values,
                emit_logits,
            );
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let positions = if embedding_positions.is_empty() {
                std::ptr::null()
            } else {
                embedding_positions.as_ptr()
            };
            let values = if embedding_values.is_empty() {
                std::ptr::null()
            } else {
                embedding_values.as_ptr()
            };
            check(unsafe {
                flash422b_prefill_ex(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    pages.as_ptr(),
                    pages.len(),
                    tokens.as_ptr(),
                    tokens.len(),
                    positions,
                    values,
                    embedding_positions.len(),
                    u32::from(emit_logits),
                )
            })
        }
    }

    pub const fn parallel_mode(&self) -> ParallelMode {
        self.config.mode
    }

    pub fn decode_batch(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[KvPageHandle],
        tokens: &[u32],
    ) -> Result<Vec<TokenEvent>> {
        ensure!(!slots.is_empty(), "decode batch must be nonempty");
        ensure!(
            slots.len() == pages.len() && slots.len() == tokens.len(),
            "decode batch length mismatch"
        );
        for (slot, page) in slots.iter().zip(pages) {
            self.validate_slot(*slot)?;
            self.validate_pages(*slot, &[*page])?;
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = tokens;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let slot_ids = slots.iter().map(|slot| slot.slot).collect::<Vec<_>>();
            let page_ids = pages.iter().map(|page| page.page_id.0).collect::<Vec<_>>();
            let generations = slots.iter().map(|slot| slot.generation).collect::<Vec<_>>();
            let mut next_tokens = Zeroizing::new(vec![0u32; slots.len()]);
            let mut logprobs = Zeroizing::new(vec![0.0f32; slots.len()]);
            check(unsafe {
                flash422b_decode_batch(
                    self.engine.0,
                    slot_ids.as_ptr(),
                    page_ids.as_ptr(),
                    generations.as_ptr(),
                    tokens.as_ptr(),
                    slots.len(),
                    next_tokens.as_mut_ptr(),
                    logprobs.as_mut_ptr(),
                )
            })?;
            ensure!(
                next_tokens.iter().all(|token| (*token as usize) < VOCAB),
                "native batch token is outside the vocabulary"
            );
            ensure!(
                logprobs.iter().all(|logprob| logprob.is_finite()),
                "invalid native batch logprob"
            );
            Ok(next_tokens
                .iter()
                .copied()
                .zip(logprobs.iter().copied())
                .map(|(token_id, logprob)| TokenEvent::Token {
                    token_id,
                    text: String::new(),
                    logprob: Some(logprob),
                })
                .collect())
        }
    }

    pub fn decode_batch_sampled(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[KvPageHandle],
        tokens: &[u32],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<TokenEvent>> {
        ensure!(!slots.is_empty(), "decode batch must be nonempty");
        ensure!(
            slots.len() == pages.len()
                && slots.len() == tokens.len()
                && slots.len() == samplings.len(),
            "decode batch length mismatch"
        );
        for (slot, page) in slots.iter().zip(pages) {
            self.validate_slot(*slot)?;
            self.validate_pages(*slot, &[*page])?;
        }
        let mut native_samplings = samplings
            .iter()
            .map(native_sampling)
            .collect::<Result<Vec<_>>>()?;
        if samplings.iter().all(|s| s.retire_draft) {
            for sampling in &mut native_samplings {
                sampling.retire_draft = 1;
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (tokens, native_samplings);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let slot_ids = slots.iter().map(|slot| slot.slot).collect::<Vec<_>>();
            let page_ids = pages.iter().map(|page| page.page_id.0).collect::<Vec<_>>();
            let generations = slots.iter().map(|slot| slot.generation).collect::<Vec<_>>();
            let mut next_tokens = Zeroizing::new(vec![0u32; slots.len()]);
            let mut logprobs = Zeroizing::new(vec![0.0f32; slots.len()]);
            check(unsafe {
                flash422b_decode_batch_sampled(
                    self.engine.0,
                    slot_ids.as_ptr(),
                    page_ids.as_ptr(),
                    generations.as_ptr(),
                    tokens.as_ptr(),
                    native_samplings.as_ptr(),
                    slots.len(),
                    next_tokens.as_mut_ptr(),
                    logprobs.as_mut_ptr(),
                )
            })?;
            ensure!(
                next_tokens.iter().all(|token| (*token as usize) < VOCAB),
                "native batch token is outside the vocabulary"
            );
            ensure!(
                logprobs.iter().all(|logprob| logprob.is_finite()),
                "invalid native batch logprob"
            );
            Ok(next_tokens
                .iter()
                .copied()
                .zip(logprobs.iter().copied())
                .map(|(token_id, logprob)| TokenEvent::Token {
                    token_id,
                    text: String::new(),
                    logprob: Some(logprob),
                })
                .collect())
        }
    }

    pub fn mtp_batch_with(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[&[KvPageHandle]],
        depths: &[u8],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<Vec<TokenEvent>>> {
        self.mtp_batch_native(slots, pages, depths, samplings)
    }

    pub(crate) fn mtp_batch_native(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[impl NativePageRow],
        depths: &[u8],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<Vec<TokenEvent>>> {
        ensure!(!slots.is_empty(), "MTP batch must be nonempty");
        ensure!(
            slots.len() == pages.len()
                && slots.len() == depths.len()
                && slots.len() == samplings.len(),
            "MTP batch length mismatch"
        );
        let mut max_depth = 0u8;
        let mut page_vecs = Vec::with_capacity(slots.len());
        for ((slot, row_pages), &depth) in slots.iter().zip(pages).zip(depths) {
            self.validate_slot(*slot)?;
            page_vecs.push(row_pages.checked_ids(*slot)?);
            ensure!(
                depth > 0 && depth <= self.config.mtp_depth,
                "MTP depth exceeds the configured maximum"
            );
            max_depth = max_depth.max(depth);
        }
        let native_samplings = samplings
            .iter()
            .map(native_sampling)
            .collect::<Result<Vec<_>>>()?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (max_depth, native_samplings);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let slot_ids = slots.iter().map(|slot| slot.slot).collect::<Vec<_>>();
            let generations = slots.iter().map(|slot| slot.generation).collect::<Vec<_>>();
            let page_ptrs = page_vecs.iter().map(|row| row.as_ptr()).collect::<Vec<_>>();
            let page_counts = page_vecs.iter().map(|row| row.len()).collect::<Vec<_>>();
            let out_stride = usize::from(max_depth) + 1;
            let mut out_tokens = Zeroizing::new(vec![0u32; slots.len() * out_stride]);
            let mut out_logprobs = Zeroizing::new(vec![0.0f32; slots.len() * out_stride]);
            let mut out_counts = vec![0usize; slots.len()];
            check(unsafe {
                flash422b_mtp_batch(
                    self.engine.0,
                    slot_ids.as_ptr(),
                    generations.as_ptr(),
                    page_ptrs.as_ptr(),
                    page_counts.as_ptr(),
                    depths.as_ptr(),
                    native_samplings.as_ptr(),
                    slots.len(),
                    out_tokens.as_mut_ptr(),
                    out_logprobs.as_mut_ptr(),
                    out_stride,
                    out_counts.as_mut_ptr(),
                )
            })?;
            let mut rows = Zeroizing::new(Vec::with_capacity(slots.len()));
            for (index, (&emitted, &depth)) in out_counts.iter().zip(depths).enumerate() {
                ensure!(
                    emitted > 0 && emitted <= usize::from(depth) + 1,
                    "invalid native MTP batch token count"
                );
                let base = index * out_stride;
                let row_tokens = &out_tokens[base..base + emitted];
                let row_logprobs = &out_logprobs[base..base + emitted];
                ensure!(
                    row_tokens.iter().all(|token| (*token as usize) < VOCAB),
                    "native MTP batch token is outside the vocabulary"
                );
                ensure!(
                    row_logprobs.iter().all(|logprob| logprob.is_finite()),
                    "invalid native MTP batch logprob"
                );
                rows.push(
                    row_tokens
                        .iter()
                        .copied()
                        .zip(row_logprobs.iter().copied())
                        .map(|(token_id, logprob)| TokenEvent::Token {
                            token_id,
                            text: String::new(),
                            logprob: Some(logprob),
                        })
                        .collect(),
                );
            }
            Ok(std::mem::take(&mut *rows))
        }
    }

    pub fn verify_drafts_with(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        drafts: &[u32],
        sampling: &SamplingRequest,
    ) -> Result<Vec<TokenEvent>> {
        self.validate_slot(slot)?;
        self.validate_pages(slot, pages)?;
        ensure!(
            !drafts.is_empty() && drafts.len() <= 5,
            "verify draft count must be in 1..=5"
        );
        ensure!(
            drafts.iter().all(|token| (*token as usize) < VOCAB),
            "draft token is outside the vocabulary"
        );
        let native = native_sampling(sampling)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = native;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let page_ids = pages.iter().map(|page| page.page_id.0).collect::<Vec<_>>();
            let mut out_tokens = Zeroizing::new(vec![0u32; drafts.len() + 1]);
            let mut out_logprobs = Zeroizing::new(vec![0.0f32; drafts.len() + 1]);
            let mut out_count = out_tokens.len();
            check(unsafe {
                flash422b_verify_drafts_with(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    page_ids.as_ptr(),
                    page_ids.len(),
                    drafts.as_ptr(),
                    drafts.len(),
                    &native,
                    out_tokens.as_mut_ptr(),
                    out_logprobs.as_mut_ptr(),
                    &mut out_count,
                )
            })?;
            ensure!(
                out_count > 0 && out_count <= drafts.len() + 1,
                "invalid native verify token count"
            );
            let mut events = Zeroizing::new(Vec::with_capacity(out_count));
            for i in 0..out_count {
                ensure!(
                    (out_tokens[i] as usize) < VOCAB && out_logprobs[i].is_finite(),
                    "invalid native verify token or logprob"
                );
                events.push(TokenEvent::Token {
                    token_id: out_tokens[i],
                    text: String::new(),
                    logprob: Some(out_logprobs[i]),
                });
            }
            Ok(std::mem::take(&mut *events))
        }
    }

    pub fn verify_drafts_batch_with(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[&[KvPageHandle]],
        drafts: &[&[u32]],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<Vec<TokenEvent>>> {
        ensure!(!slots.is_empty(), "verify batch must be nonempty");
        ensure!(
            slots.len() == pages.len()
                && slots.len() == drafts.len()
                && slots.len() == samplings.len(),
            "verify batch length mismatch"
        );
        let mut max_drafts = 0usize;
        for ((slot, row_pages), row_drafts) in slots.iter().zip(pages).zip(drafts) {
            self.validate_slot(*slot)?;
            self.validate_pages(*slot, row_pages)?;
            ensure!(
                !row_drafts.is_empty() && row_drafts.len() <= 5,
                "verify draft count must be in 1..=5"
            );
            ensure!(
                row_drafts.iter().all(|token| (*token as usize) < VOCAB),
                "draft token is outside the vocabulary"
            );
            max_drafts = max_drafts.max(row_drafts.len());
        }
        let native_samplings = samplings
            .iter()
            .map(native_sampling)
            .collect::<Result<Vec<_>>>()?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (max_drafts, native_samplings);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let slot_ids = slots.iter().map(|slot| slot.slot).collect::<Vec<_>>();
            let generations = slots.iter().map(|slot| slot.generation).collect::<Vec<_>>();
            let page_vecs = pages
                .iter()
                .map(|row| row.iter().map(|page| page.page_id.0).collect::<Vec<_>>())
                .collect::<Vec<_>>();
            let page_ptrs = page_vecs.iter().map(|row| row.as_ptr()).collect::<Vec<_>>();
            let page_counts = page_vecs.iter().map(Vec::len).collect::<Vec<_>>();
            let draft_ptrs = drafts.iter().map(|row| row.as_ptr()).collect::<Vec<_>>();
            let draft_counts = drafts.iter().map(|row| row.len()).collect::<Vec<_>>();
            let out_stride = max_drafts + 1;
            let mut out_tokens = Zeroizing::new(vec![0u32; slots.len() * out_stride]);
            let mut out_logprobs = Zeroizing::new(vec![0.0f32; slots.len() * out_stride]);
            let mut out_counts = vec![0usize; slots.len()];
            check(unsafe {
                flash422b_verify_drafts_batch(
                    self.engine.0,
                    slot_ids.as_ptr(),
                    generations.as_ptr(),
                    page_ptrs.as_ptr(),
                    page_counts.as_ptr(),
                    draft_ptrs.as_ptr(),
                    draft_counts.as_ptr(),
                    native_samplings.as_ptr(),
                    slots.len(),
                    out_tokens.as_mut_ptr(),
                    out_logprobs.as_mut_ptr(),
                    out_stride,
                    out_counts.as_mut_ptr(),
                )
            })?;
            let mut rows = Zeroizing::new(Vec::with_capacity(slots.len()));
            for (index, (&emitted, row_drafts)) in out_counts.iter().zip(drafts).enumerate() {
                ensure!(
                    emitted > 0 && emitted <= row_drafts.len() + 1,
                    "invalid native verify batch token count"
                );
                let base = index * out_stride;
                let row_tokens = &out_tokens[base..base + emitted];
                let row_logprobs = &out_logprobs[base..base + emitted];
                ensure!(
                    row_tokens.iter().all(|token| (*token as usize) < VOCAB)
                        && row_logprobs.iter().all(|logprob| logprob.is_finite()),
                    "invalid native verify batch token or logprob"
                );
                rows.push(
                    row_tokens
                        .iter()
                        .copied()
                        .zip(row_logprobs.iter().copied())
                        .map(|(token_id, logprob)| TokenEvent::Token {
                            token_id,
                            text: String::new(),
                            logprob: Some(logprob),
                        })
                        .collect(),
                );
            }
            Ok(std::mem::take(&mut *rows))
        }
    }

    pub fn restore_state_resident(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        snapshot: &[u8],
    ) -> Result<()> {
        self.validate_slot(slot)?;
        self.validate_pages(slot, pages)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = snapshot;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let page_ids = pages.iter().map(|page| page.page_id.0).collect::<Vec<_>>();
            let pages_ptr = if page_ids.is_empty() {
                std::ptr::null()
            } else {
                page_ids.as_ptr()
            };
            check(unsafe {
                flash422b_restore_state_resident(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    pages_ptr,
                    page_ids.len(),
                    snapshot.as_ptr(),
                    snapshot.len(),
                )
            })
        }
    }

    pub(crate) fn mtp_with_native(
        &mut self,
        slot: GdpSlotHandle,
        pages: &impl NativePageRow,
        depth: u8,
        request: Option<&SamplingRequest>,
    ) -> Result<Vec<TokenEvent>> {
        self.validate_slot(slot)?;
        let pages = pages.checked_ids(slot)?;
        ensure!(
            depth <= self.config.mtp_depth,
            "MTP depth exceeds the configured maximum"
        );
        let native = match request {
            Some(req) => Some(native_sampling(req)?),
            None => None,
        };
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (pages, native);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let mut tokens = Zeroizing::new(vec![0u32; usize::from(depth) + 1]);
            let mut logprobs = Zeroizing::new(vec![0.0f32; usize::from(depth) + 1]);
            let mut count = tokens.len();
            if let Some(value) = native.as_ref() {
                check(unsafe {
                    flash422b_mtp_with(
                        self.engine.0,
                        slot.slot,
                        slot.generation,
                        pages.as_ptr(),
                        pages.len(),
                        depth,
                        value as *const Flash422bSampling,
                        tokens.as_mut_ptr(),
                        logprobs.as_mut_ptr(),
                        &mut count,
                    )
                })?;
            } else {
                check(unsafe {
                    flash422b_mtp(
                        self.engine.0,
                        slot.slot,
                        slot.generation,
                        pages.as_ptr(),
                        pages.len(),
                        depth,
                        tokens.as_mut_ptr(),
                        &mut count,
                    )
                })?;
            }
            ensure!(
                count > 0 && count <= tokens.len(),
                "invalid native MTP token count"
            );
            tokens.truncate(count);
            logprobs.truncate(count);
            ensure!(
                tokens.iter().all(|token| (*token as usize) < VOCAB),
                "native MTP token is outside the vocabulary"
            );
            ensure!(
                logprobs.iter().all(|logprob| logprob.is_finite()),
                "invalid native MTP logprob"
            );
            Ok(tokens
                .iter()
                .copied()
                .zip(logprobs.iter().copied())
                .map(|(token_id, logprob)| TokenEvent::Token {
                    token_id,
                    text: String::new(),
                    logprob: Some(logprob),
                })
                .collect())
        }
    }

    pub fn commit_current_partial(
        &mut self,
        slot: GdpSlotHandle,
        token: u32,
        logprob: f32,
    ) -> Result<()> {
        self.validate_slot(slot)?;
        ensure!(
            self.config.mode == ParallelMode::Dcp2,
            "partial commit requires DCP=2"
        );
        ensure!(
            (token as usize) < VOCAB,
            "native token is outside the vocabulary"
        );
        ensure!(logprob.is_finite(), "invalid native token logprob");
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (token, logprob);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            check(unsafe {
                flash422b_commit_current(self.engine.0, slot.slot, slot.generation, token, logprob)
            })
        }
    }
}

impl ForwardBackend for Flash422bRuntime {
    fn prefill_chunk(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        tokens: &[u32],
    ) -> Result<()> {
        self.prefill_native(slot, pages, tokens, &[])
    }

    fn advance_token(&mut self, slot: GdpSlotHandle, page: KvPageHandle, token: u32) -> Result<()> {
        self.advance_native(slot, page, token, false)
    }

    fn sample_current_logits(&mut self, slot: GdpSlotHandle) -> Result<TokenEvent> {
        self.validate_slot(slot)?;
        #[cfg(not(feature = "cuda"))]
        {
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let mut next_token = 0;
            let mut logprob = 0.0;
            check(unsafe {
                flash422b_sample_current(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    &mut next_token,
                    &mut logprob,
                )
            })?;
            ensure!(
                (next_token as usize) < VOCAB,
                "native token is outside the vocabulary"
            );
            ensure!(logprob.is_finite(), "invalid native token logprob");
            Ok(TokenEvent::Token {
                token_id: next_token,
                text: String::new(),
                logprob: Some(logprob),
            })
        }
    }

    fn sample_current_logits_with(
        &mut self,
        slot: GdpSlotHandle,
        request: &SamplingRequest,
    ) -> Result<TokenEvent> {
        if request.greedy && request.mask.is_none() {
            return self.sample_current_logits(slot);
        }
        self.validate_slot(slot)?;
        let native = native_sampling(request)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = native;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let mut next_token = 0;
            let mut logprob = 0.0;
            check(unsafe {
                flash422b_sample_current_with(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    &native,
                    &mut next_token,
                    &mut logprob,
                )
            })?;
            ensure!(
                (next_token as usize) < VOCAB,
                "native token is outside the vocabulary"
            );
            ensure!(logprob.is_finite(), "invalid native token logprob");
            Ok(TokenEvent::Token {
                token_id: next_token,
                text: String::new(),
                logprob: Some(logprob),
            })
        }
    }

    fn sample_current_partial(&mut self, slot: GdpSlotHandle) -> Result<DcpPartial> {
        self.validate_slot(slot)?;
        ensure!(
            self.config.mode == ParallelMode::Dcp2,
            "partial sampling requires DCP=2"
        );
        #[cfg(not(feature = "cuda"))]
        {
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let mut indices = vec![0; VOCAB];
            let mut scores = vec![0.0; VOCAB];
            let mut partial = Flash422bPartialView {
                indices: indices.as_mut_ptr(),
                scores: scores.as_mut_ptr(),
                output: std::ptr::null_mut(),
                max_logits: std::ptr::null_mut(),
                log_sum_exps: std::ptr::null_mut(),
                count: 0,
                capacity: VOCAB as u32,
                heads: 0,
                dim: 0,
                sequence_lse: 0.0,
                token: 0,
                logprob: 0.0,
                has_token: 0,
                reserved: 0,
            };
            check(unsafe {
                flash422b_sample_current_partial(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    &mut partial,
                )
            })?;
            ensure!(
                partial.count as usize == VOCAB && partial.has_token == 0 && partial.reserved == 0,
                "invalid native partial-logits result"
            );
            ensure!(
                partial.sequence_lse.is_finite() && scores.iter().all(|score| score.is_finite()),
                "non-finite native partial logits"
            );
            Ok(DcpPartial {
                rank: slot.rank,
                topk_indices: indices,
                topk_scores: scores,
                log_sum_exp: partial.sequence_lse,
            })
        }
    }

    fn sample_current_partial_with(
        &mut self,
        slot: GdpSlotHandle,
        request: &SamplingRequest,
    ) -> Result<DcpPartial> {
        if request.greedy && request.mask.is_none() {
            return self.sample_current_partial(slot);
        }
        self.validate_slot(slot)?;
        ensure!(
            self.config.mode == ParallelMode::Dcp2,
            "partial sampling requires DCP=2"
        );
        let native = native_sampling(request)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = native;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let mut indices = vec![0; VOCAB];
            let mut scores = vec![0.0; VOCAB];
            let mut partial = Flash422bPartialView {
                indices: indices.as_mut_ptr(),
                scores: scores.as_mut_ptr(),
                output: std::ptr::null_mut(),
                max_logits: std::ptr::null_mut(),
                log_sum_exps: std::ptr::null_mut(),
                count: 0,
                capacity: VOCAB as u32,
                heads: 0,
                dim: 0,
                sequence_lse: 0.0,
                token: 0,
                logprob: 0.0,
                has_token: 0,
                reserved: 0,
            };
            check(unsafe {
                flash422b_sample_current_partial_with(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    &native,
                    &mut partial,
                )
            })?;
            ensure!(
                partial.count as usize == VOCAB && partial.has_token == 0 && partial.reserved == 0,
                "invalid native partial-logits result"
            );
            ensure!(
                partial.sequence_lse.is_finite(),
                "invalid native partial LSE"
            );
            ensure!(
                scores
                    .iter()
                    .all(|score| !score.is_nan() && *score != f32::INFINITY),
                "invalid native partial logits"
            );
            Ok(DcpPartial {
                rank: slot.rank,
                topk_indices: indices,
                topk_scores: scores,
                log_sum_exp: partial.sequence_lse,
            })
        }
    }

    fn supports_configured_mtp(&self) -> bool {
        true
    }

    fn mtp_draft_and_verify(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        depth: u8,
    ) -> Result<Vec<TokenEvent>> {
        self.mtp_with_native(slot, &pages, depth, None)
    }

    fn mtp_draft_and_verify_with(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        depth: u8,
        request: &SamplingRequest,
    ) -> Result<Vec<TokenEvent>> {
        self.mtp_with_native(slot, &pages, depth, Some(request))
    }

    fn dcp2_combine_with(
        &mut self,
        slot: GdpSlotHandle,
        partials: &[DcpPartial],
        request: &SamplingRequest,
    ) -> Result<DcpPartial> {
        self.validate_slot(slot)?;
        ensure!(
            self.config.mode == ParallelMode::Dcp2,
            "configured combine requires DCP=2"
        );
        ensure!(partials.len() == 2, "DCP=2 requires two partials");
        let native = native_sampling(request)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (partials, native);
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let (left, right) = if partials[0].rank <= partials[1].rank {
                (&partials[0], &partials[1])
            } else {
                (&partials[1], &partials[0])
            };
            let dense_identity = left.rank == 0
                && right.rank == 1
                && left.topk_scores.len() == VOCAB
                && right.topk_scores.len() == VOCAB
                && left.topk_indices.len() == VOCAB
                && right.topk_indices.len() == VOCAB
                && left
                    .topk_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &token)| token as usize == i)
                && right
                    .topk_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &token)| token as usize == i);
            if dense_identity {
                let mut next_token = 0u32;
                let mut logprob = 0.0f32;
                let mut sequence_lse = 0.0f32;
                check(unsafe {
                    flash422b_dcp2_logits_combine(
                        self.engine.0,
                        slot.slot,
                        slot.generation,
                        left.topk_scores.as_ptr(),
                        left.log_sum_exp,
                        right.topk_scores.as_ptr(),
                        right.log_sum_exp,
                        &native,
                        &mut next_token,
                        &mut logprob,
                        &mut sequence_lse,
                    )
                })?;
                ensure!(
                    (next_token as usize) < VOCAB,
                    "native token is outside the vocabulary"
                );
                ensure!(
                    logprob.is_finite() && sequence_lse.is_finite(),
                    "invalid native combined DCP score"
                );
                return Ok(DcpPartial {
                    rank: 0,
                    topk_indices: vec![next_token],
                    topk_scores: vec![logprob],
                    log_sum_exp: sequence_lse,
                });
            }
            let (logits, sequence_lse) = configured_dcp_logits(partials)?;
            ensure!(logits.len() == VOCAB, "DCP combine requires full logits");
            let mut next_token = 0;
            let mut logprob = 0.0;
            check(unsafe {
                flash422b_sample_host_current_with(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    logits.as_ptr(),
                    logits.len(),
                    &native,
                    &mut next_token,
                    &mut logprob,
                )
            })?;
            ensure!(
                (next_token as usize) < VOCAB,
                "native token is outside the vocabulary"
            );
            ensure!(logprob.is_finite(), "invalid native token logprob");
            Ok(DcpPartial {
                rank: 0,
                topk_indices: vec![next_token],
                topk_scores: vec![logprob],
                log_sum_exp: sequence_lse,
            })
        }
    }

    fn dcp2_combine(&mut self, partials: &[DcpPartial]) -> Result<DcpPartial> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = partials;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            ensure!(
                self.config.mode == ParallelMode::Dcp2,
                "native combine requires DCP=2"
            );
            let (logits, sequence_lse) = configured_dcp_logits(partials)?;
            let mut best: Option<(u32, f32)> = None;
            for (index, score) in logits.iter().copied().enumerate() {
                ensure!(index < VOCAB, "invalid DCP vocabulary candidate");
                if !score.is_finite() {
                    continue;
                }
                let token = u32::try_from(index)?;
                let replace = match best {
                    None => true,
                    Some((best_token, best_score)) => {
                        score.total_cmp(&best_score).is_gt()
                            || score == best_score && token < best_token
                    }
                };
                if replace {
                    best = Some((token, score));
                }
            }
            let (token, score) =
                best.ok_or_else(|| anyhow::anyhow!("DCP combine returned no candidate"))?;
            let logprob = score - sequence_lse;
            ensure!(logprob.is_finite(), "invalid combined DCP logprob");
            Ok(DcpPartial {
                rank: 0,
                topk_indices: vec![token],
                topk_scores: vec![logprob],
                log_sum_exp: sequence_lse,
            })
        }
    }

    fn snapshot_state(&self, slot: GdpSlotHandle) -> Result<Vec<u8>> {
        let mut buffer = Zeroizing::new(vec![0u8; self.snapshot_len(slot)?]);
        self.read_snapshot_into(slot, &mut buffer)?;
        Ok(std::mem::take(&mut *buffer))
    }

    fn restore_state(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        snapshot: &[u8],
    ) -> Result<()> {
        self.validate_slot(slot)?;
        self.validate_pages(slot, pages)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = snapshot;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let page_ids = pages.iter().map(|page| page.page_id.0).collect::<Vec<_>>();
            let pages_ptr = if page_ids.is_empty() {
                std::ptr::null()
            } else {
                page_ids.as_ptr()
            };
            check(unsafe {
                flash422b_restore_state(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    pages_ptr,
                    page_ids.len(),
                    snapshot.as_ptr(),
                    snapshot.len(),
                )
            })
        }
    }

    fn verify_state(
        &self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        snapshot: &[u8],
    ) -> Result<()> {
        self.validate_slot(slot)?;
        self.validate_pages(slot, pages)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = snapshot;
            self.unsupported()
        }
        #[cfg(feature = "cuda")]
        {
            let page_ids = pages.iter().map(|page| page.page_id.0).collect::<Vec<_>>();
            let pages_ptr = if page_ids.is_empty() {
                std::ptr::null()
            } else {
                page_ids.as_ptr()
            };
            check(unsafe {
                flash422b_verify_state(
                    self.engine.0,
                    slot.slot,
                    slot.generation,
                    pages_ptr,
                    page_ids.len(),
                    snapshot.as_ptr(),
                    snapshot.len(),
                )
            })
        }
    }

    fn scrub_slot(&mut self, slot: GdpSlotHandle) -> Result<()> {
        self.validate_slot(slot)?;
        Flash422bRuntime::scrub_slot(self, slot.slot, slot.generation)
    }

    fn device_info(&self) -> DeviceInfo {
        self.info.clone()
    }
}

#[cfg(test)]
mod vision_rows {
    use super::*;

    #[test]
    fn packing_skips_markers_and_never_grows_sensitive_buffers() {
        let rows: Vec<_> = [0, 4, 8]
            .into_iter()
            .map(|position| {
                let values = Zeroizing::new(vec![position as u16 + 1; HIDDEN * 3]);
                VisionEmbeddingOverride::new(position, values).unwrap()
            })
            .collect();
        let packed = PackedVisionRows::new(12, &rows).unwrap();
        assert_eq!(packed.positions.as_slice(), [0, 1, 2, 4, 5, 6, 8, 9, 10]);
        assert_eq!(packed.positions.capacity(), packed.positions.len());
        assert_eq!(packed.values.capacity(), packed.values.len());
        for (values, input) in packed
            .values
            .as_chunks::<{ 3 * HIDDEN }>()
            .0
            .iter()
            .zip(&rows)
        {
            assert_eq!(values, input.values.as_slice());
        }
        assert!(PackedVisionRows::new(10, &rows).is_err());
        let mut invalid = rows;
        invalid[1].token_position = 2;
        assert!(PackedVisionRows::new(12, &invalid).is_err());
        invalid[1].token_position = usize::MAX;
        assert!(PackedVisionRows::new(12, &invalid).is_err());
        invalid[1].token_position = 4;
        invalid[1].values.pop();
        assert!(PackedVisionRows::new(12, &invalid).is_err());
    }
}

fn scrub_vectors(handles: &[GdpSlotHandle], rank: u32, limit: u32) -> Result<(Vec<u32>, Vec<u64>)> {
    ensure!(
        !handles.is_empty() && handles.len() <= limit as usize,
        "invalid scrub group size"
    );
    let mut seen = HashSet::with_capacity(handles.len());
    let mut slots = Vec::with_capacity(handles.len());
    let mut generations = Vec::with_capacity(handles.len());
    for handle in handles {
        ensure!(handle.rank == rank, "scrub rank mismatch");
        ensure!(
            handle.slot < limit && handle.generation != 0,
            "invalid scrub handle"
        );
        ensure!(seen.insert(handle.slot), "duplicate scrub slot");
        slots.push(handle.slot);
        generations.push(handle.generation);
    }
    Ok((slots, generations))
}

#[test]
fn native_scrub_batches_preserve_slot_generations_and_reject_ambiguous_handles() {
    let valid = |slot, generation| GdpSlotHandle {
        slot,
        generation,
        rank: 1,
    };
    let batch = [valid(3, 12), valid(0, 9), valid(1, 34)];
    let (slots, generations) = scrub_vectors(&batch, 1, 4).unwrap();
    assert_eq!(slots, [3, 0, 1]);
    assert_eq!(generations, [12, 9, 34]);
    assert!(scrub_vectors(&batch, 0, 4).is_err());
    assert!(scrub_vectors(&batch, 1, 3).is_err());
    assert!(scrub_vectors(&[], 1, 4).is_err());
    assert!(scrub_vectors(&[valid(0, 0)], 1, 4).is_err());
    assert!(scrub_vectors(&[valid(2, 3), valid(2, 4)], 1, 4).is_err());
}

#[cfg(feature = "cuda")]
fn configured_dcp_logits(partials: &[DcpPartial]) -> Result<(Vec<f32>, f32)> {
    ensure!(partials.len() == 2, "DCP=2 requires two partials");
    let mut ordered = partials.to_vec();
    ordered.sort_by_key(|partial| partial.rank);
    ensure!(
        ordered[0].rank == 0 && ordered[1].rank == 1,
        "invalid DCP ranks"
    );
    let sequence_lse = log_sum_exp_pair(ordered[0].log_sum_exp, ordered[1].log_sum_exp)?;
    let vocab = ordered
        .iter()
        .flat_map(|partial| partial.topk_indices.iter().copied())
        .max()
        .map_or(0, |token| token as usize + 1);
    let mut merged = std::collections::BTreeMap::<u32, f32>::new();
    for partial in &ordered {
        ensure!(
            partial.topk_indices.len() == partial.topk_scores.len(),
            "DCP top-k length mismatch"
        );
        for (index, score) in partial.topk_indices.iter().zip(&partial.topk_scores) {
            ensure!(
                !score.is_nan() && *score != f32::INFINITY,
                "invalid DCP score"
            );
            if let Some(current) = merged.get(index).copied() {
                let combined = log_sum_exp_token_pair(current, *score)?;
                merged.insert(*index, combined);
            } else {
                merged.insert(*index, *score);
            }
        }
    }
    let mut logits = vec![f32::NEG_INFINITY; vocab];
    for (token, score) in merged {
        logits[token as usize] = score;
    }
    Ok((logits, sequence_lse))
}

#[cfg(feature = "cuda")]
fn log_sum_exp_token_pair(left: f32, right: f32) -> Result<f32> {
    if left == f32::NEG_INFINITY {
        return Ok(right);
    }
    if right == f32::NEG_INFINITY {
        return Ok(left);
    }
    log_sum_exp_pair(left, right)
}

#[cfg(feature = "cuda")]
fn log_sum_exp_pair(left: f32, right: f32) -> Result<f32> {
    ensure!(
        left.is_finite() && right.is_finite(),
        "non-finite log-sum-exp input"
    );
    let maximum = left.max(right);
    Ok(maximum + ((left - maximum).exp() + (right - maximum).exp()).ln())
}
