use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use inkling2_core::Gb10GreenCtxLadder;
use inkling2_model::kv_state::{InklingKvStatePool, KvStateConfig};
use inkling2_model::{DecodeRequest, InklingGpuEngine, PrefillRequest};
use qwen4_server::json_grammar::{GrammarVocab, JsonGrammarState, SchemaNode, mask_is_allowed};
use serde_json::Value;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};

use crate::chat_template::{
    InklingResponseParser, ParsedToolCall, ParserEvent, ResponseParserConfig,
};
use crate::green_ctx_scheduler::GreenCtxScheduler;
use crate::l2_arena::{L2Arena, L2Phase};
use crate::telemetry::{KernelStat, Telemetry};
use crate::tokenizer::{IncrementalTokenDecoder, InklingTokenizer};
use crate::vision_preprocess::{ProcessedImage, VisionConfig};

pub const WORKER_CPU: usize = 15;
pub const ECORE_WORKERS: usize = 8;
pub const DEFAULT_MAX_PREFILL_CHUNK: usize = 2048;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Debug, Clone)]
pub struct SeededRng {
    state: [u64; 4],
}

impl SeededRng {
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed ^ 0xA076_1D64_78BD_642F;
        Self {
            state: [
                splitmix64(&mut sm),
                splitmix64(&mut sm),
                splitmix64(&mut sm),
                splitmix64(&mut sm),
            ],
        }
    }

    pub fn from_i64_seed(seed: i64) -> Self {
        Self::from_seed(seed as u64)
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = (self.state[0].wrapping_add(self.state[3]))
            .rotate_left(23)
            .wrapping_add(self.state[0]);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub seed: Option<i64>,
    pub max_tokens: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: None,
            max_tokens: 512,
        }
    }
}

fn token_allowed(mask: Option<&[u32]>, id: u32) -> bool {
    mask.is_none_or(|m| mask_is_allowed(m, id as usize))
}

pub fn sample_token(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut SeededRng,
    mask: Option<&[u32]>,
) -> u32 {
    let mut candidates: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(id, logit)| logit.is_finite() && token_allowed(mask, *id as u32))
        .map(|(id, &logit)| (id as u32, logit))
        .collect();
    if candidates.is_empty() {
        if let Some(mask) = mask {
            for id in 0..logits.len() as u32 {
                if mask_is_allowed(mask, id as usize) {
                    return id;
                }
            }
        }
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(id, _)| id as u32)
            .unwrap_or(0);
    }
    let argmax = |cands: &[(u32, f32)]| -> u32 {
        cands
            .iter()
            .max_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(b.0.cmp(&a.0))
            })
            .map(|(id, _)| *id)
            .unwrap_or(0)
    };
    if params.temperature <= 0.0 {
        return argmax(&candidates);
    }
    let temp = params.temperature.max(1e-5);
    for (_, logit) in &mut candidates {
        *logit /= temp as f32;
    }
    if params.top_k > 0 && candidates.len() > params.top_k {
        candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        candidates.truncate(params.top_k);
    }
    let max_logit = candidates
        .iter()
        .map(|(_, l)| *l)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(u32, f64)> = candidates
        .iter()
        .map(|(id, l)| (*id, (*l - max_logit).exp() as f64))
        .collect();
    let sum: f64 = probs.iter().map(|(_, p)| *p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return argmax(&candidates);
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }
    probs.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    let top_p = if params.top_p > 0.0 && params.top_p < 1.0 {
        params.top_p
    } else {
        1.0
    };
    let mut cumulative = 0.0;
    let mut nucleus: Vec<(u32, f64)> = Vec::new();
    for (id, p) in probs {
        nucleus.push((id, p));
        cumulative += p;
        if cumulative >= top_p {
            break;
        }
    }
    let total: f64 = nucleus.iter().map(|(_, p)| *p).sum();
    let mut draw = rng.next_f64() * total;
    for (id, p) in &nucleus {
        draw -= *p;
        if draw <= 0.0 {
            return *id;
        }
    }
    nucleus.last().map(|(id, _)| *id).unwrap_or(0)
}

pub fn reasoning_token_budget(effort_value: f64, cap_tokens: usize) -> usize {
    let core = if effort_value <= 0.0 {
        inkling2_core::ReasoningEffort::None
    } else if effort_value <= 0.15 {
        inkling2_core::ReasoningEffort::Minimal
    } else if effort_value <= 0.45 {
        inkling2_core::ReasoningEffort::Low
    } else if effort_value <= 0.8 {
        inkling2_core::ReasoningEffort::Medium
    } else if effort_value <= 0.95 {
        inkling2_core::ReasoningEffort::High
    } else {
        inkling2_core::ReasoningEffort::Max
    };
    core.token_budget_capped(cap_tokens)
}

pub fn tool_grammar_schema(tools: &Value) -> Option<Value> {
    let arr = tools.as_array()?;
    let mut names: Vec<Value> = Vec::new();
    let mut param_schemas: Vec<Value> = Vec::new();
    for tool in arr {
        let function = tool.get("function").unwrap_or(tool);
        let name = function.get("name")?.as_str()?;
        names.push(Value::String(name.to_string()));
        param_schemas.push(
            function
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({})),
        );
    }
    if names.is_empty() {
        return None;
    }
    Some(serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string", "enum": names},
            "args": {"anyOf": param_schemas},
        },
        "required": ["name", "args"],
        "additionalProperties": false,
    }))
}

pub fn grammar_vocab_for_tokenizer(tokenizer: &InklingTokenizer) -> GrammarVocab {
    let vocab_size = tokenizer.vocab_size();
    let mut raw_pieces: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
    for id in 0..vocab_size as u32 {
        raw_pieces.push(
            tokenizer
                .decode_single_token_bytes(id)
                .map(<[u8]>::to_vec)
                .unwrap_or_default(),
        );
    }
    GrammarVocab::build_raw(raw_pieces, vec![tokenizer.eos_token_id() as usize])
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculateOutcome {
    pub accepted: usize,
    pub tokens: Vec<u32>,
    pub width_used: usize,
}

pub trait EngineBackend: Send + 'static {
    fn vocab_size(&self) -> usize;

    fn prefill_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        image_features: &[(usize, Vec<f32>)],
    ) -> Result<Vec<Vec<f32>>>;

    fn decode_step(&mut self, slots: &[usize], tokens: &[u32]) -> Result<Vec<Vec<f32>>>;

    fn draft_tokens(&mut self, slot: usize, context_token: u32, width: usize) -> Vec<u32> {
        let _ = (slot, context_token, width);
        Vec::new()
    }

    fn reset_slot(&mut self, slot: usize) {
        let _ = slot;
    }

    fn supports_prefix_cache(&self) -> bool {
        false
    }

    fn apply_prefix_plan(
        &mut self,
        _slot: usize,
        _cow_plan: Option<&inkling2_model::kv_state::BoundaryCopyPlan>,
        _cached_tokens: usize,
    ) -> Result<()> {
        Ok(())
    }

    fn speculate_and_verify(
        &mut self,
        slot: usize,
        context_token: u32,
        draft_tokens: &[u32],
    ) -> Result<SpeculateOutcome>;

    fn encode_vision(
        &mut self,
        patches: &[f32],
        vision_hidden: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>>;

    fn kernel_snapshot(&self) -> Vec<KernelStat>;

    fn uses_cuda_graphs(&self) -> bool {
        false
    }

    fn spec_width(&self) -> usize {
        4
    }

    fn apply_green_ladder(&mut self, ladder: Gb10GreenCtxLadder) {
        let _ = ladder;
    }
}

pub struct RealEngineBackend {
    engine: InklingGpuEngine,
}

impl RealEngineBackend {
    pub fn new(engine: InklingGpuEngine) -> Self {
        Self { engine }
    }

    pub fn engine(&self) -> &InklingGpuEngine {
        &self.engine
    }
}

impl EngineBackend for RealEngineBackend {
    fn vocab_size(&self) -> usize {
        self.engine.config.model.vocab_size
    }

    fn prefill_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        image_features: &[(usize, Vec<f32>)],
    ) -> Result<Vec<Vec<f32>>> {
        let req = PrefillRequest {
            slot,
            tokens: tokens.to_vec(),
            image_features: image_features.to_vec(),
        };
        Ok(self.engine.prefill_chunk(req)?)
    }

    fn decode_step(&mut self, slots: &[usize], tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let out = self.engine.decode_step(DecodeRequest {
            slots: slots.to_vec(),
            tokens: tokens.to_vec(),
        })?;
        Ok(out.logits)
    }

    fn draft_tokens(&mut self, slot: usize, context_token: u32, width: usize) -> Vec<u32> {
        self.engine
            .propose_draft_tokens(slot, context_token, width)
            .unwrap_or_default()
    }

    fn reset_slot(&mut self, slot: usize) {
        self.engine.reset_slot(slot);
    }

    fn speculate_and_verify(
        &mut self,
        slot: usize,
        context_token: u32,
        draft_tokens: &[u32],
    ) -> Result<SpeculateOutcome> {
        let out = self
            .engine
            .speculate_and_verify(slot, context_token, draft_tokens)?;
        Ok(SpeculateOutcome {
            accepted: out.accepted,
            tokens: out.tokens,
            width_used: out.width_used,
        })
    }

    fn encode_vision(
        &mut self,
        patches: &[f32],
        vision_hidden: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<Vec<f32>> {
        Ok(self
            .engine
            .encode_vision(patches, vision_hidden, grid_h, grid_w)?)
    }

    fn kernel_snapshot(&self) -> Vec<KernelStat> {
        #[cfg(feature = "cuda")]
        {
            let global: HashMap<String, (u64, u64, u64)> =
                qwen4_kernels::backend::global_kernel_coverage()
                    .snapshot()
                    .into_iter()
                    .map(|e| (e.name, (e.launches, e.min_grid_ctas, e.max_grid_ctas)))
                    .collect();
            return inkling2_model::INKLING_KERNEL_NAMES
                .iter()
                .map(|name| {
                    let tracked = self.engine.kernel_tracker().launch_count(name);
                    let (launches, min_ctas, max_ctas) = global
                        .get(*name)
                        .map(|(l, mn, mx)| ((*l).max(tracked), *mn, *mx))
                        .unwrap_or((tracked, u64::from(tracked > 0), u64::from(tracked > 0)));
                    KernelStat {
                        name: (*name).to_string(),
                        loaded: self.engine.kernel_tracker().is_loaded(name) || launches > 0,
                        launches,
                        min_grid_ctas: min_ctas,
                        max_grid_ctas: max_ctas,
                    }
                })
                .collect();
        }
        #[allow(unreachable_code)]
        inkling2_model::INKLING_KERNEL_NAMES
            .iter()
            .map(|name| {
                let launches = self.engine.kernel_tracker().launch_count(name);
                KernelStat {
                    name: (*name).to_string(),
                    loaded: self.engine.kernel_tracker().is_loaded(name),
                    launches,
                    min_grid_ctas: u64::from(launches > 0),
                    max_grid_ctas: u64::from(launches > 0),
                }
            })
            .collect()
    }

    fn uses_cuda_graphs(&self) -> bool {
        self.engine.is_cuda()
    }

    fn spec_width(&self) -> usize {
        self.engine.speculative.next_width().max(1)
    }

    fn apply_green_ladder(&mut self, ladder: Gb10GreenCtxLadder) {
        let _ = self.engine.apply_green_ladder(ladder);
    }
}

pub enum MockResponder {
    Default,
    Scripted(VecDeque<String>),
}

pub struct MockEngine {
    tokenizer: Arc<InklingTokenizer>,
    responder: MockResponder,
    scripts: HashMap<usize, Vec<u32>>,
    cursors: HashMap<usize, usize>,
    in_prefill: HashSet<usize>,
    launches: HashMap<String, u64>,
    step_delay: Duration,
}

impl MockEngine {
    pub fn new(tokenizer: Arc<InklingTokenizer>) -> Self {
        Self {
            tokenizer,
            responder: MockResponder::Default,
            scripts: HashMap::new(),
            cursors: HashMap::new(),
            in_prefill: HashSet::new(),
            launches: HashMap::new(),
            step_delay: Duration::ZERO,
        }
    }

    pub fn scripted(tokenizer: Arc<InklingTokenizer>, scripts: Vec<String>) -> Self {
        Self {
            responder: MockResponder::Scripted(scripts.into()),
            ..Self::new(tokenizer)
        }
    }

    pub fn with_step_delay(mut self, delay: Duration) -> Self {
        self.step_delay = delay;
        self
    }

    fn record(&mut self, name: &str, count: u64) {
        *self.launches.entry(name.to_string()).or_insert(0) += count;
    }

    fn peaked(&self, token_id: u32) -> Vec<f32> {
        let vocab = self.tokenizer.vocab_size().max(token_id as usize + 1);
        let mut logits = vec![-30.0f32; vocab];
        logits[token_id as usize] = 30.0;
        logits
    }

    fn script_for(&mut self, slot: usize, prompt_tokens: &[u32]) {
        let prompt_text = self.tokenizer.decode(prompt_tokens, false);
        let response = match &mut self.responder {
            MockResponder::Default => default_mock_response(&prompt_text),
            MockResponder::Scripted(queue) => queue.pop_front().unwrap_or_else(|| {
                "<|message_model|><|content_text|><|content_model_end_sampling|>".to_string()
            }),
        };
        let script = self.tokenizer.encode(&response);
        self.scripts.insert(slot, script);
        self.cursors.insert(slot, 0);
    }
}

impl EngineBackend for MockEngine {
    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    fn prefill_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        _image_features: &[(usize, Vec<f32>)],
    ) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if !self.in_prefill.contains(&slot) {
            self.script_for(slot, tokens);
            self.in_prefill.insert(slot);
        }
        self.record("inkling_flash_prefill_sink_rel", 1);
        self.record("inkling_embed_norm_bf16", 1);
        let first = self
            .scripts
            .get(&slot)
            .and_then(|s| s.first().copied())
            .unwrap_or(self.tokenizer.eos_token_id());
        Ok(vec![self.peaked(first); tokens.len()])
    }

    fn decode_step(&mut self, slots: &[usize], _tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        for slot in slots {
            self.in_prefill.remove(slot);
        }
        if !self.step_delay.is_zero() {
            std::thread::sleep(self.step_delay);
        }
        self.record("inkling_argmax_f32", slots.len() as u64);
        self.record("inkling_moe_router_top8", slots.len() as u64);
        self.record("inkling_lm_head_nvfp4_softcap30", slots.len() as u64);
        self.record("inkling_rmsnorm_bf16", slots.len() as u64);
        let mut out = Vec::with_capacity(slots.len());
        for &slot in slots {
            let next = {
                let cursor = self.cursors.entry(slot).or_insert(0);
                *cursor += 1;
                *cursor
            };
            let token = self
                .scripts
                .get(&slot)
                .and_then(|s| s.get(next).copied())
                .unwrap_or(self.tokenizer.eos_token_id());
            out.push(self.peaked(token));
        }
        Ok(out)
    }

    fn draft_tokens(&mut self, slot: usize, _context_token: u32, width: usize) -> Vec<u32> {
        let cursor = self.cursors.get(&slot).copied().unwrap_or(0);
        match self.scripts.get(&slot) {
            Some(script) => script
                .iter()
                .skip(cursor + 1)
                .take(width)
                .copied()
                .collect(),
            None => Vec::new(),
        }
    }

    fn reset_slot(&mut self, slot: usize) {
        self.scripts.remove(&slot);
        self.cursors.remove(&slot);
        self.in_prefill.remove(&slot);
    }

    fn speculate_and_verify(
        &mut self,
        slot: usize,
        _context_token: u32,
        draft_tokens: &[u32],
    ) -> Result<SpeculateOutcome> {
        self.in_prefill.remove(&slot);
        self.record("inkling_argmax_f32", 1);
        self.record("inkling_moe_router_top8", 1);
        let cursor = self.cursors.get(&slot).copied().unwrap_or(0);
        let Some(script) = self.scripts.get(&slot).cloned() else {
            return Ok(SpeculateOutcome {
                accepted: 0,
                tokens: vec![self.tokenizer.eos_token_id()],
                width_used: 0,
            });
        };
        let mut accepted = 0usize;
        for (i, &draft) in draft_tokens.iter().enumerate() {
            if script.get(cursor + 1 + i).copied() == Some(draft) {
                accepted += 1;
            } else {
                break;
            }
        }
        let bonus_idx = cursor + 1 + accepted;
        let bonus = script
            .get(bonus_idx)
            .copied()
            .unwrap_or(self.tokenizer.eos_token_id());
        self.cursors.insert(slot, bonus_idx);
        let mut tokens: Vec<u32> = draft_tokens[..accepted].to_vec();
        tokens.push(bonus);
        Ok(SpeculateOutcome {
            accepted,
            tokens,
            width_used: draft_tokens.len(),
        })
    }

    fn encode_vision(
        &mut self,
        patches: &[f32],
        vision_hidden: usize,
        _grid_h: usize,
        _grid_w: usize,
    ) -> Result<Vec<f32>> {
        let rows = patches.len().checked_div(vision_hidden).unwrap_or(0);
        self.record("vit_layernorm_f32_bf16", rows as u64);
        self.record("vit_2x2_merge", rows as u64);
        Ok(vec![0.01f32; rows * 4])
    }

    fn kernel_snapshot(&self) -> Vec<KernelStat> {
        inkling2_model::INKLING_KERNEL_NAMES
            .iter()
            .map(|name| {
                let launches = self.launches.get(*name).copied().unwrap_or(0);
                KernelStat {
                    name: (*name).to_string(),
                    loaded: true,
                    launches,
                    min_grid_ctas: u64::from(launches > 0),
                    max_grid_ctas: if launches > 0 { 48 } else { 0 },
                }
            })
            .collect()
    }

    fn uses_cuda_graphs(&self) -> bool {
        true
    }

    fn supports_prefix_cache(&self) -> bool {
        true
    }
}

pub fn default_mock_response(prompt: &str) -> String {
    if let Some(call) = mock_tool_call(prompt) {
        return call;
    }
    if prompt.to_ascii_lowercase().contains("json") {
        return "<|message_model|><|content_text|>{\"service\":\"auth\",\"status\":\"healthy\",\"latency_ms\":12.5,\"checks\":[\"ok\",\"ok\"]}<|content_model_end_sampling|>"
            .to_string();
    }
    "<|message_model|><|content_thinking|>Let me think about that.<|end_message|><|content_text|>Hello from the Perence Spark mock engine.<|content_model_end_sampling|>"
        .to_string()
}

fn mock_tool_call(prompt: &str) -> Option<String> {
    let declare_at = prompt.find("tool_declare")?;
    let tail = &prompt[declare_at..];
    let name_at = tail.find("\"name\":\"")? + "\"name\":\"".len();
    let name_end = tail[name_at..].find('"')? + name_at;
    let name = &tail[name_at..name_end];
    let user_at = prompt.rfind("<|message_user|>").unwrap_or(0);
    let user_text = &prompt[user_at..];
    if !user_text.to_ascii_lowercase().contains("call ") {
        return None;
    }
    let args = mock_tool_args(prompt, tail);
    Some(format!(
        "<|message_model|>{name}<|content_invoke_tool_json|>{{\"name\":\"{name}\",\"args\":{args}}}<|end_message|><|content_model_end_sampling|>"
    ))
}

fn word_after<'a>(text: &'a str, needle: &str) -> Option<&'a str> {
    let at = text.find(needle)? + needle.len();
    let word: String = text[at..]
        .chars()
        .skip_while(|c| c.is_whitespace())
        .take_while(|c| c.is_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    if word.is_empty() {
        None
    } else {
        let start = text[at..].find(|c: char| !c.is_whitespace())? + at;
        Some(&text[start..start + word.len()])
    }
}

fn mock_tool_args(prompt: &str, declare_tail: &str) -> String {
    let mut pairs: Vec<String> = Vec::new();
    if declare_tail.contains("\"region\"") {
        let region = word_after(prompt, "region ").unwrap_or("us-east");
        pairs.push(format!("\"region\":\"{region}\""));
    }
    if declare_tail.contains("\"window_minutes\"") {
        pairs.push("\"window_minutes\":15".to_string());
    }
    if declare_tail.contains("\"city\"") {
        let city = word_after(prompt, "city ").unwrap_or("SF");
        pairs.push(format!("\"city\":\"{city}\""));
    }
    if pairs.is_empty() {
        pairs.push("\"query\":\"value\"".to_string());
    }
    format!("{{{}}}", pairs.join(","))
}

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub id: String,
    pub prompt_tokens: Vec<u32>,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    pub reasoning_token_budget: Option<usize>,
    pub response_format_schema: Option<Value>,
    pub tools: Option<Value>,
    pub images: Vec<ProcessedImage>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FinalOutput {
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GenEvent {
    Parser(ParserEvent),
    Finished(Box<FinalOutput>),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct CancelHandle {
    flag: Arc<AtomicBool>,
}

impl CancelHandle {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }
}

impl Default for CancelHandle {
    fn default() -> Self {
        Self::new()
    }
}

pub struct SubmitOutcome {
    pub events: mpsc::UnboundedReceiver<GenEvent>,
    pub cancel: CancelHandle,
}

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub max_slots: usize,
    pub max_seq_len: usize,
    pub max_prefill_chunk: usize,
    pub kv_config: KvStateConfig,
    pub green_ctx_enabled: bool,
    pub l2_arena_bytes: usize,
    pub spec_enabled: bool,
    pub tokenizer_workers: usize,
}

impl SchedulerConfig {
    pub fn production(
        max_slots: usize,
        max_seq_len: usize,
        kv_dtype: qwen4_core::KvCacheDType,
    ) -> Self {
        let mut kv = KvStateConfig::full();
        kv.max_slots = max_slots.clamp(1, 64);
        kv.max_tokens = max_seq_len.max(1);
        kv.kv_dtype = kv_dtype;
        Self {
            max_slots: kv.max_slots,
            max_seq_len,
            max_prefill_chunk: DEFAULT_MAX_PREFILL_CHUNK,
            kv_config: kv,
            green_ctx_enabled: false,
            l2_arena_bytes: 0,
            spec_enabled: false,
            tokenizer_workers: ECORE_WORKERS,
        }
    }
}

struct SubmittedRequest {
    req: GenerationRequest,
    events_tx: mpsc::UnboundedSender<GenEvent>,
    cancel: CancelHandle,
}

pub struct SchedulerHandle {
    tx: mpsc::Sender<SubmittedRequest>,
    telemetry: Arc<Telemetry>,
    config: SchedulerConfig,
    tokenizer: Arc<InklingTokenizer>,
    ecore: EcorePool,
}

impl SchedulerHandle {
    pub fn spawn(
        config: SchedulerConfig,
        backend: Box<dyn EngineBackend>,
        tokenizer: Arc<InklingTokenizer>,
        telemetry: Arc<Telemetry>,
    ) -> Self {
        let (tx, rx) = mpsc::channel(1024);
        let grammar_vocab = Arc::new(grammar_vocab_for_tokenizer(&tokenizer));
        let worker = Worker {
            backend,
            tokenizer: Arc::clone(&tokenizer),
            grammar_vocab,
            rx,
            rx_closed: false,
            config: config.clone(),
            telemetry: Arc::clone(&telemetry),
            pool: InklingKvStatePool::new(config.kv_config.clone())
                .expect("scheduler KV pool config must validate"),
            green: GreenCtxScheduler::new(config.green_ctx_enabled),
            l2: L2Arena::from_bytes(config.l2_arena_bytes),
            active: Vec::new(),
        };
        telemetry.set_kv_total_pages(worker.pool.total_pages() as u64);
        std::thread::Builder::new()
            .name("perence-spark-worker".to_string())
            .spawn(move || worker.run())
            .expect("spawn GPU worker thread");
        Self {
            tx,
            telemetry,
            config,
            tokenizer,
            ecore: EcorePool::new(ECORE_WORKERS),
        }
    }

    pub fn telemetry(&self) -> Arc<Telemetry> {
        Arc::clone(&self.telemetry)
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn tokenizer(&self) -> Arc<InklingTokenizer> {
        Arc::clone(&self.tokenizer)
    }

    pub fn ecore(&self) -> &EcorePool {
        &self.ecore
    }

    pub fn submit(&self, req: GenerationRequest) -> SubmitOutcome {
        let (events_tx, events_rx) = mpsc::unbounded_channel();
        let cancel = CancelHandle::new();
        self.telemetry.record_request_started();
        let submitted = SubmittedRequest {
            req,
            events_tx,
            cancel: cancel.clone(),
        };
        if self.tx.try_send(submitted).is_err() {
            let (tx2, rx2) = mpsc::unbounded_channel();
            let _ = tx2.send(GenEvent::Error("scheduler unavailable".to_string()));
            return SubmitOutcome {
                events: rx2,
                cancel,
            };
        }
        SubmitOutcome {
            events: events_rx,
            cancel,
        }
    }

    pub async fn tokenize_rendered(&self, text: &str) -> Vec<u32> {
        let tokenizer = Arc::clone(&self.tokenizer);
        let workers = self.config.tokenizer_workers;
        let owned = text.to_string();
        self.ecore
            .run(move || tokenizer.encode_parallel(&owned, workers))
            .await
    }

    pub async fn preprocess_image_url(&self, url: &str) -> Result<ProcessedImage> {
        let owned = url.to_string();
        self.ecore
            .run(move || {
                crate::vision_preprocess::preprocess_data_url(&owned, &VisionConfig::default())
            })
            .await
    }
}

#[derive(Debug, Clone)]
pub struct EcorePool {
    semaphore: Arc<Semaphore>,
}

impl EcorePool {
    pub fn new(workers: usize) -> Self {
        Self {
            semaphore: Arc::new(Semaphore::new(workers.max(1))),
        }
    }

    pub async fn run<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let permit: OwnedSemaphorePermit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .expect("ecore semaphore closed");
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            f()
        })
        .await
        .expect("ecore blocking task panicked")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReqState {
    Prefill { cursor: usize },
    Decode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GrammarMode {
    None,
    SchemaContent,
    SchemaTool,
}

struct ActiveRequest {
    pool_slot: usize,
    prompt_tokens: Vec<u32>,
    cached_tokens: usize,
    sampling: SamplingParams,
    stop: Vec<String>,
    eos_id: u32,
    image_features: Vec<(usize, Vec<f32>)>,
    has_images: bool,
    parser: InklingResponseParser,
    decoder: IncrementalTokenDecoder<Arc<InklingTokenizer>>,
    grammar: Option<JsonGrammarState>,
    grammar_mode: GrammarMode,
    grammar_active: bool,
    rng: SeededRng,
    state: ReqState,
    last_token: u32,
    generated_tokens: usize,
    decode_steps: u64,
    decode_elapsed_us: u64,
    accept_hist: Vec<u32>,
    forced_end_message: bool,
    visible_text: String,
    admitted_at: Instant,
    first_token_at: Option<Instant>,
    events_tx: mpsc::UnboundedSender<GenEvent>,
    cancel: CancelHandle,
}

struct Worker {
    backend: Box<dyn EngineBackend>,
    tokenizer: Arc<InklingTokenizer>,
    grammar_vocab: Arc<GrammarVocab>,
    rx: mpsc::Receiver<SubmittedRequest>,
    rx_closed: bool,
    config: SchedulerConfig,
    telemetry: Arc<Telemetry>,
    pool: InklingKvStatePool,
    green: GreenCtxScheduler,
    l2: L2Arena,
    active: Vec<ActiveRequest>,
}

fn pin_worker_thread() {
    #[cfg(target_os = "linux")]
    {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            libc::CPU_SET(WORKER_CPU, &mut set);
            let _ = libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = WORKER_CPU;
    }
}

fn earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

fn truncate_at_stop(text: &str, stops: &[String]) -> String {
    match earliest_stop(text, stops) {
        Some(idx) => text[..idx].to_string(),
        None => text.to_string(),
    }
}

impl Worker {
    fn run(mut self) {
        pin_worker_thread();
        loop {
            if self.active.is_empty() && !self.rx_closed {
                match self.rx.blocking_recv() {
                    Some(submitted) => self.admit(submitted),
                    None => break,
                }
                loop {
                    match self.rx.try_recv() {
                        Ok(submitted) => self.admit(submitted),
                        Err(mpsc::error::TryRecvError::Disconnected) => {
                            self.rx_closed = true;
                            break;
                        }
                        Err(mpsc::error::TryRecvError::Empty) => break,
                    }
                }
                if self.active.is_empty() && self.rx_closed {
                    break;
                }
                continue;
            }
            if self.active.is_empty() {
                break;
            }
            match self.rx.try_recv() {
                Ok(submitted) => self.admit(submitted),
                Err(mpsc::error::TryRecvError::Disconnected) => self.rx_closed = true,
                Err(mpsc::error::TryRecvError::Empty) => {}
            }
            let processed = self.tick();
            if processed == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
            if self.rx_closed && self.active.is_empty() {
                break;
            }
        }
    }

    fn admit(&mut self, submitted: SubmittedRequest) {
        let SubmittedRequest {
            req,
            events_tx,
            cancel,
        } = submitted;
        let prompt_tokens = req.prompt_tokens.clone();
        if prompt_tokens.is_empty() {
            let _ = events_tx.send(GenEvent::Error("empty prompt".to_string()));
            return;
        }
        let (pool_slot, cow_plan, matched_tokens) =
            match self.pool.admit_with_prefix(&prompt_tokens) {
                Ok(v) => v,
                Err(err) => {
                    let _ = events_tx.send(GenEvent::Error(format!("KV slot unavailable: {err}")));
                    return;
                }
            };
        let (initial_cursor, cached_tokens) = if self.backend.supports_prefix_cache()
            && matched_tokens > 0
            && req.images.is_empty()
        {
            let cursor = matched_tokens.min(prompt_tokens.len().saturating_sub(1));
            if let Err(err) =
                self.backend
                    .apply_prefix_plan(pool_slot, cow_plan.as_ref(), cursor)
            {
                let _ = events_tx.send(GenEvent::Error(format!("prefix cache apply failed: {err}")));
                self.backend.reset_slot(pool_slot);
                let _ = self.pool.release(pool_slot);
                return;
            }
            (cursor, cursor)
        } else {
            (0, 0)
        };
        self.telemetry
            .record_prefill(prompt_tokens.len() as u64, cached_tokens as u64);

        let has_images = !req.images.is_empty();
        let mut image_features: Vec<(usize, Vec<f32>)> = Vec::new();
        if has_images {
            let image_token = self
                .tokenizer
                .special_token_id("<|unused_200054|>")
                .unwrap_or(crate::vision_preprocess::IMAGE_PLACEHOLDER_TOKEN_ID);
            let positions: Vec<usize> = prompt_tokens
                .iter()
                .enumerate()
                .filter(|(_, id)| **id == image_token)
                .map(|(pos, _)| pos)
                .collect();
            let mut tile_cursor = 0usize;
            for image in &req.images {
                if image.patches.is_empty() {
                    continue;
                }
                let row_width = image.patches[0].len();
                let flat: Vec<f32> = image.patches.iter().flatten().copied().collect();
                match self
                    .backend
                    .encode_vision(&flat, row_width, image.patches_h, image.patches_w)
                {
                    Ok(features) => {
                        let tiles = (image.patches_h / 2) * (image.patches_w / 2);
                        let rows = if tiles > 0 { tiles } else { image.patches.len().max(1) };
                        let dim = features.len() / rows;
                        for row in 0..rows {
                            if dim == 0 || tile_cursor >= positions.len() {
                                break;
                            }
                            let pos = positions[tile_cursor];
                            tile_cursor += 1;
                            image_features
                                .push((pos, features[row * dim..(row + 1) * dim].to_vec()));
                        }
                    }
                    Err(err) => {
                        let _ =
                            events_tx.send(GenEvent::Error(format!("vision encode failed: {err}")));
                        self.backend.reset_slot(pool_slot);
                        let _ = self.pool.release(pool_slot);
                        return;
                    }
                }
            }
        }

        let parser_config = ResponseParserConfig {
            reasoning_token_budget: req.reasoning_token_budget,
            ..ResponseParserConfig::default()
        };
        let (grammar, grammar_mode) = if let Some(schema) = &req.response_format_schema {
            (
                Some(JsonGrammarState::new(
                    SchemaNode::from_json_schema(schema),
                    false,
                    None,
                )),
                GrammarMode::SchemaContent,
            )
        } else if let Some(tools) = &req.tools
            && let Some(wrapper) = tool_grammar_schema(tools)
        {
            (
                Some(JsonGrammarState::new(
                    SchemaNode::from_json_schema(&wrapper),
                    false,
                    None,
                )),
                GrammarMode::SchemaTool,
            )
        } else {
            (None, GrammarMode::None)
        };
        let rng = match req.sampling.seed {
            Some(seed) => SeededRng::from_i64_seed(seed),
            None => SeededRng::from_seed(0x5EED_5EED_5EED_5EED),
        };
        self.active.push(ActiveRequest {
            pool_slot,
            prompt_tokens,
            cached_tokens,
            sampling: req.sampling.clone(),
            stop: req.stop.clone(),
            eos_id: self.tokenizer.eos_token_id(),
            image_features,
            has_images,
            parser: InklingResponseParser::new(parser_config),
            decoder: IncrementalTokenDecoder::new(Arc::clone(&self.tokenizer)),
            grammar,
            grammar_mode,
            grammar_active: false,
            rng,
            state: ReqState::Prefill {
                cursor: initial_cursor,
            },
            last_token: 0,
            generated_tokens: 0,
            decode_steps: 0,
            decode_elapsed_us: 0,
            accept_hist: Vec::new(),
            forced_end_message: false,
            visible_text: String::new(),
            admitted_at: Instant::now(),
            first_token_at: None,
            events_tx,
            cancel,
        });
    }

    fn tick(&mut self) -> usize {
        let mut processed = 0usize;

        let mut idx = self.active.len();
        while idx > 0 {
            idx -= 1;
            if self.active[idx].cancel.is_cancelled() {
                let act = self.active.remove(idx);
                self.telemetry.record_cancelled();
                self.release_slot(&act);
                let _ = act.events_tx.send(GenEvent::Error("cancelled".to_string()));
            }
        }
        self.update_tick_state();
        if self.active.is_empty() {
            return 0;
        }

        let mut i = 0usize;
        while i < self.active.len() {
            let ReqState::Prefill { cursor } = self.active[i].state else {
                i += 1;
                continue;
            };
            let prompt_len = self.active[i].prompt_tokens.len();
            let end = (cursor + self.config.max_prefill_chunk.max(1)).min(prompt_len);
            let slot = self.active[i].pool_slot;
            let chunk: Vec<u32> = self.active[i].prompt_tokens[cursor..end].to_vec();
            let feats: Vec<(usize, Vec<f32>)> = self.active[i]
                .image_features
                .iter()
                .filter(|(pos, _)| *pos >= cursor && *pos < end)
                .map(|(pos, v)| (pos - cursor, v.clone()))
                .collect();
            match self.backend.prefill_chunk(slot, &chunk, &feats) {
                Ok(logits_rows) => {
                    processed += 1;
                    if end >= prompt_len {
                        let Some(last_logits) = logits_rows.last() else {
                            self.finish_at(i, "stop");
                            continue;
                        };
                        let token = self.sample_for(i, last_logits);
                        self.active[i].state = ReqState::Decode;
                        if self.feed_token(i, token) {
                            self.finish_at(i, "stop");
                            continue;
                        }
                        if self.active[i].generated_tokens >= self.active[i].sampling.max_tokens
                            && self.active[i].sampling.max_tokens > 0
                        {
                            self.finish_at(i, "length");
                            continue;
                        }
                    } else {
                        self.active[i].state = ReqState::Prefill { cursor: end };
                    }
                }
                Err(err) => {
                    let act = self.active.remove(i);
                    self.release_slot(&act);
                    let _ = act
                        .events_tx
                        .send(GenEvent::Error(format!("prefill failed: {err}")));
                    continue;
                }
            }
            i += 1;
        }
        self.update_tick_state();
        if self.active.is_empty() {
            return processed;
        }

        let decode_indices: Vec<usize> = self
            .active
            .iter()
            .enumerate()
            .filter(|(_, a)| a.state == ReqState::Decode)
            .map(|(idx, _)| idx)
            .collect();
        if decode_indices.is_empty() {
            return processed;
        }
        let mut batched: Vec<usize> = Vec::new();
        let mut finished_now: Vec<usize> = Vec::new();
        for &idx in &decode_indices {
            let spec_done = self.config.spec_enabled && self.try_spec_round(idx);
            if spec_done {
                processed += 1;
                if self.active[idx].parser.is_finished()
                    || (self.active[idx].sampling.max_tokens > 0
                        && self.active[idx].generated_tokens
                            >= self.active[idx].sampling.max_tokens)
                {
                    finished_now.push(idx);
                }
            } else {
                batched.push(idx);
            }
        }
        if !batched.is_empty() {
            let slots: Vec<usize> = batched
                .iter()
                .map(|&idx| self.active[idx].pool_slot)
                .collect();
            let tokens: Vec<u32> = batched
                .iter()
                .map(|&idx| self.active[idx].last_token)
                .collect();
            let decode_started = Instant::now();
            match self.backend.decode_step(&slots, &tokens) {
                Ok(logits_rows) => {
                    let step_elapsed = decode_started.elapsed();
                    let step_us = step_elapsed.as_micros() as u64;
                    processed += 1;
                    self.telemetry
                        .record_decode_step_duration(self.backend.uses_cuda_graphs(), step_elapsed);
                    for (row, &idx) in logits_rows.iter().zip(batched.iter()) {
                        self.active[idx].decode_steps += 1;
                        self.active[idx].decode_elapsed_us += step_us;
                        let token = self.sample_for(idx, row);
                        if self.feed_token(idx, token)
                            || (self.active[idx].sampling.max_tokens > 0
                                && self.active[idx].generated_tokens
                                    >= self.active[idx].sampling.max_tokens)
                        {
                            finished_now.push(idx);
                        }
                    }
                }
                Err(err) => {
                    let mut descending = batched.clone();
                    descending.sort_unstable_by(|a, b| b.cmp(a));
                    for idx in descending {
                        let act = self.active.remove(idx);
                        self.release_slot(&act);
                        let _ = act
                            .events_tx
                            .send(GenEvent::Error(format!("decode failed: {err}")));
                    }
                    self.update_tick_state();
                    return processed;
                }
            }
        }
        finished_now.sort_unstable();
        finished_now.dedup();
        for &idx in finished_now.iter().rev() {
            let reason = if self.active[idx].sampling.max_tokens > 0
                && self.active[idx].generated_tokens >= self.active[idx].sampling.max_tokens
                && !self.active[idx].parser.is_finished()
            {
                "length"
            } else {
                "stop"
            };
            self.finish_at(idx, reason);
        }
        self.update_tick_state();
        processed
    }

    fn try_spec_round(&mut self, idx: usize) -> bool {
        let slot = self.active[idx].pool_slot;
        let context = self.active[idx].last_token;
        let width = self.backend.spec_width().clamp(1, 7);
        let drafts = self.backend.draft_tokens(slot, context, width);
        if drafts.is_empty() {
            return false;
        }
        let spec_started = Instant::now();
        match self.backend.speculate_and_verify(slot, context, &drafts) {
            Ok(outcome) => {
                let spec_elapsed = spec_started.elapsed();
                let spec_us = spec_elapsed.as_micros() as u64;
                self.telemetry
                    .record_decode_step_duration(self.backend.uses_cuda_graphs(), spec_elapsed);
                self.telemetry
                    .record_spec_round(outcome.tokens.len() as u64, outcome.width_used <= 4);
                self.active[idx].decode_steps += 1;
                self.active[idx].decode_elapsed_us += spec_us;
                self.active[idx].accept_hist.push(outcome.accepted as u32);
                for token in outcome.tokens {
                    if self.feed_token(idx, token) {
                        break;
                    }
                    let act = &self.active[idx];
                    if act.sampling.max_tokens > 0
                        && act.generated_tokens >= act.sampling.max_tokens
                    {
                        break;
                    }
                }
                true
            }
            Err(_) => false,
        }
    }

    fn sample_for(&mut self, idx: usize, logits: &[f32]) -> u32 {
        let act = &mut self.active[idx];
        if act.first_token_at.is_none() {
            act.first_token_at = Some(Instant::now());
        }
        let mask = if act.grammar_active
            && let Some(grammar) = act.grammar.as_ref()
        {
            let vocab = Arc::clone(&self.grammar_vocab);
            let started = Instant::now();
            let built = grammar.build_token_mask(&vocab);
            self.telemetry
                .record_grammar_mask(started.elapsed().as_micros() as u64);
            Some(built)
        } else {
            None
        };
        sample_token(logits, &act.sampling, &mut act.rng, mask.as_deref())
    }

    fn feed_token(&mut self, idx: usize, token_id: u32) -> bool {
        let act = &mut self.active[idx];
        act.last_token = token_id;
        if act.first_token_at.is_none() {
            act.first_token_at = Some(Instant::now());
        }
        let was_grammar_active = act.grammar_active;
        let text = act.decoder.push_token(token_id);
        let events = act.parser.push_token(&text);

        let is_content_marker = text == crate::chat_template::CONTENT_TEXT;
        let is_invoke_marker = text == crate::chat_template::CONTENT_INVOKE_TOOL_JSON;
        let is_end_message = text == crate::chat_template::END_MESSAGE;
        let is_thinking = text == crate::chat_template::CONTENT_THINKING;
        if was_grammar_active
            && !is_content_marker
            && !is_invoke_marker
            && !is_end_message
            && !is_thinking
            && token_id != act.eos_id
            && let Some(grammar) = act.grammar.as_mut()
        {
            let bytes: Vec<u8> = self
                .tokenizer
                .decode_single_token_bytes(token_id)
                .map(<[u8]>::to_vec)
                .unwrap_or_default();
            let _ = grammar.advance_bytes(token_id as i32, bytes.as_slice(), false);
        }
        match act.grammar_mode {
            GrammarMode::SchemaContent if is_content_marker => act.grammar_active = true,
            GrammarMode::SchemaTool if is_invoke_marker => act.grammar_active = true,
            _ => {}
        }
        if is_end_message || is_thinking {
            act.grammar_active = false;
        }

        let stop_hit = Self::forward_events(act, events);
        if token_id != act.eos_id {
            act.generated_tokens += 1;
            let _ = self.pool.grow(
                act.pool_slot,
                act.prompt_tokens.len() + act.generated_tokens,
            );
        }
        if stop_hit {
            act.parser.finish();
            return true;
        }
        if act.parser.is_finished() {
            return true;
        }
        if act.parser.should_force_end_message() && !act.forced_end_message {
            act.forced_end_message = true;
            let forced = act.parser.push_token(crate::chat_template::END_MESSAGE);
            act.grammar_active = false;
            let _ = Self::forward_events(act, forced);
        }
        act.parser.is_finished()
    }

    fn forward_events(act: &mut ActiveRequest, events: Vec<ParserEvent>) -> bool {
        let mut stop_hit = false;
        for mut event in events {
            let text_slot = match &mut event {
                ParserEvent::ReasoningDelta(s)
                | ParserEvent::ContentDelta(s)
                | ParserEvent::ToolErrorDelta(s) => Some(s),
                _ => None,
            };
            if let Some(s) = text_slot {
                if !act.stop.is_empty() {
                    let before = act.visible_text.len();
                    act.visible_text.push_str(s);
                    if let Some(at) = earliest_stop(&act.visible_text, &act.stop) {
                        if at <= before {
                            s.clear();
                        } else {
                            s.truncate(at - before);
                        }
                        act.visible_text.truncate(at);
                        stop_hit = true;
                    }
                } else {
                    act.visible_text.push_str(s);
                }
                if s.is_empty() {
                    continue;
                }
            }
            let _ = act.events_tx.send(GenEvent::Parser(event));
        }
        stop_hit
    }

    fn finish_at(&mut self, idx: usize, reason: &str) {
        let mut act = self.active.remove(idx);
        let flush = act.parser.finish();
        let mut throwaway = Vec::new();
        if !flush.is_empty() {
            for event in flush {
                if matches!(event, ParserEvent::Finished { .. }) {
                    continue;
                }
                throwaway.push(event);
            }
            let _ = Self::forward_events(&mut act, throwaway);
        }
        self.release_slot(&act);
        let response = act.parser.response().clone();
        let reasoning = truncate_at_stop(&response.reasoning_content, &act.stop);
        let content = truncate_at_stop(&response.content, &act.stop);
        let finish_reason = if reason == "length" {
            "length".to_string()
        } else if !response.tool_calls.is_empty() {
            "tool_calls".to_string()
        } else {
            "stop".to_string()
        };
        let ttft_ms = act
            .first_token_at
            .map(|t| t.duration_since(act.admitted_at).as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let verify_ms = act.decode_elapsed_us as f64 / 1000.0;
        let mut hist = act.accept_hist.clone();
        if hist.len() > 16 {
            hist.drain(..hist.len() - 16);
        }
        self.telemetry
            .record_completion_tokens(act.generated_tokens as u64);
        self.telemetry.record_last_request(
            act.prompt_tokens.len() as u64,
            act.cached_tokens as u64,
            act.generated_tokens as u64,
            ttft_ms,
            act.decode_steps,
            verify_ms,
            hist,
        );
        let output = FinalOutput {
            finish_reason,
            prompt_tokens: act.prompt_tokens.len(),
            cached_tokens: act.cached_tokens,
            completion_tokens: act.generated_tokens,
            reasoning_content: reasoning,
            content,
            tool_calls: response.tool_calls.clone(),
        };
        self.update_tick_state();
        let _ = act.events_tx.send(GenEvent::Finished(Box::new(output)));
    }

    fn release_slot(&mut self, act: &ActiveRequest) {
        SlotRelease::release(&mut self.pool, act);
        self.backend.reset_slot(act.pool_slot);
    }

    fn update_tick_state(&mut self) {
        let prefill_remaining: usize = self
            .active
            .iter()
            .map(|a| match a.state {
                ReqState::Prefill { cursor } => a.prompt_tokens.len().saturating_sub(cursor),
                ReqState::Decode => 0,
            })
            .sum();
        let has_decode = self.active.iter().any(|a| a.state == ReqState::Decode);
        let has_vision = self.active.iter().any(|a| a.has_images);
        let kv_bytes = self.pool.telemetry().global_bytes_used;
        let before = self.green.current();
        let ladder = self
            .green
            .decide(prefill_remaining, kv_bytes, has_vision, has_decode);
        if ladder != before {
            self.backend.apply_green_ladder(ladder);
        }
        let phase = if self
            .active
            .iter()
            .any(|a| matches!(a.state, ReqState::Prefill { .. }))
        {
            L2Phase::Prefill
        } else if self.active.len() <= 1 && has_decode {
            L2Phase::SoloDecode
        } else {
            L2Phase::Mixed
        };
        self.l2.decide(phase);
        self.telemetry.update_green(self.green.snapshot());
        self.telemetry.update_l2(
            self.l2.snapshot(),
            phase == L2Phase::Prefill,
            phase == L2Phase::SoloDecode,
        );
        let mut pages: HashSet<u32> = HashSet::new();
        for act in &self.active {
            if let Ok(table) = self.pool.page_table(act.pool_slot) {
                pages.extend(table.iter().copied());
            }
        }
        self.telemetry.update_active(
            self.active.len() as u64,
            pages.len() as u64,
            self.active.len() as u64,
        );
        self.telemetry
            .update_kernels(self.backend.kernel_snapshot());
    }
}

struct SlotRelease;

impl SlotRelease {
    fn release(pool: &mut InklingKvStatePool, act: &ActiveRequest) {
        let _ = pool.insert_prefix(act.pool_slot, &act.prompt_tokens);
        let _ = pool.release(act.pool_slot);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tokenizer::InklingTokenizer;
    use std::collections::HashMap;

    pub(crate) fn test_tokenizer() -> Arc<InklingTokenizer> {
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
        for b in 0u8..=255 {
            ranks.insert(vec![b], u32::from(b));
        }
        ranks.insert(b"Hello".to_vec(), 256);
        let specials: HashMap<u32, String> = [
            (257, "<|message_model|>"),
            (258, "<|content_text|>"),
            (259, "<|content_thinking|>"),
            (260, "<|end_message|>"),
            (261, "<|content_model_end_sampling|>"),
            (262, "<|content_invoke_tool_json|>"),
            (263, "<|unused_200054|>"),
            (264, "<|message_user|>"),
        ]
        .into_iter()
        .map(|(id, s)| (id, s.to_string()))
        .collect();
        Arc::new(InklingTokenizer::from_in_memory(ranks, specials).unwrap())
    }

    pub(crate) fn small_kv_config() -> KvStateConfig {
        KvStateConfig {
            kv_dtype: qwen4_core::KvCacheDType::FP8E4M3,
            page_size: 4,
            max_slots: 8,
            max_tokens: 4096,
            num_global_visits: 2,
            num_local_visits: 3,
            sliding_window: 64,
            num_kv_heads: 1,
            head_dim: 2,
            hidden: 4,
            window_pins: 4,
        }
    }

    pub(crate) fn test_config(chunk: usize, spec: bool) -> SchedulerConfig {
        SchedulerConfig {
            max_slots: 8,
            max_seq_len: 4096,
            max_prefill_chunk: chunk,
            kv_config: small_kv_config(),
            green_ctx_enabled: true,
            l2_arena_bytes: 0,
            spec_enabled: spec,
            tokenizer_workers: 2,
        }
    }

    fn test_handle(
        backend: Box<dyn EngineBackend>,
        config: SchedulerConfig,
    ) -> (SchedulerHandle, Arc<InklingTokenizer>, Arc<Telemetry>) {
        let tokenizer = test_tokenizer();
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            config,
            backend,
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        (handle, tokenizer, telemetry)
    }

    fn plain_request(tokenizer: &InklingTokenizer, sampling: SamplingParams) -> GenerationRequest {
        GenerationRequest {
            id: "test-req".to_string(),
            prompt_tokens: tokenizer.encode("hello world prompt"),
            sampling,
            stop: Vec::new(),
            reasoning_token_budget: None,
            response_format_schema: None,
            tools: None,
            images: Vec::new(),
        }
    }

    #[test]
    fn real_backend_draft_and_reset_delegate_to_engine() {
        let cfg = inkling2_model::EngineConfig::new(inkling2_core::Inkling2Config::inkling2_mini());
        let weights = inkling2_model::CpuWeights::synthetic(
            inkling2_model::CpuRefConfig::small(),
            7,
        );
        let mut engine =
            inkling2_model::InklingGpuEngine::new_cpu_fallback(cfg, weights).unwrap();
        engine.set_drafter(Some(inkling2_core::DrafterKind::DFlash2));
        let mut backend = RealEngineBackend::new(engine);
        assert!(backend.draft_tokens(0, 5, 4).is_empty());
        backend.prefill_chunk(0, &[3, 4], &[]).unwrap();
        assert_eq!(backend.engine().seq_len(0), 2);
        backend.reset_slot(0);
        assert_eq!(backend.engine().seq_len(0), 0);
        assert!(backend.draft_tokens(0, 5, 4).is_empty());
        let tok = test_tokenizer();
        let mut mock = MockEngine::new(tok);
        mock.prefill_chunk(0, &[65], &[]).unwrap();
        mock.reset_slot(0);
        assert!(mock.draft_tokens(0, 0, 4).is_empty());
    }

    async fn collect_finished(mut rx: mpsc::UnboundedReceiver<GenEvent>) -> FinalOutput {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let event = tokio::time::timeout_at(deadline, rx.recv())
                .await
                .expect("generation timed out")
                .expect("event channel closed early");
            match event {
                GenEvent::Finished(out) => return *out,
                GenEvent::Error(e) => panic!("unexpected generation error: {e}"),
                GenEvent::Parser(_) => {}
            }
        }
    }

    #[test]
    fn seeded_rng_is_deterministic_and_spreads() {
        let mut a = SeededRng::from_seed(42);
        let mut b = SeededRng::from_seed(42);
        let seq_a: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        assert_eq!(seq_a, seq_b);
        assert!(seq_a.iter().all(|v| *v != 0));
        let mut c = SeededRng::from_seed(43);
        assert_ne!(c.next_u64(), seq_a[0]);
        let mut d = SeededRng::from_seed(7);
        for _ in 0..100 {
            let v = d.next_f64();
            assert!((0.0..1.0).contains(&v));
        }
    }

    #[test]
    fn sample_token_greedy_topk_topp_and_mask_rules() {
        let logits = [0.0f32, 2.0, 1.0, 3.0];
        let greedy = SamplingParams::default();
        let mut rng = SeededRng::from_seed(1);
        assert_eq!(sample_token(&logits, &greedy, &mut rng, None), 3);

        let mut mask = vec![0u32; 1];
        mask[0] = 0b0100;
        assert_eq!(sample_token(&logits, &greedy, &mut rng, Some(&mask)), 2);

        let params = SamplingParams {
            temperature: 0.7,
            top_p: 1.0,
            top_k: 0,
            seed: Some(9),
            max_tokens: 1,
        };
        let run = |params: &SamplingParams| {
            let mut r = SeededRng::from_i64_seed(params.seed.unwrap());
            (0..16)
                .map(|_| sample_token(&logits, params, &mut r, None))
                .collect::<Vec<u32>>()
        };
        assert_eq!(run(&params), run(&params));

        let top1 = SamplingParams {
            top_k: 1,
            ..params.clone()
        };
        let mut r = SeededRng::from_i64_seed(9);
        for _ in 0..8 {
            assert_eq!(sample_token(&logits, &top1, &mut r, None), 3);
        }
    }

    #[test]
    fn reasoning_budget_maps_effort_values_to_core_tokens() {
        assert_eq!(reasoning_token_budget(0.0, 1_000_000), 0);
        assert_eq!(reasoning_token_budget(0.1, 1_000_000), 512);
        assert_eq!(reasoning_token_budget(0.2, 1_000_000), 1024);
        assert_eq!(reasoning_token_budget(0.7, 1_000_000), 2048);
        assert_eq!(reasoning_token_budget(0.9, 1_000_000), 4096);
        assert_eq!(reasoning_token_budget(0.99, 3000), 3000);
    }

    #[test]
    fn tool_grammar_schema_wraps_name_enum_and_anyof_params() {
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"], "additionalProperties": false}
            }
        }]);
        let schema = tool_grammar_schema(&tools).expect("wrapper schema");
        assert_eq!(schema["type"], "object");
        assert_eq!(
            schema["properties"]["name"]["enum"],
            serde_json::json!(["lookup"])
        );
        assert_eq!(schema["required"], serde_json::json!(["name", "args"]));
        assert_eq!(schema["additionalProperties"], false);
        assert!(tool_grammar_schema(&serde_json::json!([])).is_none());
    }

    #[tokio::test]
    async fn scripted_mock_generates_plain_content_end_to_end() {
        let tokenizer = test_tokenizer();
        let backend = MockEngine::scripted(
            Arc::clone(&tokenizer),
            vec![
                "<|message_model|><|content_text|>Hello there<|content_model_end_sampling|>"
                    .to_string(),
            ],
        );
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, false),
            Box::new(backend),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let outcome = handle.submit(plain_request(&tokenizer, SamplingParams::default()));
        let finished = collect_finished(outcome.events).await;
        assert_eq!(finished.content, "Hello there");
        assert_eq!(finished.finish_reason, "stop");
        assert!(finished.completion_tokens > 0);
        assert_eq!(telemetry.active_batch(), 0);
        assert_eq!(telemetry.total_requests(), 1);
    }

    #[tokio::test]
    async fn stop_sequence_truncates_final_content() {
        let tokenizer = test_tokenizer();
        let backend = MockEngine::scripted(
            Arc::clone(&tokenizer),
            vec![
                "<|message_model|><|content_text|>HelloSTOPtrailing<|content_model_end_sampling|>"
                    .to_string(),
            ],
        );
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, false),
            Box::new(backend),
            Arc::clone(&tokenizer),
            telemetry,
        );
        let mut req = plain_request(&tokenizer, SamplingParams::default());
        req.stop = vec!["STOP".to_string()];
        let outcome = handle.submit(req);
        let finished = collect_finished(outcome.events).await;
        assert_eq!(finished.content, "Hello");
    }

    #[tokio::test]
    async fn reasoning_budget_forces_end_message_cleanly() {
        let tokenizer = test_tokenizer();
        let thinking = "a".repeat(40);
        let script = format!(
            "<|message_model|><|content_thinking|>{thinking}<|end_message|><|content_text|>done<|content_model_end_sampling|>"
        );
        let backend = MockEngine::scripted(Arc::clone(&tokenizer), vec![script]);
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, false),
            Box::new(backend),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let mut req = plain_request(&tokenizer, SamplingParams::default());
        req.reasoning_token_budget = Some(2);
        let outcome = handle.submit(req);
        let finished = collect_finished(outcome.events).await;
        assert!(
            finished.reasoning_content.len() <= 4,
            "reasoning leaked past budget: {:?}",
            finished.reasoning_content
        );
        assert!(finished.content.contains("done"));
    }

    #[tokio::test]
    async fn speculation_drives_concurrent_spec_counters() {
        let tokenizer = test_tokenizer();
        let backend = MockEngine::scripted(
            Arc::clone(&tokenizer),
            vec![
                "<|message_model|><|content_text|>speculative content here<|content_model_end_sampling|>"
                    .to_string(),
            ],
        );
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, true),
            Box::new(backend),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let outcome = handle.submit(plain_request(&tokenizer, SamplingParams::default()));
        let finished = collect_finished(outcome.events).await;
        assert_eq!(finished.content, "speculative content here");
        let profile = telemetry.profile_json(true);
        assert!(
            profile["concurrent_spec"]["rounds"].as_u64().unwrap_or(0) > 0,
            "spec rounds must be counted: {profile}"
        );
    }

    #[tokio::test]
    async fn cancellation_stops_within_steps_and_leaks_no_active_slot() {
        let tokenizer = test_tokenizer();
        let long_script = format!(
            "<|message_model|><|content_text|>{}<|content_model_end_sampling|>",
            "x".repeat(400)
        );
        let backend = MockEngine::scripted(Arc::clone(&tokenizer), vec![long_script])
            .with_step_delay(Duration::from_millis(25));
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, false),
            Box::new(backend),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let mut req = plain_request(&tokenizer, SamplingParams::default());
        req.sampling.max_tokens = 10_000;
        let outcome = handle.submit(req);
        let mut rx = outcome.events;
        let first = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("first event timeout")
            .expect("channel closed");
        assert!(matches!(first, GenEvent::Parser(_)));
        outcome.cancel.cancel();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let mut saw_cancelled = false;
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout_at(deadline, rx.recv()).await {
                Ok(Some(GenEvent::Error(e))) if e == "cancelled" => {
                    saw_cancelled = true;
                    break;
                }
                Ok(Some(_)) => {}
                _ => break,
            }
        }
        assert!(saw_cancelled);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline && telemetry.active_batch() > 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(telemetry.active_batch(), 0);
        assert!(telemetry.cancelled_requests() >= 1);
        let health = telemetry.coverage_json();
        assert_eq!(health["health"]["active_kv_pages"], 0);
        assert_eq!(health["health"]["active_ssm_slots"], 0);
    }

    #[tokio::test]
    async fn prefix_cache_reports_cached_tokens_on_repeat_prompt() {
        let tokenizer = test_tokenizer();
        let script = "<|message_model|><|content_text|>cached reply<|content_model_end_sampling|>"
            .to_string();
        let backend = MockEngine::scripted(Arc::clone(&tokenizer), vec![script.clone(), script]);
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, false),
            Box::new(backend),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let mut req = plain_request(&tokenizer, SamplingParams::default());
        req.prompt_tokens = tokenizer.encode("shared prefix prompt tokens here");
        let first = collect_finished(handle.submit(req.clone()).events).await;
        assert_eq!(first.cached_tokens, 0);
        let second = collect_finished(handle.submit(req).events).await;
        assert!(
            second.cached_tokens > 0,
            "repeat prompt must hit the prefix cache, got {}",
            second.cached_tokens
        );
        assert_eq!(second.content, "cached reply");
    }

    struct RecordingBackend {
        inner: MockEngine,
        decode_inputs: Arc<std::sync::Mutex<Vec<u32>>>,
    }

    impl EngineBackend for RecordingBackend {
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn prefill_chunk(
            &mut self,
            slot: usize,
            tokens: &[u32],
            image_features: &[(usize, Vec<f32>)],
        ) -> Result<Vec<Vec<f32>>> {
            self.inner.prefill_chunk(slot, tokens, image_features)
        }
        fn decode_step(
            &mut self,
            slots: &[usize],
            tokens: &[u32],
        ) -> Result<Vec<Vec<f32>>> {
            self.decode_inputs.lock().unwrap().extend(tokens.iter().copied());
            self.inner.decode_step(slots, tokens)
        }
        fn speculate_and_verify(
            &mut self,
            slot: usize,
            context_token: u32,
            draft_tokens: &[u32],
        ) -> Result<SpeculateOutcome> {
            self.inner
                .speculate_and_verify(slot, context_token, draft_tokens)
        }
        fn encode_vision(
            &mut self,
            patches: &[f32],
            vision_hidden: usize,
            grid_h: usize,
            grid_w: usize,
        ) -> Result<Vec<f32>> {
            self.inner.encode_vision(patches, vision_hidden, grid_h, grid_w)
        }
        fn kernel_snapshot(&self) -> Vec<KernelStat> {
            self.inner.kernel_snapshot()
        }
    }

    #[tokio::test]
    async fn decode_step_receives_sampled_tokens_not_zero() {
        let tokenizer = test_tokenizer();
        let backend = MockEngine::scripted(Arc::clone(&tokenizer), vec!["Hi!".to_string()]);
        let recorded = Arc::new(std::sync::Mutex::new(Vec::new()));
        let recording = RecordingBackend {
            inner: backend,
            decode_inputs: Arc::clone(&recorded),
        };
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, false),
            Box::new(recording),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let mut req = plain_request(
            &tokenizer,
            SamplingParams {
                max_tokens: 3,
                ..SamplingParams::default()
            },
        );
        req.prompt_tokens = tokenizer.encode("hello world prompt");
        let _finished = collect_finished(handle.submit(req).events).await;
        assert_eq!(*recorded.lock().unwrap(), vec![72, 105]);
    }

    #[tokio::test]
    async fn chunked_prefill_and_grammar_json_stay_valid() {
        let tokenizer = test_tokenizer();
        let backend = MockEngine::scripted(
            Arc::clone(&tokenizer),
            vec![
                "<|message_model|><|content_text|>{\"service\":\"auth\",\"status\":\"healthy\",\"latency_ms\":12.5,\"checks\":[\"ok\"]}<|content_model_end_sampling|>"
                    .to_string(),
            ],
        );
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(3, false),
            Box::new(backend),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let mut req = plain_request(&tokenizer, SamplingParams::default());
        req.response_format_schema = Some(serde_json::json!({
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "status": {"type": "string", "enum": ["healthy", "degraded"]},
                "latency_ms": {"type": "number"},
                "checks": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["service", "status", "latency_ms", "checks"],
            "additionalProperties": false,
        }));
        let finished = collect_finished(handle.submit(req).events).await;
        let parsed: Value = serde_json::from_str(&finished.content).expect("strict JSON");
        assert_eq!(parsed["status"], "healthy");
        assert!(
            telemetry.profile_json(true)["grammar_mask_steps_total"]
                .as_u64()
                .unwrap_or(0)
                > 0
        );
    }

    #[tokio::test]
    async fn tool_grammar_produces_valid_tool_call() {
        let tokenizer = test_tokenizer();
        let backend = MockEngine::scripted(
            Arc::clone(&tokenizer),
            vec![
                "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"q\":\"perence\"}}<|end_message|><|content_model_end_sampling|>"
                    .to_string(),
            ],
        );
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, false),
            Box::new(backend),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let mut req = plain_request(&tokenizer, SamplingParams::default());
        req.tools = Some(serde_json::json!([{
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"], "additionalProperties": false}
            }
        }]));
        let finished = collect_finished(handle.submit(req).events).await;
        assert_eq!(finished.finish_reason, "tool_calls", "got: {finished:?}");
        assert_eq!(finished.tool_calls.len(), 1);
        assert_eq!(finished.tool_calls[0].name, "lookup");
        assert_eq!(finished.tool_calls[0].arguments["q"], "perence");
    }

    #[tokio::test]
    async fn vision_request_flows_through_encode_and_prefill() {
        let tokenizer = test_tokenizer();
        let backend = MockEngine::scripted(
            Arc::clone(&tokenizer),
            vec![
                "<|message_model|><|content_text|>I see a red square<|content_model_end_sampling|>"
                    .to_string(),
            ],
        );
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, false),
            Box::new(backend),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let rgba: Vec<u8> = (0..40 * 40 * 4).map(|i| (i % 251) as u8).collect();
        let image = crate::vision_preprocess::preprocess_rgba(
            40,
            40,
            &rgba,
            &crate::vision_preprocess::VisionConfig::default(),
        )
        .unwrap();
        let mut req = plain_request(&tokenizer, SamplingParams::default());
        let mut tokens = tokenizer.encode("describe ");
        tokens.push(tokenizer.special_token_id("<|unused_200054|>").unwrap());
        req.prompt_tokens = tokens;
        req.images = vec![image];
        let finished = collect_finished(handle.submit(req).events).await;
        assert_eq!(finished.content, "I see a red square");
    }

    #[tokio::test]
    async fn real_cpu_fallback_backend_generates_bounded_tokens() {
        let tokenizer = test_tokenizer();
        let weights =
            inkling2_model::CpuWeights::synthetic(inkling2_model::CpuRefConfig::small(), 7);
        let mut engine_config =
            inkling2_model::EngineConfig::new(inkling2_core::Inkling2Config::inkling2_mini());
        engine_config.max_slots = 4;
        let engine = InklingGpuEngine::new_cpu_fallback(engine_config, weights).unwrap();
        let backend = RealEngineBackend::new(engine);
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2, false),
            Box::new(backend),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let mut req = plain_request(&tokenizer, SamplingParams::default());
        req.prompt_tokens = (0..8).map(|i| (i % 31) + 1).collect();
        req.sampling.max_tokens = 4;
        let finished = collect_finished(handle.submit(req).events).await;
        assert_eq!(finished.completion_tokens, 4);
        assert_eq!(finished.finish_reason, "length");
    }

    #[tokio::test]
    async fn ecore_tokenize_matches_sequential_encode() {
        let (handle, tokenizer, _) = test_handle(
            Box::new(MockEngine::new(test_tokenizer())),
            test_config(2048, false),
        );
        let text = "Hello tokenize me <|message_model|> with specials";
        let via_pool = handle.tokenize_rendered(text).await;
        assert_eq!(via_pool, tokenizer.encode(text));
    }

    #[test]
    fn default_mock_tool_call_extracts_name_and_args() {
        let prompt = "<|message_system|>tool_declare<|content_xml|>{\"description\":\"\",\"name\":\"get_cluster_metrics\",\"parameters\":{\"type\":\"object\",\"properties\":{\"region\":{\"type\":\"string\"},\"window_minutes\":{\"type\":\"integer\"}},\"required\":[\"region\",\"window_minutes\"],\"additionalProperties\":false},\"type\":\"function\"}<|end_message|><|message_user|><|content_text|>Call get_cluster_metrics for region eu-west over the last 15 minutes.<|end_message|>";
        let response = default_mock_response(prompt);
        assert!(response.contains("get_cluster_metrics"), "{response}");
        assert!(response.contains("\"region\":\"eu-west\""), "{response}");
        assert!(response.contains("\"window_minutes\":15"), "{response}");
        assert!(response.contains("<|content_invoke_tool_json|>"));
    }

    #[test]
    fn pin_does_not_panic_on_this_host() {
        pin_worker_thread();
    }

    #[tokio::test]
    async fn empty_prompt_is_rejected_without_slot_leak() {
        let tokenizer = test_tokenizer();
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, false),
            Box::new(MockEngine::new(Arc::clone(&tokenizer))),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let mut req = plain_request(&tokenizer, SamplingParams::default());
        req.prompt_tokens.clear();
        let outcome = handle.submit(req);
        let mut rx = outcome.events;
        let event = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("error event timeout")
            .expect("channel closed");
        assert!(matches!(event, GenEvent::Error(_)));
        assert_eq!(telemetry.active_batch(), 0);
    }

    struct OrderRecordingBackend {
        inner: MockEngine,
        events: Arc<std::sync::Mutex<Vec<String>>>,
        prefix_supported: bool,
        prefill_delay: Duration,
    }

    impl EngineBackend for OrderRecordingBackend {
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        fn prefill_chunk(
            &mut self,
            slot: usize,
            tokens: &[u32],
            image_features: &[(usize, Vec<f32>)],
        ) -> Result<Vec<Vec<f32>>> {
            self.events
                .lock()
                .unwrap()
                .push(format!("prefill:{slot}:{}", tokens.len()));
            if !self.prefill_delay.is_zero() {
                std::thread::sleep(self.prefill_delay);
            }
            self.inner.prefill_chunk(slot, tokens, image_features)
        }

        fn decode_step(&mut self, slots: &[usize], tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
            self.inner.decode_step(slots, tokens)
        }

        fn reset_slot(&mut self, slot: usize) {
            self.events.lock().unwrap().push(format!("reset:{slot}"));
            self.inner.reset_slot(slot);
        }

        fn supports_prefix_cache(&self) -> bool {
            self.prefix_supported
        }

        fn apply_prefix_plan(
            &mut self,
            slot: usize,
            _cow_plan: Option<&inkling2_model::kv_state::BoundaryCopyPlan>,
            cached_tokens: usize,
        ) -> Result<()> {
            self.events
                .lock()
                .unwrap()
                .push(format!("apply_prefix:{slot}:{cached_tokens}"));
            Ok(())
        }

        fn speculate_and_verify(
            &mut self,
            slot: usize,
            context_token: u32,
            draft_tokens: &[u32],
        ) -> Result<SpeculateOutcome> {
            self.inner
                .speculate_and_verify(slot, context_token, draft_tokens)
        }

        fn encode_vision(
            &mut self,
            patches: &[f32],
            vision_hidden: usize,
            grid_h: usize,
            grid_w: usize,
        ) -> Result<Vec<f32>> {
            self.inner
                .encode_vision(patches, vision_hidden, grid_h, grid_w)
        }

        fn kernel_snapshot(&self) -> Vec<KernelStat> {
            self.inner.kernel_snapshot()
        }
    }

    #[tokio::test]
    async fn release_slot_pins_prefix_before_reset_and_skips_prefill_only_when_supported() {
        let tokenizer = test_tokenizer();
        let script = "<|message_model|><|content_text|>ok<|content_model_end_sampling|>".to_string();
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let backend = OrderRecordingBackend {
            inner: MockEngine::scripted(Arc::clone(&tokenizer), vec![script.clone(), script]),
            events: Arc::clone(&events),
            prefix_supported: true,
            prefill_delay: Duration::ZERO,
        };
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, false),
            Box::new(backend),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let mut req = plain_request(&tokenizer, SamplingParams::default());
        req.prompt_tokens = (0..160u32).map(|i| 10 + (i % 100)).collect();
        let first = collect_finished(handle.submit(req.clone()).events).await;
        assert_eq!(first.cached_tokens, 0);
        let second = collect_finished(handle.submit(req).events).await;
        assert!(second.cached_tokens > 0);
        let log = events.lock().unwrap().clone();
        assert!(
            log.iter().any(|e| e.starts_with("apply_prefix:")),
            "expected apply_prefix when backend supports prefix cache, got {log:?}"
        );
        let second_prefill_len: usize = log
            .iter()
            .filter_map(|e| e.strip_prefix("prefill:").and_then(|s| s.split(':').nth(1)))
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap();
        assert!(
            second_prefill_len < 160,
            "second prefill must skip cached prefix when supported, got len {second_prefill_len}"
        );
    }

    #[tokio::test]
    async fn verify_ms_excludes_prefill_delay_and_real_backend_never_skips_prefill() {
        let tokenizer = test_tokenizer();
        let script = "<|message_model|><|content_text|>hi<|content_model_end_sampling|>".to_string();
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let backend = OrderRecordingBackend {
            inner: MockEngine::scripted(Arc::clone(&tokenizer), vec![script.clone(), script]),
            events: Arc::clone(&events),
            prefix_supported: false,
            prefill_delay: Duration::from_millis(50),
        };
        let telemetry = Arc::new(Telemetry::new());
        let handle = SchedulerHandle::spawn(
            test_config(2048, false),
            Box::new(backend),
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let mut req = plain_request(&tokenizer, SamplingParams::default());
        req.prompt_tokens = (0..160u32).map(|i| 10 + (i % 100)).collect();
        let _first = collect_finished(handle.submit(req.clone()).events).await;
        let second = collect_finished(handle.submit(req).events).await;
        assert_eq!(
            second.cached_tokens, 0,
            "backend without GPU prefix sharing must report cached_tokens=0"
        );
        let prof = telemetry.profile_json(false);
        let last = &prof["last_request"];
        let ttft_ms = last["ttft_ms"].as_f64().unwrap();
        let verify_ms = last["verify_ms"].as_f64().unwrap();
        assert!(
            ttft_ms >= 40.0,
            "expected prefill delay in ttft_ms, got {ttft_ms}"
        );
        assert!(
            verify_ms < ttft_ms * 0.5,
            "verify_ms ({verify_ms}) must exclude prefill wait ({ttft_ms})"
        );
        let log = events.lock().unwrap().clone();
        let second_prefill_len: usize = log
            .iter()
            .filter_map(|e| e.strip_prefix("prefill:").and_then(|s| s.split(':').nth(1)))
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap();
        assert_eq!(second_prefill_len, 160);
    }
}
