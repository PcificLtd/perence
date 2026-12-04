use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;

use qwen4_core::EngineRole;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::scheduler::{BufferSlot, RequestPhase, StepDiff};

pub type RequestId = u64;
pub type PageId = u32;
pub type TokenId = u32;
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

const MOCK_OUTPUT_TOKEN_BASE: TokenId = 200_000;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("tokenization failed: {0}")]
    Tokenize(String),
    #[error("detokenization failed: {0}")]
    Detokenize(String),
    #[error("step execution failed: {0}")]
    Execution(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampledToken {
    pub request_id: RequestId,
    /// Single token in standard decode or 1..=block_size accepted tokens under DFlash2 verification.
    pub token_ids: Vec<TokenId>,
    pub finish_reason: Option<FinishReason>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillHandoffReceipt {
    pub request_id: RequestId,
    pub kv_page_ids: Vec<PageId>,
    pub ssm_slot_id: u32,
    pub prefilled_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendStepOutput {
    pub step_id: u64,
    pub slot: BufferSlot,
    pub sampled_tokens: Vec<SampledToken>,
    pub completed_prefills: Vec<PrefillHandoffReceipt>,
}

/// Async inference engine boundary ready for Wave 2 `qwen4-model` + `qwen4-rdma` wiring.
pub trait InferenceBackend: Send + Sync {
    fn model_id(&self) -> &str;

    fn tokenize(&self, prompt: &str) -> Result<Vec<TokenId>, BackendError>;

    fn detokenize(&self, token_ids: &[TokenId]) -> Result<String, BackendError>;

    fn execute_step<'a>(
        &'a self,
        diff: &'a StepDiff,
    ) -> BoxFuture<'a, Result<BackendStepOutput, BackendError>>;
}

#[derive(Debug, Clone)]
struct MockStreamState {
    kv_page_ids: Vec<PageId>,
    ssm_slot_id: u32,
    computed_tokens: usize,
    decode_cursor: usize,
}

/// Fast deterministic mock backend for end-to-end HTTP, SSE, and overlap-scheduler testing.
pub struct MockBackend {
    model_id: String,
    scripted_chunks: Vec<String>,
    streams: Mutex<HashMap<RequestId, MockStreamState>>,
}

impl MockBackend {
    pub fn new(model_id: impl Into<String>, scripted_chunks: Vec<String>) -> Self {
        Self {
            model_id: model_id.into(),
            scripted_chunks,
            streams: Mutex::new(HashMap::new()),
        }
    }

    pub fn default_qwen4() -> Self {
        Self::new(
            "RadixArk/Qwen4-35B-A3B-NVFP4",
            vec![
                "<th".to_string(),
                "ink>".to_string(),
                "Planning ".to_string(),
                "1P1D response.".to_string(),
                "</th".to_string(),
                "ink>".to_string(),
                "Hello ".to_string(),
                "from Spark Qwen4!".to_string(),
            ],
        )
    }

    fn sample_next(&self, request_id: RequestId, state: &mut MockStreamState) -> SampledToken {
        if self.scripted_chunks.is_empty() {
            return SampledToken {
                request_id,
                token_ids: Vec::new(),
                finish_reason: Some(FinishReason::Stop),
            };
        }
        let idx = state.decode_cursor.min(self.scripted_chunks.len() - 1);
        let token_id = MOCK_OUTPUT_TOKEN_BASE + idx as TokenId;
        state.decode_cursor += 1;
        let finish_reason = if state.decode_cursor >= self.scripted_chunks.len() {
            Some(FinishReason::Stop)
        } else {
            None
        };
        SampledToken {
            request_id,
            token_ids: vec![token_id],
            finish_reason,
        }
    }
}

impl InferenceBackend for MockBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn tokenize(&self, prompt: &str) -> Result<Vec<TokenId>, BackendError> {
        if prompt.is_empty() {
            return Err(BackendError::Tokenize("prompt is empty".to_string()));
        }
        // Prefix-preserving deterministic byte tokenization (1..=256) so shared prefixes map identically.
        Ok(prompt.bytes().map(|b| u32::from(b) + 1).collect())
    }

    fn detokenize(&self, token_ids: &[TokenId]) -> Result<String, BackendError> {
        let mut out = String::new();
        let mut raw_bytes = Vec::new();
        for &id in token_ids {
            if id >= MOCK_OUTPUT_TOKEN_BASE {
                if !raw_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&raw_bytes));
                    raw_bytes.clear();
                }
                let idx = (id - MOCK_OUTPUT_TOKEN_BASE) as usize;
                let chunk = self.scripted_chunks.get(idx).ok_or_else(|| {
                    BackendError::Detokenize(format!("unknown mock token id {id}"))
                })?;
                out.push_str(chunk);
            } else if (1..=256).contains(&id) {
                raw_bytes.push((id - 1) as u8);
            } else {
                return Err(BackendError::Detokenize(format!(
                    "token id {id} out of mock vocabulary range"
                )));
            }
        }
        if !raw_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&raw_bytes));
        }
        Ok(out)
    }

    fn execute_step<'a>(
        &'a self,
        diff: &'a StepDiff,
    ) -> BoxFuture<'a, Result<BackendStepOutput, BackendError>> {
        Box::pin(async move {
            let mut streams = self
                .streams
                .lock()
                .map_err(|_| BackendError::Execution("mock backend lock poisoned".to_string()))?;

            for removed_id in &diff.removed_requests {
                streams.remove(removed_id);
            }

            let mut sampled_tokens = Vec::new();
            let mut completed_prefills = Vec::new();

            for added in &diff.added_requests {
                let state = streams
                    .entry(added.request_id)
                    .or_insert_with(|| MockStreamState {
                        kv_page_ids: added.initial_page_ids.clone(),
                        ssm_slot_id: added.ssm_slot_id,
                        computed_tokens: added.num_computed_tokens,
                        decode_cursor: 0,
                    });
                state.kv_page_ids = added.initial_page_ids.clone();
                state.ssm_slot_id = added.ssm_slot_id;
                state.computed_tokens = added.num_computed_tokens;

                if added.phase == RequestPhase::Decode {
                    sampled_tokens.push(self.sample_next(added.request_id, state));
                } else if diff.role == EngineRole::Prefill
                    && diff.handoff_ready.contains(&added.request_id)
                {
                    completed_prefills.push(PrefillHandoffReceipt {
                        request_id: added.request_id,
                        kv_page_ids: state.kv_page_ids.clone(),
                        ssm_slot_id: state.ssm_slot_id,
                        prefilled_tokens: state.computed_tokens,
                    });
                }
            }

            for update in &diff.active_updates {
                let state = streams.get_mut(&update.request_id).ok_or_else(|| {
                    BackendError::Execution(format!(
                        "missing stateful stream {} on worker",
                        update.request_id
                    ))
                })?;
                state
                    .kv_page_ids
                    .extend_from_slice(&update.newly_appended_page_ids);
                state.computed_tokens = update.num_computed_tokens;

                if update.phase == RequestPhase::Decode {
                    sampled_tokens.push(self.sample_next(update.request_id, state));
                } else if diff.role == EngineRole::Prefill
                    && diff.handoff_ready.contains(&update.request_id)
                {
                    completed_prefills.push(PrefillHandoffReceipt {
                        request_id: update.request_id,
                        kv_page_ids: state.kv_page_ids.clone(),
                        ssm_slot_id: state.ssm_slot_id,
                        prefilled_tokens: state.computed_tokens,
                    });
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
