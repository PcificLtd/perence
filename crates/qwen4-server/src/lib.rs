// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Async overlap scheduler and OpenAI-compatible 1P1D server (`--role prefill|decode|router|hybrid`).

pub mod adaptive_ecu;
pub mod backend;
pub mod cli;
pub mod engine_backend;
pub mod extension;
pub mod gpu_engine;
pub mod json_grammar;
pub mod live_server;
pub mod nvtx;
pub mod openai;
pub mod qwen4_chat;
pub mod qwen4_sampler;
pub mod qwen4_tokenizer;
pub mod qwen4_vision;
pub mod router;
pub mod scheduler;
pub mod telemetry;
pub mod tool_routing;
pub mod weight_keeper;
pub mod ws_prefill;

pub use backend::{
    BackendError, BackendStepOutput, BoxFuture, FinishReason, InferenceBackend, MockBackend,
    PageId, PrefillHandoffReceipt, RequestId, SampledToken, TokenId,
};
pub use cli::{CliArgs, CliError};
pub use engine_backend::{HandoffTelemetry, Qwen4EngineBackend};
pub use extension::{DefaultRequestExtension, RequestExtension, ToolLookaheadProfile};
pub use openai::{
    AssistantMessage, ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatMessage, OpenAiServer, ParsedDelta,
    ReasoningStreamParser, Usage,
};
pub use router::{
    HandoffRecord, HandoffStage, MetricsSnapshot, PrefixCacheIndex, RoutedStream, Router,
    RouterError, TokenDelta, WorkerEndpoint,
};
pub use scheduler::{
    ASYNC_PLACEHOLDER_TOKEN_ID, ActiveStreamDiff, AddedRequest, BufferSlot, OverlapScheduler,
    RequestPhase, SchedulerConfig, SchedulerError, SchedulerRequest, StepDiff,
};
pub use tool_routing::{
    DEFAULT_TOOL_RELEASE, JsonFieldSpec, JsonFormattingStyle, JsonSchemaLookahead, JsonValueKind,
    RequestContract, RequestEnvelope, RequestPriority, RequestToolHint, SchemaHints, ToolId,
};
