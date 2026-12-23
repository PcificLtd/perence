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

#[cfg(any(feature = "cuda", test))]
fn find_cublas<T>(load: impl FnMut(&'static std::ffi::CStr) -> Option<T>) -> Option<T> {
    [c"libcublas.so.13", c"libcublas.so.12", c"libcublas.so"]
        .into_iter()
        .find_map(load)
}

#[cfg(feature = "cuda")]
fn open_cublas() -> Option<*mut std::ffi::c_void> {
    find_cublas(|name| {
        let lib = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_LAZY) };
        (!lib.is_null()).then_some(lib)
    })
}

#[cfg(test)]
mod cublas_tests {
    use super::find_cublas;

    #[test]
    fn shared_cublas_handle_uses_one_abi_on_mixed_cuda_hosts() {
        let mut opened = Vec::new();
        let available = [c"libcublas.so.12", c"libcublas.so.13"];
        let chosen = find_cublas(|name| {
            opened.push(name);
            available.iter().position(|&lib| lib == name)
        });
        assert_eq!(chosen, Some(1));
        assert_eq!(opened, [c"libcublas.so.13"]);
        for supported in [c"libcublas.so.12", c"libcublas.so"] {
            assert_eq!(find_cublas(|n| (n == supported).then_some(n)), Some(supported));
        }
        assert_eq!(find_cublas::<()>(|_| None), None);
    }
}
