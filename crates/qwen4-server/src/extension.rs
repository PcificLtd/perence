//! Domain-neutral extension point for plugging private routing, header aliases,
//! and schema-lookahead profiles into Perence without forking the core runtime.

use crate::tool_routing::{RequestPriority, RequestToolHint};

/// Optional static speculative-drafting hints for a specific tool identifier.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolLookaheadProfile {
    /// Verbatim structural boilerplate fragments to pre-seed into the suffix drafter.
    pub static_json_boilerplate: &'static [&'static str],
    /// Tool function names whose JSON parameters should use eager drafting.
    pub eager_functions: &'static [&'static str],
}

/// Extension hook implemented by downstream deployments to add vendor header aliases,
/// custom prompt classifiers, default priorities, or lookahead profiles without
/// modifying the core engine.
///
/// Every method runs at HTTP request-parse time on the CPU, never inside the GPU
/// decode loop.
pub trait RequestExtension: Send + Sync + 'static {
    /// Additional HTTP request header prefixes accepted as aliases for `x-perence-`
    /// (for example `&["x-myorg-"]`). Must end with `-` and be lowercase.
    fn header_prefix_aliases(&self) -> &[&str] {
        &[]
    }

    /// Optional JSON body field name accepted as an alias for `perence_schema_hints`.
    fn schema_hints_body_alias(&self) -> Option<&str> {
        None
    }

    /// Additional hash-reference image URL prefixes accepted as aliases for
    /// `perence-sha256:` (for example `&["myorg-sha256:"]`).
    fn vision_hash_prefix_aliases(&self) -> &[&str] {
        &[]
    }

    /// Optional fallback tool and release classifier from system-prompt text when
    /// no explicit header or body tool hint is supplied.
    fn classify_system_prompt(&self, _system_prompt: &str) -> Option<RequestToolHint> {
        None
    }

    /// Default scheduling priority for a resolved tool identifier when the request
    /// omits an explicit priority header.
    fn default_priority(&self, _tool_id: &str) -> RequestPriority {
        RequestPriority::Background
    }

    /// Whether a named JSON Schema in `response_format.json_schema.name` should use
    /// compact JSON formatting and eager array drafting.
    fn is_eager_compact_schema(&self, _schema_name: &str) -> bool {
        false
    }

    /// Optional static lookahead boilerplate and eager-function hints for a tool id.
    fn tool_lookahead_profile(&self, _tool_id: &str) -> Option<ToolLookaheadProfile> {
        None
    }

    /// Whether `/v1/prewarm` `bake_l1` is permitted by default for `tool_id` when
    /// `QWEN4_ALLOW_LIVE_L1_BAKE` is unset. Defaults to `false` (explicit opt-in).
    fn allow_live_l1_bake_for(&self, _tool_id: &str) -> bool {
        false
    }
}

/// Default no-op extension shipped by the open Perence core.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultRequestExtension;

impl RequestExtension for DefaultRequestExtension {}
