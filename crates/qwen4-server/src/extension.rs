use crate::tool_routing::{RequestPriority, RequestToolHint};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolLookaheadProfile {
    pub static_json_boilerplate: &'static [&'static str],
    pub eager_functions: &'static [&'static str],
}

pub trait RequestExtension: Send + Sync + 'static {
    fn header_prefix_aliases(&self) -> &[&str] {
        &[]
    }

    fn schema_hints_body_alias(&self) -> Option<&str> {
        None
    }

    fn vision_hash_prefix_aliases(&self) -> &[&str] {
        &[]
    }

    fn classify_system_prompt(&self, _system_prompt: &str) -> Option<RequestToolHint> {
        None
    }

    fn default_priority(&self, _tool_id: &str) -> RequestPriority {
        RequestPriority::Background
    }

    fn is_eager_compact_schema(&self, _schema_name: &str) -> bool {
        false
    }

    fn tool_lookahead_profile(&self, _tool_id: &str) -> Option<ToolLookaheadProfile> {
        None
    }

    fn allow_live_l1_bake_for(&self, _tool_id: &str) -> bool {
        false
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultRequestExtension;

impl RequestExtension for DefaultRequestExtension {}
