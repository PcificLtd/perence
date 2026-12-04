use qwen4_cache::kv_pool::KvPageId;
use qwen4_cache::radix::PageHash;
use qwen4_cache::ssm_pool::SsmSlotId;
use qwen4_core::KvCacheDType;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::Range;

/// Identifier for a 1P1D disaggregated inference request.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RequestId(pub String);

impl RequestId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// RDMA-registered remote memory window exposed by Decode during Bootstrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteMemoryRegion {
    pub addr: u64,
    pub length: usize,
    pub rkey: u32,
}

/// Negotiates delta-only KV transfer so Turn 2 reuses Decode's cached prefix pages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaPrefixNegotiation {
    pub page_hashes: Vec<PageHash>,
    pub decode_matched_prefix_pages: usize,
    pub delta_start_page: usize,
    pub delta_page_count: usize,
    pub ssm_transfer_required: bool,
}

impl DeltaPrefixNegotiation {
    pub fn compute(page_hashes: Vec<PageHash>, decode_matched_prefix_pages: usize) -> Self {
        let clamped_matched = decode_matched_prefix_pages.min(page_hashes.len());
        let delta_page_count = page_hashes.len() - clamped_matched;
        Self {
            page_hashes,
            decode_matched_prefix_pages: clamped_matched,
            delta_start_page: clamped_matched,
            delta_page_count,
            ssm_transfer_required: true,
        }
    }

    pub fn delta_page_range(&self) -> Range<usize> {
        self.delta_start_page..(self.delta_start_page + self.delta_page_count)
    }
}

/// Stage 1 Prefill -> Decode handshake request carrying prompt page hashes for prefix matching.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapRequest {
    pub request_id: RequestId,
    pub bootstrap_room: u64,
    pub prompt_tokens: usize,
    pub page_size: usize,
    pub kv_dtype: KvCacheDType,
    pub prompt_page_hashes: Vec<PageHash>,
}

/// Per-layer remote destination byte addresses for pre-allocated Decode KV pages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerDestinationAddrs {
    pub model_layer_idx: usize,
    pub full_layer_slot: usize,
    pub remote_addrs: Vec<u64>,
}

/// Stage 1 Decode -> Prefill response carrying pre-allocated delta KV pages, SSM slot, and RDMA keys.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapResponse {
    pub request_id: RequestId,
    pub bootstrap_room: u64,
    pub negotiation: DeltaPrefixNegotiation,
    pub matched_kv_page_ids: Vec<KvPageId>,
    pub dst_kv_page_ids: Vec<KvPageId>,
    pub dst_ssm_slot_id: SsmSlotId,
    pub kv_region: RemoteMemoryRegion,
    pub ssm_region: RemoteMemoryRegion,
    pub dst_layer_addrs: Vec<LayerDestinationAddrs>,
    pub dst_ssm_remote_addr: u64,
    pub dst_conv_remote_addr: u64,
    pub bytes_per_page_layer: usize,
    pub ssm_state_bytes: usize,
    pub conv_state_bytes: usize,
}

/// Descriptor for one layer-wise pipelined RDMA write over one of Qwen4's 10 full-attention layers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerKvTransferDescriptor {
    pub request_id: RequestId,
    pub model_layer_idx: usize,
    pub full_layer_slot: usize,
    pub src_kv_page_ids: Vec<KvPageId>,
    pub dst_kv_page_ids: Vec<KvPageId>,
    pub src_offsets: Vec<u64>,
    pub dst_remote_addrs: Vec<u64>,
    pub rkey: u32,
    pub bytes_per_page_layer: usize,
}

/// Descriptor for pushing the updated BF16 linear-attention SSM state + conv_state window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SsmTransferDescriptor {
    pub request_id: RequestId,
    pub src_ssm_slot_id: SsmSlotId,
    pub dst_ssm_slot_id: SsmSlotId,
    pub src_ssm_offset: u64,
    pub dst_ssm_remote_addr: u64,
    pub ssm_bytes: usize,
    pub src_conv_offset: u64,
    pub dst_conv_remote_addr: u64,
    pub conv_bytes: usize,
    pub rkey: u32,
}

/// Final completion signal from Prefill -> Decode carrying sampled token #1 and transfer accounting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferComplete {
    pub request_id: RequestId,
    pub bootstrap_room: u64,
    pub first_token_id: u32,
    pub transferred_kv_pages: usize,
    pub reused_prefix_pages: usize,
    pub transferred_layers: Vec<usize>,
    pub transferred_ssm_bytes: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_prefix_negotiation_computes_turn1_and_turn2_slices() {
        let hashes = vec![10, 20, 30, 40, 50, 60];
        let turn1 = DeltaPrefixNegotiation::compute(hashes.clone(), 0);
        assert_eq!(turn1.decode_matched_prefix_pages, 0);
        assert_eq!(turn1.delta_start_page, 0);
        assert_eq!(turn1.delta_page_count, 6);
        assert_eq!(turn1.delta_page_range(), 0..6);
        assert!(turn1.ssm_transfer_required);

        let turn2 = DeltaPrefixNegotiation::compute(hashes, 4);
        assert_eq!(turn2.decode_matched_prefix_pages, 4);
        assert_eq!(turn2.delta_start_page, 4);
        assert_eq!(turn2.delta_page_count, 2);
        assert_eq!(turn2.delta_page_range(), 4..6);
        assert!(turn2.ssm_transfer_required);
    }

    #[test]
    fn protocol_messages_roundtrip_json() {
        let req = BootstrapRequest {
            request_id: RequestId::new("req-1"),
            bootstrap_room: 42,
            prompt_tokens: 256,
            page_size: 64,
            kv_dtype: KvCacheDType::BF16,
            prompt_page_hashes: vec![1, 2, 3, 4],
        };
        let encoded = serde_json::to_string(&req).unwrap();
        let decoded: BootstrapRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, req);

        let complete = TransferComplete {
            request_id: RequestId::new("req-1"),
            bootstrap_room: 42,
            first_token_id: 999,
            transferred_kv_pages: 2,
            reused_prefix_pages: 2,
            transferred_layers: vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
            transferred_ssm_bytes: 33_423_360,
        };
        let encoded_c = serde_json::to_string(&complete).unwrap();
        let decoded_c: TransferComplete = serde_json::from_str(&encoded_c).unwrap();
        assert_eq!(decoded_c, complete);
    }
}
