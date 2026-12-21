use qwen4_cache::kv_pool::KvPageId;
use qwen4_cache::radix::PageHash;
use qwen4_cache::ssm_pool::SsmSlotId;
use qwen4_core::KvCacheDType;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::Range;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteMemoryRegion {
    pub addr: u64,
    pub length: usize,
    pub rkey: u32,
}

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
        Self::compute_with_ssm_checkpoint(page_hashes, decode_matched_prefix_pages, false)
    }

    pub fn compute_with_ssm_checkpoint(
        page_hashes: Vec<PageHash>,
        decode_matched_prefix_pages: usize,
        decode_has_exact_ssm_checkpoint: bool,
    ) -> Self {
        let clamped_matched = decode_matched_prefix_pages.min(page_hashes.len());
        let delta_page_count = page_hashes.len() - clamped_matched;
        let ssm_transfer_required =
            !(delta_page_count == 0 && !page_hashes.is_empty() && decode_has_exact_ssm_checkpoint);
        Self {
            page_hashes,
            decode_matched_prefix_pages: clamped_matched,
            delta_start_page: clamped_matched,
            delta_page_count,
            ssm_transfer_required,
        }
    }

    pub fn delta_page_range(&self) -> Range<usize> {
        self.delta_start_page..(self.delta_start_page + self.delta_page_count)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootstrapRequest {
    pub request_id: RequestId,
    pub bootstrap_room: u64,
    pub prompt_tokens: usize,
    pub page_size: usize,
    pub kv_dtype: KvCacheDType,
    pub prompt_page_hashes: Vec<PageHash>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerDestinationAddrs {
    pub model_layer_idx: usize,
    pub full_layer_slot: usize,
    pub remote_addrs: Vec<u64>,
}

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

        let exact_with_ckpt = DeltaPrefixNegotiation::compute_with_ssm_checkpoint(
            vec![10, 20, 30, 40, 50, 60],
            6,
            true,
        );
        assert_eq!(exact_with_ckpt.delta_page_count, 0);
        assert!(!exact_with_ckpt.ssm_transfer_required);

        let exact_without_ckpt = DeltaPrefixNegotiation::compute_with_ssm_checkpoint(
            vec![10, 20, 30, 40, 50, 60],
            6,
            false,
        );
        assert!(exact_without_ckpt.ssm_transfer_required);

        let empty_prompt = DeltaPrefixNegotiation::compute_with_ssm_checkpoint(Vec::new(), 0, true);
        assert!(empty_prompt.ssm_transfer_required);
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
