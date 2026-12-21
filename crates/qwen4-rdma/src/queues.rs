use crate::protocol::{
    BootstrapRequest, BootstrapResponse, DeltaPrefixNegotiation, LayerDestinationAddrs,
    RemoteMemoryRegion, RequestId, TransferComplete,
};
use crate::transport::{
    MemoryRegionId, RdmaTransport, RdmaWriteOp, RegisteredRegion, TransferTag, WorkRequestId,
};
use crate::RdmaError;
use qwen4_cache::kv_pool::{KvPageId, KvPagePool};
use qwen4_cache::radix::{compute_page_hashes, HybridRadixTree, PageHash, RadixNodeId};
use qwen4_cache::ssm_pool::{SsmSlotId, SsmSlotRole, SsmStatePool};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone)]
pub struct PrefillRequest {
    pub request_id: RequestId,
    pub bootstrap_room: u64,
    pub prompt_tokens: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct ActivePrefill {
    pub request_id: RequestId,
    pub bootstrap: BootstrapResponse,
    pub src_kv_page_ids: Vec<KvPageId>,
    pub src_ssm_slot_id: SsmSlotId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreallocOutcome {
    Allocated(Box<BootstrapResponse>),
    Deferred,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadyDecodeRequest {
    pub request_id: RequestId,
    pub bootstrap_room: u64,
    pub full_kv_page_ids: Vec<KvPageId>,
    pub ssm_slot_id: SsmSlotId,
    pub first_token_id: u32,
    pub prompt_tokens: usize,
    pub reused_prefix_pages: usize,
    pub transferred_kv_pages: usize,
}

#[derive(Debug)]
struct PrefillEntry {
    request_id: RequestId,
    prompt_page_hashes: Vec<PageHash>,
    bootstrap: BootstrapResponse,
    src_kv_page_ids: Vec<KvPageId>,
    src_ssm_slot_id: SsmSlotId,
    pinned_prefix_node: Option<RadixNodeId>,
    pushed_layers: Vec<usize>,
    inflight_wrs: Vec<WorkRequestId>,
}

#[derive(Debug)]
struct InflightTransfer {
    request_id: RequestId,
    bootstrap_room: u64,
    first_token_id: u32,
    prompt_page_hashes: Vec<PageHash>,
    src_kv_page_ids: Vec<KvPageId>,
    src_ssm_slot_id: SsmSlotId,
    pinned_prefix_node: Option<RadixNodeId>,
    transferred_kv_pages: usize,
    reused_prefix_pages: usize,
    transferred_layers: Vec<usize>,
    transferred_ssm_bytes: usize,
    inflight_wrs: Vec<WorkRequestId>,
}

#[derive(Debug)]
pub struct PrefillEngine {
    pub kv_pool: KvPagePool,
    pub ssm_pool: SsmStatePool,
    pub radix_tree: HybridRadixTree,
    kv_region_id: MemoryRegionId,
    ssm_region_id: MemoryRegionId,
    bootstrap_queue: VecDeque<PrefillRequest>,
    prefill_queue: HashMap<RequestId, PrefillEntry>,
    transfer_queue: VecDeque<InflightTransfer>,
    next_wr_id: u64,
}

impl PrefillEngine {
    pub fn new(
        kv_pool: KvPagePool,
        ssm_pool: SsmStatePool,
        radix_tree: HybridRadixTree,
        kv_region_id: MemoryRegionId,
        ssm_region_id: MemoryRegionId,
    ) -> Self {
        Self {
            kv_pool,
            ssm_pool,
            radix_tree,
            kv_region_id,
            ssm_region_id,
            bootstrap_queue: VecDeque::new(),
            prefill_queue: HashMap::new(),
            transfer_queue: VecDeque::new(),
            next_wr_id: 1,
        }
    }

    pub fn bootstrap_queue_len(&self) -> usize {
        self.bootstrap_queue.len()
    }

    pub fn prefill_queue_len(&self) -> usize {
        self.prefill_queue.len()
    }

    pub fn transfer_queue_len(&self) -> usize {
        self.transfer_queue.len()
    }

    fn alloc_wr_id(&mut self) -> WorkRequestId {
        let id = WorkRequestId(self.next_wr_id);
        self.next_wr_id += 1;
        id
    }

    fn release_prefill_resources(
        &mut self,
        pinned_prefix_node: Option<RadixNodeId>,
        src_kv_page_ids: &[KvPageId],
        src_ssm_slot_id: Option<SsmSlotId>,
    ) {
        if let Some(node_id) = pinned_prefix_node {
            let _ = self.radix_tree.unpin_prefix(node_id);
        }
        if !src_kv_page_ids.is_empty() {
            let _ = self.kv_pool.release_many(src_kv_page_ids);
        }
        if let Some(slot_id) = src_ssm_slot_id {
            let _ = self.ssm_pool.release(slot_id);
        }
    }

    pub fn submit_request(&mut self, request: PrefillRequest) {
        self.bootstrap_queue.push_back(request);
    }

    pub fn bootstrap_next(
        &mut self,
        decode: &mut DecodeReceiver,
    ) -> Result<Option<ActivePrefill>, RdmaError> {
        let Some(front) = self.bootstrap_queue.front() else {
            return Ok(None);
        };
        let prompt_page_hashes = compute_page_hashes(&front.prompt_tokens, self.kv_pool.page_size());
        let boot_req = BootstrapRequest {
            request_id: front.request_id.clone(),
            bootstrap_room: front.bootstrap_room,
            prompt_tokens: front.prompt_tokens.len(),
            page_size: self.kv_pool.page_size(),
            kv_dtype: self.kv_pool.kv_dtype(),
            prompt_page_hashes: prompt_page_hashes.clone(),
        };

        let response = match decode.handle_bootstrap(boot_req)? {
            PreallocOutcome::Deferred => return Ok(None),
            PreallocOutcome::Allocated(resp) => *resp,
        };

        let req = self
            .bootstrap_queue
            .pop_front()
            .ok_or_else(|| RdmaError::InvalidState("bootstrap_queue unexpectedly empty".into()))?;

        let local_match = self.radix_tree.match_prefix(&prompt_page_hashes);
        if let Some(node_id) = local_match.checkpoint_node_id
            && let Err(err) = self.radix_tree.pin_prefix(node_id)
        {
            let _ = decode.abort_pending_transfer(&req.request_id);
            return Err(err.into());
        }
        let missing_pages = prompt_page_hashes.len() - local_match.matched_pages;
        let needed_kv = missing_pages.saturating_sub(self.kv_pool.free_pages());
        let needed_ssm = 1usize.saturating_sub(self.ssm_pool.free_slots());
        if (needed_kv > 0 || needed_ssm > 0)
            && let Err(err) = self.radix_tree.evict_lru(
                &mut self.kv_pool,
                &mut self.ssm_pool,
                needed_kv,
                needed_ssm,
            )
        {
            self.release_prefill_resources(local_match.checkpoint_node_id, &[], None);
            let _ = decode.abort_pending_transfer(&req.request_id);
            return Err(err.into());
        }

        let mut src_kv_page_ids = Vec::with_capacity(prompt_page_hashes.len());
        for &matched_page in &local_match.kv_page_ids {
            if let Err(err) = self.kv_pool.retain(matched_page) {
                self.release_prefill_resources(
                    local_match.checkpoint_node_id,
                    &src_kv_page_ids,
                    None,
                );
                let _ = decode.abort_pending_transfer(&req.request_id);
                return Err(err.into());
            }
            src_kv_page_ids.push(matched_page);
        }
        let new_pages = match self.kv_pool.allocate_pages(missing_pages) {
            Ok(pages) => pages,
            Err(err) => {
                self.release_prefill_resources(
                    local_match.checkpoint_node_id,
                    &src_kv_page_ids,
                    None,
                );
                let _ = decode.abort_pending_transfer(&req.request_id);
                return Err(err.into());
            }
        };
        src_kv_page_ids.extend(new_pages);
        let src_ssm_slot_id = match self.ssm_pool.allocate(SsmSlotRole::Active) {
            Ok(slot) => slot,
            Err(err) => {
                self.release_prefill_resources(
                    local_match.checkpoint_node_id,
                    &src_kv_page_ids,
                    None,
                );
                let _ = decode.abort_pending_transfer(&req.request_id);
                return Err(err.into());
            }
        };

        let active = ActivePrefill {
            request_id: req.request_id.clone(),
            bootstrap: response.clone(),
            src_kv_page_ids: src_kv_page_ids.clone(),
            src_ssm_slot_id,
        };

        self.prefill_queue.insert(
            req.request_id.clone(),
            PrefillEntry {
                request_id: req.request_id,
                prompt_page_hashes,
                bootstrap: response,
                src_kv_page_ids,
                src_ssm_slot_id,
                pinned_prefix_node: local_match.checkpoint_node_id,
                pushed_layers: Vec::new(),
                inflight_wrs: Vec::new(),
            },
        );
        Ok(Some(active))
    }

    pub async fn push_full_attention_layer<T: RdmaTransport>(
        &mut self,
        request_id: &RequestId,
        model_layer_idx: usize,
        transport: &T,
    ) -> Result<usize, RdmaError> {
        let _ = self.kv_pool.full_layer_slot(model_layer_idx)?;
        let (src_offsets, dst_remote_addrs, rkey, bytes_per_page_layer, page_count) = {
            let entry = self
                .prefill_queue
                .get(request_id)
                .ok_or_else(|| RdmaError::UnknownRequest(request_id.0.clone()))?;
            if entry.pushed_layers.contains(&model_layer_idx) {
                return Err(RdmaError::InvalidState(format!(
                    "layer {model_layer_idx} already pushed for request {request_id}"
                )));
            }
            let layer_dst = entry
                .bootstrap
                .dst_layer_addrs
                .iter()
                .find(|l| l.model_layer_idx == model_layer_idx)
                .ok_or_else(|| {
                    RdmaError::InvalidState(format!(
                        "missing destination addresses for layer {model_layer_idx}"
                    ))
                })?;

            let delta_range = entry.bootstrap.negotiation.delta_page_range();
            let src_delta_pages = &entry.src_kv_page_ids[delta_range];
            if src_delta_pages.len() != layer_dst.remote_addrs.len() {
                return Err(RdmaError::InvalidState(format!(
                    "delta page count mismatch: src={}, dst={}",
                    src_delta_pages.len(),
                    layer_dst.remote_addrs.len()
                )));
            }

            let mut src_offsets = Vec::with_capacity(src_delta_pages.len());
            for &src_page in src_delta_pages {
                src_offsets.push(
                    self.kv_pool
                        .page_layer_byte_offset(model_layer_idx, src_page)?,
                );
            }

            (
                src_offsets,
                layer_dst.remote_addrs.clone(),
                entry.bootstrap.kv_region.rkey,
                entry.bootstrap.bytes_per_page_layer,
                src_delta_pages.len(),
            )
        };

        let mut posted_wrs = Vec::with_capacity(src_offsets.len());
        for (page_index, (&src_offset, &dst_remote_addr)) in
            src_offsets.iter().zip(dst_remote_addrs.iter()).enumerate()
        {
            let wr_id = self.alloc_wr_id();
            let posted = transport
                .post_rdma_write(RdmaWriteOp {
                    wr_id,
                    local_region_id: self.kv_region_id,
                    local_offset: src_offset,
                    remote_addr: dst_remote_addr,
                    rkey,
                    length: bytes_per_page_layer,
                    tag: TransferTag::KvLayer {
                        request_id: request_id.clone(),
                        model_layer_idx,
                        page_index,
                    },
                })
                .await?;
            posted_wrs.push(posted);
        }

        let entry = self
            .prefill_queue
            .get_mut(request_id)
            .ok_or_else(|| RdmaError::UnknownRequest(request_id.0.clone()))?;
        entry.pushed_layers.push(model_layer_idx);
        entry.inflight_wrs.extend(posted_wrs);
        Ok(page_count)
    }

    pub async fn finish_prefill_and_enqueue_transfer<T: RdmaTransport>(
        &mut self,
        request_id: &RequestId,
        first_token_id: u32,
        transport: &T,
    ) -> Result<(), RdmaError> {
        let mut entry = self
            .prefill_queue
            .remove(request_id)
            .ok_or_else(|| RdmaError::UnknownRequest(request_id.0.clone()))?;

        let src_ssm_offset = match self.ssm_pool.ssm_state_byte_offset(entry.src_ssm_slot_id) {
            Ok(off) => off,
            Err(err) => {
                self.release_prefill_resources(
                    entry.pinned_prefix_node,
                    &entry.src_kv_page_ids,
                    Some(entry.src_ssm_slot_id),
                );
                return Err(err.into());
            }
        };
        let src_conv_offset = match self.ssm_pool.conv_state_byte_offset(entry.src_ssm_slot_id) {
            Ok(off) => off,
            Err(err) => {
                self.release_prefill_resources(
                    entry.pinned_prefix_node,
                    &entry.src_kv_page_ids,
                    Some(entry.src_ssm_slot_id),
                );
                return Err(err.into());
            }
        };

        let ssm_rkey = entry.bootstrap.ssm_region.rkey;
        let ssm_bytes = entry.bootstrap.ssm_state_bytes;
        let conv_bytes = entry.bootstrap.conv_state_bytes;
        let ssm_wr_id = self.alloc_wr_id();
        let posted_ssm = match transport
            .post_rdma_write(RdmaWriteOp {
                wr_id: ssm_wr_id,
                local_region_id: self.ssm_region_id,
                local_offset: src_ssm_offset,
                remote_addr: entry.bootstrap.dst_ssm_remote_addr,
                rkey: ssm_rkey,
                length: ssm_bytes,
                tag: TransferTag::SsmState {
                    request_id: entry.request_id.clone(),
                },
            })
            .await
        {
            Ok(wr) => wr,
            Err(err) => {
                self.release_prefill_resources(
                    entry.pinned_prefix_node,
                    &entry.src_kv_page_ids,
                    Some(entry.src_ssm_slot_id),
                );
                return Err(err);
            }
        };
        entry.inflight_wrs.push(posted_ssm);

        let conv_wr_id = self.alloc_wr_id();
        let posted_conv = match transport
            .post_rdma_write(RdmaWriteOp {
                wr_id: conv_wr_id,
                local_region_id: self.ssm_region_id,
                local_offset: src_conv_offset,
                remote_addr: entry.bootstrap.dst_conv_remote_addr,
                rkey: ssm_rkey,
                length: conv_bytes,
                tag: TransferTag::ConvState {
                    request_id: entry.request_id.clone(),
                },
            })
            .await
        {
            Ok(wr) => wr,
            Err(err) => {
                self.release_prefill_resources(
                    entry.pinned_prefix_node,
                    &entry.src_kv_page_ids,
                    Some(entry.src_ssm_slot_id),
                );
                return Err(err);
            }
        };
        entry.inflight_wrs.push(posted_conv);

        self.transfer_queue.push_back(InflightTransfer {
            request_id: entry.request_id,
            bootstrap_room: entry.bootstrap.bootstrap_room,
            first_token_id,
            prompt_page_hashes: entry.prompt_page_hashes,
            src_kv_page_ids: entry.src_kv_page_ids,
            src_ssm_slot_id: entry.src_ssm_slot_id,
            pinned_prefix_node: entry.pinned_prefix_node,
            transferred_kv_pages: entry.bootstrap.negotiation.delta_page_count,
            reused_prefix_pages: entry.bootstrap.negotiation.decode_matched_prefix_pages,
            transferred_layers: entry.pushed_layers,
            transferred_ssm_bytes: ssm_bytes + conv_bytes,
            inflight_wrs: entry.inflight_wrs,
        });
        Ok(())
    }

    pub async fn poll_transfers<T: RdmaTransport>(
        &mut self,
        transport: &T,
    ) -> Result<Vec<TransferComplete>, RdmaError> {
        let mut completed = Vec::with_capacity(self.transfer_queue.len());
        while let Some(transfer) = self.transfer_queue.pop_front() {
            for wr_id in &transfer.inflight_wrs {
                if let Err(err) = transport.poll_completion(*wr_id).await {
                    self.release_prefill_resources(
                        transfer.pinned_prefix_node,
                        &transfer.src_kv_page_ids,
                        Some(transfer.src_ssm_slot_id),
                    );
                    return Err(err);
                }
            }
            if let Some(node_id) = transfer.pinned_prefix_node
                && let Err(err) = self.radix_tree.unpin_prefix(node_id)
            {
                self.release_prefill_resources(
                    None,
                    &transfer.src_kv_page_ids,
                    Some(transfer.src_ssm_slot_id),
                );
                return Err(err.into());
            }

            if !transfer.prompt_page_hashes.is_empty() {
                if self.ssm_pool.free_slots() == 0 {
                    let _ = self
                        .radix_tree
                        .evict_lru(&mut self.kv_pool, &mut self.ssm_pool, 0, 1);
                }
                if let Ok(ckpt_slot) = self
                    .ssm_pool
                    .snapshot_from(transfer.src_ssm_slot_id, SsmSlotRole::PrefixCheckpoint)
                {
                    let _ = self.radix_tree.insert_prefix(
                        &transfer.prompt_page_hashes,
                        &transfer.src_kv_page_ids,
                        &[(transfer.prompt_page_hashes.len(), ckpt_slot)],
                        &mut self.kv_pool,
                        &mut self.ssm_pool,
                    );
                    let _ = self.ssm_pool.release(ckpt_slot);
                }
            }

            if let Err(err) = self.kv_pool.release_many(&transfer.src_kv_page_ids) {
                let _ = self.ssm_pool.release(transfer.src_ssm_slot_id);
                return Err(err.into());
            }
            self.ssm_pool.release(transfer.src_ssm_slot_id)?;

            completed.push(TransferComplete {
                request_id: transfer.request_id,
                bootstrap_room: transfer.bootstrap_room,
                first_token_id: transfer.first_token_id,
                transferred_kv_pages: transfer.transferred_kv_pages,
                reused_prefix_pages: transfer.reused_prefix_pages,
                transferred_layers: transfer.transferred_layers,
                transferred_ssm_bytes: transfer.transferred_ssm_bytes,
            });
        }
        Ok(completed)
    }
}

#[derive(Debug)]
struct PendingDecodeTransfer {
    bootstrap_room: u64,
    prompt_tokens: usize,
    prompt_page_hashes: Vec<PageHash>,
    matched_kv_page_ids: Vec<KvPageId>,
    dst_kv_page_ids: Vec<KvPageId>,
    dst_ssm_slot_id: SsmSlotId,
    pinned_prefix_node: Option<RadixNodeId>,
}

#[derive(Debug)]
pub struct DecodeReceiver {
    pub kv_pool: KvPagePool,
    pub ssm_pool: SsmStatePool,
    pub radix_tree: HybridRadixTree,
    kv_region: RegisteredRegion,
    ssm_region: RegisteredRegion,
    prealloc_queue: VecDeque<BootstrapRequest>,
    pending_transfers: HashMap<RequestId, PendingDecodeTransfer>,
    ready_decode_queue: VecDeque<ReadyDecodeRequest>,
}

impl DecodeReceiver {
    pub fn new(
        kv_pool: KvPagePool,
        ssm_pool: SsmStatePool,
        radix_tree: HybridRadixTree,
        kv_region: RegisteredRegion,
        ssm_region: RegisteredRegion,
    ) -> Self {
        Self {
            kv_pool,
            ssm_pool,
            radix_tree,
            kv_region,
            ssm_region,
            prealloc_queue: VecDeque::new(),
            pending_transfers: HashMap::new(),
            ready_decode_queue: VecDeque::new(),
        }
    }

    pub fn ready_decode_queue_len(&self) -> usize {
        self.ready_decode_queue.len()
    }

    pub fn enqueue_bootstrap(&mut self, request: BootstrapRequest) {
        self.prealloc_queue.push_back(request);
    }

    fn release_decode_resources(
        &mut self,
        pinned_prefix_node: Option<RadixNodeId>,
        matched_kv_page_ids: &[KvPageId],
        dst_kv_page_ids: &[KvPageId],
        dst_ssm_slot_id: Option<SsmSlotId>,
    ) {
        if let Some(node_id) = pinned_prefix_node {
            let _ = self.radix_tree.unpin_prefix(node_id);
        }
        if !matched_kv_page_ids.is_empty() {
            let _ = self.kv_pool.release_many(matched_kv_page_ids);
        }
        if !dst_kv_page_ids.is_empty() {
            let _ = self.kv_pool.release_many(dst_kv_page_ids);
        }
        if let Some(slot_id) = dst_ssm_slot_id {
            let _ = self.ssm_pool.release(slot_id);
        }
    }

    pub fn try_preallocate_next(&mut self) -> Result<Option<PreallocOutcome>, RdmaError> {
        let Some(req) = self.prealloc_queue.front() else {
            return Ok(None);
        };
        if req.kv_dtype != self.kv_pool.kv_dtype() {
            return Err(RdmaError::InvalidState(format!(
                "KV dtype mismatch: prefill={:?}, decode={:?}",
                req.kv_dtype,
                self.kv_pool.kv_dtype()
            )));
        }

        let prefix_match = self.radix_tree.match_prefix(&req.prompt_page_hashes);
        if let Some(node_id) = prefix_match.checkpoint_node_id {
            self.radix_tree.pin_prefix(node_id)?;
        }

        let decode_has_exact_ssm_checkpoint = prefix_match.matched_pages
            == req.prompt_page_hashes.len()
            && prefix_match.ssm_checkpoint.is_some();
        let negotiation = DeltaPrefixNegotiation::compute_with_ssm_checkpoint(
            req.prompt_page_hashes.clone(),
            prefix_match.matched_pages,
            decode_has_exact_ssm_checkpoint,
        );
        let needed_kv = negotiation
            .delta_page_count
            .saturating_sub(self.kv_pool.free_pages());
        let needed_ssm = 1usize.saturating_sub(self.ssm_pool.free_slots());
        if (needed_kv > 0 || needed_ssm > 0)
            && let Err(err) = self.radix_tree.evict_lru(
                &mut self.kv_pool,
                &mut self.ssm_pool,
                needed_kv,
                needed_ssm,
            )
        {
            self.release_decode_resources(prefix_match.checkpoint_node_id, &[], &[], None);
            return Err(err.into());
        }

        if self.kv_pool.free_pages() < negotiation.delta_page_count
            || self.ssm_pool.free_slots() < 1
        {
            if let Some(node_id) = prefix_match.checkpoint_node_id {
                self.radix_tree.unpin_prefix(node_id)?;
            }
            return Ok(Some(PreallocOutcome::Deferred));
        }

        let req = match self.prealloc_queue.pop_front() {
            Some(r) => r,
            None => {
                self.release_decode_resources(prefix_match.checkpoint_node_id, &[], &[], None);
                return Err(RdmaError::InvalidState(
                    "prealloc_queue unexpectedly empty".into(),
                ));
            }
        };

        let mut retained_matched = Vec::with_capacity(prefix_match.kv_page_ids.len());
        for &matched_page in &prefix_match.kv_page_ids {
            if let Err(err) = self.kv_pool.retain(matched_page) {
                self.release_decode_resources(
                    prefix_match.checkpoint_node_id,
                    &retained_matched,
                    &[],
                    None,
                );
                return Err(err.into());
            }
            retained_matched.push(matched_page);
        }
        let dst_kv_page_ids = match self.kv_pool.allocate_pages(negotiation.delta_page_count) {
            Ok(pages) => pages,
            Err(err) => {
                self.release_decode_resources(
                    prefix_match.checkpoint_node_id,
                    &retained_matched,
                    &[],
                    None,
                );
                return Err(err.into());
            }
        };
        let dst_ssm_slot_id = match self.ssm_pool.allocate(SsmSlotRole::Active) {
            Ok(slot) => slot,
            Err(err) => {
                self.release_decode_resources(
                    prefix_match.checkpoint_node_id,
                    &retained_matched,
                    &dst_kv_page_ids,
                    None,
                );
                return Err(err.into());
            }
        };

        let mut dst_layer_addrs = Vec::with_capacity(self.kv_pool.full_attention_layers().len());
        for (slot, &layer_idx) in self.kv_pool.full_attention_layers().iter().enumerate() {
            let mut remote_addrs = Vec::with_capacity(dst_kv_page_ids.len());
            for &dst_page in &dst_kv_page_ids {
                let offset = match self.kv_pool.page_layer_byte_offset(layer_idx, dst_page) {
                    Ok(off) => off,
                    Err(err) => {
                        self.release_decode_resources(
                            prefix_match.checkpoint_node_id,
                            &retained_matched,
                            &dst_kv_page_ids,
                            Some(dst_ssm_slot_id),
                        );
                        return Err(err.into());
                    }
                };
                remote_addrs.push(self.kv_region.base_addr + offset);
            }
            dst_layer_addrs.push(LayerDestinationAddrs {
                model_layer_idx: layer_idx,
                full_layer_slot: slot,
                remote_addrs,
            });
        }

        let dst_ssm_remote_addr = match self.ssm_pool.ssm_state_byte_offset(dst_ssm_slot_id) {
            Ok(off) => self.ssm_region.base_addr + off,
            Err(err) => {
                self.release_decode_resources(
                    prefix_match.checkpoint_node_id,
                    &retained_matched,
                    &dst_kv_page_ids,
                    Some(dst_ssm_slot_id),
                );
                return Err(err.into());
            }
        };
        let dst_conv_remote_addr = match self.ssm_pool.conv_state_byte_offset(dst_ssm_slot_id) {
            Ok(off) => self.ssm_region.base_addr + off,
            Err(err) => {
                self.release_decode_resources(
                    prefix_match.checkpoint_node_id,
                    &retained_matched,
                    &dst_kv_page_ids,
                    Some(dst_ssm_slot_id),
                );
                return Err(err.into());
            }
        };

        let response = BootstrapResponse {
            request_id: req.request_id.clone(),
            bootstrap_room: req.bootstrap_room,
            negotiation,
            matched_kv_page_ids: prefix_match.kv_page_ids.clone(),
            dst_kv_page_ids: dst_kv_page_ids.clone(),
            dst_ssm_slot_id,
            kv_region: RemoteMemoryRegion {
                addr: self.kv_region.base_addr,
                length: self.kv_region.length,
                rkey: self.kv_region.rkey,
            },
            ssm_region: RemoteMemoryRegion {
                addr: self.ssm_region.base_addr,
                length: self.ssm_region.length,
                rkey: self.ssm_region.rkey,
            },
            dst_layer_addrs,
            dst_ssm_remote_addr,
            dst_conv_remote_addr,
            bytes_per_page_layer: self.kv_pool.config().bytes_per_page_per_layer(),
            ssm_state_bytes: self.ssm_pool.config().ssm_state_bytes,
            conv_state_bytes: self.ssm_pool.config().conv_state_bytes,
        };

        self.pending_transfers.insert(
            req.request_id,
            PendingDecodeTransfer {
                bootstrap_room: req.bootstrap_room,
                prompt_tokens: req.prompt_tokens,
                prompt_page_hashes: req.prompt_page_hashes,
                matched_kv_page_ids: prefix_match.kv_page_ids,
                dst_kv_page_ids,
                dst_ssm_slot_id,
                pinned_prefix_node: prefix_match.checkpoint_node_id,
            },
        );

        Ok(Some(PreallocOutcome::Allocated(Box::new(response))))
    }

    pub fn handle_bootstrap(
        &mut self,
        request: BootstrapRequest,
    ) -> Result<PreallocOutcome, RdmaError> {
        let req_id = request.request_id.clone();
        if let Some(front) = self.prealloc_queue.front()
            && front.request_id != req_id
        {
            if !self.prealloc_queue.iter().any(|r| r.request_id == req_id) {
                self.enqueue_bootstrap(request);
            }
            return Ok(PreallocOutcome::Deferred);
        }
        if self.prealloc_queue.is_empty() {
            self.enqueue_bootstrap(request);
        }
        match self.try_preallocate_next()? {
            Some(outcome) => Ok(outcome),
            None => Err(RdmaError::InvalidState(
                "prealloc_queue empty immediately after enqueue".into(),
            )),
        }
    }

    pub fn abort_pending_transfer(&mut self, request_id: &RequestId) -> Result<(), RdmaError> {
        let pending = self
            .pending_transfers
            .remove(request_id)
            .ok_or_else(|| RdmaError::UnknownRequest(request_id.0.clone()))?;
        if let Some(node_id) = pending.pinned_prefix_node {
            self.radix_tree.unpin_prefix(node_id)?;
        }
        self.kv_pool.release_many(&pending.matched_kv_page_ids)?;
        self.kv_pool.release_many(&pending.dst_kv_page_ids)?;
        self.ssm_pool.release(pending.dst_ssm_slot_id)?;
        Ok(())
    }

    pub fn complete_transfer(
        &mut self,
        complete: TransferComplete,
    ) -> Result<ReadyDecodeRequest, RdmaError> {
        let pending = self
            .pending_transfers
            .remove(&complete.request_id)
            .ok_or_else(|| RdmaError::UnknownRequest(complete.request_id.0.clone()))?;

        if let Some(node_id) = pending.pinned_prefix_node
            && let Err(err) = self.radix_tree.unpin_prefix(node_id)
        {
            self.release_decode_resources(
                None,
                &pending.matched_kv_page_ids,
                &pending.dst_kv_page_ids,
                Some(pending.dst_ssm_slot_id),
            );
            return Err(err.into());
        }

        let reused_prefix_pages = pending.matched_kv_page_ids.len();
        let transferred_kv_pages = pending.dst_kv_page_ids.len();
        let mut full_kv_page_ids =
            Vec::with_capacity(reused_prefix_pages + transferred_kv_pages);
        full_kv_page_ids.extend(pending.matched_kv_page_ids);
        full_kv_page_ids.extend(pending.dst_kv_page_ids);

        if !pending.prompt_page_hashes.is_empty() {
            if self.ssm_pool.free_slots() == 0 {
                let _ = self
                    .radix_tree
                    .evict_lru(&mut self.kv_pool, &mut self.ssm_pool, 0, 1);
            }
            if let Ok(ckpt_slot) = self
                .ssm_pool
                .snapshot_from(pending.dst_ssm_slot_id, SsmSlotRole::PrefixCheckpoint)
            {
                let insert_res = self.radix_tree.insert_prefix(
                    &pending.prompt_page_hashes,
                    &full_kv_page_ids,
                    &[(pending.prompt_page_hashes.len(), ckpt_slot)],
                    &mut self.kv_pool,
                    &mut self.ssm_pool,
                );
                let release_res = self.ssm_pool.release(ckpt_slot);
                if let Err(err) = insert_res {
                    self.release_decode_resources(
                        None,
                        &full_kv_page_ids,
                        &[],
                        Some(pending.dst_ssm_slot_id),
                    );
                    return Err(err.into());
                }
                if let Err(err) = release_res {
                    self.release_decode_resources(
                        None,
                        &full_kv_page_ids,
                        &[],
                        Some(pending.dst_ssm_slot_id),
                    );
                    return Err(err.into());
                }
            }
        }

        let ready = ReadyDecodeRequest {
            request_id: complete.request_id,
            bootstrap_room: pending.bootstrap_room,
            full_kv_page_ids,
            ssm_slot_id: pending.dst_ssm_slot_id,
            first_token_id: complete.first_token_id,
            prompt_tokens: pending.prompt_tokens,
            reused_prefix_pages,
            transferred_kv_pages,
        };
        self.ready_decode_queue.push_back(ready.clone());
        Ok(ready)
    }

    pub fn pop_ready_decode(&mut self) -> Option<ReadyDecodeRequest> {
        self.ready_decode_queue.pop_front()
    }

    pub fn finish_decode_request(&mut self, req: &ReadyDecodeRequest) -> Result<(), RdmaError> {
        self.kv_pool.release_many(&req.full_kv_page_ids)?;
        self.ssm_pool.release(req.ssm_slot_id)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{LoopbackTransport, TransferTag};
    use qwen4_cache::kv_pool::KvPoolConfig;
    use qwen4_cache::ssm_pool::SsmPoolConfig;
    use qwen4_core::{KvCacheDType, Qwen4Config};
    use std::sync::{Arc, RwLock};

    const FULL_LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];

    struct TestCluster {
        transport: LoopbackTransport,
        prefill_kv_buf: Arc<RwLock<Vec<u8>>>,
        prefill_ssm_buf: Arc<RwLock<Vec<u8>>>,
        decode_kv_buf: Arc<RwLock<Vec<u8>>>,
        decode_ssm_buf: Arc<RwLock<Vec<u8>>>,
        prefill: PrefillEngine,
        decode: DecodeReceiver,
    }

    fn build_test_cluster(max_kv_pages: usize, max_ssm_slots: usize) -> TestCluster {
        let kv_cfg = KvPoolConfig {
            capacity_tokens: max_kv_pages * 64,
            page_size: 64,
            num_kv_heads: 2,
            head_dim: 4,
            kv_dtype: KvCacheDType::BF16,
            full_attention_layers: FULL_LAYERS.to_vec(),
        };
        let ssm_cfg = SsmPoolConfig {
            max_slots: max_ssm_slots,
            ssm_state_bytes: 1024,
            conv_state_bytes: 256,
        };

        let prefill_kv_pool = KvPagePool::new(kv_cfg.clone()).unwrap();
        let decode_kv_pool = KvPagePool::new(kv_cfg.clone()).unwrap();
        let prefill_ssm_pool = SsmStatePool::new(ssm_cfg.clone()).unwrap();
        let decode_ssm_pool = SsmStatePool::new(ssm_cfg.clone()).unwrap();

        let transport = LoopbackTransport::new();
        let prefill_kv_buf = Arc::new(RwLock::new(vec![0u8; kv_cfg.total_memory_bytes()]));
        let prefill_ssm_buf = Arc::new(RwLock::new(vec![0u8; ssm_cfg.total_memory_bytes()]));
        let decode_kv_buf = Arc::new(RwLock::new(vec![0u8; kv_cfg.total_memory_bytes()]));
        let decode_ssm_buf = Arc::new(RwLock::new(vec![0u8; ssm_cfg.total_memory_bytes()]));

        transport
            .register_buffer(MemoryRegionId(1), Arc::clone(&prefill_kv_buf))
            .unwrap();
        transport
            .register_buffer(MemoryRegionId(2), Arc::clone(&prefill_ssm_buf))
            .unwrap();
        let decode_kv_reg = transport
            .register_buffer(MemoryRegionId(3), Arc::clone(&decode_kv_buf))
            .unwrap();
        let decode_ssm_reg = transport
            .register_buffer(MemoryRegionId(4), Arc::clone(&decode_ssm_buf))
            .unwrap();

        let prefill = PrefillEngine::new(
            prefill_kv_pool,
            prefill_ssm_pool,
            HybridRadixTree::new(64, 2048).unwrap(),
            MemoryRegionId(1),
            MemoryRegionId(2),
        );
        let decode = DecodeReceiver::new(
            decode_kv_pool,
            decode_ssm_pool,
            HybridRadixTree::new(64, 2048).unwrap(),
            decode_kv_reg,
            decode_ssm_reg,
        );

        TestCluster {
            transport,
            prefill_kv_buf,
            prefill_ssm_buf,
            decode_kv_buf,
            decode_ssm_buf,
            prefill,
            decode,
        }
    }

    fn fill_page_pattern(
        buf: &Arc<RwLock<Vec<u8>>>,
        pool: &KvPagePool,
        layer: usize,
        page: KvPageId,
        seed: u8,
    ) {
        let offset = pool.page_layer_byte_offset(layer, page).unwrap() as usize;
        let len = pool.config().bytes_per_page_per_layer();
        let mut guard = buf.write().unwrap();
        for (i, byte) in guard[offset..offset + len].iter_mut().enumerate() {
            *byte = seed.wrapping_add((i % 251) as u8);
        }
    }

    fn fill_ssm_pattern(
        buf: &Arc<RwLock<Vec<u8>>>,
        pool: &SsmStatePool,
        slot: SsmSlotId,
        ssm_seed: u8,
        conv_seed: u8,
    ) {
        let ssm_off = pool.ssm_state_byte_offset(slot).unwrap() as usize;
        let conv_off = pool.conv_state_byte_offset(slot).unwrap() as usize;
        let ssm_len = pool.config().ssm_state_bytes;
        let conv_len = pool.config().conv_state_bytes;
        let mut guard = buf.write().unwrap();
        for (i, b) in guard[ssm_off..ssm_off + ssm_len].iter_mut().enumerate() {
            *b = ssm_seed.wrapping_add((i % 239) as u8);
        }
        for (i, b) in guard[conv_off..conv_off + conv_len].iter_mut().enumerate() {
            *b = conv_seed.wrapping_add((i % 199) as u8);
        }
    }

    #[tokio::test]
    async fn end_to_end_1p1d_turn1_and_turn2_delta_prefix_handoff() {
        let mut cluster = build_test_cluster(16, 8);
        let qwen_cfg = Qwen4Config::qwen4_35b_a3b();
        assert_eq!(qwen_cfg.num_full_attention_layers(), 10);

        let turn1_tokens: Vec<u32> = (0..256).collect();
        let req1_id = RequestId::new("turn-1");
        cluster.prefill.submit_request(PrefillRequest {
            request_id: req1_id.clone(),
            bootstrap_room: 1001,
            prompt_tokens: turn1_tokens.clone(),
        });
        assert_eq!(cluster.prefill.bootstrap_queue_len(), 1);

        let active1 = cluster
            .prefill
            .bootstrap_next(&mut cluster.decode)
            .unwrap()
            .expect("turn 1 should bootstrap");
        assert_eq!(cluster.prefill.bootstrap_queue_len(), 0);
        assert_eq!(cluster.prefill.prefill_queue_len(), 1);
        assert_eq!(active1.bootstrap.negotiation.decode_matched_prefix_pages, 0);
        assert_eq!(active1.bootstrap.negotiation.delta_page_count, 4);
        assert_eq!(active1.bootstrap.dst_kv_page_ids.len(), 4);

        for &layer in &FULL_LAYERS {
            for (page_idx, &src_page) in active1.src_kv_page_ids.iter().enumerate() {
                fill_page_pattern(
                    &cluster.prefill_kv_buf,
                    &cluster.prefill.kv_pool,
                    layer,
                    src_page,
                    ((layer * 7 + page_idx) & 0xFF) as u8,
                );
            }
            let pages_pushed = cluster
                .prefill
                .push_full_attention_layer(&req1_id, layer, &cluster.transport)
                .await
                .unwrap();
            assert_eq!(pages_pushed, 4);
        }

        fill_ssm_pattern(
            &cluster.prefill_ssm_buf,
            &cluster.prefill.ssm_pool,
            active1.src_ssm_slot_id,
            0x41,
            0x91,
        );
        cluster
            .prefill
            .finish_prefill_and_enqueue_transfer(&req1_id, 42_001, &cluster.transport)
            .await
            .unwrap();
        assert_eq!(cluster.prefill.prefill_queue_len(), 0);
        assert_eq!(cluster.prefill.transfer_queue_len(), 1);

        let completions1 = cluster
            .prefill
            .poll_transfers(&cluster.transport)
            .await
            .unwrap();
        assert_eq!(completions1.len(), 1);
        let done1 = completions1[0].clone();
        assert_eq!(done1.first_token_id, 42_001);
        assert_eq!(done1.transferred_kv_pages, 4);
        assert_eq!(done1.reused_prefix_pages, 0);
        assert_eq!(done1.transferred_layers, FULL_LAYERS.to_vec());
        assert_eq!(cluster.prefill.transfer_queue_len(), 0);

        let log1 = cluster.transport.recorded_transfers();
        let kv_layers_in_order: Vec<usize> = log1
            .iter()
            .filter_map(|t| match &t.tag {
                TransferTag::KvLayer {
                    model_layer_idx,
                    page_index: 0,
                    ..
                } => Some(*model_layer_idx),
                _ => None,
            })
            .collect();
        assert_eq!(kv_layers_in_order, FULL_LAYERS.to_vec());
        assert!(matches!(
            log1[log1.len() - 2].tag,
            TransferTag::SsmState { .. }
        ));
        assert!(matches!(
            log1[log1.len() - 1].tag,
            TransferTag::ConvState { .. }
        ));

        let ready1 = cluster.decode.complete_transfer(done1).unwrap();
        assert_eq!(cluster.decode.ready_decode_queue_len(), 1);
        assert_eq!(ready1.first_token_id, 42_001);
        assert_eq!(ready1.full_kv_page_ids.len(), 4);

        for &layer in &FULL_LAYERS {
            for (idx, (&src_p, &dst_p)) in active1
                .src_kv_page_ids
                .iter()
                .zip(ready1.full_kv_page_ids.iter())
                .enumerate()
            {
                let src_off = cluster
                    .prefill
                    .kv_pool
                    .page_layer_byte_offset(layer, src_p)
                    .unwrap() as usize;
                let dst_off = cluster
                    .decode
                    .kv_pool
                    .page_layer_byte_offset(layer, dst_p)
                    .unwrap() as usize;
                let len = cluster.prefill.kv_pool.config().bytes_per_page_per_layer();
                assert_eq!(
                    cluster.decode_kv_buf.read().unwrap()[dst_off..dst_off + len],
                    cluster.prefill_kv_buf.read().unwrap()[src_off..src_off + len],
                    "layer {layer} page {idx} mismatch"
                );
            }
        }
        let src_ssm_off = cluster
            .prefill
            .ssm_pool
            .ssm_state_byte_offset(active1.src_ssm_slot_id)
            .unwrap() as usize;
        let dst_ssm_off = cluster
            .decode
            .ssm_pool
            .ssm_state_byte_offset(ready1.ssm_slot_id)
            .unwrap() as usize;
        assert_eq!(
            cluster.decode_ssm_buf.read().unwrap()[dst_ssm_off..dst_ssm_off + 1024],
            cluster.prefill_ssm_buf.read().unwrap()[src_ssm_off..src_ssm_off + 1024]
        );

        let popped1 = cluster.decode.pop_ready_decode().unwrap();
        cluster.decode.finish_decode_request(&popped1).unwrap();

        cluster.transport.clear_recorded_transfers();
        let mut turn2_tokens = turn1_tokens.clone();
        turn2_tokens.extend(500..628);
        let req2_id = RequestId::new("turn-2");

        cluster.prefill.submit_request(PrefillRequest {
            request_id: req2_id.clone(),
            bootstrap_room: 1002,
            prompt_tokens: turn2_tokens,
        });

        let active2 = cluster
            .prefill
            .bootstrap_next(&mut cluster.decode)
            .unwrap()
            .expect("turn 2 should bootstrap");
        assert_eq!(active2.bootstrap.negotiation.decode_matched_prefix_pages, 4);
        assert_eq!(active2.bootstrap.negotiation.delta_start_page, 4);
        assert_eq!(active2.bootstrap.negotiation.delta_page_count, 2);
        assert_eq!(active2.bootstrap.matched_kv_page_ids, ready1.full_kv_page_ids);
        assert_eq!(active2.bootstrap.dst_kv_page_ids.len(), 2);

        for &layer in &FULL_LAYERS {
            for (delta_idx, &src_page) in active2.src_kv_page_ids[4..6].iter().enumerate() {
                fill_page_pattern(
                    &cluster.prefill_kv_buf,
                    &cluster.prefill.kv_pool,
                    layer,
                    src_page,
                    ((layer * 13 + delta_idx + 100) & 0xFF) as u8,
                );
            }
            let pages_pushed = cluster
                .prefill
                .push_full_attention_layer(&req2_id, layer, &cluster.transport)
                .await
                .unwrap();
            assert_eq!(pages_pushed, 2, "turn 2 must push ONLY the 2 delta pages");
        }

        fill_ssm_pattern(
            &cluster.prefill_ssm_buf,
            &cluster.prefill.ssm_pool,
            active2.src_ssm_slot_id,
            0x77,
            0xE3,
        );
        cluster
            .prefill
            .finish_prefill_and_enqueue_transfer(&req2_id, 42_002, &cluster.transport)
            .await
            .unwrap();

        let completions2 = cluster
            .prefill
            .poll_transfers(&cluster.transport)
            .await
            .unwrap();
        assert_eq!(completions2.len(), 1);
        let done2 = completions2[0].clone();
        assert_eq!(done2.transferred_kv_pages, 2);
        assert_eq!(done2.reused_prefix_pages, 4);
        assert_eq!(done2.first_token_id, 42_002);

        let log2 = cluster.transport.recorded_transfers();
        let kv_write_count = log2
            .iter()
            .filter(|t| matches!(t.tag, TransferTag::KvLayer { .. }))
            .count();
        assert_eq!(kv_write_count, 20);
        assert_eq!(log2.len(), 22);

        let ready2 = cluster.decode.complete_transfer(done2).unwrap();
        assert_eq!(ready2.reused_prefix_pages, 4);
        assert_eq!(ready2.transferred_kv_pages, 2);
        assert_eq!(ready2.full_kv_page_ids.len(), 6);
        assert_eq!(&ready2.full_kv_page_ids[..4], &ready1.full_kv_page_ids[..]);

        for &layer in &FULL_LAYERS {
            for delta_idx in 0..2 {
                let src_p = active2.src_kv_page_ids[4 + delta_idx];
                let dst_p = ready2.full_kv_page_ids[4 + delta_idx];
                let src_off = cluster
                    .prefill
                    .kv_pool
                    .page_layer_byte_offset(layer, src_p)
                    .unwrap() as usize;
                let dst_off = cluster
                    .decode
                    .kv_pool
                    .page_layer_byte_offset(layer, dst_p)
                    .unwrap() as usize;
                let len = cluster.prefill.kv_pool.config().bytes_per_page_per_layer();
                assert_eq!(
                    cluster.decode_kv_buf.read().unwrap()[dst_off..dst_off + len],
                    cluster.prefill_kv_buf.read().unwrap()[src_off..src_off + len]
                );
            }
        }
    }

    #[tokio::test]
    async fn decode_prealloc_queue_defers_under_pressure_and_evicts_lru_when_unpinned() {
        let mut cluster = build_test_cluster(4, 3);

        let req1 = RequestId::new("r1");
        cluster.prefill.submit_request(PrefillRequest {
            request_id: req1.clone(),
            bootstrap_room: 1,
            prompt_tokens: (0..192).collect(),
        });
        let a1 = cluster
            .prefill
            .bootstrap_next(&mut cluster.decode)
            .unwrap()
            .unwrap();
        assert_eq!(a1.bootstrap.dst_kv_page_ids.len(), 3);

        let req2 = RequestId::new("r2");
        cluster.prefill.submit_request(PrefillRequest {
            request_id: req2.clone(),
            bootstrap_room: 2,
            prompt_tokens: (10_000..10_192).collect(),
        });
        assert!(cluster
            .prefill
            .bootstrap_next(&mut cluster.decode)
            .unwrap()
            .is_none());
        assert_eq!(cluster.prefill.bootstrap_queue_len(), 1);

        for &layer in &FULL_LAYERS {
            cluster
                .prefill
                .push_full_attention_layer(&req1, layer, &cluster.transport)
                .await
                .unwrap();
        }
        cluster
            .prefill
            .finish_prefill_and_enqueue_transfer(&req1, 7, &cluster.transport)
            .await
            .unwrap();
        let done1 = cluster
            .prefill
            .poll_transfers(&cluster.transport)
            .await
            .unwrap()
            .pop()
            .unwrap();
        let ready1 = cluster.decode.complete_transfer(done1).unwrap();
        cluster.decode.pop_ready_decode().unwrap();
        cluster.decode.finish_decode_request(&ready1).unwrap();

        let a2 = cluster
            .prefill
            .bootstrap_next(&mut cluster.decode)
            .unwrap()
            .expect("r2 should succeed after LRU eviction");
        assert_eq!(a2.bootstrap.dst_kv_page_ids.len(), 3);
    }

    #[tokio::test]
    async fn handle_bootstrap_never_returns_mismatched_request_from_front_of_prealloc_queue() {
        let mut cluster = build_test_cluster(2, 2);

        let held = cluster.decode.kv_pool.allocate_page().unwrap();
        let req_big = BootstrapRequest {
            request_id: RequestId::new("big"),
            bootstrap_room: 1,
            prompt_tokens: 128,
            page_size: 64,
            kv_dtype: KvCacheDType::BF16,
            prompt_page_hashes: vec![1, 2],
        };
        assert_eq!(
            cluster.decode.handle_bootstrap(req_big).unwrap(),
            PreallocOutcome::Deferred
        );

        cluster.decode.kv_pool.release(held).unwrap();
        let req_other = BootstrapRequest {
            request_id: RequestId::new("other"),
            bootstrap_room: 2,
            prompt_tokens: 64,
            page_size: 64,
            kv_dtype: KvCacheDType::BF16,
            prompt_page_hashes: vec![99],
        };
        match cluster.decode.handle_bootstrap(req_other).unwrap() {
            PreallocOutcome::Deferred => {}
            PreallocOutcome::Allocated(resp) => {
                assert_eq!(
                    resp.request_id,
                    RequestId::new("other"),
                    "handle_bootstrap(other) must never return another request's BootstrapResponse"
                );
            }
        }
    }

    #[tokio::test]
    async fn prefill_oom_during_bootstrap_rolls_back_both_prefill_and_decode_without_leaks() {
        let mut cluster = build_test_cluster(4, 2);
        let held_ssm1 = cluster
            .prefill
            .ssm_pool
            .allocate(SsmSlotRole::Active)
            .unwrap();
        let held_ssm2 = cluster
            .prefill
            .ssm_pool
            .allocate(SsmSlotRole::Active)
            .unwrap();

        cluster.prefill.submit_request(PrefillRequest {
            request_id: RequestId::new("oom-req"),
            bootstrap_room: 9,
            prompt_tokens: (0..128).collect(),
        });

        let err = cluster.prefill.bootstrap_next(&mut cluster.decode);
        assert!(err.is_err(), "prefill SSM exhaustion must error");

        assert_eq!(cluster.prefill.kv_pool.used_pages(), 0);
        assert_eq!(cluster.decode.kv_pool.used_pages(), 0);
        assert_eq!(cluster.decode.ssm_pool.used_slots(), 0);

        cluster.prefill.ssm_pool.release(held_ssm1).unwrap();
        cluster.prefill.ssm_pool.release(held_ssm2).unwrap();
    }

    #[tokio::test]
    async fn partial_rdma_write_failure_releases_prefill_kv_and_ssm_resources() {
        struct FailOnConvTransport {
            inner: LoopbackTransport,
        }
        impl RdmaTransport for FailOnConvTransport {
            fn transport_kind(&self) -> crate::transport::TransportKind {
                self.inner.transport_kind()
            }
            fn post_rdma_write(
                &self,
                op: RdmaWriteOp,
            ) -> crate::transport::BoxFuture<'_, Result<WorkRequestId, RdmaError>> {
                if matches!(op.tag, TransferTag::ConvState { .. }) {
                    return Box::pin(async {
                        Err(RdmaError::Ibverbs("injected conv write failure".into()))
                    });
                }
                self.inner.post_rdma_write(op)
            }
            fn poll_completion(
                &self,
                wr_id: WorkRequestId,
            ) -> crate::transport::BoxFuture<'_, Result<crate::transport::WriteCompletion, RdmaError>>
            {
                self.inner.poll_completion(wr_id)
            }
        }

        let mut cluster = build_test_cluster(4, 2);
        let req = RequestId::new("fail-mid-transfer");
        cluster.prefill.submit_request(PrefillRequest {
            request_id: req.clone(),
            bootstrap_room: 55,
            prompt_tokens: (0..128).collect(),
        });
        cluster
            .prefill
            .bootstrap_next(&mut cluster.decode)
            .unwrap()
            .unwrap();

        let failing_transport = FailOnConvTransport {
            inner: cluster.transport,
        };
        let res = cluster
            .prefill
            .finish_prefill_and_enqueue_transfer(&req, 42, &failing_transport)
            .await;
        assert!(res.is_err());

        assert_eq!(cluster.prefill.kv_pool.used_pages(), 0);
        assert_eq!(cluster.prefill.ssm_pool.used_slots(), 0);
    }

    #[tokio::test]
    async fn poll_and_complete_release_resources_even_when_radix_unpin_fails() {
        let mut cluster = build_test_cluster(4, 3);
        let req1 = RequestId::new("seed-1");
        cluster.prefill.submit_request(PrefillRequest {
            request_id: req1.clone(),
            bootstrap_room: 1,
            prompt_tokens: (0..128).collect(),
        });
        cluster
            .prefill
            .bootstrap_next(&mut cluster.decode)
            .unwrap()
            .unwrap();
        for &layer in &FULL_LAYERS {
            cluster
                .prefill
                .push_full_attention_layer(&req1, layer, &cluster.transport)
                .await
                .unwrap();
        }
        cluster
            .prefill
            .finish_prefill_and_enqueue_transfer(&req1, 1, &cluster.transport)
            .await
            .unwrap();
        let done1 = cluster
            .prefill
            .poll_transfers(&cluster.transport)
            .await
            .unwrap()
            .pop()
            .unwrap();
        let ready1 = cluster.decode.complete_transfer(done1).unwrap();
        cluster.decode.pop_ready_decode().unwrap();
        cluster.decode.finish_decode_request(&ready1).unwrap();

        let kv_before = cluster.prefill.kv_pool.used_pages();
        let ssm_before = cluster.prefill.ssm_pool.used_slots();
        let decode_kv_before = cluster.decode.kv_pool.used_pages();
        let decode_ssm_before = cluster.decode.ssm_pool.used_slots();

        let req2 = RequestId::new("poll-err");
        cluster.prefill.submit_request(PrefillRequest {
            request_id: req2.clone(),
            bootstrap_room: 2,
            prompt_tokens: (0..192).collect(),
        });
        cluster
            .prefill
            .bootstrap_next(&mut cluster.decode)
            .unwrap()
            .unwrap();
        cluster
            .prefill
            .finish_prefill_and_enqueue_transfer(&req2, 2, &cluster.transport)
            .await
            .unwrap();
        cluster
            .prefill
            .transfer_queue
            .front_mut()
            .unwrap()
            .pinned_prefix_node = Some(RadixNodeId(999_999));
        let err = cluster.prefill.poll_transfers(&cluster.transport).await;
        assert!(err.is_err());
        assert_eq!(cluster.prefill.kv_pool.used_pages(), kv_before);
        assert_eq!(cluster.prefill.ssm_pool.used_slots(), ssm_before);

        cluster
            .decode
            .pending_transfers
            .get_mut(&req2)
            .unwrap()
            .pinned_prefix_node = Some(RadixNodeId(999_999));
        let err_d = cluster.decode.complete_transfer(TransferComplete {
            request_id: req2,
            bootstrap_room: 2,
            first_token_id: 2,
            transferred_kv_pages: 1,
            reused_prefix_pages: 2,
            transferred_layers: Vec::new(),
            transferred_ssm_bytes: 0,
        });
        assert!(err_d.is_err());
        assert_eq!(cluster.decode.kv_pool.used_pages(), decode_kv_before);
        assert_eq!(cluster.decode.ssm_pool.used_slots(), decode_ssm_before);
    }

    #[tokio::test]
    async fn try_preallocate_next_sets_ssm_transfer_required_false_on_exact_cached_match() {
        let mut cluster = build_test_cluster(8, 4);
        let tokens: Vec<u32> = (0..128).collect();
        let req1 = RequestId::new("exact-1");
        cluster.prefill.submit_request(PrefillRequest {
            request_id: req1.clone(),
            bootstrap_room: 1,
            prompt_tokens: tokens.clone(),
        });
        cluster
            .prefill
            .bootstrap_next(&mut cluster.decode)
            .unwrap()
            .unwrap();
        for &layer in &FULL_LAYERS {
            cluster
                .prefill
                .push_full_attention_layer(&req1, layer, &cluster.transport)
                .await
                .unwrap();
        }
        cluster
            .prefill
            .finish_prefill_and_enqueue_transfer(&req1, 9, &cluster.transport)
            .await
            .unwrap();
        let done1 = cluster
            .prefill
            .poll_transfers(&cluster.transport)
            .await
            .unwrap()
            .pop()
            .unwrap();
        let ready1 = cluster.decode.complete_transfer(done1).unwrap();
        cluster.decode.pop_ready_decode().unwrap();
        cluster.decode.finish_decode_request(&ready1).unwrap();

        let req2 = RequestId::new("exact-2");
        cluster.prefill.submit_request(PrefillRequest {
            request_id: req2,
            bootstrap_room: 2,
            prompt_tokens: tokens,
        });
        let active2 = cluster
            .prefill
            .bootstrap_next(&mut cluster.decode)
            .unwrap()
            .unwrap();
        assert_eq!(active2.bootstrap.negotiation.delta_page_count, 0);
        assert!(!active2.bootstrap.negotiation.ssm_transfer_required);
    }
}
