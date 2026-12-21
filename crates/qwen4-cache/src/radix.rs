use crate::kv_pool::{KvPageId, KvPagePool};
use crate::ssm_pool::{SsmSlotId, SsmStatePool};
use crate::CacheError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

pub const DEFAULT_SSM_CHECKPOINT_INTERVAL_TOKENS: usize = 2048;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const ROOT_NODE_ID: RadixNodeId = RadixNodeId(0);

pub type PageHash = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RadixNodeId(pub u64);

pub fn hash_token_page(parent_hash: PageHash, page_tokens: &[u32]) -> PageHash {
    let mut h = parent_hash ^ FNV_OFFSET_BASIS;
    for &tok in page_tokens {
        h ^= u64::from(tok);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    h
}

pub fn compute_page_hashes(tokens: &[u32], page_size: usize) -> Vec<PageHash> {
    if page_size == 0 {
        return Vec::new();
    }
    let mut hashes = Vec::with_capacity(tokens.len() / page_size);
    let mut parent_hash = 0u64;
    for chunk in tokens.chunks_exact(page_size) {
        let next_hash = hash_token_page(parent_hash, chunk);
        hashes.push(next_hash);
        parent_hash = next_hash;
    }
    hashes
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridPrefixMatch {
    pub matched_pages: usize,
    pub matched_tokens: usize,
    pub kv_page_ids: Vec<KvPageId>,
    pub ssm_checkpoint: Option<SsmSlotId>,
    pub checkpoint_node_id: Option<RadixNodeId>,
    pub raw_kv_matched_pages: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EvictionStats {
    pub evicted_nodes: usize,
    pub freed_kv_pages: usize,
    pub freed_ssm_checkpoints: usize,
}

#[derive(Debug)]
struct RadixNode {
    parent: Option<RadixNodeId>,
    page_hash: PageHash,
    kv_page_id: Option<KvPageId>,
    ssm_checkpoint: Option<SsmSlotId>,
    lock_ref: u32,
    last_access_tick: u64,
    children: HashMap<PageHash, RadixNodeId>,
}

#[derive(Debug)]
pub struct HybridRadixTree {
    page_size: usize,
    checkpoint_interval_tokens: usize,
    nodes: HashMap<RadixNodeId, RadixNode>,
    next_node_id: u64,
    tick: u64,
    evictable_leaves: BTreeSet<(u64, RadixNodeId)>,
    cached_pages: usize,
    cached_ssm_checkpoints: usize,
}

impl HybridRadixTree {
    pub fn new(page_size: usize, checkpoint_interval_tokens: usize) -> Result<Self, CacheError> {
        if page_size == 0 || checkpoint_interval_tokens == 0 {
            return Err(CacheError::InvalidConfig(
                "page_size and checkpoint_interval_tokens must be non-zero".into(),
            ));
        }
        if !checkpoint_interval_tokens.is_multiple_of(page_size) {
            return Err(CacheError::InvalidConfig(
                "checkpoint_interval_tokens must be a multiple of page_size".into(),
            ));
        }
        let mut nodes = HashMap::new();
        nodes.insert(
            ROOT_NODE_ID,
            RadixNode {
                parent: None,
                page_hash: 0,
                kv_page_id: None,
                ssm_checkpoint: None,
                lock_ref: 0,
                last_access_tick: 0,
                children: HashMap::new(),
            },
        );
        Ok(Self {
            page_size,
            checkpoint_interval_tokens,
            nodes,
            next_node_id: 1,
            tick: 0,
            evictable_leaves: BTreeSet::new(),
            cached_pages: 0,
            cached_ssm_checkpoints: 0,
        })
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn checkpoint_interval_tokens(&self) -> usize {
        self.checkpoint_interval_tokens
    }

    pub fn should_checkpoint_page(&self, page_index_1based: usize) -> bool {
        page_index_1based > 0
            && (page_index_1based * self.page_size)
                .is_multiple_of(self.checkpoint_interval_tokens)
    }

    pub fn cached_pages(&self) -> usize {
        self.cached_pages
    }

    pub fn cached_ssm_checkpoints(&self) -> usize {
        self.cached_ssm_checkpoints
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn touch_node(&mut self, node_id: RadixNodeId) {
        if node_id == ROOT_NODE_ID {
            return;
        }
        let new_tick = self.next_tick();
        if let Some(node) = self.nodes.get_mut(&node_id) {
            let old_tick = node.last_access_tick;
            let was_evictable = node.children.is_empty() && node.lock_ref == 0;
            node.last_access_tick = new_tick;
            if was_evictable {
                self.evictable_leaves.remove(&(old_tick, node_id));
                self.evictable_leaves.insert((new_tick, node_id));
            }
        }
    }

    pub fn insert_prefix(
        &mut self,
        page_hashes: &[PageHash],
        kv_page_ids: &[KvPageId],
        ssm_checkpoints: &[(usize, SsmSlotId)],
        kv_pool: &mut KvPagePool,
        ssm_pool: &mut SsmStatePool,
    ) -> Result<Option<RadixNodeId>, CacheError> {
        if page_hashes.len() != kv_page_ids.len() {
            return Err(CacheError::InvalidRadixOperation(format!(
                "page_hashes len ({}) != kv_page_ids len ({})",
                page_hashes.len(),
                kv_page_ids.len()
            )));
        }
        if page_hashes.is_empty() {
            return Ok(None);
        }

        let mut ckpt_map = HashMap::with_capacity(ssm_checkpoints.len());
        for &(page_idx_1based, slot_id) in ssm_checkpoints {
            if page_idx_1based == 0 || page_idx_1based > page_hashes.len() {
                return Err(CacheError::InvalidRadixOperation(format!(
                    "SSM checkpoint page index {page_idx_1based} out of bounds 1..={}",
                    page_hashes.len()
                )));
            }
            if ssm_pool.refcount(slot_id)? == 0 {
                return Err(CacheError::InvalidSsmSlot(slot_id.0));
            }
            ckpt_map.insert(page_idx_1based - 1, slot_id);
        }

        {
            let mut probe_id = ROOT_NODE_ID;
            let mut diverged = false;
            for (i, &hash) in page_hashes.iter().enumerate() {
                if !diverged {
                    if let Some(child_id) = self
                        .nodes
                        .get(&probe_id)
                        .and_then(|n| n.children.get(&hash).copied())
                    {
                        probe_id = child_id;
                        continue;
                    }
                    diverged = true;
                }
                let kv_page = kv_page_ids[i];
                if kv_pool.refcount(kv_page)? == 0 {
                    return Err(CacheError::InvalidKvPage(kv_page.0));
                }
            }
        }

        let mut curr_id = ROOT_NODE_ID;
        for i in 0..page_hashes.len() {
            let hash = page_hashes[i];
            let existing_child = self
                .nodes
                .get(&curr_id)
                .and_then(|n| n.children.get(&hash).copied());

            if let Some(child_id) = existing_child {
                self.touch_node(child_id);
                if let Some(&slot_id) = ckpt_map.get(&i) {
                    let needs_ckpt = self
                        .nodes
                        .get(&child_id)
                        .map(|n| n.ssm_checkpoint.is_none())
                        .unwrap_or(false);
                    if needs_ckpt {
                        ssm_pool.retain(slot_id)?;
                        if let Some(child) = self.nodes.get_mut(&child_id) {
                            child.ssm_checkpoint = Some(slot_id);
                            self.cached_ssm_checkpoints += 1;
                        }
                    }
                }
                curr_id = child_id;
            } else {
                let kv_page = kv_page_ids[i];
                kv_pool.retain(kv_page)?;

                let ssm_ckpt = if let Some(&slot_id) = ckpt_map.get(&i) {
                    if let Err(err) = ssm_pool.retain(slot_id) {
                        let _ = kv_pool.release(kv_page);
                        return Err(err);
                    }
                    Some(slot_id)
                } else {
                    None
                };

                let new_id = RadixNodeId(self.next_node_id);
                self.next_node_id += 1;
                let now = self.next_tick();

                if curr_id != ROOT_NODE_ID
                    && let Some(parent) = self.nodes.get(&curr_id)
                    && parent.children.is_empty()
                    && parent.lock_ref == 0
                {
                    self.evictable_leaves
                        .remove(&(parent.last_access_tick, curr_id));
                }

                if let Some(parent) = self.nodes.get_mut(&curr_id) {
                    parent.children.insert(hash, new_id);
                }
                self.nodes.insert(
                    new_id,
                    RadixNode {
                        parent: Some(curr_id),
                        page_hash: hash,
                        kv_page_id: Some(kv_page),
                        ssm_checkpoint: ssm_ckpt,
                        lock_ref: 0,
                        last_access_tick: now,
                        children: HashMap::new(),
                    },
                );
                self.evictable_leaves.insert((now, new_id));
                self.cached_pages += 1;
                if ssm_ckpt.is_some() {
                    self.cached_ssm_checkpoints += 1;
                }
                curr_id = new_id;
            }
        }

        Ok(Some(curr_id))
    }

    pub fn insert_prefix_metadata_only(
        &mut self,
        page_hashes: &[PageHash],
        kv_page_ids: &[KvPageId],
        leaf_ssm_checkpoint: Option<SsmSlotId>,
    ) -> Result<Option<RadixNodeId>, CacheError> {
        if page_hashes.len() != kv_page_ids.len() {
            return Err(CacheError::InvalidRadixOperation(format!(
                "page_hashes len ({}) != kv_page_ids len ({})",
                page_hashes.len(),
                kv_page_ids.len()
            )));
        }
        if page_hashes.is_empty() {
            return Ok(None);
        }
        let last_idx = page_hashes.len() - 1;
        let mut curr_id = ROOT_NODE_ID;
        for i in 0..page_hashes.len() {
            let hash = page_hashes[i];
            let ssm_ckpt = if i == last_idx {
                leaf_ssm_checkpoint
            } else {
                None
            };
            let existing_child = self
                .nodes
                .get(&curr_id)
                .and_then(|n| n.children.get(&hash).copied());
            if let Some(child_id) = existing_child {
                self.touch_node(child_id);
                if let Some(slot_id) = ssm_ckpt
                    && let Some(child) = self.nodes.get_mut(&child_id)
                {
                    if child.ssm_checkpoint.is_none() {
                        self.cached_ssm_checkpoints += 1;
                    }
                    child.ssm_checkpoint = Some(slot_id);
                }
                curr_id = child_id;
            } else {
                let new_id = RadixNodeId(self.next_node_id);
                self.next_node_id += 1;
                let now = self.next_tick();
                if curr_id != ROOT_NODE_ID
                    && let Some(parent) = self.nodes.get(&curr_id)
                    && parent.children.is_empty()
                    && parent.lock_ref == 0
                {
                    self.evictable_leaves
                        .remove(&(parent.last_access_tick, curr_id));
                }
                if let Some(parent) = self.nodes.get_mut(&curr_id) {
                    parent.children.insert(hash, new_id);
                }
                self.nodes.insert(
                    new_id,
                    RadixNode {
                        parent: Some(curr_id),
                        page_hash: hash,
                        kv_page_id: Some(kv_page_ids[i]),
                        ssm_checkpoint: ssm_ckpt,
                        lock_ref: 0,
                        last_access_tick: now,
                        children: HashMap::new(),
                    },
                );
                self.evictable_leaves.insert((now, new_id));
                self.cached_pages += 1;
                if ssm_ckpt.is_some() {
                    self.cached_ssm_checkpoints += 1;
                }
                curr_id = new_id;
            }
        }
        Ok(Some(curr_id))
    }

    pub fn remove_prefix_metadata_only(
        &mut self,
        page_hashes: &[PageHash],
        expected_ssm: SsmSlotId,
    ) -> bool {
        if page_hashes.is_empty() {
            return false;
        }
        let mut curr_id = ROOT_NODE_ID;
        let mut path = Vec::with_capacity(page_hashes.len());
        for &hash in page_hashes {
            let Some(child_id) = self
                .nodes
                .get(&curr_id)
                .and_then(|n| n.children.get(&hash).copied())
            else {
                return false;
            };
            path.push(child_id);
            curr_id = child_id;
        }

        let Some(leaf) = self.nodes.get_mut(&curr_id) else {
            return false;
        };
        if leaf.ssm_checkpoint != Some(expected_ssm) {
            return false;
        }
        leaf.ssm_checkpoint = None;
        self.cached_ssm_checkpoints = self.cached_ssm_checkpoints.saturating_sub(1);

        for node_id in path.into_iter().rev() {
            let can_remove = self.nodes.get(&node_id).is_some_and(|n| {
                n.children.is_empty() && n.lock_ref == 0 && n.ssm_checkpoint.is_none()
            });
            if !can_remove {
                break;
            }
            let Some(removed) = self.nodes.remove(&node_id) else {
                break;
            };
            self.evictable_leaves
                .remove(&(removed.last_access_tick, node_id));
            if removed.kv_page_id.is_some() {
                self.cached_pages = self.cached_pages.saturating_sub(1);
            }
            if let Some(parent_id) = removed.parent
                && let Some(parent) = self.nodes.get_mut(&parent_id)
            {
                parent.children.remove(&removed.page_hash);
                if parent_id != ROOT_NODE_ID
                    && parent.children.is_empty()
                    && parent.lock_ref == 0
                {
                    self.evictable_leaves
                        .insert((parent.last_access_tick, parent_id));
                }
            }
        }
        true
    }

    pub fn match_prefix(&mut self, page_hashes: &[PageHash]) -> HybridPrefixMatch {
        let mut curr_id = ROOT_NODE_ID;
        let mut raw_kv_pages = Vec::new();
        let mut deepest_aligned: Option<(usize, SsmSlotId, RadixNodeId)> = None;

        for &hash in page_hashes {
            let next_id = self
                .nodes
                .get(&curr_id)
                .and_then(|n| n.children.get(&hash).copied());
            let Some(child_id) = next_id else {
                break;
            };
            self.touch_node(child_id);
            if let Some(child) = self.nodes.get(&child_id) {
                if let Some(kv_page) = child.kv_page_id {
                    raw_kv_pages.push(kv_page);
                }
                if let Some(ssm_slot) = child.ssm_checkpoint {
                    deepest_aligned = Some((raw_kv_pages.len(), ssm_slot, child_id));
                }
            }
            curr_id = child_id;
        }

        let raw_kv_matched_pages = raw_kv_pages.len();
        match deepest_aligned {
            Some((aligned_pages, ssm_slot, node_id)) => {
                raw_kv_pages.truncate(aligned_pages);
                HybridPrefixMatch {
                    matched_pages: aligned_pages,
                    matched_tokens: aligned_pages * self.page_size,
                    kv_page_ids: raw_kv_pages,
                    ssm_checkpoint: Some(ssm_slot),
                    checkpoint_node_id: Some(node_id),
                    raw_kv_matched_pages,
                }
            }
            None => HybridPrefixMatch {
                matched_pages: 0,
                matched_tokens: 0,
                kv_page_ids: Vec::new(),
                ssm_checkpoint: None,
                checkpoint_node_id: None,
                raw_kv_matched_pages,
            },
        }
    }

    fn collect_path_to_root(&self, node_id: RadixNodeId) -> Result<Vec<RadixNodeId>, CacheError> {
        if node_id == ROOT_NODE_ID || !self.nodes.contains_key(&node_id) {
            return Err(CacheError::InvalidRadixOperation(format!(
                "unknown radix node {}",
                node_id.0
            )));
        }
        let mut path = Vec::new();
        let mut curr = node_id;
        while curr != ROOT_NODE_ID {
            let node = self.nodes.get(&curr).ok_or_else(|| {
                CacheError::InvalidRadixOperation(format!("corrupted radix parent chain at {}", curr.0))
            })?;
            path.push(curr);
            curr = node.parent.unwrap_or(ROOT_NODE_ID);
        }
        Ok(path)
    }

    pub fn pin_prefix(&mut self, node_id: RadixNodeId) -> Result<(), CacheError> {
        let path = self.collect_path_to_root(node_id)?;
        for id in path {
            if let Some(node) = self.nodes.get_mut(&id) {
                if node.lock_ref == 0 && node.children.is_empty() {
                    self.evictable_leaves.remove(&(node.last_access_tick, id));
                }
                node.lock_ref = node
                    .lock_ref
                    .checked_add(1)
                    .ok_or_else(|| CacheError::InvalidRadixOperation("lock_ref overflow".into()))?;
            }
        }
        Ok(())
    }

    pub fn unpin_prefix(&mut self, node_id: RadixNodeId) -> Result<(), CacheError> {
        let path = self.collect_path_to_root(node_id)?;
        for &id in &path {
            let lock_ref = self.nodes.get(&id).map(|n| n.lock_ref).unwrap_or(0);
            if lock_ref == 0 {
                return Err(CacheError::InvalidRadixOperation(format!(
                    "cannot unpin node {} with lock_ref 0",
                    id.0
                )));
            }
        }
        for id in path {
            if let Some(node) = self.nodes.get_mut(&id) {
                node.lock_ref -= 1;
                if node.lock_ref == 0 && node.children.is_empty() {
                    self.evictable_leaves.insert((node.last_access_tick, id));
                }
            }
        }
        Ok(())
    }

    fn leaf_chain_reclaims(
        &self,
        leaf_id: RadixNodeId,
        want_kv: bool,
        want_ssm: bool,
    ) -> bool {
        let mut cur = Some(leaf_id);
        while let Some(id) = cur {
            if id == ROOT_NODE_ID {
                break;
            }
            let Some(node) = self.nodes.get(&id) else {
                break;
            };
            if node.lock_ref != 0 {
                break;
            }
            if (want_kv && node.kv_page_id.is_some())
                || (want_ssm && node.ssm_checkpoint.is_some())
            {
                return true;
            }
            cur = node.parent;
        }
        false
    }

    pub fn evict_lru(
        &mut self,
        kv_pool: &mut KvPagePool,
        ssm_pool: &mut SsmStatePool,
        target_kv_pages: usize,
        target_ssm_slots: usize,
    ) -> Result<EvictionStats, CacheError> {
        let mut stats = EvictionStats::default();
        while stats.freed_kv_pages < target_kv_pages
            || stats.freed_ssm_checkpoints < target_ssm_slots
        {
            let want_kv = stats.freed_kv_pages < target_kv_pages;
            let want_ssm = stats.freed_ssm_checkpoints < target_ssm_slots;
            let candidate = if want_kv && want_ssm {
                self.evictable_leaves.iter().next().copied()
            } else {
                self.evictable_leaves
                    .iter()
                    .copied()
                    .find(|&(_, id)| self.leaf_chain_reclaims(id, want_kv, want_ssm))
            };
            let Some(entry) = candidate else {
                break;
            };
            self.evictable_leaves.remove(&entry);
            let (_, leaf_id) = entry;
            let Some(leaf) = self.nodes.remove(&leaf_id) else {
                continue;
            };

            if let Some(parent_id) = leaf.parent
                && let Some(parent) = self.nodes.get_mut(&parent_id)
            {
                parent.children.remove(&leaf.page_hash);
                if parent_id != ROOT_NODE_ID && parent.children.is_empty() && parent.lock_ref == 0 {
                    self.evictable_leaves
                        .insert((parent.last_access_tick, parent_id));
                }
            }

            if let Some(kv_page) = leaf.kv_page_id {
                kv_pool.release(kv_page)?;
                self.cached_pages -= 1;
                stats.freed_kv_pages += 1;
            }
            if let Some(ssm_slot) = leaf.ssm_checkpoint {
                ssm_pool.release(ssm_slot)?;
                self.cached_ssm_checkpoints -= 1;
                stats.freed_ssm_checkpoints += 1;
            }
            stats.evicted_nodes += 1;
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ssm_pool::{SsmPoolConfig, SsmSlotRole};
    use qwen4_core::Qwen4Config;

    fn make_pools(max_tokens: usize, max_ssm_slots: usize) -> (KvPagePool, SsmStatePool) {
        let mut cfg = Qwen4Config::qwen4_35b_a3b();
        cfg.max_context_tokens = max_tokens;
        let kv_pool = KvPagePool::from_qwen4_config(&cfg).unwrap();
        let ssm_pool = SsmStatePool::new(SsmPoolConfig {
            max_slots: max_ssm_slots,
            ssm_state_bytes: 256,
            conv_state_bytes: 64,
        })
        .unwrap();
        (kv_pool, ssm_pool)
    }

    #[test]
    fn longest_prefix_match_returns_kv_pages_and_latest_aligned_ssm_checkpoint() {
        let (mut kv_pool, mut ssm_pool) = make_pools(64 * 64, 8);
        let mut tree = HybridRadixTree::new(64, DEFAULT_SSM_CHECKPOINT_INTERVAL_TOKENS).unwrap();
        assert!(tree.should_checkpoint_page(32));
        assert!(!tree.should_checkpoint_page(31));

        let tokens: Vec<u32> = (0..(40 * 64) as u32).collect();
        let hashes = compute_page_hashes(&tokens, 64);
        assert_eq!(hashes.len(), 40);

        let kv_pages = kv_pool.allocate_pages(40).unwrap();
        let ssm_ckpt_32 = ssm_pool.allocate(SsmSlotRole::PrefixCheckpoint).unwrap();

        tree.insert_prefix(
            &hashes,
            &kv_pages,
            &[(32, ssm_ckpt_32)],
            &mut kv_pool,
            &mut ssm_pool,
        )
        .unwrap();
        kv_pool.release_many(&kv_pages).unwrap();
        ssm_pool.release(ssm_ckpt_32).unwrap();
        assert_eq!(kv_pool.used_pages(), 40);
        assert_eq!(ssm_pool.used_slots(), 1);

        let mut query_tokens = tokens[..(38 * 64)].to_vec();
        query_tokens.extend((100_000..100_000 + (7 * 64)).map(|x| x as u32));
        let query_hashes = compute_page_hashes(&query_tokens, 64);

        let matched = tree.match_prefix(&query_hashes);
        assert_eq!(matched.raw_kv_matched_pages, 38);
        assert_eq!(matched.matched_pages, 32);
        assert_eq!(matched.matched_tokens, 2048);
        assert_eq!(matched.kv_page_ids, kv_pages[..32]);
        assert_eq!(matched.ssm_checkpoint, Some(ssm_ckpt_32));
        assert!(matched.checkpoint_node_id.is_some());
    }

    #[test]
    fn atomic_lru_eviction_respects_pins_and_frees_kv_and_ssm_together() {
        let (mut kv_pool, mut ssm_pool) = make_pools(64 * 16, 4);
        let mut tree = HybridRadixTree::new(64, 256).unwrap();

        let tokens_a: Vec<u32> = (0..256).collect();
        let hashes_a = compute_page_hashes(&tokens_a, 64);
        let pages_a = kv_pool.allocate_pages(4).unwrap();
        let ssm_a = ssm_pool.allocate(SsmSlotRole::PrefixCheckpoint).unwrap();
        tree.insert_prefix(&hashes_a, &pages_a, &[(4, ssm_a)], &mut kv_pool, &mut ssm_pool)
            .unwrap();
        kv_pool.release_many(&pages_a).unwrap();
        ssm_pool.release(ssm_a).unwrap();

        let tokens_b: Vec<u32> = (10_000..10_256).collect();
        let hashes_b = compute_page_hashes(&tokens_b, 64);
        let pages_b = kv_pool.allocate_pages(4).unwrap();
        let ssm_b = ssm_pool.allocate(SsmSlotRole::PrefixCheckpoint).unwrap();
        let leaf_b = tree
            .insert_prefix(&hashes_b, &pages_b, &[(4, ssm_b)], &mut kv_pool, &mut ssm_pool)
            .unwrap()
            .unwrap();
        kv_pool.release_many(&pages_b).unwrap();
        ssm_pool.release(ssm_b).unwrap();

        let match_a = tree.match_prefix(&hashes_a);
        assert_eq!(match_a.matched_pages, 4);
        tree.pin_prefix(leaf_b).unwrap();

        let stats = tree.evict_lru(&mut kv_pool, &mut ssm_pool, 4, 1).unwrap();
        assert_eq!(stats.freed_kv_pages, 4);
        assert_eq!(stats.freed_ssm_checkpoints, 1);
        assert_eq!(kv_pool.used_pages(), 4);
        assert_eq!(ssm_pool.used_slots(), 1);

        assert_eq!(tree.match_prefix(&hashes_a).matched_pages, 0);
        assert_eq!(tree.match_prefix(&hashes_b).matched_pages, 4);

        let stats_pinned = tree.evict_lru(&mut kv_pool, &mut ssm_pool, 4, 1).unwrap();
        assert_eq!(stats_pinned.freed_kv_pages, 0);
        assert_eq!(stats_pinned.freed_ssm_checkpoints, 0);

        tree.unpin_prefix(leaf_b).unwrap();
        let stats_unpinned = tree.evict_lru(&mut kv_pool, &mut ssm_pool, 4, 1).unwrap();
        assert_eq!(stats_unpinned.freed_kv_pages, 4);
        assert_eq!(stats_unpinned.freed_ssm_checkpoints, 1);
        assert_eq!(kv_pool.used_pages(), 0);
        assert_eq!(ssm_pool.used_slots(), 0);
    }

    #[test]
    fn insert_prefix_is_atomic_on_invalid_page_or_ssm_slot_without_leaks() {
        let (mut kv_pool, mut ssm_pool) = make_pools(64 * 8, 4);
        let mut tree = HybridRadixTree::new(64, 256).unwrap();

        let tokens: Vec<u32> = (0..192).collect();
        let hashes = compute_page_hashes(&tokens, 64);
        let valid_pages = kv_pool.allocate_pages(2).unwrap();
        let invalid_page = KvPageId(999);
        let bad_pages = vec![valid_pages[0], valid_pages[1], invalid_page];

        assert!(
            tree.insert_prefix(&hashes, &bad_pages, &[], &mut kv_pool, &mut ssm_pool)
                .is_err()
        );
        assert_eq!(tree.cached_pages(), 0);
        assert_eq!(tree.match_prefix(&hashes).raw_kv_matched_pages, 0);
        assert_eq!(kv_pool.refcount(valid_pages[0]).unwrap(), 1);
        assert_eq!(kv_pool.refcount(valid_pages[1]).unwrap(), 1);

        let p2 = kv_pool.allocate_page().unwrap();
        let good_pages = vec![valid_pages[0], valid_pages[1], p2];
        assert!(
            tree.insert_prefix(
                &hashes,
                &good_pages,
                &[(3, SsmSlotId(999))],
                &mut kv_pool,
                &mut ssm_pool
            )
            .is_err()
        );
        assert_eq!(tree.cached_pages(), 0);
        for &p in &good_pages {
            assert_eq!(kv_pool.refcount(p).unwrap(), 1);
        }
    }

    #[test]
    fn evict_lru_preserves_older_kv_only_branch_when_only_ssm_slot_needed() {
        let (mut kv_pool, mut ssm_pool) = make_pools(64 * 16, 4);
        let mut tree = HybridRadixTree::new(64, 256).unwrap();

        let tokens_kv: Vec<u32> = (0..128).collect();
        let hashes_kv = compute_page_hashes(&tokens_kv, 64);
        let pages_kv = kv_pool.allocate_pages(2).unwrap();
        tree.insert_prefix(&hashes_kv, &pages_kv, &[], &mut kv_pool, &mut ssm_pool)
            .unwrap();
        kv_pool.release_many(&pages_kv).unwrap();

        let tokens_ssm: Vec<u32> = (10_000..10_256).collect();
        let hashes_ssm = compute_page_hashes(&tokens_ssm, 64);
        let pages_ssm = kv_pool.allocate_pages(4).unwrap();
        let ssm_slot = ssm_pool.allocate(SsmSlotRole::PrefixCheckpoint).unwrap();
        tree.insert_prefix(
            &hashes_ssm,
            &pages_ssm,
            &[(4, ssm_slot)],
            &mut kv_pool,
            &mut ssm_pool,
        )
        .unwrap();
        kv_pool.release_many(&pages_ssm).unwrap();
        ssm_pool.release(ssm_slot).unwrap();

        let stats = tree.evict_lru(&mut kv_pool, &mut ssm_pool, 0, 1).unwrap();
        assert_eq!(stats.freed_ssm_checkpoints, 1);
        assert_eq!(
            tree.match_prefix(&hashes_kv).raw_kv_matched_pages,
            2,
            "older KV-only branch must remain warm when only an SSM slot was needed"
        );
        assert_eq!(tree.match_prefix(&hashes_ssm).matched_pages, 0);
    }

    #[test]
    fn remove_prefix_metadata_only_prunes_empty_nodes_without_leaking_ancestors() {
        let mut tree = HybridRadixTree::new(16, 1024).unwrap();
        let tokens_a: Vec<u32> = (0..64).collect();
        let tokens_b: Vec<u32> = (0..32).chain(1000..1032).collect();
        let hashes_a = compute_page_hashes(&tokens_a, 16);
        let hashes_b = compute_page_hashes(&tokens_b, 16);
        let pages: Vec<KvPageId> = (0..4).map(KvPageId).collect();

        tree.insert_prefix_metadata_only(&hashes_a, &pages, Some(SsmSlotId(1)))
            .unwrap();
        tree.insert_prefix_metadata_only(&hashes_b, &pages, Some(SsmSlotId(2)))
            .unwrap();
        assert_eq!(tree.cached_ssm_checkpoints(), 2);

        assert!(tree.remove_prefix_metadata_only(&hashes_a, SsmSlotId(1)));
        assert_eq!(tree.cached_ssm_checkpoints(), 1);
        assert_eq!(tree.match_prefix(&hashes_a).ssm_checkpoint, None);
        assert_eq!(
            tree.match_prefix(&hashes_b).ssm_checkpoint,
            Some(SsmSlotId(2))
        );
        assert!(tree.remove_prefix_metadata_only(&hashes_b, SsmSlotId(2)));
        assert_eq!(tree.cached_ssm_checkpoints(), 0);
        assert_eq!(tree.cached_pages(), 0);
    }
}
