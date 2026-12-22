use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

use crate::contracts::RunIdentity;
use crate::model_config::{DraftKvPrecision, ParallelMode, PrecisionProfile};
use crate::mxfp4::KvDtype;

pub const ANONYMOUS_SCOPE: &str = "anonymous:none";
pub const RADIX_PAGE_TOKENS: usize = 64;

type ScopeKey = (String, String, Option<String>);

fn canonical_component(value: Option<&str>) -> String {
    match value {
        None => ANONYMOUS_SCOPE.into(),
        Some(value) => format!("named:{}:{value}", value.len()),
    }
}

fn canonical_conversation(conversation_id: Option<&str>) -> Option<String> {
    conversation_id.map(|conversation| {
        let digest = format!("conversation-{:x}", Sha256::digest(conversation.as_bytes()));
        canonical_component(Some(&digest))
    })
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheScope {
    pub tenant: String,
    pub run_id: String,
    pub conversation_id: Option<String>,
    pub deletion_generation: u64,
}

impl Drop for CacheScope {
    fn drop(&mut self) {
        self.tenant.zeroize();
        self.run_id.zeroize();
        self.conversation_id.zeroize();
    }
}

impl CacheScope {
    pub fn canonical(tenant: Option<&str>, run_id: Option<&str>, deletion_generation: u64) -> Self {
        Self {
            tenant: canonical_component(tenant),
            run_id: canonical_component(run_id),
            conversation_id: None,
            deletion_generation,
        }
    }

    pub fn canonical_with_conversation(
        tenant: Option<&str>,
        run_id: Option<&str>,
        conversation_id: Option<&str>,
        deletion_generation: u64,
    ) -> Self {
        Self {
            tenant: canonical_component(tenant),
            run_id: canonical_component(run_id),
            conversation_id: canonical_conversation(conversation_id),
            deletion_generation,
        }
    }

    pub fn from_identity(identity: &RunIdentity) -> Result<Self> {
        identity.validate()?;
        Ok(Self::canonical_with_conversation(
            Some(&identity.tenant),
            identity.run_id.as_deref(),
            identity.conversation_id.as_deref(),
            identity.deletion_generation_ticket,
        ))
    }

    pub fn same_run(&self, other: &Self) -> bool {
        self.tenant == other.tenant
            && self.run_id == other.run_id
            && self.conversation_id == other.conversation_id
    }

    pub fn same_tenant_run(&self, other: &Self) -> bool {
        self.tenant == other.tenant && self.run_id == other.run_id
    }

    fn scope_key(&self) -> ScopeKey {
        (
            self.tenant.clone(),
            self.run_id.clone(),
            self.conversation_id.clone(),
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheGeometry {
    pub main_layers: usize,
    pub indexer_layers: usize,
    pub mtp_layers: usize,
    pub gdp_layers: usize,
    pub page_tokens: usize,
    pub hidden_size: usize,
    pub indexer_dim: usize,
}

impl Default for CacheGeometry {
    fn default() -> Self {
        Self {
            main_layers: 12,
            indexer_layers: 12,
            mtp_layers: 1,
            gdp_layers: 40,
            page_tokens: RADIX_PAGE_TOKENS,
            hidden_size: 5_632,
            indexer_dim: 128,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixIdentity {
    pub scope: CacheScope,
    pub conversation_id: Option<String>,
    pub weights_fingerprint: [u8; 32],
    pub geometry: CacheGeometry,
    pub precision: PrecisionProfile,
    pub parallel_mode: ParallelMode,
    pub kv_dtype: KvDtype,
    pub draft_kv_precision: DraftKvPrecision,
    pub image_digest: [u8; 32],
    pub mrope_positions: Vec<u32>,
}

impl PrefixIdentity {
    pub fn new(scope: CacheScope, weights_fingerprint: [u8; 32]) -> Self {
        Self {
            scope,
            conversation_id: None,
            weights_fingerprint,
            geometry: CacheGeometry::default(),
            precision: PrecisionProfile::Baseline,
            parallel_mode: ParallelMode::Tp2,
            kv_dtype: KvDtype::Fp8E4M3,
            draft_kv_precision: DraftKvPrecision::Fp8,
            image_digest: [0; 32],
            mrope_positions: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CheckpointReason {
    Hybrid,
    TurnBoundary,
    ForkPoint,
    FinalAligned,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LookupPolicy {
    pub allow_prefix_pin: bool,
    pub read_only: bool,
    pub final_turn: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointId {
    pub node_id: Option<usize>,
    pub token_count: usize,
    pub generation: u64,
    pub reason: CheckpointReason,
}

#[derive(Clone, Debug)]
pub struct RadixMatch {
    pub matched_tokens: usize,
    pub node_ids: Vec<usize>,
    pub checkpoint: Option<CheckpointId>,
    pub pin_acquired: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RadixInsert {
    pub inserted_nodes: usize,
    pub reused_nodes: usize,
    pub matched_tokens: usize,
    pub checkpoint: Option<CheckpointId>,
    pub checkpoint_created: bool,
    pub node_ids: Vec<usize>,
    pub inserted_node_ids: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RadixNodeSnapshot {
    pub node_id: usize,
    pub token_count: usize,
    pub active_refs: usize,
    pub cache_refs: usize,
    pub pin_refs: usize,
    pub immutable: bool,
    pub checkpoint_count: usize,
    pub last_used: u64,
}

#[derive(Clone, Debug)]
struct Checkpoint {
    identity: PrefixIdentity,
    token_count: usize,
    tail_tokens: Zeroizing<Vec<u32>>,
    reason: CheckpointReason,
    generation: u64,
    last_used: u64,
}

impl Checkpoint {
    fn byte_len(&self) -> usize {
        identity_byte_len(&self.identity)
            .saturating_add(self.tail_tokens.len().saturating_mul(4))
            .saturating_add(std::mem::size_of::<u64>())
    }
}

fn identity_byte_len(identity: &PrefixIdentity) -> usize {
    identity
        .scope
        .tenant
        .len()
        .saturating_add(identity.scope.run_id.len())
        .saturating_add(
            identity
                .scope
                .conversation_id
                .as_ref()
                .map_or(0, String::len),
        )
        .saturating_add(identity.conversation_id.as_ref().map_or(0, String::len))
        .saturating_add(identity.mrope_positions.len().saturating_mul(4))
        .saturating_add(std::mem::size_of::<PrefixIdentity>())
}

#[derive(Clone, Debug)]
struct Node {
    parent: Option<usize>,
    identity: PrefixIdentity,
    tokens: Zeroizing<Vec<u32>>,
    depth: usize,
    key: [u8; 32],
    children: HashMap<[u8; 32], Vec<usize>>,
    checkpoints: BTreeMap<usize, Vec<Checkpoint>>,
    active_refs: usize,
    cache_refs: usize,
    pin_refs: usize,
    immutable: bool,
    last_used: u64,
}

impl Node {
    fn checkpoint_count(&self) -> usize {
        self.checkpoints.values().map(Vec::len).sum()
    }
}

#[derive(Debug)]
pub struct RadixTree {
    nodes: Vec<Option<Node>>,
    free_ids: Vec<usize>,
    roots: HashMap<[u8; 32], Vec<usize>>,
    root_checkpoints: HashMap<[u8; 32], BTreeMap<usize, Vec<Checkpoint>>>,
    root_checkpoint_index: HashMap<u64, ([u8; 32], usize)>,
    scope_nodes: HashMap<ScopeKey, HashSet<usize>>,
    scope_root_keys: HashMap<ScopeKey, HashSet<[u8; 32]>>,
    max_nodes: usize,
    node_count: usize,
    max_checkpoints: usize,
    max_checkpoint_bytes: usize,
    checkpoint_count: usize,
    checkpoint_bytes: usize,
    next_generation: u64,
    clock: u64,
}

impl RadixTree {
    pub fn new(max_nodes: usize) -> Self {
        Self::with_limits(
            max_nodes,
            max_nodes.saturating_mul(2),
            max_nodes.saturating_mul(4096),
        )
    }

    pub fn with_limits(
        max_nodes: usize,
        max_checkpoints: usize,
        max_checkpoint_bytes: usize,
    ) -> Self {
        Self {
            nodes: Vec::new(),
            free_ids: Vec::new(),
            roots: HashMap::new(),
            root_checkpoints: HashMap::new(),
            root_checkpoint_index: HashMap::new(),
            scope_nodes: HashMap::new(),
            scope_root_keys: HashMap::new(),
            max_nodes,
            node_count: 0,
            max_checkpoints,
            max_checkpoint_bytes,
            checkpoint_count: 0,
            checkpoint_bytes: 0,
            next_generation: 1,
            clock: 0,
        }
    }

    pub fn node_count(&self) -> usize {
        self.node_count
    }

    pub fn checkpoint_count(&self) -> usize {
        self.checkpoint_count
    }

    pub fn checkpoint_bytes(&self) -> usize {
        self.checkpoint_bytes
    }

    pub fn archive_bytes(&self) -> usize {
        self.nodes
            .iter()
            .filter_map(Option::as_ref)
            .map(|node| {
                identity_byte_len(&node.identity)
                    .saturating_add(node.tokens.len().saturating_mul(4))
            })
            .sum::<usize>()
            .saturating_add(self.checkpoint_bytes)
    }

    pub fn node(&self, node_id: usize) -> Option<RadixNodeSnapshot> {
        self.nodes
            .get(node_id)?
            .as_ref()
            .map(|node| RadixNodeSnapshot {
                node_id,
                token_count: node.depth,
                active_refs: node.active_refs,
                cache_refs: node.cache_refs,
                pin_refs: node.pin_refs,
                immutable: node.immutable,
                checkpoint_count: node.checkpoint_count(),
                last_used: node.last_used,
            })
    }

    pub fn insert(
        &mut self,
        identity: &PrefixIdentity,
        tokens: &[u32],
        checkpoint: Option<CheckpointReason>,
    ) -> Result<RadixInsert> {
        validate_identity(identity)?;
        ensure!(!tokens.is_empty(), "cannot insert an empty prefix");
        let base_hash = identity_digest(identity);
        let full_len = tokens.len() / RADIX_PAGE_TOKENS * RADIX_PAGE_TOKENS;
        let full_pages = full_len / RADIX_PAGE_TOKENS;
        let existing = self.existing_path(identity, base_hash, tokens, full_pages);
        let missing = full_pages - existing.len();
        let duplicate = checkpoint.and_then(|_| {
            self.find_duplicate_checkpoint(identity, base_hash, tokens, full_len, &existing)
        });
        if checkpoint.is_some() && duplicate.is_none() {
            let incoming_bytes = identity_byte_len(identity)
                .saturating_add(tokens[full_len..].len().saturating_mul(4))
                .saturating_add(std::mem::size_of::<u64>());
            ensure!(
                self.checkpoint_count < self.max_checkpoints,
                "radix checkpoint count capacity exceeded"
            );
            ensure!(
                incoming_bytes <= self.max_checkpoint_bytes
                    && self.checkpoint_bytes <= self.max_checkpoint_bytes - incoming_bytes,
                "radix checkpoint byte capacity exceeded"
            );
        }
        ensure!(
            missing <= self.max_nodes,
            "radix node capacity exceeded: {missing} > {}",
            self.max_nodes
        );
        if self.node_count + missing > self.max_nodes {
            let needed = (self.node_count + missing).saturating_sub(self.max_nodes);
            let protected: HashSet<usize> = existing.iter().copied().collect();
            self.evict_lru_nodes(needed, &protected);
            if self.node_count + missing > self.max_nodes {
                let remaining = (self.node_count + missing).saturating_sub(self.max_nodes);
                self.evict_lru_checkpoints(remaining, &protected);
            }
        }
        ensure!(
            self.node_count + missing <= self.max_nodes,
            "radix node capacity exceeded: {} + {missing} > {}",
            self.node_count,
            self.max_nodes
        );
        self.clock = self.clock.saturating_add(1);
        let mut path = Vec::with_capacity(full_pages);
        let mut inserted_node_ids = Vec::with_capacity(missing);
        let mut parent = None;
        let mut rolling = base_hash;
        let mut reused_nodes = 0;
        for page_index in 0..full_pages {
            let start = page_index * RADIX_PAGE_TOKENS;
            let end = start + RADIX_PAGE_TOKENS;
            let page = &tokens[start..end];
            rolling = chain_page_key(&rolling, end, page);
            let existing_child = self.find_child(parent, &rolling, identity, page, end);
            let node_id = if let Some(node_id) = existing_child {
                reused_nodes += 1;
                if let Some(node) = self.nodes[node_id].as_mut() {
                    node.last_used = self.clock;
                }
                node_id
            } else {
                let node_id = self.allocate_node(parent, identity, page, end, rolling);
                inserted_node_ids.push(node_id);
                node_id
            };
            path.push(node_id);
            parent = Some(node_id);
        }

        let checkpoint_id = if let Some(reason) = checkpoint {
            if let Some(existing) = duplicate {
                self.touch_checkpoint(existing);
                Some(existing)
            } else {
                Some(self.insert_checkpoint(identity, base_hash, tokens, full_len, reason, &path)?)
            }
        } else {
            None
        };

        Ok(RadixInsert {
            inserted_nodes: missing,
            reused_nodes,
            matched_tokens: checkpoint.map_or(full_len, |_| tokens.len()),
            checkpoint: checkpoint_id,
            checkpoint_created: checkpoint.is_some() && duplicate.is_none(),
            node_ids: path,
            inserted_node_ids,
        })
    }

    pub fn rollback_insert(&mut self, inserted: &RadixInsert) -> Result<()> {
        if inserted.checkpoint_created
            && let Some(checkpoint) = inserted.checkpoint
        {
            self.remove_checkpoint(checkpoint, &inserted.node_ids)?;
        }
        for node_id in inserted.inserted_node_ids.iter().rev() {
            let remove = {
                let node = self
                    .nodes
                    .get(*node_id)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| anyhow!("unknown radix rollback node {node_id}"))?;
                node.children.values().all(Vec::is_empty)
                    && node.active_refs == 0
                    && node.cache_refs == 0
                    && node.pin_refs == 0
                    && node.checkpoint_count() == 0
            };
            ensure!(remove, "radix rollback node {node_id} is still owned");
            let node = self.nodes[*node_id].take().expect("rollback node exists");
            self.unregister_node(&node.identity.scope, *node_id);
            self.node_count -= 1;
            self.free_ids.push(*node_id);
            self.remove_child(node.parent, &node.key, *node_id);
        }
        Ok(())
    }

    fn remove_checkpoint(&mut self, checkpoint: CheckpointId, path: &[usize]) -> Result<()> {
        let mut removed_bytes = None;
        if let Some(node_id) = checkpoint.node_id {
            let node = self
                .nodes
                .get_mut(node_id)
                .and_then(Option::as_mut)
                .ok_or_else(|| anyhow!("unknown radix checkpoint owner"))?;
            let entries = node
                .checkpoints
                .get_mut(&checkpoint.token_count)
                .ok_or_else(|| anyhow!("unknown radix checkpoint position"))?;
            let index = entries
                .iter()
                .position(|candidate| {
                    candidate.generation == checkpoint.generation
                        && candidate.reason == checkpoint.reason
                })
                .ok_or_else(|| anyhow!("unknown radix checkpoint generation"))?;
            let removed = entries.remove(index);
            removed_bytes = Some(removed.byte_len());
            if entries.is_empty() {
                node.checkpoints.remove(&checkpoint.token_count);
            }
        } else if let Some((base_hash, token_count)) =
            self.root_checkpoint_index.remove(&checkpoint.generation)
        {
            let mut removed_scope = None;
            let mut bucket_empty = false;
            if let Some(by_len) = self.root_checkpoints.get_mut(&base_hash) {
                if let Some(entries) = by_len.get_mut(&token_count) {
                    if let Some(index) = entries.iter().position(|candidate| {
                        candidate.token_count == checkpoint.token_count
                            && candidate.generation == checkpoint.generation
                            && candidate.reason == checkpoint.reason
                    }) {
                        let removed = entries.remove(index);
                        removed_bytes = Some(removed.byte_len());
                        removed_scope = Some(removed.identity.scope);
                    }
                    if entries.is_empty() {
                        by_len.remove(&token_count);
                    }
                }
                bucket_empty = by_len.is_empty();
            }
            if bucket_empty {
                self.root_checkpoints.remove(&base_hash);
            }
            if let Some(scope) = removed_scope {
                self.cleanup_empty_root_scope(&scope, &base_hash);
            }
        }
        let bytes = removed_bytes.ok_or_else(|| anyhow!("radix checkpoint was not created"))?;
        self.checkpoint_count = self.checkpoint_count.saturating_sub(1);
        self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(bytes);
        for node_id in path {
            if let Some(node) = self.nodes.get_mut(*node_id).and_then(Option::as_mut) {
                node.cache_refs = node.cache_refs.saturating_sub(1);
                node.immutable = node.cache_refs > 0 || node.checkpoint_count() > 0;
            }
        }
        Ok(())
    }

    pub fn lookup(
        &mut self,
        identity: &PrefixIdentity,
        tokens: &[u32],
        policy: LookupPolicy,
    ) -> Result<RadixMatch> {
        validate_identity(identity)?;
        let base_hash = identity_digest(identity);
        let full_pages = tokens.len() / RADIX_PAGE_TOKENS;
        let mut parent = None;
        let mut rolling = base_hash;
        let mut node_ids = Vec::new();
        let mut deepest_node = 0;
        let mut best_checkpoint = self.match_root_checkpoint(base_hash, identity, tokens);
        let mut best_count = best_checkpoint.map_or(0, |checkpoint| checkpoint.token_count);

        for page_index in 0..full_pages {
            let start = page_index * RADIX_PAGE_TOKENS;
            let end = start + RADIX_PAGE_TOKENS;
            let page = &tokens[start..end];
            rolling = chain_page_key(&rolling, end, page);
            let Some(node_id) = self.find_child(parent, &rolling, identity, page, end) else {
                break;
            };
            node_ids.push(node_id);
            deepest_node = end;
            let node = self.nodes[node_id].as_ref().expect("child node exists");
            for (&token_count, checkpoints) in &node.checkpoints {
                if token_count <= best_count || token_count > tokens.len() {
                    continue;
                }
                if let Some(checkpoint) =
                    matching_checkpoint(checkpoints, identity, tokens, end, Some(node_id))
                {
                    best_count = token_count;
                    best_checkpoint = Some(checkpoint);
                }
            }
            parent = Some(node_id);
        }

        let matched_tokens = if let Some(checkpoint) = best_checkpoint {
            if checkpoint.token_count < deepest_node {
                node_ids.truncate(checkpoint.token_count / RADIX_PAGE_TOKENS);
            }
            checkpoint.token_count
        } else {
            deepest_node
        };
        self.clock = self.clock.saturating_add(1);
        if let Some(checkpoint) = best_checkpoint {
            self.touch_checkpoint(checkpoint);
        }
        let pin_acquired = policy.allow_prefix_pin
            && !policy.read_only
            && !policy.final_turn
            && !node_ids.is_empty();
        for node_id in &node_ids {
            let node = self.nodes[*node_id].as_mut().expect("matched node exists");
            node.active_refs = node.active_refs.saturating_add(1);
            node.last_used = self.clock;
            if pin_acquired {
                node.pin_refs = node.pin_refs.saturating_add(1);
            }
        }
        Ok(RadixMatch {
            matched_tokens,
            node_ids,
            checkpoint: best_checkpoint,
            pin_acquired,
        })
    }

    pub fn release(&mut self, matched: &RadixMatch) {
        for node_id in &matched.node_ids {
            if let Some(node) = self.nodes.get_mut(*node_id).and_then(Option::as_mut) {
                node.active_refs = node.active_refs.saturating_sub(1);
                if matched.pin_acquired {
                    node.pin_refs = node.pin_refs.saturating_sub(1);
                }
            }
        }
    }

    pub fn evict_leaf(&mut self, node_id: usize) -> Result<bool> {
        let Some(node) = self.nodes.get(node_id).and_then(Option::as_ref) else {
            bail!("unknown radix node {node_id}");
        };
        if !Self::evictable(node) {
            return Ok(false);
        }
        let mut current = Some(node_id);
        while let Some(id) = current {
            let Some(node) = self.nodes.get(id).and_then(Option::as_ref) else {
                break;
            };
            if !Self::evictable(node) {
                break;
            }
            let parent = node.parent;
            let key = node.key;
            let removed = self.nodes[id].take().expect("node checked above");
            self.unregister_node(&removed.identity.scope, id);
            self.node_count -= 1;
            self.free_ids.push(id);
            self.remove_child(parent, &key, id);
            current = parent;
        }
        Ok(true)
    }

    fn evict_lru_nodes(&mut self, mut needed: usize, protected: &HashSet<usize>) {
        while needed > 0 {
            let candidate = self
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(id, node)| {
                    if protected.contains(&id) {
                        return None;
                    }
                    let node = node.as_ref()?;
                    Self::evictable(node).then_some((node.last_used, id))
                })
                .min();
            let Some((_, leaf_id)) = candidate else {
                break;
            };
            let before = self.node_count;
            if self.evict_leaf(leaf_id).unwrap_or(false) {
                let evicted = before.saturating_sub(self.node_count);
                needed = needed.saturating_sub(evicted.max(1));
            } else {
                break;
            }
        }
    }

    fn node_path(&self, owner: usize) -> Vec<usize> {
        let mut path = Vec::new();
        let mut current = Some(owner);
        while let Some(id) = current {
            path.push(id);
            current = self
                .nodes
                .get(id)
                .and_then(Option::as_ref)
                .and_then(|n| n.parent);
        }
        path.reverse();
        path
    }

    fn path_unpinned(&self, path: &[usize], protected: &HashSet<usize>) -> bool {
        path.iter().all(|id| {
            !protected.contains(id)
                && self
                    .nodes
                    .get(*id)
                    .and_then(Option::as_ref)
                    .is_some_and(|node| node.active_refs == 0 && node.pin_refs == 0)
        })
    }

    fn touch_checkpoint(&mut self, checkpoint: CheckpointId) {
        let clock = self.clock;
        if let Some(node_id) = checkpoint.node_id {
            if let Some(entries) = self
                .nodes
                .get_mut(node_id)
                .and_then(Option::as_mut)
                .and_then(|node| node.checkpoints.get_mut(&checkpoint.token_count))
                && let Some(entry) = entries
                    .iter_mut()
                    .find(|candidate| candidate.generation == checkpoint.generation)
            {
                entry.last_used = clock;
            }
        } else if let Some((base_hash, token_count)) = self
            .root_checkpoint_index
            .get(&checkpoint.generation)
            .copied()
            && let Some(entries) = self
                .root_checkpoints
                .get_mut(&base_hash)
                .and_then(|by_len| by_len.get_mut(&token_count))
            && let Some(entry) = entries
                .iter_mut()
                .find(|candidate| candidate.generation == checkpoint.generation)
        {
            entry.last_used = clock;
        }
    }

    fn evict_lru_checkpoints(&mut self, mut needed: usize, protected: &HashSet<usize>) {
        while needed > 0 {
            let mut best: Option<(u64, CheckpointId, Vec<usize>)> = None;
            for (owner_id, maybe_node) in self.nodes.iter().enumerate() {
                let Some(node) = maybe_node.as_ref() else {
                    continue;
                };
                if node.checkpoints.is_empty() {
                    continue;
                }
                let path = self.node_path(owner_id);
                if !self.path_unpinned(&path, protected) {
                    continue;
                }
                for (&token_count, entries) in &node.checkpoints {
                    for entry in entries {
                        let cid = CheckpointId {
                            node_id: Some(owner_id),
                            token_count,
                            generation: entry.generation,
                            reason: entry.reason,
                        };
                        if best.as_ref().is_none_or(|(used, prev, _)| {
                            (entry.last_used, entry.generation) < (*used, prev.generation)
                        }) {
                            best = Some((entry.last_used, cid, path.clone()));
                        }
                    }
                }
            }
            let Some((_, cid, path)) = best else {
                break;
            };
            if self.remove_checkpoint(cid, &path).is_err() {
                break;
            }
            let before = self.node_count;
            self.evict_lru_nodes(needed, protected);
            let evicted = before.saturating_sub(self.node_count);
            needed = needed.saturating_sub(evicted);
        }
    }

    pub fn delete_scope(&mut self, scope: &CacheScope) -> usize {
        self.delete_scope_key(&Zeroizing::new(scope.scope_key()))
    }

    fn delete_scope_key(&mut self, scope_key: &ScopeKey) -> usize {
        let removed = self
            .scope_nodes
            .remove_entry(scope_key)
            .map(|(mut key, nodes)| {
                key.zeroize();
                nodes
            })
            .unwrap_or_default();
        let mut parent_removals = Vec::new();
        for &id in &removed {
            let Some(node) = self.nodes[id].take() else {
                continue;
            };
            let mut node_cp_count = 0usize;
            let mut node_cp_bytes = 0usize;
            for entries in node.checkpoints.values() {
                node_cp_count = node_cp_count.saturating_add(entries.len());
                for checkpoint in entries {
                    node_cp_bytes = node_cp_bytes.saturating_add(checkpoint.byte_len());
                }
            }
            self.checkpoint_count = self.checkpoint_count.saturating_sub(node_cp_count);
            self.checkpoint_bytes = self.checkpoint_bytes.saturating_sub(node_cp_bytes);
            self.node_count = self.node_count.saturating_sub(1);
            self.free_ids.push(id);
            match node.parent {
                None => self.remove_child(None, &node.key, id),
                Some(parent) if !removed.contains(&parent) => {
                    parent_removals.push((parent, node.key, id));
                }
                Some(_) => {}
            }
        }
        for (parent, key, id) in parent_removals {
            self.remove_child(Some(parent), &key, id);
        }
        if let Some((mut key, root_keys)) = self.scope_root_keys.remove_entry(scope_key) {
            key.zeroize();
            for root_hash in root_keys {
                let mut remove_bucket = false;
                if let Some(by_len) = self.root_checkpoints.get_mut(&root_hash) {
                    let mut empty_lens = Vec::new();
                    for (&len, entries) in by_len.iter_mut() {
                        let mut kept = Vec::with_capacity(entries.len());
                        for checkpoint in entries.drain(..) {
                            if *Zeroizing::new(checkpoint.identity.scope.scope_key()) == *scope_key
                            {
                                self.checkpoint_count = self.checkpoint_count.saturating_sub(1);
                                self.checkpoint_bytes =
                                    self.checkpoint_bytes.saturating_sub(checkpoint.byte_len());
                                self.root_checkpoint_index.remove(&checkpoint.generation);
                            } else {
                                kept.push(checkpoint);
                            }
                        }
                        *entries = kept;
                        if entries.is_empty() {
                            empty_lens.push(len);
                        }
                    }
                    for len in empty_lens {
                        by_len.remove(&len);
                    }
                    remove_bucket = by_len.is_empty();
                }
                if remove_bucket {
                    self.root_checkpoints.remove(&root_hash);
                }
            }
        }
        removed.len()
    }

    fn register_node(&mut self, scope: &CacheScope, node_id: usize) {
        let scope_key = scope.scope_key();
        self.scope_nodes
            .entry(scope_key)
            .or_default()
            .insert(node_id);
    }

    fn unregister_node(&mut self, scope: &CacheScope, node_id: usize) {
        let scope_key = scope.scope_key();
        let empty = if let Some(nodes) = self.scope_nodes.get_mut(&scope_key) {
            nodes.remove(&node_id);
            nodes.is_empty()
        } else {
            false
        };
        if empty {
            self.scope_nodes.remove(&scope_key);
        }
    }

    fn register_root_checkpoint(&mut self, scope: &CacheScope, base_hash: [u8; 32]) {
        let scope_key = scope.scope_key();
        self.scope_root_keys
            .entry(scope_key)
            .or_default()
            .insert(base_hash);
    }

    fn cleanup_empty_root_scope(&mut self, scope: &CacheScope, base_hash: &[u8; 32]) {
        let scope_key = scope.scope_key();
        let still_has_in_bucket = self.root_checkpoints.get(base_hash).is_some_and(|by_len| {
            by_len
                .values()
                .flatten()
                .any(|checkpoint| checkpoint.identity.scope.scope_key() == scope_key)
        });
        if still_has_in_bucket {
            return;
        }
        let empty = if let Some(keys) = self.scope_root_keys.get_mut(&scope_key) {
            keys.remove(base_hash);
            keys.is_empty()
        } else {
            false
        };
        if empty {
            self.scope_root_keys.remove(&scope_key);
        }
    }

    fn evictable(node: &Node) -> bool {
        node.children.values().all(Vec::is_empty)
            && node.active_refs == 0
            && node.cache_refs == 0
            && node.pin_refs == 0
            && !node.immutable
            && node.checkpoint_count() == 0
    }

    fn remove_child(&mut self, parent: Option<usize>, key: &[u8; 32], node_id: usize) {
        let children = match parent {
            Some(parent) => self.nodes[parent]
                .as_mut()
                .and_then(|node| node.children.get_mut(key)),
            None => self.roots.get_mut(key),
        };
        if let Some(children) = children {
            children.retain(|id| *id != node_id);
            let empty = children.is_empty();
            if empty {
                match parent {
                    Some(parent) => {
                        if let Some(node) = self.nodes[parent].as_mut() {
                            node.children.remove(key);
                        }
                    }
                    None => {
                        self.roots.remove(key);
                    }
                }
            }
        }
    }

    fn validate_node_capacity(&self, additional: usize) -> Result<()> {
        ensure!(
            self.node_count + additional <= self.max_nodes,
            "radix node capacity exceeded"
        );
        Ok(())
    }

    fn existing_path(
        &self,
        identity: &PrefixIdentity,
        base_hash: [u8; 32],
        tokens: &[u32],
        full_pages: usize,
    ) -> Vec<usize> {
        let mut path = Vec::with_capacity(full_pages);
        let mut parent = None;
        let mut rolling = base_hash;
        for page_index in 0..full_pages {
            let start = page_index * RADIX_PAGE_TOKENS;
            let end = start + RADIX_PAGE_TOKENS;
            let page = &tokens[start..end];
            rolling = chain_page_key(&rolling, end, page);
            let Some(node_id) = self.find_child(parent, &rolling, identity, page, end) else {
                break;
            };
            path.push(node_id);
            parent = Some(node_id);
        }
        path
    }

    fn find_child(
        &self,
        parent: Option<usize>,
        key: &[u8; 32],
        identity: &PrefixIdentity,
        tokens: &[u32],
        depth: usize,
    ) -> Option<usize> {
        let candidates = match parent {
            Some(parent) => self.nodes[parent].as_ref()?.children.get(key)?,
            None => self.roots.get(key)?,
        };
        candidates.iter().copied().find(|id| {
            self.nodes[*id].as_ref().is_some_and(|node| {
                node.identity == *identity
                    && node.depth == depth
                    && node.tokens.as_slice() == tokens
            })
        })
    }

    fn allocate_node(
        &mut self,
        parent: Option<usize>,
        identity: &PrefixIdentity,
        tokens: &[u32],
        depth: usize,
        key: [u8; 32],
    ) -> usize {
        self.validate_node_capacity(1)
            .expect("insertion capacity was preflighted");
        let id = self.free_ids.pop().unwrap_or(self.nodes.len());
        let node = Node {
            parent,
            identity: identity.clone(),
            tokens: Zeroizing::new(tokens.to_vec()),
            depth,
            key,
            children: HashMap::new(),
            checkpoints: BTreeMap::new(),
            active_refs: 0,
            cache_refs: 0,
            pin_refs: 0,
            immutable: false,
            last_used: self.clock,
        };
        if id == self.nodes.len() {
            self.nodes.push(Some(node));
        } else {
            self.nodes[id] = Some(node);
        }
        self.node_count += 1;
        self.register_node(&identity.scope, id);
        match parent {
            Some(parent) => self.nodes[parent]
                .as_mut()
                .expect("parent exists")
                .children
                .entry(key)
                .or_default()
                .push(id),
            None => self.roots.entry(key).or_default().push(id),
        }
        id
    }

    fn find_duplicate_checkpoint(
        &self,
        identity: &PrefixIdentity,
        base_hash: [u8; 32],
        tokens: &[u32],
        full_len: usize,
        path: &[usize],
    ) -> Option<CheckpointId> {
        let tail = &tokens[full_len..];
        if full_len == 0 {
            return self
                .root_checkpoints
                .get(&base_hash)?
                .get(&tokens.len())?
                .iter()
                .find_map(|checkpoint| {
                    (checkpoint.identity == *identity
                        && checkpoint.token_count == tokens.len()
                        && checkpoint.tail_tokens.as_slice() == tail)
                        .then_some(CheckpointId {
                            node_id: None,
                            token_count: tokens.len(),
                            generation: checkpoint.generation,
                            reason: checkpoint.reason,
                        })
                });
        }
        let owner = *path.last()?;
        let node = self.nodes[owner].as_ref()?;
        node.checkpoints
            .get(&tokens.len())?
            .iter()
            .find_map(|checkpoint| {
                (checkpoint.identity == *identity && checkpoint.tail_tokens.as_slice() == tail)
                    .then_some(CheckpointId {
                        node_id: Some(owner),
                        token_count: tokens.len(),
                        generation: checkpoint.generation,
                        reason: checkpoint.reason,
                    })
            })
    }

    fn insert_checkpoint(
        &mut self,
        identity: &PrefixIdentity,
        base_hash: [u8; 32],
        tokens: &[u32],
        full_len: usize,
        reason: CheckpointReason,
        path: &[usize],
    ) -> Result<CheckpointId> {
        let generation = self.next_generation;
        self.next_generation = self
            .next_generation
            .checked_add(1)
            .ok_or_else(|| anyhow!("radix checkpoint generation overflow"))?;
        let checkpoint = Checkpoint {
            identity: identity.clone(),
            token_count: tokens.len(),
            tail_tokens: Zeroizing::new(tokens[full_len..].to_vec()),
            reason,
            generation,
            last_used: self.clock,
        };
        let checkpoint_bytes = checkpoint.byte_len();
        let owner = path.last().copied();
        if let Some(owner) = owner {
            self.nodes[owner]
                .as_mut()
                .expect("owner exists")
                .checkpoints
                .entry(tokens.len())
                .or_default()
                .push(checkpoint);
            for node_id in path {
                let node = self.nodes[*node_id].as_mut().expect("path node exists");
                node.cache_refs = node.cache_refs.saturating_add(1);
                node.immutable = true;
            }
        } else {
            self.register_root_checkpoint(&identity.scope, base_hash);
            self.root_checkpoint_index
                .insert(generation, (base_hash, tokens.len()));
            self.root_checkpoints
                .entry(base_hash)
                .or_default()
                .entry(tokens.len())
                .or_default()
                .push(checkpoint);
        }
        self.checkpoint_count += 1;
        self.checkpoint_bytes += checkpoint_bytes;
        Ok(CheckpointId {
            node_id: owner,
            token_count: tokens.len(),
            generation,
            reason,
        })
    }

    fn match_root_checkpoint(
        &self,
        base_hash: [u8; 32],
        identity: &PrefixIdentity,
        tokens: &[u32],
    ) -> Option<CheckpointId> {
        let by_len = self.root_checkpoints.get(&base_hash)?;
        let limit = tokens.len().min(RADIX_PAGE_TOKENS - 1);
        for (&count, checkpoints) in by_len.range(..=limit).rev() {
            if let Some(best) = checkpoints
                .iter()
                .filter(|checkpoint| {
                    checkpoint.identity == *identity
                        && checkpoint.token_count == count
                        && checkpoint.tail_tokens.as_slice() == &tokens[..count]
                })
                .max_by_key(|checkpoint| checkpoint.generation)
            {
                return Some(CheckpointId {
                    node_id: None,
                    token_count: count,
                    generation: best.generation,
                    reason: best.reason,
                });
            }
        }
        None
    }
}

fn matching_checkpoint(
    checkpoints: &[Checkpoint],
    identity: &PrefixIdentity,
    tokens: &[u32],
    depth: usize,
    owner: Option<usize>,
) -> Option<CheckpointId> {
    checkpoints
        .iter()
        .filter(|checkpoint| {
            let count = checkpoint.token_count;
            checkpoint.identity == *identity
                && count >= depth
                && count <= tokens.len()
                && count - depth < RADIX_PAGE_TOKENS
                && checkpoint.tail_tokens.as_slice() == &tokens[depth..count]
        })
        .map(|checkpoint| CheckpointId {
            node_id: owner,
            token_count: checkpoint.token_count,
            generation: checkpoint.generation,
            reason: checkpoint.reason,
        })
        .max_by_key(|checkpoint| checkpoint.generation)
}

fn validate_identity(identity: &PrefixIdentity) -> Result<()> {
    ensure!(
        identity.geometry.page_tokens == RADIX_PAGE_TOKENS,
        "radix pages must contain exactly 64 tokens"
    );
    ensure!(!identity.scope.tenant.is_empty(), "tenant cannot be empty");
    ensure!(!identity.scope.run_id.is_empty(), "run id cannot be empty");
    Ok(())
}

fn hash_str(hasher: &mut Sha256, value: &str) {
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value.as_bytes());
}

fn identity_digest(identity: &PrefixIdentity) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"perence-h200-prefix-identity-v3");
    hash_str(&mut hasher, &identity.scope.tenant);
    hash_str(&mut hasher, &identity.scope.run_id);
    if let Some(scope_conv) = &identity.scope.conversation_id {
        hasher.update([1]);
        hash_str(&mut hasher, scope_conv);
    } else {
        hasher.update([0]);
    }
    hasher.update(
        identity
            .conversation_id
            .as_ref()
            .map_or(0, String::len)
            .to_le_bytes(),
    );
    if let Some(conversation_id) = &identity.conversation_id {
        hash_str(&mut hasher, conversation_id);
    }
    hasher.update(identity.scope.deletion_generation.to_le_bytes());
    hasher.update(identity.weights_fingerprint);
    hasher.update(identity.geometry.main_layers.to_le_bytes());
    hasher.update(identity.geometry.indexer_layers.to_le_bytes());
    hasher.update(identity.geometry.mtp_layers.to_le_bytes());
    hasher.update(identity.geometry.gdp_layers.to_le_bytes());
    hasher.update(identity.geometry.page_tokens.to_le_bytes());
    hasher.update(identity.geometry.hidden_size.to_le_bytes());
    hasher.update(identity.geometry.indexer_dim.to_le_bytes());
    hash_str(&mut hasher, identity.precision.as_str());
    hash_str(&mut hasher, identity.parallel_mode.as_str());
    hasher.update([match identity.kv_dtype {
        KvDtype::Fp8E4M3 => 0,
        KvDtype::Bf16 => 1,
    }]);
    hash_str(&mut hasher, identity.draft_kv_precision.as_str());
    hasher.update(identity.image_digest);
    hasher.update(identity.mrope_positions.len().to_le_bytes());
    for position in &identity.mrope_positions {
        hasher.update(position.to_le_bytes());
    }
    hasher.finalize().into()
}

fn chain_page_key(parent_hash: &[u8; 32], depth: usize, tokens: &[u32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(parent_hash);
    hasher.update(depth.to_le_bytes());
    hasher.update(tokens.len().to_le_bytes());
    for token in tokens {
        hasher.update(token.to_le_bytes());
    }
    hasher.finalize().into()
}
