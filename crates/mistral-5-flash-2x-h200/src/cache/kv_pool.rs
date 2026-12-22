use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use zeroize::{Zeroize, Zeroizing};

use crate::contracts::{DcpPartial, KvPageHandle, PageId};
use crate::model_config::{DraftKvPrecision, ParallelMode};
use crate::mxfp4::KvDtype;

use super::radix::{CacheScope, RADIX_PAGE_TOKENS};

pub const FP8_MAIN_ATTENTION_ROW_BYTES: usize = 528;
pub const BF16_MAIN_ATTENTION_ROW_BYTES: usize = 1_024;
pub const FP8_INDEXER_ROW_BYTES: usize = 132;
pub const FP8_DRAFT_ATTENTION_ROW_BYTES: usize = 528;
pub const BF16_DRAFT_ATTENTION_ROW_BYTES: usize = 1_024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvGeometry {
    pub page_tokens: usize,
    pub main_layers: usize,
    pub indexer_layers: usize,
    pub mtp_layers: usize,
}

impl Default for KvGeometry {
    fn default() -> Self {
        Self {
            page_tokens: 64,
            main_layers: 12,
            indexer_layers: 12,
            mtp_layers: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowKind {
    MainAttention,
    DraftAttention,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageAccess {
    pub allow_prefix_pin: bool,
    pub read_only: bool,
    pub final_turn: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvAccounting {
    pub per_rank_physical_bytes: [u64; 2],
    pub aggregate_physical_bytes: u64,
    pub deduplicated_logical_bytes: u64,
    pub token_bytes: u64,
    pub checkpoint_bytes: u64,
    pub reserve_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundaryCopyPlan {
    pub source: KvPageHandle,
    pub copy_rank_tokens: [usize; 2],
    pub copy_bytes: [usize; 2],
    pub shared_full_page: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvPageSnapshot {
    pub page_id: PageId,
    pub scope: CacheScope,
    pub generation: u64,
    pub token_start: u64,
    pub token_count: usize,
    pub full: bool,
    pub active_refs: usize,
    pub cache_refs: usize,
    pub pin_refs: usize,
    pub shared_rows: usize,
    pub rank_pages: [usize; 2],
    pub rank_tokens: [usize; 2],
    pub physical_checkpoint_bytes: [usize; 2],
    pub immutable: bool,
    pub quarantined: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScrubReport {
    pub pages: usize,
    pub rows: usize,
    pub bytes: usize,
}

#[derive(Debug)]
struct PhysicalPage {
    bytes: Arc<Zeroizing<Vec<u8>>>,
    physical_checkpoint: Arc<Zeroizing<Vec<u8>>>,
    tokens: usize,
    dma_issued: u64,
    dma_completed: u64,
    dma_outstanding: BTreeSet<u64>,
}

#[derive(Debug)]
struct LogicalPage {
    scope: CacheScope,
    token_start: u64,
    tokens: Zeroizing<Vec<u32>>,
    full: bool,
    generation: u64,
    active_refs: usize,
    cache_refs: usize,
    pin_refs: usize,
    shared_rows: Vec<bool>,
    immutable: bool,
    quarantined: bool,
    ranks: [PhysicalPage; 2],
}

#[derive(Debug)]
pub struct KvPool {
    max_logical_pages: usize,
    mode: ParallelMode,
    kv_dtype: KvDtype,
    draft_precision: DraftKvPrecision,
    geometry: KvGeometry,
    pages: Vec<Option<LogicalPage>>,
    free_ids: Vec<usize>,
    logical_count: usize,
    next_generation: u64,
    next_dma_tickets: [u64; 2],
}

impl KvPool {
    pub fn new(max_logical_pages: usize, mode: ParallelMode) -> Self {
        Self::with_config(
            max_logical_pages,
            mode,
            KvDtype::Fp8E4M3,
            DraftKvPrecision::Fp8,
            KvGeometry::default(),
        )
        .expect("canonical KV geometry is valid")
    }

    pub fn with_config(
        max_logical_pages: usize,
        mode: ParallelMode,
        kv_dtype: KvDtype,
        draft_precision: DraftKvPrecision,
        geometry: KvGeometry,
    ) -> Result<Self> {
        ensure!(geometry.page_tokens > 0, "page size must be nonzero");
        ensure!(
            mode != ParallelMode::Dcp2 || geometry.page_tokens == RADIX_PAGE_TOKENS,
            "DCP pages must contain 64 global tokens and 32 local rows"
        );
        ensure!(geometry.main_layers > 0, "main layer count must be nonzero");
        ensure!(
            geometry.indexer_layers > 0,
            "indexer layer count must be nonzero"
        );
        Ok(Self {
            max_logical_pages,
            mode,
            kv_dtype,
            draft_precision,
            geometry,
            pages: Vec::new(),
            free_ids: Vec::new(),
            logical_count: 0,
            next_generation: 1,
            next_dma_tickets: [0; 2],
        })
    }

    pub fn projected_accounting(&self, token_count: usize) -> Result<KvAccounting> {
        let page_count = token_count.div_ceil(self.geometry.page_tokens);
        ensure!(
            page_count <= self.max_logical_pages,
            "logical KV page capacity exceeded"
        );
        let mut accounting = KvAccounting {
            token_bytes: (token_count * std::mem::size_of::<u32>()) as u64,
            ..KvAccounting::default()
        };
        let stride = self.token_stride();
        for page_index in 0..page_count {
            let start = page_index * self.geometry.page_tokens;
            let tokens = (token_count - start).min(self.geometry.page_tokens);
            for (rank, total) in accounting.per_rank_physical_bytes.iter_mut().enumerate() {
                *total += (self.rank_tokens(tokens, rank) * stride) as u64;
            }
        }
        accounting.aggregate_physical_bytes = accounting.per_rank_physical_bytes[0]
            + accounting.per_rank_physical_bytes[1]
            + accounting.token_bytes;
        let replicated_bytes = match self.mode {
            ParallelMode::Tp2 => accounting.per_rank_physical_bytes[0],
            ParallelMode::Dcp2 => {
                accounting.per_rank_physical_bytes[0] + accounting.per_rank_physical_bytes[1]
            }
        };
        accounting.deduplicated_logical_bytes = replicated_bytes + accounting.token_bytes;
        let free_pages = self.max_logical_pages.saturating_sub(page_count);
        let full_page_bytes = (0..2)
            .map(|rank| self.rank_tokens(self.geometry.page_tokens, rank) * stride)
            .sum::<usize>()
            + self.geometry.page_tokens * std::mem::size_of::<u32>();
        accounting.reserve_bytes = (free_pages * full_page_bytes) as u64;
        Ok(accounting)
    }

    pub fn accounting(&self) -> KvAccounting {
        let mut accounting = KvAccounting::default();
        let mut seen_bytes = [HashSet::new(), HashSet::new()];
        let mut seen_cp = [HashSet::new(), HashSet::new()];
        for page in self.pages.iter().filter_map(Option::as_ref) {
            let token_bytes = (page.tokens.len() * std::mem::size_of::<u32>()) as u64;
            accounting.token_bytes += token_bytes;
            let mut rank_new = [0u64; 2];
            for rank in 0..2 {
                let bytes_ptr = Arc::as_ptr(&page.ranks[rank].bytes) as usize;
                let bytes = if seen_bytes[rank].insert(bytes_ptr) {
                    page.ranks[rank].bytes.len() as u64
                } else {
                    0
                };
                let cp_ptr = Arc::as_ptr(&page.ranks[rank].physical_checkpoint) as usize;
                let checkpoint = if seen_cp[rank].insert(cp_ptr) {
                    page.ranks[rank].physical_checkpoint.len() as u64
                } else {
                    0
                };
                rank_new[rank] = bytes + checkpoint;
                accounting.per_rank_physical_bytes[rank] += bytes + checkpoint;
                accounting.aggregate_physical_bytes += bytes + checkpoint;
                accounting.checkpoint_bytes += checkpoint;
            }
            accounting.aggregate_physical_bytes += token_bytes;
            let payload_bytes = match self.mode {
                ParallelMode::Tp2 => rank_new[0],
                ParallelMode::Dcp2 => rank_new[0] + rank_new[1],
            };
            accounting.deduplicated_logical_bytes += payload_bytes + token_bytes;
        }
        let free_pages = self.max_logical_pages.saturating_sub(self.logical_count);
        let full_page_bytes = (0..2)
            .map(|rank| self.rank_tokens(self.geometry.page_tokens, rank) * self.token_stride())
            .sum::<usize>()
            + self.geometry.page_tokens * std::mem::size_of::<u32>();
        accounting.reserve_bytes = (free_pages * full_page_bytes) as u64;
        accounting
    }

    pub fn row_size(&self, kind: RowKind) -> usize {
        match kind {
            RowKind::MainAttention => match self.kv_dtype {
                KvDtype::Fp8E4M3 => FP8_MAIN_ATTENTION_ROW_BYTES,
                KvDtype::Bf16 => BF16_MAIN_ATTENTION_ROW_BYTES,
            },
            RowKind::DraftAttention => match self.draft_precision {
                DraftKvPrecision::Fp8 => FP8_DRAFT_ATTENTION_ROW_BYTES,
                DraftKvPrecision::Bf16 => BF16_DRAFT_ATTENTION_ROW_BYTES,
            },
        }
    }

    pub fn allocate_page(
        &mut self,
        scope: &CacheScope,
        token_start: u64,
        tokens: &[u32],
        full: bool,
    ) -> Result<KvPageHandle> {
        ensure!(!tokens.is_empty(), "cannot allocate an empty KV page");
        ensure!(
            tokens.len() <= self.geometry.page_tokens,
            "KV page exceeds configured geometry"
        );
        ensure!(
            full == (tokens.len() == self.geometry.page_tokens),
            "full-page flag does not match token count"
        );
        ensure!(
            token_start.is_multiple_of(self.geometry.page_tokens as u64),
            "KV pages must be aligned"
        );
        ensure!(
            self.logical_count < self.max_logical_pages,
            "logical KV page capacity exceeded"
        );
        let generation = self.next_generation;
        self.next_generation = self
            .next_generation
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("KV page generation overflow"))?;
        let stride = self.token_stride();
        let ranks = std::array::from_fn(|rank| {
            let rank_tokens = self.rank_tokens(tokens.len(), rank);
            PhysicalPage {
                bytes: Arc::new(Zeroizing::new(vec![0; rank_tokens * stride])),
                physical_checkpoint: Arc::new(Zeroizing::new(Vec::new())),
                tokens: rank_tokens,
                dma_issued: 0,
                dma_completed: 0,
                dma_outstanding: BTreeSet::new(),
            }
        });
        let id = self.free_ids.pop().unwrap_or(self.pages.len());
        let page = LogicalPage {
            scope: scope.clone(),
            token_start,
            tokens: Zeroizing::new(tokens.to_vec()),
            full,
            generation,
            active_refs: 0,
            cache_refs: 0,
            pin_refs: 0,
            shared_rows: vec![false; self.geometry.page_tokens],
            immutable: false,
            quarantined: false,
            ranks,
        };
        if id == self.pages.len() {
            self.pages.push(Some(page));
        } else {
            self.pages[id] = Some(page);
        }
        self.logical_count += 1;
        Ok(KvPageHandle {
            page_id: PageId(id as u64),
            rank: 0,
            generation,
        })
    }

    pub fn page(&self, page_id: PageId) -> Option<KvPageSnapshot> {
        let page = self.pages.get(page_id.0 as usize)?.as_ref()?;
        Some(KvPageSnapshot {
            page_id,
            scope: page.scope.clone(),
            generation: page.generation,
            token_start: page.token_start,
            token_count: page.tokens.len(),
            full: page.full,
            active_refs: page.active_refs,
            cache_refs: page.cache_refs,
            pin_refs: page.pin_refs,
            shared_rows: page.shared_rows.iter().filter(|shared| **shared).count(),
            rank_pages: [0, 1].map(|rank| usize::from(!page.ranks[rank].bytes.is_empty())),
            rank_tokens: [0, 1].map(|rank| page.ranks[rank].tokens),
            physical_checkpoint_bytes: [0, 1]
                .map(|rank| page.ranks[rank].physical_checkpoint.len()),
            immutable: page.immutable,
            quarantined: page.quarantined,
        })
    }

    pub fn attach(
        &mut self,
        page: KvPageHandle,
        rank: u32,
        access: PageAccess,
    ) -> Result<KvPageHandle> {
        ensure!(rank < 2, "invalid rank {rank}");
        let logical = self.logical_mut(page)?;
        logical.active_refs = logical.active_refs.saturating_add(1);
        let shareable = logical.full && logical.shared_rows.iter().all(|shared| *shared);
        if access.allow_prefix_pin && !access.read_only && !access.final_turn && shareable {
            logical.pin_refs = logical.pin_refs.saturating_add(1);
        }
        Ok(KvPageHandle { rank, ..page })
    }

    pub fn release(&mut self, page: KvPageHandle, pin_acquired: bool) -> Result<()> {
        let logical = self.logical_mut(page)?;
        logical.active_refs = logical.active_refs.saturating_sub(1);
        if pin_acquired {
            logical.pin_refs = logical.pin_refs.saturating_sub(1);
        }
        Ok(())
    }

    pub fn share_full_page(&mut self, page: KvPageHandle, immutable: bool) -> Result<()> {
        let logical = self.logical_mut(page)?;
        ensure!(logical.full, "only full pages can be shared");
        logical.shared_rows.fill(true);
        logical.cache_refs = logical.cache_refs.saturating_add(1);
        logical.immutable |= immutable;
        Ok(())
    }

    pub fn seal_page(&mut self, page: KvPageHandle, immutable: bool) -> Result<()> {
        let logical = self.logical_mut(page)?;
        logical.cache_refs = logical.cache_refs.saturating_add(1);
        logical.immutable |= immutable;
        Ok(())
    }

    pub fn boundary_copy_plan(&self, page: KvPageHandle) -> Result<BoundaryCopyPlan> {
        let logical = self.logical(page)?;
        ensure!(!logical.quarantined, "quarantined KV page cannot be copied");
        let shared_full_page = logical.full && (logical.immutable || logical.cache_refs > 0);
        if shared_full_page {
            Ok(BoundaryCopyPlan {
                source: page,
                copy_rank_tokens: [0, 0],
                copy_bytes: [0, 0],
                shared_full_page: true,
            })
        } else {
            Ok(BoundaryCopyPlan {
                source: page,
                copy_rank_tokens: [logical.ranks[0].tokens, logical.ranks[1].tokens],
                copy_bytes: [logical.ranks[0].bytes.len(), logical.ranks[1].bytes.len()],
                shared_full_page: false,
            })
        }
    }

    pub fn privatize_page(&mut self, page: KvPageHandle) -> Result<KvPageHandle> {
        ensure!(
            self.logical_count < self.max_logical_pages,
            "logical KV page capacity exceeded"
        );
        let plan = self.boundary_copy_plan(page)?;
        let generation = self.next_generation;
        let next_generation = self
            .next_generation
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("KV page generation overflow"))?;
        let cloned = {
            let logical = self.logical(page)?;
            LogicalPage {
                scope: logical.scope.clone(),
                token_start: logical.token_start,
                tokens: Zeroizing::new(logical.tokens.to_vec()),
                full: logical.full,
                generation,
                active_refs: 0,
                cache_refs: 0,
                pin_refs: 0,
                shared_rows: vec![false; logical.shared_rows.len()],
                immutable: false,
                quarantined: false,
                ranks: std::array::from_fn(|rank| {
                    let bytes = if plan.shared_full_page {
                        Arc::clone(&logical.ranks[rank].bytes)
                    } else {
                        Arc::new(Zeroizing::new(logical.ranks[rank].bytes.to_vec()))
                    };
                    let physical_checkpoint = if plan.shared_full_page {
                        Arc::clone(&logical.ranks[rank].physical_checkpoint)
                    } else {
                        Arc::new(Zeroizing::new(
                            logical.ranks[rank].physical_checkpoint.to_vec(),
                        ))
                    };
                    PhysicalPage {
                        bytes,
                        physical_checkpoint,
                        tokens: logical.ranks[rank].tokens,
                        dma_issued: 0,
                        dma_completed: 0,
                        dma_outstanding: BTreeSet::new(),
                    }
                }),
            }
        };
        self.next_generation = next_generation;
        let id = self.free_ids.pop().unwrap_or(self.pages.len());
        if id == self.pages.len() {
            self.pages.push(Some(cloned));
        } else {
            self.pages[id] = Some(cloned);
        }
        self.logical_count += 1;
        Ok(KvPageHandle {
            page_id: PageId(id as u64),
            rank: page.rank,
            generation,
        })
    }

    pub fn write_physical_checkpoint(&mut self, page: KvPageHandle, bytes: &[u8]) -> Result<()> {
        let logical = self.logical_mut(page)?;
        ensure!(
            !logical.immutable,
            "immutable KV checkpoint cannot be replaced"
        );
        logical.ranks[page.rank as usize].physical_checkpoint =
            Arc::new(Zeroizing::new(bytes.to_vec()));
        Ok(())
    }

    pub fn read_physical_checkpoint(&self, page: KvPageHandle) -> Result<&[u8]> {
        let logical = self.logical(page)?;
        Ok(&logical.ranks[page.rank as usize].physical_checkpoint)
    }

    pub fn scrub_private_rows(&mut self, page: KvPageHandle) -> Result<ScrubReport> {
        ensure!(
            !self.logical(page)?.immutable,
            "immutable KV page cannot be scrubbed"
        );
        self.scrub_rows(page, true)
    }

    pub fn begin_dma(&mut self, page: KvPageHandle) -> Result<u64> {
        self.validate_handle(page)?;
        let rank = page.rank as usize;
        let ticket = self.next_dma_tickets[rank]
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("DMA ticket overflow"))?;
        let logical = self.logical_mut(page)?;
        let physical = &mut logical.ranks[rank];
        physical.dma_issued = physical
            .dma_issued
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("DMA issue count overflow"))?;
        ensure!(
            physical.dma_outstanding.insert(ticket),
            "duplicate DMA ticket"
        );
        self.next_dma_tickets[rank] = ticket;
        Ok(ticket)
    }

    pub fn complete_dma(&mut self, page: KvPageHandle, ticket: u64) -> Result<()> {
        let logical = self.logical_mut(page)?;
        let physical = &mut logical.ranks[page.rank as usize];
        ensure!(
            physical.dma_outstanding.remove(&ticket),
            "stale or duplicate DMA ticket {ticket}"
        );
        physical.dma_completed = physical
            .dma_completed
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("DMA completion count overflow"))?;
        Ok(())
    }

    pub fn quarantine_page(&mut self, page: KvPageHandle) -> Result<()> {
        let logical = self.logical_mut(page)?;
        logical.quarantined = true;
        logical.immutable = true;
        Ok(())
    }

    pub fn rollback_page(&mut self, page: KvPageHandle) -> Result<bool> {
        let id = page.page_id.0 as usize;
        {
            let logical = self.logical(page)?;
            ensure!(
                logical.active_refs == 0
                    && logical.pin_refs == 0
                    && logical.ranks.iter().all(|rank| {
                        rank.dma_issued == rank.dma_completed && rank.dma_outstanding.is_empty()
                    }),
                "KV rollback page has outstanding owners or DMA"
            );
        }
        let Some(mut logical) = self.pages[id].take() else {
            return Ok(false);
        };
        logical.tokens.zeroize();
        for rank in &mut logical.ranks {
            scrub_arc_buffer(&mut rank.bytes);
            scrub_arc_buffer(&mut rank.physical_checkpoint);
        }
        self.logical_count -= 1;
        self.free_ids.push(id);
        Ok(true)
    }

    pub fn scrub_private_scope(&mut self, scope: &CacheScope) -> Result<ScrubReport> {
        let handles: Vec<KvPageHandle> = self
            .pages
            .iter()
            .enumerate()
            .filter_map(|(id, page)| {
                page.as_ref().and_then(|page| {
                    (page.scope.same_run(scope) && !page.immutable && page.cache_refs == 0)
                        .then_some(KvPageHandle {
                            page_id: PageId(id as u64),
                            rank: 0,
                            generation: page.generation,
                        })
                })
            })
            .collect();
        let mut report = ScrubReport::default();
        for handle in handles {
            for rank in 0..2 {
                let scrubbed = self.scrub_private_rows(KvPageHandle {
                    rank: rank as u32,
                    ..handle
                })?;
                report.rows = report.rows.saturating_add(scrubbed.rows);
                report.bytes = report.bytes.saturating_add(scrubbed.bytes);
            }
            report.pages = report.pages.saturating_add(1);
        }
        Ok(report)
    }

    pub fn purge_scope(&mut self, scope: &CacheScope) -> Result<ScrubReport> {
        let handles: Vec<KvPageHandle> = self
            .pages
            .iter()
            .enumerate()
            .filter_map(|(id, page)| {
                page.as_ref().and_then(|page| {
                    page.scope.same_run(scope).then_some(KvPageHandle {
                        page_id: PageId(id as u64),
                        rank: 0,
                        generation: page.generation,
                    })
                })
            })
            .collect();
        let mut report = ScrubReport::default();
        let mut failures = Vec::new();
        for handle in handles {
            let blocked = {
                let logical = self.logical(handle)?;
                logical.quarantined
                    || logical.ranks.iter().any(|rank| {
                        rank.dma_issued != rank.dma_completed || !rank.dma_outstanding.is_empty()
                    })
            };
            if blocked {
                self.quarantine_page(handle)?;
                failures.push(format!(
                    "KV page {} is quarantined or has outstanding DMA",
                    handle.page_id.0
                ));
                continue;
            }
            let mut failed = false;
            for rank in 0..2 {
                let rank_handle = KvPageHandle {
                    rank: rank as u32,
                    ..handle
                };
                match self.scrub_rows(rank_handle, false) {
                    Ok(scrubbed) => {
                        report.rows += scrubbed.rows;
                        report.bytes += scrubbed.bytes;
                    }
                    Err(error) => {
                        self.quarantine_page(handle)?;
                        failures.push(format!("{error:#}"));
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                continue;
            }
            let id = handle.page_id.0 as usize;
            let Some(mut logical) = self.pages[id].take() else {
                failures.push(format!("unknown KV page {}", handle.page_id.0));
                continue;
            };
            logical.tokens.zeroize();
            for rank in &mut logical.ranks {
                scrub_arc_buffer(&mut rank.bytes);
                scrub_arc_buffer(&mut rank.physical_checkpoint);
            }
            self.logical_count -= 1;
            self.free_ids.push(id);
            report.pages += 1;
        }
        if !failures.is_empty() {
            bail!(failures.join("; "));
        }
        Ok(report)
    }

    fn scrub_rows(&mut self, page: KvPageHandle, private_only: bool) -> Result<ScrubReport> {
        let rank = page.rank as usize;
        let stride = self.token_stride();
        let rows_per_token =
            self.geometry.main_layers + self.geometry.indexer_layers + self.geometry.mtp_layers * 2;
        let mode = self.mode;
        let logical = self.logical_mut(page)?;
        scrub_arc_buffer(&mut logical.ranks[rank].physical_checkpoint);
        logical.ranks[rank].physical_checkpoint = Arc::new(Zeroizing::new(Vec::new()));
        let token_count = logical.tokens.len();
        let rank_tokens = logical.ranks[rank].tokens;
        let no_shared_rows = !private_only
            || logical
                .shared_rows
                .iter()
                .take(token_count)
                .all(|shared| !*shared);
        let mut report = ScrubReport::default();
        if no_shared_rows {
            let byte_len = logical.ranks[rank].bytes.len();
            let scrubbed_bytes = if let Some(buffer) = Arc::get_mut(&mut logical.ranks[rank].bytes)
            {
                buffer.as_mut_slice().zeroize();
                byte_len
            } else {
                logical.ranks[rank].bytes = Arc::new(Zeroizing::new(vec![0; byte_len]));
                0
            };
            let scrubbed_tokens = match mode {
                ParallelMode::Tp2 => rank_tokens.min(token_count),
                ParallelMode::Dcp2 => rank_tokens,
            };
            report.rows = scrubbed_tokens.saturating_mul(rows_per_token);
            report.bytes = scrubbed_bytes;
            report.pages = usize::from(report.rows > 0);
            return Ok(report);
        }
        let mut unshared_tokens = Vec::new();
        for local_token in 0..rank_tokens {
            let token_index = match mode {
                ParallelMode::Tp2 => local_token,
                ParallelMode::Dcp2 => local_token * 2 + rank,
            };
            if token_index >= token_count {
                break;
            }
            if !logical.shared_rows[token_index] {
                unshared_tokens.push(local_token);
            }
        }
        if !unshared_tokens.is_empty() {
            let buffer = Arc::make_mut(&mut logical.ranks[rank].bytes);
            for local_token in unshared_tokens {
                let start = local_token.saturating_mul(stride);
                let end = start.saturating_add(stride).min(buffer.len());
                if start < end {
                    buffer[start..end].zeroize();
                    report.rows = report.rows.saturating_add(rows_per_token);
                    report.bytes = report.bytes.saturating_add(end - start);
                }
            }
        }
        report.pages = usize::from(report.rows > 0);
        Ok(report)
    }

    fn token_stride(&self) -> usize {
        self.geometry.main_layers * self.row_size(RowKind::MainAttention)
            + self.geometry.indexer_layers * FP8_INDEXER_ROW_BYTES
            + self.geometry.mtp_layers
                * (self.row_size(RowKind::DraftAttention) + FP8_INDEXER_ROW_BYTES)
    }

    fn rank_tokens(&self, tokens: usize, rank: usize) -> usize {
        match self.mode {
            ParallelMode::Tp2 => tokens,
            ParallelMode::Dcp2 => tokens
                .checked_sub(rank)
                .map_or(0, |remaining| remaining.div_ceil(2)),
        }
    }

    fn logical(&self, handle: KvPageHandle) -> Result<&LogicalPage> {
        ensure!(handle.rank < 2, "invalid rank {}", handle.rank);
        let page = self
            .pages
            .get(handle.page_id.0 as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| anyhow::anyhow!("unknown KV page {}", handle.page_id.0))?;
        ensure!(
            page.generation == handle.generation,
            "stale KV page generation"
        );
        Ok(page)
    }

    fn logical_mut(&mut self, handle: KvPageHandle) -> Result<&mut LogicalPage> {
        ensure!(handle.rank < 2, "invalid rank {}", handle.rank);
        let page = self
            .pages
            .get_mut(handle.page_id.0 as usize)
            .and_then(Option::as_mut)
            .ok_or_else(|| anyhow::anyhow!("unknown KV page {}", handle.page_id.0))?;
        ensure!(
            page.generation == handle.generation,
            "stale KV page generation"
        );
        Ok(page)
    }

    fn validate_handle(&self, handle: KvPageHandle) -> Result<()> {
        self.logical(handle).map(|_| ())
    }
}

fn scrub_arc_buffer(slot: &mut Arc<Zeroizing<Vec<u8>>>) {
    if let Some(buffer) = Arc::get_mut(slot) {
        buffer.as_mut_slice().zeroize();
    }
}

pub fn combine_dcp_partials(partials: &[DcpPartial], topk: usize) -> Result<DcpPartial> {
    ensure!(partials.len() == 2, "DCP=2 requires two partials");
    ensure!(topk > 0, "top-k must be nonzero");
    let mut ranks = [false; 2];
    for partial in partials {
        ensure!(partial.rank < 2, "invalid DCP rank");
        ensure!(!ranks[partial.rank as usize], "duplicate DCP rank");
        ranks[partial.rank as usize] = true;
        ensure!(
            partial.topk_indices.len() == partial.topk_scores.len(),
            "DCP top-k index/score length mismatch"
        );
        ensure!(
            partial.log_sum_exp.is_finite()
                && partial.topk_scores.iter().all(|score| score.is_finite()),
            "non-finite DCP partial"
        );
    }
    let max_lse = partials
        .iter()
        .map(|partial| partial.log_sum_exp)
        .fold(f32::NEG_INFINITY, f32::max);
    let global_lse = max_lse
        + partials
            .iter()
            .map(|partial| (partial.log_sum_exp - max_lse).exp())
            .sum::<f32>()
            .ln();
    let mut candidates = BTreeMap::<u32, f32>::new();
    for partial in partials {
        for (index, score) in partial.topk_indices.iter().zip(partial.topk_scores.iter()) {
            let adjusted = score + partial.log_sum_exp - global_lse;
            candidates
                .entry(*index)
                .and_modify(|current| {
                    if adjusted > *current {
                        *current = adjusted;
                    }
                })
                .or_insert(adjusted);
        }
    }
    let mut candidates: Vec<(u32, f32)> = candidates.into_iter().collect();
    candidates.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    candidates.truncate(topk);
    Ok(DcpPartial {
        rank: 0,
        topk_indices: candidates.iter().map(|candidate| candidate.0).collect(),
        topk_scores: candidates.iter().map(|candidate| candidate.1).collect(),
        log_sum_exp: global_lse,
    })
}
