use std::collections::BTreeMap;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail, ensure};
use mistral_5_flash_2x_h200::contracts::{
    BootTimingReport, CacheTier, DcpPartial, DeviceInfo, ForwardBackend, GdpSlotHandle,
    KvPageHandle, ParallelMode, RunIdentity, TokenEvent, VisionPlacement,
};
use mistral_5_flash_2x_h200::engine::{
    CachePort, CacheStats, Engine, EngineConfig, EngineEvent, LoaderPort, PrefixLookup,
    SharedEngine, cache_tier_name, parse_cache_tier,
};
use mistral_5_flash_2x_h200::host_runtime::{
    WorkerPlan, pin_current_thread_mask, read_vm_hwm_bytes,
};
use mistral_5_flash_2x_h200::model_config::{
    DraftKvPrecision, MODEL_ID, PrecisionProfile, TensorGroup, VOCAB,
};
use mistral_5_flash_2x_h200::mxfp4::KvDtype;
use mistral_5_flash_2x_h200::preflight::{
    HostPreflightConfig, HostPreflightReport, preflight_host,
};
use mistral_5_flash_2x_h200::server::{AuthConfig, Server, ServerConfig};
use mistral_5_flash_2x_h200::telemetry::{
    DEFAULT_SHM_PATH, ShmTelemetryWriter, TelemetrySnapshot, pair_power_watts, run_publisher,
    sample_gpu_telemetry,
};
use mistral_5_flash_2x_h200::tokenizer::Tokenizer;

#[cfg(feature = "cuda")]
use mistral_5_flash_2x_h200::cache::{
    DEFAULT_PERSISTING_CAP_BYTES, L2ArenaPlanner, L2PinClass, L2PinRequest, UnifiedCache,
    UnifiedCacheConfig,
};
#[cfg(feature = "cuda")]
use mistral_5_flash_2x_h200::flash422b_ffi::{Flash422bRuntimeConfig, flash422b_gdp_state_bytes};
#[cfg(feature = "cuda")]
use mistral_5_flash_2x_h200::host_runtime::CudaSchedMode;
#[cfg(feature = "cuda")]
use mistral_5_flash_2x_h200::loader::DmaSink;
#[cfg(feature = "cuda")]
use mistral_5_flash_2x_h200::model_config::{HIDDEN, MAX_POS, PAGE_TOKENS, VramBudget};
#[cfg(feature = "cuda")]
use mistral_5_flash_2x_h200::preflight::{
    CudaDeviceQuery, HostCapacity, min_l2_limits, preflight_ranks,
};
#[cfg(feature = "cuda")]
use mistral_5_flash_2x_h200::ranked_backend::Flash422bRankedBackend;
#[cfg(feature = "gds")]
use mistral_5_flash_2x_h200::runtime_glue::CuFileGdsReader;
#[cfg(feature = "cuda")]
use mistral_5_flash_2x_h200::runtime_glue::{
    BootImages, BootLoaderConfig, BootLoaderPort, CacheGlueConfig, CudaDmaSink, CudaHostRegistrar,
    CudaKeeperActivation, DirectMappedSink, UnifiedCachePort,
};

const DEFAULT_HOT_SLOTS: usize = 128;

#[derive(Clone)]
struct Cli {
    model_dir: Option<PathBuf>,
    mode: ParallelMode,
    precision: PrecisionProfile,
    kv_dtype: KvDtype,
    draft_kv_precision: DraftKvPrecision,
    verify_payload: bool,
    cache_tier: CacheTier,
    vision: VisionPlacement,
    mtp_max_depth: u8,
    hot_slots: usize,
    max_virtual_slots: usize,
    host_ram_gb: Option<f64>,
    ssd_cache_dir: Option<PathBuf>,
    host: String,
    port: u16,
    api_key: Option<String>,
    allow_unauthenticated_dev: bool,
    weight_keeper_sock: Option<PathBuf>,
    bench_boot: bool,
    plan_replicas: bool,
    dry_run: bool,
    cpu_pinning: bool,
    shared_prefix_cache: bool,
    telemetry_shm: Option<PathBuf>,
}

impl std::fmt::Debug for Cli {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Cli")
            .field("model_dir", &self.model_dir)
            .field("mode", &self.mode)
            .field("precision", &self.precision)
            .field("kv_dtype", &self.kv_dtype)
            .field("draft_kv_precision", &self.draft_kv_precision)
            .field("verify_payload", &self.verify_payload)
            .field("cache_tier", &self.cache_tier)
            .field("vision", &self.vision)
            .field("mtp_max_depth", &self.mtp_max_depth)
            .field("hot_slots", &self.hot_slots)
            .field("max_virtual_slots", &self.max_virtual_slots)
            .field("host_ram_gb", &self.host_ram_gb)
            .field("ssd_cache_dir", &self.ssd_cache_dir)
            .field("host", &self.host)
            .field("port", &self.port)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("allow_unauthenticated_dev", &self.allow_unauthenticated_dev)
            .field("weight_keeper_sock", &self.weight_keeper_sock)
            .field("bench_boot", &self.bench_boot)
            .field("plan_replicas", &self.plan_replicas)
            .field("dry_run", &self.dry_run)
            .field("cpu_pinning", &self.cpu_pinning)
            .field("shared_prefix_cache", &self.shared_prefix_cache)
            .field("telemetry_shm", &self.telemetry_shm)
            .finish()
    }
}

impl Default for Cli {
    fn default() -> Self {
        Self {
            model_dir: None,
            mode: ParallelMode::Tp2,
            precision: PrecisionProfile::TierB,
            kv_dtype: KvDtype::Fp8E4M3,
            draft_kv_precision: DraftKvPrecision::Fp8,
            verify_payload: false,
            cache_tier: CacheTier::Standard,
            vision: VisionPlacement::Resident,
            mtp_max_depth: mistral_5_flash_2x_h200::mtp_controller::MtpController::depth_from_env(
                3,
            ),
            hot_slots: DEFAULT_HOT_SLOTS,
            max_virtual_slots: 256,
            host_ram_gb: None,
            ssd_cache_dir: None,
            host: "127.0.0.1".into(),
            port: 8_000,
            api_key: None,
            allow_unauthenticated_dev: false,
            weight_keeper_sock: None,
            bench_boot: false,
            plan_replicas: false,
            dry_run: false,
            cpu_pinning: cfg!(target_os = "linux"),
            shared_prefix_cache: matches!(
                std::env::var("FLASH422B_SHARED_PREFIX_CACHE")
                    .ok()
                    .as_deref(),
                Some("1" | "true" | "TRUE" | "yes" | "on")
            ),
            telemetry_shm: cfg!(target_os = "linux").then(|| PathBuf::from(DEFAULT_SHM_PATH)),
        }
    }
}

impl Cli {
    fn parse() -> Result<Option<Self>> {
        Self::parse_from(std::env::args().skip(1))
    }

    fn parse_from<I, S>(args: I) -> Result<Option<Self>>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut cli = Self::default();
        let mut args = args.into_iter().map(Into::into);
        while let Some(argument) = args.next() {
            let mut value = |name: &str| {
                args.next()
                    .ok_or_else(|| anyhow::anyhow!("missing value for {name}"))
            };
            match argument.as_str() {
                "--model-dir" => cli.model_dir = Some(PathBuf::from(value(&argument)?)),
                "--mode" => cli.mode = ParallelMode::from_str(&value(&argument)?)?,
                "--precision" | "--profile" => {
                    cli.precision = PrecisionProfile::from_str(&value(&argument)?)?;
                }
                "--kv-precision" => cli.kv_dtype = value(&argument)?.parse()?,
                "--draft-kv-precision" => {
                    cli.draft_kv_precision = DraftKvPrecision::from_str(&value(&argument)?)?;
                }
                "--cache-tier" => cli.cache_tier = parse_cache_tier(&value(&argument)?)?,
                "--vision" => {
                    cli.vision = match value(&argument)?.as_str() {
                        "resident" => VisionPlacement::Resident,
                        "offload" => VisionPlacement::OffloadHost,
                        other => bail!("unknown vision placement: {other}"),
                    }
                }
                "--mtp-max-depth" => cli.mtp_max_depth = value(&argument)?.parse()?,
                "--hot-slots" => cli.hot_slots = value(&argument)?.parse()?,
                "--max-virtual-slots" => cli.max_virtual_slots = value(&argument)?.parse()?,
                "--host-ram-gb" => cli.host_ram_gb = Some(value(&argument)?.parse()?),
                "--ssd-cache-dir" => cli.ssd_cache_dir = Some(PathBuf::from(value(&argument)?)),
                "--host" => cli.host = value(&argument)?,
                "--port" => cli.port = value(&argument)?.parse()?,
                "--api-key" => cli.api_key = Some(value(&argument)?),
                "--allow-unauthenticated-dev" => cli.allow_unauthenticated_dev = true,
                "--weight-keeper-sock" => {
                    cli.weight_keeper_sock = Some(PathBuf::from(value(&argument)?));
                }
                "--telemetry-shm" => cli.telemetry_shm = Some(PathBuf::from(value(&argument)?)),
                "--no-telemetry" => cli.telemetry_shm = None,
                "--bench-boot" => cli.bench_boot = true,
                "--plan-replicas" => cli.plan_replicas = true,
                "--verify-payload" => cli.verify_payload = true,
                "--no-verify-payload" => cli.verify_payload = false,
                "--shared-prefix-cache" => cli.shared_prefix_cache = true,
                "--no-shared-prefix-cache" => cli.shared_prefix_cache = false,
                "--dry-run" => cli.dry_run = true,
                "--no-cpu-pinning" => cli.cpu_pinning = false,
                "--help" | "-h" => {
                    print_usage();
                    return Ok(None);
                }
                _ => bail!("unknown argument: {argument}"),
            }
        }
        ensure!(cli.mtp_max_depth <= 5, "--mtp-max-depth must be in 0..=5");
        ensure!(cli.hot_slots > 0, "--hot-slots must be positive");
        ensure!(
            cli.max_virtual_slots > 0,
            "--max-virtual-slots must be positive"
        );
        ensure!(
            cli.max_virtual_slots <= u32::MAX as usize,
            "--max-virtual-slots exceeds u32"
        );
        if let Some(host_ram_gb) = cli.host_ram_gb {
            ensure!(
                host_ram_gb.is_finite() && host_ram_gb > 0.0,
                "--host-ram-gb must be finite and positive"
            );
        }
        ensure!(
            !(cli.dry_run && cli.plan_replicas),
            "--plan-replicas requires visible H200 devices"
        );
        if !cli.dry_run {
            ensure!(cli.model_dir.is_some(), "--model-dir is required");
        }
        Ok(Some(cli))
    }
}

#[derive(Default, Clone, Copy)]
struct DryRunSlot {
    position: u32,
    input: u32,
    predicted: u32,
    logits_pending: bool,
}

#[derive(Default)]
struct DryRunBackend {
    slots: BTreeMap<(u32, u32, u64), DryRunSlot>,
}

impl DryRunBackend {
    fn event(token_id: u32) -> TokenEvent {
        let text = char::from_u32(65 + token_id % 26)
            .unwrap_or('A')
            .to_string();
        TokenEvent::Token {
            token_id,
            text,
            logprob: Some(0.0),
        }
    }
}

impl ForwardBackend for DryRunBackend {
    fn prefill_chunk(
        &mut self,
        slot: GdpSlotHandle,
        _pages: &[KvPageHandle],
        tokens: &[u32],
    ) -> Result<()> {
        let state = self
            .slots
            .entry((slot.slot, slot.rank, slot.generation))
            .or_default();
        for token in tokens {
            state.position = state.position.saturating_add(1);
            state.input = *token;
            state.predicted = token.wrapping_add(1).max(1);
            state.logits_pending = true;
        }
        Ok(())
    }

    fn advance_token(
        &mut self,
        slot: GdpSlotHandle,
        _page: KvPageHandle,
        token: u32,
    ) -> Result<()> {
        let state = self
            .slots
            .get_mut(&(slot.slot, slot.rank, slot.generation))
            .ok_or_else(|| anyhow::anyhow!("unknown dry-run generation"))?;
        ensure!(!state.logits_pending, "advance discarded unsampled logits");
        ensure!(
            state.position > 0,
            "advance requires an existing generation"
        );
        ensure!(state.predicted == token, "advance token was not sampled");
        state.position = state.position.saturating_add(1);
        state.input = token;
        state.predicted = token.wrapping_add(1).max(1);
        state.logits_pending = true;
        Ok(())
    }

    fn sample_current_logits(&mut self, slot: GdpSlotHandle) -> Result<TokenEvent> {
        let state = self
            .slots
            .get_mut(&(slot.slot, slot.rank, slot.generation))
            .ok_or_else(|| anyhow::anyhow!("unknown dry-run generation"))?;
        ensure!(state.logits_pending, "no unsampled logits are pending");
        ensure!(state.position > 0, "sample requires an existing generation");
        state.predicted = state.input.wrapping_add(1).max(1);
        state.logits_pending = false;
        Ok(Self::event(state.predicted))
    }

    fn sample_current_logits_with(
        &mut self,
        slot: GdpSlotHandle,
        _request: &mistral_5_flash_2x_h200::contracts::SamplingRequest,
    ) -> Result<TokenEvent> {
        self.sample_current_logits(slot)
    }

    fn sample_current_partial(&mut self, slot: GdpSlotHandle) -> Result<DcpPartial> {
        let state = self
            .slots
            .get_mut(&(slot.slot, slot.rank, slot.generation))
            .ok_or_else(|| anyhow::anyhow!("unknown dry-run generation"))?;
        ensure!(state.logits_pending, "no unsampled logits are pending");
        ensure!(state.position > 0, "sample requires an existing generation");
        state.predicted = state.input.wrapping_add(1).max(1);
        state.logits_pending = false;
        Ok(DcpPartial {
            rank: slot.rank,
            topk_indices: vec![state.predicted, state.predicted.wrapping_add(1)],
            topk_scores: vec![0.0, -1.0],
            log_sum_exp: 0.0,
        })
    }

    fn sample_current_partial_with(
        &mut self,
        slot: GdpSlotHandle,
        _request: &mistral_5_flash_2x_h200::contracts::SamplingRequest,
    ) -> Result<DcpPartial> {
        self.sample_current_partial(slot)
    }

    fn mtp_draft_and_verify(
        &mut self,
        slot: GdpSlotHandle,
        _pages: &[KvPageHandle],
        depth: u8,
    ) -> Result<Vec<TokenEvent>> {
        ensure!(depth > 0, "MTP depth must be nonzero");
        let state = self
            .slots
            .get_mut(&(slot.slot, slot.rank, slot.generation))
            .ok_or_else(|| anyhow::anyhow!("unknown dry-run generation"))?;
        ensure!(state.logits_pending, "MTP requires unsampled logits");
        ensure!(state.position > 0, "MTP requires an existing generation");
        let mut current = state.input;
        let mut events = Vec::with_capacity(usize::from(depth) + 1);
        for _ in 0..=depth {
            current = current.wrapping_add(1).max(1);
            events.push(Self::event(current));
        }
        let token_id = |index: usize| match &events[index] {
            TokenEvent::Token { token_id, .. } => *token_id,
            _ => unreachable!(),
        };
        state.position = state.position.saturating_add(u32::from(depth) + 1);
        state.input = token_id(usize::from(depth));
        state.predicted = state.input.wrapping_add(1).max(1);
        state.logits_pending = true;
        Ok(events)
    }

    fn mtp_draft_and_verify_with(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        depth: u8,
        _request: &mistral_5_flash_2x_h200::contracts::SamplingRequest,
    ) -> Result<Vec<TokenEvent>> {
        self.mtp_draft_and_verify(slot, pages, depth)
    }

    fn dcp2_combine(&mut self, partials: &[DcpPartial]) -> Result<DcpPartial> {
        ensure!(!partials.is_empty(), "DCP combine requires partials");
        let max_log = partials
            .iter()
            .map(|partial| partial.log_sum_exp)
            .fold(f32::NEG_INFINITY, f32::max);
        let log_sum_exp = max_log
            + partials
                .iter()
                .map(|partial| (partial.log_sum_exp - max_log).exp())
                .sum::<f32>()
                .ln();
        let mut tokens: BTreeMap<u32, f32> = BTreeMap::new();
        for partial in partials {
            ensure!(
                partial.topk_indices.len() == partial.topk_scores.len(),
                "DCP topk length mismatch"
            );
            for (token, score) in partial.topk_indices.iter().zip(partial.topk_scores.iter()) {
                tokens
                    .entry(*token)
                    .and_modify(|current| *current = current.max(*score))
                    .or_insert(*score);
            }
        }
        let mut tokens: Vec<(u32, f32)> = tokens.into_iter().collect();
        tokens.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        Ok(DcpPartial {
            rank: 0,
            topk_indices: tokens.iter().map(|(token, _)| *token).collect(),
            topk_scores: tokens.iter().map(|(_, score)| *score).collect(),
            log_sum_exp,
        })
    }

    fn dcp2_combine_with(
        &mut self,
        _slot: GdpSlotHandle,
        partials: &[DcpPartial],
        _request: &mistral_5_flash_2x_h200::contracts::SamplingRequest,
    ) -> Result<DcpPartial> {
        self.dcp2_combine(partials)
    }

    fn scrub_slot(&mut self, slot: GdpSlotHandle) -> Result<()> {
        self.slots
            .retain(|(slot_id, _, _), _| *slot_id != slot.slot);
        Ok(())
    }

    fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            name: "H200 dry-run".into(),
            compute_capability: (9, 0),
            total_memory_bytes: 141_000_000_000,
            free_memory_bytes: 141_000_000_000,
            sm_count: 132,
            nvlink_peer: true,
            persisting_l2_max: 0,
            green_ctx_sm_granularity: 8,
            nvlink_peer_access: true,
            nvlink_multicast_capable: false,
            nvml_power_mw: None,
            jpeg_engine_count: 7,
            ..DeviceInfo::default()
        }
    }
}

struct DryRunCache {
    tickets: BTreeMap<(String, String), u64>,
    prefixes: BTreeMap<(String, String, String), Vec<u32>>,
    stats: CacheStats,
    max_virtual_slots: u32,
}

impl DryRunCache {
    fn new(max_virtual_slots: u32) -> Self {
        Self {
            tickets: BTreeMap::new(),
            prefixes: BTreeMap::new(),
            stats: CacheStats::default(),
            max_virtual_slots,
        }
    }

    fn run_key(identity: &RunIdentity) -> (String, String) {
        (
            identity.tenant.clone(),
            identity.run_id.clone().unwrap_or_default(),
        )
    }

    fn prefix_key(identity: &RunIdentity, tier: CacheTier) -> (String, String, String) {
        let (tenant, run) = Self::run_key(identity);
        (tenant, run, cache_tier_name(tier).into())
    }
}

impl CachePort for DryRunCache {
    fn deletion_ticket(&mut self, identity: &RunIdentity) -> Result<u64> {
        Ok(self
            .tickets
            .get(&Self::run_key(identity))
            .copied()
            .unwrap_or(0))
    }

    fn lookup(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
    ) -> Result<PrefixLookup> {
        self.stats.lookups += 1;
        let key = Self::prefix_key(identity, tier);
        let empty = Vec::new();
        let stored = self.prefixes.get(&key).unwrap_or(&empty);
        let matched_tokens = stored
            .iter()
            .zip(tokens)
            .take_while(|(left, right)| left == right)
            .count();
        if matched_tokens > 0 {
            self.stats.hits += 1;
        }
        let generation = self
            .tickets
            .get(&Self::run_key(identity))
            .copied()
            .unwrap_or(0)
            + 1;
        Ok(PrefixLookup {
            matched_tokens,
            pages: Vec::new(),
            slot: GdpSlotHandle {
                slot: 0,
                rank: 0,
                generation,
            },
        })
    }

    fn store(
        &mut self,
        identity: &RunIdentity,
        tier: CacheTier,
        tokens: &[u32],
        _pages: &[KvPageHandle],
        _pin: bool,
    ) -> Result<()> {
        let key = Self::prefix_key(identity, tier);
        let replace = self
            .prefixes
            .get(&key)
            .is_none_or(|stored| tokens.len() > stored.len());
        if replace {
            self.prefixes.insert(key, tokens.to_vec());
            self.stats.stores += 1;
        }
        Ok(())
    }

    fn delete_run(&mut self, tenant: &str, run_id: &str) -> Result<u64> {
        let key = (tenant.to_string(), run_id.to_string());
        let ticket = self.tickets.entry(key.clone()).or_insert(0);
        *ticket += 1;
        let ticket = *ticket;
        self.prefixes.retain(|(prefix_tenant, prefix_run, _), _| {
            prefix_tenant != &key.0 || prefix_run != &key.1
        });
        self.stats.deletions += 1;
        Ok(ticket)
    }

    fn stats(&self) -> CacheStats {
        let mut stats = self.stats.clone();
        stats.active_slots = self.prefixes.len() as u32;
        stats.hot_slots = stats.active_slots;
        stats.virtual_slots = self.max_virtual_slots;
        stats
    }
}

struct DryRunLoader;

impl LoaderPort for DryRunLoader {
    fn load_group(
        &mut self,
        _group: TensorGroup,
        _vision: VisionPlacement,
    ) -> Result<BootTimingReport> {
        let started = Instant::now();
        Ok(BootTimingReport {
            total_ready_ms: started.elapsed().as_secs_f64() * 1_000.0,
            ..BootTimingReport::default()
        })
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn cudaSetDeviceFlags(flags: u32) -> i32;
}

#[cfg(feature = "cuda")]
fn runtime_page_bytes(config: &Flash422bRuntimeConfig) -> Result<u64> {
    VramBudget::new(PrecisionProfile::Baseline, config.mode)
        .with_kv_dtype(config.kv_dtype)
        .with_draft_kv_precision(config.draft_kv_dtype)
        .bytes_per_token_at_depth(config.mtp_depth)?
        .checked_mul(u64::from(config.page_tokens))
        .filter(|&bytes| bytes != 0)
        .ok_or_else(|| anyhow::anyhow!("invalid KV page size"))
}

#[cfg(feature = "cuda")]
fn runtime_allocation_bytes(payload_byte_len: u64, config: &Flash422bRuntimeConfig) -> Result<u64> {
    const RUNTIME_AND_FREE_RESERVE: u64 = 5 << 30;
    let depth = u64::from(config.mtp_depth);
    let slots = u64::from(config.hot_slots);
    let sequences = if depth == 0 {
        1
    } else {
        slots.min(u64::from(config.mtp_max_batch_seqs))
    };
    let hidden = HIDDEN as u64 * 2;
    let scores = VOCAB as u64 * 4;
    let step = flash422b_gdp_state_bytes(config.mtp_depth)? + 7 * hidden;
    let rollback = step + hidden + 2 * scores;
    let page = runtime_page_bytes(config)?;
    let page_refs = u64::from(config.max_context).div_ceil(u64::from(config.page_tokens)) * 24;
    let resident = rollback + page_refs;
    let verify_scores = 6 * scores;
    let draft_scores = if depth == 0 {
        0
    } else {
        (sequences * depth).max(5) * scores
    };
    let cache = page
        .checked_mul(u64::from(config.max_pages))
        .ok_or_else(|| anyhow::anyhow!("KV allocation overflow"))?;
    [
        payload_byte_len,
        RUNTIME_AND_FREE_RESERVE,
        config.workspace_bytes,
        resident * slots,
        rollback * sequences,
        step * sequences * depth,
        draft_scores,
        verify_scores,
        cache,
    ]
    .into_iter()
    .try_fold(0u64, |total, bytes| total.checked_add(bytes))
    .ok_or_else(|| anyhow::anyhow!("runtime allocation requirement overflow"))
}

#[cfg(feature = "cuda")]
fn size_dynamic_budget(
    free_bytes: [u64; 2],
    rank_payloads: [u64; 2],
    vision_bytes: [u64; 2],
    cli: &Cli,
) -> Result<(u32, u32)> {
    let mut cfg = Flash422bRuntimeConfig {
        mode: cli.mode,
        kv_dtype: cli.kv_dtype,
        draft_kv_dtype: cli.draft_kv_precision,
        mtp_depth: cli.mtp_max_depth,
        max_pages: 0,
        ..Flash422bRuntimeConfig::default()
    };
    let mut available = u64::MAX;
    for rank in 0..2 {
        let remaining = free_bytes[rank]
            .checked_sub(rank_payloads[rank])
            .and_then(|b| b.checked_sub(vision_bytes[rank]))
            .ok_or_else(|| anyhow::anyhow!("insufficient HBM for model on rank {rank}"))?;
        available = available.min(remaining);
    }
    let page = runtime_page_bytes(&cfg)?;
    let full = MAX_POS as u64 / PAGE_TOKENS;
    let desired = cli
        .hot_slots
        .min(cli.max_virtual_slots)
        .min(DEFAULT_HOT_SLOTS) as u32;
    let mut fallback = None;
    for slots in (1..=desired).rev() {
        cfg.hot_slots = slots;
        let cost = runtime_allocation_bytes(0, &cfg)?;
        let pages = (available.saturating_sub(cost) / page).min(full);
        if pages == full {
            return Ok((slots, pages as u32));
        }
        if pages >= 64 && slots <= cfg.mtp_max_batch_seqs && fallback.is_none() {
            fallback = Some((slots, pages as u32));
        }
    }
    fallback.ok_or_else(|| anyhow::anyhow!("insufficient HBM for a resident slot and 64 KV pages"))
}

#[cfg(feature = "cuda")]
fn build_runtime_engine(
    cli: &Cli,
    host: &HostPreflightReport,
    workers: &WorkerPlan,
    vocab_size: usize,
    config: EngineConfig,
) -> Result<(Engine, u64, String)> {
    ensure!(
        vocab_size == VOCAB,
        "tokenizer vocabulary does not match Flash422b"
    );
    let model_dir = cli
        .model_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--model-dir is required"))?;
    let images = BootImages::discover_hot(model_dir, cli.verify_payload)?;
    images.validate_for(cli.precision, cli.mode)?;
    let sched = if workers.submit_cores.iter().all(Option::is_some) {
        CudaSchedMode::Spin
    } else {
        CudaSchedMode::BlockingSync
    };
    let status = unsafe { cudaSetDeviceFlags(sched.cu_ctx_flag()) };
    if status != 0 {
        eprintln!("CUDA scheduling mode {sched:?} unavailable, status {status}");
    }
    let vision_resident = cli.vision == VisionPlacement::Resident && images.vision.is_some();
    let vision_bytes = if vision_resident {
        images
            .vision
            .as_ref()
            .map_or(0, |img| img.manifest.payload_byte_len)
    } else {
        0
    };
    let keeper_imports = BootLoaderPort::probe_keeper_pair(
        &images,
        cli.weight_keeper_sock.as_deref(),
        None,
        Some(Arc::new(CudaKeeperActivation)),
        [0, 1],
    )?;
    if keeper_imports.is_some() {
        eprintln!(
            "weight keeper warm import active for {:?}; skipping cold weight load",
            cli.weight_keeper_sock
        );
        tracing::info!(
            socket = ?cli.weight_keeper_sock,
            "weight keeper warm import active; skipping cold weight load"
        );
    } else if let Some(socket) = cli.weight_keeper_sock.as_deref() {
        eprintln!(
            "weight keeper import fell back to cold load for {}",
            socket.display()
        );
        tracing::warn!(
            socket = %socket.display(),
            "weight keeper import fell back to cold load"
        );
    } else {
        tracing::info!("weight keeper disabled (no --weight-keeper-sock passed); using cold load");
    }
    let vision_import = if keeper_imports.is_some() && vision_resident {
        BootLoaderPort::probe_keeper_vision(
            &images,
            cli.weight_keeper_sock.as_deref(),
            None,
            Some(Arc::new(CudaKeeperActivation)),
            [0, 1],
        )?
    } else {
        None
    };
    let mut vision_bytes = [vision_bytes; 2];
    if vision_import.is_some() {
        let rank = images
            .vision
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing vision sidecar"))?
            .manifest
            .rank;
        vision_bytes[rank as usize] = 0;
        eprintln!("vision sidecar imported from the weight keeper");
    }
    let weight_payloads = if keeper_imports.is_some() {
        [0, 0]
    } else {
        [
            images.ranks[0].manifest.payload_byte_len,
            images.ranks[1].manifest.payload_byte_len,
        ]
    };
    let probe_preflight = preflight_ranks(&CudaDeviceQuery, weight_payloads)?;
    let capacity = HostCapacity::from_report(host, workers.cpus, probe_preflight.transport)?;
    let mut plan = capacity.plan(
        cli.host_ram_gb.map(|gb| (gb * 1_000_000_000.0) as u64),
        2 + usize::from(vision_resident),
        cli.shared_prefix_cache,
    )?;
    plan.configure_readers(
        &host.inventory,
        &host.filesystem_kind,
        workers.cpus,
        mistral_5_flash_2x_h200::loader::readers_from_env(),
    );
    eprintln!(
        "host_available_bytes={} transport={:?} pcie={:?} boot_readers_per_rank={} pinned_boot_bytes={} swap_bytes_per_rank={} warm_bytes={} shared_prefix_bytes={} allocated_limit_bytes={}",
        capacity.usable_bytes(),
        capacity.transport,
        capacity.pcie_links,
        plan.readers_per_rank,
        plan.pinned_boot_bytes,
        plan.swap_bytes_per_rank,
        plan.warm_bytes,
        plan.shared_prefix_bytes,
        plan.allocated_bytes()
    );
    let (hot_slots, max_pages) = size_dynamic_budget(
        [
            probe_preflight.infos[0].free_memory_bytes,
            probe_preflight.infos[1].free_memory_bytes,
        ],
        weight_payloads,
        vision_bytes,
        cli,
    )?;
    let mut configs: [Flash422bRuntimeConfig; 2] =
        std::array::from_fn(|rank| Flash422bRuntimeConfig {
            device: rank as i32,
            rank: rank as i32,
            peer: 1 - rank as i32,
            mode: cli.mode,
            kv_dtype: cli.kv_dtype,
            draft_kv_dtype: cli.draft_kv_precision,
            max_virtual_slots: cli.max_virtual_slots as u32,
            hot_slots,
            max_pages,
            max_host_swap_bytes: plan.swap_bytes_per_rank,
            mtp_depth: cli.mtp_max_depth,
            l2_limits: Some(probe_preflight.limits[rank]),
            ..Flash422bRuntimeConfig::default()
        });
    for cfg in &configs {
        cfg.validate()?;
    }
    let mut required = [
        runtime_allocation_bytes(weight_payloads[0], &configs[0])?,
        runtime_allocation_bytes(weight_payloads[1], &configs[1])?,
    ];
    if vision_resident {
        for (bytes, extra) in required.iter_mut().zip(vision_bytes) {
            *bytes = bytes
                .checked_add(extra)
                .ok_or_else(|| anyhow::anyhow!("sidecar allocation requirement overflow"))?;
        }
    }
    let preflight = preflight_ranks(&CudaDeviceQuery, required)?;
    for (rank, cfg) in configs.iter_mut().enumerate() {
        cfg.l2_limits = Some(preflight.limits[rank]);
        cfg.validate()?;
    }
    eprintln!(
        "resident_slots={hot_slots} kv_pages={max_pages} kv_tokens={}",
        u64::from(max_pages) * PAGE_TOKENS
    );
    let backend = Flash422bRankedBackend::with_submit_cores(configs, workers.submit_cores)?;
    let peer_exports = backend.export_peer_ipc()?;
    backend.open_peer_ipc(peer_exports)?;
    let requested_limits = min_l2_limits(preflight.limits);
    let actual_limits = min_l2_limits(backend.l2_limits()?);
    let planner = L2ArenaPlanner::new(requested_limits)?;
    let clamped = planner.clamp_readback(actual_limits)?;
    let pin_bytes = flash422b_gdp_state_bytes(cli.mtp_max_depth)?
        .min(clamped.limits().persisting_l2_max_bytes)
        .min(DEFAULT_PERSISTING_CAP_BYTES);
    let pin_requests = if pin_bytes > 0 {
        vec![L2PinRequest {
            class: L2PinClass::GdpRecurrentFp32,
            offset: 0,
            bytes: pin_bytes,
            stream_id: 0,
            hot: true,
        }]
    } else {
        Vec::new()
    };
    let l2_plan = clamped.plan(&pin_requests)?;
    clamped.validate_readback(actual_limits, &l2_plan)?;
    let l2_pinned_bytes: u64 = l2_plan.windows.iter().map(|window| window.bytes).sum();
    if l2_pinned_bytes > 0 {
        backend.set_l2_cap(l2_pinned_bytes)?;
    }
    let l2_owner = if l2_pinned_bytes > 0 {
        "gdp_recurrent_fp32".to_string()
    } else {
        "none".to_string()
    };
    let mut glue_config =
        CacheGlueConfig::from_manifest(&images.ranks[0].manifest, cli.max_virtual_slots as u32)?;
    glue_config.kv_dtype = cli.kv_dtype;
    glue_config.draft_kv_precision = cli.draft_kv_precision;
    let ssd_root = cli
        .ssd_cache_dir
        .clone()
        .unwrap_or_else(|| model_dir.join("ssd-cache"));
    let mut cache_config = UnifiedCacheConfig::new(ssd_root, clamped.limits());
    cache_config.max_virtual_slots = cli.max_virtual_slots as u32;
    cache_config.max_hbm_slots = hot_slots;
    cache_config.parallel_mode = cli.mode;
    cache_config.kv_dtype = cli.kv_dtype;
    cache_config.draft_kv_precision = cli.draft_kv_precision;
    cache_config.mtp_depth = cli.mtp_max_depth;
    plan.configure_cache(&mut cache_config);
    let cache = Arc::new(std::sync::Mutex::new(UnifiedCache::new(cache_config)?));
    let cache_port = UnifiedCachePort::new(cache, glue_config)
        .with_shared_prefix_limit(plan.shared_prefix_bytes as usize);
    if cli.shared_prefix_cache {
        tracing::info!("shared standard prefix cache enabled for anonymous tenant requests");
    }
    let registrar = Arc::new(CudaHostRegistrar::new());

    let mut loader_config = BootLoaderConfig {
        options: plan.boot_options(cli.verify_payload),
        readers: plan.readers_per_rank,
        gpu_numa_nodes: host.gpu_numa_nodes,
        loader_cpus: workers.loader_cpus.clone(),
        keeper_socket: cli.weight_keeper_sock.clone(),
        device_ordinals: [0, 1],
        ..BootLoaderConfig::default()
    };
    loader_config.group_binder = Some(Arc::new(backend.clone()));

    let loader = if let Some(imports) = keeper_imports {
        if let Some(vision) = vision_import {
            BootLoaderPort::from_resident_keeper(images, loader_config, registrar, imports, vision)?
        } else {
            let vision_sink: Option<Arc<dyn DmaSink>> = if vision_resident {
                let vision_img = images.vision.as_ref().expect("vision image present");
                Some(Arc::new(CudaDmaSink::new_on_device(
                    i32::try_from(vision_img.manifest.rank)?,
                    usize::try_from(vision_img.manifest.payload_byte_len)?,
                )?))
            } else {
                None
            };
            BootLoaderPort::from_keeper_imports(
                images,
                loader_config,
                registrar,
                imports,
                vision_sink,
            )?
        }
    } else {
        let mut sinks: Vec<Arc<dyn DmaSink>> = Vec::new();
        let mut direct_mapped: Vec<Option<Arc<dyn DirectMappedSink>>> = Vec::new();
        #[cfg(feature = "gds")]
        let mut gds_sinks: Vec<Arc<dyn DmaSink>> = Vec::new();
        for image in images.ranks.iter() {
            let sink = Arc::new(CudaDmaSink::new_on_device(
                i32::try_from(image.manifest.rank)?,
                usize::try_from(image.manifest.payload_byte_len)?,
            )?);
            #[cfg(feature = "gds")]
            gds_sinks.push(sink.clone());
            direct_mapped.push(Some(sink.clone()));
            sinks.push(sink);
        }
        if vision_resident {
            let vision_img = images.vision.as_ref().expect("vision image present");
            let sink = Arc::new(CudaDmaSink::new_on_device(
                i32::try_from(vision_img.manifest.rank)?,
                usize::try_from(vision_img.manifest.payload_byte_len)?,
            )?);
            #[cfg(feature = "gds")]
            gds_sinks.push(sink.clone());
            direct_mapped.push(Some(sink.clone()));
            sinks.push(sink);
        }
        loader_config.direct_mapped_sinks = direct_mapped;
        #[cfg(feature = "gds")]
        let (gds, gds_sinks) = match CuFileGdsReader::new() {
            Ok(reader) => (Some(Arc::new(reader)), gds_sinks),
            Err(error) => {
                tracing::warn!(
                    %error,
                    "cuFile GDS unavailable, falling back to O_DIRECT/io_uring boot"
                );
                (None, Vec::new())
            }
        };
        #[cfg(feature = "gds")]
        let loader_config = BootLoaderConfig {
            gds,
            gds_sinks,
            ..loader_config
        };
        BootLoaderPort::new(images, loader_config, registrar, sinks)?
    };
    let engine = make_engine(
        config,
        Box::new(backend),
        Box::new(cache_port),
        Box::new(loader),
    )?;
    let engine = engine
        .with_runtime_capacity(hot_slots, max_pages)?
        .with_virtual_slots(cli.max_virtual_slots)?;
    Ok((engine, l2_pinned_bytes, l2_owner))
}

fn make_engine(
    config: EngineConfig,
    backend: Box<dyn ForwardBackend>,
    cache: Box<dyn CachePort>,
    loader: Box<dyn LoaderPort>,
) -> Result<Engine> {
    let callback = Box::new(|event: EngineEvent| match event {
        EngineEvent::TpBarrier => {}
        EngineEvent::Doorbell { slot, sequence } => tracing::trace!(slot, sequence),
    });
    Engine::new(config, backend, cache, loader, callback)
}

fn build_engine(
    cli: &Cli,
    vocab_size: usize,
    host: Option<&HostPreflightReport>,
    workers: &WorkerPlan,
) -> Result<(Engine, u64, String)> {
    let config = EngineConfig {
        mode: cli.mode,
        precision: cli.precision,
        vision: cli.vision,
        mtp_max_depth: cli.mtp_max_depth,
    };
    if cli.dry_run {
        let engine = make_engine(
            config,
            Box::new(DryRunBackend::default()),
            Box::new(DryRunCache::new(cli.max_virtual_slots as u32)),
            Box::new(DryRunLoader),
        )?;
        Ok((engine, 0, "dry-run".into()))
    } else {
        let host = host.ok_or_else(|| anyhow::anyhow!("missing hardware preflight"))?;
        build_runtime_engine(cli, host, workers, vocab_size, config)
    }
}

#[cfg(not(feature = "cuda"))]
fn build_runtime_engine(
    cli: &Cli,
    _host: &HostPreflightReport,
    _workers: &WorkerPlan,
    vocab_size: usize,
    config: EngineConfig,
) -> Result<(Engine, u64, String)> {
    let _ = (cli, vocab_size, config);
    bail!("non-dry-run launch requires the cuda feature")
}

fn snapshot(
    engine: &SharedEngine,
    model: &str,
    l2_pinned_bytes: u64,
    l2_owner: &str,
) -> Result<TelemetrySnapshot> {
    let health = engine.health()?;
    let gpus = sample_gpu_telemetry();
    let mut snapshot = TelemetrySnapshot::from_health(&health);
    snapshot.engine = "mistral-5-flash-2x-h200".into();
    snapshot.model = model.into();
    snapshot.l2_pinned_bytes = l2_pinned_bytes;
    snapshot.l2_owner = l2_owner.into();
    snapshot.set_gpus(gpus);
    Ok(snapshot)
}

fn flattened_metrics_line(snap: &TelemetrySnapshot) -> Result<String> {
    let mut value = serde_json::to_value(snap)?;
    if let Some(object) = value.as_object_mut()
        && let Some(boot) = object.get("boot").and_then(|v| v.as_object()).cloned()
    {
        for (key, val) in boot {
            object.insert(format!("boot_{key}"), val);
        }
    }
    Ok(format!(
        "PERENCE_METRICS_JSON:{}",
        serde_json::to_string(&value)?
    ))
}

#[cfg(feature = "cuda")]
fn print_replica_plan(cli: &Cli, host: &HostPreflightReport, cpus: usize) -> Result<()> {
    use mistral_5_flash_2x_h200::preflight::{PreflightDevice, gpu_attachment, plan_replicas};
    let count = host
        .inventory
        .visible_gpus
        .ok_or_else(|| anyhow::anyhow!("unknown GPU count"))?;
    let images = BootImages::discover_hot(
        cli.model_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("missing model directory"))?,
        cli.verify_payload,
    )?;
    images.validate_for(cli.precision, cli.mode)?;
    let text = images
        .ranks
        .each_ref()
        .map(|image| image.manifest.payload_byte_len);
    let vision = images
        .vision
        .as_ref()
        .filter(|_| cli.vision == VisionPlacement::Resident)
        .map_or(0, |image| image.manifest.payload_byte_len);
    let minimum = Flash422bRuntimeConfig {
        mode: cli.mode,
        kv_dtype: cli.kv_dtype,
        draft_kv_dtype: cli.draft_kv_precision,
        mtp_depth: cli.mtp_max_depth,
        hot_slots: 1,
        max_pages: 64,
        ..Flash422bRuntimeConfig::default()
    };
    let mut required = text;
    for bytes in &mut required {
        *bytes = runtime_allocation_bytes(*bytes, &minimum)?
            .checked_add(vision)
            .ok_or_else(|| anyhow::anyhow!("model size overflow"))?;
    }
    let pairs = plan_replicas(&CudaDeviceQuery, count, required)?;
    let mut schedule = Vec::with_capacity(pairs.len());
    for (ordinal, pair) in pairs.iter().enumerate() {
        let mut share = HostCapacity::from_report(host, cpus, pair.transport)?
            .replica_share(ordinal, pairs.len())?;
        let [a, b] = pair.devices;
        let free = [
            CudaDeviceQuery.device_info(a)?.free_memory_bytes,
            CudaDeviceQuery.device_info(b)?.free_memory_bytes,
        ];
        let (slots, pages) = size_dynamic_budget(free, text, [vision; 2], cli)?;
        let links = pair.devices.map(|d| {
            if d < 2 {
                (host.gpu_numa_nodes[d as usize], host.pcie_links[d as usize])
            } else {
                gpu_attachment(d as u32)
            }
        });
        share.pcie_links = links.map(|(_, link)| link);
        let mut plan = share.plan(
            cli.host_ram_gb
                .map(|gb| (gb * 1_000_000_000.0 / pairs.len() as f64) as u64),
            2 + usize::from(vision != 0),
            cli.shared_prefix_cache,
        )?;
        plan.configure_replica_readers(
            &host.inventory,
            &host.filesystem_kind,
            share.cpus,
            mistral_5_flash_2x_h200::loader::readers_from_env(),
            pairs.len(),
        );
        schedule.push(serde_json::json!({
            "visible_ordinals": pair.devices, "transport": pair.transport,
            "numa_nodes": links.map(|(node, _)| node), "cpus": share.cpus,
            "host_bytes": plan.allocated_bytes(), "warm_cache_bytes": plan.warm_bytes,
            "readers_per_rank": plan.readers_per_rank, "hot_slots": slots, "pages": pages,
            "context_capacity": u64::from(pages) * PAGE_TOKENS,
            "free_before_load": free,
        }));
    }
    println!("{}", serde_json::to_string(&schedule)?);
    Ok(())
}

fn main() -> Result<()> {
    let Some(cli) = Cli::parse()? else {
        return Ok(());
    };
    let host = if cli.dry_run {
        None
    } else {
        let report = preflight_host(
            cli.model_dir.as_deref(),
            &HostPreflightConfig {
                min_free_disk_bytes: 0,
                ..HostPreflightConfig::default()
            },
        )?;
        eprintln!(
            "machine={} model_filesystem={} nvlink_lanes={:?}",
            serde_json::to_string(&report.inventory)?,
            report.filesystem_kind,
            report.nvlink.lanes
        );
        for warning in &report.warnings {
            eprintln!("host preflight warning: {warning}");
        }
        Some(report)
    };
    let gpu_nodes = host
        .as_ref()
        .map_or([None; 2], |report| report.gpu_numa_nodes);
    let workers = WorkerPlan::discover(gpu_nodes, cli.cpu_pinning);
    if cli.plan_replicas {
        #[cfg(feature = "cuda")]
        return print_replica_plan(
            &cli,
            host.as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing preflight"))?,
            workers.cpus,
        );
        #[cfg(not(feature = "cuda"))]
        bail!("--plan-replicas requires the cuda feature");
    }
    eprintln!(
        "cpus={} pinning={} gpu_nodes={:?} submit_cores={:?} dispatch_core={:?} service_cpus={:?} worker_threads={} max_blocking_threads={}",
        workers.cpus,
        !workers.service_cpus.is_empty(),
        gpu_nodes,
        workers.submit_cores,
        workers.dispatch_core,
        workers.service_cpus,
        workers.worker_threads,
        workers.max_blocking_threads
    );
    let mut runtime_builder = tokio::runtime::Builder::new_multi_thread();
    runtime_builder
        .enable_all()
        .worker_threads(workers.worker_threads)
        .max_blocking_threads(workers.max_blocking_threads);
    if !workers.service_cpus.is_empty() {
        let cpus = workers.service_cpus.clone();
        runtime_builder.on_thread_start(move || {
            if !pin_current_thread_mask(&cpus) {
                eprintln!("service CPU affinity unavailable, retaining inherited affinity");
            }
        });
    }
    let runtime = runtime_builder.build()?;
    runtime.block_on(async_main(cli, host, workers))
}

fn boot_pair<T: Send, U>(
    load_tokenizer: impl FnOnce() -> Result<T> + Send,
    load_model: impl FnOnce() -> Result<U>,
) -> Result<(T, U)> {
    std::thread::scope(|scope| {
        let tokenizer = std::thread::Builder::new()
            .name("tekken-boot".into())
            .spawn_scoped(scope, load_tokenizer)?;
        let model = load_model();
        let tokenizer = tokenizer
            .join()
            .map_err(|_| anyhow::anyhow!("tokenizer preparation panicked"))??;
        Ok((tokenizer, model?))
    })
}

fn load_serving_tokenizer(
    cli: &Cli,
    host: Option<&HostPreflightReport>,
    workers: &WorkerPlan,
) -> Result<Arc<Tokenizer>> {
    if !workers.service_cpus.is_empty() && !pin_current_thread_mask(&workers.service_cpus) {
        eprintln!("tokenizer CPU affinity unavailable, retaining inherited affinity");
    }
    let tokenizer = match &cli.model_dir {
        Some(directory) => Tokenizer::from_file(directory.join("tekken.json"))?,
        None => Tokenizer::byte_fallback(),
    };
    if !cli.dry_run {
        ensure!(
            tokenizer.vocab_size() == VOCAB,
            "tokenizer vocabulary does not match Flash422b"
        );
        if !cli.bench_boot {
            let available = host
                .and_then(|report| {
                    report
                        .host_available_bytes
                        .map(|n| n.min(report.cgroup_available_bytes.unwrap_or(u64::MAX)))
                })
                .unwrap_or(0);
            tokenizer.prepare_serving(
                cli.cache_tier != CacheTier::Standard,
                workers.cpus,
                available,
            )?;
        }
    }
    Ok(Arc::new(tokenizer))
}

async fn async_main(
    cli: Cli,
    host: Option<HostPreflightReport>,
    workers: WorkerPlan,
) -> Result<()> {
    let (tokenizer, (engine, l2_pinned_bytes, l2_owner)) = boot_pair(
        || load_serving_tokenizer(&cli, host.as_ref(), &workers),
        || {
            let (mut engine, pinned, owner) = build_engine(&cli, VOCAB, host.as_ref(), &workers)?;
            if cli.bench_boot {
                engine.boot_all()?;
            } else {
                engine.boot_next()?;
            }
            Ok((engine, pinned, owner))
        },
    )?;
    let engine = SharedEngine::with_dispatch_core(engine, workers.dispatch_core);
    let initial = snapshot(&engine, MODEL_ID, l2_pinned_bytes, &l2_owner)?;
    let _ = engine.set_power_watts(initial.power_watts);
    println!("{}", flattened_metrics_line(&initial)?);
    let vm_hwm_mib = read_vm_hwm_bytes(std::process::id())
        .ok()
        .map(|b| b as f64 / (1024.0 * 1024.0));
    eprintln!(
        "mode={} precision={} kv={} draft_kv={} cache_tier={} vision={:?} mtp_max_depth={} hot_slots={} max_virtual_slots={} host_ram_gb={:?} ssd_cache={} weight_keeper={} verify_payload={} vm_hwm_mib={:?} dry_run={}",
        cli.mode.as_str(),
        cli.precision.as_str(),
        cli.kv_dtype.as_str(),
        cli.draft_kv_precision.as_str(),
        cache_tier_name(cli.cache_tier),
        cli.vision,
        cli.mtp_max_depth,
        cli.hot_slots,
        cli.max_virtual_slots,
        cli.host_ram_gb,
        cli.ssd_cache_dir.is_some(),
        cli.weight_keeper_sock.is_some(),
        cli.verify_payload,
        vm_hwm_mib,
        cli.dry_run,
    );
    if cli.bench_boot {
        return Ok(());
    }

    if let Some(path) = &cli.telemetry_shm {
        let writer = Arc::new(ShmTelemetryWriter::create(path)?);
        let current = Arc::new(tokio::sync::RwLock::new(initial));
        let publisher_writer = Arc::clone(&writer);
        let publisher_current = Arc::clone(&current);
        drop(tokio::spawn(async move {
            if let Err(error) = run_publisher(publisher_writer, publisher_current).await {
                tracing::error!(%error, "telemetry publisher stopped");
            }
        }));
        let metrics_engine = engine.clone();
        let metrics_current = Arc::clone(&current);
        let owner_copy = l2_owner.clone();
        drop(tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_millis(200));
            let mut tick = 0u64;
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            let mut cached_gpus = Vec::new();
            loop {
                interval.tick().await;
                if tick.is_multiple_of(5) {
                    cached_gpus = tokio::task::spawn_blocking(sample_gpu_telemetry)
                        .await
                        .unwrap_or_default();
                    let _ = metrics_engine.set_power_watts(pair_power_watts(&cached_gpus));
                }
                if let Ok(health) = metrics_engine.health() {
                    let mut next = TelemetrySnapshot::from_health(&health);
                    next.engine = "mistral-5-flash-2x-h200".into();
                    next.model = MODEL_ID.into();
                    next.l2_pinned_bytes = l2_pinned_bytes;
                    next.l2_owner = owner_copy.clone();
                    next.set_gpus(cached_gpus.clone());
                    next.timestamp_ns = 0;
                    *metrics_current.write().await = next;
                }
                tick = tick.wrapping_add(1);
            }
        }));
    }

    let server = Server::bind_with_tokenizer(
        ServerConfig {
            auth: AuthConfig::new(cli.api_key, cli.allow_unauthenticated_dev),
            host: cli.host,
            port: cli.port,
            model_id: MODEL_ID.into(),
            default_cache_tier: cli.cache_tier,
            ..ServerConfig::default()
        },
        engine.clone(),
        tokenizer,
    )
    .await?;
    let boot_engine = engine.clone();
    drop(tokio::spawn(async move {
        if let Err(error) = boot_engine.boot_remaining().await {
            eprintln!("progressive boot stopped: {error:#}");
        }
    }));
    let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    eprintln!("listening on http://{}", server.local_addr()?);
    tokio::select! {
        result = server.run() => result,
        _ = interrupt.recv() => Ok(()),
        _ = terminate.recv() => Ok(()),
    }
}

fn print_usage() {
    println!(
        "mistral-5-flash-2x-h200\n\
         --model-dir PATH\n\
         --mode tp2|dcp2\n\
         --precision tier-b|tier-a2|baseline|s1|smart-s2|smart-s2-fp8-lmhead\n\
         --profile tier-b|tier-a2|baseline\n\
         --kv-precision fp8|bf16\n\
         --draft-kv-precision fp8|bf16\n\
         --verify-payload\n\
         --no-verify-payload\n\
         --cache-tier true-zdr|zdr-blind-ram|standard\n\
         --vision resident|offload\n\
         --mtp-max-depth 0..5\n\
         --hot-slots {DEFAULT_HOT_SLOTS}\n\
         --max-virtual-slots 256\n\
         --host-ram-gb GB\n\
         --ssd-cache-dir PATH\n\
         --host 127.0.0.1\n\
         --port 8000\n\
         --api-key KEY\n\
         --allow-unauthenticated-dev\n\
         --weight-keeper-sock PATH\n\
         --telemetry-shm PATH\n\
         --no-telemetry\n\
         --plan-replicas\n\
         --bench-boot\n\
         --shared-prefix-cache\n\
         --no-shared-prefix-cache\n\
         --no-cpu-pinning\n\
         --dry-run"
    );
}
