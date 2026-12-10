//! Zero-overhead per-turn GPU telemetry.
//!
//! The decode kernels stamp `%globaltimer` into a VRAM ring of [`GpuRoundStamp`] records (one per
//! verify round). The host copies that ring and the 40 x 256 MoE routing histogram back ONCE at
//! end-of-turn, after the last token is emitted, so no mid-turn synchronization is added. Every
//! derived metric in [`TurnTraceSummary`] is computed off the critical path from those copies.
//!
//! A background [`NvmlPoller`] samples clocks, temperature, power, energy, throttle reasons and
//! VRAM every 250 ms through `libnvidia-ml.so.1` loaded at runtime with `dlopen`, so there is no
//! build-time NVML dependency; it is a clean no-op where the library is absent (macOS, CPU hosts).

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::Serialize;

/// Bytes of one `PerenceRoundStamp` in `qwen4_sm120.cu` (`4 x u64 + 3 x f32 + u32`, 16-aligned).
pub const GPU_ROUND_STAMP_BYTES: usize = 48;
/// VRAM budget of the `%globaltimer` round ring.
pub const TRACE_RING_BYTES: usize = 128 * 1024;
/// Layers with a routed MoE block.
pub const MOE_HIST_LAYERS: usize = 40;
/// Routed experts per layer.
pub const MOE_HIST_EXPERTS: usize = 256;
/// Bytes of the `u32` MoE routing histogram (`40 * 256 * 4 = 40 KiB`).
pub const MOE_HIST_BYTES: usize = MOE_HIST_LAYERS * MOE_HIST_EXPERTS * 4;
/// Number of hottest `(layer, expert)` cells reported in [`TurnTraceSummary::top_experts`].
pub const TOP_EXPERTS: usize = 8;
/// Completed turns kept for `GET /debug/traces/recent`.
pub const TRACE_RING_CAPACITY: usize = 64;
/// Default NVML sampling cadence.
pub const NVML_POLL_INTERVAL: Duration = Duration::from_millis(250);
/// NVML samples retained (64 x 250 ms = 16 s of history).
pub const HW_RING_SLOTS: usize = 64;
/// Minimum host/GPU stall duration (ms) captured by [`FlightRecorder`].
pub const FLIGHT_RECORDER_GAP_THRESHOLD_MS: f64 = 5.0;
/// Maximum recent >5 ms gap events retained in [`FlightRecorder`].
pub const FLIGHT_RECORDER_CAPACITY: usize = 128;

/// Root cause classification for any >5 ms host/GPU stall recorded in [`FlightRecorder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GapCause {
    PrefillChunk,
    GrammarMask,
    HostSync,
    VisionEncode,
    QueueWait,
    GraphCapture,
    Other,
}

/// One >5 ms stall recorded by [`FlightRecorder`].
#[derive(Debug, Clone, Serialize)]
pub struct FlightGap {
    pub cause: GapCause,
    pub duration_ms: f64,
    pub active_slots: usize,
    pub detail: String,
}

/// Bounded ring of every host or GPU gap exceeding [`FLIGHT_RECORDER_GAP_THRESHOLD_MS`] (5 ms),
/// tagged by [`GapCause`] so tail ITL/TTFT regressions are immediately attributable.
#[derive(Debug, Default)]
pub struct FlightRecorder {
    ring: VecDeque<FlightGap>,
    total_gaps: u64,
    total_gap_ms: f64,
}

impl FlightRecorder {
    pub fn record(
        &mut self,
        cause: GapCause,
        duration_ms: f64,
        active_slots: usize,
        detail: impl Into<String>,
    ) {
        if !duration_ms.is_finite() || duration_ms < FLIGHT_RECORDER_GAP_THRESHOLD_MS {
            return;
        }
        self.total_gaps += 1;
        self.total_gap_ms += duration_ms;
        if self.ring.len() >= FLIGHT_RECORDER_CAPACITY {
            self.ring.pop_front();
        }
        self.ring.push_back(FlightGap {
            cause,
            duration_ms,
            active_slots,
            detail: detail.into(),
        });
    }

    pub fn recent(&self) -> Vec<FlightGap> {
        self.ring.iter().cloned().collect()
    }

    pub fn total_gaps(&self) -> u64 {
        self.total_gaps
    }

    pub fn total_gap_ms(&self) -> f64 {
        self.total_gap_ms
    }
}

/// One verify round stamped by the GPU. Mirrors `PerenceRoundStamp` in `qwen4_sm120.cu`
/// byte-for-byte so the VRAM ring can be copied back and reinterpreted without a decode step.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GpuRoundStamp {
    /// Verify begin (`%globaltimer` ns).
    pub tvb: u64,
    /// Verify end.
    pub tve: u64,
    /// Draft begin (0 when the round had no MTP draft).
    pub tdb: u64,
    /// Draft end.
    pub tde: u64,
    /// Top-1 probability of the verified distribution.
    pub p1: f32,
    /// Top-1 minus top-2 probability.
    pub margin: f32,
    /// Entropy of the top-32 distribution (nats).
    pub ent: f32,
    /// Round counter written by the kernel.
    pub round: u32,
}

fn le_u64(raw: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&raw[at..at + 8]);
    u64::from_le_bytes(b)
}

fn le_u32(raw: &[u8], at: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&raw[at..at + 4]);
    u32::from_le_bytes(b)
}

fn span_ns(begin: u64, end: u64) -> u64 {
    if begin == 0 || end < begin {
        0
    } else {
        end - begin
    }
}

impl GpuRoundStamp {
    /// Parses one little-endian 48-byte record.
    pub fn from_le_bytes(raw: &[u8]) -> Option<Self> {
        if raw.len() < GPU_ROUND_STAMP_BYTES {
            return None;
        }
        Some(Self {
            tvb: le_u64(raw, 0),
            tve: le_u64(raw, 8),
            tdb: le_u64(raw, 16),
            tde: le_u64(raw, 24),
            p1: f32::from_bits(le_u32(raw, 32)),
            margin: f32::from_bits(le_u32(raw, 36)),
            ent: f32::from_bits(le_u32(raw, 40)),
            round: le_u32(raw, 44),
        })
    }

    /// Verify duration, or 0 when the stamp is incomplete.
    pub fn verify_ns(&self) -> u64 {
        span_ns(self.tvb, self.tve)
    }

    /// Draft duration, or 0 when the round had no draft.
    pub fn draft_ns(&self) -> u64 {
        span_ns(self.tdb, self.tde)
    }

    /// First GPU timestamp of the round (draft begin when drafted, else verify begin).
    fn begin_ns(&self) -> u64 {
        if self.tdb != 0 {
            self.tdb.min(self.tvb)
        } else {
            self.tvb
        }
    }

    /// Last GPU timestamp of the round.
    fn end_ns(&self) -> u64 {
        self.tve.max(self.tde)
    }
}

/// Largest power-of-two slot count of [`GpuRoundStamp`] that fits in `bytes`
/// (the kernel indexes the ring with `round & mask`).
pub fn trace_ring_slots(bytes: usize) -> usize {
    let fit = bytes / GPU_ROUND_STAMP_BYTES;
    if fit == 0 { 0 } else { 1 << fit.ilog2() }
}

/// Decodes a ring copied back from VRAM into stamps ordered by `round`, dropping slots the
/// kernel never closed (`tve == 0`).
pub fn decode_trace_ring(raw: &[u8]) -> Vec<GpuRoundStamp> {
    let mut out: Vec<GpuRoundStamp> = raw
        .chunks_exact(GPU_ROUND_STAMP_BYTES)
        .filter_map(GpuRoundStamp::from_le_bytes)
        .filter(|s| s.tve != 0)
        .collect();
    out.sort_by_key(|s| s.round);
    out
}

/// Host-side record of one decode round, stamped with a monotonic clock.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct HostRoundRec {
    pub begin_ns: u64,
    pub end_ns: u64,
    pub verify_b: u32,
    pub drafted: u32,
    pub accepted: u32,
    pub emitted: u32,
    pub mtp_skipped: bool,
}

/// One NVML hardware sample.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct HwSample {
    /// Milliseconds since the poller started.
    pub t_ms: u64,
    pub sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub temp_c: u32,
    pub power_mw: u32,
    /// Cumulative board energy since driver load (mJ).
    pub energy_mj: u64,
    /// `nvmlClocksEventReasons` bitmask.
    pub throttle_reasons: u64,
    pub vram_used_bytes: u64,
    pub vram_free_bytes: u64,
}

impl HwSample {
    fn to_words(self) -> [u64; HW_FIELDS] {
        [
            self.t_ms,
            u64::from(self.sm_clock_mhz),
            u64::from(self.mem_clock_mhz),
            u64::from(self.temp_c),
            u64::from(self.power_mw),
            self.energy_mj,
            self.throttle_reasons,
            self.vram_used_bytes,
            self.vram_free_bytes,
        ]
    }

    fn from_words(w: [u64; HW_FIELDS]) -> Self {
        let narrow = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
        Self {
            t_ms: w[0],
            sm_clock_mhz: narrow(w[1]),
            mem_clock_mhz: narrow(w[2]),
            temp_c: narrow(w[3]),
            power_mw: narrow(w[4]),
            energy_mj: w[5],
            throttle_reasons: w[6],
            vram_used_bytes: w[7],
            vram_free_bytes: w[8],
        }
    }
}

/// Hardware samples bracketing one turn.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct HwWindow {
    pub samples: Vec<HwSample>,
}

impl HwWindow {
    /// Energy consumed across the window (mJ), from the cumulative counter; `None` with fewer
    /// than two samples or an unsupported (zero) counter.
    pub fn energy_mj(&self) -> Option<u64> {
        let (first, last) = (self.samples.first()?, self.samples.last()?);
        if self.samples.len() < 2 || last.energy_mj == 0 {
            return None;
        }
        last.energy_mj.checked_sub(first.energy_mj)
    }

    /// Union of every throttle reason seen in the window.
    pub fn throttle_union(&self) -> u64 {
        self.samples
            .iter()
            .fold(0, |acc, s| acc | s.throttle_reasons)
    }

    pub fn max_temp_c(&self) -> Option<u32> {
        self.samples.iter().map(|s| s.temp_c).max()
    }

    pub fn mean_sm_clock_mhz(&self) -> Option<f64> {
        if self.samples.is_empty() {
            return None;
        }
        let sum: f64 = self.samples.iter().map(|s| f64::from(s.sm_clock_mhz)).sum();
        Some(sum / self.samples.len() as f64)
    }
}

/// Cache state at end-of-turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct CacheSnap {
    pub session_cache_reused_tokens: usize,
    pub vision_cache_hits: usize,
    pub vision_cache_misses: usize,
    pub kv_pages_used: usize,
    pub kv_pages_total: usize,
    pub active_slots: usize,
}

/// Prefill-side GPU timings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct PrefillGpu {
    pub prompt_tokens: usize,
    pub vision_ms: f64,
    pub restore_ms: f64,
    pub prefill_ms: f64,
    pub tok0_ms: f64,
}

/// HTTP-side phases measured by the server before the job reached the GPU worker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct HttpPhase {
    pub parse_ms: f64,
    pub tokenize_ms: f64,
    pub queue_ms: f64,
}

/// Everything recorded for one turn. Built on the GPU worker, summarized off the critical path.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TurnTrace {
    pub request_id: String,
    pub completion_tokens: usize,
    pub reasoning_tokens: usize,
    /// Monotonic ns at which each completion token was handed to the stream callback.
    pub token_emit_ns: Vec<u64>,
    pub gpu_rounds: Vec<GpuRoundStamp>,
    pub host_rounds: Vec<HostRoundRec>,
    /// `[MOE_HIST_LAYERS * MOE_HIST_EXPERTS]` routing counts, empty when histograms are off.
    pub moe_hist: Vec<u32>,
    pub hw: HwWindow,
    pub cache: CacheSnap,
    pub prefill: PrefillGpu,
    pub http: HttpPhase,
}

/// One hot `(layer, expert)` cell of the MoE histogram.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ExpertHeat {
    pub layer: u16,
    pub expert: u16,
    pub count: u32,
}

/// Compact derived metrics serialized into `usage.x_perence`.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct TurnTraceSummary {
    pub request_id: String,
    pub completion_tokens: usize,
    pub reasoning_tokens: usize,
    pub gpu_active_ms: f64,
    pub host_gap_ms: f64,
    pub wall_decode_ms: f64,
    pub raw_gpu_tps: f64,
    pub effective_tps: f64,
    pub tpot_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p95_ms: f64,
    pub itl_p99_ms: f64,
    pub acceptance_rate: Option<f64>,
    pub mtp_skip_rate: Option<f64>,
    pub top_experts: Vec<ExpertHeat>,
    pub joules_per_token: Option<f64>,
    pub max_temp_c: Option<u32>,
    pub throttle_reasons: u64,
    pub cache: CacheSnap,
    pub prefill: PrefillGpu,
    pub http: HttpPhase,
}

/// Nearest-rank percentile (`p` in `0..=100`) of an ascending-sorted slice.
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((p.clamp(0.0, 100.0) / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Inter-token latencies (ms) between consecutive emit timestamps.
pub fn inter_token_latencies_ms(emit_ns: &[u64]) -> Vec<f64> {
    emit_ns
        .windows(2)
        .map(|w| w[1].saturating_sub(w[0]) as f64 / 1e6)
        .collect()
}

/// Sum of GPU busy time (verify + draft) across stamped rounds, in ns.
pub fn gpu_active_ns(rounds: &[GpuRoundStamp]) -> u64 {
    rounds.iter().map(|r| r.verify_ns() + r.draft_ns()).sum()
}

/// Sum of idle gaps between consecutive GPU rounds (host-side work), in ns.
pub fn host_gap_ns(rounds: &[GpuRoundStamp]) -> u64 {
    rounds
        .windows(2)
        .map(|w| w[1].begin_ns().saturating_sub(w[0].end_ns()))
        .sum()
}

/// Top-`k` `(layer, expert)` cells by count; ties go to the lower layer, then the lower expert.
/// Returns nothing unless `hist` holds the full `40 x 256` grid.
pub fn top_experts(hist: &[u32], k: usize) -> Vec<ExpertHeat> {
    if hist.len() != MOE_HIST_LAYERS * MOE_HIST_EXPERTS {
        return Vec::new();
    }
    let mut cells: Vec<ExpertHeat> = hist
        .iter()
        .enumerate()
        .filter(|&(_, &count)| count > 0)
        .map(|(i, &count)| ExpertHeat {
            layer: (i / MOE_HIST_EXPERTS) as u16,
            expert: (i % MOE_HIST_EXPERTS) as u16,
            count,
        })
        .collect();
    cells.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then(a.layer.cmp(&b.layer))
            .then(a.expert.cmp(&b.expert))
    });
    cells.truncate(k);
    cells
}

fn ratio(num: f64, den: f64) -> f64 {
    if den > 0.0 { num / den } else { 0.0 }
}

impl TurnTrace {
    /// Derives every reported metric. Wall decode time spans first to last emitted token, so
    /// `tpot_ms` (time per output token) excludes time-to-first-token.
    pub fn summarize(&self) -> TurnTraceSummary {
        let gpu_ns = gpu_active_ns(&self.gpu_rounds);
        let wall_ns = match (self.token_emit_ns.first(), self.token_emit_ns.last()) {
            (Some(&a), Some(&b)) => b.saturating_sub(a),
            _ => 0,
        };
        let tokens = self.completion_tokens as f64;
        let mut itl = inter_token_latencies_ms(&self.token_emit_ns);
        itl.sort_by(f64::total_cmp);
        let drafted: u64 = self.host_rounds.iter().map(|r| u64::from(r.drafted)).sum();
        let accepted: u64 = self.host_rounds.iter().map(|r| u64::from(r.accepted)).sum();
        let skips = self.host_rounds.iter().filter(|r| r.mtp_skipped).count();
        TurnTraceSummary {
            request_id: self.request_id.clone(),
            completion_tokens: self.completion_tokens,
            reasoning_tokens: self.reasoning_tokens,
            gpu_active_ms: gpu_ns as f64 / 1e6,
            host_gap_ms: host_gap_ns(&self.gpu_rounds) as f64 / 1e6,
            wall_decode_ms: wall_ns as f64 / 1e6,
            raw_gpu_tps: ratio(tokens, gpu_ns as f64 / 1e9),
            effective_tps: ratio(tokens, wall_ns as f64 / 1e9),
            tpot_ms: ratio(wall_ns as f64 / 1e6, tokens - 1.0),
            itl_p50_ms: percentile_sorted(&itl, 50.0),
            itl_p95_ms: percentile_sorted(&itl, 95.0),
            itl_p99_ms: percentile_sorted(&itl, 99.0),
            acceptance_rate: (drafted > 0).then(|| accepted as f64 / drafted as f64),
            mtp_skip_rate: (!self.host_rounds.is_empty())
                .then(|| skips as f64 / self.host_rounds.len() as f64),
            top_experts: top_experts(&self.moe_hist, TOP_EXPERTS),
            joules_per_token: self
                .hw
                .energy_mj()
                .filter(|_| self.completion_tokens > 0)
                .map(|mj| mj as f64 / 1000.0 / tokens),
            max_temp_c: self.hw.max_temp_c(),
            throttle_reasons: self.hw.throttle_union(),
            cache: self.cache,
            prefill: self.prefill,
            http: self.http,
        }
    }
}

/// Fixed-capacity FIFO of recent turns for `GET /debug/traces/recent`.
#[derive(Debug, Default)]
pub struct TraceRingBuffer {
    entries: VecDeque<Arc<TurnTrace>>,
}

impl TraceRingBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, trace: Arc<TurnTrace>) {
        if self.entries.len() == TRACE_RING_CAPACITY {
            self.entries.pop_front();
        }
        self.entries.push_back(trace);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Oldest-first iteration.
    pub fn iter(&self) -> impl Iterator<Item = &Arc<TurnTrace>> {
        self.entries.iter()
    }

    /// Oldest-first JSON array of turn summaries.
    pub fn recent_json(&self) -> serde_json::Value {
        serde_json::Value::Array(
            self.entries
                .iter()
                .map(|t| serde_json::to_value(t.summarize()).unwrap_or(serde_json::Value::Null))
                .collect(),
        )
    }
}

/// Source of hardware samples; NVML in production, a fake in tests.
pub trait HwSampler: Send {
    fn sample(&mut self) -> Option<HwSample>;
}

const HW_FIELDS: usize = 9;

/// Single-writer ring of samples stored as atomics. The writer fills slot `n % HW_RING_SLOTS`
/// and then publishes `n + 1`; readers only touch the `HW_RING_SLOTS - 1` newest published
/// slots, so the slot being rewritten is never read.
struct HwRing {
    published: AtomicU64,
    slots: Vec<[AtomicU64; HW_FIELDS]>,
}

impl HwRing {
    fn new() -> Self {
        Self {
            published: AtomicU64::new(0),
            slots: (0..HW_RING_SLOTS)
                .map(|_| std::array::from_fn(|_| AtomicU64::new(0)))
                .collect(),
        }
    }

    fn publish(&self, sample: HwSample) {
        let n = self.published.load(Ordering::Relaxed);
        let slot = &self.slots[(n % HW_RING_SLOTS as u64) as usize];
        for (cell, word) in slot.iter().zip(sample.to_words()) {
            cell.store(word, Ordering::Relaxed);
        }
        self.published.store(n + 1, Ordering::Release);
    }

    fn snapshot(&self) -> Vec<HwSample> {
        if self.slots.is_empty() {
            return Vec::new();
        }
        let n = self.published.load(Ordering::Acquire);
        let keep = n.min(HW_RING_SLOTS as u64 - 1);
        (n - keep..n)
            .map(|i| {
                let slot = &self.slots[(i % HW_RING_SLOTS as u64) as usize];
                HwSample::from_words(std::array::from_fn(|f| slot[f].load(Ordering::Relaxed)))
            })
            .collect()
    }
}

/// Background hardware poller publishing into a lock-free ring.
pub struct NvmlPoller {
    available: bool,
    started: Instant,
    stop: Arc<AtomicBool>,
    ring: Arc<HwRing>,
    handle: Option<JoinHandle<()>>,
}

impl NvmlPoller {
    /// Starts NVML polling of GPU 0 every 250 ms, or an inert poller when NVML cannot be loaded.
    pub fn start() -> Self {
        match nvml::NvmlSampler::open() {
            Some(sampler) => Self::start_with(Box::new(sampler), NVML_POLL_INTERVAL),
            None => Self::inert(),
        }
    }

    /// Starts polling `sampler` every `interval` on a background thread.
    pub fn start_with(mut sampler: Box<dyn HwSampler>, interval: Duration) -> Self {
        let started = Instant::now();
        let stop = Arc::new(AtomicBool::new(false));
        let ring = Arc::new(HwRing::new());
        let (thread_stop, thread_ring) = (Arc::clone(&stop), Arc::clone(&ring));
        let handle = std::thread::Builder::new()
            .name("perence-nvml".to_string())
            .spawn(move || {
                while !thread_stop.load(Ordering::Acquire) {
                    if let Some(mut sample) = sampler.sample() {
                        sample.t_ms = started.elapsed().as_millis() as u64;
                        thread_ring.publish(sample);
                    }
                    std::thread::sleep(interval);
                }
            })
            .ok();
        Self {
            available: handle.is_some(),
            started,
            stop,
            ring,
            handle,
        }
    }

    fn inert() -> Self {
        Self {
            available: false,
            started: Instant::now(),
            stop: Arc::new(AtomicBool::new(true)),
            ring: Arc::new(HwRing {
                published: AtomicU64::new(0),
                slots: Vec::new(),
            }),
            handle: None,
        }
    }

    pub fn available(&self) -> bool {
        self.available
    }

    /// Latest published sample.
    pub fn latest(&self) -> Option<HwSample> {
        self.ring.snapshot().pop()
    }

    /// Retained samples with `t_ms` in `[from_ms, to_ms]`, oldest first.
    pub fn window(&self, from_ms: u64, to_ms: u64) -> HwWindow {
        HwWindow {
            samples: self
                .ring
                .snapshot()
                .into_iter()
                .filter(|s| (from_ms..=to_ms).contains(&s.t_ms))
                .collect(),
        }
    }

    /// Milliseconds since the poller started (the `t_ms` time base).
    pub fn now_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }
}

impl Drop for NvmlPoller {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(target_os = "linux")]
mod nvml {
    use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void};

    use super::{HwSample, HwSampler};

    type NvmlDevice = *mut c_void;
    type FnInit = unsafe extern "C" fn() -> c_int;
    type FnHandle = unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> c_int;
    type FnClock = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int;
    type FnTemp = unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> c_int;
    type FnU32 = unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> c_int;
    type FnU64 = unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> c_int;
    type FnMem = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> c_int;

    #[repr(C)]
    #[derive(Default)]
    struct NvmlMemory {
        total: c_ulonglong,
        free: c_ulonglong,
        used: c_ulonglong,
    }

    const NVML_CLOCK_SM: c_uint = 1;
    const NVML_CLOCK_MEM: c_uint = 2;
    const NVML_TEMPERATURE_GPU: c_uint = 0;
    const RTLD_LAZY: c_int = 1;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    /// NVML entry points resolved from `libnvidia-ml.so.1`. The library handle is never closed:
    /// the poller lives for the whole process and NVML keeps driver state behind it.
    pub(super) struct NvmlSampler {
        device: NvmlDevice,
        clock: FnClock,
        temp: FnTemp,
        power: FnU32,
        energy: Option<FnU64>,
        throttle: Option<FnU64>,
        memory: FnMem,
    }

    // SAFETY: NVML handles are thread-safe and the sampler is used by one thread at a time.
    unsafe impl Send for NvmlSampler {}

    fn sym(lib: *mut c_void, name: &[u8]) -> Option<*mut c_void> {
        // SAFETY: `lib` is a live dlopen handle and `name` is NUL-terminated.
        let p = unsafe { dlsym(lib, name.as_ptr().cast()) };
        (!p.is_null()).then_some(p)
    }

    impl NvmlSampler {
        pub(super) fn open() -> Option<Self> {
            // SAFETY: NUL-terminated soname.
            let lib = unsafe { dlopen(c"libnvidia-ml.so.1".as_ptr(), RTLD_LAZY) };
            if lib.is_null() {
                return None;
            }
            // SAFETY: each symbol is transmuted to its documented NVML C signature.
            unsafe {
                let init: FnInit = std::mem::transmute(sym(lib, b"nvmlInit_v2\0")?);
                let handle: FnHandle =
                    std::mem::transmute(sym(lib, b"nvmlDeviceGetHandleByIndex_v2\0")?);
                if init() != 0 {
                    return None;
                }
                let mut device: NvmlDevice = std::ptr::null_mut();
                if handle(0, &mut device) != 0 {
                    return None;
                }
                let throttle = sym(lib, b"nvmlDeviceGetCurrentClocksEventReasons\0")
                    .or_else(|| sym(lib, b"nvmlDeviceGetCurrentClocksThrottleReasons\0"))
                    .map(|p| std::mem::transmute::<*mut c_void, FnU64>(p));
                Some(Self {
                    device,
                    clock: std::mem::transmute::<*mut c_void, FnClock>(sym(
                        lib,
                        b"nvmlDeviceGetClockInfo\0",
                    )?),
                    temp: std::mem::transmute::<*mut c_void, FnTemp>(sym(
                        lib,
                        b"nvmlDeviceGetTemperature\0",
                    )?),
                    power: std::mem::transmute::<*mut c_void, FnU32>(sym(
                        lib,
                        b"nvmlDeviceGetPowerUsage\0",
                    )?),
                    energy: sym(lib, b"nvmlDeviceGetTotalEnergyConsumption\0")
                        .map(|p| std::mem::transmute::<*mut c_void, FnU64>(p)),
                    throttle,
                    memory: std::mem::transmute::<*mut c_void, FnMem>(sym(
                        lib,
                        b"nvmlDeviceGetMemoryInfo\0",
                    )?),
                })
            }
        }
    }

    impl HwSampler for NvmlSampler {
        fn sample(&mut self) -> Option<HwSample> {
            let mut s = HwSample::default();
            let mut mem = NvmlMemory::default();
            // SAFETY: `self.device` is a valid NVML handle; every out-pointer is a live local.
            unsafe {
                let ok = (self.clock)(self.device, NVML_CLOCK_SM, &mut s.sm_clock_mhz) == 0;
                let _ = (self.clock)(self.device, NVML_CLOCK_MEM, &mut s.mem_clock_mhz);
                let _ = (self.temp)(self.device, NVML_TEMPERATURE_GPU, &mut s.temp_c);
                let _ = (self.power)(self.device, &mut s.power_mw);
                if let Some(f) = self.energy {
                    let _ = f(self.device, &mut s.energy_mj);
                }
                if let Some(f) = self.throttle {
                    let _ = f(self.device, &mut s.throttle_reasons);
                }
                if (self.memory)(self.device, &mut mem) == 0 {
                    s.vram_used_bytes = mem.used;
                    s.vram_free_bytes = mem.free;
                }
                ok.then_some(s)
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod nvml {
    use super::{HwSample, HwSampler};

    /// NVML only ships on Linux hosts with the NVIDIA driver; elsewhere polling is a no-op.
    pub(super) struct NvmlSampler;

    impl NvmlSampler {
        pub(super) fn open() -> Option<Self> {
            None
        }
    }

    impl HwSampler for NvmlSampler {
        fn sample(&mut self) -> Option<HwSample> {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamp(round: u32, tdb: u64, tde: u64, tvb: u64, tve: u64) -> GpuRoundStamp {
        GpuRoundStamp {
            tvb,
            tve,
            tdb,
            tde,
            p1: 0.9,
            margin: 0.5,
            ent: 0.1,
            round,
        }
    }

    #[test]
    fn gpu_round_stamp_matches_cuda_layout() {
        assert_eq!(std::mem::size_of::<GpuRoundStamp>(), GPU_ROUND_STAMP_BYTES);
        assert_eq!(std::mem::align_of::<GpuRoundStamp>(), 16);
        assert_eq!(std::mem::offset_of!(GpuRoundStamp, tvb), 0);
        assert_eq!(std::mem::offset_of!(GpuRoundStamp, tve), 8);
        assert_eq!(std::mem::offset_of!(GpuRoundStamp, tdb), 16);
        assert_eq!(std::mem::offset_of!(GpuRoundStamp, tde), 24);
        assert_eq!(std::mem::offset_of!(GpuRoundStamp, p1), 32);
        assert_eq!(std::mem::offset_of!(GpuRoundStamp, margin), 36);
        assert_eq!(std::mem::offset_of!(GpuRoundStamp, ent), 40);
        assert_eq!(std::mem::offset_of!(GpuRoundStamp, round), 44);
    }

    #[test]
    fn cuda_source_declares_the_same_stamp_struct() {
        let cu = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../qwen4-kernels/kernels/sm120/common.cuh"),
        )
        .expect("read sm120/common.cuh");
        assert!(cu.contains("struct __align__(16) PerenceRoundStamp {"));
        assert!(cu.contains("unsigned long long tvb, tve, tdb, tde;"));
        assert!(cu.contains("float p1, margin, ent;"));
        assert!(cu.contains("unsigned round;"));
    }

    #[test]
    fn trace_ring_slots_is_largest_power_of_two_that_fits() {
        // 128 KiB / 48 B = 2730 records; the kernel masks with `round & (slots - 1)`.
        assert_eq!(trace_ring_slots(TRACE_RING_BYTES), 2048);
        assert_eq!(trace_ring_slots(48), 1);
        assert_eq!(trace_ring_slots(47), 0);
        assert_eq!(MOE_HIST_BYTES, 40 * 1024);
    }

    #[test]
    fn stamp_round_trips_through_le_bytes_and_ring_decode_orders_by_round() {
        let a = stamp(7, 100, 150, 160, 400);
        let b = stamp(6, 0, 0, 10, 90);
        let mut raw = vec![0u8; GPU_ROUND_STAMP_BYTES * 4];
        let write = |dst: &mut [u8], s: &GpuRoundStamp| {
            dst[0..8].copy_from_slice(&s.tvb.to_le_bytes());
            dst[8..16].copy_from_slice(&s.tve.to_le_bytes());
            dst[16..24].copy_from_slice(&s.tdb.to_le_bytes());
            dst[24..32].copy_from_slice(&s.tde.to_le_bytes());
            dst[32..36].copy_from_slice(&s.p1.to_le_bytes());
            dst[36..40].copy_from_slice(&s.margin.to_le_bytes());
            dst[40..44].copy_from_slice(&s.ent.to_le_bytes());
            dst[44..48].copy_from_slice(&s.round.to_le_bytes());
        };
        write(&mut raw[0..48], &a);
        write(&mut raw[96..144], &b);
        assert_eq!(GpuRoundStamp::from_le_bytes(&raw[0..48]), Some(a));
        assert_eq!(GpuRoundStamp::from_le_bytes(&raw[0..47]), None);
        assert_eq!(decode_trace_ring(&raw), vec![b, a]);
        assert_eq!(a.verify_ns(), 240);
        assert_eq!(a.draft_ns(), 50);
        assert_eq!(b.draft_ns(), 0);
        assert_eq!(stamp(0, 0, 0, 500, 100).verify_ns(), 0);
    }

    #[test]
    fn gpu_active_and_host_gap_split_wall_time() {
        // Round 0: draft 1000..1100, verify 1100..1300. Round 1: draft 1400..1450, verify 1450..1700.
        let rounds = [
            stamp(0, 1_000, 1_100, 1_100, 1_300),
            stamp(1, 1_400, 1_450, 1_450, 1_700),
        ];
        assert_eq!(gpu_active_ns(&rounds), 600);
        assert_eq!(host_gap_ns(&rounds), 100);
        // Verify-only rounds (no draft) still bracket correctly.
        let rounds = [stamp(0, 0, 0, 1_000, 2_000), stamp(1, 0, 0, 2_500, 3_000)];
        assert_eq!(gpu_active_ns(&rounds), 1_500);
        assert_eq!(host_gap_ns(&rounds), 500);
        assert_eq!(host_gap_ns(&rounds[..1]), 0);
    }

    #[test]
    fn nearest_rank_percentiles_and_inter_token_latency() {
        let itl = inter_token_latencies_ms(&[0, 1_000_000, 3_000_000, 3_000_000, 7_000_000]);
        assert_eq!(itl, vec![1.0, 2.0, 0.0, 4.0]);
        let mut sorted: Vec<f64> = (1..=100).map(f64::from).collect();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(percentile_sorted(&sorted, 50.0), 50.0);
        assert_eq!(percentile_sorted(&sorted, 95.0), 95.0);
        assert_eq!(percentile_sorted(&sorted, 99.0), 99.0);
        assert_eq!(percentile_sorted(&sorted, 100.0), 100.0);
        assert_eq!(percentile_sorted(&[3.0], 50.0), 3.0);
        assert_eq!(percentile_sorted(&[], 50.0), 0.0);
        assert!(inter_token_latencies_ms(&[5]).is_empty());
    }

    #[test]
    fn moe_histogram_top_experts_ranks_cells_with_stable_ties() {
        let mut hist = vec![0u32; MOE_HIST_LAYERS * MOE_HIST_EXPERTS];
        hist[3 * 256 + 17] = 90;
        hist[39 * 256 + 255] = 120;
        hist[256 + 4] = 50;
        hist[2 * 256 + 4] = 50;
        let top = top_experts(&hist, 3);
        assert_eq!(
            top,
            vec![
                ExpertHeat {
                    layer: 39,
                    expert: 255,
                    count: 120
                },
                ExpertHeat {
                    layer: 3,
                    expert: 17,
                    count: 90
                },
                ExpertHeat {
                    layer: 1,
                    expert: 4,
                    count: 50
                },
            ]
        );
        // Zero cells are never reported, and a short histogram is rejected.
        assert_eq!(top_experts(&hist, TOP_EXPERTS).len(), 4);
        assert!(top_experts(&hist[..10], TOP_EXPERTS).is_empty());
    }

    #[test]
    fn summary_derives_rates_energy_and_latency() {
        let ms = 1_000_000u64;
        let trace = TurnTrace {
            request_id: "req-1".into(),
            completion_tokens: 5,
            reasoning_tokens: 2,
            token_emit_ns: vec![0, ms, 2 * ms, 2 * ms, 4 * ms],
            gpu_rounds: vec![stamp(0, 0, 0, ms, 2 * ms), stamp(1, 0, 0, 3 * ms, 4 * ms)],
            host_rounds: vec![
                HostRoundRec {
                    drafted: 3,
                    accepted: 2,
                    mtp_skipped: false,
                    ..Default::default()
                },
                HostRoundRec {
                    drafted: 1,
                    accepted: 0,
                    mtp_skipped: true,
                    ..Default::default()
                },
            ],
            moe_hist: Vec::new(),
            hw: HwWindow {
                samples: vec![
                    HwSample {
                        energy_mj: 10_000,
                        temp_c: 60,
                        throttle_reasons: 0x1,
                        ..Default::default()
                    },
                    HwSample {
                        energy_mj: 12_500,
                        temp_c: 71,
                        throttle_reasons: 0x4,
                        ..Default::default()
                    },
                ],
            },
            ..Default::default()
        };
        let s = trace.summarize();
        assert_eq!(s.request_id, "req-1");
        assert_eq!(s.gpu_active_ms, 2.0);
        assert_eq!(s.host_gap_ms, 1.0);
        assert_eq!(s.wall_decode_ms, 4.0);
        assert_eq!(s.raw_gpu_tps, 2_500.0);
        assert_eq!(s.effective_tps, 1_250.0);
        assert_eq!(s.tpot_ms, 1.0);
        assert_eq!(s.itl_p50_ms, 1.0);
        assert_eq!(s.itl_p99_ms, 2.0);
        assert_eq!(s.acceptance_rate, Some(0.5));
        assert_eq!(s.mtp_skip_rate, Some(0.5));
        assert_eq!(s.joules_per_token, Some(0.5));
        assert_eq!(s.max_temp_c, Some(71));
        assert_eq!(s.throttle_reasons, 0x5);
        let json = serde_json::to_value(&s).expect("serialize summary");
        assert_eq!(json["reasoning_tokens"], 2);
        assert!(json["top_experts"].as_array().is_some_and(Vec::is_empty));
    }

    #[test]
    fn summary_of_empty_trace_has_no_nan() {
        let s = TurnTrace::default().summarize();
        for v in [
            s.gpu_active_ms,
            s.raw_gpu_tps,
            s.effective_tps,
            s.tpot_ms,
            s.itl_p95_ms,
        ] {
            assert_eq!(v, 0.0);
        }
        assert_eq!(s.acceptance_rate, None);
        assert_eq!(s.joules_per_token, None);
    }

    #[test]
    fn trace_ring_buffer_evicts_oldest_first() {
        let mut ring = TraceRingBuffer::new();
        for i in 0..(TRACE_RING_CAPACITY + 3) {
            ring.push(Arc::new(TurnTrace {
                request_id: format!("r{i}"),
                ..Default::default()
            }));
        }
        assert_eq!(ring.len(), TRACE_RING_CAPACITY);
        assert_eq!(
            ring.iter().next().map(|t| t.request_id.as_str()),
            Some("r3")
        );
        let json = ring.recent_json();
        let arr = json.as_array().expect("array");
        assert_eq!(arr.len(), TRACE_RING_CAPACITY);
        assert_eq!(arr[TRACE_RING_CAPACITY - 1]["request_id"], "r66");
    }

    struct FakeSampler {
        next: u32,
    }

    impl HwSampler for FakeSampler {
        fn sample(&mut self) -> Option<HwSample> {
            self.next += 1;
            Some(HwSample {
                sm_clock_mhz: 2_000 + self.next,
                energy_mj: u64::from(self.next) * 100,
                ..Default::default()
            })
        }
    }

    #[test]
    fn poller_publishes_samples_from_injected_sampler() {
        let poller =
            NvmlPoller::start_with(Box::new(FakeSampler { next: 0 }), Duration::from_millis(1));
        assert!(poller.available());
        let deadline = Instant::now() + Duration::from_secs(5);
        while poller.window(0, u64::MAX).samples.len() < 3 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        let window = poller.window(0, u64::MAX);
        assert!(window.samples.len() >= 3);
        assert!(
            window
                .samples
                .windows(2)
                .all(|w| w[0].sm_clock_mhz < w[1].sm_clock_mhz)
        );
        assert!(window.samples.len() <= HW_RING_SLOTS);
        assert!(poller.latest().is_some_and(|s| s.sm_clock_mhz > 2_000));
        assert!(window.energy_mj().is_some_and(|e| e > 0));
    }

    #[test]
    fn poller_falls_back_to_inert_without_nvml() {
        struct Dead;
        impl HwSampler for Dead {
            fn sample(&mut self) -> Option<HwSample> {
                None
            }
        }
        let poller = NvmlPoller::start_with(Box::new(Dead), Duration::from_millis(1));
        std::thread::sleep(Duration::from_millis(10));
        assert_eq!(poller.latest(), None);
        assert!(poller.window(0, u64::MAX).samples.is_empty());

        let real = NvmlPoller::start();
        if !std::path::Path::new("/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1").exists()
            && !std::path::Path::new("/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1").exists()
        {
            assert!(!real.available());
            assert_eq!(real.latest(), None);
        }
    }

    #[test]
    fn flight_recorder_tracks_only_gaps_above_5ms_by_cause() {
        let mut fr = FlightRecorder::default();
        fr.record(GapCause::GrammarMask, 4.9, 8, "below threshold");
        assert_eq!(fr.total_gaps(), 0);
        fr.record(GapCause::GrammarMask, 12.5, 8, "sync mask");
        fr.record(GapCause::PrefillChunk, 45.0, 16, "chunk 2048");
        assert_eq!(fr.total_gaps(), 2);
        assert!((fr.total_gap_ms() - 57.5).abs() < 1e-6);
        let recent = fr.recent();
        assert_eq!(recent.len(), 2);
        assert_eq!(recent[0].cause, GapCause::GrammarMask);
        assert_eq!(recent[1].cause, GapCause::PrefillChunk);
    }
}
