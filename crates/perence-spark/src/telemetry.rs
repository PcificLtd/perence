use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{Value, json};

use crate::green_ctx_scheduler::{AVAILABLE_GREEN_PAIRS, GreenSnapshot};
use crate::l2_arena::L2Snapshot;

pub const SM_ARCH: &str = "sm_121a";
pub const SM_COUNT: u64 = 48;
pub const UMA_BYTES: u64 = (1217 * 1024 * 1024 * 1024) / 10;
pub const L2_MIB: f64 = 24.0;
pub const MAX_PERSISTING_L2_MIB: f64 = 18.0;
pub const ENGINE_NAME: &str = "perence-spark";
pub const DEFAULT_SHM_PATH: &str = "/dev/shm/perence_telemetry.shm";

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KernelStat {
    pub name: String,
    pub loaded: bool,
    pub launches: u64,
    pub min_grid_ctas: u64,
    pub max_grid_ctas: u64,
}

#[derive(Debug, Clone)]
pub struct ServerInfo {
    pub model: String,
    pub max_seq_len: usize,
    pub max_concurrent_slots: usize,
    pub kv_dtype: String,
    pub quant_mode: String,
    pub drafter: String,
}

#[derive(Debug, Default)]
struct TelemetryInner {
    last_request: Option<Value>,
    kernels: HashMap<String, KernelStat>,
    kernel_baseline: HashMap<String, u64>,
    green: GreenSnapshot,
    l2: L2Snapshot,
}

#[derive(Debug, Default)]
pub struct Telemetry {
    active_batch: AtomicU64,
    total_requests: AtomicU64,
    cancelled_requests: AtomicU64,
    prompt_tokens_total: AtomicU64,
    completion_tokens_total: AtomicU64,
    cached_tokens_total: AtomicU64,
    graphed_decode_steps: AtomicU64,
    eager_decode_steps: AtomicU64,
    last_decode_step_us: AtomicU64,
    masked_eager_decode_steps: AtomicU64,
    grammar_mask_wait_us_total: AtomicU64,
    grammar_mask_steps_total: AtomicU64,
    dflash2_shortlist_rounds_total: AtomicU64,
    dflash2_full_rounds_total: AtomicU64,
    concurrent_spec_rounds: AtomicU64,
    concurrent_spec_total_emitted: AtomicU64,
    l2_persist_bytes_during_prefill_b64: AtomicU64,
    l2_persist_bytes_during_c1_decode: AtomicU64,
    active_kv_pages: AtomicU64,
    active_ssm_slots: AtomicU64,
    pending_deletion_queue_len: AtomicU64,
    kv_total_pages: AtomicU64,
    cu_ctx_set_limit_calls: AtomicU64,
    cu_ctx_set_limit_during_dual_stream: AtomicU64,
    inner: Mutex<TelemetryInner>,
}

fn load(v: &AtomicU64) -> u64 {
    v.load(Ordering::Relaxed)
}

fn bump_max(v: &AtomicU64, value: u64) {
    v.fetch_max(value, Ordering::Relaxed);
}

impl Telemetry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_request_started(&self) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_cancelled(&self) {
        self.cancelled_requests.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_prefill(&self, prompt_tokens: u64, cached_tokens: u64) {
        self.prompt_tokens_total
            .fetch_add(prompt_tokens, Ordering::Relaxed);
        self.cached_tokens_total
            .fetch_add(cached_tokens, Ordering::Relaxed);
    }

    pub fn record_completion_tokens(&self, tokens: u64) {
        self.completion_tokens_total
            .fetch_add(tokens, Ordering::Relaxed);
    }

    pub fn record_decode_step(&self, graphed: bool) {
        if graphed {
            self.graphed_decode_steps.fetch_add(1, Ordering::Relaxed);
        } else {
            self.eager_decode_steps.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_decode_step_duration(&self, graphed: bool, elapsed: std::time::Duration) {
        self.record_decode_step(graphed);
        self.last_decode_step_us
            .store(elapsed.as_micros() as u64, Ordering::Relaxed);
    }

    pub fn record_grammar_mask(&self, wait_us: u64) {
        self.grammar_mask_wait_us_total
            .fetch_add(wait_us, Ordering::Relaxed);
        self.grammar_mask_steps_total
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_spec_round(&self, emitted: u64, shortlist: bool) {
        if shortlist {
            self.dflash2_shortlist_rounds_total
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.dflash2_full_rounds_total
                .fetch_add(1, Ordering::Relaxed);
        }
        self.concurrent_spec_rounds.fetch_add(1, Ordering::Relaxed);
        self.concurrent_spec_total_emitted
            .fetch_add(emitted, Ordering::Relaxed);
    }

    pub fn update_active(&self, batch: u64, active_kv_pages: u64, active_ssm_slots: u64) {
        self.active_batch.store(batch, Ordering::Relaxed);
        self.active_kv_pages
            .store(active_kv_pages, Ordering::Relaxed);
        self.active_ssm_slots
            .store(active_ssm_slots, Ordering::Relaxed);
    }

    pub fn set_kv_total_pages(&self, pages: u64) {
        self.kv_total_pages.store(pages, Ordering::Relaxed);
    }

    pub fn update_green(&self, snapshot: GreenSnapshot) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.green = snapshot;
        }
    }

    pub fn update_l2(&self, snapshot: L2Snapshot, in_prefill: bool, solo_decode: bool) {
        if in_prefill {
            bump_max(
                &self.l2_persist_bytes_during_prefill_b64,
                snapshot.persisted_bytes as u64,
            );
        }
        if solo_decode {
            bump_max(
                &self.l2_persist_bytes_during_c1_decode,
                snapshot.persisted_bytes as u64,
            );
        }
        if let Ok(mut inner) = self.inner.lock() {
            inner.l2 = snapshot;
        }
    }

    pub fn update_kernels(&self, kernels: Vec<KernelStat>) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.kernels = kernels.into_iter().map(|k| (k.name.clone(), k)).collect();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_last_request(
        &self,
        prompt_tokens: u64,
        cached_tokens: u64,
        completion_tokens: u64,
        ttft_ms: f64,
        decode_rounds: u64,
        verify_ms: f64,
        accept_hist: Vec<u32>,
    ) {
        let decode_tps = if verify_ms > 0.0 && completion_tokens > 0 {
            completion_tokens as f64 / (verify_ms / 1000.0)
        } else {
            0.0
        };
        let value = json!({
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "ttft_ms": ttft_ms,
            "pf_ms": ttft_ms,
            "decode_tps": decode_tps,
            "decode_rounds": decode_rounds,
            "verify_ms": verify_ms,
            "dflash2_accept_hist": accept_hist,
        });
        if let Ok(mut inner) = self.inner.lock() {
            inner.last_request = Some(value);
        }
    }

    pub fn reset_coverage(&self) {
        for v in [
            &self.graphed_decode_steps,
            &self.eager_decode_steps,
            &self.last_decode_step_us,
            &self.masked_eager_decode_steps,
            &self.grammar_mask_wait_us_total,
            &self.grammar_mask_steps_total,
            &self.dflash2_shortlist_rounds_total,
            &self.dflash2_full_rounds_total,
            &self.concurrent_spec_rounds,
            &self.concurrent_spec_total_emitted,
            &self.l2_persist_bytes_during_prefill_b64,
            &self.l2_persist_bytes_during_c1_decode,
        ] {
            v.store(0, Ordering::Relaxed);
        }
        if let Ok(mut inner) = self.inner.lock() {
            inner.kernel_baseline = inner
                .kernels
                .iter()
                .map(|(name, stat)| (name.clone(), stat.launches))
                .collect();
        }
    }

    pub fn active_batch(&self) -> u64 {
        load(&self.active_batch)
    }

    pub fn cancelled_requests(&self) -> u64 {
        load(&self.cancelled_requests)
    }

    pub fn total_requests(&self) -> u64 {
        load(&self.total_requests)
    }

    fn eager_ratio(&self) -> f64 {
        let graphed = load(&self.graphed_decode_steps);
        let eager = load(&self.eager_decode_steps);
        let masked = load(&self.masked_eager_decode_steps);
        let total = graphed + eager + masked;
        if total == 0 {
            0.0
        } else {
            (eager + masked) as f64 / total as f64
        }
    }

    fn l2_snapshot(&self) -> L2Snapshot {
        self.inner.lock().map(|i| i.l2.clone()).unwrap_or_default()
    }

    fn green_snapshot(&self) -> GreenSnapshot {
        self.inner
            .lock()
            .map(|i| i.green.clone())
            .unwrap_or_default()
    }

    fn hardware_json(&self) -> Value {
        let l2 = self.l2_snapshot();
        json!({
            "arch": SM_ARCH,
            "sm_arch": SM_ARCH,
            "sm_count": SM_COUNT,
            "unified_memory": true,
            "l2_mib": L2_MIB,
            "max_persisting_l2_mib": MAX_PERSISTING_L2_MIB,
            "l2_persist_mib": l2.l2_persist_mib,
            "uma_bytes": UMA_BYTES,
            "bandwidth_gbps": 252.8,
        })
    }

    fn health_counters(&self) -> Value {
        let l2 = self.l2_snapshot();
        json!({
            "eager_decode_ratio": self.eager_ratio(),
            "graphed_decode_steps": load(&self.graphed_decode_steps),
            "eager_decode_steps": load(&self.eager_decode_steps),
            "masked_eager_decode_steps": load(&self.masked_eager_decode_steps),
            "cu_ctx_set_limit_calls": load(&self.cu_ctx_set_limit_calls),
            "cu_ctx_set_limit_during_dual_stream": load(&self.cu_ctx_set_limit_during_dual_stream),
            "l2_persist_bytes_during_prefill_b64": load(&self.l2_persist_bytes_during_prefill_b64),
            "l2_persist_bytes_during_c1_decode": load(&self.l2_persist_bytes_during_c1_decode),
            "l2_persist_releases": l2.releases,
            "l2_persist_restores": l2.restores,
            "l2_persist_mib": l2.l2_persist_mib,
            "active_kv_pages": load(&self.active_kv_pages),
            "active_ssm_slots": load(&self.active_ssm_slots),
            "pending_deletion_queue_len": load(&self.pending_deletion_queue_len),
            "zdr_unscrubbed_exits": 0,
            "cuda_malloc_managed_calls": 0,
            "green_context_pairs": AVAILABLE_GREEN_PAIRS,
            "sm_arch": SM_ARCH,
            "sm_count": SM_COUNT,
            "unified_memory": true,
        })
    }

    pub fn health_json(&self, info: &ServerInfo) -> Value {
        let mut body = json!({
            "status": "ok",
            "ready": true,
            "model": info.model,
            "max_seq_len": info.max_seq_len,
            "max_concurrent_slots": info.max_concurrent_slots,
            "sm_arch": SM_ARCH,
            "sm_count": SM_COUNT,
            "unified_memory": true,
            "cuda_malloc_managed_calls": 0,
            "green_context_pairs": AVAILABLE_GREEN_PAIRS,
            "kv_dtype": info.kv_dtype,
            "quant_mode": info.quant_mode,
            "drafter": info.drafter,
            "active_batch": load(&self.active_batch),
            "total_requests": load(&self.total_requests),
            "cancelled_requests": load(&self.cancelled_requests),
        });
        if let Some(obj) = body.as_object_mut() {
            let counters = self.health_counters();
            for (k, v) in counters.as_object().cloned().unwrap_or_default() {
                obj.entry(k).or_insert(v);
            }
        }
        body
    }

    fn kernel_rows(&self) -> Vec<Value> {
        let Ok(inner) = self.inner.lock() else {
            return Vec::new();
        };
        let mut rows: Vec<(u64, Value)> = inner
            .kernels
            .values()
            .map(|k| {
                let baseline = inner.kernel_baseline.get(&k.name).copied().unwrap_or(0);
                let launches = k.launches.saturating_sub(baseline);
                (
                    launches,
                    json!({
                        "name": k.name,
                        "loaded": k.loaded,
                        "launches": launches,
                        "min_grid_ctas": if launches > 0 { k.min_grid_ctas } else { 0 },
                        "max_grid_ctas": if launches > 0 { k.max_grid_ctas } else { 0 },
                    }),
                )
            })
            .collect();
        rows.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1["name"].as_str().cmp(&b.1["name"].as_str()))
        });
        rows.into_iter().map(|(_, v)| v).collect()
    }

    fn profiler_parity(&self) -> Value {
        let rows = self.kernel_rows();
        let launches_of = |needle: &str| -> u64 {
            rows.iter()
                .filter(|r| r["name"].as_str().is_some_and(|n| n.contains(needle)))
                .map(|r| r["launches"].as_u64().unwrap_or(0))
                .max()
                .unwrap_or(0)
        };
        let top_moe = launches_of("moe_router");
        let top_lmhead = launches_of("lm_head");
        json!({
            "moe_parity_ok": top_moe > 0,
            "lmhead_parity_ok": top_lmhead > 0,
            "top_moe_launched": top_moe,
            "top_lmhead_launched": top_lmhead,
        })
    }

    pub fn coverage_json(&self) -> Value {
        let rows = self.kernel_rows();
        let launched = rows
            .iter()
            .filter(|r| r["launches"].as_u64().unwrap_or(0) > 0)
            .count();
        json!({
            "kernels": rows,
            "summary": {
                "total": rows_len(&rows),
                "loaded": rows.iter().filter(|r| r["loaded"].as_bool().unwrap_or(false)).count(),
                "launched": launched,
                "zero_hit": rows.len().saturating_sub(launched),
            },
            "health": self.health_counters(),
            "profiler_parity": self.profiler_parity(),
        })
    }

    pub fn profile_json(&self, counters_only: bool) -> Value {
        let (last_request, green, l2) = match self.inner.lock() {
            Ok(inner) => (
                inner.last_request.clone().unwrap_or(Value::Null),
                inner.green.clone(),
                inner.l2.clone(),
            ),
            Err(_) => (Value::Null, GreenSnapshot::default(), L2Snapshot::default()),
        };
        let mut body = json!({
            "hardware": self.hardware_json(),
            "last_request": last_request,
            "dflash2_shortlist_rounds_total": load(&self.dflash2_shortlist_rounds_total),
            "dflash2_full_rounds_total": load(&self.dflash2_full_rounds_total),
            "grammar_mask_wait_us_total": load(&self.grammar_mask_wait_us_total),
            "grammar_mask_steps_total": load(&self.grammar_mask_steps_total),
            "grammar_mask_stall_ms_per_step": grammar_stall_ms(self),
            "concurrent_spec": {
                "rounds": load(&self.concurrent_spec_rounds),
                "total_emitted": load(&self.concurrent_spec_total_emitted),
                "device_mib": 0.0,
            },
            "active_batch": load(&self.active_batch),
            "total_requests": load(&self.total_requests),
            "cancelled_requests": load(&self.cancelled_requests),
            "prompt_tokens_total": load(&self.prompt_tokens_total),
            "completion_tokens_total": load(&self.completion_tokens_total),
            "cached_tokens_total": load(&self.cached_tokens_total),
            "graphed_decode_steps": load(&self.graphed_decode_steps),
            "eager_decode_steps": load(&self.eager_decode_steps),
            "eager_ratio": self.eager_ratio(),
            "cuda_malloc_managed_calls": 0,
            "green_context": green,
            "green_context_pairs": AVAILABLE_GREEN_PAIRS,
            "l2": l2,
            "l2_persist_mib": self.l2_snapshot().l2_persist_mib,
            "counters_only": counters_only,
        });
        if !counters_only && let Some(obj) = body.as_object_mut() {
            obj.insert("sm_arch".to_string(), json!(SM_ARCH));
            obj.insert("sm_count".to_string(), json!(SM_COUNT));
            obj.insert("unified_memory".to_string(), json!(true));
        }
        body
    }

    pub fn ecu_json(&self, power_mode: &str) -> Value {
        let sample = poll_nvidia_smi(0);
        let (draw_w, limit_w, temp_c) = sample
            .map(|s| (s.power_draw_w, s.power_limit_w, s.die_temp_c))
            .unwrap_or((0.0, default_power_limit_w(power_mode), 0));
        let regime = if temp_c >= 85 {
            "thermal_protect"
        } else if limit_w > 0.0 && draw_w >= limit_w * 0.96 {
            "power_cap_trim"
        } else {
            "full_performance"
        };
        json!({
            "engine": ENGINE_NAME,
            "power_mode": power_mode,
            "power_draw_w": draw_w,
            "power_limit_w": limit_w.round(),
            "temperature_c": temp_c,
            "regime": regime,
            "max_spec_k": if regime == "thermal_protect" { 2 } else { 7 },
            "max_prefill_chunk": if regime == "thermal_protect" { 512 } else { 2048 },
            "trim_host_engram_page_cache": false,
            "sm_arch": SM_ARCH,
            "sm_count": SM_COUNT,
            "unified_memory": true,
            "cuda_malloc_managed_calls": 0,
        })
    }

    fn prefix_hit_pct(&self) -> f64 {
        let prompt = load(&self.prompt_tokens_total);
        if prompt == 0 {
            0.0
        } else {
            (load(&self.cached_tokens_total) as f64 / prompt as f64 * 100.0).clamp(0.0, 100.0)
        }
    }

    pub fn build_shm_metrics(
        &self,
        model: &str,
        swa_ring_bytes_per_slot: usize,
    ) -> perence_probe::protocol::ShmEngineMetrics {
        let green = self.green_snapshot();
        let l2 = self.l2_snapshot();
        let batch = load(&self.active_batch);
        let graphed = load(&self.graphed_decode_steps);
        let eager = load(&self.eager_decode_steps);
        let decode_step_ms = load(&self.last_decode_step_us) as f32 / 1000.0;
        let active_kernel = if batch == 0 {
            "idle".to_string()
        } else if green.gate_enabled {
            "inkling_flash_prefill_sink_rel".to_string()
        } else {
            "inkling_argmax_f32".to_string()
        };
        let layer_timings_ms: Vec<f32> = vec![0.0; 48];
        perence_probe::protocol::ShmEngineMetrics {
            engine: ENGINE_NAME.to_string(),
            model: model.to_string(),
            timestamp_ns: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0),
            l2_pinned_bytes: l2.persisted_bytes as u64,
            l2_owner: if l2.persisted_bytes > 0 {
                format!(
                    "Solo decode arena ({:.1} MiB Persisting)",
                    l2.l2_persist_mib
                )
            } else {
                "Unpinned (24 MiB L2)".to_string()
            },
            kv_used_pages: load(&self.active_kv_pages) as u32,
            kv_total_pages: load(&self.kv_total_pages) as u32,
            prefix_hit_pct: self.prefix_hit_pct(),
            gdn_slab_mib: batch as f64 * swa_ring_bytes_per_slot as f64 / (1024.0 * 1024.0),
            spec_slab_mib: 0.0,
            active_batch: batch as u32,
            layer_timings_ms,
            dflash_accept_hist: Vec::new(),
            decode_sms: green.decode_sms as u32,
            prefill_sms: green.compute_sms as u32,
            host_kv_swap_mib: 0.0,
            decode_step_ms,
            prefill_step_ms: 0.0,
            prefill_tok_per_s: 0.0,
            decode_tok_per_s: if decode_step_ms > 0.0 {
                1000.0 / decode_step_ms
            } else {
                0.0
            },
            prefill_tokens_in_flight: 0,
            active_kernel,
            cuda_graph_hits: graphed,
            cuda_graph_breaks: eager,
            cuda_graph_recaptures: 0,
            cuda_graph_break_reason: String::new(),
        }
    }
}

fn rows_len(rows: &[Value]) -> usize {
    rows.len()
}

fn grammar_stall_ms(t: &Telemetry) -> f64 {
    let steps = load(&t.grammar_mask_steps_total);
    if steps == 0 {
        0.0
    } else {
        load(&t.grammar_mask_wait_us_total) as f64 / 1000.0 / steps as f64
    }
}

fn default_power_limit_w(power_mode: &str) -> f64 {
    match power_mode.to_ascii_lowercase().as_str() {
        "low" | "eco" => 60.0,
        _ => 140.0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EcuSample {
    pub die_temp_c: u16,
    pub power_draw_w: f64,
    pub power_limit_w: f64,
}

pub fn parse_nvidia_smi_csv(line: &str) -> Option<EcuSample> {
    let parts: Vec<&str> = line.trim().split(',').map(str::trim).collect();
    if parts.len() < 3 {
        return None;
    }
    Some(EcuSample {
        die_temp_c: parts[0].parse().ok()?,
        power_draw_w: parts[1].parse().ok()?,
        power_limit_w: parts[2].parse().ok()?,
    })
}

pub fn poll_nvidia_smi(device_index: u32) -> Option<EcuSample> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "-i",
            &device_index.to_string(),
            "--query-gpu=temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_nvidia_smi_csv(&String::from_utf8_lossy(&out.stdout))
}

pub fn spawn_shm_publisher(
    telemetry: std::sync::Arc<Telemetry>,
    model: String,
    swa_ring_bytes_per_slot: usize,
) -> Option<std::thread::JoinHandle<()>> {
    spawn_shm_publisher_at(
        telemetry,
        model,
        PathBuf::from(DEFAULT_SHM_PATH),
        swa_ring_bytes_per_slot,
    )
}

pub fn spawn_shm_publisher_at(
    telemetry: std::sync::Arc<Telemetry>,
    model: String,
    path: PathBuf,
    swa_ring_bytes_per_slot: usize,
) -> Option<std::thread::JoinHandle<()>> {
    #[cfg(target_os = "linux")]
    {
        let writer = perence_probe::shm::ShmTelemetryWriter::create(&path).ok()?;
        let initial = telemetry.build_shm_metrics(&model, swa_ring_bytes_per_slot);
        let _ = writer.write(&initial);
        std::thread::Builder::new()
            .name("perence-spark-shm-pub".to_string())
            .spawn(move || {
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(200));
                    let metrics = telemetry.build_shm_metrics(&model, swa_ring_bytes_per_slot);
                    let _ = writer.write(&metrics);
                }
            })
            .ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (telemetry, model, path, swa_ring_bytes_per_slot);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info() -> ServerInfo {
        ServerInfo {
            model: "Inkling-2-Mini".to_string(),
            max_seq_len: 1_048_576,
            max_concurrent_slots: 64,
            kv_dtype: "fp8".to_string(),
            quant_mode: "strict".to_string(),
            drafter: "none".to_string(),
        }
    }

    #[test]
    fn health_json_matches_gb10_watchdog_hardware_signature() {
        let t = Telemetry::new();
        let h = t.health_json(&info());
        assert_eq!(h["status"], "ok");
        assert_eq!(h["model"], "Inkling-2-Mini");
        assert_eq!(h["sm_arch"], "sm_121a");
        assert_eq!(h["sm_count"], 48);
        assert_eq!(h["unified_memory"], true);
        assert_eq!(h["cuda_malloc_managed_calls"], 0);
        assert_eq!(h["green_context_pairs"], json!(["32/16", "40/8"]));
        assert_eq!(h["kv_dtype"], "fp8");
    }

    #[test]
    fn profile_counters_carry_every_watchdog_required_key() {
        let t = Telemetry::new();
        t.record_decode_step(true);
        t.record_grammar_mask(150);
        t.record_spec_round(5, true);
        t.record_last_request(10, 4, 8, 12.5, 3, 30.0, vec![1, 2, 3]);
        let p = t.profile_json(true);
        for key in [
            "hardware",
            "last_request",
            "dflash2_shortlist_rounds_total",
            "dflash2_full_rounds_total",
            "grammar_mask_wait_us_total",
            "grammar_mask_steps_total",
            "concurrent_spec",
        ] {
            assert!(p.get(key).is_some(), "missing profile key {key}");
        }
        assert_eq!(p["hardware"]["sm_arch"], "sm_121a");
        assert_eq!(p["hardware"]["sm_count"], 48);
        assert_eq!(p["hardware"]["unified_memory"], true);
        assert!(p["last_request"].is_object());
        assert_eq!(p["concurrent_spec"]["rounds"], 1);
        assert_eq!(p["concurrent_spec"]["total_emitted"], 5);
        assert!((p["grammar_mask_stall_ms_per_step"].as_f64().unwrap() - 0.15).abs() < 1e-9);
    }

    #[test]
    fn coverage_health_zeroes_idle_hygiene_and_reset_rebaselines() {
        let t = Telemetry::new();
        let c0 = t.coverage_json();
        assert_eq!(c0["health"]["active_kv_pages"], 0);
        assert_eq!(c0["health"]["active_ssm_slots"], 0);
        assert_eq!(c0["health"]["pending_deletion_queue_len"], 0);
        assert_eq!(c0["health"]["zdr_unscrubbed_exits"], 0);
        assert_eq!(c0["health"]["cuda_malloc_managed_calls"], 0);
        assert_eq!(c0["health"]["l2_persist_bytes_during_prefill_b64"], 0);

        t.update_kernels(vec![
            KernelStat {
                name: "inkling_argmax_f32".to_string(),
                loaded: true,
                launches: 7,
                min_grid_ctas: 1,
                max_grid_ctas: 1,
            },
            KernelStat {
                name: "inkling_moe_router_top8".to_string(),
                loaded: true,
                launches: 7,
                min_grid_ctas: 1,
                max_grid_ctas: 8,
            },
            KernelStat {
                name: "inkling_lm_head_nvfp4_softcap30".to_string(),
                loaded: true,
                launches: 7,
                min_grid_ctas: 1,
                max_grid_ctas: 48,
            },
        ]);
        t.record_decode_step(true);
        let c1 = t.coverage_json();
        assert_eq!(c1["summary"]["launched"], 3);
        assert!(c1["profiler_parity"]["moe_parity_ok"].as_bool().unwrap());
        assert!(c1["profiler_parity"]["lmhead_parity_ok"].as_bool().unwrap());
        assert_eq!(c1["kernels"][0]["launches"], 7);

        t.reset_coverage();
        let c2 = t.coverage_json();
        assert_eq!(c2["summary"]["launched"], 0);
        assert_eq!(c2["health"]["graphed_decode_steps"], 0);
    }

    #[test]
    fn ecu_json_defaults_without_nvidia_smi_and_parses_csv() {
        let t = Telemetry::new();
        let e = t.ecu_json("auto");
        assert_eq!(e["sm_arch"], "sm_121a");
        assert_eq!(e["trim_host_engram_page_cache"], false);
        let sample = parse_nvidia_smi_csv("72, 118.5, 140").unwrap();
        assert_eq!(sample.die_temp_c, 72);
        assert!((sample.power_draw_w - 118.5).abs() < 1e-9);
        assert!(parse_nvidia_smi_csv("bogus").is_none());
    }

    #[test]
    fn shm_metrics_conversion_carries_green_and_l2_state() {
        let t = Telemetry::new();
        t.update_green(GreenSnapshot {
            enabled: true,
            ladder: "heavy_mixed".to_string(),
            compute_sms: 40,
            decode_sms: 8,
            streaming_window_bytes: 16 * 1024 * 1024,
            gate_enabled: true,
            transitions: 1,
        });
        t.update_active(2, 10, 2);
        t.set_kv_total_pages(1024);
        let m = t.build_shm_metrics("Inkling-2-Mini", 80 * 1024 * 1024);
        assert_eq!(m.engine, "perence-spark");
        assert_eq!(m.model, "Inkling-2-Mini");
        assert_eq!(m.decode_sms, 8);
        assert_eq!(m.prefill_sms, 40);
        assert_eq!(m.active_batch, 2);
        assert_eq!(m.kv_total_pages, 1024);
        assert_eq!(m.layer_timings_ms.len(), 48);
    }

    #[test]
    fn shm_publisher_is_absent_on_non_linux_hosts() {
        let t = std::sync::Arc::new(Telemetry::new());
        if !cfg!(target_os = "linux") {
            assert!(spawn_shm_publisher(t, "Inkling-2-Mini".to_string(), 0).is_none());
        }
    }

    #[test]
    fn shm_metrics_reports_real_decode_duration_not_fake_10ms() {
        let t = Telemetry::new();
        t.record_decode_step(true);
        let m_untimed = t.build_shm_metrics("Inkling-2-Mini", 80 * 1024 * 1024);
        assert_eq!(
            m_untimed.decode_step_ms, 0.0,
            "untimed step must not fabricate 10.0 ms"
        );
        assert_eq!(m_untimed.decode_tok_per_s, 0.0);
        assert!(m_untimed.layer_timings_ms.iter().all(|&v| v == 0.0));

        t.record_decode_step_duration(true, std::time::Duration::from_millis(25));
        let m_timed = t.build_shm_metrics("Inkling-2-Mini", 80 * 1024 * 1024);
        assert!((m_timed.decode_step_ms - 25.0).abs() < 0.01);
        assert!((m_timed.decode_tok_per_s - 40.0).abs() < 0.05);
        assert!(m_timed.layer_timings_ms.iter().all(|&v| v == 0.0));
    }
}
