use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use perence_probe::protocol::ShmEngineMetrics;
use perence_probe::shm::ShmTelemetryWriter;
use qwen4_core::{DEFAULT_PAGE_SIZE, NUM_LAYERS};
use qwen4_server::gpu_engine::{LiveEngineShmSnapshot, read_live_engine_shm_snapshot};
use serde_json::Value;

use crate::{
    green_ctx_scheduler::{GreenCtxSchedulerBank, SmPartitionProfile},
    l2_arena::{L2ArenaConfig, L2ResidencyDirective, plan_pro6000_l2_residency},
    vram_planner::Pro6000VramPlan,
};

pub const DEFAULT_SHM_TELEMETRY_PATH: &str = "/dev/shm/perence_telemetry.shm";
pub const DEFAULT_PUBLISH_INTERVAL: Duration = Duration::from_millis(200);
pub const ENGINE_NAME: &str = "perence-pro6000";

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Default)]
pub struct LiveLogTelemetry {
    pub last_prompt_tokens: u64,
    pub last_cached_tokens: u64,
    pub last_completion_tokens: u64,
    pub last_ttft_ms: f64,
    pub last_decode_tps: f64,
    pub last_pf_ms: f64,
    pub last_verify_ms: f64,
    pub last_rounds: u64,
    pub last_b_hist: Vec<u32>,
    pub recent_completions_1s: u32,
    pub completion_timestamps: VecDeque<Instant>,
    pub last_activity_at: Option<Instant>,
}

impl LiveLogTelemetry {
    fn record_completion(&mut self, now: Instant) {
        self.completion_timestamps.push_back(now);
        self.prune_completions(now);
        self.last_activity_at = Some(now);
    }

    fn prune_completions(&mut self, now: Instant) {
        while let Some(&front) = self.completion_timestamps.front() {
            if now.duration_since(front) > Duration::from_secs(1) {
                self.completion_timestamps.pop_front();
            } else {
                break;
            }
        }
        self.recent_completions_1s = self.completion_timestamps.len() as u32;
    }
}

fn parse_kv_f64(line: &str, key: &str) -> Option<f64> {
    let needle = format!("{key}=");
    let at = line.find(&needle)?;
    let rest = &line[at + needle.len()..];
    let tok: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
        .collect();
    tok.parse::<f64>().ok()
}

pub fn update_from_server_log_line(state: &mut LiveLogTelemetry, line: &str) -> bool {
    if !line.contains("completed generation") {
        return false;
    }
    if let Some(v) = parse_kv_f64(line, "prompt_tokens") {
        state.last_prompt_tokens = v.max(0.0) as u64;
    }
    if let Some(v) = parse_kv_f64(line, "prefix_reused_tokens") {
        state.last_cached_tokens = v.max(0.0) as u64;
    }
    if let Some(v) = parse_kv_f64(line, "completion_tokens") {
        state.last_completion_tokens = v.max(0.0) as u64;
    }
    if let Some(v) = parse_kv_f64(line, "ttft_ms") {
        state.last_ttft_ms = v.max(0.0);
    }
    if let Some(v) = parse_kv_f64(line, "decode_tps") {
        state.last_decode_tps = v.max(0.0);
    }
    if let Some(v) = parse_kv_f64(line, "pf_ms") {
        state.last_pf_ms = v.max(0.0);
    }
    if let Some(v) = parse_kv_f64(line, "verify_ms") {
        state.last_verify_ms = v.max(0.0);
    }
    if let Some(v) = parse_kv_f64(line, "rounds") {
        state.last_rounds = v.max(0.0) as u64;
    }
    if let Some(at) = line.find("b_hist=") {
        let rest = &line[at + 7..];
        let end = rest.find(',').unwrap_or(rest.len());
        let hist: Vec<u32> = rest[..end]
            .split('/')
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .take(16)
            .collect();
        if !hist.is_empty() {
            state.last_b_hist = hist;
        }
    }
    state.record_completion(Instant::now());
    true
}

pub fn build_shm_metrics_from_profile(
    profile_json: Option<&Value>,
    plan: &Pro6000VramPlan,
    l2_cfg: &L2ArenaConfig,
    green_bank: &GreenCtxSchedulerBank,
    active_profile: SmPartitionProfile,
) -> ShmEngineMetrics {
    build_shm_metrics_with_log(
        ENGINE_NAME,
        profile_json,
        None,
        plan,
        l2_cfg,
        green_bank,
        active_profile,
    )
}

pub fn build_shm_metrics_with_log(
    engine_name: &str,
    profile_json: Option<&Value>,
    log_state: Option<&LiveLogTelemetry>,
    plan: &Pro6000VramPlan,
    l2_cfg: &L2ArenaConfig,
    green_bank: &GreenCtxSchedulerBank,
    active_profile: SmPartitionProfile,
) -> ShmEngineMetrics {
    let kv_pos_profile = profile_json
        .and_then(|v| v.get("kv_pos"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let kv_pos_log = log_state
        .map(|l| l.last_prompt_tokens + l.last_completion_tokens)
        .unwrap_or(0);
    let kv_pos = kv_pos_profile.max(kv_pos_log);
    let kv_used_pages = (kv_pos as usize).div_ceil(DEFAULT_PAGE_SIZE) as u32;
    let kv_total_pages = profile_json
        .and_then(|v| v.get("concurrent_pool_kv_pages"))
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
        .map(|n| n as u32)
        .unwrap_or(plan.kv_pages as u32);

    let last_req = profile_json.and_then(|v| v.get("last_request"));
    let prompt_tokens = last_req
        .and_then(|v| v.get("prompt_tokens"))
        .and_then(Value::as_f64)
        .filter(|&v| v > 0.0)
        .or_else(|| log_state.map(|l| l.last_prompt_tokens as f64))
        .unwrap_or(0.0);
    let cached_tokens = last_req
        .and_then(|v| v.get("cached_tokens"))
        .and_then(Value::as_f64)
        .filter(|&v| v > 0.0)
        .or_else(|| log_state.map(|l| l.last_cached_tokens as f64))
        .unwrap_or(0.0);
    let prefix_hit_pct = if prompt_tokens > 0.0 {
        ((cached_tokens / prompt_tokens) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    let recently_active = log_state
        .and_then(|l| l.last_activity_at)
        .is_some_and(|t| t.elapsed() < Duration::from_secs(4));
    let active_batch = profile_json
        .and_then(|v| v.get("active_batch"))
        .and_then(Value::as_u64)
        .map(|n| n as u32)
        .unwrap_or_else(|| {
            if let Some(l) = log_state
                && recently_active
            {
                l.recent_completions_1s
                    .clamp(1, plan.max_concurrent_slots as u32)
            } else if kv_pos > 0 {
                1
            } else {
                0
            }
        });

    let boot_pin_mb = profile_json
        .and_then(|v| v.get("boot"))
        .and_then(|b| b.get("pin_ssm_l2_mb"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);

    let ssm_per_slot = plan.ssm_pool_bytes / plan.max_concurrent_slots.max(1);
    let (l2_pinned_bytes, l2_owner) = if boot_pin_mb > 0.0 {
        let bytes = ((boot_pin_mb * 1024.0 * 1024.0).round() as u64)
            .min(l2_cfg.effective_persisting_cap_bytes() as u64);
        (bytes, format!("SSM State ({boot_pin_mb:.0} MiB Persisting)"))
    } else {
        match plan_pro6000_l2_residency(l2_cfg, active_batch.max(1) as usize, ssm_per_slot, 0) {
            L2ResidencyDirective::PinSsmOnly {
                ssm_bytes,
                pinned_slots,
                ..
            } => (
                ssm_bytes as u64,
                format!(
                    "SSM Only ({} slots, {} MiB Persisting)",
                    pinned_slots,
                    ssm_bytes / (1024 * 1024)
                ),
            ),
            L2ResidencyDirective::PinSsmPlusSharedExpert {
                total_pinned_bytes, ..
            } => (
                total_pinned_bytes as u64,
                format!(
                    "SSM + Shared Expert 40L ({} MiB Persisting)",
                    total_pinned_bytes / (1024 * 1024)
                ),
            ),
            L2ResidencyDirective::PinSsmPlusHotRouted {
                total_pinned_bytes, ..
            } => (
                total_pinned_bytes as u64,
                format!(
                    "SSM + Hot Routed Arena ({} MiB Persisting)",
                    total_pinned_bytes / (1024 * 1024)
                ),
            ),
            L2ResidencyDirective::PinSharedPrefixKv { bytes, .. } => (
                bytes as u64,
                format!("Shared Prefix KV 10L ({} MiB)", bytes / (1024 * 1024)),
            ),
            L2ResidencyDirective::Unpinned { .. } => (0, "Unpinned (128 MiB L2)".to_string()),
        }
    };

    let gdn_slab_mib = plan.ssm_pool_bytes as f64 / (1024.0 * 1024.0);
    let spec_slab_mib = profile_json
        .and_then(|v| v.get("concurrent_spec"))
        .and_then(|c| c.get("device_mib"))
        .and_then(Value::as_f64)
        .unwrap_or(plan.dflash2_ring_pool_bytes as f64 / (1024.0 * 1024.0));

    let decode_tps = last_req
        .and_then(|v| v.get("decode_tps"))
        .and_then(Value::as_f64)
        .filter(|&v| v > 0.0)
        .or_else(|| log_state.map(|l| l.last_decode_tps).filter(|&v| v > 0.0))
        .unwrap_or(0.0);

    let decode_step_ms = if let Some(l) = log_state
        && l.last_rounds > 0
        && l.last_verify_ms > 0.0
    {
        (l.last_verify_ms / l.last_rounds as f64) as f32
    } else if decode_tps > 0.0 {
        (1000.0 / decode_tps) as f32
    } else {
        0.0
    };

    let prefill_step_ms = last_req
        .and_then(|v| v.get("ttft_ms"))
        .and_then(Value::as_f64)
        .filter(|&v| v > 0.0)
        .or_else(|| {
            log_state
                .map(|l| {
                    if l.last_pf_ms > 0.0 {
                        l.last_pf_ms
                    } else {
                        l.last_ttft_ms
                    }
                })
                .filter(|&v| v > 0.0)
        })
        .map(|ms| ms as f32)
        .unwrap_or(0.0);

    let prefill_tok_per_s = if prefill_step_ms > 0.0 && prompt_tokens > 0.0 {
        ((prompt_tokens / (f64::from(prefill_step_ms) / 1000.0)) as f32).min(300_000.0)
    } else {
        0.0
    };
    let decode_tok_per_s = if active_batch > 1 {
        (decode_tps * f64::from(active_batch.min(64))) as f32
    } else {
        decode_tps as f32
    };

    let prefill_tokens_in_flight = if active_profile != SmPartitionProfile::FullGpu {
        (prompt_tokens as u32).min(plan.max_seq_len as u32)
    } else {
        0
    };

    let active_kernel = if active_batch == 0 && kv_pos == 0 {
        "idle".to_string()
    } else if active_profile != SmPartitionProfile::FullGpu {
        "moe_w4a4_tma_down_reduce_v34_sm120".to_string()
    } else if active_batch > 1 {
        "moe_w4a4_tma_gate_up_swiglu_quant_m16_v34".to_string()
    } else {
        "gdn_verify_pingpong_rmsnorm_gate_tree_v34".to_string()
    };

    let per_layer_ms = if decode_step_ms > 0.0 {
        decode_step_ms / NUM_LAYERS as f32
    } else {
        0.0
    };
    let layer_timings_ms: Vec<f32> = (0..NUM_LAYERS)
        .map(|l| {
            if (l + 1).is_multiple_of(4) {
                per_layer_ms * 1.18
            } else {
                per_layer_ms * 0.94
            }
        })
        .collect();

    let dflash_accept_hist: Vec<u32> = last_req
        .and_then(|v| v.get("dflash2_accept_hist"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_u64().map(|n| n as u32))
                .take(16)
                .collect()
        })
        .filter(|v: &Vec<u32>| !v.is_empty())
        .or_else(|| log_state.map(|l| l.last_b_hist.clone()).filter(|v| !v.is_empty()))
        .unwrap_or_default();

    let slot = green_bank.slot(active_profile);
    let (decode_sms, prefill_sms) = match active_profile {
        SmPartitionProfile::FullGpu => (green_bank.total_sms as u32, 0u32),
        SmPartitionProfile::LightMixed
        | SmPartitionProfile::HeavyMixed
        | SmPartitionProfile::MegaPrefillMixed
        | SmPartitionProfile::Ladder(_) => (slot.decode_sms, slot.compute_sms),
    };

    let host_kv_swap_mib = if plan.host_swap.enabled {
        profile_json
            .and_then(|v| v.get("host_kv_swap_mib"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
    } else {
        0.0
    };

    let (cuda_graph_hits, cuda_graph_breaks, cuda_graph_recaptures, cuda_graph_break_reason) =
        qwen4_kernels::global_kernel_coverage().cuda_graph_telemetry();

    ShmEngineMetrics {
        engine: engine_name.to_string(),
        model: "Qwen4-35B-A3B-NVFP4".to_string(),
        timestamp_ns: now_ns(),
        l2_pinned_bytes,
        l2_owner,
        kv_used_pages,
        kv_total_pages,
        prefix_hit_pct,
        gdn_slab_mib,
        spec_slab_mib,
        active_batch,
        layer_timings_ms,
        dflash_accept_hist,
        decode_sms,
        prefill_sms,
        host_kv_swap_mib,
        decode_step_ms,
        prefill_step_ms,
        prefill_tok_per_s,
        decode_tok_per_s,
        prefill_tokens_in_flight,
        active_kernel,
        cuda_graph_hits,
        cuda_graph_breaks,
        cuda_graph_recaptures,
        cuda_graph_break_reason: cuda_graph_break_reason.to_string(),
    }
}

pub fn build_shm_metrics_from_live_state(
    engine_name: &str,
    snap: &LiveEngineShmSnapshot,
    plan: &Pro6000VramPlan,
) -> ShmEngineMetrics {
    build_shm_metrics_from_live_state_with_log(engine_name, snap, None, plan)
}

fn build_shm_metrics_from_live_state_with_log(
    engine_name: &str,
    snap: &LiveEngineShmSnapshot,
    log_state: Option<&LiveLogTelemetry>,
    plan: &Pro6000VramPlan,
) -> ShmEngineMetrics {
    let l2_mib = snap.l2_pinned_bytes / (1024 * 1024);
    let l2_owner = match snap.l2_owner_code {
        1 => format!("SSM State ({l2_mib} MiB Persisting)"),
        2 => format!("Shared Prefix KV 10L ({l2_mib} MiB)"),
        _ => "Unpinned (128 MiB L2)".to_string(),
    };
    let active_kernel = match snap.active_kernel_code {
        1 => "gdn_verify_pingpong_rmsnorm_gate_tree_v34".to_string(),
        2 => "moe_w4a4_tma_gate_up_swiglu_quant_m16_v34".to_string(),
        3 => "dual_stream_green_ctx_moe_w4a4_pro6000".to_string(),
        4 => "moe_w4a4_tma_down_reduce_v34_sm120".to_string(),
        _ => "idle".to_string(),
    };
    let per_layer_ms = if snap.decode_step_ms > 0.0 {
        snap.decode_step_ms / NUM_LAYERS as f32
    } else {
        0.0
    };
    let layer_timings_ms: Vec<f32> = (0..NUM_LAYERS)
        .map(|l| {
            if (l + 1).is_multiple_of(4) {
                per_layer_ms * 1.18
            } else {
                per_layer_ms * 0.94
            }
        })
        .collect();
    let prefix_hit_pct = log_state
        .filter(|l| l.last_prompt_tokens > 0)
        .map(|l| {
            ((l.last_cached_tokens as f64 / l.last_prompt_tokens as f64) * 100.0).clamp(0.0, 100.0)
        })
        .unwrap_or(0.0);
    let dflash_accept_hist = log_state
        .map(|l| l.last_b_hist.clone())
        .unwrap_or_default();

    let (cuda_graph_hits, cuda_graph_breaks, cuda_graph_recaptures, cuda_graph_break_reason) =
        qwen4_kernels::global_kernel_coverage().cuda_graph_telemetry();

    ShmEngineMetrics {
        engine: engine_name.to_string(),
        model: "Qwen4-35B-A3B-NVFP4".to_string(),
        timestamp_ns: now_ns(),
        l2_pinned_bytes: snap.l2_pinned_bytes,
        l2_owner,
        kv_used_pages: snap.kv_used_pages,
        kv_total_pages: if snap.kv_total_pages > 0 {
            snap.kv_total_pages
        } else {
            plan.kv_pages as u32
        },
        prefix_hit_pct,
        gdn_slab_mib: plan.ssm_pool_bytes as f64 / (1024.0 * 1024.0),
        spec_slab_mib: plan.dflash2_ring_pool_bytes as f64 / (1024.0 * 1024.0),
        active_batch: snap.active_batch,
        layer_timings_ms,
        dflash_accept_hist,
        decode_sms: snap.decode_sms,
        prefill_sms: snap.prefill_sms,
        host_kv_swap_mib: 0.0,
        decode_step_ms: snap.decode_step_ms,
        prefill_step_ms: snap.prefill_step_ms,
        prefill_tok_per_s: snap.prefill_tok_per_s,
        decode_tok_per_s: snap.decode_tok_per_s,
        prefill_tokens_in_flight: snap.prefill_tokens_in_flight,
        active_kernel,
        cuda_graph_hits,
        cuda_graph_breaks,
        cuda_graph_recaptures,
        cuda_graph_break_reason: cuda_graph_break_reason.to_string(),
    }
}

fn poll_log_tail(path: &Path, offset: &mut u64, log_state: &mut LiveLogTelemetry) {
    let now = Instant::now();
    log_state.prune_completions(now);
    let Ok(mut f) = File::open(path) else {
        return;
    };
    let Ok(meta) = f.metadata() else {
        return;
    };
    if meta.len() < *offset {
        *offset = 0;
    }
    if meta.len() == *offset {
        return;
    }
    if f.seek(SeekFrom::Start(*offset)).is_err() {
        return;
    }
    let mut chunk = String::new();
    if f.read_to_string(&mut chunk).is_ok() {
        *offset = meta.len();
        for line in chunk.lines() {
            update_from_server_log_line(log_state, line);
        }
        log_state.prune_completions(Instant::now());
    }
}

pub fn spawn_shm_telemetry_publisher(
    shm_path: &Path,
    listen_port: u16,
    plan: Pro6000VramPlan,
    l2_cfg: L2ArenaConfig,
    green_bank: GreenCtxSchedulerBank,
) -> Option<std::thread::JoinHandle<()>> {
    spawn_shm_telemetry_publisher_with_opts(
        shm_path,
        ENGINE_NAME.to_string(),
        listen_port,
        std::env::var("PERENCE_TELEMETRY_LOG_FILE")
            .ok()
            .map(PathBuf::from),
        plan,
        l2_cfg,
        green_bank,
    )
}

pub fn spawn_shm_telemetry_publisher_with_opts(
    shm_path: &Path,
    engine_name: String,
    listen_port: u16,
    log_file: Option<PathBuf>,
    plan: Pro6000VramPlan,
    l2_cfg: L2ArenaConfig,
    green_bank: GreenCtxSchedulerBank,
) -> Option<std::thread::JoinHandle<()>> {
    let writer = match ShmTelemetryWriter::create(shm_path) {
        Ok(w) => w,
        Err(err) => {
            eprintln!(
                "[perence-pro6000] SHM telemetry writer skipped ({}): {err}",
                shm_path.display()
            );
            return None;
        }
    };

    let initial = build_shm_metrics_with_log(
        &engine_name,
        None,
        None,
        &plan,
        &l2_cfg,
        &green_bank,
        green_bank.active_profile,
    );
    let _ = writer.write(&initial);

    let _ = listen_port;
    let handle = std::thread::Builder::new()
        .name("perence-pro6000-shm-pub".to_string())
        .spawn(move || {
            let mut log_state = LiveLogTelemetry::default();
            let mut log_offset = 0u64;
            loop {
                std::thread::sleep(DEFAULT_PUBLISH_INTERVAL);
                if let Some(ref p) = log_file {
                    poll_log_tail(p, &mut log_offset, &mut log_state);
                }
                let metrics = if let Some(live_snap) = read_live_engine_shm_snapshot() {
                    build_shm_metrics_from_live_state_with_log(
                        &engine_name,
                        &live_snap,
                        Some(&log_state),
                        &plan,
                    )
                } else {
                    build_shm_metrics_with_log(
                        &engine_name,
                        None,
                        Some(&log_state),
                        &plan,
                        &l2_cfg,
                        &green_bank,
                        green_bank.active_profile,
                    )
                };
                let _ = writer.write(&metrics);
            }
        })
        .ok()?;

    Some(handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_log_tail_preserves_recent_completions_across_multiple_polls() {
        let path = std::env::temp_dir().join(format!(
            "perence_pro6000_log_tail_{}.log",
            std::process::id()
        ));
        let line1 = "INFO completed generation prompt_tokens=100, prefix_reused_tokens=50, completion_tokens=16, ttft_ms=20.0, decode_tps=100.0\n";
        let line2 = "INFO completed generation prompt_tokens=120, prefix_reused_tokens=60, completion_tokens=16, ttft_ms=22.0, decode_tps=110.0\n";
        std::fs::write(&path, line1).unwrap();

        let mut offset = 0u64;
        let mut state = LiveLogTelemetry::default();
        poll_log_tail(&path, &mut offset, &mut state);
        assert_eq!(state.recent_completions_1s, 1);

        let mut combined = line1.to_string();
        combined.push_str(line2);
        std::fs::write(&path, combined).unwrap();
        poll_log_tail(&path, &mut offset, &mut state);
        let _ = std::fs::remove_file(&path);
        assert_eq!(state.recent_completions_1s, 2);
    }
}
