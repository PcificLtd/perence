use crate::config::PUBLIC_SEED;
use crate::metrics::empirical_quantile;
use crate::telemetry::{redact_string, run_command_with_timeout};
use crate::workloads::{
    check_prose_length, custom_prose, passage, prose_sha256, render_procedural_chart_png,
    DeterministicRng,
};
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use bytes::Bytes;
use clap::ValueEnum;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::{Method, Request, Uri};
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio::time::timeout;

pub const DEFAULT_SECTOR_BUDGET_SECS: u64 = 3300;
pub const VISION_MIN_COMPLETION_TOKENS: u32 = 256;
const STALL_GAP_MS: f64 = 250.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum GpuProfile {
    V6e,
    A100,
    Pro6000,
    #[value(name = "rtx5090", alias = "5090")]
    Rtx5090,
    Spark,
}

impl GpuProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::V6e => "v6e",
            Self::A100 => "a100",
            Self::Pro6000 => "pro6000",
            Self::Rtx5090 => "rtx5090",
            Self::Spark => "spark",
        }
    }

    pub fn concurrency_ladder(&self) -> Vec<usize> {
        match self {
            Self::V6e | Self::A100 | Self::Pro6000 => vec![1, 2, 4, 8, 16, 32, 64],
            Self::Rtx5090 => vec![1, 2, 4, 8, 16, 32],
            Self::Spark => vec![1, 2, 4, 8, 16, 32],
        }
    }

    pub fn long_context_ladder(&self) -> Vec<usize> {
        match self {
            Self::V6e => vec![32_768, 131_072, 262_016],
            Self::A100 | Self::Pro6000 => vec![32_768, 131_072, 262_144, 524_288, 1_048_576],
            Self::Rtx5090 => vec![32_768, 131_072, 262_144],
            Self::Spark => vec![32_768, 131_072],
        }
    }

    pub fn peak_bw_range_gb_s(&self) -> (f64, f64) {
        match self {
            Self::V6e => (1638.0, 1638.0),
            Self::A100 => (2039.0, 2039.0),
            Self::Pro6000 => (1600.0, 1792.0),
            Self::Rtx5090 => (1792.0, 1792.0),
            Self::Spark => (273.0, 273.0),
        }
    }

    pub fn peak_bw_gb_s(&self) -> f64 {
        self.peak_bw_range_gb_s().1
    }

    pub fn vram_gib(&self) -> u32 {
        match self {
            Self::A100 => 80,
            Self::Pro6000 => 96,
            Self::V6e | Self::Rtx5090 => 32,
            Self::Spark => 128,
        }
    }

    pub fn default_active_weight_gb(&self) -> f64 {
        match self {
            Self::V6e => 30.719304944,
            Self::A100 => 3.734163992,
            Self::Pro6000 | Self::Rtx5090 | Self::Spark => 2.4,
        }
    }
}

pub fn default_active_weight_gb_for(gpu: GpuProfile, model: &str) -> (f64, &'static str) {
    let lower = model.to_ascii_lowercase();
    if lower.contains("qwen4") && lower.contains("int8") {
        (3.734163992, "model_default")
    } else if lower.contains("qwen4") {
        (2.4, "model_default")
    } else if lower.contains("nemochonk") || lower.contains("nano-95b") || lower.contains("nano-5") {
        (4.6, "model_default")
    } else {
        (gpu.default_active_weight_gb(), "gpu_default")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum SectorId {
    ColdBoot,
    CodingCache,
    SingleStream,
    Concurrency,
    LongContext,
    Speculative,
    StructuredVision,
}

const ALL_SECTORS: [SectorId; 7] = [
    SectorId::ColdBoot,
    SectorId::CodingCache,
    SectorId::SingleStream,
    SectorId::Concurrency,
    SectorId::LongContext,
    SectorId::Speculative,
    SectorId::StructuredVision,
];

impl SectorId {
    pub fn all() -> &'static [SectorId] {
        &ALL_SECTORS
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ColdBoot => "cold-boot",
            Self::CodingCache => "coding-cache",
            Self::SingleStream => "single-stream",
            Self::Concurrency => "concurrency",
            Self::LongContext => "long-context",
            Self::Speculative => "speculative",
            Self::StructuredVision => "structured-vision",
        }
    }

    pub fn parse_one(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cold-boot" | "cold_boot" => Ok(Self::ColdBoot),
            "coding-cache" | "coding_cache" => Ok(Self::CodingCache),
            "single-stream" | "single_stream" | "c1" => Ok(Self::SingleStream),
            "concurrency" | "conc" => Ok(Self::Concurrency),
            "long-context" | "long_context" | "cliff" => Ok(Self::LongContext),
            "speculative" | "mtp" | "dflash2" => Ok(Self::Speculative),
            "structured-vision" | "structured_vision" | "json-vision" => {
                Ok(Self::StructuredVision)
            }
            other => bail!(
                "unknown sector '{other}'; expected one of: all, cold-boot, coding-cache, single-stream, concurrency, long-context, speculative, structured-vision"
            ),
        }
    }

    pub fn parse_list(raw: &str) -> Result<Vec<Self>> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
            return Ok(ALL_SECTORS.to_vec());
        }
        let mut out = Vec::new();
        for part in trimmed.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if p.eq_ignore_ascii_case("all") {
                return Ok(ALL_SECTORS.to_vec());
            }
            let id = Self::parse_one(p)?;
            if !out.contains(&id) {
                out.push(id);
            }
        }
        if out.is_empty() {
            Ok(ALL_SECTORS.to_vec())
        } else {
            Ok(out)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SectorStatus {
    Pass,
    Degraded,
    Fail,
    Skipped,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RooflineMetrics {
    pub active_weight_gb: f64,
    pub kv_bytes_gb: f64,
    pub decode_tps: f64,
    pub peak_bw_gb_s: f64,
    pub effective_bw_gb_s: f64,
    pub roofline_pct: f64,
    pub roofline_exceeds_peak: bool,
}

pub fn validate_kv_cache_policy(raw: &str) -> Result<String> {
    let norm = raw.trim().to_ascii_lowercase();
    match norm.as_str() {
        "fp8" | "fp8e4m3" | "fp8_e4m3" => Ok("fp8".to_string()),
        "bf16" => Ok("bf16".to_string()),
        other => bail!(
            "forbidden kv_cache_dtype '{other}': only 'fp8' (FP8 E4M3) or 'bf16' are allowed; 4-bit KV cache is prohibited"
        ),
    }
}

pub fn compute_bandwidth_roofline(
    active_weight_gb: f64,
    decode_tps: f64,
    kv_bytes_gb: f64,
    peak_bw_gb_s: f64,
) -> RooflineMetrics {
    let bytes_per_tok_gb = (active_weight_gb + kv_bytes_gb).max(0.0);
    let effective_bw_gb_s = (bytes_per_tok_gb * decode_tps.max(0.0)).max(0.0);
    let roofline_pct = if peak_bw_gb_s > 0.0 {
        (effective_bw_gb_s / peak_bw_gb_s) * 100.0
    } else {
        0.0
    };
    let roofline_exceeds_peak = roofline_pct > 100.0;
    RooflineMetrics {
        active_weight_gb,
        kv_bytes_gb,
        decode_tps,
        peak_bw_gb_s,
        effective_bw_gb_s,
        roofline_pct,
        roofline_exceeds_peak,
    }
}

fn quantile_opt(values: &[f64], p: f64) -> Option<f64> {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    Some(empirical_quantile(&sorted, p))
}

fn format_metrics_json_line_inner(pairs: &[(&str, f64)]) -> String {
    let mut map = serde_json::Map::new();
    for (k, v) in pairs {
        if v.is_finite()
            && let Some(num) = serde_json::Number::from_f64(*v)
        {
            map.insert((*k).to_string(), Value::Number(num));
        }
    }
    format!("PERENCE_METRICS_JSON:{}", Value::Object(map))
}

pub fn format_metrics_json_line(pairs: &[(&str, f64)]) -> String {
    format_metrics_json_line_inner(pairs)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectorPlanStep {
    pub sector: String,
    pub estimated_secs: u64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectorPlan {
    pub gpu: String,
    pub vram_gib: u32,
    pub peak_bw_range_gb_s: (f64, f64),
    pub concurrency_ladder: Vec<usize>,
    pub long_context_ladder: Vec<usize>,
    pub kv_cache_policy: String,
    pub steps: Vec<SectorPlanStep>,
    pub total_estimated_secs: u64,
}

impl SectorPlan {
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Sector Attack Plan (gpu={}, vram={} GiB, peak_bw={:.0}..{:.0} GB/s, kv_policy={})\n",
            self.gpu,
            self.vram_gib,
            self.peak_bw_range_gb_s.0,
            self.peak_bw_range_gb_s.1,
            self.kv_cache_policy
        ));
        out.push_str(&format!(
            "Concurrency ladder: {:?}\nLong-context ladder: {:?}\n",
            self.concurrency_ladder, self.long_context_ladder
        ));
        out.push_str("Sector            | Est (s) | Detail\n");
        out.push_str("------------------|---------|-------\n");
        for s in &self.steps {
            out.push_str(&format!(
                "{:<17} | {:>7} | {}\n",
                s.sector, s.estimated_secs, s.detail
            ));
        }
        out.push_str(&format!(
            "TOTAL: {} s ({:.1} min)\n",
            self.total_estimated_secs,
            self.total_estimated_secs as f64 / 60.0
        ));
        out
    }
}

pub fn build_sector_plan(
    gpu: GpuProfile,
    max_concurrency: Option<usize>,
    context_override: Option<&[usize]>,
) -> SectorPlan {
    let conc: Vec<usize> = gpu
        .concurrency_ladder()
        .into_iter()
        .filter(|&c| max_concurrency.is_none_or(|m| c <= m))
        .collect();
    let ctx: Vec<usize> = context_override
        .map(|s| s.to_vec())
        .unwrap_or_else(|| gpu.long_context_ladder());
    let steps = vec![
        SectorPlanStep {
            sector: SectorId::ColdBoot.as_str().to_string(),
            estimated_secs: 120,
            detail: "Cold binary load (.q4bin/.ncbin/.mgbin), DMA GB/s, cold TTFT, warm checkpoint hit".to_string(),
        },
        SectorPlanStep {
            sector: SectorId::CodingCache.as_str().to_string(),
            estimated_secs: 90,
            detail: "Multi-turn repo edits (99% prefix hit), mid-prompt rollback, effort toggle, json_schema suffix".to_string(),
        },
        SectorPlanStep {
            sector: SectorId::SingleStream.as_str().to_string(),
            estimated_secs: 90,
            detail: "Raw C=1 TPS/TTFT/ITL plus effective GDDR7/HBM bandwidth roofline %".to_string(),
        },
        SectorPlanStep {
            sector: SectorId::Concurrency.as_str().to_string(),
            estimated_secs: match gpu {
                GpuProfile::V6e | GpuProfile::A100 | GpuProfile::Pro6000 => 150,
                GpuProfile::Rtx5090 | GpuProfile::Spark => 120,
            },
            detail: format!("Concurrency sweep {:?} plus mixed prefill/decode starvation", conc),
        },
        SectorPlanStep {
            sector: SectorId::LongContext.as_str().to_string(),
            estimated_secs: match gpu {
                GpuProfile::V6e | GpuProfile::A100 | GpuProfile::Pro6000 => 210,
                GpuProfile::Rtx5090 => 150,
                GpuProfile::Spark => 120,
            },
            detail: format!("Long-context cliff attack {:?}", ctx),
        },
        SectorPlanStep {
            sector: SectorId::Speculative.as_str().to_string(),
            estimated_secs: 90,
            detail: "MTP/DFlash2 acceptance rate, draft-head bandwidth, speedup vs plain decode".to_string(),
        },
        SectorPlanStep {
            sector: SectorId::StructuredVision.as_str().to_string(),
            estimated_secs: 90,
            detail: "Strict json_schema lookahead speedup plus procedural PNG chart vision latency".to_string(),
        },
    ];
    let total_estimated_secs = steps.iter().map(|s| s.estimated_secs).sum();
    SectorPlan {
        gpu: gpu.as_str().to_string(),
        vram_gib: gpu.vram_gib(),
        peak_bw_range_gb_s: gpu.peak_bw_range_gb_s(),
        concurrency_ladder: conc,
        long_context_ladder: ctx,
        kv_cache_policy: "fp8".to_string(),
        steps,
        total_estimated_secs,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectorRunConfig {
    pub base_url: String,
    pub model: String,
    pub engine_label: String,
    pub gpu: GpuProfile,
    pub sectors: Vec<SectorId>,
    pub seed: u64,
    pub kv_cache_dtype: String,
    pub out_dir: PathBuf,
    pub weights_file: Option<PathBuf>,
    pub weights_bytes_override: Option<u64>,
    pub boot_cmd: Option<String>,
    pub warm_boot_cmd: Option<String>,
    pub ready_timeout_secs: u64,
    pub plain_base_url: Option<String>,
    pub plain_json_base_url: Option<String>,
    pub coding_file: Option<PathBuf>,
    pub coding_prefix_tokens: usize,
    pub coding_turns: usize,
    pub c1_runs: usize,
    pub max_concurrency: Option<usize>,
    pub context_ladder_override: Option<Vec<usize>>,
    pub active_weight_gb: f64,
    pub active_weight_gb_source: String,
    pub draft_head_bytes: u64,
    pub json_runs: usize,
    pub vision_runs: usize,
    pub include_vision: bool,
    pub decode_peers: usize,
    pub mixed_prefill_tokens: usize,
    pub max_completion_tokens: u32,
    pub request_timeout_secs: u64,
}

impl SectorRunConfig {
    pub fn default_for(gpu: GpuProfile, base_url: &str, model: &str) -> Self {
        let (active_weight_gb, active_weight_gb_source) = default_active_weight_gb_for(gpu, model);
        Self {
            base_url: base_url.to_string(),
            model: model.to_string(),
            engine_label: format!("{}-{}", model, gpu.as_str()),
            gpu,
            sectors: ALL_SECTORS.to_vec(),
            seed: PUBLIC_SEED,
            kv_cache_dtype: "fp8".to_string(),
            out_dir: PathBuf::from("runs/sectors"),
            weights_file: None,
            weights_bytes_override: None,
            boot_cmd: None,
            warm_boot_cmd: None,
            ready_timeout_secs: 90,
            plain_base_url: None,
            plain_json_base_url: None,
            coding_file: None,
            coding_prefix_tokens: 4096,
            coding_turns: 8,
            c1_runs: 5,
            max_concurrency: None,
            context_ladder_override: None,
            active_weight_gb,
            active_weight_gb_source: active_weight_gb_source.to_string(),
            draft_head_bytes: 0,
            json_runs: 4,
            vision_runs: 3,
            include_vision: true,
            decode_peers: 2,
            mixed_prefill_tokens: 8192,
            max_completion_tokens: 128,
            request_timeout_secs: 180,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColdBootReport {
    pub status: SectorStatus,
    pub weight_file_bytes: u64,
    pub cold_boot_secs: Option<f64>,
    pub weight_load_gb_s: Option<f64>,
    pub first_token_cold_ms: Option<f64>,
    pub warm_restart_secs: Option<f64>,
    pub warm_ckpt_hit: bool,
    pub warm_speedup_x: Option<f64>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodingTurnSample {
    pub label: String,
    pub reasoning_effort: String,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub cache_hit_pct: f64,
    pub ttft_ms: f64,
    pub ok: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodingCacheReport {
    pub status: SectorStatus,
    pub prefix_tokens_target: usize,
    pub warm_prefix_hit_pct_p50: f64,
    pub warm_ttft_p50_ms: f64,
    pub rollback_hit_drop_pct: f64,
    pub rollback_recovery_hit_pct: f64,
    pub reasoning_toggle_hit_pct: f64,
    pub reasoning_toggle_ttft_delta_ms: f64,
    pub response_format_hit_pct: f64,
    pub response_format_schema_valid: bool,
    pub turns: Vec<CodingTurnSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleStreamReport {
    pub status: SectorStatus,
    pub runs_ok: usize,
    pub runs_total: usize,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p95_ms: f64,
    pub decode_tps_p50: f64,
    pub decode_tps_mean: f64,
    pub effective_bw_gb_s: f64,
    pub peak_bw_gb_s: f64,
    pub peak_bw_range_gb_s: (f64, f64),
    pub roofline_pct: f64,
    pub roofline_exceeds_peak: bool,
    pub roofline_warning: Option<String>,
    pub active_weight_gb: f64,
    pub active_weight_gb_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConcurrencyLevelResult {
    pub concurrency: usize,
    pub ok_count: usize,
    pub error_count: usize,
    pub aggregate_tps: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p95_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixedStarvationReport {
    pub decode_peers: usize,
    pub prefill_tokens: usize,
    pub baseline_itl_p95_ms: f64,
    pub mixed_itl_p95_ms: f64,
    pub itl_inflation_ratio: f64,
    pub max_stall_ms: f64,
    pub verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConcurrencyReport {
    pub status: SectorStatus,
    pub levels: Vec<ConcurrencyLevelResult>,
    pub mixed_starvation: Option<MixedStarvationReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongContextRung {
    pub target_tokens: usize,
    pub calibrated_tokens: usize,
    pub outcome: String,
    pub ttft_ms: Option<f64>,
    pub ttft_per_1k_ms: Option<f64>,
    pub decode_tps: Option<f64>,
    pub needle_exact_match: Option<bool>,
    pub cliff_detected: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongContextReport {
    pub status: SectorStatus,
    pub rungs: Vec<LongContextRung>,
    pub cliff_at_tokens: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculativeReport {
    pub status: SectorStatus,
    pub spec_tps: f64,
    pub plain_tps: Option<f64>,
    pub speedup_vs_plain: Option<f64>,
    pub accepted_tokens: Option<u64>,
    pub drafted_tokens: Option<u64>,
    pub acceptance_rate: Option<f64>,
    pub mean_accepted_per_step: Option<f64>,
    pub draft_steps: Option<u64>,
    pub draft_len: Option<u64>,
    pub draft_head_ms: Option<f64>,
    pub draft_head_bytes: u64,
    pub draft_head_bw_gb_s: Option<f64>,
    pub telemetry_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuredVisionReport {
    pub status: SectorStatus,
    pub json_runs_ok: usize,
    pub json_runs_total: usize,
    pub json_validity_pct: f64,
    pub json_ttft_p50_ms: Option<f64>,
    pub json_tps_p50: Option<f64>,
    pub plain_json_tps_p50: Option<f64>,
    pub lookahead_speedup_x: Option<f64>,
    pub vision_supported: bool,
    pub vision_runs_ok: usize,
    pub vision_runs_total: usize,
    pub vision_ttft_p50_ms: Option<f64>,
    pub vision_e2e_p50_ms: Option<f64>,
    pub vision_accuracy_pct: Option<f64>,
    pub vision_png_bytes: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectorSuiteReport {
    pub schema_version: String,
    pub gpu: String,
    pub model: String,
    pub engine_label: String,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prose_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coding_sha256: Option<String>,
    pub kv_cache_policy: String,
    pub allow_4bit_kv: bool,
    pub cold_boot: Option<ColdBootReport>,
    pub coding_cache: Option<CodingCacheReport>,
    pub single_stream: Option<SingleStreamReport>,
    pub concurrency: Option<ConcurrencyReport>,
    pub long_context: Option<LongContextReport>,
    pub speculative: Option<SpeculativeReport>,
    pub structured_vision: Option<StructuredVisionReport>,
    pub metrics_lines: Vec<String>,
}

#[derive(Debug, Clone)]
struct StreamOutcome {
    ok: bool,
    status_code: u16,
    error: Option<String>,
    text: String,
    ttft_ms: f64,
    e2e_ms: f64,
    decode_tps: f64,
    itl_ms: Vec<f64>,
    max_gap_ms: f64,
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    accepted_pred_tokens: Option<u64>,
    rejected_pred_tokens: Option<u64>,
    header_accepted: Option<u64>,
    header_drafted: Option<u64>,
    header_acceptance_rate: Option<f64>,
    header_steps: Option<u64>,
    header_draft_len: Option<u64>,
    header_draft_head_ms: Option<f64>,
}

impl StreamOutcome {
    fn failed(status_code: u16, err: String, e2e_ms: f64) -> Self {
        Self {
            ok: false,
            status_code,
            error: Some(err),
            text: String::new(),
            ttft_ms: 0.0,
            e2e_ms,
            decode_tps: 0.0,
            itl_ms: Vec::new(),
            max_gap_ms: 0.0,
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            accepted_pred_tokens: None,
            rejected_pred_tokens: None,
            header_accepted: None,
            header_drafted: None,
            header_acceptance_rate: None,
            header_steps: None,
            header_draft_len: None,
            header_draft_head_ms: None,
        }
    }
}

fn parse_authority(base_url: &str) -> Result<(String, String)> {
    let uri: Uri = base_url
        .parse()
        .with_context(|| format!("invalid base URL '{base_url}'"))?;
    let host = uri
        .host()
        .ok_or_else(|| anyhow!("base URL missing host: {base_url}"))?
        .to_string();
    let port = uri.port_u16().unwrap_or(80);
    Ok((host.clone(), format!("{host}:{port}")))
}

async fn http_get_text(base_url: &str, path: &str, timeout_secs: u64) -> Result<(u16, String)> {
    let (host, authority) = parse_authority(base_url)?;
    let stream = timeout(
        Duration::from_secs(timeout_secs.min(10)),
        TcpStream::connect(&authority),
    )
    .await
    .map_err(|_| anyhow!("connect timeout to {authority}"))??;
    let _ = stream.set_nodelay(true);
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = Request::builder()
        .method(Method::GET)
        .uri(path)
        .header("host", host)
        .body(Full::new(Bytes::new()))?;
    let resp = timeout(
        Duration::from_secs(timeout_secs.min(10)),
        sender.send_request(req),
    )
    .await
    .map_err(|_| anyhow!("GET {path} timed out"))??;
    let status = resp.status().as_u16();
    let bytes = timeout(
        Duration::from_secs(timeout_secs.min(10)),
        resp.into_body().collect(),
    )
    .await
    .map_err(|_| anyhow!("GET {path} body timed out"))??
    .to_bytes();
    Ok((status, String::from_utf8_lossy(&bytes).into_owned()))
}

async fn wait_for_health(base_url: &str, timeout_secs: u64) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(1));
    while Instant::now() < deadline {
        for path in ["/health", "/ping", "/v1/models"] {
            if let Ok((code, _)) = http_get_text(base_url, path, 2).await
                && (200..300).contains(&code)
            {
                return Ok(());
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    bail!("server at {base_url} did not become healthy within {timeout_secs}s")
}

fn parse_header_u64(headers: &hyper::HeaderMap, name: &str) -> Option<u64> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
}

fn parse_header_f64(headers: &hyper::HeaderMap, name: &str) -> Option<f64> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

async fn send_sse_chat(
    base_url: &str,
    body_json: &Value,
    timeout_secs: u64,
) -> StreamOutcome {
    let t0 = Instant::now();
    let Ok((host, authority)) = parse_authority(base_url) else {
        return StreamOutcome::failed(0, format!("invalid URL: {base_url}"), 0.0);
    };
    let payload = match serde_json::to_vec(body_json) {
        Ok(b) => b,
        Err(e) => return StreamOutcome::failed(0, e.to_string(), 0.0),
    };
    let stream = match timeout(Duration::from_secs(10), TcpStream::connect(&authority)).await {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            return StreamOutcome::failed(0, e.to_string(), t0.elapsed().as_secs_f64() * 1000.0);
        }
        Err(_) => {
            return StreamOutcome::failed(
                0,
                "tcp connect timeout".to_string(),
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
    };
    let _ = stream.set_nodelay(true);
    let io = TokioIo::new(stream);
    let (mut sender, conn) = match http1::handshake(io).await {
        Ok(p) => p,
        Err(e) => {
            return StreamOutcome::failed(0, e.to_string(), t0.elapsed().as_secs_f64() * 1000.0);
        }
    };
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = match Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("host", host)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(payload)))
    {
        Ok(r) => r,
        Err(e) => {
            return StreamOutcome::failed(0, e.to_string(), t0.elapsed().as_secs_f64() * 1000.0);
        }
    };

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(1));
    let rem = deadline.saturating_duration_since(Instant::now());
    let resp = match timeout(rem, sender.send_request(req)).await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            return StreamOutcome::failed(0, e.to_string(), t0.elapsed().as_secs_f64() * 1000.0);
        }
        Err(_) => {
            return StreamOutcome::failed(
                0,
                "response header timeout".to_string(),
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
    };
    let status_code = resp.status().as_u16();
    let header_accepted = parse_header_u64(resp.headers(), "x-spec-accepted-tokens");
    let header_drafted = parse_header_u64(resp.headers(), "x-spec-drafted-tokens");
    let header_acceptance_rate = parse_header_f64(resp.headers(), "x-spec-acceptance-rate");
    let header_steps = parse_header_u64(resp.headers(), "x-spec-steps");
    let header_draft_len = parse_header_u64(resp.headers(), "x-spec-draft-len");
    let header_draft_head_ms = parse_header_f64(resp.headers(), "x-spec-draft-head-ms");

    if !(200..300).contains(&status_code) {
        let err_bytes = timeout(Duration::from_secs(5), resp.into_body().collect())
            .await
            .ok()
            .and_then(|r| r.ok())
            .map(|b| b.to_bytes())
            .unwrap_or_default();
        let err_msg = String::from_utf8_lossy(&err_bytes).trim().to_string();
        return StreamOutcome::failed(
            status_code,
            if err_msg.is_empty() {
                format!("HTTP {status_code}")
            } else {
                err_msg
            },
            t0.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let mut body = resp.into_body();
    let mut buf = String::new();
    let mut text = String::new();
    let mut first_token_at: Option<Instant> = None;
    let mut last_chunk_at: Option<Instant> = None;
    let mut itl_ms = Vec::new();
    let mut max_gap_ms = 0.0f64;
    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;
    let mut cached_tokens = 0u64;
    let mut accepted_pred_tokens = None;
    let mut rejected_pred_tokens = None;
    let mut content_events = 0u64;

    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return StreamOutcome::failed(
                status_code,
                "stream timeout".to_string(),
                t0.elapsed().as_secs_f64() * 1000.0,
            );
        }
        let next_frame = match timeout(rem, body.frame()).await {
            Ok(Some(Ok(f))) => f,
            Ok(Some(Err(e))) => {
                return StreamOutcome::failed(
                    status_code,
                    e.to_string(),
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
            }
            Ok(None) => break,
            Err(_) => {
                return StreamOutcome::failed(
                    status_code,
                    "stream read timeout".to_string(),
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
            }
        };
        let Ok(data) = next_frame.into_data() else {
            continue;
        };
        buf.push_str(&String::from_utf8_lossy(&data));
        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim_end_matches('\r').to_string();
            buf.drain(..=pos);
            let Some(rest) = line.strip_prefix("data:") else {
                continue;
            };
            let trimmed = rest.trim();
            if trimmed.is_empty() || trimmed == "[DONE]" {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if let Some(usage) = val.get("usage").and_then(|u| u.as_object()) {
                if let Some(pt) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
                    prompt_tokens = pt;
                }
                if let Some(ct) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
                    completion_tokens = ct;
                }
                if let Some(c) = usage
                    .get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|v| v.as_u64())
                    .or_else(|| {
                        usage
                            .get("input_tokens_details")
                            .and_then(|d| d.get("cached_tokens"))
                            .and_then(|v| v.as_u64())
                    })
                {
                    cached_tokens = c;
                }
                if let Some(details) = usage
                    .get("completion_tokens_details")
                    .and_then(|d| d.as_object())
                {
                    if let Some(a) = details
                        .get("accepted_prediction_tokens")
                        .and_then(|v| v.as_u64())
                    {
                        accepted_pred_tokens = Some(a);
                    }
                    if let Some(r) = details
                        .get("rejected_prediction_tokens")
                        .and_then(|v| v.as_u64())
                    {
                        rejected_pred_tokens = Some(r);
                    }
                }
            }
            if let Some(delta) = val
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c0| c0.get("delta"))
            {
                let content_piece = delta.get("content").and_then(|v| v.as_str()).unwrap_or("");
                let reasoning_piece = delta
                    .get("reasoning_content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if !content_piece.is_empty() || !reasoning_piece.is_empty() {
                    let now = Instant::now();
                    if first_token_at.is_none() {
                        first_token_at = Some(now);
                    }
                    if let Some(prev) = last_chunk_at {
                        let gap = now.saturating_duration_since(prev).as_secs_f64() * 1000.0;
                        itl_ms.push(gap);
                        if gap > max_gap_ms {
                            max_gap_ms = gap;
                        }
                    }
                    last_chunk_at = Some(now);
                    content_events += 1;
                    text.push_str(content_piece);
                }
            }
        }
    }

    let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = first_token_at
        .map(|ft| ft.saturating_duration_since(t0).as_secs_f64() * 1000.0)
        .unwrap_or(e2e_ms);
    let eff_completion = if completion_tokens > 0 {
        completion_tokens
    } else {
        content_events
    };
    let decode_secs = match (first_token_at, last_chunk_at) {
        (Some(ft), Some(lt)) if lt > ft => lt.saturating_duration_since(ft).as_secs_f64(),
        _ => (e2e_ms / 1000.0).max(0.001),
    };
    let decode_tps = if eff_completion > 0 && decode_secs > 0.0 {
        eff_completion as f64 / decode_secs
    } else {
        0.0
    };
    if prompt_tokens == 0 {
        prompt_tokens = 1;
    }

    StreamOutcome {
        ok: true,
        status_code,
        error: None,
        text,
        ttft_ms,
        e2e_ms,
        decode_tps,
        itl_ms,
        max_gap_ms,
        prompt_tokens,
        completion_tokens: eff_completion,
        cached_tokens,
        accepted_pred_tokens,
        rejected_pred_tokens,
        header_accepted,
        header_drafted,
        header_acceptance_rate,
        header_steps,
        header_draft_len,
        header_draft_head_ms,
    }
}

fn parse_boot_metrics_json(stdout: &str) -> (Option<bool>, Option<f64>, Option<f64>) {
    let mut ckpt_hit = None;
    let mut load_secs = None;
    let mut bw_gb_s = None;
    for line in stdout.lines().rev() {
        let t = line.trim();
        if !t.starts_with('{') || !t.ends_with('}') {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(t) else {
            continue;
        };
        if let Some(hit) = v.get("ckpt_hit").and_then(|x| x.as_bool()) {
            ckpt_hit = Some(hit);
        }
        if let Some(ls) = v.get("load_secs").and_then(|x| x.as_f64())
            && ls > 0.0
            && ls.is_finite()
        {
            load_secs = Some(ls);
        }
        if let Some(bw) = v
            .get("mmap_gb_s")
            .or_else(|| v.get("dma_gb_s"))
            .and_then(|x| x.as_f64())
            && bw > 0.0
            && bw.is_finite()
        {
            bw_gb_s = Some(bw);
        }
        if ckpt_hit.is_some() || load_secs.is_some() || bw_gb_s.is_some() {
            break;
        }
    }
    (ckpt_hit, load_secs, bw_gb_s)
}

fn make_prose(rng: &mut DeterministicRng, target_tokens: usize) -> String {
    const SENTENCES: [&str; 6] = [
        "Regional logistics teams review inventory balance across branch hubs every morning to preserve steady fulfillment capacity.",
        "Operations engineers inspect carrier arrival logs and adjust dock scheduling whenever route congestion shifts delivery windows.",
        "Finance controllers reconcile supplier invoices against approved schedules so unit costs remain transparent across quarterly reviews.",
        "Quality coordinators archive calibration checklists for sensor assemblies and power distribution units before shipping approval.",
        "Supply planners evaluate seasonal order velocity and stage buffer stock ahead of scheduled plant maintenance periods.",
        "Compliance analysts verify vendor documentation packets and audit records to keep procurement governance clear and repeatable.",
    ];
    let target_chars = target_tokens.saturating_mul(4);
    if let Some(text) = passage(rng, target_chars) {
        return text.to_owned();
    }
    let mut out = String::with_capacity(target_chars + 128);
    while out.len() < target_chars {
        let s = rng.choose(&SENTENCES);
        out.push_str(s);
        out.push(' ');
    }
    if out.len() > target_chars {
        let cut = (0..=target_chars)
            .rev()
            .find(|&i| out.is_char_boundary(i))
            .unwrap_or(target_chars);
        out.truncate(cut);
    }
    out
}

fn make_needle_prompt(
    rng: &mut DeterministicRng,
    target_tokens: usize,
    token: &str,
) -> (String, usize) {
    let overhead_tokens = 48usize;
    let body_tokens = target_tokens.saturating_sub(overhead_tokens).max(64);
    let half = body_tokens / 2;
    let (prefix, suffix) = if let Some(text) = passage(rng, body_tokens * 4) {
        let (a, b) = text.split_at(half * 4);
        (a.to_owned(), b.to_owned())
    } else {
        (
            make_prose(rng, half),
            make_prose(rng, body_tokens.saturating_sub(half)),
        )
    };
    let prompt = format!(
        "{prefix}\nAudit verification token is {token}.\n{suffix}\nReturn ONLY 'ANSWER: <token>'."
    );
    let calibrated = ((prompt.len() as f64) / 4.0).round().max(1.0) as usize;
    (prompt, calibrated)
}

fn strict_extraction_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["record_id", "region", "amount_usd", "compliant"],
        "properties": {
            "record_id": { "type": "string" },
            "region": { "type": "string" },
            "amount_usd": { "type": "number" },
            "compliant": { "type": "boolean" }
        }
    })
}

fn validate_strict_json(schema: &Value, raw: &str) -> bool {
    let trimmed = raw.trim();
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return false;
    };
    let Ok(validator) = jsonschema::validator_for(schema) else {
        return false;
    };
    validator.is_valid(&val)
}

async fn run_cold_boot(cfg: &SectorRunConfig) -> ColdBootReport {
    let mut notes = Vec::new();
    let weight_file_bytes = cfg
        .weights_bytes_override
        .or_else(|| {
            cfg.weights_file
                .as_ref()
                .and_then(|p| fs::metadata(p).ok().map(|m| m.len()))
        })
        .unwrap_or(0);

    let (cold_boot_secs, parsed_bw) = if let Some(ref cmd) = cfg.boot_cmd {
        let t0 = Instant::now();
        match run_command_with_timeout("sh", &["-c", cmd], Duration::from_secs(cfg.ready_timeout_secs)) {
            Ok(out) if out.status.success() => {
                let wall = t0.elapsed().as_secs_f64();
                let stdout = String::from_utf8_lossy(&out.stdout);
                let (_hit, load_secs, bw) = parse_boot_metrics_json(&stdout);
                (Some(load_secs.unwrap_or(wall)), bw)
            }
            Ok(out) => {
                notes.push(format!("boot_cmd exited {}", out.status));
                (None, None)
            }
            Err(e) => {
                notes.push(format!("boot_cmd failed: {e}"));
                (None, None)
            }
        }
    } else {
        notes.push("attach mode: boot_cmd omitted".to_string());
        (None, None)
    };

    let healthy = wait_for_health(&cfg.base_url, cfg.ready_timeout_secs).await;
    let first_token_cold_ms = if healthy.is_ok() {
        let req = json!({
            "model": cfg.model,
            "messages": [
                { "role": "system", "content": "Respond briefly." },
                { "role": "user", "content": "Cold boot readiness probe." }
            ],
            "reasoning_effort": "low",
            "max_completion_tokens": 16,
            "temperature": 0.0,
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        let out = send_sse_chat(&cfg.base_url, &req, cfg.request_timeout_secs).await;
        if out.ok {
            Some(out.ttft_ms)
        } else {
            notes.push(format!("cold probe failed: {:?}", out.error));
            None
        }
    } else {
        notes.push("server health check failed after cold boot".to_string());
        None
    };

    let weight_load_gb_s = parsed_bw.or_else(|| {
        let secs = cold_boot_secs?;
        if weight_file_bytes > 0 && secs > 0.0 {
            Some((weight_file_bytes as f64 / 1e9) / secs)
        } else {
            None
        }
    });

    let (warm_restart_secs, warm_ckpt_hit) = if let Some(ref wcmd) = cfg.warm_boot_cmd {
        let t0 = Instant::now();
        match run_command_with_timeout("sh", &["-c", wcmd], Duration::from_secs(cfg.ready_timeout_secs)) {
            Ok(out) if out.status.success() => {
                let wall = t0.elapsed().as_secs_f64();
                let stdout = String::from_utf8_lossy(&out.stdout);
                let (hit_opt, load_secs, _bw) = parse_boot_metrics_json(&stdout);
                let secs = load_secs.unwrap_or(wall);
                let hit = hit_opt.unwrap_or_else(|| {
                    cold_boot_secs.is_some_and(|c| secs < c * 0.85)
                });
                (Some(secs), hit)
            }
            Ok(out) => {
                notes.push(format!("warm_boot_cmd exited {}", out.status));
                (None, false)
            }
            Err(e) => {
                notes.push(format!("warm_boot_cmd failed: {e}"));
                (None, false)
            }
        }
    } else {
        (None, false)
    };

    let warm_speedup_x = match (cold_boot_secs, warm_restart_secs) {
        (Some(c), Some(w)) if c > 0.0 && w > 0.0 => Some(c / w),
        _ => None,
    };

    let status = if first_token_cold_ms.is_some() {
        SectorStatus::Pass
    } else {
        SectorStatus::Fail
    };

    ColdBootReport {
        status,
        weight_file_bytes,
        cold_boot_secs,
        weight_load_gb_s,
        first_token_cold_ms,
        warm_restart_secs,
        warm_ckpt_hit,
        warm_speedup_x,
        notes,
    }
}

async fn run_coding_cache(cfg: &SectorRunConfig, source: Option<String>) -> CodingCacheReport {
    let mut rng = DeterministicRng::from_domain(cfg.seed, "coding-cache", 0);
    let repo_body = source.unwrap_or_else(|| make_prose(&mut rng, cfg.coding_prefix_tokens));
    let system_prompt = "You are a senior repository engineer. Keep edits minimal and cite exact module names.";
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Applies a minimal patch to a workspace file.",
            "parameters": {
                "type": "object",
                "required": ["path", "diff"],
                "properties": {
                    "path": { "type": "string" },
                    "diff": { "type": "string" }
                }
            }
        }
    })];

    let mut turns = Vec::new();
    let mut warm_hits = Vec::new();
    let mut warm_ttfts = Vec::new();

    let base_prefix = format!("REPOSITORY_SNAPSHOT:\n{repo_body}\n");
    let turn_count = cfg.coding_turns.max(2);
    let mut last_warm_ttft = 0.0f64;

    for idx in 0..turn_count {
        let user_prompt = format!(
            "{base_prefix}Turn {idx}: Inspect module_{idx}.rs and propose a one-line fix."
        );
        let req = json!({
            "model": cfg.model,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_prompt }
            ],
            "tools": tools,
            "reasoning_effort": "low",
            "max_completion_tokens": 32,
            "temperature": 0.0,
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        let out = send_sse_chat(&cfg.base_url, &req, cfg.request_timeout_secs).await;
        let hit_pct = (out.cached_tokens as f64 / out.prompt_tokens.max(1) as f64) * 100.0;
        if idx > 0 && out.ok {
            warm_hits.push(hit_pct);
            warm_ttfts.push(out.ttft_ms);
            last_warm_ttft = out.ttft_ms;
        }
        turns.push(CodingTurnSample {
            label: format!("repo_turn_{idx}"),
            reasoning_effort: "low".to_string(),
            prompt_tokens: out.prompt_tokens,
            cached_tokens: out.cached_tokens,
            cache_hit_pct: hit_pct,
            ttft_ms: out.ttft_ms,
            ok: out.ok,
        });
    }

    let warm_prefix_hit_pct_p50 = quantile_opt(&warm_hits, 0.50).unwrap_or(0.0);
    let warm_ttft_p50_ms = quantile_opt(&warm_ttfts, 0.50).unwrap_or(0.0);

    let mid = base_prefix.len() / 2;
    let cut = (0..=mid)
        .rev()
        .find(|&i| base_prefix.is_char_boundary(i))
        .unwrap_or(0);
    let rollback_prompt = format!(
        "{}\nROLLED_BACK_LINE=true;\n{}\nTurn rollback: verify impact.",
        &base_prefix[..cut],
        &base_prefix[cut..]
    );
    let rb_req = json!({
        "model": cfg.model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": rollback_prompt }
        ],
        "tools": tools,
        "reasoning_effort": "low",
        "max_completion_tokens": 32,
        "temperature": 0.0,
        "stream": true,
        "stream_options": { "include_usage": true }
    });
    let rb_out = send_sse_chat(&cfg.base_url, &rb_req, cfg.request_timeout_secs).await;
    let rb_hit = (rb_out.cached_tokens as f64 / rb_out.prompt_tokens.max(1) as f64) * 100.0;
    let rollback_hit_drop_pct = (warm_prefix_hit_pct_p50 - rb_hit).max(0.0);
    turns.push(CodingTurnSample {
        label: "mid_prompt_rollback".to_string(),
        reasoning_effort: "low".to_string(),
        prompt_tokens: rb_out.prompt_tokens,
        cached_tokens: rb_out.cached_tokens,
        cache_hit_pct: rb_hit,
        ttft_ms: rb_out.ttft_ms,
        ok: rb_out.ok,
    });

    let rec_req = json!({
        "model": cfg.model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": format!("{base_prefix}Turn recover: continue after revert.") }
        ],
        "tools": tools,
        "reasoning_effort": "low",
        "max_completion_tokens": 32,
        "temperature": 0.0,
        "stream": true,
        "stream_options": { "include_usage": true }
    });
    let rec_out = send_sse_chat(&cfg.base_url, &rec_req, cfg.request_timeout_secs).await;
    let rollback_recovery_hit_pct =
        (rec_out.cached_tokens as f64 / rec_out.prompt_tokens.max(1) as f64) * 100.0;
    turns.push(CodingTurnSample {
        label: "rollback_recovery".to_string(),
        reasoning_effort: "low".to_string(),
        prompt_tokens: rec_out.prompt_tokens,
        cached_tokens: rec_out.cached_tokens,
        cache_hit_pct: rollback_recovery_hit_pct,
        ttft_ms: rec_out.ttft_ms,
        ok: rec_out.ok,
    });

    let toggle_req = json!({
        "model": cfg.model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": format!("{base_prefix}Turn effort_toggle: double check invariants.") }
        ],
        "tools": tools,
        "reasoning_effort": "medium",
        "max_completion_tokens": 32,
        "temperature": 0.0,
        "stream": true,
        "stream_options": { "include_usage": true }
    });
    let tog_out = send_sse_chat(&cfg.base_url, &toggle_req, cfg.request_timeout_secs).await;
    let reasoning_toggle_hit_pct =
        (tog_out.cached_tokens as f64 / tog_out.prompt_tokens.max(1) as f64) * 100.0;
    let reasoning_toggle_ttft_delta_ms = tog_out.ttft_ms - last_warm_ttft;
    turns.push(CodingTurnSample {
        label: "reasoning_effort_medium_toggle".to_string(),
        reasoning_effort: "medium".to_string(),
        prompt_tokens: tog_out.prompt_tokens,
        cached_tokens: tog_out.cached_tokens,
        cache_hit_pct: reasoning_toggle_hit_pct,
        ttft_ms: tog_out.ttft_ms,
        ok: tog_out.ok,
    });

    let schema = strict_extraction_schema();
    let rf_req = json!({
        "model": cfg.model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": format!("{base_prefix}Turn json_suffix: return summary JSON.") }
        ],
        "tools": tools,
        "reasoning_effort": "low",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "coding_audit",
                "strict": true,
                "schema": schema
            }
        },
        "max_completion_tokens": 64,
        "temperature": 0.0,
        "stream": true,
        "stream_options": { "include_usage": true }
    });
    let rf_out = send_sse_chat(&cfg.base_url, &rf_req, cfg.request_timeout_secs).await;
    let response_format_hit_pct =
        (rf_out.cached_tokens as f64 / rf_out.prompt_tokens.max(1) as f64) * 100.0;
    let response_format_schema_valid = rf_out.ok && validate_strict_json(&schema, &rf_out.text);
    turns.push(CodingTurnSample {
        label: "response_format_suffix".to_string(),
        reasoning_effort: "low".to_string(),
        prompt_tokens: rf_out.prompt_tokens,
        cached_tokens: rf_out.cached_tokens,
        cache_hit_pct: response_format_hit_pct,
        ttft_ms: rf_out.ttft_ms,
        ok: rf_out.ok,
    });

    let any_failed = turns.iter().any(|t| !t.ok);
    let status = if any_failed {
        SectorStatus::Fail
    } else if warm_prefix_hit_pct_p50 >= 90.0 && response_format_schema_valid {
        SectorStatus::Pass
    } else {
        SectorStatus::Degraded
    };

    CodingCacheReport {
        status,
        prefix_tokens_target: cfg.coding_prefix_tokens,
        warm_prefix_hit_pct_p50,
        warm_ttft_p50_ms,
        rollback_hit_drop_pct,
        rollback_recovery_hit_pct,
        reasoning_toggle_hit_pct,
        reasoning_toggle_ttft_delta_ms,
        response_format_hit_pct,
        response_format_schema_valid,
        turns,
    }
}

async fn run_single_stream(cfg: &SectorRunConfig) -> SingleStreamReport {
    let mut rng = DeterministicRng::from_domain(cfg.seed, "single-stream", 0);
    let n = cfg.c1_runs.max(1);
    let mut ttfts = Vec::new();
    let mut itls = Vec::new();
    let mut tps_vals = Vec::new();
    let mut ok_count = 0usize;

    for i in 0..n {
        let prompt = make_prose(&mut rng, 256);
        let req = json!({
            "model": cfg.model,
            "messages": [
                { "role": "system", "content": "Write a concise factual summary." },
                { "role": "user", "content": format!("Sample {i}: {prompt}") }
            ],
            "reasoning_effort": "low",
            "max_completion_tokens": cfg.max_completion_tokens,
            "temperature": 0.0,
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        let out = send_sse_chat(&cfg.base_url, &req, cfg.request_timeout_secs).await;
        if out.ok {
            ok_count += 1;
            ttfts.push(out.ttft_ms);
            tps_vals.push(out.decode_tps);
            itls.extend(out.itl_ms);
        }
    }

    let ttft_p50_ms = quantile_opt(&ttfts, 0.50).unwrap_or(0.0);
    let ttft_p95_ms = quantile_opt(&ttfts, 0.95).unwrap_or(ttft_p50_ms);
    let itl_p50_ms = quantile_opt(&itls, 0.50).unwrap_or(0.0);
    let itl_p95_ms = quantile_opt(&itls, 0.95).unwrap_or(itl_p50_ms);
    let decode_tps_p50 = quantile_opt(&tps_vals, 0.50).unwrap_or(0.0);
    let decode_tps_mean = if tps_vals.is_empty() {
        0.0
    } else {
        tps_vals.iter().sum::<f64>() / tps_vals.len() as f64
    };
    let roof = compute_bandwidth_roofline(
        cfg.active_weight_gb,
        decode_tps_p50,
        0.0,
        cfg.gpu.peak_bw_gb_s(),
    );
    let roofline_warning = roof.roofline_exceeds_peak.then(|| {
        let msg = format!(
            "c1_roofline_pct={:.1}% exceeds 100% of {:.0} GB/s peak (active_weight_gb={:.2} GB/tok, source={}); verify --active-weight-gb or speculative multi-token amortization",
            roof.roofline_pct,
            roof.peak_bw_gb_s,
            cfg.active_weight_gb,
            cfg.active_weight_gb_source
        );
        println!("WARNING: {msg}");
        msg
    });
    let status = if ok_count == n {
        SectorStatus::Pass
    } else if ok_count > 0 {
        SectorStatus::Degraded
    } else {
        SectorStatus::Fail
    };

    SingleStreamReport {
        status,
        runs_ok: ok_count,
        runs_total: n,
        ttft_p50_ms,
        ttft_p95_ms,
        itl_p50_ms,
        itl_p95_ms,
        decode_tps_p50,
        decode_tps_mean,
        effective_bw_gb_s: roof.effective_bw_gb_s,
        peak_bw_gb_s: roof.peak_bw_gb_s,
        peak_bw_range_gb_s: cfg.gpu.peak_bw_range_gb_s(),
        roofline_pct: roof.roofline_pct,
        roofline_exceeds_peak: roof.roofline_exceeds_peak,
        roofline_warning,
        active_weight_gb: cfg.active_weight_gb,
        active_weight_gb_source: cfg.active_weight_gb_source.clone(),
    }
}

async fn run_concurrency(cfg: &SectorRunConfig) -> ConcurrencyReport {
    let ladder: Vec<usize> = cfg
        .gpu
        .concurrency_ladder()
        .into_iter()
        .filter(|&c| cfg.max_concurrency.is_none_or(|m| c <= m))
        .collect();
    let mut levels = Vec::new();
    let mut any_error = false;
    let mut baseline_itl_p95 = 0.0f64;

    for c in ladder {
        let wall_start = Instant::now();
        let mut handles = Vec::with_capacity(c);
        for worker in 0..c {
            let url = cfg.base_url.clone();
            let model = cfg.model.clone();
            let max_toks = cfg.max_completion_tokens;
            let req_timeout = cfg.request_timeout_secs;
            let seed = cfg.seed;
            handles.push(tokio::spawn(async move {
                let mut rng = DeterministicRng::from_domain(seed, "concurrency", (c * 100 + worker) as u64);
                let prompt = make_prose(&mut rng, 192);
                let req = json!({
                    "model": model,
                    "messages": [
                        { "role": "system", "content": "Provide a clear operational note." },
                        { "role": "user", "content": format!("Worker {c}-{worker}: {prompt}") }
                    ],
                    "reasoning_effort": "low",
                    "max_completion_tokens": max_toks,
                    "temperature": 0.0,
                    "stream": true,
                    "stream_options": { "include_usage": true }
                });
                send_sse_chat(&url, &req, req_timeout).await
            }));
        }
        let mut ok_count = 0usize;
        let mut error_count = 0usize;
        let mut total_toks = 0u64;
        let mut ttfts = Vec::new();
        let mut itls = Vec::new();
        for h in handles {
            match h.await {
                Ok(out) if out.ok => {
                    ok_count += 1;
                    total_toks += out.completion_tokens;
                    ttfts.push(out.ttft_ms);
                    itls.extend(out.itl_ms);
                }
                _ => {
                    error_count += 1;
                    any_error = true;
                }
            }
        }
        let wall_secs = wall_start.elapsed().as_secs_f64().max(0.001);
        let ttft_p50_ms = quantile_opt(&ttfts, 0.50).unwrap_or(0.0);
        let ttft_p95_ms = quantile_opt(&ttfts, 0.95).unwrap_or(ttft_p50_ms);
        let itl_p50_ms = quantile_opt(&itls, 0.50).unwrap_or(0.0);
        let itl_p95_ms = quantile_opt(&itls, 0.95).unwrap_or(itl_p50_ms);
        if c == 1 && ok_count > 0 {
            baseline_itl_p95 = itl_p95_ms;
        }
        levels.push(ConcurrencyLevelResult {
            concurrency: c,
            ok_count,
            error_count,
            aggregate_tps: total_toks as f64 / wall_secs,
            ttft_p50_ms,
            ttft_p95_ms,
            itl_p50_ms,
            itl_p95_ms,
        });
    }

    let peers = cfg.decode_peers.max(1);
    let mut mixed_handles = Vec::new();
    for p in 0..peers {
        let url = cfg.base_url.clone();
        let model = cfg.model.clone();
        let max_toks = cfg.max_completion_tokens;
        let req_timeout = cfg.request_timeout_secs;
        let seed = cfg.seed;
        mixed_handles.push(tokio::spawn(async move {
            let mut rng = DeterministicRng::from_domain(seed, "mixed-decode", p as u64);
            let prompt = make_prose(&mut rng, 128);
            let req = json!({
                "model": model,
                "messages": [
                    { "role": "system", "content": "Respond with steady prose." },
                    { "role": "user", "content": format!("Peer {p}: {prompt}") }
                ],
                "reasoning_effort": "low",
                "max_completion_tokens": max_toks,
                "temperature": 0.0,
                "stream": true,
                "stream_options": { "include_usage": true }
            });
            (true, send_sse_chat(&url, &req, req_timeout).await)
        }));
    }
    let prefill_url = cfg.base_url.clone();
    let prefill_model = cfg.model.clone();
    let prefill_tokens = cfg.mixed_prefill_tokens;
    let prefill_timeout = cfg.request_timeout_secs;
    let prefill_seed = cfg.seed;
    mixed_handles.push(tokio::spawn(async move {
        let mut rng = DeterministicRng::from_domain(prefill_seed, "mixed-prefill", 0);
        let prompt = make_prose(&mut rng, prefill_tokens);
        let req = json!({
            "model": prefill_model,
            "messages": [
                { "role": "system", "content": "Summarize the briefing." },
                { "role": "user", "content": prompt }
            ],
            "reasoning_effort": "low",
            "max_completion_tokens": 16,
            "temperature": 0.0,
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        (false, send_sse_chat(&prefill_url, &req, prefill_timeout).await)
    }));

    let mut mixed_itls = Vec::new();
    let mut max_stall_ms = 0.0f64;
    for h in mixed_handles {
        if let Ok((is_peer, out)) = h.await
            && is_peer
            && out.ok
        {
            mixed_itls.extend(out.itl_ms);
            if out.max_gap_ms > max_stall_ms {
                max_stall_ms = out.max_gap_ms;
            }
        }
    }
    let mixed_itl_p95_ms = quantile_opt(&mixed_itls, 0.95).unwrap_or(0.0);
    let denom = baseline_itl_p95.max(0.1);
    let itl_inflation_ratio = mixed_itl_p95_ms / denom;
    let verdict = if max_stall_ms > STALL_GAP_MS || itl_inflation_ratio > 2.5 {
        "DEGRADED".to_string()
    } else {
        "PASS".to_string()
    };

    let status = if levels.is_empty() || levels.iter().all(|l| l.ok_count == 0) {
        SectorStatus::Fail
    } else if any_error || verdict == "DEGRADED" {
        SectorStatus::Degraded
    } else {
        SectorStatus::Pass
    };

    ConcurrencyReport {
        status,
        levels,
        mixed_starvation: Some(MixedStarvationReport {
            decode_peers: peers,
            prefill_tokens: cfg.mixed_prefill_tokens,
            baseline_itl_p95_ms: baseline_itl_p95,
            mixed_itl_p95_ms,
            itl_inflation_ratio,
            max_stall_ms,
            verdict,
        }),
    }
}

fn is_oom_or_context_limit(status_code: u16, msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    status_code == 400
        || status_code == 413
        || lower.contains("context length")
        || lower.contains("max_seq_len")
        || lower.contains("out of memory")
        || lower.contains("oom")
        || lower.contains("too long")
}

async fn run_long_context(cfg: &SectorRunConfig) -> LongContextReport {
    let ladder = cfg
        .context_ladder_override
        .clone()
        .unwrap_or_else(|| cfg.gpu.long_context_ladder());
    let mut rungs = Vec::new();
    let mut baseline_ttft_per_1k: Option<f64> = None;
    let mut cliff_at_tokens: Option<usize> = None;
    let mut any_ok = false;

    for (idx, &target_tokens) in ladder.iter().enumerate() {
        let mut rng = DeterministicRng::from_domain(cfg.seed, "long-context", target_tokens as u64);
        let token = format!("AUD-{}-{idx}", rng.gen_range_u64(1000, 9999));
        let (prompt, calibrated_tokens) = make_needle_prompt(&mut rng, target_tokens, &token);
        let req = json!({
            "model": cfg.model,
            "messages": [
                { "role": "system", "content": "Answer strictly from the supplied text." },
                { "role": "user", "content": prompt }
            ],
            "reasoning_effort": "medium",
            "max_completion_tokens": 32,
            "temperature": 0.0,
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        let out = send_sse_chat(&cfg.base_url, &req, cfg.request_timeout_secs).await;
        if out.ok {
            any_ok = true;
            let ttft_per_1k = out.ttft_ms / (calibrated_tokens as f64 / 1000.0).max(0.1);
            let cliff_detected = match baseline_ttft_per_1k {
                None => {
                    baseline_ttft_per_1k = Some(ttft_per_1k);
                    false
                }
                Some(base) => base > 0.0 && ttft_per_1k > base * 2.5,
            };
            if cliff_detected && cliff_at_tokens.is_none() {
                cliff_at_tokens = Some(target_tokens);
            }
            let needle_match = out.text.contains(&token);
            rungs.push(LongContextRung {
                target_tokens,
                calibrated_tokens,
                outcome: "ok".to_string(),
                ttft_ms: Some(out.ttft_ms),
                ttft_per_1k_ms: Some(ttft_per_1k),
                decode_tps: Some(out.decode_tps),
                needle_exact_match: Some(needle_match),
                cliff_detected,
                error: None,
            });
        } else {
            let err_str = out.error.unwrap_or_else(|| format!("HTTP {}", out.status_code));
            let outcome = if is_oom_or_context_limit(out.status_code, &err_str) {
                "rejected_or_oom"
            } else {
                "error"
            };
            rungs.push(LongContextRung {
                target_tokens,
                calibrated_tokens,
                outcome: outcome.to_string(),
                ttft_ms: None,
                ttft_per_1k_ms: None,
                decode_tps: None,
                needle_exact_match: Some(false),
                cliff_detected: false,
                error: Some(err_str),
            });
        }
    }

    let status = if !any_ok {
        SectorStatus::Fail
    } else if rungs.iter().any(|r| r.outcome != "ok" || r.cliff_detected) {
        SectorStatus::Degraded
    } else {
        SectorStatus::Pass
    };

    LongContextReport {
        status,
        rungs,
        cliff_at_tokens,
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ParsedSpecMetrics {
    pub accepted_tokens: Option<u64>,
    pub drafted_tokens: Option<u64>,
    pub acceptance_rate: Option<f64>,
    pub draft_steps: Option<u64>,
    pub draft_len: Option<u64>,
    pub draft_head_ms: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecDerivedMetrics {
    pub mean_accepted_per_step: Option<f64>,
    pub draft_head_bw_gb_s: Option<f64>,
}

pub fn compute_speculative_metrics(
    accepted_tokens: Option<u64>,
    acceptance_rate: Option<f64>,
    draft_steps: Option<u64>,
    draft_len: Option<u64>,
    draft_head_bytes: u64,
    draft_head_ms: Option<f64>,
) -> SpecDerivedMetrics {
    let mean_accepted_per_step = match (accepted_tokens, draft_steps) {
        (Some(a), Some(s)) if s > 0 => Some(a as f64 / s as f64),
        _ => match (acceptance_rate, draft_len) {
            (Some(r), Some(dl)) if r.is_finite() && dl > 0 => Some(r * dl as f64),
            _ => None,
        },
    };
    let draft_head_bw_gb_s = match (draft_steps, draft_head_ms) {
        (Some(s), Some(ms))
            if draft_head_bytes > 0 && s > 0 && ms.is_finite() && ms > 0.0 =>
        {
            let total_bytes_gb = (draft_head_bytes as f64 * s as f64) / 1e9;
            let total_secs = ms / 1000.0;
            Some(total_bytes_gb / total_secs)
        }
        _ => None,
    };
    SpecDerivedMetrics {
        mean_accepted_per_step,
        draft_head_bw_gb_s,
    }
}

pub fn parse_metrics_endpoint_spec(body: &str) -> ParsedSpecMetrics {
    let mut out = ParsedSpecMetrics::default();
    for line in body.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut parts = t.split_whitespace();
        let (Some(k), Some(v)) = (parts.next(), parts.next()) else {
            continue;
        };
        let kl = k.to_ascii_lowercase();
        if kl.contains("acceptance_rate") {
            out.acceptance_rate = v.parse::<f64>().ok().filter(|x| x.is_finite());
        } else if kl.contains("accepted_tokens") || kl.contains("mtp_accepted") {
            out.accepted_tokens = v.parse::<f64>().ok().map(|x| x.max(0.0) as u64);
        } else if kl.contains("drafted_tokens") {
            out.drafted_tokens = v.parse::<f64>().ok().map(|x| x.max(0.0) as u64);
        } else if kl.contains("draft_head_ms") {
            out.draft_head_ms = v
                .parse::<f64>()
                .ok()
                .filter(|x| x.is_finite() && *x > 0.0);
        } else if kl.contains("draft_len") {
            out.draft_len = v
                .parse::<f64>()
                .ok()
                .map(|x| x.max(0.0) as u64)
                .filter(|&x| x > 0);
        } else if kl.contains("spec_steps") || kl.contains("draft_steps") {
            out.draft_steps = v
                .parse::<f64>()
                .ok()
                .map(|x| x.max(0.0) as u64)
                .filter(|&x| x > 0);
        }
    }
    out
}

fn speculative_request(cfg: &SectorRunConfig, idx: usize) -> Value {
    let index = if custom_prose() { idx as u64 } else { 0 };
    let mut rng = DeterministicRng::from_domain(cfg.seed, "speculative", index);
    let prompt = make_prose(&mut rng, 256);
    json!({
        "model": cfg.model,
        "messages": [
            { "role": "system", "content": "Produce a detailed factual continuation." },
            { "role": "user", "content": prompt }
        ],
        "reasoning_effort": "low",
        "max_completion_tokens": cfg.max_completion_tokens,
        "temperature": 0.0,
        "stream": true,
        "stream_options": { "include_usage": true }
    })
}

async fn run_speculative(cfg: &SectorRunConfig) -> SpeculativeReport {
    let mut spec_tps_vals = Vec::new();
    let mut total_accepted = 0u64;
    let mut total_drafted = 0u64;
    let mut total_stepped_accepted = 0u64;
    let mut total_steps = 0u64;
    let mut total_timed_steps = 0u64;
    let mut total_draft_head_ms = 0.0f64;
    let mut header_draft_len = None;
    let mut header_rate = None;
    let mut source = "unavailable".to_string();

    for idx in 0..cfg.c1_runs.max(1) {
        let req = speculative_request(cfg, idx);
        let out = send_sse_chat(&cfg.base_url, &req, cfg.request_timeout_secs).await;
        if out.ok {
            spec_tps_vals.push(out.decode_tps);
            let req_accepted = if let (Some(a), Some(r)) =
                (out.accepted_pred_tokens, out.rejected_pred_tokens)
            {
                total_accepted += a;
                total_drafted += a + r;
                source = "usage_completion_tokens_details".to_string();
                Some(a)
            } else if let (Some(a), Some(d)) = (out.header_accepted, out.header_drafted) {
                total_accepted += a;
                total_drafted += d;
                source = "response_headers".to_string();
                Some(a)
            } else {
                out.accepted_pred_tokens.or(out.header_accepted)
            };
            if let Some(s) = out.header_steps.filter(|&v| v > 0) {
                if let Some(a) = req_accepted {
                    total_stepped_accepted += a;
                    total_steps += s;
                }
                if let Some(ms) = out.header_draft_head_ms.filter(|v| v.is_finite() && *v > 0.0) {
                    total_timed_steps += s;
                    total_draft_head_ms += ms;
                }
            }
            if header_draft_len.is_none() {
                header_draft_len = out.header_draft_len.filter(|&dl| dl > 0);
            }
            if header_rate.is_none() {
                header_rate = out.header_acceptance_rate;
            }
        }
    }

    let (
        accepted_tokens,
        drafted_tokens,
        acceptance_rate,
        step_accepted,
        draft_steps,
        timed_steps,
        draft_head_ms,
        draft_len,
    ) = if total_drafted > 0 || total_steps > 0 || total_timed_steps > 0 {
        (
            (total_drafted > 0).then_some(total_accepted),
            (total_drafted > 0).then_some(total_drafted),
            if total_drafted > 0 {
                Some(total_accepted as f64 / total_drafted as f64)
            } else {
                header_rate
            },
            (total_steps > 0).then_some(total_stepped_accepted),
            (total_steps > 0).then_some(total_steps),
            (total_timed_steps > 0).then_some(total_timed_steps),
            (total_timed_steps > 0).then_some(total_draft_head_ms),
            header_draft_len,
        )
    } else if let Ok((code, body)) = http_get_text(&cfg.base_url, "/metrics", 5).await
        && (200..300).contains(&code)
    {
        let parsed = parse_metrics_endpoint_spec(&body);
        if parsed.accepted_tokens.is_some()
            || parsed.drafted_tokens.is_some()
            || parsed.acceptance_rate.is_some()
            || parsed.draft_steps.is_some()
            || parsed.draft_len.is_some()
            || parsed.draft_head_ms.is_some()
        {
            source = "metrics_endpoint".to_string();
        }
        let eff_r = parsed.acceptance_rate.or_else(|| match (parsed.accepted_tokens, parsed.drafted_tokens) {
            (Some(av), Some(dv)) if dv > 0 => Some(av as f64 / dv as f64),
            _ => header_rate,
        });
        (
            parsed.accepted_tokens,
            parsed.drafted_tokens,
            eff_r,
            parsed.accepted_tokens,
            parsed.draft_steps,
            parsed.draft_steps,
            parsed.draft_head_ms,
            parsed.draft_len.or(header_draft_len),
        )
    } else {
        (None, None, header_rate, None, None, None, None, header_draft_len)
    };

    let spec_tps = quantile_opt(&spec_tps_vals, 0.50).unwrap_or(0.0);

    let plain_tps = if let Some(ref plain_url) = cfg.plain_base_url {
        let mut vals = Vec::new();
        for idx in 0..cfg.c1_runs.max(1) {
            let req = speculative_request(cfg, idx);
            let out = send_sse_chat(plain_url, &req, cfg.request_timeout_secs).await;
            if out.ok {
                vals.push(out.decode_tps);
            }
        }
        quantile_opt(&vals, 0.50)
    } else {
        None
    };

    let speedup_vs_plain = plain_tps.and_then(|p| (p > 0.0).then(|| spec_tps / p));
    let mean_accepted_per_step = compute_speculative_metrics(
        step_accepted,
        acceptance_rate,
        draft_steps,
        draft_len,
        0,
        None,
    )
    .mean_accepted_per_step;
    let draft_head_bw_gb_s = compute_speculative_metrics(
        None,
        None,
        timed_steps,
        None,
        cfg.draft_head_bytes,
        draft_head_ms,
    )
    .draft_head_bw_gb_s;

    let status = if spec_tps > 0.0 {
        SectorStatus::Pass
    } else {
        SectorStatus::Fail
    };

    SpeculativeReport {
        status,
        spec_tps,
        plain_tps,
        speedup_vs_plain,
        accepted_tokens,
        drafted_tokens,
        acceptance_rate,
        mean_accepted_per_step,
        draft_steps: draft_steps.or(timed_steps),
        draft_len,
        draft_head_ms,
        draft_head_bytes: cfg.draft_head_bytes,
        draft_head_bw_gb_s,
        telemetry_source: source,
    }
}

fn extraction_request(cfg: &SectorRunConfig, idx: usize) -> Value {
    let prompt = if custom_prose() {
        let mut rng = DeterministicRng::from_domain(cfg.seed, "extraction", idx as u64);
        let region = rng.choose(&["Northern", "Eastern", "Southern", "Western"]);
        let amount = rng.gen_range_u64(100, 10000) as f64 / 10.;
        let compliant = rng.gen_range_u64(0, 2) == 1;
        format!(
            "Extract record REC-{}, region {region}, amount_usd {amount}, compliant {compliant}.",
            1001 + idx
        )
    } else {
        "Extract record REC-1001, region Northern, amount_usd 420.5, compliant true.".into()
    };
    let schema = strict_extraction_schema();
    json!({
        "model": cfg.model,
        "messages": [
            { "role": "system", "content": "Return ONLY a valid JSON object matching the schema." },
            { "role": "user", "content": prompt }
        ],
        "reasoning_effort": "low",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "sector_extraction",
                "strict": true,
                "schema": schema
            }
        },
        "max_completion_tokens": 64,
        "temperature": 0.0,
        "stream": true,
        "stream_options": { "include_usage": true }
    })
}

async fn run_structured_vision(cfg: &SectorRunConfig) -> StructuredVisionReport {
    let schema = strict_extraction_schema();
    let jn = cfg.json_runs.max(1);
    let mut json_ok = 0usize;
    let mut json_ttfts = Vec::new();
    let mut json_tps = Vec::new();
    for idx in 0..jn {
        let json_req = extraction_request(cfg, idx);
        let out = send_sse_chat(&cfg.base_url, &json_req, cfg.request_timeout_secs).await;
        if out.ok {
            json_ttfts.push(out.ttft_ms);
            json_tps.push(out.decode_tps);
            if validate_strict_json(&schema, &out.text) {
                json_ok += 1;
            }
        }
    }
    let json_validity_pct = (json_ok as f64 / jn as f64) * 100.0;
    let json_ttft_p50_ms = quantile_opt(&json_ttfts, 0.50);
    let json_tps_p50 = quantile_opt(&json_tps, 0.50);

    let plain_json_tps_p50 = if let Some(ref plain_url) = cfg.plain_json_base_url {
        let mut vals = Vec::new();
        for idx in 0..jn {
            let json_req = extraction_request(cfg, idx);
            let out = send_sse_chat(plain_url, &json_req, cfg.request_timeout_secs).await;
            if out.ok {
                vals.push(out.decode_tps);
            }
        }
        quantile_opt(&vals, 0.50)
    } else {
        None
    };
    let lookahead_speedup_x = match (json_tps_p50, plain_json_tps_p50) {
        (Some(on), Some(off)) if off > 0.0 => Some(on / off),
        _ => None,
    };

    let mut vision_supported = false;
    let mut vision_ok = 0usize;
    let mut vision_correct = 0usize;
    let mut vision_ttfts = Vec::new();
    let mut vision_e2es = Vec::new();
    let mut vision_png_bytes = None;
    let vn = if cfg.include_vision {
        cfg.vision_runs
    } else {
        0
    };

    if vn > 0 {
        let vision_max_tokens = cfg.max_completion_tokens.max(VISION_MIN_COMPLETION_TOKENS);
        let mut rng = DeterministicRng::from_domain(cfg.seed, "sector-vision", 0);
        for _ in 0..vn {
            let vals = [
                ("Q1", rng.gen_range_u64(100, 350) as u32),
                ("Q2", rng.gen_range_u64(100, 350) as u32),
                ("Q3", rng.gen_range_u64(100, 350) as u32),
                ("Q4", rng.gen_range_u64(100, 350) as u32),
            ];
            let max_q = vals.iter().max_by_key(|(_, v)| *v).map(|(q, _)| *q).unwrap_or("Q1");
            let Ok(png_bytes) = render_procedural_chart_png(&vals, "QUARTERLY OUTPUT") else {
                continue;
            };
            vision_png_bytes = Some(png_bytes.len());
            let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
            let vreq = json!({
                "model": cfg.model,
                "messages": [
                    { "role": "system", "content": "Read the bar chart and name the highest quarter." },
                    {
                        "role": "user",
                        "content": [
                            { "type": "text", "text": "Which quarter has the tallest bar?" },
                            { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{b64}") } }
                        ]
                    }
                ],
                "reasoning_effort": "low",
                "max_completion_tokens": vision_max_tokens,
                "temperature": 0.0,
                "stream": true,
                "stream_options": { "include_usage": true }
            });
            let out = send_sse_chat(&cfg.base_url, &vreq, cfg.request_timeout_secs).await;
            if out.ok {
                vision_supported = true;
                vision_ok += 1;
                vision_ttfts.push(out.ttft_ms);
                vision_e2es.push(out.e2e_ms);
                if out.text.contains(max_q) {
                    vision_correct += 1;
                }
            }
        }
    }

    let vision_ttft_p50_ms = quantile_opt(&vision_ttfts, 0.50);
    let vision_e2e_p50_ms = quantile_opt(&vision_e2es, 0.50);
    let vision_accuracy_pct = if vision_ok > 0 {
        Some((vision_correct as f64 / vision_ok as f64) * 100.0)
    } else {
        None
    };

    let status = if json_ok == jn {
        SectorStatus::Pass
    } else if json_ok > 0 || vision_ok > 0 {
        SectorStatus::Degraded
    } else {
        SectorStatus::Fail
    };

    StructuredVisionReport {
        status,
        json_runs_ok: json_ok,
        json_runs_total: jn,
        json_validity_pct,
        json_ttft_p50_ms,
        json_tps_p50,
        plain_json_tps_p50,
        lookahead_speedup_x,
        vision_supported,
        vision_runs_ok: vision_ok,
        vision_runs_total: vn,
        vision_ttft_p50_ms,
        vision_e2e_p50_ms,
        vision_accuracy_pct,
        vision_png_bytes,
    }
}

fn build_metrics_lines(report: &SectorSuiteReport) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(ref c) = report.cold_boot {
        let mut pairs = vec![("weight_file_gb", c.weight_file_bytes as f64 / 1e9)];
        if let Some(s) = c.cold_boot_secs {
            pairs.push(("cold_boot_secs", s));
        }
        if let Some(bw) = c.weight_load_gb_s {
            pairs.push(("weight_load_gb_s", bw));
        }
        if let Some(ft) = c.first_token_cold_ms {
            pairs.push(("first_token_cold_ms", ft));
        }
        if let Some(w) = c.warm_restart_secs {
            pairs.push(("warm_restart_secs", w));
        }
        if let Some(sp) = c.warm_speedup_x {
            pairs.push(("warm_boot_speedup_x", sp));
        }
        lines.push(format_metrics_json_line(&pairs));
    }
    if let Some(ref c) = report.coding_cache {
        lines.push(format_metrics_json_line(&[
            ("coding_cache_hit_pct_p50", c.warm_prefix_hit_pct_p50),
            ("coding_warm_ttft_p50_ms", c.warm_ttft_p50_ms),
            ("coding_rollback_drop_pct", c.rollback_hit_drop_pct),
            ("coding_effort_toggle_hit_pct", c.reasoning_toggle_hit_pct),
            ("coding_rf_suffix_hit_pct", c.response_format_hit_pct),
        ]));
    }
    if let Some(ref s) = report.single_stream {
        let mut pairs = vec![
            ("c1_tps", s.decode_tps_p50),
            ("c1_ttft_p50_ms", s.ttft_p50_ms),
            ("c1_itl_p50_ms", s.itl_p50_ms),
            ("c1_active_weight_gb", s.active_weight_gb),
            ("c1_effective_bw_gb_s", s.effective_bw_gb_s),
            ("c1_roofline_pct", s.roofline_pct),
        ];
        if s.roofline_exceeds_peak {
            pairs.push(("c1_roofline_exceeds_peak", 1.0));
        }
        lines.push(format_metrics_json_line(&pairs));
    }
    if let Some(ref conc) = report.concurrency {
        let mut owned: Vec<(String, f64)> = Vec::new();
        for l in &conc.levels {
            owned.push((format!("c{}_tps", l.concurrency), l.aggregate_tps));
        }
        if let Some(ref mix) = conc.mixed_starvation {
            owned.push(("mixed_itl_inflation_ratio".to_string(), mix.itl_inflation_ratio));
            owned.push(("mixed_max_stall_ms".to_string(), mix.max_stall_ms));
        }
        let borrowed: Vec<(&str, f64)> = owned.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        lines.push(format_metrics_json_line(&borrowed));
    }
    if let Some(ref lc) = report.long_context {
        let mut owned: Vec<(String, f64)> = Vec::new();
        for r in &lc.rungs {
            if let Some(ttft) = r.ttft_ms {
                owned.push((format!("ctx{}_ttft_ms", r.target_tokens), ttft));
            }
            if let Some(tps) = r.decode_tps {
                owned.push((format!("ctx{}_tps", r.target_tokens), tps));
            }
        }
        let borrowed: Vec<(&str, f64)> = owned.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        if !borrowed.is_empty() {
            lines.push(format_metrics_json_line(&borrowed));
        }
    }
    if let Some(ref sp) = report.speculative {
        let mut pairs = vec![("spec_tps", sp.spec_tps)];
        if let Some(r) = sp.acceptance_rate {
            pairs.push(("spec_acceptance_rate", r));
        }
        if let Some(s) = sp.speedup_vs_plain {
            pairs.push(("spec_speedup_vs_plain", s));
        }
        if let Some(bw) = sp.draft_head_bw_gb_s {
            pairs.push(("draft_head_bw_gb_s", bw));
        }
        lines.push(format_metrics_json_line(&pairs));
    }
    if let Some(ref sv) = report.structured_vision {
        let mut pairs = vec![("json_validity_pct", sv.json_validity_pct)];
        if let Some(t) = sv.json_tps_p50 {
            pairs.push(("json_tps_p50", t));
        }
        if let Some(s) = sv.lookahead_speedup_x {
            pairs.push(("json_lookahead_speedup_x", s));
        }
        if let Some(vt) = sv.vision_ttft_p50_ms {
            pairs.push(("vision_ttft_p50_ms", vt));
        }
        if let Some(va) = sv.vision_accuracy_pct {
            pairs.push(("vision_accuracy_pct", va));
        }
        lines.push(format_metrics_json_line(&pairs));
    }
    lines
}

pub async fn run_sectors(cfg: &SectorRunConfig) -> Result<SectorSuiteReport> {
    let kv_policy = validate_kv_cache_policy(&cfg.kv_cache_dtype)?;
    if !cfg.active_weight_gb.is_finite() || cfg.active_weight_gb <= 0.0 {
        bail!(
            "invalid active_weight_gb '{}': must be a finite positive number",
            cfg.active_weight_gb
        );
    }
    let _ = parse_authority(&cfg.base_url)?;
    let active: BTreeMap<String, bool> = cfg
        .sectors
        .iter()
        .map(|s| (s.as_str().to_string(), true))
        .collect();

    let coding = cfg.coding_file.as_ref().map(fs::read_to_string).transpose()?;
    let coding_sha256 = coding.as_ref().map(|s| {
        use sha2::Digest;
        hex::encode(sha2::Sha256::digest(s.as_bytes()))
    });
    if coding.is_none() {
        check_prose_length(cfg.coding_prefix_tokens)?;
    }
    check_prose_length(cfg.mixed_prefill_tokens)?;
    if active.contains_key(SectorId::LongContext.as_str()) {
        let ladder = cfg
            .context_ladder_override
            .clone()
            .unwrap_or_else(|| cfg.gpu.long_context_ladder());
        for n in ladder {
            check_prose_length(n)?;
        }
    }
    let cold_boot = if active.contains_key(SectorId::ColdBoot.as_str()) {
        println!("=== [1/7] Sector cold-boot & weight load ===");
        Some(run_cold_boot(cfg).await)
    } else {
        None
    };
    let coding_cache = if active.contains_key(SectorId::CodingCache.as_str()) {
        println!("=== [2/7] Sector coding-session 99% cache hit ===");
        Some(run_coding_cache(cfg, coding).await)
    } else {
        None
    };
    let single_stream = if active.contains_key(SectorId::SingleStream.as_str()) {
        println!("=== [3/7] Sector single-stream C=1 & bandwidth roofline ===");
        Some(run_single_stream(cfg).await)
    } else {
        None
    };
    let concurrency = if active.contains_key(SectorId::Concurrency.as_str()) {
        println!("=== [4/7] Sector concurrency sweep & mixed starvation ===");
        Some(run_concurrency(cfg).await)
    } else {
        None
    };
    let long_context = if active.contains_key(SectorId::LongContext.as_str()) {
        println!("=== [5/7] Sector long-context cliff attack ===");
        Some(run_long_context(cfg).await)
    } else {
        None
    };
    let speculative = if active.contains_key(SectorId::Speculative.as_str()) {
        println!("=== [6/7] Sector speculative MTP/DFlash2 ===");
        Some(run_speculative(cfg).await)
    } else {
        None
    };
    let structured_vision = if active.contains_key(SectorId::StructuredVision.as_str()) {
        println!("=== [7/7] Sector structured JSON lookahead & vision ===");
        Some(run_structured_vision(cfg).await)
    } else {
        None
    };

    let mut report = SectorSuiteReport {
        schema_version: "1.0.0".to_string(),
        gpu: cfg.gpu.as_str().to_string(),
        model: cfg.model.clone(),
        engine_label: cfg.engine_label.clone(),
        seed: cfg.seed,
        prose_sha256: prose_sha256(),
        coding_sha256,
        kv_cache_policy: kv_policy,
        allow_4bit_kv: false,
        cold_boot,
        coding_cache,
        single_stream,
        concurrency,
        long_context,
        speculative,
        structured_vision,
        metrics_lines: Vec::new(),
    };
    report.metrics_lines = build_metrics_lines(&report);
    for line in &report.metrics_lines {
        println!("{line}");
    }

    fs::create_dir_all(&cfg.out_dir)?;
    let out_path = cfg.out_dir.join("sectors_report.json");
    let json_text = redact_string(&serde_json::to_string_pretty(&report)?);
    fs::write(&out_path, json_text)?;
    Ok(report)
}

#[cfg(test)]
mod trillium {
    use super::*;
    use crate::workloads::{prose_sha256, set_prose};

    #[test]
    fn single_chip_profile_and_distinct_replays() {
        let gpu = GpuProfile::V6e;
        assert_eq!(gpu.as_str(), "v6e");
        assert_eq!(gpu.vram_gib(), 32);
        assert_eq!(gpu.peak_bw_gb_s(), 1638.);
        assert_eq!(gpu.concurrency_ladder(), [1, 2, 4, 8, 16, 32, 64]);
        assert_eq!(gpu.long_context_ladder(), [32768, 131072, 262016]);
        let cfg = SectorRunConfig::default_for(gpu, "http://localhost", "google/gemma-4-31B-it");
        assert_eq!(cfg.active_weight_gb, 30.719304944);
        assert!(prose_sha256().is_none());
        set_prose("A short passage from the factory\n".repeat(40000)).unwrap();
        assert_eq!(prose_sha256().unwrap().len(), 64);
        let mut rng = DeterministicRng::from_domain(51, "test", 0);
        let (long, _) = make_needle_prompt(&mut rng, 32768, "UNIQUE-TEST");
        assert_eq!(long.matches("UNIQUE-TEST").count(), 1);
        assert!(long.matches("factory").count() > 3000);
        let peer = SectorRunConfig::default_for(
            GpuProfile::A100,
            "http://localhost",
            "google/gemma-4-31B-it",
        );
        let a = speculative_request(&cfg, 0);
        assert_eq!(a, speculative_request(&cfg, 0));
        assert_ne!(a, speculative_request(&cfg, 1));
        assert!(
            a["messages"][1]["content"]
                .as_str()
                .unwrap()
                .contains("factory")
        );
        let first = extraction_request(&cfg, 0);
        let second = extraction_request(&cfg, 1);
        assert_ne!(first["messages"], second["messages"]);
        assert_eq!(speculative_request(&cfg, 1), speculative_request(&peer, 1));
        assert_eq!(second, extraction_request(&peer, 1));
        assert_eq!(first["response_format"], second["response_format"]);
        assert_eq!(first["max_completion_tokens"], 64);
    }
}
