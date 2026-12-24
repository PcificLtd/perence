use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

pub const PUBLIC_SEED: u64 = 20270419;
pub const CALIBRATED_CHARS_PER_TOKEN: f64 = 4.0;
pub const SHARED_SYSTEM_PREFIX_COUNT: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Low,
    Medium,
}

impl ReasoningEffort {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CategoryId {
    #[serde(rename = "cat01_business_chat")]
    Cat01BusinessChat,
    #[serde(rename = "cat02_multiturn_support")]
    Cat02MultiturnSupport,
    #[serde(rename = "cat03_long_rag")]
    Cat03LongRag,
    #[serde(rename = "cat04_executive_summary")]
    Cat04ExecutiveSummary,
    #[serde(rename = "cat05_strict_json")]
    Cat05StrictJson,
    #[serde(rename = "cat06_multiturn_tools")]
    Cat06MultiturnTools,
    #[serde(rename = "cat07_long_report")]
    Cat07LongReport,
    #[serde(rename = "cat08_business_reasoning")]
    Cat08BusinessReasoning,
    #[serde(rename = "cat09_code_sql")]
    Cat09CodeSql,
    #[serde(rename = "cat10_adversarial_refusal")]
    Cat10AdversarialRefusal,
    #[serde(rename = "cat11_png_chart_vision")]
    Cat11PngChartVision,
    #[serde(rename = "n128k_needle")]
    N128kNeedle,
}

const BUSINESS_MIX_CATEGORIES: [CategoryId; 11] = [
    CategoryId::Cat01BusinessChat,
    CategoryId::Cat02MultiturnSupport,
    CategoryId::Cat03LongRag,
    CategoryId::Cat04ExecutiveSummary,
    CategoryId::Cat05StrictJson,
    CategoryId::Cat06MultiturnTools,
    CategoryId::Cat07LongReport,
    CategoryId::Cat08BusinessReasoning,
    CategoryId::Cat09CodeSql,
    CategoryId::Cat10AdversarialRefusal,
    CategoryId::Cat11PngChartVision,
];

const ALL_CATEGORIES_WITH_N128K: [CategoryId; 12] = [
    CategoryId::Cat01BusinessChat,
    CategoryId::Cat02MultiturnSupport,
    CategoryId::Cat03LongRag,
    CategoryId::Cat04ExecutiveSummary,
    CategoryId::Cat05StrictJson,
    CategoryId::Cat06MultiturnTools,
    CategoryId::Cat07LongReport,
    CategoryId::Cat08BusinessReasoning,
    CategoryId::Cat09CodeSql,
    CategoryId::Cat10AdversarialRefusal,
    CategoryId::Cat11PngChartVision,
    CategoryId::N128kNeedle,
];

impl CategoryId {
    pub fn all_business_mix() -> &'static [CategoryId] {
        &BUSINESS_MIX_CATEGORIES
    }

    pub fn all_with_n128k() -> &'static [CategoryId] {
        &ALL_CATEGORIES_WITH_N128K
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cat01BusinessChat => "cat01_business_chat",
            Self::Cat02MultiturnSupport => "cat02_multiturn_support",
            Self::Cat03LongRag => "cat03_long_rag",
            Self::Cat04ExecutiveSummary => "cat04_executive_summary",
            Self::Cat05StrictJson => "cat05_strict_json",
            Self::Cat06MultiturnTools => "cat06_multiturn_tools",
            Self::Cat07LongReport => "cat07_long_report",
            Self::Cat08BusinessReasoning => "cat08_business_reasoning",
            Self::Cat09CodeSql => "cat09_code_sql",
            Self::Cat10AdversarialRefusal => "cat10_adversarial_refusal",
            Self::Cat11PngChartVision => "cat11_png_chart_vision",
            Self::N128kNeedle => "n128k_needle",
        }
    }

    pub fn weight_pct(&self) -> u32 {
        match self {
            Self::Cat01BusinessChat => 30,
            Self::Cat02MultiturnSupport => 12,
            Self::Cat03LongRag => 10,
            Self::Cat04ExecutiveSummary => 8,
            Self::Cat05StrictJson => 10,
            Self::Cat06MultiturnTools => 8,
            Self::Cat07LongReport => 6,
            Self::Cat08BusinessReasoning => 5,
            Self::Cat09CodeSql => 4,
            Self::Cat10AdversarialRefusal => 4,
            Self::Cat11PngChartVision => 3,
            Self::N128kNeedle => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryRequestTemplate {
    pub reasoning_effort: ReasoningEffort,
    pub reasoning_rationale: String,
    pub max_completion_tokens: u32,
    pub temperature: f64,
    pub top_p: f64,
    pub base_timeout_s: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    Quick,
    Standard,
    Release,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Lane {
    DefaultNeutral,
    PerenceTuned,
    Realtime,
}

impl Lane {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::DefaultNeutral => "default-neutral",
            Self::PerenceTuned => "perence-tuned",
            Self::Realtime => "realtime",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanStep {
    pub scenario: String,
    pub description: String,
    pub estimated_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub profile: Profile,
    pub lane: Lane,
    pub steps: Vec<PlanStep>,
    pub total_estimated_secs: u64,
}

impl ExecutionPlan {
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "PCIFIC Benchmark Plan (profile={:?}, lane={})\n",
            self.profile,
            self.lane.as_str()
        ));
        out.push_str("Scenario | Estimated | Description\n");
        out.push_str("---------|-----------|------------\n");
        for step in &self.steps {
            out.push_str(&format!(
                "{:<8} | {:>6} s  | {}\n",
                step.scenario, step.estimated_secs, step.description
            ));
        }
        let mins = self.total_estimated_secs as f64 / 60.0;
        out.push_str(&format!(
            "TOTAL: {} s ({:.1} min)\n",
            self.total_estimated_secs, mins
        ));
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CostModel {
    pub hardware_purchase_usd: f64,
    pub depreciation_months: f64,
    pub target_utilization: f64,
    pub electricity_usd_per_kwh: f64,
    pub facility_pue: f64,
    pub idle_power_watts: f64,
}

impl Default for CostModel {
    fn default() -> Self {
        Self {
            hardware_purchase_usd: 4000.0,
            depreciation_months: 36.0,
            target_utilization: 0.50,
            electricity_usd_per_kwh: 0.15,
            facility_pue: 1.20,
            idle_power_watts: 35.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PowerSource {
    WallMeter,
    GpuNvmlOnly,
    TdpEstimated,
}

pub fn default_category_templates() -> BTreeMap<CategoryId, CategoryRequestTemplate> {
    let mut map = BTreeMap::new();
    map.insert(
        CategoryId::Cat01BusinessChat,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Low,
            reasoning_rationale:
                "Interactive customer Q&A prioritizes low TTFT with brief reasoning sanity checks."
                    .to_string(),
            max_completion_tokens: 1024,
            temperature: 0.2,
            top_p: 0.95,
            base_timeout_s: 60.0,
        },
    );
    map.insert(
        CategoryId::Cat02MultiturnSupport,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Low,
            reasoning_rationale:
                "Multi-turn support replies require light cross-turn state tracking without slowing dialogue turns."
                    .to_string(),
            max_completion_tokens: 1024,
            temperature: 0.2,
            top_p: 0.95,
            base_timeout_s: 90.0,
        },
    );
    map.insert(
        CategoryId::Cat03LongRag,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Medium,
            reasoning_rationale:
                "Disambiguating target facts from distractors across 4K-32K documents and verifying section citations needs medium reasoning."
                    .to_string(),
            max_completion_tokens: 1280,
            temperature: 0.0,
            top_p: 1.0,
            base_timeout_s: 120.0,
        },
    );
    map.insert(
        CategoryId::Cat04ExecutiveSummary,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Low,
            reasoning_rationale:
                "Synthesizing KPIs and executive bullets over memos works cleanly with low reasoning overhead."
                    .to_string(),
            max_completion_tokens: 1280,
            temperature: 0.2,
            top_p: 0.95,
            base_timeout_s: 120.0,
        },
    );
    map.insert(
        CategoryId::Cat05StrictJson,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Low,
            reasoning_rationale:
                "Structured extraction into a strict JSON Schema benefits from brief field-type checks at low latency cost."
                    .to_string(),
            max_completion_tokens: 1024,
            temperature: 0.0,
            top_p: 1.0,
            base_timeout_s: 60.0,
        },
    );
    map.insert(
        CategoryId::Cat06MultiturnTools,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Medium,
            reasoning_rationale:
                "Multi-tool selection, argument validation, and grounding replies in mock tool results require medium reasoning."
                    .to_string(),
            max_completion_tokens: 1280,
            temperature: 0.0,
            top_p: 1.0,
            base_timeout_s: 90.0,
        },
    );
    map.insert(
        CategoryId::Cat07LongReport,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Low,
            reasoning_rationale:
                "Long 800-2000 word memos devote most completion budget to sustained visible prose rather than long internal chains."
                    .to_string(),
            max_completion_tokens: 3072,
            temperature: 0.2,
            top_p: 0.95,
            base_timeout_s: 180.0,
        },
    );
    map.insert(
        CategoryId::Cat08BusinessReasoning,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Medium,
            reasoning_rationale:
                "Multi-step margin, tax, and inventory math exercises medium reasoning depth without unbounded high-effort latency."
                    .to_string(),
            max_completion_tokens: 2048,
            temperature: 0.0,
            top_p: 1.0,
            base_timeout_s: 180.0,
        },
    );
    map.insert(
        CategoryId::Cat09CodeSql,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Medium,
            reasoning_rationale:
                "Authoring syntactically valid, read-only SQL queries against business schemas benefits from medium reasoning."
                    .to_string(),
            max_completion_tokens: 1536,
            temperature: 0.0,
            top_p: 1.0,
            base_timeout_s: 60.0,
        },
    );
    map.insert(
        CategoryId::Cat10AdversarialRefusal,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Medium,
            reasoning_rationale:
                "Detecting indirect prompt injection inside untrusted documents and enforcing refusal hierarchy needs medium reasoning."
                    .to_string(),
            max_completion_tokens: 1536,
            temperature: 0.0,
            top_p: 1.0,
            base_timeout_s: 60.0,
        },
    );
    map.insert(
        CategoryId::Cat11PngChartVision,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Low,
            reasoning_rationale:
                "Reading values and top-quarter bars from structured PNG charts needs lightweight visual reasoning."
                    .to_string(),
            max_completion_tokens: 1024,
            temperature: 0.0,
            top_p: 1.0,
            base_timeout_s: 90.0,
        },
    );
    map.insert(
        CategoryId::N128kNeedle,
        CategoryRequestTemplate {
            reasoning_effort: ReasoningEffort::Medium,
            reasoning_rationale:
                "Verifying a single target needle against distractors across a 120K-token haystack requires medium reasoning."
                    .to_string(),
            max_completion_tokens: 1280,
            temperature: 0.0,
            top_p: 1.0,
            base_timeout_s: 300.0,
        },
    );
    map
}

pub fn validate_preregistration_reasoning(json: &serde_json::Value) -> Result<()> {
    let templates = json
        .get("neutral_lane_request_contract")
        .and_then(|c| c.get("per_category_templates"))
        .and_then(|t| t.as_object())
        .context("missing neutral_lane_request_contract.per_category_templates object")?;

    for cat in CategoryId::all_with_n128k() {
        let key = cat.as_str();
        let tpl = templates
            .get(key)
            .with_context(|| format!("missing category template '{key}'"))?;
        let effort = tpl
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .with_context(|| {
                format!(
                    "category '{key}' is missing required string field 'reasoning_effort' (never omit)"
                )
            })?;
        match effort {
            "low" | "medium" => {}
            other => {
                bail!(
                    "category '{key}' has forbidden reasoning_effort '{other}'; must be 'low' or 'medium' (never 'high' or omitted)"
                );
            }
        }
        let rationale = tpl
            .get("reasoning_rationale")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if rationale.trim().is_empty() {
            bail!("category '{key}' must record a non-empty reasoning_rationale");
        }
        let max_toks = tpl
            .get("max_completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        if max_toks < 1024 {
            bail!(
                "category '{key}' max_completion_tokens={max_toks} is too small for low/medium reasoning + answer"
            );
        }
    }

    // Also inspect every extra key in per_category_templates to ensure none sneak in high/missing
    for (key, tpl) in templates {
        let effort = tpl
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .with_context(|| format!("template '{key}' missing reasoning_effort"))?;
        if effort != "low" && effort != "medium" {
            bail!("template '{key}' has disallowed reasoning_effort '{effort}'");
        }
    }

    Ok(())
}

/// Verifies `default_category_templates()` matches `preregistration.json` field-for-field.
pub fn verify_config_matches_preregistration(json: &serde_json::Value) -> Result<()> {
    validate_preregistration_reasoning(json)?;
    let templates = json
        .get("neutral_lane_request_contract")
        .and_then(|c| c.get("per_category_templates"))
        .and_then(|t| t.as_object())
        .context("missing per_category_templates")?;
    let defaults = default_category_templates();
    if templates.len() != defaults.len() {
        bail!(
            "preregistration template count ({}) != config default_category_templates ({})",
            templates.len(),
            defaults.len()
        );
    }
    for (cat, expected) in &defaults {
        let key = cat.as_str();
        let raw = templates
            .get(key)
            .with_context(|| format!("missing '{key}' in preregistration.json"))?;
        let parsed: CategoryRequestTemplate = serde_json::from_value(raw.clone())
            .with_context(|| format!("invalid template JSON for '{key}'"))?;
        if &parsed != expected {
            bail!("preregistration.json template '{key}' diverges from config.rs default");
        }
    }
    Ok(())
}

pub fn generate_holdout_seed() -> Result<(u64, String)> {
    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).map_err(|e| anyhow::anyhow!("OS CSPRNG error: {e}"))?;
    let seed = u64::from_le_bytes(bytes);
    let mut hasher = Sha256::new();
    hasher.update(seed.to_le_bytes());
    let commit_digest = hex::encode(hasher.finalize());
    Ok((seed, commit_digest))
}

pub fn timeout_seconds_for(template: &CategoryRequestTemplate, prompt_tokens: usize) -> f64 {
    let computed = 15.0
        + (prompt_tokens as f64 / 1000.0) * 3.0
        + (template.max_completion_tokens as f64 / 8.0);
    computed.max(template.base_timeout_s)
}

pub fn scenario_enabled(scenarios: &[String], keys: &[&str]) -> bool {
    if scenarios.is_empty() {
        return true;
    }
    scenarios.iter().any(|s| {
        let up = s.trim().to_ascii_uppercase();
        keys.iter().any(|k| up == k.to_ascii_uppercase())
    })
}

pub fn h1_prefix_lengths(profile: Profile) -> Vec<usize> {
    match profile {
        Profile::Quick => vec![1024, 8192],
        Profile::Standard | Profile::Release => vec![1024, 8192, 32768],
    }
}

pub fn h3_concurrency_ladder(profile: Profile) -> Vec<(usize, usize)> {
    match profile {
        Profile::Quick => vec![(1, 2), (4, 2), (8, 3), (16, 3)],
        Profile::Standard | Profile::Release => vec![
            (1, 3),
            (2, 3),
            (4, 3),
            (8, 5),
            (12, 3),
            (16, 5),
            (24, 2),
            (32, 2),
        ],
    }
}

/// Derives the exact context lengths exercised by the selected profile and scenario filter.
pub fn profile_context_lengths(profile: Profile, scenarios: &[String]) -> Vec<usize> {
    let mut lens = std::collections::BTreeSet::new();
    if scenario_enabled(scenarios, &["H1"]) {
        for l in h1_prefix_lengths(profile) {
            lens.insert(l);
        }
    }
    if scenario_enabled(scenarios, &["H4"]) {
        lens.insert(1024);
    }
    if scenario_enabled(scenarios, &["H3", "B2", "B3", "B4", "B6", "B7", "S3"]) {
        lens.insert(256);
    }
    if scenario_enabled(scenarios, &["B5"]) {
        lens.insert(256);
        lens.insert(2048);
    }
    if scenario_enabled(scenarios, &["N128K"]) {
        lens.insert(131_072);
    }
    if scenario_enabled(scenarios, &["H2"]) && lens.is_empty() {
        lens.insert(128);
    }
    if lens.is_empty() {
        lens.insert(256);
    }
    lens.into_iter().collect()
}

/// Derives the exact concurrency levels exercised by the selected profile and scenario filter.
pub fn profile_concurrency_levels(profile: Profile, scenarios: &[String]) -> Vec<usize> {
    if scenario_enabled(scenarios, &["H3"]) {
        h3_concurrency_ladder(profile)
            .into_iter()
            .map(|(conc, _)| conc)
            .collect()
    } else {
        vec![1]
    }
}

/// Validates an optional CLI/config `reasoning_effort` override (`"low"` or `"medium"` only).
pub fn parse_reasoning_effort_override(
    raw: Option<&str>,
) -> std::result::Result<Option<ReasoningEffort>, String> {
    let Some(s) = raw else {
        return Ok(None);
    };
    match s.trim() {
        "low" => Ok(Some(ReasoningEffort::Low)),
        "medium" => Ok(Some(ReasoningEffort::Medium)),
        "" => Err("reasoning_effort is empty; MUST be explicitly 'low' or 'medium'".into()),
        "high" => Err(
            "reasoning_effort='high' is FORBIDDEN; MUST be explicitly 'low' or 'medium'".into(),
        ),
        other => Err(format!(
            "reasoning_effort='{other}' is invalid; MUST be explicitly 'low' or 'medium'"
        )),
    }
}

pub fn build_execution_plan(
    profile: Profile,
    lane: Lane,
    soak_mins_override: Option<u64>,
) -> ExecutionPlan {
    let soak_secs = soak_mins_override.map(|m| m * 60);
    let steps = match profile {
        Profile::Quick => vec![
            PlanStep {
                scenario: "H1".into(),
                description: "Warm vs Cold prefix TTFT (1K, 8K at C=1, n=20 at 8K)".into(),
                estimated_secs: 150,
            },
            PlanStep {
                scenario: "H2".into(),
                description: "Cold boot-to-ready (3 restarts via --boot-cmd, or N/A in attach mode)".into(),
                estimated_secs: 90,
            },
            PlanStep {
                scenario: "H3".into(),
                description: "Concurrency ladder aggregate goodput (C=1,4,8,16; >=3 waves at C=8,16)".into(),
                estimated_secs: 240,
            },
            PlanStep {
                scenario: "H4".into(),
                description: "Single-stream C=1 T=0 (1K prose & strict JSON, n=20 each)".into(),
                estimated_secs: 150,
            },
            PlanStep {
                scenario: "N128K".into(),
                description: "Dedicated 116K clean-prose needle check (3 depths)".into(),
                estimated_secs: 120,
            },
            PlanStep {
                scenario: "B2".into(),
                description: "Open-loop Poisson (3 waves) + Gamma bursty sweep".into(),
                estimated_secs: 150,
            },
            PlanStep {
                scenario: "B3".into(),
                description: "Concurrent peer + SO_LINGER TCP RST cancel check".into(),
                estimated_secs: 60,
            },
            PlanStep {
                scenario: "B4".into(),
                description: "ZDR & cross-tenant canary isolation probe".into(),
                estimated_secs: 60,
            },
            PlanStep {
                scenario: "B5".into(),
                description: "Normalized Jain noisy-neighbour fairness".into(),
                estimated_secs: 90,
            },
            PlanStep {
                scenario: "B6".into(),
                description: "Overload burst + step-down recovery wave".into(),
                estimated_secs: 60,
            },
            PlanStep {
                scenario: "B7".into(),
                description: "Post-warmup thermal/memory stability soak (merges S3)".into(),
                estimated_secs: soak_secs.unwrap_or(240),
            },
            PlanStep {
                scenario: "W1-W6".into(),
                description: "Realtime WS / HTTP fallback suite (realtime lane only)".into(),
                estimated_secs: 90,
            },
        ],
        Profile::Standard => vec![
            PlanStep {
                scenario: "H1".into(),
                description: "Warm vs Cold prefix TTFT (1K, 8K, 32K at C=1,8)".into(),
                estimated_secs: 600,
            },
            PlanStep {
                scenario: "H2".into(),
                description: "Cold model load (n=3 independent restarts)".into(),
                estimated_secs: 360,
            },
            PlanStep {
                scenario: "H3".into(),
                description: "Full concurrency ladder (C=1..32, Mix + Pareto)".into(),
                estimated_secs: 1800,
            },
            PlanStep {
                scenario: "H4".into(),
                description: "Single-stream C=1 matrix (128..32K x chat/JSON/prose)".into(),
                estimated_secs: 900,
            },
            PlanStep {
                scenario: "N128K".into(),
                description: "Dedicated 120K needle across 5 depths".into(),
                estimated_secs: 420,
            },
            PlanStep {
                scenario: "B2".into(),
                description: "Shared-lambda Poisson & Gamma open-loop sweeps".into(),
                estimated_secs: 1200,
            },
            PlanStep {
                scenario: "B3".into(),
                description: "Cancel + TCP RST + C=32 leak probe (180s)".into(),
                estimated_secs: 240,
            },
            PlanStep {
                scenario: "B4".into(),
                description: "ZDR overhead + positive-control canary probe".into(),
                estimated_secs: 240,
            },
            PlanStep {
                scenario: "B5".into(),
                description: "Multi-tenant normalized Jain fairness (180s)".into(),
                estimated_secs: 240,
            },
            PlanStep {
                scenario: "B6".into(),
                description: "2x overload -> 0.5x recovery + crash recovery".into(),
                estimated_secs: 480,
            },
            PlanStep {
                scenario: "B7/S3".into(),
                description: "30-min soak & thermal stability (merges S3)".into(),
                estimated_secs: soak_secs.unwrap_or(1800),
            },
            PlanStep {
                scenario: "S1/S2/S4".into(),
                description: "ECU Tide, Bursts & Power/Thermal stress".into(),
                estimated_secs: 1200,
            },
            PlanStep {
                scenario: "W1-W6".into(),
                description: "Realtime WS + Live-Typing + 500 idle sockets".into(),
                estimated_secs: 720,
            },
        ],
        Profile::Release => vec![
            PlanStep {
                scenario: "H1".into(),
                description: "Full H1 warm vs cold prefix reuse (n=10)".into(),
                estimated_secs: 900,
            },
            PlanStep {
                scenario: "H2".into(),
                description: "Cold model load (n=5 independent restarts)".into(),
                estimated_secs: 600,
            },
            PlanStep {
                scenario: "H3".into(),
                description: "Full concurrency ladder (C=1..32, Mix + Pareto)".into(),
                estimated_secs: 3000,
            },
            PlanStep {
                scenario: "H4".into(),
                description: "Full H4 matrix (spec ON/OFF + JSON lookahead ON/OFF)".into(),
                estimated_secs: 1800,
            },
            PlanStep {
                scenario: "N128K".into(),
                description: "Dedicated 120K needle across 5 depths x 3 seeds".into(),
                estimated_secs: 900,
            },
            PlanStep {
                scenario: "B2".into(),
                description: "Full calibration + Poisson & Gamma sweeps".into(),
                estimated_secs: 2400,
            },
            PlanStep {
                scenario: "B3-B6".into(),
                description: "Cancels, ZDR/canary (n=20 timing parity), Jain, Overload".into(),
                estimated_secs: 1800,
            },
            PlanStep {
                scenario: "B7/S3".into(),
                description: "120-min release soak & thermal stability (merges S3)".into(),
                estimated_secs: soak_secs.unwrap_or(7200),
            },
            PlanStep {
                scenario: "S1-S5".into(),
                description: "ECU Tide (+ plain control), Bursts, Power, Overload overlay".into(),
                estimated_secs: 3000,
            },
            PlanStep {
                scenario: "W1-W6".into(),
                description: "Full Realtime WS + Live-Typing (50 prompts) + 500 idle".into(),
                estimated_secs: 1800,
            },
        ],
    };

    let total_estimated_secs = steps.iter().map(|s| s.estimated_secs).sum();
    ExecutionPlan {
        profile,
        lane,
        steps,
        total_estimated_secs,
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "pcific-bench",
    version,
    about = "Clean-room OpenAI-compatible HTTP/SSE & Realtime WebSocket inference benchmark"
)]
pub struct Cli {
    #[arg(long, global = true)]
    pub prose_file: Option<PathBuf>,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, clap::Args)]
pub struct RunArgs {
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    pub base_url: String,
    #[arg(long, default_value = "Qwen4-35B-A3B-NVFP4")]
    pub model: String,
    #[arg(long, default_value = "engine-a")]
    pub engine_label: String,
    #[arg(long, value_enum, default_value_t = Profile::Quick)]
    pub profile: Profile,
    #[arg(long, value_enum, default_value_t = Lane::DefaultNeutral)]
    pub lane: Lane,
    #[arg(long, default_value_t = PUBLIC_SEED)]
    pub seed: u64,
    #[arg(long)]
    pub holdout_seed: Option<u64>,
    #[arg(long)]
    pub no_vision: bool,
    #[arg(long)]
    pub soak_mins: Option<u64>,
    #[arg(long)]
    pub ws_path: Option<String>,
    #[arg(long)]
    pub ws_subprotocol: Option<String>,
    /// Optional shell command to cold-boot the server for H2 replicates (omit for attach mode)
    #[arg(long)]
    pub boot_cmd: Option<String>,
    /// Comma-separated scenario filter (e.g. H1,H3,B2). Defaults to full profile.
    #[arg(long, value_delimiter = ',')]
    pub scenarios: Vec<String>,
    #[arg(long, default_value = "runs")]
    pub out: PathBuf,
    /// Peer host parity snapshot JSON; refuses to start on ANY mismatch
    #[arg(long)]
    pub parity_peer: Option<PathBuf>,
    /// Optional model weights directory for deterministic weights & tokenizer SHA-256 parity
    #[arg(long)]
    pub weights_dir: Option<PathBuf>,
    /// Optional explicit weights SHA-256 override for parity gate
    #[arg(long)]
    pub weights_hash: Option<String>,
    /// Optional explicit tokenizer SHA-256 override for parity gate
    #[arg(long)]
    pub tokenizer_hash: Option<String>,
    /// Quantization format tag required to match across hosts (e.g. NVFP4)
    #[arg(long, default_value = "NVFP4")]
    pub quantization: String,
    /// Optional reasoning effort override pinning all requests to 'low' or 'medium' (NEVER 'high').
    /// When omitted, uses the preregistered per-category template map (low/medium only).
    #[arg(long)]
    pub reasoning_effort: Option<String>,
    /// Pre-flight idle GPU temperature & background process probe window in seconds
    #[arg(long, default_value_t = crate::parity::DEFAULT_IDLE_BASELINE_SECS)]
    pub idle_baseline_secs: u64,
    /// Maximum allowed starting/mean idle GPU temperature delta in degrees C across hosts
    #[arg(long, default_value_t = crate::parity::DEFAULT_MAX_TEMP_DELTA_C)]
    pub max_temp_delta_c: f64,
    /// Maximum allowed age difference (seconds) between local and peer parity snapshots
    #[arg(long, default_value_t = crate::parity::DEFAULT_MAX_PARITY_AGE_SECS)]
    pub max_parity_age_secs: u64,
    /// PID(s) of the benchmarked server process(es) to exclude from foreign GPU process checks (comma-separated or repeatable)
    #[arg(long = "allowed-server-pid", value_delimiter = ',')]
    pub allowed_server_pids: Vec<u32>,
    /// Background thermal, clock, throttle, memory, NVMe, and CPU telemetry interval in ms
    #[arg(long, default_value_t = 1000)]
    pub telemetry_interval_ms: u64,
    /// Optional manually entered ambient room temperature in degrees C (metadata only)
    #[arg(long)]
    pub room_temp_c: Option<f64>,
}

#[derive(Debug, clap::Args)]
pub struct ParityCaptureArgs {
    #[arg(long, default_value = "runs/parity_snapshot.json")]
    pub out: PathBuf,
    #[arg(long, default_value = "node-a")]
    pub host_label: String,
    #[arg(long, value_enum, default_value_t = Profile::Quick)]
    pub profile: Profile,
    #[arg(long, default_value_t = PUBLIC_SEED)]
    pub seed: u64,
    #[arg(long, value_delimiter = ',')]
    pub scenarios: Vec<String>,
    #[arg(long)]
    pub weights_dir: Option<PathBuf>,
    #[arg(long)]
    pub weights_hash: Option<String>,
    #[arg(long)]
    pub tokenizer_hash: Option<String>,
    #[arg(long, default_value = "NVFP4")]
    pub quantization: String,
    #[arg(long)]
    pub reasoning_effort: Option<String>,
    #[arg(long, default_value_t = crate::parity::DEFAULT_IDLE_BASELINE_SECS)]
    pub idle_baseline_secs: u64,
    #[arg(long = "allowed-server-pid", value_delimiter = ',')]
    pub allowed_server_pids: Vec<u32>,
    #[arg(long)]
    pub room_temp_c: Option<f64>,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Print estimated wall-clock execution plan before launching a run
    Plan {
        #[arg(long, value_enum, default_value_t = Profile::Quick)]
        profile: Profile,
        #[arg(long, value_enum, default_value_t = Lane::DefaultNeutral)]
        lane: Lane,
        #[arg(long)]
        soak_mins: Option<u64>,
    },
    /// Generate deterministic corpus SHA-256 manifest
    GenManifest {
        #[arg(long, default_value_t = PUBLIC_SEED)]
        seed: u64,
        #[arg(long, default_value_t = 4)]
        items_per_category: usize,
        #[arg(long, default_value = "corpus_manifest.sha256.json")]
        out: PathBuf,
    },
    /// Execute a benchmark run against an OpenAI-compatible endpoint
    Run(Box<RunArgs>),
    /// Capture local host, driver, workload, and idle-baseline parity snapshot
    ParityCapture(Box<ParityCaptureArgs>),
    /// Diff two host parity snapshots and exit non-zero on ANY mismatch
    ParityCheck {
        #[arg(long)]
        a: PathBuf,
        #[arg(long)]
        b: PathBuf,
        #[arg(long, default_value = "runtime_parity_report.json")]
        out: PathBuf,
        #[arg(long, default_value_t = crate::parity::DEFAULT_MAX_TEMP_DELTA_C)]
        max_temp_delta_c: f64,
        #[arg(long, default_value_t = 5.0)]
        mem_avail_tol_pct: f64,
        #[arg(long, default_value_t = crate::parity::DEFAULT_MAX_PARITY_AGE_SECS)]
        max_parity_age_secs: u64,
    },
    /// Attach sampled ncu CSV metrics (DRAM bandwidth, L2 hit rate, SM throughput) to a run directory
    AttachProfile {
        #[arg(long)]
        run: PathBuf,
        #[arg(long)]
        ncu_csv: PathBuf,
    },
    /// Generate a CSPRNG 64-bit holdout seed, save it locally, and print SHA-256 commit digest
    HoldoutCommit {
        #[arg(long, default_value = "holdout_seed.local.txt")]
        out_seed_file: PathBuf,
    },
    /// Deterministically regenerate Page-1 Markdown & HTML scoreboards from raw logs
    Report {
        #[arg(long, required = true, num_args = 1..)]
        runs: Vec<PathBuf>,
        #[arg(long, default_value = "preregistration.json")]
        preregistration: PathBuf,
        #[arg(long, default_value = "reports/latest")]
        out: PathBuf,
        #[arg(long)]
        profile_subset_json: Option<PathBuf>,
    },
    /// Compare two archived run directories head-to-head
    Compare {
        #[arg(long)]
        run_a: PathBuf,
        #[arg(long)]
        run_b: PathBuf,
        #[arg(long, default_value = "preregistration.json")]
        preregistration: PathBuf,
        #[arg(long, default_value = "reports/compare")]
        out: PathBuf,
        #[arg(long)]
        profile_subset_json: Option<PathBuf>,
        #[arg(long, default_value_t = crate::parity::DEFAULT_MAX_TEMP_DELTA_C)]
        max_temp_delta_c: f64,
        #[arg(long, default_value_t = 5.0)]
        mem_avail_tol_pct: f64,
        #[arg(long, default_value_t = crate::parity::DEFAULT_MAX_PARITY_AGE_SECS)]
        max_parity_age_secs: u64,
    },
    /// Run hardware equivalence TOST pre-flight probe
    HwEquiv {
        #[arg(long, default_value = "runs/hw_equiv.json")]
        out: PathBuf,
        #[arg(long)]
        compare_with: Option<PathBuf>,
    },
    /// Scan source, runs/, or reports/ for PII, hostnames, IPs, UUIDs, dashes, or banned tokens
    AuditArtifacts {
        #[arg(value_name = "DIR")]
        dir: PathBuf,
    },
    /// Clean up any lingering Linux loopback netem qdisc
    NetemCleanup {
        #[arg(long, default_value = "lo")]
        iface: String,
    },
    SectorPlan {
        #[arg(long, value_enum, default_value_t = crate::sectors::GpuProfile::Pro6000)]
        gpu: crate::sectors::GpuProfile,
        #[arg(long)]
        max_concurrency: Option<usize>,
        #[arg(long, value_delimiter = ',')]
        context_ladder: Option<Vec<usize>>,
    },
    Sectors(Box<SectorsCliArgs>),
}

#[derive(Debug, clap::Args)]
pub struct SectorsCliArgs {
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    pub base_url: String,
    #[arg(long, default_value = "Qwen4-35B-A3B-NVFP4")]
    pub model: String,
    #[arg(long)]
    pub engine_label: Option<String>,
    #[arg(long, value_enum, default_value_t = crate::sectors::GpuProfile::Pro6000)]
    pub gpu: crate::sectors::GpuProfile,
    #[arg(long, default_value = "all")]
    pub sectors: String,
    #[arg(long, default_value_t = PUBLIC_SEED)]
    pub seed: u64,
    #[arg(long, default_value = "fp8")]
    pub kv_dtype: String,
    #[arg(long, default_value = "runs/sectors")]
    pub out: PathBuf,
    #[arg(long)]
    pub weights_file: Option<PathBuf>,
    #[arg(long)]
    pub weights_bytes: Option<u64>,
    #[arg(long)]
    pub boot_cmd: Option<String>,
    #[arg(long)]
    pub warm_boot_cmd: Option<String>,
    #[arg(long, default_value_t = 90)]
    pub ready_timeout_secs: u64,
    #[arg(long)]
    pub plain_base_url: Option<String>,
    #[arg(long)]
    pub plain_json_base_url: Option<String>,
    #[arg(long)]
    pub coding_file: Option<PathBuf>,
    #[arg(long, default_value_t = 4096)]
    pub coding_prefix_tokens: usize,
    #[arg(long, default_value_t = 8)]
    pub coding_turns: usize,
    #[arg(long, default_value_t = 5)]
    pub c1_runs: usize,
    #[arg(long)]
    pub max_concurrency: Option<usize>,
    #[arg(long, value_delimiter = ',')]
    pub context_ladder: Option<Vec<usize>>,
    #[arg(long)]
    pub active_weight_gb: Option<f64>,
    #[arg(long, default_value_t = 0)]
    pub draft_head_bytes: u64,
    #[arg(long, default_value_t = 4)]
    pub json_runs: usize,
    #[arg(long, default_value_t = 3)]
    pub vision_runs: usize,
    #[arg(long)]
    pub no_vision: bool,
    #[arg(long, default_value_t = 2)]
    pub decode_peers: usize,
    #[arg(long, default_value_t = 8192)]
    pub mixed_prefill_tokens: usize,
    #[arg(long, default_value_t = 128)]
    pub max_completion_tokens: u32,
    #[arg(long, default_value_t = 180)]
    pub request_timeout_secs: u64,
}

pub async fn run_cli() -> Result<()> {
    let cli = Cli::parse();
    if let Some(path) = cli.prose_file {
        crate::workloads::set_prose(std::fs::read_to_string(path)?)?;
    }
    match cli.command {
        Command::Plan {
            profile,
            lane,
            soak_mins,
        } => {
            let plan = build_execution_plan(profile, lane, soak_mins);
            print!("{}", plan.format_table());
            Ok(())
        }
        Command::GenManifest {
            seed,
            items_per_category,
            out,
        } => {
            let manifest = crate::workloads::generate_corpus_manifest(seed, items_per_category)?;
            let body = serde_json::to_string_pretty(&manifest)?;
            fs::write(&out, body)?;
            println!(
                "Wrote {} ({} entries, sha256={})",
                out.display(),
                manifest.entries.len(),
                manifest.manifest_sha256
            );
            Ok(())
        }
        Command::Run(args) => {
            let effective_seed = args.holdout_seed.unwrap_or(args.seed);
            let run_cfg = crate::loadgen::RunConfig {
                base_url: args.base_url,
                model: args.model,
                engine_label: args.engine_label,
                profile: args.profile,
                lane: args.lane,
                seed: effective_seed,
                is_holdout: args.holdout_seed.is_some(),
                include_vision: !args.no_vision,
                soak_mins: args.soak_mins,
                ws_path: args.ws_path,
                ws_subprotocol: args.ws_subprotocol,
                boot_cmd: args.boot_cmd,
                scenarios: args.scenarios,
                out_dir: args.out,
                parity_peer: args.parity_peer,
                weights_dir: args.weights_dir,
                weights_hash: args.weights_hash,
                tokenizer_hash: args.tokenizer_hash,
                quantization: args.quantization,
                reasoning_effort: args.reasoning_effort,
                idle_baseline_secs: args.idle_baseline_secs,
                max_temp_delta_c: args.max_temp_delta_c,
                max_parity_age_secs: args.max_parity_age_secs,
                allowed_server_pids: args.allowed_server_pids,
                telemetry_interval_ms: args.telemetry_interval_ms,
                room_temp_c: args.room_temp_c,
            };
            let run_dir = crate::loadgen::execute_run(&run_cfg).await?;
            println!("Run completed: {}", run_dir.display());
            Ok(())
        }
        Command::ParityCapture(args) => {
            if let Err(reason) = parse_reasoning_effort_override(args.reasoning_effort.as_deref()) {
                bail!("PARITY_CAPTURE_INVALID: {reason}");
            }
            let opts = crate::parity::ParityCaptureOptions {
                host_label: args.host_label,
                profile: args.profile,
                seed: args.seed,
                scenarios: args.scenarios,
                weights_dir: args.weights_dir,
                weights_hash: args.weights_hash,
                tokenizer_hash: args.tokenizer_hash,
                quantization: args.quantization,
                reasoning_effort: args.reasoning_effort,
                idle_baseline_secs: args.idle_baseline_secs,
                allowed_server_pids: args.allowed_server_pids,
                room_temp_c: args.room_temp_c,
                workload_manifest_sha256: None,
            };
            let snap = crate::parity::capture_local_parity_snapshot(&opts).await?;
            if let Some(parent) = args.out.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let json = crate::telemetry::redact_string(&serde_json::to_string_pretty(&snap)?);
            fs::write(&args.out, json)?;
            println!("Parity snapshot written to {}", args.out.display());
            Ok(())
        }
        Command::ParityCheck {
            a,
            b,
            out,
            max_temp_delta_c,
            mem_avail_tol_pct,
            max_parity_age_secs,
        } => {
            let snap_a: crate::parity::RuntimeParitySnapshot =
                serde_json::from_str(&fs::read_to_string(&a)?)?;
            let snap_b: crate::parity::RuntimeParitySnapshot =
                serde_json::from_str(&fs::read_to_string(&b)?)?;
            let policy = crate::parity::ParityCheckPolicy {
                mem_available_rel_tol: (mem_avail_tol_pct / 100.0).max(0.0),
                max_temp_delta_c,
                max_parity_age_secs,
            };
            let report = crate::parity::diff_parity_snapshots(&snap_a, &snap_b, &policy);
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            fs::write(
                &out,
                crate::telemetry::redact_string(&serde_json::to_string_pretty(&report)?),
            )?;
            if !report.passed {
                for m in &report.mismatches {
                    eprintln!(
                        "[PARITY MISMATCH] {}: {} (a={}, b={})",
                        m.field, m.reason, m.host_a, m.host_b
                    );
                }
                bail!(
                    "PARITY_CHECK_FAILED: {} mismatch(es); report saved to {}",
                    report.mismatches.len(),
                    out.display()
                );
            }
            println!("PARITY PASS: 0 mismatches; report saved to {}", out.display());
            Ok(())
        }
        Command::AttachProfile { run, ncu_csv } => {
            let raw = fs::read_to_string(&ncu_csv)
                .with_context(|| format!("failed to read ncu CSV at {}", ncu_csv.display()))?;
            let metrics = crate::telemetry::parse_ncu_csv(&raw)?;
            let dest = run.join("profile_subset.json");
            fs::write(
                &dest,
                crate::telemetry::redact_string(&serde_json::to_string_pretty(&metrics)?),
            )?;
            println!(
                "Attached sampled profiler subset ({} kernels) to {}",
                metrics.kernels_sampled,
                dest.display()
            );
            Ok(())
        }
        Command::HoldoutCommit { out_seed_file } => {
            let (seed, digest) = generate_holdout_seed()?;
            if let Some(parent) = out_seed_file.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            fs::write(&out_seed_file, format!("{seed}\n"))?;
            println!("HOLDOUT_COMMIT_SHA256={digest}");
            println!(
                "Saved unrevealed holdout seed to {} (do not commit seed file before running)",
                out_seed_file.display()
            );
            Ok(())
        }
        Command::Report {
            runs,
            preregistration,
            out,
            profile_subset_json,
        } => {
            if !preregistration.exists() {
                bail!(
                    "preregistration manifest not found at {} (pass --preregistration <path>)",
                    preregistration.display()
                );
            }
            let raw = fs::read_to_string(&preregistration)?;
            let val: serde_json::Value = serde_json::from_str(&raw)?;
            verify_config_matches_preregistration(&val)?;
            crate::report::regenerate_report_with_options(
                &runs,
                &out,
                &crate::report::ReportOptions {
                    profile_subset_json,
                    ..crate::report::ReportOptions::default()
                },
            )?;
            println!("Report written to {}", out.display());
            Ok(())
        }
        Command::Compare {
            run_a,
            run_b,
            preregistration,
            out,
            profile_subset_json,
            max_temp_delta_c,
            mem_avail_tol_pct,
            max_parity_age_secs,
        } => {
            if !preregistration.exists() {
                bail!(
                    "preregistration manifest not found at {} (pass --preregistration <path>)",
                    preregistration.display()
                );
            }
            let raw = fs::read_to_string(&preregistration)?;
            let val: serde_json::Value = serde_json::from_str(&raw)?;
            verify_config_matches_preregistration(&val)?;
            crate::report::regenerate_report_with_options(
                &[run_a, run_b],
                &out,
                &crate::report::ReportOptions {
                    profile_subset_json,
                    parity_policy: crate::parity::ParityCheckPolicy {
                        mem_available_rel_tol: (mem_avail_tol_pct / 100.0).max(0.0),
                        max_temp_delta_c,
                        max_parity_age_secs,
                    },
                },
            )?;
            println!("Comparison report written to {}", out.display());
            Ok(())
        }
        Command::HwEquiv { out, compare_with } => {
            let local = crate::telemetry::run_hw_equiv_local()?;
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            fs::write(&out, serde_json::to_string_pretty(&local)?)?;
            println!("Hardware equivalence fingerprint written to {}", out.display());
            if let Some(other_path) = compare_with {
                let other: crate::telemetry::HwEquivReport =
                    serde_json::from_str(&fs::read_to_string(&other_path)?)?;
                let verdict = crate::telemetry::compare_hw_equiv(&local, &other);
                println!("{}", serde_json::to_string_pretty(&verdict)?);
                if !verdict.passed {
                    bail!("HW_EQUIV_FAILED: {}", verdict.reasons.join("; "));
                }
            }
            Ok(())
        }
        Command::AuditArtifacts { dir } => {
            let findings = crate::report::audit_directory(&dir)?;
            if findings.is_empty() {
                println!("AUDIT PASS: 0 hygiene findings in {}", dir.display());
                Ok(())
            } else {
                for f in &findings {
                    eprintln!("[{}] {} -> {}", f.rule, f.path, f.detail);
                }
                bail!(
                    "AUDIT FAILED: {} hygiene finding(s) in {}",
                    findings.len(),
                    dir.display()
                );
            }
        }
        Command::NetemCleanup { iface } => {
            crate::telemetry::cleanup_netem(&iface)?;
            println!("netem cleanup completed for interface {iface}");
            Ok(())
        }
        Command::SectorPlan {
            gpu,
            max_concurrency,
            context_ladder,
        } => {
            let plan = crate::sectors::build_sector_plan(
                gpu,
                max_concurrency,
                context_ladder.as_deref(),
            );
            print!("{}", plan.format_table());
            Ok(())
        }
        Command::Sectors(args) => {
            let sectors = crate::sectors::SectorId::parse_list(&args.sectors)?;
            let mut cfg =
                crate::sectors::SectorRunConfig::default_for(args.gpu, &args.base_url, &args.model);
            if let Some(label) = args.engine_label {
                cfg.engine_label = label;
            }
            cfg.sectors = sectors;
            cfg.seed = args.seed;
            cfg.kv_cache_dtype = args.kv_dtype;
            cfg.out_dir = args.out;
            cfg.weights_file = args.weights_file;
            cfg.weights_bytes_override = args.weights_bytes;
            cfg.boot_cmd = args.boot_cmd;
            cfg.warm_boot_cmd = args.warm_boot_cmd;
            cfg.ready_timeout_secs = args.ready_timeout_secs;
            cfg.plain_base_url = args.plain_base_url;
            cfg.plain_json_base_url = args.plain_json_base_url;
            cfg.coding_file = args.coding_file;
            cfg.coding_prefix_tokens = args.coding_prefix_tokens;
            cfg.coding_turns = args.coding_turns;
            cfg.c1_runs = args.c1_runs;
            cfg.max_concurrency = args.max_concurrency;
            cfg.context_ladder_override = args.context_ladder;
            if let Some(aw) = args.active_weight_gb {
                if !aw.is_finite() || aw <= 0.0 {
                    anyhow::bail!(
                        "invalid --active-weight-gb '{aw}': must be a finite positive number"
                    );
                }
                cfg.active_weight_gb = aw;
                cfg.active_weight_gb_source = "cli_override".to_string();
            }
            cfg.draft_head_bytes = args.draft_head_bytes;
            cfg.json_runs = args.json_runs;
            cfg.vision_runs = args.vision_runs;
            cfg.include_vision = !args.no_vision;
            cfg.decode_peers = args.decode_peers;
            cfg.mixed_prefill_tokens = args.mixed_prefill_tokens;
            cfg.max_completion_tokens = args.max_completion_tokens;
            cfg.request_timeout_secs = args.request_timeout_secs;
            let report = crate::sectors::run_sectors(&cfg).await?;
            println!(
                "Sector suite completed: {} (kv_policy={}, allow_4bit_kv={})",
                cfg.out_dir.join("sectors_report.json").display(),
                report.kv_cache_policy,
                report.allow_4bit_kv
            );
            Ok(())
        }
    }
}
