use crate::config::PUBLIC_SEED;
use crate::loadgen::MethodCard;
use crate::metrics::{
    apply_holm_bonferroni, bootstrap_diff_and_ratio, censored_quantile, empirical_quantile,
    evaluate_verdict, sha256_file_hex, student_t_log_ratio_ci,
    verify_ledger_chain_and_collect_entries, ComparisonVerdict, LedgerEntry, QuantileResult,
    RequestOutcome, RequestRecord,
};
use crate::parity::{
    diff_parity_snapshots, ParityCheckPolicy, RuntimeParityReport, SINGLE_HOST_PARITY_STATUS,
};
use crate::telemetry::{
    csv_escape, redact_string, ProfileSubsetMetrics, ThermalSummary, ON_DEVICE_POWER_LABEL,
    THERMAL_TELEMETRY_CSV_HEADER,
};
use anyhow::{bail, Context, Result};
use regex::Regex;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// SHA-256 digests of normalized lowercase forbidden tokens (zero plaintext banned strings in repo).
const BANNED_TOKEN_SHA256: [&str; 10] = [
    "84e2cdb7a166d1671bc5e2abc1e78b59777dd1f863d3c5b05d09c2dd088444c2",
    "ec8207a3dde607f7867f8f5390915018488b877761306ffd4ef099f9b3ee16a1",
    "6c87e5496f592f3c5af16c684e6edae23fd291553049e83f6f85afb74530495c",
    "e92b61933192be76cddb706729aeeba25c63c1baa048ab7570d8a2c85280b5c6",
    "765449947a575cdbb494cb9458530362b2f8769e0bc22e5ec521938e76d6d95c",
    "76e3c7bfe641ea125c0c2e1c5f89349e17b352ed128d528de2443794e7acf870",
    "c8c175e4fd9aacec1feb6971258fe0435cbaac3faa03eae782c1005bec89d007",
    "4cc4c2fc734a3f50b6830fa0ec3d87f8a5b3bb8e603b5350a55e4755ab4d5b18",
    "c5ac68b21917fbb418013e52e0b4bf75b284ba12128566a3ddf380284adb14fe",
    "f5df5d8e2f089dedd498e88d409432bf09a51b90dabeb86165461228940367bc",
];

#[derive(Debug, Clone)]
pub struct HygieneFinding {
    pub path: String,
    pub rule: String,
    pub detail: String,
}

fn ipv4_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b").unwrap())
}

fn secret_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(sk-[a-z0-9_-]{16,}|ghp_[a-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----)").unwrap()
    })
}

fn nvml_uuid_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        )
        .unwrap()
    })
}

fn token_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9_]+").unwrap())
}

fn sha256_hex(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    hex::encode(h.finalize())
}

pub fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

pub fn scan_text_for_hygiene(label: &str, content: &str) -> Vec<HygieneFinding> {
    let mut findings = Vec::new();

    if content.contains('\u{2014}') {
        findings.push(HygieneFinding {
            path: label.to_string(),
            rule: "EM_DASH".to_string(),
            detail: "Found forbidden Unicode em dash (U+2014)".to_string(),
        });
    }
    if content.contains('\u{2013}') {
        findings.push(HygieneFinding {
            path: label.to_string(),
            rule: "EN_DASH".to_string(),
            detail: "Found forbidden Unicode en dash (U+2013)".to_string(),
        });
    }

    for cap in ipv4_regex().captures_iter(content) {
        let octets: Option<[u8; 4]> = (1..=4)
            .map(|i| cap[i].parse::<u8>().ok())
            .collect::<Option<Vec<u8>>>()
            .and_then(|v| v.try_into().ok());
        if let Some(o) = octets {
            let ip = Ipv4Addr::from(o);
            if !ip.is_loopback() && !ip.is_unspecified() {
                findings.push(HygieneFinding {
                    path: label.to_string(),
                    rule: "NON_LOOPBACK_IPV4".to_string(),
                    detail: format!("Found non-loopback IPv4 literal {ip}"),
                });
            }
        }
    }

    if let Some(m) = secret_regex().find(content) {
        findings.push(HygieneFinding {
            path: label.to_string(),
            rule: "SECRET_PATTERN".to_string(),
            detail: format!(
                "Matched credential pattern starting with '{}'",
                &m.as_str()[..m.as_str().len().min(8)]
            ),
        });
    }

    if let Some(m) = nvml_uuid_regex().find(content) {
        findings.push(HygieneFinding {
            path: label.to_string(),
            rule: "UNREDACTED_GPU_UUID".to_string(),
            detail: format!("Found unredacted NVML GPU UUID '{}'", &m.as_str()[..12]),
        });
    }

    for m in token_regex().find_iter(content) {
        let lower = m.as_str().to_ascii_lowercase();
        let digest = sha256_hex(&lower);
        if BANNED_TOKEN_SHA256.contains(&digest.as_str()) {
            findings.push(HygieneFinding {
                path: label.to_string(),
                rule: "BANNED_TOKEN_HASH".to_string(),
                detail: format!("Matched hashed deny-list digest {digest}"),
            });
        }
    }

    findings
}

fn collect_audit_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if matches!(name_str.as_ref(), "target" | ".git" | "node_modules") {
                continue;
            }
            collect_audit_files(&path, out)?;
        } else if path.is_file() {
            if name_str == "Cargo.lock" {
                continue;
            }
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if matches!(
                ext,
                "rs" | "md" | "json" | "jsonl" | "toml" | "html" | "svg" | "txt" | "csv"
            ) || name_str == "LICENSE"
            {
                out.push(path);
            }
        }
    }
    Ok(())
}

pub fn audit_directory(dir: &Path) -> Result<Vec<HygieneFinding>> {
    let mut files = Vec::new();
    collect_audit_files(dir, &mut files)?;
    files.sort();
    let mut findings = Vec::new();
    for path in files {
        let content = fs::read_to_string(&path)?;
        let label = path.display().to_string();
        findings.extend(scan_text_for_hygiene(&label, &content));
    }
    Ok(findings)
}

enum LoadedSideFile<T> {
    Present(T),
    Missing,
    Corrupt(String),
    Tampered(String),
}

impl<T> LoadedSideFile<T> {
    fn as_present(&self) -> Option<&T> {
        match self {
            Self::Present(v) => Some(v),
            Self::Missing | Self::Corrupt(_) | Self::Tampered(_) => None,
        }
    }
}

struct LoadedRun {
    dir: PathBuf,
    card: MethodCard,
    records: Vec<RequestRecord>,
    thermal_summary: LoadedSideFile<ThermalSummary>,
    parity_report: LoadedSideFile<RuntimeParityReport>,
    thermal_csv_error: Option<String>,
    profile_subset: Option<ProfileSubsetMetrics>,
}

impl LoadedRun {
    fn side_file_invalid_reasons(&self) -> Vec<String> {
        let mut reasons = Vec::new();
        match &self.thermal_summary {
            LoadedSideFile::Present(ts) => {
                if !ts.run_valid {
                    reasons.extend(ts.invalid_reasons.clone());
                }
                if self.card.thermal_comparable == Some(false) && ts.comparable {
                    reasons.push(
                        "thermal_summary.json disagrees with method_card.json thermal_comparable=false"
                            .to_string(),
                    );
                }
                if self.card.valid && !ts.run_valid {
                    reasons.push(
                        "thermal_summary.json run_valid=false disagrees with method_card.json valid=true"
                            .to_string(),
                    );
                }
            }
            LoadedSideFile::Missing => {
                reasons.push("thermal_summary.json missing (fail closed)".to_string());
            }
            LoadedSideFile::Corrupt(e) => {
                reasons.push(format!("thermal_summary.json corrupt: {e}"));
            }
            LoadedSideFile::Tampered(e) => {
                reasons.push(format!("thermal_summary.json tampered: {e}"));
            }
        }
        match &self.parity_report {
            LoadedSideFile::Present(_) => {}
            LoadedSideFile::Missing => {
                reasons.push("runtime_parity_report.json missing (fail closed)".to_string());
            }
            LoadedSideFile::Corrupt(e) => {
                reasons.push(format!("runtime_parity_report.json corrupt: {e}"));
            }
            LoadedSideFile::Tampered(e) => {
                reasons.push(format!("runtime_parity_report.json tampered: {e}"));
            }
        }
        if let Some(ref e) = self.thermal_csv_error {
            reasons.push(e.clone());
        }
        reasons
    }

    fn is_strictly_valid(&self) -> bool {
        self.card.valid
            && matches!(self.thermal_summary, LoadedSideFile::Present(ref ts) if ts.run_valid)
            && matches!(self.parity_report, LoadedSideFile::Present(_))
            && self.thermal_csv_error.is_none()
            && self.side_file_invalid_reasons().is_empty()
    }
}

fn load_verified_json_side_file<T: serde::de::DeserializeOwned>(
    path: &Path,
    label: &str,
    expected_card_sha: Option<&str>,
    expected_ledger_sha: Option<&str>,
) -> LoadedSideFile<T> {
    if !path.exists() {
        return LoadedSideFile::Missing;
    }
    if let Ok(actual_sha) = sha256_file_hex(path) {
        if let Some(exp) = expected_card_sha
            && !exp.is_empty()
            && actual_sha != exp
        {
            return LoadedSideFile::Tampered(format!(
                "{label} SHA-256 mismatch against method_card.json"
            ));
        }
        if let Some(exp) = expected_ledger_sha
            && !exp.is_empty()
            && actual_sha != exp
        {
            return LoadedSideFile::Tampered(format!(
                "{label} SHA-256 mismatch against ledger.jsonl"
            ));
        }
    }
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => return LoadedSideFile::Corrupt(format!("failed to read {label}: {e}")),
    };
    match serde_json::from_str::<T>(&raw) {
        Ok(parsed) => LoadedSideFile::Present(parsed),
        Err(e) => LoadedSideFile::Corrupt(format!("invalid JSON in {label}: {e}")),
    }
}

fn load_run_dir(dir: &Path, ledger_entry: Option<&LedgerEntry>) -> Result<LoadedRun> {
    let card_raw = fs::read_to_string(dir.join("method_card.json"))
        .with_context(|| format!("missing method_card.json in {}", dir.display()))?;
    let card: MethodCard = serde_json::from_str(&card_raw)?;

    let req_file = fs::File::open(dir.join("requests.jsonl"))
        .with_context(|| format!("missing requests.jsonl in {}", dir.display()))?;
    let reader = BufReader::new(req_file);
    let mut records = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        records.push(serde_json::from_str(&line)?);
    }

    let thermal_summary = load_verified_json_side_file::<ThermalSummary>(
        &dir.join("thermal_summary.json"),
        "thermal_summary.json",
        card.thermal_summary_sha256.as_deref(),
        ledger_entry.map(|e| e.thermal_summary_sha256.as_str()),
    );
    let parity_report = load_verified_json_side_file::<RuntimeParityReport>(
        &dir.join("runtime_parity_report.json"),
        "runtime_parity_report.json",
        card.runtime_parity_report_sha256.as_deref(),
        ledger_entry.map(|e| e.runtime_parity_report_sha256.as_str()),
    );

    let csv_path = dir.join("thermal_telemetry.csv");
    let thermal_csv_error = if let Some(ref exp_sha) = card.thermal_telemetry_csv_sha256
        && !exp_sha.is_empty()
    {
        if !csv_path.exists() {
            Some("thermal_telemetry.csv missing (digest recorded in method_card.json)".to_string())
        } else {
            match sha256_file_hex(&csv_path) {
                Ok(actual) if actual != *exp_sha => Some(
                    "thermal_telemetry.csv SHA-256 mismatch against method_card.json".to_string(),
                ),
                Err(e) => Some(format!("failed to hash thermal_telemetry.csv: {e}")),
                Ok(_) => None,
            }
        }
    } else {
        None
    };

    let profile_subset = fs::read_to_string(dir.join("profile_subset.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<ProfileSubsetMetrics>(&s).ok());

    Ok(LoadedRun {
        dir: dir.to_path_buf(),
        card,
        records,
        thermal_summary,
        parity_report,
        thermal_csv_error,
        profile_subset,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CellStatus {
    Passed,
    Failed,
    Na,
    Invalid,
}

#[derive(Debug, Clone, Copy)]
enum MetricKind {
    TtftMs,
    TpotMs,
    WaveGoodputTokS,
    WaveGoodputReqS,
    BootReadyReplicatesMs,
    N128k,
    B1Power,
    B4Isolation,
    B5Jain,
    B6Recovery,
    B7Soak,
    EcuAnnotation,
    RealtimeStatus,
}

struct FixedRow {
    id: &'static str,
    title: &'static str,
    prefix: &'static str,
    metric: MetricKind,
    lower_is_better: bool,
    primary_win_row: bool,
}

/// Fixed row IDs aligned 1:1 with `preregistration.json`'s `primary_win_rows_holm_corrected`.
const FIXED_SCOREBOARD_ROWS: [FixedRow; 17] = [
    FixedRow {
        id: "H1_warm_8k_ttft_p50",
        title: "H1 Warm 8K Prefix TTFT p50 (ms)",
        prefix: "H1_warm_8k",
        metric: MetricKind::TtftMs,
        lower_is_better: true,
        primary_win_row: true,
    },
    FixedRow {
        id: "H1_cold_8k_ttft_p50",
        title: "H1 Cold 8K Prefix TTFT p50 (ms)",
        prefix: "H1_cold_8k",
        metric: MetricKind::TtftMs,
        lower_is_better: true,
        primary_win_row: true,
    },
    FixedRow {
        id: "H2_cold_boot_ready_ms",
        title: "H2 Cold Boot Ready (ms)",
        prefix: "H2",
        metric: MetricKind::BootReadyReplicatesMs,
        lower_is_better: true,
        primary_win_row: true,
    },
    FixedRow {
        id: "H3_c8_aggregate_goodput_tok_s",
        title: "H3 C=8 Wave Aggregate Goodput (tok/s, higher=better)",
        prefix: "H3_c8",
        metric: MetricKind::WaveGoodputTokS,
        lower_is_better: false,
        primary_win_row: true,
    },
    FixedRow {
        id: "H3_c16_aggregate_goodput_tok_s",
        title: "H3 C=16 Wave Aggregate Goodput (tok/s, higher=better)",
        prefix: "H3_c16",
        metric: MetricKind::WaveGoodputTokS,
        lower_is_better: false,
        primary_win_row: true,
    },
    FixedRow {
        id: "H4_c1_1k_prose_tpot_p50",
        title: "H4 C=1 1K Prose TPOT p50 (ms)",
        prefix: "H4_c1_1k_prose",
        metric: MetricKind::TpotMs,
        lower_is_better: true,
        primary_win_row: true,
    },
    FixedRow {
        id: "H4_c1_1k_json_tpot_p50",
        title: "H4 C=1 1K Strict JSON TPOT p50 (ms)",
        prefix: "H4_c1_1k_json",
        metric: MetricKind::TpotMs,
        lower_is_better: true,
        primary_win_row: true,
    },
    FixedRow {
        id: "B2_standard_slo_goodput_req_s",
        title: "B2 Standard SLO Wave Goodput (req/s, higher=better)",
        prefix: "B2_standard_slo",
        metric: MetricKind::WaveGoodputReqS,
        lower_is_better: false,
        primary_win_row: true,
    },
    FixedRow {
        id: "N128K",
        title: "N128K Dedicated 116K Clean-Prose Needle",
        prefix: "N128K",
        metric: MetricKind::N128k,
        lower_is_better: false,
        primary_win_row: false,
    },
    FixedRow {
        id: "B1_power_cost",
        title: "B1 Power & Cost (J/tok & $/1M tok)",
        prefix: "B1",
        metric: MetricKind::B1Power,
        lower_is_better: true,
        primary_win_row: false,
    },
    FixedRow {
        id: "B3_cancel",
        title: "B3 Concurrent Cancel Peer TTFT (ms)",
        prefix: "B3_peer",
        metric: MetricKind::TtftMs,
        lower_is_better: true,
        primary_win_row: false,
    },
    FixedRow {
        id: "B4_isolation",
        title: "B4 ZDR & Cross-Tenant Isolation",
        prefix: "B4",
        metric: MetricKind::B4Isolation,
        lower_is_better: false,
        primary_win_row: false,
    },
    FixedRow {
        id: "B5_jain_fairness",
        title: "B5 Normalized Jain Fairness (higher=better)",
        prefix: "B5",
        metric: MetricKind::B5Jain,
        lower_is_better: false,
        primary_win_row: false,
    },
    FixedRow {
        id: "B6_recovery",
        title: "B6 Overload Step-Down Recovery Pass Rate",
        prefix: "B6_recovery",
        metric: MetricKind::B6Recovery,
        lower_is_better: false,
        primary_win_row: false,
    },
    FixedRow {
        id: "B7_soak",
        title: "B7/S3 Post-Warmup Soak MemAvailable Drift (MiB/hr)",
        prefix: "B7",
        metric: MetricKind::B7Soak,
        lower_is_better: true,
        primary_win_row: false,
    },
    FixedRow {
        id: "S1_S5_ecu",
        title: "S1-S5 ECU Showcase (Annotation)",
        prefix: "S",
        metric: MetricKind::EcuAnnotation,
        lower_is_better: false,
        primary_win_row: false,
    },
    FixedRow {
        id: "W1_W6_realtime",
        title: "W1-W6 Realtime WS / Fallback",
        prefix: "W",
        metric: MetricKind::RealtimeStatus,
        lower_is_better: true,
        primary_win_row: false,
    },
];

struct CellSummary {
    text: String,
    series: Vec<f64>,
    sufficient_n: bool,
    use_wave_student_t: bool,
    status: CellStatus,
}

fn summarize_row_cell(run: &LoadedRun, row: &FixedRow) -> CellSummary {
    if !run.card.valid {
        let reason = run.card.invalid_reason.as_deref().unwrap_or("INVALID");
        return CellSummary {
            text: format!("INVALID ({reason})"),
            series: Vec::new(),
            sufficient_n: false,
            use_wave_student_t: false,
            status: CellStatus::Invalid,
        };
    }

    match row.metric {
        MetricKind::BootReadyReplicatesMs => {
            if run.card.h2_boot_samples_ms.len() >= 3 {
                let mut sorted = run.card.h2_boot_samples_ms.clone();
                sorted.sort_by(|a, b| a.total_cmp(b));
                let med = empirical_quantile(&sorted, 0.50);
                CellSummary {
                    text: format!("{med:.2} ms (n={} boots)", sorted.len()),
                    series: run.card.h2_boot_samples_ms.clone(),
                    sufficient_n: true,
                    use_wave_student_t: true,
                    status: CellStatus::Passed,
                }
            } else if run.card.h2_status.starts_with("N/A") {
                CellSummary {
                    text: run.card.h2_status.clone(),
                    series: Vec::new(),
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: CellStatus::Na,
                }
            } else {
                CellSummary {
                    text: run.card.h2_status.clone(),
                    series: Vec::new(),
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: CellStatus::Failed,
                }
            }
        }
        MetricKind::WaveGoodputTokS => {
            let vals: Vec<f64> = run
                .card
                .wave_summaries
                .iter()
                .filter(|w| w.scenario == row.prefix)
                .map(|w| w.aggregate_goodput_tok_s)
                .collect();
            if vals.is_empty() {
                return CellSummary {
                    text: "N/A (not run in profile)".to_string(),
                    series: Vec::new(),
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: CellStatus::Na,
                };
            }
            let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
            let suff = vals.len() >= 3;
            let status = if suff && mean > 0.0 {
                CellStatus::Passed
            } else {
                CellStatus::Failed
            };
            CellSummary {
                text: format!("{mean:.1} tok/s (waves={})", vals.len()),
                series: vals,
                sufficient_n: suff,
                use_wave_student_t: true,
                status,
            }
        }
        MetricKind::WaveGoodputReqS => {
            let vals: Vec<f64> = run
                .card
                .wave_summaries
                .iter()
                .filter(|w| w.scenario == row.prefix)
                .map(|w| w.slo_goodput_req_s)
                .collect();
            if vals.is_empty() {
                return CellSummary {
                    text: "N/A (not run in profile)".to_string(),
                    series: Vec::new(),
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: CellStatus::Na,
                };
            }
            let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
            let suff = vals.len() >= 3;
            let status = if suff && mean > 0.0 {
                CellStatus::Passed
            } else {
                CellStatus::Failed
            };
            CellSummary {
                text: format!("{mean:.2} req/s (waves={})", vals.len()),
                series: vals,
                sufficient_n: suff,
                use_wave_student_t: true,
                status,
            }
        }
        MetricKind::N128k => {
            let st = run.card.n128k_status.clone();
            let status = if st.starts_with("PASS") {
                CellStatus::Passed
            } else if st.starts_with("N/A") {
                CellStatus::Na
            } else {
                CellStatus::Failed
            };
            CellSummary {
                text: st,
                series: Vec::new(),
                sufficient_n: false,
                use_wave_student_t: false,
                status,
            }
        }
        MetricKind::B1Power => match &run.card.power_attribution {
            Some(p) => CellSummary {
                text: format!(
                    "{:.2} J/tok total ({:.2} above-idle), ${:.3}/1M tok [{:?}]",
                    p.total_joules_per_valid_tok,
                    p.above_idle_joules_per_valid_tok,
                    p.usd_per_1m_valid_tok,
                    p.power_source
                ),
                series: vec![p.total_joules_per_valid_tok],
                sufficient_n: false,
                use_wave_student_t: false,
                status: CellStatus::Passed,
            },
            None => CellSummary {
                text: "N/A".to_string(),
                series: Vec::new(),
                sufficient_n: false,
                use_wave_student_t: false,
                status: CellStatus::Na,
            },
        },
        MetricKind::B4Isolation => {
            let status_txt = run.card.b4_isolation_status.clone();
            let status = if status_txt.starts_with("PASS") {
                CellStatus::Passed
            } else if status_txt.starts_with("N/A") {
                CellStatus::Na
            } else {
                CellStatus::Failed
            };
            CellSummary {
                text: status_txt,
                series: Vec::new(),
                sufficient_n: false,
                use_wave_student_t: false,
                status,
            }
        }
        MetricKind::B5Jain => match run.card.b5_normalized_jain {
            Some(j) => CellSummary {
                text: format!("J={j:.3}"),
                series: vec![j],
                sufficient_n: false,
                use_wave_student_t: false,
                status: CellStatus::Passed,
            },
            None => CellSummary {
                text: "N/A (not run in profile)".to_string(),
                series: Vec::new(),
                sufficient_n: false,
                use_wave_student_t: false,
                status: CellStatus::Na,
            },
        },
        MetricKind::B6Recovery => match run.card.b6_recovery_pass_rate {
            Some(rate) => CellSummary {
                text: format!("{:.1}% recovery pass", rate * 100.0),
                series: vec![rate],
                sufficient_n: false,
                use_wave_student_t: false,
                status: if rate >= 0.95 {
                    CellStatus::Passed
                } else {
                    CellStatus::Failed
                },
            },
            None => CellSummary {
                text: "N/A (not run in profile)".to_string(),
                series: Vec::new(),
                sufficient_n: false,
                use_wave_student_t: false,
                status: CellStatus::Na,
            },
        },
        MetricKind::B7Soak => match run.card.b7_mem_drift_mib_per_hr {
            Some(d) => CellSummary {
                text: format!("{d:.2} MiB/hr"),
                series: vec![d],
                sufficient_n: false,
                use_wave_student_t: false,
                status: if d > 64.0 {
                    CellStatus::Failed
                } else {
                    CellStatus::Passed
                },
            },
            None => CellSummary {
                text: "N/A (non-Linux or not run)".to_string(),
                series: Vec::new(),
                sufficient_n: false,
                use_wave_student_t: false,
                status: CellStatus::Na,
            },
        },
        MetricKind::EcuAnnotation => {
            if !run.card.ecu_probe_enabled {
                CellSummary {
                    text: "N/A (ECU probe disabled on neutral headline lane)".to_string(),
                    series: Vec::new(),
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: CellStatus::Na,
                }
            } else {
                let s_count = run
                    .records
                    .iter()
                    .filter(|r| r.scenario.starts_with('S'))
                    .count();
                CellSummary {
                    text: format!("Annotated ({s_count} S-suite requests + ECU telemetry)"),
                    series: Vec::new(),
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: if s_count > 0 {
                        CellStatus::Passed
                    } else {
                        CellStatus::Failed
                    },
                }
            }
        }
        MetricKind::RealtimeStatus => {
            if run.card.w_turns_attempted == 0 {
                CellSummary {
                    text: "N/A (non-realtime lane or not run)".to_string(),
                    series: Vec::new(),
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: CellStatus::Na,
                }
            } else if run.card.ws_supported {
                let all_ok = run.card.w_turns_succeeded == run.card.w_turns_attempted;
                CellSummary {
                    text: format!(
                        "WS ({}/{} turns ok)",
                        run.card.w_turns_succeeded, run.card.w_turns_attempted
                    ),
                    series: Vec::new(),
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: if all_ok {
                        CellStatus::Passed
                    } else {
                        CellStatus::Failed
                    },
                }
            } else {
                let ok = run.card.w_turns_succeeded > 0;
                CellSummary {
                    text: format!(
                        "HTTP fallback ({}/{} turns ok; WS N/A)",
                        run.card.w_turns_succeeded, run.card.w_turns_attempted
                    ),
                    series: Vec::new(),
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: if ok {
                        CellStatus::Passed
                    } else {
                        CellStatus::Failed
                    },
                }
            }
        }
        MetricKind::TtftMs | MetricKind::TpotMs => {
            let matching: Vec<&RequestRecord> = run
                .records
                .iter()
                .filter(|r| r.scenario.starts_with(row.prefix))
                .collect();
            if matching.is_empty() {
                return CellSummary {
                    text: "N/A (not run in profile)".to_string(),
                    series: Vec::new(),
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: CellStatus::Na,
                };
            }

            let samples: Vec<(f64, bool)> = matching
                .iter()
                .map(|r| {
                    let ok = !r.outcome.is_slo_failure();
                    let val = match row.metric {
                        MetricKind::TpotMs => r.tpot_ms.unwrap_or(f64::INFINITY),
                        _ => r.ttft_content_ms.unwrap_or(f64::INFINITY),
                    };
                    (val, ok)
                })
                .collect();

            let raw_vals: Vec<f64> = samples
                .iter()
                .map(|&(v, ok)| if ok && v.is_finite() { v } else { f64::INFINITY })
                .collect();

            let ok_n = matching
                .iter()
                .filter(|r| r.outcome == RequestOutcome::OkValid)
                .count();

            match censored_quantile(&samples, 0.50) {
                QuantileResult::Value { censored, n, .. } => CellSummary {
                    text: format!("{censored:.2} (n={n}, ok={ok_n})"),
                    series: raw_vals,
                    sufficient_n: true,
                    use_wave_student_t: false,
                    status: if censored.is_finite() {
                        CellStatus::Passed
                    } else {
                        CellStatus::Failed
                    },
                },
                QuantileResult::InsufficientN { n, required } => CellSummary {
                    text: format!("INSUFFICIENT_N (n={n}, need >={required}, ok={ok_n})"),
                    series: raw_vals,
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: CellStatus::Failed,
                },
            }
        }
    }
}

/// P2-4: Strict apples-to-apples comparability check across two runs.
pub fn check_runs_comparable(a: &MethodCard, b: &MethodCard) -> Vec<String> {
    let mut diffs = Vec::new();
    if a.corpus_manifest_sha256 != b.corpus_manifest_sha256 {
        diffs.push("corpus_manifest_sha256 mismatch".to_string());
    }
    if a.lane != b.lane {
        diffs.push(format!(
            "lane mismatch ({} vs {})",
            a.lane.as_str(),
            b.lane.as_str()
        ));
    }
    if a.profile != b.profile {
        diffs.push(format!(
            "profile mismatch ({:?} vs {:?})",
            a.profile, b.profile
        ));
    }
    if a.seed != b.seed {
        diffs.push(format!("seed mismatch ({} vs {})", a.seed, b.seed));
    }
    if a.is_holdout != b.is_holdout {
        diffs.push("holdout flag mismatch".to_string());
    }
    if a.scenarios_executed != b.scenarios_executed {
        diffs.push(format!(
            "scenarios_executed mismatch ({:?} vs {:?})",
            a.scenarios_executed, b.scenarios_executed
        ));
    }
    if a.mix_profile != b.mix_profile {
        diffs.push(format!(
            "mix_profile mismatch ({} vs {})",
            a.mix_profile, b.mix_profile
        ));
    }
    if a.model != b.model {
        diffs.push(format!("model mismatch ({} vs {})", a.model, b.model));
    }
    if a.host_arch != b.host_arch {
        diffs.push(format!(
            "host_arch mismatch ({} vs {})",
            a.host_arch, b.host_arch
        ));
    }
    diffs
}

fn render_pareto_svg(runs: &[LoadedRun]) -> String {
    let mut svg = String::new();
    svg.push_str("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"640\" height=\"320\" viewBox=\"0 0 640 320\">\n");
    svg.push_str("<rect width=\"640\" height=\"320\" fill=\"#ffffff\"/>\n");
    svg.push_str("<text x=\"24\" y=\"28\" font-family=\"monospace\" font-size=\"15\" fill=\"#111827\">PCIFIC Benchmark H3 Throughput vs Latency</text>\n");
    svg.push_str("<line x1=\"60\" y1=\"270\" x2=\"600\" y2=\"270\" stroke=\"#374151\" stroke-width=\"2\"/>\n");
    svg.push_str("<line x1=\"60\" y1=\"50\" x2=\"60\" y2=\"270\" stroke=\"#374151\" stroke-width=\"2\"/>\n");

    let colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"];
    for (idx, run) in runs.iter().enumerate() {
        let color = colors[idx % colors.len()];
        let count = run.records.len().max(1);
        let cx = 120 + (idx * 140) % 440;
        let cy = 220usize.saturating_sub((count * 2).min(140));
        svg.push_str(&format!(
            "<circle cx=\"{cx}\" cy=\"{cy}\" r=\"7\" fill=\"{color}\"/>\n"
        ));
        svg.push_str(&format!(
            "<text x=\"{}\" y=\"{}\" font-family=\"monospace\" font-size=\"12\" fill=\"{color}\">{}</text>\n",
            cx + 12,
            cy + 4,
            escape_html(&run.card.engine_label)
        ));
    }
    svg.push_str("</svg>\n");
    svg
}

/// Evaluates a wave-level throughput/boot comparison using Welch-Satterthwaite Student-t log-ratio CI
/// alongside bootstrap p-value for Holm-Bonferroni correction.
fn compare_wave_replicates(
    a: &[f64],
    b: &[f64],
    lower_is_better: bool,
) -> (ComparisonVerdict, f64) {
    let mean_a = a.iter().sum::<f64>() / (a.len().max(1) as f64);
    let mean_b = b.iter().sum::<f64>() / (b.len().max(1) as f64);
    if mean_a <= 0.0 && mean_b <= 0.0 {
        return (ComparisonVerdict::NoContest, 1.0);
    }
    if !lower_is_better {
        if mean_a > 0.0 && mean_b <= 0.0 {
            return (ComparisonVerdict::Win, 0.0);
        }
        if mean_a <= 0.0 && mean_b > 0.0 {
            return (ComparisonVerdict::Loss, 0.0);
        }
    }

    let rel_imp = if mean_b.abs() < 1e-12 {
        0.0
    } else if lower_is_better {
        (mean_b - mean_a) / mean_b
    } else {
        (mean_a - mean_b) / mean_b
    };

    let cmp = bootstrap_diff_and_ratio(a, b, 0.50, false, lower_is_better, 4_000, PUBLIC_SEED);
    if let Some((lo, hi)) = student_t_log_ratio_ci(a, b) {
        let a_better = if lower_is_better { hi < 1.0 } else { lo > 1.0 };
        let b_better = if lower_is_better { lo > 1.0 } else { hi < 1.0 };
        let verdict = if a_better && rel_imp >= 0.05 {
            ComparisonVerdict::Win
        } else if b_better && rel_imp <= -0.05 {
            ComparisonVerdict::Loss
        } else {
            ComparisonVerdict::Tie
        };
        return (verdict, cmp.p_value_approx);
    }

    (
        evaluate_verdict(true, true, true, &cmp, lower_is_better),
        cmp.p_value_approx,
    )
}

#[derive(Debug, Clone, Default)]
pub struct ReportOptions {
    pub profile_subset_json: Option<PathBuf>,
    pub parity_policy: ParityCheckPolicy,
}

fn fmt_opt_f64_na(v: Option<f64>, decimals: usize, suffix: &str) -> String {
    match v {
        Some(x) => format!("{x:.decimals$}{suffix}"),
        None => "N/A".to_string(),
    }
}

fn fmt_opt_u64_na(v: Option<u64>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "N/A".to_string(),
    }
}

fn fmt_opt_f64_csv(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.3}")).unwrap_or_default()
}

fn fmt_opt_u64_csv(v: Option<u64>) -> String {
    v.map(|x| x.to_string()).unwrap_or_default()
}

fn write_reports_thermal_csvs(runs: &[LoadedRun], out_dir: &Path) -> Result<()> {
    // 1) Publishable per-run summary CSV (RFC 4180 escaped)
    let mut sum_f = File::create(out_dir.join("thermal_summary.csv"))?;
    writeln!(
        sum_f,
        "engine_label,run_id,comparable,run_valid,power_measurement_scope,power_selection_method,\
throttle_telemetry_status,xid_status,cpu_temp_sensor_source,room_temp_c,\
gpu_temp_mean_c,gpu_temp_peak_c,mem_temp_mean_c,mem_temp_peak_c,\
cpu_temp_mean_c,cpu_temp_peak_c,nvme_temp_mean_c,nvme_temp_peak_c,\
sm_clock_baseline_mhz,sm_clock_mean_mhz,sm_clock_min_mhz,sm_clock_max_drop_mhz,sm_clock_max_drop_pct,\
mem_clock_mean_mhz,mem_clock_min_mhz,mem_clock_max_drop_mhz,\
gpu_power_mean_w,gpu_power_peak_w,power_limit_w,soc_power_mean_w,total_on_device_power_mean_w,\
aggregate_output_tok_s,gpu_tokens_per_watt,gpu_plus_soc_tokens_per_watt,total_on_device_tokens_per_watt,\
sw_thermal_s,sw_thermal_pct,hw_thermal_s,hw_thermal_pct,sw_power_cap_s,sw_power_cap_pct,\
hw_slowdown_s,hw_slowdown_pct,hw_power_brake_s,hw_power_brake_pct,\
mem_used_peak_mib,mem_available_min_mib,swap_used_peak_mib,pgmajfault_total,pgfault_total,\
anon_hugepages_peak_mib,shmem_hugepages_peak_mib,hugepages_used_peak_count,\
nvme_read_mean_mib_s,nvme_read_peak_mib_s,nvme_queue_depth_peak,\
cpu_util_mean_pct,cpu_util_peak_pct,cpu_ctxt_switches_mean_per_s,cpu_iowait_mean_pct,\
xid_new_count,ecc_corrected_new,ecc_uncorrected_new,not_comparable_reasons,invalid_reasons"
    )?;

    for run in runs {
        if let Some(ts) = run.thermal_summary.as_present() {
            let s_val = |k: &str| *ts.throttled_seconds_by_reason.get(k).unwrap_or(&0.0);
            let p_val = |k: &str| *ts.throttled_pct_active_by_reason.get(k).unwrap_or(&0.0);
            writeln!(
                sum_f,
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.3},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                csv_escape(&run.card.engine_label),
                csv_escape(&run.card.run_id),
                ts.comparable,
                ts.run_valid,
                csv_escape(&ts.power_measurement_scope),
                csv_escape(&ts.power_selection_method),
                csv_escape(&ts.throttle_telemetry_status),
                csv_escape(&ts.xid_status),
                csv_escape(&ts.cpu_temp_sensor_source),
                fmt_opt_f64_csv(ts.room_temp_c.or(run.card.room_temp_c)),
                fmt_opt_f64_csv(ts.gpu_temp_mean_c),
                fmt_opt_f64_csv(ts.gpu_temp_peak_c),
                fmt_opt_f64_csv(ts.mem_temp_mean_c),
                fmt_opt_f64_csv(ts.mem_temp_peak_c),
                fmt_opt_f64_csv(ts.cpu_temp_mean_c),
                fmt_opt_f64_csv(ts.cpu_temp_peak_c),
                fmt_opt_f64_csv(ts.nvme_temp_mean_c),
                fmt_opt_f64_csv(ts.nvme_temp_peak_c),
                fmt_opt_f64_csv(ts.sm_clock_baseline_mhz),
                fmt_opt_f64_csv(ts.sm_clock_mean_mhz),
                fmt_opt_f64_csv(ts.sm_clock_min_mhz),
                fmt_opt_f64_csv(ts.sm_clock_max_drop_mhz),
                fmt_opt_f64_csv(ts.sm_clock_max_drop_pct),
                fmt_opt_f64_csv(ts.mem_clock_mean_mhz),
                fmt_opt_f64_csv(ts.mem_clock_min_mhz),
                fmt_opt_f64_csv(ts.mem_clock_max_drop_mhz),
                fmt_opt_f64_csv(ts.power_draw_mean_w),
                fmt_opt_f64_csv(ts.power_draw_peak_w),
                fmt_opt_f64_csv(ts.power_limit_w),
                fmt_opt_f64_csv(ts.soc_power_draw_mean_w),
                fmt_opt_f64_csv(ts.total_on_device_power_mean_w),
                ts.aggregate_output_tok_s,
                fmt_opt_f64_csv(ts.gpu_tokens_per_watt),
                fmt_opt_f64_csv(ts.gpu_plus_soc_tokens_per_watt.or(ts.total_on_device_tokens_per_watt)),
                fmt_opt_f64_csv(ts.total_on_device_tokens_per_watt),
                s_val("sw_thermal_slowdown"),
                p_val("sw_thermal_slowdown"),
                s_val("hw_thermal_slowdown"),
                p_val("hw_thermal_slowdown"),
                s_val("sw_power_cap"),
                p_val("sw_power_cap"),
                s_val("hw_slowdown"),
                p_val("hw_slowdown"),
                s_val("hw_power_brake_slowdown"),
                p_val("hw_power_brake_slowdown"),
                fmt_opt_f64_csv(ts.mem_used_peak_mib),
                fmt_opt_f64_csv(ts.mem_available_min_mib),
                fmt_opt_f64_csv(ts.swap_used_peak_mib),
                ts.pgmajfault_total,
                ts.pgfault_total,
                fmt_opt_f64_csv(ts.anon_hugepages_peak_mib),
                fmt_opt_f64_csv(ts.shmem_hugepages_peak_mib),
                fmt_opt_u64_csv(ts.hugepages_used_peak_count),
                fmt_opt_f64_csv(ts.nvme_read_mean_mib_s),
                fmt_opt_f64_csv(ts.nvme_read_peak_mib_s),
                fmt_opt_u64_csv(ts.nvme_queue_depth_peak),
                fmt_opt_f64_csv(ts.cpu_util_mean_pct),
                fmt_opt_f64_csv(ts.cpu_util_peak_pct),
                fmt_opt_f64_csv(ts.cpu_ctxt_switches_mean_per_s),
                fmt_opt_f64_csv(ts.cpu_iowait_mean_pct),
                ts.xid_new_count,
                ts.ecc_corrected_new,
                ts.ecc_uncorrected_new,
                csv_escape(&ts.not_comparable_reasons.join("; ")),
                csv_escape(&ts.invalid_reasons.join("; ")),
            )?;
        }
    }

    // 2) Combined per-second thermal_telemetry.csv in reports/ alongside thermal_summary.csv
    let mut tele_f = File::create(out_dir.join("thermal_telemetry.csv"))?;
    writeln!(tele_f, "engine_label,run_id,{THERMAL_TELEMETRY_CSV_HEADER}")?;
    for run in runs {
        let src = run.dir.join("thermal_telemetry.csv");
        if let Ok(content) = fs::read_to_string(&src) {
            let esc_eng = csv_escape(&run.card.engine_label);
            let esc_run = csv_escape(&run.card.run_id);
            for line in content.lines().skip(1) {
                if !line.trim().is_empty() {
                    writeln!(tele_f, "{esc_eng},{esc_run},{line}")?;
                }
            }
        }
    }

    Ok(())
}

fn format_throttle_breakdown(ts: &ThermalSummary) -> String {
    let keys = [
        ("sw_therm", "sw_thermal_slowdown"),
        ("hw_therm", "hw_thermal_slowdown"),
        ("sw_pwr", "sw_power_cap"),
        ("hw_slow", "hw_slowdown"),
        ("hw_brake", "hw_power_brake_slowdown"),
        ("sync", "sync_boost"),
        ("app_clk", "applications_clocks_setting"),
        ("disp_clk", "display_clock_setting"),
        ("idle", "gpu_idle"),
    ];
    let parts: Vec<String> = keys
        .iter()
        .map(|(short, key)| {
            let s = *ts.throttled_seconds_by_reason.get(*key).unwrap_or(&0.0);
            let p = *ts.throttled_pct_active_by_reason.get(*key).unwrap_or(&0.0);
            format!("{short}={s:.1}s ({p:.1}%)")
        })
        .collect();
    parts.join(", ")
}

/// Deterministically regenerates Page-1 Markdown & HTML scoreboards and Pareto SVG purely from raw logs.
pub fn regenerate_report(run_dirs: &[PathBuf], out_dir: &Path) -> Result<()> {
    regenerate_report_with_options(run_dirs, out_dir, &ReportOptions::default())
}

/// Deterministically regenerates Page-1 Markdown & HTML scoreboards, thermal/memory/NVMe/CPU
/// telemetry tables, cross-run parity diff, room-temp metadata, sampled `ncu` profiler subset, and CSVs.
pub fn regenerate_report_with_options(
    run_dirs: &[PathBuf],
    out_dir: &Path,
    opts: &ReportOptions,
) -> Result<()> {
    fs::create_dir_all(out_dir)?;

    // P2-3 & P1-7: Require ledger.jsonl in every run's parent directory and verify chain + ALL artifact SHA-256s
    let mut verified_ledgers: std::collections::BTreeMap<PathBuf, Vec<LedgerEntry>> =
        std::collections::BTreeMap::new();
    for dir in run_dirs {
        let parent = dir
            .parent()
            .with_context(|| format!("run directory '{}' has no parent directory", dir.display()))?;
        let ledger = parent.join("ledger.jsonl");
        if let std::collections::btree_map::Entry::Vacant(slot) =
            verified_ledgers.entry(ledger.clone())
        {
            let entries = verify_ledger_chain_and_collect_entries(&ledger).with_context(|| {
                format!(
                    "ledger chain/digest verification failed for {}",
                    ledger.display()
                )
            })?;
            slot.insert(entries);
        }
    }

    let mut runs = Vec::with_capacity(run_dirs.len());
    for dir in run_dirs {
        let parent = dir.parent().unwrap();
        let ledger = parent.join("ledger.jsonl");
        let dir_name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let Some(matched_entry) = verified_ledgers.get(&ledger).and_then(|entries| {
            entries.iter().rev().find(|e| e.run_id == dir_name)
        }) else {
            bail!(
                "run directory {} has no matching entry in {}; refusing unverified run artifacts",
                dir.display(),
                ledger.display()
            );
        };
        if matched_entry.requests_sha256.trim().is_empty()
            || matched_entry.method_card_sha256.trim().is_empty()
        {
            bail!(
                "ledger entry for {} in {} is missing required requests/method_card SHA-256 digests",
                dir.display(),
                ledger.display()
            );
        }
        let loaded = load_run_dir(dir, Some(matched_entry))?;
        // Fail hard if side-file SHA-256 tamper was detected against method_card.json or ledger.jsonl
        if let LoadedSideFile::Tampered(ref err) = loaded.thermal_summary {
            bail!("artifact tamper detected in {}: {err}", dir.display());
        }
        if let LoadedSideFile::Tampered(ref err) = loaded.parity_report {
            bail!("artifact tamper detected in {}: {err}", dir.display());
        }
        if let Some(ref csv_err) = loaded.thermal_csv_error
            && csv_err.contains("SHA-256 mismatch")
        {
            bail!("artifact tamper detected in {}: {csv_err}", dir.display());
        }
        runs.push(loaded);
    }

    let extra_profile_subset = match &opts.profile_subset_json {
        Some(path) => {
            let raw = fs::read_to_string(path).with_context(|| {
                format!("failed to read --profile-subset-json at {}", path.display())
            })?;
            Some(serde_json::from_str::<ProfileSubsetMetrics>(&raw)?)
        }
        None => None,
    };

    let mut comparability_issues = if runs.len() >= 2 {
        check_runs_comparable(&runs[0].card, &runs[1].card)
    } else {
        Vec::new()
    };

    let mut hw_invalid_issues: Vec<String> = Vec::new();
    for run in &runs {
        // Verify method_card flags and side files fail closed (NEVER treat missing/corrupt as valid!)
        if !run.card.valid {
            let reason = run
                .card
                .invalid_reason
                .as_deref()
                .unwrap_or("method_card valid=false");
            hw_invalid_issues.push(format!("{}: INVALID ({reason})", run.card.engine_label));
        }
        match &run.thermal_summary {
            LoadedSideFile::Present(ts) => {
                if !ts.run_valid {
                    hw_invalid_issues.push(format!(
                        "{}: INVALID ({})",
                        run.card.engine_label,
                        ts.invalid_reasons.join("; ")
                    ));
                }
                if !ts.comparable {
                    comparability_issues.push(format!(
                        "{}: NOT COMPARABLE ({})",
                        run.card.engine_label,
                        ts.not_comparable_reasons.join("; ")
                    ));
                }
                if run.card.thermal_comparable == Some(false) && ts.comparable {
                    hw_invalid_issues.push(format!(
                        "{}: INVALID (thermal_summary.json disagrees with method_card thermal_comparable=false)",
                        run.card.engine_label
                    ));
                }
            }
            LoadedSideFile::Missing => {
                hw_invalid_issues.push(format!(
                    "{}: INVALID (thermal_summary.json missing)",
                    run.card.engine_label
                ));
                comparability_issues.push(format!(
                    "{}: NOT COMPARABLE (thermal_summary.json missing)",
                    run.card.engine_label
                ));
            }
            LoadedSideFile::Corrupt(e) | LoadedSideFile::Tampered(e) => {
                hw_invalid_issues.push(format!(
                    "{}: INVALID ({e})",
                    run.card.engine_label
                ));
                comparability_issues.push(format!(
                    "{}: NOT COMPARABLE ({e})",
                    run.card.engine_label
                ));
            }
        }
        if run.card.thermal_comparable == Some(false)
            && !comparability_issues
                .iter()
                .any(|s| s.starts_with(&format!("{}: NOT COMPARABLE", run.card.engine_label)))
        {
            comparability_issues.push(format!(
                "{}: NOT COMPARABLE (method_card.json thermal_comparable=false)",
                run.card.engine_label
            ));
        } else if run.card.thermal_comparable.is_none() {
            comparability_issues.push(format!(
                "{}: NOT COMPARABLE (method_card.json missing thermal_comparable)",
                run.card.engine_label
            ));
        }

        if let Some(ref csv_err) = run.thermal_csv_error {
            hw_invalid_issues.push(format!("{}: INVALID ({csv_err})", run.card.engine_label));
            comparability_issues.push(format!(
                "{}: NOT COMPARABLE ({csv_err})",
                run.card.engine_label
            ));
        }

        match &run.parity_report {
            LoadedSideFile::Present(pr) => {
                if !pr.passed {
                    comparability_issues.push(format!(
                        "{}: PARITY FAIL ({} mismatch(es))",
                        run.card.engine_label,
                        pr.mismatches.len()
                    ));
                }
            }
            LoadedSideFile::Missing => {
                hw_invalid_issues.push(format!(
                    "{}: INVALID (runtime_parity_report.json missing)",
                    run.card.engine_label
                ));
                comparability_issues.push(format!(
                    "{}: PARITY FAIL (runtime_parity_report.json missing)",
                    run.card.engine_label
                ));
            }
            LoadedSideFile::Corrupt(e) | LoadedSideFile::Tampered(e) => {
                hw_invalid_issues.push(format!("{}: INVALID ({e})", run.card.engine_label));
                comparability_issues.push(format!(
                    "{}: PARITY FAIL ({e})",
                    run.card.engine_label
                ));
            }
        }
        if run.card.parity_passed == Some(false)
            && !comparability_issues
                .iter()
                .any(|s| s.starts_with(&format!("{}: PARITY FAIL", run.card.engine_label)))
        {
            comparability_issues.push(format!(
                "{}: PARITY FAIL (method_card.json parity_passed=false)",
                run.card.engine_label
            ));
        }
    }

    // P1-2: In compare / multi-run mode (>= 2 runs), load BOTH runs' embedded host snapshots from
    // runtime_parity_report.json and execute the FULL strict cross-host parity diff!
    let cross_run_parity: Option<RuntimeParityReport> = if runs.len() >= 2 {
        match (
            runs[0].parity_report.as_present(),
            runs[1].parity_report.as_present(),
        ) {
            (Some(pr_a), Some(pr_b)) => {
                let diff =
                    diff_parity_snapshots(&pr_a.host_a, &pr_b.host_a, &opts.parity_policy);
                let _ = fs::write(
                    out_dir.join("cross_run_parity_report.json"),
                    redact_string(&serde_json::to_string_pretty(&diff)?),
                );
                if !diff.passed {
                    let fields: Vec<String> = diff
                        .mismatches
                        .iter()
                        .take(8)
                        .map(|m| m.field.clone())
                        .collect();
                    let extra = if diff.mismatches.len() > 8 {
                        format!(" (+{} more)", diff.mismatches.len() - 8)
                    } else {
                        String::new()
                    };
                    comparability_issues.push(format!(
                        "PARITY FAIL across Run A vs Run B ({} mismatch(es): {}{})",
                        diff.mismatches.len(),
                        fields.join(", "),
                        extra
                    ));
                }
                Some(diff)
            }
            _ => {
                comparability_issues.push(
                    "PARITY FAIL: cannot cross-verify hosts because runtime_parity_report.json is missing or corrupt on one or both runs"
                        .to_string(),
                );
                None
            }
        }
    } else {
        None
    };

    let comparable = comparability_issues.is_empty() && hw_invalid_issues.is_empty();

    let mut applicable = 0usize;
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut na_count = 0usize;
    let mut invalid_count = 0usize;

    struct RowEval {
        id: &'static str,
        title: &'static str,
        cells: Vec<String>,
        primary: bool,
        raw_verdict: Option<ComparisonVerdict>,
        p_value: Option<f64>,
    }

    let total_preregistered_primary = FIXED_SCOREBOARD_ROWS
        .iter()
        .filter(|r| r.primary_win_row)
        .count();
    let mut evals: Vec<RowEval> = Vec::with_capacity(FIXED_SCOREBOARD_ROWS.len());

    for row in &FIXED_SCOREBOARD_ROWS {
        let mut cells = Vec::new();
        let mut raw_series = Vec::new();
        let mut suff_flags = Vec::new();
        let mut wave_flags = Vec::new();
        for run in &runs {
            let side_reasons = run.side_file_invalid_reasons();
            let cs = if !side_reasons.is_empty() {
                CellSummary {
                    text: format!("INVALID ({})", side_reasons.join("; ")),
                    series: Vec::new(),
                    sufficient_n: false,
                    use_wave_student_t: false,
                    status: CellStatus::Invalid,
                }
            } else {
                summarize_row_cell(run, row)
            };
            match cs.status {
                CellStatus::Passed => {
                    applicable += 1;
                    passed += 1;
                }
                CellStatus::Failed => {
                    applicable += 1;
                    failed += 1;
                }
                CellStatus::Invalid => {
                    applicable += 1;
                    invalid_count += 1;
                }
                CellStatus::Na => {
                    na_count += 1;
                }
            }
            cells.push(cs.text);
            raw_series.push(cs.series);
            suff_flags.push(cs.sufficient_n);
            wave_flags.push(cs.use_wave_student_t);
        }

        let (raw_verdict, p_value) = if runs.len() >= 2 {
            // P1-7: NEVER use .is_none_or(); require strictly valid method_card + verified side files!
            let a_valid = runs[0].is_strictly_valid();
            let b_valid = runs[1].is_strictly_valid();
            let both_suff = suff_flags[0]
                && suff_flags[1]
                && !raw_series[0].is_empty()
                && !raw_series[1].is_empty();
            if !comparable || !a_valid || !b_valid || !both_suff {
                (Some(ComparisonVerdict::NoContest), None)
            } else if wave_flags[0] && wave_flags[1] {
                let (v, pv) =
                    compare_wave_replicates(&raw_series[0], &raw_series[1], row.lower_is_better);
                (Some(v), Some(pv))
            } else {
                let cmp = bootstrap_diff_and_ratio(
                    &raw_series[0],
                    &raw_series[1],
                    0.50,
                    false,
                    row.lower_is_better,
                    10_000,
                    PUBLIC_SEED,
                );
                let v = evaluate_verdict(a_valid, b_valid, both_suff, &cmp, row.lower_is_better);
                (Some(v), Some(cmp.p_value_approx))
            }
        } else {
            (None, None)
        };

        evals.push(RowEval {
            id: row.id,
            title: row.title,
            cells,
            primary: row.primary_win_row,
            raw_verdict,
            p_value,
        });
    }

    // Apply Holm-Bonferroni correction transparently across evaluated primary rows
    let primary_indices: Vec<usize> = evals
        .iter()
        .enumerate()
        .filter(|(_, e)| e.primary && e.p_value.is_some())
        .map(|(i, _)| i)
        .collect();
    let tested_primary = primary_indices.len();
    let primary_p_vals: Vec<f64> = primary_indices
        .iter()
        .map(|&i| evals[i].p_value.unwrap_or(1.0))
        .collect();
    let holm_sig = apply_holm_bonferroni(&primary_p_vals, 0.05);
    for (pos, &eval_idx) in primary_indices.iter().enumerate() {
        if !holm_sig[pos]
            && matches!(
                evals[eval_idx].raw_verdict,
                Some(ComparisonVerdict::Win | ComparisonVerdict::Loss)
            )
        {
            evals[eval_idx].raw_verdict = Some(ComparisonVerdict::Tie);
        }
    }

    let mut md_rows = String::new();
    let mut html_rows = String::new();
    for ev in &evals {
        let verdict_str = match ev.raw_verdict {
            Some(ComparisonVerdict::Win) => {
                if ev.primary {
                    "WIN (primary, Holm-adjusted)"
                } else {
                    "WIN (exploratory)"
                }
            }
            Some(ComparisonVerdict::Loss) => {
                if ev.primary {
                    "LOSS (primary, Holm-adjusted)"
                } else {
                    "LOSS (exploratory)"
                }
            }
            Some(ComparisonVerdict::Tie) => "TIE",
            Some(ComparisonVerdict::NoContest) => {
                if !comparable {
                    "NO CONTEST (INCOMPARABLE)"
                } else {
                    "NO CONTEST"
                }
            }
            None => {
                if ev.primary {
                    "primary"
                } else {
                    "exploratory"
                }
            }
        };

        md_rows.push_str(&format!(
            "| `{}` | {} | {} | {} |\n",
            ev.id,
            ev.title,
            ev.cells.join(" | "),
            verdict_str
        ));

        html_rows.push_str("<tr><td><code>");
        html_rows.push_str(&escape_html(ev.id));
        html_rows.push_str("</code></td><td>");
        html_rows.push_str(&escape_html(ev.title));
        html_rows.push_str("</td>");
        for c in &ev.cells {
            html_rows.push_str("<td>");
            html_rows.push_str(&escape_html(c));
            html_rows.push_str("</td>");
        }
        html_rows.push_str("<td>");
        html_rows.push_str(&escape_html(verdict_str));
        html_rows.push_str("</td></tr>\n");
    }

    let engine_headers: Vec<String> = runs
        .iter()
        .map(|r| format!("{} ({})", r.card.engine_label, r.card.lane.as_str()))
        .collect();

    let overall_verdict_banner = if !hw_invalid_issues.is_empty() {
        format!("INVALID (Hardware / Artifact Error): {}", hw_invalid_issues.join("; "))
    } else if !comparable {
        format!("NOT COMPARABLE: {}", comparability_issues.join("; "))
    } else {
        "COMPARABLE".to_string()
    };

    let mut md = String::new();
    md.push_str("# PCIFIC Benchmark Page-1 Fixed-Row Scoreboard\n\n");
    md.push_str(&format!("**VERDICT BANNER:** {overall_verdict_banner}\n\n"));
    if !comparable {
        md.push_str(&format!(
            "**COMPARABILITY WARNING:** {}\n\n",
            comparability_issues.join("; ")
        ));
    }
    md.push_str(&format!(
        "Coverage: applicable={applicable}, passed={passed}, failed={failed}, N/A={na_count}, INVALID={invalid_count}\n"
    ));
    md.push_str(&format!(
        "Holm-Bonferroni primary family: tested={tested_primary}/{total_preregistered_primary}\n\n"
    ));
    md.push_str(&format!(
        "| Row ID | Metric | {} | Verdict / Class |\n",
        engine_headers.join(" | ")
    ));
    md.push_str("| :--- | :--- |");
    for _ in &engine_headers {
        md.push_str(" :--- |");
    }
    md.push_str(" :--- |\n");
    md.push_str(&md_rows);

    let mut html = String::new();
    html.push_str("<!doctype html><html><head><meta charset=\"utf-8\"><title>PCIFIC Benchmark Scoreboard</title></head><body>\n");
    html.push_str("<h1>PCIFIC Benchmark Page-1 Fixed-Row Scoreboard</h1>\n");
    html.push_str("<p><strong>VERDICT BANNER:</strong> ");
    html.push_str(&escape_html(&overall_verdict_banner));
    html.push_str("</p>\n");
    if !comparable {
        html.push_str("<p><strong>COMPARABILITY WARNING:</strong> ");
        html.push_str(&escape_html(&comparability_issues.join("; ")));
        html.push_str("</p>\n");
    }
    html.push_str(&format!(
        "<p>Coverage: applicable={applicable}, passed={passed}, failed={failed}, N/A={na_count}, INVALID={invalid_count} | Holm-Bonferroni primary family: tested={tested_primary}/{total_preregistered_primary}</p>\n"
    ));
    html.push_str(
        "<table border=\"1\" cellpadding=\"6\" cellspacing=\"0\"><thead><tr><th>Row ID</th><th>Metric</th>",
    );
    for h in &engine_headers {
        html.push_str("<th>");
        html.push_str(&escape_html(h));
        html.push_str("</th>");
    }
    html.push_str("<th>Verdict / Class</th></tr></thead><tbody>\n");
    html.push_str(&html_rows);
    html.push_str("</tbody></table>\n");

    // --- Thermal, Clocks & Throttling Summary Table ---
    md.push_str("\n## Thermal, Clocks & Throttling Summary\n\n");
    md.push_str(&format!("Power Measurement Scope: **{ON_DEVICE_POWER_LABEL}**\n\n"));
    md.push_str("| Engine | Verdict | GPU Temp Mean/Peak (C) | Mem Temp Mean/Peak (C) | CPU Temp Mean/Peak (C) | Room Temp (C) | SM Clock Base/Min/MaxDrop | Mem Clock Mean/Min/Drop | On-Device Power GPU / Total / Limit (W) | Tokens/W (GPU / GPU+SoC On-Device) | Throttled Time (% Active) by Reason | HW Errors (Xid / ECC Corr / Uncorr) |\n");
    md.push_str("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n");

    html.push_str("<h2>Thermal, Clocks &amp; Throttling Summary</h2>\n");
    html.push_str(&format!(
        "<p>Power Measurement Scope: <strong>{}</strong></p>\n",
        escape_html(ON_DEVICE_POWER_LABEL)
    ));
    html.push_str("<table border=\"1\" cellpadding=\"6\" cellspacing=\"0\"><thead><tr>\
<th>Engine</th><th>Verdict</th><th>GPU Temp Mean/Peak (C)</th><th>Mem Temp Mean/Peak (C)</th>\
<th>CPU Temp Mean/Peak (C)</th><th>Room Temp (C)</th><th>SM Clock Base/Min/MaxDrop</th>\
<th>Mem Clock Mean/Min/Drop</th><th>On-Device Power GPU / Total / Limit (W)</th>\
<th>Tokens/W (GPU / GPU+SoC On-Device)</th><th>Throttled Time (% Active) by Reason</th>\
<th>HW Errors (Xid / ECC Corr / Uncorr)</th></tr></thead><tbody>\n");

    for run in &runs {
        let room_s = fmt_opt_f64_na(
            run.thermal_summary
                .as_present()
                .and_then(|t| t.room_temp_c)
                .or(run.card.room_temp_c),
            1,
            " C",
        );
        match &run.thermal_summary {
            LoadedSideFile::Present(ts) => {
                let verdict = if !ts.run_valid {
                    format!("INVALID ({})", ts.invalid_reasons.join("; "))
                } else if !ts.comparable {
                    format!("NOT COMPARABLE ({})", ts.not_comparable_reasons.join("; "))
                } else {
                    "COMPARABLE".to_string()
                };
                let gpu_t = format!(
                    "{} / {}",
                    fmt_opt_f64_na(ts.gpu_temp_mean_c, 1, ""),
                    fmt_opt_f64_na(ts.gpu_temp_peak_c, 1, "")
                );
                let mem_t = format!(
                    "{} / {}",
                    fmt_opt_f64_na(ts.mem_temp_mean_c, 1, ""),
                    fmt_opt_f64_na(ts.mem_temp_peak_c, 1, "")
                );
                let cpu_t = format!(
                    "{} / {} [{}]",
                    fmt_opt_f64_na(ts.cpu_temp_mean_c, 1, ""),
                    fmt_opt_f64_na(ts.cpu_temp_peak_c, 1, ""),
                    if ts.cpu_temp_sensor_source.is_empty() {
                        "unknown"
                    } else {
                        ts.cpu_temp_sensor_source.as_str()
                    }
                );
                let sm_c = format!(
                    "{} / {} / {} ({})",
                    fmt_opt_f64_na(ts.sm_clock_baseline_mhz, 0, " MHz"),
                    fmt_opt_f64_na(ts.sm_clock_min_mhz, 0, " MHz"),
                    fmt_opt_f64_na(ts.sm_clock_max_drop_mhz, 0, " MHz"),
                    fmt_opt_f64_na(ts.sm_clock_max_drop_pct, 1, "%"),
                );
                let mem_c = format!(
                    "{} / {} / {}",
                    fmt_opt_f64_na(ts.mem_clock_mean_mhz, 0, " MHz"),
                    fmt_opt_f64_na(ts.mem_clock_min_mhz, 0, " MHz"),
                    fmt_opt_f64_na(ts.mem_clock_max_drop_mhz, 0, " MHz"),
                );
                let pwr = format!(
                    "{} / {} / {}",
                    fmt_opt_f64_na(ts.power_draw_mean_w, 1, " W"),
                    fmt_opt_f64_na(ts.total_on_device_power_mean_w, 1, " W"),
                    fmt_opt_f64_na(ts.power_limit_w, 1, " W"),
                );
                let tpw = format!(
                    "{} / {}",
                    fmt_opt_f64_na(ts.gpu_tokens_per_watt, 2, " tok/W"),
                    fmt_opt_f64_na(
                        ts.gpu_plus_soc_tokens_per_watt
                            .or(ts.total_on_device_tokens_per_watt),
                        2,
                        " tok/W"
                    ),
                );
                let throt = format!(
                    "[{}] {}",
                    if ts.throttle_telemetry_status.is_empty() {
                        "UNVERIFIED"
                    } else {
                        ts.throttle_telemetry_status.as_str()
                    },
                    format_throttle_breakdown(ts)
                );
                let hw_err = format!(
                    "xid={} [{} / {}], ecc_corr={}, ecc_uncorr={}",
                    ts.xid_new_count,
                    ts.xid_source,
                    if ts.xid_status.is_empty() {
                        "UNVERIFIED"
                    } else {
                        ts.xid_status.as_str()
                    },
                    ts.ecc_corrected_new,
                    ts.ecc_uncorrected_new
                );
                md.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                    run.card.engine_label,
                    verdict,
                    gpu_t,
                    mem_t,
                    cpu_t,
                    room_s,
                    sm_c,
                    mem_c,
                    pwr,
                    tpw,
                    throt,
                    hw_err
                ));
                let html_cells = [
                    run.card.engine_label.as_str(),
                    &verdict,
                    &gpu_t,
                    &mem_t,
                    &cpu_t,
                    &room_s,
                    &sm_c,
                    &mem_c,
                    &pwr,
                    &tpw,
                    &throt,
                    &hw_err,
                ];
                html.push_str("<tr>");
                for cell in html_cells {
                    html.push_str("<td>");
                    html.push_str(&escape_html(cell));
                    html.push_str("</td>");
                }
                html.push_str("</tr>\n");
            }
            LoadedSideFile::Missing => {
                let verdict = "INVALID (thermal_summary.json missing)";
                md.push_str(&format!(
                    "| {} | {} | N/A | N/A | N/A | {} | N/A | N/A | N/A | N/A | N/A | N/A |\n",
                    run.card.engine_label, verdict, room_s
                ));
                html.push_str(&format!(
                    "<tr><td>{}</td><td>{}</td><td>N/A</td><td>N/A</td><td>N/A</td><td>{}</td><td>N/A</td><td>N/A</td><td>N/A</td><td>N/A</td><td>N/A</td><td>N/A</td></tr>\n",
                    escape_html(&run.card.engine_label),
                    escape_html(verdict),
                    escape_html(&room_s)
                ));
            }
            LoadedSideFile::Corrupt(e) | LoadedSideFile::Tampered(e) => {
                let verdict = format!("INVALID ({e})");
                md.push_str(&format!(
                    "| {} | {} | N/A | N/A | N/A | {} | N/A | N/A | N/A | N/A | N/A | N/A |\n",
                    run.card.engine_label, verdict, room_s
                ));
                html.push_str(&format!(
                    "<tr><td>{}</td><td>{}</td><td>N/A</td><td>N/A</td><td>N/A</td><td>{}</td><td>N/A</td><td>N/A</td><td>N/A</td><td>N/A</td><td>N/A</td><td>N/A</td></tr>\n",
                    escape_html(&run.card.engine_label),
                    escape_html(&verdict),
                    escape_html(&room_s)
                ));
            }
        }
    }
    html.push_str("</tbody></table>\n");

    // --- Unified Memory, NVMe & CPU Detailed Telemetry Summary Table ---
    md.push_str("\n## Unified Memory, NVMe & CPU Detailed Telemetry Summary\n\n");
    md.push_str("| Engine | Mem Used Peak / Avail Min / Swap Peak (MiB) | Page Faults (Major / Minor) | Hugepages (Anon / Shmem MiB / Used Count) | NVMe Read Mean/Peak (MiB/s) | NVMe QD Peak / Temp Peak (C) | CPU Util Mean/Peak (Busiest Core) | CPU Ctxt/s / IOwait Mean (%) |\n");
    md.push_str("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n");

    html.push_str("<h2>Unified Memory, NVMe &amp; CPU Detailed Telemetry Summary</h2>\n");
    html.push_str("<table border=\"1\" cellpadding=\"6\" cellspacing=\"0\"><thead><tr>\
<th>Engine</th><th>Mem Used Peak / Avail Min / Swap Peak (MiB)</th><th>Page Faults (Major / Minor)</th>\
<th>Hugepages (Anon / Shmem MiB / Used Count)</th><th>NVMe Read Mean/Peak (MiB/s)</th>\
<th>NVMe QD Peak / Temp Peak (C)</th><th>CPU Util Mean/Peak (Busiest Core)</th>\
<th>CPU Ctxt/s / IOwait Mean (%)</th></tr></thead><tbody>\n");

    for run in &runs {
        if let Some(ts) = run.thermal_summary.as_present() {
            let mem_col = format!(
                "{} / {} / {}",
                fmt_opt_f64_na(ts.mem_used_peak_mib, 1, ""),
                fmt_opt_f64_na(ts.mem_available_min_mib, 1, ""),
                fmt_opt_f64_na(ts.swap_used_peak_mib, 1, "")
            );
            let pf_col = format!("{} / {}", ts.pgmajfault_total, ts.pgfault_total);
            let hp_col = format!(
                "{} / {} / {}",
                fmt_opt_f64_na(ts.anon_hugepages_peak_mib, 1, ""),
                fmt_opt_f64_na(ts.shmem_hugepages_peak_mib, 1, ""),
                fmt_opt_u64_na(ts.hugepages_used_peak_count)
            );
            let nvme_r = format!(
                "{} / {}",
                fmt_opt_f64_na(ts.nvme_read_mean_mib_s, 1, ""),
                fmt_opt_f64_na(ts.nvme_read_peak_mib_s, 1, "")
            );
            let nvme_qt = format!(
                "{} / {}",
                fmt_opt_u64_na(ts.nvme_queue_depth_peak),
                fmt_opt_f64_na(ts.nvme_temp_peak_c, 1, " C")
            );
            let busiest = ts
                .cpu_busiest_core
                .map(|c| format!("cpu{c}"))
                .unwrap_or_else(|| "N/A".to_string());
            let cpu_u = format!(
                "{} / {} ({busiest})",
                fmt_opt_f64_na(ts.cpu_util_mean_pct, 1, "%"),
                fmt_opt_f64_na(ts.cpu_util_peak_pct, 1, "%")
            );
            let cpu_ci = format!(
                "{} / {}",
                fmt_opt_f64_na(ts.cpu_ctxt_switches_mean_per_s, 0, "/s"),
                fmt_opt_f64_na(ts.cpu_iowait_mean_pct, 2, "%")
            );
            md.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} |\n",
                run.card.engine_label, mem_col, pf_col, hp_col, nvme_r, nvme_qt, cpu_u, cpu_ci
            ));
            html.push_str("<tr>");
            for cell in [
                run.card.engine_label.as_str(),
                &mem_col,
                &pf_col,
                &hp_col,
                &nvme_r,
                &nvme_qt,
                &cpu_u,
                &cpu_ci,
            ] {
                html.push_str("<td>");
                html.push_str(&escape_html(cell));
                html.push_str("</td>");
            }
            html.push_str("</tr>\n");
        }
    }
    html.push_str("</tbody></table>\n");

    // --- Runtime Parity & Metadata Table ---
    md.push_str("\n## Runtime Parity Gate & Environment Metadata\n\n");
    md.push_str("| Engine | Parity Gate | Mode | Mismatches | Reasoning Effort | Quantization | Room Temp (C) |\n");
    md.push_str("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n");
    html.push_str("<h2>Runtime Parity Gate &amp; Environment Metadata</h2>\n");
    html.push_str("<table border=\"1\" cellpadding=\"6\" cellspacing=\"0\"><thead><tr>\
<th>Engine</th><th>Parity Gate</th><th>Mode</th><th>Mismatches</th><th>Reasoning Effort</th>\
<th>Quantization</th><th>Room Temp (C)</th></tr></thead><tbody>\n");
    for run in &runs {
        let room_s = fmt_opt_f64_na(run.card.room_temp_c, 1, " C");
        match &run.parity_report {
            LoadedSideFile::Present(pr) => {
                // P1-2: NEVER print `PASS | single-host-capture`!
                let status = if !pr.passed {
                    "PARITY FAIL"
                } else if pr.host_b.is_some() && pr.cross_host_verified {
                    "PASS"
                } else {
                    SINGLE_HOST_PARITY_STATUS
                };
                let m_count = pr.mismatches.len().to_string();
                let effort_summary = pr.host_a.workload.reasoning_effort_summary();
                md.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} | {} |\n",
                    run.card.engine_label,
                    status,
                    pr.mode,
                    m_count,
                    effort_summary,
                    pr.host_a.workload.quantization,
                    room_s
                ));
                html.push_str("<tr>");
                for cell in [
                    run.card.engine_label.as_str(),
                    status,
                    &pr.mode,
                    &m_count,
                    &effort_summary,
                    &pr.host_a.workload.quantization,
                    &room_s,
                ] {
                    html.push_str("<td>");
                    html.push_str(&escape_html(cell));
                    html.push_str("</td>");
                }
                html.push_str("</tr>\n");
            }
            LoadedSideFile::Missing => {
                let st = "PARITY FAIL (missing runtime_parity_report.json)";
                md.push_str(&format!(
                    "| {} | {} | missing | N/A | N/A | N/A | {} |\n",
                    run.card.engine_label, st, room_s
                ));
                html.push_str(&format!(
                    "<tr><td>{}</td><td>{}</td><td>missing</td><td>N/A</td><td>N/A</td><td>N/A</td><td>{}</td></tr>\n",
                    escape_html(&run.card.engine_label),
                    escape_html(st),
                    escape_html(&room_s)
                ));
            }
            LoadedSideFile::Corrupt(e) | LoadedSideFile::Tampered(e) => {
                let st = format!("PARITY FAIL ({e})");
                md.push_str(&format!(
                    "| {} | {} | corrupt | N/A | N/A | N/A | {} |\n",
                    run.card.engine_label, st, room_s
                ));
                html.push_str(&format!(
                    "<tr><td>{}</td><td>{}</td><td>corrupt</td><td>N/A</td><td>N/A</td><td>N/A</td><td>{}</td></tr>\n",
                    escape_html(&run.card.engine_label),
                    escape_html(&st),
                    escape_html(&room_s)
                ));
            }
        }
    }
    html.push_str("</tbody></table>\n");

    // --- Cross-Run Parity Diff (Run A vs Run B) ---
    if let Some(ref diff) = cross_run_parity {
        md.push_str(&format!(
            "\n### Cross-Run Parity Diff (Run A vs Run B): **{}** ({} mismatch(es))\n\n",
            diff.status,
            diff.mismatches.len()
        ));
        html.push_str(&format!(
            "<h3>Cross-Run Parity Diff (Run A vs Run B): {} ({} mismatch(es))</h3>\n",
            escape_html(&diff.status),
            diff.mismatches.len()
        ));
        if !diff.mismatches.is_empty() {
            md.push_str("| Field | Run A | Run B | Reason |\n| :--- | :--- | :--- | :--- |\n");
            html.push_str("<table border=\"1\" cellpadding=\"6\" cellspacing=\"0\"><thead><tr><th>Field</th><th>Run A</th><th>Run B</th><th>Reason</th></tr></thead><tbody>\n");
            for mm in &diff.mismatches {
                md.push_str(&format!(
                    "| `{}` | {} | {} | {} |\n",
                    mm.field, mm.host_a, mm.host_b, mm.reason
                ));
                html.push_str("<tr><td><code>");
                html.push_str(&escape_html(&mm.field));
                html.push_str("</code></td><td>");
                html.push_str(&escape_html(&mm.host_a));
                html.push_str("</td><td>");
                html.push_str(&escape_html(&mm.host_b));
                html.push_str("</td><td>");
                html.push_str(&escape_html(&mm.reason));
                html.push_str("</td></tr>\n");
            }
            html.push_str("</tbody></table>\n");
        }
    }

    // --- Sampled Profiler Subset (ncu/nsys) Section ---
    let mut profile_entries: Vec<(String, &ProfileSubsetMetrics)> = Vec::new();
    for run in &runs {
        if let Some(ref ps) = run.profile_subset {
            profile_entries.push((run.card.engine_label.clone(), ps));
        }
    }
    if let Some(ref extra) = extra_profile_subset {
        profile_entries.push(("attached-subset".to_string(), extra));
    }
    if !profile_entries.is_empty() {
        md.push_str("\n## Sampled Profiler Subset (ncu/nsys)\n\n");
        md.push_str(
            "Note: Sampled profiler subset only (NOT collected on every benchmark run).\n\n",
        );
        md.push_str("| Engine / Label | Tool | Kernels Sampled | DRAM Throughput % Peak (Mean / Max) | L2 Sector Hit Rate % (Mean) | SM Throughput % Peak (Mean / Max) |\n");
        md.push_str("| :--- | :--- | :--- | :--- | :--- | :--- |\n");

        html.push_str("<h2>Sampled Profiler Subset (ncu/nsys)</h2>\n");
        html.push_str("<p><em>Sampled profiler subset only (NOT collected on every benchmark run).</em></p>\n");
        html.push_str("<table border=\"1\" cellpadding=\"6\" cellspacing=\"0\"><thead><tr>\
<th>Engine / Label</th><th>Tool</th><th>Kernels Sampled</th>\
<th>DRAM Throughput % Peak (Mean / Max)</th><th>L2 Sector Hit Rate % (Mean)</th>\
<th>SM Throughput % Peak (Mean / Max)</th></tr></thead><tbody>\n");

        for (label, ps) in profile_entries {
            let kernels = ps.kernels_sampled.to_string();
            let dram = format!(
                "{} / {}",
                fmt_opt_f64_na(ps.dram_throughput_pct_peak_mean, 1, "%"),
                fmt_opt_f64_na(ps.dram_throughput_pct_peak_max, 1, "%")
            );
            let l2 = fmt_opt_f64_na(ps.l2_sector_hit_rate_pct_mean, 1, "%");
            let sm = format!(
                "{} / {}",
                fmt_opt_f64_na(ps.sm_throughput_pct_peak_mean, 1, "%"),
                fmt_opt_f64_na(ps.sm_throughput_pct_peak_max, 1, "%")
            );
            md.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} |\n",
                label, ps.source_tool, kernels, dram, l2, sm
            ));
            html.push_str("<tr>");
            for cell in [
                label.as_str(),
                ps.source_tool.as_str(),
                &kernels,
                &dram,
                &l2,
                &sm,
            ] {
                html.push_str("<td>");
                html.push_str(&escape_html(cell));
                html.push_str("</td>");
            }
            html.push_str("</tr>\n");
        }
        html.push_str("</tbody></table>\n");
    }

    html.push_str("</body></html>\n");
    fs::write(out_dir.join("scoreboard.md"), &md)?;
    fs::write(out_dir.join("scoreboard.html"), &html)?;

    let svg = render_pareto_svg(&runs);
    fs::write(out_dir.join("pareto_h3.svg"), svg)?;
    write_reports_thermal_csvs(&runs, out_dir)?;

    Ok(())
}
