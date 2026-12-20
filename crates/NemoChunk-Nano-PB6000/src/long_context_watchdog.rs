use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use perence_probe::protocol::ShmEngineMetrics;
use perence_probe::shm::ShmTelemetryWriter;
use serde::{Deserialize, Serialize};

use crate::vram_planner::gdp_state_bytes_per_slot;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiNeedleSpec {
    pub target_tokens: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedMultiNeedle {
    pub prompt: String,
    pub expected_codes: [String; 3],
    pub needle_positions_pct: [f64; 3],
    pub estimated_tokens: usize,
}

pub fn generate_multi_needle_prompt(spec: &MultiNeedleSpec) -> GeneratedMultiNeedle {
    let mut rng = spec.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next_code = || -> String {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let n = (rng >> 32) as u32;
        format!("NC-{:04X}-{:04X}", (n >> 16) & 0xFFFF, n & 0xFFFF)
    };
    let expected_codes = [next_code(), next_code(), next_code()];

    let total_lines = (spec.target_tokens / 16).max(30);
    let pos0 = total_lines / 10;
    let pos1 = total_lines / 2;
    let pos2 = (total_lines * 9) / 10;

    let mut lines = Vec::with_capacity(total_lines + 4);
    for i in 0..total_lines {
        if i == pos0 {
            lines.push(format!(
                "AUDIT RECORD ALPHA: The verified early passkey code is {}.",
                expected_codes[0]
            ));
        } else if i == pos1 {
            lines.push(format!(
                "AUDIT RECORD BETA: The verified middle passkey code is {}.",
                expected_codes[1]
            ));
        } else if i == pos2 {
            lines.push(format!(
                "AUDIT RECORD GAMMA: The verified late passkey code is {}.",
                expected_codes[2]
            ));
        } else {
            lines.push(format!(
                "Section {i:06}: Routine Blackwell telemetry log entry confirming nominal ECC GDDR7 bus health and stable power delivery."
            ));
        }
    }
    lines.push(
        "Question: List the three verified passkey codes (ALPHA, BETA, GAMMA) in order."
            .to_string(),
    );

    let prompt = lines.join("\n");
    let denom = total_lines as f64;
    GeneratedMultiNeedle {
        prompt,
        expected_codes,
        needle_positions_pct: [(pos0 as f64) / denom, (pos1 as f64) / denom, (pos2 as f64) / denom],
        estimated_tokens: total_lines * 16,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiNeedleVerification {
    pub found: [bool; 3],
    pub all_found: bool,
}

pub fn verify_multi_needle_answer(
    answer: &str,
    expected_codes: &[String; 3],
) -> MultiNeedleVerification {
    let found = [
        answer.contains(&expected_codes[0]),
        answer.contains(&expected_codes[1]),
        answer.contains(&expected_codes[2]),
    ];
    MultiNeedleVerification {
        found,
        all_found: found[0] && found[1] && found[2],
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepTimingContract {
    pub host_submit_ms: f64,
    pub device_active_ms: f64,
    pub used_device_events: bool,
    pub prompt_tokens_sent: usize,
    pub prompt_tokens_confirmed: usize,
}

#[derive(Debug, Default)]
pub struct Pro6000Watchdog {
    verified_steps: u64,
}

impl Pro6000Watchdog {
    pub fn new() -> Self {
        Self { verified_steps: 0 }
    }

    pub fn verify_step_timing(&mut self, contract: &StepTimingContract) -> Result<()> {
        if !contract.used_device_events {
            bail!("watchdog rejected synthetic host-only timer; CUDA device events required");
        }
        if contract.device_active_ms <= 0.0 || !contract.device_active_ms.is_finite() {
            bail!("watchdog rejected non-positive device_active_ms");
        }
        if contract.prompt_tokens_confirmed != contract.prompt_tokens_sent {
            bail!(
                "watchdog detected silent context truncation: sent {}, confirmed {}",
                contract.prompt_tokens_sent,
                contract.prompt_tokens_confirmed
            );
        }
        self.verified_steps += 1;
        Ok(())
    }

    pub fn verify_greedy_parity(&self, reference_ids: &[u32], candidate_ids: &[u32]) -> Result<()> {
        if reference_ids != candidate_ids {
            bail!(
                "watchdog detected greedy token divergence (ref len={}, cand len={})",
                reference_ids.len(),
                candidate_ids.len()
            );
        }
        Ok(())
    }

    pub fn verify_graph_break_rate(&self, hits: u64, breaks: u64) -> Result<()> {
        let total = hits + breaks;
        if total == 0 {
            return Ok(());
        }
        let ratio = (breaks as f64) / (total as f64);
        if ratio > 0.02 {
            bail!(
                "watchdog rejected CUDA Graph break rate {:.2}% (> 2.00% limit)",
                ratio * 100.0
            );
        }
        Ok(())
    }

    pub fn verified_steps(&self) -> u64 {
        self.verified_steps
    }
}

pub const DEFAULT_WATCHDOG_ACTIVE_KERNEL: &str = "pro6000_gdp_fused_conv_prep_h3_norm_c1_kernel";

#[derive(Debug, Clone, Copy)]
pub struct ShmSnapshot<'a> {
    pub active_batch: u32,
    pub decode_sms: u32,
    pub prefill_sms: u32,
    pub l2_pinned_bytes: u64,
    pub l2_owner: &'a str,
    pub kv_used_pages: u32,
    pub kv_total_pages: u32,
    pub prefix_hit_pct: f64,
    pub decode_step_ms: f32,
    pub decode_tok_per_s: f32,
    pub cuda_graph_hits: u64,
    pub cuda_graph_breaks: u64,
    pub mtp_accept_hist: [u32; 4],
}

pub struct Pro6000ShmPublisher {
    writer: ShmTelemetryWriter,
}

impl Pro6000ShmPublisher {
    pub fn create(path: &Path) -> Result<Self> {
        let writer = ShmTelemetryWriter::create(path)?;
        Ok(Self { writer })
    }

    pub fn publish_snapshot(&self, snap: &ShmSnapshot<'_>) -> Result<()> {
        let timestamp_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let gdp_slab_mib =
            ((snap.active_batch.max(1) as usize * gdp_state_bytes_per_slot()) as f64)
                / (1024.0 * 1024.0);

        let metrics = ShmEngineMetrics {
            engine: "perence-pro6000".to_string(),
            model: "NemoChonk-Nano-5-NVFP4".to_string(),
            timestamp_ns,
            l2_pinned_bytes: snap.l2_pinned_bytes,
            l2_owner: snap.l2_owner.to_string(),
            kv_used_pages: snap.kv_used_pages,
            kv_total_pages: snap.kv_total_pages,
            prefix_hit_pct: snap.prefix_hit_pct,
            gdn_slab_mib: gdp_slab_mib,
            spec_slab_mib: (snap.active_batch.max(1) as f64) * 4.0,
            active_batch: snap.active_batch,
            layer_timings_ms: Vec::new(),
            dflash_accept_hist: snap.mtp_accept_hist.to_vec(),
            decode_sms: snap.decode_sms,
            prefill_sms: snap.prefill_sms,
            host_kv_swap_mib: 0.0,
            decode_step_ms: snap.decode_step_ms,
            prefill_step_ms: 0.0,
            prefill_tok_per_s: 0.0,
            decode_tok_per_s: snap.decode_tok_per_s,
            prefill_tokens_in_flight: 0,
            active_kernel: DEFAULT_WATCHDOG_ACTIVE_KERNEL.to_string(),
            cuda_graph_hits: snap.cuda_graph_hits,
            cuda_graph_breaks: snap.cuda_graph_breaks,
            cuda_graph_recaptures: 1,
            cuda_graph_break_reason: String::new(),
        };
        self.writer.write(&metrics)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopDetectionReport {
    pub has_loop: bool,
    pub detected_period: usize,
    pub repeat_count: usize,
    pub reason: String,
}

pub fn detect_generation_loop(tokens: &[u32]) -> LoopDetectionReport {
    if tokens.len() < 8 {
        return LoopDetectionReport {
            has_loop: false,
            detected_period: 0,
            repeat_count: 0,
            reason: "ok".to_string(),
        };
    }

    let mut run = 1usize;
    for w in tokens.windows(2) {
        if w[0] == w[1] {
            run += 1;
            if run >= 8 {
                return LoopDetectionReport {
                    has_loop: true,
                    detected_period: 1,
                    repeat_count: run,
                    reason: format!("single-token stutter: token {} repeated {}x", w[1], run),
                };
            }
        } else {
            run = 1;
        }
    }

    let n = tokens.len();
    for period in 2..=32 {
        if n < period * 4 {
            continue;
        }
        for start in 0..=(n - period * 4) {
            let pat = &tokens[start..start + period];
            let mut reps = 1usize;
            while start + (reps + 1) * period <= n
                && &tokens[start + reps * period..start + (reps + 1) * period] == pat
            {
                reps += 1;
            }
            if reps >= 4 {
                return LoopDetectionReport {
                    has_loop: true,
                    detected_period: period,
                    repeat_count: reps,
                    reason: format!(
                        "periodic {period}-token loop repeated {reps}x starting at offset {start}"
                    ),
                };
            }
        }
    }

    LoopDetectionReport {
        has_loop: false,
        detected_period: 0,
        repeat_count: 0,
        reason: "ok".to_string(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopAction {
    Continue,
    SoftBreak,
    HardStop,
}

#[derive(Debug, Default)]
pub struct LiveLoopGuard {
    history: Vec<u32>,
    soft_breaks: u32,
    last_soft_step: usize,
    total_steps: usize,
}

impl LiveLoopGuard {
    pub fn new() -> Self {
        Self {
            history: Vec::with_capacity(512),
            soft_breaks: 0,
            last_soft_step: 0,
            total_steps: 0,
        }
    }

    pub fn push(&mut self, token: u32) -> LoopAction {
        self.history.push(token);
        self.total_steps += 1;
        if self.history.len() > 512 {
            let excess = self.history.len() - 512;
            self.history.drain(..excess);
        }
        let n = self.history.len();
        if n < 12 {
            return LoopAction::Continue;
        }

        let last = self.history[n - 1];
        let mut run = 1usize;
        while run < n && self.history[n - 1 - run] == last {
            run += 1;
        }
        if run >= 48 {
            return LoopAction::HardStop;
        }
        if run >= 32 {
            if self.soft_breaks == 0 || self.total_steps.saturating_sub(self.last_soft_step) >= 16 {
                self.soft_breaks += 1;
                self.last_soft_step = self.total_steps;
                return LoopAction::SoftBreak;
            }
            return LoopAction::Continue;
        }

        let max_period = (n / 3).min(96);
        for period in 2..=max_period {
            if self.history[n - 1] != self.history[n - 1 - period] {
                continue;
            }
            let pat = &self.history[n - period..n];
            let mut reps = 1usize;
            while (reps + 1) * period <= n
                && &self.history[n - (reps + 1) * period..n - reps * period] == pat
            {
                reps += 1;
            }
            let (min_soft, min_hard, min_distinct, min_span) = if period <= 12 {
                (6usize, 9usize, 2usize, 20usize)
            } else {
                (3usize, 4usize, 3usize, 39usize)
            };
            if reps < min_soft || period * reps < min_span {
                continue;
            }
            let mut distinct = 0usize;
            for (i, &t) in pat.iter().enumerate() {
                if !pat[..i].contains(&t) {
                    distinct += 1;
                    if distinct >= min_distinct {
                        break;
                    }
                }
            }
            if distinct < min_distinct {
                continue;
            }
            if reps >= min_hard
                || (self.soft_breaks >= 2
                    && self.total_steps.saturating_sub(self.last_soft_step) <= 256)
            {
                return LoopAction::HardStop;
            }
            if self.soft_breaks == 0
                || self.total_steps.saturating_sub(self.last_soft_step) >= period
            {
                self.soft_breaks += 1;
                self.last_soft_step = self.total_steps;
                return LoopAction::SoftBreak;
            }
        }

        LoopAction::Continue
    }
}

pub fn verify_gdp_1m_contraction_invariant(
    decays: &[f32],
    betas_h3: &[f32],
    state_samples: &[f32],
) -> Result<()> {
    for (i, &g) in decays.iter().enumerate() {
        if !g.is_finite() || g <= 0.0 || g >= 1.0 {
            bail!("GDP decay[{i}]={g} violates strict contraction (0, 1)");
        }
    }
    for (i, &b) in betas_h3.iter().enumerate() {
        if !b.is_finite() || !(0.0..=2.0).contains(&b) {
            bail!("GDP Householder beta[{i}]={b} violates stability range [0, 2]");
        }
    }
    for (i, &s) in state_samples.iter().enumerate() {
        if !s.is_finite() || s.abs() > 1e6 {
            bail!("GDP recurrent state[{i}]={s} diverged (LCD risk)");
        }
    }
    Ok(())
}
