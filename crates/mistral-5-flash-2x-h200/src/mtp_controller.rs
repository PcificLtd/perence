use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use zeroize::Zeroize;

use crate::model_config::MAX_MTP_DEPTH;

pub const DEPTH_SLOTS: usize = 5;
pub const COOLDOWN_TICKS: u8 = 6;
pub const LOW_CONF_REJECT_SHRINK_STREAK: u8 = 4;
pub const DEFAULT_REPROBE_PLAIN_TICKS: u32 = 48;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpRound {
    pub depth: u8,
    pub accepted: u8,
    pub round_ms: f64,
    pub conf0: f32,
    pub last_conf: f32,
    pub plain_ms: f64,
    pub power_watts: Option<f64>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MtpPlanMode {
    Plain,
    #[default]
    Draft,
    Piggyback,
    Reprobe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpPlan {
    pub depth: u8,
    pub mode: MtpPlanMode,
}

impl MtpPlan {
    pub const fn emitted_tokens(self) -> u8 {
        match self.mode {
            MtpPlanMode::Plain => 1,
            MtpPlanMode::Draft | MtpPlanMode::Piggyback | MtpPlanMode::Reprobe => {
                self.depth.saturating_add(1)
            }
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum EnergyPolicy {
    #[default]
    Full,
    Auto,
    Eco,
}

impl EnergyPolicy {
    const fn admission_multiplier(self) -> f64 {
        match self {
            Self::Full => 1.0,
            Self::Auto => 1.25,
            Self::Eco => 1.5,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MtpSlotState {
    pub active_mtp_depth: u8,
    pub ema_plain_ms: f64,
    pub ema_mtp_ms_by_depth: [f64; DEPTH_SLOTS],
    pub mtp_depth_hits: [u32; DEPTH_SLOTS],
    pub cooldown: u8,
    pub probe_pending: bool,
    pub plain_ticks_unprobed: u32,
    pub plain_hits: u64,
    pub ema_plain_tokens_per_joule: f64,
    pub ema_tokens_per_joule_by_depth: [f64; DEPTH_SLOTS],
    pub plain_energy_hits: u64,
    pub low_conf_reject_streak: u8,
}

impl MtpSlotState {
    fn new(max_depth: u8) -> Self {
        Self {
            active_mtp_depth: max_depth,
            ema_plain_ms: 0.0,
            ema_mtp_ms_by_depth: [2.0; DEPTH_SLOTS],
            mtp_depth_hits: [0; DEPTH_SLOTS],
            cooldown: 0,
            probe_pending: false,
            plain_ticks_unprobed: 0,
            plain_hits: 0,
            ema_plain_tokens_per_joule: 0.0,
            ema_tokens_per_joule_by_depth: [0.0; DEPTH_SLOTS],
            plain_energy_hits: 0,
            low_conf_reject_streak: 0,
        }
    }
}

impl Default for MtpSlotState {
    fn default() -> Self {
        Self::new(MAX_MTP_DEPTH)
    }
}

#[derive(Debug, Clone)]
pub struct MtpController {
    max_depth: u8,
    energy_policy: EnergyPolicy,
    fixed_depth: bool,
    slots: BTreeMap<u64, MtpSlotState>,
}

impl MtpController {
    pub fn new(max_depth: u8) -> Self {
        Self::with_energy_policy(max_depth, EnergyPolicy::Full)
    }

    pub fn with_energy_policy(max_depth: u8, energy_policy: EnergyPolicy) -> Self {
        Self {
            max_depth: max_depth.min(MAX_MTP_DEPTH),
            energy_policy,
            fixed_depth: false,
            slots: BTreeMap::new(),
        }
    }

    pub fn fixed_depth_from_env() -> bool {
        match std::env::var("FLASH422B_MTP_FIXED_DEPTH") {
            Ok(value) => !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            ),
            Err(_) => true,
        }
    }

    pub fn parse_depth_setting(raw: &str, default_depth: u8) -> u8 {
        raw.trim()
            .parse::<u8>()
            .map(|value| value.min(MAX_MTP_DEPTH))
            .unwrap_or_else(|_| default_depth.min(MAX_MTP_DEPTH))
    }

    pub fn depth_from_env(default_depth: u8) -> u8 {
        match std::env::var("FLASH422B_MTP_DEPTH") {
            Ok(value) => Self::parse_depth_setting(&value, default_depth),
            Err(_) => default_depth.min(MAX_MTP_DEPTH),
        }
    }

    pub fn set_fixed_depth(&mut self, fixed: bool) {
        self.fixed_depth = fixed;
    }

    pub fn fixed_depth(&self) -> bool {
        self.fixed_depth
    }

    pub fn max_depth(&self) -> u8 {
        self.max_depth
    }

    pub fn slot(&self, slot: u64) -> MtpSlotState {
        self.slots
            .get(&slot)
            .cloned()
            .unwrap_or_else(|| MtpSlotState::new(self.max_depth))
    }

    pub fn slot_mut(&mut self, slot: u64) -> &mut MtpSlotState {
        self.slots
            .entry(slot)
            .or_insert_with(|| MtpSlotState::new(self.max_depth))
    }

    pub fn remove_slot(&mut self, slot: u64) {
        self.slots.remove(&slot);
    }

    pub fn plan(&mut self, slot: u64, spec_pass_already_paid: bool) -> MtpPlan {
        let max_depth = self.max_depth;
        if max_depth == 0 {
            return MtpPlan {
                depth: 0,
                mode: MtpPlanMode::Plain,
            };
        }
        if self.fixed_depth {
            let state = self.slot_mut(slot);
            state.active_mtp_depth = max_depth;
            state.cooldown = 0;
            state.probe_pending = false;
            return MtpPlan {
                depth: max_depth,
                mode: MtpPlanMode::Draft,
            };
        }
        let state = self.slot_mut(slot);
        if state.active_mtp_depth == 0 {
            return MtpPlan {
                depth: 0,
                mode: MtpPlanMode::Plain,
            };
        }
        let depth = state.active_mtp_depth.min(max_depth).max(1);
        let mode = if state.cooldown > 0 {
            if spec_pass_already_paid {
                MtpPlanMode::Piggyback
            } else {
                MtpPlanMode::Plain
            }
        } else if state.probe_pending {
            MtpPlanMode::Reprobe
        } else {
            MtpPlanMode::Draft
        };
        if mode == MtpPlanMode::Plain {
            MtpPlan { depth: 0, mode }
        } else {
            MtpPlan { depth, mode }
        }
    }

    pub fn record_plain(
        &mut self,
        slot: u64,
        ms_per_token: f64,
        power_watts: Option<f64>,
    ) -> Result<()> {
        ensure!(
            ms_per_token.is_finite() && ms_per_token > 0.0,
            "plain decode time must be finite and positive"
        );
        let state = self.slot_mut(slot);
        state.ema_plain_ms = if state.plain_hits == 0 {
            ms_per_token
        } else {
            0.80 * state.ema_plain_ms + 0.20 * ms_per_token
        };
        state.plain_hits = state.plain_hits.saturating_add(1);
        if let Some(tokens_per_joule) = tokens_per_joule(1, ms_per_token, power_watts)? {
            state.ema_plain_tokens_per_joule = if state.plain_energy_hits == 0 {
                tokens_per_joule
            } else {
                0.80 * state.ema_plain_tokens_per_joule + 0.20 * tokens_per_joule
            };
            state.plain_energy_hits = state.plain_energy_hits.saturating_add(1);
        }
        if state.cooldown > 0 {
            state.cooldown -= 1;
            if state.cooldown == 0 {
                state.probe_pending = true;
                state.plain_ticks_unprobed = 0;
            }
        } else if !state.probe_pending {
            state.plain_ticks_unprobed = state.plain_ticks_unprobed.saturating_add(1);
            if state.plain_ticks_unprobed >= DEFAULT_REPROBE_PLAIN_TICKS {
                state.plain_ticks_unprobed = 0;
                state.probe_pending = true;
            }
        }
        Ok(())
    }

    pub fn record_spec(&mut self, slot: u64, round: MtpRound) -> Result<()> {
        ensure!(
            self.max_depth > 0 && (1..=self.max_depth).contains(&round.depth),
            "invalid MTP depth {}",
            round.depth
        );
        ensure!(
            round.accepted <= round.depth,
            "accepted exceeds draft depth"
        );
        ensure!(
            round.round_ms.is_finite() && round.round_ms > 0.0,
            "speculative round time must be finite and positive"
        );
        ensure!(
            round.plain_ms.is_finite() && round.plain_ms >= 0.0,
            "plain reference time must be finite and non-negative"
        );

        let max_depth = self.max_depth;
        let energy_policy = self.energy_policy;
        let fixed_depth = self.fixed_depth;
        let state = self.slot_mut(slot);
        if state.cooldown > 0 {
            state.cooldown -= 1;
        }
        state.probe_pending = false;
        state.plain_ticks_unprobed = 0;

        let emitted = round.accepted.saturating_add(1);
        let eff_depth = if fixed_depth {
            round.depth.min(max_depth).clamp(1, 5)
        } else {
            round.depth.min(state.active_mtp_depth.max(1)).min(5)
        };
        let d_idx = usize::from(eff_depth - 1);
        let ms_per_token = round.round_ms / f64::from(emitted);
        if state.mtp_depth_hits[d_idx] == 0 {
            state.ema_mtp_ms_by_depth[d_idx] = ms_per_token;
        } else {
            state.ema_mtp_ms_by_depth[d_idx] =
                0.80 * state.ema_mtp_ms_by_depth[d_idx] + 0.20 * ms_per_token;
        }
        state.mtp_depth_hits[d_idx] = state.mtp_depth_hits[d_idx].saturating_add(1);

        if let Some(tokens_per_joule) =
            tokens_per_joule(u64::from(emitted), round.round_ms, round.power_watts)?
        {
            state.ema_tokens_per_joule_by_depth[d_idx] = if state.mtp_depth_hits[d_idx] == 1 {
                tokens_per_joule
            } else {
                0.80 * state.ema_tokens_per_joule_by_depth[d_idx] + 0.20 * tokens_per_joule
            };
        }

        if fixed_depth {
            state.active_mtp_depth = max_depth;
            state.cooldown = 0;
            state.low_conf_reject_streak = 0;
            return Ok(());
        }

        let conf0 = valid_confidence(round.conf0);
        let last_conf = valid_confidence(round.last_conf);
        if round.accepted == 0 && conf0.is_some_and(|confidence| confidence < 0.35) {
            state.low_conf_reject_streak = state.low_conf_reject_streak.saturating_add(1);
        } else {
            state.low_conf_reject_streak = 0;
        }
        let has_measured_plain = state.plain_hits > 0 && state.ema_plain_ms > 0.0;
        let mut best_lower_ms = if has_measured_plain {
            state.ema_plain_ms
        } else {
            f64::INFINITY
        };
        let mut best_lower_energy = state.ema_plain_tokens_per_joule;
        for lower in 0..d_idx {
            if state.mtp_depth_hits[lower] >= 4 {
                best_lower_ms = best_lower_ms.min(state.ema_mtp_ms_by_depth[lower]);
                let energy = state.ema_tokens_per_joule_by_depth[lower];
                if energy > 0.0 {
                    best_lower_energy = if best_lower_energy > 0.0 {
                        best_lower_energy.max(energy)
                    } else {
                        energy
                    };
                }
            }
        }

        if d_idx == 0
            && has_measured_plain
            && state.ema_mtp_ms_by_depth[0] > state.ema_plain_ms * 1.08
        {
            state.cooldown = COOLDOWN_TICKS;
            state.probe_pending = false;
        } else if d_idx > 0
            && state.mtp_depth_hits[d_idx] >= 4
            && state.ema_mtp_ms_by_depth[d_idx] > best_lower_ms * 1.05
        {
            state.active_mtp_depth = state.active_mtp_depth.saturating_sub(1).max(1);
        } else if state.low_conf_reject_streak >= LOW_CONF_REJECT_SHRINK_STREAK
            && state.active_mtp_depth > 1
        {
            state.active_mtp_depth -= 1;
            state.low_conf_reject_streak = 0;
        } else if round.accepted >= eff_depth
            && state.active_mtp_depth < 5
            && state.active_mtp_depth < max_depth
            && last_conf.is_some_and(|confidence| confidence >= 0.50)
        {
            let next = usize::from(eff_depth);
            let latency_ok = eff_depth < 3
                || state.mtp_depth_hits[next] < 4
                || state.ema_mtp_ms_by_depth[next] <= state.ema_mtp_ms_by_depth[d_idx] * 1.03;
            if latency_ok && energy_allows(energy_policy, state, d_idx, best_lower_energy) {
                state.active_mtp_depth += 1;
            }
        } else if round.accepted == eff_depth.saturating_sub(1)
            && eff_depth < 3
            && last_conf.is_some_and(|confidence| confidence >= 0.65)
        {
            let next = usize::from(eff_depth);
            let latency_ok = state.mtp_depth_hits[next] < 4
                || state.ema_mtp_ms_by_depth[next] <= state.ema_mtp_ms_by_depth[d_idx] * 1.02;
            if latency_ok && energy_allows(energy_policy, state, d_idx, best_lower_energy) {
                state.active_mtp_depth = (state.active_mtp_depth + 1).min(max_depth);
            }
        }

        Ok(())
    }
}

fn energy_allows(
    policy: EnergyPolicy,
    state: &MtpSlotState,
    d_idx: usize,
    best_lower: f64,
) -> bool {
    if policy == EnergyPolicy::Full || best_lower <= 0.0 {
        return true;
    }
    let current = state.ema_tokens_per_joule_by_depth[d_idx];
    current <= 0.0 || current >= best_lower * policy.admission_multiplier()
}

fn valid_confidence(value: f32) -> Option<f32> {
    (value.is_finite() && (0.0..=1.0).contains(&value)).then_some(value)
}

fn tokens_per_joule(tokens: u64, elapsed_ms: f64, power_watts: Option<f64>) -> Result<Option<f64>> {
    let Some(power_watts) = power_watts else {
        return Ok(None);
    };
    ensure!(
        power_watts.is_finite() && power_watts > 0.0,
        "power must be finite and positive"
    );
    let joules = power_watts * elapsed_ms / 1_000.0;
    Ok((joules > 0.0).then_some(tokens as f64 / joules))
}

pub const PROMPT_LOOKUP_WINDOW_TOKENS: usize = 2_048;
const PROMPT_LOOKUP_HASH_SLOTS: usize = 2_048;
const NO_LOOKUP_POS: u16 = u16::MAX;
const LOOKUP_MASK: usize = PROMPT_LOOKUP_WINDOW_TOKENS - 1;
const _: () = assert!(
    PROMPT_LOOKUP_WINDOW_TOKENS.is_power_of_two()
        && PROMPT_LOOKUP_WINDOW_TOKENS < NO_LOOKUP_POS as usize
        && PROMPT_LOOKUP_HASH_SLOTS.is_power_of_two()
);

#[derive(Debug, Clone)]
pub struct PromptLookupIndex {
    tokens: Box<[u32]>,
    heads: Box<[u16]>,
    older: Box<[u16]>,
    next: usize,
    len: usize,
}

impl Default for PromptLookupIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for PromptLookupIndex {
    fn drop(&mut self) {
        self.clear_and_zeroize();
    }
}

impl PromptLookupIndex {
    pub fn new() -> Self {
        Self {
            tokens: vec![0; PROMPT_LOOKUP_WINDOW_TOKENS].into_boxed_slice(),
            heads: vec![NO_LOOKUP_POS; PROMPT_LOOKUP_HASH_SLOTS].into_boxed_slice(),
            older: vec![NO_LOOKUP_POS; PROMPT_LOOKUP_WINDOW_TOKENS].into_boxed_slice(),
            next: 0,
            len: 0,
        }
    }

    pub fn enabled_from_env() -> bool {
        match std::env::var("FLASH422B_PROMPT_LOOKUP") {
            Ok(value) => matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            ),
            Err(_) => false,
        }
    }

    pub fn clear_and_zeroize(&mut self) {
        self.tokens.zeroize();
        self.heads.zeroize();
        self.older.zeroize();
        self.heads.fill(NO_LOOKUP_POS);
        self.older.fill(NO_LOOKUP_POS);
        self.next = 0;
        self.len = 0;
    }

    pub fn extend(&mut self, new_tokens: &[u32]) {
        let start = new_tokens.len().saturating_sub(PROMPT_LOOKUP_WINDOW_TOKENS);
        if new_tokens.len() >= PROMPT_LOOKUP_WINDOW_TOKENS && self.len != 0 {
            self.clear_and_zeroize();
        }
        for &token in &new_tokens[start..] {
            self.push(token);
        }
    }

    fn bucket(&self, start: usize) -> usize {
        hash_ngram(&[
            self.tokens[start],
            self.tokens[(start + 1) & LOOKUP_MASK],
            self.tokens[(start + 2) & LOOKUP_MASK],
        ])
    }

    pub fn push(&mut self, token: u32) {
        if self.len >= 3 {
            let start = self.next.wrapping_sub(3) & LOOKUP_MASK;
            let bucket = self.bucket(start);
            self.older[start] = std::mem::replace(&mut self.heads[bucket], start as u16);
        }
        self.tokens[self.next] = token;
        self.next = (self.next + 1) & LOOKUP_MASK;
        self.len = (self.len + 1).min(PROMPT_LOOKUP_WINDOW_TOKENS);
    }

    pub fn draft_lookup(&self, max_draft: usize) -> Vec<u32> {
        let cap = max_draft.min(MAX_MTP_DEPTH as usize);
        if cap == 0 || self.len < 4 {
            return Vec::new();
        }
        self.match_ngram(4, cap)
            .or_else(|| self.match_ngram(3, cap))
            .unwrap_or_default()
    }

    fn match_ngram(&self, n: usize, cap: usize) -> Option<Vec<u32>> {
        let suffix = self.next.wrapping_sub(n) & LOOKUP_MASK;
        let mut pos = self.heads[self.bucket(suffix)];
        let mut previous = 3;
        while pos != NO_LOOKUP_POS {
            let start = usize::from(pos);
            let distance = (self.next.wrapping_sub(start + 1) & LOOKUP_MASK) + 1;
            if distance <= previous || distance > self.len {
                break;
            }
            if distance > n
                && (0..n).all(|i| {
                    self.tokens[(start + i) & LOOKUP_MASK]
                        == self.tokens[(suffix + i) & LOOKUP_MASK]
                })
            {
                return Some(
                    (0..cap.min(distance - n))
                        .map(|i| self.tokens[(start + n + i) & LOOKUP_MASK])
                        .collect(),
                );
            }
            previous = distance;
            pos = self.older[start];
        }
        None
    }
}

fn hash_ngram(tokens: &[u32]) -> usize {
    let mut acc = 0x9e37_79b9_7f4a_7c15u64;
    for &token in tokens {
        acc ^= u64::from(token).wrapping_add(0x517c_c1b7_2722_0a95);
        acc = acc.rotate_left(13).wrapping_mul(0xff51_afd7_ed55_8ccd);
    }
    (acc as usize) & (PROMPT_LOOKUP_HASH_SLOTS - 1)
}
