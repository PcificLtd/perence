use perence_probe::protocol::ShmEngineMetrics;
use perence_probe::shm::ShmTelemetryWriter;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopGuardAction {
    Continue,
    SoftBreak,
    HardStop,
}

#[derive(Debug, Clone)]
pub struct LiveLoopGuard {
    history: VecDeque<u32>,
    soft_breaks: usize,
    last_soft_step: usize,
    clean_steps: usize,
    steps: usize,
    rep_penalty_boost: f32,
    presence_penalty_boost: f32,
    temp_boost: f32,
}

impl Default for LiveLoopGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveLoopGuard {
    pub const HISTORY_CAP: usize = 2048;

    pub fn new() -> Self {
        Self {
            history: VecDeque::with_capacity(Self::HISTORY_CAP),
            soft_breaks: 0,
            last_soft_step: 0,
            clean_steps: 0,
            steps: 0,
            rep_penalty_boost: 0.0,
            presence_penalty_boost: 0.0,
            temp_boost: 0.0,
        }
    }

    pub fn rep_penalty_boost(&self) -> f32 {
        self.rep_penalty_boost
    }

    pub fn presence_penalty_boost(&self) -> f32 {
        self.presence_penalty_boost
    }

    pub fn temp_boost(&self) -> f32 {
        self.temp_boost
    }

    pub fn has_active_boost(&self) -> bool {
        self.rep_penalty_boost > 1e-4 || self.presence_penalty_boost > 1e-4
    }

    pub fn soft_breaks(&self) -> usize {
        self.soft_breaks
    }

    fn trigger_soft(&mut self) -> LoopGuardAction {
        self.soft_breaks += 1;
        self.last_soft_step = self.steps;
        self.clean_steps = 0;
        self.rep_penalty_boost = (self.rep_penalty_boost + 0.15).min(0.60);
        self.presence_penalty_boost = (self.presence_penalty_boost + 0.35).min(1.40);
        self.temp_boost = (self.temp_boost + 0.15).min(0.45);
        if self.soft_breaks >= 4 {
            return LoopGuardAction::HardStop;
        }
        LoopGuardAction::SoftBreak
    }

    pub fn push(&mut self, token: u32) -> LoopGuardAction {
        self.steps += 1;
        if self.history.len() == Self::HISTORY_CAP {
            self.history.pop_front();
        }
        self.history.push_back(token);
        let slice = self.history.make_contiguous();
        let n = slice.len();

        let mut run = 1usize;
        while run < n && slice[n - 1 - run] == token {
            run += 1;
        }
        if run >= 40 {
            return LoopGuardAction::HardStop;
        }
        if run == 24 || run == 32 {
            return self.trigger_soft();
        }

        for p in 2..=128 {
            let (need_soft, need_hard) = if p <= 8 {
                (5usize, 8usize)
            } else if p <= 24 {
                (4usize, 6usize)
            } else {
                (3usize, 4usize)
            };
            if n < p * need_soft {
                continue;
            }
            let tail = &slice[n - p..];
            let mut repeats = 1usize;
            while (repeats + 1) * p <= n {
                let off = n - (repeats + 1) * p;
                if &slice[off..off + p] == tail {
                    repeats += 1;
                } else {
                    break;
                }
            }
            if repeats >= need_hard {
                return LoopGuardAction::HardStop;
            }
            if repeats == need_soft {
                if self.soft_breaks >= 2 && self.steps.saturating_sub(self.last_soft_step) <= 256 {
                    return LoopGuardAction::HardStop;
                }
                return self.trigger_soft();
            }
        }

        if n >= 160 && n.is_multiple_of(8) {
            let win = 24usize;
            let tail = &slice[n - win..];
            let mut seen = 0usize;
            let mut pos = 0usize;
            let limit = n - win;
            while pos + win <= limit {
                if &slice[pos..pos + win] == tail {
                    seen += 1;
                    pos += win;
                } else {
                    pos += 1;
                }
            }
            if seen >= 4 {
                return LoopGuardAction::HardStop;
            }
            if seen == 3 && self.steps.saturating_sub(self.last_soft_step) >= 32 {
                return self.trigger_soft();
            }
        }

        self.clean_steps += 1;
        if self.clean_steps >= 32 && self.has_active_boost() {
            self.clean_steps = 0;
            self.rep_penalty_boost = (self.rep_penalty_boost - 0.05).max(0.0);
            self.presence_penalty_boost = (self.presence_penalty_boost - 0.12).max(0.0);
            self.temp_boost = (self.temp_boost - 0.05).max(0.0);
        }
        LoopGuardAction::Continue
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiscreteEcuRegime {
    FullPerformance,
    PowerCapTrim,
    ThermalProtect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscreteEcuDecision {
    pub regime: DiscreteEcuRegime,
    pub max_dflash_block: usize,
    pub max_prefill_chunk: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Rtx5090TelemetryEcu {
    pub power_limit_w: f64,
    pub thermal_warn_c: u16,
    pub thermal_throttle_c: u16,
}

impl Default for Rtx5090TelemetryEcu {
    fn default() -> Self {
        Self {
            power_limit_w: crate::RTX5090_DEFAULT_POWER_LIMIT_W,
            thermal_warn_c: 78,
            thermal_throttle_c: 83,
        }
    }
}

impl Rtx5090TelemetryEcu {
    pub fn evaluate(
        &self,
        die_temp_c: u16,
        power_draw_w: f64,
        power_limit_w: f64,
        base_dflash_block: usize,
    ) -> DiscreteEcuDecision {
        let lim = if power_limit_w > 0.0 {
            power_limit_w
        } else {
            self.power_limit_w
        };
        if die_temp_c >= self.thermal_throttle_c {
            return DiscreteEcuDecision {
                regime: DiscreteEcuRegime::ThermalProtect,
                max_dflash_block: (base_dflash_block / 2).max(4),
                max_prefill_chunk: 2_048,
            };
        }
        if die_temp_c >= self.thermal_warn_c || power_draw_w >= lim * 0.96 {
            return DiscreteEcuDecision {
                regime: DiscreteEcuRegime::PowerCapTrim,
                max_dflash_block: base_dflash_block.min(12),
                max_prefill_chunk: 4_096,
            };
        }
        DiscreteEcuDecision {
            regime: DiscreteEcuRegime::FullPerformance,
            max_dflash_block: base_dflash_block,
            max_prefill_chunk: 8_192,
        }
    }
}

pub struct MuseShmPublisher {
    writer: Option<ShmTelemetryWriter>,
}

impl MuseShmPublisher {
    pub fn open(path: &str) -> Self {
        Self {
            writer: ShmTelemetryWriter::create(std::path::Path::new(path)).ok(),
        }
    }

    pub fn publish(&mut self, metrics: &ShmEngineMetrics) {
        if let Some(w) = self.writer.as_mut() {
            let _ = w.write(metrics);
        }
    }
}
