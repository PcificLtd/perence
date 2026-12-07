use crate::fixtures::{FixtureBank, FlowKind};
use anyhow::{bail, Result};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    Low,
    Medium,
}

impl ReasoningEffort {
    pub fn as_str(&self) -> &'static str {
        match self {
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
        }
    }
}

pub fn parse_reasoning_effort(raw: Option<&str>) -> Result<ReasoningEffort> {
    let Some(val) = raw else {
        bail!("reasoning_effort is required and must be explicitly 'low' or 'medium'");
    };
    let normalized = val.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "low" => Ok(ReasoningEffort::Low),
        "medium" => Ok(ReasoningEffort::Medium),
        "high" => bail!("reasoning_effort 'high' is forbidden; specify 'low' or 'medium'"),
        "" => bail!("reasoning_effort cannot be empty; specify 'low' or 'medium'"),
        other => bail!("unsupported reasoning_effort '{other}'; must be 'low' or 'medium'"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProfileName {
    SparkDefault,
    LargeGpu,
    BurstStress,
}

impl ProfileName {
    pub fn as_str(&self) -> &'static str {
        match self {
            ProfileName::SparkDefault => "spark-default",
            ProfileName::LargeGpu => "large-gpu",
            ProfileName::BurstStress => "burst-stress",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileConfig {
    pub name: ProfileName,
    pub peak_concurrency: usize,
    pub total_sessions: usize,
    pub is_headline: bool,
    pub stress_only: bool,
}

impl ProfileConfig {
    pub fn spark_default() -> Self {
        Self {
            name: ProfileName::SparkDefault,
            peak_concurrency: 8,
            total_sessions: 16,
            is_headline: true,
            stress_only: false,
        }
    }

    pub fn large_gpu(peak_concurrency: usize, total_sessions: usize) -> Self {
        Self {
            name: ProfileName::LargeGpu,
            peak_concurrency: peak_concurrency.max(1),
            total_sessions: total_sessions.max(4),
            is_headline: true,
            stress_only: false,
        }
    }

    pub fn burst_stress(concurrency: usize) -> Self {
        let c = concurrency.max(1);
        Self {
            name: ProfileName::BurstStress,
            peak_concurrency: c,
            total_sessions: c,
            is_headline: false,
            stress_only: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum CancelSpec {
    MidGeneration { after_tokens: usize },
    AfterMs { ms: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledSession {
    pub session_id: String,
    pub flow: FlowKind,
    pub case_id: String,
    pub start_offset_ms: u64,
    pub estimated_duration_ms: u64,
    pub cancel_spec: Option<CancelSpec>,
    pub triggered_by_session: Option<String>,
    pub followup_after_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTimeline {
    pub seed: u64,
    pub profile_name: String,
    pub is_headline: bool,
    pub stress_only: bool,
    pub peak_concurrency_cap: usize,
    pub reasoning_effort: ReasoningEffort,
    pub sessions: Vec<ScheduledSession>,
}

impl SessionTimeline {
    fn active_at_ms(&self, t_ms: u64) -> usize {
        self.sessions
            .iter()
            .filter(|s| {
                t_ms >= s.start_offset_ms
                    && t_ms < s.start_offset_ms.saturating_add(s.estimated_duration_ms)
            })
            .count()
    }

    pub fn max_estimated_concurrency(&self) -> usize {
        let mut events: Vec<(u64, i32)> = Vec::with_capacity(self.sessions.len() * 2);
        for s in &self.sessions {
            events.push((s.start_offset_ms, 1));
            events.push((s.start_offset_ms.saturating_add(s.estimated_duration_ms), -1));
        }
        // Process departures (-1) before arrivals (+1) at identical timestamps.
        events.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut cur = 0i32;
        let mut peak = 0i32;
        for (_, delta) in events {
            cur += delta;
            if cur > peak {
                peak = cur;
            }
        }
        peak.max(0) as usize
    }

    pub fn median_estimated_concurrency(&self) -> usize {
        let end_ms = self
            .sessions
            .iter()
            .map(|s| s.start_offset_ms.saturating_add(s.estimated_duration_ms))
            .max()
            .unwrap_or(0);
        if end_ms == 0 {
            return 0;
        }
        let step = 500u64;
        let mut samples = Vec::new();
        let mut t = 0u64;
        while t < end_ms {
            let active = self.active_at_ms(t);
            if active > 0 {
                samples.push(active);
            }
            t += step;
        }
        if samples.is_empty() {
            return 0;
        }
        samples.sort_unstable();
        samples[samples.len() / 2]
    }
}

fn timeline_rng(seed: u64, profile_name: &str) -> ChaCha8Rng {
    let mut h = Sha256::new();
    h.update(b"threadline-timeline-v1:");
    h.update(seed.to_le_bytes());
    h.update(profile_name.as_bytes());
    let digest: [u8; 32] = h.finalize().into();
    ChaCha8Rng::from_seed(digest)
}

fn rng_u64(rng: &mut ChaCha8Rng, lo: u64, hi_inclusive: u64) -> u64 {
    let span = hi_inclusive.saturating_sub(lo).saturating_add(1);
    lo + (rng.next_u64() % span)
}

fn pick_index(rng: &mut ChaCha8Rng, len: usize) -> usize {
    (rng.next_u64() as usize) % len.max(1)
}

fn active_count_for(sessions: &[ScheduledSession], t_ms: u64) -> usize {
    sessions
        .iter()
        .filter(|s| {
            t_ms >= s.start_offset_ms
                && t_ms < s.start_offset_ms.saturating_add(s.estimated_duration_ms)
        })
        .count()
}

fn clamp_to_peak_cap(
    sessions: &[ScheduledSession],
    desired_start_ms: u64,
    duration_ms: u64,
    peak_cap: usize,
) -> u64 {
    let mut start = desired_start_ms;
    loop {
        let mut ok = true;
        let mut t = start;
        let end = start.saturating_add(duration_ms);
        while t < end {
            if active_count_for(sessions, t) >= peak_cap {
                ok = false;
                break;
            }
            t += 500;
        }
        if ok {
            return start;
        }
        start += 500;
    }
}

pub fn build_timeline(
    seed: u64,
    profile: &ProfileConfig,
    reasoning_effort: ReasoningEffort,
    bank: &FixtureBank,
) -> Result<SessionTimeline> {
    if bank.studio_cases.is_empty() || bank.guard_cases.is_empty() || bank.ask_cases.is_empty() {
        bail!("fixture bank must contain Studio, Guard, and Ask cases");
    }

    let mut rng = timeline_rng(seed, profile.name.as_str());
    let total = profile.total_sessions.max(1);
    let mut sessions: Vec<ScheduledSession> = Vec::with_capacity(total);

    if profile.stress_only {
        // Explicit non-headline burst stress lane: everyone starts at t = 0.
        for idx in 0..total {
            let (flow, case_id, est_dur) = match idx % 3 {
                0 => (
                    FlowKind::Studio,
                    bank.studio_cases[idx % bank.studio_cases.len()].case_id.clone(),
                    14_000,
                ),
                1 => (
                    FlowKind::Guard,
                    bank.guard_cases[idx % bank.guard_cases.len()].case_id.clone(),
                    6_000,
                ),
                _ => (
                    FlowKind::Ask,
                    bank.ask_cases[idx % bank.ask_cases.len()].case_id.clone(),
                    10_000,
                ),
            };
            sessions.push(ScheduledSession {
                session_id: format!("sess-{idx:02}"),
                flow,
                case_id,
                start_offset_ms: 0,
                estimated_duration_ms: est_dur,
                cancel_spec: None,
                triggered_by_session: None,
                followup_after_ms: None,
            });
        }
        return Ok(SessionTimeline {
            seed,
            profile_name: profile.name.as_str().to_string(),
            is_headline: false,
            stress_only: true,
            peak_concurrency_cap: profile.peak_concurrency,
            reasoning_effort,
            sessions,
        });
    }

    // Narrative opening for realistic interactive traffic:
    // 1 person starts at t = 0 (Studio).
    let s0_case = bank.studio_cases[pick_index(&mut rng, bank.studio_cases.len())].case_id.clone();
    sessions.push(ScheduledSession {
        session_id: "sess-00".to_string(),
        flow: FlowKind::Studio,
        case_id: s0_case,
        start_offset_ms: 0,
        estimated_duration_ms: 14_000,
        cancel_spec: None,
        triggered_by_session: None,
        followup_after_ms: None,
    });

    // Later a second person joins and cancels mid-generation (measured real cancel).
    if total >= 2 {
        let s1_start = rng_u64(&mut rng, 1800, 3400);
        let s1_case =
            bank.studio_cases[pick_index(&mut rng, bank.studio_cases.len())].case_id.clone();
        sessions.push(ScheduledSession {
            session_id: "sess-01".to_string(),
            flow: FlowKind::Studio,
            case_id: s1_case,
            start_offset_ms: s1_start,
            estimated_duration_ms: 5_000,
            cancel_spec: Some(CancelSpec::MidGeneration { after_tokens: 6 }),
            triggered_by_session: None,
            followup_after_ms: None,
        });
    }

    // Then a third person joins so 3 are active.
    if total >= 3 {
        let prev = sessions[1].start_offset_ms;
        let s2_start = prev + rng_u64(&mut rng, 1200, 2400);
        let s2_case =
            bank.studio_cases[pick_index(&mut rng, bank.studio_cases.len())].case_id.clone();
        sessions.push(ScheduledSession {
            session_id: "sess-02".to_string(),
            flow: FlowKind::Studio,
            case_id: s2_case,
            start_offset_ms: s2_start,
            estimated_duration_ms: 14_000,
            cancel_spec: None,
            triggered_by_session: None,
            followup_after_ms: None,
        });
    }

    // Remaining sessions arrive unevenly: mix of Studio, post-Studio Guard reviews, and Ask help desk.
    // Includes a brief busy wave that exercises up to peak_concurrency while keeping median active 1..=4.
    let remaining = total.saturating_sub(sessions.len());
    let mut cursor_ms = sessions.last().map(|s| s.start_offset_ms).unwrap_or(0);
    let mut studio_ids: Vec<String> = sessions
        .iter()
        .filter(|s| s.flow == FlowKind::Studio && s.cancel_spec.is_none())
        .map(|s| s.session_id.clone())
        .collect();

    // Pick a wave window around the middle third of arrivals so concurrency briefly peaks.
    let wave_start_i = remaining / 3;
    let wave_count = (profile.peak_concurrency.saturating_sub(2)).min(remaining.saturating_sub(wave_start_i));

    let mut studio_cursor = 0usize;
    let mut guard_cursor = 0usize;
    let mut ask_cursor = 0usize;

    for i in 0..remaining {
        let idx = sessions.len();
        let in_busy_wave = i >= wave_start_i && i < wave_start_i + wave_count;

        let gap_ms = if in_busy_wave {
            rng_u64(&mut rng, 400, 1400)
        } else {
            rng_u64(&mut rng, 3200, 6800)
        };
        cursor_ms = cursor_ms.saturating_add(gap_ms);

        // Balance flows: ~40% Studio, ~35% Guard (post-listing review), ~25% Ask (end-of-session help desk).
        let (flow, case_id, est_dur, triggered_by, followup_after_ms) = if i + 2 >= remaining {
            // Ensure Ask help-desk sessions occur near the end of the timeline.
            let c = &bank.ask_cases[(ask_cursor + pick_index(&mut rng, bank.ask_cases.len())) % bank.ask_cases.len()];
            ask_cursor += 1;
            (FlowKind::Ask, c.case_id.clone(), 11_000, None, Some(rng_u64(&mut rng, 1500, 3500)))
        } else {
            match i % 5 {
                0 | 2 => {
                    let c = &bank.studio_cases[(studio_cursor + pick_index(&mut rng, bank.studio_cases.len())) % bank.studio_cases.len()];
                    studio_cursor += 1;
                    (FlowKind::Studio, c.case_id.clone(), 14_000, None, None)
                }
                1 | 3 => {
                    let c = &bank.guard_cases[(guard_cursor + pick_index(&mut rng, bank.guard_cases.len())) % bank.guard_cases.len()];
                    guard_cursor += 1;
                    let parent = if !studio_ids.is_empty() {
                        Some(studio_ids[guard_cursor % studio_ids.len()].clone())
                    } else {
                        None
                    };
                    (FlowKind::Guard, c.case_id.clone(), 6_500, parent, None)
                }
                _ => {
                    let c = &bank.ask_cases[(ask_cursor + pick_index(&mut rng, bank.ask_cases.len())) % bank.ask_cases.len()];
                    ask_cursor += 1;
                    (FlowKind::Ask, c.case_id.clone(), 11_000, None, Some(rng_u64(&mut rng, 1500, 3500)))
                }
            }
        };

        let start_offset_ms =
            clamp_to_peak_cap(&sessions, cursor_ms, est_dur, profile.peak_concurrency);
        let session_id = format!("sess-{idx:02}");
        if flow == FlowKind::Studio {
            studio_ids.push(session_id.clone());
        }

        // Add a second cancel on larger runs to test concurrency cancel isolation repeatedly.
        let cancel_spec = if total >= 16 && i == wave_start_i + 1 && flow == FlowKind::Studio {
            Some(CancelSpec::MidGeneration { after_tokens: 8 })
        } else {
            None
        };

        sessions.push(ScheduledSession {
            session_id,
            flow,
            case_id,
            start_offset_ms,
            estimated_duration_ms: if cancel_spec.is_some() { 5_000 } else { est_dur },
            cancel_spec,
            triggered_by_session: triggered_by,
            followup_after_ms,
        });
    }

    sessions.sort_by_key(|s| (s.start_offset_ms, s.session_id.clone()));

    Ok(SessionTimeline {
        seed,
        profile_name: profile.name.as_str().to_string(),
        is_headline: profile.is_headline,
        stress_only: profile.stress_only,
        peak_concurrency_cap: profile.peak_concurrency,
        reasoning_effort,
        sessions,
    })
}
