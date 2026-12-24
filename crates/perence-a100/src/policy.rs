use crate::cache::PAGE;
use std::time::Instant;

use anyhow::{Result, ensure};
use qwen4_server::{
    qwen4_chat::compute_mrope_positions, qwen4_sampler::TokenDistribution,
    qwen4_tokenizer::IMAGE_PAD_ID,
};
use zeroize::{Zeroize, Zeroizing};

struct Snapshot {
    scope: String,
    visual: Option<[u8; 32]>,
    ids: Zeroizing<Vec<i32>>,
    expiry: Option<Instant>,
    used: u64,
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        self.scope.zeroize();
        self.visual.zeroize();
    }
}

#[cfg(any(test, feature = "native"))]
pub(crate) struct Retained<'a> {
    pub slot: usize,
    pub scope: &'a str,
    pub ids: &'a [i32],
    pub expires: Instant,
}

pub struct Prefixes {
    entries: Vec<Option<Snapshot>>,
    base: usize,
    step: u64,
}

#[derive(Default)]
pub struct Match {
    pub hit: Option<(usize, usize)>,
    pub common: usize,
}

impl Prefixes {
    pub fn new(base: usize, count: usize) -> Self {
        Self {
            entries: (0..count).map(|_| None).collect(),
            base,
            step: 0,
        }
    }

    #[cfg(any(test, feature = "native"))]
    pub(crate) fn resumable(&self, now: Instant) -> Vec<Retained<'_>> {
        let mut items = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, entry)| {
                let e = entry.as_ref()?;
                let expires = e.expiry?;
                (expires > now
                    && e.visual.is_none()
                    && !e.ids.is_empty()
                    && e.ids.len().is_multiple_of(64))
                .then_some((
                    e.used,
                    Retained {
                        slot: i + self.base,
                        scope: &e.scope,
                        ids: &e.ids,
                        expires,
                    },
                ))
            })
            .collect::<Vec<_>>();
        items.sort_unstable_by_key(|(used, _)| std::cmp::Reverse(*used));
        items.into_iter().map(|(_, item)| item).collect()
    }

    pub fn slot(&self) -> Option<usize> {
        self.entries
            .iter()
            .position(Option::is_none)
            .map(|n| self.base + n)
    }

    pub fn insert(
        &mut self,
        slot: usize,
        scope: &str,
        visual: Option<[u8; 32]>,
        ids: &[i32],
        expiry: Option<Instant>,
    ) {
        self.step += 1;
        self.entries[slot - self.base] = Some(Snapshot {
            scope: scope.to_owned(),
            visual,
            ids: Zeroizing::new(ids.to_vec()),
            expiry,
            used: self.step,
        });
    }

    pub fn probe(
        &mut self,
        scope: &str,
        visual: Option<[u8; 32]>,
        ids: &[i32],
        now: Instant,
    ) -> Match {
        let mut found = Match::default();
        for (n, entry) in self.entries.iter().enumerate() {
            let Some(entry) = entry else { continue };
            if scope != entry.scope
                || visual != entry.visual
                || entry.expiry.is_some_and(|t| t <= now)
            {
                continue;
            }
            let common = entry
                .ids
                .iter()
                .zip(ids)
                .take_while(|(a, b)| a == b)
                .count();
            found.common = found.common.max(common);
            if common == entry.ids.len() && found.hit.is_none_or(|(_, len)| len < common) {
                found.hit = Some((n + self.base, common));
            }
        }
        if let Some((slot, _)) = found.hit {
            self.step += 1;
            self.entries[slot - self.base].as_mut().unwrap().used = self.step;
        }
        found
    }

    pub fn evict(&mut self) -> Option<usize> {
        let n = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| e.as_ref().map(|s| (i, s.used)))
            .min_by_key(|&(_, v)| v)?
            .0;
        self.entries[n] = None;
        Some(n + self.base)
    }

    fn remove(&mut self, test: impl Fn(&Snapshot) -> bool) -> Vec<usize> {
        self.entries
            .iter_mut()
            .enumerate()
            .filter_map(|(i, e)| {
                if e.as_ref().is_some_and(&test) {
                    *e = None;
                    Some(i + self.base)
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn expire(&mut self, now: Instant) -> Vec<usize> {
        self.remove(|s| s.expiry.is_some_and(|t| t <= now))
    }

    pub fn next_expiry(&self) -> Option<Instant> {
        self.entries.iter().flatten().filter_map(|s| s.expiry).min()
    }

    pub fn delete(&mut self, scope: &str) -> Vec<usize> {
        self.remove(|s| s.scope == scope)
    }
}

pub fn intermediate(cached: usize, common: usize, end: usize) -> Option<usize> {
    if common >= end {
        return None;
    }
    if common > cached && (common >= PAGE || (end <= 2 * PAGE && common - cached >= 16)) {
        Some(common)
    } else if cached == 0 && end > 2 * PAGE {
        Some((end - 32) / 16 * 16)
    } else {
        None
    }
}

pub fn hopper_intermediate(cached: usize, common: usize, end: usize) -> Option<usize> {
    let cut = intermediate(cached, common, end)?;
    if end <= 2048 {
        return Some(cut);
    }
    let aligned = cut.min(end - 32) / 64 * 64;
    (aligned > cached).then_some(aligned)
}

pub fn snapshot_mask<I>(capacity: usize, entries: I) -> u64
where
    I: IntoIterator<Item = (bool, bool)>,
    I::IntoIter: DoubleEndedIterator + ExactSizeIterator,
{
    if capacity == 0 {
        return 0;
    }
    let mut rows = 0;
    let mut newer = 0;
    for (i, (save, prewarm)) in entries.into_iter().enumerate().rev() {
        if save && (prewarm || newer < capacity) {
            rows |= 1 << i;
            newer += 1;
        }
    }
    rows
}

pub fn gather_more(
    active: usize,
    ready: usize,
    slots: usize,
    preparing: usize,
    elapsed_us: u128,
) -> bool {
    active == 0 && ready > 0 && ready < slots && preparing > 0 && elapsed_us < 1500
}

pub fn active_budget(
    available: usize,
    fixed: Option<usize>,
    pending: usize,
    shortest: usize,
) -> usize {
    let rows = match pending {
        0 => return 0,
        1 if shortest <= 128 => shortest.max(1),
        1 => 48,
        _ if shortest > 512 => 48,
        8.. => 768,
        _ => 256,
    };
    fixed.unwrap_or(rows).min(available)
}

pub fn hopper_window(available: usize, verifying: usize) -> usize {
    available.min(1024usize.saturating_sub(verifying))
}

pub fn hopper_budget(available: usize, start: usize, prompt: usize) -> usize {
    let limit = if prompt > 2048 {
        128.min(prompt.saturating_sub(start))
    } else {
        1024
    };
    available.min(limit)
}

pub fn next_piece(
    start: usize,
    end: usize,
    budget: usize,
    cut: Option<usize>,
    packed: usize,
) -> Option<usize> {
    let next = prefill_end(start, end, budget, cut);
    (packed == 0
        || ((next == end || Some(next) == cut) && packed.saturating_add(next - start) <= 1024))
        .then_some(next)
}

pub fn prefill_end(start: usize, end: usize, chunk: usize, cut: Option<usize>) -> usize {
    end.min(start + chunk)
        .min(cut.filter(|&x| x > start).unwrap_or(end))
}

#[derive(Clone, Copy)]
pub struct Proposal<'a> {
    pub token: i32,
    pub ids: &'a [i32],
    pub probs: &'a [f32],
}

pub fn decide(
    dist: &TokenDistribution,
    q: Proposal<'_>,
    accept: f32,
    residual: f32,
) -> Result<(i32, bool)> {
    ensure!(
        q.ids.len() == q.probs.len()
            && q.probs.iter().all(|&x| (0.0..=1.0).contains(&x))
            && (q.probs.iter().sum::<f32>() - 1.0).abs() < 1.0e-4,
        "invalid draft distribution"
    );
    let prob = |id| {
        q.ids
            .iter()
            .position(|&x| x == id)
            .map_or(0.0, |n| q.probs[n])
    };
    let draft = prob(q.token);
    ensure!(
        draft > 0. && !dist.entries.is_empty(),
        "invalid draft token or target distribution"
    );
    if accept * draft < dist.prob(q.token) {
        Ok((q.token, true))
    } else {
        Ok((dist.sample_residual(prob, residual), false))
    }
}

#[derive(Clone, Copy)]
pub struct Lookahead(u8);

impl Default for Lookahead {
    fn default() -> Self {
        Self(0x24)
    }
}

impl Lookahead {
    pub fn observe(&mut self, depth: usize, admitted: usize) {
        if depth >= 3 {
            self.0 = (self.0 << 1) | u8::from(admitted >= 3);
        }
    }
}

pub fn depth_cap(fixed: Option<usize>, stochastic: bool, recent: &[Lookahead]) -> usize {
    if let Some(cap) = fixed {
        return cap;
    }
    if stochastic {
        return 7;
    }
    let hits: usize = recent.iter().map(|h| h.0.count_ones() as usize).sum();
    let threshold = if recent.len() == 1 {
        2
    } else {
        4 * recent.len()
    };
    if hits >= threshold { 7 } else { 3 }
}

pub fn batch_depth(cap: usize, slots: impl IntoIterator<Item = (usize, usize)>) -> usize {
    let mut room = cap;
    let mut required = 0;
    for (remaining, spare) in slots {
        room = room.min(spare);
        required = required.max(remaining.saturating_sub(1));
    }
    required.min(room)
}

pub fn vision_positions(
    tokens: &[i32],
    grids: &[(usize, usize, usize)],
) -> Result<Vec<(i32, i32, i32)>> {
    let mut i = 0;
    let mut count = 0;
    for &(t, h, w) in grids {
        ensure!(
            t == 1
                && (2..=4096).contains(&h)
                && (2..=4096).contains(&w)
                && h % 2 == 0
                && w % 2 == 0
                && h * w <= 4096,
            "invalid image grid"
        );
        while i < tokens.len() && tokens[i] != IMAGE_PAD_ID {
            i += 1
        }
        count += h * w / 4;
        ensure!(count <= 8192, "image buffer exhausted");
        let end = i + h * w / 4;
        ensure!(
            end <= tokens.len() && tokens[i..end].iter().all(|&x| x == IMAGE_PAD_ID),
            "invalid patch token count"
        );
        i = end;
    }
    ensure!(!tokens[i..].contains(&IMAGE_PAD_ID), "excess image tokens");
    let (t, h, w) = compute_mrope_positions(tokens, grids, IMAGE_PAD_ID, 2);
    let mut k = 0;
    Ok((0..tokens.len())
        .map(|i| {
            let id = if tokens[i] == IMAGE_PAD_ID {
                k += 1;
                k - 1
            } else {
                -1
            };
            (t[i], ((h[i] - t[i]) << 16) | (w[i] - t[i]), id)
        })
        .collect())
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Ranked {
    pub ids: [i32; 32],
    pub scores: [f32; 32],
}

impl Ranked {
    pub fn distribution(
        &self,
        sampler: &qwen4_server::qwen4_sampler::TokenSampler,
        params: &qwen4_server::qwen4_sampler::SamplingParams,
    ) -> Result<TokenDistribution> {
        ensure!(self.scores[0].is_finite(), "no finite next token");
        if params.top_k == 1 || params.temperature <= 1e-6 {
            return Ok(TokenDistribution {
                entries: vec![(self.ids[0], 1.)],
            });
        }
        ensure!((1..=32).contains(&params.top_k), "invalid ranked width");
        let rounded = qwen4_server::qwen4_sampler::SamplingParams {
            temperature: 1.0,
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            ..Default::default()
        };
        let mut dist = sampler.build_distribution(&self.scores, &rounded, &[]);
        for (id, _) in &mut dist.entries {
            *id = self.ids[*id as usize];
        }
        Ok(dist)
    }
}
