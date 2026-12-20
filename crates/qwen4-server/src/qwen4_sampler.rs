use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub logit_bias: Vec<(i32, f32)>,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            logit_bias: Vec::new(),
            seed: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TokenDistribution {
    pub entries: Vec<(i32, f32)>,
}

impl TokenDistribution {
    pub fn prob(&self, token_id: i32) -> f32 {
        self.entries
            .iter()
            .find_map(|&(id, p)| (id == token_id).then_some(p))
            .unwrap_or(0.0)
    }

    pub fn sample_with_u(&self, u: f32) -> i32 {
        if self.entries.is_empty() {
            return 0;
        }
        let target = u.clamp(0.0, 1.0 - f32::EPSILON);
        let mut cumsum = 0.0_f32;
        for &(id, p) in &self.entries {
            cumsum += p;
            if target < cumsum {
                return id;
            }
        }
        self.entries.last().map_or(0, |&(id, _)| id)
    }

    pub fn sample_residual<F>(&self, draft_prob: F, u: f32) -> i32
    where
        F: Fn(i32) -> f32,
    {
        if self.entries.is_empty() {
            return 0;
        }
        let mut residual_sum = 0.0_f32;
        let mut residuals = Vec::with_capacity(self.entries.len());
        for &(id, p_target) in &self.entries {
            let r = (p_target - draft_prob(id).max(0.0)).max(0.0);
            if r > 0.0 {
                residual_sum += r;
                residuals.push((id, r));
            }
        }
        if residual_sum <= 0.0 || !residual_sum.is_finite() {
            return self.sample_with_u(u);
        }
        let target = u.clamp(0.0, 1.0 - f32::EPSILON) * residual_sum;
        let mut cumsum = 0.0_f32;
        for &(id, r) in &residuals {
            cumsum += r;
            if target < cumsum {
                return id;
            }
        }
        residuals.last().map_or(0, |&(id, _)| id)
    }
}

#[derive(Debug, Clone)]
pub struct TokenSampler {
    rng_state: u64,
    candidates: Vec<(usize, f32)>,
    token_counts: HashMap<usize, u32>,
    bias_map: HashMap<usize, f32>,
}

impl TokenSampler {
    pub fn new(seed: u64) -> Self {
        let initial = if seed == 0 {
            entropy_seed()
        } else {
            splitmix64(seed)
        };
        let rng_state = if initial == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            initial
        };
        Self {
            rng_state,
            candidates: Vec::new(),
            token_counts: HashMap::new(),
            bias_map: HashMap::new(),
        }
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let bits = self.next_u64() >> 40;
        (bits as f32) * (1.0_f32 / ((1u32 << 24) as f32))
    }

    pub fn sample(
        &mut self,
        logits: &[f32],
        params: &SamplingParams,
        generated_tokens: &[i32],
    ) -> i32 {
        if logits.is_empty() {
            return 0;
        }

        let use_rep = has_repetition_penalty(params.repetition_penalty);
        let use_pres = has_presence_penalty(params.presence_penalty);
        let use_freq = has_frequency_penalty(params.frequency_penalty);

        self.token_counts.clear();
        if (use_rep || use_pres || use_freq) && !generated_tokens.is_empty() {
            collect_token_counts(generated_tokens, logits.len(), &mut self.token_counts);
        }
        self.bias_map.clear();
        collect_logit_biases(&params.logit_bias, logits.len(), &mut self.bias_map);
        let state = PenaltyState::new(params, &self.token_counts, &self.bias_map);

        if is_greedy(params) {
            return greedy_argmax(logits, &state);
        }

        build_filtered_candidates(logits, params, &state, &mut self.candidates);
        let u = self.next_f32();

        let target = u.clamp(0.0, 1.0 - f32::EPSILON);
        let mut cumsum = 0.0_f32;
        for &(idx, p) in &self.candidates {
            cumsum += p;
            if target < cumsum {
                return idx as i32;
            }
        }
        self.candidates.last().map_or(0, |&(idx, _)| idx as i32)
    }

    pub fn build_distribution(
        &self,
        logits: &[f32],
        params: &SamplingParams,
        generated_tokens: &[i32],
    ) -> TokenDistribution {
        if logits.is_empty() {
            return TokenDistribution {
                entries: Vec::new(),
            };
        }

        let use_rep = has_repetition_penalty(params.repetition_penalty);
        let use_pres = has_presence_penalty(params.presence_penalty);
        let use_freq = has_frequency_penalty(params.frequency_penalty);
        let mut counts = HashMap::new();
        if (use_rep || use_pres || use_freq) && !generated_tokens.is_empty() {
            collect_token_counts(generated_tokens, logits.len(), &mut counts);
        }
        let mut bias_map = HashMap::new();
        collect_logit_biases(&params.logit_bias, logits.len(), &mut bias_map);
        let state = PenaltyState::new(params, &counts, &bias_map);

        if is_greedy(params) {
            let best = greedy_argmax(logits, &state);
            return TokenDistribution {
                entries: vec![(best, 1.0)],
            };
        }

        let mut candidates = Vec::new();
        build_filtered_candidates(logits, params, &state, &mut candidates);
        let entries = candidates
            .into_iter()
            .map(|(idx, p)| (idx as i32, p))
            .collect();
        TokenDistribution { entries }
    }

    pub fn token_probability(
        &self,
        logits: &[f32],
        params: &SamplingParams,
        generated_tokens: &[i32],
        token_id: i32,
    ) -> f32 {
        self.build_distribution(logits, params, generated_tokens)
            .prob(token_id)
    }

    pub fn sample_residual<F>(&mut self, target_dist: &TokenDistribution, draft_prob: F) -> i32
    where
        F: Fn(i32) -> f32,
    {
        let u = self.next_f32();
        target_dist.sample_residual(draft_prob, u)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

pub fn penalties_active(params: &SamplingParams, generated_tokens: &[i32]) -> bool {
    let history_penalties = (has_repetition_penalty(params.repetition_penalty)
        || has_presence_penalty(params.presence_penalty)
        || has_frequency_penalty(params.frequency_penalty))
        && !generated_tokens.is_empty();
    history_penalties || has_logit_bias(&params.logit_bias)
}

#[inline]
fn is_greedy(params: &SamplingParams) -> bool {
    params.temperature <= 1e-6 || params.top_k == 1
}

#[inline]
fn has_repetition_penalty(repetition_penalty: f32) -> bool {
    repetition_penalty.is_finite()
        && repetition_penalty > 0.0
        && (repetition_penalty - 1.0).abs() > 1e-6
}

#[inline]
fn has_presence_penalty(presence_penalty: f32) -> bool {
    presence_penalty.is_finite() && presence_penalty.abs() > 1e-6
}

#[inline]
fn has_frequency_penalty(frequency_penalty: f32) -> bool {
    frequency_penalty.is_finite() && frequency_penalty.abs() > 1e-6
}

#[inline]
fn has_logit_bias(logit_bias: &[(i32, f32)]) -> bool {
    logit_bias
        .iter()
        .any(|&(_, b)| b.is_finite() && b.abs() > 1e-6)
}

#[inline]
fn sanitize_logit(v: f32) -> f32 {
    if v.is_nan() { f32::NEG_INFINITY } else { v }
}

struct PenaltyState<'a> {
    counts: &'a HashMap<usize, u32>,
    bias_map: &'a HashMap<usize, f32>,
    use_rep: bool,
    repetition_penalty: f32,
    use_pres: bool,
    presence_penalty: f32,
    use_freq: bool,
    frequency_penalty: f32,
}

impl<'a> PenaltyState<'a> {
    fn new(
        params: &SamplingParams,
        counts: &'a HashMap<usize, u32>,
        bias_map: &'a HashMap<usize, f32>,
    ) -> Self {
        Self {
            counts,
            bias_map,
            use_rep: has_repetition_penalty(params.repetition_penalty),
            repetition_penalty: params.repetition_penalty,
            use_pres: has_presence_penalty(params.presence_penalty),
            presence_penalty: params.presence_penalty,
            use_freq: has_frequency_penalty(params.frequency_penalty),
            frequency_penalty: params.frequency_penalty,
        }
    }

    #[inline]
    fn adjusted_logit(&self, idx: usize, raw: f32) -> f32 {
        let mut v = sanitize_logit(raw);
        if !self.counts.is_empty()
            && let Some(&count) = self.counts.get(&idx)
            && count > 0
        {
            if self.use_rep {
                if v > 0.0 {
                    v /= self.repetition_penalty;
                } else {
                    v *= self.repetition_penalty;
                }
            }
            if self.use_pres {
                v -= self.presence_penalty;
            }
            if self.use_freq {
                v -= self.frequency_penalty * (count as f32);
            }
        }
        if !self.bias_map.is_empty()
            && let Some(&bias) = self.bias_map.get(&idx)
        {
            v += bias;
        }
        v
    }
}

fn collect_token_counts(
    generated_tokens: &[i32],
    vocab_size: usize,
    counts: &mut HashMap<usize, u32>,
) {
    counts.reserve(generated_tokens.len().min(512));
    for &tok in generated_tokens {
        if tok >= 0 {
            let idx = tok as usize;
            if idx < vocab_size {
                *counts.entry(idx).or_insert(0) += 1;
            }
        }
    }
}

fn collect_logit_biases(
    logit_bias: &[(i32, f32)],
    vocab_size: usize,
    bias_map: &mut HashMap<usize, f32>,
) {
    for &(tok, bias) in logit_bias {
        if tok >= 0 && bias.is_finite() && bias.abs() > 1e-6 {
            let idx = tok as usize;
            if idx < vocab_size {
                *bias_map.entry(idx).or_insert(0.0) += bias;
            }
        }
    }
}

fn greedy_argmax(logits: &[f32], state: &PenaltyState<'_>) -> i32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let has_any = !state.counts.is_empty() || !state.bias_map.is_empty();

    for (idx, &raw) in logits.iter().enumerate() {
        let v = if has_any {
            state.adjusted_logit(idx, raw)
        } else {
            sanitize_logit(raw)
        };
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx as i32
}

#[inline]
fn cmp_candidate_desc(a: &(usize, f32), b: &(usize, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

fn build_filtered_candidates(
    logits: &[f32],
    params: &SamplingParams,
    state: &PenaltyState<'_>,
    candidates: &mut Vec<(usize, f32)>,
) {
    let vocab_size = logits.len();
    if params.top_k > 0 && params.top_k <= 256 && params.top_k < vocab_size {
        build_filtered_candidates_top_k(logits, params, state, candidates);
        finalize_candidate_probs(candidates, params);
        return;
    }
    build_filtered_candidates_full_sort(logits, params, state, candidates);
}

fn build_filtered_candidates_top_k(
    logits: &[f32],
    params: &SamplingParams,
    state: &PenaltyState<'_>,
    candidates: &mut Vec<(usize, f32)>,
) {
    let k = params.top_k;
    let inv_temp = 1.0_f32 / params.temperature;
    let has_any = !state.counts.is_empty() || !state.bias_map.is_empty();

    candidates.clear();
    if candidates.capacity() < k {
        candidates.reserve(k - candidates.capacity());
    }
    for (idx, &raw) in logits.iter().enumerate() {
        let penalized = if has_any {
            state.adjusted_logit(idx, raw)
        } else {
            sanitize_logit(raw)
        };
        let cand = (idx, penalized * inv_temp);
        if candidates.len() < k {
            candidates.push(cand);
            if candidates.len() == k {
                candidates.sort_unstable_by(cmp_candidate_desc);
            }
        } else if cmp_candidate_desc(&cand, &candidates[k - 1]) == std::cmp::Ordering::Less {
            let pos = candidates.partition_point(|e| {
                cmp_candidate_desc(e, &cand) == std::cmp::Ordering::Less
            });
            candidates[pos..k].rotate_right(1);
            candidates[pos] = cand;
        }
    }
}

fn build_filtered_candidates_full_sort(
    logits: &[f32],
    params: &SamplingParams,
    state: &PenaltyState<'_>,
    candidates: &mut Vec<(usize, f32)>,
) {
    let vocab_size = logits.len();
    let inv_temp = 1.0_f32 / params.temperature;
    let has_any = !state.counts.is_empty() || !state.bias_map.is_empty();

    candidates.clear();
    candidates.reserve(vocab_size);
    for (idx, &raw) in logits.iter().enumerate() {
        let penalized = if has_any {
            state.adjusted_logit(idx, raw)
        } else {
            sanitize_logit(raw)
        };
        candidates.push((idx, penalized * inv_temp));
    }

    if params.top_k > 0 && params.top_k < vocab_size {
        let k = params.top_k;
        candidates.select_nth_unstable_by(k - 1, cmp_candidate_desc);
        candidates.truncate(k);
    }

    candidates.sort_unstable_by(cmp_candidate_desc);
    finalize_candidate_probs(candidates, params);
}

fn finalize_candidate_probs(candidates: &mut Vec<(usize, f32)>, params: &SamplingParams) {
    let max_logit = candidates[0].1;
    if !max_logit.is_finite() {
        let uniform = 1.0_f32 / (candidates.len() as f32);
        for (_, score) in candidates.iter_mut() {
            *score = uniform;
        }
        return;
    }

    let mut sum_exp = 0.0_f32;
    for (_, score) in candidates.iter_mut() {
        let e = (*score - max_logit).exp();
        *score = e;
        sum_exp += e;
    }
    let inv_sum = if sum_exp > 0.0 && sum_exp.is_finite() {
        1.0_f32 / sum_exp
    } else {
        1.0_f32
    };
    for (_, score) in candidates.iter_mut() {
        *score *= inv_sum;
    }

    if params.min_p > 0.0 && params.min_p.is_finite() {
        let threshold = params.min_p * candidates[0].1;
        let mut keep = 1usize;
        while keep < candidates.len() && candidates[keep].1 >= threshold {
            keep += 1;
        }
        candidates.truncate(keep);
        renormalize(candidates);
    }

    if params.top_p > 0.0 && params.top_p < 1.0 && params.top_p.is_finite() {
        let mut cumsum = 0.0_f32;
        let mut keep = 0usize;
        for &(_, p) in candidates.iter() {
            cumsum += p;
            keep += 1;
            if cumsum >= params.top_p {
                break;
            }
        }
        candidates.truncate(keep.max(1));
        renormalize(candidates);
    }
}

fn renormalize(candidates: &mut [(usize, f32)]) {
    let sum: f32 = candidates.iter().map(|&(_, p)| p).sum();
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0_f32 / sum;
        for (_, p) in candidates.iter_mut() {
            *p *= inv;
        }
    } else if !candidates.is_empty() {
        let uniform = 1.0_f32 / (candidates.len() as f32);
        for (_, p) in candidates.iter_mut() {
            *p = uniform;
        }
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn entropy_seed() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0x517C_C1B7_2722_0A95_u64, |d| d.as_nanos() as u64);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    splitmix64(nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn default_params_match_spec() {
        let p = SamplingParams::default();
        assert_eq!(p.temperature, 1.0);
        assert_eq!(p.top_p, 0.95);
        assert_eq!(p.top_k, 20);
        assert_eq!(p.min_p, 0.0);
        assert_eq!(p.presence_penalty, 0.0);
        assert_eq!(p.repetition_penalty, 1.0);
        assert_eq!(p.seed, 0);
    }

    #[test]
    fn greedy_argmax_via_zero_temperature_and_top_k_one() {
        let logits = [-2.5_f32, 0.1, 4.75, 4.74, f32::NAN, 1.0];
        let mut sampler = TokenSampler::new(123);

        let p_zero_temp = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            ..Default::default()
        };
        assert_eq!(sampler.sample(&logits, &p_zero_temp, &[]), 2);

        let p_top_k_one = SamplingParams {
            temperature: 2.0,
            top_p: 1.0,
            top_k: 1,
            ..Default::default()
        };
        assert_eq!(sampler.sample(&logits, &p_top_k_one, &[]), 2);

        let dist = sampler.build_distribution(&logits, &p_zero_temp, &[]);
        assert_eq!(dist.entries, vec![(2, 1.0)]);
        assert_eq!(dist.prob(2), 1.0);
        assert_eq!(dist.prob(0), 0.0);
    }

    #[test]
    fn temperature_sharpens_and_flattens_distribution() {
        let logits = [2.0_f32, 1.0, 0.0];
        let sampler = TokenSampler::new(7);

        let cold = SamplingParams {
            temperature: 0.25,
            top_p: 1.0,
            top_k: 0,
            ..Default::default()
        };
        let warm = SamplingParams {
            temperature: 2.0,
            top_p: 1.0,
            top_k: 0,
            ..Default::default()
        };

        let p_cold = sampler.token_probability(&logits, &cold, &[], 0);
        let p_warm = sampler.token_probability(&logits, &warm, &[], 0);
        assert!(p_cold > 0.98, "cold temp should concentrate on top token, got {p_cold}");
        assert!(p_warm < 0.60 && p_warm > 0.45, "warm temp should flatten probs, got {p_warm}");
    }

    #[test]
    fn top_k_restricts_support_exactly() {
        let logits = [0.1_f32, 5.0, 0.2, 4.0, 0.3, 3.0, 0.4];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 3,
            ..Default::default()
        };
        let mut sampler = TokenSampler::new(99);
        let dist = sampler.build_distribution(&logits, &params, &[]);
        assert_eq!(dist.entries.len(), 3);
        assert_eq!(dist.entries[0].0, 1);
        assert_eq!(dist.entries[1].0, 3);
        assert_eq!(dist.entries[2].0, 5);
        assert_eq!(dist.prob(0), 0.0);
        assert_eq!(dist.prob(6), 0.0);

        for _ in 0..200 {
            let tok = sampler.sample(&logits, &params, &[]);
            assert!(matches!(tok, 1 | 3 | 5), "sampled token {tok} outside top-3");
        }
    }

    #[test]
    fn top_p_nucleus_cutoff_includes_boundary_token_and_drops_tail() {
        let logits = [0.6_f32.ln(), 0.3_f32.ln(), 0.1_f32.ln()];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.75,
            top_k: 0,
            ..Default::default()
        };
        let mut sampler = TokenSampler::new(42);
        let dist = sampler.build_distribution(&logits, &params, &[]);
        assert_eq!(dist.entries.len(), 2);
        assert_eq!(dist.entries[0].0, 0);
        assert_eq!(dist.entries[1].0, 1);
        assert!((dist.prob(0) - (0.6 / 0.9)).abs() < 1e-5);
        assert!((dist.prob(1) - (0.3 / 0.9)).abs() < 1e-5);
        assert_eq!(dist.prob(2), 0.0);

        for _ in 0..200 {
            let tok = sampler.sample(&logits, &params, &[]);
            assert!(tok == 0 || tok == 1, "unexpected tail token {tok}");
        }
    }

    #[test]
    fn min_p_filters_relative_to_max_probability() {
        let logits = [0.7_f32.ln(), 0.2_f32.ln(), 0.08_f32.ln(), 0.02_f32.ln()];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.2,
            ..Default::default()
        };
        let mut sampler = TokenSampler::new(11);
        let dist = sampler.build_distribution(&logits, &params, &[]);
        assert_eq!(dist.entries.len(), 2);
        assert_eq!(dist.entries[0].0, 0);
        assert_eq!(dist.entries[1].0, 1);
        assert!((dist.prob(0) - (0.7 / 0.9)).abs() < 1e-5);
        assert!((dist.prob(1) - (0.2 / 0.9)).abs() < 1e-5);

        for _ in 0..200 {
            let tok = sampler.sample(&logits, &params, &[]);
            assert!(tok == 0 || tok == 1, "min_p failed to exclude token {tok}");
        }
    }

    #[test]
    fn presence_penalty_applied_once_per_unique_seen_token() {
        let logits = [5.0_f32, 4.0, 1.0];
        let mut sampler = TokenSampler::new(1);
        let params = SamplingParams {
            temperature: 0.0,
            presence_penalty: 2.0,
            ..Default::default()
        };
        assert_eq!(sampler.sample(&logits, &params, &[0, 0, 0]), 1);
        assert_eq!(sampler.sample(&logits, &params, &[0, 0, 0, 1]), 0);
    }

    #[test]
    fn repetition_penalty_handles_positive_and_negative_logits() {
        let mut sampler = TokenSampler::new(1);
        let params = SamplingParams {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..Default::default()
        };

        let pos_logits = [4.0_f32, 3.0];
        assert_eq!(sampler.sample(&pos_logits, &params, &[0, 0]), 1);

        let neg_logits = [-1.0_f32, -1.5];
        assert_eq!(sampler.sample(&neg_logits, &params, &[0]), 1);
    }

    #[test]
    fn deterministic_seed_reproducibility() {
        let logits = [1.2_f32, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5];
        let params = SamplingParams {
            temperature: 0.9,
            top_p: 0.9,
            top_k: 6,
            min_p: 0.05,
            presence_penalty: 0.1,
            repetition_penalty: 1.05,
            seed: 2026_0401,
            ..SamplingParams::default()
        };
        let mut s1 = TokenSampler::new(params.seed);
        let mut s2 = TokenSampler::new(params.seed);
        let mut hist1 = Vec::new();
        let mut hist2 = Vec::new();

        for _ in 0..64 {
            let t1 = s1.sample(&logits, &params, &hist1);
            let t2 = s2.sample(&logits, &params, &hist2);
            assert_eq!(t1, t2);
            hist1.push(t1);
            hist2.push(t2);
        }
        let unique: HashSet<i32> = hist1.into_iter().collect();
        assert!(unique.len() > 1, "expected diverse draws, got {unique:?}");
    }

    #[test]
    fn next_f32_stays_within_unit_half_open_interval() {
        let mut sampler = TokenSampler::new(0);
        for _ in 0..10_000 {
            let u = sampler.next_f32();
            assert!((0.0..1.0).contains(&u), "out-of-range random value {u}");
        }
    }

    #[test]
    fn speculative_residual_sampling_matches_target_minus_draft() {
        let logits = [0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln()];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            ..Default::default()
        };
        let mut sampler = TokenSampler::new(77);
        let target = sampler.build_distribution(&logits, &params, &[]);
        let draft = |id: i32| match id {
            0 => 0.8,
            1 => 0.2,
            _ => 0.0,
        };
        let mut counts = [0usize; 3];
        for _ in 0..600 {
            let tok = sampler.sample_residual(&target, draft);
            counts[tok as usize] += 1;
        }
        assert_eq!(counts[0], 0, "over-drafted token 0 must have zero residual mass");
        assert!(counts[2] > counts[1], "token 2 (0.2 residual) should outweigh token 1 (0.1), got {counts:?}");
    }

    #[test]
    fn tdd_frequency_penalty_and_logit_bias_applied_accurately() {
        let mut sampler = TokenSampler::new(1);
        let logits = [5.0_f32, 4.5, 4.0];
        let freq_params = SamplingParams {
            temperature: 0.0,
            frequency_penalty: 0.5,
            ..Default::default()
        };
        assert!(penalties_active(&freq_params, &[0, 0, 0]));
        assert_eq!(sampler.sample(&logits, &freq_params, &[0, 0, 0]), 1);

        let bias_params = SamplingParams {
            temperature: 0.0,
            logit_bias: vec![(2, 3.0)],
            ..Default::default()
        };
        assert!(penalties_active(&bias_params, &[]));
        assert_eq!(sampler.sample(&logits, &bias_params, &[]), 2);
    }

    #[test]
    fn small_top_k_fast_path_matches_full_vocab_sort_with_ties_and_penalties() {
        let mut logits = vec![-1.0_f32; 2048];
        logits[17] = 5.0;
        logits[900] = 5.0;
        logits[3] = 4.25;
        logits[1024] = 4.25;
        logits[511] = f32::NAN;
        logits[777] = f32::NEG_INFINITY;
        logits[1234] = 7.5;
        logits[42] = 6.0;
        logits[1999] = 5.5;

        let params = SamplingParams {
            temperature: 0.7,
            top_k: 5,
            top_p: 1.0,
            repetition_penalty: 1.2,
            logit_bias: vec![(900, 0.5), (1234, -2.0)],
            ..Default::default()
        };
        let mut counts = std::collections::HashMap::new();
        counts.insert(42usize, 2u32);
        counts.insert(17usize, 1u32);
        let mut bias_map = std::collections::HashMap::new();
        bias_map.insert(900usize, 0.5_f32);
        bias_map.insert(1234usize, -2.0_f32);
        let state = PenaltyState::new(&params, &counts, &bias_map);

        let mut fast = Vec::new();
        build_filtered_candidates(&logits, &params, &state, &mut fast);

        let mut ref_cands = Vec::new();
        build_filtered_candidates_full_sort(&logits, &params, &state, &mut ref_cands);

        assert_eq!(fast.len(), 5);
        assert_eq!(fast.len(), ref_cands.len());
        for (a, b) in fast.iter().zip(ref_cands.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }
    }
}
