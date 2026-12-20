use inkling2_core::{Inkling2Config, VisitSchedule};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CpuRefError {
    #[error("shape mismatch for {name}: expected {expected}, got {actual}")]
    ShapeMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("position mismatch: state holds {state_len} tokens but forward was called at position {pos}")]
    PositionMismatch { state_len: usize, pos: usize },
    #[error("missing weights: {0}")]
    MissingWeights(&'static str),
    #[error("invalid config: {0}")]
    InvalidConfig(&'static str),
}

pub type CpuRefResult<T> = Result<T, CpuRefError>;

fn shape_err(name: &'static str, expected: usize, actual: usize) -> CpuRefError {
    CpuRefError::ShapeMismatch {
        name,
        expected,
        actual,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CpuRefConfig {
    pub hidden: usize,
    pub num_layers: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window: usize,
    pub sconv_kernel: usize,
    pub rms_eps: f32,
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub log_floor: usize,
    pub log_alpha: f32,
    pub gate_rank: usize,
    pub attn_res_block: usize,
    pub attn_res_normalize: bool,
    pub n_experts: usize,
    pub topk: usize,
    pub intermediate: usize,
    pub vocab_unpadded: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub final_softcap: f32,
}

impl CpuRefConfig {
    pub fn full() -> Self {
        let c = Inkling2Config::inkling2_mini();
        Self {
            hidden: c.hidden_size,
            num_layers: c.num_hidden_layers,
            core_start: c.core_start,
            core_end: c.core_end,
            num_passes: c.num_passes,
            num_heads: c.num_attention_heads,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
            d_rel: c.d_rel,
            rel_extent: c.rel_extent,
            sliding_window: c.sliding_window_size,
            sconv_kernel: c.sconv_kernel_size,
            rms_eps: c.rms_norm_eps,
            qk_clip: c.qk_l2_clip_threshold,
            rel_clip: c.rel_l2_clip_threshold,
            log_floor: c.log_scaling_n_floor,
            log_alpha: c.log_scaling_alpha,
            gate_rank: c.gate_rank,
            attn_res_block: c.n_layers_per_attn_res_block,
            attn_res_normalize: c.attn_res_normalize_values,
            n_experts: c.n_routed_experts,
            topk: c.num_experts_per_tok,
            intermediate: c.intermediate_size,
            vocab_unpadded: c.unpadded_vocab_size,
            mlp_gate_softcap: c.mlp_gate_softcap,
            mlp_up_softcap: c.mlp_up_softcap,
            route_scale: c.route_scale,
            final_softcap: c.final_logit_softcapping,
        }
    }

    pub fn small() -> Self {
        Self {
            hidden: 16,
            num_layers: 12,
            core_start: 3,
            core_end: 9,
            num_passes: 3,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            d_rel: 2,
            rel_extent: 16,
            sliding_window: 8,
            sconv_kernel: 4,
            rms_eps: 1e-6,
            qk_clip: 22.627416997969522,
            rel_clip: 8.0,
            log_floor: 8192,
            log_alpha: 0.1,
            gate_rank: 4,
            attn_res_block: 6,
            attn_res_normalize: true,
            n_experts: 8,
            topk: 2,
            intermediate: 8,
            vocab_unpadded: 32,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            final_softcap: 30.0,
        }
    }

    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub fn is_global(&self, physical: usize) -> bool {
        self.attn_res_block > 0 && physical % self.attn_res_block == self.attn_res_block - 1
    }

    pub fn validate(&self) -> CpuRefResult<()> {
        if self.hidden == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.d_rel == 0
            || self.core_start >= self.core_end
            || self.core_end > self.num_layers
            || self.num_passes == 0
            || self.gate_rank == 0
            || self.attn_res_block == 0
            || self.sconv_kernel != 4
            || self.topk == 0
            || self.topk > self.n_experts
            || self.vocab_unpadded == 0
        {
            return Err(CpuRefError::InvalidConfig("dimensions are inconsistent"));
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(CpuRefError::InvalidConfig(
                "num_heads must be a multiple of num_kv_heads",
            ));
        }
        Ok(())
    }

    pub fn visits(&self) -> Vec<VisitInfo> {
        let mut seq: Vec<(usize, usize)> = Vec::new();
        for layer in 0..self.core_start {
            seq.push((layer, 0));
        }
        for pass in 1..=self.num_passes {
            for layer in self.core_start..self.core_end {
                seq.push((layer, pass));
            }
        }
        for layer in self.core_end..self.num_layers {
            seq.push((layer, 0));
        }
        let mut g = 0usize;
        let mut s = 0usize;
        seq.iter()
            .enumerate()
            .map(|(visit_idx, &(physical, pass))| {
                let is_global = self.is_global(physical);
                let in_core = physical >= self.core_start && physical < self.core_end;
                VisitInfo {
                    visit_idx,
                    physical,
                    pass,
                    is_global,
                    global_idx: if is_global {
                        let v = g;
                        g += 1;
                        Some(v)
                    } else {
                        None
                    },
                    swa_idx: if is_global {
                        None
                    } else {
                        let v = s;
                        s += 1;
                        Some(v)
                    },
                    is_boundary: physical % self.attn_res_block == 0,
                    uses_controllers: in_core && pass >= 2,
                    restarts: in_core && pass >= 2 && physical == self.core_start,
                }
            })
            .collect()
    }

    pub fn num_visits(&self) -> usize {
        self.visits().len()
    }

    pub fn num_global_visits(&self) -> usize {
        self.visits().iter().filter(|v| v.is_global).count()
    }

    pub fn num_local_visits(&self) -> usize {
        self.num_visits() - self.num_global_visits()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisitInfo {
    pub visit_idx: usize,
    pub physical: usize,
    pub pass: usize,
    pub is_global: bool,
    pub global_idx: Option<usize>,
    pub swa_idx: Option<usize>,
    pub is_boundary: bool,
    pub uses_controllers: bool,
    pub restarts: bool,
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

pub fn tau(pos: usize, floor: usize, alpha: f32) -> f32 {
    let ratio = ((pos + 1) as f32 / floor.max(1) as f32).max(1.0);
    1.0 + alpha * ratio.ln()
}

pub fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> CpuRefResult<Vec<f32>> {
    if w.len() != rows * cols {
        return Err(shape_err("matvec weight", rows * cols, w.len()));
    }
    if x.len() != cols {
        return Err(shape_err("matvec input", cols, x.len()));
    }
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
    Ok(y)
}

pub fn rmsnorm(x: &[f32], w: Option<&[f32]>, eps: f32) -> CpuRefResult<Vec<f32>> {
    if x.is_empty() {
        return Err(shape_err("rmsnorm input", 1, 0));
    }
    if let Some(w) = w
        && w.len() != x.len()
    {
        return Err(shape_err("rmsnorm weight", x.len(), w.len()));
    }
    let d = x.len();
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = (ss / d as f32 + eps).sqrt().recip();
    Ok(x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let n = v * inv;
            match w {
                Some(w) => n * w[i],
                None => n,
            }
        })
        .collect())
}

pub fn embed_norm(
    embed: &[f32],
    vocab_rows: usize,
    hidden: usize,
    token: usize,
    w: &[f32],
    eps: f32,
) -> CpuRefResult<Vec<f32>> {
    if token >= vocab_rows {
        return Err(shape_err("embed token", vocab_rows, token + 1));
    }
    let row = &embed[token * hidden..(token + 1) * hidden];
    rmsnorm(row, Some(w), eps)
}

fn softmax_weights(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let inv = 1.0 / sum.max(1e-20);
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

fn normalize_state(state: &[f32], normalize: bool, eps: f32) -> CpuRefResult<Vec<f32>> {
    if normalize {
        rmsnorm(state, None, eps)
    } else {
        Ok(state.to_vec())
    }
}

pub fn attn_res_mix(
    saved: &[Vec<f32>],
    x: &[f32],
    query: &[f32],
    norm_w: Option<&[f32]>,
    normalize: bool,
    eps: f32,
) -> CpuRefResult<Vec<f32>> {
    let d = x.len();
    if query.len() != d {
        return Err(shape_err("attn_res query", d, query.len()));
    }
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(saved.len() + 1);
    for s in saved {
        if s.len() != d {
            return Err(shape_err("attn_res saved state", d, s.len()));
        }
        states.push(normalize_state(s, normalize, eps)?);
    }
    states.push(normalize_state(x, normalize, eps)?);
    let scale = 1.0 / (d as f32).sqrt();
    let scores: Vec<f32> = states
        .iter()
        .map(|s| s.iter().zip(query).map(|(a, b)| a * b).sum::<f32>() * scale)
        .collect();
    let w = softmax_weights(&scores);
    let mut mix = vec![0.0f32; d];
    for (wi, s) in w.iter().zip(&states) {
        for i in 0..d {
            mix[i] += wi * s[i];
        }
    }
    match norm_w {
        Some(nw) => rmsnorm(&mix, Some(nw), eps),
        None => Ok(mix),
    }
}

pub fn attn_res_mix3(
    saved: &[Vec<f32>],
    x: &[f32],
    queries: &[f32],
    norms: [Option<&[f32]>; 3],
    normalize: bool,
    eps: f32,
) -> CpuRefResult<[Vec<f32>; 3]> {
    let d = x.len();
    if queries.len() != 3 * d {
        return Err(shape_err("attn_res triple query", 3 * d, queries.len()));
    }
    let mut out = Vec::with_capacity(3);
    for j in 0..3 {
        let q = &queries[j * d..(j + 1) * d];
        out.push(attn_res_mix(saved, x, q, norms[j], normalize, eps)?);
    }
    Ok([out[0].clone(), out[1].clone(), out[2].clone()])
}

pub fn cross_pass_msg_mix(
    bank: [&[f32]; 2],
    queries4: &[f32],
    eps: f32,
) -> CpuRefResult<[Vec<f32>; 4]> {
    let stacked = vec![bank[0].to_vec(), bank[1].to_vec()];
    cross_pass_msg_mix_n(&stacked, queries4, eps)
}

pub fn cross_pass_msg_mix_n(
    stacked: &[Vec<f32>],
    queries4: &[f32],
    eps: f32,
) -> CpuRefResult<[Vec<f32>; 4]> {
    if stacked.is_empty() {
        return Err(shape_err("message stacked states", 1, 0));
    }
    let d = stacked[0].len();
    if queries4.len() != 4 * d {
        return Err(shape_err("cross-pass queries", 4 * d, queries4.len()));
    }
    let states: Vec<Vec<f32>> = stacked
        .iter()
        .map(|s| {
            if s.len() != d {
                Err(shape_err("message stacked state", d, s.len()))
            } else {
                rmsnorm(s, None, eps)
            }
        })
        .collect::<CpuRefResult<Vec<_>>>()?;
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = Vec::with_capacity(4);
    for j in 0..4 {
        let q = &queries4[j * d..(j + 1) * d];
        let scores: Vec<f32> = states
            .iter()
            .map(|s| s.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale)
            .collect();
        let w = softmax_weights(&scores);
        let mut mix = vec![0.0f32; d];
        for (wi, s) in w.iter().zip(&states) {
            for i in 0..d {
                mix[i] += wi * s[i];
            }
        }
        out.push(mix);
    }
    Ok([out[0].clone(), out[1].clone(), out[2].clone(), out[3].clone()])
}

#[derive(Debug, Clone, PartialEq)]
pub struct ControllerWeights {
    pub down: Vec<f32>,
    pub forget: Vec<f32>,
    pub gain: Vec<f32>,
}

pub fn controller_gate(
    d_in: &[f32],
    m_in: &[f32],
    ctrl: &ControllerWeights,
    gate_rank: usize,
    norm_w: Option<&[f32]>,
    eps: f32,
) -> CpuRefResult<Vec<f32>> {
    let hidden = d_in.len();
    if m_in.len() != hidden {
        return Err(shape_err("controller message", hidden, m_in.len()));
    }
    let nd = rmsnorm(d_in, None, eps)?;
    let nm = rmsnorm(m_in, None, eps)?;
    let mut pair = Vec::with_capacity(2 * hidden);
    pair.extend_from_slice(&nd);
    pair.extend_from_slice(&nm);
    let h = matvec(&ctrl.down, gate_rank, 2 * hidden, &pair)?;
    let forget_raw = matvec(&ctrl.forget, hidden, gate_rank, &h)?;
    let gain_raw = matvec(&ctrl.gain, hidden, gate_rank, &h)?;
    let mut out = vec![0.0f32; hidden];
    for i in 0..hidden {
        out[i] = (1.0 - forget_raw[i].tanh()) * d_in[i] + gain_raw[i].tanh() * m_in[i];
    }
    match norm_w {
        Some(nw) => rmsnorm(&out, Some(nw), eps),
        None => Ok(out),
    }
}

pub type SconvHistory = [Vec<f32>; 3];

pub fn zero_history(channels: usize) -> SconvHistory {
    [vec![0.0; channels], vec![0.0; channels], vec![0.0; channels]]
}

pub fn sconv4_static_step(
    x: &[f32],
    w4: &[f32],
    state: &mut SconvHistory,
    partial: Option<&[f32]>,
) -> CpuRefResult<Vec<f32>> {
    let c = x.len();
    if w4.len() != 4 * c {
        return Err(shape_err("static sconv weights", 4 * c, w4.len()));
    }
    if state.iter().any(|s| s.len() != c) {
        return Err(shape_err("static sconv state", c, state[0].len()));
    }
    if let Some(p) = partial
        && p.len() != c
    {
        return Err(shape_err("static sconv partial", c, p.len()));
    }
    let inv_sqrt5 = 1.0 / 5.0f32.sqrt();
    let mut y = vec![0.0f32; c];
    for i in 0..c {
        let conv = w4[i] * state[0][i]
            + w4[c + i] * state[1][i]
            + w4[2 * c + i] * state[2][i]
            + w4[3 * c + i] * x[i];
        let mut v = (conv + x[i]) * inv_sqrt5;
        if let Some(p) = partial {
            v += p[i];
        }
        y[i] = v;
    }
    state[0] = state[1].clone();
    state[1] = state[2].clone();
    state[2] = x.to_vec();
    Ok(y)
}

pub fn sconv4_dynamic_step(
    x: &[f32],
    static_w: &[f32],
    dyn_w: &[f32],
    state: &mut SconvHistory,
    num_kv_heads: usize,
    head_dim: usize,
) -> CpuRefResult<Vec<f32>> {
    let c = x.len();
    if c != num_kv_heads * head_dim {
        return Err(shape_err("dynamic sconv channels", num_kv_heads * head_dim, c));
    }
    if static_w.len() != 4 * c {
        return Err(shape_err("dynamic sconv static weights", 4 * c, static_w.len()));
    }
    if dyn_w.len() != num_kv_heads * 4 {
        return Err(shape_err("dynamic sconv dyn", num_kv_heads * 4, dyn_w.len()));
    }
    let mut y = vec![0.0f32; c];
    for i in 0..c {
        let h = i / head_dim;
        let mut acc = x[i];
        acc += (static_w[i] + dyn_w[h * 4]) * x[i];
        acc += (static_w[c + i] + dyn_w[h * 4 + 1]) * state[2][i];
        acc += (static_w[2 * c + i] + dyn_w[h * 4 + 2]) * state[1][i];
        acc += (static_w[3 * c + i] + dyn_w[h * 4 + 3]) * state[0][i];
        y[i] = acc / 3.0;
    }
    state[0] = state[1].clone();
    state[1] = state[2].clone();
    state[2] = x.to_vec();
    Ok(y)
}

fn l2_clip_inplace(head: &mut [f32], threshold: f64) {
    let n: f32 = head.iter().map(|v| v * v).sum::<f32>().sqrt();
    if (n as f64) > threshold && n > 0.0 {
        let s = (threshold as f32) / n;
        for v in head.iter_mut() {
            *v *= s;
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ClipParams<'a> {
    pub q_scale: &'a [f32],
    pub rel_scale: &'a [f32],
    pub is_global: bool,
    pub pos: usize,
}

pub fn qk_clip_vnorm(
    q: &mut [f32],
    rel: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    params: ClipParams<'_>,
    cfg: &CpuRefConfig,
) -> CpuRefResult<()> {
    let q_scale = params.q_scale;
    let rel_scale = params.rel_scale;
    let is_global = params.is_global;
    let pos = params.pos;
    let (nh, hd, dr) = (cfg.num_heads, cfg.head_dim, cfg.d_rel);
    let nkv = cfg.num_kv_heads;
    if q.len() != nh * hd || k.len() != nkv * hd || v.len() != nkv * hd {
        return Err(shape_err("qk_clip q/k/v length", nh * hd, q.len()));
    }
    if rel.len() != nh * dr {
        return Err(shape_err("qk_clip rel length", nh * dr, rel.len()));
    }
    if q_scale.len() != nh * hd {
        return Err(shape_err("qk_clip q scale", nh * hd, q_scale.len()));
    }
    if rel_scale.len() != nh * dr {
        return Err(shape_err("qk_clip rel scale", nh * dr, rel_scale.len()));
    }
    let t = if is_global {
        tau(pos, cfg.log_floor, cfg.log_alpha)
    } else {
        1.0
    };
    for i in 0..q.len() {
        q[i] *= q_scale[i];
    }
    for h in 0..nh {
        l2_clip_inplace(&mut q[h * hd..(h + 1) * hd], cfg.qk_clip);
        for v in &mut q[h * hd..(h + 1) * hd] {
            *v *= t;
        }
    }
    for i in 0..rel.len() {
        rel[i] *= rel_scale[i];
    }
    for h in 0..nh {
        l2_clip_inplace(&mut rel[h * dr..(h + 1) * dr], cfg.rel_clip);
        for v in &mut rel[h * dr..(h + 1) * dr] {
            *v *= t;
        }
    }
    for h in 0..nkv {
        l2_clip_inplace(&mut k[h * hd..(h + 1) * hd], cfg.qk_clip);
        let head = &v[h * hd..(h + 1) * hd];
        let normed = rmsnorm(head, None, cfg.rms_eps)?;
        v[h * hd..(h + 1) * hd].copy_from_slice(&normed);
    }
    Ok(())
}

pub fn rel_bias_head(rel: &[f32], proj: &[f32], d_rel: usize, extent: usize) -> CpuRefResult<Vec<f32>> {
    if rel.len() != d_rel {
        return Err(shape_err("rel bias input", d_rel, rel.len()));
    }
    if proj.len() != d_rel * extent {
        return Err(shape_err("rel bias proj", d_rel * extent, proj.len()));
    }
    let mut bias = vec![0.0f32; extent];
    for r in 0..d_rel {
        let row = &proj[r * extent..(r + 1) * extent];
        for d in 0..extent {
            bias[d] += rel[r] * row[d];
        }
    }
    Ok(bias)
}

#[derive(Debug, Clone, Copy)]
pub struct AttentionParams<'a> {
    pub bias_by_dist: Option<&'a [f32]>,
    pub sink_logit: Option<f32>,
    pub gate_head: Option<&'a [f32]>,
}

pub fn attention_head(
    q_head: &[f32],
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    positions: &[usize],
    pos: usize,
    params: AttentionParams<'_>,
) -> CpuRefResult<Vec<f32>> {
    let bias_by_dist = params.bias_by_dist;
    let sink_logit = params.sink_logit;
    let gate_head = params.gate_head;
    let hd = q_head.len();
    if keys.len() != values.len() || keys.len() != positions.len() {
        return Err(shape_err("attention history", keys.len(), values.len()));
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let mut scores: Vec<f32> = Vec::with_capacity(keys.len());
    for (idx, k) in keys.iter().enumerate() {
        if k.len() != hd {
            return Err(shape_err("attention key head", hd, k.len()));
        }
        let mut dot: f32 = q_head.iter().zip(k).map(|(a, b)| a * b).sum();
        dot *= scale;
        if let Some(bias) = bias_by_dist {
            let dist = pos.wrapping_sub(positions[idx]);
            if dist < bias.len() {
                let p = positions[idx];
                if p <= pos {
                    dot += bias[dist];
                }
            }
        }
        scores.push(dot);
    }
    let mut all = scores.clone();
    if let Some(s) = sink_logit {
        all.push(s);
    }
    let w = softmax_weights(&all);
    let mut out = vec![0.0f32; hd];
    for (i, v) in values.iter().enumerate() {
        if v.len() != hd {
            return Err(shape_err("attention value head", hd, v.len()));
        }
        for d in 0..hd {
            out[d] += w[i] * v[d];
        }
    }
    if let Some(g) = gate_head {
        if g.len() != hd {
            return Err(shape_err("attention gate head", hd, g.len()));
        }
        for d in 0..hd {
            out[d] *= sigmoid(g[d]);
        }
    }
    Ok(out)
}

pub fn moe_router(
    x: &[f32],
    router_w: &[f32],
    router_b: &[f32],
    n_experts: usize,
    topk: usize,
    route_scale: f32,
) -> CpuRefResult<(Vec<usize>, Vec<f32>)> {
    let hidden = x.len();
    let logits = matvec(router_w, n_experts, hidden, x)?;
    if router_b.len() != n_experts {
        return Err(shape_err("router bias", n_experts, router_b.len()));
    }
    let scores: Vec<f32> = logits.iter().map(|v| sigmoid(*v)).collect();
    let mut order: Vec<usize> = (0..n_experts).collect();
    order.sort_by(|&a, &b| {
        let ba = scores[a] + router_b[a];
        let bb = scores[b] + router_b[b];
        bb.partial_cmp(&ba)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order.truncate(topk);
    let sum: f32 = order.iter().map(|&i| scores[i]).sum();
    let weights: Vec<f32> = order.iter().map(|&i| scores[i] / (sum + 1e-20) * route_scale).collect();
    Ok((order, weights))
}

#[inline]
pub fn moe_swiglu(gate: f32, up: f32, gate_cap: f32, up_cap: f32) -> f32 {
    softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)
}

#[derive(Debug, Clone, Copy)]
pub struct MoeRouterWeights<'a> {
    pub w: &'a [f32],
    pub b: &'a [f32],
}

#[derive(Debug, Clone, Copy)]
pub struct MoeDenseWeights<'a> {
    pub gate: &'a [f32],
    pub up: &'a [f32],
    pub down: &'a [f32],
}

pub fn moe_forward_dense(
    x: &[f32],
    router: MoeRouterWeights<'_>,
    experts: MoeDenseWeights<'_>,
    cfg: &CpuRefConfig,
) -> CpuRefResult<Vec<f32>> {
    let router_w = router.w;
    let router_b = router.b;
    let gate = experts.gate;
    let up = experts.up;
    let down = experts.down;
    let hidden = cfg.hidden;
    let (e_n, inter) = (cfg.n_experts, cfg.intermediate);
    if x.len() != hidden {
        return Err(shape_err("moe input", hidden, x.len()));
    }
    let (ids, weights) = moe_router(x, router_w, router_b, e_n, cfg.topk, cfg.route_scale)?;
    let mut out = vec![0.0f32; hidden];
    for (slot, &expert) in ids.iter().enumerate() {
        let g0 = expert * inter * hidden;
        let gate_e = &gate[g0..g0 + inter * hidden];
        let up_e = &up[g0..g0 + inter * hidden];
        let gv = matvec(gate_e, inter, hidden, x)?;
        let uv = matvec(up_e, inter, hidden, x)?;
        let mut act = vec![0.0f32; inter];
        for i in 0..inter {
            act[i] = moe_swiglu(gv[i], uv[i], cfg.mlp_gate_softcap, cfg.mlp_up_softcap);
        }
        let d0 = expert * hidden * inter;
        let down_e = &down[d0..d0 + hidden * inter];
        let dv = matvec(down_e, hidden, inter, &act)?;
        for i in 0..hidden {
            out[i] += weights[slot] * dv[i];
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
pub struct MoeNvfp4Buffers<'a> {
    pub w13_packed: &'a [u8],
    pub w13_scales: &'a [u8],
    pub w13_globals: &'a [f32],
    pub w2_packed: &'a [u8],
    pub w2_scales: &'a [u8],
    pub w2_globals: &'a [f32],
}

pub fn moe_forward_nvfp4(
    x: &[f32],
    router: MoeRouterWeights<'_>,
    buffers: MoeNvfp4Buffers<'_>,
    cfg: &CpuRefConfig,
) -> CpuRefResult<Vec<f32>> {
    let w13_packed = buffers.w13_packed;
    let w13_scales = buffers.w13_scales;
    let w13_globals = buffers.w13_globals;
    let w2_packed = buffers.w2_packed;
    let w2_scales = buffers.w2_scales;
    let w2_globals = buffers.w2_globals;
    let (e_n, inter, hidden) = (cfg.n_experts, cfg.intermediate, cfg.hidden);
    let fused = inkling2_weights::dequantize_nvfp4_experts(
        w13_packed,
        w13_scales,
        w13_globals,
        e_n,
        2 * inter,
        hidden,
    )
    .map_err(|_e| CpuRefError::ShapeMismatch {
        name: "nvfp4 w13 dequant",
        expected: e_n * 2 * inter * hidden / 2,
        actual: w13_packed.len(),
    })
    .map_err(|_| CpuRefError::InvalidConfig("nvfp4 w13 buffers"))?;
    let down = inkling2_weights::dequantize_nvfp4_experts(
        w2_packed,
        w2_scales,
        w2_globals,
        e_n,
        hidden,
        inter,
    )
    .map_err(|_| CpuRefError::InvalidConfig("nvfp4 w2 buffers"))?;
    let per = inter * hidden;
    let mut gate = vec![0.0f32; e_n * per];
    let mut up = vec![0.0f32; e_n * per];
    deinterleave_gate_up(&fused, e_n, inter, hidden, &mut gate, &mut up);
    moe_forward_dense(x, router, MoeDenseWeights { gate: &gate, up: &up, down: &down }, cfg)
}

#[derive(Debug, Clone, Copy)]
pub struct MoeMxfp8Buffers<'a> {
    pub w13_data: &'a [u8],
    pub w13_scales: &'a [u8],
    pub w2_data: &'a [u8],
    pub w2_scales: &'a [u8],
}

pub fn moe_forward_mxfp8(
    x: &[f32],
    router: MoeRouterWeights<'_>,
    buffers: MoeMxfp8Buffers<'_>,
    cfg: &CpuRefConfig,
) -> CpuRefResult<Vec<f32>> {
    let w13_data = buffers.w13_data;
    let w13_scales = buffers.w13_scales;
    let w2_data = buffers.w2_data;
    let w2_scales = buffers.w2_scales;
    let (e_n, inter, hidden) = (cfg.n_experts, cfg.intermediate, cfg.hidden);
    let fused = inkling2_weights::dequantize_mxfp8_experts(w13_data, w13_scales, e_n, 2 * inter, hidden)
        .map_err(|_| CpuRefError::InvalidConfig("mxfp8 w13 buffers"))?;
    let down = inkling2_weights::dequantize_mxfp8_experts(w2_data, w2_scales, e_n, hidden, inter)
        .map_err(|_| CpuRefError::InvalidConfig("mxfp8 w2 buffers"))?;
    let per = inter * hidden;
    let mut gate = vec![0.0f32; e_n * per];
    let mut up = vec![0.0f32; e_n * per];
    deinterleave_gate_up(&fused, e_n, inter, hidden, &mut gate, &mut up);
    moe_forward_dense(x, router, MoeDenseWeights { gate: &gate, up: &up, down: &down }, cfg)
}

fn deinterleave_gate_up(
    fused: &[f32],
    e_n: usize,
    inter: usize,
    hidden: usize,
    gate: &mut [f32],
    up: &mut [f32],
) {
    let per = inter * hidden;
    for e in 0..e_n {
        let src = e * 2 * per;
        for r in 0..2 * inter {
            let row = &fused[src + r * hidden..src + (r + 1) * hidden];
            let dst = if r % 2 == 0 {
                &mut gate[e * per + (r / 2) * hidden..e * per + (r / 2 + 1) * hidden]
            } else {
                &mut up[e * per + (r / 2) * hidden..e * per + (r / 2 + 1) * hidden]
            };
            dst.copy_from_slice(row);
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerWeights {
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wrel: Vec<f32>,
    pub wgate: Vec<f32>,
    pub wo: Vec<f32>,
    pub sink_w: Vec<f32>,
    pub qk_scale: Vec<f32>,
    pub rel_scale: Vec<f32>,
    pub rel_proj: Vec<f32>,
    pub attn_sconv_w: Vec<f32>,
    pub mlp_sconv_w: Vec<f32>,
    pub k_sconv_w: Option<Vec<f32>>,
    pub v_sconv_w: Option<Vec<f32>>,
    pub k_static_w: Option<Vec<f32>>,
    pub k_weight_proj: Option<Vec<f32>>,
    pub v_static_w: Option<Vec<f32>>,
    pub v_weight_proj: Option<Vec<f32>>,
    pub attn_norm: Option<Vec<f32>>,
    pub mlp_norm: Vec<f32>,
    pub q_input_norm: Option<Vec<f32>>,
    pub k_input_norm: Option<Vec<f32>>,
    pub v_input_norm: Option<Vec<f32>>,
    pub attn_query: Vec<f32>,
    pub attn_query_triple: Option<Vec<f32>>,
    pub mlp_query: Vec<f32>,
    pub router_w: Vec<f32>,
    pub router_b: Vec<f32>,
    pub experts_gate: Vec<f32>,
    pub experts_up: Vec<f32>,
    pub experts_down: Vec<f32>,
    pub controllers: Option<[ControllerWeights; 4]>,
    pub cross_pass_queries4: Option<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CpuWeights {
    pub cfg: CpuRefConfig,
    pub embed: Vec<f32>,
    pub embed_rows: usize,
    pub embed_norm_w: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    pub final_norm_w: Vec<f32>,
    pub output_query: Vec<f32>,
    pub lm_head: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisitState {
    pub k_hist: SconvHistory,
    pub v_hist: SconvHistory,
    pub attn_hist: SconvHistory,
    pub mlp_hist: SconvHistory,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SequenceState {
    pub visits_state: Vec<VisitState>,
    pub global_kv: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    pub swa_kv: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    pub seq_len: usize,
}

impl SequenceState {
    pub fn new(cfg: &CpuRefConfig) -> Self {
        let visits = cfg.visits();
        let zero_visit = |_| VisitState {
            k_hist: zero_history(cfg.kv_dim()),
            v_hist: zero_history(cfg.kv_dim()),
            attn_hist: zero_history(cfg.hidden),
            mlp_hist: zero_history(cfg.hidden),
        };
        let visits_state: Vec<VisitState> = (0..visits.len()).map(zero_visit).collect();
        let n_global = cfg.num_global_visits();
        let n_local = cfg.num_local_visits();
        Self {
            visits_state,
            global_kv: vec![Vec::new(); n_global],
            swa_kv: vec![Vec::new(); n_local],
            seq_len: 0,
        }
    }

    pub fn swa_slot(&self, window: usize, pos: usize) -> usize {
        if window == 0 {
            0
        } else {
            pos % window
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ForwardOutput {
    pub logits: Vec<f32>,
    pub hidden: Vec<f32>,
    pub taps: Vec<Vec<f32>>,
    pub visit_hiddens: Vec<Vec<f32>>,
}

fn need<'a>(v: &'a Option<Vec<f32>>, name: &'static str) -> CpuRefResult<&'a [f32]> {
    v.as_deref()
        .ok_or(CpuRefError::MissingWeights(name))
}

pub fn forward_token(
    weights: &CpuWeights,
    state: &mut SequenceState,
    token: usize,
    pos: usize,
    image_token_id: usize,
    image_emb: Option<&[f32]>,
) -> CpuRefResult<ForwardOutput> {
    let cfg = &weights.cfg;
    cfg.validate()?;
    if pos != state.seq_len {
        return Err(CpuRefError::PositionMismatch {
            state_len: state.seq_len,
            pos,
        });
    }
    if weights.layers.len() != cfg.num_layers {
        return Err(shape_err("layer weights count", cfg.num_layers, weights.layers.len()));
    }
    let hidden = cfg.hidden;
    let mut h: Vec<f32> = if token == image_token_id {
        match image_emb {
            Some(emb) => {
                if emb.len() != hidden {
                    return Err(shape_err("image embedding", hidden, emb.len()));
                }
                emb.to_vec()
            }
            None => {
                if token < weights.embed_rows {
                    embed_norm(
                        &weights.embed,
                        weights.embed_rows,
                        hidden,
                        token,
                        &weights.embed_norm_w,
                        cfg.rms_eps,
                    )?
                } else {
                    vec![0.0; hidden]
                }
            }
        }
    } else {
        embed_norm(
            &weights.embed,
            weights.embed_rows,
            hidden,
            token,
            &weights.embed_norm_w,
            cfg.rms_eps,
        )?
    };
    let visits = cfg.visits();
    let mut block_states: Vec<Vec<f32>> = Vec::new();
    let mut pre_loop_hidden: Option<Vec<f32>> = None;
    let mut pre_loop_block: Vec<Vec<f32>> = Vec::new();
    let mut num_pre_loop_blocks = 0usize;
    let mut msg_stacked: Vec<Vec<f32>> = Vec::new();
    let mut taps: Vec<Vec<f32>> = Vec::new();
    let mut visit_hiddens: Vec<Vec<f32>> = Vec::with_capacity(visits.len());
    let tap_visits: Vec<usize> = if cfg.num_visits() == 48 {
        vec![5, 23, 41]
    } else {
        let n = cfg.num_visits();
        vec![n / 10, n / 2, (n * 5) / 6]
    };

    for visit in &visits {
        let p = visit.physical;
        let lw = &weights.layers[p];
        if visit.visit_idx == cfg.core_start {
            pre_loop_hidden = Some(h.clone());
            pre_loop_block = block_states.clone();
            num_pre_loop_blocks = block_states.len();
        }
        if visit.restarts {
            msg_stacked = block_states
                .iter()
                .skip(num_pre_loop_blocks + 1)
                .cloned()
                .collect();
            msg_stacked.push(h.clone());
            h = pre_loop_hidden
                .clone()
                .ok_or(CpuRefError::MissingWeights("pre-loop hidden"))?;
            block_states = pre_loop_block.clone();
        }
        let ctrls = if visit.uses_controllers {
            Some(
                lw.controllers
                    .as_ref()
                    .ok_or(CpuRefError::MissingWeights("loop controllers"))?,
            )
        } else {
            None
        };
        let msgs: Option<[Vec<f32>; 4]> = if ctrls.is_some() {
            let q4 = lw
                .cross_pass_queries4
                .as_deref()
                .ok_or(CpuRefError::MissingWeights("cross-pass queries"))?;
            Some(cross_pass_msg_mix_n(&msg_stacked, q4, cfg.rms_eps)?)
        } else {
            None
        };
        let block_residual = h.clone();
        let (q_in, k_in, v_in): (Vec<f32>, Vec<f32>, Vec<f32>) = if visit.is_global {
            let (mut dq, mut dk, mut dv) = if p == 0 {
                (h.clone(), h.clone(), h.clone())
            } else {
                let triple = lw
                    .attn_query_triple
                    .as_deref()
                    .ok_or(CpuRefError::MissingWeights("attn query triple"))?;
                let [a, b, c] = attn_res_mix3(
                    &block_states,
                    &h,
                    triple,
                    [None, None, None],
                    cfg.attn_res_normalize,
                    cfg.rms_eps,
                )?;
                (a, b, c)
            };
            if let (Some(m), Some(ctrls)) = (&msgs, ctrls) {
                dq = controller_gate(&dq, &m[0], &ctrls[0], cfg.gate_rank, None, cfg.rms_eps)?;
                dk = controller_gate(&dk, &m[1], &ctrls[1], cfg.gate_rank, None, cfg.rms_eps)?;
                dv = controller_gate(&dv, &m[2], &ctrls[2], cfg.gate_rank, None, cfg.rms_eps)?;
            }
            (
                rmsnorm(&dq, lw.q_input_norm.as_deref(), cfg.rms_eps)?,
                rmsnorm(&dk, lw.k_input_norm.as_deref(), cfg.rms_eps)?,
                rmsnorm(&dv, lw.v_input_norm.as_deref(), cfg.rms_eps)?,
            )
        } else {
            let d = if p == 0 {
                h.clone()
            } else {
                attn_res_mix(
                    &block_states,
                    &h,
                    &lw.attn_query,
                    None,
                    cfg.attn_res_normalize,
                    cfg.rms_eps,
                )?
            };
            let nw = lw.attn_norm.as_deref();
            if let (Some(m), Some(ctrls)) = (&msgs, ctrls) {
                (
                    rmsnorm(
                        &controller_gate(&d, &m[0], &ctrls[0], cfg.gate_rank, None, cfg.rms_eps)?,
                        nw,
                        cfg.rms_eps,
                    )?,
                    rmsnorm(
                        &controller_gate(&d, &m[1], &ctrls[1], cfg.gate_rank, None, cfg.rms_eps)?,
                        nw,
                        cfg.rms_eps,
                    )?,
                    rmsnorm(
                        &controller_gate(&d, &m[2], &ctrls[2], cfg.gate_rank, None, cfg.rms_eps)?,
                        nw,
                        cfg.rms_eps,
                    )?,
                )
            } else {
                let n = rmsnorm(&d, nw, cfg.rms_eps)?;
                (n.clone(), n.clone(), n)
            }
        };
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let mut q_flat = matvec(&lw.wq, q_dim, hidden, &q_in)?;
        let k_raw = matvec(&lw.wk, kv_dim, hidden, &k_in)?;
        let v_raw = matvec(&lw.wv, kv_dim, hidden, &v_in)?;
        let mut rel_flat = matvec(&lw.wrel, cfg.num_heads * cfg.d_rel, hidden, &q_in)?;
        let gate_flat = matvec(&lw.wgate, q_dim, hidden, &q_in)?;
        let sink_logits = matvec(&lw.sink_w, cfg.num_heads, hidden, &q_in)?;
        let vs = &mut state.visits_state[visit.visit_idx];
        let (mut k_conv, mut v_conv) = if visit.is_global {
            let k_static = need(&lw.k_static_w, "k dynamic static_w")?;
            let v_static = need(&lw.v_static_w, "v dynamic static_w")?;
            let kp = need(&lw.k_weight_proj, "k weight_proj")?;
            let vp = need(&lw.v_weight_proj, "v weight_proj")?;
            let dyn_k = matvec(kp, cfg.num_kv_heads * 4, hidden, &k_in)?;
            let dyn_v = matvec(vp, cfg.num_kv_heads * 4, hidden, &v_in)?;
            let kc = sconv4_dynamic_step(
                &k_raw,
                k_static,
                &dyn_k,
                &mut vs.k_hist,
                cfg.num_kv_heads,
                cfg.head_dim,
            )?;
            let vc = sconv4_dynamic_step(
                &v_raw,
                v_static,
                &dyn_v,
                &mut vs.v_hist,
                cfg.num_kv_heads,
                cfg.head_dim,
            )?;
            (kc, vc)
        } else {
            let kw = need(&lw.k_sconv_w, "k static sconv")?;
            let vw = need(&lw.v_sconv_w, "v static sconv")?;
            let kc = sconv4_static_step(&k_raw, kw, &mut vs.k_hist, None)?;
            let vc = sconv4_static_step(&v_raw, vw, &mut vs.v_hist, None)?;
            (kc, vc)
        };
        qk_clip_vnorm(
            &mut q_flat,
            &mut rel_flat,
            &mut k_conv,
            &mut v_conv,
            ClipParams {
                q_scale: &lw.qk_scale,
                rel_scale: &lw.rel_scale,
                is_global: visit.is_global,
                pos,
            },
            cfg,
        )?;
        if visit.is_global {
            state.global_kv[visit.global_idx.unwrap()].push((k_conv.clone(), v_conv.clone()));
        } else {
            state.swa_kv[visit.swa_idx.unwrap()].push((k_conv.clone(), v_conv.clone()));
        }
        let hist: &Vec<(Vec<f32>, Vec<f32>)> = if visit.is_global {
            &state.global_kv[visit.global_idx.unwrap()]
        } else {
            &state.swa_kv[visit.swa_idx.unwrap()]
        };
        let lo = if visit.is_global {
            0usize
        } else {
            pos.saturating_sub(cfg.sliding_window - 1)
        };
        let mut attn_concat = vec![0.0f32; q_dim];
        for head in 0..cfg.num_heads {
            let kv_head = head / (cfg.num_heads / cfg.num_kv_heads);
            let qh = &q_flat[head * cfg.head_dim..(head + 1) * cfg.head_dim];
            let rel_h = &rel_flat[head * cfg.d_rel..(head + 1) * cfg.d_rel];
            let bias = rel_bias_head(rel_h, &lw.rel_proj, cfg.d_rel, cfg.rel_extent)?;
            let mut keys: Vec<Vec<f32>> = Vec::new();
            let mut values: Vec<Vec<f32>> = Vec::new();
            let mut positions: Vec<usize> = Vec::new();
            for (idx, (k_full, v_full)) in hist.iter().enumerate() {
                if idx < lo {
                    continue;
                }
                keys.push(
                    k_full[kv_head * cfg.head_dim..(kv_head + 1) * cfg.head_dim].to_vec(),
                );
                values.push(
                    v_full[kv_head * cfg.head_dim..(kv_head + 1) * cfg.head_dim].to_vec(),
                );
                positions.push(idx);
            }
            let gate_h = &gate_flat[head * cfg.head_dim..(head + 1) * cfg.head_dim];
            let out_h = attention_head(
                qh,
                &keys,
                &values,
                &positions,
                pos,
                AttentionParams {
                    bias_by_dist: Some(&bias),
                    sink_logit: Some(sink_logits[head]),
                    gate_head: Some(gate_h),
                },
            )?;
            attn_concat[head * cfg.head_dim..(head + 1) * cfg.head_dim].copy_from_slice(&out_h);
        }
        let o_out = matvec(&lw.wo, hidden, q_dim, &attn_concat)?;
        let h_conv = {
            let vs2 = &mut state.visits_state[visit.visit_idx];
            sconv4_static_step(&o_out, &lw.attn_sconv_w, &mut vs2.attn_hist, None)?
        };
        let residual: Vec<f32> = if visit.is_boundary {
            block_states.push(block_residual);
            h_conv
        } else {
            h_conv
                .iter()
                .zip(&block_residual)
                .map(|(a, b)| a + b)
                .collect()
        };
        let mut d_mlp = attn_res_mix(
            &block_states,
            &residual,
            &lw.mlp_query,
            None,
            cfg.attn_res_normalize,
            cfg.rms_eps,
        )?;
        if let (Some(m), Some(ctrls)) = (&msgs, ctrls) {
            d_mlp = controller_gate(&d_mlp, &m[3], &ctrls[3], cfg.gate_rank, None, cfg.rms_eps)?;
        }
        let mlp_in = rmsnorm(&d_mlp, Some(&lw.mlp_norm), cfg.rms_eps)?;
        let moe_out = moe_forward_dense(
            &mlp_in,
            MoeRouterWeights {
                w: &lw.router_w,
                b: &lw.router_b,
            },
            MoeDenseWeights {
                gate: &lw.experts_gate,
                up: &lw.experts_up,
                down: &lw.experts_down,
            },
            cfg,
        )?;
        let mlp_conv = {
            let vs3 = &mut state.visits_state[visit.visit_idx];
            sconv4_static_step(&moe_out, &lw.mlp_sconv_w, &mut vs3.mlp_hist, None)?
        };
        h = residual
            .iter()
            .zip(&mlp_conv)
            .map(|(a, b)| a + b)
            .collect();
        visit_hiddens.push(h.clone());
        if tap_visits.contains(&visit.visit_idx) {
            taps.push(h.clone());
        }
    }
    taps.push(h.clone());
    let mixed = attn_res_mix(
        &block_states,
        &h,
        &weights.output_query,
        None,
        cfg.attn_res_normalize,
        cfg.rms_eps,
    )?;
    let normed = rmsnorm(&mixed, Some(&weights.final_norm_w), cfg.rms_eps)?;
    let raw = matvec(&weights.lm_head, cfg.vocab_unpadded, hidden, &normed)?;
    let logits: Vec<f32> = raw.iter().map(|v| softcap(*v, cfg.final_softcap)).collect();
    state.seq_len = pos + 1;
    Ok(ForwardOutput {
        logits,
        hidden: h,
        taps,
        visit_hiddens,
    })
}

pub fn forward_prefill(
    weights: &CpuWeights,
    state: &mut SequenceState,
    tokens: &[usize],
    image_token_id: usize,
    image_embs: &[Option<Vec<f32>>],
) -> CpuRefResult<Vec<Vec<f32>>> {
    let start = state.seq_len;
    let mut out = Vec::with_capacity(tokens.len());
    for (i, &tok) in tokens.iter().enumerate() {
        let emb = image_embs.get(i).and_then(|o| o.as_deref());
        let r = forward_token(weights, state, tok, start + i, image_token_id, emb)?;
        out.push(r.logits);
    }
    Ok(out)
}

pub fn argmax_lowest(logits: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best
}

#[derive(Debug, Clone, Copy)]
pub struct GroupedConv2Params<'a> {
    pub x_prev: Option<&'a [f32]>,
    pub side0: &'a [f32],
    pub side1: &'a [f32],
    pub residual: Option<&'a [f32]>,
    pub norm_w: Option<&'a [f32]>,
    pub group_size: usize,
}

pub fn dflash2_grouped_conv2(
    x: &[f32],
    params: GroupedConv2Params<'_>,
    eps: f32,
) -> CpuRefResult<Vec<f32>> {
    let x_prev = params.x_prev;
    let side0 = params.side0;
    let side1 = params.side1;
    let residual = params.residual;
    let norm_w = params.norm_w;
    let group_size = params.group_size;
    let c = x.len();
    if group_size == 0 || !c.is_multiple_of(group_size) {
        return Err(shape_err("dflash2 conv channels", c, group_size));
    }
    let g = c / group_size;
    if side0.len() != g || side1.len() != g {
        return Err(shape_err("dflash2 conv sides", g, side0.len()));
    }
    let mut y = vec![0.0f32; c];
    for i in 0..c {
        let grp = i / group_size;
        let mut v = side0[grp] * x[i];
        if let Some(prev) = x_prev {
            v += side1[grp] * prev[i];
        }
        if let Some(r) = residual {
            v += r[i];
        }
        y[i] = v;
    }
    rmsnorm(&y, norm_w, eps)
}

#[derive(Debug, Clone, Copy)]
pub struct RopeParams<'a> {
    pub qw: Option<&'a [f32]>,
    pub kw: Option<&'a [f32]>,
    pub theta: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RopeDims {
    pub nq: usize,
    pub nkv: usize,
    pub dim: usize,
}

pub fn rope_qk_norm(
    q: &mut [f32],
    k: &mut [f32],
    params: RopeParams<'_>,
    pos: usize,
    dims: RopeDims,
    eps: f32,
) -> CpuRefResult<()> {
    let RopeDims { nq, nkv, dim } = dims;
    let qw = params.qw;
    let kw = params.kw;
    let theta = params.theta;
    if q.len() != nq * dim || k.len() != nkv * dim {
        return Err(shape_err("rope q/k length", nq * dim, q.len()));
    }
    let rotate = |buf: &mut [f32], heads: usize, w: Option<&[f32]>| -> CpuRefResult<()> {
        let half = dim / 2;
        for h in 0..heads {
            let head = &mut buf[h * dim..(h + 1) * dim];
            let normed = rmsnorm(head, None, eps)?;
            head.copy_from_slice(&normed);
            let orig = head.to_vec();
            for d in 0..dim {
                let pair = if d < half { d } else { d - half };
                let partner = if d < half { d + half } else { d - half };
                let freq = theta.powf(-2.0 * pair as f64 / dim as f64);
                let ang = pos as f64 * freq;
                let (s, cs) = ang.sin_cos();
                let v = orig[d] as f64;
                let vp = orig[partner] as f64;
                let outv = if d < half {
                    v * cs - vp * s
                } else {
                    v * cs + vp * s
                };
                head[d] = outv as f32;
            }
            if let Some(w) = w {
                if w.len() != dim {
                    return Err(shape_err("rope norm weight", dim, w.len()));
                }
                for d in 0..dim {
                    head[d] *= w[d];
                }
            }
        }
        Ok(())
    };
    rotate(q, nq, qw)?;
    rotate(k, nkv, kw)
}

pub fn dflash2_block_attn_head(
    q_head: &[f32],
    k_all: &[Vec<f32>],
    v_all: &[Vec<f32>],
    capacity: usize,
    t: usize,
) -> CpuRefResult<Vec<f32>> {
    let block_start = t & !7usize;
    let lo = block_start.saturating_sub(2048);
    let hi_incl = (block_start + 7).min(capacity.saturating_sub(1));
    let hi_excl = (hi_incl + 1).min(k_all.len());
    let mut keys: Vec<Vec<f32>> = Vec::new();
    let mut values: Vec<Vec<f32>> = Vec::new();
    let mut positions: Vec<usize> = Vec::new();
    for p in lo..hi_excl {
        keys.push(k_all[p].clone());
        values.push(v_all[p].clone());
        positions.push(p);
    }
    attention_head(q_head, &keys, &values, &positions, t, AttentionParams { bias_by_dist: None, sink_logit: None, gate_head: None })
}

pub fn dflash2_selector(
    feat: &[f32],
    pred: &[f32],
    succ: &[f32],
    candidates: usize,
    rank: usize,
    topk: usize,
    cap: f32,
) -> CpuRefResult<(Vec<usize>, Vec<f32>)> {
    if feat.len() != rank {
        return Err(shape_err("selector feat", rank, feat.len()));
    }
    if pred.len() != candidates * rank || succ.len() != candidates * rank {
        return Err(shape_err("selector codebooks", candidates * rank, pred.len()));
    }
    let mut totals = vec![0.0f32; candidates];
    for c in 0..candidates {
        let mut ap = 0.0f32;
        let mut asu = 0.0f32;
        let pr = &pred[c * rank..(c + 1) * rank];
        let sr = &succ[c * rank..(c + 1) * rank];
        for i in 0..rank {
            ap += pr[i] * feat[i];
            asu += sr[i] * feat[i];
        }
        totals[c] = softcap(ap, cap) + softcap(asu, cap);
    }
    let mut order: Vec<usize> = (0..candidates).collect();
    order.sort_by(|&a, &b| {
        totals[b]
            .partial_cmp(&totals[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order.truncate(topk.min(candidates));
    let vals: Vec<f32> = order.iter().map(|&i| totals[i]).collect();
    Ok((order, vals))
}

pub fn dspark_dflare_mix(
    taps: [&[f32]; 4],
    query: &[f32],
    norm_w: Option<&[f32]>,
    eps: f32,
) -> CpuRefResult<Vec<f32>> {
    let c = query.len();
    let mut normed: Vec<Vec<f32>> = Vec::with_capacity(4);
    for t in taps {
        if t.len() != c {
            return Err(shape_err("dflare tap", c, t.len()));
        }
        normed.push(rmsnorm(t, None, eps)?);
    }
    let inv = 1.0 / (c as f32).sqrt();
    let scores: Vec<f32> = normed
        .iter()
        .map(|s| s.iter().zip(query).map(|(a, b)| a * b).sum::<f32>() * inv)
        .collect();
    let w = softmax_weights(&scores);
    let mut mix = vec![0.0f32; c];
    for i in 0..4 {
        for d in 0..c {
            mix[d] += w[i] * normed[i][d];
        }
    }
    rmsnorm(&mix, norm_w, eps)
}

pub fn markov_step(
    x: &[f32],
    h: &mut [f32],
    wg: &[f32],
    wu: &[f32],
    bg: Option<&[f32]>,
    bu: Option<&[f32]>,
) -> CpuRefResult<Vec<f32>> {
    let rank = x.len();
    if h.len() != rank {
        return Err(shape_err("markov state", rank, h.len()));
    }
    let gv = matvec(wg, rank, rank, x)?;
    let uv = matvec(wu, rank, rank, x)?;
    let mut out = vec![0.0f32; rank];
    for i in 0..rank {
        let bgi = bg.map(|b| b[i]).unwrap_or(0.0);
        let bui = bu.map(|b| b[i]).unwrap_or(0.0);
        let g = (gv[i] + bgi).tanh();
        let u = sigmoid(uv[i] + bui);
        out[i] = (1.0 - u) * h[i] + u * g;
    }
    h.copy_from_slice(&out);
    Ok(out)
}

pub fn layernorm(
    x: &[f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    eps: f32,
) -> CpuRefResult<Vec<f32>> {
    let d = x.len();
    if d == 0 {
        return Err(shape_err("layernorm input", 1, 0));
    }
    let mean: f32 = x.iter().sum::<f32>() / d as f32;
    let var: f32 = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
    let inv = (var + eps).sqrt().recip();
    Ok(x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let mut n = (v - mean) * inv;
            if let Some(w) = w {
                n *= w[i];
            }
            if let Some(b) = b {
                n += b[i];
            }
            n
        })
        .collect())
}

#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

pub fn erf(x: f32) -> f32 {
    let ax = x.abs();
    if ax > 4.0 {
        return x.signum();
    }
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_72
                + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    let y = 1.0 - poly * (-ax * ax).exp();
    if x < 0.0 {
        -y
    } else {
        y
    }
}

pub fn gelu_with_bias(x: &[f32], bias: &[f32]) -> CpuRefResult<Vec<f32>> {
    if bias.len() != x.len() {
        return Err(shape_err("gelu bias", x.len(), bias.len()));
    }
    Ok(x.iter().zip(bias).map(|(v, b)| gelu_exact(v + b)).collect())
}

pub fn layerscale_residual(x: &[f32], y: &[f32], gamma: &[f32]) -> CpuRefResult<Vec<f32>> {
    let d = gamma.len();
    if x.len() != y.len() || d == 0 || !x.len().is_multiple_of(d) {
        return Err(shape_err("layerscale length", x.len(), y.len()));
    }
    Ok(x.iter()
        .zip(y)
        .enumerate()
        .map(|(i, (a, b))| a + gamma[i % d] * b)
        .collect())
}

pub fn bilinear_grid(
    grid: &[f32],
    gh: usize,
    gw: usize,
    channels: usize,
    oh: usize,
    ow: usize,
) -> CpuRefResult<Vec<f32>> {
    if grid.len() != gh * gw * channels {
        return Err(shape_err("bilinear grid", gh * gw * channels, grid.len()));
    }
    if gh == 0 || gw == 0 || oh == 0 || ow == 0 {
        return Err(shape_err("bilinear size", 1, gh * gw));
    }
    let sample = |o: usize, o_max: usize, i_max: usize| -> (usize, usize, f32) {
        let center = (o as f32 + 0.5) * (i_max as f32 / o_max as f32) - 0.5;
        let lo = center.floor();
        let frac = center - lo;
        let a = lo.clamp(0.0, (i_max - 1) as f32) as usize;
        let b = ((lo + 1.0).clamp(0.0, (i_max - 1) as f32)) as usize;
        (a, b, if center < 0.0 || center > (i_max - 1) as f32 {
            0.0
        } else {
            frac
        })
    };
    let mut out = vec![0.0f32; oh * ow * channels];
    for oy in 0..oh {
        let (ya, yb, fy) = sample(oy, oh, gh);
        for ox in 0..ow {
            let (xa, xb, fx) = sample(ox, ow, gw);
            let dst = (oy * ow + ox) * channels;
            for c in 0..channels {
                let v00 = grid[(ya * gw + xa) * channels + c];
                let v01 = grid[(ya * gw + xb) * channels + c];
                let v10 = grid[(yb * gw + xa) * channels + c];
                let v11 = grid[(yb * gw + xb) * channels + c];
                let top = v00 + (v01 - v00) * fx;
                let bot = v10 + (v11 - v10) * fx;
                out[dst + c] = top + (bot - top) * fy;
            }
        }
    }
    Ok(out)
}

pub fn axial_rope_row(
    row: &mut [f32],
    pos_y: i32,
    pos_x: i32,
    theta: f64,
) -> CpuRefResult<()> {
    let dim = row.len();
    if !dim.is_multiple_of(2) || dim == 0 {
        return Err(shape_err("axial rope dim", dim, dim));
    }
    let half = dim / 2;
    if !half.is_multiple_of(2) {
        return Err(shape_err("axial rope dim", dim, dim));
    }
    let pairs_per_half = half / 2;
    let orig = row.to_vec();
    for pair in 0..dim / 2 {
        let pos = if pair < pairs_per_half { pos_x } else { pos_y };
        let j = pair % pairs_per_half;
        let freq = theta.powf(-2.0 * j as f64 / half as f64);
        let ang = pos as f64 * freq;
        let (s, cs) = ang.sin_cos();
        let (x1, x2) = (orig[2 * pair] as f64, orig[2 * pair + 1] as f64);
        row[2 * pair] = (x1 * cs - x2 * s) as f32;
        row[2 * pair + 1] = (x2 * cs + x1 * s) as f32;
    }
    Ok(())
}

pub fn merge_2x2(input: &[f32], h: usize, w: usize, c: usize) -> CpuRefResult<Vec<f32>> {
    if input.len() != h * w * c {
        return Err(shape_err("merge input", h * w * c, input.len()));
    }
    if !h.is_multiple_of(2) || !w.is_multiple_of(2) {
        return Err(shape_err("merge size even", h * w, h * w + 1));
    }
    let (ho, wo) = (h / 2, w / 2);
    let mut out = vec![0.0f32; ho * wo * 4 * c];
    for oy in 0..ho {
        for ox in 0..wo {
            for dy in 0..2 {
                for dx in 0..2 {
                    let sy = oy * 2 + dy;
                    let sx = ox * 2 + dx;
                    let src = (sy * w + sx) * c;
                    let dst = ((oy * wo + ox) * 4 + (dy * 2 + dx)) * c;
                    out[dst..dst + c].copy_from_slice(&input[src..src + c]);
                }
            }
        }
    }
    Ok(out)
}

pub fn vit_attention_head(
    q: &[Vec<f32>],
    k: &[Vec<f32>],
    v: &[Vec<f32>],
    t: usize,
) -> CpuRefResult<Vec<f32>> {
    let positions: Vec<usize> = (0..q.len()).collect();
    attention_head(
        &q[t],
        k,
        v,
        &positions,
        t,
        AttentionParams {
            bias_by_dist: None,
            sink_logit: None,
            gate_head: None,
        },
    )
}

fn det_values(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = (s >> 8) as f32 / (1u32 << 24) as f32;
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

impl CpuWeights {
    pub fn zeros(cfg: CpuRefConfig) -> Self {
        let hidden = cfg.hidden;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let layer = |p: usize| {
            let is_global = cfg.is_global(p);
            let in_core = p >= cfg.core_start && p < cfg.core_end;
            let ctrl = |_: usize, _: usize| vec![0.0f32; 0];
            let _ = ctrl;
            let controllers = if in_core {
                let mk_ctrl = || ControllerWeights {
                    down: vec![0.0; cfg.gate_rank * 2 * hidden],
                    forget: vec![0.0; hidden * cfg.gate_rank],
                    gain: vec![0.0; hidden * cfg.gate_rank],
                };
                Some([mk_ctrl(), mk_ctrl(), mk_ctrl(), mk_ctrl()])
            } else {
                None
            };
            LayerWeights {
                wq: vec![0.0; qd * hidden],
                wk: vec![0.0; kvd * hidden],
                wv: vec![0.0; kvd * hidden],
                wrel: vec![0.0; cfg.num_heads * cfg.d_rel * hidden],
                wgate: vec![0.0; qd * hidden],
                wo: vec![0.0; hidden * qd],
                sink_w: vec![0.0; cfg.num_heads * hidden],
                qk_scale: vec![1.0; cfg.num_heads * cfg.head_dim],
                rel_scale: vec![1.0; cfg.num_heads * cfg.d_rel],
                rel_proj: vec![0.0; cfg.d_rel * cfg.rel_extent],
                attn_sconv_w: vec![0.0; 4 * hidden],
                mlp_sconv_w: vec![0.0; 4 * hidden],
                k_sconv_w: if is_global { None } else { Some(vec![0.0; 4 * kvd]) },
                v_sconv_w: if is_global { None } else { Some(vec![0.0; 4 * kvd]) },
                k_static_w: if is_global { Some(vec![0.0; 4 * kvd]) } else { None },
                k_weight_proj: if is_global {
                    Some(vec![0.0; cfg.num_kv_heads * 4 * hidden])
                } else {
                    None
                },
                v_static_w: if is_global { Some(vec![0.0; 4 * kvd]) } else { None },
                v_weight_proj: if is_global {
                    Some(vec![0.0; cfg.num_kv_heads * 4 * hidden])
                } else {
                    None
                },
                attn_norm: if is_global { None } else { Some(vec![1.0; hidden]) },
                mlp_norm: vec![1.0; hidden],
                q_input_norm: if is_global { Some(vec![1.0; hidden]) } else { None },
                k_input_norm: if is_global { Some(vec![1.0; hidden]) } else { None },
                v_input_norm: if is_global { Some(vec![1.0; hidden]) } else { None },
                attn_query: vec![0.0; hidden],
                attn_query_triple: if is_global { Some(vec![0.0; 3 * hidden]) } else { None },
                mlp_query: vec![0.0; hidden],
                router_w: vec![0.0; cfg.n_experts * hidden],
                router_b: vec![0.0; cfg.n_experts],
                experts_gate: vec![0.0; cfg.n_experts * cfg.intermediate * hidden],
                experts_up: vec![0.0; cfg.n_experts * cfg.intermediate * hidden],
                experts_down: vec![0.0; cfg.n_experts * hidden * cfg.intermediate],
                controllers,
                cross_pass_queries4: if in_core { Some(vec![0.0; 4 * hidden]) } else { None },
            }
        };
        Self {
            embed: vec![0.0; cfg.vocab_unpadded * hidden],
            embed_rows: cfg.vocab_unpadded,
            embed_norm_w: vec![1.0; hidden],
            layers: (0..cfg.num_layers).map(layer).collect(),
            final_norm_w: vec![1.0; hidden],
            output_query: vec![0.0; hidden],
            lm_head: vec![0.0; cfg.vocab_unpadded * hidden],
            cfg,
        }
    }

    pub fn synthetic(cfg: CpuRefConfig, seed: u32) -> Self {
        let mut w = Self::zeros(cfg.clone());
        let hidden = cfg.hidden;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let fill = |slot: &mut Vec<f32>, scale: f32, s: u32| {
            let n = slot.len();
            *slot = det_values(n, s, scale);
        };
        fill(&mut w.embed, 0.5, seed ^ 0x1111);
        let mut ls = seed ^ 0x2222;
        for layer in w.layers.iter_mut() {
            ls = ls.wrapping_mul(31).wrapping_add(7);
            fill(&mut layer.wq, 0.3, ls);
            fill(&mut layer.wk, 0.3, ls ^ 1);
            fill(&mut layer.wv, 0.3, ls ^ 2);
            fill(&mut layer.wrel, 0.3, ls ^ 3);
            fill(&mut layer.wgate, 0.3, ls ^ 4);
            fill(&mut layer.wo, 0.2, ls ^ 5);
            fill(&mut layer.sink_w, 0.2, ls ^ 6);
            fill(&mut layer.rel_proj, 0.3, ls ^ 7);
            fill(&mut layer.attn_sconv_w, 0.2, ls ^ 8);
            fill(&mut layer.mlp_sconv_w, 0.2, ls ^ 9);
            if let Some(v) = &mut layer.k_sconv_w {
                fill(v, 0.2, ls ^ 10);
            }
            if let Some(v) = &mut layer.v_sconv_w {
                fill(v, 0.2, ls ^ 11);
            }
            if let Some(v) = &mut layer.k_static_w {
                fill(v, 0.2, ls ^ 12);
            }
            if let Some(v) = &mut layer.v_static_w {
                fill(v, 0.2, ls ^ 13);
            }
            if let Some(v) = &mut layer.k_weight_proj {
                fill(v, 0.1, ls ^ 14);
            }
            if let Some(v) = &mut layer.v_weight_proj {
                fill(v, 0.1, ls ^ 15);
            }
            fill(&mut layer.attn_query, 0.5, ls ^ 16);
            if let Some(v) = &mut layer.attn_query_triple {
                fill(v, 0.5, ls ^ 17);
            }
            fill(&mut layer.mlp_query, 0.5, ls ^ 18);
            fill(&mut layer.router_w, 0.3, ls ^ 19);
            fill(&mut layer.router_b, 0.1, ls ^ 20);
            fill(&mut layer.experts_gate, 0.2, ls ^ 21);
            fill(&mut layer.experts_up, 0.2, ls ^ 22);
            fill(&mut layer.experts_down, 0.2, ls ^ 23);
            for v in layer.qk_scale.iter_mut() {
                *v = 1.0;
            }
            for v in layer.rel_scale.iter_mut() {
                *v = 1.0;
            }
            if let Some(ctrls) = &mut layer.controllers {
                for c in ctrls.iter_mut() {
                    fill(&mut c.down, 0.1, ls ^ 24);
                    fill(&mut c.forget, 0.1, ls ^ 25);
                    fill(&mut c.gain, 0.1, ls ^ 26);
                }
            }
            if let Some(v) = &mut layer.cross_pass_queries4 {
                fill(v, 0.5, ls ^ 27);
            }
        }
        fill(&mut w.lm_head, 0.2, seed ^ 0x3333);
        fill(&mut w.output_query, 0.5, seed ^ 0x4444);
        let _ = (hidden, qd, kvd);
        w.cfg = cfg;
        w
    }

    pub fn from_checkpoint(ckpt: &inkling2_weights::InklingCheckpoint) -> Result<Self, String> {
        use inkling2_weights::TensorSlot;
        let cfg = CpuRefConfig::full();
        let schedule = VisitSchedule::inkling2_mini();
        if schedule.len() != cfg.num_visits() {
            return Err("schedule length disagrees with cpu config".into());
        }
        let mode = ckpt.quant_mode();
        let deq = |slot: TensorSlot| -> Result<Vec<f32>, String> {
            ckpt.dequantize_slot(slot).map_err(|e| e.to_string())
        };
        let embed = deq(TensorSlot::Embed)?;
        let embed_norm_w = deq(TensorSlot::EmbedNorm)?;
        let final_norm_w = deq(TensorSlot::FinalNorm)?;
        let output_query = deq(TensorSlot::OutputQuery)?;
        let lm_head = if mode == inkling2_core::QuantMode::Strict {
            deq(TensorSlot::UnembedBf16)?
        } else {
            deq(TensorSlot::LmHeadNvfp4)?
        };
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for p in 0..cfg.num_layers {
            let is_global = cfg.is_global(p);
            let in_core = p >= cfg.core_start && p < cfg.core_end;
            let w13 = deq(TensorSlot::ExpertsW13 { layer: p })?;
            let w2 = deq(TensorSlot::ExpertsW2 { layer: p })?;
            let per = cfg.intermediate * cfg.hidden;
            let mut gate = vec![0.0f32; cfg.n_experts * per];
            let mut up = vec![0.0f32; cfg.n_experts * per];
            if w13.len() >= cfg.n_experts * 2 * per {
                deinterleave_gate_up(
                    &w13,
                    cfg.n_experts,
                    cfg.intermediate,
                    cfg.hidden,
                    &mut gate,
                    &mut up,
                );
            }
            let sconv_flat = |slot: TensorSlot, channels: usize| -> Result<Vec<f32>, String> {
                let w = deq(slot)?;
                if w.len() != 4 * channels {
                    return Ok(w);
                }
                let mut out = vec![0.0f32; w.len()];
                for i in 0..channels {
                    for j in 0..4 {
                        out[j * channels + i] = w[i * 4 + j];
                    }
                }
                Ok(out)
            };
            let controllers = if in_core {
                let mk = |kind| -> Result<ControllerWeights, String> {
                    Ok(ControllerWeights {
                        down: deq(TensorSlot::Controller {
                            layer: p,
                            kind,
                            part: inkling2_weights::ControllerPart::Down,
                        })?,
                        forget: deq(TensorSlot::Controller {
                            layer: p,
                            kind,
                            part: inkling2_weights::ControllerPart::Forget,
                        })?,
                        gain: deq(TensorSlot::Controller {
                            layer: p,
                            kind,
                            part: inkling2_weights::ControllerPart::Gain,
                        })?,
                    })
                };
                use inkling2_weights::ControllerKind;
                Some([
                    mk(ControllerKind::Attn)?,
                    mk(ControllerKind::K)?,
                    mk(ControllerKind::V)?,
                    mk(ControllerKind::Mlp)?,
                ])
            } else {
                None
            };
            let cross4 = if in_core {
                let a = deq(TensorSlot::CrossPassQueries)?;
                let b = deq(TensorSlot::CrossPassKvQueries)?;
                let i = p - cfg.core_start;
                let row = |t: &[f32], r: usize| -> Vec<f32> {
                    t.get(r * cfg.hidden..(r + 1) * cfg.hidden)
                        .unwrap_or(&[])
                        .to_vec()
                };
                let mut v = vec![0.0f32; 4 * cfg.hidden];
                let fill = |dst: &mut [f32], src: &[f32]| {
                    for (d, s) in dst.iter_mut().zip(src.iter()) {
                        *d = *s;
                    }
                };
                fill(&mut v[0..cfg.hidden], &row(&a, 2 * i));
                fill(&mut v[cfg.hidden..2 * cfg.hidden], &row(&b, 2 * i));
                fill(&mut v[2 * cfg.hidden..3 * cfg.hidden], &row(&b, 2 * i + 1));
                fill(&mut v[3 * cfg.hidden..4 * cfg.hidden], &row(&a, 2 * i + 1));
                Some(v)
            } else {
                None
            };
            layers.push(LayerWeights {
                wq: deq(TensorSlot::QProj { layer: p })?,
                wk: deq(TensorSlot::KProj { layer: p })?,
                wv: deq(TensorSlot::VProj { layer: p })?,
                wrel: deq(TensorSlot::RelProj { layer: p })?,
                wgate: deq(TensorSlot::GateAttn { layer: p })?,
                wo: deq(TensorSlot::OProj { layer: p })?,
                sink_w: deq(TensorSlot::AttnSinkProj { layer: p })?,
                qk_scale: deq(TensorSlot::QkL2Clip { layer: p })?,
                rel_scale: deq(TensorSlot::RelL2Clip { layer: p })?,
                rel_proj: deq(TensorSlot::RelLogitsProj { layer: p })?,
                attn_sconv_w: sconv_flat(TensorSlot::AttnSconv { layer: p }, cfg.hidden)?,
                mlp_sconv_w: sconv_flat(TensorSlot::MlpSconv { layer: p }, cfg.hidden)?,
                k_sconv_w: if is_global {
                    None
                } else {
                    Some(sconv_flat(TensorSlot::KSconv { layer: p }, cfg.kv_dim())?)
                },
                v_sconv_w: if is_global {
                    None
                } else {
                    Some(sconv_flat(TensorSlot::VSconv { layer: p }, cfg.kv_dim())?)
                },
                k_static_w: if is_global {
                    Some(deq(TensorSlot::KSconvStaticW { layer: p })?)
                } else {
                    None
                },
                k_weight_proj: if is_global {
                    Some(deq(TensorSlot::KSconvWeightProj { layer: p })?)
                } else {
                    None
                },
                v_static_w: if is_global {
                    Some(deq(TensorSlot::VSconvStaticW { layer: p })?)
                } else {
                    None
                },
                v_weight_proj: if is_global {
                    Some(deq(TensorSlot::VSconvWeightProj { layer: p })?)
                } else {
                    None
                },
                attn_norm: if is_global {
                    None
                } else {
                    Some(deq(TensorSlot::AttnNorm { layer: p })?)
                },
                mlp_norm: deq(TensorSlot::MlpNorm { layer: p })?,
                q_input_norm: if is_global {
                    Some(deq(TensorSlot::QInputNorm { layer: p })?)
                } else {
                    None
                },
                k_input_norm: if is_global {
                    Some(deq(TensorSlot::KInputNorm { layer: p })?)
                } else {
                    None
                },
                v_input_norm: if is_global {
                    Some(deq(TensorSlot::VInputNorm { layer: p })?)
                } else {
                    None
                },
                attn_query: {
                    let idx = if p == 0 { 0 } else { (p - 1).min(22) };
                    let q = deq(TensorSlot::AttnQuery { index: idx })?;
                    if q.len() == cfg.hidden {
                        q
                    } else {
                        q.get(..cfg.hidden).unwrap_or(&[]).to_vec()
                    }
                },
                attn_query_triple: if is_global {
                    let idx = [5usize, 11, 17, 23]
                        .iter()
                        .position(|&g| g == p)
                        .map(|i| [4usize, 10, 16, 22][i])
                        .unwrap_or(p.min(22));
                    let q = deq(TensorSlot::AttnQuery { index: idx })?;
                    if q.len() == 3 * cfg.hidden {
                        Some(q)
                    } else {
                        let mut t = vec![0.0f32; 3 * cfg.hidden];
                        let n = q.len().min(cfg.hidden);
                        if n > 0 {
                            t[..n].copy_from_slice(&q[..n]);
                            t[cfg.hidden..cfg.hidden + n].copy_from_slice(&q[..n]);
                            t[2 * cfg.hidden..2 * cfg.hidden + n].copy_from_slice(&q[..n]);
                        }
                        Some(t)
                    }
                } else {
                    None
                },
                mlp_query: deq(TensorSlot::MlpQuery { index: p })?,
                router_w: deq(TensorSlot::RouterWeight { layer: p })?,
                router_b: deq(TensorSlot::RouterBias { layer: p })?,
                experts_gate: gate,
                experts_up: up,
                experts_down: w2,
                controllers,
                cross_pass_queries4: cross4,
            });
        }
        let embed_rows = if embed.len() / cfg.hidden.max(1) == 0 {
            cfg.vocab_unpadded
        } else {
            embed.len() / cfg.hidden
        };
        Ok(Self {
            cfg,
            embed,
            embed_rows,
            embed_norm_w,
            layers,
            final_norm_w,
            output_query,
            lm_head,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Dflash2Dims {
    pub hidden: usize,
    pub nq: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub group_size: usize,
}

impl Dflash2Dims {
    pub fn full() -> Self {
        let c = inkling2_core::Inkling2DFlash2Config::inkling2_dflash2();
        Self {
            hidden: c.hidden_size,
            nq: c.num_attention_heads,
            nkv: c.num_key_value_heads,
            head_dim: c.head_dim,
            intermediate: c.intermediate_size,
            group_size: c.conv_group_size,
        }
    }

    pub fn small() -> Self {
        Self {
            hidden: 8,
            nq: 2,
            nkv: 1,
            head_dim: 4,
            intermediate: 16,
            group_size: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Dflash2LayerWeights {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub attn_conv_base: Vec<f32>,
    pub attn_conv_proj: Vec<f32>,
    pub mlp_conv_base: Vec<f32>,
    pub mlp_conv_proj: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Dflash2Weights {
    pub fc: Vec<f32>,
    pub hidden_norm: Vec<f32>,
    pub norm: Vec<f32>,
    pub layers: Vec<Dflash2LayerWeights>,
}

pub fn dflash2_fuse_taps(
    taps: [&[f32]; 4],
    weights: &Dflash2Weights,
    hidden: usize,
    eps: f32,
) -> CpuRefResult<Vec<f32>> {
    let mut cat = Vec::with_capacity(4 * hidden);
    for tap in taps {
        if tap.len() != hidden {
            return Err(shape_err("dflash2 tap", hidden, tap.len()));
        }
        cat.extend_from_slice(tap);
    }
    let fused = matvec(&weights.fc, hidden, 4 * hidden, &cat)?;
    rmsnorm(&fused, Some(&weights.hidden_norm), eps)
}

fn grouped_sides(
    base: &[f32],
    proj: &[f32],
    groups: usize,
    xn: &[f32],
    hidden: usize,
) -> CpuRefResult<(Vec<f32>, Vec<f32>)> {
    if base.len() != 2 * groups {
        return Err(shape_err("grouped conv base", 2 * groups, base.len()));
    }
    let dynv = matvec(proj, 2 * groups, hidden, xn)?;
    let mut s0 = vec![0.0f32; groups];
    let mut s1 = vec![0.0f32; groups];
    for g in 0..groups {
        s0[g] = base[g] + dynv[g];
        s1[g] = base[groups + g] + dynv[groups + g];
    }
    Ok((s0, s1))
}

pub fn dflash2_forward(
    x: &[Vec<f32>],
    weights: &Dflash2Weights,
    dims: &Dflash2Dims,
    pos_offset: usize,
    eps: f32,
) -> CpuRefResult<Vec<Vec<f32>>> {
    let (h, groups) = (dims.hidden, dims.hidden / dims.group_size.max(1));
    let q_dim = dims.nq * dims.head_dim;
    let kv_dim = dims.nkv * dims.head_dim;
    let mut cur: Vec<Vec<f32>> = x.to_vec();
    for layer in &weights.layers {
        let xn: Vec<Vec<f32>> = cur
            .iter()
            .map(|r| rmsnorm(r, Some(&layer.input_norm), eps))
            .collect::<CpuRefResult<Vec<_>>>()?;
        let mut conv_out: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        for (ti, row) in xn.iter().enumerate() {
            let (s0, s1) = grouped_sides(&layer.attn_conv_base, &layer.attn_conv_proj, groups, row, h)?;
            let prev = if ti == 0 { None } else { Some(xn[ti - 1].as_slice()) };
            conv_out.push(dflash2_grouped_conv2(
                row,
                GroupedConv2Params {
                    x_prev: prev,
                    side0: &s0,
                    side1: &s1,
                    residual: Some(&cur[ti]),
                    norm_w: None,
                    group_size: dims.group_size,
                },
                eps,
            )?);
        }
        let mut qs: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        let mut ks: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        let mut vs: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        for (ti, row) in conv_out.iter().enumerate() {
            let mut q = matvec(&layer.wq, q_dim, h, row)?;
            let mut k = matvec(&layer.wk, kv_dim, h, row)?;
            let v = matvec(&layer.wv, kv_dim, h, row)?;
            rope_qk_norm(
                &mut q,
                &mut k,
                RopeParams {
                    qw: Some(&layer.q_norm),
                    kw: Some(&layer.k_norm),
                    theta: 10_000.0,
                },
                pos_offset + ti,
                RopeDims {
                    nq: dims.nq,
                    nkv: dims.nkv,
                    dim: dims.head_dim,
                },
                eps,
            )?;
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        let mut attn_rows: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        for (ti, q_row) in qs.iter().enumerate() {
            let mut concat = vec![0.0f32; q_dim];
            for head in 0..dims.nq {
                let kvh = head * dims.nkv / dims.nq.max(1);
                let qh = &q_row[head * dims.head_dim..(head + 1) * dims.head_dim];
                let k_all: Vec<Vec<f32>> = ks
                    .iter()
                    .map(|r| r[kvh * dims.head_dim..(kvh + 1) * dims.head_dim].to_vec())
                    .collect();
                let v_all: Vec<Vec<f32>> = vs
                    .iter()
                    .map(|r| r[kvh * dims.head_dim..(kvh + 1) * dims.head_dim].to_vec())
                    .collect();
                let out_h = dflash2_block_attn_head(qh, &k_all, &v_all, cur.len(), ti)?;
                concat[head * dims.head_dim..(head + 1) * dims.head_dim].copy_from_slice(&out_h);
            }
            attn_rows.push(matvec(&layer.wo, h, q_dim, &concat)?);
        }
        let mut hidden_rows: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        for ti in 0..cur.len() {
            hidden_rows.push(
                conv_out[ti]
                    .iter()
                    .zip(&attn_rows[ti])
                    .map(|(a, b)| a + b)
                    .collect(),
            );
        }
        let post: Vec<Vec<f32>> = hidden_rows
            .iter()
            .map(|r| rmsnorm(r, Some(&layer.post_norm), eps))
            .collect::<CpuRefResult<Vec<_>>>()?;
        let mut mlp_rows: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        for row in &post {
            let gv = matvec(&layer.gate, dims.intermediate, h, row)?;
            let uv = matvec(&layer.up, dims.intermediate, h, row)?;
            let mut act = vec![0.0f32; dims.intermediate];
            for i in 0..dims.intermediate {
                act[i] = gv[i] * sigmoid(gv[i]) * uv[i];
            }
            mlp_rows.push(matvec(&layer.down, h, dims.intermediate, &act)?);
        }
        let mut next: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        for (ti, row) in post.iter().enumerate() {
            let (s0, s1) = grouped_sides(&layer.mlp_conv_base, &layer.mlp_conv_proj, groups, row, h)?;
            let prev = if ti == 0 { None } else { Some(post[ti - 1].as_slice()) };
            next.push(dflash2_grouped_conv2(
                &mlp_rows[ti],
                GroupedConv2Params {
                    x_prev: prev,
                    side0: &s0,
                    side1: &s1,
                    residual: Some(&hidden_rows[ti]),
                    norm_w: None,
                    group_size: dims.group_size,
                },
                eps,
            )?);
        }
        cur = next;
    }
    cur.iter()
        .map(|r| rmsnorm(r, Some(&weights.norm), eps))
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct DsparkDims {
    pub hidden: usize,
    pub nq: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub sliding_window: usize,
    pub local_layers: Vec<usize>,
}

impl DsparkDims {
    pub fn full() -> Self {
        let c = inkling2_core::Inkling2DSparkConfig::inkling2_dspark();
        Self {
            hidden: c.hidden_size,
            nq: c.num_attention_heads,
            nkv: c.num_key_value_heads,
            head_dim: c.head_dim,
            intermediate: c.intermediate_size,
            sliding_window: c.sliding_window,
            local_layers: c.local_layer_ids.clone(),
        }
    }

    pub fn small() -> Self {
        Self {
            hidden: 8,
            nq: 2,
            nkv: 1,
            head_dim: 4,
            intermediate: 16,
            sliding_window: 8,
            local_layers: vec![0, 2],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DsparkLayerWeights {
    pub dflare_norm: Vec<f32>,
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DsparkWeights {
    pub norm: Vec<f32>,
    pub layers: Vec<DsparkLayerWeights>,
}

pub fn dspark_forward(
    x: &[Vec<f32>],
    taps: &[Vec<Vec<f32>>],
    weights: &DsparkWeights,
    dims: &DsparkDims,
    eps: f32,
) -> CpuRefResult<Vec<Vec<f32>>> {
    let (h, q_dim, kv_dim) = (dims.hidden, dims.nq * dims.head_dim, dims.nkv * dims.head_dim);
    if taps.len() != 4 {
        return Err(shape_err("dspark taps", 4, taps.len()));
    }
    let mut cur: Vec<Vec<f32>> = x.to_vec();
    for (li, layer) in weights.layers.iter().enumerate() {
        let is_local = dims.local_layers.contains(&li);
        let mut mixed_rows: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        for ti in 0..cur.len() {
            let tap_refs: [&[f32]; 4] = [
                &taps[0][ti],
                &taps[1][ti],
                &taps[2][ti],
                &taps[3][ti],
            ];
            mixed_rows.push(dspark_dflare_mix(
                tap_refs,
                &cur[ti],
                Some(&layer.dflare_norm),
                eps,
            )?);
        }
        let xn: Vec<Vec<f32>> = mixed_rows
            .iter()
            .map(|r| rmsnorm(r, Some(&layer.input_norm), eps))
            .collect::<CpuRefResult<Vec<_>>>()?;
        let mut qs: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        let mut ks: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        let mut vs: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        for (ti, row) in xn.iter().enumerate() {
            let mut q = matvec(&layer.wq, q_dim, h, row)?;
            let mut k = matvec(&layer.wk, kv_dim, h, row)?;
            let v = matvec(&layer.wv, kv_dim, h, row)?;
            rope_qk_norm(
                &mut q,
                &mut k,
                RopeParams {
                    qw: Some(&layer.q_norm),
                    kw: Some(&layer.k_norm),
                    theta: 1_000_000.0,
                },
                ti,
                RopeDims {
                    nq: dims.nq,
                    nkv: dims.nkv,
                    dim: dims.head_dim,
                },
                eps,
            )?;
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        let lo_for = |ti: usize| {
            if is_local {
                ti.saturating_sub(dims.sliding_window - 1)
            } else {
                0
            }
        };
        let mut hidden_rows: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        for (ti, q_row) in qs.iter().enumerate() {
            let mut concat = vec![0.0f32; q_dim];
            for head in 0..dims.nq {
                let kvh = head * dims.nkv / dims.nq.max(1);
                let qh = &q_row[head * dims.head_dim..(head + 1) * dims.head_dim];
                let lo = lo_for(ti);
                let keys: Vec<Vec<f32>> = ks[lo..=ti]
                    .iter()
                    .map(|r| r[kvh * dims.head_dim..(kvh + 1) * dims.head_dim].to_vec())
                    .collect();
                let values: Vec<Vec<f32>> = vs[lo..=ti]
                    .iter()
                    .map(|r| r[kvh * dims.head_dim..(kvh + 1) * dims.head_dim].to_vec())
                    .collect();
                let positions: Vec<usize> = (lo..=ti).collect();
                let out_h = attention_head(
                    qh,
                    &keys,
                    &values,
                    &positions,
                    ti,
                    AttentionParams {
                        bias_by_dist: None,
                        sink_logit: None,
                        gate_head: None,
                    },
                )?;
                concat[head * dims.head_dim..(head + 1) * dims.head_dim].copy_from_slice(&out_h);
            }
            let attn_o = matvec(&layer.wo, h, q_dim, &concat)?;
            hidden_rows.push(
                mixed_rows[ti]
                    .iter()
                    .zip(&attn_o)
                    .map(|(a, b)| a + b)
                    .collect(),
            );
        }
        let mut next: Vec<Vec<f32>> = Vec::with_capacity(cur.len());
        for row in &hidden_rows {
            let post = rmsnorm(row, Some(&layer.post_norm), eps)?;
            let gv = matvec(&layer.gate, dims.intermediate, h, &post)?;
            let uv = matvec(&layer.up, dims.intermediate, h, &post)?;
            let mut act = vec![0.0f32; dims.intermediate];
            for i in 0..dims.intermediate {
                act[i] = gv[i] * sigmoid(gv[i]) * uv[i];
            }
            let dv = matvec(&layer.down, h, dims.intermediate, &act)?;
            next.push(row.iter().zip(&dv).map(|(a, b)| a + b).collect());
        }
        cur = next;
    }
    cur.iter()
        .map(|r| rmsnorm(r, Some(&weights.norm), eps))
        .collect()
}

#[derive(Debug, Clone, Copy)]
pub struct MarkovHeadParams<'a> {
    pub wg: &'a [f32],
    pub wu: &'a [f32],
    pub bg: Option<&'a [f32]>,
    pub bu: Option<&'a [f32]>,
    pub hidden_out_w: &'a [f32],
    pub hidden_out_b: Option<&'a [f32]>,
}

pub fn markov_head_forward(
    x256: &[f32],
    h: &mut [f32],
    params: MarkovHeadParams<'_>,
) -> CpuRefResult<Vec<f32>> {
    let stepped = markov_step(x256, h, params.wg, params.wu, params.bg, params.bu)?;
    let rank = x256.len();
    let rows = params.hidden_out_w.len() / rank.max(1);
    let mut out = matvec(params.hidden_out_w, rows, rank, &stepped)?;
    if let Some(b) = params.hidden_out_b {
        if b.len() != rows {
            return Err(shape_err("markov head bias", rows, b.len()));
        }
        for i in 0..rows {
            out[i] += b[i];
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisionDims {
    pub hidden: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub text_hidden: usize,
    pub proj_hidden: usize,
    pub grid_size: usize,
}

impl VisionDims {
    pub fn full() -> Self {
        let c = inkling2_core::Inkling2VisionConfig::inkling2_vision();
        Self {
            hidden: c.hidden_size,
            n_heads: c.num_attention_heads,
            head_dim: c.head_dim,
            intermediate: c.mlp_intermediate_size(),
            text_hidden: c.text_hidden_size,
            proj_hidden: c.projection_hidden_dim,
            grid_size: c.posemb_grid_size,
        }
    }

    pub fn small() -> Self {
        Self {
            hidden: 8,
            n_heads: 2,
            head_dim: 4,
            intermediate: 16,
            text_hidden: 16,
            proj_hidden: 32,
            grid_size: 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisionLayerWeights {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub ls1: Vec<f32>,
    pub wq: Vec<f32>,
    pub qb: Vec<f32>,
    pub wk: Vec<f32>,
    pub kb: Vec<f32>,
    pub wv: Vec<f32>,
    pub vb: Vec<f32>,
    pub wo: Vec<f32>,
    pub ob: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub ls2: Vec<f32>,
    pub fc_w: Vec<f32>,
    pub fc_b: Vec<f32>,
    pub proj_w: Vec<f32>,
    pub proj_b: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisionWeights {
    pub patch_w: Vec<f32>,
    pub pos_grid: Vec<f32>,
    pub class_w: Vec<f32>,
    pub cls_pos_w: Vec<f32>,
    pub ln_pre_w: Vec<f32>,
    pub ln_pre_b: Vec<f32>,
    pub proj_in: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub layers: Vec<VisionLayerWeights>,
}

pub fn vision_forward(
    patches: &[f32],
    patch_dim: usize,
    grid_h: usize,
    grid_w: usize,
    weights: &VisionWeights,
    dims: &VisionDims,
    eps: f32,
) -> CpuRefResult<Vec<f32>> {
    let (hv, heads, hd) = (dims.hidden, dims.n_heads, dims.head_dim);
    let t = grid_h * grid_w;
    if patches.len() != t * patch_dim {
        return Err(shape_err("vision patches", t * patch_dim, patches.len()));
    }
    let pos = bilinear_grid(
        &weights.pos_grid,
        dims.grid_size,
        dims.grid_size,
        hv,
        grid_h,
        grid_w,
    )?;
    if weights.class_w.len() != hv || weights.cls_pos_w.len() != hv {
        return Err(shape_err("vision cls embedding", hv, weights.class_w.len()));
    }
    let mut tokens: Vec<Vec<f32>> = Vec::with_capacity(t + 1);
    tokens.push(
        weights
            .class_w
            .iter()
            .zip(&weights.cls_pos_w)
            .map(|(a, b)| a + b)
            .collect(),
    );
    for ti in 0..t {
        let patch = &patches[ti * patch_dim..(ti + 1) * patch_dim];
        let mut row = matvec(&weights.patch_w, hv, patch_dim, patch)?;
        for c in 0..hv {
            row[c] += pos[ti * hv + c];
        }
        tokens.push(row);
    }
    let mut tokens: Vec<Vec<f32>> = tokens
        .iter()
        .map(|r| layernorm(r, Some(&weights.ln_pre_w), Some(&weights.ln_pre_b), eps))
        .collect::<CpuRefResult<Vec<_>>>()?;
    let s = t + 1;
    for layer in &weights.layers {
        let normed: Vec<Vec<f32>> = tokens
            .iter()
            .map(|r| layernorm(r, Some(&layer.ln1_w), Some(&layer.ln1_b), eps))
            .collect::<CpuRefResult<Vec<_>>>()?;
        let mut qs: Vec<Vec<f32>> = Vec::with_capacity(s);
        let mut ks: Vec<Vec<f32>> = Vec::with_capacity(s);
        let mut vs: Vec<Vec<f32>> = Vec::with_capacity(s);
        for (ti, row) in normed.iter().enumerate() {
            let mut q = matvec(&layer.wq, hv, hv, row)?;
            let mut k = matvec(&layer.wk, hv, hv, row)?;
            let v0 = matvec(&layer.wv, hv, hv, row)?;
            for c in 0..hv {
                q[c] += layer.qb[c];
                k[c] += layer.kb[c];
            }
            let mut v = v0;
            for (c, slot) in v.iter_mut().enumerate() {
                *slot += layer.vb[c];
            }
            let (y, x) = if ti == 0 {
                (0, 0)
            } else {
                let p = ti - 1;
                (
                    (p / grid_w.max(1) + 1) as i32,
                    (p % grid_w.max(1) + 1) as i32,
                )
            };
            for head in 0..heads {
                axial_rope_row(&mut q[head * hd..(head + 1) * hd], y, x, 10_000.0)?;
                axial_rope_row(&mut k[head * hd..(head + 1) * hd], y, x, 10_000.0)?;
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        let mut attn_concat_rows: Vec<Vec<f32>> = Vec::with_capacity(s);
        for ti in 0..s {
            let mut concat = vec![0.0f32; hv];
            for head in 0..heads {
                let qh: Vec<Vec<f32>> = qs
                    .iter()
                    .map(|r| r[head * hd..(head + 1) * hd].to_vec())
                    .collect();
                let kh: Vec<Vec<f32>> = ks
                    .iter()
                    .map(|r| r[head * hd..(head + 1) * hd].to_vec())
                    .collect();
                let vh: Vec<Vec<f32>> = vs
                    .iter()
                    .map(|r| r[head * hd..(head + 1) * hd].to_vec())
                    .collect();
                let out_h = vit_attention_head(&qh, &kh, &vh, ti)?;
                concat[head * hd..(head + 1) * hd].copy_from_slice(&out_h);
            }
            attn_concat_rows.push(concat);
        }
        let mut next_tokens: Vec<Vec<f32>> = Vec::with_capacity(s);
        for ti in 0..s {
            let mut o = matvec(&layer.wo, hv, hv, &attn_concat_rows[ti])?;
            for (c, slot) in o.iter_mut().enumerate() {
                *slot += layer.ob[c];
            }
            next_tokens.push(layerscale_residual(&tokens[ti], &o, &layer.ls1)?);
        }
        let normed2: Vec<Vec<f32>> = next_tokens
            .iter()
            .map(|r| layernorm(r, Some(&layer.ln2_w), Some(&layer.ln2_b), eps))
            .collect::<CpuRefResult<Vec<_>>>()?;
        let mut after: Vec<Vec<f32>> = Vec::with_capacity(s);
        for ti in 0..s {
            let fc_out = matvec(&layer.fc_w, dims.intermediate, hv, &normed2[ti])?;
            if layer.fc_b.len() != dims.intermediate {
                return Err(shape_err("vision fc bias", dims.intermediate, layer.fc_b.len()));
            }
            let act = gelu_with_bias(&fc_out, &layer.fc_b)?;
            let mut down = matvec(&layer.proj_w, hv, dims.intermediate, &act)?;
            for (c, slot) in down.iter_mut().enumerate() {
                *slot += layer.proj_b[c];
            }
            after.push(layerscale_residual(&next_tokens[ti], &down, &layer.ls2)?);
        }
        tokens = after;
    }
    let flat: Vec<f32> = tokens[1..].iter().flatten().copied().collect();
    let merged = merge_2x2(&flat, grid_h, grid_w, hv)?;
    let tiles = (grid_h / 2) * (grid_w / 2);
    let mut out = Vec::with_capacity(tiles * dims.text_hidden);
    for ti in 0..tiles {
        let row = &merged[ti * 4 * hv..(ti + 1) * 4 * hv];
        let pin = matvec(&weights.proj_in, dims.proj_hidden, 4 * hv, row)?;
        let pin: Vec<f32> = pin.iter().map(|v| gelu_exact(*v)).collect();
        let pout = matvec(&weights.proj_out, dims.text_hidden, dims.proj_hidden, &pin)?;
        out.extend_from_slice(&pout);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() < tol
    }

    fn vec_close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| close(*x, *y, tol))
    }

    #[test]
    fn rmsnorm_and_embed_norm_hand_values() {
        let out = rmsnorm(&[3.0, 4.0], None, 0.0).unwrap();
        let inv = 1.0 / 12.5f32.sqrt();
        assert!(close(out[0], 3.0 * inv, 1e-6));
        assert!(close(out[1], 4.0 * inv, 1e-6));
        let w = rmsnorm(&[3.0, 4.0], Some(&[2.0, 0.5]), 0.0).unwrap();
        assert!(close(w[0], 6.0 * inv, 1e-6));
        assert!(close(w[1], 2.0 * inv, 1e-6));
        let embed = vec![1.0f32, 0.0, 0.0, 2.0];
        let e = embed_norm(&embed, 2, 2, 1, &[1.0, 1.0], 0.0).unwrap();
        assert!(close(e[0], 0.0, 1e-6));
        assert!(close(e[1], 2.0 / (4.0f32 / 2.0).sqrt(), 1e-6));
        assert!(embed_norm(&embed, 2, 2, 5, &[1.0, 1.0], 0.0).is_err());
    }

    #[test]
    fn attn_res_single_zero_extremes_and_normalize_flag() {
        let x = vec![3.0f32, 4.0];
        let out = attn_res_mix(&[], &x, &[9.0, -2.0], None, true, 0.0).unwrap();
        let expect = rmsnorm(&x, None, 0.0).unwrap();
        assert!(vec_close(&out, &expect, 1e-6));
        let s = vec![1.0f32, 2.0, 3.0];
        let out2 = attn_res_mix(std::slice::from_ref(&s), &s, &[0.3, -0.7, 1.1], None, true, 1e-6).unwrap();
        let expect2 = rmsnorm(&s, None, 1e-6).unwrap();
        assert!(vec_close(&out2, &expect2, 1e-5));
        let out3 = attn_res_mix(std::slice::from_ref(&s), &s, &[1.0, 1.0, 1.0], None, false, 1e-6).unwrap();
        assert!(vec_close(&out3, &s, 1e-6));
        let out4 =
            attn_res_mix(&[], &x, &[0.0, 0.0], Some(&[2.0, 1.0]), true, 0.0).unwrap();
        let expect4 = rmsnorm(&expect, Some(&[2.0, 1.0]), 0.0).unwrap();
        assert!(vec_close(&out4, &expect4, 1e-6));
    }

    #[test]
    fn attn_res_triple_independence_and_schedule_boundaries() {
        let cfg = CpuRefConfig::full();
        let visits = cfg.visits();
        assert_eq!(visits.len(), 48);
        assert_eq!(cfg.num_global_visits(), 8);
        assert_eq!(cfg.num_local_visits(), 40);
        let globals: Vec<usize> = visits.iter().filter(|v| v.is_global).map(|v| v.visit_idx).collect();
        assert_eq!(globals, vec![5, 11, 17, 23, 29, 35, 41, 47]);
        let bounds: Vec<usize> = visits
            .iter()
            .filter(|v| v.is_boundary)
            .map(|v| v.visit_idx)
            .collect();
        assert_eq!(bounds, vec![0, 6, 12, 18, 24, 30, 36, 42]);
        let restarts: Vec<usize> = visits.iter().filter(|v| v.restarts).map(|v| v.visit_idx).collect();
        assert_eq!(restarts, vec![18, 30]);
        let ctrl: Vec<usize> = visits
            .iter()
            .filter(|v| v.uses_controllers)
            .map(|v| v.visit_idx)
            .collect();
        assert_eq!(ctrl, (18..42).collect::<Vec<_>>());
        let saved = vec![vec![1.0f32, 0.0, 2.0], vec![0.0, 3.0, 1.0]];
        let x = vec![2.0f32, 1.0, 0.0];
        let queries = vec![0.5f32, -1.0, 2.0, 3.0, 0.0, 1.0, -2.0, 0.5, 1.5];
        let [a, b, c] = attn_res_mix3(&saved, &x, &queries, [None, None, None], true, 1e-6).unwrap();
        for (j, got) in [&a, &b, &c].iter().enumerate() {
            let one = attn_res_mix(
                &saved,
                &x,
                &queries[j * 3..(j + 1) * 3],
                None,
                true,
                1e-6,
            )
            .unwrap();
            assert!(vec_close(got, &one, 1e-6), "stream {j}");
        }
        let uni = attn_res_mix(&saved, &x, &[0.0, 0.0, 0.0], None, true, 1e-6).unwrap();
        let s0 = rmsnorm(&saved[0], None, 1e-6).unwrap();
        let s1 = rmsnorm(&saved[1], None, 1e-6).unwrap();
        let s2 = rmsnorm(&x, None, 1e-6).unwrap();
        for i in 0..3 {
            assert!(close(uni[i], (s0[i] + s1[i] + s2[i]) / 3.0, 1e-6));
        }
    }

    #[test]
    fn controller_gate_zero_and_hand_values() {
        let ctrl = ControllerWeights {
            down: vec![0.0; 2 * 6],
            forget: vec![0.0; 3 * 2],
            gain: vec![0.0; 3 * 2],
        };
        let out = controller_gate(&[1.0, 2.0, 3.0], &[9.0, 9.0, 9.0], &ctrl, 2, None, 1e-6).unwrap();
        assert!(vec_close(&out, &[1.0, 2.0, 3.0], 1e-6));
        let out2 = controller_gate(
            &[3.0, 4.0],
            &[0.0, 0.0],
            &ControllerWeights {
                down: vec![0.0; 8],
                forget: vec![0.0; 4],
                gain: vec![0.0; 4],
            },
            2,
            Some(&[1.0, 1.0]),
            1e-6,
        )
        .unwrap();
        let expect = rmsnorm(&[3.0, 4.0], Some(&[1.0, 1.0]), 1e-6).unwrap();
        assert!(vec_close(&out2, &expect, 1e-6));
    }

    #[test]
    fn cross_pass_mix_uniform_when_queries_zero() {
        let bank0 = vec![3.0f32, 4.0];
        let bank1 = vec![0.0f32, 2.0];
        let queries = vec![0.0f32; 8];
        let msgs = cross_pass_msg_mix([&bank0, &bank1], &queries, 0.0).unwrap();
        let s0 = rmsnorm(&bank0, None, 0.0).unwrap();
        let s1 = rmsnorm(&bank1, None, 0.0).unwrap();
        for m in &msgs {
            assert!(close(m[0], (s0[0] + s1[0]) / 2.0, 1e-6));
            assert!(close(m[1], (s0[1] + s1[1]) / 2.0, 1e-6));
        }
    }

    #[test]
    fn static_sconv_history_and_prefill_decode_parity() {
        let mut st = zero_history(1);
        let w = vec![1.0f32, 1.0, 1.0, 1.0];
        let y0 = sconv4_static_step(&[2.0], &w, &mut st, None).unwrap();
        assert!(close(y0[0], 4.0 / 5.0f32.sqrt(), 1e-6));
        let y1 = sconv4_static_step(&[3.0], &w, &mut st, None).unwrap();
        assert!(close(y1[0], 8.0 / 5.0f32.sqrt(), 1e-6));
        let mut st2 = zero_history(1);
        let yr = sconv4_static_step(&[2.0], &w, &mut st2, Some(&[10.0])).unwrap();
        assert!(close(yr[0], 4.0 / 5.0f32.sqrt() + 10.0, 1e-6));
        let mut st3 = zero_history(1);
        for v in [1.0f32, 2.0, 3.0] {
            let _ = sconv4_static_step(&[v], &w, &mut st3, None).unwrap();
        }
        assert_eq!(st3[0], vec![1.0]);
        assert_eq!(st3[1], vec![2.0]);
        assert_eq!(st3[2], vec![3.0]);
    }

    #[test]
    fn dynamic_sconv_hand_values_and_head_broadcast() {
        let mut st: SconvHistory = [vec![2.0, 3.0], vec![4.0, 5.0], vec![6.0, 7.0]];
        let static_w = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0];
        let dyn_w = vec![0.5f32, -0.5, 1.0, 2.0];
        let y = sconv4_dynamic_step(&[1.0, 1.0], &static_w, &dyn_w, &mut st, 1, 2).unwrap();
        assert!(close(y[0], 15.5 / 3.0, 1e-6), "y0={}", y[0]);
        assert!(close(y[1], 7.0, 1e-6), "y1={}", y[1]);
        assert_eq!(st[0], vec![4.0, 5.0]);
        assert_eq!(st[2], vec![1.0, 1.0]);
    }

    #[test]
    fn qk_clip_tau_and_v_norm() {
        assert!(close(tau(0, 8192, 0.1), 1.0, 1e-7));
        assert!(close(tau(8191, 8192, 0.1), 1.0, 1e-7));
        assert!(close(tau(16383, 8192, 0.1), 1.0 + 0.1 * 2.0f32.ln(), 1e-6));
        let cfg = CpuRefConfig::small();
        let mut q = vec![10.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut rel = vec![0.0f32; cfg.num_heads * cfg.d_rel];
        let mut k = vec![0.0f32; cfg.kv_dim()];
        let mut v = vec![0.0f32; cfg.kv_dim()];
        k[0] = 100.0;
        v[0] = 3.0;
        v[1] = 4.0;
        let qs = vec![1.0f32; cfg.num_heads * cfg.head_dim];
        let rs = vec![1.0f32; cfg.num_heads * cfg.d_rel];
        qk_clip_vnorm(&mut q, &mut rel, &mut k, &mut v, ClipParams { q_scale: &qs, rel_scale: &rs, is_global: false, pos: 0 }, &cfg).unwrap();
        assert!(close(q[0], 10.0, 1e-6));
        assert!(close(k[0], 22.627_417, 1e-4));
        assert!(close(v[0], 1.2, 1e-5));
        assert!(close(v[1], 1.6, 1e-5));
        let mut q2 = vec![1.0f32; 16];
        let mut rel2 = vec![1.0f32; 8];
        let mut k2 = vec![0.0f32; 8];
        let mut v2 = vec![0.0f32; 8];
        qk_clip_vnorm(&mut q2, &mut rel2, &mut k2, &mut v2, ClipParams { q_scale: &qs, rel_scale: &rs, is_global: true, pos: 16383 }, &cfg).unwrap();
        let t = 1.0 + 0.1 * 2.0f32.ln();
        assert!(close(q2[0], t, 1e-5));
    }

    #[test]
    fn sink_absorption_and_gate() {
        let q = vec![0.0f32, 0.0];
        let keys = vec![vec![5.0f32, 5.0]];
        let values = vec![vec![2.0f32, 4.0]];
        let positions = vec![0usize];
        let no_sink = attention_head(&q, &keys, &values, &positions, 0, AttentionParams { bias_by_dist: None, sink_logit: None, gate_head: None }).unwrap();
        assert!(vec_close(&no_sink, &[2.0, 4.0], 1e-6));
        let sink0 = attention_head(&q, &keys, &values, &positions, 0, AttentionParams { bias_by_dist: None, sink_logit: Some(0.0), gate_head: None }).unwrap();
        assert!(vec_close(&sink0, &[1.0, 2.0], 1e-6));
        let gated = attention_head(&q, &keys, &values, &positions, 0, AttentionParams { bias_by_dist: None, sink_logit: Some(0.0), gate_head: Some(&[0.0, 0.0]) }).unwrap();
        assert!(vec_close(&gated, &[0.5, 1.0], 1e-6));
        let bias = vec![3.0f32.ln()];
        let with_bias = attention_head(&q, &keys, &values, &positions, 0, AttentionParams { bias_by_dist: Some(&bias), sink_logit: None, gate_head: None }).unwrap();
        assert!(vec_close(&with_bias, &[2.0, 4.0], 1e-6));
    }

    #[test]
    fn moe_router_ties_and_asymmetric_swiglu() {
        let x = vec![1.0f32, 0.0];
        let w = vec![0.0f32; 8 * 2];
        let mut b = vec![0.0f32; 8];
        b[2] = 1.0;
        let (ids, weights) = moe_router(&x, &w, &b, 8, 2, 8.0).unwrap();
        assert_eq!(ids, vec![2, 0]);
        assert!(close(weights[0], 4.0, 1e-6));
        assert!(close(weights[1], 4.0, 1e-6));
        let big = moe_swiglu(100.0, 100.0, 4.0, 25.0);
        assert!(close(big, 4.0 * 1.0 * 25.0, 0.5), "big={big}");
        let zero = moe_swiglu(0.0, 5.0, 4.0, 25.0);
        assert!(close(zero, 0.0, 1e-9));
        assert!(close(moe_swiglu(0.0, 100.0, 4.0, 25.0), 0.0, 1e-9));
    }

    #[test]
    fn moe_forward_zero_and_nvfp4_mxfp8_parity() {
        let cfg = CpuRefConfig::small();
        let x = vec![0.3f32; cfg.hidden];
        let mut w = CpuWeights::synthetic(cfg.clone(), 42);
        for layer in w.layers.iter_mut() {
            layer.experts_gate = vec![0.0; layer.experts_gate.len()];
            layer.experts_up = vec![0.0; layer.experts_up.len()];
            layer.experts_down = vec![0.0; layer.experts_down.len()];
        }
        let l0 = &w.layers[0];
        let out = moe_forward_dense(
            &x,
            MoeRouterWeights { w: &l0.router_w, b: &l0.router_b },
            MoeDenseWeights { gate: &l0.experts_gate, up: &l0.experts_up, down: &l0.experts_down },
            &cfg,
        )
        .unwrap();
        assert!(out.iter().all(|v| v.abs() < 1e-9));
        let cfg_q = {
            let mut c = cfg.clone();
            c.hidden = 32;
            c.intermediate = 32;
            c.head_dim = 8;
            c
        };
        let wq = CpuWeights::synthetic(cfg_q.clone(), 7);
        let l_only = &wq.layers[0];
        let xq = vec![0.3f32; cfg_q.hidden];
        let dense_q = moe_forward_dense(&xq, MoeRouterWeights { w: &l_only.router_w, b: &l_only.router_b }, MoeDenseWeights { gate: &l_only.experts_gate, up: &l_only.experts_up, down: &l_only.experts_down }, &cfg_q).unwrap();
        let (p13q, s13q, g13q, p2q, s2q, g2q, m13d, m13s, m2d, m2s) = {
            let (e_n2, inter2, hidden2) = (cfg_q.n_experts, cfg_q.intermediate, cfg_q.hidden);
            let mut w13_mats2: Vec<Vec<f32>> = Vec::new();
            let mut w2_mats2: Vec<Vec<f32>> = Vec::new();
            for e in 0..e_n2 {
                let mut fused = Vec::with_capacity(2 * inter2 * hidden2);
                fused.extend_from_slice(&l_only.experts_gate[e * inter2 * hidden2..(e + 1) * inter2 * hidden2]);
                fused.extend_from_slice(&l_only.experts_up[e * inter2 * hidden2..(e + 1) * inter2 * hidden2]);
                w13_mats2.push(fused);
                w2_mats2.push(l_only.experts_down[e * hidden2 * inter2..(e + 1) * hidden2 * inter2].to_vec());
            }
            let quant2 = |mats: &[Vec<f32>], rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>, Vec<f32>) {
                let mut packed = Vec::new();
                let mut scales = Vec::new();
                let mut globals = Vec::new();
                for m in mats {
                    let q = inkling2_weights::quantize_f32_to_nvfp4(m, rows, cols).unwrap();
                    packed.extend_from_slice(&q.packed);
                    scales.extend_from_slice(&q.block_scales);
                    globals.push(q.global_scale);
                }
                (packed, scales, globals)
            };
            let (a, b, c) = quant2(&w13_mats2, 2 * inter2, hidden2);
            let (d, e, f) = quant2(&w2_mats2, hidden2, inter2);
            let m13d: Vec<u8> = w13_mats2.iter().flat_map(|m| inkling2_weights::quantize_f32_to_mxfp8(m, 2 * inter2, hidden2).unwrap().0).collect();
            let m13s: Vec<u8> = w13_mats2.iter().flat_map(|m| inkling2_weights::quantize_f32_to_mxfp8(m, 2 * inter2, hidden2).unwrap().1).collect();
            let m2d: Vec<u8> = w2_mats2.iter().flat_map(|m| inkling2_weights::quantize_f32_to_mxfp8(m, hidden2, inter2).unwrap().0).collect();
            let m2s: Vec<u8> = w2_mats2.iter().flat_map(|m| inkling2_weights::quantize_f32_to_mxfp8(m, hidden2, inter2).unwrap().1).collect();
            (a, b, c, d, e, f, m13d, m13s, m2d, m2s)
        };
        let nvq = moe_forward_nvfp4(&xq, MoeRouterWeights { w: &l_only.router_w, b: &l_only.router_b }, MoeNvfp4Buffers { w13_packed: &p13q, w13_scales: &s13q, w13_globals: &g13q, w2_packed: &p2q, w2_scales: &s2q, w2_globals: &g2q }, &cfg_q).unwrap();
        let mx_err_q = dense_q.iter().zip(&nvq).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(mx_err_q < 2.0, "nvfp4 moe err {mx_err_q}");
        let mxq = moe_forward_mxfp8(&xq, MoeRouterWeights { w: &l_only.router_w, b: &l_only.router_b }, MoeMxfp8Buffers { w13_data: &m13d, w13_scales: &m13s, w2_data: &m2d, w2_scales: &m2s }, &cfg_q).unwrap();
        let mx_err2_q = dense_q.iter().zip(&mxq).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(mx_err2_q < 2.0, "mxfp8 moe err {mx_err2_q}");
        if false {
            let _ = &w;
        }
        let w2 = CpuWeights::synthetic(cfg_q.clone(), 7);
        let l = &w2.layers[0];
        let (e_n, inter, hidden) = (cfg_q.n_experts, cfg_q.intermediate, cfg_q.hidden);
        let quant_experts = |mats: &[Vec<f32>], rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>, Vec<f32>) {
            let mut packed = Vec::new();
            let mut scales = Vec::new();
            let mut globals = Vec::new();
            for m in mats {
                let q = inkling2_weights::quantize_f32_to_nvfp4(m, rows, cols).unwrap();
                packed.extend_from_slice(&q.packed);
                scales.extend_from_slice(&q.block_scales);
                globals.push(q.global_scale);
            }
            (packed, scales, globals)
        };
        let mut w13_mats: Vec<Vec<f32>> = Vec::new();
        let mut w2_mats: Vec<Vec<f32>> = Vec::new();
        for e in 0..e_n {
            let mut fused = Vec::with_capacity(2 * inter * hidden);
            fused.extend_from_slice(&l.experts_gate[e * inter * hidden..(e + 1) * inter * hidden]);
            fused.extend_from_slice(&l.experts_up[e * inter * hidden..(e + 1) * inter * hidden]);
            w13_mats.push(fused);
            w2_mats.push(l.experts_down[e * hidden * inter..(e + 1) * hidden * inter].to_vec());
        }
        let (p13, s13, g13) = quant_experts(&w13_mats, 2 * inter, hidden);
        let (p2, s2, g2) = quant_experts(&w2_mats, hidden, inter);
        let dense = moe_forward_dense(&xq, MoeRouterWeights { w: &l.router_w, b: &l.router_b }, MoeDenseWeights { gate: &l.experts_gate, up: &l.experts_up, down: &l.experts_down }, &cfg_q).unwrap();
        let nv = moe_forward_nvfp4(&xq, MoeRouterWeights { w: &l.router_w, b: &l.router_b }, MoeNvfp4Buffers { w13_packed: &p13, w13_scales: &s13, w13_globals: &g13, w2_packed: &p2, w2_scales: &s2, w2_globals: &g2 }, &cfg_q).unwrap();
        let max_err = dense.iter().zip(&nv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 2.0, "nvfp4 moe err {max_err}");
        let q13_data: Vec<u8> = w13_mats.iter().flat_map(|m| inkling2_weights::quantize_f32_to_mxfp8(m, 2 * inter, hidden).unwrap().0).collect();
        let q13_sc: Vec<u8> = w13_mats.iter().flat_map(|m| inkling2_weights::quantize_f32_to_mxfp8(m, 2 * inter, hidden).unwrap().1).collect();
        let q2_data: Vec<u8> = w2_mats.iter().flat_map(|m| inkling2_weights::quantize_f32_to_mxfp8(m, hidden, inter).unwrap().0).collect();
        let q2_sc: Vec<u8> = w2_mats.iter().flat_map(|m| inkling2_weights::quantize_f32_to_mxfp8(m, hidden, inter).unwrap().1).collect();
        let mx = moe_forward_mxfp8(&xq, MoeRouterWeights { w: &l.router_w, b: &l.router_b }, MoeMxfp8Buffers { w13_data: &q13_data, w13_scales: &q13_sc, w2_data: &q2_data, w2_scales: &q2_sc }, &cfg_q).unwrap();
        let max_err2 = dense.iter().zip(&mx).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err2 < 2.0, "mxfp8 moe err {max_err2}");
    }

    #[test]
    fn dflash2_conv_rope_and_selector() {
        let y = dflash2_grouped_conv2(
            &[1.0, 2.0, 3.0, 4.0],
            GroupedConv2Params {
                x_prev: None,
                side0: &[1.0, 2.0],
                side1: &[0.5, 0.0],
                residual: None,
                norm_w: None,
                group_size: 2,
            },
            0.0,
        )
        .unwrap();
        let expect = rmsnorm(&[1.0, 2.0, 6.0, 8.0], None, 0.0).unwrap();
        assert!(vec_close(&y, &expect, 1e-6));
        let y2 = dflash2_grouped_conv2(
            &[1.0, 0.0],
            GroupedConv2Params {
                x_prev: Some(&[10.0, 0.0]),
                side0: &[1.0],
                side1: &[0.5],
                residual: Some(&[100.0, 0.0]),
                norm_w: None,
                group_size: 2,
            },
            0.0,
        )
        .unwrap();
        assert!(close(y2[0], 106.0 / (106.0f32.powi(2) / 2.0).sqrt(), 1e-5));
        let mut q = vec![3.0f32, 4.0];
        let mut k = vec![1.0f32, 1.0];
        rope_qk_norm(&mut q, &mut k, RopeParams { qw: None, kw: None, theta: 10000.0 }, 0, RopeDims { nq: 1, nkv: 1, dim: 2 }, 0.0).unwrap();
        assert!(vec_close(&q, &rmsnorm(&[3.0, 4.0], None, 0.0).unwrap(), 1e-6));
        let pred = vec![1.0f32, 0.0, 0.0, 1.0];
        let succ = vec![0.0f32, 1.0, 1.0, 0.0];
        let (idx, vals) = dflash2_selector(&[1.0, 0.0], &pred, &succ, 2, 2, 2, 30.0).unwrap();
        assert_eq!(idx, vec![0, 1]);
        assert!(close(vals[0], vals[1], 1e-6));
        let (idx2, vals2) = dflash2_selector(&[1000.0, 0.0], &[1.0f32, 0.0], &[1.0f32, 0.0], 1, 2, 1, 30.0).unwrap();
        assert_eq!(idx2, vec![0]);
        assert!(close(vals2[0], 60.0, 0.1), "vals={}", vals2[0]);
    }

    #[test]
    fn dspark_dflare_and_markov_step() {
        let tap = vec![3.0f32, 4.0];
        let out = dspark_dflare_mix([&tap, &tap, &tap, &tap], &[1.0, 1.0], None, 0.0).unwrap();
        assert!(vec_close(&out, &rmsnorm(&tap, None, 0.0).unwrap(), 1e-6));
        let mut h = vec![0.25f32, -0.5];
        let zeros = vec![0.0f32; 4];
        let out2 = markov_step(
            &[9.0, 9.0],
            &mut h,
            &zeros,
            &zeros,
            Some(&[0.0, 1.0]),
            Some(&[0.0, 0.0]),
        )
        .unwrap();
        assert!(close(out2[0], 0.125, 1e-6));
        assert!(close(out2[1], 0.5 * -0.5 + 0.5 * 1.0f32.tanh(), 1e-6));
        assert_eq!(h, out2);
        let mut q = vec![2.0f32, 0.0];
        let mut k = vec![0.0f32, 2.0];
        rope_qk_norm(&mut q, &mut k, RopeParams { qw: None, kw: None, theta: 1_000_000.0 }, 0, RopeDims { nq: 1, nkv: 1, dim: 2 }, 0.0).unwrap();
        assert!(vec_close(&q, &rmsnorm(&[2.0, 0.0], None, 0.0).unwrap(), 1e-6));
    }

    #[test]
    fn vision_merge_rope_gelu_layerscale() {
        let m = merge_2x2(&[1.0, 2.0, 3.0, 4.0], 2, 2, 1).unwrap();
        assert_eq!(m, vec![1.0, 2.0, 3.0, 4.0]);
        let inp: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let m2 = merge_2x2(&inp, 2, 2, 2).unwrap();
        assert_eq!(m2, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let mut row = vec![1.0f32, 2.0, 3.0, 4.0];
        axial_rope_row(&mut row, 0, 0, 10000.0).unwrap();
        assert_eq!(row, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(gelu_exact(0.0).abs() < 1e-7);
        assert!(close(gelu_exact(5.0), 5.0, 0.01));
        let out = layerscale_residual(&[1.0, 1.0, 1.0], &[10.0, 20.0, 30.0], &[0.1, 0.0, 1.0]).unwrap();
        assert!(vec_close(&out, &[2.0, 1.0, 31.0], 1e-6));
        let grid = vec![1.0f32, 2.0, 3.0, 4.0];
        let up = bilinear_grid(&grid, 2, 2, 1, 2, 2).unwrap();
        assert!(vec_close(&up, &grid, 1e-6));
        let ln = layernorm(&[1.0, 3.0], None, None, 0.0).unwrap();
        assert!(vec_close(&ln, &[-1.0, 1.0], 1e-6));
    }

    #[test]
    fn rel_bias_hand_values() {
        let proj = vec![1.0f32, 2.0, 3.0, 10.0, 20.0, 30.0];
        let b = rel_bias_head(&[0.5, 2.0], &proj, 2, 3).unwrap();
        assert!(vec_close(&b, &[20.5, 41.0, 61.5], 1e-6));
    }

    #[test]
    fn end_to_end_prefill_matches_decode() {
        let cfg = CpuRefConfig::small();
        let w = CpuWeights::synthetic(cfg.clone(), 1234);
        let mut s1 = SequenceState::new(&cfg);
        let pre = forward_prefill(&w, &mut s1, &[3, 7], 200_054, &[]).unwrap();
        assert_eq!(pre.len(), 2);
        assert_eq!(pre[0].len(), cfg.vocab_unpadded);
        let mut s2 = SequenceState::new(&cfg);
        let first = forward_prefill(&w, &mut s2, &[3], 200_054, &[]).unwrap();
        let second = forward_token(&w, &mut s2, 7, 1, 200_054, None).unwrap();
        assert!(vec_close(&pre[0], &first[0], 1e-5));
        assert!(vec_close(&pre[1], &second.logits, 1e-5));
        assert_eq!(s1.seq_len, 2);
        assert_eq!(s2.seq_len, 2);
        let mut s3 = SequenceState::new(&cfg);
        let again = forward_token(&w, &mut s3, 3, 0, 200_054, None).unwrap();
        assert!(vec_close(&again.logits, &first[0], 1e-6));
        assert!(pre.iter().flatten().all(|v| v.is_finite()));
        assert!(second.logits.iter().all(|v| v.is_finite()));
        let mut s4 = SequenceState::new(&cfg);
        assert!(forward_token(&w, &mut s4, 3, 5, 200_054, None).is_err());
    }

    #[test]
    fn end_to_end_zero_weights_give_zero_logits() {
        let cfg = CpuRefConfig::small();
        let w = CpuWeights::zeros(cfg.clone());
        let mut st = SequenceState::new(&cfg);
        let out = forward_token(&w, &mut st, 0, 0, 200_054, None).unwrap();
        assert!(out.logits.iter().all(|v| close(*v, 0.0, 1e-9)));
        assert_eq!(argmax_lowest(&out.logits), 0);
    }

    #[test]
    fn full_config_spot_checks_without_forward() {
        let cfg = CpuRefConfig::full();
        assert_eq!(cfg.hidden, 2304);
        assert_eq!(cfg.q_dim(), 3072);
        assert_eq!(cfg.kv_dim(), 1024);
        assert!(cfg.validate().is_ok());
        assert!(cfg.is_global(5) && cfg.is_global(23) && !cfg.is_global(22));
    }

    fn zero_dflash2_weights(dims: &Dflash2Dims, layers: usize) -> Dflash2Weights {
        let (h, g) = (dims.hidden, dims.hidden / dims.group_size);
        let qd = dims.nq * dims.head_dim;
        let kvd = dims.nkv * dims.head_dim;
        let layer = Dflash2LayerWeights {
            input_norm: vec![1.0; h],
            post_norm: vec![1.0; h],
            attn_conv_base: vec![0.0; 2 * g],
            attn_conv_proj: vec![0.0; 2 * g * h],
            mlp_conv_base: vec![0.0; 2 * g],
            mlp_conv_proj: vec![0.0; 2 * g * h],
            wq: vec![0.0; qd * h],
            wk: vec![0.0; kvd * h],
            wv: vec![0.0; kvd * h],
            wo: vec![0.0; h * qd],
            q_norm: vec![1.0; dims.head_dim],
            k_norm: vec![1.0; dims.head_dim],
            gate: vec![0.0; dims.intermediate * h],
            up: vec![0.0; dims.intermediate * h],
            down: vec![0.0; h * dims.intermediate],
        };
        Dflash2Weights {
            fc: vec![0.0; h * 4 * h],
            hidden_norm: vec![1.0; h],
            norm: vec![1.0; h],
            layers: (0..layers).map(|_| layer.clone()).collect(),
        }
    }

    #[test]
    fn dflash2_fuse_and_forward_zero_smoke() {
        let dims = Dflash2Dims::small();
        let w = zero_dflash2_weights(&dims, 2);
        let tap = vec![0.0f32; dims.hidden];
        let fused = dflash2_fuse_taps([&tap, &tap, &tap, &tap], &w, dims.hidden, 1e-6).unwrap();
        assert_eq!(fused.len(), dims.hidden);
        let x = vec![vec![0.0f32; dims.hidden]; 8];
        let out = dflash2_forward(&x, &w, &dims, 0, 1e-6).unwrap();
        assert_eq!(out.len(), 8);
        assert!(out.iter().flatten().all(|v| v.is_finite()));
        assert_eq!(Dflash2Dims::full().hidden, 2304);
        assert_eq!(Dflash2Dims::full().nq, 32);
    }

    #[test]
    fn dspark_forward_and_markov_head_smoke() {
        let dims = DsparkDims::small();
        let h = dims.hidden;
        let qd = dims.nq * dims.head_dim;
        let kvd = dims.nkv * dims.head_dim;
        let layer = DsparkLayerWeights {
            dflare_norm: vec![1.0; h],
            input_norm: vec![1.0; h],
            post_norm: vec![1.0; h],
            wq: vec![0.0; qd * h],
            wk: vec![0.0; kvd * h],
            wv: vec![0.0; kvd * h],
            wo: vec![0.0; h * qd],
            q_norm: vec![1.0; dims.head_dim],
            k_norm: vec![1.0; dims.head_dim],
            gate: vec![0.0; dims.intermediate * h],
            up: vec![0.0; dims.intermediate * h],
            down: vec![0.0; h * dims.intermediate],
        };
        let w = DsparkWeights {
            norm: vec![1.0; h],
            layers: vec![layer.clone(), layer.clone(), layer],
        };
        let x = vec![vec![0.0f32; h]; 4];
        let taps: Vec<Vec<Vec<f32>>> = (0..4).map(|_| vec![vec![0.0f32; h]; 4]).collect();
        let out = dspark_forward(&x, &taps, &w, &dims, 1e-6).unwrap();
        assert_eq!(out.len(), 4);
        assert!(out.iter().flatten().all(|v| v.is_finite()));
        let mut state = vec![0.0f32; 2];
        let zeros = vec![0.0f32; 4];
        let hout = markov_head_forward(
            &[1.0, 2.0],
            &mut state,
            MarkovHeadParams {
                wg: &zeros,
                wu: &zeros,
                bg: None,
                bu: None,
                hidden_out_w: &zeros,
                hidden_out_b: Some(&[5.0, 6.0]),
            },
        )
        .unwrap();
        assert_eq!(hout, vec![5.0, 6.0]);
        assert_eq!(DsparkDims::full().hidden, 2304);
        assert_eq!(DsparkDims::full().local_layers, vec![0, 2]);
    }

    #[test]
    fn vision_forward_zero_smoke() {
        let dims = VisionDims::small();
        let (hv, inter, proj_h, text_h) = (dims.hidden, dims.intermediate, dims.proj_hidden, dims.text_hidden);
        let patch_dim = 3 * 4;
        let patch_w = vec![0.0f32; hv * patch_dim];
        let pos_grid = vec![0.0f32; dims.grid_size * dims.grid_size * hv];
        let layer = VisionLayerWeights {
            ln1_w: vec![1.0; hv],
            ln1_b: vec![0.0; hv],
            ls1: vec![1.0; hv],
            wq: vec![0.0; hv * hv],
            qb: vec![0.0; hv],
            wk: vec![0.0; hv * hv],
            kb: vec![0.0; hv],
            wv: vec![0.0; hv * hv],
            vb: vec![0.0; hv],
            wo: vec![0.0; hv * hv],
            ob: vec![0.0; hv],
            ln2_w: vec![1.0; hv],
            ln2_b: vec![0.0; hv],
            ls2: vec![1.0; hv],
            fc_w: vec![0.0; inter * hv],
            fc_b: vec![0.0; inter],
            proj_w: vec![0.0; hv * inter],
            proj_b: vec![0.0; hv],
        };
        let w = VisionWeights {
            patch_w,
            pos_grid,
            class_w: vec![0.0; hv],
            cls_pos_w: vec![0.0; hv],
            ln_pre_w: vec![1.0; hv],
            ln_pre_b: vec![0.0; hv],
            proj_in: vec![0.0; proj_h * 4 * hv],
            proj_out: vec![0.0; text_h * proj_h],
            layers: vec![layer],
        };
        let patches = vec![0.0f32; 4 * patch_dim];
        let out = vision_forward(&patches, patch_dim, 2, 2, &w, &dims, 1e-5).unwrap();
        assert_eq!(out.len(), text_h);
        assert!(out.iter().all(|v| v.is_finite()));
        assert_eq!(VisionDims::full().hidden, 1024);
        assert_eq!(VisionDims::full().proj_hidden, 4096);
    }

    #[test]
    fn swa_window_long_sequence_prefill_decode_parity() {
        let cfg = CpuRefConfig::small();
        let w = CpuWeights::synthetic(cfg.clone(), 777);
        let tokens: Vec<usize> = (0..12).map(|i| (i * 3 + 1) % cfg.vocab_unpadded).collect();
        let mut s1 = SequenceState::new(&cfg);
        let pre = forward_prefill(&w, &mut s1, &tokens, 200_054, &[]).unwrap();
        let mut s2 = SequenceState::new(&cfg);
        let mut stepped: Vec<Vec<f32>> = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            stepped.push(forward_token(&w, &mut s2, tok, i, 200_054, None).unwrap().logits);
        }
        for (a, b) in pre.iter().zip(&stepped) {
            assert!(vec_close(a, b, 1e-5));
        }
        assert_eq!(s1.seq_len, 12);
        assert_eq!(s2.seq_len, 12);
    }
}
