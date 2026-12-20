use inkling2_core::QuantMode;

pub const HIDDEN: usize = 2304;
pub const NUM_HEADS: usize = 24;
pub const HEAD_DIM: usize = 128;
pub const NUM_KV_HEADS: usize = 8;
pub const D_REL: usize = 16;
pub const REL_EXTENT: usize = 1024;
pub const Q_DIM: usize = NUM_HEADS * HEAD_DIM;
pub const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM;
pub const REL_DIM: usize = NUM_HEADS * D_REL;
pub const INTERMEDIATE: usize = 1152;
pub const NUM_EXPERTS: usize = 128;
pub const TOPK: usize = 8;
pub const VOCAB: usize = 200_058;
pub const PAGE_TOKENS: usize = 16;
pub const SWA_WINDOW: usize = 1024;
pub const NUM_VISITS: usize = 48;
pub const NUM_GLOBAL_VISITS: usize = 8;
pub const NUM_LOCAL_VISITS: usize = 40;
pub const MAX_PAGES: usize = 65_536;
pub const MAX_ROWS: usize = 2048;
pub const MAX_DECODE_ROWS: usize = 64;
pub const GLOBAL_SPLITK: i32 = 48;

pub const NVFP4_ACT_GLOBAL_SCALE: f32 = 1.0 / 16.0;
pub const NVFP4_ACT_INV_GLOBAL_SCALE: f32 = 16.0;
pub const FP4_ACT_CHUNK_ROWS: usize = 256;

pub fn nvfp4_swizzled_padded_dims(rows: usize, scale_cols: usize) -> (usize, usize) {
    (rows.div_ceil(128) * 128, scale_cols.div_ceil(4) * 4)
}

pub fn nvfp4_swizzle_128x4_index(row: usize, col: usize, scale_cols: usize) -> usize {
    let (_, padded_cols) = nvfp4_swizzled_padded_dims(0, scale_cols);
    let col_tiles = padded_cols / 4;
    let row_tile = row / 128;
    let lane = row % 32;
    let sub_block = (row % 128) / 32;
    let col_tile = col / 4;
    let lc = col % 4;
    (row_tile * col_tiles + col_tile) * 512 + lane * 16 + sub_block * 4 + lc
}

pub fn fp4_act_scales_bytes_for(chunk_rows: usize, k: usize) -> usize {
    let (padded_rows, padded_cols) = nvfp4_swizzled_padded_dims(chunk_rows, k / 16);
    padded_rows * padded_cols
}

pub fn fp4_act_packed_bytes_for(chunk_rows: usize, k: usize) -> usize {
    chunk_rows * (k / 2)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp4GemmChunk {
    pub offset: usize,
    pub rows: usize,
}

pub fn fp4_gemm_chunks(rows: usize) -> Vec<Fp4GemmChunk> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    while rows.saturating_sub(offset) >= FP4_ACT_CHUNK_ROWS {
        out.push(Fp4GemmChunk {
            offset,
            rows: FP4_ACT_CHUNK_ROWS,
        });
        offset += FP4_ACT_CHUNK_ROWS;
    }
    let rem = rows.saturating_sub(offset);
    if rem >= 16 {
        out.push(Fp4GemmChunk {
            offset,
            rows: rem - (rem % 16),
        });
    }
    out
}

pub fn fp4_gemm_tail_rows(rows: usize) -> usize {
    if rows < 16 {
        rows
    } else {
        rows % 16
    }
}

pub fn lm_head_row_range(rows: usize, last_row_only: bool) -> (usize, usize) {
    if rows == 0 {
        (0, 0)
    } else if last_row_only {
        (rows - 1, 1)
    } else {
        (0, rows)
    }
}

fn align256(v: usize) -> usize {
    v.div_ceil(256) * 256
}

fn bf16_elems(rows: usize, cols: usize) -> usize {
    rows * cols * 2
}

fn f32_elems(rows: usize, cols: usize) -> usize {
    rows * cols * 4
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchLayout {
    pub tokens: usize,
    pub pos: usize,
    pub pos_cur: usize,
    pub embed_bf16: usize,
    pub h_f32: usize,
    pub h_mid_f32: usize,
    pub x_bf16: usize,
    pub h_pre_bf16: usize,
    pub bank: usize,
    pub msgbank_a: usize,
    pub msgbank_b: usize,
    pub msgs_rm: usize,
    pub msgs_tm: usize,
    pub dq: usize,
    pub dk: usize,
    pub dv: usize,
    pub qin: usize,
    pub kin: usize,
    pub vin: usize,
    pub d_mlp: usize,
    pub mlp_in: usize,
    pub q_raw: usize,
    pub k_raw: usize,
    pub v_raw: usize,
    pub rel_raw: usize,
    pub gate_raw: usize,
    pub sink_raw: usize,
    pub dyn_k: usize,
    pub dyn_v: usize,
    pub k_conv: usize,
    pub v_conv: usize,
    pub q_clip: usize,
    pub rel_clip: usize,
    pub rel_bias: usize,
    pub attn_out: usize,
    pub attn_gated: usize,
    pub oproj_f32: usize,
    pub router_ids: usize,
    pub router_weights: usize,
    pub moe_mid_bf16: usize,
    pub moe_bf16: usize,
    pub moe_f32: usize,
    pub sorted_tokens: usize,
    pub expert_offsets: usize,
    pub weights_sorted: usize,
    pub splitk_part_o: usize,
    pub splitk_part_m: usize,
    pub splitk_part_l: usize,
    pub taps: usize,
    pub argmax_out: usize,
    pub argmax_max: usize,
    pub dequant_bf16: usize,
    pub identity2304: usize,
    pub zeros_bf16: usize,
    pub ones_f32: usize,
    pub draft: usize,
    pub act_fp4_packed: usize,
    pub act_fp4_scales: usize,
    pub act_fp4_global: usize,
    pub total: usize,
}

impl ScratchLayout {
    pub fn new() -> Self {
        let m = MAX_ROWS;
        let d = MAX_DECODE_ROWS;
        let mut cur = 0usize;
        let mut take = |bytes: usize| {
            let off = cur;
            cur = align256(cur + bytes);
            off
        };
        let tokens = take(m * 4);
        let pos = take(m * 4);
        let pos_cur = take(m * 4);
        let embed_bf16 = take(bf16_elems(m, HIDDEN));
        let h_f32 = take(f32_elems(m, HIDDEN));
        let h_mid_f32 = take(f32_elems(m, HIDDEN));
        let x_bf16 = take(bf16_elems(m, HIDDEN));
        let h_pre_bf16 = take(bf16_elems(m, HIDDEN));
        let bank = take(bf16_elems(m, 4 * HIDDEN));
        let msgbank_a = take(bf16_elems(m, 2 * HIDDEN));
        let msgbank_b = take(bf16_elems(m, 2 * HIDDEN));
        let msgs_rm = take(bf16_elems(m, 4 * HIDDEN));
        let msgs_tm = take(bf16_elems(m, 4 * HIDDEN));
        let dq = take(bf16_elems(m, HIDDEN));
        let dk = take(bf16_elems(m, HIDDEN));
        let dv = take(bf16_elems(m, HIDDEN));
        let qin = take(bf16_elems(m, HIDDEN));
        let kin = take(bf16_elems(m, HIDDEN));
        let vin = take(bf16_elems(m, HIDDEN));
        let d_mlp = take(bf16_elems(m, HIDDEN));
        let mlp_in = take(bf16_elems(m, HIDDEN));
        let q_raw = take(f32_elems(m, Q_DIM));
        let k_raw = take(f32_elems(m, KV_DIM));
        let v_raw = take(f32_elems(m, KV_DIM));
        let rel_raw = take(f32_elems(m, REL_DIM));
        let gate_raw = take(f32_elems(m, Q_DIM));
        let sink_raw = take(f32_elems(m, NUM_HEADS));
        let dyn_k = take(f32_elems(m, NUM_KV_HEADS * 4));
        let dyn_v = take(f32_elems(m, NUM_KV_HEADS * 4));
        let k_conv = take(f32_elems(m, KV_DIM));
        let v_conv = take(f32_elems(m, KV_DIM));
        let q_clip = take(f32_elems(m, Q_DIM));
        let rel_clip = take(f32_elems(m, REL_DIM));
        let rel_bias = take(f32_elems(d, NUM_HEADS * REL_EXTENT));
        let attn_out = take(bf16_elems(m, Q_DIM));
        let attn_gated = take(bf16_elems(m, Q_DIM));
        let oproj_f32 = take(f32_elems(m, HIDDEN));
        let router_ids = take(m * TOPK * 4);
        let router_weights = take(m * TOPK * 4);
        let moe_mid_bf16 = take(bf16_elems(m * TOPK, INTERMEDIATE));
        let moe_bf16 = take(bf16_elems(m, HIDDEN));
        let moe_f32 = take(f32_elems(m, HIDDEN));
        let sorted_tokens = take(m * TOPK * 4);
        let expert_offsets = take((NUM_EXPERTS + 1) * 4);
        let weights_sorted = take(m * TOPK * 4);
        let splitk_part_o = take(f32_elems(d * NUM_HEADS * GLOBAL_SPLITK as usize, HEAD_DIM));
        let splitk_part_m = take(d * NUM_HEADS * GLOBAL_SPLITK as usize * 4);
        let splitk_part_l = take(d * NUM_HEADS * GLOBAL_SPLITK as usize * 4);
        let taps = take(bf16_elems(4 * m, HIDDEN));
        let argmax_out = take(d * 4);
        let argmax_max = take(d * 4);
        let dequant_bf16 = take(bf16_elems(Q_DIM, HIDDEN));
        let identity2304 = take(bf16_elems(HIDDEN, HIDDEN));
        let zeros_bf16 = take(8192 * 2);
        let ones_f32 = take(4096 * 4);
        let draft = take(DRAFT_BYTES);
        let act_fp4_packed = take(fp4_act_packed_bytes_for(FP4_ACT_CHUNK_ROWS, Q_DIM));
        let act_fp4_scales = take(fp4_act_scales_bytes_for(FP4_ACT_CHUNK_ROWS, Q_DIM));
        let act_fp4_global = take(4);
        Self {
            tokens,
            pos,
            pos_cur,
            embed_bf16,
            h_f32,
            h_mid_f32,
            x_bf16,
            h_pre_bf16,
            bank,
            msgbank_a,
            msgbank_b,
            msgs_rm,
            msgs_tm,
            dq,
            dk,
            dv,
            qin,
            kin,
            vin,
            d_mlp,
            mlp_in,
            q_raw,
            k_raw,
            v_raw,
            rel_raw,
            gate_raw,
            sink_raw,
            dyn_k,
            dyn_v,
            k_conv,
            v_conv,
            q_clip,
            rel_clip,
            rel_bias,
            attn_out,
            attn_gated,
            oproj_f32,
            router_ids,
            router_weights,
            moe_mid_bf16,
            moe_bf16,
            moe_f32,
            sorted_tokens,
            expert_offsets,
            weights_sorted,
            splitk_part_o,
            splitk_part_m,
            splitk_part_l,
            taps,
            argmax_out,
            argmax_max,
            dequant_bf16,
            identity2304,
            zeros_bf16,
            ones_f32,
            draft,
            act_fp4_packed,
            act_fp4_scales,
            act_fp4_global,
            total: cur,
        }
    }

    pub fn regions(&self) -> Vec<(&'static str, usize, usize)> {
        let m = MAX_ROWS;
        let d = MAX_DECODE_ROWS;
        vec![
            ("tokens", self.tokens, m * 4),
            ("pos", self.pos, m * 4),
            ("pos_cur", self.pos_cur, m * 4),
            ("embed_bf16", self.embed_bf16, bf16_elems(m, HIDDEN)),
            ("h_f32", self.h_f32, f32_elems(m, HIDDEN)),
            ("h_mid_f32", self.h_mid_f32, f32_elems(m, HIDDEN)),
            ("x_bf16", self.x_bf16, bf16_elems(m, HIDDEN)),
            ("h_pre_bf16", self.h_pre_bf16, bf16_elems(m, HIDDEN)),
            ("bank", self.bank, bf16_elems(m, 4 * HIDDEN)),
            ("msgbank_a", self.msgbank_a, bf16_elems(m, 2 * HIDDEN)),
            ("msgbank_b", self.msgbank_b, bf16_elems(m, 2 * HIDDEN)),
            ("msgs_rm", self.msgs_rm, bf16_elems(m, 4 * HIDDEN)),
            ("msgs_tm", self.msgs_tm, bf16_elems(m, 4 * HIDDEN)),
            ("dq", self.dq, bf16_elems(m, HIDDEN)),
            ("dk", self.dk, bf16_elems(m, HIDDEN)),
            ("dv", self.dv, bf16_elems(m, HIDDEN)),
            ("qin", self.qin, bf16_elems(m, HIDDEN)),
            ("kin", self.kin, bf16_elems(m, HIDDEN)),
            ("vin", self.vin, bf16_elems(m, HIDDEN)),
            ("d_mlp", self.d_mlp, bf16_elems(m, HIDDEN)),
            ("mlp_in", self.mlp_in, bf16_elems(m, HIDDEN)),
            ("q_raw", self.q_raw, f32_elems(m, Q_DIM)),
            ("k_raw", self.k_raw, f32_elems(m, KV_DIM)),
            ("v_raw", self.v_raw, f32_elems(m, KV_DIM)),
            ("rel_raw", self.rel_raw, f32_elems(m, REL_DIM)),
            ("gate_raw", self.gate_raw, f32_elems(m, Q_DIM)),
            ("sink_raw", self.sink_raw, f32_elems(m, NUM_HEADS)),
            ("dyn_k", self.dyn_k, f32_elems(m, NUM_KV_HEADS * 4)),
            ("dyn_v", self.dyn_v, f32_elems(m, NUM_KV_HEADS * 4)),
            ("k_conv", self.k_conv, f32_elems(m, KV_DIM)),
            ("v_conv", self.v_conv, f32_elems(m, KV_DIM)),
            ("q_clip", self.q_clip, f32_elems(m, Q_DIM)),
            ("rel_clip", self.rel_clip, f32_elems(m, REL_DIM)),
            (
                "rel_bias",
                self.rel_bias,
                f32_elems(d, NUM_HEADS * REL_EXTENT),
            ),
            ("attn_out", self.attn_out, bf16_elems(m, Q_DIM)),
            ("attn_gated", self.attn_gated, bf16_elems(m, Q_DIM)),
            ("oproj_f32", self.oproj_f32, f32_elems(m, HIDDEN)),
            ("router_ids", self.router_ids, m * TOPK * 4),
            ("router_weights", self.router_weights, m * TOPK * 4),
            (
                "moe_mid_bf16",
                self.moe_mid_bf16,
                bf16_elems(m * TOPK, INTERMEDIATE),
            ),
            ("moe_bf16", self.moe_bf16, bf16_elems(m, HIDDEN)),
            ("moe_f32", self.moe_f32, f32_elems(m, HIDDEN)),
            ("sorted_tokens", self.sorted_tokens, m * TOPK * 4),
            ("expert_offsets", self.expert_offsets, (NUM_EXPERTS + 1) * 4),
            ("weights_sorted", self.weights_sorted, m * TOPK * 4),
            (
                "splitk_part_o",
                self.splitk_part_o,
                f32_elems(d * NUM_HEADS * GLOBAL_SPLITK as usize, HEAD_DIM),
            ),
            (
                "splitk_part_m",
                self.splitk_part_m,
                d * NUM_HEADS * GLOBAL_SPLITK as usize * 4,
            ),
            (
                "splitk_part_l",
                self.splitk_part_l,
                d * NUM_HEADS * GLOBAL_SPLITK as usize * 4,
            ),
            ("taps", self.taps, bf16_elems(4 * m, HIDDEN)),
            ("argmax_out", self.argmax_out, d * 4),
            ("argmax_max", self.argmax_max, d * 4),
            ("dequant_bf16", self.dequant_bf16, bf16_elems(Q_DIM, HIDDEN)),
            (
                "identity2304",
                self.identity2304,
                bf16_elems(HIDDEN, HIDDEN),
            ),
            ("zeros_bf16", self.zeros_bf16, 8192 * 2),
            ("ones_f32", self.ones_f32, 4096 * 4),
            ("draft", self.draft, DRAFT_BYTES),
            (
                "act_fp4_packed",
                self.act_fp4_packed,
                fp4_act_packed_bytes_for(FP4_ACT_CHUNK_ROWS, Q_DIM),
            ),
            (
                "act_fp4_scales",
                self.act_fp4_scales,
                fp4_act_scales_bytes_for(FP4_ACT_CHUNK_ROWS, Q_DIM),
            ),
            ("act_fp4_global", self.act_fp4_global, 4),
        ]
    }
}

impl Default for ScratchLayout {
    fn default() -> Self {
        Self::new()
    }
}

pub const DRAFT_BYTES: usize = 8 * 1024 * 1024;

pub fn tap_offset(layout: &ScratchLayout, slot: usize, row: usize) -> usize {
    layout.taps + (slot * MAX_ROWS + row) * HIDDEN * 2
}

pub fn bank_slot_offset(layout: &ScratchLayout, row: usize, slot: usize) -> usize {
    layout.bank + (row * 4 + slot) * HIDDEN * 2
}

pub fn msgbank_offset(bank_base: usize, row: usize, half: usize) -> usize {
    bank_base + (row * 2 + half) * HIDDEN * 2
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SconvKindIdx {
    K = 0,
    V = 1,
    Attn = 2,
    Mlp = 3,
}

impl SconvKindIdx {
    pub const ALL: [Self; 4] = [Self::K, Self::V, Self::Attn, Self::Mlp];

    pub fn bytes(self) -> usize {
        match self {
            Self::K | Self::V => 3 * KV_DIM * 4,
            Self::Attn | Self::Mlp => 3 * HIDDEN * 4,
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

pub fn sconv_slab_bytes(max_slots: usize) -> usize {
    NUM_VISITS * (2 * SconvKindIdx::K.bytes() + 2 * SconvKindIdx::Attn.bytes()) * max_slots
}

pub fn sconv_offset(visit: usize, kind: SconvKindIdx, slot: usize, max_slots: usize) -> usize {
    let kind_base = match kind {
        SconvKindIdx::K => 0,
        SconvKindIdx::V => SconvKindIdx::K.bytes() * max_slots,
        SconvKindIdx::Attn => 2 * SconvKindIdx::K.bytes() * max_slots,
        SconvKindIdx::Mlp => {
            2 * SconvKindIdx::K.bytes() * max_slots + SconvKindIdx::Attn.bytes() * max_slots
        }
    };
    let visit_stride = (2 * SconvKindIdx::K.bytes() + 2 * SconvKindIdx::Attn.bytes()) * max_slots;
    visit * visit_stride + kind_base + slot * kind.bytes()
}

pub const SWA_RING_ELEMS: usize = SWA_WINDOW * KV_DIM;

pub fn swa_offset_elems(local_visit: usize, max_slots: usize) -> usize {
    local_visit * max_slots * 2 * SWA_RING_ELEMS
}

pub fn swa_v_offset_elems(local_visit: usize, max_slots: usize) -> usize {
    swa_offset_elems(local_visit, max_slots) + max_slots * SWA_RING_ELEMS
}

pub fn pages_for_tokens(tokens: usize) -> usize {
    tokens.div_ceil(PAGE_TOKENS)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisitPlan {
    pub visit_idx: usize,
    pub physical: usize,
    pub pass: usize,
    pub is_global: bool,
    pub global_idx: Option<usize>,
    pub swa_idx: Option<usize>,
    pub uses_controllers: bool,
    pub m_saved_attn: i32,
    pub m_saved_mlp: i32,
    pub is_boundary: bool,
    pub restart_h: bool,
    pub capture_in12: bool,
    pub capture_out17: bool,
    pub tap_slot: Option<usize>,
    pub push_slot: Option<usize>,
    pub capture_h_pre: bool,
}

pub fn visit_plans() -> Vec<VisitPlan> {
    let visits = crate::cpu_ref::CpuRefConfig::full().visits();
    let mut bank_len = 0usize;
    let mut pre_loop_bank_len = 0usize;
    let mut out = Vec::with_capacity(visits.len());
    for v in visits.iter() {
        if v.visit_idx == 6 {
            pre_loop_bank_len = bank_len;
        }
        let mut restart_h = false;
        if v.restarts {
            bank_len = pre_loop_bank_len;
            restart_h = true;
        }
        let is_boundary = v.physical % 6 == 0;
        let push_slot = if is_boundary {
            Some(bank_len)
        } else {
            None
        };
        let tap_slot = match v.visit_idx {
            5 => Some(0),
            23 => Some(1),
            41 => Some(2),
            47 => Some(3),
            _ => None,
        };
        out.push(VisitPlan {
            visit_idx: v.visit_idx,
            physical: v.physical,
            pass: v.pass,
            is_global: v.is_global,
            global_idx: v.global_idx,
            swa_idx: v.swa_idx,
            uses_controllers: v.uses_controllers,
            m_saved_attn: bank_len as i32,
            m_saved_mlp: (bank_len + usize::from(is_boundary)) as i32,
            is_boundary,
            restart_h,
            capture_in12: v.physical == 12 && v.pass >= 1 && v.pass <= 2,
            capture_out17: v.physical == 17 && v.pass >= 1 && v.pass <= 2,
            tap_slot,
            push_slot,
            capture_h_pre: v.physical == 5 && v.pass == 0,
        });
        if push_slot.is_some() {
            bank_len += 1;
        }
    }
    out
}

pub fn final_m_saved() -> i32 {
    let plans = visit_plans();
    plans.last().expect("48 visits").m_saved_mlp
}

pub fn capture_bank_is_b(pass: usize) -> bool {
    pass == 1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoePath {
    DecodeNvfp4,
    DecodeMxfp8,
    GroupedNvfp4,
    GroupedMxfp8,
}

pub fn moe_path_for(layer: usize, mode: QuantMode, rows: usize, is_prefill: bool) -> MoePath {
    let mxfp8 = matches!(mode, QuantMode::Strict) && layer >= 20;
    let grouped = rows > 8;
    let _ = is_prefill;
    match (mxfp8, grouped) {
        (false, false) => MoePath::DecodeNvfp4,
        (true, false) => MoePath::DecodeMxfp8,
        (false, true) => MoePath::GroupedNvfp4,
        (true, true) => MoePath::GroupedMxfp8,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensePath {
    Nvfp4Gemv,
    Bf16Gemv,
    Bf16TensorCore,
    Nvfp4TensorCore,
}

pub fn dense_path_for(mode: QuantMode, rows: usize, _is_prefill: bool) -> DensePath {
    match mode {
        QuantMode::Strict => {
            if rows > 8 {
                DensePath::Bf16TensorCore
            } else {
                DensePath::Bf16Gemv
            }
        }
        QuantMode::SparkFullNvfp4 => {
            if rows > 8 {
                DensePath::Nvfp4TensorCore
            } else {
                DensePath::Nvfp4Gemv
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GroupedAssignments {
    pub sorted_tokens: Vec<i32>,
    pub offsets: Vec<i32>,
    pub weights_sorted: Vec<f32>,
}

pub fn build_grouped_assignments(
    ids: &[i32],
    weights: &[f32],
    rows: usize,
    experts: usize,
) -> GroupedAssignments {
    assert_eq!(ids.len(), rows * TOPK);
    assert_eq!(weights.len(), rows * TOPK);
    let mut counts = vec![0usize; experts];
    for &e in ids {
        assert!((0..experts as i32).contains(&e), "expert id {e} out of range");
        counts[e as usize] += 1;
    }
    let mut offsets = Vec::with_capacity(experts + 1);
    let mut acc = 0usize;
    for &c in &counts {
        offsets.push(acc as i32);
        acc += c;
    }
    offsets.push(acc as i32);
    let mut sorted_tokens = vec![0i32; rows * TOPK];
    let mut weights_sorted = vec![0.0f32; rows * TOPK];
    let mut cursor: Vec<usize> = offsets[..experts].iter().map(|&o| o as usize).collect();
    for tok in 0..rows {
        for slot in 0..TOPK {
            let a = tok * TOPK + slot;
            let e = ids[a] as usize;
            let dst = cursor[e];
            sorted_tokens[dst] = tok as i32;
            weights_sorted[dst] = weights[a];
            cursor[e] += 1;
        }
    }
    GroupedAssignments {
        sorted_tokens,
        offsets,
        weights_sorted,
    }
}

pub fn split_fused_experts(
    fused: &[u8],
    experts: usize,
    gate_rows: usize,
    up_rows: usize,
    row_bytes: usize,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let rows_per_expert = gate_rows + up_rows;
    let expected = experts
        .checked_mul(rows_per_expert)
        .and_then(|n| n.checked_mul(row_bytes))
        .ok_or("expert tensor size overflow")?;
    if fused.len() != expected {
        return Err(format!(
            "fused expert bytes {} != expected {expected} ({experts} experts x {rows_per_expert} rows x {row_bytes} B)",
            fused.len()
        ));
    }
    let expert_bytes = rows_per_expert * row_bytes;
    let gate_bytes = gate_rows * row_bytes;
    let mut gate = Vec::with_capacity(experts * gate_bytes);
    let mut up = Vec::with_capacity(experts * gate_bytes);
    for e in 0..experts {
        let base = e * expert_bytes;
        for r in 0..rows_per_expert {
            let row = &fused[base + r * row_bytes..base + (r + 1) * row_bytes];
            if r % 2 == 0 {
                gate.extend_from_slice(row);
            } else {
                up.extend_from_slice(row);
            }
        }
    }
    Ok((gate, up))
}

pub fn sconv_cw4_bf16_to_fp32_tap_major(bytes: &[u8], channels: usize) -> Result<Vec<u8>, String> {
    if bytes.len() != channels * 4 * 2 {
        return Err(format!(
            "sconv weight bytes {} != {channels} channels x 4 taps x BF16",
            bytes.len()
        ));
    }
    let vals = inkling2_weights::bf16_bytes_to_f32(bytes)
        .map_err(|e| format!("sconv weight decode: {e}"))?;
    let mut out = vec![0f32; channels * 4];
    for c in 0..channels {
        for tap in 0..4 {
            out[tap * channels + c] = vals[c * 4 + tap];
        }
    }
    Ok(f32s_to_le_bytes(&out))
}

pub fn bf16_to_f32_bytes(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let vals =
        inkling2_weights::bf16_bytes_to_f32(bytes).map_err(|e| format!("bf16 decode: {e}"))?;
    Ok(f32s_to_le_bytes(&vals))
}

pub fn f32s_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn bytes_to_f32s(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("f32 byte length {} not a multiple of 4", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub fn bytes_to_i32s(bytes: &[u8]) -> Result<Vec<i32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("i32 byte length {} not a multiple of 4", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub fn i32s_to_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn vision_pos_arrays(grid_h: usize, grid_w: usize) -> (Vec<i32>, Vec<i32>) {
    let mut pos_y = Vec::with_capacity(grid_h * grid_w);
    let mut pos_x = Vec::with_capacity(grid_h * grid_w);
    for t in 0..grid_h * grid_w {
        pos_y.push((t / grid_w.max(1)) as i32);
        pos_x.push((t % grid_w.max(1)) as i32);
    }
    (pos_y, pos_x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_regions_are_disjoint_and_fit() {
        let layout = ScratchLayout::new();
        let regions = layout.regions();
        let mut sorted: Vec<_> = regions.iter().collect();
        sorted.sort_by_key(|(_, off, _)| *off);
        for w in sorted.windows(2) {
            let (_, off, size) = w[0];
            let (_, next_off, _) = w[1];
            assert!(
                off + size <= *next_off,
                "region {} [{}..{}] overlaps next at {}",
                w[0].0,
                off,
                off + size,
                next_off
            );
        }
        let (_, last_off, last_size) = *sorted.last().unwrap();
        assert!(last_off + last_size <= layout.total);
        assert!(layout.total < 2 * 1024 * 1024 * 1024);
        for (name, off, _) in &regions {
            assert_eq!(off % 256, 0, "{name} offset {off} not 256B aligned");
        }
    }

    #[test]
    fn visit_plans_match_cpu_bank_rules() {
        let plans = visit_plans();
        assert_eq!(plans.len(), 48);
        let m: Vec<i32> = plans.iter().map(|p| p.m_saved_attn).collect();
        let expected_attn: Vec<i32> = [
            vec![0, 1, 1, 1, 1, 1],
            vec![1, 2, 2, 2, 2, 2],
            vec![2, 3, 3, 3, 3, 3],
            vec![1, 2, 2, 2, 2, 2],
            vec![2, 3, 3, 3, 3, 3],
            vec![1, 2, 2, 2, 2, 2],
            vec![2, 3, 3, 3, 3, 3],
            vec![3, 4, 4, 4, 4, 4],
        ]
        .concat();
        assert_eq!(m, expected_attn, "m_saved_attn sequence {m:?}");
        let mm: Vec<i32> = plans.iter().map(|p| p.m_saved_mlp).collect();
        let expected_mlp: Vec<i32> = [
            vec![1, 1, 1, 1, 1, 1],
            vec![2, 2, 2, 2, 2, 2],
            vec![3, 3, 3, 3, 3, 3],
            vec![2, 2, 2, 2, 2, 2],
            vec![3, 3, 3, 3, 3, 3],
            vec![2, 2, 2, 2, 2, 2],
            vec![3, 3, 3, 3, 3, 3],
            vec![4, 4, 4, 4, 4, 4],
        ]
        .concat();
        assert_eq!(mm, expected_mlp, "m_saved_mlp sequence {mm:?}");
        assert_eq!(final_m_saved(), 4);
        let restarts: Vec<usize> = plans
            .iter()
            .filter(|p| p.restart_h)
            .map(|p| p.visit_idx)
            .collect();
        assert_eq!(restarts, vec![18, 30]);
        let ctrl: Vec<usize> = plans
            .iter()
            .filter(|p| p.uses_controllers)
            .map(|p| p.visit_idx)
            .collect();
        assert_eq!(ctrl, (18..42).collect::<Vec<_>>());
        let taps: Vec<(usize, usize)> = plans
            .iter()
            .filter_map(|p| p.tap_slot.map(|s| (p.visit_idx, s)))
            .collect();
        assert_eq!(taps, vec![(5, 0), (23, 1), (41, 2), (47, 3)]);
        let globals: Vec<usize> = plans
            .iter()
            .filter(|p| p.is_global)
            .map(|p| p.visit_idx)
            .collect();
        assert_eq!(globals, vec![5, 11, 17, 23, 29, 35, 41, 47]);
        let in12: Vec<usize> = plans
            .iter()
            .filter(|p| p.capture_in12)
            .map(|p| p.visit_idx)
            .collect();
        assert_eq!(in12, vec![12, 24]);
        let out17: Vec<usize> = plans
            .iter()
            .filter(|p| p.capture_out17)
            .map(|p| p.visit_idx)
            .collect();
        assert_eq!(out17, vec![17, 29]);
        let pushes: Vec<(usize, usize)> = plans
            .iter()
            .filter_map(|p| p.push_slot.map(|s| (p.visit_idx, s)))
            .collect();
        assert_eq!(
            pushes,
            vec![
                (0, 0),
                (6, 1),
                (12, 2),
                (18, 1),
                (24, 2),
                (30, 1),
                (36, 2),
                (42, 3)
            ]
        );
        let hpre: Vec<usize> = plans
            .iter()
            .filter(|p| p.capture_h_pre)
            .map(|p| p.visit_idx)
            .collect();
        assert_eq!(hpre, vec![5]);
        let swa: Vec<usize> = plans
            .iter()
            .filter_map(|p| p.swa_idx)
            .collect();
        assert_eq!(swa, (0..40).collect::<Vec<_>>());
        let glob: Vec<usize> = plans
            .iter()
            .filter_map(|p| p.global_idx)
            .collect();
        assert_eq!(glob, (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn grouped_assignments_are_expert_major() {
        let ids = vec![3, 1, 3, 0, 3, 1, 2, 3];
        let weights: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let g = build_grouped_assignments(&ids, &weights, 1, 4);
        assert_eq!(g.offsets, vec![0, 1, 3, 4, 8]);
        assert_eq!(g.sorted_tokens, vec![0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(g.weights_sorted, vec![3.0, 1.0, 5.0, 6.0, 0.0, 2.0, 4.0, 7.0]);
        let mut ids2 = vec![0i32; 16];
        ids2[8] = 1;
        ids2[1] = 1;
        let w2 = vec![1.0f32; 16];
        let g2 = build_grouped_assignments(&ids2, &w2, 2, 4);
        let e1_tokens = &g2.sorted_tokens[g2.offsets[1] as usize..g2.offsets[2] as usize];
        assert!(e1_tokens.contains(&0) && e1_tokens.contains(&1));
    }

    #[test]
    fn expert_split_and_sconv_conversion() {
        let fused: Vec<u8> = (0..18).collect();
        let (gate, up) = split_fused_experts(&fused, 2, 2, 1, 3).unwrap();
        assert_eq!(gate, vec![0, 1, 2, 6, 7, 8, 9, 10, 11, 15, 16, 17]);
        assert_eq!(up, vec![3, 4, 5, 12, 13, 14]);
        assert!(split_fused_experts(&fused[..10], 2, 2, 1, 3).is_err());
        let vals: Vec<half::bf16> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
            .iter()
            .map(|&v| half::bf16::from_f32(v))
            .collect();
        let mut bytes = Vec::new();
        for v in &vals {
            bytes.extend_from_slice(&half::bf16::to_bits(*v).to_le_bytes());
        }
        let out = sconv_cw4_bf16_to_fp32_tap_major(&bytes, 2).unwrap();
        let got = bytes_to_f32s(&out).unwrap();
        assert_eq!(got, vec![1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0]);
        assert!(sconv_cw4_bf16_to_fp32_tap_major(&bytes[..4], 2).is_err());
    }

    #[test]
    fn moe_and_dense_path_matrix() {
        assert_eq!(
            moe_path_for(0, QuantMode::Strict, 1, false),
            MoePath::DecodeNvfp4
        );
        assert_eq!(
            moe_path_for(19, QuantMode::Strict, 8, false),
            MoePath::DecodeNvfp4
        );
        assert_eq!(
            moe_path_for(20, QuantMode::Strict, 8, false),
            MoePath::DecodeMxfp8
        );
        assert_eq!(
            moe_path_for(23, QuantMode::Strict, 8, false),
            MoePath::DecodeMxfp8
        );
        assert_eq!(
            moe_path_for(23, QuantMode::SparkFullNvfp4, 8, false),
            MoePath::DecodeNvfp4
        );
        assert_eq!(
            moe_path_for(20, QuantMode::Strict, 2048, true),
            MoePath::GroupedMxfp8
        );
        assert_eq!(
            moe_path_for(3, QuantMode::Strict, 64, false),
            MoePath::GroupedNvfp4
        );
        assert_eq!(
            moe_path_for(3, QuantMode::Strict, 4, true),
            MoePath::DecodeNvfp4
        );
        assert_eq!(
            dense_path_for(QuantMode::Strict, 8, false),
            DensePath::Bf16Gemv
        );
        assert_eq!(
            dense_path_for(QuantMode::Strict, 2048, true),
            DensePath::Bf16TensorCore
        );
        assert_eq!(
            dense_path_for(QuantMode::Strict, 64, false),
            DensePath::Bf16TensorCore
        );
        assert_eq!(
            dense_path_for(QuantMode::SparkFullNvfp4, 4, false),
            DensePath::Nvfp4Gemv
        );
        assert_eq!(
            dense_path_for(QuantMode::SparkFullNvfp4, 8, false),
            DensePath::Nvfp4Gemv
        );
        assert_eq!(
            dense_path_for(QuantMode::SparkFullNvfp4, 2048, true),
            DensePath::Nvfp4TensorCore
        );
        assert_eq!(
            dense_path_for(QuantMode::SparkFullNvfp4, 64, false),
            DensePath::Nvfp4TensorCore
        );
    }

    #[test]
    fn sconv_and_swa_offsets_do_not_overlap() {
        let mut ranges = Vec::new();
        for v in 0..NUM_VISITS {
            for k in SconvKindIdx::ALL {
                for slot in [0usize, 1, 63] {
                    let off = sconv_offset(v, k, slot, 64);
                    ranges.push((off, off + k.bytes()));
                }
            }
        }
        ranges.sort();
        for w in ranges.windows(2) {
            assert!(w[0].1 <= w[1].0, "sconv ranges overlap: {:?} {:?}", w[0], w[1]);
        }
        assert_eq!(sconv_slab_bytes(64), 3_833_856 * 64);
        assert_eq!(
            swa_offset_elems(1, 64) - swa_offset_elems(0, 64),
            2 * 64 * SWA_RING_ELEMS
        );
        assert_eq!(
            swa_v_offset_elems(0, 64) - swa_offset_elems(0, 64),
            64 * SWA_RING_ELEMS
        );
        let mut swa_ranges = Vec::new();
        for v in 0..NUM_LOCAL_VISITS {
            for off in [swa_offset_elems(v, 64), swa_v_offset_elems(v, 64)] {
                for slot in [0usize, 1, 63] {
                    let lo = off + slot * SWA_RING_ELEMS;
                    swa_ranges.push((lo, lo + SWA_RING_ELEMS));
                }
            }
        }
        swa_ranges.sort();
        for w in swa_ranges.windows(2) {
            assert!(w[0].1 <= w[1].0, "SWA K/V ranges overlap: {:?} {:?}", w[0], w[1]);
        }
        assert_eq!(pages_for_tokens(0), 0);
        assert_eq!(pages_for_tokens(16), 1);
        assert_eq!(pages_for_tokens(17), 2);
    }

    #[test]
    fn nvfp4_swizzle_index_matches_weights_swizzle() {
        for &m in &[16usize, 128, 256] {
            for &k in &[2304usize, 3072] {
                let scale_cols = k / 16;
                let scales: Vec<u8> = (0..m * scale_cols)
                    .map(|i| ((i * 37 + 11) % 251 + 1) as u8)
                    .collect();
                let want = inkling2_weights::swizzle_nvfp4_scales_128x4(&scales, m, scale_cols)
                    .unwrap();
                let (padded_rows, padded_cols) = nvfp4_swizzled_padded_dims(m, scale_cols);
                assert_eq!(want.len(), padded_rows * padded_cols, "M={m} K={k}");
                let mut got = vec![0u8; padded_rows * padded_cols];
                for r in 0..m {
                    for c in 0..scale_cols {
                        let idx = nvfp4_swizzle_128x4_index(r, c, scale_cols);
                        assert_eq!(got[idx], 0, "index collision at M={m} K={k}");
                        got[idx] = scales[r * scale_cols + c];
                    }
                }
                assert_eq!(got, want, "swizzle mismatch at M={m} K={k}");
            }
        }
        assert_eq!(NVFP4_ACT_INV_GLOBAL_SCALE, 16.0);
        assert_eq!(NVFP4_ACT_GLOBAL_SCALE, 0.0625);
        assert_eq!(168.0f32 * NVFP4_ACT_INV_GLOBAL_SCALE / 6.0, 448.0);
        assert_eq!(fp4_act_scales_bytes_for(16, 3072), 128 * 192);
        assert_eq!(fp4_act_packed_bytes_for(256, 3072), 256 * 1536);
    }

    #[test]
    fn fp4_gemm_chunks_cover_wide_rows_with_gemv_tail() {
        let chunk = |offset: usize, rows: usize| Fp4GemmChunk { offset, rows };
        assert_eq!(fp4_gemm_chunks(8), Vec::new());
        assert_eq!(fp4_gemm_chunks(9), Vec::new());
        assert_eq!(fp4_gemm_chunks(16), vec![chunk(0, 16)]);
        assert_eq!(fp4_gemm_chunks(17), vec![chunk(0, 16)]);
        assert_eq!(fp4_gemm_chunks(256), vec![chunk(0, 256)]);
        assert_eq!(fp4_gemm_chunks(257), vec![chunk(0, 256)]);
        assert_eq!(
            fp4_gemm_chunks(300),
            vec![chunk(0, 256), chunk(256, 32)]
        );
        assert_eq!(fp4_gemm_chunks(2048).len(), 8);
        for rows in [0usize, 1, 8, 9, 15, 16, 17, 31, 255, 256, 257, 300, 2048] {
            let covered: usize = fp4_gemm_chunks(rows).iter().map(|c| c.rows).sum();
            assert_eq!(
                covered + fp4_gemm_tail_rows(rows),
                rows,
                "rows={rows} must partition into GEMM chunks plus tail"
            );
            for c in fp4_gemm_chunks(rows) {
                assert!(c.rows >= 16 && c.rows % 16 == 0, "chunk {c:?} rows={rows}");
                assert!(c.rows <= FP4_ACT_CHUNK_ROWS, "chunk {c:?} rows={rows}");
            }
        }
        assert_eq!(fp4_gemm_tail_rows(8), 8);
        assert_eq!(fp4_gemm_tail_rows(17), 1);
        assert_eq!(fp4_gemm_tail_rows(300), 12);
        assert_eq!(fp4_gemm_tail_rows(2048), 0);
    }

    #[test]
    fn vision_pos_arrays_row_major() {
        let (y, x) = vision_pos_arrays(2, 3);
        assert_eq!(y, vec![0, 0, 0, 1, 1, 1]);
        assert_eq!(x, vec![0, 1, 2, 0, 1, 2]);
    }

    #[test]
    fn lm_head_row_range_prefill_vs_decode() {
        assert_eq!(lm_head_row_range(0, true), (0, 0));
        assert_eq!(lm_head_row_range(2048, true), (2047, 1));
        assert_eq!(lm_head_row_range(1, true), (0, 1));
        assert_eq!(lm_head_row_range(2048, false), (0, 2048));
        assert_eq!(lm_head_row_range(8, false), (0, 8));
    }
}
