use std::ffi::c_void;
use std::sync::atomic::Ordering;

use anyhow::{Result, anyhow, bail};
use qwen4_core::{
    HC_COUNT, HC_LOWRANK, HIDDEN_SIZE, KvCacheDType,
    NUM_EXPERTS, VOCAB_SIZE,
};
use qwen4_kernels::{
    CapturedGraph, CudaBackend, CudaFunction, DeviceBuffer,
};
use tracing::{info, warn};

use super::*;
use super::config_and_types::*;
use super::config_and_types::cuda_reexports::*;
use super::scheduler::*;
use super::prefix_and_caches::*;
use super::spec_and_grammar::*;
use super::spec_and_grammar::cuda_reexports::*;
use super::qsa::*;
use super::qsa::cuda_reexports::*;


/// Launches V25 kernel `idx` of [`V25_KERNEL_ABI`] (PDL when enabled: every V25 kernel opens
/// with `pdl_wait_primary()`).
pub(in crate::gpu_engine) fn launch_v25(
    k: &Kernels,
    idx: usize,
    dims: LaunchDims,
    stream: *mut c_void,
    use_pdl: bool,
    args: &mut [*mut c_void],
) -> Result<()> {
    let (name, n_args) = V25_KERNEL_ABI[idx];
    let Some(func) = k.v25_multi_slot[idx].as_ref() else {
        bail!("concurrent speculative decode needs V25 kernel `{name}`");
    };
    if args.len() != n_args {
        bail!("`{name}` takes {n_args} arguments, got {}", args.len());
    }
    // SAFETY: Every caller builds `args` from the exact parameter list of `name` in
    // `qwen4_sm120_pro6000_dflash2.cuh` / `qwen4_sm120_pro6000_verify.cuh` (count checked
    // against `V25_KERNEL_ABI` above), with device pointers sized for the launch grid.
    unsafe { launch_pdl_if_supported(func, dims.0, dims.1, 0, stream, use_pdl, args) }
}


/// Launches V26 kernel `idx` of [`V26_KERNEL_ABI`] (PDL when enabled: every V26 kernel opens
/// with `pdl_wait_primary()`).
pub(in crate::gpu_engine) fn launch_v26(
    k: &Kernels,
    idx: usize,
    dims: LaunchDims,
    stream: *mut c_void,
    use_pdl: bool,
    args: &mut [*mut c_void],
) -> Result<()> {
    let (name, n_args) = V26_KERNEL_ABI[idx];
    let Some(func) = k.v26[idx].as_ref() else {
        bail!("missing V26 kernel `{name}`");
    };
    if args.len() != n_args {
        bail!("`{name}` takes {n_args} arguments, got {}", args.len());
    }
    // SAFETY: Every caller builds `args` from the exact parameter list of `name` in
    // `qwen4_sm120_prefill_v26.cuh` (count checked against `V26_KERNEL_ABI` above), with
    // device pointers sized for the launch grid.
    unsafe { launch_pdl_if_supported(func, dims.0, dims.1, 0, stream, use_pdl, args) }
}


/// Launches V27 kernel `idx` of [`V27_KERNEL_ABI`] (PDL when enabled).
pub(in crate::gpu_engine) fn launch_v27(
    k: &Kernels,
    idx: usize,
    dims: LaunchDims,
    stream: *mut c_void,
    use_pdl: bool,
    args: &mut [*mut c_void],
) -> Result<()> {
    let (name, n_args) = V27_KERNEL_ABI[idx];
    let Some(func) = k.v27[idx].as_ref() else {
        bail!("missing V27 kernel `{name}`");
    };
    if args.len() != n_args {
        bail!("`{name}` takes {n_args} arguments, got {}", args.len());
    }
    // SAFETY: Every caller builds `args` from the exact parameter list of `name` in
    // `qwen4_sm120_v27_lmhead_gdn.cuh` (count checked against `V27_KERNEL_ABI` above), with
    // device pointers sized for the launch grid.
    unsafe { launch_pdl_if_supported(func, dims.0, dims.1, 0, stream, use_pdl, args) }
}


/// Launches V28 kernel `idx` of [`V28_KERNEL_ABI`] (PDL when enabled: every V28 kernel opens
/// with `pdl_wait_primary()`).
/// Launches V29 kernel `idx` of [`V29_KERNEL_ABI`] (PDL when enabled: every V29 kernel opens
/// with `pdl_wait_primary` or touches no predecessor output before it).
pub(in crate::gpu_engine) fn launch_v29(
    k: &Kernels,
    idx: usize,
    dims: LaunchDims,
    stream: *mut c_void,
    use_pdl: bool,
    args: &mut [*mut c_void],
) -> Result<()> {
    let (name, n_args) = V29_KERNEL_ABI[idx];
    let Some(func) = k.v29[idx].as_ref() else {
        bail!("missing V29 kernel `{name}`");
    };
    if args.len() != n_args {
        bail!("`{name}` takes {n_args} arguments, got {}", args.len());
    }
    // SAFETY: Every caller builds `args` from the exact parameter list of `name` in
    // `qwen4_sm120_v29.cuh` (count checked against `V29_KERNEL_ABI` above), with device
    // pointers sized for the launch grid.
    unsafe { launch_pdl_if_supported(func, dims.0, dims.1, 0, stream, use_pdl, args) }
}


pub(in crate::gpu_engine) fn launch_v28(
    k: &Kernels,
    idx: usize,
    dims: LaunchDims,
    stream: *mut c_void,
    use_pdl: bool,
    args: &mut [*mut c_void],
) -> Result<()> {
    let (name, n_args) = V28_KERNEL_ABI[idx];
    let Some(func) = k.v28[idx].as_ref() else {
        bail!("missing V28 kernel `{name}`");
    };
    if args.len() != n_args {
        bail!("`{name}` takes {n_args} arguments, got {}", args.len());
    }
    // SAFETY: Every caller builds `args` from the exact parameter list of `name` in
    // `qwen4_sm120_v28_decode.cuh` / `qwen4_sm120_v28_prefill.cuh` (count checked against
    // `V28_KERNEL_ABI` above), with device pointers sized for the launch grid.
    unsafe { launch_pdl_if_supported(func, dims.0, dims.1, 0, stream, use_pdl, args) }
}


pub(in crate::gpu_engine) fn launch_v30(
    k: &Kernels,
    idx: usize,
    dims: LaunchDims,
    stream: *mut c_void,
    use_pdl: bool,
    args: &mut [*mut c_void],
) -> Result<()> {
    let (name, n_args) = V30_KERNEL_ABI[idx];
    let Some(func) = k.v30[idx].as_ref() else {
        bail!("missing V30 kernel `{name}`");
    };
    if args.len() != n_args {
        bail!("`{name}` takes {n_args} arguments, got {}", args.len());
    }
    // SAFETY: Every caller builds `args` from the exact parameter list of `name` in
    // `qwen4_sm120_v30.cuh` (count checked against `V30_KERNEL_ABI` above), with device
    // pointers sized for the launch grid.
    unsafe { launch_pdl_if_supported(func, dims.0, dims.1, 0, stream, use_pdl, args) }
}


pub(in crate::gpu_engine) fn launch_v31(
    k: &Kernels,
    idx: usize,
    dims: LaunchDims,
    stream: *mut c_void,
    use_pdl: bool,
    args: &mut [*mut c_void],
) -> Result<()> {
    let (name, n_args) = V31_KERNEL_ABI[idx];
    let Some(func) = k.v31[idx].as_ref() else {
        bail!("missing V31 kernel `{name}`");
    };
    if args.len() != n_args {
        bail!("`{name}` takes {n_args} arguments, got {}", args.len());
    }
    // SAFETY: Every caller builds `args` from the exact parameter list of `name` in
    // `qwen4_sm120_v31.cuh` (count checked against `V31_KERNEL_ABI` above), with device
    // pointers sized for the launch grid.
    unsafe { launch_pdl_if_supported(func, dims.0, dims.1, 0, stream, use_pdl, args) }
}

/// Launches V34 kernel `idx` of [`V34_KERNEL_ABI`] (PDL when enabled).
pub(in crate::gpu_engine) fn launch_v34(
    k: &Kernels,
    idx: usize,
    dims: LaunchDims,
    stream: *mut c_void,
    use_pdl: bool,
    args: &mut [*mut c_void],
) -> Result<()> {
    let (name, n_args) = V34_KERNEL_ABI[idx];
    let Some(func) = k.v34[idx].as_ref() else {
        bail!("missing V34 kernel `{name}`");
    };
    if args.len() != n_args {
        bail!("`{name}` takes {n_args} arguments, got {}", args.len());
    }
    // SAFETY: Every caller builds `args` from the exact parameter list of `name` in
    // `qwen4_sm120_v34.cuh` (count checked against `V34_KERNEL_ABI` above).
    unsafe { launch_pdl_if_supported(func, dims.0, dims.1, 0, stream, use_pdl, args) }
}


/// `nvfp4_quantize_rows_v26_sm120` of `rows` F32 (`src_bf16 == 0`) or BF16 rows of width `k`
/// into `(packed, scales, row_gs)`.
pub(in crate::gpu_engine) fn launch_v26_quantize_rows(
    ctx: &DenseCtx<'_>,
    (src_f32, src_bf16): (u64, u64),
    (packed, scales, row_gs): (u64, u64, u64),
    rows: usize,
    k: usize,
) -> Result<()> {
    let (mut p_f32, mut p_bf16) = (src_f32, src_bf16);
    let (mut p_pk, mut p_sc, mut p_gs) = (packed, scales, row_gs);
    let (mut n_rows, mut k_arg) = (rows as i32, k as i32);
    launch_v26(
        ctx.k,
        V26_NVFP4_QUANTIZE_ROWS,
        (((rows as u32).div_ceil(4), 1, 1), (128, 1, 1)),
        ctx.stream,
        ctx.use_pdl,
        &mut kernel_args![p_f32, p_bf16, p_pk, p_sc, p_gs, n_rows, k_arg],
    )
}

/// V25 GDN verify core for `C` slots x `K` rows: causal conv1d + SiLU from each slot's
/// read-only conv state (history logged for the rollback), then the ping-pong recurrence from
/// the live SSM bank into the alt bank with the fused RMSNorm + SiLU(z) gate into
/// `s.attn_out`. Returns the FP16 copy of the gated output when written.
pub(in crate::gpu_engine) fn dispatch_gdn_verify_multi_slot(
    ctx: &DenseCtx<'_>,
    la: &LinearAttnGpu,
    s: &ScratchGpu,
    v: GdnVerifyLayer,
    b: i32,
) -> Result<Option<u64>> {
    let (c_u, rows) = (v.c as u32, v.c * v.k);
    if rows != b {
        bail!("GDN verify layer covers {rows} rows, the forward runs {b}");
    }
    let mut p_raw = s.qkv_buf.device_ptr();
    let mut p_cw = la.conv1d_w.device_ptr();
    let mut p_cs = v.conv_ptr_table;
    // Post-conv rows go to `s.hc_up` (`[B, 8192]` F32, free during GDN attention).
    let mut p_qkv = s.hc_up.device_ptr();
    let mut p_hist = v.conv_hist;
    let (mut c_a, mut k_a) = (v.c, v.k);
    launch_v25(
        ctx.k,
        V25_GDN_CONV,
        ((32, c_u, 1), (256, 1, 1)),
        ctx.stream,
        ctx.use_pdl,
        &mut kernel_args![p_raw, p_cw, p_cs, p_qkv, p_hist, c_a, k_a],
    )?;
    let out_fp16 = can_use_gdn_rmsnorm_silu_gate_fp16(ctx.use_sm120, b, true)
        .then(|| s.x_bf16_tmp.device_ptr());
    let mut p_a = s.a_buf.device_ptr();
    let mut p_b = s.b_buf.device_ptr();
    let mut p_alog = la.a_log.device_ptr();
    let mut p_dt = la.dt_bias.device_ptr();
    let mut p_in = v.ssm_live_table;
    let mut p_out_tbl = v.ssm_alt_table;
    let mut p_rawo = s.attn_out.device_ptr();
    let mut p_rkv = v.replay_kv;
    let mut p_rgb = v.replay_gb;
    let mut p_z = s.z_buf.device_ptr();
    let mut p_nw = la.norm.device_ptr();
    let mut p_out = s.attn_out.device_ptr();
    let mut p_out16 = out_fp16.unwrap_or(0);
    let mut p_done = v.head_done;
    let mut steps = v.max_log_steps;
    if let Some(def) = v.deferred
        && ctx.k.v34[V34_GDN_VERIFY_DEFERRED_REPLAY].is_some()
    {
        let mut p_pkv = def.prev_replay_kv_table;
        let mut p_pgb = def.prev_replay_gb_table;
        let mut p_padv = def.prev_adv;
        let mut p_okv = def.out_replay_kv_table;
        let mut p_ogb = def.out_replay_gb_table;
        let mut def_args = kernel_args![
            p_qkv, p_a, p_b, p_alog, p_dt, p_in, p_out_tbl, p_pkv, p_pgb, p_padv,
            p_okv, p_ogb, p_z, p_nw, p_out, p_out16, p_done, c_a, k_a, steps
        ];
        if ctx.sm_grid.sm_count >= 120
            && let Some(c4_fn) = ctx.k.gdn_verify_deferred_replay_cluster4_rtx5090_sm120a.as_ref()
        {
            // Always-deferred single-bank mode on wide-SM discrete GPUs: when K <= replay
            // capacity, skip the unused `out_head` DRAM write (`p_out_tbl = 0`, saving
            // 1.92 GiB/round at C=64!) and let `finish_round_always_deferred` advance
            // `pending_adv` in place without flipping `ssm_bank`.
            if k_a <= super::CONCURRENT_SPEC_REPLAY_ROWS as i32 {
                p_out_tbl = 0;
                def_args[6] = (&mut p_out_tbl as *mut u64).cast();
            }
            // SAFETY: `gdn_verify_deferred_replay_cluster4_rtx5090_sm120a` has the exact
            // 20-arg ABI of V34_GDN_VERIFY_DEFERRED_REPLAY with `__cluster_dims__(1, 4, 1)`,
            // Grid `(32, 4, C)`, Block `(256, 1, 1)` (64B full-sector coalesced loads/stores
            // + Blackwell DSMEM RMSNorm, zero threadfence/atomics).
            unsafe {
                launch_pdl_if_supported(
                    c4_fn,
                    (32, 4, c_u),
                    (256, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut def_args,
                )?;
            }
        } else {
            launch_v34(
                ctx.k,
                V34_GDN_VERIFY_DEFERRED_REPLAY,
                ((32, 8, c_u), (128, 1, 1)),
                ctx.stream,
                ctx.use_pdl,
                &mut def_args,
            )?;
        }
        return Ok(out_fp16);
    }
    // `raw_out` aliases `out` (allowed: each element is read then written by one thread).
    let mut gdn_args = kernel_args![
        p_qkv, p_a, p_b, p_alog, p_dt, p_in, p_out_tbl, p_rawo, p_rkv, p_rgb, p_z, p_nw,
        p_out, p_out16, p_done, c_a, k_a, steps
    ];
    if let Some(v33_fn) = ctx.k.gdn_verify_pingpong_multi_slot_v33_sm120.as_ref() {
        // SAFETY: `gdn_verify_pingpong_multi_slot_v33_sm120` has the exact 18-arg ABI of V25
        // with 8 full-sector (16-BF16 = 32 B) column tiles instead of 16 half-sector tiles.
        unsafe {
            launch_pdl_if_supported(
                v33_fn,
                (32, 8, c_u),
                (128, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut gdn_args,
            )?;
        }
    } else {
        launch_v25(
            ctx.k,
            V25_GDN_PINGPONG,
            ((32, 16, c_u), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut gdn_args,
        )?;
    }
    Ok(out_fp16)
}

/// V25 full-attention verify core for `C` slots x `K` rows: Q/K norm + mRoPE + FP8 K/V
/// scatter of all `K` rows into each slot's pages (positions `seq_lens[c] + k`), then causal
/// paged attention into `s.attn_out` (`[C * K, 4096]` F32): gated in one pass with one split,
/// or `v.splits` split-KV partials merged and gated by `full_attn_splitkv_reduce_fp16_d256`.
pub(in crate::gpu_engine) fn dispatch_paged_attn_verify_multi_slot(
    ctx: &DenseCtx<'_>,
    fa: &FullAttnGpu,
    s: &ScratchGpu,
    v: AttnVerifyLayer,
    b: i32,
) -> Result<Option<u64>> {
    if v.c * v.k != b {
        bail!("attention verify layer covers {} rows, the forward runs {b}", v.c * v.k);
    }
    let mut p_qg = s.qkv_buf.device_ptr();
    let mut p_k = s.k_buf.device_ptr();
    let mut p_v = s.v_buf.device_ptr();
    let mut p_qn = fa.q_norm.device_ptr();
    let mut p_kn = fa.k_norm.device_ptr();
    let mut p_pt = s.pos_t.device_ptr();
    let mut p_ph = s.pos_h.device_ptr();
    let mut p_pw = s.pos_w.device_ptr();
    let mut p_table = v.page_tables;
    let mut p_lens = v.seq_lens;
    let mut p_qrot = s.q_rot_buf.device_ptr();
    let mut p_gate = s.gate_buf.device_ptr();
    let mut p_kp = v.k_pages;
    let mut p_ks = v.k_scales;
    let mut p_vp = v.v_pages;
    let mut p_vs = v.v_scales;
    let mut max_pages = v.max_pages_per_seq;
    let mut page_shift = qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS.trailing_zeros() as i32;
    let (mut c_a, mut k_a) = (v.c, v.k);
    launch_v25(
        ctx.k,
        V25_FULL_ATTN_PREP,
        ((16, b as u32, 1), (256, 1, 1)),
        ctx.stream,
        ctx.use_pdl,
        &mut kernel_args![
            p_qg, p_k, p_v, p_qn, p_kn, p_pt, p_ph, p_pw, p_table, p_lens, p_qrot, p_gate, p_kp,
            p_ks, p_vp, p_vs, max_pages, page_shift, c_a, k_a
        ],
    )?;
    let mut p_out = s.attn_out.device_ptr();
    let want_out16 = should_use_paged_multi_slot_out16(ctx.use_sm120);
    let out16_ptr = want_out16.then(|| s.x_bf16_tmp.device_ptr());
    let mut p_out16 = if v.splits == 1 { out16_ptr.unwrap_or(0) } else { 0u64 };
    let (mut p_po, mut p_pm, mut p_pl) = if v.splits > 1 {
        (v.partial_out, v.partial_m, v.partial_l)
    } else {
        (0, 0, 0)
    };
    if let Some(qsa) = ctx.qsa.as_ref().filter(|q| q.sparse)
        && ctx.k.has_v26_qsa_verify()
    {
        if v.c > 64 {
            bail!("V26/V34 QSA sparse verify supports at most 64 slots, got c={}", v.c);
        }
        let mut p_sel = qsa.selected;
        let mut p_nsel = qsa.num_selected;
        if v.splits > 1 && ctx.k.v34[V34_QSA_SPARSE_VERIFY_SPLITK].is_some() {
            let mut ns_arg = v.splits as i32;
            let pairs = (v.k as u32).div_ceil(2);
            launch_v34(
                ctx.k,
                V34_QSA_SPARSE_VERIFY_SPLITK,
                ((2, v.splits, v.c as u32 * pairs), (128, 1, 1)),
                ctx.stream,
                ctx.use_pdl,
                &mut kernel_args![
                    p_qrot, p_gate, p_kp, p_ks, p_vp, p_vs, p_table, p_lens, p_sel, p_nsel,
                    p_out, p_out16, p_po, p_pm, p_pl, max_pages, page_shift, c_a, k_a, ns_arg
                ],
            )?;
        } else {
            launch_v26(
                ctx.k,
                V26_QSA_SPARSE_VERIFY,
                ((2, b as u32, 1), (128, 1, 1)),
                ctx.stream,
                ctx.use_pdl,
                &mut kernel_args![
                    p_qrot, p_gate, p_kp, p_ks, p_vp, p_vs, p_table, p_lens, p_sel, p_nsel,
                    p_out, p_out16, max_pages, page_shift, c_a, k_a
                ],
            )?;
            return Ok(out16_ptr);
        }
    } else if super::should_use_v34_paged_verify_pack4(
        v.k,
        ctx.k.v34[V34_PAGED_VERIFY_PACK4].is_some(),
    ) {
        let quads = (v.k as u32).div_ceil(4);
        launch_v34(
            ctx.k,
            V34_PAGED_VERIFY_PACK4,
            ((2, v.splits, v.c as u32 * quads), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_qrot, p_gate, p_kp, p_ks, p_vp, p_vs, p_table, p_lens, p_out, p_out16, p_po,
                p_pm, p_pl, max_pages, page_shift, c_a, k_a
            ],
        )?;
    } else {
        let pairs = (v.k as u32).div_ceil(2);
        launch_v25(
            ctx.k,
            V25_FULL_ATTN_VERIFY,
            ((2, v.splits, v.c as u32 * pairs), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_qrot, p_gate, p_kp, p_ks, p_vp, p_vs, p_table, p_lens, p_out, p_out16, p_po,
                p_pm, p_pl, max_pages, page_shift, c_a, k_a
            ],
        )?;
    }
    if v.splits == 1 {
        return Ok(out16_ptr);
    }
    let Some(reduce_fn) = ctx.k.full_attn_splitkv_reduce_fp16_d256.as_ref() else {
        bail!("split-KV verify attention needs `full_attn_splitkv_reduce_fp16_d256`");
    };
    let mut n_splits = v.splits as i32;
    let mut rows = b;
    let mut p_red_out16 = out16_ptr.unwrap_or(0);
    let fp16x_o_proj_ready = matches!(
        fa.o_proj,
        DenseWeight::Nvfp4 { n, k, .. }
            if select_nvfp4_fp16x_gemv_kernel(ctx.use_sm120, b, n, k, ctx.k.fp16x_caps()).is_some()
    );
    let mut p_red_out = if super::should_omit_splitkv_fp32_out(
        ctx.use_sm120,
        b,
        ctx.cublaslt_min_b,
        ctx.cublaslt_nvfp4.is_some(),
        p_red_out16 != 0,
        full_attn_bf16_nvfp4_ready(ctx, fa, b).is_some(),
        fp16x_o_proj_ready,
    ) {
        0u64
    } else {
        p_out
    };
    // SAFETY: Kernel arguments match `full_attn_splitkv_reduce_fp16_d256` (8 args): merges
    // `[B, 16, splits, 256]` partials with gate and writes FP16 `out16` (and nullable FP32 `out`).
    unsafe {
        let mut args: [*mut c_void; 8] =
            kernel_args![p_po, p_pm, p_pl, p_gate, p_red_out, p_red_out16, n_splits, rows];
        launch_pdl_if_supported(reduce_fn, (16, b as u32, 1), (256, 1, 1), 0, ctx.stream, ctx.use_pdl, &mut args)?;
    }
    Ok(out16_ptr)
}

/// Device buffers and switches for the optional V13 decode kernels.
#[derive(Clone, Copy, Default)]
pub(in crate::gpu_engine) struct V13LaunchCtx {
    /// Base of the `[40, 256]` `u32` MoE routing histogram, `0` when histograms are off.
    pub(in crate::gpu_engine) moe_hist_base: u64,
    /// Expert-major scratch, `None` when the expert-major kernels are absent.
    pub(in crate::gpu_engine) expert_major: Option<ExpertMajorScratchPtrs>,
    pub(in crate::gpu_engine) expert_major_env: Option<bool>,
    /// `QWEN4_V15_MOE` (default on): V15 expert-major gate/up + down when loaded.
    pub(in crate::gpu_engine) v15_moe: bool,
    /// `QWEN4_V16_MOE_BF16_SLOT` (default on): V16 BF16-slot down + reduce under V15.
    pub(in crate::gpu_engine) v16_moe_bf16_slot: bool,
}

#[derive(Clone, Copy)]
pub(in crate::gpu_engine) struct ExpertMajorScratchPtrs {
    pub(in crate::gpu_engine) num_active: u64,
    pub(in crate::gpu_engine) active_experts: u64,
    pub(in crate::gpu_engine) group_offsets: u64,
    pub(in crate::gpu_engine) group_entries: u64,
    /// `[16, 8, 2048]` f32 per-slot partials.
    pub(in crate::gpu_engine) slot_out: u64,
}

/// Owns the expert-major scratch (`~1.0 MiB`): `num_active [1]`, `active_experts [128]`,
/// `group_offsets [129]`, `group_entries [128]` (i32) and `slot_out [16, 8, 2048]` (f32).
pub(in crate::gpu_engine) struct ExpertMajorScratch {
    pub(in crate::gpu_engine) groups: DeviceBuffer,
    pub(in crate::gpu_engine) slot_out: DeviceBuffer,
}

impl ExpertMajorScratch {
    pub(in crate::gpu_engine) const GROUP_I32S: usize = 1 + 128 + 129 + 128;

    pub(in crate::gpu_engine) fn new(backend: &CudaBackend) -> Result<Self> {
        Ok(Self {
            groups: backend.alloc_device_bytes(Self::GROUP_I32S * 4)?,
            slot_out: backend.alloc_device_bytes(16 * 8 * HIDDEN_SIZE * 4)?,
        })
    }

    pub(in crate::gpu_engine) fn ptrs(&self) -> ExpertMajorScratchPtrs {
        let base = self.groups.device_ptr();
        ExpertMajorScratchPtrs {
            num_active: base,
            active_experts: base + 4,
            group_offsets: base + 4 * (1 + 128),
            group_entries: base + 4 * (1 + 128 + 129),
            slot_out: self.slot_out.device_ptr(),
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu_engine) struct PreQuantNvfp4 {
    pub(in crate::gpu_engine) b_gemm: i32,
    pub(in crate::gpu_engine) k: i32,
    pub(in crate::gpu_engine) act_ts: f32,
}

/// Converts `[total_elems]` FP32 activations into FP16 at `dst_fp16` using `f32_to_fp16_vec`
/// with Blackwell PDL enabled. Returns `Ok(true)` if the conversion ran, `Ok(false)` if
/// `sm_120a` FP16x kernels are unavailable.
pub(in crate::gpu_engine) fn launch_f32_to_fp16(
    ctx: &DenseCtx<'_>,
    src_f32: u64,
    dst_fp16: u64,
    total_elems: i32,
) -> Result<bool> {
    if !ctx.use_sm120 || total_elems <= 0 {
        return Ok(false);
    }
    let Some(ref conv_fn) = ctx.k.f32_to_fp16_vec else {
        return Ok(false);
    };
    let mut p_src = src_f32;
    let mut p_dst = dst_fp16;
    let mut tot = total_elems;
    let (grid, block) =
        super::f32_to_fp16_launch_dims(total_elems, ctx.sm_count, ctx.unified_memory);
    // SAFETY: Kernel arguments match `f32_to_fp16_vec` (3 args).
    unsafe {
        let mut args: [*mut c_void; 3] = [
            (&mut p_src as *mut u64).cast(),
            (&mut p_dst as *mut u64).cast(),
            (&mut tot as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            conv_fn,
            grid,
            block,
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(true)
}

/// Launches the appropriate pre-converted `X_fp16` `sm_120a` NVFP4 GEMV kernel (`B = 1..=4`)
/// with ZERO `cuMemsetD8Async`, ZERO `atomicAdd`, and PDL enabled. Returns `Ok(true)` if
/// dispatched, or `Ok(false)` if the weight or shape falls back to the legacy path.
pub(in crate::gpu_engine) fn launch_dense_nvfp4_fp16x(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_fp16_ptr: u64,
    y_ptr: u64,
    b: i32,
) -> Result<bool> {
    let DenseWeight::Nvfp4 {
        w: wbuf,
        scales,
        tensor_scale,
        n,
        k: kdim,
        ..
    } = w
    else {
        return Ok(false);
    };
    let Some(kind) =
        select_nvfp4_fp16x_gemv_kernel(ctx.use_sm120, b, *n, *kdim, ctx.k.fp16x_caps())
    else {
        return Ok(false);
    };

    let mut wp = wbuf.device_ptr();
    let mut sp = scales.device_ptr();
    let mut ts = *tensor_scale;
    let mut xp = x_fp16_ptr;
    let mut yp = y_ptr;
    let mut n_arg = *n;
    let mut k_arg = *kdim;
    let mut b_arg = b;

    if let Some(func) = ctx.k.hc_down_nvfp4_tc_splitk_v18_sm120.as_ref()
        && should_use_v18_hc_down(
            ctx.v18_tc,
            ctx.use_sm120,
            b,
            ctx.v17_tc_min_b,
            *n,
            *kdim,
            true,
        )
    {
        let mut p_partials = ctx.hc_low_partials;
        let mut p_done = ctx.hc_down_done;
        let mut args: [*mut c_void; 9] = [
            (&mut wp as *mut u64).cast(),
            (&mut sp as *mut u64).cast(),
            (&mut ts as *mut f32).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut yp as *mut u64).cast(),
            (&mut p_partials as *mut u64).cast(),
            (&mut p_done as *mut u64).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        let (grid, block) = v18_hc_down_splitk_launch(*n as usize);
        // SAFETY: Kernel arguments match `hc_down_nvfp4_tc_splitk_v18_sm120` (9 args, `K == 8192`
        // is compiled in): (W_u8, W_scale, tensor_scale, X_fp16, Y, partials_f32, done_u32, N,
        // B). `hc_low_partials` holds `[8, 8, HC_LOWRANK]` f32 and `hc_down_done` 16 u32.
        unsafe {
            launch_pdl_if_supported(func, grid, block, 0, ctx.stream, ctx.use_pdl, &mut args)?;
        }
        return Ok(true);
    }
    if let Some(func) = ctx.k.hc_down_nvfp4_k8192_b8_v17_sm120.as_ref()
        && should_use_v17_hc_down(ctx.v17_tc, ctx.use_sm120, b, *n, *kdim, true)
    {
        let mut args: [*mut c_void; 7] = [
            (&mut wp as *mut u64).cast(),
            (&mut sp as *mut u64).cast(),
            (&mut ts as *mut f32).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut yp as *mut u64).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        let (grid, block) = v17_hc_down_launch(*n as usize);
        // SAFETY: Kernel arguments match `hc_down_nvfp4_k8192_b8_v17_sm120` (7 args, `K == 8192`
        // is compiled in): (W_u8, W_scale, tensor_scale, X_fp16, Y, N, B).
        unsafe {
            launch_pdl_if_supported(func, grid, block, 0, ctx.stream, ctx.use_pdl, &mut args)?;
        }
        return Ok(true);
    }
    if let Some(func) = ctx.k.gemv_nvfp4_tc_b8_splitk_cluster4_rtx5090_sm120a.as_ref()
        && should_use_v36_tc_dense_splitk_cluster4(
            ctx.v17_gate(),
            ctx.use_sm120,
            ctx.sm_count,
            b,
            *n,
            *kdim,
            true,
        )
    {
        let mut args: [*mut c_void; 8] = [
            (&mut wp as *mut u64).cast(),
            (&mut sp as *mut u64).cast(),
            (&mut ts as *mut f32).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut yp as *mut u64).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        let (grid, block) = v36_tc_gemv_splitk_cluster4_launch(*n as usize);
        // SAFETY: Kernel arguments match `gemv_nvfp4_tc_b8_splitk_cluster4_rtx5090_sm120a`
        // (8 args, `__cluster_dims__(4, 1, 1)`): (W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, B).
        unsafe {
            launch_pdl_if_supported(func, grid, block, 0, ctx.stream, ctx.use_pdl, &mut args)?;
        }
        return Ok(true);
    }
    if let Some(func) = ctx.k.gemv_nvfp4_tc_b8_v17_sm120.as_ref()
        && should_use_v17_tc_dense(ctx.v17_gate(), ctx.use_sm120, b, *n, *kdim, true)
    {
        let mut args: [*mut c_void; 8] = [
            (&mut wp as *mut u64).cast(),
            (&mut sp as *mut u64).cast(),
            (&mut ts as *mut f32).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut yp as *mut u64).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        let (grid, block) = v17_tc_gemv_launch(*n as usize);
        // SAFETY: Kernel arguments match `gemv_nvfp4_tc_b8_v17_sm120` (8 args):
        // (W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, B).
        unsafe {
            launch_pdl_if_supported(func, grid, block, 0, ctx.stream, ctx.use_pdl, &mut args)?;
        }
        return Ok(true);
    }

    // SAFETY: Kernel arguments match `gemv_nvfp4_*_fp16x_*_sm120` verbatim.
    unsafe {
        match kind {
            Nvfp4Fp16xKernel::LmHeadB1 => {
                let func = ctx
                    .k
                    .gemv_nvfp4_lmhead_fp16x_b1_sm120
                    .as_ref()
                    .expect("verified by fp16x_caps");
                let mut args: [*mut c_void; 7] = [
                    (&mut wp as *mut u64).cast(),
                    (&mut sp as *mut u64).cast(),
                    (&mut ts as *mut f32).cast(),
                    (&mut xp as *mut u64).cast(),
                    (&mut yp as *mut u64).cast(),
                    (&mut n_arg as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    func,
                    ((n_arg as u32).div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            Nvfp4Fp16xKernel::SmallNB1 => {
                let func = ctx
                    .k
                    .gemv_nvfp4_fp16x_small_n_b1_sm120
                    .as_ref()
                    .expect("verified by fp16x_caps");
                let mut args: [*mut c_void; 7] = [
                    (&mut wp as *mut u64).cast(),
                    (&mut sp as *mut u64).cast(),
                    (&mut ts as *mut f32).cast(),
                    (&mut xp as *mut u64).cast(),
                    (&mut yp as *mut u64).cast(),
                    (&mut n_arg as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    func,
                    (n_arg as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            Nvfp4Fp16xKernel::SmallNBatched
                if should_use_v14_small_n_k8192_b8(
                    ctx.use_sm120,
                    k_arg,
                    b_arg,
                    ctx.k.gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120.is_some(),
                ) =>
            {
                let func = ctx
                    .k
                    .gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120
                    .as_ref()
                    .expect("verified by should_use_v14_small_n_k8192_b8");
                // SAFETY: Kernel arguments match `gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120`
                // (7 args, `K == 8192` is compiled in): (W_u8, W_scale, tensor_scale, X_fp16,
                // Y, N, B).
                let mut args: [*mut c_void; 7] = [
                    (&mut wp as *mut u64).cast(),
                    (&mut sp as *mut u64).cast(),
                    (&mut ts as *mut f32).cast(),
                    (&mut xp as *mut u64).cast(),
                    (&mut yp as *mut u64).cast(),
                    (&mut n_arg as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    func,
                    (n_arg as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            Nvfp4Fp16xKernel::SmallNBatched => {
                let func = if should_use_v10_small_n_b2(
                    b_arg,
                    ctx.k.gemv_nvfp4_fp16x_small_n_b2_sm120.is_some(),
                ) {
                    ctx.k
                        .gemv_nvfp4_fp16x_small_n_b2_sm120
                        .as_ref()
                        .expect("verified by should_use_v10_small_n_b2")
                } else if should_use_v11_small_n_b4(
                    b_arg,
                    ctx.k.gemv_nvfp4_fp16x_small_n_b4_sm120.is_some(),
                ) {
                    ctx.k
                        .gemv_nvfp4_fp16x_small_n_b4_sm120
                        .as_ref()
                        .expect("verified by should_use_v11_small_n_b4")
                } else {
                    ctx.k
                        .gemv_nvfp4_fp16x_small_n_batched_sm120
                        .as_ref()
                        .expect("verified by fp16x_caps")
                };
                let mut args: [*mut c_void; 8] = [
                    (&mut wp as *mut u64).cast(),
                    (&mut sp as *mut u64).cast(),
                    (&mut ts as *mut f32).cast(),
                    (&mut xp as *mut u64).cast(),
                    (&mut yp as *mut u64).cast(),
                    (&mut n_arg as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    func,
                    (n_arg as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            Nvfp4Fp16xKernel::B1
            | Nvfp4Fp16xKernel::B2
            | Nvfp4Fp16xKernel::B3
            | Nvfp4Fp16xKernel::B4Exact
            | Nvfp4Fp16xKernel::B5
            | Nvfp4Fp16xKernel::B6
            | Nvfp4Fp16xKernel::B8Exact => {
                let func = match kind {
                    Nvfp4Fp16xKernel::B1 => ctx.k.gemv_nvfp4_fp16x_b1_sm120.as_ref(),
                    Nvfp4Fp16xKernel::B2 => ctx.k.gemv_nvfp4_fp16x_b2_sm120.as_ref(),
                    Nvfp4Fp16xKernel::B3 => ctx.k.gemv_nvfp4_fp16x_b3_sm120.as_ref(),
                    Nvfp4Fp16xKernel::B4Exact => ctx.k.gemv_nvfp4_fp16x_b4_exact_sm120.as_ref(),
                    Nvfp4Fp16xKernel::B5 => ctx.k.gemv_nvfp4_fp16x_b5_sm120.as_ref(),
                    Nvfp4Fp16xKernel::B6 => ctx.k.gemv_nvfp4_fp16x_b6_sm120.as_ref(),
                    Nvfp4Fp16xKernel::B8Exact => ctx.k.gemv_nvfp4_fp16x_b8_exact_sm120.as_ref(),
                    _ => unreachable!(),
                }
                .expect("verified by fp16x_caps");
                let mut args: [*mut c_void; 7] = [
                    (&mut wp as *mut u64).cast(),
                    (&mut sp as *mut u64).cast(),
                    (&mut ts as *mut f32).cast(),
                    (&mut xp as *mut u64).cast(),
                    (&mut yp as *mut u64).cast(),
                    (&mut n_arg as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    func,
                    ((n_arg as u32).div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            Nvfp4Fp16xKernel::B4 | Nvfp4Fp16xKernel::B8 => {
                let func = match kind {
                    Nvfp4Fp16xKernel::B4 => ctx.k.gemv_nvfp4_fp16x_b4_sm120.as_ref(),
                    Nvfp4Fp16xKernel::B8 => ctx.k.gemv_nvfp4_fp16x_b8_sm120.as_ref(),
                    _ => unreachable!(),
                }
                .expect("verified by fp16x_caps");
                let mut args: [*mut c_void; 8] = [
                    (&mut wp as *mut u64).cast(),
                    (&mut sp as *mut u64).cast(),
                    (&mut ts as *mut f32).cast(),
                    (&mut xp as *mut u64).cast(),
                    (&mut yp as *mut u64).cast(),
                    (&mut n_arg as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    func,
                    ((n_arg as u32).div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
        }
    }
    Ok(true)
}

/// Pre-converts `x_f32_ptr` (`[b, kdim]`) into `ctx.x_bf16_tmp` ONCE when at least one dense
/// projection in `weights` can consume pre-converted `X_fp16` NVFP4 GEMV (`B = 1..=8`).
pub(in crate::gpu_engine) fn preconvert_x_fp16_for_weights(
    ctx: &DenseCtx<'_>,
    x_f32_ptr: u64,
    b: i32,
    weights: &[&DenseWeight],
) -> Result<Option<u64>> {
    if !(1..=MAX_DECODE_BATCH as i32).contains(&b) || !ctx.use_sm120 {
        return Ok(None);
    }
    let caps = ctx.k.fp16x_caps();
    let mut shared_k: Option<i32> = None;
    for w in weights {
        if let DenseWeight::Nvfp4 { n, k, .. } = w
            && select_nvfp4_fp16x_gemv_kernel(ctx.use_sm120, b, *n, *k, caps).is_some()
        {
            shared_k = Some(*k);
            break;
        }
    }
    let Some(kdim) = shared_k else {
        return Ok(None);
    };
    if launch_f32_to_fp16(ctx, x_f32_ptr, ctx.x_bf16_tmp, b * kdim)? {
        Ok(Some(ctx.x_bf16_tmp))
    } else {
        Ok(None)
    }
}

/// Quantizes `[b, k]` FP32 activations into `ctx.act_nvfp4_packed` / `ctx.act_nvfp4_scales`
/// padded to canonical `b_gemm = cublaslt_nvfp4_bucket_m(b)`.
pub(in crate::gpu_engine) fn launch_quantize_act_nvfp4(
    ctx: &DenseCtx<'_>,
    x_f32_ptr: u64,
    b: i32,
    b_gemm: i32,
    kdim: i32,
    mut act_ts: f32,
) -> Result<bool> {
    let k_blocks_padded = ((kdim as usize) / 16).div_ceil(4) * 4;
    let m_scales_padded = (b_gemm as usize).div_ceil(128) * 128;
    let packed_needed = (b_gemm as usize) * ((kdim as usize) / 2);
    let scales_needed = m_scales_padded * k_blocks_padded;
    if packed_needed > ctx.act_nvfp4_packed_bytes || scales_needed > ctx.act_nvfp4_scales_bytes
    {
        return Ok(false);
    }

    let mut p_src = x_f32_ptr;
    let mut p_dst_packed = ctx.act_nvfp4_packed;
    let mut p_dst_swz = ctx.act_nvfp4_scales;
    let mut b_arg = b;
    let mut m_pad_arg = b_gemm;
    let mut k_arg = kdim;

    if let Some(ref quant_pad_fn) = ctx.k.quantize_f32_to_nvfp4_block16_swizzled_padded {
        // SAFETY: Kernel arguments match `quantize_f32_to_nvfp4_block16_swizzled_padded` (7 args).
        unsafe {
            let mut q_args: [*mut c_void; 7] = [
                (&mut p_src as *mut u64).cast(),
                (&mut p_dst_packed as *mut u64).cast(),
                (&mut p_dst_swz as *mut u64).cast(),
                (&mut act_ts as *mut f32).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut m_pad_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
            ];
            let (q_grid, q_block) =
                quantize_f32_to_nvfp4_padded_launch_dims(b_arg, m_pad_arg, k_arg);
            launch_pdl_if_supported(
                quant_pad_fn,
                q_grid,
                q_block,
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut q_args,
            )?;
        }
        return Ok(true);
    }

    if b_gemm == b
        && let Some(ref quant_fn) = ctx.k.quantize_f32_to_nvfp4_block16_swizzled
    {
        // SAFETY: Kernel arguments match `quantize_f32_to_nvfp4_block16_swizzled` (6 args).
        unsafe {
            let mut q_args: [*mut c_void; 6] = [
                (&mut p_src as *mut u64).cast(),
                (&mut p_dst_packed as *mut u64).cast(),
                (&mut p_dst_swz as *mut u64).cast(),
                (&mut act_ts as *mut f32).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
            ];
            quant_fn.launch(
                (
                    (k_blocks_padded as u32).div_ceil(16),
                    m_scales_padded as u32,
                    1,
                ),
                (256, 1, 1),
                0,
                ctx.stream,
                &mut q_args,
            )?;
        }
        return Ok(true);
    }

    Ok(false)
}

/// Hoists prefill NVFP4 activation quantization ONCE for multiple sibling projections sharing
/// the same FP32 input tensor (`q/k/v`, `in_proj_qkv/z`, `shared_gate/up`, `ple key/value`).
pub(in crate::gpu_engine) fn prequantize_x_nvfp4(
    ctx: &DenseCtx<'_>,
    x_f32_ptr: u64,
    b: i32,
    weights: &[&DenseWeight],
) -> Result<Option<PreQuantNvfp4>> {
    if b < 9 {
        return Ok(None);
    }
    let Some(lt) = ctx.cublaslt_nvfp4 else {
        return Ok(None);
    };
    let b_gemm = cublaslt_nvfp4_bucket_m(b);
    if b_gemm > ctx.max_scratch_b {
        return Ok(None);
    }
    let mut eligible_k: Option<(i32, f32)> = None;
    for w in weights {
        if let DenseWeight::Nvfp4 {
            scales_128x4: Some(w_swz),
            tensor_scale,
            n,
            k,
            ..
        } = w
            && *k % 32 == 0
            && *n % 16 == 0
            && *k <= 8192
            && let Some((act_ts, _)) = nvfp4_prefill_act_tensor_scale(*tensor_scale)
            && lt
                .resolve_plan((*n, b_gemm, *k), w_swz.device_ptr(), ctx.act_nvfp4_scales)
                .is_some()
        {
            eligible_k = Some((*k, act_ts));
            break;
        }
    }
    let Some((kdim, act_ts)) = eligible_k else {
        return Ok(None);
    };
    if launch_quantize_act_nvfp4(ctx, x_f32_ptr, b, b_gemm, kdim, act_ts)? {
        Ok(Some(PreQuantNvfp4 {
            b_gemm,
            k: kdim,
            act_ts,
        }))
    } else {
        Ok(None)
    }
}

/// Launches the 8-warp `nvfp4_w4a4_small_n_v36_sm120` native W4A4 GEMM kernel.
pub(in crate::gpu_engine) fn launch_small_n_w4a4_v36(
    ctx: &DenseCtx<'_>,
    small_n_fn: &CudaFunction,
    (w_u8, w_sc, x_packed, x_scales, y_ptr): (u64, u64, u64, u64, u64),
    alpha: f32,
    (n, kdim, b): (i32, i32, i32),
) -> Result<()> {
    let mut p_wu8 = w_u8;
    let mut p_wsc = w_sc;
    let mut p_xp = x_packed;
    let mut p_xsc = x_scales;
    let mut p_y = y_ptr;
    let mut alpha_a = alpha;
    let mut n_arg = n;
    let mut k_arg = kdim;
    let mut b_arg = b;
    let grid_y = if n > 512 && b <= 64 {
        1u32
    } else {
        (b as u32).div_ceil(16)
    };
    // SAFETY: Arguments match `nvfp4_w4a4_small_n_v36_sm120` (9 args, 256 threads).
    unsafe {
        let mut args =
            kernel_args![p_wu8, p_wsc, p_xp, p_xsc, p_y, alpha_a, n_arg, k_arg, b_arg];
        launch_pdl_if_supported(
            small_n_fn,
            ((n as u32) / 8, grid_y, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(())
}

pub(in crate::gpu_engine) fn launch_dense_with_nvfp4_prequant(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_f32_ptr: u64,
    x_fp16_opt: Option<u64>,
    x_nvfp4_opt: Option<PreQuantNvfp4>,
    y_ptr: u64,
    b: i32,
) -> Result<()> {
    if let (
        Some(pq),
        Some(small_n_fn),
        DenseWeight::Nvfp4 {
            w: wbuf,
            scales: w_sc,
            tensor_scale,
            n,
            k: kdim,
            ..
        },
    ) = (x_nvfp4_opt, ctx.k.nvfp4_w4a4_small_n_v36_sm120.as_ref(), w)
        && *kdim == pq.k
        && should_use_small_n_w4a4_v36(b, *n, *kdim, ctx.sm_count, ctx.unified_memory)
    {
        launch_small_n_w4a4_v36(
            ctx,
            small_n_fn,
            (
                wbuf.device_ptr(),
                w_sc.device_ptr(),
                ctx.act_nvfp4_packed,
                ctx.act_nvfp4_scales,
                y_ptr,
            ),
            (*tensor_scale) * pq.act_ts,
            (*n, *kdim, b),
        )?;
        return Ok(());
    }
    if let (
        Some(pq),
        Some(lt),
        DenseWeight::Nvfp4 {
            w: wbuf,
            scales_128x4: Some(w_swz),
            tensor_scale,
            n,
            k: kdim,
            ..
        },
    ) = (x_nvfp4_opt, ctx.cublaslt_nvfp4, w)
        && *kdim == pq.k
        && *n % 16 == 0
        && let Some((act_ts, combined_alpha)) = nvfp4_prefill_act_tensor_scale(*tensor_scale)
        && (act_ts - pq.act_ts).abs() <= f32::EPSILON
        && let Some(plan) = lt.resolve_plan(
            (*n, pq.b_gemm, *kdim),
            w_swz.device_ptr(),
            ctx.act_nvfp4_scales,
        )
        && let Ok(true) = lt.gemm_nvfp4_f32_with_plan(
            Nvfp4GemmArgs {
                w_packed: wbuf.device_ptr(),
                w_scales_128x4: w_swz.device_ptr(),
                x_packed: ctx.act_nvfp4_packed,
                x_scales_128x4: ctx.act_nvfp4_scales,
                y_f32: y_ptr,
                alpha: combined_alpha,
            },
            &plan,
            ctx.stream,
        )
    {
        return Ok(());
    }
    launch_dense_with_fp16x(ctx, w, x_f32_ptr, x_fp16_opt, y_ptr, b)
}

/// Runs `cuBLASLt` NVFP4 GEMM writing 2-byte BF16 output directly (`CUDA_R_16BF`, cutting
/// output bus traffic 2x, e.g. `hc.up [B, 8192]` 64 MiB -> 32 MiB). Returns `Ok(true)` if
/// executed via `cuBLASLt` BF16 out.
pub(in crate::gpu_engine) fn launch_dense_nvfp4_bf16_out(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_f32_ptr: u64,
    y_bf16_ptr: u64,
    b: i32,
) -> Result<bool> {
    let Some(lt) = ctx.cublaslt_nvfp4 else {
        return Ok(false);
    };
    let DenseWeight::Nvfp4 {
        w: wbuf,
        scales_128x4: Some(w_swz),
        tensor_scale,
        n,
        k: kdim,
        ..
    } = w
    else {
        return Ok(false);
    };
    let b_gemm = cublaslt_nvfp4_bucket_m(b);
    if b_gemm > ctx.max_scratch_b || *kdim % 32 != 0 || *n % 16 != 0 {
        return Ok(false);
    }
    let Some((act_ts, combined_alpha)) = nvfp4_prefill_act_tensor_scale(*tensor_scale) else {
        return Ok(false);
    };
    let Some(plan) = lt.resolve_plan_bf16((*n, b_gemm, *kdim), w_swz.device_ptr(), ctx.act_nvfp4_scales) else {
        return Ok(false);
    };
    if !launch_quantize_act_nvfp4(ctx, x_f32_ptr, b, b_gemm, *kdim, act_ts)? {
        return Ok(false);
    }
    lt.gemm_nvfp4_f32_with_plan(
        Nvfp4GemmArgs {
            w_packed: wbuf.device_ptr(),
            w_scales_128x4: w_swz.device_ptr(),
            x_packed: ctx.act_nvfp4_packed,
            x_scales_128x4: ctx.act_nvfp4_scales,
            y_f32: y_bf16_ptr,
            alpha: combined_alpha,
        },
        &plan,
        ctx.stream,
    )
}

/// Runs `cuBLASLt` NVFP4 GEMM on already-quantized `PreQuantNvfp4` activations, writing
/// 2-byte BF16 output directly (`CUDA_R_16BF`). Returns `Ok(true)` if executed.
pub(in crate::gpu_engine) fn launch_dense_with_nvfp4_prequant_bf16_out(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_nvfp4_opt: Option<PreQuantNvfp4>,
    y_bf16_ptr: u64,
) -> Result<bool> {
    if let (
        Some(pq),
        Some(lt),
        DenseWeight::Nvfp4 {
            w: wbuf,
            scales_128x4: Some(w_swz),
            tensor_scale,
            n,
            k: kdim,
            ..
        },
    ) = (x_nvfp4_opt, ctx.cublaslt_nvfp4, w)
        && *kdim == pq.k
        && *n % 16 == 0
        && let Some((act_ts, combined_alpha)) = nvfp4_prefill_act_tensor_scale(*tensor_scale)
        && (act_ts - pq.act_ts).abs() <= f32::EPSILON
        && let Some(plan) = lt.resolve_plan_bf16(
            (*n, pq.b_gemm, *kdim),
            w_swz.device_ptr(),
            ctx.act_nvfp4_scales,
        )
        && let Ok(true) = lt.gemm_nvfp4_f32_with_plan(
            Nvfp4GemmArgs {
                w_packed: wbuf.device_ptr(),
                w_scales_128x4: w_swz.device_ptr(),
                x_packed: ctx.act_nvfp4_packed,
                x_scales_128x4: ctx.act_nvfp4_scales,
                y_f32: y_bf16_ptr,
                alpha: combined_alpha,
            },
            &plan,
            ctx.stream,
        )
    {
        return Ok(true);
    }
    Ok(false)
}

pub(in crate::gpu_engine) fn launch_dense_with_fp16x(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_f32_ptr: u64,
    x_fp16_opt: Option<u64>,
    y_ptr: u64,
    b: i32,
) -> Result<()> {
    // A lowered `QWEN4_CUBLASLT_MIN_B` routes `B < 16` through `launch_dense` so `cuBLASLt`
    // is tried before the FP16x GEMVs.
    let lt_first = b < 16 && b >= ctx.cublaslt_min_b && ctx.cublaslt_nvfp4.is_some();
    if !lt_first
        && let Some(x_fp16) = x_fp16_opt
        && launch_dense_nvfp4_fp16x(ctx, w, x_fp16, y_ptr, b)?
    {
        return Ok(());
    }
    launch_dense(ctx, w, x_f32_ptr, y_ptr, b)
}

pub(in crate::gpu_engine) fn launch_dense(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_ptr: u64,
    y_ptr: u64,
    b: i32,
) -> Result<()> {
    launch_dense_inner(ctx, w, x_ptr, y_ptr, b, true)
}

/// Launches a dense projection while bypassing fixed-scale W4A4 `CublasLtNvfp4`
/// (`SAFE_ACT_TENSOR_SCALE = 0.0625`, which clips `|x| > 168.0`), keeping `moe.shared_down_proj`
/// in full-exponent BF16x2 so Qwen4 SwiGLU spikes (`> 65,504`) are never truncated.
pub(in crate::gpu_engine) fn launch_dense_no_w4a4(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_ptr: u64,
    y_ptr: u64,
    b: i32,
) -> Result<()> {
    launch_dense_inner(ctx, w, x_ptr, y_ptr, b, false)
}

/// `cuBLASLt` NVFP4 W4A4 using canonical `b_gemm = cublaslt_nvfp4_bucket_m(b)` buckets and
/// cached descriptors. The GEMM writes all `b_gemm` rows, so when `b < b_gemm` (`B < 16`
/// after lowering `QWEN4_CUBLASLT_MIN_B`) it targets the 16-row pad buffer and copies the
/// first `b` rows to `y_ptr`, whose capacity may be only `b` rows. Returns `false` when not
/// eligible or when any step declines, leaving the caller's GEMV fallback to run.
pub(in crate::gpu_engine) fn try_launch_cublaslt_nvfp4(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_ptr: u64,
    y_ptr: u64,
    b: i32,
    allow_cublaslt_nvfp4: bool,
) -> Result<bool> {
    let DenseWeight::Nvfp4 {
        w: wbuf,
        scales: w_sc,
        scales_128x4,
        tensor_scale,
        n,
        k: kdim,
        ..
    } = w
    else {
        return Ok(false);
    };
    let eff_min_b = if ctx.cublaslt_pad_y != 0 {
        ctx.cublaslt_min_b.min(9)
    } else {
        ctx.cublaslt_min_b
    };
    if !can_use_cublaslt_nvfp4_for_dense(
        b,
        *n,
        *kdim,
        allow_cublaslt_nvfp4,
        scales_128x4.is_some(),
        ctx.cublaslt_nvfp4.is_some(),
        eff_min_b,
    ) {
        return Ok(false);
    }
    let (Some(w_swz), Some(lt)) = (scales_128x4, ctx.cublaslt_nvfp4) else {
        return Ok(false);
    };
    let b_gemm = cublaslt_nvfp4_bucket_m(b);
    let Some((act_ts, combined_alpha)) = nvfp4_prefill_act_tensor_scale(*tensor_scale) else {
        return Ok(false);
    };
    if b_gemm <= ctx.max_scratch_b
        && let Some(small_n_fn) = ctx.k.nvfp4_w4a4_small_n_v36_sm120.as_ref()
        && should_use_small_n_w4a4_v36(b, *n, *kdim, ctx.sm_count, ctx.unified_memory)
    {
        if !launch_quantize_act_nvfp4(ctx, x_ptr, b, b_gemm, *kdim, act_ts)? {
            return Ok(false);
        }
        launch_small_n_w4a4_v36(
            ctx,
            small_n_fn,
            (
                wbuf.device_ptr(),
                w_sc.device_ptr(),
                ctx.act_nvfp4_packed,
                ctx.act_nvfp4_scales,
                y_ptr,
            ),
            combined_alpha,
            (*n, *kdim, b),
        )?;
        return Ok(true);
    }
    let padded = cublaslt_dense_needs_pad_buffer(b, b_gemm, *n);
    if b_gemm > ctx.max_scratch_b
        || (padded
            && (ctx.cublaslt_pad_y == 0
                || !cublaslt_pad_fits(b_gemm as usize, *n as usize)))
    {
        return Ok(false);
    }
    let gemm_y = if padded { ctx.cublaslt_pad_y } else { y_ptr };
    let Some(plan) =
        lt.resolve_plan((*n, b_gemm, *kdim), w_swz.device_ptr(), ctx.act_nvfp4_scales)
    else {
        return Ok(false);
    };
    if !launch_quantize_act_nvfp4(ctx, x_ptr, b, b_gemm, *kdim, act_ts)? {
        return Ok(false);
    }
    let Ok(true) = lt.gemm_nvfp4_f32_with_plan(
        Nvfp4GemmArgs {
            w_packed: wbuf.device_ptr(),
            w_scales_128x4: w_swz.device_ptr(),
            x_packed: ctx.act_nvfp4_packed,
            x_scales_128x4: ctx.act_nvfp4_scales,
            y_f32: gemm_y,
            alpha: combined_alpha,
        },
        &plan,
        ctx.stream,
    ) else {
        return Ok(false);
    };
    if padded {
        ctx.mem_ops.memcpy_dtod_async(
            y_ptr,
            gemm_y,
            (b as usize) * (*n as usize) * 4,
            ctx.stream,
        )?;
    }
    Ok(true)
}

/// `cuBLASLt` NVFP4 W4A4 GEMM of `b` FP32 rows into `y_ptr`, which must hold
/// `cublaslt_nvfp4_bucket_m(b)` rows of `n` F32 (the GEMM writes every bucket row; rows past
/// `b` are padding). `false` when `w` lacks `128x4` scales, `cuBLASLt` is absent, or any step
/// declines.
pub(in crate::gpu_engine) fn launch_cublaslt_nvfp4_rows(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_ptr: u64,
    y_ptr: u64,
    b: i32,
) -> Result<bool> {
    let (
        DenseWeight::Nvfp4 {
            w: wbuf,
            scales: w_sc,
            scales_128x4: Some(w_swz),
            tensor_scale,
            n,
            k: kdim,
            ..
        },
        Some(lt),
    ) = (w, ctx.cublaslt_nvfp4)
    else {
        return Ok(false);
    };
    let b_gemm = cublaslt_nvfp4_bucket_m(b);
    if b_gemm > ctx.max_scratch_b {
        return Ok(false);
    }
    let Some((act_ts, combined_alpha)) = nvfp4_prefill_act_tensor_scale(*tensor_scale) else {
        return Ok(false);
    };
    if let Some(small_n_fn) = ctx.k.nvfp4_w4a4_small_n_v36_sm120.as_ref()
        && should_use_small_n_w4a4_v36(b, *n, *kdim, ctx.sm_count, ctx.unified_memory)
    {
        if !launch_quantize_act_nvfp4(ctx, x_ptr, b, b_gemm, *kdim, act_ts)? {
            return Ok(false);
        }
        launch_small_n_w4a4_v36(
            ctx,
            small_n_fn,
            (
                wbuf.device_ptr(),
                w_sc.device_ptr(),
                ctx.act_nvfp4_packed,
                ctx.act_nvfp4_scales,
                y_ptr,
            ),
            combined_alpha,
            (*n, *kdim, b),
        )?;
        return Ok(true);
    }
    let Some(plan) =
        lt.resolve_plan((*n, b_gemm, *kdim), w_swz.device_ptr(), ctx.act_nvfp4_scales)
    else {
        return Ok(false);
    };
    if !launch_quantize_act_nvfp4(ctx, x_ptr, b, b_gemm, *kdim, act_ts)? {
        return Ok(false);
    }
    Ok(matches!(
        lt.gemm_nvfp4_f32_with_plan(
            Nvfp4GemmArgs {
                w_packed: wbuf.device_ptr(),
                w_scales_128x4: w_swz.device_ptr(),
                x_packed: ctx.act_nvfp4_packed,
                x_scales_128x4: ctx.act_nvfp4_scales,
                y_f32: y_ptr,
                alpha: combined_alpha,
            },
            &plan,
            ctx.stream,
        ),
        Ok(true)
    ))
}

pub(in crate::gpu_engine) fn launch_dense_inner(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_ptr: u64,
    y_ptr: u64,
    b: i32,
    allow_cublaslt_nvfp4: bool,
) -> Result<()> {
    let k = ctx.k;
    let stream = ctx.stream;
    let mut xp = x_ptr;
    match w {
        DenseWeight::Bf16 { buf, n, k: kdim } => {
            // V34 native Blackwell m16n8k16 BF16->F32 GEMM reading F32 directly when cuBLAS
            // is absent (1.37x faster than scalar `gemv_bf16_b16` on GB10; when cuBLAS is
            // present, keep cuBLAS BF16 TC which avoids double-BF16 2x-MMA overhead on B>=16).
            if b >= 8 && ctx.cublas.is_none() && k.v34[V34_GEMM_BF16_F32_TC].is_some() {
                let mut wp = buf.device_ptr();
                let mut yp = y_ptr;
                let mut n_arg = *n;
                let mut k_arg = *kdim;
                let mut b_arg = b;
                launch_v34(
                    k,
                    V34_GEMM_BF16_F32_TC,
                    (((n_arg as u32).div_ceil(32), (b as u32).div_ceil(16), 1), (128, 1, 1)),
                    stream,
                    ctx.use_pdl,
                    &mut kernel_args![wp, xp, yp, n_arg, k_arg, b_arg],
                )?;
                return Ok(());
            }
            // Fallback for cubins without V34: cuBLAS GemmEx for batched prefill (B >= 8).
            if b >= 8
                && let Some(cb) = ctx.cublas
            {
                let mut dst_bf16 = ctx.x_bf16_tmp;
                let mut tot = b * (*kdim);
                // SAFETY: Kernel arguments match `f32_to_bf16_vec`.
                unsafe {
                    let mut args: [*mut c_void; 3] = [
                        (&mut xp as *mut u64).cast(),
                        (&mut dst_bf16 as *mut u64).cast(),
                        (&mut tot as *mut i32).cast(),
                    ];
                    k.f32_to_bf16_vec.launch(
                        ((tot as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
                cb.gemm_bf16_f32(buf.device_ptr(), ctx.x_bf16_tmp, y_ptr, (*n, b, *kdim))?;
                return Ok(());
            }
            let mut wp = buf.device_ptr();
            let mut n_arg = *n;
            let mut k_arg = *kdim;
            let grid = ((n_arg as u32).div_ceil(8), 1, 1);
            let mut off = 0i32;
            while off < b {
                let chunk = (b - off).min(16);
                let mut c_xp = x_ptr + (off as u64) * (*kdim as u64) * 4;
                let mut c_yp = y_ptr + (off as u64) * (*n as u64) * 4;
                let mut c_b = chunk;
                // SAFETY: Kernel arguments match `gemv_bf16_*`.
                unsafe {
                    if chunk == 1 {
                        let mut args: [*mut c_void; 5] = [
                            (&mut wp as *mut u64).cast(),
                            (&mut c_xp as *mut u64).cast(),
                            (&mut c_yp as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                        ];
                        if n_arg <= 256 {
                            k.gemv_bf16_b1_small_n.launch(
                                (n_arg as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut args,
                            )?;
                        } else {
                            k.gemv_bf16_b1
                                .launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                        }
                    } else {
                        let func = if chunk <= 8 {
                            &k.gemv_bf16_b8
                        } else {
                            &k.gemv_bf16_b16
                        };
                        let mut args: [*mut c_void; 6] = [
                            (&mut wp as *mut u64).cast(),
                            (&mut c_xp as *mut u64).cast(),
                            (&mut c_yp as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                            (&mut c_b as *mut i32).cast(),
                        ];
                        func.launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                    }
                }
                off += chunk;
            }
        }
        DenseWeight::Fp8 {
            w: wbuf,
            scales,
            n,
            k: kdim,
        } => {
            // Exact F32-activation FP8 GEMV (zero static activation-scale clipping!).
            let mut wp = wbuf.device_ptr();
            let mut sp = scales.device_ptr();
            let mut n_arg = *n;
            let mut k_arg = *kdim;
            let grid = ((n_arg as u32).div_ceil(8), 1, 1);
            let mut off = 0i32;
            while off < b {
                let chunk = (b - off).min(16);
                let mut c_xp = x_ptr + (off as u64) * (*kdim as u64) * 4;
                let mut c_yp = y_ptr + (off as u64) * (*n as u64) * 4;
                let mut c_b = chunk;
                // SAFETY: Kernel arguments match `gemv_fp8_*`.
                unsafe {
                    if chunk == 1 {
                        let mut args: [*mut c_void; 6] = [
                            (&mut wp as *mut u64).cast(),
                            (&mut sp as *mut u64).cast(),
                            (&mut c_xp as *mut u64).cast(),
                            (&mut c_yp as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                        ];
                        if n_arg <= 256 {
                            k.gemv_fp8_b1_small_n.launch(
                                (n_arg as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut args,
                            )?;
                        } else {
                            k.gemv_fp8_b1
                                .launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                        }
                    } else {
                        let func = if chunk <= 8 {
                            &k.gemv_fp8_b8
                        } else {
                            &k.gemv_fp8_b16
                        };
                        let mut args: [*mut c_void; 7] = [
                            (&mut wp as *mut u64).cast(),
                            (&mut sp as *mut u64).cast(),
                            (&mut c_xp as *mut u64).cast(),
                            (&mut c_yp as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                            (&mut c_b as *mut i32).cast(),
                        ];
                        func.launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                    }
                }
                off += chunk;
            }
        }
        DenseWeight::Nvfp4 {
            w: wbuf,
            scales,
            scales_128x4,
            tensor_scale,
            n,
            k: kdim,
            ..
        } => {
            // Blackwell `cuBLASLt` FP4 Tensor Core GEMM from `B >= QWEN4_CUBLASLT_MIN_B`
            // (default 16, where the FP16x GEMVs below never apply). Bypassed when
            // `allow_cublaslt_nvfp4 == false` (`moe.shared_down_proj` SwiGLU spikes!).
            if try_launch_cublaslt_nvfp4(ctx, w, x_ptr, y_ptr, b, allow_cublaslt_nvfp4)? {
                return Ok(());
            }
            if can_use_cublaslt_nvfp4_for_dense(
                b,
                *n,
                *kdim,
                allow_cublaslt_nvfp4,
                scales_128x4.is_some(),
                ctx.cublaslt_nvfp4.is_some(),
                ctx.cublaslt_min_b,
            ) {
                CUBLASLT_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            }
            let mut wp = wbuf.device_ptr();
            let mut sp = scales.device_ptr();
            let mut ts = *tensor_scale;
            let mut n_arg = *n;
            let mut k_arg = *kdim;
            let grid = ((n_arg as u32).div_ceil(8), 1, 1);
            if select_nvfp4_fp16x_gemv_kernel(ctx.use_sm120, b, n_arg, k_arg, k.fp16x_caps())
                .is_some()
                && launch_f32_to_fp16(ctx, x_ptr, ctx.x_bf16_tmp, b * k_arg)?
                && launch_dense_nvfp4_fp16x(ctx, w, ctx.x_bf16_tmp, y_ptr, b)?
            {
                return Ok(());
            }
            if b == 1 {
                let mut c_xp = x_ptr;
                let mut c_yp = y_ptr;
                // SAFETY: Kernel arguments match `gemv_nvfp4_b1*` and `*_sm120*`.
                unsafe {
                    let mut args: [*mut c_void; 7] = [
                        (&mut wp as *mut u64).cast(),
                        (&mut sp as *mut u64).cast(),
                        (&mut ts as *mut f32).cast(),
                        (&mut c_xp as *mut u64).cast(),
                        (&mut c_yp as *mut u64).cast(),
                        (&mut n_arg as *mut i32).cast(),
                        (&mut k_arg as *mut i32).cast(),
                    ];
                    if n_arg >= 65_536
                        && let Some(ref lm_fn) = k.gemv_nvfp4_lmhead_b1_sm120
                    {
                        launch_pdl_if_supported(
                            lm_fn,
                            ((n_arg as u32).div_ceil(4), 1, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    } else if ctx.use_sm120
                        && n_arg <= 256
                        && k_arg >= 1024
                        && let Some(ref splitk_fn) = k.gemv_nvfp4_b1_sm120_splitk
                    {
                        let split_k = sm120_gemv_split_k(n_arg, k_arg);
                        ctx.mem_ops
                            .memset_zero_async(y_ptr, (n_arg as usize) * 4, stream)?;
                        launch_pdl_if_supported(
                            splitk_fn,
                            ((n_arg as u32).div_ceil(4), split_k, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    } else if ctx.use_sm120
                        && n_arg > 256
                        && let Some(ref two_row_fn) = k.gemv_nvfp4_b1_2row_sm120
                    {
                        launch_pdl_if_supported(
                            two_row_fn,
                            ((n_arg as u32).div_ceil(2), 1, 1),
                            (64, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    } else if n_arg <= 256 {
                        k.gemv_nvfp4_b1_small_n.launch(
                            (n_arg as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    } else {
                        k.gemv_nvfp4_b1
                            .launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                    }
                }
                return Ok(());
            }
            if ctx.use_sm120
                && (9..=15).contains(&b)
                && k_arg % 16 == 0
                && k.v31[V31_NVFP4_GEMV_B16].is_some()
            {
                let mut c_xp = x_ptr;
                let mut c_yp = y_ptr;
                let mut b_arg = b;
                launch_v31(
                    k,
                    V31_NVFP4_GEMV_B16,
                    (((n_arg as u32).div_ceil(4), 1, 1), (128, 1, 1)),
                    stream,
                    ctx.use_pdl,
                    &mut kernel_args![wp, sp, ts, c_xp, c_yp, b_arg, n_arg, k_arg],
                )?;
                return Ok(());
            }
            let mut dst_bf16 = ctx.x_bf16_tmp;
            let mut tot_x = b * (*kdim);
            // SAFETY: Kernel arguments match `f32_to_bf16_vec`.
            unsafe {
                let mut args_c: [*mut c_void; 3] = [
                    (&mut xp as *mut u64).cast(),
                    (&mut dst_bf16 as *mut u64).cast(),
                    (&mut tot_x as *mut i32).cast(),
                ];
                k.f32_to_bf16_vec.launch(
                    ((tot_x as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args_c,
                )?;
            }
            let mut off = 0i32;
            while off < b {
                let chunk = (b - off).min(8);
                let mut c_xp_bf = ctx.x_bf16_tmp + (off as u64) * (*kdim as u64) * 2;
                let mut c_yp = y_ptr + (off as u64) * (*n as u64) * 4;
                let mut c_b = chunk;
                let func = if chunk <= 2 {
                    &k.gemv_nvfp4_b2
                } else if chunk <= 4 {
                    &k.gemv_nvfp4_b4
                } else {
                    &k.gemv_nvfp4_b8_bf16x2
                };
                // SAFETY: Kernel arguments match `gemv_nvfp4_b{2,4,8_bf16x2}`.
                unsafe {
                    let mut args: [*mut c_void; 8] = [
                        (&mut wp as *mut u64).cast(),
                        (&mut sp as *mut u64).cast(),
                        (&mut ts as *mut f32).cast(),
                        (&mut c_xp_bf as *mut u64).cast(),
                        (&mut c_yp as *mut u64).cast(),
                        (&mut n_arg as *mut i32).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut c_b as *mut i32).cast(),
                    ];
                    func.launch(grid, (256, 1, 1), 0, stream, &mut args)?;
                }
                off += chunk;
            }
        }
    }
    Ok(())
}

/// Launches `mtp.fc_hidden` (`b_fc = sync_b * 4`), avoiding legacy `gemv_nvfp4_b8_bf16x2`
/// inside CUDA Graph capture by tiling FP16x `gemv_nvfp4_fp16x_b{8,4}_exact_sm120` when
/// `b_fc > 8` (`hc_normed` is RMS-normalized O(1) so FP16 has zero overflow risk!).
pub(in crate::gpu_engine) fn launch_mtp_fc_hidden(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_f32_ptr: u64,
    y_ptr: u64,
    b_fc: i32,
) -> Result<()> {
    if ctx.use_sm120
        && b_fc > 8
        && let DenseWeight::Nvfp4 { n, k, .. } = w
        && *k == HIDDEN_SIZE as i32
        && b_fc * (*k) <= ctx.max_scratch_b * 8192
        && select_nvfp4_fp16x_gemv_kernel(true, 8, *n, *k, ctx.k.fp16x_caps()).is_some()
        && launch_f32_to_fp16(ctx, x_f32_ptr, ctx.x_bf16_tmp, b_fc * (*k))?
    {
        let mut off = 0i32;
        while off < b_fc {
            let chunk = (b_fc - off).min(8);
            let x_fp16 = ctx.x_bf16_tmp + (off as u64) * (*k as u64) * 2;
            let y_off = y_ptr + (off as u64) * (*n as u64) * 4;
            if !launch_dense_nvfp4_fp16x(ctx, w, x_fp16, y_off, chunk)? {
                launch_dense(
                    ctx,
                    w,
                    x_f32_ptr + (off as u64) * (*k as u64) * 4,
                    y_off,
                    chunk,
                )?;
            }
            off += chunk;
        }
        return Ok(());
    }
    launch_dense(ctx, w, x_f32_ptr, y_ptr, b_fc)
}

/// Launches Hyper-Connections input norm + down + up + mix (`hc_streams -> x_in`).
/// On `sm_120a` V7 (`B = 1..=8`), `fused_hc_up_mix_nvfp4_v7_sm120` reads `W_up` ONCE across
/// all `B` tokens and emits both F32 `s.x_in` and FP16 `s.x_bf16_tmp`, returning `Ok(Some(ptr))`.
#[derive(Default, Clone, Copy)]
pub(in crate::gpu_engine) struct HcMixExtra {
    pub(in crate::gpu_engine) want_bf16: bool,
    pub(in crate::gpu_engine) tap_idx: Option<usize>,
    pub(in crate::gpu_engine) skip_f32: bool,
    pub(in crate::gpu_engine) write_linear_nvfp4: bool,
    pub(in crate::gpu_engine) shared_gate_w: Option<u64>,
}

#[derive(Default, Clone, Copy)]
pub(in crate::gpu_engine) struct HcMixOut {
    pub(in crate::gpu_engine) x_fp16: Option<u64>,
    pub(in crate::gpu_engine) x_nvfp4: Option<PreQuantNvfp4>,
    pub(in crate::gpu_engine) x_bf16_ready: bool,
    pub(in crate::gpu_engine) tap_captured: bool,
    pub(in crate::gpu_engine) linear_nvfp4_ready: bool,
    pub(in crate::gpu_engine) sh_gate_scalar_done: bool,
}

impl HcMixOut {
    pub(in crate::gpu_engine) fn fp16(ptr: u64) -> Self {
        Self {
            x_fp16: Some(ptr),
            ..Self::default()
        }
    }
}

/// Checks whether EVERY weight in `weights` is a cuBLASLt-eligible NVFP4 projection for
/// `K = HIDDEN_SIZE` and batch `b` (used to guarantee no fallback reads FP32 `s.x_in`).
pub(in crate::gpu_engine) fn all_weights_cublaslt_nvfp4_ok(
    ctx: &DenseCtx<'_>,
    b: i32,
    weights: &[&DenseWeight],
    allow_bf16_out: bool,
) -> bool {
    if weights.is_empty() || b < 9 {
        return false;
    }
    let Some(lt) = ctx.cublaslt_nvfp4 else {
        return false;
    };
    let b_gemm = cublaslt_nvfp4_bucket_m(b);
    if !hc_mix_bf16_quant_buffers_fit(
        b,
        b_gemm,
        ctx.max_scratch_b,
        ctx.act_nvfp4_packed_bytes,
        ctx.act_nvfp4_scales_bytes,
    ) {
        return false;
    }
    weights.iter().all(|w| {
        matches!(
            w,
            DenseWeight::Nvfp4 {
                scales_128x4: Some(w_swz),
                tensor_scale,
                n,
                k: wk,
                ..
            } if *wk == HIDDEN_SIZE as i32
                && *n % 16 == 0
                && nvfp4_prefill_act_tensor_scale(*tensor_scale).is_some()
                && (lt
                    .resolve_plan((*n, b_gemm, *wk), w_swz.device_ptr(), ctx.act_nvfp4_scales)
                    .is_some()
                    || (allow_bf16_out
                        && lt
                            .resolve_plan_bf16(
                                (*n, b_gemm, *wk),
                                w_swz.device_ptr(),
                                ctx.act_nvfp4_scales,
                            )
                            .is_some()))
        )
    })
}

pub(in crate::gpu_engine) fn launch_hc_mix(
    ctx: &DenseCtx<'_>,
    hc: &HcWeightsGpu,
    s: &ScratchGpu,
    b: i32,
    hc_state: &mut HcPingPongState,
) -> Result<Option<u64>> {
    let out = launch_hc_mix_at_inner(
        ctx,
        hc,
        s,
        s.hc_streams.device_ptr(),
        b,
        hc_state,
        &[],
        HcMixExtra::default(),
    )?;
    Ok(out.x_fp16)
}

/// Launches Hyper-Connections mix and, when BF16 HC prefill is active, fuses optional BF16
/// `x_bf16_tmp`, DFlash2 capture tap, cuBLASLt + linear MoE NVFP4 quantization, and
/// `shared_gate_w` dot product into `hc_mix_reduce_bf16_multi_v34_sm120` (skipping FP32
/// `s.x_in` when all downstream consumers read those fused outputs directly).
pub(in crate::gpu_engine) fn launch_hc_mix_with_quant(
    ctx: &DenseCtx<'_>,
    hc: &HcWeightsGpu,
    s: &ScratchGpu,
    b: i32,
    hc_state: &mut HcPingPongState,
    quant_weights: &[&DenseWeight],
    extra: HcMixExtra,
) -> Result<HcMixOut> {
    launch_hc_mix_at_inner(
        ctx,
        hc,
        s,
        s.hc_streams.device_ptr(),
        b,
        hc_state,
        quant_weights,
        extra,
    )
}

/// Launches Hyper-Connections mix starting at an arbitrary `hc_streams_src_ptr` (used with
/// `b = 1` at `hc_streams + (B - 1) * HC_STREAM_BYTES` for prefill `LmHeadMode::LastToken`).
pub(in crate::gpu_engine) fn launch_hc_mix_at(
    ctx: &DenseCtx<'_>,
    hc: &HcWeightsGpu,
    s: &ScratchGpu,
    hc_streams_src_ptr: u64,
    b: i32,
    hc_state: &mut HcPingPongState,
) -> Result<Option<u64>> {
    let out = launch_hc_mix_at_inner(
        ctx,
        hc,
        s,
        hc_streams_src_ptr,
        b,
        hc_state,
        &[],
        HcMixExtra::default(),
    )?;
    Ok(out.x_fp16)
}

pub(in crate::gpu_engine) fn launch_hc_mix_at_inner(
    ctx: &DenseCtx<'_>,
    hc: &HcWeightsGpu,
    s: &ScratchGpu,
    hc_streams_src_ptr: u64,
    b: i32,
    hc_state: &mut HcPingPongState,
    quant_weights: &[&DenseWeight],
    extra: HcMixExtra,
) -> Result<HcMixOut> {
    let k = ctx.k;
    let stream = ctx.stream;
    let slot = hc_state.slot;
    let norm_down_already_done = hc_state.consume_hc_mix();
    let v21_down_pending = hc_state.take_v21_down_pending();
    debug_assert!(norm_down_already_done || hc_state.streams == HcBufSlot::Primary);
    let mut p_x = hc_streams_src_ptr;
    let mut p_w = hc.hc_norm.device_ptr();
    let mut p_norm = s.hc_normed_ptr(slot);
    let mut eps = 1e-6f32;
    let mut b_arg = b;

    if v21_down_pending {
        debug_assert!(norm_down_already_done);
        return launch_hc_down_up_mix_v21(ctx, hc, s, p_norm, b).map(HcMixOut::fp16);
    }

    if !norm_down_already_done {
        let used_fused_norm_down = if let DenseWeight::Nvfp4 {
            w: down_w,
            scales: down_sc,
            tensor_scale: down_ts,
            n: down_n,
            k: down_k,
            ..
        } = &hc.down
        {
            let shape_ok = *down_n == HC_LOWRANK as i32
                && *down_k == (HC_COUNT * HIDDEN_SIZE) as i32;
            let b1_eligible = can_use_fused_hc_norm_down_nvfp4_b1(
                ctx.use_sm120,
                b,
                true,
                *down_n,
                *down_k,
                k.fused_hc_norm_down_nvfp4_b1.is_some(),
            );
            let choice = select_hc_norm_down_kernel(
                ctx.use_sm120,
                b,
                shape_ok,
                b1_eligible,
                k.fused_hc_norm_down_nvfp4_batched_v13_sm120.is_some(),
            );
            let mut p_du8 = down_w.device_ptr();
            let mut p_dsc = down_sc.device_ptr();
            let mut dts = *down_ts;
            let mut p_low = s.hc_low.device_ptr();
            match (
                choice,
                &k.fused_hc_norm_down_nvfp4_batched_v13_sm120,
                &k.fused_hc_norm_down_nvfp4_b1,
            ) {
                (HcNormDownKernel::V13Batched, Some(v13_nd), _) => {
                    // SAFETY: Kernel arguments match
                    // `fused_hc_norm_down_nvfp4_batched_v13_sm120` (9 args).
                    unsafe {
                        let mut args: [*mut c_void; 9] = [
                            (&mut p_x as *mut u64).cast(),
                            (&mut p_w as *mut u64).cast(),
                            (&mut p_du8 as *mut u64).cast(),
                            (&mut p_dsc as *mut u64).cast(),
                            (&mut dts as *mut f32).cast(),
                            (&mut p_norm as *mut u64).cast(),
                            (&mut p_low as *mut u64).cast(),
                            (&mut eps as *mut f32).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            v13_nd,
                            (256, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    }
                    true
                }
                (HcNormDownKernel::B1, _, Some(fused_nd)) => {
                    // SAFETY: Kernel arguments match `fused_hc_norm_down_nvfp4_b1` (8 args).
                    unsafe {
                        let mut args: [*mut c_void; 8] = [
                            (&mut p_x as *mut u64).cast(),
                            (&mut p_w as *mut u64).cast(),
                            (&mut p_du8 as *mut u64).cast(),
                            (&mut p_dsc as *mut u64).cast(),
                            (&mut dts as *mut f32).cast(),
                            (&mut p_norm as *mut u64).cast(),
                            (&mut p_low as *mut u64).cast(),
                            (&mut eps as *mut f32).cast(),
                        ];
                        launch_pdl_if_supported(
                            fused_nd,
                            (256, b as u32, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    }
                    true
                }
                _ => false,
            }
        } else {
            false
        };

        if !used_fused_norm_down {
            // SAFETY: Kernel arguments match `grouped_gemma_rmsnorm_8192`.
            unsafe {
                let mut args: [*mut c_void; 5] = [
                    (&mut p_x as *mut u64).cast(),
                    (&mut p_w as *mut u64).cast(),
                    (&mut p_norm as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                k.grouped_gemma_rmsnorm_8192.launch(
                    (b as u32, 4, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
            launch_dense(ctx, &hc.down, p_norm, s.hc_low.device_ptr(), b)?;
        }
    }
    let up_mix_v18_or_v7 = match (
        &k.fused_hc_up_mix_tc_b8_v18_sm120,
        &k.fused_hc_up_mix_nvfp4_v7_sm120,
    ) {
        (Some(v18), _)
            if should_use_v18_hc_up_mix(ctx.v18_tc, ctx.use_sm120, b, ctx.v17_tc_min_b, true) =>
        {
            Some((v18, v18_hc_up_mix_launch()))
        }
        (_, Some(v7)) if can_use_fused_hc_up_mix_v7(ctx.use_sm120, b, true) => {
            Some((v7, ((256, 1, 1), (256, 1, 1))))
        }
        _ => None,
    };
    if let DenseWeight::Nvfp4 {
        w,
        scales,
        tensor_scale,
        ..
    } = &hc.up
        && !hc_state.bf16_prefill
        && let Some((up_mix_fn, (up_mix_grid, up_mix_block))) = up_mix_v18_or_v7
    {
        let mut pw = w.device_ptr();
        let mut ps = scales.device_ptr();
        let mut ts = *tensor_scale;
        let mut p_low = s.hc_low.device_ptr();
        let mut p_out = s.x_in.device_ptr();
        let mut p_out_fp16 = s.x_bf16_tmp.device_ptr();
        // SAFETY: Kernel arguments match `fused_hc_up_mix_nvfp4_v7_sm120` and its V18
        // tensor-core variant `fused_hc_up_mix_tc_b8_v18_sm120` (same 8 args).
        unsafe {
            let mut args: [*mut c_void; 8] = [
                (&mut pw as *mut u64).cast(),
                (&mut ps as *mut u64).cast(),
                (&mut ts as *mut f32).cast(),
                (&mut p_low as *mut u64).cast(),
                (&mut p_norm as *mut u64).cast(),
                (&mut p_out as *mut u64).cast(),
                (&mut p_out_fp16 as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                up_mix_fn,
                up_mix_grid,
                up_mix_block,
                0,
                stream,
                ctx.use_pdl,
                &mut args,
            )?;
        }
        return Ok(HcMixOut::fp16(s.x_bf16_tmp.device_ptr()));
    }
    // V29/V33 (`B > 8`): one launch of `hc.up` + sigmoid mix over 16-token tiles (live GB10
    // A/B proved 16-token weight reuse in V33 beats 1-CTA/token `V34_HC_UP_MIX_QUANT_NVFP4`,
    // which amplified W_up reads by B and added +30 ms to 33-token prefill). Only the F32
    // `s.x_in` is written (`out_fp16` null), so callers convert it exactly as before.
    if let DenseWeight::Nvfp4 {
        w,
        scales,
        tensor_scale,
        ..
    } = &hc.up
        && should_use_fp32_v29_hc_up_mix(ctx.v29.hc_up_mix_wide, b, hc_state.bf16_prefill)
    {
        let mut pw = w.device_ptr();
        let mut ps = scales.device_ptr();
        let mut ts = *tensor_scale;
        let mut p_low = s.hc_low.device_ptr();
        let mut p_out = s.x_in.device_ptr();
        let mut p_out_fp16 = 0u64;
        let mut hc_args = kernel_args![pw, ps, ts, p_low, p_norm, p_out, p_out_fp16, b_arg];
        if let Some(v33_hc) = k.fused_hc_up_mix_nvfp4_wide_v33_sm120.as_ref() {
            // SAFETY: `fused_hc_up_mix_nvfp4_wide_v33_sm120` has the exact 8-arg ABI of V29
            // with 16-token tiles (6 CTAs/SM) and all-8-warps coalesced Phase 2.
            unsafe {
                launch_pdl_if_supported(
                    v33_hc,
                    (256, (b as u32).div_ceil(16), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut hc_args,
                )?;
            }
        } else {
            launch_v29(
                k,
                V29_HC_UP_MIX_WIDE,
                v29_hc_up_mix_dims(b),
                stream,
                ctx.use_pdl,
                &mut hc_args,
            )?;
        }
        return Ok(HcMixOut::default());
    }
    if !hc_state.bf16_prefill && (1..=4).contains(&b) {
        let mut p_low = s.hc_low.device_ptr();
        let mut p_out = s.x_in.device_ptr();
        match &hc.up {
            DenseWeight::Bf16 { buf, .. } => {
                let mut pw = buf.device_ptr();
                // SAFETY: Kernel arguments match `fused_hc_up_mix_bf16`.
                unsafe {
                    let mut args: [*mut c_void; 5] = [
                        (&mut pw as *mut u64).cast(),
                        (&mut p_low as *mut u64).cast(),
                        (&mut p_norm as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    k.fused_hc_up_mix_bf16.launch(
                        (256, b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            }
            DenseWeight::Fp8 { w, scales, .. } => {
                let mut pw = w.device_ptr();
                let mut ps = scales.device_ptr();
                // SAFETY: Kernel arguments match `fused_hc_up_mix_fp8`.
                unsafe {
                    let mut args: [*mut c_void; 6] = [
                        (&mut pw as *mut u64).cast(),
                        (&mut ps as *mut u64).cast(),
                        (&mut p_low as *mut u64).cast(),
                        (&mut p_norm as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    k.fused_hc_up_mix_fp8.launch(
                        (128, b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            }
            DenseWeight::Nvfp4 {
                w,
                scales,
                tensor_scale,
                ..
            } => {
                let mut pw = w.device_ptr();
                let mut ps = scales.device_ptr();
                let mut ts = *tensor_scale;
                if can_use_fused_hc_up_mix_fp16_sm120(
                    ctx.use_sm120,
                    b,
                    k.fused_hc_up_mix_nvfp4_batched_fp16_sm120.is_some(),
                ) && let Some(ref up_mix_fp16_fn) =
                    k.fused_hc_up_mix_nvfp4_batched_fp16_sm120
                {
                    let mut p_out_fp16 = s.x_bf16_tmp.device_ptr();
                    // SAFETY: Kernel arguments match `fused_hc_up_mix_nvfp4_batched_fp16_sm120` (8 args).
                    unsafe {
                        let mut args: [*mut c_void; 8] = [
                            (&mut pw as *mut u64).cast(),
                            (&mut ps as *mut u64).cast(),
                            (&mut ts as *mut f32).cast(),
                            (&mut p_low as *mut u64).cast(),
                            (&mut p_norm as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut p_out_fp16 as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            up_mix_fp16_fn,
                            (256, b as u32, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    }
                    return Ok(HcMixOut::fp16(s.x_bf16_tmp.device_ptr()));
                }
                let up_mix_fn = if can_use_fused_hc_up_mix_nvfp4_batched_sm120(
                    ctx.use_sm120,
                    b,
                    k.fused_hc_up_mix_nvfp4_batched_sm120.is_some(),
                ) {
                    k.fused_hc_up_mix_nvfp4_batched_sm120
                        .as_ref()
                        .unwrap_or(&k.fused_hc_up_mix_nvfp4)
                } else {
                    &k.fused_hc_up_mix_nvfp4
                };
                // SAFETY: Kernel arguments match `fused_hc_up_mix_nvfp4` and `fused_hc_up_mix_nvfp4_batched_sm120`.
                unsafe {
                    let mut args: [*mut c_void; 7] = [
                        (&mut pw as *mut u64).cast(),
                        (&mut ps as *mut u64).cast(),
                        (&mut ts as *mut f32).cast(),
                        (&mut p_low as *mut u64).cast(),
                        (&mut p_norm as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        up_mix_fn,
                        (256, b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
            }
        }
        return Ok(HcMixOut::default());
    }
    // Item 2C: in BF16 HC prefill, fuse `hc_silu_div4` + NVFP4 block-16 quantize on
    // `s.hc_low [B, 256]` directly into `hc.up` cuBLASLt BF16-out GEMM (kills 78 launches).
    // V15 Batch 8B: Fused HC SiLU/4 + NVFP4 hc.up + mix reduce + quant + sh_gate + inject dot
    // eliminates 64 MiB write + 64 MiB read of `up_logits_bf16` on every sublayer!
    let use_wide_hc_up = k.fused_hc_up_mix_bf16_wide_v36_sm120.is_some()
        && ctx.use_sm120
        && should_use_wide_hc_up_mix_v36(b, ctx.sm_count, ctx.unified_memory);
    let fused_hc_up_fn = if use_wide_hc_up {
        k.fused_hc_up_mix_bf16_wide_v36_sm120.as_ref()
    } else if super::should_use_v34_fused_hc_up_mix(
        ctx.use_sm120,
        b,
        k.fused_hc_up_mix_bf16_v34_sm120.is_some(),
    ) {
        k.fused_hc_up_mix_bf16_v34_sm120.as_ref()
    } else {
        None
    };
    if hc_state.bf16_prefill
        && let (
            Some(fused_up_fn),
            DenseWeight::Nvfp4 {
                w: up_wbuf,
                scales: up_scbuf,
                tensor_scale: up_w_ts,
                n: up_n,
                k: up_k,
                ..
            },
        ) = (fused_hc_up_fn, &hc.up)
        && *up_n == (HC_COUNT * HIDDEN_SIZE) as i32
        && *up_k == HC_LOWRANK as i32
        && let Some((mut up_act_ts, mut up_combined_alpha)) = nvfp4_prefill_act_tensor_scale(*up_w_ts)
    {
        let mut quant_eligible: Option<(i32, f32)> = None;
        if !quant_weights.is_empty()
            && let Some(lt) = ctx.cublaslt_nvfp4
        {
            let b_gemm = cublaslt_nvfp4_bucket_m(b);
            if hc_mix_bf16_quant_buffers_fit(
                b,
                b_gemm,
                ctx.max_scratch_b,
                ctx.act_nvfp4_packed_bytes,
                ctx.act_nvfp4_scales_bytes,
            ) {
                for w in quant_weights {
                    if let DenseWeight::Nvfp4 {
                        scales_128x4: Some(w_swz),
                        tensor_scale,
                        n,
                        k: wk,
                        ..
                    } = w
                        && *wk == HIDDEN_SIZE as i32
                        && *n % 16 == 0
                        && let Some((act_ts, _)) = nvfp4_prefill_act_tensor_scale(*tensor_scale)
                        && (lt
                            .resolve_plan((*n, b_gemm, *wk), w_swz.device_ptr(), ctx.act_nvfp4_scales)
                            .is_some()
                            || lt
                                .resolve_plan_bf16((*n, b_gemm, *wk), w_swz.device_ptr(), ctx.act_nvfp4_scales)
                                .is_some())
                    {
                        quant_eligible = Some((b_gemm, act_ts));
                        break;
                    }
                }
            }
        }
        let b_gemm_pad = quant_eligible.map_or(b, |(bg, _)| bg);
        let (fused_grid, fused_block) = if use_wide_hc_up {
            (fused_hc_up_mix_bf16_wide_grid(b, b_gemm_pad), (128, 1, 1))
        } else {
            (super::fused_hc_up_mix_bf16_grid(b, b_gemm_pad), (256, 1, 1))
        };
        let mut m_pad = b_gemm_pad;
        let (mut p_packed, mut p_swz, mut act_ts_arg, prequant) = match quant_eligible {
            Some((b_gemm, act_ts)) => (
                ctx.act_nvfp4_packed,
                ctx.act_nvfp4_scales,
                act_ts,
                Some(PreQuantNvfp4 {
                    b_gemm,
                    k: HIDDEN_SIZE as i32,
                    act_ts,
                }),
            ),
            None => (0u64, 0u64, 0.0f32, None),
        };
        let skip_f32 = hc_mix_multi_should_skip_f32_out(true, extra.skip_f32 && prequant.is_some());
        let mut p_low = s.hc_low.device_ptr();
        let mut p_up_u8 = up_wbuf.device_ptr();
        let mut p_up_sc = up_scbuf.device_ptr();
        let mut p_norm_bf16 = hc_normed_bf16_ptr(s.hc_normed.device_ptr(), s.max_b, slot);
        let mut p_out_f32 = if skip_f32 { 0u64 } else { s.x_in.device_ptr() };
        let mut p_out_bf16 = if extra.want_bf16 { ctx.x_bf16_tmp } else { 0u64 };
        let (mut p_tap, mut tap_idx_arg, tap_captured) = match extra.tap_idx {
            Some(ti) if ctx.dflash2_taps_bf16 != 0 => (ctx.dflash2_taps_bf16, ti as i32, true),
            _ => (0u64, -1i32, false),
        };
        let linear_ready = extra.write_linear_nvfp4 && prequant.is_some();
        let (mut p_lin_sc, mut p_lin_gs) = if linear_ready {
            (s.v26_x_scales.device_ptr(), s.v26_x_gs.device_ptr())
        } else {
            (0u64, 0u64)
        };
        let (mut p_sh_gw, mut p_sh_gs, sh_gate_done) = match extra.shared_gate_w {
            Some(gw) => {
                if !hc_state.sh_gate_clean {
                    ctx.mem_ops.memset_zero_async(s.sh_gate_scalar.device_ptr(), (b as usize) * 4, stream)?;
                }
                hc_state.sh_gate_clean = false;
                (gw, s.sh_gate_scalar.device_ptr(), true)
            }
            None => {
                // On attn_hc, nb==0 zeroes `sh_gate_scalar` in place so the following mlp_hc
                // skips cuMemsetD8Async (eliminating 40 cuMemsetD8Async calls/step!).
                hc_state.sh_gate_clean = true;
                (0u64, s.sh_gate_scalar.device_ptr(), false)
            }
        };
        let (mut p_inj_w, mut p_inj_dot, inj_done) = match hc.inject.as_ref() {
            Some(DenseWeight::Bf16 { buf, .. }) => {
                if !hc_state.inject_alpha_clean {
                    ctx.mem_ops.memset_zero_async(s.hc_inject_alpha.device_ptr(), (b as usize) * HC_COUNT * 4, stream)?;
                }
                hc_state.inject_alpha_clean = false;
                (buf.device_ptr(), s.hc_inject_alpha.device_ptr(), true)
            }
            _ => (0u64, 0u64, false),
        };
        // SAFETY: Arguments match `fused_hc_up_mix_bf16_v34_sm120` (21 args).
        unsafe {
            let mut args = kernel_args![
                p_low, p_up_u8, p_up_sc, up_act_ts, up_combined_alpha,
                p_norm_bf16, p_out_f32, p_out_bf16, p_tap, tap_idx_arg,
                p_packed, p_swz, p_lin_sc, p_lin_gs,
                p_sh_gw, p_sh_gs, p_inj_w, p_inj_dot,
                act_ts_arg, b_arg, m_pad
            ];
            launch_pdl_if_supported(
                fused_up_fn,
                fused_grid,
                fused_block,
                0,
                stream,
                ctx.use_pdl,
                &mut args,
            )?;
        }
        hc_state.inject_alpha_ready = inj_done;
        return Ok(HcMixOut {
            x_fp16: None,
            x_nvfp4: prequant,
            x_bf16_ready: extra.want_bf16,
            tap_captured,
            linear_nvfp4_ready: linear_ready,
            sh_gate_scalar_done: sh_gate_done,
        });
    }

    let mut bf16_up_done = false;
    if hc_state.bf16_prefill
        && (k.hc_mix_reduce_bf16_multi_v34_sm120.is_some()
            || k.hc_mix_reduce_bf16_quant_v34_sm120.is_some())
        && let (
            Some(silu_q_fn),
            Some(lt),
            DenseWeight::Nvfp4 {
                scales_128x4: Some(w_swz),
                tensor_scale,
                n,
                k: wk,
                ..
            },
        ) = (
            k.hc_silu_div4_quant_nvfp4_v34_sm120.as_ref(),
            ctx.cublaslt_nvfp4,
            &hc.up,
        )
        && *wk == HC_LOWRANK as i32
        && *n % 16 == 0
    {
        let b_gemm = cublaslt_nvfp4_bucket_m(b);
        if hc_silu_div4_quant_buffers_fit(
            b,
            b_gemm,
            ctx.max_scratch_b,
            ctx.act_nvfp4_packed_bytes,
            ctx.act_nvfp4_scales_bytes,
        ) && let Some((mut act_ts, _)) = nvfp4_prefill_act_tensor_scale(*tensor_scale)
            && lt
                .resolve_plan_bf16((*n, b_gemm, *wk), w_swz.device_ptr(), ctx.act_nvfp4_scales)
                .is_some()
        {
            let (grid_x, mut m_pad) = hc_silu_div4_quant_launch_dims(b, b_gemm);
            let mut p_low = s.hc_low.device_ptr();
            let mut p_packed = ctx.act_nvfp4_packed;
            let mut p_swz = ctx.act_nvfp4_scales;
            // SAFETY: Kernel arguments match `hc_silu_div4_quant_nvfp4_v34_sm120` (6 args).
            unsafe {
                let mut args = kernel_args![p_low, p_packed, p_swz, act_ts, b_arg, m_pad];
                launch_pdl_if_supported(
                    silu_q_fn,
                    (grid_x, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            let pq = PreQuantNvfp4 {
                b_gemm,
                k: HC_LOWRANK as i32,
                act_ts,
            };
            if launch_dense_with_nvfp4_prequant_bf16_out(
                ctx,
                &hc.up,
                Some(pq),
                s.hc_up.device_ptr(),
            )? {
                bf16_up_done = true;
            }
        }
    }
    if !bf16_up_done {
        let mut p_low = s.hc_low.device_ptr();
        let mut tot = b * HC_LOWRANK as i32;
        // SAFETY: Kernel arguments match `hc_silu_div4`.
        unsafe {
            let mut args: [*mut c_void; 2] = [
                (&mut p_low as *mut u64).cast(),
                (&mut tot as *mut i32).cast(),
            ];
            k.hc_silu_div4.launch(
                ((tot as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )?;
        }
        if hc_state.bf16_prefill
            && (k.hc_mix_reduce_bf16_multi_v34_sm120.is_some()
                || k.hc_mix_reduce_bf16_quant_v34_sm120.is_some())
        {
            bf16_up_done = launch_dense_nvfp4_bf16_out(
                ctx,
                &hc.up,
                s.hc_low.device_ptr(),
                s.hc_up.device_ptr(),
                b,
            )?;
        }
    }
    if hc_state.bf16_prefill && bf16_up_done {
        let mut quant_eligible: Option<(i32, f32)> = None;
        if !quant_weights.is_empty()
            && let Some(lt) = ctx.cublaslt_nvfp4
        {
            let b_gemm = cublaslt_nvfp4_bucket_m(b);
            if hc_mix_bf16_quant_buffers_fit(
                b,
                b_gemm,
                ctx.max_scratch_b,
                ctx.act_nvfp4_packed_bytes,
                ctx.act_nvfp4_scales_bytes,
            ) {
                for w in quant_weights {
                    if let DenseWeight::Nvfp4 {
                        scales_128x4: Some(w_swz),
                        tensor_scale,
                        n,
                        k: wk,
                        ..
                    } = w
                        && *wk == HIDDEN_SIZE as i32
                        && *n % 16 == 0
                        && let Some((act_ts, _)) = nvfp4_prefill_act_tensor_scale(*tensor_scale)
                        && (lt
                            .resolve_plan(
                                (*n, b_gemm, *wk),
                                w_swz.device_ptr(),
                                ctx.act_nvfp4_scales,
                            )
                            .is_some()
                            || lt
                                .resolve_plan_bf16(
                                    (*n, b_gemm, *wk),
                                    w_swz.device_ptr(),
                                    ctx.act_nvfp4_scales,
                                )
                                .is_some())
                    {
                        quant_eligible = Some((b_gemm, act_ts));
                        break;
                    }
                }
            }
        }
        let (grid_x, mut m_pad) =
            hc_mix_bf16_quant_launch_dims(b, quant_eligible.map(|(bg, _)| bg));
        let (mut p_packed, mut p_swz, mut act_ts_arg, prequant) = match quant_eligible {
            Some((b_gemm, act_ts)) => (
                ctx.act_nvfp4_packed,
                ctx.act_nvfp4_scales,
                act_ts,
                Some(PreQuantNvfp4 {
                    b_gemm,
                    k: HIDDEN_SIZE as i32,
                    act_ts,
                }),
            ),
            None => (0u64, 0u64, 0.0f32, None),
        };
        let mut p_norm_bf16 = hc_normed_bf16_ptr(s.hc_normed.device_ptr(), s.max_b, slot);
        let mut p_up_bf16 = s.hc_up.device_ptr();
        if let Some(multi_fn) = k.hc_mix_reduce_bf16_multi_v34_sm120.as_ref() {
            let skip_f32 = hc_mix_multi_should_skip_f32_out(true, extra.skip_f32 && prequant.is_some());
            let mut p_out_f32 = if skip_f32 { 0u64 } else { s.x_in.device_ptr() };
            let mut p_out_bf16 = if extra.want_bf16 { ctx.x_bf16_tmp } else { 0u64 };
            let (mut p_tap, mut tap_idx_arg, tap_captured) = match extra.tap_idx {
                Some(ti) if ctx.dflash2_taps_bf16 != 0 => (ctx.dflash2_taps_bf16, ti as i32, true),
                _ => (0u64, -1i32, false),
            };
            let linear_ready = extra.write_linear_nvfp4 && prequant.is_some();
            let (mut p_lin_sc, mut p_lin_gs) = if linear_ready {
                (s.v26_x_scales.device_ptr(), s.v26_x_gs.device_ptr())
            } else {
                (0u64, 0u64)
            };
            let (mut p_sh_gw, mut p_sh_gs, sh_gate_done) = match extra.shared_gate_w {
                Some(gw) => (gw, s.sh_gate_scalar.device_ptr(), true),
                None => (0u64, 0u64, false),
            };
            let (mut p_inj_w, mut p_inj_alpha, inj_done) = match hc.inject.as_ref() {
                Some(DenseWeight::Bf16 { buf, .. }) => {
                    (buf.device_ptr(), s.hc_inject_alpha.device_ptr(), true)
                }
                _ => (0u64, 0u64, false),
            };
            // SAFETY: Kernel arguments match `hc_mix_reduce_bf16_multi_v34_sm120` (17 args).
            unsafe {
                let mut args = kernel_args![
                    p_norm_bf16,
                    p_up_bf16,
                    p_out_f32,
                    p_out_bf16,
                    p_tap,
                    tap_idx_arg,
                    p_packed,
                    p_swz,
                    p_lin_sc,
                    p_lin_gs,
                    p_sh_gw,
                    p_sh_gs,
                    act_ts_arg,
                    b_arg,
                    m_pad,
                    p_inj_w,
                    p_inj_alpha
                ];
                launch_pdl_if_supported(
                    multi_fn,
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            hc_state.inject_alpha_ready = inj_done;
            return Ok(HcMixOut {
                x_fp16: None,
                x_nvfp4: prequant,
                x_bf16_ready: extra.want_bf16,
                tap_captured,
                linear_nvfp4_ready: linear_ready,
                sh_gate_scalar_done: sh_gate_done,
            });
        }
        if let Some(mix_bf16_fn) = k.hc_mix_reduce_bf16_quant_v34_sm120.as_ref() {
            let mut p_out = s.x_in.device_ptr();
            // SAFETY: Kernel arguments match `hc_mix_reduce_bf16_quant_v34_sm120` (8 args).
            unsafe {
                let mut args = kernel_args![
                    p_norm_bf16, p_up_bf16, p_out, p_packed, p_swz, act_ts_arg, b_arg, m_pad
                ];
                launch_pdl_if_supported(
                    mix_bf16_fn,
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            return Ok(HcMixOut {
                x_fp16: None,
                x_nvfp4: prequant,
                ..HcMixOut::default()
            });
        }
    }
    launch_dense(ctx, &hc.up, s.hc_low.device_ptr(), s.hc_up.device_ptr(), b)?;
    let mut p_up = s.hc_up.device_ptr();
    let mut p_out = s.x_in.device_ptr();
    // SAFETY: Kernel arguments match `hc_mix_reduce_4x2048`.
    unsafe {
        let mut args: [*mut c_void; 4] = [
            (&mut p_norm as *mut u64).cast(),
            (&mut p_up as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        k.hc_mix_reduce_4x2048
            .launch((b as u32, 8, 1), (256, 1, 1), 0, stream, &mut args)?;
    }
    Ok(HcMixOut::default())
}

pub(in crate::gpu_engine) fn hc_inject_rmsnorm_v7_path(
    ctx: &DenseCtx<'_>,
    prev_hc: &HcWeightsGpu,
    next_hc: &HcWeightsGpu,
    b: i32,
) -> Option<HcInjectNormDownPath> {
    let inject = prev_hc.inject.as_ref()?;
    let next_down_nvfp4 = matches!(
        &next_hc.down,
        DenseWeight::Nvfp4 { n, k, .. }
            if *n == HC_LOWRANK as i32 && *k == (HC_COUNT * HIDDEN_SIZE) as i32
    );
    let caps = ctx.k.fp16x_caps();
    let has_down_fp16x = select_nvfp4_fp16x_gemv_kernel(
        ctx.use_sm120,
        b,
        HC_LOWRANK as i32,
        (HC_COUNT * HIDDEN_SIZE) as i32,
        caps,
    )
    .is_some();
    select_hc_inject_rmsnorm_v7_path(
        ctx.use_sm120,
        b,
        matches!(inject, DenseWeight::Bf16 { .. }),
        matches!(inject, DenseWeight::Fp8 { .. }),
        next_down_nvfp4 && has_down_fp16x,
        ctx.k.fused_hc_inject_rmsnorm_fp16_bf16_sm120.is_some(),
        ctx.k.fused_hc_inject_rmsnorm_fp16_fp8_sm120.is_some(),
    )
}

/// How the MLP block of a layer leaves its HC boundary.
#[derive(Clone, Copy)]
pub(in crate::gpu_engine) enum HcExit<'a> {
    /// V7 inject + norm (in place) + small-N down into the next block.
    V7(&'a HcWeightsGpu, HcInjectNormDownPath),
    /// V29 wide inject + norm (in place, `B > 8`) + dense down into the next block.
    WideV29(&'a HcWeightsGpu),
    /// Plain inject + combine; the next block runs its own norm + down.
    Combine,
}

/// `true` when `prev_hc`'s BF16 inject of a `b`-row forward runs the V29 wide inject +
/// RMSNorm (`B > 8`, where the V7 / V14 kernels stop).
pub(in crate::gpu_engine) fn hc_wide_v29_ok(ctx: &DenseCtx<'_>, prev_hc: &HcWeightsGpu, b: i32) -> bool {
    should_use_v29_hc_wide(ctx.v29.hc_inject_wide, b)
        && matches!(prev_hc.inject, Some(DenseWeight::Bf16 { .. }))
}

/// V29 HC boundary for `B > 8`: `fused_hc_inject_rmsnorm_wide_v29_sm120` updates
/// `s.hc_streams` in place and writes the next block's F32 normed streams into the other
/// `hc_normed` buffer (no FP16 copy), then `next_hc.down` projects them into `s.hc_low`. The
/// next block's `launch_hc_mix` skips its own RMSNorm + down (replaces inject + combine +
/// `grouped_gemma_rmsnorm_8192`).
/// Enters BF16 HC prefill mode at Layer 1 entry: converts FP32 `s.hc_streams` -> BF16 in
/// `s.hc_normed_alt`, computes BF16 `hc_normed[Primary]` in `s.hc_normed`, fuses NVFP4
/// block-16 swizzled quantization for `layer1_hc.down`, and launches `layer1_hc.down`.
pub(in crate::gpu_engine) fn launch_enter_bf16_hc_prefill(
    ctx: &DenseCtx<'_>,
    layer1_hc: &HcWeightsGpu,
    s: &ScratchGpu,
    b: i32,
    hc_state: &mut HcPingPongState,
) -> Result<bool> {
    let (
        Some(enter_fn),
        Some(lt),
        DenseWeight::Nvfp4 {
            w: wbuf,
            scales: w_sc,
            scales_128x4: Some(w_swz),
            tensor_scale,
            n,
            k: kdim,
            ..
        },
    ) = (
        ctx.k.grouped_gemma_rmsnorm_f32_to_bf16_quant_v34_sm120.as_ref(),
        ctx.cublaslt_nvfp4,
        &layer1_hc.down,
    )
    else {
        return Ok(false);
    };
    let b_gemm = cublaslt_nvfp4_bucket_m(b);
    if b_gemm > ctx.max_scratch_b || *kdim != (HC_COUNT * HIDDEN_SIZE) as i32 || *n % 16 != 0 {
        return Ok(false);
    }
    let Some((mut act_ts, combined_alpha)) = nvfp4_prefill_act_tensor_scale(*tensor_scale) else {
        return Ok(false);
    };
    let Some(plan) = lt.resolve_plan((*n, b_gemm, *kdim), w_swz.device_ptr(), ctx.act_nvfp4_scales) else {
        return Ok(false);
    };
    let k_blocks_padded = ((*kdim as usize) / 16).div_ceil(4) * 4;
    let m_scales_padded = (b_gemm as usize).div_ceil(128) * 128;
    if (b_gemm as usize) * ((*kdim as usize) / 2) > ctx.act_nvfp4_packed_bytes
        || m_scales_padded * k_blocks_padded > ctx.act_nvfp4_scales_bytes
    {
        return Ok(false);
    }

    let mut p_hs_f32 = s.hc_streams.device_ptr();
    let mut p_norm_w = layer1_hc.hc_norm.device_ptr();
    let mut p_hs_bf16 = s.hc_normed_alt.device_ptr();
    let mut p_norm_bf16 = hc_normed_bf16_ptr(s.hc_normed.device_ptr(), s.max_b, HcBufSlot::Primary);
    let mut p_packed = ctx.act_nvfp4_packed;
    let mut p_swz = ctx.act_nvfp4_scales;
    let mut eps = 1e-6f32;
    let mut b_arg = b;
    let mut m_pad = b_gemm;
    // SAFETY: Arguments match `grouped_gemma_rmsnorm_f32_to_bf16_quant_v34_sm120` (10 args).
    unsafe {
        let mut args = kernel_args![
            p_hs_f32, p_norm_w, p_hs_bf16, p_norm_bf16, p_packed, p_swz, act_ts, eps, b_arg, m_pad
        ];
        launch_pdl_if_supported(
            enter_fn,
            (4, m_scales_padded as u32, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    if let Some(small_n_fn) = ctx.k.nvfp4_w4a4_small_n_v36_sm120.as_ref()
        && should_use_small_n_w4a4_v36(b, *n, *kdim, ctx.sm_count, ctx.unified_memory)
    {
        launch_small_n_w4a4_v36(
            ctx,
            small_n_fn,
            (
                wbuf.device_ptr(),
                w_sc.device_ptr(),
                ctx.act_nvfp4_packed,
                ctx.act_nvfp4_scales,
                s.hc_low.device_ptr(),
            ),
            combined_alpha,
            (*n, *kdim, b),
        )?;
    } else {
        let ok = lt.gemm_nvfp4_f32_with_plan(
            Nvfp4GemmArgs {
                w_packed: wbuf.device_ptr(),
                w_scales_128x4: w_swz.device_ptr(),
                x_packed: ctx.act_nvfp4_packed,
                x_scales_128x4: ctx.act_nvfp4_scales,
                y_f32: s.hc_low.device_ptr(),
                alpha: combined_alpha,
            },
            &plan,
            ctx.stream,
        )?;
        if !ok {
            bail!("BF16 HC prefill entry cuBLASLt hc.down failed");
        }
    }
    hc_state.enter_bf16_prefill();
    Ok(true)
}

pub(in crate::gpu_engine) fn launch_hc_inject_rmsnorm_wide_v29(
    ctx: &DenseCtx<'_>,
    prev_hc: &HcWeightsGpu,
    next_hc: &HcWeightsGpu,
    s: &ScratchGpu,
    b: i32,
    hc_state: &mut HcPingPongState,
) -> Result<()> {
    let Some(DenseWeight::Bf16 { buf: inject, .. }) = prev_hc.inject.as_ref() else {
        bail!("V29 wide HC inject needs a BF16 inject");
    };
    debug_assert_eq!(hc_state.streams, HcBufSlot::Primary);
    let dst_slot = hc_state.slot.flipped();
    if hc_state.bf16_prefill
        && let (
            Some(bf16_fn),
            Some(lt),
            DenseWeight::Nvfp4 {
                w: wbuf,
                scales: w_sc,
                scales_128x4: Some(w_swz),
                tensor_scale,
                n,
                k: kdim,
                ..
            },
        ) = (
            ctx.k.fused_hc_inject_rmsnorm_bf16_quant_v34_sm120.as_ref(),
            ctx.cublaslt_nvfp4,
            &next_hc.down,
        )
        && *kdim == (HC_COUNT * HIDDEN_SIZE) as i32
        && *n % 16 == 0
    {
        let b_gemm = cublaslt_nvfp4_bucket_m(b);
        let k_blocks_padded = ((*kdim as usize) / 16).div_ceil(4) * 4;
        let m_scales_padded = (b_gemm as usize).div_ceil(128) * 128;
        if b_gemm <= ctx.max_scratch_b
            && (b_gemm as usize) * ((*kdim as usize) / 2) <= ctx.act_nvfp4_packed_bytes
            && m_scales_padded * k_blocks_padded <= ctx.act_nvfp4_scales_bytes
            && let Some((mut act_ts, combined_alpha)) = nvfp4_prefill_act_tensor_scale(*tensor_scale)
            && let Some(plan) = lt.resolve_plan((*n, b_gemm, *kdim), w_swz.device_ptr(), ctx.act_nvfp4_scales)
        {
            let mut p_inject = inject.device_ptr();
            let mut p_prev_norm = hc_normed_bf16_ptr(s.hc_normed.device_ptr(), s.max_b, hc_state.slot);
            let mut p_bo = s.block_out.device_ptr();
            let mut p_hs_bf16 = s.hc_normed_alt.device_ptr();
            let mut p_next_norm_w = next_hc.hc_norm.device_ptr();
            let mut p_next_norm = hc_normed_bf16_ptr(s.hc_normed.device_ptr(), s.max_b, dst_slot);
            let mut p_packed = ctx.act_nvfp4_packed;
            let mut p_swz = ctx.act_nvfp4_scales;
            let mut eps = 1e-6f32;
            let mut b_arg = b;
            let mut m_pad = b_gemm;
            let mut p_precomp_alpha = if hc_state.inject_alpha_ready {
                hc_state.inject_alpha_ready = false;
                hc_state.inject_alpha_clean = true;
                s.hc_inject_alpha.device_ptr()
            } else {
                0u64
            };
            // SAFETY: Arguments match `fused_hc_inject_rmsnorm_bf16_quant_v34_sm120` (13 args).
            unsafe {
                let mut args = kernel_args![
                    p_inject, p_prev_norm, p_bo, p_hs_bf16, p_next_norm_w, p_next_norm,
                    p_packed, p_swz, act_ts, eps, b_arg, m_pad, p_precomp_alpha
                ];
                launch_pdl_if_supported(
                    bf16_fn,
                    (4, m_scales_padded as u32, 1),
                    (256, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            if let Some(small_n_fn) = ctx.k.nvfp4_w4a4_small_n_v36_sm120.as_ref()
                && should_use_small_n_w4a4_v36(b, *n, *kdim, ctx.sm_count, ctx.unified_memory)
            {
                launch_small_n_w4a4_v36(
                    ctx,
                    small_n_fn,
                    (
                        wbuf.device_ptr(),
                        w_sc.device_ptr(),
                        ctx.act_nvfp4_packed,
                        ctx.act_nvfp4_scales,
                        s.hc_low.device_ptr(),
                    ),
                    combined_alpha,
                    (*n, *kdim, b),
                )?;
            } else {
                let ok = lt.gemm_nvfp4_f32_with_plan(
                    Nvfp4GemmArgs {
                        w_packed: wbuf.device_ptr(),
                        w_scales_128x4: w_swz.device_ptr(),
                        x_packed: ctx.act_nvfp4_packed,
                        x_scales_128x4: ctx.act_nvfp4_scales,
                        y_f32: s.hc_low.device_ptr(),
                        alpha: combined_alpha,
                    },
                    &plan,
                    ctx.stream,
                )?;
                if !ok {
                    bail!("BF16 HC prefill cuBLASLt next_hc.down failed");
                }
            }
            hc_state.advance_fused_inject_norm_down();
            return Ok(());
        }
    }
    let mut p_inject = inject.device_ptr();
    let mut p_prev_norm = s.hc_normed_ptr(hc_state.slot);
    let mut p_bo = s.block_out.device_ptr();
    let mut p_hc_streams = s.hc_streams.device_ptr();
    let mut p_next_norm_w = next_hc.hc_norm.device_ptr();
    let mut p_next_norm = s.hc_normed_ptr(dst_slot);
    let mut p_next_norm_fp16 = 0u64;
    let mut eps = 1e-6f32;
    let mut b_arg = b;
    debug_assert_ne!(p_prev_norm, p_next_norm);
    launch_v29(
        ctx.k,
        V29_HC_INJECT_WIDE,
        v29_hc_inject_dims(b),
        ctx.stream,
        ctx.use_pdl,
        &mut kernel_args![
            p_inject, p_prev_norm, p_bo, p_hc_streams, p_next_norm_w, p_next_norm,
            p_next_norm_fp16, eps, b_arg
        ],
    )?;
    launch_dense(ctx, &next_hc.down, p_next_norm, s.hc_low.device_ptr(), b)?;
    hc_state.advance_fused_inject_norm_down();
    Ok(())
}

/// Runs the attention HC boundary of `layer` and returns how its MLP exit must run.
pub(in crate::gpu_engine) fn launch_attn_hc_boundary<'a>(
    ctx: &DenseCtx<'_>,
    layer: &LayerGpu,
    next_hc: Option<&'a HcWeightsGpu>,
    s: &ScratchGpu,
    b: i32,
    hc_state: &mut HcPingPongState,
) -> Result<HcExit<'a>> {
    if let Some(path_a) = hc_inject_rmsnorm_v7_path(ctx, &layer.attn_hc, &layer.mlp_hc, b) {
        launch_hc_inject_rmsnorm_v7(
            ctx,
            &layer.attn_hc,
            &layer.mlp_hc,
            s,
            b,
            hc_state,
            path_a,
        )?;
    } else if hc_wide_v29_ok(ctx, &layer.attn_hc, b) {
        launch_hc_inject_rmsnorm_wide_v29(ctx, &layer.attn_hc, &layer.mlp_hc, s, b, hc_state)?;
    } else {
        launch_hc_combine(ctx, &layer.attn_hc, s, b, hc_state.slot)?;
    }
    Ok(next_hc
        .and_then(|next| {
            hc_inject_rmsnorm_v7_path(ctx, &layer.mlp_hc, next, b)
                .map(|path_b| HcExit::V7(next, path_b))
                .or_else(|| hc_wide_v29_ok(ctx, &layer.mlp_hc, b).then_some(HcExit::WideV29(next)))
        })
        .unwrap_or(HcExit::Combine))
}

/// V7 2-launch HC boundary:
/// 1. 4-block `fused_hc_inject_rmsnorm_fp16_{bf16,fp8}_sm120` updates `s.hc_streams` in-place
///    and emits disjoint `next_hc_normed` (F32) + `s.x_bf16_tmp` (FP16).
/// 2. 256-block `gemv_nvfp4_fp16x_small_n_{b1,batched}_sm120` projects `next_hc.down [256, 8192]`
///    directly from `s.x_bf16_tmp` across `B = 1..=8` with a single weight read.
pub(in crate::gpu_engine) fn launch_hc_inject_rmsnorm_v7(
    ctx: &DenseCtx<'_>,
    prev_hc: &HcWeightsGpu,
    next_hc: &HcWeightsGpu,
    s: &ScratchGpu,
    b: i32,
    hc_state: &mut HcPingPongState,
    path: HcInjectNormDownPath,
) -> Result<()> {
    let inject = prev_hc
        .inject
        .as_ref()
        .ok_or_else(|| anyhow!("missing HC inject weights"))?;

    let src_slot = hc_state.slot;
    let dst_slot = src_slot.flipped();
    let mut p_prev_norm = s.hc_normed_ptr(src_slot);
    let mut p_bo = s.block_out.device_ptr();
    let mut p_hc_streams = s.hc_streams.device_ptr();
    let mut p_next_norm_w = next_hc.hc_norm.device_ptr();
    let mut p_next_norm = s.hc_normed_ptr(dst_slot);
    let mut p_next_norm_fp16 = s.x_bf16_tmp.device_ptr();
    let mut eps = 1e-6f32;
    let mut b_arg = b;
    debug_assert_ne!(p_prev_norm, p_next_norm);

    match path {
        HcInjectNormDownPath::Bf16 => {
            let DenseWeight::Bf16 { buf, .. } = inject else {
                bail!("missing BF16 fused_hc_inject_rmsnorm_fp16 weight");
            };
            let use_cluster4 = !ctx.unified_memory
                && ctx.sm_count >= 120
                && (1..=16).contains(&b)
                && ctx.k.fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a.is_some();
            let (fused_fn, grid, block) = if use_cluster4 {
                (
                    ctx.k
                        .fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a
                        .as_ref()
                        .expect("checked above"),
                    (16u32, b as u32, 1u32),
                    (128u32, 1u32, 1u32),
                )
            } else {
                let Some(f) = ctx.k.fused_hc_inject_rmsnorm_fp16_bf16_sm120.as_ref() else {
                    bail!("missing BF16 fused_hc_inject_rmsnorm_fp16 kernel");
                };
                (f, hc_inject_rmsnorm_grid(b), (256u32, 1u32, 1u32))
            };
            let mut pw = buf.device_ptr();
            // SAFETY: Kernel arguments match `fused_hc_inject_rmsnorm_fp16_bf16_sm120` and
            // its 4-CTA cluster drop-in `fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a` (9 args).
            unsafe {
                let mut args: [*mut c_void; 9] = [
                    (&mut pw as *mut u64).cast(),
                    (&mut p_prev_norm as *mut u64).cast(),
                    (&mut p_bo as *mut u64).cast(),
                    (&mut p_hc_streams as *mut u64).cast(),
                    (&mut p_next_norm_w as *mut u64).cast(),
                    (&mut p_next_norm as *mut u64).cast(),
                    (&mut p_next_norm_fp16 as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    fused_fn,
                    grid,
                    block,
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
        }
        HcInjectNormDownPath::Fp8 => {
            let (DenseWeight::Fp8 { w, scales, .. }, Some(fused_fn)) = (
                inject,
                ctx.k.fused_hc_inject_rmsnorm_fp16_fp8_sm120.as_ref(),
            ) else {
                bail!("missing FP8 fused_hc_inject_rmsnorm_fp16 kernel or weight");
            };
            let mut pw = w.device_ptr();
            let mut ps = scales.device_ptr();
            // SAFETY: Kernel arguments match `fused_hc_inject_rmsnorm_fp16_fp8_sm120` (10 args).
            unsafe {
                let mut args: [*mut c_void; 10] = [
                    (&mut pw as *mut u64).cast(),
                    (&mut ps as *mut u64).cast(),
                    (&mut p_prev_norm as *mut u64).cast(),
                    (&mut p_bo as *mut u64).cast(),
                    (&mut p_hc_streams as *mut u64).cast(),
                    (&mut p_next_norm_w as *mut u64).cast(),
                    (&mut p_next_norm as *mut u64).cast(),
                    (&mut p_next_norm_fp16 as *mut u64).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    fused_fn,
                    hc_inject_rmsnorm_grid(b),
                    (256, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
        }
    }

    if v21_hc_down_up_mix_ok(ctx, next_hc, b) {
        // `next_hc.down` runs inside the next block's V21 fused down + up_mix, which reads
        // the FP16 normed streams this inject wrote to `s.x_bf16_tmp`.
        hc_state.advance_inject_norm_defer_down_v21();
        return Ok(());
    }
    let launched = launch_dense_nvfp4_fp16x(
        ctx,
        &next_hc.down,
        s.x_bf16_tmp.device_ptr(),
        s.hc_low.device_ptr(),
        b,
    )?;
    if !launched {
        launch_dense(ctx, &next_hc.down, p_next_norm, s.hc_low.device_ptr(), b)?;
    }
    hc_state.advance_fused_inject_norm_down();
    Ok(())
}

/// [`should_use_v21_hc_down_up_mix`] for `hc`'s NVFP4 `hc.down` and `hc.up`.
pub(in crate::gpu_engine) fn v21_hc_down_up_mix_ok(ctx: &DenseCtx<'_>, hc: &HcWeightsGpu, b: i32) -> bool {
    let (DenseWeight::Nvfp4 { n, k, .. }, DenseWeight::Nvfp4 { .. }) = (&hc.down, &hc.up) else {
        return false;
    };
    should_use_v21_hc_down_up_mix(
        ctx.v21_hc_fused,
        ctx.v17_gate(),
        ctx.use_sm120,
        b,
        *n,
        *k,
        ctx.k.fused_hc_down_up_mix_tc_b8_v21_sm120.is_some()
            && ctx.k.fused_hc_up_mix_tc_b8_v18_sm120.is_some(),
    )
}

/// Deadlock-free 2-phase V21 `hc.down` (4-CTA Blackwell cluster DSMEM, 48 CTAs = 1.00 wave)
/// followed by V18 `hc.up` + mix on the same stream: eliminates the P0 128-CTA spinlock.
pub(in crate::gpu_engine) fn launch_hc_down_up_mix_v21(
    ctx: &DenseCtx<'_>,
    hc: &HcWeightsGpu,
    s: &ScratchGpu,
    normed: u64,
    b: i32,
) -> Result<u64> {
    let (
        Some(func),
        Some(up_mix_fn),
        DenseWeight::Nvfp4 {
            w: down_w,
            scales: down_sc,
            tensor_scale: down_ts,
            n: down_n,
            ..
        },
        DenseWeight::Nvfp4 {
            w: up_w,
            scales: up_sc,
            tensor_scale: up_ts,
            ..
        },
    ) = (
        ctx.k.fused_hc_down_up_mix_tc_b8_v21_sm120.as_ref(),
        ctx.k.fused_hc_up_mix_tc_b8_v18_sm120.as_ref(),
        &hc.down,
        &hc.up,
    )
    else {
        bail!("V21 fused HC down + up_mix needs `{V21_HC_DOWN_UP_MIX_TC_B8}`, `{V18_HC_UP_MIX_TC_B8}`, and NVFP4 hc.down / hc.up");
    };
    let mut p_dw = down_w.device_ptr();
    let mut p_ds = down_sc.device_ptr();
    let mut dts = *down_ts;
    let mut p_x = s.x_bf16_tmp.device_ptr();
    let mut p_uw = up_w.device_ptr();
    let mut p_us = up_sc.device_ptr();
    let mut uts = *up_ts;
    let mut p_norm = normed;
    let mut p_out = s.x_in.device_ptr();
    let mut p_out_fp16 = s.x_bf16_tmp.device_ptr();
    let mut p_low_f32 = s.hc_low.device_ptr();
    let mut p_low_fp16 = ctx.hc_low_fp16;
    let mut p_done = ctx.hc_down_up_done;
    let mut b_arg = b;
    let mut n_arg = *down_n;
    let mut args: [*mut c_void; 15] = [
        (&mut p_dw as *mut u64).cast(),
        (&mut p_ds as *mut u64).cast(),
        (&mut dts as *mut f32).cast(),
        (&mut p_x as *mut u64).cast(),
        (&mut p_uw as *mut u64).cast(),
        (&mut p_us as *mut u64).cast(),
        (&mut uts as *mut f32).cast(),
        (&mut p_norm as *mut u64).cast(),
        (&mut p_out as *mut u64).cast(),
        (&mut p_out_fp16 as *mut u64).cast(),
        (&mut p_low_f32 as *mut u64).cast(),
        (&mut p_low_fp16 as *mut u64).cast(),
        (&mut p_done as *mut u64).cast(),
        (&mut b_arg as *mut i32).cast(),
        (&mut n_arg as *mut i32).cast(),
    ];
    // RTX 5090 128-CTA single-launch fused `hc_down + hc_up_mix` (128 < 170 SMs resident,
    // eliminates 79 launches/step on single-stream B=1..=8).
    if ctx.sm_grid.sm_count >= 120
        && (1..=8).contains(&b)
        && let Some(hc128_fn) = ctx.k.fused_hc_down_up_mix_128_rtx5090_sm120a.as_ref()
    {
        let mut p_partials = s.hc_low_partials.device_ptr();
        let mut args_128: [*mut c_void; 15] = [
            (&mut p_dw as *mut u64).cast(),
            (&mut p_ds as *mut u64).cast(),
            (&mut dts as *mut f32).cast(),
            (&mut p_x as *mut u64).cast(),
            (&mut p_uw as *mut u64).cast(),
            (&mut p_us as *mut u64).cast(),
            (&mut uts as *mut f32).cast(),
            (&mut p_norm as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_out_fp16 as *mut u64).cast(),
            (&mut p_partials as *mut u64).cast(),
            (&mut p_low_fp16 as *mut u64).cast(),
            (&mut p_done as *mut u64).cast(),
            (&mut b_arg as *mut i32).cast(),
            (&mut n_arg as *mut i32).cast(),
        ];
        // SAFETY: Matches `fused_hc_down_up_mix_128_rtx5090_sm120a` (15 args, 128 CTAs < 170 SMs).
        unsafe {
            launch_pdl_if_supported(
                hc128_fn,
                (128, 1, 1),
                (128, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args_128,
            )?;
        }
        return Ok(p_out_fp16);
    }
    let (grid, block) = v21_hc_down_up_mix_launch();
    // SAFETY: Phase 1 matches `fused_hc_down_up_mix_tc_b8_v21_sm120` (15 args, 4-CTA DSMEM
    // cluster reduction writing pre-SiLU F32 `s.hc_low` and post-SiLU FP16 `ctx.hc_low_fp16`).
    unsafe {
        launch_pdl_if_supported(func, grid, block, 0, ctx.stream, ctx.use_pdl, &mut args)?;
    }
    let (up_grid, up_block) = v18_hc_up_mix_launch();
    let mut up_args: [*mut c_void; 8] = [
        (&mut p_uw as *mut u64).cast(),
        (&mut p_us as *mut u64).cast(),
        (&mut uts as *mut f32).cast(),
        (&mut p_low_f32 as *mut u64).cast(),
        (&mut p_norm as *mut u64).cast(),
        (&mut p_out as *mut u64).cast(),
        (&mut p_out_fp16 as *mut u64).cast(),
        (&mut b_arg as *mut i32).cast(),
    ];
    // SAFETY: Phase 2 matches `fused_hc_up_mix_tc_b8_v18_sm120` (8 args) ordered after Phase 1
    // on the same CUDA stream (zero 128-CTA spinlock deadlock).
    unsafe {
        launch_pdl_if_supported(
            up_mix_fn,
            up_grid,
            up_block,
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut up_args,
        )?;
    }
    Ok(s.x_bf16_tmp.device_ptr())
}

pub(in crate::gpu_engine) fn launch_hc_combine(
    ctx: &DenseCtx<'_>,
    hc: &HcWeightsGpu,
    s: &ScratchGpu,
    b: i32,
    slot: HcBufSlot,
) -> Result<()> {
    let inject = hc
        .inject
        .as_ref()
        .ok_or_else(|| anyhow!("missing HC inject weights"))?;
    let mut b_arg = b;

    let path = select_hc_inject_combine_path(
        ctx.use_sm120,
        b,
        matches!(inject, DenseWeight::Bf16 { .. }),
        matches!(inject, DenseWeight::Fp8 { .. }),
        ctx.k.fused_hc_inject_combine_bf16_b1.is_some(),
        ctx.k.fused_hc_inject_combine_fp8_b1.is_some(),
    );
    match path {
        HcInjectCombinePath::FusedBf16B1 => {
            if let (DenseWeight::Bf16 { buf, .. }, Some(fused_fn)) =
                (inject, ctx.k.fused_hc_inject_combine_bf16_b1.as_ref())
            {
                let mut pw = buf.device_ptr();
                let mut p_norm = s.hc_normed_ptr(slot);
                let mut p_bo = s.block_out.device_ptr();
                let mut p_res = s.hc_streams.device_ptr();
                // SAFETY: Kernel arguments match `fused_hc_inject_combine_bf16_b1` (4 args).
                unsafe {
                    let mut args: [*mut c_void; 4] = [
                        (&mut pw as *mut u64).cast(),
                        (&mut p_norm as *mut u64).cast(),
                        (&mut p_bo as *mut u64).cast(),
                        (&mut p_res as *mut u64).cast(),
                    ];
                    launch_pdl_if_supported(
                        fused_fn,
                        (4, b as u32, 1),
                        (256, 1, 1),
                        0,
                        ctx.stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
                return Ok(());
            }
        }
        HcInjectCombinePath::FusedFp8B1 => {
            if let (DenseWeight::Fp8 { w, scales, .. }, Some(fused_fn)) =
                (inject, ctx.k.fused_hc_inject_combine_fp8_b1.as_ref())
            {
                let mut pw = w.device_ptr();
                let mut ps = scales.device_ptr();
                let mut p_norm = s.hc_normed_ptr(slot);
                let mut p_bo = s.block_out.device_ptr();
                let mut p_res = s.hc_streams.device_ptr();
                // SAFETY: Kernel arguments match `fused_hc_inject_combine_fp8_b1` (5 args).
                unsafe {
                    let mut args: [*mut c_void; 5] = [
                        (&mut pw as *mut u64).cast(),
                        (&mut ps as *mut u64).cast(),
                        (&mut p_norm as *mut u64).cast(),
                        (&mut p_bo as *mut u64).cast(),
                        (&mut p_res as *mut u64).cast(),
                    ];
                    launch_pdl_if_supported(
                        fused_fn,
                        (4, b as u32, 1),
                        (256, 1, 1),
                        0,
                        ctx.stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
                return Ok(());
            }
        }
        HcInjectCombinePath::Legacy => {}
    }

    if b == 1
        && let DenseWeight::Bf16 { buf, .. } = inject
    {
        let mut pw = buf.device_ptr();
        let mut p_norm = s.hc_normed_ptr(slot);
        let mut p_part = s.hc_up.device_ptr();
        let mut p_res = s.hc_streams.device_ptr();
        let mut p_bo = s.block_out.device_ptr();
        // SAFETY: Kernel arguments match split-K BF16 HC combine kernels.
        unsafe {
            let mut args1: [*mut c_void; 4] = [
                (&mut pw as *mut u64).cast(),
                (&mut p_norm as *mut u64).cast(),
                (&mut p_part as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            ctx.k.hc_inject_splitk32_bf16.launch(
                (32, 4, 1),
                (32, 1, 1),
                0,
                ctx.stream,
                &mut args1,
            )?;
            let mut args2: [*mut c_void; 4] = [
                (&mut p_res as *mut u64).cast(),
                (&mut p_bo as *mut u64).cast(),
                (&mut p_part as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            ctx.k.fused_hc_combine_from_splitk32_4x2048.launch(
                (1, 32, 1),
                (64, 1, 1),
                0,
                ctx.stream,
                &mut args2,
            )?;
        }
        return Ok(());
    }
    launch_dense(
        ctx,
        inject,
        s.hc_normed_ptr(slot),
        s.hc_inject.device_ptr(),
        b,
    )?;
    let mut p_res = s.hc_streams.device_ptr();
    let mut p_bo = s.block_out.device_ptr();
    let mut p_inj = s.hc_inject.device_ptr();
    // SAFETY: Kernel arguments match `hc_combine_4x2048`.
    unsafe {
        let mut args: [*mut c_void; 4] = [
            (&mut p_res as *mut u64).cast(),
            (&mut p_bo as *mut u64).cast(),
            (&mut p_inj as *mut u64).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        ctx.k.hc_combine_4x2048.launch(
            (b as u32, 8, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            &mut args,
        )?;
    }
    Ok(())
}

/// PLE key / value projections of `b` Engram rows into `s.qkv_buf` (`[b, 8192]`) and
/// `s.block_out` (`[b, 2048]`).
pub(in crate::gpu_engine) fn launch_ple_projections(
    ctx: &DenseCtx<'_>,
    ple: &PleLayer1Gpu,
    s: &ScratchGpu,
    b: i32,
) -> Result<()> {
    let x_f32 = s.ple_engram_in.device_ptr();
    let x_fp16 = if ctx.ple_engram_fp16_ready
        && ctx.use_sm120
        && (1..=MAX_DECODE_BATCH as i32).contains(&b)
    {
        Some(s.ple_engram_fp16.device_ptr())
    } else {
        preconvert_x_fp16_for_weights(ctx, x_f32, b, &[&ple.key_proj, &ple.value_proj])?
    };
    let x_nvfp4 = prequantize_x_nvfp4(ctx, x_f32, b, &[&ple.key_proj, &ple.value_proj])?;
    launch_dense_with_nvfp4_prequant(
        ctx,
        &ple.key_proj,
        x_f32,
        x_fp16,
        x_nvfp4,
        s.qkv_buf.device_ptr(),
        b,
    )?;
    launch_dense_with_nvfp4_prequant(
        ctx,
        &ple.value_proj,
        x_f32,
        x_fp16,
        x_nvfp4,
        s.block_out.device_ptr(),
        b,
    )
}

/// Layer-1 PLE / Engram for a continuous batch: projections for all `ple_conv_states.len()`
/// rows at once, then the exact `B = 1` PLE kernel per row on that slot's own `[8192, 9]`
/// conv state (the dilated conv is per sequence, so rows must not share it).
/// Layer-1 PLE for `C` slots. With `fused_ple_engram_layer1_multi_slot_v14_sm120` it is one
/// launch reading the `[C]` conv pointers from `ple_ptr_table` (already uploaded); otherwise
/// one launch per row with the pointer as a kernel argument.
pub(in crate::gpu_engine) fn dispatch_ple_engram_layer1_multi_slot(
    ctx: &DenseCtx<'_>,
    ple: &PleLayer1Gpu,
    s: &ScratchGpu,
    ple_conv_states: &[u64],
    ple_ptr_table: u64,
) -> Result<()> {
    let c = ple_conv_states.len();
    launch_ple_projections(ctx, ple, s, c as i32)?;
    if let Some(multi_fn) = ctx.k.fused_ple_engram_layer1_multi_slot_v14_sm120.as_ref() {
        let mut p_hc = s.hc_streams.device_ptr();
        let mut p_k = s.qkv_buf.device_ptr();
        let mut p_v = s.block_out.device_ptr();
        let mut p_nq = ple.norm_query.device_ptr();
        let mut p_nk = ple.norm_key.device_ptr();
        let mut p_nc = ple.norm_conv.device_ptr();
        let mut p_cw = ple.conv1d.device_ptr();
        let mut p_tbl = ple_ptr_table;
        let mut eps = 1e-6f32;
        let mut c_arg = c as i32;
        let (grid, block) = v14_ple_multi_slot_launch(c);
        // SAFETY: Kernel arguments match `fused_ple_engram_layer1_multi_slot_v14_sm120`
        // (10 args): the `fused_ple_engram_layer1_exact_4x2048` layout with arg 8 a `[C]`
        // u64 device table of per-row conv states and arg 10 `C`.
        unsafe {
            let mut args: [*mut c_void; 10] = [
                (&mut p_hc as *mut u64).cast(),
                (&mut p_k as *mut u64).cast(),
                (&mut p_v as *mut u64).cast(),
                (&mut p_nq as *mut u64).cast(),
                (&mut p_nk as *mut u64).cast(),
                (&mut p_nc as *mut u64).cast(),
                (&mut p_cw as *mut u64).cast(),
                (&mut p_tbl as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut c_arg as *mut i32).cast(),
            ];
            multi_fn.launch(grid, block, 0, ctx.stream, &mut args)?;
        }
        return Ok(());
    }
    for (row, &conv_state) in ple_conv_states.iter().enumerate() {
        let mut p_hc = s.hc_streams.device_ptr() + (row * HC_STREAM_BYTES) as u64;
        let mut p_k = s.qkv_buf.device_ptr() + (row * HC_COUNT * HIDDEN_SIZE * 4) as u64;
        let mut p_v = s.block_out.device_ptr() + (row * HIDDEN_SIZE * 4) as u64;
        let mut p_nq = ple.norm_query.device_ptr();
        let mut p_nk = ple.norm_key.device_ptr();
        let mut p_nc = ple.norm_conv.device_ptr();
        let mut p_cw = ple.conv1d.device_ptr();
        let mut p_cs = conv_state;
        let mut eps = 1e-6f32;
        let mut b_arg = 1i32;
        // SAFETY: Kernel arguments match `fused_ple_engram_layer1_exact_4x2048` (10 args);
        // every pointer is offset to row `row` of its `[C, ...]` buffer.
        unsafe {
            let mut args: [*mut c_void; 10] = [
                (&mut p_hc as *mut u64).cast(),
                (&mut p_k as *mut u64).cast(),
                (&mut p_v as *mut u64).cast(),
                (&mut p_nq as *mut u64).cast(),
                (&mut p_nk as *mut u64).cast(),
                (&mut p_nc as *mut u64).cast(),
                (&mut p_cw as *mut u64).cast(),
                (&mut p_cs as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            ctx.k.fused_ple_engram_layer1_exact_4x2048.launch(
                (4, 1, 1),
                (256, 1, 1),
                0,
                ctx.stream,
                &mut args,
            )?;
        }
    }
    Ok(())
}

pub(in crate::gpu_engine) fn dispatch_ple_engram_layer1(
    ctx: &DenseCtx<'_>,
    ple: &PleLayer1Gpu,
    s: &ScratchGpu,
    b: i32,
) -> Result<()> {
    launch_ple_projections(ctx, ple, s, b)?;
    dispatch_ple_engram_conv_offset(ctx, ple, s, 0, b)
}

pub(in crate::gpu_engine) fn dispatch_ple_engram_conv_offset(
    ctx: &DenseCtx<'_>,
    ple: &PleLayer1Gpu,
    s: &ScratchGpu,
    row_offset: usize,
    b: i32,
) -> Result<()> {
    let mut p_hc = s.hc_streams.device_ptr() + (row_offset * HC_COUNT * HIDDEN_SIZE * 4) as u64;
    let mut p_k = s.qkv_buf.device_ptr() + (row_offset * 8192 * 4) as u64;
    let mut p_v = s.block_out.device_ptr() + (row_offset * HIDDEN_SIZE * 4) as u64;
    let mut p_nq = ple.norm_query.device_ptr();
    let mut p_nk = ple.norm_key.device_ptr();
    let mut p_nc = ple.norm_conv.device_ptr();
    let mut p_cw = ple.conv1d.device_ptr();
    let mut p_cs = ple.conv_state.device_ptr();
    let mut eps = 1e-6f32;
    let mut b_arg = b;

    if should_use_v9_ple_prefill(
        ctx.use_sm120,
        b,
        ctx.k.ple_engram_layer1_prep_gate_prefill_sm120.is_some()
            && ctx.k.ple_engram_layer1_prefill_2d_sm120.is_some()
            && ctx.k.ple_engram_layer1_update_conv_sm120.is_some(),
    ) && let (Some(prep_fn), Some(pref_2d_fn), Some(upd_fn)) = (
        ctx.k.ple_engram_layer1_prep_gate_prefill_sm120.as_ref(),
        ctx.k.ple_engram_layer1_prefill_2d_sm120.as_ref(),
        ctx.k.ple_engram_layer1_update_conv_sm120.as_ref(),
    ) {
        let mut p_gi = s.ple_gate_inv.device_ptr() + (row_offset * 8 * 4) as u64;
        let mut unused_flags = 0i32;
        // SAFETY: Kernel arguments match `ple_engram_layer1_prep_gate_prefill_sm120` (9 args).
        unsafe {
            let mut args_prep: [*mut c_void; 9] = [
                (&mut p_hc as *mut u64).cast(),
                (&mut p_k as *mut u64).cast(),
                (&mut p_v as *mut u64).cast(),
                (&mut p_nq as *mut u64).cast(),
                (&mut p_nk as *mut u64).cast(),
                (&mut p_gi as *mut u64).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut unused_flags as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                prep_fn,
                (4, b as u32, 1),
                (256, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args_prep,
            )?;
        }
        // SAFETY: Kernel arguments match `ple_engram_layer1_prefill_2d_sm120` (7 args).
        unsafe {
            let mut args_2d: [*mut c_void; 7] = [
                (&mut p_hc as *mut u64).cast(),
                (&mut p_v as *mut u64).cast(),
                (&mut p_gi as *mut u64).cast(),
                (&mut p_nc as *mut u64).cast(),
                (&mut p_cw as *mut u64).cast(),
                (&mut p_cs as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                pref_2d_fn,
                (32, b as u32, 1),
                (256, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args_2d,
            )?;
        }
        // SAFETY: Kernel arguments match `ple_engram_layer1_update_conv_sm120` (5 args).
        unsafe {
            let mut args_upd: [*mut c_void; 5] = [
                (&mut p_v as *mut u64).cast(),
                (&mut p_gi as *mut u64).cast(),
                (&mut p_nc as *mut u64).cast(),
                (&mut p_cs as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                upd_fn,
                (32, 1, 1),
                (256, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args_upd,
            )?;
        }
        return Ok(());
    }

    // SAFETY: Kernel arguments match `fused_ple_engram_layer1_exact_4x2048` (`conv_state [8192, 9]`).
    unsafe {
        let mut args: [*mut c_void; 10] = [
            (&mut p_hc as *mut u64).cast(),
            (&mut p_k as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_nq as *mut u64).cast(),
            (&mut p_nk as *mut u64).cast(),
            (&mut p_nc as *mut u64).cast(),
            (&mut p_cw as *mut u64).cast(),
            (&mut p_cs as *mut u64).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        ctx.k.fused_ple_engram_layer1_exact_4x2048.launch(
            (4, 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            &mut args,
        )?;
    }
    Ok(())
}

/// Executes the dynamic-`start_pos` full-attention core (Q/K GemmaRMSNorm + 3D mRoPE + KV write
/// + FlashAttention or Split-KV FP8 decode). Shared by both eager execution and CUDA Graph decode.
/// Shared gate for Batch 3C full-attention BF16 QKV, FP8 `q_rot`, in-place BF16 `gate`, and
/// fused NVFP4 `o_proj` epilogue. Called by `pre_attn`, `attn_core`, and `post_attn` so all
/// three (including across piecewise CUDA Graph segment boundaries) always agree identically.
pub(in crate::gpu_engine) fn full_attn_bf16_nvfp4_ready(
    ctx: &DenseCtx<'_>,
    fa: &FullAttnGpu,
    b: i32,
) -> Option<(i32, f32)> {
    let kernels_loaded = ctx.k.full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120.is_some()
        && ctx
            .k
            .full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120
            .is_some()
        && ctx
            .k
            .full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120
            .is_some()
        && ctx.k.quantize_f32_to_nvfp4_block16_swizzled_padded.is_some();
    let fp8_kv = fa.kv_dtype == KvCacheDType::FP8E4M3
        && fa.k_scales.is_some()
        && fa.v_scales.is_some();
    let allowed = match ctx.multi_slot {
        None => should_use_v34_full_attn_bf16_nvfp4_prefill(
            ctx.use_sm120,
            b,
            true,
            fp8_kv,
            kernels_loaded,
        ),
        Some(MultiSlotLayer::MixedAttn { decode_c, .. }) => {
            should_use_v34_mixed_full_attn_bf16_nvfp4(
                ctx.use_sm120,
                b,
                b - decode_c,
                fp8_kv,
                ctx.k
                    .full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120
                    .is_some(),
                kernels_loaded,
            )
        }
        Some(_) => false,
    };
    if !allowed {
        return None;
    }
    let lt = ctx.cublaslt_nvfp4?;
    let b_gemm = cublaslt_nvfp4_bucket_m(b);
    if !full_attn_oproj_nvfp4_buffers_fit(
        b_gemm,
        ctx.max_scratch_b,
        ctx.act_nvfp4_packed_bytes,
        ctx.act_nvfp4_scales_bytes,
    ) {
        return None;
    }
    for w in [&fa.q_proj, &fa.k_proj, &fa.v_proj] {
        let DenseWeight::Nvfp4 {
            scales_128x4: Some(w_swz),
            tensor_scale,
            n,
            k: kdim,
            ..
        } = w
        else {
            return None;
        };
        if *kdim != HIDDEN_SIZE as i32
            || *n % 16 != 0
            || nvfp4_prefill_act_tensor_scale(*tensor_scale).is_none()
            || lt
                .resolve_plan_bf16((*n, b_gemm, *kdim), w_swz.device_ptr(), ctx.act_nvfp4_scales)
                .is_none()
        {
            return None;
        }
    }
    let DenseWeight::Nvfp4 {
        scales_128x4: Some(o_swz),
        tensor_scale: o_ts,
        n: o_n,
        k: o_k,
        ..
    } = &fa.o_proj
    else {
        return None;
    };
    if *o_k != 4096 || *o_n % 16 != 0 {
        return None;
    }
    let (o_act_ts, _) = nvfp4_prefill_act_tensor_scale(*o_ts)?;
    lt.resolve_plan((*o_n, b_gemm, *o_k), o_swz.device_ptr(), ctx.act_nvfp4_scales)?;
    Some((b_gemm, o_act_ts))
}

pub(in crate::gpu_engine) fn dispatch_full_attn_core(
    ctx: &DenseCtx<'_>,
    fa: &FullAttnGpu,
    s: &ScratchGpu,
    pos_ptrs: (u64, u64, u64),
    row_offset: usize,
    b: i32,
    start_pos: i32,
) -> Result<()> {
    let k = ctx.k;
    let stream = ctx.stream;
    let mut b_arg = b;
    let mut p_qg = s.qkv_buf.device_ptr() + (row_offset * 8192 * 4) as u64;
    let mut p_k = s.k_buf.device_ptr() + (row_offset * 512 * 4) as u64;
    let mut p_v = s.v_buf.device_ptr() + (row_offset * 512 * 4) as u64;
    let mut p_qn = fa.q_norm.device_ptr();
    let mut p_kn = fa.k_norm.device_ptr();
    let (mut p_pt, mut p_ph, mut p_pw) = (
        pos_ptrs.0 + (row_offset * 4) as u64,
        pos_ptrs.1 + (row_offset * 4) as u64,
        pos_ptrs.2 + (row_offset * 4) as u64,
    );
    let mut p_qrot = s.q_rot_buf.device_ptr() + (row_offset * 4096 * 4) as u64;
    let mut p_gate = s.gate_buf.device_ptr() + (row_offset * 4096 * 4) as u64;
    let mut p_kc = fa.k_cache.device_ptr();
    let mut p_vc = fa.v_cache.device_ptr();
    let mut p_out = s.attn_out.device_ptr() + (row_offset * 4096 * 4) as u64;
    let mut sp = start_pos;

    let total_b_for_ready = b + row_offset as i32;
    let bf16_ready_ok = (row_offset == 0 || matches!(ctx.multi_slot, Some(MultiSlotLayer::MixedAttn { .. })))
        .then(|| full_attn_bf16_nvfp4_ready(ctx, fa, total_b_for_ready))
        .flatten();
    if let Some((b_gemm, mut act_ts)) = bf16_ready_ok
        && let (
            Some(ks),
            Some(vs),
            Some(prep_bf16_fn),
            Some(dense_q_fn),
            Some(sparse_q_fn),
        ) = (
            fa.k_scales.as_ref(),
            fa.v_scales.as_ref(),
            k.full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120.as_ref(),
            k.full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120
                .as_ref(),
            k.full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120
                .as_ref(),
        )
    {
        // BF16 Q/K/V buffers use 2-byte element stride when row_offset > 0 (`MixedAttn`).
        let mut p_qg_bf16 = s.qkv_buf.device_ptr() + (row_offset * 8192 * 2) as u64;
        let mut p_k_bf16 = s.k_buf.device_ptr() + (row_offset * 512 * 2) as u64;
        let mut p_v_bf16 = s.v_buf.device_ptr() + (row_offset * 512 * 2) as u64;
        let mut p_qrot_pref = s.q_rot_buf.device_ptr();
        let mut p_gate_pref = s.gate_buf.device_ptr();
        let mut p_ks = ks.device_ptr();
        let mut p_vs = vs.device_ptr();
        // Phase 1 (V15 Batch 3C / 9A): read BF16 Q/K/V, emit FP8 E4M3 `q_rot` into `s.q_rot_buf`
        // and `q_scales [B, 16]` into `s.gate_buf` (zero gate_buf copy!).
        // SAFETY: Arguments match `full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120` (16 args).
        unsafe {
            let mut args_prep = kernel_args![
                p_qg_bf16, p_k_bf16, p_v_bf16, p_qn, p_kn, p_pt, p_ph, p_pw, p_qrot_pref,
                p_gate_pref, p_kc, p_ks, p_vc, p_vs, sp, b_arg
            ];
            launch_pdl_if_supported(
                prep_bf16_fn,
                (16, b as u32, 1),
                (256, 1, 1),
                0,
                stream,
                ctx.use_pdl,
                &mut args_prep,
            )?;
        }
        // Phase 2 (V15 Batch 3C / 9A): FP8 Q in + in-place BF16 gate from `s.qkv_buf` + fused NVFP4
        // block-16 swizzled quantize epilogue at `dst_row_offset` into `act_nvfp4_packed`/`act_nvfp4_scales`!
        let mut p_packed = ctx.act_nvfp4_packed;
        let mut p_swz = ctx.act_nvfp4_scales;
        let mut m_pad = b_gemm;
        let mut dst_row_off = row_offset as i32;
        let flash_grid = if row_offset == 0 {
            full_attn_flash_nvfp4_grid(b, b_gemm)
        } else {
            ((b as u32).div_ceil(2), 2, 1)
        };
        if let Some(qsa) = ctx.qsa.as_ref().filter(|q| q.sparse) {
            let mut p_sel = qsa.selected;
            let mut p_nsel = qsa.num_selected;
            if should_use_qsa_sparse_tok1_v36(
                ctx.use_sm120,
                ctx.sm_grid.sm_count,
                b,
                k.full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120
                    .is_some(),
            ) {
                let t1_fn = k
                    .full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120
                    .as_ref()
                    .expect("checked above");
                let t1_grid = if row_offset == 0 {
                    full_attn_flash_qsa_tok1_grid(b, b_gemm)
                } else {
                    (b.max(1) as u32, 2, 1)
                };
                // SAFETY: Arguments match `full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120` (16 args).
                unsafe {
                    let mut args = kernel_args![
                        p_qrot_pref, p_gate_pref, p_qg_bf16, p_kc, p_ks, p_vc, p_vs, p_sel,
                        p_nsel, p_packed, p_swz, act_ts, sp, b_arg, m_pad, dst_row_off
                    ];
                    launch_pdl_if_supported(
                        t1_fn,
                        t1_grid,
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
            } else {
                // SAFETY: Arguments match `full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120` (16 args).
                unsafe {
                    let mut args = kernel_args![
                        p_qrot_pref, p_gate_pref, p_qg_bf16, p_kc, p_ks, p_vc, p_vs, p_sel,
                        p_nsel, p_packed, p_swz, act_ts, sp, b_arg, m_pad, dst_row_off
                    ];
                    launch_pdl_if_supported(
                        sparse_q_fn,
                        flash_grid,
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
            }
        } else {
            // SAFETY: Arguments match `full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120` (14 args).
            unsafe {
                let mut args = kernel_args![
                    p_qrot_pref, p_gate_pref, p_qg_bf16, p_kc, p_ks, p_vc, p_vs, p_packed,
                    p_swz, act_ts, sp, b_arg, m_pad, dst_row_off
                ];
                launch_pdl_if_supported(
                    dense_q_fn,
                    flash_grid,
                    (128, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
        }
        return Ok(());
    }

    if fa.kv_dtype == KvCacheDType::FP8E4M3
        && let (Some(ks), Some(vs), Some(prep_fp8), Some(flash_fp8)) = (
            fa.k_scales.as_ref(),
            fa.v_scales.as_ref(),
            k.full_attn_prep_mrope_kv_fp8_d256.as_ref(),
            k.full_attn_flash_fp8_d256.as_ref(),
        )
    {
        let mut p_ks = ks.device_ptr();
        let mut p_vs = vs.device_ptr();
        // Phase 1: Q/K GemmaRMSNorm + 3D mRoPE + dynamic per-token-head FP8 E4M3 KV write.
        // SAFETY: Kernel arguments match `full_attn_prep_mrope_kv_fp8_d256`.
        unsafe {
            let mut args_prep: [*mut c_void; 16] = [
                (&mut p_qg as *mut u64).cast(),
                (&mut p_k as *mut u64).cast(),
                (&mut p_v as *mut u64).cast(),
                (&mut p_qn as *mut u64).cast(),
                (&mut p_kn as *mut u64).cast(),
                (&mut p_pt as *mut u64).cast(),
                (&mut p_ph as *mut u64).cast(),
                (&mut p_pw as *mut u64).cast(),
                (&mut p_qrot as *mut u64).cast(),
                (&mut p_gate as *mut u64).cast(),
                (&mut p_kc as *mut u64).cast(),
                (&mut p_ks as *mut u64).cast(),
                (&mut p_vc as *mut u64).cast(),
                (&mut p_vs as *mut u64).cast(),
                (&mut sp as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                prep_fp8,
                (16, b as u32, 1),
                (256, 1, 1),
                0,
                stream,
                ctx.use_pdl,
                &mut args_prep,
            )?;
        }

        // Phase 2: QSA sparse attention over the indexer's top-512 blocks (single-stream
        // prefill past 2,048 tokens), Split-KV FP8 decode (saturates 170 SMs on long
        // sequences) or FP8 FlashAttention.
        if let Some(qsa) = ctx.qsa.as_ref().filter(|q| q.sparse) {
            let mut p_sel = qsa.selected;
            let mut p_nsel = qsa.num_selected;
            if should_use_v34_qsa_sparse_prefill_pair2(
                ctx.use_sm120,
                b,
                k.full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120.is_some(),
            ) {
                let pair2_fn = k
                    .full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120
                    .as_ref()
                    .expect("checked by should_use_v34_qsa_sparse_prefill_pair2");
                // SAFETY: Arguments match `full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120` (11 args).
                unsafe {
                    let mut args = kernel_args![
                        p_qrot, p_gate, p_kc, p_ks, p_vc, p_vs, p_sel, p_nsel, p_out, sp, b_arg
                    ];
                    launch_pdl_if_supported(
                        pair2_fn,
                        (2, (b as u32).div_ceil(2), 1),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
            } else {
                launch_v26(
                    k,
                    V26_QSA_SPARSE_PREFILL,
                    ((2, b as u32, 1), (128, 1, 1)),
                    stream,
                    ctx.use_pdl,
                    &mut kernel_args![p_qrot, p_gate, p_kc, p_ks, p_vc, p_vs, p_sel, p_nsel, p_out, sp, b_arg],
                )?;
            }
        } else if row_offset == 0
            && should_use_long_ctx_gqa_shared_decode(
                ctx.use_sm120,
                b,
                start_pos,
                k.full_attn_decode_fp8_tc_b8_v20_sm120.is_some()
                    || k.v30[super::V30_FULL_ATTN_BATCHED4].is_some(),
            )
            && let Some(reduce_fn) = k.full_attn_splitkv_reduce_d256.as_ref()
        {
            let ns = long_ctx_gqa_shared_decode_splits(b);
            let mut d_seq_pos_ptr =
                s.d_decode_ctrl.device_ptr() + DECODE_CTRL_SEQ_POS_BYTE_OFF as u64;
            ctx.mem_ops
                .memcpy_htod_async(d_seq_pos_ptr, &start_pos.to_ne_bytes(), stream)?;
            let (gqa_fn, (dec_grid, dec_block)) = if (3..=4).contains(&b)
                && let Some(b4) = k.v30[super::V30_FULL_ATTN_BATCHED4].as_ref()
            {
                (b4, ((2, ns as u32, (b as u32).div_ceil(4)), (128, 1, 1)))
            } else if let Some(tc) = k.full_attn_decode_fp8_tc_b8_v20_sm120.as_ref() {
                (tc, v20_full_attn_tc_launch(b as usize, ns))
            } else {
                let b4 = k.v30[super::V30_FULL_ATTN_BATCHED4]
                    .as_ref()
                    .expect("checked by should_use_long_ctx_gqa_shared_decode");
                (b4, ((2, ns as u32, (b as u32).div_ceil(4)), (128, 1, 1)))
            };
            let mut p_out_fp16_null = 0u64;
            let mut p_part_o = s.splitkv_out.device_ptr();
            let mut p_part_m = s.splitkv_m.device_ptr();
            let mut p_part_l = s.splitkv_l.device_ptr();
            // SAFETY: Kernel arguments match `full_attn_decode_fp8_tc_b8_v20_sm120` and
            // `full_attn_decode_fp8_batched4_v30_sm120` (13 args, same ABI).
            unsafe {
                let mut args_dec: [*mut c_void; 13] = [
                    (&mut p_qrot as *mut u64).cast(),
                    (&mut p_gate as *mut u64).cast(),
                    (&mut p_kc as *mut u64).cast(),
                    (&mut p_ks as *mut u64).cast(),
                    (&mut p_vc as *mut u64).cast(),
                    (&mut p_vs as *mut u64).cast(),
                    (&mut p_out as *mut u64).cast(),
                    (&mut p_out_fp16_null as *mut u64).cast(),
                    (&mut p_part_o as *mut u64).cast(),
                    (&mut p_part_m as *mut u64).cast(),
                    (&mut p_part_l as *mut u64).cast(),
                    (&mut d_seq_pos_ptr as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    gqa_fn,
                    dec_grid,
                    dec_block,
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args_dec,
                )?;
            }
            let mut ns_arg = ns;
            // SAFETY: Kernel arguments match `full_attn_splitkv_reduce_d256` (7 args).
            unsafe {
                let mut args_red: [*mut c_void; 7] = [
                    (&mut p_part_o as *mut u64).cast(),
                    (&mut p_part_m as *mut u64).cast(),
                    (&mut p_part_l as *mut u64).cast(),
                    (&mut p_gate as *mut u64).cast(),
                    (&mut p_out as *mut u64).cast(),
                    (&mut ns_arg as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    reduce_fn,
                    (16, b as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args_red,
                )?;
            }
        } else if b <= MAX_DECODE_BATCH as i32
            && let (Some(decode_fp8), Some(reduce_fn)) = (
                k.fused_full_attn_decode_fp8_d256.as_ref(),
                k.full_attn_splitkv_reduce_d256.as_ref(),
            )
        {
            let total_kv = (start_pos + b).max(1) as usize;
            let num_splits = if ctx.use_sm120 && total_kv >= 512 {
                (total_kv / 256).clamp(1, MAX_SPLITKV_SPLITS)
            } else {
                1
            };
            let mut p_part_o = s.splitkv_out.device_ptr();
            let mut p_part_m = s.splitkv_m.device_ptr();
            let mut p_part_l = s.splitkv_l.device_ptr();
            // SAFETY: Kernel arguments match `fused_full_attn_decode_fp8_d256`.
            unsafe {
                let mut args_dec: [*mut c_void; 12] = [
                    (&mut p_qrot as *mut u64).cast(),
                    (&mut p_gate as *mut u64).cast(),
                    (&mut p_kc as *mut u64).cast(),
                    (&mut p_ks as *mut u64).cast(),
                    (&mut p_vc as *mut u64).cast(),
                    (&mut p_vs as *mut u64).cast(),
                    (&mut p_out as *mut u64).cast(),
                    (&mut p_part_o as *mut u64).cast(),
                    (&mut p_part_m as *mut u64).cast(),
                    (&mut p_part_l as *mut u64).cast(),
                    (&mut sp as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    decode_fp8,
                    (16, num_splits as u32, b as u32),
                    (256, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args_dec,
                )?;
            }
            if num_splits > 1 {
                let mut ns_arg = num_splits as i32;
                // SAFETY: Kernel arguments match `full_attn_splitkv_reduce_d256`.
                unsafe {
                    let mut args_red: [*mut c_void; 7] = [
                        (&mut p_part_o as *mut u64).cast(),
                        (&mut p_part_m as *mut u64).cast(),
                        (&mut p_part_l as *mut u64).cast(),
                        (&mut p_gate as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut ns_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        reduce_fn,
                        (16, b as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args_red,
                    )?;
                }
            }
        } else if b >= 64
            && should_use_v9_full_attn_tc_prefill(
                ctx.use_sm120,
                b,
                k.v34[V34_FULL_ATTN_FLASH_FP8_GQA8_PREFILL].is_some(),
            )
        {
            // V34 native Blackwell FP8 m16n8k32 GQA-8 prefill FlashAttention (1 CTA per KV
            // head = 8x fewer K/V loads, 1D TMA K/V staging, exact same 9 args).
            launch_v34(
                k,
                V34_FULL_ATTN_FLASH_FP8_GQA8_PREFILL,
                ((2, (b as u32).div_ceil(2), 1), (128, 1, 1)),
                stream,
                ctx.use_pdl,
                &mut kernel_args![p_qrot, p_gate, p_kc, p_ks, p_vc, p_vs, p_out, sp, b_arg],
            )?;
        } else if should_use_v9_full_attn_tc_prefill(
            ctx.use_sm120,
            b,
            k.full_attn_flash_fp8_tc_prefill_d256_sm120.is_some(),
        ) && let Some(tc_flash_fn) =
            k.full_attn_flash_fp8_tc_prefill_d256_sm120.as_ref()
        {
            // V9 BF16 Tensor Core FlashAttention-2 (`Br = 32, Bc = 32`, exact same 9 args).
            // SAFETY: Kernel arguments match `full_attn_flash_fp8_tc_prefill_d256_sm120` (9 args).
            unsafe {
                let mut args_flash: [*mut c_void; 9] = [
                    (&mut p_qrot as *mut u64).cast(),
                    (&mut p_gate as *mut u64).cast(),
                    (&mut p_kc as *mut u64).cast(),
                    (&mut p_ks as *mut u64).cast(),
                    (&mut p_vc as *mut u64).cast(),
                    (&mut p_vs as *mut u64).cast(),
                    (&mut p_out as *mut u64).cast(),
                    (&mut sp as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    tc_flash_fn,
                    (16, (b as u32).div_ceil(32), 1),
                    (128, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args_flash,
                )?;
            }
        } else {
            // SAFETY: Kernel arguments match `full_attn_flash_fp8_d256`.
            unsafe {
                let mut args_flash: [*mut c_void; 9] = [
                    (&mut p_qrot as *mut u64).cast(),
                    (&mut p_gate as *mut u64).cast(),
                    (&mut p_kc as *mut u64).cast(),
                    (&mut p_ks as *mut u64).cast(),
                    (&mut p_vc as *mut u64).cast(),
                    (&mut p_vs as *mut u64).cast(),
                    (&mut p_out as *mut u64).cast(),
                    (&mut sp as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    flash_fp8,
                    (16, b as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args_flash,
                )?;
            }
        }
        return Ok(());
    }

    // Standard BF16 KV path (default on GB10 Spark or when cubin has no FP8 KV kernels).
    // SAFETY: Kernel arguments match `full_attn_prep_mrope_kv_d256`.
    unsafe {
        let mut args_prep: [*mut c_void; 14] = [
            (&mut p_qg as *mut u64).cast(),
            (&mut p_k as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_qn as *mut u64).cast(),
            (&mut p_kn as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_ph as *mut u64).cast(),
            (&mut p_pw as *mut u64).cast(),
            (&mut p_qrot as *mut u64).cast(),
            (&mut p_gate as *mut u64).cast(),
            (&mut p_kc as *mut u64).cast(),
            (&mut p_vc as *mut u64).cast(),
            (&mut sp as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        k.full_attn_prep_mrope_kv_d256.launch(
            (16, b as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args_prep,
        )?;
    }

    // SAFETY: Kernel arguments match `full_attn_flash_d256`.
    unsafe {
        let mut args_flash: [*mut c_void; 7] = [
            (&mut p_qrot as *mut u64).cast(),
            (&mut p_gate as *mut u64).cast(),
            (&mut p_kc as *mut u64).cast(),
            (&mut p_vc as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut sp as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        k.full_attn_flash_d256.launch(
            (16, b as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args_flash,
        )?;
    }
    Ok(())
}

/// Device-pointer `d_seq_pos` FP8 full-attention core safe for 100% unbroken 40-layer CUDA
/// Graph capture across `B = 1..=8`:
/// - When `qsa_sparse` is `Some(qsa)`, runs `_devpos` FP8 QSA indexer + 188-SM Split-K Top-512
///   + `full_attn_qsa_sparse_decode_devpos_v35_sm120` directly inside the CUDA Graph!
/// - Otherwise uses V7 multi-split `fused_full_attn_decode_fp8_d256_batched_devpos` +
///   `full_attn_splitkv_reduce_fp16_d256`, returning `Ok(Some(s.x_bf16_tmp))`.
pub(in crate::gpu_engine) fn dispatch_full_attn_core_devpos(
    ctx: &DenseCtx<'_>,
    fa: &FullAttnGpu,
    s: &ScratchGpu,
    pos_ptrs: (u64, u64, u64),
    d_seq_pos_ptr: u64,
    b: i32,
    qsa_sparse: Option<&QsaLayerCtx<'_>>,
) -> Result<Option<u64>> {
    let k = ctx.k;
    let stream = ctx.stream;
    let (Some(ks), Some(vs), Some(prep_fn)) = (
        fa.k_scales.as_ref(),
        fa.v_scales.as_ref(),
        k.full_attn_prep_mrope_kv_fp8_d256_devpos.as_ref(),
    ) else {
        bail!("dispatch_full_attn_core_devpos requires FP8 KV cache and _devpos kernels");
    };

    let mut b_arg = b;
    let mut p_qg = s.qkv_buf.device_ptr();
    let mut p_k = s.k_buf.device_ptr();
    let mut p_v = s.v_buf.device_ptr();
    let mut p_qn = fa.q_norm.device_ptr();
    let mut p_kn = fa.k_norm.device_ptr();
    let (mut p_pt, mut p_ph, mut p_pw) = pos_ptrs;
    let mut p_qrot = s.q_rot_buf.device_ptr();
    let mut p_gate = s.gate_buf.device_ptr();
    let mut p_kc = fa.k_cache.device_ptr();
    let mut p_ks = ks.device_ptr();
    let mut p_vc = fa.v_cache.device_ptr();
    let mut p_vs = vs.device_ptr();
    let mut p_out = s.attn_out.device_ptr();
    let mut p_seq_pos = d_seq_pos_ptr;

    // SAFETY: Kernel arguments match `full_attn_prep_mrope_kv_fp8_d256_devpos` (16 args).
    unsafe {
        let mut args_prep: [*mut c_void; 16] = [
            (&mut p_qg as *mut u64).cast(),
            (&mut p_k as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_qn as *mut u64).cast(),
            (&mut p_kn as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_ph as *mut u64).cast(),
            (&mut p_pw as *mut u64).cast(),
            (&mut p_qrot as *mut u64).cast(),
            (&mut p_gate as *mut u64).cast(),
            (&mut p_kc as *mut u64).cast(),
            (&mut p_ks as *mut u64).cast(),
            (&mut p_vc as *mut u64).cast(),
            (&mut p_vs as *mut u64).cast(),
            (&mut p_seq_pos as *mut u64).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            prep_fn,
            (16, b as u32, 1),
            (256, 1, 1),
            0,
            stream,
            ctx.use_pdl,
            &mut args_prep,
        )?;
    }

    if let Some(qsa) = qsa_sparse
        && qsa.fp8_cache
        && let (Some(qsa_dec_fn), Some(reduce_fp16_fn)) = (
            k.full_attn_qsa_sparse_decode_devpos_v35_sm120.as_ref(),
            k.full_attn_splitkv_reduce_fp16_d256.as_ref(),
        )
    {
        dispatch_qsa_indexer_devpos(ctx, qsa, s, pos_ptrs, b)?;
        let mut p_sel = qsa.selected;
        let mut p_nsel = qsa.num_selected;
        let mut p_out_fp16_null = 0u64;
        let mut p_out_fp16 = if ctx.use_sm120 {
            s.x_bf16_tmp.device_ptr()
        } else {
            0u64
        };
        let mut p_part_o = s.splitkv_out.device_ptr();
        let mut p_part_m = s.splitkv_m.device_ptr();
        let mut p_part_l = s.splitkv_l.device_ptr();
        let mut num_splits: i32 = super::qsa_sparse_decode_num_splits(ctx.sm_count, b);
        // SAFETY: Arguments match `full_attn_qsa_sparse_decode_devpos_v35_sm120` (16 args).
        unsafe {
            let mut args = kernel_args![
                p_qrot, p_gate, p_kc, p_ks, p_vc, p_vs, p_sel, p_nsel, p_out, p_out_fp16_null,
                p_part_o, p_part_m, p_part_l, p_seq_pos, num_splits, b_arg
            ];
            launch_pdl_if_supported(
                qsa_dec_fn,
                (2, b as u32, num_splits as u32),
                (128, 1, 1),
                0,
                stream,
                ctx.use_pdl,
                &mut args,
            )?;
        }
        // SAFETY: Arguments match `full_attn_splitkv_reduce_fp16_d256` (8 args).
        unsafe {
            let mut args_red = kernel_args![
                p_part_o, p_part_m, p_part_l, p_gate, p_out, p_out_fp16, num_splits, b_arg
            ];
            launch_pdl_if_supported(
                reduce_fp16_fn,
                (16, b as u32, 1),
                (256, 1, 1),
                0,
                stream,
                ctx.use_pdl,
                &mut args_red,
            )?;
        }
        return Ok((p_out_fp16 != 0).then_some(p_out_fp16));
    }

    if (1..=MAX_DECODE_BATCH as i32).contains(&b)
        && let (Some((batched_fn, (dec_grid, dec_block), ns)), Some(reduce_fp16_fn)) = (
            k.full_attn_decode_batched_launch(ctx, b),
            k.full_attn_splitkv_reduce_fp16_d256.as_ref(),
        )
    {
        let mut ns_arg = ns;
        let mut p_out_fp16_null = 0u64;
        let mut p_out_fp16 = if ctx.use_sm120 {
            s.x_bf16_tmp.device_ptr()
        } else {
            0u64
        };
        let mut p_part_o = s.splitkv_out.device_ptr();
        let mut p_part_m = s.splitkv_m.device_ptr();
        let mut p_part_l = s.splitkv_l.device_ptr();
        // SAFETY: Kernel arguments match `fused_full_attn_decode_fp8_d256_batched_devpos` and
        // `full_attn_decode_fp8_tc_b8_v20_sm120` (13 args, same ABI).
        unsafe {
            let mut args_dec: [*mut c_void; 13] = [
                (&mut p_qrot as *mut u64).cast(),
                (&mut p_gate as *mut u64).cast(),
                (&mut p_kc as *mut u64).cast(),
                (&mut p_ks as *mut u64).cast(),
                (&mut p_vc as *mut u64).cast(),
                (&mut p_vs as *mut u64).cast(),
                (&mut p_out as *mut u64).cast(),
                (&mut p_out_fp16_null as *mut u64).cast(),
                (&mut p_part_o as *mut u64).cast(),
                (&mut p_part_m as *mut u64).cast(),
                (&mut p_part_l as *mut u64).cast(),
                (&mut p_seq_pos as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                batched_fn,
                dec_grid,
                dec_block,
                0,
                stream,
                ctx.use_pdl,
                &mut args_dec,
            )?;
        }
        let fp16x_o_proj_ready = matches!(
            fa.o_proj,
            DenseWeight::Nvfp4 { n, k, .. }
                if select_nvfp4_fp16x_gemv_kernel(ctx.use_sm120, b, n, k, ctx.k.fp16x_caps()).is_some()
        );
        let mut p_red_out = if super::should_omit_splitkv_fp32_out(
            ctx.use_sm120,
            b,
            ctx.cublaslt_min_b,
            ctx.cublaslt_nvfp4.is_some(),
            p_out_fp16 != 0,
            full_attn_bf16_nvfp4_ready(ctx, fa, b).is_some(),
            fp16x_o_proj_ready,
        ) {
            0u64
        } else {
            p_out
        };
        // SAFETY: Kernel arguments match `full_attn_splitkv_reduce_fp16_d256` (8 args).
        unsafe {
            let mut args_red: [*mut c_void; 8] = [
                (&mut p_part_o as *mut u64).cast(),
                (&mut p_part_m as *mut u64).cast(),
                (&mut p_part_l as *mut u64).cast(),
                (&mut p_gate as *mut u64).cast(),
                (&mut p_red_out as *mut u64).cast(),
                (&mut p_out_fp16 as *mut u64).cast(),
                (&mut ns_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                reduce_fp16_fn,
                (16, b as u32, 1),
                (256, 1, 1),
                0,
                stream,
                ctx.use_pdl,
                &mut args_red,
            )?;
        }
        return Ok((p_out_fp16 != 0).then_some(p_out_fp16));
    }

    if b == 1
        && let (Some(decode_fn), Some(reduce_fn)) = (
            k.fused_full_attn_decode_fp8_d256_devpos.as_ref(),
            k.full_attn_splitkv_reduce_d256.as_ref(),
        )
    {
        let mut p_part_o = s.splitkv_out.device_ptr();
        let mut p_part_m = s.splitkv_m.device_ptr();
        let mut p_part_l = s.splitkv_l.device_ptr();
        let mut ns_arg = decode_graph_splitkv_splits(1);
        // SAFETY: Kernel arguments match `fused_full_attn_decode_fp8_d256_devpos` (12 args).
        unsafe {
            let mut args_dec: [*mut c_void; 12] = [
                (&mut p_qrot as *mut u64).cast(),
                (&mut p_gate as *mut u64).cast(),
                (&mut p_kc as *mut u64).cast(),
                (&mut p_ks as *mut u64).cast(),
                (&mut p_vc as *mut u64).cast(),
                (&mut p_vs as *mut u64).cast(),
                (&mut p_out as *mut u64).cast(),
                (&mut p_part_o as *mut u64).cast(),
                (&mut p_part_m as *mut u64).cast(),
                (&mut p_part_l as *mut u64).cast(),
                (&mut p_seq_pos as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                decode_fn,
                (16, ns_arg as u32, 1),
                (256, 1, 1),
                0,
                stream,
                ctx.use_pdl,
                &mut args_dec,
            )?;
        }
        // SAFETY: Kernel arguments match `full_attn_splitkv_reduce_d256` (7 args).
        unsafe {
            let mut args_red: [*mut c_void; 7] = [
                (&mut p_part_o as *mut u64).cast(),
                (&mut p_part_m as *mut u64).cast(),
                (&mut p_part_l as *mut u64).cast(),
                (&mut p_gate as *mut u64).cast(),
                (&mut p_out as *mut u64).cast(),
                (&mut ns_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                reduce_fn,
                (16, 1, 1),
                (256, 1, 1),
                0,
                stream,
                ctx.use_pdl,
                &mut args_red,
            )?;
        }
    } else if let Some(flash_fn) = k.full_attn_flash_fp8_d256_devpos.as_ref() {
        // SAFETY: Kernel arguments match `full_attn_flash_fp8_d256_devpos` (9 args).
        unsafe {
            let mut args_flash: [*mut c_void; 9] = [
                (&mut p_qrot as *mut u64).cast(),
                (&mut p_gate as *mut u64).cast(),
                (&mut p_kc as *mut u64).cast(),
                (&mut p_ks as *mut u64).cast(),
                (&mut p_vc as *mut u64).cast(),
                (&mut p_vs as *mut u64).cast(),
                (&mut p_out as *mut u64).cast(),
                (&mut p_seq_pos as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                flash_fn,
                (16, b as u32, 1),
                (256, 1, 1),
                0,
                stream,
                ctx.use_pdl,
                &mut args_flash,
            )?;
        }
    } else {
        bail!("missing _devpos FP8 full-attention decode kernel");
    }
    Ok(None)
}

/// V7-P3 Draft-Only 49K L2-resident shortlist `lm_head` + Stage-2 argmax (`B = 1` MTP only!).
/// Never called for the target model; writes the argmax token ID directly into `out_id_ptr`.
pub(in crate::gpu_engine) fn dispatch_shortlist_lm_head_argmax(
    ctx: &DenseCtx<'_>,
    lm_head: &DenseWeight,
    s: &ScratchGpu,
    x_f32_and_fp16: (u64, Option<u64>),
    shortlist: (u64, i32),
    out_id_ptr: u64,
) -> Result<bool> {
    let (x_f32, x_fp16_opt) = x_f32_and_fp16;
    let (mut p_short, mut n_short) = shortlist;
    if !ctx.use_sm120 || p_short == 0 || n_short <= 0 {
        return Ok(false);
    }
    let (
        DenseWeight::Nvfp4 {
            w: wbuf,
            scales,
            tensor_scale,
            k: kdim,
            ..
        },
        Some(short_fn),
        Some(reduce_fn),
    ) = (
        lm_head,
        ctx.k.gemv_nvfp4_lmhead_shortlist_argmax_b1_sm120.as_ref(),
        ctx.k.gpu_argmax_batch_vocab_reduce.as_ref(),
    )
    else {
        return Ok(false);
    };
    let mut p_x_fp16 = match x_fp16_opt {
        Some(ptr) => ptr,
        None => {
            if !launch_f32_to_fp16(ctx, x_f32, ctx.x_bf16_tmp, *kdim)? {
                return Ok(false);
            }
            ctx.x_bf16_tmp
        }
    };
    let mut wp = wbuf.device_ptr();
    let mut sp = scales.device_ptr();
    let mut ts = *tensor_scale;
    let mut k_arg = *kdim;
    let mut p_pvals = s.argmax_partial_vals.device_ptr();
    let mut p_pids = s.argmax_partial_ids.device_ptr();
    // SAFETY: Kernel arguments match `gemv_nvfp4_lmhead_shortlist_argmax_b1_sm120` (9 args).
    unsafe {
        let mut args1: [*mut c_void; 9] = [
            (&mut wp as *mut u64).cast(),
            (&mut sp as *mut u64).cast(),
            (&mut ts as *mut f32).cast(),
            (&mut p_x_fp16 as *mut u64).cast(),
            (&mut p_short as *mut u64).cast(),
            (&mut n_short as *mut i32).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut p_pvals as *mut u64).cast(),
            (&mut p_pids as *mut u64).cast(),
        ];
        launch_pdl_if_supported(
            short_fn,
            (SHORTLIST_ARGMAX_PARTIALS as u32, 1, 1),
            (128, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args1,
        )?;
    }
    let mut p_out_id = out_id_ptr;
    let mut p_out_max = 0u64;
    let mut num_partials = SHORTLIST_ARGMAX_PARTIALS;
    let mut b_arg = 1i32;
    // SAFETY: Kernel arguments match `gpu_argmax_batch_vocab_reduce` (6 args).
    unsafe {
        let mut args2: [*mut c_void; 6] = [
            (&mut p_pvals as *mut u64).cast(),
            (&mut p_pids as *mut u64).cast(),
            (&mut p_out_id as *mut u64).cast(),
            (&mut p_out_max as *mut u64).cast(),
            (&mut num_partials as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            reduce_fn,
            (1, 1, 1),
            (128, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args2,
        )?;
    }
    Ok(true)
}

/// Launches 170-SM two-stage GPU batched argmax over `s.logits[0..b]` -> `out_ids_ptr[0..b]`.
pub(in crate::gpu_engine) fn dispatch_gpu_argmax(
    ctx: &DenseCtx<'_>,
    s: &ScratchGpu,
    out_ids_ptr: u64,
    b: i32,
) -> Result<()> {
    let (Some(stage1), Some(stage2)) = (
        ctx.k.gpu_argmax_batch_vocab.as_ref(),
        ctx.k.gpu_argmax_batch_vocab_reduce.as_ref(),
    ) else {
        bail!("dispatch_gpu_argmax called without loaded GPU argmax kernels");
    };
    let mut p_logits = s.logits.device_ptr();
    let mut p_pvals = s.argmax_partial_vals.device_ptr();
    let mut p_pids = s.argmax_partial_ids.device_ptr();
    let mut vocab_arg = VOCAB_SIZE as i32;
    let mut b_arg = b;
    // SAFETY: Kernel arguments match `gpu_argmax_batch_vocab` (5 args).
    unsafe {
        let mut args1: [*mut c_void; 5] = [
            (&mut p_logits as *mut u64).cast(),
            (&mut p_pvals as *mut u64).cast(),
            (&mut p_pids as *mut u64).cast(),
            (&mut vocab_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            stage1,
            (ARGMAX_BLOCKS_PER_ROW as u32, b as u32, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args1,
        )?;
    }
    let mut p_out_ids = out_ids_ptr;
    let mut p_out_max = 0u64;
    let mut num_partials = ARGMAX_BLOCKS_PER_ROW;
    // SAFETY: Kernel arguments match `gpu_argmax_batch_vocab_reduce` (6 args).
    unsafe {
        let mut args2: [*mut c_void; 6] = [
            (&mut p_pvals as *mut u64).cast(),
            (&mut p_pids as *mut u64).cast(),
            (&mut p_out_ids as *mut u64).cast(),
            (&mut p_out_max as *mut u64).cast(),
            (&mut num_partials as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            stage2,
            (b as u32, 1, 1),
            (128, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args2,
        )?;
    }
    Ok(())
}

/// Replaces a Stage-1 launch's grid width with `partials` (one block per partial).
pub(in crate::gpu_engine) fn with_grid_x(dims: LaunchDims, partials: i32) -> LaunchDims {
    let ((_, gy, gz), block) = dims;
    ((partials as u32, gy, gz), block)
}

/// `lmhead_nvfp4_topk_b16_v30_sm120` when it can score `lm_head`: the V18 tensor-core
/// `lm_head` top-k widened to two 8-row slabs, so `B = 9..=16` FP16 rows read every weight
/// byte once (slab 0 runs the exact V17 instruction sequence).
pub(in crate::gpu_engine) fn fused_lmhead_topk_b16<'a>(ctx: &DenseCtx<'a>, lm_head: &DenseWeight) -> Option<&'a CudaFunction> {
    ctx.k.v30[V30_LMHEAD_TOPK_B16]
        .as_ref()
        .filter(|_| ctx.use_sm120 && matches!(lm_head, DenseWeight::Nvfp4 { k, .. } if *k % 64 == 0))
}

/// V8-P4: Fused persistent NVFP4 `lm_head` + Stage-1 Top-K (`top_k = 1` greedy or `32`
/// stochastic) for `B = 1..=8`, and `B = 9..=16` in one sweep through
/// [`fused_lmhead_topk_b16`]: stages `X_fp16` once in SMEM and writes ZERO 4-8 MB logits!
pub(in crate::gpu_engine) fn dispatch_fused_lmhead_topk(
    ctx: &DenseCtx<'_>,
    lm_head: &DenseWeight,
    s: &ScratchGpu,
    x_f32_and_fp16: (u64, Option<u64>),
    b: i32,
    top_k: i32,
) -> Result<bool> {
    let (x_f32, x_fp16_opt) = x_f32_and_fp16;
    if !ctx.use_sm120 || !(1..=CONCURRENT_FUSED_LMHEAD_ROWS as i32).contains(&b) {
        return Ok(false);
    }
    let b16_topk_fn = if b > MAX_DECODE_BATCH as i32 {
        let Some(b16) = fused_lmhead_topk_b16(ctx, lm_head) else {
            return Ok(false);
        };
        Some(b16)
    } else {
        None
    };
    let v18_topk_fn = ctx.k.gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120.as_ref().filter(|_| {
        matches!(lm_head, DenseWeight::Nvfp4 { k: kd, .. }
            if should_use_v18_lmhead_topk(ctx.v18_lmhead_tc, ctx.use_sm120, b, ctx.v17_tc_min_b, *kd, true))
    });
    let v19_topk_fn = ctx.k.gemv_nvfp4_lmhead_topk_fast_v19_sm120.as_ref().filter(|_| {
        should_use_v19_lmhead_fast(ctx.v19, ctx.use_sm120, b, top_k, v18_topk_fn.is_some(), true)
    });
    let partials = ctx.sm_grid.full_lmhead_partials;
    let (topk_fn_opt, (topk_grid, topk_block)) = if let Some(b16) = b16_topk_fn {
        (Some(b16), with_grid_x(v18_lmhead_topk_launch(), partials))
    } else if let Some(v18) = v18_topk_fn {
        (Some(v18), with_grid_x(v18_lmhead_topk_launch(), partials))
    } else if let Some(v19) = v19_topk_fn {
        (Some(v19), with_grid_x(v19_lmhead_topk_fast_launch(), partials))
    } else {
        let legacy =
            if should_use_v10_lmhead_topk_b2(b, ctx.k.gemv_nvfp4_lmhead_topk_b2_sm120.is_some()) {
                ctx.k.gemv_nvfp4_lmhead_topk_b2_sm120.as_ref()
            } else if should_use_v11_lmhead_topk_b4(
                b,
                ctx.k.gemv_nvfp4_lmhead_topk_b4_sm120.is_some(),
            ) {
                ctx.k.gemv_nvfp4_lmhead_topk_b4_sm120.as_ref()
            } else {
                ctx.k.gemv_nvfp4_lmhead_topk_batched_sm120.as_ref()
            };
        (
            legacy,
            (
                (partials as u32, 1, 1),
                (V9_LMHEAD_TOPK_BLOCK_THREADS, 1, 1),
            ),
        )
    };
    let (
        DenseWeight::Nvfp4 {
            w: wbuf,
            scales,
            tensor_scale,
            n: ndim,
            k: kdim,
            ..
        },
        Some(topk_fn),
    ) = (lm_head, topk_fn_opt)
    else {
        return Ok(false);
    };
    let mut p_x_fp16 = match x_fp16_opt {
        Some(ptr) => ptr,
        None => {
            if !launch_f32_to_fp16(ctx, x_f32, ctx.x_bf16_tmp, b * (*kdim))? {
                return Ok(false);
            }
            ctx.x_bf16_tmp
        }
    };
    let mut wp = wbuf.device_ptr();
    let mut sp = scales.device_ptr();
    let mut ts = *tensor_scale;
    let mut n_arg = *ndim;
    let mut k_arg = *kdim;
    let mut b_arg = b;
    let mut tk_arg = top_k;
    let mut p_pvals = s.lmhead_partial_vals.device_ptr();
    let mut p_pids = s.lmhead_partial_ids.device_ptr();
    // SAFETY: Kernel arguments match `gemv_nvfp4_lmhead_topk_batched_sm120` and its V18
    // tensor-core / V19 fast / V30 16-row variants (10 args); all write
    // `ctx.sm_grid.full_lmhead_partials` partials per row into `lmhead_partial_*`, which hold
    // `CONCURRENT_FUSED_LMHEAD_ROWS >= b` rows, from `[b, K]` FP16 rows (`x_bf16_tmp` holds
    // `max_b >= 8` rows of 8,192 halves, so 16 rows of `K = 2048`).
    unsafe {
        let mut args: [*mut c_void; 10] = [
            (&mut wp as *mut u64).cast(),
            (&mut sp as *mut u64).cast(),
            (&mut ts as *mut f32).cast(),
            (&mut p_x_fp16 as *mut u64).cast(),
            (&mut n_arg as *mut i32).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
            (&mut tk_arg as *mut i32).cast(),
            (&mut p_pvals as *mut u64).cast(),
            (&mut p_pids as *mut u64).cast(),
        ];
        launch_pdl_if_supported(
            topk_fn,
            topk_grid,
            topk_block,
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(true)
}

/// V8-P4: L2-resident 49K shortlist NVFP4 `lm_head` + Stage-1 Top-K (`top_k = 1` or `32`)
/// for `B = 1` MTP drafting (supports both `T = 0.0` and `T > 0`!).
pub(in crate::gpu_engine) fn dispatch_shortlist_lmhead_topk(
    ctx: &DenseCtx<'_>,
    lm_head: &DenseWeight,
    s: &ScratchGpu,
    x_f32_and_fp16: (u64, Option<u64>),
    shortlist: (u64, i32),
    top_k: i32,
) -> Result<bool> {
    let (x_f32, x_fp16_opt) = x_f32_and_fp16;
    let (mut p_short, mut n_short) = shortlist;
    if !ctx.use_sm120 || p_short == 0 || n_short <= 0 {
        return Ok(false);
    }
    let (
        DenseWeight::Nvfp4 {
            w: wbuf,
            scales,
            tensor_scale,
            k: kdim,
            ..
        },
        Some(short_fn),
    ) = (
        lm_head,
        ctx.k.gemv_nvfp4_lmhead_shortlist_topk_b1_sm120.as_ref(),
    )
    else {
        return Ok(false);
    };
    let mut p_x_fp16 = match x_fp16_opt {
        Some(ptr) => ptr,
        None => {
            if !launch_f32_to_fp16(ctx, x_f32, ctx.x_bf16_tmp, *kdim)? {
                return Ok(false);
            }
            ctx.x_bf16_tmp
        }
    };
    let mut wp = wbuf.device_ptr();
    let mut sp = scales.device_ptr();
    let mut ts = *tensor_scale;
    let mut k_arg = *kdim;
    let mut tk_arg = top_k;
    let mut p_pvals = s.lmhead_partial_vals.device_ptr();
    let mut p_pids = s.lmhead_partial_ids.device_ptr();
    // SAFETY: Kernel arguments match `gemv_nvfp4_lmhead_shortlist_topk_b1_sm120` (10 args).
    unsafe {
        let mut args: [*mut c_void; 10] = [
            (&mut wp as *mut u64).cast(),
            (&mut sp as *mut u64).cast(),
            (&mut ts as *mut f32).cast(),
            (&mut p_x_fp16 as *mut u64).cast(),
            (&mut p_short as *mut u64).cast(),
            (&mut n_short as *mut i32).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut tk_arg as *mut i32).cast(),
            (&mut p_pvals as *mut u64).cast(),
            (&mut p_pids as *mut u64).cast(),
        ];
        launch_pdl_if_supported(
            short_fn,
            (ctx.sm_grid.shortlist_v16_partials as u32, 1, 1),
            (V9_LMHEAD_TOPK_BLOCK_THREADS, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(true)
}

/// V16: L2-resident 32K shortlist NVFP4 `lm_head` + Stage-1 Top-K for `B <= 8` rows (the
/// DFlash2 draft block) for `gpu_topk_softmax_filter_reduce`. Returns the Stage-1 partials
/// per row it wrote (`sm_grid.shortlist_v21_partials` for the V21 fast kernel, else
/// `sm_grid.shortlist_v16_partials`), or `None` when not eligible.
pub(in crate::gpu_engine) fn dispatch_shortlist_lmhead_topk_b8(
    ctx: &DenseCtx<'_>,
    lm_head: &DenseWeight,
    s: &ScratchGpu,
    x_f32_and_fp16: (u64, Option<u64>),
    shortlist: (u64, i32),
    b: i32,
    top_k: i32,
) -> Result<Option<i32>> {
    let (mut p_short, mut n_short) = shortlist;
    if !ctx.use_sm120 || p_short == 0 || n_short <= 0 || !(1..=MAX_DECODE_BATCH as i32).contains(&b)
    {
        return Ok(None);
    }
    let (
        DenseWeight::Nvfp4 {
            w: wbuf,
            scales,
            tensor_scale,
            k: kdim,
            ..
        },
        Some(short_fn),
    ) = (
        lm_head,
        ctx.k.gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120.as_ref(),
    )
    else {
        return Ok(None);
    };
    let mut p_x_fp16 = match x_f32_and_fp16.1 {
        Some(ptr) => ptr,
        None => {
            if !launch_f32_to_fp16(ctx, x_f32_and_fp16.0, ctx.x_bf16_tmp, b * (*kdim))? {
                return Ok(None);
            }
            ctx.x_bf16_tmp
        }
    };
    let mut wp = wbuf.device_ptr();
    let mut sp = scales.device_ptr();
    let mut ts = *tensor_scale;
    let mut k_arg = *kdim;
    let mut b_arg = b;
    let mut tk_arg = top_k;
    let mut p_pvals = s.lmhead_partial_vals.device_ptr();
    let mut p_pids = s.lmhead_partial_ids.device_ptr();
    let v21 = ctx
        .k
        .gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120
        .as_ref()
        .filter(|_| should_use_v21_dflash2_shortlist(ctx.v21_dflash2, true));
    let (short_fn, dims) = match (v21, ctx.k.gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120.as_ref()) {
        (Some(v21), _) => (v21, v21_shortlist_lmhead_fast_launch()),
        (None, Some(v18)) if should_use_v18_shortlist_lmhead(ctx.v18_tc, ctx.use_sm120, b, *kdim, true) => {
            (v18, v18_shortlist_lmhead_launch())
        }
        _ => (short_fn, v16_shortlist_lmhead_launch()),
    };
    let partials = ctx.sm_grid.dflash2_shortlist_stage1_partials(v21.is_some());
    let dims = with_grid_x(dims, partials);
    // SAFETY: Kernel arguments match `gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120`, its
    // V18 tensor-core variant and the V21 fast variant (11 args). V16 / V18 write
    // `sm_grid.shortlist_v16_partials` partials per row, V21 `sm_grid.shortlist_v21_partials`;
    // `lmhead_partial_*` hold `sm_grid.full_lmhead_partials` (>= both) per row.
    unsafe {
        let mut args: [*mut c_void; 11] = [
            (&mut wp as *mut u64).cast(),
            (&mut sp as *mut u64).cast(),
            (&mut ts as *mut f32).cast(),
            (&mut p_x_fp16 as *mut u64).cast(),
            (&mut p_short as *mut u64).cast(),
            (&mut n_short as *mut i32).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
            (&mut tk_arg as *mut i32).cast(),
            (&mut p_pvals as *mut u64).cast(),
            (&mut p_pids as *mut u64).cast(),
        ];
        launch_pdl_if_supported(
            short_fn,
            dims.0,
            dims.1,
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(Some(partials))
}

/// V8-P4: Stage-2 exact Top-K merge + `inv_temp` softmax + `min_p` + `top_p` nucleus filter +
/// optional Philox-4x32-10 sample (100% CUDA Graph safe for ANY temperature/seed!).
pub(in crate::gpu_engine) fn dispatch_topk_softmax_filter_reduce(
    ctx: &DenseCtx<'_>,
    s: &ScratchGpu,
    num_partials: i32,
    partial_top_k: i32,
    rng_substream: u32,
    out_ptrs: (u64, u64, u64, u64),
    b: i32,
) -> Result<()> {
    dispatch_topk_softmax_filter_reduce_from(
        ctx,
        s,
        (s.lmhead_partial_vals.device_ptr(), s.lmhead_partial_ids.device_ptr()),
        (num_partials, partial_top_k),
        rng_substream,
        out_ptrs,
        b,
    )
}

/// [`dispatch_topk_softmax_filter_reduce`] over the `[b, num_partials, partial_top_k]` sorted
/// partials at `(vals, ids)`, under the sampling params uploaded to `s.d_sample_f32` /
/// `s.d_rng_u32` slot 0. One block per row, so any `b` with `num_partials <= 1024`.
pub(in crate::gpu_engine) fn dispatch_topk_softmax_filter_reduce_from(
    ctx: &DenseCtx<'_>,
    s: &ScratchGpu,
    (vals, ids): (u64, u64),
    (num_partials, partial_top_k): (i32, i32),
    rng_substream: u32,
    out_ptrs: (u64, u64, u64, u64),
    b: i32,
) -> Result<()> {
    let Some(reduce_fn) = ctx.k.gpu_topk_softmax_filter_reduce.as_ref() else {
        bail!("dispatch_topk_softmax_filter_reduce called without loaded kernel");
    };
    let mut p_pvals = vals;
    let mut p_pids = ids;
    let mut num_partials = num_partials;
    let mut ptk = partial_top_k;
    let mut p_sf32 = s.d_sample_f32.device_ptr();
    let mut p_ru32 = s.d_rng_u32.device_ptr();
    let mut substream = rng_substream;
    let (mut p_oid, mut p_oprob, mut p_olen, mut p_osamp) = out_ptrs;
    let mut b_arg = b;
    // SAFETY: Kernel arguments match `gpu_topk_softmax_filter_reduce` (12 args).
    unsafe {
        let mut args: [*mut c_void; 12] = [
            (&mut p_pvals as *mut u64).cast(),
            (&mut p_pids as *mut u64).cast(),
            (&mut num_partials as *mut i32).cast(),
            (&mut ptk as *mut i32).cast(),
            (&mut p_sf32 as *mut u64).cast(),
            (&mut p_ru32 as *mut u64).cast(),
            (&mut substream as *mut u32).cast(),
            (&mut p_oid as *mut u64).cast(),
            (&mut p_oprob as *mut u64).cast(),
            (&mut p_olen as *mut u64).cast(),
            (&mut p_osamp as *mut u64).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            reduce_fn,
            (b as u32, 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(())
}

/// V8-P4: 1-warp exact lossless speculative rejection sampling (`k_drafts = 1..=7`), supporting
/// greedy (`inv_temp == 0`), stochastic MTP drafts, and point-mass JSON/N-gram overrides.
pub(in crate::gpu_engine) fn dispatch_gpu_mtp_stochastic_verify(
    ctx: &DenseCtx<'_>,
    s: &ScratchGpu,
    k_drafts: i32,
    use_draft_dist: bool,
) -> Result<()> {
    let Some(verify_fn) = ctx.k.gpu_mtp_stochastic_verify.as_ref() else {
        bail!("dispatch_gpu_mtp_stochastic_verify called without loaded kernel");
    };
    let mut p_tid = s.target_topk_ids.device_ptr();
    let mut p_tprob = s.target_topk_probs.device_ptr();
    let mut p_tlen = s.target_topk_lens.device_ptr();
    let mut p_dtok = s.mtp_draft_ids_dev.device_ptr();
    let (mut p_did, mut p_dprob, mut p_dlen) = if use_draft_dist {
        (
            s.draft_topk_ids.device_ptr(),
            s.draft_topk_probs.device_ptr(),
            s.draft_topk_lens.device_ptr(),
        )
    } else {
        (0u64, 0u64, 0u64)
    };
    let mut p_sf32 = s.d_sample_f32.device_ptr();
    let mut p_ru32 = s.d_rng_u32.device_ptr();
    let mut p_acc = s.mtp_accepted_ids_dev.device_ptr();
    let mut p_num = s.mtp_num_accepted_ptr();
    let mut k_arg = k_drafts;
    // SAFETY: Kernel arguments match `gpu_mtp_stochastic_verify` (12 args).
    unsafe {
        let mut args: [*mut c_void; 12] = [
            (&mut p_tid as *mut u64).cast(),
            (&mut p_tprob as *mut u64).cast(),
            (&mut p_tlen as *mut u64).cast(),
            (&mut p_dtok as *mut u64).cast(),
            (&mut p_did as *mut u64).cast(),
            (&mut p_dprob as *mut u64).cast(),
            (&mut p_dlen as *mut u64).cast(),
            (&mut p_sf32 as *mut u64).cast(),
            (&mut p_ru32 as *mut u64).cast(),
            (&mut p_acc as *mut u64).cast(),
            (&mut p_num as *mut u64).cast(),
            (&mut k_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            verify_fn,
            (1, 1, 1),
            (32, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(())
}

/// V13-5: one-block fused `sm_grid.full_lmhead_partials` top-32 reduce + T softmax + top-k/top-p filter +
/// lossless stochastic verify for `b = k_drafts + 1 <= 8`, writing the same target top-32
/// buffers and accepted ids as `gpu_topk_softmax_filter_reduce` + `gpu_mtp_stochastic_verify`.
pub(in crate::gpu_engine) fn dispatch_fused_stoch_reduce_verify(
    ctx: &DenseCtx<'_>,
    s: &ScratchGpu,
    fused_fn: &CudaFunction,
    b: usize,
) -> Result<()> {
    let mut p_pvals = s.lmhead_partial_vals.device_ptr();
    let mut p_pids = s.lmhead_partial_ids.device_ptr();
    let mut num_partials = ctx.sm_grid.full_lmhead_partials;
    let mut ptk = LMHEAD_TOPK_MAX_K as i32;
    let mut p_sf32 = s.d_sample_f32.device_ptr();
    let mut p_ru32 = s.d_rng_u32.device_ptr();
    let mut p_dtok = s.mtp_draft_ids_dev.device_ptr();
    let mut p_did = s.draft_topk_ids.device_ptr();
    let mut p_dprob = s.draft_topk_probs.device_ptr();
    let mut p_dlen = s.draft_topk_lens.device_ptr();
    let mut p_oid = s.target_topk_ids.device_ptr();
    let mut p_oprob = s.target_topk_probs.device_ptr();
    let mut p_olen = s.target_topk_lens.device_ptr();
    // `b == 1` samples straight into `argmax_out_ids`, where the decode loop reads it.
    let mut p_acc = if b == 1 {
        s.argmax_out_ids.device_ptr()
    } else {
        s.mtp_accepted_ids_dev.device_ptr()
    };
    let mut p_num = s.mtp_num_accepted_ptr();
    let (mut p_top1, mut p_margin, mut p_ent) = (0u64, 0u64, 0u64);
    let mut k_drafts = b as i32 - 1;
    // SAFETY: Kernel arguments match `lmhead_topk_stoch_reduce_verify_v13_sm120` (19 args).
    unsafe {
        let mut args: [*mut c_void; 19] = [
            (&mut p_pvals as *mut u64).cast(),
            (&mut p_pids as *mut u64).cast(),
            (&mut num_partials as *mut i32).cast(),
            (&mut ptk as *mut i32).cast(),
            (&mut p_sf32 as *mut u64).cast(),
            (&mut p_ru32 as *mut u64).cast(),
            (&mut p_dtok as *mut u64).cast(),
            (&mut p_did as *mut u64).cast(),
            (&mut p_dprob as *mut u64).cast(),
            (&mut p_dlen as *mut u64).cast(),
            (&mut p_oid as *mut u64).cast(),
            (&mut p_oprob as *mut u64).cast(),
            (&mut p_olen as *mut u64).cast(),
            (&mut p_acc as *mut u64).cast(),
            (&mut p_num as *mut u64).cast(),
            (&mut p_top1 as *mut u64).cast(),
            (&mut p_margin as *mut u64).cast(),
            (&mut p_ent as *mut u64).cast(),
            (&mut k_drafts as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            fused_fn,
            (1, 1, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(())
}

/// Launches lossless on-GPU MTP greedy verification comparing `s.argmax_out_ids[0..=k_drafts]`
/// against `s.mtp_draft_ids_dev[0..k_drafts]`, writing `s.mtp_accepted_ids_dev` and
/// `num_accepted` at slot 8 of the same buffer (one 36-byte D2H).
pub(in crate::gpu_engine) fn dispatch_gpu_mtp_greedy_verify(
    ctx: &DenseCtx<'_>,
    s: &ScratchGpu,
    k_drafts: i32,
) -> Result<()> {
    let Some(verify_fn) = ctx.k.gpu_mtp_greedy_verify.as_ref() else {
        bail!("dispatch_gpu_mtp_greedy_verify called without loaded verify kernel");
    };
    let mut p_tgt = s.argmax_out_ids.device_ptr();
    let mut p_draft = s.mtp_draft_ids_dev.device_ptr();
    let mut p_acc = s.mtp_accepted_ids_dev.device_ptr();
    let mut p_num = s.mtp_num_accepted_ptr();
    let mut k_arg = k_drafts;
    // SAFETY: Kernel arguments match `gpu_mtp_greedy_verify` (5 args).
    unsafe {
        let mut args: [*mut c_void; 5] = [
            (&mut p_tgt as *mut u64).cast(),
            (&mut p_draft as *mut u64).cast(),
            (&mut p_acc as *mut u64).cast(),
            (&mut p_num as *mut u64).cast(),
            (&mut k_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            verify_fn,
            (1, 1, 1),
            (32, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(())
}

/// Position-independent pre-attention half of a full-attention layer (safe inside CUDA Graph).
/// 16-slot paged FP8 attention core: per-slot Q/K norm + mRoPE + FP8 K/V scatter into each
/// slot's page row, then paged decode attention into `s.attn_out` (`[C, 4096]` F32).
pub(in crate::gpu_engine) fn dispatch_paged_attn_core_multi_slot(
    ctx: &DenseCtx<'_>,
    fa: &FullAttnGpu,
    s: &ScratchGpu,
    paged: MultiSlotLayer,
    b: i32,
) -> Result<()> {
    dispatch_paged_attn_core_multi_slot_io(ctx, fa, s, paged, b, false, None)
}

pub(in crate::gpu_engine) fn dispatch_paged_attn_core_multi_slot_io(
    ctx: &DenseCtx<'_>,
    fa: &FullAttnGpu,
    s: &ScratchGpu,
    paged: MultiSlotLayer,
    b: i32,
    bf16_qkv_in: bool,
    v25_decode: Option<(u64, u32, u64, u64, u64)>,
) -> Result<()> {
    let MultiSlotLayer::Attn {
        k_pages,
        k_scales,
        v_pages,
        v_scales,
        page_tables,
        seq_lens,
        max_pages_per_seq,
    } = paged
    else {
        bail!("full-attention layer received a GDN multi-slot context");
    };
    let prep_fn_opt = if bf16_qkv_in {
        ctx.k
            .full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120
            .as_ref()
    } else {
        ctx.k.full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120.as_ref()
    };
    let (Some(prep_fn), Some(dec_fn)) = (
        prep_fn_opt,
        ctx.k.full_attn_paged_fp8_decode_multi_slot_v13_sm120.as_ref(),
    ) else {
        bail!("multi-slot decode requires the V13/V34 paged attention kernels");
    };
    let mut p_qg = s.qkv_buf.device_ptr();
    let mut p_k = s.k_buf.device_ptr();
    let mut p_v = s.v_buf.device_ptr();
    let mut p_qn = fa.q_norm.device_ptr();
    let mut p_kn = fa.k_norm.device_ptr();
    let mut p_pt = s.pos_t.device_ptr();
    let mut p_ph = s.pos_h.device_ptr();
    let mut p_pw = s.pos_w.device_ptr();
    let mut p_table = page_tables;
    let mut p_lens = seq_lens;
    let mut p_qrot = s.q_rot_buf.device_ptr();
    let mut p_gate = s.gate_buf.device_ptr();
    let mut p_kp = k_pages;
    let mut p_ks = k_scales;
    let mut p_vp = v_pages;
    let mut p_vs = v_scales;
    let mut max_pages = max_pages_per_seq;
    let mut page_shift = qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS.trailing_zeros() as i32;
    let mut b_arg = b;
    // SAFETY: Kernel arguments match `full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120` (19 args).
    unsafe {
        let mut args: [*mut c_void; 19] = [
            (&mut p_qg as *mut u64).cast(),
            (&mut p_k as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_qn as *mut u64).cast(),
            (&mut p_kn as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_ph as *mut u64).cast(),
            (&mut p_pw as *mut u64).cast(),
            (&mut p_table as *mut u64).cast(),
            (&mut p_lens as *mut u64).cast(),
            (&mut p_qrot as *mut u64).cast(),
            (&mut p_gate as *mut u64).cast(),
            (&mut p_kp as *mut u64).cast(),
            (&mut p_ks as *mut u64).cast(),
            (&mut p_vp as *mut u64).cast(),
            (&mut p_vs as *mut u64).cast(),
            (&mut max_pages as *mut i32).cast(),
            (&mut page_shift as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            prep_fn,
            (16, b as u32, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    let mut p_out = s.attn_out.device_ptr();
    if let Some(qsa) = ctx.qsa.as_ref().filter(|q| q.sparse)
        && ctx.k.has_v26_qsa_verify()
    {
        if b > 64 {
            bail!("V26 QSA sparse verify supports at most 64 slots, got b={b}");
        }
        let mut p_sel = qsa.selected;
        let mut p_nsel = qsa.num_selected;
        let mut p_out16 = 0u64;
        let mut k_one = 1i32;
        return launch_v26(
            ctx.k,
            V26_QSA_SPARSE_VERIFY,
            ((2, b as u32, 1), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_qrot, p_gate, p_kp, p_ks, p_vp, p_vs, p_table, p_lens, p_sel, p_nsel,
                p_out, p_out16, max_pages, page_shift, b_arg, k_one
            ],
        );
    }
    if let Some((mut p_base_lens, splits, mut p_po, mut p_pm, mut p_pl)) = v25_decode
        && splits >= 1
        && ctx.k.v25_loaded()[V25_FULL_ATTN_VERIFY]
    {
        let mut p_out16 = 0u64;
        let mut c_a = b;
        let mut k_a = 1i32;
        launch_v25(
            ctx.k,
            V25_FULL_ATTN_VERIFY,
            ((2, splits, b as u32), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_qrot, p_gate, p_kp, p_ks, p_vp, p_vs, p_table, p_base_lens, p_out, p_out16,
                p_po, p_pm, p_pl, max_pages, page_shift, c_a, k_a
            ],
        )?;
        if splits > 1 {
            let Some(reduce_fn) = ctx.k.full_attn_splitkv_reduce_fp16_d256.as_ref() else {
                bail!("split-KV mixed attention needs `full_attn_splitkv_reduce_fp16_d256`");
            };
            let mut n_splits = splits as i32;
            let mut rows = b;
            let mut p_red_out16 = 0u64;
            // SAFETY: Kernel arguments match `full_attn_splitkv_reduce_fp16_d256` (8 args).
            unsafe {
                let mut args = kernel_args![
                    p_po, p_pm, p_pl, p_gate, p_out, p_red_out16, n_splits, rows
                ];
                launch_pdl_if_supported(
                    reduce_fn,
                    (16, b as u32, 1),
                    (256, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
        }
        return Ok(());
    }
    // The prep kernel already scales Q by 1/sqrt(256).
    let mut scale = 1.0f32;
    // SAFETY: Kernel arguments match `full_attn_paged_fp8_decode_multi_slot_v13_sm120` (13 args).
    unsafe {
        let mut args: [*mut c_void; 13] = [
            (&mut p_qrot as *mut u64).cast(),
            (&mut p_gate as *mut u64).cast(),
            (&mut p_kp as *mut u64).cast(),
            (&mut p_ks as *mut u64).cast(),
            (&mut p_vp as *mut u64).cast(),
            (&mut p_vs as *mut u64).cast(),
            (&mut p_table as *mut u64).cast(),
            (&mut p_lens as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut max_pages as *mut i32).cast(),
            (&mut page_shift as *mut i32).cast(),
            (&mut scale as *mut f32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            dec_fn,
            (16, b as u32, 1),
            (256, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(())
}

pub(in crate::gpu_engine) fn dispatch_full_layer_pre_attn(
    ctx: &DenseCtx<'_>,
    layer: &LayerGpu,
    s: &ScratchGpu,
    b: i32,
    hc_state: &mut HcPingPongState,
) -> Result<bool> {
    let AttnGpu::Full(fa) = &layer.attn else {
        bail!("dispatch_full_layer_pre_attn called on linear-attention layer");
    };
    let qkv_weights: [&DenseWeight; 3] = [&fa.q_proj, &fa.k_proj, &fa.v_proj];
    let qsa_b = match ctx.multi_slot {
        Some(MultiSlotLayer::MixedAttn { decode_c, .. }) => b - decode_c,
        _ => b,
    };
    let want_qsa_bf16 = ctx.qsa.as_ref().is_some_and(|qsa| {
        should_use_hc_bf16_for_qsa_indexer(
            qsa_b,
            ctx.cublas.is_some(),
            matches!(qsa.index_qk_proj, DenseWeight::Bf16 { .. }),
            true,
        )
    });
    let skip_f32 = hc_state.bf16_prefill
        && all_weights_cublaslt_nvfp4_ok(ctx, b, &qkv_weights, false)
        && (ctx.qsa.is_none() || want_qsa_bf16);
    let hc_out = launch_hc_mix_with_quant(
        ctx,
        &layer.attn_hc,
        s,
        b,
        hc_state,
        &qkv_weights,
        HcMixExtra {
            want_bf16: want_qsa_bf16,
            tap_idx: layer.dflash2_tap.filter(|_| ctx.dflash2_taps_bf16 != 0),
            skip_f32,
            write_linear_nvfp4: false,
            shared_gate_w: None,
        },
    )?;
    let (x_fp16_from_hc, x_nvfp4_from_hc) = (hc_out.x_fp16, hc_out.x_nvfp4);
    mark_verify_stage(ctx, VerifyLayerStage::Hc)?;
    let x_f32 = s.x_in.device_ptr();
    let x_fp16 = match x_fp16_from_hc {
        Some(ptr) => Some(ptr),
        None => {
            preconvert_x_fp16_for_weights(ctx, x_f32, b, &[&fa.q_proj, &fa.k_proj, &fa.v_proj])?
        }
    };
    if let (
        Some(mut p_x_fp16),
        DenseWeight::Nvfp4 {
            w: qw,
            scales: qsc,
            tensor_scale: qts,
            n: qn,
            k: qk,
            ..
        },
        DenseWeight::Nvfp4 {
            w: kw,
            scales: ksc,
            tensor_scale: kts,
            n: kn,
            k: kk,
            ..
        },
        DenseWeight::Nvfp4 {
            w: vw,
            scales: vsc,
            tensor_scale: vts,
            n: vn,
            k: vk,
            ..
        },
        Some(fused_qkv_fn),
    ) = (
        x_fp16,
        &fa.q_proj,
        &fa.k_proj,
        &fa.v_proj,
        ctx.k.qkv_proj_3way_fn(b),
    ) && *qk == *kk
        && *kk == *vk
        && *qn > 0
        && *kn > 0
        && *vn > 0
        && can_use_fused_qkv_proj_3way(ctx.use_sm120, b, true, *qk, true, true)
        && !should_bypass_fused_projs_for_cublaslt(
            ctx.cublaslt_projs,
            b,
            ctx.cublaslt_min_b,
            ctx.cublaslt_nvfp4.is_some(),
            ctx.multi_slot.is_some(),
            false,
        )
    {
        let mut p_qw = qw.device_ptr();
        let mut p_qsc = qsc.device_ptr();
        let mut q_ts = *qts;
        let mut p_kw = kw.device_ptr();
        let mut p_ksc = ksc.device_ptr();
        let mut k_ts = *kts;
        let mut p_vw = vw.device_ptr();
        let mut p_vsc = vsc.device_ptr();
        let mut v_ts = *vts;
        let mut p_yq = s.qkv_buf.device_ptr();
        let mut p_yk = s.k_buf.device_ptr();
        let mut p_yv = s.v_buf.device_ptr();
        let mut n_q = *qn;
        let mut n_k = *kn;
        let mut n_v = *vn;
        let mut k_arg = *qk;
        let mut b_arg = b;
        let (fused_qkv_fn, (grid, block)) = ctx.k.qkv_proj_3way_launch(
            fused_qkv_fn,
            ctx.v17_gate(),
            ctx.use_sm120,
            b,
            (n_q, n_k, n_v),
            k_arg,
        );
        // SAFETY: Kernel arguments match `fused_qkv_proj_3way_sm120` and its V17 tensor-core
        // variant (18 args).
        unsafe {
            let mut args: [*mut c_void; 18] = [
                (&mut p_qw as *mut u64).cast(),
                (&mut p_qsc as *mut u64).cast(),
                (&mut q_ts as *mut f32).cast(),
                (&mut p_kw as *mut u64).cast(),
                (&mut p_ksc as *mut u64).cast(),
                (&mut k_ts as *mut f32).cast(),
                (&mut p_vw as *mut u64).cast(),
                (&mut p_vsc as *mut u64).cast(),
                (&mut v_ts as *mut f32).cast(),
                (&mut p_x_fp16 as *mut u64).cast(),
                (&mut p_yq as *mut u64).cast(),
                (&mut p_yk as *mut u64).cast(),
                (&mut p_yv as *mut u64).cast(),
                (&mut n_q as *mut i32).cast(),
                (&mut n_k as *mut i32).cast(),
                (&mut n_v as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                fused_qkv_fn,
                grid,
                block,
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args,
            )?;
        }
        return Ok(hc_out.x_bf16_ready);
    }
    if let (
        DenseWeight::Nvfp4 { w: qw, scales: qsc, tensor_scale: qts, n: qn, k: qk, .. },
        DenseWeight::Nvfp4 { w: kw, scales: ksc, tensor_scale: kts, n: kn, k: kk, .. },
        DenseWeight::Nvfp4 { w: vw, scales: vsc, tensor_scale: vts, n: vn, k: vk, .. },
    ) = (&fa.q_proj, &fa.k_proj, &fa.v_proj)
        && *qk == *kk
        && *kk == *vk
        && b >= 16
        && ctx.cublaslt_nvfp4.is_none()
        && ctx.k.v34[V34_FUSED_QKV_3WAY_W4A4].is_some()
        && ctx.k.v26[V26_NVFP4_QUANTIZE_ROWS].is_some()
    {
        launch_v26_quantize_rows(
            ctx,
            (x_f32, 0),
            (s.v26_x_packed.device_ptr(), s.v26_x_scales.device_ptr(), s.v26_x_gs.device_ptr()),
            b as usize,
            *qk as usize,
        )?;
        let mut p_qw = qw.device_ptr();
        let mut p_qsc = qsc.device_ptr();
        let mut q_ts = *qts;
        let mut p_kw = kw.device_ptr();
        let mut p_ksc = ksc.device_ptr();
        let mut k_ts = *kts;
        let mut p_vw = vw.device_ptr();
        let mut p_vsc = vsc.device_ptr();
        let mut v_ts = *vts;
        let mut p_xpk = s.v26_x_packed.device_ptr();
        let mut p_xsc = s.v26_x_scales.device_ptr();
        let mut p_xgs = s.v26_x_gs.device_ptr();
        let mut p_yq = s.qkv_buf.device_ptr();
        let mut p_yk = s.k_buf.device_ptr();
        let mut p_yv = s.v_buf.device_ptr();
        let mut n_q = *qn;
        let mut n_k = *kn;
        let mut n_v = *vn;
        let mut k_arg = *qk;
        let mut b_arg = b;
        let n_tot = (n_q + n_k + n_v) as u32;
        launch_v34(
            ctx.k,
            V34_FUSED_QKV_3WAY_W4A4,
            ((n_tot.div_ceil(64), (b as u32).div_ceil(32), 1), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_qw, p_qsc, q_ts, p_kw, p_ksc, k_ts, p_vw, p_vsc, v_ts, p_xpk, p_xsc, p_xgs,
                p_yq, p_yk, p_yv, n_q, n_k, n_v, k_arg, b_arg
            ],
        )?;
        return Ok(hc_out.x_bf16_ready);
    }
    let x_nvfp4 = match x_nvfp4_from_hc {
        Some(pq) => Some(pq),
        None => prequantize_x_nvfp4(ctx, x_f32, b, &[&fa.q_proj, &fa.k_proj, &fa.v_proj])?,
    };
    if full_attn_bf16_nvfp4_ready(ctx, fa, b).is_some() {
        let ok_q = launch_dense_with_nvfp4_prequant_bf16_out(
            ctx,
            &fa.q_proj,
            x_nvfp4,
            s.qkv_buf.device_ptr(),
        )?;
        let ok_k = launch_dense_with_nvfp4_prequant_bf16_out(
            ctx,
            &fa.k_proj,
            x_nvfp4,
            s.k_buf.device_ptr(),
        )?;
        let ok_v = launch_dense_with_nvfp4_prequant_bf16_out(
            ctx,
            &fa.v_proj,
            x_nvfp4,
            s.v_buf.device_ptr(),
        )?;
        if !(ok_q && ok_k && ok_v) {
            bail!("full_attn BF16 QKV projection failed after full_attn_bf16_nvfp4_ready check");
        }
        return Ok(hc_out.x_bf16_ready);
    }
    launch_dense_with_nvfp4_prequant(
        ctx,
        &fa.q_proj,
        x_f32,
        x_fp16,
        x_nvfp4,
        s.qkv_buf.device_ptr(),
        b,
    )?;
    launch_dense_with_nvfp4_prequant(
        ctx,
        &fa.k_proj,
        x_f32,
        x_fp16,
        x_nvfp4,
        s.k_buf.device_ptr(),
        b,
    )?;
    launch_dense_with_nvfp4_prequant(
        ctx,
        &fa.v_proj,
        x_f32,
        x_fp16,
        x_nvfp4,
        s.v_buf.device_ptr(),
        b,
    )?;
    Ok(hc_out.x_bf16_ready)
}

#[derive(Clone, Copy)]
pub(in crate::gpu_engine) struct LinearCkptCtx {
    pub(in crate::gpu_engine) ssm_in_bank: usize,
    pub(in crate::gpu_engine) ssm_out_bank: usize,
    pub(in crate::gpu_engine) replay_kv_base: u64,
    pub(in crate::gpu_engine) replay_gb_base: u64,
    pub(in crate::gpu_engine) conv_ckpt_base: u64,
    pub(in crate::gpu_engine) conv_slot_stride_elems: usize,
    pub(in crate::gpu_engine) recording_verify: bool,
}

/// Position-independent post-attention half of a full-attention layer (o_proj + HC + MoE).
pub(in crate::gpu_engine) fn dispatch_full_layer_post_attn(
    ctx: &DenseCtx<'_>,
    layer: &LayerGpu,
    next_hc: Option<&HcWeightsGpu>,
    s: &ScratchGpu,
    attn_out_fp16: Option<u64>,
    b: i32,
    hc_state: &mut HcPingPongState,
) -> Result<()> {
    let AttnGpu::Full(fa) = &layer.attn else {
        bail!("dispatch_full_layer_post_attn called on linear-attention layer");
    };
    if let Some((b_gemm, act_ts)) = full_attn_bf16_nvfp4_ready(ctx, fa, b) {
        launch_dense_with_nvfp4_prequant(
            ctx,
            &fa.o_proj,
            s.attn_out.device_ptr(),
            attn_out_fp16,
            Some(PreQuantNvfp4 {
                b_gemm,
                k: 4096,
                act_ts,
            }),
            s.block_out.device_ptr(),
            b,
        )?;
    } else {
        launch_dense_with_fp16x(
            ctx,
            &fa.o_proj,
            s.attn_out.device_ptr(),
            attn_out_fp16,
            s.block_out.device_ptr(),
            b,
        )?;
    }
    mark_verify_stage(ctx, VerifyLayerStage::AttnProj)?;
    let exit = launch_attn_hc_boundary(ctx, layer, next_hc, s, b, hc_state)?;
    mark_verify_stage(ctx, VerifyLayerStage::Hc)?;
    dispatch_moe_block(ctx, layer, exit, s, b, hc_state)
}

pub(in crate::gpu_engine) fn dispatch_layer(
    ctx: &DenseCtx<'_>,
    layer: &LayerGpu,
    next_hc: Option<&HcWeightsGpu>,
    s: &ScratchGpu,
    batch_and_pos: (i32, i32),
    ckpt: Option<LinearCkptCtx>,
    hc_state: &mut HcPingPongState,
) -> Result<()> {
    let (b, start_pos) = batch_and_pos;
    let k = ctx.k;
    let stream = ctx.stream;
    let mut b_arg = b;

    match &layer.attn {
        AttnGpu::Linear(la) => {
            let gdn_qkvz_weights: [&DenseWeight; 2] = [&la.in_proj_qkv, &la.in_proj_z];
            let want_ab_bf16 = matches!(
                (&la.in_proj_a, &la.in_proj_b),
                (DenseWeight::Bf16 { k: ka, .. }, DenseWeight::Bf16 { k: kb, .. })
                    if should_share_gdn_ab_bf16_convert(
                        b,
                        ctx.cublas.is_some(),
                        true,
                        true,
                        *ka,
                        *kb,
                    )
            );
            let skip_f32 = hc_state.bf16_prefill
                && want_ab_bf16
                && all_weights_cublaslt_nvfp4_ok(ctx, b, &gdn_qkvz_weights, true);
            let hc_out = launch_hc_mix_with_quant(
                ctx,
                &layer.attn_hc,
                s,
                b,
                hc_state,
                &gdn_qkvz_weights,
                HcMixExtra {
                    want_bf16: want_ab_bf16,
                    tap_idx: layer.dflash2_tap.filter(|_| ctx.dflash2_taps_bf16 != 0),
                    skip_f32,
                    write_linear_nvfp4: false,
                    shared_gate_w: None,
                },
            )?;
            let (x_fp16_from_hc, x_nvfp4_from_hc) = (hc_out.x_fp16, hc_out.x_nvfp4);
            mark_verify_stage(ctx, VerifyLayerStage::Hc)?;
            if !hc_out.tap_captured {
                launch_dflash2_capture_tap(ctx, layer, s, b)?;
            }
            let x_f32 = s.x_in.device_ptr();
            let x_fp16 = match x_fp16_from_hc {
                Some(ptr) => Some(ptr),
                None => preconvert_x_fp16_for_weights(
                    ctx,
                    x_f32,
                    b,
                    &[&la.in_proj_qkv, &la.in_proj_z, &la.in_proj_a, &la.in_proj_b],
                )?,
            };
            let mut conv_already_done = false;
            let mut gdn_qkv_is_bf16 = false;
            let mut gdn_z_is_bf16 = false;
            if let (
                Some(mut p_x_fp16),
                DenseWeight::Nvfp4 {
                    w: qkv_w,
                    scales: qkv_sc,
                    tensor_scale: qkv_ts,
                    n: n_qkv_v,
                    k: k_qkv,
                    ..
                },
                DenseWeight::Nvfp4 {
                    w: z_w,
                    scales: z_sc,
                    tensor_scale: z_ts,
                    n: n_z_v,
                    k: k_z,
                    ..
                },
                DenseWeight::Bf16 {
                    buf: a_buf,
                    n: n_a_v,
                    k: k_a,
                },
                DenseWeight::Bf16 {
                    buf: b_buf,
                    n: n_b_v,
                    k: k_b,
                },
            ) = (
                x_fp16,
                &la.in_proj_qkv,
                &la.in_proj_z,
                &la.in_proj_a,
                &la.in_proj_b,
            ) && *k_qkv == *k_z
                && *k_z == *k_a
                && *k_a == *k_b
                && *n_qkv_v > 0
                && *n_z_v > 0
                && *n_a_v > 0
                && *n_b_v > 0
                && can_use_fused_gdn_in_proj_4way(
                    ctx.use_sm120,
                    b,
                    true,
                    true,
                    *k_qkv,
                    true,
                    // Multi-slot GDN convolves per slot inside its own kernel.
                    (ctx.multi_slot.is_none() && k.gdn_in_proj_4way_conv_fn(b).is_some())
                        || k.fused_gdn_in_proj_4way_sm120.is_some(),
                )
                && !should_bypass_fused_projs_for_cublaslt(
                    ctx.cublaslt_projs,
                    b,
                    ctx.cublaslt_min_b,
                    ctx.cublaslt_nvfp4.is_some(),
                    ctx.multi_slot.is_some(),
                    ckpt.is_some_and(|c| c.recording_verify),
                )
            {
                let mut p_qkv_w = qkv_w.device_ptr();
                let mut p_qkv_sc = qkv_sc.device_ptr();
                let mut qkv_t = *qkv_ts;
                let mut p_z_w = z_w.device_ptr();
                let mut p_z_sc = z_sc.device_ptr();
                let mut z_t = *z_ts;
                let mut p_a_w = a_buf.device_ptr();
                let mut p_b_w = b_buf.device_ptr();
                let mut p_x_f32 = x_f32;
                let mut p_y_qkv = s.qkv_buf.device_ptr();
                let mut p_y_z = s.z_buf.device_ptr();
                let mut p_y_a = s.a_buf.device_ptr();
                let mut p_y_b = s.b_buf.device_ptr();
                let mut n_qkv = *n_qkv_v;
                let mut n_z = *n_z_v;
                let mut n_a = *n_a_v;
                let mut n_b = *n_b_v;
                let mut k_arg = *k_qkv;
                let total_blocks = (n_qkv as u32).div_ceil(4)
                    + (n_z as u32).div_ceil(4)
                    + (n_a as u32)
                    + (n_b as u32);
                if let Some(fused_conv_fn) = k.gdn_in_proj_4way_conv_fn(b)
                    && ctx.multi_slot.is_none()
                    && can_use_fused_gdn_in_proj_4way_conv(
                        ctx.use_sm120,
                        b,
                        true,
                        true,
                        *k_qkv,
                        true,
                        true,
                    )
                {
                    let mut p_cw = la.conv1d_w.device_ptr();
                    let mut p_cs = la.conv_state.device_ptr();
                    let (mut p_conv_ckpt, mut conv_ckpt_stride) = if b >= 2
                        && let Some(c) = ckpt
                        && c.recording_verify
                    {
                        (c.conv_ckpt_base, c.conv_slot_stride_elems)
                    } else {
                        (0u64, 0usize)
                    };
                    let (fused_conv_fn, (grid, block)) = k.gdn_in_proj_4way_conv_launch(
                        fused_conv_fn,
                        ctx,
                        b,
                        (n_qkv, n_z, n_a, n_b),
                        k_arg,
                    );
                    // SAFETY: Kernel arguments match `fused_gdn_in_proj_4way_conv_sm120` and its
                    // V17 tensor-core variant (24 args).
                    unsafe {
                        let mut args: [*mut c_void; 24] = [
                            (&mut p_qkv_w as *mut u64).cast(),
                            (&mut p_qkv_sc as *mut u64).cast(),
                            (&mut qkv_t as *mut f32).cast(),
                            (&mut p_z_w as *mut u64).cast(),
                            (&mut p_z_sc as *mut u64).cast(),
                            (&mut z_t as *mut f32).cast(),
                            (&mut p_a_w as *mut u64).cast(),
                            (&mut p_b_w as *mut u64).cast(),
                            (&mut p_cw as *mut u64).cast(),
                            (&mut p_cs as *mut u64).cast(),
                            (&mut p_conv_ckpt as *mut u64).cast(),
                            (&mut conv_ckpt_stride as *mut usize).cast(),
                            (&mut p_x_fp16 as *mut u64).cast(),
                            (&mut p_x_f32 as *mut u64).cast(),
                            (&mut p_y_qkv as *mut u64).cast(),
                            (&mut p_y_z as *mut u64).cast(),
                            (&mut p_y_a as *mut u64).cast(),
                            (&mut p_y_b as *mut u64).cast(),
                            (&mut n_qkv as *mut i32).cast(),
                            (&mut n_z as *mut i32).cast(),
                            (&mut n_a as *mut i32).cast(),
                            (&mut n_b as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            fused_conv_fn,
                            grid,
                            block,
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    }
                    conv_already_done = true;
                } else if ctx.multi_slot.is_some()
                    && ctx.v17_gate().batch_ok(b)
                    && k_arg % 64 == 0
                    && let Some((tc_4way_fn, (grid, block))) = k
                        .fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120
                        .as_ref()
                        .filter(|_| ctx.v19_gdn_gate().batch_ok(b))
                        .map(|f| {
                            (
                                f,
                                v19_gdn_4way_tc_launch(
                                    n_qkv as usize,
                                    n_z as usize,
                                    n_a as usize,
                                    n_b as usize,
                                ),
                            )
                        })
                        .or_else(|| {
                            k.fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120
                                .as_ref()
                                .map(|f| {
                                    (
                                        f,
                                        v17_gdn_4way_tc_launch(
                                            n_qkv as usize,
                                            n_z as usize,
                                            n_a as usize,
                                            n_b as usize,
                                        ),
                                    )
                                })
                        })
                {
                    // Wave 4.10A(i): Multi-slot B=4..=8 uses V19/V17 TC 4-way GDN in_proj with
                    // `conv_state = nullptr` (raw Y_qkv store, -160 us/step on C=4 & C=8!).
                    let mut p_cw: u64 = 0;
                    let mut p_cs: u64 = 0;
                    let mut p_conv_ckpt: u64 = 0;
                    let mut conv_ckpt_stride: usize = 0;
                    // SAFETY: Kernel arguments match `fused_gdn_in_proj_4way_conv_tc_b8_v19/v17_sm120` (24 args).
                    unsafe {
                        let mut args: [*mut c_void; 24] = [
                            (&mut p_qkv_w as *mut u64).cast(),
                            (&mut p_qkv_sc as *mut u64).cast(),
                            (&mut qkv_t as *mut f32).cast(),
                            (&mut p_z_w as *mut u64).cast(),
                            (&mut p_z_sc as *mut u64).cast(),
                            (&mut z_t as *mut f32).cast(),
                            (&mut p_a_w as *mut u64).cast(),
                            (&mut p_b_w as *mut u64).cast(),
                            (&mut p_cw as *mut u64).cast(),
                            (&mut p_cs as *mut u64).cast(),
                            (&mut p_conv_ckpt as *mut u64).cast(),
                            (&mut conv_ckpt_stride as *mut usize).cast(),
                            (&mut p_x_fp16 as *mut u64).cast(),
                            (&mut p_x_f32 as *mut u64).cast(),
                            (&mut p_y_qkv as *mut u64).cast(),
                            (&mut p_y_z as *mut u64).cast(),
                            (&mut p_y_a as *mut u64).cast(),
                            (&mut p_y_b as *mut u64).cast(),
                            (&mut n_qkv as *mut i32).cast(),
                            (&mut n_z as *mut i32).cast(),
                            (&mut n_a as *mut i32).cast(),
                            (&mut n_b as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            tc_4way_fn,
                            grid,
                            block,
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    }
                } else if let Some(ref fused_4way_fn) = k.fused_gdn_in_proj_4way_sm120 {
                    // SAFETY: Kernel arguments match `fused_gdn_in_proj_4way_sm120` (20 args).
                    unsafe {
                        let mut args: [*mut c_void; 20] = [
                            (&mut p_qkv_w as *mut u64).cast(),
                            (&mut p_qkv_sc as *mut u64).cast(),
                            (&mut qkv_t as *mut f32).cast(),
                            (&mut p_z_w as *mut u64).cast(),
                            (&mut p_z_sc as *mut u64).cast(),
                            (&mut z_t as *mut f32).cast(),
                            (&mut p_a_w as *mut u64).cast(),
                            (&mut p_b_w as *mut u64).cast(),
                            (&mut p_x_fp16 as *mut u64).cast(),
                            (&mut p_x_f32 as *mut u64).cast(),
                            (&mut p_y_qkv as *mut u64).cast(),
                            (&mut p_y_z as *mut u64).cast(),
                            (&mut p_y_a as *mut u64).cast(),
                            (&mut p_y_b as *mut u64).cast(),
                            (&mut n_qkv as *mut i32).cast(),
                            (&mut n_z as *mut i32).cast(),
                            (&mut n_a as *mut i32).cast(),
                            (&mut n_b as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            fused_4way_fn,
                            (total_blocks, 1, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    }
                }
            } else {
                let x_nvfp4 = match x_nvfp4_from_hc {
                    Some(pq) => Some(pq),
                    None => prequantize_x_nvfp4(ctx, x_f32, b, &[&la.in_proj_qkv, &la.in_proj_z])?,
                };
                let mixed_gdn_bf16 = match ctx.multi_slot {
                    Some(MultiSlotLayer::MixedGdn { decode_c, .. }) => {
                        should_use_v34_mixed_gdn_bf16_deep(
                            ctx.use_sm120,
                            b,
                            b - decode_c,
                            k.gdn_decode_multi_slot_bf16io_v34_sm120.is_some(),
                            k.has_v34_gdn_bf16_prefill(),
                        )
                    }
                    _ => false,
                };
                let want_gdn_bf16 = (should_use_v34_gdn_bf16_prefill(
                    ctx.use_sm120,
                    b,
                    ctx.multi_slot.is_some(),
                    k.has_v34_gdn_bf16_prefill(),
                ) || mixed_gdn_bf16)
                    && should_use_v9_gdn_conv_2d(ctx.use_sm120, b, true)
                    && should_use_v27_gdn_tc(
                        b,
                        ctx.v27_gdn_tc && ctx.use_sm120,
                        ckpt.is_some_and(|c| c.recording_verify),
                    )
                    && should_use_v28_gdn(ctx.v28.gdn || ctx.v30.gdn_2warp, true, b);
                if want_gdn_bf16
                    && (launch_dense_with_nvfp4_prequant_bf16_out(
                        ctx,
                        &la.in_proj_qkv,
                        x_nvfp4,
                        s.qkv_buf.device_ptr(),
                    )? || launch_dense_nvfp4_bf16_out(
                        ctx,
                        &la.in_proj_qkv,
                        x_f32,
                        s.qkv_buf.device_ptr(),
                        b,
                    )?)
                {
                    gdn_qkv_is_bf16 = true;
                } else {
                    launch_dense_with_nvfp4_prequant(
                        ctx,
                        &la.in_proj_qkv,
                        x_f32,
                        x_fp16,
                        x_nvfp4,
                        s.qkv_buf.device_ptr(),
                        b,
                    )?;
                }
                if want_gdn_bf16
                    && (launch_dense_with_nvfp4_prequant_bf16_out(
                        ctx,
                        &la.in_proj_z,
                        x_nvfp4,
                        s.z_buf.device_ptr(),
                    )? || launch_dense_nvfp4_bf16_out(
                        ctx,
                        &la.in_proj_z,
                        x_f32,
                        s.z_buf.device_ptr(),
                        b,
                    )?)
                {
                    gdn_z_is_bf16 = true;
                } else {
                    launch_dense_with_nvfp4_prequant(
                        ctx,
                        &la.in_proj_z,
                        x_f32,
                        x_fp16,
                        x_nvfp4,
                        s.z_buf.device_ptr(),
                        b,
                    )?;
                }
                if let (
                    DenseWeight::Bf16 { buf: wa_buf, n: na, k: ka },
                    DenseWeight::Bf16 { buf: wb_buf, n: nb, k: kb },
                ) = (&la.in_proj_a, &la.in_proj_b)
                    && *ka == *kb
                    && b >= 8
                    && ctx.cublas.is_none()
                    && k.v34[V34_FUSED_GDN_IN_PROJ_AB].is_some()
                {
                    let mut p_wa = wa_buf.device_ptr();
                    let mut p_wb = wb_buf.device_ptr();
                    let mut p_x = x_f32;
                    let mut p_ya = s.a_buf.device_ptr();
                    let mut p_yb = s.b_buf.device_ptr();
                    let mut na_arg = *na;
                    let mut nb_arg = *nb;
                    let mut k_arg = *ka;
                    let mut b_arg = b;
                    launch_v34(
                        k,
                        V34_FUSED_GDN_IN_PROJ_AB,
                        (
                            (((na_arg + nb_arg) as u32).div_ceil(32), (b as u32).div_ceil(16), 1),
                            (128, 1, 1),
                        ),
                        stream,
                        ctx.use_pdl,
                        &mut kernel_args![p_wa, p_wb, p_x, p_ya, p_yb, na_arg, nb_arg, k_arg, b_arg],
                    )?;
                } else if let (
                    Some(cb),
                    DenseWeight::Bf16 { buf: wa_buf, n: na, k: ka },
                    DenseWeight::Bf16 { buf: wb_buf, n: nb, k: kb },
                ) = (ctx.cublas, &la.in_proj_a, &la.in_proj_b)
                    && should_share_gdn_ab_bf16_convert(b, true, true, true, *ka, *kb)
                {
                    if !hc_out.x_bf16_ready {
                        let mut xp = x_f32;
                        let mut dst_bf16 = ctx.x_bf16_tmp;
                        let mut tot = b * (*ka);
                        // SAFETY: Kernel arguments match `f32_to_bf16_vec`.
                        unsafe {
                            let mut args: [*mut c_void; 3] = [
                                (&mut xp as *mut u64).cast(),
                                (&mut dst_bf16 as *mut u64).cast(),
                                (&mut tot as *mut i32).cast(),
                            ];
                            k.f32_to_bf16_vec.launch(
                                ((tot as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut args,
                            )?;
                        }
                    }
                    cb.gemm_bf16_f32(
                        wa_buf.device_ptr(),
                        ctx.x_bf16_tmp,
                        s.a_buf.device_ptr(),
                        (*na, b, *ka),
                    )?;
                    cb.gemm_bf16_f32(
                        wb_buf.device_ptr(),
                        ctx.x_bf16_tmp,
                        s.b_buf.device_ptr(),
                        (*nb, b, *kb),
                    )?;
                } else {
                    launch_dense_with_fp16x(
                        ctx,
                        &la.in_proj_a,
                        x_f32,
                        x_fp16,
                        s.a_buf.device_ptr(),
                        b,
                    )?;
                    launch_dense_with_fp16x(
                        ctx,
                        &la.in_proj_b,
                        x_f32,
                        x_fp16,
                        s.b_buf.device_ptr(),
                        b,
                    )?;
                }
            }

            let (ssm_in_bank, ssm_out_bank, recording_verify) = match ckpt {
                Some(c) => (c.ssm_in_bank, c.ssm_out_bank, c.recording_verify),
                None => (0, 0, false),
            };
            let has_gdn_norm = k.gdn_rmsnorm_silu_gate_fp16_d128.is_some()
                || k.gdn_rmsnorm_silu_gate_d128.is_some();
            let gdn_oproj_nvfp4_ok = if let (
                Some(lt),
                DenseWeight::Nvfp4 {
                    scales_128x4: Some(w_swz),
                    tensor_scale,
                    n,
                    k: kdim,
                    ..
                },
            ) = (ctx.cublaslt_nvfp4, &la.out_proj)
            {
                let b_gemm = cublaslt_nvfp4_bucket_m(b);
                *kdim == 4096
                    && *n % 16 == 0
                    && full_attn_oproj_nvfp4_buffers_fit(
                        b_gemm,
                        ctx.max_scratch_b,
                        ctx.act_nvfp4_packed_bytes,
                        ctx.act_nvfp4_scales_bytes,
                    )
                    && nvfp4_prefill_act_tensor_scale(*tensor_scale).is_some()
                    && lt
                        .resolve_plan((*n, b_gemm, *kdim), w_swz.device_ptr(), ctx.act_nvfp4_scales)
                        .is_some()
            } else {
                false
            };
            let gdn_bf16_recur_loaded = if ctx.v30.gdn_2warp {
                k.gdn_recur_2warp_bf16io_v34_sm120.is_some()
            } else {
                k.gdn_prefill_tc_chunk16_recur_bf16io_v34_sm120.is_some()
            };
            let mixed_gdn_bf16_ok = match ctx.multi_slot {
                Some(MultiSlotLayer::MixedGdn { decode_c, .. }) => {
                    should_use_v34_mixed_gdn_bf16_deep(
                        ctx.use_sm120,
                        b,
                        b - decode_c,
                        k.gdn_decode_multi_slot_bf16io_v34_sm120.is_some(),
                        k.has_v34_gdn_bf16_prefill(),
                    )
                }
                _ => false,
            };
            let gdn_bf16_deep = should_use_v34_gdn_bf16_deep_prefill(
                ctx.use_sm120,
                b,
                gdn_qkv_is_bf16
                    && gdn_z_is_bf16
                    && !conv_already_done
                    && (ctx.multi_slot.is_none() || mixed_gdn_bf16_ok),
                should_use_v27_gdn_tc(b, ctx.v27_gdn_tc && ctx.use_sm120, recording_verify)
                    && should_use_v28_gdn(ctx.v28.gdn || ctx.v30.gdn_2warp, has_gdn_norm, b),
                k.gdn_conv1d_silu_bf16_io_v34_sm120.is_some()
                    && k.gdn_prefill_tc_chunk16_prep_bf16in_v34_sm120.is_some()
                    && gdn_bf16_recur_loaded
                    && k.gdn_rmsnorm_silu_gate_bf16io_quant_v34_sm120.is_some(),
                gdn_oproj_nvfp4_ok,
            );

            // Exact GatedDeltaNet causal depthwise conv1d (k=4) + SiLU BEFORE delta-rule SSM
            // (skipped when `fused_gdn_in_proj_4way_conv_sm120` already ran conv+SiLU+ckpt in-register!).
            let mut p_qkv = s.qkv_buf.device_ptr();
            if !conv_already_done && ctx.multi_slot.is_none() {
                let mut p_cw = la.conv1d_w.device_ptr();
                let mut p_cs = la.conv_state.device_ptr();
                if gdn_bf16_deep
                    && let Some(conv_bf16_fn) = k.gdn_conv1d_silu_bf16_io_v34_sm120.as_ref()
                {
                    // V15 Batch 3B: 8-frame tiled BF16->BF16 conv1d+SiLU with folded race-free
                    // `conv_state` update on `blockIdx.y == 0` (halves `s.hc_up` + kills 30 launches).
                    let mut p_qkv_out = s.hc_up.device_ptr();
                    // SAFETY: Kernel arguments match `gdn_conv1d_silu_bf16_io_v34_sm120` (5 args).
                    unsafe {
                        let mut args_conv = kernel_args![p_qkv, p_cw, p_cs, p_qkv_out, b_arg];
                        launch_pdl_if_supported(
                            conv_bf16_fn,
                            gdn_conv1d_bf16_io_grid(b),
                            (256, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args_conv,
                        )?;
                    }
                    p_qkv = p_qkv_out;
                } else if gdn_qkv_is_bf16
                    && let (Some(conv_2d_fn), Some(conv_upd_fn)) = (
                        k.gdn_conv1d_silu_prefill_2d_bf16_in_v34_sm120.as_ref(),
                        k.gdn_conv1d_update_state_bf16_v34_sm120.as_ref(),
                    )
                {
                    let mut p_qkv_out = s.hc_up.device_ptr();
                    // SAFETY: Kernel arguments match `gdn_conv1d_silu_prefill_2d_bf16_in_v34_sm120` (5 args).
                    unsafe {
                        let mut args_conv = kernel_args![p_qkv, p_cw, p_cs, p_qkv_out, b_arg];
                        launch_pdl_if_supported(
                            conv_2d_fn,
                            (32, b as u32, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args_conv,
                        )?;
                        let mut args_upd = kernel_args![p_qkv, p_cs, b_arg];
                        launch_pdl_if_supported(
                            conv_upd_fn,
                            (32, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args_upd,
                        )?;
                    }
                    p_qkv = p_qkv_out;
                } else if should_use_v9_gdn_conv_2d(
                    ctx.use_sm120,
                    b,
                    k.gdn_conv1d_silu_prefill_2d_sm120.is_some()
                        && k.gdn_conv1d_update_state_sm120.is_some(),
                ) && let (Some(conv_2d_fn), Some(conv_upd_fn)) = (
                    k.gdn_conv1d_silu_prefill_2d_sm120.as_ref(),
                    k.gdn_conv1d_update_state_sm120.as_ref(),
                ) {
                    // V9 2D parallel conv1d + SiLU into disjoint `s.hc_up` (`[B, 8192]` F32,
                    // free during GDN attention!) then update rolling `conv_state` from raw `qkv_buf`.
                    let mut p_qkv_out = s.hc_up.device_ptr();
                    // SAFETY: Kernel arguments match `gdn_conv1d_silu_prefill_2d_sm120` (5 args);
                    // `p_qkv_out` (`s.hc_up`) is strictly disjoint from `p_qkv` (`s.qkv_buf`).
                    unsafe {
                        let mut args_conv: [*mut c_void; 5] = [
                            (&mut p_qkv as *mut u64).cast(),
                            (&mut p_cw as *mut u64).cast(),
                            (&mut p_cs as *mut u64).cast(),
                            (&mut p_qkv_out as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            conv_2d_fn,
                            (32, b as u32, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args_conv,
                        )?;
                    }
                    // SAFETY: Kernel arguments match `gdn_conv1d_update_state_sm120` (3 args).
                    unsafe {
                        let mut args_upd: [*mut c_void; 3] = [
                            (&mut p_qkv as *mut u64).cast(),
                            (&mut p_cs as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            conv_upd_fn,
                            (32, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args_upd,
                        )?;
                    }
                    p_qkv = p_qkv_out;
                } else {
                    // SAFETY: Kernel arguments match `gdn_conv1d_silu_8192`.
                    unsafe {
                        let mut args_conv: [*mut c_void; 4] = [
                            (&mut p_qkv as *mut u64).cast(),
                            (&mut p_cw as *mut u64).cast(),
                            (&mut p_cs as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        k.gdn_conv1d_silu_8192.launch(
                            (32, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args_conv,
                        )?;
                    }
                }
            }

            let mut p_z = s.z_buf.device_ptr();
            let mut p_a = s.a_buf.device_ptr();
            let mut p_b = s.b_buf.device_ptr();
            let mut p_alog = la.a_log.device_ptr();
            let mut p_dt = la.dt_bias.device_ptr();
            let mut p_nw = la.norm.device_ptr();
            let mut p_ssm = la.ssm_ptr(ssm_in_bank);
            let mut p_ssm_out = la.ssm_ptr(ssm_out_bank);
            let mut p_out = s.attn_out.device_ptr();
            let launch_gdn_norm_gate = |p_raw_out: u64,
                                        mut p_z_arg: u64,
                                        mut p_nw_arg: u64,
                                        mut p_out_arg: u64,
                                        mut b_n: i32|
             -> Result<Option<u64>> {
                let mut p_raw = p_raw_out;
                if can_use_gdn_rmsnorm_silu_gate_fp16(
                    ctx.use_sm120,
                    b,
                    k.gdn_rmsnorm_silu_gate_fp16_d128.is_some(),
                ) && let Some(ref norm_fp16_fn) = k.gdn_rmsnorm_silu_gate_fp16_d128
                {
                    let mut p_out_fp16 = s.x_bf16_tmp.device_ptr();
                    // SAFETY: Kernel arguments match `gdn_rmsnorm_silu_gate_fp16_d128` (6 args, in-place safe).
                    unsafe {
                        let mut args_norm: [*mut c_void; 6] = [
                            (&mut p_raw as *mut u64).cast(),
                            (&mut p_z_arg as *mut u64).cast(),
                            (&mut p_nw_arg as *mut u64).cast(),
                            (&mut p_out_arg as *mut u64).cast(),
                            (&mut p_out_fp16 as *mut u64).cast(),
                            (&mut b_n as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            norm_fp16_fn,
                            (32, b as u32, 1),
                            (32, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args_norm,
                        )?;
                    }
                    return Ok(Some(s.x_bf16_tmp.device_ptr()));
                }
                if let Some(ref norm_fn) = k.gdn_rmsnorm_silu_gate_d128 {
                    // SAFETY: Kernel arguments match `gdn_rmsnorm_silu_gate_d128` (5 args, in-place safe).
                    unsafe {
                        let mut args_norm: [*mut c_void; 5] = [
                            (&mut p_raw as *mut u64).cast(),
                            (&mut p_z_arg as *mut u64).cast(),
                            (&mut p_nw_arg as *mut u64).cast(),
                            (&mut p_out_arg as *mut u64).cast(),
                            (&mut b_n as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            norm_fn,
                            (32, b as u32, 1),
                            (32, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args_norm,
                        )?;
                    }
                } else if let Some(ref norm_fp16_fn) = k.gdn_rmsnorm_silu_gate_fp16_d128 {
                    let mut p_out_fp16 = 0u64;
                    // SAFETY: Kernel arguments match `gdn_rmsnorm_silu_gate_fp16_d128` (nullable `out_fp16`).
                    unsafe {
                        let mut args_norm: [*mut c_void; 6] = [
                            (&mut p_raw as *mut u64).cast(),
                            (&mut p_z_arg as *mut u64).cast(),
                            (&mut p_nw_arg as *mut u64).cast(),
                            (&mut p_out_arg as *mut u64).cast(),
                            (&mut p_out_fp16 as *mut u64).cast(),
                            (&mut b_n as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            norm_fp16_fn,
                            (32, b as u32, 1),
                            (32, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args_norm,
                        )?;
                    }
                }
                Ok(None)
            };

            mark_verify_stage(ctx, VerifyLayerStage::GdnProj)?;
            // `Some(out_fp16)` once the V14 kernel already normalized + gated `attn_out`.
            let mut v14_gdn_out_fp16: Option<Option<u64>> = None;
            let is_raw_gdn_out = if let Some(MultiSlotLayer::GdnVerify(v)) = ctx.multi_slot {
                // V25 C-slot K-token verify: the gated output is already normalized.
                v14_gdn_out_fp16 = Some(dispatch_gdn_verify_multi_slot(ctx, la, s, v, b)?);
                true
            } else if let Some(MultiSlotLayer::BatchedPrefillGdn {
                decode_c,
                ssm_ptr_table,
                conv_ptr_table,
                conv_tickets,
                count,
                slices,
            }) = ctx.multi_slot
            {
                // Item 6C + Wave 9B: Optional decode rows `0..decode_c` + isolated short-prompt
                // slices directly into each slot's SSM & conv state, then shared norm+gate+out_proj!
                if !has_gdn_norm {
                    bail!("batched short prefill GDN requires a GDN RMSNorm gate kernel");
                }
                let mut p_cw = la.conv1d_w.device_ptr();
                if decode_c > 0 {
                    let Some(ms_fn) = k.gdn_decode_multi_slot_v13_sm120.as_ref() else {
                        bail!("mixed short GDN requires gdn_decode_multi_slot_v13_sm120");
                    };
                    let mut p_ssm_tbl = ssm_ptr_table;
                    let mut p_conv_tbl = conv_ptr_table;
                    let mut p_tickets = conv_tickets;
                    let mut dc_arg = decode_c;
                    // SAFETY: Kernel arguments match `gdn_decode_multi_slot_v13_sm120` (11 args).
                    unsafe {
                        let mut args_gdn: [*mut c_void; 11] = [
                            (&mut p_qkv as *mut u64).cast(),
                            (&mut p_cw as *mut u64).cast(),
                            (&mut p_a as *mut u64).cast(),
                            (&mut p_b as *mut u64).cast(),
                            (&mut p_alog as *mut u64).cast(),
                            (&mut p_dt as *mut u64).cast(),
                            (&mut p_ssm_tbl as *mut u64).cast(),
                            (&mut p_conv_tbl as *mut u64).cast(),
                            (&mut p_tickets as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut dc_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            ms_fn,
                            (32, 8, decode_c as u32),
                            (128, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args_gdn,
                        )?;
                    }
                }
                for sl in &slices[..count] {
                    if sl.len == 0 {
                        continue;
                    }
                    let mut p_qkv_s = s.qkv_buf.device_ptr() + (sl.row_offset * 8192 * 4) as u64;
                    let mut p_cs_s = sl.conv_ptr;
                    let mut sb_arg = sl.len as i32;
                    if let (Some(conv_2d_fn), Some(conv_upd_fn)) = (
                        k.gdn_conv1d_silu_prefill_2d_sm120.as_ref(),
                        k.gdn_conv1d_update_state_sm120.as_ref(),
                    ) {
                        let mut p_qkv_out_s = s.hc_up.device_ptr() + (sl.row_offset * 8192 * 4) as u64;
                        // SAFETY: Arguments match `gdn_conv1d_silu_prefill_2d_sm120` (5 args).
                        unsafe {
                            let mut args_conv =
                                kernel_args![p_qkv_s, p_cw, p_cs_s, p_qkv_out_s, sb_arg];
                            launch_pdl_if_supported(
                                conv_2d_fn,
                                (32, sl.len as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_conv,
                            )?;
                        }
                        // SAFETY: Arguments match `gdn_conv1d_update_state_sm120` (3 args).
                        unsafe {
                            let mut args_upd = kernel_args![p_qkv_s, p_cs_s, sb_arg];
                            launch_pdl_if_supported(
                                conv_upd_fn,
                                (32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_upd,
                            )?;
                        }
                        p_qkv_s = p_qkv_out_s;
                    } else {
                        // SAFETY: Arguments match `gdn_conv1d_silu_8192` (4 args).
                        unsafe {
                            let mut args_conv = kernel_args![p_qkv_s, p_cw, p_cs_s, sb_arg];
                            k.gdn_conv1d_silu_8192.launch(
                                (32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut args_conv,
                            )?;
                        }
                    }
                    let mut p_a_s = s.a_buf.device_ptr() + (sl.row_offset * 32 * 4) as u64;
                    let mut p_b_s = s.b_buf.device_ptr() + (sl.row_offset * 32 * 4) as u64;
                    let mut p_z_s = s.z_buf.device_ptr() + (sl.row_offset * 4096 * 4) as u64;
                    let mut p_out_s = s.attn_out.device_ptr() + (sl.row_offset * 4096 * 4) as u64;
                    let mut p_ssm_s = sl.ssm_ptr;
                    if should_use_v27_gdn_tc(sb_arg, ctx.v27_gdn_tc && ctx.use_sm120, false) {
                        let mut num_chunks = sl.len.div_ceil(V27_GDN_CHUNK) as i32;
                        let mut p_wq = s.v27_ws_q.device_ptr();
                        let mut p_wk = s.v27_ws_k.device_ptr();
                        let mut p_wg = s.v27_ws_g.device_ptr();
                        let mut p_ws = s.v27_ws_solve.device_ptr();
                        let mut p_wm = s.v27_ws_mqk.device_ptr();
                        launch_v27(
                            k,
                            V27_GDN_PREP,
                            ((num_chunks as u32, 32, 1), (128, 1, 1)),
                            stream,
                            ctx.use_pdl,
                            &mut kernel_args![
                                p_qkv_s, p_a_s, p_b_s, p_alog, p_dt, p_wq, p_wk, p_wg, p_ws,
                                p_wm, sb_arg, num_chunks
                            ],
                        )?;
                        let mut p_raw_nw = 0u64;
                        if should_use_v28_gdn(ctx.v28.gdn || ctx.v30.gdn_2warp, has_gdn_norm, sb_arg) {
                            let args = &mut kernel_args![
                                p_wq, p_wk, p_wg, p_ws, p_wm, p_qkv_s, p_z_s, p_raw_nw, p_ssm_s,
                                p_out_s, sb_arg, num_chunks
                            ];
                            if ctx.v30.gdn_2warp {
                                launch_v30(k, V30_GDN_RECUR_2WARP, V30_GDN_RECUR_2WARP_DIMS, stream, ctx.use_pdl, args)?;
                            } else {
                                launch_v28(k, V28_GDN_RECUR, v28_gdn_recur_dims(ctx.sm_grid.sm_count), stream, ctx.use_pdl, args)?;
                            }
                        } else {
                            let dv_tiles = v27_gdn_recur_dv_tiles(ctx.sm_grid.sm_count as u32, sb_arg).max(2);
                            launch_v27(
                                k,
                                V27_GDN_RECUR,
                                ((32, dv_tiles, 1), (256, 1, 1)),
                                stream,
                                ctx.use_pdl,
                                &mut kernel_args![
                                    p_wq, p_wk, p_wg, p_ws, p_wm, p_qkv_s, p_z_s, p_raw_nw,
                                    p_ssm_s, p_out_s, sb_arg, num_chunks
                                ],
                            )?;
                        }
                    } else if let Some(ref pref_fn) = k.fused_linear_attn_prefill_sm120_d128 {
                        // SAFETY: Arguments match `fused_linear_attn_prefill_sm120_d128` (8 args).
                        unsafe {
                            let mut args_gdn = kernel_args![
                                p_qkv_s, p_a_s, p_b_s, p_alog, p_dt, p_ssm_s, p_out_s, sb_arg
                            ];
                            launch_pdl_if_supported(
                                pref_fn,
                                (32, 8, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_gdn,
                            )?;
                        }
                    } else {
                        bail!("batched prefill GDN needs V27 or fused_linear_attn_prefill_sm120_d128");
                    }
                }
                true
            } else if let Some(MultiSlotLayer::MixedGdn {
                decode_c,
                ssm_ptr_table,
                conv_ptr_table,
                conv_tickets,
            }) = ctx.multi_slot
            {
                // Unified ragged mixed prefill + decode GDN: rows `0..decode_c` run multi-slot
                // decode GDN, and rows `decode_c..b` run single-stream chunked prefill GDN
                // against `la.state` + `la.conv_state`, sharing all projections + MoE weights.
                let ms_fn_opt = if gdn_bf16_deep {
                    k.gdn_decode_multi_slot_bf16io_v34_sm120.as_ref()
                } else {
                    k.gdn_decode_multi_slot_v13_sm120.as_ref()
                };
                let Some(ms_fn) = ms_fn_opt else {
                    bail!("mixed GDN requires gdn_decode_multi_slot kernel");
                };
                if !has_gdn_norm {
                    bail!("mixed GDN requires a GDN RMSNorm gate kernel");
                }
                let mut p_cw = la.conv1d_w.device_ptr();
                let mut p_ssm_tbl = ssm_ptr_table;
                let mut p_conv_tbl = conv_ptr_table;
                let mut p_tickets = conv_tickets;
                let mut dc_arg = decode_c;
                // SAFETY: Kernel arguments match `gdn_decode_multi_slot[_bf16io]` (11 args).
                unsafe {
                    let mut args_gdn: [*mut c_void; 11] = [
                        (&mut p_qkv as *mut u64).cast(),
                        (&mut p_cw as *mut u64).cast(),
                        (&mut p_a as *mut u64).cast(),
                        (&mut p_b as *mut u64).cast(),
                        (&mut p_alog as *mut u64).cast(),
                        (&mut p_dt as *mut u64).cast(),
                        (&mut p_ssm_tbl as *mut u64).cast(),
                        (&mut p_conv_tbl as *mut u64).cast(),
                        (&mut p_tickets as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut dc_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        ms_fn,
                        (32, 8, decode_c as u32),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args_gdn,
                    )?;
                }
                let p_rows = b - decode_c;
                if p_rows > 0 && gdn_bf16_deep {
                    // Wave 9A: V34 BF16 deep GDN path for prefill rows `decode_c..b`!
                    let off = decode_c as usize;
                    let mut p_qkv_p = p_qkv + (off * 8192 * 2) as u64;
                    let p_a_p = p_a + (off * 32 * 4) as u64;
                    let p_b_p = p_b + (off * 32 * 4) as u64;
                    let p_z_p = p_z + (off * 4096 * 2) as u64;
                    let p_out_p = p_out + (off * 4096 * 2) as u64;
                    let mut p_cs = la.conv_state.device_ptr();
                    let mut pb_arg = p_rows;
                    let conv_bf16_fn = k
                        .gdn_conv1d_silu_bf16_io_v34_sm120
                        .as_ref()
                        .expect("checked by gdn_bf16_deep");
                    let mut p_qkv_out = s.hc_up.device_ptr();
                    // SAFETY: Disjoint `s.hc_up` holds convolved BF16 prefill rows `0..p_rows`.
                    unsafe {
                        let mut args_conv =
                            kernel_args![p_qkv_p, p_cw, p_cs, p_qkv_out, pb_arg];
                        launch_pdl_if_supported(
                            conv_bf16_fn,
                            gdn_conv1d_bf16_io_grid(p_rows),
                            (256, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args_conv,
                        )?;
                    }
                    let mut p_wq = s.v27_ws_q.device_ptr();
                    let mut p_wk = s.v27_ws_k.device_ptr();
                    let mut p_wg = s.v27_ws_g.device_ptr();
                    let mut p_ws = s.v27_ws_solve.device_ptr();
                    let mut p_wm = s.v27_ws_mqk.device_ptr();
                    for (sl_off, sl_b) in gdn_prefill_subtile_slices_with_cap(
                        p_rows as usize,
                        resolve_gdn_l2_subtile_max_b(),
                    ) {
                        let mut sl_b_arg = sl_b as i32;
                        let mut num_chunks = sl_b.div_ceil(V27_GDN_CHUNK) as i32;
                        let mut p_qkv_sl = p_qkv_out + (sl_off * 8192 * 2) as u64;
                        let mut p_a_sl = p_a_p + (sl_off * 32 * 4) as u64;
                        let mut p_b_sl = p_b_p + (sl_off * 32 * 4) as u64;
                        let mut p_z_sl = p_z_p + (sl_off * 4096 * 2) as u64;
                        let mut p_out_sl = p_out_p + (sl_off * 4096 * 2) as u64;
                        if let (Some(prep_ws_fn), Some(recur_ws_fn)) = (
                            k.gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120.as_ref(),
                            k.gdn_recur_2warp_bf16ws_v34_sm120.as_ref(),
                        ) {
                            unsafe {
                                let mut args_prep = kernel_args![
                                    p_qkv_sl, p_a_sl, p_b_sl, p_alog, p_dt, p_wq, p_wk, p_wg,
                                    p_ws, p_wm, sl_b_arg, num_chunks
                                ];
                                launch_pdl_if_supported(
                                    prep_ws_fn,
                                    gdn_prep_bf16ws_grid(num_chunks),
                                    (128, 1, 1),
                                    0,
                                    stream,
                                    ctx.use_pdl,
                                    &mut args_prep,
                                )?;
                            }
                            let mut p_raw_nw = 0u64;
                            let ws_dims = gdn_recur_bf16ws_dims_for_sm(ctx.sm_grid.sm_count);
                            unsafe {
                                let mut args_rec = kernel_args![
                                    p_wq, p_wk, p_wg, p_ws, p_wm, p_qkv_sl, p_z_sl, p_raw_nw,
                                    p_ssm, p_out_sl, sl_b_arg, num_chunks
                                ];
                                launch_pdl_if_supported(
                                    recur_ws_fn,
                                    ws_dims.0,
                                    ws_dims.1,
                                    0,
                                    stream,
                                    ctx.use_pdl,
                                    &mut args_rec,
                                )?;
                            }
                        } else {
                            let prep_bf16_fn = k
                                .gdn_prefill_tc_chunk16_prep_bf16in_v34_sm120
                                .as_ref()
                                .expect("checked by gdn_bf16_deep");
                            let (recur_bf16_fn, recur_dims) = if ctx.v30.gdn_2warp {
                                (
                                    k.gdn_recur_2warp_bf16io_v34_sm120
                                        .as_ref()
                                        .expect("checked by gdn_bf16_deep"),
                                    V30_GDN_RECUR_2WARP_DIMS,
                                )
                            } else {
                                (
                                    k.gdn_prefill_tc_chunk16_recur_bf16io_v34_sm120
                                        .as_ref()
                                        .expect("checked by gdn_bf16_deep"),
                                    v28_gdn_recur_dims(ctx.sm_grid.sm_count),
                                )
                            };
                            unsafe {
                                let mut args_prep = kernel_args![
                                    p_qkv_sl, p_a_sl, p_b_sl, p_alog, p_dt, p_wq, p_wk, p_wg,
                                    p_ws, p_wm, sl_b_arg, num_chunks
                                ];
                                launch_pdl_if_supported(
                                    prep_bf16_fn,
                                    (num_chunks as u32, 32, 1),
                                    (128, 1, 1),
                                    0,
                                    stream,
                                    ctx.use_pdl,
                                    &mut args_prep,
                                )?;
                            }
                            let mut p_raw_nw = 0u64;
                            unsafe {
                                let mut args_rec = kernel_args![
                                    p_wq, p_wk, p_wg, p_ws, p_wm, p_qkv_sl, p_z_sl, p_raw_nw,
                                    p_ssm, p_out_sl, sl_b_arg, num_chunks
                                ];
                                launch_pdl_if_supported(
                                    recur_bf16_fn,
                                    recur_dims.0,
                                    recur_dims.1,
                                    0,
                                    stream,
                                    ctx.use_pdl,
                                    &mut args_rec,
                                )?;
                            }
                        }
                    }
                } else if p_rows > 0 {
                    let off = decode_c as usize;
                    let mut p_qkv_p = p_qkv + (off * 8192 * 4) as u64;
                    let mut p_a_p = p_a + (off * 32 * 4) as u64;
                    let mut p_b_p = p_b + (off * 32 * 4) as u64;
                    let mut p_z_p = p_z + (off * 4096 * 4) as u64;
                    let mut p_out_p = p_out + (off * 4096 * 4) as u64;
                    let mut p_cs = la.conv_state.device_ptr();
                    let mut pb_arg = p_rows;
                    if should_use_v9_gdn_conv_2d(
                        ctx.use_sm120,
                        p_rows,
                        k.gdn_conv1d_silu_prefill_2d_sm120.is_some()
                            && k.gdn_conv1d_update_state_sm120.is_some(),
                    ) && let (Some(conv_2d_fn), Some(conv_upd_fn)) = (
                        k.gdn_conv1d_silu_prefill_2d_sm120.as_ref(),
                        k.gdn_conv1d_update_state_sm120.as_ref(),
                    ) {
                        let mut p_qkv_out = s.hc_up.device_ptr();
                        // SAFETY: Disjoint `s.hc_up` holds convolved prefill rows `0..p_rows`.
                        unsafe {
                            let mut args_conv: [*mut c_void; 5] = [
                                (&mut p_qkv_p as *mut u64).cast(),
                                (&mut p_cw as *mut u64).cast(),
                                (&mut p_cs as *mut u64).cast(),
                                (&mut p_qkv_out as *mut u64).cast(),
                                (&mut pb_arg as *mut i32).cast(),
                            ];
                            launch_pdl_if_supported(
                                conv_2d_fn,
                                (32, p_rows as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_conv,
                            )?;
                            let mut args_upd: [*mut c_void; 3] = [
                                (&mut p_qkv_p as *mut u64).cast(),
                                (&mut p_cs as *mut u64).cast(),
                                (&mut pb_arg as *mut i32).cast(),
                            ];
                            launch_pdl_if_supported(
                                conv_upd_fn,
                                (32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_upd,
                            )?;
                        }
                        p_qkv_p = p_qkv_out;
                    } else {
                        // SAFETY: Kernel arguments match `gdn_conv1d_silu_8192`.
                        unsafe {
                            let mut args_conv: [*mut c_void; 4] = [
                                (&mut p_qkv_p as *mut u64).cast(),
                                (&mut p_cw as *mut u64).cast(),
                                (&mut p_cs as *mut u64).cast(),
                                (&mut pb_arg as *mut i32).cast(),
                            ];
                            k.gdn_conv1d_silu_8192.launch(
                                (32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut args_conv,
                            )?;
                        }
                    }
                    if should_use_v27_gdn_tc(p_rows, ctx.v27_gdn_tc && ctx.use_sm120, false) {
                        let mut num_chunks = (p_rows as usize).div_ceil(V27_GDN_CHUNK) as i32;
                        let mut p_wq = s.v27_ws_q.device_ptr();
                        let mut p_wk = s.v27_ws_k.device_ptr();
                        let mut p_wg = s.v27_ws_g.device_ptr();
                        let mut p_ws = s.v27_ws_solve.device_ptr();
                        let mut p_wm = s.v27_ws_mqk.device_ptr();
                        launch_v27(
                            k,
                            V27_GDN_PREP,
                            ((num_chunks as u32, 32, 1), (128, 1, 1)),
                            stream,
                            ctx.use_pdl,
                            &mut kernel_args![
                                p_qkv_p, p_a_p, p_b_p, p_alog, p_dt, p_wq, p_wk, p_wg, p_ws, p_wm,
                                pb_arg, num_chunks
                            ],
                        )?;
                        let mut p_raw_nw = 0u64;
                        if should_use_v28_gdn(ctx.v28.gdn || ctx.v30.gdn_2warp, has_gdn_norm, p_rows) {
                            let args = &mut kernel_args![
                                p_wq, p_wk, p_wg, p_ws, p_wm, p_qkv_p, p_z_p, p_raw_nw, p_ssm,
                                p_out_p, pb_arg, num_chunks
                            ];
                            if ctx.v30.gdn_2warp {
                                launch_v30(k, V30_GDN_RECUR_2WARP, V30_GDN_RECUR_2WARP_DIMS, stream, ctx.use_pdl, args)?;
                            } else {
                                launch_v28(k, V28_GDN_RECUR, v28_gdn_recur_dims(ctx.sm_grid.sm_count), stream, ctx.use_pdl, args)?;
                            }
                        } else {
                            let dv_tiles = v27_gdn_recur_dv_tiles(ctx.sm_grid.sm_count as u32, p_rows).max(2);
                            launch_v27(
                                k,
                                V27_GDN_RECUR,
                                ((32, dv_tiles, 1), (256, 1, 1)),
                                stream,
                                ctx.use_pdl,
                                &mut kernel_args![
                                    p_wq, p_wk, p_wg, p_ws, p_wm, p_qkv_p, p_z_p, p_raw_nw, p_ssm,
                                    p_out_p, pb_arg, num_chunks
                                ],
                            )?;
                        }
                    } else if let Some(ref pref_fn) = k.fused_linear_attn_prefill_sm120_d128 {
                        // SAFETY: Kernel arguments match `fused_linear_attn_prefill_sm120_d128` (8 args).
                        unsafe {
                            let mut args_gdn: [*mut c_void; 8] = [
                                (&mut p_qkv_p as *mut u64).cast(),
                                (&mut p_a_p as *mut u64).cast(),
                                (&mut p_b_p as *mut u64).cast(),
                                (&mut p_alog as *mut u64).cast(),
                                (&mut p_dt as *mut u64).cast(),
                                (&mut p_ssm as *mut u64).cast(),
                                (&mut p_out_p as *mut u64).cast(),
                                (&mut pb_arg as *mut i32).cast(),
                            ];
                            launch_pdl_if_supported(
                                pref_fn,
                                (32, 8, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_gdn,
                            )?;
                        }
                    } else {
                        bail!("mixed GDN prefill needs V27 or fused_linear_attn_prefill_sm120_d128");
                    }
                }
                true
            } else if let Some(MultiSlotLayer::Gdn {
                ssm_ptr_table,
                conv_ptr_table,
                conv_tickets,
            }) = ctx.multi_slot
            {
                // V13 16-slot GDN decode: row `c` advances slot `c`'s own `[8192, 3]` conv
                // and SSM state (pointer tables), all `C` slots in one launch.
                let Some(ms_fn) = k.gdn_decode_multi_slot_v13_sm120.as_ref() else {
                    bail!("multi-slot decode requires gdn_decode_multi_slot_v13_sm120");
                };
                if !has_gdn_norm {
                    bail!("multi-slot decode requires a GDN RMSNorm gate kernel");
                }
                let mut p_cw = la.conv1d_w.device_ptr();
                let mut p_ssm_tbl = ssm_ptr_table;
                let mut p_conv_tbl = conv_ptr_table;
                let mut p_tickets = conv_tickets;
                // SAFETY: Kernel arguments match `gdn_decode_multi_slot_v13_sm120` (11 args).
                unsafe {
                    let mut args_gdn: [*mut c_void; 11] = [
                        (&mut p_qkv as *mut u64).cast(),
                        (&mut p_cw as *mut u64).cast(),
                        (&mut p_a as *mut u64).cast(),
                        (&mut p_b as *mut u64).cast(),
                        (&mut p_alog as *mut u64).cast(),
                        (&mut p_dt as *mut u64).cast(),
                        (&mut p_ssm_tbl as *mut u64).cast(),
                        (&mut p_conv_tbl as *mut u64).cast(),
                        (&mut p_tickets as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        ms_fn,
                        (32, 8, b as u32),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args_gdn,
                    )?;
                }
                true
            } else if should_use_v27_gdn_tc(b, ctx.v27_gdn_tc && ctx.use_sm120, recording_verify) {
                // V27 chunk-16 TC GDN prefill, L2-sub-tiled in <= 2,048-token slices (Item 6A)
                // so `v27_ws_*` stays strictly inside GB10's 24 MiB L2 (`20.25 MiB`) even on
                // idle `4,096`-token chunks while dense/HC/QKV/MoE run once across all `b` tokens!
                let dv_tiles = if has_gdn_norm {
                    v27_gdn_recur_dv_tiles(ctx.sm_grid.sm_count as u32, b)
                } else {
                    1
                };
                let mut p_recur_nw = if dv_tiles > 1 { 0u64 } else { p_nw };
                let mut p_wq = s.v27_ws_q.device_ptr();
                let mut p_wk = s.v27_ws_k.device_ptr();
                let mut p_wg = s.v27_ws_g.device_ptr();
                let mut p_ws = s.v27_ws_solve.device_ptr();
                let mut p_wm = s.v27_ws_mqk.device_ptr();
                let (qkv_row_bytes, z_row_bytes, out_row_bytes) =
                    gdn_prefill_subtile_row_bytes(gdn_bf16_deep);
                let use_v28_recur =
                    should_use_v28_gdn(ctx.v28.gdn || ctx.v30.gdn_2warp, has_gdn_norm, b);
                for (sl_off, sl_b) in gdn_prefill_subtile_slices_with_cap(
                    b as usize,
                    resolve_gdn_l2_subtile_max_b(),
                ) {
                    let mut sl_b_arg = sl_b as i32;
                    let mut num_chunks = sl_b.div_ceil(V27_GDN_CHUNK) as i32;
                    let mut p_qkv_sl = p_qkv + (sl_off * qkv_row_bytes) as u64;
                    let mut p_a_sl = p_a + (sl_off * 32 * 4) as u64;
                    let mut p_b_sl = p_b + (sl_off * 32 * 4) as u64;
                    let mut p_z_sl = p_z + (sl_off * z_row_bytes) as u64;
                    let mut p_out_sl = p_out + (sl_off * out_row_bytes) as u64;
                    let max_chunks16 = v27_gdn_workspace_chunks16_with_cap(
                        s.max_b,
                        resolve_gdn_l2_subtile_max_b(),
                    );
                    if gdn_bf16_deep
                        && should_use_gdn_chunk32_v36(
                            ctx.use_sm120,
                            ctx.sm_grid.sm_count,
                            sl_b,
                            max_chunks16,
                            k.gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120.is_some()
                                && k.gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120.is_some(),
                        )
                    {
                        let prep32_fn = k
                            .gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120
                            .as_ref()
                            .expect("checked above");
                        let recur32_fn = k
                            .gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120
                            .as_ref()
                            .expect("checked above");
                        let mut num_chunks32 = sl_b.div_ceil(32) as i32;
                        // SAFETY: Arguments match `gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120` (12 args).
                        unsafe {
                            let mut args_prep = kernel_args![
                                p_qkv_sl, p_a_sl, p_b_sl, p_alog, p_dt, p_wq, p_wk, p_wg, p_ws,
                                p_wm, sl_b_arg, num_chunks32
                            ];
                            launch_pdl_if_supported(
                                prep32_fn,
                                gdn_prep_chunk32_grid(num_chunks32),
                                (128, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_prep,
                            )?;
                        }
                        let mut p_raw_nw = 0u64;
                        let r32_dims = gdn_recur_2warp_splitk_chunk32_dims();
                        // SAFETY: Arguments match `gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120` (12 args).
                        unsafe {
                            let mut args_rec = kernel_args![
                                p_wq, p_wk, p_wg, p_ws, p_wm, p_qkv_sl, p_z_sl, p_raw_nw, p_ssm,
                                p_out_sl, sl_b_arg, num_chunks32
                            ];
                            launch_pdl_if_supported(
                                recur32_fn,
                                r32_dims.0,
                                r32_dims.1,
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_rec,
                            )?;
                        }
                    } else if gdn_bf16_deep
                        && let (Some(prep_ws_fn), Some(recur_ws_fn)) = (
                            k.gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120.as_ref(),
                            k.gdn_recur_2warp_bf16ws_v34_sm120.as_ref(),
                        )
                    {
                        // SAFETY: Arguments match `gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120` (12 args).
                        unsafe {
                            let mut args_prep = kernel_args![
                                p_qkv_sl, p_a_sl, p_b_sl, p_alog, p_dt, p_wq, p_wk, p_wg, p_ws,
                                p_wm, sl_b_arg, num_chunks
                            ];
                            launch_pdl_if_supported(
                                prep_ws_fn,
                                gdn_prep_bf16ws_grid(num_chunks),
                                (128, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_prep,
                            )?;
                        }
                        let mut p_raw_nw = 0u64;
                        let ws_dims = gdn_recur_bf16ws_dims_for_sm(ctx.sm_grid.sm_count);
                        // SAFETY: Arguments match `gdn_recur_2warp_bf16ws_v34_sm120` (12 args).
                        unsafe {
                            let mut args_rec = kernel_args![
                                p_wq, p_wk, p_wg, p_ws, p_wm, p_qkv_sl, p_z_sl, p_raw_nw, p_ssm,
                                p_out_sl, sl_b_arg, num_chunks
                            ];
                            launch_pdl_if_supported(
                                recur_ws_fn,
                                ws_dims.0,
                                ws_dims.1,
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_rec,
                            )?;
                        }
                    } else if gdn_bf16_deep
                        && let Some(prep_bf16_fn) =
                            k.gdn_prefill_tc_chunk16_prep_bf16in_v34_sm120.as_ref()
                        && let Some((recur_bf16_fn, recur_dims)) = if ctx.v30.gdn_2warp {
                            k.gdn_recur_2warp_bf16io_v34_sm120
                                .as_ref()
                                .map(|f| (f, V30_GDN_RECUR_2WARP_DIMS))
                        } else {
                            k.gdn_prefill_tc_chunk16_recur_bf16io_v34_sm120
                                .as_ref()
                                .map(|f| (f, v28_gdn_recur_dims(ctx.sm_grid.sm_count)))
                        }
                    {
                        // SAFETY: Arguments match `gdn_prefill_tc_chunk16_prep_bf16in_v34_sm120` (12 args).
                        unsafe {
                            let mut args_prep = kernel_args![
                                p_qkv_sl, p_a_sl, p_b_sl, p_alog, p_dt, p_wq, p_wk, p_wg, p_ws,
                                p_wm, sl_b_arg, num_chunks
                            ];
                            launch_pdl_if_supported(
                                prep_bf16_fn,
                                (num_chunks as u32, 32, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_prep,
                            )?;
                        }
                        let mut p_raw_nw = 0u64;
                        // SAFETY: Arguments match `gdn_prefill_tc_chunk16_recur_bf16io_v34_sm120` /
                        // `gdn_recur_2warp_bf16io_v34_sm120` (12 args).
                        unsafe {
                            let mut args_rec = kernel_args![
                                p_wq, p_wk, p_wg, p_ws, p_wm, p_qkv_sl, p_z_sl, p_raw_nw, p_ssm,
                                p_out_sl, sl_b_arg, num_chunks
                            ];
                            launch_pdl_if_supported(
                                recur_bf16_fn,
                                recur_dims.0,
                                recur_dims.1,
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args_rec,
                            )?;
                        }
                    } else {
                        launch_v27(
                            k,
                            V27_GDN_PREP,
                            ((num_chunks as u32, 32, 1), (128, 1, 1)),
                            stream,
                            ctx.use_pdl,
                            &mut kernel_args![
                                p_qkv_sl, p_a_sl, p_b_sl, p_alog, p_dt, p_wq, p_wk, p_wg, p_ws,
                                p_wm, sl_b_arg, num_chunks
                            ],
                        )?;
                        if use_v28_recur {
                            let mut p_raw_nw = 0u64;
                            let args = &mut kernel_args![
                                p_wq, p_wk, p_wg, p_ws, p_wm, p_qkv_sl, p_z_sl, p_raw_nw, p_ssm,
                                p_out_sl, sl_b_arg, num_chunks
                            ];
                            if ctx.v30.gdn_2warp {
                                launch_v30(
                                    k,
                                    V30_GDN_RECUR_2WARP,
                                    V30_GDN_RECUR_2WARP_DIMS,
                                    stream,
                                    ctx.use_pdl,
                                    args,
                                )?;
                            } else {
                                launch_v28(
                                    k,
                                    V28_GDN_RECUR,
                                    v28_gdn_recur_dims(ctx.sm_grid.sm_count),
                                    stream,
                                    ctx.use_pdl,
                                    args,
                                )?;
                            }
                        } else {
                            launch_v27(
                                k,
                                V27_GDN_RECUR,
                                ((32, dv_tiles, 1), (256, 1, 1)),
                                stream,
                                ctx.use_pdl,
                                &mut kernel_args![
                                    p_wq, p_wk, p_wg, p_ws, p_wm, p_qkv_sl, p_z_sl, p_recur_nw,
                                    p_ssm, p_out_sl, sl_b_arg, num_chunks
                                ],
                            )?;
                            if dv_tiles == 1 {
                                v14_gdn_out_fp16 = Some(None);
                            }
                        }
                    }
                }
                true
            } else if should_use_v9_gdn_wy_prefill(
                ctx.use_sm120,
                b,
                recording_verify,
                k.gdn_prefill_wy_chunk64_prep_sm120.is_some()
                    && k.gdn_prefill_wy_chunk64_recur_out_sm120.is_some(),
            ) && has_gdn_norm
                && let (Some(wy_prep_fn), Some(wy_recur_fn)) = (
                    k.gdn_prefill_wy_chunk64_prep_sm120.as_ref(),
                    k.gdn_prefill_wy_chunk64_recur_out_sm120.as_ref(),
                ) {
                // V9 Chunkwise Parallel WY Gated DeltaNet Prefill (`B >= 8`, 64-token TC chunks).
                let mut num_chunks = (b as usize).div_ceil(64) as i32;
                let mut p_w = s.gdn_wy_w.device_ptr();
                let mut p_u = s.gdn_wy_u.device_ptr();
                let mut p_k = s.gdn_wy_k.device_ptr();
                let mut p_q = s.gdn_wy_q.device_ptr();
                let mut p_g = s.gdn_wy_g.device_ptr();
                // SAFETY: Kernel arguments match `gdn_prefill_wy_chunk64_prep_sm120` (12 args).
                unsafe {
                    let mut args_prep: [*mut c_void; 12] = [
                        (&mut p_qkv as *mut u64).cast(),
                        (&mut p_a as *mut u64).cast(),
                        (&mut p_b as *mut u64).cast(),
                        (&mut p_alog as *mut u64).cast(),
                        (&mut p_dt as *mut u64).cast(),
                        (&mut p_w as *mut u64).cast(),
                        (&mut p_u as *mut u64).cast(),
                        (&mut p_k as *mut u64).cast(),
                        (&mut p_q as *mut u64).cast(),
                        (&mut p_g as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut num_chunks as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        wy_prep_fn,
                        (num_chunks as u32, 32, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args_prep,
                    )?;
                }
                // SAFETY: Kernel arguments match `gdn_prefill_wy_chunk64_recur_out_sm120` (9 args).
                unsafe {
                    let mut args_rec: [*mut c_void; 9] = [
                        (&mut p_w as *mut u64).cast(),
                        (&mut p_u as *mut u64).cast(),
                        (&mut p_k as *mut u64).cast(),
                        (&mut p_q as *mut u64).cast(),
                        (&mut p_g as *mut u64).cast(),
                        (&mut p_ssm as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut num_chunks as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        wy_recur_fn,
                        (32, 4, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args_rec,
                    )?;
                }
                true
            } else if ctx.sm_grid.sm_count >= 120
                && (1..=8).contains(&b)
                && let Some(cluster_fn) =
                    k.fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a.as_ref()
            {
                // Batch 2 RTX 5090: 4-CTA Blackwell cluster DSMEM GDN verify + RMSNorm + SiLU
                // gate (64B full-sector coalesced loads, zero `__threadfence()`, zero `raw_out`
                // VRAM round-trip, emits `out_fp16` directly from SMEM).
                let (mut p_rkv, mut p_rgb) = if b >= 2
                    && let Some(c) = ckpt
                    && c.recording_verify
                {
                    (c.replay_kv_base, c.replay_gb_base)
                } else {
                    (0u64, 0u64)
                };
                let out_fp16 = can_use_gdn_rmsnorm_silu_gate_fp16(ctx.use_sm120, b, true)
                    .then(|| s.x_bf16_tmp.device_ptr());
                let mut p_zz = p_z;
                let mut p_norm_w = p_nw;
                let mut p_out_f32 = p_out;
                let mut p_out_fp16 = out_fp16.unwrap_or(0);
                let mut tree_flag = i32::from(ctx.tree_alt7 && b == 8);
                let mut args_c4: [*mut c_void; 15] = [
                    (&mut p_qkv as *mut u64).cast(),
                    (&mut p_a as *mut u64).cast(),
                    (&mut p_b as *mut u64).cast(),
                    (&mut p_alog as *mut u64).cast(),
                    (&mut p_dt as *mut u64).cast(),
                    (&mut p_ssm as *mut u64).cast(),
                    (&mut p_ssm_out as *mut u64).cast(),
                    (&mut p_rkv as *mut u64).cast(),
                    (&mut p_rgb as *mut u64).cast(),
                    (&mut p_zz as *mut u64).cast(),
                    (&mut p_norm_w as *mut u64).cast(),
                    (&mut p_out_f32 as *mut u64).cast(),
                    (&mut p_out_fp16 as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut tree_flag as *mut i32).cast(),
                ];
                // SAFETY: Matches `fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a` (15 args).
                unsafe {
                    launch_pdl_if_supported(
                        cluster_fn,
                        (32, 4, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args_c4,
                    )?;
                }
                v14_gdn_out_fp16 = Some(out_fp16);
                true
            } else if let Some(v14_fn) = if ctx.tree_alt7 && b == 8 {
                k.gdn_verify_pingpong_rmsnorm_gate_tree_v34_sm120.as_ref()
            } else {
                None
            }
            {
                // V14: V9 ping-pong recurrence + per-head RMSNorm + sigmoid(z) gate in ONE
                // launch (the 16th column block of each head normalizes it; `head_done`
                // counters self-reset, so graph replays start from zero).
                let (mut p_rkv, mut p_rgb) = if b >= 2
                    && let Some(c) = ckpt
                    && c.recording_verify
                {
                    (c.replay_kv_base, c.replay_gb_base)
                } else {
                    (0u64, 0u64)
                };
                let out_fp16 = can_use_gdn_rmsnorm_silu_gate_fp16(ctx.use_sm120, b, true)
                    .then(|| s.x_bf16_tmp.device_ptr());
                let mut p_raw = p_out;
                let mut p_zz = p_z;
                let mut p_norm_w = p_nw;
                let mut p_out_f32 = p_out;
                let mut p_out_fp16 = out_fp16.unwrap_or(0);
                let mut p_head_done = s.gdn_head_done.device_ptr();
                let (grid, block) = v14_gdn_verify_norm_gate_launch();
                // SAFETY: Kernel arguments match `fused_gdn_verify_pingpong_rmsnorm_gate_v14_sm120`
                // (16 args): (qkv, a_proj, b_proj, A_log, dt_bias, ssm_in, ssm_out, raw_out,
                // replay_kv_log?, replay_gb_log?, z, norm_w, out, out_fp16?, head_done, int B).
                // `raw_out` aliases `out` (allowed: each element is read then written by the
                // same thread).
                unsafe {
                    let mut args_gdn: [*mut c_void; V14_GDN_VERIFY_NORM_GATE_ARGS] = [
                        (&mut p_qkv as *mut u64).cast(),
                        (&mut p_a as *mut u64).cast(),
                        (&mut p_b as *mut u64).cast(),
                        (&mut p_alog as *mut u64).cast(),
                        (&mut p_dt as *mut u64).cast(),
                        (&mut p_ssm as *mut u64).cast(),
                        (&mut p_ssm_out as *mut u64).cast(),
                        (&mut p_raw as *mut u64).cast(),
                        (&mut p_rkv as *mut u64).cast(),
                        (&mut p_rgb as *mut u64).cast(),
                        (&mut p_zz as *mut u64).cast(),
                        (&mut p_norm_w as *mut u64).cast(),
                        (&mut p_out_f32 as *mut u64).cast(),
                        (&mut p_out_fp16 as *mut u64).cast(),
                        (&mut p_head_done as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        v14_fn,
                        grid,
                        block,
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args_gdn,
                    )?;
                }
                v14_gdn_out_fp16 = Some(out_fp16);
                true
            } else if (1..=MAX_DECODE_BATCH as i32).contains(&b)
                && has_gdn_norm
                && let Some(pp_fn) = k.fused_linear_attn_verify_pingpong_sm120_d128.as_ref()
            {
                // V9 Ping-Pong `S_A / S_B` GDN decode/verify (`B = 1..=8`, 512 blocks = 3.01 waves,
                // 0 checkpoint SSM writes! Logs compact `(k_norm, v, g, beta)` only when `B >= 2`
                // and `recording_verify == true`). For `B == 1`, `p_ssm == p_ssm_out` (in-place!).
                let (mut p_rkv, mut p_rgb) = if b >= 2
                    && let Some(c) = ckpt
                    && c.recording_verify
                {
                    (c.replay_kv_base, c.replay_gb_base)
                } else {
                    (0u64, 0u64)
                };
                // SAFETY: Kernel arguments match `fused_linear_attn_verify_pingpong_sm120_d128` (11 args).
                unsafe {
                    let mut args_gdn: [*mut c_void; 11] = [
                        (&mut p_qkv as *mut u64).cast(),
                        (&mut p_a as *mut u64).cast(),
                        (&mut p_b as *mut u64).cast(),
                        (&mut p_alog as *mut u64).cast(),
                        (&mut p_dt as *mut u64).cast(),
                        (&mut p_ssm as *mut u64).cast(),
                        (&mut p_ssm_out as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut p_rkv as *mut u64).cast(),
                        (&mut p_rgb as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        pp_fn,
                        (32, 16, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args_gdn,
                    )?;
                }
                true
            } else if b > 1
                && has_gdn_norm
                && let Some(pref_fn) = k.fused_linear_attn_prefill_sm120_d128.as_ref()
            {
                // State-resident 256-block uint4 multi-token GDN for prefill (`B > 8`).
                // SAFETY: Kernel arguments match `fused_linear_attn_prefill_sm120_d128` (8 args).
                unsafe {
                    let mut args_gdn: [*mut c_void; 8] = [
                        (&mut p_qkv as *mut u64).cast(),
                        (&mut p_a as *mut u64).cast(),
                        (&mut p_b as *mut u64).cast(),
                        (&mut p_alog as *mut u64).cast(),
                        (&mut p_dt as *mut u64).cast(),
                        (&mut p_ssm as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        pref_fn,
                        (32, 8, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args_gdn,
                    )?;
                }
                true
            } else {
                // Fallback for `qwen4_sm121.cubin` (GB10 Spark).
                // SAFETY: Kernel arguments match `fused_linear_attn_smem_d128`.
                unsafe {
                    let mut args: [*mut c_void; 10] = [
                        (&mut p_qkv as *mut u64).cast(),
                        (&mut p_z as *mut u64).cast(),
                        (&mut p_a as *mut u64).cast(),
                        (&mut p_b as *mut u64).cast(),
                        (&mut p_alog as *mut u64).cast(),
                        (&mut p_dt as *mut u64).cast(),
                        (&mut p_nw as *mut u64).cast(),
                        (&mut p_ssm as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    k.fused_linear_attn_smem_d128.launch(
                        (32, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
                false
            };

            if let Some(out_proj_x_fp16) = v14_gdn_out_fp16 {
                launch_dense_with_fp16x(
                    ctx,
                    &la.out_proj,
                    s.attn_out.device_ptr(),
                    out_proj_x_fp16,
                    s.block_out.device_ptr(),
                    b,
                )?;
            } else if is_raw_gdn_out {
                let mut ran_bf16z_quant_out = false;
                if gdn_z_is_bf16
                    && let (
                        Some(norm_q_fn),
                        Some(lt),
                        DenseWeight::Nvfp4 {
                            w: wbuf,
                            scales: w_sc,
                            scales_128x4: Some(w_swz),
                            tensor_scale,
                            n,
                            k: kdim,
                            ..
                        },
                    ) = (
                        if gdn_bf16_deep {
                            k.gdn_rmsnorm_silu_gate_bf16io_quant_v34_sm120.as_ref()
                        } else {
                            k.gdn_rmsnorm_silu_gate_bf16z_quant_v34_sm120.as_ref()
                        },
                        ctx.cublaslt_nvfp4,
                        &la.out_proj,
                    )
                    && *kdim == 4096
                    && *n % 16 == 0
                {
                    let b_gemm = cublaslt_nvfp4_bucket_m(b);
                    let k_blocks_padded = 256usize;
                    let m_scales_padded = (b_gemm as usize).div_ceil(128) * 128;
                    let use_small_n = ctx.k.nvfp4_w4a4_small_n_v36_sm120.is_some()
                        && should_use_small_n_w4a4_v36(
                            b,
                            *n,
                            *kdim,
                            ctx.sm_count,
                            ctx.unified_memory,
                        );
                    if b_gemm <= ctx.max_scratch_b
                        && (b_gemm as usize) * 2048 <= ctx.act_nvfp4_packed_bytes
                        && m_scales_padded * k_blocks_padded <= ctx.act_nvfp4_scales_bytes
                        && let Some((mut act_ts, combined_alpha)) =
                            nvfp4_prefill_act_tensor_scale(*tensor_scale)
                        && (use_small_n
                            || lt
                                .resolve_plan(
                                    (*n, b_gemm, *kdim),
                                    w_swz.device_ptr(),
                                    ctx.act_nvfp4_scales,
                                )
                                .is_some())
                    {
                        let mut p_raw = p_out;
                        let mut p_z_bf16 = p_z;
                        let mut p_norm_w = p_nw;
                        let mut p_packed = ctx.act_nvfp4_packed;
                        let mut p_swz = ctx.act_nvfp4_scales;
                        let mut m_pad = b_gemm;
                        // SAFETY: Arguments match `gdn_rmsnorm_silu_gate_bf16z_quant_v34_sm120` (8 args).
                        unsafe {
                            let mut args = kernel_args![
                                p_raw, p_z_bf16, p_norm_w, p_packed, p_swz, act_ts, b_arg, m_pad
                            ];
                            launch_pdl_if_supported(
                                norm_q_fn,
                                (32, m_scales_padded as u32, 1),
                                (32, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args,
                            )?;
                        }
                        if use_small_n
                            && let Some(small_n_fn) =
                                ctx.k.nvfp4_w4a4_small_n_v36_sm120.as_ref()
                        {
                            launch_small_n_w4a4_v36(
                                ctx,
                                small_n_fn,
                                (
                                    wbuf.device_ptr(),
                                    w_sc.device_ptr(),
                                    p_packed,
                                    p_swz,
                                    s.block_out.device_ptr(),
                                ),
                                combined_alpha,
                                (*n, *kdim, b),
                            )?;
                            ran_bf16z_quant_out = true;
                        } else if let Some(plan) = lt.resolve_plan(
                            (*n, b_gemm, *kdim),
                            w_swz.device_ptr(),
                            ctx.act_nvfp4_scales,
                        ) && lt.gemm_nvfp4_f32_with_plan(
                            Nvfp4GemmArgs {
                                w_packed: wbuf.device_ptr(),
                                w_scales_128x4: w_swz.device_ptr(),
                                x_packed: ctx.act_nvfp4_packed,
                                x_scales_128x4: ctx.act_nvfp4_scales,
                                y_f32: s.block_out.device_ptr(),
                                alpha: combined_alpha,
                            },
                            &plan,
                            stream,
                        )? {
                            ran_bf16z_quant_out = true;
                        }
                    }
                }
                if !ran_bf16z_quant_out {
                    let out_proj_x_fp16 = launch_gdn_norm_gate(p_out, p_z, p_nw, p_out, b_arg)?;
                    launch_dense_with_fp16x(
                        ctx,
                        &la.out_proj,
                        s.attn_out.device_ptr(),
                        out_proj_x_fp16,
                        s.block_out.device_ptr(),
                        b,
                    )?;
                }
            } else {
                launch_dense_with_fp16x(
                    ctx,
                    &la.out_proj,
                    s.attn_out.device_ptr(),
                    None,
                    s.block_out.device_ptr(),
                    b,
                )?;
            }
            mark_verify_stage(ctx, VerifyLayerStage::GdnCore)?;
            let exit = launch_attn_hc_boundary(ctx, layer, next_hc, s, b, hc_state)?;
            mark_verify_stage(ctx, VerifyLayerStage::Hc)?;
            dispatch_moe_block(ctx, layer, exit, s, b, hc_state)?;
            mark_verify_stage(ctx, VerifyLayerStage::MoeRouted)
        }
        AttnGpu::Full(fa) => {
            let x_bf16_ready = dispatch_full_layer_pre_attn(ctx, layer, s, b, hc_state)?;
            mark_verify_stage(ctx, VerifyLayerStage::AttnProj)?;
            let mut attn_out_fp16: Option<u64> = None;
            if let Some(MultiSlotLayer::AttnVerify(v)) = ctx.multi_slot {
                attn_out_fp16 = dispatch_paged_attn_verify_multi_slot(ctx, fa, s, v, b)?;
            } else if let Some(MultiSlotLayer::BatchedPrefillAttn {
                decode_c,
                k_pages,
                v_pages,
                k_scales,
                v_scales,
                page_tables,
                seq_lens,
                max_pages_per_seq,
                count,
                slices,
            }) = ctx.multi_slot
            {
                if decode_c > 0 {
                    let decode_paged = MultiSlotLayer::Attn {
                        k_pages,
                        k_scales,
                        v_pages,
                        v_scales,
                        page_tables,
                        seq_lens,
                        max_pages_per_seq,
                    };
                    let decode_ctx = DenseCtx { qsa: None, ..*ctx };
                    dispatch_paged_attn_core_multi_slot(&decode_ctx, fa, s, decode_paged, decode_c)?;
                }
                let (Some(fa_ks), Some(fa_vs)) = (fa.k_scales.as_ref(), fa.v_scales.as_ref()) else {
                    bail!("batched short prefill requires FP8 KV cache");
                };
                let kv_row = qwen4_core::NUM_KV_HEADS * qwen4_core::FULL_HEAD_DIM;
                let scale_row = qwen4_core::NUM_KV_HEADS * 4;
                for sl in &slices[..count] {
                    if sl.len == 0 {
                        continue;
                    }
                    dispatch_full_attn_core(
                        ctx,
                        fa,
                        s,
                        (
                            s.pos_t.device_ptr(),
                            s.pos_h.device_ptr(),
                            s.pos_w.device_ptr(),
                        ),
                        sl.row_offset,
                        sl.len as i32,
                        0,
                    )?;
                    let copies = kv_page_copy_plan(&sl.page_table[..sl.num_pages], sl.len);
                    for cp in &copies {
                        for (src_ptr, dst_ptr, row_bytes) in [
                            (fa.k_cache.device_ptr(), k_pages, kv_row),
                            (fa.v_cache.device_ptr(), v_pages, kv_row),
                            (fa_ks.device_ptr(), k_scales, scale_row),
                            (fa_vs.device_ptr(), v_scales, scale_row),
                        ] {
                            ctx.mem_ops.memcpy_dtod_async(
                                dst_ptr + (cp.dst_row * row_bytes) as u64,
                                src_ptr + (cp.src_row * row_bytes) as u64,
                                cp.rows * row_bytes,
                                ctx.stream,
                            )?;
                        }
                    }
                }
            } else if let Some(MultiSlotLayer::MixedAttn {
                decode_c,
                k_pages,
                k_scales,
                v_pages,
                v_scales,
                page_tables,
                seq_lens,
                max_pages_per_seq,
                v25_decode,
            }) = ctx.multi_slot
            {
                let decode_paged = MultiSlotLayer::Attn {
                    k_pages,
                    k_scales,
                    v_pages,
                    v_scales,
                    page_tables,
                    seq_lens,
                    max_pages_per_seq,
                };
                let decode_ctx = DenseCtx { qsa: None, ..*ctx };
                let mixed_bf16 = full_attn_bf16_nvfp4_ready(ctx, fa, b);
                dispatch_paged_attn_core_multi_slot_io(
                    &decode_ctx,
                    fa,
                    s,
                    decode_paged,
                    decode_c,
                    mixed_bf16.is_some(),
                    v25_decode,
                )?;
                if let Some((b_gemm, mut act_ts)) = mixed_bf16 {
                    // Quantize rows `0..decode_c` from FP32 `s.attn_out` into NVFP4 and zero-pad
                    // `decode_c..pad128(b_gemm)` BEFORE prefill rows `decode_c..b` write in place.
                    let Some(ref quant_pad_fn) =
                        ctx.k.quantize_f32_to_nvfp4_block16_swizzled_padded
                    else {
                        bail!("mixed BF16 full attn requires quantize_f32_to_nvfp4_block16_swizzled_padded");
                    };
                    let mut p_src = s.attn_out.device_ptr();
                    let mut p_dst_packed = ctx.act_nvfp4_packed;
                    let mut p_dst_swz = ctx.act_nvfp4_scales;
                    let mut c_arg = decode_c;
                    let mut m_pad_arg = b_gemm;
                    let mut k_arg = 4096i32;
                    let (q_grid, q_block) = quantize_f32_to_nvfp4_padded_launch_dims(
                        b,
                        b_gemm,
                        k_arg,
                    );
                    // SAFETY: Kernel arguments match `quantize_f32_to_nvfp4_block16_swizzled_padded` (7 args).
                    unsafe {
                        let mut q_args = kernel_args![
                            p_src, p_dst_packed, p_dst_swz, act_ts, c_arg, m_pad_arg, k_arg
                        ];
                        launch_pdl_if_supported(
                            quant_pad_fn,
                            q_grid,
                            q_block,
                            0,
                            ctx.stream,
                            ctx.use_pdl,
                            &mut q_args,
                        )?;
                    }
                }
                let p_rows = b - decode_c;
                if p_rows > 0 {
                    if let Some(ref qsa) = ctx.qsa {
                        dispatch_qsa_indexer(
                            ctx,
                            qsa,
                            s,
                            decode_c as usize,
                            p_rows,
                            start_pos,
                            x_bf16_ready,
                        )?;
                    }
                    dispatch_full_attn_core(
                        ctx,
                        fa,
                        s,
                        (
                            s.pos_t.device_ptr(),
                            s.pos_h.device_ptr(),
                            s.pos_w.device_ptr(),
                        ),
                        decode_c as usize,
                        p_rows,
                        start_pos,
                    )?;
                }
            } else if let Some(paged) = ctx.multi_slot {
                dispatch_paged_attn_core_multi_slot(ctx, fa, s, paged, b)?;
            } else {
                if let Some(ref qsa) = ctx.qsa {
                    dispatch_qsa_indexer(ctx, qsa, s, 0, b, start_pos, x_bf16_ready)?;
                }
                dispatch_full_attn_core(
                    ctx,
                    fa,
                    s,
                    (
                        s.pos_t.device_ptr(),
                        s.pos_h.device_ptr(),
                        s.pos_w.device_ptr(),
                    ),
                    0,
                    b,
                    start_pos,
                )?;
            }
            mark_verify_stage(ctx, VerifyLayerStage::AttnCore)?;
            dispatch_full_layer_post_attn(ctx, layer, next_hc, s, attn_out_fp16, b, hc_state)?;
            mark_verify_stage(ctx, VerifyLayerStage::MoeRouted)
        }
    }
}

/// V13 expert-major routed MoE for `B = 1..=16`: builds the unique-expert map, streams each
/// unique expert's gate/up and down weights once for every token routed to it, then reduces
/// the 8 per-slot partials plus the gated shared expert in fixed order (zero atomics).
pub(in crate::gpu_engine) fn launch_v13_expert_major_moe(
    ctx: &DenseCtx<'_>,
    b: i32,
    gate_up: [u64; 6],
    down: [u64; 3],
    routed: [u64; 4],
    shared_and_out: [u64; 3],
    em: ExpertMajorScratchPtrs,
) -> Result<()> {
    let k = ctx.k;
    let (Some(build), Some(gate_up_fn), Some(down_fn), Some(reduce_fn)) = (
        &k.moe_build_expert_groups_v13_sm120,
        &k.moe_nvfp4_gate_up_swiglu_expert_major_v13_sm120,
        &k.moe_nvfp4_down_reduce_expert_major_v13_sm120,
        &k.moe_reduce_8slots_shared_f32_v13_sm120,
    ) else {
        bail!("expert-major MoE selected without all four V13 kernels");
    };
    let [mut p_gu8, mut p_gsc, mut p_gts, mut p_uu8, mut p_usc, mut p_uts] = gate_up;
    let [mut p_du8, mut p_dsc, mut p_dts] = down;
    let [mut p_ids, mut p_w, mut p_x_fp16, mut p_mid] = routed;
    let [mut p_sho, mut p_shg, mut p_out] = shared_and_out;
    let ExpertMajorScratchPtrs {
        num_active: mut p_num,
        active_experts: mut p_act,
        group_offsets: mut p_off,
        group_entries: mut p_ent,
        slot_out: mut p_slot,
    } = em;
    let mut b_arg = b;
    let groups = (8 * b as u32).min(128);
    // V15/V33 expert-major kernels share the V13 ABI (12 / 10 args) with wider grids.
    // Prefer V33 SMEM-cached X_fp16 gate_up over V15 when present in the cubin.
    let v15 = if ctx.v13.v15_moe {
        k.moe_nvfp4_gate_up_swiglu_v33_sm120
            .as_ref()
            .or(k.moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120.as_ref())
            .zip(k.moe_nvfp4_down_reduce_expert_major_v15_sm120.as_ref())
    } else {
        None
    };
    let (gate_up_fn, gate_up_dims, down_fn, down_dims) = match v15 {
        Some((gu, dn)) => (gu, v15_moe_gate_up_launch(b), dn, v15_moe_down_launch(b)),
        None => (
            gate_up_fn,
            ((128, groups, 1), (128, 1, 1)),
            down_fn,
            ((512, groups, 1), (128, 1, 1)),
        ),
    };
    // V16/V32 BF16 slots share the 10 / 5 argument ABIs and write `[B, 8, 2048]` BF16 into the
    // f32-sized `slot_out` (half its capacity). Prefer V32 (64 rows/CTA, 16-lane uint4
    // L2::256B evict_first + SMEM-cached mid_in_bf) when present in the cubin.
    let (down_fn, down_dims, reduce_fn, reduce_dims) = match (
        k.moe_nvfp4_down_reduce_bf16slot_v32_sm120.as_ref(),
        k.moe_nvfp4_down_reduce_bf16slot_v16_sm120.as_ref(),
        k.moe_reduce_8slots_shared_bf16_v16_sm120.as_ref(),
    ) {
        (Some(dn32), _, Some(rd))
            if should_use_v16_moe_bf16_slot(v15.is_some(), ctx.v13.v16_moe_bf16_slot, true, true) =>
        {
            (dn32, super::v32_moe_down_bf16slot_launch(b), rd, v16_moe_reduce_bf16slot_launch(b))
        }
        (None, Some(dn), Some(rd))
            if should_use_v16_moe_bf16_slot(v15.is_some(), ctx.v13.v16_moe_bf16_slot, true, true) =>
        {
            (dn, v16_moe_down_bf16slot_launch(b), rd, v16_moe_reduce_bf16slot_launch(b))
        }
        _ => (down_fn, down_dims, reduce_fn, ((8, b as u32, 1), (256, 1, 1))),
    };
    // SAFETY: Each argument array matches the exact parameter list of its V13 kernel:
    // `moe_build_expert_groups_v13_sm120` (6), `..._gate_up_swiglu_expert_major_...` (12),
    // `..._down_reduce_expert_major_...` (10), `moe_reduce_8slots_shared_f32_v13_sm120` (5);
    // the V15 / V16 variants keep those counts (`V15_KERNEL_ABI`, `V16_KERNEL_ABI`).
    unsafe {
        let mut args: [*mut c_void; 6] = [
            (&mut p_ids as *mut u64).cast(),
            (&mut p_num as *mut u64).cast(),
            (&mut p_act as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
            (&mut p_ent as *mut u64).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(build, (1, 1, 1), (128, 1, 1), 0, ctx.stream, ctx.use_pdl, &mut args)?;

        let mut args: [*mut c_void; 12] = [
            (&mut p_gu8 as *mut u64).cast(),
            (&mut p_gsc as *mut u64).cast(),
            (&mut p_gts as *mut u64).cast(),
            (&mut p_uu8 as *mut u64).cast(),
            (&mut p_usc as *mut u64).cast(),
            (&mut p_uts as *mut u64).cast(),
            (&mut p_num as *mut u64).cast(),
            (&mut p_act as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
            (&mut p_ent as *mut u64).cast(),
            (&mut p_x_fp16 as *mut u64).cast(),
            (&mut p_mid as *mut u64).cast(),
        ];
        launch_pdl_if_supported(
            gate_up_fn,
            gate_up_dims.0,
            gate_up_dims.1,
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;

        let mut args: [*mut c_void; 10] = [
            (&mut p_du8 as *mut u64).cast(),
            (&mut p_dsc as *mut u64).cast(),
            (&mut p_dts as *mut u64).cast(),
            (&mut p_num as *mut u64).cast(),
            (&mut p_act as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
            (&mut p_ent as *mut u64).cast(),
            (&mut p_w as *mut u64).cast(),
            (&mut p_mid as *mut u64).cast(),
            (&mut p_slot as *mut u64).cast(),
        ];
        launch_pdl_if_supported(
            down_fn,
            down_dims.0,
            down_dims.1,
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;

        let mut args: [*mut c_void; 5] = [
            (&mut p_slot as *mut u64).cast(),
            (&mut p_sho as *mut u64).cast(),
            (&mut p_shg as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            reduce_fn,
            reduce_dims.0,
            reduce_dims.1,
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(())
}

/// Prefill / verify `shared_down` through the V28 NVFP4 x BF16 Tensor Core GEMM in one launch
/// for any `m >= 2`: BF16 keeps the FP32 exponent, so SwiGLU spikes beyond FP16 range are
/// neither clipped nor rescaled. Returns `false` when not eligible (then V13 runs).
pub(in crate::gpu_engine) fn launch_v28_shared_down_bf16_tc(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_ptr: u64,
    y_ptr: u64,
    m: i32,
) -> Result<bool> {
    let DenseWeight::Nvfp4 {
        w: w_u8,
        scales,
        tensor_scale,
        n,
        k,
        ..
    } = w
    else {
        return Ok(false);
    };
    if !should_use_v28_shared_down(ctx.v28.shared_down, m, *n, *k) {
        return Ok(false);
    }
    let mut p_w = w_u8.device_ptr();
    let mut p_sc = scales.device_ptr();
    let mut ts = *tensor_scale;
    let (mut p_x, mut p_y) = (x_ptr, y_ptr);
    let (mut m_arg, mut n_arg, mut k_arg) = (m, *n, *k);
    launch_v28(
        ctx.k,
        V28_SHARED_DOWN_BF16_TC,
        (((*n as u32).div_ceil(64), (m as u32).div_ceil(32), 1), (128, 1, 1)),
        ctx.stream,
        ctx.use_pdl,
        &mut kernel_args![p_w, p_sc, ts, p_x, p_y, m_arg, n_arg, k_arg],
    )?;
    Ok(true)
}

/// Item 2B: Shared-down NVFP4 x BF16 TC GEMM with fused `sigmoid(sh_gate_scalar)` epilogue
/// writing directly to `s.block_out` (skipping the 32 MiB/layer `s.sh_out` round trip).
pub(in crate::gpu_engine) fn launch_v34_shared_down_bf16_tc_gated(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_ptr: u64,
    sh_gate_scalar_ptr: u64,
    y_ptr: u64,
    m: i32,
    w4a4_tma_moe_active: bool,
) -> Result<bool> {
    let (
        DenseWeight::Nvfp4 {
            w: w_u8,
            scales,
            tensor_scale,
            n,
            k,
            ..
        },
        Some(gated_fn),
    ) = (w, ctx.k.shared_down_bf16_tc_gated_v34_sm120.as_ref())
    else {
        return Ok(false);
    };
    if !should_use_v34_shared_down_gated_direct(
        ctx.use_sm120,
        ctx.v28.shared_down,
        m,
        w4a4_tma_moe_active,
        *n,
        *k,
        true,
    ) {
        return Ok(false);
    }
    let mut p_w = w_u8.device_ptr();
    let mut p_sc = scales.device_ptr();
    let mut ts = *tensor_scale;
    let (mut p_x, mut p_gs, mut p_y) = (x_ptr, sh_gate_scalar_ptr, y_ptr);
    let (mut m_arg, mut n_arg, mut k_arg) = (m, *n, *k);
    if let Some(w4a4_sd) = ctx.k.shared_down_w4a4_gated_v36_sm120.as_ref()
        && !ctx.unified_memory
        && ctx.sm_grid.sm_count >= super::W4A4_WIDE_GPU_MIN_SMS
        && (9..=512).contains(&m)
        && (*n % 8) == 0
        && (*k % 128) == 0
    {
        let grid_y = if m <= 64 {
            1u32
        } else {
            (m as u32).div_ceil(16)
        };
        // SAFETY: Kernel arguments match `shared_down_w4a4_gated_v36_sm120` (9 args).
        unsafe {
            let mut args = kernel_args![p_w, p_sc, ts, p_x, p_gs, p_y, m_arg, n_arg, k_arg];
            launch_pdl_if_supported(
                w4a4_sd,
                ((*n as u32) / 8, grid_y, 1),
                (128, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args,
            )?;
        }
        return Ok(true);
    }
    let wide_n = m >= 256 && (*n % 128) == 0 && ctx.sm_grid.sm_count >= 120;
    let grid_x = if wide_n {
        (*n as u32) / 128
    } else {
        (*n as u32).div_ceil(64)
    };
    // SAFETY: Kernel arguments match `shared_down_bf16_tc_gated_v34_sm120` (9 args).
    unsafe {
        let mut args = kernel_args![p_w, p_sc, ts, p_x, p_gs, p_y, m_arg, n_arg, k_arg];
        launch_pdl_if_supported(
            gated_fn,
            (grid_x, (m as u32).div_ceil(32), 1),
            (128, 1, 1),
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )?;
    }
    Ok(true)
}

/// Prefill `shared_down` through the V13 per-token-scale NVFP4 GEMM, one launch per tile of
/// at most [`V13_SHARED_DOWN_MAX_TILE_ROWS`] rows (the kernel's row cap). Each token gets its
/// own activation scale, so SwiGLU spikes above FP16 range are never clipped (the reason
/// `shared_down` bypasses fixed-scale W4A4). Returns `false` when not eligible.
pub(in crate::gpu_engine) fn launch_v13_shared_down_prefill(
    ctx: &DenseCtx<'_>,
    w: &DenseWeight,
    x_ptr: u64,
    y_ptr: u64,
    m: i32,
) -> Result<bool> {
    let (
        DenseWeight::Nvfp4 {
            w: w_u8,
            scales,
            tensor_scale,
            n,
            k,
            ..
        },
        Some(gemm),
    ) = (w, &ctx.k.nvfp4_gemm_per_tok_scale_prefill_v13_sm120)
    else {
        return Ok(false);
    };
    if !should_use_v13_shared_down_prefill(ctx.use_sm120, m, *k, true) {
        return Ok(false);
    }
    for (row0, rows) in v13_shared_down_tile_rows(m) {
        let mut p_w = w_u8.device_ptr();
        let mut p_sc = scales.device_ptr();
        let mut ts = *tensor_scale;
        let mut p_x = x_ptr + (row0 as u64) * (*k as u64) * 4;
        let mut p_y = y_ptr + (row0 as u64) * (*n as u64) * 4;
        let (mut m_arg, mut n_arg, mut k_arg) = (rows, *n, *k);
        // SAFETY: Kernel arguments match `nvfp4_gemm_per_tok_scale_prefill_v13_sm120` (8 args).
        unsafe {
            let mut args: [*mut c_void; 8] = [
                (&mut p_w as *mut u64).cast(),
                (&mut p_sc as *mut u64).cast(),
                (&mut ts as *mut f32).cast(),
                (&mut p_x as *mut u64).cast(),
                (&mut p_y as *mut u64).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut n_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
            ];
            launch_pdl_if_supported(
                gemm,
                ((*n as u32).div_ceil(8), (rows as u32).div_ceil(16), 1),
                (128, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args,
            )?;
        }
    }
    Ok(true)
}

/// V29 shared-expert gate logit `sh_gate_scalar[b] = dot(bf16(x_in[b]), shared_gate_w)` in
/// one launch for `b >= 2` rows (replaces `f32_to_bf16_vec` + the cuBLAS `N = 1` GEMM).
/// Returns `false` when the path does not apply.
pub(in crate::gpu_engine) fn launch_v29_shared_gate(ctx: &DenseCtx<'_>, gate_w: &DenseWeight, s: &ScratchGpu, b: i32) -> Result<bool> {
    let DenseWeight::Bf16 { buf, n, k } = gate_w else {
        return Ok(false);
    };
    if !should_use_v29_shared_gate(ctx.v29.shared_gate, b, *n, *k) {
        return Ok(false);
    }
    let mut p_w = buf.device_ptr();
    let mut p_x = s.x_in.device_ptr();
    let mut p_y = s.sh_gate_scalar.device_ptr();
    let (mut b_arg, mut k_arg) = (b, *k);
    launch_v29(
        ctx.k,
        V29_SHARED_GATE_DOT,
        v29_shared_gate_dims(b),
        ctx.stream,
        ctx.use_pdl,
        &mut kernel_args![p_w, p_x, p_y, b_arg, k_arg],
    )?;
    Ok(true)
}

/// The V18 MoE prelude pair (`fused_router_and_shared_gate_up_tc_b8_v18_sm120` +
/// `fused_top8_and_shared_down_v18_sm120`) when both are loaded, `B` is in the V17/V18 TC
/// window and the weights are the shapes it is built for: BF16 `[256, 2048]` router, NVFP4
/// `[N_sh, 2048]` shared gate / up, NVFP4 `[2048, 512]` shared down, BF16 `[1, 2048]` gate.
pub(in crate::gpu_engine) fn v18_moe_prelude_pair<'a>(
    ctx: &DenseCtx<'a>,
    moe: &MoeGpu,
    b: i32,
) -> Option<(&'a CudaFunction, &'a CudaFunction)> {
    let pair = ctx.k.v18_router_shared_pair()?;
    let (
        DenseWeight::Bf16 { n: rn, k: rk, .. },
        DenseWeight::Nvfp4 { n: gn, k: gk, .. },
        DenseWeight::Nvfp4 { n: un, k: uk, .. },
        DenseWeight::Nvfp4 { n: dn, k: dk, .. },
        DenseWeight::Bf16 { n: wn, k: wk, .. },
    ) = (
        &moe.router_gate,
        &moe.shared_gate_proj,
        &moe.shared_up_proj,
        &moe.shared_down_proj,
        &moe.shared_gate_w,
    )
    else {
        return None;
    };
    let shapes_ok = *rn == NUM_EXPERTS as i32
        && *rk == HIDDEN_SIZE as i32
        && gn == un
        && *gk == HIDDEN_SIZE as i32
        && *uk == HIDDEN_SIZE as i32
        && *dn == HIDDEN_SIZE as i32
        && dk == gn
        && *wn == 1
        && *wk == HIDDEN_SIZE as i32;
    (shapes_ok
        && should_use_v18_router_shared_pair(
            ctx.v18_tc,
            ctx.use_sm120,
            b,
            ctx.v17_tc_min_b,
            *gn,
            *gk,
            true,
        ))
    .then_some(pair)
}

/// V18 MoE prelude Stage 1: `router_logits [B, 256]`, SwiGLU `sh_mid [B, N_sh]` and the
/// sigmoid shared gate `sh_gate_scalar [B]` (shapes checked by [`v18_moe_prelude_pair`]).
pub(in crate::gpu_engine) fn launch_v18_router_shared_gu(
    ctx: &DenseCtx<'_>,
    func: &CudaFunction,
    moe: &MoeGpu,
    s: &ScratchGpu,
    x_f32_and_fp16: (u64, u64),
    b: i32,
) -> Result<()> {
    let (
        DenseWeight::Bf16 { buf: rw_buf, .. },
        DenseWeight::Nvfp4 {
            w: wg,
            scales: sg,
            tensor_scale: tsg,
            n: gn,
            k: gk,
            ..
        },
        DenseWeight::Nvfp4 {
            w: wu,
            scales: su,
            tensor_scale: tsu,
            ..
        },
        DenseWeight::Bf16 { buf: gate_buf, .. },
    ) = (
        &moe.router_gate,
        &moe.shared_gate_proj,
        &moe.shared_up_proj,
        &moe.shared_gate_w,
    )
    else {
        bail!("V18 router + shared gate/up needs BF16 router / gate and NVFP4 gate / up");
    };
    let (mut p_x_f32, mut p_x_fp16) = x_f32_and_fp16;
    let mut p_rw = rw_buf.device_ptr();
    let mut pg = wg.device_ptr();
    let mut psg = sg.device_ptr();
    let mut tg = *tsg;
    let mut pu = wu.device_ptr();
    let mut psu = su.device_ptr();
    let mut tu = *tsu;
    let mut p_gw = gate_buf.device_ptr();
    let mut p_rl = s.router_logits.device_ptr();
    let mut p_sh_mid = s.sh_gate.device_ptr();
    let mut p_gate_scalar = s.sh_gate_scalar.device_ptr();
    let mut n_sh = *gn;
    let mut k_arg = *gk;
    let mut b_arg = b;
    let (grid, block) = v18_router_shared_gu_launch(n_sh as usize);
    let (launch_fn, launch_grid) = if ctx.sm_grid.sm_count >= 120
        && (k_arg & 255) == 0
        && let Some(c4_fn) = ctx
            .k
            .fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a
            .as_ref()
    {
        (c4_fn, (grid.0 * 4, 1, 1))
    } else {
        (func, grid)
    };
    // SAFETY: Kernel arguments match `fused_router_and_shared_gate_up_tc_b8_v18_sm120`
    // and its 4-CTA cluster RTX 5090 variant (16 args): (W_router_bf16, W_sh_gate_u8,
    // W_sh_gate_sc, sh_gate_ts, W_sh_up_u8, W_sh_up_sc, sh_up_ts, sh_gate_w, x_f32, x_fp16,
    // router_logits, sh_mid, sh_gate_scalar, N_sh, K, B).
    unsafe {
        let mut args: [*mut c_void; 16] = [
            (&mut p_rw as *mut u64).cast(),
            (&mut pg as *mut u64).cast(),
            (&mut psg as *mut u64).cast(),
            (&mut tg as *mut f32).cast(),
            (&mut pu as *mut u64).cast(),
            (&mut psu as *mut u64).cast(),
            (&mut tu as *mut f32).cast(),
            (&mut p_gw as *mut u64).cast(),
            (&mut p_x_f32 as *mut u64).cast(),
            (&mut p_x_fp16 as *mut u64).cast(),
            (&mut p_rl as *mut u64).cast(),
            (&mut p_sh_mid as *mut u64).cast(),
            (&mut p_gate_scalar as *mut u64).cast(),
            (&mut n_sh as *mut i32).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(
            launch_fn,
            launch_grid,
            block,
            0,
            ctx.stream,
            ctx.use_pdl,
            &mut args,
        )
    }
}

/// V18 MoE prelude Stage 2: `topk_ids` / `topk_weights` and the pre-gated shared expert
/// output into `shared_dst` (reads Stage 1's `sh_mid` and `sh_gate_scalar`).
pub(in crate::gpu_engine) fn launch_v18_top8_shared_down(
    ctx: &DenseCtx<'_>,
    func: &CudaFunction,
    moe: &MoeGpu,
    s: &ScratchGpu,
    shared_dst: u64,
    b: i32,
) -> Result<()> {
    let DenseWeight::Nvfp4 {
        w: down_w,
        scales: down_sc,
        tensor_scale: down_ts,
        ..
    } = &moe.shared_down_proj
    else {
        bail!("V18 top-8 + shared down needs an NVFP4 shared down");
    };
    let mut p_rl = s.router_logits.device_ptr();
    let mut p_ids = s.topk_ids.device_ptr();
    let mut p_w = s.topk_weights.device_ptr();
    let mut p_du8 = down_w.device_ptr();
    let mut p_dsc = down_sc.device_ptr();
    let mut dts = *down_ts;
    let mut p_gate_scalar = s.sh_gate_scalar.device_ptr();
    let mut p_mid = s.sh_gate.device_ptr();
    let mut p_sho = shared_dst;
    let mut b_arg = b;
    let (grid, block) = v18_top8_shared_down_launch(b as usize);
    // SAFETY: Kernel arguments match `fused_top8_and_shared_down_v18_sm120` (10 args):
    // (router_logits, topk_ids, topk_weights, down_u8, down_sc, down_ts, sh_gate_scalar,
    // sh_mid, shared_out, B).
    unsafe {
        let mut args: [*mut c_void; 10] = [
            (&mut p_rl as *mut u64).cast(),
            (&mut p_ids as *mut u64).cast(),
            (&mut p_w as *mut u64).cast(),
            (&mut p_du8 as *mut u64).cast(),
            (&mut p_dsc as *mut u64).cast(),
            (&mut dts as *mut f32).cast(),
            (&mut p_gate_scalar as *mut u64).cast(),
            (&mut p_mid as *mut u64).cast(),
            (&mut p_sho as *mut u64).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(func, grid, block, 0, ctx.stream, ctx.use_pdl, &mut args)
    }
}

/// `true` when the routed experts of this MoE block run the V15 expert-major gate/up + down
/// (the same selection `dispatch_moe_block` makes inside its `DirectL2Batched` arm).
pub(in crate::gpu_engine) fn v15_expert_major_active(ctx: &DenseCtx<'_>, moe_path: MoeDecodePath, b: i32) -> bool {
    let k = ctx.k;
    moe_path == MoeDecodePath::DirectL2Batched
        && ctx.v13.v15_moe
        && k.moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120.is_some()
        && k.moe_nvfp4_down_reduce_expert_major_v15_sm120.is_some()
        && select_v13_moe_path(
            ctx.use_sm120,
            b,
            k.moe_nvfp4_down_reduce_l2_staged_v13_sm120.is_some(),
            k.has_v13_expert_major() && ctx.v13.expert_major.is_some(),
            ctx.v13.expert_major_env,
        ) == V13MoePath::ExpertMajor
}

/// The zero-barrier MoE pair (a top-8 + groups + shared down kernel, then the V19 atomic
/// routed down) and the expert-major scratch the top-8 writes the groups into: the V20
/// parallel-router top-8 per [`should_use_v20_moe_fused_pair`], or the serial V19 top-8 only
/// when forced ([`select_moe_pair_top8`]) per [`should_use_v19_moe_fused_pair`].
pub(in crate::gpu_engine) fn v19_moe_fused_pair<'a>(
    ctx: &DenseCtx<'a>,
    b: i32,
    v18_router_pair_used: bool,
    v15_moe_active: bool,
) -> Option<((MoePairTop8, &'a CudaFunction), &'a CudaFunction, ExpertMajorScratchPtrs)> {
    let k = ctx.k;
    let down = k.moe_nvfp4_down_atomic_v19_sm120.as_ref()?;
    let em = ctx.v13.expert_major?;
    let multi_slot = ctx.multi_slot.is_some();
    let kind = select_moe_pair_top8(
        ctx.v20,
        k.fused_top8_groups_and_shared_down_v20_sm120.is_some(),
    )?;
    let top8 = k.fused_top8_groups_and_shared_down_v20_sm120.as_ref()?;
    let ok = should_use_v20_moe_fused_pair(
        true,
        ctx.v19_gate(),
        v18_router_pair_used,
        v15_moe_active,
        ctx.use_sm120,
        b,
        multi_slot,
    );
    ok.then_some(((kind, top8), down, em))
}

/// MoE pair Stage 2 through the selected V20 parallel router kernel.
pub(in crate::gpu_engine) fn launch_moe_pair_top8(
    ctx: &DenseCtx<'_>,
    (_kind, func): (MoePairTop8, &CudaFunction),
    moe: &MoeGpu,
    s: &ScratchGpu,
    em: ExpertMajorScratchPtrs,
    b: i32,
) -> Result<()> {
    launch_v20_top8_groups_shared_down(ctx, func, moe, s, em, b)
}

/// V20 MoE Stage 2: the V19 top-8 outputs, with `B` parallel router blocks whose last
/// arrival (counted in `router_done`, which it resets to 0) builds the expert-major groups.
pub(in crate::gpu_engine) fn launch_v20_top8_groups_shared_down(
    ctx: &DenseCtx<'_>,
    func: &CudaFunction,
    moe: &MoeGpu,
    s: &ScratchGpu,
    em: ExpertMajorScratchPtrs,
    b: i32,
) -> Result<()> {
    let DenseWeight::Nvfp4 {
        w: down_w,
        scales: down_sc,
        tensor_scale: down_ts,
        ..
    } = &moe.shared_down_proj
    else {
        bail!("V20 top-8 + groups + shared down needs an NVFP4 shared down");
    };
    let mut p_rl = s.router_logits.device_ptr();
    let mut p_ids = s.topk_ids.device_ptr();
    let mut p_w = s.topk_weights.device_ptr();
    let mut p_num = em.num_active;
    let mut p_act = em.active_experts;
    let mut p_off = em.group_offsets;
    let mut p_ent = em.group_entries;
    let mut p_du8 = down_w.device_ptr();
    let mut p_dsc = down_sc.device_ptr();
    let mut dts = *down_ts;
    let mut p_gate_scalar = s.sh_gate_scalar.device_ptr();
    let mut p_mid = s.sh_gate.device_ptr();
    let mut p_out = s.block_out.device_ptr();
    let mut p_done = ctx.router_done;
    let mut b_arg = b;
    let (grid, block) = v20_top8_groups_shared_down_launch(b as usize);
    // SAFETY: Kernel arguments match `fused_top8_groups_and_shared_down_v20_sm120` (15 args):
    // (router_logits, topk_ids, topk_weights, num_active_out, active_experts, group_offsets,
    // group_entries, down_u8, down_sc, down_ts, sh_gate_scalar, sh_mid, block_out,
    // router_done, B). `router_done` is one zeroed u32 the kernel leaves at 0.
    unsafe {
        let mut args: [*mut c_void; 15] = [
            (&mut p_rl as *mut u64).cast(),
            (&mut p_ids as *mut u64).cast(),
            (&mut p_w as *mut u64).cast(),
            (&mut p_num as *mut u64).cast(),
            (&mut p_act as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
            (&mut p_ent as *mut u64).cast(),
            (&mut p_du8 as *mut u64).cast(),
            (&mut p_dsc as *mut u64).cast(),
            (&mut dts as *mut f32).cast(),
            (&mut p_gate_scalar as *mut u64).cast(),
            (&mut p_mid as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_done as *mut u64).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        launch_pdl_if_supported(func, grid, block, 0, ctx.stream, ctx.use_pdl, &mut args)
    }
}

/// `moe_nvfp4_down_atomic_v19_sm120`: every routed expert's weighted down projection
/// accumulated straight into `block_out` (which already holds the shared expert), replacing
/// the V16 down into slots + `moe_reduce_8slots_shared_bf16_v16_sm120`.
pub(in crate::gpu_engine) fn launch_v19_moe_down_atomic(
    ctx: &DenseCtx<'_>,
    func: &CudaFunction,
    down: [u64; 3],
    weights_and_mid: (u64, u64),
    em: ExpertMajorScratchPtrs,
    out: u64,
    b: i32,
) -> Result<()> {
    let [mut p_du8, mut p_dsc, mut p_dts] = down;
    let (mut p_w, mut p_mid) = weights_and_mid;
    let mut p_num = em.num_active;
    let mut p_act = em.active_experts;
    let mut p_off = em.group_offsets;
    let mut p_ent = em.group_entries;
    let mut p_out = out;
    let (v19_grid, block) = v19_moe_down_atomic_launch(b as usize);
    let (target_fn, grid) = if let Some(v32_fn) = ctx.k.moe_nvfp4_down_atomic_v32_sm120.as_ref() {
        (v32_fn, (32, v19_grid.1, 1))
    } else {
        (func, v19_grid)
    };
    // SAFETY: Kernel arguments match `moe_nvfp4_down_atomic_{v19,v32}_sm120` (10 args):
    // (down_u8, down_sc, down_ts, num_active, active_experts, group_offsets, group_entries,
    // topk_weights, mid_in_bf, block_out).
    unsafe {
        let mut args: [*mut c_void; 10] = [
            (&mut p_du8 as *mut u64).cast(),
            (&mut p_dsc as *mut u64).cast(),
            (&mut p_dts as *mut u64).cast(),
            (&mut p_num as *mut u64).cast(),
            (&mut p_act as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
            (&mut p_ent as *mut u64).cast(),
            (&mut p_w as *mut u64).cast(),
            (&mut p_mid as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
        ];
        launch_pdl_if_supported(target_fn, grid, block, 0, ctx.stream, ctx.use_pdl, &mut args)
    }
}

/// V19 routed experts: the V15 expert-major gate/up + SwiGLU (groups already written by the
/// V19 Stage 2), then the atomic down into `block_out`. No group build, no slot reduce.
/// Launches the live V33 / V15 expert-major MoE `gate_up + SwiGLU` kernel (shared by both
/// `launch_v19_expert_major_moe` and `/debug/profile` so component timings match live decode).
pub(in crate::gpu_engine) fn launch_v19_moe_gate_up_profile_parity(
    ctx: &DenseCtx<'_>,
    b: i32,
    gate_up: [u64; 6],
    x_fp16_and_mid: (u64, u64),
    em: ExpertMajorScratchPtrs,
) -> Result<()> {
    let Some(gate_up_fn) = ctx
        .k
        .moe_nvfp4_gate_up_swiglu_v33_sm120
        .as_ref()
        .or(ctx.k.moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120.as_ref())
    else {
        bail!("V19 MoE selected without `{V15_MOE_GATE_UP_EXPERT_MAJOR}`");
    };
    let [mut p_gu8, mut p_gsc, mut p_gts, mut p_uu8, mut p_usc, mut p_uts] = gate_up;
    let (mut p_x_fp16, mut p_mid) = x_fp16_and_mid;
    let mut p_num = em.num_active;
    let mut p_act = em.active_experts;
    let mut p_off = em.group_offsets;
    let mut p_ent = em.group_entries;
    let (grid, block) = v15_moe_gate_up_launch(b);
    // SAFETY: Kernel arguments match `moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120`
    // (12 args, the V13 expert-major ABI).
    unsafe {
        let mut args: [*mut c_void; 12] = [
            (&mut p_gu8 as *mut u64).cast(),
            (&mut p_gsc as *mut u64).cast(),
            (&mut p_gts as *mut u64).cast(),
            (&mut p_uu8 as *mut u64).cast(),
            (&mut p_usc as *mut u64).cast(),
            (&mut p_uts as *mut u64).cast(),
            (&mut p_num as *mut u64).cast(),
            (&mut p_act as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
            (&mut p_ent as *mut u64).cast(),
            (&mut p_x_fp16 as *mut u64).cast(),
            (&mut p_mid as *mut u64).cast(),
        ];
        launch_pdl_if_supported(gate_up_fn, grid, block, 0, ctx.stream, ctx.use_pdl, &mut args)
    }
}

pub(in crate::gpu_engine) fn launch_v19_expert_major_moe(
    ctx: &DenseCtx<'_>,
    down_atomic: &CudaFunction,
    b: i32,
    (gate_up, down): ([u64; 6], [u64; 3]),
    routed: (u64, u64, u64),
    em: ExpertMajorScratchPtrs,
    out: u64,
) -> Result<()> {
    let (p_w, p_x_fp16, p_mid) = routed;
    launch_v19_moe_gate_up_profile_parity(ctx, b, gate_up, (p_x_fp16, p_mid), em)?;
    launch_v19_moe_down_atomic(ctx, down_atomic, down, (p_w, p_mid), em, out, b)
}

/// V26 W4A4 NVFP4 grouped MoE prefill for one `b`-row chunk (`b >= QWEN4_W4A4_PREFILL_MIN_B`,
/// router already wrote `topk_ids` / `topk_weights`, shared expert in `sh_out` /
/// `sh_gate_scalar`): quantize `x_in` (K = 2048) -> group experts -> device tile plan ->
/// W4A4 gate / up + SwiGLU into BF16 `moe_mid [B * 8, 512]` -> quantize it (K = 512) -> W4A4
/// down into `moe_slot_out_bf` -> the deterministic 8-slot + shared reduce into `block_out`.
/// V28 W4A16 grouped routed MoE for `b > 8` rows (verify `C = 4..32` and prefill chunks below
/// the W4A4 threshold) on 16-row expert tiles: `x_in` F32 -> FP16, expert grouping, the
/// device-side 16-row tile plan, gate_up + SwiGLU (FP16 TC -> BF16 `moe_mid`), down (BF16 TC
/// -> BF16 `moe_slot_out_bf`) and the fixed-order 8-slot + shared reduce into `block_out`.
pub(in crate::gpu_engine) fn dispatch_moe_w4a16_v28_prefill(ctx: &DenseCtx<'_>, moe: &MoeGpu, s: &ScratchGpu, b: i32) -> Result<()> {
    let k = ctx.k;
    let (Some(group_fn), Some(reduce_fn)) =
        (k.moe_group_experts_sm120.as_ref(), k.moe_reduce_8slots_shared_sm120.as_ref())
    else {
        bail!("V28 MoE needs `moe_group_experts_sm120` and `moe_reduce_8slots_shared_sm120`");
    };
    // `should_use_v28_w4a16_moe` already checked this bound against `s.v28_max_tiles`.
    let max_tiles = v28_moe_max_tiles(b as usize);
    if !launch_f32_to_fp16(ctx, s.x_in.device_ptr(), s.x_bf16_tmp.device_ptr(), b * HIDDEN_SIZE as i32)? {
        bail!("V28 MoE needs `f32_to_fp16_vec`");
    }
    let mut p_ids = s.topk_ids.device_ptr();
    let mut p_cnt = s.expert_counts.device_ptr();
    let mut p_off = s.expert_offsets.device_ptr();
    let mut p_srt = s.sorted_tok_slot.device_ptr();
    let mut p_act = s.active_experts.device_ptr();
    let mut b_arg = b;
    // SAFETY: Kernel arguments match `moe_group_experts_sm120` (6 args): `[B, 8]` top-k ids
    // into `[256]` counts / `[257]` offsets and `[B * 8]` sorted token-slots.
    unsafe {
        let mut args: [*mut c_void; 6] = kernel_args![p_ids, p_cnt, p_off, p_srt, p_act, b_arg];
        launch_pdl_if_supported(group_fn, (1, 1, 1), (256, 1, 1), 0, ctx.stream, ctx.use_pdl, &mut args)?;
    }
    let mut p_gu8 = moe.gate_u8.device_ptr();
    let mut p_gsc = moe.gate_sc.device_ptr();
    let mut p_gts = moe.gate_ts.device_ptr();
    let mut p_uu8 = moe.up_u8.device_ptr();
    let mut p_usc = moe.up_sc.device_ptr();
    let mut p_uts = moe.up_ts.device_ptr();
    let mut p_x_fp16 = s.x_bf16_tmp.device_ptr();
    let mut p_mid = s.moe_mid.device_ptr();
    let mut p_du8 = moe.down_u8.device_ptr();
    let mut p_dsc = moe.down_sc.device_ptr();
    let mut p_dts = moe.down_ts.device_ptr();
    let mut p_w = s.topk_weights.device_ptr();
    let mut p_slot_bf = s.moe_slot_out_bf.device_ptr();
    if ctx.v31_moe_w4a16 && k.has_v31_moe_w4a16() {
        launch_v31(
            k,
            V31_MOE_GATE_UP_W4A16,
            ((8, 256, 1), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_gu8, p_gsc, p_gts, p_uu8, p_usc, p_uts, p_cnt, p_off, p_srt, p_x_fp16, p_mid
            ],
        )?;
        launch_v31(
            k,
            V31_MOE_DOWN_W4A16,
            ((32, 256, 1), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_du8, p_dsc, p_dts, p_cnt, p_off, p_srt, p_w, p_mid, p_slot_bf
            ],
        )?;
    } else {
        let mut p_te = s.v28_tile_expert.device_ptr();
        let mut p_tst = s.v28_tile_start.device_ptr();
        let mut p_tl = s.v28_tile_len.device_ptr();
        let mut p_nt = s.v28_num_tiles.device_ptr();
        launch_v28(
            k,
            V28_MOE_PLAN_TILES_M16,
            ((1, 1, 1), (256, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![p_cnt, p_off, p_te, p_tst, p_tl, p_nt],
        )?;
        launch_v28(
            k,
            V28_MOE_GATE_UP_W4A16,
            ((8, max_tiles as u32, 1), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_gu8, p_gsc, p_gts, p_uu8, p_usc, p_uts, p_te, p_tst, p_tl, p_nt, p_srt,
                p_x_fp16, p_mid
            ],
        )?;
        launch_v28(
            k,
            V28_MOE_DOWN_W4A16,
            ((32, max_tiles as u32, 1), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_du8, p_dsc, p_dts, p_te, p_tst, p_tl, p_nt, p_srt, p_w, p_mid, p_slot_bf
            ],
        )?;
    }
    let mut p_sho = s.sh_out.device_ptr();
    let mut p_shg = s.sh_gate_scalar.device_ptr();
    let mut p_out = s.block_out.device_ptr();
    // SAFETY: Kernel arguments match `moe_reduce_8slots_shared_sm120` (5 args): `[B * 8,
    // 2048]` BF16 slot outputs + shared expert into `[B, 2048]` F32 `block_out`.
    unsafe {
        let mut args: [*mut c_void; 5] = kernel_args![p_slot_bf, p_sho, p_shg, p_out, b_arg];
        launch_pdl_if_supported(reduce_fn, (32, b as u32, 1), (64, 1, 1), 0, ctx.stream, ctx.use_pdl, &mut args)?;
    }
    Ok(())
}

pub(in crate::gpu_engine) fn dispatch_moe_w4a4_prefill(
    ctx: &DenseCtx<'_>,
    moe: &MoeGpu,
    s: &ScratchGpu,
    b: i32,
    hc_routed_nvfp4_ready: bool,
    block_out_pre_seeded: bool,
) -> Result<()> {
    let k = ctx.k;
    let (Some(group_fn), Some(reduce_fn)) =
        (k.moe_group_experts_sm120.as_ref(), k.moe_reduce_8slots_shared_sm120.as_ref())
    else {
        bail!("W4A4 MoE prefill needs `moe_group_experts_sm120` and `moe_reduce_8slots_shared_sm120`");
    };
    let rows = b as usize;
    // V34: persistent 48..96-CTA 1D TMA M64 grouped MoE (3 CTAs/SM) fusing group+plan,
    // gate_up+SwiGLU+HW-quant+shared-seed, and down+weighted-reduce into block_out.
    let m64 = should_use_v31_moe_m64(ctx.v31_moe_m64, b, k.has_v31_moe_m64());
    if m64 && k.has_v34_tma_moe() {
        let mut p_xpk = if hc_routed_nvfp4_ready {
            ctx.act_nvfp4_packed
        } else {
            launch_v26_quantize_rows(
                ctx,
                (s.x_in.device_ptr(), 0),
                (s.v26_x_packed.device_ptr(), s.v26_x_scales.device_ptr(), s.v26_x_gs.device_ptr()),
                rows,
                HIDDEN_SIZE,
            )?;
            s.v26_x_packed.device_ptr()
        };
        let mut p_ids = s.topk_ids.device_ptr();
        let mut p_cnt = s.expert_counts.device_ptr();
        let mut p_off = s.expert_offsets.device_ptr();
        let mut p_srt = s.sorted_tok_slot.device_ptr();
        let mut p_act = s.active_experts.device_ptr();
        let mut p_tiles = s.v26_tile_offsets.device_ptr();
        let mut b_arg = b;
        launch_v34(
            k,
            V34_MOE_GROUP_AND_PLAN,
            ((1, 1, 1), (256, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![p_ids, p_cnt, p_off, p_srt, p_act, p_tiles, b_arg],
        )?;
        let gate_up_ctas = v34_tma_moe_gate_up_grid(ctx.sm_grid.sm_count, b);
        let down_ctas = v34_tma_moe_grid(ctx.sm_grid.sm_count, b);
        let mut p_gu8 = moe.gate_u8.device_ptr();
        let mut p_gsc = moe.gate_sc.device_ptr();
        let mut p_gts = moe.gate_ts.device_ptr();
        let mut p_uu8 = moe.up_u8.device_ptr();
        let mut p_usc = moe.up_sc.device_ptr();
        let mut p_uts = moe.up_ts.device_ptr();
        let mut p_xsc = s.v26_x_scales.device_ptr();
        let mut p_xgs = s.v26_x_gs.device_ptr();
        let mut p_mpk = s.v26_mid_packed.device_ptr();
        let mut p_msc = s.v26_mid_scales.device_ptr();
        let mut p_mgs = s.v26_mid_gs.device_ptr();
        let (mut p_sho, mut p_shg) = v34_tma_moe_seed_ptrs(
            block_out_pre_seeded,
            s.sh_out.device_ptr(),
            s.sh_gate_scalar.device_ptr(),
        );
        let mut p_out = s.block_out.device_ptr();
        launch_v34(
            k,
            V34_MOE_TMA_GATE_UP_QUANT,
            ((gate_up_ctas, 1, 1), (256, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_gu8, p_gsc, p_gts, p_uu8, p_usc, p_uts, p_cnt, p_off, p_tiles, p_srt, p_xpk,
                p_xsc, p_xgs, p_mpk, p_msc, p_mgs, p_sho, p_shg, p_out, b_arg
            ],
        )?;
        let mut p_du8 = moe.down_u8.device_ptr();
        let mut p_dsc = moe.down_sc.device_ptr();
        let mut p_dts = moe.down_ts.device_ptr();
        let mut p_w = s.topk_weights.device_ptr();
        let wide_l2_down_fn = if ctx.sm_grid.sm_count >= 120 {
            if super::wide_l2_moe_down_use_1strip(b, ctx.l2_cache_bytes) {
                k.moe_w4a4_tma_down_reduce_rtx5090_sm120a.as_ref()
            } else {
                k.moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a
                    .as_ref()
                    .or(k.moe_w4a4_tma_down_reduce_rtx5090_sm120a.as_ref())
            }
        } else {
            None
        };
        if let Some(down_5090_fn) = wide_l2_down_fn {
            // SAFETY: Arguments match `moe_w4a4_tma_down_reduce_{,2strip_}rtx5090_sm120a` (12 args).
            unsafe {
                let mut args = kernel_args![
                    p_du8, p_dsc, p_dts, p_cnt, p_off, p_tiles, p_srt, p_w, p_mpk, p_msc,
                    p_mgs, p_out
                ];
                launch_pdl_if_supported(
                    down_5090_fn,
                    (down_ctas, 1, 1),
                    (256, 1, 1),
                    0,
                    ctx.stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
        } else {
            launch_v34(
                k,
                V34_MOE_TMA_DOWN_REDUCE,
                ((down_ctas, 1, 1), (256, 1, 1)),
                ctx.stream,
                ctx.use_pdl,
                &mut kernel_args![
                    p_du8, p_dsc, p_dts, p_cnt, p_off, p_tiles, p_srt, p_w, p_mpk, p_msc,
                    p_mgs, p_out
                ],
            )?;
        }
        return Ok(());
    }
    // V15 Batch 5C: 3-launch M16 fused MoE for concurrent B = 9..511 (kills 160 launches/step
    // and 32 MiB moe_slot_out_bf/moe_mid round trips; CUDA Graph compatible).
    if !m64
        && should_use_v34_moe_m16(ctx.v30.moe_m16, b, k.has_v34_moe_m16())
        && let (Some(plan_fn), Some(gu_fn), Some(dn_fn)) = (
            k.moe_w4a4_group_and_plan_m16_v34_sm120.as_ref(),
            k.moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120.as_ref(),
            k.moe_w4a4_tma_down_reduce_m16_v34_sm120.as_ref(),
        )
    {
        let mut p_xpk = if hc_routed_nvfp4_ready {
            ctx.act_nvfp4_packed
        } else {
            launch_v26_quantize_rows(
                ctx,
                (s.x_in.device_ptr(), 0),
                (s.v26_x_packed.device_ptr(), s.v26_x_scales.device_ptr(), s.v26_x_gs.device_ptr()),
                rows,
                HIDDEN_SIZE,
            )?;
            s.v26_x_packed.device_ptr()
        };
        let mut p_ids = s.topk_ids.device_ptr();
        let mut p_cnt = s.expert_counts.device_ptr();
        let mut p_off = s.expert_offsets.device_ptr();
        let mut p_srt = s.sorted_tok_slot.device_ptr();
        let mut p_act = s.active_experts.device_ptr();
        let mut p_tiles = s.v26_tile_offsets.device_ptr();
        let mut b_arg = b;
        // SAFETY: Arguments match `moe_w4a4_group_and_plan_m16_v34_sm120` (7 args).
        unsafe {
            let mut args = kernel_args![p_ids, p_cnt, p_off, p_srt, p_act, p_tiles, b_arg];
            launch_pdl_if_supported(
                plan_fn,
                (1, 1, 1),
                (256, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args,
            )?;
        }
        let m16_ctas = v34_moe_m16_grid(ctx.sm_grid.sm_count, b);
        let mut p_gu8 = moe.gate_u8.device_ptr();
        let mut p_gsc = moe.gate_sc.device_ptr();
        let mut p_gts = moe.gate_ts.device_ptr();
        let mut p_uu8 = moe.up_u8.device_ptr();
        let mut p_usc = moe.up_sc.device_ptr();
        let mut p_uts = moe.up_ts.device_ptr();
        let mut p_xsc = s.v26_x_scales.device_ptr();
        let mut p_xgs = s.v26_x_gs.device_ptr();
        let mut p_mpk = s.v26_mid_packed.device_ptr();
        let mut p_msc = s.v26_mid_scales.device_ptr();
        let mut p_mgs = s.v26_mid_gs.device_ptr();
        let (mut p_sho, mut p_shg) = v34_tma_moe_seed_ptrs(
            block_out_pre_seeded,
            s.sh_out.device_ptr(),
            s.sh_gate_scalar.device_ptr(),
        );
        let mut p_out = s.block_out.device_ptr();
        // SAFETY: Arguments match `moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120` (20 args).
        unsafe {
            let mut args = kernel_args![
                p_gu8, p_gsc, p_gts, p_uu8, p_usc, p_uts, p_cnt, p_off, p_tiles, p_srt, p_xpk,
                p_xsc, p_xgs, p_mpk, p_msc, p_mgs, p_sho, p_shg, p_out, b_arg
            ];
            launch_pdl_if_supported(
                gu_fn,
                (m16_ctas, 1, 1),
                (128, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args,
            )?;
        }
        let mut p_du8 = moe.down_u8.device_ptr();
        let mut p_dsc = moe.down_sc.device_ptr();
        let mut p_dts = moe.down_ts.device_ptr();
        let mut p_w = s.topk_weights.device_ptr();
        // SAFETY: Arguments match `moe_w4a4_tma_down_reduce_m16_v34_sm120` (12 args).
        unsafe {
            let mut args = kernel_args![
                p_du8, p_dsc, p_dts, p_cnt, p_off, p_tiles, p_srt, p_w, p_mpk, p_msc, p_mgs,
                p_out
            ];
            launch_pdl_if_supported(
                dn_fn,
                (m16_ctas, 1, 1),
                (128, 1, 1),
                0,
                ctx.stream,
                ctx.use_pdl,
                &mut args,
            )?;
        }
        return Ok(());
    }
    // V31: 64-row tiles (256 threads = 8 warps) halve routed-expert weight streaming traffic on
    // large prefill chunks (`B >= 512`). Otherwise V30 16-row tiles or V26 32-row tiles.
    let m16 = !m64 && should_use_v30_moe_m16(ctx.v30.moe_m16, b, s.v28_max_tiles);
    let tiles_y = if m64 {
        rows * 8 / 64 + 256
    } else if m16 {
        v28_moe_max_tiles(rows)
    } else {
        rows * 8 / 32 + 256
    } as u32;
    launch_v26_quantize_rows(
        ctx,
        (s.x_in.device_ptr(), 0),
        (s.v26_x_packed.device_ptr(), s.v26_x_scales.device_ptr(), s.v26_x_gs.device_ptr()),
        rows,
        HIDDEN_SIZE,
    )?;
    let mut p_ids = s.topk_ids.device_ptr();
    let mut p_cnt = s.expert_counts.device_ptr();
    let mut p_off = s.expert_offsets.device_ptr();
    let mut p_srt = s.sorted_tok_slot.device_ptr();
    let mut p_act = s.active_experts.device_ptr();
    let mut b_arg = b;
    // SAFETY: Kernel arguments match `moe_group_experts_sm120` (6 args): `[B, 8]` top-k ids
    // into `[256]` counts / offsets and `[B * 8]` sorted token-slots.
    unsafe {
        let mut args: [*mut c_void; 6] = kernel_args![p_ids, p_cnt, p_off, p_srt, p_act, b_arg];
        launch_pdl_if_supported(group_fn, (1, 1, 1), (256, 1, 1), 0, ctx.stream, ctx.use_pdl, &mut args)?;
    }
    let mut p_tiles = s.v26_tile_offsets.device_ptr();
    let mut p_te = s.v28_tile_expert.device_ptr();
    let mut p_tst = s.v28_tile_start.device_ptr();
    let mut p_tl = s.v28_tile_len.device_ptr();
    let mut p_nt = s.v28_num_tiles.device_ptr();
    if m64 {
        launch_v31(
            k,
            V31_MOE_PLAN_M64,
            ((1, 1, 1), (256, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![p_cnt, p_tiles],
        )?;
    } else if m16 {
        launch_v28(
            k,
            V28_MOE_PLAN_TILES_M16,
            ((1, 1, 1), (256, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![p_cnt, p_off, p_te, p_tst, p_tl, p_nt],
        )?;
    } else {
        launch_v26(
            k,
            V26_MOE_PLAN_TILES,
            ((1, 1, 1), (256, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![p_cnt, p_tiles],
        )?;
    }
    let mut p_gu8 = moe.gate_u8.device_ptr();
    let mut p_gsc = moe.gate_sc.device_ptr();
    let mut p_gts = moe.gate_ts.device_ptr();
    let mut p_uu8 = moe.up_u8.device_ptr();
    let mut p_usc = moe.up_sc.device_ptr();
    let mut p_uts = moe.up_ts.device_ptr();
    let mut p_xpk = s.v26_x_packed.device_ptr();
    let mut p_xsc = s.v26_x_scales.device_ptr();
    let mut p_xgs = s.v26_x_gs.device_ptr();
    let mut p_mid = s.moe_mid.device_ptr();
    if m64 {
        launch_v31(
            k,
            V31_MOE_GATE_UP_M64,
            ((8, tiles_y, 1), (256, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_gu8, p_gsc, p_gts, p_uu8, p_usc, p_uts, p_cnt, p_off, p_tiles, p_srt, p_xpk,
                p_xsc, p_xgs, p_mid
            ],
        )?;
    } else if m16 {
        launch_v30(
            k,
            V30_MOE_GATE_UP_W4A4_M16,
            ((8, tiles_y, 1), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_gu8, p_gsc, p_gts, p_uu8, p_usc, p_uts, p_te, p_tst, p_tl, p_nt, p_srt,
                p_xpk, p_xsc, p_xgs, p_mid
            ],
        )?;
    } else {
        launch_v26(
            k,
            V26_MOE_W4A4_GATE_UP,
            ((8, tiles_y, 1), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_gu8, p_gsc, p_gts, p_uu8, p_usc, p_uts, p_cnt, p_off, p_tiles, p_srt, p_xpk,
                p_xsc, p_xgs, p_mid
            ],
        )?;
    }
    launch_v26_quantize_rows(
        ctx,
        (0, s.moe_mid.device_ptr()),
        (s.v26_mid_packed.device_ptr(), s.v26_mid_scales.device_ptr(), s.v26_mid_gs.device_ptr()),
        rows * 8,
        512,
    )?;
    let mut p_du8 = moe.down_u8.device_ptr();
    let mut p_dsc = moe.down_sc.device_ptr();
    let mut p_dts = moe.down_ts.device_ptr();
    let mut p_w = s.topk_weights.device_ptr();
    let mut p_mpk = s.v26_mid_packed.device_ptr();
    let mut p_msc = s.v26_mid_scales.device_ptr();
    let mut p_mgs = s.v26_mid_gs.device_ptr();
    let mut p_slot_bf = s.moe_slot_out_bf.device_ptr();
    if m64 {
        launch_v31(
            k,
            V31_MOE_DOWN_M64,
            ((32, tiles_y, 1), (256, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_du8, p_dsc, p_dts, p_cnt, p_off, p_tiles, p_srt, p_w, p_mpk, p_msc, p_mgs,
                p_slot_bf
            ],
        )?;
    } else if m16 {
        launch_v30(
            k,
            V30_MOE_DOWN_W4A4_M16,
            ((32, tiles_y, 1), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_du8, p_dsc, p_dts, p_te, p_tst, p_tl, p_nt, p_srt, p_w, p_mpk, p_msc, p_mgs,
                p_slot_bf
            ],
        )?;
    } else {
        launch_v26(
            k,
            V26_MOE_W4A4_DOWN,
            ((32, tiles_y, 1), (128, 1, 1)),
            ctx.stream,
            ctx.use_pdl,
            &mut kernel_args![
                p_du8, p_dsc, p_dts, p_cnt, p_off, p_tiles, p_srt, p_w, p_mpk, p_msc, p_mgs,
                p_slot_bf
            ],
        )?;
    }
    let mut p_sho = s.sh_out.device_ptr();
    let mut p_shg = s.sh_gate_scalar.device_ptr();
    let mut p_out = s.block_out.device_ptr();
    // SAFETY: Kernel arguments match `moe_reduce_8slots_shared_sm120` (5 args): `[B * 8,
    // 2048]` BF16 slot outputs + shared expert into `[B, 2048]` F32 `block_out`.
    unsafe {
        let mut args: [*mut c_void; 5] = kernel_args![p_slot_bf, p_sho, p_shg, p_out, b_arg];
        launch_pdl_if_supported(reduce_fn, (32, b as u32, 1), (64, 1, 1), 0, ctx.stream, ctx.use_pdl, &mut args)?;
    }
    Ok(())
}

pub(in crate::gpu_engine) fn dispatch_moe_block(
    ctx: &DenseCtx<'_>,
    layer: &LayerGpu,
    exit: HcExit<'_>,
    s: &ScratchGpu,
    b: i32,
    hc_state: &mut HcPingPongState,
) -> Result<()> {
    let k = ctx.k;
    let stream = ctx.stream;
    let mut b_arg = b;

    // MoE stage: V7 Single-W-Read Prelude -> B-dispatched NVFP4 Experts -> V7 HC Boundary.
    let moe = &layer.moe;
    let bf16_hc_active = hc_state.bf16_prefill;
    let w4a4_tma_moe_active = should_use_w4a4_prefill_moe(b, ctx.w4a4_prefill_min_b, ctx.use_sm120)
        && ((should_use_v31_moe_m64(ctx.v31_moe_m64, b, k.has_v31_moe_m64()) && k.has_v34_tma_moe())
            || should_use_v34_moe_m16(ctx.v30.moe_m16, b, k.has_v34_moe_m16()));
    // Only fuse x_in NVFP4 quantize when router_gate won't overwrite `act_nvfp4_*` before
    // `shared_gate_proj` / `shared_up_proj` consume it (router_gate is BF16 in Qwen4).
    let moe_quant_weights: &[&DenseWeight] =
        if matches!(moe.router_gate, DenseWeight::Nvfp4 { .. }) {
            &[]
        } else {
            &[&moe.shared_gate_proj, &moe.shared_up_proj]
        };
    let want_router_bf16 = should_use_hc_bf16_for_moe_router(
        b,
        ctx.cublas.is_some(),
        matches!(moe.router_gate, DenseWeight::Bf16 { .. }),
        true,
    );
    let shared_gate_w_ptr = match &moe.shared_gate_w {
        DenseWeight::Bf16 { buf, n, k: gk } if *n == 1 && *gk == HIDDEN_SIZE as i32 => {
            Some(buf.device_ptr())
        }
        _ => None,
    };
    let want_linear_nvfp4 = bf16_hc_active && w4a4_tma_moe_active;
    let skip_f32 = bf16_hc_active
        && want_router_bf16
        && shared_gate_w_ptr.is_some()
        && want_linear_nvfp4
        && all_weights_cublaslt_nvfp4_ok(ctx, b, moe_quant_weights, false);
    let hc_out = launch_hc_mix_with_quant(
        ctx,
        &layer.mlp_hc,
        s,
        b,
        hc_state,
        moe_quant_weights,
        HcMixExtra {
            want_bf16: want_router_bf16,
            tap_idx: None,
            skip_f32,
            write_linear_nvfp4: want_linear_nvfp4,
            shared_gate_w: shared_gate_w_ptr,
        },
    )?;
    let (x_fp16_from_hc, x_nvfp4_from_hc) = (hc_out.x_fp16, hc_out.x_nvfp4);
    let x_f32 = s.x_in.device_ptr();
    let has_direct_b1 = k.moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120.is_some()
        && k.moe_nvfp4_down_reduce_b1_sm120.is_some();
    let has_direct_l2 = k.moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120.is_some()
        && k.moe_nvfp4_down_reduce_l2_batched_sm120.is_some();
    let has_grouped_fp16x = k.moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120.is_some()
        && (k.moe_nvfp4_down_reduce_l2_batched_sm120.is_some()
            || k.moe_nvfp4_down_reduce_grouped_sm120.is_some());
    let use_deterministic_down = should_use_deterministic_moe_down_reduce(
        ctx.use_sm120,
        b,
        k.moe_nvfp4_down_reduce_l2_batched_sm120.is_some(),
    );
    let moe_path = select_moe_decode_path(
        ctx.use_sm120,
        b,
        has_direct_b1,
        has_direct_l2,
        has_grouped_fp16x,
        x_fp16_from_hc.is_some() || k.f32_to_fp16_vec.is_some(),
    );
    let mut moe_x_fp16 = if let Some(ptr) = x_fp16_from_hc {
        Some(ptr)
    } else if moe_path != MoeDecodePath::GroupedPrefill {
        if launch_f32_to_fp16(ctx, x_f32, ctx.x_bf16_tmp, b * HIDDEN_SIZE as i32)? {
            Some(ctx.x_bf16_tmp)
        } else {
            None
        }
    } else if (2..=MAX_DECODE_BATCH as i32).contains(&b) {
        preconvert_x_fp16_for_weights(
            ctx,
            x_f32,
            b,
            &[&moe.router_gate, &moe.shared_gate_proj, &moe.shared_up_proj],
        )?
    } else {
        None
    };

    // Prelude Stage 2 inputs (decided up front: the V18 Stage 1 only runs paired with the
    // V18 Stage 2). Only write directly to `s.block_out` when using legacy atomicAdd
    // `down_reduce_grouped`; deterministic `moe_nvfp4_down_reduce_l2_batched_sm120` reads
    // `s.sh_out` directly!
    let down_accepts_pre_gated = moe_path != MoeDecodePath::GroupedPrefill
        || use_deterministic_down
        || (b == 1 && k.moe_nvfp4_down_reduce_b1_sm120.is_some());
    let shared_dst_ptr = if moe_path == MoeDecodePath::GroupedFp16x && !use_deterministic_down {
        s.block_out.device_ptr()
    } else {
        s.sh_out.device_ptr()
    };
    // V14: the staged routed down-reduce would run, so `moe_nvfp4_down_shared_reduce_v14_sm120`
    // can also absorb shared down (and, gated, the shared gate) instead of separate launches.
    let v14_staged_selected = moe_path == MoeDecodePath::DirectL2Batched
        && select_v13_moe_path(
            ctx.use_sm120,
            b,
            k.moe_nvfp4_down_reduce_l2_staged_v13_sm120.is_some(),
            k.has_v13_expert_major() && ctx.v13.expert_major.is_some(),
            ctx.v13.expert_major_env,
        ) == V13MoePath::L2StagedDownReduce;
    let v14_shared_shapes_ok = matches!(
        &moe.shared_down_proj,
        DenseWeight::Nvfp4 { n, k: kd, .. } if *n == HIDDEN_SIZE as i32 && *kd == 512
    );
    // V14.1 gated: wins over `fused_top8_and_shared_down_*`, so the prelude runs only the
    // router and the shared down / shared gate GEMVs never launch (`moe_x_fp16` survives).
    let v14_gated = select_v14_moe_down_shared_gated(
        ctx.v14_mega_fusion,
        ctx.use_sm120,
        b,
        k.moe_nvfp4_down_shared_gated_reduce_v14_sm120.is_some(),
        v14_staged_selected,
        v14_shared_shapes_ok,
        matches!(
            &moe.shared_gate_w,
            DenseWeight::Bf16 { n, k: kd, .. } if *n == 1 && *kd == HIDDEN_SIZE as i32
        ),
    );
    let v18_pair = v18_moe_prelude_pair(ctx, moe, b)
        .filter(|_| !v14_gated && down_accepts_pre_gated && moe_x_fp16.is_some());
    // V19 replaces the V18 Stage 2, the group build and the slot reduce of the V15
    // expert-major path; the shared expert is stored into `block_out` and the routed down
    // accumulates on top of it.
    let v19_moe =
        v19_moe_fused_pair(ctx, b, v18_pair.is_some(), v15_expert_major_active(ctx, moe_path, b));

    // Prelude Stage 1: Produce `router_logits [B, 256]` AND `sh_gate [B, 512]`.
    let used_fused_router_and_sh_gu = if let (Some((v18_router, _)), Some(p_x_fp16)) =
        (v18_pair, moe_x_fp16)
    {
        launch_v18_router_shared_gu(ctx, v18_router, moe, s, (x_f32, p_x_fp16), b)?;
        true
    } else if let (
        Some(mut p_x_fp16),
        DenseWeight::Bf16 {
            buf: rw_buf,
            n: rn,
            k: rk,
        },
        DenseWeight::Nvfp4 {
            w: wg,
            scales: sg,
            tensor_scale: tsg,
            n: gn,
            k: gk,
            ..
        },
        DenseWeight::Nvfp4 {
            w: wu,
            scales: su,
            tensor_scale: tsu,
            n: un,
            k: uk,
            ..
        },
    ) = (
        moe_x_fp16,
        &moe.router_gate,
        &moe.shared_gate_proj,
        &moe.shared_up_proj,
    ) && can_use_fused_router_and_shared_gate_up_sm120(
        ctx.use_sm120,
        b,
        *rn == NUM_EXPERTS as i32 && *rk == HIDDEN_SIZE as i32,
        *gn == 512 && *un == 512 && *gk == HIDDEN_SIZE as i32 && *uk == HIDDEN_SIZE as i32,
        true,
        k.fused_router_and_shared_gate_up_v7_sm120.is_some(),
    ) {
        let mut p_rw = rw_buf.device_ptr();
        let mut pg = wg.device_ptr();
        let mut psg = sg.device_ptr();
        let mut tg = *tsg;
        let mut pu = wu.device_ptr();
        let mut psu = su.device_ptr();
        let mut tu = *tsu;
        let mut p_x_f32 = x_f32;
        let mut p_rl = s.router_logits.device_ptr();
        let mut p_sh_mid = s.sh_gate.device_ptr();
        let mut n_sh = *gn;
        let mut k_arg = *gk;
        if let Some(ref fused_v7_fn) = k.fused_router_and_shared_gate_up_v7_sm120 {
            // V9 balanced 2 router rows/block + 4 shared rows/block = 256 blocks for N_sh=512!
            let grid_x_v9 = v9_router_shared_grid_x(n_sh);
            // SAFETY: Kernel arguments match `fused_router_and_shared_gate_up_v7_sm120` (14 args).
            unsafe {
                let mut args: [*mut c_void; 14] = [
                    (&mut p_rw as *mut u64).cast(),
                    (&mut pg as *mut u64).cast(),
                    (&mut psg as *mut u64).cast(),
                    (&mut tg as *mut f32).cast(),
                    (&mut pu as *mut u64).cast(),
                    (&mut psu as *mut u64).cast(),
                    (&mut tu as *mut f32).cast(),
                    (&mut p_x_f32 as *mut u64).cast(),
                    (&mut p_x_fp16 as *mut u64).cast(),
                    (&mut p_rl as *mut u64).cast(),
                    (&mut p_sh_mid as *mut u64).cast(),
                    (&mut n_sh as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    fused_v7_fn,
                    (grid_x_v9, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            true
        } else {
            false
        }
    } else {
        false
    };

    if !used_fused_router_and_sh_gu {
        if let (Some(cb), DenseWeight::Bf16 { buf, n, k: rk }) = (ctx.cublas, &moe.router_gate)
            && should_use_hc_bf16_for_moe_router(b, true, true, hc_out.x_bf16_ready)
        {
            cb.gemm_bf16_f32(
                buf.device_ptr(),
                ctx.x_bf16_tmp,
                s.router_logits.device_ptr(),
                (*n, b, *rk),
            )?;
        } else {
            launch_dense_with_fp16x(
                ctx,
                &moe.router_gate,
                x_f32,
                moe_x_fp16,
                s.router_logits.device_ptr(),
                b,
            )?;
        }

        if let (
            Some(mut p_x_fp16),
            DenseWeight::Nvfp4 {
                w: wg,
                scales: sg,
                tensor_scale: tsg,
                n: gn,
                k: gk,
                ..
            },
            DenseWeight::Nvfp4 {
                w: wu,
                scales: su,
                tensor_scale: tsu,
                n: un,
                k: uk,
                ..
            },
            Some(sh_fp16_fn),
        ) = (
            moe_x_fp16,
            &moe.shared_gate_proj,
            &moe.shared_up_proj,
            k.fused_shared_gate_up_swiglu_nvfp4_fp16x_sm120.as_ref(),
        ) && *gn == 512
            && *un == 512
            && *gk == HIDDEN_SIZE as i32
            && *uk == HIDDEN_SIZE as i32
            && can_use_fused_shared_gate_up_swiglu_fp16x_sm120(
                ctx.use_sm120,
                b,
                true,
                true,
                true,
            )
        {
            let mut pg = wg.device_ptr();
            let mut psg = sg.device_ptr();
            let mut tg = *tsg;
            let mut pu = wu.device_ptr();
            let mut psu = su.device_ptr();
            let mut tu = *tsu;
            let mut p_out = s.sh_gate.device_ptr();
            let mut n_arg = *gn;
            let mut k_arg = *gk;
            // SAFETY: Kernel arguments match `fused_shared_gate_up_swiglu_nvfp4_fp16x_sm120` (10 args).
            unsafe {
                let mut args: [*mut c_void; 10] = [
                    (&mut pg as *mut u64).cast(),
                    (&mut psg as *mut u64).cast(),
                    (&mut tg as *mut f32).cast(),
                    (&mut pu as *mut u64).cast(),
                    (&mut psu as *mut u64).cast(),
                    (&mut tu as *mut f32).cast(),
                    (&mut p_x_fp16 as *mut u64).cast(),
                    (&mut p_out as *mut u64).cast(),
                    (&mut n_arg as *mut i32).cast(),
                    (&mut k_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    sh_fp16_fn,
                    ((n_arg as u32).div_ceil(4), b as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
        } else if b == 1 {
            let mut p_x = s.x_in.device_ptr();
            let mut p_out = s.sh_gate.device_ptr();
            let mut n_arg = 512i32;
            let mut k_arg = HIDDEN_SIZE as i32;
            match (&moe.shared_gate_proj, &moe.shared_up_proj) {
                (DenseWeight::Bf16 { buf: wg, .. }, DenseWeight::Bf16 { buf: wu, .. }) => {
                    let mut pg = wg.device_ptr();
                    let mut pu = wu.device_ptr();
                    // SAFETY: Kernel arguments match `fused_shared_gate_up_swiglu_bf16`.
                    unsafe {
                        let mut args: [*mut c_void; 6] = [
                            (&mut pg as *mut u64).cast(),
                            (&mut pu as *mut u64).cast(),
                            (&mut p_x as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                        ];
                        k.fused_shared_gate_up_swiglu_bf16.launch(
                            (64, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                (
                    DenseWeight::Fp8 {
                        w: wg, scales: sg, ..
                    },
                    DenseWeight::Fp8 {
                        w: wu, scales: su, ..
                    },
                ) => {
                    let mut pg = wg.device_ptr();
                    let mut psg = sg.device_ptr();
                    let mut pu = wu.device_ptr();
                    let mut psu = su.device_ptr();
                    // SAFETY: Kernel arguments match `fused_shared_gate_up_swiglu_fp8`.
                    unsafe {
                        let mut args: [*mut c_void; 8] = [
                            (&mut pg as *mut u64).cast(),
                            (&mut psg as *mut u64).cast(),
                            (&mut pu as *mut u64).cast(),
                            (&mut psu as *mut u64).cast(),
                            (&mut p_x as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                        ];
                        k.fused_shared_gate_up_swiglu_fp8.launch(
                            (64, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                (
                    DenseWeight::Nvfp4 {
                        w: wg,
                        scales: sg,
                        tensor_scale: tsg,
                        ..
                    },
                    DenseWeight::Nvfp4 {
                        w: wu,
                        scales: su,
                        tensor_scale: tsu,
                        ..
                    },
                ) => {
                    let mut pg = wg.device_ptr();
                    let mut psg = sg.device_ptr();
                    let mut tg = *tsg;
                    let mut pu = wu.device_ptr();
                    let mut psu = su.device_ptr();
                    let mut tu = *tsu;
                    // SAFETY: Kernel arguments match `fused_shared_gate_up_swiglu_nvfp4`.
                    unsafe {
                        let mut args: [*mut c_void; 10] = [
                            (&mut pg as *mut u64).cast(),
                            (&mut psg as *mut u64).cast(),
                            (&mut tg as *mut f32).cast(),
                            (&mut pu as *mut u64).cast(),
                            (&mut psu as *mut u64).cast(),
                            (&mut tu as *mut f32).cast(),
                            (&mut p_x as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut n_arg as *mut i32).cast(),
                            (&mut k_arg as *mut i32).cast(),
                        ];
                        k.fused_shared_gate_up_swiglu_nvfp4.launch(
                            (64, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                _ => {
                    launch_dense(
                        ctx,
                        &moe.shared_gate_proj,
                        s.x_in.device_ptr(),
                        s.sh_gate.device_ptr(),
                        b,
                    )?;
                    launch_dense(
                        ctx,
                        &moe.shared_up_proj,
                        s.x_in.device_ptr(),
                        s.sh_up.device_ptr(),
                        b,
                    )?;
                    let mut p_g = s.sh_gate.device_ptr();
                    let mut p_u = s.sh_up.device_ptr();
                    let mut tot = 512i32;
                    // SAFETY: Kernel arguments match `swiglu_vec`.
                    unsafe {
                        let mut args: [*mut c_void; 4] = [
                            (&mut p_g as *mut u64).cast(),
                            (&mut p_u as *mut u64).cast(),
                            (&mut p_g as *mut u64).cast(),
                            (&mut tot as *mut i32).cast(),
                        ];
                        k.swiglu_vec
                            .launch((2, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
                    }
                }
            }
        } else {
            let x_nvfp4 = match x_nvfp4_from_hc {
                Some(pq) => Some(pq),
                None => prequantize_x_nvfp4(
                    ctx,
                    x_f32,
                    b,
                    &[&moe.shared_gate_proj, &moe.shared_up_proj],
                )?,
            };
            if let (
                Some(pq),
                Some(fused_gu_fn),
                DenseWeight::Nvfp4 {
                    w: wg_buf,
                    scales: wg_sc,
                    tensor_scale: wg_ts,
                    n: ng,
                    k: kg,
                    ..
                },
                DenseWeight::Nvfp4 {
                    w: wu_buf,
                    scales: wu_sc,
                    tensor_scale: wu_ts,
                    n: nu,
                    k: ku,
                    ..
                },
            ) = (
                x_nvfp4,
                k.fused_shared_gu_swiglu_w4a4_v36_sm120.as_ref(),
                &moe.shared_gate_proj,
                &moe.shared_up_proj,
            )
                && *ng == 512
                && *nu == 512
                && *kg == pq.k
                && *ku == pq.k
                && should_use_small_n_w4a4_v36(b, *ng, *kg, ctx.sm_count, ctx.unified_memory)
            {
                let mut p_wg = wg_buf.device_ptr();
                let mut p_wgs = wg_sc.device_ptr();
                let mut g_alpha = (*wg_ts) * pq.act_ts;
                let mut p_wu = wu_buf.device_ptr();
                let mut p_wus = wu_sc.device_ptr();
                let mut u_alpha = (*wu_ts) * pq.act_ts;
                let mut p_xp = ctx.act_nvfp4_packed;
                let mut p_xsc = ctx.act_nvfp4_scales;
                let mut p_y = s.sh_gate.device_ptr();
                let mut n_arg = *ng;
                let mut k_arg = *kg;
                let mut b_arg = b;
                // SAFETY: Arguments match `fused_shared_gu_swiglu_w4a4_v36_sm120` (12 args).
                unsafe {
                    let mut args = kernel_args![
                        p_wg, p_wgs, g_alpha, p_wu, p_wus, u_alpha, p_xp, p_xsc, p_y, n_arg,
                        k_arg, b_arg
                    ];
                    launch_pdl_if_supported(
                        fused_gu_fn,
                        ((*ng as u32) / 8, (b as u32).div_ceil(16), 1),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
            } else {
                launch_dense_with_nvfp4_prequant(
                    ctx,
                    &moe.shared_gate_proj,
                    x_f32,
                    moe_x_fp16,
                    x_nvfp4,
                    s.sh_gate.device_ptr(),
                    b,
                )?;
                launch_dense_with_nvfp4_prequant(
                    ctx,
                    &moe.shared_up_proj,
                    x_f32,
                    moe_x_fp16,
                    x_nvfp4,
                    s.sh_up.device_ptr(),
                    b,
                )?;
                let mut p_g = s.sh_gate.device_ptr();
                let mut p_u = s.sh_up.device_ptr();
                let mut tot = b * 512;
                // SAFETY: Kernel arguments match `swiglu_vec`.
                unsafe {
                    let mut args: [*mut c_void; 4] = [
                        (&mut p_g as *mut u64).cast(),
                        (&mut p_u as *mut u64).cast(),
                        (&mut p_g as *mut u64).cast(),
                        (&mut tot as *mut i32).cast(),
                    ];
                    k.swiglu_vec.launch(
                        ((tot as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            }
        }
    }

    // Prelude Stage 2: Produce `topk_ids`/`topk_weights` AND pre-gated shared expert output.
    let shared_pre_gated = if let Some((top8, _, em)) = v19_moe {
        launch_moe_pair_top8(ctx, top8, moe, s, em, b)?;
        true
    } else if let Some((_, v18_top8)) = v18_pair {
        launch_v18_top8_shared_down(ctx, v18_top8, moe, s, shared_dst_ptr, b)?;
        true
    } else if !v14_gated
        && let (
            DenseWeight::Nvfp4 {
                w: down_w,
                scales: down_sc,
                tensor_scale: down_ts,
                n: down_n,
                k: down_k,
                ..
            },
            DenseWeight::Bf16 {
                buf: gate_buf,
                n: gate_n,
                k: gate_k,
            },
        ) = (&moe.shared_down_proj, &moe.shared_gate_w)
        && can_use_fused_top8_and_shared_down_sm120(
            ctx.use_sm120,
            b,
            *down_n == HIDDEN_SIZE as i32 && *down_k == 512,
            *gate_n == 1 && *gate_k == HIDDEN_SIZE as i32,
            down_accepts_pre_gated,
            k.fused_top8_and_shared_down_v7_sm120.is_some()
                || (b <= 4 && k.fused_top8_and_shared_down_sm120.is_some()),
        ) {
        let mut p_rl = s.router_logits.device_ptr();
        let mut p_ids = s.topk_ids.device_ptr();
        let mut p_w = s.topk_weights.device_ptr();
        let mut p_du8 = down_w.device_ptr();
        let mut p_dsc = down_sc.device_ptr();
        let mut dts = *down_ts;
        let mut p_gw = gate_buf.device_ptr();
        let mut p_xin = s.x_in.device_ptr();
        let mut p_mid = s.sh_gate.device_ptr();
        let mut p_sho = shared_dst_ptr;
        if let Some(ref fused_v7_fn) = k.fused_top8_and_shared_down_v7_sm120 {
            let (fused_fn, (grid, block)) =
                k.top8_and_shared_down_launch(
                    fused_v7_fn,
                    ctx.v17_gate(),
                    ctx.use_sm120,
                    b,
                    ctx.sm_grid.top8_shared_down_grid_x,
                );
            // SAFETY: Kernel arguments match `fused_top8_and_shared_down_v7_sm120` and its V17
            // variant (11 args).
            unsafe {
                let mut args: [*mut c_void; 11] = [
                    (&mut p_rl as *mut u64).cast(),
                    (&mut p_ids as *mut u64).cast(),
                    (&mut p_w as *mut u64).cast(),
                    (&mut p_du8 as *mut u64).cast(),
                    (&mut p_dsc as *mut u64).cast(),
                    (&mut dts as *mut f32).cast(),
                    (&mut p_gw as *mut u64).cast(),
                    (&mut p_xin as *mut u64).cast(),
                    (&mut p_mid as *mut u64).cast(),
                    (&mut p_sho as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                launch_pdl_if_supported(
                    fused_fn,
                    grid,
                    block,
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            true
        } else if b <= 4
            && let Some(ref fused_tsd_fn) = k.fused_top8_and_shared_down_sm120
        {
            // SAFETY: Kernel arguments match `fused_top8_and_shared_down_sm120` (10 args).
            unsafe {
                let mut args: [*mut c_void; 10] = [
                    (&mut p_rl as *mut u64).cast(),
                    (&mut p_ids as *mut u64).cast(),
                    (&mut p_w as *mut u64).cast(),
                    (&mut p_du8 as *mut u64).cast(),
                    (&mut p_dsc as *mut u64).cast(),
                    (&mut dts as *mut f32).cast(),
                    (&mut p_gw as *mut u64).cast(),
                    (&mut p_xin as *mut u64).cast(),
                    (&mut p_mid as *mut u64).cast(),
                    (&mut p_sho as *mut u64).cast(),
                ];
                launch_pdl_if_supported(
                    fused_tsd_fn,
                    (129, b as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            true
        } else {
            false
        }
    } else {
        false
    };

    let mut v14_moe_down = v14_gated;
    let mut block_out_pre_seeded = false;
    let shared_pre_gated = if shared_pre_gated {
        true
    } else {
        {
            let mut p_rl = s.router_logits.device_ptr();
            let mut p_ids = s.topk_ids.device_ptr();
            let mut p_w = s.topk_weights.device_ptr();
            // SAFETY: Kernel arguments match `moe_router_top8_256` and `moe_router_top8_256_fast`.
            unsafe {
                let mut args: [*mut c_void; 4] = [
                    (&mut p_rl as *mut u64).cast(),
                    (&mut p_ids as *mut u64).cast(),
                    (&mut p_w as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                let hist_row = layer
                    .moe_hist_row
                    .filter(|_| ctx.v13.moe_hist_base != 0 && ctx.use_sm120 && b > 0);
                if should_use_prefill_warp_moe_router(
                    ctx.use_sm120,
                    b,
                    k.moe_router_top8_256_prefill_warp_v34_sm120.is_some(),
                ) && let Some(ref warp_router) = k.moe_router_top8_256_prefill_warp_v34_sm120
                {
                    launch_pdl_if_supported(
                        warp_router,
                        ((b as u32).div_ceil(4), 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                } else if let (Some(row), Some(hist_router)) =
                    (hist_row, &k.moe_router_top8_256_fast_hist_v13_sm120)
                {
                    let mut p_hist = ctx.v13.moe_hist_base
                        + (row * crate::telemetry::MOE_HIST_EXPERTS * 4) as u64;
                    // SAFETY: Kernel arguments match
                    // `moe_router_top8_256_fast_hist_v13_sm120` (5 args).
                    let mut hist_args: [*mut c_void; 5] = [
                        (&mut p_rl as *mut u64).cast(),
                        (&mut p_ids as *mut u64).cast(),
                        (&mut p_w as *mut u64).cast(),
                        (&mut p_hist as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    launch_pdl_if_supported(
                        hist_router,
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut hist_args,
                    )?;
                } else if can_use_fast_moe_router(
                    ctx.use_sm120,
                    b,
                    k.moe_router_top8_256_fast.is_some(),
                ) && let Some(ref fast_router) = k.moe_router_top8_256_fast
                {
                    launch_pdl_if_supported(
                        fast_router,
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                } else {
                    k.moe_router_top8_256.launch(
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            }
        }
        if v14_gated {
            // Shared down + sigmoid gate run inside the gated V14 down kernel.
            false
        } else if let (
            DenseWeight::Nvfp4 {
                w: down_w,
                scales: down_sc,
                tensor_scale: down_ts,
                n: down_n,
                k: down_k,
                ..
            },
            DenseWeight::Bf16 {
                buf: gate_buf,
                n: gate_n,
                k: gate_k,
            },
        ) = (&moe.shared_down_proj, &moe.shared_gate_w)
            && can_use_fused_shared_down_gated_nvfp4_b1(
                ctx.use_sm120,
                b,
                *down_n == HIDDEN_SIZE as i32 && *down_k == 512,
                *gate_n == 1 && *gate_k == HIDDEN_SIZE as i32,
                k.fused_shared_down_gated_nvfp4_b1.is_some(),
                down_accepts_pre_gated,
            )
            && let Some(ref fused_sh) = k.fused_shared_down_gated_nvfp4_b1
        {
            let mut p_du8 = down_w.device_ptr();
            let mut p_dsc = down_sc.device_ptr();
            let mut dts = *down_ts;
            let mut p_gw = gate_buf.device_ptr();
            let mut p_xin = s.x_in.device_ptr();
            let mut p_mid = s.sh_gate.device_ptr();
            let mut p_sho = shared_dst_ptr;
            // SAFETY: Kernel arguments match `fused_shared_down_gated_nvfp4_b1` (7 args).
            unsafe {
                let mut args: [*mut c_void; 7] = [
                    (&mut p_du8 as *mut u64).cast(),
                    (&mut p_dsc as *mut u64).cast(),
                    (&mut dts as *mut f32).cast(),
                    (&mut p_gw as *mut u64).cast(),
                    (&mut p_xin as *mut u64).cast(),
                    (&mut p_mid as *mut u64).cast(),
                    (&mut p_sho as *mut u64).cast(),
                ];
                launch_pdl_if_supported(
                    fused_sh,
                    (256, b as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    ctx.use_pdl,
                    &mut args,
                )?;
            }
            true
        } else {
            v14_moe_down = select_v14_moe_down_shared(
                ctx.v14_mega_fusion,
                ctx.use_sm120,
                b,
                k.moe_nvfp4_down_shared_reduce_v14_sm120.is_some(),
                v14_staged_selected,
                false,
                v14_shared_shapes_ok,
            );
            // V8 Critical Bug #2 Fix: NEVER dispatch `moe.shared_down_proj` through fixed-scale
            // W4A4 `CublasLtNvfp4` (`SAFE_ACT_TENSOR_SCALE = 0.0625` clips `|x| > 168.0`,
            // truncating Qwen4's >65,504 SwiGLU spikes by ~400x!). Under V14 the shared down
            // runs in F32 inside `moe_nvfp4_down_shared_reduce_v14_sm120` instead.
            // Item 2B: when V34 TMA MoE will atomicAdd onto `s.block_out`, ensure
            // `s.sh_gate_scalar` is ready (already fused into `hc_mix_reduce_bf16_multi` on
            // Layers 1..39) and fuse `sigmoid(sh_gate_scalar)` directly into `shared_down`
            // writing `s.block_out` (eliminating 40x 32 MiB `s.sh_out` round trips).
            let tma_direct_eligible = !v14_moe_down
                && moe_path == MoeDecodePath::GroupedPrefill
                && w4a4_tma_moe_active;
            if tma_direct_eligible
                && !hc_out.sh_gate_scalar_done
                && !launch_v29_shared_gate(ctx, &moe.shared_gate_w, s, b)?
            {
                launch_dense(
                    ctx,
                    &moe.shared_gate_w,
                    s.x_in.device_ptr(),
                    s.sh_gate_scalar.device_ptr(),
                    b,
                )?;
            }
            if tma_direct_eligible
                && launch_v34_shared_down_bf16_tc_gated(
                    ctx,
                    &moe.shared_down_proj,
                    s.sh_gate.device_ptr(),
                    s.sh_gate_scalar.device_ptr(),
                    s.block_out.device_ptr(),
                    b,
                    true,
                )?
            {
                block_out_pre_seeded = true;
                moe_x_fp16 = None;
            } else {
                if !v14_moe_down
                    && !launch_v28_shared_down_bf16_tc(
                        ctx,
                        &moe.shared_down_proj,
                        s.sh_gate.device_ptr(),
                        s.sh_out.device_ptr(),
                        b,
                    )?
                    && !launch_v13_shared_down_prefill(
                        ctx,
                        &moe.shared_down_proj,
                        s.sh_gate.device_ptr(),
                        s.sh_out.device_ptr(),
                        b,
                    )?
                {
                    launch_dense_no_w4a4(
                        ctx,
                        &moe.shared_down_proj,
                        s.sh_gate.device_ptr(),
                        s.sh_out.device_ptr(),
                        b,
                    )?;
                }
                // `launch_dense_no_w4a4` on NVFP4 `shared_down_proj` may overwrite `x_bf16_tmp` with
                // `sh_gate`, and the BF16 `shared_gate_w` GEMV fallback stages `x` there.
                moe_x_fp16 = None;
                if !hc_out.sh_gate_scalar_done
                    && !tma_direct_eligible
                    && !launch_v29_shared_gate(ctx, &moe.shared_gate_w, s, b)?
                {
                    launch_dense(
                        ctx,
                        &moe.shared_gate_w,
                        s.x_in.device_ptr(),
                        s.sh_gate_scalar.device_ptr(),
                        b,
                    )?;
                }
            }
            false
        }
    };

    mark_verify_stage(ctx, VerifyLayerStage::MoeShared)?;
    match moe_path {
        MoeDecodePath::DirectStreamingB1 | MoeDecodePath::DirectL2Batched => {
            let (gu_fp16x_fn, down_fn) = if moe_path == MoeDecodePath::DirectL2Batched {
                (
                    k.moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120
                        .as_ref()
                        .expect("verified by select_moe_decode_path"),
                    k.moe_nvfp4_down_reduce_l2_batched_sm120
                        .as_ref()
                        .expect("verified by select_moe_decode_path"),
                )
            } else {
                (
                    k.moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120
                        .as_ref()
                        .expect("verified by select_moe_decode_path"),
                    k.moe_nvfp4_down_reduce_b1_sm120
                        .as_ref()
                        .expect("verified by select_moe_decode_path"),
                )
            };
            let mut p_x_fp16 = match moe_x_fp16 {
                Some(ptr) => ptr,
                None => {
                    if !launch_f32_to_fp16(ctx, x_f32, ctx.x_bf16_tmp, b * HIDDEN_SIZE as i32)?
                    {
                        bail!("direct MoE requires f32_to_fp16_vec when x_fp16 was clobbered");
                    }
                    ctx.x_bf16_tmp
                }
            };
            let mut p_gu8 = moe.gate_u8.device_ptr();
            let mut p_gsc = moe.gate_sc.device_ptr();
            let mut p_gts = moe.gate_ts.device_ptr();
            let mut p_uu8 = moe.up_u8.device_ptr();
            let mut p_usc = moe.up_sc.device_ptr();
            let mut p_uts = moe.up_ts.device_ptr();
            let mut p_ids = s.topk_ids.device_ptr();
            let mut p_mid = s.moe_mid.device_ptr();
            let mut p_du8 = moe.down_u8.device_ptr();
            let mut p_dsc = moe.down_sc.device_ptr();
            let mut p_dts = moe.down_ts.device_ptr();
            let mut p_w = s.topk_weights.device_ptr();
            let mut p_sho = s.sh_out.device_ptr();
            let mut p_shg = if shared_pre_gated {
                0u64
            } else {
                s.sh_gate_scalar.device_ptr()
            };
            let mut p_out = s.block_out.device_ptr();
            let v13_path = if moe_path == MoeDecodePath::DirectL2Batched {
                select_v13_moe_path(
                    ctx.use_sm120,
                    b,
                    k.moe_nvfp4_down_reduce_l2_staged_v13_sm120.is_some(),
                    k.has_v13_expert_major() && ctx.v13.expert_major.is_some(),
                    ctx.v13.expert_major_env,
                )
            } else {
                V13MoePath::Legacy
            };
            if let Some((_, v19_down, em)) = v19_moe {
                launch_v19_expert_major_moe(
                    ctx,
                    v19_down,
                    b,
                    ([p_gu8, p_gsc, p_gts, p_uu8, p_usc, p_uts], [p_du8, p_dsc, p_dts]),
                    (p_w, p_x_fp16, p_mid),
                    em,
                    p_out,
                )?;
            } else if let (V13MoePath::ExpertMajor, Some(em)) = (v13_path, ctx.v13.expert_major) {
                launch_v13_expert_major_moe(
                    ctx,
                    b,
                    [p_gu8, p_gsc, p_gts, p_uu8, p_usc, p_uts],
                    [p_du8, p_dsc, p_dts],
                    [p_ids, p_w, p_x_fp16, p_mid],
                    [p_sho, p_shg, p_out],
                    em,
                )?;
            } else {
                // SAFETY: Kernel arguments match `moe_nvfp4_gate_up_swiglu_fp16x_{batched,l2_batched}_sm120` (9 args).
                unsafe {
                    let mut args: [*mut c_void; 9] = [
                        (&mut p_gu8 as *mut u64).cast(),
                        (&mut p_gsc as *mut u64).cast(),
                        (&mut p_gts as *mut u64).cast(),
                        (&mut p_uu8 as *mut u64).cast(),
                        (&mut p_usc as *mut u64).cast(),
                        (&mut p_uts as *mut u64).cast(),
                        (&mut p_ids as *mut u64).cast(),
                        (&mut p_x_fp16 as *mut u64).cast(),
                        (&mut p_mid as *mut u64).cast(),
                    ];
                    launch_pdl_if_supported(
                        gu_fp16x_fn,
                        (128, 8, b as u32),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
                if v14_gated
                    && let (
                        Some(v14_fn),
                        DenseWeight::Nvfp4 {
                            w: sh_w,
                            scales: sh_sc,
                            tensor_scale: sh_ts,
                            ..
                        },
                        DenseWeight::Bf16 { buf: gate_buf, .. },
                    ) = (
                        k.moe_nvfp4_down_shared_gated_reduce_v14_sm120.as_ref(),
                        &moe.shared_down_proj,
                        &moe.shared_gate_w,
                    )
                {
                    let mut p_shu8 = sh_w.device_ptr();
                    let mut p_shsc = sh_sc.device_ptr();
                    let mut shts = *sh_ts;
                    let mut p_sh_mid = s.sh_gate.device_ptr();
                    let mut p_gate_w = gate_buf.device_ptr();
                    let mut p_x_in = s.x_in.device_ptr();
                    let (grid, block) = v14_moe_down_shared_reduce_launch(b);
                    // SAFETY: Kernel arguments match
                    // `moe_nvfp4_down_shared_gated_reduce_v14_sm120` (13 args): (down_u8,
                    // down_sc, down_ts[E], topk_ids, topk_weights, mid_in_bf, shared_down_u8,
                    // shared_down_sc, float shared_down_ts, shared_mid f32, shared_gate_w
                    // BF16 [2048], x_in F32 [B, 2048], out). Grid `(256, B, 1)`.
                    unsafe {
                        let mut args: [*mut c_void; V14_MOE_DOWN_SHARED_GATED_REDUCE_ARGS] = [
                            (&mut p_du8 as *mut u64).cast(),
                            (&mut p_dsc as *mut u64).cast(),
                            (&mut p_dts as *mut u64).cast(),
                            (&mut p_ids as *mut u64).cast(),
                            (&mut p_w as *mut u64).cast(),
                            (&mut p_mid as *mut u64).cast(),
                            (&mut p_shu8 as *mut u64).cast(),
                            (&mut p_shsc as *mut u64).cast(),
                            (&mut shts as *mut f32).cast(),
                            (&mut p_sh_mid as *mut u64).cast(),
                            (&mut p_gate_w as *mut u64).cast(),
                            (&mut p_x_in as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                        ];
                        launch_pdl_if_supported(
                            v14_fn,
                            grid,
                            block,
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    }
                    return finish_moe_hc_exit(ctx, layer, exit, s, b, hc_state);
                }
                if v14_moe_down
                    && let (
                        Some(v14_fn),
                        DenseWeight::Nvfp4 {
                            w: sh_w,
                            scales: sh_sc,
                            tensor_scale: sh_ts,
                            ..
                        },
                    ) = (
                        k.moe_nvfp4_down_shared_reduce_v14_sm120.as_ref(),
                        &moe.shared_down_proj,
                    )
                {
                    let mut p_shu8 = sh_w.device_ptr();
                    let mut p_shsc = sh_sc.device_ptr();
                    let mut shts = *sh_ts;
                    let mut p_sh_mid = s.sh_gate.device_ptr();
                    let mut p_sh_gate = s.sh_gate_scalar.device_ptr();
                    let (grid, block) = v14_moe_down_shared_reduce_launch(b);
                    // SAFETY: Kernel arguments match `moe_nvfp4_down_shared_reduce_v14_sm120`
                    // (12 args): (down_u8, down_sc, down_ts[E], topk_ids, topk_weights,
                    // mid_in_bf, shared_down_u8, shared_down_sc, float shared_down_ts,
                    // shared_mid f32, shared_gate? (pre-sigmoid), out). `out` is stored, not
                    // accumulated, matching the V13 staged kernel it replaces.
                    unsafe {
                        let mut args: [*mut c_void; V14_MOE_DOWN_SHARED_REDUCE_ARGS] = [
                            (&mut p_du8 as *mut u64).cast(),
                            (&mut p_dsc as *mut u64).cast(),
                            (&mut p_dts as *mut u64).cast(),
                            (&mut p_ids as *mut u64).cast(),
                            (&mut p_w as *mut u64).cast(),
                            (&mut p_mid as *mut u64).cast(),
                            (&mut p_shu8 as *mut u64).cast(),
                            (&mut p_shsc as *mut u64).cast(),
                            (&mut shts as *mut f32).cast(),
                            (&mut p_sh_mid as *mut u64).cast(),
                            (&mut p_sh_gate as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                        ];
                        launch_pdl_if_supported(
                            v14_fn,
                            grid,
                            block,
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    }
                    return finish_moe_hc_exit(ctx, layer, exit, s, b, hc_state);
                }
                // The V13 SMEM-staged down-reduce shares the V12 9-argument ABI but uses
                // 256-thread blocks covering 8 rows each.
                let (down_kernel, down_grid, down_block) = match (
                    v13_path,
                    &k.moe_nvfp4_down_reduce_l2_staged_v13_sm120,
                ) {
                    (V13MoePath::L2StagedDownReduce, Some(staged)) => {
                        (staged, (256, b as u32, 1), (256, 1, 1))
                    }
                    _ => (down_fn, (512, b as u32, 1), (128, 1, 1)),
                };
                // SAFETY: Kernel arguments match `moe_nvfp4_down_reduce_{b1,l2_batched}_sm120`
                // and `moe_nvfp4_down_reduce_l2_staged_v13_sm120` (9 args).
                unsafe {
                    let mut args: [*mut c_void; 9] = [
                        (&mut p_du8 as *mut u64).cast(),
                        (&mut p_dsc as *mut u64).cast(),
                        (&mut p_dts as *mut u64).cast(),
                        (&mut p_ids as *mut u64).cast(),
                        (&mut p_w as *mut u64).cast(),
                        (&mut p_mid as *mut u64).cast(),
                        (&mut p_sho as *mut u64).cast(),
                        (&mut p_shg as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                    ];
                    launch_pdl_if_supported(
                        down_kernel,
                        down_grid,
                        down_block,
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
            }
        }
        MoeDecodePath::GroupedFp16x => {
            let gu_grp_fn = k
                .moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120
                .as_ref()
                .expect("verified by select_moe_decode_path");
            let mut p_x_fp16 = match moe_x_fp16 {
                Some(ptr) => ptr,
                None => {
                    if !launch_f32_to_fp16(ctx, x_f32, ctx.x_bf16_tmp, b * HIDDEN_SIZE as i32)?
                    {
                        bail!(
                            "grouped FP16x MoE requires f32_to_fp16_vec when x_fp16 was clobbered"
                        );
                    }
                    ctx.x_bf16_tmp
                }
            };
            let max_active = moe_max_active_experts(b);
            {
                let mut p_ids = s.topk_ids.device_ptr();
                let mut p_cnt = s.expert_counts.device_ptr();
                let mut p_off = s.expert_offsets.device_ptr();
                let mut p_srt = s.sorted_tok_slot.device_ptr();
                let mut p_act = s.active_experts.device_ptr();
                // SAFETY: Kernel arguments match `moe_group_experts` and `moe_group_experts_sm120` (6 args).
                unsafe {
                    let mut args: [*mut c_void; 6] = [
                        (&mut p_ids as *mut u64).cast(),
                        (&mut p_cnt as *mut u64).cast(),
                        (&mut p_off as *mut u64).cast(),
                        (&mut p_srt as *mut u64).cast(),
                        (&mut p_act as *mut u64).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    if let Some(ref fast_grp) = k.moe_group_experts_sm120 {
                        launch_pdl_if_supported(
                            fast_grp,
                            (1, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    } else {
                        k.moe_group_experts.launch(
                            (1, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
            }
            {
                let mut p_gu8 = moe.gate_u8.device_ptr();
                let mut p_gsc = moe.gate_sc.device_ptr();
                let mut p_gts = moe.gate_ts.device_ptr();
                let mut p_uu8 = moe.up_u8.device_ptr();
                let mut p_usc = moe.up_sc.device_ptr();
                let mut p_uts = moe.up_ts.device_ptr();
                let mut p_cnt = s.expert_counts.device_ptr();
                let mut p_off = s.expert_offsets.device_ptr();
                let mut p_srt = s.sorted_tok_slot.device_ptr();
                let mut p_act = s.active_experts.device_ptr();
                let mut p_mid = s.moe_mid.device_ptr();
                // SAFETY: Kernel arguments match `moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120` (12 args).
                unsafe {
                    let mut args: [*mut c_void; 12] = [
                        (&mut p_gu8 as *mut u64).cast(),
                        (&mut p_gsc as *mut u64).cast(),
                        (&mut p_gts as *mut u64).cast(),
                        (&mut p_uu8 as *mut u64).cast(),
                        (&mut p_usc as *mut u64).cast(),
                        (&mut p_uts as *mut u64).cast(),
                        (&mut p_cnt as *mut u64).cast(),
                        (&mut p_off as *mut u64).cast(),
                        (&mut p_srt as *mut u64).cast(),
                        (&mut p_act as *mut u64).cast(),
                        (&mut p_x_fp16 as *mut u64).cast(),
                        (&mut p_mid as *mut u64).cast(),
                    ];
                    launch_pdl_if_supported(
                        gu_grp_fn,
                        (128, max_active, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
            }
            if use_deterministic_down
                && let Some(ref det_down_fn) = k.moe_nvfp4_down_reduce_l2_batched_sm120
            {
                // V8 Bug #3 fix: 100% deterministic zero-`atomicAdd` down-reduce with 1 KiB
                // SMEM BF16 LUT and fused `shared_out` + `shared_gate`!
                let mut p_du8 = moe.down_u8.device_ptr();
                let mut p_dsc = moe.down_sc.device_ptr();
                let mut p_dts = moe.down_ts.device_ptr();
                let mut p_ids = s.topk_ids.device_ptr();
                let mut p_w = s.topk_weights.device_ptr();
                let mut p_mid = s.moe_mid.device_ptr();
                let mut p_sho = s.sh_out.device_ptr();
                let mut p_shg = if shared_pre_gated {
                    0u64
                } else {
                    s.sh_gate_scalar.device_ptr()
                };
                let mut p_out = s.block_out.device_ptr();
                // SAFETY: Kernel arguments match `moe_nvfp4_down_reduce_l2_batched_sm120` (9 args).
                unsafe {
                    let mut args: [*mut c_void; 9] = [
                        (&mut p_du8 as *mut u64).cast(),
                        (&mut p_dsc as *mut u64).cast(),
                        (&mut p_dts as *mut u64).cast(),
                        (&mut p_ids as *mut u64).cast(),
                        (&mut p_w as *mut u64).cast(),
                        (&mut p_mid as *mut u64).cast(),
                        (&mut p_sho as *mut u64).cast(),
                        (&mut p_shg as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                    ];
                    launch_pdl_if_supported(
                        det_down_fn,
                        (512, b as u32, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
            } else {
                if !shared_pre_gated {
                    let mut p_sho = s.sh_out.device_ptr();
                    let mut p_shg = s.sh_gate_scalar.device_ptr();
                    let mut p_out = s.block_out.device_ptr();
                    // SAFETY: Kernel arguments match `moe_init_shared_out`.
                    unsafe {
                        let mut args: [*mut c_void; 4] = [
                            (&mut p_sho as *mut u64).cast(),
                            (&mut p_shg as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        k.moe_init_shared_out.launch(
                            (b as u32, 8, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }
                let dn_grp_fn = k
                    .moe_nvfp4_down_reduce_grouped_sm120
                    .as_ref()
                    .expect("verified by select_moe_decode_path");
                let mut p_du8 = moe.down_u8.device_ptr();
                let mut p_dsc = moe.down_sc.device_ptr();
                let mut p_dts = moe.down_ts.device_ptr();
                let mut p_cnt = s.expert_counts.device_ptr();
                let mut p_off = s.expert_offsets.device_ptr();
                let mut p_srt = s.sorted_tok_slot.device_ptr();
                let mut p_act = s.active_experts.device_ptr();
                let mut p_w = s.topk_weights.device_ptr();
                let mut p_mid = s.moe_mid.device_ptr();
                let mut p_out = s.block_out.device_ptr();
                // SAFETY: Kernel arguments match `moe_nvfp4_down_reduce_grouped_sm120` (10 args).
                unsafe {
                    let mut args: [*mut c_void; 10] = [
                        (&mut p_du8 as *mut u64).cast(),
                        (&mut p_dsc as *mut u64).cast(),
                        (&mut p_dts as *mut u64).cast(),
                        (&mut p_cnt as *mut u64).cast(),
                        (&mut p_off as *mut u64).cast(),
                        (&mut p_srt as *mut u64).cast(),
                        (&mut p_act as *mut u64).cast(),
                        (&mut p_w as *mut u64).cast(),
                        (&mut p_mid as *mut u64).cast(),
                        (&mut p_out as *mut u64).cast(),
                    ];
                    launch_pdl_if_supported(
                        dn_grp_fn,
                        (512, max_active, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
            }
        }
        MoeDecodePath::GroupedPrefill => {
            let has_v9_moe_tc = k.moe_nvfp4_gate_up_swiglu_tc_prefill_sm120.is_some()
                && k.moe_nvfp4_down_tc_prefill_sm120.is_some()
                && k.moe_reduce_8slots_shared_sm120.is_some()
                && k.f32_to_fp16_vec.is_some();
            // `ctx.w4a4_prefill_min_b` is 0 unless every kernel of the W4A4 path is loaded.
            if !shared_pre_gated
                && should_use_w4a4_prefill_moe(b, ctx.w4a4_prefill_min_b, ctx.use_sm120)
            {
                let hc_routed_nvfp4_ready = should_reuse_hc_nvfp4_for_moe_routed(
                    bf16_hc_active,
                    k.hc_mix_reduce_bf16_multi_v34_sm120.is_some(),
                    w4a4_tma_moe_active,
                    hc_out.linear_nvfp4_ready,
                );
                dispatch_moe_w4a4_prefill(
                    ctx,
                    moe,
                    s,
                    b,
                    hc_routed_nvfp4_ready,
                    block_out_pre_seeded,
                )?;
            } else if !shared_pre_gated
                && should_use_v28_w4a16_moe(ctx.v28.w4a16_moe, b, s.v28_max_tiles)
            {
                // `ctx.v28.w4a16_moe` is false unless every kernel of the V28 path is loaded.
                dispatch_moe_w4a16_v28_prefill(ctx, moe, s, b)?;
            } else if !shared_pre_gated
                && should_use_v9_moe_tc_prefill(ctx.use_sm120, b, has_v9_moe_tc)
                && let (Some(tc_gu_fn), Some(tc_dn_fn), Some(red_fn)) = (
                    k.moe_nvfp4_gate_up_swiglu_tc_prefill_sm120.as_ref(),
                    k.moe_nvfp4_down_tc_prefill_sm120.as_ref(),
                    k.moe_reduce_8slots_shared_sm120.as_ref(),
                )
            {
                // V9 W4A16 Mixed-Precision Tensor Core Grouped MoE Prefill (`B > 8`):
                // 1. Convert `x_in [B, 2048]` F32 -> FP16 (`x_bf16_tmp`).
                // 2. Group active experts via PDL `moe_group_experts_sm120`.
                // 3. `moe_nvfp4_gate_up_swiglu_tc_prefill_sm120` (m16n8k16 FP16 TC).
                // 4. `moe_nvfp4_down_tc_prefill_sm120` (m16n8k16 BF16 TC -> `moe_slot_out_bf`).
                // 5. `moe_reduce_8slots_shared_sm120` (deterministic zero-atomicAdd!).
                let _ = launch_f32_to_fp16(
                    ctx,
                    s.x_in.device_ptr(),
                    s.x_bf16_tmp.device_ptr(),
                    b * HIDDEN_SIZE as i32,
                )?;
                let max_active = moe_max_active_experts(b);
                {
                    let mut p_ids = s.topk_ids.device_ptr();
                    let mut p_cnt = s.expert_counts.device_ptr();
                    let mut p_off = s.expert_offsets.device_ptr();
                    let mut p_srt = s.sorted_tok_slot.device_ptr();
                    let mut p_act = s.active_experts.device_ptr();
                    // SAFETY: Kernel arguments match `moe_group_experts_sm120` / `moe_group_experts` (6 args).
                    unsafe {
                        let mut args: [*mut c_void; 6] = [
                            (&mut p_ids as *mut u64).cast(),
                            (&mut p_cnt as *mut u64).cast(),
                            (&mut p_off as *mut u64).cast(),
                            (&mut p_srt as *mut u64).cast(),
                            (&mut p_act as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        if let Some(ref fast_grp) = k.moe_group_experts_sm120 {
                            launch_pdl_if_supported(
                                fast_grp,
                                (1, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args,
                            )?;
                        } else {
                            k.moe_group_experts.launch(
                                (1, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut args,
                            )?;
                        }
                    }
                }
                {
                    let mut p_gu8 = moe.gate_u8.device_ptr();
                    let mut p_gsc = moe.gate_sc.device_ptr();
                    let mut p_gts = moe.gate_ts.device_ptr();
                    let mut p_uu8 = moe.up_u8.device_ptr();
                    let mut p_usc = moe.up_sc.device_ptr();
                    let mut p_uts = moe.up_ts.device_ptr();
                    let mut p_cnt = s.expert_counts.device_ptr();
                    let mut p_off = s.expert_offsets.device_ptr();
                    let mut p_srt = s.sorted_tok_slot.device_ptr();
                    let mut p_act = s.active_experts.device_ptr();
                    let mut p_x_fp16 = s.x_bf16_tmp.device_ptr();
                    let mut p_mid = s.moe_mid.device_ptr();
                    // SAFETY: Kernel arguments match `moe_nvfp4_gate_up_swiglu_tc_prefill_sm120` (12 args).
                    unsafe {
                        let mut args: [*mut c_void; 12] = [
                            (&mut p_gu8 as *mut u64).cast(),
                            (&mut p_gsc as *mut u64).cast(),
                            (&mut p_gts as *mut u64).cast(),
                            (&mut p_uu8 as *mut u64).cast(),
                            (&mut p_usc as *mut u64).cast(),
                            (&mut p_uts as *mut u64).cast(),
                            (&mut p_cnt as *mut u64).cast(),
                            (&mut p_off as *mut u64).cast(),
                            (&mut p_srt as *mut u64).cast(),
                            (&mut p_act as *mut u64).cast(),
                            (&mut p_x_fp16 as *mut u64).cast(),
                            (&mut p_mid as *mut u64).cast(),
                        ];
                        launch_pdl_if_supported(
                            tc_gu_fn,
                            (8, max_active, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    }
                }
                {
                    let mut p_du8 = moe.down_u8.device_ptr();
                    let mut p_dsc = moe.down_sc.device_ptr();
                    let mut p_dts = moe.down_ts.device_ptr();
                    let mut p_cnt = s.expert_counts.device_ptr();
                    let mut p_off = s.expert_offsets.device_ptr();
                    let mut p_srt = s.sorted_tok_slot.device_ptr();
                    let mut p_act = s.active_experts.device_ptr();
                    let mut p_w = s.topk_weights.device_ptr();
                    let mut p_mid = s.moe_mid.device_ptr();
                    let mut p_slot_bf = s.moe_slot_out_bf.device_ptr();
                    // SAFETY: Kernel arguments match `moe_nvfp4_down_tc_prefill_sm120` (10 args).
                    unsafe {
                        let mut args: [*mut c_void; 10] = [
                            (&mut p_du8 as *mut u64).cast(),
                            (&mut p_dsc as *mut u64).cast(),
                            (&mut p_dts as *mut u64).cast(),
                            (&mut p_cnt as *mut u64).cast(),
                            (&mut p_off as *mut u64).cast(),
                            (&mut p_srt as *mut u64).cast(),
                            (&mut p_act as *mut u64).cast(),
                            (&mut p_w as *mut u64).cast(),
                            (&mut p_mid as *mut u64).cast(),
                            (&mut p_slot_bf as *mut u64).cast(),
                        ];
                        launch_pdl_if_supported(
                            tc_dn_fn,
                            (32, max_active, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    }
                }
                {
                    let mut p_slot_bf = s.moe_slot_out_bf.device_ptr();
                    let mut p_sho = s.sh_out.device_ptr();
                    let mut p_shg = s.sh_gate_scalar.device_ptr();
                    let mut p_out = s.block_out.device_ptr();
                    // SAFETY: Kernel arguments match `moe_reduce_8slots_shared_sm120` (5 args).
                    unsafe {
                        let mut args: [*mut c_void; 5] = [
                            (&mut p_slot_bf as *mut u64).cast(),
                            (&mut p_sho as *mut u64).cast(),
                            (&mut p_shg as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        launch_pdl_if_supported(
                            red_fn,
                            (32, b as u32, 1),
                            (64, 1, 1),
                            0,
                            stream,
                            ctx.use_pdl,
                            &mut args,
                        )?;
                    }
                }
            } else {
                {
                    let mut p_src = s.x_in.device_ptr();
                    let mut p_dst = s.x_bf16_tmp.device_ptr();
                    let mut tot = b * HIDDEN_SIZE as i32;
                    // SAFETY: Kernel arguments match `f32_to_bf16_vec`.
                    unsafe {
                        let mut args: [*mut c_void; 3] = [
                            (&mut p_src as *mut u64).cast(),
                            (&mut p_dst as *mut u64).cast(),
                            (&mut tot as *mut i32).cast(),
                        ];
                        k.f32_to_bf16_vec.launch(
                            ((tot as u32).div_ceil(256), 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )?;
                    }
                }

                if b == 1 {
                    let mut p_gu8 = moe.gate_u8.device_ptr();
                    let mut p_gsc = moe.gate_sc.device_ptr();
                    let mut p_gts = moe.gate_ts.device_ptr();
                    let mut p_uu8 = moe.up_u8.device_ptr();
                    let mut p_usc = moe.up_sc.device_ptr();
                    let mut p_uts = moe.up_ts.device_ptr();
                    let mut p_ids = s.topk_ids.device_ptr();
                    let mut p_x = s.x_bf16_tmp.device_ptr();
                    let mut p_mid = s.moe_mid.device_ptr();
                    // SAFETY: Kernel arguments match `moe_nvfp4_gate_up_swiglu_b1` and `*_sm120`.
                    unsafe {
                        let mut args: [*mut c_void; 9] = [
                            (&mut p_gu8 as *mut u64).cast(),
                            (&mut p_gsc as *mut u64).cast(),
                            (&mut p_gts as *mut u64).cast(),
                            (&mut p_uu8 as *mut u64).cast(),
                            (&mut p_usc as *mut u64).cast(),
                            (&mut p_uts as *mut u64).cast(),
                            (&mut p_ids as *mut u64).cast(),
                            (&mut p_x as *mut u64).cast(),
                            (&mut p_mid as *mut u64).cast(),
                        ];
                        if ctx.use_sm120
                            && let Some(ref sm120_fn) = k.moe_nvfp4_gate_up_swiglu_b1_sm120
                        {
                            launch_pdl_if_supported(
                                sm120_fn,
                                (128, 8, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args,
                            )?;
                        } else {
                            k.moe_nvfp4_gate_up_swiglu_b1.launch(
                                (64, 8, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut args,
                            )?;
                        }
                    }
                    let mut p_du8 = moe.down_u8.device_ptr();
                    let mut p_dsc = moe.down_sc.device_ptr();
                    let mut p_dts = moe.down_ts.device_ptr();
                    let mut p_w = s.topk_weights.device_ptr();
                    let mut p_sho = s.sh_out.device_ptr();
                    let mut p_shg = if shared_pre_gated {
                        0u64
                    } else {
                        s.sh_gate_scalar.device_ptr()
                    };
                    let mut p_out = s.block_out.device_ptr();
                    // SAFETY: Kernel arguments match `moe_nvfp4_down_reduce_b1` and `*_sm120`.
                    unsafe {
                        let mut args: [*mut c_void; 9] = [
                            (&mut p_du8 as *mut u64).cast(),
                            (&mut p_dsc as *mut u64).cast(),
                            (&mut p_dts as *mut u64).cast(),
                            (&mut p_ids as *mut u64).cast(),
                            (&mut p_w as *mut u64).cast(),
                            (&mut p_mid as *mut u64).cast(),
                            (&mut p_sho as *mut u64).cast(),
                            (&mut p_shg as *mut u64).cast(),
                            (&mut p_out as *mut u64).cast(),
                        ];
                        if ctx.use_sm120
                            && let Some(ref sm120_fn) = k.moe_nvfp4_down_reduce_b1_sm120
                        {
                            launch_pdl_if_supported(
                                sm120_fn,
                                (512, 1, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args,
                            )?;
                        } else {
                            k.moe_nvfp4_down_reduce_b1.launch(
                                (256, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut args,
                            )?;
                        }
                    }
                } else {
                    let max_active = moe_max_active_experts(b);
                    {
                        let mut p_ids = s.topk_ids.device_ptr();
                        let mut p_cnt = s.expert_counts.device_ptr();
                        let mut p_off = s.expert_offsets.device_ptr();
                        let mut p_srt = s.sorted_tok_slot.device_ptr();
                        let mut p_act = s.active_experts.device_ptr();
                        // SAFETY: Kernel arguments match `moe_group_experts` and `moe_group_experts_sm120`.
                        unsafe {
                            let mut args: [*mut c_void; 6] = [
                                (&mut p_ids as *mut u64).cast(),
                                (&mut p_cnt as *mut u64).cast(),
                                (&mut p_off as *mut u64).cast(),
                                (&mut p_srt as *mut u64).cast(),
                                (&mut p_act as *mut u64).cast(),
                                (&mut b_arg as *mut i32).cast(),
                            ];
                            if ctx.use_sm120
                                && let Some(ref fast_grp) = k.moe_group_experts_sm120
                            {
                                launch_pdl_if_supported(
                                    fast_grp,
                                    (1, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    ctx.use_pdl,
                                    &mut args,
                                )?;
                            } else {
                                k.moe_group_experts.launch(
                                    (1, 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut args,
                                )?;
                            }
                        }
                    }
                    {
                        let mut p_gu8 = moe.gate_u8.device_ptr();
                        let mut p_gsc = moe.gate_sc.device_ptr();
                        let mut p_gts = moe.gate_ts.device_ptr();
                        let mut p_uu8 = moe.up_u8.device_ptr();
                        let mut p_usc = moe.up_sc.device_ptr();
                        let mut p_uts = moe.up_ts.device_ptr();
                        let mut p_cnt = s.expert_counts.device_ptr();
                        let mut p_off = s.expert_offsets.device_ptr();
                        let mut p_srt = s.sorted_tok_slot.device_ptr();
                        let mut p_act = s.active_experts.device_ptr();
                        let mut p_x = s.x_bf16_tmp.device_ptr();
                        let mut p_mid = s.moe_mid.device_ptr();
                        // SAFETY: Kernel arguments match `moe_nvfp4_gate_up_swiglu` and `*_b4_sm120`.
                        unsafe {
                            let mut args: [*mut c_void; 12] = [
                                (&mut p_gu8 as *mut u64).cast(),
                                (&mut p_gsc as *mut u64).cast(),
                                (&mut p_gts as *mut u64).cast(),
                                (&mut p_uu8 as *mut u64).cast(),
                                (&mut p_usc as *mut u64).cast(),
                                (&mut p_uts as *mut u64).cast(),
                                (&mut p_cnt as *mut u64).cast(),
                                (&mut p_off as *mut u64).cast(),
                                (&mut p_srt as *mut u64).cast(),
                                (&mut p_act as *mut u64).cast(),
                                (&mut p_x as *mut u64).cast(),
                                (&mut p_mid as *mut u64).cast(),
                            ];
                            k.moe_nvfp4_gate_up_swiglu.launch(
                                (64, max_active, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut args,
                            )?;
                        }
                    }
                    if use_deterministic_down
                        && let Some(ref det_down_fn) = k.moe_nvfp4_down_reduce_l2_batched_sm120
                    {
                        // V8 Bug #3 fix: replaces `moe_init_shared_out` + 590M-atomicAdd
                        // `moe_nvfp4_down_reduce` during prefill with deterministic zero-atomic
                        // `moe_nvfp4_down_reduce_l2_batched_sm120` (matching BF16 `[B, 8, 512]`
                        // `s.moe_mid` layout produced by `moe_nvfp4_gate_up_swiglu`!).
                        let mut p_du8 = moe.down_u8.device_ptr();
                        let mut p_dsc = moe.down_sc.device_ptr();
                        let mut p_dts = moe.down_ts.device_ptr();
                        let mut p_ids = s.topk_ids.device_ptr();
                        let mut p_w = s.topk_weights.device_ptr();
                        let mut p_mid = s.moe_mid.device_ptr();
                        let mut p_sho = s.sh_out.device_ptr();
                        let mut p_shg = if shared_pre_gated {
                            0u64
                        } else {
                            s.sh_gate_scalar.device_ptr()
                        };
                        let mut p_out = s.block_out.device_ptr();
                        // SAFETY: Kernel arguments match `moe_nvfp4_down_reduce_l2_batched_sm120` (9 args).
                        unsafe {
                            let mut args: [*mut c_void; 9] = [
                                (&mut p_du8 as *mut u64).cast(),
                                (&mut p_dsc as *mut u64).cast(),
                                (&mut p_dts as *mut u64).cast(),
                                (&mut p_ids as *mut u64).cast(),
                                (&mut p_w as *mut u64).cast(),
                                (&mut p_mid as *mut u64).cast(),
                                (&mut p_sho as *mut u64).cast(),
                                (&mut p_shg as *mut u64).cast(),
                                (&mut p_out as *mut u64).cast(),
                            ];
                            launch_pdl_if_supported(
                                det_down_fn,
                                (512, b as u32, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                ctx.use_pdl,
                                &mut args,
                            )?;
                        }
                    } else {
                        {
                            let mut p_sho = s.sh_out.device_ptr();
                            let mut p_shg = s.sh_gate_scalar.device_ptr();
                            let mut p_out = s.block_out.device_ptr();
                            // SAFETY: Kernel arguments match `moe_init_shared_out`.
                            unsafe {
                                let mut args: [*mut c_void; 4] = [
                                    (&mut p_sho as *mut u64).cast(),
                                    (&mut p_shg as *mut u64).cast(),
                                    (&mut p_out as *mut u64).cast(),
                                    (&mut b_arg as *mut i32).cast(),
                                ];
                                k.moe_init_shared_out.launch(
                                    (b as u32, 8, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut args,
                                )?;
                            }
                        }
                        {
                            let mut p_du8 = moe.down_u8.device_ptr();
                            let mut p_dsc = moe.down_sc.device_ptr();
                            let mut p_dts = moe.down_ts.device_ptr();
                            let mut p_cnt = s.expert_counts.device_ptr();
                            let mut p_off = s.expert_offsets.device_ptr();
                            let mut p_srt = s.sorted_tok_slot.device_ptr();
                            let mut p_act = s.active_experts.device_ptr();
                            let mut p_w = s.topk_weights.device_ptr();
                            let mut p_mid = s.moe_mid.device_ptr();
                            let mut p_out = s.block_out.device_ptr();
                            // SAFETY: Kernel arguments match `moe_nvfp4_down_reduce` and `*_b4_sm120`.
                            unsafe {
                                let mut args: [*mut c_void; 10] = [
                                    (&mut p_du8 as *mut u64).cast(),
                                    (&mut p_dsc as *mut u64).cast(),
                                    (&mut p_dts as *mut u64).cast(),
                                    (&mut p_cnt as *mut u64).cast(),
                                    (&mut p_off as *mut u64).cast(),
                                    (&mut p_srt as *mut u64).cast(),
                                    (&mut p_act as *mut u64).cast(),
                                    (&mut p_w as *mut u64).cast(),
                                    (&mut p_mid as *mut u64).cast(),
                                    (&mut p_out as *mut u64).cast(),
                                ];
                                k.moe_nvfp4_down_reduce.launch(
                                    (128, max_active, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut args,
                                )?;
                            }
                        }
                    }
                }
            }
        }
    }

    finish_moe_hc_exit(ctx, layer, exit, s, b, hc_state)
}

/// The MLP block's HC exit (after `s.block_out` holds the MoE output).
pub(in crate::gpu_engine) fn finish_moe_hc_exit(
    ctx: &DenseCtx<'_>,
    layer: &LayerGpu,
    exit: HcExit<'_>,
    s: &ScratchGpu,
    b: i32,
    hc_state: &mut HcPingPongState,
) -> Result<()> {
    match exit {
        HcExit::V7(next_hc, path_b) => {
            launch_hc_inject_rmsnorm_v7(ctx, &layer.mlp_hc, next_hc, s, b, hc_state, path_b)?;
        }
        HcExit::WideV29(next_hc) => {
            launch_hc_inject_rmsnorm_wide_v29(ctx, &layer.mlp_hc, next_hc, s, b, hc_state)?;
        }
        HcExit::Combine => {
            if hc_state.bf16_prefill
                && let (
                    Some(exit_fn),
                    Some(DenseWeight::Bf16 { buf: inject, .. }),
                ) = (
                    ctx.k.fused_hc_inject_combine_bf16_to_f32_v34_sm120.as_ref(),
                    layer.mlp_hc.inject.as_ref(),
                )
            {
                let mut p_inject = inject.device_ptr();
                let mut p_prev_norm = hc_normed_bf16_ptr(s.hc_normed.device_ptr(), s.max_b, hc_state.slot);
                let mut p_bo = s.block_out.device_ptr();
                let mut p_hs_bf16 = s.hc_normed_alt.device_ptr();
                let mut p_hs_f32 = s.hc_streams.device_ptr();
                let mut b_arg = b;
                // SAFETY: Arguments match `fused_hc_inject_combine_bf16_to_f32_v34_sm120` (6 args).
                unsafe {
                    let mut args = kernel_args![
                        p_inject, p_prev_norm, p_bo, p_hs_bf16, p_hs_f32, b_arg
                    ];
                    launch_pdl_if_supported(
                        exit_fn,
                        (4, b as u32, 1),
                        (256, 1, 1),
                        0,
                        ctx.stream,
                        ctx.use_pdl,
                        &mut args,
                    )?;
                }
                hc_state.exit_bf16_prefill();
            } else {
                launch_hc_combine(ctx, &layer.mlp_hc, s, b, hc_state.slot)?;
            }
        }
    }
    debug_assert_eq!(hc_state.streams, HcBufSlot::Primary);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum LmHeadMode {
    Skip,
    LastToken,
    LastTokenGpuTopK { top_k: i32 },
    AllTokens,
}

impl LiveQwen4Engine {

    pub(in crate::gpu_engine) fn dispatch_40_layers(&mut self, step: &ForwardStep<'_>) -> Result<()> {
        let b = step.tokens.len();
        if b == 0 || b > self.max_prefill_chunk {
            bail!(
                "invalid forward batch size {b} (max {})",
                self.max_prefill_chunk
            );
        }
        if (step.start_pos as usize) + b > self.config.max_seq_len {
            bail!(
                "sequence position {} + {} exceeds max_seq_len {}",
                step.start_pos,
                b,
                self.config.max_seq_len
            );
        }
        self.ensure_single_stream_kv_mapped(step.start_pos as usize + b)?;
        let stream = self.backend.raw_stream();
        if stream == self.backend.primary_raw_stream() {
            if b >= 64 {
                // Unpin SSM during prefill so 40K prefill gets the FULL 96 MiB L2
                // (40.5 MiB GDN workspace + 32 MiB MoE block_out fit 100% in L2).
                self.release_single_stream_l2_persist();
            } else {
                // Re-pin Bank 0 (30 MiB on RTX 5090) for single-stream decode/verify,
                // freeing 66 MiB L2 for 36 MiB shortlist + 10 MiB ring KV + KV tail.
                self.restore_single_stream_l2_persist();
            }
            let cur_l2_bytes = match self.active_l2_pin {
                super::DynamicL2PinPlan::PinSsm { bytes }
                | super::DynamicL2PinPlan::PinSharedPrefixKv { bytes }
                    if self.l2_persist_active =>
                {
                    bytes as u64
                }
                _ => 0u64,
            };
            if b >= 64 {
                qwen4_kernels::global_kernel_coverage()
                    .record_l2_persist_prefill_b64(cur_l2_bytes);
            } else if b <= 8 {
                qwen4_kernels::global_kernel_coverage()
                    .record_l2_persist_c1_decode(cur_l2_bytes);
            }
        }
        let b_i32 = b as i32;
        let record_ckpts = step.record_ckpts
            && (2..=MAX_DECODE_BATCH).contains(&b)
            && self.ckpt_bank.is_some();

        // Upload token IDs and 3D mRoPE positions in 1 zero-copy mapped batch.
        let tok_ptr = self.scratch.token_ids.device_ptr();
        let pos_t_ptr = self.scratch.pos_t.device_ptr();
        let pos_h_ptr = self.scratch.pos_h.device_ptr();
        let pos_w_ptr = self.scratch.pos_w.device_ptr();
        self.ctrl_packer.reset();
        self.push_mapped_ctrl_slice(tok_ptr, i32_slice_as_bytes(step.tokens), stream)?;
        self.push_mapped_ctrl_slice(pos_t_ptr, i32_slice_as_bytes(step.pos_t), stream)?;
        self.push_mapped_ctrl_slice(pos_h_ptr, i32_slice_as_bytes(step.pos_h), stream)?;
        self.push_mapped_ctrl_slice(pos_w_ptr, i32_slice_as_bytes(step.pos_w), stream)?;
        self.flush_mapped_ctrl_slices(stream)?;

        // Prepare SSD Engram history slices and fire async NVMe prefetch BEFORE Layer 0!
        let engram_histories: Vec<&[i32]> =
            if self.ssd_engram.is_some() && self.ple_layer1.is_some() {
                let h: Vec<&[i32]> = (0..b)
                    .map(|t| &step.engram_history[..step.engram_prefix_len + t + 1])
                    .collect();
                if let Some(ref rt) = self.ssd_engram {
                    let (prefetch, _) = self.engram_lookup_io(b);
                    prefetch_engram_rows(rt, prefetch, &h);
                }
                h
            } else {
                Vec::new()
            };

        // Verify-begin stamp; on prefill it is overwritten by the first decode forward of the
        // round, since only verify-end closes a round.
        self.launch_verify_begin_stamp()?;
        // `QWEN4_PROFILE_PREFILL_LAYERS`: held locally for the chunk (the layer contexts
        // borrow it while `self` stays mutable), put back after the log line.
        let prefill_prof = if b >= PREFILL_PROFILE_MIN_ROWS {
            self.prefill_layer_prof.take()
        } else {
            None
        };
        if let Some(p) = &prefill_prof {
            p.edges.record(PREFILL_EV_START, stream)?;
        }
        // 1. Embedding -> 4 HC streams (with multimodal splice when image tokens are present).
        let mut p_emb = self.embed_tokens.device_ptr();
        let mut p_tok = self.scratch.token_ids.device_ptr();
        let mut p_hc = self.scratch.hc_streams.device_ptr();
        let mut b_arg = b_i32;
        if let Some(slots) = step.mm_slots {
            self.mem_ops.memcpy_htod_async(
                self.scratch.mm_slot_for_tok.device_ptr(),
                i32_slice_as_bytes(slots),
                stream,
            )?;
            let mut p_mm = step.mm_embeds_ptr;
            let mut p_slot = self.scratch.mm_slot_for_tok.device_ptr();
            // SAFETY: Kernel arguments match `embed_tokens_with_mm_to_hc4`.
            unsafe {
                let mut args: [*mut c_void; 6] = [
                    (&mut p_emb as *mut u64).cast(),
                    (&mut p_tok as *mut u64).cast(),
                    (&mut p_mm as *mut u64).cast(),
                    (&mut p_slot as *mut u64).cast(),
                    (&mut p_hc as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.embed_tokens_with_mm_to_hc4.launch(
                    (b as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        } else {
            // SAFETY: Kernel arguments match `embed_tokens_to_hc4`.
            unsafe {
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut u64).cast(),
                    (&mut p_tok as *mut u64).cast(),
                    (&mut p_hc as *mut u64).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                self.kernels.embed_tokens_to_hc4.launch(
                    (b as u32, 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        // QSA indexer for prefill chunks AND long-context single-stream decode (`pos >= 8192`)
        // contiguous with the indexed keys: positions upload, then `Some(sparse)` for the
        // full-attention layers.
        let qsa_multimodal = self.wave3c.qsa_multimodal;
        let qsa_min_len = self.wave3c.qsa_prefill_min_len;
        let qsa_decode_min_pos = self.wave3c.qsa_decode_min_pos;
        let qsa_sparse = match self.wave3c.qsa.as_mut() {
            Some(q) if qsa_chunk_eligible(qsa_multimodal, step.mm_slots.is_some()) => {
                let start = step.start_pos as usize;
                let plan = if b <= MAX_DECODE_BATCH {
                    qsa_decode_plan(q.valid_len, start, b, q.max_tokens, qsa_decode_min_pos)
                } else {
                    qsa_forward_plan_at(q.valid_len, start, b, q.max_tokens, qsa_min_len)
                };
                if plan.is_some() {
                    q.ensure_mapped(start + b, b > MAX_DECODE_BATCH, b)?;
                    let positions = qsa_chunk_positions(step.start_pos, b_i32);
                    self.mem_ops.memcpy_htod_async(
                        q.positions.device_ptr(),
                        i32_slice_as_bytes(&positions),
                        stream,
                    )?;
                    q.valid_len = start + b;
                }
                plan
            }
            _ => None,
        };

        if let Some(p) = &prefill_prof {
            p.edges.record(PREFILL_EV_AFTER_EMBED, stream)?;
            p.layers.start(stream)?;
        }
        let layer_prof = prefill_prof.as_ref().map(|p| &p.layers);

        // 2. + 3. Piecewise prefill CUDA graphs for fixed chunk buckets (`128 / 256 / 512 / 1024`):
        // captures Layer 0 and every inter-attention segment (post-attn + 3 linear GDN layers +
        // next pre-attn) while executing only the dynamic-`start_pos` full-attention cores and
        // host Engram upload eagerly.
        let mut hc_state = HcPingPongState::primary();
        let ple_active = self.ssd_engram.is_some() && self.ple_layer1.is_some();
        // Fuse Layer 39 exit into `final_hc` ONLY when `final_hc` runs with the same batch `b`
        // (`AllTokens` or `LastToken && b == 1`); for `LastToken && b > 1`, we run `final_hc`
        // with `b = 1` on only the last token!
        let fuse_into_final_hc = matches!(step.lm_head_mode, LmHeadMode::AllTokens)
            || (matches!(
                step.lm_head_mode,
                LmHeadMode::LastToken | LmHeadMode::LastTokenGpuTopK { .. }
            ) && b == 1);
        let enter_bf16_hc = should_enter_v34_bf16_hc_after_layer0(
            self.use_sm120,
            b_i32,
            self.kernels.has_v34_bf16_hc_prefill(),
            fuse_into_final_hc,
            self.layers.len() > 1,
            self.layers.len() > 1
                && hc_wide_v29_ok(&self.dense_ctx(), &self.layers[1].attn_hc, b_i32),
        );
        let layer0_next_hc = if should_skip_layer0_next_hc(ple_active, enter_bf16_hc) {
            None
        } else {
            Some(&self.layers[1].attn_hc)
        };
        let piecewise_key = piecewise_prefill_graph_bucket(b)
            .filter(|_| {
                self.use_cuda_graphs
                    && step.mm_slots.is_none()
                    && qsa_sparse.is_none()
                    && !record_ckpts
                    && prefill_prof.is_none()
            })
            .map(|bucket| (bucket, ple_active, fuse_into_final_hc));

        if let Some(pkey) = piecewise_key
            && self.prefill_graphs.contains_key(&pkey)
        {
            // Replay captured piecewise prefill graph: 11 graph launches + 10 eager attn cores.
            {
                let pg = self.prefill_graphs.get(&pkey).expect("checked");
                pg.layer0.launch_on(&self.backend)?;
                hc_state = pg.hc_after_l0;
            }
            if ple_active {
                self.upload_engram_rows(&engram_histories)?;
                if let Some(ref ple) = self.ple_layer1 {
                    let ctx = self.dense_ctx();
                    dispatch_ple_engram_layer1(&ctx, ple, &self.scratch, b_i32)?;
                }
            }
            let mut piece_idx = 0usize;
            for l in 1..self.layers.len() {
                if let AttnGpu::Full(ref fa) = self.layers[l].attn {
                    {
                        let pg = self.prefill_graphs.get(&pkey).expect("checked");
                        let (ref g, next_hc_state) = pg.pieces[piece_idx];
                        g.launch_on(&self.backend)?;
                        hc_state = next_hc_state;
                    }
                    piece_idx += 1;
                    let ctx = self.dense_ctx();
                    dispatch_full_attn_core(
                        &ctx,
                        fa,
                        &self.scratch,
                        (
                            self.scratch.pos_t.device_ptr(),
                            self.scratch.pos_h.device_ptr(),
                            self.scratch.pos_w.device_ptr(),
                        ),
                        0,
                        b_i32,
                        step.start_pos,
                    )?;
                }
            }
            if let Some((g, next_hc_state)) = self
                .prefill_graphs
                .get(&pkey)
                .and_then(|pg| pg.final_post.as_ref())
            {
                g.launch_on(&self.backend)?;
                hc_state = *next_hc_state;
            }
        } else if let Some(pkey) = piecewise_key
            && self.prefill_graph_warmed.contains(&pkey)
            && !self.prefill_graph_failures.is_disabled(&pkey)
        {
            debug_assert_eq!(self.active_ssm_bank, 0);
            // 2nd call for this bucket: capture piecewise prefill graphs cleanly.
            let mut capture_ok = true;
            let mut cap_l0: Option<CapturedGraph> = None;
            let l0_hc_in = hc_state;
            let mut hc_after_l0 = hc_state;
            let l0_res = match self.backend.begin_graph_capture() {
                Ok(()) => {
                    let ctx = self.dense_ctx();
                    dispatch_layer(
                        &ctx,
                        &self.layers[0],
                        layer0_next_hc,
                        &self.scratch,
                        (b_i32, step.start_pos),
                        None,
                        &mut hc_state,
                    )
                }
                Err(err) => Err(anyhow!("begin graph capture: {err}")),
            };
            match (l0_res, self.backend.end_graph_capture()) {
                (Ok(()), Ok(g)) => {
                    g.launch_on(&self.backend)?;
                    hc_after_l0 = hc_state;
                    cap_l0 = Some(g);
                }
                (r, g) => {
                    capture_ok = false;
                    hc_state = l0_hc_in;
                    warn!(
                        b,
                        capture = ?r.err(),
                        instantiate = ?g.err(),
                        "piecewise prefill Layer 0 graph capture failed; running eager"
                    );
                    let ctx = self.dense_ctx();
                    dispatch_layer(
                        &ctx,
                        &self.layers[0],
                        layer0_next_hc,
                        &self.scratch,
                        (b_i32, step.start_pos),
                        None,
                        &mut hc_state,
                    )?;
                }
            }
            if ple_active {
                self.upload_engram_rows(&engram_histories)?;
                if let Some(ref ple) = self.ple_layer1 {
                    let ctx = self.dense_ctx();
                    dispatch_ple_engram_layer1(&ctx, ple, &self.scratch, b_i32)?;
                }
            }
            let mut pieces: Vec<(CapturedGraph, HcPingPongState)> = Vec::new();
            let mut final_post: Option<(CapturedGraph, HcPingPongState)> = None;
            let mut prev_full: Option<usize> = None;
            let mut seg_start = 1usize;
            for l in 1..self.layers.len() {
                if let AttnGpu::Full(ref fa) = self.layers[l].attn {
                    if capture_ok {
                        let seg_hc_in = hc_state;
                        let seg_res = match self.backend.begin_graph_capture() {
                            Ok(()) => {
                                let ctx = self.dense_ctx();
                                let mut r = Ok(());
                                if prev_full.is_none()
                                    && enter_bf16_hc
                                    && !hc_state.next_norm_down_done
                                {
                                    r = launch_enter_bf16_hc_prefill(
                                        &ctx,
                                        &self.layers[1].attn_hc,
                                        &self.scratch,
                                        b_i32,
                                        &mut hc_state,
                                    )
                                    .map(|_| ());
                                }
                                if let Some(pf) = prev_full {
                                    let pf_next = Some(&self.layers[pf + 1].attn_hc);
                                    r = dispatch_full_layer_post_attn(
                                        &ctx,
                                        &self.layers[pf],
                                        pf_next,
                                        &self.scratch,
                                        None,
                                        b_i32,
                                        &mut hc_state,
                                    );
                                }
                                if r.is_ok() {
                                    for ml in seg_start..l {
                                        let next_hc = Some(&self.layers[ml + 1].attn_hc);
                                        r = dispatch_layer(
                                            &ctx,
                                            &self.layers[ml],
                                            next_hc,
                                            &self.scratch,
                                            (b_i32, 0),
                                            None,
                                            &mut hc_state,
                                        );
                                        if r.is_err() {
                                            break;
                                        }
                                    }
                                }
                                if r.is_ok() {
                                    r = dispatch_full_layer_pre_attn(
                                        &ctx,
                                        &self.layers[l],
                                        &self.scratch,
                                        b_i32,
                                        &mut hc_state,
                                    )
                                    .map(|_| ());
                                }
                                r
                            }
                            Err(err) => Err(anyhow!("begin graph capture: {err}")),
                        };
                        match (seg_res, self.backend.end_graph_capture()) {
                            (Ok(()), Ok(g)) => {
                                g.launch_on(&self.backend)?;
                                pieces.push((g, hc_state));
                            }
                            _ => {
                                capture_ok = false;
                                hc_state = seg_hc_in;
                                let ctx = self.dense_ctx();
                                if prev_full.is_none()
                                    && enter_bf16_hc
                                    && !hc_state.next_norm_down_done
                                {
                                    launch_enter_bf16_hc_prefill(
                                        &ctx,
                                        &self.layers[1].attn_hc,
                                        &self.scratch,
                                        b_i32,
                                        &mut hc_state,
                                    )?;
                                }
                                if let Some(pf) = prev_full {
                                    let pf_next = Some(&self.layers[pf + 1].attn_hc);
                                    dispatch_full_layer_post_attn(
                                        &ctx,
                                        &self.layers[pf],
                                        pf_next,
                                        &self.scratch,
                                        None,
                                        b_i32,
                                        &mut hc_state,
                                    )?;
                                }
                                for ml in seg_start..l {
                                    let next_hc = Some(&self.layers[ml + 1].attn_hc);
                                    dispatch_layer(
                                        &ctx,
                                        &self.layers[ml],
                                        next_hc,
                                        &self.scratch,
                                        (b_i32, step.start_pos),
                                        None,
                                        &mut hc_state,
                                    )?;
                                }
                                let _ = dispatch_full_layer_pre_attn(
                                    &ctx,
                                    &self.layers[l],
                                    &self.scratch,
                                    b_i32,
                                    &mut hc_state,
                                )?;
                            }
                        }
                    } else {
                        let ctx = self.dense_ctx();
                        if prev_full.is_none()
                            && enter_bf16_hc
                            && !hc_state.next_norm_down_done
                        {
                            launch_enter_bf16_hc_prefill(
                                &ctx,
                                &self.layers[1].attn_hc,
                                &self.scratch,
                                b_i32,
                                &mut hc_state,
                            )?;
                        }
                        if let Some(pf) = prev_full {
                            let pf_next = Some(&self.layers[pf + 1].attn_hc);
                            dispatch_full_layer_post_attn(
                                &ctx,
                                &self.layers[pf],
                                pf_next,
                                &self.scratch,
                                None,
                                b_i32,
                                &mut hc_state,
                            )?;
                        }
                        for ml in seg_start..l {
                            let next_hc = Some(&self.layers[ml + 1].attn_hc);
                            dispatch_layer(
                                &ctx,
                                &self.layers[ml],
                                next_hc,
                                &self.scratch,
                                (b_i32, step.start_pos),
                                None,
                                &mut hc_state,
                            )?;
                        }
                        let _ = dispatch_full_layer_pre_attn(
                            &ctx,
                            &self.layers[l],
                            &self.scratch,
                            b_i32,
                            &mut hc_state,
                        )?;
                    }
                    let ctx = self.dense_ctx();
                    dispatch_full_attn_core(
                        &ctx,
                        fa,
                        &self.scratch,
                        (
                            self.scratch.pos_t.device_ptr(),
                            self.scratch.pos_h.device_ptr(),
                            self.scratch.pos_w.device_ptr(),
                        ),
                        0,
                        b_i32,
                        step.start_pos,
                    )?;
                    prev_full = Some(l);
                    seg_start = l + 1;
                }
            }
            // Trailing post-attn + any trailing linear layers after the final full-attention layer.
            if prev_full.is_some() || seg_start < self.layers.len() {
                let tail_hc_in = hc_state;
                let run_tail = |engine: &Self, hc: &mut HcPingPongState| -> Result<()> {
                    let ctx = engine.dense_ctx();
                    if prev_full.is_none() && enter_bf16_hc && !hc.next_norm_down_done {
                        launch_enter_bf16_hc_prefill(
                            &ctx,
                            &engine.layers[1].attn_hc,
                            &engine.scratch,
                            b_i32,
                            hc,
                        )?;
                    }
                    if let Some(pf) = prev_full {
                        let pf_next = if pf + 1 < engine.layers.len() {
                            Some(&engine.layers[pf + 1].attn_hc)
                        } else if fuse_into_final_hc {
                            Some(&engine.final_hc)
                        } else {
                            None
                        };
                        dispatch_full_layer_post_attn(
                            &ctx,
                            &engine.layers[pf],
                            pf_next,
                            &engine.scratch,
                            None,
                            b_i32,
                            hc,
                        )?;
                    }
                    for ml in seg_start..engine.layers.len() {
                        let next_hc = if ml + 1 < engine.layers.len() {
                            Some(&engine.layers[ml + 1].attn_hc)
                        } else if fuse_into_final_hc {
                            Some(&engine.final_hc)
                        } else {
                            None
                        };
                        dispatch_layer(
                            &ctx,
                            &engine.layers[ml],
                            next_hc,
                            &engine.scratch,
                            (b_i32, 0),
                            None,
                            hc,
                        )?;
                    }
                    Ok(())
                };
                if capture_ok {
                    let tail_res = match self.backend.begin_graph_capture() {
                        Ok(()) => run_tail(self, &mut hc_state),
                        Err(err) => Err(anyhow!("begin graph capture: {err}")),
                    };
                    match (tail_res, self.backend.end_graph_capture()) {
                        (Ok(()), Ok(g)) => {
                            g.launch_on(&self.backend)?;
                            final_post = Some((g, hc_state));
                        }
                        _ => {
                            capture_ok = false;
                            hc_state = tail_hc_in;
                            run_tail(self, &mut hc_state)?;
                        }
                    }
                } else {
                    run_tail(self, &mut hc_state)?;
                }
            }
            if capture_ok && let Some(layer0) = cap_l0 {
                self.prefill_graphs.insert(
                    pkey,
                    PiecewisePrefillGraph {
                        layer0,
                        hc_after_l0,
                        pieces,
                        final_post,
                    },
                );
            } else {
                self.prefill_graph_failures.record_failure(pkey);
            }
        } else {
            // Eager path (also warms cuBLASLt plans on the 1st call for a piecewise bucket).
            if let Some(pkey) = piecewise_key {
                self.prefill_graph_warmed.insert(pkey);
            }
            let ctx = DenseCtx { layer_prof, ..self.dense_ctx() };
            dispatch_layer(
                &ctx,
                &self.layers[0],
                layer0_next_hc,
                &self.scratch,
                (b_i32, step.start_pos),
                self.linear_ckpt_ctx(0, self.active_ssm_bank, record_ckpts),
                &mut hc_state,
            )?;

            // Overlap SSD Engram lookup + HtoD upload right before Layer 1.
            if let Some(p) = &prefill_prof {
                p.edges.record(PREFILL_EV_BEFORE_PLE, stream)?;
            }
            if self.ssd_engram.is_some() && self.ple_layer1.is_some() {
                debug_assert!(!hc_state.next_norm_down_done);
                self.upload_engram_rows(&engram_histories)?;
                if let Some(ref ple) = self.ple_layer1 {
                    let ctx = self.dense_ctx();
                    dispatch_ple_engram_layer1(&ctx, ple, &self.scratch, b_i32)?;
                }
            }
            if let Some(p) = &prefill_prof {
                p.edges.record(PREFILL_EV_AFTER_PLE, stream)?;
            }

            // 3. Layers 1..40 (full-attention layers carry the QSA indexer when it runs).
            // Upgrade 1: for large prefill chunks (b >= 128), enter BF16 HC mode right after
            // Layer 1 PLE so all 78 remaining HC boundaries move 2.25x fewer bytes on GB10.
            let ctx = DenseCtx { layer_prof, ..self.dense_ctx() };
            if enter_bf16_hc && !hc_state.next_norm_down_done {
                launch_enter_bf16_hc_prefill(
                    &ctx,
                    &self.layers[1].attn_hc,
                    &self.scratch,
                    b_i32,
                    &mut hc_state,
                )?;
            }
            let mut full_idx = 0usize;
            for l in 1..self.layers.len() {
                let next_hc = if l + 1 < self.layers.len() {
                    Some(&self.layers[l + 1].attn_hc)
                } else if fuse_into_final_hc {
                    Some(&self.final_hc)
                } else {
                    None
                };
                let qsa_ctx;
                let layer_ctx = match (&self.layers[l].attn, qsa_sparse, self.wave3c.qsa.as_ref()) {
                    (AttnGpu::Full(_), Some(sparse), Some(qsa)) => {
                        qsa_ctx = DenseCtx {
                            qsa: Some(qsa.layer_ctx(full_idx, sparse)),
                            layer_prof,
                            ..self.dense_ctx()
                        };
                        &qsa_ctx
                    }
                    _ => &ctx,
                };
                if matches!(self.layers[l].attn, AttnGpu::Full(_)) {
                    full_idx += 1;
                }
                dispatch_layer(
                    layer_ctx,
                    &self.layers[l],
                    next_hc,
                    &self.scratch,
                    (b_i32, step.start_pos),
                    self.linear_ckpt_ctx(l, self.active_ssm_bank, record_ckpts),
                    &mut hc_state,
                )?;
            }
        }
        debug_assert!(!hc_state.bf16_prefill);
        if let Some(p) = &prefill_prof {
            p.edges.record(PREFILL_EV_AFTER_LAYERS, stream)?;
        }
        // The final HC mix + `lm_head` are billed to `lmhead_ms`, not to layer stages.
        let ctx = self.dense_ctx();

        // 4. Optional Final HC mixer + lm_head (leaves `scratch.hc_streams` intact for MTP!).
        match step.lm_head_mode {
            LmHeadMode::Skip => {}
            LmHeadMode::LastToken => {
                let last_hc =
                    self.scratch.hc_streams.device_ptr() + ((b - 1) * HC_STREAM_BYTES) as u64;
                let final_x_fp16 = launch_hc_mix_at(
                    &ctx,
                    &self.final_hc,
                    &self.scratch,
                    last_hc,
                    1,
                    &mut hc_state,
                )?;
                launch_dense_with_fp16x(
                    &ctx,
                    &self.lm_head,
                    self.scratch.x_in.device_ptr(),
                    final_x_fp16,
                    self.scratch.logits.device_ptr(),
                    1,
                )?;
            }
            LmHeadMode::LastTokenGpuTopK { top_k } => {
                let last_hc =
                    self.scratch.hc_streams.device_ptr() + ((b - 1) * HC_STREAM_BYTES) as u64;
                let final_x_fp16 = launch_hc_mix_at(
                    &ctx,
                    &self.final_hc,
                    &self.scratch,
                    last_hc,
                    1,
                    &mut hc_state,
                )?;
                let ok = dispatch_fused_lmhead_topk(
                    &ctx,
                    &self.lm_head,
                    &self.scratch,
                    (self.scratch.x_in.device_ptr(), final_x_fp16),
                    1,
                    top_k,
                )?;
                if !ok {
                    bail!("LastTokenGpuTopK requires NVFP4 lm_head + V8 topk kernels");
                }
                dispatch_topk_softmax_filter_reduce(
                    &ctx,
                    &self.scratch,
                    ctx.sm_grid.full_lmhead_partials,
                    top_k,
                    0,
                    (
                        self.scratch.target_topk_ids.device_ptr(),
                        self.scratch.target_topk_probs.device_ptr(),
                        self.scratch.target_topk_lens.device_ptr(),
                        self.scratch.argmax_out_ids.device_ptr(),
                    ),
                    1,
                )?;
            }
            LmHeadMode::AllTokens => {
                if b > MAX_DECODE_BATCH {
                    bail!("AllTokens lm_head supports B <= {MAX_DECODE_BATCH}, got {b}");
                }
                let final_x_fp16 =
                    launch_hc_mix(&ctx, &self.final_hc, &self.scratch, b_i32, &mut hc_state)?;
                launch_dense_with_fp16x(
                    &ctx,
                    &self.lm_head,
                    self.scratch.x_in.device_ptr(),
                    final_x_fp16,
                    self.scratch.logits.device_ptr(),
                    b_i32,
                )?;
            }
        }
        debug_assert!(!hc_state.next_norm_down_done);
        if let Some(p) = prefill_prof {
            p.edges.record(PREFILL_EV_AFTER_LMHEAD, stream)?;
            self.backend.synchronize()?;
            info!(
                b,
                start_pos = step.start_pos,
                "prefill layer profile (GPU ms, 40 layers): {}",
                p.line()?
            );
            self.prefill_layer_prof = Some(p);
        }

        Ok(())
    }
}
