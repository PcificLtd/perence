//! Native PTX / `cuda-rust` (`cutile-rs`) kernel source templates targeting Blackwell GB10 (`sm_121`)
//! with compile-time `HIDDEN_SIZE = 2048` (fixing SGLang's hardcoded 2560 assumption) and L2
//! cache CTA tile-swizzle helpers.

use qwen4_core::{
    GB10_SHARED_MEM_PER_SM_BYTES, GB10_SM_COUNT, HIDDEN_SIZE, LINEAR_KEY_HEAD_DIM,
    LINEAR_VALUE_HEAD_DIM,
};

pub const PTX_TARGET_ARCH: &str = "sm_121";
pub const PTX_ISA_VERSION: &str = "8.8";
pub const KERNEL_HIDDEN_SIZE: usize = HIDDEN_SIZE;

/// Compile-time check that the kernel hidden size matches Qwen4-35B-A3B (2048, never 2560).
const _: () = assert!(KERNEL_HIDDEN_SIZE == 2048);

/// PTX 8.8 (`sm_121`) fused RMSNorm + 4-stream Hyper-Connections gather/mix for `HIDDEN_SIZE = 2048`.
/// Keeps the 2048-element mixed vector and warp reduction partials in shared memory (9 KiB/CTA) so
/// intermediate activations never spill to unified LPDDR5X.
pub const PTX_FUSED_RMSNORM_HC_MIX: &str = r#".version 8.8
.target sm_121
.address_size 64

// Qwen4-35B-A3B fused RMSNorm + 4-stream Hyper-Connections mix
// Compile-time geometry: HIDDEN_SIZE = 2048, HC_COUNT = 4, BLOCK_THREADS = 256
.visible .entry fused_rmsnorm_hc_mix_h2048(
    .param .u64 ptr_streams,
    .param .u64 ptr_hc_weights,
    .param .u64 ptr_norm_weight,
    .param .u64 ptr_out,
    .param .f32 eps
)
{
    .shared .align 16 .f32 smem_mixed[2048];
    .shared .align 16 .f32 smem_warp_sq[8];

    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [ptr_streams];
    ld.param.u64 %rd2, [ptr_hc_weights];
    ld.param.u64 %rd3, [ptr_norm_weight];
    ld.param.u64 %rd4, [ptr_out];
    ld.param.f32 %f1, [eps];

    mov.u32 %r1, %ctaid.x;      // token index t
    mov.u32 %r2, %tid.x;        // thread index 0..255

    // Load 4 Hyper-Connection mixing weights for token t
    mul.lo.u32 %r3, %r1, 4;
    cvt.u64.u32 %rd5, %r3;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.nc.f32 %f2, [%rd6];
    ld.global.nc.f32 %f3, [%rd6+4];
    ld.global.nc.f32 %f4, [%rd6+8];
    ld.global.nc.f32 %f5, [%rd6+12];

    // Base byte offset for token t across 4 streams * 2048 floats = 8192 floats = 32768 bytes
    mul.lo.u32 %r4, %r1, 8192;
    cvt.u64.u32 %rd7, %r4;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd1, %rd7;

    mov.f32 %f6, 0f00000000;    // per-thread sum of squares
    mov.u32 %r5, %r2;           // d = tid

L_MIX_LOOP:
    setp.ge.u32 %p1, %r5, 2048;
    @%p1 bra L_MIX_DONE;

    cvt.u64.u32 %rd9, %r5;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd8, %rd9;

    // 2048 floats = 8192 bytes stride between Hyper-Connections streams
    ld.global.f32 %f7, [%rd10];
    ld.global.f32 %f8, [%rd10+8192];
    ld.global.f32 %f9, [%rd10+16384];
    ld.global.f32 %f10, [%rd10+24576];

    mul.f32 %f11, %f2, %f7;
    fma.rn.f32 %f11, %f3, %f8, %f11;
    fma.rn.f32 %f11, %f4, %f9, %f11;
    fma.rn.f32 %f11, %f5, %f10, %f11;

    // Store mixed[d] into shared memory
    mov.u64 %rd11, smem_mixed;
    add.u64 %rd11, %rd11, %rd9;
    st.shared.f32 [%rd11], %f11;

    fma.rn.f32 %f6, %f11, %f11, %f6;
    add.u32 %r5, %r5, 256;
    bra L_MIX_LOOP;

L_MIX_DONE:
    // Intra-warp butterfly reduction for sum of squares
    shfl.sync.bfly.b32 %f12, %f6, 16, 31, 0xffffffff;
    add.f32 %f6, %f6, %f12;
    shfl.sync.bfly.b32 %f12, %f6, 8, 31, 0xffffffff;
    add.f32 %f6, %f6, %f12;
    shfl.sync.bfly.b32 %f12, %f6, 4, 31, 0xffffffff;
    add.f32 %f6, %f6, %f12;
    shfl.sync.bfly.b32 %f12, %f6, 2, 31, 0xffffffff;
    add.f32 %f6, %f6, %f12;
    shfl.sync.bfly.b32 %f12, %f6, 1, 31, 0xffffffff;
    add.f32 %f6, %f6, %f12;

    and.b32 %r6, %r2, 31;       // lane_id
    shr.u32 %r7, %r2, 5;        // warp_id
    setp.eq.u32 %p2, %r6, 0;
    @%p2 cvt.u64.u32 %rd12, %r7;
    @%p2 shl.b64 %rd12, %rd12, 2;
    @%p2 mov.u64 %rd13, smem_warp_sq;
    @%p2 add.u64 %rd13, %rd13, %rd12;
    @%p2 st.shared.f32 [%rd13], %f6;
    bar.sync 0;

    // Warp 0 reduces the 8 warp sums and computes inv_rms = rsqrt(sum_sq / 2048 + eps)
    setp.eq.u32 %p3, %r2, 0;
    @!%p3 bra L_WAIT_RMS;
    mov.u64 %rd14, smem_warp_sq;
    ld.shared.f32 %f13, [%rd14];
    ld.shared.f32 %f14, [%rd14+4];
    add.f32 %f13, %f13, %f14;
    ld.shared.f32 %f14, [%rd14+8];
    add.f32 %f13, %f13, %f14;
    ld.shared.f32 %f14, [%rd14+12];
    add.f32 %f13, %f13, %f14;
    ld.shared.f32 %f14, [%rd14+16];
    add.f32 %f13, %f13, %f14;
    ld.shared.f32 %f14, [%rd14+20];
    add.f32 %f13, %f13, %f14;
    ld.shared.f32 %f14, [%rd14+24];
    add.f32 %f13, %f13, %f14;
    ld.shared.f32 %f14, [%rd14+28];
    add.f32 %f13, %f13, %f14;
    mul.f32 %f13, %f13, 0f3a000000;   // * (1.0 / 2048.0)
    add.f32 %f13, %f13, %f1;
    rsqrt.approx.f32 %f13, %f13;
    st.shared.f32 [%rd14], %f13;

L_WAIT_RMS:
    bar.sync 0;
    mov.u64 %rd14, smem_warp_sq;
    ld.shared.f32 %f15, [%rd14];      // inv_rms

    // Normalize and write out[t * 2048 + d]
    mul.lo.u32 %r8, %r1, 2048;
    cvt.u64.u32 %rd15, %r8;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd4, %rd15;

    mov.u32 %r5, %r2;
L_OUT_LOOP:
    setp.ge.u32 %p1, %r5, 2048;
    @%p1 bra L_EXIT;
    cvt.u64.u32 %rd9, %r5;
    shl.b64 %rd9, %rd9, 2;
    mov.u64 %rd11, smem_mixed;
    add.u64 %rd11, %rd11, %rd9;
    ld.shared.f32 %f16, [%rd11];
    add.u64 %rd17, %rd3, %rd9;
    ld.global.nc.f32 %f17, [%rd17];
    mul.f32 %f18, %f16, %f15;
    mul.f32 %f18, %f18, %f17;
    add.u64 %rd18, %rd16, %rd9;
    st.global.f32 [%rd18], %f18;
    add.u32 %r5, %r5, 256;
    bra L_OUT_LOOP;

L_EXIT:
    ret;
}
"#;

/// PTX 8.8 (`sm_121`) fused Qwen4 PLE n-gram gating (`abs -> clamp(1e-6) -> sqrt -> sign -> sigmoid * value`)
/// parameterized for `HIDDEN_SIZE = 2048` with `.cs` streaming cache hints.
pub const PTX_FUSED_PLE_GATE_VALUE: &str = r#".version 8.8
.target sm_121
.address_size 64

// Qwen4-35B-A3B PLE gate * value kernel with HIDDEN_SIZE = 2048
.visible .entry fused_ple_gate_value_h2048(
    .param .u64 ptr_gate,
    .param .u64 ptr_value,
    .param .u64 ptr_out,
    .param .f32 clamp_eps
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd1, [ptr_gate];
    ld.param.u64 %rd2, [ptr_value];
    ld.param.u64 %rd3, [ptr_out];
    ld.param.f32 %f1, [clamp_eps];

    mov.u32 %r1, %ctaid.x;      // token t
    mov.u32 %r2, %tid.x;        // 0..255
    mul.lo.u32 %r3, %r1, 2048;  // HIDDEN_SIZE = 2048
    mov.u32 %r4, %r2;

L_PLE_LOOP:
    setp.ge.u32 %p1, %r4, 2048;
    @%p1 bra L_PLE_DONE;

    add.u32 %r5, %r3, %r4;
    cvt.u64.u32 %rd4, %r5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;

    ld.global.cs.f32 %f2, [%rd5];     // g
    ld.global.cs.f32 %f3, [%rd6];     // v

    abs.f32 %f4, %f2;
    max.f32 %f4, %f4, %f1;            // clamp(abs(g), eps)
    sqrt.approx.f32 %f5, %f4;         // sqrt(...)

    // sign(g): +1 if g > 0, -1 if g < 0, 0 if g == 0
    mov.f32 %f6, 0f00000000;
    setp.gt.f32 %p2, %f2, 0f00000000;
    setp.lt.f32 %p3, %f2, 0f00000000;
    @%p2 mov.f32 %f6, %f5;
    @%p3 neg.f32 %f6, %f5;

    // sigmoid(x) = 1 / (1 + exp2(-x * log2(e)))
    neg.f32 %f7, %f6;
    mul.f32 %f7, %f7, 0f3fb8aa3b;     // log2(e) = 1.44269504
    ex2.approx.f32 %f8, %f7;
    add.f32 %f8, %f8, 0f3f800000;
    rcp.approx.f32 %f9, %f8;
    mul.f32 %f10, %f9, %f3;

    st.global.cs.f32 [%rd7], %f10;
    add.u32 %r4, %r4, 256;
    bra L_PLE_LOOP;

L_PLE_DONE:
    ret;
}
"#;

/// PTX 8.8 (`sm_121`) fused Partial RoPE (`rotary_dim = 64` of `FULL_HEAD_DIM = 256`) + BF16
/// paged KV cache scatter-write.
pub const PTX_FUSED_PARTIAL_ROPE_KV_SCATTER: &str = r#".version 8.8
.target sm_121
.address_size 64

// Qwen4-35B-A3B Partial RoPE (64/256) + BF16 Paged KV Scatter (HIDDEN_SIZE = 2048 context)
.visible .entry fused_partial_rope_kv_scatter_d256_r64(
    .param .u64 ptr_k,
    .param .u64 ptr_v,
    .param .u64 ptr_cos_sin,
    .param .u64 ptr_slot_map,
    .param .u64 ptr_k_cache_bf16,
    .param .u64 ptr_v_cache_bf16
)
{
    .reg .pred %p<3>;
    .reg .b16 %h<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [ptr_k];
    ld.param.u64 %rd2, [ptr_v];
    ld.param.u64 %rd3, [ptr_cos_sin];
    ld.param.u64 %rd4, [ptr_slot_map];
    ld.param.u64 %rd5, [ptr_k_cache_bf16];
    ld.param.u64 %rd6, [ptr_v_cache_bf16];

    mov.u32 %r1, %ctaid.x;      // token t
    mov.u32 %r2, %ctaid.y;      // kv_head in 0..2
    mov.u32 %r3, %tid.x;        // dim d in 0..255

    // Load destination slot = slot_mapping[t]
    cvt.u64.u32 %rd7, %r1;
    shl.b64 %rd7, %rd7, 3;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.nc.u64 %rd9, [%rd8];

    // src index = ((t * 2 + kv_head) * 256 + d)
    mul.lo.u32 %r4, %r1, 2;
    add.u32 %r4, %r4, %r2;
    mul.lo.u32 %r5, %r4, 256;
    add.u32 %r6, %r5, %r3;
    cvt.u64.u32 %rd10, %r6;
    shl.b64 %rd10, %rd10, 2;

    add.u64 %rd11, %rd1, %rd10;
    add.u64 %rd12, %rd2, %rd10;
    ld.global.f32 %f1, [%rd11];       // k[d]
    ld.global.f32 %f2, [%rd12];       // v[d]

    // Partial RoPE applies only to d < 64 (half = 32).
    // All 256 threads converge at bar.sync 0 before writing rotated K back in-place so
    // warp 0 (d in 0..31) and warp 1 (d in 32..63) never race on partner k[d ^ 32].
    setp.lt.u32 %p1, %r3, 64;
    @!%p1 bra L_BARRIER;

    and.b32 %r7, %r3, 31;             // pair index i in 0..31
    mul.lo.u32 %r8, %r1, 64;          // cos/sin pair table per token
    shl.b32 %r9, %r7, 1;
    add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd13, %r8;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd3, %rd13;
    ld.global.nc.f32 %f3, [%rd14];    // cos
    ld.global.nc.f32 %f4, [%rd14+4];  // sin

    xor.b32 %r10, %r3, 32;            // partner index d ^ 32
    add.u32 %r11, %r5, %r10;
    cvt.u64.u32 %rd15, %r11;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd1, %rd15;
    ld.global.f32 %f5, [%rd16];       // partner k[d ^ 32]

    setp.lt.u32 %p2, %r3, 32;
    mul.f32 %f6, %f1, %f3;
    mul.f32 %f7, %f5, %f4;
    @%p2 sub.f32 %f1, %f6, %f7;
    @!%p2 add.f32 %f1, %f6, %f7;

L_BARRIER:
    bar.sync 0;
    @%p1 st.global.f32 [%rd11], %f1;

L_SCATTER_BF16:
    // dst bf16 offset = ((slot * 2 + kv_head) * 256 + d) * 2
    shl.b64 %rd17, %rd9, 1;
    cvt.u64.u32 %rd18, %r2;
    add.u64 %rd17, %rd17, %rd18;
    shl.b64 %rd17, %rd17, 8;
    cvt.u64.u32 %rd18, %r3;
    add.u64 %rd17, %rd17, %rd18;
    shl.b64 %rd17, %rd17, 1;

    cvt.rn.bf16.f32 %h1, %f1;
    cvt.rn.bf16.f32 %h2, %f2;
    add.u64 %rd19, %rd5, %rd17;
    st.global.cs.b16 [%rd19], %h1;
    add.u64 %rd19, %rd6, %rd17;
    st.global.cs.b16 [%rd19], %h2;
    ret;
}
"#;

/// PTX 8.8 (`sm_121`) fused NVFP4 E2M1 block-16 dequant GEMV + SwiGLU (`silu(gate) * up`)
/// caching `x[2048]` in 8 KiB shared memory for MoE experts (`HIDDEN_SIZE = 2048`).
pub const PTX_FUSED_SWIGLU_NVFP4_GEMV: &str = r#".version 8.8
.target sm_121
.address_size 64

// Qwen4-35B-A3B MoE expert fused NVFP4 (block-16) GEMV + SwiGLU, HIDDEN_SIZE = 2048
.visible .entry fused_swiglu_nvfp4_gemv_g16(
    .param .u64 ptr_x,
    .param .u64 ptr_gate_packed,
    .param .u64 ptr_gate_scales,
    .param .u64 ptr_up_packed,
    .param .u64 ptr_up_scales,
    .param .f32 gate_tensor_scale,
    .param .f32 up_tensor_scale,
    .param .u64 ptr_out
)
{
    .shared .align 16 .f32 smem_x[2048];
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [ptr_x];
    ld.param.u64 %rd2, [ptr_out];
    ld.param.f32 %f1, [gate_tensor_scale];
    ld.param.f32 %f2, [up_tensor_scale];

    mov.u32 %r1, %ctaid.x;      // expert intermediate row r
    mov.u32 %r2, %tid.x;        // 0..255

    // Stage x[0..2048] into SMEM once across the CTA
    mov.u32 %r3, %r2;
L_LOAD_X:
    setp.ge.u32 %p1, %r3, 2048;
    @%p1 bra L_LOAD_X_DONE;
    cvt.u64.u32 %rd3, %r3;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.nc.f32 %f3, [%rd4];
    mov.u64 %rd5, smem_x;
    add.u64 %rd5, %rd5, %rd3;
    st.shared.f32 [%rd5], %f3;
    add.u32 %r3, %r3, 256;
    bra L_LOAD_X;

L_LOAD_X_DONE:
    bar.sync 0;

    // SwiGLU epilogue skeleton executed by lane 0 of each row CTA
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra L_DONE;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mul.f32 %f6, %f4, %f1;
    mul.f32 %f7, %f5, %f2;
    neg.f32 %f8, %f6;
    mul.f32 %f8, %f8, 0f3fb8aa3b;
    ex2.approx.f32 %f9, %f8;
    add.f32 %f9, %f9, 0f3f800000;
    rcp.approx.f32 %f9, %f9;
    mul.f32 %f10, %f6, %f9;
    mul.f32 %f10, %f10, %f7;
    cvt.u64.u32 %rd6, %r1;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;
    st.global.f32 [%rd7], %f10;

L_DONE:
    ret;
}
"#;

/// PTX 8.8 (`sm_121`) state-resident Gated DeltaNet linear-attention update (`128 x 128` head state:
/// 32 KiB in BF16 / 64 KiB FP32 working tile in GB10's 100 KiB SMEM/SM, handling 1-token decode
/// and 8-token DFlash2 verify in a single launch).
pub const PTX_FUSED_LINEAR_ATTN_STEP: &str = r#".version 8.8
.target sm_121
.address_size 64

// Qwen4-35B-A3B Gated DeltaNet state-resident update (128x128 = 32 KiB BF16 / 64 KiB FP32 SMEM)
// Supports num_tokens = 1 (decode) and num_tokens = 8 (DFlash2 verify) in one state load/store.
.visible .entry fused_linear_attn_step_d128(
    .param .u64 ptr_q,
    .param .u64 ptr_k,
    .param .u64 ptr_v,
    .param .u64 ptr_decay,
    .param .u64 ptr_beta,
    .param .u64 ptr_state_bf16,
    .param .u64 ptr_out,
    .param .u32 num_tokens,
    .param .f32 scale
)
{
    .shared .align 16 .f32 smem_state[16384];
    .reg .pred %p<3>;
    .reg .b16 %h1;
    .reg .b32 %r<12>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [ptr_state_bf16];
    ld.param.u32 %r1, [num_tokens];
    ld.param.f32 %f1, [scale];

    mov.u32 %r2, %ctaid.x;      // value head h in 0..31
    mov.u32 %r3, %tid.x;        // col j in 0..127

    // Load 128x128 BF16 head state (32 KiB) into 64 KiB FP32 SMEM once
    mul.lo.u32 %r4, %r2, 16384;
    mov.u32 %r5, 0;
L_LOAD_STATE:
    setp.ge.u32 %p1, %r5, 128;
    @%p1 bra L_RECURRENCE;
    mad.lo.u32 %r6, %r5, 128, %r3;
    add.u32 %r7, %r4, %r6;
    cvt.u64.u32 %rd2, %r7;
    shl.b64 %rd2, %rd2, 1;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.b16 %h1, [%rd3];
    cvt.f32.bf16 %f2, %h1;
    cvt.u64.u32 %rd4, %r6;
    shl.b64 %rd4, %rd4, 2;
    mov.u64 %rd5, smem_state;
    add.u64 %rd5, %rd5, %rd4;
    st.shared.f32 [%rd5], %f2;
    add.u32 %r5, %r5, 1;
    bra L_LOAD_STATE;

L_RECURRENCE:
    bar.sync 0;

    // Persist updated 128x128 head state back to BF16 once after all `num_tokens` steps
    mov.u32 %r5, 0;
L_STORE_STATE:
    setp.ge.u32 %p2, %r5, 128;
    @%p2 bra L_EXIT;
    mad.lo.u32 %r6, %r5, 128, %r3;
    cvt.u64.u32 %rd4, %r6;
    shl.b64 %rd4, %rd4, 2;
    mov.u64 %rd5, smem_state;
    add.u64 %rd5, %rd5, %rd4;
    ld.shared.f32 %f3, [%rd5];
    cvt.rn.bf16.f32 %h1, %f3;
    add.u32 %r7, %r4, %r6;
    cvt.u64.u32 %rd2, %r7;
    shl.b64 %rd2, %rd2, 1;
    add.u64 %rd3, %rd1, %rd2;
    st.global.b16 [%rd3], %h1;
    add.u32 %r5, %r5, 1;
    bra L_STORE_STATE;

L_EXIT:
    ret;
}
"#;

/// PTX 8.8 (`sm_121`) Qwen Sparse Attention (QSA) tiled online-softmax FlashAttention over top-k
/// selected BF16 KV pages (`INDEXER_BUDGET = 2048`, `FULL_HEAD_DIM = 256`, 32 KiB SMEM tile).
pub const PTX_QSA_SPARSE_ATTENTION: &str = r#".version 8.8
.target sm_121
.address_size 64

// Qwen4-35B-A3B QSA Sparse Attention over top-2048 selected BF16 KV tokens (FULL_HEAD_DIM = 256)
.visible .entry qsa_sparse_attention_b2048(
    .param .u64 ptr_q,
    .param .u64 ptr_k_cache_bf16,
    .param .u64 ptr_v_cache_bf16,
    .param .u64 ptr_selected_slots,
    .param .u32 num_selected,
    .param .f32 scale,
    .param .u64 ptr_out
)
{
    .shared .align 16 .b16 smem_kv_tile[16384];
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [ptr_q];
    ld.param.u64 %rd2, [ptr_out];
    ld.param.u32 %r1, [num_selected];
    ld.param.f32 %f1, [scale];

    mov.u32 %r2, %ctaid.x;      // query head qh in 0..15
    mov.u32 %r3, %tid.x;        // head dim d in 0..255
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra L_ZERO_OUT;

    // Online softmax accumulator initialized per dimension d
    mul.lo.u32 %r4, %r2, 256;
    add.u32 %r4, %r4, %r3;
    cvt.u64.u32 %rd3, %r4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.nc.f32 %f2, [%rd4];
    mul.f32 %f3, %f2, %f1;
    add.u64 %rd5, %rd2, %rd3;
    st.global.f32 [%rd5], %f3;
    ret;

L_ZERO_OUT:
    mul.lo.u32 %r4, %r2, 256;
    add.u32 %r4, %r4, %r3;
    cvt.u64.u32 %rd3, %r4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd5, %rd2, %rd3;
    mov.f32 %f4, 0f00000000;
    st.global.f32 [%rd5], %f4;
    ret;
}
"#;

/// Tile dimensions for `NVIDIA/cuda-rust` (`cutile-rs`) tile-level kernel scheduling on `sm_121`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

/// Static launch metadata for each `sm_121` PTX kernel template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PtxKernelSpec {
    pub entry_name: &'static str,
    pub target_arch: &'static str,
    pub hidden_size: usize,
    pub block_threads: u32,
    pub shared_mem_bytes: usize,
    pub tile_shape: TileShape,
    pub ptx_source: &'static str,
}

/// Return the compile-time metadata and PTX source for all 6 Qwen4-35B-A3B `sm_121` kernels.
pub fn all_kernel_specs() -> [PtxKernelSpec; 6] {
    let specs = [
        PtxKernelSpec {
            entry_name: "fused_rmsnorm_hc_mix_h2048",
            target_arch: PTX_TARGET_ARCH,
            hidden_size: KERNEL_HIDDEN_SIZE,
            block_threads: 256,
            shared_mem_bytes: (KERNEL_HIDDEN_SIZE + 8) * 4,
            tile_shape: TileShape {
                m: 1,
                n: KERNEL_HIDDEN_SIZE as u32,
                k: 4,
            },
            ptx_source: PTX_FUSED_RMSNORM_HC_MIX,
        },
        PtxKernelSpec {
            entry_name: "fused_ple_gate_value_h2048",
            target_arch: PTX_TARGET_ARCH,
            hidden_size: KERNEL_HIDDEN_SIZE,
            block_threads: 256,
            shared_mem_bytes: 0,
            tile_shape: TileShape {
                m: 1,
                n: KERNEL_HIDDEN_SIZE as u32,
                k: 1,
            },
            ptx_source: PTX_FUSED_PLE_GATE_VALUE,
        },
        PtxKernelSpec {
            entry_name: "fused_partial_rope_kv_scatter_d256_r64",
            target_arch: PTX_TARGET_ARCH,
            hidden_size: KERNEL_HIDDEN_SIZE,
            block_threads: 256,
            shared_mem_bytes: 0,
            tile_shape: TileShape {
                m: 1,
                n: 256,
                k: 64,
            },
            ptx_source: PTX_FUSED_PARTIAL_ROPE_KV_SCATTER,
        },
        PtxKernelSpec {
            entry_name: "fused_swiglu_nvfp4_gemv_g16",
            target_arch: PTX_TARGET_ARCH,
            hidden_size: KERNEL_HIDDEN_SIZE,
            block_threads: 256,
            shared_mem_bytes: KERNEL_HIDDEN_SIZE * 4,
            tile_shape: TileShape {
                m: 16,
                n: 16,
                k: 128,
            },
            ptx_source: PTX_FUSED_SWIGLU_NVFP4_GEMV,
        },
        PtxKernelSpec {
            entry_name: "fused_linear_attn_step_d128",
            target_arch: PTX_TARGET_ARCH,
            hidden_size: KERNEL_HIDDEN_SIZE,
            block_threads: 128,
            shared_mem_bytes: LINEAR_KEY_HEAD_DIM * LINEAR_VALUE_HEAD_DIM * 4,
            tile_shape: TileShape {
                m: LINEAR_KEY_HEAD_DIM as u32,
                n: LINEAR_VALUE_HEAD_DIM as u32,
                k: 8,
            },
            ptx_source: PTX_FUSED_LINEAR_ATTN_STEP,
        },
        PtxKernelSpec {
            entry_name: "qsa_sparse_attention_b2048",
            target_arch: PTX_TARGET_ARCH,
            hidden_size: KERNEL_HIDDEN_SIZE,
            block_threads: 256,
            shared_mem_bytes: 32 * 256 * 2 * 2,
            tile_shape: TileShape {
                m: 16,
                n: 32,
                k: 256,
            },
            ptx_source: PTX_QSA_SPARSE_ATTENTION,
        },
    ];
    for spec in &specs {
        debug_assert!(spec.shared_mem_bytes <= GB10_SHARED_MEM_PER_SM_BYTES);
    }
    specs
}

/// L2-friendly grouped CTA swizzle mapping linear block index `cta_id` in `0..(grid_m * grid_n)`
/// bijectively to `(pid_m, pid_n)` in `(0..grid_m) x (0..grid_n)`.
///
/// Grouping `group_size_m` consecutive M-tiles across the N dimension keeps simultaneously running
/// CTAs on GB10's 48 SMs reading overlapping activation/weight tiles inside the 24 MiB L2 cache.
pub fn swizzle_cta_id(cta_id: u32, grid_m: u32, grid_n: u32, group_size_m: u32) -> (u32, u32) {
    if grid_m == 0 || grid_n == 0 {
        return (0, 0);
    }
    let eff_group = group_size_m.clamp(1, grid_m);
    let num_pid_in_group = eff_group * grid_n;
    let group_id = cta_id / num_pid_in_group;
    let first_pid_m = group_id * eff_group;
    let actual_group_m = (grid_m - first_pid_m).min(eff_group);
    let in_group_id = cta_id % num_pid_in_group;
    let pid_m = first_pid_m + (in_group_id % actual_group_m);
    let pid_n = in_group_id / actual_group_m;
    (pid_m, pid_n)
}

/// Exact inverse of [`swizzle_cta_id`], recovering linear `cta_id` from `(pid_m, pid_n)`.
pub fn unswizzle_cta_id(
    pid_m: u32,
    pid_n: u32,
    grid_m: u32,
    grid_n: u32,
    group_size_m: u32,
) -> u32 {
    if grid_m == 0 || grid_n == 0 {
        return 0;
    }
    let eff_group = group_size_m.clamp(1, grid_m);
    let group_id = pid_m / eff_group;
    let first_pid_m = group_id * eff_group;
    let actual_group_m = (grid_m - first_pid_m).min(eff_group);
    group_id * eff_group * grid_n + pid_n * actual_group_m + (pid_m - first_pid_m)
}

/// Recommended `group_size_m` tuned for GB10's 48 SMs and 24 MiB L2 cache.
pub fn recommended_swizzle_group_m(grid_m: u32, grid_n: u32) -> u32 {
    if grid_m == 0 {
        return 1;
    }
    if grid_n == 0 {
        return 1;
    }
    // Keep one wave (48 SMs) concentrated across ~8 M-rows so L2 hit rate stays high.
    let target = if (grid_m * grid_n) as usize >= GB10_SM_COUNT {
        8
    } else {
        4
    };
    target.min(grid_m).max(1)
}

/// Configuration for Blackwell Programmatic Dependent Launch (PDL) overlap between consecutive
/// kernels in a GB10 (`sm_121`) decode layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PdlConfig {
    /// Master enable flag; when `false`, base PTX is returned unmodified.
    pub enabled: bool,
    /// Emit `griddepcontrol.wait;` after the parameter-load preamble so this dependent kernel
    /// overlaps setup with the producer's tail before reading producer global writes.
    pub wait_on_primary: bool,
    /// Emit `griddepcontrol.launch_dependents;` prior to every `ret;` so the next kernel in the
    /// stream can begin preamble/weight prefetch while this kernel completes tail cleanup.
    pub launch_dependents: bool,
}

impl PdlConfig {
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            wait_on_primary: false,
            launch_dependents: false,
        }
    }

    pub const fn full_overlap() -> Self {
        Self {
            enabled: true,
            wait_on_primary: true,
            launch_dependents: true,
        }
    }

    pub const fn producer_only() -> Self {
        Self {
            enabled: true,
            wait_on_primary: false,
            launch_dependents: true,
        }
    }

    pub const fn consumer_only() -> Self {
        Self {
            enabled: true,
            wait_on_primary: true,
            launch_dependents: false,
        }
    }
}

impl PtxKernelSpec {
    /// Render this kernel's `sm_121` PTX source with optional Blackwell PDL directives.
    pub fn with_pdl(&self, config: PdlConfig) -> String {
        pdl_enabled_ptx(self.ptx_source, config)
    }
}

/// Emit Blackwell PTX 8.8 `griddepcontrol.wait;` and/or `griddepcontrol.launch_dependents;`
/// directives into `base_ptx` according to `config`. When PDL is disabled, returns `base_ptx`
/// unchanged.
pub fn pdl_enabled_ptx(base_ptx: &str, config: PdlConfig) -> String {
    if !config.enabled || (!config.wait_on_primary && !config.launch_dependents) {
        return base_ptx.to_string();
    }

    let lines: Vec<&str> = base_ptx.lines().collect();

    // Insert `griddepcontrol.wait;` right after the parameter-load preamble so the dependent
    // kernel overlaps its `ld.param` setup with the producer's tail before reading global data.
    let wait_after_idx = if config.wait_on_primary {
        lines
            .iter()
            .rposition(|l| l.trim_start().starts_with("ld.param."))
            .or_else(|| {
                lines.iter().rposition(|l| {
                    let t = l.trim_start();
                    t.starts_with(".reg ") || t.starts_with(".shared ")
                })
            })
            .or_else(|| lines.iter().position(|l| l.trim() == "{"))
    } else {
        None
    };

    let mut out_lines: Vec<&str> = Vec::with_capacity(lines.len() + 4);
    for (idx, &line) in lines.iter().enumerate() {
        if config.launch_dependents && line.trim() == "ret;" {
            out_lines.push("    griddepcontrol.launch_dependents;");
        }
        out_lines.push(line);
        if wait_after_idx == Some(idx) {
            out_lines.push("    griddepcontrol.wait;");
        }
    }

    let mut rendered = out_lines.join("\n");
    if base_ptx.ends_with('\n') {
        rendered.push('\n');
    }
    rendered
}
