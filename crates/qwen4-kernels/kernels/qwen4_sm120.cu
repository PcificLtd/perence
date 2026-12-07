// Native Blackwell sm_120a (NVIDIA RTX 5090 / GB202, 170 SMs, 96 MiB L2, 1,792 GB/s GDDR7)
// MAX-PERFORMANCE CUDA kernels for Qwen4-35B-A3B-NVFP4 + Qwen3-VL ViT + FP8 KV Cache.
//
// Compiled with:
//   nvcc -O3 -arch=sm_120a --use_fast_math -cubin crates/qwen4-kernels/kernels/qwen4_sm120.cu -o target/qwen4_sm120.cubin
//
// Includes qwen4_sm121.cu so every existing kernel remains available in the same .cubin with
// zero code duplication and zero duplicate extern "C" __global__ symbols.

#include "qwen4_sm121.cu"

// ============================================================================
// RTX 5090 (sm_120a) HARDWARE HELPERS & BLACKWELL PDL (griddepcontrol) HOOKS
// ============================================================================

__device__ __forceinline__ void pdl_wait_primary() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// V13: XOR swizzle for SMEM-staged MoE `mid` vectors (16-byte chunks, 64 chunks per 512-wide slot).
// Lanes that read chunk `8 * q + c` (stride 128 B) or `4 * h + c` (stride 64 B) land in distinct
// 16-byte bank groups, so every LDS.128 phase of 8 lanes is conflict-free.
__device__ __forceinline__ int mid_swz_v13_sm120(int chunk) {
    return chunk ^ ((chunk >> 3) & 7);
}

// ============================================================================
// V13: ZERO-OVERHEAD TIER-0 `%globaltimer` ROUND TELEMETRY
// ============================================================================
// Host enables tracing by writing a device pointer to a power-of-two ring into
// `g_perence_trace_ring` and `ring_len - 1` into `g_perence_trace_mask` (cuModuleGetGlobal).
// With the ring pointer null (default) every stamp is a single predicated-off load.
struct __align__(16) PerenceRoundStamp {
    unsigned long long tvb, tve, tdb, tde;
    float p1, margin, ent;
    unsigned round;
};

__device__ PerenceRoundStamp* g_perence_trace_ring = nullptr;
__device__ unsigned int g_perence_trace_mask = 0;
__device__ unsigned int g_perence_trace_round = 0;

#define PERENCE_TRACE_VERIFY_BEGIN 0u
#define PERENCE_TRACE_VERIFY_END 1u
#define PERENCE_TRACE_DRAFT_BEGIN 2u
#define PERENCE_TRACE_DRAFT_END 3u

__device__ __forceinline__ unsigned long long globaltimer_ns_v13_sm120() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Stamps `%globaltimer` into the current round slot from thread 0 of block 0 only.
// PERENCE_TRACE_VERIFY_END also records verify telemetry and closes the round (round + 1).
__device__ __forceinline__ void trace_stamp_slot_v13_sm120(
    unsigned int phase,
    float p1 = 0.0f,
    float margin = 0.0f,
    float ent = 0.0f
) {
    if (g_perence_trace_ring == nullptr) return;
    if ((threadIdx.x | threadIdx.y | threadIdx.z | blockIdx.x | blockIdx.y | blockIdx.z) != 0u) return;
    const unsigned int round = g_perence_trace_round;
    PerenceRoundStamp* slot = g_perence_trace_ring + (round & g_perence_trace_mask);
    const unsigned long long t = globaltimer_ns_v13_sm120();
    if (phase == PERENCE_TRACE_VERIFY_BEGIN) {
        slot->tvb = t;
    } else if (phase == PERENCE_TRACE_VERIFY_END) {
        slot->tve = t;
        slot->p1 = p1;
        slot->margin = margin;
        slot->ent = ent;
        slot->round = round;
        g_perence_trace_round = round + 1u;
    } else if (phase == PERENCE_TRACE_DRAFT_BEGIN) {
        slot->tdb = t;
    } else {
        slot->tde = t;
    }
}

__device__ __forceinline__ uint64_t createpolicy_l2_evict_first_sm120() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t createpolicy_l2_evict_last_sm120() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

// V12-A: Blackwell PTX 8.7+ normal L2 eviction policy (L2::evict_normal) so duplicate
// intra-layer MoE experts survive across sibling tokens (B > 1) inside the 36 MiB non-pinned
// L2 partition while leaving the 60 MiB hardware-pinned SSM pool completely untouched.
__device__ __forceinline__ uint64_t createpolicy_l2_evict_normal_sm120() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

// Fractional L2 cache eviction policy helper (e.g. power-law hot experts / KV windows).
__device__ __forceinline__ uint64_t createpolicy_l2_frac_sm120(float evict_last_fraction) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.L2::evict_first.b64 %0, %1;"
        : "=l"(pol)
        : "f"(evict_last_fraction));
    return pol;
#else
    (void)evict_last_fraction;
    return 0ull;
#endif
}

// Blackwell PTX 8.7+ streaming 128-bit load: L1::no_allocate (keeps L1 clean for activations)
// + L2::evict_first (never evicts pinned L2 arena or FP8 KV cache) + L2::256B prefetch!
__device__ __forceinline__ uint4 ld_cs_u4_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
#else
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
#endif
    return v;
}

// Blackwell PTX 8.7+ L2-persistent 128-bit load (L2::evict_last + L2::256B) for L2-resident
// shortlist lm_head, MTP weights, and hc_inject.
__device__ __forceinline__ uint4 ld_evict_last_u4_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last_sm120();
    asm volatile(
        "ld.global.nc.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
#else
    v = *ptr;
#endif
    return v;
}

struct __align__(32) uint4x2_sm120 {
    uint4 lo;
    uint4 hi;
};

// Native Blackwell 256-bit streaming load (32-byte aligned, 64 NVFP4 weights in 1 LDG.256 on
// PTX 8.8+ / CUDA 12.9+, and dual L1::no_allocate.L2::evict_first.L2::256B 128-bit loads on
// PTX 8.7 / CUDA 12.8).
__device__ __forceinline__ uint4x2_sm120 ld_cs_u8_v8_sm120(const void* ptr) {
    uint4x2_sm120 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)))
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr), "l"(pol)
    );
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    v.lo = ld_cs_u4_sm120(p4);
    v.hi = ld_cs_u4_sm120(p4 + 1);
#endif
    return v;
}

// Warp-uniform leader-thread bulk L2 prefetch via elect.sync (zero warp divergence!).
__device__ __forceinline__ void cp_async_bulk_prefetch_l2_sm120(const void* ptr, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "elect.sync _|p, 0xffffffff;\n\t"
        "@p cp.async.bulk.prefetch.L2.global [%0], %1;\n\t"
        "}"
        :: "l"(ptr), "r"(bytes)
    );
#else
    (void)ptr;
    (void)bytes;
#endif
}

// System-scope release store for zero-copy host-mapped completion flags (PinnedMappedBuffer).
__device__ __forceinline__ void st_release_sys_u32_sm120(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ uint16_t ld_cs_u16_sm120(const uint16_t* ptr) {
    uint16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
#else
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32_sm120(const uint32_t* ptr) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
#else
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint8_t ld_cs_u8_sm120(const uint8_t* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=h"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

// V12-A: Blackwell PTX 8.7+ L2-normal loads (L1::no_allocate.L2::evict_normal.L2::256B):
// never pollutes L1 activations, never evicts hardware-pinned 60 MiB SSM, and keeps duplicate
// intra-layer MoE expert weights alive in the 36 MiB non-pinned L2 partition for sibling tokens.
__device__ __forceinline__ uint4 ld_l2_normal_u4_sm120(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint4 v;
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint4x2_sm120 ld_l2_normal_u8_v8_sm120(const void* ptr) {
    uint4x2_sm120 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)))
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr), "l"(pol)
    );
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    v.lo = ld_l2_normal_u4_sm120(p4);
    v.hi = ld_l2_normal_u4_sm120(p4 + 1);
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_l2_normal_u32_sm120(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t v;
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(pol)
    );
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint16_t ld_l2_normal_u16_sm120(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint16_t v;
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u16 %0, [%1], %2;"
        : "=h"(v)
        : "l"(ptr), "l"(pol)
    );
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float warp_reduce_sum_all_sm120(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void st_cs_u4_sm120(uint4* ptr, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ float warp_reduce_max_sm120(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Zero-SMEM direct register Blackwell sm_120a 1-instruction NVFP4x2 -> __half2 decode.
__device__ __forceinline__ __half2 decode_fp4x2_to_h2_sm120(uint8_t byte) {
#if !defined(QWEN4_FP4_USE_REG_DECODE) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    return __half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1));
#else
    return __floats2half2_rn(decode_e2m1_reg(byte & 0xFu), decode_e2m1_reg(byte >> 4));
#endif
}

// Zero-SMEM direct register NVFP4x2 -> __nv_bfloat162 decode (for SwiGLU down_proj where
// intermediate activations can exceed FP16 max 65504 -> zero FP16 overflow risk!).
__device__ __forceinline__ __nv_bfloat162 decode_fp4x2_to_bf16x2_sm120(uint8_t byte) {
    const float2 f = __half22float2(decode_fp4x2_to_h2_sm120(byte));
    return __floats2bfloat162_rn(f.x, f.y);
}

// Packed half2 inner 16-weight block dot product using direct register Blackwell FP4 decode
// (0 bytes SMEM, 0 bank conflicts, packed __hmul2/__hfma2).
__device__ __forceinline__ float dot16_fp4_f32_h2_sm120(
    const uint8_t* bytes,
    const float* xb
) {
    const float4 x0 = *reinterpret_cast<const float4*>(xb);
    const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
    __half2 acc = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), __floats2half2_rn(x0.x, x0.y));
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), __floats2half2_rn(x0.z, x0.w), acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), __floats2half2_rn(x1.x, x1.y), acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), __floats2half2_rn(x1.z, x1.w), acc);

    const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), __floats2half2_rn(x2.x, x2.y), acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), __floats2half2_rn(x2.z, x2.w), acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), __floats2half2_rn(x3.x, x3.y), acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), __floats2half2_rn(x3.z, x3.w), acc);

    const float2 f = __half22float2(acc);
    return f.x + f.y;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_sm120(float v) {
    float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    return (uint8_t)__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3);
}

// Branchless round-to-nearest-even FP32 -> NVFP4 E2M1 nibble matching CPU reference.
__device__ __forceinline__ uint32_t encode_e2m1_reg_sm120(float v) {
    uint32_t sign = (__float_as_uint(v) >> 28) & 8u;
    float a = fabsf(v);
    uint32_t mag = (a <= 0.25f) ? 0u
                 : (a <  0.75f) ? 1u
                 : (a <= 1.25f) ? 2u
                 : (a <  1.75f) ? 3u
                 : (a <= 2.50f) ? 4u
                 : (a <  3.50f) ? 5u
                 : (a <= 5.00f) ? 6u
                 : 7u;
    return sign | mag;
}

// Blackwell sm_120a 1-instruction hardware FP32x2 -> packed NVFP4 E2M1x2 byte
// (`lo` -> bits 3..0, `hi` -> bits 7..4) via `cvt.rn.satfinite.e2m1x2.f32`!
__device__ __forceinline__ uint8_t encode_e2m1x2_hw_sm120(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint16_t packed;
    asm(
        "{\n\t"
        ".reg .b8 __fp4x2_b;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 __fp4x2_b, %1, %2;\n\t"
        "mov.b16 %0, {__fp4x2_b, 0};\n\t"
        "}"
        : "=h"(packed)
        : "f"(hi), "f"(lo)
    );
    return static_cast<uint8_t>(packed & 0xFFu);
#else
    return static_cast<uint8_t>((encode_e2m1_reg_sm120(lo) & 0xFu) | ((encode_e2m1_reg_sm120(hi) & 0xFu) << 4));
#endif
}

// ============================================================================
// 15. 170-SM SATURATED SPLIT-K & 2-ROW NVFP4 DECODE GEMV + NVFP4 LM_HEAD
//     (ZERO-SMEM DIRECT REGISTER BLACKWELL FP4 DECODE + PACKED __hfma2 + PDL)
// ============================================================================

// 2-warp = 2 rows/block NVFP4 B=1 GEMV for N=256..2048:
//   - N=512 -> 256 blocks (saturates all 170 RTX 5090 SMs vs 64 blocks in 8-row kernel!)
//   - N=2048 -> 1,024 blocks (6 full waves across 170 SMs)
//   - 0 bytes SMEM, 0 __syncthreads(), direct register Blackwell FP4 decode + packed __hfma2.
//   - Streaming ld.global.cs.v4.u32 keeps 96 MiB L2 clean for SSM state & KV cache.
// Grid: ((N + 1) / 2, 1, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64, 16) void gemv_nvfp4_b1_2row_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5; // 0..1
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 2 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 5; // 32 NVFP4 weights = 16 bytes
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    pdl_wait_primary();

    float acc = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        const uint4 raw = ld_cs_u4(w_row + i);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
        const float* xb = X + (i << 5);

        const float g0 = dot16_fp4_f32_h2_sm120(bytes, xb);
        const float g1 = dot16_fp4_f32_h2_sm120(bytes + 8, xb + 16);
        acc = fmaf(g0, sc.x, fmaf(g1, sc.y, acc));
    }

    const float sum = warp_reduce_sum(acc) * tensor_scale;
    if (lane == 0) Y[row] = sum;
    pdl_launch_dependents();
}

// 4-warp = 4 rows/block Split-K NVFP4 B=1 GEMV for saturating 170 SMs on small/medium N:
//   - gridDim.y = split_k (e.g., 2 or 4 -> N=256 with split_k=4 launches 256 blocks!)
//   - 0 bytes SMEM, 0 __syncthreads(), direct register Blackwell FP4 decode + packed __hfma2.
//   - Caller zeros Y before launch when split_k > 1 (direct write when split_k == 1).
// Grid: ((N + 3) / 4, split_k, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gemv_nvfp4_b1_sm120_splitk(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int k_vec = K >> 5;
    const int vec_start = (int)(((int64_t)k_vec * split_id) / num_splits);
    const int vec_end   = (int)(((int64_t)k_vec * (split_id + 1)) / num_splits);

    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    pdl_wait_primary();

    float acc = 0.0f;
    for (int i = vec_start + lane; i < vec_end; i += 32) {
        const uint4 raw = ld_cs_u4(w_row + i);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
        const float* xb = X + (i << 5);

        const float g0 = dot16_fp4_f32_h2_sm120(bytes, xb);
        const float g1 = dot16_fp4_f32_h2_sm120(bytes + 8, xb + 16);
        acc = fmaf(g0, sc.x, fmaf(g1, sc.y, acc));
    }

    const float sum = warp_reduce_sum(acc) * tensor_scale;
    if (lane == 0) {
        if (num_splits == 1) {
            Y[row] = sum;
        } else if (vec_start < vec_end) {
            atomicAdd(&Y[row], sum);
        }
    }
    pdl_launch_dependents();
}

// Dedicated NVFP4 lm_head B=1 GEMV for N = 248,320, K = 2048:
//   - Saves ~223 MB of GDDR7 reads per decode token vs FP8 lm_head!
//   - 4 warps/block = 62,080 blocks across 170 SMs; streaming ld.global.cs.v4.u32 + ld.global.cs.u16
//     ensures the 136 MB lm_head never pollutes RTX 5090's 96 MiB L2 cache!
//   - 0 bytes SMEM, 0 bank conflicts, 0 __syncthreads(): direct register Blackwell FP4 decode
//     (`decode_fp4x2_to_h2_sm120`) + packed half2 `__hmul2`/`__hfma2` over RMSNorm final hidden.
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gemv_nvfp4_lmhead_b1_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 5;
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    pdl_wait_primary();

    float acc = 0.0f;
    for (int i = lane; i < k_vec; i += 32) {
        const uint4 raw = ld_cs_u4(w_row + i);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
        const float* xb = X + (i << 5);

        float g0;
        {
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), __floats2half2_rn(x0.x, x0.y));
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), __floats2half2_rn(x0.z, x0.w), a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), __floats2half2_rn(x1.x, x1.y), a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), __floats2half2_rn(x1.z, x1.w), a0);
            const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
            const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), __floats2half2_rn(x2.x, x2.y), a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), __floats2half2_rn(x2.z, x2.w), a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), __floats2half2_rn(x3.x, x3.y), a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), __floats2half2_rn(x3.z, x3.w), a0);
            const float2 f0 = __half22float2(a0);
            g0 = f0.x + f0.y;
        }
        float g1;
        {
            const float4 x4 = *reinterpret_cast<const float4*>(xb + 16);
            const float4 x5 = *reinterpret_cast<const float4*>(xb + 20);
            __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[8]), __floats2half2_rn(x4.x, x4.y));
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[9]),  __floats2half2_rn(x4.z, x4.w), a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[10]), __floats2half2_rn(x5.x, x5.y), a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[11]), __floats2half2_rn(x5.z, x5.w), a1);
            const float4 x6 = *reinterpret_cast<const float4*>(xb + 24);
            const float4 x7 = *reinterpret_cast<const float4*>(xb + 28);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[12]), __floats2half2_rn(x6.x, x6.y), a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[13]), __floats2half2_rn(x6.z, x6.w), a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[14]), __floats2half2_rn(x7.x, x7.y), a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[15]), __floats2half2_rn(x7.z, x7.w), a1);
            const float2 f1 = __half22float2(a1);
            g1 = f1.x + f1.y;
        }
        acc = fmaf(g0, sc.x, fmaf(g1, sc.y, acc));
    }

    const float sum = warp_reduce_sum(acc) * tensor_scale;
    if (lane == 0) Y[row] = sum;
    pdl_launch_dependents();
}

// ============================================================================
// 16. 170-SM SATURATED NVFP4 MoE DECODE KERNELS (B=1 & SPECULATIVE MTP B=2..4)
//     (ZERO-SMEM DIRECT REGISTER BLACKWELL FP4 DECODE + PACKED __hfma2 + PDL)
// ============================================================================

// 4 rows/block (4 warps = 128 threads/block) -> 128 * 8 * B blocks (6+ waves on 170 SMs)!
// Supports batched B = 1..=4 via `tok = blockIdx.z` (100% backwards-compatible at grid.z == 1).
// 0 bytes SMEM, 0 __syncthreads(): converts RMSNorm X_bf once to __half2 and shares across gate+up
// with 1-instruction `decode_fp4x2_to_h2_sm120` + packed half2 `__hmul2`/`__hfma2`.
// Grid: (128, 8, B), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_gate_up_swiglu_b1_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ X_bf,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    const int slot = blockIdx.y; // 0..7
    const int tok = blockIdx.z;  // 0..B-1
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= 512) return;

    topk_ids += (size_t)tok * 8;
    X_bf += (size_t)tok * 2048;
    mid_out_bf += (size_t)tok * 4096;

    pdl_wait_primary();

    const int e = topk_ids[slot];
    const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
    const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int i = lane + iter * 32;
        const __nv_bfloat16* xh = X_bf + (i << 5);

        const uint4 gr = ld_cs_u4(g_ptr + i);
        const uint4 ur = ld_cs_u4(u_ptr + i);
        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gr);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ur);
        const float2 gs = fp8x2_to_f2(ld_cs_u16_sm120(gs_ptr + i));
        const float2 us = fp8x2_to_f2(ld_cs_u16_sm120(us_ptr + i));

        {
            const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
            const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);
            const __half2 h0 = __float22half2_rn(__bfloat1622float2(x0[0]));
            const __half2 h1 = __float22half2_rn(__bfloat1622float2(x0[1]));
            const __half2 h2 = __float22half2_rn(__bfloat1622float2(x0[2]));
            const __half2 h3 = __float22half2_rn(__bfloat1622float2(x0[3]));
            const __half2 h4 = __float22half2_rn(__bfloat1622float2(x1[0]));
            const __half2 h5 = __float22half2_rn(__bfloat1622float2(x1[1]));
            const __half2 h6 = __float22half2_rn(__bfloat1622float2(x1[2]));
            const __half2 h7 = __float22half2_rn(__bfloat1622float2(x1[3]));

            __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(gb[0]), h0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[1]), h1, a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[2]), h2, a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[3]), h3, a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[4]), h4, a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[5]), h5, a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[6]), h6, a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[7]), h7, a0);
            const float2 fg = __half22float2(a0);
            g_acc = fmaf(fg.x + fg.y, gs.x, g_acc);

            __half2 b0 = __hmul2(decode_fp4x2_to_h2_sm120(ub[0]), h0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[1]), h1, b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[2]), h2, b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[3]), h3, b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[4]), h4, b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[5]), h5, b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[6]), h6, b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[7]), h7, b0);
            const float2 fu = __half22float2(b0);
            u_acc = fmaf(fu.x + fu.y, us.x, u_acc);
        }
        {
            const uint4 xr2 = *reinterpret_cast<const uint4*>(xh + 16);
            const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 24);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr2);
            const __nv_bfloat162* x3 = reinterpret_cast<const __nv_bfloat162*>(&xr3);
            const __half2 h0 = __float22half2_rn(__bfloat1622float2(x2[0]));
            const __half2 h1 = __float22half2_rn(__bfloat1622float2(x2[1]));
            const __half2 h2 = __float22half2_rn(__bfloat1622float2(x2[2]));
            const __half2 h3 = __float22half2_rn(__bfloat1622float2(x2[3]));
            const __half2 h4 = __float22half2_rn(__bfloat1622float2(x3[0]));
            const __half2 h5 = __float22half2_rn(__bfloat1622float2(x3[1]));
            const __half2 h6 = __float22half2_rn(__bfloat1622float2(x3[2]));
            const __half2 h7 = __float22half2_rn(__bfloat1622float2(x3[3]));

            __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(gb[8]),  h0);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[9]),  h1, a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[10]), h2, a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[11]), h3, a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[12]), h4, a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[13]), h5, a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[14]), h6, a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[15]), h7, a1);
            const float2 fg = __half22float2(a1);
            g_acc = fmaf(fg.x + fg.y, gs.y, g_acc);

            __half2 b1 = __hmul2(decode_fp4x2_to_h2_sm120(ub[8]),  h0);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[9]),  h1, b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[10]), h2, b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[11]), h3, b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[12]), h4, b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[13]), h5, b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[14]), h6, b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[15]), h7, b1);
            const float2 fu = __half22float2(b1);
            u_acc = fmaf(fu.x + fu.y, us.y, u_acc);
        }
    }

    const float g_sum = warp_reduce_sum(g_acc) * gate_ts[e];
    const float u_sum = warp_reduce_sum(u_acc) * up_ts[e];
    if (lane == 0) {
        mid_out_bf[(size_t)slot * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
    }
    pdl_launch_dependents();
}

// Direct zero-grouping FP16-activation NVFP4 MoE gate+up+SwiGLU for B = 1..=4:
//   - Eliminates `f32_to_bf16_vec`, `moe_group_experts`, and all BF16->F32->FP16 inner conversions!
//   - Reads pre-converted `X_fp16 [B, 2048]` directly into packed `__half2` registers and shares
//     across gate + up with 1-instruction `decode_fp4x2_to_h2_sm120` + `__hfma2`.
//   - Writes BF16 `mid_out_bf [B, 8, 512]` so SwiGLU > 65504 spikes never overflow FP16!
//   - Zero SMEM, zero __syncthreads(), automatic 96 MiB L2 expert reuse across tokens!
// Grid: (128, 8, B), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ topk_ids,
    const __half* __restrict__ X_fp16,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    const int slot = blockIdx.y; // 0..7
    const int tok = blockIdx.z;  // 0..B-1
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= 512) return;

    topk_ids += (size_t)tok * 8;
    X_fp16 += (size_t)tok * 2048;
    mid_out_bf += (size_t)tok * 4096;

    pdl_wait_primary();

    const int e = topk_ids[slot];
    const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
    const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int i = lane + iter * 32;
        const __half* xh = X_fp16 + (i << 5);

        const uint4 gr = ld_cs_u4(g_ptr + i);
        const uint4 ur = ld_cs_u4(u_ptr + i);
        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gr);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ur);
        const float2 gs = fp8x2_to_f2(ld_cs_u16_sm120(gs_ptr + i));
        const float2 us = fp8x2_to_f2(ld_cs_u16_sm120(us_ptr + i));

        {
            const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
            const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);

            __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(gb[0]), x0[0]);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[1]), x0[1], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[2]), x0[2], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[3]), x0[3], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[4]), x1[0], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[5]), x1[1], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[6]), x1[2], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[7]), x1[3], a0);
            const float2 fg = __half22float2(a0);
            g_acc = fmaf(fg.x + fg.y, gs.x, g_acc);

            __half2 b0 = __hmul2(decode_fp4x2_to_h2_sm120(ub[0]), x0[0]);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[1]), x0[1], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[2]), x0[2], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[3]), x0[3], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[4]), x1[0], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[5]), x1[1], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[6]), x1[2], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[7]), x1[3], b0);
            const float2 fu = __half22float2(b0);
            u_acc = fmaf(fu.x + fu.y, us.x, u_acc);
        }
        {
            const uint4 xr2 = *reinterpret_cast<const uint4*>(xh + 16);
            const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 24);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);

            __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(gb[8]),  x2[0]);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[9]),  x2[1], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[10]), x2[2], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[11]), x2[3], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[12]), x3[0], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[13]), x3[1], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[14]), x3[2], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[15]), x3[3], a1);
            const float2 fg = __half22float2(a1);
            g_acc = fmaf(fg.x + fg.y, gs.y, g_acc);

            __half2 b1 = __hmul2(decode_fp4x2_to_h2_sm120(ub[8]),  x2[0]);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[9]),  x2[1], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[10]), x2[2], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[11]), x2[3], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[12]), x3[0], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[13]), x3[1], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[14]), x3[2], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[15]), x3[3], b1);
            const float2 fu = __half22float2(b1);
            u_acc = fmaf(fu.x + fu.y, us.y, u_acc);
        }
    }

    const float g_sum = warp_reduce_sum(g_acc) * gate_ts[e];
    const float u_sum = warp_reduce_sum(u_acc) * up_ts[e];
    if (lane == 0) {
        mid_out_bf[(size_t)slot * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
    }
    pdl_launch_dependents();
}

// 4 rows/block (4 warps = 128 threads/block) -> 512 * B blocks (3+ full waves on 170 SMs)!
// Supports batched B = 1..=4 via `tok = blockIdx.y` (100% backwards-compatible at grid.y == 1).
// Zero atomics, zero moe_group_experts, zero moe_init_shared_out, zero LUT SMEM bank conflicts,
// direct register BF16x2 decode (immune to SwiGLU > 65504 spikes!), streaming loads, fuses
// sigmoid(shared_gate[tok]) * shared_out[tok, row] directly.
// Grid: (512, B, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_down_reduce_b1_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    float* __restrict__ out
) {
    const int tok = blockIdx.y; // 0..B-1
    topk_ids += (size_t)tok * 8;
    topk_weights += (size_t)tok * 8;
    mid_in_bf += (size_t)tok * 4096;
    shared_out += (size_t)tok * 2048;
    if (shared_gate != nullptr) {
        shared_gate += tok;
    }
    out += (size_t)tok * 2048;

    __shared__ int32_t s_ids[8];
    __shared__ float s_rw[8];
    __shared__ float s_sg;

    pdl_wait_primary();

    if (threadIdx.x < 8) {
        const int e = topk_ids[threadIdx.x];
        s_ids[threadIdx.x] = e;
        s_rw[threadIdx.x] = topk_weights[threadIdx.x] * down_ts[e];
    }
    if (threadIdx.x == 8) {
        s_sg = (shared_gate != nullptr) ? sigmoid_f(shared_gate[0]) : 1.0f;
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;           // 0 or 1
    const int hlane = lane & 15;          // 0..15 (16 * 32 = 512 K)
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= 2048) return;

    float total_acc = 0.0f;

    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int slot = pair * 2 + half;
        const int e = s_ids[slot];
        const float rw = s_rw[slot];

        const size_t row_off_u8 = ((size_t)e * 2048 + row) * 256;
        const size_t row_off_sc = ((size_t)e * 2048 + row) * 32;
        const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(down_u8 + row_off_u8) + hlane);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + row_off_sc) + hlane));

        const __nv_bfloat16* mh = mid_in_bf + (size_t)slot * 512 + (hlane << 5);
        float v;
        {
            const uint4 mr0 = *reinterpret_cast<const uint4*>(mh);
            const uint4 mr1 = *reinterpret_cast<const uint4*>(mh + 8);
            const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
            const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
            __nv_bfloat162 a0 = __hmul2(decode_fp4x2_to_bf16x2_sm120(bytes[0]), m0[0]);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[1]), m0[1], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[2]), m0[2], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[3]), m0[3], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[4]), m1[0], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[5]), m1[1], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[6]), m1[2], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[7]), m1[3], a0);
            const float2 f0 = __bfloat1622float2(a0);
            v = (f0.x + f0.y) * sc.x;
        }
        {
            const uint4 mr2 = *reinterpret_cast<const uint4*>(mh + 16);
            const uint4 mr3 = *reinterpret_cast<const uint4*>(mh + 24);
            const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
            const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);
            __nv_bfloat162 a1 = __hmul2(decode_fp4x2_to_bf16x2_sm120(bytes[8]),  m2[0]);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[9]),  m2[1], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[10]), m2[2], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[11]), m2[3], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[12]), m3[0], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[13]), m3[1], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[14]), m3[2], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[15]), m3[3], a1);
            const float2 f1 = __bfloat1622float2(a1);
            v = fmaf(f1.x + f1.y, sc.y, v);
        }

        total_acc = fmaf(v, rw, total_acc);
    }

    const float sum = warp_reduce_sum(total_acc);
    if (lane == 0) {
        out[row] = fmaf(s_sg, shared_out[row], sum);
    }
    pdl_launch_dependents();
}

// Speculative MTP (B = 2, 3, 4) NVFP4 MoE gate+up+SwiGLU:
//   - 0 bytes SMEM, 0 __syncthreads(), direct register Blackwell FP4 decode reused across tile <= 4!
//   - 4 rows/block (128 threads/block) -> Grid: (128, max_active_experts, 1) saturates 170 SMs.
extern "C" __global__ __launch_bounds__(128, 6) void moe_nvfp4_gate_up_swiglu_b4_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ active_experts,
    const __nv_bfloat16* __restrict__ X_bf,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    pdl_wait_primary();

    const int act_idx = blockIdx.y;
    if (act_idx >= active_experts[256]) return;

    const int e = active_experts[act_idx];
    const int start = expert_offsets[e];
    const int cnt = expert_counts[e];
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= 512) return;

    const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
    const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);
    const float gts = gate_ts[e];
    const float uts = up_ts[e];

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int tile = min(4, cnt - t0);
        int ts_id[4];
        int tok_b[4];
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int id = (ti < tile) ? sorted_tok_slot[start + t0 + ti] : 0;
            ts_id[ti] = id;
            tok_b[ti] = id >> 3;
        }
        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int i = lane + iter * 32;
            const int k_base = i << 5;

            // Pass A: Gate weights (decoded directly in registers once across tile <= 4 tokens!)
            {
                const uint4 gr = ld_cs_u4(g_ptr + i);
                const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gr);
                const float2 gs = fp8x2_to_f2(ld_cs_u16_sm120(gs_ptr + i));
                const __nv_bfloat162 w0  = decode_fp4x2_to_bf16x2_sm120(gb[0]);
                const __nv_bfloat162 w1  = decode_fp4x2_to_bf16x2_sm120(gb[1]);
                const __nv_bfloat162 w2  = decode_fp4x2_to_bf16x2_sm120(gb[2]);
                const __nv_bfloat162 w3  = decode_fp4x2_to_bf16x2_sm120(gb[3]);
                const __nv_bfloat162 w4  = decode_fp4x2_to_bf16x2_sm120(gb[4]);
                const __nv_bfloat162 w5  = decode_fp4x2_to_bf16x2_sm120(gb[5]);
                const __nv_bfloat162 w6  = decode_fp4x2_to_bf16x2_sm120(gb[6]);
                const __nv_bfloat162 w7  = decode_fp4x2_to_bf16x2_sm120(gb[7]);
                const __nv_bfloat162 w8  = decode_fp4x2_to_bf16x2_sm120(gb[8]);
                const __nv_bfloat162 w9  = decode_fp4x2_to_bf16x2_sm120(gb[9]);
                const __nv_bfloat162 w10 = decode_fp4x2_to_bf16x2_sm120(gb[10]);
                const __nv_bfloat162 w11 = decode_fp4x2_to_bf16x2_sm120(gb[11]);
                const __nv_bfloat162 w12 = decode_fp4x2_to_bf16x2_sm120(gb[12]);
                const __nv_bfloat162 w13 = decode_fp4x2_to_bf16x2_sm120(gb[13]);
                const __nv_bfloat162 w14 = decode_fp4x2_to_bf16x2_sm120(gb[14]);
                const __nv_bfloat162 w15 = decode_fp4x2_to_bf16x2_sm120(gb[15]);

                #pragma unroll
                for (int ti = 0; ti < 4; ++ti) {
                    if (ti < tile) {
                        const __nv_bfloat16* xh = X_bf + (size_t)tok_b[ti] * 2048 + k_base;
                        float2 f0;
                        {
                            const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
                            const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
                            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
                            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);
                            __nv_bfloat162 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            f0 = __bfloat1622float2(a0);
                        }
                        float2 f1;
                        {
                            const uint4 xr2 = *reinterpret_cast<const uint4*>(xh + 16);
                            const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 24);
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr2);
                            const __nv_bfloat162* x3 = reinterpret_cast<const __nv_bfloat162*>(&xr3);
                            __nv_bfloat162 a1 = __hmul2(w8, x2[0]);
                            a1 = __hfma2(w9, x2[1], a1); a1 = __hfma2(w10, x2[2], a1); a1 = __hfma2(w11, x2[3], a1);
                            a1 = __hfma2(w12, x3[0], a1); a1 = __hfma2(w13, x3[1], a1); a1 = __hfma2(w14, x3[2], a1);
                            a1 = __hfma2(w15, x3[3], a1);
                            f1 = __bfloat1622float2(a1);
                        }
                        g_acc[ti] = fmaf(f0.x + f0.y, gs.x, fmaf(f1.x + f1.y, gs.y, g_acc[ti]));
                    }
                }
            }

            // Pass B: Up weights (reuses same 16 weight registers; X_bf hot in L1!)
            {
                const uint4 ur = ld_cs_u4(u_ptr + i);
                const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ur);
                const float2 us = fp8x2_to_f2(ld_cs_u16_sm120(us_ptr + i));
                const __nv_bfloat162 w0  = decode_fp4x2_to_bf16x2_sm120(ub[0]);
                const __nv_bfloat162 w1  = decode_fp4x2_to_bf16x2_sm120(ub[1]);
                const __nv_bfloat162 w2  = decode_fp4x2_to_bf16x2_sm120(ub[2]);
                const __nv_bfloat162 w3  = decode_fp4x2_to_bf16x2_sm120(ub[3]);
                const __nv_bfloat162 w4  = decode_fp4x2_to_bf16x2_sm120(ub[4]);
                const __nv_bfloat162 w5  = decode_fp4x2_to_bf16x2_sm120(ub[5]);
                const __nv_bfloat162 w6  = decode_fp4x2_to_bf16x2_sm120(ub[6]);
                const __nv_bfloat162 w7  = decode_fp4x2_to_bf16x2_sm120(ub[7]);
                const __nv_bfloat162 w8  = decode_fp4x2_to_bf16x2_sm120(ub[8]);
                const __nv_bfloat162 w9  = decode_fp4x2_to_bf16x2_sm120(ub[9]);
                const __nv_bfloat162 w10 = decode_fp4x2_to_bf16x2_sm120(ub[10]);
                const __nv_bfloat162 w11 = decode_fp4x2_to_bf16x2_sm120(ub[11]);
                const __nv_bfloat162 w12 = decode_fp4x2_to_bf16x2_sm120(ub[12]);
                const __nv_bfloat162 w13 = decode_fp4x2_to_bf16x2_sm120(ub[13]);
                const __nv_bfloat162 w14 = decode_fp4x2_to_bf16x2_sm120(ub[14]);
                const __nv_bfloat162 w15 = decode_fp4x2_to_bf16x2_sm120(ub[15]);

                #pragma unroll
                for (int ti = 0; ti < 4; ++ti) {
                    if (ti < tile) {
                        const __nv_bfloat16* xh = X_bf + (size_t)tok_b[ti] * 2048 + k_base;
                        float2 f0;
                        {
                            const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
                            const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
                            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
                            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);
                            __nv_bfloat162 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            f0 = __bfloat1622float2(a0);
                        }
                        float2 f1;
                        {
                            const uint4 xr2 = *reinterpret_cast<const uint4*>(xh + 16);
                            const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 24);
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr2);
                            const __nv_bfloat162* x3 = reinterpret_cast<const __nv_bfloat162*>(&xr3);
                            __nv_bfloat162 a1 = __hmul2(w8, x2[0]);
                            a1 = __hfma2(w9, x2[1], a1); a1 = __hfma2(w10, x2[2], a1); a1 = __hfma2(w11, x2[3], a1);
                            a1 = __hfma2(w12, x3[0], a1); a1 = __hfma2(w13, x3[1], a1); a1 = __hfma2(w14, x3[2], a1);
                            a1 = __hfma2(w15, x3[3], a1);
                            f1 = __bfloat1622float2(a1);
                        }
                        u_acc[ti] = fmaf(f0.x + f0.y, us.x, fmaf(f1.x + f1.y, us.y, u_acc[ti]));
                    }
                }
            }
        }

        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (ti < tile) {
                const float g_sum = warp_reduce_sum(g_acc[ti]) * gts;
                const float u_sum = warp_reduce_sum(u_acc[ti]) * uts;
                if (lane == 0) {
                    mid_out_bf[(size_t)ts_id[ti] * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
                }
            }
        }
    }
    pdl_launch_dependents();
}

// Speculative MTP (B = 2, 3, 4) NVFP4 MoE down_proj + reduce:
//   - 0 bytes SMEM, 0 __syncthreads(), direct register BF16x2 decode (immune to SwiGLU > 65504!)
//   - 8 half-warps = 8 rows/block (128 threads/block) -> Grid: (256, max_active_experts, 1)
extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_down_reduce_b4_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ active_experts,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    float* __restrict__ out
) {
    pdl_wait_primary();

    const int act_idx = blockIdx.y;
    if (act_idx >= active_experts[256]) return;

    const int e = active_experts[act_idx];
    const int start = expert_offsets[e];
    const int cnt = expert_counts[e];
    const int half_id = threadIdx.x >> 4; // 0..7 (8 rows/block)
    const int hlane = threadIdx.x & 15;   // 0..15 (16 * 32 = 512 K)
    const int row = blockIdx.x * 8 + half_id;
    if (row >= 2048) return;

    const size_t row_off_u8 = ((size_t)e * 2048 + row) * 256;
    const size_t row_off_sc = ((size_t)e * 2048 + row) * 32;
    const uint4 raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + row_off_u8) + hlane);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + row_off_sc) + hlane));
    const float dts = down_ts[e];

    const __nv_bfloat162 w0  = decode_fp4x2_to_bf16x2_sm120(bytes[0]);
    const __nv_bfloat162 w1  = decode_fp4x2_to_bf16x2_sm120(bytes[1]);
    const __nv_bfloat162 w2  = decode_fp4x2_to_bf16x2_sm120(bytes[2]);
    const __nv_bfloat162 w3  = decode_fp4x2_to_bf16x2_sm120(bytes[3]);
    const __nv_bfloat162 w4  = decode_fp4x2_to_bf16x2_sm120(bytes[4]);
    const __nv_bfloat162 w5  = decode_fp4x2_to_bf16x2_sm120(bytes[5]);
    const __nv_bfloat162 w6  = decode_fp4x2_to_bf16x2_sm120(bytes[6]);
    const __nv_bfloat162 w7  = decode_fp4x2_to_bf16x2_sm120(bytes[7]);
    const __nv_bfloat162 w8  = decode_fp4x2_to_bf16x2_sm120(bytes[8]);
    const __nv_bfloat162 w9  = decode_fp4x2_to_bf16x2_sm120(bytes[9]);
    const __nv_bfloat162 w10 = decode_fp4x2_to_bf16x2_sm120(bytes[10]);
    const __nv_bfloat162 w11 = decode_fp4x2_to_bf16x2_sm120(bytes[11]);
    const __nv_bfloat162 w12 = decode_fp4x2_to_bf16x2_sm120(bytes[12]);
    const __nv_bfloat162 w13 = decode_fp4x2_to_bf16x2_sm120(bytes[13]);
    const __nv_bfloat162 w14 = decode_fp4x2_to_bf16x2_sm120(bytes[14]);
    const __nv_bfloat162 w15 = decode_fp4x2_to_bf16x2_sm120(bytes[15]);

    for (int ti = 0; ti < cnt; ++ti) {
        const int ts_id = sorted_tok_slot[start + ti];
        const int b = ts_id >> 3;
        const float rw = topk_weights[ts_id] * dts;
        const __nv_bfloat16* mh = mid_in_bf + (size_t)ts_id * 512 + (hlane << 5);
        float2 f0;
        {
            const uint4 mr0 = *reinterpret_cast<const uint4*>(mh);
            const uint4 mr1 = *reinterpret_cast<const uint4*>(mh + 8);
            const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
            const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
            __nv_bfloat162 a0 = __hmul2(w0, m0[0]);
            a0 = __hfma2(w1, m0[1], a0); a0 = __hfma2(w2, m0[2], a0); a0 = __hfma2(w3, m0[3], a0);
            a0 = __hfma2(w4, m1[0], a0); a0 = __hfma2(w5, m1[1], a0); a0 = __hfma2(w6, m1[2], a0);
            a0 = __hfma2(w7, m1[3], a0);
            f0 = __bfloat1622float2(a0);
        }
        float2 f1;
        {
            const uint4 mr2 = *reinterpret_cast<const uint4*>(mh + 16);
            const uint4 mr3 = *reinterpret_cast<const uint4*>(mh + 24);
            const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
            const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);
            __nv_bfloat162 a1 = __hmul2(w8, m2[0]);
            a1 = __hfma2(w9, m2[1], a1); a1 = __hfma2(w10, m2[2], a1); a1 = __hfma2(w11, m2[3], a1);
            a1 = __hfma2(w12, m3[0], a1); a1 = __hfma2(w13, m3[1], a1); a1 = __hfma2(w14, m3[2], a1);
            a1 = __hfma2(w15, m3[3], a1);
            f1 = __bfloat1622float2(a1);
        }
        float v = fmaf(f0.x + f0.y, sc.x, (f1.x + f1.y) * sc.y);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (hlane == 0) {
            atomicAdd(&out[(size_t)b * 2048 + row], v * rw);
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// 17. FP8 E4M3 KV CACHE KERNELS (2x LESS VRAM BANDWIDTH & 2x MORE CONTEXT)
//     + DEVICE-POINTER `d_seq_pos` VARIANTS FOR SINGLE-GRAPH 40-LAYER CAPTURE!
// ============================================================================

template <bool DO_PDL_WAIT = true>
__device__ __forceinline__ void full_attn_prep_mrope_kv_fp8_d256_impl(
    const float* __restrict__ q_and_gate,       // [B, 16, 512]
    const float* __restrict__ k_in,             // [B, 2, 256]
    const float* __restrict__ v_in,             // [B, 2, 256]
    const __nv_bfloat16* __restrict__ q_norm_w, // [256] bf16
    const __nv_bfloat16* __restrict__ k_norm_w, // [256] bf16
    const int32_t* __restrict__ pos_t,          // [B] (nullable -> defaults to start_pos + t)
    const int32_t* __restrict__ pos_h,          // [B] (nullable -> defaults to start_pos + t)
    const int32_t* __restrict__ pos_w,          // [B] (nullable -> defaults to start_pos + t)
    float* __restrict__ q_rot_out,              // [B, 16, 256] f32 (scaled by 1/sqrt(256) and rotated)
    float* __restrict__ gate_out,               // [B, 16, 256] f32
    uint8_t* __restrict__ k_cache_fp8,          // [max_seq, 2, 256] fp8 e4m3
    float* __restrict__ k_scales,               // [max_seq, 2] f32
    uint8_t* __restrict__ v_cache_fp8,          // [max_seq, 2, 256] fp8 e4m3
    float* __restrict__ v_scales,               // [max_seq, 2] f32
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int kvh = qh >> 3;
    const int pos = start_pos + t;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];
    __shared__ float s_red_v[8];
    __shared__ float s_inv_sc[2];

    if constexpr (DO_PDL_WAIT) {
        pdl_wait_primary();
    }

    // Step 1: Q GemmaRMSNorm (scaled by 1/sqrt(256)) + gate extract + interleaved 3D mRoPE
    const float qr = q_and_gate[(size_t)t * 8192 + qh * 512 + tid];
    gate_out[(size_t)t * 4096 + qh * 256 + tid] = q_and_gate[(size_t)t * 8192 + qh * 512 + 256 + tid];

    const float qsq_w = warp_reduce_sum(qr * qr);
    if (lane == 0) s_red[warp_id] = qsq_w;
    __syncthreads();
    if (tid < 32) {
        const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
        if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f) * rsqrtf(256.0f);
    }
    __syncthreads();
    s_q[tid] = qr * s_red[0] * (1.0f + __bfloat162float(q_norm_w[tid]));
    __syncthreads();

    float rot_c = 1.0f;
    float rot_s = 0.0f;
    if (tid < 32) {
        const int rem3 = tid % 3;
        const int32_t default_p = (int32_t)pos;
        const int32_t p = (rem3 == 1)
            ? ((pos_h != nullptr) ? pos_h[t] : default_p)
            : ((rem3 == 2 && tid < 30)
                ? ((pos_w != nullptr) ? pos_w[t] : default_p)
                : ((pos_t != nullptr) ? pos_t[t] : default_p));
        mrope_sincos_d64(p, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();
    q_rot_out[(size_t)t * 4096 + qh * 256 + tid] = s_q[tid];

    // Step 2: K GemmaRMSNorm + interleaved 3D mRoPE + dynamic FP8 E4M3 K & V quantize (leader block only)
    if ((qh & 7) == 0) {
        const float kr = k_in[(size_t)t * 512 + kvh * 256 + tid];
        const float ksq_w = warp_reduce_sum(kr * kr);
        if (lane == 0) s_red[warp_id] = ksq_w;
        __syncthreads();
        if (tid < 32) {
            const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f);
        }
        __syncthreads();
        s_k[tid] = kr * s_red[0] * (1.0f + __bfloat162float(k_norm_w[tid]));
        __syncthreads();
        if (tid < 32) {
            const float k0 = s_k[tid];
            const float k1 = s_k[tid + 32];
            s_k[tid]      = k0 * rot_c - k1 * rot_s;
            s_k[tid + 32] = k0 * rot_s + k1 * rot_c;
        }
        __syncthreads();

        const float k_val = s_k[tid];
        const float v_val = v_in[(size_t)t * 512 + kvh * 256 + tid];
        const float k_wmax = warp_reduce_max_sm120(fabsf(k_val));
        const float v_wmax = warp_reduce_max_sm120(fabsf(v_val));
        if (lane == 0) {
            s_red[warp_id] = k_wmax;
            s_red_v[warp_id] = v_wmax;
        }
        __syncthreads();
        if (tid < 32) {
            const float k_max = warp_reduce_max_sm120((tid < 8) ? s_red[tid] : 0.0f);
            const float v_max = warp_reduce_max_sm120((tid < 8) ? s_red_v[tid] : 0.0f);
            if (tid == 0) {
                // Guard reciprocal with 1e-30f floor so subnormal heads never overflow 448.0f / max -> +inf
                // (which would turn 0.0f lanes into 0.0f * inf = NaN).
                const float k_sc = (k_max > 1e-30f) ? (k_max * (1.0f / 448.0f)) : 1.0f;
                const float v_sc = (v_max > 1e-30f) ? (v_max * (1.0f / 448.0f)) : 1.0f;
                k_scales[(size_t)pos * 2 + kvh] = k_sc;
                v_scales[(size_t)pos * 2 + kvh] = v_sc;
                s_inv_sc[0] = (k_max > 1e-30f) ? (448.0f / k_max) : 0.0f;
                s_inv_sc[1] = (v_max > 1e-30f) ? (448.0f / v_max) : 0.0f;
            }
        }
        __syncthreads();

        const size_t kv_off = (size_t)pos * 512 + kvh * 256 + tid;
        k_cache_fp8[kv_off] = f32_to_fp8_e4m3_sm120(k_val * s_inv_sc[0]);
        v_cache_fp8[kv_off] = f32_to_fp8_e4m3_sm120(v_val * s_inv_sc[1]);
    }
    pdl_launch_dependents();
}

// Phase 1: Q/K GemmaRMSNorm + exact interleaved 3D mRoPE + dynamic per-token-head FP8 E4M3 KV write.
// Scale computed dynamically per (pos, kvh) as max_abs / 448.0f for zero clipping and near-BF16 parity.
// Grid: (16, B, 1), Block: (256, 1, 1).
extern "C" __global__ void full_attn_prep_mrope_kv_fp8_d256(
    const float* __restrict__ q_and_gate,       // [B, 16, 512]
    const float* __restrict__ k_in,             // [B, 2, 256]
    const float* __restrict__ v_in,             // [B, 2, 256]
    const __nv_bfloat16* __restrict__ q_norm_w, // [256] bf16
    const __nv_bfloat16* __restrict__ k_norm_w, // [256] bf16
    const int32_t* __restrict__ pos_t,          // [B]
    const int32_t* __restrict__ pos_h,          // [B]
    const int32_t* __restrict__ pos_w,          // [B]
    float* __restrict__ q_rot_out,              // [B, 16, 256] f32
    float* __restrict__ gate_out,               // [B, 16, 256] f32
    uint8_t* __restrict__ k_cache_fp8,          // [max_seq, 2, 256] fp8 e4m3
    float* __restrict__ k_scales,               // [max_seq, 2] f32
    uint8_t* __restrict__ v_cache_fp8,          // [max_seq, 2, 256] fp8 e4m3
    float* __restrict__ v_scales,               // [max_seq, 2] f32
    int start_pos,
    int B
) {
    full_attn_prep_mrope_kv_fp8_d256_impl(
        q_and_gate, k_in, v_in, q_norm_w, k_norm_w, pos_t, pos_h, pos_w,
        q_rot_out, gate_out, k_cache_fp8, k_scales, v_cache_fp8, v_scales,
        start_pos, B
    );
}

// Device-pointer `d_seq_pos` variant of full_attn_prep_mrope_kv_fp8_d256 for single-graph capture!
// Reads `start_pos = d_seq_pos[0]` directly from GPU memory so ONE CUDA Graph covers all 40 layers.
// Grid: (16, B, 1), Block: (256, 1, 1).
extern "C" __global__ void full_attn_prep_mrope_kv_fp8_d256_devpos(
    const float* __restrict__ q_and_gate,       // [B, 16, 512]
    const float* __restrict__ k_in,             // [B, 2, 256]
    const float* __restrict__ v_in,             // [B, 2, 256]
    const __nv_bfloat16* __restrict__ q_norm_w, // [256] bf16
    const __nv_bfloat16* __restrict__ k_norm_w, // [256] bf16
    const int32_t* __restrict__ pos_t,          // [B] (nullable -> defaults to d_seq_pos[0] + t)
    const int32_t* __restrict__ pos_h,          // [B] (nullable -> defaults to d_seq_pos[0] + t)
    const int32_t* __restrict__ pos_w,          // [B] (nullable -> defaults to d_seq_pos[0] + t)
    float* __restrict__ q_rot_out,              // [B, 16, 256] f32
    float* __restrict__ gate_out,               // [B, 16, 256] f32
    uint8_t* __restrict__ k_cache_fp8,          // [max_seq, 2, 256] fp8 e4m3
    float* __restrict__ k_scales,               // [max_seq, 2] f32
    uint8_t* __restrict__ v_cache_fp8,          // [max_seq, 2, 256] fp8 e4m3
    float* __restrict__ v_scales,               // [max_seq, 2] f32
    const int32_t* __restrict__ d_seq_pos,      // [1] device-resident start_pos
    int B
) {
    pdl_wait_primary();
    const int start_pos = d_seq_pos[0];
    full_attn_prep_mrope_kv_fp8_d256_impl<false>(
        q_and_gate, k_in, v_in, q_norm_w, k_norm_w, pos_t, pos_h, pos_w,
        q_rot_out, gate_out, k_cache_fp8, k_scales, v_cache_fp8, v_scales,
        start_pos, B
    );
}

template <bool DO_PDL_WAIT = true>
__device__ __forceinline__ void full_attn_flash_fp8_d256_impl(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int kvh = qh >> 3;
    const int pos = start_pos + t;

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][264];

    if constexpr (DO_PDL_WAIT) {
        pdl_wait_primary();
    }

    const int d_base = lane << 3; // 8 contiguous dims per lane (64-bit uint2 FP8 load!)
    const float* q_head = q_rot + (size_t)t * 4096 + qh * 256 + d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_head);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + 4);

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = warp_id; kp <= pos; kp += 8) {
        const size_t kv_base = (size_t)kp * 512 + kvh * 256 + d_base;
        // Normal cacheable loads preserve 8x GQA (and B-way prefill) L2 cache reuse on 96 MiB L2.
        const uint2 kraw = *reinterpret_cast<const uint2*>(k_cache_fp8 + kv_base);
        const uint16_t* kp2 = reinterpret_cast<const uint16_t*>(&kraw);
        const float2 k0 = fp8x2_to_f2(kp2[0]);
        const float2 k1 = fp8x2_to_f2(kp2[1]);
        const float2 k2 = fp8x2_to_f2(kp2[2]);
        const float2 k3 = fp8x2_to_f2(kp2[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        const float k_sc = k_scales[(size_t)kp * 2 + kvh];
        const float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0) * k_sc;

        const float new_max = (l_sum > 0.0f) ? fmaxf(m_max, score) : score;
        const float exp_old = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
        const float exp_cur = __expf(score - new_max);
        const float ev = exp_cur * v_scales[(size_t)kp * 2 + kvh];

        const uint2 vraw = *reinterpret_cast<const uint2*>(v_cache_fp8 + kv_base);
        const uint16_t* vp2 = reinterpret_cast<const uint16_t*>(&vraw);
        const float2 v0 = fp8x2_to_f2(vp2[0]);
        const float2 v1 = fp8x2_to_f2(vp2[1]);
        const float2 v2 = fp8x2_to_f2(vp2[2]);
        const float2 v3 = fp8x2_to_f2(vp2[3]);

        o0 = fmaf(ev, v0.x, o0 * exp_old);
        o1 = fmaf(ev, v0.y, o1 * exp_old);
        o2 = fmaf(ev, v1.x, o2 * exp_old);
        o3 = fmaf(ev, v1.y, o3 * exp_old);
        o4 = fmaf(ev, v2.x, o4 * exp_old);
        o5 = fmaf(ev, v2.y, o5 * exp_old);
        o6 = fmaf(ev, v3.x, o6 * exp_old);
        o7 = fmaf(ev, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    s_wo[warp_id][d_base]     = o0;
    s_wo[warp_id][d_base + 1] = o1;
    s_wo[warp_id][d_base + 2] = o2;
    s_wo[warp_id][d_base + 3] = o3;
    s_wo[warp_id][d_base + 4] = o4;
    s_wo[warp_id][d_base + 5] = o5;
    s_wo[warp_id][d_base + 6] = o6;
    s_wo[warp_id][d_base + 7] = o7;
    __syncthreads();

    float g_max = -3.402823466e+38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wl[w] > 0.0f) g_max = fmaxf(g_max, s_wm[w]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][tid], scale_w, g_o);
    }
    const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
    out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
    pdl_launch_dependents();
}

// Phase 2 (Prefill & General Causal FlashAttention over FP8 E4M3 KV cache, full context):
// Uses native Blackwell __nv_cvt_fp8x2_to_halfraw2 (via fp8x2_to_f2) and 64-bit coalesced KV loads.
// Grid: (16, B, 1), Block: (256, 1, 1).
extern "C" __global__ void full_attn_flash_fp8_d256(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32
    int start_pos,
    int B
) {
    full_attn_flash_fp8_d256_impl(
        q_rot, gate_in, k_cache_fp8, k_scales, v_cache_fp8, v_scales, out, start_pos, B
    );
}

// Device-pointer `d_seq_pos` variant of full_attn_flash_fp8_d256 for B=2..4 MTP single-graph capture!
// Grid: (16, B, 1), Block: (256, 1, 1).
extern "C" __global__ void full_attn_flash_fp8_d256_devpos(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32
    const int32_t* __restrict__ d_seq_pos,  // [1] device-resident start_pos
    int B
) {
    pdl_wait_primary();
    const int start_pos = d_seq_pos[0];
    full_attn_flash_fp8_d256_impl<false>(
        q_rot, gate_in, k_cache_fp8, k_scales, v_cache_fp8, v_scales, out, start_pos, B
    );
}

template <bool DO_PDL_WAIT = true>
__device__ __forceinline__ void fused_full_attn_decode_fp8_d256_impl(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32 (used when gridDim.y == 1)
    float* __restrict__ partial_out,        // [B, 16, num_splits, 256] f32 (used when gridDim.y > 1)
    float* __restrict__ partial_m,          // [B, 16, num_splits] f32
    float* __restrict__ partial_l,          // [B, 16, num_splits] f32
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int t = blockIdx.z;
    if (t >= B) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int kvh = qh >> 3;
    const int pos = start_pos + t;
    const int total_kv = pos + 1;

    const int kp_start = (total_kv * split_id) / num_splits;
    const int kp_end   = (total_kv * (split_id + 1)) / num_splits;

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][264];

    if constexpr (DO_PDL_WAIT) {
        pdl_wait_primary();
    }

    const int d_base = lane << 3;
    const float* q_head = q_rot + (size_t)t * 4096 + qh * 256 + d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_head);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + 4);

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = kp_start + warp_id; kp < kp_end; kp += 8) {
        const size_t kv_base = (size_t)kp * 512 + kvh * 256 + d_base;
        // Normal cacheable loads preserve 8x GQA L2 reuse across the 8 query heads sharing each KV head.
        const uint2 kraw = *reinterpret_cast<const uint2*>(k_cache_fp8 + kv_base);
        const uint16_t* kp2 = reinterpret_cast<const uint16_t*>(&kraw);
        const float2 k0 = fp8x2_to_f2(kp2[0]);
        const float2 k1 = fp8x2_to_f2(kp2[1]);
        const float2 k2 = fp8x2_to_f2(kp2[2]);
        const float2 k3 = fp8x2_to_f2(kp2[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        const float k_sc = k_scales[(size_t)kp * 2 + kvh];
        const float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0) * k_sc;

        const float new_max = (l_sum > 0.0f) ? fmaxf(m_max, score) : score;
        const float exp_old = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
        const float exp_cur = __expf(score - new_max);
        const float ev = exp_cur * v_scales[(size_t)kp * 2 + kvh];

        const uint2 vraw = *reinterpret_cast<const uint2*>(v_cache_fp8 + kv_base);
        const uint16_t* vp2 = reinterpret_cast<const uint16_t*>(&vraw);
        const float2 v0 = fp8x2_to_f2(vp2[0]);
        const float2 v1 = fp8x2_to_f2(vp2[1]);
        const float2 v2 = fp8x2_to_f2(vp2[2]);
        const float2 v3 = fp8x2_to_f2(vp2[3]);

        o0 = fmaf(ev, v0.x, o0 * exp_old);
        o1 = fmaf(ev, v0.y, o1 * exp_old);
        o2 = fmaf(ev, v1.x, o2 * exp_old);
        o3 = fmaf(ev, v1.y, o3 * exp_old);
        o4 = fmaf(ev, v2.x, o4 * exp_old);
        o5 = fmaf(ev, v2.y, o5 * exp_old);
        o6 = fmaf(ev, v3.x, o6 * exp_old);
        o7 = fmaf(ev, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    s_wo[warp_id][d_base]     = o0;
    s_wo[warp_id][d_base + 1] = o1;
    s_wo[warp_id][d_base + 2] = o2;
    s_wo[warp_id][d_base + 3] = o3;
    s_wo[warp_id][d_base + 4] = o4;
    s_wo[warp_id][d_base + 5] = o5;
    s_wo[warp_id][d_base + 6] = o6;
    s_wo[warp_id][d_base + 7] = o7;
    __syncthreads();

    float g_max = -3.402823466e+38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wl[w] > 0.0f) g_max = fmaxf(g_max, s_wm[w]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][tid], scale_w, g_o);
    }

    if (num_splits == 1) {
        const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
        out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
    } else {
        const size_t head_slot = ((size_t)t * 16 + qh) * num_splits + split_id;
        partial_out[head_slot * 256 + tid] = g_o;
        if (tid == 0) {
            partial_m[head_slot] = g_max;
            partial_l[head_slot] = g_l;
        }
    }
    pdl_launch_dependents();
}

// Low-latency Split-KV FP8 Decode Attention saturating all 170 SMs on long sequences!
//   - Grid: (16, num_splits, B), Block: (256, 1, 1)
//   - When num_splits == 1: writes final gated output directly to `out` (zero extra pass).
//   - When num_splits > 1: writes per-split (partial_m, partial_l, partial_out) for
//     `full_attn_splitkv_reduce_d256` to merge in ~2 us.
extern "C" __global__ void fused_full_attn_decode_fp8_d256(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32 (used when gridDim.y == 1)
    float* __restrict__ partial_out,        // [B, 16, num_splits, 256] f32 (used when gridDim.y > 1)
    float* __restrict__ partial_m,          // [B, 16, num_splits] f32
    float* __restrict__ partial_l,          // [B, 16, num_splits] f32
    int start_pos,
    int B
) {
    fused_full_attn_decode_fp8_d256_impl(
        q_rot, gate_in, k_cache_fp8, k_scales, v_cache_fp8, v_scales,
        out, partial_out, partial_m, partial_l, start_pos, B
    );
}

// Device-pointer `d_seq_pos` variant of fused_full_attn_decode_fp8_d256 for single-graph B=1..4!
// Grid: (16, num_splits, B), Block: (256, 1, 1).
extern "C" __global__ void fused_full_attn_decode_fp8_d256_devpos(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32 (used when gridDim.y == 1)
    float* __restrict__ partial_out,        // [B, 16, num_splits, 256] f32 (used when gridDim.y > 1)
    float* __restrict__ partial_m,          // [B, 16, num_splits] f32
    float* __restrict__ partial_l,          // [B, 16, num_splits] f32
    const int32_t* __restrict__ d_seq_pos,  // [1] device-resident start_pos
    int B
) {
    pdl_wait_primary();
    const int start_pos = d_seq_pos[0];
    fused_full_attn_decode_fp8_d256_impl<false>(
        q_rot, gate_in, k_cache_fp8, k_scales, v_cache_fp8, v_scales,
        out, partial_out, partial_m, partial_l, start_pos, B
    );
}

// Companion Split-KV online-softmax merger for fused_full_attn_decode_fp8_d256 (num_splits > 1).
// Grid: (16, B, 1), Block: (256, 1, 1).
extern "C" __global__ void full_attn_splitkv_reduce_d256(
    const float* __restrict__ partial_out, // [B, 16, num_splits, 256] f32
    const float* __restrict__ partial_m,   // [B, 16, num_splits] f32
    const float* __restrict__ partial_l,   // [B, 16, num_splits] f32
    const float* __restrict__ gate_in,     // [B, 16, 256] f32
    float* __restrict__ out,               // [B, 16, 256] f32
    int num_splits,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;
    const size_t head_base = ((size_t)t * 16 + qh) * num_splits;

    pdl_wait_primary();

    float g_max = -3.402823466e+38f;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_l[head_base + s] > 0.0f) {
            g_max = fmaxf(g_max, partial_m[head_base + s]);
        }
    }

    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[head_base + s];
        if (ls > 0.0f) {
            const float scale_s = __expf(partial_m[head_base + s] - g_max);
            g_l = fmaf(ls, scale_s, g_l);
            g_o = fmaf(partial_out[(head_base + s) * 256 + tid], scale_s, g_o);
        }
    }

    const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
    out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
    pdl_launch_dependents();
}

// ============================================================================
// 18. FAST BF16 TILED ViT 2D-RoPE FLASHATTENTION (BLOCK_Q=8, BLOCK_K=32)
// ============================================================================

// Replaces scalar FP32 vit_2d_rope_attn_f32 for 10-photo prefill:
//   - 8 warps = 8 query tokens/block sharing 32-key BF16x2 SMEM tiles (8x fewer K/V global reads!)
//   - Vectorized BF16x2 __hmul2/__hfma2 Q*K dot product with FP32 online-softmax accumulation
//   - Preserves < 1e-2 BF16 parity against vit_2d_rope_attn_f32 and exact cu_seqlens isolation.
// Grid: (16, (N + 7) / 8, 1), Block: (256, 1, 1).
extern "C" __global__ void vit_2d_rope_attn_bf16_sm120(
    const float* __restrict__ qkv,          // [N, 3456] f32 (bias already applied)
    const float* __restrict__ cos_tbl,      // [N, 36] f32
    const float* __restrict__ sin_tbl,      // [N, 36] f32
    const int32_t* __restrict__ cu_seqlens, // [num_imgs + 1] int32
    float* __restrict__ attn_out,           // [N, 1152] f32
    int num_imgs,
    int N
) {
    const int h = blockIdx.x;
    if (h >= 16 || num_imgs <= 0 || N <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7 (8 query tokens per block)
    const int lane = tid & 31;    // 0..31
    const int q_tok = blockIdx.y * 8 + warp_id;
    const bool q_valid = (q_tok < N);

    // [32][36] BF16x2 tiles (~9.2 KiB SMEM): ZERO 32-bank conflicts on BOTH flat cooperative
    // loads (idx % 32 == tid % 32) AND per-warp inner reads ((kl*36 + lane) % 32 is a bijection)!
    __shared__ __nv_bfloat162 s_k[32][36];
    __shared__ __nv_bfloat162 s_v[32][36];
    __shared__ int s_seg_start[8];
    __shared__ int s_seg_end[8];
    __shared__ int s_tile_range[2];

    if (lane == 0) {
        if (q_valid) {
            int lo = 0;
            int hi = num_imgs;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (cu_seqlens[mid] <= q_tok) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            s_seg_start[warp_id] = cu_seqlens[lo];
            s_seg_end[warp_id] = cu_seqlens[lo + 1];
        } else {
            s_seg_start[warp_id] = N;
            s_seg_end[warp_id] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int t_start = N;
        int t_end = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_seg_start[w] < t_start) t_start = s_seg_start[w];
            if (s_seg_end[w] > t_end) t_end = s_seg_end[w];
        }
        s_tile_range[0] = t_start;
        s_tile_range[1] = t_end;
    }
    __syncthreads();

    const int seg_start = s_seg_start[warp_id];
    const int seg_end = s_seg_end[warp_id];
    const int tile_start = s_tile_range[0];
    const int tile_end = s_tile_range[1];

    // Each lane holds pair p0 = lane (dims lane, lane+36); lanes 0..3 also hold p1 = 32+lane.
    const int p0 = lane;
    const bool has_p1 = (lane < 4);
    const int p1 = 32 + lane;
    const float scale = rsqrtf(72.0f);

    __nv_bfloat162 q0_bf2 = __floats2bfloat162_rn(0.0f, 0.0f);
    __nv_bfloat162 q1_bf2 = __floats2bfloat162_rn(0.0f, 0.0f);
    if (q_valid) {
        const float* q_ptr = qkv + (size_t)q_tok * 3456 + h * 72;
        const float* qc_ptr = cos_tbl + (size_t)q_tok * 36;
        const float* qs_ptr = sin_tbl + (size_t)q_tok * 36;
        {
            const float q0 = q_ptr[p0];
            const float q1 = q_ptr[p0 + 36];
            const float c = qc_ptr[p0];
            const float s = qs_ptr[p0];
            q0_bf2 = __floats2bfloat162_rn((q0 * c - q1 * s) * scale, (q1 * c + q0 * s) * scale);
        }
        if (has_p1) {
            const float q2 = q_ptr[p1];
            const float q3 = q_ptr[p1 + 36];
            const float c = qc_ptr[p1];
            const float s = qs_ptr[p1];
            q1_bf2 = __floats2bfloat162_rn((q2 * c - q3 * s) * scale, (q3 * c + q2 * s) * scale);
        }
    }

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0_lo = 0.0f, o0_hi = 0.0f, o1_lo = 0.0f, o1_hi = 0.0f;

    for (int kb = tile_start; kb < tile_end; kb += 32) {
        const int tile_len = min(32, tile_end - kb);
        const int total_pairs = tile_len * 36;

        // Cooperatively load + 2D-RoPE rotate BLOCK_K=32 keys & values into BF16x2 SMEM tiles.
        for (int idx = tid; idx < total_pairs; idx += 256) {
            const int kl = idx / 36;
            const int p = idx - kl * 36;
            const int kt = kb + kl;
            const float* k_ptr = qkv + (size_t)kt * 3456 + 1152 + h * 72;
            const float* v_ptr = qkv + (size_t)kt * 3456 + 2304 + h * 72;
            const float c = cos_tbl[(size_t)kt * 36 + p];
            const float s = sin_tbl[(size_t)kt * 36 + p];
            const float k0 = k_ptr[p];
            const float k1 = k_ptr[p + 36];
            s_k[kl][p] = __floats2bfloat162_rn(k0 * c - k1 * s, k1 * c + k0 * s);
            s_v[kl][p] = __floats2bfloat162_rn(v_ptr[p], v_ptr[p + 36]);
        }
        __syncthreads();

        if (q_valid) {
            for (int kl = 0; kl < tile_len; ++kl) {
                const int kt = kb + kl;
                if (kt < seg_start || kt >= seg_end) continue;

                const float2 pf0 = __bfloat1622float2(__hmul2(q0_bf2, s_k[kl][p0]));
                float dot = pf0.x + pf0.y;
                if (has_p1) {
                    const float2 pf1 = __bfloat1622float2(__hmul2(q1_bf2, s_k[kl][p1]));
                    dot += pf1.x + pf1.y;
                }
                const float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0);

                const float new_max = (l_sum > 0.0f) ? fmaxf(m_max, score) : score;
                const float exp_old = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
                const float exp_cur = __expf(score - new_max);

                const float2 vf0 = __bfloat1622float2(s_v[kl][p0]);
                o0_lo = fmaf(exp_cur, vf0.x, o0_lo * exp_old);
                o0_hi = fmaf(exp_cur, vf0.y, o0_hi * exp_old);
                if (has_p1) {
                    const float2 vf1 = __bfloat1622float2(s_v[kl][p1]);
                    o1_lo = fmaf(exp_cur, vf1.x, o1_lo * exp_old);
                    o1_hi = fmaf(exp_cur, vf1.y, o1_hi * exp_old);
                }
                l_sum = l_sum * exp_old + exp_cur;
                m_max = new_max;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = 1.0f / fmaxf(l_sum, 1e-6f);
        float* out_ptr = attn_out + (size_t)q_tok * 1152 + h * 72;
        out_ptr[p0]      = o0_lo * inv_l;
        out_ptr[p0 + 36] = o0_hi * inv_l;
        if (has_p1) {
            out_ptr[p1]      = o1_lo * inv_l;
            out_ptr[p1 + 36] = o1_hi * inv_l;
        }
    }
}

// ============================================================================
// 19. FAST GPU FP8-TO-F32 ENGRAM DEQUANT KERNEL
// ============================================================================

// Accepts raw FP8 E4M3 n-gram rows ([B, 2048] -> 4x smaller PCIe 5.0 H2D transfer) and
// dequantizes to F32 on GPU using native Blackwell __nv_cvt_fp8x2_to_halfraw2 right before Layer 1 PLE.
// Grid: ((total / 16 + 255) / 256, 1, 1) (grid-stride safe for any launch size), Block: (256, 1, 1).
extern "C" __global__ void dequant_fp8_engram_to_f32(
    const uint8_t* __restrict__ src_fp8,
    float* __restrict__ dst_f32,
    float weight_scale,
    int total
) {
    if (total <= 0) return;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int vec_count = total >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(src_fp8);
    float4* dst_v = reinterpret_cast<float4*>(dst_f32);

    for (int i = tid; i < vec_count; i += stride) {
        const uint4 raw = ld_cs_u4(src_v + i);
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
        const float2 f0 = fp8x2_to_f2(pairs[0]);
        const float2 f1 = fp8x2_to_f2(pairs[1]);
        const float2 f2 = fp8x2_to_f2(pairs[2]);
        const float2 f3 = fp8x2_to_f2(pairs[3]);
        const float2 f4 = fp8x2_to_f2(pairs[4]);
        const float2 f5 = fp8x2_to_f2(pairs[5]);
        const float2 f6 = fp8x2_to_f2(pairs[6]);
        const float2 f7 = fp8x2_to_f2(pairs[7]);
        const size_t base = (size_t)i << 2;
        dst_v[base]     = make_float4(f0.x * weight_scale, f0.y * weight_scale, f1.x * weight_scale, f1.y * weight_scale);
        dst_v[base + 1] = make_float4(f2.x * weight_scale, f2.y * weight_scale, f3.x * weight_scale, f3.y * weight_scale);
        dst_v[base + 2] = make_float4(f4.x * weight_scale, f4.y * weight_scale, f5.x * weight_scale, f5.y * weight_scale);
        dst_v[base + 3] = make_float4(f6.x * weight_scale, f6.y * weight_scale, f7.x * weight_scale, f7.y * weight_scale);
    }

    const int tail_start = vec_count << 4;
    for (int idx = tail_start + tid; idx < total; idx += stride) {
        const uint16_t pair = (uint16_t)src_fp8[idx];
        dst_f32[idx] = fp8x2_to_f2(pair).x * weight_scale;
    }
}

// Architecture A / Item D: GPU-Direct ATS Engram fused gather + FP8 E4M3 -> F32 dequantization.
// Reads resident `mmap(MAP_SHARED)` Engram shards directly over GB10 host page tables
// (`CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 1`) with 1 warp per
// (token, head) issuing a single coalesced 128-byte read per head (32 lanes x 4 FP8 bytes).
// Grid: (batch_size, 16, 1), Block: (32, 1, 1).
extern "C" __global__ void engram_ats_gather_dequant_fp8_to_f32(
    const int32_t* __restrict__ token_ngrams,   // [batch_size, 3] normalized (tok_t, prev1, prev2)
    const uint64_t* __restrict__ shard_ptrs,    // [num_shards] host mmap virtual base addresses
    const int64_t* __restrict__ layer_mults,    // [3]
    const int64_t* __restrict__ head_offsets,   // [16]
    const int64_t* __restrict__ head_vocabs,    // [16]
    float* __restrict__ dst_f32,                // [batch_size, 2048]
    uint64_t rows_per_shard,
    uint64_t total_rows,
    float weight_scale,
    int batch_size
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (b >= batch_size || h >= 16 || lane >= 32) return;

    const int64_t tok_t = (int64_t)token_ngrams[b * 3 + 0];
    const int64_t prev1 = (int64_t)token_ngrams[b * 3 + 1];
    const int64_t prev2 = (int64_t)token_ngrams[b * 3 + 2];

    const int64_t bigram_mix = (tok_t * layer_mults[0]) ^ (prev1 * layer_mults[1]);
    const int64_t mix = (h < 8) ? bigram_mix : (bigram_mix ^ (prev2 * layer_mults[2]));

    const int64_t vocab = head_vocabs[h];
    int64_t rem = mix % vocab;
    if (rem < 0) rem += vocab;

    uint64_t global_row = (uint64_t)head_offsets[h] + (uint64_t)rem;
    if (global_row >= total_rows) {
        global_row = total_rows - 1;
    }

    const uint64_t shard_idx = global_row / rows_per_shard;
    const uint64_t row_in_shard = global_row % rows_per_shard;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(
        shard_ptrs[shard_idx] + row_in_shard * 128ull
    ) + lane * 4;

    uint32_t raw4;
    if ((((uintptr_t)src) & 3u) == 0u) {
        raw4 = *reinterpret_cast<const uint32_t*>(src);
    } else {
        raw4 = (uint32_t)src[0]
             | ((uint32_t)src[1] << 8)
             | ((uint32_t)src[2] << 16)
             | ((uint32_t)src[3] << 24);
    }
    const float2 f0 = fp8x2_to_f2((uint16_t)(raw4 & 0xffffu));
    const float2 f1 = fp8x2_to_f2((uint16_t)(raw4 >> 16));

    float4* dst_v = reinterpret_cast<float4*>(dst_f32 + ((size_t)b * 2048u) + ((size_t)h * 128u));
    dst_v[lane] = make_float4(
        f0.x * weight_scale,
        f0.y * weight_scale,
        f1.x * weight_scale,
        f1.y * weight_scale
    );
}

// Item E: Fast BF16 -> per-tensor FP8 E4M3 quantization for ViT weights & activations (enables
// full-rate 214 TFLOPS FP8 Tensor Core ViT GEMMs on Blackwell GB10).
// Step 1: reduce per-tensor absmax into `*d_scale = max(absmax / 448.0f, 1e-12f)`.
extern "C" __global__ void vit_bf16_absmax_scale_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ d_scale,
    int total
) {
    __shared__ float s_max[256];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    float local_max = 0.0f;
    // Vectorized 16-byte (8x BF16) loads saturate LPDDR5X bandwidth on GB10.
    const int vec_n = total >> 3;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
    for (int vi = gid; vi < vec_n; vi += stride) {
        const uint4 pack = src_v[vi];
        const __nv_bfloat16* elems = reinterpret_cast<const __nv_bfloat16*>(&pack);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = fabsf(__bfloat162float(elems[j]));
            if (v > local_max) local_max = v;
        }
    }
    const int tail_start = vec_n << 3;
    for (int i = tail_start + gid; i < total; i += stride) {
        const float v = fabsf(__bfloat162float(src[i]));
        if (v > local_max) local_max = v;
    }
    s_max[tid] = local_max;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && s_max[tid + off] > s_max[tid]) {
            s_max[tid] = s_max[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float scale = fmaxf(s_max[0] / 448.0f, 1e-12f);
        // Atomic float max for non-negative floats via int bitcast.
        atomicMax(reinterpret_cast<int*>(d_scale), __float_as_int(scale));
    }
}

// Step 2: vectorized BF16 -> FP8 E4M3 quantization (`q = clamp(x / scale, -448, 448)`).
extern "C" __global__ void vit_bf16_to_fp8_e4m3_tensor(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    const float* __restrict__ d_scale,
    int total
) {
    const float inv_scale = 1.0f / fmaxf(*d_scale, 1e-12f);
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int vec_n = total >> 3;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
    uint2* __restrict__ dst_v = reinterpret_cast<uint2*>(dst_fp8);
    for (int vi = gid; vi < vec_n; vi += stride) {
        const uint4 pack = src_v[vi];
        const __nv_bfloat16* elems = reinterpret_cast<const __nv_bfloat16*>(&pack);
        uint8_t q[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = __bfloat162float(elems[j]) * inv_scale;
            const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
            q[j] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
        }
        uint2 out_pack;
        out_pack.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8)
            | (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
        out_pack.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8)
            | (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
        dst_v[vi] = out_pack;
    }
    const int tail_start = vec_n << 3;
    for (int i = tail_start + gid; i < total; i += stride) {
        const float v = __bfloat162float(src[i]) * inv_scale;
        const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
        dst_fp8[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
    }
}

// ============================================================================
// 20. CUBLASLT BLOCK-16 NVFP4 PREFILL ACTIVATION QUANTIZATION (128x4 SWIZZLED)
// ============================================================================

// Quantizes F32 prefill activations [B, K] into:
//   - dst_packed:          [B, K/2] packed NVFP4 E2M1 nibbles (lo=even, hi=odd)
//   - dst_swizzled_scales: [pad128(B), pad4(K/16)] FP8 E4M3 scales in exact cuBLASLt 128x4
//                          (32 x 4 x 4) VEC16_UE4M3 swizzle layout, zeroing padding slots.
// Grid: ((pad4(K / 16) + 15) / 16, pad128(B), 1), Block: (256, 1, 1) (16 half-warps = 16 blocks/CTA).
extern "C" __global__ void quantize_f32_to_nvfp4_block16_swizzled(
    const float* __restrict__ src,            // [B, K] f32
    uint8_t* __restrict__ dst_packed,         // [B, K/2] nvfp4 e2m1
    uint8_t* __restrict__ dst_swizzled_scales,// [pad128(B), pad4(K/16)] fp8 e4m3
    float tensor_scale,
    int B,
    int K
) {
    if (B <= 0 || K <= 0) return;
    const int row = blockIdx.y;
    const int rows_padded = (B + 127) & ~127;
    if (row >= rows_padded) return;

    const int half_id = threadIdx.x >> 4; // 0..15
    const int hlane = threadIdx.x & 15;   // 0..15 (16 elements per block-16 group)
    const int k_block = blockIdx.x * 16 + half_id;
    const int k_blocks = K >> 4;
    const int k_blocks_padded = (k_blocks + 3) & ~3;

    const bool active = (row < B) && (k_block < k_blocks);
    const float v = active ? src[(size_t)row * K + (size_t)k_block * 16 + hlane] : 0.0f;

    // Half-warp uniform butterfly max reduction (all 32 lanes participate -> deadlock-free).
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const float raw_sc = (tensor_scale > 0.0f) ? ((amax * (1.0f / 6.0f)) / tensor_scale) : 0.0f;
    const uint8_t fp8_sc = active ? f32_to_fp8_e4m3_sm120(raw_sc) : 0u;

    const float eff_scale = fp8x2_to_f2((uint16_t)fp8_sc).x * tensor_scale;
    // Guard reciprocal with 1e-30f floor so subnormal eff_scale never overflows 1.0f / eff_scale -> +inf.
    const float inv_scale = (eff_scale > 1e-30f) ? (1.0f / eff_scale) : 0.0f;
    const float v_scaled = active ? (v * inv_scale) : 0.0f;
    const float v_hi = __shfl_down_sync(0xffffffffu, v_scaled, 1);

    if (k_block < k_blocks_padded && hlane == 0) {
        const size_t num_k_tiles = (size_t)(k_blocks_padded >> 2);
        const size_t tile_m = (size_t)(row >> 7);
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t m_sub = (size_t)((row & 127) >> 5);
        const size_t m_inner = (size_t)(row & 31);
        const size_t k_inner = (size_t)(k_block & 3);
        const size_t swizzle_off =
            (tile_m * num_k_tiles + tile_k) * 512 + m_inner * 16 + m_sub * 4 + k_inner;
        dst_swizzled_scales[swizzle_off] = fp8_sc;
    }

    if (active && ((hlane & 1) == 0)) {
        const size_t byte_off = (size_t)row * (K >> 1) + (size_t)k_block * 8 + (hlane >> 1);
        dst_packed[byte_off] = encode_e2m1x2_hw_sm120(v_scaled, v_hi);
    }
}

// ============================================================================
// 21. 170-SM TWO-STAGE GPU BATCHED ARGMAX & LOSSLESS MTP GREEDY VERIFY
//     (4..20 bytes PCIe D2H instead of 1..7 MB logits copy; ~8 us on 170 SMs!)
// ============================================================================

__device__ __forceinline__ void argmax_update_sm120(
    float& best_v,
    int32_t& best_i,
    float cand_v,
    int32_t cand_i
) {
    if (cand_v > best_v || (cand_v == best_v && cand_i < best_i)) {
        best_v = cand_v;
        best_i = cand_i;
    }
}

// Stage 1: 170-SM parallel vocab argmax with vectorized float4 loads.
//   - Grid: (num_blocks_per_row, B, 1) (e.g. (128, B, 1) saturates all 170 SMs in ~8 us!)
//   - Block: (256, 1, 1)
//   - Writes per-block partial (val, idx) into partial_vals[b, blockIdx.x] / partial_ids[b, blockIdx.x].
//   - Also works standalone when gridDim.x == 1 (writes final out_max_vals / out_ids directly).
extern "C" __global__ __launch_bounds__(256, 4) void gpu_argmax_batch_vocab(
    const float* __restrict__ logits,       // [B, vocab_size]
    float* __restrict__ partial_vals,       // [B, gridDim.x]
    int32_t* __restrict__ partial_ids,      // [B, gridDim.x]
    int vocab_size,
    int B
) {
    const int b = blockIdx.y;
    if (b >= B || vocab_size <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int global_tid = blockIdx.x * blockDim.x + tid;
    const int grid_stride = gridDim.x * blockDim.x;
    const float neg_inf = -__int_as_float(0x7f800000);

    pdl_wait_primary();

    const float* row = logits + (size_t)b * vocab_size;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    const int vec_count = vocab_size >> 2;

    float best_v = neg_inf;
    int32_t best_i = 0x7fffffff;

    for (int i4 = global_tid; i4 < vec_count; i4 += grid_stride) {
        const float4 v = row4[i4];
        const int32_t base = i4 << 2;
        argmax_update_sm120(best_v, best_i, v.x, base);
        argmax_update_sm120(best_v, best_i, v.y, base + 1);
        argmax_update_sm120(best_v, best_i, v.z, base + 2);
        argmax_update_sm120(best_v, best_i, v.w, base + 3);
    }

    const int tail_start = vec_count << 2;
    for (int idx = tail_start + global_tid; idx < vocab_size; idx += grid_stride) {
        argmax_update_sm120(best_v, best_i, row[idx], idx);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, offset);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, offset);
        argmax_update_sm120(best_v, best_i, ov, oi);
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[warp_id] = best_v;
        s_i[warp_id] = best_i;
    }
    __syncthreads();

    if (tid < 32) {
        float wv = (tid < 8) ? s_v[tid] : neg_inf;
        int32_t wi = (tid < 8) ? s_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, wv, offset);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, offset);
            argmax_update_sm120(wv, wi, ov, oi);
        }
        if (tid == 0) {
            const size_t out_slot = (size_t)b * gridDim.x + blockIdx.x;
            partial_vals[out_slot] = wv;
            partial_ids[out_slot] = wi;
        }
    }
    pdl_launch_dependents();
}

// Stage 2: Reduces per-block partial (val, idx) pairs -> exact out_ids[b] and out_max_vals[b].
//   - Grid: (B, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 8) void gpu_argmax_batch_vocab_reduce(
    const float* __restrict__ partial_vals, // [B, num_partials]
    const int32_t* __restrict__ partial_ids,// [B, num_partials]
    int32_t* __restrict__ out_ids,          // [B]
    float* __restrict__ out_max_vals,       // [B] (nullable)
    int num_partials,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B || num_partials <= 0) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const float neg_inf = -__int_as_float(0x7f800000);

    pdl_wait_primary();

    const float* p_vals = partial_vals + (size_t)b * num_partials;
    const int32_t* p_ids = partial_ids + (size_t)b * num_partials;

    float best_v = neg_inf;
    int32_t best_i = 0x7fffffff;
    for (int i = tid; i < num_partials; i += 128) {
        argmax_update_sm120(best_v, best_i, p_vals[i], p_ids[i]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, offset);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, offset);
        argmax_update_sm120(best_v, best_i, ov, oi);
    }

    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0) {
        s_v[warp_id] = best_v;
        s_i[warp_id] = best_i;
    }
    __syncthreads();

    if (tid < 32) {
        float wv = (tid < 4) ? s_v[tid] : neg_inf;
        int32_t wi = (tid < 4) ? s_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, wv, offset);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, offset);
            argmax_update_sm120(wv, wi, ov, oi);
        }
        if (tid == 0) {
            out_ids[b] = wi;
            if (out_max_vals != nullptr) {
                out_max_vals[b] = wv;
            }
        }
    }
    pdl_launch_dependents();
}

// Lossless MTP greedy verification on GPU right after gpu_argmax_batch_vocab_reduce:
//   - Grid: (1, 1, 1), Block: (32, 1, 1)
//   - Checks draft_ids[0..k_drafts] == target_argmax_ids[0..k_drafts], writes accepted prefix +
//     correction/bonus token into out_accepted_ids[0..num_accepted], and writes out_num_accepted[0]
//     in 1..=k_drafts+1 -> host D2H copies back ONLY 20 bytes total for k_drafts=3!
extern "C" __global__ void gpu_mtp_greedy_verify(
    const int32_t* __restrict__ target_argmax_ids, // [k_drafts + 1]
    const int32_t* __restrict__ draft_ids,         // [k_drafts]
    int32_t* __restrict__ out_accepted_ids,        // [k_drafts + 1]
    int32_t* __restrict__ out_num_accepted,        // [1]
    int k_drafts
) {
    pdl_wait_primary();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int accepted = 0;
        bool diverged = false;
        for (int i = 0; i < k_drafts; ++i) {
            const int32_t tgt = target_argmax_ids[i];
            out_accepted_ids[accepted++] = tgt;
            if (draft_ids[i] != tgt) {
                diverged = true;
                break;
            }
        }
        if (!diverged) {
            out_accepted_ids[accepted++] = target_argmax_ids[k_drafts];
        }
        out_num_accepted[0] = accepted;
    }
    trace_stamp_slot_v13_sm120(PERENCE_TRACE_VERIFY_END);
    pdl_launch_dependents();
}

// ============================================================================
// 22. 170-SM VECTORIZED uint4 LINEAR ATTENTION (B=1 DECODE & STATE-RESIDENT PREFILL)
//     + COMPANION 1-WARP-PER-HEAD RMSNORM + SIGMOID(Z) FINALIZE
// ============================================================================

// Shared 256-block (32 heads x 8 column tiles of 16 contiguous dv columns) state-resident
// Gated DeltaNet core:
//   - Loads [128, 16] BF16 state tile ONCE via 128-bit coalesced uint4 loads (8x fewer mem ops!)
//   - Keeps the entire [128, 16] state tile on-chip in registers across all `B` tokens (ZERO VRAM
//     state traffic per token during prefill -> eliminates ~30 GB of redundant traffic at B=512!)
//   - Writes raw unnormalized out[t, vh, dv] and stores final updated BF16 state ONCE via uint4.
//   - 100% lock-free, 100% CUDA-Graph-safe, bank-conflict-free 4 KiB SMEM staging tile!
template <int FIXED_B>
__device__ __forceinline__ void fused_linear_attn_sm120_d128_impl(
    const float* __restrict__ qkv,           // [B, 8192] (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,        // [B, 32]
    const float* __restrict__ b_proj,        // [B, 32]
    const __nv_bfloat16* __restrict__ A_log, // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias,// [32] bf16
    __nv_bfloat16* __restrict__ ssm_state,   // [32, 128, 128] bf16 (dv contiguous)
    float* __restrict__ raw_out,             // [B, 32, 128] f32
    int runtime_B
) {
    const int vh = blockIdx.x;        // 0..31
    const int col_tile = blockIdx.y;  // 0..7
    if (vh >= 32 || col_tile >= 8) return;

    const int B = (FIXED_B > 0) ? FIXED_B : runtime_B;
    if (B <= 0) return;

    const int dv_base = col_tile << 4; // 16 contiguous dv columns
    const int kh = vh >> 1;            // 16 key heads -> 32 value heads (2x GQA repeat)
    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int k_grp = tid >> 4;        // 0..7 (8 groups of 16 rows: ki = k_grp + r * 8)
    const int col = tid & 15;          // 0..15

    // 16-byte aligned 4 KiB staging tile (bank-conflict-free for both uint4 load/store and strided k_grp!)
    __shared__ __align__(16) __nv_bfloat16 s_state[128][16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_v[4][16];
    __shared__ float s_norm[2];

    __nv_bfloat16* head_ptr = ssm_state + (size_t)vh * 128 * 128;
    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();

    // Load [128, 16] BF16 state tile ONCE via 128-bit coalesced uint4 loads!
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128; // 0..255 (128 rows x 2 uint4s/row)
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(&s_state[ki][half_col]) =
            *reinterpret_cast<const uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col);
    }
    __syncthreads();

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 3)][col]);
    }

    for (int t = 0; t < B; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        const float q_raw = qkv_t[kh * 128 + tid];
        const float k_raw = qkv_t[2048 + kh * 128 + tid];
        s_q[tid] = q_raw;
        s_k[tid] = k_raw;
        __syncthreads();

        if (tid < 32) {
            float q_sq = 0.0f;
            float k_sq = 0.0f;
            #pragma unroll
            for (int j = tid; j < 128; j += 32) {
                q_sq = fmaf(s_q[j], s_q[j], q_sq);
                k_sq = fmaf(s_k[j], s_k[j], k_sq);
            }
            q_sq = warp_reduce_sum(q_sq);
            k_sq = warp_reduce_sum(k_sq);
            if (tid == 0) {
                s_norm[0] = rsqrtf(q_sq + 1e-6f) * q_scale;
                s_norm[1] = rsqrtf(k_sq + 1e-6f);
            }
        }
        __syncthreads();
        s_q[tid] = q_raw * s_norm[0];
        s_k[tid] = k_raw * s_norm[1];
        __syncthreads();

        const float x_a = a_proj[(size_t)t * 32 + vh] + dt_b;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[(size_t)t * 32 + vh]);

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = k_grp + (r << 3);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
        }

        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
        if (lane < 16) s_red_v[warp_id][col] = pred_v;
        __syncthreads();
        const float full_pred_v =
            s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
        const float v_val = qkv_t[4096 + vh * 128 + dv_base + col];
        const float delta = beta * (v_val - full_pred_v);

        float y = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = k_grp + (r << 3);
            s_reg[r] = fmaf(s_k[ki], delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki], y);
        }

        y += __shfl_xor_sync(0xffffffffu, y, 16);
        __syncthreads();
        if (lane < 16) s_red_v[warp_id][col] = y;
        __syncthreads();
        if (tid < 16) {
            const float full_y =
                s_red_v[0][tid] + s_red_v[1][tid] + s_red_v[2][tid] + s_red_v[3][tid];
            raw_out[(size_t)t * 4096 + vh * 128 + dv_base + tid] = full_y;
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_state[k_grp + (r << 3)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col) =
            *reinterpret_cast<const uint4*>(&s_state[ki][half_col]);
    }
    pdl_launch_dependents();
}

// 170-SM saturated B=1 decode Gated DeltaNet with 128-bit uint4 state loads/stores.
// Follow with `gdn_rmsnorm_silu_gate_d128` (1 warp/head, ~1.2 us, supports in-place).
// Grid: (32, 8, 1) = 256 blocks, Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_linear_attn_sm120_d128(
    const float* __restrict__ qkv,
    const float* __restrict__ a_proj,
    const float* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ ssm_state,
    float* __restrict__ raw_out
) {
    fused_linear_attn_sm120_d128_impl<1>(qkv, a_proj, b_proj, A_log, dt_bias, ssm_state, raw_out, 1);
}

// 170-SM multi-token state-resident prefill Gated DeltaNet (ZERO VRAM state traffic per token!).
// Follow with `gdn_rmsnorm_silu_gate_d128` across all `B * 32` heads in parallel.
// Grid: (32, 8, 1) = 256 blocks, Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_linear_attn_prefill_sm120_d128(
    const float* __restrict__ qkv,
    const float* __restrict__ a_proj,
    const float* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ ssm_state,
    float* __restrict__ raw_out,
    int B
) {
    fused_linear_attn_sm120_d128_impl<0>(qkv, a_proj, b_proj, A_log, dt_bias, ssm_state, raw_out, B);
}

// Companion 1-warp-per-head GDN output RMSNorm (non-shifted norm_w) + gate finalize (~1.2 us for B=1!).
// Matches fused_linear_attn_smem_d128 line 673 in qwen4_sm121.cu 100% bit-for-bit:
//   out = raw * rsqrtf(mean(raw^2) + 1e-6f) * norm_w * sigmoid_f(z)
// Supports in-place execution (`raw_out == out`).
// Grid: (32, B, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 16) void gdn_rmsnorm_silu_gate_d128(
    const float* raw_out,                     // [B, 32, 128] (may alias out)
    const float* __restrict__ z,              // [B, 32, 128]
    const __nv_bfloat16* __restrict__ norm_w, // [128] bf16 (non-shifted)
    float* out,                               // [B, 32, 128] (may alias raw_out)
    int B
) {
    const int vh = blockIdx.x;
    const int t = blockIdx.y;
    if (vh >= 32 || t >= B) return;

    const int lane = threadIdx.x; // 0..31 (4 contiguous floats per lane via float4!)
    const size_t base = (size_t)t * 4096 + (size_t)vh * 128 + (lane << 2);

    pdl_wait_primary();

    const float4 y = *reinterpret_cast<const float4*>(raw_out + base);
    const float4 zv = *reinterpret_cast<const float4*>(z + base);
    const uint2 nw_raw = *reinterpret_cast<const uint2*>(norm_w + (lane << 2));
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
    const float2 nw01 = __bfloat1622float2(nw2[0]);
    const float2 nw23 = __bfloat1622float2(nw2[1]);

    float sq = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
    sq = warp_reduce_sum(sq);
    const float inv_rms = __shfl_sync(0xffffffffu, rsqrtf(sq * (1.0f / 128.0f) + 1e-6f), 0);

    float4 res;
    res.x = y.x * inv_rms * nw01.x * sigmoid_f(zv.x);
    res.y = y.y * inv_rms * nw01.y * sigmoid_f(zv.y);
    res.z = y.z * inv_rms * nw23.x * sigmoid_f(zv.z);
    res.w = y.w * inv_rms * nw23.y * sigmoid_f(zv.w);
    *reinterpret_cast<float4*>(out + base) = res;

    pdl_launch_dependents();
}

// Dual-output GDN RMSNorm (non-shifted norm_w) + sigmoid(z) finalize writing both F32 `out`
// and optional FP16 `out_fp16` (eliminates 30 standalone `f32_to_fp16_vec` launches/token!).
// Supports in-place F32 execution (`raw_out == out`).
// Grid: (32, B, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 16) void gdn_rmsnorm_silu_gate_fp16_d128(
    const float* raw_out,                     // [B, 32, 128] (may alias out)
    const float* __restrict__ z,              // [B, 32, 128]
    const __nv_bfloat16* __restrict__ norm_w, // [128] bf16 (non-shifted)
    float* out,                               // [B, 32, 128] (may alias raw_out)
    __half* __restrict__ out_fp16,            // [B, 32, 128] fp16 (nullable)
    int B
) {
    const int vh = blockIdx.x;
    const int t = blockIdx.y;
    if (vh >= 32 || t >= B) return;

    const int lane = threadIdx.x; // 0..31 (4 contiguous floats per lane via float4!)
    const size_t base = (size_t)t * 4096 + (size_t)vh * 128 + (lane << 2);

    pdl_wait_primary();

    const float4 y = *reinterpret_cast<const float4*>(raw_out + base);
    const float4 zv = *reinterpret_cast<const float4*>(z + base);
    const uint2 nw_raw = *reinterpret_cast<const uint2*>(norm_w + (lane << 2));
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
    const float2 nw01 = __bfloat1622float2(nw2[0]);
    const float2 nw23 = __bfloat1622float2(nw2[1]);

    float sq = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
    sq = warp_reduce_sum(sq);
    const float inv_rms = __shfl_sync(0xffffffffu, rsqrtf(sq * (1.0f / 128.0f) + 1e-6f), 0);

    float4 res;
    res.x = y.x * inv_rms * nw01.x * sigmoid_f(zv.x);
    res.y = y.y * inv_rms * nw01.y * sigmoid_f(zv.y);
    res.z = y.z * inv_rms * nw23.x * sigmoid_f(zv.z);
    res.w = y.w * inv_rms * nw23.y * sigmoid_f(zv.w);
    *reinterpret_cast<float4*>(out + base) = res;
    if (out_fp16 != nullptr) {
        __half2 h[2];
        h[0] = __floats2half2_rn(res.x, res.y);
        h[1] = __floats2half2_rn(res.z, res.w);
        *reinterpret_cast<uint2*>(out_fp16 + base) = *reinterpret_cast<const uint2*>(h);
    }

    pdl_launch_dependents();
}

// ============================================================================
// 23. ULTRA-FUSED BLACKWELL sm_120a DECODE & SPECULATIVE VERIFY KERNELS
//     - f32_to_fp16_vec + pre-converted X_fp16 NVFP4 GEMVs (B=1, small-N, lm_head, B=2..4)
//     - Parallel warp+block moe_router_top8_256_fast (~1.8 us vs 13.5 us serial sort)
//     - Single-launch fused_hc_norm_down_nvfp4_b1 (16 KiB half SMEM, 0 memset, 0 atomics)
//     - Single-launch fused_hc_inject_combine_{bf16,fp8}_b1 (0 intermediate buffer)
//     - Single-launch fused_shared_down_gated_nvfp4_b1 (fuses shared_gate_w into down_proj)
// ============================================================================

// Packed half2 inner 16-weight block dot product using pre-converted __half* X_fp16
// (ZERO F2FP.F16.F32 conversions in inner loop; 2 uint4 loads vs 4 float4 loads = 2x less L1 BW!).
__device__ __forceinline__ float dot16_fp4_fp16x_h2_sm120(
    const uint8_t* bytes,
    const __half* xh
) {
    const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
    const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);

    __half2 acc = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), x0[0]);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), x0[1], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), x0[2], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), x0[3], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), x1[0], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), x1[1], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), x1[2], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), x1[3], acc);

    const float2 f = __half22float2(acc);
    return f.x + f.y;
}

// Fast vectorized float4 -> half2 x 2 conversion with Blackwell PDL hooks.
// Grid: ((total + 1023) / 1024, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void f32_to_fp16_vec(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int total
) {
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = vec_idx << 2;
    if (base >= total) return;

    pdl_wait_primary();

    if (base + 3 < total) {
        const float4 v = *reinterpret_cast<const float4*>(src + base);
        __half2 h[2];
        h[0] = __floats2half2_rn(v.x, v.y);
        h[1] = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + base) = *reinterpret_cast<const uint2*>(h);
    } else {
        for (int i = base; i < total && i < base + 4; ++i) {
            dst[i] = __float2half_rn(src[i]);
        }
    }

    pdl_launch_dependents();
}

// V10-P4: Read-only k0=0..2047 NVFP4 weight & scale prefetch helper executed ABOVE
// `pdl_wait_primary()` so Blackwell PDL overlaps GDDR7 weight fetches with the producer's epilogue!
struct Nvfp4K0PrefetchSm120 {
    uint4x2_sm120 w;
    uint32_t sc;
    bool aligned_32;
};

__device__ __forceinline__ Nvfp4K0PrefetchSm120 prefetch_nvfp4_k0_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    int N,
    int K,
    int row,
    int lane
) {
    Nvfp4K0PrefetchSm120 pre{};
    pre.aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((K & 63) == 0);
    if (row >= N) return pre;

    const int k_vec = K >> 5;
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);
    // V13: rows longer than the 2048-wide k0 prefetch also pull their weight/scale tail into L2
    // before pdl_wait_primary() (warp-collective elect.sync helper; the row is warp-uniform;
    // 16-byte aligned multiples of 16 when K % 256 == 0).
    if (K > 2048 && (K & 255) == 0 &&
        ((reinterpret_cast<uintptr_t>(W_u8) | reinterpret_cast<uintptr_t>(W_scale)) & 15u) == 0u) {
        cp_async_bulk_prefetch_l2_sm120(
            W_u8 + (size_t)row * (K >> 1) + 1024, static_cast<uint32_t>((K - 2048) >> 1));
        cp_async_bulk_prefetch_l2_sm120(
            W_scale + (size_t)row * scales_per_row + 128, static_cast<uint32_t>((K - 2048) >> 4));
    }
    if (pre.aligned_32) {
        if (lane < (K >> 6)) {
            pre.w = ld_cs_u8_v8_sm120(w_row + (lane << 1));
            pre.sc = ld_cs_u32_sm120(reinterpret_cast<const uint32_t*>(s_row) + lane);
        }
    } else if (lane < k_vec) {
        pre.w.lo = ld_cs_u4_sm120(w_row + lane);
        pre.sc = static_cast<uint32_t>(ld_cs_u16_sm120(s_row + lane));
        if (lane + 32 < k_vec) {
            pre.w.hi = ld_cs_u4_sm120(w_row + lane + 32);
            pre.sc |= (static_cast<uint32_t>(ld_cs_u16_sm120(s_row + lane + 32)) << 16);
        }
    }
    return pre;
}

// V11-P1: `gemv_nvfp4_fp16x_b1_sm120` is defined below alongside `b2`/`b3`/`b4_exact` using
// bank-conflict-free 4 KiB SMEM `s_x[1][256]` + hoisted `k0=0` PDL weight prefetch!

// Small-N (N <= 512, e.g. hc.down N=256, router_gate N=256, k_proj/v_proj N=512) pre-converted
// X_fp16 NVFP4 B=1 GEMV: 1 row/block, 8 warps split K, ZERO cuMemsetD8Async, ZERO atomicAdd!
// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void gemv_nvfp4_fp16x_small_n_b1_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    const int row = blockIdx.x;
    if (row >= N) return;

    const int tid = threadIdx.x; // 0..255
    const int k_vec = K >> 5;
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    pdl_wait_primary();

    float acc = 0.0f;
    for (int i = tid; i < k_vec; i += 256) {
        const uint4 raw = ld_cs_u4(w_row + i);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
        const __half* xh = X_fp16 + (i << 5);

        const float g0 = dot16_fp4_fp16x_h2_sm120(bytes, xh);
        const float g1 = dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16);
        acc = fmaf(g0, sc.x, fmaf(g1, sc.y, acc));
    }

    __shared__ float s_red[8];
    const float ws = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = ws;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_red[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) Y[row] = tot * tensor_scale;
    }
    pdl_launch_dependents();
}

// Dedicated pre-converted X_fp16 NVFP4 lm_head B=1 GEMV tuned for N = 248,320, K = 2048:
//   - 4 warps = 4 rows/block (62,080 blocks), streaming ld_cs_u4 + ld_cs_u16_sm120
//   - K == 2048 fast path issues both uint4 weight loads upfront to double GDDR7 MLP per warp!
//   - 0 bytes SMEM, 0 __syncthreads(), ZERO F32->FP16 conversion in inner loop.
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gemv_nvfp4_lmhead_fp16x_b1_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    pdl_wait_primary();

    float acc = 0.0f;
    if (K == 2048) {
        const uint4 raw0 = ld_cs_u4(w_row + lane);
        const uint4 raw1 = ld_cs_u4(w_row + lane + 32);
        const uint16_t sc_raw0 = ld_cs_u16_sm120(s_row + lane);
        const uint16_t sc_raw1 = ld_cs_u16_sm120(s_row + lane + 32);

        const uint8_t* b0 = reinterpret_cast<const uint8_t*>(&raw0);
        const float2 sc0 = fp8x2_to_f2(sc_raw0);
        const __half* xh0 = X_fp16 + (lane << 5);
        const float g00 = dot16_fp4_fp16x_h2_sm120(b0, xh0);
        const float g01 = dot16_fp4_fp16x_h2_sm120(b0 + 8, xh0 + 16);
        acc = fmaf(g00, sc0.x, g01 * sc0.y);

        const uint8_t* b1 = reinterpret_cast<const uint8_t*>(&raw1);
        const float2 sc1 = fp8x2_to_f2(sc_raw1);
        const __half* xh1 = X_fp16 + ((lane + 32) << 5);
        const float g10 = dot16_fp4_fp16x_h2_sm120(b1, xh1);
        const float g11 = dot16_fp4_fp16x_h2_sm120(b1 + 8, xh1 + 16);
        acc = fmaf(g10, sc1.x, fmaf(g11, sc1.y, acc));
    } else {
        const int k_vec = K >> 5;
        for (int i = lane; i < k_vec; i += 32) {
            const uint4 raw = ld_cs_u4(w_row + i);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
            const __half* xh = X_fp16 + (i << 5);

            const float g0 = dot16_fp4_fp16x_h2_sm120(bytes, xh);
            const float g1 = dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16);
            acc = fmaf(g0, sc.x, fmaf(g1, sc.y, acc));
        }
    }

    const float sum = warp_reduce_sum(acc) * tensor_scale;
    if (lane == 0) Y[row] = sum;
    pdl_launch_dependents();
}

// ============================================================================
// 23b. V4 LOW-REGISTER TEMPLATE-SPECIALIZED NVFP4 FP16X GEMVs (B = 1..4)
//      + 4-WAY FUSED GDN IN_PROJ + 3-WAY FUSED FULL-ATTN QKV PROJ
// ============================================================================

// Accumulates ONE 32-weight NVFP4 chunk (16 bytes `raw` + 2 FP8 scales `sc_raw`) across
// `B_CONST` pre-converted FP16 input vectors in TWO 8-byte halves so ONLY 8 __half2 weight
// registers are live at once (ZERO register spills, full 8 blocks/SM occupancy on sm_120a!).
template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_accum32_constb(
    const uint4& raw,
    uint16_t sc_raw,
    const __half* __restrict__ X_fp16,
    int K,
    int k_base,
    float (&acc)[B_CONST]
) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(sc_raw);

    // First half: bytes[0..7] (elements 0..15, scale sc.x) -> 8 __half2 weight regs live.
    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const __half* xh = X_fp16 + (size_t)bi * K + k_base;
            const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
            const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
            __half2 a0 = __hmul2(w0, x0[0]);
            a0 = __hfma2(w1, x0[1], a0);
            a0 = __hfma2(w2, x0[2], a0);
            a0 = __hfma2(w3, x0[3], a0);
            a0 = __hfma2(w4, x1[0], a0);
            a0 = __hfma2(w5, x1[1], a0);
            a0 = __hfma2(w6, x1[2], a0);
            a0 = __hfma2(w7, x1[3], a0);
            const float2 f0 = __half22float2(a0);
            acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
        }
    }

    // Second half: bytes[8..15] (elements 16..31, scale sc.y) -> reuses same 8 __half2 regs.
    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const __half* xh = X_fp16 + (size_t)bi * K + k_base + 16;
            const uint4 xr2 = *reinterpret_cast<const uint4*>(xh);
            const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 8);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
            __half2 a1 = __hmul2(w0, x2[0]);
            a1 = __hfma2(w1, x2[1], a1);
            a1 = __hfma2(w2, x2[2], a1);
            a1 = __hfma2(w3, x2[3], a1);
            a1 = __hfma2(w4, x3[0], a1);
            a1 = __hfma2(w5, x3[1], a1);
            a1 = __hfma2(w6, x3[2], a1);
            a1 = __hfma2(w7, x3[3], a1);
            const float2 f1 = __half22float2(a1);
            acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
        }
    }
}

// Low-register compile-time-B NVFP4 FP16x GEMV core for 1 warp = 1 output row:
//   - K == 2048 fast path issues BOTH streaming ld_cs_u4 + ld_cs_u16_sm120 loads upfront to
//     double GDDR7 memory-level parallelism on all lm_head & dense input projections!
//   - Zero dynamic branches inside K loop, zero SMEM, zero __syncthreads().
template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int lane
) {
    if (row >= N) return;

    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((K & 63) == 0);
    if (aligned_32) {
        const int k_vec2 = K >> 6;
        const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
        #pragma unroll 1
        for (int i = lane; i < k_vec2; i += 32) {
            const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (i << 1));
            const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), X_fp16, K, i << 6, acc
            );
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), X_fp16, K, (i << 6) + 32, acc
            );
        }
    } else {
        const int k_vec = K >> 5;
        #pragma unroll 1
        for (int i = lane; i < k_vec; i += 32) {
            const uint4 raw = ld_cs_u4_sm120(w_row + i);
            const uint16_t sc_raw = ld_cs_u16_sm120(s_row + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(raw, sc_raw, X_fp16, K, i << 5, acc);
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float sum = warp_reduce_sum(acc[bi]) * tensor_scale;
        if (lane == 0) Y[(size_t)bi * N + row] = sum;
    }
}

// V10-P4: Compile-time-B NVFP4 FP16x GEMV consuming PDL-hoisted `k0 = 0..2047` weight prefetch.
template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_vals_prefetched(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    int N,
    int K,
    int row,
    int lane,
    const Nvfp4K0PrefetchSm120& pre,
    float (&out_vals)[B_CONST]
) {
    if (row >= N) return;

    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    if (pre.aligned_32) {
        const int k_vec2 = K >> 6;
        if (lane < k_vec2) {
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), X_fp16, K, lane << 6, acc
            );
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), X_fp16, K, (lane << 6) + 32, acc
            );
        }
        const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
        #pragma unroll 1
        for (int i = lane + 32; i < k_vec2; i += 32) {
            const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (i << 1));
            const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), X_fp16, K, i << 6, acc
            );
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), X_fp16, K, (i << 6) + 32, acc
            );
        }
    } else {
        const int k_vec = K >> 5;
        if (lane < k_vec) {
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), X_fp16, K, lane << 5, acc
            );
            if (lane + 32 < k_vec) {
                gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                    pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), X_fp16, K, (lane + 32) << 5, acc
                );
            }
        }
        #pragma unroll 1
        for (int i = lane + 64; i < k_vec; i += 32) {
            const uint4 raw = ld_cs_u4_sm120(w_row + i);
            const uint16_t sc_raw = ld_cs_u16_sm120(s_row + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(raw, sc_raw, X_fp16, K, i << 5, acc);
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        out_vals[bi] = warp_reduce_sum(acc[bi]) * tensor_scale;
    }
}

template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_prefetched(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int lane,
    const Nvfp4K0PrefetchSm120& pre
) {
    float vals[B_CONST];
    gemv_nvfp4_fp16x_constb_vals_prefetched<B_CONST>(
        W_u8, W_scale, tensor_scale, X_fp16, N, K, row, lane, pre, vals
    );
    if (row < N && lane == 0) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            Y[(size_t)bi * N + row] = vals[bi];
        }
    }
}

// Bank-conflict-free 16-byte-aligned XOR swizzle for staging a 2048-half (256 uint4) tile
// into SMEM: 64 chunks of 4 uint4s (i = 0..63, c = 0..3).
//   - Cooperative load (u = 0..255, i = u>>2, c = u&3): 0 write bank conflicts!
//   - Both 128-bit stride (i = lane) AND 256-bit LDG.256 stride (i = 2*lane, 2*lane+1):
//     all 8 lanes in each quarter-warp hit all 8 distinct 4-bank groups -> 0 read bank conflicts!
__device__ __forceinline__ int smem_x_swiz_u4_sm120(int i, int c) {
    return ((i & ~7) << 2) | (c << 3) | ((i & 7) ^ (c << 1) ^ ((i >> 3) & 1));
}

// Accumulates ONE 32-weight NVFP4 chunk against bank-conflict-free SMEM-staged X_fp16 across
// `B_CONST` tokens in two 8-byte halves (only 8 __half2 weight regs live -> ZERO register spills!).
template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_accum32_smem_constb(
    const uint4& raw,
    uint16_t sc_raw,
    const uint4 (&s_x)[S_B][256],
    int chunk_in_tile,
    float (&acc)[B_CONST]
) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(sc_raw);
    const int idx0 = smem_x_swiz_u4_sm120(chunk_in_tile, 0);
    const int idx1 = smem_x_swiz_u4_sm120(chunk_in_tile, 1);
    const int idx2 = smem_x_swiz_u4_sm120(chunk_in_tile, 2);
    const int idx3 = smem_x_swiz_u4_sm120(chunk_in_tile, 3);

    // First half: bytes[0..7] (elements 0..15, scale sc.x) -> 8 __half2 weight regs live.
    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const uint4 xr0 = s_x[bi][idx0];
            const uint4 xr1 = s_x[bi][idx1];
            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
            __half2 a0 = __hmul2(w0, x0[0]);
            a0 = __hfma2(w1, x0[1], a0);
            a0 = __hfma2(w2, x0[2], a0);
            a0 = __hfma2(w3, x0[3], a0);
            a0 = __hfma2(w4, x1[0], a0);
            a0 = __hfma2(w5, x1[1], a0);
            a0 = __hfma2(w6, x1[2], a0);
            a0 = __hfma2(w7, x1[3], a0);
            const float2 f0 = __half22float2(a0);
            acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
        }
    }

    // Second half: bytes[8..15] (elements 16..31, scale sc.y) -> reuses same 8 __half2 regs.
    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const uint4 xr2 = s_x[bi][idx2];
            const uint4 xr3 = s_x[bi][idx3];
            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
            __half2 a1 = __hmul2(w0, x2[0]);
            a1 = __hfma2(w1, x2[1], a1);
            a1 = __hfma2(w2, x2[2], a1);
            a1 = __hfma2(w3, x2[3], a1);
            a1 = __hfma2(w4, x3[0], a1);
            a1 = __hfma2(w5, x3[1], a1);
            a1 = __hfma2(w6, x3[2], a1);
            a1 = __hfma2(w7, x3[3], a1);
            const float2 f1 = __half22float2(a1);
            acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
        }
    }
}

// SMEM-staged compile-time-B NVFP4 FP16x GEMV core eliminating 64-byte uncoalesced X_fp16 L1
// replays across B = 3..=8! All 128 threads must enter cooperatively (never early-return per-warp).
template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem_vals(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256],
    float (&out_vals)[B_CONST]
) {
    const int scales_per_row = K >> 4;
    const uint4* w_row = (row < N) ? reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1)) : nullptr;
    const uint16_t* s_row = (row < N) ? reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row) : nullptr;

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    if (K == 2048) {
        // Coalesced 128-bit global load of all B_CONST x 2048 FP16 activations into swizzled SMEM.
        const int u0 = tid;
        const int u1 = tid + 128;
        const int s0 = smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3);
        const int s1 = smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3);
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * 2048);
            s_x[bi][s0] = x_u4[u0];
            s_x[bi][s1] = x_u4[u1];
        }
        __syncthreads();

        if (row < N) {
            const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u);
            if (aligned_32) {
                const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (lane << 1));
                const uint32_t sc_u32 = ld_cs_u32_sm120(reinterpret_cast<const uint32_t*>(s_row) + lane);
                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                    raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), s_x, lane << 1, acc
                );
                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                    raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), s_x, (lane << 1) + 1, acc
                );
            } else {
                const uint4 raw0 = ld_cs_u4_sm120(w_row + lane);
                const uint4 raw1 = ld_cs_u4_sm120(w_row + lane + 32);
                const uint16_t sc_raw0 = ld_cs_u16_sm120(s_row + lane);
                const uint16_t sc_raw1 = ld_cs_u16_sm120(s_row + lane + 32);

                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw0, sc_raw0, s_x, lane, acc);
                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw1, sc_raw1, s_x, lane + 32, acc);
            }
        }
        __syncthreads();
    } else {
        const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((K & 63) == 0);
        for (int k0 = 0; k0 < K; k0 += 2048) {
            const int tile_k = min(2048, K - k0);
            const int tile_u4 = tile_k >> 3;
            const int tile_vec = tile_k >> 5;
            const int vec_base = k0 >> 5;

            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K + k0);
                for (int u = tid; u < tile_u4; u += 128) {
                    s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
                }
            }
            __syncthreads();

            if (row < N) {
                if (aligned_32 && ((tile_vec & 1) == 0)) {
                    const int tile_vec2 = tile_vec >> 1;
                    const uint32_t* s_tile_u32 =
                        reinterpret_cast<const uint32_t*>(s_row + vec_base);
                    #pragma unroll 1
                    for (int c2 = lane; c2 < tile_vec2; c2 += 32) {
                        const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + vec_base + (c2 << 1));
                        const uint32_t sc_u32 = ld_cs_u32_sm120(s_tile_u32 + c2);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), s_x, c2 << 1, acc
                        );
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), s_x, (c2 << 1) + 1, acc
                        );
                    }
                } else {
                    #pragma unroll 1
                    for (int c = lane; c < tile_vec; c += 32) {
                        const uint4 raw = ld_cs_u4_sm120(w_row + vec_base + c);
                        const uint16_t sc_raw = ld_cs_u16_sm120(s_row + vec_base + c);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw, sc_raw, s_x, c, acc);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (row < N) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            out_vals[bi] = warp_reduce_sum(acc[bi]) * tensor_scale;
        }
    }
}

template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256]
) {
    float vals[B_CONST];
    gemv_nvfp4_fp16x_constb_impl_smem_vals<B_CONST, S_B>(
        W_u8, W_scale, tensor_scale, X_fp16, N, K, row, tid, lane, s_x, vals
    );
    if (row < N && lane == 0) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            Y[(size_t)bi * N + row] = vals[bi];
        }
    }
}

// V10-P4: SMEM-staged compile-time-B NVFP4 FP16x GEMV consuming PDL-hoisted `k0 = 0..2047` weights!
template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256],
    const Nvfp4K0PrefetchSm120& pre,
    float (&out_vals)[B_CONST]
) {
    const int scales_per_row = K >> 4;
    const uint4* w_row = (row < N) ? reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1)) : nullptr;
    const uint16_t* s_row = (row < N) ? reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row) : nullptr;

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    // First tile k0 = 0..min(2048, K): stage X_fp16 into SMEM while pre-fetched weights land!
    {
        const int tile_k = min(2048, K);
        const int tile_u4 = tile_k >> 3;
        const int tile_vec = tile_k >> 5;
        if (tile_k == 2048) {
            const int u0 = tid;
            const int u1 = tid + 128;
            const int s0 = smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3);
            const int s1 = smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3);
            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
                s_x[bi][s0] = x_u4[u0];
                s_x[bi][s1] = x_u4[u1];
            }
        } else {
            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
                for (int u = tid; u < tile_u4; u += 128) {
                    s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
                }
            }
        }
        __syncthreads();

        if (row < N) {
            if (pre.aligned_32) {
                const int tile_vec2 = tile_vec >> 1;
                if (lane < tile_vec2) {
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                        pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), s_x, lane << 1, acc
                    );
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                        pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), s_x, (lane << 1) + 1, acc
                    );
                }
            } else {
                if (lane < tile_vec) {
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                        pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), s_x, lane, acc
                    );
                    if (lane + 32 < tile_vec) {
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), s_x, lane + 32, acc
                        );
                    }
                }
            }
        }
    }

    if (K > 2048) {
        __syncthreads();
        for (int k0 = 2048; k0 < K; k0 += 2048) {
            const int tile_k = min(2048, K - k0);
            const int tile_u4 = tile_k >> 3;
            const int tile_vec = tile_k >> 5;
            const int vec_base = k0 >> 5;

            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K + k0);
                for (int u = tid; u < tile_u4; u += 128) {
                    s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
                }
            }
            __syncthreads();

            if (row < N) {
                if (pre.aligned_32 && ((tile_vec & 1) == 0)) {
                    const int tile_vec2 = tile_vec >> 1;
                    const uint32_t* s_tile_u32 =
                        reinterpret_cast<const uint32_t*>(s_row + vec_base);
                    #pragma unroll 1
                    for (int c2 = lane; c2 < tile_vec2; c2 += 32) {
                        const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + vec_base + (c2 << 1));
                        const uint32_t sc_u32 = ld_cs_u32_sm120(s_tile_u32 + c2);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), s_x, c2 << 1, acc
                        );
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), s_x, (c2 << 1) + 1, acc
                        );
                    }
                } else {
                    #pragma unroll 1
                    for (int c = lane; c < tile_vec; c += 32) {
                        const uint4 raw = ld_cs_u4_sm120(w_row + vec_base + c);
                        const uint16_t sc_raw = ld_cs_u16_sm120(s_row + vec_base + c);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw, sc_raw, s_x, c, acc);
                    }
                }
            }
            if (k0 + 2048 < K) {
                __syncthreads();
            }
        }
    }

    if (row < N) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            out_vals[bi] = warp_reduce_sum(acc[bi]) * tensor_scale;
        }
    }
}

template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem_prefetched(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256],
    const Nvfp4K0PrefetchSm120& pre
) {
    float vals[B_CONST];
    gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched<B_CONST, S_B>(
        W_u8, W_scale, tensor_scale, X_fp16, N, K, row, tid, lane, s_x, pre, vals
    );
    if (row < N && lane == 0) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            Y[(size_t)bi * N + row] = vals[bi];
        }
    }
}

template <int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_dispatch_b_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int B,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256]
) {
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int tile = min(4, B - b0);
        const __half* x_tile = X_fp16 + (size_t)b0 * K;
        float* y_tile = Y + (size_t)b0 * N;
        if (tile == 1) {
            gemv_nvfp4_fp16x_constb_impl<1>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, lane);
        } else if (tile == 2) {
            gemv_nvfp4_fp16x_constb_impl<2>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, lane);
        } else if (tile == 3) {
            gemv_nvfp4_fp16x_constb_impl_smem<3, S_B>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else {
            gemv_nvfp4_fp16x_constb_impl_smem<4, S_B>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        }
    }
}

// 1 row/block (4 warps = 128 threads split K) exact-F32 BF16 GEMV helper for fused_gdn_in_proj_4way_sm120.
template <int B_CONST>
__device__ __forceinline__ void gemv_bf16_1row_block128_constb(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    float (&s_red)[4][4]
) {
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int k_vec = K >> 3;     // 8 BF16 elements = 16 bytes (uint4)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    for (int i = tid; i < k_vec; i += 128) {
        const uint4 raw = ld_cs_u4(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const float* xb = X_f32 + (size_t)bi * K + k_base;
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
            acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float ws = warp_reduce_sum(acc[bi]);
        if (lane == 0) s_red[bi][warp_id] = ws;
    }
    __syncthreads();

    if (tid < B_CONST) {
        Y[(size_t)tid * N + row] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
    __syncthreads();
}

__device__ __forceinline__ void gemv_bf16_1row_block128_dispatch(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int B,
    int row,
    int tid,
    float (&s_red)[4][4]
) {
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int tile = min(4, B - b0);
        const float* x_tile = X_f32 + (size_t)b0 * K;
        float* y_tile = Y + (size_t)b0 * N;
        if (tile == 1) {
            gemv_bf16_1row_block128_constb<1>(W, x_tile, y_tile, N, K, row, tid, s_red);
        } else if (tile == 2) {
            gemv_bf16_1row_block128_constb<2>(W, x_tile, y_tile, N, K, row, tid, s_red);
        } else if (tile == 3) {
            gemv_bf16_1row_block128_constb<3>(W, x_tile, y_tile, N, K, row, tid, s_red);
        } else {
            gemv_bf16_1row_block128_constb<4>(W, x_tile, y_tile, N, K, row, tid, s_red);
        }
    }
}

// V11-P1: Compile-time B=1 4 KiB SMEM-staged low-register NVFP4 FP16x GEMV (8 blocks/SM, 0 spills):
//   - All 4 warps share ONE coalesced X_fp16 load into swizzled `s_x[1][256]` (eliminates 4x L1/L2 replays!).
//   - Hoists k0=0..2047 read-only weight+scale prefetch ABOVE `pdl_wait_primary()`!
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gemv_nvfp4_fp16x_b1_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[1][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<1, 1>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, row, tid, lane, s_x, pre);;
}

// V11-P1: Compile-time B=2 8 KiB SMEM-staged low-register NVFP4 FP16x GEMV (8 blocks/SM, 0 spills):
//   - Fixes V10 B=2 20-44% regression vs B=4 caused by uncoalesced X_fp16 L1/L2 replays across 4 warps!
//   - Hoists k0=0..2047 read-only weight+scale prefetch ABOVE `pdl_wait_primary()`!
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gemv_nvfp4_fp16x_b2_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[2][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<2, 2>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, row, tid, lane, s_x, pre);;
}

// Compile-time B=3 SMEM-staged low-register NVFP4 FP16x GEMV (12 KiB SMEM, 8 blocks/SM, 0 spills).
// V10-P4: Hoists k0=0..2047 read-only weight+scale prefetch ABOVE `pdl_wait_primary()`!
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gemv_nvfp4_fp16x_b3_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[3][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<3, 3>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, row, tid, lane, s_x, pre);
    pdl_launch_dependents();
}

// Compile-time B=4 SMEM-staged low-register NVFP4 FP16x GEMV (16 KiB SMEM, 6 blocks/SM, 0 spills).
// V10-P4: Hoists k0=0..2047 read-only weight+scale prefetch ABOVE `pdl_wait_primary()`!
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void gemv_nvfp4_fp16x_b4_exact_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[4][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<4, 4>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, row, tid, lane, s_x, pre);
    pdl_launch_dependents();
}

// V11-P4: Helper to compute one 2048-elem K-tile (16 heads x 128) of GDN RMSNorm + sigmoid(z)
// directly into bank-conflict-free swizzled `s_x[bi][256]` with minimal live registers (0 spills!).
template <int B_CONST>
__device__ __forceinline__ void gdn_stage_norm_gate_tile_sm120(
    const float* __restrict__ Y_raw,
    const float* __restrict__ Z_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    float eps,
    int K,
    int k0,
    int tile_heads,
    int warp_id,
    int lane,
    uint4 (&s_x)[B_CONST][256]
) {
    const uint2 nw_raw = *reinterpret_cast<const uint2*>(norm_w + (lane << 2));
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
    const float2 nw01 = __bfloat1622float2(nw2[0]);
    const float2 nw23 = __bfloat1622float2(nw2[1]);

    #pragma unroll 1
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float* y_tok = Y_raw + (size_t)bi * K + k0;
        const float* z_tok = Z_gate + (size_t)bi * K + k0;
        #pragma unroll 1
        for (int h_it = 0; h_it < 4; ++h_it) {
            const int h_local = h_it * 4 + warp_id;
            if (h_local < tile_heads) {
                const int off = (h_local << 7) + (lane << 2);
                const float4 y = *reinterpret_cast<const float4*>(y_tok + off);
                const float4 zv = *reinterpret_cast<const float4*>(z_tok + off);

                float ss = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
                ss = warp_reduce_sum_all_sm120(ss);
                const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

                const float r0 = y.x * inv_rms * nw01.x * sigmoid_f(zv.x);
                const float r1 = y.y * inv_rms * nw01.y * sigmoid_f(zv.y);
                const float r2 = y.z * inv_rms * nw23.x * sigmoid_f(zv.z);
                const float r3 = y.w * inv_rms * nw23.y * sigmoid_f(zv.w);

                __half2 h2[2];
                h2[0] = __floats2half2_rn(r0, r1);
                h2[1] = __floats2half2_rn(r2, r3);
                const int u = (h_local << 4) + (lane >> 1);
                const int swiz = smem_x_swiz_u4_sm120(u >> 2, u & 3);
                reinterpret_cast<uint2*>(&s_x[bi][swiz])[lane & 1] = *reinterpret_cast<const uint2*>(h2);
            }
        }
    }
}

// V11-P4: Fused GDN per-head RMSNorm (128-dim, BF16 non-shifted norm_w) + sigmoid(z) gate +
// NVFP4 `out_proj` GEMV helper!
//   - Eliminates 30 standalone `gdn_rmsnorm_silu_gate_fp16_d128` launches AND 30 intermediate FP16
//     global memory round-trips per decode step!
//   - Matches `gdn_rmsnorm_silu_gate_fp16_d128` + `gemv_nvfp4_fp16x` bit-for-bit:
//       out = (y * rsqrtf(mean(y^2) + eps)) * norm_w * sigmoid_f(z) -> __half2 -> swizzled s_x.
//   - Consumes PDL-hoisted `k0=0` weights first so `pre` dies before `k0 >= 2048` (0 register spills!).
template <int B_CONST>
__device__ __forceinline__ void fused_gdn_norm_gate_out_proj_impl(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const float* __restrict__ Y_raw,
    const float* __restrict__ Z_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y_out,
    int N,
    int K,
    int row,
    int warp_id,
    int lane,
    uint4 (&s_x)[B_CONST][256],
    const Nvfp4K0PrefetchSm120& pre
) {
    const int scales_per_row = K >> 4;
    const uint4* w_row = (row < N) ? reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1)) : nullptr;
    const uint16_t* s_row = (row < N) ? reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row) : nullptr;

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    // First tile k0 = 0..min(2048, K): stage norm+gate into swizzled SMEM while pre-fetched weights land!
    {
        const int tile_k = min(2048, K);
        const int tile_heads = tile_k >> 7;
        const int tile_vec = tile_k >> 5;
        gdn_stage_norm_gate_tile_sm120<B_CONST>(
            Y_raw, Z_gate, norm_w, eps, K, 0, tile_heads, warp_id, lane, s_x
        );
        __syncthreads();

        if (row < N) {
            if (pre.aligned_32) {
                const int tile_vec2 = tile_vec >> 1;
                if (lane < tile_vec2) {
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, B_CONST>(
                        pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), s_x, lane << 1, acc
                    );
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, B_CONST>(
                        pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), s_x, (lane << 1) + 1, acc
                    );
                }
            } else {
                if (lane < tile_vec) {
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, B_CONST>(
                        pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), s_x, lane, acc
                    );
                    if (lane + 32 < tile_vec) {
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, B_CONST>(
                            pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), s_x, lane + 32, acc
                        );
                    }
                }
            }
        }
    }

    // Remaining tiles k0 = 2048..K (`pre` is now dead -> zero extra live registers!).
    if (K > 2048) {
        __syncthreads();
        #pragma unroll 1
        for (int k0 = 2048; k0 < K; k0 += 2048) {
            const int tile_k = min(2048, K - k0);
            const int tile_heads = tile_k >> 7;
            const int tile_vec = tile_k >> 5;
            const int vec_base = k0 >> 5;

            gdn_stage_norm_gate_tile_sm120<B_CONST>(
                Y_raw, Z_gate, norm_w, eps, K, k0, tile_heads, warp_id, lane, s_x
            );
            __syncthreads();

            if (row < N) {
                if (pre.aligned_32 && ((tile_vec & 1) == 0)) {
                    const int tile_vec2 = tile_vec >> 1;
                    const uint32_t* s_tile_u32 = reinterpret_cast<const uint32_t*>(s_row + vec_base);
                    #pragma unroll 1
                    for (int c2 = lane; c2 < tile_vec2; c2 += 32) {
                        const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + vec_base + (c2 << 1));
                        const uint32_t sc_u32 = ld_cs_u32_sm120(s_tile_u32 + c2);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, B_CONST>(
                            raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), s_x, c2 << 1, acc
                        );
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, B_CONST>(
                            raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), s_x, (c2 << 1) + 1, acc
                        );
                    }
                } else {
                    #pragma unroll 1
                    for (int c = lane; c < tile_vec; c += 32) {
                        const uint4 raw = ld_cs_u4_sm120(w_row + vec_base + c);
                        const uint16_t sc_raw = ld_cs_u16_sm120(s_row + vec_base + c);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, B_CONST>(raw, sc_raw, s_x, c, acc);
                    }
                }
            }
            if (k0 + 2048 < K) {
                __syncthreads();
            }
        }
    }

    if (row < N) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const float sum = warp_reduce_sum(acc[bi]) * tensor_scale;
            if (lane == 0) {
                Y_out[(size_t)bi * N + row] = sum;
            }
        }
    }
}

// V11-P4: Exact B=1 fused GDN RMSNorm + sigmoid(z) gate + NVFP4 out_proj (4 KiB SMEM, 0 spills).
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_gdn_norm_gate_out_proj_b1_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const float* __restrict__ Y_raw,
    const float* __restrict__ Z_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y_out,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[1][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();
    fused_gdn_norm_gate_out_proj_impl<1>(
        W_u8, W_scale, tensor_scale, Y_raw, Z_gate, norm_w, eps, Y_out, N, K, row, warp_id, lane, s_x, pre
    );;
}

// V11-P4: Exact B=2 fused GDN RMSNorm + sigmoid(z) gate + NVFP4 out_proj (8 KiB SMEM, 0 spills).
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void fused_gdn_norm_gate_out_proj_b2_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const float* __restrict__ Y_raw,
    const float* __restrict__ Z_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y_out,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[2][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();
    fused_gdn_norm_gate_out_proj_impl<2>(
        W_u8, W_scale, tensor_scale, Y_raw, Z_gate, norm_w, eps, Y_out, N, K, row, warp_id, lane, s_x, pre
    );;
}

// V11-P4: Exact B=3 fused GDN RMSNorm + sigmoid(z) gate + NVFP4 out_proj (12 KiB SMEM, 0 spills).
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void fused_gdn_norm_gate_out_proj_b3_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const float* __restrict__ Y_raw,
    const float* __restrict__ Z_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y_out,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[3][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();
    fused_gdn_norm_gate_out_proj_impl<3>(
        W_u8, W_scale, tensor_scale, Y_raw, Z_gate, norm_w, eps, Y_out, N, K, row, warp_id, lane, s_x, pre
    );;
}

// V11-P4: Exact B=4 fused GDN RMSNorm + sigmoid(z) gate + NVFP4 out_proj (16 KiB SMEM, 0 spills).
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void fused_gdn_norm_gate_out_proj_b4_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const float* __restrict__ Y_raw,
    const float* __restrict__ Z_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    float eps,
    float* __restrict__ Y_out,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[4][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();
    fused_gdn_norm_gate_out_proj_impl<4>(
        W_u8, W_scale, tensor_scale, Y_raw, Z_gate, norm_w, eps, Y_out, N, K, row, warp_id, lane, s_x, pre
    );;
}

// Batched pre-converted X_fp16 NVFP4 weight-reusing GEMV for MTP verify & lm_head (B = 1..4+):
//   - Zero-SMEM for B=1, 2; bank-conflict-free 16 KiB SMEM-staged for B=3, 4!
//   - Preserves exact 8-arg API so existing callers automatically get the V7 speedup!
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void gemv_nvfp4_fp16x_b4_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16, // [B, K]
    float* __restrict__ Y,             // [B, N]
    int N,
    int K,
    int B
) {
    if (blockIdx.x * 4 >= N || B <= 0) return;
    __shared__ __align__(16) uint4 s_x[4][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();
    gemv_nvfp4_fp16x_dispatch_b_sm120<4>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, B, row, tid, lane, s_x);;
}

// Compile-time B=5 SMEM-staged NVFP4 FP16x GEMV (20 KiB SMEM, 4-5 blocks/SM, single W read, 0 spills).
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void gemv_nvfp4_fp16x_b5_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[5][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    pdl_wait_primary();
    gemv_nvfp4_fp16x_constb_impl_smem<5, 5>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, row, tid, lane, s_x);
    pdl_launch_dependents();
}

// Compile-time B=6 SMEM-staged NVFP4 FP16x GEMV (24 KiB SMEM, 4 blocks/SM, single W read, 0 spills).
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void gemv_nvfp4_fp16x_b6_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[6][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    pdl_wait_primary();
    gemv_nvfp4_fp16x_constb_impl_smem<6, 6>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, row, tid, lane, s_x);
    pdl_launch_dependents();
}

// Compile-time B=8 SMEM-staged NVFP4 FP16x GEMV (32 KiB SMEM, 3 blocks/SM, single W read, 0 spills).
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 3) void gemv_nvfp4_fp16x_b8_exact_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[8][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    pdl_wait_primary();
    gemv_nvfp4_fp16x_constb_impl_smem<8, 8>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, row, tid, lane, s_x);
    pdl_launch_dependents();
}

// Universal B = 1..=8+ dispatcher reading W strictly ONCE across up to 8 tokens:
//   - B=1, 2: zero-SMEM direct L1 path
//   - B=3..=8: single-W-read bank-conflict-free SMEM-staged path (32 KiB SMEM, 0 spills!)
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 3) void gemv_nvfp4_fp16x_b8_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16, // [B, K]
    float* __restrict__ Y,             // [B, N]
    int N,
    int K,
    int B
) {
    if (blockIdx.x * 4 >= N || B <= 0) return;
    __shared__ __align__(16) uint4 s_x[8][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    pdl_wait_primary();
    for (int b0 = 0; b0 < B; b0 += 8) {
        const int tile = min(8, B - b0);
        const __half* x_tile = X_fp16 + (size_t)b0 * K;
        float* y_tile = Y + (size_t)b0 * N;
        if (tile == 1) {
            gemv_nvfp4_fp16x_constb_impl<1>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, lane);
        } else if (tile == 2) {
            gemv_nvfp4_fp16x_constb_impl<2>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, lane);
        } else if (tile == 3) {
            gemv_nvfp4_fp16x_constb_impl_smem<3, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else if (tile == 4) {
            gemv_nvfp4_fp16x_constb_impl_smem<4, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else if (tile == 5) {
            gemv_nvfp4_fp16x_constb_impl_smem<5, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else if (tile == 6) {
            gemv_nvfp4_fp16x_constb_impl_smem<6, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else if (tile == 7) {
            gemv_nvfp4_fp16x_constb_impl_smem<7, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else {
            gemv_nvfp4_fp16x_constb_impl_smem<8, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        }
    }
    pdl_launch_dependents();
}

// V9: SMEM-staged batched small-N (e.g. hc.down [256, 8192] reading hc_normed_fp16) NVFP4 FP16x GEMV
// for B = 1..=8:
//   - Stages 2048-elem K-tiles of `X_fp16` into 32 KiB SMEM `s_x[8][256]` via 100% coalesced `uint4`
//     loads AND stages vectorized 128-bit `uint4` weights (`ld_cs_u4_sm120`) + deduplicated 2-byte
//     `uint16_t` scales (`ld_cs_u16_sm120`) into 1.125 KiB SMEM `s_w[64]` / `s_sc[64]` in the SAME
//     barrier (eliminates 32-bit/1-byte load waste, 4x fewer weight & scale load instructions, 0 spills!).
// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 3) void gemv_nvfp4_fp16x_small_n_batched_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16, // [B, K]
    float* __restrict__ Y,             // [B, N]
    int N,
    int K,
    int B
) {
    const int row = blockIdx.x;
    if (row >= N || B <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int scales_per_row = K >> 4;
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row_u16 = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    __shared__ __align__(16) uint4 s_x[8][256]; // 32 KiB SMEM: 8 tokens x 2048 FP16
    __shared__ __align__(16) uint4 s_w[64];     // 1 KiB SMEM: 64 vectorized uint4 weight chunks
    __shared__ uint16_t s_sc[64];               // 128 B SMEM: 64 deduplicated FP8x2 scale pairs
    __shared__ float s_red[8][8];

    // V10-P1: Hoist first k0=0 read-only weight & scale prefetch ABOVE pdl_wait_primary()!
    const int tile_vec0 = min(2048, K) >> 5;
    uint4 pre_w0{};
    uint16_t pre_sc0 = 0u;
    if (tid < tile_vec0) {
        pre_w0 = ld_cs_u4_sm120(w_row_u4 + tid);
        pre_sc0 = ld_cs_u16_sm120(s_row_u16 + tid);
    }

    pdl_wait_primary();

    for (int b0 = 0; b0 < B; b0 += 8) {
        const int tile = min(8, B - b0);
        float acc[8];
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

        for (int k0 = 0; k0 < K; k0 += 2048) {
            const int tile_k = min(2048, K - k0);
            const int tile_u4 = tile_k >> 3;  // 8 FP16 per uint4 (<= 256)
            const int tile_vec = tile_k >> 5; // 32 NVFP4 weights per uint4 (<= 64)
            const int vec_base = k0 >> 5;

            if (tid < tile_u4) {
                for (int bi = 0; bi < tile; ++bi) {
                    const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)(b0 + bi) * K + k0);
                    s_x[bi][tid] = x_u4[tid];
                }
            }
            if (tid < tile_vec) {
                if (b0 == 0 && k0 == 0) {
                    s_w[tid] = pre_w0;
                    s_sc[tid] = pre_sc0;
                } else {
                    s_w[tid] = ld_cs_u4_sm120(w_row_u4 + vec_base + tid);
                    s_sc[tid] = ld_cs_u16_sm120(s_row_u16 + vec_base + tid);
                }
            }
            __syncthreads();

            if (tid < tile_u4) {
                const int chunk = tid >> 2; // 0..63
                const int q = tid & 3;      // 0..3 (8 NVFP4 weights = 4 bytes)
                const uint32_t raw_w = reinterpret_cast<const uint32_t*>(&s_w[chunk])[q];
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw_w);
                const float2 sc2 = fp8x2_to_f2(s_sc[chunk]);
                const float sc = (q < 2) ? sc2.x : sc2.y;

                const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);

                for (int bi = 0; bi < tile; ++bi) {
                    const uint4 xr = s_x[bi][tid];
                    const __half2* xh = reinterpret_cast<const __half2*>(&xr);
                    __half2 a = __hmul2(w0, xh[0]);
                    a = __hfma2(w1, xh[1], a);
                    a = __hfma2(w2, xh[2], a);
                    a = __hfma2(w3, xh[3], a);
                    const float2 f = __half22float2(a);
                    acc[bi] = fmaf(f.x + f.y, sc, acc[bi]);
                }
            }
            if (k0 + 2048 < K) {
                __syncthreads();
            }
        }

        for (int bi = 0; bi < tile; ++bi) {
            const float ws = warp_reduce_sum(acc[bi]);
            if (lane == 0) s_red[bi][warp_id] = ws;
        }
        __syncthreads();

        if (tid < 32) {
            for (int bi = 0; bi < tile; ++bi) {
                float tot = (tid < 8) ? s_red[bi][tid] : 0.0f;
                tot = warp_reduce_sum(tot);
                if (tid == 0) {
                    Y[(size_t)(b0 + bi) * N + row] = tot * tensor_scale;
                }
            }
        }
    }

    pdl_launch_dependents();
}

// V11-P2: Zero-s_x, zero-s_w, single-pass small-N NVFP4 FP16x GEMV specialized for B = 1..=2
// (e.g. hc.down [256, 8192]):
//   - Eliminates 8 K-loop `__syncthreads()` and useless single-thread SMEM round-trips!
//   - For K = 8192, Block = 256: EVERY thread reads EXACTLY ONE coalesced `uint4` (32 weights) +
//     ONE `uint16_t` scale (hoisted ABOVE `pdl_wait_primary()`) + 4 `uint4` L1/L2-hot `X_fp16` per
//     token -> ZERO K-loop iterations, ZERO K-loop barriers, ONLY 64 B SMEM `s_red[2][8]`!
// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 6) void gemv_nvfp4_fp16x_small_n_b2_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16, // [B, K]
    float* __restrict__ Y,             // [B, N]
    int N,
    int K,
    int B
) {
    const int row = blockIdx.x;
    if (row >= N || B <= 0) return;

    const int tid = threadIdx.x;           // 0..255
    const int warp_id = tid >> 5;          // 0..7
    const int lane = tid & 31;             // 0..31
    const int num_warps = blockDim.x >> 5; // 8 for Block=256
    const int k_vec = K >> 5;              // 32 NVFP4 weights = 16 bytes (256 for K=8192)
    const int scales_per_row = K >> 4;
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row_u16 = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    __shared__ float s_red[2][8]; // ONLY 64 B SMEM!

    // Hoist initial idx = tid read-only weight & scale prefetch ABOVE pdl_wait_primary()!
    uint4 pre_w0{};
    uint16_t pre_sc0 = 0u;
    if (tid < k_vec) {
        pre_w0 = ld_cs_u4_sm120(w_row_u4 + tid);
        pre_sc0 = ld_cs_u16_sm120(s_row_u16 + tid);
    }

    pdl_wait_primary();

    for (int b0 = 0; b0 < B; b0 += 2) {
        const int tile = min(2, B - b0);
        const __half* x0_row = X_fp16 + (size_t)b0 * K;
        const __half* x1_row = (tile > 1) ? (X_fp16 + (size_t)(b0 + 1) * K) : nullptr;
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (int idx = tid; idx < k_vec; idx += blockDim.x) {
            if (b0 > 0 || idx != tid) {
                pre_w0 = ld_cs_u4_sm120(w_row_u4 + idx);
                pre_sc0 = ld_cs_u16_sm120(s_row_u16 + idx);
            }
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&pre_w0);
            const float2 sc = fp8x2_to_f2(pre_sc0);
            const int k_base = idx << 5;

            // First 16 weights (bytes[0..7], scale sc.x) -> 8 __half2 weight regs reused across tokens.
            {
                const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);

                {
                    const uint4 xr0 = *reinterpret_cast<const uint4*>(x0_row + k_base);
                    const uint4 xr1 = *reinterpret_cast<const uint4*>(x0_row + k_base + 8);
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                    __half2 a = __hmul2(w0, x0[0]);
                    a = __hfma2(w1, x0[1], a); a = __hfma2(w2, x0[2], a); a = __hfma2(w3, x0[3], a);
                    a = __hfma2(w4, x1[0], a); a = __hfma2(w5, x1[1], a); a = __hfma2(w6, x1[2], a);
                    a = __hfma2(w7, x1[3], a);
                    const float2 f = __half22float2(a);
                    acc0 = fmaf(f.x + f.y, sc.x, acc0);
                }
                if (tile > 1) {
                    const uint4 xr0 = *reinterpret_cast<const uint4*>(x1_row + k_base);
                    const uint4 xr1 = *reinterpret_cast<const uint4*>(x1_row + k_base + 8);
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                    __half2 a = __hmul2(w0, x0[0]);
                    a = __hfma2(w1, x0[1], a); a = __hfma2(w2, x0[2], a); a = __hfma2(w3, x0[3], a);
                    a = __hfma2(w4, x1[0], a); a = __hfma2(w5, x1[1], a); a = __hfma2(w6, x1[2], a);
                    a = __hfma2(w7, x1[3], a);
                    const float2 f = __half22float2(a);
                    acc1 = fmaf(f.x + f.y, sc.x, acc1);
                }
            }
            // Second 16 weights (bytes[8..15], scale sc.y) -> reuses same 8 __half2 weight regs.
            {
                const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);

                {
                    const uint4 xr2 = *reinterpret_cast<const uint4*>(x0_row + k_base + 16);
                    const uint4 xr3 = *reinterpret_cast<const uint4*>(x0_row + k_base + 24);
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                    __half2 a = __hmul2(w0, x2[0]);
                    a = __hfma2(w1, x2[1], a); a = __hfma2(w2, x2[2], a); a = __hfma2(w3, x2[3], a);
                    a = __hfma2(w4, x3[0], a); a = __hfma2(w5, x3[1], a); a = __hfma2(w6, x3[2], a);
                    a = __hfma2(w7, x3[3], a);
                    const float2 f = __half22float2(a);
                    acc0 = fmaf(f.x + f.y, sc.y, acc0);
                }
                if (tile > 1) {
                    const uint4 xr2 = *reinterpret_cast<const uint4*>(x1_row + k_base + 16);
                    const uint4 xr3 = *reinterpret_cast<const uint4*>(x1_row + k_base + 24);
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                    __half2 a = __hmul2(w0, x2[0]);
                    a = __hfma2(w1, x2[1], a); a = __hfma2(w2, x2[2], a); a = __hfma2(w3, x2[3], a);
                    a = __hfma2(w4, x3[0], a); a = __hfma2(w5, x3[1], a); a = __hfma2(w6, x3[2], a);
                    a = __hfma2(w7, x3[3], a);
                    const float2 f = __half22float2(a);
                    acc1 = fmaf(f.x + f.y, sc.y, acc1);
                }
            }
        }

        const float ws0 = warp_reduce_sum(acc0);
        if (lane == 0) s_red[0][warp_id] = ws0;
        if (tile > 1) {
            const float ws1 = warp_reduce_sum(acc1);
            if (lane == 0) s_red[1][warp_id] = ws1;
        }
        __syncthreads();

        if (tid < 32) {
            float tot0 = (tid < num_warps) ? s_red[0][tid] : 0.0f;
            tot0 = warp_reduce_sum(tot0);
            if (tid == 0) {
                Y[(size_t)b0 * N + row] = tot0 * tensor_scale;
            }
            if (tile > 1) {
                float tot1 = (tid < num_warps) ? s_red[1][tid] : 0.0f;
                tot1 = warp_reduce_sum(tot1);
                if (tid == 0) {
                    Y[(size_t)(b0 + 1) * N + row] = tot1 * tensor_scale;
                }
            }
        }
        if (b0 + 2 < B) {
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// V11-P2: Zero-s_x, zero-s_w, single-pass small-N NVFP4 FP16x GEMV specialized for B = 1..=4
// (e.g. hc.down [256, 8192]):
//   - Eliminates 32 KiB SMEM + 8 K-loop barriers! ONLY 128 B SMEM `s_red[4][8]` -> 5 blocks/SM!
//   - Splits each 16-weight group into two 4-byte (`w0..w3`) passes reusing 4 `__half2` weight regs
//     and 4 `uint4` load regs across tokens -> bit-exact 8-term half2 sum in <= 48 regs, 0 spills!
//   - Hoists initial `idx = tid` weight + scale prefetch ABOVE `pdl_wait_primary()`!
// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 5) void gemv_nvfp4_fp16x_small_n_b4_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16, // [B, K]
    float* __restrict__ Y,             // [B, N]
    int N,
    int K,
    int B
) {
    const int row = blockIdx.x;
    if (row >= N || B <= 0) return;

    const int tid = threadIdx.x;           // 0..255
    const int warp_id = tid >> 5;          // 0..7
    const int lane = tid & 31;             // 0..31
    const int num_warps = blockDim.x >> 5; // 8 for Block=256
    const int k_vec = K >> 5;              // 32 NVFP4 weights = 16 bytes (256 for K=8192)
    const int scales_per_row = K >> 4;
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row_u16 = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    __shared__ float s_red[4][8]; // ONLY 128 B SMEM!

    // Hoist initial idx = tid read-only weight & scale prefetch ABOVE pdl_wait_primary()!
    uint4 pre_w0{};
    uint16_t pre_sc0 = 0u;
    if (tid < k_vec) {
        pre_w0 = ld_cs_u4_sm120(w_row_u4 + tid);
        pre_sc0 = ld_cs_u16_sm120(s_row_u16 + tid);
    }

    pdl_wait_primary();

    for (int b0 = 0; b0 < B; b0 += 4) {
        const int tile = min(4, B - b0);
        const __half* x_tok0 = X_fp16 + (size_t)b0 * K;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        #pragma unroll 1
        for (int idx = tid; idx < k_vec; idx += blockDim.x) {
            if (b0 > 0 || idx != tid) {
                pre_w0 = ld_cs_u4_sm120(w_row_u4 + idx);
                pre_sc0 = ld_cs_u16_sm120(s_row_u16 + idx);
            }
            const float2 sc = fp8x2_to_f2(pre_sc0);
            const __half* xb = x_tok0 + (idx << 5);

            // Process 2 groups of 16 weights (g=0 -> sc.x, g=1 -> sc.y), each in two 4-byte passes
            // using direct register shift/extract (zero address-of `&pre_w0` -> 0 bytes stack frame,
            // 0 spills, <= 40 regs, 6 blocks/SM!).
            #pragma unroll 1
            for (int g = 0; g < 2; ++g) {
                const uint32_t w_lo = (g == 0) ? pre_w0.x : pre_w0.z;
                const uint32_t w_hi = (g == 0) ? pre_w0.y : pre_w0.w;
                const __half* xg = xb + (g << 4);
                const float gsc = (g == 0) ? sc.x : sc.y;

                __half2 a0, a1, a2, a3;
                {
                    const __half2 w0 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo & 0xFFu));
                    const __half2 w1 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((w_lo >> 8) & 0xFFu));
                    const __half2 w2 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((w_lo >> 16) & 0xFFu));
                    const __half2 w3 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 24));
                    {
                        const uint4 xr = *reinterpret_cast<const uint4*>(xg);
                        const __half2* xh = reinterpret_cast<const __half2*>(&xr);
                        a0 = __hfma2(w3, xh[3], __hfma2(w2, xh[2], __hfma2(w1, xh[1], __hmul2(w0, xh[0]))));
                    }
                    if (tile > 1) {
                        const uint4 xr = *reinterpret_cast<const uint4*>(xg + K);
                        const __half2* xh = reinterpret_cast<const __half2*>(&xr);
                        a1 = __hfma2(w3, xh[3], __hfma2(w2, xh[2], __hfma2(w1, xh[1], __hmul2(w0, xh[0]))));
                    }
                    if (tile > 2) {
                        const uint4 xr = *reinterpret_cast<const uint4*>(xg + (size_t)2 * K);
                        const __half2* xh = reinterpret_cast<const __half2*>(&xr);
                        a2 = __hfma2(w3, xh[3], __hfma2(w2, xh[2], __hfma2(w1, xh[1], __hmul2(w0, xh[0]))));
                    }
                    if (tile > 3) {
                        const uint4 xr = *reinterpret_cast<const uint4*>(xg + (size_t)3 * K);
                        const __half2* xh = reinterpret_cast<const __half2*>(&xr);
                        a3 = __hfma2(w3, xh[3], __hfma2(w2, xh[2], __hfma2(w1, xh[1], __hmul2(w0, xh[0]))));
                    }
                }
                {
                    const __half2 w0 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi & 0xFFu));
                    const __half2 w1 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((w_hi >> 8) & 0xFFu));
                    const __half2 w2 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((w_hi >> 16) & 0xFFu));
                    const __half2 w3 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 24));
                    {
                        const uint4 xr = *reinterpret_cast<const uint4*>(xg + 8);
                        const __half2* xh = reinterpret_cast<const __half2*>(&xr);
                        a0 = __hfma2(w3, xh[3], __hfma2(w2, xh[2], __hfma2(w1, xh[1], __hfma2(w0, xh[0], a0))));
                        const float2 f = __half22float2(a0);
                        acc0 = fmaf(f.x + f.y, gsc, acc0);
                    }
                    if (tile > 1) {
                        const uint4 xr = *reinterpret_cast<const uint4*>(xg + K + 8);
                        const __half2* xh = reinterpret_cast<const __half2*>(&xr);
                        a1 = __hfma2(w3, xh[3], __hfma2(w2, xh[2], __hfma2(w1, xh[1], __hfma2(w0, xh[0], a1))));
                        const float2 f = __half22float2(a1);
                        acc1 = fmaf(f.x + f.y, gsc, acc1);
                    }
                    if (tile > 2) {
                        const uint4 xr = *reinterpret_cast<const uint4*>(xg + (size_t)2 * K + 8);
                        const __half2* xh = reinterpret_cast<const __half2*>(&xr);
                        a2 = __hfma2(w3, xh[3], __hfma2(w2, xh[2], __hfma2(w1, xh[1], __hfma2(w0, xh[0], a2))));
                        const float2 f = __half22float2(a2);
                        acc2 = fmaf(f.x + f.y, gsc, acc2);
                    }
                    if (tile > 3) {
                        const uint4 xr = *reinterpret_cast<const uint4*>(xg + (size_t)3 * K + 8);
                        const __half2* xh = reinterpret_cast<const __half2*>(&xr);
                        a3 = __hfma2(w3, xh[3], __hfma2(w2, xh[2], __hfma2(w1, xh[1], __hfma2(w0, xh[0], a3))));
                        const float2 f = __half22float2(a3);
                        acc3 = fmaf(f.x + f.y, gsc, acc3);
                    }
                }
            }
        }

        const float ws0 = warp_reduce_sum(acc0);
        if (lane == 0) s_red[0][warp_id] = ws0;
        if (tile > 1) {
            const float ws1 = warp_reduce_sum(acc1);
            if (lane == 0) s_red[1][warp_id] = ws1;
        }
        if (tile > 2) {
            const float ws2 = warp_reduce_sum(acc2);
            if (lane == 0) s_red[2][warp_id] = ws2;
        }
        if (tile > 3) {
            const float ws3 = warp_reduce_sum(acc3);
            if (lane == 0) s_red[3][warp_id] = ws3;
        }
        __syncthreads();

        if (tid < 32) {
            float tot0 = (tid < num_warps) ? s_red[0][tid] : 0.0f;
            tot0 = warp_reduce_sum(tot0);
            if (tid == 0) {
                Y[(size_t)b0 * N + row] = tot0 * tensor_scale;
            }
            if (tile > 1) {
                float tot1 = (tid < num_warps) ? s_red[1][tid] : 0.0f;
                tot1 = warp_reduce_sum(tot1);
                if (tid == 0) {
                    Y[(size_t)(b0 + 1) * N + row] = tot1 * tensor_scale;
                }
            }
            if (tile > 2) {
                float tot2 = (tid < num_warps) ? s_red[2][tid] : 0.0f;
                tot2 = warp_reduce_sum(tot2);
                if (tid == 0) {
                    Y[(size_t)(b0 + 2) * N + row] = tot2 * tensor_scale;
                }
            }
            if (tile > 3) {
                float tot3 = (tid < num_warps) ? s_red[3][tid] : 0.0f;
                tot3 = warp_reduce_sum(tot3);
                if (tid == 0) {
                    Y[(size_t)(b0 + 3) * N + row] = tot3 * tensor_scale;
                }
            }
        }
        if (b0 + 4 < B) {
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// 4-way fused GDN input projection (qkv NVFP4 + z NVFP4 + a BF16 + b BF16) in ONE kernel launch!
//   - Eliminates 3 launches/layer x 30 linear layers = 90 kernel launches/token!
//   - Blocks [0 .. qkv_blocks): 4 rows/block of qkv via gemv_nvfp4_fp16x_constb_impl
//   - Blocks [qkv_blocks .. qkv_blocks + z_blocks): 4 rows/block of z via gemv_nvfp4_fp16x_constb_impl
//   - Blocks [a_start .. a_start + N_a): 1 row/block of a (exact F32 precision matching gemv_bf16!)
//   - Blocks [b_start .. b_start + N_b): 1 row/block of b (exact F32 precision matching gemv_bf16!)
// Grid: ((N_qkv + 3) / 4 + (N_z + 3) / 4 + N_a + N_b, 1, 1) [= (3136, 1, 1)], Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void fused_gdn_in_proj_4way_sm120(
    const uint8_t* __restrict__ W_qkv_u8,
    const uint8_t* __restrict__ W_qkv_scale,
    float qkv_tensor_scale,
    const uint8_t* __restrict__ W_z_u8,
    const uint8_t* __restrict__ W_z_scale,
    float z_tensor_scale,
    const __nv_bfloat16* __restrict__ W_a_bf16,
    const __nv_bfloat16* __restrict__ W_b_bf16,
    const __half* __restrict__ X_fp16,
    const float* __restrict__ X_f32,
    float* __restrict__ Y_qkv,
    float* __restrict__ Y_z,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int N_qkv,
    int N_z,
    int N_a,
    int N_b,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int qkv_blocks = (N_qkv + 3) >> 2;
    const int z_blocks = (N_z + 3) >> 2;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + N_a;
    const int total_blocks = b_start + N_b;
    if (blk >= total_blocks || B <= 0) return;

    __shared__ __align__(16) uint4 s_x[4][256];
    __shared__ float s_red[4][4];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_primary();

    if (blk < qkv_blocks) {
        const int row = blk * 4 + warp_id;
        gemv_nvfp4_fp16x_dispatch_b_sm120<4>(
            W_qkv_u8, W_qkv_scale, qkv_tensor_scale, X_fp16, Y_qkv, N_qkv, K, B, row, tid, lane, s_x
        );
    } else if (blk < a_start) {
        const int row = (blk - qkv_blocks) * 4 + warp_id;
        gemv_nvfp4_fp16x_dispatch_b_sm120<4>(
            W_z_u8, W_z_scale, z_tensor_scale, X_fp16, Y_z, N_z, K, B, row, tid, lane, s_x
        );
    } else if (blk < b_start) {
        const int row = blk - a_start;
        gemv_bf16_1row_block128_dispatch(W_a_bf16, X_f32, Y_a, N_a, K, B, row, tid, s_red);
    } else {
        const int row = blk - b_start;
        gemv_bf16_1row_block128_dispatch(W_b_bf16, X_f32, Y_b, N_b, K, B, row, tid, s_red);
    }

    pdl_launch_dependents();
}

// 3-way fused Full Attention QKV NVFP4 projection (q_proj + k_proj + v_proj) in ONE launch!
//   - Eliminates 2 launches/layer x 10 full-attn layers = 20 kernel launches/token!
//   - Supports B = 1..=8 via b0 = 0, 4 loop with bank-conflict-free 16 KiB SMEM staging for tile 3..4!
// Grid: ((N_q + 3) / 4 + (N_k + 3) / 4 + (N_v + 3) / 4, 1, 1) [= (2304, 1, 1)], Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_qkv_proj_3way_sm120(
    const uint8_t* __restrict__ W_q_u8,
    const uint8_t* __restrict__ W_q_scale,
    float q_tensor_scale,
    const uint8_t* __restrict__ W_k_u8,
    const uint8_t* __restrict__ W_k_scale,
    float k_tensor_scale,
    const uint8_t* __restrict__ W_v_u8,
    const uint8_t* __restrict__ W_v_scale,
    float v_tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y_q,
    float* __restrict__ Y_k,
    float* __restrict__ Y_v,
    int N_q,
    int N_k,
    int N_v,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int q_blocks = (N_q + 3) >> 2;
    const int k_blocks = (N_k + 3) >> 2;
    const int v_blocks = (N_v + 3) >> 2;
    const int k_end = q_blocks + k_blocks;
    const int total_blocks = k_end + v_blocks;
    if (blk >= total_blocks || B <= 0) return;

    __shared__ __align__(16) uint4 s_x[4][256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_primary();

    if (blk < q_blocks) {
        const int row = blk * 4 + warp_id;
        gemv_nvfp4_fp16x_dispatch_b_sm120<4>(
            W_q_u8, W_q_scale, q_tensor_scale, X_fp16, Y_q, N_q, K, B, row, tid, lane, s_x
        );
    } else if (blk < k_end) {
        const int row = (blk - q_blocks) * 4 + warp_id;
        gemv_nvfp4_fp16x_dispatch_b_sm120<4>(
            W_k_u8, W_k_scale, k_tensor_scale, X_fp16, Y_k, N_k, K, B, row, tid, lane, s_x
        );
    } else {
        const int row = (blk - k_end) * 4 + warp_id;
        gemv_nvfp4_fp16x_dispatch_b_sm120<4>(
            W_v_u8, W_v_scale, v_tensor_scale, X_fp16, Y_v, N_v, K, B, row, tid, lane, s_x
        );
    }

    pdl_launch_dependents();
}

// Parallel warp+block Top-8 MoE router replacing the 13.5 us single-thread 256-expert sort!
// Matches `moe_router_top8_256` in qwen4_sm121.cu 100% bit-for-bit:
//   1. Softmax over all 256 experts
//   2. 8 iterations of O(log2(256)) parallel warp+block argmax (lowest expert index wins ties)
//   3. Renormalize top-8 weights to sum to 1.0
// Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_router_top8_256_fast(
    const float* __restrict__ logits,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_weights,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int e = threadIdx.x;    // 0..255
    const int warp_id = e >> 5;   // 0..7
    const int lane = e & 31;      // 0..31

    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_inv_sum;
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];
    __shared__ int32_t s_win_i;

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    // Step 1: Full-256 softmax (exact match with moe_router_top8_256; dedicated s_max/s_inv_sum avoids WAR race).
    const float v = logits[(size_t)b * 256 + e];
    const float wmax = warp_reduce_max_sm120(v);
    if (lane == 0) s_red[warp_id] = wmax;
    __syncthreads();

    if (e < 32) {
        float m = (e < 8) ? s_red[e] : -__int_as_float(0x7f800000);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        }
        if (e == 0) s_max = m;
    }
    __syncthreads();

    const float p = __expf(v - s_max);
    const float wsum = warp_reduce_sum(p);
    if (lane == 0) s_red[warp_id] = wsum;
    __syncthreads();

    if (e < 32) {
        float s = (e < 8) ? s_red[e] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
        }
        if (e == 0) s_inv_sum = 1.0f / fmaxf(s, 1e-12f);
    }
    __syncthreads();

    float prob = p * s_inv_sum;

    // Step 2: 8 iterations of parallel warp+block argmax (~80 cycles total vs 2,048 serial steps!).
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = prob;
        int32_t bi = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            argmax_update_sm120(bv, bi, ov, oi);
        }
        if (lane == 0) {
            s_wv[warp_id] = bv;
            s_wi[warp_id] = bi;
        }
        __syncthreads();

        if (e < 32) {
            float wv = (e < 8) ? s_wv[e] : -2.0f;
            int32_t wi = (e < 8) ? s_wi[e] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                argmax_update_sm120(wv, wi, ov, oi);
            }
            if (e == 0) {
                s_sel_v[k] = wv;
                s_sel_i[k] = wi;
                s_win_i = wi;
            }
        }
        __syncthreads();

        if (e == s_win_i) {
            prob = -2.0f;
        }
    }

    // Step 3: Renormalize top-8 weights and write coalesced outputs from lanes 0..7.
    if (e < 32) {
        const float my_v = (e < 8) ? s_sel_v[e] : 0.0f;
        float norm_sum = my_v;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
        }
        if (e < 8) {
            const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
            top_idx[(size_t)b * 8 + e] = s_sel_i[e];
            top_weights[(size_t)b * 8 + e] = my_v * inv;
        }
    };
}

// Single-launch fused Hyper-Connections Grouped Gemma RMSNorm ([B, 4, 2048] with per-stream
// hc_norm_w[s * 2048 + i] and 1.0f + w) + hc.down ([256, 8192] NVFP4):
//   - Replaces grouped_gemma_rmsnorm_8192 + cuMemsetD8Async + hc.down split-K with ONE kernel!
//   - Supports batched B = 1..=4 via `tok = blockIdx.y` (100% backwards-compatible at grid.y == 1).
//   - Stages normalized activations in 16 KiB __half SMEM (6 blocks/SM on Blackwell), ZERO
//     global reads of hc_normed during hc.down, ZERO atomics!
//   - Block (0, tok) also writes exact FP32 hc_normed_out[tok*8192..] (for fused_hc_up_mix & hc_inject).
//   - Writes raw hc_low_out[tok*256..] (fused_hc_up_mix applies silu(v * 0.25f) itself!).
// Grid: (256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_norm_down_nvfp4_b1(
    const float* __restrict__ hc_streams,       // [B, 4, 2048] f32
    const __nv_bfloat16* __restrict__ hc_norm_w,// [4, 2048] bf16 (per-stream Gemma weights)
    const uint8_t* __restrict__ down_u8,        // [256, 4096] packed NVFP4
    const uint8_t* __restrict__ down_sc,        // [256, 512] FP8 E4M3 block-16 scales
    float down_ts,
    float* __restrict__ hc_normed_out,          // [B, 4, 2048] f32 (written by blockIdx.x == 0)
    float* __restrict__ hc_low_out,             // [B, 256] f32
    float eps
) {
    const int row = blockIdx.x; // 0..255
    if (row >= 256) return;
    const int tok = blockIdx.y; // 0..B-1
    hc_streams += (size_t)tok * 8192;
    if (hc_normed_out != nullptr) {
        hc_normed_out += (size_t)tok * 8192;
    }
    hc_low_out += (size_t)tok * 256;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ __align__(16) __half s_normed_h[8192]; // 16 KiB
    __shared__ float s_red[4][8];
    __shared__ float s_inv[4];

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    // Phase 1a: Per-stream RMS inverse over [4, 2048] (8 contiguous floats per thread per stream).
    float sq[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float* xs = hc_streams + s * 2048 + (tid << 3);
        const float4 v0 = *reinterpret_cast<const float4*>(xs);
        const float4 v1 = *reinterpret_cast<const float4*>(xs + 4);
        float lsq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        lsq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, lsq))));
        sq[s] = warp_reduce_sum(lsq);
    }
    if (lane == 0) {
        s_red[0][warp_id] = sq[0];
        s_red[1][warp_id] = sq[1];
        s_red[2][warp_id] = sq[2];
        s_red[3][warp_id] = sq[3];
    }
    __syncthreads();

    if (tid < 32) {
        const int s = tid >> 3; // 0..3
        const int w = tid & 7;  // 0..7
        float tot = s_red[s][w];
        tot += __shfl_down_sync(0xffffffffu, tot, 4);
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (w == 0) s_inv[s] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    // Phase 1b: Apply per-stream Gemma (1.0f + hc_norm_w[s*2048 + i]), stage FP16 in SMEM,
    // and emit exact FP32 hc_normed_out from block 0.
    const bool write_normed = (row == 0 && hc_normed_out != nullptr);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int off = s * 2048 + (tid << 3);
        const float inv = s_inv[s];
        const float4 v0 = *reinterpret_cast<const float4*>(hc_streams + off);
        const float4 v1 = *reinterpret_cast<const float4*>(hc_streams + off + 4);
        const uint4 wr = *reinterpret_cast<const uint4*>(hc_norm_w + off);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
        const float2 g0 = __bfloat1622float2(w2[0]);
        const float2 g1 = __bfloat1622float2(w2[1]);
        const float2 g2 = __bfloat1622float2(w2[2]);
        const float2 g3 = __bfloat1622float2(w2[3]);

        float4 n0, n1;
        n0.x = v0.x * inv * (1.0f + g0.x);
        n0.y = v0.y * inv * (1.0f + g0.y);
        n0.z = v0.z * inv * (1.0f + g1.x);
        n0.w = v0.w * inv * (1.0f + g1.y);
        n1.x = v1.x * inv * (1.0f + g2.x);
        n1.y = v1.y * inv * (1.0f + g2.y);
        n1.z = v1.z * inv * (1.0f + g3.x);
        n1.w = v1.w * inv * (1.0f + g3.y);

        if (write_normed) {
            *reinterpret_cast<float4*>(hc_normed_out + off) = n0;
            *reinterpret_cast<float4*>(hc_normed_out + off + 4) = n1;
        }

        __half2 h[4];
        h[0] = __floats2half2_rn(n0.x, n0.y);
        h[1] = __floats2half2_rn(n0.z, n0.w);
        h[2] = __floats2half2_rn(n1.x, n1.y);
        h[3] = __floats2half2_rn(n1.z, n1.w);
        *reinterpret_cast<uint4*>(s_normed_h + off) = *reinterpret_cast<const uint4*>(h);
    }
    __syncthreads();

    // Phase 2: 256 threads x 32 weights = 8192 K in ONE single loop-free pass against SMEM!
    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(down_u8 + (size_t)row * 4096) + tid);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(down_sc + (size_t)row * 512) + tid
    ));
    const __half* xh = s_normed_h + (tid << 5);

    const float g0 = dot16_fp4_fp16x_h2_sm120(bytes, xh);
    const float g1 = dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16);
    const float acc = fmaf(g0, sc.x, g1 * sc.y);

    const float ws = warp_reduce_sum(acc);
    if (lane == 0) s_red[0][warp_id] = ws;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_red[0][tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) hc_low_out[row] = tot * down_ts;
    };
}

// Single-launch batched Hyper-Connections hc.up ([8192, 256] NVFP4) + mix_reduce ([B, 4, 2048] -> [B, 2048]):
//   - Matches `fused_hc_up_mix_nvfp4` bit-for-bit across B = 1..=4 via `b = blockIdx.y`.
//   - ZERO shared-memory LUT: uses 1-instruction Blackwell `decode_fp4x2_to_h2_sm120` +
//     streaming `ld_cs_u4` / `ld_cs_u16_sm120` + Blackwell PDL (`griddepcontrol`).
// Grid: (256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_up_mix_nvfp4_batched_sm120(
    const uint8_t* __restrict__ W_up_u8,
    const uint8_t* __restrict__ W_up_scale,
    float tensor_scale,
    const float* __restrict__ x_low,
    const float* __restrict__ normed,
    float* __restrict__ out,
    int B
) {
    const int b = blockIdx.y;
    if (b >= B || blockIdx.x >= 256) return;

    __shared__ float s_low[8][36]; // Padded by 4 floats per 32-elem chunk for zero SMEM bank conflicts.

    pdl_wait_primary();

    s_low[threadIdx.x >> 5][threadIdx.x & 31] = silu_f(x_low[(size_t)b * 256 + threadIdx.x] * 0.25f);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int s = lane >> 3;      // 0..3 (stream index)
    const int qlane = lane & 7;   // 0..7 (8 * 32 = 256 K)
    const int col = blockIdx.x * 8 + warp_id;
    const int row = s * 2048 + col;

    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(W_up_u8 + (size_t)row * 128) + qlane);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(W_up_scale + (size_t)row * 16) + qlane
    ));

    const float* xl = s_low[qlane];
    float g0;
    {
        const float4 x0 = *reinterpret_cast<const float4*>(xl);
        const float4 x1 = *reinterpret_cast<const float4*>(xl + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xl + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xl + 12);
        const float2 w0 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[0]));
        const float2 w1 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[1]));
        const float2 w2 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[2]));
        const float2 w3 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[3]));
        const float2 w4 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[4]));
        const float2 w5 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[5]));
        const float2 w6 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[6]));
        const float2 w7 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[7]));
        g0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
        g0 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, g0))));
        g0 = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, g0))));
        g0 = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, g0))));
    }
    float g1;
    {
        const float4 x4 = *reinterpret_cast<const float4*>(xl + 16);
        const float4 x5 = *reinterpret_cast<const float4*>(xl + 20);
        const float4 x6 = *reinterpret_cast<const float4*>(xl + 24);
        const float4 x7 = *reinterpret_cast<const float4*>(xl + 28);
        const float2 w8  = __half22float2(decode_fp4x2_to_h2_sm120(bytes[8]));
        const float2 w9  = __half22float2(decode_fp4x2_to_h2_sm120(bytes[9]));
        const float2 w10 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[10]));
        const float2 w11 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[11]));
        const float2 w12 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[12]));
        const float2 w13 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[13]));
        const float2 w14 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[14]));
        const float2 w15 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[15]));
        g1 = fmaf(w8.x, x4.x, fmaf(w8.y, x4.y, fmaf(w9.x, x4.z, w9.y * x4.w)));
        g1 = fmaf(w10.x, x5.x, fmaf(w10.y, x5.y, fmaf(w11.x, x5.z, fmaf(w11.y, x5.w, g1))));
        g1 = fmaf(w12.x, x6.x, fmaf(w12.y, x6.y, fmaf(w13.x, x6.z, fmaf(w13.y, x6.w, g1))));
        g1 = fmaf(w14.x, x7.x, fmaf(w14.y, x7.y, fmaf(w15.x, x7.z, fmaf(w15.y, x7.w, g1))));
    }

    float acc = fmaf(g0, sc.x, g1 * sc.y);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);

    float contrib = (qlane == 0) ? (sigmoid_f(acc * tensor_scale) * normed[(size_t)b * 8192 + row]) : 0.0f;
    contrib += __shfl_down_sync(0xffffffffu, contrib, 16);
    contrib += __shfl_down_sync(0xffffffffu, contrib, 8);
    if (lane == 0) {
        out[(size_t)b * 2048 + col] = contrib * 0.25f;
    }
    pdl_launch_dependents();
}

// Dual-output batched Hyper-Connections hc.up + mix_reduce writing both F32 `out` and optional
// FP16 `out_fp16` (eliminates 80 standalone `f32_to_fp16_vec` launches/token across 40 layers!).
// Grid: (256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_up_mix_nvfp4_batched_fp16_sm120(
    const uint8_t* __restrict__ W_up_u8,
    const uint8_t* __restrict__ W_up_scale,
    float tensor_scale,
    const float* __restrict__ x_low,
    const float* __restrict__ normed,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    int B
) {
    const int b = blockIdx.y;
    if (b >= B || blockIdx.x >= 256) return;

    __shared__ float s_low[8][36]; // Padded by 4 floats per 32-elem chunk for zero SMEM bank conflicts.

    pdl_wait_primary();

    s_low[threadIdx.x >> 5][threadIdx.x & 31] = silu_f(x_low[(size_t)b * 256 + threadIdx.x] * 0.25f);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int s = lane >> 3;      // 0..3 (stream index)
    const int qlane = lane & 7;   // 0..7 (8 * 32 = 256 K)
    const int col = blockIdx.x * 8 + warp_id;
    const int row = s * 2048 + col;

    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(W_up_u8 + (size_t)row * 128) + qlane);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(W_up_scale + (size_t)row * 16) + qlane
    ));

    const float* xl = s_low[qlane];
    float g0;
    {
        const float4 x0 = *reinterpret_cast<const float4*>(xl);
        const float4 x1 = *reinterpret_cast<const float4*>(xl + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xl + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xl + 12);
        const float2 w0 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[0]));
        const float2 w1 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[1]));
        const float2 w2 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[2]));
        const float2 w3 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[3]));
        const float2 w4 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[4]));
        const float2 w5 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[5]));
        const float2 w6 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[6]));
        const float2 w7 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[7]));
        g0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
        g0 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, g0))));
        g0 = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, g0))));
        g0 = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, g0))));
    }
    float g1;
    {
        const float4 x4 = *reinterpret_cast<const float4*>(xl + 16);
        const float4 x5 = *reinterpret_cast<const float4*>(xl + 20);
        const float4 x6 = *reinterpret_cast<const float4*>(xl + 24);
        const float4 x7 = *reinterpret_cast<const float4*>(xl + 28);
        const float2 w8  = __half22float2(decode_fp4x2_to_h2_sm120(bytes[8]));
        const float2 w9  = __half22float2(decode_fp4x2_to_h2_sm120(bytes[9]));
        const float2 w10 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[10]));
        const float2 w11 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[11]));
        const float2 w12 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[12]));
        const float2 w13 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[13]));
        const float2 w14 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[14]));
        const float2 w15 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[15]));
        g1 = fmaf(w8.x, x4.x, fmaf(w8.y, x4.y, fmaf(w9.x, x4.z, w9.y * x4.w)));
        g1 = fmaf(w10.x, x5.x, fmaf(w10.y, x5.y, fmaf(w11.x, x5.z, fmaf(w11.y, x5.w, g1))));
        g1 = fmaf(w12.x, x6.x, fmaf(w12.y, x6.y, fmaf(w13.x, x6.z, fmaf(w13.y, x6.w, g1))));
        g1 = fmaf(w14.x, x7.x, fmaf(w14.y, x7.y, fmaf(w15.x, x7.z, fmaf(w15.y, x7.w, g1))));
    }

    float acc = fmaf(g0, sc.x, g1 * sc.y);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);

    float contrib = (qlane == 0) ? (sigmoid_f(acc * tensor_scale) * normed[(size_t)b * 8192 + row]) : 0.0f;
    contrib += __shfl_down_sync(0xffffffffu, contrib, 16);
    contrib += __shfl_down_sync(0xffffffffu, contrib, 8);
    if (lane == 0) {
        const float val = contrib * 0.25f;
        const size_t idx = (size_t)b * 2048 + col;
        out[idx] = val;
        if (out_fp16 != nullptr) {
            out_fp16[idx] = __float2half_rn(val);
        }
    }
    pdl_launch_dependents();
}

// Single-launch fused Hyper-Connections hc.inject (BF16 [4, 8192]) + hc_combine ([B, 4, 2048]):
//   - Replaces hc_inject_splitk32_bf16 + fused_hc_combine_from_splitk32_4x2048 (ZERO partials buf!)
//   - Supports batched B = 1..=4 via `tok = blockIdx.y` (100% backwards-compatible at grid.y == 1).
//   - Exact formula: scale[s] = 2.0f * sigmoid_f(dot * 0.25f)
//                    hc_streams[tok, s, col] = fmaf(block_out[tok, col], scale[s], hc_streams[tok, s, col])
// Grid: (4, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_inject_combine_bf16_b1(
    const __nv_bfloat16* __restrict__ inject_w, // [4, 8192] bf16
    const float* __restrict__ hc_normed,        // [B, 8192] f32
    const float* __restrict__ block_out,        // [B, 2048] f32
    float* __restrict__ hc_streams              // [B, 4, 2048] f32 (updated in-place)
) {
    const int s = blockIdx.x; // 0..3
    if (s >= 4) return;
    const int tok = blockIdx.y; // 0..B-1
    hc_normed += (size_t)tok * 8192;
    block_out += (size_t)tok * 2048;
    hc_streams += (size_t)tok * 8192;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ float s_red[8];

    pdl_wait_primary();

    const uint4* w_row = reinterpret_cast<const uint4*>(inject_w + (size_t)s * 8192);
    float acc = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int vec_idx = tid + pass * 256; // 0..1023 (1024 * 8 = 8192)
        const uint4 raw = ld_cs_u4(w_row + vec_idx);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);

        const float* xb = hc_normed + (vec_idx << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);

        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc))));
        acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
    }

    const float ws = warp_reduce_sum(acc);
    if (lane == 0) s_red[warp_id] = ws;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_red[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_red[0] = 2.0f * sigmoid_f(tot * 0.25f);
    }
    __syncthreads();

    const float scale = s_red[0];
    float* stream_out = hc_streams + (size_t)s * 2048;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int v4 = tid + pass * 256; // 0..511 (512 * 4 = 2048)
        const int col = v4 << 2;
        const float4 bo = *reinterpret_cast<const float4*>(block_out + col);
        float4 res = *reinterpret_cast<const float4*>(stream_out + col);
        res.x = fmaf(bo.x, scale, res.x);
        res.y = fmaf(bo.y, scale, res.y);
        res.z = fmaf(bo.z, scale, res.z);
        res.w = fmaf(bo.w, scale, res.w);
        *reinterpret_cast<float4*>(stream_out + col) = res;
    }

    pdl_launch_dependents();
}

// Single-launch fused Hyper-Connections hc.inject (FP8 [4, 8192]) + hc_combine ([B, 4, 2048]):
//   - Supports batched B = 1..=4 via `tok = blockIdx.y` (100% backwards-compatible at grid.y == 1).
//   - Exact formula: scale[s] = 2.0f * sigmoid_f((dot * row_scale[s]) * 0.25f)
// Grid: (4, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_inject_combine_fp8_b1(
    const uint8_t* __restrict__ inject_w_fp8, // [4, 8192] fp8 e4m3
    const float* __restrict__ row_scale,      // [4] f32
    const float* __restrict__ hc_normed,      // [B, 8192] f32
    const float* __restrict__ block_out,      // [B, 2048] f32
    float* __restrict__ hc_streams            // [B, 4, 2048] f32 (updated in-place)
) {
    const int s = blockIdx.x; // 0..3
    if (s >= 4) return;
    const int tok = blockIdx.y; // 0..B-1
    hc_normed += (size_t)tok * 8192;
    block_out += (size_t)tok * 2048;
    hc_streams += (size_t)tok * 8192;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ float s_red[8];

    pdl_wait_primary();

    const uint4* w_row = reinterpret_cast<const uint4*>(inject_w_fp8 + (size_t)s * 8192);
    float acc = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int vec_idx = tid + pass * 256; // 0..511 (512 * 16 = 8192)
        const uint4 raw = ld_cs_u4(w_row + vec_idx);
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
        const float* xb = hc_normed + (vec_idx << 4);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);

        const float2 w0 = fp8x2_to_f2(pairs[0]);
        const float2 w1 = fp8x2_to_f2(pairs[1]);
        const float2 w2 = fp8x2_to_f2(pairs[2]);
        const float2 w3 = fp8x2_to_f2(pairs[3]);
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc))));
        acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));

        const float2 w4 = fp8x2_to_f2(pairs[4]);
        const float2 w5 = fp8x2_to_f2(pairs[5]);
        const float2 w6 = fp8x2_to_f2(pairs[6]);
        const float2 w7 = fp8x2_to_f2(pairs[7]);
        acc = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, acc))));
        acc = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, acc))));
    }

    const float ws = warp_reduce_sum(acc);
    if (lane == 0) s_red[warp_id] = ws;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_red[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_red[0] = 2.0f * sigmoid_f((tot * row_scale[s]) * 0.25f);
    }
    __syncthreads();

    const float scale = s_red[0];
    float* stream_out = hc_streams + (size_t)s * 2048;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int v4 = tid + pass * 256;
        const int col = v4 << 2;
        const float4 bo = *reinterpret_cast<const float4*>(block_out + col);
        float4 res = *reinterpret_cast<const float4*>(stream_out + col);
        res.x = fmaf(bo.x, scale, res.x);
        res.y = fmaf(bo.y, scale, res.y);
        res.z = fmaf(bo.z, scale, res.z);
        res.w = fmaf(bo.w, scale, res.w);
        *reinterpret_cast<float4*>(stream_out + col) = res;
    }

    pdl_launch_dependents();
}

// Single-launch fused shared expert down_proj ([2048, 512] NVFP4) * sigmoid(dot(gate_w [2048] BF16, x_in [B, 2048] F32)):
//   - Eliminates 40 tiny 1-row shared_gate_w launches per token!
//   - Supports batched B = 1..=4 via `tok = blockIdx.y` (100% backwards-compatible at grid.y == 1).
//   - Stages F32 mid_in[512] in 2 KiB SMEM (100% immune to SwiGLU > 65504 FP16 overflow!)
//   - 8 half-warps = 8 rows/block -> 256 * B blocks saturating all SMs, 1 ld_cs_u4/lane (ZERO loop!).
//   - Follow with moe_nvfp4_down_reduce_b1_sm120(..., shared_out, /*shared_gate=*/nullptr, out) at grid=(512, B, 1).
// Grid: (256, B, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_shared_down_gated_nvfp4_b1(
    const uint8_t* __restrict__ down_u8,       // [2048, 256] packed NVFP4
    const uint8_t* __restrict__ down_sc,       // [2048, 32] FP8 E4M3 scales
    float down_ts,
    const __nv_bfloat16* __restrict__ gate_w,  // [1, 2048] bf16
    const float* __restrict__ x_in,            // [B, 2048] f32
    const float* __restrict__ mid_in,          // [B, 512] f32 (SwiGLU output)
    float* __restrict__ shared_out             // [B, 2048] f32 (pre-gated)
) {
    const int tok = blockIdx.y; // 0..B-1
    x_in += (size_t)tok * 2048;
    mid_in += (size_t)tok * 512;
    shared_out += (size_t)tok * 2048;

    const int tid = threadIdx.x;    // 0..127
    const int warp_id = tid >> 5;   // 0..3
    const int lane = tid & 31;      // 0..31

    __shared__ float s_mid[512]; // 2 KiB F32 (zero FP16 overflow risk on SwiGLU spikes)
    __shared__ float s_red[4];
    __shared__ float s_eff_scale;

    pdl_wait_primary();

    // Load mid_in[512] into SMEM via coalesced float4.
    *reinterpret_cast<float4*>(s_mid + (tid << 2)) = *reinterpret_cast<const float4*>(mid_in + (tid << 2));

    // Cooperatively compute dot(gate_w[2048], x_in[2048]) across all 128 threads (16 elems/thread).
    const uint4* gw4 = reinterpret_cast<const uint4*>(gate_w);
    float gdot = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int vec_idx = tid + pass * 128; // 0..255 (256 * 8 = 2048)
        const uint4 raw = gw4[vec_idx];
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);

        const float* xb = x_in + (vec_idx << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);

        gdot = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, gdot))));
        gdot = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, gdot))));
    }

    const float wg = warp_reduce_sum(gdot);
    if (lane == 0) s_red[warp_id] = wg;
    __syncthreads();

    if (tid == 0) {
        const float tot_g = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_eff_scale = sigmoid_f(tot_g) * down_ts;
    }
    __syncthreads();

    // 8 half-warps = 8 rows/block, 16 lanes * 32 weights = 512 K in ONE pass!
    const int half_id = tid >> 4; // 0..7
    const int hlane = tid & 15;   // 0..15
    const int row = blockIdx.x * 8 + half_id;
    if (row >= 2048) return;

    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(down_u8 + (size_t)row * 256) + hlane);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(down_sc + (size_t)row * 32) + hlane
    ));
    const float* mh = s_mid + (hlane << 5);

    float g0;
    {
        const float4 m0 = *reinterpret_cast<const float4*>(mh);
        const float4 m1 = *reinterpret_cast<const float4*>(mh + 4);
        const float2 w0 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[0]));
        const float2 w1 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[1]));
        const float2 w2 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[2]));
        const float2 w3 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[3]));
        g0 = fmaf(w0.x, m0.x, fmaf(w0.y, m0.y, fmaf(w1.x, m0.z, w1.y * m0.w)));
        g0 = fmaf(w2.x, m1.x, fmaf(w2.y, m1.y, fmaf(w3.x, m1.z, fmaf(w3.y, m1.w, g0))));

        const float4 m2 = *reinterpret_cast<const float4*>(mh + 8);
        const float4 m3 = *reinterpret_cast<const float4*>(mh + 12);
        const float2 w4 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[4]));
        const float2 w5 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[5]));
        const float2 w6 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[6]));
        const float2 w7 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[7]));
        g0 = fmaf(w4.x, m2.x, fmaf(w4.y, m2.y, fmaf(w5.x, m2.z, fmaf(w5.y, m2.w, g0))));
        g0 = fmaf(w6.x, m3.x, fmaf(w6.y, m3.y, fmaf(w7.x, m3.z, fmaf(w7.y, m3.w, g0))));
    }
    float g1;
    {
        const float4 m4 = *reinterpret_cast<const float4*>(mh + 16);
        const float4 m5 = *reinterpret_cast<const float4*>(mh + 20);
        const float2 w8  = __half22float2(decode_fp4x2_to_h2_sm120(bytes[8]));
        const float2 w9  = __half22float2(decode_fp4x2_to_h2_sm120(bytes[9]));
        const float2 w10 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[10]));
        const float2 w11 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[11]));
        g1 = fmaf(w8.x, m4.x, fmaf(w8.y, m4.y, fmaf(w9.x, m4.z, w9.y * m4.w)));
        g1 = fmaf(w10.x, m5.x, fmaf(w10.y, m5.y, fmaf(w11.x, m5.z, fmaf(w11.y, m5.w, g1))));

        const float4 m6 = *reinterpret_cast<const float4*>(mh + 24);
        const float4 m7 = *reinterpret_cast<const float4*>(mh + 28);
        const float2 w12 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[12]));
        const float2 w13 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[13]));
        const float2 w14 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[14]));
        const float2 w15 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[15]));
        g1 = fmaf(w12.x, m6.x, fmaf(w12.y, m6.y, fmaf(w13.x, m6.z, fmaf(w13.y, m6.w, g1))));
        g1 = fmaf(w14.x, m7.x, fmaf(w14.y, m7.y, fmaf(w15.x, m7.z, fmaf(w15.y, m7.w, g1))));
    }

    float acc = fmaf(g0, sc.x, g1 * sc.y);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);

    if (hlane == 0) {
        shared_out[row] = acc * s_eff_scale;
    }
    pdl_launch_dependents();
}

// Blackwell sm_120a FP16-activation fused shared expert gate+up+SwiGLU for B = 1..=4:
//   - 4 warps = 4 rows/block -> Grid ((N + 3) / 4, B, 1) [= (128, B, 1) for N=512, K=2048].
//   - Zero SMEM LUT, zero __syncthreads(), uses dot16_fp4_fp16x_h2_sm120 + streaming loads + PDL.
// Grid: ((N + 3) / 4, B, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_shared_gate_up_swiglu_nvfp4_fp16x_sm120(
    const uint8_t* __restrict__ W_gate_u8,
    const uint8_t* __restrict__ W_gate_scale,
    float gate_tensor_scale,
    const uint8_t* __restrict__ W_up_u8,
    const uint8_t* __restrict__ W_up_scale,
    float up_tensor_scale,
    const __half* __restrict__ X_fp16, // [B, K]
    float* __restrict__ out,           // [B, N]
    int N,
    int K
) {
    const int tok = blockIdx.y; // 0..B-1
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 5;
    const int scales_per_row = K >> 4;
    const uint4* wg_row = reinterpret_cast<const uint4*>(W_gate_u8 + (size_t)row * (K >> 1));
    const uint16_t* gs_row = reinterpret_cast<const uint16_t*>(W_gate_scale + (size_t)row * scales_per_row);
    const uint4* wu_row = reinterpret_cast<const uint4*>(W_up_u8 + (size_t)row * (K >> 1));
    const uint16_t* us_row = reinterpret_cast<const uint16_t*>(W_up_scale + (size_t)row * scales_per_row);
    const __half* x_tok = X_fp16 + (size_t)tok * K;

    pdl_wait_primary();

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        const uint4 rg = ld_cs_u4(wg_row + i);
        const uint4 ru = ld_cs_u4(wu_row + i);
        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&rg);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ru);
        const float2 gs = fp8x2_to_f2(ld_cs_u16_sm120(gs_row + i));
        const float2 us = fp8x2_to_f2(ld_cs_u16_sm120(us_row + i));
        const __half* xh = x_tok + (i << 5);

        const float g0 = dot16_fp4_fp16x_h2_sm120(gb, xh);
        const float g1 = dot16_fp4_fp16x_h2_sm120(gb + 8, xh + 16);
        g_acc = fmaf(g0, gs.x, fmaf(g1, gs.y, g_acc));

        const float u0 = dot16_fp4_fp16x_h2_sm120(ub, xh);
        const float u1 = dot16_fp4_fp16x_h2_sm120(ub + 8, xh + 16);
        u_acc = fmaf(u0, us.x, fmaf(u1, us.y, u_acc));
    }

    const float g_sum = warp_reduce_sum(g_acc) * gate_tensor_scale;
    const float u_sum = warp_reduce_sum(u_acc) * up_tensor_scale;
    if (lane == 0) {
        out[(size_t)tok * N + row] = silu_f(g_sum) * u_sum;
    }
    pdl_launch_dependents();
}

// ============================================================================
// 24. V6 ULTRA-DECODE MEGA-FUSIONS (B = 1..=4, sm_120a)
//     - 2-Launch MoE Prelude:
//         1) fused_router_and_shared_gate_up_sm120 (router_gate BF16 + shared gate/up SwiGLU NVFP4)
//         2) fused_top8_and_shared_down_sm120 (warp+block Top-8 + shared down*sigmoid(gate) NVFP4)
//     - Race-Free Out-of-Place HC Inject+Combine+Norm+Down:
//         3) fused_hc_inject_and_norm_down_bf16_sm120
//         4) fused_hc_inject_and_norm_down_fp8_sm120
// ============================================================================

// V6 Mega-Fusion 1A: Combines MoE `router_gate` ([256, K] BF16 on F32 x_f32 -> router_logits)
// AND shared expert `gate + up + SwiGLU` ([N_sh, K] NVFP4 on FP16 x_fp16 -> sh_mid) into ONE launch!
//   - Blocks [0..256): 1 row/block of BF16 router_gate (ZERO loop at K == 2048: 256 * 8 = 2048!).
//   - Blocks [256..256 + (N_sh + 7) / 8): 8 warps = 8 rows/block of NVFP4 shared gate+up+SwiGLU
//     using Blackwell `dot16_fp4_fp16x_h2_sm120` with dual upfront streaming loads at K == 2048!
// Grid: (256 + (N_sh + 7) / 8, B, 1) [= (320, B, 1) for N_sh=512], Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_router_and_shared_gate_up_sm120(
    const __nv_bfloat16* __restrict__ W_router_bf16, // [256, K] bf16
    const uint8_t* __restrict__ W_sh_gate_u8,        // [N_sh, K/2] packed NVFP4
    const uint8_t* __restrict__ W_sh_gate_sc,        // [N_sh, K/16] FP8 E4M3 scales
    float sh_gate_ts,
    const uint8_t* __restrict__ W_sh_up_u8,          // [N_sh, K/2] packed NVFP4
    const uint8_t* __restrict__ W_sh_up_sc,          // [N_sh, K/16] FP8 E4M3 scales
    float sh_up_ts,
    const float* __restrict__ x_f32,                 // [B, K] f32
    const __half* __restrict__ x_fp16,               // [B, K] f16
    float* __restrict__ router_logits,               // [B, 256] f32
    float* __restrict__ sh_mid,                      // [B, N_sh] f32
    int N_sh,
    int K
) {
    const int tok = blockIdx.y; // 0..B-1
    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ float s_red[8];

    pdl_wait_primary();

    if (blockIdx.x < 256) {
        const int row = blockIdx.x;
        const float* x_tok = x_f32 + (size_t)tok * K;
        const uint4* w_row = reinterpret_cast<const uint4*>(W_router_bf16 + (size_t)row * K);

        float acc = 0.0f;
        if (K == 2048) {
            const uint4 raw = ld_cs_u4(w_row + tid);
            const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 w0 = __bfloat1622float2(bf2[0]);
            const float2 w1 = __bfloat1622float2(bf2[1]);
            const float2 w2 = __bfloat1622float2(bf2[2]);
            const float2 w3 = __bfloat1622float2(bf2[3]);

            const float* xb = x_tok + (tid << 3);
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);

            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
            acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
        } else {
            const int k_vec = K >> 3;
            for (int i = tid; i < k_vec; i += 256) {
                const uint4 raw = ld_cs_u4(w_row + i);
                const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 w0 = __bfloat1622float2(bf2[0]);
                const float2 w1 = __bfloat1622float2(bf2[1]);
                const float2 w2 = __bfloat1622float2(bf2[2]);
                const float2 w3 = __bfloat1622float2(bf2[3]);

                const float* xb = x_tok + (i << 3);
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);

                acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc))));
                acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
            }
        }

        const float ws = warp_reduce_sum(acc);
        if (lane == 0) s_red[warp_id] = ws;
        __syncthreads();

        if (tid < 32) {
            float tot = (tid < 8) ? s_red[tid] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (tid == 0) {
                router_logits[(size_t)tok * 256 + row] = tot;
            }
        }
    } else {
        const int sub = blockIdx.x - 256;
        const int row = sub * 8 + warp_id;
        if (row < N_sh) {
            const int scales_per_row = K >> 4;
            const uint4* wg_row = reinterpret_cast<const uint4*>(W_sh_gate_u8 + (size_t)row * (K >> 1));
            const uint16_t* gs_row = reinterpret_cast<const uint16_t*>(W_sh_gate_sc + (size_t)row * scales_per_row);
            const uint4* wu_row = reinterpret_cast<const uint4*>(W_sh_up_u8 + (size_t)row * (K >> 1));
            const uint16_t* us_row = reinterpret_cast<const uint16_t*>(W_sh_up_sc + (size_t)row * scales_per_row);
            const __half* x_tok = x_fp16 + (size_t)tok * K;

            float g_acc = 0.0f;
            float u_acc = 0.0f;

            if (K == 2048) {
                const __half* xh0 = x_tok + (lane << 5);
                const __half* xh1 = x_tok + ((lane + 32) << 5);

                const uint4 rg0 = ld_cs_u4(wg_row + lane);
                const uint4 rg1 = ld_cs_u4(wg_row + lane + 32);
                const uint16_t gs0 = ld_cs_u16_sm120(gs_row + lane);
                const uint16_t gs1 = ld_cs_u16_sm120(gs_row + lane + 32);

                const uint8_t* gb0 = reinterpret_cast<const uint8_t*>(&rg0);
                const float2 gsc0 = fp8x2_to_f2(gs0);
                g_acc = fmaf(
                    dot16_fp4_fp16x_h2_sm120(gb0, xh0),
                    gsc0.x,
                    dot16_fp4_fp16x_h2_sm120(gb0 + 8, xh0 + 16) * gsc0.y
                );

                const uint8_t* gb1 = reinterpret_cast<const uint8_t*>(&rg1);
                const float2 gsc1 = fp8x2_to_f2(gs1);
                g_acc = fmaf(
                    dot16_fp4_fp16x_h2_sm120(gb1, xh1),
                    gsc1.x,
                    fmaf(dot16_fp4_fp16x_h2_sm120(gb1 + 8, xh1 + 16), gsc1.y, g_acc)
                );

                const uint4 ru0 = ld_cs_u4(wu_row + lane);
                const uint4 ru1 = ld_cs_u4(wu_row + lane + 32);
                const uint16_t us0 = ld_cs_u16_sm120(us_row + lane);
                const uint16_t us1 = ld_cs_u16_sm120(us_row + lane + 32);

                const uint8_t* ub0 = reinterpret_cast<const uint8_t*>(&ru0);
                const float2 usc0 = fp8x2_to_f2(us0);
                u_acc = fmaf(
                    dot16_fp4_fp16x_h2_sm120(ub0, xh0),
                    usc0.x,
                    dot16_fp4_fp16x_h2_sm120(ub0 + 8, xh0 + 16) * usc0.y
                );

                const uint8_t* ub1 = reinterpret_cast<const uint8_t*>(&ru1);
                const float2 usc1 = fp8x2_to_f2(us1);
                u_acc = fmaf(
                    dot16_fp4_fp16x_h2_sm120(ub1, xh1),
                    usc1.x,
                    fmaf(dot16_fp4_fp16x_h2_sm120(ub1 + 8, xh1 + 16), usc1.y, u_acc)
                );
            } else {
                const int k_vec = K >> 5;
                for (int i = lane; i < k_vec; i += 32) {
                    const uint4 rg = ld_cs_u4(wg_row + i);
                    const uint4 ru = ld_cs_u4(wu_row + i);
                    const uint8_t* gb = reinterpret_cast<const uint8_t*>(&rg);
                    const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ru);
                    const float2 gs = fp8x2_to_f2(ld_cs_u16_sm120(gs_row + i));
                    const float2 us = fp8x2_to_f2(ld_cs_u16_sm120(us_row + i));
                    const __half* xh = x_tok + (i << 5);

                    const float g0 = dot16_fp4_fp16x_h2_sm120(gb, xh);
                    const float g1 = dot16_fp4_fp16x_h2_sm120(gb + 8, xh + 16);
                    g_acc = fmaf(g0, gs.x, fmaf(g1, gs.y, g_acc));

                    const float u0 = dot16_fp4_fp16x_h2_sm120(ub, xh);
                    const float u1 = dot16_fp4_fp16x_h2_sm120(ub + 8, xh + 16);
                    u_acc = fmaf(u0, us.x, fmaf(u1, us.y, u_acc));
                }
            }

            const float g_sum = warp_reduce_sum(g_acc) * sh_gate_ts;
            const float u_sum = warp_reduce_sum(u_acc) * sh_up_ts;
            if (lane == 0) {
                sh_mid[(size_t)tok * N_sh + row] = silu_f(g_sum) * u_sum;
            }
        }
    }

    pdl_launch_dependents();
}

// V6 Mega-Fusion 1B: Combines parallel warp+block Top-8 MoE router (`blockIdx.x == 0`) AND
// shared expert `down_proj * sigmoid(dot(gate_w, x_in))` (`blockIdx.x in 1..128`, 16 rows/block)
// into ONE single 129-block wave launch!
//   - F32 `s_mid[512]` SMEM preserves 100% immunity to > 65504 SwiGLU spikes.
//   - 16 half-warps = 16 rows/block -> 128 * 16 = 2048 rows in ONE loop-free `ld_cs_u4` pass!
// Grid: (129, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_top8_and_shared_down_sm120(
    const float* __restrict__ router_logits,  // [B, 256] f32
    int32_t* __restrict__ topk_ids,           // [B, 8] i32
    float* __restrict__ topk_weights,         // [B, 8] f32
    const uint8_t* __restrict__ down_u8,      // [2048, 256] packed NVFP4
    const uint8_t* __restrict__ down_sc,      // [2048, 32] FP8 E4M3 scales
    float down_ts,
    const __nv_bfloat16* __restrict__ gate_w, // [2048] bf16
    const float* __restrict__ x_in,           // [B, 2048] f32
    const float* __restrict__ sh_mid,         // [B, 512] f32
    float* __restrict__ shared_out            // [B, 2048] f32
) {
    const int tok = blockIdx.y;   // 0..B-1
    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ float s_mid[512]; // 2 KiB F32 (zero FP16 overflow risk on SwiGLU spikes)
    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_inv_sum;
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];
    __shared__ int32_t s_win_i;
    __shared__ float s_eff_scale;

    pdl_wait_primary();

    if (blockIdx.x == 0) {
        // Exact parallel warp+block Top-8 router matching `moe_router_top8_256_fast` (dedicated s_max/s_inv_sum avoids WAR race).
        const float v = router_logits[(size_t)tok * 256 + tid];
        const float wmax = warp_reduce_max_sm120(v);
        if (lane == 0) s_red[warp_id] = wmax;
        __syncthreads();

        if (tid < 32) {
            float m = (tid < 8) ? s_red[tid] : -__int_as_float(0x7f800000);
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
            }
            if (tid == 0) s_max = m;
        }
        __syncthreads();

        const float p = __expf(v - s_max);
        const float wsum = warp_reduce_sum(p);
        if (lane == 0) s_red[warp_id] = wsum;
        __syncthreads();

        if (tid < 32) {
            float s = (tid < 8) ? s_red[tid] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }
            if (tid == 0) s_inv_sum = 1.0f / fmaxf(s, 1e-12f);
        }
        __syncthreads();

        float prob = p * s_inv_sum;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = prob;
            int32_t bi = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
            }
            __syncthreads();

            if (tid < 32) {
                float wv = (tid < 8) ? s_wv[tid] : -2.0f;
                int32_t wi = (tid < 8) ? s_wi[tid] : 0x7fffffff;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    argmax_update_sm120(wv, wi, ov, oi);
                }
                if (tid == 0) {
                    s_sel_v[k] = wv;
                    s_sel_i[k] = wi;
                    s_win_i = wi;
                }
            }
            __syncthreads();

            if (tid == s_win_i) {
                prob = -2.0f;
            }
        }

        if (tid < 32) {
            const float my_v = (tid < 8) ? s_sel_v[tid] : 0.0f;
            float norm_sum = my_v;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
            }
            if (tid < 8) {
                const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
                topk_ids[(size_t)tok * 8 + tid] = s_sel_i[tid];
                topk_weights[(size_t)tok * 8 + tid] = my_v * inv;
            }
        }
    } else {
        const int sub = blockIdx.x - 1; // 0..127
        const float* x_tok = x_in + (size_t)tok * 2048;
        const float* mid_tok = sh_mid + (size_t)tok * 512;
        float* sh_out_tok = shared_out + (size_t)tok * 2048;

        // Load sh_mid[512] into F32 SMEM via coalesced float2 (256 * 2 = 512).
        *reinterpret_cast<float2*>(s_mid + (tid << 1)) =
            *reinterpret_cast<const float2*>(mid_tok + (tid << 1));

        // Cooperatively compute dot(gate_w[2048], x_tok[2048]) in ONE pass (256 * 8 = 2048).
        const uint4 raw_g = reinterpret_cast<const uint4*>(gate_w)[tid];
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
        const float2 gw0 = __bfloat1622float2(bf2[0]);
        const float2 gw1 = __bfloat1622float2(bf2[1]);
        const float2 gw2 = __bfloat1622float2(bf2[2]);
        const float2 gw3 = __bfloat1622float2(bf2[3]);

        const float* xb = x_tok + (tid << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);

        float gdot = fmaf(gw0.x, x0.x, fmaf(gw0.y, x0.y, fmaf(gw1.x, x0.z, gw1.y * x0.w)));
        gdot = fmaf(gw2.x, x1.x, fmaf(gw2.y, x1.y, fmaf(gw3.x, x1.z, fmaf(gw3.y, x1.w, gdot))));

        const float wg = warp_reduce_sum(gdot);
        if (lane == 0) s_red[warp_id] = wg;
        __syncthreads();

        if (tid < 32) {
            float tot_g = (tid < 8) ? s_red[tid] : 0.0f;
            tot_g = warp_reduce_sum(tot_g);
            if (tid == 0) {
                s_eff_scale = sigmoid_f(tot_g) * down_ts;
            }
        }
        __syncthreads();

        // 16 half-warps = 16 rows/block -> 128 * 16 = 2048 rows, 16 lanes * 32 weights = 512 K!
        const int half_id = tid >> 4; // 0..15
        const int hlane = tid & 15;   // 0..15
        const int row = sub * 16 + half_id;
        if (row < 2048) {
            const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(down_u8 + (size_t)row * 256) + hlane);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
                reinterpret_cast<const uint16_t*>(down_sc + (size_t)row * 32) + hlane
            ));
            const float* mh = s_mid + (hlane << 5);

            float g0;
            {
                const float4 m0 = *reinterpret_cast<const float4*>(mh);
                const float4 m1 = *reinterpret_cast<const float4*>(mh + 4);
                const float2 w0 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[0]));
                const float2 w1 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[1]));
                const float2 w2 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[2]));
                const float2 w3 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[3]));
                g0 = fmaf(w0.x, m0.x, fmaf(w0.y, m0.y, fmaf(w1.x, m0.z, w1.y * m0.w)));
                g0 = fmaf(w2.x, m1.x, fmaf(w2.y, m1.y, fmaf(w3.x, m1.z, fmaf(w3.y, m1.w, g0))));

                const float4 m2 = *reinterpret_cast<const float4*>(mh + 8);
                const float4 m3 = *reinterpret_cast<const float4*>(mh + 12);
                const float2 w4 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[4]));
                const float2 w5 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[5]));
                const float2 w6 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[6]));
                const float2 w7 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[7]));
                g0 = fmaf(w4.x, m2.x, fmaf(w4.y, m2.y, fmaf(w5.x, m2.z, fmaf(w5.y, m2.w, g0))));
                g0 = fmaf(w6.x, m3.x, fmaf(w6.y, m3.y, fmaf(w7.x, m3.z, fmaf(w7.y, m3.w, g0))));
            }
            float g1;
            {
                const float4 m4 = *reinterpret_cast<const float4*>(mh + 16);
                const float4 m5 = *reinterpret_cast<const float4*>(mh + 20);
                const float2 w8  = __half22float2(decode_fp4x2_to_h2_sm120(bytes[8]));
                const float2 w9  = __half22float2(decode_fp4x2_to_h2_sm120(bytes[9]));
                const float2 w10 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[10]));
                const float2 w11 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[11]));
                g1 = fmaf(w8.x, m4.x, fmaf(w8.y, m4.y, fmaf(w9.x, m4.z, w9.y * m4.w)));
                g1 = fmaf(w10.x, m5.x, fmaf(w10.y, m5.y, fmaf(w11.x, m5.z, fmaf(w11.y, m5.w, g1))));

                const float4 m6 = *reinterpret_cast<const float4*>(mh + 24);
                const float4 m7 = *reinterpret_cast<const float4*>(mh + 28);
                const float2 w12 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[12]));
                const float2 w13 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[13]));
                const float2 w14 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[14]));
                const float2 w15 = __half22float2(decode_fp4x2_to_h2_sm120(bytes[15]));
                g1 = fmaf(w12.x, m6.x, fmaf(w12.y, m6.y, fmaf(w13.x, m6.z, fmaf(w13.y, m6.w, g1))));
                g1 = fmaf(w14.x, m7.x, fmaf(w14.y, m7.y, fmaf(w15.x, m7.z, fmaf(w15.y, m7.w, g1))));
            }

            float acc = fmaf(g0, sc.x, g1 * sc.y);
            acc += __shfl_down_sync(0xffffffffu, acc, 8);
            acc += __shfl_down_sync(0xffffffffu, acc, 4);
            acc += __shfl_down_sync(0xffffffffu, acc, 2);
            acc += __shfl_down_sync(0xffffffffu, acc, 1);

            if (hlane == 0) {
                sh_out_tok[row] = acc * s_eff_scale;
            }
        }
    }

    pdl_launch_dependents();
}

// V6 Mega-Fusion 2A (BF16 inject): Race-free single-launch fusion of:
//   1) `prev_hc.inject` ([4, 8192] BF16) + `hc_combine` (`hc_streams_in + scale * block_out -> hc_streams_out`)
//   2) `next_hc.norm` (Grouped Gemma RMSNorm `[4, 2048]` -> `next_hc_normed` + 16 KiB FP16 SMEM)
//   3) `next_hc.down` (`[256, 8192]` NVFP4 via `dot16_fp4_fp16x_h2_sm120` -> `next_hc_low`)
// CRITICAL RACE-FREE INVARIANT: Caller MUST guarantee `hc_streams_in != hc_streams_out` and
// `prev_hc_normed != next_hc_normed` (all 256 blocks read only `*_in`/`prev_*`; only block 0
// writes `*_out`/`next_hc_normed`).
// Grid: (256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_inject_and_norm_down_bf16_sm120(
    const __nv_bfloat16* __restrict__ prev_inject_w, // [4, 8192] bf16
    const float* __restrict__ prev_hc_normed,        // [B, 8192] f32 (READ-ONLY)
    const float* __restrict__ block_out,             // [B, 2048] f32 (READ-ONLY)
    const float* __restrict__ hc_streams_in,         // [B, 4, 2048] f32 (READ-ONLY)
    float* __restrict__ hc_streams_out,              // [B, 4, 2048] f32 (WRITE-ONLY by block 0)
    const __nv_bfloat16* __restrict__ next_norm_w,   // [4, 2048] bf16
    const uint8_t* __restrict__ next_down_u8,        // [256, 4096] packed NVFP4
    const uint8_t* __restrict__ next_down_sc,        // [256, 512] FP8 E4M3 scales
    float next_down_ts,
    float* __restrict__ next_hc_normed,              // [B, 8192] f32 (WRITE-ONLY by block 0)
    float* __restrict__ next_hc_low,                 // [B, 256] f32
    float eps
) {
    const int row = blockIdx.x; // 0..255
    if (row >= 256) return;
    const int tok = blockIdx.y; // 0..B-1
    prev_hc_normed += (size_t)tok * 8192;
    block_out += (size_t)tok * 2048;
    hc_streams_in += (size_t)tok * 8192;
    if (hc_streams_out != nullptr) {
        hc_streams_out += (size_t)tok * 8192;
    }
    if (next_hc_normed != nullptr) {
        next_hc_normed += (size_t)tok * 8192;
    }
    next_hc_low += (size_t)tok * 256;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ __align__(16) __half s_normed_h[8192]; // 16 KiB
    __shared__ float s_red[4][8];
    __shared__ float s_inj_scale[4];
    __shared__ float s_inv[4];

    pdl_wait_primary();

    // Phase 1: Compute 4 BF16 inject scales in one pass over prev_hc_normed (L2-cacheable weights!).
    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int vec_idx = tid + pass * 256; // 0..1023 (1024 * 8 = 8192)
        const float* xb = prev_hc_normed + (vec_idx << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4* w_row = reinterpret_cast<const uint4*>(prev_inject_w + (size_t)s * 8192);
            const uint4 raw = w_row[vec_idx];
            const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 w0 = __bfloat1622float2(bf2[0]);
            const float2 w1 = __bfloat1622float2(bf2[1]);
            const float2 w2 = __bfloat1622float2(bf2[2]);
            const float2 w3 = __bfloat1622float2(bf2[3]);
            inj_acc[s] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, inj_acc[s]))));
            inj_acc[s] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, inj_acc[s]))));
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float ws = warp_reduce_sum(inj_acc[s]);
        if (lane == 0) s_red[s][warp_id] = ws;
    }
    __syncthreads();

    if (tid < 32) {
        const int s = tid >> 3; // 0..3
        const int w = tid & 7;  // 0..7
        float tot = s_red[s][w];
        tot += __shfl_down_sync(0xffffffffu, tot, 4);
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (w == 0) s_inj_scale[s] = 2.0f * sigmoid_f(tot * 0.25f);
    }
    __syncthreads();

    // Phase 2a: Out-of-place HC combine + per-stream RMS sum-of-squares.
    const float4 bo0 = *reinterpret_cast<const float4*>(block_out + (tid << 3));
    const float4 bo1 = *reinterpret_cast<const float4*>(block_out + (tid << 3) + 4);
    const bool write_streams = (row == 0 && hc_streams_out != nullptr);
    float sq[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int off = s * 2048 + (tid << 3);
        const float sc = s_inj_scale[s];
        float4 v0 = *reinterpret_cast<const float4*>(hc_streams_in + off);
        float4 v1 = *reinterpret_cast<const float4*>(hc_streams_in + off + 4);
        v0.x = fmaf(bo0.x, sc, v0.x);
        v0.y = fmaf(bo0.y, sc, v0.y);
        v0.z = fmaf(bo0.z, sc, v0.z);
        v0.w = fmaf(bo0.w, sc, v0.w);
        v1.x = fmaf(bo1.x, sc, v1.x);
        v1.y = fmaf(bo1.y, sc, v1.y);
        v1.z = fmaf(bo1.z, sc, v1.z);
        v1.w = fmaf(bo1.w, sc, v1.w);
        if (write_streams) {
            *reinterpret_cast<float4*>(hc_streams_out + off) = v0;
            *reinterpret_cast<float4*>(hc_streams_out + off + 4) = v1;
        }
        float lsq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        lsq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, lsq))));
        sq[s] = warp_reduce_sum(lsq);
    }
    if (lane == 0) {
        s_red[0][warp_id] = sq[0];
        s_red[1][warp_id] = sq[1];
        s_red[2][warp_id] = sq[2];
        s_red[3][warp_id] = sq[3];
    }
    __syncthreads();

    if (tid < 32) {
        const int s = tid >> 3;
        const int w = tid & 7;
        float tot = s_red[s][w];
        tot += __shfl_down_sync(0xffffffffu, tot, 4);
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (w == 0) s_inv[s] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    // Phase 2b: Apply per-stream Gemma (1.0f + next_norm_w), stage FP16 SMEM, emit next_hc_normed.
    const bool write_normed = (row == 0 && next_hc_normed != nullptr);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int off = s * 2048 + (tid << 3);
        const float sc = s_inj_scale[s];
        const float inv = s_inv[s];
        float4 v0 = *reinterpret_cast<const float4*>(hc_streams_in + off);
        float4 v1 = *reinterpret_cast<const float4*>(hc_streams_in + off + 4);
        v0.x = fmaf(bo0.x, sc, v0.x);
        v0.y = fmaf(bo0.y, sc, v0.y);
        v0.z = fmaf(bo0.z, sc, v0.z);
        v0.w = fmaf(bo0.w, sc, v0.w);
        v1.x = fmaf(bo1.x, sc, v1.x);
        v1.y = fmaf(bo1.y, sc, v1.y);
        v1.z = fmaf(bo1.z, sc, v1.z);
        v1.w = fmaf(bo1.w, sc, v1.w);

        const uint4 wr = *reinterpret_cast<const uint4*>(next_norm_w + off);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
        const float2 g0 = __bfloat1622float2(w2[0]);
        const float2 g1 = __bfloat1622float2(w2[1]);
        const float2 g2 = __bfloat1622float2(w2[2]);
        const float2 g3 = __bfloat1622float2(w2[3]);

        float4 n0, n1;
        n0.x = v0.x * inv * (1.0f + g0.x);
        n0.y = v0.y * inv * (1.0f + g0.y);
        n0.z = v0.z * inv * (1.0f + g1.x);
        n0.w = v0.w * inv * (1.0f + g1.y);
        n1.x = v1.x * inv * (1.0f + g2.x);
        n1.y = v1.y * inv * (1.0f + g2.y);
        n1.z = v1.z * inv * (1.0f + g3.x);
        n1.w = v1.w * inv * (1.0f + g3.y);

        if (write_normed) {
            *reinterpret_cast<float4*>(next_hc_normed + off) = n0;
            *reinterpret_cast<float4*>(next_hc_normed + off + 4) = n1;
        }

        __half2 h[4];
        h[0] = __floats2half2_rn(n0.x, n0.y);
        h[1] = __floats2half2_rn(n0.z, n0.w);
        h[2] = __floats2half2_rn(n1.x, n1.y);
        h[3] = __floats2half2_rn(n1.z, n1.w);
        *reinterpret_cast<uint4*>(s_normed_h + off) = *reinterpret_cast<const uint4*>(h);
    }
    __syncthreads();

    // Phase 3: Loop-free NVFP4 next_hc.down GEMV against 16 KiB FP16 SMEM!
    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(next_down_u8 + (size_t)row * 4096) + tid);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(next_down_sc + (size_t)row * 512) + tid
    ));
    const __half* xh = s_normed_h + (tid << 5);

    const float g0 = dot16_fp4_fp16x_h2_sm120(bytes, xh);
    const float g1 = dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16);
    const float acc = fmaf(g0, sc.x, g1 * sc.y);

    const float ws = warp_reduce_sum(acc);
    if (lane == 0) s_red[0][warp_id] = ws;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_red[0][tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) next_hc_low[row] = tot * next_down_ts;
    }
    pdl_launch_dependents();
}

// V6 Mega-Fusion 2B (FP8 inject): Race-free single-launch fusion of FP8 `prev_hc.inject` +
// `hc_combine` + `next_hc.norm` + NVFP4 `next_hc.down`.
// CRITICAL RACE-FREE INVARIANT: Caller MUST guarantee `hc_streams_in != hc_streams_out` and
// `prev_hc_normed != next_hc_normed`.
// Grid: (256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_inject_and_norm_down_fp8_sm120(
    const uint8_t* __restrict__ prev_inject_w_fp8,   // [4, 8192] fp8 e4m3
    const float* __restrict__ prev_inject_row_scale, // [4] f32
    const float* __restrict__ prev_hc_normed,        // [B, 8192] f32 (READ-ONLY)
    const float* __restrict__ block_out,             // [B, 2048] f32 (READ-ONLY)
    const float* __restrict__ hc_streams_in,         // [B, 4, 2048] f32 (READ-ONLY)
    float* __restrict__ hc_streams_out,              // [B, 4, 2048] f32 (WRITE-ONLY by block 0)
    const __nv_bfloat16* __restrict__ next_norm_w,   // [4, 2048] bf16
    const uint8_t* __restrict__ next_down_u8,        // [256, 4096] packed NVFP4
    const uint8_t* __restrict__ next_down_sc,        // [256, 512] FP8 E4M3 scales
    float next_down_ts,
    float* __restrict__ next_hc_normed,              // [B, 8192] f32 (WRITE-ONLY by block 0)
    float* __restrict__ next_hc_low,                 // [B, 256] f32
    float eps
) {
    const int row = blockIdx.x; // 0..255
    if (row >= 256) return;
    const int tok = blockIdx.y; // 0..B-1
    prev_hc_normed += (size_t)tok * 8192;
    block_out += (size_t)tok * 2048;
    hc_streams_in += (size_t)tok * 8192;
    if (hc_streams_out != nullptr) {
        hc_streams_out += (size_t)tok * 8192;
    }
    if (next_hc_normed != nullptr) {
        next_hc_normed += (size_t)tok * 8192;
    }
    next_hc_low += (size_t)tok * 256;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ __align__(16) __half s_normed_h[8192]; // 16 KiB
    __shared__ float s_red[4][8];
    __shared__ float s_inj_scale[4];
    __shared__ float s_inv[4];

    pdl_wait_primary();

    // Phase 1: Compute 4 FP8 inject scales in one pass over prev_hc_normed (L2-cacheable weights!).
    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // V13: rolled pass loop keeps one pass of x (16 regs) + 4 FP8 rows live -> 0 bytes spill at 64 regs.
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int vec_idx = tid + pass * 256; // 0..511 (512 * 16 = 8192)
        const float* xb = prev_hc_normed + (vec_idx << 4);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4* w_row = reinterpret_cast<const uint4*>(prev_inject_w_fp8 + (size_t)s * 8192);
            const uint4 raw = w_row[vec_idx];
            const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
            const float2 w0 = fp8x2_to_f2(pairs[0]);
            const float2 w1 = fp8x2_to_f2(pairs[1]);
            const float2 w2 = fp8x2_to_f2(pairs[2]);
            const float2 w3 = fp8x2_to_f2(pairs[3]);
            inj_acc[s] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, inj_acc[s]))));
            inj_acc[s] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, inj_acc[s]))));

            const float2 w4 = fp8x2_to_f2(pairs[4]);
            const float2 w5 = fp8x2_to_f2(pairs[5]);
            const float2 w6 = fp8x2_to_f2(pairs[6]);
            const float2 w7 = fp8x2_to_f2(pairs[7]);
            inj_acc[s] = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, inj_acc[s]))));
            inj_acc[s] = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, inj_acc[s]))));
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float ws = warp_reduce_sum(inj_acc[s]);
        if (lane == 0) s_red[s][warp_id] = ws;
    }
    __syncthreads();

    if (tid < 32) {
        const int s = tid >> 3;
        const int w = tid & 7;
        float tot = s_red[s][w];
        tot += __shfl_down_sync(0xffffffffu, tot, 4);
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (w == 0) s_inj_scale[s] = 2.0f * sigmoid_f((tot * prev_inject_row_scale[s]) * 0.25f);
    }
    __syncthreads();

    // Phase 2a: Out-of-place HC combine + per-stream RMS sum-of-squares.
    const float4 bo0 = *reinterpret_cast<const float4*>(block_out + (tid << 3));
    const float4 bo1 = *reinterpret_cast<const float4*>(block_out + (tid << 3) + 4);
    const bool write_streams = (row == 0 && hc_streams_out != nullptr);
    float sq[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int off = s * 2048 + (tid << 3);
        const float sc = s_inj_scale[s];
        float4 v0 = *reinterpret_cast<const float4*>(hc_streams_in + off);
        float4 v1 = *reinterpret_cast<const float4*>(hc_streams_in + off + 4);
        v0.x = fmaf(bo0.x, sc, v0.x);
        v0.y = fmaf(bo0.y, sc, v0.y);
        v0.z = fmaf(bo0.z, sc, v0.z);
        v0.w = fmaf(bo0.w, sc, v0.w);
        v1.x = fmaf(bo1.x, sc, v1.x);
        v1.y = fmaf(bo1.y, sc, v1.y);
        v1.z = fmaf(bo1.z, sc, v1.z);
        v1.w = fmaf(bo1.w, sc, v1.w);
        if (write_streams) {
            *reinterpret_cast<float4*>(hc_streams_out + off) = v0;
            *reinterpret_cast<float4*>(hc_streams_out + off + 4) = v1;
        }
        float lsq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        lsq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, lsq))));
        sq[s] = warp_reduce_sum(lsq);
    }
    if (lane == 0) {
        s_red[0][warp_id] = sq[0];
        s_red[1][warp_id] = sq[1];
        s_red[2][warp_id] = sq[2];
        s_red[3][warp_id] = sq[3];
    }
    __syncthreads();

    if (tid < 32) {
        const int s = tid >> 3;
        const int w = tid & 7;
        float tot = s_red[s][w];
        tot += __shfl_down_sync(0xffffffffu, tot, 4);
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (w == 0) s_inv[s] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    // Phase 2b: Apply per-stream Gemma (1.0f + next_norm_w), stage FP16 SMEM, emit next_hc_normed.
    const bool write_normed = (row == 0 && next_hc_normed != nullptr);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int off = s * 2048 + (tid << 3);
        const float sc = s_inj_scale[s];
        const float inv = s_inv[s];
        float4 v0 = *reinterpret_cast<const float4*>(hc_streams_in + off);
        float4 v1 = *reinterpret_cast<const float4*>(hc_streams_in + off + 4);
        v0.x = fmaf(bo0.x, sc, v0.x);
        v0.y = fmaf(bo0.y, sc, v0.y);
        v0.z = fmaf(bo0.z, sc, v0.z);
        v0.w = fmaf(bo0.w, sc, v0.w);
        v1.x = fmaf(bo1.x, sc, v1.x);
        v1.y = fmaf(bo1.y, sc, v1.y);
        v1.z = fmaf(bo1.z, sc, v1.z);
        v1.w = fmaf(bo1.w, sc, v1.w);

        const uint4 wr = *reinterpret_cast<const uint4*>(next_norm_w + off);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
        const float2 g0 = __bfloat1622float2(w2[0]);
        const float2 g1 = __bfloat1622float2(w2[1]);
        const float2 g2 = __bfloat1622float2(w2[2]);
        const float2 g3 = __bfloat1622float2(w2[3]);

        float4 n0, n1;
        n0.x = v0.x * inv * (1.0f + g0.x);
        n0.y = v0.y * inv * (1.0f + g0.y);
        n0.z = v0.z * inv * (1.0f + g1.x);
        n0.w = v0.w * inv * (1.0f + g1.y);
        n1.x = v1.x * inv * (1.0f + g2.x);
        n1.y = v1.y * inv * (1.0f + g2.y);
        n1.z = v1.z * inv * (1.0f + g3.x);
        n1.w = v1.w * inv * (1.0f + g3.y);

        if (write_normed) {
            *reinterpret_cast<float4*>(next_hc_normed + off) = n0;
            *reinterpret_cast<float4*>(next_hc_normed + off + 4) = n1;
        }

        __half2 h[4];
        h[0] = __floats2half2_rn(n0.x, n0.y);
        h[1] = __floats2half2_rn(n0.z, n0.w);
        h[2] = __floats2half2_rn(n1.x, n1.y);
        h[3] = __floats2half2_rn(n1.z, n1.w);
        *reinterpret_cast<uint4*>(s_normed_h + off) = *reinterpret_cast<const uint4*>(h);
    }
    __syncthreads();

    // Phase 3: Loop-free NVFP4 next_hc.down GEMV against 16 KiB FP16 SMEM!
    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(next_down_u8 + (size_t)row * 4096) + tid);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(next_down_sc + (size_t)row * 512) + tid
    ));
    const __half* xh = s_normed_h + (tid << 5);

    const float g0 = dot16_fp4_fp16x_h2_sm120(bytes, xh);
    const float g1 = dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16);
    const float acc = fmaf(g0, sc.x, g1 * sc.y);

    const float ws = warp_reduce_sum(acc);
    if (lane == 0) s_red[0][warp_id] = ws;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_red[0][tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) next_hc_low[row] = tot * next_down_ts;
    }
    pdl_launch_dependents();
}

// ============================================================================
// 25. V7 BLACKWELL sm_120a KERNELS (B = 1..=8, ZERO REGISTER SPILLS, PDL)
//     - 4-block HC inject + in-place combine + RMSNorm dual F32/FP16 (BF16 & FP8)
//     - V7-P1: In-kernel zero-rollback streaming-checkpoint GDN verify
//     - V7-P2: Single-W-read HC up_mix / router+shared_gate_up / top8+shared_down
//              + L2-cached direct MoE (B=2..4) + FP16x grouped MoE (B=5..8)
//     - V7-P3: L2-resident shortlist lm_head + fused Stage-1 argmax
//     - V7-P5: Fused 4-way GDN in_proj + conv1d + SiLU + conv_ckpt
//              + Multi-split batched FP8 full-attn (dual FP16) + padded NVFP4 quant
// ============================================================================

// V7 4-block HC inject (BF16 [4, 8192]) + in-place stream combine + per-stream Gemma RMSNorm
// emitting BOTH F32 `next_hc_normed` and FP16 `next_hc_normed_fp16`!
// V8-P0: 2D-parallelized HC inject (BF16 [4, 8192]) + in-place stream combine + per-stream
// Gemma RMSNorm emitting BOTH F32 `next_hc_normed` and FP16 `next_hc_normed_fp16`!
//   - Grid = (4, B, 1), Block = (256, 1, 1): 1 block per `(stream s, token b)` pair!
//   - Eliminates serial `for (int bi ...)` loop -> B x more SMs active & ONLY 2 __syncthreads() total!
//   - Normal L2-cacheable loads keep `inject_w_bf16[s]` and `next_norm_w_bf16[s]` hot in L2 across b=0..B-1.
//   - Race-free invariant: `prev_hc_normed` and `next_hc_normed` MUST be disjoint; `hc_streams`
//     is updated 100% IN-PLACE (block (s, b) only accesses (b, s) -> zero cross-block hazard!).
// Grid: (4, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_inject_rmsnorm_fp16_bf16_sm120(
    const __nv_bfloat16* __restrict__ inject_w_bf16,    // [4, 8192] bf16
    const float* __restrict__ prev_hc_normed,           // [B, 8192] f32 (disjoint from next_hc_normed)
    const float* __restrict__ block_out,                // [B, 2048] f32
    float* __restrict__ hc_streams,                     // [B, 4, 2048] f32 (updated IN-PLACE)
    const __nv_bfloat16* __restrict__ next_norm_w_bf16, // [4, 2048] bf16 (Gemma 1 + w)
    float* __restrict__ next_hc_normed,                 // [B, 8192] f32 (nullable, disjoint from prev)
    __half* __restrict__ next_hc_normed_fp16,           // [B, 8192] fp16 (nullable)
    float eps,
    int B
) {
    const int s = blockIdx.x; // 0..3
    const int b = blockIdx.y; // 0..B-1
    if (s >= 4 || b >= B || B <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ float s_red[8];
    __shared__ float s_red2[8];

    // V10-P4: Hoist initial read-only inject_w_bf16 weight chunk ABOVE pdl_wait_primary()!
    const uint4* w_row = reinterpret_cast<const uint4*>(inject_w_bf16 + (size_t)s * 8192);
    const uint4 w_first = w_row[tid];

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    // Phase 1: Vectorized dot(inject_w_bf16[s, 0..8191], prev_hc_normed[b, 0..8191]) -> scalar alpha.
    const float* prev_tok = prev_hc_normed + (size_t)b * 8192;
    float dot = 0.0f;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int vec_idx = tid + pass * 256; // 0..1023 (1024 * 8 = 8192)
        const uint4 raw = (pass == 0) ? w_first : w_row[vec_idx];
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);

        const float* xb = prev_tok + (vec_idx << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        dot = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, dot))));
        dot = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, dot))));
    }

    const float ws = warp_reduce_sum(dot);
    if (lane == 0) s_red[warp_id] = ws;
    __syncthreads();

    const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3])
                    + (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
    const float alpha = 2.0f * sigmoid_f(tot * 0.25f);

    // Phase 2: In-place stream update + register-resident RMSNorm + dual F32/FP16 emit.
    const int col = tid << 3; // 8 contiguous floats per thread (256 * 8 = 2048)
    const size_t stream_off = (size_t)b * 8192 + (size_t)s * 2048 + col;
    const float* bo_ptr = block_out + (size_t)b * 2048 + col;

    const float4 bo0 = *reinterpret_cast<const float4*>(bo_ptr);
    const float4 bo1 = *reinterpret_cast<const float4*>(bo_ptr + 4);
    float4 v0 = *reinterpret_cast<const float4*>(hc_streams + stream_off);
    float4 v1 = *reinterpret_cast<const float4*>(hc_streams + stream_off + 4);

    v0.x = fmaf(bo0.x, alpha, v0.x);
    v0.y = fmaf(bo0.y, alpha, v0.y);
    v0.z = fmaf(bo0.z, alpha, v0.z);
    v0.w = fmaf(bo0.w, alpha, v0.w);
    v1.x = fmaf(bo1.x, alpha, v1.x);
    v1.y = fmaf(bo1.y, alpha, v1.y);
    v1.z = fmaf(bo1.z, alpha, v1.z);
    v1.w = fmaf(bo1.w, alpha, v1.w);

    *reinterpret_cast<float4*>(hc_streams + stream_off) = v0;
    *reinterpret_cast<float4*>(hc_streams + stream_off + 4) = v1;

    float lsq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    lsq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, lsq))));
    const float wsq = warp_reduce_sum(lsq);
    if (lane == 0) s_red2[warp_id] = wsq;
    __syncthreads();

    const float tot_sq = (s_red2[0] + s_red2[1]) + (s_red2[2] + s_red2[3])
                       + (s_red2[4] + s_red2[5]) + (s_red2[6] + s_red2[7]);
    const float inv = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);

    const uint4 nwr = *reinterpret_cast<const uint4*>(next_norm_w_bf16 + (size_t)s * 2048 + col);
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nwr);
    const float2 g0 = __bfloat1622float2(nw2[0]);
    const float2 g1 = __bfloat1622float2(nw2[1]);
    const float2 g2 = __bfloat1622float2(nw2[2]);
    const float2 g3 = __bfloat1622float2(nw2[3]);

    float4 n0, n1;
    n0.x = v0.x * inv * (g0.x + 1.0f);
    n0.y = v0.y * inv * (g0.y + 1.0f);
    n0.z = v0.z * inv * (g1.x + 1.0f);
    n0.w = v0.w * inv * (g1.y + 1.0f);
    n1.x = v1.x * inv * (g2.x + 1.0f);
    n1.y = v1.y * inv * (g2.y + 1.0f);
    n1.z = v1.z * inv * (g3.x + 1.0f);
    n1.w = v1.w * inv * (g3.y + 1.0f);

    if (next_hc_normed != nullptr) {
        *reinterpret_cast<float4*>(next_hc_normed + stream_off) = n0;
        *reinterpret_cast<float4*>(next_hc_normed + stream_off + 4) = n1;
    }
    if (next_hc_normed_fp16 != nullptr) {
        __half2 h[4];
        h[0] = __floats2half2_rn(n0.x, n0.y);
        h[1] = __floats2half2_rn(n0.z, n0.w);
        h[2] = __floats2half2_rn(n1.x, n1.y);
        h[3] = __floats2half2_rn(n1.z, n1.w);
        *reinterpret_cast<uint4*>(next_hc_normed_fp16 + stream_off) =
            *reinterpret_cast<const uint4*>(h);
    }
;
}

// V8-P0: 2D-parallelized HC inject (FP8 [4, 8192] + row_scale[4]) + in-place stream combine +
// per-stream Gemma RMSNorm emitting BOTH F32 `next_hc_normed` and FP16 `next_hc_normed_fp16`!
// Grid: (4, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_inject_rmsnorm_fp16_fp8_sm120(
    const uint8_t* __restrict__ inject_w_fp8,           // [4, 8192] fp8 e4m3
    const float* __restrict__ row_scale,                // [4] f32
    const float* __restrict__ prev_hc_normed,           // [B, 8192] f32 (disjoint from next_hc_normed)
    const float* __restrict__ block_out,                // [B, 2048] f32
    float* __restrict__ hc_streams,                     // [B, 4, 2048] f32 (updated IN-PLACE)
    const __nv_bfloat16* __restrict__ next_norm_w_bf16, // [4, 2048] bf16 (Gemma 1 + w)
    float* __restrict__ next_hc_normed,                 // [B, 8192] f32 (nullable, disjoint from prev)
    __half* __restrict__ next_hc_normed_fp16,           // [B, 8192] fp16 (nullable)
    float eps,
    int B
) {
    const int s = blockIdx.x; // 0..3
    const int b = blockIdx.y; // 0..B-1
    if (s >= 4 || b >= B || B <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ float s_red[8];
    __shared__ float s_red2[8];

    // V10-P4: Hoist initial read-only inject_w_fp8 weight chunk + row_scale ABOVE pdl_wait_primary()!
    const float rs = row_scale[s];
    const uint4* w_row = reinterpret_cast<const uint4*>(inject_w_fp8 + (size_t)s * 8192);
    const uint4 w_first = w_row[tid];

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    // Phase 1: Vectorized dot(inject_w_fp8[s, 0..8191], prev_hc_normed[b, 0..8191]) -> scalar alpha.
    const float* prev_tok = prev_hc_normed + (size_t)b * 8192;
    float dot = 0.0f;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int vec_idx = tid + pass * 256; // 0..511 (512 * 16 = 8192)
        const uint4 raw = (pass == 0) ? w_first : w_row[vec_idx];
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
        const float* xb = prev_tok + (vec_idx << 4);

        {
            const float2 w0 = fp8x2_to_f2(pairs[0]);
            const float2 w1 = fp8x2_to_f2(pairs[1]);
            const float2 w2 = fp8x2_to_f2(pairs[2]);
            const float2 w3 = fp8x2_to_f2(pairs[3]);
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            dot = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, dot))));
            dot = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, dot))));
        }
        {
            const float2 w0 = fp8x2_to_f2(pairs[4]);
            const float2 w1 = fp8x2_to_f2(pairs[5]);
            const float2 w2 = fp8x2_to_f2(pairs[6]);
            const float2 w3 = fp8x2_to_f2(pairs[7]);
            const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
            const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
            dot = fmaf(w0.x, x2.x, fmaf(w0.y, x2.y, fmaf(w1.x, x2.z, fmaf(w1.y, x2.w, dot))));
            dot = fmaf(w2.x, x3.x, fmaf(w2.y, x3.y, fmaf(w3.x, x3.z, fmaf(w3.y, x3.w, dot))));
        }
    }

    const float ws = warp_reduce_sum(dot);
    if (lane == 0) s_red[warp_id] = ws;
    __syncthreads();

    const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3])
                    + (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
    const float alpha = 2.0f * sigmoid_f((tot * rs) * 0.25f);

    // Phase 2: In-place stream update + register-resident RMSNorm + dual F32/FP16 emit.
    const int col = tid << 3;
    const size_t stream_off = (size_t)b * 8192 + (size_t)s * 2048 + col;
    const float* bo_ptr = block_out + (size_t)b * 2048 + col;

    const float4 bo0 = *reinterpret_cast<const float4*>(bo_ptr);
    const float4 bo1 = *reinterpret_cast<const float4*>(bo_ptr + 4);
    float4 v0 = *reinterpret_cast<const float4*>(hc_streams + stream_off);
    float4 v1 = *reinterpret_cast<const float4*>(hc_streams + stream_off + 4);

    v0.x = fmaf(bo0.x, alpha, v0.x);
    v0.y = fmaf(bo0.y, alpha, v0.y);
    v0.z = fmaf(bo0.z, alpha, v0.z);
    v0.w = fmaf(bo0.w, alpha, v0.w);
    v1.x = fmaf(bo1.x, alpha, v1.x);
    v1.y = fmaf(bo1.y, alpha, v1.y);
    v1.z = fmaf(bo1.z, alpha, v1.z);
    v1.w = fmaf(bo1.w, alpha, v1.w);

    *reinterpret_cast<float4*>(hc_streams + stream_off) = v0;
    *reinterpret_cast<float4*>(hc_streams + stream_off + 4) = v1;

    float lsq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    lsq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, lsq))));
    const float wsq = warp_reduce_sum(lsq);
    if (lane == 0) s_red2[warp_id] = wsq;
    __syncthreads();

    const float tot_sq = (s_red2[0] + s_red2[1]) + (s_red2[2] + s_red2[3])
                       + (s_red2[4] + s_red2[5]) + (s_red2[6] + s_red2[7]);
    const float inv = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);

    const uint4 nwr = *reinterpret_cast<const uint4*>(next_norm_w_bf16 + (size_t)s * 2048 + col);
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nwr);
    const float2 g0 = __bfloat1622float2(nw2[0]);
    const float2 g1 = __bfloat1622float2(nw2[1]);
    const float2 g2 = __bfloat1622float2(nw2[2]);
    const float2 g3 = __bfloat1622float2(nw2[3]);

    float4 n0, n1;
    n0.x = v0.x * inv * (g0.x + 1.0f);
    n0.y = v0.y * inv * (g0.y + 1.0f);
    n0.z = v0.z * inv * (g1.x + 1.0f);
    n0.w = v0.w * inv * (g1.y + 1.0f);
    n1.x = v1.x * inv * (g2.x + 1.0f);
    n1.y = v1.y * inv * (g2.y + 1.0f);
    n1.z = v1.z * inv * (g3.x + 1.0f);
    n1.w = v1.w * inv * (g3.y + 1.0f);

    if (next_hc_normed != nullptr) {
        *reinterpret_cast<float4*>(next_hc_normed + stream_off) = n0;
        *reinterpret_cast<float4*>(next_hc_normed + stream_off + 4) = n1;
    }
    if (next_hc_normed_fp16 != nullptr) {
        __half2 h[4];
        h[0] = __floats2half2_rn(n0.x, n0.y);
        h[1] = __floats2half2_rn(n0.z, n0.w);
        h[2] = __floats2half2_rn(n1.x, n1.y);
        h[3] = __floats2half2_rn(n1.z, n1.w);
        *reinterpret_cast<uint4*>(next_hc_normed_fp16 + stream_off) =
            *reinterpret_cast<const uint4*>(h);
    }
;
}

// V7-P1: In-kernel zero-rollback streaming-checkpoint Gated DeltaNet verify (B = 1..=8):
//   - Cuts 3 redundant __syncthreads() per token via warp-shuffle Q/K L2 norms (1 barrier
//     instead of 3) and separate `s_red_y[4][16]`!
//   - At end of every intermediate token `t < B - 1`: when `ssm_ckpt_base != nullptr`, packs
//     `s_reg[0..15]` to BF16 and writes via streaming `st_cs_u4_sm120` (st.global.cs.v4.u32,
//     ZERO L2 pollution!) to slot `t` at `ssm_ckpt_base + t * ckpt_slot_stride_elems`.
//   - At `t == B - 1`: writes final updated `ssm_state` via normal cacheable uint4 stores.
// Grid: (32, 8, 1) = 256 blocks, Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_linear_attn_verify_ckpt_sm120_d128(
    const float* __restrict__ qkv,            // [B, 8192] (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,         // [B, 32]
    const float* __restrict__ b_proj,         // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,  // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias,// [32] bf16
    __nv_bfloat16* __restrict__ ssm_state,    // [32, 128, 128] bf16 (dv contiguous)
    float* __restrict__ raw_out,              // [B, 32, 128] f32
    __nv_bfloat16* __restrict__ ssm_ckpt_base,// [B-1][ckpt_slot_stride_elems] bf16 (nullable)
    size_t ckpt_slot_stride_elems,
    int B
) {
    const int vh = blockIdx.x;       // 0..31
    const int col_tile = blockIdx.y; // 0..7
    if (vh >= 32 || col_tile >= 8 || B <= 0) return;

    const int dv_base = col_tile << 4; // 16 contiguous dv columns
    const int kh = vh >> 1;            // 16 key heads -> 32 value heads
    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int k_grp = tid >> 4;        // 0..7
    const int col = tid & 15;          // 0..15

    __shared__ __align__(16) __nv_bfloat16 s_state[128][16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_q_wsq[4];
    __shared__ float s_k_wsq[4];
    __shared__ float s_red_v[4][16];
    __shared__ float s_red_y[4][16];

    __nv_bfloat16* head_ptr = ssm_state + (size_t)vh * 128 * 128;
    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();

    // Load [128, 16] BF16 state tile ONCE via 128-bit coalesced uint4 loads.
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(&s_state[ki][half_col]) =
            *reinterpret_cast<const uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col);
    }
    __syncthreads();

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 3)][col]);
    }

    for (int t = 0; t < B; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        const float q_raw = qkv_t[kh * 128 + tid];
        const float k_raw = qkv_t[2048 + kh * 128 + tid];
        s_q[tid] = q_raw;
        s_k[tid] = k_raw;

        // 1-barrier Q/K L2 norm reduction via warp-shuffle across all 4 warps!
        const float q_wsq = warp_reduce_sum(q_raw * q_raw);
        const float k_wsq = warp_reduce_sum(k_raw * k_raw);
        if (lane == 0) {
            s_q_wsq[warp_id] = q_wsq;
            s_k_wsq[warp_id] = k_wsq;
        }
        __syncthreads();

        const float inv_q = rsqrtf(s_q_wsq[0] + s_q_wsq[1] + s_q_wsq[2] + s_q_wsq[3] + 1e-6f) * q_scale;
        const float inv_k = rsqrtf(s_k_wsq[0] + s_k_wsq[1] + s_k_wsq[2] + s_k_wsq[3] + 1e-6f);

        const float x_a = a_proj[(size_t)t * 32 + vh] + dt_b;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[(size_t)t * 32 + vh]);

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = k_grp + (r << 3);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki] * inv_k, pred_v);
        }

        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
        if (lane < 16) s_red_v[warp_id][col] = pred_v;
        __syncthreads();

        const float full_pred_v =
            s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
        const float v_val = qkv_t[4096 + vh * 128 + dv_base + col];
        const float delta = beta * (v_val - full_pred_v);

        float y = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = k_grp + (r << 3);
            s_reg[r] = fmaf(s_k[ki] * inv_k, delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki] * inv_q, y);
        }

        // Separate s_red_y[4][16] eliminates the extra pre-write barrier!
        y += __shfl_xor_sync(0xffffffffu, y, 16);
        if (lane < 16) s_red_y[warp_id][col] = y;
        __syncthreads();

        if (tid < 16) {
            const float full_y =
                s_red_y[0][tid] + s_red_y[1][tid] + s_red_y[2][tid] + s_red_y[3][tid];
            raw_out[(size_t)t * 4096 + vh * 128 + dv_base + tid] = full_y;
        }

        // Streaming zero-L2-pollution BF16 checkpoint for every intermediate token t < B - 1!
        if (t < B - 1 && ssm_ckpt_base != nullptr) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                s_state[k_grp + (r << 3)][col] = __float2bfloat16(s_reg[r]);
            }
            __syncthreads();
            __nv_bfloat16* ckpt_head_ptr =
                ssm_ckpt_base + (size_t)t * ckpt_slot_stride_elems + (size_t)vh * 128 * 128;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int idx = tid + pass * 128;
                const int ki = idx >> 1;
                const int half_col = (idx & 1) << 3;
                const uint4 packed = *reinterpret_cast<const uint4*>(&s_state[ki][half_col]);
                st_cs_u4_sm120(
                    reinterpret_cast<uint4*>(ckpt_head_ptr + (size_t)ki * 128 + dv_base + half_col),
                    packed
                );
            }
        }
    }

    // Store final updated [128, 16] BF16 state tile ONCE via normal cacheable uint4 stores.
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_state[k_grp + (r << 3)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col) =
            *reinterpret_cast<const uint4*>(&s_state[ki][half_col]);
    }
    pdl_launch_dependents();
}

// V10-P1: Single-W-read, single-FP4-decode HC up + mix_reduce (B = 1..=8) with FP16 SMEM staging,
// PDL-hoisted weight prefetch, and packed __hfma2:
//   - Stages 5 KiB 16-byte-aligned bank-conflict-free `__half s_low_h[8][8][40]`
//   - Hoists read-only `W_up_u8`/`W_up_scale` streaming load ABOVE `pdl_wait_primary()`!
//   - Hoists `decode_fp4x2_to_h2_sm120` OUTSIDE `for (int bi = 0; bi < tile; ++bi)` (eliminates 4x-8x
//     redundant FP4 dequant across all 81 calls/round!) and removes the redundant trailing barrier!
// Grid: (256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_up_mix_nvfp4_v7_sm120(
    const uint8_t* __restrict__ W_up_u8,
    const uint8_t* __restrict__ W_up_scale,
    float tensor_scale,
    const float* __restrict__ x_low,  // [B, 256] f32
    const float* __restrict__ normed, // [B, 8192] f32
    float* __restrict__ out,          // [B, 2048] f32
    __half* __restrict__ out_fp16,    // [B, 2048] fp16 (nullable)
    int B
) {
    if (blockIdx.x >= 256 || B <= 0) return;

    // Stride 40 __half = 80 bytes = 5 uint4s (16-byte aligned, gcd(5, 8) = 1 -> 0 bank conflicts!).
    __shared__ __align__(16) __half s_low_h[8][8][40];

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int s = lane >> 3;      // 0..3 (stream index)
    const int qlane = lane & 7;   // 0..7 (8 * 32 = 256 K)
    const int col = blockIdx.x * 8 + warp_id;
    const int row = s * 2048 + col;

    // Hoist read-only W_up weight + scale loads ABOVE pdl_wait_primary() so Blackwell PDL overlaps
    // GDDR7 fetch with the producer kernel's epilogue!
    const uint4 raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_up_u8 + (size_t)row * 128) + qlane);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(W_up_scale + (size_t)row * 16) + qlane
    ));

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    for (int b0 = 0; b0 < B; b0 += 8) {
        const int tile = min(8, B - b0);
        for (int bi = 0; bi < tile; ++bi) {
            s_low_h[bi][tid >> 5][tid & 31] =
                __float2half_rn(silu_f(x_low[(size_t)(b0 + bi) * 256 + tid] * 0.25f));
        }
        __syncthreads();

        float acc[8];
        // First 8 bytes (16 NVFP4 weights, scale sc.x): decode ONCE into 8 __half2 regs, reuse across tile!
        {
            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);

            for (int bi = 0; bi < tile; ++bi) {
                const __half* xl = s_low_h[bi][qlane];
                const uint4 xr0 = *reinterpret_cast<const uint4*>(xl);
                const uint4 xr1 = *reinterpret_cast<const uint4*>(xl + 8);
                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                __half2 a0 = __hmul2(w0, x0[0]);
                a0 = __hfma2(w1, x0[1], a0);
                a0 = __hfma2(w2, x0[2], a0);
                a0 = __hfma2(w3, x0[3], a0);
                a0 = __hfma2(w4, x1[0], a0);
                a0 = __hfma2(w5, x1[1], a0);
                a0 = __hfma2(w6, x1[2], a0);
                a0 = __hfma2(w7, x1[3], a0);
                const float2 f0 = __half22float2(a0);
                acc[bi] = (f0.x + f0.y) * sc.x;
            }
        }
        // Second 8 bytes (16 NVFP4 weights, scale sc.y): reuse same 8 __half2 regs across tile!
        {
            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);

            for (int bi = 0; bi < tile; ++bi) {
                const __half* xl = s_low_h[bi][qlane] + 16;
                const uint4 xr2 = *reinterpret_cast<const uint4*>(xl);
                const uint4 xr3 = *reinterpret_cast<const uint4*>(xl + 8);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                __half2 a1 = __hmul2(w0, x2[0]);
                a1 = __hfma2(w1, x2[1], a1);
                a1 = __hfma2(w2, x2[2], a1);
                a1 = __hfma2(w3, x2[3], a1);
                a1 = __hfma2(w4, x3[0], a1);
                a1 = __hfma2(w5, x3[1], a1);
                a1 = __hfma2(w6, x3[2], a1);
                a1 = __hfma2(w7, x3[3], a1);
                const float2 f1 = __half22float2(a1);
                acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
            }
        }

        for (int bi = 0; bi < tile; ++bi) {
            float a = acc[bi];
            a += __shfl_down_sync(0xffffffffu, a, 4);
            a += __shfl_down_sync(0xffffffffu, a, 2);
            a += __shfl_down_sync(0xffffffffu, a, 1);

            const int tok = b0 + bi;
            float contrib = (qlane == 0)
                ? (sigmoid_f(a * tensor_scale) * normed[(size_t)tok * 8192 + row])
                : 0.0f;
            contrib += __shfl_down_sync(0xffffffffu, contrib, 16);
            contrib += __shfl_down_sync(0xffffffffu, contrib, 8);
            if (lane == 0) {
                const float val = contrib * 0.25f;
                const size_t idx = (size_t)tok * 2048 + col;
                out[idx] = val;
                if (out_fp16 != nullptr) {
                    out_fp16[idx] = __float2half_rn(val);
                }
            }
        }
        if (b0 + 8 < B) {
            __syncthreads();
        }
    }
;
}

// V9: Single-W-read fused MoE router_gate (BF16 [256, K]) + SMEM-staged shared expert gate/up/SwiGLU
// (NVFP4 [N_sh, K]) across B = 1..=8 tokens in ONE launch:
//   - Supports BOTH balanced V9 grid `(128 + (N_sh + 3) / 4, 1, 1)` [= `(256, 1, 1)` for N_sh=512:
//     2 router rows/block + 4 shared rows/block (2 warps/row)] AND legacy `(256 + (N_sh + 7) / 8, 1, 1)`!
//   - Uses Blackwell PTX 8.7+ `ld_cs_u4_sm120` (`L1::no_allocate.L2::evict_first.L2::256B`).
// Grid: (128 + (N_sh + 3) / 4, 1, 1) or (256 + (N_sh + 7) / 8, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 3) void fused_router_and_shared_gate_up_v7_sm120(
    const __nv_bfloat16* __restrict__ W_router_bf16, // [256, K] bf16
    const uint8_t* __restrict__ W_sh_gate_u8,        // [N_sh, K/2] packed NVFP4
    const uint8_t* __restrict__ W_sh_gate_sc,        // [N_sh, K/16] FP8 E4M3 scales
    float sh_gate_ts,
    const uint8_t* __restrict__ W_sh_up_u8,          // [N_sh, K/2] packed NVFP4
    const uint8_t* __restrict__ W_sh_up_sc,          // [N_sh, K/16] FP8 E4M3 scales
    float sh_up_ts,
    const float* __restrict__ x_f32,                 // [B, K] f32
    const __half* __restrict__ x_fp16,               // [B, K] f16
    float* __restrict__ router_logits,               // [B, 256] f32
    float* __restrict__ sh_mid,                      // [B, N_sh] f32
    int N_sh,
    int K,
    int B
) {
    if (B <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ __align__(16) uint4 s_x[8][256]; // 32 KiB XOR-swizzled FP16 activations for Partition B
    __shared__ float s_red[8][8];               // 256 B (also used as s_gsum[warp_id][bi] in Partition B!)

    pdl_wait_primary();

    const bool v9_balanced = (gridDim.x == static_cast<unsigned>(128 + ((N_sh + 3) >> 2)));
    const int router_blocks = v9_balanced ? 128 : 256;

    if (static_cast<int>(blockIdx.x) < router_blocks) {
        if (v9_balanced) {
            // 2 router rows/block: warps 0..3 -> row0, warps 4..7 -> row1 (128 threads/row).
            const int half_b = warp_id >> 2;      // 0..1
            const int sub_warp = warp_id & 3;     // 0..3
            const int sub_tid = tid & 127;        // 0..127
            const int row = static_cast<int>(blockIdx.x) * 2 + half_b;
            const uint4* w_row = reinterpret_cast<const uint4*>(W_router_bf16 + (size_t)row * K);
            const int k_vec = K >> 3;

            for (int b0 = 0; b0 < B; b0 += 8) {
                const int tile = min(8, B - b0);
                float acc[8];
                #pragma unroll
                for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

                for (int i = sub_tid; i < k_vec; i += 128) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + i);
                    const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 w0 = __bfloat1622float2(bf2[0]);
                    const float2 w1 = __bfloat1622float2(bf2[1]);
                    const float2 w2 = __bfloat1622float2(bf2[2]);
                    const float2 w3 = __bfloat1622float2(bf2[3]);
                    const int x_off = i << 3;

                    for (int bi = 0; bi < tile; ++bi) {
                        const float* xb = x_f32 + (size_t)(b0 + bi) * K + x_off;
                        const float4 x0 = *reinterpret_cast<const float4*>(xb);
                        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                        acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
                        acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
                    }
                }

                for (int bi = 0; bi < tile; ++bi) {
                    const float ws = warp_reduce_sum(acc[bi]);
                    if (lane == 0) s_red[bi][warp_id] = ws;
                }
                __syncthreads();

                if (sub_warp == 0 && lane < tile) {
                    const int base_w = half_b << 2;
                    router_logits[(size_t)(b0 + lane) * 256 + row] =
                        s_red[lane][base_w] + s_red[lane][base_w + 1]
                        + s_red[lane][base_w + 2] + s_red[lane][base_w + 3];
                }
                __syncthreads();
            }
        } else {
            const int row = blockIdx.x;
            const uint4* w_row = reinterpret_cast<const uint4*>(W_router_bf16 + (size_t)row * K);

            for (int b0 = 0; b0 < B; b0 += 8) {
                const int tile = min(8, B - b0);
                float acc[8];
                #pragma unroll
                for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

                if (K == 2048) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + tid);
                    const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 w0 = __bfloat1622float2(bf2[0]);
                    const float2 w1 = __bfloat1622float2(bf2[1]);
                    const float2 w2 = __bfloat1622float2(bf2[2]);
                    const float2 w3 = __bfloat1622float2(bf2[3]);
                    const int x_off = tid << 3;

                    for (int bi = 0; bi < tile; ++bi) {
                        const float* xb = x_f32 + (size_t)(b0 + bi) * 2048 + x_off;
                        const float4 x0 = *reinterpret_cast<const float4*>(xb);
                        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                        acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
                        acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
                    }
                } else {
                    const int k_vec = K >> 3;
                    for (int i = tid; i < k_vec; i += 256) {
                        const uint4 raw = ld_cs_u4_sm120(w_row + i);
                        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                        const float2 w0 = __bfloat1622float2(bf2[0]);
                        const float2 w1 = __bfloat1622float2(bf2[1]);
                        const float2 w2 = __bfloat1622float2(bf2[2]);
                        const float2 w3 = __bfloat1622float2(bf2[3]);
                        const int x_off = i << 3;

                        for (int bi = 0; bi < tile; ++bi) {
                            const float* xb = x_f32 + (size_t)(b0 + bi) * K + x_off;
                            const float4 x0 = *reinterpret_cast<const float4*>(xb);
                            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                            acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
                            acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
                        }
                    }
                }

                for (int bi = 0; bi < tile; ++bi) {
                    const float ws = warp_reduce_sum(acc[bi]);
                    if (lane == 0) s_red[bi][warp_id] = ws;
                }
                __syncthreads();

                if (tid < 32) {
                    for (int bi = 0; bi < tile; ++bi) {
                        float tot = (tid < 8) ? s_red[bi][tid] : 0.0f;
                        tot = warp_reduce_sum(tot);
                        if (tid == 0) {
                            router_logits[(size_t)(b0 + bi) * 256 + row] = tot;
                        }
                    }
                }
                __syncthreads();
            }
        }
    } else {
        const int sub = static_cast<int>(blockIdx.x) - router_blocks;
        // Balanced V9 mode: 4 shared rows/block (2 warps/row splitting K); legacy: 8 rows/block (1 warp/row).
        const int row = v9_balanced ? (sub * 4 + (warp_id >> 1)) : (sub * 8 + warp_id);
        const int k_start_lane = v9_balanced ? (((warp_id & 1) << 5) + lane) : lane;
        const int k_stride = v9_balanced ? 64 : 32;
        const int scales_per_row = K >> 4;
        const uint4* wg_row = (row < N_sh) ? reinterpret_cast<const uint4*>(W_sh_gate_u8 + (size_t)row * (K >> 1)) : nullptr;
        const uint16_t* gs_row = (row < N_sh) ? reinterpret_cast<const uint16_t*>(W_sh_gate_sc + (size_t)row * scales_per_row) : nullptr;
        const uint4* wu_row = (row < N_sh) ? reinterpret_cast<const uint4*>(W_sh_up_u8 + (size_t)row * (K >> 1)) : nullptr;
        const uint16_t* us_row = (row < N_sh) ? reinterpret_cast<const uint16_t*>(W_sh_up_sc + (size_t)row * scales_per_row) : nullptr;
        const int swiz_tid = smem_x_swiz_u4_sm120(tid >> 2, tid & 3);

        for (int b0 = 0; b0 < B; b0 += 8) {
            const int tile = min(8, B - b0);
            float acc[8];

            // Pass A: Gate weights (all 8 warps share SMEM-staged `s_x` across both Gate & Up!).
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

            if (K <= 2048) {
                const int tile_u4 = K >> 3;
                const int tile_vec = K >> 5;
                if (tid < tile_u4) {
                    for (int bi = 0; bi < tile; ++bi) {
                        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_fp16 + (size_t)(b0 + bi) * K);
                        s_x[bi][swiz_tid] = x_u4[tid];
                    }
                }
                __syncthreads();

                if (row < N_sh) {
                    for (int c = k_start_lane; c < tile_vec; c += k_stride) {
                        const uint4 raw = ld_cs_u4_sm120(wg_row + c);
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                        const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(gs_row + c));
                        const int s0 = smem_x_swiz_u4_sm120(c, 0);
                        const int s1 = smem_x_swiz_u4_sm120(c, 1);
                        const int s2 = smem_x_swiz_u4_sm120(c, 2);
                        const int s3 = smem_x_swiz_u4_sm120(c, 3);
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr0 = s_x[bi][s0];
                                const uint4 xr1 = s_x[bi][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
                            }
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr2 = s_x[bi][s2];
                                const uint4 xr3 = s_x[bi][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
                            }
                        }
                    }
                    for (int bi = 0; bi < tile; ++bi) {
                        const float gs = warp_reduce_sum(acc[bi]) * sh_gate_ts;
                        if (lane == 0) s_red[warp_id][bi] = gs;
                    }

                    // Pass B: Up weights reusing the exact same SMEM `s_x` (zero extra global X reads!).
                    #pragma unroll
                    for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;
                    for (int c = k_start_lane; c < tile_vec; c += k_stride) {
                        const uint4 raw = ld_cs_u4_sm120(wu_row + c);
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                        const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(us_row + c));
                        const int s0 = smem_x_swiz_u4_sm120(c, 0);
                        const int s1 = smem_x_swiz_u4_sm120(c, 1);
                        const int s2 = smem_x_swiz_u4_sm120(c, 2);
                        const int s3 = smem_x_swiz_u4_sm120(c, 3);
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr0 = s_x[bi][s0];
                                const uint4 xr1 = s_x[bi][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
                            }
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr2 = s_x[bi][s2];
                                const uint4 xr3 = s_x[bi][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
                            }
                        }
                    }
                    if (!v9_balanced) {
                        for (int bi = 0; bi < tile; ++bi) {
                            const float u_sum = warp_reduce_sum(acc[bi]) * sh_up_ts;
                            if (lane == 0) {
                                sh_mid[(size_t)(b0 + bi) * N_sh + row] = silu_f(s_red[warp_id][bi]) * u_sum;
                            }
                        }
                    }
                }
                if (v9_balanced) {
                    // Combine 2 warps per row for both Gate (in s_red) and Up (into s_x[0] scratch after __syncthreads).
                    __shared__ float s_up[8][8];
                    if (row < N_sh) {
                        for (int bi = 0; bi < tile; ++bi) {
                            const float u_part = warp_reduce_sum(acc[bi]) * sh_up_ts;
                            if (lane == 0) s_up[warp_id][bi] = u_part;
                        }
                    }
                    __syncthreads();
                    if (row < N_sh && ((warp_id & 1) == 0) && lane < tile) {
                        const float g_sum = s_red[warp_id][lane] + s_red[warp_id + 1][lane];
                        const float u_sum = s_up[warp_id][lane] + s_up[warp_id + 1][lane];
                        sh_mid[(size_t)(b0 + lane) * N_sh + row] = silu_f(g_sum) * u_sum;
                    }
                }
                __syncthreads();
            } else {
                for (int k0 = 0; k0 < K; k0 += 2048) {
                    const int tile_k = min(2048, K - k0);
                    const int tile_u4 = tile_k >> 3;
                    const int tile_vec = tile_k >> 5;
                    const int vec_base = k0 >> 5;
                    if (tid < tile_u4) {
                        for (int bi = 0; bi < tile; ++bi) {
                            const uint4* x_u4 = reinterpret_cast<const uint4*>(x_fp16 + (size_t)(b0 + bi) * K + k0);
                            s_x[bi][swiz_tid] = x_u4[tid];
                        }
                    }
                    __syncthreads();

                    if (row < N_sh) {
                        for (int c = k_start_lane; c < tile_vec; c += k_stride) {
                            const uint4 raw = ld_cs_u4_sm120(wg_row + vec_base + c);
                            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                            const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(gs_row + vec_base + c));
                            const int s0 = smem_x_swiz_u4_sm120(c, 0);
                            const int s1 = smem_x_swiz_u4_sm120(c, 1);
                            const int s2 = smem_x_swiz_u4_sm120(c, 2);
                            const int s3 = smem_x_swiz_u4_sm120(c, 3);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr0 = s_x[bi][s0];
                                const uint4 xr1 = s_x[bi][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), x0[0]);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), x0[1], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), x0[2], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), x0[3], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), x1[0], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), x1[1], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), x1[2], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);

                                const uint4 xr2 = s_x[bi][s2];
                                const uint4 xr3 = s_x[bi][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[8]), x2[0]);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[9]), x2[1], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[10]), x2[2], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[11]), x2[3], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[12]), x3[0], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[13]), x3[1], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[14]), x3[2], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[15]), x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
                            }
                        }
                    }
                    __syncthreads();
                }
                if (row < N_sh) {
                    for (int bi = 0; bi < tile; ++bi) {
                        const float gs = warp_reduce_sum(acc[bi]) * sh_gate_ts;
                        if (lane == 0) s_red[warp_id][bi] = gs;
                    }
                }
                #pragma unroll
                for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;
                for (int k0 = 0; k0 < K; k0 += 2048) {
                    const int tile_k = min(2048, K - k0);
                    const int tile_u4 = tile_k >> 3;
                    const int tile_vec = tile_k >> 5;
                    const int vec_base = k0 >> 5;
                    if (tid < tile_u4) {
                        for (int bi = 0; bi < tile; ++bi) {
                            const uint4* x_u4 = reinterpret_cast<const uint4*>(x_fp16 + (size_t)(b0 + bi) * K + k0);
                            s_x[bi][swiz_tid] = x_u4[tid];
                        }
                    }
                    __syncthreads();
                    if (row < N_sh) {
                        for (int c = k_start_lane; c < tile_vec; c += k_stride) {
                            const uint4 raw = ld_cs_u4_sm120(wu_row + vec_base + c);
                            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                            const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(us_row + vec_base + c));
                            const int s0 = smem_x_swiz_u4_sm120(c, 0);
                            const int s1 = smem_x_swiz_u4_sm120(c, 1);
                            const int s2 = smem_x_swiz_u4_sm120(c, 2);
                            const int s3 = smem_x_swiz_u4_sm120(c, 3);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr0 = s_x[bi][s0];
                                const uint4 xr1 = s_x[bi][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), x0[0]);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), x0[1], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), x0[2], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), x0[3], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), x1[0], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), x1[1], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), x1[2], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);

                                const uint4 xr2 = s_x[bi][s2];
                                const uint4 xr3 = s_x[bi][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[8]), x2[0]);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[9]), x2[1], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[10]), x2[2], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[11]), x2[3], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[12]), x3[0], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[13]), x3[1], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[14]), x3[2], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[15]), x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
                            }
                        }
                    }
                    __syncthreads();
                }
                if (v9_balanced) {
                    __shared__ float s_up2[8][8];
                    if (row < N_sh) {
                        for (int bi = 0; bi < tile; ++bi) {
                            const float u_part = warp_reduce_sum(acc[bi]) * sh_up_ts;
                            if (lane == 0) s_up2[warp_id][bi] = u_part;
                        }
                    }
                    __syncthreads();
                    if (row < N_sh && ((warp_id & 1) == 0) && lane < tile) {
                        const float g_sum = s_red[warp_id][lane] + s_red[warp_id + 1][lane];
                        const float u_sum = s_up2[warp_id][lane] + s_up2[warp_id + 1][lane];
                        sh_mid[(size_t)(b0 + lane) * N_sh + row] = silu_f(g_sum) * u_sum;
                    }
                    __syncthreads();
                } else if (row < N_sh) {
                    for (int bi = 0; bi < tile; ++bi) {
                        const float u_sum = warp_reduce_sum(acc[bi]) * sh_up_ts;
                        if (lane == 0) {
                            sh_mid[(size_t)(b0 + bi) * N_sh + row] = silu_f(s_red[warp_id][bi]) * u_sum;
                        }
                    }
                }
            }
        }
    }

    pdl_launch_dependents();
}

// V9: Single-W-read fused Top-8 router + packed __hfma2 shared expert down_proj * sigmoid(gate)
// across B = 1..=8 with dynamic 170-SM-friendly grid support (`Grid = (B + 170, 1, 1)`,
// `(B + 256, 1, 1)`, or legacy `(B + 128, 1, 1)`!):
//   - Blocks [0..B): parallel warp+block Top-8 router for token `blockIdx.x`
//   - Blocks [B..gridDim.x): stage dynamically scaled FP16 `s_mid_u4[8][64]` (8 KiB SMEM, 0 bank
//     conflicts via XOR swizzle, 100% immune to >65504 SwiGLU spikes!), 1 warp = 1 output row,
//     packed `__hmul2`/`__hfma2` (2x throughput!) with hoisted `decode_fp4x2_to_h2_sm120`, 0 spills!
// Grid: (B + 170, 1, 1) or (B + 256, 1, 1) or (B + 128, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_top8_and_shared_down_v7_sm120(
    const float* __restrict__ router_logits,  // [B, 256] f32
    int32_t* __restrict__ topk_ids,           // [B, 8] i32
    float* __restrict__ topk_weights,         // [B, 8] f32
    const uint8_t* __restrict__ down_u8,      // [2048, 256] packed NVFP4
    const uint8_t* __restrict__ down_sc,      // [2048, 32] FP8 E4M3 scales
    float down_ts,
    const __nv_bfloat16* __restrict__ gate_w, // [2048] bf16
    const float* __restrict__ x_in,           // [B, 2048] f32
    const float* __restrict__ sh_mid,         // [B, 512] f32
    float* __restrict__ shared_out,           // [B, 2048] f32
    int B
) {
    if (B <= 0) return;
    const int down_blocks = static_cast<int>(gridDim.x) - B;
    if (down_blocks <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ __align__(16) uint4 s_mid_u4[8][64]; // 8 KiB XOR-swizzled FP16 (512 halves/tok)
    __shared__ float s_red[8][8];
    __shared__ float s_mmax[8][8];
    __shared__ float s_max;
    __shared__ float s_inv_sum;
    __shared__ float s_eff_scale[8];
    __shared__ float s_inv_mid_sc[8];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];
    __shared__ int32_t s_win_i;

    pdl_wait_primary();

    if (static_cast<int>(blockIdx.x) < B) {
        const int tok = blockIdx.x;
        const float v = router_logits[(size_t)tok * 256 + tid];
        const float wmax = warp_reduce_max_sm120(v);
        if (lane == 0) s_red[0][warp_id] = wmax;
        __syncthreads();

        if (tid < 32) {
            float m = (tid < 8) ? s_red[0][tid] : -__int_as_float(0x7f800000);
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
            }
            if (tid == 0) s_max = m;
        }
        __syncthreads();

        const float p = __expf(v - s_max);
        const float wsum = warp_reduce_sum(p);
        if (lane == 0) s_red[0][warp_id] = wsum;
        __syncthreads();

        if (tid < 32) {
            float s = (tid < 8) ? s_red[0][tid] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }
            if (tid == 0) s_inv_sum = 1.0f / fmaxf(s, 1e-12f);
        }
        __syncthreads();

        float prob = p * s_inv_sum;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = prob;
            int32_t bi = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
            }
            __syncthreads();

            if (tid < 32) {
                float wv = (tid < 8) ? s_wv[tid] : -2.0f;
                int32_t wi = (tid < 8) ? s_wi[tid] : 0x7fffffff;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    argmax_update_sm120(wv, wi, ov, oi);
                }
                if (tid == 0) {
                    s_sel_v[k] = wv;
                    s_sel_i[k] = wi;
                    s_win_i = wi;
                }
            }
            __syncthreads();

            if (tid == s_win_i) {
                prob = -2.0f;
            }
        }

        if (tid < 32) {
            const float my_v = (tid < 8) ? s_sel_v[tid] : 0.0f;
            float norm_sum = my_v;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
            }
            if (tid < 8) {
                const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
                topk_ids[(size_t)tok * 8 + tid] = s_sel_i[tid];
                topk_weights[(size_t)tok * 8 + tid] = my_v * inv;
            }
        }
    } else {
        const int sub = static_cast<int>(blockIdx.x) - B;
        const int row_stride = down_blocks * 8;
        const int u0 = lane << 1;
        const int u1 = u0 + 1;
        const int sw0 = (u0 & ~7) | ((u0 & 7) ^ ((u0 >> 3) & 1));
        const int sw1 = (u1 & ~7) | ((u1 & 7) ^ ((u1 >> 3) & 1));

        // Read gate_w[2048] ONCE across all B tokens!
        const uint4 raw_g = reinterpret_cast<const uint4*>(gate_w)[tid];
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
        const float2 gw0 = __bfloat1622float2(bf2[0]);
        const float2 gw1 = __bfloat1622float2(bf2[1]);
        const float2 gw2 = __bfloat1622float2(bf2[2]);
        const float2 gw3 = __bfloat1622float2(bf2[3]);

        for (int b0 = 0; b0 < B; b0 += 8) {
            const int tile = min(8, B - b0);

            for (int bi = 0; bi < tile; ++bi) {
                const int tok = b0 + bi;
                const float2 m2 = *reinterpret_cast<const float2*>(sh_mid + (size_t)tok * 512 + (tid << 1));
                const float wm = warp_reduce_max_sm120(fmaxf(fabsf(m2.x), fabsf(m2.y)));
                if (lane == 0) s_mmax[bi][warp_id] = wm;

                const float* xb = x_in + (size_t)tok * 2048 + (tid << 3);
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                float gdot = fmaf(gw0.x, x0.x, fmaf(gw0.y, x0.y, fmaf(gw1.x, x0.z, gw1.y * x0.w)));
                gdot = fmaf(gw2.x, x1.x, fmaf(gw2.y, x1.y, fmaf(gw3.x, x1.z, fmaf(gw3.y, x1.w, gdot))));
                const float wg = warp_reduce_sum(gdot);
                if (lane == 0) s_red[bi][warp_id] = wg;
            }
            __syncthreads();

            if (tid < 32) {
                for (int bi = 0; bi < tile; ++bi) {
                    float tot_g = (tid < 8) ? s_red[bi][tid] : 0.0f;
                    tot_g = warp_reduce_sum(tot_g);
                    float max_m = (tid < 8) ? s_mmax[bi][tid] : 0.0f;
                    max_m = warp_reduce_max_sm120(max_m);
                    if (tid == 0) {
                        const float mid_sc = (max_m > 16384.0f) ? (max_m * (1.0f / 16384.0f)) : 1.0f;
                        s_inv_mid_sc[bi] = (max_m > 16384.0f) ? (16384.0f / max_m) : 1.0f;
                        s_eff_scale[bi] = sigmoid_f(tot_g) * down_ts * mid_sc;
                    }
                }
            }
            __syncthreads();

            // Stage overflow-safe FP16 sh_mid into 0-bank-conflict XOR-swizzled s_mid_u4[8][64].
            if (tid < 64) {
                const int sw_t = (tid & ~7) | ((tid & 7) ^ ((tid >> 3) & 1));
                for (int bi = 0; bi < tile; ++bi) {
                    const int tok = b0 + bi;
                    const float inv_m = s_inv_mid_sc[bi];
                    const float* mp = sh_mid + (size_t)tok * 512 + (tid << 3);
                    const float4 m0 = *reinterpret_cast<const float4*>(mp);
                    const float4 m1 = *reinterpret_cast<const float4*>(mp + 4);
                    uint4 packed;
                    __half2* hp = reinterpret_cast<__half2*>(&packed);
                    hp[0] = __floats2half2_rn(m0.x * inv_m, m0.y * inv_m);
                    hp[1] = __floats2half2_rn(m0.z * inv_m, m0.w * inv_m);
                    hp[2] = __floats2half2_rn(m1.x * inv_m, m1.y * inv_m);
                    hp[3] = __floats2half2_rn(m1.z * inv_m, m1.w * inv_m);
                    s_mid_u4[bi][sw_t] = packed;
                }
            }
            __syncthreads();

            // 1 warp = 1 output row (32 lanes x 16 weights = 512), packed __hmul2/__hfma2!
            for (int row = sub * 8 + warp_id; row < 2048; row += row_stride) {
                const uint4 raw_pair = ld_cs_u4_sm120(
                    reinterpret_cast<const uint4*>(down_u8 + (size_t)row * 256) + (lane >> 1)
                );
                const uint32_t* raw_u32 = reinterpret_cast<const uint32_t*>(&raw_pair);
                const uint32_t w_lo = ((lane & 1) == 0) ? raw_u32[0] : raw_u32[2];
                const uint32_t w_hi = ((lane & 1) == 0) ? raw_u32[1] : raw_u32[3];
                const uint2 raw_w = make_uint2(w_lo, w_hi);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw_w);

                const uint16_t sc_pair = ld_cs_u16_sm120(
                    reinterpret_cast<const uint16_t*>(down_sc + (size_t)row * 32) + (lane >> 1)
                );
                const float2 sc2 = fp8x2_to_f2(sc_pair);
                const float sc_d = ((lane & 1) == 0) ? sc2.x : sc2.y;

                // Hoist Blackwell hardware FP4->FP16x2 decode OUTSIDE `for (int bi = 0; bi < tile; ++bi)`.
                const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);

                for (int bi = 0; bi < tile; ++bi) {
                    const uint4 xr0 = s_mid_u4[bi][sw0];
                    const uint4 xr1 = s_mid_u4[bi][sw1];
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                    __half2 a = __hmul2(w0, x0[0]);
                    a = __hfma2(w1, x0[1], a);
                    a = __hfma2(w2, x0[2], a);
                    a = __hfma2(w3, x0[3], a);
                    a = __hfma2(w4, x1[0], a);
                    a = __hfma2(w5, x1[1], a);
                    a = __hfma2(w6, x1[2], a);
                    a = __hfma2(w7, x1[3], a);
                    const float2 f = __half22float2(a);
                    const float partial = (f.x + f.y) * sc_d;
                    const float sum = warp_reduce_sum(partial);
                    if (lane == 0) {
                        shared_out[(size_t)(b0 + bi) * 2048 + row] = sum * s_eff_scale[bi];
                    }
                }
            }
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// V12-A: 4 KiB SMEM-staged L2-normal direct NVFP4 MoE gate+up+SwiGLU for B = 1..=8:
//   - Stages `X_fp16[tok]` (2048 FP16) in ONLY 4 KiB swizzled SMEM `uint4 s_x[256]` (8 blocks/SM!)
//     so all 4 warps share ONE coalesced activation load instead of 4 redundant global reads!
//   - Loads weights via `ld_l2_normal_u8_v8_sm120` (32B aligned) / `ld_l2_normal_u4_sm120`
//     (`L1::no_allocate.L2::evict_normal.L2::256B`) so duplicate intra-layer experts stay resident
//     across sibling tokens inside the 36 MiB non-pinned L2 partition while pinned SSM stays safe!
//   - Seamlessly supports BOTH Grid `(128, 8, B)` AND Grid `(128, B * 8, 1)` for B = 1..=8!
// Grid: (128, 8, B) or (128, B * 8, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ topk_ids,
    const __half* __restrict__ X_fp16,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    if (blockIdx.x * 4 >= 512) return;
    __shared__ __align__(16) uint4 s_x[256]; // ONLY 4 KiB SMEM -> keeps 8 blocks/SM!

    const int slot = blockIdx.y & 7;
    const int tok = (gridDim.z > 1) ? blockIdx.z : (blockIdx.y >> 3);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    topk_ids += (size_t)tok * 8;
    X_fp16 += (size_t)tok * 2048;
    mid_out_bf += (size_t)tok * 4096;

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    // All 128 threads cooperatively stage 2048 FP16 activations into bank-conflict-free swizzled SMEM.
    {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16);
        const int u0 = tid;
        const int u1 = tid + 128;
        s_x[smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3)] = x_u4[u0];
        s_x[smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3)] = x_u4[u1];
    }
    __syncthreads();

    if (row < 512) {
        const int e = topk_ids[slot];
        const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
        const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
        const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
        const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
        const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
        const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);

        float g_acc = 0.0f;
        float u_acc = 0.0f;

        const bool aligned_32 =
            ((reinterpret_cast<uintptr_t>(gate_u8) & 31u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(up_u8) & 31u) == 0u);
        if (aligned_32) {
            const uint4x2_sm120 gr2 = ld_l2_normal_u8_v8_sm120(g_ptr + (lane << 1));
            const uint4x2_sm120 ur2 = ld_l2_normal_u8_v8_sm120(u_ptr + (lane << 1));
            const uint32_t gs32 = ld_l2_normal_u32_sm120(reinterpret_cast<const uint32_t*>(gs_ptr) + lane);
            const uint32_t us32 = ld_l2_normal_u32_sm120(reinterpret_cast<const uint32_t*>(us_ptr) + lane);
            const uint16_t gs_pair[2] = {
                static_cast<uint16_t>(gs32 & 0xFFFFu),
                static_cast<uint16_t>(gs32 >> 16),
            };
            const uint16_t us_pair[2] = {
                static_cast<uint16_t>(us32 & 0xFFFFu),
                static_cast<uint16_t>(us32 >> 16),
            };
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4& gr = (h == 0) ? gr2.lo : gr2.hi;
                const uint4& ur = (h == 0) ? ur2.lo : ur2.hi;
                const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gr);
                const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ur);
                const float2 gs = fp8x2_to_f2(gs_pair[h]);
                const float2 us = fp8x2_to_f2(us_pair[h]);
                const int c = (lane << 1) + h;
                {
                    const uint4 xr0 = s_x[smem_x_swiz_u4_sm120(c, 0)];
                    const uint4 xr1 = s_x[smem_x_swiz_u4_sm120(c, 1)];
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);

                    __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(gb[0]), x0[0]);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[1]), x0[1], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[2]), x0[2], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[3]), x0[3], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[4]), x1[0], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[5]), x1[1], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[6]), x1[2], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[7]), x1[3], a0);
                    const float2 fg = __half22float2(a0);
                    g_acc = fmaf(fg.x + fg.y, gs.x, g_acc);

                    __half2 b0 = __hmul2(decode_fp4x2_to_h2_sm120(ub[0]), x0[0]);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[1]), x0[1], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[2]), x0[2], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[3]), x0[3], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[4]), x1[0], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[5]), x1[1], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[6]), x1[2], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[7]), x1[3], b0);
                    const float2 fu = __half22float2(b0);
                    u_acc = fmaf(fu.x + fu.y, us.x, u_acc);
                }
                {
                    const uint4 xr2 = s_x[smem_x_swiz_u4_sm120(c, 2)];
                    const uint4 xr3 = s_x[smem_x_swiz_u4_sm120(c, 3)];
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);

                    __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(gb[8]),  x2[0]);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[9]),  x2[1], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[10]), x2[2], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[11]), x2[3], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[12]), x3[0], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[13]), x3[1], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[14]), x3[2], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[15]), x3[3], a1);
                    const float2 fg = __half22float2(a1);
                    g_acc = fmaf(fg.x + fg.y, gs.y, g_acc);

                    __half2 b1 = __hmul2(decode_fp4x2_to_h2_sm120(ub[8]),  x2[0]);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[9]),  x2[1], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[10]), x2[2], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[11]), x2[3], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[12]), x3[0], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[13]), x3[1], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[14]), x3[2], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[15]), x3[3], b1);
                    const float2 fu = __half22float2(b1);
                    u_acc = fmaf(fu.x + fu.y, us.y, u_acc);
                }
            }
        } else {
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int i = lane + iter * 32;
                const uint4 gr = ld_l2_normal_u4_sm120(g_ptr + i);
                const uint4 ur = ld_l2_normal_u4_sm120(u_ptr + i);
                const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gr);
                const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ur);
                const float2 gs = fp8x2_to_f2(ld_l2_normal_u16_sm120(gs_ptr + i));
                const float2 us = fp8x2_to_f2(ld_l2_normal_u16_sm120(us_ptr + i));

                {
                    const uint4 xr0 = s_x[smem_x_swiz_u4_sm120(i, 0)];
                    const uint4 xr1 = s_x[smem_x_swiz_u4_sm120(i, 1)];
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);

                    __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(gb[0]), x0[0]);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[1]), x0[1], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[2]), x0[2], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[3]), x0[3], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[4]), x1[0], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[5]), x1[1], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[6]), x1[2], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[7]), x1[3], a0);
                    const float2 fg = __half22float2(a0);
                    g_acc = fmaf(fg.x + fg.y, gs.x, g_acc);

                    __half2 b0 = __hmul2(decode_fp4x2_to_h2_sm120(ub[0]), x0[0]);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[1]), x0[1], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[2]), x0[2], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[3]), x0[3], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[4]), x1[0], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[5]), x1[1], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[6]), x1[2], b0);
                    b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[7]), x1[3], b0);
                    const float2 fu = __half22float2(b0);
                    u_acc = fmaf(fu.x + fu.y, us.x, u_acc);
                }
                {
                    const uint4 xr2 = s_x[smem_x_swiz_u4_sm120(i, 2)];
                    const uint4 xr3 = s_x[smem_x_swiz_u4_sm120(i, 3)];
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);

                    __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(gb[8]),  x2[0]);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[9]),  x2[1], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[10]), x2[2], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[11]), x2[3], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[12]), x3[0], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[13]), x3[1], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[14]), x3[2], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[15]), x3[3], a1);
                    const float2 fg = __half22float2(a1);
                    g_acc = fmaf(fg.x + fg.y, gs.y, g_acc);

                    __half2 b1 = __hmul2(decode_fp4x2_to_h2_sm120(ub[8]),  x2[0]);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[9]),  x2[1], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[10]), x2[2], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[11]), x2[3], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[12]), x3[0], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[13]), x3[1], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[14]), x3[2], b1);
                    b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[15]), x3[3], b1);
                    const float2 fu = __half22float2(b1);
                    u_acc = fmaf(fu.x + fu.y, us.y, u_acc);
                }
            }
        }

        const float g_sum = warp_reduce_sum(g_acc) * gate_ts[e];
        const float u_sum = warp_reduce_sum(u_acc) * up_ts[e];
        if (lane == 0) {
            mid_out_bf[(size_t)slot * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
        }
    };
}

// V12-A: L2-normal zero-atomic NVFP4 MoE down_reduce for B = 2..=8:
//   - Hoists constant `s_fp4_bf16_lut[256]` init ABOVE `pdl_wait_primary()` so LUT init overlaps `gate_up`!
//   - Loads down weights via 32B-aligned `ld_l2_normal_u8_v8_sm120` (8 threads/expert x 4 experts/iter x 2 iters)
//     with `ld_l2_normal_u4_sm120` fallback (`L1::no_allocate.L2::evict_normal.L2::256B`) so duplicate
//     intra-layer experts stay resident across sibling tokens inside the 36 MiB non-pinned L2 partition!
// Grid: (512, B, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_down_reduce_l2_batched_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    float* __restrict__ out
) {
    const int tok = blockIdx.y; // 0..B-1
    topk_ids += (size_t)tok * 8;
    topk_weights += (size_t)tok * 8;
    mid_in_bf += (size_t)tok * 4096;
    shared_out += (size_t)tok * 2048;
    if (shared_gate != nullptr) {
        shared_gate += tok;
    }
    out += (size_t)tok * 2048;

    __shared__ __nv_bfloat162 s_fp4_bf16_lut[256]; // 1 KiB SMEM LUT -> 1-instruction LDS.32 decode!
    __shared__ int32_t s_ids[8];
    __shared__ float s_rw[8];
    __shared__ float s_sg;
    // V13: 8 KiB SMEM-staged mid [8, 512] bf16 (one coalesced global read per block instead of one
    // per warp: 16 MiB -> 4 MiB of L1/L2 traffic per token), XOR-swizzled for conflict-free LDS.128.
    __shared__ __align__(16) uint4 s_mid[512];

    // V10-P2: Hoist constant LUT initialization ABOVE pdl_wait_primary() to overlap with gate_up epilogue!
    s_fp4_bf16_lut[threadIdx.x] =
        decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(threadIdx.x));
    s_fp4_bf16_lut[threadIdx.x + 128] =
        decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(threadIdx.x + 128));

    pdl_wait_primary();

    if (threadIdx.x < 8) {
        const int e = topk_ids[threadIdx.x];
        s_ids[threadIdx.x] = e;
        s_rw[threadIdx.x] = topk_weights[threadIdx.x] * down_ts[e];
    }
    if (threadIdx.x == 8) {
        s_sg = (shared_gate != nullptr) ? sigmoid_f(shared_gate[0]) : 1.0f;
    }
    {
        const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid_in_bf);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int chunk = threadIdx.x + (i << 7);
            s_mid[mid_swz_v13_sm120(chunk)] = mid_u4[chunk];
        }
    }
    __syncthreads();
    // V13: early PDL trigger: all global activation reads are done; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= 2048) return;

    float total_acc = 0.0f;

    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(down_u8) & 31u) == 0u);
    if (aligned_32) {
        const int quad = lane >> 3;  // 0..3 (4 experts per iter)
        const int qlane = lane & 7;  // 0..7 (8 threads x 32B = 256B = full 512-weight row!)
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int slot = pair * 4 + quad;
            const int e = s_ids[slot];
            const float rw = s_rw[slot];

            const size_t row_off_u8 = ((size_t)e * 2048 + row) * 256;
            const size_t row_off_sc = ((size_t)e * 2048 + row) * 32;
            const uint4x2_sm120 raw2 = ld_l2_normal_u8_v8_sm120(
                reinterpret_cast<const uint4*>(down_u8 + row_off_u8) + (qlane << 1)
            );
            const uint32_t sc32 = ld_l2_normal_u32_sm120(
                reinterpret_cast<const uint32_t*>(down_sc + row_off_sc) + qlane
            );
            const uint16_t sc_pair[2] = {
                static_cast<uint16_t>(sc32 & 0xFFFFu),
                static_cast<uint16_t>(sc32 >> 16),
            };

            float v_pair = 0.0f;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint4& raw = (h == 0) ? raw2.lo : raw2.hi;
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(sc_pair[h]);
                const int mc = (slot << 6) + (qlane << 3) + (h << 2);
                {
                    const uint4 mr0 = s_mid[mid_swz_v13_sm120(mc)];
                    const uint4 mr1 = s_mid[mid_swz_v13_sm120(mc + 1)];
                    const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
                    const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
                    __nv_bfloat162 a0 = __hmul2(s_fp4_bf16_lut[bytes[0]], m0[0]);
                    a0 = __hfma2(s_fp4_bf16_lut[bytes[1]], m0[1], a0);
                    a0 = __hfma2(s_fp4_bf16_lut[bytes[2]], m0[2], a0);
                    a0 = __hfma2(s_fp4_bf16_lut[bytes[3]], m0[3], a0);
                    a0 = __hfma2(s_fp4_bf16_lut[bytes[4]], m1[0], a0);
                    a0 = __hfma2(s_fp4_bf16_lut[bytes[5]], m1[1], a0);
                    a0 = __hfma2(s_fp4_bf16_lut[bytes[6]], m1[2], a0);
                    a0 = __hfma2(s_fp4_bf16_lut[bytes[7]], m1[3], a0);
                    const float2 f0 = __bfloat1622float2(a0);
                    v_pair = fmaf(f0.x + f0.y, sc.x, v_pair);
                }
                {
                    const uint4 mr2 = s_mid[mid_swz_v13_sm120(mc + 2)];
                    const uint4 mr3 = s_mid[mid_swz_v13_sm120(mc + 3)];
                    const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
                    const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);
                    __nv_bfloat162 a1 = __hmul2(s_fp4_bf16_lut[bytes[8]],  m2[0]);
                    a1 = __hfma2(s_fp4_bf16_lut[bytes[9]],  m2[1], a1);
                    a1 = __hfma2(s_fp4_bf16_lut[bytes[10]], m2[2], a1);
                    a1 = __hfma2(s_fp4_bf16_lut[bytes[11]], m2[3], a1);
                    a1 = __hfma2(s_fp4_bf16_lut[bytes[12]], m3[0], a1);
                    a1 = __hfma2(s_fp4_bf16_lut[bytes[13]], m3[1], a1);
                    a1 = __hfma2(s_fp4_bf16_lut[bytes[14]], m3[2], a1);
                    a1 = __hfma2(s_fp4_bf16_lut[bytes[15]], m3[3], a1);
                    const float2 f1 = __bfloat1622float2(a1);
                    v_pair = fmaf(f1.x + f1.y, sc.y, v_pair);
                }
            }

            total_acc = fmaf(v_pair, rw, total_acc);
        }
    } else {
        const int half = lane >> 4;  // 0 or 1
        const int hlane = lane & 15; // 0..15
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int slot = pair * 2 + half;
            const int e = s_ids[slot];
            const float rw = s_rw[slot];

            const size_t row_off_u8 = ((size_t)e * 2048 + row) * 256;
            const size_t row_off_sc = ((size_t)e * 2048 + row) * 32;
            const uint4 raw = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + row_off_u8) + hlane);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            const float2 sc = fp8x2_to_f2(
                ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + row_off_sc) + hlane)
            );

            const int mc = (slot << 6) + (hlane << 2);
            float v;
            {
                const uint4 mr0 = s_mid[mid_swz_v13_sm120(mc)];
                const uint4 mr1 = s_mid[mid_swz_v13_sm120(mc + 1)];
                const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
                const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
                __nv_bfloat162 a0 = __hmul2(s_fp4_bf16_lut[bytes[0]], m0[0]);
                a0 = __hfma2(s_fp4_bf16_lut[bytes[1]], m0[1], a0);
                a0 = __hfma2(s_fp4_bf16_lut[bytes[2]], m0[2], a0);
                a0 = __hfma2(s_fp4_bf16_lut[bytes[3]], m0[3], a0);
                a0 = __hfma2(s_fp4_bf16_lut[bytes[4]], m1[0], a0);
                a0 = __hfma2(s_fp4_bf16_lut[bytes[5]], m1[1], a0);
                a0 = __hfma2(s_fp4_bf16_lut[bytes[6]], m1[2], a0);
                a0 = __hfma2(s_fp4_bf16_lut[bytes[7]], m1[3], a0);
                const float2 f0 = __bfloat1622float2(a0);
                v = (f0.x + f0.y) * sc.x;
            }
            {
                const uint4 mr2 = s_mid[mid_swz_v13_sm120(mc + 2)];
                const uint4 mr3 = s_mid[mid_swz_v13_sm120(mc + 3)];
                const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
                const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);
                __nv_bfloat162 a1 = __hmul2(s_fp4_bf16_lut[bytes[8]],  m2[0]);
                a1 = __hfma2(s_fp4_bf16_lut[bytes[9]],  m2[1], a1);
                a1 = __hfma2(s_fp4_bf16_lut[bytes[10]], m2[2], a1);
                a1 = __hfma2(s_fp4_bf16_lut[bytes[11]], m2[3], a1);
                a1 = __hfma2(s_fp4_bf16_lut[bytes[12]], m3[0], a1);
                a1 = __hfma2(s_fp4_bf16_lut[bytes[13]], m3[1], a1);
                a1 = __hfma2(s_fp4_bf16_lut[bytes[14]], m3[2], a1);
                a1 = __hfma2(s_fp4_bf16_lut[bytes[15]], m3[3], a1);
                const float2 f1 = __bfloat1622float2(a1);
                v = fmaf(f1.x + f1.y, sc.y, v);
            }

            total_acc = fmaf(v, rw, total_acc);
        }
    }

    const float sum = warp_reduce_sum(total_acc);
    if (lane == 0) {
        out[row] = fmaf(s_sg, shared_out[row], sum);
    }
}

// V10-P2: FP16x grouped NVFP4 MoE gate+up+SwiGLU for ALL B = 2..=8:
//   - Reads pre-converted `X_fp16 [B, 2048]` directly with packed `__hfma2`!
//   - Tiles 1..=8 tokens per active expert in ONE weight read via `ld_cs_u8_v8_sm120` / `ld_cs_u4_sm120`
//     (`L1::no_allocate.L2::evict_first.L2::256B`, max 8 `__half2` weight regs -> 0 register spills!).
// Grid: (128, max_active, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ active_experts,
    const __half* __restrict__ X_fp16,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    pdl_wait_primary();

    const int act_idx = blockIdx.y;
    if (act_idx >= active_experts[256]) return;

    const int e = active_experts[act_idx];
    const int start = expert_offsets[e];
    const int cnt = expert_counts[e];
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= 512 || cnt <= 0) return;

    __shared__ float s_gsum[4][8];

    const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
    const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);
    const float gts = gate_ts[e];
    const float uts = up_ts[e];
    const bool gate_aligned_32 = ((reinterpret_cast<uintptr_t>(gate_u8) & 31u) == 0u);
    const bool up_aligned_32 = ((reinterpret_cast<uintptr_t>(up_u8) & 31u) == 0u);

    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int tile = min(8, cnt - t0);
        int ts_id[8];
        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            ts_id[ti] = (ti < tile) ? sorted_tok_slot[start + t0 + ti] : 0;
        }

        float acc[8];

        // Pass A: Gate weights (read ONCE across 1..=8 tokens, 32B streaming ld_cs_u8_v8_sm120!).
        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ti] = 0.0f;
        uint4x2_sm120 g_raw2;
        uint16_t g_sc_pair[2];
        if (gate_aligned_32) {
            g_raw2 = ld_cs_u8_v8_sm120(g_ptr + (lane << 1));
            const uint32_t g_sc32 = ld_cs_u32_sm120(reinterpret_cast<const uint32_t*>(gs_ptr) + lane);
            g_sc_pair[0] = static_cast<uint16_t>(g_sc32 & 0xFFFFu);
            g_sc_pair[1] = static_cast<uint16_t>(g_sc32 >> 16);
        } else {
            g_raw2.lo = ld_cs_u4_sm120(g_ptr + (lane << 1));
            g_raw2.hi = ld_cs_u4_sm120(g_ptr + (lane << 1) + 1);
            g_sc_pair[0] = ld_cs_u16_sm120(gs_ptr + (lane << 1));
            g_sc_pair[1] = ld_cs_u16_sm120(gs_ptr + (lane << 1) + 1);
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = (lane << 1) + h;
            const int k_base = i << 5;
            const uint4& gr = (h == 0) ? g_raw2.lo : g_raw2.hi;
            const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gr);
            const float2 gs = fp8x2_to_f2(g_sc_pair[h]);

            {
                const __half2 w0 = decode_fp4x2_to_h2_sm120(gb[0]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(gb[1]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(gb[2]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(gb[3]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(gb[4]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(gb[5]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(gb[6]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(gb[7]);
                for (int ti = 0; ti < tile; ++ti) {
                    const __half* xh = X_fp16 + (size_t)(ts_id[ti] >> 3) * 2048 + k_base;
                    const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
                    const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                    __half2 a0 = __hmul2(w0, x0[0]);
                    a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                    a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                    a0 = __hfma2(w7, x1[3], a0);
                    const float2 f0 = __half22float2(a0);
                    acc[ti] = fmaf(f0.x + f0.y, gs.x, acc[ti]);
                }
            }
            {
                const __half2 w0 = decode_fp4x2_to_h2_sm120(gb[8]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(gb[9]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(gb[10]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(gb[11]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(gb[12]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(gb[13]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(gb[14]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(gb[15]);
                for (int ti = 0; ti < tile; ++ti) {
                    const __half* xh = X_fp16 + (size_t)(ts_id[ti] >> 3) * 2048 + k_base + 16;
                    const uint4 xr2 = *reinterpret_cast<const uint4*>(xh);
                    const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 8);
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                    __half2 a1 = __hmul2(w0, x2[0]);
                    a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                    a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                    a1 = __hfma2(w7, x3[3], a1);
                    const float2 f1 = __half22float2(a1);
                    acc[ti] = fmaf(f1.x + f1.y, gs.y, acc[ti]);
                }
            }
        }
        for (int ti = 0; ti < tile; ++ti) {
            const float g_sum = warp_reduce_sum(acc[ti]) * gts;
            if (lane == 0) s_gsum[warp_id][ti] = g_sum;
        }

        // Pass B: Up weights (reuses same `acc[8]` registers + 32B streaming ld_cs_u8_v8_sm120!).
        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ti] = 0.0f;
        uint4x2_sm120 u_raw2;
        uint16_t u_sc_pair[2];
        if (up_aligned_32) {
            u_raw2 = ld_cs_u8_v8_sm120(u_ptr + (lane << 1));
            const uint32_t u_sc32 = ld_cs_u32_sm120(reinterpret_cast<const uint32_t*>(us_ptr) + lane);
            u_sc_pair[0] = static_cast<uint16_t>(u_sc32 & 0xFFFFu);
            u_sc_pair[1] = static_cast<uint16_t>(u_sc32 >> 16);
        } else {
            u_raw2.lo = ld_cs_u4_sm120(u_ptr + (lane << 1));
            u_raw2.hi = ld_cs_u4_sm120(u_ptr + (lane << 1) + 1);
            u_sc_pair[0] = ld_cs_u16_sm120(us_ptr + (lane << 1));
            u_sc_pair[1] = ld_cs_u16_sm120(us_ptr + (lane << 1) + 1);
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = (lane << 1) + h;
            const int k_base = i << 5;
            const uint4& ur = (h == 0) ? u_raw2.lo : u_raw2.hi;
            const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ur);
            const float2 us = fp8x2_to_f2(u_sc_pair[h]);

            {
                const __half2 w0 = decode_fp4x2_to_h2_sm120(ub[0]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(ub[1]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(ub[2]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(ub[3]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(ub[4]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(ub[5]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(ub[6]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(ub[7]);
                for (int ti = 0; ti < tile; ++ti) {
                    const __half* xh = X_fp16 + (size_t)(ts_id[ti] >> 3) * 2048 + k_base;
                    const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
                    const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                    __half2 a0 = __hmul2(w0, x0[0]);
                    a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                    a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                    a0 = __hfma2(w7, x1[3], a0);
                    const float2 f0 = __half22float2(a0);
                    acc[ti] = fmaf(f0.x + f0.y, us.x, acc[ti]);
                }
            }
            {
                const __half2 w0 = decode_fp4x2_to_h2_sm120(ub[8]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(ub[9]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(ub[10]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(ub[11]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(ub[12]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(ub[13]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(ub[14]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(ub[15]);
                for (int ti = 0; ti < tile; ++ti) {
                    const __half* xh = X_fp16 + (size_t)(ts_id[ti] >> 3) * 2048 + k_base + 16;
                    const uint4 xr2 = *reinterpret_cast<const uint4*>(xh);
                    const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 8);
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                    __half2 a1 = __hmul2(w0, x2[0]);
                    a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                    a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                    a1 = __hfma2(w7, x3[3], a1);
                    const float2 f1 = __half22float2(a1);
                    acc[ti] = fmaf(f1.x + f1.y, us.y, acc[ti]);
                }
            }
        }
        for (int ti = 0; ti < tile; ++ti) {
            const float u_sum = warp_reduce_sum(acc[ti]) * uts;
            if (lane == 0) {
                mid_out_bf[(size_t)ts_id[ti] * 512 + row] =
                    __float2bfloat16(silu_f(s_gsum[warp_id][ti]) * u_sum);
            }
        }
    }
    pdl_launch_dependents();
}

// V7-P2: Grouped NVFP4 MoE down_proj + reduce for B = 5..=8:
//   - 4 rows/block (4 warps = 128 threads/block) -> Grid: (512, max_active, 1)!
//   - Two half-warps per row process even/odd tokens in parallel with exact half-warp mask
//     `0x0000ffffu` / `0xffff0000u` (deadlock-free for any cnt >= 1!).
//   - Decodes 16-byte NVFP4 weights in two 8-byte BF16x2 halves (immune to >65504 SwiGLU spikes,
//     max 8 BF16x2 weight regs -> 0 register spills!).
// Grid: (512, max_active, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_down_reduce_grouped_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ active_experts,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    float* __restrict__ out
) {
    pdl_wait_primary();

    const int act_idx = blockIdx.y;
    if (act_idx >= active_experts[256]) return;

    const int e = active_experts[act_idx];
    const int start = expert_offsets[e];
    const int cnt = expert_counts[e];
    const int warp_id = threadIdx.x >> 5; // 0..3 (4 rows/block)
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;           // 0 or 1
    const int hlane = lane & 15;          // 0..15 (16 * 32 = 512 K)
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= 2048 || cnt <= 0) return;

    const unsigned half_mask = (half == 0) ? 0x0000ffffu : 0xffff0000u;
    const size_t row_off_u8 = ((size_t)e * 2048 + row) * 256;
    const size_t row_off_sc = ((size_t)e * 2048 + row) * 32;
    const uint4 raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + row_off_u8) + hlane);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(down_sc + row_off_sc) + hlane
    ));
    const float dts = down_ts[e];

    for (int ti = half; ti < cnt; ti += 2) {
        const int ts_id = sorted_tok_slot[start + ti];
        const int b = ts_id >> 3;
        const float rw = topk_weights[ts_id] * dts;
        const __nv_bfloat16* mh = mid_in_bf + (size_t)ts_id * 512 + (hlane << 5);

        float v;
        {
            const uint4 mr0 = *reinterpret_cast<const uint4*>(mh);
            const uint4 mr1 = *reinterpret_cast<const uint4*>(mh + 8);
            const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
            const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
            __nv_bfloat162 a0 = __hmul2(decode_fp4x2_to_bf16x2_sm120(bytes[0]), m0[0]);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[1]), m0[1], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[2]), m0[2], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[3]), m0[3], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[4]), m1[0], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[5]), m1[1], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[6]), m1[2], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[7]), m1[3], a0);
            const float2 f0 = __bfloat1622float2(a0);
            v = (f0.x + f0.y) * sc.x;
        }
        {
            const uint4 mr2 = *reinterpret_cast<const uint4*>(mh + 16);
            const uint4 mr3 = *reinterpret_cast<const uint4*>(mh + 24);
            const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
            const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);
            __nv_bfloat162 a1 = __hmul2(decode_fp4x2_to_bf16x2_sm120(bytes[8]),  m2[0]);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[9]),  m2[1], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[10]), m2[2], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[11]), m2[3], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[12]), m3[0], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[13]), m3[1], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[14]), m3[2], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[15]), m3[3], a1);
            const float2 f1 = __bfloat1622float2(a1);
            v = fmaf(f1.x + f1.y, sc.y, v);
        }

        v += __shfl_down_sync(half_mask, v, 8);
        v += __shfl_down_sync(half_mask, v, 4);
        v += __shfl_down_sync(half_mask, v, 2);
        v += __shfl_down_sync(half_mask, v, 1);
        if (hlane == 0) {
            atomicAdd(&out[(size_t)b * 2048 + row], v * rw);
        }
    }
    pdl_launch_dependents();
}

// V7-P3: L2-resident shortlist lm_head + fused Stage-1 argmax (persistent 256-block grid):
//   - Uses normal L2-cacheable uint4/uint16_t loads so 49,152 shortlist rows (56.6 MB) stay
//     100% resident in RTX 5090's 66 MiB unpinned L2 across chained MTP drafts!
//   - Tracks per-warp (best_val, best_row) in registers, reduces across 4 warps in SMEM, and
//     writes ONLY `partial_vals[blockIdx.x]` and `partial_ids[blockIdx.x]` (256 elems -> feeds
//     existing `gpu_argmax_batch_vocab_reduce` directly; ZERO 1 MB logits write!).
// Grid: (256, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gemv_nvfp4_lmhead_shortlist_argmax_b1_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,        // [K]
    const int32_t* __restrict__ shortlist_ids,// [N_short]
    int N_short,
    int K,
    float* __restrict__ partial_vals,         // [gridDim.x] (e.g. [256])
    int32_t* __restrict__ partial_ids         // [gridDim.x] (e.g. [256])
) {
    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const float neg_inf = -__int_as_float(0x7f800000);

    pdl_wait_primary();

    float best_v = neg_inf;
    int32_t best_row = 0x7fffffff;

    const int scales_per_row = K >> 4;
    const int k_vec = K >> 5;
    const int row_bytes = K >> 1;
    const int stride = gridDim.x * 4;

    for (int idx = blockIdx.x * 4 + warp_id; idx < N_short; idx += stride) {
        const int32_t row = shortlist_ids[idx];
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * row_bytes);
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

        float acc = 0.0f;
        if (K == 2048) {
            // Normal L2-cacheable loads keep shortlist rows hot in RTX 5090's 96 MiB L2!
            const uint4 raw0 = w_row[lane];
            const uint4 raw1 = w_row[lane + 32];
            const uint16_t sc_raw0 = s_row[lane];
            const uint16_t sc_raw1 = s_row[lane + 32];

            const uint8_t* b0 = reinterpret_cast<const uint8_t*>(&raw0);
            const float2 sc0 = fp8x2_to_f2(sc_raw0);
            const __half* xh0 = X_fp16 + (lane << 5);
            const float g00 = dot16_fp4_fp16x_h2_sm120(b0, xh0);
            const float g01 = dot16_fp4_fp16x_h2_sm120(b0 + 8, xh0 + 16);
            acc = fmaf(g00, sc0.x, g01 * sc0.y);

            const uint8_t* b1 = reinterpret_cast<const uint8_t*>(&raw1);
            const float2 sc1 = fp8x2_to_f2(sc_raw1);
            const __half* xh1 = X_fp16 + ((lane + 32) << 5);
            const float g10 = dot16_fp4_fp16x_h2_sm120(b1, xh1);
            const float g11 = dot16_fp4_fp16x_h2_sm120(b1 + 8, xh1 + 16);
            acc = fmaf(g10, sc1.x, fmaf(g11, sc1.y, acc));
        } else {
            for (int i = lane; i < k_vec; i += 32) {
                const uint4 raw = w_row[i];
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(s_row[i]);
                const __half* xh = X_fp16 + (i << 5);
                const float g0 = dot16_fp4_fp16x_h2_sm120(bytes, xh);
                const float g1 = dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16);
                acc = fmaf(g0, sc.x, fmaf(g1, sc.y, acc));
            }
        }

        const float val = warp_reduce_sum(acc) * tensor_scale;
        if (lane == 0) {
            argmax_update_sm120(best_v, best_row, val, row);
        }
    }

    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0) {
        s_v[warp_id] = best_v;
        s_i[warp_id] = best_row;
    }
    __syncthreads();

    if (tid < 32) {
        float wv = (tid < 4) ? s_v[tid] : neg_inf;
        int32_t wi = (tid < 4) ? s_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
            argmax_update_sm120(wv, wi, ov, oi);
        }
        if (tid == 0) {
            partial_vals[blockIdx.x] = wv;
            partial_ids[blockIdx.x] = wi;
        }
    }
    pdl_launch_dependents();
}

// Helper computing NVFP4 dot product for `B_CONST` tokens into register array `out_vals[B_CONST]`
// (zero-SMEM for B_CONST=1, 2) for in-register conv1d + SiLU fusion.
template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_vals_nosmem(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    int N,
    int K,
    int row,
    int lane,
    float (&out_vals)[B_CONST]
) {
    if (row >= N) return;

    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((K & 63) == 0);
    if (aligned_32) {
        const int k_vec2 = K >> 6;
        const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
        #pragma unroll 1
        for (int i = lane; i < k_vec2; i += 32) {
            const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (i << 1));
            const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), X_fp16, K, i << 6, acc
            );
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), X_fp16, K, (i << 6) + 32, acc
            );
        }
    } else {
        const int k_vec = K >> 5;
        #pragma unroll 1
        for (int i = lane; i < k_vec; i += 32) {
            const uint4 raw = ld_cs_u4_sm120(w_row + i);
            const uint16_t sc_raw = ld_cs_u16_sm120(s_row + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(raw, sc_raw, X_fp16, K, i << 5, acc);
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        out_vals[bi] = warp_reduce_sum(acc[bi]) * tensor_scale;
    }
}

// V7-P5: Fused 4-way GDN input projection + 4-tap depthwise conv1d + SiLU + optional zero-rollback
// conv_ckpt in ONE launch across B = 1..=8 (eliminates 30 standalone `gdn_conv1d_silu_8192` launches!).
//   - For `blk < qkv_blocks`: `lane == 0` holds raw `Y_qkv[t, row]` right in registers, runs
//     exact 4-tap depthwise conv1d + SiLU, writes `conv_ckpt_base` for `t < B - 1` (if non-null),
//     updates rolling `conv_state [N_qkv, 3]`, and stores activated `Y_qkv`!
//   - Also uses bank-conflict-free 16 KiB SMEM staging for `tile = 3, 4` across `B = 1..=8`.
// Grid: ((N_qkv + 3) / 4 + (N_z + 3) / 4 + N_a + N_b, 1, 1) [= (3136, 1, 1)], Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_gdn_in_proj_4way_conv_sm120(
    const uint8_t* __restrict__ W_qkv_u8,
    const uint8_t* __restrict__ W_qkv_scale,
    float qkv_tensor_scale,
    const uint8_t* __restrict__ W_z_u8,
    const uint8_t* __restrict__ W_z_scale,
    float z_tensor_scale,
    const __nv_bfloat16* __restrict__ W_a_bf16,
    const __nv_bfloat16* __restrict__ W_b_bf16,
    const __nv_bfloat16* __restrict__ conv_w, // [N_qkv, 4] bf16
    float* __restrict__ conv_state,           // [N_qkv, 3] f32 (updated IN-PLACE)
    float* __restrict__ conv_ckpt_base,       // [B-1][conv_ckpt_slot_stride_elems] f32 (nullable)
    size_t conv_ckpt_slot_stride_elems,
    const __half* __restrict__ X_fp16,        // [B, K]
    const float* __restrict__ X_f32,          // [B, K]
    float* __restrict__ Y_qkv,                // [B, N_qkv] activated silu(conv1d(qkv))
    float* __restrict__ Y_z,                  // [B, N_z]
    float* __restrict__ Y_a,                  // [B, N_a]
    float* __restrict__ Y_b,                  // [B, N_b]
    int N_qkv,
    int N_z,
    int N_a,
    int N_b,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int qkv_blocks = (N_qkv + 3) >> 2;
    const int z_blocks = (N_z + 3) >> 2;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + N_a;
    const int total_blocks = b_start + N_b;
    if (blk >= total_blocks || B <= 0) return;

    __shared__ __align__(16) uint4 s_x[4][256];
    __shared__ float s_red[4][4];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_primary();

    if (blk < qkv_blocks) {
        const int row = blk * 4 + warp_id;

        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        const size_t st_off = (size_t)row * 3;
        if (lane == 0 && row < N_qkv) {
            const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)row * 4);
            const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
            const float2 w01 = __bfloat1622float2(cw2[0]);
            const float2 w23 = __bfloat1622float2(cw2[1]);
            w0 = w01.x; w1 = w01.y; w2 = w23.x; w3 = w23.y;
            s0 = conv_state[st_off];
            s1 = conv_state[st_off + 1];
            s2 = conv_state[st_off + 2];
        }

        for (int b0 = 0; b0 < B; b0 += 4) {
            const int tile = min(4, B - b0);
            const __half* x_tile = X_fp16 + (size_t)b0 * K;
            float qkv_vals[4];

            if (tile == 1) {
                float v1[1];
                gemv_nvfp4_fp16x_constb_vals_nosmem<1>(
                    W_qkv_u8, W_qkv_scale, qkv_tensor_scale, x_tile, N_qkv, K, row, lane, v1
                );
                qkv_vals[0] = v1[0];
            } else if (tile == 2) {
                float v2[2];
                gemv_nvfp4_fp16x_constb_vals_nosmem<2>(
                    W_qkv_u8, W_qkv_scale, qkv_tensor_scale, x_tile, N_qkv, K, row, lane, v2
                );
                qkv_vals[0] = v2[0];
                qkv_vals[1] = v2[1];
            } else if (tile == 3) {
                float v3[3];
                gemv_nvfp4_fp16x_constb_impl_smem_vals<3, 4>(
                    W_qkv_u8, W_qkv_scale, qkv_tensor_scale, x_tile, N_qkv, K, row, tid, lane, s_x, v3
                );
                qkv_vals[0] = v3[0];
                qkv_vals[1] = v3[1];
                qkv_vals[2] = v3[2];
            } else {
                gemv_nvfp4_fp16x_constb_impl_smem_vals<4, 4>(
                    W_qkv_u8, W_qkv_scale, qkv_tensor_scale, x_tile, N_qkv, K, row, tid, lane, s_x, qkv_vals
                );
            }

            if (lane == 0 && row < N_qkv) {
                for (int bi = 0; bi < tile; ++bi) {
                    const int t = b0 + bi;
                    const float cur = qkv_vals[bi];
                    const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
                    s0 = s1;
                    s1 = s2;
                    s2 = cur;
                    if (conv_ckpt_base != nullptr && t < B - 1) {
                        float* ckpt =
                            conv_ckpt_base + (size_t)t * conv_ckpt_slot_stride_elems + st_off;
                        ckpt[0] = s0;
                        ckpt[1] = s1;
                        ckpt[2] = s2;
                    }
                    Y_qkv[(size_t)t * N_qkv + row] = silu_f(y);
                }
            }
        }

        if (lane == 0 && row < N_qkv) {
            conv_state[st_off]     = s0;
            conv_state[st_off + 1] = s1;
            conv_state[st_off + 2] = s2;
        }
    } else if (blk < a_start) {
        const int row = (blk - qkv_blocks) * 4 + warp_id;
        gemv_nvfp4_fp16x_dispatch_b_sm120<4>(
            W_z_u8, W_z_scale, z_tensor_scale, X_fp16, Y_z, N_z, K, B, row, tid, lane, s_x
        );
    } else if (blk < b_start) {
        const int row = blk - a_start;
        gemv_bf16_1row_block128_dispatch(W_a_bf16, X_f32, Y_a, N_a, K, B, row, tid, s_red);
    } else {
        const int row = blk - b_start;
        gemv_bf16_1row_block128_dispatch(W_b_bf16, X_f32, Y_b, N_b, K, B, row, tid, s_red);
    }

    pdl_launch_dependents();
}

// V7-P5: Multi-split batched FP8 Full Attention decode/MTP verify (B = 1..=8) with device-resident
// `d_seq_pos` and optional dual FP16 output when `num_splits == 1`:
//   - Causal bound per token `tok = blockIdx.z`: `tok_kv_len = (*d_seq_pos) + 1 + tok`
//     (matches `fused_full_attn_decode_fp8_d256_devpos` 100% bit-for-bit at B = 1!).
//   - Saturates all 170 SMs on long sequences across B = 1..=8 via `num_splits = gridDim.y`!
// Grid: (16, num_splits, B), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_full_attn_decode_fp8_d256_batched_devpos(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32 (used when gridDim.y == 1)
    __half* __restrict__ out_fp16,          // [B, 16, 256] fp16 (nullable, used when gridDim.y == 1)
    float* __restrict__ partial_out,        // [B, 16, num_splits, 256] f32 (used when gridDim.y > 1)
    float* __restrict__ partial_m,          // [B, 16, num_splits] f32
    float* __restrict__ partial_l,          // [B, 16, num_splits] f32
    const int32_t* __restrict__ d_seq_pos,  // [1] device-resident start_pos
    int B
) {
    const int qh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int tok = blockIdx.z;
    if (qh >= 16 || tok >= B) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int kvh = qh >> 3;

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][264];

    pdl_wait_primary();

    const int tok_kv_len = (*d_seq_pos) + 1 + tok;
    const int kp_start = (int)(((int64_t)tok_kv_len * split_id) / num_splits);
    const int kp_end   = (int)(((int64_t)tok_kv_len * (split_id + 1)) / num_splits);

    const int d_base = lane << 3;
    const float* q_head = q_rot + (size_t)tok * 4096 + qh * 256 + d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_head);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + 4);

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = kp_start + warp_id; kp < kp_end; kp += 8) {
        const size_t kv_base = (size_t)kp * 512 + kvh * 256 + d_base;
        const uint2 kraw = *reinterpret_cast<const uint2*>(k_cache_fp8 + kv_base);
        const uint16_t* kp2 = reinterpret_cast<const uint16_t*>(&kraw);
        const float2 k0 = fp8x2_to_f2(kp2[0]);
        const float2 k1 = fp8x2_to_f2(kp2[1]);
        const float2 k2 = fp8x2_to_f2(kp2[2]);
        const float2 k3 = fp8x2_to_f2(kp2[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        const float k_sc = k_scales[(size_t)kp * 2 + kvh];
        const float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0) * k_sc;

        const float new_max = (l_sum > 0.0f) ? fmaxf(m_max, score) : score;
        const float exp_old = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
        const float exp_cur = __expf(score - new_max);
        const float ev = exp_cur * v_scales[(size_t)kp * 2 + kvh];

        const uint2 vraw = *reinterpret_cast<const uint2*>(v_cache_fp8 + kv_base);
        const uint16_t* vp2 = reinterpret_cast<const uint16_t*>(&vraw);
        const float2 v0 = fp8x2_to_f2(vp2[0]);
        const float2 v1 = fp8x2_to_f2(vp2[1]);
        const float2 v2 = fp8x2_to_f2(vp2[2]);
        const float2 v3 = fp8x2_to_f2(vp2[3]);

        o0 = fmaf(ev, v0.x, o0 * exp_old);
        o1 = fmaf(ev, v0.y, o1 * exp_old);
        o2 = fmaf(ev, v1.x, o2 * exp_old);
        o3 = fmaf(ev, v1.y, o3 * exp_old);
        o4 = fmaf(ev, v2.x, o4 * exp_old);
        o5 = fmaf(ev, v2.y, o5 * exp_old);
        o6 = fmaf(ev, v3.x, o6 * exp_old);
        o7 = fmaf(ev, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    s_wo[warp_id][d_base]     = o0;
    s_wo[warp_id][d_base + 1] = o1;
    s_wo[warp_id][d_base + 2] = o2;
    s_wo[warp_id][d_base + 3] = o3;
    s_wo[warp_id][d_base + 4] = o4;
    s_wo[warp_id][d_base + 5] = o5;
    s_wo[warp_id][d_base + 6] = o6;
    s_wo[warp_id][d_base + 7] = o7;
    __syncthreads();

    float g_max = -3.402823466e+38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wl[w] > 0.0f) g_max = fmaxf(g_max, s_wm[w]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][tid], scale_w, g_o);
    }

    if (num_splits == 1) {
        const size_t out_idx = (size_t)tok * 4096 + qh * 256 + tid;
        const float val = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
        out[out_idx] = val;
        if (out_fp16 != nullptr) {
            out_fp16[out_idx] = __float2half_rn(val);
        }
    } else {
        const size_t head_slot = ((size_t)tok * 16 + qh) * num_splits + split_id;
        partial_out[head_slot * 256 + tid] = g_o;
        if (tid == 0) {
            partial_m[head_slot] = g_max;
            partial_l[head_slot] = g_l;
        }
    }
    pdl_launch_dependents();
}

// V7-P5: Dual-output Split-KV online-softmax merger writing BOTH F32 `out` and optional FP16
// `out_fp16` across B = 1..=8 (eliminates 10 standalone `f32_to_fp16_vec` launches/step!).
// Grid: (16, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void full_attn_splitkv_reduce_fp16_d256(
    const float* __restrict__ partial_out, // [B, 16, num_splits, 256] f32
    const float* __restrict__ partial_m,   // [B, 16, num_splits] f32
    const float* __restrict__ partial_l,   // [B, 16, num_splits] f32
    const float* __restrict__ gate_in,     // [B, 16, 256] f32
    float* __restrict__ out,               // [B, 16, 256] f32
    __half* __restrict__ out_fp16,         // [B, 16, 256] fp16 (nullable)
    int num_splits,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (qh >= 16 || t >= B) return;

    const int tid = threadIdx.x;
    const size_t head_base = ((size_t)t * 16 + qh) * num_splits;

    pdl_wait_primary();

    float g_max = -3.402823466e+38f;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_l[head_base + s] > 0.0f) {
            g_max = fmaxf(g_max, partial_m[head_base + s]);
        }
    }

    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[head_base + s];
        if (ls > 0.0f) {
            const float scale_s = __expf(partial_m[head_base + s] - g_max);
            g_l = fmaf(ls, scale_s, g_l);
            g_o = fmaf(partial_out[(head_base + s) * 256 + tid], scale_s, g_o);
        }
    }

    const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
    const float val = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
    out[out_idx] = val;
    if (out_fp16 != nullptr) {
        out_fp16[out_idx] = __float2half_rn(val);
    }
    pdl_launch_dependents();
}

// V7-P5: Zero-padded cuBLASLt block-16 NVFP4 prefill activation quantization:
//   - Quantizes rows 0..B-1 from `src [B, K]` into `dst_packed [eff_M_padded, K/2]`
//   - Explicitly zero-pads `dst_packed[row]` for `B <= row < max(B, M_padded)` so bucketed
//     `b_gemm % 16 == 0` cuBLASLt prefill never reads stale padding nibbles!
//   - Zero-pads all `dst_swizzled_scales` padding slots up to `pad128(max(B, M_padded))`.
// Grid: ((pad4(K / 16) + 15) / 16, pad128(max(B, M_padded)), 1), Block: (256, 1, 1).
extern "C" __global__ void quantize_f32_to_nvfp4_block16_swizzled_padded(
    const float* __restrict__ src,             // [B, K] f32
    uint8_t* __restrict__ dst_packed,          // [max(B, M_padded), K/2] nvfp4 e2m1
    uint8_t* __restrict__ dst_swizzled_scales, // [pad128(max(B, M_padded)), pad4(K/16)] fp8 e4m3
    float tensor_scale,
    int B,
    int M_padded,
    int K
) {
    if (B <= 0 || K <= 0) return;
    const int eff_m_padded = (M_padded > B) ? M_padded : B;
    const int row = blockIdx.y;
    const int rows_padded = (eff_m_padded + 127) & ~127;
    if (row >= rows_padded) return;

    pdl_wait_primary();

    const int half_id = threadIdx.x >> 4; // 0..15
    const int hlane = threadIdx.x & 15;   // 0..15
    const int k_block = blockIdx.x * 16 + half_id;
    const int k_blocks = K >> 4;
    const int k_blocks_padded = (k_blocks + 3) & ~3;

    const bool active = (row < B) && (k_block < k_blocks);
    const float v = active ? src[(size_t)row * K + (size_t)k_block * 16 + hlane] : 0.0f;

    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const float raw_sc = (tensor_scale > 0.0f) ? ((amax * (1.0f / 6.0f)) / tensor_scale) : 0.0f;
    const uint8_t fp8_sc = active ? f32_to_fp8_e4m3_sm120(raw_sc) : 0u;

    const float eff_scale = fp8x2_to_f2((uint16_t)fp8_sc).x * tensor_scale;
    const float inv_scale = (eff_scale > 1e-30f) ? (1.0f / eff_scale) : 0.0f;
    const float v_scaled = active ? (v * inv_scale) : 0.0f;
    const float v_hi = __shfl_down_sync(0xffffffffu, v_scaled, 1);

    if (k_block < k_blocks_padded && hlane == 0) {
        const size_t num_k_tiles = (size_t)(k_blocks_padded >> 2);
        const size_t tile_m = (size_t)(row >> 7);
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t m_sub = (size_t)((row & 127) >> 5);
        const size_t m_inner = (size_t)(row & 31);
        const size_t k_inner = (size_t)(k_block & 3);
        const size_t swizzle_off =
            (tile_m * num_k_tiles + tile_k) * 512 + m_inner * 16 + m_sub * 4 + k_inner;
        dst_swizzled_scales[swizzle_off] = fp8_sc;
    }

    if (row < eff_m_padded && k_block < k_blocks && ((hlane & 1) == 0)) {
        const size_t byte_off = (size_t)row * (K >> 1) + (size_t)k_block * 8 + (hlane >> 1);
        dst_packed[byte_off] = active
            ? encode_e2m1x2_hw_sm120(v_scaled, v_hi)
            : 0u;
    }

    pdl_launch_dependents();
}

// ============================================================================
// 26. V8 BLACKWELL sm_120a KERNELS:
//     - GPU-side PLE conv-state reject splice (`splice_ple_conv_state_after_reject_gpu`)
//     - Single-W-read B=1..=8 GDN 4-way conv & QKV 3-way specializations (`_b{1,2,4,8}_sm120`)
//     - Wave-friendly 512-block GDN verify (`fused_linear_attn_verify_ckpt_w512_sm120_d128`)
//     - PDL-enabled fast `moe_group_experts_sm120`
//     - Fused persistent Top-K `lm_head`, shortlist Top-K, Stage-2 softmax/filter/Philox,
//       and 1-warp lossless stochastic speculative verification (100% CUDA Graph safe!)
// ============================================================================

// V8-P1: GPU-side zero-rollback PLE 9-tap conv-state splice after MTP reject.
//   - Splices `ple_conv_live[c, 0..8] = pre[c, adv..8] ++ post[c, 9 - verify_b .. 9 - verify_b + adv - 1]`
//   - Buffers all 9 output taps in registers BEFORE storing so `ple_conv_live` MAY alias `ple_conv_post`!
// Grid: (32, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void splice_ple_conv_state_after_reject_gpu(
    const float* __restrict__ ple_conv_pre, // [8192, 9]
    const float* ple_conv_post,             // [8192, 9] (may alias ple_conv_live!)
    float* ple_conv_live,                   // [8192, 9] (may alias ple_conv_post!)
    int verify_b,                           // 2..=8
    int adv                                 // 1..verify_b
) {
    pdl_wait_primary();

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < 8192 && verify_b >= 2 && verify_b <= 8 && adv >= 1 && adv < verify_b) {
        const size_t base = (size_t)c * 9;
        const int keep_pre = 9 - adv;
        const int post_g0_off = 9 - verify_b;
        float out[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            if (k < keep_pre) {
                out[k] = ple_conv_pre[base + adv + k];
            } else {
                out[k] = ple_conv_post[base + post_g0_off + (k - keep_pre)];
            }
        }
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            ple_conv_live[base + k] = out[k];
        }
    }

    pdl_launch_dependents();
}

// Single-W-read BF16 1-row/block GEMV helper supporting compile-time B_CONST up to 8 (128 threads).
template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_bf16_1row_block128_constb_smem(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    float (&s_red)[S_B][4]
) {
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int k_vec = K >> 3;     // 8 BF16 elements = 16 bytes (uint4)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    for (int i = tid; i < k_vec; i += 128) {
        const uint4 raw = ld_cs_u4(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const float* xb = X_f32 + (size_t)bi * K + k_base;
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
            acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float ws = warp_reduce_sum(acc[bi]);
        if (lane == 0) s_red[bi][warp_id] = ws;
    }
    __syncthreads();

    if (tid < B_CONST) {
        Y[(size_t)tid * N + row] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
    __syncthreads();
}

// In-register 4-tap depthwise conv1d + SiLU + optional rolling checkpoint for `lane == 0`
// (loads conv_w/conv_state AFTER the GEMV finishes to minimize live register pressure!).
template <int B_CONST>
__device__ __forceinline__ void gdn_apply_conv1d_silu_lane0_sm120(
    const float (&qkv_vals)[B_CONST],
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_ckpt_base,
    size_t conv_ckpt_slot_stride_elems,
    float* __restrict__ Y_qkv,
    int N_qkv,
    int row,
    int lane
) {
    if (lane != 0 || row >= N_qkv) return;
    const size_t st_off = (size_t)row * 3;
    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)row * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    float s0 = conv_state[st_off];
    float s1 = conv_state[st_off + 1];
    float s2 = conv_state[st_off + 2];

    #pragma unroll
    for (int t = 0; t < B_CONST; ++t) {
        const float cur = qkv_vals[t];
        const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, cur * w23.y)));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (conv_ckpt_base != nullptr && t < B_CONST - 1) {
            float* ckpt = conv_ckpt_base + (size_t)t * conv_ckpt_slot_stride_elems + st_off;
            ckpt[0] = s0;
            ckpt[1] = s1;
            ckpt[2] = s2;
        }
        Y_qkv[(size_t)t * N_qkv + row] = silu_f(y);
    }

    conv_state[st_off]     = s0;
    conv_state[st_off + 1] = s1;
    conv_state[st_off + 2] = s2;
}

// V10-P4: BF16 1-row/block GEMV consuming PDL-hoisted first weight chunk `pre_bf16` (0 trailing barrier).
template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_bf16_1row_block128_constb_smem_prefetched(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    float (&s_red)[S_B][4],
    const uint4& pre_bf16
) {
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int k_vec = K >> 3;     // 8 BF16 elements = 16 bytes (uint4)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    for (int i = tid; i < k_vec; i += 128) {
        const uint4 raw = (i == tid) ? pre_bf16 : ld_cs_u4_sm120(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const float* xb = X_f32 + (size_t)bi * K + k_base;
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
            acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float ws = warp_reduce_sum(acc[bi]);
        if (lane == 0) s_red[bi][warp_id] = ws;
    }
    __syncthreads();

    if (tid < B_CONST) {
        Y[(size_t)tid * N + row] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
}

// V11-P1: Exact B=1 4 KiB SMEM-staged fused 4-way GDN input projection + conv1d + SiLU with PDL weight prefetch!
//   - All 4 warps share ONE coalesced X_fp16 load into swizzled `s_x[1][256]` (8 blocks/SM, 0 spills!).
// Grid: ((N_qkv + 3) / 4 + (N_z + 3) / 4 + N_a + N_b, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_gdn_in_proj_4way_conv_b1_sm120(
    const uint8_t* __restrict__ W_qkv_u8,
    const uint8_t* __restrict__ W_qkv_scale,
    float qkv_tensor_scale,
    const uint8_t* __restrict__ W_z_u8,
    const uint8_t* __restrict__ W_z_scale,
    float z_tensor_scale,
    const __nv_bfloat16* __restrict__ W_a_bf16,
    const __nv_bfloat16* __restrict__ W_b_bf16,
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_ckpt_base,
    size_t conv_ckpt_slot_stride_elems,
    const __half* __restrict__ X_fp16,
    const float* __restrict__ X_f32,
    float* __restrict__ Y_qkv,
    float* __restrict__ Y_z,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int N_qkv,
    int N_z,
    int N_a,
    int N_b,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int qkv_blocks = (N_qkv + 3) >> 2;
    const int z_blocks = (N_z + 3) >> 2;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + N_a;
    if (blk >= b_start + N_b || B <= 0) return;

    __shared__ __align__(16) uint4 s_x[1][256];
    __shared__ float s_red[1][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Hoist initial k0=0..2047 read-only weight prefetch ABOVE pdl_wait_primary()!
    // qkv/z blocks fill `pre`; a/b blocks reuse `pre.w.lo` for their BF16 row (one live prefetch).
    Nvfp4K0PrefetchSm120 pre{};
    if (blk < a_start) {
        const uint8_t* W_u8 = (blk < qkv_blocks) ? W_qkv_u8 : W_z_u8;
        const uint8_t* W_sc = (blk < qkv_blocks) ? W_qkv_scale : W_z_scale;
        const int N_out = (blk < qkv_blocks) ? N_qkv : N_z;
        const int row = ((blk < qkv_blocks) ? blk : (blk - qkv_blocks)) * 4 + warp_id;
        pre = prefetch_nvfp4_k0_sm120(W_u8, W_sc, N_out, K, row, lane);
    } else if (tid < (K >> 3)) {
        const __nv_bfloat16* W_bf = (blk < b_start) ? W_a_bf16 : W_b_bf16;
        const int row = (blk < b_start) ? (blk - a_start) : (blk - b_start);
        pre.w.lo = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_bf + (size_t)row * K) + tid);
    }

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (blk < a_start) {
        const uint8_t* W_u8 = (blk < qkv_blocks) ? W_qkv_u8 : W_z_u8;
        const uint8_t* W_sc = (blk < qkv_blocks) ? W_qkv_scale : W_z_scale;
        const int N_out = (blk < qkv_blocks) ? N_qkv : N_z;
        const int row = ((blk < qkv_blocks) ? blk : (blk - qkv_blocks)) * 4 + warp_id;

        float vals[1];
        gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched<1, 1>(
            W_u8, W_sc, 1.0f, X_fp16, N_out, K, row, tid, lane, s_x, pre, vals
        );
        const float ts = (blk < qkv_blocks) ? qkv_tensor_scale : z_tensor_scale;
        vals[0] *= ts;
        if (blk < qkv_blocks) {
            gdn_apply_conv1d_silu_lane0_sm120<1>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        } else if (row < N_z && lane == 0) {
            Y_z[row] = vals[0];
        }
    } else {
        const bool is_a = (blk < b_start);
        const __nv_bfloat16* W_bf = is_a ? W_a_bf16 : W_b_bf16;
        float* Y_out = is_a ? Y_a : Y_b;
        const int N_out = is_a ? N_a : N_b;
        const int row = is_a ? (blk - a_start) : (blk - b_start);
        gemv_bf16_1row_block128_constb_smem_prefetched<1, 1>(
            W_bf, X_f32, Y_out, N_out, K, row, tid, s_red, pre.w.lo
        );
    }
}

// V11-P1: Exact B=2 8 KiB SMEM-staged fused 4-way GDN input projection + conv1d + SiLU with PDL weight prefetch!
//   - Eliminates V10 B=2 uncoalesced X_fp16 L1/L2 replays across 4 warps (8 blocks/SM, 0 spills!).
// Grid: ((N_qkv + 3) / 4 + (N_z + 3) / 4 + N_a + N_b, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_gdn_in_proj_4way_conv_b2_sm120(
    const uint8_t* __restrict__ W_qkv_u8,
    const uint8_t* __restrict__ W_qkv_scale,
    float qkv_tensor_scale,
    const uint8_t* __restrict__ W_z_u8,
    const uint8_t* __restrict__ W_z_scale,
    float z_tensor_scale,
    const __nv_bfloat16* __restrict__ W_a_bf16,
    const __nv_bfloat16* __restrict__ W_b_bf16,
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_ckpt_base,
    size_t conv_ckpt_slot_stride_elems,
    const __half* __restrict__ X_fp16,
    const float* __restrict__ X_f32,
    float* __restrict__ Y_qkv,
    float* __restrict__ Y_z,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int N_qkv,
    int N_z,
    int N_a,
    int N_b,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int qkv_blocks = (N_qkv + 3) >> 2;
    const int z_blocks = (N_z + 3) >> 2;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + N_a;
    if (blk >= b_start + N_b || B < 2) return;

    __shared__ __align__(16) uint4 s_x[2][256];
    __shared__ float s_red[2][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Hoist initial k0=0..2047 read-only weight prefetch ABOVE pdl_wait_primary()!
    // qkv/z blocks fill `pre`; a/b blocks reuse `pre.w.lo` for their BF16 row (one live prefetch).
    Nvfp4K0PrefetchSm120 pre{};
    if (blk < a_start) {
        const uint8_t* W_u8 = (blk < qkv_blocks) ? W_qkv_u8 : W_z_u8;
        const uint8_t* W_sc = (blk < qkv_blocks) ? W_qkv_scale : W_z_scale;
        const int N_out = (blk < qkv_blocks) ? N_qkv : N_z;
        const int row = ((blk < qkv_blocks) ? blk : (blk - qkv_blocks)) * 4 + warp_id;
        pre = prefetch_nvfp4_k0_sm120(W_u8, W_sc, N_out, K, row, lane);
    } else if (tid < (K >> 3)) {
        const __nv_bfloat16* W_bf = (blk < b_start) ? W_a_bf16 : W_b_bf16;
        const int row = (blk < b_start) ? (blk - a_start) : (blk - b_start);
        pre.w.lo = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_bf + (size_t)row * K) + tid);
    }

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (blk < a_start) {
        const uint8_t* W_u8 = (blk < qkv_blocks) ? W_qkv_u8 : W_z_u8;
        const uint8_t* W_sc = (blk < qkv_blocks) ? W_qkv_scale : W_z_scale;
        const int N_out = (blk < qkv_blocks) ? N_qkv : N_z;
        const int row = ((blk < qkv_blocks) ? blk : (blk - qkv_blocks)) * 4 + warp_id;

        float vals[2];
        gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched<2, 2>(
            W_u8, W_sc, 1.0f, X_fp16, N_out, K, row, tid, lane, s_x, pre, vals
        );
        const float ts = (blk < qkv_blocks) ? qkv_tensor_scale : z_tensor_scale;
        vals[0] *= ts;
        vals[1] *= ts;
        if (blk < qkv_blocks) {
            gdn_apply_conv1d_silu_lane0_sm120<2>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        } else if (row < N_z && lane == 0) {
            Y_z[row] = vals[0];
            Y_z[(size_t)N_z + row] = vals[1];
        }
    } else {
        const bool is_a = (blk < b_start);
        const __nv_bfloat16* W_bf = is_a ? W_a_bf16 : W_b_bf16;
        float* Y_out = is_a ? Y_a : Y_b;
        const int N_out = is_a ? N_a : N_b;
        const int row = is_a ? (blk - a_start) : (blk - b_start);
        gemv_bf16_1row_block128_constb_smem_prefetched<2, 2>(
            W_bf, X_f32, Y_out, N_out, K, row, tid, s_red, pre.w.lo
        );
    }
}

// V10-P4: Specialized B=3..4 16 KiB SMEM fused 4-way GDN input projection + conv1d + SiLU with PDL weight prefetch!
// Grid: ((N_qkv + 3) / 4 + (N_z + 3) / 4 + N_a + N_b, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void fused_gdn_in_proj_4way_conv_b4_sm120(
    const uint8_t* __restrict__ W_qkv_u8,
    const uint8_t* __restrict__ W_qkv_scale,
    float qkv_tensor_scale,
    const uint8_t* __restrict__ W_z_u8,
    const uint8_t* __restrict__ W_z_scale,
    float z_tensor_scale,
    const __nv_bfloat16* __restrict__ W_a_bf16,
    const __nv_bfloat16* __restrict__ W_b_bf16,
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_ckpt_base,
    size_t conv_ckpt_slot_stride_elems,
    const __half* __restrict__ X_fp16,
    const float* __restrict__ X_f32,
    float* __restrict__ Y_qkv,
    float* __restrict__ Y_z,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int N_qkv,
    int N_z,
    int N_a,
    int N_b,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int qkv_blocks = (N_qkv + 3) >> 2;
    const int z_blocks = (N_z + 3) >> 2;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + N_a;
    if (blk >= b_start + N_b || B < 3 || B > 4) return;

    __shared__ __align__(16) uint4 s_x[4][256];
    __shared__ float s_red[4][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // V10-P4: Hoist initial k0=0..2047 read-only weight prefetch ABOVE pdl_wait_primary()!
    Nvfp4K0PrefetchSm120 pre{};
    if (blk < qkv_blocks) {
        pre = prefetch_nvfp4_k0_sm120(W_qkv_u8, W_qkv_scale, N_qkv, K, blk * 4 + warp_id, lane);
    } else if (blk < a_start) {
        pre = prefetch_nvfp4_k0_sm120(W_z_u8, W_z_scale, N_z, K, (blk - qkv_blocks) * 4 + warp_id, lane);
    } else if (tid < (K >> 3)) {
        const __nv_bfloat16* w_bf = (blk < b_start)
            ? (W_a_bf16 + (size_t)(blk - a_start) * K)
            : (W_b_bf16 + (size_t)(blk - b_start) * K);
        pre.w.lo = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_bf) + tid);
    }

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (blk < qkv_blocks) {
        const int row = blk * 4 + warp_id;
        if (B == 3) {
            float vals[3];
            gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched<3, 4>(
                W_qkv_u8, W_qkv_scale, qkv_tensor_scale, X_fp16, N_qkv, K, row, tid, lane, s_x, pre, vals
            );
            gdn_apply_conv1d_silu_lane0_sm120<3>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        } else {
            float vals[4];
            gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched<4, 4>(
                W_qkv_u8, W_qkv_scale, qkv_tensor_scale, X_fp16, N_qkv, K, row, tid, lane, s_x, pre, vals
            );
            gdn_apply_conv1d_silu_lane0_sm120<4>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        }
    } else if (blk < a_start) {
        const int row = (blk - qkv_blocks) * 4 + warp_id;
        if (B == 3) {
            gemv_nvfp4_fp16x_constb_impl_smem_prefetched<3, 4>(
                W_z_u8, W_z_scale, z_tensor_scale, X_fp16, Y_z, N_z, K, row, tid, lane, s_x, pre
            );
        } else {
            gemv_nvfp4_fp16x_constb_impl_smem_prefetched<4, 4>(
                W_z_u8, W_z_scale, z_tensor_scale, X_fp16, Y_z, N_z, K, row, tid, lane, s_x, pre
            );
        }
    } else if (blk < b_start) {
        if (B == 3) {
            gemv_bf16_1row_block128_constb_smem_prefetched<3, 4>(
                W_a_bf16, X_f32, Y_a, N_a, K, blk - a_start, tid, s_red, pre.w.lo
            );
        } else {
            gemv_bf16_1row_block128_constb_smem_prefetched<4, 4>(
                W_a_bf16, X_f32, Y_a, N_a, K, blk - a_start, tid, s_red, pre.w.lo
            );
        }
    } else {
        if (B == 3) {
            gemv_bf16_1row_block128_constb_smem_prefetched<3, 4>(
                W_b_bf16, X_f32, Y_b, N_b, K, blk - b_start, tid, s_red, pre.w.lo
            );
        } else {
            gemv_bf16_1row_block128_constb_smem_prefetched<4, 4>(
                W_b_bf16, X_f32, Y_b, N_b, K, blk - b_start, tid, s_red, pre.w.lo
            );
        }
    }
;
}

// V8-P2: Single-W-read B=5..8 32 KiB SMEM fused 4-way GDN input projection + conv1d + SiLU!
//   - Eliminates 2x weight re-read at B=5..8 (single pass across all B tokens via s_x[8][256]!).
//   - 0 bytes register spills on sm_120a.
// Grid: ((N_qkv + 3) / 4 + (N_z + 3) / 4 + N_a + N_b, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 3) void fused_gdn_in_proj_4way_conv_b8_sm120(
    const uint8_t* __restrict__ W_qkv_u8,
    const uint8_t* __restrict__ W_qkv_scale,
    float qkv_tensor_scale,
    const uint8_t* __restrict__ W_z_u8,
    const uint8_t* __restrict__ W_z_scale,
    float z_tensor_scale,
    const __nv_bfloat16* __restrict__ W_a_bf16,
    const __nv_bfloat16* __restrict__ W_b_bf16,
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_ckpt_base,
    size_t conv_ckpt_slot_stride_elems,
    const __half* __restrict__ X_fp16,
    const float* __restrict__ X_f32,
    float* __restrict__ Y_qkv,
    float* __restrict__ Y_z,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int N_qkv,
    int N_z,
    int N_a,
    int N_b,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int qkv_blocks = (N_qkv + 3) >> 2;
    const int z_blocks = (N_z + 3) >> 2;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + N_a;
    if (blk >= b_start + N_b || B < 5 || B > 8) return;

    __shared__ __align__(16) uint4 s_x[8][256];
    __shared__ float s_red[8][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (blk < qkv_blocks) {
        const int row = blk * 4 + warp_id;
        if (B == 5) {
            float vals[5];
            gemv_nvfp4_fp16x_constb_impl_smem_vals<5, 8>(
                W_qkv_u8, W_qkv_scale, qkv_tensor_scale, X_fp16, N_qkv, K, row, tid, lane, s_x, vals
            );
            gdn_apply_conv1d_silu_lane0_sm120<5>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        } else if (B == 6) {
            float vals[6];
            gemv_nvfp4_fp16x_constb_impl_smem_vals<6, 8>(
                W_qkv_u8, W_qkv_scale, qkv_tensor_scale, X_fp16, N_qkv, K, row, tid, lane, s_x, vals
            );
            gdn_apply_conv1d_silu_lane0_sm120<6>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        } else if (B == 7) {
            float vals[7];
            gemv_nvfp4_fp16x_constb_impl_smem_vals<7, 8>(
                W_qkv_u8, W_qkv_scale, qkv_tensor_scale, X_fp16, N_qkv, K, row, tid, lane, s_x, vals
            );
            gdn_apply_conv1d_silu_lane0_sm120<7>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        } else {
            float vals[8];
            gemv_nvfp4_fp16x_constb_impl_smem_vals<8, 8>(
                W_qkv_u8, W_qkv_scale, qkv_tensor_scale, X_fp16, N_qkv, K, row, tid, lane, s_x, vals
            );
            gdn_apply_conv1d_silu_lane0_sm120<8>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        }
    } else if (blk < a_start) {
        const int row = (blk - qkv_blocks) * 4 + warp_id;
        if (B == 5) {
            gemv_nvfp4_fp16x_constb_impl_smem<5, 8>(W_z_u8, W_z_scale, z_tensor_scale, X_fp16, Y_z, N_z, K, row, tid, lane, s_x);
        } else if (B == 6) {
            gemv_nvfp4_fp16x_constb_impl_smem<6, 8>(W_z_u8, W_z_scale, z_tensor_scale, X_fp16, Y_z, N_z, K, row, tid, lane, s_x);
        } else if (B == 7) {
            gemv_nvfp4_fp16x_constb_impl_smem<7, 8>(W_z_u8, W_z_scale, z_tensor_scale, X_fp16, Y_z, N_z, K, row, tid, lane, s_x);
        } else {
            gemv_nvfp4_fp16x_constb_impl_smem<8, 8>(W_z_u8, W_z_scale, z_tensor_scale, X_fp16, Y_z, N_z, K, row, tid, lane, s_x);
        }
    } else if (blk < b_start) {
        const int row = blk - a_start;
        if (B == 5) {
            gemv_bf16_1row_block128_constb_smem<5, 8>(W_a_bf16, X_f32, Y_a, N_a, K, row, tid, s_red);
        } else if (B == 6) {
            gemv_bf16_1row_block128_constb_smem<6, 8>(W_a_bf16, X_f32, Y_a, N_a, K, row, tid, s_red);
        } else if (B == 7) {
            gemv_bf16_1row_block128_constb_smem<7, 8>(W_a_bf16, X_f32, Y_a, N_a, K, row, tid, s_red);
        } else {
            gemv_bf16_1row_block128_constb_smem<8, 8>(W_a_bf16, X_f32, Y_a, N_a, K, row, tid, s_red);
        }
    } else {
        const int row = blk - b_start;
        if (B == 5) {
            gemv_bf16_1row_block128_constb_smem<5, 8>(W_b_bf16, X_f32, Y_b, N_b, K, row, tid, s_red);
        } else if (B == 6) {
            gemv_bf16_1row_block128_constb_smem<6, 8>(W_b_bf16, X_f32, Y_b, N_b, K, row, tid, s_red);
        } else if (B == 7) {
            gemv_bf16_1row_block128_constb_smem<7, 8>(W_b_bf16, X_f32, Y_b, N_b, K, row, tid, s_red);
        } else {
            gemv_bf16_1row_block128_constb_smem<8, 8>(W_b_bf16, X_f32, Y_b, N_b, K, row, tid, s_red);
        }
    }
;
}

// V11-P1: Exact B=1 4 KiB SMEM-staged 3-way QKV NVFP4 projection with PDL weight prefetch (8 blocks/SM, 0 spills).
// Grid: ((N_q + 3) / 4 + (N_k + 3) / 4 + (N_v + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_qkv_proj_3way_b1_sm120(
    const uint8_t* __restrict__ W_q_u8,
    const uint8_t* __restrict__ W_q_scale,
    float q_tensor_scale,
    const uint8_t* __restrict__ W_k_u8,
    const uint8_t* __restrict__ W_k_scale,
    float k_tensor_scale,
    const uint8_t* __restrict__ W_v_u8,
    const uint8_t* __restrict__ W_v_scale,
    float v_tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y_q,
    float* __restrict__ Y_k,
    float* __restrict__ Y_v,
    int N_q,
    int N_k,
    int N_v,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int q_blocks = (N_q + 3) >> 2;
    const int k_blocks = (N_k + 3) >> 2;
    const int v_blocks = (N_v + 3) >> 2;
    const int k_end = q_blocks + k_blocks;
    if (blk >= k_end + v_blocks || B <= 0) return;

    __shared__ __align__(16) uint4 s_x[1][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* W_u8;
    const uint8_t* W_sc;
    float ts;
    float* Y_out;
    int N_out;
    int row;
    if (blk < q_blocks) {
        W_u8 = W_q_u8; W_sc = W_q_scale; ts = q_tensor_scale; Y_out = Y_q; N_out = N_q;
        row = blk * 4 + warp_id;
    } else if (blk < k_end) {
        W_u8 = W_k_u8; W_sc = W_k_scale; ts = k_tensor_scale; Y_out = Y_k; N_out = N_k;
        row = (blk - q_blocks) * 4 + warp_id;
    } else {
        W_u8 = W_v_u8; W_sc = W_v_scale; ts = v_tensor_scale; Y_out = Y_v; N_out = N_v;
        row = (blk - k_end) * 4 + warp_id;
    }

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_sc, N_out, K, row, lane);
    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<1, 1>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x, pre);;
}

// V11-P1: Exact B=2 8 KiB SMEM-staged 3-way QKV NVFP4 projection with PDL weight prefetch (8 blocks/SM, 0 spills).
// Grid: ((N_q + 3) / 4 + (N_k + 3) / 4 + (N_v + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_qkv_proj_3way_b2_sm120(
    const uint8_t* __restrict__ W_q_u8,
    const uint8_t* __restrict__ W_q_scale,
    float q_tensor_scale,
    const uint8_t* __restrict__ W_k_u8,
    const uint8_t* __restrict__ W_k_scale,
    float k_tensor_scale,
    const uint8_t* __restrict__ W_v_u8,
    const uint8_t* __restrict__ W_v_scale,
    float v_tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y_q,
    float* __restrict__ Y_k,
    float* __restrict__ Y_v,
    int N_q,
    int N_k,
    int N_v,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int q_blocks = (N_q + 3) >> 2;
    const int k_blocks = (N_k + 3) >> 2;
    const int v_blocks = (N_v + 3) >> 2;
    const int k_end = q_blocks + k_blocks;
    if (blk >= k_end + v_blocks || B < 2) return;

    __shared__ __align__(16) uint4 s_x[2][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* W_u8;
    const uint8_t* W_sc;
    float ts;
    float* Y_out;
    int N_out;
    int row;
    if (blk < q_blocks) {
        W_u8 = W_q_u8; W_sc = W_q_scale; ts = q_tensor_scale; Y_out = Y_q; N_out = N_q;
        row = blk * 4 + warp_id;
    } else if (blk < k_end) {
        W_u8 = W_k_u8; W_sc = W_k_scale; ts = k_tensor_scale; Y_out = Y_k; N_out = N_k;
        row = (blk - q_blocks) * 4 + warp_id;
    } else {
        W_u8 = W_v_u8; W_sc = W_v_scale; ts = v_tensor_scale; Y_out = Y_v; N_out = N_v;
        row = (blk - k_end) * 4 + warp_id;
    }

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_sc, N_out, K, row, lane);
    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<2, 2>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x, pre);;
}

// V10-P4: Specialized B=3..4 16 KiB SMEM 3-way QKV NVFP4 projection with PDL weight prefetch (0 spills).
// Grid: ((N_q + 3) / 4 + (N_k + 3) / 4 + (N_v + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void fused_qkv_proj_3way_b4_sm120(
    const uint8_t* __restrict__ W_q_u8,
    const uint8_t* __restrict__ W_q_scale,
    float q_tensor_scale,
    const uint8_t* __restrict__ W_k_u8,
    const uint8_t* __restrict__ W_k_scale,
    float k_tensor_scale,
    const uint8_t* __restrict__ W_v_u8,
    const uint8_t* __restrict__ W_v_scale,
    float v_tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y_q,
    float* __restrict__ Y_k,
    float* __restrict__ Y_v,
    int N_q,
    int N_k,
    int N_v,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int q_blocks = (N_q + 3) >> 2;
    const int k_blocks = (N_k + 3) >> 2;
    const int v_blocks = (N_v + 3) >> 2;
    const int k_end = q_blocks + k_blocks;
    if (blk >= k_end + v_blocks || B < 3 || B > 4) return;

    __shared__ __align__(16) uint4 s_x[4][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* W_u8;
    const uint8_t* W_sc;
    float ts;
    float* Y_out;
    int N_out;
    int row;
    if (blk < q_blocks) {
        W_u8 = W_q_u8; W_sc = W_q_scale; ts = q_tensor_scale; Y_out = Y_q; N_out = N_q;
        row = blk * 4 + warp_id;
    } else if (blk < k_end) {
        W_u8 = W_k_u8; W_sc = W_k_scale; ts = k_tensor_scale; Y_out = Y_k; N_out = N_k;
        row = (blk - q_blocks) * 4 + warp_id;
    } else {
        W_u8 = W_v_u8; W_sc = W_v_scale; ts = v_tensor_scale; Y_out = Y_v; N_out = N_v;
        row = (blk - k_end) * 4 + warp_id;
    }

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_sc, N_out, K, row, lane);
    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (B == 3) {
        gemv_nvfp4_fp16x_constb_impl_smem_prefetched<3, 4>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x, pre);
    } else {
        gemv_nvfp4_fp16x_constb_impl_smem_prefetched<4, 4>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x, pre);
    }
;
}

// V8-P2: Single-W-read B=5..8 32 KiB SMEM 3-way QKV NVFP4 projection (0 spills).
// Grid: ((N_q + 3) / 4 + (N_k + 3) / 4 + (N_v + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 3) void fused_qkv_proj_3way_b8_sm120(
    const uint8_t* __restrict__ W_q_u8,
    const uint8_t* __restrict__ W_q_scale,
    float q_tensor_scale,
    const uint8_t* __restrict__ W_k_u8,
    const uint8_t* __restrict__ W_k_scale,
    float k_tensor_scale,
    const uint8_t* __restrict__ W_v_u8,
    const uint8_t* __restrict__ W_v_scale,
    float v_tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y_q,
    float* __restrict__ Y_k,
    float* __restrict__ Y_v,
    int N_q,
    int N_k,
    int N_v,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int q_blocks = (N_q + 3) >> 2;
    const int k_blocks = (N_k + 3) >> 2;
    const int v_blocks = (N_v + 3) >> 2;
    const int k_end = q_blocks + k_blocks;
    if (blk >= k_end + v_blocks || B < 5 || B > 8) return;

    __shared__ __align__(16) uint4 s_x[8][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    const uint8_t* W_u8;
    const uint8_t* W_sc;
    float ts;
    float* Y_out;
    int N_out;
    int row;
    if (blk < q_blocks) {
        W_u8 = W_q_u8; W_sc = W_q_scale; ts = q_tensor_scale; Y_out = Y_q; N_out = N_q;
        row = blk * 4 + warp_id;
    } else if (blk < k_end) {
        W_u8 = W_k_u8; W_sc = W_k_scale; ts = k_tensor_scale; Y_out = Y_k; N_out = N_k;
        row = (blk - q_blocks) * 4 + warp_id;
    } else {
        W_u8 = W_v_u8; W_sc = W_v_scale; ts = v_tensor_scale; Y_out = Y_v; N_out = N_v;
        row = (blk - k_end) * 4 + warp_id;
    }
    if (B == 5) {
        gemv_nvfp4_fp16x_constb_impl_smem<5, 8>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x);
    } else if (B == 6) {
        gemv_nvfp4_fp16x_constb_impl_smem<6, 8>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x);
    } else if (B == 7) {
        gemv_nvfp4_fp16x_constb_impl_smem<7, 8>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x);
    } else {
        gemv_nvfp4_fp16x_constb_impl_smem<8, 8>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x);
    }
;
}

// V8-P2: Wave-friendly 512-block (`3.01` waves on 170 SMs!) streaming-checkpoint Gated DeltaNet
// verify kernel (B = 1..=8) with DV_TILE = 8 (`s_reg[8]` -> half the state registers, 1 uint4 load/
// store per thread, zero wave tail waste, 0 spills!).
// Grid: (32, 16, 1) = 512 blocks, Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_linear_attn_verify_ckpt_w512_sm120_d128(
    const float* __restrict__ qkv,            // [B, 8192] (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,         // [B, 32]
    const float* __restrict__ b_proj,         // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,  // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias,// [32] bf16
    __nv_bfloat16* __restrict__ ssm_state,    // [32, 128, 128] bf16 (dv contiguous)
    float* __restrict__ raw_out,              // [B, 32, 128] f32
    __nv_bfloat16* __restrict__ ssm_ckpt_base,// [B-1][ckpt_slot_stride_elems] bf16 (nullable)
    size_t ckpt_slot_stride_elems,
    int B
) {
    const int vh = blockIdx.x;       // 0..31
    const int col_tile = blockIdx.y; // 0..15
    if (vh >= 32 || col_tile >= 16 || B <= 0) return;

    const int dv_base = col_tile << 3; // 8 contiguous dv columns
    const int kh = vh >> 1;            // 16 key heads -> 32 value heads
    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int k_grp = tid >> 3;        // 0..15
    const int col = tid & 7;           // 0..7

    __shared__ __align__(16) __nv_bfloat16 s_state[128][8]; // 2 KiB BF16 state tile
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_q_wsq[4];
    __shared__ float s_k_wsq[4];
    __shared__ float s_red_v[4][8];
    __shared__ float s_red_y[4][8];

    __nv_bfloat16* head_ptr = ssm_state + (size_t)vh * 128 * 128;
    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();

    // Load [128, 8] BF16 state tile ONCE: exactly 1 coalesced 128-bit uint4 load per thread!
    *reinterpret_cast<uint4*>(&s_state[tid][0]) =
        *reinterpret_cast<const uint4*>(head_ptr + (size_t)tid * 128 + dv_base);
    __syncthreads();

    float s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][col]);
    }

    for (int t = 0; t < B; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        const float q_raw = qkv_t[kh * 128 + tid];
        const float k_raw = qkv_t[2048 + kh * 128 + tid];
        s_q[tid] = q_raw;
        s_k[tid] = k_raw;

        const float q_wsq = warp_reduce_sum(q_raw * q_raw);
        const float k_wsq = warp_reduce_sum(k_raw * k_raw);
        if (lane == 0) {
            s_q_wsq[warp_id] = q_wsq;
            s_k_wsq[warp_id] = k_wsq;
        }
        __syncthreads();

        const float inv_q = rsqrtf(s_q_wsq[0] + s_q_wsq[1] + s_q_wsq[2] + s_q_wsq[3] + 1e-6f) * q_scale;
        const float inv_k = rsqrtf(s_k_wsq[0] + s_k_wsq[1] + s_k_wsq[2] + s_k_wsq[3] + 1e-6f);

        const float x_a = a_proj[(size_t)t * 32 + vh] + dt_b;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[(size_t)t * 32 + vh]);

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ki = k_grp + (r << 4);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki] * inv_k, pred_v);
        }

        // Reduce across the 4 k_grp values inside each warp (offsets 16, 8) for each col 0..7.
        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 8);
        if (lane < 8) s_red_v[warp_id][col] = pred_v;
        __syncthreads();

        const float full_pred_v =
            s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
        const float v_val = qkv_t[4096 + vh * 128 + dv_base + col];
        const float delta = beta * (v_val - full_pred_v);

        float y = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ki = k_grp + (r << 4);
            s_reg[r] = fmaf(s_k[ki] * inv_k, delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki] * inv_q, y);
        }

        y += __shfl_xor_sync(0xffffffffu, y, 16);
        y += __shfl_xor_sync(0xffffffffu, y, 8);
        if (lane < 8) s_red_y[warp_id][col] = y;
        __syncthreads();

        if (tid < 8) {
            const float full_y =
                s_red_y[0][tid] + s_red_y[1][tid] + s_red_y[2][tid] + s_red_y[3][tid];
            raw_out[(size_t)t * 4096 + vh * 128 + dv_base + tid] = full_y;
        }

        if (t < B - 1 && ssm_ckpt_base != nullptr) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_state[k_grp + (r << 4)][col] = __float2bfloat16(s_reg[r]);
            }
            __syncthreads();
            __nv_bfloat16* ckpt_head_ptr =
                ssm_ckpt_base + (size_t)t * ckpt_slot_stride_elems + (size_t)vh * 128 * 128;
            st_cs_u4_sm120(
                reinterpret_cast<uint4*>(ckpt_head_ptr + (size_t)tid * 128 + dv_base),
                *reinterpret_cast<const uint4*>(&s_state[tid][0])
            );
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_state[k_grp + (r << 4)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    *reinterpret_cast<uint4*>(head_ptr + (size_t)tid * 128 + dv_base) =
        *reinterpret_cast<const uint4*>(&s_state[tid][0]);

    pdl_launch_dependents();
}

// V8-P3: PDL-enabled parallel warp-scan MoE expert grouping (never drains the 170-SM pipeline!).
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_group_experts_sm120(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_tok_slot,
    int32_t* __restrict__ active_experts, // [256] active expert IDs, [256] = num_active
    int B
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_w_off[8];
    __shared__ int32_t s_w_act[8];

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int total = B * 8;

    pdl_wait_primary();

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        atomicAdd(&s_cnt[topk_ids[i]], 1);
    }
    __syncthreads();

    // Parallel 8-warp Hillis-Steele inclusive scan for expert offsets & active expert compaction.
    const int32_t c = s_cnt[tid];
    const int32_t is_act = (c > 0) ? 1 : 0;
    int32_t off_in = c;
    int32_t act_in = is_act;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t po = __shfl_up_sync(0xffffffffu, off_in, d);
        const int32_t pa = __shfl_up_sync(0xffffffffu, act_in, d);
        if (lane >= d) {
            off_in += po;
            act_in += pa;
        }
    }
    if (lane == 31) {
        s_w_off[warp_id] = off_in;
        s_w_act[warp_id] = act_in;
    }
    __syncthreads();

    if (tid < 32) {
        int32_t wo = (tid < 8) ? s_w_off[tid] : 0;
        int32_t wa = (tid < 8) ? s_w_act[tid] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int32_t po = __shfl_up_sync(0xffffffffu, wo, d);
            const int32_t pa = __shfl_up_sync(0xffffffffu, wa, d);
            if (tid >= d) {
                wo += po;
                wa += pa;
            }
        }
        if (tid < 8) {
            s_w_off[tid] = wo;
            s_w_act[tid] = wa;
        }
        if (tid == 7) {
            expert_offsets[256] = wo;
            active_experts[256] = wa;
        }
    }
    __syncthreads();

    const int32_t base_off = (warp_id > 0) ? s_w_off[warp_id - 1] : 0;
    const int32_t base_act = (warp_id > 0) ? s_w_act[warp_id - 1] : 0;
    const int32_t my_off = base_off + (off_in - c);
    const int32_t my_act = base_act + (act_in - is_act);

    expert_counts[tid] = c;
    expert_offsets[tid] = my_off;
    s_cur[tid] = my_off;
    if (c > 0) {
        active_experts[my_act] = tid;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        const int e = topk_ids[i];
        const int pos = atomicAdd(&s_cur[e], 1);
        sorted_tok_slot[pos] = i;
    }

    pdl_launch_dependents();
}

// ============================================================================
// V8-P4: STATELESS PHILOX-4x32-10, PERSISTENT FUSED LM_HEAD + TOP-K (K <= 32),
//        STAGE-2 SOFTMAX/MIN-P/TOP-P FILTER, AND 1-WARP LOSSLESS STOCHASTIC VERIFY
// ============================================================================

// Exact Salmon et al. (2011) Philox-4x32-10 uniform float in [0.0, 1.0) (bit-exact vs Rust ref!).
__device__ __forceinline__ float philox_u01_sm120(
    uint32_t seed_lo,
    uint32_t seed_hi,
    uint32_t step,
    uint32_t substream
) {
    uint32_t c0 = step;
    uint32_t c1 = substream;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = seed_lo;
    uint32_t k1 = seed_hi;
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(M0, c0);
        const uint32_t lo0 = M0 * c0;
        const uint32_t hi1 = __umulhi(M1, c2);
        const uint32_t lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

// V10-P3: Zero-shuffle direct-fill warp-distributed register Top-K (2 <= eff_k <= 32) insertion:
//   - Direct-fill phase (`fill_cnt < eff_k`): writes directly to `lane == fill_cnt` with ZERO shuffles!
//     Computes exact `cur_min` ONCE when `fill_cnt == eff_k` (eliminates 100% of shortlist shuffle storms!).
//   - Steady-state phase (`fill_cnt == eff_k`): 1-compare fast reject `if (!(val > cur_min)) return;`
//     (handles `val <= cur_min` AND `NaN` with zero shuffle work!).
//   - Only on `val > cur_min`: evicts strict-total-order min lane `(wv, -wi, -wl)` and refreshes `cur_min`.
__device__ __forceinline__ void warp_topk_insert_sm120(
    float val,
    int32_t row,
    int eff_k,
    int lane,
    float& tk_v,
    int32_t& tk_i,
    float& cur_min,
    int& fill_cnt
) {
    if (eff_k == 1) {
        if (lane == 0) {
            argmax_update_sm120(tk_v, tk_i, val, row);
        }
        return;
    }

    const float pos_inf = __int_as_float(0x7f800000);
    if (fill_cnt < eff_k) {
        if (lane == fill_cnt) {
            tk_v = val;
            tk_i = row;
        }
        ++fill_cnt;
        if (fill_cnt == eff_k) {
            float nm = (lane < eff_k) ? tk_v : pos_inf;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                nm = fminf(nm, __shfl_xor_sync(0xffffffffu, nm, off));
            }
            cur_min = nm;
        }
        return;
    }

    if (!(val > cur_min)) return;

    float wv = (lane < eff_k) ? tk_v : pos_inf;
    int32_t wi = (lane < eff_k) ? tk_i : -1;
    int wl = lane;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
        const int ol = __shfl_xor_sync(0xffffffffu, wl, off);
        if ((ov < wv) || (ov == wv && (oi > wi || (oi == wi && ol > wl)))) {
            wv = ov;
            wi = oi;
            wl = ol;
        }
    }
    if (lane == wl) {
        tk_v = val;
        tk_i = row;
    }
    float nm = (lane < eff_k) ? tk_v : pos_inf;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        nm = fminf(nm, __shfl_xor_sync(0xffffffffu, nm, off));
    }
    cur_min = nm;
}

// V10-P3: Low-barrier merge of `num_warps` (4 or 8) warps' register Top-K candidates into exact
// descending `out_vals[0..top_k-1]`, `out_ids[0..top_k-1]`:
//   - `eff_k == 1`: single-pass 8-warp max reduction with ONLY 1 `__syncthreads()` per token
//     (distinct `col_slot = bi` eliminates trailing sync across batched tokens!).
//   - `eff_k > 1`: in-register 32-lane descending bitonic sort per warp + 1 `__syncthreads()` +
//     warp-0 O(eff_k) sorted-cursor merge (cuts 65 barriers -> 1-2 barriers per token, 0 spills!).
__device__ __forceinline__ void block_merge_warps_topk_sm120(
    float tk_v,
    int32_t tk_i,
    int eff_k,
    int top_k,
    int tid,
    int warp_id,
    int lane,
    int num_warps,
    int col_slot,
    bool need_trailing_sync,
    float (&s_sorted_v)[8][32],
    int32_t (&s_sorted_i)[8][32],
    float* out_vals,
    int32_t* out_ids
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    float my_v = (lane < eff_k) ? tk_v : neg_inf;
    int32_t my_i = (lane < eff_k) ? tk_i : 0x7fffffff;

    // Fast path for top_k == 1: single-pass 8-warp reduction with ONLY 1 __syncthreads()!
    if (eff_k == 1) {
        if (lane == 0) {
            s_sorted_v[warp_id][col_slot] = my_v;
            s_sorted_i[warp_id][col_slot] = my_i;
        }
        __syncthreads();
        if (tid < 32) {
            float bv = (tid < num_warps) ? s_sorted_v[tid][col_slot] : neg_inf;
            int32_t bi = (tid < num_warps) ? s_sorted_i[tid][col_slot] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (tid == 0) {
                out_vals[0] = bv;
                out_ids[0] = (bi == 0x7fffffff) ? -1 : bi;
                for (int r = 1; r < top_k; ++r) {
                    out_vals[r] = neg_inf;
                    out_ids[r] = -1;
                }
            }
        }
        return;
    }

    // Per-warp 32-lane descending bitonic sort in registers (0 barriers, 0 spills).
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) != 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > my_v) || (ov == my_v && oi < my_i);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != my_v || oi != my_i))) {
                my_v = ov;
                my_i = oi;
            }
        }
    }

    if (lane < eff_k) {
        s_sorted_v[warp_id][lane] = my_v;
        s_sorted_i[warp_id][lane] = my_i;
    }
    __syncthreads();

    if (tid < 32) {
        int cur = 0;
        float wv = (tid < num_warps) ? s_sorted_v[tid][0] : neg_inf;
        int32_t wi = (tid < num_warps) ? s_sorted_i[tid][0] : 0x7fffffff;
        for (int r = 0; r < eff_k; ++r) {
            float bv = wv;
            int32_t bi = wi;
            int bw = tid;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int ow = __shfl_down_sync(0xffffffffu, bw, off);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int win_w = __shfl_sync(0xffffffffu, bw, 0);
            if (tid == 0) {
                out_vals[r] = bv;
                out_ids[r] = (bi == 0x7fffffff) ? -1 : bi;
            }
            if (tid == win_w) {
                ++cur;
                if (cur < eff_k) {
                    wv = s_sorted_v[tid][cur];
                    wi = s_sorted_i[tid][cur];
                } else {
                    wv = neg_inf;
                    wi = 0x7fffffff;
                }
            }
        }
        if (tid == 0) {
            for (int r = eff_k; r < top_k; ++r) {
                out_vals[r] = neg_inf;
                out_ids[r] = -1;
            }
        }
    }
    if (need_trailing_sync) {
        __syncthreads();
    }
}

// Legacy 4-warp helper (dead s_cand_v/s_cand_i writes & redundant barrier removed).
__device__ __forceinline__ void block128_merge_4warp_topk_sm120(
    float tk_v,
    int32_t tk_i,
    int eff_k,
    int top_k,
    int tid,
    int warp_id,
    int lane,
    float (&s_wv)[4],
    int32_t (&s_wi)[4],
    int (&s_wt)[4],
    int& s_win_t,
    float* out_vals,
    int32_t* out_ids
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    float my_v = (lane < eff_k) ? tk_v : neg_inf;
    int32_t my_i = (lane < eff_k) ? tk_i : 0x7fffffff;

    if (eff_k == 1) {
        if (lane == 0) {
            s_wv[warp_id] = my_v;
            s_wi[warp_id] = my_i;
        }
        __syncthreads();
        if (tid < 32) {
            float bv = (tid < 4) ? s_wv[tid] : neg_inf;
            int32_t bi = (tid < 4) ? s_wi[tid] : 0x7fffffff;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (tid == 0) {
                out_vals[0] = bv;
                out_ids[0] = (bi == 0x7fffffff) ? -1 : bi;
                for (int r = 1; r < top_k; ++r) {
                    out_vals[r] = neg_inf;
                    out_ids[r] = -1;
                }
            }
        }
        __syncthreads();
        return;
    }

    for (int r = 0; r < eff_k; ++r) {
        float bv = my_v;
        int32_t bi = my_i;
        int bt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const int ot = __shfl_down_sync(0xffffffffu, bt, off);
            if ((ov > bv) || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bt = ot;
            }
        }
        if (lane == 0) {
            s_wv[warp_id] = bv;
            s_wi[warp_id] = bi;
            s_wt[warp_id] = bt;
        }
        __syncthreads();

        if (tid < 32) {
            float wv = (tid < 4) ? s_wv[tid] : neg_inf;
            int32_t wi = (tid < 4) ? s_wi[tid] : 0x7fffffff;
            int wt = (tid < 4) ? s_wt[tid] : -1;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                const int ot = __shfl_down_sync(0xffffffffu, wt, off);
                if ((ov > wv) || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                    wt = ot;
                }
            }
            if (tid == 0) {
                out_vals[r] = wv;
                out_ids[r] = (wi == 0x7fffffff) ? -1 : wi;
                s_win_t = wt;
            }
        }
        __syncthreads();

        if (tid == s_win_t) {
            my_v = neg_inf;
            my_i = 0x7fffffff;
        }
    }

    if (tid == 0) {
        for (int r = eff_k; r < top_k; ++r) {
            out_vals[r] = neg_inf;
            out_ids[r] = -1;
        }
    }
    __syncthreads();
}

// V12-B: Scalar-register, zero-stack, zero-spill 3x-occupancy NVFP4 `lm_head` + Stage-1 Top-K
// (`1 <= top_k <= 32`) for ALL `B = 1..=8`:
//   - Unions `s_x[8][256]` (32 KiB) with `s_sorted_v/i` (2 KiB) + 256B warp-uniform `s_cur_min[8][8]`
//     so total SMEM is 33,024 B -> fits 3 blocks/SM in 100 KiB SMEM on Blackwell sm_120a!
//   - Explicit scalar registers (`tk_v0..7`, `tk_i0..7`, `acc0..7`) eliminate the V9 128B local stack
//     frame (LDL/STL on every inner FMA!) and read the 286 MB vocab ONCE for B = 5..=8!
//   - Streams weights via Blackwell 256-bit `ld_cs_u8_v8_sm120` (32B aligned) / `ld_cs_u4_sm120`!
// Grid: (510, 1, 1) (3 blocks/SM across 170 SMs), Block: (256, 1, 1).
__device__ __forceinline__ float dot16_h2_smem_sm120(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3,
    __half2 w4, __half2 w5, __half2 w6, __half2 w7,
    const uint4* __restrict__ s_x_row,
    int s_lo,
    int s_hi,
    float sc,
    float acc
) {
    const uint4 xr0 = s_x_row[s_lo];
    const uint4 xr1 = s_x_row[s_hi];
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a = __hmul2(w0, x0[0]);
    a = __hfma2(w1, x0[1], a); a = __hfma2(w2, x0[2], a); a = __hfma2(w3, x0[3], a);
    a = __hfma2(w4, x1[0], a); a = __hfma2(w5, x1[1], a); a = __hfma2(w6, x1[2], a);
    a = __hfma2(w7, x1[3], a);
    const float2 f = __half22float2(a);
    return fmaf(f.x + f.y, sc, acc);
}

extern "C" __global__ __launch_bounds__(256, 3) void gemv_nvfp4_lmhead_topk_batched_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,     // [B, K]
    int N,                                 // vocab_size (e.g. 248320)
    int K,                                 // hidden_size (e.g. 2048)
    int B,                                 // 1..=8
    int top_k,                             // 1..=32
    float* __restrict__ partial_vals,      // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids      // [B, gridDim.x, top_k]
) {
    if (B <= 0 || B > 8 || N <= 0 || top_k <= 0) return;

    const int tid = threadIdx.x;           // 0..255 (or 0..127)
    const int num_warps = blockDim.x >> 5; // 8 for Block=256, 4 for Block=128
    const int warp_id = tid >> 5;          // 0..num_warps-1
    const int lane = tid & 31;             // 0..31
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ union {
        __align__(16) uint4 s_x[8][256];   // 32 KiB SMEM: 8 tokens x 2048 FP16
        struct {
            float s_sorted_v[8][32];       // 1 KiB SMEM: per-warp sorted Top-K values
            int32_t s_sorted_i[8][32];     // 1 KiB SMEM: per-warp sorted Top-K ids
        } m;
    } smem;
    __shared__ float s_cur_min[8][8];      // 256 B SMEM: warp-uniform Top-K threshold per token

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (lane < 8) {
        s_cur_min[warp_id][lane] = neg_inf;
    }
    __syncwarp();

    // Stage X_fp16 ONCE per persistent block when K <= 2048 (covers Qwen4 HIDDEN_SIZE=2048!).
    if (K <= 2048) {
        const int tile_u4 = K >> 3;
        for (int bi = 0; bi < B; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
            for (int u = tid; u < tile_u4; u += blockDim.x) {
                smem.s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
            }
        }
        __syncthreads();
    }

    float tk_v0 = neg_inf, tk_v1 = neg_inf, tk_v2 = neg_inf, tk_v3 = neg_inf;
    float tk_v4 = neg_inf, tk_v5 = neg_inf, tk_v6 = neg_inf, tk_v7 = neg_inf;
    int32_t tk_i0 = 0x7fffffff, tk_i1 = 0x7fffffff, tk_i2 = 0x7fffffff, tk_i3 = 0x7fffffff;
    int32_t tk_i4 = 0x7fffffff, tk_i5 = 0x7fffffff, tk_i6 = 0x7fffffff, tk_i7 = 0x7fffffff;
    int fill_cnt = 0;

    const int scales_per_row = K >> 4;
    const int k_vec = K >> 5;
    const int row_bytes = K >> 1;
    const int stride = gridDim.x * num_warps;
    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((row_bytes & 31) == 0);
    const bool has_b1 = (B > 1), has_b2 = (B > 2), has_b3 = (B > 3);
    const bool has_b4 = (B > 4), has_b5 = (B > 5), has_b6 = (B > 6), has_b7 = (B > 7);

    for (int row = blockIdx.x * num_warps + warp_id; row < N; row += stride) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * row_bytes);
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        if (K <= 2048) {
            if (aligned_32) {
                const int k_vec2 = k_vec >> 1;
                const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
                for (int c2 = lane; c2 < k_vec2; c2 += 32) {
                    const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (c2 << 1));
                    const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + c2);
                    const uint16_t sc_pair[2] = {
                        static_cast<uint16_t>(sc_u32 & 0xFFFFu),
                        static_cast<uint16_t>(sc_u32 >> 16),
                    };
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4& raw = (h == 0) ? raw2.lo : raw2.hi;
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                        const float2 sc = fp8x2_to_f2(sc_pair[h]);
                        const int c = (c2 << 1) + h;
                        const int s0 = smem_x_swiz_u4_sm120(c, 0);
                        const int s1 = smem_x_swiz_u4_sm120(c, 1);
                        const int s2 = smem_x_swiz_u4_sm120(c, 2);
                        const int s3 = smem_x_swiz_u4_sm120(c, 3);
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                            acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s0, s1, sc.x, acc0);
                            if (has_b1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s0, s1, sc.x, acc1);
                            if (has_b2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s0, s1, sc.x, acc2);
                            if (has_b3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s0, s1, sc.x, acc3);
                            if (has_b4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s0, s1, sc.x, acc4);
                            if (has_b5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s0, s1, sc.x, acc5);
                            if (has_b6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s0, s1, sc.x, acc6);
                            if (has_b7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s0, s1, sc.x, acc7);
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                            acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s2, s3, sc.y, acc0);
                            if (has_b1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s2, s3, sc.y, acc1);
                            if (has_b2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s2, s3, sc.y, acc2);
                            if (has_b3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s2, s3, sc.y, acc3);
                            if (has_b4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s2, s3, sc.y, acc4);
                            if (has_b5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s2, s3, sc.y, acc5);
                            if (has_b6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s2, s3, sc.y, acc6);
                            if (has_b7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s2, s3, sc.y, acc7);
                        }
                    }
                }
            } else {
                for (int c = lane; c < k_vec; c += 32) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + c);
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + c));
                    const int s0 = smem_x_swiz_u4_sm120(c, 0);
                    const int s1 = smem_x_swiz_u4_sm120(c, 1);
                    const int s2 = smem_x_swiz_u4_sm120(c, 2);
                    const int s3 = smem_x_swiz_u4_sm120(c, 3);
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                        acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s0, s1, sc.x, acc0);
                        if (has_b1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s0, s1, sc.x, acc1);
                        if (has_b2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s0, s1, sc.x, acc2);
                        if (has_b3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s0, s1, sc.x, acc3);
                        if (has_b4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s0, s1, sc.x, acc4);
                        if (has_b5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s0, s1, sc.x, acc5);
                        if (has_b6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s0, s1, sc.x, acc6);
                        if (has_b7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s0, s1, sc.x, acc7);
                    }
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                        acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s2, s3, sc.y, acc0);
                        if (has_b1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s2, s3, sc.y, acc1);
                        if (has_b2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s2, s3, sc.y, acc2);
                        if (has_b3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s2, s3, sc.y, acc3);
                        if (has_b4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s2, s3, sc.y, acc4);
                        if (has_b5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s2, s3, sc.y, acc5);
                        if (has_b6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s2, s3, sc.y, acc6);
                        if (has_b7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s2, s3, sc.y, acc7);
                    }
                }
            }
        } else {
            for (int i = lane; i < k_vec; i += 32) {
                const uint4 raw = ld_cs_u4_sm120(w_row + i);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
                const int k_base = i << 5;
                {
                    const __half* xh = X_fp16 + k_base;
                    acc0 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc0));
                }
                if (has_b1) {
                    const __half* xh = X_fp16 + (size_t)K + k_base;
                    acc1 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc1));
                }
                if (has_b2) {
                    const __half* xh = X_fp16 + (size_t)2 * K + k_base;
                    acc2 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc2));
                }
                if (has_b3) {
                    const __half* xh = X_fp16 + (size_t)3 * K + k_base;
                    acc3 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc3));
                }
                if (has_b4) {
                    const __half* xh = X_fp16 + (size_t)4 * K + k_base;
                    acc4 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc4));
                }
                if (has_b5) {
                    const __half* xh = X_fp16 + (size_t)5 * K + k_base;
                    acc5 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc5));
                }
                if (has_b6) {
                    const __half* xh = X_fp16 + (size_t)6 * K + k_base;
                    acc6 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc6));
                }
                if (has_b7) {
                    const __half* xh = X_fp16 + (size_t)7 * K + k_base;
                    acc7 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc7));
                }
            }
        }

        if (eff_k == 1) {
            const float val0 = warp_reduce_sum(acc0) * tensor_scale;
            if (lane == 0) argmax_update_sm120(tk_v0, tk_i0, val0, row);
            if (has_b1) {
                const float val1 = warp_reduce_sum(acc1) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v1, tk_i1, val1, row);
            }
            if (has_b2) {
                const float val2 = warp_reduce_sum(acc2) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v2, tk_i2, val2, row);
            }
            if (has_b3) {
                const float val3 = warp_reduce_sum(acc3) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v3, tk_i3, val3, row);
            }
            if (has_b4) {
                const float val4 = warp_reduce_sum(acc4) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v4, tk_i4, val4, row);
            }
            if (has_b5) {
                const float val5 = warp_reduce_sum(acc5) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v5, tk_i5, val5, row);
            }
            if (has_b6) {
                const float val6 = warp_reduce_sum(acc6) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v6, tk_i6, val6, row);
            }
            if (has_b7) {
                const float val7 = warp_reduce_sum(acc7) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v7, tk_i7, val7, row);
            }
        } else {
            auto insert_tok = [&](float acc_v, int bi, float& tk_v, int32_t& tk_i) {
                const float val = warp_reduce_sum_all_sm120(acc_v) * tensor_scale;
                float cm = s_cur_min[warp_id][bi];
                int fc = fill_cnt;
                warp_topk_insert_sm120(val, row, eff_k, lane, tk_v, tk_i, cm, fc);
                if (lane == 0) s_cur_min[warp_id][bi] = cm;
            };
            insert_tok(acc0, 0, tk_v0, tk_i0);
            if (has_b1) insert_tok(acc1, 1, tk_v1, tk_i1);
            if (has_b2) insert_tok(acc2, 2, tk_v2, tk_i2);
            if (has_b3) insert_tok(acc3, 3, tk_v3, tk_i3);
            if (has_b4) insert_tok(acc4, 4, tk_v4, tk_i4);
            if (has_b5) insert_tok(acc5, 5, tk_v5, tk_i5);
            if (has_b6) insert_tok(acc6, 6, tk_v6, tk_i6);
            if (has_b7) insert_tok(acc7, 7, tk_v7, tk_i7);
            __syncwarp();
            if (fill_cnt < eff_k) ++fill_cnt;
        }
    }

    // Ensure all warps finish reading smem.s_x before block_merge_warps_topk_sm120 reuses unioned smem.m!
    __syncthreads();

    {
        const size_t out_off0 = (size_t)blockIdx.x * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v0, tk_i0, eff_k, top_k, tid, warp_id, lane, num_warps,
            0, has_b1, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off0, partial_ids + out_off0
        );
    }
    if (has_b1) {
        const size_t out_off1 = ((size_t)gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v1, tk_i1, eff_k, top_k, tid, warp_id, lane, num_warps,
            1, has_b2, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off1, partial_ids + out_off1
        );
    }
    if (has_b2) {
        const size_t out_off2 = ((size_t)2 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v2, tk_i2, eff_k, top_k, tid, warp_id, lane, num_warps,
            2, has_b3, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off2, partial_ids + out_off2
        );
    }
    if (has_b3) {
        const size_t out_off3 = ((size_t)3 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v3, tk_i3, eff_k, top_k, tid, warp_id, lane, num_warps,
            3, has_b4, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off3, partial_ids + out_off3
        );
    }
    if (has_b4) {
        const size_t out_off4 = ((size_t)4 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v4, tk_i4, eff_k, top_k, tid, warp_id, lane, num_warps,
            4, has_b5, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off4, partial_ids + out_off4
        );
    }
    if (has_b5) {
        const size_t out_off5 = ((size_t)5 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v5, tk_i5, eff_k, top_k, tid, warp_id, lane, num_warps,
            5, has_b6, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off5, partial_ids + out_off5
        );
    }
    if (has_b6) {
        const size_t out_off6 = ((size_t)6 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v6, tk_i6, eff_k, top_k, tid, warp_id, lane, num_warps,
            6, has_b7, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off6, partial_ids + out_off6
        );
    }
    if (has_b7) {
        const size_t out_off7 = ((size_t)7 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v7, tk_i7, eff_k, top_k, tid, warp_id, lane, num_warps,
            7, false, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off7, partial_ids + out_off7
        );
    }
;
}

// V10-P3: Low-SMEM, high-occupancy 170-SM persistent NVFP4 `lm_head` + Stage-1 Top-K (`1 <= top_k <= 32`)
// specialized for `B = 1..=2`:
//   - Uses ONLY 8 KiB SMEM (`s_x[2][256]`) + 2 KiB merge buffer -> 4 blocks/SM (2x occupancy vs batched!),
//     <= 72 regs, 0 spills, 32-byte `ld_cs_u8_v8_sm120`, zero-shuffle direct-fill Top-K, and greedy fast path!
// Grid: (170, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void gemv_nvfp4_lmhead_topk_b2_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,     // [B, K]
    int N,                                 // vocab_size (e.g. 248320)
    int K,                                 // hidden_size (e.g. 2048)
    int B,                                 // 1..=2
    int top_k,                             // 1..=32
    float* __restrict__ partial_vals,      // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids      // [B, gridDim.x, top_k]
) {
    if (B <= 0 || B > 2 || N <= 0 || top_k <= 0) return;

    const int tid = threadIdx.x;           // 0..255
    const int num_warps = blockDim.x >> 5; // 8 for Block=256
    const int warp_id = tid >> 5;          // 0..num_warps-1
    const int lane = tid & 31;             // 0..31
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ __align__(16) uint4 s_x[2][256]; // 8 KiB SMEM: 2 tokens x 2048 FP16
    __shared__ float s_sorted_v[8][32];         // 1 KiB SMEM
    __shared__ int32_t s_sorted_i[8][32];       // 1 KiB SMEM

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (K <= 2048) {
        const int tile_u4 = K >> 3;
        for (int bi = 0; bi < B; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
            for (int u = tid; u < tile_u4; u += blockDim.x) {
                s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
            }
        }
        __syncthreads();
    }

    float tk_v0 = neg_inf;
    float tk_v1 = neg_inf;
    int32_t tk_i0 = 0x7fffffff;
    int32_t tk_i1 = 0x7fffffff;
    float cur_min0 = neg_inf;
    float cur_min1 = neg_inf;
    int fill_cnt = 0;

    const int scales_per_row = K >> 4;
    const int k_vec = K >> 5;
    const int row_bytes = K >> 1;
    const int stride = gridDim.x * num_warps;
    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((row_bytes & 31) == 0);
    const bool has_b1 = (B > 1);

    for (int row = blockIdx.x * num_warps + warp_id; row < N; row += stride) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * row_bytes);
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (K <= 2048) {
            if (aligned_32) {
                const int k_vec2 = k_vec >> 1;
                const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
                for (int c2 = lane; c2 < k_vec2; c2 += 32) {
                    const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (c2 << 1));
                    const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + c2);
                    const uint16_t sc_pair[2] = {
                        static_cast<uint16_t>(sc_u32 & 0xFFFFu),
                        static_cast<uint16_t>(sc_u32 >> 16),
                    };
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4& raw = (h == 0) ? raw2.lo : raw2.hi;
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                        const float2 sc = fp8x2_to_f2(sc_pair[h]);
                        const int c = (c2 << 1) + h;
                        const int s0 = smem_x_swiz_u4_sm120(c, 0);
                        const int s1 = smem_x_swiz_u4_sm120(c, 1);
                        const int s2 = smem_x_swiz_u4_sm120(c, 2);
                        const int s3 = smem_x_swiz_u4_sm120(c, 3);
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                            {
                                const uint4 xr0 = s_x[0][s0];
                                const uint4 xr1 = s_x[0][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc0 = fmaf(f0.x + f0.y, sc.x, acc0);
                            }
                            if (has_b1) {
                                const uint4 xr0 = s_x[1][s0];
                                const uint4 xr1 = s_x[1][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc1 = fmaf(f0.x + f0.y, sc.x, acc1);
                            }
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                            {
                                const uint4 xr2 = s_x[0][s2];
                                const uint4 xr3 = s_x[0][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc0 = fmaf(f1.x + f1.y, sc.y, acc0);
                            }
                            if (has_b1) {
                                const uint4 xr2 = s_x[1][s2];
                                const uint4 xr3 = s_x[1][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc1 = fmaf(f1.x + f1.y, sc.y, acc1);
                            }
                        }
                    }
                }
            } else {
                for (int c = lane; c < k_vec; c += 32) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + c);
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + c));
                    const int s0 = smem_x_swiz_u4_sm120(c, 0);
                    const int s1 = smem_x_swiz_u4_sm120(c, 1);
                    const int s2 = smem_x_swiz_u4_sm120(c, 2);
                    const int s3 = smem_x_swiz_u4_sm120(c, 3);
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                        {
                            const uint4 xr0 = s_x[0][s0];
                            const uint4 xr1 = s_x[0][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc0 = fmaf(f0.x + f0.y, sc.x, acc0);
                        }
                        if (has_b1) {
                            const uint4 xr0 = s_x[1][s0];
                            const uint4 xr1 = s_x[1][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc1 = fmaf(f0.x + f0.y, sc.x, acc1);
                        }
                    }
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                        {
                            const uint4 xr2 = s_x[0][s2];
                            const uint4 xr3 = s_x[0][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc0 = fmaf(f1.x + f1.y, sc.y, acc0);
                        }
                        if (has_b1) {
                            const uint4 xr2 = s_x[1][s2];
                            const uint4 xr3 = s_x[1][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc1 = fmaf(f1.x + f1.y, sc.y, acc1);
                        }
                    }
                }
            }
        } else {
            for (int i = lane; i < k_vec; i += 32) {
                const uint4 raw = ld_cs_u4_sm120(w_row + i);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
                const int k_base = i << 5;
                {
                    const __half* xh = X_fp16 + k_base;
                    acc0 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc0));
                }
                if (has_b1) {
                    const __half* xh = X_fp16 + (size_t)K + k_base;
                    acc1 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc1));
                }
            }
        }

        if (eff_k == 1) {
            const float val0 = warp_reduce_sum(acc0) * tensor_scale;
            if (lane == 0) argmax_update_sm120(tk_v0, tk_i0, val0, row);
            if (has_b1) {
                const float val1 = warp_reduce_sum(acc1) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v1, tk_i1, val1, row);
            }
        } else {
            const float val0 = warp_reduce_sum_all_sm120(acc0) * tensor_scale;
            int fc0 = fill_cnt;
            warp_topk_insert_sm120(val0, row, eff_k, lane, tk_v0, tk_i0, cur_min0, fc0);
            if (has_b1) {
                const float val1 = warp_reduce_sum_all_sm120(acc1) * tensor_scale;
                int fc1 = fill_cnt;
                warp_topk_insert_sm120(val1, row, eff_k, lane, tk_v1, tk_i1, cur_min1, fc1);
            }
            if (fill_cnt < eff_k) ++fill_cnt;
        }
    }

    {
        const size_t out_off0 = (size_t)blockIdx.x * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v0, tk_i0, eff_k, top_k, tid, warp_id, lane, num_warps,
            0, has_b1,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off0, partial_ids + out_off0
        );
    }
    if (has_b1) {
        const size_t out_off1 = ((size_t)gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v1, tk_i1, eff_k, top_k, tid, warp_id, lane, num_warps,
            1, false,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off1, partial_ids + out_off1
        );
    }
;
}

// V11-P3: Dedicated 170-SM persistent NVFP4 `lm_head` + Stage-1 Top-K (`1 <= top_k <= 32`)
// specialized for `B = 1..=4`:
//   - Uses 16 KiB SMEM (`s_x[4][256]`) + 2 KiB merge buffer = 18 KiB total -> high occupancy!
//   - Explicit scalar registers (`tk_v0..3`, `tk_i0..3`, `cur_min0..3`) guarantee 0 stack frame, 0 spills!
//   - 32-byte `ld_cs_u8_v8_sm120`, zero-shuffle direct-fill Top-K, and greedy `eff_k == 1` fast path!
// Grid: (170, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 3) void gemv_nvfp4_lmhead_topk_b4_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,     // [B, K]
    int N,                                 // vocab_size (e.g. 248320)
    int K,                                 // hidden_size (e.g. 2048)
    int B,                                 // 1..=4
    int top_k,                             // 1..=32
    float* __restrict__ partial_vals,      // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids      // [B, gridDim.x, top_k]
) {
    if (B <= 0 || B > 4 || N <= 0 || top_k <= 0) return;

    const int tid = threadIdx.x;           // 0..255
    const int num_warps = blockDim.x >> 5; // 8 for Block=256
    const int warp_id = tid >> 5;          // 0..num_warps-1
    const int lane = tid & 31;             // 0..31
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ __align__(16) uint4 s_x[4][256]; // 16 KiB SMEM: 4 tokens x 2048 FP16
    __shared__ float s_sorted_v[8][32];         // 1 KiB SMEM
    __shared__ int32_t s_sorted_i[8][32];       // 1 KiB SMEM

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (K <= 2048) {
        const int tile_u4 = K >> 3;
        for (int bi = 0; bi < B; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
            for (int u = tid; u < tile_u4; u += blockDim.x) {
                s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
            }
        }
        __syncthreads();
    }

    float tk_v0 = neg_inf, tk_v1 = neg_inf, tk_v2 = neg_inf, tk_v3 = neg_inf;
    int32_t tk_i0 = 0x7fffffff, tk_i1 = 0x7fffffff, tk_i2 = 0x7fffffff, tk_i3 = 0x7fffffff;
    float cur_min0 = neg_inf, cur_min1 = neg_inf, cur_min2 = neg_inf, cur_min3 = neg_inf;
    int fill_cnt = 0;

    const int scales_per_row = K >> 4;
    const int k_vec = K >> 5;
    const int row_bytes = K >> 1;
    const int stride = gridDim.x * num_warps;
    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((row_bytes & 31) == 0);
    const bool has_b1 = (B > 1);
    const bool has_b2 = (B > 2);
    const bool has_b3 = (B > 3);

    for (int row = blockIdx.x * num_warps + warp_id; row < N; row += stride) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * row_bytes);
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (K <= 2048) {
            if (aligned_32) {
                const int k_vec2 = k_vec >> 1;
                const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
                for (int c2 = lane; c2 < k_vec2; c2 += 32) {
                    const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (c2 << 1));
                    const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + c2);
                    const uint16_t sc_pair[2] = {
                        static_cast<uint16_t>(sc_u32 & 0xFFFFu),
                        static_cast<uint16_t>(sc_u32 >> 16),
                    };
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4& raw = (h == 0) ? raw2.lo : raw2.hi;
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                        const float2 sc = fp8x2_to_f2(sc_pair[h]);
                        const int c = (c2 << 1) + h;
                        const int s0 = smem_x_swiz_u4_sm120(c, 0);
                        const int s1 = smem_x_swiz_u4_sm120(c, 1);
                        const int s2 = smem_x_swiz_u4_sm120(c, 2);
                        const int s3 = smem_x_swiz_u4_sm120(c, 3);
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                            {
                                const uint4 xr0 = s_x[0][s0]; const uint4 xr1 = s_x[0][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc0 = fmaf(f0.x + f0.y, sc.x, acc0);
                            }
                            if (has_b1) {
                                const uint4 xr0 = s_x[1][s0]; const uint4 xr1 = s_x[1][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc1 = fmaf(f0.x + f0.y, sc.x, acc1);
                            }
                            if (has_b2) {
                                const uint4 xr0 = s_x[2][s0]; const uint4 xr1 = s_x[2][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc2 = fmaf(f0.x + f0.y, sc.x, acc2);
                            }
                            if (has_b3) {
                                const uint4 xr0 = s_x[3][s0]; const uint4 xr1 = s_x[3][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc3 = fmaf(f0.x + f0.y, sc.x, acc3);
                            }
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                            {
                                const uint4 xr2 = s_x[0][s2]; const uint4 xr3 = s_x[0][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc0 = fmaf(f1.x + f1.y, sc.y, acc0);
                            }
                            if (has_b1) {
                                const uint4 xr2 = s_x[1][s2]; const uint4 xr3 = s_x[1][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc1 = fmaf(f1.x + f1.y, sc.y, acc1);
                            }
                            if (has_b2) {
                                const uint4 xr2 = s_x[2][s2]; const uint4 xr3 = s_x[2][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc2 = fmaf(f1.x + f1.y, sc.y, acc2);
                            }
                            if (has_b3) {
                                const uint4 xr2 = s_x[3][s2]; const uint4 xr3 = s_x[3][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc3 = fmaf(f1.x + f1.y, sc.y, acc3);
                            }
                        }
                    }
                }
            } else {
                for (int c = lane; c < k_vec; c += 32) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + c);
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + c));
                    const int s0 = smem_x_swiz_u4_sm120(c, 0);
                    const int s1 = smem_x_swiz_u4_sm120(c, 1);
                    const int s2 = smem_x_swiz_u4_sm120(c, 2);
                    const int s3 = smem_x_swiz_u4_sm120(c, 3);
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                        {
                            const uint4 xr0 = s_x[0][s0]; const uint4 xr1 = s_x[0][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc0 = fmaf(f0.x + f0.y, sc.x, acc0);
                        }
                        if (has_b1) {
                            const uint4 xr0 = s_x[1][s0]; const uint4 xr1 = s_x[1][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc1 = fmaf(f0.x + f0.y, sc.x, acc1);
                        }
                        if (has_b2) {
                            const uint4 xr0 = s_x[2][s0]; const uint4 xr1 = s_x[2][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc2 = fmaf(f0.x + f0.y, sc.x, acc2);
                        }
                        if (has_b3) {
                            const uint4 xr0 = s_x[3][s0]; const uint4 xr1 = s_x[3][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc3 = fmaf(f0.x + f0.y, sc.x, acc3);
                        }
                    }
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                        {
                            const uint4 xr2 = s_x[0][s2]; const uint4 xr3 = s_x[0][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc0 = fmaf(f1.x + f1.y, sc.y, acc0);
                        }
                        if (has_b1) {
                            const uint4 xr2 = s_x[1][s2]; const uint4 xr3 = s_x[1][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc1 = fmaf(f1.x + f1.y, sc.y, acc1);
                        }
                        if (has_b2) {
                            const uint4 xr2 = s_x[2][s2]; const uint4 xr3 = s_x[2][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc2 = fmaf(f1.x + f1.y, sc.y, acc2);
                        }
                        if (has_b3) {
                            const uint4 xr2 = s_x[3][s2]; const uint4 xr3 = s_x[3][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc3 = fmaf(f1.x + f1.y, sc.y, acc3);
                        }
                    }
                }
            }
        } else {
            for (int i = lane; i < k_vec; i += 32) {
                const uint4 raw = ld_cs_u4_sm120(w_row + i);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
                const int k_base = i << 5;
                {
                    const __half* xh = X_fp16 + k_base;
                    acc0 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc0));
                }
                if (has_b1) {
                    const __half* xh = X_fp16 + (size_t)K + k_base;
                    acc1 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc1));
                }
                if (has_b2) {
                    const __half* xh = X_fp16 + (size_t)2 * K + k_base;
                    acc2 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc2));
                }
                if (has_b3) {
                    const __half* xh = X_fp16 + (size_t)3 * K + k_base;
                    acc3 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc3));
                }
            }
        }

        if (eff_k == 1) {
            const float val0 = warp_reduce_sum(acc0) * tensor_scale;
            if (lane == 0) argmax_update_sm120(tk_v0, tk_i0, val0, row);
            if (has_b1) {
                const float val1 = warp_reduce_sum(acc1) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v1, tk_i1, val1, row);
            }
            if (has_b2) {
                const float val2 = warp_reduce_sum(acc2) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v2, tk_i2, val2, row);
            }
            if (has_b3) {
                const float val3 = warp_reduce_sum(acc3) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v3, tk_i3, val3, row);
            }
        } else {
            const float val0 = warp_reduce_sum_all_sm120(acc0) * tensor_scale;
            int fc0 = fill_cnt;
            warp_topk_insert_sm120(val0, row, eff_k, lane, tk_v0, tk_i0, cur_min0, fc0);
            if (has_b1) {
                const float val1 = warp_reduce_sum_all_sm120(acc1) * tensor_scale;
                int fc1 = fill_cnt;
                warp_topk_insert_sm120(val1, row, eff_k, lane, tk_v1, tk_i1, cur_min1, fc1);
            }
            if (has_b2) {
                const float val2 = warp_reduce_sum_all_sm120(acc2) * tensor_scale;
                int fc2 = fill_cnt;
                warp_topk_insert_sm120(val2, row, eff_k, lane, tk_v2, tk_i2, cur_min2, fc2);
            }
            if (has_b3) {
                const float val3 = warp_reduce_sum_all_sm120(acc3) * tensor_scale;
                int fc3 = fill_cnt;
                warp_topk_insert_sm120(val3, row, eff_k, lane, tk_v3, tk_i3, cur_min3, fc3);
            }
            if (fill_cnt < eff_k) ++fill_cnt;
        }
    }

    {
        const size_t out_off0 = (size_t)blockIdx.x * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v0, tk_i0, eff_k, top_k, tid, warp_id, lane, num_warps,
            0, has_b1,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off0, partial_ids + out_off0
        );
    }
    if (has_b1) {
        const size_t out_off1 = ((size_t)gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v1, tk_i1, eff_k, top_k, tid, warp_id, lane, num_warps,
            1, has_b2,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off1, partial_ids + out_off1
        );
    }
    if (has_b2) {
        const size_t out_off2 = ((size_t)2 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v2, tk_i2, eff_k, top_k, tid, warp_id, lane, num_warps,
            2, has_b3,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off2, partial_ids + out_off2
        );
    }
    if (has_b3) {
        const size_t out_off3 = ((size_t)3 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v3, tk_i3, eff_k, top_k, tid, warp_id, lane, num_warps,
            3, false,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off3, partial_ids + out_off3
        );
    }
;
}

// V10-P3: 170-SM uniform L2-resident shortlist NVFP4 `lm_head` + Stage-1 Top-K (`1 <= top_k <= 32`)
// for B=1 MTP:
//   - Uses 32-byte dual `ld_evict_last_u4_sm120` unrolled pairs + 32-bit scale pairs (`L2::evict_last`)!
//   - Zero-shuffle direct-fill Top-K eliminates 100% of shortlist Top-32 shuffle storms!
//   - Greedy `eff_k == 1` fast path + 1-barrier `block_merge_warps_topk_sm120`!
// Grid: (170, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void gemv_nvfp4_lmhead_shortlist_topk_b1_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,        // [K]
    const int32_t* __restrict__ shortlist_ids,// [N_short]
    int N_short,
    int K,
    int top_k,                                // 1..=32
    float* __restrict__ partial_vals,         // [gridDim.x, top_k]
    int32_t* __restrict__ partial_ids         // [gridDim.x, top_k]
) {
    if (N_short <= 0 || top_k <= 0) return;

    const int tid = threadIdx.x;           // 0..255 (or 0..127)
    const int num_warps = blockDim.x >> 5; // 8 for Block=256, 4 for Block=128
    const int warp_id = tid >> 5;          // 0..num_warps-1
    const int lane = tid & 31;             // 0..31
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ __align__(16) uint4 s_x[256]; // 4 KiB SMEM for B=1 X_fp16[2048]
    __shared__ float s_sorted_v[8][32];      // 1 KiB SMEM
    __shared__ int32_t s_sorted_i[8][32];    // 1 KiB SMEM

    pdl_wait_primary();

    if (K <= 2048) {
        const int tile_u4 = K >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16);
        for (int u = tid; u < tile_u4; u += blockDim.x) {
            s_x[smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
        }
        __syncthreads();
    }

    float tk_v = neg_inf;
    int32_t tk_i = 0x7fffffff;
    float cur_min = neg_inf;
    int fill_cnt = 0;

    const int scales_per_row = K >> 4;
    const int k_vec = K >> 5;
    const int row_bytes = K >> 1;
    const int stride = gridDim.x * num_warps;
    const bool even_vec = ((k_vec & 1) == 0);

    for (int idx = blockIdx.x * num_warps + warp_id; idx < N_short; idx += stride) {
        const int32_t row = shortlist_ids[idx];
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * row_bytes);
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

        float acc = 0.0f;
        if (K <= 2048 && even_vec) {
            const int k_vec2 = k_vec >> 1;
            const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
            for (int c2 = lane; c2 < k_vec2; c2 += 32) {
                // 32-byte dual L2::evict_last + L2::256B unrolled pair matching LDG.256 throughput!
                const uint4 raw0 = ld_evict_last_u4_sm120(w_row + (c2 << 1));
                const uint4 raw1 = ld_evict_last_u4_sm120(w_row + (c2 << 1) + 1);
                const uint32_t sc_u32 = s_row_u32[c2];
                const uint16_t sc_pair[2] = {
                    static_cast<uint16_t>(sc_u32 & 0xFFFFu),
                    static_cast<uint16_t>(sc_u32 >> 16),
                };
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4& raw = (h == 0) ? raw0 : raw1;
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                    const float2 sc = fp8x2_to_f2(sc_pair[h]);
                    const int c = (c2 << 1) + h;
                    const uint4 xr0 = s_x[smem_x_swiz_u4_sm120(c, 0)];
                    const uint4 xr1 = s_x[smem_x_swiz_u4_sm120(c, 1)];
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                    __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), x0[0]);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), x0[1], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), x0[2], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), x0[3], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), x1[0], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), x1[1], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), x1[2], a0);
                    a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), x1[3], a0);
                    const float2 f0 = __half22float2(a0);

                    const uint4 xr2 = s_x[smem_x_swiz_u4_sm120(c, 2)];
                    const uint4 xr3 = s_x[smem_x_swiz_u4_sm120(c, 3)];
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                    __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[8]),  x2[0]);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[9]),  x2[1], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[10]), x2[2], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[11]), x2[3], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[12]), x3[0], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[13]), x3[1], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[14]), x3[2], a1);
                    a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[15]), x3[3], a1);
                    const float2 f1 = __half22float2(a1);
                    acc = fmaf(f0.x + f0.y, sc.x, fmaf(f1.x + f1.y, sc.y, acc));
                }
            }
        } else if (K <= 2048) {
            for (int c = lane; c < k_vec; c += 32) {
                const uint4 raw = ld_evict_last_u4_sm120(w_row + c);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(s_row[c]);
                const uint4 xr0 = s_x[smem_x_swiz_u4_sm120(c, 0)];
                const uint4 xr1 = s_x[smem_x_swiz_u4_sm120(c, 1)];
                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), x0[0]);
                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), x0[1], a0);
                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), x0[2], a0);
                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), x0[3], a0);
                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), x1[0], a0);
                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), x1[1], a0);
                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), x1[2], a0);
                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), x1[3], a0);
                const float2 f0 = __half22float2(a0);

                const uint4 xr2 = s_x[smem_x_swiz_u4_sm120(c, 2)];
                const uint4 xr3 = s_x[smem_x_swiz_u4_sm120(c, 3)];
                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[8]),  x2[0]);
                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[9]),  x2[1], a1);
                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[10]), x2[2], a1);
                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[11]), x2[3], a1);
                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[12]), x3[0], a1);
                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[13]), x3[1], a1);
                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[14]), x3[2], a1);
                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[15]), x3[3], a1);
                const float2 f1 = __half22float2(a1);
                acc = fmaf(f0.x + f0.y, sc.x, fmaf(f1.x + f1.y, sc.y, acc));
            }
        } else {
            for (int i = lane; i < k_vec; i += 32) {
                const uint4 raw = ld_evict_last_u4_sm120(w_row + i);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(s_row[i]);
                const __half* xh = X_fp16 + (i << 5);
                const float g0 = dot16_fp4_fp16x_h2_sm120(bytes, xh);
                const float g1 = dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16);
                acc = fmaf(g0, sc.x, fmaf(g1, sc.y, acc));
            }
        }

        if (eff_k == 1) {
            const float val = warp_reduce_sum(acc) * tensor_scale;
            if (lane == 0) {
                argmax_update_sm120(tk_v, tk_i, val, row);
            }
        } else {
            const float val = warp_reduce_sum_all_sm120(acc) * tensor_scale;
            warp_topk_insert_sm120(val, row, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
        }
    }

    const size_t out_off = (size_t)blockIdx.x * (size_t)top_k;
    block_merge_warps_topk_sm120(
        tk_v, tk_i, eff_k, top_k, tid, warp_id, lane, num_warps,
        0, false,
        s_sorted_v, s_sorted_i,
        partial_vals + out_off, partial_ids + out_off
    );

    pdl_launch_dependents();
}

// V8-P4: Stage-2 exact merge of `num_partials` partial Top-K lists + `inv_temp` softmax +
// `min_p` + `top_p` nucleus filter + renormalization + optional Philox-4x32-10 sample!
//   - Reads `inv_temp, top_p, min_p` from `d_sample_f32[0..2]` and `seed_lo, seed_hi, step,
//     top_k_eff` from `d_rng_u32[0..3]` so ONE CUDA Graph works for ANY sampling params & seed!
// Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void gpu_topk_softmax_filter_reduce(
    const float* __restrict__ partial_vals,    // [B, num_partials, partial_top_k]
    const int32_t* __restrict__ partial_ids,   // [B, num_partials, partial_top_k]
    int num_partials,
    int partial_top_k,
    const float* __restrict__ d_sample_f32,    // [3]: [inv_temp, top_p, min_p]
    const uint32_t* __restrict__ d_rng_u32,    // [4]: [seed_lo, seed_hi, step, top_k_eff]
    uint32_t rng_substream,
    int32_t* __restrict__ out_ids,             // [B, 32]
    float* __restrict__ out_probs,             // [B, 32]
    int32_t* __restrict__ out_lens,            // [B]
    int32_t* __restrict__ out_sampled_ids,     // [B] (nullable)
    int B
) {
    const int b = blockIdx.x;
    if (b >= B || num_partials <= 0 || partial_top_k <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int s_wt[8];
    __shared__ float s_top_v[32];
    __shared__ int32_t s_top_i[32];
    __shared__ int s_win_t;
    __shared__ int s_valid_k;

    pdl_wait_primary();

    const float inv_temp = d_sample_f32[0];
    const float top_p = d_sample_f32[1];
    const float min_p = d_sample_f32[2];
    const uint32_t seed_lo = d_rng_u32[0];
    const uint32_t seed_hi = d_rng_u32[1];
    const uint32_t rng_step = d_rng_u32[2];
    const int k_req_raw = static_cast<int>(d_rng_u32[3]);
    const int max_k = (partial_top_k > 32) ? 32 : partial_top_k;
    int k_eff = (k_req_raw <= 0) ? max_k : ((k_req_raw > max_k) ? max_k : k_req_raw);
    if (inv_temp <= 0.0f) {
        k_eff = 1; // Greedy fast path: only 1 global argmax pass!
    }

    const size_t batch_stride = (size_t)num_partials * (size_t)partial_top_k;
    const float* p_vals = partial_vals + (size_t)b * batch_stride;
    const int32_t* p_ids = partial_ids + (size_t)b * batch_stride;

    if (tid == 0) s_valid_k = 0;
    __syncthreads();

    if (num_partials <= 256) {
        // O(1)-per-iter sorted-cursor merge across <= 256 descending partial lists.
        int cur = 0;
        const size_t my_base = (size_t)tid * (size_t)partial_top_k;
        float my_v = neg_inf;
        int32_t my_i = 0x7fffffff;
        if (tid < num_partials) {
            const int32_t cid = p_ids[my_base];
            if (cid >= 0 && cid != 0x7fffffff) {
                my_v = p_vals[my_base];
                my_i = cid;
            }
        }

        for (int r = 0; r < k_eff; ++r) {
            float bv = my_v;
            int32_t bi = my_i;
            int bt = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int ot = __shfl_down_sync(0xffffffffu, bt, off);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bt = ot;
                }
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
                s_wt[warp_id] = bt;
            }
            __syncthreads();

            if (tid < 32) {
                float wv = (tid < 8) ? s_wv[tid] : neg_inf;
                int32_t wi = (tid < 8) ? s_wi[tid] : 0x7fffffff;
                int wt = (tid < 8) ? s_wt[tid] : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    const int ot = __shfl_down_sync(0xffffffffu, wt, off);
                    if ((ov > wv) || (ov == wv && oi < wi)) {
                        wv = ov;
                        wi = oi;
                        wt = ot;
                    }
                }
                if (tid == 0) {
                    s_top_v[r] = wv;
                    s_top_i[r] = wi;
                    s_win_t = (wi != 0x7fffffff) ? wt : -1;
                    if (wi != 0x7fffffff) {
                        s_valid_k = r + 1;
                    }
                }
            }
            __syncthreads();

            if (r + 1 < k_eff && tid == s_win_t) {
                ++cur;
                if (cur < partial_top_k) {
                    const int32_t cid = p_ids[my_base + cur];
                    if (cid >= 0 && cid != 0x7fffffff) {
                        my_v = p_vals[my_base + cur];
                        my_i = cid;
                    } else {
                        my_v = neg_inf;
                        my_i = 0x7fffffff;
                    }
                } else {
                    my_v = neg_inf;
                    my_i = 0x7fffffff;
                }
            }
        }
    } else if (num_partials <= 1024) {
        // V12-B: O(1)-per-iter 4-slot sorted-cursor merge across 257..=1024 descending partial lists
        // (covers 3x-occupancy num_partials = 510 across 170 SMs with ZERO extra SMEM and ZERO spills!).
        int cur0 = 0, cur1 = 0, cur2 = 0, cur3 = 0;
        float v0 = neg_inf, v1 = neg_inf, v2 = neg_inf, v3 = neg_inf;
        int32_t i0 = 0x7fffffff, i1 = 0x7fffffff, i2 = 0x7fffffff, i3 = 0x7fffffff;

        {
            const size_t b0 = (size_t)tid * (size_t)partial_top_k;
            const int32_t cid0 = p_ids[b0];
            if (cid0 >= 0 && cid0 != 0x7fffffff) { v0 = p_vals[b0]; i0 = cid0; }
        }
        if (tid + 256 < num_partials) {
            const size_t b1 = (size_t)(tid + 256) * (size_t)partial_top_k;
            const int32_t cid1 = p_ids[b1];
            if (cid1 >= 0 && cid1 != 0x7fffffff) { v1 = p_vals[b1]; i1 = cid1; }
        }
        if (tid + 512 < num_partials) {
            const size_t b2 = (size_t)(tid + 512) * (size_t)partial_top_k;
            const int32_t cid2 = p_ids[b2];
            if (cid2 >= 0 && cid2 != 0x7fffffff) { v2 = p_vals[b2]; i2 = cid2; }
        }
        if (tid + 768 < num_partials) {
            const size_t b3 = (size_t)(tid + 768) * (size_t)partial_top_k;
            const int32_t cid3 = p_ids[b3];
            if (cid3 >= 0 && cid3 != 0x7fffffff) { v3 = p_vals[b3]; i3 = cid3; }
        }

        for (int r = 0; r < k_eff; ++r) {
            float bv = v0;
            int32_t bi = i0;
            int bt = tid;
            if ((v1 > bv) || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; bt = tid + 256; }
            if ((v2 > bv) || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; bt = tid + 512; }
            if ((v3 > bv) || (v3 == bv && i3 < bi)) { bv = v3; bi = i3; bt = tid + 768; }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int ot = __shfl_down_sync(0xffffffffu, bt, off);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bt = ot;
                }
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
                s_wt[warp_id] = bt;
            }
            __syncthreads();

            if (tid < 32) {
                float wv = (tid < 8) ? s_wv[tid] : neg_inf;
                int32_t wi = (tid < 8) ? s_wi[tid] : 0x7fffffff;
                int wt = (tid < 8) ? s_wt[tid] : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    const int ot = __shfl_down_sync(0xffffffffu, wt, off);
                    if ((ov > wv) || (ov == wv && oi < wi)) {
                        wv = ov;
                        wi = oi;
                        wt = ot;
                    }
                }
                if (tid == 0) {
                    s_top_v[r] = wv;
                    s_top_i[r] = wi;
                    s_win_t = (wi != 0x7fffffff) ? wt : -1;
                    if (wi != 0x7fffffff) {
                        s_valid_k = r + 1;
                    }
                }
            }
            __syncthreads();

            if (r + 1 < k_eff) {
                const int win_p = s_win_t;
                if (win_p >= 0 && (win_p & 255) == tid) {
                    const int ws = win_p >> 8;
                    const size_t base = (size_t)win_p * (size_t)partial_top_k;
                    int next_cur = 0;
                    if (ws == 0) { next_cur = ++cur0; }
                    else if (ws == 1) { next_cur = ++cur1; }
                    else if (ws == 2) { next_cur = ++cur2; }
                    else { next_cur = ++cur3; }
                    float nv = neg_inf;
                    int32_t ni = 0x7fffffff;
                    if (next_cur < partial_top_k) {
                        const int32_t cid = p_ids[base + next_cur];
                        if (cid >= 0 && cid != 0x7fffffff) {
                            nv = p_vals[base + next_cur];
                            ni = cid;
                        }
                    }
                    if (ws == 0) { v0 = nv; i0 = ni; }
                    else if (ws == 1) { v1 = nv; i1 = ni; }
                    else if (ws == 2) { v2 = nv; i2 = ni; }
                    else { v3 = nv; i3 = ni; }
                }
            }
        }
    } else {
        // General fallback for num_partials > 1024: scan all candidates excluding already-picked IDs.
        const int total_cands = num_partials * partial_top_k;
        for (int r = 0; r < k_eff; ++r) {
            float bv = neg_inf;
            int32_t bi = 0x7fffffff;
            for (int idx = tid; idx < total_cands; idx += 256) {
                const int32_t cid = p_ids[idx];
                if (cid < 0 || cid == 0x7fffffff) continue;
                bool used = false;
                for (int p = 0; p < r; ++p) {
                    if (s_top_i[p] == cid) {
                        used = true;
                        break;
                    }
                }
                if (!used) {
                    argmax_update_sm120(bv, bi, p_vals[idx], cid);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
            }
            __syncthreads();

            if (tid < 32) {
                float wv = (tid < 8) ? s_wv[tid] : neg_inf;
                int32_t wi = (tid < 8) ? s_wi[tid] : 0x7fffffff;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    argmax_update_sm120(wv, wi, ov, oi);
                }
                if (tid == 0) {
                    s_top_v[r] = wv;
                    s_top_i[r] = wi;
                    if (wi != 0x7fffffff) {
                        s_valid_k = r + 1;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Warp 0 performs exact softmax + min_p + top_p nucleus filter + renorm + optional Philox sample!
    if (tid < 32) {
        const int valid_k = s_valid_k;
        const int32_t id_i = (tid < valid_k) ? s_top_i[tid] : -1;
        const float v_i = (tid < valid_k) ? s_top_v[tid] : neg_inf;

        if (inv_temp <= 0.0f || valid_k <= 1) {
            const int m = (valid_k > 0) ? 1 : 0;
            out_ids[(size_t)b * 32 + tid] = (tid < m) ? id_i : -1;
            out_probs[(size_t)b * 32 + tid] = (tid < m) ? 1.0f : 0.0f;
            if (tid == 0) {
                out_lens[b] = m;
                if (out_sampled_ids != nullptr) {
                    out_sampled_ids[b] = (m > 0) ? id_i : -1;
                }
            }
        } else {
            const float v_max = s_top_v[0];
            float p = (tid < valid_k) ? __expf((v_i - v_max) * inv_temp) : 0.0f;
            const float sum_p = warp_reduce_sum_all_sm120(p);
            p = (sum_p > 0.0f) ? (p / sum_p) : ((tid == 0) ? 1.0f : 0.0f);

            const float p_max = __shfl_sync(0xffffffffu, p, 0);
            if (min_p > 0.0f && tid > 0 && p < min_p * p_max) {
                p = 0.0f;
            }

            // Inclusive prefix sum for nucleus top_p cutoff (keeps first token crossing top_p).
            float cdf = p;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                if (tid >= off) cdf += prev;
            }
            const float prev_cdf = cdf - p;
            const bool keep = (tid == 0) || (tid < valid_k && p > 0.0f && (top_p >= 1.0f || prev_cdf < top_p));
            if (!keep) p = 0.0f;

            const uint32_t keep_mask = __ballot_sync(0xffffffffu, keep);
            const int m = __popc(keep_mask);
            const float renorm_sum = warp_reduce_sum_all_sm120(p);
            p = (keep && renorm_sum > 0.0f) ? (p / renorm_sum) : 0.0f;

            out_ids[(size_t)b * 32 + tid] = (tid < m) ? id_i : -1;
            out_probs[(size_t)b * 32 + tid] = (tid < m) ? p : 0.0f;
            if (tid == 0) {
                out_lens[b] = m;
            }

            if (out_sampled_ids != nullptr) {
                float scdf = p;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, scdf, off);
                    if (tid >= off) scdf += prev;
                }
                const float u = philox_u01_sm120(seed_lo, seed_hi, rng_step + static_cast<uint32_t>(b), rng_substream);
                const uint32_t mask = __ballot_sync(0xffffffffu, tid < m && scdf > u);
                const int pick = (mask != 0u) ? (__ffs(mask) - 1) : (m - 1);
                const int32_t sampled = __shfl_sync(0xffffffffu, id_i, pick);
                if (tid == 0) {
                    out_sampled_ids[b] = sampled;
                }
            }
        }
    }

    pdl_launch_dependents();
}

// V8-P4: 1-warp exact lossless speculative rejection sampling for `k_drafts = 1..=7` (`B = k + 1 <= 8`):
//   - Works for T = 0.0 greedy, T > 0 stochastic MTP drafts, AND point-mass JSON/N-gram drafts
//     (either `draft_lens[j] == 1, draft_probs[j, 0] == 1.0` OR `draft_ids == nullptr`)!
//   - 100% CUDA Graph safe, writes ONLY `out_accepted_ids[0..k_drafts]` + `out_num_accepted[0]`!
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 1) void gpu_mtp_stochastic_verify(
    const int32_t* __restrict__ target_ids,    // [k_drafts + 1, 32]
    const float* __restrict__ target_probs,    // [k_drafts + 1, 32]
    const int32_t* __restrict__ target_lens,   // [k_drafts + 1]
    const int32_t* __restrict__ draft_tokens,  // [k_drafts]
    const int32_t* __restrict__ draft_ids,     // [k_drafts, 32] (nullable -> point-mass q=1.0)
    const float* __restrict__ draft_probs,     // [k_drafts, 32] (nullable -> point-mass q=1.0)
    const int32_t* __restrict__ draft_lens,    // [k_drafts]     (nullable -> point-mass q=1.0)
    const float* __restrict__ d_sample_f32,    // [3]: [inv_temp, top_p, min_p]
    const uint32_t* __restrict__ d_rng_u32,    // [4]: [seed_lo, seed_hi, step, top_k_eff]
    int32_t* __restrict__ out_accepted_ids,    // [k_drafts + 1]
    int32_t* __restrict__ out_num_accepted,    // [1]
    int k_drafts                               // 0..=7
) {
    pdl_wait_primary();

    if (blockIdx.x == 0) {
        const int lane = threadIdx.x; // 0..31
        const float inv_temp = d_sample_f32[0];
        const uint32_t seed_lo = d_rng_u32[0];
        const uint32_t seed_hi = d_rng_u32[1];
        const uint32_t rng_step = d_rng_u32[2];
        const bool has_draft_dist =
            (draft_ids != nullptr) && (draft_probs != nullptr) && (draft_lens != nullptr);

        if (inv_temp <= 0.0f) {
            if (lane == 0) {
                int accepted = 0;
                bool diverged = false;
                for (int j = 0; j < k_drafts; ++j) {
                    const int32_t tgt = target_ids[(size_t)j * 32];
                    out_accepted_ids[accepted++] = tgt;
                    if (draft_tokens[j] != tgt) {
                        diverged = true;
                        break;
                    }
                }
                if (!diverged) {
                    out_accepted_ids[accepted++] = target_ids[(size_t)k_drafts * 32];
                }
                out_num_accepted[0] = accepted;
            }
        } else {
            bool rejected = false;
            for (int j = 0; j < k_drafts; ++j) {
                const int32_t d_tok = draft_tokens[j];
                const int t_len = min(max(target_lens[j], 0), 32);
                const int32_t t_id = (lane < t_len) ? target_ids[(size_t)j * 32 + lane] : -1;
                const float t_p = (lane < t_len) ? target_probs[(size_t)j * 32 + lane] : 0.0f;
                const float p_t = warp_reduce_sum_all_sm120((lane < t_len && t_id == d_tok) ? t_p : 0.0f);

                int d_len = 1;
                float q_d = 1.0f;
                if (has_draft_dist) {
                    d_len = min(max(draft_lens[j], 0), 32);
                    const int32_t d_id = (lane < d_len) ? draft_ids[(size_t)j * 32 + lane] : -1;
                    const float d_p = (lane < d_len) ? draft_probs[(size_t)j * 32 + lane] : 0.0f;
                    q_d = warp_reduce_sum_all_sm120((lane < d_len && d_id == d_tok) ? d_p : 0.0f);
                }

                const float u = philox_u01_sm120(seed_lo, seed_hi, rng_step, static_cast<uint32_t>(j));
                if (q_d > 0.0f && u * q_d < p_t) {
                    if (lane == 0) {
                        out_accepted_ids[j] = d_tok;
                    }
                } else {
                    float q_i = 0.0f;
                    if (lane < t_len) {
                        if (has_draft_dist) {
                            for (int d = 0; d < d_len; ++d) {
                                if (draft_ids[(size_t)j * 32 + d] == t_id) {
                                    q_i = draft_probs[(size_t)j * 32 + d];
                                    break;
                                }
                            }
                        } else if (t_id == d_tok) {
                            q_i = 1.0f;
                        }
                    }
                    const float r_i = (lane < t_len) ? fmaxf(0.0f, t_p - q_i) : 0.0f;
                    const float r_sum = warp_reduce_sum_all_sm120(r_i);
                    const float prob_i = (r_sum > 1e-12f) ? (r_i / r_sum) : t_p;

                    float cdf = prob_i;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                        if (lane >= off) cdf += prev;
                    }
                    const float u2 = philox_u01_sm120(seed_lo, seed_hi, rng_step, static_cast<uint32_t>(j + 16));
                    const uint32_t mask = __ballot_sync(0xffffffffu, lane < t_len && cdf > u2);
                    const int pick = (mask != 0u) ? (__ffs(mask) - 1) : max(t_len - 1, 0);
                    const int32_t corr = __shfl_sync(0xffffffffu, t_id, pick);
                    if (lane == 0) {
                        out_accepted_ids[j] = corr;
                        out_num_accepted[0] = j + 1;
                    }
                    rejected = true;
                    break;
                }
            }

            if (!rejected) {
                const int t_len = min(max(target_lens[k_drafts], 1), 32);
                const int32_t t_id = (lane < t_len) ? target_ids[(size_t)k_drafts * 32 + lane] : -1;
                const float t_p = (lane < t_len) ? target_probs[(size_t)k_drafts * 32 + lane] : 0.0f;

                float cdf = t_p;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                    if (lane >= off) cdf += prev;
                }
                const float u_bonus = philox_u01_sm120(seed_lo, seed_hi, rng_step, 31u);
                const uint32_t mask = __ballot_sync(0xffffffffu, lane < t_len && cdf > u_bonus);
                const int pick = (mask != 0u) ? (__ffs(mask) - 1) : (t_len - 1);
                const int32_t bonus = __shfl_sync(0xffffffffu, t_id, pick);
                if (lane == 0) {
                    out_accepted_ids[k_drafts] = bonus;
                    out_num_accepted[0] = k_drafts + 1;
                }
            }
        }
    }

    trace_stamp_slot_v13_sm120(PERENCE_TRACE_VERIFY_END);
    pdl_launch_dependents();
}

// ============================================================================
// V9: SINGLE-GRAPH MULTI-STEP MTP KERNELS + PING-PONG S_A/S_B & COMPACT REPLAY
// ============================================================================

// V9-4A: 1-warp GPU-side MTP control & Top-K draft state advance so `sync + k=3 MTP draft steps`
// run in ONE single `cuGraphLaunch` with ZERO intermediate host H2D/D2D copies!
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 1) void mtp_advance_ctrl_sm120(
    int32_t* __restrict__ d_mtp_ctrl,          // [3]: [tok_id, rope_pos, kv_pos]
    const int32_t* __restrict__ d_sampled_tok, // [1]: sampled token from this MTP step
    int32_t* __restrict__ d_draft_tokens,      // [k_drafts] (nullable)
    const int32_t* __restrict__ step_ids,      // [32] (nullable)
    const float* __restrict__ step_probs,      // [32] (nullable)
    const int32_t* __restrict__ step_lens,     // [1]  (nullable)
    int32_t* __restrict__ draft_ids,           // [k_drafts, 32] (nullable)
    float* __restrict__ draft_probs,           // [k_drafts, 32] (nullable)
    int32_t* __restrict__ draft_lens,          // [k_drafts]     (nullable)
    int step_idx,
    int adv_kv_delta
) {
    pdl_wait_primary();
    trace_stamp_slot_v13_sm120((step_idx < 0) ? PERENCE_TRACE_DRAFT_BEGIN : PERENCE_TRACE_DRAFT_END);

    if (blockIdx.x == 0) {
        const int lane = threadIdx.x; // 0..31
        if (lane == 0) {
            const int32_t tok = d_sampled_tok[0];
            d_mtp_ctrl[0] = tok;
            d_mtp_ctrl[1] += adv_kv_delta;
            d_mtp_ctrl[2] += adv_kv_delta;
            if (d_draft_tokens != nullptr && step_idx >= 0) {
                d_draft_tokens[step_idx] = tok;
            }
            if (step_lens != nullptr && draft_lens != nullptr && step_idx >= 0) {
                draft_lens[step_idx] = step_lens[0];
            }
        }
        if (step_idx >= 0) {
            const size_t dst_off = (size_t)step_idx * 32 + (size_t)lane;
            if (step_ids != nullptr && draft_ids != nullptr) {
                draft_ids[dst_off] = step_ids[lane];
            }
            if (step_probs != nullptr && draft_probs != nullptr) {
                draft_probs[dst_off] = step_probs[lane];
            }
        }
    }

    pdl_launch_dependents();
}

// V9-4B: Fused MTP direct embedding lookup + Gemma RMSNorm (`pre_fc_norm_embedding`) -> FP16 AND
// 4-stream grouped Gemma RMSNorm (`pre_fc_norm_hidden`) on `hc_streams` -> FP16 in ONE launch!
// Eliminates 4x embed replication, `sync_b` D2D memcpys, and standalone F32->FP16 conversions.
// Grid: (sync_b * 4, 1, 1) [or (max(4, sync_b * 4), 1, 1)], Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_mtp_embed_and_norm_fp16_sm120(
    const __nv_bfloat16* __restrict__ embed_w,    // [vocab, 2048] bf16
    const int32_t* __restrict__ d_tok_ids,        // [sync_b] i32 (or d_mtp_ctrl when use_dev_tok_from_ctrl != 0)
    const float* __restrict__ hc_streams,         // [sync_b, 4, 2048] f32
    const __nv_bfloat16* __restrict__ norm_emb_w, // [2048] bf16
    const __nv_bfloat16* __restrict__ norm_hid_w, // [4, 2048] bf16
    __half* __restrict__ emb_norm_fp16,           // [sync_b, 2048] f16
    __half* __restrict__ hid_norm_fp16,           // [sync_b, 4, 2048] f16
    float eps,
    int sync_b,
    int use_dev_tok_from_ctrl
) {
    const int b = static_cast<int>(blockIdx.x) >> 2; // 0..sync_b-1
    const int s = static_cast<int>(blockIdx.x) & 3;  // 0..3
    if (sync_b <= 0 || b >= sync_b) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ float s_sum[8];

    pdl_wait_primary();

    // 1. Stream `s` of `hc_streams[b, s, 0..2048]` -> Gemma RMSNorm (`norm_hid_w[s]`) -> `hid_norm_fp16`.
    {
        const size_t h_off = ((size_t)b * 4 + (size_t)s) * 2048 + (size_t)(tid << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(hc_streams + h_off);
        const float4 x1 = *reinterpret_cast<const float4*>(hc_streams + h_off + 4);
        const float sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, x0.w * x0.w)))
                       + fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, x1.w * x1.w)));
        const float ws = warp_reduce_sum(sq);
        if (lane == 0) s_sum[warp_id] = ws;
        __syncthreads();
        if (tid < 32) {
            float tot = (tid < 8) ? s_sum[tid] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (tid == 0) s_sum[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv = s_sum[0];

        const uint4 wraw = *reinterpret_cast<const uint4*>(norm_hid_w + (size_t)s * 2048 + (tid << 3));
        const __nv_bfloat162* wbf = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        const float2 w0 = __bfloat1622float2(wbf[0]);
        const float2 w1 = __bfloat1622float2(wbf[1]);
        const float2 w2 = __bfloat1622float2(wbf[2]);
        const float2 w3 = __bfloat1622float2(wbf[3]);

        uint4 out_u4;
        __half2* oh = reinterpret_cast<__half2*>(&out_u4);
        oh[0] = __floats2half2_rn(x0.x * inv * (1.0f + w0.x), x0.y * inv * (1.0f + w0.y));
        oh[1] = __floats2half2_rn(x0.z * inv * (1.0f + w1.x), x0.w * inv * (1.0f + w1.y));
        oh[2] = __floats2half2_rn(x1.x * inv * (1.0f + w2.x), x1.y * inv * (1.0f + w2.y));
        oh[3] = __floats2half2_rn(x1.z * inv * (1.0f + w3.x), x1.w * inv * (1.0f + w3.y));
        *reinterpret_cast<uint4*>(hid_norm_fp16 + h_off) = out_u4;
    }

    // 2. Leader stream block (`s == 0`) directly embeds `d_tok_ids[b]` -> Gemma RMSNorm -> `emb_norm_fp16`.
    if (s == 0) {
        const int32_t tok = (use_dev_tok_from_ctrl != 0 && sync_b == 1) ? d_tok_ids[0] : d_tok_ids[b];
        const uint4 eraw = *reinterpret_cast<const uint4*>(
            embed_w + (size_t)tok * 2048 + (size_t)(tid << 3)
        );
        const __nv_bfloat162* ebf = reinterpret_cast<const __nv_bfloat162*>(&eraw);
        const float2 e0 = __bfloat1622float2(ebf[0]);
        const float2 e1 = __bfloat1622float2(ebf[1]);
        const float2 e2 = __bfloat1622float2(ebf[2]);
        const float2 e3 = __bfloat1622float2(ebf[3]);

        const float sq = fmaf(e0.x, e0.x, fmaf(e0.y, e0.y, fmaf(e1.x, e1.x, e1.y * e1.y)))
                       + fmaf(e2.x, e2.x, fmaf(e2.y, e2.y, fmaf(e3.x, e3.x, e3.y * e3.y)));
        const float ws = warp_reduce_sum(sq);
        if (lane == 0) s_sum[warp_id] = ws;
        __syncthreads();
        if (tid < 32) {
            float tot = (tid < 8) ? s_sum[tid] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (tid == 0) s_sum[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv = s_sum[0];

        const uint4 wraw = *reinterpret_cast<const uint4*>(norm_emb_w + (size_t)(tid << 3));
        const __nv_bfloat162* wbf = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        const float2 w0 = __bfloat1622float2(wbf[0]);
        const float2 w1 = __bfloat1622float2(wbf[1]);
        const float2 w2 = __bfloat1622float2(wbf[2]);
        const float2 w3 = __bfloat1622float2(wbf[3]);

        uint4 out_u4;
        __half2* oh = reinterpret_cast<__half2*>(&out_u4);
        oh[0] = __floats2half2_rn(e0.x * inv * (1.0f + w0.x), e0.y * inv * (1.0f + w0.y));
        oh[1] = __floats2half2_rn(e1.x * inv * (1.0f + w1.x), e1.y * inv * (1.0f + w1.y));
        oh[2] = __floats2half2_rn(e2.x * inv * (1.0f + w2.x), e2.y * inv * (1.0f + w2.y));
        oh[3] = __floats2half2_rn(e3.x * inv * (1.0f + w3.x), e3.y * inv * (1.0f + w3.y));
        *reinterpret_cast<uint4*>(emb_norm_fp16 + (size_t)b * 2048 + (size_t)(tid << 3)) = out_u4;
    }

    pdl_launch_dependents();
}

// V9-4C: Fused MTP `fc_embedding [2048, 2048]` + `fc_hidden [2048, 2048]` + broadcast add into
// `hc_out [sync_b, 4, 2048]` in FP16x2, reading BOTH weight matrices strictly ONCE for ANY
// `sync_b = 1..=8` using L2-persistent `ld_evict_last_u4_sm120` (0 spills!).
// Grid: (512, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 3) void fused_mtp_fc_add_hc_sm120(
    const uint8_t* __restrict__ W_emb_u8,      // [2048, 1024] packed NVFP4
    const uint8_t* __restrict__ W_emb_sc,      // [2048, 128] FP8 E4M3 scales
    float emb_ts,
    const uint8_t* __restrict__ W_hid_u8,      // [2048, 1024] packed NVFP4
    const uint8_t* __restrict__ W_hid_sc,      // [2048, 128] FP8 E4M3 scales
    float hid_ts,
    const __half* __restrict__ emb_norm_fp16,  // [sync_b, 2048] f16
    const __half* __restrict__ hid_norm_fp16,  // [sync_b, 4, 2048] f16
    float* __restrict__ hc_out,                // [sync_b, 4, 2048] f32
    int sync_b
) {
    if (sync_b <= 0 || blockIdx.x >= 512) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;

    __shared__ __align__(16) uint4 s_x[8][256]; // 32 KiB XOR-swizzled FP16 activations
    __shared__ float s_emb_val[4][8];           // 128 B: fc_embedding output per (warp_row, b)

    const int u0 = tid;
    const int u1 = tid + 128;
    const int sw0 = smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3);
    const int sw1 = smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3);

    pdl_wait_primary();

    // Load `W_emb[row]` ONCE into registers (10 regs) using L2::evict_last!
    const uint4* w_emb_row = reinterpret_cast<const uint4*>(W_emb_u8 + (size_t)row * 1024);
    const uint16_t* s_emb_row = reinterpret_cast<const uint16_t*>(W_emb_sc + (size_t)row * 128);
    const uint4 emb_r0 = ld_evict_last_u4_sm120(w_emb_row + lane);
    const uint4 emb_r1 = ld_evict_last_u4_sm120(w_emb_row + lane + 32);
    const uint16_t emb_s0 = s_emb_row[lane];
    const uint16_t emb_s1 = s_emb_row[lane + 32];

    // Stage `emb_norm_fp16[0..sync_b-1]` (up to 8 tokens) and compute `fc_embedding` in ONE pass.
    const int eff_b = (sync_b <= 8) ? sync_b : 8;
    for (int bi = 0; bi < eff_b; ++bi) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(emb_norm_fp16 + (size_t)bi * 2048);
        s_x[bi][sw0] = x_u4[u0];
        s_x[bi][sw1] = x_u4[u1];
    }
    __syncthreads();

    {
        float acc[8];
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

        #pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            const uint4 raw = (h == 0) ? emb_r0 : emb_r1;
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            const float2 sc = fp8x2_to_f2((h == 0) ? emb_s0 : emb_s1);
            const int chunk = lane + (h << 5);
            const int idx0 = smem_x_swiz_u4_sm120(chunk, 0);
            const int idx1 = smem_x_swiz_u4_sm120(chunk, 1);
            const int idx2 = smem_x_swiz_u4_sm120(chunk, 2);
            const int idx3 = smem_x_swiz_u4_sm120(chunk, 3);
            {
                const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                for (int bi = 0; bi < eff_b; ++bi) {
                    const uint4 xr0 = s_x[bi][idx0];
                    const uint4 xr1 = s_x[bi][idx1];
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                    __half2 a0 = __hmul2(w0, x0[0]);
                    a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                    a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                    a0 = __hfma2(w7, x1[3], a0);
                    const float2 f0 = __half22float2(a0);
                    acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
                }
            }
            {
                const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                for (int bi = 0; bi < eff_b; ++bi) {
                    const uint4 xr2 = s_x[bi][idx2];
                    const uint4 xr3 = s_x[bi][idx3];
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                    __half2 a1 = __hmul2(w0, x2[0]);
                    a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                    a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                    a1 = __hfma2(w7, x3[3], a1);
                    const float2 f1 = __half22float2(a1);
                    acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
                }
            }
        }

        for (int bi = 0; bi < eff_b; ++bi) {
            const float v = warp_reduce_sum(acc[bi]) * emb_ts;
            if (lane == 0) s_emb_val[warp_id][bi] = v;
        }
    }
    __syncthreads();

    // Load `W_hid[row]` ONCE into registers (10 regs) and reuse across all `sync_b * 4` streams!
    const uint4* w_hid_row = reinterpret_cast<const uint4*>(W_hid_u8 + (size_t)row * 1024);
    const uint16_t* s_hid_row = reinterpret_cast<const uint16_t*>(W_hid_sc + (size_t)row * 128);
    const uint4 hid_r0 = ld_evict_last_u4_sm120(w_hid_row + lane);
    const uint4 hid_r1 = ld_evict_last_u4_sm120(w_hid_row + lane + 32);
    const uint16_t hid_s0 = s_hid_row[lane];
    const uint16_t hid_s1 = s_hid_row[lane + 32];

    for (int b0 = 0; b0 < eff_b; b0 += 2) {
        const int tile_b = min(2, eff_b - b0);
        const int tile_streams = tile_b * 4; // 4 or 8 streams

        for (int si = 0; si < tile_streams; ++si) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(
                hid_norm_fp16 + ((size_t)b0 * 4 + (size_t)si) * 2048
            );
            s_x[si][sw0] = x_u4[u0];
            s_x[si][sw1] = x_u4[u1];
        }
        __syncthreads();

        float acc[8];
        #pragma unroll
        for (int si = 0; si < 8; ++si) acc[si] = 0.0f;

        #pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            const uint4 raw = (h == 0) ? hid_r0 : hid_r1;
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            const float2 sc = fp8x2_to_f2((h == 0) ? hid_s0 : hid_s1);
            const int chunk = lane + (h << 5);
            const int idx0 = smem_x_swiz_u4_sm120(chunk, 0);
            const int idx1 = smem_x_swiz_u4_sm120(chunk, 1);
            const int idx2 = smem_x_swiz_u4_sm120(chunk, 2);
            const int idx3 = smem_x_swiz_u4_sm120(chunk, 3);
            {
                const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                for (int si = 0; si < tile_streams; ++si) {
                    const uint4 xr0 = s_x[si][idx0];
                    const uint4 xr1 = s_x[si][idx1];
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                    __half2 a0 = __hmul2(w0, x0[0]);
                    a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                    a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                    a0 = __hfma2(w7, x1[3], a0);
                    const float2 f0 = __half22float2(a0);
                    acc[si] = fmaf(f0.x + f0.y, sc.x, acc[si]);
                }
            }
            {
                const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                for (int si = 0; si < tile_streams; ++si) {
                    const uint4 xr2 = s_x[si][idx2];
                    const uint4 xr3 = s_x[si][idx3];
                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                    __half2 a1 = __hmul2(w0, x2[0]);
                    a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                    a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                    a1 = __hfma2(w7, x3[3], a1);
                    const float2 f1 = __half22float2(a1);
                    acc[si] = fmaf(f1.x + f1.y, sc.y, acc[si]);
                }
            }
        }

        for (int si = 0; si < tile_streams; ++si) {
            const float h_val = warp_reduce_sum(acc[si]) * hid_ts;
            if (lane == 0) {
                const int b = b0 + (si >> 2);
                const int s = si & 3;
                hc_out[(size_t)b * 8192 + (size_t)s * 2048 + (size_t)row] =
                    h_val + s_emb_val[warp_id][b];
            }
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

// V10-P4: Low-SMEM, high-occupancy B=1 fused MTP `fc_embedding [2048, 2048]` + `fc_hidden [2048, 2048]`
// + broadcast add into `hc_out [1, 4, 2048]`:
//   - Hoists L2-persistent `W_emb` load ABOVE `pdl_wait_primary()`!
//   - Computes `fc_embedding` directly from L1-hot 4 KiB `emb_norm_fp16` (0 barriers!).
//   - Stages 4 hidden streams in ONLY 16 KiB SMEM (`s_x[4][256]`) instead of 32 KiB -> 6 blocks/SM,
//     <= 64 regs, 1 barrier total, 0 spills!
// Grid: (512, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_mtp_fc_add_hc_b1_sm120(
    const uint8_t* __restrict__ W_emb_u8,      // [2048, 1024] packed NVFP4
    const uint8_t* __restrict__ W_emb_sc,      // [2048, 128] FP8 E4M3 scales
    float emb_ts,
    const uint8_t* __restrict__ W_hid_u8,      // [2048, 1024] packed NVFP4
    const uint8_t* __restrict__ W_hid_sc,      // [2048, 128] FP8 E4M3 scales
    float hid_ts,
    const __half* __restrict__ emb_norm_fp16,  // [1, 2048] f16
    const __half* __restrict__ hid_norm_fp16,  // [1, 4, 2048] f16
    float* __restrict__ hc_out,                // [1, 4, 2048] f32
    int sync_b
) {
    if (sync_b <= 0 || blockIdx.x >= 512) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;

    __shared__ __align__(16) uint4 s_x[4][256]; // 16 KiB XOR-swizzled FP16 for 4 hidden streams

    // Hoist read-only L2-persistent W_emb[row] first half ABOVE pdl_wait_primary()!
    const uint4* w_emb_row = reinterpret_cast<const uint4*>(W_emb_u8 + (size_t)row * 1024);
    const uint16_t* s_emb_row = reinterpret_cast<const uint16_t*>(W_emb_sc + (size_t)row * 128);
    const uint4 emb_r0 = ld_evict_last_u4_sm120(w_emb_row + lane);
    const uint16_t emb_s0 = s_emb_row[lane];

    pdl_wait_primary();

    // Phase 1: Compute fc_embedding directly from L1-resident 4 KiB emb_norm_fp16 (0 barriers!).
    float emb_val;
    {
        const uint8_t* b0 = reinterpret_cast<const uint8_t*>(&emb_r0);
        const float2 sc0 = fp8x2_to_f2(emb_s0);
        const __half* xh0 = emb_norm_fp16 + (lane << 5);
        float emb_acc = fmaf(dot16_fp4_fp16x_h2_sm120(b0, xh0), sc0.x,
                             dot16_fp4_fp16x_h2_sm120(b0 + 8, xh0 + 16) * sc0.y);

        const uint4 emb_r1 = ld_evict_last_u4_sm120(w_emb_row + lane + 32);
        const uint16_t emb_s1 = s_emb_row[lane + 32];
        const uint8_t* b1 = reinterpret_cast<const uint8_t*>(&emb_r1);
        const float2 sc1 = fp8x2_to_f2(emb_s1);
        const __half* xh1 = emb_norm_fp16 + ((lane + 32) << 5);
        emb_acc = fmaf(dot16_fp4_fp16x_h2_sm120(b1, xh1), sc1.x,
                       fmaf(dot16_fp4_fp16x_h2_sm120(b1 + 8, xh1 + 16), sc1.y, emb_acc));
        emb_val = warp_reduce_sum(emb_acc) * emb_ts;
    }

    // Phase 2: Stage 4 hidden streams into 16 KiB SMEM & compute fc_hidden in ONE W_hid read!
    const int u0 = tid;
    const int u1 = tid + 128;
    const int sw0 = smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3);
    const int sw1 = smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3);
    #pragma unroll
    for (int si = 0; si < 4; ++si) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(hid_norm_fp16 + (size_t)si * 2048);
        s_x[si][sw0] = x_u4[u0];
        s_x[si][sw1] = x_u4[u1];
    }
    __syncthreads();

    const uint4* w_hid_row = reinterpret_cast<const uint4*>(W_hid_u8 + (size_t)row * 1024);
    const uint16_t* s_hid_row = reinterpret_cast<const uint16_t*>(W_hid_sc + (size_t)row * 128);
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        const int chunk = lane + (h << 5);
        const uint4 hid_r = ld_evict_last_u4_sm120(w_hid_row + chunk);
        const uint16_t hid_s = s_hid_row[chunk];
        gemv_nvfp4_fp16x_accum32_smem_constb<4, 4>(hid_r, hid_s, s_x, chunk, acc);
    }

    #pragma unroll
    for (int si = 0; si < 4; ++si) {
        const float h_val = warp_reduce_sum(acc[si]) * hid_ts;
        if (lane == 0) {
            hc_out[(size_t)si * 2048 + (size_t)row] = h_val + emb_val;
        }
    }

    pdl_launch_dependents();
}
// SSM checkpoint writes!). Reads `ssm_in` (`S_live`, untouched!), writes ONLY the final post-(B-1)
// state into `ssm_out` (`S_alt`), and logs compact normalized `(k_norm [16,128], v [32,128])` BF16
// + `(g [32], beta [32])` F32 for `t = 0..B-2` (~1.47 MB total across 30 layers at B=4!).
// Grid: (32, 16, 1) = 512 blocks (3.01 waves on 170 SMs!), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_linear_attn_verify_pingpong_sm120_d128(
    const float* __restrict__ qkv,             // [B, 8192] (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,          // [B, 32]
    const float* __restrict__ b_proj,          // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,   // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias, // [32] bf16
    const __nv_bfloat16* __restrict__ ssm_in,  // [32, 128, 128] bf16 (S_live, read-only!)
    __nv_bfloat16* __restrict__ ssm_out,       // [32, 128, 128] bf16 (S_alt, final post-(B-1) state!)
    float* __restrict__ raw_out,               // [B, 32, 128] f32
    __nv_bfloat16* __restrict__ replay_kv_log, // [B-1, 48, 128] bf16 (nullable)
    float* __restrict__ replay_gb_log,         // [B-1, 64] f32 (nullable)
    int B
) {
    const int vh = blockIdx.x;       // 0..31
    const int col_tile = blockIdx.y; // 0..15
    if (vh >= 32 || col_tile >= 16 || B <= 0) return;

    const int dv_base = col_tile << 3; // 8 contiguous dv columns
    const int kh = vh >> 1;            // 16 key heads -> 32 value heads
    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int k_grp = tid >> 3;        // 0..15
    const int col = tid & 7;           // 0..7

    __shared__ __align__(16) __nv_bfloat16 s_state[128][8]; // 2 KiB BF16 state tile
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_q_wsq[4];
    __shared__ float s_k_wsq[4];
    __shared__ float s_red_v[4][8];
    __shared__ float s_red_y[4][8];

    const __nv_bfloat16* in_head_ptr = ssm_in + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head_ptr = ssm_out + (size_t)vh * 128 * 128;
    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    // Load [128, 8] BF16 state tile ONCE from untouched S_live: 1 coalesced 128-bit load/thread!
    *reinterpret_cast<uint4*>(&s_state[tid][0]) =
        *reinterpret_cast<const uint4*>(in_head_ptr + (size_t)tid * 128 + dv_base);
    __syncthreads();

    float s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][col]);
    }

    for (int t = 0; t < B; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        const float q_raw = qkv_t[kh * 128 + tid];
        const float k_raw = qkv_t[2048 + kh * 128 + tid];
        s_q[tid] = q_raw;
        s_k[tid] = k_raw;

        const float q_wsq = warp_reduce_sum(q_raw * q_raw);
        const float k_wsq = warp_reduce_sum(k_raw * k_raw);
        if (lane == 0) {
            s_q_wsq[warp_id] = q_wsq;
            s_k_wsq[warp_id] = k_wsq;
        }
        __syncthreads();

        const float inv_q = rsqrtf(s_q_wsq[0] + s_q_wsq[1] + s_q_wsq[2] + s_q_wsq[3] + 1e-6f) * q_scale;
        const float inv_k = rsqrtf(s_k_wsq[0] + s_k_wsq[1] + s_k_wsq[2] + s_k_wsq[3] + 1e-6f);

        const float x_a = a_proj[(size_t)t * 32 + vh] + dt_b;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[(size_t)t * 32 + vh]);

        // Log compact normalized (k_norm, v, g, beta) for early-reject ReplaySSM when t < B - 1.
        if (t < B - 1) {
            if (replay_kv_log != nullptr) {
                const size_t kv_t_base = (size_t)t * (48 * 128);
                if (((vh & 1) == 0) && col_tile == 0) {
                    replay_kv_log[kv_t_base + (size_t)kh * 128 + tid] =
                        __float2bfloat16(k_raw * inv_k);
                }
                if (tid < 8) {
                    replay_kv_log[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + tid] =
                        __float2bfloat16(qkv_t[4096 + vh * 128 + dv_base + tid]);
                }
            }
            if (replay_gb_log != nullptr && col_tile == 0 && tid == 0) {
                const size_t gb_t_base = (size_t)t * 64;
                replay_gb_log[gb_t_base + vh] = decay;
                replay_gb_log[gb_t_base + 32 + vh] = beta;
            }
        }

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ki = k_grp + (r << 4);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki] * inv_k, pred_v);
        }

        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 8);
        if (lane < 8) s_red_v[warp_id][col] = pred_v;
        __syncthreads();

        const float full_pred_v =
            s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
        const float v_val = qkv_t[4096 + vh * 128 + dv_base + col];
        const float delta = beta * (v_val - full_pred_v);

        float y = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ki = k_grp + (r << 4);
            s_reg[r] = fmaf(s_k[ki] * inv_k, delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki] * inv_q, y);
        }

        y += __shfl_xor_sync(0xffffffffu, y, 16);
        y += __shfl_xor_sync(0xffffffffu, y, 8);
        if (lane < 8) s_red_y[warp_id][col] = y;
        __syncthreads();

        if (tid < 8) {
            const float full_y =
                s_red_y[0][tid] + s_red_y[1][tid] + s_red_y[2][tid] + s_red_y[3][tid];
            raw_out[(size_t)t * 4096 + vh * 128 + dv_base + tid] = full_y;
        }
        if (t + 1 < B) {
            __syncthreads();
        }
    }

    // Write ONLY the final post-(B-1) state into S_alt (`ssm_out`)!
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_state[k_grp + (r << 4)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    *reinterpret_cast<uint4*>(out_head_ptr + (size_t)tid * 128 + dv_base) =
        *reinterpret_cast<const uint4*>(&s_state[tid][0]);
;
}

// V9-5B: Single-launch ReplaySSM across ALL 30 GDN linear layers on early draft rejection!
// Reads L2-pinned `ssm_in_pool` (`S_live`) + L2-resident 1.5 MB compact `(k_norm, v, g, beta)` log,
// replays `t = 0..adv-1` in registers `s_reg[8]` (0 spills!), and writes `ssm_out_pool` in ~15 us!
// Grid: (32, 16, 30) [supports arbitrary gridDim.z = num_layers], Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gdn_replay_all30_sm120(
    const __nv_bfloat16* __restrict__ ssm_in_pool,   // [num_layers, 32, 128, 128] bf16
    __nv_bfloat16* __restrict__ ssm_out_pool,        // [num_layers, 32, 128, 128] bf16 (may alias ssm_in_pool)
    const __nv_bfloat16* __restrict__ replay_kv_pool,// [num_layers, max_log_steps, 48, 128] bf16
    const float* __restrict__ replay_gb_pool,        // [num_layers, max_log_steps, 64] f32
    int max_log_steps,
    int adv
) {
    const int vh = blockIdx.x;       // 0..31
    const int col_tile = blockIdx.y; // 0..15
    const int layer = blockIdx.z;    // 0..29 (num_layers-1)
    if (vh >= 32 || col_tile >= 16) return;

    const int dv_base = col_tile << 3;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int k_grp = tid >> 3;   // 0..15
    const int col = tid & 7;      // 0..7

    __shared__ __align__(16) __nv_bfloat16 s_state[128][8]; // 2 KiB BF16 state tile
    __shared__ float s_k[128];
    __shared__ float s_red_v[4][8];

    const size_t ssm_layer_stride = (size_t)32 * 128 * 128;
    const size_t kv_layer_stride = (size_t)max_log_steps * 48 * 128;
    const size_t gb_layer_stride = (size_t)max_log_steps * 64;

    const __nv_bfloat16* in_head =
        ssm_in_pool + (size_t)layer * ssm_layer_stride + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head =
        ssm_out_pool + (size_t)layer * ssm_layer_stride + (size_t)vh * 128 * 128;
    const __nv_bfloat16* kv_layer = replay_kv_pool + (size_t)layer * kv_layer_stride;
    const float* gb_layer = replay_gb_pool + (size_t)layer * gb_layer_stride;

    pdl_wait_primary();

    *reinterpret_cast<uint4*>(&s_state[tid][0]) =
        *reinterpret_cast<const uint4*>(in_head + (size_t)tid * 128 + dv_base);
    __syncthreads();

    float s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][col]);
    }

    const int steps = (adv > max_log_steps) ? max_log_steps : adv;
    for (int t = 0; t < steps; ++t) {
        const size_t kv_t_base = (size_t)t * (48 * 128);
        const size_t gb_t_base = (size_t)t * 64;
        s_k[tid] = __bfloat162float(kv_layer[kv_t_base + (size_t)kh * 128 + tid]);
        const float decay = gb_layer[gb_t_base + vh];
        const float beta = gb_layer[gb_t_base + 32 + vh];
        __syncthreads();

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ki = k_grp + (r << 4);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
        }

        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 8);
        if (lane < 8) s_red_v[warp_id][col] = pred_v;
        __syncthreads();

        const float full_pred_v =
            s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
        const float v_val = __bfloat162float(
            kv_layer[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + col]
        );
        const float delta = beta * (v_val - full_pred_v);

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ki = k_grp + (r << 4);
            s_reg[r] = fmaf(s_k[ki], delta, s_reg[r]);
        }
        if (t + 1 < steps) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_state[k_grp + (r << 4)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    *reinterpret_cast<uint4*>(out_head + (size_t)tid * 128 + dv_base) =
        *reinterpret_cast<const uint4*>(&s_state[tid][0]);

    pdl_launch_dependents();
}

// ============================================================================
// V13 (Wave 1A): WEIGHT-RESIDENT hc_down, STAGED / EXPERT-MAJOR MoE, FUSED T=0.2 STOCHASTIC
// REDUCE+VERIFY, %globaltimer TELEMETRY, AND 16-SLOT CONTINUOUS-BATCHING DECODE KERNELS
// ============================================================================

// V13-2: Weight-resident batched Hyper-Connections Gemma RMSNorm + NVFP4 hc.down for B = 1..=16.
//   - `fused_hc_norm_down_nvfp4_b1` launches (256, B) and re-reads the 1 MiB hc.down weights B times.
//     Here each block loads its 4 KiB weight row + 512 B scales into registers ONCE (above
//     pdl_wait_primary()) and loops b = 0..B, so weight traffic is 1 MiB for any B.
//   - Per-token arithmetic is identical to `fused_hc_norm_down_nvfp4_b1` (same FP16 SMEM staging,
//     same reduction tree), so outputs match it bit-for-bit.
//   - 256 blocks need at most 2 blocks/SM on 170 SMs, so the (256, 3) bound (85-register cap) keeps
//     the resident weight row + per-token state in registers with 0 bytes spill at no occupancy cost.
// Grid: (256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 3) void fused_hc_norm_down_nvfp4_batched_v13_sm120(
    const float* __restrict__ hc_streams,       // [B, 4, 2048] f32
    const __nv_bfloat16* __restrict__ hc_norm_w,// [4, 2048] bf16
    const uint8_t* __restrict__ down_u8,        // [256, 4096] packed NVFP4
    const uint8_t* __restrict__ down_sc,        // [256, 512] FP8 E4M3 block-16 scales
    float down_ts,
    float* __restrict__ hc_normed_out,          // [B, 4, 2048] f32 (written by block 0, nullable)
    float* __restrict__ hc_low_out,             // [B, 256] f32
    float eps,
    int B
) {
    const int row = blockIdx.x; // 0..255
    if (row >= 256 || B <= 0 || B > 64) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;

    __shared__ __align__(16) __half s_normed_h[8192]; // 16 KiB
    __shared__ float s_red[4][8];
    __shared__ float s_inv[4];
    __shared__ float s_dot[8];

    // Constant weights: issue before the wait so the load overlaps the upstream kernel's tail.
    if (row == 0 && warp_id == 0 && (reinterpret_cast<uintptr_t>(hc_norm_w) & 15u) == 0u) {
        cp_async_bulk_prefetch_l2_sm120(hc_norm_w, 8192u * 2u);
    }
    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(down_u8 + (size_t)row * 4096) + tid);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(down_sc + (size_t)row * 512) + tid
    ));
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);

    pdl_wait_primary();
    // V13: early PDL trigger: the weight row is resident in registers; dependents only prefetch
    // their own weights before their own pdl_wait_primary().
    pdl_launch_dependents();

    const bool write_normed = (row == 0 && hc_normed_out != nullptr);
    for (int b = 0; b < B; ++b) {
        const float* xs_tok = hc_streams + (size_t)b * 8192;

        float sq[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float* xs = xs_tok + s * 2048 + (tid << 3);
            const float4 v0 = *reinterpret_cast<const float4*>(xs);
            const float4 v1 = *reinterpret_cast<const float4*>(xs + 4);
            float lsq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
            lsq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, lsq))));
            sq[s] = warp_reduce_sum(lsq);
        }
        if (lane == 0) {
            s_red[0][warp_id] = sq[0];
            s_red[1][warp_id] = sq[1];
            s_red[2][warp_id] = sq[2];
            s_red[3][warp_id] = sq[3];
        }
        __syncthreads();

        if (tid < 32) {
            const int s = tid >> 3;
            const int w = tid & 7;
            float tot = s_red[s][w];
            tot += __shfl_down_sync(0xffffffffu, tot, 4);
            tot += __shfl_down_sync(0xffffffffu, tot, 2);
            tot += __shfl_down_sync(0xffffffffu, tot, 1);
            if (w == 0) s_inv[s] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int off = s * 2048 + (tid << 3);
            const float inv = s_inv[s];
            const float4 v0 = *reinterpret_cast<const float4*>(xs_tok + off);
            const float4 v1 = *reinterpret_cast<const float4*>(xs_tok + off + 4);
            const uint4 wr = *reinterpret_cast<const uint4*>(hc_norm_w + off);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
            const float2 g0 = __bfloat1622float2(w2[0]);
            const float2 g1 = __bfloat1622float2(w2[1]);
            const float2 g2 = __bfloat1622float2(w2[2]);
            const float2 g3 = __bfloat1622float2(w2[3]);

            float4 n0, n1;
            n0.x = v0.x * inv * (1.0f + g0.x);
            n0.y = v0.y * inv * (1.0f + g0.y);
            n0.z = v0.z * inv * (1.0f + g1.x);
            n0.w = v0.w * inv * (1.0f + g1.y);
            n1.x = v1.x * inv * (1.0f + g2.x);
            n1.y = v1.y * inv * (1.0f + g2.y);
            n1.z = v1.z * inv * (1.0f + g3.x);
            n1.w = v1.w * inv * (1.0f + g3.y);

            if (write_normed) {
                float* dst = hc_normed_out + (size_t)b * 8192 + off;
                *reinterpret_cast<float4*>(dst) = n0;
                *reinterpret_cast<float4*>(dst + 4) = n1;
            }

            __half2 h[4];
            h[0] = __floats2half2_rn(n0.x, n0.y);
            h[1] = __floats2half2_rn(n0.z, n0.w);
            h[2] = __floats2half2_rn(n1.x, n1.y);
            h[3] = __floats2half2_rn(n1.z, n1.w);
            *reinterpret_cast<uint4*>(s_normed_h + off) = *reinterpret_cast<const uint4*>(h);
        }
        __syncthreads();

        const __half* xh = s_normed_h + (tid << 5);
        const float g0 = dot16_fp4_fp16x_h2_sm120(bytes, xh);
        const float g1 = dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16);
        const float acc = fmaf(g0, sc.x, g1 * sc.y);
        const float ws = warp_reduce_sum(acc);
        if (lane == 0) s_dot[warp_id] = ws;
        __syncthreads();

        if (tid < 32) {
            float tot = (tid < 8) ? s_dot[tid] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (tid == 0) hc_low_out[(size_t)b * 256 + row] = tot * down_ts;
        }
    }
}

// V13-3: SMEM-staged, 1-warp-per-expert-slot L2-normal NVFP4 MoE down_reduce for B = 1..=16.
//   - Stages the token's `mid [8, 512]` bf16 (8 KiB) ONCE per block in XOR-swizzled SMEM.
//   - Warp w owns top-8 slot w; each half-warp lane owns 32 contiguous weights (2 groups) of one
//     row, so a warp covers 2 rows per iteration and 8 rows in 4 iterations, with all 4 weight
//     loads issued before any math (`L1::no_allocate.L2::cache_hint.L2::256B`, evict_normal).
//   - 16-lane xor reduction, fixed-order 8-slot sum in SMEM: deterministic, ZERO atomics.
// Grid: (256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_reduce_l2_staged_v13_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    float* __restrict__ out
) {
    const int tok = blockIdx.y;
    topk_ids += (size_t)tok * 8;
    topk_weights += (size_t)tok * 8;
    mid_in_bf += (size_t)tok * 4096;
    shared_out += (size_t)tok * 2048;
    if (shared_gate != nullptr) {
        shared_gate += tok;
    }
    out += (size_t)tok * 2048;

    __shared__ __nv_bfloat162 s_fp4_bf16_lut[256];
    __shared__ __align__(16) uint4 s_mid[512];
    __shared__ float s_part[8][8]; // [slot][row in block]
    __shared__ float s_sg;

    const int tid = threadIdx.x;
    const int slot = tid >> 5;   // warp = top-8 slot
    const int lane = tid & 31;
    const int hw = lane >> 4;    // row parity inside an iteration
    const int hl = lane & 15;    // 32-weight column chunk
    const int row0 = blockIdx.x * 8;

    s_fp4_bf16_lut[tid] = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(tid));

    pdl_wait_primary();

    const int e = topk_ids[slot];
    const float rw = topk_weights[slot] * down_ts[e];
    const uint8_t* w_base = down_u8 + ((size_t)e * 2048 + row0 + hw) * 256;
    const uint8_t* s_base = down_sc + ((size_t)e * 2048 + row0 + hw) * 32;
    const uint4 r0 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base) + hl);
    const uint4 r1 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 2 * 256) + hl);
    const uint4 r2 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 4 * 256) + hl);
    const uint4 r3 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 6 * 256) + hl);
    const uint16_t c0 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base) + hl);
    const uint16_t c1 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 2 * 32) + hl);
    const uint16_t c2 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 4 * 32) + hl);
    const uint16_t c3 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 6 * 32) + hl);

    {
        const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid_in_bf);
        s_mid[mid_swz_v13_sm120(tid)] = mid_u4[tid];
        s_mid[mid_swz_v13_sm120(tid + 256)] = mid_u4[tid + 256];
    }
    if (tid == 0) {
        s_sg = (shared_gate != nullptr) ? sigmoid_f(shared_gate[0]) : 1.0f;
    }
    __syncthreads();
    // V13: early PDL trigger: all global loads are issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary().
    pdl_launch_dependents();

    const int mc = (slot << 6) + (hl << 2);
    const uint4 m0r = s_mid[mid_swz_v13_sm120(mc)];
    const uint4 m1r = s_mid[mid_swz_v13_sm120(mc + 1)];
    const uint4 m2r = s_mid[mid_swz_v13_sm120(mc + 2)];
    const uint4 m3r = s_mid[mid_swz_v13_sm120(mc + 3)];
    const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&m0r);
    const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&m1r);
    const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&m2r);
    const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&m3r);

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const uint4 raw = (it == 0) ? r0 : ((it == 1) ? r1 : ((it == 2) ? r2 : r3));
        const uint16_t scp = (it == 0) ? c0 : ((it == 1) ? c1 : ((it == 2) ? c2 : c3));
        const uint8_t* by = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(scp);

        __nv_bfloat162 a0 = __hmul2(s_fp4_bf16_lut[by[0]], m0[0]);
        a0 = __hfma2(s_fp4_bf16_lut[by[1]], m0[1], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[2]], m0[2], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[3]], m0[3], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[4]], m1[0], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[5]], m1[1], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[6]], m1[2], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[7]], m1[3], a0);
        const float2 f0 = __bfloat1622float2(a0);

        __nv_bfloat162 a1 = __hmul2(s_fp4_bf16_lut[by[8]], m2[0]);
        a1 = __hfma2(s_fp4_bf16_lut[by[9]], m2[1], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[10]], m2[2], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[11]], m2[3], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[12]], m3[0], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[13]], m3[1], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[14]], m3[2], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[15]], m3[3], a1);
        const float2 f1 = __bfloat1622float2(a1);

        float v = (f0.x + f0.y) * sc.x;
        v = fmaf(f1.x + f1.y, sc.y, v);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (hl == 0) {
            s_part[slot][(it << 1) + hw] = v * rw;
        }
    }
    __syncthreads();

    if (tid < 8) {
        float total = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            total += s_part[s][tid];
        }
        const int r = row0 + tid;
        out[r] = fmaf(s_sg, shared_out[r], total);
    }
}

// V13-4a: Deterministic single-block expert-map builder for B = 1..=16 (CUDA-graph safe, ~1.5 us).
//   Input `[B, 8]` router ids -> unique experts (ascending), prefix offsets, and the flat
//   `tok * 8 + slot` entries of every expert (ascending), all padded to fixed 128/129 sizes.
//   Pure rank arithmetic over 128 SMEM ids: ZERO atomics, identical output on every run.
// Grid: (1, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 1) void moe_build_expert_groups_v13_sm120(
    const int32_t* __restrict__ topk_ids,      // [B, 8]
    int32_t* __restrict__ num_active_out,      // [1]
    int32_t* __restrict__ active_experts,      // [128] (-1 padded)
    int32_t* __restrict__ group_offsets,       // [129] (total padded)
    int32_t* __restrict__ group_entries,       // [128] (-1 padded)
    int B
) {
    __shared__ int32_t s_ids[128];
    __shared__ int32_t s_first[128];

    const int i = threadIdx.x; // 0..127
    const int total = (B > 0 && B <= 16) ? B * 8 : 0;

    pdl_wait_primary();

    const int32_t e = (i < total) ? topk_ids[i] : 0x7fffffff;
    s_ids[i] = e;
    __syncthreads();

    int rank = 0;
    int before = 0;
    for (int j = 0; j < total; ++j) {
        const int32_t o = s_ids[j];
        rank += (j < i && o == e) ? 1 : 0;
        before += (o < e) ? 1 : 0;
    }
    const bool first = (i < total) && (rank == 0);
    s_first[i] = first ? 1 : 0;
    const int n_act = __syncthreads_count(first);

    int gidx = 0;
    for (int j = 0; j < total; ++j) {
        gidx += (s_first[j] != 0 && s_ids[j] < e) ? 1 : 0;
    }

    if (i < total) {
        group_entries[before + rank] = i;
        if (first) {
            active_experts[gidx] = e;
            group_offsets[gidx] = before;
        }
    } else {
        group_entries[i] = -1;
    }
    if (i >= n_act) {
        active_experts[i] = -1;
        group_offsets[i] = total;
    }
    if (i == 0) {
        group_offsets[128] = total;
        num_active_out[0] = n_act;
    }
    pdl_launch_dependents();
}

// One 16-weight NVFP4 group (8 bytes held in two 32-bit registers) against 16 FP16 activations
// (2 x uint4), FP16x2 chain. Bytes are extracted with shifts so the weights never need an
// addressable (local-memory) copy when they stay resident across a token loop.
__device__ __forceinline__ float dot16_fp4_h2_regs_v13_sm120(
    uint32_t w_lo, uint32_t w_hi, const uint4& xr0, const uint4& xr1
) {
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a = __hmul2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo)), x0[0]);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 8)), x0[1], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 16)), x0[2], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 24)), x0[3], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi)), x1[0], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 8)), x1[1], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 16)), x1[2], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 24)), x1[3], a);
    const float2 f = __half22float2(a);
    return f.x + f.y;
}

// V13-4b: Expert-major NVFP4 MoE gate+up+SwiGLU for B = 1..=16.
//   - Block (x, g) owns 4 rows of unique expert `active_experts[g]`: its gate/up weight rows are
//     loaded into registers ONCE and reused for every token routed to that expert, so each unique
//     expert is streamed from GDDR7 exactly once per layer regardless of B.
//   - Weights have zero reuse after that -> L2::evict_first (`ld_cs_*`) streaming loads.
// Grid: (128, min(8 * B, 128), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void moe_nvfp4_gate_up_swiglu_expert_major_v13_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const __half* __restrict__ X_fp16,          // [B, 2048]
    __nv_bfloat16* __restrict__ mid_out_bf      // [B, 8, 512]
) {
    const int g = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;

    pdl_wait_primary();
    if (g >= num_active[0] || row >= 512) return;

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
    const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);
    const uint4 gw0 = ld_cs_u4_sm120(g_ptr + lane);
    const uint4 gw1 = ld_cs_u4_sm120(g_ptr + lane + 32);
    const uint4 uw0 = ld_cs_u4_sm120(u_ptr + lane);
    const uint4 uw1 = ld_cs_u4_sm120(u_ptr + lane + 32);
    const float2 gs0 = fp8x2_to_f2(ld_cs_u16_sm120(gs_ptr + lane));
    const float2 gs1 = fp8x2_to_f2(ld_cs_u16_sm120(gs_ptr + lane + 32));
    const float2 us0 = fp8x2_to_f2(ld_cs_u16_sm120(us_ptr + lane));
    const float2 us1 = fp8x2_to_f2(ld_cs_u16_sm120(us_ptr + lane + 32));
    const float gts = gate_ts[e];
    const float uts = up_ts[e];
    // V13: early PDL trigger: this block's weights are in flight; dependents only prefetch their
    // own weights before their own pdl_wait_primary().
    pdl_launch_dependents();

    for (int i = beg; i < end; ++i) {
        const int ent = group_entries[i];
        const int tok = ent >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)tok * 2048);
        float g_acc;
        float u_acc;
        {
            // Chunk `lane` (K = 32 * lane .. 32 * lane + 31): only 4 activation uint4 live at a time.
            const uint4 x0 = x_u4[(lane << 2)];
            const uint4 x1 = x_u4[(lane << 2) + 1];
            const uint4 x2 = x_u4[(lane << 2) + 2];
            const uint4 x3 = x_u4[(lane << 2) + 3];
            g_acc = dot16_fp4_h2_regs_v13_sm120(gw0.x, gw0.y, x0, x1) * gs0.x;
            g_acc = fmaf(dot16_fp4_h2_regs_v13_sm120(gw0.z, gw0.w, x2, x3), gs0.y, g_acc);
            u_acc = dot16_fp4_h2_regs_v13_sm120(uw0.x, uw0.y, x0, x1) * us0.x;
            u_acc = fmaf(dot16_fp4_h2_regs_v13_sm120(uw0.z, uw0.w, x2, x3), us0.y, u_acc);
        }
        {
            // Chunk `lane + 32` (K = 1024 + 32 * lane ..).
            const uint4 x0 = x_u4[((lane + 32) << 2)];
            const uint4 x1 = x_u4[((lane + 32) << 2) + 1];
            const uint4 x2 = x_u4[((lane + 32) << 2) + 2];
            const uint4 x3 = x_u4[((lane + 32) << 2) + 3];
            g_acc = fmaf(dot16_fp4_h2_regs_v13_sm120(gw1.x, gw1.y, x0, x1), gs1.x, g_acc);
            g_acc = fmaf(dot16_fp4_h2_regs_v13_sm120(gw1.z, gw1.w, x2, x3), gs1.y, g_acc);
            u_acc = fmaf(dot16_fp4_h2_regs_v13_sm120(uw1.x, uw1.y, x0, x1), us1.x, u_acc);
            u_acc = fmaf(dot16_fp4_h2_regs_v13_sm120(uw1.z, uw1.w, x2, x3), us1.y, u_acc);
        }

        const float g_sum = warp_reduce_sum(g_acc) * gts;
        const float u_sum = warp_reduce_sum(u_acc) * uts;
        if (lane == 0) {
            mid_out_bf[(size_t)ent * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
        }
    }
}

// V13-4c: Expert-major NVFP4 MoE down_proj for B = 1..=16 (pairs with V13-4b).
//   - Block (x, g) owns 4 rows of unique expert `active_experts[g]`; each lane holds 16 weights
//     (one group) of its row in registers and reuses them for every routed (tok, slot).
//   - Writes routed-weighted per-slot partials `slot_out[(tok * 8 + slot) * 2048 + row]`
//     (atomic-free); `moe_reduce_8slots_shared_f32_v13_sm120` sums them in fixed slot order.
// Grid: (512, min(8 * B, 128), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_down_reduce_expert_major_v13_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const float* __restrict__ topk_weights,     // [B, 8]
    const __nv_bfloat16* __restrict__ mid_in_bf,// [B, 8, 512]
    float* __restrict__ slot_out                // [B, 8, 2048]
) {
    const int g = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;

    pdl_wait_primary();
    if (g >= num_active[0] || row >= 2048) return;

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    const size_t row_off = (size_t)e * 2048 + row;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(down_u8 + row_off * 256) + (lane << 1);
    const uint32_t wlo = ld_cs_u32_sm120(w32);
    const uint32_t whi = ld_cs_u32_sm120(w32 + 1);
    const float sc = fp8x2_to_f2(static_cast<uint16_t>(__ldg(down_sc + row_off * 32 + lane))).x;
    const float dts = down_ts[e];
    // V13: early PDL trigger: this block's weights are in flight; dependents only prefetch their
    // own weights before their own pdl_wait_primary().
    pdl_launch_dependents();

    const uint2 wraw = make_uint2(wlo, whi);
    const uint8_t* by = reinterpret_cast<const uint8_t*>(&wraw);
    const __nv_bfloat162 w0 = decode_fp4x2_to_bf16x2_sm120(by[0]);
    const __nv_bfloat162 w1 = decode_fp4x2_to_bf16x2_sm120(by[1]);
    const __nv_bfloat162 w2 = decode_fp4x2_to_bf16x2_sm120(by[2]);
    const __nv_bfloat162 w3 = decode_fp4x2_to_bf16x2_sm120(by[3]);
    const __nv_bfloat162 w4 = decode_fp4x2_to_bf16x2_sm120(by[4]);
    const __nv_bfloat162 w5 = decode_fp4x2_to_bf16x2_sm120(by[5]);
    const __nv_bfloat162 w6 = decode_fp4x2_to_bf16x2_sm120(by[6]);
    const __nv_bfloat162 w7 = decode_fp4x2_to_bf16x2_sm120(by[7]);

    for (int i = beg; i < end; ++i) {
        const int ent = group_entries[i];
        const uint4* mh = reinterpret_cast<const uint4*>(mid_in_bf + (size_t)ent * 512) + (lane << 1);
        const uint4 mr0 = mh[0];
        const uint4 mr1 = mh[1];
        const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
        const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
        __nv_bfloat162 a = __hmul2(w0, m0[0]);
        a = __hfma2(w1, m0[1], a);
        a = __hfma2(w2, m0[2], a);
        a = __hfma2(w3, m0[3], a);
        a = __hfma2(w4, m1[0], a);
        a = __hfma2(w5, m1[1], a);
        a = __hfma2(w6, m1[2], a);
        a = __hfma2(w7, m1[3], a);
        const float2 f = __bfloat1622float2(a);
        const float sum = warp_reduce_sum((f.x + f.y) * sc);
        if (lane == 0) {
            slot_out[(size_t)ent * 2048 + row] = sum * (topk_weights[ent] * dts);
        }
    }
}

// V13-4d: Deterministic fixed-order 8-slot FP32 reducer + gated shared expert (ZERO atomics):
//   out[b, col] = fma(sigmoid(shared_gate[b]) (or 1 when null), shared_out[b, col], sum_slot slot_out).
// Grid: (8, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_reduce_8slots_shared_f32_v13_sm120(
    const float* __restrict__ slot_out,    // [B, 8, 2048]
    const float* __restrict__ shared_out,  // [B, 2048]
    const float* __restrict__ shared_gate, // [B] (nullable)
    float* __restrict__ out,               // [B, 2048]
    int B
) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || col >= 2048) return;

    pdl_wait_primary();

    const float* src = slot_out + (size_t)b * 8 * 2048 + col;
    float sum = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        sum += src[(size_t)slot * 2048];
    }
    const float sg = (shared_gate != nullptr) ? sigmoid_f(shared_gate[b]) : 1.0f;
    out[(size_t)b * 2048 + col] = fmaf(sg, shared_out[(size_t)b * 2048 + col], sum);
    pdl_launch_dependents();
}

// V13-5: Fused 510-partial top-32 reduce + T softmax + top-k/top-p filter + lossless stochastic
// speculative verify (`min(1, p_target / p_draft)`) for B = k_drafts + 1 <= 8 in ONE block:
//   - Replaces `gpu_topk_softmax_filter_reduce` (grid B) + `gpu_mtp_stochastic_verify` (1 warp),
//     keeping all B filtered target distributions in SMEM (no global round trip, one launch).
//   - O(1)-per-round 4-cursor merge over <= 1024 descending partial lists (tid, tid + 256,
//     tid + 512, tid + 768), identical ordering to the reference (value desc, id asc).
//   - Emits per-position telemetry over the T-softmax of the merged top-k (before min_p/top_p):
//     top1_prob, margin = p1 - p2, entropy_top32 = -sum p ln p; greedy (T = 0) -> (1, 1, 0).
// Grid: (1, 1, 1), Block: (256, 1, 1).
__device__ __forceinline__ void stoch_head_v13_sm120(
    const float* __restrict__ p_vals, const int32_t* __restrict__ p_ids,
    int p, int cur, int num_partials, int partial_top_k, float& v, int32_t& id
) {
    v = -__int_as_float(0x7f800000);
    id = 0x7fffffff;
    if (p < num_partials && cur < partial_top_k) {
        const size_t off = (size_t)p * partial_top_k + cur;
        const int32_t cid = p_ids[off];
        const float cv = p_vals[off];
        if (cid >= 0 && cid != 0x7fffffff && isfinite(cv)) {
            v = cv;
            id = cid;
        }
    }
}

__device__ __forceinline__ void stoch_pick_v13_sm120(
    float& bv, int32_t& bi, int& bq, float v, int32_t id, int q
) {
    if ((v > bv) || (v == bv && id < bi)) {
        bv = v;
        bi = id;
        bq = q;
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void lmhead_topk_stoch_reduce_verify_v13_sm120(
    const float* __restrict__ partial_vals,    // [B, num_partials, partial_top_k]
    const int32_t* __restrict__ partial_ids,   // [B, num_partials, partial_top_k]
    int num_partials,                          // <= 1024
    int partial_top_k,
    const float* __restrict__ d_sample_f32,    // [3]: [inv_temp, top_p, min_p]
    const uint32_t* __restrict__ d_rng_u32,    // [4]: [seed_lo, seed_hi, step, top_k_eff]
    const int32_t* __restrict__ draft_tokens,  // [k_drafts]
    const int32_t* __restrict__ draft_ids,     // [k_drafts, 32] (nullable -> point-mass q=1.0)
    const float* __restrict__ draft_probs,     // [k_drafts, 32] (nullable)
    const int32_t* __restrict__ draft_lens,    // [k_drafts]     (nullable)
    int32_t* __restrict__ out_ids,             // [B, 32] (nullable)
    float* __restrict__ out_probs,             // [B, 32] (nullable)
    int32_t* __restrict__ out_lens,            // [B]     (nullable)
    int32_t* __restrict__ out_accepted_ids,    // [k_drafts + 1]
    int32_t* __restrict__ out_num_accepted,    // [1]
    float* __restrict__ out_top1_prob,         // [B] (nullable)
    float* __restrict__ out_margin,            // [B] (nullable)
    float* __restrict__ out_entropy,           // [B] (nullable)
    int k_drafts                               // 0..=7
) {
    const int B = k_drafts + 1;
    if (blockIdx.x != 0 || k_drafts < 0 || B > 8 || num_partials <= 0 || num_partials > 1024 ||
        partial_top_k <= 0) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ int32_t s_t_ids[8][32];
    __shared__ float s_t_probs[8][32];
    __shared__ int s_t_lens[8];
    __shared__ float s_tel[8][3];
    __shared__ float s_top_v[32];
    __shared__ int32_t s_top_i[32];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int s_wt[8];
    __shared__ int s_win;
    __shared__ int s_valid_k;

    pdl_wait_primary();

    const float inv_temp = d_sample_f32[0];
    const float top_p = d_sample_f32[1];
    const float min_p = d_sample_f32[2];
    const uint32_t seed_lo = d_rng_u32[0];
    const uint32_t seed_hi = d_rng_u32[1];
    const uint32_t rng_step = d_rng_u32[2];
    const int k_req_raw = static_cast<int>(d_rng_u32[3]);
    const int max_k = (partial_top_k > 32) ? 32 : partial_top_k;
    int k_eff = (k_req_raw <= 0) ? max_k : ((k_req_raw > max_k) ? max_k : k_req_raw);
    if (inv_temp <= 0.0f) {
        k_eff = 1;
    }
    const size_t batch_stride = (size_t)num_partials * (size_t)partial_top_k;

    for (int b = 0; b < B; ++b) {
        const float* p_vals = partial_vals + (size_t)b * batch_stride;
        const int32_t* p_ids = partial_ids + (size_t)b * batch_stride;

        int cur0 = 0, cur1 = 0, cur2 = 0, cur3 = 0;
        float v0, v1, v2, v3;
        int32_t i0, i1, i2, i3;
        stoch_head_v13_sm120(p_vals, p_ids, tid, 0, num_partials, partial_top_k, v0, i0);
        stoch_head_v13_sm120(p_vals, p_ids, tid + 256, 0, num_partials, partial_top_k, v1, i1);
        stoch_head_v13_sm120(p_vals, p_ids, tid + 512, 0, num_partials, partial_top_k, v2, i2);
        stoch_head_v13_sm120(p_vals, p_ids, tid + 768, 0, num_partials, partial_top_k, v3, i3);
        if (tid == 0) s_valid_k = 0;
        __syncthreads();

        for (int r = 0; r < k_eff; ++r) {
            float bv = v0;
            int32_t bi = i0;
            int bq = 0;
            stoch_pick_v13_sm120(bv, bi, bq, v1, i1, 1);
            stoch_pick_v13_sm120(bv, bi, bq, v2, i2, 2);
            stoch_pick_v13_sm120(bv, bi, bq, v3, i3, 3);
            int bt = (tid << 2) | bq;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int ot = __shfl_down_sync(0xffffffffu, bt, off);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bt = ot;
                }
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
                s_wt[warp_id] = bt;
            }
            __syncthreads();
            if (tid < 32) {
                float wv = (tid < 8) ? s_wv[tid] : neg_inf;
                int32_t wi = (tid < 8) ? s_wi[tid] : 0x7fffffff;
                int wt = (tid < 8) ? s_wt[tid] : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    const int ot = __shfl_down_sync(0xffffffffu, wt, off);
                    if ((ov > wv) || (ov == wv && oi < wi)) {
                        wv = ov;
                        wi = oi;
                        wt = ot;
                    }
                }
                if (tid == 0) {
                    s_top_v[r] = wv;
                    s_top_i[r] = wi;
                    s_win = (wi != 0x7fffffff) ? wt : -1;
                    if (wi != 0x7fffffff) s_valid_k = r + 1;
                }
            }
            __syncthreads();
            const int win = s_win;
            if (win >= 0 && (win >> 2) == tid) {
                const int q = win & 3;
                if (q == 0) {
                    ++cur0;
                    stoch_head_v13_sm120(p_vals, p_ids, tid, cur0, num_partials, partial_top_k, v0, i0);
                } else if (q == 1) {
                    ++cur1;
                    stoch_head_v13_sm120(p_vals, p_ids, tid + 256, cur1, num_partials, partial_top_k, v1, i1);
                } else if (q == 2) {
                    ++cur2;
                    stoch_head_v13_sm120(p_vals, p_ids, tid + 512, cur2, num_partials, partial_top_k, v2, i2);
                } else {
                    ++cur3;
                    stoch_head_v13_sm120(p_vals, p_ids, tid + 768, cur3, num_partials, partial_top_k, v3, i3);
                }
            }
        }

        // Warp 0: exact softmax + telemetry + min_p + top_p nucleus filter + renorm.
        if (tid < 32) {
            const int valid_k = s_valid_k;
            const int32_t id_i = (tid < valid_k) ? s_top_i[tid] : -1;
            const float v_i = (tid < valid_k) ? s_top_v[tid] : neg_inf;
            float p1 = 1.0f, margin = 1.0f, ent = 0.0f;
            int m;
            float p;
            if (inv_temp <= 0.0f || valid_k <= 1) {
                m = (valid_k > 0) ? 1 : 0;
                p = (tid < m) ? 1.0f : 0.0f;
                if (inv_temp > 0.0f && valid_k == 0) {
                    p1 = 0.0f;
                    margin = 0.0f;
                }
            } else {
                const float v_max = s_top_v[0];
                p = (tid < valid_k) ? __expf((v_i - v_max) * inv_temp) : 0.0f;
                const float sum_p = warp_reduce_sum_all_sm120(p);
                p = (sum_p > 0.0f) ? (p / sum_p) : ((tid == 0) ? 1.0f : 0.0f);

                p1 = __shfl_sync(0xffffffffu, p, 0);
                margin = p1 - __shfl_sync(0xffffffffu, p, 1);
                ent = warp_reduce_sum_all_sm120((p > 0.0f) ? (-p * __logf(p)) : 0.0f);

                if (min_p > 0.0f && tid > 0 && p < min_p * p1) {
                    p = 0.0f;
                }
                float cdf = p;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                    if (tid >= off) cdf += prev;
                }
                const float prev_cdf = cdf - p;
                const bool keep = (tid == 0) ||
                    (tid < valid_k && p > 0.0f && (top_p >= 1.0f || prev_cdf < top_p));
                if (!keep) p = 0.0f;
                m = __popc(__ballot_sync(0xffffffffu, keep));
                const float renorm_sum = warp_reduce_sum_all_sm120(p);
                p = (keep && renorm_sum > 0.0f) ? (p / renorm_sum) : 0.0f;
            }
            s_t_ids[b][tid] = (tid < m) ? id_i : -1;
            s_t_probs[b][tid] = (tid < m) ? p : 0.0f;
            if (out_ids != nullptr) out_ids[(size_t)b * 32 + tid] = (tid < m) ? id_i : -1;
            if (out_probs != nullptr) out_probs[(size_t)b * 32 + tid] = (tid < m) ? p : 0.0f;
            if (tid == 0) {
                s_t_lens[b] = m;
                s_tel[b][0] = p1;
                s_tel[b][1] = margin;
                s_tel[b][2] = ent;
                if (out_lens != nullptr) out_lens[b] = m;
                if (out_top1_prob != nullptr) out_top1_prob[b] = p1;
                if (out_margin != nullptr) out_margin[b] = margin;
                if (out_entropy != nullptr) out_entropy[b] = ent;
            }
        }
        __syncthreads();
    }

    // Warp 0: lossless speculative verify against the SMEM-resident target distributions
    // (identical decisions and Philox substreams to `gpu_mtp_stochastic_verify`).
    if (tid < 32) {
        const bool has_draft_dist =
            (draft_ids != nullptr) && (draft_probs != nullptr) && (draft_lens != nullptr);
        if (inv_temp <= 0.0f) {
            if (lane == 0) {
                int accepted = 0;
                bool diverged = false;
                for (int j = 0; j < k_drafts; ++j) {
                    const int32_t tgt = s_t_ids[j][0];
                    out_accepted_ids[accepted++] = tgt;
                    if (draft_tokens[j] != tgt) {
                        diverged = true;
                        break;
                    }
                }
                if (!diverged) {
                    out_accepted_ids[accepted++] = s_t_ids[k_drafts][0];
                }
                out_num_accepted[0] = accepted;
            }
        } else {
            bool rejected = false;
            for (int j = 0; j < k_drafts; ++j) {
                const int32_t d_tok = draft_tokens[j];
                const int t_len = min(max(s_t_lens[j], 0), 32);
                const int32_t t_id = (lane < t_len) ? s_t_ids[j][lane] : -1;
                const float t_p = (lane < t_len) ? s_t_probs[j][lane] : 0.0f;
                const float p_t = warp_reduce_sum_all_sm120((lane < t_len && t_id == d_tok) ? t_p : 0.0f);

                int d_len = 1;
                float q_d = 1.0f;
                if (has_draft_dist) {
                    d_len = min(max(draft_lens[j], 0), 32);
                    const int32_t d_id = (lane < d_len) ? draft_ids[(size_t)j * 32 + lane] : -1;
                    const float d_p = (lane < d_len) ? draft_probs[(size_t)j * 32 + lane] : 0.0f;
                    q_d = warp_reduce_sum_all_sm120((lane < d_len && d_id == d_tok) ? d_p : 0.0f);
                }

                const float u = philox_u01_sm120(seed_lo, seed_hi, rng_step, static_cast<uint32_t>(j));
                if (q_d > 0.0f && u * q_d < p_t) {
                    if (lane == 0) {
                        out_accepted_ids[j] = d_tok;
                    }
                } else {
                    float q_i = 0.0f;
                    if (lane < t_len) {
                        if (has_draft_dist) {
                            for (int d = 0; d < d_len; ++d) {
                                if (draft_ids[(size_t)j * 32 + d] == t_id) {
                                    q_i = draft_probs[(size_t)j * 32 + d];
                                    break;
                                }
                            }
                        } else if (t_id == d_tok) {
                            q_i = 1.0f;
                        }
                    }
                    const float r_i = (lane < t_len) ? fmaxf(0.0f, t_p - q_i) : 0.0f;
                    const float r_sum = warp_reduce_sum_all_sm120(r_i);
                    const float prob_i = (r_sum > 1e-12f) ? (r_i / r_sum) : t_p;
                    float cdf = prob_i;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                        if (lane >= off) cdf += prev;
                    }
                    const float u2 = philox_u01_sm120(seed_lo, seed_hi, rng_step, static_cast<uint32_t>(j + 16));
                    const uint32_t mask = __ballot_sync(0xffffffffu, lane < t_len && cdf > u2);
                    const int pick = (mask != 0u) ? (__ffs(mask) - 1) : max(t_len - 1, 0);
                    const int32_t corr = __shfl_sync(0xffffffffu, t_id, pick);
                    if (lane == 0) {
                        out_accepted_ids[j] = corr;
                        out_num_accepted[0] = j + 1;
                    }
                    rejected = true;
                    break;
                }
            }

            if (!rejected) {
                const int t_len = min(max(s_t_lens[k_drafts], 1), 32);
                const int32_t t_id = (lane < t_len) ? s_t_ids[k_drafts][lane] : -1;
                const float t_p = (lane < t_len) ? s_t_probs[k_drafts][lane] : 0.0f;
                float cdf = t_p;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                    if (lane >= off) cdf += prev;
                }
                const float u_bonus = philox_u01_sm120(seed_lo, seed_hi, rng_step, 31u);
                const uint32_t mask = __ballot_sync(0xffffffffu, lane < t_len && cdf > u_bonus);
                const int pick = (mask != 0u) ? (__ffs(mask) - 1) : (t_len - 1);
                const int32_t bonus = __shfl_sync(0xffffffffu, t_id, pick);
                if (lane == 0) {
                    out_accepted_ids[k_drafts] = bonus;
                    out_num_accepted[0] = k_drafts + 1;
                }
            }
        }
        trace_stamp_slot_v13_sm120(PERENCE_TRACE_VERIFY_END, s_tel[0][0], s_tel[0][1], s_tel[0][2]);
    }
    pdl_launch_dependents();
}

// V13-6a: `%globaltimer` resolution probe: 10,000 back-to-back reads on one thread; writes the
// minimum non-zero delta (ns) to out[0] and the total span (ns) to out[1].
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 1) void calibrate_globaltimer_v13_sm120(
    unsigned long long* __restrict__ out // [2]
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const unsigned long long t0 = globaltimer_ns_v13_sm120();
    unsigned long long prev = t0;
    unsigned long long min_delta = ~0ull;
    for (int i = 0; i < 10000; ++i) {
        const unsigned long long t = globaltimer_ns_v13_sm120();
        const unsigned long long d = t - prev;
        if (d != 0ull && d < min_delta) min_delta = d;
        prev = t;
    }
    out[0] = (min_delta == ~0ull) ? 0ull : min_delta;
    out[1] = prev - t0;
}

// V13-6c: one-thread `%globaltimer` stamp of `phase` into the current round (no-op when tracing
// is off). The host launches it with PERENCE_TRACE_VERIFY_BEGIN right before the decode / verify
// forward's `embed_tokens_to_hc4`, so every round gets a real `tvb` next to the in-kernel `tve`.
// Grid: (1, 1, 1), Block: (1, 1, 1).
extern "C" __global__ __launch_bounds__(32, 1) void trace_stamp_v13_sm120(unsigned int phase) {
    trace_stamp_slot_v13_sm120(phase);
}

// V13-6b: `moe_router_top8_256_fast` + optional per-layer expert histogram. When `hist_layer` is
// non-null, lanes 0..7 add 1 to `hist_layer[expert]` for every selected expert with a
// fire-and-forget `red.global.add.u32` (no return value, no stall on the router critical path).
// Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_router_top8_256_fast_hist_v13_sm120(
    const float* __restrict__ logits,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_weights,
    uint32_t* __restrict__ hist_layer, // [256] (nullable)
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int e = threadIdx.x;
    const int warp_id = e >> 5;
    const int lane = e & 31;

    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_inv_sum;
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];
    __shared__ int32_t s_win_i;

    pdl_wait_primary();

    const float v = logits[(size_t)b * 256 + e];
    // V13: early PDL trigger: the only global read is done; dependents only prefetch their own
    // weights before their own pdl_wait_primary().
    pdl_launch_dependents();
    const float wmax = warp_reduce_max_sm120(v);
    if (lane == 0) s_red[warp_id] = wmax;
    __syncthreads();

    if (e < 32) {
        float m = (e < 8) ? s_red[e] : -__int_as_float(0x7f800000);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        }
        if (e == 0) s_max = m;
    }
    __syncthreads();

    const float p = __expf(v - s_max);
    const float wsum = warp_reduce_sum(p);
    if (lane == 0) s_red[warp_id] = wsum;
    __syncthreads();

    if (e < 32) {
        float s = (e < 8) ? s_red[e] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
        }
        if (e == 0) s_inv_sum = 1.0f / fmaxf(s, 1e-12f);
    }
    __syncthreads();

    float prob = p * s_inv_sum;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = prob;
        int32_t bi = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            argmax_update_sm120(bv, bi, ov, oi);
        }
        if (lane == 0) {
            s_wv[warp_id] = bv;
            s_wi[warp_id] = bi;
        }
        __syncthreads();

        if (e < 32) {
            float wv = (e < 8) ? s_wv[e] : -2.0f;
            int32_t wi = (e < 8) ? s_wi[e] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                argmax_update_sm120(wv, wi, ov, oi);
            }
            if (e == 0) {
                s_sel_v[k] = wv;
                s_sel_i[k] = wi;
                s_win_i = wi;
            }
        }
        __syncthreads();

        if (e == s_win_i) {
            prob = -2.0f;
        }
    }

    if (e < 32) {
        const float my_v = (e < 8) ? s_sel_v[e] : 0.0f;
        float norm_sum = my_v;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
        }
        if (e < 8) {
            const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
            top_idx[(size_t)b * 8 + e] = s_sel_i[e];
            top_weights[(size_t)b * 8 + e] = my_v * inv;
            if (hist_layer != nullptr) {
                asm volatile("red.global.add.u32 [%0], 1;" :: "l"(hist_layer + s_sel_i[e]) : "memory");
            }
        }
    }
}

// V13-8a: 16-slot continuous-batching paged FP8 E4M3 decode attention (D = 256, 16 Q / 2 KV heads).
//   - Each of the C concurrent sequences reads its own `page_table[c, :]` and `seq_lens[c]`;
//     pages hold 16 or 64 tokens (`page_shift` = 4 or 6) of [2, 256] FP8 K/V + per-head scales.
//   - Same single-pass online softmax as `fused_full_attn_decode_fp8_d256` (8 warps stride over
//     positions, merged in SMEM), gated by sigmoid(gate).
// Grid: (16, C, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void full_attn_paged_fp8_decode_multi_slot_v13_sm120(
    const float* __restrict__ q_rot,         // [C, 16, 256] f32
    const float* __restrict__ gate_in,       // [C, 16, 256] f32
    const uint8_t* __restrict__ k_pages,     // [num_pages, page_size, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,      // [num_pages, page_size, 2] f32
    const uint8_t* __restrict__ v_pages,     // [num_pages, page_size, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,      // [num_pages, page_size, 2] f32
    const int32_t* __restrict__ page_table,  // [C, max_pages_per_seq]
    const int32_t* __restrict__ seq_lens,    // [C]
    float* __restrict__ out,                 // [C, 16, 256] f32
    int max_pages_per_seq,
    int page_shift,                          // 4 (16 tokens/page) or 6 (64 tokens/page)
    float scale,
    int C
) {
    const int qh = blockIdx.x;
    const int c = blockIdx.y;
    if (qh >= 16 || c >= C || c >= 64) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;
    const int page_mask = (1 << page_shift) - 1;

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][264];

    pdl_wait_primary();

    const int len = seq_lens[c];
    const int d_base = lane << 3;
    const float* q_head = q_rot + ((size_t)c * 16 + qh) * 256 + d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_head);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + 4);
    // V13: early PDL trigger: dependents only prefetch their own weights before their own wait.
    pdl_launch_dependents();

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = warp_id; kp < len; kp += 8) {
        const size_t tok =
            ((size_t)page_table[(size_t)c * max_pages_per_seq + (kp >> page_shift)] << page_shift) +
            (size_t)(kp & page_mask);
        const size_t kv_base = (tok * 2 + kvh) * 256 + d_base;
        const uint2 kraw = *reinterpret_cast<const uint2*>(k_pages + kv_base);
        const uint16_t* kp2 = reinterpret_cast<const uint16_t*>(&kraw);
        const float2 k0 = fp8x2_to_f2(kp2[0]);
        const float2 k1 = fp8x2_to_f2(kp2[1]);
        const float2 k2 = fp8x2_to_f2(kp2[2]);
        const float2 k3 = fp8x2_to_f2(kp2[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        const float score =
            __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0) * (k_scales[tok * 2 + kvh] * scale);

        const float new_max = (l_sum > 0.0f) ? fmaxf(m_max, score) : score;
        const float exp_old = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
        const float exp_cur = __expf(score - new_max);
        const float ev = exp_cur * v_scales[tok * 2 + kvh];

        const uint2 vraw = *reinterpret_cast<const uint2*>(v_pages + kv_base);
        const uint16_t* vp2 = reinterpret_cast<const uint16_t*>(&vraw);
        const float2 v0 = fp8x2_to_f2(vp2[0]);
        const float2 v1 = fp8x2_to_f2(vp2[1]);
        const float2 v2 = fp8x2_to_f2(vp2[2]);
        const float2 v3 = fp8x2_to_f2(vp2[3]);

        o0 = fmaf(ev, v0.x, o0 * exp_old);
        o1 = fmaf(ev, v0.y, o1 * exp_old);
        o2 = fmaf(ev, v1.x, o2 * exp_old);
        o3 = fmaf(ev, v1.y, o3 * exp_old);
        o4 = fmaf(ev, v2.x, o4 * exp_old);
        o5 = fmaf(ev, v2.y, o5 * exp_old);
        o6 = fmaf(ev, v3.x, o6 * exp_old);
        o7 = fmaf(ev, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    s_wo[warp_id][d_base] = o0;
    s_wo[warp_id][d_base + 1] = o1;
    s_wo[warp_id][d_base + 2] = o2;
    s_wo[warp_id][d_base + 3] = o3;
    s_wo[warp_id][d_base + 4] = o4;
    s_wo[warp_id][d_base + 5] = o5;
    s_wo[warp_id][d_base + 6] = o6;
    s_wo[warp_id][d_base + 7] = o7;
    __syncthreads();

    float g_max = -3.402823466e+38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wl[w] > 0.0f) g_max = fmaxf(g_max, s_wm[w]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][tid], scale_w, g_o);
    }
    const size_t out_idx = ((size_t)c * 16 + qh) * 256 + tid;
    out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
}

// V13-8c: 16-slot continuous-batching Q/K GemmaRMSNorm + interleaved 3D mRoPE + paged FP8 E4M3
// KV scatter. Same math as `full_attn_prep_mrope_kv_fp8_d256_impl` for one token per slot, but
// slot c's token (position p = seq_lens[c] - 1) writes its K / V bytes and per-head scales into
// page row `(page_table[c, p >> page_shift] << page_shift) + (p & page_mask)` of the layer's
// paged pool; Q and the gate go to contiguous [C, 16, 256] scratch for the paged decode kernel.
// Grid: (16, C, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120(
    const float* __restrict__ q_and_gate,       // [C, 16, 512]
    const float* __restrict__ k_in,             // [C, 2, 256]
    const float* __restrict__ v_in,             // [C, 2, 256]
    const __nv_bfloat16* __restrict__ q_norm_w, // [256] bf16
    const __nv_bfloat16* __restrict__ k_norm_w, // [256] bf16
    const int32_t* __restrict__ pos_t,          // [C] (nullable -> seq_lens[c] - 1)
    const int32_t* __restrict__ pos_h,          // [C] (nullable -> seq_lens[c] - 1)
    const int32_t* __restrict__ pos_w,          // [C] (nullable -> seq_lens[c] - 1)
    const int32_t* __restrict__ page_table,     // [C, max_pages_per_seq]
    const int32_t* __restrict__ seq_lens,       // [C] tokens including this one
    float* __restrict__ q_rot_out,              // [C, 16, 256] f32
    float* __restrict__ gate_out,               // [C, 16, 256] f32
    uint8_t* __restrict__ k_pages,              // [num_pages, page_size, 2, 256] fp8 e4m3
    float* __restrict__ k_scales,               // [num_pages, page_size, 2] f32
    uint8_t* __restrict__ v_pages,              // [num_pages, page_size, 2, 256] fp8 e4m3
    float* __restrict__ v_scales,               // [num_pages, page_size, 2] f32
    int max_pages_per_seq,
    int page_shift,                             // 4 (16 tokens/page) or 6 (64 tokens/page)
    int C
) {
    const int qh = blockIdx.x;
    const int c = blockIdx.y;
    if (qh >= 16 || c >= C || c >= 64) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];
    __shared__ float s_red_v[8];
    __shared__ float s_inv_sc[2];

    pdl_wait_primary();

    const int p = seq_lens[c] - 1;

    // Step 1: Q GemmaRMSNorm (scaled by 1/sqrt(256)) + gate extract + interleaved 3D mRoPE.
    const float qr = q_and_gate[(size_t)c * 8192 + qh * 512 + tid];
    gate_out[(size_t)c * 4096 + qh * 256 + tid] = q_and_gate[(size_t)c * 8192 + qh * 512 + 256 + tid];

    const float qsq_w = warp_reduce_sum(qr * qr);
    if (lane == 0) s_red[warp_id] = qsq_w;
    __syncthreads();
    if (tid < 32) {
        const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
        if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f) * rsqrtf(256.0f);
    }
    __syncthreads();
    s_q[tid] = qr * s_red[0] * (1.0f + __bfloat162float(q_norm_w[tid]));
    __syncthreads();

    float rot_c = 1.0f;
    float rot_s = 0.0f;
    if (tid < 32) {
        const int rem3 = tid % 3;
        const int32_t rp = (rem3 == 1)
            ? ((pos_h != nullptr) ? pos_h[c] : p)
            : ((rem3 == 2 && tid < 30)
                ? ((pos_w != nullptr) ? pos_w[c] : p)
                : ((pos_t != nullptr) ? pos_t[c] : p));
        mrope_sincos_d64(rp, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();
    q_rot_out[(size_t)c * 4096 + qh * 256 + tid] = s_q[tid];

    // Step 2: K GemmaRMSNorm + mRoPE + dynamic FP8 K & V scatter into the slot's page row
    // (one leader block per KV head).
    if ((qh & 7) == 0) {
        const float kr = k_in[(size_t)c * 512 + kvh * 256 + tid];
        const float ksq_w = warp_reduce_sum(kr * kr);
        if (lane == 0) s_red[warp_id] = ksq_w;
        __syncthreads();
        if (tid < 32) {
            const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f);
        }
        __syncthreads();
        s_k[tid] = kr * s_red[0] * (1.0f + __bfloat162float(k_norm_w[tid]));
        __syncthreads();
        if (tid < 32) {
            const float k0 = s_k[tid];
            const float k1 = s_k[tid + 32];
            s_k[tid]      = k0 * rot_c - k1 * rot_s;
            s_k[tid + 32] = k0 * rot_s + k1 * rot_c;
        }
        __syncthreads();

        const float k_val = s_k[tid];
        const float v_val = v_in[(size_t)c * 512 + kvh * 256 + tid];
        const float k_wmax = warp_reduce_max_sm120(fabsf(k_val));
        const float v_wmax = warp_reduce_max_sm120(fabsf(v_val));
        if (lane == 0) {
            s_red[warp_id] = k_wmax;
            s_red_v[warp_id] = v_wmax;
        }
        __syncthreads();

        const size_t row =
            ((size_t)page_table[(size_t)c * max_pages_per_seq + (p >> page_shift)] << page_shift) +
            (size_t)(p & ((1 << page_shift) - 1));
        if (tid < 32) {
            const float k_max = warp_reduce_max_sm120((tid < 8) ? s_red[tid] : 0.0f);
            const float v_max = warp_reduce_max_sm120((tid < 8) ? s_red_v[tid] : 0.0f);
            if (tid == 0) {
                // 1e-30f floor: subnormal heads never overflow 448 / max -> +inf (0 * inf = NaN).
                k_scales[row * 2 + kvh] = (k_max > 1e-30f) ? (k_max * (1.0f / 448.0f)) : 1.0f;
                v_scales[row * 2 + kvh] = (v_max > 1e-30f) ? (v_max * (1.0f / 448.0f)) : 1.0f;
                s_inv_sc[0] = (k_max > 1e-30f) ? (448.0f / k_max) : 0.0f;
                s_inv_sc[1] = (v_max > 1e-30f) ? (448.0f / v_max) : 0.0f;
            }
        }
        __syncthreads();

        const size_t kv_off = row * 512 + kvh * 256 + tid;
        k_pages[kv_off] = f32_to_fp8_e4m3_sm120(k_val * s_inv_sc[0]);
        v_pages[kv_off] = f32_to_fp8_e4m3_sm120(v_val * s_inv_sc[1]);
    }
    pdl_launch_dependents();
}

// Causal 4-tap depthwise conv + SiLU over the single-stream `[8192, 3]` shift register
// `st[ch * 3 + 0..2] = [x(t-3), x(t-2), x(t-1)]` (same layout and FMA order as
// `gdn_apply_conv1d_silu_lane0_sm120`). Returns the SiLU output and the two entries that survive
// the shift (`s1`, `s2`) so the writer can store `[s1, s2, x0]` without re-reading.
__device__ __forceinline__ float gdn_shift_conv_silu_v13_sm120(
    const float* st, const __nv_bfloat16* __restrict__ conv_w,
    int ch, float x0, float& s1, float& s2
) {
    const float* r = st + (size_t)ch * 3;
    const float s0 = r[0];
    s1 = r[1];
    s2 = r[2];
    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    return silu_f(fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x0 * w23.y))));
}

// V13-8b: 16-slot continuous-batching Gated DeltaNet decode: C independent sequences each advance
// their own `[8192, 3]` conv shift register + BF16 recurrent state (`conv_state_ptrs[c]`,
// `ssm_state_ptrs[c]`) in ONE launch. Per slot the math equals one token of the single-stream
// conv + `fused_linear_attn_sm120_d128`, and the conv layout is identical, so a prefilled slot's
// state moves in with a plain copy.
//   - v channels have exactly one reader (their owning block), which shifts them in place.
//   - q/k channels of key head `kh` are read by 16 blocks (2 value heads x 8 column tiles). Each
//     block takes a ticket (`conv_tickets[c * 16 + kh]`) after its reads are consumed; the 16th
//     block shifts the register and resets the ticket to 0 for the next launch.
// Grid: (32, 8, C), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gdn_decode_multi_slot_v13_sm120(
    const float* __restrict__ qkv_raw,                 // [C, 8192] raw (pre-conv)
    const __nv_bfloat16* __restrict__ conv_w,          // [8192, 4] bf16 (0 = oldest, 3 = current)
    const float* __restrict__ a_proj,                  // [C, 32]
    const float* __restrict__ b_proj,                  // [C, 32]
    const __nv_bfloat16* __restrict__ A_log,           // [32]
    const __nv_bfloat16* __restrict__ dt_bias,         // [32]
    __nv_bfloat16* const* __restrict__ ssm_state_ptrs, // [C] -> [32, 128, 128] bf16
    float* const* __restrict__ conv_state_ptrs,        // [C] -> [8192, 3] f32 shift register
    unsigned int* __restrict__ conv_tickets,           // [MAX_CONCURRENT_SLOTS, 16] zero-initialized, self-resetting
    float* __restrict__ raw_out,                       // [C, 32, 128] f32
    int C
) {
    const int vh = blockIdx.x;
    const int col_tile = blockIdx.y;
    const int c = blockIdx.z;
    if (vh >= 32 || col_tile >= 8 || c >= C || c >= 64) return;

    const int dv_base = col_tile << 4;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_grp = tid >> 4;
    const int col = tid & 15;

    __shared__ __align__(16) __nv_bfloat16 s_state[128][16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[16];
    __shared__ float s_red_v[4][16];
    __shared__ float s_red_y[4][16];
    __shared__ float s_q_wsq[4];
    __shared__ float s_k_wsq[4];
    __shared__ int s_last_reader;

    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();

    __nv_bfloat16* head_ptr = ssm_state_ptrs[c] + (size_t)vh * 128 * 128;
    float* st = conv_state_ptrs[c];
    const float* x_t = qkv_raw + (size_t)c * 8192;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(&s_state[ki][half_col]) =
            *reinterpret_cast<const uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col);
    }

    const int ch_q = kh * 128 + tid;
    const int ch_k = 2048 + kh * 128 + tid;
    const float xq = x_t[ch_q];
    const float xk = x_t[ch_k];
    float q_s1, q_s2, k_s1, k_s2;
    const float q_raw = gdn_shift_conv_silu_v13_sm120(st, conv_w, ch_q, xq, q_s1, q_s2);
    const float k_raw = gdn_shift_conv_silu_v13_sm120(st, conv_w, ch_k, xk, k_s1, k_s2);
    if (tid < 16) {
        const int ch_v = 4096 + vh * 128 + dv_base + tid;
        const float xv = x_t[ch_v];
        float v_s1, v_s2;
        s_v[tid] = gdn_shift_conv_silu_v13_sm120(st, conv_w, ch_v, xv, v_s1, v_s2);
        // Sole reader of this v channel: shift it in place.
        st[(size_t)ch_v * 3] = v_s1;
        st[(size_t)ch_v * 3 + 1] = v_s2;
        st[(size_t)ch_v * 3 + 2] = xv;
    }
    // V13/V33: early PDL trigger + parallel 4-warp norm reduction merged into barrier #1.
    pdl_launch_dependents();
    const float q_wsq = warp_reduce_sum(q_raw * q_raw);
    const float k_wsq = warp_reduce_sum(k_raw * k_raw);
    if (lane == 0) {
        s_q_wsq[warp_id] = q_wsq;
        s_k_wsq[warp_id] = k_wsq;
    }
    // Barrier before taking the conv-state ticket: guarantees all 4 warps have finished
    // reading `st[ch_q*3..]` / `st[ch_k*3..]` before `tid == 0` signals another block to overwrite.
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last_reader = (atomicAdd(conv_tickets + c * 16 + kh, 1u) == 15u) ? 1 : 0;
    }
    __syncthreads();

    if (s_last_reader) {
        __threadfence();
        st[(size_t)ch_q * 3] = q_s1;
        st[(size_t)ch_q * 3 + 1] = q_s2;
        st[(size_t)ch_q * 3 + 2] = xq;
        st[(size_t)ch_k * 3] = k_s1;
        st[(size_t)ch_k * 3 + 1] = k_s2;
        st[(size_t)ch_k * 3 + 2] = xk;
        if (tid == 0) conv_tickets[c * 16 + kh] = 0u;
    }

    const float inv_q = rsqrtf(s_q_wsq[0] + s_q_wsq[1] + s_q_wsq[2] + s_q_wsq[3] + 1e-6f) * q_scale;
    const float inv_k = rsqrtf(s_k_wsq[0] + s_k_wsq[1] + s_k_wsq[2] + s_k_wsq[3] + 1e-6f);
    s_q[tid] = q_raw * inv_q;
    s_k[tid] = k_raw * inv_k;

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 3)][col]);
    }
    __syncthreads();

    const float x_a = a_proj[(size_t)c * 32 + vh] + dt_b;
    const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
    const float decay = __expf(a_exp * sp);
    const float beta = sigmoid_f(b_proj[(size_t)c * 32 + vh]);

    float pred_v = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int ki = k_grp + (r << 3);
        s_reg[r] *= decay;
        pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
    }
    pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
    if (lane < 16) s_red_v[warp_id][col] = pred_v;
    __syncthreads();
    const float full_pred_v = s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
    const float delta = beta * (s_v[col] - full_pred_v);

    float y = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int ki = k_grp + (r << 3);
        s_reg[r] = fmaf(s_k[ki], delta, s_reg[r]);
        y = fmaf(s_reg[r], s_q[ki], y);
    }
    y += __shfl_xor_sync(0xffffffffu, y, 16);
    if (lane < 16) s_red_y[warp_id][col] = y;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_state[k_grp + (r << 3)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    if (tid < 16) {
        raw_out[(size_t)c * 4096 + vh * 128 + dv_base + tid] =
            s_red_y[0][tid] + s_red_y[1][tid] + s_red_y[2][tid] + s_red_y[3][tid];
    }
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col) =
            *reinterpret_cast<const uint4*>(&s_state[ki][half_col]);
    }
}

#include "qwen4_sm120_prefill.cu"


// ============================================================================
// V14 (Wave 3A-1-Decode): MEGA-FUSED sm_120a DECODE KERNELS
// ============================================================================

// V14-1: hc inject + out-of-place stream combine + per-stream Gemma RMSNorm + weight-resident
// NVFP4 hc.down for B = 1..=8 in ONE launch (replaces `fused_hc_inject_rmsnorm_fp16_*_sm120` +
// `fused_hc_norm_down_nvfp4_batched_v13_sm120`: 2 launches/layer x 40 layers = 80 launches/token).
//   - Every block needs all 4 normalized streams of a token for its hc.down row, so each block
//     recomputes the 4 inject scales (64 KiB of L2-resident BF16 inject weights per token) instead
//     of waiting on another block; reads only `*_in` / `prev_*`, and only block 0 writes the shared
//     outputs, so `hc_streams_in != hc_streams_out` and `prev_hc_normed != next_hc_normed` are required.
//   - The 4 KiB hc.down row + 512 B scales are loaded into registers ONCE before pdl_wait_primary()
//     and reused for every token. Thread t owns groups t, t + 128, t + 256, t + 384 so the FP16 SMEM
//     reads are 32 B apart (2-way bank conflict at most) and the weight loads stay coalesced.
// Grid: (256, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_hc_inject_norm_down_v14_sm120(
    const __nv_bfloat16* __restrict__ inject_w_bf16, // [4, 8192] bf16
    const float* __restrict__ prev_hc_normed,        // [B, 8192] f32 (read-only)
    const float* __restrict__ block_out,             // [B, 2048] f32
    const float* __restrict__ hc_streams_in,         // [B, 4, 2048] f32 (read-only)
    float* __restrict__ hc_streams_out,              // [B, 4, 2048] f32 (block 0, nullable)
    const __nv_bfloat16* __restrict__ next_norm_w,   // [4, 2048] bf16 (Gemma 1 + w)
    const uint8_t* __restrict__ down_u8,             // [256, 4096] packed NVFP4
    const uint8_t* __restrict__ down_sc,             // [256, 512] FP8 E4M3 block-16 scales
    float down_ts,
    float* __restrict__ next_hc_normed,              // [B, 8192] f32 (block 0, nullable)
    __half* __restrict__ next_hc_normed_fp16,        // [B, 8192] fp16 (block 0, nullable)
    float* __restrict__ hc_low_out,                  // [B, 256] f32
    float eps,
    int B
) {
    const int row = blockIdx.x; // 0..255
    if (row >= 256 || B <= 0 || B > 8) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;

    __shared__ __align__(16) __half s_normed_h[8192]; // 16 KiB
    __shared__ float s_red[4][4];                     // [stream][warp]
    __shared__ float s_scale[4];
    __shared__ float s_inv[4];
    __shared__ float s_dot[4];

    uint2 wq[4];
    float sq[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q = tid + (k << 7);
        wq[k] = __ldcs(reinterpret_cast<const uint2*>(down_u8 + (size_t)row * 4096) + q);
        sq[k] = fp8x2_to_f2(static_cast<uint16_t>(__ldcs(down_sc + (size_t)row * 512 + q))).x;
    }

    pdl_wait_primary();

    const bool write_shared = (row == 0);
    for (int b = 0; b < B; ++b) {
        const float* prev_tok = prev_hc_normed + (size_t)b * 8192;
        const float* in_tok = hc_streams_in + (size_t)b * 8192;
        const float* bo_tok = block_out + (size_t)b * 2048;

        // Phase 1: 4 inject scales = 2 * sigmoid(dot(inject_w[s], prev_hc_normed[b]) / 4).
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (int pass = 0; pass < 8; ++pass) {
            const int vec_idx = tid + (pass << 7); // 0..1023 (x 8 = 8192)
            const float4 x0 = *reinterpret_cast<const float4*>(prev_tok + (vec_idx << 3));
            const float4 x1 = *reinterpret_cast<const float4*>(prev_tok + (vec_idx << 3) + 4);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 raw = reinterpret_cast<const uint4*>(inject_w_bf16 + (size_t)s * 8192)[vec_idx];
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 w0 = __bfloat1622float2(w2[0]);
                const float2 w1 = __bfloat1622float2(w2[1]);
                const float2 w2f = __bfloat1622float2(w2[2]);
                const float2 w3 = __bfloat1622float2(w2[3]);
                acc[s] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[s]))));
                acc[s] = fmaf(w2f.x, x1.x, fmaf(w2f.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[s]))));
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float ws = warp_reduce_sum(acc[s]);
            if (lane == 0) s_red[s][warp_id] = ws;
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = (s_red[tid][0] + s_red[tid][1]) + (s_red[tid][2] + s_red[tid][3]);
            s_scale[tid] = 2.0f * sigmoid_f(tot * 0.25f);
        }
        __syncthreads();

        // Phase 2a: combine + per-stream sum of squares (thread owns 16 contiguous columns).
        const int col = tid << 4;
        float ssq[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float sc = s_scale[s];
            float l = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int off = s * 2048 + col + (h << 2);
                const float4 bo = *reinterpret_cast<const float4*>(bo_tok + col + (h << 2));
                float4 v = *reinterpret_cast<const float4*>(in_tok + off);
                v.x = fmaf(bo.x, sc, v.x);
                v.y = fmaf(bo.y, sc, v.y);
                v.z = fmaf(bo.z, sc, v.z);
                v.w = fmaf(bo.w, sc, v.w);
                if (write_shared && hc_streams_out != nullptr) {
                    *reinterpret_cast<float4*>(hc_streams_out + (size_t)b * 8192 + off) = v;
                }
                l = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, l))));
            }
            ssq[s] = warp_reduce_sum(l);
        }
        if (lane == 0) {
            s_red[0][warp_id] = ssq[0];
            s_red[1][warp_id] = ssq[1];
            s_red[2][warp_id] = ssq[2];
            s_red[3][warp_id] = ssq[3];
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = (s_red[tid][0] + s_red[tid][1]) + (s_red[tid][2] + s_red[tid][3]);
            s_inv[tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();

        // Phase 2b: recombine, normalize with (1 + w), stage FP16 in SMEM, emit block-0 outputs.
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const float sc = s_scale[s];
            const float inv = s_inv[s];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int off = s * 2048 + col + (h << 2);
                const float4 bo = *reinterpret_cast<const float4*>(bo_tok + col + (h << 2));
                const float4 v = *reinterpret_cast<const float4*>(in_tok + off);
                const uint2 wr = *reinterpret_cast<const uint2*>(next_norm_w + off);
                const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
                const float2 g0 = __bfloat1622float2(g2[0]);
                const float2 g1 = __bfloat1622float2(g2[1]);
                float4 n;
                n.x = fmaf(bo.x, sc, v.x) * inv * (1.0f + g0.x);
                n.y = fmaf(bo.y, sc, v.y) * inv * (1.0f + g0.y);
                n.z = fmaf(bo.z, sc, v.z) * inv * (1.0f + g1.x);
                n.w = fmaf(bo.w, sc, v.w) * inv * (1.0f + g1.y);
                __half2 hh[2];
                hh[0] = __floats2half2_rn(n.x, n.y);
                hh[1] = __floats2half2_rn(n.z, n.w);
                const uint2 hu = *reinterpret_cast<const uint2*>(hh);
                *reinterpret_cast<uint2*>(s_normed_h + off) = hu;
                if (write_shared) {
                    if (next_hc_normed != nullptr) {
                        *reinterpret_cast<float4*>(next_hc_normed + (size_t)b * 8192 + off) = n;
                    }
                    if (next_hc_normed_fp16 != nullptr) {
                        *reinterpret_cast<uint2*>(next_hc_normed_fp16 + (size_t)b * 8192 + off) = hu;
                    }
                }
            }
        }
        __syncthreads();

        // Phase 3: NVFP4 hc.down row against the FP16 SMEM token (weights already in registers).
        float d = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = tid + (k << 7);
            d = fmaf(dot16_fp4_fp16x_h2_sm120(reinterpret_cast<const uint8_t*>(&wq[k]), s_normed_h + (q << 4)), sq[k], d);
        }
        const float ws = warp_reduce_sum(d);
        if (lane == 0) s_dot[warp_id] = ws;
        __syncthreads();
        if (tid == 0) {
            hc_low_out[(size_t)b * 256 + row] = ((s_dot[0] + s_dot[1]) + (s_dot[2] + s_dot[3])) * down_ts;
        }
    }

    pdl_launch_dependents();
}

// V14-2: GDN ping-pong speculative verify + per-head RMSNorm + sigmoid(z) gate for B = 1..=8 in ONE
// launch (replaces `fused_linear_attn_verify_pingpong_sm120_d128` + `gdn_rmsnorm_silu_gate_fp16_d128`:
// 2 launches/layer x 30 layers = 60 launches/token, 30 of them removed).
//   - The recurrence is the V9 ping-pong body unchanged (same state tile, same replay logs).
//   - A head's 128 columns are spread over 16 column blocks, and its RMSNorm needs all of them, so
//     each block publishes its `raw_out` columns (__threadfence + atomicAdd on `head_done[vh]`) and
//     the 16th block to arrive normalizes and gates the whole head for every token. That block
//     resets `head_done[vh]` to 0, so the counters (zeroed once at allocation) are ready for the next
//     launch and for CUDA graph replay.
//   - `raw_out` may alias `out` (each element is read, then written, by the same thread).
// Grid: (32, 16, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_gdn_verify_pingpong_rmsnorm_gate_v14_sm120(
    const float* __restrict__ qkv,             // [B, 8192] (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,          // [B, 32]
    const float* __restrict__ b_proj,          // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,   // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias, // [32] bf16
    const __nv_bfloat16* __restrict__ ssm_in,  // [32, 128, 128] bf16 (S_live, read-only)
    __nv_bfloat16* __restrict__ ssm_out,       // [32, 128, 128] bf16 (S_alt, final post-(B-1) state)
    float* raw_out,                            // [B, 32, 128] f32 (pre-norm scratch, may alias out)
    __nv_bfloat16* __restrict__ replay_kv_log, // [B-1, 48, 128] bf16 (nullable)
    float* __restrict__ replay_gb_log,         // [B-1, 64] f32 (nullable)
    const float* __restrict__ z,               // [B, 32, 128] f32
    const __nv_bfloat16* __restrict__ norm_w,  // [128] bf16 (non-shifted)
    float* out,                                // [B, 32, 128] f32 (may alias raw_out)
    __half* __restrict__ out_fp16,             // [B, 32, 128] fp16 (nullable)
    unsigned int* __restrict__ head_done,      // [32] arrival counters (zero-initialized once)
    int B
) {
    const int vh = blockIdx.x;       // 0..31
    const int col_tile = blockIdx.y; // 0..15
    if (vh >= 32 || col_tile >= 16 || B <= 0 || B > 8) return;

    const int dv_base = col_tile << 3;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_grp = tid >> 3;
    const int col = tid & 7;

    __shared__ __align__(16) __nv_bfloat16 s_state[128][8];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_q_wsq[4];
    __shared__ float s_k_wsq[4];
    __shared__ float s_red_v[4][8];
    __shared__ float s_red_y[4][8];
    __shared__ unsigned int s_is_last;

    const __nv_bfloat16* in_head_ptr = ssm_in + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head_ptr = ssm_out + (size_t)vh * 128 * 128;
    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();

    *reinterpret_cast<uint4*>(&s_state[tid][0]) =
        *reinterpret_cast<const uint4*>(in_head_ptr + (size_t)tid * 128 + dv_base);
    __syncthreads();

    float s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][col]);
    }

    for (int t = 0; t < B; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        const float q_raw = qkv_t[kh * 128 + tid];
        const float k_raw = qkv_t[2048 + kh * 128 + tid];
        s_q[tid] = q_raw;
        s_k[tid] = k_raw;

        const float q_wsq = warp_reduce_sum(q_raw * q_raw);
        const float k_wsq = warp_reduce_sum(k_raw * k_raw);
        if (lane == 0) {
            s_q_wsq[warp_id] = q_wsq;
            s_k_wsq[warp_id] = k_wsq;
        }
        __syncthreads();

        const float inv_q = rsqrtf(s_q_wsq[0] + s_q_wsq[1] + s_q_wsq[2] + s_q_wsq[3] + 1e-6f) * q_scale;
        const float inv_k = rsqrtf(s_k_wsq[0] + s_k_wsq[1] + s_k_wsq[2] + s_k_wsq[3] + 1e-6f);

        const float x_a = a_proj[(size_t)t * 32 + vh] + dt_b;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[(size_t)t * 32 + vh]);

        if (t < B - 1) {
            if (replay_kv_log != nullptr) {
                const size_t kv_t_base = (size_t)t * (48 * 128);
                if (((vh & 1) == 0) && col_tile == 0) {
                    replay_kv_log[kv_t_base + (size_t)kh * 128 + tid] = __float2bfloat16(k_raw * inv_k);
                }
                if (tid < 8) {
                    replay_kv_log[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + tid] =
                        __float2bfloat16(qkv_t[4096 + vh * 128 + dv_base + tid]);
                }
            }
            if (replay_gb_log != nullptr && col_tile == 0 && tid == 0) {
                const size_t gb_t_base = (size_t)t * 64;
                replay_gb_log[gb_t_base + vh] = decay;
                replay_gb_log[gb_t_base + 32 + vh] = beta;
            }
        }

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ki = k_grp + (r << 4);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki] * inv_k, pred_v);
        }
        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 8);
        if (lane < 8) s_red_v[warp_id][col] = pred_v;
        __syncthreads();

        const float full_pred_v = s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
        const float v_val = qkv_t[4096 + vh * 128 + dv_base + col];
        const float delta = beta * (v_val - full_pred_v);

        float y = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ki = k_grp + (r << 4);
            s_reg[r] = fmaf(s_k[ki] * inv_k, delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki] * inv_q, y);
        }
        y += __shfl_xor_sync(0xffffffffu, y, 16);
        y += __shfl_xor_sync(0xffffffffu, y, 8);
        if (lane < 8) s_red_y[warp_id][col] = y;
        __syncthreads();

        if (tid < 8) {
            raw_out[(size_t)t * 4096 + vh * 128 + dv_base + tid] =
                s_red_y[0][tid] + s_red_y[1][tid] + s_red_y[2][tid] + s_red_y[3][tid];
        }
        if (t + 1 < B) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_state[k_grp + (r << 4)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    *reinterpret_cast<uint4*>(out_head_ptr + (size_t)tid * 128 + dv_base) =
        *reinterpret_cast<const uint4*>(&s_state[tid][0]);

    // Publish this block's raw_out columns; the last of the head's 16 column blocks gates the head.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_is_last = (atomicAdd(&head_done[vh], 1u) == 15u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) return;
    __threadfence();
    if (tid == 0) head_done[vh] = 0u;

    pdl_launch_dependents();

    const float nw = __bfloat162float(norm_w[tid]);
    for (int t = 0; t < B; ++t) {
        const size_t idx = (size_t)t * 4096 + (size_t)vh * 128 + tid;
        const float yv = __ldcg(raw_out + idx);
        const float wsq = warp_reduce_sum(yv * yv);
        if (lane == 0) s_q_wsq[warp_id] = wsq;
        __syncthreads();
        const float inv_rms =
            rsqrtf((s_q_wsq[0] + s_q_wsq[1] + s_q_wsq[2] + s_q_wsq[3]) * (1.0f / 128.0f) + 1e-6f);
        const float res = yv * inv_rms * nw * sigmoid_f(z[idx]);
        out[idx] = res;
        if (out_fp16 != nullptr) {
            out_fp16[idx] = __float2half_rn(res);
        }
        __syncthreads();
    }
}

// V14-3: routed top-8 NVFP4 down_reduce + gated shared-expert down in ONE accumulator for B = 1..=16
// (replaces the separate shared down launch + `moe_nvfp4_down_reduce_l2_staged_v13_sm120`:
// 2 launches/layer x 40 layers = 80 launches/token, 40 of them removed).
//   - Routed path is the V13 staged kernel: mid [8, 512] bf16 staged once in swizzled SMEM, warp w
//     owns top-8 slot w, half-warp lanes own 32 weights, L2::evict_normal weight loads.
//   - Shared path: warps 0..3 each also own 2 of the block's 8 shared-expert rows in the same
//     half-warp layout, in F32 against `shared_mid` staged in 2 KiB SMEM (so SwiGLU spikes above the
//     FP16/BF16 range cannot overflow). The shared weights are constant, so they are loaded before
//     pdl_wait_primary().
//   - out[row] = fma(sigmoid(shared_gate) (1 when null), shared_dot * shared_ts, sum_slot routed).
// Grid: (256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_shared_reduce_v14_sm120(
    const uint8_t* __restrict__ down_u8,        // [E, 2048, 256] packed NVFP4
    const uint8_t* __restrict__ down_sc,        // [E, 2048, 32] FP8 E4M3 scales
    const float* __restrict__ down_ts,          // [E]
    const int32_t* __restrict__ topk_ids,       // [B, 8]
    const float* __restrict__ topk_weights,     // [B, 8]
    const __nv_bfloat16* __restrict__ mid_in_bf,// [B, 8, 512] bf16
    const uint8_t* __restrict__ shared_down_u8, // [2048, 256] packed NVFP4
    const uint8_t* __restrict__ shared_down_sc, // [2048, 32] FP8 E4M3 scales
    float shared_down_ts,
    const float* __restrict__ shared_mid,       // [B, 512] f32
    const float* __restrict__ shared_gate,      // [B] pre-sigmoid (nullable)
    float* __restrict__ out                     // [B, 2048] f32
) {
    const int tok = blockIdx.y;
    topk_ids += (size_t)tok * 8;
    topk_weights += (size_t)tok * 8;
    mid_in_bf += (size_t)tok * 4096;
    shared_mid += (size_t)tok * 512;
    out += (size_t)tok * 2048;

    __shared__ __nv_bfloat162 s_fp4_bf16_lut[256];
    __shared__ __align__(16) uint4 s_mid[512];
    __shared__ __align__(16) float s_sh_mid[512];
    __shared__ float s_part[8][8]; // [slot][row in block]
    __shared__ float s_sh[8];      // shared-expert dot per row in block
    __shared__ float s_sg;

    const int tid = threadIdx.x;
    const int slot = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int hl = lane & 15;
    const int row0 = blockIdx.x * 8;

    s_fp4_bf16_lut[tid] = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(tid));

    // Shared-expert weights (constant): warps 0..3 own rows row0 + 2 * slot + hw.
    const bool sh_warp = slot < 4;
    const int sh_row = row0 + ((slot & 3) << 1) + hw;
    uint4 sh_w = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sh_c = 0;
    if (sh_warp) {
        sh_w = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(shared_down_u8 + (size_t)sh_row * 256) + hl);
        sh_c = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(shared_down_sc + (size_t)sh_row * 32) + hl);
    }

    pdl_wait_primary();

    const int e = topk_ids[slot];
    const float rw = topk_weights[slot] * down_ts[e];
    const uint8_t* w_base = down_u8 + ((size_t)e * 2048 + row0 + hw) * 256;
    const uint8_t* s_base = down_sc + ((size_t)e * 2048 + row0 + hw) * 32;
    const uint4 r0 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base) + hl);
    const uint4 r1 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 2 * 256) + hl);
    const uint4 r2 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 4 * 256) + hl);
    const uint4 r3 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 6 * 256) + hl);
    const uint16_t c0 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base) + hl);
    const uint16_t c1 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 2 * 32) + hl);
    const uint16_t c2 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 4 * 32) + hl);
    const uint16_t c3 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 6 * 32) + hl);

    {
        const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid_in_bf);
        s_mid[mid_swz_v13_sm120(tid)] = mid_u4[tid];
        s_mid[mid_swz_v13_sm120(tid + 256)] = mid_u4[tid + 256];
        if (tid < 128) {
            reinterpret_cast<float4*>(s_sh_mid)[tid] = reinterpret_cast<const float4*>(shared_mid)[tid];
        }
    }
    if (tid == 0) {
        s_sg = (shared_gate != nullptr) ? sigmoid_f(shared_gate[tok]) : 1.0f;
    }
    __syncthreads();
    pdl_launch_dependents();

    const int mc = (slot << 6) + (hl << 2);
    const uint4 m0r = s_mid[mid_swz_v13_sm120(mc)];
    const uint4 m1r = s_mid[mid_swz_v13_sm120(mc + 1)];
    const uint4 m2r = s_mid[mid_swz_v13_sm120(mc + 2)];
    const uint4 m3r = s_mid[mid_swz_v13_sm120(mc + 3)];
    const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&m0r);
    const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&m1r);
    const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&m2r);
    const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&m3r);

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const uint4 raw = (it == 0) ? r0 : ((it == 1) ? r1 : ((it == 2) ? r2 : r3));
        const uint16_t scp = (it == 0) ? c0 : ((it == 1) ? c1 : ((it == 2) ? c2 : c3));
        const uint8_t* by = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(scp);

        __nv_bfloat162 a0 = __hmul2(s_fp4_bf16_lut[by[0]], m0[0]);
        a0 = __hfma2(s_fp4_bf16_lut[by[1]], m0[1], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[2]], m0[2], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[3]], m0[3], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[4]], m1[0], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[5]], m1[1], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[6]], m1[2], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[7]], m1[3], a0);
        const float2 f0 = __bfloat1622float2(a0);

        __nv_bfloat162 a1 = __hmul2(s_fp4_bf16_lut[by[8]], m2[0]);
        a1 = __hfma2(s_fp4_bf16_lut[by[9]], m2[1], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[10]], m2[2], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[11]], m2[3], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[12]], m3[0], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[13]], m3[1], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[14]], m3[2], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[15]], m3[3], a1);
        const float2 f1 = __bfloat1622float2(a1);

        float v = (f0.x + f0.y) * sc.x;
        v = fmaf(f1.x + f1.y, sc.y, v);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (hl == 0) {
            s_part[slot][(it << 1) + hw] = v * rw;
        }
    }

    if (sh_warp) {
        // F32 shared-expert dot: lane hl owns groups 2hl (bytes 0..7) and 2hl + 1 (bytes 8..15).
        const uint8_t* by = reinterpret_cast<const uint8_t*>(&sh_w);
        const float* m = s_sh_mid + (hl << 5);
        float d0 = 0.0f;
        float d1 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 wa = __half22float2(decode_fp4x2_to_h2_sm120(by[p]));
            const float2 wb = __half22float2(decode_fp4x2_to_h2_sm120(by[p + 8]));
            d0 = fmaf(wa.y, m[(p << 1) + 1], fmaf(wa.x, m[p << 1], d0));
            d1 = fmaf(wb.y, m[16 + (p << 1) + 1], fmaf(wb.x, m[16 + (p << 1)], d1));
        }
        const float2 sc = fp8x2_to_f2(sh_c);
        float v = fmaf(d1, sc.y, d0 * sc.x);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (hl == 0) {
            s_sh[sh_row - row0] = v * shared_down_ts;
        }
    }
    __syncthreads();

    if (tid < 8) {
        float total = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            total += s_part[s][tid];
        }
        out[row0 + tid] = fmaf(s_sg, s_sh[tid], total);
    }
}

// ============================================================================
// V14.1: K = 8192 WEIGHT-RESIDENT SMALL-N GEMV, GATED MoE SHARED DOWN, MULTI-SLOT LAYER-1 PLE
// ============================================================================

// V14.1-1: small-N NVFP4 FP16x GEMV specialized for K = 8192 and B = 1..=8 (hc.down [256, 8192],
// 80 launches/token). K / 32 = 256 = blockDim.x, so every thread loads exactly one 16-byte weight
// chunk (32 NVFP4 weights, groups 2 tid and 2 tid + 1) and one FP8x2 scale pair, both before
// pdl_wait_primary(), and reuses them for all B tokens in a single pass (no K loop and no second
// weight read for B = 5..8 as in the b4 tiler). Per group the arithmetic is the b4 kernel's FP16
// half2 chain scaled in F32; each token keeps one F32 accumulator.
// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120(
    const uint8_t* __restrict__ W_u8,   // [N, 4096] packed NVFP4 (K = 8192)
    const uint8_t* __restrict__ W_scale,// [N, 512] FP8 E4M3 block-16 scales
    float tensor_scale,
    const __half* __restrict__ X_fp16,  // [B, 8192]
    float* __restrict__ Y,              // [B, N]
    int N,
    int B                               // 1 <= B <= 8
) {
    const int row = blockIdx.x;
    if (row >= N || B <= 0 || B > 8) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[8][8];

    const uint4 w = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_u8 + (size_t)row * 4096) + tid);
    const uint16_t sc_raw = ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * 512) + tid);

    pdl_wait_primary();

    const float2 sc = fp8x2_to_f2(sc_raw);
    const __half* xb = X_fp16 + (tid << 5);
    float acc[8];
    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

    #pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        const uint32_t w_lo = (g == 0) ? w.x : w.z;
        const uint32_t w_hi = (g == 0) ? w.y : w.w;
        const float gsc = (g == 0) ? sc.x : sc.y;
        const __half* xg = xb + (g << 4);
        const __half2 w0 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo & 0xFFu));
        const __half2 w1 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((w_lo >> 8) & 0xFFu));
        const __half2 w2 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((w_lo >> 16) & 0xFFu));
        const __half2 w3 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 24));
        const __half2 w4 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi & 0xFFu));
        const __half2 w5 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((w_hi >> 8) & 0xFFu));
        const __half2 w6 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((w_hi >> 16) & 0xFFu));
        const __half2 w7 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 24));
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < B) {
                const uint4* xr = reinterpret_cast<const uint4*>(xg + (size_t)bi * 8192);
                const uint4 xa = xr[0];
                const uint4 xc = xr[1];
                const __half2* ha = reinterpret_cast<const __half2*>(&xa);
                const __half2* hc = reinterpret_cast<const __half2*>(&xc);
                __half2 a = __hfma2(w3, ha[3], __hfma2(w2, ha[2], __hfma2(w1, ha[1], __hmul2(w0, ha[0]))));
                a = __hfma2(w7, hc[3], __hfma2(w6, hc[2], __hfma2(w5, hc[1], __hfma2(w4, hc[0], a))));
                const float2 f = __half22float2(a);
                acc[bi] = fmaf(f.x + f.y, gsc, acc[bi]);
            }
        }
    }

    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        if (bi < B) {
            const float ws = warp_reduce_sum(acc[bi]);
            if (lane == 0) s_red[bi][warp_id] = ws;
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < 32) {
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < B) {
                const float tot = warp_reduce_sum((tid < 8) ? s_red[bi][tid] : 0.0f);
                if (tid == 0) {
                    Y[(size_t)bi * N + row] = tot * tensor_scale;
                }
            }
        }
    }
}

// V14.1-2: `moe_nvfp4_down_shared_reduce_v14_sm120` with the shared-expert gate GEMV folded in
// (removes the separate 40-launch/token `shared_gate_w` GEMV). The pre-sigmoid gate is
// dot(shared_gate_w[0..2048], x_in[tok]): thread tid owns elements 8 tid .. 8 tid + 7 (one uint4
// of BF16 gate weights loaded before pdl_wait_primary(), two float4 of x_in after it), each warp
// reduces with warp_reduce_sum into s_gate_red, and the 8 warp sums are added in order by the
// output threads after the existing barriers. A null shared_gate_w or x_in means gate 1.
// Routed and shared down paths are unchanged from the V14 kernel.
// Grid: (256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_shared_gated_reduce_v14_sm120(
    const uint8_t* __restrict__ down_u8,         // [E, 2048, 256] packed NVFP4
    const uint8_t* __restrict__ down_sc,         // [E, 2048, 32] FP8 E4M3 scales
    const float* __restrict__ down_ts,           // [E]
    const int32_t* __restrict__ topk_ids,        // [B, 8]
    const float* __restrict__ topk_weights,      // [B, 8]
    const __nv_bfloat16* __restrict__ mid_in_bf, // [B, 8, 512] bf16
    const uint8_t* __restrict__ shared_down_u8,  // [2048, 256] packed NVFP4
    const uint8_t* __restrict__ shared_down_sc,  // [2048, 32] FP8 E4M3 scales
    float shared_down_ts,
    const float* __restrict__ shared_mid,        // [B, 512] f32
    const __nv_bfloat16* __restrict__ shared_gate_w, // [2048] bf16 (nullable -> gate = 1.0f)
    const float* __restrict__ x_in,              // [B, 2048] f32 (used when shared_gate_w != nullptr)
    float* __restrict__ out                      // [B, 2048] f32
) {
    const int tok = blockIdx.y;
    topk_ids += (size_t)tok * 8;
    topk_weights += (size_t)tok * 8;
    mid_in_bf += (size_t)tok * 4096;
    shared_mid += (size_t)tok * 512;
    out += (size_t)tok * 2048;

    __shared__ __nv_bfloat162 s_fp4_bf16_lut[256];
    __shared__ __align__(16) uint4 s_mid[512];
    __shared__ __align__(16) float s_sh_mid[512];
    __shared__ float s_part[8][8]; // [slot][row in block]
    __shared__ float s_sh[8];      // shared-expert dot per row in block
    __shared__ float s_gate_red[8];

    const int tid = threadIdx.x;
    const int slot = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int hl = lane & 15;
    const int row0 = blockIdx.x * 8;
    const bool has_gate = (shared_gate_w != nullptr) && (x_in != nullptr);

    s_fp4_bf16_lut[tid] = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(tid));

    // Shared-expert weights (constant): warps 0..3 own rows row0 + 2 * slot + hw.
    const bool sh_warp = slot < 4;
    const int sh_row = row0 + ((slot & 3) << 1) + hw;
    uint4 sh_w = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sh_c = 0;
    if (sh_warp) {
        sh_w = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(shared_down_u8 + (size_t)sh_row * 256) + hl);
        sh_c = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(shared_down_sc + (size_t)sh_row * 32) + hl);
    }
    // Shared gate weights (constant): 8 BF16 per thread.
    uint4 gw = make_uint4(0u, 0u, 0u, 0u);
    if (has_gate) {
        gw = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(shared_gate_w) + tid);
    }

    pdl_wait_primary();

    const int e = topk_ids[slot];
    const float rw = topk_weights[slot] * down_ts[e];
    const uint8_t* w_base = down_u8 + ((size_t)e * 2048 + row0 + hw) * 256;
    const uint8_t* s_base = down_sc + ((size_t)e * 2048 + row0 + hw) * 32;
    const uint4 r0 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base) + hl);
    const uint4 r1 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 2 * 256) + hl);
    const uint4 r2 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 4 * 256) + hl);
    const uint4 r3 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 6 * 256) + hl);
    const uint16_t c0 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base) + hl);
    const uint16_t c1 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 2 * 32) + hl);
    const uint16_t c2 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 4 * 32) + hl);
    const uint16_t c3 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 6 * 32) + hl);

    {
        const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid_in_bf);
        s_mid[mid_swz_v13_sm120(tid)] = mid_u4[tid];
        s_mid[mid_swz_v13_sm120(tid + 256)] = mid_u4[tid + 256];
        if (tid < 128) {
            reinterpret_cast<float4*>(s_sh_mid)[tid] = reinterpret_cast<const float4*>(shared_mid)[tid];
        }
    }
    if (has_gate) {
        const float4* xr = reinterpret_cast<const float4*>(x_in + (size_t)tok * 2048) + (tid << 1);
        const float4 x0 = xr[0];
        const float4 x1 = xr[1];
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gw);
        const float2 g01 = __bfloat1622float2(g2[0]);
        const float2 g23 = __bfloat1622float2(g2[1]);
        const float2 g45 = __bfloat1622float2(g2[2]);
        const float2 g67 = __bfloat1622float2(g2[3]);
        float d = g01.x * x0.x;
        d = fmaf(g01.y, x0.y, d);
        d = fmaf(g23.x, x0.z, d);
        d = fmaf(g23.y, x0.w, d);
        d = fmaf(g45.x, x1.x, d);
        d = fmaf(g45.y, x1.y, d);
        d = fmaf(g67.x, x1.z, d);
        d = fmaf(g67.y, x1.w, d);
        d = warp_reduce_sum(d);
        if (lane == 0) s_gate_red[slot] = d;
    }
    __syncthreads();
    pdl_launch_dependents();

    const int mc = (slot << 6) + (hl << 2);
    const uint4 m0r = s_mid[mid_swz_v13_sm120(mc)];
    const uint4 m1r = s_mid[mid_swz_v13_sm120(mc + 1)];
    const uint4 m2r = s_mid[mid_swz_v13_sm120(mc + 2)];
    const uint4 m3r = s_mid[mid_swz_v13_sm120(mc + 3)];
    const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&m0r);
    const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&m1r);
    const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&m2r);
    const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&m3r);

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const uint4 raw = (it == 0) ? r0 : ((it == 1) ? r1 : ((it == 2) ? r2 : r3));
        const uint16_t scp = (it == 0) ? c0 : ((it == 1) ? c1 : ((it == 2) ? c2 : c3));
        const uint8_t* by = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(scp);

        __nv_bfloat162 a0 = __hmul2(s_fp4_bf16_lut[by[0]], m0[0]);
        a0 = __hfma2(s_fp4_bf16_lut[by[1]], m0[1], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[2]], m0[2], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[3]], m0[3], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[4]], m1[0], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[5]], m1[1], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[6]], m1[2], a0);
        a0 = __hfma2(s_fp4_bf16_lut[by[7]], m1[3], a0);
        const float2 f0 = __bfloat1622float2(a0);

        __nv_bfloat162 a1 = __hmul2(s_fp4_bf16_lut[by[8]], m2[0]);
        a1 = __hfma2(s_fp4_bf16_lut[by[9]], m2[1], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[10]], m2[2], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[11]], m2[3], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[12]], m3[0], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[13]], m3[1], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[14]], m3[2], a1);
        a1 = __hfma2(s_fp4_bf16_lut[by[15]], m3[3], a1);
        const float2 f1 = __bfloat1622float2(a1);

        float v = (f0.x + f0.y) * sc.x;
        v = fmaf(f1.x + f1.y, sc.y, v);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (hl == 0) {
            s_part[slot][(it << 1) + hw] = v * rw;
        }
    }

    if (sh_warp) {
        // F32 shared-expert dot: lane hl owns groups 2hl (bytes 0..7) and 2hl + 1 (bytes 8..15).
        const uint8_t* by = reinterpret_cast<const uint8_t*>(&sh_w);
        const float* m = s_sh_mid + (hl << 5);
        float d0 = 0.0f;
        float d1 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 wa = __half22float2(decode_fp4x2_to_h2_sm120(by[p]));
            const float2 wb = __half22float2(decode_fp4x2_to_h2_sm120(by[p + 8]));
            d0 = fmaf(wa.y, m[(p << 1) + 1], fmaf(wa.x, m[p << 1], d0));
            d1 = fmaf(wb.y, m[16 + (p << 1) + 1], fmaf(wb.x, m[16 + (p << 1)], d1));
        }
        const float2 sc = fp8x2_to_f2(sh_c);
        float v = fmaf(d1, sc.y, d0 * sc.x);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (hl == 0) {
            s_sh[sh_row - row0] = v * shared_down_ts;
        }
    }
    __syncthreads();

    if (tid < 8) {
        float s_sg = 1.0f;
        if (has_gate) {
            float dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                dot += s_gate_red[w];
            }
            s_sg = sigmoid_f(dot);
        }
        float total = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            total += s_part[s][tid];
        }
        out[row0 + tid] = fmaf(s_sg, s_sh[tid], total);
    }
}

// V14.1-3: multi-slot Layer-1 PLE Engram for a continuous batch of C rows in ONE launch. Row r of
// the [C, 4, 2048] / [C, 2048] buffers runs the exact single-token body of
// `fused_ple_engram_layer1_exact_4x2048` on its own slot conv state `conv_state_ptrs[r]` ([8192, 9]
// f32). The pointer table lives in device memory, so slot rotations only rewrite the table and the
// launch parameters stay fixed (CUDA Graph stable).
// Grid: (4, C, 1) (block per stream s and row), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_ple_engram_layer1_multi_slot_v14_sm120(
    float* __restrict__ hc_streams,         // [C, 4, 2048] f32 (in-place)
    const float* __restrict__ k_proj,       // [C, 4, 2048] f32
    const float* __restrict__ v_proj,       // [C, 2048] f32
    const __nv_bfloat16* __restrict__ norm_query, // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_key,   // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_conv,  // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4] bf16 (causal depthwise k=4, dilation=3)
    const uint64_t* __restrict__ conv_state_ptrs, // [C] device pointers to per-slot conv_state buffers
    float eps,
    int C
) {
    const int row = blockIdx.y;
    if (row >= C) return;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    const float inv_sqrt_2048 = rsqrtf(2048.0f);

    pdl_wait_primary();

    float* hc = hc_streams + (size_t)row * 8192 + s_base;
    const float* kp = k_proj + (size_t)row * 8192 + s_base;
    const float* vp = v_proj + (size_t)row * 2048;
    float* conv_state = reinterpret_cast<float*>(conv_state_ptrs[row]);

    // 1-2. GemmaRMSNorm denominators for q and k in one pair of reductions.
    float q[8], k[8];
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float qv = hc[col];
        const float kv = kp[col];
        q[j] = qv;
        k[j] = kv;
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }

    const float q_ws = warp_reduce_sum(q_sq);
    const float k_ws = warp_reduce_sum(k_sq);
    if (lane == 0) {
        s_red[0][warp_id] = q_ws;
        s_red[1][warp_id] = k_ws;
    }
    __syncthreads();
    if (tid < 32) {
        const float tq = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        const float tk = warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
        if (tid == 0) {
            s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
            s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
        }
    }
    __syncthreads();
    const float inv_q = s_scalar[0];
    const float inv_k = s_scalar[1];

    // 3-4. Dot(q_norm, k_norm) / sqrt(2048) -> signed-sqrt gate -> sigmoid.
    float local_dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ch = s_base + tid + j * 256;
        const float qn = q[j] * inv_q * (1.0f + __bfloat162float(norm_query[ch]));
        const float kn = k[j] * inv_k * (1.0f + __bfloat162float(norm_key[ch]));
        local_dot = fmaf(qn, kn, local_dot);
    }

    const float dot_ws = warp_reduce_sum(local_dot);
    if (lane == 0) s_red[0][warp_id] = dot_ws;
    __syncthreads();
    if (tid < 32) {
        const float td = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        if (tid == 0) {
            const float g = td * inv_sqrt_2048;
            const float g_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            s_scalar[0] = sigmoid_f(sqrtf(fmaxf(fabsf(g), 1e-6f)) * g_sign);
        }
    }
    __syncthreads();
    const float gate = s_scalar[0];

    // 5-6. gated_v = gate * v and its GemmaRMSNorm denominator (BEFORE conv1d).
    float gv_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float gv = gate * vp[col];
        k[j] = gv; // reuse k[] registers for gated_v
        gv_sq = fmaf(gv, gv, gv_sq);
    }

    const float gv_ws = warp_reduce_sum(gv_sq);
    if (lane == 0) s_red[0][warp_id] = gv_ws;
    __syncthreads();
    if (tid < 32) {
        const float tgv = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        if (tid == 0) s_scalar[0] = rsqrtf(tgv / 2048.0f + eps);
    }
    __syncthreads();
    const float inv_gv = s_scalar[0];

    // 7-8. norm_conv, causal depthwise conv1d (k=4, dilation=3) on the rolling 9-entry state,
    //      and hc = q + gated_v + silu(conv_raw).
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const int ch = s_base + col;
        const float gv_val = k[j];
        const float gv_norm = gv_val * inv_gv * (1.0f + __bfloat162float(norm_conv[ch]));

        const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
        const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
        const float2 w01 = __bfloat1622float2(cw2[0]);
        const float2 w23 = __bfloat1622float2(cw2[1]);

        float* st_ptr = conv_state + (size_t)ch * 9;
        const float s0 = st_ptr[0];
        const float s1 = st_ptr[1];
        const float s2 = st_ptr[2];
        const float s3 = st_ptr[3];
        const float s4 = st_ptr[4];
        const float s5 = st_ptr[5];
        const float s6 = st_ptr[6];
        const float s7 = st_ptr[7];
        const float s8 = st_ptr[8];

        const float conv_raw = fmaf(s0, w01.x, fmaf(s3, w01.y, fmaf(s6, w23.x, gv_norm * w23.y)));

        st_ptr[0] = s1;
        st_ptr[1] = s2;
        st_ptr[2] = s3;
        st_ptr[3] = s4;
        st_ptr[4] = s5;
        st_ptr[5] = s6;
        st_ptr[6] = s7;
        st_ptr[7] = s8;
        st_ptr[8] = gv_norm;

        hc[col] = q[j] + gv_val + silu_f(conv_raw);
    }

    pdl_launch_dependents();
}

// ============================================================================
// V15 (Wave 5A): DFlash2 DRAFT GPU KERNELS (BF16, 2048-TOKEN SLIDING-WINDOW KV RING)
//                + B = 8 EXPERT-MAJOR MoE (8 ROWS / BLOCK, CHUNK-OF-4 TOKEN REUSE)
// ============================================================================
// Fixed DFlash2 geometry: hidden 2048, 16 Q / 2 KV heads, head_dim 128 (full NeoX RoPE),
// QKV row stride 2560 (`Q 0..2048 | K 2048..2304 | V 2304..2560`), ring slot `pos & 2047`.
// CPU references: `fused_ops::dflash2_*_ref` and `fused_ops::moe_expert_major_v15_parity_ref`.

// Exact BF16x2 (packed in one 32-bit register) -> two FP32 (low half first) via bit shifts, so
// packed vector loads never need an addressable (local-memory) copy.
__device__ __forceinline__ float2 bf16x2_bits_to_f2_v15_sm120(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

// 1. Captures one target-layer FP32 hidden state as BF16 tap `tap_idx` of `[B, 5, H]`.
// Grid: ((H + 255) / 256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_capture_tap_v15_sm120(
    const float* __restrict__ x_in,
    __nv_bfloat16* __restrict__ taps_out,
    int B,
    int tap_idx,
    int H
) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    pdl_wait_primary();
    if (b < B && d < H) {
        taps_out[((size_t)b * 5 + tap_idx) * H + d] = __float2bfloat16(x_in[(size_t)b * H + d]);
    }
    pdl_launch_dependents();
}

// 2. Draft block embedding: row 0 = anchor token, rows 1.. = mask token.
// Grid: ((hidden_size + 255) / 256, block_size, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_embed_block_bf16_v15_sm120(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ d_anchor_token,
    int mask_token_id,
    __nv_bfloat16* __restrict__ out,
    int block_size,
    int hidden_size
) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    pdl_wait_primary();
    if (b < block_size && d < hidden_size) {
        const int tok = (b == 0) ? d_anchor_token[0] : mask_token_id;
        out[(size_t)b * hidden_size + d] = embed_table[(size_t)tok * hidden_size + d];
    }
    pdl_launch_dependents();
}

// 3. BF16 GEMV for B = 1..8 tokens: 8 warps = 8 rows per block; each lane streams W[row, k..k+7]
//    ONCE per K step (one 128-bit evict-first load) and applies it to every token with FP32
//    accumulators, so W traffic is independent of B. The 256-wide X tile of all B tokens is staged
//    once per K step in SMEM (warp b loads token b) and shared by the 8 rows, so X is read from
//    global once per block instead of once per warp and the token loop needs no 64-bit pointers.
//    Requires K % 8 == 0 (K % 32 == 0 in the ABI); Y[b, row] = sum (+ Y[b, row] when add_residual).
// Grid: ((N + 7) / 8, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_gemv_bf16_b8_v15_sm120(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int N,
    int K,
    int B,
    int add_residual
) {
    __shared__ __align__(16) uint4 s_x[8][32];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    const bool valid = row < N;

    pdl_wait_primary();
    if (B < 1 || B > 8) return;

    float acc[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

    const __nv_bfloat16* w_row = W + (size_t)(valid ? row : 0) * K;
    const uint4* x_tok = reinterpret_cast<const uint4*>(X + (size_t)warp_id * K);
    for (int k0 = 0; k0 < K; k0 += 256) {
        const int k = k0 + lane * 8;
        const bool in_k = k < K;
        s_x[warp_id][lane] = (warp_id < B && in_k) ? __ldg(x_tok + (k >> 3)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 wv = (valid && in_k) ? ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_row + k))
                                         : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) {
                const uint4 xv = s_x[b][lane];
                const float2 w01 = bf16x2_bits_to_f2_v15_sm120(wv.x);
                const float2 w23 = bf16x2_bits_to_f2_v15_sm120(wv.y);
                const float2 w45 = bf16x2_bits_to_f2_v15_sm120(wv.z);
                const float2 w67 = bf16x2_bits_to_f2_v15_sm120(wv.w);
                const float2 x01 = bf16x2_bits_to_f2_v15_sm120(xv.x);
                const float2 x23 = bf16x2_bits_to_f2_v15_sm120(xv.y);
                const float2 x45 = bf16x2_bits_to_f2_v15_sm120(xv.z);
                const float2 x67 = bf16x2_bits_to_f2_v15_sm120(xv.w);
                float a = acc[b];
                a = fmaf(w01.x, x01.x, a);
                a = fmaf(w01.y, x01.y, a);
                a = fmaf(w23.x, x23.x, a);
                a = fmaf(w23.y, x23.y, a);
                a = fmaf(w45.x, x45.x, a);
                a = fmaf(w45.y, x45.y, a);
                a = fmaf(w67.x, x67.x, a);
                a = fmaf(w67.y, x67.y, a);
                acc[b] = a;
            }
        }
        __syncthreads();
    }

    if (valid) {
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) {
                const float sum = warp_reduce_sum(acc[b]);
                if (lane == 0) {
                    const size_t o = (size_t)b * N + row;
                    Y[o] = add_residual ? __float2bfloat16(__bfloat162float(Y[o]) + sum) : __float2bfloat16(sum);
                }
            }
        }
    }
    pdl_launch_dependents();
}

// 4. Qwen3 RMSNorm (`weight[h]` directly) with optional residual add, H <= 2048. Every thread
//    holds its 8 values in registers, so `x`, `residual`, `out` and `residual_out` may alias.
// Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_rmsnorm_bf16_v15_sm120(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ residual_out,
    int B,
    int H,
    float eps
) {
    __shared__ float s_red[8];
    const int b = blockIdx.x;

    pdl_wait_primary();
    if (b >= B || H < 1 || H > 2048) return;

    const size_t base = (size_t)b * H;
    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = threadIdx.x + i * 256;
        float t = 0.0f;
        if (h < H) {
            t = __bfloat162float(x[base + h]);
            if (residual != nullptr) t += __bfloat162float(residual[base + h]);
        }
        v[i] = t;
        ss = fmaf(t, t, ss);
    }
    if (residual_out != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = threadIdx.x + i * 256;
            if (h < H) residual_out[base + h] = __float2bfloat16(v[i]);
        }
    }

    ss = warp_reduce_sum_all_sm120(ss);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total += s_red[w];
    const float inv = rsqrtf(total / (float)H + eps);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = threadIdx.x + i * 256;
        if (h < H) out[base + h] = __float2bfloat16(v[i] * inv * __bfloat162float(weight[h]));
    }
    pdl_launch_dependents();
}

// 5. `DFlashGroupedConv` (hidden 2048, 2 taps, 128 groups of 16): per-token effective kernel
//    `base_kernel[side][t][h] + coeffs_all[b][side][t][h >> 4]`, causal tap 1 masked at block starts.
// Grid: (8, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_grouped_conv_v15_sm120(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ coeffs_all,
    const __nv_bfloat16* __restrict__ base_kernel,
    __nv_bfloat16* __restrict__ out,
    int B,
    int side,
    int block_size
) {
    const int b = blockIdx.y;
    const int h = blockIdx.x * 256 + threadIdx.x;

    pdl_wait_primary();
    if (b < B && h < 2048 && block_size > 0) {
        const int g = h >> 4;
        const float delta0 = __bfloat162float(coeffs_all[((b * 2 + side) * 2 + 0) * 128 + g]);
        const float b0 = __bfloat162float(base_kernel[(side * 2 + 0) * 2048 + h]);
        float val = (b0 + delta0) * __bfloat162float(x[(size_t)b * 2048 + h]);
        if (b % block_size >= 1) {
            const float delta1 = __bfloat162float(coeffs_all[((b * 2 + side) * 2 + 1) * 128 + g]);
            const float b1 = __bfloat162float(base_kernel[(side * 2 + 1) * 2048 + h]);
            val = fmaf(b1 + delta1, __bfloat162float(x[(size_t)(b - 1) * 2048 + h]), val);
        }
        out[(size_t)b * 2048 + h] = __float2bfloat16(val);
    }
    pdl_launch_dependents();
}

// 6. SwiGLU over `[B, 2 * inter]` (`gate | up`) -> `[B, inter]`.
// Grid: ((inter + 255) / 256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_swiglu_bf16_v15_sm120(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int B,
    int inter
) {
    const int b = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    pdl_wait_primary();
    if (b < B && i < inter) {
        const __nv_bfloat16* row = gate_up + (size_t)b * 2 * inter;
        const float g = __bfloat162float(row[i]);
        const float u = __bfloat162float(row[inter + i]);
        out[(size_t)b * inter + i] = __float2bfloat16(silu_f(g) * u);
    }
    pdl_launch_dependents();
}

// 7. Q/K head RMSNorm + exact NeoX full RoPE (pairs (d, d + 64), inv_freq = theta^(-2 p / 128)).
//    write_ctx == 0: in place on the `[B, 2560]` block QKV (Q heads, then K heads; V untouched).
//    write_ctx == 1: `[B, 512]` (`K | V`) -> BF16 rings at slot `(start + b) & 2047`.
//    The rotation angle is formed and range-reduced in FP64 so long positions keep full accuracy.
// Grid: (write_ctx ? num_kv_heads : num_q_heads + num_kv_heads, B, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void dflash2_qk_norm_rope_kv_write_v15_sm120(
    __nv_bfloat16* __restrict__ qkv_or_kv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    const int32_t* __restrict__ d_start_pos,
    int B,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float eps,
    float rope_theta,
    int write_ctx
) {
    __shared__ float s_y[128];
    __shared__ float s_red[4];
    const int h_idx = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;

    pdl_wait_primary();
    if (b >= B || head_dim != 128) return;
    if (write_ctx ? (h_idx >= num_kv_heads) : (h_idx >= num_q_heads + num_kv_heads)) return;

    const int pos = d_start_pos[0] + b;
    const size_t row = (size_t)b * (write_ctx ? 2 * num_kv_heads * 128 : (num_q_heads + 2 * num_kv_heads) * 128);
    __nv_bfloat16* head = qkv_or_kv + row + (size_t)h_idx * 128;
    const __nv_bfloat16* w = (!write_ctx && h_idx < num_q_heads) ? q_norm_w : k_norm_w;

    const float xv = __bfloat162float(head[d]);
    const float ss = warp_reduce_sum_all_sm120(xv * xv);
    if ((d & 31) == 0) s_red[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    const float y = xv * inv * __bfloat162float(w[d]);
    s_y[d] = y;
    __syncthreads();
    const float partner = s_y[d ^ 64];

    const int pair = d & 63;
    const double inv_freq = exp(-(2.0 * (double)pair / 128.0) * log((double)rope_theta));
    const double ang = (double)pos * inv_freq;
    const double two_pi = 6.283185307179586476925286766559;
    const float red = (float)(ang - rint(ang * (1.0 / two_pi)) * two_pi);
    float s;
    float c;
    __sincosf(red, &s, &c);
    const float rot = (d < 64) ? (y * c - partner * s) : fmaf(y, c, partner * s);

    if (write_ctx) {
        const int slot = pos & 2047;
        const size_t dst = ((size_t)slot * num_kv_heads + h_idx) * 128 + d;
        k_ring[dst] = __float2bfloat16(rot);
        v_ring[dst] = head[(size_t)num_kv_heads * 128 + d];
    } else {
        head[d] = __float2bfloat16(rot);
    }
    pdl_launch_dependents();
}

// 8. Sliding-window (2048) draft attention, split-KV over the BF16 ring context. Each of the 4
//    warps walks every 4th key (lane = 4 dims, warp-shuffle QK dot, FP32 online softmax, zero
//    block barriers in the key loop); warps merge through SMEM at the end. Split 0 also attends
//    the in-flight block keys (`kb <= qb` when causal). Writes FP32 partials (unnormalized acc,
//    m, l) when `partial_out` is set and the normalized BF16 `out` directly when num_splits == 1.
// Grid: (16, num_splits, B), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void dflash2_attn_sliding_bf16_v15_sm120(
    const __nv_bfloat16* __restrict__ qkv_blk,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    const int32_t* __restrict__ d_prefix_len,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int num_splits,
    int is_causal
) {
    __shared__ __align__(16) float s_acc[4][128];
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    const int qh = blockIdx.x;
    const int split = blockIdx.y;
    const int qb = blockIdx.z;
    const int B = gridDim.z;
    const int kvh = qh >> 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = rsqrtf(128.0f);

    pdl_wait_primary();
    const int prefix = d_prefix_len[0];
    const int pos_q = prefix + qb;
    const int ctx_start = max(0, pos_q - 2047);
    const int ctx_count = max(0, prefix - ctx_start);
    const int per = (ctx_count + num_splits - 1) / num_splits;
    const int k_beg = min(prefix, ctx_start + split * per);
    const int k_end = min(prefix, k_beg + per);
    const int n_ctx = max(0, k_end - k_beg);
    const int n_keys = n_ctx + ((split == 0) ? (is_causal ? qb + 1 : B) : 0);

    const uint2 qr = *reinterpret_cast<const uint2*>(qkv_blk + (size_t)qb * 2560 + qh * 128 + lane * 4);
    const float2 q01 = bf16x2_bits_to_f2_v15_sm120(qr.x);
    const float2 q23 = bf16x2_bits_to_f2_v15_sm120(qr.y);
    const float q0 = q01.x * scale;
    const float q1 = q01.y * scale;
    const float q2 = q23.x * scale;
    const float q3 = q23.y * scale;

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    for (int j = warp; j < n_keys; j += 4) {
        const __nv_bfloat16* kp;
        const __nv_bfloat16* vp;
        if (j < n_ctx) {
            const size_t off = ((size_t)((k_beg + j) & 2047) * 2 + kvh) * 128 + lane * 4;
            kp = k_ring + off;
            vp = v_ring + off;
        } else {
            const size_t off = (size_t)(j - n_ctx) * 2560 + kvh * 128 + lane * 4;
            kp = qkv_blk + off + 2048;
            vp = qkv_blk + off + 2304;
        }
        const uint2 kr = *reinterpret_cast<const uint2*>(kp);
        const uint2 vr = *reinterpret_cast<const uint2*>(vp);
        const float2 k01 = bf16x2_bits_to_f2_v15_sm120(kr.x);
        const float2 k23 = bf16x2_bits_to_f2_v15_sm120(kr.y);
        float dot = q0 * k01.x;
        dot = fmaf(q1, k01.y, dot);
        dot = fmaf(q2, k23.x, dot);
        dot = fmaf(q3, k23.y, dot);
        const float s = warp_reduce_sum_all_sm120(dot);
        const float m_new = fmaxf(m, s);
        const float corr = __expf(m - m_new);
        const float p = __expf(s - m_new);
        const float2 v01 = bf16x2_bits_to_f2_v15_sm120(vr.x);
        const float2 v23 = bf16x2_bits_to_f2_v15_sm120(vr.y);
        l = fmaf(l, corr, p);
        a0 = fmaf(a0, corr, p * v01.x);
        a1 = fmaf(a1, corr, p * v01.y);
        a2 = fmaf(a2, corr, p * v23.x);
        a3 = fmaf(a3, corr, p * v23.y);
        m = m_new;
    }
    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    *reinterpret_cast<float4*>(&s_acc[warp][lane * 4]) = make_float4(a0, a1, a2, a3);
    __syncthreads();

    const int d = threadIdx.x;
    const float mm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float L = 0.0f;
    float A = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float e = __expf(s_m[w] - mm);
        L = fmaf(s_l[w], e, L);
        A = fmaf(s_acc[w][d], e, A);
    }
    const int idx = (qb * 16 + qh) * num_splits + split;
    if (partial_out != nullptr) {
        partial_out[(size_t)idx * 128 + d] = A;
        if (d == 0) {
            partial_m[idx] = mm;
            partial_l[idx] = L;
        }
    }
    if (num_splits == 1 && out != nullptr) {
        out[(size_t)(qb * 16 + qh) * 128 + d] = __float2bfloat16(L > 0.0f ? A / L : 0.0f);
    }
    pdl_launch_dependents();
}

// 9. Log-sum-exp merge of `num_splits` FP32 attention partials -> BF16 `[B, 16, 128]`.
// Grid: (16, B, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void dflash2_attn_splitkv_reduce_v15_sm120(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out,
    int num_splits,
    int B
) {
    const int qh = blockIdx.x;
    const int qb = blockIdx.y;
    const int d = threadIdx.x;
    pdl_wait_primary();
    if (qb < B) {
        const int base = (qb * 16 + qh) * num_splits;
        float mm = -1e30f;
        for (int s = 0; s < num_splits; ++s) mm = fmaxf(mm, partial_m[base + s]);
        float L = 0.0f;
        float A = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float e = __expf(partial_m[base + s] - mm);
            L = fmaf(partial_l[base + s], e, L);
            A = fmaf(partial_out[(size_t)(base + s) * 128 + d], e, A);
        }
        out[(size_t)(qb * 16 + qh) * 128 + d] = __float2bfloat16(L > 0.0f ? A / L : 0.0f);
    }
    pdl_launch_dependents();
}

// 10. BF16 -> FP32 widening copy.
// Grid: ((total + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_bf16_to_f32_v15_sm120(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int total
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    pdl_wait_primary();
    if (i < total) dst[i] = __bfloat162float(src[i]);
    pdl_launch_dependents();
}

// 11. Exact `CandidateSelector` sequential walk (== full lattice + sample_path, scoring only the
//     chosen predecessor row). Per step: `a = pred[prev] * proj[step]` staged in SMEM, one warp per
//     candidate computes `<a, succ[cand]>` with 128-bit codebook loads, thread 0 picks argmax
//     (greedy) or samples softmax(score * inv_temp) with Philox(rng[0], rng[1]; rng[2], step).
//     Requires top_k in 1..32 and state_rank a multiple of 8 in 8..1024.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_candidate_selector_walk_v15_sm120(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ proj_hidden,
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook,
    const int32_t* __restrict__ d_anchor_token,
    const float* __restrict__ d_sample_f32,
    const uint32_t* __restrict__ d_rng_u32,
    int32_t* __restrict__ out_draft_ids,
    int32_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_probs,
    int32_t* __restrict__ out_topk_lens,
    int num_steps,
    int top_k,
    int cand_stride,
    int state_rank
) {
    __shared__ __align__(16) float s_a[1024];
    __shared__ float s_scores[32];
    __shared__ float s_probs[32];
    __shared__ int s_chosen;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_primary();
    if (top_k < 1 || top_k > 32 || state_rank < 8 || state_rank > 1024 || (state_rank & 7) != 0) return;

    const float inv_temp = d_sample_f32[0];
    const bool greedy = (inv_temp <= 0.0f) || (d_rng_u32[3] == 1u);
    int prev_tok = d_anchor_token[0];

    for (int step = 0; step < num_steps; ++step) {
        const __nv_bfloat16* pred = pred_codebook + (size_t)prev_tok * state_rank;
        const __nv_bfloat16* proj = proj_hidden + (size_t)step * state_rank;
        for (int r = tid; r < state_rank; r += 256) {
            s_a[r] = __bfloat162float(pred[r]) * __bfloat162float(proj[r]);
        }
        __syncthreads();

        const int32_t* cand = cand_ids + (size_t)step * cand_stride;
        for (int c = warp; c < top_k; c += 8) {
            const __nv_bfloat16* succ = succ_codebook + (size_t)cand[c] * state_rank;
            float dot = 0.0f;
            for (int r = lane * 8; r < state_rank; r += 256) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(succ + r));
                const float4 x0 = *reinterpret_cast<const float4*>(&s_a[r]);
                const float4 x1 = *reinterpret_cast<const float4*>(&s_a[r + 4]);
                const float2 w01 = bf16x2_bits_to_f2_v15_sm120(wv.x);
                const float2 w23 = bf16x2_bits_to_f2_v15_sm120(wv.y);
                const float2 w45 = bf16x2_bits_to_f2_v15_sm120(wv.z);
                const float2 w67 = bf16x2_bits_to_f2_v15_sm120(wv.w);
                dot = fmaf(x0.x, w01.x, dot);
                dot = fmaf(x0.y, w01.y, dot);
                dot = fmaf(x0.z, w23.x, dot);
                dot = fmaf(x0.w, w23.y, dot);
                dot = fmaf(x1.x, w45.x, dot);
                dot = fmaf(x1.y, w45.y, dot);
                dot = fmaf(x1.z, w67.x, dot);
                dot = fmaf(x1.w, w67.y, dot);
            }
            dot = warp_reduce_sum_all_sm120(dot);
            // `unary_logits` carries T=1 top-32 softmax probabilities from `gpu_topk_softmax_filter_reduce`;
            // taking log(p) recovers `logit - logZ` (constant shift per row, invariant under argmax/softmax).
            if (lane == 0) s_scores[c] = __logf(fmaxf(unary_logits[(size_t)step * cand_stride + c], 1e-30f)) + dot;
        }
        __syncthreads();

        if (tid == 0) {
            int chosen = 0;
            if (greedy) {
                for (int c = 1; c < top_k; ++c) {
                    if (s_scores[c] > s_scores[chosen]) chosen = c;
                }
                for (int c = 0; c < top_k; ++c) s_probs[c] = (c == chosen) ? 1.0f : 0.0f;
            } else {
                float mx = -3.402823466e38f;
                for (int c = 0; c < top_k; ++c) mx = fmaxf(mx, s_scores[c] * inv_temp);
                float sum = 0.0f;
                for (int c = 0; c < top_k; ++c) {
                    const float p = __expf(s_scores[c] * inv_temp - mx);
                    s_probs[c] = p;
                    sum += p;
                }
                for (int c = 0; c < top_k; ++c) s_probs[c] = s_probs[c] / sum;
                const float u = philox_u01_sm120(d_rng_u32[0], d_rng_u32[1], d_rng_u32[2], (uint32_t)step);
                float cum = 0.0f;
                chosen = top_k - 1;
                for (int c = 0; c < top_k; ++c) {
                    cum += s_probs[c];
                    if (u < cum) {
                        chosen = c;
                        break;
                    }
                }
            }
            s_chosen = cand[chosen];
        }
        __syncthreads();

        const int tok = s_chosen;
        if (tid < top_k) {
            out_topk_ids[step * 32 + tid] = cand[tid];
            out_topk_probs[step * 32 + tid] = s_probs[tid];
        }
        if (tid == 0) {
            out_draft_ids[step] = tok;
            out_topk_lens[step] = top_k;
        }
        prev_tok = tok;
        __syncthreads();
    }
    pdl_launch_dependents();
}

// Volatile 128-bit shared-memory load: the weights staged in SMEM are loop-invariant, so a plain
// load would let the compiler hoist all 64 FP4 decodes of a row out of the chunk loop (128 live
// half2 registers -> spills). The volatile load keeps the decode inside each 4-token chunk.
__device__ __forceinline__ uint4 lds_u4_volatile_v15_sm120(const uint4* p) {
    uint4 v;
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(addr));
    return v;
}

// One 16-weight NVFP4 group pre-decoded to 8 half2 (decoded ONCE per chunk of tokens).
struct Fp4GroupH2V15 {
    __half2 w[8];
};

__device__ __forceinline__ Fp4GroupH2V15 decode_fp4_group_h2_v15_sm120(uint32_t w_lo, uint32_t w_hi) {
    Fp4GroupH2V15 g;
    g.w[0] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo));
    g.w[1] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 8));
    g.w[2] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 16));
    g.w[3] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 24));
    g.w[4] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi));
    g.w[5] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 8));
    g.w[6] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 16));
    g.w[7] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 24));
    return g;
}

// Same FP16x2 chain as `dot16_fp4_h2_regs_v13_sm120`, on a pre-decoded group.
__device__ __forceinline__ float dot16_pre_h2_v15_sm120(const Fp4GroupH2V15& g, const uint4& xr0, const uint4& xr1) {
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a = __hmul2(g.w[0], x0[0]);
    a = __hfma2(g.w[1], x0[1], a);
    a = __hfma2(g.w[2], x0[2], a);
    a = __hfma2(g.w[3], x0[3], a);
    a = __hfma2(g.w[4], x1[0], a);
    a = __hfma2(g.w[5], x1[1], a);
    a = __hfma2(g.w[6], x1[2], a);
    a = __hfma2(g.w[7], x1[3], a);
    const float2 f = __half22float2(a);
    return f.x + f.y;
}

// Applies one gate group and the matching up group (same K slice, each FP4-decoded ONCE) to the
// `n <= 4` chunk tokens. `xq` is the uint4 index (within a 2048-wide FP16 row) of the slice's first
// 8 activations; each token's X slice is loaded once for both dots. The token loop is not unrolled
// (accumulators update through predicated FMAs on compile-time indices), so only one token's
// activations are in flight and the kernel stays inside 64 registers with zero local memory.
__device__ __forceinline__ void moe_gate_up_group_chunk4_v15_sm120(
    uint32_t g_lo, uint32_t g_hi, float gs,
    uint32_t u_lo, uint32_t u_hi, float us,
    const __half* __restrict__ X_fp16,
    const int (&ent)[4], int n, int xq,
    float (&g_acc)[4], float (&u_acc)[4]
) {
    const Fp4GroupH2V15 gw = decode_fp4_group_h2_v15_sm120(g_lo, g_hi);
    const Fp4GroupH2V15 uw = decode_fp4_group_h2_v15_sm120(u_lo, u_hi);
    #pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const int e_t = (t == 0) ? ent[0] : (t == 1) ? ent[1] : (t == 2) ? ent[2] : ent[3];
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)(e_t >> 3) * 2048);
        const uint4 x0 = x_u4[xq];
        const uint4 x1 = x_u4[xq + 1];
        const float gd = dot16_pre_h2_v15_sm120(gw, x0, x1);
        const float ud = dot16_pre_h2_v15_sm120(uw, x0, x1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i == t) {
                g_acc[i] = fmaf(gd, gs, g_acc[i]);
                u_acc[i] = fmaf(ud, us, u_acc[i]);
            }
        }
    }
}

// 12a. V15 expert-major NVFP4 MoE gate+up+SwiGLU (same 12-arg ABI as V13): 8 warps = 8 rows per
//      block (grid x 64 instead of 128), and tokens routed to the expert are processed in chunks
//      of 4 so every weight group is FP4-decoded ONCE per chunk instead of once per token.
//      Per-token arithmetic (group order, FP16x2 chain, FP32 scale FMAs) matches V13 bit-for-bit.
// Grid: (64, min(8 * B, 128), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const __half* __restrict__ X_fp16,          // [B, 2048]
    __nv_bfloat16* __restrict__ mid_out_bf      // [B, 8, 512]
) {
    __shared__ __align__(16) uint4 s_w[4][256];
    const int g = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;

    pdl_wait_primary();
    if (g >= num_active[0] || row >= 512) return;

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
    const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);
    // Resident weights live in thread-private SMEM (each thread reads back only its own 4 uint4,
    // conflict-free LDS.128, no barrier) and the 4 FP8 scale pairs stay packed in 2 registers, so
    // the chunk loop fits the 64-register budget of 4 blocks/SM with zero local memory.
    s_w[0][threadIdx.x] = ld_cs_u4_sm120(g_ptr + lane);
    s_w[1][threadIdx.x] = ld_cs_u4_sm120(g_ptr + lane + 32);
    s_w[2][threadIdx.x] = ld_cs_u4_sm120(u_ptr + lane);
    s_w[3][threadIdx.x] = ld_cs_u4_sm120(u_ptr + lane + 32);
    const uint32_t gsp = (uint32_t)ld_cs_u16_sm120(gs_ptr + lane) | ((uint32_t)ld_cs_u16_sm120(gs_ptr + lane + 32) << 16);
    const uint32_t usp = (uint32_t)ld_cs_u16_sm120(us_ptr + lane) | ((uint32_t)ld_cs_u16_sm120(us_ptr + lane + 32) << 16);
    const float gts = gate_ts[e];
    const float uts = up_ts[e];
    pdl_launch_dependents();

    const int xq0 = lane << 2;
    const int xq1 = (lane + 32) << 2;
    for (int base = beg; base < end; base += 4) {
        const int n = min(4, end - base);
        int ent[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) ent[t] = group_entries[base + ((t < n) ? t : 0)];
        // fmaf(d, s, 0) == d * s, so starting from zero keeps the V13 per-token arithmetic.
        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // Group order matches V13: chunk `lane` (uint4 4 * lane ..), then chunk `lane + 32`.
        {
            const uint4 gw = lds_u4_volatile_v15_sm120(&s_w[0][threadIdx.x]);
            const uint4 uw = lds_u4_volatile_v15_sm120(&s_w[2][threadIdx.x]);
            const float2 gs = fp8x2_to_f2(static_cast<uint16_t>(gsp));
            const float2 us = fp8x2_to_f2(static_cast<uint16_t>(usp));
            moe_gate_up_group_chunk4_v15_sm120(gw.x, gw.y, gs.x, uw.x, uw.y, us.x, X_fp16, ent, n, xq0, g_acc, u_acc);
            moe_gate_up_group_chunk4_v15_sm120(gw.z, gw.w, gs.y, uw.z, uw.w, us.y, X_fp16, ent, n, xq0 + 2, g_acc, u_acc);
        }
        {
            const uint4 gw = lds_u4_volatile_v15_sm120(&s_w[1][threadIdx.x]);
            const uint4 uw = lds_u4_volatile_v15_sm120(&s_w[3][threadIdx.x]);
            const float2 gs = fp8x2_to_f2(static_cast<uint16_t>(gsp >> 16));
            const float2 us = fp8x2_to_f2(static_cast<uint16_t>(usp >> 16));
            moe_gate_up_group_chunk4_v15_sm120(gw.x, gw.y, gs.x, uw.x, uw.y, us.x, X_fp16, ent, n, xq1, g_acc, u_acc);
            moe_gate_up_group_chunk4_v15_sm120(gw.z, gw.w, gs.y, uw.z, uw.w, us.y, X_fp16, ent, n, xq1 + 2, g_acc, u_acc);
        }

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n) {
                const float g_sum = warp_reduce_sum(g_acc[t]) * gts;
                const float u_sum = warp_reduce_sum(u_acc[t]) * uts;
                if (lane == 0) {
                    mid_out_bf[(size_t)ent[t] * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
                }
            }
        }
    }
}

// 12b. V15 expert-major NVFP4 MoE down_proj (same 10-arg ABI as V13): 8 warps = 8 rows per block,
//      halving the CTA count (16,384 instead of 32,768 per layer at 64 active experts).
// Grid: (256, min(8 * B, 128), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_reduce_expert_major_v15_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const float* __restrict__ topk_weights,     // [B, 8]
    const __nv_bfloat16* __restrict__ mid_in_bf,// [B, 8, 512]
    float* __restrict__ slot_out                // [B, 8, 2048]
) {
    const int g = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;

    pdl_wait_primary();
    if (g >= num_active[0] || row >= 2048) return;

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    const size_t row_off = (size_t)e * 2048 + row;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(down_u8 + row_off * 256) + (lane << 1);
    const uint32_t wlo = ld_cs_u32_sm120(w32);
    const uint32_t whi = ld_cs_u32_sm120(w32 + 1);
    const float sc = fp8x2_to_f2(static_cast<uint16_t>(__ldg(down_sc + row_off * 32 + lane))).x;
    const float dts = down_ts[e];
    pdl_launch_dependents();

    const __nv_bfloat162 w0 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo));
    const __nv_bfloat162 w1 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo >> 8));
    const __nv_bfloat162 w2 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo >> 16));
    const __nv_bfloat162 w3 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo >> 24));
    const __nv_bfloat162 w4 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi));
    const __nv_bfloat162 w5 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi >> 8));
    const __nv_bfloat162 w6 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi >> 16));
    const __nv_bfloat162 w7 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi >> 24));

    for (int i = beg; i < end; ++i) {
        const int ent = group_entries[i];
        const uint4* mh = reinterpret_cast<const uint4*>(mid_in_bf + (size_t)ent * 512) + (lane << 1);
        const uint4 mr0 = mh[0];
        const uint4 mr1 = mh[1];
        const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
        const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
        __nv_bfloat162 a = __hmul2(w0, m0[0]);
        a = __hfma2(w1, m0[1], a);
        a = __hfma2(w2, m0[2], a);
        a = __hfma2(w3, m0[3], a);
        a = __hfma2(w4, m1[0], a);
        a = __hfma2(w5, m1[1], a);
        a = __hfma2(w6, m1[2], a);
        a = __hfma2(w7, m1[3], a);
        const float2 f = __bfloat1622float2(a);
        const float sum = warp_reduce_sum((f.x + f.y) * sc);
        if (lane == 0) {
            slot_out[(size_t)ent * 2048 + row] = sum * (topk_weights[ent] * dts);
        }
    }
}

// ============================================================================
// V16 (Wave 6A): DFlash2 FP8 GEMV, B = 8 shortlist NVFP4 lm_head Top-K, BF16-slot MoE.
// CPU references: `fused_ops::dflash2_gemv_fp8_b8_ref`, `fused_ops::shortlist_lmhead_topk_b8_ref`,
// `fused_ops::moe_bf16slot_reduce_ref`.
// ============================================================================

// 1. Per-row FP8 E4M3 GEMV for B = 1..8 tokens: 8 warps = 8 rows per block; each lane streams
//    16 FP8 weights W[row, k..k+16] in ONE 128-bit evict-first load per 512-wide K tile (half the
//    bytes of the V15 BF16 GEMV) and applies them to every token with FP32 accumulators. The
//    512-wide X tile of all B tokens is staged once per K tile in SMEM (warp b loads token b).
//    Lane l reads X chunks 2l and 2l+1 (32-byte lane stride), so chunk c is stored at
//    `c ^ ((c >> 3) & 1)`: each 8-lane LDS.128 phase then hits 8 distinct 16-byte bank groups.
//    Requires K % 32 == 0; Y[b, row] = row_scale[row] * dot (+ Y[b, row] when add_residual).
// Grid: ((N + 7) / 8, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_gemv_fp8_b8_v16_sm120(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ row_scale,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int N,
    int K,
    int B,
    int add_residual
) {
    __shared__ __align__(16) uint4 s_x[8][64];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    const bool valid = row < N;

    pdl_wait_primary();
    if (B < 1 || B > 8) return;

    float acc[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

    const uint8_t* w_row = W_fp8 + (size_t)(valid ? row : 0) * K;
    const uint4* x_tok = reinterpret_cast<const uint4*>(X + (size_t)warp_id * K);
    const int st0 = lane ^ ((lane >> 3) & 1);
    const int st1 = st0 + 32;
    const int ld0 = (2 * lane) ^ ((lane >> 2) & 1);
    const int ld1 = (2 * lane + 1) ^ ((lane >> 2) & 1);
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int xc = k0 >> 3;
        const bool tok = warp_id < B;
        s_x[warp_id][st0] = (tok && (k0 + lane * 8) < K) ? __ldg(x_tok + xc + lane) : make_uint4(0u, 0u, 0u, 0u);
        s_x[warp_id][st1] = (tok && (k0 + 256 + lane * 8) < K) ? __ldg(x_tok + xc + 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
        const int k = k0 + lane * 16;
        const uint4 wv = (valid && k < K) ? ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_row + k))
                                          : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        float w[16];
        {
            const uint32_t wq[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 lo = fp8x2_to_f2(static_cast<uint16_t>(wq[q]));
                const float2 hi = fp8x2_to_f2(static_cast<uint16_t>(wq[q] >> 16));
                w[4 * q] = lo.x;
                w[4 * q + 1] = lo.y;
                w[4 * q + 2] = hi.x;
                w[4 * q + 3] = hi.y;
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) {
                const uint4 xa = s_x[b][ld0];
                const uint4 xb = s_x[b][ld1];
                const uint32_t xq[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float a = acc[b];
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 xf = bf16x2_bits_to_f2_v15_sm120(xq[q]);
                    a = fmaf(w[2 * q], xf.x, a);
                    a = fmaf(w[2 * q + 1], xf.y, a);
                }
                acc[b] = a;
            }
        }
        __syncthreads();
    }

    if (valid) {
        const float scale = row_scale[row];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) {
                const float val = warp_reduce_sum(acc[b]) * scale;
                if (lane == 0) {
                    const size_t o = (size_t)b * N + row;
                    Y[o] = add_residual ? __float2bfloat16(__bfloat162float(Y[o]) + val) : __float2bfloat16(val);
                }
            }
        }
    }
    pdl_launch_dependents();
}

// One 32-weight NVFP4 chunk `c` (16 packed bytes + 2 FP8 group scales) against the SMEM-staged
// FP16 X of tokens 0..B-1, using the `gemv_nvfp4_lmhead_topk_batched_sm120` FP16x2 chain.
__device__ __forceinline__ void lmhead_chunk32_b8_v16_sm120(
    const uint4& raw, float2 sc, int c, const uint4 (*__restrict__ s_x)[256], int B,
    float& acc0, float& acc1, float& acc2, float& acc3,
    float& acc4, float& acc5, float& acc6, float& acc7
) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int s_lo = smem_x_swiz_u4_sm120(c, 2 * h);
        const int s_hi = smem_x_swiz_u4_sm120(c, 2 * h + 1);
        const float s = (h == 0) ? sc.x : sc.y;
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 0]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 1]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 2]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 3]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 4]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 5]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 6]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 7]);
        acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[0], s_lo, s_hi, s, acc0);
        if (B > 1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[1], s_lo, s_hi, s, acc1);
        if (B > 2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[2], s_lo, s_hi, s, acc2);
        if (B > 3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[3], s_lo, s_hi, s, acc3);
        if (B > 4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[4], s_lo, s_hi, s, acc4);
        if (B > 5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[5], s_lo, s_hi, s, acc5);
        if (B > 6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[6], s_lo, s_hi, s, acc6);
        if (B > 7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[7], s_lo, s_hi, s, acc7);
    }
}

// 2. Batched B = 1..=8 L2-resident shortlist NVFP4 `lm_head` + Stage-1 Top-K (`top_k <= 32`,
//    K <= 2048, K % 32 == 0). Same SMEM-staged X_fp16 [8][256], per-warp sorted Top-K and
//    `partial_vals/ids[b, blockIdx.x, 0..top_k]` layout as `gemv_nvfp4_lmhead_topk_batched_sm120`
//    (so `gpu_topk_softmax_filter_reduce` consumes it unchanged), but warps walk the shortlist
//    (`idx = blockIdx.x * 8 + warp_id; idx < shortlist_len; idx += gridDim.x * 8`) and emit the
//    GLOBAL vocab id `shortlist_ids[idx]`. Weight rows are reused every decode step, so they are
//    read with `L2::evict_last` like `gemv_nvfp4_lmhead_shortlist_topk_b1_sm120`.
// Grid: (num_partials, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 3) void gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,          // [B, K]
    const int32_t* __restrict__ shortlist_ids,  // [shortlist_len] global vocab ids
    int shortlist_len,
    int K,                                      // <= 2048, % 32 == 0
    int B,                                      // 1..=8
    int top_k,                                  // 1..=32
    float* __restrict__ partial_vals,           // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids           // [B, gridDim.x, top_k]
) {
    if (B <= 0 || B > 8 || shortlist_len <= 0 || top_k <= 0 || K > 2048) return;

    const int tid = threadIdx.x;
    const int num_warps = blockDim.x >> 5;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ union {
        __align__(16) uint4 s_x[8][256];   // 32 KiB SMEM: 8 tokens x 2048 FP16
        struct {
            float s_sorted_v[8][32];
            int32_t s_sorted_i[8][32];
        } m;
    } smem;
    __shared__ float s_cur_min[8][8];

    pdl_wait_primary();
    pdl_launch_dependents();

    if (lane < 8) {
        s_cur_min[warp_id][lane] = neg_inf;
    }
    __syncwarp();

    {
        const int tile_u4 = K >> 3;
        for (int bi = 0; bi < B; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
            for (int u = tid; u < tile_u4; u += blockDim.x) {
                smem.s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
            }
        }
        __syncthreads();
    }

    float tk_v0 = neg_inf, tk_v1 = neg_inf, tk_v2 = neg_inf, tk_v3 = neg_inf;
    float tk_v4 = neg_inf, tk_v5 = neg_inf, tk_v6 = neg_inf, tk_v7 = neg_inf;
    int32_t tk_i0 = 0x7fffffff, tk_i1 = 0x7fffffff, tk_i2 = 0x7fffffff, tk_i3 = 0x7fffffff;
    int32_t tk_i4 = 0x7fffffff, tk_i5 = 0x7fffffff, tk_i6 = 0x7fffffff, tk_i7 = 0x7fffffff;
    int fill_cnt = 0;

    const int scales_per_row = K >> 4;
    const int k_vec = K >> 5;
    const int row_bytes = K >> 1;
    const int stride = gridDim.x * num_warps;
    const bool even_vec = ((k_vec & 1) == 0);
    const bool has_b1 = (B > 1), has_b2 = (B > 2), has_b3 = (B > 3);
    const bool has_b4 = (B > 4), has_b5 = (B > 5), has_b6 = (B > 6), has_b7 = (B > 7);

    for (int idx = blockIdx.x * num_warps + warp_id; idx < shortlist_len; idx += stride) {
        const int32_t row = shortlist_ids[idx];
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * row_bytes);
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        if (even_vec) {
            const int k_vec2 = k_vec >> 1;
            const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
            for (int c2 = lane; c2 < k_vec2; c2 += 32) {
                const uint4 raw0 = ld_evict_last_u4_sm120(w_row + (c2 << 1));
                const uint4 raw1 = ld_evict_last_u4_sm120(w_row + (c2 << 1) + 1);
                const uint32_t sc_u32 = s_row_u32[c2];
                lmhead_chunk32_b8_v16_sm120(raw0, fp8x2_to_f2(static_cast<uint16_t>(sc_u32 & 0xFFFFu)), c2 << 1,
                                            smem.s_x, B, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                lmhead_chunk32_b8_v16_sm120(raw1, fp8x2_to_f2(static_cast<uint16_t>(sc_u32 >> 16)), (c2 << 1) + 1,
                                            smem.s_x, B, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            }
        } else {
            for (int c = lane; c < k_vec; c += 32) {
                const uint4 raw = ld_evict_last_u4_sm120(w_row + c);
                lmhead_chunk32_b8_v16_sm120(raw, fp8x2_to_f2(s_row[c]), c,
                                            smem.s_x, B, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            }
        }

        if (eff_k == 1) {
            const float val0 = warp_reduce_sum(acc0) * tensor_scale;
            if (lane == 0) argmax_update_sm120(tk_v0, tk_i0, val0, row);
            if (has_b1) {
                const float val1 = warp_reduce_sum(acc1) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v1, tk_i1, val1, row);
            }
            if (has_b2) {
                const float val2 = warp_reduce_sum(acc2) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v2, tk_i2, val2, row);
            }
            if (has_b3) {
                const float val3 = warp_reduce_sum(acc3) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v3, tk_i3, val3, row);
            }
            if (has_b4) {
                const float val4 = warp_reduce_sum(acc4) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v4, tk_i4, val4, row);
            }
            if (has_b5) {
                const float val5 = warp_reduce_sum(acc5) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v5, tk_i5, val5, row);
            }
            if (has_b6) {
                const float val6 = warp_reduce_sum(acc6) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v6, tk_i6, val6, row);
            }
            if (has_b7) {
                const float val7 = warp_reduce_sum(acc7) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v7, tk_i7, val7, row);
            }
        } else {
            auto insert_tok = [&](float acc_v, int bi, float& tk_v, int32_t& tk_i) {
                const float val = warp_reduce_sum_all_sm120(acc_v) * tensor_scale;
                float cm = s_cur_min[warp_id][bi];
                int fc = fill_cnt;
                warp_topk_insert_sm120(val, row, eff_k, lane, tk_v, tk_i, cm, fc);
                if (lane == 0) s_cur_min[warp_id][bi] = cm;
            };
            insert_tok(acc0, 0, tk_v0, tk_i0);
            if (has_b1) insert_tok(acc1, 1, tk_v1, tk_i1);
            if (has_b2) insert_tok(acc2, 2, tk_v2, tk_i2);
            if (has_b3) insert_tok(acc3, 3, tk_v3, tk_i3);
            if (has_b4) insert_tok(acc4, 4, tk_v4, tk_i4);
            if (has_b5) insert_tok(acc5, 5, tk_v5, tk_i5);
            if (has_b6) insert_tok(acc6, 6, tk_v6, tk_i6);
            if (has_b7) insert_tok(acc7, 7, tk_v7, tk_i7);
            __syncwarp();
            if (fill_cnt < eff_k) ++fill_cnt;
        }
    }

    // All warps must finish reading smem.s_x before the merge reuses the unioned smem.m.
    __syncthreads();

    {
        const size_t out_off0 = (size_t)blockIdx.x * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v0, tk_i0, eff_k, top_k, tid, warp_id, lane, num_warps,
            0, has_b1, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off0, partial_ids + out_off0
        );
    }
    if (has_b1) {
        const size_t out_off1 = ((size_t)gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v1, tk_i1, eff_k, top_k, tid, warp_id, lane, num_warps,
            1, has_b2, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off1, partial_ids + out_off1
        );
    }
    if (has_b2) {
        const size_t out_off2 = ((size_t)2 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v2, tk_i2, eff_k, top_k, tid, warp_id, lane, num_warps,
            2, has_b3, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off2, partial_ids + out_off2
        );
    }
    if (has_b3) {
        const size_t out_off3 = ((size_t)3 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v3, tk_i3, eff_k, top_k, tid, warp_id, lane, num_warps,
            3, has_b4, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off3, partial_ids + out_off3
        );
    }
    if (has_b4) {
        const size_t out_off4 = ((size_t)4 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v4, tk_i4, eff_k, top_k, tid, warp_id, lane, num_warps,
            4, has_b5, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off4, partial_ids + out_off4
        );
    }
    if (has_b5) {
        const size_t out_off5 = ((size_t)5 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v5, tk_i5, eff_k, top_k, tid, warp_id, lane, num_warps,
            5, has_b6, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off5, partial_ids + out_off5
        );
    }
    if (has_b6) {
        const size_t out_off6 = ((size_t)6 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v6, tk_i6, eff_k, top_k, tid, warp_id, lane, num_warps,
            6, has_b7, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off6, partial_ids + out_off6
        );
    }
    if (has_b7) {
        const size_t out_off7 = ((size_t)7 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v7, tk_i7, eff_k, top_k, tid, warp_id, lane, num_warps,
            7, false, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off7, partial_ids + out_off7
        );
    }
}

// 3. V16 expert-major NVFP4 MoE down_proj: identical to `moe_nvfp4_down_reduce_expert_major_v15_sm120`
//    except each weighted slot result is stored as BF16, halving the intermediate `slot_out`
//    traffic (B = 8: 256 KiB -> 128 KiB per layer, 20 MiB -> 10 MiB across 40 layers).
// Grid: (256, min(8 * B, 128), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_reduce_bf16slot_v16_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const float* __restrict__ topk_weights,     // [B, 8]
    const __nv_bfloat16* __restrict__ mid_in_bf,// [B, 8, 512]
    __nv_bfloat16* __restrict__ slot_out_bf     // [B, 8, 2048]
) {
    const int g = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;

    pdl_wait_primary();
    if (g >= num_active[0] || row >= 2048) return;

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    const size_t row_off = (size_t)e * 2048 + row;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(down_u8 + row_off * 256) + (lane << 1);
    const uint32_t wlo = ld_cs_u32_sm120(w32);
    const uint32_t whi = ld_cs_u32_sm120(w32 + 1);
    const float sc = fp8x2_to_f2(static_cast<uint16_t>(__ldg(down_sc + row_off * 32 + lane))).x;
    const float dts = down_ts[e];
    pdl_launch_dependents();

    const __nv_bfloat162 w0 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo));
    const __nv_bfloat162 w1 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo >> 8));
    const __nv_bfloat162 w2 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo >> 16));
    const __nv_bfloat162 w3 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo >> 24));
    const __nv_bfloat162 w4 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi));
    const __nv_bfloat162 w5 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi >> 8));
    const __nv_bfloat162 w6 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi >> 16));
    const __nv_bfloat162 w7 = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi >> 24));

    for (int i = beg; i < end; ++i) {
        const int ent = group_entries[i];
        const uint4* mh = reinterpret_cast<const uint4*>(mid_in_bf + (size_t)ent * 512) + (lane << 1);
        const uint4 mr0 = mh[0];
        const uint4 mr1 = mh[1];
        const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
        const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
        __nv_bfloat162 a = __hmul2(w0, m0[0]);
        a = __hfma2(w1, m0[1], a);
        a = __hfma2(w2, m0[2], a);
        a = __hfma2(w3, m0[3], a);
        a = __hfma2(w4, m1[0], a);
        a = __hfma2(w5, m1[1], a);
        a = __hfma2(w6, m1[2], a);
        a = __hfma2(w7, m1[3], a);
        const float2 f = __bfloat1622float2(a);
        const float sum = warp_reduce_sum((f.x + f.y) * sc);
        if (lane == 0) {
            slot_out_bf[(size_t)ent * 2048 + row] = __float2bfloat16(sum * (topk_weights[ent] * dts));
        }
    }
}

// 4. Deterministic fixed-order 8-slot reducer over BF16 slots (FP32 sum) + gated shared expert:
//    out[b, col] = fma(sigmoid(shared_gate[b]) (or 1 when null), shared_out[b, col], sum_slot slot).
// Grid: (8, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_reduce_8slots_shared_bf16_v16_sm120(
    const __nv_bfloat16* __restrict__ slot_out_bf, // [B, 8, 2048]
    const float* __restrict__ shared_out,          // [B, 2048]
    const float* __restrict__ shared_gate,         // [B] (nullable)
    float* __restrict__ out,                       // [B, 2048]
    int B
) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || col >= 2048) return;

    pdl_wait_primary();

    const __nv_bfloat16* src = slot_out_bf + (size_t)b * 8 * 2048 + col;
    float sum = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        sum += __bfloat162float(src[(size_t)slot * 2048]);
    }
    const float sg = (shared_gate != nullptr) ? sigmoid_f(shared_gate[b]) : 1.0f;
    out[(size_t)b * 2048 + col] = fmaf(sg, shared_out[(size_t)b * 2048 + col], sum);
    pdl_launch_dependents();
}

// ============================================================================
// V17 (Wave 7A): Tensor Core `mma.sync.aligned.m16n8k16` GEMVs for B = 1..8 tokens.
// CPU references: `fused_ops::gemv_nvfp4_tc_b8_v17_ref`,
// `fused_ops::fused_gdn_in_proj_4way_conv_tc_b8_v17_ref`, `fused_ops::fused_qkv_proj_3way_tc_b8_v17_ref`,
// `fused_ops::hc_down_nvfp4_k8192_b8_v17_ref`, `fused_ops::dflash2_gemv_fp8_tc_b8_v17_ref`,
// `fused_ops::fused_top8_and_shared_down_v17_ref`.
//
// Y[B, N] = X[B, K] . W[N, K]^T maps onto m16n8k16 as A = W tile (16 rows x 16 k, row-major),
// B = X^T tile (16 k x 8 tokens), D = Y^T tile (16 rows x 8 tokens, FP32), so B <= 8 tokens fill
// the MMA N = 8 with no M padding. PTX fragment layout for lane l (g = l >> 2, t = l & 3):
//   a0 = (row g, k 2t..2t+1)   a1 = (row g+8, k 2t..2t+1)
//   a2 = (row g, k 2t+8..2t+9) a3 = (row g+8, k 2t+8..2t+9)
//   b0 = (k 2t..2t+1, token g) b1 = (k 2t+8..2t+9, token g)
//   d0, d1 = (row g, tokens 2t, 2t+1)   d2, d3 = (row g+8, tokens 2t, 2t+1)
// The MMA sums over k, so any permutation of k applied identically to A and B is exact. Each
// block = 16 rows; its 4 warps take 64-wide K chunks c = warp, warp + 4, ... (4 MMAs per chunk).
// ============================================================================

// D = A . B with C = 0 (FP16 inputs, FP32 accumulate).
__device__ __forceinline__ void mma_m16n8k16_f16_v17_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0f));
}

// acc += A . B (BF16 inputs, FP32 accumulate in place).
__device__ __forceinline__ void mma_m16n8k16_bf16_v17_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float (&acc)[4]
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One NVFP4 byte (low nibble = lower k) -> exact FP16x2 bits (low half = lower k).
__device__ __forceinline__ uint32_t fp4x2_to_h2_bits_v17_sm120(uint32_t byte) {
    const __half2_raw r = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(byte & 0xFFu));
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

// Two FP8 E4M3 bytes (low byte = lower k) -> exact BF16x2 bits (every E4M3 value is a BF16 value).
__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_bits_v17_sm120(uint32_t pair) {
    const float2 f = fp8x2_to_f2(static_cast<uint16_t>(pair & 0xFFFFu));
    const __nv_bfloat162_raw r = __floats2bfloat162_rn(f.x, f.y);
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

// Per-lane NVFP4 weight stream of one 16-row tile: rows lo = row_base + g and hi = lo + 8.
// A 64-wide chunk c is 32 bytes per row = two 16-byte spans (groups 4c, 4c+1 and 4c+2, 4c+3);
// lane t loads u32 t of each span, plus the u32 holding the chunk's 4 FP8 group scales.
struct Nvfp4TcStreamV17Sm120 {
    const uint32_t* w_lo;
    const uint32_t* w_hi;
    const uint32_t* s_lo;
    const uint32_t* s_hi;
    uint32_t lo0, lo1, hi0, hi1, slo, shi;
};

// V18: L2::evict_last 32-bit load for L2-pinned weights (the 32K shortlist lm_head rows).
__device__ __forceinline__ uint32_t ld_evict_last_u32_v18_sm120(const uint32_t* ptr) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last_sm120();
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol));
#else
    v = *ptr;
#endif
    return v;
}

// kEvictLast = false streams weights once (L2::evict_first); true keeps them in L2 (V18 shortlist).
template <bool kEvictLast = false>
__device__ __forceinline__ void nvfp4_tc_load_chunk_v17_sm120(Nvfp4TcStreamV17Sm120& s, int c) {
    if (kEvictLast) {
        s.lo0 = ld_evict_last_u32_v18_sm120(s.w_lo + 8 * c);
        s.lo1 = ld_evict_last_u32_v18_sm120(s.w_lo + 8 * c + 4);
        s.hi0 = ld_evict_last_u32_v18_sm120(s.w_hi + 8 * c);
        s.hi1 = ld_evict_last_u32_v18_sm120(s.w_hi + 8 * c + 4);
        s.slo = ld_evict_last_u32_v18_sm120(s.s_lo + c);
        s.shi = ld_evict_last_u32_v18_sm120(s.s_hi + c);
    } else {
        s.lo0 = ld_cs_u32_sm120(s.w_lo + 8 * c);
        s.lo1 = ld_cs_u32_sm120(s.w_lo + 8 * c + 4);
        s.hi0 = ld_cs_u32_sm120(s.w_hi + 8 * c);
        s.hi1 = ld_cs_u32_sm120(s.w_hi + 8 * c + 4);
        s.slo = ld_cs_u32_sm120(s.s_lo + c);
        s.shi = ld_cs_u32_sm120(s.s_hi + c);
    }
}

// Sets up the stream and loads this warp's first chunk (call before pdl_wait_primary()).
// Rows past N are clamped to N - 1 (their results are never stored). Requires K % 64 == 0.
__device__ __forceinline__ Nvfp4TcStreamV17Sm120 nvfp4_tc_begin_v17_sm120(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_scale,
    int N, int K, int row_base, int warp_id, int lane
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r_lo = min(row_base + g, N - 1);
    const int r_hi = min(row_base + g + 8, N - 1);
    Nvfp4TcStreamV17Sm120 s;
    s.w_lo = reinterpret_cast<const uint32_t*>(W_u8 + (size_t)r_lo * (size_t)(K >> 1)) + t;
    s.w_hi = reinterpret_cast<const uint32_t*>(W_u8 + (size_t)r_hi * (size_t)(K >> 1)) + t;
    s.s_lo = reinterpret_cast<const uint32_t*>(W_scale + (size_t)r_lo * (size_t)(K >> 4));
    s.s_hi = reinterpret_cast<const uint32_t*>(W_scale + (size_t)r_hi * (size_t)(K >> 4));
    if (warp_id < (K >> 6)) {
        nvfp4_tc_load_chunk_v17_sm120(s, warp_id);
    } else {
        s.lo0 = s.lo1 = s.hi0 = s.hi1 = s.slo = s.shi = 0u;
    }
    return s;
}

// Per-warp NVFP4 x FP16 accumulation over chunks c = warp_id, warp_id + 4, ...: one MMA per
// block-16 group with C = 0, then acc = fma(d, scale(row), acc) in FP32 (no FP16 pre-scaling).
// Lane t keeps 2 bytes of every group at in-group byte offset o = {0, 4, 2, 6}[t]: after the
// xor-2 exchange, t < 2 owns the low halves of both spans' u32 t, t >= 2 the high halves of
// u32 t - 2. Its k slots (2t, 2t+1 | 2t+8, 2t+9) carry logical k (2o, 2o+1 | 2o+2, 2o+3), and
// B uses the same 4 k of token g: one 8-byte X load at halves 16 j + 2o.
// X rows are `x_stride` halves apart (global X: K; SMEM-staged X: padded stride).
template <bool kEvictLast = false>
__device__ __forceinline__ void nvfp4_tc_accum_v17_sm120(
    Nvfp4TcStreamV17Sm120& s, const __half* __restrict__ X, int x_stride, int K, int B,
    int warp_id, int lane, float (&acc)[4]
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int o2 = ((t & 1) << 3) | ((t & 2) << 1);
    const uint32_t sel = (t & 2) ? 0x3276u : 0x5410u;
    const bool tok = g < B;
    const __half* xg = X + (size_t)(tok ? g : 0) * (size_t)x_stride + o2;
    const int n_chunks = K >> 6;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;

    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lo0 = s.lo0, lo1 = s.lo1, hi0 = s.hi0, hi1 = s.hi1, slo = s.slo, shi = s.shi;
        if (c + 4 < n_chunks) nvfp4_tc_load_chunk_v17_sm120<kEvictLast>(s, c + 4);

        uint2 xv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xv[j] = tok ? *reinterpret_cast<const uint2*>(xg + (c << 6) + (j << 4)) : make_uint2(0u, 0u);
        }

        const uint32_t plo0 = __shfl_xor_sync(0xffffffffu, lo0, 2);
        const uint32_t plo1 = __shfl_xor_sync(0xffffffffu, lo1, 2);
        const uint32_t phi0 = __shfl_xor_sync(0xffffffffu, hi0, 2);
        const uint32_t phi1 = __shfl_xor_sync(0xffffffffu, hi1, 2);
        // Low 16 bits: even group of the span, high 16 bits: odd group.
        const uint32_t wl0 = __byte_perm(lo0, plo0, sel);
        const uint32_t wl1 = __byte_perm(lo1, plo1, sel);
        const uint32_t wh0 = __byte_perm(hi0, phi0, sel);
        const uint32_t wh1 = __byte_perm(hi1, phi1, sel);
        const float2 sl01 = fp8x2_to_f2(static_cast<uint16_t>(slo & 0xFFFFu));
        const float2 sl23 = fp8x2_to_f2(static_cast<uint16_t>(slo >> 16));
        const float2 sh01 = fp8x2_to_f2(static_cast<uint16_t>(shi & 0xFFFFu));
        const float2 sh23 = fp8x2_to_f2(static_cast<uint16_t>(shi >> 16));

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wl = ((j & 2) ? wl1 : wl0) >> ((j & 1) << 4);
            const uint32_t wh = ((j & 2) ? wh1 : wh0) >> ((j & 1) << 4);
            float d0, d1, d2, d3;
            mma_m16n8k16_f16_v17_sm120(
                fp4x2_to_h2_bits_v17_sm120(wl), fp4x2_to_h2_bits_v17_sm120(wh),
                fp4x2_to_h2_bits_v17_sm120(wl >> 8), fp4x2_to_h2_bits_v17_sm120(wh >> 8),
                xv[j].x, xv[j].y, d0, d1, d2, d3
            );
            const float sc_lo = (j == 0) ? sl01.x : (j == 1) ? sl01.y : (j == 2) ? sl23.x : sl23.y;
            const float sc_hi = (j == 0) ? sh01.x : (j == 1) ? sh01.y : (j == 2) ? sh23.x : sh23.y;
            acc[0] = fmaf(d0, sc_lo, acc[0]);
            acc[1] = fmaf(d1, sc_lo, acc[1]);
            acc[2] = fmaf(d2, sc_hi, acc[2]);
            acc[3] = fmaf(d3, sc_hi, acc[3]);
        }
    }
}

// 4-warp [16 x 8] FP32 tile reduction through 2 KiB SMEM: warp w's lane l stores its 4 D values
// at s_red[w][l][0..3]; (l, j) is row (l >> 2) + 8 (j >> 1), token 2 (l & 3) + (j & 1).
__device__ __forceinline__ void tc_tile_stash_v17_sm120(float (&s_red)[4][32][4], const float (&acc)[4], int tid) {
    *reinterpret_cast<float4*>(&s_red[tid >> 5][tid & 31][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

__device__ __forceinline__ float tc_tile_sum_v17_sm120(const float (&s_red)[4][32][4], int l, int j) {
    return ((s_red[0][l][j] + s_red[1][l][j]) + s_red[2][l][j]) + s_red[3][l][j];
}

// Thread tid stores tile element (l = tid >> 2, j = tid & 3): Y[col * N + row_base + r] * scale.
__device__ __forceinline__ void tc_tile_store_f32_v17_sm120(
    float (&s_red)[4][32][4], const float (&acc)[4], float* __restrict__ Y, float scale,
    int N, int B, int row_base, int tid
) {
    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int r = (l >> 2) + ((j >> 1) << 3);
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + r;
    if (col < B && row < N) {
        Y[(size_t)col * N + row] = tc_tile_sum_v17_sm120(s_red, l, j) * scale;
    }
}

// 1. NVFP4 x FP16 Tensor Core GEMV, 16 rows x B <= 8 tokens per block.
// Grid: ((N + 15) / 16, 1, 1), Block: (128, 1, 1). N % 16 == 0, K % 64 == 0, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void gemv_nvfp4_tc_b8_v17_sm120(
    const uint8_t* __restrict__ W_u8,    // [N, K/2] packed NVFP4
    const uint8_t* __restrict__ W_scale, // [N, K/16] FP8 E4M3
    float tensor_scale,
    const __half* __restrict__ X_fp16,   // [B, K]
    float* __restrict__ Y,               // [B, N]
    int N,
    int K,
    int B
) {
    __shared__ __align__(16) float s_red[4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N || B < 1 || B > 8) return;

    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(W_u8, W_scale, N, K, row_base, warp_id, lane);
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, X_fp16, K, K, B, warp_id, lane, acc);
    pdl_launch_dependents();
    tc_tile_store_f32_v17_sm120(s_red, acc, Y, tensor_scale, N, B, row_base, tid);
}

// BF16 1-row/block GEMV over F32 activations for runtime B = 1..8 (same per-thread fmaf chain,
// warp reduction and 4-warp sum as `gemv_bf16_1row_block128_constb_smem`).
// V18.1: single 8-token pass (live RTX 5090 measured 467.7 us vs 633.0 us with 4 passes of 2
// tokens, where the 64 a / b blocks became the straggler tail of the 832-block GDN launch).
__device__ __forceinline__ void gemv_bf16_1row_b8_v17_sm120(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    int B,
    float (&s_red)[8][4]
) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[8];
    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

    #pragma unroll 1
    for (int i = tid; i < k_vec; i += 128) {
        const uint4 raw = ld_cs_u4_sm120(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < B) {
                const float* xb = X_f32 + (size_t)bi * K + k_base;
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
                acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
            }
        }
    }

    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        if (bi < B) {
            const float ws = warp_reduce_sum(acc[bi]);
            if (lane == 0) s_red[bi][warp_id] = ws;
        }
    }
    __syncthreads();

    if (tid < B) {
        Y[(size_t)tid * N + row] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
}

// 2. Fused GDN 4-way input projection + 4-tap causal conv1d + SiLU for B = 1..8 (same ABI and
//    semantics as `fused_gdn_in_proj_4way_conv_b8_sm120`): qkv / z rows through the m16n8k16
//    NVFP4 helper (16 rows per block), a / b as BF16 F32 dot products (1 row per block).
//    qkv tile: threads 0..15 each run one channel's conv over tokens 0..B-1 in order, rolling
//    conv_state and writing the conv_ckpt slot after every token t < B - 1.
// Grid: ((N_qkv + 15) / 16 + (N_z + 15) / 16 + N_a + N_b, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120(
    const uint8_t* __restrict__ W_qkv_u8,
    const uint8_t* __restrict__ W_qkv_scale,
    float qkv_tensor_scale,
    const uint8_t* __restrict__ W_z_u8,
    const uint8_t* __restrict__ W_z_scale,
    float z_tensor_scale,
    const __nv_bfloat16* __restrict__ W_a_bf16,
    const __nv_bfloat16* __restrict__ W_b_bf16,
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_ckpt_base,
    size_t conv_ckpt_slot_stride_elems,
    const __half* __restrict__ X_fp16,
    const float* __restrict__ X_f32,
    float* __restrict__ Y_qkv,
    float* __restrict__ Y_z,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int N_qkv,
    int N_z,
    int N_a,
    int N_b,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int qkv_blocks = (N_qkv + 15) >> 4;
    const int z_blocks = (N_z + 15) >> 4;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + N_a;
    if (blk >= b_start + N_b || B < 1 || B > 8) return;

    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ float s_red_ab[8][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (blk >= a_start) {
        const bool is_a = blk < b_start;
        pdl_wait_primary();
        gemv_bf16_1row_b8_v17_sm120(
            is_a ? W_a_bf16 : W_b_bf16, X_f32, is_a ? Y_a : Y_b, is_a ? N_a : N_b, K,
            is_a ? blk - a_start : blk - b_start, tid, B, s_red_ab
        );
        pdl_launch_dependents();
        return;
    }

    const bool is_qkv = blk < qkv_blocks;
    const int n_rows = is_qkv ? N_qkv : N_z;
    const int row_base = (is_qkv ? blk : blk - qkv_blocks) * 16;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(
        is_qkv ? W_qkv_u8 : W_z_u8, is_qkv ? W_qkv_scale : W_z_scale, n_rows, K, row_base, warp_id, lane
    );
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, X_fp16, K, K, B, warp_id, lane, acc);
    pdl_launch_dependents();

    if (!is_qkv) {
        tc_tile_store_f32_v17_sm120(s_red, acc, Y_z, z_tensor_scale, N_z, B, row_base, tid);
        return;
    }

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int row = row_base + tid;
    if (tid >= 16 || row >= N_qkv) return;

    const size_t st_off = (size_t)row * 3;
    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)row * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    float s0 = conv_state[st_off];
    float s1 = conv_state[st_off + 1];
    float s2 = conv_state[st_off + 2];
    const int l_row = (tid & 7) << 2;
    const int j_row = (tid >> 3) << 1;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < B) {
            const float cur = tc_tile_sum_v17_sm120(s_red, l_row | (t >> 1), j_row | (t & 1)) * qkv_tensor_scale;
            const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, cur * w23.y)));
            s0 = s1;
            s1 = s2;
            s2 = cur;
            if (conv_ckpt_base != nullptr && t < B - 1) {
                float* ckpt = conv_ckpt_base + (size_t)t * conv_ckpt_slot_stride_elems + st_off;
                ckpt[0] = s0;
                ckpt[1] = s1;
                ckpt[2] = s2;
            }
            Y_qkv[(size_t)t * N_qkv + row] = silu_f(y);
        }
    }

    conv_state[st_off]     = s0;
    conv_state[st_off + 1] = s1;
    conv_state[st_off + 2] = s2;
}

// 3. Full-attention 3-way Q / K / V NVFP4 projection through the m16n8k16 helper (same ABI as
//    `fused_qkv_proj_3way_sm120`), 16 rows x B <= 8 tokens per block.
// Grid: ((N_q + 15) / 16 + (N_k + 15) / 16 + (N_v + 15) / 16, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_qkv_proj_3way_tc_b8_v17_sm120(
    const uint8_t* __restrict__ W_q_u8,
    const uint8_t* __restrict__ W_q_scale,
    float q_tensor_scale,
    const uint8_t* __restrict__ W_k_u8,
    const uint8_t* __restrict__ W_k_scale,
    float k_tensor_scale,
    const uint8_t* __restrict__ W_v_u8,
    const uint8_t* __restrict__ W_v_scale,
    float v_tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y_q,
    float* __restrict__ Y_k,
    float* __restrict__ Y_v,
    int N_q,
    int N_k,
    int N_v,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int q_blocks = (N_q + 15) >> 4;
    const int k_end = q_blocks + ((N_k + 15) >> 4);
    if (blk >= k_end + ((N_v + 15) >> 4) || B < 1 || B > 8) return;

    __shared__ __align__(16) float s_red[4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* W_u8;
    const uint8_t* W_scale;
    float ts;
    float* Y;
    int n_rows;
    int row_base;
    if (blk < q_blocks) {
        W_u8 = W_q_u8; W_scale = W_q_scale; ts = q_tensor_scale; Y = Y_q; n_rows = N_q; row_base = blk * 16;
    } else if (blk < k_end) {
        W_u8 = W_k_u8; W_scale = W_k_scale; ts = k_tensor_scale; Y = Y_k; n_rows = N_k; row_base = (blk - q_blocks) * 16;
    } else {
        W_u8 = W_v_u8; W_scale = W_v_scale; ts = v_tensor_scale; Y = Y_v; n_rows = N_v; row_base = (blk - k_end) * 16;
    }

    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(W_u8, W_scale, n_rows, K, row_base, warp_id, lane);
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, X_fp16, K, K, B, warp_id, lane, acc);
    pdl_launch_dependents();
    tc_tile_store_f32_v17_sm120(s_red, acc, Y, ts, n_rows, B, row_base, tid);
}

// 4. hc.down [N, 8192] NVFP4 x FP16 for B = 1..8 with 2 rows per block (N = 256 -> 128 blocks,
//    one wave on 170 SMs): thread tid owns weight bytes [16 tid, 16 tid + 16) of BOTH rows
//    (prefetched before pdl_wait_primary()) and multiplies each token's X chunk, loaded once,
//    against both rows. Per row the arithmetic and reductions are exactly those of
//    `gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120` (bit-identical results).
// Grid: ((N + 1) / 2, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void hc_down_nvfp4_k8192_b8_v17_sm120(
    const uint8_t* __restrict__ W_u8,    // [N, 4096] packed NVFP4 (K = 8192)
    const uint8_t* __restrict__ W_scale, // [N, 512] FP8 E4M3
    float tensor_scale,
    const __half* __restrict__ X_fp16,   // [B, 8192]
    float* __restrict__ Y,               // [B, N]
    int N,
    int B
) {
    const int row0 = 2 * blockIdx.x;
    if (row0 >= N || B <= 0 || B > 8) return;
    const bool has_row1 = row0 + 1 < N;
    const int row1 = has_row1 ? row0 + 1 : row0;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[2][8][8];

    const uint4 wr0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_u8 + (size_t)row0 * 4096) + tid);
    const uint4 wr1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_u8 + (size_t)row1 * 4096) + tid);
    const uint16_t sc_raw0 = ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(W_scale + (size_t)row0 * 512) + tid);
    const uint16_t sc_raw1 = ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(W_scale + (size_t)row1 * 512) + tid);

    pdl_wait_primary();

    const float2 sc0 = fp8x2_to_f2(sc_raw0);
    const float2 sc1 = fp8x2_to_f2(sc_raw1);
    const __half* xb = X_fp16 + (tid << 5);
    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        acc0[bi] = 0.0f;
        acc1[bi] = 0.0f;
    }

    #pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        const uint32_t p_lo = (g == 0) ? wr0.x : wr0.z;
        const uint32_t p_hi = (g == 0) ? wr0.y : wr0.w;
        const uint32_t q_lo = (g == 0) ? wr1.x : wr1.z;
        const uint32_t q_hi = (g == 0) ? wr1.y : wr1.w;
        const float gsc0 = (g == 0) ? sc0.x : sc0.y;
        const float gsc1 = (g == 0) ? sc1.x : sc1.y;
        const __half* xg = xb + (g << 4);
        const __half2 p0 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(p_lo & 0xFFu));
        const __half2 p1 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((p_lo >> 8) & 0xFFu));
        const __half2 p2 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((p_lo >> 16) & 0xFFu));
        const __half2 p3 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(p_lo >> 24));
        const __half2 p4 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(p_hi & 0xFFu));
        const __half2 p5 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((p_hi >> 8) & 0xFFu));
        const __half2 p6 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((p_hi >> 16) & 0xFFu));
        const __half2 p7 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(p_hi >> 24));
        const __half2 q0 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(q_lo & 0xFFu));
        const __half2 q1 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((q_lo >> 8) & 0xFFu));
        const __half2 q2 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((q_lo >> 16) & 0xFFu));
        const __half2 q3 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(q_lo >> 24));
        const __half2 q4 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(q_hi & 0xFFu));
        const __half2 q5 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((q_hi >> 8) & 0xFFu));
        const __half2 q6 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((q_hi >> 16) & 0xFFu));
        const __half2 q7 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(q_hi >> 24));
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < B) {
                const uint4* xr = reinterpret_cast<const uint4*>(xg + (size_t)bi * 8192);
                const uint4 xa = xr[0];
                const uint4 xc = xr[1];
                const __half2* ha = reinterpret_cast<const __half2*>(&xa);
                const __half2* hc = reinterpret_cast<const __half2*>(&xc);
                __half2 a = __hfma2(p3, ha[3], __hfma2(p2, ha[2], __hfma2(p1, ha[1], __hmul2(p0, ha[0]))));
                a = __hfma2(p7, hc[3], __hfma2(p6, hc[2], __hfma2(p5, hc[1], __hfma2(p4, hc[0], a))));
                __half2 b = __hfma2(q3, ha[3], __hfma2(q2, ha[2], __hfma2(q1, ha[1], __hmul2(q0, ha[0]))));
                b = __hfma2(q7, hc[3], __hfma2(q6, hc[2], __hfma2(q5, hc[1], __hfma2(q4, hc[0], b))));
                const float2 fa = __half22float2(a);
                const float2 fb = __half22float2(b);
                acc0[bi] = fmaf(fa.x + fa.y, gsc0, acc0[bi]);
                acc1[bi] = fmaf(fb.x + fb.y, gsc1, acc1[bi]);
            }
        }
    }

    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        if (bi < B) {
            const float ws0 = warp_reduce_sum(acc0[bi]);
            const float ws1 = warp_reduce_sum(acc1[bi]);
            if (lane == 0) {
                s_red[0][bi][warp_id] = ws0;
                s_red[1][bi][warp_id] = ws1;
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    // Warp 0 finishes row0 and warp 1 row1, each with V14's second warp_reduce_sum.
    if (tid < 64) {
        const int r = tid >> 5;
        if (r == 0 || has_row1) {
            const int row = row0 + r;
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                if (bi < B) {
                    const float tot = warp_reduce_sum((lane < 8) ? s_red[r][bi][lane] : 0.0f);
                    if (lane == 0) {
                        Y[(size_t)bi * N + row] = tot * tensor_scale;
                    }
                }
            }
        }
    }
}

// 5. DFlash2 per-row FP8 E4M3 x BF16 Tensor Core GEMV (same ABI as dflash2_gemv_fp8_b8_v16_sm120).
//    Per-row scaling lets the MMA accumulate in FP32 across ALL of K, so the k permutation is
//    free: in chunk c, lane t loads W[row][64c + 16t .. +16) (one 16-byte load per row) and
//    X[g][64c + 16t .. +16) (two 16-byte loads); MMA j uses weight bytes 4j..4j+3
//    (a0 / a1 = k 16t+4j..+1, a2 / a3 = k 16t+4j+2..+3) and the matching BF16 pairs as b0 / b1.
//    E4M3 -> BF16 is exact; the 4 warp tiles are summed in SMEM, scaled by row_scale[row] and
//    stored as BF16 (`Y += val` in FP32 first when add_residual).
// Grid: ((N + 15) / 16, 1, 1), Block: (128, 1, 1). N % 16 == 0, K % 64 == 0, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gemv_fp8_tc_b8_v17_sm120(
    const uint8_t* __restrict__ W_fp8,   // [N, K] FP8 E4M3
    const float* __restrict__ row_scale, // [N]
    const __nv_bfloat16* __restrict__ X, // [B, K] BF16
    __nv_bfloat16* __restrict__ Y,       // [B, N] BF16
    int N,
    int K,
    int B,
    int add_residual
) {
    __shared__ __align__(16) float s_red[4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N || B < 1 || B > 8) return;

    const uint8_t* w_lo = W_fp8 + (size_t)min(row_base + g, N - 1) * K;
    const uint8_t* w_hi = W_fp8 + (size_t)min(row_base + g + 8, N - 1) * K;
    const bool tok = g < B;
    const __nv_bfloat16* xg = X + (size_t)(tok ? g : 0) * K;
    const int n_chunks = K >> 6;

    uint4 wl = make_uint4(0u, 0u, 0u, 0u);
    uint4 wh = make_uint4(0u, 0u, 0u, 0u);
    if (warp_id < n_chunks) {
        wl = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6) + (t << 4)));
        wh = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6) + (t << 4)));
    }

    pdl_wait_primary();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[4] = {wl.x, wl.y, wl.z, wl.w};
        const uint32_t hq[4] = {wh.x, wh.y, wh.z, wh.w};
        if (c + 4 < n_chunks) {
            wl = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6) + (t << 4)));
            wh = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6) + (t << 4)));
        }
        uint4 xa = make_uint4(0u, 0u, 0u, 0u);
        uint4 xb = make_uint4(0u, 0u, 0u, 0u);
        if (tok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xg + (c << 6) + (t << 4));
            xa = xp[0];
            xb = xp[1];
        }
        const uint32_t xq[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mma_m16n8k16_bf16_v17_sm120(
                fp8x2_to_bf16x2_bits_v17_sm120(lq[j]), fp8x2_to_bf16x2_bits_v17_sm120(hq[j]),
                fp8x2_to_bf16x2_bits_v17_sm120(lq[j] >> 16), fp8x2_to_bf16x2_bits_v17_sm120(hq[j] >> 16),
                xq[2 * j], xq[2 * j + 1], acc
            );
        }
    }
    pdl_launch_dependents();

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (col < B && row < N) {
        const float val = tc_tile_sum_v17_sm120(s_red, l, j) * row_scale[row];
        const size_t o = (size_t)col * N + row;
        Y[o] = add_residual ? __float2bfloat16(__bfloat162float(Y[o]) + val) : __float2bfloat16(val);
    }
}

// 6. Top-8 router + gated shared-expert down_proj (same ABI as fused_top8_and_shared_down_v7_sm120)
//    with 128-thread blocks:
//   - Blocks [0, B): softmax over 256 logits (2 per thread: experts tid and tid + 128), 8 steps of
//     warp + block argmax with lowest-index tie-breaking, renormalised top-8 weights.
//   - Blocks [B, B + 128): 16 rows of shared_down [2048, 512] through the m16n8k16 NVFP4 helper
//     (each warp: 2 chunks = 8 MMAs) on FP16 sh_mid staged in SMEM as sh_mid * inv_mid_sc
//     (inv_mid_sc = 16384 / max|sh_mid| when max|sh_mid| > 16384, so FP16 never overflows), times
//     sigmoid(gate_w . x_in) * down_ts * mid_sc. SMEM rows are padded to 528 halves so the 8 token
//     rows of one 8-byte fragment load hit distinct banks.
// Grid: (B + 128, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_top8_and_shared_down_v17_sm120(
    const float* __restrict__ router_logits,  // [B, 256]
    int32_t* __restrict__ topk_ids,           // [B, 8]
    float* __restrict__ topk_weights,         // [B, 8]
    const uint8_t* __restrict__ down_u8,      // [2048, 256] packed NVFP4 (K = 512)
    const uint8_t* __restrict__ down_sc,      // [2048, 32] FP8 E4M3
    float down_ts,
    const __nv_bfloat16* __restrict__ gate_w, // [2048] BF16
    const float* __restrict__ x_in,           // [B, 2048]
    const float* __restrict__ sh_mid,         // [B, 512]
    float* __restrict__ shared_out,           // [B, 2048]
    int B
) {
    if (B < 1 || B > 8) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __half s_mid[8][528];
    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ float s_wred[8][4];
    __shared__ float s_wmax[8][4];
    __shared__ float s_eff[8];
    __shared__ float s_inv[8];
    __shared__ float s_wv[4];
    __shared__ int32_t s_wi[4];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];
    __shared__ int32_t s_win_i;
    __shared__ float s_max;
    __shared__ float s_inv_sum;

    if (static_cast<int>(blockIdx.x) < B) {
        pdl_wait_primary();
        const int tok = blockIdx.x;
        const float v0 = router_logits[(size_t)tok * 256 + tid];
        const float v1 = router_logits[(size_t)tok * 256 + tid + 128];
        const float wmax = warp_reduce_max_sm120(fmaxf(v0, v1));
        if (lane == 0) s_wred[0][warp_id] = wmax;
        __syncthreads();
        if (tid == 0) s_max = fmaxf(fmaxf(s_wred[0][0], s_wred[0][1]), fmaxf(s_wred[0][2], s_wred[0][3]));
        __syncthreads();

        const float p0 = __expf(v0 - s_max);
        const float p1 = __expf(v1 - s_max);
        const float wsum = warp_reduce_sum(p0 + p1);
        if (lane == 0) s_wred[0][warp_id] = wsum;
        __syncthreads();
        if (tid == 0) {
            s_inv_sum = 1.0f / fmaxf(((s_wred[0][0] + s_wred[0][1]) + s_wred[0][2]) + s_wred[0][3], 1e-12f);
        }
        __syncthreads();

        float prob0 = p0 * s_inv_sum;
        float prob1 = p1 * s_inv_sum;
        #pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            float bv = prob0;
            int32_t bi = tid;
            argmax_update_sm120(bv, bi, prob1, tid + 128);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                float wv = s_wv[0];
                int32_t wi = s_wi[0];
                #pragma unroll
                for (int w = 1; w < 4; ++w) argmax_update_sm120(wv, wi, s_wv[w], s_wi[w]);
                s_sel_v[k] = wv;
                s_sel_i[k] = wi;
                s_win_i = wi;
            }
            __syncthreads();
            if (s_win_i == tid) prob0 = -2.0f;
            if (s_win_i == tid + 128) prob1 = -2.0f;
        }

        if (tid < 32) {
            const float my_v = (tid < 8) ? s_sel_v[tid] : 0.0f;
            float norm_sum = my_v;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
            }
            if (tid < 8) {
                const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
                topk_ids[(size_t)tok * 8 + tid] = s_sel_i[tid];
                topk_weights[(size_t)tok * 8 + tid] = my_v * inv;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const int row_base = (static_cast<int>(blockIdx.x) - B) * 16;
    if (row_base >= 2048) return;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(down_u8, down_sc, 2048, 512, row_base, warp_id, lane);
    const uint4 graw0 = reinterpret_cast<const uint4*>(gate_w)[tid * 2];
    const uint4 graw1 = reinterpret_cast<const uint4*>(gate_w)[tid * 2 + 1];

    pdl_wait_primary();

    // Per token: max|sh_mid| (4 per thread) and gate_w . x_in (16 per thread), warp-reduced.
    for (int b = 0; b < B; ++b) {
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const float wm = warp_reduce_max_sm120(fmaxf(fmaxf(fabsf(m.x), fabsf(m.y)), fmaxf(fabsf(m.z), fabsf(m.w))));
        const float4* xp = reinterpret_cast<const float4*>(x_in + (size_t)b * 2048 + (tid << 4));
        float gdot = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 gr = (h == 0) ? graw0 : graw1;
            const float4 xa = xp[2 * h];
            const float4 xc = xp[2 * h + 1];
            const float2 g0 = bf16x2_bits_to_f2_v15_sm120(gr.x);
            const float2 g1 = bf16x2_bits_to_f2_v15_sm120(gr.y);
            const float2 g2 = bf16x2_bits_to_f2_v15_sm120(gr.z);
            const float2 g3 = bf16x2_bits_to_f2_v15_sm120(gr.w);
            gdot = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, gdot))));
            gdot = fmaf(g2.x, xc.x, fmaf(g2.y, xc.y, fmaf(g3.x, xc.z, fmaf(g3.y, xc.w, gdot))));
        }
        const float wg = warp_reduce_sum(gdot);
        if (lane == 0) {
            s_wmax[b][warp_id] = wm;
            s_wred[b][warp_id] = wg;
        }
    }
    __syncthreads();

    if (tid < B) {
        const float tot_g = ((s_wred[tid][0] + s_wred[tid][1]) + s_wred[tid][2]) + s_wred[tid][3];
        const float max_m = fmaxf(fmaxf(s_wmax[tid][0], s_wmax[tid][1]), fmaxf(s_wmax[tid][2], s_wmax[tid][3]));
        const float mid_sc = (max_m > 16384.0f) ? (max_m * (1.0f / 16384.0f)) : 1.0f;
        s_inv[tid] = (max_m > 16384.0f) ? (16384.0f / max_m) : 1.0f;
        s_eff[tid] = sigmoid_f(tot_g) * down_ts * mid_sc;
    }
    __syncthreads();

    for (int b = 0; b < B; ++b) {
        const float inv = s_inv[b];
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const __half2_raw h01 = __floats2half2_rn(m.x * inv, m.y * inv);
        const __half2_raw h23 = __floats2half2_rn(m.z * inv, m.w * inv);
        *reinterpret_cast<uint2*>(&s_mid[b][tid << 2]) = make_uint2(
            static_cast<uint32_t>(h01.x) | (static_cast<uint32_t>(h01.y) << 16),
            static_cast<uint32_t>(h23.x) | (static_cast<uint32_t>(h23.y) << 16)
        );
    }
    __syncthreads();

    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, &s_mid[0][0], 528, 512, B, warp_id, lane, acc);
    pdl_launch_dependents();

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    if (col < B) {
        const int row = row_base + (l >> 2) + ((j >> 1) << 3);
        shared_out[(size_t)col * 2048 + row] = tc_tile_sum_v17_sm120(s_red, l, j) * s_eff[col];
    }
}

// ============================================================================
// V18 (Wave 8A): the remaining CUDA-core GEMVs of the B = 8 decode round on `m16n8k16`.
// CPU references: `fused_ops::hc_down_nvfp4_tc_splitk_v18_ref`, `fused_ops::fused_hc_up_mix_tc_b8_v18_ref`,
// `fused_ops::fused_router_and_shared_gate_up_tc_b8_v18_ref`, `fused_ops::fused_top8_and_shared_down_v18_ref`,
// `fused_ops::dflash2_gemv_bf16_tc_b8_v18_ref`, `fused_ops::gemv_nvfp4_lmhead_topk_tc_b8_v18_ref`,
// `fused_ops::gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_ref`.
// All NVFP4 tiles reuse the V17 stream / accumulate / 4-warp SMEM tile helpers.
// ============================================================================

// 1. hc.down [N, 8192] NVFP4 x FP16, split-K over 8 slices of 1024 (N = 256 -> 16 x 8 = 128 blocks,
//    one wave on 170 SMs, 16 chunks per slice = 4 per warp). Each split stores its FP32 tile into
//    partials_f32[split][col][row]; the 8th block to arrive on done_u32[blockIdx.x] sums the 8
//    splits in split order, scales once and re-arms the counter (zeroed once at allocation).
// Grid: ((N + 15) / 16, 8, 1), Block: (128, 1, 1). N % 16 == 0, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void hc_down_nvfp4_tc_splitk_v18_sm120(
    const uint8_t* __restrict__ W_u8,    // [N, 4096] packed NVFP4 (K = 8192)
    const uint8_t* __restrict__ W_scale, // [N, 512] FP8 E4M3
    float tensor_scale,
    const __half* __restrict__ X_fp16,   // [B, 8192]
    float* __restrict__ Y,               // [B, N]
    float* __restrict__ partials_f32,    // [8, 8, N] f32
    uint32_t* __restrict__ done_u32,     // [(N + 15) / 16] u32, self-resetting
    int N,
    int B
) {
    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ int is_last;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;
    const int split = blockIdx.y;
    if (row_base >= N || B < 1 || B > 8) return;

    // Slice `split` = bytes [512 split, +512) and scales [64 split, +64) of every 4096-byte row.
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(
        W_u8 + (size_t)split * 512, W_scale + (size_t)split * 64, N, 8192, row_base, warp_id, lane
    );
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, X_fp16 + (size_t)split * 1024, 8192, 1024, B, warp_id, lane, acc);

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (col < B) {
        partials_f32[((size_t)split * 8 + col) * N + row] = tc_tile_sum_v17_sm120(s_red, l, j);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        is_last = (atomicAdd(&done_u32[blockIdx.x], 1u) == 7u) ? 1 : 0;
    }
    __syncthreads();
    if (is_last) {
        __threadfence();
        if (col < B) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                sum += __ldcg(&partials_f32[((size_t)s * 8 + col) * N + row]);
            }
            Y[(size_t)col * N + row] = sum * tensor_scale;
        }
        if (tid == 0) {
            done_u32[blockIdx.x] = 0u;
        }
    }
    pdl_launch_dependents();
}

// 2. hc.up [8192, 256] NVFP4 + 4-stream mix (same ABI and semantics as
//    `fused_hc_up_mix_nvfp4_v7_sm120`): FP16 silu(0.25 x_low) staged once in SMEM; block = 16 output
//    columns, stream s = rows s * 2048 + col_base .. +15 (K = 256: one chunk per warp), then
//    out = 0.25 * sum_s sigmoid(dot_s * tensor_scale) * normed[s * 2048 + col] (FMA chain in s order).
//    SMEM rows are 272 halves (136 words = 8 mod 32 banks), so the 8 token rows of one 8-byte
//    fragment load land on distinct banks.
// Grid: (128, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_hc_up_mix_tc_b8_v18_sm120(
    const uint8_t* __restrict__ W_up_u8,    // [8192, 128] packed NVFP4 (K = 256)
    const uint8_t* __restrict__ W_up_scale, // [8192, 16] FP8 E4M3
    float tensor_scale,
    const float* __restrict__ x_low,        // [B, 256] f32
    const float* __restrict__ normed,       // [B, 8192] f32
    float* __restrict__ out,                // [B, 2048] f32
    __half* __restrict__ out_fp16,          // [B, 2048] fp16 (nullable)
    int B
) {
    __shared__ __align__(16) __half s_low[8][272];
    __shared__ __align__(16) float s_red[4][4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int col_base = blockIdx.x * 16;
    if (col_base >= 2048 || B < 1 || B > 8) return;

    Nvfp4TcStreamV17Sm120 st[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        st[s] = nvfp4_tc_begin_v17_sm120(W_up_u8, W_up_scale, 8192, 256, s * 2048 + col_base, warp_id, lane);
    }
    pdl_wait_primary();

    for (int i = tid; i < B * 256; i += 128) {
        s_low[i >> 8][i & 255] = __float2half_rn(silu_f(x_low[i] * 0.25f));
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float acc[4];
        nvfp4_tc_accum_v17_sm120(st[s], &s_low[0][0], 272, 256, B, warp_id, lane, acc);
        tc_tile_stash_v17_sm120(s_red[s], acc, tid);
    }
    __syncthreads();
    pdl_launch_dependents();

    const int l = tid >> 2;
    const int j = tid & 3;
    const int tok = ((l & 3) << 1) | (j & 1);
    const int col = col_base + (l >> 2) + ((j >> 1) << 3);
    if (tok < B) {
        float contrib = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float gate = sigmoid_f(tc_tile_sum_v17_sm120(s_red[s], l, j) * tensor_scale);
            contrib = fmaf(gate, normed[(size_t)tok * 8192 + s * 2048 + col], contrib);
        }
        const float val = contrib * 0.25f;
        const size_t idx = (size_t)tok * 2048 + col;
        out[idx] = val;
        if (out_fp16 != nullptr) {
            out_fp16[idx] = __float2half_rn(val);
        }
    }
}

// FP32 pair -> BF16x2 bits of hi = bf16(x) and lo = bf16(x - hi) (low half = lower k), so
// W . x = W . hi + W . lo keeps ~16 mantissa bits of x on the BF16 Tensor Core.
__device__ __forceinline__ void bf16_hi_lo_bits_v18_sm120(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat162_raw h = __floats2bfloat162_rn(x0, x1);
    const float h0 = __uint_as_float(static_cast<uint32_t>(h.x) << 16);
    const float h1 = __uint_as_float(static_cast<uint32_t>(h.y) << 16);
    const __nv_bfloat162_raw r = __floats2bfloat162_rn(x0 - h0, x1 - h1);
    hi = static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
    lo = static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

// 3. Router [256, K] BF16 + shared expert gate / up [N_sh, K] NVFP4 + shared scalar gate:
//   - Blocks [0, 16): 16 router rows on `m16n8k16 .bf16`; lane t loads W[row][64c + 16t .. +16)
//     (two 16-byte loads per row), MMA j uses k 16t + 4j .. +3 against hi / lo BF16 halves of x_f32.
//   - Blocks [16, 16 + N_sh / 16): 16 shared rows of gate and up through the NVFP4 helper on x_fp16,
//     sh_mid = silu(g * sh_gate_ts) * (u * sh_up_ts).
//   - Block 16 + N_sh / 16: sh_gate_scalar[b] = sigmoid(sh_gate_w . x_f32[b]) once per token.
// Grid: (16 + (N_sh + 15) / 16 + 1, 1, 1), Block: (128, 1, 1). N_sh % 16 == 0, K % 64 == 0.
extern "C" __global__ __launch_bounds__(128, 4) void fused_router_and_shared_gate_up_tc_b8_v18_sm120(
    const __nv_bfloat16* __restrict__ W_router_bf16, // [256, K] bf16
    const uint8_t* __restrict__ W_sh_gate_u8,        // [N_sh, K/2] packed NVFP4
    const uint8_t* __restrict__ W_sh_gate_sc,        // [N_sh, K/16] FP8 E4M3
    float sh_gate_ts,
    const uint8_t* __restrict__ W_sh_up_u8,          // [N_sh, K/2] packed NVFP4
    const uint8_t* __restrict__ W_sh_up_sc,          // [N_sh, K/16] FP8 E4M3
    float sh_up_ts,
    const __nv_bfloat16* __restrict__ sh_gate_w,     // [K] bf16
    const float* __restrict__ x_f32,                 // [B, K] f32
    const __half* __restrict__ x_fp16,               // [B, K] f16
    float* __restrict__ router_logits,               // [B, 256] f32
    float* __restrict__ sh_mid,                      // [B, N_sh] f32
    float* __restrict__ sh_gate_scalar,              // [B] f32
    int N_sh,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int sh_blocks = (N_sh + 15) >> 4;
    if (blk > 16 + sh_blocks || B < 1 || B > 8) return;

    __shared__ __align__(16) float s_red[2][4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (blk == 16 + sh_blocks) {
        __shared__ float s_g[8][4];
        pdl_wait_primary();
        for (int b = 0; b < B; ++b) {
            float gdot = 0.0f;
            for (int i = tid; i < (K >> 4); i += 128) {
                const uint4 graw0 = reinterpret_cast<const uint4*>(sh_gate_w)[i * 2];
                const uint4 graw1 = reinterpret_cast<const uint4*>(sh_gate_w)[i * 2 + 1];
                const float4* xp = reinterpret_cast<const float4*>(x_f32 + (size_t)b * K + (i << 4));
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 gr = (h == 0) ? graw0 : graw1;
                    const float4 xa = xp[2 * h];
                    const float4 xc = xp[2 * h + 1];
                    const float2 g0 = bf16x2_bits_to_f2_v15_sm120(gr.x);
                    const float2 g1 = bf16x2_bits_to_f2_v15_sm120(gr.y);
                    const float2 g2 = bf16x2_bits_to_f2_v15_sm120(gr.z);
                    const float2 g3 = bf16x2_bits_to_f2_v15_sm120(gr.w);
                    gdot = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, gdot))));
                    gdot = fmaf(g2.x, xc.x, fmaf(g2.y, xc.y, fmaf(g3.x, xc.z, fmaf(g3.y, xc.w, gdot))));
                }
            }
            const float wg = warp_reduce_sum(gdot);
            if (lane == 0) s_g[b][warp_id] = wg;
        }
        __syncthreads();
        if (tid < B) {
            sh_gate_scalar[tid] = sigmoid_f(((s_g[tid][0] + s_g[tid][1]) + s_g[tid][2]) + s_g[tid][3]);
        }
        pdl_launch_dependents();
        return;
    }

    if (blk >= 16) {
        const int row_base = (blk - 16) * 16;
        Nvfp4TcStreamV17Sm120 sg = nvfp4_tc_begin_v17_sm120(W_sh_gate_u8, W_sh_gate_sc, N_sh, K, row_base, warp_id, lane);
        Nvfp4TcStreamV17Sm120 su = nvfp4_tc_begin_v17_sm120(W_sh_up_u8, W_sh_up_sc, N_sh, K, row_base, warp_id, lane);
        pdl_wait_primary();
        float acc[4];
        nvfp4_tc_accum_v17_sm120(sg, x_fp16, K, K, B, warp_id, lane, acc);
        tc_tile_stash_v17_sm120(s_red[0], acc, tid);
        nvfp4_tc_accum_v17_sm120(su, x_fp16, K, K, B, warp_id, lane, acc);
        tc_tile_stash_v17_sm120(s_red[1], acc, tid);
        __syncthreads();
        pdl_launch_dependents();
        const int l = tid >> 2;
        const int j = tid & 3;
        const int col = ((l & 3) << 1) | (j & 1);
        const int row = row_base + (l >> 2) + ((j >> 1) << 3);
        if (col < B && row < N_sh) {
            const float g = tc_tile_sum_v17_sm120(s_red[0], l, j) * sh_gate_ts;
            const float u = tc_tile_sum_v17_sm120(s_red[1], l, j) * sh_up_ts;
            sh_mid[(size_t)col * N_sh + row] = silu_f(g) * u;
        }
        return;
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = blk * 16;
    const __nv_bfloat16* w_lo = W_router_bf16 + (size_t)(row_base + g) * K + (t << 4);
    const __nv_bfloat16* w_hi = W_router_bf16 + (size_t)(row_base + g + 8) * K + (t << 4);
    const bool tok = g < B;
    const float* xg = x_f32 + (size_t)(tok ? g : 0) * K + (t << 4);
    const int n_chunks = K >> 6;

    uint4 wl0 = make_uint4(0u, 0u, 0u, 0u), wl1 = wl0, wh0 = wl0, wh1 = wl0;
    if (warp_id < n_chunks) {
        wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6)));
        wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6)) + 1);
        wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6)));
        wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6)) + 1);
    }
    pdl_wait_primary();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        if (c + 4 < n_chunks) {
            wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6)));
            wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6)) + 1);
            wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6)));
            wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6)) + 1);
        }
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const float4 xv = tok ? reinterpret_cast<const float4*>(xg + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
            bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, b0_hi, b0_lo);
            bf16_hi_lo_bits_v18_sm120(xv.z, xv.w, b1_hi, b1_lo);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc);
        }
    }
    pdl_launch_dependents();
    tc_tile_store_f32_v17_sm120(s_red[0], acc, router_logits, 1.0f, 256, B, row_base, tid);
}

// 4. Top-8 router + gated shared-expert down_proj: identical to `fused_top8_and_shared_down_v17_sm120`
//    except the shared blocks read the precomputed sh_gate_scalar[b] (32 bytes) instead of
//    recomputing sigmoid(gate_w . x_in) from 8 KiB of gate_w plus x_in in each of the 128 blocks.
// Grid: (B + 128, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_top8_and_shared_down_v18_sm120(
    const float* __restrict__ router_logits,  // [B, 256]
    int32_t* __restrict__ topk_ids,           // [B, 8]
    float* __restrict__ topk_weights,         // [B, 8]
    const uint8_t* __restrict__ down_u8,      // [2048, 256] packed NVFP4 (K = 512)
    const uint8_t* __restrict__ down_sc,      // [2048, 32] FP8 E4M3
    float down_ts,
    const float* __restrict__ sh_gate_scalar, // [B]
    const float* __restrict__ sh_mid,         // [B, 512]
    float* __restrict__ shared_out,           // [B, 2048]
    int B
) {
    if (B < 1 || B > 8) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __half s_mid[8][528];
    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ float s_wred[8][4];
    __shared__ float s_wmax[8][4];
    __shared__ float s_eff[8];
    __shared__ float s_inv[8];
    __shared__ float s_wv[4];
    __shared__ int32_t s_wi[4];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];
    __shared__ int32_t s_win_i;
    __shared__ float s_max;
    __shared__ float s_inv_sum;

    if (static_cast<int>(blockIdx.x) < B) {
        pdl_wait_primary();
        const int tok = blockIdx.x;
        const float v0 = router_logits[(size_t)tok * 256 + tid];
        const float v1 = router_logits[(size_t)tok * 256 + tid + 128];
        const float wmax = warp_reduce_max_sm120(fmaxf(v0, v1));
        if (lane == 0) s_wred[0][warp_id] = wmax;
        __syncthreads();
        if (tid == 0) s_max = fmaxf(fmaxf(s_wred[0][0], s_wred[0][1]), fmaxf(s_wred[0][2], s_wred[0][3]));
        __syncthreads();

        const float p0 = __expf(v0 - s_max);
        const float p1 = __expf(v1 - s_max);
        const float wsum = warp_reduce_sum(p0 + p1);
        if (lane == 0) s_wred[0][warp_id] = wsum;
        __syncthreads();
        if (tid == 0) {
            s_inv_sum = 1.0f / fmaxf(((s_wred[0][0] + s_wred[0][1]) + s_wred[0][2]) + s_wred[0][3], 1e-12f);
        }
        __syncthreads();

        float prob0 = p0 * s_inv_sum;
        float prob1 = p1 * s_inv_sum;
        #pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            float bv = prob0;
            int32_t bi = tid;
            argmax_update_sm120(bv, bi, prob1, tid + 128);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                float wv = s_wv[0];
                int32_t wi = s_wi[0];
                #pragma unroll
                for (int w = 1; w < 4; ++w) argmax_update_sm120(wv, wi, s_wv[w], s_wi[w]);
                s_sel_v[k] = wv;
                s_sel_i[k] = wi;
                s_win_i = wi;
            }
            __syncthreads();
            if (s_win_i == tid) prob0 = -2.0f;
            if (s_win_i == tid + 128) prob1 = -2.0f;
        }

        if (tid < 32) {
            const float my_v = (tid < 8) ? s_sel_v[tid] : 0.0f;
            float norm_sum = my_v;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
            }
            if (tid < 8) {
                const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
                topk_ids[(size_t)tok * 8 + tid] = s_sel_i[tid];
                topk_weights[(size_t)tok * 8 + tid] = my_v * inv;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const int row_base = (static_cast<int>(blockIdx.x) - B) * 16;
    if (row_base >= 2048) return;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(down_u8, down_sc, 2048, 512, row_base, warp_id, lane);

    pdl_wait_primary();

    // Per token: max|sh_mid| (4 per thread), warp-reduced.
    for (int b = 0; b < B; ++b) {
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const float wm = warp_reduce_max_sm120(fmaxf(fmaxf(fabsf(m.x), fabsf(m.y)), fmaxf(fabsf(m.z), fabsf(m.w))));
        if (lane == 0) s_wmax[b][warp_id] = wm;
    }
    __syncthreads();

    if (tid < B) {
        const float max_m = fmaxf(fmaxf(s_wmax[tid][0], s_wmax[tid][1]), fmaxf(s_wmax[tid][2], s_wmax[tid][3]));
        const float mid_sc = (max_m > 16384.0f) ? (max_m * (1.0f / 16384.0f)) : 1.0f;
        s_inv[tid] = (max_m > 16384.0f) ? (16384.0f / max_m) : 1.0f;
        s_eff[tid] = sh_gate_scalar[tid] * down_ts * mid_sc;
    }
    __syncthreads();

    for (int b = 0; b < B; ++b) {
        const float inv = s_inv[b];
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const __half2_raw h01 = __floats2half2_rn(m.x * inv, m.y * inv);
        const __half2_raw h23 = __floats2half2_rn(m.z * inv, m.w * inv);
        *reinterpret_cast<uint2*>(&s_mid[b][tid << 2]) = make_uint2(
            static_cast<uint32_t>(h01.x) | (static_cast<uint32_t>(h01.y) << 16),
            static_cast<uint32_t>(h23.x) | (static_cast<uint32_t>(h23.y) << 16)
        );
    }
    __syncthreads();

    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, &s_mid[0][0], 528, 512, B, warp_id, lane, acc);
    pdl_launch_dependents();

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    if (col < B) {
        const int row = row_base + (l >> 2) + ((j >> 1) << 3);
        shared_out[(size_t)col * 2048 + row] = tc_tile_sum_v17_sm120(s_red, l, j) * s_eff[col];
    }
}

// 5. DFlash2 BF16 x BF16 Tensor Core GEMV (same ABI and semantics as dflash2_gemv_bf16_b8_v15_sm120):
//    in chunk c, lane t loads W[row][64c + 16t .. +16) (two 16-byte loads per row) and
//    X[g][64c + 16t .. +16); MMA j uses BF16 pairs 2j (a0 / a1, b0) and 2j + 1 (a2 / a3, b1), i.e.
//    k 16t + 4j .. +3. FP32 accumulation across all K, 4 warp tiles summed in SMEM, stored as
//    BF16 (`Y += val` in FP32 first when add_residual).
// Grid: ((N + 15) / 16, 1, 1), Block: (128, 1, 1). N % 16 == 0, K % 64 == 0, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gemv_bf16_tc_b8_v18_sm120(
    const __nv_bfloat16* __restrict__ W, // [N, K] BF16
    const __nv_bfloat16* __restrict__ X, // [B, K] BF16
    __nv_bfloat16* __restrict__ Y,       // [B, N] BF16
    int N,
    int K,
    int B,
    int add_residual
) {
    __shared__ __align__(16) float s_red[4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N || B < 1 || B > 8) return;

    const __nv_bfloat16* w_lo = W + (size_t)min(row_base + g, N - 1) * K;
    const __nv_bfloat16* w_hi = W + (size_t)min(row_base + g + 8, N - 1) * K;
    const bool tok = g < B;
    const __nv_bfloat16* xg = X + (size_t)(tok ? g : 0) * K;
    const int n_chunks = K >> 6;

    uint4 wl0 = make_uint4(0u, 0u, 0u, 0u), wl1 = wl0, wh0 = wl0, wh1 = wl0;
    if (warp_id < n_chunks) {
        const uint4* pl = reinterpret_cast<const uint4*>(w_lo + (warp_id << 6) + (t << 4));
        const uint4* ph = reinterpret_cast<const uint4*>(w_hi + (warp_id << 6) + (t << 4));
        wl0 = ld_cs_u4_sm120(pl);
        wl1 = ld_cs_u4_sm120(pl + 1);
        wh0 = ld_cs_u4_sm120(ph);
        wh1 = ld_cs_u4_sm120(ph + 1);
    }

    pdl_wait_primary();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        if (c + 4 < n_chunks) {
            const uint4* pl = reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6) + (t << 4));
            const uint4* ph = reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6) + (t << 4));
            wl0 = ld_cs_u4_sm120(pl);
            wl1 = ld_cs_u4_sm120(pl + 1);
            wh0 = ld_cs_u4_sm120(ph);
            wh1 = ld_cs_u4_sm120(ph + 1);
        }
        uint4 xa = make_uint4(0u, 0u, 0u, 0u);
        uint4 xb = make_uint4(0u, 0u, 0u, 0u);
        if (tok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xg + (c << 6) + (t << 4));
            xa = xp[0];
            xb = xp[1];
        }
        const uint32_t xq[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mma_m16n8k16_bf16_v17_sm120(lq[2 * j], hq[2 * j], lq[2 * j + 1], hq[2 * j + 1], xq[2 * j], xq[2 * j + 1], acc);
        }
    }
    pdl_launch_dependents();

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (col < B && row < N) {
        const float val = tc_tile_sum_v17_sm120(s_red, l, j);
        const size_t o = (size_t)col * N + row;
        Y[o] = add_residual ? __float2bfloat16(__bfloat162float(Y[o]) + val) : __float2bfloat16(val);
    }
}

// 6. lm_head Stage-1 Top-K on m16n8k16 (B = 1..8, top_k <= 32): persistent blocks walk 16-row
//    tiles t = blockIdx.x, + gridDim.x, ...; the 4 warps split K, the tile is summed in SMEM
//    (double-buffered: one barrier per tile) and warp w keeps the register Top-K of tokens w and
//    w + 4 (lane i = entry i, as in warp_topk_insert_sm120). The next tile's first chunk is issued
//    before the current tile's reduction, so the weight stream never waits on Top-K bookkeeping.

// Stream for two arbitrary weight rows r_lo / r_hi (the shortlist's gathered vocab ids).
template <bool kEvictLast>
__device__ __forceinline__ Nvfp4TcStreamV17Sm120 nvfp4_tc_begin_rows_v18_sm120(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_scale,
    int K, int r_lo, int r_hi, int warp_id, int lane
) {
    const int t = lane & 3;
    Nvfp4TcStreamV17Sm120 s;
    s.w_lo = reinterpret_cast<const uint32_t*>(W_u8 + (size_t)r_lo * (size_t)(K >> 1)) + t;
    s.w_hi = reinterpret_cast<const uint32_t*>(W_u8 + (size_t)r_hi * (size_t)(K >> 1)) + t;
    s.s_lo = reinterpret_cast<const uint32_t*>(W_scale + (size_t)r_lo * (size_t)(K >> 4));
    s.s_hi = reinterpret_cast<const uint32_t*>(W_scale + (size_t)r_hi * (size_t)(K >> 4));
    if (warp_id < (K >> 6)) {
        nvfp4_tc_load_chunk_v17_sm120<kEvictLast>(s, warp_id);
    } else {
        s.lo0 = s.lo1 = s.hi0 = s.hi1 = s.slo = s.shi = 0u;
    }
    return s;
}

// Shortlist tile starting at entry idx_base: rows shortlist_ids[min(idx_base + g (+ 8), len - 1)].
__device__ __forceinline__ Nvfp4TcStreamV17Sm120 lmhead_shortlist_begin_v18_sm120(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_scale,
    const int32_t* __restrict__ shortlist_ids, int shortlist_len, int K, int idx_base, int warp_id, int lane
) {
    const int g = lane >> 2;
    const int r_lo = shortlist_ids[min(idx_base + g, shortlist_len - 1)];
    const int r_hi = shortlist_ids[min(idx_base + g + 8, shortlist_len - 1)];
    return nvfp4_tc_begin_rows_v18_sm120<true>(W_u8, W_scale, K, r_lo, r_hi, warp_id, lane);
}

// Tile element (row r, token tok) of a stashed [16 x 8] tile.
__device__ __forceinline__ float tc_tile_at_v18_sm120(const float (&s_red)[4][32][4], int r, int tok) {
    return tc_tile_sum_v17_sm120(s_red, ((r & 7) << 2) | (tok >> 1), ((r >> 3) << 1) | (tok & 1));
}

// Inserts one tile's candidates (lane i < 16 holds entry i: val, id, valid) into the warp's
// register Top-K. eff_k == 1: 16-lane argmax (lowest id on ties) merged into lane 0. Otherwise
// only lanes whose val beats cur_min (or all valid lanes while filling) are visited, in lane order.
__device__ __forceinline__ void lmhead_tile_topk_v18_sm120(
    float val, int32_t id, bool valid, int eff_k, int lane,
    float& tk_v, int32_t& tk_i, float& cur_min, int& fill_cnt
) {
    if (eff_k == 1) {
        float bv = valid ? val : -__int_as_float(0x7f800000);
        int32_t bi = valid ? id : 0x7fffffff;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            argmax_update_sm120(bv, bi, ov, oi);
        }
        if (lane == 0) argmax_update_sm120(tk_v, tk_i, bv, bi);
        return;
    }
    uint32_t mask = __ballot_sync(0xffffffffu, valid && (fill_cnt < eff_k || val > cur_min));
    while (mask != 0u) {
        const int src = __ffs(mask) - 1;
        mask &= mask - 1u;
        const float cv = __shfl_sync(0xffffffffu, val, src);
        const int32_t ci = __shfl_sync(0xffffffffu, id, src);
        warp_topk_insert_sm120(cv, ci, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
        if (fill_cnt == eff_k) mask &= __ballot_sync(0xffffffffu, val > cur_min);
    }
}

// Sorts the warp's Top-K descending (ties: lowest id) and writes partial_vals / partial_ids
// [b, blockIdx.x, 0..top_k) with empty slots -inf / -1 (the layout topk_reduce consumes).
__device__ __forceinline__ void lmhead_write_topk_v18_sm120(
    float tk_v, int32_t tk_i, int eff_k, int top_k, int lane, int b,
    float* __restrict__ partial_vals, int32_t* __restrict__ partial_ids
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    float my_v = (lane < eff_k) ? tk_v : neg_inf;
    int32_t my_i = (lane < eff_k) ? tk_i : 0x7fffffff;
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) != 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > my_v) || (ov == my_v && oi < my_i);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != my_v || oi != my_i))) {
                my_v = ov;
                my_i = oi;
            }
        }
    }
    const size_t base = ((size_t)b * gridDim.x + blockIdx.x) * (size_t)top_k;
    for (int r = lane; r < top_k; r += 32) {
        const bool live = r < eff_k;
        partial_vals[base + r] = live ? my_v : neg_inf;
        partial_ids[base + r] = (!live || my_i == 0x7fffffff) ? -1 : my_i;
    }
}

// 6a. Full-vocab lm_head (same ABI and partial layout as gemv_nvfp4_lmhead_topk_batched_sm120).
// Grid: (510, 1, 1), Block: (128, 1, 1). N % 16 == 0, K % 64 == 0.
extern "C" __global__ __launch_bounds__(128, 4) void gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,     // [B, K]
    int N,                                 // vocab_size (e.g. 248320)
    int K,                                 // hidden_size (e.g. 2048)
    int B,                                 // 1..=8
    int top_k,                             // 1..=32
    float* __restrict__ partial_vals,      // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids      // [B, gridDim.x, top_k]
) {
    if (B < 1 || B > 8 || N <= 0 || top_k <= 0) return;
    __shared__ __align__(16) float s_red[2][4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    int tile = blockIdx.x;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(W_u8, W_scale, N, K, tile * 16, warp_id, lane);
    pdl_wait_primary();
    pdl_launch_dependents();

    float tk_v0 = neg_inf, tk_v1 = neg_inf, cm0 = neg_inf, cm1 = neg_inf;
    int32_t tk_i0 = 0x7fffffff, tk_i1 = 0x7fffffff;
    int fc0 = 0, fc1 = 0;
    const int b0 = warp_id;
    const int b1 = warp_id + 4;
    int buf = 0;
    for (; tile * 16 < N; tile += gridDim.x) {
        float acc[4];
        nvfp4_tc_accum_v17_sm120(st, X_fp16, K, K, B, warp_id, lane, acc);
        const int next = tile + gridDim.x;
        if (next * 16 < N) st = nvfp4_tc_begin_v17_sm120(W_u8, W_scale, N, K, next * 16, warp_id, lane);
        tc_tile_stash_v17_sm120(s_red[buf], acc, tid);
        __syncthreads();
        const int r = lane & 15;
        const int row = tile * 16 + r;
        const bool valid = lane < 16 && row < N;
        if (b0 < B) {
            const float val = tc_tile_at_v18_sm120(s_red[buf], r, b0) * tensor_scale;
            lmhead_tile_topk_v18_sm120(val, row, valid, eff_k, lane, tk_v0, tk_i0, cm0, fc0);
        }
        if (b1 < B) {
            const float val = tc_tile_at_v18_sm120(s_red[buf], r, b1) * tensor_scale;
            lmhead_tile_topk_v18_sm120(val, row, valid, eff_k, lane, tk_v1, tk_i1, cm1, fc1);
        }
        buf ^= 1;
    }
    if (b0 < B) lmhead_write_topk_v18_sm120(tk_v0, tk_i0, eff_k, top_k, lane, b0, partial_vals, partial_ids);
    if (b1 < B) lmhead_write_topk_v18_sm120(tk_v1, tk_i1, eff_k, top_k, lane, b1, partial_vals, partial_ids);
}

// 6b. 32K shortlist lm_head (same ABI and partial layout as gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120):
//     16-entry tiles of shortlist_ids (static, uploaded at load, so read before the PDL wait),
//     weights streamed with L2::evict_last so the shortlist rows stay L2-resident across rounds.
// Grid: (170, 1, 1), Block: (128, 1, 1). K % 64 == 0.
extern "C" __global__ __launch_bounds__(128, 4) void gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,          // [B, K]
    const int32_t* __restrict__ shortlist_ids,  // [shortlist_len] global vocab ids
    int shortlist_len,
    int K,
    int B,                                      // 1..=8
    int top_k,                                  // 1..=32
    float* __restrict__ partial_vals,           // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids           // [B, gridDim.x, top_k]
) {
    if (B < 1 || B > 8 || shortlist_len <= 0 || top_k <= 0) return;
    __shared__ __align__(16) float s_red[2][4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    int tile = blockIdx.x;
    Nvfp4TcStreamV17Sm120 st = lmhead_shortlist_begin_v18_sm120(
        W_u8, W_scale, shortlist_ids, shortlist_len, K, tile * 16, warp_id, lane
    );
    pdl_wait_primary();
    pdl_launch_dependents();

    float tk_v0 = neg_inf, tk_v1 = neg_inf, cm0 = neg_inf, cm1 = neg_inf;
    int32_t tk_i0 = 0x7fffffff, tk_i1 = 0x7fffffff;
    int fc0 = 0, fc1 = 0;
    const int b0 = warp_id;
    const int b1 = warp_id + 4;
    int buf = 0;
    for (; tile * 16 < shortlist_len; tile += gridDim.x) {
        float acc[4];
        nvfp4_tc_accum_v17_sm120<true>(st, X_fp16, K, K, B, warp_id, lane, acc);
        const int idx = tile * 16 + (lane & 15);
        const bool valid = lane < 16 && idx < shortlist_len;
        const int32_t row = shortlist_ids[min(idx, shortlist_len - 1)];
        const int next = tile + gridDim.x;
        if (next * 16 < shortlist_len) {
            st = lmhead_shortlist_begin_v18_sm120(W_u8, W_scale, shortlist_ids, shortlist_len, K, next * 16, warp_id, lane);
        }
        tc_tile_stash_v17_sm120(s_red[buf], acc, tid);
        __syncthreads();
        const int r = lane & 15;
        if (b0 < B) {
            const float val = tc_tile_at_v18_sm120(s_red[buf], r, b0) * tensor_scale;
            lmhead_tile_topk_v18_sm120(val, row, valid, eff_k, lane, tk_v0, tk_i0, cm0, fc0);
        }
        if (b1 < B) {
            const float val = tc_tile_at_v18_sm120(s_red[buf], r, b1) * tensor_scale;
            lmhead_tile_topk_v18_sm120(val, row, valid, eff_k, lane, tk_v1, tk_i1, cm1, fc1);
        }
        buf ^= 1;
    }
    if (b0 < B) lmhead_write_topk_v18_sm120(tk_v0, tk_i0, eff_k, top_k, lane, b0, partial_vals, partial_ids);
    if (b1 < B) lmhead_write_topk_v18_sm120(tk_v1, tk_i1, eff_k, top_k, lane, b1, partial_vals, partial_ids);
}

// ============================================================================
// V19 (Wave 9A): MoE launch fusion (router + expert groups, atomic down_proj into the pre-seeded
// shared output), GDN a / b on the BF16 hi/lo Tensor Core path, lm_head stochastic Top-K with a
// parallel per-token warp merge, and DFlash2 NVFP4 Tensor Core linears + fused conv / RMSNorm.
// CPU references: `fused_ops::fused_top8_groups_and_shared_down_v19_ref`,
// `fused_ops::moe_nvfp4_down_atomic_v19_ref`, `fused_ops::fused_gdn_in_proj_4way_conv_tc_b8_v19_ref`,
// `fused_ops::gemv_nvfp4_lmhead_topk_fast_v19_ref`, `fused_ops::dflash2_gemv_nvfp4_tc_b8_v19_ref`,
// `fused_ops::dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_ref`,
// `fused_ops::dflash2_grouped_conv_rmsnorm_v19_ref`.
// ============================================================================

// 1. Top-8 router + expert-group map + gated shared-expert down_proj in ONE launch:
//    - Block 0: for tok = 0..B-1 the exact softmax / 8-step argmax (lowest index on ties) /
//      renormalisation of `fused_top8_and_shared_down_v18_sm120`, ids also stashed in SMEM; then
//      the rank arithmetic of `moe_build_expert_groups_v13_sm120` over those 8 * B SMEM ids.
//    - Blocks 1..128: the V18 m16n8k16 shared down tile of rows (blockIdx.x - 1) * 16 .. +16,
//      written straight into block_out (the moe_nvfp4_down_atomic_v19_sm120 accumulator).
// Grid: (129, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_top8_groups_and_shared_down_v19_sm120(
    const float* __restrict__ router_logits,   // [B, 256]
    int32_t* __restrict__ topk_ids,            // [B, 8]
    float* __restrict__ topk_weights,          // [B, 8]
    int32_t* __restrict__ num_active_out,      // [1]
    int32_t* __restrict__ active_experts,      // [128] (-1 padded)
    int32_t* __restrict__ group_offsets,       // [129] (total padded)
    int32_t* __restrict__ group_entries,       // [128] (-1 padded)
    const uint8_t* __restrict__ down_u8,       // [2048, 256] packed NVFP4 (K = 512)
    const uint8_t* __restrict__ down_sc,       // [2048, 32] FP8 E4M3
    float down_ts,
    const float* __restrict__ sh_gate_scalar,  // [B] precomputed sigmoid(gate_w . x_in)
    const float* __restrict__ sh_mid,          // [B, 512]
    float* __restrict__ block_out,             // [B, 2048]
    int B                                      // 1 <= B <= 8
) {
    if (B < 1 || B > 8) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __half s_mid[8][528];
    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ float s_wred[4];
    __shared__ float s_wmax[8][4];
    __shared__ float s_eff[8];
    __shared__ float s_inv[8];
    __shared__ float s_wv[4];
    __shared__ int32_t s_wi[4];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];
    __shared__ int32_t s_ids[128];
    __shared__ int32_t s_first[128];
    __shared__ int32_t s_win_i;
    __shared__ float s_max;
    __shared__ float s_inv_sum;

    if (blockIdx.x == 0) {
        pdl_wait_primary();
        #pragma unroll 1
        for (int tok = 0; tok < B; ++tok) {
            const float v0 = router_logits[(size_t)tok * 256 + tid];
            const float v1 = router_logits[(size_t)tok * 256 + tid + 128];
            const float wmax = warp_reduce_max_sm120(fmaxf(v0, v1));
            if (lane == 0) s_wred[warp_id] = wmax;
            __syncthreads();
            if (tid == 0) s_max = fmaxf(fmaxf(s_wred[0], s_wred[1]), fmaxf(s_wred[2], s_wred[3]));
            __syncthreads();

            const float p0 = __expf(v0 - s_max);
            const float p1 = __expf(v1 - s_max);
            const float wsum = warp_reduce_sum(p0 + p1);
            if (lane == 0) s_wred[warp_id] = wsum;
            __syncthreads();
            if (tid == 0) {
                s_inv_sum = 1.0f / fmaxf(((s_wred[0] + s_wred[1]) + s_wred[2]) + s_wred[3], 1e-12f);
            }
            __syncthreads();

            float prob0 = p0 * s_inv_sum;
            float prob1 = p1 * s_inv_sum;
            #pragma unroll 1
            for (int k = 0; k < 8; ++k) {
                float bv = prob0;
                int32_t bi = tid;
                argmax_update_sm120(bv, bi, prob1, tid + 128);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                    argmax_update_sm120(bv, bi, ov, oi);
                }
                if (lane == 0) {
                    s_wv[warp_id] = bv;
                    s_wi[warp_id] = bi;
                }
                __syncthreads();
                if (tid == 0) {
                    float wv = s_wv[0];
                    int32_t wi = s_wi[0];
                    #pragma unroll
                    for (int w = 1; w < 4; ++w) argmax_update_sm120(wv, wi, s_wv[w], s_wi[w]);
                    s_sel_v[k] = wv;
                    s_sel_i[k] = wi;
                    s_win_i = wi;
                }
                __syncthreads();
                if (s_win_i == tid) prob0 = -2.0f;
                if (s_win_i == tid + 128) prob1 = -2.0f;
            }

            if (tid < 32) {
                const float my_v = (tid < 8) ? s_sel_v[tid] : 0.0f;
                float norm_sum = my_v;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
                }
                if (tid < 8) {
                    const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
                    topk_ids[(size_t)tok * 8 + tid] = s_sel_i[tid];
                    topk_weights[(size_t)tok * 8 + tid] = my_v * inv;
                    s_ids[tok * 8 + tid] = s_sel_i[tid];
                }
            }
        }

        // moe_build_expert_groups_v13_sm120 on the SMEM ids (thread i owns entry i).
        const int i = tid;
        const int total = B * 8;
        if (i >= total) s_ids[i] = 0x7fffffff;
        __syncthreads();
        const int32_t e = s_ids[i];

        int rank = 0;
        int before = 0;
        for (int j = 0; j < total; ++j) {
            const int32_t o = s_ids[j];
            rank += (j < i && o == e) ? 1 : 0;
            before += (o < e) ? 1 : 0;
        }
        const bool first = (i < total) && (rank == 0);
        s_first[i] = first ? 1 : 0;
        const int n_act = __syncthreads_count(first);

        int gidx = 0;
        for (int j = 0; j < total; ++j) {
            gidx += (s_first[j] != 0 && s_ids[j] < e) ? 1 : 0;
        }

        if (i < total) {
            group_entries[before + rank] = i;
            if (first) {
                active_experts[gidx] = e;
                group_offsets[gidx] = before;
            }
        } else {
            group_entries[i] = -1;
        }
        if (i >= n_act) {
            active_experts[i] = -1;
            group_offsets[i] = total;
        }
        if (i == 0) {
            group_offsets[128] = total;
            num_active_out[0] = n_act;
        }
        pdl_launch_dependents();
        return;
    }

    const int row_base = (static_cast<int>(blockIdx.x) - 1) * 16;
    if (row_base >= 2048) return;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(down_u8, down_sc, 2048, 512, row_base, warp_id, lane);

    pdl_wait_primary();

    for (int b = 0; b < B; ++b) {
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const float wm = warp_reduce_max_sm120(fmaxf(fmaxf(fabsf(m.x), fabsf(m.y)), fmaxf(fabsf(m.z), fabsf(m.w))));
        if (lane == 0) s_wmax[b][warp_id] = wm;
    }
    __syncthreads();

    if (tid < B) {
        const float max_m = fmaxf(fmaxf(s_wmax[tid][0], s_wmax[tid][1]), fmaxf(s_wmax[tid][2], s_wmax[tid][3]));
        const float mid_sc = (max_m > 16384.0f) ? (max_m * (1.0f / 16384.0f)) : 1.0f;
        s_inv[tid] = (max_m > 16384.0f) ? (16384.0f / max_m) : 1.0f;
        s_eff[tid] = sh_gate_scalar[tid] * down_ts * mid_sc;
    }
    __syncthreads();

    for (int b = 0; b < B; ++b) {
        const float inv = s_inv[b];
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const __half2_raw h01 = __floats2half2_rn(m.x * inv, m.y * inv);
        const __half2_raw h23 = __floats2half2_rn(m.z * inv, m.w * inv);
        *reinterpret_cast<uint2*>(&s_mid[b][tid << 2]) = make_uint2(
            static_cast<uint32_t>(h01.x) | (static_cast<uint32_t>(h01.y) << 16),
            static_cast<uint32_t>(h23.x) | (static_cast<uint32_t>(h23.y) << 16)
        );
    }
    __syncthreads();

    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, &s_mid[0][0], 528, 512, B, warp_id, lane, acc);
    pdl_launch_dependents();

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    if (col < B) {
        const int row = row_base + (l >> 2) + ((j >> 1) << 3);
        block_out[(size_t)col * 2048 + row] = tc_tile_sum_v17_sm120(s_red, l, j) * s_eff[col];
    }
}

// 2. Expert-major NVFP4 MoE down_proj accumulated atomically into block_out (pre-seeded with the
//    gated shared-expert output by fused_top8_groups_and_shared_down_v19_sm120), replacing the
//    BF16 slot_out round trip and moe_reduce_8slots_shared_bf16_v16_sm120. Each warp owns rows
//    row0 = blockIdx.x * 16 + 2 * warp and row0 + 1: mid_in_bf[ent] is loaded once per entry and
//    feeds both rows through the BF16x2 chain of moe_nvfp4_down_reduce_bf16slot_v16_sm120.
// Grid: (128, min(8 * B, 128), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_atomic_v19_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const float* __restrict__ topk_weights,     // [B, 8]
    const __nv_bfloat16* __restrict__ mid_in_bf,// [B, 8, 512]
    float* __restrict__ block_out               // [B, 2048] f32 (pre-seeded with shared_out)
) {
    const int g = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 16 + (warp_id << 1);

    pdl_wait_primary();
    if (g >= num_active[0] || row0 >= 2048) return;

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    const size_t row_off = (size_t)e * 2048 + row0;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(down_u8 + row_off * 256) + (lane << 1);
    const uint32_t wlo0 = ld_cs_u32_sm120(w32);
    const uint32_t whi0 = ld_cs_u32_sm120(w32 + 1);
    const uint32_t wlo1 = ld_cs_u32_sm120(w32 + 64);
    const uint32_t whi1 = ld_cs_u32_sm120(w32 + 65);
    const float sc0 = fp8x2_to_f2(static_cast<uint16_t>(__ldg(down_sc + row_off * 32 + lane))).x;
    const float sc1 = fp8x2_to_f2(static_cast<uint16_t>(__ldg(down_sc + row_off * 32 + 32 + lane))).x;
    const float dts = down_ts[e];
    pdl_launch_dependents();

    for (int i = beg; i < end; ++i) {
        const int ent = group_entries[i];
        const uint4* mh = reinterpret_cast<const uint4*>(mid_in_bf + (size_t)ent * 512) + (lane << 1);
        const uint4 mr0 = mh[0];
        const uint4 mr1 = mh[1];
        const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
        const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
        __nv_bfloat162 a = __hmul2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo0)), m0[0]);
        a = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo0 >> 8)), m0[1], a);
        a = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo0 >> 16)), m0[2], a);
        a = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo0 >> 24)), m0[3], a);
        a = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi0)), m1[0], a);
        a = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi0 >> 8)), m1[1], a);
        a = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi0 >> 16)), m1[2], a);
        a = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi0 >> 24)), m1[3], a);
        __nv_bfloat162 c = __hmul2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo1)), m0[0]);
        c = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo1 >> 8)), m0[1], c);
        c = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo1 >> 16)), m0[2], c);
        c = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(wlo1 >> 24)), m0[3], c);
        c = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi1)), m1[0], c);
        c = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi1 >> 8)), m1[1], c);
        c = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi1 >> 16)), m1[2], c);
        c = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(whi1 >> 24)), m1[3], c);
        const float2 fa = __bfloat1622float2(a);
        const float2 fc = __bfloat1622float2(c);
        const float sum0 = warp_reduce_sum((fa.x + fa.y) * sc0);
        const float sum1 = warp_reduce_sum((fc.x + fc.y) * sc1);
        if (lane == 0) {
            const float scale = topk_weights[ent] * dts;
            const int tok = ent >> 3;
            atomicAdd(&block_out[(size_t)tok * 2048 + row0], sum0 * scale);
            atomicAdd(&block_out[(size_t)tok * 2048 + row0 + 1], sum1 * scale);
        }
    }
}

// 3. GDN 4-way input projection + conv (same ABI and semantics as
//    fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120) with the a / b rows on the BF16 Tensor Core:
//    16 BF16 rows per block against the hi / lo BF16 split of X_f32 (bf16_hi_lo_bits_v18_sm120,
//    two MMAs per k step), exactly the router tile of fused_router_and_shared_gate_up_tc_b8_v18_sm120.
//    The kernel no longer instantiates gemv_bf16_1row_b8_v17_sm120 (its 8 FP32 accumulators and
//    float4 X pairs set the 114-register ceiling of v17).
__device__ __forceinline__ void bf16_tc_hilo_rows_v19_sm120(
    const __nv_bfloat16* __restrict__ W,   // [N, K] BF16
    const float* __restrict__ X_f32,       // [B, K]
    float* __restrict__ Y,                 // [B, N]
    int N,
    int K,
    int B,
    int row_base,
    int tid,
    float (&s_red)[4][32][4]
) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const __nv_bfloat16* w_lo = W + (size_t)min(row_base + g, N - 1) * K + (t << 4);
    const __nv_bfloat16* w_hi = W + (size_t)min(row_base + g + 8, N - 1) * K + (t << 4);
    const bool tok = g < B;
    const float* xg = X_f32 + (size_t)(tok ? g : 0) * K + (t << 4);
    const int n_chunks = K >> 6;
    pdl_wait_primary();

    // No cross-chunk weight prefetch: only 4 a / b blocks run this path, and the second buffer
    // (16 registers) would set the register ceiling of all 768 qkv / z blocks.
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint4 wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (c << 6)));
        const uint4 wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (c << 6)) + 1);
        const uint4 wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (c << 6)));
        const uint4 wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (c << 6)) + 1);
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const float4 xv = tok ? reinterpret_cast<const float4*>(xg + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
            bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, b0_hi, b0_lo);
            bf16_hi_lo_bits_v18_sm120(xv.z, xv.w, b1_hi, b1_lo);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc);
        }
    }
    pdl_launch_dependents();
    tc_tile_store_f32_v17_sm120(s_red, acc, Y, 1.0f, N, B, row_base, tid);
}

// Grid: ((N_qkv + 15) / 16 + (N_z + 15) / 16 + (N_a + 15) / 16 + (N_b + 15) / 16, 1, 1),
// Block: (128, 1, 1). K % 64 == 0, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120(
    const uint8_t* __restrict__ W_qkv_u8,
    const uint8_t* __restrict__ W_qkv_scale,
    float qkv_tensor_scale,
    const uint8_t* __restrict__ W_z_u8,
    const uint8_t* __restrict__ W_z_scale,
    float z_tensor_scale,
    const __nv_bfloat16* __restrict__ W_a_bf16,
    const __nv_bfloat16* __restrict__ W_b_bf16,
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_ckpt_base,
    size_t conv_ckpt_slot_stride_elems,
    const __half* __restrict__ X_fp16,
    const float* __restrict__ X_f32,
    float* __restrict__ Y_qkv,
    float* __restrict__ Y_z,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int N_qkv,
    int N_z,
    int N_a,
    int N_b,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int qkv_blocks = (N_qkv + 15) >> 4;
    const int z_blocks = (N_z + 15) >> 4;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + ((N_a + 15) >> 4);
    if (blk >= b_start + ((N_b + 15) >> 4) || B < 1 || B > 8) return;

    __shared__ __align__(16) float s_red[4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (blk >= a_start) {
        const bool is_a = blk < b_start;
        bf16_tc_hilo_rows_v19_sm120(
            is_a ? W_a_bf16 : W_b_bf16, X_f32, is_a ? Y_a : Y_b, is_a ? N_a : N_b, K, B,
            (is_a ? blk - a_start : blk - b_start) * 16, tid, s_red
        );
        return;
    }

    const bool is_qkv = blk < qkv_blocks;
    const int n_rows = is_qkv ? N_qkv : N_z;
    const int row_base = (is_qkv ? blk : blk - qkv_blocks) * 16;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(
        is_qkv ? W_qkv_u8 : W_z_u8, is_qkv ? W_qkv_scale : W_z_scale, n_rows, K, row_base, warp_id, lane
    );
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, X_fp16, K, K, B, warp_id, lane, acc);
    pdl_launch_dependents();

    if (!is_qkv) {
        tc_tile_store_f32_v17_sm120(s_red, acc, Y_z, z_tensor_scale, N_z, B, row_base, tid);
        return;
    }

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int row = row_base + tid;
    if (tid >= 16 || row >= N_qkv) return;

    const size_t st_off = (size_t)row * 3;
    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)row * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    float s0 = conv_state[st_off];
    float s1 = conv_state[st_off + 1];
    float s2 = conv_state[st_off + 2];
    const int l_row = (tid & 7) << 2;
    const int j_row = (tid >> 3) << 1;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < B) {
            const float cur = tc_tile_sum_v17_sm120(s_red, l_row | (t >> 1), j_row | (t & 1)) * qkv_tensor_scale;
            const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, cur * w23.y)));
            s0 = s1;
            s1 = s2;
            s2 = cur;
            if (conv_ckpt_base != nullptr && t < B - 1) {
                float* ckpt = conv_ckpt_base + (size_t)t * conv_ckpt_slot_stride_elems + st_off;
                ckpt[0] = s0;
                ckpt[1] = s1;
                ckpt[2] = s2;
            }
            Y_qkv[(size_t)t * N_qkv + row] = silu_f(y);
        }
    }

    conv_state[st_off]     = s0;
    conv_state[st_off + 1] = s1;
    conv_state[st_off + 2] = s2;
}

// 4. Full-vocab lm_head Stage-1 Top-K (same ABI, partial layout and dot loop as
//    gemv_nvfp4_lmhead_topk_batched_sm120) with the two stochastic (eff_k > 1) costs removed:
//    - per row, a token whose logit cannot enter the warp Top-K (filled and val <= cur_min) skips
//      warp_topk_insert_sm120 and the s_cur_min store;
//    - epilogue: every warp stashes its per-token register lists in the unioned s_x SMEM
//      (8 tokens x 8 warps x 32 x 8 B = 16 KiB), one __syncthreads(), then warp b sorts token b's
//      8 lists and merges them (8-lane sorted-cursor merge, the same order rule as
//      block_merge_warps_topk_sm120), all tokens in parallel instead of 8 serial block merges.

// Stores one warp's register Top-K list (lane i = entry i; lanes >= eff_k empty) to s_v / s_i[lane].
__device__ __forceinline__ void lmhead_stash_v19_sm120(
    float tk_v, int32_t tk_i, int eff_k, int lane, float (&s_v)[32], int32_t (&s_i)[32]
) {
    s_v[lane] = (lane < eff_k) ? tk_v : -__int_as_float(0x7f800000);
    s_i[lane] = (lane < eff_k) ? tk_i : 0x7fffffff;
}

// Descending 32-lane bitonic sort in place of one stashed list (ties: lowest id).
__device__ __forceinline__ void lmhead_sort_list_v19_sm120(float (&s_v)[32], int32_t (&s_i)[32], int lane) {
    float my_v = s_v[lane];
    int32_t my_i = s_i[lane];
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) != 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > my_v) || (ov == my_v && oi < my_i);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != my_v || oi != my_i))) {
                my_v = ov;
                my_i = oi;
            }
        }
    }
    s_v[lane] = my_v;
    s_i[lane] = my_i;
}

// One warp sorts, then merges num_warps (<= 8) lists: lane w < num_warps holds the head of list w; each
// of the eff_k rounds takes the best head (ties: lowest id) and advances that list.
__device__ __forceinline__ void lmhead_warp_merge_v19_sm120(
    float (&s_v)[8][32], int32_t (&s_i)[8][32], int eff_k, int top_k, int lane, int num_warps,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    if (eff_k > 1) {
        #pragma unroll 1
        for (int w = 0; w < num_warps; ++w) lmhead_sort_list_v19_sm120(s_v[w], s_i[w], lane);
        __syncwarp();
    }
    int cur = 0;
    float wv = (lane < num_warps) ? s_v[lane][0] : neg_inf;
    int32_t wi = (lane < num_warps) ? s_i[lane][0] : 0x7fffffff;
    for (int r = 0; r < eff_k; ++r) {
        float bv = wv;
        int32_t bi = wi;
        int bw = lane;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const int ow = __shfl_down_sync(0xffffffffu, bw, off);
            if ((ov > bv) || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bw = ow;
            }
        }
        const int win_w = __shfl_sync(0xffffffffu, bw, 0);
        if (lane == 0) {
            out_vals[r] = bv;
            out_ids[r] = (bi == 0x7fffffff) ? -1 : bi;
        }
        if (lane == win_w && lane < num_warps) {
            ++cur;
            wv = (cur < eff_k) ? s_v[lane][cur] : neg_inf;
            wi = (cur < eff_k) ? s_i[lane][cur] : 0x7fffffff;
        }
    }
    for (int r = eff_k + lane; r < top_k; r += 32) {
        out_vals[r] = neg_inf;
        out_ids[r] = -1;
    }
}

// Grid: (510, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 3) void gemv_nvfp4_lmhead_topk_fast_v19_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,     // [B, K]
    int N,                                 // vocab_size (e.g. 248320)
    int K,                                 // hidden_size (e.g. 2048)
    int B,                                 // 1..=8
    int top_k,                             // 1..=32
    float* __restrict__ partial_vals,      // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids      // [B, gridDim.x, top_k]
) {
    if (B <= 0 || B > 8 || N <= 0 || top_k <= 0 || blockDim.x != 256) return;

    const int tid = threadIdx.x;           // 0..255
    constexpr int num_warps = 8;           // Block = (256, 1, 1) only (a runtime count spills on sm_120a)
    const int warp_id = tid >> 5;          // 0..num_warps-1
    const int lane = tid & 31;             // 0..31
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ union {
        __align__(16) uint4 s_x[8][256];   // 32 KiB SMEM: 8 tokens x 2048 FP16
        struct {
            float v[8][8][32];             // 8 KiB SMEM: [token][warp] sorted Top-K values
            int32_t i[8][8][32];           // 8 KiB SMEM: [token][warp] sorted Top-K ids
        } m;
    } smem;
    __shared__ float s_cur_min[8][8];      // 256 B SMEM: warp-uniform Top-K threshold per token

    pdl_wait_primary();
    // Early PDL trigger (as in gemv_nvfp4_lmhead_topk_batched_sm120).
    pdl_launch_dependents();

    if (lane < 8) {
        s_cur_min[warp_id][lane] = neg_inf;
    }
    __syncwarp();

    // Stage X_fp16 ONCE per persistent block when K <= 2048 (covers Qwen4 HIDDEN_SIZE=2048!).
    if (K <= 2048) {
        const int tile_u4 = K >> 3;
        for (int bi = 0; bi < B; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
            for (int u = tid; u < tile_u4; u += blockDim.x) {
                smem.s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
            }
        }
        __syncthreads();
    }

    float tk_v0 = neg_inf, tk_v1 = neg_inf, tk_v2 = neg_inf, tk_v3 = neg_inf;
    float tk_v4 = neg_inf, tk_v5 = neg_inf, tk_v6 = neg_inf, tk_v7 = neg_inf;
    int32_t tk_i0 = 0x7fffffff, tk_i1 = 0x7fffffff, tk_i2 = 0x7fffffff, tk_i3 = 0x7fffffff;
    int32_t tk_i4 = 0x7fffffff, tk_i5 = 0x7fffffff, tk_i6 = 0x7fffffff, tk_i7 = 0x7fffffff;
    int fill_cnt = 0;

    const int scales_per_row = K >> 4;
    const int k_vec = K >> 5;
    const int row_bytes = K >> 1;
    const int stride = gridDim.x * num_warps;
    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((row_bytes & 31) == 0);
    const bool has_b1 = (B > 1), has_b2 = (B > 2), has_b3 = (B > 3);
    const bool has_b4 = (B > 4), has_b5 = (B > 5), has_b6 = (B > 6), has_b7 = (B > 7);

    for (int row = blockIdx.x * num_warps + warp_id; row < N; row += stride) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * row_bytes);
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        if (K <= 2048) {
            if (aligned_32) {
                const int k_vec2 = k_vec >> 1;
                const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
                for (int c2 = lane; c2 < k_vec2; c2 += 32) {
                    const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (c2 << 1));
                    const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + c2);
                    const uint16_t sc_pair[2] = {
                        static_cast<uint16_t>(sc_u32 & 0xFFFFu),
                        static_cast<uint16_t>(sc_u32 >> 16),
                    };
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4& raw = (h == 0) ? raw2.lo : raw2.hi;
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                        const float2 sc = fp8x2_to_f2(sc_pair[h]);
                        const int c = (c2 << 1) + h;
                        const int s0 = smem_x_swiz_u4_sm120(c, 0);
                        const int s1 = smem_x_swiz_u4_sm120(c, 1);
                        const int s2 = smem_x_swiz_u4_sm120(c, 2);
                        const int s3 = smem_x_swiz_u4_sm120(c, 3);
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                            acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s0, s1, sc.x, acc0);
                            if (has_b1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s0, s1, sc.x, acc1);
                            if (has_b2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s0, s1, sc.x, acc2);
                            if (has_b3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s0, s1, sc.x, acc3);
                            if (has_b4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s0, s1, sc.x, acc4);
                            if (has_b5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s0, s1, sc.x, acc5);
                            if (has_b6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s0, s1, sc.x, acc6);
                            if (has_b7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s0, s1, sc.x, acc7);
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                            acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s2, s3, sc.y, acc0);
                            if (has_b1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s2, s3, sc.y, acc1);
                            if (has_b2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s2, s3, sc.y, acc2);
                            if (has_b3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s2, s3, sc.y, acc3);
                            if (has_b4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s2, s3, sc.y, acc4);
                            if (has_b5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s2, s3, sc.y, acc5);
                            if (has_b6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s2, s3, sc.y, acc6);
                            if (has_b7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s2, s3, sc.y, acc7);
                        }
                    }
                }
            } else {
                for (int c = lane; c < k_vec; c += 32) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + c);
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + c));
                    const int s0 = smem_x_swiz_u4_sm120(c, 0);
                    const int s1 = smem_x_swiz_u4_sm120(c, 1);
                    const int s2 = smem_x_swiz_u4_sm120(c, 2);
                    const int s3 = smem_x_swiz_u4_sm120(c, 3);
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                        acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s0, s1, sc.x, acc0);
                        if (has_b1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s0, s1, sc.x, acc1);
                        if (has_b2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s0, s1, sc.x, acc2);
                        if (has_b3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s0, s1, sc.x, acc3);
                        if (has_b4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s0, s1, sc.x, acc4);
                        if (has_b5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s0, s1, sc.x, acc5);
                        if (has_b6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s0, s1, sc.x, acc6);
                        if (has_b7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s0, s1, sc.x, acc7);
                    }
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                        acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s2, s3, sc.y, acc0);
                        if (has_b1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s2, s3, sc.y, acc1);
                        if (has_b2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s2, s3, sc.y, acc2);
                        if (has_b3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s2, s3, sc.y, acc3);
                        if (has_b4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s2, s3, sc.y, acc4);
                        if (has_b5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s2, s3, sc.y, acc5);
                        if (has_b6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s2, s3, sc.y, acc6);
                        if (has_b7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s2, s3, sc.y, acc7);
                    }
                }
            }
        } else {
            for (int i = lane; i < k_vec; i += 32) {
                const uint4 raw = ld_cs_u4_sm120(w_row + i);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
                const int k_base = i << 5;
                {
                    const __half* xh = X_fp16 + k_base;
                    acc0 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc0));
                }
                if (has_b1) {
                    const __half* xh = X_fp16 + (size_t)K + k_base;
                    acc1 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc1));
                }
                if (has_b2) {
                    const __half* xh = X_fp16 + (size_t)2 * K + k_base;
                    acc2 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc2));
                }
                if (has_b3) {
                    const __half* xh = X_fp16 + (size_t)3 * K + k_base;
                    acc3 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc3));
                }
                if (has_b4) {
                    const __half* xh = X_fp16 + (size_t)4 * K + k_base;
                    acc4 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc4));
                }
                if (has_b5) {
                    const __half* xh = X_fp16 + (size_t)5 * K + k_base;
                    acc5 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc5));
                }
                if (has_b6) {
                    const __half* xh = X_fp16 + (size_t)6 * K + k_base;
                    acc6 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc6));
                }
                if (has_b7) {
                    const __half* xh = X_fp16 + (size_t)7 * K + k_base;
                    acc7 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc7));
                }
            }
        }

        if (eff_k == 1) {
            const float val0 = warp_reduce_sum(acc0) * tensor_scale;
            if (lane == 0) argmax_update_sm120(tk_v0, tk_i0, val0, row);
            if (has_b1) {
                const float val1 = warp_reduce_sum(acc1) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v1, tk_i1, val1, row);
            }
            if (has_b2) {
                const float val2 = warp_reduce_sum(acc2) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v2, tk_i2, val2, row);
            }
            if (has_b3) {
                const float val3 = warp_reduce_sum(acc3) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v3, tk_i3, val3, row);
            }
            if (has_b4) {
                const float val4 = warp_reduce_sum(acc4) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v4, tk_i4, val4, row);
            }
            if (has_b5) {
                const float val5 = warp_reduce_sum(acc5) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v5, tk_i5, val5, row);
            }
            if (has_b6) {
                const float val6 = warp_reduce_sum(acc6) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v6, tk_i6, val6, row);
            }
            if (has_b7) {
                const float val7 = warp_reduce_sum(acc7) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v7, tk_i7, val7, row);
            }
        } else {
            auto insert_tok = [&](float acc_v, int bi, float& tk_v, int32_t& tk_i) {
                const float val = warp_reduce_sum_all_sm120(acc_v) * tensor_scale;
                float cm = s_cur_min[warp_id][bi];
                if (fill_cnt < eff_k || val > cm) {
                    int fc = fill_cnt;
                    warp_topk_insert_sm120(val, row, eff_k, lane, tk_v, tk_i, cm, fc);
                    if (lane == 0) s_cur_min[warp_id][bi] = cm;
                }
            };
            insert_tok(acc0, 0, tk_v0, tk_i0);
            if (has_b1) insert_tok(acc1, 1, tk_v1, tk_i1);
            if (has_b2) insert_tok(acc2, 2, tk_v2, tk_i2);
            if (has_b3) insert_tok(acc3, 3, tk_v3, tk_i3);
            if (has_b4) insert_tok(acc4, 4, tk_v4, tk_i4);
            if (has_b5) insert_tok(acc5, 5, tk_v5, tk_i5);
            if (has_b6) insert_tok(acc6, 6, tk_v6, tk_i6);
            if (has_b7) insert_tok(acc7, 7, tk_v7, tk_i7);
            __syncwarp();
            if (fill_cnt < eff_k) ++fill_cnt;
        }
    }

    // All warps are done with smem.s_x before the unioned smem.m stash overwrites it.
    __syncthreads();

    lmhead_stash_v19_sm120(tk_v0, tk_i0, eff_k, lane, smem.m.v[0][warp_id], smem.m.i[0][warp_id]);
    if (has_b1) lmhead_stash_v19_sm120(tk_v1, tk_i1, eff_k, lane, smem.m.v[1][warp_id], smem.m.i[1][warp_id]);
    if (has_b2) lmhead_stash_v19_sm120(tk_v2, tk_i2, eff_k, lane, smem.m.v[2][warp_id], smem.m.i[2][warp_id]);
    if (has_b3) lmhead_stash_v19_sm120(tk_v3, tk_i3, eff_k, lane, smem.m.v[3][warp_id], smem.m.i[3][warp_id]);
    if (has_b4) lmhead_stash_v19_sm120(tk_v4, tk_i4, eff_k, lane, smem.m.v[4][warp_id], smem.m.i[4][warp_id]);
    if (has_b5) lmhead_stash_v19_sm120(tk_v5, tk_i5, eff_k, lane, smem.m.v[5][warp_id], smem.m.i[5][warp_id]);
    if (has_b6) lmhead_stash_v19_sm120(tk_v6, tk_i6, eff_k, lane, smem.m.v[6][warp_id], smem.m.i[6][warp_id]);
    if (has_b7) lmhead_stash_v19_sm120(tk_v7, tk_i7, eff_k, lane, smem.m.v[7][warp_id], smem.m.i[7][warp_id]);
    __syncthreads();

    for (int b = warp_id; b < B; b += num_warps) {
        const size_t out_off = ((size_t)b * gridDim.x + blockIdx.x) * (size_t)top_k;
        lmhead_warp_merge_v19_sm120(
            smem.m.v[b], smem.m.i[b], eff_k, top_k, lane, num_warps,
            partial_vals + out_off, partial_ids + out_off
        );
    }
}

// 5 / 6. DFlash2 NVFP4 x BF16 Tensor Core GEMVs: the nvfp4_tc_accum_v17_sm120 stream, lane-swap
//    layout and per-group FP32 scaling (`acc = fma(d, scale(row), acc)` after a C = 0 MMA), with
//    the E2M1 weights decoded to BF16 (exact) and X read as BF16 directly (no conversion), on
//    `m16n8k16 .bf16`. Halves the DFlash2 weight stream vs FP8 (0.5625 vs 1 byte per weight).

// D = A . B with C = 0 (BF16 inputs, FP32 accumulate).
__device__ __forceinline__ void mma_m16n8k16_bf16_c0_v19_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0f));
}

// One NVFP4 byte (low nibble = lower k) -> exact BF16x2 bits (low half = lower k).
__device__ __forceinline__ uint32_t fp4x2_to_bf16x2_bits_v19_sm120(uint32_t byte) {
    const __nv_bfloat162_raw r = static_cast<__nv_bfloat162_raw>(
        decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(byte & 0xFFu))
    );
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

// nvfp4_tc_accum_v17_sm120 on BF16 activations X [B, K] (row stride K).
__device__ __forceinline__ void nvfp4_tc_accum_bf16x_v19_sm120(
    Nvfp4TcStreamV17Sm120& s, const __nv_bfloat16* __restrict__ X, int K, int B,
    int warp_id, int lane, float (&acc)[4]
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int o2 = ((t & 1) << 3) | ((t & 2) << 1);
    const uint32_t sel = (t & 2) ? 0x3276u : 0x5410u;
    const bool tok = g < B;
    const __nv_bfloat16* xg = X + (size_t)(tok ? g : 0) * (size_t)K + o2;
    const int n_chunks = K >> 6;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;

    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lo0 = s.lo0, lo1 = s.lo1, hi0 = s.hi0, hi1 = s.hi1, slo = s.slo, shi = s.shi;
        if (c + 4 < n_chunks) nvfp4_tc_load_chunk_v17_sm120(s, c + 4);

        uint2 xv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xv[j] = tok ? *reinterpret_cast<const uint2*>(xg + (c << 6) + (j << 4)) : make_uint2(0u, 0u);
        }

        const uint32_t plo0 = __shfl_xor_sync(0xffffffffu, lo0, 2);
        const uint32_t plo1 = __shfl_xor_sync(0xffffffffu, lo1, 2);
        const uint32_t phi0 = __shfl_xor_sync(0xffffffffu, hi0, 2);
        const uint32_t phi1 = __shfl_xor_sync(0xffffffffu, hi1, 2);
        const uint32_t wl0 = __byte_perm(lo0, plo0, sel);
        const uint32_t wl1 = __byte_perm(lo1, plo1, sel);
        const uint32_t wh0 = __byte_perm(hi0, phi0, sel);
        const uint32_t wh1 = __byte_perm(hi1, phi1, sel);
        const float2 sl01 = fp8x2_to_f2(static_cast<uint16_t>(slo & 0xFFFFu));
        const float2 sl23 = fp8x2_to_f2(static_cast<uint16_t>(slo >> 16));
        const float2 sh01 = fp8x2_to_f2(static_cast<uint16_t>(shi & 0xFFFFu));
        const float2 sh23 = fp8x2_to_f2(static_cast<uint16_t>(shi >> 16));

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wl = ((j & 2) ? wl1 : wl0) >> ((j & 1) << 4);
            const uint32_t wh = ((j & 2) ? wh1 : wh0) >> ((j & 1) << 4);
            float d0, d1, d2, d3;
            mma_m16n8k16_bf16_c0_v19_sm120(
                fp4x2_to_bf16x2_bits_v19_sm120(wl), fp4x2_to_bf16x2_bits_v19_sm120(wh),
                fp4x2_to_bf16x2_bits_v19_sm120(wl >> 8), fp4x2_to_bf16x2_bits_v19_sm120(wh >> 8),
                xv[j].x, xv[j].y, d0, d1, d2, d3
            );
            const float sc_lo = (j == 0) ? sl01.x : (j == 1) ? sl01.y : (j == 2) ? sl23.x : sl23.y;
            const float sc_hi = (j == 0) ? sh01.x : (j == 1) ? sh01.y : (j == 2) ? sh23.x : sh23.y;
            acc[0] = fmaf(d0, sc_lo, acc[0]);
            acc[1] = fmaf(d1, sc_lo, acc[1]);
            acc[2] = fmaf(d2, sc_hi, acc[2]);
            acc[3] = fmaf(d3, sc_hi, acc[3]);
        }
    }
}

// 5. Y[b, n] = bf16(tensor_scale * W[n] . X[b]) (`Y += val` in FP32 first when add_residual).
// Grid: ((N + 15) / 16, 1, 1), Block: (128, 1, 1). N % 16 == 0, K % 64 == 0, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gemv_nvfp4_tc_b8_v19_sm120(
    const uint8_t* __restrict__ W_u8,      // [N, K/2] packed NVFP4
    const uint8_t* __restrict__ W_scale,   // [N, K/16] FP8 E4M3
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X,   // [B, K] BF16
    __nv_bfloat16* __restrict__ Y,         // [B, N] BF16
    int N,
    int K,
    int B,
    int add_residual
) {
    __shared__ __align__(16) float s_red[4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N || B < 1 || B > 8) return;

    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(W_u8, W_scale, N, K, row_base, warp_id, lane);
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_bf16x_v19_sm120(st, X, K, B, warp_id, lane, acc);
    pdl_launch_dependents();

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (col < B && row < N) {
        const float val = tc_tile_sum_v17_sm120(s_red, l, j) * tensor_scale;
        const size_t o = (size_t)col * N + row;
        Y[o] = add_residual ? __float2bfloat16(__bfloat162float(Y[o]) + val) : __float2bfloat16(val);
    }
}

// 6. Y_mid[b, r] = bf16(silu(g * gate_ts) * (u * up_ts)) with g / u the NVFP4 x BF16 Tensor Core
//    dots of W_gate[r] / W_up[r] against X[b] (replaces the [B, 2 * Inter] gate_up buffer and
//    the dflash2_swiglu_bf16_v15_sm120 launch).
// Grid: ((Inter + 15) / 16, 1, 1), Block: (128, 1, 1). Inter % 16 == 0, K % 64 == 0, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_sm120(
    const uint8_t* __restrict__ W_gate_u8, // [Inter, K/2] packed NVFP4
    const uint8_t* __restrict__ W_gate_sc, // [Inter, K/16] FP8 E4M3
    float gate_ts,
    const uint8_t* __restrict__ W_up_u8,   // [Inter, K/2] packed NVFP4
    const uint8_t* __restrict__ W_up_sc,   // [Inter, K/16] FP8 E4M3
    float up_ts,
    const __nv_bfloat16* __restrict__ X,   // [B, K] BF16
    __nv_bfloat16* __restrict__ Y_mid,     // [B, Inter] BF16
    int Inter,
    int K,
    int B
) {
    __shared__ __align__(16) float s_red[2][4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;
    if (row_base >= Inter || B < 1 || B > 8) return;

    Nvfp4TcStreamV17Sm120 sg = nvfp4_tc_begin_v17_sm120(W_gate_u8, W_gate_sc, Inter, K, row_base, warp_id, lane);
    Nvfp4TcStreamV17Sm120 su = nvfp4_tc_begin_v17_sm120(W_up_u8, W_up_sc, Inter, K, row_base, warp_id, lane);
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_bf16x_v19_sm120(sg, X, K, B, warp_id, lane, acc);
    tc_tile_stash_v17_sm120(s_red[0], acc, tid);
    nvfp4_tc_accum_bf16x_v19_sm120(su, X, K, B, warp_id, lane, acc);
    tc_tile_stash_v17_sm120(s_red[1], acc, tid);
    __syncthreads();
    pdl_launch_dependents();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (col < B && row < Inter) {
        const float g = tc_tile_sum_v17_sm120(s_red[0], l, j) * gate_ts;
        const float u = tc_tile_sum_v17_sm120(s_red[1], l, j) * up_ts;
        Y_mid[(size_t)col * Inter + row] = __float2bfloat16(silu_f(g) * u);
    }
}

// 7. dflash2_grouped_conv_v15_sm120 (side = 1) -> BF16 -> dflash2_rmsnorm_bf16_v15_sm120 in ONE
//    launch, bit-identical to the two-launch sequence: block b computes the side-1 conv of token b
//    (`coeffs` / `base_kernel` use the v15 `[B, 2, 2, 128]` / `[2, 2, 2048]` layouts; tap 1 reads
//    x[b - 1] when b % block_size >= 1), rounds it to BF16, adds residual[b] (nullable) in FP32,
//    stores residual_out[b] (nullable), then the v15 RMSNorm (`norm_w[h]` directly).
//    residual_out may alias residual (block b only touches row b); x must not alias out.
// Grid: (B, 1, 1), Block: (256, 1, 1). H == 2048.
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_grouped_conv_rmsnorm_v19_sm120(
    const __nv_bfloat16* __restrict__ x,          // [B, 2048] BF16 (post-O or post-Down output)
    const __nv_bfloat16* __restrict__ coeffs,     // [B, 2, 2, 128] BF16 (v15 coeffs_all; side 1 used)
    const __nv_bfloat16* __restrict__ base_kernel,// [2, 2, 2048] BF16 (v15 base kernel; side 1 used)
    const __nv_bfloat16* __restrict__ residual,   // [B, 2048] BF16 (nullable)
    const __nv_bfloat16* __restrict__ norm_w,     // [2048] BF16 (direct Qwen3 weight)
    __nv_bfloat16* __restrict__ out,              // [B, 2048] BF16
    __nv_bfloat16* __restrict__ residual_out,     // [B, 2048] BF16 (nullable: bf16(conv(x)) + residual)
    int B,
    int block_size,
    int H,
    float eps
) {
    __shared__ float s_red[8];
    const int b = blockIdx.x;

    pdl_wait_primary();
    if (b >= B || H != 2048 || block_size <= 0) return;

    const size_t base = (size_t)b * 2048;
    const bool tap1 = (b % block_size) >= 1;
    const __nv_bfloat16* c0 = coeffs + (size_t)((b * 2 + 1) * 2 + 0) * 128;
    const __nv_bfloat16* c1 = coeffs + (size_t)((b * 2 + 1) * 2 + 1) * 128;
    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = threadIdx.x + i * 256;
        const int g = h >> 4;
        float val = (__bfloat162float(base_kernel[2 * 2048 + h]) + __bfloat162float(c0[g])) * __bfloat162float(x[base + h]);
        if (tap1) {
            const float k1 = __bfloat162float(base_kernel[3 * 2048 + h]) + __bfloat162float(c1[g]);
            val = fmaf(k1, __bfloat162float(x[base - 2048 + h]), val);
        }
        float t = __bfloat162float(__float2bfloat16(val));
        if (residual != nullptr) t += __bfloat162float(residual[base + h]);
        v[i] = t;
        ss = fmaf(t, t, ss);
    }
    if (residual_out != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) residual_out[base + threadIdx.x + i * 256] = __float2bfloat16(v[i]);
    }

    ss = warp_reduce_sum_all_sm120(ss);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total += s_red[w];
    const float inv = rsqrtf(total / (float)H + eps);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = threadIdx.x + i * 256;
        out[base + h] = __float2bfloat16(v[i] * inv * __bfloat162float(norm_w[h]));
    }
    pdl_launch_dependents();
}

// ============================================================================
// V20 (Wave 10A): parallel per-token router blocks with an arrival-counter expert-group build,
// and the GQA 8:1 m16n8k16 Tensor Core FlashDecoding full attention.
// CPU references: `fused_ops::fused_top8_groups_and_shared_down_v20_ref` (+
// `fused_ops::router_arrival_v20_ref`), `fused_ops::full_attn_decode_fp8_tc_b8_v20_ref`.
// ============================================================================

// 1. fused_top8_groups_and_shared_down_v19_sm120 with the B router tokens on B parallel blocks
//    (v19 ran them back to back in block 0). Block tok writes its ids / weights, fences them to
//    L2 and bumps router_done; the last arriving block resets the counter (CUDA Graph replay
//    safe), re-reads all 8 * B ids with __ldcg (L2, never a stale L1 line) and runs the
//    moe_build_expert_groups_v13_sm120 rank arithmetic. Blocks B..B+127 are the v19 shared
//    down tiles, seeding block_out for moe_nvfp4_down_atomic_v19_sm120.
// Grid: (B + 128, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_top8_groups_and_shared_down_v20_sm120(
    const float* __restrict__ router_logits,   // [B, 256]
    int32_t* __restrict__ topk_ids,            // [B, 8]
    float* __restrict__ topk_weights,          // [B, 8]
    int32_t* __restrict__ num_active_out,      // [1]
    int32_t* __restrict__ active_experts,      // [128] (-1 padded)
    int32_t* __restrict__ group_offsets,       // [129] (total padded)
    int32_t* __restrict__ group_entries,       // [128] (-1 padded)
    const uint8_t* __restrict__ down_u8,       // [2048, 256] packed NVFP4 (K = 512)
    const uint8_t* __restrict__ down_sc,       // [2048, 32] FP8 E4M3
    float down_ts,
    const float* __restrict__ sh_gate_scalar,  // [B]
    const float* __restrict__ sh_mid,          // [B, 512]
    float* __restrict__ block_out,             // [B, 2048]
    uint32_t* __restrict__ router_done,        // [1] zeroed at alloc, reset to 0 by the last router block
    int B                                      // 1 <= B <= 8
) {
    if (B < 1 || B > 8) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __half s_mid[8][528];
    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ float s_wred[4];
    __shared__ float s_wmax[8][4];
    __shared__ float s_eff[8];
    __shared__ float s_inv[8];
    __shared__ float s_wv[4];
    __shared__ int32_t s_wi[4];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];
    __shared__ int32_t s_ids[128];
    __shared__ int32_t s_first[128];
    __shared__ int32_t s_win_i;
    __shared__ float s_max;
    __shared__ float s_inv_sum;
    __shared__ uint32_t s_arrived;

    if (static_cast<int>(blockIdx.x) < B) {
        const int tok = blockIdx.x;
        pdl_wait_primary();
        const float v0 = router_logits[(size_t)tok * 256 + tid];
        const float v1 = router_logits[(size_t)tok * 256 + tid + 128];
        const float wmax = warp_reduce_max_sm120(fmaxf(v0, v1));
        if (lane == 0) s_wred[warp_id] = wmax;
        __syncthreads();
        if (tid == 0) s_max = fmaxf(fmaxf(s_wred[0], s_wred[1]), fmaxf(s_wred[2], s_wred[3]));
        __syncthreads();

        const float p0 = __expf(v0 - s_max);
        const float p1 = __expf(v1 - s_max);
        const float wsum = warp_reduce_sum(p0 + p1);
        if (lane == 0) s_wred[warp_id] = wsum;
        __syncthreads();
        if (tid == 0) {
            s_inv_sum = 1.0f / fmaxf(((s_wred[0] + s_wred[1]) + s_wred[2]) + s_wred[3], 1e-12f);
        }
        __syncthreads();

        float prob0 = p0 * s_inv_sum;
        float prob1 = p1 * s_inv_sum;
        #pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            float bv = prob0;
            int32_t bi = tid;
            argmax_update_sm120(bv, bi, prob1, tid + 128);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                float wv = s_wv[0];
                int32_t wi = s_wi[0];
                #pragma unroll
                for (int w = 1; w < 4; ++w) argmax_update_sm120(wv, wi, s_wv[w], s_wi[w]);
                s_sel_v[k] = wv;
                s_sel_i[k] = wi;
                s_win_i = wi;
            }
            __syncthreads();
            if (s_win_i == tid) prob0 = -2.0f;
            if (s_win_i == tid + 128) prob1 = -2.0f;
        }

        if (tid < 32) {
            const float my_v = (tid < 8) ? s_sel_v[tid] : 0.0f;
            float norm_sum = my_v;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
            }
            if (tid < 8) {
                const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
                topk_ids[(size_t)tok * 8 + tid] = s_sel_i[tid];
                topk_weights[(size_t)tok * 8 + tid] = my_v * inv;
            }
        }
        __syncthreads();
        __threadfence();
        if (tid == 0) { s_arrived = atomicAdd(router_done, 1u); }
        __syncthreads();

        if (s_arrived == static_cast<uint32_t>(B - 1)) {
            if (tid == 0) { *router_done = 0u; }
            __threadfence();
            s_ids[tid] = (tid < B * 8) ? __ldcg(&topk_ids[tid]) : 0x7fffffff;
            __syncthreads();

            // moe_build_expert_groups_v13_sm120 on the SMEM ids (thread i owns entry i).
            const int i = tid;
            const int total = B * 8;
            const int32_t e = s_ids[i];

            int rank = 0;
            int before = 0;
            for (int j = 0; j < total; ++j) {
                const int32_t o = s_ids[j];
                rank += (j < i && o == e) ? 1 : 0;
                before += (o < e) ? 1 : 0;
            }
            const bool first = (i < total) && (rank == 0);
            s_first[i] = first ? 1 : 0;
            const int n_act = __syncthreads_count(first);

            int gidx = 0;
            for (int j = 0; j < total; ++j) {
                gidx += (s_first[j] != 0 && s_ids[j] < e) ? 1 : 0;
            }

            if (i < total) {
                group_entries[before + rank] = i;
                if (first) {
                    active_experts[gidx] = e;
                    group_offsets[gidx] = before;
                }
            } else {
                group_entries[i] = -1;
            }
            if (i >= n_act) {
                active_experts[i] = -1;
                group_offsets[i] = total;
            }
            if (i == 0) {
                group_offsets[128] = total;
                num_active_out[0] = n_act;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const int row_base = (static_cast<int>(blockIdx.x) - B) * 16;
    if (row_base >= 2048) return;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(down_u8, down_sc, 2048, 512, row_base, warp_id, lane);

    pdl_wait_primary();

    for (int b = 0; b < B; ++b) {
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const float wm = warp_reduce_max_sm120(fmaxf(fmaxf(fabsf(m.x), fabsf(m.y)), fmaxf(fabsf(m.z), fabsf(m.w))));
        if (lane == 0) s_wmax[b][warp_id] = wm;
    }
    __syncthreads();

    if (tid < B) {
        const float max_m = fmaxf(fmaxf(s_wmax[tid][0], s_wmax[tid][1]), fmaxf(s_wmax[tid][2], s_wmax[tid][3]));
        const float mid_sc = (max_m > 16384.0f) ? (max_m * (1.0f / 16384.0f)) : 1.0f;
        s_inv[tid] = (max_m > 16384.0f) ? (16384.0f / max_m) : 1.0f;
        s_eff[tid] = sh_gate_scalar[tid] * down_ts * mid_sc;
    }
    __syncthreads();

    for (int b = 0; b < B; ++b) {
        const float inv = s_inv[b];
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const __half2_raw h01 = __floats2half2_rn(m.x * inv, m.y * inv);
        const __half2_raw h23 = __floats2half2_rn(m.z * inv, m.w * inv);
        *reinterpret_cast<uint2*>(&s_mid[b][tid << 2]) = make_uint2(
            static_cast<uint32_t>(h01.x) | (static_cast<uint32_t>(h01.y) << 16),
            static_cast<uint32_t>(h23.x) | (static_cast<uint32_t>(h23.y) << 16)
        );
    }
    __syncthreads();

    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, &s_mid[0][0], 528, 512, B, warp_id, lane, acc);
    pdl_launch_dependents();

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    if (col < B) {
        const int row = row_base + (l >> 2) + ((j >> 1) << 3);
        block_out[(size_t)col * 2048 + row] = tc_tile_sum_v17_sm120(s_red, l, j) * s_eff[col];
    }
}

// 2. GQA 8:1 m16n8k16 Tensor Core FlashDecoding over the FP8 KV cache (head_dim 256), ABI of
//    fused_full_attn_decode_fp8_d256_batched_devpos. Block (kvh, split, tok_pair) puts the 8 Q
//    heads of kvh for tokens 2 * tok_pair and 2 * tok_pair + 1 on the 16 MMA rows
//    (m -> tok = 2 * tok_pair + m / 8, qh = 8 * kvh + m % 8), so every K / V tile is read once
//    for 16 queries instead of once per query. Warp w owns head dims w * 64 .. +63: it adds
//    its QK^T partial to s_sc (summed in warp order) and keeps its 16 x 64 FP32 O slice in 32
//    registers per lane.
//    Numerics: Q rows staged as FP16 q * inv (q_sc = qmax / 16384 when qmax > 16384); raw FP8
//    K / V bytes are exact in FP16 and their per-position scales are applied in FP32; the
//    probabilities enter P . V as FP16 (p * v_scale) / pv_max in [-1, 1] and the tile is
//    rescaled by pv_max in FP32, so no v_scale can overflow or underflow FP16.
//    SMEM layout: rows of 264 halves (s_kv, s_q staging) and 24 halves (s_p) make every
//    fragment gather bank-conflict free.
// Grid: (2, num_splits, (B + 1) / 2), Block: (128, 1, 1).
#define V20_KV_STRIDE 264
#define V20_P_STRIDE 24

// acc += A . B (FP16 inputs, FP32 accumulate in place).
__device__ __forceinline__ void mma_m16n8k16_f16_acc_v20_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float (&acc)[4]
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t fp8x2_to_h2_bits_v20_sm120(uint32_t pair) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair & 0xffffu), __NV_E4M3);
    return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}

__device__ __forceinline__ uint32_t lds_u32_v20_sm120(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t pack_h2_v20_sm120(__half lo, __half hi) {
    return static_cast<uint32_t>(__half_as_ushort(lo)) | (static_cast<uint32_t>(__half_as_ushort(hi)) << 16);
}

// Raw FP8 bytes of tile row (tid >> 3), bytes (tid & 7) * 32 .. +31, zero past kp_end.
__device__ __forceinline__ void kv_tile_ld_v20_sm120(
    const uint8_t* __restrict__ cache, int kp, int kp_end, int kvh, int tid, uint4& r0, uint4& r1
) {
    if (kp < kp_end) {
        const uint4* src = reinterpret_cast<const uint4*>(cache + ((size_t)kp * 2 + kvh) * 256 + ((tid & 7) << 5));
        r0 = __ldg(src);
        r1 = __ldg(src + 1);
    } else {
        r0 = make_uint4(0u, 0u, 0u, 0u);
        r1 = r0;
    }
}

__device__ __forceinline__ uint4 fp8x8_to_h8_v20_sm120(uint32_t lo, uint32_t hi) {
    return make_uint4(
        fp8x2_to_h2_bits_v20_sm120(lo), fp8x2_to_h2_bits_v20_sm120(lo >> 16),
        fp8x2_to_h2_bits_v20_sm120(hi), fp8x2_to_h2_bits_v20_sm120(hi >> 16)
    );
}

__device__ __forceinline__ void kv_tile_st_v20_sm120(__half* s_kv, int tid, const uint4& r0, const uint4& r1) {
    uint4* dst = reinterpret_cast<uint4*>(s_kv + (tid >> 3) * V20_KV_STRIDE + ((tid & 7) << 5));
    dst[0] = fp8x8_to_h8_v20_sm120(r0.x, r0.y);
    dst[1] = fp8x8_to_h8_v20_sm120(r0.z, r0.w);
    dst[2] = fp8x8_to_h8_v20_sm120(r1.x, r1.y);
    dst[3] = fp8x8_to_h8_v20_sm120(r1.z, r1.w);
}

__device__ __forceinline__ float kv_tile_scale_ld_v20_sm120(
    const float* __restrict__ k_scales, const float* __restrict__ v_scales, int kp_base, int kp_end, int kvh, int tid
) {
    const int kp = kp_base + (tid & 15);
    if (tid >= 32 || kp >= kp_end) return 0.0f;
    return (tid < 16) ? k_scales[(size_t)kp * 2 + kvh] : v_scales[(size_t)kp * 2 + kvh];
}

__device__ __forceinline__ float shfl_xor8_max_v20_sm120(float v) {
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

extern "C" __global__ __launch_bounds__(128, 4) void full_attn_decode_fp8_tc_b8_v20_sm120(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32 (already 1/sqrt(256)-scaled)
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32 (used when gridDim.y == 1)
    __half* __restrict__ out_fp16,          // [B, 16, 256] fp16 (nullable, used when gridDim.y == 1)
    float* __restrict__ partial_out,        // [B, 16, num_splits, 256] f32 (used when gridDim.y > 1)
    float* __restrict__ partial_m,          // [B, 16, num_splits] f32
    float* __restrict__ partial_l,          // [B, 16, num_splits] f32
    const int32_t* __restrict__ d_seq_pos,  // [1] device-resident start_pos
    int B                                   // 1 <= B <= 8
) {
    const int kvh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int tok_pair = blockIdx.z;
    if (kvh >= 2 || B < 1 || B > 8 || tok_pair * 2 >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __align__(16) __half s_kv[16 * V20_KV_STRIDE];  // Q staging, then each K / V tile
    __shared__ __align__(16) __half s_p[16 * V20_P_STRIDE];
    __shared__ __align__(16) float s_sc[4][16][16];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[16];
    __shared__ float s_vsc[16];
    __shared__ float s_alpha[16];
    __shared__ float s_pvs[16];
    __shared__ float s_lsum[16];
    __shared__ float s_mmax[16];

    pdl_wait_primary();

    const int seq_pos = *d_seq_pos;
    const int max_kv_len = seq_pos + 1 + min(tok_pair * 2 + 1, B - 1);
    const int kp_start = (int)(((int64_t)max_kv_len * split_id) / num_splits);
    const int kp_end = (int)(((int64_t)max_kv_len * (split_id + 1)) / num_splits);

    // Stage the 16 FP16 query rows: warp w rows 4w .. 4w+3, lane columns 8 * lane .. +7.
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int m = (warp_id << 2) + r;
        const int tok = tok_pair * 2 + (m >> 3);
        const int qh = kvh * 8 + (m & 7);
        float4 qa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qb = qa;
        if (tok < B) {
            const float4* src = reinterpret_cast<const float4*>(q_rot + ((size_t)tok * 16 + qh) * 256 + (lane << 3));
            qa = src[0];
            qb = src[1];
        }
        float qmax = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                           fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, off));
        const float inv = (qmax > 16384.0f) ? (16384.0f / qmax) : 1.0f;
        if (lane == 0) s_qsc[m] = (qmax > 16384.0f) ? (qmax / 16384.0f) : 1.0f;
        const __half2_raw h0 = __floats2half2_rn(qa.x * inv, qa.y * inv);
        const __half2_raw h1 = __floats2half2_rn(qa.z * inv, qa.w * inv);
        const __half2_raw h2 = __floats2half2_rn(qb.x * inv, qb.y * inv);
        const __half2_raw h3 = __floats2half2_rn(qb.z * inv, qb.w * inv);
        *reinterpret_cast<uint4*>(&s_kv[m * V20_KV_STRIDE + (lane << 3)]) = make_uint4(
            static_cast<uint32_t>(h0.x) | (static_cast<uint32_t>(h0.y) << 16),
            static_cast<uint32_t>(h1.x) | (static_cast<uint32_t>(h1.y) << 16),
            static_cast<uint32_t>(h2.x) | (static_cast<uint32_t>(h2.y) << 16),
            static_cast<uint32_t>(h3.x) | (static_cast<uint32_t>(h3.y) << 16)
        );
    }
    __syncthreads();

    // Q A-fragments are constant over the KV loop: 4 k-steps x 4 registers.
    uint32_t qf[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kb = (warp_id << 6) + (ks << 4);
        qf[ks][0] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kb + 2 * t]);
        qf[ks][1] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kb + 2 * t]);
        qf[ks][2] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kb + 2 * t + 8]);
        qf[ks][3] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kb + 2 * t + 8]);
    }

    // Softmax ownership: row sm_row, columns j0 and j0 + 1 (8 lanes per row).
    const int sm_row = (warp_id << 2) + (lane >> 3);
    const int j0 = (lane & 7) << 1;
    const int sm_tok = tok_pair * 2 + (sm_row >> 3);
    const int row_len = (sm_tok < B) ? (seq_pos + 1 + sm_tok) : 0;
    const float row_qsc = s_qsc[sm_row];
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    const int ld_j = tid >> 3;
    uint4 kr0, kr1, vr0, vr1;
    kv_tile_ld_v20_sm120(k_cache_fp8, kp_start + ld_j, kp_end, kvh, tid, kr0, kr1);
    kv_tile_ld_v20_sm120(v_cache_fp8, kp_start + ld_j, kp_end, kvh, tid, vr0, vr1);
    float sc_pref = kv_tile_scale_ld_v20_sm120(k_scales, v_scales, kp_start, kp_end, kvh, tid);
    __syncthreads();  // every warp holds its Q fragments before s_kv takes the first K tile

    #pragma unroll 1
    for (int kp_base = kp_start; kp_base < kp_end; kp_base += 16) {
        kv_tile_st_v20_sm120(s_kv, tid, kr0, kr1);
        if (tid < 16) s_ksc[tid] = sc_pref;
        else if (tid < 32) s_vsc[tid - 16] = sc_pref;
        __syncthreads();

        // QK^T: this warp's 64 head dims for all 16 rows x 16 positions.
        float sc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sc[nt][0] = 0.0f;
            sc[nt][1] = 0.0f;
            sc[nt][2] = 0.0f;
            sc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kb = (warp_id << 6) + (ks << 4);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t b0 = lds_u32_v20_sm120(&s_kv[(nt * 8 + g) * V20_KV_STRIDE + kb + 2 * t]);
                const uint32_t b1 = lds_u32_v20_sm120(&s_kv[(nt * 8 + g) * V20_KV_STRIDE + kb + 2 * t + 8]);
                mma_m16n8k16_f16_acc_v20_sm120(qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1, sc[nt]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            *reinterpret_cast<float2*>(&s_sc[warp_id][g][nt * 8 + 2 * t]) = make_float2(sc[nt][0], sc[nt][1]);
            *reinterpret_cast<float2*>(&s_sc[warp_id][g + 8][nt * 8 + 2 * t]) = make_float2(sc[nt][2], sc[nt][3]);
        }
        __syncthreads();

        // V tile into s_kv (K is no longer read), next tile prefetch, then the online softmax.
        kv_tile_st_v20_sm120(s_kv, tid, vr0, vr1);
        const int next_base = kp_base + 16;
        kv_tile_ld_v20_sm120(k_cache_fp8, next_base + ld_j, kp_end, kvh, tid, kr0, kr1);
        kv_tile_ld_v20_sm120(v_cache_fp8, next_base + ld_j, kp_end, kvh, tid, vr0, vr1);
        sc_pref = kv_tile_scale_ld_v20_sm120(k_scales, v_scales, next_base, kp_end, kvh, tid);

        const float2 w0 = *reinterpret_cast<const float2*>(&s_sc[0][sm_row][j0]);
        const float2 w1 = *reinterpret_cast<const float2*>(&s_sc[1][sm_row][j0]);
        const float2 w2 = *reinterpret_cast<const float2*>(&s_sc[2][sm_row][j0]);
        const float2 w3 = *reinterpret_cast<const float2*>(&s_sc[3][sm_row][j0]);
        const float s0 = (((w0.x + w1.x) + w2.x) + w3.x) * row_qsc * s_ksc[j0];
        const float s1 = (((w0.y + w1.y) + w2.y) + w3.y) * row_qsc * s_ksc[j0 + 1];
        const int kp0 = kp_base + j0;
        const bool ok0 = (kp0 < row_len) && (kp0 < kp_end);
        const bool ok1 = (kp0 + 1 < row_len) && (kp0 + 1 < kp_end);
        int any = (ok0 || ok1) ? 1 : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) any |= __shfl_xor_sync(0xffffffffu, any, off);
        const float row_max = shfl_xor8_max_v20_sm120(fmaxf(ok0 ? s0 : -3.402823466e+38f, ok1 ? s1 : -3.402823466e+38f));
        const float new_m = (l_sum > 0.0f) ? fmaxf(m_max, row_max) : row_max;
        const float alpha_raw = (l_sum > 0.0f) ? __expf(m_max - new_m) : 0.0f;
        const float p0 = ok0 ? __expf(s0 - new_m) : 0.0f;
        const float p1 = ok1 ? __expf(s1 - new_m) : 0.0f;
        float tile_l = p0 + p1;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) tile_l += __shfl_xor_sync(0xffffffffu, tile_l, off);
        const float pv0 = p0 * s_vsc[j0];
        const float pv1 = p1 * s_vsc[j0 + 1];
        const float pv_max = shfl_xor8_max_v20_sm120(fmaxf(fabsf(pv0), fabsf(pv1)));
        const float inv_pv = (pv_max > 0.0f) ? (1.0f / pv_max) : 0.0f;
        float alpha = 1.0f;
        float pvs = 0.0f;
        __half2_raw ph;
        ph.x = 0;
        ph.y = 0;
        if (any != 0) {
            alpha = alpha_raw;
            pvs = pv_max;
            l_sum = l_sum * alpha_raw + tile_l;
            m_max = new_m;
            ph = __floats2half2_rn(pv0 * inv_pv, pv1 * inv_pv);
        }
        *reinterpret_cast<uint32_t*>(&s_p[sm_row * V20_P_STRIDE + j0]) =
            static_cast<uint32_t>(ph.x) | (static_cast<uint32_t>(ph.y) << 16);
        if ((lane & 7) == 0) {
            s_alpha[sm_row] = alpha;
            s_pvs[sm_row] = pvs;
        }
        __syncthreads();

        // O = O * alpha + (P . V) * pv_max over this warp's 8 n8 column tiles.
        const float al_lo = s_alpha[g];
        const float al_hi = s_alpha[g + 8];
        const float pv_lo = s_pvs[g];
        const float pv_hi = s_pvs[g + 8];
        const uint32_t pa0 = lds_u32_v20_sm120(&s_p[g * V20_P_STRIDE + 2 * t]);
        const uint32_t pa1 = lds_u32_v20_sm120(&s_p[(g + 8) * V20_P_STRIDE + 2 * t]);
        const uint32_t pa2 = lds_u32_v20_sm120(&s_p[g * V20_P_STRIDE + 2 * t + 8]);
        const uint32_t pa3 = lds_u32_v20_sm120(&s_p[(g + 8) * V20_P_STRIDE + 2 * t + 8]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int n = (warp_id << 6) + (nt << 3) + g;
            const uint32_t b0 = pack_h2_v20_sm120(s_kv[(2 * t) * V20_KV_STRIDE + n], s_kv[(2 * t + 1) * V20_KV_STRIDE + n]);
            const uint32_t b1 = pack_h2_v20_sm120(s_kv[(2 * t + 8) * V20_KV_STRIDE + n], s_kv[(2 * t + 9) * V20_KV_STRIDE + n]);
            float d0, d1, d2, d3;
            mma_m16n8k16_f16_v17_sm120(pa0, pa1, pa2, pa3, b0, b1, d0, d1, d2, d3);
            o_acc[nt][0] = fmaf(d0, pv_lo, o_acc[nt][0] * al_lo);
            o_acc[nt][1] = fmaf(d1, pv_lo, o_acc[nt][1] * al_lo);
            o_acc[nt][2] = fmaf(d2, pv_hi, o_acc[nt][2] * al_hi);
            o_acc[nt][3] = fmaf(d3, pv_hi, o_acc[nt][3] * al_hi);
        }
        __syncthreads();
    }

    if ((lane & 7) == 0) {
        s_lsum[sm_row] = l_sum;
        s_mmax[sm_row] = m_max;
    }
    __syncthreads();

    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int row = g + (hr << 3);
        const int tok = tok_pair * 2 + hr;
        if (tok < B) {
            const int qh = kvh * 8 + g;
            const float l = s_lsum[row];
            if (num_splits == 1) {
                const float l_den = fmaxf(l, 1e-6f);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    const size_t out_idx = ((size_t)tok * 16 + qh) * 256 + d;
                    const float v0 = (o_acc[nt][hr * 2] / l_den) * sigmoid_f(gate_in[out_idx]);
                    const float v1 = (o_acc[nt][hr * 2 + 1] / l_den) * sigmoid_f(gate_in[out_idx + 1]);
                    *reinterpret_cast<float2*>(&out[out_idx]) = make_float2(v0, v1);
                    if (out_fp16 != nullptr) {
                        *reinterpret_cast<__half2*>(&out_fp16[out_idx]) = __floats2half2_rn(v0, v1);
                    }
                }
            } else {
                const size_t head_slot = ((size_t)tok * 16 + qh) * num_splits + split_id;
                const bool live = l > 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    *reinterpret_cast<float2*>(&partial_out[head_slot * 256 + d]) = live
                        ? make_float2(o_acc[nt][hr * 2], o_acc[nt][hr * 2 + 1])
                        : make_float2(0.0f, 0.0f);
                }
                if (warp_id == 0 && t == 0) {
                    partial_m[head_slot] = live ? s_mmax[row] : -3.402823466e+38f;
                    partial_l[head_slot] = l;
                }
            }
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// V21 (Wave 11A): target hc.down + hc.up mix in ONE launch, DFlash2 GQA 8:1 BF16 Tensor Core
// sliding attention, the 256-thread L2::evict_last shortlist lm_head and the DFlash2 conv_proj
// GEMV + grouped conv fused through a last-block arrival counter.
// CPU references: `fused_ops::fused_hc_down_up_mix_tc_b8_v21_ref` (+ `hc_down_up_arrival_v21_ref`),
// `fused_ops::dflash2_attn_sliding_bf16_tc_b8_v21_ref`,
// `fused_ops::gemv_nvfp4_shortlist_lmhead_topk_fast_v21_ref`,
// `fused_ops::dflash2_conv_proj_and_grouped_conv_v21_ref` (+ `arrival_counter_v21_ref`).
// ============================================================================

// 1. hc_down_nvfp4_tc_splitk_v18_sm120 (N = 256, K = 8192) + fused_hc_up_mix_tc_b8_v18_sm120 in one
//    128-block launch (both kernels already ran 128 blocks, so 80 launches per round disappear):
//    - Phase 1: block = (row tile blockIdx.x & 15, K split blockIdx.x >> 4); the 8th split of a tile
//      to arrive on done_u32[tile] sums the 8 FP32 partials in split order, scales once and writes
//      x_low_fp16 = fp16(silu(0.25 hc_down)) (exactly the FP16 the V18 hc_up kernel staged), re-arms
//      done_u32[tile] and bumps done_u32[16].
//    - Grid barrier: thread 0 of every block polls done_u32[16] until all 16 tiles are closed. All
//      128 blocks must be co-resident: 128 threads, <= 16 KiB SMEM and <= 128 registers keep 4
//      blocks per SM (192 slots on 48-SM GB10, 680 on 170-SM RTX 5090), so no block can wait on a
//      block that never gets scheduled.
//    - Phase 2: every block stages x_low (L2 reads), counts itself out on done_u32[17] (the 128th
//      resets [16] and [17], after which no block reads [16] again), then runs the V18 4-stream hc_up
//      tile of output columns blockIdx.x * 16 .. +15.
//    done_u32[18] is zeroed once at allocation and returns to all-zero after every launch.
// Grid: (128, 1, 1), Block: (128, 1, 1). 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void fused_hc_down_up_mix_tc_b8_v21_sm120(
    const uint8_t* __restrict__ W_down_u8,    // [256, 4096] packed NVFP4 (K = 8192)
    const uint8_t* __restrict__ W_down_scale, // [256, 512] FP8 E4M3
    float down_tensor_scale,
    const __half* X_fp16,                     // [B, 8192] (aliases out_fp16: no __restrict__)
    const uint8_t* __restrict__ W_up_u8,      // [8192, 128] packed NVFP4 (K = 256)
    const uint8_t* __restrict__ W_up_scale,   // [8192, 16] FP8 E4M3
    float up_tensor_scale,
    const float* __restrict__ normed,         // [B, 8192] f32
    float* __restrict__ out,                  // [B, 2048] f32
    __half* out_fp16,                         // [B, 2048] fp16 (nullable, aliases X_fp16)
    float* __restrict__ partials_f32,         // [8, 8, 256] f32 split-K scratch
    __half* __restrict__ x_low_fp16,          // [B, 256] fp16 silu(0.25 * x_low) hand-off
    uint32_t* __restrict__ done_u32,          // [18] u32: [0, 16) split counts, [16] tiles closed, [17] exits
    int B,                                    // 1 <= B <= 8
    int _reserved_n                           // must be 256
) {
    __shared__ __align__(16) __half s_low[8][272];
    __shared__ __align__(16) float s_red[4][4][32][4];
    __shared__ int is_last_split;
    // Grid-uniform guards: every block returns together, so none is left waiting at the barrier.
    if (_reserved_n != 256 || gridDim.x != 128 || B < 1 || B > 8) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // ---- Phase 1: hc.down split-K tile ----
    const int row_tile = blockIdx.x & 15;
    const int split = blockIdx.x >> 4;
    const int row_base = row_tile * 16;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(
        W_down_u8 + (size_t)split * 512, W_down_scale + (size_t)split * 64, 256, 8192, row_base, warp_id, lane
    );
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, X_fp16 + (size_t)split * 1024, 8192, 1024, B, warp_id, lane, acc);

    tc_tile_stash_v17_sm120(s_red[0], acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (col < B) {
        partials_f32[((size_t)split * 8 + col) * 256 + row] = tc_tile_sum_v17_sm120(s_red[0], l, j);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        is_last_split = (atomicAdd(&done_u32[row_tile], 1u) == 7u) ? 1 : 0;
    }
    __syncthreads();
    if (is_last_split) {
        __threadfence();
        if (col < B) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                sum += __ldcg(&partials_f32[((size_t)s * 8 + col) * 256 + row]);
            }
            const float val = sum * down_tensor_scale;
            x_low_fp16[(size_t)col * 256 + row] = __float2half_rn(silu_f(val * 0.25f));
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            done_u32[row_tile] = 0u;
            __threadfence();
            atomicAdd(&done_u32[16], 1u);
        }
    }

    // hc.up streams (static weights) issue their first chunk while the barrier drains.
    const int col_base = blockIdx.x * 16;
    Nvfp4TcStreamV17Sm120 up[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        up[s] = nvfp4_tc_begin_v17_sm120(W_up_u8, W_up_scale, 8192, 256, s * 2048 + col_base, warp_id, lane);
    }

    // ---- Grid barrier: all 16 row tiles of x_low written ----
    if (tid == 0) {
        while (atomicAdd(&done_u32[16], 0u) < 16u) {
            __nanosleep(32);
        }
    }
    __syncthreads();
    __threadfence();

    // ---- Phase 2: hc.up 4-stream mix ----
    for (int i = tid; i < B * 256; i += 128) {
        s_low[i >> 8][i & 255] = __ldcg(&x_low_fp16[i]);
    }
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&done_u32[17], 1u) == 127u) {
            done_u32[16] = 0u;
            done_u32[17] = 0u;
            __threadfence();
        }
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a[4];
        nvfp4_tc_accum_v17_sm120(up[s], &s_low[0][0], 272, 256, B, warp_id, lane, a);
        tc_tile_stash_v17_sm120(s_red[s], a, tid);
    }
    __syncthreads();
    pdl_launch_dependents();

    const int tok = col;
    const int ocol = col_base + (l >> 2) + ((j >> 1) << 3);
    if (tok < B) {
        float contrib = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float gate = sigmoid_f(tc_tile_sum_v17_sm120(s_red[s], l, j) * up_tensor_scale);
            contrib = fmaf(gate, normed[(size_t)tok * 8192 + s * 2048 + ocol], contrib);
        }
        const float val = contrib * 0.25f;
        const size_t idx = (size_t)tok * 2048 + ocol;
        out[idx] = val;
        if (out_fp16 != nullptr) {
            out_fp16[idx] = __float2half_rn(val);
        }
    }
}

// 2. DFlash2 sliding-window (2048) attention on m16n8k16 .bf16 (drop-in ABI of
//    dflash2_attn_sliding_bf16_v15_sm120, same partial layout as dflash2_attn_splitkv_reduce_v15_sm120).
//    Block (kvh, split, tok_pair) owns 16 MMA rows m -> (qb = 2 tok_pair + m / 8, qh = 8 kvh + m % 8),
//    so the 2 KV heads are read once per 16 query heads instead of once per head. The split range
//    is cut from the union window of tok0 = 2 tok_pair; split 0 also walks the B block keys. Per
//    16-key tile (K / V double-buffered in SMEM, one barrier per tile) every warp computes the full
//    16 x 16 FP32 score tile (8 k-steps x 2 n-tiles, Q fragments in registers), masks per row
//    (own window start, causal kb <= qb), runs the online softmax from m = -1e30 and feeds P (BF16)
//    straight from the score registers into P . V on its own 32 output dims (4 n8 tiles), so P
//    never touches SMEM. Rows / splits without keys write (m, l, acc) = (-1e30, 0, 0).
//    B = 2 * gridDim.z, so B must be even (DFlash2 always runs B = 8).
// Grid: (2, num_splits, B / 2), Block: (128, 1, 1).
#define V21_ATTN_STRIDE 136

__device__ __forceinline__ uint32_t lds_u32_bf16_v21_sm120(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t pack_bf16x2_v21_sm120(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) | (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

// FP32 pair -> BF16x2 bits (low half = lo); returns the two rounded values' sum for `l`.
__device__ __forceinline__ uint32_t f2_to_bf16x2_v21_sm120(float lo, float hi, float& rsum) {
    const __nv_bfloat162_raw r = __floats2bfloat162_rn(lo, hi);
    rsum += __uint_as_float(static_cast<uint32_t>(r.x) << 16) + __uint_as_float(static_cast<uint32_t>(r.y) << 16);
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

// Thread tid loads dims (tid & 7) * 16 .. +15 of tile key idx (tid >> 3 offset applied by caller).
__device__ __forceinline__ void attn_kv_ld_v21_sm120(
    const __nv_bfloat16* __restrict__ qkv_blk, const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring, int idx, int n_ctx, int total, int k_beg, int kvh, int c,
    uint4 (&kr)[2], uint4 (&vr)[2]
) {
    const uint4* kp;
    const uint4* vp;
    if (idx < n_ctx) {
        const size_t off = ((size_t)((k_beg + idx) & 2047) * 2 + kvh) * 128 + c * 16;
        kp = reinterpret_cast<const uint4*>(k_ring + off);
        vp = reinterpret_cast<const uint4*>(v_ring + off);
    } else if (idx < total) {
        const size_t off = (size_t)(idx - n_ctx) * 2560 + kvh * 128 + c * 16;
        kp = reinterpret_cast<const uint4*>(qkv_blk + off + 2048);
        vp = reinterpret_cast<const uint4*>(qkv_blk + off + 2304);
    } else {
        kr[0] = kr[1] = vr[0] = vr[1] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    kr[0] = kp[0];
    kr[1] = kp[1];
    vr[0] = vp[0];
    vr[1] = vp[1];
}

extern "C" __global__ __launch_bounds__(128, 4) void dflash2_attn_sliding_bf16_tc_b8_v21_sm120(
    const __nv_bfloat16* __restrict__ qkv_blk, // [B, 2560] (Q: 0..2048, K: 2048..2304, V: 2304..2560)
    const __nv_bfloat16* __restrict__ k_ring,  // [2048, 2, 128] bf16 ring buffer
    const __nv_bfloat16* __restrict__ v_ring,  // [2048, 2, 128] bf16 ring buffer
    const int32_t* __restrict__ d_prefix_len,  // [1] i32
    __nv_bfloat16* __restrict__ out,           // [B, 16, 128] bf16 (num_splits == 1)
    float* __restrict__ partial_out,           // [B, 16, num_splits, 128] f32
    float* __restrict__ partial_m,             // [B, 16, num_splits] f32
    float* __restrict__ partial_l,             // [B, 16, num_splits] f32
    int num_splits,
    int is_causal
) {
    __shared__ __align__(16) __nv_bfloat16 s_k[2][16 * V21_ATTN_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 s_v[2][16 * V21_ATTN_STRIDE];
    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    const int tok_pair = blockIdx.z;
    const int B = gridDim.z * 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const float scale = rsqrtf(128.0f);
    if (kvh > 1 || B > 8) return;

    pdl_wait_primary();
    const int prefix = d_prefix_len[0];
    const int qb0 = tok_pair * 2;
    const int qb1 = qb0 + 1;
    const int min_ctx_start = max(0, prefix + qb0 - 2047);
    const int ctx_count = max(0, prefix - min_ctx_start);
    const int per = (ctx_count + num_splits - 1) / num_splits;
    const int k_beg = min(prefix, min_ctx_start + split * per);
    const int k_end = min(prefix, k_beg + per);
    const int n_ctx = max(0, k_end - k_beg);
    const int total = n_ctx + ((split == 0) ? B : 0);
    const int start0 = max(0, prefix + qb0 - 2047);
    const int start1 = max(0, prefix + qb1 - 2047);

    // Q fragments of the 16 rows (row g: token qb0, row g + 8: token qb1; head 8 kvh + g).
    const __nv_bfloat16* q0 = qkv_blk + (size_t)qb0 * 2560 + (kvh * 8 + g) * 128 + 2 * t;
    const __nv_bfloat16* q1 = q0 + 2560;
    uint32_t qf[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        qf[ks][0] = lds_u32_bf16_v21_sm120(q0 + ks * 16);
        qf[ks][1] = lds_u32_bf16_v21_sm120(q1 + ks * 16);
        qf[ks][2] = lds_u32_bf16_v21_sm120(q0 + ks * 16 + 8);
        qf[ks][3] = lds_u32_bf16_v21_sm120(q1 + ks * 16 + 8);
    }

    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    float o[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;

    const int ld_j = tid >> 3;
    const int ld_c = tid & 7;
    const int n_tiles = (total + 15) >> 4;
    uint4 kr[2], vr[2];
    if (n_tiles > 0) attn_kv_ld_v21_sm120(qkv_blk, k_ring, v_ring, ld_j, n_ctx, total, k_beg, kvh, ld_c, kr, vr);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int buf = tile & 1;
        __nv_bfloat16* sk = s_k[buf];
        __nv_bfloat16* sv = s_v[buf];
        uint4* dk = reinterpret_cast<uint4*>(sk + ld_j * V21_ATTN_STRIDE + ld_c * 16);
        uint4* dv = reinterpret_cast<uint4*>(sv + ld_j * V21_ATTN_STRIDE + ld_c * 16);
        dk[0] = kr[0];
        dk[1] = kr[1];
        dv[0] = vr[0];
        dv[1] = vr[1];
        __syncthreads();
        if (tile + 1 < n_tiles) {
            attn_kv_ld_v21_sm120(qkv_blk, k_ring, v_ring, (tile + 1) * 16 + ld_j, n_ctx, total, k_beg, kvh, ld_c, kr, vr);
        }

        // S = Q . K^T (16 rows x 16 keys), FP32.
        float sc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const __nv_bfloat16* kp = sk + (nt * 8 + g) * V21_ATTN_STRIDE + ks * 16 + 2 * t;
                mma_m16n8k16_bf16_v17_sm120(
                    qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                    lds_u32_bf16_v21_sm120(kp), lds_u32_bf16_v21_sm120(kp + 8), sc[nt]
                );
            }
        }

        // Mask: key idx < n_ctx is ring position k_beg + idx (row window start), else block key.
        float mx0 = -INFINITY, mx1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int idx = tile * 16 + nt * 8 + 2 * t + e;
                bool ok0, ok1;
                if (idx < n_ctx) {
                    ok0 = (k_beg + idx) >= start0;
                    ok1 = (k_beg + idx) >= start1;
                } else if (idx < total) {
                    const int kb = idx - n_ctx;
                    ok0 = !is_causal || kb <= qb0;
                    ok1 = !is_causal || kb <= qb1;
                } else {
                    ok0 = ok1 = false;
                }
                sc[nt][e] = ok0 ? sc[nt][e] * scale : -INFINITY;
                sc[nt][2 + e] = ok1 ? sc[nt][2 + e] * scale : -INFINITY;
                mx0 = fmaxf(mx0, sc[nt][e]);
                mx1 = fmaxf(mx1, sc[nt][2 + e]);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0);
        const float mn1 = fmaxf(m1, mx1);
        const float c0 = __expf(m0 - mn0);
        const float c1 = __expf(m1 - mn1);
        m0 = mn0;
        m1 = mn1;

        // P (BF16) as the A fragment of P . V: a0 / a2 = row g keys (2t | 2t + 8), a1 / a3 = row g + 8.
        float ps0 = 0.0f, ps1 = 0.0f;
        const uint32_t pa0 = f2_to_bf16x2_v21_sm120(__expf(sc[0][0] - mn0), __expf(sc[0][1] - mn0), ps0);
        const uint32_t pa1 = f2_to_bf16x2_v21_sm120(__expf(sc[0][2] - mn1), __expf(sc[0][3] - mn1), ps1);
        const uint32_t pa2 = f2_to_bf16x2_v21_sm120(__expf(sc[1][0] - mn0), __expf(sc[1][1] - mn0), ps0);
        const uint32_t pa3 = f2_to_bf16x2_v21_sm120(__expf(sc[1][2] - mn1), __expf(sc[1][3] - mn1), ps1);
        l0 = fmaf(l0, c0, ps0);
        l1 = fmaf(l1, c1, ps1);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] *= c0;
            o[nt][1] *= c0;
            o[nt][2] *= c1;
            o[nt][3] *= c1;
            const int n = warp * 32 + nt * 8 + g;
            const uint32_t b0 = pack_bf16x2_v21_sm120(sv[(2 * t) * V21_ATTN_STRIDE + n], sv[(2 * t + 1) * V21_ATTN_STRIDE + n]);
            const uint32_t b1 = pack_bf16x2_v21_sm120(sv[(2 * t + 8) * V21_ATTN_STRIDE + n], sv[(2 * t + 9) * V21_ATTN_STRIDE + n]);
            mma_m16n8k16_bf16_v17_sm120(pa0, pa1, pa2, pa3, b0, b1, o[nt]);
        }
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

    const int qh = kvh * 8 + g;
    const int r0 = qb0 * 16 + qh;
    const int r1 = qb1 * 16 + qh;
    const int idx0 = r0 * num_splits + split;
    const int idx1 = r1 * num_splits + split;
    if (partial_out != nullptr) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int d = warp * 32 + nt * 8 + 2 * t;
            *reinterpret_cast<float2*>(&partial_out[(size_t)idx0 * 128 + d]) = make_float2(o[nt][0], o[nt][1]);
            *reinterpret_cast<float2*>(&partial_out[(size_t)idx1 * 128 + d]) = make_float2(o[nt][2], o[nt][3]);
        }
        if (warp == 0 && t == 0) {
            partial_m[idx0] = m0;
            partial_l[idx0] = l0;
            partial_m[idx1] = m1;
            partial_l[idx1] = l1;
        }
    }
    if (num_splits == 1 && out != nullptr) {
        const float inv0 = (l0 > 0.0f) ? 1.0f / l0 : 0.0f;
        const float inv1 = (l1 > 0.0f) ? 1.0f / l1 : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int d = warp * 32 + nt * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)r0 * 128 + d]) = __floats2bfloat162_rn(o[nt][0] * inv0, o[nt][1] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)r1 * 128 + d]) = __floats2bfloat162_rn(o[nt][2] * inv1, o[nt][3] * inv1);
        }
    }
    pdl_launch_dependents();
}

// 3. Shortlist lm_head Stage-1 Top-K (drop-in ABI and partial layout of
//    gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120) at 2 x 8 warps per SM: warp w of block blk
//    scores shortlist entries idx = blk * 8 + w, + 8 gridDim.x, ... (row = shortlist_ids[idx], the
//    GLOBAL vocab id kept as the Top-K id) against X_fp16 staged once in swizzled SMEM; weights and
//    scales use L2::evict_last so the shortlist rows stay resident in L2 across draft rounds. The
//    register Top-K, fast reject and the parallel per-token warp merge are those of
//    gemv_nvfp4_lmhead_topk_fast_v19_sm120. Requires K % 32 == 0 and K <= 2048.
// Grid: (340, 1, 1) (up to 510), Block: (256, 1, 1).
__device__ __forceinline__ uint16_t ld_evict_last_u16_v21_sm120(const uint16_t* ptr) {
    uint16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last_sm120();
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(ptr), "l"(pol));
#else
    v = *ptr;
#endif
    return v;
}

__device__ __forceinline__ __half2 fp4x2_of_u4_v21_sm120(const uint4& raw, int i) {
    const uint32_t w = (i < 4) ? raw.x : (i < 8) ? raw.y : (i < 12) ? raw.z : raw.w;
    return decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((w >> ((i & 3) << 3)) & 0xFFu));
}

// One 32-weight chunk c (two block-16 groups, scales sc_pair) against every staged token.
__device__ __forceinline__ void shortlist_chunk_v21_sm120(
    const uint4& raw, uint16_t sc_pair, int c, const uint4 (&s_x)[8][256], int B, float (&acc)[8]
) {
    const float2 sc = fp8x2_to_f2(sc_pair);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const __half2 w0 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 0);
        const __half2 w1 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 1);
        const __half2 w2 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 2);
        const __half2 w3 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 3);
        const __half2 w4 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 4);
        const __half2 w5 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 5);
        const __half2 w6 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 6);
        const __half2 w7 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 7);
        const int s_lo = smem_x_swiz_u4_sm120(c, 2 * h);
        const int s_hi = smem_x_swiz_u4_sm120(c, 2 * h + 1);
        const float s = h ? sc.y : sc.x;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) acc[b] = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[b], s_lo, s_hi, s, acc[b]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,          // [B, K]
    const int32_t* __restrict__ shortlist_ids,  // [shortlist_len] global vocab ids
    int shortlist_len,
    int K,
    int B,                                      // 1..=8
    int top_k,                                  // 1..=32
    float* __restrict__ partial_vals,           // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids           // [B, gridDim.x, top_k]
) {
    if (B < 1 || B > 8 || shortlist_len <= 0 || top_k <= 0 || K <= 0 || K > 2048 || (K & 31) != 0 || blockDim.x != 256) return;

    const int tid = threadIdx.x;
    constexpr int num_warps = 8;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ union {
        __align__(16) uint4 s_x[8][256];   // 8 tokens x 2048 FP16 (swizzled)
        struct {
            float v[8][8][32];             // [token][warp] Top-K values
            int32_t i[8][8][32];           // [token][warp] Top-K ids
        } m;
    } smem;
    __shared__ float s_cur_min[8][8];

    pdl_wait_primary();
    pdl_launch_dependents();

    if (lane < 8) s_cur_min[warp_id][lane] = neg_inf;
    const int tile_u4 = K >> 3;
    for (int bi = 0; bi < B; ++bi) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
        for (int u = tid; u < tile_u4; u += 256) {
            smem.s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
        }
    }
    __syncthreads();

    float tk_v[8];
    int32_t tk_i[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        tk_v[b] = neg_inf;
        tk_i[b] = 0x7fffffff;
    }
    int fill_cnt = 0;
    const int k_vec = K >> 5;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t row_scales = (size_t)(K >> 4);

    for (int idx = blockIdx.x * 8 + warp_id; idx < shortlist_len; idx += gridDim.x * 8) {
        const int32_t row = shortlist_ids[idx];
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * row_bytes);
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * row_scales);
        float acc[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) acc[b] = 0.0f;
        for (int c = lane; c < k_vec; c += 64) {
            const bool has2 = c + 32 < k_vec;
            const uint4 raw0 = ld_evict_last_u4_sm120(w_row + c);
            const uint16_t sc0 = ld_evict_last_u16_v21_sm120(s_row + c);
            uint4 raw1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sc1 = 0;
            if (has2) {
                raw1 = ld_evict_last_u4_sm120(w_row + c + 32);
                sc1 = ld_evict_last_u16_v21_sm120(s_row + c + 32);
            }
            shortlist_chunk_v21_sm120(raw0, sc0, c, smem.s_x, B, acc);
            if (has2) shortlist_chunk_v21_sm120(raw1, sc1, c + 32, smem.s_x, B, acc);
        }

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) {
                if (eff_k == 1) {
                    const float val = warp_reduce_sum(acc[b]) * tensor_scale;
                    if (lane == 0) argmax_update_sm120(tk_v[b], tk_i[b], val, row);
                } else {
                    const float val = warp_reduce_sum_all_sm120(acc[b]) * tensor_scale;
                    float cm = s_cur_min[warp_id][b];
                    if (fill_cnt < eff_k || val > cm) {
                        int fc = fill_cnt;
                        warp_topk_insert_sm120(val, row, eff_k, lane, tk_v[b], tk_i[b], cm, fc);
                        if (lane == 0) s_cur_min[warp_id][b] = cm;
                    }
                }
            }
        }
        if (eff_k > 1) {
            __syncwarp();
            if (fill_cnt < eff_k) ++fill_cnt;
        }
    }

    // All warps are done with smem.s_x before the unioned smem.m stash overwrites it.
    __syncthreads();
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < B) lmhead_stash_v19_sm120(tk_v[b], tk_i[b], eff_k, lane, smem.m.v[b][warp_id], smem.m.i[b][warp_id]);
    }
    __syncthreads();

    for (int b = warp_id; b < B; b += num_warps) {
        const size_t out_off = ((size_t)b * gridDim.x + blockIdx.x) * (size_t)top_k;
        lmhead_warp_merge_v19_sm120(
            smem.m.v[b], smem.m.i[b], eff_k, top_k, lane, num_warps,
            partial_vals + out_off, partial_ids + out_off
        );
    }
}

// 4. dflash2_gemv_bf16_tc_b8_v18_sm120 (conv_proj [512, 2048] -> BF16 coeffs_all [B, 512], both
//    sides) + dflash2_grouped_conv_v15_sm120 (side) in one launch: every block runs its V18 16-row
//    tile and counts itself in on conv_done; only the block that reads 31 (the last of the 32)
//    re-arms the counter and applies the grouped conv to all B x 2048 elements, reading the fresh
//    coefficients from L2. No block ever waits on another, so it cannot deadlock on any GPU.
// Grid: (N / 16 = 32, 1, 1), Block: (128, 1, 1). N = 512, K = 2048, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_conv_proj_and_grouped_conv_v21_sm120(
    const __nv_bfloat16* __restrict__ W_proj,      // [512, 2048] BF16
    const __nv_bfloat16* __restrict__ X,           // [B, 2048] BF16 (b_norm)
    __nv_bfloat16* __restrict__ coeffs_all,        // [B, 512] BF16 = [B, 2 sides, 2 taps, 128]
    const __nv_bfloat16* __restrict__ base_kernel, // [4, 2048] BF16
    __nv_bfloat16* __restrict__ conv_out,          // [B, 2048] BF16 grouped conv output of `side`
    uint32_t* __restrict__ conv_done,              // [1] u32 (zeroed at alloc, self-resetting)
    int N,                                         // 512
    int K,                                         // 2048
    int B,                                         // 1..=8
    int side,                                      // 0 or 1
    int block_size                                 // 8
) {
    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ uint32_t s_arrived;
    if (N != 512 || (int)gridDim.x != (N >> 4) || K != 2048 || B < 1 || B > 8 || side < 0 || side > 1 || block_size <= 0) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = blockIdx.x * 16;

    const __nv_bfloat16* w_lo = W_proj + (size_t)(row_base + g) * K;
    const __nv_bfloat16* w_hi = W_proj + (size_t)(row_base + g + 8) * K;
    const bool tok = g < B;
    const __nv_bfloat16* xg = X + (size_t)(tok ? g : 0) * K;
    const int n_chunks = K >> 6;

    uint4 wl0, wl1, wh0, wh1;
    {
        const uint4* pl = reinterpret_cast<const uint4*>(w_lo + (warp_id << 6) + (t << 4));
        const uint4* ph = reinterpret_cast<const uint4*>(w_hi + (warp_id << 6) + (t << 4));
        wl0 = ld_cs_u4_sm120(pl);
        wl1 = ld_cs_u4_sm120(pl + 1);
        wh0 = ld_cs_u4_sm120(ph);
        wh1 = ld_cs_u4_sm120(ph + 1);
    }

    pdl_wait_primary();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        if (c + 4 < n_chunks) {
            const uint4* pl = reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6) + (t << 4));
            const uint4* ph = reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6) + (t << 4));
            wl0 = ld_cs_u4_sm120(pl);
            wl1 = ld_cs_u4_sm120(pl + 1);
            wh0 = ld_cs_u4_sm120(ph);
            wh1 = ld_cs_u4_sm120(ph + 1);
        }
        uint4 xa = make_uint4(0u, 0u, 0u, 0u);
        uint4 xb = make_uint4(0u, 0u, 0u, 0u);
        if (tok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xg + (c << 6) + (t << 4));
            xa = xp[0];
            xb = xp[1];
        }
        const uint32_t xq[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mma_m16n8k16_bf16_v17_sm120(lq[2 * j], hq[2 * j], lq[2 * j + 1], hq[2 * j + 1], xq[2 * j], xq[2 * j + 1], acc);
        }
    }

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (col < B) {
        coeffs_all[(size_t)col * 512 + row] = __float2bfloat16(tc_tile_sum_v17_sm120(s_red, l, j));
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_arrived = atomicAdd(conv_done, 1u);
    __syncthreads();

    if (s_arrived == static_cast<uint32_t>((N >> 4) - 1)) {
        if (tid == 0) *conv_done = 0u;
        __threadfence();
        for (int idx = tid; idx < B * 2048; idx += 128) {
            const int b = idx >> 11;
            const int h = idx & 2047;
            const int gr = h >> 4;
            const float delta0 = __bfloat162float(__ldcg(&coeffs_all[((b * 2 + side) * 2 + 0) * 128 + gr]));
            const float b0 = __bfloat162float(base_kernel[(side * 2 + 0) * 2048 + h]);
            float val = (b0 + delta0) * __bfloat162float(X[(size_t)b * 2048 + h]);
            if (b % block_size >= 1) {
                const float delta1 = __bfloat162float(__ldcg(&coeffs_all[((b * 2 + side) * 2 + 1) * 128 + gr]));
                const float b1 = __bfloat162float(base_kernel[(side * 2 + 1) * 2048 + h]);
                val = fmaf(b1 + delta1, __bfloat162float(X[(size_t)(b - 1) * 2048 + h]), val);
            }
            conv_out[(size_t)b * 2048 + h] = __float2bfloat16(val);
        }
    }
    pdl_launch_dependents();
}


// ============================================================================
// Wave 1 (V25): RTX PRO 6000 Multi-Slot Batched Speculative Decoding (C=1..64)
// ============================================================================
#include "qwen4_sm120_pro6000_dflash2.cuh"
#include "qwen4_sm120_pro6000_verify.cuh"

// ============================================================================
// Wave 2 (V26): Native Blackwell W4A4 NVFP4 Prefill MoE + QSA Sparse Indexer
// ============================================================================
#include "qwen4_sm120_prefill_v26.cuh"

// ============================================================================
// Wave 3 (V27): Fused NVFP4 TC lm_head Top-32 + 16-Token TC Chunked GDN Prefill
// ============================================================================
#include "qwen4_sm120_v27_lmhead_gdn.cuh"

// ============================================================================
// Wave 4 (V28): BF16 TC shared_down + Adaptive M=16 W4A16 MoE + Full-Warp GDN
// ============================================================================
#include "qwen4_sm120_v28_decode.cuh"
#include "qwen4_sm120_v28_prefill.cuh"

// ============================================================================
// Track K (V29): BF16 shared-gate dot + wide HC inject / up_mix + 32-V-block lm_head
//                + K <= 16 multi-slot stochastic verify + device-length shortlist lm_head
// ============================================================================
#include "qwen4_sm120_v29.cuh"

// ============================================================================
// Track W6-K (V30): B <= 16 decode / verify kernels (two-slab NVFP4 Tensor Core tiles, 4-token
//                   FP8 attention CTAs, PLE conv history, 2-warp GDN recurrence, W4A4 m16 MoE)
// ============================================================================
#include "qwen4_sm120_v30.cuh"

// ============================================================================
// Wave 9 (V31): Pre-top-32 grammar-masked lm_head, 64-row-tile W4A4 prefill MoE,
//               and single-pass B <= 16 NVFP4 dense GEMV
// ============================================================================
#include "qwen4_sm120_v31.cuh"

// ============================================================================
// Wave V9 (V32): Roofline 16-lane uint4 + SMEM-cached B <= 8 MoE down_proj
// ============================================================================
#include "qwen4_sm120_v32.cuh"
#include "qwen4_sm120_v33.cuh"
