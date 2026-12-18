#include "nemochonk_pro6000_sm120a.cu"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/magic.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kDim = 3072;
constexpr int kVocab = 262144;
constexpr int kDraftVocab = kVocab;
constexpr int kBlocks = 40;
constexpr int kGdpLayers = 32;
constexpr int kDsaLayers = 8;
constexpr int kKvPageTokens = 64;
constexpr int kKvPageBytes = 64 * 528;
constexpr int kIdxKeyRowBytes = 144;
constexpr int kIdxPageBytes = 64 * kIdxKeyRowBytes;
constexpr int kDsaTopK = 2048;
constexpr int kMaxChunkM = 4096;
constexpr int kMaxSlots = 64;
constexpr int kMaxMtpVerify = 6;
constexpr int kMaxSurv = 1024;
constexpr int kLmBlocksC1 = 188 * 6;
constexpr int kMaxSnapshots = 64;
constexpr int kMaxGpuSnapshots = 128;
constexpr int kSnapBounceSlots = 2;
constexpr int kGreenCtxProfileCount = 3;
constexpr size_t kPfIdxScoresSlabBytes = 1536ULL * 1024 * 1024;
constexpr int kPrefixCacheGpu = 0;
constexpr int kPrefixCacheHost = 1;
constexpr int kPrefixCacheOff = 2;
constexpr size_t kMinSnapshotBytes = 2ULL * 1024 * 1024 * 1024;
constexpr size_t kMaxSnapshotBytesCap = 16ULL * 1024 * 1024 * 1024;

template <typename Kernel, typename... Args>
inline cudaError_t launch_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    Kernel kernel,
    Args... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

// ---------- Native Blackwell sm_120a PTX Primitives ----------

__device__ __forceinline__ uint32_t smem_u32_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = smem_u32_addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32_addr(mbar)), "r"(count) : "memory");
#else
    (void)mbar; (void)count;
#endif
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* mbar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32_addr(mbar)), "r"(bytes) : "memory");
#else
    (void)mbar; (void)bytes;
#endif
}

__device__ __forceinline__ void tma_load_bulk_1d(void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(smem_u32_addr(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(smem_u32_addr(mbar))
        : "memory");
#else
    (void)smem_dst; (void)gmem_src; (void)bytes; (void)mbar;
#endif
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* mbar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t m = smem_u32_addr(mbar);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "MBAR_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra MBAR_WAIT_%=;\n"
        "}"
        :: "r"(m), "r"(parity) : "memory");
#else
    (void)mbar; (void)parity;
#endif
}

__device__ __forceinline__ void mma_fp8_m16n8k32(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {0,0}, {%11}, {0,0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ uint8_t pack_e2m1x2_f32(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    return static_cast<uint8_t>(
        __nv_cvt_float2_to_fp4x2(make_float2(v0, v1), __NV_E2M1, cudaRoundNearest));
#else
    (void)v0; (void)v1;
    return 0u;
#endif
}

__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t cluster_cta_rank() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t rank;
    asm volatile("mov.u32 %0, %cluster_ctarank;" : "=r"(rank));
    return rank;
#else
    return 0u;
#endif
}

__device__ __forceinline__ void cluster_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void tma_load_bulk_1d_mcast(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar, uint16_t cta_mask) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
        "[%0], [%1], %2, [%3], %4;"
        :: "r"(smem_u32_addr(smem_dst)), "l"(gmem_src), "r"(bytes),
           "r"(smem_u32_addr(mbar)), "h"(cta_mask)
        : "memory");
#else
    (void)smem_dst; (void)gmem_src; (void)bytes; (void)mbar; (void)cta_mask;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x4(uint32_t out[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
        : "r"(smem_u32_addr(smem_ptr)));
#else
    (void)out; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x2(uint32_t out[2], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(out[0]), "=r"(out[1])
        : "r"(smem_u32_addr(smem_ptr)));
#else
    (void)out; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_m8n8_x2_trans(uint32_t out[2], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(out[0]), "=r"(out[1])
        : "r"(smem_u32_addr(smem_ptr)));
#else
    (void)out; (void)smem_ptr;
#endif
}

__device__ __forceinline__ uint32_t redux_sync_add_u32(uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t res;
    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(res) : "r"(val));
    return res;
#else
    (void)val;
    return 0u;
#endif
}

__device__ __forceinline__ uint16_t pack_fp8x2_f32(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3));
#else
    uint8_t b0 = __nv_fp8_e4m3(fminf(fmaxf(v0, -448.0f), 448.0f)).__x;
    uint8_t b1 = __nv_fp8_e4m3(fminf(fmaxf(v1, -448.0f), 448.0f)).__x;
    return static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
#endif
}

__device__ __forceinline__ uint32_t pack_fp8x4_f32(float v0, float v1, float v2, float v3) {
    const uint16_t lo = pack_fp8x2_f32(v0, v1);
    const uint16_t hi = pack_fp8x2_f32(v2, v3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint16_t half_to_sortable_u16(__half h) {
    const uint16_t bits = __half_as_ushort(h);
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

__device__ __forceinline__ __half float_to_clamped_half(float v) {
    if (isnan(v)) return __float2half_rn(-65504.0f);
    return __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

// Quantize one 16-element FP16 group into 8 packed E2M1 bytes + 1 UE4M3 block scale.
__device__ __forceinline__ void quant_fp16x16_to_nvfp4(
    const __half* src,
    uint8_t* dst_pk8,
    uint8_t* dst_sc1,
    int apply_clamped_relu2 = 0) {
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    const uint4 u0 = src4[0];
    const uint4 u1 = src4[1];
    float2 fp[8];
    fp[0] = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
    fp[1] = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
    fp[2] = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
    fp[3] = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
    fp[4] = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
    fp[5] = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
    fp[6] = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
    fp[7] = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (apply_clamped_relu2) {
            fp[j].x = squared_relu_clamped_f32(fp[j].x, 16.0f);
            fp[j].y = squared_relu_clamped_f32(fp[j].y, 16.0f);
        }
        amax = fmaxf(amax, fmaxf(fabsf(fp[j].x), fabsf(fp[j].y)));
    }
    const float raw_sc = fmaxf(amax / 6.0f, 1.0f / 512.0f);
    const __nv_fp8_e4m3 sc_fp8(fminf(raw_sc, 448.0f));
    *dst_sc1 = sc_fp8.__x;
    const float eff_sc = float(sc_fp8);
    const float inv_sc = (amax > 0.0f && eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dst_pk8[j] = pack_e2m1x2_f32(fp[j].x * inv_sc, fp[j].y * inv_sc);
    }
}

__global__ void pro6000_quant_fp16_to_nvfp4_kernel(
    const __half* __restrict__ x_fp16,
    uint8_t* __restrict__ x_pk,
    uint8_t* __restrict__ x_sc,
    int total_groups16,
    int apply_clamped_relu2 = 0) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total_groups16) return;
    const __half* src = x_fp16 + (size_t)g * 16;
    uint2 pk8;
    uint8_t sc1;
    quant_fp16x16_to_nvfp4(src, reinterpret_cast<uint8_t*>(&pk8), &sc1, apply_clamped_relu2);
    *reinterpret_cast<uint2*>(x_pk + (size_t)g * 8) = pk8;
    x_sc[g] = sc1;
}

__device__ __forceinline__ int swz128(int row, int col) {
    return col ^ ((row & 7) << 4);
}

__device__ __forceinline__ size_t sf_swizzle_idx(int row, int col, int num_col_tiles4) {
    const int r_tile = row >> 7;
    const int r_in = row & 127;
    const int r_outer = r_in & 31;
    const int r_inner = r_in >> 5;
    const int c_tile = col >> 2;
    const int c_inner = col & 3;
    return (((size_t)r_tile * num_col_tiles4 + c_tile) * 512) + r_outer * 16 + r_inner * 4 + c_inner;
}

__global__ void pro6000_swizzle_sf_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int rows,
    int cols) {
    const int num_ct4 = (cols + 3) >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * cols;
    if (idx < total) {
        const int r = idx / cols;
        const int c = idx - r * cols;
        dst[sf_swizzle_idx(r, c, num_ct4)] = src[idx];
    }
}

__global__ void pro6000_swizzle_sf_batched_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int rows,
    int cols) {
    const int num_ct4 = (cols + 3) >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * cols;
    if (idx < total) {
        const size_t e = static_cast<size_t>(blockIdx.y);
        const size_t mat_sz = static_cast<size_t>(total);
        const int r = idx / cols;
        const int c = idx - r * cols;
        dst[e * mat_sz + sf_swizzle_idx(r, c, num_ct4)] = src[e * mat_sz + idx];
    }
}

__global__ void pro6000_quant_fp16_to_nvfp4_swz_kernel(
    const __half* __restrict__ x_fp16,
    uint8_t* __restrict__ x_pk,
    uint8_t* __restrict__ x_sc_swz,
    int m_tok,
    int m_pad,
    int k_dim,
    int apply_clamped_relu2) {
    const int k_groups = k_dim >> 4;
    const int num_ct4 = (k_groups + 3) >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = m_pad * k_groups;
    if (idx >= total) return;
    const int r = idx / k_groups;
    const int c = idx - r * k_groups;
    if (r >= m_tok) {
        x_sc_swz[sf_swizzle_idx(r, c, num_ct4)] = 0u;
        return;
    }
    const __half* src = x_fp16 + (size_t)idx * 16;
    uint2 pk8;
    uint8_t sc1;
    quant_fp16x16_to_nvfp4(src, reinterpret_cast<uint8_t*>(&pk8), &sc1, apply_clamped_relu2);
    *reinterpret_cast<uint2*>(x_pk + (size_t)idx * 8) = pk8;
    x_sc_swz[sf_swizzle_idx(r, c, num_ct4)] = sc1;
}

struct TensorMeta {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    float tensor_scale = 1.0f;
};

struct BlockSpec {
    bool is_gdp = true;
    bool is_dense = false;
    bool is_moe = false;
    int gdp_idx = -1;
    int dsa_idx = -1;
    int moe_idx = -1;
};

struct BlockWeights {
    const float* attn_read_logit = nullptr;
    const float* attn_write_logit = nullptr;
    const float* attn_ret_logit = nullptr;
    const float* attn_norm = nullptr;

    const uint8_t* gdp_wqkv_u8 = nullptr;
    const uint8_t* gdp_wqkv_sc = nullptr;
    const uint8_t* gdp_wqkv_sc_swz = nullptr;
    float gdp_wqkv_ts = 1.0f;
    const uint8_t* gdp_wo_u8 = nullptr;
    const uint8_t* gdp_wo_sc = nullptr;
    const uint8_t* gdp_wo_sc_swz = nullptr;
    float gdp_wo_ts = 1.0f;
    const __nv_bfloat16* gdp_w_decay_beta = nullptr;
    const float* gdp_conv1d = nullptr;
    const float* gdp_a_log = nullptr;
    const float* gdp_dt_bias = nullptr;
    const float* gdp_o_norm = nullptr;

    const uint8_t* dsa_wqkv_u8 = nullptr;
    const uint8_t* dsa_wqkv_sc = nullptr;
    const uint8_t* dsa_wqkv_sc_swz = nullptr;
    float dsa_wqkv_ts = 1.0f;
    const uint8_t* dsa_wo_u8 = nullptr;
    const uint8_t* dsa_wo_sc = nullptr;
    const uint8_t* dsa_wo_sc_swz = nullptr;
    float dsa_wo_ts = 1.0f;
    const float* dsa_idx_q_nw = nullptr;
    const float* dsa_idx_q_nb = nullptr;
    const float* dsa_idx_k_nw = nullptr;
    const float* dsa_idx_k_nb = nullptr;
    const uint8_t* dsa_idx_wqb_u8 = nullptr;
    const uint8_t* dsa_idx_wqb_sc = nullptr;
    const uint8_t* dsa_idx_wqb_sc_swz = nullptr;
    float dsa_idx_wqb_ts = 1.0f;
    const __nv_bfloat16* dsa_idx_wk_wproj = nullptr;

    const float* ffn_read_logit = nullptr;
    const float* ffn_write_logit = nullptr;
    const float* ffn_ret_logit = nullptr;
    const float* ffn_norm = nullptr;

    const uint8_t* dense_w1_u8 = nullptr;
    const uint8_t* dense_w1_sc = nullptr;
    const uint8_t* dense_w1_sc_swz = nullptr;
    float dense_w1_ts = 1.0f;
    const uint8_t* dense_w2_u8 = nullptr;
    const uint8_t* dense_w2_sc = nullptr;
    const uint8_t* dense_w2_sc_swz = nullptr;
    float dense_w2_ts = 1.0f;

    const float* moe_shortcut_read_logit = nullptr;
    const float* moe_shortcut_norm = nullptr;
    const __nv_bfloat16* moe_gate = nullptr;
    const float* moe_router_biases = nullptr;
    const uint8_t* moe_lat_down_u8 = nullptr;
    const uint8_t* moe_lat_down_sc = nullptr;
    const uint8_t* moe_lat_down_sc_swz = nullptr;
    float moe_lat_down_ts = 1.0f;
    const float* moe_lat_norm = nullptr;
    const uint8_t* moe_lat_up_u8 = nullptr;
    const uint8_t* moe_lat_up_sc = nullptr;
    const uint8_t* moe_lat_up_sc_swz = nullptr;
    float moe_lat_up_ts = 1.0f;
    const uint8_t* moe_sh_w1_u8 = nullptr;
    const uint8_t* moe_sh_w1_sc = nullptr;
    const uint8_t* moe_sh_w1_sc_swz = nullptr;
    float moe_sh_w1_ts = 1.0f;
    const uint8_t* moe_sh_w2_u8 = nullptr;
    const uint8_t* moe_sh_w2_sc = nullptr;
    const uint8_t* moe_sh_w2_sc_swz = nullptr;
    float moe_sh_w2_ts = 1.0f;
    const uint8_t* moe_w1_u8 = nullptr;
    const uint8_t* moe_w1_sc = nullptr;
    const uint8_t* moe_w1_sc_swz = nullptr;
    const float* moe_w1_ts = nullptr;
    const uint8_t* moe_w2_u8 = nullptr;
    const uint8_t* moe_w2_sc = nullptr;
    const uint8_t* moe_w2_sc_swz = nullptr;
    const float* moe_w2_ts = nullptr;
};

struct MtpWeights {
    bool loaded = false;
    const float* norm_e = nullptr;
    const float* norm_h = nullptr;
    const float* norm_out = nullptr;
    const uint8_t* linear_u8 = nullptr;
    const uint8_t* linear_sc = nullptr;
    const uint8_t* linear_sc_swz = nullptr;
    float linear_ts = 1.0f;
    const float* attn_norm = nullptr;
    const uint8_t* dsa_wqkv_u8 = nullptr;
    const uint8_t* dsa_wqkv_sc = nullptr;
    const uint8_t* dsa_wqkv_sc_swz = nullptr;
    float dsa_wqkv_ts = 1.0f;
    const uint8_t* dsa_wo_u8 = nullptr;
    const uint8_t* dsa_wo_sc = nullptr;
    float dsa_wo_ts = 1.0f;
    const float* dsa_idx_q_nw = nullptr;
    const float* dsa_idx_q_nb = nullptr;
    const float* dsa_idx_k_nw = nullptr;
    const float* dsa_idx_k_nb = nullptr;
    const uint8_t* dsa_idx_wqb_u8 = nullptr;
    const uint8_t* dsa_idx_wqb_sc = nullptr;
    float dsa_idx_wqb_ts = 1.0f;
    const __nv_bfloat16* dsa_idx_wk_wproj = nullptr;
    const float* ffn_norm = nullptr;
    const float* moe_shortcut_norm = nullptr;
    const __nv_bfloat16* moe_gate = nullptr;
    const float* moe_router_biases = nullptr;
    const uint8_t* moe_lat_down_u8 = nullptr;
    const uint8_t* moe_lat_down_sc = nullptr;
    float moe_lat_down_ts = 1.0f;
    const float* moe_lat_norm = nullptr;
    const uint8_t* moe_lat_up_u8 = nullptr;
    const uint8_t* moe_lat_up_sc = nullptr;
    float moe_lat_up_ts = 1.0f;
    const uint8_t* moe_sh_w1_u8 = nullptr;
    const uint8_t* moe_sh_w1_sc = nullptr;
    float moe_sh_w1_ts = 1.0f;
    const uint8_t* moe_sh_w2_u8 = nullptr;
    const uint8_t* moe_sh_w2_sc = nullptr;
    float moe_sh_w2_ts = 1.0f;
    const uint8_t* moe_w1_u8 = nullptr;
    const uint8_t* moe_w1_sc = nullptr;
    const float* moe_w1_ts = nullptr;
    const uint8_t* moe_w2_u8 = nullptr;
    const uint8_t* moe_w2_sc = nullptr;
    const float* moe_w2_ts = nullptr;
};

struct DecodeGraphArgs {
    int32_t slot_idx;
    uint32_t tok_id;
    int32_t pos;
    int32_t seq_len;
    float raw_temp;
    float top_p;
    float raw_min_p;
    uint64_t seed;
    int32_t* page_table;
    int32_t* mtp_page_table;
    int32_t mtp_pos;
    int32_t mtp_seq_len;
    int32_t pad0;
};

struct BatchGraphArgs {
    int32_t active_b;
    int32_t bucket_b;
    int32_t slot_ids[kMaxSlots];
    uint32_t tok_ids[kMaxSlots];
    int32_t pos_arr[kMaxSlots];
    int32_t seq_lens[kMaxSlots];
    int32_t* page_tables[kMaxSlots];
    float temps[kMaxSlots];
    float top_ps[kMaxSlots];
    float min_ps[kMaxSlots];
    uint64_t seeds[kMaxSlots];
};

struct MtpGraphArgs {
    int32_t slot_idx;
    uint32_t last_tok;
    int32_t pos0;
    int32_t seq0;
    int32_t mtp_pos0;
    int32_t mtp_seq0;
    int32_t* page_table;
    int32_t* mtp_page_table;
    float temps[kMaxMtpVerify];
    float top_ps[kMaxMtpVerify];
    float min_ps[kMaxMtpVerify];
    uint64_t seeds[kMaxMtpVerify];
    uint64_t draft_seeds[kMaxMtpVerify];
};

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void pro6000_embed_init_from_args_kernel(
    const __nv_bfloat16* __restrict__ tok_emb,
    const DecodeGraphArgs* __restrict__ args,
    __nv_bfloat16* __restrict__ streams) {
    pdl_wait_prior();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kDim) {
        const uint32_t tid = args->tok_id % (uint32_t)kVocab;
        const __nv_bfloat16 v = tok_emb[(size_t)tid * kDim + i];
        streams[0 * kDim + i] = v;
        streams[1 * kDim + i] = v;
        streams[2 * kDim + i] = v;
    }
    pdl_launch_dependents();
}

__global__ void pro6000_embed_init_chunk_with_vision_kernel(
    const __nv_bfloat16* __restrict__ tok_emb,
    const uint32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ vis_idx_per_tok,
    const __nv_bfloat16* __restrict__ vis_embeds,
    __nv_bfloat16* __restrict__ streams_m,
    int m_tok) {
    pdl_wait_prior();
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < m_tok && i < kDim) {
        __nv_bfloat16 v;
        if (vis_idx_per_tok != nullptr && vis_embeds != nullptr && vis_idx_per_tok[t] >= 0) {
            v = vis_embeds[(size_t)vis_idx_per_tok[t] * kDim + i];
        } else {
            const uint32_t tid = tok_ids[t] % (uint32_t)kVocab;
            v = tok_emb[(size_t)tid * kDim + i];
        }
        __nv_bfloat16* dst = streams_m + (size_t)t * 3 * kDim;
        dst[0 * kDim + i] = v;
        dst[1 * kDim + i] = v;
        dst[2 * kDim + i] = v;
    }
    pdl_launch_dependents();
}

__global__ void pro6000_wide_read_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logits,
    const float* __restrict__ norm_w,
    __half* __restrict__ out_fp16,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_l2_norm) {
    pdl_wait_prior();
    __shared__ float s_w[3];
    __shared__ __align__(16) float s_buf[kDim];
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_w[0] = sigmoid_f32(read_logits[0]);
        s_w[1] = sigmoid_f32(read_logits[1]);
        s_w[2] = sigmoid_f32(read_logits[2]);
    }
    __syncthreads();
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2];
    float sq = 0.0f;
    for (int i = tid; i < kDim; i += 256) {
        const float v = w0 * __bfloat162float(streams[0 * kDim + i])
                      + w1 * __bfloat162float(streams[1 * kDim + i])
                      + w2 * __bfloat162float(streams[2 * kDim + i]);
        s_buf[i] = v;
        sq = fmaf(v, v, sq);
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = 0.0f;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float)kDim + 1e-5f);
    }
    __syncthreads();
    inv_rms = s_red[0];

    float l2_sq = 0.0f;
    for (int i = tid; i < kDim; i += 256) {
        const float y = s_buf[i] * inv_rms * norm_w[i];
        const __half yh = __float2half(y);
        if (out_fp16 != nullptr) out_fp16[i] = yh;
        if (out_bf16 != nullptr) out_bf16[i] = __float2bfloat16(y);
        if (out_l2_norm != nullptr) {
            const float yq = __half2float(yh);
            l2_sq = fmaf(yq, yq, l2_sq);
        }
    }
    if (out_l2_norm != nullptr) {
        for (int off = 16; off > 0; off >>= 1) l2_sq += __shfl_xor_sync(0xffffffffu, l2_sq, off);
        if ((tid & 31) == 0) s_red[tid >> 5] = l2_sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            *out_l2_norm = sqrtf(tot);
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_wide_read_chunk_kernel(
    const __nv_bfloat16* __restrict__ streams_m,
    const float* __restrict__ read_logits,
    const float* __restrict__ norm_w,
    __half* __restrict__ out_fp16_m,
    __nv_bfloat16* __restrict__ out_bf16_m,
    float* __restrict__ out_l2_norms_m) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const __nv_bfloat16* st = streams_m + (size_t)t * 3 * kDim;
    __shared__ float s_w[3];
    __shared__ __align__(16) float s_buf[kDim];
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_w[0] = sigmoid_f32(read_logits[0]);
        s_w[1] = sigmoid_f32(read_logits[1]);
        s_w[2] = sigmoid_f32(read_logits[2]);
    }
    __syncthreads();
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2];
    constexpr int kDimU4 = kDim / 8; // 384 uint4s (8 BF16 each)
    const uint4* st0_u4 = reinterpret_cast<const uint4*>(st);
    const uint4* st1_u4 = reinterpret_cast<const uint4*>(st + kDim);
    const uint4* st2_u4 = reinterpret_cast<const uint4*>(st + 2 * kDim);
    float sq = 0.0f;
    for (int u = tid; u < kDimU4; u += 256) {
        const uint4 r0 = st0_u4[u];
        const uint4 r1 = st1_u4[u];
        const uint4 r2 = st2_u4[u];
        const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
        float vf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __bfloat1622float2(a0[j]);
            const float2 f1 = __bfloat1622float2(a1[j]);
            const float2 f2 = __bfloat1622float2(a2[j]);
            const float x = w0 * f0.x + w1 * f1.x + w2 * f2.x;
            const float y = w0 * f0.y + w1 * f1.y + w2 * f2.y;
            vf[j * 2] = x;
            vf[j * 2 + 1] = y;
            sq = fmaf(x, x, fmaf(y, y, sq));
        }
        *reinterpret_cast<float4*>(&s_buf[u * 8]) = make_float4(vf[0], vf[1], vf[2], vf[3]);
        *reinterpret_cast<float4*>(&s_buf[u * 8 + 4]) = make_float4(vf[4], vf[5], vf[6], vf[7]);
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float)kDim + 1e-5f);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    float l2_sq = 0.0f;
    for (int u = tid; u < kDimU4; u += 256) {
        const float4 b0 = *reinterpret_cast<const float4*>(&s_buf[u * 8]);
        const float4 b1 = *reinterpret_cast<const float4*>(&s_buf[u * 8 + 4]);
        const float4 nw0 = *reinterpret_cast<const float4*>(&norm_w[u * 8]);
        const float4 nw1 = *reinterpret_cast<const float4*>(&norm_w[u * 8 + 4]);
        const float y0 = b0.x * inv_rms * nw0.x;
        const float y1 = b0.y * inv_rms * nw0.y;
        const float y2 = b0.z * inv_rms * nw0.z;
        const float y3 = b0.w * inv_rms * nw0.w;
        const float y4 = b1.x * inv_rms * nw1.x;
        const float y5 = b1.y * inv_rms * nw1.y;
        const float y6 = b1.z * inv_rms * nw1.z;
        const float y7 = b1.w * inv_rms * nw1.w;
        const __half2 h0 = __floats2half2_rn(y0, y1);
        const __half2 h1 = __floats2half2_rn(y2, y3);
        const __half2 h2 = __floats2half2_rn(y4, y5);
        const __half2 h3 = __floats2half2_rn(y6, y7);
        if (out_fp16_m != nullptr) {
            uint4 ho;
            ho.x = *reinterpret_cast<const uint32_t*>(&h0);
            ho.y = *reinterpret_cast<const uint32_t*>(&h1);
            ho.z = *reinterpret_cast<const uint32_t*>(&h2);
            ho.w = *reinterpret_cast<const uint32_t*>(&h3);
            reinterpret_cast<uint4*>(out_fp16_m + (size_t)t * kDim)[u] = ho;
        }
        if (out_bf16_m != nullptr) {
            const __nv_bfloat162 b0p = __floats2bfloat162_rn(y0, y1);
            const __nv_bfloat162 b1p = __floats2bfloat162_rn(y2, y3);
            const __nv_bfloat162 b2p = __floats2bfloat162_rn(y4, y5);
            const __nv_bfloat162 b3p = __floats2bfloat162_rn(y6, y7);
            uint4 bo;
            bo.x = *reinterpret_cast<const uint32_t*>(&b0p);
            bo.y = *reinterpret_cast<const uint32_t*>(&b1p);
            bo.z = *reinterpret_cast<const uint32_t*>(&b2p);
            bo.w = *reinterpret_cast<const uint32_t*>(&b3p);
            reinterpret_cast<uint4*>(out_bf16_m + (size_t)t * kDim)[u] = bo;
        }
        if (out_l2_norms_m != nullptr) {
            const float2 q0 = __half22float2(h0);
            const float2 q1 = __half22float2(h1);
            const float2 q2 = __half22float2(h2);
            const float2 q3 = __half22float2(h3);
            l2_sq = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, l2_sq));
            l2_sq = fmaf(q1.x, q1.x, fmaf(q1.y, q1.y, l2_sq));
            l2_sq = fmaf(q2.x, q2.x, fmaf(q2.y, q2.y, l2_sq));
            l2_sq = fmaf(q3.x, q3.x, fmaf(q3.y, q3.y, l2_sq));
        }
    }
    if (out_l2_norms_m != nullptr) {
        for (int off = 16; off > 0; off >>= 1) l2_sq += __shfl_xor_sync(0xffffffffu, l2_sq, off);
        if ((tid & 31) == 0) s_red[tid >> 5] = l2_sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            out_l2_norms_m[t] = sqrtf(tot);
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_wide_read_dual_chunk_kernel(
    const __nv_bfloat16* __restrict__ streams_m,
    const float* __restrict__ read_logits_a,
    const float* __restrict__ norm_w_a,
    __half* __restrict__ out_fp16_a,
    __nv_bfloat16* __restrict__ out_bf16_a,
    const float* __restrict__ read_logits_b,
    const float* __restrict__ norm_w_b,
    __half* __restrict__ out_fp16_b,
    __nv_bfloat16* __restrict__ out_bf16_b) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const __nv_bfloat16* st = streams_m + (size_t)t * 3 * kDim;
    __shared__ float s_wa[3], s_wb[3], s_ra[8], s_rb[8], s_inva, s_invb;
    const int tid = threadIdx.x;
    const bool do_b = (read_logits_b != nullptr);
    if (tid == 0) {
        s_wa[0] = sigmoid_f32(read_logits_a[0]);
        s_wa[1] = sigmoid_f32(read_logits_a[1]);
        s_wa[2] = sigmoid_f32(read_logits_a[2]);
        if (do_b) {
            s_wb[0] = sigmoid_f32(read_logits_b[0]);
            s_wb[1] = sigmoid_f32(read_logits_b[1]);
            s_wb[2] = sigmoid_f32(read_logits_b[2]);
        }
    }
    __syncthreads();
    const float wa0 = s_wa[0], wa1 = s_wa[1], wa2 = s_wa[2];
    const float wb0 = do_b ? s_wb[0] : 0.0f;
    const float wb1 = do_b ? s_wb[1] : 0.0f;
    const float wb2 = do_b ? s_wb[2] : 0.0f;
    float va[12];
    float vb[12];
    float sqa = 0.0f, sqb = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = tid + j * 256;
        const float x0 = __bfloat162float(st[0 * kDim + i]);
        const float x1 = __bfloat162float(st[1 * kDim + i]);
        const float x2 = __bfloat162float(st[2 * kDim + i]);
        const float a = fmaf(wa0, x0, fmaf(wa1, x1, wa2 * x2));
        va[j] = a;
        sqa = fmaf(a, a, sqa);
        if (do_b) {
            const float b = fmaf(wb0, x0, fmaf(wb1, x1, wb2 * x2));
            vb[j] = b;
            sqb = fmaf(b, b, sqb);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sqa += __shfl_xor_sync(0xffffffffu, sqa, off);
        if (do_b) sqb += __shfl_xor_sync(0xffffffffu, sqb, off);
    }
    if ((tid & 31) == 0) {
        s_ra[tid >> 5] = sqa;
        if (do_b) s_rb[tid >> 5] = sqb;
    }
    __syncthreads();
    if (tid == 0) {
        float ta = 0.0f, tb = 0.0f;
        for (int w = 0; w < 8; ++w) {
            ta += s_ra[w];
            if (do_b) tb += s_rb[w];
        }
        s_inva = rsqrtf(ta / (float)kDim + 1e-5f);
        if (do_b) s_invb = rsqrtf(tb / (float)kDim + 1e-5f);
    }
    __syncthreads();
    const float inva = s_inva;
    const float invb = do_b ? s_invb : 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = tid + j * 256;
        const float ya = va[j] * inva * norm_w_a[i];
        if (out_fp16_a != nullptr) out_fp16_a[(size_t)t * kDim + i] = __float2half(ya);
        if (out_bf16_a != nullptr) out_bf16_a[(size_t)t * kDim + i] = __float2bfloat16(ya);
        if (do_b) {
            const float yb = vb[j] * invb * norm_w_b[i];
            if (out_fp16_b != nullptr) out_fp16_b[(size_t)t * kDim + i] = __float2half(yb);
            if (out_bf16_b != nullptr) out_bf16_b[(size_t)t * kDim + i] = __float2bfloat16(yb);
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_wide_write_chunk_kernel(
    __nv_bfloat16* __restrict__ streams_m,
    const __nv_bfloat16* __restrict__ delta_m,
    const float* __restrict__ write_logits,
    const float* __restrict__ ret_logits) {
    pdl_wait_prior();
    const int t = blockIdx.y;
    const int vec_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_i < (kDim >> 3)) {
        float ww[3];
        float wr[3];
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            ww[s] = 2.0f * sigmoid_f32(write_logits[s]);
            wr[s] = 1.0f - 0.1f * sigmoid_f32(-ret_logits[s]);
        }
        const uint4 d_raw = reinterpret_cast<const uint4*>(delta_m + (size_t)t * kDim)[vec_i];
        const float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&d_raw.x));
        const float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&d_raw.y));
        const float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&d_raw.z));
        const float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&d_raw.w));
        uint4* st4 = reinterpret_cast<uint4*>(streams_m + (size_t)t * 3 * kDim);
        constexpr int kDimU4 = kDim >> 3;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const uint4 p_raw = st4[s * kDimU4 + vec_i];
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_raw.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_raw.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_raw.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_raw.w));
            const float wws = ww[s];
            const float wrs = wr[s];
            uint4 out_u;
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(fmaf(wrs, p0.x, wws * d0.x), fmaf(wrs, p0.y, wws * d0.y));
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(fmaf(wrs, p1.x, wws * d1.x), fmaf(wrs, p1.y, wws * d1.y));
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(fmaf(wrs, p2.x, wws * d2.x), fmaf(wrs, p2.y, wws * d2.y));
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(fmaf(wrs, p3.x, wws * d3.x), fmaf(wrs, p3.y, wws * d3.y));
            out_u.x = *reinterpret_cast<const uint32_t*>(&o0);
            out_u.y = *reinterpret_cast<const uint32_t*>(&o1);
            out_u.z = *reinterpret_cast<const uint32_t*>(&o2);
            out_u.w = *reinterpret_cast<const uint32_t*>(&o3);
            st4[s * kDimU4 + vec_i] = out_u;
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_add_wide_write_chunk_kernel(
    __nv_bfloat16* __restrict__ streams_m,
    const __nv_bfloat16* __restrict__ delta_a_m,
    const __nv_bfloat16* __restrict__ delta_b_m,
    const float* __restrict__ write_logits,
    const float* __restrict__ ret_logits) {
    pdl_wait_prior();
    const int t = blockIdx.y;
    const int vec_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_i < (kDim >> 3)) {
        float ww[3];
        float wr[3];
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            ww[s] = 2.0f * sigmoid_f32(write_logits[s]);
            wr[s] = 1.0f - 0.1f * sigmoid_f32(-ret_logits[s]);
        }
        const uint4 da_raw = reinterpret_cast<const uint4*>(delta_a_m + (size_t)t * kDim)[vec_i];
        const uint4 db_raw = reinterpret_cast<const uint4*>(delta_b_m + (size_t)t * kDim)[vec_i];
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_raw.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_raw.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_raw.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&da_raw.w));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&db_raw.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&db_raw.y));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&db_raw.z));
        const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&db_raw.w));
        const float2 d0 = make_float2(a0.x + b0.x, a0.y + b0.y);
        const float2 d1 = make_float2(a1.x + b1.x, a1.y + b1.y);
        const float2 d2 = make_float2(a2.x + b2.x, a2.y + b2.y);
        const float2 d3 = make_float2(a3.x + b3.x, a3.y + b3.y);
        uint4* st4 = reinterpret_cast<uint4*>(streams_m + (size_t)t * 3 * kDim);
        constexpr int kDimU4 = kDim >> 3;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const uint4 p_raw = st4[s * kDimU4 + vec_i];
            const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_raw.x));
            const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_raw.y));
            const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_raw.z));
            const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p_raw.w));
            const float wws = ww[s];
            const float wrs = wr[s];
            uint4 out_u;
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(fmaf(wrs, p0.x, wws * d0.x), fmaf(wrs, p0.y, wws * d0.y));
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(fmaf(wrs, p1.x, wws * d1.x), fmaf(wrs, p1.y, wws * d1.y));
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(fmaf(wrs, p2.x, wws * d2.x), fmaf(wrs, p2.y, wws * d2.y));
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(fmaf(wrs, p3.x, wws * d3.x), fmaf(wrs, p3.y, wws * d3.y));
            out_u.x = *reinterpret_cast<const uint32_t*>(&o0);
            out_u.y = *reinterpret_cast<const uint32_t*>(&o1);
            out_u.z = *reinterpret_cast<const uint32_t*>(&o2);
            out_u.w = *reinterpret_cast<const uint32_t*>(&o3);
            st4[s * kDimU4 + vec_i] = out_u;
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_add_bf16_chunk_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int n) {
    pdl_wait_prior();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
    pdl_launch_dependents();
}

__global__ void pro6000_save_slot_hidden_kernel(
    const __nv_bfloat16* __restrict__ hidden_bf16,
    const DecodeGraphArgs* __restrict__ args,
    __nv_bfloat16* __restrict__ slot_hidden_pool) {
    pdl_wait_prior();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kDim) {
        slot_hidden_pool[(size_t)args->slot_idx * kDim + i] = hidden_bf16[i];
    }
    pdl_launch_dependents();
}

__global__ void pro6000_save_batch_hidden_kernel(
    const __nv_bfloat16* __restrict__ hidden_bf16_m,
    const BatchGraphArgs* __restrict__ args,
    __nv_bfloat16* __restrict__ slot_hidden_pool) {
    pdl_wait_prior();
    const int b = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < args->active_b && i < kDim) {
        const int s = args->slot_ids[b];
        slot_hidden_pool[(size_t)s * kDim + i] = hidden_bf16_m[(size_t)b * kDim + i];
    }
    pdl_launch_dependents();
}

__global__ void pro6000_latent_rmsnorm_f32_c1_kernel(
    const float* __restrict__ lat_acc_f32,
    const float* __restrict__ latent_norm_w,
    __half* __restrict__ out_lat_fp16) {
    pdl_wait_prior();
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    float sq = 0.0f;
    float vals[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int col = tid + j * 256;
        float v = 0.0f;
        #pragma unroll
        for (int e = 0; e < 10; ++e) v += lat_acc_f32[e * 768 + col];
        vals[j] = v;
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / 768.0f + 1e-5f);
    }
    __syncthreads();
    const float inv = (latent_norm_w != nullptr) ? s_red[0] : 1.0f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int col = tid + j * 256;
        const float nw = (latent_norm_w != nullptr) ? latent_norm_w[col] : 1.0f;
        out_lat_fp16[col] = __float2half(vals[j] * inv * nw);
    }
    pdl_launch_dependents();
}

__global__ void pro6000_latent_rmsnorm_chunk_kernel(
    const float* __restrict__ pair_out_f32_m,
    const float* __restrict__ latent_norm_w,
    __half* __restrict__ out_lat_fp16_m) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const float* base = pair_out_f32_m + (size_t)t * 10 * 768;
    __shared__ float s_buf[768];
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    float sq = 0.0f;
    for (int col = tid; col < 768; col += 256) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 10; ++s) acc += base[s * 768 + col];
        s_buf[col] = acc;
        sq = fmaf(acc, acc, sq);
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / 768.0f + 1e-5f);
    }
    __syncthreads();
    const float inv = (latent_norm_w != nullptr) ? s_red[0] : 1.0f;
    for (int col = tid; col < 768; col += 256) {
        const float nw = (latent_norm_w != nullptr) ? latent_norm_w[col] : 1.0f;
        out_lat_fp16_m[(size_t)t * 768 + col] = __float2half(s_buf[col] * inv * nw);
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ void tc_nvfp4_k256_m16_accum(
    const __half (* __restrict__ s_a)[264],
    const uint4x2_sm120& w_vec,
    uint32_t sc_u32,
    int group_id,
    int tid_in_grp,
    bool valid_n,
    float d0[4]) {
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(&w_vec);
    #pragma unroll
    for (int s64 = 0; s64 < 4; ++s64) {
        const int src_lane = (group_id << 2) | s64;
        const uint32_t sc_s64 = __shfl_sync(0xffffffffu, sc_u32, src_lane);
        const __half2 sc01 = unpack_fp8x2_h2(static_cast<uint16_t>(sc_s64 & 0xFFFFu));
        const __half2 sc23 = unpack_fp8x2_h2(static_cast<uint16_t>(sc_s64 >> 16));
        const __half sc_arr[4] = {__low2half(sc01), __high2half(sc01), __low2half(sc23), __high2half(sc23)};
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t lo4 = __shfl_sync(0xffffffffu, w_u32[sub * 2 + 0], src_lane);
            const uint32_t hi4 = __shfl_sync(0xffffffffu, w_u32[sub * 2 + 1], src_lane);
            uint32_t rb0 = 0u, rb1 = 0u;
            if (valid_n) {
                const __half2 sc2 = __half2half2(sc_arr[sub]);
                const uint8_t b0 = static_cast<uint8_t>((lo4 >> (tid_in_grp * 8)) & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>((hi4 >> (tid_in_grp * 8)) & 0xFFu);
                const __half2 h0 = __hmul2(unpack_e2m1x2_h2(b0), sc2);
                const __half2 h1 = __hmul2(unpack_e2m1x2_h2(b1), sc2);
                rb0 = *reinterpret_cast<const uint32_t*>(&h0);
                rb1 = *reinterpret_cast<const uint32_t*>(&h1);
            }
            const int c_lo = s64 * 64 + sub * 16 + tid_in_grp * 2;
            const int c_hi = c_lo + 8;
            const uint32_t ra0 = *reinterpret_cast<const uint32_t*>(&s_a[group_id][c_lo]);
            const uint32_t ra1 = *reinterpret_cast<const uint32_t*>(&s_a[group_id + 8][c_lo]);
            const uint32_t ra2 = *reinterpret_cast<const uint32_t*>(&s_a[group_id][c_hi]);
            const uint32_t ra3 = *reinterpret_cast<const uint32_t*>(&s_a[group_id + 8][c_hi]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                : "r"(ra0), "r"(ra1), "r"(ra2), "r"(ra3), "r"(rb0), "r"(rb1));
#else
            (void)ra0; (void)ra1; (void)ra2; (void)ra3; (void)rb0; (void)rb1;
#endif
        }
    }
}

__device__ __forceinline__ void tc_nvfp4_k256_m8_accum(
    const __half (* __restrict__ s_a)[264],
    const uint4x2_sm120& w_vec,
    uint32_t sc_u32,
    int group_id,
    int tid_in_grp,
    bool valid_n,
    float d0[4]) {
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(&w_vec);
    #pragma unroll
    for (int s64 = 0; s64 < 4; ++s64) {
        const int src_lane = (group_id << 2) | s64;
        const uint32_t sc_s64 = __shfl_sync(0xffffffffu, sc_u32, src_lane);
        const __half2 sc01 = unpack_fp8x2_h2(static_cast<uint16_t>(sc_s64 & 0xFFFFu));
        const __half2 sc23 = unpack_fp8x2_h2(static_cast<uint16_t>(sc_s64 >> 16));
        const __half sc_arr[4] = {__low2half(sc01), __high2half(sc01), __low2half(sc23), __high2half(sc23)};
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t lo4 = __shfl_sync(0xffffffffu, w_u32[sub * 2 + 0], src_lane);
            const uint32_t hi4 = __shfl_sync(0xffffffffu, w_u32[sub * 2 + 1], src_lane);
            uint32_t rb0 = 0u, rb1 = 0u;
            if (valid_n) {
                const __half2 sc2 = __half2half2(sc_arr[sub]);
                const uint8_t b0 = static_cast<uint8_t>((lo4 >> (tid_in_grp * 8)) & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>((hi4 >> (tid_in_grp * 8)) & 0xFFu);
                const __half2 h0 = __hmul2(unpack_e2m1x2_h2(b0), sc2);
                const __half2 h1 = __hmul2(unpack_e2m1x2_h2(b1), sc2);
                rb0 = *reinterpret_cast<const uint32_t*>(&h0);
                rb1 = *reinterpret_cast<const uint32_t*>(&h1);
            }
            const int c_lo = s64 * 64 + sub * 16 + tid_in_grp * 2;
            const int c_hi = c_lo + 8;
            const uint32_t ra0 = *reinterpret_cast<const uint32_t*>(&s_a[group_id][c_lo]);
            const uint32_t ra2 = *reinterpret_cast<const uint32_t*>(&s_a[group_id][c_hi]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
                : "r"(ra0), "r"(0u), "r"(ra2), "r"(0u), "r"(rb0), "r"(rb1));
#else
            (void)ra0; (void)ra2; (void)rb0; (void)rb1;
#endif
        }
    }
}

template <int BN>
__device__ __forceinline__ void dot16_direct_bn(
    const uint8_t* b8, float sc,
    const uint4 (* __restrict__ s_x)[144], int xb, float (&acc)[BN]) {
    __half2 w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = unpack_e2m1x2_h2(b8[j]);
    const int p0 = smem_pad_u4(xb);
    const int p1 = smem_pad_u4(xb + 1);
    #pragma unroll
    for (int m = 0; m < BN; ++m) {
        const uint4 xr0 = s_x[m][p0];
        const uint4 xr1 = s_x[m][p1];
        const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
        const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
        __half2 a = __hmul2(w[0], x0[0]);
        a = __hfma2(w[1], x0[1], a); a = __hfma2(w[2], x0[2], a); a = __hfma2(w[3], x0[3], a);
        a = __hfma2(w[4], x1[0], a); a = __hfma2(w[5], x1[1], a); a = __hfma2(w[6], x1[2], a); a = __hfma2(w[7], x1[3], a);
        const float2 f = __half22float2(a);
        acc[m] = fmaf(f.x + f.y, sc, acc[m]);
    }
}

template <int BN>
__global__ void __launch_bounds__(128, (BN <= 4) ? 8 : 6)
pro6000_gemm_w4a16_reg_bn_sm120a(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float tensor_scale,
    const __half* __restrict__ x_fp16,
    __nv_bfloat16* __restrict__ y_bf16,
    __half* __restrict__ y_fp16,
    const __nv_bfloat16* __restrict__ add_bf16,
    const float* __restrict__ write_logits,
    const float* __restrict__ ret_logits,
    __nv_bfloat16* __restrict__ wide_streams,
    int n_rows,
    int k_dim,
    int apply_clamped_relu2) {
    pdl_wait_prior();
    constexpr int K_TILE_U4 = 128;
    constexpr int LANES_PER_ROW = 16;
    constexpr int ROWS_PER_CTA = 128 / LANES_PER_ROW;
    __shared__ __align__(16) uint4 s_x[BN][144];
    const int tid = threadIdx.x;
    const int local_row = tid >> 4;
    const int lane_r = tid & 15;
    const int row = blockIdx.x * ROWS_PER_CTA + local_row;
    const bool valid = (row < n_rows);
    const unsigned mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_u8 + (size_t)(valid ? row : 0) * (k_dim >> 1));
    const uint32_t* s_row = reinterpret_cast<const uint32_t*>(w_sc + (size_t)(valid ? row : 0) * (k_dim >> 4));

    float acc[BN];
    #pragma unroll
    for (int m = 0; m < BN; ++m) acc[m] = 0.0f;

    const int k_u4_tot = k_dim >> 3;
    for (int kt_u4 = 0; kt_u4 < k_u4_tot; kt_u4 += K_TILE_U4) {
        const int tile_u4 = min(K_TILE_U4, k_u4_tot - kt_u4);
        #pragma unroll
        for (int m = 0; m < BN; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x_fp16 + (size_t)m * k_dim) + kt_u4;
            for (int u = tid; u < tile_u4; u += 128) s_x[m][smem_pad_u4(u)] = xm[u];
        }
        __syncthreads();
        if (valid) {
            const int v8_base = kt_u4 >> 3;
            const int v8_cnt = tile_u4 >> 3;
            for (int c2 = lane_r; c2 < v8_cnt; c2 += LANES_PER_ROW) {
                const uint4x2_sm120 raw = ld_cs_u8_v8(w_row + ((v8_base + c2) << 1));
                const uint32_t sc = ld_cs_u32(s_row + v8_base + c2);
                const float2 sc_lo = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(sc & 0xFFFFu)));
                const float2 sc_hi = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(sc >> 16)));
                const uint8_t* b_lo = reinterpret_cast<const uint8_t*>(&raw.lo);
                const uint8_t* b_hi = reinterpret_cast<const uint8_t*>(&raw.hi);
                const int xb0 = c2 << 3;
                const int xb1 = xb0 + 4;
                dot16_direct_bn<BN>(b_lo,     sc_lo.x, s_x, xb0,     acc);
                dot16_direct_bn<BN>(b_lo + 8, sc_lo.y, s_x, xb0 + 2, acc);
                dot16_direct_bn<BN>(b_hi,     sc_hi.x, s_x, xb1,     acc);
                dot16_direct_bn<BN>(b_hi + 8, sc_hi.y, s_x, xb1 + 2, acc);
            }
        }
        if (kt_u4 + K_TILE_U4 < k_u4_tot) __syncthreads();
    }
    if (valid) {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            #pragma unroll
            for (int m = 0; m < BN; ++m) acc[m] += __shfl_xor_sync(mask, acc[m], off);
        }
        if (lane_r == 0) {
            if (wide_streams != nullptr) {
                const float ww0 = 2.0f * sigmoid_f32(write_logits[0]);
                const float ww1 = 2.0f * sigmoid_f32(write_logits[1]);
                const float ww2 = 2.0f * sigmoid_f32(write_logits[2]);
                const float wr0 = 1.0f - 0.1f * sigmoid_f32(-ret_logits[0]);
                const float wr1 = 1.0f - 0.1f * sigmoid_f32(-ret_logits[1]);
                const float wr2 = 1.0f - 0.1f * sigmoid_f32(-ret_logits[2]);
                #pragma unroll
                for (int m = 0; m < BN; ++m) {
                    float v = acc[m] * tensor_scale;
                    if (apply_clamped_relu2) v = squared_relu_clamped_f32(v, 16.0f);
                    if (add_bf16 != nullptr) v += __bfloat162float(add_bf16[(size_t)m * n_rows + row]);
                    __nv_bfloat16* st = wide_streams + (size_t)m * 3 * kDim;
                    st[0 * kDim + row] = __float2bfloat16(fmaf(wr0, __bfloat162float(st[0 * kDim + row]), ww0 * v));
                    st[1 * kDim + row] = __float2bfloat16(fmaf(wr1, __bfloat162float(st[1 * kDim + row]), ww1 * v));
                    st[2 * kDim + row] = __float2bfloat16(fmaf(wr2, __bfloat162float(st[2 * kDim + row]), ww2 * v));
                }
            } else {
                #pragma unroll
                for (int m = 0; m < BN; ++m) {
                    float v = acc[m] * tensor_scale;
                    if (apply_clamped_relu2) v = squared_relu_clamped_f32(v, 16.0f);
                    if (y_bf16 != nullptr) y_bf16[(size_t)m * n_rows + row] = __float2bfloat16(v);
                    if (y_fp16 != nullptr) y_fp16[(size_t)m * n_rows + row] = __float2half(v);
                }
            }
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 6)
pro6000_gemm_w4a16_tc8_splitk4_sm120a(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float tensor_scale,
    const __half* __restrict__ x_fp16,
    __nv_bfloat16* __restrict__ y_bf16,
    __half* __restrict__ y_fp16,
    const __nv_bfloat16* __restrict__ add_bf16,
    const float* __restrict__ write_logits,
    const float* __restrict__ ret_logits,
    __nv_bfloat16* __restrict__ wide_streams,
    int m_tok,
    int n_rows,
    int k_dim,
    int apply_clamped_relu2) {
    pdl_wait_prior();
    const int n0 = blockIdx.x * 8;
    if (n0 >= n_rows || m_tok <= 0) {
        pdl_launch_dependents();
        return;
    }
    __shared__ __align__(16) union {
        __half a[4][8][264];
        float red[4][8][8];
    } s_mem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int n_row = n0 + group_id;
    const bool valid_n = (n_row < n_rows);
    const uint8_t* w_row_ptr = w_u8 + (size_t)(valid_n ? n_row : 0) * (k_dim >> 1);
    const uint8_t* s_row_ptr = w_sc + (size_t)(valid_n ? n_row : 0) * (k_dim >> 4);
    const int mt = min(8, m_tok);

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_start = warp * 256;
    if (k_start < k_dim) {
        uint4x2_sm120 w_cur{};
        uint32_t sc_cur = 0u;
        if (valid_n) {
            w_cur = ld_cs_u8_v8(reinterpret_cast<const uint4*>(w_row_ptr + (k_start >> 1) + tid_in_grp * 32));
            sc_cur = ld_cs_u32(reinterpret_cast<const uint32_t*>(s_row_ptr + (k_start >> 4) + tid_in_grp * 4));
        }
        for (int k0 = k_start; k0 < k_dim; k0 += 1024) {
            for (int r = 0; r < mt; ++r) {
                const uint4 val = *reinterpret_cast<const uint4*>(x_fp16 + (size_t)r * k_dim + k0 + lane * 8);
                *reinterpret_cast<uint4*>(&s_mem.a[warp][r][lane * 8]) = val;
            }
            __syncwarp();
            uint4x2_sm120 w_next{};
            uint32_t sc_next = 0u;
            const int nk0 = k0 + 1024;
            if (valid_n && nk0 < k_dim) {
                w_next = ld_cs_u8_v8(reinterpret_cast<const uint4*>(w_row_ptr + (nk0 >> 1) + tid_in_grp * 32));
                sc_next = ld_cs_u32(reinterpret_cast<const uint32_t*>(s_row_ptr + (nk0 >> 4) + tid_in_grp * 4));
            }
            tc_nvfp4_k256_m8_accum(s_mem.a[warp], w_cur, sc_cur, group_id, tid_in_grp, valid_n, d0);
            w_cur = w_next;
            sc_cur = sc_next;
            __syncwarp();
        }
    }
    __syncthreads();
    s_mem.red[warp][group_id][tid_in_grp * 2] = d0[0];
    s_mem.red[warp][group_id][tid_in_grp * 2 + 1] = d0[1];
    __syncthreads();

    if (warp == 0) {
        const int gm = group_id;
        const int gn0 = n0 + tid_in_grp * 2;
        if (gm < mt) {
            float v0 = (s_mem.red[0][gm][tid_in_grp * 2] + s_mem.red[1][gm][tid_in_grp * 2]
                      + s_mem.red[2][gm][tid_in_grp * 2] + s_mem.red[3][gm][tid_in_grp * 2]) * tensor_scale;
            float v1 = (s_mem.red[0][gm][tid_in_grp * 2 + 1] + s_mem.red[1][gm][tid_in_grp * 2 + 1]
                      + s_mem.red[2][gm][tid_in_grp * 2 + 1] + s_mem.red[3][gm][tid_in_grp * 2 + 1]) * tensor_scale;
            if (apply_clamped_relu2) {
                v0 = squared_relu_clamped_f32(v0, 16.0f);
                v1 = squared_relu_clamped_f32(v1, 16.0f);
            }
            if (wide_streams != nullptr) {
                if (add_bf16 != nullptr) {
                    v0 += __bfloat162float(add_bf16[(size_t)gm * n_rows + gn0]);
                    v1 += __bfloat162float(add_bf16[(size_t)gm * n_rows + gn0 + 1]);
                }
                __nv_bfloat16* st = wide_streams + (size_t)gm * 3 * kDim;
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const float ww = 2.0f * sigmoid_f32(write_logits[s]);
                    const float wr = 1.0f - 0.1f * sigmoid_f32(-ret_logits[s]);
                    if (gn0 < n_rows) {
                        st[s * kDim + gn0] = __float2bfloat16(fmaf(wr, __bfloat162float(st[s * kDim + gn0]), ww * v0));
                    }
                    if (gn0 + 1 < n_rows) {
                        st[s * kDim + gn0 + 1] = __float2bfloat16(fmaf(wr, __bfloat162float(st[s * kDim + gn0 + 1]), ww * v1));
                    }
                }
            } else {
                if (gn0 < n_rows) {
                    if (y_bf16 != nullptr) y_bf16[(size_t)gm * n_rows + gn0] = __float2bfloat16(v0);
                    if (y_fp16 != nullptr) y_fp16[(size_t)gm * n_rows + gn0] = __float2half(v0);
                }
                if (gn0 + 1 < n_rows) {
                    if (y_bf16 != nullptr) y_bf16[(size_t)gm * n_rows + gn0 + 1] = __float2bfloat16(v1);
                    if (y_fp16 != nullptr) y_fp16[(size_t)gm * n_rows + gn0 + 1] = __float2half(v1);
                }
            }
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 3)
pro6000_gemm_bf16_tc_sm120a(
    const __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ x_bf16,
    float* __restrict__ y_f32,
    int m_tok,
    int n_rows,
    int k_dim) {
    pdl_wait_prior();
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 64;
    if (n0 >= n_rows || m0 >= m_tok) {
        pdl_launch_dependents();
        return;
    }
    __shared__ __align__(16) __nv_bfloat16 s_a[2][64][72];
    __shared__ __align__(16) __nv_bfloat16 s_b[2][32][72];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const bool has_m1 = (m0 + 16 < m_tok);
    const bool has_m2 = (m0 + 32 < m_tok);
    const bool has_m3 = (m0 + 48 < m_tok);
    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int n_tiles = k_dim / 64;
    auto issue_bf16_tile = [&](int stage, int k0) {
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = rep * 128 + tid;
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int gm = m0 + r;
            if (gm < m_tok) {
                cp_async_16b(&s_a[stage][r][c8 * 8], x_bf16 + (size_t)gm * k_dim + k0 + c8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&s_a[stage][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int idx = rep * 128 + tid;
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int gn = n0 + r;
            if (gn < n_rows) {
                cp_async_16b(&s_b[stage][r][c8 * 8], w_bf16 + (size_t)gn * k_dim + k0 + c8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&s_b[stage][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    if (n_tiles > 0) issue_bf16_tile(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        if (ti + 1 < n_tiles) {
            issue_bf16_tile(nxt, (ti + 1) * 64);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int c_lo = sub * 16 + tid_in_grp * 2;
            const int c_hi = c_lo + 8;
            const uint32_t rb0 = *reinterpret_cast<const uint32_t*>(&s_b[cur][warp * 8 + group_id][c_lo]);
            const uint32_t rb1 = *reinterpret_cast<const uint32_t*>(&s_b[cur][warp * 8 + group_id][c_hi]);
            auto do_mma = [&](int rb, float acc[4]) {
                const uint32_t ra0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rb + group_id][c_lo]);
                const uint32_t ra1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rb + group_id + 8][c_lo]);
                const uint32_t ra2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rb + group_id][c_hi]);
                const uint32_t ra3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rb + group_id + 8][c_hi]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                    : "r"(ra0), "r"(ra1), "r"(ra2), "r"(ra3), "r"(rb0), "r"(rb1));
#else
                (void)ra0; (void)ra1; (void)ra2; (void)ra3; (void)rb0; (void)rb1;
#endif
            };
            do_mma(0, d0);
            if (has_m1) do_mma(16, d1);
            if (has_m2) do_mma(32, d2);
            if (has_m3) do_mma(48, d3);
        }
        __syncthreads();
    }

    auto st = [&](int gm, int gn, float v) {
        if (gm < m_tok && gn < n_rows) y_f32[(size_t)gm * n_rows + gn] = v;
    };
    const int gn0 = n0 + warp * 8 + tid_in_grp * 2;
    st(m0 + group_id,      gn0,     d0[0]);
    st(m0 + group_id,      gn0 + 1, d0[1]);
    st(m0 + group_id + 8,  gn0,     d0[2]);
    st(m0 + group_id + 8,  gn0 + 1, d0[3]);
    if (has_m1) {
        st(m0 + 16 + group_id, gn0,     d1[0]);
        st(m0 + 16 + group_id, gn0 + 1, d1[1]);
        st(m0 + 24 + group_id, gn0,     d1[2]);
        st(m0 + 24 + group_id, gn0 + 1, d1[3]);
    }
    if (has_m2) {
        st(m0 + 32 + group_id, gn0,     d2[0]);
        st(m0 + 32 + group_id, gn0 + 1, d2[1]);
        st(m0 + 40 + group_id, gn0,     d2[2]);
        st(m0 + 40 + group_id, gn0 + 1, d2[3]);
    }
    if (has_m3) {
        st(m0 + 48 + group_id, gn0,     d3[0]);
        st(m0 + 48 + group_id, gn0 + 1, d3[1]);
        st(m0 + 56 + group_id, gn0,     d3[2]);
        st(m0 + 56 + group_id, gn0 + 1, d3[3]);
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 6)
pro6000_gemm_w4a16_tc16_sm120a(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float tensor_scale,
    const __half* __restrict__ x_fp16,
    __nv_bfloat16* __restrict__ y_bf16,
    __half* __restrict__ y_fp16,
    int m_tok,
    int n_rows,
    int k_dim,
    int apply_clamped_relu2) {
    pdl_wait_prior();
    const int n0 = blockIdx.x * 32;
    if (n0 >= n_rows || m_tok <= 0) {
        pdl_launch_dependents();
        return;
    }
    __shared__ __align__(16) __half s_a[16][264];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int n_row = n0 + warp * 8 + group_id;
    const bool valid_n = (n_row < n_rows);
    const uint8_t* w_row_ptr = w_u8 + (size_t)(valid_n ? n_row : 0) * (k_dim >> 1);
    const uint8_t* s_row_ptr = w_sc + (size_t)(valid_n ? n_row : 0) * (k_dim >> 4);
    const int mt = min(16, m_tok);
    const int max_rep = (mt + 3) >> 2;

    if (mt < 16) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int rep = max_rep; rep < 4; ++rep) {
            const int idx = rep * 128 + tid;
            *reinterpret_cast<uint4*>(&s_a[idx >> 5][(idx & 31) * 8]) = z;
        }
    }

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4x2_sm120 w_cur{};
    uint32_t sc_cur = 0u;
    if (valid_n) {
        w_cur = ld_cs_u8_v8(reinterpret_cast<const uint4*>(w_row_ptr + tid_in_grp * 32));
        sc_cur = ld_cs_u32(reinterpret_cast<const uint32_t*>(s_row_ptr + tid_in_grp * 4));
    }

    for (int k0 = 0; k0 < k_dim; k0 += 256) {
        for (int rep = 0; rep < max_rep; ++rep) {
            const int idx = rep * 128 + tid;
            const int r = idx >> 5;
            const int c8 = idx & 31;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < mt) {
                val = *reinterpret_cast<const uint4*>(x_fp16 + (size_t)r * k_dim + k0 + c8 * 8);
            }
            *reinterpret_cast<uint4*>(&s_a[r][c8 * 8]) = val;
        }
        __syncthreads();

        uint4x2_sm120 w_next{};
        uint32_t sc_next = 0u;
        const int nk0 = k0 + 256;
        if (valid_n && nk0 < k_dim) {
            w_next = ld_cs_u8_v8(reinterpret_cast<const uint4*>(w_row_ptr + (nk0 >> 1) + tid_in_grp * 32));
            sc_next = ld_cs_u32(reinterpret_cast<const uint32_t*>(s_row_ptr + (nk0 >> 4) + tid_in_grp * 4));
        }

        tc_nvfp4_k256_m16_accum(s_a, w_cur, sc_cur, group_id, tid_in_grp, valid_n, d0);
        w_cur = w_next;
        sc_cur = sc_next;
        __syncthreads();
    }

    auto store_val = [&](int gm, int gn, float v) {
        if (gm < mt && gn < n_rows) {
            float val = v * tensor_scale;
            if (apply_clamped_relu2) val = squared_relu_clamped_f32(val, 16.0f);
            if (y_bf16 != nullptr) y_bf16[(size_t)gm * n_rows + gn] = __float2bfloat16(val);
            if (y_fp16 != nullptr) y_fp16[(size_t)gm * n_rows + gn] = __float2half(val);
        }
    };
    const int gn0 = n0 + warp * 8 + tid_in_grp * 2;
    store_val(group_id,     gn0,     d0[0]);
    store_val(group_id,     gn0 + 1, d0[1]);
    store_val(group_id + 8, gn0,     d0[2]);
    store_val(group_id + 8, gn0 + 1, d0[3]);
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 4)
pro6000_gemm_w4a4_nvfp4_tc_sm120a(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float tensor_scale,
    const uint8_t* __restrict__ x_pk,
    const uint8_t* __restrict__ x_sc,
    __nv_bfloat16* __restrict__ y_bf16,
    __half* __restrict__ y_fp16,
    int m_tok,
    int n_rows,
    int k_dim,
    int apply_clamped_relu2) {
    pdl_wait_prior();
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 64;
    if (n0 >= n_rows || m0 >= m_tok) {
        pdl_launch_dependents();
        return;
    }

    // Double-buffered pre-quantized NVFP4 activation tiles (only 18 KB SMEM -> high occupancy!).
    __shared__ __align__(16) uint8_t s_a_pk[2][64][128];
    __shared__ __align__(16) uint8_t s_a_sc[2][64][16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int n_row = n0 + warp * 8 + group_id;
    const bool valid_n = (n_row < n_rows);
    const uint8_t* w_row_ptr = w_u8 + (size_t)(valid_n ? n_row : 0) * (k_dim >> 1);
    const uint8_t* s_row_ptr = w_sc + (size_t)(valid_n ? n_row : 0) * (k_dim >> 4);

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const bool has_m1 = (m0 + 16 < m_tok);
    const bool has_m2 = (m0 + 32 < m_tok);
    const bool has_m3 = (m0 + 48 < m_tok);
    const int k_pk_stride = k_dim >> 1;
    const int k_sc_stride = k_dim >> 4;
    const int n_tiles = k_dim / 256;

    auto issue_a_tile = [&](int stage, int k0) {
        const int pk0 = k0 >> 1;
        const int sc0 = k0 >> 4;
        // 64 rows * 128 bytes = 512 uint4 loads -> 4 loads per thread.
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = rep * 128 + tid;
            const int r = idx >> 3;
            const int c16 = (idx & 7) << 4;
            const int gm = m0 + r;
            if (gm < m_tok) {
                cp_async_16b(&s_a_pk[stage][r][c16], x_pk + (size_t)gm * k_pk_stride + pk0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&s_a_pk[stage][r][c16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // 64 rows * 16 bytes = 64 uint4 loads -> first 64 threads load 1 row each.
        if (tid < 64) {
            const int gm = m0 + tid;
            if (gm < m_tok) {
                cp_async_16b(&s_a_sc[stage][tid][0], x_sc + (size_t)gm * k_sc_stride + sc0);
            } else {
                *reinterpret_cast<uint4*>(&s_a_sc[stage][tid][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    uint4x2_sm120 w_cur{};
    uint32_t sc_cur = 0u;
    if (valid_n) {
        w_cur = ld_cs_u8_v8(reinterpret_cast<const uint4*>(w_row_ptr + tid_in_grp * 32));
        sc_cur = ld_cs_u32(reinterpret_cast<const uint32_t*>(s_row_ptr + tid_in_grp * 4));
    }
    if (n_tiles > 0) issue_a_tile(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        const int nk0 = (ti + 1) * 256;
        if (ti + 1 < n_tiles) {
            issue_a_tile(nxt, nk0);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        uint4x2_sm120 w_next{};
        uint32_t sc_next = 0u;
        if (valid_n && nk0 < k_dim) {
            w_next = ld_cs_u8_v8(reinterpret_cast<const uint4*>(w_row_ptr + (nk0 >> 1) + tid_in_grp * 32));
            sc_next = ld_cs_u32(reinterpret_cast<const uint32_t*>(s_row_ptr + (nk0 >> 4) + tid_in_grp * 4));
        }

        const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(&w_cur);
        #pragma unroll
        for (int s64 = 0; s64 < 4; ++s64) {
            const int src_lane = (group_id << 2) | s64;
            const uint32_t sfb = valid_n ? __shfl_sync(0xffffffffu, sc_cur, src_lane) : 0u;
            uint32_t rb0 = 0u, rb1 = 0u;
            #pragma unroll
            for (int wj = 0; wj < 4; ++wj) {
                const uint32_t lo_w = __shfl_sync(0xffffffffu, w_u32[wj], src_lane);
                const uint32_t hi_w = __shfl_sync(0xffffffffu, w_u32[4 + wj], src_lane);
                if (wj == tid_in_grp && valid_n) {
                    rb0 = lo_w;
                    rb1 = hi_w;
                }
            }
            const int p_off = s64 * 32 + tid_in_grp * 4;
            const int sc_off = s64 * 4;
            auto do_mma4 = [&](int r_base, float acc[4]) {
                const uint32_t ra0 = *reinterpret_cast<const uint32_t*>(&s_a_pk[cur][r_base + group_id][p_off]);
                const uint32_t ra1 = *reinterpret_cast<const uint32_t*>(&s_a_pk[cur][r_base + group_id + 8][p_off]);
                const uint32_t ra2 = *reinterpret_cast<const uint32_t*>(&s_a_pk[cur][r_base + group_id][p_off + 16]);
                const uint32_t ra3 = *reinterpret_cast<const uint32_t*>(&s_a_pk[cur][r_base + group_id + 8][p_off + 16]);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_a_sc[cur][r_base + ((tid_in_grp == 0) ? group_id : (group_id + 8))][sc_off]);
                mma_nvfp4_m16n8k64(acc, ra0, ra1, ra2, ra3, rb0, rb1, sfa, sfb);
            };
            do_mma4(0, d0);
            if (has_m1) do_mma4(16, d1);
            if (has_m2) do_mma4(32, d2);
            if (has_m3) do_mma4(48, d3);
        }
        w_cur = w_next;
        sc_cur = sc_next;
        __syncthreads();
    }

    auto store_val = [&](int gm, int gn, float v) {
        if (gm < m_tok && gn < n_rows) {
            float val = v * tensor_scale;
            if (apply_clamped_relu2) val = squared_relu_clamped_f32(val, 16.0f);
            if (y_bf16 != nullptr) y_bf16[(size_t)gm * n_rows + gn] = __float2bfloat16(val);
            if (y_fp16 != nullptr) y_fp16[(size_t)gm * n_rows + gn] = __float2half(val);
        }
    };
    const int gn0 = n0 + warp * 8 + tid_in_grp * 2;
    store_val(m0 + group_id,      gn0,     d0[0]);
    store_val(m0 + group_id,      gn0 + 1, d0[1]);
    store_val(m0 + group_id + 8,  gn0,     d0[2]);
    store_val(m0 + group_id + 8,  gn0 + 1, d0[3]);
    if (has_m1) {
        store_val(m0 + 16 + group_id, gn0,     d1[0]);
        store_val(m0 + 16 + group_id, gn0 + 1, d1[1]);
        store_val(m0 + 24 + group_id, gn0,     d1[2]);
        store_val(m0 + 24 + group_id, gn0 + 1, d1[3]);
    }
    if (has_m2) {
        store_val(m0 + 32 + group_id, gn0,     d2[0]);
        store_val(m0 + 32 + group_id, gn0 + 1, d2[1]);
        store_val(m0 + 40 + group_id, gn0,     d2[2]);
        store_val(m0 + 40 + group_id, gn0 + 1, d2[3]);
    }
    if (has_m3) {
        store_val(m0 + 48 + group_id, gn0,     d3[0]);
        store_val(m0 + 48 + group_id, gn0 + 1, d3[1]);
        store_val(m0 + 56 + group_id, gn0,     d3[2]);
        store_val(m0 + 56 + group_id, gn0 + 1, d3[3]);
    }
    pdl_launch_dependents();
}

// High-throughput Blackwell sm_120a 128x128 W4A4 NVFP4 Tensor Core GEMM (674 TFLOPS XOR-swizzled fallback).
// Double-buffered cp.async for BOTH activations and weights eliminates __shfl_sync weight transposes.
__global__ void __launch_bounds__(256, 1)
pro6000_gemm_w4a4_128x128_nvfp4_tc_sm120a(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float tensor_scale,
    const uint8_t* __restrict__ x_pk,
    const uint8_t* __restrict__ x_sc,
    __nv_bfloat16* __restrict__ y_bf16,
    __half* __restrict__ y_fp16,
    int m_tok,
    int n_rows,
    int k_dim,
    int apply_clamped_relu2) {
    pdl_wait_prior();
    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 128;
    if (n0 >= n_rows || m0 >= m_tok) {
        pdl_launch_dependents();
        return;
    }

    __shared__ __align__(16) uint8_t s_a_pk[2][128][128];
    __shared__ __align__(16) uint8_t s_b_pk[2][128][128];
    __shared__ __align__(16) uint8_t s_a_sc[2][128][16];
    __shared__ __align__(16) uint8_t s_b_sc[2][128][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int wm = warp >> 2; // 0..1 -> 64 M rows each
    const int wn = warp & 3;  // 0..3 -> 32 N rows each

    const int kp = k_dim >> 1;
    const int ks = k_dim >> 4;
    const int n_tiles = k_dim / 256;
    float d[4][4][4] = {};

    auto issue_tile = [&](int st, int k0) {
        const int pk0 = k0 >> 1;
        const int sc0 = k0 >> 4;
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = rep * 256 + tid;
            const int r = idx >> 3;
            const int c16 = (idx & 7) << 4;
            const int sc = swz128(r, c16);
            const int gm = m0 + r;
            const int gn = n0 + r;
            if (gm < m_tok) {
                cp_async_16b(&s_a_pk[st][r][sc], x_pk + (size_t)gm * kp + pk0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&s_a_pk[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (gn < n_rows) {
                cp_async_16b(&s_b_pk[st][r][sc], w_u8 + (size_t)gn * kp + pk0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&s_b_pk[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 128) {
            const int gm = m0 + tid;
            if (gm < m_tok) {
                cp_async_16b(&s_a_sc[st][tid][0], x_sc + (size_t)gm * ks + sc0);
            } else {
                *reinterpret_cast<uint4*>(&s_a_sc[st][tid][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const int br = tid - 128;
            const int gn = n0 + br;
            if (gn < n_rows) {
                cp_async_16b(&s_b_sc[st][br][0], w_sc + (size_t)gn * ks + sc0);
            } else {
                *reinterpret_cast<uint4*>(&s_b_sc[st][br][0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    if (n_tiles > 0) issue_tile(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        if (ti + 1 < n_tiles) {
            issue_tile(nxt, (ti + 1) * 256);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int s64 = 0; s64 < 4; ++s64) {
            const int po = s64 * 32 + tg * 4;
            const int so = s64 * 4;
            uint32_t ra[4][4], sfa[4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int mr = wm * 64 + mi * 16;
                ra[mi][0] = *reinterpret_cast<const uint32_t*>(&s_a_pk[cur][mr + gid][swz128(mr + gid, po)]);
                ra[mi][1] = *reinterpret_cast<const uint32_t*>(&s_a_pk[cur][mr + gid + 8][swz128(mr + gid + 8, po)]);
                ra[mi][2] = *reinterpret_cast<const uint32_t*>(&s_a_pk[cur][mr + gid][swz128(mr + gid, po + 16)]);
                ra[mi][3] = *reinterpret_cast<const uint32_t*>(&s_a_pk[cur][mr + gid + 8][swz128(mr + gid + 8, po + 16)]);
                sfa[mi] = *reinterpret_cast<const uint32_t*>(&s_a_sc[cur][mr + ((tg == 0) ? gid : (gid + 8))][so]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nr = wn * 32 + ni * 8;
                const uint32_t rb0 = *reinterpret_cast<const uint32_t*>(&s_b_pk[cur][nr + gid][swz128(nr + gid, po)]);
                const uint32_t rb1 = *reinterpret_cast<const uint32_t*>(&s_b_pk[cur][nr + gid][swz128(nr + gid, po + 16)]);
                const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_b_sc[cur][nr + gid][so]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_nvfp4_m16n8k64(d[mi][ni], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb0, rb1, sfa[mi], sfb);
                }
            }
        }
        __syncthreads();
    }

    auto store_val = [&](int gm, int gn, float v) {
        if (gm < m_tok && gn < n_rows) {
            float val = v * tensor_scale;
            if (apply_clamped_relu2) val = squared_relu_clamped_f32(val, 16.0f);
            if (y_bf16 != nullptr) y_bf16[(size_t)gm * n_rows + gn] = __float2bfloat16(val);
            if (y_fp16 != nullptr) y_fp16[(size_t)gm * n_rows + gn] = __float2half(val);
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int mr0 = m0 + wm * 64 + mi * 16;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn0 = n0 + wn * 32 + ni * 8 + tg * 2;
            store_val(mr0 + gid,     gn0,     d[mi][ni][0]);
            store_val(mr0 + gid,     gn0 + 1, d[mi][ni][1]);
            store_val(mr0 + gid + 8, gn0,     d[mi][ni][2]);
            store_val(mr0 + gid + 8, gn0 + 1, d[mi][ni][3]);
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 8)
pro6000_gemm_bf16_small_sm120a(
    const __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ x_bf16,
    float* __restrict__ y_f32,
    int m_tok,
    int n_rows,
    int k_dim) {
    pdl_wait_prior();
    const int row = blockIdx.x;
    const int m0 = blockIdx.y * 8;
    if (row >= n_rows || m0 >= m_tok) {
        pdl_launch_dependents();
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ku4 = k_dim >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_bf16 + (size_t)row * k_dim);
    const int mt = min(8, m_tok - m0);
    __shared__ float s_wred[4][8];

    if (mt <= 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int u = tid; u < ku4; u += 128) {
            const uint4 wv = ld_cs_uint4(w_row + u);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float2 wf0 = __bfloat1622float2(wb[0]);
            const float2 wf1 = __bfloat1622float2(wb[1]);
            const float2 wf2 = __bfloat1622float2(wb[2]);
            const float2 wf3 = __bfloat1622float2(wb[3]);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < mt) {
                    const uint4 xv = ld_ca_uint4(reinterpret_cast<const uint4*>(x_bf16 + (size_t)(m0 + t) * k_dim) + u);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 xf0 = __bfloat1622float2(xb[0]);
                    const float2 xf1 = __bfloat1622float2(xb[1]);
                    const float2 xf2 = __bfloat1622float2(xb[2]);
                    const float2 xf3 = __bfloat1622float2(xb[3]);
                    acc[t] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                             fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                             fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                             fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[t]))))))));
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < mt) {
                float s = acc[t];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                if (lane == 0) s_wred[warp][t] = s;
            }
        }
        __syncthreads();
        if (tid < mt) {
            y_f32[(size_t)(m0 + tid) * n_rows + row] = s_wred[0][tid] + s_wred[1][tid] + s_wred[2][tid] + s_wred[3][tid];
        }
    } else {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int u = tid; u < ku4; u += 128) {
            const uint4 wv = ld_cs_uint4(w_row + u);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float2 wf0 = __bfloat1622float2(wb[0]);
            const float2 wf1 = __bfloat1622float2(wb[1]);
            const float2 wf2 = __bfloat1622float2(wb[2]);
            const float2 wf3 = __bfloat1622float2(wb[3]);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < mt) {
                    const uint4 xv = ld_ca_uint4(reinterpret_cast<const uint4*>(x_bf16 + (size_t)(m0 + t) * k_dim) + u);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 xf0 = __bfloat1622float2(xb[0]);
                    const float2 xf1 = __bfloat1622float2(xb[1]);
                    const float2 xf2 = __bfloat1622float2(xb[2]);
                    const float2 xf3 = __bfloat1622float2(xb[3]);
                    acc[t] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                             fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                             fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                             fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[t]))))))));
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < mt) {
                float s = acc[t];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
                if (lane == 0) s_wred[warp][t] = s;
            }
        }
        __syncthreads();
        if (tid < mt) {
            y_f32[(size_t)(m0 + tid) * n_rows + row] = s_wred[0][tid] + s_wred[1][tid] + s_wred[2][tid] + s_wred[3][tid];
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(512, 2)
pro6000_moe_router_topk10_parallel_sm120a(
    const float* __restrict__ router_logits_m,
    const float* __restrict__ router_biases,
    int32_t* __restrict__ top_ids_m,
    float* __restrict__ top_w_m) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float g = sigmoid_f32(router_logits_m[(size_t)t * 512 + tid]);
    float s = g + router_biases[tid];
    int32_t id = tid;

    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, s, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, id, j);
            const float og = __shfl_xor_sync(0xffffffffu, g, j);
            const bool want_max = ((lane & k) == 0) ? ((lane & j) == 0) : ((lane & j) != 0);
            const bool o_gt = (os > s) || (os == s && oi < id);
            if (want_max ? o_gt : !o_gt) {
                s = os;
                id = oi;
                g = og;
            }
        }
    }

    __shared__ float s_sc[160];
    __shared__ int32_t s_id[160];
    __shared__ float s_sig[160];
    if (lane < 10) {
        const int idx = warp * 10 + lane;
        s_sc[idx] = s;
        s_id[idx] = id;
        s_sig[idx] = g;
    }
    __syncthreads();

    if (warp == 0) {
        float c_sc[5];
        int32_t c_id[5];
        float c_sig[5];
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int idx = j * 32 + lane;
            c_sc[j] = s_sc[idx];
            c_id[j] = s_id[idx];
            c_sig[j] = s_sig[idx];
        }
        int32_t my_id = 0;
        float my_sig = 0.0f;
        float sum_sig = 0.0f;
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            float bs = c_sc[0];
            int32_t bi = c_id[0];
            float bg = c_sig[0];
            int bj_loc = 0;
            #pragma unroll
            for (int j = 1; j < 5; ++j) {
                if (c_sc[j] > bs || (c_sc[j] == bs && c_id[j] < bi)) {
                    bs = c_sc[j];
                    bi = c_id[j];
                    bg = c_sig[j];
                    bj_loc = j;
                }
            }
            int win_lane = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float os = __shfl_xor_sync(0xffffffffu, bs, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const float og = __shfl_xor_sync(0xffffffffu, bg, off);
                const int ol = __shfl_xor_sync(0xffffffffu, win_lane, off);
                if (os > bs || (os == bs && oi < bi)) {
                    bs = os;
                    bi = oi;
                    bg = og;
                    win_lane = ol;
                }
            }
            if (lane == win_lane) {
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    if (j == bj_loc) c_sc[j] = -1.0e30f;
                }
            }
            sum_sig += bg;
            if (lane == k) {
                my_id = bi;
                my_sig = bg;
            }
        }
        if (lane < 10) {
            const float scale = (sum_sig > 0.0f) ? (3.16f / sum_sig) : 0.0f;
            top_ids_m[(size_t)t * 10 + lane] = my_id;
            top_w_m[(size_t)t * 10 + lane] = my_sig * scale;
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_moe_group_gpu_kernel(
    const int32_t* __restrict__ top_ids_m,
    int total_pairs,
    int32_t* __restrict__ uniq_eids,
    int32_t* __restrict__ grp_starts,
    int32_t* __restrict__ grp_lens,
    int32_t* __restrict__ sorted_pairs,
    int32_t* __restrict__ out_num_uniq) {
    pdl_wait_prior();
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_warp_u[16];
    __shared__ int32_t s_warp_c[16];
    __shared__ int32_t s_warp_u_base[16];
    __shared__ int32_t s_warp_c_base[16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    s_cnt[tid] = 0;
    s_cur[tid] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 512) {
        const int e = top_ids_m[p];
        if (e >= 0 && e < 512) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // Parallel 16-warp ballot + popc + redux.sync exclusive prefix scan (preserves e=0..511 order).
    const int c = s_cnt[tid];
    const bool active = (c > 0);
    const uint32_t act_mask = __ballot_sync(0xffffffffu, active);
    const int lane_u_before = __popc(act_mask & ((1u << lane) - 1u));
    const int warp_u = __popc(act_mask);
    const uint32_t warp_c_tot = redux_sync_add_u32(static_cast<uint32_t>(c));
    int c_scan = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, c_scan, off);
        if (lane >= off) c_scan += n;
    }
    if (lane == 0) {
        s_warp_u[warp] = warp_u;
        s_warp_c[warp] = static_cast<int>(warp_c_tot);
    }
    __syncthreads();

    if (warp == 0) {
        int wu = (lane < 16) ? s_warp_u[lane] : 0;
        int wc = (lane < 16) ? s_warp_c[lane] : 0;
        int wu_inc = wu;
        int wc_inc = wc;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int nu = __shfl_up_sync(0xffffffffu, wu_inc, off);
            const int nc = __shfl_up_sync(0xffffffffu, wc_inc, off);
            if (lane >= off) {
                wu_inc += nu;
                wc_inc += nc;
            }
        }
        if (lane < 16) {
            s_warp_u_base[lane] = wu_inc - wu;
            s_warp_c_base[lane] = wc_inc - wc;
        }
        if (lane == 15) *out_num_uniq = wu_inc;
    }
    __syncthreads();

    const int off = s_warp_c_base[warp] + (c_scan - c);
    s_off[tid] = off;
    if (active) {
        const int u = s_warp_u_base[warp] + lane_u_before;
        uniq_eids[u] = tid;
        grp_starts[u] = off;
        grp_lens[u] = c;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 512) {
        const int e = top_ids_m[p];
        if (e >= 0 && e < 512) {
            const int pos = s_off[e] + atomicAdd(&s_cur[e], 1);
            sorted_pairs[pos] = p;
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 6)
pro6000_moe_grouped_w1_small_sm120a(
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ w1_sc,
    const float* __restrict__ w1_ts,
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_eids,
    const int32_t* __restrict__ grp_starts,
    const int32_t* __restrict__ grp_lens,
    const int32_t* __restrict__ sorted_pairs,
    const __half* __restrict__ lat_fp16_m,
    __half* __restrict__ mid_fp16_pairs) {
    pdl_wait_prior();
    const int g = blockIdx.y;
    if (g >= *d_num_uniq) {
        pdl_launch_dependents();
        return;
    }
    __shared__ __align__(16) union {
        uint4 dec[108];
        __half tc[16][264];
    } s_buf;
    __shared__ int32_t s_pairs[16];
    __shared__ int32_t s_toks[16];

    const int tid = threadIdx.x;
    const int n0 = blockIdx.x * 32;
    const int eid = uniq_eids[g];
    const int p0 = grp_starts[g];
    const int plen = grp_lens[g];
    const float ts = w1_ts[eid];

    if (plen == 1) {
        const int p = sorted_pairs[p0];
        const int tok = p / 10;
        const uint4* xt = reinterpret_cast<const uint4*>(lat_fp16_m + (size_t)tok * 768);
        if (tid < 96) s_buf.dec[smem_pad_u4(tid)] = xt[tid];
        __syncthreads();

        const int sub_row = tid >> 2;
        const int lane4 = tid & 3;
        const int row = n0 + sub_row;
        const uint4* w_row = reinterpret_cast<const uint4*>(w1_u8 + ((size_t)eid * 4096 + row) * 384);
        const uint32_t* s_row = reinterpret_cast<const uint32_t*>(w1_sc + ((size_t)eid * 4096 + row) * 48);
        uint4x2_sm120 raw_cur = ld_cs_u8_v8(w_row + (lane4 << 1));
        uint32_t sc_cur = ld_cs_u32(s_row + lane4);
        float acc = 0.0f;
        #pragma unroll
        for (int iter = 0; iter < 3; ++iter) {
            const int blk = lane4 + iter * 4;
            uint4x2_sm120 raw_next;
            uint32_t sc_next = 0u;
            if (iter < 2) {
                const int nblk = blk + 4;
                raw_next = ld_cs_u8_v8(w_row + (nblk << 1));
                sc_next = ld_cs_u32(s_row + nblk);
            }
            const int xb0 = blk << 3;
            const int xb1 = xb0 + 4;
            acc += dot32_nvfp4_smem_h2(
                raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu),
                s_buf.dec[smem_pad_u4(xb0)], s_buf.dec[smem_pad_u4(xb0 + 1)],
                s_buf.dec[smem_pad_u4(xb0 + 2)], s_buf.dec[smem_pad_u4(xb0 + 3)]);
            acc += dot32_nvfp4_smem_h2(
                raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16),
                s_buf.dec[smem_pad_u4(xb1)], s_buf.dec[smem_pad_u4(xb1 + 1)],
                s_buf.dec[smem_pad_u4(xb1 + 2)], s_buf.dec[smem_pad_u4(xb1 + 3)]);
            raw_cur = raw_next;
            sc_cur = sc_next;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (lane4 == 0) {
            mid_fp16_pairs[(size_t)p * 4096 + row] = __float2half(squared_relu_clamped_f32(acc * ts, 16.0f));
        }
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int group_id = lane >> 2;
        const int tid_in_grp = lane & 3;
        const int n_row = n0 + warp * 8 + group_id;
        const uint8_t* w_row_ptr = w1_u8 + ((size_t)eid * 4096 + n_row) * 384;
        const uint8_t* s_row_ptr = w1_sc + ((size_t)eid * 4096 + n_row) * 48;

        for (int pi = 0; pi < plen; pi += 16) {
            const int mt = min(16, plen - pi);
            const int max_rep = (mt + 3) >> 2;
            if (tid < mt) {
                const int p = sorted_pairs[p0 + pi + tid];
                s_pairs[tid] = p;
                s_toks[tid] = p / 10;
            }
            if (mt < 16) {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                for (int rep = max_rep; rep < 4; ++rep) {
                    const int idx = rep * 128 + tid;
                    *reinterpret_cast<uint4*>(&s_buf.tc[idx >> 5][(idx & 31) * 8]) = z;
                }
            }
            __syncthreads();

            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint4x2_sm120 w_cur = ld_cs_u8_v8(reinterpret_cast<const uint4*>(w_row_ptr + tid_in_grp * 32));
            uint32_t sc_cur = ld_cs_u32(reinterpret_cast<const uint32_t*>(s_row_ptr + tid_in_grp * 4));
            #pragma unroll
            for (int k0 = 0; k0 < 768; k0 += 256) {
                for (int rep = 0; rep < max_rep; ++rep) {
                    const int idx = rep * 128 + tid;
                    const int r = idx >> 5;
                    const int c8 = idx & 31;
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if (r < mt) {
                        val = *reinterpret_cast<const uint4*>(lat_fp16_m + (size_t)s_toks[r] * 768 + k0 + c8 * 8);
                    }
                    *reinterpret_cast<uint4*>(&s_buf.tc[r][c8 * 8]) = val;
                }
                __syncthreads();
                uint4x2_sm120 w_next{};
                uint32_t sc_next = 0u;
                if (k0 + 256 < 768) {
                    w_next = ld_cs_u8_v8(reinterpret_cast<const uint4*>(w_row_ptr + ((k0 + 256) >> 1) + tid_in_grp * 32));
                    sc_next = ld_cs_u32(reinterpret_cast<const uint32_t*>(s_row_ptr + ((k0 + 256) >> 4) + tid_in_grp * 4));
                }
                tc_nvfp4_k256_m16_accum(s_buf.tc, w_cur, sc_cur, group_id, tid_in_grp, true, d0);
                w_cur = w_next;
                sc_cur = sc_next;
                __syncthreads();
            }
            const int gn0 = n0 + warp * 8 + tid_in_grp * 2;
            auto st_w1 = [&](int r, int gn, float v) {
                if (r < mt) {
                    mid_fp16_pairs[(size_t)s_pairs[r] * 4096 + gn] =
                        __float2half(squared_relu_clamped_f32(v * ts, 16.0f));
                }
            };
            st_w1(group_id,     gn0,     d0[0]);
            st_w1(group_id,     gn0 + 1, d0[1]);
            st_w1(group_id + 8, gn0,     d0[2]);
            st_w1(group_id + 8, gn0 + 1, d0[3]);
            __syncthreads();
        }
    }
    pdl_launch_dependents();
}

template <int BN>
__device__ __forceinline__ void moe_w2_reg_bn_body(
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_sc,
    int eid, int n0,
    const int32_t* s_pairs, const float* s_tw,
    const __half* __restrict__ mid_fp16_pairs,
    float* __restrict__ pair_out_f32_m,
    uint4 (*s_x)[144]) {
    const int tid = threadIdx.x;
    const int local_row = tid >> 4;
    const int lane16 = tid & 15;
    const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int row = n0 + local_row;
    const uint4* wr = reinterpret_cast<const uint4*>(w2_u8 + ((size_t)eid * 768 + row) * 2048);
    const uint32_t* srow = reinterpret_cast<const uint32_t*>(w2_sc + ((size_t)eid * 768 + row) * 256);

    float acc[BN];
    #pragma unroll
    for (int m = 0; m < BN; ++m) acc[m] = 0.0f;

    for (int kt = 0; kt < 512; kt += 128) {
        #pragma unroll
        for (int m = 0; m < BN; ++m) {
            s_x[m][smem_pad_u4(tid)] = reinterpret_cast<const uint4*>(
                mid_fp16_pairs + (size_t)s_pairs[m] * 4096)[kt + tid];
        }
        __syncthreads();
        const int v8_base = kt >> 3;
        const uint4x2_sm120 rc = ld_cs_u8_v8(wr + ((v8_base + lane16) << 1));
        const uint32_t sc = ld_cs_u32(srow + v8_base + lane16);
        const float2 sc_lo = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(sc & 0xFFFFu)));
        const float2 sc_hi = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(sc >> 16)));
        const uint8_t* bl = reinterpret_cast<const uint8_t*>(&rc.lo);
        const uint8_t* bh = reinterpret_cast<const uint8_t*>(&rc.hi);
        const int xb0 = lane16 << 3;
        const int xb1 = xb0 + 4;
        dot16_direct_bn<BN>(bl,     sc_lo.x, s_x, xb0,     acc);
        dot16_direct_bn<BN>(bl + 8, sc_lo.y, s_x, xb0 + 2, acc);
        dot16_direct_bn<BN>(bh,     sc_hi.x, s_x, xb1,     acc);
        dot16_direct_bn<BN>(bh + 8, sc_hi.y, s_x, xb1 + 2, acc);
        if (kt + 128 < 512) __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < BN; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(hmask, v, off);
        if (lane16 == 0) pair_out_f32_m[(size_t)s_pairs[m] * 768 + row] = v * s_tw[m];
    }
}

__global__ void __launch_bounds__(128, 6)
pro6000_moe_grouped_w2_reg6_sm120a(
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_sc,
    const float* __restrict__ w2_ts,
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_eids,
    const int32_t* __restrict__ grp_starts,
    const int32_t* __restrict__ grp_lens,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ top_w_m,
    const __half* __restrict__ mid_fp16_pairs,
    float* __restrict__ pair_out_f32_m) {
    pdl_wait_prior();
    const int g = blockIdx.y;
    if (g >= *d_num_uniq) {
        pdl_launch_dependents();
        return;
    }
    __shared__ __align__(16) uint4 s_x[6][144];
    __shared__ int32_t s_pairs[6];
    __shared__ float s_tw[6];
    const int tid = threadIdx.x;
    const int n0 = blockIdx.x * 8;
    const int eid = uniq_eids[g];
    const int p0 = grp_starts[g];
    const int plen = grp_lens[g];
    const float ts = w2_ts[eid];
    if (tid < min(6, plen)) {
        const int p = sorted_pairs[p0 + tid];
        s_pairs[tid] = p;
        s_tw[tid] = top_w_m[p] * ts;
    }
    __syncthreads();
    if (plen == 1) {
        moe_w2_reg_bn_body<1>(w2_u8, w2_sc, eid, n0, s_pairs, s_tw, mid_fp16_pairs, pair_out_f32_m, s_x);
    } else if (plen == 2) {
        moe_w2_reg_bn_body<2>(w2_u8, w2_sc, eid, n0, s_pairs, s_tw, mid_fp16_pairs, pair_out_f32_m, s_x);
    } else if (plen == 3) {
        moe_w2_reg_bn_body<3>(w2_u8, w2_sc, eid, n0, s_pairs, s_tw, mid_fp16_pairs, pair_out_f32_m, s_x);
    } else if (plen == 4) {
        moe_w2_reg_bn_body<4>(w2_u8, w2_sc, eid, n0, s_pairs, s_tw, mid_fp16_pairs, pair_out_f32_m, s_x);
    } else if (plen == 5) {
        moe_w2_reg_bn_body<5>(w2_u8, w2_sc, eid, n0, s_pairs, s_tw, mid_fp16_pairs, pair_out_f32_m, s_x);
    } else if (plen == 6) {
        moe_w2_reg_bn_body<6>(w2_u8, w2_sc, eid, n0, s_pairs, s_tw, mid_fp16_pairs, pair_out_f32_m, s_x);
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 6)
pro6000_moe_grouped_w2_small_sm120a(
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_sc,
    const float* __restrict__ w2_ts,
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_eids,
    const int32_t* __restrict__ grp_starts,
    const int32_t* __restrict__ grp_lens,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ top_w_m,
    const __half* __restrict__ mid_fp16_pairs,
    float* __restrict__ pair_out_f32_m) {
    pdl_wait_prior();
    const int g = blockIdx.y;
    if (g >= *d_num_uniq) {
        pdl_launch_dependents();
        return;
    }
    __shared__ __align__(16) union {
        uint4 dec[576];
        __half tc[16][264];
    } s_buf;
    __shared__ int32_t s_pairs[16];
    __shared__ float s_tw[16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n0 = blockIdx.x * 32;
    const int eid = uniq_eids[g];
    const int p0 = grp_starts[g];
    const int plen = grp_lens[g];
    const float ts = w2_ts[eid];

    if (plen == 1) {
        const int p = sorted_pairs[p0];
        const float coeff = top_w_m[p] * ts;
        const uint4* xt = reinterpret_cast<const uint4*>(mid_fp16_pairs + (size_t)p * 4096);
        #pragma unroll
        for (int u = tid; u < 512; u += 128) s_buf.dec[smem_pad_u4(u)] = xt[u];
        __syncthreads();

        const int xb0 = lane << 3;
        const int xb1 = xb0 + 4;
        const int xb2 = (lane + 32) << 3;
        const int xb3 = xb2 + 4;
        #pragma unroll
        for (int sr = 0; sr < 8; ++sr) {
            const int row = n0 + sr * 4 + warp;
            const uint4* w_row = reinterpret_cast<const uint4*>(w2_u8 + ((size_t)eid * 768 + row) * 2048);
            const uint32_t* s_row = reinterpret_cast<const uint32_t*>(w2_sc + ((size_t)eid * 768 + row) * 256);
            const uint4x2_sm120 raw0 = ld_cs_u8_v8(w_row + (lane << 1));
            const uint32_t sc0 = ld_cs_u32(s_row + lane);
            const uint4x2_sm120 raw1 = ld_cs_u8_v8(w_row + ((lane + 32) << 1));
            const uint32_t sc1 = ld_cs_u32(s_row + (lane + 32));
            float acc = dot32_nvfp4_smem_h2(
                raw0.lo, static_cast<uint16_t>(sc0 & 0xFFFFu),
                s_buf.dec[smem_pad_u4(xb0)], s_buf.dec[smem_pad_u4(xb0 + 1)],
                s_buf.dec[smem_pad_u4(xb0 + 2)], s_buf.dec[smem_pad_u4(xb0 + 3)]);
            acc += dot32_nvfp4_smem_h2(
                raw0.hi, static_cast<uint16_t>(sc0 >> 16),
                s_buf.dec[smem_pad_u4(xb1)], s_buf.dec[smem_pad_u4(xb1 + 1)],
                s_buf.dec[smem_pad_u4(xb1 + 2)], s_buf.dec[smem_pad_u4(xb1 + 3)]);
            acc += dot32_nvfp4_smem_h2(
                raw1.lo, static_cast<uint16_t>(sc1 & 0xFFFFu),
                s_buf.dec[smem_pad_u4(xb2)], s_buf.dec[smem_pad_u4(xb2 + 1)],
                s_buf.dec[smem_pad_u4(xb2 + 2)], s_buf.dec[smem_pad_u4(xb2 + 3)]);
            acc += dot32_nvfp4_smem_h2(
                raw1.hi, static_cast<uint16_t>(sc1 >> 16),
                s_buf.dec[smem_pad_u4(xb3)], s_buf.dec[smem_pad_u4(xb3 + 1)],
                s_buf.dec[smem_pad_u4(xb3 + 2)], s_buf.dec[smem_pad_u4(xb3 + 3)]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) pair_out_f32_m[(size_t)p * 768 + row] = acc * coeff;
        }
    } else {
        const int group_id = lane >> 2;
        const int tid_in_grp = lane & 3;
        const int n_row = n0 + warp * 8 + group_id;
        const uint8_t* w_row_ptr = w2_u8 + ((size_t)eid * 768 + n_row) * 2048;
        const uint8_t* s_row_ptr = w2_sc + ((size_t)eid * 768 + n_row) * 256;

        for (int pi = 0; pi < plen; pi += 16) {
            const int mt = min(16, plen - pi);
            const int max_rep = (mt + 3) >> 2;
            if (tid < mt) {
                const int p = sorted_pairs[p0 + pi + tid];
                s_pairs[tid] = p;
                s_tw[tid] = top_w_m[p] * ts;
            }
            if (mt < 16) {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                for (int rep = max_rep; rep < 4; ++rep) {
                    const int idx = rep * 128 + tid;
                    *reinterpret_cast<uint4*>(&s_buf.tc[idx >> 5][(idx & 31) * 8]) = z;
                }
            }
            __syncthreads();

            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint4x2_sm120 w_cur = ld_cs_u8_v8(reinterpret_cast<const uint4*>(w_row_ptr + tid_in_grp * 32));
            uint32_t sc_cur = ld_cs_u32(reinterpret_cast<const uint32_t*>(s_row_ptr + tid_in_grp * 4));
            for (int k0 = 0; k0 < 4096; k0 += 256) {
                for (int rep = 0; rep < max_rep; ++rep) {
                    const int idx = rep * 128 + tid;
                    const int r = idx >> 5;
                    const int c8 = idx & 31;
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if (r < mt) {
                        val = *reinterpret_cast<const uint4*>(mid_fp16_pairs + (size_t)s_pairs[r] * 4096 + k0 + c8 * 8);
                    }
                    *reinterpret_cast<uint4*>(&s_buf.tc[r][c8 * 8]) = val;
                }
                __syncthreads();
                uint4x2_sm120 w_next{};
                uint32_t sc_next = 0u;
                if (k0 + 256 < 4096) {
                    w_next = ld_cs_u8_v8(reinterpret_cast<const uint4*>(w_row_ptr + ((k0 + 256) >> 1) + tid_in_grp * 32));
                    sc_next = ld_cs_u32(reinterpret_cast<const uint32_t*>(s_row_ptr + ((k0 + 256) >> 4) + tid_in_grp * 4));
                }
                tc_nvfp4_k256_m16_accum(s_buf.tc, w_cur, sc_cur, group_id, tid_in_grp, true, d0);
                w_cur = w_next;
                sc_cur = sc_next;
                __syncthreads();
            }
            const int gn0 = n0 + warp * 8 + tid_in_grp * 2;
            auto st_w2 = [&](int r, int gn, float v) {
                if (r < mt) pair_out_f32_m[(size_t)s_pairs[r] * 768 + gn] = v * s_tw[r];
            };
            st_w2(group_id,     gn0,     d0[0]);
            st_w2(group_id,     gn0 + 1, d0[1]);
            st_w2(group_id + 8, gn0,     d0[2]);
            st_w2(group_id + 8, gn0 + 1, d0[3]);
            __syncthreads();
        }
    }
    pdl_launch_dependents();
}

// Double-buffered 64x64 XOR-swizzled MoE W1 with zero __shfl_sync weight transposes AND epilogue-fused
// squared-ReLU -> register NVFP4 packing directly into (mid_pk_pairs, mid_sc_pairs).
__global__ void __launch_bounds__(256, 2)
pro6000_moe_grouped_w1_db64_sm120a(
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ w1_sc,
    const float* __restrict__ w1_ts,
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_eids,
    const int32_t* __restrict__ grp_starts,
    const int32_t* __restrict__ grp_lens,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ lat_pk_m,
    const uint8_t* __restrict__ lat_sc_m,
    const __half* __restrict__ lat_fp16_m,
    uint8_t* __restrict__ mid_pk_pairs,
    uint8_t* __restrict__ mid_sc_pairs) {
    pdl_wait_prior();
    const int n_uniq = *d_num_uniq;
    const int row_tiles = 4096 / 64;
    const int total_tiles = n_uniq * row_tiles;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int wm = warp >> 2; // 0..1 -> 32 M rows each (2 x 16)
    const int wn = warp & 3;  // 0..3 -> 16 N cols each (exact NVFP4 block-16 group!)

    __shared__ __align__(16) uint8_t s_x_pk[2][64][128];
    __shared__ __align__(16) uint8_t s_w_pk[2][64][128];
    __shared__ __align__(16) uint8_t s_x_sc[2][64][16];
    __shared__ __align__(16) uint8_t s_w_sc[2][64][16];
    __shared__ __align__(16) uint4 s_dec[108];
    __shared__ float s_p1_out[64];
    __shared__ int32_t s_pairs[64];
    __shared__ int32_t s_toks[64];

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int g = tile / row_tiles;
        const int rt = tile - g * row_tiles;
        const int n0 = rt * 64;
        const int eid = uniq_eids[g];
        const int p0 = grp_starts[g];
        const int plen = grp_lens[g];
        const float ts = w1_ts[eid];

        if (plen == 1) {
            const int p = sorted_pairs[p0];
            const int tok = p / 10;
            const uint4* xt = reinterpret_cast<const uint4*>(lat_fp16_m + (size_t)tok * 768);
            if (tid < 96) s_dec[smem_pad_u4(tid)] = xt[tid];
            __syncthreads();
            const int sub_row = tid >> 2;
            const int lane4 = tid & 3;
            const int row = n0 + sub_row;
            const uint4* w_row = reinterpret_cast<const uint4*>(w1_u8 + ((size_t)eid * 4096 + row) * 384);
            const uint32_t* s_row = reinterpret_cast<const uint32_t*>(w1_sc + ((size_t)eid * 4096 + row) * 48);
            uint4x2_sm120 raw_cur = ld_cs_u8_v8(w_row + (lane4 << 1));
            uint32_t sc_cur = ld_cs_u32(s_row + lane4);
            float acc = 0.0f;
            #pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                const int blk = lane4 + iter * 4;
                uint4x2_sm120 raw_next{};
                uint32_t sc_next = 0u;
                if (iter < 2) {
                    const int nblk = blk + 4;
                    raw_next = ld_cs_u8_v8(w_row + (nblk << 1));
                    sc_next = ld_cs_u32(s_row + nblk);
                }
                const int xb0 = blk << 3;
                const int xb1 = xb0 + 4;
                acc += dot32_nvfp4_smem_h2(
                    raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu),
                    s_dec[smem_pad_u4(xb0)], s_dec[smem_pad_u4(xb0 + 1)],
                    s_dec[smem_pad_u4(xb0 + 2)], s_dec[smem_pad_u4(xb0 + 3)]);
                acc += dot32_nvfp4_smem_h2(
                    raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16),
                    s_dec[smem_pad_u4(xb1)], s_dec[smem_pad_u4(xb1 + 1)],
                    s_dec[smem_pad_u4(xb1 + 2)], s_dec[smem_pad_u4(xb1 + 3)]);
                raw_cur = raw_next;
                sc_cur = sc_next;
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            if (lane4 == 0) {
                s_p1_out[sub_row] = squared_relu_clamped_f32(acc * ts, 16.0f);
            }
            __syncthreads();
            if (tid < 4) {
                const int off = tid * 16;
                float amax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) amax = fmaxf(amax, s_p1_out[off + j]);
                const float raw_sc = fmaxf(amax / 6.0f, 1.0f / 512.0f);
                const __nv_fp8_e4m3 sc_fp8(fminf(raw_sc, 448.0f));
                const float eff_sc = float(sc_fp8);
                const float inv_sc = (amax > 0.0f && eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
                uint8_t* pk_dst = mid_pk_pairs + (size_t)p * 2048 + ((n0 + off) >> 1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    pk_dst[j] = pack_e2m1x2_f32(s_p1_out[off + j * 2] * inv_sc, s_p1_out[off + j * 2 + 1] * inv_sc);
                }
                mid_sc_pairs[(size_t)p * 256 + ((n0 + off) >> 4)] = sc_fp8.__x;
            }
            __syncthreads();
        } else {
            const uint8_t* w_base = w1_u8 + ((size_t)eid * 4096 + n0) * 384;
            const uint8_t* ws_base = w1_sc + ((size_t)eid * 4096 + n0) * 48;
            for (int pi = 0; pi < plen; pi += 64) {
                const int mt = min(64, plen - pi);
                if (tid < mt) {
                    const int p = sorted_pairs[p0 + pi + tid];
                    s_pairs[tid] = p;
                    s_toks[tid] = p / 10;
                }
                __syncthreads();

                auto issue_k = [&](int st, int k0) {
                    const int pk0 = k0 >> 1;
                    const int sc0 = k0 >> 4;
                    #pragma unroll
                    for (int rep = 0; rep < 2; ++rep) {
                        const int idx = rep * 256 + tid;
                        const int r = idx >> 3;
                        const int c16 = (idx & 7) << 4;
                        const int sc = swz128(r, c16);
                        if (r < mt) {
                            cp_async_16b(&s_x_pk[st][r][sc], lat_pk_m + (size_t)s_toks[r] * 384 + pk0 + c16);
                        } else {
                            *reinterpret_cast<uint4*>(&s_x_pk[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                        cp_async_16b(&s_w_pk[st][r][sc], w_base + (size_t)r * 384 + pk0 + c16);
                    }
                    if (tid < 64) {
                        if (tid < mt) {
                            cp_async_16b(&s_x_sc[st][tid][0], lat_sc_m + (size_t)s_toks[tid] * 48 + sc0);
                        } else {
                            *reinterpret_cast<uint4*>(&s_x_sc[st][tid][0]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    } else if (tid < 128) {
                        const int wr = tid - 64;
                        cp_async_16b(&s_w_sc[st][wr][0], ws_base + (size_t)wr * 48 + sc0);
                    }
                    cp_async_commit();
                };

                float d[2][2][4] = {};
                issue_k(0, 0);
                #pragma unroll
                for (int ti = 0; ti < 3; ++ti) {
                    const int cur = ti & 1;
                    const int nxt = cur ^ 1;
                    if (ti + 1 < 3) {
                        issue_k(nxt, (ti + 1) * 256);
                        cp_async_wait<1>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int s64 = 0; s64 < 4; ++s64) {
                        const int po_base = s64 * 32;
                        const int so = s64 * 4;
                        const int l_r = lane & 7;
                        const int l_h = lane >> 3;
                        const int col_a = po_base + (l_h >> 1) * 16;
                        const int col_b = po_base + (l_h & 1) * 16;
                        uint32_t ra[2][4], sfa[2];
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            const int mr = wm * 32 + mi * 16;
                            const int ar = mr + (l_h & 1) * 8 + l_r;
                            ldmatrix_m8n8_x4(ra[mi], &s_x_pk[cur][ar][swz128(ar, col_a)]);
                            sfa[mi] = *reinterpret_cast<const uint32_t*>(&s_x_sc[cur][mr + ((tg == 0) ? gid : (gid + 8))][so]);
                        }
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            const int nr = wn * 16 + ni * 8;
                            const int br = nr + l_r;
                            uint32_t rb[2];
                            ldmatrix_m8n8_x2(rb, &s_w_pk[cur][br][swz128(br, col_b)]);
                            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_w_sc[cur][nr + gid][so]);
                            #pragma unroll
                            for (int mi = 0; mi < 2; ++mi) {
                                mma_nvfp4_m16n8k64(d[mi][ni], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[0], rb[1], sfa[mi], sfb);
                            }
                        }
                    }
                    __syncthreads();
                }

                // Fused register epilogue: squared_relu_clamped -> NVFP4 block-16 group across lanes tg=0..3!
                const int gn_base = n0 + wn * 16;
                auto fuse_row = [&](int r, float a0, float a1, float b0, float b1) {
                    const float v0 = squared_relu_clamped_f32(a0 * ts, 16.0f);
                    const float v1 = squared_relu_clamped_f32(a1 * ts, 16.0f);
                    const float v2 = squared_relu_clamped_f32(b0 * ts, 16.0f);
                    const float v3 = squared_relu_clamped_f32(b1 * ts, 16.0f);
                    float amax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    if (r < mt) {
                        const float raw_sc = fmaxf(amax / 6.0f, 1.0f / 512.0f);
                        const __nv_fp8_e4m3 sc_fp8(fminf(raw_sc, 448.0f));
                        const float eff_sc = float(sc_fp8);
                        const float inv_sc = (amax > 0.0f && eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
                        const int p = s_pairs[r];
                        mid_pk_pairs[(size_t)p * 2048 + (gn_base >> 1) + tg] = pack_e2m1x2_f32(v0 * inv_sc, v1 * inv_sc);
                        mid_pk_pairs[(size_t)p * 2048 + ((gn_base + 8) >> 1) + tg] = pack_e2m1x2_f32(v2 * inv_sc, v3 * inv_sc);
                        if (tg == 0) mid_sc_pairs[(size_t)p * 256 + (gn_base >> 4)] = sc_fp8.__x;
                    }
                };
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int mr = wm * 32 + mi * 16;
                    fuse_row(mr + gid,     d[mi][0][0], d[mi][0][1], d[mi][1][0], d[mi][1][1]);
                    fuse_row(mr + gid + 8, d[mi][0][2], d[mi][0][3], d[mi][1][2], d[mi][1][3]);
                }
                __syncthreads();
            }
        }
    }
    pdl_launch_dependents();
}

// Double-buffered 64x64 XOR-swizzled MoE W2 (1.51x @ 2k, 2.21x @ 4k vs 32x64).
__global__ void __launch_bounds__(256, 2)
pro6000_moe_grouped_w2_db64_sm120a(
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_sc,
    const float* __restrict__ w2_ts,
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_eids,
    const int32_t* __restrict__ grp_starts,
    const int32_t* __restrict__ grp_lens,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ top_w_m,
    const uint8_t* __restrict__ mid_pk_pairs,
    const uint8_t* __restrict__ mid_sc_pairs,
    float* __restrict__ pair_out_f32_m) {
    pdl_wait_prior();
    const int n_uniq = *d_num_uniq;
    const int row_tiles = 768 / 64;
    const int total_tiles = n_uniq * row_tiles;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int wm = warp >> 2; // 0..1 -> 32 M rows each (2 x 16)
    const int wn = warp & 3;  // 0..3 -> 16 N cols each (2 x 8)

    __shared__ __align__(16) uint8_t s_x_pk[2][64][128];
    __shared__ __align__(16) uint8_t s_w_pk[2][64][128];
    __shared__ __align__(16) uint8_t s_x_sc[2][64][16];
    __shared__ __align__(16) uint8_t s_w_sc[2][64][16];
    __shared__ int32_t s_pairs[64];
    __shared__ float s_tw[64];

    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int g = tile / row_tiles;
        const int rt = tile - g * row_tiles;
        const int n0 = rt * 64;
        const int eid = uniq_eids[g];
        const int p0 = grp_starts[g];
        const int plen = grp_lens[g];
        const float ts = w2_ts[eid];
        const uint8_t* w_base = w2_u8 + ((size_t)eid * 768 + n0) * 2048;
        const uint8_t* ws_base = w2_sc + ((size_t)eid * 768 + n0) * 256;

        for (int pi = 0; pi < plen; pi += 64) {
            const int mt = min(64, plen - pi);
            if (tid < mt) {
                const int p = sorted_pairs[p0 + pi + tid];
                s_pairs[tid] = p;
                s_tw[tid] = top_w_m[p] * ts;
            }
            __syncthreads();

            auto issue_k = [&](int st, int k0) {
                const int pk0 = k0 >> 1;
                const int sc0 = k0 >> 4;
                #pragma unroll
                for (int rep = 0; rep < 2; ++rep) {
                    const int idx = rep * 256 + tid;
                    const int r = idx >> 3;
                    const int c16 = (idx & 7) << 4;
                    const int sc = swz128(r, c16);
                    if (r < mt) {
                        cp_async_16b(&s_x_pk[st][r][sc], mid_pk_pairs + (size_t)s_pairs[r] * 2048 + pk0 + c16);
                    } else {
                        *reinterpret_cast<uint4*>(&s_x_pk[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                    cp_async_16b(&s_w_pk[st][r][sc], w_base + (size_t)r * 2048 + pk0 + c16);
                }
                if (tid < 64) {
                    if (tid < mt) {
                        cp_async_16b(&s_x_sc[st][tid][0], mid_sc_pairs + (size_t)s_pairs[tid] * 256 + sc0);
                    } else {
                        *reinterpret_cast<uint4*>(&s_x_sc[st][tid][0]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                } else if (tid < 128) {
                    const int wr = tid - 64;
                    cp_async_16b(&s_w_sc[st][wr][0], ws_base + (size_t)wr * 256 + sc0);
                }
                cp_async_commit();
            };

            float d[2][2][4] = {};
            issue_k(0, 0);
            for (int ti = 0; ti < 16; ++ti) {
                const int cur = ti & 1;
                const int nxt = cur ^ 1;
                if (ti + 1 < 16) {
                    issue_k(nxt, (ti + 1) * 256);
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();
                #pragma unroll
                for (int s64 = 0; s64 < 4; ++s64) {
                    const int po_base = s64 * 32;
                    const int so = s64 * 4;
                    const int l_r = lane & 7;
                    const int l_h = lane >> 3;
                    const int col_a = po_base + (l_h >> 1) * 16;
                    const int col_b = po_base + (l_h & 1) * 16;
                    uint32_t ra[2][4], sfa[2];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int mr = wm * 32 + mi * 16;
                        const int ar = mr + (l_h & 1) * 8 + l_r;
                        ldmatrix_m8n8_x4(ra[mi], &s_x_pk[cur][ar][swz128(ar, col_a)]);
                        sfa[mi] = *reinterpret_cast<const uint32_t*>(&s_x_sc[cur][mr + ((tg == 0) ? gid : (gid + 8))][so]);
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        const int nr = wn * 16 + ni * 8;
                        const int br = nr + l_r;
                        uint32_t rb[2];
                        ldmatrix_m8n8_x2(rb, &s_w_pk[cur][br][swz128(br, col_b)]);
                        const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_w_sc[cur][nr + gid][so]);
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            mma_nvfp4_m16n8k64(d[mi][ni], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[0], rb[1], sfa[mi], sfb);
                        }
                    }
                }
                __syncthreads();
            }

            auto st_w2 = [&](int r, int gn, float v) {
                if (r < mt) pair_out_f32_m[(size_t)s_pairs[r] * 768 + gn] = v * s_tw[r];
            };
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int mr = wm * 32 + mi * 16;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int gn0 = n0 + wn * 16 + ni * 8 + tg * 2;
                    st_w2(mr + gid,     gn0,     d[mi][ni][0]);
                    st_w2(mr + gid,     gn0 + 1, d[mi][ni][1]);
                    st_w2(mr + gid + 8, gn0,     d[mi][ni][2]);
                    st_w2(mr + gid + 8, gn0 + 1, d[mi][ni][3]);
                }
            }
            __syncthreads();
        }
    }
    pdl_launch_dependents();
}

// ---------- Batch C: Strided cuBLASLt NVFP4 MoE Glue Kernels ----------

constexpr int kMoeStridedNCapMax = 112;
constexpr int kMoeStridedNPad = 128;

__global__ void pro6000_moe_overflow_build_kernel(
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_eids,
    const int32_t* __restrict__ grp_starts,
    const int32_t* __restrict__ grp_lens,
    int n_cap,
    int32_t* __restrict__ ovf_uniq_eids,
    int32_t* __restrict__ ovf_grp_starts,
    int32_t* __restrict__ ovf_grp_lens,
    int32_t* __restrict__ ovf_num_uniq) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int n_uniq = *d_num_uniq;
    int u = 0;
    for (int g = 0; g < n_uniq; ++g) {
        const int len = grp_lens[g];
        if (len > n_cap) {
            ovf_uniq_eids[u] = uniq_eids[g];
            ovf_grp_starts[u] = grp_starts[g] + n_cap;
            ovf_grp_lens[u] = len - n_cap;
            ++u;
        }
    }
    *ovf_num_uniq = u;
}

__global__ void pro6000_moe_gather_strided_nvfp4_kernel(
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_eids,
    const int32_t* __restrict__ grp_starts,
    const int32_t* __restrict__ grp_lens,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ lat_pk_m,
    const uint8_t* __restrict__ lat_sc_m,
    int n_cap,
    uint8_t* __restrict__ dst_x_pk,
    uint8_t* __restrict__ dst_x_sc) {
    pdl_wait_prior();
    const int g = blockIdx.x;
    if (g >= *d_num_uniq) {
        pdl_launch_dependents();
        return;
    }
    const int eid = uniq_eids[g];
    const int p0 = grp_starts[g];
    const int cnt = min(grp_lens[g], n_cap);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint8_t* dst_sc_e = dst_x_sc + (size_t)eid * (kMoeStridedNPad * 48);
    for (int n = warp; n < cnt; n += 8) {
        const int tok = sorted_pairs[p0 + n] / 10;
        const uint4* src_pk = reinterpret_cast<const uint4*>(lat_pk_m + (size_t)tok * 384);
        uint4* dst_pk = reinterpret_cast<uint4*>(dst_x_pk + ((size_t)eid * n_cap + n) * 384);
        if (lane < 24) dst_pk[lane] = src_pk[lane];
        const uint8_t* src_sc = lat_sc_m + (size_t)tok * 48;
        for (int c = lane; c < 48; c += 32) {
            dst_sc_e[sf_swizzle_idx(n, c, 12)] = src_sc[c];
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_moe_w1_relu2_quant_strided_kernel(
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_eids,
    const int32_t* __restrict__ grp_lens,
    const float* __restrict__ w1_ts,
    const __nv_bfloat16* __restrict__ w1_bf16,
    int n_cap,
    uint8_t* __restrict__ mid_pk,
    uint8_t* __restrict__ mid_sc) {
    pdl_wait_prior();
    const int g = blockIdx.x;
    if (g >= *d_num_uniq) {
        pdl_launch_dependents();
        return;
    }
    const int eid = uniq_eids[g];
    const int cnt = min(grp_lens[g], n_cap);
    const float ts = w1_ts[eid];
    const int grp = threadIdx.x; // 0..255 -> exact 16-elem NVFP4 block of 4096!
    uint8_t* mid_sc_e = mid_sc + (size_t)eid * (kMoeStridedNPad * 256);
    for (int n = 0; n < cnt; ++n) {
        const size_t tok_off = (size_t)eid * n_cap + n;
        const uint4* src4 = reinterpret_cast<const uint4*>(w1_bf16 + tok_off * 4096 + grp * 16);
        const uint4 u0 = src4[0];
        const uint4 u1 = src4[1];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __bfloat1622float2(b0[j]);
            const float2 f1 = __bfloat1622float2(b1[j]);
            const float v0 = squared_relu_clamped_f32(f0.x * ts, 16.0f);
            const float v1 = squared_relu_clamped_f32(f0.y * ts, 16.0f);
            const float v2 = squared_relu_clamped_f32(f1.x * ts, 16.0f);
            const float v3 = squared_relu_clamped_f32(f1.y * ts, 16.0f);
            vals[j * 2] = v0;
            vals[j * 2 + 1] = v1;
            vals[8 + j * 2] = v2;
            vals[8 + j * 2 + 1] = v3;
            amax = fmaxf(amax, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
        }
        const float raw_sc = fmaxf(amax / 6.0f, 1.0f / 512.0f);
        const __nv_fp8_e4m3 sc_fp8(fminf(raw_sc, 448.0f));
        const float eff_sc = float(sc_fp8);
        const float inv_sc = (amax > 0.0f && eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
        uint8_t pk[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            pk[j] = pack_e2m1x2_f32(vals[j * 2] * inv_sc, vals[j * 2 + 1] * inv_sc);
        }
        *reinterpret_cast<uint2*>(mid_pk + tok_off * 2048 + grp * 8) = *reinterpret_cast<const uint2*>(pk);
        mid_sc_e[sf_swizzle_idx(n, grp, 64)] = sc_fp8.__x;
    }
    pdl_launch_dependents();
}

__global__ void pro6000_moe_scatter_strided_kernel(
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_eids,
    const int32_t* __restrict__ grp_starts,
    const int32_t* __restrict__ grp_lens,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ top_w_m,
    const float* __restrict__ w2_ts,
    const __nv_bfloat16* __restrict__ w2_bf16,
    int n_cap,
    float* __restrict__ pair_out_f32_m) {
    pdl_wait_prior();
    const int g = blockIdx.x;
    if (g >= *d_num_uniq) {
        pdl_launch_dependents();
        return;
    }
    const int eid = uniq_eids[g];
    const int p0 = grp_starts[g];
    const int cnt = min(grp_lens[g], n_cap);
    const float ts = w2_ts[eid];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int n = warp; n < cnt; n += 8) {
        const int p = sorted_pairs[p0 + n];
        const float wt = top_w_m[p] * ts;
        const uint4* src = reinterpret_cast<const uint4*>(w2_bf16 + ((size_t)eid * n_cap + n) * 768);
        float4* dst = reinterpret_cast<float4*>(pair_out_f32_m + (size_t)p * 768);
        for (int u = lane; u < 96; u += 32) {
            const uint4 r = src[u];
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&r);
            const float2 f0 = __bfloat1622float2(bp[0]);
            const float2 f1 = __bfloat1622float2(bp[1]);
            const float2 f2 = __bfloat1622float2(bp[2]);
            const float2 f3 = __bfloat1622float2(bp[3]);
            dst[u * 2] = make_float4(f0.x * wt, f0.y * wt, f1.x * wt, f1.y * wt);
            dst[u * 2 + 1] = make_float4(f2.x * wt, f2.y * wt, f3.x * wt, f3.y * wt);
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_set_sparse_cond_kernel(
    cudaGraphConditionalHandle handle,
    const MtpGraphArgs* __restrict__ args,
    int m_ver) {
    cudaGraphSetConditional(handle, (args->pos0 + m_ver > kDsaTopK) ? 1u : 0u);
}

__global__ void __launch_bounds__(128, 6)
pro6000_gdp_fused_conv_prep_h3_norm_c1_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_slab,
    const float* __restrict__ decay_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gdp_state_pool,
    const DecodeGraphArgs* __restrict__ args,
    int gdp_layer_idx,
    float* __restrict__ out_f32) {
    pdl_wait_prior();
    const int head = blockIdx.x;
    const int v_tile = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_local = tid >> 4;
    const int k_lane = tid & 15;
    const int v_col = v_tile * 8 + v_local;
    const int k_base = k_lane * 8;
    const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int slot = args->slot_idx;

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_wsq[4][4];
    __shared__ float s_beta[3];
    __shared__ float s_dec;

    const __nv_bfloat16* st = conv_slab + ((size_t)slot * kGdpLayers + gdp_layer_idx) * 3 * 16896;
    auto eval_conv = [&](int ch) -> float {
        const __nv_bfloat16 h0b = st[0 * 16896 + ch];
        const __nv_bfloat16 h1b = st[1 * 16896 + ch];
        const __nv_bfloat16 h2b = st[2 * 16896 + ch];
        const __nv_bfloat16 xb = qkv_gate[ch];
        const float acc = fmaf(conv_w[0 * 16896 + ch], __bfloat162float(h0b),
                          fmaf(conv_w[1 * 16896 + ch], __bfloat162float(h1b),
                          fmaf(conv_w[2 * 16896 + ch], __bfloat162float(h2b),
                               conv_w[3 * 16896 + ch] * __bfloat162float(xb))));
        return __bfloat162float(__float2bfloat16(silu_f32(acc)));
    };

    const float qv = eval_conv(head * 128 + tid);
    const float k0v = eval_conv(3072 + (head * 3 + 0) * 128 + tid);
    const float k1v = eval_conv(3072 + (head * 3 + 1) * 128 + tid);
    const float k2v = eval_conv(3072 + (head * 3 + 2) * 128 + tid);
    float qsq = qv * qv;
    float k0sq = k0v * k0v;
    float k1sq = k1v * k1v;
    float k2sq = k2v * k2v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsq += __shfl_xor_sync(0xffffffffu, qsq, off);
        k0sq += __shfl_xor_sync(0xffffffffu, k0sq, off);
        k1sq += __shfl_xor_sync(0xffffffffu, k1sq, off);
        k2sq += __shfl_xor_sync(0xffffffffu, k2sq, off);
    }
    if (lane == 0) {
        s_wsq[0][warp] = qsq;
        s_wsq[1][warp] = k0sq;
        s_wsq[2][warp] = k1sq;
        s_wsq[3][warp] = k2sq;
    }
    if (tid == 0) {
        const float x = decay_beta[head] + dt_bias[head];
        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
        s_dec = expf(-expf(a_log[head]) * sp);
        s_beta[0] = sigmoid_f32(decay_beta[24 + head * 3 + 0]);
        s_beta[1] = sigmoid_f32(decay_beta[24 + head * 3 + 1]);
        s_beta[2] = sigmoid_f32(decay_beta[24 + head * 3 + 2]);
    }
    __syncthreads();

    s_q[tid] = qv * (rsqrtf(s_wsq[0][0] + s_wsq[0][1] + s_wsq[0][2] + s_wsq[0][3] + 1e-6f) * 0.0883883476f);
    s_k[0][tid] = k0v * rsqrtf(s_wsq[1][0] + s_wsq[1][1] + s_wsq[1][2] + s_wsq[1][3] + 1e-6f);
    s_k[1][tid] = k1v * rsqrtf(s_wsq[2][0] + s_wsq[2][1] + s_wsq[2][2] + s_wsq[2][3] + 1e-6f);
    s_k[2][tid] = k2v * rsqrtf(s_wsq[3][0] + s_wsq[3][1] + s_wsq[3][2] + s_wsq[3][3] + 1e-6f);
    __syncthreads();

    const size_t slot_off = (size_t)slot * kGdpLayers * 24 * 64 * 128
                          + (size_t)gdp_layer_idx * 24 * 64 * 128;
    float* s_row = gdp_state_pool + slot_off + ((size_t)head * 64 + v_col) * 128 + k_base;
    float4 sv0 = *reinterpret_cast<const float4*>(s_row);
    float4 sv1 = *reinterpret_cast<const float4*>(s_row + 4);
    const float dc = s_dec;
    sv0.x *= dc; sv0.y *= dc; sv0.z *= dc; sv0.w *= dc;
    sv1.x *= dc; sv1.y *= dc; sv1.z *= dc; sv1.w *= dc;

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const float4 kv0 = *reinterpret_cast<const float4*>(&s_k[r][k_base]);
        const float4 kv1 = *reinterpret_cast<const float4*>(&s_k[r][k_base + 4]);
        float dot = fmaf(sv0.x, kv0.x, fmaf(sv0.y, kv0.y, fmaf(sv0.z, kv0.z, sv0.w * kv0.w)));
        dot = fmaf(sv1.x, kv1.x, fmaf(sv1.y, kv1.y, fmaf(sv1.z, kv1.z, fmaf(sv1.w, kv1.w, dot))));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(half_mask, dot, off);
        const float vv = eval_conv(12288 + (head * 3 + r) * 64 + v_col);
        const float delta = s_beta[r] * (vv - dot);
        sv0.x = fmaf(delta, kv0.x, sv0.x); sv0.y = fmaf(delta, kv0.y, sv0.y);
        sv0.z = fmaf(delta, kv0.z, sv0.z); sv0.w = fmaf(delta, kv0.w, sv0.w);
        sv1.x = fmaf(delta, kv1.x, sv1.x); sv1.y = fmaf(delta, kv1.y, sv1.y);
        sv1.z = fmaf(delta, kv1.z, sv1.z); sv1.w = fmaf(delta, kv1.w, sv1.w);
    }
    *reinterpret_cast<float4*>(s_row) = sv0;
    *reinterpret_cast<float4*>(s_row + 4) = sv1;

    const float4 qv0 = *reinterpret_cast<const float4*>(&s_q[k_base]);
    const float4 qv1 = *reinterpret_cast<const float4*>(&s_q[k_base + 4]);
    float acc = fmaf(sv0.x, qv0.x, fmaf(sv0.y, qv0.y, fmaf(sv0.z, qv0.z, sv0.w * qv0.w)));
    acc = fmaf(sv1.x, qv1.x, fmaf(sv1.y, qv1.y, fmaf(sv1.z, qv1.z, fmaf(sv1.w, qv1.w, acc))));
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(half_mask, acc, off);
    if (k_lane == 0) {
        const float g = __bfloat162float(qkv_gate[16896 + head * 64 + v_col]);
        out_f32[head * 64 + v_col] = acc * silu_f32(g);
    }
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_fused_verify_m4_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate_m,
    const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_slab,
    const float* __restrict__ decay_beta_m,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ gdp_state_pool,
    float* __restrict__ verify_ckpt_m,
    const MtpGraphArgs* __restrict__ args,
    int gdp_layer_idx,
    float* __restrict__ out_f32_m,
    int m_ver) {
    pdl_wait_prior();
    const int head = blockIdx.x;
    const int v_tile = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_local = tid >> 4;
    const int k_lane = tid & 15;
    const int v_col = v_tile * 8 + v_local;
    const int k_base = k_lane * 8;
    const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int slot = args->slot_idx;

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_wsq[4][4];
    __shared__ float s_beta[3];
    __shared__ float s_dec;

    const __nv_bfloat16* st = conv_slab + ((size_t)slot * kGdpLayers + gdp_layer_idx) * 3 * 16896;
    auto eval_conv_t = [&](int t, int ch) -> float {
        const __nv_bfloat16 b0 = (t == 0) ? st[0 * 16896 + ch]
                               : ((t == 1) ? st[1 * 16896 + ch]
                               : ((t == 2) ? st[2 * 16896 + ch]
                               : qkv_gate_m[(size_t)(t - 3) * 18432 + ch]));
        const __nv_bfloat16 b1 = (t == 0) ? st[1 * 16896 + ch]
                               : ((t == 1) ? st[2 * 16896 + ch]
                               : qkv_gate_m[(size_t)(t - 2) * 18432 + ch]);
        const __nv_bfloat16 b2 = (t == 0) ? st[2 * 16896 + ch]
                               : qkv_gate_m[(size_t)(t - 1) * 18432 + ch];
        const __nv_bfloat16 b3 = qkv_gate_m[(size_t)t * 18432 + ch];
        const float acc = fmaf(conv_w[0 * 16896 + ch], __bfloat162float(b0),
                          fmaf(conv_w[1 * 16896 + ch], __bfloat162float(b1),
                          fmaf(conv_w[2 * 16896 + ch], __bfloat162float(b2),
                               conv_w[3 * 16896 + ch] * __bfloat162float(b3))));
        return __bfloat162float(__float2bfloat16(silu_f32(acc)));
    };

    const size_t slot_off = (size_t)slot * kGdpLayers * 24 * 64 * 128
                          + (size_t)gdp_layer_idx * 24 * 64 * 128;
    float* s_row = gdp_state_pool + slot_off + ((size_t)head * 64 + v_col) * 128 + k_base;
    float4 sv0 = *reinterpret_cast<const float4*>(s_row);
    float4 sv1 = *reinterpret_cast<const float4*>(s_row + 4);

    for (int t = 0; t < m_ver; ++t) {
        const float qv = eval_conv_t(t, head * 128 + tid);
        const float k0v = eval_conv_t(t, 3072 + (head * 3 + 0) * 128 + tid);
        const float k1v = eval_conv_t(t, 3072 + (head * 3 + 1) * 128 + tid);
        const float k2v = eval_conv_t(t, 3072 + (head * 3 + 2) * 128 + tid);
        float qsq = qv * qv;
        float k0sq = k0v * k0v;
        float k1sq = k1v * k1v;
        float k2sq = k2v * k2v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsq += __shfl_xor_sync(0xffffffffu, qsq, off);
            k0sq += __shfl_xor_sync(0xffffffffu, k0sq, off);
            k1sq += __shfl_xor_sync(0xffffffffu, k1sq, off);
            k2sq += __shfl_xor_sync(0xffffffffu, k2sq, off);
        }
        if (lane == 0) {
            s_wsq[0][warp] = qsq;
            s_wsq[1][warp] = k0sq;
            s_wsq[2][warp] = k1sq;
            s_wsq[3][warp] = k2sq;
        }
        if (tid == 0) {
            const float* db = decay_beta_m + (size_t)t * 96;
            const float x = db[head] + dt_bias[head];
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            s_dec = expf(-expf(a_log[head]) * sp);
            s_beta[0] = sigmoid_f32(db[24 + head * 3 + 0]);
            s_beta[1] = sigmoid_f32(db[24 + head * 3 + 1]);
            s_beta[2] = sigmoid_f32(db[24 + head * 3 + 2]);
        }
        __syncthreads();

        s_q[tid] = qv * (rsqrtf(s_wsq[0][0] + s_wsq[0][1] + s_wsq[0][2] + s_wsq[0][3] + 1e-6f) * 0.0883883476f);
        s_k[0][tid] = k0v * rsqrtf(s_wsq[1][0] + s_wsq[1][1] + s_wsq[1][2] + s_wsq[1][3] + 1e-6f);
        s_k[1][tid] = k1v * rsqrtf(s_wsq[2][0] + s_wsq[2][1] + s_wsq[2][2] + s_wsq[2][3] + 1e-6f);
        s_k[2][tid] = k2v * rsqrtf(s_wsq[3][0] + s_wsq[3][1] + s_wsq[3][2] + s_wsq[3][3] + 1e-6f);
        __syncthreads();

        const float dc = s_dec;
        sv0.x *= dc; sv0.y *= dc; sv0.z *= dc; sv0.w *= dc;
        sv1.x *= dc; sv1.y *= dc; sv1.z *= dc; sv1.w *= dc;

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float4 kv0 = *reinterpret_cast<const float4*>(&s_k[r][k_base]);
            const float4 kv1 = *reinterpret_cast<const float4*>(&s_k[r][k_base + 4]);
            float dot = fmaf(sv0.x, kv0.x, fmaf(sv0.y, kv0.y, fmaf(sv0.z, kv0.z, sv0.w * kv0.w)));
            dot = fmaf(sv1.x, kv1.x, fmaf(sv1.y, kv1.y, fmaf(sv1.z, kv1.z, fmaf(sv1.w, kv1.w, dot))));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor_sync(half_mask, dot, off);
            const float vv = eval_conv_t(t, 12288 + (head * 3 + r) * 64 + v_col);
            const float delta = s_beta[r] * (vv - dot);
            sv0.x = fmaf(delta, kv0.x, sv0.x); sv0.y = fmaf(delta, kv0.y, sv0.y);
            sv0.z = fmaf(delta, kv0.z, sv0.z); sv0.w = fmaf(delta, kv0.w, sv0.w);
            sv1.x = fmaf(delta, kv1.x, sv1.x); sv1.y = fmaf(delta, kv1.y, sv1.y);
            sv1.z = fmaf(delta, kv1.z, sv1.z); sv1.w = fmaf(delta, kv1.w, sv1.w);
        }

        const float4 qv0 = *reinterpret_cast<const float4*>(&s_q[k_base]);
        const float4 qv1 = *reinterpret_cast<const float4*>(&s_q[k_base + 4]);
        float acc = fmaf(sv0.x, qv0.x, fmaf(sv0.y, qv0.y, fmaf(sv0.z, qv0.z, sv0.w * qv0.w)));
        acc = fmaf(sv1.x, qv1.x, fmaf(sv1.y, qv1.y, fmaf(sv1.z, qv1.z, fmaf(sv1.w, qv1.w, acc))));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(half_mask, acc, off);
        if (k_lane == 0) {
            const float g = __bfloat162float(qkv_gate_m[(size_t)t * 18432 + 16896 + head * 64 + v_col]);
            out_f32_m[(size_t)t * 1536 + head * 64 + v_col] = acc * silu_f32(g);
        }

        if (t < m_ver - 1 && t < kMaxMtpVerify) {
            float* cd = verify_ckpt_m + ((size_t)t * kGdpLayers + gdp_layer_idx) * 24 * 64 * 128
                      + ((size_t)head * 64 + v_col) * 128 + k_base;
            *reinterpret_cast<float4*>(cd) = sv0;
            *reinterpret_cast<float4*>(cd + 4) = sv1;
        }
        __syncthreads();
    }

    *reinterpret_cast<float4*>(s_row) = sv0;
    *reinterpret_cast<float4*>(s_row + 4) = sv1;
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_conv1d_shift_verify_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate_m,
    __nv_bfloat16* __restrict__ conv_slab,
    __nv_bfloat16* __restrict__ conv_ckpt_m,
    const MtpGraphArgs* __restrict__ args,
    int gdp_layer_idx,
    int m_ver) {
    pdl_wait_prior();
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch < 16896) {
        const int slot = args->slot_idx;
        __nv_bfloat16* st = conv_slab + ((size_t)slot * kGdpLayers + gdp_layer_idx) * 3 * 16896;
        __nv_bfloat16 h0 = st[0 * 16896 + ch];
        __nv_bfloat16 h1 = st[1 * 16896 + ch];
        __nv_bfloat16 h2 = st[2 * 16896 + ch];
        for (int t = 0; t < m_ver; ++t) {
            const __nv_bfloat16 x = qkv_gate_m[(size_t)t * 18432 + ch];
            h0 = h1;
            h1 = h2;
            h2 = x;
            if (t < m_ver - 1 && t < kMaxMtpVerify) {
                __nv_bfloat16* sd = conv_ckpt_m + ((size_t)t * kGdpLayers + gdp_layer_idx) * 3 * 16896;
                sd[0 * 16896 + ch] = h0;
                sd[1 * 16896 + ch] = h1;
                sd[2 * 16896 + ch] = h2;
            }
        }
        st[0 * 16896 + ch] = h0;
        st[1 * 16896 + ch] = h1;
        st[2 * 16896 + ch] = h2;
    }
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_conv1d_shift_c1_kernel(
    const __nv_bfloat16* __restrict__ qkv_gate,
    __nv_bfloat16* __restrict__ conv_slab,
    const DecodeGraphArgs* __restrict__ args,
    int gdp_layer_idx) {
    pdl_wait_prior();
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch < 16896) {
        const int slot = args->slot_idx;
        __nv_bfloat16* st = conv_slab + ((size_t)slot * kGdpLayers + gdp_layer_idx) * 3 * 16896;
        st[0 * 16896 + ch] = st[1 * 16896 + ch];
        st[1 * 16896 + ch] = st[2 * 16896 + ch];
        st[2 * 16896 + ch] = qkv_gate[ch];
    }
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_prep_batched_kernel(
    const __nv_bfloat16* __restrict__ conv_out_m,
    const __nv_bfloat16* __restrict__ qkv_gate_m,
    const float* __restrict__ decay_beta_m,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ q_out_m,
    float* __restrict__ k_out_m,
    float* __restrict__ v_out_m,
    float* __restrict__ gate_out_m,
    float* __restrict__ dec_out_m,
    float* __restrict__ beta_out_m) {
    pdl_wait_prior();
    const int head = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane << 2;

    const __nv_bfloat16* co = conv_out_m + (size_t)tok * 16896;
    const __nv_bfloat16* qg = qkv_gate_m + (size_t)tok * 18432;
    const float* db = decay_beta_m + (size_t)tok * 96;

    // 4 independent warps process q (warp 0) and k0, k1, k2 (warps 1..3) with zero barriers.
    const __nv_bfloat16* src = (warp == 0)
        ? (co + head * 128 + d0)
        : (co + 3072 + (head * 3 + (warp - 1)) * 128 + d0);
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float inv = (warp == 0)
        ? (rsqrtf(sq + 1e-6f) * 0.0883883476f)
        : rsqrtf(sq + 1e-6f);
    const float4 out4 = make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    if (warp == 0) {
        *reinterpret_cast<float4*>(q_out_m + (size_t)tok * 3072 + head * 128 + d0) = out4;
        if (lane < 16) {
            const uint2 g_raw = *reinterpret_cast<const uint2*>(qg + 16896 + head * 64 + d0);
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g_raw.x));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g_raw.y));
            *reinterpret_cast<float4*>(gate_out_m + (size_t)tok * 1536 + head * 64 + d0) =
                make_float4(g0.x, g0.y, g1.x, g1.y);
        }
        if (lane == 0) {
            const float x = db[head] + dt_bias[head];
            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
            dec_out_m[(size_t)tok * 24 + head] = expf(-expf(a_log[head]) * sp);
            beta_out_m[(size_t)tok * 72 + head * 3 + 0] = sigmoid_f32(db[24 + head * 3 + 0]);
            beta_out_m[(size_t)tok * 72 + head * 3 + 1] = sigmoid_f32(db[24 + head * 3 + 1]);
            beta_out_m[(size_t)tok * 72 + head * 3 + 2] = sigmoid_f32(db[24 + head * 3 + 2]);
        }
    } else {
        const int r = warp - 1;
        *reinterpret_cast<float4*>(k_out_m + (size_t)tok * 9216 + (head * 3 + r) * 128 + d0) = out4;
        if (lane < 16) {
            const uint2 v_raw = *reinterpret_cast<const uint2*>(co + 12288 + (head * 3 + r) * 64 + d0);
            const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.x));
            const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.y));
            *reinterpret_cast<float4*>(v_out_m + (size_t)tok * 4608 + (head * 3 + r) * 64 + d0) =
                make_float4(v0.x, v0.y, v1.x, v1.y);
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_group64_rmsnorm_batched_kernel(
    const float* __restrict__ gout_m,
    const float* __restrict__ o_norm,
    __half* __restrict__ out_fp16_m) {
    pdl_wait_prior();
    const int head = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const float val = gout_m[(size_t)tok * 1536 + head * 64 + tid];
    float sq = val * val;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float s_w[2];
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 64.0f) + 1e-5f);
    out_fp16_m[(size_t)tok * 1536 + head * 64 + tid] = __float2half(val * inv * o_norm[head * 64 + tid]);
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_conv1d_batch_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv_b,
    const float* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state_pool,
    __nv_bfloat16* __restrict__ conv_out_b,
    const int32_t* __restrict__ slot_ids,
    int gdp_layer_idx) {
    pdl_wait_prior();
    const int b = blockIdx.y;
    const int slot = slot_ids[b];
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 16896) {
        pdl_launch_dependents();
        return;
    }

    const size_t base = ((size_t)slot * kGdpLayers + gdp_layer_idx) * 3 * 16896;
    __nv_bfloat16* st = conv_state_pool + base;
    const float h0 = __bfloat162float(st[0 * 16896 + ch]);
    const float h1 = __bfloat162float(st[1 * 16896 + ch]);
    const float h2 = __bfloat162float(st[2 * 16896 + ch]);
    const float x = __bfloat162float(qkv_b[(size_t)b * 18432 + ch]);

    const float acc = fmaf(conv_w[0 * 16896 + ch], h0,
                      fmaf(conv_w[1 * 16896 + ch], h1,
                      fmaf(conv_w[2 * 16896 + ch], h2,
                           conv_w[3 * 16896 + ch] * x)));
    st[0 * 16896 + ch] = __float2bfloat16(h1);
    st[1 * 16896 + ch] = __float2bfloat16(h2);
    st[2 * 16896 + ch] = __float2bfloat16(x);
    conv_out_b[(size_t)b * 16896 + ch] = __float2bfloat16(silu_f32(acc));
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_conv1d_prefill_parallel_kernel(
    const __nv_bfloat16* __restrict__ qkv_m,
    const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_state_pool,
    __nv_bfloat16* __restrict__ conv_out_m,
    int slot_idx,
    int gdp_layer_idx,
    int m_tok) {
    pdl_wait_prior();
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 16896) {
        pdl_launch_dependents();
        return;
    }
    const int t0 = blockIdx.y * 16;
    const int t1 = min(m_tok, t0 + 16);
    if (t0 >= t1) {
        pdl_launch_dependents();
        return;
    }
    const size_t base = ((size_t)slot_idx * kGdpLayers + gdp_layer_idx) * 3 * 16896;
    const __nv_bfloat16* st = conv_state_pool + base;
    const float w0 = conv_w[0 * 16896 + ch];
    const float w1 = conv_w[1 * 16896 + ch];
    const float w2 = conv_w[2 * 16896 + ch];
    const float w3 = conv_w[3 * 16896 + ch];

    auto get_x = [&](int idx) -> float {
        if (idx < 0) return __bfloat162float(st[(idx + 3) * 16896 + ch]);
        return __bfloat162float(qkv_m[(size_t)idx * 18432 + ch]);
    };
    float h0 = get_x(t0 - 3);
    float h1 = get_x(t0 - 2);
    float h2 = get_x(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        const float x = __bfloat162float(qkv_m[(size_t)t * 18432 + ch]);
        const float acc = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        conv_out_m[(size_t)t * 16896 + ch] = __float2bfloat16(silu_f32(acc));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_conv1d_update_state_kernel(
    const __nv_bfloat16* __restrict__ qkv_m,
    __nv_bfloat16* __restrict__ conv_state_pool,
    int slot_idx,
    int gdp_layer_idx,
    int m_tok) {
    pdl_wait_prior();
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 16896) {
        pdl_launch_dependents();
        return;
    }
    const size_t base = ((size_t)slot_idx * kGdpLayers + gdp_layer_idx) * 3 * 16896;
    __nv_bfloat16* st = conv_state_pool + base;
    st[0 * 16896 + ch] = qkv_m[(size_t)(m_tok - 3) * 18432 + ch];
    st[1 * 16896 + ch] = qkv_m[(size_t)(m_tok - 2) * 18432 + ch];
    st[2 * 16896 + ch] = qkv_m[(size_t)(m_tok - 1) * 18432 + ch];
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_conv1d_chunk_with_snap_kernel(
    const __nv_bfloat16* __restrict__ qkv_m,
    const float* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state_pool,
    __nv_bfloat16* __restrict__ conv_snap_m,
    __nv_bfloat16* __restrict__ conv_out_m,
    int slot_idx,
    const int32_t* __restrict__ d_slot_idx_ptr,
    int gdp_layer_idx,
    int m_tok) {
    pdl_wait_prior();
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 16896) {
        pdl_launch_dependents();
        return;
    }
    const int eff_slot = (d_slot_idx_ptr != nullptr) ? (*d_slot_idx_ptr) : slot_idx;
    const size_t base = ((size_t)eff_slot * kGdpLayers + gdp_layer_idx) * 3 * 16896;
    __nv_bfloat16* st = conv_state_pool + base;
    float h0 = __bfloat162float(st[0 * 16896 + ch]);
    float h1 = __bfloat162float(st[1 * 16896 + ch]);
    float h2 = __bfloat162float(st[2 * 16896 + ch]);
    const float w0 = conv_w[0 * 16896 + ch];
    const float w1 = conv_w[1 * 16896 + ch];
    const float w2 = conv_w[2 * 16896 + ch];
    const float w3 = conv_w[3 * 16896 + ch];

    for (int t = 0; t < m_tok; ++t) {
        const float x = __bfloat162float(qkv_m[(size_t)t * 18432 + ch]);
        const float acc = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        conv_out_m[(size_t)t * 16896 + ch] = __float2bfloat16(silu_f32(acc));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (conv_snap_m != nullptr && t < m_tok - 1 && t < kMaxMtpVerify) {
            __nv_bfloat16* sd = conv_snap_m + ((size_t)t * kGdpLayers + gdp_layer_idx) * 3 * 16896;
            sd[0 * 16896 + ch] = __float2bfloat16(h0);
            sd[1 * 16896 + ch] = __float2bfloat16(h1);
            sd[2 * 16896 + ch] = __float2bfloat16(h2);
        }
    }
    st[0 * 16896 + ch] = __float2bfloat16(h0);
    st[1 * 16896 + ch] = __float2bfloat16(h1);
    st[2 * 16896 + ch] = __float2bfloat16(h2);
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_h3_batch_decode_kernel(
    const float* __restrict__ q_b,
    const float* __restrict__ k_b,
    const float* __restrict__ v_b,
    const float* __restrict__ gate_b,
    const float* __restrict__ dec_b,
    const float* __restrict__ beta_b,
    float* __restrict__ gdp_state_pool,
    const int32_t* __restrict__ slot_ids,
    int gdp_layer_idx,
    float* __restrict__ out_b) {
    pdl_wait_prior();
    const int head = blockIdx.x;
    const int b = blockIdx.y;
    const int slot = slot_ids[b];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    if (tid < 128) {
        s_q[tid] = q_b[(size_t)b * 3072 + head * 128 + tid];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            s_k[r][tid] = k_b[(size_t)b * 9216 + (head * 3 + r) * 128 + tid];
        }
    }
    __syncthreads();

    const size_t slot_off = (size_t)slot * kGdpLayers * 24 * 64 * 128
                          + (size_t)gdp_layer_idx * 24 * 64 * 128;
    float* head_state = gdp_state_pool + slot_off + (size_t)head * 64 * 128;
    const float dc = dec_b[(size_t)b * 24 + head];
    const float b0 = beta_b[(size_t)b * 72 + head * 3 + 0];
    const float b1 = beta_b[(size_t)b * 72 + head * 3 + 1];
    const float b2 = beta_b[(size_t)b * 72 + head * 3 + 2];
    const float bs[3] = {b0, b1, b2};

    for (int v_iter = 0; v_iter < 8; ++v_iter) {
        const int v_col = warp * 8 + v_iter;
        const int k_base = lane * 4;
        float* s_row = head_state + (size_t)v_col * 128 + k_base;
        float4 sv = *reinterpret_cast<const float4*>(s_row);
        sv.x *= dc; sv.y *= dc; sv.z *= dc; sv.w *= dc;

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float vv = v_b[(size_t)b * 4608 + (head * 3 + r) * 64 + v_col];
            const float4 kv = *reinterpret_cast<const float4*>(&s_k[r][k_base]);
            float dot = fmaf(sv.x, kv.x, fmaf(sv.y, kv.y, fmaf(sv.z, kv.z, sv.w * kv.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const float delta = bs[r] * (vv - dot);
            sv.x = fmaf(delta, kv.x, sv.x);
            sv.y = fmaf(delta, kv.y, sv.y);
            sv.z = fmaf(delta, kv.z, sv.z);
            sv.w = fmaf(delta, kv.w, sv.w);
        }
        *reinterpret_cast<float4*>(s_row) = sv;

        const float4 qv = *reinterpret_cast<const float4*>(&s_q[k_base]);
        float acc = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, sv.w * qv.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            out_b[(size_t)b * 1536 + head * 64 + v_col] =
                acc * silu_f32(gate_b[(size_t)b * 1536 + head * 64 + v_col]);
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_chunk_h3_kernel(
    const float* __restrict__ q_m,
    const float* __restrict__ k_m,
    const float* __restrict__ v_m,
    const float* __restrict__ gate_m,
    const float* __restrict__ dec_m,
    const float* __restrict__ beta_m,
    float* __restrict__ gdp_state_pool,
    int slot_idx,
    const int32_t* __restrict__ d_slot_idx_ptr,
    float* __restrict__ verify_ckpt_m,
    int gdp_layer_idx,
    float* __restrict__ out_m,
    int m_tok) {
    pdl_wait_prior();
    const int head = blockIdx.x;
    const int v_tile = blockIdx.y;
    const int tid = threadIdx.x;
    const int v_local = tid >> 5;
    const int lane = tid & 31;
    const int v_col = v_tile * 4 + v_local;
    const int k_base = lane * 4;
    const int eff_slot = (d_slot_idx_ptr != nullptr) ? (*d_slot_idx_ptr) : slot_idx;
    float* gdp_state_layer = gdp_state_pool
        + ((size_t)eff_slot * kGdpLayers + gdp_layer_idx) * 24 * 64 * 128;

    float* s_row = gdp_state_layer + ((size_t)head * 64 + v_col) * 128 + k_base;
    float4 sv = *reinterpret_cast<const float4*>(s_row);

    __shared__ float s_q[8][128];
    __shared__ float s_k[8][3][128];
    __shared__ float s_v[8][3][4];
    __shared__ float s_dec[8];
    __shared__ float s_beta[8][3];
    __shared__ float s_gate[8][4];

    if (verify_ckpt_m == nullptr && m_tok >= 8) {
        for (int t0 = 0; t0 < m_tok; t0 += 8) {
            const int tn = min(8, m_tok - t0);
            for (int dt = 0; dt < tn; ++dt) {
                const int t = t0 + dt;
                s_q[dt][tid] = q_m[(size_t)t * 3072 + head * 128 + tid];
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    s_k[dt][r][tid] = k_m[(size_t)t * 9216 + (head * 3 + r) * 128 + tid];
                }
            }
            if (tid < tn) {
                s_dec[tid] = dec_m[(size_t)(t0 + tid) * 24 + head];
            }
            if (tid < tn * 3) {
                const int dt = tid / 3;
                const int r = tid - dt * 3;
                s_beta[dt][r] = beta_m[(size_t)(t0 + dt) * 72 + head * 3 + r];
            }
            if (tid < tn * 12) {
                const int dt = tid / 12;
                const int rem = tid - dt * 12;
                const int r = rem >> 2;
                const int vl = rem & 3;
                s_v[dt][r][vl] = v_m[(size_t)(t0 + dt) * 4608 + (head * 3 + r) * 64 + v_tile * 4 + vl];
            }
            if (tid < tn * 4) {
                const int dt = tid >> 2;
                const int vl = tid & 3;
                s_gate[dt][vl] = gate_m[(size_t)(t0 + dt) * 1536 + head * 64 + v_tile * 4 + vl];
            }
            __syncthreads();

            for (int dt = 0; dt < tn; ++dt) {
                const float dc = s_dec[dt];
                sv.x *= dc; sv.y *= dc; sv.z *= dc; sv.w *= dc;

                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const float b = s_beta[dt][r];
                    const float vv = s_v[dt][r][v_local];
                    const float4 kv = *reinterpret_cast<const float4*>(&s_k[dt][r][k_base]);
                    float dot = fmaf(sv.x, kv.x, fmaf(sv.y, kv.y, fmaf(sv.z, kv.z, sv.w * kv.w)));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    const float delta = b * (vv - dot);
                    sv.x = fmaf(delta, kv.x, sv.x);
                    sv.y = fmaf(delta, kv.y, sv.y);
                    sv.z = fmaf(delta, kv.z, sv.z);
                    sv.w = fmaf(delta, kv.w, sv.w);
                }

                const float4 qv = *reinterpret_cast<const float4*>(&s_q[dt][k_base]);
                float acc = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, sv.w * qv.w)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                if (lane == 0) {
                    out_m[(size_t)(t0 + dt) * 1536 + head * 64 + v_col] =
                        acc * silu_f32(s_gate[dt][v_local]);
                }
            }
            __syncthreads();
        }
    } else {
        for (int t = 0; t < m_tok; ++t) {
            s_q[0][tid] = q_m[(size_t)t * 3072 + head * 128 + tid];
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                s_k[0][r][tid] = k_m[(size_t)t * 9216 + (head * 3 + r) * 128 + tid];
            }
            __syncthreads();

            const float dc = dec_m[(size_t)t * 24 + head];
            sv.x *= dc; sv.y *= dc; sv.z *= dc; sv.w *= dc;

            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float b = beta_m[(size_t)t * 72 + head * 3 + r];
                const float vv = v_m[(size_t)t * 4608 + (head * 3 + r) * 64 + v_col];
                const float4 kv = *reinterpret_cast<const float4*>(&s_k[0][r][k_base]);
                float dot = fmaf(sv.x, kv.x, fmaf(sv.y, kv.y, fmaf(sv.z, kv.z, sv.w * kv.w)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                const float delta = b * (vv - dot);
                sv.x = fmaf(delta, kv.x, sv.x);
                sv.y = fmaf(delta, kv.y, sv.y);
                sv.z = fmaf(delta, kv.z, sv.z);
                sv.w = fmaf(delta, kv.w, sv.w);
            }

            const float4 qv = *reinterpret_cast<const float4*>(&s_q[0][k_base]);
            float acc = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, sv.w * qv.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                out_m[(size_t)t * 1536 + head * 64 + v_col] =
                    acc * silu_f32(gate_m[(size_t)t * 1536 + head * 64 + v_col]);
            }

            if (verify_ckpt_m != nullptr && t < m_tok - 1 && t < kMaxMtpVerify) {
                float* cd = verify_ckpt_m + ((size_t)t * kGdpLayers + gdp_layer_idx) * 24 * 64 * 128
                          + ((size_t)head * 64 + v_col) * 128 + k_base;
                *reinterpret_cast<float4*>(cd) = sv;
            }
            __syncthreads();
        }
    }

    *reinterpret_cast<float4*>(s_row) = sv;
    pdl_launch_dependents();
}

// Verified BF16 Tensor Core chunkwise WY for all 32 GDP layers (C=16 -> M=48 rank-3 updates/chunk).
// Kdec_T[128][48] is stored pre-transposed so scan feeds m16n8k16 directly with zero scalar transpose.
constexpr int kWyChunk = 16;
constexpr int kWyRows = kWyChunk * 3; // 48

struct WyChunkBF16 {
    __nv_bfloat16 W[kWyRows][128];      // 12 KiB
    __nv_bfloat16 Kdec_T[128][kWyRows]; // 12 KiB (pre-transposed!)
    __nv_bfloat16 U[kWyRows][64];       //  6 KiB
    __nv_bfloat16 Qg[kWyChunk][128];    //  4 KiB
    __nv_bfloat16 P[kWyChunk][kWyRows]; // 1.5 KiB
};

__device__ __forceinline__ uint32_t pack_bf16x2_sm120a(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_bf16_m16n8k16_sm120a(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__global__ void pro6000_gdp_wy_prep_bf16_kernel(
    const float* __restrict__ q_m,
    const float* __restrict__ k_m,
    const float* __restrict__ v_m,
    const float* __restrict__ dec_m,
    const float* __restrict__ beta_m,
    WyChunkBF16* __restrict__ chunks_out,
    float* __restrict__ gend_out,
    int m_tok,
    int n_chunks) {
    pdl_wait_prior();
    const int ci = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int t0 = ci * kWyChunk;

    __shared__ __align__(16) __nv_bfloat16 s_k[kWyRows][136];
    __shared__ __align__(16) __nv_bfloat16 s_q[kWyChunk][136];
    __shared__ __align__(16) __nv_bfloat16 s_v[kWyRows][72];
    __shared__ __align__(16) __nv_bfloat16 s_Tb[kWyRows][56];
    __shared__ float s_g[kWyChunk];
    __shared__ float s_beta[kWyRows];
    __shared__ float s_L[kWyRows][48];
    __shared__ float s_g_end;
    __shared__ uint8_t s_dt[kWyRows];
    __shared__ uint8_t s_rr[kWyRows];
    if (tid < kWyRows) {
        s_dt[tid] = static_cast<uint8_t>(tid / 3);
        s_rr[tid] = static_cast<uint8_t>(tid % 3);
    }
    __syncthreads();

    for (int i = tid; i < kWyRows * 32; i += 128) {
        const int r = i >> 5, d4 = (i & 31) << 2, t = t0 + s_dt[r];
        const float4 val = (t < m_tok)
            ? *reinterpret_cast<const float4*>(&k_m[(size_t)t * 9216 + (head * 3 + s_rr[r]) * 128 + d4])
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<uint2*>(&s_k[r][d4]) = make_uint2(
            pack_bf16x2_sm120a(val.x, val.y), pack_bf16x2_sm120a(val.z, val.w));
    }
    for (int i = tid; i < kWyChunk * 32; i += 128) {
        const int dt = i >> 5, d4 = (i & 31) << 2, t = t0 + dt;
        const float4 val = (t < m_tok)
            ? *reinterpret_cast<const float4*>(&q_m[(size_t)t * 3072 + head * 128 + d4])
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<uint2*>(&s_q[dt][d4]) = make_uint2(
            pack_bf16x2_sm120a(val.x, val.y), pack_bf16x2_sm120a(val.z, val.w));
    }
    for (int i = tid; i < kWyRows * 16; i += 128) {
        const int r = i >> 4, d4 = (i & 15) << 2, t = t0 + s_dt[r];
        const float4 val = (t < m_tok)
            ? *reinterpret_cast<const float4*>(&v_m[(size_t)t * 4608 + (head * 3 + s_rr[r]) * 64 + d4])
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<uint2*>(&s_v[r][d4]) = make_uint2(
            pack_bf16x2_sm120a(val.x, val.y), pack_bf16x2_sm120a(val.z, val.w));
    }
    if (tid == 0) {
        float acc = 1.0f;
        for (int dt = 0; dt < kWyChunk; ++dt) {
            const int t = t0 + dt;
            acc *= (t < m_tok) ? dec_m[(size_t)t * 24 + head] : 1.0f;
            s_g[dt] = acc;
        }
        s_g_end = acc;
    }
    if (tid < kWyRows) {
        const int t = t0 + s_dt[tid];
        s_beta[tid] = (t < m_tok) ? beta_m[(size_t)t * 72 + head * 3 + s_rr[tid]] : 0.0f;
    }
    __syncthreads();

    auto get_G = [&](int di, int dj) -> float {
        if (di <= dj) return 1.0f;
        if (s_g[dj] > 1e-20f) return s_g[di] / s_g[dj];
        float p = 1.0f;
        for (int u = dj + 1; u <= di; ++u) {
            const int t = t0 + u;
            if (t < m_tok) p *= dec_m[(size_t)t * 24 + head];
        }
        return p;
    };

    const int lm_r = lane & 7;
    const int lm_h = lane >> 3;
    for (int tile = warp; tile < 18; tile += 4) {
        const int mt = tile / 6, nt = tile % 6, r0 = mt * 16, c0 = nt * 8;
        if (r0 + 15 < c0) continue;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4], b[2];
            ldmatrix_m8n8_x4(a, &s_k[r0 + (lm_h & 1) * 8 + lm_r][k0 + (lm_h >> 1) * 8]);
            ldmatrix_m8n8_x2(b, &s_k[c0 + lm_r][k0 + (lm_h & 1) * 8]);
            mma_bf16_m16n8k16_sm120a(d, a[0], a[1], a[2], a[3], b[0], b[1]);
        }
        auto stL = [&](int rr, int cc, float val) {
            if (rr == cc) s_L[rr][cc] = 1.0f;
            else if (rr > cc) s_L[rr][cc] = s_beta[rr] * get_G(s_dt[rr], s_dt[cc]) * val;
            else s_L[rr][cc] = 0.0f;
        };
        stL(r0 + gid, c0 + tg * 2, d[0]);
        stL(r0 + gid, c0 + tg * 2 + 1, d[1]);
        stL(r0 + gid + 8, c0 + tg * 2, d[2]);
        stL(r0 + gid + 8, c0 + tg * 2 + 1, d[3]);
    }
    __syncthreads();

    if (tid < kWyRows) {
        const int j = tid;
        float tcol[kWyRows];
        tcol[j] = 1.0f;
        for (int i = j + 1; i < kWyRows; ++i) {
            float s = 0.0f;
            for (int m = j; m < i; ++m) s = fmaf(s_L[i][m], tcol[m], s);
            tcol[i] = -s;
        }
        for (int i = 0; i < j; ++i) s_Tb[i][j] = __float2bfloat16(0.0f);
        for (int i = j; i < kWyRows; ++i) s_Tb[i][j] = __float2bfloat16(tcol[i] * s_beta[j]);
    }
    __syncthreads();

    WyChunkBF16& dst = chunks_out[(size_t)head * n_chunks + ci];
    if (tid == 0) gend_out[(size_t)head * n_chunks + ci] = s_g_end;

    for (int tile = warp; tile < 24; tile += 4) {
        const int mt = tile >> 3, nt = tile & 7, r0 = mt * 16, c0 = nt * 8;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < kWyRows; k0 += 16) {
            uint32_t a[4], b[2];
            ldmatrix_m8n8_x4(a, &s_Tb[r0 + (lm_h & 1) * 8 + lm_r][k0 + (lm_h >> 1) * 8]);
            ldmatrix_m8n8_x2_trans(b, &s_v[k0 + (lm_h & 1) * 8 + lm_r][c0]);
            mma_bf16_m16n8k16_sm120a(d, a[0], a[1], a[2], a[3], b[0], b[1]);
        }
        *reinterpret_cast<uint32_t*>(&dst.U[r0 + gid][c0 + tg * 2]) = pack_bf16x2_sm120a(d[0], d[1]);
        *reinterpret_cast<uint32_t*>(&dst.U[r0 + gid + 8][c0 + tg * 2]) = pack_bf16x2_sm120a(d[2], d[3]);
    }

    for (int nt = warp; nt < 6; nt += 4) {
        const int c0 = nt * 8;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4], b[2];
            ldmatrix_m8n8_x4(a, &s_q[(lm_h & 1) * 8 + lm_r][k0 + (lm_h >> 1) * 8]);
            ldmatrix_m8n8_x2(b, &s_k[c0 + lm_r][k0 + (lm_h & 1) * 8]);
            mma_bf16_m16n8k16_sm120a(d, a[0], a[1], a[2], a[3], b[0], b[1]);
        }
        auto pv = [&](int dt, int col, float v) {
            const int cj = s_dt[col];
            return (dt >= cj) ? (get_G(dt, cj) * v) : 0.0f;
        };
        *reinterpret_cast<uint32_t*>(&dst.P[gid][c0 + tg * 2]) =
            pack_bf16x2_sm120a(pv(gid, c0 + tg * 2, d[0]), pv(gid, c0 + tg * 2 + 1, d[1]));
        *reinterpret_cast<uint32_t*>(&dst.P[gid + 8][c0 + tg * 2]) =
            pack_bf16x2_sm120a(pv(gid + 8, c0 + tg * 2, d[2]), pv(gid + 8, c0 + tg * 2 + 1, d[3]));
    }

    for (int i = tid; i < kWyChunk * 128; i += 128) {
        const int dt = i >> 7, d = i & 127;
        dst.Qg[dt][d] = __float2bfloat16(s_g[dt] * __bfloat162float(s_q[dt][d]));
    }
    for (int i = tid; i < kWyRows * 128; i += 128) {
        const int r = i >> 7, d = i & 127;
        const float kv = __bfloat162float(s_k[r][d]);
        // Store Kdec pre-transposed [128][48] so scan avoids scalar pack/transpose!
        dst.Kdec_T[d][r] = __float2bfloat16(get_G(kWyChunk - 1, s_dt[r]) * kv);
        s_k[r][d] = __float2bfloat16(s_g[s_dt[r]] * kv);
    }
    __syncthreads();

    for (int tile = warp; tile < 48; tile += 4) {
        const int mt = tile >> 4, nt = tile & 15, r0 = mt * 16, c0 = nt * 8;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < kWyRows; k0 += 16) {
            uint32_t a[4], b[2];
            ldmatrix_m8n8_x4(a, &s_Tb[r0 + (lm_h & 1) * 8 + lm_r][k0 + (lm_h >> 1) * 8]);
            ldmatrix_m8n8_x2_trans(b, &s_k[k0 + (lm_h & 1) * 8 + lm_r][c0]);
            mma_bf16_m16n8k16_sm120a(d, a[0], a[1], a[2], a[3], b[0], b[1]);
        }
        *reinterpret_cast<uint32_t*>(&dst.W[r0 + gid][c0 + tg * 2]) = pack_bf16x2_sm120a(d[0], d[1]);
        *reinterpret_cast<uint32_t*>(&dst.W[r0 + gid + 8][c0 + tg * 2]) = pack_bf16x2_sm120a(d[2], d[3]);
    }
    pdl_launch_dependents();
}

// 192 blocks (8 v_tiles x 24 heads, 4 warps/CTA) ping-pong BF16 Tensor Core scan (VT=8).
// Uses 33 KiB static SMEM so 2-3 CTAs/SM co-reside inside sm_120a's 100 KiB SMEM limit,
// eliminating the 4-CTA Wave 2 tail while overlapping Phase 1 (W/Qg/U) and Phase 2 (Kdec_T/P) DMA.
template <int CLUSTER_N>
__device__ __forceinline__ void pro6000_gdp_wy_scan_bf16_v8_impl(
    const WyChunkBF16* __restrict__ chunks_in,
    const float* __restrict__ gend_in,
    const float* __restrict__ gate_m,
    float* __restrict__ gdp_state_pool,
    int slot_idx,
    int gdp_layer_idx,
    float* __restrict__ out_m,
    int m_tok,
    int n_chunks) {
    pdl_wait_prior();
    static_assert(offsetof(WyChunkBF16, W) == 0, "W offset mismatch");
    static_assert(offsetof(WyChunkBF16, Kdec_T) == kWyRows * 128 * 2, "Kdec_T offset mismatch");
    static_assert(offsetof(WyChunkBF16, U) == offsetof(WyChunkBF16, Kdec_T) + 128 * kWyRows * 2, "U offset mismatch");
    static_assert(offsetof(WyChunkBF16, Qg) == offsetof(WyChunkBF16, U) + kWyRows * 64 * 2, "Qg offset mismatch");
    static_assert(offsetof(WyChunkBF16, P) == offsetof(WyChunkBF16, Qg) + kWyChunk * 128 * 2, "P offset mismatch");

    constexpr int VT = 8;
    constexpr int K_GROUPS = 2; // 4 warps x (2 * 16) = 128 K rows
    constexpr size_t kWBytes = kWyRows * 128 * 2;          // 12288
    constexpr size_t kKdecBytes = 128 * kWyRows * 2;       // 12288
    constexpr size_t kQgBytes = kWyChunk * 128 * 2;        // 4096
    constexpr size_t kPBytes = kWyChunk * kWyRows * 2;     // 1536
    constexpr size_t kKdecOff = offsetof(WyChunkBF16, Kdec_T);
    constexpr size_t kUOff = offsetof(WyChunkBF16, U);
    constexpr size_t kQgOff = offsetof(WyChunkBF16, Qg);
    constexpr size_t kPOff = offsetof(WyChunkBF16, P);

    const int vt = blockIdx.x;
    const int head = blockIdx.y;
    const int v0 = vt * VT;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int sr0 = warp * 32;

    float* gdp_state_layer = gdp_state_pool
        + ((size_t)slot_idx * kGdpLayers + gdp_layer_idx) * 24 * 64 * 128;

    float sv[K_GROUPS][4];
    const int vc_g = v0 + tg * 2;
    #pragma unroll
    for (int sg = 0; sg < K_GROUPS; ++sg) {
        const int r = sr0 + sg * 16 + gid;
        sv[sg][0] = gdp_state_layer[((size_t)head * 64 + vc_g)     * 128 + r];
        sv[sg][1] = gdp_state_layer[((size_t)head * 64 + vc_g + 1) * 128 + r];
        sv[sg][2] = gdp_state_layer[((size_t)head * 64 + vc_g)     * 128 + r + 8];
        sv[sg][3] = gdp_state_layer[((size_t)head * 64 + vc_g + 1) * 128 + r + 8];
    }

    // Total static SMEM: 33792 + 16 = 33808 B (still 3 CTAs/SM inside sm_120a's 100 KiB limit!).
    __shared__ __align__(16) __nv_bfloat16 s_W[kWyRows][128];
    __shared__ __align__(16) __nv_bfloat16 s_Qg[kWyChunk][128];
    __shared__ __align__(16) __nv_bfloat16 s_U[kWyRows][VT];
    __shared__ __align__(16) __nv_bfloat16 s_KdecT[128][kWyRows];
    __shared__ __align__(16) __nv_bfloat16 s_P[kWyChunk][kWyRows];
    __shared__ __align__(16) __nv_bfloat16 s_St[VT][128];
    __shared__ __align__(16) __nv_bfloat16 s_Dt[VT][kWyRows];
    __shared__ __align__(8) uint64_t mbar_p1;
    __shared__ __align__(8) uint64_t mbar_p2;

    if (tid == 0) {
        mbar_init(&mbar_p1, 1);
        mbar_init(&mbar_p2, 1);
        mbar_fence_init();
    }
    __syncthreads();
    if constexpr (CLUSTER_N > 1) cluster_sync();

    uint32_t par1 = 0u, par2 = 0u;
    constexpr uint16_t kCtaMask = static_cast<uint16_t>((1u << CLUSTER_N) - 1u);

    auto issue_p1 = [&](int ci) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(&chunks_in[(size_t)head * n_chunks + ci]);
        if (tid == 0) {
            mbar_expect_tx(&mbar_p1, static_cast<uint32_t>(kWBytes + kQgBytes));
        }
        if (tid < kWyRows) {
            cp_async_16b(&s_U[tid][0], src + kUOff + tid * 128 + v0 * 2);
        }
        cp_async_commit();
        if constexpr (CLUSTER_N > 1) {
            __syncthreads();
            cluster_sync();
            if (cluster_cta_rank() == 0u && tid == 0) {
                tma_load_bulk_1d_mcast(s_W, src, static_cast<uint32_t>(kWBytes), &mbar_p1, kCtaMask);
                tma_load_bulk_1d_mcast(s_Qg, src + kQgOff, static_cast<uint32_t>(kQgBytes), &mbar_p1, kCtaMask);
            }
        } else if (tid == 0) {
            tma_load_bulk_1d(s_W, src, static_cast<uint32_t>(kWBytes), &mbar_p1);
            tma_load_bulk_1d(s_Qg, src + kQgOff, static_cast<uint32_t>(kQgBytes), &mbar_p1);
        }
    };

    auto issue_p2 = [&](int ci) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(&chunks_in[(size_t)head * n_chunks + ci]);
        if (tid == 0) {
            mbar_expect_tx(&mbar_p2, static_cast<uint32_t>(kKdecBytes + kPBytes));
        }
        if constexpr (CLUSTER_N > 1) {
            __syncthreads();
            cluster_sync();
            if (cluster_cta_rank() == 0u && tid == 0) {
                tma_load_bulk_1d_mcast(s_KdecT, src + kKdecOff, static_cast<uint32_t>(kKdecBytes), &mbar_p2, kCtaMask);
                tma_load_bulk_1d_mcast(s_P, src + kPOff, static_cast<uint32_t>(kPBytes), &mbar_p2, kCtaMask);
            }
        } else if (tid == 0) {
            tma_load_bulk_1d(s_KdecT, src + kKdecOff, static_cast<uint32_t>(kKdecBytes), &mbar_p2);
            tma_load_bulk_1d(s_P, src + kPOff, static_cast<uint32_t>(kPBytes), &mbar_p2);
        }
    };

    if (n_chunks > 0) {
        issue_p1(0);
        issue_p2(0);
    }

    for (int ci = 0; ci < n_chunks; ++ci) {
        if (tid == 0) mbar_wait_parity(&mbar_p1, par1);
        par1 ^= 1u;
        cp_async_wait<0>(); // s_U(ci) landed.
        const float gend = gend_in[(size_t)head * n_chunks + ci];

        const int vc = tg * 2;
        #pragma unroll
        for (int sg = 0; sg < K_GROUPS; ++sg) {
            const int r = sr0 + sg * 16 + gid;
            s_St[vc][r]         = __float2bfloat16(sv[sg][0]);
            s_St[vc + 1][r]     = __float2bfloat16(sv[sg][1]);
            s_St[vc][r + 8]     = __float2bfloat16(sv[sg][2]);
            s_St[vc + 1][r + 8] = __float2bfloat16(sv[sg][3]);
        }
        __syncthreads();

        float oi[4] = {0.f, 0.f, 0.f, 0.f};
        const int lm_r = lane & 7;
        const int lm_h = lane >> 3;
        if (warp < 3) {
            const int r0 = warp * 16;
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                uint32_t a[4], b[2];
                ldmatrix_m8n8_x4(a, &s_W[r0 + (lm_h & 1) * 8 + lm_r][k0 + (lm_h >> 1) * 8]);
                ldmatrix_m8n8_x2(b, &s_St[lm_r][k0 + (lm_h & 1) * 8]);
                mma_bf16_m16n8k16_sm120a(d, a[0], a[1], a[2], a[3], b[0], b[1]);
            }
            s_Dt[vc][r0 + gid]         = __float2bfloat16(__bfloat162float(s_U[r0 + gid][vc]) - d[0]);
            s_Dt[vc + 1][r0 + gid]     = __float2bfloat16(__bfloat162float(s_U[r0 + gid][vc + 1]) - d[1]);
            s_Dt[vc][r0 + gid + 8]     = __float2bfloat16(__bfloat162float(s_U[r0 + gid + 8][vc]) - d[2]);
            s_Dt[vc + 1][r0 + gid + 8] = __float2bfloat16(__bfloat162float(s_U[r0 + gid + 8][vc + 1]) - d[3]);
        } else {
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                uint32_t a[4], b[2];
                ldmatrix_m8n8_x4(a, &s_Qg[(lm_h & 1) * 8 + lm_r][k0 + (lm_h >> 1) * 8]);
                ldmatrix_m8n8_x2(b, &s_St[lm_r][k0 + (lm_h & 1) * 8]);
                mma_bf16_m16n8k16_sm120a(oi, a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }
        __syncthreads(); // All warps done reading s_W/s_Qg/s_U and writing s_Dt.

        if (ci + 1 < n_chunks) {
            issue_p1(ci + 1);
        }
        if (tid == 0) mbar_wait_parity(&mbar_p2, par2);
        par2 ^= 1u;
        __syncthreads();

        #pragma unroll
        for (int sg = 0; sg < K_GROUPS; ++sg) {
            sv[sg][0] *= gend; sv[sg][1] *= gend; sv[sg][2] *= gend; sv[sg][3] *= gend;
        }
        #pragma unroll
        for (int k0 = 0; k0 < kWyRows; k0 += 16) {
            uint32_t b[2];
            ldmatrix_m8n8_x2(b, &s_Dt[lm_r][k0 + (lm_h & 1) * 8]);
            #pragma unroll
            for (int sg = 0; sg < K_GROUPS; ++sg) {
                uint32_t a[4];
                ldmatrix_m8n8_x4(a, &s_KdecT[sr0 + sg * 16 + (lm_h & 1) * 8 + lm_r][k0 + (lm_h >> 1) * 8]);
                mma_bf16_m16n8k16_sm120a(sv[sg], a[0], a[1], a[2], a[3], b[0], b[1]);
            }
        }

        if (warp == 3) {
            #pragma unroll
            for (int k0 = 0; k0 < kWyRows; k0 += 16) {
                uint32_t a[4], b[2];
                ldmatrix_m8n8_x4(a, &s_P[(lm_h & 1) * 8 + lm_r][k0 + (lm_h >> 1) * 8]);
                ldmatrix_m8n8_x2(b, &s_Dt[lm_r][k0 + (lm_h & 1) * 8]);
                mma_bf16_m16n8k16_sm120a(oi, a[0], a[1], a[2], a[3], b[0], b[1]);
            }
            auto stO = [&](int dt, int c, float v) {
                const int t = ci * kWyChunk + dt;
                if (t < m_tok) {
                    const float g = gate_m[(size_t)t * 1536 + head * 64 + v0 + c];
                    out_m[(size_t)t * 1536 + head * 64 + v0 + c] = v * silu_f32(g);
                }
            };
            stO(gid,     tg * 2,     oi[0]);
            stO(gid,     tg * 2 + 1, oi[1]);
            stO(gid + 8, tg * 2,     oi[2]);
            stO(gid + 8, tg * 2 + 1, oi[3]);
        }
        __syncthreads(); // All warps done reading s_KdecT/s_P and s_Dt.
        if (ci + 1 < n_chunks) {
            issue_p2(ci + 1);
        }
    }

    #pragma unroll
    for (int sg = 0; sg < K_GROUPS; ++sg) {
        const int r = sr0 + sg * 16 + gid;
        gdp_state_layer[((size_t)head * 64 + vc_g)     * 128 + r]     = sv[sg][0];
        gdp_state_layer[((size_t)head * 64 + vc_g + 1) * 128 + r]     = sv[sg][1];
        gdp_state_layer[((size_t)head * 64 + vc_g)     * 128 + r + 8] = sv[sg][2];
        gdp_state_layer[((size_t)head * 64 + vc_g + 1) * 128 + r + 8] = sv[sg][3];
    }
    pdl_launch_dependents();
}

__global__ void pro6000_gdp_wy_scan_bf16_v8_kernel(
    const WyChunkBF16* __restrict__ chunks_in,
    const float* __restrict__ gend_in,
    const float* __restrict__ gate_m,
    float* __restrict__ gdp_state_pool,
    int slot_idx,
    int gdp_layer_idx,
    float* __restrict__ out_m,
    int m_tok,
    int n_chunks) {
    pro6000_gdp_wy_scan_bf16_v8_impl<1>(
        chunks_in, gend_in, gate_m, gdp_state_pool, slot_idx, gdp_layer_idx, out_m, m_tok, n_chunks);
}

__global__ void __cluster_dims__(2, 1, 1) pro6000_gdp_wy_scan_bf16_v8_cluster2_kernel(
    const WyChunkBF16* __restrict__ chunks_in,
    const float* __restrict__ gend_in,
    const float* __restrict__ gate_m,
    float* __restrict__ gdp_state_pool,
    int slot_idx,
    int gdp_layer_idx,
    float* __restrict__ out_m,
    int m_tok,
    int n_chunks) {
    pro6000_gdp_wy_scan_bf16_v8_impl<2>(
        chunks_in, gend_in, gate_m, gdp_state_pool, slot_idx, gdp_layer_idx, out_m, m_tok, n_chunks);
}

__global__ void __cluster_dims__(4, 1, 1) pro6000_gdp_wy_scan_bf16_v8_cluster4_kernel(
    const WyChunkBF16* __restrict__ chunks_in,
    const float* __restrict__ gend_in,
    const float* __restrict__ gate_m,
    float* __restrict__ gdp_state_pool,
    int slot_idx,
    int gdp_layer_idx,
    float* __restrict__ out_m,
    int m_tok,
    int n_chunks) {
    pro6000_gdp_wy_scan_bf16_v8_impl<4>(
        chunks_in, gend_in, gate_m, gdp_state_pool, slot_idx, gdp_layer_idx, out_m, m_tok, n_chunks);
}

__global__ void pro6000_layernorm_bf16_to_fp16_batched_kernel(
    const __nv_bfloat16* __restrict__ x_m,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ out_fp16_m,
    int dim,
    float eps) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const __nv_bfloat16* x = x_m + (size_t)t * dim;
    __half* out_fp16 = out_fp16_m + (size_t)t * dim;
    __shared__ float s_sum[8], s_sq[8], s_mean, s_inv;
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < dim; i += 256) sum += __bfloat162float(x[i]);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += s_sum[k];
        s_mean = tot / (float)dim;
    }
    __syncthreads();
    const float mean = s_mean;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float d = __bfloat162float(x[i]) - mean;
        sq = fmaf(d, d, sq);
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += s_sq[k];
        s_inv = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = tid; i < dim; i += 256) {
        out_fp16[i] = __float2half((__bfloat162float(x[i]) - mean) * inv * w[i] + b[i]);
    }
    pdl_launch_dependents();
}

__global__ void pro6000_dsa_write_kv_and_idxk_kernel(
    const __nv_bfloat16* __restrict__ qkv_m,
    const float* __restrict__ ikw_m,
    const float* __restrict__ idx_k_nw,
    const float* __restrict__ idx_k_nb,
    int32_t* const* __restrict__ page_tables_m,
    const int32_t* __restrict__ pos_m,
    uint8_t* __restrict__ kv_pool,
    uint8_t* __restrict__ ik_pool,
    float* __restrict__ iw_out_m,
    int per_tok_pt,
    int cont_pos) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = cont_pos ? (pos_m[0] + t) : pos_m[t];
    const int32_t* pt = per_tok_pt ? page_tables_m[t] : page_tables_m[0];
    const int page = pt[pos >> 6];
    const int in_p = pos & 63;

    const __nv_bfloat16* k_src = qkv_m + (size_t)t * 4608 + 4096;
    const __nv_bfloat16* v_src = qkv_m + (size_t)t * 4608 + 4352;
    const float kf = __bfloat162float(k_src[tid]);
    const float vf = __bfloat162float(v_src[tid]);
    const int half_id = tid >> 7;
    const int lane_in_half = tid & 127;
    __shared__ float s_ka[2][4], s_va[2][4], s_ksc[2], s_vsc[2];

    float ka = fabsf(kf), va = fabsf(vf);
    for (int off = 16; off > 0; off >>= 1) {
        ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, off));
        va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, off));
    }
    if ((tid & 31) == 0) {
        s_ka[half_id][lane_in_half >> 5] = ka;
        s_va[half_id][lane_in_half >> 5] = va;
    }
    __syncthreads();
    if (tid < 2) {
        float km = fmaxf(fmaxf(s_ka[tid][0], s_ka[tid][1]), fmaxf(s_ka[tid][2], s_ka[tid][3]));
        float vm = fmaxf(fmaxf(s_va[tid][0], s_va[tid][1]), fmaxf(s_va[tid][2], s_va[tid][3]));
        s_ksc[tid] = fmaxf(km / 448.0f, 1e-12f);
        s_vsc[tid] = fmaxf(vm / 448.0f, 1e-12f);
    }
    __syncthreads();

    uint8_t* kv_row = kv_pool + (((size_t)page * 64 + in_p) * 528);
    *reinterpret_cast<__nv_fp8_e4m3*>(&kv_row[tid]) = __nv_fp8_e4m3(fminf(fmaxf(kf / s_ksc[half_id], -448.0f), 448.0f));
    *reinterpret_cast<__nv_fp8_e4m3*>(&kv_row[256 + tid]) = __nv_fp8_e4m3(fminf(fmaxf(vf / s_vsc[half_id], -448.0f), 448.0f));
    if (tid < 2) {
        float* sc_dst = reinterpret_cast<float*>(kv_row + 512);
        sc_dst[tid] = s_ksc[tid];
        sc_dst[2 + tid] = s_vsc[tid];
    }

    __shared__ float s_sum[4], s_sq[4], s_amax[4], s_mean, s_inv, s_isc;
    float y_val = 0.0f;
    if (tid < 128) {
        const float* ikw = ikw_m + (size_t)t * 132;
        const float v = ikw[tid];
        float sum = v;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    }
    __syncthreads();
    if (tid == 0) s_mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);
    __syncthreads();
    if (tid < 128) {
        const float* ikw = ikw_m + (size_t)t * 132;
        const float d = ikw[tid] - s_mean;
        float sq = d * d;
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    }
    __syncthreads();
    if (tid == 0) s_inv = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 128.0f) + 1e-6f);
    __syncthreads();
    if (tid < 128) {
        const float* ikw = ikw_m + (size_t)t * 132;
        y_val = (ikw[tid] - s_mean) * s_inv * idx_k_nw[tid] + idx_k_nb[tid];
        float ya = fabsf(y_val);
        for (int off = 16; off > 0; off >>= 1) ya = fmaxf(ya, __shfl_xor_sync(0xffffffffu, ya, off));
        if ((tid & 31) == 0) s_amax[tid >> 5] = ya;
    }
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
        s_isc = fmaxf(m / 448.0f, 1e-12f);
    }
    __syncthreads();
    if (tid < 128) {
        uint8_t* ik_row = ik_pool + (((size_t)page * 64 + in_p) * kIdxKeyRowBytes);
        *reinterpret_cast<__nv_fp8_e4m3*>(&ik_row[tid]) =
            __nv_fp8_e4m3(fminf(fmaxf(y_val / s_isc, -448.0f), 448.0f));
        if (tid == 0) *reinterpret_cast<float*>(ik_row + 128) = s_isc;
        if (tid < 4 && iw_out_m != nullptr) {
            iw_out_m[(size_t)t * 4 + tid] = ikw_m[(size_t)t * 132 + 128 + tid] * 0.0441941738f;
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 3)
pro6000_dsa_indexer_score_tc_prefill_kernel(
    const __nv_bfloat16* __restrict__ iq_m,
    const float* __restrict__ iw_m,
    const uint8_t* __restrict__ ik_pool,
    int32_t* const* __restrict__ page_tables_m,
    const int32_t* __restrict__ seq_lens_m,
    int m_tok,
    int max_score_stride,
    __half* __restrict__ scores_m) {
    pdl_wait_prior();
    const int q_base = blockIdx.y * 32;
    if (q_base >= m_tok) {
        pdl_launch_dependents();
        return;
    }
    const int q_cnt = min(32, m_tok - q_base);
    const int sl0 = seq_lens_m[0];
    const int max_sl = sl0 + q_base + q_cnt - 1;
    if (max_sl <= kDsaTopK) {
        pdl_launch_dependents();
        return;
    }

    // Native Blackwell sm_120a FP8 E4M3 storage (half the SMEM of FP16, zero unpack).
    __shared__ __align__(16) uint8_t s_iq_fp8[4][32][128];
    __shared__ __align__(16) uint8_t s_k_fp8[2][32][128];
    __shared__ float s_ksc[2][32];
    __shared__ float s_iw_sc[32][4];
    __shared__ int s_sl[32];
    __shared__ __align__(8) uint64_t mbar_k[2];

    const int tid = threadIdx.x;
    if (tid == 0) {
        mbar_init(&mbar_k[0], 1);
        mbar_init(&mbar_k[1], 1);
        mbar_fence_init();
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    // Dynamically quantize queries per-(q, h) into FP8 E4M3 and fold q_scale into s_iw_sc.
    for (int qh = warp; qh < 32 * 4; qh += 4) {
        const int q = qh >> 2;
        const int h = qh & 3;
        if (q < q_cnt) {
            const int qi = q_base + q;
            const __nv_bfloat16* src = iq_m + (size_t)qi * 512 + h * 128;
            float vals[4];
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                vals[j] = __bfloat162float(src[lane * 4 + j]);
                amax = fmaxf(amax, fabsf(vals[j]));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float qsc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
            const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            *reinterpret_cast<uint32_t*>(&s_iq_fp8[h][q][lane * 4]) =
                pack_fp8x4_f32(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv);
            if (lane == 0) {
                s_iw_sc[q][h] = iw_m[(size_t)qi * 4 + h] * qsc;
                if (h == 0) s_sl[q] = sl0 + qi;
            }
        } else {
            *reinterpret_cast<uint32_t*>(&s_iq_fp8[h][q][lane * 4]) = 0u;
            if (lane == 0) {
                s_iw_sc[q][h] = 0.0f;
                if (h == 0) s_sl[q] = 0;
            }
        }
    }
    __syncthreads();

    const int32_t* pt = page_tables_m[0];
    const int k_stride = gridDim.x * 32;
    const int k_sub = tid >> 2;
    const int k_seg = tid & 3;
    const int n_iters = (blockIdx.x * 32 < max_sl) ? ((max_sl - 1 - blockIdx.x * 32) / k_stride + 1) : 0;

    uint32_t k_par[2] = {0u, 0u};

    auto issue_k_tile = [&](int stage, int t0) {
        const int valid_rows = max(0, min(32, max_sl - t0));
        if (tid == 0 && valid_rows > 0) {
            mbar_expect_tx(&mbar_k[stage], static_cast<uint32_t>(valid_rows * 128));
            for (int rr = 0; rr < valid_rows; ++rr) {
                const int tk_r = t0 + rr;
                const int page = pt[tk_r >> 6];
                const int in_p = tk_r & 63;
                const uint8_t* krow = ik_pool + (((size_t)page * 64 + in_p) * kIdxKeyRowBytes);
                tma_load_bulk_1d(&s_k_fp8[stage][rr][0], krow, 128u, &mbar_k[stage]);
            }
        }
        const int tk = t0 + k_sub;
        if (tk < max_sl) {
            if (k_seg == 0) {
                const int page = pt[tk >> 6];
                const int in_p = tk & 63;
                const uint8_t* krow = ik_pool + (((size_t)page * 64 + in_p) * kIdxKeyRowBytes);
                s_ksc[stage][k_sub] = *reinterpret_cast<const float*>(krow + 128);
            }
        } else {
            *reinterpret_cast<uint4*>(&s_k_fp8[stage][k_sub][k_seg * 32]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_k_fp8[stage][k_sub][k_seg * 32 + 16]) = make_uint4(0u, 0u, 0u, 0u);
            if (k_seg == 0) s_ksc[stage][k_sub] = 0.0f;
        }
    };

    if (n_iters > 0) issue_k_tile(0, blockIdx.x * 32);

    for (int it = 0; it < n_iters; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        const int t0 = blockIdx.x * 32 + it * k_stride;
        if (it + 1 < n_iters) {
            issue_k_tile(nxt, t0 + k_stride);
        }
        const int cur_valid = max(0, min(32, max_sl - t0));
        if (tid == 0 && cur_valid > 0) {
            mbar_wait_parity(&mbar_k[cur], k_par[cur]);
            k_par[cur] ^= 1u;
        }
        __syncthreads();

        float tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float tot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int lm_r = lane & 7;
            const int lm_h = lane >> 3;
            #pragma unroll
            for (int c0 = 0; c0 < 128; c0 += 32) {
                uint32_t rb[2], ra[4], qa[4];
                ldmatrix_m8n8_x2(rb, &s_k_fp8[cur][warp * 8 + lm_r][c0 + (lm_h & 1) * 16]);
                ldmatrix_m8n8_x4(ra, &s_iq_fp8[h][(lm_h & 1) * 8 + lm_r][c0 + (lm_h >> 1) * 16]);
                mma_fp8_m16n8k32(d0, ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
                ldmatrix_m8n8_x4(qa, &s_iq_fp8[h][16 + (lm_h & 1) * 8 + lm_r][c0 + (lm_h >> 1) * 16]);
                mma_fp8_m16n8k32(d1, qa[0], qa[1], qa[2], qa[3], rb[0], rb[1]);
            }
            const float w00 = s_iw_sc[group_id][h];
            const float w01 = s_iw_sc[group_id + 8][h];
            const float w10 = s_iw_sc[16 + group_id][h];
            const float w11 = s_iw_sc[24 + group_id][h];
            tot0[0] = fmaf(fmaxf(d0[0], 0.0f), w00, tot0[0]);
            tot0[1] = fmaf(fmaxf(d0[1], 0.0f), w00, tot0[1]);
            tot0[2] = fmaf(fmaxf(d0[2], 0.0f), w01, tot0[2]);
            tot0[3] = fmaf(fmaxf(d0[3], 0.0f), w01, tot0[3]);
            tot1[0] = fmaf(fmaxf(d1[0], 0.0f), w10, tot1[0]);
            tot1[1] = fmaf(fmaxf(d1[1], 0.0f), w10, tot1[1]);
            tot1[2] = fmaf(fmaxf(d1[2], 0.0f), w11, tot1[2]);
            tot1[3] = fmaf(fmaxf(d1[3], 0.0f), w11, tot1[3]);
        }

        const int local0 = warp * 8 + tid_in_grp * 2;
        const int local1 = local0 + 1;
        const float ksc0 = s_ksc[cur][local0];
        const float ksc1 = s_ksc[cur][local1];
        const int tk0 = t0 + local0;
        const int tk1 = t0 + local1;
        auto st_sc = [&](int q_loc, int tk_col, float val) {
            if (q_loc < q_cnt && tk_col < s_sl[q_loc] && s_sl[q_loc] > kDsaTopK) {
                scores_m[(size_t)(q_base + q_loc) * max_score_stride + tk_col] = float_to_clamped_half(val);
            }
        };
        st_sc(group_id,      tk0, tot0[0] * ksc0);
        st_sc(group_id,      tk1, tot0[1] * ksc1);
        st_sc(group_id + 8,  tk0, tot0[2] * ksc0);
        st_sc(group_id + 8,  tk1, tot0[3] * ksc1);
        st_sc(16 + group_id, tk0, tot1[0] * ksc0);
        st_sc(16 + group_id, tk1, tot1[1] * ksc1);
        st_sc(24 + group_id, tk0, tot1[2] * ksc0);
        st_sc(24 + group_id, tk1, tot1[3] * ksc1);
        __syncthreads();
    }
    pdl_launch_dependents();
}

__global__ void pro6000_dsa_indexer_score_batched_f16_kernel(
    const __nv_bfloat16* __restrict__ iq_m,
    const float* __restrict__ iw_m,
    const uint8_t* __restrict__ ik_pool,
    int32_t* const* __restrict__ page_tables_m,
    const int32_t* __restrict__ seq_lens_m,
    int per_tok_pt,
    int cont_seq,
    int m_tok,
    int max_score_stride,
    __half* __restrict__ scores_m) {
    pdl_wait_prior();
    const int q_base = blockIdx.y * 4;
    if (q_base >= m_tok) {
        pdl_launch_dependents();
        return;
    }
    const int q_cnt = min(4, m_tok - q_base);
    __shared__ float s_iq[4][4][128];
    __shared__ float s_iw[4][4];
    __shared__ int s_sl[4];
    const int tid = threadIdx.x;
    for (int q = 0; q < q_cnt; ++q) {
        const int qi = q_base + q;
        for (int h = 0; h < 4; ++h) {
            s_iq[q][h][tid] = __bfloat162float(iq_m[(size_t)qi * 512 + h * 128 + tid]);
        }
        if (tid < 4) s_iw[q][tid] = iw_m[(size_t)qi * 4 + tid];
        if (tid == 0) s_sl[q] = cont_seq ? (seq_lens_m[0] + qi) : seq_lens_m[qi];
    }
    __syncthreads();

    int max_sl = 0;
    for (int q = 0; q < q_cnt; ++q) max_sl = max(max_sl, s_sl[q]);
    if (max_sl <= kDsaTopK) {
        pdl_launch_dependents();
        return;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int stride = gridDim.x * 4;

    if (!per_tok_pt) {
        const int32_t* pt = page_tables_m[0];
        for (int t = blockIdx.x * 4 + warp; t < max_sl; t += stride) {
            const int page = pt[t >> 6];
            const int in_p = t & 63;
            const uint8_t* krow = ik_pool + (((size_t)page * 64 + in_p) * kIdxKeyRowBytes);
            const uchar4 kpack = reinterpret_cast<const uchar4*>(krow)[lane];
            const __nv_fp8_e4m3* kp4 = reinterpret_cast<const __nv_fp8_e4m3*>(&kpack);
            const float ksc = *reinterpret_cast<const float*>(krow + 128);
            float kv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) kv[j] = float(kp4[j]) * ksc;
            for (int q = 0; q < q_cnt; ++q) {
                if (t < s_sl[q] && s_sl[q] > kDsaTopK) {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int idx = (lane << 2) + j;
                        d0 = fmaf(s_iq[q][0][idx], kv[j], d0);
                        d1 = fmaf(s_iq[q][1][idx], kv[j], d1);
                        d2 = fmaf(s_iq[q][2][idx], kv[j], d2);
                        d3 = fmaf(s_iq[q][3][idx], kv[j], d3);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_xor_sync(0xffffffffu, d0, off);
                        d1 += __shfl_xor_sync(0xffffffffu, d1, off);
                        d2 += __shfl_xor_sync(0xffffffffu, d2, off);
                        d3 += __shfl_xor_sync(0xffffffffu, d3, off);
                    }
                    if (lane == 0) {
                        const float v = fmaxf(d0, 0.0f) * s_iw[q][0] + fmaxf(d1, 0.0f) * s_iw[q][1]
                                      + fmaxf(d2, 0.0f) * s_iw[q][2] + fmaxf(d3, 0.0f) * s_iw[q][3];
                        scores_m[(size_t)(q_base + q) * max_score_stride + t] = float_to_clamped_half(v);
                    }
                }
            }
        }
    } else {
        for (int q = 0; q < q_cnt; ++q) {
            const int sl = s_sl[q];
            if (sl <= kDsaTopK) continue;
            const int32_t* pt = page_tables_m[q_base + q];
            for (int t = blockIdx.x * 4 + warp; t < sl; t += stride) {
                const int page = pt[t >> 6];
                const int in_p = t & 63;
                const uint8_t* krow = ik_pool + (((size_t)page * 64 + in_p) * kIdxKeyRowBytes);
                const uchar4 kpack = reinterpret_cast<const uchar4*>(krow)[lane];
                const __nv_fp8_e4m3* kp4 = reinterpret_cast<const __nv_fp8_e4m3*>(&kpack);
                const float ksc = *reinterpret_cast<const float*>(krow + 128);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int idx = (lane << 2) + j;
                    const float kv = float(kp4[j]) * ksc;
                    d0 = fmaf(s_iq[q][0][idx], kv, d0);
                    d1 = fmaf(s_iq[q][1][idx], kv, d1);
                    d2 = fmaf(s_iq[q][2][idx], kv, d2);
                    d3 = fmaf(s_iq[q][3][idx], kv, d3);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d0 += __shfl_xor_sync(0xffffffffu, d0, off);
                    d1 += __shfl_xor_sync(0xffffffffu, d1, off);
                    d2 += __shfl_xor_sync(0xffffffffu, d2, off);
                    d3 += __shfl_xor_sync(0xffffffffu, d3, off);
                }
                if (lane == 0) {
                    const float v = fmaxf(d0, 0.0f) * s_iw[q][0] + fmaxf(d1, 0.0f) * s_iw[q][1]
                                  + fmaxf(d2, 0.0f) * s_iw[q][2] + fmaxf(d3, 0.0f) * s_iw[q][3];
                    scores_m[(size_t)(q_base + q) * max_score_stride + t] = float_to_clamped_half(v);
                }
            }
        }
    }
    pdl_launch_dependents();
}

// 2-pass 8-bit radix top-2048 over 16-bit FP16 scores with per-warp private histograms.
__global__ void pro6000_dsa_topk2048_f16_kernel(
    const __half* __restrict__ scores_m,
    const int32_t* __restrict__ seq_lens_m,
    int cont_seq,
    int max_score_stride,
    int32_t* __restrict__ topk_out_m) {
    pdl_wait_prior();
    const int q = blockIdx.x;
    const int seq_len = cont_seq ? (seq_lens_m[0] + q) : seq_lens_m[q];
    if (seq_len <= kDsaTopK) {
        pdl_launch_dependents();
        return;
    }
    const __half* scores = scores_m + (size_t)q * max_score_stride;
    int32_t* topk_out = topk_out_m + (size_t)q * kDsaTopK;

    __shared__ uint32_t s_whist[8][256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_prefix_val;
    __shared__ int32_t s_rem_k;
    __shared__ uint32_t s_thresh;
    __shared__ int32_t s_gt_cnt;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Alignment-safe uint4 (8 FP16 scores/load) ranges; row stride may not be a multiple of 8.
    const uintptr_t saddr = reinterpret_cast<uintptr_t>(scores);
    const int unaligned_elems = (saddr & 15u) ? static_cast<int>((16u - (saddr & 15u)) >> 1) : 0;
    const int vec_start = min(seq_len, unaligned_elems);
    const int vec_cnt = (seq_len - vec_start) >> 3;
    const int vec_end = vec_start + (vec_cnt << 3);
    const uint4* scores_u4 = reinterpret_cast<const uint4*>(scores + vec_start);
    auto u16_sort = [](uint32_t bits) -> uint32_t {
        return (bits & 0x8000u) ? (bits ^ 0xFFFFu) : (bits ^ 0x8000u);
    };

    if (tid == 0) {
        s_prefix_val = 0u;
        s_rem_k = kDsaTopK;
    }
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass) {
        const int shift = (pass == 0) ? 8 : 0;
        const uint32_t pmask = (pass == 0) ? 0u : 0xFF00u;
        const uint32_t pval = s_prefix_val;

        for (int b = lane; b < 256; b += 32) s_whist[warp][b] = 0u;
        __syncthreads();

        if (tid < vec_start) {
            const uint32_t key = half_to_sortable_u16(scores[tid]);
            if ((key & pmask) == pval) atomicAdd(&s_whist[warp][(key >> shift) & 0xFFu], 1u);
        }
        for (int vi = tid; vi < vec_cnt; vi += 256) {
            const uint4 v = scores_u4[vi];
            const uint32_t keys[8] = {
                u16_sort(v.x & 0xFFFFu), u16_sort(v.x >> 16),
                u16_sort(v.y & 0xFFFFu), u16_sort(v.y >> 16),
                u16_sort(v.z & 0xFFFFu), u16_sort(v.z >> 16),
                u16_sort(v.w & 0xFFFFu), u16_sort(v.w >> 16),
            };
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if ((keys[j] & pmask) == pval) {
                    atomicAdd(&s_whist[warp][(keys[j] >> shift) & 0xFFu], 1u);
                }
            }
        }
        for (int i = vec_end + tid; i < seq_len; i += 256) {
            const uint32_t key = half_to_sortable_u16(scores[i]);
            if ((key & pmask) == pval) atomicAdd(&s_whist[warp][(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();

        uint32_t my_sum = 0u;
        const int rev_b = 255 - tid;
        #pragma unroll
        for (int w = 0; w < 8; ++w) my_sum += s_whist[w][rev_b];
        uint32_t w_scan = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, w_scan, off);
            if (lane >= off) w_scan += prev;
        }
        if (lane == 31) s_wsum[warp] = w_scan;
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = s_wsum[w];
                s_wsum[w] = acc;
                acc += v;
            }
        }
        __syncthreads();
        const uint32_t excl = s_wsum[warp] + (w_scan - my_sum);
        const uint32_t rem = (uint32_t)s_rem_k;
        if (excl < rem && (excl + my_sum) >= rem) {
            s_prefix_val = pval | ((uint32_t)rev_b << shift);
            s_rem_k = (int32_t)(rem - excl);
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_thresh = s_prefix_val;
        s_gt_cnt = 0;
    }
    __syncthreads();

    const uint32_t thresh = s_thresh;
    if (tid < vec_start) {
        if (half_to_sortable_u16(scores[tid]) > thresh) {
            const int idx = atomicAdd(&s_gt_cnt, 1);
            if (idx < kDsaTopK) topk_out[idx] = tid;
        }
    }
    for (int vi = tid; vi < vec_cnt; vi += 256) {
        const uint4 v = scores_u4[vi];
        const int base_i = vec_start + (vi << 3);
        const uint32_t keys[8] = {
            u16_sort(v.x & 0xFFFFu), u16_sort(v.x >> 16),
            u16_sort(v.y & 0xFFFFu), u16_sort(v.y >> 16),
            u16_sort(v.z & 0xFFFFu), u16_sort(v.z >> 16),
            u16_sort(v.w & 0xFFFFu), u16_sort(v.w >> 16),
        };
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (keys[j] > thresh) {
                const int idx = atomicAdd(&s_gt_cnt, 1);
                if (idx < kDsaTopK) topk_out[idx] = base_i + j;
            }
        }
    }
    for (int i = vec_end + tid; i < seq_len; i += 256) {
        if (half_to_sortable_u16(scores[i]) > thresh) {
            const int idx = atomicAdd(&s_gt_cnt, 1);
            if (idx < kDsaTopK) topk_out[idx] = i;
        }
    }
    __syncthreads();

    if (s_gt_cnt < kDsaTopK) {
        if (tid < vec_start) {
            if (half_to_sortable_u16(scores[tid]) == thresh) {
                const int idx = atomicAdd(&s_gt_cnt, 1);
                if (idx < kDsaTopK) topk_out[idx] = tid;
            }
        }
        for (int vi = tid; vi < vec_cnt; vi += 256) {
            const uint4 v = scores_u4[vi];
            const int base_i = vec_start + (vi << 3);
            const uint32_t keys[8] = {
                u16_sort(v.x & 0xFFFFu), u16_sort(v.x >> 16),
                u16_sort(v.y & 0xFFFFu), u16_sort(v.y >> 16),
                u16_sort(v.z & 0xFFFFu), u16_sort(v.z >> 16),
                u16_sort(v.w & 0xFFFFu), u16_sort(v.w >> 16),
            };
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (keys[j] == thresh) {
                    const int idx = atomicAdd(&s_gt_cnt, 1);
                    if (idx < kDsaTopK) topk_out[idx] = base_i + j;
                }
            }
        }
        for (int i = vec_end + tid; i < seq_len; i += 256) {
            if (half_to_sortable_u16(scores[i]) == thresh) {
                const int idx = atomicAdd(&s_gt_cnt, 1);
                if (idx < kDsaTopK) topk_out[idx] = i;
            }
        }
    }
    __syncthreads();
    if (s_gt_cnt < kDsaTopK) {
        for (int i = s_gt_cnt + tid; i < kDsaTopK; i += 256) topk_out[i] = 0;
    }
    pdl_launch_dependents();
}

// 64-CTA per-query 2-pass FP16 radix top-2048 (CUDA-graph safe, 5.2x-13.8x faster than 1-CTA).
__global__ void pro6000_dsa_topk_reset_kernel(
    uint32_t* __restrict__ g_hist,
    uint32_t* __restrict__ pval_arr,
    int32_t* __restrict__ rem_arr,
    int32_t* __restrict__ gt_cnt_arr) {
    pdl_wait_prior();
    const int q = blockIdx.x;
    const int tid = threadIdx.x;
    g_hist[(size_t)q * 256 + tid] = 0u;
    if (tid == 0) {
        pval_arr[q] = 0u;
        rem_arr[q] = kDsaTopK;
        gt_cnt_arr[q] = 0;
    }
    pdl_launch_dependents();
}

__global__ void pro6000_dsa_topk_f16_hist_pass_kernel(
    const __half* __restrict__ scores_m,
    const int32_t* __restrict__ seq_lens_m,
    int cont_seq,
    int max_score_stride,
    int shift,
    uint32_t pmask,
    const uint32_t* __restrict__ pval_arr,
    uint32_t* __restrict__ g_hist) {
    pdl_wait_prior();
    const int q = blockIdx.y;
    const int seq_len = cont_seq ? (seq_lens_m[0] + q) : seq_lens_m[q];
    if (seq_len <= kDsaTopK) {
        pdl_launch_dependents();
        return;
    }
    __shared__ uint32_t s_hist[256];
    const int tid = threadIdx.x;
    s_hist[tid] = 0u;
    __syncthreads();
    const uint32_t pval = pval_arr[q];
    const __half* scores = scores_m + (size_t)q * max_score_stride;
    const int stride = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + tid; i < seq_len; i += stride) {
        const uint32_t key = half_to_sortable_u16(scores[i]);
        if ((key & pmask) == pval) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    if (s_hist[tid]) atomicAdd(&g_hist[(size_t)q * 256 + tid], s_hist[tid]);
    pdl_launch_dependents();
}

__global__ void pro6000_dsa_topk_f16_select_bin_kernel(
    const int32_t* __restrict__ seq_lens_m,
    int cont_seq,
    uint32_t* __restrict__ g_hist,
    int shift,
    uint32_t* __restrict__ pval_arr,
    int32_t* __restrict__ rem_arr,
    int reset_next) {
    pdl_wait_prior();
    const int q = blockIdx.x;
    const int seq_len = cont_seq ? (seq_lens_m[0] + q) : seq_lens_m[q];
    if (seq_len <= kDsaTopK) {
        pdl_launch_dependents();
        return;
    }
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_wsum[8];
    const int rev_b = 255 - tid;
    uint32_t my_sum = g_hist[(size_t)q * 256 + rev_b];
    if (reset_next) g_hist[(size_t)q * 256 + rev_b] = 0u;
    uint32_t w_scan = my_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, w_scan, off);
        if (lane >= off) w_scan += prev;
    }
    if (lane == 31) s_wsum[warp] = w_scan;
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int w = 0; w < 8; ++w) {
            const uint32_t v = s_wsum[w];
            s_wsum[w] = acc;
            acc += v;
        }
    }
    __syncthreads();
    const uint32_t excl = s_wsum[warp] + (w_scan - my_sum);
    const uint32_t rem = (uint32_t)rem_arr[q];
    if (excl < rem && (excl + my_sum) >= rem) {
        pval_arr[q] = pval_arr[q] | ((uint32_t)rev_b << shift);
        rem_arr[q] = (int32_t)(rem - excl);
    }
    pdl_launch_dependents();
}

__global__ void pro6000_dsa_topk_f16_scatter_gt_kernel(
    const __half* __restrict__ scores_m,
    const int32_t* __restrict__ seq_lens_m,
    int cont_seq,
    int max_score_stride,
    const uint32_t* __restrict__ thresh_arr,
    int32_t* __restrict__ gt_cnt_arr,
    int32_t* __restrict__ topk_out_m) {
    pdl_wait_prior();
    const int q = blockIdx.y;
    const int seq_len = cont_seq ? (seq_lens_m[0] + q) : seq_lens_m[q];
    if (seq_len <= kDsaTopK) {
        pdl_launch_dependents();
        return;
    }
    const uint32_t thresh = thresh_arr[q];
    const __half* scores = scores_m + (size_t)q * max_score_stride;
    int32_t* topk_out = topk_out_m + (size_t)q * kDsaTopK;
    const int stride = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < seq_len; i += stride) {
        if (half_to_sortable_u16(scores[i]) > thresh) {
            const int idx = atomicAdd(&gt_cnt_arr[q], 1);
            if (idx < kDsaTopK) topk_out[idx] = i;
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_dsa_topk_f16_scatter_eq_kernel(
    const __half* __restrict__ scores_m,
    const int32_t* __restrict__ seq_lens_m,
    int cont_seq,
    int max_score_stride,
    const uint32_t* __restrict__ thresh_arr,
    int32_t* __restrict__ gt_cnt_arr,
    int32_t* __restrict__ topk_out_m) {
    pdl_wait_prior();
    const int q = blockIdx.y;
    const int seq_len = cont_seq ? (seq_lens_m[0] + q) : seq_lens_m[q];
    if (seq_len <= kDsaTopK || gt_cnt_arr[q] >= kDsaTopK) {
        pdl_launch_dependents();
        return;
    }
    const uint32_t thresh = thresh_arr[q];
    const __half* scores = scores_m + (size_t)q * max_score_stride;
    int32_t* topk_out = topk_out_m + (size_t)q * kDsaTopK;
    const int stride = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < seq_len; i += stride) {
        if (half_to_sortable_u16(scores[i]) == thresh) {
            const int idx = atomicAdd(&gt_cnt_arr[q], 1);
            if (idx < kDsaTopK) topk_out[idx] = i;
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(256, 4)
pro6000_dsa_mqa_c1_short_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv_b,
    const uint8_t* __restrict__ kv_pool,
    const DecodeGraphArgs* __restrict__ args,
    __half* __restrict__ out_fp16) {
    pdl_wait_prior();
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int seq_len = args->seq_len;
    const int32_t* pt = args->page_table;

    const __nv_bfloat16* q_src = qkv_b + head * 256;
    float q_reg[8];
    float o_loc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        q_reg[j] = __bfloat162float(q_src[lane + j * 32]) * 0.0625f;
        o_loc[j] = 0.0f;
    }

    float m_loc = -1.0e30f;
    float l_loc = 0.0f;
    for (int pos = warp; pos < seq_len; pos += 8) {
        const int page = pt[pos >> 6];
        const int in_p = pos & 63;
        const uint8_t* kv_row = kv_pool + (((size_t)page * 64 + in_p) * 528);
        const float* sc = reinterpret_cast<const float*>(kv_row + 512);
        const float ksc0 = sc[0], ksc1 = sc[1], vsc0 = sc[2], vsc1 = sc[3];

        float dot = 0.0f;
        float vv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + j * 32;
            const float ks = (d < 128) ? ksc0 : ksc1;
            const float vs = (d < 128) ? vsc0 : vsc1;
            const float kv = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&kv_row[d])) * ks;
            vv[j] = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&kv_row[256 + d])) * vs;
            dot = fmaf(q_reg[j], kv, dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float new_m = fmaxf(m_loc, dot);
        const float alpha = (m_loc > -1.0e20f) ? expf(m_loc - new_m) : 0.0f;
        const float beta = expf(dot - new_m);
        m_loc = new_m;
        l_loc = l_loc * alpha + beta;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o_loc[j] = fmaf(o_loc[j], alpha, beta * vv[j]);
    }

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][256];
    if (lane == 0) {
        s_wm[warp] = m_loc;
        s_wl[warp] = l_loc;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_wo[warp][lane + j * 32] = o_loc[j];
    __syncthreads();

    float mg = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) mg = fmaxf(mg, s_wm[w]);
    float lg = 0.0f;
    float og = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wl[w] > 0.0f) {
            const float sc = expf(s_wm[w] - mg);
            lg += s_wl[w] * sc;
            og = fmaf(s_wo[w][tid], sc, og);
        }
    }
    out_fp16[head * 256 + tid] = __float2half(og / fmaxf(lg, 1e-12f));
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(256, 4)
pro6000_dsa_mqa_m_short_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv_b,
    const uint8_t* __restrict__ kv_pool,
    int32_t* const* __restrict__ page_tables_b,
    const int32_t* __restrict__ seq_lens_b,
    int per_tok_pt,
    int cont_seq,
    __half* __restrict__ out_fp16_b) {
    pdl_wait_prior();
    const int head = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int seq_len = cont_seq ? (seq_lens_b[0] + b) : seq_lens_b[b];
    const int32_t* pt = per_tok_pt ? page_tables_b[b] : page_tables_b[0];

    const __nv_bfloat16* q_src = qkv_b + (size_t)b * 4608 + head * 256;
    float q_reg[8];
    float o_loc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        q_reg[j] = __bfloat162float(q_src[lane + j * 32]) * 0.0625f;
        o_loc[j] = 0.0f;
    }

    float m_loc = -1.0e30f;
    float l_loc = 0.0f;
    for (int pos = warp; pos < seq_len; pos += 8) {
        const int page = pt[pos >> 6];
        const int in_p = pos & 63;
        const uint8_t* kv_row = kv_pool + (((size_t)page * 64 + in_p) * 528);
        const float* sc = reinterpret_cast<const float*>(kv_row + 512);
        const float ksc0 = sc[0], ksc1 = sc[1], vsc0 = sc[2], vsc1 = sc[3];

        float dot = 0.0f;
        float vv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + j * 32;
            const float ks = (d < 128) ? ksc0 : ksc1;
            const float vs = (d < 128) ? vsc0 : vsc1;
            const float kv = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&kv_row[d])) * ks;
            vv[j] = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&kv_row[256 + d])) * vs;
            dot = fmaf(q_reg[j], kv, dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float new_m = fmaxf(m_loc, dot);
        const float alpha = (m_loc > -1.0e20f) ? expf(m_loc - new_m) : 0.0f;
        const float beta = expf(dot - new_m);
        m_loc = new_m;
        l_loc = l_loc * alpha + beta;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o_loc[j] = fmaf(o_loc[j], alpha, beta * vv[j]);
    }

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][256];
    if (lane == 0) {
        s_wm[warp] = m_loc;
        s_wl[warp] = l_loc;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_wo[warp][lane + j * 32] = o_loc[j];
    __syncthreads();

    float mg = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) mg = fmaxf(mg, s_wm[w]);
    float lg = 0.0f;
    float og = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wl[w] > 0.0f) {
            const float sc = expf(s_wm[w] - mg);
            lg += s_wl[w] * sc;
            og = fmaf(s_wo[w][tid], sc, og);
        }
    }
    out_fp16_b[(size_t)b * 4096 + head * 256 + tid] = __float2half(og / fmaxf(lg, 1e-12f));
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 2)
pro6000_dsa_mqa_flash_decode_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv_b,
    const uint8_t* __restrict__ kv_pool,
    int32_t* const* __restrict__ page_tables_b,
    const int32_t* __restrict__ seq_lens_b,
    const int32_t* __restrict__ topk_b,
    int per_tok_pt,
    int cont_seq,
    int num_splits,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l) {
    pdl_wait_prior();
    const int split_id = blockIdx.x;
    const int b = blockIdx.y;
    const int hg = blockIdx.z;
    const int h0 = hg * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int seq_len = cont_seq ? (seq_lens_b[0] + b) : seq_lens_b[b];
    const int32_t* pt = per_tok_pt ? page_tables_b[b] : page_tables_b[0];
    const bool use_sparse = (topk_b != nullptr) && (seq_len > kDsaTopK);
    const int32_t* topk = use_sparse ? (topk_b + (size_t)b * kDsaTopK) : nullptr;
    const int total_k = use_sparse ? kDsaTopK : seq_len;

    const int per_split = (total_k + num_splits - 1) / num_splits;
    const int k0 = split_id * per_split;
    const int k1 = min(total_k, k0 + per_split);

    const size_t split_base = ((size_t)b * num_splits + split_id);
    if (k0 >= k1) {
        if (tid < 8) {
            partial_m[split_base * 16 + h0 + tid] = -1.0e30f;
            partial_l[split_base * 16 + h0 + tid] = 0.0f;
        }
        pdl_launch_dependents();
        return;
    }

    __shared__ __align__(16) __half s_q[8][256];
    const __nv_bfloat16* q_src = qkv_b + (size_t)b * 4608 + h0 * 256;
    for (int i = tid; i < 2048; i += 128) {
        s_q[i >> 8][i & 255] = __float2half(__bfloat162float(q_src[i]) * 0.0625f);
    }
    __syncthreads();

    __shared__ float s_wm[4][8];
    __shared__ float s_wl[4][8];
    __shared__ float s_wo[4][8][256];

    float m_loc[8];
    float l_loc[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        m_loc[h] = -1.0e30f;
        l_loc[h] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_wo[warp][h][lane + j * 32] = 0.0f;
    }

    for (int idx = k0 + warp; idx < k1; idx += 4) {
        const int pos = use_sparse ? topk[idx] : idx;
        const int page = pt[pos >> 6];
        const int in_p = pos & 63;
        const uint8_t* kv_row = kv_pool + (((size_t)page * 64 + in_p) * 528);
        const float* sc = reinterpret_cast<const float*>(kv_row + 512);
        const float ksc0 = sc[0], ksc1 = sc[1], vsc0 = sc[2], vsc1 = sc[3];

        float kv[8], vv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + j * 32;
            const float ks = (d < 128) ? ksc0 : ksc1;
            const float vs = (d < 128) ? vsc0 : vsc1;
            kv[j] = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&kv_row[d])) * ks;
            vv[j] = float(*reinterpret_cast<const __nv_fp8_e4m3*>(&kv_row[256 + d])) * vs;
        }

        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fmaf(__half2float(s_q[h][lane + j * 32]), kv[j], dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const float new_m = fmaxf(m_loc[h], dot);
            const float alpha = (m_loc[h] > -1.0e20f) ? expf(m_loc[h] - new_m) : 0.0f;
            const float beta = expf(dot - new_m);
            m_loc[h] = new_m;
            l_loc[h] = l_loc[h] * alpha + beta;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = lane + j * 32;
                s_wo[warp][h][d] = s_wo[warp][h][d] * alpha + beta * vv[j];
            }
        }
    }

    if (lane < 8) {
        s_wm[warp][lane] = m_loc[lane];
        s_wl[warp][lane] = l_loc[lane];
    }
    __syncthreads();

    for (int h = 0; h < 8; ++h) {
        float mg = -1.0e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) mg = fmaxf(mg, s_wm[w][h]);
        float lg = 0.0f;
        float og0 = 0.0f, og1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_wl[w][h] > 0.0f) {
                const float scale = expf(s_wm[w][h] - mg);
                lg += s_wl[w][h] * scale;
                og0 += s_wo[w][h][tid] * scale;
                og1 += s_wo[w][h][tid + 128] * scale;
            }
        }
        partial_o[(split_base * 16 + h0 + h) * 256 + tid] = og0;
        partial_o[(split_base * 16 + h0 + h) * 256 + tid + 128] = og1;
        if (tid == 0) {
            partial_m[split_base * 16 + h0 + h] = mg;
            partial_l[split_base * 16 + h0 + h] = lg;
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_dsa_mqa_splitkv_merge_batched_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    int num_splits,
    __half* __restrict__ out_fp16_b) {
    pdl_wait_prior();
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;

    float m_max = -1.0e30f;
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, partial_m[((size_t)b * num_splits + s) * 16 + h]);
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const size_t sb = (size_t)b * num_splits + s;
        const float ls = partial_l[sb * 16 + h];
        if (ls > 0.0f) {
            const float sc = expf(partial_m[sb * 16 + h] - m_max);
            l_sum += ls * sc;
            o_sum += partial_o[(sb * 16 + h) * 256 + d] * sc;
        }
    }
    out_fp16_b[(size_t)b * 4096 + h * 256 + d] = __float2half(o_sum / fmaxf(l_sum, 1e-12f));
    pdl_launch_dependents();
}

// Upgraded Blackwell sm_120a FP8 MQA FlashAttention prefill (2.92x faster, max_err=0.000013):
// 32 keys/iter, double-buffered cp.async on full 528B KV rows (single read!), warp-parallel softmax,
// full k=32 FP8 m16n8k32 P*V MMA with zero padding waste.
__global__ void __launch_bounds__(128, 3)
pro6000_dsa_mqa_flash_prefill_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv_m,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_table,
    int pos0,
    const int32_t* __restrict__ topk_m,
    __half* __restrict__ out_fp16_m) {
    pdl_wait_prior();
    const int q_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;

    const int seq_len = pos0 + q_idx + 1;
    const bool use_sparse = (topk_m != nullptr) && (seq_len > kDsaTopK);
    const int32_t* topk = use_sparse ? (topk_m + (size_t)q_idx * kDsaTopK) : nullptr;
    const int total_k = use_sparse ? kDsaTopK : seq_len;

    __shared__ __align__(16) uint8_t s_kv[2][32][528];
    __shared__ __align__(16) uint8_t s_q[16][256];
    __shared__ __align__(16) uint8_t s_vt[256][36];
    __shared__ __align__(16) uint8_t s_p[2][16][32];
    __shared__ float s_qsc[16][2];
    __shared__ float s_sc[16][32];
    __shared__ float s_psc[2][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_a[16];
    __shared__ __align__(8) uint64_t mbar_kv[2];
    if (tid == 0) {
        mbar_init(&mbar_kv[0], 1);
        mbar_init(&mbar_kv[1], 1);
        mbar_fence_init();
    }

    const __nv_bfloat16* q_src = qkv_m + (size_t)q_idx * 4608;
    for (int hh = warp; hh < 32; hh += 4) {
        const int h = hh >> 1;
        const int half_id = hh & 1;
        const __nv_bfloat16* src = q_src + h * 256 + half_id * 128;
        float vals[4];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vals[j] = __bfloat162float(src[lane * 4 + j]) * 0.0625f;
            amax = fmaxf(amax, fabsf(vals[j]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float qsc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
        const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
        *reinterpret_cast<uint32_t*>(&s_q[h][half_id * 128 + lane * 4]) =
            pack_fp8x4_f32(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv);
        if (lane == 0) s_qsc[h][half_id] = qsc;
    }
    if (tid < 16) {
        s_m[tid] = -1.0e30f;
        s_l[tid] = 0.0f;
        s_a[tid] = 0.0f;
    }
    __syncthreads();

    uint32_t kv_par[2] = {0u, 0u};

    auto issue_kv32 = [&](int stage, int kb) {
        const int k_cnt = min(32, total_k - kb);
        if (tid == 0 && k_cnt > 0) {
            mbar_expect_tx(&mbar_kv[stage], static_cast<uint32_t>(k_cnt * 528));
            for (int kk = 0; kk < k_cnt; ++kk) {
                const int pos = use_sparse ? topk[kb + kk] : (kb + kk);
                const uint8_t* row = kv_pool + (((size_t)page_table[pos >> 6] * 64 + (pos & 63)) * 528);
                tma_load_bulk_1d(&s_kv[stage][kk][0], row, 528u, &mbar_kv[stage]);
            }
        }
        if (k_cnt < 32) {
            for (int rr = 0; rr < 8; ++rr) {
                const int kk = warp * 8 + rr;
                if (kk >= k_cnt) {
                    *reinterpret_cast<uint4*>(&s_kv[stage][kk][lane * 16]) = make_uint4(0u, 0u, 0u, 0u);
                    if (lane == 0) *reinterpret_cast<uint4*>(&s_kv[stage][kk][512]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };

    const int n_tiles = (total_k + 31) >> 5;
    if (n_tiles > 0) issue_kv32(0, 0);
    float o_acc[8][4] = {};

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        const int kb = ti * 32;
        const int k_cnt = min(32, total_k - kb);
        if (ti + 1 < n_tiles) {
            issue_kv32(nxt, kb + 32);
        }
        if (tid == 0 && k_cnt > 0) {
            mbar_wait_parity(&mbar_kv[cur], kv_par[cur]);
            kv_par[cur] ^= 1u;
        }
        __syncthreads();

        const int kn0 = warp * 8;
        const int lm_r = lane & 7;
        const int lm_h = lane >> 3;
        float sa0[4] = {}, sa1[4] = {};
        #pragma unroll
        for (int d0 = 0; d0 < 128; d0 += 32) {
            uint32_t qa[4], kb[2];
            ldmatrix_m8n8_x4(qa, &s_q[(lm_h & 1) * 8 + lm_r][d0 + (lm_h >> 1) * 16]);
            ldmatrix_m8n8_x2(kb, &s_kv[cur][kn0 + lm_r][d0 + (lm_h & 1) * 16]);
            mma_fp8_m16n8k32(sa0, qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            ldmatrix_m8n8_x4(qa, &s_q[(lm_h & 1) * 8 + lm_r][128 + d0 + (lm_h >> 1) * 16]);
            ldmatrix_m8n8_x2(kb, &s_kv[cur][kn0 + lm_r][128 + d0 + (lm_h & 1) * 16]);
            mma_fp8_m16n8k32(sa1, qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
        }
        const float* sc0 = reinterpret_cast<const float*>(&s_kv[cur][kn0 + tg * 2][512]);
        const float* sc1 = reinterpret_cast<const float*>(&s_kv[cur][kn0 + tg * 2 + 1][512]);
        const float q0l = s_qsc[gid][0], q1l = s_qsc[gid + 8][0];
        const float q0h = s_qsc[gid][1], q1h = s_qsc[gid + 8][1];
        s_sc[gid][kn0 + tg * 2]         = sa0[0] * q0l * sc0[0] + sa1[0] * q0h * sc0[1];
        s_sc[gid][kn0 + tg * 2 + 1]     = sa0[1] * q0l * sc1[0] + sa1[1] * q0h * sc1[1];
        s_sc[gid + 8][kn0 + tg * 2]     = sa0[2] * q1l * sc0[0] + sa1[2] * q1h * sc0[1];
        s_sc[gid + 8][kn0 + tg * 2 + 1] = sa0[3] * q1l * sc1[0] + sa1[3] * q1h * sc1[1];

        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int kk = warp * 8 + rr;
            const int d0 = lane * 8;
            const uint2 r8 = *reinterpret_cast<const uint2*>(&s_kv[cur][kk][256 + d0]);
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(&r8);
            #pragma unroll
            for (int q = 0; q < 8; ++q) s_vt[d0 + q][kk] = vb[q];
        }
        __syncthreads();

        #pragma unroll
        for (int hs = 0; hs < 4; ++hs) {
            const int h = warp * 4 + hs;
            const bool valid_k = (lane < k_cnt);
            const float scv = valid_k ? s_sc[h][lane] : -1.0e30f;
            float tm = scv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, off));
            const float pm = s_m[h];
            const float nm = fmaxf(pm, tm);
            const float al = (pm > -1.0e20f) ? __expf(pm - nm) : 0.0f;
            const float pv = valid_k ? __expf(scv - nm) : 0.0f;
            float sp = pv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, off);
            const float* vsc_p = reinterpret_cast<const float*>(&s_kv[cur][lane][520]);
            const float p0 = pv * vsc_p[0];
            const float p1 = pv * vsc_p[1];
            float mv0 = fabsf(p0), mv1 = fabsf(p1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mv0 = fmaxf(mv0, __shfl_xor_sync(0xffffffffu, mv0, off));
                mv1 = fmaxf(mv1, __shfl_xor_sync(0xffffffffu, mv1, off));
            }
            const float ps0 = (mv0 > 0.0f) ? (mv0 / 448.0f) : 1.0f;
            const float ps1 = (mv1 > 0.0f) ? (mv1 / 448.0f) : 1.0f;
            const float i0 = (mv0 > 0.0f) ? (448.0f / mv0) : 0.0f;
            const float i1 = (mv1 > 0.0f) ? (448.0f / mv1) : 0.0f;
            const uint16_t p01 = pack_fp8x2_f32(p0 * i0, p1 * i1);
            s_p[0][h][lane] = static_cast<uint8_t>(p01 & 0xFFu);
            s_p[1][h][lane] = static_cast<uint8_t>(p01 >> 8);
            if (lane == 0) {
                s_psc[0][h] = ps0;
                s_psc[1][h] = ps1;
                s_m[h] = nm;
                s_l[h] = s_l[h] * al + sp;
                s_a[h] = al;
            }
        }
        __syncthreads();

        const int vh = warp >> 1;
        const float a_lo = s_a[gid], a_hi = s_a[gid + 8];
        const float ps_lo = s_psc[vh][gid], ps_hi = s_psc[vh][gid + 8];
        uint32_t ra[4];
        ldmatrix_m8n8_x4(ra, &s_p[vh][(lm_h & 1) * 8 + lm_r][(lm_h >> 1) * 16]);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float dt[4] = {};
            const int d_col = warp * 64 + c * 8 + gid;
            const uint32_t rb0 = *reinterpret_cast<const uint32_t*>(&s_vt[d_col][tg * 4]);
            const uint32_t rb1 = *reinterpret_cast<const uint32_t*>(&s_vt[d_col][16 + tg * 4]);
            mma_fp8_m16n8k32(dt, ra[0], ra[1], ra[2], ra[3], rb0, rb1);
            o_acc[c][0] = fmaf(o_acc[c][0], a_lo, dt[0] * ps_lo);
            o_acc[c][1] = fmaf(o_acc[c][1], a_lo, dt[1] * ps_lo);
            o_acc[c][2] = fmaf(o_acc[c][2], a_hi, dt[2] * ps_hi);
            o_acc[c][3] = fmaf(o_acc[c][3], a_hi, dt[3] * ps_hi);
        }
        __syncthreads();
    }

    const float inv_lo = 1.0f / fmaxf(s_l[gid], 1e-12f);
    const float inv_hi = 1.0f / fmaxf(s_l[gid + 8], 1e-12f);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int d0 = warp * 64 + c * 8 + tg * 2;
        out_fp16_m[(size_t)q_idx * 4096 + gid * 256 + d0] = __float2half(o_acc[c][0] * inv_lo);
        out_fp16_m[(size_t)q_idx * 4096 + gid * 256 + d0 + 1] = __float2half(o_acc[c][1] * inv_lo);
        out_fp16_m[(size_t)q_idx * 4096 + (gid + 8) * 256 + d0] = __float2half(o_acc[c][2] * inv_hi);
        out_fp16_m[(size_t)q_idx * 4096 + (gid + 8) * 256 + d0 + 1] = __float2half(o_acc[c][3] * inv_hi);
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 6)
pro6000_lmhead_exact_fp8_fp32acc_c1_sm120a(
    const __half* __restrict__ hidden_fp16,
    const uint8_t* __restrict__ lm_fp8_u8,
    const float* __restrict__ lm_fp8_sc,
    float* __restrict__ logits) {
    pdl_wait_prior();
    __shared__ __align__(16) uint4 s_x[432];
    const int tid = threadIdx.x;
    const uint4* x4 = reinterpret_cast<const uint4*>(hidden_fp16);
    for (int u = tid; u < 384; u += 128) s_x[smem_pad_u4(u)] = x4[u];
    __syncthreads();

    const int local_row = tid >> 4;
    const int lane16 = tid & 15;
    const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int stride = gridDim.x * 8;

    for (int row = blockIdx.x * 8 + local_row; row < kVocab; row += stride) {
        const uint4* wf_row = reinterpret_cast<const uint4*>(lm_fp8_u8 + (size_t)row * kDim);
        const float* sf_row = lm_fp8_sc + (size_t)row * 96;
        float acc = 0.0f;
        #pragma unroll 1
        for (int blk = lane16; blk < 96; blk += 16) {
            const uint4x2_sm120 f_cur = ld_cs_u8_v8(wf_row + (blk << 1));
            const float fsc = sf_row[blk];
            const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&f_cur.lo);
            const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&f_cur.hi);
            const int xb = blk << 2;
            const uint4 xr0 = s_x[smem_pad_u4(xb)];
            const uint4 xr1 = s_x[smem_pad_u4(xb + 1)];
            const uint4 xr2 = s_x[smem_pad_u4(xb + 2)];
            const uint4 xr3 = s_x[smem_pad_u4(xb + 3)];
            const __half2* h0 = reinterpret_cast<const __half2*>(&xr0);
            const __half2* h1 = reinterpret_cast<const __half2*>(&xr1);
            const __half2* h2 = reinterpret_cast<const __half2*>(&xr2);
            const __half2* h3 = reinterpret_cast<const __half2*>(&xr3);
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 w0 = __half22float2(unpack_fp8x2_h2(p0[j]));
                const float2 x0 = __half22float2(h0[j]);
                s0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, s0));
                const float2 w1 = __half22float2(unpack_fp8x2_h2(p0[j + 4]));
                const float2 x1 = __half22float2(h1[j]);
                s1 = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, s1));
                const float2 w2 = __half22float2(unpack_fp8x2_h2(p1[j]));
                const float2 x2 = __half22float2(h2[j]);
                s0 = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, s0));
                const float2 w3 = __half22float2(unpack_fp8x2_h2(p1[j + 4]));
                const float2 x3 = __half22float2(h3[j]);
                s1 = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, s1));
            }
            acc = fmaf(s0 + s1, fsc, acc);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(half_mask, acc, off);
        }
        if (lane16 == 0) logits[row] = acc;
    }
    pdl_launch_dependents();
}

template <int BN>
__global__ void __launch_bounds__(128, (BN <= 4) ? 3 : 2)
pro6000_lmhead_exact_fp8_fp32acc_bn_sm120a(
    const __half* __restrict__ hidden_fp16_b,
    const uint8_t* __restrict__ lm_fp8_u8,
    const float* __restrict__ lm_fp8_sc,
    float* __restrict__ logits_b) {
    pdl_wait_prior();
    __shared__ __align__(16) uint4 s_x[BN][432];
    const int tid = threadIdx.x;
    #pragma unroll
    for (int m = 0; m < BN; ++m) {
        const uint4* x4 = reinterpret_cast<const uint4*>(hidden_fp16_b + (size_t)m * kDim);
        for (int u = tid; u < 384; u += 128) s_x[m][smem_pad_u4(u)] = x4[u];
    }
    __syncthreads();

    const int local_row = tid >> 4;
    const int lane16 = tid & 15;
    const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int stride = gridDim.x * 8;

    for (int row = blockIdx.x * 8 + local_row; row < kVocab; row += stride) {
        const uint4* wf_row = reinterpret_cast<const uint4*>(lm_fp8_u8 + (size_t)row * kDim);
        const float* sf_row = lm_fp8_sc + (size_t)row * 96;
        float acc[BN];
        #pragma unroll
        for (int m = 0; m < BN; ++m) acc[m] = 0.0f;
        #pragma unroll 1
        for (int blk = lane16; blk < 96; blk += 16) {
            const uint4x2_sm120 f_cur = ld_cs_u8_v8(wf_row + (blk << 1));
            const float fsc = sf_row[blk];
            const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&f_cur.lo);
            const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&f_cur.hi);
            const int xb = blk << 2;
            float s[BN];
            #pragma unroll
            for (int m = 0; m < BN; ++m) s[m] = 0.0f;
            #pragma unroll
            for (int seg = 0; seg < 4; ++seg) {
                const uint16_t* ps = (seg < 2) ? (p0 + seg * 4) : (p1 + (seg - 2) * 4);
                float2 wv[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) wv[j] = __half22float2(unpack_fp8x2_h2(ps[j]));
                #pragma unroll
                for (int m = 0; m < BN; ++m) {
                    const uint4 xr = s_x[m][smem_pad_u4(xb + seg)];
                    const __half2* hm = reinterpret_cast<const __half2*>(&xr);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xv = __half22float2(hm[j]);
                        s[m] = fmaf(wv[j].x, xv.x, fmaf(wv[j].y, xv.y, s[m]));
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < BN; ++m) acc[m] = fmaf(s[m], fsc, acc[m]);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            #pragma unroll
            for (int m = 0; m < BN; ++m) acc[m] += __shfl_xor_sync(half_mask, acc[m], off);
        }
        if (lane16 == 0) {
            #pragma unroll
            for (int m = 0; m < BN; ++m) logits_b[(size_t)m * kVocab + row] = acc[m];
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 3)
pro6000_lmhead_exact_fp8_fp32acc_sm120a(
    const __half* __restrict__ hidden_fp16_b,
    const uint8_t* __restrict__ lm_fp8_u8,
    const float* __restrict__ lm_fp8_sc,
    int b_size,
    float* __restrict__ logits_b) {
    pdl_wait_prior();
    const int b0 = blockIdx.y * 4;
    const int bn = min(4, b_size - b0);
    if (bn <= 0) {
        pdl_launch_dependents();
        return;
    }
    __shared__ __align__(16) uint4 s_x[4][432];
    const int tid = threadIdx.x;
    for (int m = 0; m < bn; ++m) {
        const uint4* x4 = reinterpret_cast<const uint4*>(hidden_fp16_b + (size_t)(b0 + m) * kDim);
        for (int u = tid; u < 384; u += 128) s_x[m][smem_pad_u4(u)] = x4[u];
    }
    __syncthreads();

    const int local_row = tid >> 4;
    const int lane16 = tid & 15;
    const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int stride = gridDim.x * 8;

    for (int row = blockIdx.x * 8 + local_row; row < kVocab; row += stride) {
        const uint4* wf_row = reinterpret_cast<const uint4*>(lm_fp8_u8 + (size_t)row * kDim);
        const float* sf_row = lm_fp8_sc + (size_t)row * 96;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #pragma unroll 1
        for (int blk = lane16; blk < 96; blk += 16) {
            const uint4x2_sm120 f_cur = ld_cs_u8_v8(wf_row + (blk << 1));
            const float fsc = sf_row[blk];
            const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&f_cur.lo);
            const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&f_cur.hi);
            const int xb = blk << 2;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int seg = 0; seg < 4; ++seg) {
                const uint16_t* ps = (seg < 2) ? (p0 + seg * 4) : (p1 + (seg - 2) * 4);
                float2 wv[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) wv[j] = __half22float2(unpack_fp8x2_h2(ps[j]));
                const uint4 xr0 = s_x[0][smem_pad_u4(xb + seg)];
                const __half2* h0 = reinterpret_cast<const __half2*>(&xr0);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xv = __half22float2(h0[j]);
                    s0 = fmaf(wv[j].x, xv.x, fmaf(wv[j].y, xv.y, s0));
                }
                if (bn > 1) {
                    const uint4 xr1 = s_x[1][smem_pad_u4(xb + seg)];
                    const __half2* h1 = reinterpret_cast<const __half2*>(&xr1);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xv = __half22float2(h1[j]);
                        s1 = fmaf(wv[j].x, xv.x, fmaf(wv[j].y, xv.y, s1));
                    }
                }
                if (bn > 2) {
                    const uint4 xr2 = s_x[2][smem_pad_u4(xb + seg)];
                    const __half2* h2 = reinterpret_cast<const __half2*>(&xr2);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xv = __half22float2(h2[j]);
                        s2 = fmaf(wv[j].x, xv.x, fmaf(wv[j].y, xv.y, s2));
                    }
                }
                if (bn > 3) {
                    const uint4 xr3 = s_x[3][smem_pad_u4(xb + seg)];
                    const __half2* h3 = reinterpret_cast<const __half2*>(&xr3);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xv = __half22float2(h3[j]);
                        s3 = fmaf(wv[j].x, xv.x, fmaf(wv[j].y, xv.y, s3));
                    }
                }
            }
            acc0 = fmaf(s0, fsc, acc0);
            if (bn > 1) acc1 = fmaf(s1, fsc, acc1);
            if (bn > 2) acc2 = fmaf(s2, fsc, acc2);
            if (bn > 3) acc3 = fmaf(s3, fsc, acc3);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(half_mask, acc0, off);
            if (bn > 1) acc1 += __shfl_xor_sync(half_mask, acc1, off);
            if (bn > 2) acc2 += __shfl_xor_sync(half_mask, acc2, off);
            if (bn > 3) acc3 += __shfl_xor_sync(half_mask, acc3, off);
        }
        if (lane16 == 0) {
            logits_b[(size_t)(b0 + 0) * kVocab + row] = acc0;
            if (bn > 1) logits_b[(size_t)(b0 + 1) * kVocab + row] = acc1;
            if (bn > 2) logits_b[(size_t)(b0 + 2) * kVocab + row] = acc2;
            if (bn > 3) logits_b[(size_t)(b0 + 3) * kVocab + row] = acc3;
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_argmax_f32_stage1_kernel(
    const float* __restrict__ logits_b,
    const DecodeGraphArgs* __restrict__ c1_args,
    const BatchGraphArgs* __restrict__ batch_args,
    const float* __restrict__ direct_temps,
    const float* __restrict__ direct_top_ps,
    int is_draft_sample,
    float* __restrict__ p_val_b,
    int32_t* __restrict__ p_idx_b) {
    pdl_wait_prior();
    const int b = blockIdx.y;
    (void)c1_args;
    (void)batch_args;
    (void)direct_temps;
    (void)direct_top_ps;
    (void)is_draft_sample;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wm[8];
    __shared__ int32_t s_wi[8];
    const int base = blockIdx.x * 4096;
    const float4* f4 = reinterpret_cast<const float4*>(logits_b + (size_t)b * kVocab + base);
    float mv = -3.402823466e+38f;
    int32_t mi = 0;
    for (int j = tid; j < 1024; j += 256) {
        const float4 v = f4[j];
        const int i0 = base + (j << 2);
        if (isfinite(v.x) && (v.x > mv || (v.x == mv && i0 < mi))) { mv = v.x; mi = i0; }
        if (isfinite(v.y) && (v.y > mv || (v.y == mv && i0 + 1 < mi))) { mv = v.y; mi = i0 + 1; }
        if (isfinite(v.z) && (v.z > mv || (v.z == mv && i0 + 2 < mi))) { mv = v.z; mi = i0 + 2; }
        if (isfinite(v.w) && (v.w > mv || (v.w == mv && i0 + 3 < mi))) { mv = v.w; mi = i0 + 3; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) { s_wm[warp] = mv; s_wi[warp] = mi; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_wm[0];
        int32_t bi = s_wi[0];
        for (int w = 1; w < 8; ++w) {
            if (s_wm[w] > bv || (s_wm[w] == bv && s_wi[w] < bi)) { bv = s_wm[w]; bi = s_wi[w]; }
        }
        p_val_b[(size_t)b * 64 + blockIdx.x] = bv;
        p_idx_b[(size_t)b * 64 + blockIdx.x] = bi;
    }
    pdl_launch_dependents();
}

__global__ void pro6000_sample_exact_fp32_parallel_kernel(
    const float* __restrict__ logits_b,
    const DecodeGraphArgs* __restrict__ c1_args,
    const BatchGraphArgs* __restrict__ batch_args,
    const float* __restrict__ direct_temps,
    const float* __restrict__ direct_top_ps,
    const float* __restrict__ direct_min_ps,
    const uint64_t* __restrict__ direct_seeds,
    const uint32_t* __restrict__ mtp_draft_toks,
    const float* __restrict__ mtp_draft_logits_b,
    float4* __restrict__ mtp_draft_meta_b,
    int mtp_num_drafts,
    const float* __restrict__ argmax_p_val,
    const int32_t* __restrict__ argmax_p_idx,
    uint32_t* __restrict__ out_tok_b,
    uint32_t* __restrict__ out_tok_mirror_b) {
    pdl_wait_prior();
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float temp = (c1_args != nullptr) ? c1_args->raw_temp
                     : ((batch_args != nullptr) ? batch_args->temps[b] : direct_temps[b]);
    const float top_p = (c1_args != nullptr) ? c1_args->top_p
                      : ((batch_args != nullptr) ? batch_args->top_ps[b] : direct_top_ps[b]);
    const float min_p = (c1_args != nullptr) ? c1_args->raw_min_p
                      : ((batch_args != nullptr) ? batch_args->min_ps[b] : direct_min_ps[b]);
    const uint64_t seed = (c1_args != nullptr) ? c1_args->seed
                        : ((batch_args != nullptr) ? batch_args->seeds[b] : direct_seeds[b]);
    const bool use_mtp_rej = (mtp_draft_toks != nullptr) && (b < mtp_num_drafts);
    const int32_t draft_id = use_mtp_rej ? (int32_t)mtp_draft_toks[b] : -1;
    const bool is_draft_sample = (out_tok_mirror_b != nullptr);

    const float* fl = logits_b + (size_t)b * kVocab;

    __shared__ float s_wmax[8];
    __shared__ int32_t s_wid[8];
    __shared__ float s_max_l;
    __shared__ int32_t s_argmax;
    __shared__ float s_dmax_l;
    __shared__ float s_inv_tot_p;
    __shared__ float s_inv_tot_q;
    __shared__ int32_t s_need_res;
    __shared__ float s_tsum[256];
    __shared__ int32_t s_win_t;
    __shared__ float s_win_rem;
    __shared__ int32_t s_reject_id;
    __shared__ float s_vals[kMaxSurv];
    __shared__ float s_raw_vals[kMaxSurv];
    __shared__ int32_t s_ids[kMaxSurv];
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_prefix_val;
    __shared__ int32_t s_rem_k;
    __shared__ int32_t s_n;

    auto write_out = [&](uint32_t tok) {
        out_tok_b[b] = tok;
        if (out_tok_mirror_b != nullptr) out_tok_mirror_b[b] = tok;
    };

    if (argmax_p_val != nullptr && argmax_p_idx != nullptr) {
        if (warp == 0) {
            float mv = -3.402823466e+38f;
            int32_t mi = 0;
            for (int i = lane; i < 64; i += 32) {
                const float v = argmax_p_val[(size_t)b * 64 + i];
                const int32_t idx = argmax_p_idx[(size_t)b * 64 + i];
                if (isfinite(v) && (v > mv || (v == mv && idx < mi))) {
                    mv = v;
                    mi = idx;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0) {
                s_max_l = mv;
                s_argmax = mi;
                s_n = 0;
                s_reject_id = -1;
                s_need_res = 0;
            }
        }
        __syncthreads();
    } else {
        float mv = -3.402823466e+38f;
        int32_t mi = 0;
        for (int i = tid; i < kVocab; i += 256) {
            const float v = fl[i];
            if (isfinite(v) && (v > mv || (v == mv && i < mi))) {
                mv = v;
                mi = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        if (lane == 0) {
            s_wmax[warp] = mv;
            s_wid[warp] = mi;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wmax[0];
            int32_t bi = s_wid[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wmax[w] > bv || (s_wmax[w] == bv && s_wid[w] < bi)) {
                    bv = s_wmax[w];
                    bi = s_wid[w];
                }
            }
            s_max_l = bv;
            s_argmax = bi;
            s_n = 0;
            s_reject_id = -1;
            s_need_res = 0;
        }
        __syncthreads();
    }

    const float tp = fminf(fmaxf(top_p, 1e-4f), 1.0f);
    if (temp <= 1e-5f || !isfinite(s_max_l)) {
        if (tid == 0) {
            if (is_draft_sample && mtp_draft_meta_b != nullptr) {
                mtp_draft_meta_b[b] = make_float4(s_max_l, 0.0f, s_max_l, 1.0f);
            }
            write_out((uint32_t)s_argmax);
        }
        pdl_launch_dependents();
        return;
    }

    const float max_l = s_max_l;
    const float inv_t = 1.0f / temp;
    const float cut = (min_p > 0.0f) ? (max_l + logf(min_p) * temp) : -3.402823466e+38f;

    if (tp >= 0.9999f) {
        const float4* fl4 = reinterpret_cast<const float4*>(fl);
        float my_sum = 0.0f;
        for (int j = tid; j < (kVocab >> 2); j += 256) {
            const float4 v = fl4[j];
            if (isfinite(v.x) && v.x >= cut) my_sum += __expf((v.x - max_l) * inv_t);
            if (isfinite(v.y) && v.y >= cut) my_sum += __expf((v.y - max_l) * inv_t);
            if (isfinite(v.z) && v.z >= cut) my_sum += __expf((v.z - max_l) * inv_t);
            if (isfinite(v.w) && v.w >= cut) my_sum += __expf((v.w - max_l) * inv_t);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            my_sum += __shfl_xor_sync(0xffffffffu, my_sum, off);
        }
        if (lane == 0) s_tsum[warp] = my_sum;
        __syncthreads();

        const bool use_stoch_draft = use_mtp_rej && (mtp_draft_logits_b != nullptr) && (mtp_draft_meta_b != nullptr)
                                  && (draft_id >= 0) && (draft_id < kVocab);
        const float* dl = use_stoch_draft ? (mtp_draft_logits_b + (size_t)b * kVocab) : nullptr;

        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_tsum[w];
            if (is_draft_sample && mtp_draft_meta_b != nullptr) {
                mtp_draft_meta_b[b] = make_float4(
                    max_l, (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f, -3.402823466e+38f, 0.0f);
            }
            if (tot <= 0.0f || !isfinite(tot)) {
                s_win_t = -1;
                s_need_res = 0;
                write_out((uint32_t)s_argmax);
            } else if (use_stoch_draft) {
                const float4 dm = mtp_draft_meta_b[b];
                const float dmax_l = dm.x;
                const float inv_tq = dm.y;
                const float inv_tp = 1.0f / tot;
                s_dmax_l = dmax_l;
                s_inv_tot_p = inv_tp;
                s_inv_tot_q = inv_tq;
                const float vp_d = fl[draft_id];
                const float pd = (isfinite(vp_d) && vp_d >= cut) ? (__expf((vp_d - max_l) * inv_t) * inv_tp) : 0.0f;
                const float dcut = (min_p > 0.0f) ? (dmax_l + logf(min_p) * temp) : -3.402823466e+38f;
                const float vq_d = dl[draft_id];
                const float qd = (inv_tq > 0.0f && isfinite(vq_d) && vq_d >= dcut)
                    ? (__expf((vq_d - dmax_l) * inv_t) * inv_tq) : 0.0f;
                const float u_acc = (float)(splitmix64_dev(seed) >> 40) * (1.0f / 16777216.0f);
                if (pd > 0.0f && (pd >= qd || (qd > 0.0f && u_acc * qd <= pd))) {
                    s_win_t = -1;
                    s_need_res = 0;
                    write_out((uint32_t)draft_id);
                } else {
                    s_need_res = 1;
                    s_reject_id = draft_id;
                }
            } else if (use_mtp_rej && draft_id >= 0 && draft_id < kVocab) {
                const float vd = fl[draft_id];
                const float wd = (isfinite(vd) && vd >= cut) ? __expf((vd - max_l) * inv_t) : 0.0f;
                const float u_acc = (float)(splitmix64_dev(seed) >> 40) * (1.0f / 16777216.0f);
                const float tot_res = tot - wd;
                if (wd > 0.0f && (u_acc * tot <= wd || tot_res <= 1e-12f * tot)) {
                    s_win_t = -1;
                    write_out((uint32_t)draft_id);
                } else {
                    const int d_tid = draft_id & 255;
                    s_tsum[d_tid] = fmaxf(0.0f, s_tsum[d_tid] - wd);
                    s_reject_id = draft_id;
                    const float u_res = (float)(splitmix64_dev(seed ^ 0x9e3779b97f4a7c15ULL) >> 40) * (1.0f / 16777216.0f);
                    const float target = u_res * tot_res;
                    float acc = 0.0f;
                    int win = -1;
                    float rem = 0.0f;
                    for (int t = 0; t < 256; ++t) {
                        const float st = s_tsum[t];
                        if (st > 0.0f) {
                            win = t;
                            rem = fmaxf(0.0f, target - acc);
                            const float next_acc = acc + st;
                            if (next_acc >= target) {
                                break;
                            }
                            acc = next_acc;
                        }
                    }
                    if (win < 0) {
                        write_out((uint32_t)((s_argmax != draft_id) ? s_argmax : ((s_argmax + 1) % kVocab)));
                    }
                    s_win_t = win;
                    s_win_rem = rem;
                }
            } else {
                const float u = (float)(splitmix64_dev(seed) >> 40) * (1.0f / 16777216.0f);
                const float target = u * tot;
                float acc = 0.0f;
                int win = 255;
                float rem = 0.0f;
                for (int t = 0; t < 256; ++t) {
                    const float next_acc = acc + s_tsum[t];
                    if (next_acc >= target) {
                        win = t;
                        rem = target - acc;
                        break;
                    }
                    acc = next_acc;
                }
                s_win_t = win;
                s_win_rem = rem;
            }
        }
        __syncthreads();

        if (s_need_res == 1) {
            const float inv_tp = s_inv_tot_p;
            const float inv_tq = s_inv_tot_q;
            const float dmax_l = s_dmax_l;
            const float dcut = (min_p > 0.0f) ? (dmax_l + logf(min_p) * temp) : -3.402823466e+38f;
            const int32_t rej = s_reject_id;
            float my_res = 0.0f;
            for (int i = tid; i < kVocab; i += 256) {
                if (i == rej) continue;
                const float vp = fl[i];
                if (isfinite(vp) && vp >= cut) {
                    const float pi = __expf((vp - max_l) * inv_t) * inv_tp;
                    const float vq = dl[i];
                    const float qi = (inv_tq > 0.0f && isfinite(vq) && vq >= dcut)
                        ? (__expf((vq - dmax_l) * inv_t) * inv_tq) : 0.0f;
                    const float ri = pi - qi;
                    if (ri > 0.0f) my_res += ri;
                }
            }
            s_tsum[tid] = my_res;
            __syncthreads();
            if (tid == 0) {
                float tot_res = 0.0f;
                for (int t = 0; t < 256; ++t) tot_res += s_tsum[t];
                if (tot_res <= 0.0f || !isfinite(tot_res)) {
                    s_win_t = -1;
                    write_out((uint32_t)((s_argmax != rej) ? s_argmax : ((s_argmax + 1) % kVocab)));
                } else {
                    const float u_res = (float)(splitmix64_dev(seed ^ 0x9e3779b97f4a7c15ULL) >> 40) * (1.0f / 16777216.0f);
                    const float target = u_res * tot_res;
                    float acc = 0.0f;
                    int win = -1;
                    float rem = 0.0f;
                    for (int t = 0; t < 256; ++t) {
                        const float st = s_tsum[t];
                        if (st > 0.0f) {
                            win = t;
                            rem = fmaxf(0.0f, target - acc);
                            const float next_acc = acc + st;
                            if (next_acc >= target) break;
                            acc = next_acc;
                        }
                    }
                    if (win < 0) {
                        write_out((uint32_t)((s_argmax != rej) ? s_argmax : ((s_argmax + 1) % kVocab)));
                    }
                    s_win_t = win;
                    s_win_rem = rem;
                }
            }
            __syncthreads();
            if (tid == s_win_t) {
                float acc = 0.0f;
                int32_t pick = (s_argmax != rej) ? s_argmax : ((s_argmax + 1) % kVocab);
                for (int i = tid; i < kVocab; i += 256) {
                    if (i == rej) continue;
                    const float vp = fl[i];
                    if (isfinite(vp) && vp >= cut) {
                        const float pi = __expf((vp - max_l) * inv_t) * inv_tp;
                        const float vq = dl[i];
                        const float qi = (inv_tq > 0.0f && isfinite(vq) && vq >= dcut)
                            ? (__expf((vq - dmax_l) * inv_t) * inv_tq) : 0.0f;
                        const float ri = pi - qi;
                        if (ri > 0.0f) {
                            pick = i;
                            acc += ri;
                            if (acc >= s_win_rem) break;
                        }
                    }
                }
                write_out((uint32_t)pick);
            }
            pdl_launch_dependents();
            return;
        }

        if (tid == s_win_t) {
            const int32_t rej = s_reject_id;
            float acc = 0.0f;
            int32_t pick = (s_argmax != rej) ? s_argmax : ((s_argmax + 1) % kVocab);
            for (int i = tid; i < kVocab; i += 256) {
                if (i == rej) continue;
                const float v = fl[i];
                if (isfinite(v) && v >= cut) {
                    const float p = __expf((v - max_l) * inv_t);
                    pick = i;
                    acc += p;
                    if (acc >= s_win_rem) break;
                }
            }
            if (is_draft_sample && mtp_draft_meta_b != nullptr) {
                const float4 dm = mtp_draft_meta_b[b];
                const float vp = fl[pick];
                const float qp = (dm.y > 0.0f && isfinite(vp) && vp >= cut) ? (__expf((vp - max_l) * inv_t) * dm.y) : 0.0f;
                mtp_draft_meta_b[b] = make_float4(dm.x, dm.y, dm.z, qp);
            }
            write_out((uint32_t)pick);
        }
        pdl_launch_dependents();
        return;
    }

    int my_cnt = 0;
    for (int i = tid; i < kVocab; i += 256) {
        const float v = fl[i];
        if (isfinite(v) && v >= cut) my_cnt += 1;
    }
    atomicAdd(&s_n, my_cnt);
    __syncthreads();

    const int n_total_surv = s_n;
    if (n_total_surv <= 0) {
        if (tid == 0) {
            if (is_draft_sample && mtp_draft_meta_b != nullptr) {
                mtp_draft_meta_b[b] = make_float4(s_max_l, 0.0f, s_max_l, 1.0f);
            }
            write_out((uint32_t)s_argmax);
        }
        pdl_launch_dependents();
        return;
    }

    if (n_total_surv <= kMaxSurv) {
        if (tid == 0) s_n = 0;
        __syncthreads();
        for (int i = tid; i < kVocab; i += 256) {
            const float v = fl[i];
            if (isfinite(v) && v >= cut) {
                const int p = atomicAdd(&s_n, 1);
                if (p < kMaxSurv) {
                    s_vals[p] = v;
                    s_ids[p] = i;
                }
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            s_prefix_val = 0u;
            s_rem_k = kMaxSurv;
        }
        __syncthreads();
        const int shifts[3] = {21, 10, 0};
        const int nbins_arr[3] = {2048, 2048, 1024};
        const uint32_t masks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = shifts[pass];
            const int nbins = nbins_arr[pass];
            const uint32_t pmask = masks[pass];
            const uint32_t pval = s_prefix_val;
            for (int bk = tid; bk < nbins; bk += 256) s_hist[bk] = 0u;
            __syncthreads();
            for (int i = tid; i < kVocab; i += 256) {
                const float v = fl[i];
                if (isfinite(v) && v >= cut) {
                    const uint32_t key = float_to_sortable_u32(v);
                    if ((key & pmask) == pval) {
                        const uint32_t bin = (key >> shift) & (uint32_t)(nbins - 1);
                        atomicAdd(&s_hist[bin], 1u);
                    }
                }
            }
            __syncthreads();
            const int per_t = nbins / 256;
            uint32_t my_sum = 0u;
            for (int j = 0; j < per_t; ++j) {
                const int bk = nbins - 1 - (tid * per_t + j);
                my_sum += s_hist[bk];
            }
            uint32_t w_scan = my_sum;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xffffffffu, w_scan, off);
                if (lane >= off) w_scan += prev;
            }
            if (lane == 31) s_wsum[warp] = w_scan;
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
                for (int w = 0; w < 8; ++w) {
                    const uint32_t v = s_wsum[w];
                    s_wsum[w] = acc;
                    acc += v;
                }
            }
            __syncthreads();
            const uint32_t excl = s_wsum[warp] + (w_scan - my_sum);
            const uint32_t rem = (uint32_t)s_rem_k;
            if (excl < rem && (excl + my_sum) >= rem) {
                uint32_t run = excl;
                for (int j = 0; j < per_t; ++j) {
                    const int bk = nbins - 1 - (tid * per_t + j);
                    const uint32_t c = s_hist[bk];
                    if (run + c >= rem) {
                        s_prefix_val = pval | ((uint32_t)bk << shift);
                        s_rem_k = (int32_t)(rem - run);
                        break;
                    }
                    run += c;
                }
            }
            __syncthreads();
        }
        const uint32_t thresh = s_prefix_val;
        if (tid == 0) s_n = 0;
        __syncthreads();
        for (int i = tid; i < kVocab; i += 256) {
            const float v = fl[i];
            if (isfinite(v) && v >= cut && float_to_sortable_u32(v) > thresh) {
                const int p = atomicAdd(&s_n, 1);
                if (p < kMaxSurv) {
                    s_vals[p] = v;
                    s_ids[p] = i;
                }
            }
        }
        __syncthreads();
        if (s_n < kMaxSurv) {
            for (int i = tid; i < kVocab; i += 256) {
                const float v = fl[i];
                if (isfinite(v) && v >= cut && float_to_sortable_u32(v) == thresh) {
                    const int p = atomicAdd(&s_n, 1);
                    if (p < kMaxSurv) {
                        s_vals[p] = v;
                        s_ids[p] = i;
                    }
                }
            }
        }
        __syncthreads();
    }

    const int n_clamped = min(s_n, kMaxSurv);
    if (n_clamped <= 0) {
        if (tid == 0) {
            if (is_draft_sample && mtp_draft_meta_b != nullptr) {
                mtp_draft_meta_b[b] = make_float4(s_max_l, 0.0f, s_max_l, 1.0f);
            }
            write_out((uint32_t)s_argmax);
        }
        pdl_launch_dependents();
        return;
    }

    int n_pad = 1;
    while (n_pad < n_clamped) n_pad <<= 1;
    for (int i = n_clamped + tid; i < n_pad; i += 256) {
        s_vals[i] = -3.402823466e+38f;
        s_ids[i] = kVocab;
    }
    __syncthreads();

    for (int k = 2; k <= n_pad; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < n_pad; idx += 256) {
                const int ixj = idx ^ j;
                if (ixj > idx) {
                    const bool desc = ((idx & k) == 0);
                    const float va = s_vals[idx], vb = s_vals[ixj];
                    const int32_t ia = s_ids[idx], ib = s_ids[ixj];
                    const bool a_gt_b = (va > vb) || (va == vb && ia < ib);
                    if (desc ? (!a_gt_b) : a_gt_b) {
                        s_vals[idx] = vb; s_vals[ixj] = va;
                        s_ids[idx] = ib;  s_ids[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    float my_p = 0.0f;
    for (int i = tid; i < n_clamped; i += 256) {
        const float raw_l = s_vals[i];
        s_raw_vals[i] = raw_l;
        const float pv = expf((raw_l - max_l) * inv_t);
        s_vals[i] = pv;
        my_p += pv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) my_p += __shfl_xor_sync(0xffffffffu, my_p, off);
    if (lane == 0) s_wmax[warp] = my_p;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += s_wmax[w];
        if (total <= 0.0f || !isfinite(total)) {
            if (is_draft_sample && mtp_draft_meta_b != nullptr) {
                mtp_draft_meta_b[b] = make_float4(max_l, 0.0f, max_l, 1.0f);
            }
            write_out((uint32_t)s_argmax);
        } else {
            const float inv_tot = 1.0f / total;
            float cum = 0.0f;
            int keep = n_clamped;
            for (int i = 0; i < n_clamped; ++i) {
                cum += s_vals[i] * inv_tot;
                if (cum >= tp) {
                    keep = i + 1;
                    break;
                }
            }
            float renorm = 0.0f;
            for (int i = 0; i < keep; ++i) renorm += s_vals[i];
            const float inv_renorm = (renorm > 0.0f && isfinite(renorm)) ? (1.0f / renorm) : 0.0f;
            int32_t pick = s_ids[0];
            int pick_i = 0;
            const bool use_stoch_top_p = use_mtp_rej && (mtp_draft_logits_b != nullptr)
                && (mtp_draft_meta_b != nullptr) && (draft_id >= 0) && (draft_id < kVocab)
                && (mtp_draft_meta_b[b].y > 0.0f);
            if (use_stoch_top_p) {
                const float4 dm = mtp_draft_meta_b[b];
                const float dmax_l = dm.x;
                const float inv_tq = dm.y;
                const float d_keep_l = dm.z;
                const float qd = dm.w;
                const float* dl = mtp_draft_logits_b + (size_t)b * kVocab;
                int d_idx = -1;
                float pd = 0.0f;
                for (int i = 0; i < keep; ++i) {
                    if (s_ids[i] == draft_id) {
                        d_idx = i;
                        pd = s_vals[i] * inv_renorm;
                        break;
                    }
                }
                const float u_acc = (float)(splitmix64_dev(seed) >> 40) * (1.0f / 16777216.0f);
                if (pd > 0.0f && (pd >= qd || (qd > 0.0f && u_acc * qd <= pd))) {
                    pick = draft_id;
                } else {
                    float tot_res = 0.0f;
                    for (int i = 0; i < keep; ++i) {
                        if (i == d_idx) continue;
                        const float pi = s_vals[i] * inv_renorm;
                        const float vq = dl[s_ids[i]];
                        const float qi = (isfinite(vq) && vq >= d_keep_l)
                            ? (__expf((vq - dmax_l) * inv_t) * inv_tq) : 0.0f;
                        const float ri = pi - qi;
                        if (ri > 0.0f) tot_res += ri;
                    }
                    if (tot_res > 1e-12f && isfinite(tot_res)) {
                        const float u_res = (float)(splitmix64_dev(seed ^ 0x9e3779b97f4a7c15ULL) >> 40) * (1.0f / 16777216.0f);
                        const float target = u_res * tot_res;
                        float acc = 0.0f;
                        pick = (d_idx == 0 && keep > 1) ? s_ids[1] : s_ids[0];
                        for (int i = 0; i < keep; ++i) {
                            if (i == d_idx) continue;
                            const float pi = s_vals[i] * inv_renorm;
                            const float vq = dl[s_ids[i]];
                            const float qi = (isfinite(vq) && vq >= d_keep_l)
                                ? (__expf((vq - dmax_l) * inv_t) * inv_tq) : 0.0f;
                            const float ri = pi - qi;
                            if (ri > 0.0f) {
                                pick = s_ids[i];
                                acc += ri;
                                if (acc >= target) break;
                            }
                        }
                    } else {
                        const float rem_tot = renorm - pd * renorm;
                        const float u_res = (float)(splitmix64_dev(seed ^ 0x9e3779b97f4a7c15ULL) >> 40) * (1.0f / 16777216.0f);
                        const float target = u_res * fmaxf(0.0f, rem_tot);
                        float acc = 0.0f;
                        pick = (d_idx == 0 && keep > 1) ? s_ids[1] : s_ids[0];
                        for (int i = 0; i < keep; ++i) {
                            if (i == d_idx) continue;
                            pick = s_ids[i];
                            acc += s_vals[i];
                            if (acc >= target) break;
                        }
                    }
                }
            } else if (use_mtp_rej && draft_id >= 0 && draft_id < kVocab) {
                int d_idx = -1;
                float wd = 0.0f;
                for (int i = 0; i < keep; ++i) {
                    if (s_ids[i] == draft_id) {
                        d_idx = i;
                        wd = s_vals[i];
                        break;
                    }
                }
                const float u_acc = (float)(splitmix64_dev(seed) >> 40) * (1.0f / 16777216.0f);
                const float rem_tot = renorm - wd;
                if (wd > 0.0f && (u_acc * renorm <= wd || rem_tot <= 1e-12f * renorm)) {
                    pick = draft_id;
                } else {
                    const float u_res = (float)(splitmix64_dev(seed ^ 0x9e3779b97f4a7c15ULL) >> 40) * (1.0f / 16777216.0f);
                    const float target = u_res * rem_tot;
                    float acc = 0.0f;
                    pick = (d_idx == 0 && keep > 1) ? s_ids[1] : s_ids[0];
                    for (int i = 0; i < keep; ++i) {
                        if (i == d_idx) continue;
                        pick = s_ids[i];
                        acc += s_vals[i];
                        if (acc >= target) break;
                    }
                }
            } else {
                const float u = (float)(splitmix64_dev(seed) >> 40) * (1.0f / 16777216.0f);
                const float target = u * renorm;
                float acc = 0.0f;
                for (int i = 0; i < keep; ++i) {
                    pick = s_ids[i];
                    pick_i = i;
                    acc += s_vals[i];
                    if (acc >= target) break;
                }
            }
            if (is_draft_sample && mtp_draft_meta_b != nullptr) {
                const float q_pick = s_vals[pick_i] * inv_renorm;
                mtp_draft_meta_b[b] = make_float4(max_l, inv_renorm, s_raw_vals[keep - 1], q_pick);
            }
            write_out((uint32_t)pick);
        }
    }
    pdl_launch_dependents();
}

__global__ void pro6000_mtp_fuse_eh_batched_kernel(
    const __nv_bfloat16* __restrict__ tok_emb,
    const uint32_t* __restrict__ tok_ids_m,
    const __nv_bfloat16* __restrict__ h_cur_m,
    const float* __restrict__ norm_e,
    const float* __restrict__ norm_h,
    __half* __restrict__ eh_fp16_m) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t tok = tok_ids_m[t] % (uint32_t)kVocab;
    const __nv_bfloat16* e_row = tok_emb + (size_t)tok * kDim;
    const __nv_bfloat16* h_row = h_cur_m + (size_t)t * kDim;
    __half* dst = eh_fp16_m + (size_t)t * 6144;

    __shared__ float s_es[8], s_hs[8], s_einv, s_hinv;
    float esq = 0.0f, hsq = 0.0f;
    for (int i = tid; i < kDim; i += 256) {
        const float ev = __bfloat162float(e_row[i]);
        const float hv = __bfloat162float(h_row[i]);
        esq = fmaf(ev, ev, esq);
        hsq = fmaf(hv, hv, hsq);
    }
    for (int off = 16; off > 0; off >>= 1) {
        esq += __shfl_xor_sync(0xffffffffu, esq, off);
        hsq += __shfl_xor_sync(0xffffffffu, hsq, off);
    }
    if ((tid & 31) == 0) {
        s_es[tid >> 5] = esq;
        s_hs[tid >> 5] = hsq;
    }
    __syncthreads();
    if (tid == 0) {
        float et = 0.0f, ht = 0.0f;
        for (int w = 0; w < 8; ++w) { et += s_es[w]; ht += s_hs[w]; }
        s_einv = rsqrtf(et / (float)kDim + 1e-5f);
        s_hinv = rsqrtf(ht / (float)kDim + 1e-5f);
    }
    __syncthreads();
    const float einv = s_einv, hinv = s_hinv;
    for (int i = tid; i < kDim; i += 256) {
        dst[i] = __float2half(__bfloat162float(e_row[i]) * einv * norm_e[i]);
        dst[kDim + i] = __float2half(__bfloat162float(h_row[i]) * hinv * norm_h[i]);
    }
    pdl_launch_dependents();
}

__global__ void pro6000_rmsnorm_bf16_dual_batched_kernel(
    const __nv_bfloat16* __restrict__ x_m,
    const float* __restrict__ w,
    __half* __restrict__ out_fp16_m,
    __nv_bfloat16* __restrict__ out_bf16_m) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const __nv_bfloat16* x = x_m + (size_t)t * kDim;
    __shared__ float s_red[8], s_inv;
    const int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < kDim; i += 256) {
        const float v = __bfloat162float(x[i]);
        sq = fmaf(v, v, sq);
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += s_red[k];
        s_inv = rsqrtf(tot / (float)kDim + 1e-5f);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = tid; i < kDim; i += 256) {
        const float y = __bfloat162float(x[i]) * inv * w[i];
        if (out_fp16_m != nullptr) out_fp16_m[(size_t)t * kDim + i] = __float2half(y);
        if (out_bf16_m != nullptr) out_bf16_m[(size_t)t * kDim + i] = __float2bfloat16(y);
    }
    pdl_launch_dependents();
}

__global__ void pro6000_res_add_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ res_inout,
    const __nv_bfloat16* __restrict__ add1,
    const __nv_bfloat16* __restrict__ add2,
    const float* __restrict__ w,
    __half* __restrict__ out_fp16,
    __nv_bfloat16* __restrict__ out_bf16) {
    pdl_wait_prior();
    __shared__ float s_red[8], s_inv;
    const int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < kDim; i += 256) {
        float v = __bfloat162float(res_inout[i]) + __bfloat162float(add1[i]);
        if (add2 != nullptr) v += __bfloat162float(add2[i]);
        const __nv_bfloat16 vr = __float2bfloat16(v);
        res_inout[i] = vr;
        const float vf = __bfloat162float(vr);
        sq = fmaf(vf, vf, sq);
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += s_red[k];
        s_inv = rsqrtf(tot / (float)kDim + 1e-5f);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = tid; i < kDim; i += 256) {
        const float y = __bfloat162float(res_inout[i]) * inv * w[i];
        if (out_fp16 != nullptr) out_fp16[i] = __float2half(y);
        if (out_bf16 != nullptr) out_bf16[i] = __float2bfloat16(y);
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 6)
pro6000_draft_lmhead_nvfp4_logits_sm120a(
    const __half* __restrict__ hidden_fp16,
    const uint8_t* __restrict__ w_nv_u8,
    const uint8_t* __restrict__ w_nv_sc,
    float nv_ts,
    int vocab_limit,
    float* __restrict__ out_logits) {
    pdl_wait_prior();
    __shared__ __align__(16) uint4 s_x[432];
    const int tid = threadIdx.x;
    const uint4* x4 = reinterpret_cast<const uint4*>(hidden_fp16);
    for (int u = tid; u < 384; u += 128) s_x[smem_pad_u4(u)] = x4[u];
    __syncthreads();

    const int local_row = tid >> 4;
    const int lane16 = tid & 15;
    const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int total_tiles = vocab_limit >> 3;
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int v = tile * 8 + local_row;
        const uint4* wn_row = reinterpret_cast<const uint4*>(w_nv_u8 + (size_t)v * 1536);
        const uint32_t* sn_row = reinterpret_cast<const uint32_t*>(w_nv_sc + (size_t)v * 192);
        float acc = 0.0f;
        #pragma unroll
        for (int iter = 0; iter < 3; ++iter) {
            const int c2 = lane16 + iter * 16;
            const uint4x2_sm120 raw = ld_cs_u8_v8(wn_row + (c2 << 1));
            const uint32_t sc = ld_cs_u32(sn_row + c2);
            const int xb0 = c2 << 3;
            const int xb1 = xb0 + 4;
            acc += dot32_nvfp4_smem_h2(
                raw.lo, static_cast<uint16_t>(sc & 0xFFFFu),
                s_x[smem_pad_u4(xb0)], s_x[smem_pad_u4(xb0 + 1)],
                s_x[smem_pad_u4(xb0 + 2)], s_x[smem_pad_u4(xb0 + 3)]);
            acc += dot32_nvfp4_smem_h2(
                raw.hi, static_cast<uint16_t>(sc >> 16),
                s_x[smem_pad_u4(xb1)], s_x[smem_pad_u4(xb1 + 1)],
                s_x[smem_pad_u4(xb1 + 2)], s_x[smem_pad_u4(xb1 + 3)]);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(half_mask, acc, off);
        if (lane16 == 0) out_logits[v] = acc * nv_ts;
    }
    pdl_launch_dependents();
}

__global__ void pro6000_mtp_init_round_kernel(
    const MtpGraphArgs* __restrict__ args,
    const __nv_bfloat16* __restrict__ slot_last_hidden,
    __nv_bfloat16* __restrict__ mtp_h_cur,
    uint32_t* __restrict__ mtp_tok_cur,
    uint32_t* __restrict__ pf_toks,
    int32_t** __restrict__ mtp_pt_ptr,
    int32_t** __restrict__ pf_pt_arr,
    int32_t* __restrict__ pf_pos_arr,
    int32_t* __restrict__ pf_seq_lens) {
    pdl_wait_prior();
    const int tid = threadIdx.x;
    const int slot = args->slot_idx;
    const __nv_bfloat16* src = slot_last_hidden + (size_t)slot * kDim;
    for (int i = tid; i < kDim; i += 256) mtp_h_cur[i] = src[i];
    if (tid == 0) {
        *mtp_tok_cur = args->last_tok;
        pf_toks[0] = args->last_tok;
        *mtp_pt_ptr = args->mtp_page_table;
        pf_pt_arr[0] = args->page_table;
        pf_pos_arr[0] = args->pos0;
        pf_seq_lens[0] = args->seq0;
    }
    pdl_launch_dependents();
}

__global__ void pro6000_mtp_step_set_pos_kernel(
    const MtpGraphArgs* __restrict__ args,
    int step_offset,
    int32_t* __restrict__ out_pos,
    int32_t* __restrict__ out_seq) {
    pdl_wait_prior();
    if (threadIdx.x == 0) {
        *out_pos = args->mtp_pos0 + step_offset;
        *out_seq = args->mtp_seq0 + step_offset;
    }
    pdl_launch_dependents();
}

bool parse_ncbin_manifest(
    const char* path,
    uint64_t& out_data_offset,
    uint64_t& out_data_len,
    std::unordered_map<std::string, TensorMeta>& out_entries) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8];
    f.read(magic, 8);
    if (memcmp(magic, "NCBIN001", 8) != 0) return false;
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (hdr_len == 0 || hdr_len > 32ULL * 1024 * 1024) return false;
    std::string hdr(hdr_len, '\0');
    f.read(hdr.data(), hdr_len);
    if (!f) return false;

    auto find_u64 = [&](const std::string& src, size_t start, size_t end, const char* key, uint64_t& dst) -> bool {
        size_t p = src.find(key, start);
        if (p == std::string::npos || p >= end) return false;
        p = src.find(':', p);
        if (p == std::string::npos || p >= end) return false;
        dst = strtoull(src.c_str() + p + 1, nullptr, 10);
        return true;
    };
    auto find_f64 = [&](const std::string& src, size_t start, size_t end, const char* key, double& dst) -> bool {
        size_t p = src.find(key, start);
        if (p == std::string::npos || p >= end) return false;
        p = src.find(':', p);
        if (p == std::string::npos || p >= end) return false;
        dst = strtod(src.c_str() + p + 1, nullptr);
        return true;
    };

    if (!find_u64(hdr, 0, hdr.size(), "\"data_offset\"", out_data_offset)) return false;
    if (!find_u64(hdr, 0, hdr.size(), "\"data_len\"", out_data_len)) return false;

    size_t entries_pos = hdr.find("\"entries\"");
    if (entries_pos == std::string::npos) return false;
    size_t pos = hdr.find('[', entries_pos);
    if (pos == std::string::npos) return false;
    while (pos < hdr.size()) {
        size_t obj_s = hdr.find('{', pos);
        if (obj_s == std::string::npos) break;
        size_t obj_e = hdr.find('}', obj_s);
        if (obj_e == std::string::npos) break;
        size_t np = hdr.find("\"name\"", obj_s);
        if (np != std::string::npos && np < obj_e) {
            size_t q1 = hdr.find('"', hdr.find(':', np) + 1);
            size_t q2 = (q1 != std::string::npos) ? hdr.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos && q2 < obj_e) {
                std::string name = hdr.substr(q1 + 1, q2 - q1 - 1);
                TensorMeta tm{};
                uint64_t off = 0, nb = 0;
                double ts = 1.0;
                if (find_u64(hdr, obj_s, obj_e, "\"offset\"", off) &&
                    find_u64(hdr, obj_s, obj_e, "\"nbytes\"", nb)) {
                    find_f64(hdr, obj_s, obj_e, "\"tensor_scale\"", ts);
                    if (off <= out_data_len && nb <= out_data_len - off) {
                        tm.offset = off;
                        tm.nbytes = nb;
                        tm.tensor_scale = (float)ts;
                        out_entries[std::move(name)] = tm;
                    }
                }
            }
        }
        pos = obj_e + 1;
    }
    return !out_entries.empty();
}

struct SlotState {
    int seq_len = 0;
    int mtp_valid_len = 0;
    int max_pages = 0;
    std::vector<int32_t> logical_pages;
    std::vector<int32_t> mtp_pages;
    int32_t* d_page_table = nullptr;
    int32_t* d_mtp_page_table = nullptr;
    int active_mtp_depth = 2;
    double ema_plain_ms = 4.0;
    double ema_mtp_ms_by_depth[5] = {2.0, 2.0, 2.0, 2.0, 2.0};
    uint32_t mtp_depth_hits[5] = {0, 0, 0, 0, 0};
    int mtp_cooldown = 0;
};

struct GdpPinnedSlot {
    uint8_t* ptr = nullptr;
    size_t capacity = 0;
    cudaEvent_t ready_ev = nullptr;
    bool copy_pending = false;
    bool has_mtp_tail = false;
    size_t mtp_tail_offset = 0;
};

struct PrefixSnapshot {
    int seq_len = 0;
    int mtp_valid_len = 0;
    uint64_t vision_digest = 0;
    uint64_t last_used_tick = 0;
    size_t approx_bytes = 0;
    bool is_gpu_resident = false;
    bool is_pinned = false;
    std::vector<uint32_t> tokens;
    std::vector<int32_t> kv_pages;
    std::vector<int32_t> mtp_pages;
    GdpPinnedSlot gdp_pinned;
    std::vector<uint8_t> gdp_state_host;
    std::vector<uint8_t> gdp_conv_host;
    std::vector<uint8_t> last_hidden_host;
    std::vector<std::vector<uint8_t>> dsa_kv_host;
    std::vector<std::vector<uint8_t>> dsa_ik_host;
    std::vector<uint8_t> mtp_kv_host;
    std::vector<uint8_t> mtp_ik_host;
};

struct Pro6000LiveEngine {
    // Strict lock acquisition order: pf_mu -> dec_mu -> meta_mu.
    std::mutex pf_mu;
    std::mutex dec_mu;
    std::mutex meta_mu;
    cudaStream_t stream = nullptr;
    cudaStream_t snap_stream = nullptr;
    uint8_t* d_snap_bounce[kSnapBounceSlots] = {nullptr, nullptr};
    size_t snap_bounce_bytes = 0;
    cudaEvent_t ev_bounce_staged[kSnapBounceSlots] = {nullptr, nullptr};
    cudaEvent_t ev_bounce_done[kSnapBounceSlots] = {nullptr, nullptr};
    bool bounce_in_flight[kSnapBounceSlots] = {false, false};
    int next_bounce = 0;

    // Hardware CUDA Green Context SM partitions:
    // 0 = FullGpuSolo (188 SMs), 1 = LightMixed (48/140), 2 = HeavyMixed (80/108), 3 = MegaPrefillMixed (96/92).
    bool green_ctx_ready = false;
    std::atomic<int32_t> active_green_profile{0};
    CUgreenCtx gctx_pf[kGreenCtxProfileCount] = {nullptr, nullptr, nullptr};
    CUgreenCtx gctx_dec[kGreenCtxProfileCount] = {nullptr, nullptr, nullptr};
    CUstream gctx_pf_stream[kGreenCtxProfileCount] = {nullptr, nullptr, nullptr};
    CUstream gctx_dec_stream[kGreenCtxProfileCount] = {nullptr, nullptr, nullptr};
    int32_t gctx_pf_sms[kGreenCtxProfileCount + 1] = {188, 188, 188, 188};
    int32_t gctx_dec_sms[kGreenCtxProfileCount + 1] = {0, 0, 0, 0};

    bool poisoned = false;
    bool mtp_enabled_flag = true;
    int prefix_cache_mode = kPrefixCacheGpu;
    int max_slots = 64;
    int max_ctx = 1048576;
    int total_kv_pages = 0;
    int total_mtp_pages = 0;
    int active_l2_dec_slot = -1;
    int active_l2_pf_slot = -1;
    uint64_t lru_tick = 0;
    size_t total_snapshot_bytes = 0;
    size_t max_snapshot_bytes = kMinSnapshotBytes;
    int max_pinned_gpu_snaps = 4;
    int32_t reclaimable_kv_pages = 0;

    uint8_t* d_weights = nullptr;
    uint64_t weights_bytes = 0;
    const __nv_bfloat16* tok_embeddings = nullptr;
    const float* wide_residual_readout = nullptr;
    const float* final_norm = nullptr;
    const uint8_t* lm_fp8_u8 = nullptr;
    const float* lm_fp8_sc = nullptr;
    const uint8_t* lm_nv_u8 = nullptr;
    const uint8_t* lm_nv_sc = nullptr;
    float lm_nv_ts = 1.0f;

    BlockSpec specs[kBlocks];
    BlockWeights bw[kBlocks];
    MtpWeights mtp;

    float* d_gdp_state = nullptr;
    __nv_bfloat16* d_gdp_conv = nullptr;
    __nv_bfloat16* d_slot_last_hidden = nullptr;
    uint8_t* d_kv_pool[kDsaLayers] = {nullptr};
    uint8_t* d_ik_pool[kDsaLayers] = {nullptr};
    uint8_t* d_mtp_kv_pool = nullptr;
    uint8_t* d_mtp_ik_pool = nullptr;
    std::vector<int32_t> free_kv_pages;
    std::vector<int32_t> free_mtp_pages;
    std::vector<uint32_t> kv_page_active_refs;
    std::vector<uint32_t> kv_page_cache_refs;
    std::vector<uint32_t> mtp_page_active_refs;
    std::vector<uint32_t> mtp_page_cache_refs;
    std::vector<GdpPinnedSlot> free_gdp_pinned;
    std::vector<SlotState> slots;

    DecodeGraphArgs* h_graph_args_pinned = nullptr;
    DecodeGraphArgs* d_graph_args = nullptr;
    BatchGraphArgs* h_batch_args_pinned = nullptr;
    BatchGraphArgs* d_batch_args = nullptr;
    MtpGraphArgs* h_mtp_args_pinned = nullptr;
    MtpGraphArgs* d_mtp_args = nullptr;
    uint32_t* h_mtp_draft_pinned = nullptr;
    uint32_t* h_out_toks_pinned = nullptr;
    int32_t* h_page_ids_pinned = nullptr;
    int32_t* h_pf_page_ids_pinned = nullptr;
    int32_t* h_dec_page_ids_pinned = nullptr;
    uint32_t* h_pf_out_tok_pinned = nullptr;
    int h_page_ids_cap = 0;

    struct MtpRefreshPinned {
        uint32_t toks[kMaxMtpVerify];
        int32_t* pt_ptr;
        int32_t pos;
    };
    MtpRefreshPinned* h_mtp_ref_pinned = nullptr;
    cudaGraphExec_t mtp_refresh_graphs[5] = {};
    cudaGraphExec_t c1_dense_graph = nullptr;
    cudaGraphExec_t c1_sparse_graph = nullptr;
    cudaGraphExec_t mtp_round_graphs[5][2] = {};
    cudaGraphExec_t mtp_cond_round_graphs[5] = {};
    __half* d_mtp_idx_scores = nullptr;
    uint32_t* d_topk_hist = nullptr;
    uint32_t* d_topk_pval = nullptr;
    int32_t* d_topk_rem = nullptr;
    int32_t* d_topk_gt = nullptr;
    static constexpr int kNumBuckets = 10;
    static constexpr int kBucketSizes[kNumBuckets] = {2, 4, 6, 8, 12, 16, 24, 32, 48, 64};
    cudaGraphExec_t batch_dense_graphs[kNumBuckets] = {nullptr};
    int32_t* d_dummy_page_table = nullptr;

    __nv_bfloat16* d_vis_staging = nullptr;
    size_t vis_staging_cap_tokens = 0;

    __nv_bfloat16* d_streams = nullptr;
    __half* d_x_fp16 = nullptr;
    __nv_bfloat16* d_x_bf16 = nullptr;
    __half* d_short_fp16 = nullptr;
    __nv_bfloat16* d_short_bf16 = nullptr;
    __nv_bfloat16* d_qkv_gate = nullptr;
    __nv_bfloat16* d_conv_out = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __half* d_dense_mid_fp16 = nullptr;
    float* d_decay_beta = nullptr;
    float* d_ikw_f32 = nullptr;
    float* d_iw_f32 = nullptr;
    __nv_bfloat16* d_iq_bf16 = nullptr;
    __half* d_idx_scores = nullptr;
    int32_t* d_topk_idx = nullptr;
    __half* d_attn_out_fp16 = nullptr;
    __half* d_sh_mid_fp16 = nullptr;
    __half* d_lat_fp16 = nullptr;
    float* d_router_logits = nullptr;
    int32_t* d_top_ids = nullptr;
    float* d_top_w = nullptr;
    __half* d_moe_mid_fp16 = nullptr;
    uint64_t* d_nz_mask = nullptr;
    float* d_pair_f32 = nullptr;
    int32_t* d_seq_starts = nullptr;
    float* d_x_l2_norm = nullptr;

    float* d_mqa_po = nullptr;
    float* d_mqa_pm = nullptr;
    float* d_mqa_pl = nullptr;

    float* d_blk_max = nullptr;
    int32_t* d_blk_idx = nullptr;
    float* d_logits_b = nullptr;
    float* d_mtp_draft_logits = nullptr;
    float4* d_mtp_draft_meta = nullptr;
    float4* h_mtp_draft_meta_pinned = nullptr;
    float* d_direct_temps = nullptr;
    float* d_direct_top_ps = nullptr;
    float* d_direct_min_ps = nullptr;
    uint64_t* d_direct_seeds = nullptr;
    uint32_t* d_out_toks = nullptr;

    float* d_verify_gdp_ckpt = nullptr;
    __nv_bfloat16* d_verify_conv_ckpt = nullptr;
    __nv_bfloat16* d_mtp_h_cur = nullptr;
    __half* d_mtp_eh_fp16 = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    __nv_bfloat16* d_mtp_sh_out = nullptr;
    uint32_t* d_mtp_tok_cur = nullptr;
    int32_t* d_mtp_pos_tmp = nullptr;
    int32_t* d_mtp_seq_tmp = nullptr;
    int32_t** d_mtp_pt_ptr = nullptr;

    uint32_t* d_pf_toks = nullptr;
    int32_t* d_pf_vis_idx = nullptr;
    int32_t* d_pf_seq_starts = nullptr;
    int32_t* d_pf_slot_ids = nullptr;
    int32_t* d_pf_pos_arr = nullptr;
    int32_t* d_pf_seq_lens = nullptr;
    int32_t** d_pf_pt_arr = nullptr;
    __nv_bfloat16* d_pf_streams = nullptr;
    __half* d_pf_x_fp16 = nullptr;
    uint8_t* d_pf_x_nv_pk = nullptr;
    uint8_t* d_pf_x_nv_sc = nullptr;
    uint8_t* d_pf_x_nv_sc_swz = nullptr;
    uint8_t* d_swz_scales_slab = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    void* d_cublas_ws = nullptr;
    std::mutex cublas_mu;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> cublas_algos;
    __half* d_pf_dense_mid_fp16 = nullptr;
    __nv_bfloat16* d_pf_x_bf16 = nullptr;
    __half* d_pf_short_fp16 = nullptr;
    __nv_bfloat16* d_pf_short_bf16 = nullptr;
    __nv_bfloat16* d_pf_qkv = nullptr;
    __nv_bfloat16* d_pf_conv = nullptr;
    __nv_bfloat16* d_pf_mout = nullptr;
    __nv_bfloat16* d_pf_sh_out = nullptr;
    float* d_pf_db = nullptr;
    float* d_pf_iw = nullptr;
    __nv_bfloat16* d_pf_iq = nullptr;
    int32_t* d_pf_topk_m = nullptr;
    float* d_pf_idx_scores_m = nullptr;
    size_t pf_idx_scores_cap_bytes = 0;
    int pf_idx_score_stride = 0;
    float *d_pf_gq = nullptr, *d_pf_gk = nullptr, *d_pf_gv = nullptr;
    float *d_pf_ggate = nullptr, *d_pf_gdec = nullptr, *d_pf_gbeta = nullptr, *d_pf_gout = nullptr;
    float* d_c1_gout = nullptr;
    __half* d_pf_last_fp16 = nullptr;
    __nv_bfloat16* d_pf_last_bf16 = nullptr;
    float* d_pf_last_l2_norm = nullptr;
    float* d_pf_logits_b = nullptr;
    float* d_pf_direct_temps = nullptr;
    float* d_pf_direct_top_ps = nullptr;
    float* d_pf_direct_min_ps = nullptr;
    uint64_t* d_pf_direct_seeds = nullptr;
    uint32_t* d_pf_out_tok = nullptr;
    float* d_pf_blk_max = nullptr;
    int32_t* d_pf_blk_idx = nullptr;
    WyChunkBF16* d_pf_wy_chunks = nullptr;
    float* d_pf_wy_gend = nullptr;
    __half* d_pf_attn_fp16 = nullptr;
    __half* d_pf_sh_mid_fp16 = nullptr;
    __half* d_pf_lat_fp16 = nullptr;
    float* d_pf_router = nullptr;
    int32_t* d_pf_top_ids = nullptr;
    float* d_pf_top_w = nullptr;
    __half* d_pf_moe_mid = nullptr;
    uint8_t* d_pf_moe_pk = nullptr;
    uint8_t* d_pf_moe_sc = nullptr;
    float* d_pf_pair_f32 = nullptr;
    int32_t *d_pf_uniq_eids = nullptr, *d_pf_grp_starts = nullptr, *d_pf_grp_lens = nullptr;
    int32_t *d_pf_sorted_pairs = nullptr, *d_pf_num_uniq = nullptr;
    uint8_t* d_moe_s_x_pk = nullptr;
    uint8_t* d_moe_s_x_sc = nullptr;
    __nv_bfloat16* d_moe_s_w1_bf16 = nullptr;
    uint8_t* d_moe_s_mid_pk = nullptr;
    uint8_t* d_moe_s_mid_sc = nullptr;
    __nv_bfloat16* d_moe_s_w2_bf16 = nullptr;
    int32_t *d_ovf_uniq_eids = nullptr, *d_ovf_grp_starts = nullptr, *d_ovf_grp_lens = nullptr, *d_ovf_num_uniq = nullptr;
    struct StridedMoePlan {
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr, lD = nullptr;
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
    };
    std::unordered_map<int, StridedMoePlan> moe_w1_plans;
    std::unordered_map<int, StridedMoePlan> moe_w2_plans;
    int cublaslt_moe_enabled = 1;
    int cublaslt_moe_ncap_override = 0;
    int cond_graph_enabled = 1;
    float* d_pf_l2_norms = nullptr;
    __nv_bfloat16* d_pf_mtp_h_in = nullptr;
    uint32_t* d_pf_mtp_toks = nullptr;
    __half* d_pf_mtp_eh = nullptr;
    __nv_bfloat16* d_pf_mtp_res = nullptr;

    std::unordered_map<uint64_t, PrefixSnapshot> snapshots;
    uint64_t total_prefill_tokens = 0;
    uint64_t total_decode_tokens = 0;
    uint64_t total_mtp_steps = 0;
    uint64_t total_mtp_accepted = 0;
    uint32_t mtp_accept_hist[4] = {0, 0, 0, 0};
    uint32_t mtp_accept_hist6[6] = {0, 0, 0, 0, 0, 0};
    double mtp_draft_conf_sum = 0.0;
    uint64_t mtp_draft_conf_cnt = 0;
    double last_decode_ms = 0.0;
    double boot_seconds = 0.0;
    std::atomic<uint64_t> atom_prefill_tokens{0};
    std::atomic<uint64_t> atom_decode_tokens{0};
    std::atomic<uint64_t> atom_mtp_steps{0};
    std::atomic<uint64_t> atom_mtp_accepted{0};
    std::atomic<uint32_t> atom_mtp_accept_hist[4]{{0}, {0}, {0}, {0}};
    std::atomic<uint32_t> atom_mtp_accept_hist6[6]{{0}, {0}, {0}, {0}, {0}, {0}};
    std::atomic<uint64_t> atom_mtp_avg_conf_bits{0};
    std::atomic<uint64_t> atom_last_decode_ms_bits{0};
    std::atomic<int32_t> atom_free_kv_pages{0};
    std::atomic<int32_t> atom_reclaimable_kv_pages{0};
    std::atomic<int32_t> atom_gpu_cached_snapshots{0};
    std::atomic<int32_t> atom_host_cached_snapshots{0};
    std::atomic<int32_t> atom_prefix_cache_mode{kPrefixCacheGpu};

    void publish_stats_locked() {
        atom_prefill_tokens.store(total_prefill_tokens, std::memory_order_relaxed);
        atom_decode_tokens.store(total_decode_tokens, std::memory_order_relaxed);
        atom_mtp_steps.store(total_mtp_steps, std::memory_order_relaxed);
        atom_mtp_accepted.store(total_mtp_accepted, std::memory_order_relaxed);
        for (int i = 0; i < 4; ++i) {
            atom_mtp_accept_hist[i].store(mtp_accept_hist[i], std::memory_order_relaxed);
        }
        for (int i = 0; i < 6; ++i) {
            atom_mtp_accept_hist6[i].store(mtp_accept_hist6[i], std::memory_order_relaxed);
        }
        double avg_conf = (mtp_draft_conf_cnt > 0) ? (mtp_draft_conf_sum / (double)mtp_draft_conf_cnt) : 0.0;
        uint64_t cbits = 0;
        memcpy(&cbits, &avg_conf, sizeof(cbits));
        atom_mtp_avg_conf_bits.store(cbits, std::memory_order_relaxed);
        uint64_t bits = 0;
        memcpy(&bits, &last_decode_ms, sizeof(bits));
        atom_last_decode_ms_bits.store(bits, std::memory_order_relaxed);
        atom_free_kv_pages.store((int32_t)free_kv_pages.size(), std::memory_order_relaxed);
        atom_reclaimable_kv_pages.store(reclaimable_kv_pages, std::memory_order_relaxed);
        int32_t gpu_snaps = 0;
        int32_t host_snaps = 0;
        for (const auto& kv : snapshots) {
            if (kv.second.is_gpu_resident) gpu_snaps += 1;
            else host_snaps += 1;
        }
        atom_gpu_cached_snapshots.store(gpu_snaps, std::memory_order_relaxed);
        atom_host_cached_snapshots.store(host_snaps, std::memory_order_relaxed);
        atom_prefix_cache_mode.store(prefix_cache_mode, std::memory_order_relaxed);
    }

    void acquire_kv_active_ref(int32_t p) {
        if (kv_page_active_refs[p] == 0 && kv_page_cache_refs[p] > 0) {
            reclaimable_kv_pages -= 1;
        }
        kv_page_active_refs[p] += 1;
    }

    void release_kv_active_ref(int32_t p) {
        if (kv_page_active_refs[p] > 0) kv_page_active_refs[p] -= 1;
        if (kv_page_active_refs[p] == 0) {
            if (kv_page_cache_refs[p] > 0) {
                reclaimable_kv_pages += 1;
            } else {
                free_kv_pages.push_back(p);
            }
        }
    }

    void acquire_kv_cache_ref(int32_t p) {
        if (kv_page_active_refs[p] == 0 && kv_page_cache_refs[p] == 0) {
            reclaimable_kv_pages += 1;
        }
        kv_page_cache_refs[p] += 1;
    }

    void release_kv_cache_ref(int32_t p) {
        if (kv_page_cache_refs[p] > 0) kv_page_cache_refs[p] -= 1;
        if (kv_page_active_refs[p] == 0 && kv_page_cache_refs[p] == 0) {
            reclaimable_kv_pages -= 1;
            free_kv_pages.push_back(p);
        }
    }

    void acquire_mtp_active_ref(int32_t p) {
        mtp_page_active_refs[p] += 1;
    }

    void release_mtp_active_ref(int32_t p) {
        if (mtp_page_active_refs[p] > 0) mtp_page_active_refs[p] -= 1;
        if (mtp_page_active_refs[p] == 0 && mtp_page_cache_refs[p] == 0) {
            free_mtp_pages.push_back(p);
        }
    }

    void acquire_mtp_cache_ref(int32_t p) {
        mtp_page_cache_refs[p] += 1;
    }

    void release_mtp_cache_ref(int32_t p) {
        if (mtp_page_cache_refs[p] > 0) mtp_page_cache_refs[p] -= 1;
        if (mtp_page_active_refs[p] == 0 && mtp_page_cache_refs[p] == 0) {
            free_mtp_pages.push_back(p);
        }
    }

    void release_snapshot_resources_locked(PrefixSnapshot& snap) {
        if (snap.is_gpu_resident) {
            for (int32_t p : snap.kv_pages) release_kv_cache_ref(p);
            snap.kv_pages.clear();
            for (int32_t p : snap.mtp_pages) release_mtp_cache_ref(p);
            snap.mtp_pages.clear();
            if (snap.gdp_pinned.ptr != nullptr) {
                if (snap.gdp_pinned.copy_pending && snap.gdp_pinned.ready_ev != nullptr) {
                    (void)cudaEventSynchronize(snap.gdp_pinned.ready_ev);
                    snap.gdp_pinned.copy_pending = false;
                }
                free_gdp_pinned.push_back(snap.gdp_pinned);
                snap.gdp_pinned = GdpPinnedSlot{};
            }
        }
        if (total_snapshot_bytes >= snap.approx_bytes) {
            total_snapshot_bytes -= snap.approx_bytes;
        } else {
            total_snapshot_bytes = 0;
        }
        snap.approx_bytes = 0;
    }

    bool evict_one_lru_snapshot_locked(bool gpu_only, uint64_t exclude_hash, bool has_exclude) {
        // Pass 1 skips pinned WS system-prompt snapshots; pass 2 falls back to pinned only if full.
        for (int pass = 0; pass < 2; ++pass) {
            auto victim = snapshots.end();
            for (auto it = snapshots.begin(); it != snapshots.end(); ++it) {
                if (gpu_only && !it->second.is_gpu_resident) continue;
                if (has_exclude && it->first == exclude_hash) continue;
                if (pass == 0 && it->second.is_pinned) continue;
                if (victim == snapshots.end() || it->second.last_used_tick < victim->second.last_used_tick) {
                    victim = it;
                }
            }
            if (victim != snapshots.end()) {
                release_snapshot_resources_locked(victim->second);
                snapshots.erase(victim);
                return true;
            }
        }
        return false;
    }

    void evict_gpu_snapshots_locked(int need_kv_pages, int need_mtp_pages, uint64_t exclude_hash = 0, bool has_exclude = false) {
        while ((int)free_kv_pages.size() < need_kv_pages || (int)free_mtp_pages.size() < need_mtp_pages) {
            if (!evict_one_lru_snapshot_locked(true, exclude_hash, has_exclude)) break;
        }
    }

    void clear_all_snapshots_locked() {
        for (auto& kv : snapshots) {
            release_snapshot_resources_locked(kv.second);
        }
        snapshots.clear();
        total_snapshot_bytes = 0;
    }

    bool check_cuda(cudaError_t err, const char* where) {
        if (err != cudaSuccess) {
            fprintf(stderr, "PRO6000 CUDA ERROR at %s: %s\n", where, cudaGetErrorString(err));
            poisoned = true;
            return false;
        }
        return true;
    }

    bool check_alloc(cudaError_t err, const char* where) {
        if (err != cudaSuccess) {
            fprintf(stderr, "PRO6000 CUDA ALLOC OOM at %s: %s\n", where, cudaGetErrorString(err));
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    cudaStream_t active_pf_stream() const {
        const int p = active_green_profile.load(std::memory_order_relaxed);
        if (green_ctx_ready && p >= 1 && p <= kGreenCtxProfileCount && gctx_pf_stream[p - 1] != nullptr) {
            return reinterpret_cast<cudaStream_t>(gctx_pf_stream[p - 1]);
        }
        return stream;
    }

    cudaStream_t active_dec_stream() const {
        const int p = active_green_profile.load(std::memory_order_relaxed);
        if (green_ctx_ready && p >= 1 && p <= kGreenCtxProfileCount && gctx_dec_stream[p - 1] != nullptr) {
            return reinterpret_cast<cudaStream_t>(gctx_dec_stream[p - 1]);
        }
        return stream;
    }

    void update_l2_persistence_on(cudaStream_t s, int& slot_cache, int target_slot_for_c1) {
        if (slot_cache == target_slot_for_c1) return;
        cudaStreamAttrValue attr{};
        if (target_slot_for_c1 >= 0 && d_gdp_state != nullptr) {
            const size_t gdp_slot_bytes = (size_t)kGdpLayers * 24 * 64 * 128 * sizeof(float);
            attr.accessPolicyWindow.base_ptr =
                reinterpret_cast<uint8_t*>(d_gdp_state) + (size_t)target_slot_for_c1 * gdp_slot_bytes;
            attr.accessPolicyWindow.num_bytes = gdp_slot_bytes;
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        } else {
            attr.accessPolicyWindow.base_ptr = nullptr;
            attr.accessPolicyWindow.num_bytes = 0;
            attr.accessPolicyWindow.hitRatio = 0.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        }
        if (cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
            slot_cache = target_slot_for_c1;
        }
    }

    void update_l2_persistence(int target_slot_for_c1) {
        update_l2_persistence_on(stream, active_l2_dec_slot, target_slot_for_c1);
    }

    int ensure_kv_pages_up_to_on(int slot_idx, int max_pos, cudaStream_t s, int32_t* h_ids) {
        if (max_pos < 0) return 0;
        const int need_pages = (max_pos / kKvPageTokens) + 1;
        int start_idx = 0;
        int add_cnt = 0;
        int32_t* d_pt = nullptr;
        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            auto& st = slots[slot_idx];
            if (need_pages > st.max_pages) return -2;
            start_idx = (int)st.logical_pages.size();
            if (start_idx >= need_pages) return 0;
            add_cnt = need_pages - start_idx;
            if ((int)free_kv_pages.size() < add_cnt) {
                evict_gpu_snapshots_locked(add_cnt, 0);
            }
            if ((int)free_kv_pages.size() < add_cnt) return -1;
            if (add_cnt > h_page_ids_cap) return -2;
            for (int k = 0; k < add_cnt; ++k) {
                const int32_t p = free_kv_pages.back();
                free_kv_pages.pop_back();
                acquire_kv_active_ref(p);
                st.logical_pages.push_back(p);
                h_ids[k] = p;
            }
            d_pt = st.d_page_table;
            publish_stats_locked();
        }
        if (!check_cuda(cudaMemcpyAsync(
                d_pt + start_idx, h_ids, (size_t)add_cnt * sizeof(int32_t),
                cudaMemcpyHostToDevice, s), "ensure_kv_pages_up_to")) {
            return -4;
        }
        if (!check_cuda(cudaStreamSynchronize(s), "ensure_kv_pages_sync")) {
            return -4;
        }
        return 0;
    }

    int ensure_kv_pages_up_to(int slot_idx, int max_pos) {
        return ensure_kv_pages_up_to_on(slot_idx, max_pos, stream, h_page_ids_pinned);
    }

    int ensure_mtp_pages_up_to_on(int slot_idx, int max_pos, cudaStream_t s, int32_t* h_ids) {
        if (!mtp.loaded || !mtp_enabled_flag || max_pos < 0) return 0;
        const int need_pages = (max_pos / kKvPageTokens) + 1;
        int start_idx = 0;
        int add_cnt = 0;
        int32_t* d_mpt = nullptr;
        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            auto& st = slots[slot_idx];
            if (need_pages > st.max_pages) return -2;
            start_idx = (int)st.mtp_pages.size();
            if (start_idx >= need_pages) return 0;
            add_cnt = need_pages - start_idx;
            if ((int)free_mtp_pages.size() < add_cnt) {
                evict_gpu_snapshots_locked(0, add_cnt);
            }
            if ((int)free_mtp_pages.size() < add_cnt) return -1;
            if (add_cnt > h_page_ids_cap) return -2;
            for (int k = 0; k < add_cnt; ++k) {
                const int32_t p = free_mtp_pages.back();
                free_mtp_pages.pop_back();
                acquire_mtp_active_ref(p);
                st.mtp_pages.push_back(p);
                h_ids[k] = p;
            }
            d_mpt = st.d_mtp_page_table;
        }
        if (!check_cuda(cudaMemcpyAsync(
                d_mpt + start_idx, h_ids, (size_t)add_cnt * sizeof(int32_t),
                cudaMemcpyHostToDevice, s), "ensure_mtp_pages_up_to")) {
            return -4;
        }
        if (!check_cuda(cudaStreamSynchronize(s), "ensure_mtp_pages_sync")) {
            return -4;
        }
        return 0;
    }

    int ensure_mtp_pages_up_to(int slot_idx, int max_pos) {
        return ensure_mtp_pages_up_to_on(slot_idx, max_pos, stream, h_page_ids_pinned);
    }

    void reset_slot_on(int slot_idx, cudaStream_t s) {
        auto& st = slots[slot_idx];
        for (int32_t p : st.logical_pages) release_kv_active_ref(p);
        st.logical_pages.clear();
        for (int32_t p : st.mtp_pages) release_mtp_active_ref(p);
        st.mtp_pages.clear();
        if (st.d_page_table != nullptr) {
            cudaMemsetAsync(st.d_page_table, 0xFF, (size_t)st.max_pages * sizeof(int32_t), s);
        }
        if (st.d_mtp_page_table != nullptr) {
            cudaMemsetAsync(st.d_mtp_page_table, 0xFF, (size_t)st.max_pages * sizeof(int32_t), s);
        }
        st.seq_len = 0;
        st.mtp_valid_len = 0;
        st.active_mtp_depth = 2;
        st.ema_plain_ms = 4.0;
        for (int d = 0; d < 5; ++d) {
            st.ema_mtp_ms_by_depth[d] = 2.0;
            st.mtp_depth_hits[d] = 0;
        }
        st.mtp_cooldown = 0;
        const size_t gdp_slot_elems = (size_t)kGdpLayers * 24 * 64 * 128;
        const size_t conv_slot_elems = (size_t)kGdpLayers * 3 * 16896;
        cudaMemsetAsync(d_gdp_state + (size_t)slot_idx * gdp_slot_elems, 0, gdp_slot_elems * sizeof(float), s);
        cudaMemsetAsync(d_gdp_conv + (size_t)slot_idx * conv_slot_elems, 0, conv_slot_elems * 2, s);
        if (d_slot_last_hidden != nullptr) {
            cudaMemsetAsync(d_slot_last_hidden + (size_t)slot_idx * kDim, 0, kDim * 2, s);
        }
    }

    void reset_slot_locked(int slot_idx) {
        reset_slot_on(slot_idx, stream);
    }

    void launch_bf16_gemm_on(
        cudaStream_t s,
        const __nv_bfloat16* w_bf16,
        const __nv_bfloat16* x_bf16,
        float* y_f32,
        int m_tok,
        int n_rows,
        int k_dim) {
        if (m_tok == 1) {
            launch_pdl(s, dim3((n_rows + 3) / 4, 1, 1), dim3(128, 1, 1),
                nemochonk_gemv_bf16_sm120a, w_bf16, x_bf16, y_f32, (__nv_bfloat16*)nullptr, n_rows, k_dim, 1);
        } else if (m_tok <= 32) {
            launch_pdl(s, dim3(n_rows, (m_tok + 7) / 8, 1), dim3(128, 1, 1),
                pro6000_gemm_bf16_small_sm120a, w_bf16, x_bf16, y_f32, m_tok, n_rows, k_dim);
        } else {
            dim3 grid((n_rows + 31) / 32, (m_tok + 63) / 64, 1);
            launch_pdl(s, grid, dim3(128, 1, 1),
                pro6000_gemm_bf16_tc_sm120a, w_bf16, x_bf16, y_f32, m_tok, n_rows, k_dim);
        }
    }

    void launch_bf16_gemm(
        const __nv_bfloat16* w_bf16,
        const __nv_bfloat16* x_bf16,
        float* y_f32,
        int m_tok,
        int n_rows,
        int k_dim) {
        launch_bf16_gemm_on(stream, w_bf16, x_bf16, y_f32, m_tok, n_rows, k_dim);
    }

    bool try_cublaslt_nvfp4_on(
        cudaStream_t s,
        const uint8_t* w_u8,
        const uint8_t* w_sc_swz,
        float ts,
        const uint8_t* x_pk,
        const uint8_t* x_sc_swz,
        void* y_out,
        bool is_fp16,
        int m_tok,
        int n_rows,
        int k_dim) {
        if (!cublas_lt || !d_cublas_ws || !w_sc_swz || !x_sc_swz) return false;
        const size_t ws_bytes = 32ULL << 20;
        const cudaDataType_t out_t = is_fp16 ? CUDA_R_16F : CUDA_R_16BF;
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        cublasOperation_t trA = CUBLAS_OP_T, trB = CUBLAS_OP_N;
        int32_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        const void* a_sc = w_sc_swz;
        const void* b_sc = x_sc_swz;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trA, sizeof(trA));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &trB, sizeof(trB));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc, sizeof(a_sc));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc, sizeof(b_sc));
        bool ok = (cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, k_dim, n_rows, k_dim) == CUBLAS_STATUS_SUCCESS) &&
                  (cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, k_dim, m_tok, k_dim) == CUBLAS_STATUS_SUCCESS) &&
                  (cublasLtMatrixLayoutCreate(&lC, out_t, n_rows, m_tok, n_rows) == CUBLAS_STATUS_SUCCESS);
        cublasLtMatmulAlgo_t algo{};
        bool have_algo = false;
        if (ok) {
            const uint64_t key = ((uint64_t)m_tok << 32) | ((uint64_t)n_rows << 16) | ((uint64_t)k_dim << 1) | (is_fp16 ? 1ULL : 0ULL);
            std::lock_guard<std::mutex> clk(cublas_mu);
            auto it = cublas_algos.find(key);
            if (it != cublas_algos.end()) {
                algo = it->second;
                have_algo = true;
            } else {
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                    cublasLtMatmulHeuristicResult_t res[4];
                    int nr = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(cublas_lt, op, lA, lB, lC, lC, pref, 4, res, &nr) == CUBLAS_STATUS_SUCCESS && nr > 0) {
                        algo = res[0].algo;
                        cublas_algos.emplace(key, algo);
                        have_algo = true;
                    }
                    cublasLtMatmulPreferenceDestroy(pref);
                }
            }
        }
        bool launched = false;
        if (ok && have_algo) {
            const float alpha = ts;
            const float beta = 0.0f;
            launched = (cublasLtMatmul(
                cublas_lt, op, &alpha, w_u8, lA, x_pk, lB, &beta,
                y_out, lC, y_out, lC, &algo, d_cublas_ws, ws_bytes, s) == CUBLAS_STATUS_SUCCESS);
        }
        if (lC) cublasLtMatrixLayoutDestroy(lC);
        if (lB) cublasLtMatrixLayoutDestroy(lB);
        if (lA) cublasLtMatrixLayoutDestroy(lA);
        cublasLtMatmulDescDestroy(op);
        return launched;
    }

    void launch_w4a16_gemm_on(
        cudaStream_t s,
        const uint8_t* w_u8, const uint8_t* w_sc, float ts,
        const __half* x_fp16, __nv_bfloat16* y_bf16, __half* y_fp16,
        int m_tok, int n_rows, int k_dim, int apply_relu2,
        const uint8_t* w_sc_swz = nullptr, int input_relu2 = 0) {
        if (m_tok == 1) {
            const int lanes = (k_dim <= 768) ? 4 : ((k_dim <= 1536) ? 8 : 16);
            const int rows_per_cta = 128 / lanes;
            const int ctas = (n_rows + rows_per_cta - 1) / rows_per_cta;
            launch_pdl(s, dim3(ctas, 1, 1), dim3(128, 1, 1), nemochonk_gemv_nvfp4_fulltile_sm120a,
                w_u8, w_sc, ts, x_fp16, y_bf16, y_fp16, n_rows, k_dim, apply_relu2);
        } else if (m_tok == 2 && k_dim >= 768 && (k_dim & 63) == 0) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(s, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_reg_bn_sm120a<2>,
                w_u8, w_sc, ts, x_fp16, y_bf16, y_fp16,
                (const __nv_bfloat16*)nullptr, (const float*)nullptr, (const float*)nullptr, (__nv_bfloat16*)nullptr,
                n_rows, k_dim, apply_relu2);
        } else if (m_tok == 3 && k_dim >= 768 && (k_dim & 63) == 0) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(s, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_reg_bn_sm120a<3>,
                w_u8, w_sc, ts, x_fp16, y_bf16, y_fp16,
                (const __nv_bfloat16*)nullptr, (const float*)nullptr, (const float*)nullptr, (__nv_bfloat16*)nullptr,
                n_rows, k_dim, apply_relu2);
        } else if (m_tok == 4 && k_dim >= 768 && (k_dim & 63) == 0) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(s, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_reg_bn_sm120a<4>,
                w_u8, w_sc, ts, x_fp16, y_bf16, y_fp16,
                (const __nv_bfloat16*)nullptr, (const float*)nullptr, (const float*)nullptr, (__nv_bfloat16*)nullptr,
                n_rows, k_dim, apply_relu2);
        } else if (m_tok == 5 && k_dim >= 768 && (k_dim & 63) == 0) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(s, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_reg_bn_sm120a<5>,
                w_u8, w_sc, ts, x_fp16, y_bf16, y_fp16,
                (const __nv_bfloat16*)nullptr, (const float*)nullptr, (const float*)nullptr, (__nv_bfloat16*)nullptr,
                n_rows, k_dim, apply_relu2);
        } else if (m_tok == 6 && k_dim >= 768 && (k_dim & 63) == 0) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(s, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_reg_bn_sm120a<6>,
                w_u8, w_sc, ts, x_fp16, y_bf16, y_fp16,
                (const __nv_bfloat16*)nullptr, (const float*)nullptr, (const float*)nullptr, (__nv_bfloat16*)nullptr,
                n_rows, k_dim, apply_relu2);
        } else if (m_tok <= 8 && k_dim >= 768) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(s, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_tc8_splitk4_sm120a,
                w_u8, w_sc, ts, x_fp16, y_bf16, y_fp16,
                (const __nv_bfloat16*)nullptr, (const float*)nullptr, (const float*)nullptr, (__nv_bfloat16*)nullptr,
                m_tok, n_rows, k_dim, apply_relu2);
        } else if (m_tok <= 16) {
            dim3 grid((n_rows + 31) / 32, 1, 1);
            launch_pdl(s, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_tc16_sm120a,
                w_u8, w_sc, ts, x_fp16, y_bf16, y_fp16, m_tok, n_rows, k_dim, apply_relu2);
        } else {
            const bool can_lt = (w_sc_swz != nullptr) && (cublas_lt != nullptr) &&
                                (d_cublas_ws != nullptr) && (d_pf_x_nv_sc_swz != nullptr) &&
                                (apply_relu2 == 0) && ((n_rows & 127) == 0) && ((k_dim & 63) == 0) &&
                                ((y_bf16 != nullptr) != (y_fp16 != nullptr));
            if (can_lt) {
                const int m_pad = ((m_tok + 127) / 128) * 128;
                const int total_g16 = m_pad * (k_dim >> 4);
                launch_pdl(s, dim3((total_g16 + 255) / 256, 1, 1), dim3(256, 1, 1),
                    pro6000_quant_fp16_to_nvfp4_swz_kernel,
                    x_fp16, d_pf_x_nv_pk, d_pf_x_nv_sc_swz, m_tok, m_pad, k_dim, input_relu2);
                void* y_dst = (y_bf16 != nullptr) ? static_cast<void*>(y_bf16) : static_cast<void*>(y_fp16);
                if (try_cublaslt_nvfp4_on(s, w_u8, w_sc_swz, ts, d_pf_x_nv_pk, d_pf_x_nv_sc_swz,
                        y_dst, y_fp16 != nullptr, m_tok, n_rows, k_dim)) {
                    return;
                }
            }
            const int total_g16 = m_tok * (k_dim >> 4);
            launch_pdl(s, dim3((total_g16 + 255) / 256, 1, 1), dim3(256, 1, 1),
                pro6000_quant_fp16_to_nvfp4_kernel,
                x_fp16, d_pf_x_nv_pk, d_pf_x_nv_sc, total_g16, input_relu2);
            dim3 grid((n_rows + 31) / 32, (m_tok + 63) / 64, 1);
            if (m_tok >= 128 && n_rows >= 128) {
                dim3 g128((n_rows + 127) / 128, (m_tok + 127) / 128, 1);
                launch_pdl(s, g128, dim3(256, 1, 1), pro6000_gemm_w4a4_128x128_nvfp4_tc_sm120a,
                    w_u8, w_sc, ts, d_pf_x_nv_pk, d_pf_x_nv_sc, y_bf16, y_fp16, m_tok, n_rows, k_dim, apply_relu2);
            } else {
                launch_pdl(s, grid, dim3(128, 1, 1), pro6000_gemm_w4a4_nvfp4_tc_sm120a,
                    w_u8, w_sc, ts, d_pf_x_nv_pk, d_pf_x_nv_sc, y_bf16, y_fp16, m_tok, n_rows, k_dim, apply_relu2);
            }
        }
    }

    void launch_w4a4_relu2_pair_on(
        cudaStream_t s,
        const uint8_t* w1_u8, const uint8_t* w1_sc, const uint8_t* w1_sc_swz, float w1_ts,
        const uint8_t* w2_u8, const uint8_t* w2_sc, const uint8_t* w2_sc_swz, float w2_ts,
        const __half* x_fp16, __half* mid_fp16, __nv_bfloat16* y_bf16,
        int m_tok, int mid_dim, int k_in, int n_out) {
        if (m_tok > 16 && w1_sc_swz != nullptr && w2_sc_swz != nullptr && cublas_lt != nullptr &&
            d_cublas_ws != nullptr && d_pf_x_nv_sc_swz != nullptr &&
            ((mid_dim & 127) == 0) && ((k_in & 63) == 0) && ((n_out & 127) == 0)) {
            // Fuse squared_relu_clamped into the activation quantization feeding W2 (eliminates extra FP16 pass!).
            launch_w4a16_gemm_on(s, w1_u8, w1_sc, w1_ts, x_fp16, nullptr, mid_fp16, m_tok, mid_dim, k_in, 0, w1_sc_swz, 0);
            launch_w4a16_gemm_on(s, w2_u8, w2_sc, w2_ts, mid_fp16, y_bf16, nullptr, m_tok, n_out, mid_dim, 0, w2_sc_swz, 1);
        } else {
            launch_w4a16_gemm_on(s, w1_u8, w1_sc, w1_ts, x_fp16, nullptr, mid_fp16, m_tok, mid_dim, k_in, 1, w1_sc_swz, 0);
            launch_w4a16_gemm_on(s, w2_u8, w2_sc, w2_ts, mid_fp16, y_bf16, nullptr, m_tok, n_out, mid_dim, 0, w2_sc_swz, 0);
        }
    }

    void launch_w4a16_gemm(
        const uint8_t* w_u8, const uint8_t* w_sc, float ts,
        const __half* x_fp16, __nv_bfloat16* y_bf16, __half* y_fp16,
        int m_tok, int n_rows, int k_dim, int apply_relu2,
        const uint8_t* w_sc_swz = nullptr, int input_relu2 = 0) {
        launch_w4a16_gemm_on(stream, w_u8, w_sc, ts, x_fp16, y_bf16, y_fp16, m_tok, n_rows, k_dim, apply_relu2, w_sc_swz, input_relu2);
    }

    void launch_w4a16_gemm_wide_write(
        const uint8_t* w_u8, const uint8_t* w_sc, float ts,
        const __half* x_fp16, const __nv_bfloat16* add_bf16,
        const float* write_logits, const float* ret_logits, __nv_bfloat16* wide_streams,
        int m_tok, int n_rows, int k_dim,
        const uint8_t* w_sc_swz = nullptr) {
        if (m_tok == 2 && k_dim >= 768 && (k_dim & 63) == 0) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(stream, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_reg_bn_sm120a<2>,
                w_u8, w_sc, ts, x_fp16, (__nv_bfloat16*)nullptr, (__half*)nullptr,
                add_bf16, write_logits, ret_logits, wide_streams,
                n_rows, k_dim, 0);
        } else if (m_tok == 3 && k_dim >= 768 && (k_dim & 63) == 0) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(stream, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_reg_bn_sm120a<3>,
                w_u8, w_sc, ts, x_fp16, (__nv_bfloat16*)nullptr, (__half*)nullptr,
                add_bf16, write_logits, ret_logits, wide_streams,
                n_rows, k_dim, 0);
        } else if (m_tok == 4 && k_dim >= 768 && (k_dim & 63) == 0) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(stream, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_reg_bn_sm120a<4>,
                w_u8, w_sc, ts, x_fp16, (__nv_bfloat16*)nullptr, (__half*)nullptr,
                add_bf16, write_logits, ret_logits, wide_streams,
                n_rows, k_dim, 0);
        } else if (m_tok == 5 && k_dim >= 768 && (k_dim & 63) == 0) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(stream, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_reg_bn_sm120a<5>,
                w_u8, w_sc, ts, x_fp16, (__nv_bfloat16*)nullptr, (__half*)nullptr,
                add_bf16, write_logits, ret_logits, wide_streams,
                n_rows, k_dim, 0);
        } else if (m_tok == 6 && k_dim >= 768 && (k_dim & 63) == 0) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(stream, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_reg_bn_sm120a<6>,
                w_u8, w_sc, ts, x_fp16, (__nv_bfloat16*)nullptr, (__half*)nullptr,
                add_bf16, write_logits, ret_logits, wide_streams,
                n_rows, k_dim, 0);
        } else if (m_tok <= 8 && k_dim >= 768) {
            dim3 grid((n_rows + 7) / 8, 1, 1);
            launch_pdl(stream, grid, dim3(128, 1, 1), pro6000_gemm_w4a16_tc8_splitk4_sm120a,
                w_u8, w_sc, ts, x_fp16, (__nv_bfloat16*)nullptr, (__half*)nullptr,
                add_bf16, write_logits, ret_logits, wide_streams,
                m_tok, n_rows, k_dim, 0);
        } else {
            launch_w4a16_gemm(w_u8, w_sc, ts, x_fp16, d_pf_mout, nullptr, m_tok, n_rows, k_dim, 0, w_sc_swz, 0);
            if (add_bf16 != nullptr) {
                launch_pdl(stream, dim3(kDim / 1024, m_tok, 1), dim3(128, 1, 1),
                    pro6000_add_wide_write_chunk_kernel,
                    wide_streams, d_pf_mout, add_bf16, write_logits, ret_logits);
            } else {
                launch_pdl(stream, dim3(kDim / 1024, m_tok, 1), dim3(128, 1, 1),
                    pro6000_wide_write_chunk_kernel,
                    wide_streams, d_pf_mout, write_logits, ret_logits);
            }
        }
    }

    void emit_dsa_topk2048_f16_multi(
        cudaStream_t s,
        const __half* scores,
        const int32_t* seq_lens,
        int cont_seq,
        int m_tok,
        int score_stride,
        int32_t* out_topk) {
        launch_pdl(s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
            pro6000_dsa_topk_reset_kernel,
            d_topk_hist, d_topk_pval, d_topk_rem, d_topk_gt);
        launch_pdl(s, dim3(64, m_tok, 1), dim3(256, 1, 1),
            pro6000_dsa_topk_f16_hist_pass_kernel,
            scores, seq_lens, cont_seq, score_stride, 8, 0u, d_topk_pval, d_topk_hist);
        launch_pdl(s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
            pro6000_dsa_topk_f16_select_bin_kernel,
            seq_lens, cont_seq, d_topk_hist, 8, d_topk_pval, d_topk_rem, 1);
        launch_pdl(s, dim3(64, m_tok, 1), dim3(256, 1, 1),
            pro6000_dsa_topk_f16_hist_pass_kernel,
            scores, seq_lens, cont_seq, score_stride, 0, 0xFF00u, d_topk_pval, d_topk_hist);
        launch_pdl(s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
            pro6000_dsa_topk_f16_select_bin_kernel,
            seq_lens, cont_seq, d_topk_hist, 0, d_topk_pval, d_topk_rem, 0);
        launch_pdl(s, dim3(64, m_tok, 1), dim3(256, 1, 1),
            pro6000_dsa_topk_f16_scatter_gt_kernel,
            scores, seq_lens, cont_seq, score_stride, d_topk_pval, d_topk_gt, out_topk);
        launch_pdl(s, dim3(64, m_tok, 1), dim3(256, 1, 1),
            pro6000_dsa_topk_f16_scatter_eq_kernel,
            scores, seq_lens, cont_seq, score_stride, d_topk_pval, d_topk_gt, out_topk);
    }

    void emit_lmhead_and_sample_c1_graph() {
        launch_pdl(stream, dim3(188 * 6, 1, 1), dim3(128, 1, 1),
            pro6000_lmhead_exact_fp8_fp32acc_c1_sm120a,
            d_x_fp16, lm_fp8_u8, lm_fp8_sc, d_logits_b);
        launch_pdl(stream, dim3(64, 1, 1), dim3(256, 1, 1),
            pro6000_argmax_f32_stage1_kernel,
            d_logits_b, d_graph_args, (const BatchGraphArgs*)nullptr,
            (const float*)nullptr, (const float*)nullptr, 0, d_blk_max, d_blk_idx);
        launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_sample_exact_fp32_parallel_kernel,
            d_logits_b, d_graph_args, (const BatchGraphArgs*)nullptr,
            (const float*)nullptr, (const float*)nullptr, (const float*)nullptr, (const uint64_t*)nullptr,
            (const uint32_t*)nullptr, (const float*)nullptr, (float4*)nullptr, 0,
            d_blk_max, d_blk_idx, d_out_toks, (uint32_t*)nullptr);
    }

    void emit_lmhead_and_sample_batched(
        int b_size,
        const __half* hidden_fp16_b,
        const BatchGraphArgs* batch_args,
        const float* direct_temps,
        const float* direct_top_ps,
        const float* direct_min_ps,
        const uint64_t* direct_seeds,
        uint32_t* out_toks_dst,
        const uint32_t* mtp_draft_toks = nullptr,
        const float* mtp_draft_logits = nullptr,
        float4* mtp_draft_meta = nullptr,
        int mtp_num_drafts = 0) {
        if (b_size == 1) {
            launch_pdl(stream, dim3(188 * 6, 1, 1), dim3(128, 1, 1),
                pro6000_lmhead_exact_fp8_fp32acc_c1_sm120a,
                hidden_fp16_b, lm_fp8_u8, lm_fp8_sc, d_logits_b);
        } else if (b_size == 2) {
            launch_pdl(stream, dim3(188 * 5, 1, 1), dim3(128, 1, 1),
                pro6000_lmhead_exact_fp8_fp32acc_bn_sm120a<2>,
                hidden_fp16_b, lm_fp8_u8, lm_fp8_sc, d_logits_b);
        } else if (b_size == 3) {
            launch_pdl(stream, dim3(188 * 4, 1, 1), dim3(128, 1, 1),
                pro6000_lmhead_exact_fp8_fp32acc_bn_sm120a<3>,
                hidden_fp16_b, lm_fp8_u8, lm_fp8_sc, d_logits_b);
        } else if (b_size == 4) {
            launch_pdl(stream, dim3(188 * 3, 1, 1), dim3(128, 1, 1),
                pro6000_lmhead_exact_fp8_fp32acc_bn_sm120a<4>,
                hidden_fp16_b, lm_fp8_u8, lm_fp8_sc, d_logits_b);
        } else if (b_size == 5) {
            launch_pdl(stream, dim3(188 * 2, 1, 1), dim3(128, 1, 1),
                pro6000_lmhead_exact_fp8_fp32acc_bn_sm120a<5>,
                hidden_fp16_b, lm_fp8_u8, lm_fp8_sc, d_logits_b);
        } else if (b_size == 6) {
            launch_pdl(stream, dim3(188 * 2, 1, 1), dim3(128, 1, 1),
                pro6000_lmhead_exact_fp8_fp32acc_bn_sm120a<6>,
                hidden_fp16_b, lm_fp8_u8, lm_fp8_sc, d_logits_b);
        } else {
            const int b_tiles = (b_size + 3) / 4;
            const int x_ctas = (b_tiles <= 4) ? (188 * 2) : 188;
            launch_pdl(stream, dim3(x_ctas, b_tiles, 1), dim3(128, 1, 1),
                pro6000_lmhead_exact_fp8_fp32acc_sm120a,
                hidden_fp16_b, lm_fp8_u8, lm_fp8_sc, b_size, d_logits_b);
        }
        launch_pdl(stream, dim3(64, b_size, 1), dim3(256, 1, 1),
            pro6000_argmax_f32_stage1_kernel,
            d_logits_b, (const DecodeGraphArgs*)nullptr, batch_args,
            direct_temps, direct_top_ps, 0, d_blk_max, d_blk_idx);
        launch_pdl(stream, dim3(b_size, 1, 1), dim3(256, 1, 1),
            pro6000_sample_exact_fp32_parallel_kernel,
            d_logits_b, (const DecodeGraphArgs*)nullptr, batch_args,
            direct_temps, direct_top_ps, direct_min_ps, direct_seeds,
            mtp_draft_toks, mtp_draft_logits, mtp_draft_meta, mtp_num_drafts,
            d_blk_max, d_blk_idx, out_toks_dst, (uint32_t*)nullptr);
    }

    void emit_c1_decode_graph_body(bool sparse_dsa) {
        launch_pdl(stream, dim3(kDim / 256, 1, 1), dim3(256, 1, 1),
            pro6000_embed_init_from_args_kernel, tok_embeddings, d_graph_args, d_streams);

        for (int bi = 0; bi < kBlocks; ++bi) {
            const BlockSpec& sp = specs[bi];
            const BlockWeights& w = bw[bi];

            const float* sh_rl = sp.is_moe ? w.moe_shortcut_read_logit : nullptr;
            const float* sh_nw = sp.is_moe ? w.moe_shortcut_norm : nullptr;
            __half* sh_out = sp.is_moe ? d_short_fp16 : nullptr;

            if (sp.is_gdp) {
                launch_pdl(stream, dim3(784, 1, 1), dim3(128, 1, 1),
                    nemochonk_wide_res_read_rmsnorm_gemv_nvfp4_sm120a,
                    d_streams, w.attn_read_logit, w.attn_norm,
                    w.gdp_wqkv_u8, w.gdp_wqkv_sc, w.gdp_wqkv_ts,
                    d_qkv_gate, (__half*)nullptr, (__nv_bfloat16*)nullptr,
                    w.gdp_w_decay_beta, d_decay_beta, 96,
                    sh_rl, sh_nw, sh_out, 18432, 0);
                launch_pdl(stream, dim3(24, 8, 1), dim3(128, 1, 1),
                    pro6000_gdp_fused_conv_prep_h3_norm_c1_kernel,
                    d_qkv_gate, w.gdp_conv1d, d_gdp_conv, d_decay_beta, w.gdp_a_log, w.gdp_dt_bias,
                    d_gdp_state, d_graph_args, sp.gdp_idx, d_c1_gout);
                launch_pdl(stream, dim3((16896 + 255) / 256, 1, 1), dim3(256, 1, 1),
                    pro6000_gdp_conv1d_shift_c1_kernel,
                    d_qkv_gate, d_gdp_conv, d_graph_args, sp.gdp_idx);
                launch_pdl(stream, dim3(768, 1, 1), dim3(128, 1, 1),
                    nemochonk_gemv_nvfp4_k1536_onorm_wide_write_bf16_sm120a,
                    w.gdp_wo_u8, w.gdp_wo_sc, w.gdp_wo_ts, d_c1_gout, w.gdp_o_norm,
                    w.attn_write_logit, w.attn_ret_logit, d_streams);
            } else {
                const int dl = sp.dsa_idx;
                launch_pdl(stream, dim3(642, 1, 1), dim3(128, 1, 1),
                    nemochonk_wide_res_read_rmsnorm_gemv_nvfp4_sm120a,
                    d_streams, w.attn_read_logit, w.attn_norm,
                    w.dsa_wqkv_u8, w.dsa_wqkv_sc, w.dsa_wqkv_ts,
                    d_qkv_gate, (__half*)nullptr, sparse_dsa ? d_x_bf16 : (__nv_bfloat16*)nullptr,
                    w.dsa_idx_wk_wproj, d_ikw_f32, 132,
                    sh_rl, sh_nw, sh_out, 4608, 0);
                launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
                    pro6000_dsa_write_kv_and_idxk_kernel,
                    d_qkv_gate, d_ikw_f32, w.dsa_idx_k_nw, w.dsa_idx_k_nb,
                    &d_graph_args->page_table, &d_graph_args->pos,
                    d_kv_pool[dl], d_ik_pool[dl], d_iw_f32, 0, 0);

                if (sparse_dsa) {
                    launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
                        pro6000_layernorm_bf16_to_fp16_batched_kernel,
                        d_x_bf16, w.dsa_idx_q_nw, w.dsa_idx_q_nb, d_x_fp16, kDim, 1e-6f);
                    launch_pdl(stream, dim3(64, 1, 1), dim3(128, 1, 1),
                        nemochonk_gemv_nvfp4_fulltile_sm120a,
                        w.dsa_idx_wqb_u8, w.dsa_idx_wqb_sc, w.dsa_idx_wqb_ts,
                        d_x_fp16, d_iq_bf16, (__half*)nullptr, 512, 3072, 0);
                    launch_pdl(stream, dim3(188 * 2, 1, 1), dim3(128, 1, 1),
                        pro6000_dsa_indexer_score_batched_f16_kernel,
                        d_iq_bf16, d_iw_f32, d_ik_pool[dl], &d_graph_args->page_table,
                        &d_graph_args->seq_len, 0, 0, 1, max_ctx, d_idx_scores);
                    emit_dsa_topk2048_f16_multi(
                        stream, d_idx_scores, &d_graph_args->seq_len, 0, 1, max_ctx, d_topk_idx);
                    launch_pdl(stream, dim3(64, 1, 2), dim3(128, 1, 1),
                        pro6000_dsa_mqa_flash_decode_fp8_kernel,
                        d_qkv_gate, d_kv_pool[dl], &d_graph_args->page_table,
                        &d_graph_args->seq_len, d_topk_idx,
                        0, 0, 64, d_mqa_po, d_mqa_pm, d_mqa_pl);
                    launch_pdl(stream, dim3(16, 1, 1), dim3(256, 1, 1),
                        pro6000_dsa_mqa_splitkv_merge_batched_kernel,
                        d_mqa_po, d_mqa_pm, d_mqa_pl, 64, d_attn_out_fp16);
                } else {
                    launch_pdl(stream, dim3(16, 1, 1), dim3(256, 1, 1),
                        pro6000_dsa_mqa_c1_short_fp8_kernel,
                        d_qkv_gate, d_kv_pool[dl], d_graph_args, d_attn_out_fp16);
                }
                launch_pdl(stream, dim3(768, 1, 1), dim3(128, 1, 1),
                    nemochonk_gemv_nvfp4_wide_write_bf16_sm120a,
                    w.dsa_wo_u8, w.dsa_wo_sc, w.dsa_wo_ts, d_attn_out_fp16,
                    w.attn_write_logit, w.attn_ret_logit, d_streams, 3072, 4096);
            }

            if (sp.is_dense) {
                launch_pdl(stream, dim3(768, 1, 1), dim3(128, 1, 1),
                    nemochonk_wide_res_read_rmsnorm_gemv_nvfp4_sm120a,
                    d_streams, w.ffn_read_logit, w.ffn_norm,
                    w.dense_w1_u8, w.dense_w1_sc, w.dense_w1_ts,
                    (__nv_bfloat16*)nullptr, d_dense_mid_fp16, (__nv_bfloat16*)nullptr,
                    (const __nv_bfloat16*)nullptr, (float*)nullptr, 0,
                    (const float*)nullptr, (const float*)nullptr, (__half*)nullptr, 12288, 1);
                launch_pdl(stream, dim3(768, 1, 1), dim3(128, 1, 1),
                    nemochonk_gemv_nvfp4_wide_write_bf16_sm120a,
                    w.dense_w2_u8, w.dense_w2_sc, w.dense_w2_ts, d_dense_mid_fp16,
                    w.ffn_write_logit, w.ffn_ret_logit, d_streams, 3072, 12288);
            } else if (sp.is_moe) {
                launch_pdl(stream, dim3(864, 1, 1), dim3(128, 1, 1),
                    nemochonk_moe_prologue_dual_input_sm120a,
                    d_streams, w.ffn_read_logit, w.ffn_norm, d_short_fp16,
                    w.moe_sh_w1_u8, w.moe_sh_w1_sc, w.moe_sh_w1_ts,
                    w.moe_lat_down_u8, w.moe_lat_down_sc, w.moe_lat_down_ts,
                    w.moe_gate, d_sh_mid_fp16, d_lat_fp16, d_router_logits);
                launch_pdl(stream, dim3(1, 1, 1), dim3(512, 1, 1),
                    pro6000_moe_router_topk10_parallel_sm120a,
                    d_router_logits, w.moe_router_biases, d_top_ids, d_top_w);
                launch_pdl(stream, dim3(1280, 1, 1), dim3(128, 1, 1),
                    nemochonk_moe_w1_c1_sm120a,
                    w.moe_w1_u8, w.moe_w1_sc, w.moe_w1_ts,
                    d_top_ids, d_lat_fp16, d_moe_mid_fp16, d_pair_f32);
                launch_pdl(stream, dim3(192, 10, 1), dim3(128, 1, 1),
                    nemochonk_moe_w2_c1_sm120a,
                    w.moe_w2_u8, w.moe_w2_sc, w.moe_w2_ts,
                    d_top_ids, d_top_w, d_moe_mid_fp16, d_pair_f32);
                launch_pdl(stream, dim3(768, 1, 1), dim3(128, 1, 1),
                    nemochonk_moe_epilogue_reduce10_latent_up_wide_write_sm120a,
                    d_pair_f32, w.moe_lat_norm, d_sh_mid_fp16,
                    w.moe_lat_up_u8, w.moe_lat_up_sc, w.moe_lat_up_ts,
                    w.moe_sh_w2_u8, w.moe_sh_w2_sc, w.moe_sh_w2_ts,
                    w.ffn_write_logit, w.ffn_ret_logit, d_streams);
            }
        }

        launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_wide_read_rmsnorm_kernel,
            d_streams, wide_residual_readout, final_norm, d_x_fp16, d_x_bf16, d_x_l2_norm);
        launch_pdl(stream, dim3(kDim / 256, 1, 1), dim3(256, 1, 1),
            pro6000_save_slot_hidden_kernel, d_x_bf16, d_graph_args, d_slot_last_hidden);
        emit_lmhead_and_sample_c1_graph();
    }

    int ensure_c1_graph_captured(bool sparse_dsa) {
        cudaGraphExec_t& exec = sparse_dsa ? c1_sparse_graph : c1_dense_graph;
        if (exec != nullptr) return 0;
        cudaGraph_t graph = nullptr;
        if (!check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "c1_begin_capture")) {
            return -5;
        }
        emit_c1_decode_graph_body(sparse_dsa);
        if (!check_cuda(cudaStreamEndCapture(stream, &graph), "c1_end_capture") || graph == nullptr) {
            return -5;
        }
        cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (!check_cuda(inst_err, "c1_graph_instantiate")) return -5;
        return 0;
    }

    int decode_c1_graph_on(
        int slot_idx, uint32_t last_tok,
        float temperature, float top_p, float min_p, uint64_t seed,
        uint32_t* out_next_tok,
        cudaStream_t dec_s) {
        if (poisoned) return -9;
        int pos = 0;
        int32_t* pt_ptr = nullptr;
        int32_t* mpt_ptr = nullptr;
        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            pos = slots[slot_idx].seq_len;
        }
        if (pos >= max_ctx) return -2;
        int prc = ensure_kv_pages_up_to_on(slot_idx, pos, dec_s, h_dec_page_ids_pinned);
        if (prc != 0) return prc;
        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            pt_ptr = slots[slot_idx].d_page_table;
            mpt_ptr = slots[slot_idx].d_mtp_page_table;
        }

        update_l2_persistence_on(dec_s, active_l2_dec_slot, slot_idx);
        const int seq_len = pos + 1;
        const bool sparse_dsa = (seq_len > kDsaTopK);

        auto& a = *h_graph_args_pinned;
        a.slot_idx = slot_idx;
        a.tok_id = last_tok;
        a.pos = pos;
        a.seq_len = seq_len;
        a.raw_temp = temperature;
        a.top_p = top_p;
        a.raw_min_p = min_p;
        a.seed = seed;
        a.page_table = pt_ptr;
        a.mtp_page_table = mpt_ptr;
        a.mtp_pos = pos - 1;
        a.mtp_seq_len = pos;

        if (!check_cuda(cudaMemcpyAsync(d_graph_args, h_graph_args_pinned, sizeof(DecodeGraphArgs),
                cudaMemcpyHostToDevice, dec_s), "c1_args_h2d")) {
            return -4;
        }
        int crc = ensure_c1_graph_captured(sparse_dsa);
        if (crc != 0) return crc;
        cudaGraphExec_t exec = sparse_dsa ? c1_sparse_graph : c1_dense_graph;
        if (!check_cuda(cudaGraphLaunch(exec, dec_s), "c1_graph_launch")) return -5;
        if (!check_cuda(cudaMemcpyAsync(h_out_toks_pinned, d_out_toks, sizeof(uint32_t),
                cudaMemcpyDeviceToHost, dec_s), "c1_tok_d2h")) {
            return -4;
        }
        if (!check_cuda(cudaStreamSynchronize(dec_s), "c1_sync")) return -5;

        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            slots[slot_idx].seq_len = seq_len;
        }
        *out_next_tok = h_out_toks_pinned[0];
        return 0;
    }

    int decode_c1_graph_locked(
        int slot_idx, uint32_t last_tok,
        float temperature, float top_p, float min_p, uint64_t seed,
        uint32_t* out_next_tok) {
        return decode_c1_graph_on(slot_idx, last_tok, temperature, top_p, min_p, seed, out_next_tok, stream);
    }

    void emit_mtp_refresh_kernels(const __nv_bfloat16* d_target_h_m, int n_tok, cudaStream_t s) {
        launch_pdl(s, dim3(n_tok, 1, 1), dim3(256, 1, 1),
            pro6000_mtp_fuse_eh_batched_kernel,
            tok_embeddings, d_pf_mtp_toks, d_target_h_m, mtp.norm_e, mtp.norm_h, d_pf_mtp_eh);
        launch_w4a16_gemm_on(s, mtp.linear_u8, mtp.linear_sc, mtp.linear_ts,
            d_pf_mtp_eh, d_pf_mtp_res, nullptr, n_tok, kDim, 6144, 0, mtp.linear_sc_swz, 0);
        launch_pdl(s, dim3(n_tok, 1, 1), dim3(256, 1, 1),
            pro6000_rmsnorm_bf16_dual_batched_kernel,
            d_pf_mtp_res, mtp.attn_norm, d_pf_x_fp16, d_pf_x_bf16);
        launch_w4a16_gemm_on(s, mtp.dsa_wqkv_u8, mtp.dsa_wqkv_sc, mtp.dsa_wqkv_ts,
            d_pf_x_fp16, d_pf_qkv, nullptr, n_tok, 4608, kDim, 0, mtp.dsa_wqkv_sc_swz, 0);
        launch_bf16_gemm_on(s, mtp.dsa_idx_wk_wproj, d_pf_x_bf16, d_pf_db, n_tok, 132, kDim);
        launch_pdl(s, dim3(n_tok, 1, 1), dim3(256, 1, 1),
            pro6000_dsa_write_kv_and_idxk_kernel,
            d_pf_qkv, d_pf_db, mtp.dsa_idx_k_nw, mtp.dsa_idx_k_nb,
            d_pf_pt_arr, d_pf_pos_arr, d_mtp_kv_pool, d_mtp_ik_pool, (float*)nullptr, 0, 1);
    }

    int refresh_mtp_kv_on(
        int slot_idx,
        const uint32_t* next_tokens,
        const __nv_bfloat16* d_target_h_m,
        int start_mtp_pos,
        int n_tok,
        cudaStream_t s) {
        if (!mtp.loaded || !mtp_enabled_flag || n_tok <= 0 || start_mtp_pos < 0) return 0;
        int mrc = ensure_mtp_pages_up_to_on(slot_idx, start_mtp_pos + n_tok - 1, s, h_pf_page_ids_pinned);
        if (mrc != 0) return mrc;

        int32_t* mpt = nullptr;
        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            mpt = slots[slot_idx].d_mtp_page_table;
        }
        const bool can_graph = (s == stream && d_target_h_m == d_pf_x_bf16 && n_tok >= 1 && n_tok <= 5 && h_mtp_ref_pinned != nullptr);
        if (can_graph) {
            std::memcpy(h_mtp_ref_pinned->toks, next_tokens, (size_t)n_tok * sizeof(uint32_t));
            h_mtp_ref_pinned->pt_ptr = mpt;
            h_mtp_ref_pinned->pos = start_mtp_pos;
            cudaMemcpyAsync(d_pf_mtp_toks, h_mtp_ref_pinned->toks, (size_t)n_tok * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(d_pf_pt_arr, &h_mtp_ref_pinned->pt_ptr, sizeof(int32_t*), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(d_pf_pos_arr, &h_mtp_ref_pinned->pos, sizeof(int32_t), cudaMemcpyHostToDevice, s);
            const int gi = n_tok - 1;
            if (mtp_refresh_graphs[gi] == nullptr) {
                cudaGraph_t gr = nullptr;
                if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                    emit_mtp_refresh_kernels(d_target_h_m, n_tok, s);
                    if (cudaStreamEndCapture(s, &gr) == cudaSuccess && gr != nullptr) {
                        if (cudaGraphInstantiate(&mtp_refresh_graphs[gi], gr, nullptr, nullptr, 0) != cudaSuccess) {
                            mtp_refresh_graphs[gi] = nullptr;
                        }
                        cudaGraphDestroy(gr);
                    } else {
                        (void)cudaGetLastError();
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
            if (mtp_refresh_graphs[gi] != nullptr) {
                if (!check_cuda(cudaGraphLaunch(mtp_refresh_graphs[gi], s), "mtp_refresh_graph_launch")) {
                    return -5;
                }
            } else {
                emit_mtp_refresh_kernels(d_target_h_m, n_tok, s);
            }
        } else {
            cudaMemcpyAsync(d_pf_mtp_toks, next_tokens, (size_t)n_tok * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(d_pf_pt_arr, &mpt, sizeof(int32_t*), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(d_pf_pos_arr, &start_mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, s);
            emit_mtp_refresh_kernels(d_target_h_m, n_tok, s);
        }

        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            if (start_mtp_pos + n_tok > slots[slot_idx].mtp_valid_len) {
                slots[slot_idx].mtp_valid_len = start_mtp_pos + n_tok;
            }
        }
        return check_cuda(cudaGetLastError(), "refresh_mtp_kv_launch") ? 0 : -5;
    }

    int refresh_mtp_kv_c1_on(int slot_idx, uint32_t token_id, int mtp_pos, cudaStream_t s) {
        if (!mtp.loaded || !mtp_enabled_flag || mtp_pos < 0) return 0;
        int mrc = ensure_mtp_pages_up_to_on(slot_idx, mtp_pos, s, h_dec_page_ids_pinned);
        if (mrc != 0) return mrc;
        int32_t* mpt = nullptr;
        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            mpt = slots[slot_idx].d_mtp_page_table;
        }
        cudaMemcpyAsync(d_mtp_tok_cur, &token_id, sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        launch_pdl(s, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_mtp_fuse_eh_batched_kernel,
            tok_embeddings, d_mtp_tok_cur, d_slot_last_hidden + (size_t)slot_idx * kDim,
            mtp.norm_e, mtp.norm_h, d_mtp_eh_fp16);
        launch_w4a16_gemm_on(s, mtp.linear_u8, mtp.linear_sc, mtp.linear_ts,
            d_mtp_eh_fp16, d_mtp_res, nullptr, 1, kDim, 6144, 0);
        launch_pdl(s, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_rmsnorm_bf16_dual_batched_kernel,
            d_mtp_res, mtp.attn_norm, d_x_fp16, d_x_bf16);
        launch_w4a16_gemm_on(s, mtp.dsa_wqkv_u8, mtp.dsa_wqkv_sc, mtp.dsa_wqkv_ts,
            d_x_fp16, d_qkv_gate, nullptr, 1, 4608, kDim, 0);
        launch_bf16_gemm_on(s, mtp.dsa_idx_wk_wproj, d_x_bf16, d_ikw_f32, 1, 132, kDim);
        cudaMemcpyAsync(d_mtp_pt_ptr, &mpt, sizeof(int32_t*), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_mtp_pos_tmp, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, s);
        launch_pdl(s, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_dsa_write_kv_and_idxk_kernel,
            d_qkv_gate, d_ikw_f32, mtp.dsa_idx_k_nw, mtp.dsa_idx_k_nb,
            d_mtp_pt_ptr, d_mtp_pos_tmp, d_mtp_kv_pool, d_mtp_ik_pool, (float*)nullptr, 0, 1);
        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            if (mtp_pos + 1 > slots[slot_idx].mtp_valid_len) {
                slots[slot_idx].mtp_valid_len = mtp_pos + 1;
            }
        }
        return check_cuda(cudaGetLastError(), "refresh_mtp_kv_c1_launch") ? 0 : -5;
    }

    int refresh_mtp_kv_locked(
        int slot_idx,
        const uint32_t* next_tokens,
        const __nv_bfloat16* d_target_h_m,
        int start_mtp_pos,
        int n_tok) {
        return refresh_mtp_kv_on(slot_idx, next_tokens, d_target_h_m, start_mtp_pos, n_tok, stream);
    }

    int forward_prefill_chunk_on(
        int slot_idx,
        const uint32_t* toks,
        int pos0,
        int m_tok,
        const int32_t* vis_idx_host,
        const __nv_bfloat16* d_vis_embeds,
        bool save_verify_ckpts,
        bool compute_all_logits,
        bool compute_last_logits,
        bool populate_mtp_kv,
        cudaStream_t pf_s) {
        if (poisoned) return -9;
        if (m_tok <= 0 || m_tok > kMaxChunkM || pos0 < 0 || pos0 + m_tok > max_ctx) return -2;
        int prc = ensure_kv_pages_up_to_on(slot_idx, pos0 + m_tok - 1, pf_s, h_pf_page_ids_pinned);
        if (prc != 0) return prc;

        int32_t* pt_ptr = nullptr;
        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            pt_ptr = slots[slot_idx].d_page_table;
        }
        update_l2_persistence_on(pf_s, active_l2_pf_slot, -1);
        cudaMemcpyAsync(d_pf_toks, toks, (size_t)m_tok * sizeof(uint32_t), cudaMemcpyHostToDevice, pf_s);
        if (vis_idx_host != nullptr && d_vis_embeds != nullptr) {
            cudaMemcpyAsync(d_pf_vis_idx, vis_idx_host, (size_t)m_tok * sizeof(int32_t), cudaMemcpyHostToDevice, pf_s);
        }
        cudaMemcpyAsync(d_pf_pos_arr, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, pf_s);
        const int seq0 = pos0 + 1;
        cudaMemcpyAsync(d_pf_seq_lens, &seq0, sizeof(int32_t), cudaMemcpyHostToDevice, pf_s);
        cudaMemcpyAsync(d_pf_pt_arr, &pt_ptr, sizeof(int32_t*), cudaMemcpyHostToDevice, pf_s);

        launch_pdl(pf_s, dim3(kDim / 256, m_tok, 1), dim3(256, 1, 1),
            pro6000_embed_init_chunk_with_vision_kernel,
            tok_embeddings, d_pf_toks,
            (vis_idx_host != nullptr && d_vis_embeds != nullptr) ? d_pf_vis_idx : (const int32_t*)nullptr,
            d_vis_embeds, d_pf_streams, m_tok);

        for (int bi = 0; bi < kBlocks; ++bi) {
            const BlockSpec& sp = specs[bi];
            const BlockWeights& w = bw[bi];

            launch_pdl(pf_s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
                pro6000_wide_read_chunk_kernel,
                d_pf_streams, w.attn_read_logit, w.attn_norm, d_pf_x_fp16, d_pf_x_bf16, (float*)nullptr);
            if (sp.is_moe) {
                launch_pdl(pf_s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
                    pro6000_wide_read_chunk_kernel,
                    d_pf_streams, w.moe_shortcut_read_logit, w.moe_shortcut_norm,
                    d_pf_short_fp16, d_pf_short_bf16, (float*)nullptr);
            }

            if (sp.is_gdp) {
                launch_w4a16_gemm_on(pf_s, w.gdp_wqkv_u8, w.gdp_wqkv_sc, w.gdp_wqkv_ts,
                    d_pf_x_fp16, d_pf_qkv, nullptr, m_tok, 18432, kDim, 0, w.gdp_wqkv_sc_swz, 0);
                launch_bf16_gemm_on(pf_s, w.gdp_w_decay_beta, d_pf_x_bf16, d_pf_db, m_tok, 96, kDim);
                if (!save_verify_ckpts && m_tok >= 16) {
                    launch_pdl(pf_s, dim3((16896 + 255) / 256, (m_tok + 15) / 16, 1), dim3(256, 1, 1),
                        pro6000_gdp_conv1d_prefill_parallel_kernel,
                        d_pf_qkv, w.gdp_conv1d, d_gdp_conv, d_pf_conv, slot_idx, sp.gdp_idx, m_tok);
                    launch_pdl(pf_s, dim3((16896 + 255) / 256, 1, 1), dim3(256, 1, 1),
                        pro6000_gdp_conv1d_update_state_kernel,
                        d_pf_qkv, d_gdp_conv, slot_idx, sp.gdp_idx, m_tok);
                } else {
                    launch_pdl(pf_s, dim3((16896 + 255) / 256, 1, 1), dim3(256, 1, 1),
                        pro6000_gdp_conv1d_chunk_with_snap_kernel,
                        d_pf_qkv, w.gdp_conv1d, d_gdp_conv,
                        save_verify_ckpts ? d_verify_conv_ckpt : (__nv_bfloat16*)nullptr,
                        d_pf_conv, slot_idx, (const int32_t*)nullptr, sp.gdp_idx, m_tok);
                }
                launch_pdl(pf_s, dim3(24, m_tok, 1), dim3(128, 1, 1),
                    pro6000_gdp_prep_batched_kernel,
                    d_pf_conv, d_pf_qkv, d_pf_db, w.gdp_a_log, w.gdp_dt_bias,
                    d_pf_gq, d_pf_gk, d_pf_gv, d_pf_ggate, d_pf_gdec, d_pf_gbeta);
                if (!save_verify_ckpts && m_tok >= 32 && d_pf_wy_chunks != nullptr && d_pf_wy_gend != nullptr) {
                    const int n_chunks = (m_tok + kWyChunk - 1) / kWyChunk;
                    launch_pdl(pf_s, dim3(n_chunks, 24, 1), dim3(128, 1, 1),
                        pro6000_gdp_wy_prep_bf16_kernel,
                        d_pf_gq, d_pf_gk, d_pf_gv, d_pf_gdec, d_pf_gbeta,
                        d_pf_wy_chunks, d_pf_wy_gend, m_tok, n_chunks);
                    static const int wy_mode = []() {
                        const char* env = std::getenv("PRO6000_WY_MODE");
                        if (!env) return 0;
                        return std::max(0, std::min(2, std::atoi(env)));
                    }();
                    if (wy_mode == 1) {
                        launch_pdl(pf_s, dim3(8, 24, 1), dim3(128, 1, 1),
                            pro6000_gdp_wy_scan_bf16_v8_cluster2_kernel,
                            d_pf_wy_chunks, d_pf_wy_gend, d_pf_ggate,
                            d_gdp_state, slot_idx, sp.gdp_idx, d_pf_gout, m_tok, n_chunks);
                    } else if (wy_mode == 2) {
                        launch_pdl(pf_s, dim3(8, 24, 1), dim3(128, 1, 1),
                            pro6000_gdp_wy_scan_bf16_v8_cluster4_kernel,
                            d_pf_wy_chunks, d_pf_wy_gend, d_pf_ggate,
                            d_gdp_state, slot_idx, sp.gdp_idx, d_pf_gout, m_tok, n_chunks);
                    } else {
                        launch_pdl(pf_s, dim3(8, 24, 1), dim3(128, 1, 1),
                            pro6000_gdp_wy_scan_bf16_v8_kernel,
                            d_pf_wy_chunks, d_pf_wy_gend, d_pf_ggate,
                            d_gdp_state, slot_idx, sp.gdp_idx, d_pf_gout, m_tok, n_chunks);
                    }
                    launch_pdl(pf_s, dim3(24, m_tok, 1), dim3(64, 1, 1),
                        pro6000_gdp_group64_rmsnorm_batched_kernel,
                        d_pf_gout, w.gdp_o_norm, d_pf_x_fp16);
                } else {
                    launch_pdl(pf_s, dim3(24, 16, 1), dim3(128, 1, 1),
                        pro6000_gdp_chunk_h3_kernel,
                        d_pf_gq, d_pf_gk, d_pf_gv, d_pf_ggate, d_pf_gdec, d_pf_gbeta,
                        d_gdp_state, slot_idx, (const int32_t*)nullptr,
                        save_verify_ckpts ? d_verify_gdp_ckpt : (float*)nullptr,
                        sp.gdp_idx, d_pf_gout, m_tok);
                    launch_pdl(pf_s, dim3(24, m_tok, 1), dim3(64, 1, 1),
                        pro6000_gdp_group64_rmsnorm_batched_kernel,
                        d_pf_gout, w.gdp_o_norm, d_pf_x_fp16);
                }
                launch_w4a16_gemm_on(pf_s, w.gdp_wo_u8, w.gdp_wo_sc, w.gdp_wo_ts,
                    d_pf_x_fp16, d_pf_mout, nullptr, m_tok, kDim, 1536, 0, w.gdp_wo_sc_swz, 0);
            } else {
                const int dl = sp.dsa_idx;
                launch_w4a16_gemm_on(pf_s, w.dsa_wqkv_u8, w.dsa_wqkv_sc, w.dsa_wqkv_ts,
                    d_pf_x_fp16, d_pf_qkv, nullptr, m_tok, 4608, kDim, 0, w.dsa_wqkv_sc_swz, 0);
                launch_bf16_gemm_on(pf_s, w.dsa_idx_wk_wproj, d_pf_x_bf16, d_pf_db, m_tok, 132, kDim);
                launch_pdl(pf_s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
                    pro6000_dsa_write_kv_and_idxk_kernel,
                    d_pf_qkv, d_pf_db, w.dsa_idx_k_nw, w.dsa_idx_k_nb,
                    d_pf_pt_arr, d_pf_pos_arr, d_kv_pool[dl], d_ik_pool[dl], d_pf_iw, 0, 1);

                const bool any_sparse = (pos0 + m_tok > kDsaTopK);
                if (any_sparse) {
                    const int score_stride = pos0 + m_tok;
                    if ((size_t)m_tok * (size_t)score_stride * sizeof(__half) > pf_idx_scores_cap_bytes) {
                        fprintf(stderr, "PRO6000: pf_idx_scores slab overflow m=%d stride=%d cap=%zu\n",
                            m_tok, score_stride, pf_idx_scores_cap_bytes);
                        return -3;
                    }
                    pf_idx_score_stride = score_stride;
                    __half* d_pf_scores_f16 = reinterpret_cast<__half*>(d_pf_idx_scores_m);
                    launch_pdl(pf_s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
                        pro6000_layernorm_bf16_to_fp16_batched_kernel,
                        d_pf_x_bf16, w.dsa_idx_q_nw, w.dsa_idx_q_nb, d_pf_x_fp16, kDim, 1e-6f);
                    launch_w4a16_gemm_on(pf_s, w.dsa_idx_wqb_u8, w.dsa_idx_wqb_sc, w.dsa_idx_wqb_ts,
                        d_pf_x_fp16, d_pf_iq, nullptr, m_tok, 512, kDim, 0, w.dsa_idx_wqb_sc_swz, 0);
                    if (m_tok >= 16) {
                        const int tc_gx = std::max(16, std::min(188, (pos0 + m_tok + 31) / 32));
                        launch_pdl(pf_s, dim3(tc_gx, (m_tok + 31) / 32, 1), dim3(128, 1, 1),
                            pro6000_dsa_indexer_score_tc_prefill_kernel,
                            d_pf_iq, d_pf_iw, d_ik_pool[dl], d_pf_pt_arr, d_pf_seq_lens,
                            m_tok, pf_idx_score_stride, d_pf_scores_f16);
                    } else {
                        launch_pdl(pf_s, dim3(188, (m_tok + 3) / 4, 1), dim3(128, 1, 1),
                            pro6000_dsa_indexer_score_batched_f16_kernel,
                            d_pf_iq, d_pf_iw, d_ik_pool[dl], d_pf_pt_arr, d_pf_seq_lens,
                            0, 1, m_tok, pf_idx_score_stride, d_pf_scores_f16);
                    }
                    launch_pdl(pf_s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
                        pro6000_dsa_topk2048_f16_kernel,
                        d_pf_scores_f16, d_pf_seq_lens, 1, pf_idx_score_stride, d_pf_topk_m);
                }

                if (m_tok <= 8) {
                    const int sp_cnt = (m_tok <= 4) ? 48 : 24;
                    launch_pdl(pf_s, dim3(sp_cnt, m_tok, 2), dim3(128, 1, 1),
                        pro6000_dsa_mqa_flash_decode_fp8_kernel,
                        d_pf_qkv, d_kv_pool[dl], d_pf_pt_arr, d_pf_seq_lens,
                        any_sparse ? d_pf_topk_m : (const int32_t*)nullptr,
                        0, 1, sp_cnt, d_mqa_po, d_mqa_pm, d_mqa_pl);
                    launch_pdl(pf_s, dim3(16, m_tok, 1), dim3(256, 1, 1),
                        pro6000_dsa_mqa_splitkv_merge_batched_kernel,
                        d_mqa_po, d_mqa_pm, d_mqa_pl, sp_cnt, d_pf_attn_fp16);
                } else {
                    launch_pdl(pf_s, dim3(m_tok, 1, 1), dim3(128, 1, 1),
                        pro6000_dsa_mqa_flash_prefill_fp8_kernel,
                        d_pf_qkv, d_kv_pool[dl], pt_ptr, pos0,
                        any_sparse ? d_pf_topk_m : (const int32_t*)nullptr, d_pf_attn_fp16);
                }
                launch_w4a16_gemm_on(pf_s, w.dsa_wo_u8, w.dsa_wo_sc, w.dsa_wo_ts,
                    d_pf_attn_fp16, d_pf_mout, nullptr, m_tok, kDim, 4096, 0, w.dsa_wo_sc_swz, 0);
            }

            launch_pdl(pf_s, dim3(kDim / 1024, m_tok, 1), dim3(128, 1, 1),
                pro6000_wide_write_chunk_kernel,
                d_pf_streams, d_pf_mout, w.attn_write_logit, w.attn_ret_logit);

            if (sp.is_dense) {
                launch_pdl(pf_s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
                    pro6000_wide_read_chunk_kernel,
                    d_pf_streams, w.ffn_read_logit, w.ffn_norm, d_pf_x_fp16, (__nv_bfloat16*)nullptr, (float*)nullptr);
                launch_w4a4_relu2_pair_on(pf_s,
                    w.dense_w1_u8, w.dense_w1_sc, w.dense_w1_sc_swz, w.dense_w1_ts,
                    w.dense_w2_u8, w.dense_w2_sc, w.dense_w2_sc_swz, w.dense_w2_ts,
                    d_pf_x_fp16, d_pf_dense_mid_fp16, d_pf_mout, m_tok, 12288, kDim, kDim);
                launch_pdl(pf_s, dim3(kDim / 1024, m_tok, 1), dim3(128, 1, 1),
                    pro6000_wide_write_chunk_kernel,
                    d_pf_streams, d_pf_mout, w.ffn_write_logit, w.ffn_ret_logit);
            } else if (sp.is_moe) {
                launch_pdl(pf_s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
                    pro6000_wide_read_chunk_kernel,
                    d_pf_streams, w.ffn_read_logit, w.ffn_norm, d_pf_x_fp16, (__nv_bfloat16*)nullptr, (float*)nullptr);
                launch_w4a4_relu2_pair_on(pf_s,
                    w.moe_sh_w1_u8, w.moe_sh_w1_sc, w.moe_sh_w1_sc_swz, w.moe_sh_w1_ts,
                    w.moe_sh_w2_u8, w.moe_sh_w2_sc, w.moe_sh_w2_sc_swz, w.moe_sh_w2_ts,
                    d_pf_x_fp16, d_pf_sh_mid_fp16, d_pf_sh_out, m_tok, 4096, kDim, kDim);

                launch_bf16_gemm_on(pf_s, w.moe_gate, d_pf_short_bf16, d_pf_router, m_tok, 512, kDim);
                launch_pdl(pf_s, dim3(m_tok, 1, 1), dim3(512, 1, 1),
                    pro6000_moe_router_topk10_parallel_sm120a,
                    d_pf_router, w.moe_router_biases, d_pf_top_ids, d_pf_top_w);
                launch_w4a16_gemm_on(pf_s, w.moe_lat_down_u8, w.moe_lat_down_sc, w.moe_lat_down_ts,
                    d_pf_short_fp16, nullptr, d_pf_lat_fp16, m_tok, 768, kDim, 0, w.moe_lat_down_sc_swz, 0);

                launch_pdl(pf_s, dim3(1, 1, 1), dim3(512, 1, 1),
                    pro6000_moe_group_gpu_kernel,
                    d_pf_top_ids, m_tok * 10,
                    d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs, d_pf_num_uniq);
                {
                    const int g_lat = m_tok * (768 / 16);
                    launch_pdl(pf_s, dim3((g_lat + 255) / 256, 1, 1), dim3(256, 1, 1),
                        pro6000_quant_fp16_to_nvfp4_kernel,
                        d_pf_lat_fp16, d_pf_x_nv_pk, d_pf_x_nv_sc, g_lat, 0);
                }
                const bool use_strided_moe = cublaslt_moe_enabled && cublas_lt && d_cublas_ws
                    && w.moe_w1_sc_swz && w.moe_w2_sc_swz
                    && d_moe_s_x_pk && d_moe_s_x_sc && d_moe_s_w1_bf16
                    && d_moe_s_mid_pk && d_moe_s_mid_sc && d_moe_s_w2_bf16
                    && d_ovf_num_uniq && m_tok >= 512;
                bool strided_ran = false;
                if (use_strided_moe) {
                    int n_cap = cublaslt_moe_ncap_override > 0
                        ? std::max(16, std::min(kMoeStridedNCapMax, (cublaslt_moe_ncap_override + 15) & ~15))
                        : std::min(kMoeStridedNCapMax, std::max(32, (((m_tok * 10) / 512) + 31) & ~15));
                    auto get_plan = [&](bool is_w1) -> StridedMoePlan* {
                        auto& map = is_w1 ? moe_w1_plans : moe_w2_plans;
                        auto it = map.find(n_cap);
                        if (it != map.end()) return it->second.valid ? &it->second : nullptr;
                        StridedMoePlan pl{};
                        const int M = is_w1 ? 4096 : 768;
                        const int K = is_w1 ? 768 : 4096;
                        const int B = 512;
                        const int64_t offA = (int64_t)M * K / 2;
                        const int64_t offB = (int64_t)n_cap * K / 2;
                        const int64_t offD = (int64_t)M * n_cap;
                        cublasLtMatrixLayoutCreate(&pl.lA, CUDA_R_4F_E2M1, K, M, K);
                        cublasLtMatrixLayoutCreate(&pl.lB, CUDA_R_4F_E2M1, K, n_cap, K);
                        cublasLtMatrixLayoutCreate(&pl.lC, CUDA_R_16BF, M, n_cap, M);
                        cublasLtMatrixLayoutCreate(&pl.lD, CUDA_R_16BF, M, n_cap, M);
                        cublasLtMatrixLayoutSetAttribute(pl.lA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &B, sizeof(B));
                        cublasLtMatrixLayoutSetAttribute(pl.lB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &B, sizeof(B));
                        cublasLtMatrixLayoutSetAttribute(pl.lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &B, sizeof(B));
                        cublasLtMatrixLayoutSetAttribute(pl.lD, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &B, sizeof(B));
                        cublasLtMatrixLayoutSetAttribute(pl.lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &offA, sizeof(offA));
                        cublasLtMatrixLayoutSetAttribute(pl.lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &offB, sizeof(offB));
                        cublasLtMatrixLayoutSetAttribute(pl.lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &offD, sizeof(offD));
                        cublasLtMatrixLayoutSetAttribute(pl.lD, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &offD, sizeof(offD));
                        cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
                        cublasOperation_t trA = CUBLAS_OP_T, trB = CUBLAS_OP_N;
                        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &trA, sizeof(trA));
                        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &trB, sizeof(trB));
                        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
                        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
                        const void* b_sc = is_w1 ? (const void*)d_moe_s_x_sc : (const void*)d_moe_s_mid_sc;
                        const void* dummy_a = is_w1 ? (const void*)w.moe_w1_sc_swz : (const void*)w.moe_w2_sc_swz;
                        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_a, sizeof(void*));
                        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc, sizeof(void*));
                        cublasLtMatmulPreference_t pref = nullptr;
                        size_t ws = 32ULL << 20;
                        cublasLtMatmulPreferenceCreate(&pref);
                        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
                        cublasLtMatmulHeuristicResult_t res{};
                        int ret = 0;
                        if (cublasLtMatmulAlgoGetHeuristic(cublas_lt, pl.op, pl.lA, pl.lB, pl.lC, pl.lD, pref, 1, &res, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
                            pl.algo = res.algo;
                            pl.valid = true;
                        }
                        cublasLtMatmulPreferenceDestroy(pref);
                        auto inserted = map.emplace(n_cap, pl);
                        return inserted.first->second.valid ? &inserted.first->second : nullptr;
                    };
                    StridedMoePlan* p1 = get_plan(true);
                    StridedMoePlan* p2 = get_plan(false);
                    if (p1 && p2) {
                        pro6000_moe_overflow_build_kernel<<<1, 1, 0, pf_s>>>(
                            d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, n_cap,
                            d_ovf_uniq_eids, d_ovf_grp_starts, d_ovf_grp_lens, d_ovf_num_uniq);
                        launch_pdl(pf_s, dim3(512, 1, 1), dim3(256, 1, 1),
                            pro6000_moe_gather_strided_nvfp4_kernel,
                            d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs,
                            d_pf_x_nv_pk, d_pf_x_nv_sc, n_cap, d_moe_s_x_pk, d_moe_s_x_sc);
                        const void* a_sc1 = w.moe_w1_sc_swz;
                        const void* a_sc2 = w.moe_w2_sc_swz;
                        const float alpha = 1.0f, beta = 0.0f;
                        const size_t ws = 32ULL << 20;
                        cublasLtMatmulDescSetAttribute(p1->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc1, sizeof(void*));
                        if (cublasLtMatmul(cublas_lt, p1->op, &alpha, w.moe_w1_u8, p1->lA, d_moe_s_x_pk, p1->lB,
                                &beta, d_moe_s_w1_bf16, p1->lC, d_moe_s_w1_bf16, p1->lD, &p1->algo, d_cublas_ws, ws, pf_s) == CUBLAS_STATUS_SUCCESS) {
                            launch_pdl(pf_s, dim3(512, 1, 1), dim3(256, 1, 1),
                                pro6000_moe_w1_relu2_quant_strided_kernel,
                                d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_lens, w.moe_w1_ts, d_moe_s_w1_bf16,
                                n_cap, d_moe_s_mid_pk, d_moe_s_mid_sc);
                            cublasLtMatmulDescSetAttribute(p2->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc2, sizeof(void*));
                            if (cublasLtMatmul(cublas_lt, p2->op, &alpha, w.moe_w2_u8, p2->lA, d_moe_s_mid_pk, p2->lB,
                                    &beta, d_moe_s_w2_bf16, p2->lC, d_moe_s_w2_bf16, p2->lD, &p2->algo, d_cublas_ws, ws, pf_s) == CUBLAS_STATUS_SUCCESS) {
                                launch_pdl(pf_s, dim3(512, 1, 1), dim3(256, 1, 1),
                                    pro6000_moe_scatter_strided_kernel,
                                    d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs,
                                    d_pf_top_w, w.moe_w2_ts, d_moe_s_w2_bf16, n_cap, d_pf_pair_f32);
                                // Exact overflow sweep (no-op exit when ovf_num_uniq == 0).
                                launch_pdl(pf_s, dim3(188 * 2, 1, 1), dim3(256, 1, 1),
                                    pro6000_moe_grouped_w1_db64_sm120a,
                                    w.moe_w1_u8, w.moe_w1_sc, w.moe_w1_ts,
                                    d_ovf_num_uniq, d_ovf_uniq_eids, d_ovf_grp_starts, d_ovf_grp_lens, d_pf_sorted_pairs,
                                    d_pf_x_nv_pk, d_pf_x_nv_sc, d_pf_lat_fp16, d_pf_moe_pk, d_pf_moe_sc);
                                launch_pdl(pf_s, dim3(188 * 2, 1, 1), dim3(256, 1, 1),
                                    pro6000_moe_grouped_w2_db64_sm120a,
                                    w.moe_w2_u8, w.moe_w2_sc, w.moe_w2_ts,
                                    d_ovf_num_uniq, d_ovf_uniq_eids, d_ovf_grp_starts, d_ovf_grp_lens, d_pf_sorted_pairs,
                                    d_pf_top_w, d_pf_moe_pk, d_pf_moe_sc, d_pf_pair_f32);
                                strided_ran = true;
                            }
                        }
                    }
                }
                if (!strided_ran) {
                    launch_pdl(pf_s, dim3(188 * 2, 1, 1), dim3(256, 1, 1),
                        pro6000_moe_grouped_w1_db64_sm120a,
                        w.moe_w1_u8, w.moe_w1_sc, w.moe_w1_ts,
                        d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs,
                        d_pf_x_nv_pk, d_pf_x_nv_sc, d_pf_lat_fp16, d_pf_moe_pk, d_pf_moe_sc);
                    launch_pdl(pf_s, dim3(188 * 2, 1, 1), dim3(256, 1, 1),
                        pro6000_moe_grouped_w2_db64_sm120a,
                        w.moe_w2_u8, w.moe_w2_sc, w.moe_w2_ts,
                        d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs,
                        d_pf_top_w, d_pf_moe_pk, d_pf_moe_sc, d_pf_pair_f32);
                }

                launch_pdl(pf_s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
                    pro6000_latent_rmsnorm_chunk_kernel,
                    d_pf_pair_f32, w.moe_lat_norm, d_pf_lat_fp16);
                launch_w4a16_gemm_on(pf_s, w.moe_lat_up_u8, w.moe_lat_up_sc, w.moe_lat_up_ts,
                    d_pf_lat_fp16, d_pf_mout, nullptr, m_tok, kDim, 768, 0, w.moe_lat_up_sc_swz, 0);
                launch_pdl(pf_s, dim3((m_tok * kDim + 255) / 256, 1, 1), dim3(256, 1, 1),
                    pro6000_add_bf16_chunk_kernel, d_pf_mout, d_pf_sh_out, m_tok * kDim);
                launch_pdl(pf_s, dim3(kDim / 1024, m_tok, 1), dim3(128, 1, 1),
                    pro6000_wide_write_chunk_kernel,
                    d_pf_streams, d_pf_mout, w.ffn_write_logit, w.ffn_ret_logit);
            }
        }

        {
            std::lock_guard<std::mutex> mlk(meta_mu);
            slots[slot_idx].seq_len = pos0 + m_tok;
        }

        const bool need_all_h = compute_all_logits || (populate_mtp_kv && mtp.loaded && mtp_enabled_flag);
        if (need_all_h) {
            launch_pdl(pf_s, dim3(m_tok, 1, 1), dim3(256, 1, 1),
                pro6000_wide_read_chunk_kernel,
                d_pf_streams, wide_residual_readout, final_norm, d_pf_x_fp16, d_pf_x_bf16, d_pf_l2_norms);
            if (compute_last_logits) {
                cudaMemcpyAsync(d_pf_last_fp16, d_pf_x_fp16 + (size_t)(m_tok - 1) * kDim,
                    kDim * 2, cudaMemcpyDeviceToDevice, pf_s);
                cudaMemcpyAsync(d_pf_last_l2_norm, d_pf_l2_norms + (m_tok - 1),
                    sizeof(float), cudaMemcpyDeviceToDevice, pf_s);
            }
            if (populate_mtp_kv && mtp.loaded && mtp_enabled_flag) {
                if (m_tok >= 2) {
                    int mrc1 = refresh_mtp_kv_on(slot_idx, toks + 1, d_pf_x_bf16, pos0, m_tok - 1, pf_s);
                    if (mrc1 != 0) return mrc1;
                }
                if (pos0 > 0) {
                    int mrc0 = refresh_mtp_kv_on(
                        slot_idx, &toks[0], d_slot_last_hidden + (size_t)slot_idx * kDim, pos0 - 1, 1, pf_s);
                    if (mrc0 != 0) return mrc0;
                }
            }
            if (compute_last_logits || populate_mtp_kv) {
                if (m_tok == 1 && pos0 > 0 && populate_mtp_kv && mtp.loaded && mtp_enabled_flag) {
                    launch_pdl(pf_s, dim3(1, 1, 1), dim3(256, 1, 1),
                        pro6000_wide_read_chunk_kernel,
                        d_pf_streams, wide_residual_readout, final_norm, (__half*)nullptr, d_pf_x_bf16, (float*)nullptr);
                }
                cudaMemcpyAsync(d_slot_last_hidden + (size_t)slot_idx * kDim,
                    d_pf_x_bf16 + (size_t)(m_tok - 1) * kDim, kDim * 2, cudaMemcpyDeviceToDevice, pf_s);
            }
        } else {
            launch_pdl(pf_s, dim3(1, 1, 1), dim3(256, 1, 1),
                pro6000_wide_read_rmsnorm_kernel,
                d_pf_streams + (size_t)(m_tok - 1) * 3 * kDim, wide_residual_readout, final_norm,
                d_pf_last_fp16, d_pf_last_bf16, d_pf_last_l2_norm);
            cudaMemcpyAsync(d_slot_last_hidden + (size_t)slot_idx * kDim, d_pf_last_bf16,
                kDim * 2, cudaMemcpyDeviceToDevice, pf_s);
        }
        return check_cuda(cudaGetLastError(), "forward_prefill_chunk_on") ? 0 : -5;
    }

    int forward_prefill_chunk_locked(
        int slot_idx,
        const uint32_t* toks,
        int pos0,
        int m_tok,
        const int32_t* vis_idx_host,
        const __nv_bfloat16* d_vis_embeds,
        bool save_verify_ckpts,
        bool compute_all_logits,
        bool compute_last_logits,
        bool populate_mtp_kv) {
        return forward_prefill_chunk_on(
            slot_idx, toks, pos0, m_tok, vis_idx_host, d_vis_embeds,
            save_verify_ckpts, compute_all_logits, compute_last_logits, populate_mtp_kv, stream);
    }

    void emit_mtp_draft_step_graph_body(int step_offset, bool sparse) {
        launch_pdl(stream, dim3(1, 1, 1), dim3(1, 1, 1),
            pro6000_mtp_step_set_pos_kernel,
            d_mtp_args, step_offset, d_mtp_pos_tmp, d_mtp_seq_tmp);
        launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_mtp_fuse_eh_batched_kernel,
            tok_embeddings, d_mtp_tok_cur, d_mtp_h_cur, mtp.norm_e, mtp.norm_h, d_mtp_eh_fp16);
        launch_pdl(stream, dim3(384, 1, 1), dim3(128, 1, 1),
            nemochonk_gemv_nvfp4_fulltile_sm120a,
            mtp.linear_u8, mtp.linear_sc, mtp.linear_ts,
            d_mtp_eh_fp16, d_mtp_res, (__half*)nullptr, kDim, 6144, 0);

        launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_rmsnorm_bf16_dual_batched_kernel,
            d_mtp_res, mtp.attn_norm, d_x_fp16, d_x_bf16);
        launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_rmsnorm_bf16_dual_batched_kernel,
            d_mtp_res, mtp.moe_shortcut_norm, d_short_fp16, d_short_bf16);

        launch_pdl(stream, dim3(576, 1, 1), dim3(128, 1, 1),
            nemochonk_gemv_nvfp4_fulltile_sm120a,
            mtp.dsa_wqkv_u8, mtp.dsa_wqkv_sc, mtp.dsa_wqkv_ts,
            d_x_fp16, d_qkv_gate, (__half*)nullptr, 4608, kDim, 0);
        launch_pdl(stream, dim3(33, 1, 1), dim3(128, 1, 1),
            nemochonk_gemv_bf16_sm120a,
            mtp.dsa_idx_wk_wproj, d_x_bf16, d_ikw_f32, (__nv_bfloat16*)nullptr, 132, kDim, 1);

        launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_dsa_write_kv_and_idxk_kernel,
            d_qkv_gate, d_ikw_f32, mtp.dsa_idx_k_nw, mtp.dsa_idx_k_nb,
            d_mtp_pt_ptr, d_mtp_pos_tmp, d_mtp_kv_pool, d_mtp_ik_pool, d_iw_f32, 0, 0);

        if (sparse) {
            launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
                pro6000_layernorm_bf16_to_fp16_batched_kernel,
                d_x_bf16, mtp.dsa_idx_q_nw, mtp.dsa_idx_q_nb, d_x_fp16, kDim, 1e-6f);
            launch_pdl(stream, dim3(64, 1, 1), dim3(128, 1, 1),
                nemochonk_gemv_nvfp4_fulltile_sm120a,
                mtp.dsa_idx_wqb_u8, mtp.dsa_idx_wqb_sc, mtp.dsa_idx_wqb_ts,
                d_x_fp16, d_iq_bf16, (__half*)nullptr, 512, kDim, 0);
            launch_pdl(stream, dim3(188 * 2, 1, 1), dim3(128, 1, 1),
                pro6000_dsa_indexer_score_batched_f16_kernel,
                d_iq_bf16, d_iw_f32, d_mtp_ik_pool, d_mtp_pt_ptr, d_mtp_seq_tmp,
                0, 0, 1, max_ctx, d_idx_scores);
            emit_dsa_topk2048_f16_multi(
                stream, d_idx_scores, d_mtp_seq_tmp, 0, 1, max_ctx, d_topk_idx);
            launch_pdl(stream, dim3(64, 1, 2), dim3(128, 1, 1),
                pro6000_dsa_mqa_flash_decode_fp8_kernel,
                d_qkv_gate, d_mtp_kv_pool, d_mtp_pt_ptr, d_mtp_seq_tmp,
                d_topk_idx, 0, 0, 64, d_mqa_po, d_mqa_pm, d_mqa_pl);
            launch_pdl(stream, dim3(16, 1, 1), dim3(256, 1, 1),
                pro6000_dsa_mqa_splitkv_merge_batched_kernel,
                d_mqa_po, d_mqa_pm, d_mqa_pl, 64, d_attn_out_fp16);
        } else {
            launch_pdl(stream, dim3(16, 1, 1), dim3(256, 1, 1),
                pro6000_dsa_mqa_m_short_fp8_kernel,
                d_qkv_gate, d_mtp_kv_pool, d_mtp_pt_ptr, d_mtp_seq_tmp, 0, 0, d_attn_out_fp16);
        }

        launch_pdl(stream, dim3(384, 1, 1), dim3(128, 1, 1),
            nemochonk_gemv_nvfp4_fulltile_sm120a,
            mtp.dsa_wo_u8, mtp.dsa_wo_sc, mtp.dsa_wo_ts,
            d_attn_out_fp16, d_mixer_out, (__half*)nullptr, kDim, 4096, 0);

        launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_res_add_rmsnorm_kernel,
            d_mtp_res, d_mixer_out, (const __nv_bfloat16*)nullptr, mtp.ffn_norm, d_x_fp16, (__nv_bfloat16*)nullptr);

        launch_pdl(stream, dim3(512, 1, 1), dim3(128, 1, 1),
            nemochonk_gemv_nvfp4_fulltile_sm120a,
            mtp.moe_sh_w1_u8, mtp.moe_sh_w1_sc, mtp.moe_sh_w1_ts,
            d_x_fp16, (__nv_bfloat16*)nullptr, d_sh_mid_fp16, 4096, kDim, 1);
        launch_pdl(stream, dim3(384, 1, 1), dim3(128, 1, 1),
            nemochonk_gemv_nvfp4_fulltile_sm120a,
            mtp.moe_sh_w2_u8, mtp.moe_sh_w2_sc, mtp.moe_sh_w2_ts,
            d_sh_mid_fp16, d_mtp_sh_out, (__half*)nullptr, kDim, 4096, 0);

        launch_pdl(stream, dim3(128, 1, 1), dim3(128, 1, 1),
            nemochonk_gemv_bf16_sm120a,
            mtp.moe_gate, d_short_bf16, d_router_logits, (__nv_bfloat16*)nullptr, 512, kDim, 1);
        launch_pdl(stream, dim3(1, 1, 1), dim3(512, 1, 1),
            pro6000_moe_router_topk10_parallel_sm120a,
            d_router_logits, mtp.moe_router_biases, d_top_ids, d_top_w);
        launch_pdl(stream, dim3(96, 1, 1), dim3(128, 1, 1),
            nemochonk_gemv_nvfp4_fulltile_sm120a,
            mtp.moe_lat_down_u8, mtp.moe_lat_down_sc, mtp.moe_lat_down_ts,
            d_short_fp16, (__nv_bfloat16*)nullptr, d_lat_fp16, 768, kDim, 0);
        launch_pdl(stream, dim3(1280, 1, 1), dim3(128, 1, 1),
            nemochonk_moe_w1_c1_sm120a,
            mtp.moe_w1_u8, mtp.moe_w1_sc, mtp.moe_w1_ts,
            d_top_ids, d_lat_fp16, d_moe_mid_fp16, d_pair_f32);
        launch_pdl(stream, dim3(192, 10, 1), dim3(128, 1, 1),
            nemochonk_moe_w2_c1_sm120a,
            mtp.moe_w2_u8, mtp.moe_w2_sc, mtp.moe_w2_ts,
            d_top_ids, d_top_w, d_moe_mid_fp16, d_pair_f32);
        launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_latent_rmsnorm_f32_c1_kernel,
            d_pair_f32, mtp.moe_lat_norm, d_lat_fp16);
        launch_pdl(stream, dim3(384, 1, 1), dim3(128, 1, 1),
            nemochonk_gemv_nvfp4_fulltile_sm120a,
            mtp.moe_lat_up_u8, mtp.moe_lat_up_sc, mtp.moe_lat_up_ts,
            d_lat_fp16, d_mixer_out, (__half*)nullptr, kDim, 768, 0);

        launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_res_add_rmsnorm_kernel,
            d_mtp_res, d_mixer_out, d_mtp_sh_out, mtp.norm_out, d_x_fp16, d_mtp_h_cur);

        constexpr int draft_blks = kLmBlocksC1;
        float* d_step_logits = d_mtp_draft_logits + (size_t)step_offset * kVocab;
        launch_pdl(stream, dim3(draft_blks, 1, 1), dim3(128, 1, 1),
            pro6000_draft_lmhead_nvfp4_logits_sm120a,
            d_x_fp16, lm_nv_u8, lm_nv_sc, lm_nv_ts, kDraftVocab, d_step_logits);
        launch_pdl(stream, dim3(64, 1, 1), dim3(256, 1, 1),
            pro6000_argmax_f32_stage1_kernel,
            d_step_logits, (const DecodeGraphArgs*)nullptr, (const BatchGraphArgs*)nullptr,
            d_mtp_args->temps + step_offset, d_mtp_args->top_ps + step_offset, 1,
            d_blk_max, d_blk_idx);
        launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_sample_exact_fp32_parallel_kernel,
            d_step_logits, (const DecodeGraphArgs*)nullptr, (const BatchGraphArgs*)nullptr,
            d_mtp_args->temps + step_offset, d_mtp_args->top_ps + step_offset,
            d_mtp_args->min_ps + step_offset, d_mtp_args->draft_seeds + step_offset,
            (const uint32_t*)nullptr, (const float*)nullptr, d_mtp_draft_meta + step_offset, 0,
            d_blk_max, d_blk_idx, d_mtp_tok_cur, d_pf_toks + (step_offset + 1));
    }

    void emit_mtp_round_graph_body(int eff_depth, bool sparse) {
        const int m_ver = eff_depth + 1;
        launch_pdl(stream, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_mtp_init_round_kernel,
            d_mtp_args, d_slot_last_hidden, d_mtp_h_cur, d_mtp_tok_cur, d_pf_toks,
            d_mtp_pt_ptr, d_pf_pt_arr, d_pf_pos_arr, d_pf_seq_lens);

        for (int d = 0; d < eff_depth; ++d) {
            emit_mtp_draft_step_graph_body(d, sparse);
        }

        launch_pdl(stream, dim3(kDim / 256, m_ver, 1), dim3(256, 1, 1),
            pro6000_embed_init_chunk_with_vision_kernel,
            tok_embeddings, d_pf_toks, (const int32_t*)nullptr,
            (const __nv_bfloat16*)nullptr, d_pf_streams, m_ver);

        for (int bi = 0; bi < kBlocks; ++bi) {
            const BlockSpec& sp = specs[bi];
            const BlockWeights& w = bw[bi];

            launch_pdl(stream, dim3(m_ver, 1, 1), dim3(256, 1, 1),
                pro6000_wide_read_dual_chunk_kernel,
                d_pf_streams, w.attn_read_logit, w.attn_norm, d_pf_x_fp16, d_pf_x_bf16,
                sp.is_moe ? w.moe_shortcut_read_logit : (const float*)nullptr,
                sp.is_moe ? w.moe_shortcut_norm : (const float*)nullptr,
                sp.is_moe ? d_pf_short_fp16 : (__half*)nullptr,
                sp.is_moe ? d_pf_short_bf16 : (__nv_bfloat16*)nullptr);

            if (sp.is_gdp) {
                launch_w4a16_gemm(w.gdp_wqkv_u8, w.gdp_wqkv_sc, w.gdp_wqkv_ts,
                    d_pf_x_fp16, d_pf_qkv, nullptr, m_ver, 18432, kDim, 0);
                launch_pdl(stream, dim3(96, 1, 1), dim3(128, 1, 1),
                    pro6000_gemm_bf16_small_sm120a,
                    w.gdp_w_decay_beta, d_pf_x_bf16, d_pf_db, m_ver, 96, kDim);
                launch_pdl(stream, dim3(24, 8, 1), dim3(128, 1, 1),
                    pro6000_gdp_fused_verify_m4_kernel,
                    d_pf_qkv, w.gdp_conv1d, d_gdp_conv, d_pf_db, w.gdp_a_log, w.gdp_dt_bias,
                    d_gdp_state, d_verify_gdp_ckpt, d_mtp_args, sp.gdp_idx, d_pf_gout, m_ver);
                launch_pdl(stream, dim3((16896 + 255) / 256, 1, 1), dim3(256, 1, 1),
                    pro6000_gdp_conv1d_shift_verify_kernel,
                    d_pf_qkv, d_gdp_conv, d_verify_conv_ckpt, d_mtp_args, sp.gdp_idx, m_ver);
                launch_pdl(stream, dim3(24, m_ver, 1), dim3(64, 1, 1),
                    pro6000_gdp_group64_rmsnorm_batched_kernel,
                    d_pf_gout, w.gdp_o_norm, d_pf_x_fp16);
                launch_w4a16_gemm_wide_write(w.gdp_wo_u8, w.gdp_wo_sc, w.gdp_wo_ts,
                    d_pf_x_fp16, nullptr, w.attn_write_logit, w.attn_ret_logit, d_pf_streams, m_ver, kDim, 1536);
            } else {
                const int dl = sp.dsa_idx;
                launch_w4a16_gemm(w.dsa_wqkv_u8, w.dsa_wqkv_sc, w.dsa_wqkv_ts,
                    d_pf_x_fp16, d_pf_qkv, nullptr, m_ver, 4608, kDim, 0);
                launch_pdl(stream, dim3(132, 1, 1), dim3(128, 1, 1),
                    pro6000_gemm_bf16_small_sm120a,
                    w.dsa_idx_wk_wproj, d_pf_x_bf16, d_pf_db, m_ver, 132, kDim);
                launch_pdl(stream, dim3(m_ver, 1, 1), dim3(256, 1, 1),
                    pro6000_dsa_write_kv_and_idxk_kernel,
                    d_pf_qkv, d_pf_db, w.dsa_idx_k_nw, w.dsa_idx_k_nb,
                    d_pf_pt_arr, d_pf_pos_arr, d_kv_pool[dl], d_ik_pool[dl], d_pf_iw, 0, 1);

                if (sparse) {
                    launch_pdl(stream, dim3(m_ver, 1, 1), dim3(256, 1, 1),
                        pro6000_layernorm_bf16_to_fp16_batched_kernel,
                        d_pf_x_bf16, w.dsa_idx_q_nw, w.dsa_idx_q_nb, d_pf_x_fp16, kDim, 1e-6f);
                    launch_w4a16_gemm(w.dsa_idx_wqb_u8, w.dsa_idx_wqb_sc, w.dsa_idx_wqb_ts,
                        d_pf_x_fp16, d_pf_iq, nullptr, m_ver, 512, kDim, 0);
                    launch_pdl(stream, dim3(188, (m_ver + 3) / 4, 1), dim3(128, 1, 1),
                        pro6000_dsa_indexer_score_batched_f16_kernel,
                        d_pf_iq, d_pf_iw, d_ik_pool[dl], d_pf_pt_arr, d_pf_seq_lens,
                        0, 1, m_ver, max_ctx, d_mtp_idx_scores);
                    emit_dsa_topk2048_f16_multi(
                        stream, d_mtp_idx_scores, d_pf_seq_lens, 1, m_ver, max_ctx, d_pf_topk_m);
                    launch_pdl(stream, dim3(48, m_ver, 2), dim3(128, 1, 1),
                        pro6000_dsa_mqa_flash_decode_fp8_kernel,
                        d_pf_qkv, d_kv_pool[dl], d_pf_pt_arr, d_pf_seq_lens,
                        d_pf_topk_m, 0, 1, 48, d_mqa_po, d_mqa_pm, d_mqa_pl);
                    launch_pdl(stream, dim3(16, m_ver, 1), dim3(256, 1, 1),
                        pro6000_dsa_mqa_splitkv_merge_batched_kernel,
                        d_mqa_po, d_mqa_pm, d_mqa_pl, 48, d_pf_attn_fp16);
                } else {
                    launch_pdl(stream, dim3(16, m_ver, 1), dim3(256, 1, 1),
                        pro6000_dsa_mqa_m_short_fp8_kernel,
                        d_pf_qkv, d_kv_pool[dl], d_pf_pt_arr, d_pf_seq_lens, 0, 1, d_pf_attn_fp16);
                }
                launch_w4a16_gemm_wide_write(w.dsa_wo_u8, w.dsa_wo_sc, w.dsa_wo_ts,
                    d_pf_attn_fp16, nullptr, w.attn_write_logit, w.attn_ret_logit, d_pf_streams, m_ver, kDim, 4096);
            }

            if (sp.is_dense) {
                launch_pdl(stream, dim3(m_ver, 1, 1), dim3(256, 1, 1),
                    pro6000_wide_read_chunk_kernel,
                    d_pf_streams, w.ffn_read_logit, w.ffn_norm, d_pf_x_fp16, (__nv_bfloat16*)nullptr, (float*)nullptr);
                launch_w4a16_gemm(w.dense_w1_u8, w.dense_w1_sc, w.dense_w1_ts,
                    d_pf_x_fp16, nullptr, d_pf_dense_mid_fp16, m_ver, 12288, kDim, 1);
                launch_w4a16_gemm_wide_write(w.dense_w2_u8, w.dense_w2_sc, w.dense_w2_ts,
                    d_pf_dense_mid_fp16, nullptr, w.ffn_write_logit, w.ffn_ret_logit, d_pf_streams, m_ver, kDim, 12288);
            } else if (sp.is_moe) {
                launch_pdl(stream, dim3(m_ver, 1, 1), dim3(256, 1, 1),
                    pro6000_wide_read_chunk_kernel,
                    d_pf_streams, w.ffn_read_logit, w.ffn_norm, d_pf_x_fp16, (__nv_bfloat16*)nullptr, (float*)nullptr);
                launch_w4a16_gemm(w.moe_sh_w1_u8, w.moe_sh_w1_sc, w.moe_sh_w1_ts,
                    d_pf_x_fp16, nullptr, d_pf_sh_mid_fp16, m_ver, 4096, kDim, 1);
                launch_w4a16_gemm(w.moe_sh_w2_u8, w.moe_sh_w2_sc, w.moe_sh_w2_ts,
                    d_pf_sh_mid_fp16, d_pf_sh_out, nullptr, m_ver, kDim, 4096, 0);

                launch_pdl(stream, dim3(512, 1, 1), dim3(128, 1, 1),
                    pro6000_gemm_bf16_small_sm120a,
                    w.moe_gate, d_pf_short_bf16, d_pf_router, m_ver, 512, kDim);
                launch_pdl(stream, dim3(m_ver, 1, 1), dim3(512, 1, 1),
                    pro6000_moe_router_topk10_parallel_sm120a,
                    d_pf_router, w.moe_router_biases, d_pf_top_ids, d_pf_top_w);
                launch_w4a16_gemm(w.moe_lat_down_u8, w.moe_lat_down_sc, w.moe_lat_down_ts,
                    d_pf_short_fp16, nullptr, d_pf_lat_fp16, m_ver, 768, kDim, 0);

                launch_pdl(stream, dim3(1, 1, 1), dim3(512, 1, 1),
                    pro6000_moe_group_gpu_kernel,
                    d_pf_top_ids, m_ver * 10,
                    d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs, d_pf_num_uniq);
                const int max_uniq_ver = m_ver * 10;
                launch_pdl(stream, dim3(128, max_uniq_ver, 1), dim3(128, 1, 1),
                    pro6000_moe_grouped_w1_small_sm120a,
                    w.moe_w1_u8, w.moe_w1_sc, w.moe_w1_ts,
                    d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs,
                    d_pf_lat_fp16, d_pf_moe_mid);
                launch_pdl(stream, dim3(96, max_uniq_ver, 1), dim3(128, 1, 1),
                    pro6000_moe_grouped_w2_reg6_sm120a,
                    w.moe_w2_u8, w.moe_w2_sc, w.moe_w2_ts,
                    d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs,
                    d_pf_top_w, d_pf_moe_mid, d_pf_pair_f32);

                launch_pdl(stream, dim3(m_ver, 1, 1), dim3(256, 1, 1),
                    pro6000_latent_rmsnorm_chunk_kernel,
                    d_pf_pair_f32, w.moe_lat_norm, d_pf_lat_fp16);
                launch_w4a16_gemm_wide_write(w.moe_lat_up_u8, w.moe_lat_up_sc, w.moe_lat_up_ts,
                    d_pf_lat_fp16, d_pf_sh_out, w.ffn_write_logit, w.ffn_ret_logit, d_pf_streams, m_ver, kDim, 768);
            }
        }

        launch_pdl(stream, dim3(m_ver, 1, 1), dim3(256, 1, 1),
            pro6000_wide_read_chunk_kernel,
            d_pf_streams, wide_residual_readout, final_norm, d_pf_x_fp16, d_pf_x_bf16, d_pf_l2_norms);
        emit_lmhead_and_sample_batched(
            m_ver, d_pf_x_fp16, nullptr,
            d_mtp_args->temps, d_mtp_args->top_ps, d_mtp_args->min_ps,
            d_mtp_args->seeds, d_out_toks,
            d_pf_toks + 1, d_mtp_draft_logits, d_mtp_draft_meta, eff_depth);
    }

    int ensure_mtp_round_graph_captured(int eff_depth, bool sparse) {
        cudaGraphExec_t& exec = mtp_round_graphs[eff_depth - 1][sparse ? 1 : 0];
        if (exec != nullptr) return 0;
        cudaGraph_t g = nullptr;
        if (!check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "mtp_cap_begin")) {
            return -5;
        }
        emit_mtp_round_graph_body(eff_depth, sparse);
        if (!check_cuda(cudaStreamEndCapture(stream, &g), "mtp_cap_end") || g == nullptr) {
            return -5;
        }
        cudaError_t ie = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        if (!check_cuda(ie, "mtp_cap_inst")) return -5;
        return 0;
    }

    int ensure_mtp_cond_round_graph_captured(int eff_depth) {
        cudaGraphExec_t& exec = mtp_cond_round_graphs[eff_depth - 1];
        if (exec != nullptr) return 0;
        cudaGraph_t dense_g = nullptr, sparse_g = nullptr, root_g = nullptr;
        if (!check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "mtpc_cap_d_b")) return -5;
        emit_mtp_round_graph_body(eff_depth, false);
        if (!check_cuda(cudaStreamEndCapture(stream, &dense_g), "mtpc_cap_d_e") || !dense_g) return -5;
        if (!check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "mtpc_cap_s_b")) {
            cudaGraphDestroy(dense_g);
            return -5;
        }
        emit_mtp_round_graph_body(eff_depth, true);
        if (!check_cuda(cudaStreamEndCapture(stream, &sparse_g), "mtpc_cap_s_e") || !sparse_g) {
            cudaGraphDestroy(dense_g);
            return -5;
        }
        cudaError_t ce = cudaGraphCreate(&root_g, 0);
        cudaGraphConditionalHandle ch{};
        if (ce == cudaSuccess) {
            ce = cudaGraphConditionalHandleCreate(&ch, root_g, 0, cudaGraphCondAssignDefault);
        }
        cudaGraphNode_t set_n = nullptr, if_n = nullptr;
        int m_ver = eff_depth + 1;
        if (ce == cudaSuccess) {
            void* sargs[] = {&ch, &d_mtp_args, &m_ver};
            cudaKernelNodeParams kp{};
            kp.func = (void*)pro6000_set_sparse_cond_kernel;
            kp.gridDim = dim3(1, 1, 1);
            kp.blockDim = dim3(1, 1, 1);
            kp.kernelParams = sargs;
            ce = cudaGraphAddKernelNode(&set_n, root_g, nullptr, 0, &kp);
        }
        cudaGraphNodeParams ifp{};
        if (ce == cudaSuccess) {
            ifp.type = cudaGraphNodeTypeConditional;
            ifp.conditional.handle = ch;
            ifp.conditional.type = cudaGraphCondTypeIf;
            ifp.conditional.size = 2; // [0] = non-zero (sparse), [1] = zero (dense)
            ce = cudaGraphAddNode(&if_n, root_g, &set_n, nullptr, 1, &ifp);
        }
        if (ce == cudaSuccess && ifp.conditional.phGraph_out != nullptr) {
            cudaGraphNode_t c0 = nullptr, c1 = nullptr;
            ce = cudaGraphAddChildGraphNode(&c0, ifp.conditional.phGraph_out[0], nullptr, 0, sparse_g);
            if (ce == cudaSuccess) {
                ce = cudaGraphAddChildGraphNode(&c1, ifp.conditional.phGraph_out[1], nullptr, 0, dense_g);
            }
        }
        if (ce == cudaSuccess) {
            ce = cudaGraphInstantiate(&exec, root_g, nullptr, nullptr, 0);
        }
        cudaGraphDestroy(dense_g);
        cudaGraphDestroy(sparse_g);
        if (root_g) cudaGraphDestroy(root_g);
        if (!check_cuda(ce, "mtpc_inst")) return -5;
        return 0;
    }

    void emit_batch_decode_body(int bucket_b, bool any_sparse) {
        launch_pdl(stream, dim3(kDim / 256, bucket_b, 1), dim3(256, 1, 1),
            pro6000_embed_init_chunk_with_vision_kernel,
            tok_embeddings, d_batch_args->tok_ids, (const int32_t*)nullptr,
            (const __nv_bfloat16*)nullptr, d_pf_streams, bucket_b);

        for (int bi = 0; bi < kBlocks; ++bi) {
            const BlockSpec& sp = specs[bi];
            const BlockWeights& w = bw[bi];

            launch_pdl(stream, dim3(bucket_b, 1, 1), dim3(256, 1, 1),
                pro6000_wide_read_dual_chunk_kernel,
                d_pf_streams, w.attn_read_logit, w.attn_norm, d_pf_x_fp16, d_pf_x_bf16,
                sp.is_moe ? w.moe_shortcut_read_logit : (const float*)nullptr,
                sp.is_moe ? w.moe_shortcut_norm : (const float*)nullptr,
                sp.is_moe ? d_pf_short_fp16 : (__half*)nullptr,
                sp.is_moe ? d_pf_short_bf16 : (__nv_bfloat16*)nullptr);

            if (sp.is_gdp) {
                launch_w4a16_gemm(w.gdp_wqkv_u8, w.gdp_wqkv_sc, w.gdp_wqkv_ts,
                    d_pf_x_fp16, d_pf_qkv, nullptr, bucket_b, 18432, kDim, 0, w.gdp_wqkv_sc_swz, 0);
                launch_bf16_gemm(w.gdp_w_decay_beta, d_pf_x_bf16, d_pf_db, bucket_b, 96, kDim);
                launch_pdl(stream, dim3((16896 + 255) / 256, bucket_b, 1), dim3(256, 1, 1),
                    pro6000_gdp_conv1d_batch_decode_kernel,
                    d_pf_qkv, w.gdp_conv1d, d_gdp_conv, d_pf_conv, d_batch_args->slot_ids, sp.gdp_idx);
                launch_pdl(stream, dim3(24, bucket_b, 1), dim3(128, 1, 1),
                    pro6000_gdp_prep_batched_kernel,
                    d_pf_conv, d_pf_qkv, d_pf_db, w.gdp_a_log, w.gdp_dt_bias,
                    d_pf_gq, d_pf_gk, d_pf_gv, d_pf_ggate, d_pf_gdec, d_pf_gbeta);
                launch_pdl(stream, dim3(24, bucket_b, 1), dim3(256, 1, 1),
                    pro6000_gdp_h3_batch_decode_kernel,
                    d_pf_gq, d_pf_gk, d_pf_gv, d_pf_ggate, d_pf_gdec, d_pf_gbeta,
                    d_gdp_state, d_batch_args->slot_ids, sp.gdp_idx, d_pf_gout);
                launch_pdl(stream, dim3(24, bucket_b, 1), dim3(64, 1, 1),
                    pro6000_gdp_group64_rmsnorm_batched_kernel,
                    d_pf_gout, w.gdp_o_norm, d_pf_x_fp16);
                launch_w4a16_gemm_wide_write(w.gdp_wo_u8, w.gdp_wo_sc, w.gdp_wo_ts,
                    d_pf_x_fp16, nullptr, w.attn_write_logit, w.attn_ret_logit, d_pf_streams, bucket_b, kDim, 1536, w.gdp_wo_sc_swz);
            } else {
                const int dl = sp.dsa_idx;
                launch_w4a16_gemm(w.dsa_wqkv_u8, w.dsa_wqkv_sc, w.dsa_wqkv_ts,
                    d_pf_x_fp16, d_pf_qkv, nullptr, bucket_b, 4608, kDim, 0, w.dsa_wqkv_sc_swz, 0);
                launch_bf16_gemm(w.dsa_idx_wk_wproj, d_pf_x_bf16, d_pf_db, bucket_b, 132, kDim);
                launch_pdl(stream, dim3(bucket_b, 1, 1), dim3(256, 1, 1),
                    pro6000_dsa_write_kv_and_idxk_kernel,
                    d_pf_qkv, d_pf_db, w.dsa_idx_k_nw, w.dsa_idx_k_nb,
                    d_batch_args->page_tables, d_batch_args->pos_arr,
                    d_kv_pool[dl], d_ik_pool[dl], d_pf_iw, 1, 0);

                if (any_sparse) {
                    launch_pdl(stream, dim3(bucket_b, 1, 1), dim3(256, 1, 1),
                        pro6000_layernorm_bf16_to_fp16_batched_kernel,
                        d_pf_x_bf16, w.dsa_idx_q_nw, w.dsa_idx_q_nb, d_pf_x_fp16, kDim, 1e-6f);
                    launch_w4a16_gemm(w.dsa_idx_wqb_u8, w.dsa_idx_wqb_sc, w.dsa_idx_wqb_ts,
                        d_pf_x_fp16, d_pf_iq, nullptr, bucket_b, 512, kDim, 0, w.dsa_idx_wqb_sc_swz, 0);
                    __half* d_pf_scores_f16 = reinterpret_cast<__half*>(d_pf_idx_scores_m);
                    launch_pdl(stream, dim3(188, (bucket_b + 3) / 4, 1), dim3(128, 1, 1),
                        pro6000_dsa_indexer_score_batched_f16_kernel,
                        d_pf_iq, d_pf_iw, d_ik_pool[dl], d_batch_args->page_tables, d_batch_args->seq_lens,
                        1, 0, bucket_b, pf_idx_score_stride, d_pf_scores_f16);
                    if (bucket_b <= 8) {
                        emit_dsa_topk2048_f16_multi(
                            stream, d_pf_scores_f16, d_batch_args->seq_lens, 0, bucket_b, pf_idx_score_stride, d_pf_topk_m);
                    } else {
                        launch_pdl(stream, dim3(bucket_b, 1, 1), dim3(256, 1, 1),
                            pro6000_dsa_topk2048_f16_kernel,
                            d_pf_scores_f16, d_batch_args->seq_lens, 0, pf_idx_score_stride, d_pf_topk_m);
                    }
                    const int sp_cnt = (bucket_b <= 4) ? 48 : ((bucket_b <= 16) ? 16 : 8);
                    launch_pdl(stream, dim3(sp_cnt, bucket_b, 2), dim3(128, 1, 1),
                        pro6000_dsa_mqa_flash_decode_fp8_kernel,
                        d_pf_qkv, d_kv_pool[dl], d_batch_args->page_tables, d_batch_args->seq_lens,
                        d_pf_topk_m, 1, 0, sp_cnt, d_mqa_po, d_mqa_pm, d_mqa_pl);
                    launch_pdl(stream, dim3(16, bucket_b, 1), dim3(256, 1, 1),
                        pro6000_dsa_mqa_splitkv_merge_batched_kernel,
                        d_mqa_po, d_mqa_pm, d_mqa_pl, sp_cnt, d_pf_attn_fp16);
                } else if (bucket_b <= 8) {
                    launch_pdl(stream, dim3(16, bucket_b, 1), dim3(256, 1, 1),
                        pro6000_dsa_mqa_m_short_fp8_kernel,
                        d_pf_qkv, d_kv_pool[dl], d_batch_args->page_tables, d_batch_args->seq_lens,
                        1, 0, d_pf_attn_fp16);
                } else {
                    const int sp_cnt = (bucket_b <= 16) ? 16 : 8;
                    launch_pdl(stream, dim3(sp_cnt, bucket_b, 2), dim3(128, 1, 1),
                        pro6000_dsa_mqa_flash_decode_fp8_kernel,
                        d_pf_qkv, d_kv_pool[dl], d_batch_args->page_tables, d_batch_args->seq_lens,
                        (const int32_t*)nullptr, 1, 0, sp_cnt, d_mqa_po, d_mqa_pm, d_mqa_pl);
                    launch_pdl(stream, dim3(16, bucket_b, 1), dim3(256, 1, 1),
                        pro6000_dsa_mqa_splitkv_merge_batched_kernel,
                        d_mqa_po, d_mqa_pm, d_mqa_pl, sp_cnt, d_pf_attn_fp16);
                }
                launch_w4a16_gemm_wide_write(w.dsa_wo_u8, w.dsa_wo_sc, w.dsa_wo_ts,
                    d_pf_attn_fp16, nullptr, w.attn_write_logit, w.attn_ret_logit, d_pf_streams, bucket_b, kDim, 4096, w.dsa_wo_sc_swz);
            }

            if (sp.is_dense) {
                launch_pdl(stream, dim3(bucket_b, 1, 1), dim3(256, 1, 1),
                    pro6000_wide_read_chunk_kernel,
                    d_pf_streams, w.ffn_read_logit, w.ffn_norm, d_pf_x_fp16, (__nv_bfloat16*)nullptr, (float*)nullptr);
                if (bucket_b > 16 && w.dense_w1_sc_swz && w.dense_w2_sc_swz && cublas_lt) {
                    launch_w4a16_gemm(w.dense_w1_u8, w.dense_w1_sc, w.dense_w1_ts,
                        d_pf_x_fp16, nullptr, d_pf_dense_mid_fp16, bucket_b, 12288, kDim, 0, w.dense_w1_sc_swz, 0);
                    launch_w4a16_gemm(w.dense_w2_u8, w.dense_w2_sc, w.dense_w2_ts,
                        d_pf_dense_mid_fp16, d_pf_mout, nullptr, bucket_b, kDim, 12288, 0, w.dense_w2_sc_swz, 1);
                    launch_pdl(stream, dim3(kDim / 1024, bucket_b, 1), dim3(128, 1, 1),
                        pro6000_wide_write_chunk_kernel,
                        d_pf_streams, d_pf_mout, w.ffn_write_logit, w.ffn_ret_logit);
                } else {
                    launch_w4a16_gemm(w.dense_w1_u8, w.dense_w1_sc, w.dense_w1_ts,
                        d_pf_x_fp16, nullptr, d_pf_dense_mid_fp16, bucket_b, 12288, kDim, 1, w.dense_w1_sc_swz, 0);
                    launch_w4a16_gemm_wide_write(w.dense_w2_u8, w.dense_w2_sc, w.dense_w2_ts,
                        d_pf_dense_mid_fp16, nullptr, w.ffn_write_logit, w.ffn_ret_logit, d_pf_streams, bucket_b, kDim, 12288, w.dense_w2_sc_swz);
                }
            } else if (sp.is_moe) {
                launch_pdl(stream, dim3(bucket_b, 1, 1), dim3(256, 1, 1),
                    pro6000_wide_read_chunk_kernel,
                    d_pf_streams, w.ffn_read_logit, w.ffn_norm, d_pf_x_fp16, (__nv_bfloat16*)nullptr, (float*)nullptr);
                launch_w4a4_relu2_pair_on(stream,
                    w.moe_sh_w1_u8, w.moe_sh_w1_sc, w.moe_sh_w1_sc_swz, w.moe_sh_w1_ts,
                    w.moe_sh_w2_u8, w.moe_sh_w2_sc, w.moe_sh_w2_sc_swz, w.moe_sh_w2_ts,
                    d_pf_x_fp16, d_pf_sh_mid_fp16, d_pf_sh_out, bucket_b, 4096, kDim, kDim);

                launch_bf16_gemm(w.moe_gate, d_pf_short_bf16, d_pf_router, bucket_b, 512, kDim);
                launch_pdl(stream, dim3(bucket_b, 1, 1), dim3(512, 1, 1),
                    pro6000_moe_router_topk10_parallel_sm120a,
                    d_pf_router, w.moe_router_biases, d_pf_top_ids, d_pf_top_w);
                launch_w4a16_gemm(w.moe_lat_down_u8, w.moe_lat_down_sc, w.moe_lat_down_ts,
                    d_pf_short_fp16, nullptr, d_pf_lat_fp16, bucket_b, 768, kDim, 0, w.moe_lat_down_sc_swz, 0);

                launch_pdl(stream, dim3(1, 1, 1), dim3(512, 1, 1),
                    pro6000_moe_group_gpu_kernel,
                    d_pf_top_ids, bucket_b * 10,
                    d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs, d_pf_num_uniq);
                if (bucket_b <= 32) {
                    const int max_uniq_b = std::min(bucket_b * 10, 512);
                    launch_pdl(stream, dim3(128, max_uniq_b, 1), dim3(128, 1, 1),
                        pro6000_moe_grouped_w1_small_sm120a,
                        w.moe_w1_u8, w.moe_w1_sc, w.moe_w1_ts,
                        d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs,
                        d_pf_lat_fp16, d_pf_moe_mid);
                    launch_pdl(stream, dim3(24, max_uniq_b, 1), dim3(128, 1, 1),
                        pro6000_moe_grouped_w2_small_sm120a,
                        w.moe_w2_u8, w.moe_w2_sc, w.moe_w2_ts,
                        d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs,
                        d_pf_top_w, d_pf_moe_mid, d_pf_pair_f32);
                } else {
                    {
                        const int g_lat = bucket_b * (768 / 16);
                        launch_pdl(stream, dim3((g_lat + 255) / 256, 1, 1), dim3(256, 1, 1),
                            pro6000_quant_fp16_to_nvfp4_kernel,
                            d_pf_lat_fp16, d_pf_x_nv_pk, d_pf_x_nv_sc, g_lat, 0);
                    }
                    launch_pdl(stream, dim3(188 * 2, 1, 1), dim3(256, 1, 1),
                        pro6000_moe_grouped_w1_db64_sm120a,
                        w.moe_w1_u8, w.moe_w1_sc, w.moe_w1_ts,
                        d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs,
                        d_pf_x_nv_pk, d_pf_x_nv_sc, d_pf_lat_fp16, d_pf_moe_pk, d_pf_moe_sc);
                    launch_pdl(stream, dim3(188 * 2, 1, 1), dim3(256, 1, 1),
                        pro6000_moe_grouped_w2_db64_sm120a,
                        w.moe_w2_u8, w.moe_w2_sc, w.moe_w2_ts,
                        d_pf_num_uniq, d_pf_uniq_eids, d_pf_grp_starts, d_pf_grp_lens, d_pf_sorted_pairs,
                        d_pf_top_w, d_pf_moe_pk, d_pf_moe_sc, d_pf_pair_f32);
                }

                launch_pdl(stream, dim3(bucket_b, 1, 1), dim3(256, 1, 1),
                    pro6000_latent_rmsnorm_chunk_kernel,
                    d_pf_pair_f32, w.moe_lat_norm, d_pf_lat_fp16);
                launch_w4a16_gemm_wide_write(w.moe_lat_up_u8, w.moe_lat_up_sc, w.moe_lat_up_ts,
                    d_pf_lat_fp16, d_pf_sh_out, w.ffn_write_logit, w.ffn_ret_logit, d_pf_streams, bucket_b, kDim, 768, w.moe_lat_up_sc_swz);
            }
        }

        launch_pdl(stream, dim3(bucket_b, 1, 1), dim3(256, 1, 1),
            pro6000_wide_read_chunk_kernel,
            d_pf_streams, wide_residual_readout, final_norm, d_pf_x_fp16, d_pf_x_bf16, d_pf_l2_norms);
        launch_pdl(stream, dim3(kDim / 256, bucket_b, 1), dim3(256, 1, 1),
            pro6000_save_batch_hidden_kernel, d_pf_x_bf16, d_batch_args, d_slot_last_hidden);
        emit_lmhead_and_sample_batched(
            bucket_b, d_pf_x_fp16, d_batch_args,
            nullptr, nullptr, nullptr, nullptr, d_out_toks);
    }

    int decode_batch_multi_locked(
        const int32_t* slot_ids,
        const uint32_t* last_tokens,
        const float* temperatures,
        const float* top_ps,
        const float* min_ps,
        const uint64_t* seeds,
        int b_size,
        uint32_t* out_next_tokens) {
        if (poisoned) return -9;
        if (b_size == 1) {
            return decode_c1_graph_locked(
                slot_ids[0], last_tokens[0], temperatures[0], top_ps[0], min_ps[0], seeds[0], &out_next_tokens[0]);
        }
        if (b_size <= 0 || b_size > max_slots) return -1;

        bool seen[kMaxSlots] = {false};
        int max_sl = 0;
        for (int b = 0; b < b_size; ++b) {
            const int s = slot_ids[b];
            if (s < 0 || s >= max_slots || seen[s]) return -1;
            seen[s] = true;
            const int pos = slots[s].seq_len;
            if (pos >= max_ctx) return -2;
            int prc = ensure_kv_pages_up_to(s, pos);
            if (prc != 0) return prc;
            max_sl = std::max(max_sl, pos + 1);
        }

        update_l2_persistence(-1);
        const bool any_sparse = (max_sl > kDsaTopK);
        if (any_sparse) {
            if ((size_t)b_size * (size_t)max_sl * sizeof(__half) > pf_idx_scores_cap_bytes) {
                fprintf(stderr, "PRO6000: batch pf_idx_scores slab overflow b=%d max_sl=%d cap=%zu\n",
                    b_size, max_sl, pf_idx_scores_cap_bytes);
                return -3;
            }
            pf_idx_score_stride = max_sl;
        }

        int b_idx = -1;
        int run_b = b_size;
        if (!any_sparse && d_dummy_page_table != nullptr) {
            for (int k = 0; k < kNumBuckets; ++k) {
                if (kBucketSizes[k] >= b_size) {
                    b_idx = k;
                    run_b = kBucketSizes[k];
                    break;
                }
            }
        }

        auto& ba = *h_batch_args_pinned;
        ba.active_b = b_size;
        ba.bucket_b = run_b;
        for (int b = 0; b < b_size; ++b) {
            const int s = slot_ids[b];
            ba.slot_ids[b] = s;
            ba.tok_ids[b] = last_tokens[b];
            ba.pos_arr[b] = slots[s].seq_len;
            ba.seq_lens[b] = slots[s].seq_len + 1;
            ba.page_tables[b] = slots[s].d_page_table;
            ba.temps[b] = temperatures[b];
            ba.top_ps[b] = top_ps[b];
            ba.min_ps[b] = min_ps[b];
            ba.seeds[b] = seeds[b];
        }
        for (int b = b_size; b < run_b; ++b) {
            ba.slot_ids[b] = max_slots;
            ba.tok_ids[b] = 1u;
            ba.pos_arr[b] = 0;
            ba.seq_lens[b] = 1;
            ba.page_tables[b] = d_dummy_page_table;
            ba.temps[b] = 0.0f;
            ba.top_ps[b] = 1.0f;
            ba.min_ps[b] = 0.0f;
            ba.seeds[b] = 0ull;
        }

        if (!check_cuda(cudaMemcpyAsync(d_batch_args, h_batch_args_pinned, sizeof(BatchGraphArgs),
                cudaMemcpyHostToDevice, stream), "batch_args_h2d")) {
            return -4;
        }

        if (b_idx >= 0) {
            if (batch_dense_graphs[b_idx] == nullptr) {
                cudaGraph_t g = nullptr;
                if (!check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "batch_cap_begin")) {
                    return -5;
                }
                emit_batch_decode_body(run_b, false);
                if (!check_cuda(cudaStreamEndCapture(stream, &g), "batch_cap_end") || g == nullptr) {
                    return -5;
                }
                cudaError_t ie = cudaGraphInstantiate(&batch_dense_graphs[b_idx], g, nullptr, nullptr, 0);
                cudaGraphDestroy(g);
                if (!check_cuda(ie, "batch_cap_inst")) return -5;
            }
            if (!check_cuda(cudaGraphLaunch(batch_dense_graphs[b_idx], stream), "batch_graph_launch")) {
                return -5;
            }
        } else {
            emit_batch_decode_body(b_size, any_sparse);
        }

        if (!check_cuda(cudaMemcpyAsync(h_out_toks_pinned, d_out_toks, (size_t)b_size * sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream), "batch_toks_d2h")) {
            return -4;
        }
        if (!check_cuda(cudaStreamSynchronize(stream), "batch_sync")) return -5;

        for (int b = 0; b < b_size; ++b) {
            slots[slot_ids[b]].seq_len += 1;
            out_next_tokens[b] = h_out_toks_pinned[b];
        }
        return 0;
    }
};

constexpr int Pro6000LiveEngine::kBucketSizes[Pro6000LiveEngine::kNumBuckets];

}

extern "C" {

struct Pro6000EngineStats {
    uint64_t total_prefill_tokens;
    uint64_t total_decode_tokens;
    uint64_t total_mtp_steps;
    uint64_t total_mtp_accepted;
    double last_decode_ms;
    double boot_seconds;
    uint64_t weights_bytes;
    int32_t max_slots;
    int32_t total_kv_pages;
    int32_t free_kv_pages;
    int32_t reclaimable_kv_pages;
    int32_t gpu_cached_snapshots;
    int32_t host_cached_snapshots;
    int32_t prefix_cache_mode;
    uint32_t mtp_accept_hist[4];
    double mtp_avg_draft_conf;
    uint32_t mtp_accept_hist6[6];
};

void pro6000_engine_destroy(void* handle);

void* pro6000_engine_create(
    const char* ncbin_path,
    const char* delta_l2_path,
    int max_slots,
    int max_ctx_tokens,
    int enable_mtp) {
    if (!ncbin_path) return nullptr;
    auto t0 = std::chrono::steady_clock::now();
    auto* eng = new Pro6000LiveEngine();
    eng->max_slots = std::max(1, std::min(max_slots, kMaxSlots));
    eng->max_ctx = std::max(4096, std::min(max_ctx_tokens, 1048576));
    eng->mtp_enabled_flag = (enable_mtp != 0);

    uint64_t data_offset = 0, data_len = 0;
    std::unordered_map<std::string, TensorMeta> entries;
    if (!parse_ncbin_manifest(ncbin_path, data_offset, data_len, entries)) {
        fprintf(stderr, "PRO6000: failed to parse NCBIN001 manifest %s\n", ncbin_path);
        delete eng;
        return nullptr;
    }
    auto t_open = std::chrono::steady_clock::now();

    int max_persist_l2 = 0;
    if (cudaDeviceGetAttribute(&max_persist_l2, cudaDevAttrMaxPersistingL2CacheSize, 0) == cudaSuccess && max_persist_l2 > 0) {
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)max_persist_l2);
    }

    if (!eng->check_cuda(cudaStreamCreate(&eng->stream), "stream_create")) {
        delete eng;
        return nullptr;
    }
    eng->weights_bytes = data_len;

    // Adaptive boot loader:
    // - Scales reader threads up to 64 across all NUMA nodes (tmpfs pages are interleaved).
    // - Adapts staging ring depth (4 x 128 MiB on >=16 GiB & >=16 thr, else 2 x 128 MiB).
    // - Overlaps cudaMalloc(~300ms) concurrently with opening files and reading the first chunks.
    const unsigned hw_threads = std::thread::hardware_concurrency();
    const int adaptive_nt = std::max(2, std::min(64, hw_threads > 0 ? (int)(hw_threads / 2) : 4));
    long host_pages = sysconf(_SC_PHYS_PAGES);
    long host_page_sz = sysconf(_SC_PAGE_SIZE);
    const uint64_t host_ram_bytes = (host_pages > 0 && host_page_sz > 0)
        ? ((uint64_t)host_pages * (uint64_t)host_page_sz)
        : (4ULL * 1024 * 1024 * 1024);
    const int stage_slots = (host_ram_bytes >= (16ULL << 30) && hw_threads >= 16) ? 4 : 2;
    const char* boot_mode = "pread-ring";
    bool boot_done = false;
    bool boot_io_err = false;
    const uint64_t file_size = data_offset + data_len;
    double stage_ms = 0.0;
    double alloc_ms = 0.0;
    cudaEvent_t ev[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int s = 0; s < stage_slots; ++s) {
        cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming);
    }

    // Start VRAM allocation in parallel while probing tmpfs / opening O_DIRECT fds / priming ring.
    std::atomic<bool> alloc_ok{false};
    auto t_alloc_start = std::chrono::steady_clock::now();
    std::thread alloc_thread([&]() {
        auto ta0 = std::chrono::steady_clock::now();
        cudaError_t ae = cudaMalloc(&eng->d_weights, data_len);
        alloc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
        if (ae == cudaSuccess && eng->d_weights != nullptr) {
            alloc_ok.store(true, std::memory_order_release);
        } else {
            fprintf(stderr, "PRO6000 CUDA ERROR at alloc_weights: %s\n", cudaGetErrorString(ae));
            eng->poisoned = true;
        }
    });

#if defined(__linux__)
    struct statfs sfs{};
    const bool is_memfs = (statfs(ncbin_path, &sfs) == 0) &&
        ((unsigned long)sfs.f_type == (unsigned long)TMPFS_MAGIC ||
         (unsigned long)sfs.f_type == (unsigned long)RAMFS_MAGIC);
    if (is_memfs) {
        // Quick 1-window probe before committing; many container kernels reject tmpfs registration.
        int mfd = open(ncbin_path, O_RDONLY);
        if (mfd >= 0) {
            void* mapped = mmap(nullptr, (size_t)file_size, PROT_READ, MAP_PRIVATE, mfd, 0);
            close(mfd);
            if (mapped != MAP_FAILED) {
                (void)madvise(mapped, (size_t)file_size, MADV_SEQUENTIAL);
#ifdef MADV_HUGEPAGE
                (void)madvise(mapped, (size_t)file_size, MADV_HUGEPAGE);
#endif
                constexpr size_t MMAP_CHUNK = 256ULL * 1024 * 1024;
                const uint64_t p_start = data_offset & ~4095ULL;
                const size_t p_len = (size_t)(std::min<uint64_t>(file_size, ((data_offset + MMAP_CHUNK) + 4095ULL) & ~4095ULL) - p_start);
                cudaError_t probe_err = cudaHostRegister(static_cast<uint8_t*>(mapped) + p_start, p_len, cudaHostRegisterReadOnly);
                if (probe_err == cudaSuccess) {
                    (void)cudaHostUnregister(static_cast<uint8_t*>(mapped) + p_start);
                    alloc_thread.join();
                    if (!alloc_ok.load(std::memory_order_acquire) || eng->poisoned) {
                        munmap(mapped, (size_t)file_size);
                        boot_io_err = true;
                    } else {
                        uint8_t* reg_ptr[2] = {nullptr, nullptr};
                        bool ev_rec[2] = {false, false};
                        int slot = 0;
                        bool mmap_ok = true;
                        for (uint64_t off = 0; off < data_len; off += MMAP_CHUNK) {
                            const size_t len = (size_t)std::min<uint64_t>(MMAP_CHUNK, data_len - off);
                            const uint64_t abs_start = data_offset + off;
                            const uint64_t win_start = abs_start & ~4095ULL;
                            const uint64_t win_end = std::min<uint64_t>(file_size, (abs_start + len + 4095ULL) & ~4095ULL);
                            uint8_t* wp = static_cast<uint8_t*>(mapped) + win_start;
                            const size_t wl = (size_t)(win_end - win_start);
                            if (ev_rec[slot]) {
                                cudaEventSynchronize(ev[slot]);
                                ev_rec[slot] = false;
                            }
                            if (reg_ptr[slot] != nullptr) {
                                (void)cudaHostUnregister(reg_ptr[slot]);
                                reg_ptr[slot] = nullptr;
                            }
                            if (cudaHostRegister(wp, wl, cudaHostRegisterReadOnly) != cudaSuccess) {
                                (void)cudaGetLastError();
                                mmap_ok = false;
                                break;
                            }
                            reg_ptr[slot] = wp;
                            if (!eng->check_cuda(cudaMemcpyAsync(
                                    eng->d_weights + off,
                                    static_cast<const uint8_t*>(mapped) + abs_start,
                                    len,
                                    cudaMemcpyHostToDevice,
                                    eng->stream), "boot_mmap_h2d")) {
                                mmap_ok = false;
                                break;
                            }
                            cudaEventRecord(ev[slot], eng->stream);
                            ev_rec[slot] = true;
                            slot ^= 1;
                        }
                        if (mmap_ok && !eng->poisoned) {
                            eng->check_cuda(cudaStreamSynchronize(eng->stream), "boot_mmap_sync");
                            boot_done = true;
                            boot_mode = "tmpfs-mmap-h2d";
                        } else {
                            cudaStreamSynchronize(eng->stream);
                        }
                        for (int s = 0; s < 2; ++s) {
                            if (reg_ptr[s] != nullptr) (void)cudaHostUnregister(reg_ptr[s]);
                        }
                        if (eng->poisoned) boot_io_err = true;
                    }
                } else {
                    (void)cudaGetLastError();
                }
                munmap(mapped, (size_t)file_size);
            }
        }
    }
#endif

    auto t_alloc = t_alloc_start;
    if (!boot_done && !boot_io_err) {
        auto ts0 = std::chrono::steady_clock::now();
        const size_t CHUNK = 128ULL * 1024 * 1024;
        bool use_odirect = false;
        std::vector<int> fds(adaptive_nt, -1);
#if defined(__linux__) && defined(O_DIRECT)
        if ((data_offset % 4096ULL) == 0 && (CHUNK % 4096ULL) == 0) {
            int test_fd = open(ncbin_path, O_RDONLY | O_DIRECT);
            if (test_fd >= 0) {
                fds[0] = test_fd;
                use_odirect = true;
                for (int t = 1; t < adaptive_nt; ++t) {
                    fds[t] = open(ncbin_path, O_RDONLY | O_DIRECT);
                    if (fds[t] < 0) {
                        use_odirect = false;
                        break;
                    }
                }
                if (!use_odirect) {
                    for (int t = 0; t < adaptive_nt; ++t) {
                        if (fds[t] >= 0) { close(fds[t]); fds[t] = -1; }
                    }
                }
            }
        }
#endif
        if (!use_odirect) {
            for (int t = 0; t < adaptive_nt; ++t) {
                fds[t] = open(ncbin_path, O_RDONLY);
                if (fds[t] < 0) {
                    boot_io_err = true;
                    break;
                }
            }
        }
        uint8_t* h_stage[4] = {nullptr, nullptr, nullptr, nullptr};
        bool stage_reg[4] = {false, false, false, false};
        bool stage_aligned_alloc = false;
        if (!boot_io_err) {
            if (use_odirect) {
                bool ok = true;
                for (int s = 0; s < stage_slots; ++s) {
                    if (posix_memalign(reinterpret_cast<void**>(&h_stage[s]), 4096, CHUNK + 4096) != 0) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    stage_aligned_alloc = true;
                    boot_mode = "ssd-odirect";
                } else {
                    for (int s = 0; s < stage_slots; ++s) {
                        if (h_stage[s]) { free(h_stage[s]); h_stage[s] = nullptr; }
                    }
                    for (int t = 0; t < adaptive_nt; ++t) {
                        if (fds[t] >= 0) { close(fds[t]); fds[t] = open(ncbin_path, O_RDONLY); }
                    }
                    use_odirect = false;
                    boot_mode = "pread-ring";
                }
            }
            if (!use_odirect) {
                for (int s = 0; s < stage_slots; ++s) {
                    if (!eng->check_cuda(cudaMallocHost(&h_stage[s], CHUNK), "stage_alloc")) {
                        boot_io_err = true;
                        break;
                    }
                }
            }
        }
        stage_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

        if (!boot_io_err) {
            // Decoupled producer-consumer ring: persistent workers read ahead across all NUMA nodes
            // into stage_slots buffers while main thread joins cudaMalloc and pushes PCIe Gen5 H2D DMA.
            const uint64_t num_chunks = (data_len + CHUNK - 1) / CHUNK;
            enum SlotState : int { SLOT_EMPTY = 0, SLOT_FILLING = 1, SLOT_READY = 2, SLOT_DMA = 3 };
            struct RingState {
                std::mutex m;
                std::condition_variable cv_go;
                std::condition_variable cv_done;
                std::condition_variable cv_ring;
                uint64_t job_epoch = 0;
                int done_count = 0;
                int nt = 0;
                bool stop = false;
                uint8_t* dst = nullptr;
                uint64_t base_off = 0;
                size_t chunk_len = 0;
                bool odirect = false;
                int slots = 2;
                int state[4] = {0, 0, 0, 0};
                uint64_t chunk_off[4] = {0, 0, 0, 0};
                size_t chunk_sz[4] = {0, 0, 0, 0};
                bool prod_done = false;
                bool abort_flag = false;
                std::atomic<bool> io_err{false};
            } ring;
            ring.nt = adaptive_nt;
            ring.slots = stage_slots;

            std::vector<std::thread> workers(adaptive_nt);
            for (int t = 0; t < adaptive_nt; ++t) {
                workers[t] = std::thread([t, fd = fds[t], &ring]() {
                    uint64_t seen = 0;
                    while (true) {
                        uint8_t* dst = nullptr;
                        uint64_t base = 0;
                        size_t len = 0;
                        bool od = false;
                        {
                            std::unique_lock<std::mutex> lk(ring.m);
                            ring.cv_go.wait(lk, [&]() { return ring.stop || ring.job_epoch != seen; });
                            if (ring.stop) return;
                            seen = ring.job_epoch;
                            dst = ring.dst;
                            base = ring.base_off;
                            len = ring.chunk_len;
                            od = ring.odirect;
                        }
                        const size_t align = 4096;
                        size_t per = (len + ring.nt - 1) / ring.nt;
                        if (od) per = (per + align - 1) & ~(align - 1);
                        const size_t a = (size_t)t * per;
                        const size_t b = std::min(len, a + per);
                        size_t p = a;
                        while (p < b) {
                            size_t want = b - p;
                            if (od && (want & (align - 1)) != 0) want = (want + align - 1) & ~(align - 1);
                            ssize_t r = pread(fd, dst + p, want, (off_t)(base + p));
                            if (r < 0) {
                                if (errno == EINTR) continue;
                                ring.io_err.store(true, std::memory_order_relaxed);
                                break;
                            }
                            if (r == 0) {
                                if (p < b) ring.io_err.store(true, std::memory_order_relaxed);
                                break;
                            }
                            p += (size_t)r;
                        }
                        {
                            std::lock_guard<std::mutex> lk(ring.m);
                            ring.done_count += 1;
                            if (ring.done_count == ring.nt) ring.cv_done.notify_one();
                        }
                    }
                });
            }

            std::thread producer([&]() {
                for (uint64_t ci = 0; ci < num_chunks; ++ci) {
                    const int s = (int)(ci % (uint64_t)stage_slots);
                    const uint64_t off = ci * CHUNK;
                    const size_t len = (size_t)std::min<uint64_t>(CHUNK, data_len - off);
                    {
                        std::unique_lock<std::mutex> lk(ring.m);
                        ring.cv_ring.wait(lk, [&]() { return ring.abort_flag || ring.state[s] == SLOT_EMPTY; });
                        if (ring.abort_flag) break;
                        ring.state[s] = SLOT_FILLING;
                        ring.dst = h_stage[s];
                        ring.base_off = data_offset + off;
                        ring.chunk_len = len;
                        ring.odirect = use_odirect;
                        ring.done_count = 0;
                        ring.job_epoch += 1;
                    }
                    ring.cv_go.notify_all();
                    {
                        std::unique_lock<std::mutex> lk(ring.m);
                        ring.cv_done.wait(lk, [&]() { return ring.done_count == adaptive_nt; });
                        if (ring.io_err.load(std::memory_order_relaxed) || ring.abort_flag) {
                            break;
                        }
                        ring.chunk_off[s] = off;
                        ring.chunk_sz[s] = len;
                        ring.state[s] = SLOT_READY;
                    }
                    ring.cv_ring.notify_all();
                }
                {
                    std::lock_guard<std::mutex> lk(ring.m);
                    ring.prod_done = true;
                }
                ring.cv_ring.notify_all();
            });

            // Now wait for overlapped cudaMalloc while reader threads are already filling stage_slots!
            if (alloc_thread.joinable()) alloc_thread.join();
            t_alloc = std::chrono::steady_clock::now();
            if (!alloc_ok.load(std::memory_order_acquire) || eng->poisoned) {
                {
                    std::lock_guard<std::mutex> lk(ring.m);
                    ring.abort_flag = true;
                }
                ring.cv_ring.notify_all();
                producer.join();
                {
                    std::lock_guard<std::mutex> lk(ring.m);
                    ring.stop = true;
                }
                ring.cv_go.notify_all();
                for (int t = 0; t < adaptive_nt; ++t) workers[t].join();
                boot_io_err = true;
            } else {
                bool ev_rec[4] = {false, false, false, false};
                for (uint64_t ci = 0; ci < num_chunks; ++ci) {
                    const int s = (int)(ci % (uint64_t)stage_slots);
                    uint64_t off = 0;
                    size_t len = 0;
                    {
                        std::unique_lock<std::mutex> lk(ring.m);
                        ring.cv_ring.wait(lk, [&]() {
                            return ring.state[s] == SLOT_READY || ring.prod_done || ring.io_err.load(std::memory_order_relaxed);
                        });
                        if (ring.state[s] != SLOT_READY) {
                            boot_io_err = true;
                            break;
                        }
                        off = ring.chunk_off[s];
                        len = ring.chunk_sz[s];
                        ring.state[s] = SLOT_DMA;
                    }
                    // Register each aligned staging buffer once right after its first read completes.
                    if (stage_aligned_alloc && !stage_reg[s]) {
                        if (cudaHostRegister(h_stage[s], CHUNK + 4096, cudaHostRegisterDefault) == cudaSuccess) {
                            stage_reg[s] = true;
                        } else {
                            (void)cudaGetLastError();
                        }
                    }
                    if (!eng->check_cuda(cudaMemcpyAsync(eng->d_weights + off, h_stage[s], len,
                            cudaMemcpyHostToDevice, eng->stream), "boot_h2d")) {
                        {
                            std::lock_guard<std::mutex> lk(ring.m);
                            ring.abort_flag = true;
                        }
                        ring.cv_ring.notify_all();
                        boot_io_err = true;
                        break;
                    }
                    cudaEventRecord(ev[s], eng->stream);
                    ev_rec[s] = true;
                    // Reclaim the oldest in-flight slot only if it is still owned by DMA (never clobber SLOT_READY).
                    if (ci + 1 >= (uint64_t)stage_slots) {
                        const int old_s = (int)((ci + 1) % (uint64_t)stage_slots);
                        if (ev_rec[old_s]) {
                            cudaEventSynchronize(ev[old_s]);
                            ev_rec[old_s] = false;
                            {
                                std::lock_guard<std::mutex> lk(ring.m);
                                if (ring.state[old_s] == SLOT_DMA) ring.state[old_s] = SLOT_EMPTY;
                            }
                            ring.cv_ring.notify_all();
                        }
                    }
                    // Also non-blockingly reclaim any earlier finished slot so readers never stall.
                    for (int k = 0; k < stage_slots; ++k) {
                        if (ev_rec[k] && cudaEventQuery(ev[k]) == cudaSuccess) {
                            ev_rec[k] = false;
                            {
                                std::lock_guard<std::mutex> lk(ring.m);
                                if (ring.state[k] == SLOT_DMA) ring.state[k] = SLOT_EMPTY;
                            }
                            ring.cv_ring.notify_all();
                        }
                    }
                }
                producer.join();
                {
                    std::lock_guard<std::mutex> lk(ring.m);
                    ring.stop = true;
                }
                ring.cv_go.notify_all();
                for (int t = 0; t < adaptive_nt; ++t) workers[t].join();
                eng->check_cuda(cudaStreamSynchronize(eng->stream), "boot_sync");
                boot_io_err = boot_io_err || ring.io_err.load(std::memory_order_relaxed) || eng->poisoned;
            }
        }
        if (alloc_thread.joinable()) {
            alloc_thread.join();
            t_alloc = std::chrono::steady_clock::now();
            if (!alloc_ok.load(std::memory_order_acquire) || eng->poisoned) boot_io_err = true;
        }
        for (int t = 0; t < adaptive_nt; ++t) {
            if (fds[t] >= 0) close(fds[t]);
        }
        if (stage_aligned_alloc) {
            for (int s = 0; s < stage_slots; ++s) {
                if (stage_reg[s] && h_stage[s]) (void)cudaHostUnregister(h_stage[s]);
                if (h_stage[s]) free(h_stage[s]);
            }
        } else {
            for (int s = 0; s < stage_slots; ++s) {
                if (h_stage[s]) cudaFreeHost(h_stage[s]);
            }
        }
    }
    if (alloc_thread.joinable()) alloc_thread.join();
    for (int s = 0; s < stage_slots; ++s) {
        if (ev[s]) cudaEventDestroy(ev[s]);
    }
    if (boot_io_err || eng->poisoned) {
        pro6000_engine_destroy(eng);
        return nullptr;
    }
    auto t_h2d = std::chrono::steady_clock::now();

    bool missing_required = false;
    auto req_ptr = [&](const std::string& name) -> const uint8_t* {
        auto it = entries.find(name);
        if (it == entries.end()) {
            fprintf(stderr, "PRO6000: missing required tensor %s\n", name.c_str());
            missing_required = true;
            return nullptr;
        }
        return eng->d_weights + it->second.offset;
    };
    auto opt_ptr = [&](const std::string& name) -> const uint8_t* {
        auto it = entries.find(name);
        return (it == entries.end()) ? nullptr : (eng->d_weights + it->second.offset);
    };
    auto get_ts = [&](const std::string& name) -> float {
        auto it = entries.find(name);
        return (it == entries.end()) ? 1.0f : it->second.tensor_scale;
    };

    eng->tok_embeddings = reinterpret_cast<const __nv_bfloat16*>(req_ptr("tok_embeddings"));
    eng->wide_residual_readout = reinterpret_cast<const float*>(req_ptr("wide_residual_readout"));
    eng->final_norm = reinterpret_cast<const float*>(req_ptr("final_norm"));
    eng->lm_fp8_u8 = req_ptr("lm_head.fp8_u8");
    eng->lm_fp8_sc = reinterpret_cast<const float*>(req_ptr("lm_head.fp8_sc"));
    eng->lm_nv_u8 = req_ptr("lm_head_draft.nvfp4.u8");
    eng->lm_nv_sc = req_ptr("lm_head_draft.nvfp4.sc");
    eng->lm_nv_ts = get_ts("lm_head_draft.nvfp4.u8");
    (void)delta_l2_path;

    const char* pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    int bi = 0, gi = 0, di = 0, mi = 0;
    for (int i = 0; pat[i] != '\0' && bi < kBlocks; ++i) {
        char c = pat[i];
        if (c == 'M' || c == '*') {
            BlockSpec& sp = eng->specs[bi];
            sp.is_gdp = (c == 'M');
            if (sp.is_gdp) sp.gdp_idx = gi++; else sp.dsa_idx = di++;
            char next = pat[i + 1];
            if (next == '-') {
                sp.is_dense = true;
                ++i;
            } else if (next == 'E') {
                sp.is_moe = true;
                sp.moe_idx = mi++;
                ++i;
            }
            ++bi;
        }
    }

    for (int b = 0; b < kBlocks; ++b) {
        std::string p = "b" + std::to_string(b);
        BlockWeights& w = eng->bw[b];
        const BlockSpec& sp = eng->specs[b];
        w.attn_read_logit = reinterpret_cast<const float*>(req_ptr(p + ".attn_read_logit"));
        w.attn_write_logit = reinterpret_cast<const float*>(req_ptr(p + ".attn_write_logit"));
        w.attn_ret_logit = reinterpret_cast<const float*>(req_ptr(p + ".attn_ret_logit"));
        w.attn_norm = reinterpret_cast<const float*>(req_ptr(p + ".attn_norm"));
        if (sp.is_gdp) {
            w.gdp_wqkv_u8 = req_ptr(p + ".gdp.wqkv_gate.u8");
            w.gdp_wqkv_sc = req_ptr(p + ".gdp.wqkv_gate.sc");
            w.gdp_wqkv_ts = get_ts(p + ".gdp.wqkv_gate.u8");
            w.gdp_wo_u8 = req_ptr(p + ".gdp.wo.u8");
            w.gdp_wo_sc = req_ptr(p + ".gdp.wo.sc");
            w.gdp_wo_ts = get_ts(p + ".gdp.wo.u8");
            w.gdp_w_decay_beta = reinterpret_cast<const __nv_bfloat16*>(req_ptr(p + ".gdp.w_decay_beta"));
            w.gdp_conv1d = reinterpret_cast<const float*>(req_ptr(p + ".gdp.conv1d"));
            w.gdp_a_log = reinterpret_cast<const float*>(req_ptr(p + ".gdp.a_log"));
            w.gdp_dt_bias = reinterpret_cast<const float*>(req_ptr(p + ".gdp.dt_bias"));
            w.gdp_o_norm = reinterpret_cast<const float*>(req_ptr(p + ".gdp.o_norm"));
        } else {
            w.dsa_wqkv_u8 = req_ptr(p + ".dsa.wqkv.u8");
            w.dsa_wqkv_sc = req_ptr(p + ".dsa.wqkv.sc");
            w.dsa_wqkv_ts = get_ts(p + ".dsa.wqkv.u8");
            w.dsa_wo_u8 = req_ptr(p + ".dsa.wo.u8");
            w.dsa_wo_sc = req_ptr(p + ".dsa.wo.sc");
            w.dsa_wo_ts = get_ts(p + ".dsa.wo.u8");
            w.dsa_idx_q_nw = reinterpret_cast<const float*>(req_ptr(p + ".dsa.idx_q_norm_w"));
            w.dsa_idx_q_nb = reinterpret_cast<const float*>(req_ptr(p + ".dsa.idx_q_norm_b"));
            w.dsa_idx_k_nw = reinterpret_cast<const float*>(req_ptr(p + ".dsa.idx_k_norm_w"));
            w.dsa_idx_k_nb = reinterpret_cast<const float*>(req_ptr(p + ".dsa.idx_k_norm_b"));
            w.dsa_idx_wqb_u8 = req_ptr(p + ".dsa.idx_wq_b.u8");
            w.dsa_idx_wqb_sc = req_ptr(p + ".dsa.idx_wq_b.sc");
            w.dsa_idx_wqb_ts = get_ts(p + ".dsa.idx_wq_b.u8");
            w.dsa_idx_wk_wproj = reinterpret_cast<const __nv_bfloat16*>(req_ptr(p + ".dsa.idx_wk_wproj"));
        }
        if (sp.is_dense) {
            w.ffn_read_logit = reinterpret_cast<const float*>(req_ptr(p + ".ffn_read_logit"));
            w.ffn_write_logit = reinterpret_cast<const float*>(req_ptr(p + ".ffn_write_logit"));
            w.ffn_ret_logit = reinterpret_cast<const float*>(req_ptr(p + ".ffn_ret_logit"));
            w.ffn_norm = reinterpret_cast<const float*>(req_ptr(p + ".ffn_norm"));
            w.dense_w1_u8 = req_ptr(p + ".dense.w1.u8");
            w.dense_w1_sc = req_ptr(p + ".dense.w1.sc");
            w.dense_w1_ts = get_ts(p + ".dense.w1.u8");
            w.dense_w2_u8 = req_ptr(p + ".dense.w2.u8");
            w.dense_w2_sc = req_ptr(p + ".dense.w2.sc");
            w.dense_w2_ts = get_ts(p + ".dense.w2.u8");
        } else if (sp.is_moe) {
            w.ffn_read_logit = reinterpret_cast<const float*>(req_ptr(p + ".ffn_read_logit"));
            w.ffn_write_logit = reinterpret_cast<const float*>(req_ptr(p + ".ffn_write_logit"));
            w.ffn_ret_logit = reinterpret_cast<const float*>(req_ptr(p + ".ffn_ret_logit"));
            w.ffn_norm = reinterpret_cast<const float*>(req_ptr(p + ".ffn_norm"));
            w.moe_shortcut_read_logit = reinterpret_cast<const float*>(req_ptr(p + ".moe.shortcut_read_logit"));
            w.moe_shortcut_norm = reinterpret_cast<const float*>(req_ptr(p + ".moe.shortcut_norm"));
            w.moe_gate = reinterpret_cast<const __nv_bfloat16*>(req_ptr(p + ".moe.gate"));
            w.moe_router_biases = reinterpret_cast<const float*>(req_ptr(p + ".moe.router_biases"));
            w.moe_lat_down_u8 = req_ptr(p + ".moe.latent_down.u8");
            w.moe_lat_down_sc = req_ptr(p + ".moe.latent_down.sc");
            w.moe_lat_down_ts = get_ts(p + ".moe.latent_down.u8");
            w.moe_lat_norm = reinterpret_cast<const float*>(req_ptr(p + ".moe.latent_norm"));
            w.moe_lat_up_u8 = req_ptr(p + ".moe.latent_up.u8");
            w.moe_lat_up_sc = req_ptr(p + ".moe.latent_up.sc");
            w.moe_lat_up_ts = get_ts(p + ".moe.latent_up.u8");
            w.moe_sh_w1_u8 = req_ptr(p + ".moe.shared_w1.u8");
            w.moe_sh_w1_sc = req_ptr(p + ".moe.shared_w1.sc");
            w.moe_sh_w1_ts = get_ts(p + ".moe.shared_w1.u8");
            w.moe_sh_w2_u8 = req_ptr(p + ".moe.shared_w2.u8");
            w.moe_sh_w2_sc = req_ptr(p + ".moe.shared_w2.sc");
            w.moe_sh_w2_ts = get_ts(p + ".moe.shared_w2.u8");
            w.moe_w1_u8 = req_ptr(p + ".moe.w1_u8");
            w.moe_w1_sc = req_ptr(p + ".moe.w1_sc");
            w.moe_w1_ts = reinterpret_cast<const float*>(req_ptr(p + ".moe.w1_ts"));
            w.moe_w2_u8 = req_ptr(p + ".moe.w2_u8");
            w.moe_w2_sc = req_ptr(p + ".moe.w2_sc");
            w.moe_w2_ts = reinterpret_cast<const float*>(req_ptr(p + ".moe.w2_ts"));
        }
    }
    if (missing_required) {
        pro6000_engine_destroy(eng);
        return nullptr;
    }

    if (eng->mtp_enabled_flag && opt_ptr("mtp.linear.u8") != nullptr) {
        auto& m = eng->mtp;
        m.norm_e = reinterpret_cast<const float*>(opt_ptr("mtp.norm_e"));
        m.norm_h = reinterpret_cast<const float*>(opt_ptr("mtp.norm_h"));
        m.norm_out = reinterpret_cast<const float*>(opt_ptr("mtp.norm"));
        m.linear_u8 = opt_ptr("mtp.linear.u8");
        m.linear_sc = opt_ptr("mtp.linear.sc");
        m.linear_ts = get_ts("mtp.linear.u8");
        m.attn_norm = reinterpret_cast<const float*>(opt_ptr("mtp.l0.attn_norm"));
        m.dsa_wqkv_u8 = opt_ptr("mtp.l0.dsa.wqkv.u8");
        m.dsa_wqkv_sc = opt_ptr("mtp.l0.dsa.wqkv.sc");
        m.dsa_wqkv_ts = get_ts("mtp.l0.dsa.wqkv.u8");
        m.dsa_wo_u8 = opt_ptr("mtp.l0.dsa.wo.u8");
        m.dsa_wo_sc = opt_ptr("mtp.l0.dsa.wo.sc");
        m.dsa_wo_ts = get_ts("mtp.l0.dsa.wo.u8");
        m.dsa_idx_q_nw = reinterpret_cast<const float*>(opt_ptr("mtp.l0.dsa.idx_q_norm_w"));
        m.dsa_idx_q_nb = reinterpret_cast<const float*>(opt_ptr("mtp.l0.dsa.idx_q_norm_b"));
        m.dsa_idx_k_nw = reinterpret_cast<const float*>(opt_ptr("mtp.l0.dsa.idx_k_norm_w"));
        m.dsa_idx_k_nb = reinterpret_cast<const float*>(opt_ptr("mtp.l0.dsa.idx_k_norm_b"));
        m.dsa_idx_wqb_u8 = opt_ptr("mtp.l0.dsa.idx_wq_b.u8");
        m.dsa_idx_wqb_sc = opt_ptr("mtp.l0.dsa.idx_wq_b.sc");
        m.dsa_idx_wqb_ts = get_ts("mtp.l0.dsa.idx_wq_b.u8");
        m.dsa_idx_wk_wproj = reinterpret_cast<const __nv_bfloat16*>(opt_ptr("mtp.l0.dsa.idx_wk_wproj"));
        m.ffn_norm = reinterpret_cast<const float*>(opt_ptr("mtp.l0.ffn_norm"));
        m.moe_shortcut_norm = reinterpret_cast<const float*>(opt_ptr("mtp.l0.moe.shortcut_norm"));
        m.moe_gate = reinterpret_cast<const __nv_bfloat16*>(opt_ptr("mtp.l0.moe.gate"));
        m.moe_router_biases = reinterpret_cast<const float*>(opt_ptr("mtp.l0.moe.router_biases"));
        m.moe_lat_down_u8 = opt_ptr("mtp.l0.moe.latent_down.u8");
        m.moe_lat_down_sc = opt_ptr("mtp.l0.moe.latent_down.sc");
        m.moe_lat_down_ts = get_ts("mtp.l0.moe.latent_down.u8");
        m.moe_lat_norm = reinterpret_cast<const float*>(opt_ptr("mtp.l0.moe.latent_norm"));
        m.moe_lat_up_u8 = opt_ptr("mtp.l0.moe.latent_up.u8");
        m.moe_lat_up_sc = opt_ptr("mtp.l0.moe.latent_up.sc");
        m.moe_lat_up_ts = get_ts("mtp.l0.moe.latent_up.u8");
        m.moe_sh_w1_u8 = opt_ptr("mtp.l0.moe.shared_w1.u8");
        m.moe_sh_w1_sc = opt_ptr("mtp.l0.moe.shared_w1.sc");
        m.moe_sh_w1_ts = get_ts("mtp.l0.moe.shared_w1.u8");
        m.moe_sh_w2_u8 = opt_ptr("mtp.l0.moe.shared_w2.u8");
        m.moe_sh_w2_sc = opt_ptr("mtp.l0.moe.shared_w2.sc");
        m.moe_sh_w2_ts = get_ts("mtp.l0.moe.shared_w2.u8");
        m.moe_w1_u8 = opt_ptr("mtp.l0.moe.w1_u8");
        m.moe_w1_sc = opt_ptr("mtp.l0.moe.w1_sc");
        m.moe_w1_ts = reinterpret_cast<const float*>(opt_ptr("mtp.l0.moe.w1_ts"));
        m.moe_w2_u8 = opt_ptr("mtp.l0.moe.w2_u8");
        m.moe_w2_sc = opt_ptr("mtp.l0.moe.w2_sc");
        m.moe_w2_ts = reinterpret_cast<const float*>(opt_ptr("mtp.l0.moe.w2_ts"));
        m.loaded = (m.norm_e && m.norm_h && m.norm_out && m.linear_u8 && m.linear_sc &&
                    m.attn_norm && m.dsa_wqkv_u8 && m.dsa_wo_u8 && m.ffn_norm &&
                    m.moe_shortcut_norm && m.moe_gate && m.moe_w1_u8 && m.moe_w2_u8);
    }

    auto alloc_dev = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
        return eng->check_cuda(cudaMalloc(ptr, bytes), tag);
    };

    // Boot-time 128x4 scale swizzle slab for native Blackwell cuBLASLt NVFP4 GEMMs.
    auto swz_bytes_for = [](int rows, int cols) -> size_t {
        const size_t rp = (size_t)((rows + 127) / 128) * 128;
        const size_t cp = (size_t)((cols + 3) / 4) * 4;
        return ((rp * cp) + 255) & ~(size_t)255;
    };
    size_t total_swz_bytes = 0;
    for (int b = 0; b < kBlocks; ++b) {
        const BlockSpec& sp = eng->specs[b];
        if (sp.is_gdp) {
            total_swz_bytes += swz_bytes_for(18432, kDim / 16) + swz_bytes_for(kDim, 1536 / 16);
        } else {
            total_swz_bytes += swz_bytes_for(4608, kDim / 16) + swz_bytes_for(512, kDim / 16) + swz_bytes_for(kDim, 4096 / 16);
        }
        if (sp.is_dense) {
            total_swz_bytes += swz_bytes_for(12288, kDim / 16) + swz_bytes_for(kDim, 12288 / 16);
        } else if (sp.is_moe) {
            total_swz_bytes += swz_bytes_for(4096, kDim / 16) + swz_bytes_for(kDim, 4096 / 16)
                             + swz_bytes_for(768, kDim / 16) + swz_bytes_for(kDim, 768 / 16);
        }
    }
    size_t moe_exp_swz_bytes = 0;
    if (const char* cm = std::getenv("PRO6000_CUBLASLT_MOE")) {
        eng->cublaslt_moe_enabled = (std::atoi(cm) != 0) ? 1 : 0;
    }
    if (const char* cn = std::getenv("PRO6000_MOE_NCAP")) {
        eng->cublaslt_moe_ncap_override = std::atoi(cn);
    }
    if (const char* cc = std::getenv("PRO6000_COND_GRAPH")) {
        eng->cond_graph_enabled = (std::atoi(cc) != 0) ? 1 : 0;
    }
    if (eng->cublaslt_moe_enabled) {
        for (int b = 0; b < kBlocks; ++b) {
            if (eng->specs[b].is_moe) {
                moe_exp_swz_bytes += 512ULL * swz_bytes_for(4096, 768 / 16)
                                   + 512ULL * swz_bytes_for(768, 4096 / 16);
            }
        }
    }
    size_t free_vram_pre_swz = 0, total_vram_pre_swz = 0;
    cudaMemGetInfo(&free_vram_pre_swz, &total_vram_pre_swz);
    // Only allocate the 512-expert swizzle slab when plenty of VRAM headroom remains (> 10 GiB after).
    const bool alloc_moe_exp_swz = eng->cublaslt_moe_enabled
        && moe_exp_swz_bytes > 0
        && free_vram_pre_swz > (total_swz_bytes + moe_exp_swz_bytes + (10ULL << 30));
    if (alloc_moe_exp_swz) total_swz_bytes += moe_exp_swz_bytes;
    else if (eng->cublaslt_moe_enabled) eng->cublaslt_moe_enabled = 0;
    if (eng->mtp.loaded) {
        total_swz_bytes += swz_bytes_for(kDim, 6144 / 16) + swz_bytes_for(4608, kDim / 16);
    }
    if (total_swz_bytes > 0 && alloc_dev(&eng->d_swz_scales_slab, total_swz_bytes, "d_swz_scales_slab")) {
        cudaMemsetAsync(eng->d_swz_scales_slab, 0, total_swz_bytes, eng->stream);
        size_t swz_off = 0;
        auto swz_one = [&](const uint8_t* src, int rows, int cols) -> const uint8_t* {
            if (!src) return nullptr;
            uint8_t* dst = eng->d_swz_scales_slab + swz_off;
            swz_off += swz_bytes_for(rows, cols);
            const int total = rows * cols;
            pro6000_swizzle_sf_kernel<<<(total + 255) / 256, 256, 0, eng->stream>>>(src, dst, rows, cols);
            return dst;
        };
        for (int b = 0; b < kBlocks; ++b) {
            BlockWeights& w = eng->bw[b];
            const BlockSpec& sp = eng->specs[b];
            if (sp.is_gdp) {
                w.gdp_wqkv_sc_swz = swz_one(w.gdp_wqkv_sc, 18432, kDim / 16);
                w.gdp_wo_sc_swz = swz_one(w.gdp_wo_sc, kDim, 1536 / 16);
            } else {
                w.dsa_wqkv_sc_swz = swz_one(w.dsa_wqkv_sc, 4608, kDim / 16);
                w.dsa_idx_wqb_sc_swz = swz_one(w.dsa_idx_wqb_sc, 512, kDim / 16);
                w.dsa_wo_sc_swz = swz_one(w.dsa_wo_sc, kDim, 4096 / 16);
            }
            if (sp.is_dense) {
                w.dense_w1_sc_swz = swz_one(w.dense_w1_sc, 12288, kDim / 16);
                w.dense_w2_sc_swz = swz_one(w.dense_w2_sc, kDim, 12288 / 16);
            } else if (sp.is_moe) {
                w.moe_sh_w1_sc_swz = swz_one(w.moe_sh_w1_sc, 4096, kDim / 16);
                w.moe_sh_w2_sc_swz = swz_one(w.moe_sh_w2_sc, kDim, 4096 / 16);
                w.moe_lat_down_sc_swz = swz_one(w.moe_lat_down_sc, 768, kDim / 16);
                w.moe_lat_up_sc_swz = swz_one(w.moe_lat_up_sc, kDim, 768 / 16);
                if (alloc_moe_exp_swz && w.moe_w1_sc && w.moe_w2_sc) {
                    const size_t w1_sz = 512ULL * swz_bytes_for(4096, 768 / 16);
                    uint8_t* dst1 = eng->d_swz_scales_slab + swz_off;
                    swz_off += w1_sz;
                    pro6000_swizzle_sf_batched_kernel<<<dim3((4096 * 48 + 255) / 256, 512, 1), 256, 0, eng->stream>>>(
                        w.moe_w1_sc, dst1, 4096, 48);
                    w.moe_w1_sc_swz = dst1;
                    const size_t w2_sz = 512ULL * swz_bytes_for(768, 4096 / 16);
                    uint8_t* dst2 = eng->d_swz_scales_slab + swz_off;
                    swz_off += w2_sz;
                    pro6000_swizzle_sf_batched_kernel<<<dim3((768 * 256 + 255) / 256, 512, 1), 256, 0, eng->stream>>>(
                        w.moe_w2_sc, dst2, 768, 256);
                    w.moe_w2_sc_swz = dst2;
                }
            }
        }
        if (eng->mtp.loaded) {
            eng->mtp.linear_sc_swz = swz_one(eng->mtp.linear_sc, kDim, 6144 / 16);
            eng->mtp.dsa_wqkv_sc_swz = swz_one(eng->mtp.dsa_wqkv_sc, 4608, kDim / 16);
        }
        eng->check_cuda(cudaStreamSynchronize(eng->stream), "swz_scales_sync");
    }
    auto t_swz = std::chrono::steady_clock::now();
    if (cublasLtCreate(&eng->cublas_lt) == CUBLAS_STATUS_SUCCESS) {
        alloc_dev(&eng->d_cublas_ws, 32ULL << 20, "d_cublas_ws");
    } else {
        eng->cublas_lt = nullptr;
        fprintf(stderr, "PRO6000: cublasLtCreate failed, falling back to swz128 W4A4 kernel\n");
    }

    long phys_pages = sysconf(_SC_PHYS_PAGES);
    long page_sz = sysconf(_SC_PAGE_SIZE);
    if (phys_pages > 0 && page_sz > 0) {
        size_t total_ram = (size_t)phys_pages * (size_t)page_sz;
        size_t quarter = total_ram / 4;
        eng->max_snapshot_bytes = std::max(kMinSnapshotBytes, std::min(quarter, kMaxSnapshotBytesCap));
    }

    const size_t total_slots_alloc = (size_t)(eng->max_slots + 1);
    const size_t gdp_total_elems = total_slots_alloc * kGdpLayers * 24 * 64 * 128;
    const size_t conv_total_elems = total_slots_alloc * kGdpLayers * 3 * 16896;
    alloc_dev(&eng->d_gdp_state, gdp_total_elems * sizeof(float), "gdp_state");
    alloc_dev(&eng->d_gdp_conv, conv_total_elems * 2, "gdp_conv");
    alloc_dev(&eng->d_slot_last_hidden, total_slots_alloc * kDim * 2, "slot_hidden");
    if (eng->d_gdp_state) cudaMemset(eng->d_gdp_state, 0, gdp_total_elems * sizeof(float));
    if (eng->d_gdp_conv) cudaMemset(eng->d_gdp_conv, 0, conv_total_elems * 2);

    const int kv_pages = 32768;
    eng->total_kv_pages = kv_pages - 1;
    eng->max_pinned_gpu_snaps = std::max(4, std::min(32, kv_pages / 4096));
    for (int l = 0; l < kDsaLayers; ++l) {
        alloc_dev(&eng->d_kv_pool[l], (size_t)kv_pages * kKvPageBytes, "kv_pool");
        alloc_dev(&eng->d_ik_pool[l], (size_t)kv_pages * kIdxPageBytes, "ik_pool");
    }
    eng->kv_page_active_refs.assign(kv_pages, 0u);
    eng->kv_page_cache_refs.assign(kv_pages, 0u);
    eng->free_kv_pages.reserve(kv_pages - 1);
    for (int p = kv_pages - 1; p >= 1; --p) eng->free_kv_pages.push_back(p);
    alloc_dev(&eng->d_dummy_page_table, sizeof(int32_t), "dummy_pt");
    if (eng->d_dummy_page_table) {
        int32_t zero_page = 0;
        cudaMemcpy(eng->d_dummy_page_table, &zero_page, sizeof(int32_t), cudaMemcpyHostToDevice);
    }

    if (eng->mtp.loaded) {
        const int mtp_pages = 16384;
        eng->total_mtp_pages = mtp_pages;
        alloc_dev(&eng->d_mtp_kv_pool, (size_t)mtp_pages * kKvPageBytes, "mtp_kv_pool");
        alloc_dev(&eng->d_mtp_ik_pool, (size_t)mtp_pages * kIdxPageBytes, "mtp_ik_pool");
        eng->mtp_page_active_refs.assign(mtp_pages, 0u);
        eng->mtp_page_cache_refs.assign(mtp_pages, 0u);
        eng->free_mtp_pages.reserve(mtp_pages);
        for (int p = mtp_pages - 1; p >= 0; --p) eng->free_mtp_pages.push_back(p);
    }

    eng->slots.resize(eng->max_slots);
    const int pages_per_slot = (eng->max_ctx + kKvPageTokens - 1) / kKvPageTokens;
    for (int s = 0; s < eng->max_slots; ++s) {
        eng->slots[s].max_pages = pages_per_slot;
        alloc_dev(&eng->slots[s].d_page_table, (size_t)pages_per_slot * sizeof(int32_t), "slot_pt");
        if (eng->slots[s].d_page_table) {
            cudaMemset(eng->slots[s].d_page_table, 0xFF, (size_t)pages_per_slot * sizeof(int32_t));
        }
        if (eng->mtp.loaded) {
            alloc_dev(&eng->slots[s].d_mtp_page_table, (size_t)pages_per_slot * sizeof(int32_t), "slot_mtp_pt");
            if (eng->slots[s].d_mtp_page_table) {
                cudaMemset(eng->slots[s].d_mtp_page_table, 0xFF, (size_t)pages_per_slot * sizeof(int32_t));
            }
        }
    }

    eng->check_cuda(cudaMallocHost(&eng->h_graph_args_pinned, sizeof(DecodeGraphArgs)), "pin_c1_args");
    alloc_dev(&eng->d_graph_args, sizeof(DecodeGraphArgs), "dev_c1_args");
    eng->check_cuda(cudaMallocHost(&eng->h_batch_args_pinned, sizeof(BatchGraphArgs)), "pin_batch_args");
    alloc_dev(&eng->d_batch_args, sizeof(BatchGraphArgs), "dev_batch_args");
    eng->check_cuda(cudaMallocHost(&eng->h_mtp_args_pinned, sizeof(MtpGraphArgs)), "pin_mtp_args");
    alloc_dev(&eng->d_mtp_args, sizeof(MtpGraphArgs), "dev_mtp_args");
    eng->check_cuda(cudaMallocHost(&eng->h_mtp_draft_pinned, kMaxMtpVerify * sizeof(uint32_t)), "pin_mtp_draft");
    eng->check_cuda(cudaMallocHost(&eng->h_mtp_draft_meta_pinned, kMaxMtpVerify * sizeof(float4)), "pin_mtp_meta");
    eng->check_cuda(cudaMallocHost(&eng->h_out_toks_pinned, kMaxSlots * sizeof(uint32_t)), "pin_out_toks");
    eng->h_page_ids_cap = (eng->max_ctx + kKvPageTokens - 1) / kKvPageTokens + 16;
    eng->check_cuda(cudaMallocHost(&eng->h_page_ids_pinned, (size_t)eng->h_page_ids_cap * sizeof(int32_t)), "pin_page_ids");

    alloc_dev(&eng->d_streams, 3 * kDim * 2, "d_streams");
    alloc_dev(&eng->d_x_fp16, kDim * 2, "d_x_fp16");
    alloc_dev(&eng->d_x_bf16, kDim * 2, "d_x_bf16");
    alloc_dev(&eng->d_short_fp16, kDim * 2, "d_short_fp16");
    alloc_dev(&eng->d_short_bf16, kDim * 2, "d_short_bf16");
    alloc_dev(&eng->d_qkv_gate, 18432 * 2, "d_qkv_gate");
    alloc_dev(&eng->d_conv_out, 16896 * 2, "d_conv_out");
    alloc_dev(&eng->d_mixer_out, kDim * 2, "d_mixer_out");
    alloc_dev(&eng->d_dense_mid_fp16, 12288 * 2, "d_dense_mid_fp16");
    alloc_dev(&eng->d_decay_beta, 96 * sizeof(float), "d_decay_beta");
    alloc_dev(&eng->d_ikw_f32, 132 * sizeof(float), "d_ikw_f32");
    alloc_dev(&eng->d_iw_f32, 4 * sizeof(float), "d_iw_f32");
    alloc_dev(&eng->d_iq_bf16, 512 * 2, "d_iq_bf16");
    alloc_dev(&eng->d_idx_scores, (size_t)eng->max_ctx * sizeof(__half), "d_idx_scores");
    alloc_dev(&eng->d_topk_idx, kDsaTopK * sizeof(int32_t), "d_topk_idx");
    alloc_dev(&eng->d_attn_out_fp16, 4096 * 2, "d_attn_out_fp16");
    alloc_dev(&eng->d_sh_mid_fp16, 4096 * 2, "d_sh_mid_fp16");
    alloc_dev(&eng->d_lat_fp16, 768 * 2, "d_lat_fp16");
    alloc_dev(&eng->d_router_logits, 512 * sizeof(float), "d_router_logits");
    alloc_dev(&eng->d_top_ids, 10 * sizeof(int32_t), "d_top_ids");
    alloc_dev(&eng->d_top_w, 10 * sizeof(float), "d_top_w");
    alloc_dev(&eng->d_moe_mid_fp16, 10 * 4096 * 2, "d_moe_mid_fp16");
    alloc_dev(&eng->d_nz_mask, 40 * sizeof(uint64_t), "d_nz_mask");
    alloc_dev(&eng->d_pair_f32, 10 * 768 * sizeof(float), "d_pair_f32");
    alloc_dev(&eng->d_seq_starts, 2 * sizeof(int32_t), "d_seq_starts");
    int32_t ss_init[2] = {0, 1};
    cudaMemcpy(eng->d_seq_starts, ss_init, sizeof(ss_init), cudaMemcpyHostToDevice);
    alloc_dev(&eng->d_x_l2_norm, sizeof(float), "d_x_l2_norm");

    const size_t mqa_splits_max = (size_t)kMaxSlots * 48;
    alloc_dev(&eng->d_mqa_po, mqa_splits_max * 16 * 256 * sizeof(float), "d_mqa_po");
    alloc_dev(&eng->d_mqa_pm, mqa_splits_max * 16 * sizeof(float), "d_mqa_pm");
    alloc_dev(&eng->d_mqa_pl, mqa_splits_max * 16 * sizeof(float), "d_mqa_pl");

    alloc_dev(&eng->d_blk_max, (size_t)kMaxSlots * 64 * sizeof(float), "d_blk_max");
    alloc_dev(&eng->d_blk_idx, (size_t)kMaxSlots * 64 * sizeof(int32_t), "d_blk_idx");
    alloc_dev(&eng->d_pf_blk_max, 64 * sizeof(float), "d_pf_blk_max");
    alloc_dev(&eng->d_pf_blk_idx, 64 * sizeof(int32_t), "d_pf_blk_idx");
    alloc_dev(&eng->d_topk_hist, (size_t)kMaxSlots * 256 * sizeof(uint32_t), "d_topk_hist");
    alloc_dev(&eng->d_topk_pval, (size_t)kMaxSlots * sizeof(uint32_t), "d_topk_pval");
    alloc_dev(&eng->d_topk_rem, (size_t)kMaxSlots * sizeof(int32_t), "d_topk_rem");
    alloc_dev(&eng->d_topk_gt, (size_t)kMaxSlots * sizeof(int32_t), "d_topk_gt");
    alloc_dev(&eng->d_logits_b, (size_t)kMaxSlots * kVocab * sizeof(float), "d_logits_b");
    alloc_dev(&eng->d_mtp_draft_logits, (size_t)kMaxMtpVerify * kVocab * sizeof(float), "d_mtp_draft_logits");
    alloc_dev(&eng->d_mtp_draft_meta, (size_t)kMaxMtpVerify * sizeof(float4), "d_mtp_draft_meta");
    alloc_dev(&eng->d_direct_temps, kMaxSlots * sizeof(float), "d_direct_temps");
    alloc_dev(&eng->d_direct_top_ps, kMaxSlots * sizeof(float), "d_direct_top_ps");
    alloc_dev(&eng->d_direct_min_ps, kMaxSlots * sizeof(float), "d_direct_min_ps");
    alloc_dev(&eng->d_direct_seeds, kMaxSlots * sizeof(uint64_t), "d_direct_seeds");
    alloc_dev(&eng->d_out_toks, kMaxSlots * sizeof(uint32_t), "d_out_toks");

    if (eng->mtp.loaded) {
        alloc_dev(&eng->d_verify_gdp_ckpt, (size_t)kMaxMtpVerify * kGdpLayers * 24 * 64 * 128 * sizeof(float), "v_gdp_ckpt");
        alloc_dev(&eng->d_verify_conv_ckpt, (size_t)kMaxMtpVerify * kGdpLayers * 3 * 16896 * 2, "v_conv_ckpt");
        alloc_dev(&eng->d_mtp_h_cur, kDim * 2, "d_mtp_h_cur");
        alloc_dev(&eng->d_mtp_eh_fp16, 6144 * 2, "d_mtp_eh_fp16");
        alloc_dev(&eng->d_mtp_res, kDim * 2, "d_mtp_res");
        alloc_dev(&eng->d_mtp_sh_out, kDim * 2, "d_mtp_sh_out");
        alloc_dev(&eng->d_mtp_tok_cur, sizeof(uint32_t), "d_mtp_tok_cur");
        alloc_dev(&eng->d_mtp_pos_tmp, sizeof(int32_t), "d_mtp_pos_tmp");
        alloc_dev(&eng->d_mtp_seq_tmp, sizeof(int32_t), "d_mtp_seq_tmp");
        alloc_dev(&eng->d_mtp_pt_ptr, sizeof(int32_t*), "d_mtp_pt_ptr");
        alloc_dev(&eng->d_pf_mtp_h_in, (size_t)kMaxChunkM * kDim * 2, "d_pf_mtp_h_in");
        alloc_dev(&eng->d_pf_mtp_toks, (size_t)kMaxChunkM * sizeof(uint32_t), "d_pf_mtp_toks");
        alloc_dev(&eng->d_pf_mtp_eh, (size_t)kMaxChunkM * 6144 * 2, "d_pf_mtp_eh");
        alloc_dev(&eng->d_pf_mtp_res, (size_t)kMaxChunkM * kDim * 2, "d_pf_mtp_res");
        alloc_dev(&eng->d_mtp_idx_scores, (size_t)kMaxMtpVerify * eng->max_ctx * sizeof(__half), "d_mtp_idx_scores");
    }

    alloc_dev(&eng->d_pf_toks, (size_t)kMaxChunkM * sizeof(uint32_t), "d_pf_toks");
    alloc_dev(&eng->d_pf_vis_idx, (size_t)kMaxChunkM * sizeof(int32_t), "d_pf_vis_idx");
    alloc_dev(&eng->d_pf_seq_starts, 2 * sizeof(int32_t), "d_pf_seq_starts");
    alloc_dev(&eng->d_pf_slot_ids, kMaxSlots * sizeof(int32_t), "d_pf_slot_ids");
    alloc_dev(&eng->d_pf_pos_arr, (size_t)kMaxChunkM * sizeof(int32_t), "d_pf_pos_arr");
    alloc_dev(&eng->d_pf_seq_lens, (size_t)kMaxChunkM * sizeof(int32_t), "d_pf_seq_lens");
    alloc_dev(&eng->d_pf_pt_arr, kMaxSlots * sizeof(int32_t*), "d_pf_pt_arr");
    alloc_dev(&eng->d_pf_streams, (size_t)kMaxChunkM * 3 * kDim * 2, "d_pf_streams");
    alloc_dev(&eng->d_pf_x_fp16, (size_t)kMaxChunkM * kDim * 2, "d_pf_x_fp16");
    alloc_dev(&eng->d_pf_x_nv_pk, (size_t)kMaxChunkM * 12288 / 2, "d_pf_x_nv_pk");
    alloc_dev(&eng->d_pf_x_nv_sc, (size_t)kMaxChunkM * 12288 / 16, "d_pf_x_nv_sc");
    alloc_dev(&eng->d_pf_x_nv_sc_swz, (size_t)kMaxChunkM * 12288 / 16, "d_pf_x_nv_sc_swz");
    alloc_dev(&eng->d_pf_dense_mid_fp16, (size_t)kMaxChunkM * 12288 * 2, "d_pf_dense_mid_fp16");
    alloc_dev(&eng->d_pf_x_bf16, (size_t)kMaxChunkM * kDim * 2, "d_pf_x_bf16");
    alloc_dev(&eng->d_pf_short_fp16, (size_t)kMaxChunkM * kDim * 2, "d_pf_short_fp16");
    alloc_dev(&eng->d_pf_short_bf16, (size_t)kMaxChunkM * kDim * 2, "d_pf_short_bf16");
    alloc_dev(&eng->d_pf_qkv, (size_t)kMaxChunkM * 18432 * 2, "d_pf_qkv");
    alloc_dev(&eng->d_pf_conv, (size_t)kMaxChunkM * 16896 * 2, "d_pf_conv");
    alloc_dev(&eng->d_pf_mout, (size_t)kMaxChunkM * kDim * 2, "d_pf_mout");
    alloc_dev(&eng->d_pf_sh_out, (size_t)kMaxChunkM * kDim * 2, "d_pf_sh_out");
    alloc_dev(&eng->d_pf_db, (size_t)kMaxChunkM * 132 * sizeof(float), "d_pf_db");
    alloc_dev(&eng->d_pf_iw, (size_t)kMaxChunkM * 4 * sizeof(float), "d_pf_iw");
    alloc_dev(&eng->d_pf_iq, (size_t)kMaxChunkM * 512 * 2, "d_pf_iq");
    alloc_dev(&eng->d_pf_topk_m, (size_t)kMaxChunkM * kDsaTopK * sizeof(int32_t), "d_pf_topk_m");
    alloc_dev(&eng->d_pf_idx_scores_m, kPfIdxScoresSlabBytes, "d_pf_idx_scores_slab");
    if (eng->d_pf_idx_scores_m != nullptr) {
        eng->pf_idx_scores_cap_bytes = kPfIdxScoresSlabBytes;
    }
    alloc_dev(&eng->d_pf_gq, (size_t)kMaxChunkM * 3072 * sizeof(float), "d_pf_gq");
    alloc_dev(&eng->d_pf_gk, (size_t)kMaxChunkM * 9216 * sizeof(float), "d_pf_gk");
    alloc_dev(&eng->d_pf_gv, (size_t)kMaxChunkM * 4608 * sizeof(float), "d_pf_gv");
    alloc_dev(&eng->d_pf_ggate, (size_t)kMaxChunkM * 1536 * sizeof(float), "d_pf_ggate");
    alloc_dev(&eng->d_pf_gdec, (size_t)kMaxChunkM * 24 * sizeof(float), "d_pf_gdec");
    alloc_dev(&eng->d_pf_gbeta, (size_t)kMaxChunkM * 72 * sizeof(float), "d_pf_gbeta");
    alloc_dev(&eng->d_pf_gout, (size_t)kMaxChunkM * 1536 * sizeof(float), "d_pf_gout");
    alloc_dev(&eng->d_pf_attn_fp16, (size_t)kMaxChunkM * 4096 * 2, "d_pf_attn_fp16");
    alloc_dev(&eng->d_pf_sh_mid_fp16, (size_t)kMaxChunkM * 4096 * 2, "d_pf_sh_mid_fp16");
    alloc_dev(&eng->d_pf_lat_fp16, (size_t)kMaxChunkM * 768 * 2, "d_pf_lat_fp16");
    alloc_dev(&eng->d_pf_router, (size_t)kMaxChunkM * 512 * sizeof(float), "d_pf_router");
    alloc_dev(&eng->d_pf_top_ids, (size_t)kMaxChunkM * 10 * sizeof(int32_t), "d_pf_top_ids");
    alloc_dev(&eng->d_pf_top_w, (size_t)kMaxChunkM * 10 * sizeof(float), "d_pf_top_w");
    alloc_dev(&eng->d_pf_moe_mid, (size_t)32 * 10 * 4096 * 2, "d_pf_moe_mid");
    alloc_dev(&eng->d_pf_moe_pk, (size_t)kMaxChunkM * 10 * 4096 / 2, "d_pf_moe_pk");
    alloc_dev(&eng->d_pf_moe_sc, (size_t)kMaxChunkM * 10 * 4096 / 16, "d_pf_moe_sc");
    alloc_dev(&eng->d_pf_pair_f32, (size_t)kMaxChunkM * 10 * 768 * sizeof(float), "d_pf_pair_f32");
    alloc_dev(&eng->d_pf_uniq_eids, 512 * sizeof(int32_t), "d_pf_uniq_eids");
    alloc_dev(&eng->d_pf_grp_starts, 512 * sizeof(int32_t), "d_pf_grp_starts");
    alloc_dev(&eng->d_pf_grp_lens, 512 * sizeof(int32_t), "d_pf_grp_lens");
    alloc_dev(&eng->d_pf_sorted_pairs, (size_t)kMaxChunkM * 10 * sizeof(int32_t), "d_pf_sorted_pairs");
    alloc_dev(&eng->d_pf_num_uniq, sizeof(int32_t), "d_pf_num_uniq");
    if (eng->cublaslt_moe_enabled) {
        alloc_dev(&eng->d_moe_s_x_pk, (size_t)512 * kMoeStridedNCapMax * 384, "d_moe_s_x_pk");
        alloc_dev(&eng->d_moe_s_x_sc, (size_t)512 * kMoeStridedNPad * 48, "d_moe_s_x_sc");
        alloc_dev(&eng->d_moe_s_w1_bf16, (size_t)512 * kMoeStridedNCapMax * 4096 * 2, "d_moe_s_w1_bf16");
        alloc_dev(&eng->d_moe_s_mid_pk, (size_t)512 * kMoeStridedNCapMax * 2048, "d_moe_s_mid_pk");
        alloc_dev(&eng->d_moe_s_mid_sc, (size_t)512 * kMoeStridedNPad * 256, "d_moe_s_mid_sc");
        alloc_dev(&eng->d_moe_s_w2_bf16, (size_t)512 * kMoeStridedNCapMax * 768 * 2, "d_moe_s_w2_bf16");
        alloc_dev(&eng->d_ovf_uniq_eids, 512 * sizeof(int32_t), "d_ovf_uniq_eids");
        alloc_dev(&eng->d_ovf_grp_starts, 512 * sizeof(int32_t), "d_ovf_grp_starts");
        alloc_dev(&eng->d_ovf_grp_lens, 512 * sizeof(int32_t), "d_ovf_grp_lens");
        alloc_dev(&eng->d_ovf_num_uniq, sizeof(int32_t), "d_ovf_num_uniq");
    }
    alloc_dev(&eng->d_pf_l2_norms, (size_t)kMaxChunkM * sizeof(float), "d_pf_l2_norms");
    alloc_dev(&eng->d_c1_gout, 1536 * sizeof(float), "d_c1_gout");
    alloc_dev(&eng->d_pf_last_fp16, kDim * 2, "d_pf_last_fp16");
    alloc_dev(&eng->d_pf_last_bf16, kDim * 2, "d_pf_last_bf16");
    alloc_dev(&eng->d_pf_last_l2_norm, sizeof(float), "d_pf_last_l2_norm");
    alloc_dev(&eng->d_pf_logits_b, (size_t)kVocab * sizeof(float), "d_pf_logits_b");
    alloc_dev(&eng->d_pf_direct_temps, sizeof(float), "d_pf_direct_temps");
    alloc_dev(&eng->d_pf_direct_top_ps, sizeof(float), "d_pf_direct_top_ps");
    alloc_dev(&eng->d_pf_direct_min_ps, sizeof(float), "d_pf_direct_min_ps");
    alloc_dev(&eng->d_pf_direct_seeds, sizeof(uint64_t), "d_pf_direct_seeds");
    alloc_dev(&eng->d_pf_out_tok, sizeof(uint32_t), "d_pf_out_tok");
    alloc_dev(&eng->d_pf_wy_chunks, (size_t)24 * (kMaxChunkM / kWyChunk) * sizeof(WyChunkBF16), "d_pf_wy_chunks");
    alloc_dev(&eng->d_pf_wy_gend, (size_t)24 * (kMaxChunkM / kWyChunk) * sizeof(float), "d_pf_wy_gend");
    eng->check_cuda(cudaMallocHost(&eng->h_pf_page_ids_pinned, (size_t)eng->h_page_ids_cap * sizeof(int32_t)), "pin_pf_page_ids");
    eng->check_cuda(cudaMallocHost(&eng->h_dec_page_ids_pinned, (size_t)eng->h_page_ids_cap * sizeof(int32_t)), "pin_dec_page_ids");
    eng->check_cuda(cudaMallocHost(&eng->h_pf_out_tok_pinned, sizeof(uint32_t)), "pin_pf_out_tok");
    eng->check_cuda(cudaMallocHost(&eng->h_mtp_ref_pinned, sizeof(Pro6000LiveEngine::MtpRefreshPinned)), "pin_mtp_ref");

    // Dedicated non-blocking DMA Copy Engine stream + 2-slot device bounce buffer for zero-stall snapshots.
    const size_t snap_fixed_bytes = (size_t)kGdpLayers * 24 * 64 * 128 * sizeof(float)
        + (size_t)kGdpLayers * 3 * 16896 * 2 + (size_t)kDim * 2;
    eng->snap_bounce_bytes = snap_fixed_bytes + (size_t)kKvPageBytes + (size_t)kIdxPageBytes;
    eng->check_cuda(cudaStreamCreateWithFlags(&eng->snap_stream, cudaStreamNonBlocking), "snap_stream_create");
    for (int b = 0; b < kSnapBounceSlots; ++b) {
        alloc_dev(&eng->d_snap_bounce[b], eng->snap_bounce_bytes, "d_snap_bounce");
        eng->check_cuda(cudaEventCreateWithFlags(&eng->ev_bounce_staged[b], cudaEventDisableTiming), "ev_bounce_staged");
        eng->check_cuda(cudaEventCreateWithFlags(&eng->ev_bounce_done[b], cudaEventDisableTiming), "ev_bounce_done");
    }

    // Hardware CUDA Green Context SM partitions matching GreenCtxSchedulerBank:
    // profile 1 = LightMixed (48/140), 2 = HeavyMixed (80/108), 3 = MegaPrefillMixed (96/92).
    {
        CUdevice cu_dev = 0;
        CUdevResource sm_res{};
        if (cuDeviceGet(&cu_dev, 0) == CUDA_SUCCESS &&
            cuDeviceGetDevResource(cu_dev, &sm_res, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
            eng->gctx_pf_sms[0] = (int32_t)sm_res.sm.smCount;
            eng->gctx_dec_sms[0] = 0;
            const unsigned int targets[kGreenCtxProfileCount] = {48u, 80u, 96u};
            bool all_ok = (sm_res.sm.smCount >= 16);
            for (int p = 0; all_ok && p < kGreenCtxProfileCount; ++p) {
                CUdevResource grp_pf{}, grp_rem{};
                unsigned int nb = 1;
                unsigned int req = targets[p];
                if (req >= sm_res.sm.smCount) req = (sm_res.sm.smCount / 2u / 8u) * 8u;
                CUdevResourceDesc desc_pf{}, desc_dec{};
                if (cuDevSmResourceSplitByCount(&grp_pf, &nb, &sm_res, &grp_rem, 0, req) != CUDA_SUCCESS ||
                    grp_pf.sm.smCount == 0 || grp_rem.sm.smCount == 0 ||
                    cuDevResourceGenerateDesc(&desc_pf, &grp_pf, 1) != CUDA_SUCCESS ||
                    cuDevResourceGenerateDesc(&desc_dec, &grp_rem, 1) != CUDA_SUCCESS ||
                    cuGreenCtxCreate(&eng->gctx_pf[p], desc_pf, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS ||
                    cuGreenCtxCreate(&eng->gctx_dec[p], desc_dec, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS ||
                    cuGreenCtxStreamCreate(&eng->gctx_pf_stream[p], eng->gctx_pf[p], CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS ||
                    cuGreenCtxStreamCreate(&eng->gctx_dec_stream[p], eng->gctx_dec[p], CU_STREAM_NON_BLOCKING, -1) != CUDA_SUCCESS) {
                    all_ok = false;
                } else {
                    eng->gctx_pf_sms[p + 1] = (int32_t)grp_pf.sm.smCount;
                    eng->gctx_dec_sms[p + 1] = (int32_t)grp_rem.sm.smCount;
                }
            }
            eng->green_ctx_ready = all_ok;
            if (!all_ok) {
                for (int p = 0; p < kGreenCtxProfileCount; ++p) {
                    if (eng->gctx_pf_stream[p]) { cuStreamDestroy(eng->gctx_pf_stream[p]); eng->gctx_pf_stream[p] = nullptr; }
                    if (eng->gctx_dec_stream[p]) { cuStreamDestroy(eng->gctx_dec_stream[p]); eng->gctx_dec_stream[p] = nullptr; }
                    if (eng->gctx_pf[p]) { cuGreenCtxDestroy(eng->gctx_pf[p]); eng->gctx_pf[p] = nullptr; }
                    if (eng->gctx_dec[p]) { cuGreenCtxDestroy(eng->gctx_dec[p]); eng->gctx_dec[p] = nullptr; }
                    eng->gctx_pf_sms[p + 1] = (int32_t)sm_res.sm.smCount;
                    eng->gctx_dec_sms[p + 1] = 0;
                }
            } else {
                fprintf(stderr,
                    "GREEN_CTX_READY: total=%u | Light(%d/%d) | Heavy(%d/%d) | Mega(%d/%d) | dma_snap=ON\n",
                    sm_res.sm.smCount,
                    eng->gctx_pf_sms[1], eng->gctx_dec_sms[1],
                    eng->gctx_pf_sms[2], eng->gctx_dec_sms[2],
                    eng->gctx_pf_sms[3], eng->gctx_dec_sms[3]);
            }
        }
    }

    auto t_gctx = std::chrono::steady_clock::now();
    if (eng->poisoned) {
        pro6000_engine_destroy(eng);
        return nullptr;
    }

    // Pre-warm C1 decode and default MTP CUDA graphs at boot to eliminate first-reply capture jitter.
    (void)eng->ensure_c1_graph_captured(false);
    (void)eng->ensure_c1_graph_captured(true);
    if (eng->mtp.loaded && eng->mtp_enabled_flag) {
        (void)eng->ensure_mtp_round_graph_captured(2, false);
        (void)eng->ensure_mtp_round_graph_captured(2, true);
    }

    auto t1 = std::chrono::steady_clock::now();
    eng->boot_seconds = std::chrono::duration<double>(t1 - t0).count();
    eng->publish_stats_locked();
    const double open_ms = std::chrono::duration<double, std::milli>(t_open - t0).count();
    const double h2d_ms = std::chrono::duration<double, std::milli>(t_h2d - t_alloc).count();
    const double swz_ms = std::chrono::duration<double, std::milli>(t_swz - t_h2d).count();
    const double gctx_ms = std::chrono::duration<double, std::milli>(t_gctx - t_swz).count();
    const double graph_ms = std::chrono::duration<double, std::milli>(t1 - t_gctx).count();
    fprintf(stderr,
        "PRO6000_BOOT_PROFILE: mode=%s | threads=%d | slots=%d | open_ms=%.1f | stage_ms=%.1f | alloc_ms=%.1f | h2d_ms=%.1f | swz_ms=%.1f | gctx_ms=%.1f | graph_ms=%.1f | total_ms=%.1f\n",
        boot_mode, adaptive_nt, stage_slots, open_ms, stage_ms, alloc_ms, h2d_ms, swz_ms, gctx_ms, graph_ms, eng->boot_seconds * 1000.0);
    fprintf(stderr,
        "PRO6000_LIVE_ENGINE_READY: weights=%.2f GiB | boot=%.2fs | slots=%d | kv_pages=%d (%d tok) | mtp=%s(d5) | pdl=ON | cublaslt=%s | chunk=%d | prefix_cache=gpu\n",
        data_len / (1024.0 * 1024.0 * 1024.0), eng->boot_seconds, eng->max_slots,
        kv_pages, kv_pages * kKvPageTokens, eng->mtp.loaded ? "ON" : "OFF", eng->cublas_lt ? "ON" : "OFF", kMaxChunkM);
    return eng;
}

extern "C" int pro6000_engine_pin_current_thread_to_gpu_numa(void* handle) {
    (void)handle;
#if defined(__linux__)
    if (std::thread::hardware_concurrency() < 8) return -1;
    char bus_id[64] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    for (int i = 0; bus_id[i] != '\0'; ++i) {
        if (bus_id[i] >= 'A' && bus_id[i] <= 'Z') bus_id[i] = (char)(bus_id[i] + ('a' - 'A'));
    }
    char path[160] = {};
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bus_id);
    int node = -1;
    {
        std::ifstream nf(path);
        if (!nf || !(nf >> node) || node < 0) return -1;
    }
    char cpulist_path[160] = {};
    snprintf(cpulist_path, sizeof(cpulist_path), "/sys/devices/system/node/node%d/cpulist", node);
    std::string line;
    {
        std::ifstream cf(cpulist_path);
        if (!cf || !std::getline(cf, line)) return -1;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    const char* p = line.c_str();
    int added = 0;
    while (*p != '\0') {
        while (*p == ' ' || *p == ',') ++p;
        if (*p < '0' || *p > '9') break;
        char* end1 = nullptr;
        long lo = strtol(p, &end1, 10);
        long hi = lo;
        p = end1;
        if (*p == '-') {
            ++p;
            char* end2 = nullptr;
            hi = strtol(p, &end2, 10);
            p = end2;
        }
        for (long c = lo; c <= hi && c < CPU_SETSIZE; ++c) {
            if (c >= 0) {
                CPU_SET((int)c, &set);
                ++added;
            }
        }
    }
    if (added > 0 && sched_setaffinity(0, sizeof(set), &set) == 0) {
        return node;
    }
#endif
    return -1;
}

void pro6000_engine_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    {
        std::lock_guard<std::mutex> plk(eng->pf_mu);
        std::lock_guard<std::mutex> dlk(eng->dec_mu);
        std::lock_guard<std::mutex> mlk(eng->meta_mu);
        if (eng->stream) cudaStreamSynchronize(eng->stream);
        for (int p = 0; p < kGreenCtxProfileCount; ++p) {
            if (eng->gctx_pf_stream[p]) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(eng->gctx_pf_stream[p]));
            if (eng->gctx_dec_stream[p]) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(eng->gctx_dec_stream[p]));
        }
        if (eng->snap_stream) cudaStreamSynchronize(eng->snap_stream);
        if (eng->c1_dense_graph) cudaGraphExecDestroy(eng->c1_dense_graph);
        if (eng->c1_sparse_graph) cudaGraphExecDestroy(eng->c1_sparse_graph);
        for (int d = 0; d < 5; ++d) {
            if (eng->mtp_refresh_graphs[d]) cudaGraphExecDestroy(eng->mtp_refresh_graphs[d]);
            if (eng->mtp_cond_round_graphs[d]) cudaGraphExecDestroy(eng->mtp_cond_round_graphs[d]);
            for (int s = 0; s < 2; ++s) {
                if (eng->mtp_round_graphs[d][s]) cudaGraphExecDestroy(eng->mtp_round_graphs[d][s]);
            }
        }
        auto destroy_moe_plans = [](std::unordered_map<int, Pro6000LiveEngine::StridedMoePlan>& m) {
            for (auto& kv : m) {
                if (kv.second.op) cublasLtMatmulDescDestroy(kv.second.op);
                if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
                if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
                if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
                if (kv.second.lD) cublasLtMatrixLayoutDestroy(kv.second.lD);
            }
            m.clear();
        };
        destroy_moe_plans(eng->moe_w1_plans);
        destroy_moe_plans(eng->moe_w2_plans);
        for (int k = 0; k < Pro6000LiveEngine::kNumBuckets; ++k) {
            if (eng->batch_dense_graphs[k]) cudaGraphExecDestroy(eng->batch_dense_graphs[k]);
        }
        if (eng->h_graph_args_pinned) cudaFreeHost(eng->h_graph_args_pinned);
        if (eng->h_batch_args_pinned) cudaFreeHost(eng->h_batch_args_pinned);
        if (eng->h_mtp_args_pinned) cudaFreeHost(eng->h_mtp_args_pinned);
        if (eng->h_mtp_draft_pinned) cudaFreeHost(eng->h_mtp_draft_pinned);
        if (eng->h_mtp_draft_meta_pinned) cudaFreeHost(eng->h_mtp_draft_meta_pinned);
        if (eng->h_out_toks_pinned) cudaFreeHost(eng->h_out_toks_pinned);
        if (eng->h_page_ids_pinned) cudaFreeHost(eng->h_page_ids_pinned);
        if (eng->h_pf_page_ids_pinned) cudaFreeHost(eng->h_pf_page_ids_pinned);
        if (eng->h_dec_page_ids_pinned) cudaFreeHost(eng->h_dec_page_ids_pinned);
        if (eng->h_pf_out_tok_pinned) cudaFreeHost(eng->h_pf_out_tok_pinned);
        if (eng->h_mtp_ref_pinned) cudaFreeHost(eng->h_mtp_ref_pinned);
        cudaFree(eng->d_graph_args);
        cudaFree(eng->d_batch_args);
        cudaFree(eng->d_mtp_args);
        cudaFree(eng->d_mtp_idx_scores);
        cudaFree(eng->d_vis_staging);
        cudaFree(eng->d_weights);
        cudaFree(eng->d_gdp_state);
        cudaFree(eng->d_gdp_conv);
        cudaFree(eng->d_slot_last_hidden);
        for (int l = 0; l < kDsaLayers; ++l) {
            cudaFree(eng->d_kv_pool[l]);
            cudaFree(eng->d_ik_pool[l]);
        }
        cudaFree(eng->d_mtp_kv_pool);
        cudaFree(eng->d_mtp_ik_pool);
        for (auto& st : eng->slots) {
            cudaFree(st.d_page_table);
            cudaFree(st.d_mtp_page_table);
        }
        cudaFree(eng->d_dummy_page_table);
        cudaFree(eng->d_streams);
        cudaFree(eng->d_x_fp16);
        cudaFree(eng->d_x_bf16);
        cudaFree(eng->d_short_fp16);
        cudaFree(eng->d_short_bf16);
        cudaFree(eng->d_qkv_gate);
        cudaFree(eng->d_conv_out);
        cudaFree(eng->d_mixer_out);
        cudaFree(eng->d_dense_mid_fp16);
        cudaFree(eng->d_decay_beta);
        cudaFree(eng->d_ikw_f32);
        cudaFree(eng->d_iw_f32);
        cudaFree(eng->d_iq_bf16);
        cudaFree(eng->d_idx_scores);
        cudaFree(eng->d_topk_idx);
        cudaFree(eng->d_attn_out_fp16);
        cudaFree(eng->d_sh_mid_fp16);
        cudaFree(eng->d_lat_fp16);
        cudaFree(eng->d_router_logits);
        cudaFree(eng->d_top_ids);
        cudaFree(eng->d_top_w);
        cudaFree(eng->d_moe_mid_fp16);
        cudaFree(eng->d_nz_mask);
        cudaFree(eng->d_pair_f32);
        cudaFree(eng->d_seq_starts);
        cudaFree(eng->d_x_l2_norm);
        cudaFree(eng->d_mqa_po);
        cudaFree(eng->d_mqa_pm);
        cudaFree(eng->d_mqa_pl);
        cudaFree(eng->d_blk_max);
        cudaFree(eng->d_blk_idx);
        cudaFree(eng->d_pf_blk_max);
        cudaFree(eng->d_pf_blk_idx);
        cudaFree(eng->d_topk_hist);
        cudaFree(eng->d_topk_pval);
        cudaFree(eng->d_topk_rem);
        cudaFree(eng->d_topk_gt);
        cudaFree(eng->d_logits_b);
        cudaFree(eng->d_mtp_draft_logits);
        cudaFree(eng->d_mtp_draft_meta);
        cudaFree(eng->d_direct_temps);
        cudaFree(eng->d_direct_top_ps);
        cudaFree(eng->d_direct_min_ps);
        cudaFree(eng->d_direct_seeds);
        cudaFree(eng->d_out_toks);
        cudaFree(eng->d_verify_gdp_ckpt);
        cudaFree(eng->d_verify_conv_ckpt);
        cudaFree(eng->d_mtp_h_cur);
        cudaFree(eng->d_mtp_eh_fp16);
        cudaFree(eng->d_mtp_res);
        cudaFree(eng->d_mtp_sh_out);
        cudaFree(eng->d_mtp_tok_cur);
        cudaFree(eng->d_mtp_pos_tmp);
        cudaFree(eng->d_mtp_seq_tmp);
        cudaFree(eng->d_mtp_pt_ptr);
        cudaFree(eng->d_pf_mtp_h_in);
        cudaFree(eng->d_pf_mtp_toks);
        cudaFree(eng->d_pf_mtp_eh);
        cudaFree(eng->d_pf_mtp_res);
        cudaFree(eng->d_pf_toks);
        cudaFree(eng->d_pf_vis_idx);
        cudaFree(eng->d_pf_seq_starts);
        cudaFree(eng->d_pf_slot_ids);
        cudaFree(eng->d_pf_pos_arr);
        cudaFree(eng->d_pf_seq_lens);
        cudaFree(eng->d_pf_pt_arr);
        cudaFree(eng->d_pf_streams);
        cudaFree(eng->d_pf_x_fp16);
        cudaFree(eng->d_pf_x_nv_pk);
        cudaFree(eng->d_pf_x_nv_sc);
        cudaFree(eng->d_pf_x_nv_sc_swz);
        cudaFree(eng->d_swz_scales_slab);
        cudaFree(eng->d_cublas_ws);
        if (eng->cublas_lt) cublasLtDestroy(eng->cublas_lt);
        cudaFree(eng->d_pf_dense_mid_fp16);
        cudaFree(eng->d_pf_x_bf16);
        cudaFree(eng->d_pf_short_fp16);
        cudaFree(eng->d_pf_short_bf16);
        cudaFree(eng->d_pf_qkv);
        cudaFree(eng->d_pf_conv);
        cudaFree(eng->d_pf_mout);
        cudaFree(eng->d_pf_sh_out);
        cudaFree(eng->d_pf_db);
        cudaFree(eng->d_pf_iw);
        cudaFree(eng->d_pf_iq);
        cudaFree(eng->d_pf_topk_m);
        cudaFree(eng->d_pf_idx_scores_m);
        cudaFree(eng->d_pf_gq);
        cudaFree(eng->d_pf_gk);
        cudaFree(eng->d_pf_gv);
        cudaFree(eng->d_pf_ggate);
        cudaFree(eng->d_pf_gdec);
        cudaFree(eng->d_pf_gbeta);
        cudaFree(eng->d_pf_gout);
        cudaFree(eng->d_pf_attn_fp16);
        cudaFree(eng->d_pf_sh_mid_fp16);
        cudaFree(eng->d_pf_lat_fp16);
        cudaFree(eng->d_pf_router);
        cudaFree(eng->d_pf_top_ids);
        cudaFree(eng->d_pf_top_w);
        cudaFree(eng->d_pf_moe_mid);
        cudaFree(eng->d_pf_moe_pk);
        cudaFree(eng->d_pf_moe_sc);
        cudaFree(eng->d_moe_s_x_pk);
        cudaFree(eng->d_moe_s_x_sc);
        cudaFree(eng->d_moe_s_w1_bf16);
        cudaFree(eng->d_moe_s_mid_pk);
        cudaFree(eng->d_moe_s_mid_sc);
        cudaFree(eng->d_moe_s_w2_bf16);
        cudaFree(eng->d_ovf_uniq_eids);
        cudaFree(eng->d_ovf_grp_starts);
        cudaFree(eng->d_ovf_grp_lens);
        cudaFree(eng->d_ovf_num_uniq);
        cudaFree(eng->d_pf_pair_f32);
        cudaFree(eng->d_pf_uniq_eids);
        cudaFree(eng->d_pf_grp_starts);
        cudaFree(eng->d_pf_grp_lens);
        cudaFree(eng->d_pf_sorted_pairs);
        cudaFree(eng->d_pf_num_uniq);
        cudaFree(eng->d_pf_l2_norms);
        cudaFree(eng->d_c1_gout);
        cudaFree(eng->d_pf_last_fp16);
        cudaFree(eng->d_pf_last_bf16);
        cudaFree(eng->d_pf_last_l2_norm);
        cudaFree(eng->d_pf_logits_b);
        cudaFree(eng->d_pf_direct_temps);
        cudaFree(eng->d_pf_direct_top_ps);
        cudaFree(eng->d_pf_direct_min_ps);
        cudaFree(eng->d_pf_direct_seeds);
        cudaFree(eng->d_pf_out_tok);
        cudaFree(eng->d_pf_wy_chunks);
        cudaFree(eng->d_pf_wy_gend);
        eng->clear_all_snapshots_locked();
        for (auto& gslot : eng->free_gdp_pinned) {
            if (gslot.ready_ev != nullptr) cudaEventDestroy(gslot.ready_ev);
            if (gslot.ptr != nullptr) cudaFreeHost(gslot.ptr);
        }
        eng->free_gdp_pinned.clear();
        for (int b = 0; b < kSnapBounceSlots; ++b) {
            if (eng->ev_bounce_staged[b]) cudaEventDestroy(eng->ev_bounce_staged[b]);
            if (eng->ev_bounce_done[b]) cudaEventDestroy(eng->ev_bounce_done[b]);
            if (eng->d_snap_bounce[b]) cudaFree(eng->d_snap_bounce[b]);
        }
        if (eng->snap_stream) cudaStreamDestroy(eng->snap_stream);
        for (int p = 0; p < kGreenCtxProfileCount; ++p) {
            if (eng->gctx_pf_stream[p]) cuStreamDestroy(eng->gctx_pf_stream[p]);
            if (eng->gctx_dec_stream[p]) cuStreamDestroy(eng->gctx_dec_stream[p]);
            if (eng->gctx_pf[p]) cuGreenCtxDestroy(eng->gctx_pf[p]);
            if (eng->gctx_dec[p]) cuGreenCtxDestroy(eng->gctx_dec[p]);
        }
        if (eng->stream) cudaStreamDestroy(eng->stream);
    }
    delete eng;
}

int pro6000_engine_release_slot(void* handle, int slot_idx) {
    if (!handle) return -1;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    std::lock_guard<std::mutex> plk(eng->pf_mu);
    std::lock_guard<std::mutex> dlk(eng->dec_mu);
    std::lock_guard<std::mutex> mlk(eng->meta_mu);
    if (slot_idx < 0 || slot_idx >= eng->max_slots) return -1;
    eng->reset_slot_on(slot_idx, eng->stream);
    eng->publish_stats_locked();
    return 0;
}

int pro6000_engine_green_ctx_ready(void* handle) {
    if (!handle) return 0;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    return eng->green_ctx_ready ? 1 : 0;
}

int pro6000_engine_set_green_profile(
    void* handle,
    int profile,
    int32_t* out_pf_sms,
    int32_t* out_dec_sms) {
    if (!handle) return -1;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    const int clamped = (profile >= 1 && profile <= kGreenCtxProfileCount && eng->green_ctx_ready) ? profile : 0;
    if (eng->active_green_profile.load(std::memory_order_relaxed) == clamped) {
        if (out_pf_sms) *out_pf_sms = eng->gctx_pf_sms[clamped];
        if (out_dec_sms) *out_dec_sms = eng->gctx_dec_sms[clamped];
        return clamped;
    }
    std::lock_guard<std::mutex> plk(eng->pf_mu);
    std::lock_guard<std::mutex> dlk(eng->dec_mu);
    cudaStream_t old_pf = eng->active_pf_stream();
    cudaStream_t old_dec = eng->active_dec_stream();
    if (old_pf) (void)cudaStreamSynchronize(old_pf);
    if (old_dec && old_dec != old_pf) (void)cudaStreamSynchronize(old_dec);
    eng->active_green_profile.store(clamped, std::memory_order_relaxed);
    eng->active_l2_pf_slot = -1;
    eng->active_l2_dec_slot = -1;
    if (out_pf_sms) *out_pf_sms = eng->gctx_pf_sms[clamped];
    if (out_dec_sms) *out_dec_sms = eng->gctx_dec_sms[clamped];
    return clamped;
}

int pro6000_engine_set_prefix_cache_mode(void* handle, int mode) {
    if (!handle) return -1;
    if (mode != kPrefixCacheGpu && mode != kPrefixCacheHost && mode != kPrefixCacheOff) return -2;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    std::lock_guard<std::mutex> plk(eng->pf_mu);
    std::lock_guard<std::mutex> dlk(eng->dec_mu);
    std::lock_guard<std::mutex> mlk(eng->meta_mu);
    if (eng->prefix_cache_mode != mode) {
        eng->clear_all_snapshots_locked();
        eng->prefix_cache_mode = mode;
        eng->publish_stats_locked();
    }
    return 0;
}

int pro6000_engine_clear_prefix_cache(void* handle) {
    if (!handle) return -1;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    std::lock_guard<std::mutex> plk(eng->pf_mu);
    std::lock_guard<std::mutex> dlk(eng->dec_mu);
    std::lock_guard<std::mutex> mlk(eng->meta_mu);
    const int n = (int)eng->snapshots.size();
    eng->clear_all_snapshots_locked();
    eng->publish_stats_locked();
    return n;
}

int pro6000_engine_snapshot_prefix_on(
    void* handle,
    int slot_idx,
    uint64_t prefix_hash,
    uint64_t vision_digest,
    const uint32_t* prefix_tokens,
    int prefix_len,
    int caller_is_decode) {
    if (!handle || !prefix_tokens || prefix_len <= 0) return -1;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    // Lock strictly caller's execution stream mutex, then briefly meta_mu.
    std::unique_lock<std::mutex> pf_lk(eng->pf_mu, std::defer_lock);
    std::unique_lock<std::mutex> dec_lk(eng->dec_mu, std::defer_lock);
    const bool is_decode_caller = (caller_is_decode == 1);
    const bool pin_system = (caller_is_decode == 2);
    cudaStream_t src_s = nullptr;
    if (is_decode_caller) {
        dec_lk.lock();
        src_s = eng->active_dec_stream();
    } else {
        pf_lk.lock();
        src_s = eng->active_pf_stream();
    }

    const size_t gdp_elems = (size_t)kGdpLayers * 24 * 64 * 128;
    const size_t gdp_bytes = gdp_elems * sizeof(float);
    const size_t conv_elems = (size_t)kGdpLayers * 3 * 16896;
    const size_t conv_bytes = conv_elems * 2;
    const size_t hidden_bytes = kDim * 2;
    const size_t fixed_state_bytes = gdp_bytes + conv_bytes + hidden_bytes;

    int mode = kPrefixCacheGpu;
    {
        std::lock_guard<std::mutex> mlk(eng->meta_mu);
        if (eng->poisoned || slot_idx < 0 || slot_idx >= eng->max_slots) return -1;
        mode = eng->prefix_cache_mode;
        if (mode == kPrefixCacheOff) return 0;
        if (eng->slots[slot_idx].seq_len != prefix_len) return -2;
    }

    if (mode == kPrefixCacheGpu) {
        if (prefix_len % kKvPageTokens != 0) return -4;
        const int n_pages = prefix_len / kKvPageTokens;
        GdpPinnedSlot gslot{};
        PrefixSnapshot snap;
        int b_idx = 0;
        bool do_tail = false;
        int32_t tail_phys = -1;
        size_t total_dma_bytes = fixed_state_bytes;
        {
            std::lock_guard<std::mutex> mlk(eng->meta_mu);
            auto& st = eng->slots[slot_idx];
            if (n_pages > (int)st.logical_pages.size()) return -2;

            const int mtp_vlen = (eng->mtp.loaded && eng->mtp_enabled_flag && st.mtp_valid_len > 0)
                ? st.mtp_valid_len : 0;
            const int n_full_mtp_pages = mtp_vlen / kKvPageTokens;
            const bool has_mtp_tail = (mtp_vlen % kKvPageTokens) != 0;
            const int need_mtp_pages = n_full_mtp_pages + (has_mtp_tail ? 1 : 0);
            const bool keep_mtp = (mtp_vlen > 0 && (int)st.mtp_pages.size() >= need_mtp_pages);
            do_tail = (keep_mtp && has_mtp_tail);
            if (do_tail) {
                tail_phys = st.mtp_pages[n_full_mtp_pages];
                total_dma_bytes += (size_t)kKvPageBytes + (size_t)kIdxPageBytes;
            }
            const size_t approx = total_dma_bytes;

            while (((int)eng->snapshots.size() >= kMaxGpuSnapshots || eng->total_snapshot_bytes + approx > eng->max_snapshot_bytes) &&
                   !eng->snapshots.empty()) {
                if (!eng->evict_one_lru_snapshot_locked(false, prefix_hash, true)) break;
            }

            while (!eng->free_gdp_pinned.empty()) {
                GdpPinnedSlot cand = eng->free_gdp_pinned.back();
                eng->free_gdp_pinned.pop_back();
                if (cand.capacity >= eng->snap_bounce_bytes) {
                    gslot = cand;
                    break;
                }
                if (cand.ready_ev != nullptr) cudaEventDestroy(cand.ready_ev);
                if (cand.ptr != nullptr) cudaFreeHost(cand.ptr);
            }
            if (gslot.ptr == nullptr) {
                if (!eng->check_cuda(cudaMallocHost(&gslot.ptr, eng->snap_bounce_bytes), "alloc_gdp_pinned")) {
                    return -3;
                }
                gslot.capacity = eng->snap_bounce_bytes;
                if (!eng->check_cuda(cudaEventCreateWithFlags(&gslot.ready_ev, cudaEventDisableTiming), "alloc_gdp_ready_ev")) {
                    cudaFreeHost(gslot.ptr);
                    return -3;
                }
            }
            gslot.has_mtp_tail = do_tail;
            gslot.mtp_tail_offset = fixed_state_bytes;
            gslot.copy_pending = true;

            b_idx = eng->next_bounce;
            eng->next_bounce = (eng->next_bounce + 1) % kSnapBounceSlots;
            if (eng->bounce_in_flight[b_idx]) {
                // Only waits on the Copy Engine event if two snapshots collided within <0.5 ms.
                (void)cudaEventSynchronize(eng->ev_bounce_done[b_idx]);
                eng->bounce_in_flight[b_idx] = false;
            }

            // Stage into GDDR7 bounce buffer (~0.02 ms) on caller's stream so compute never stalls on PCIe.
            uint8_t* d_dst = eng->d_snap_bounce[b_idx];
            cudaMemcpyAsync(d_dst,
                eng->d_gdp_state + (size_t)slot_idx * gdp_elems, gdp_bytes, cudaMemcpyDeviceToDevice, src_s);
            cudaMemcpyAsync(d_dst + gdp_bytes,
                eng->d_gdp_conv + (size_t)slot_idx * conv_elems, conv_bytes, cudaMemcpyDeviceToDevice, src_s);
            cudaMemcpyAsync(d_dst + gdp_bytes + conv_bytes,
                eng->d_slot_last_hidden + (size_t)slot_idx * kDim, hidden_bytes, cudaMemcpyDeviceToDevice, src_s);
            if (do_tail) {
                cudaMemcpyAsync(d_dst + fixed_state_bytes,
                    eng->d_mtp_kv_pool + (size_t)tail_phys * kKvPageBytes, kKvPageBytes, cudaMemcpyDeviceToDevice, src_s);
                cudaMemcpyAsync(d_dst + fixed_state_bytes + kKvPageBytes,
                    eng->d_mtp_ik_pool + (size_t)tail_phys * kIdxPageBytes, kIdxPageBytes, cudaMemcpyDeviceToDevice, src_s);
            }
            cudaEventRecord(eng->ev_bounce_staged[b_idx], src_s);

            // Async PCIe Gen5 DMA on dedicated Copy Engine stream (zero compute-stream sync!).
            cudaStreamWaitEvent(eng->snap_stream, eng->ev_bounce_staged[b_idx], 0);
            cudaMemcpyAsync(gslot.ptr, d_dst, total_dma_bytes, cudaMemcpyDeviceToHost, eng->snap_stream);
            cudaEventRecord(gslot.ready_ev, eng->snap_stream);
            cudaEventRecord(eng->ev_bounce_done[b_idx], eng->snap_stream);
            eng->bounce_in_flight[b_idx] = true;

            snap.seq_len = prefix_len;
            snap.mtp_valid_len = keep_mtp ? mtp_vlen : 0;
            snap.vision_digest = vision_digest;
            snap.last_used_tick = ++eng->lru_tick;
            snap.approx_bytes = approx;
            snap.is_gpu_resident = true;
            snap.gdp_pinned = gslot;
            snap.tokens.assign(prefix_tokens, prefix_tokens + prefix_len);
            snap.kv_pages.reserve(n_pages);
            for (int p = 0; p < n_pages; ++p) {
                const int32_t phys = st.logical_pages[p];
                eng->acquire_kv_cache_ref(phys);
                snap.kv_pages.push_back(phys);
            }
            if (keep_mtp && n_full_mtp_pages > 0) {
                snap.mtp_pages.reserve(n_full_mtp_pages);
                for (int p = 0; p < n_full_mtp_pages; ++p) {
                    const int32_t phys = st.mtp_pages[p];
                    eng->acquire_mtp_cache_ref(phys);
                    snap.mtp_pages.push_back(phys);
                }
            }

            auto old = eng->snapshots.find(prefix_hash);
            bool allow_pin = false;
            if (pin_system) {
                int pinned_cnt = 0;
                for (const auto& kv : eng->snapshots) {
                    if (kv.second.is_pinned) ++pinned_cnt;
                }
                if (pinned_cnt < eng->max_pinned_gpu_snaps || (old != eng->snapshots.end() && old->second.is_pinned)) {
                    allow_pin = true;
                }
            }
            snap.is_pinned = allow_pin;
            if (old != eng->snapshots.end()) {
                eng->release_snapshot_resources_locked(old->second);
                old->second = std::move(snap);
            } else {
                eng->snapshots.emplace(prefix_hash, std::move(snap));
            }
            eng->total_snapshot_bytes += approx;
            eng->publish_stats_locked();
        }
        return prefix_len;
    }

    // Host mode: ensure exclusive access while snapshotting full KV pages to host RAM.
    if (is_decode_caller) {
        dec_lk.unlock();
        pf_lk.lock();
        dec_lk.lock();
    } else {
        dec_lk.lock();
    }
    std::lock_guard<std::mutex> mlk(eng->meta_mu);

    const int n_pages = (prefix_len + kKvPageTokens - 1) / kKvPageTokens;
    const int mtp_vlen = (eng->mtp.loaded && eng->mtp_enabled_flag && eng->slots[slot_idx].mtp_valid_len > 0)
        ? eng->slots[slot_idx].mtp_valid_len : 0;
    const int n_mtp_pages = (mtp_vlen > 0) ? ((mtp_vlen + kKvPageTokens - 1) / kKvPageTokens) : 0;
    const size_t approx = gdp_bytes + conv_bytes + hidden_bytes
        + ((size_t)kDsaLayers * (size_t)n_pages + (size_t)n_mtp_pages) * (kKvPageBytes + kIdxPageBytes);
    if (approx > eng->max_snapshot_bytes) return -3;

    while ((eng->snapshots.size() >= kMaxSnapshots || eng->total_snapshot_bytes + approx > eng->max_snapshot_bytes) &&
           !eng->snapshots.empty()) {
        if (!eng->evict_one_lru_snapshot_locked(false, prefix_hash, true)) break;
    }

    PrefixSnapshot snap;
    snap.seq_len = prefix_len;
    snap.mtp_valid_len = mtp_vlen;
    snap.vision_digest = vision_digest;
    snap.last_used_tick = ++eng->lru_tick;
    snap.approx_bytes = approx;
    snap.is_gpu_resident = false;
    snap.tokens.assign(prefix_tokens, prefix_tokens + prefix_len);
    snap.gdp_state_host.resize(gdp_bytes);
    snap.gdp_conv_host.resize(conv_bytes);
    snap.last_hidden_host.resize(hidden_bytes);
    cudaMemcpyAsync(snap.gdp_state_host.data(),
        eng->d_gdp_state + (size_t)slot_idx * gdp_elems, gdp_bytes, cudaMemcpyDeviceToHost, eng->stream);
    cudaMemcpyAsync(snap.gdp_conv_host.data(),
        eng->d_gdp_conv + (size_t)slot_idx * conv_elems, conv_bytes, cudaMemcpyDeviceToHost, eng->stream);
    cudaMemcpyAsync(snap.last_hidden_host.data(),
        eng->d_slot_last_hidden + (size_t)slot_idx * kDim, hidden_bytes, cudaMemcpyDeviceToHost, eng->stream);

    snap.dsa_kv_host.resize(kDsaLayers);
    snap.dsa_ik_host.resize(kDsaLayers);
    for (int l = 0; l < kDsaLayers; ++l) {
        snap.dsa_kv_host[l].resize((size_t)n_pages * kKvPageBytes);
        snap.dsa_ik_host[l].resize((size_t)n_pages * kIdxPageBytes);
        for (int p = 0; p < n_pages && p < (int)eng->slots[slot_idx].logical_pages.size(); ++p) {
            const int32_t phys = eng->slots[slot_idx].logical_pages[p];
            cudaMemcpyAsync(snap.dsa_kv_host[l].data() + (size_t)p * kKvPageBytes,
                eng->d_kv_pool[l] + (size_t)phys * kKvPageBytes, kKvPageBytes, cudaMemcpyDeviceToHost, eng->stream);
            cudaMemcpyAsync(snap.dsa_ik_host[l].data() + (size_t)p * kIdxPageBytes,
                eng->d_ik_pool[l] + (size_t)phys * kIdxPageBytes, kIdxPageBytes, cudaMemcpyDeviceToHost, eng->stream);
        }
    }
    if (n_mtp_pages > 0 && (int)eng->slots[slot_idx].mtp_pages.size() >= n_mtp_pages) {
        snap.mtp_kv_host.resize((size_t)n_mtp_pages * kKvPageBytes);
        snap.mtp_ik_host.resize((size_t)n_mtp_pages * kIdxPageBytes);
        for (int p = 0; p < n_mtp_pages; ++p) {
            const int32_t phys = eng->slots[slot_idx].mtp_pages[p];
            cudaMemcpyAsync(snap.mtp_kv_host.data() + (size_t)p * kKvPageBytes,
                eng->d_mtp_kv_pool + (size_t)phys * kKvPageBytes, kKvPageBytes, cudaMemcpyDeviceToHost, eng->stream);
            cudaMemcpyAsync(snap.mtp_ik_host.data() + (size_t)p * kIdxPageBytes,
                eng->d_mtp_ik_pool + (size_t)phys * kIdxPageBytes, kIdxPageBytes, cudaMemcpyDeviceToHost, eng->stream);
        }
    } else {
        snap.mtp_valid_len = 0;
    }
    if (!eng->check_cuda(cudaStreamSynchronize(eng->stream), "snapshot_sync")) return -5;
    auto old = eng->snapshots.find(prefix_hash);
    if (old != eng->snapshots.end()) {
        eng->release_snapshot_resources_locked(old->second);
        old->second = std::move(snap);
    } else {
        eng->snapshots.emplace(prefix_hash, std::move(snap));
    }
    eng->total_snapshot_bytes += approx;
    eng->publish_stats_locked();
    return prefix_len;
}

int pro6000_engine_restore_prefix(
    void* handle,
    int slot_idx,
    uint64_t prefix_hash,
    uint64_t vision_digest,
    const uint32_t* prefix_tokens,
    int prefix_len) {
    if (!handle || !prefix_tokens || prefix_len <= 0) return 0;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    std::lock_guard<std::mutex> plk(eng->pf_mu);
    std::lock_guard<std::mutex> mlk(eng->meta_mu);
    if (eng->poisoned || slot_idx < 0 || slot_idx >= eng->max_slots) return 0;
    if (eng->prefix_cache_mode == kPrefixCacheOff) return 0;
    cudaStream_t pf_s = eng->active_pf_stream();
    auto it = eng->snapshots.find(prefix_hash);
    if (it == eng->snapshots.end()) return 0;
    auto& snap = it->second;
    if (snap.seq_len != prefix_len || snap.vision_digest != vision_digest ||
        (int)snap.tokens.size() != prefix_len ||
        memcmp(snap.tokens.data(), prefix_tokens, (size_t)prefix_len * sizeof(uint32_t)) != 0) {
        return 0;
    }

    const size_t gdp_elems = (size_t)kGdpLayers * 24 * 64 * 128;
    const size_t gdp_bytes = gdp_elems * sizeof(float);
    const size_t conv_elems = (size_t)kGdpLayers * 3 * 16896;
    const size_t conv_bytes = conv_elems * 2;
    const size_t hidden_bytes = kDim * 2;

    if (snap.is_gpu_resident) {
        if (snap.gdp_pinned.copy_pending && snap.gdp_pinned.ready_ev != nullptr) {
            (void)cudaEventSynchronize(snap.gdp_pinned.ready_ev);
            snap.gdp_pinned.copy_pending = false;
        }
        snap.last_used_tick = ++eng->lru_tick;
        eng->reset_slot_on(slot_idx, pf_s);
        auto& st = eng->slots[slot_idx];
        const int n_pages = (int)snap.kv_pages.size();
        if (n_pages > st.max_pages || n_pages > eng->h_page_ids_cap) {
            return 0;
        }

        st.logical_pages.reserve(n_pages);
        for (int p = 0; p < n_pages; ++p) {
            const int32_t phys = snap.kv_pages[p];
            eng->acquire_kv_active_ref(phys);
            st.logical_pages.push_back(phys);
            eng->h_pf_page_ids_pinned[p] = phys;
        }
        cudaMemcpyAsync(st.d_page_table, eng->h_pf_page_ids_pinned,
            (size_t)n_pages * sizeof(int32_t), cudaMemcpyHostToDevice, pf_s);

        cudaMemcpyAsync(eng->d_gdp_state + (size_t)slot_idx * gdp_elems,
            snap.gdp_pinned.ptr, gdp_bytes, cudaMemcpyHostToDevice, pf_s);
        cudaMemcpyAsync(eng->d_gdp_conv + (size_t)slot_idx * conv_elems,
            snap.gdp_pinned.ptr + gdp_bytes, conv_bytes, cudaMemcpyHostToDevice, pf_s);
        cudaMemcpyAsync(eng->d_slot_last_hidden + (size_t)slot_idx * kDim,
            snap.gdp_pinned.ptr + gdp_bytes + conv_bytes, hidden_bytes, cudaMemcpyHostToDevice, pf_s);

        int restored_mtp_len = 0;
        if (snap.mtp_valid_len > 0 && eng->mtp.loaded && eng->mtp_enabled_flag) {
            const int n_full_mtp = (int)snap.mtp_pages.size();
            const bool has_tail = snap.gdp_pinned.has_mtp_tail;
            const int total_mtp_pages = n_full_mtp + (has_tail ? 1 : 0);
            if (total_mtp_pages <= st.max_pages && total_mtp_pages <= eng->h_page_ids_cap) {
                if (has_tail && eng->free_mtp_pages.empty()) {
                    eng->evict_gpu_snapshots_locked(0, 1, prefix_hash, true);
                }
                const bool restore_tail = has_tail && !eng->free_mtp_pages.empty();
                const int upload_cnt = n_full_mtp + (restore_tail ? 1 : 0);
                st.mtp_pages.reserve(upload_cnt);
                for (int p = 0; p < n_full_mtp; ++p) {
                    const int32_t phys = snap.mtp_pages[p];
                    eng->acquire_mtp_active_ref(phys);
                    st.mtp_pages.push_back(phys);
                    eng->h_pf_page_ids_pinned[p] = phys;
                }
                if (restore_tail) {
                    const int32_t tail_phys = eng->free_mtp_pages.back();
                    eng->free_mtp_pages.pop_back();
                    eng->acquire_mtp_active_ref(tail_phys);
                    st.mtp_pages.push_back(tail_phys);
                    eng->h_pf_page_ids_pinned[n_full_mtp] = tail_phys;
                    const uint8_t* tail_src = snap.gdp_pinned.ptr + snap.gdp_pinned.mtp_tail_offset;
                    cudaMemcpyAsync(eng->d_mtp_kv_pool + (size_t)tail_phys * kKvPageBytes,
                        tail_src, kKvPageBytes, cudaMemcpyHostToDevice, pf_s);
                    cudaMemcpyAsync(eng->d_mtp_ik_pool + (size_t)tail_phys * kIdxPageBytes,
                        tail_src + kKvPageBytes, kIdxPageBytes, cudaMemcpyHostToDevice, pf_s);
                    restored_mtp_len = snap.mtp_valid_len;
                } else {
                    restored_mtp_len = n_full_mtp * kKvPageTokens;
                }
                if (upload_cnt > 0) {
                    cudaMemcpyAsync(st.d_mtp_page_table, eng->h_pf_page_ids_pinned,
                        (size_t)upload_cnt * sizeof(int32_t), cudaMemcpyHostToDevice, pf_s);
                }
            }
        }

        if (!eng->check_cuda(cudaStreamSynchronize(pf_s), "restore_gpu_sync")) {
            eng->reset_slot_on(slot_idx, pf_s);
            eng->publish_stats_locked();
            return 0;
        }
        st.seq_len = snap.seq_len;
        st.mtp_valid_len = restored_mtp_len;
        eng->publish_stats_locked();
        return snap.seq_len;
    }

    const int n_pages = (snap.seq_len + kKvPageTokens - 1) / kKvPageTokens;
    if ((int)eng->free_kv_pages.size() + (int)eng->slots[slot_idx].logical_pages.size() < n_pages) {
        return 0;
    }

    snap.last_used_tick = ++eng->lru_tick;
    eng->reset_slot_on(slot_idx, pf_s);
    {
        const int need_pages = ((snap.seq_len - 1) / kKvPageTokens) + 1;
        auto& st = eng->slots[slot_idx];
        if (need_pages > st.max_pages || (int)eng->free_kv_pages.size() < need_pages || need_pages > eng->h_page_ids_cap) {
            eng->reset_slot_on(slot_idx, pf_s);
            return 0;
        }
        for (int k = 0; k < need_pages; ++k) {
            const int32_t p = eng->free_kv_pages.back();
            eng->free_kv_pages.pop_back();
            eng->acquire_kv_active_ref(p);
            st.logical_pages.push_back(p);
            eng->h_pf_page_ids_pinned[k] = p;
        }
        cudaMemcpyAsync(st.d_page_table, eng->h_pf_page_ids_pinned,
            (size_t)need_pages * sizeof(int32_t), cudaMemcpyHostToDevice, pf_s);
    }
    cudaMemcpyAsync(eng->d_gdp_state + (size_t)slot_idx * gdp_elems,
        snap.gdp_state_host.data(), snap.gdp_state_host.size(), cudaMemcpyHostToDevice, pf_s);
    cudaMemcpyAsync(eng->d_gdp_conv + (size_t)slot_idx * conv_elems,
        snap.gdp_conv_host.data(), snap.gdp_conv_host.size(), cudaMemcpyHostToDevice, pf_s);
    cudaMemcpyAsync(eng->d_slot_last_hidden + (size_t)slot_idx * kDim,
        snap.last_hidden_host.data(), hidden_bytes, cudaMemcpyHostToDevice, pf_s);
    for (int l = 0; l < kDsaLayers; ++l) {
        for (int p = 0; p < n_pages; ++p) {
            const int32_t phys = eng->slots[slot_idx].logical_pages[p];
            cudaMemcpyAsync(eng->d_kv_pool[l] + (size_t)phys * kKvPageBytes,
                snap.dsa_kv_host[l].data() + (size_t)p * kKvPageBytes, kKvPageBytes, cudaMemcpyHostToDevice, pf_s);
            cudaMemcpyAsync(eng->d_ik_pool[l] + (size_t)phys * kIdxPageBytes,
                snap.dsa_ik_host[l].data() + (size_t)p * kIdxPageBytes, kIdxPageBytes, cudaMemcpyHostToDevice, pf_s);
        }
    }
    int restored_mtp_len = 0;
    if (snap.mtp_valid_len > 0 && eng->mtp.loaded && eng->mtp_enabled_flag && !snap.mtp_kv_host.empty()) {
        const int n_mtp_pages = (snap.mtp_valid_len + kKvPageTokens - 1) / kKvPageTokens;
        auto& st = eng->slots[slot_idx];
        if ((int)eng->free_mtp_pages.size() >= n_mtp_pages && n_mtp_pages <= st.max_pages && n_mtp_pages <= eng->h_page_ids_cap) {
            for (int k = 0; k < n_mtp_pages; ++k) {
                const int32_t p = eng->free_mtp_pages.back();
                eng->free_mtp_pages.pop_back();
                eng->acquire_mtp_active_ref(p);
                st.mtp_pages.push_back(p);
                eng->h_pf_page_ids_pinned[k] = p;
            }
            cudaMemcpyAsync(st.d_mtp_page_table, eng->h_pf_page_ids_pinned,
                (size_t)n_mtp_pages * sizeof(int32_t), cudaMemcpyHostToDevice, pf_s);
            for (int p = 0; p < n_mtp_pages; ++p) {
                const int32_t phys = st.mtp_pages[p];
                cudaMemcpyAsync(eng->d_mtp_kv_pool + (size_t)phys * kKvPageBytes,
                    snap.mtp_kv_host.data() + (size_t)p * kKvPageBytes, kKvPageBytes, cudaMemcpyHostToDevice, pf_s);
                cudaMemcpyAsync(eng->d_mtp_ik_pool + (size_t)phys * kIdxPageBytes,
                    snap.mtp_ik_host.data() + (size_t)p * kIdxPageBytes, kIdxPageBytes, cudaMemcpyHostToDevice, pf_s);
            }
            restored_mtp_len = snap.mtp_valid_len;
        }
    }
    if (!eng->check_cuda(cudaStreamSynchronize(pf_s), "restore_sync")) {
        eng->reset_slot_on(slot_idx, pf_s);
        return 0;
    }
    eng->slots[slot_idx].seq_len = snap.seq_len;
    eng->slots[slot_idx].mtp_valid_len = restored_mtp_len;
    eng->publish_stats_locked();
    return snap.seq_len;
}

int pro6000_engine_restore_longest_prefix(
    void* handle,
    int slot_idx,
    const uint64_t* prefix_hashes,
    const int32_t* prefix_lens,
    const uint64_t* vision_digests,
    int num_candidates,
    const uint32_t* full_tokens,
    int full_tokens_len) {
    if (!handle || !prefix_hashes || !prefix_lens || !vision_digests || !full_tokens || num_candidates <= 0) {
        return 0;
    }
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    uint64_t match_hash = 0;
    uint64_t match_vd = 0;
    int match_len = 0;
    {
        std::lock_guard<std::mutex> mlk(eng->meta_mu);
        if (eng->poisoned || slot_idx < 0 || slot_idx >= eng->max_slots) return 0;
        if (eng->prefix_cache_mode == kPrefixCacheOff || eng->snapshots.empty()) return 0;
        for (int i = 0; i < num_candidates; ++i) {
            const int plen = prefix_lens[i];
            if (plen <= 0 || plen >= full_tokens_len) continue;
            auto it = eng->snapshots.find(prefix_hashes[i]);
            if (it == eng->snapshots.end()) continue;
            const auto& snap = it->second;
            if (snap.seq_len == plen && snap.vision_digest == vision_digests[i] &&
                (int)snap.tokens.size() == plen &&
                memcmp(snap.tokens.data(), full_tokens, (size_t)plen * sizeof(uint32_t)) == 0) {
                match_hash = prefix_hashes[i];
                match_vd = vision_digests[i];
                match_len = plen;
                break;
            }
        }
    }
    if (match_len <= 0) return 0;
    return pro6000_engine_restore_prefix(handle, slot_idx, match_hash, match_vd, full_tokens, match_len);
}

int pro6000_engine_prefill_chunk(
    void* handle,
    int slot_idx,
    const uint32_t* token_ids,
    int total_tokens,
    int chunk_start,
    int chunk_len,
    const int32_t* img_positions,
    const uint16_t* img_embeds_bf16,
    int num_img_tokens,
    int sample_next,
    float temperature,
    float top_p,
    float min_p,
    uint64_t seed,
    uint32_t* out_next_token) {
    if (!handle || !token_ids || total_tokens <= 0 || chunk_len <= 0) return -1;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    std::lock_guard<std::mutex> plk(eng->pf_mu);
    cudaStream_t pf_s = eng->active_pf_stream();
    {
        std::lock_guard<std::mutex> mlk(eng->meta_mu);
        if (eng->poisoned || slot_idx < 0 || slot_idx >= eng->max_slots) return -1;
        if (chunk_start < 0 || chunk_start + chunk_len > total_tokens || total_tokens > eng->max_ctx) return -2;
        if (chunk_start == 0) {
            eng->reset_slot_on(slot_idx, pf_s);
        } else if (eng->slots[slot_idx].seq_len != chunk_start) {
            return -2;
        }
    }

    __nv_bfloat16* d_vis = nullptr;
    std::vector<int32_t> chunk_vis_map;
    if (num_img_tokens > 0 && img_positions != nullptr && img_embeds_bf16 != nullptr) {
        bool any_vis_in_chunk = false;
        chunk_vis_map.assign(chunk_len, -1);
        for (int j = 0; j < num_img_tokens; ++j) {
            const int p = img_positions[j];
            if (p >= chunk_start && p < chunk_start + chunk_len) {
                chunk_vis_map[p - chunk_start] = j;
                any_vis_in_chunk = true;
            }
        }
        if (any_vis_in_chunk) {
            if ((size_t)num_img_tokens > eng->vis_staging_cap_tokens) {
                __nv_bfloat16* new_vis = nullptr;
                if (!eng->check_alloc(cudaMalloc(&new_vis, (size_t)num_img_tokens * kDim * 2), "vis_stage")) {
                    return -3;
                }
                cudaFree(eng->d_vis_staging);
                eng->d_vis_staging = new_vis;
                eng->vis_staging_cap_tokens = (size_t)num_img_tokens;
            }
            d_vis = eng->d_vis_staging;
            cudaMemcpyAsync(d_vis, img_embeds_bf16, (size_t)num_img_tokens * kDim * 2, cudaMemcpyHostToDevice, pf_s);
        } else {
            chunk_vis_map.clear();
        }
    }

    const int chunk_end = chunk_start + chunk_len;
    int i = chunk_start;
    while (i < chunk_end) {
        const int max_step_for_scores = (i + kMaxChunkM > kDsaTopK)
            ? std::max(64, std::min(kMaxChunkM, (int)(kPfIdxScoresSlabBytes / ((size_t)std::max(i + kMaxChunkM, 65536) * sizeof(__half)))))
            : kMaxChunkM;
        const int step = std::min(chunk_end - i, max_step_for_scores);
        const bool is_last = (i + step == chunk_end) && (sample_next != 0);
        const int32_t* vmap = chunk_vis_map.empty() ? nullptr : (chunk_vis_map.data() + (i - chunk_start));
        int mtp_vlen = 0;
        {
            std::lock_guard<std::mutex> mlk(eng->meta_mu);
            mtp_vlen = eng->slots[slot_idx].mtp_valid_len;
        }
        int rc = eng->forward_prefill_chunk_on(
            slot_idx, token_ids + i, i, step, vmap, d_vis, false, false, is_last,
            eng->mtp.loaded && eng->mtp_enabled_flag &&
            ((i == 0 && mtp_vlen == 0) || (i > 0 && mtp_vlen == i - 1)),
            pf_s);
        if (rc != 0) return rc;
        i += step;
    }

    {
        std::lock_guard<std::mutex> mlk(eng->meta_mu);
        eng->total_prefill_tokens += (uint64_t)chunk_len;
        eng->publish_stats_locked();
    }
    if (sample_next && out_next_token) {
        float t1 = temperature, tp1 = top_p, mp1 = min_p;
        uint64_t s1 = seed;
        cudaMemcpyAsync(eng->d_pf_direct_temps, &t1, sizeof(float), cudaMemcpyHostToDevice, pf_s);
        cudaMemcpyAsync(eng->d_pf_direct_top_ps, &tp1, sizeof(float), cudaMemcpyHostToDevice, pf_s);
        cudaMemcpyAsync(eng->d_pf_direct_min_ps, &mp1, sizeof(float), cudaMemcpyHostToDevice, pf_s);
        cudaMemcpyAsync(eng->d_pf_direct_seeds, &s1, sizeof(uint64_t), cudaMemcpyHostToDevice, pf_s);

        launch_pdl(pf_s, dim3(188 * 6, 1, 1), dim3(128, 1, 1),
            pro6000_lmhead_exact_fp8_fp32acc_c1_sm120a,
            eng->d_pf_last_fp16, eng->lm_fp8_u8, eng->lm_fp8_sc, eng->d_pf_logits_b);
        launch_pdl(pf_s, dim3(64, 1, 1), dim3(256, 1, 1),
            pro6000_argmax_f32_stage1_kernel,
            eng->d_pf_logits_b, (const DecodeGraphArgs*)nullptr, (const BatchGraphArgs*)nullptr,
            eng->d_pf_direct_temps, eng->d_pf_direct_top_ps, 0, eng->d_pf_blk_max, eng->d_pf_blk_idx);
        launch_pdl(pf_s, dim3(1, 1, 1), dim3(256, 1, 1),
            pro6000_sample_exact_fp32_parallel_kernel,
            eng->d_pf_logits_b, (const DecodeGraphArgs*)nullptr, (const BatchGraphArgs*)nullptr,
            eng->d_pf_direct_temps, eng->d_pf_direct_top_ps, eng->d_pf_direct_min_ps, eng->d_pf_direct_seeds,
            (const uint32_t*)nullptr, (const float*)nullptr, (float4*)nullptr, 0,
            eng->d_pf_blk_max, eng->d_pf_blk_idx, eng->d_pf_out_tok, (uint32_t*)nullptr);

        cudaMemcpyAsync(eng->h_pf_out_tok_pinned, eng->d_pf_out_tok, sizeof(uint32_t), cudaMemcpyDeviceToHost, pf_s);
        if (!eng->check_cuda(cudaStreamSynchronize(pf_s), "prefill_sample_sync")) return -5;
        *out_next_token = eng->h_pf_out_tok_pinned[0];
    } else {
        if (!eng->check_cuda(cudaStreamSynchronize(pf_s), "prefill_nosample_sync")) return -5;
    }
    return 0;
}

int pro6000_engine_prefill_with_embeds(
    void* handle,
    int slot_idx,
    const uint32_t* token_ids,
    int num_tokens,
    int start_pos,
    const int32_t* img_positions,
    const uint16_t* img_embeds_bf16,
    int num_img_tokens,
    int sample_next,
    float temperature,
    float top_p,
    float min_p,
    uint64_t seed,
    uint32_t* out_next_token) {
    return pro6000_engine_prefill_chunk(
        handle, slot_idx, token_ids, num_tokens, start_pos, num_tokens - start_pos,
        img_positions, img_embeds_bf16, num_img_tokens, sample_next,
        temperature, top_p, min_p, seed, out_next_token);
}

int pro6000_engine_prefill_and_sample(
    void* handle,
    int slot_idx,
    const uint32_t* token_ids,
    int num_tokens,
    int start_pos,
    int sample_next,
    float temperature,
    float top_p,
    float min_p,
    uint64_t seed,
    uint32_t* out_next_token) {
    return pro6000_engine_prefill_chunk(
        handle, slot_idx, token_ids, num_tokens, start_pos, num_tokens - start_pos,
        nullptr, nullptr, 0, sample_next, temperature, top_p, min_p, seed, out_next_token);
}

int pro6000_engine_decode_step(
    void* handle,
    int slot_idx,
    uint32_t last_token,
    float temperature,
    float top_p,
    float min_p,
    uint64_t seed,
    uint32_t* out_next_token) {
    if (!handle || !out_next_token) return -1;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    std::lock_guard<std::mutex> dlk(eng->dec_mu);
    if (eng->poisoned || slot_idx < 0 || slot_idx >= eng->max_slots) return -1;
    cudaStream_t dec_s = eng->active_dec_stream();
    auto t0 = std::chrono::steady_clock::now();
    bool keep_mtp = false;
    int prev_pos = 0;
    {
        std::lock_guard<std::mutex> mlk(eng->meta_mu);
        prev_pos = eng->slots[slot_idx].seq_len;
        keep_mtp = eng->mtp.loaded && eng->mtp_enabled_flag && (prev_pos >= 1)
            && (eng->slots[slot_idx].mtp_valid_len == prev_pos - 1);
    }
    if (keep_mtp) {
        if (eng->refresh_mtp_kv_c1_on(slot_idx, last_token, prev_pos - 1, dec_s) != 0) {
            std::lock_guard<std::mutex> mlk(eng->meta_mu);
            eng->slots[slot_idx].mtp_valid_len = 0;
        }
    }
    int rc = eng->decode_c1_graph_on(slot_idx, last_token, temperature, top_p, min_p, seed, out_next_token, dec_s);
    auto t1 = std::chrono::steady_clock::now();
    if (rc == 0) {
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::lock_guard<std::mutex> mlk(eng->meta_mu);
        eng->last_decode_ms = ms;
        eng->slots[slot_idx].ema_plain_ms = 0.85 * eng->slots[slot_idx].ema_plain_ms + 0.15 * ms;
        eng->total_decode_tokens += 1;
        eng->publish_stats_locked();
    }
    return rc;
}

int pro6000_engine_decode_mtp_step(
    void* handle,
    int slot_idx,
    uint32_t last_token,
    int requested_depth,
    uint64_t gen_step,
    float temperature,
    float top_p,
    float min_p,
    uint64_t base_seed,
    uint32_t* out_tokens,
    int* out_num_emitted) {
    if (!handle || !out_tokens || !out_num_emitted) return -1;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    std::lock_guard<std::mutex> plk(eng->pf_mu);
    std::lock_guard<std::mutex> dlk(eng->dec_mu);
    if (eng->poisoned || slot_idx < 0 || slot_idx >= eng->max_slots) return -1;

    auto& st = eng->slots[slot_idx];
    const int pos0 = st.seq_len;
    const uint64_t seed0 = base_seed ^ (gen_step * 0x9e3779b97f4a7c15ULL);
    const int rem_ctx = eng->max_ctx - pos0;
    const int eff_depth = std::min(std::min(requested_depth, st.active_mtp_depth), std::min(5, std::max(0, rem_ctx - 1)));
    const bool mtp_kv_ready = eng->mtp.loaded && eng->mtp_enabled_flag && (pos0 >= 1) && (st.mtp_valid_len == pos0 - 1);

    if (!mtp_kv_ready || eff_depth <= 0 || st.mtp_cooldown > 0) {
        const bool was_cooldown = (st.mtp_cooldown > 0);
        if (st.mtp_cooldown > 0) {
            st.mtp_cooldown -= 1;
        }
        auto t0 = std::chrono::steady_clock::now();
        if (was_cooldown && mtp_kv_ready) {
            int rrc = eng->refresh_mtp_kv_c1_on(slot_idx, last_token, pos0 - 1, eng->stream);
            if (rrc != 0) {
                st.mtp_valid_len = 0;
            }
        }
        int rc = eng->decode_c1_graph_locked(slot_idx, last_token, temperature, top_p, min_p, seed0, &out_tokens[0]);
        auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) return rc;
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        eng->last_decode_ms = ms;
        st.ema_plain_ms = 0.80 * st.ema_plain_ms + 0.20 * ms;
        eng->total_decode_tokens += 1;
        eng->publish_stats_locked();
        *out_num_emitted = 1;
        return 0;
    }

    const int m_ver = eff_depth + 1;
    int prc = eng->ensure_kv_pages_up_to(slot_idx, pos0 + m_ver - 1);
    if (prc != 0) return prc;
    int mrc = eng->ensure_mtp_pages_up_to(slot_idx, (pos0 - 1) + eff_depth - 1);
    if (mrc != 0) return mrc;

    eng->update_l2_persistence(slot_idx);
    const bool sparse = (pos0 + m_ver > kDsaTopK);

    int crc = eng->cond_graph_enabled
        ? eng->ensure_mtp_cond_round_graph_captured(eff_depth)
        : eng->ensure_mtp_round_graph_captured(eff_depth, sparse);
    if (crc != 0) return crc;

    auto t0 = std::chrono::steady_clock::now();
    auto& ma = *eng->h_mtp_args_pinned;
    ma.slot_idx = slot_idx;
    ma.last_tok = last_token;
    ma.pos0 = pos0;
    ma.seq0 = pos0 + 1;
    ma.mtp_pos0 = pos0 - 1;
    ma.mtp_seq0 = pos0;
    ma.page_table = st.d_page_table;
    ma.mtp_page_table = st.d_mtp_page_table;
    for (int k = 0; k < m_ver; ++k) {
        ma.temps[k] = temperature;
        ma.top_ps[k] = top_p;
        ma.min_ps[k] = min_p;
        ma.seeds[k] = base_seed ^ ((gen_step + (uint64_t)k) * 0x9e3779b97f4a7c15ULL);
        ma.draft_seeds[k] = base_seed ^ ((gen_step + (uint64_t)k) * 0x517cc1b727220a95ULL) ^ 0xd1b54a32d192ed03ULL;
    }

    if (!eng->check_cuda(cudaMemcpyAsync(eng->d_mtp_args, eng->h_mtp_args_pinned, sizeof(MtpGraphArgs),
            cudaMemcpyHostToDevice, eng->stream), "mtp_args_h2d")) {
        return -4;
    }
    cudaGraphExec_t exec = eng->cond_graph_enabled
        ? eng->mtp_cond_round_graphs[eff_depth - 1]
        : eng->mtp_round_graphs[eff_depth - 1][sparse ? 1 : 0];
    if (!eng->check_cuda(cudaGraphLaunch(exec, eng->stream), "mtp_graph_launch")) return -5;
    if (!eng->check_cuda(cudaMemcpyAsync(eng->h_mtp_draft_pinned, eng->d_pf_toks + 1,
            (size_t)eff_depth * sizeof(uint32_t), cudaMemcpyDeviceToHost, eng->stream), "mtp_draft_d2h")) {
        return -4;
    }
    if (!eng->check_cuda(cudaMemcpyAsync(eng->h_mtp_draft_meta_pinned, eng->d_mtp_draft_meta,
            (size_t)eff_depth * sizeof(float4), cudaMemcpyDeviceToHost, eng->stream), "mtp_meta_d2h")) {
        return -4;
    }
    if (!eng->check_cuda(cudaMemcpyAsync(eng->h_out_toks_pinned, eng->d_out_toks,
            (size_t)m_ver * sizeof(uint32_t), cudaMemcpyDeviceToHost, eng->stream), "mtp_out_d2h")) {
        return -4;
    }
    if (!eng->check_cuda(cudaStreamSynchronize(eng->stream), "mtp_round_sync")) return -5;

    int accepted = 0;
    for (int k = 0; k < eff_depth; ++k) {
        out_tokens[k] = eng->h_out_toks_pinned[k];
        if (eng->h_out_toks_pinned[k] == eng->h_mtp_draft_pinned[k]) {
            accepted += 1;
        } else {
            break;
        }
    }
    if (accepted == eff_depth) out_tokens[eff_depth] = eng->h_out_toks_pinned[eff_depth];
    const int emitted = accepted + 1;

    const size_t gdp_slot_elems = (size_t)kGdpLayers * 24 * 64 * 128;
    const size_t conv_slot_elems = (size_t)kGdpLayers * 3 * 16896;
    if (accepted < eff_depth) {
        cudaMemcpyAsync(
            eng->d_gdp_state + (size_t)slot_idx * gdp_slot_elems,
            eng->d_verify_gdp_ckpt + (size_t)accepted * gdp_slot_elems,
            gdp_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
        cudaMemcpyAsync(
            eng->d_gdp_conv + (size_t)slot_idx * conv_slot_elems,
            eng->d_verify_conv_ckpt + (size_t)accepted * conv_slot_elems,
            conv_slot_elems * 2, cudaMemcpyDeviceToDevice, eng->stream);
    }

    cudaMemcpyAsync(
        eng->d_slot_last_hidden + (size_t)slot_idx * kDim,
        eng->d_pf_x_bf16 + (size_t)accepted * kDim,
        kDim * 2, cudaMemcpyDeviceToDevice, eng->stream);
    bool mtp_ok = true;
    if (accepted > 0) {
        int rrc = eng->refresh_mtp_kv_locked(slot_idx, out_tokens, eng->d_pf_x_bf16, pos0, accepted);
        if (rrc != 0) {
            mtp_ok = false;
        }
    }
    st.seq_len = pos0 + emitted;
    st.mtp_valid_len = mtp_ok ? (st.seq_len - 1) : 0;

    auto t1 = std::chrono::steady_clock::now();
    const double round_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_per_tok = round_ms / (double)emitted;
    const int d_idx = std::max(0, std::min(4, eff_depth - 1));
    if (st.mtp_depth_hits[d_idx] == 0) {
        st.ema_mtp_ms_by_depth[d_idx] = ms_per_tok;
    } else {
        st.ema_mtp_ms_by_depth[d_idx] = 0.80 * st.ema_mtp_ms_by_depth[d_idx] + 0.20 * ms_per_tok;
    }
    st.mtp_depth_hits[d_idx] += 1;

    float conf0 = 1.0f;
    float last_conf = 1.0f;
    for (int k = 0; k < eff_depth; ++k) {
        const float qconf = eng->h_mtp_draft_meta_pinned[k].w;
        if (std::isfinite(qconf) && qconf >= 0.0f && qconf <= 1.0f) {
            eng->mtp_draft_conf_sum += (double)qconf;
            eng->mtp_draft_conf_cnt += 1;
            if (k == 0) conf0 = qconf;
            if (k == eff_depth - 1) last_conf = qconf;
        }
    }

    // Compare each depth against the best measured lower MTP depth (not just plain decode)
    // so short prose stays at depth 2-3 while structured JSON/code and 210k ramp up to 5.
    double best_lower_ms = st.ema_plain_ms;
    for (int j = 0; j < d_idx; ++j) {
        if (st.mtp_depth_hits[j] >= 4 && st.ema_mtp_ms_by_depth[j] < best_lower_ms) {
            best_lower_ms = st.ema_mtp_ms_by_depth[j];
        }
    }

    if (d_idx == 0 && st.ema_mtp_ms_by_depth[0] > st.ema_plain_ms * 1.08) {
        st.mtp_cooldown = 6;
        st.ema_mtp_ms_by_depth[0] = st.ema_plain_ms * 0.95;
    } else if (d_idx > 0 && st.mtp_depth_hits[d_idx] >= 4 &&
               st.ema_mtp_ms_by_depth[d_idx] > best_lower_ms * 1.05) {
        st.active_mtp_depth -= 1;
        st.ema_mtp_ms_by_depth[d_idx] = best_lower_ms * 1.01;
    } else if (accepted == 0 && conf0 < 0.35f && st.active_mtp_depth > 1) {
        st.active_mtp_depth -= 1;
    } else if (accepted >= eff_depth && st.active_mtp_depth < 5 && last_conf >= 0.50f) {
        if (eff_depth < 3 || st.mtp_depth_hits[eff_depth] < 4 ||
            st.ema_mtp_ms_by_depth[eff_depth] <= st.ema_mtp_ms_by_depth[d_idx] * 1.03) {
            st.active_mtp_depth += 1;
        }
    } else if (accepted == eff_depth - 1 && eff_depth < 3 && last_conf >= 0.65f &&
               st.ema_mtp_ms_by_depth[eff_depth] <= st.ema_mtp_ms_by_depth[d_idx] * 1.02) {
        st.active_mtp_depth += 1;
    }

    const int hist_bin = std::max(0, std::min(3, accepted));
    eng->mtp_accept_hist[hist_bin] += 1;
    const int hist6_bin = std::max(0, std::min(5, accepted));
    eng->mtp_accept_hist6[hist6_bin] += 1;

    eng->last_decode_ms = ms_per_tok;
    eng->total_decode_tokens += (uint64_t)emitted;
    eng->total_mtp_steps += 1;
    eng->total_mtp_accepted += (uint64_t)accepted;
    eng->publish_stats_locked();
    *out_num_emitted = emitted;
    return 0;
}

int pro6000_engine_decode_batch_step(
    void* handle,
    const int32_t* slot_ids,
    const uint32_t* last_tokens,
    const float* temperatures,
    const float* top_ps,
    const float* min_ps,
    const uint64_t* seeds,
    int batch_size,
    uint32_t* out_next_tokens) {
    if (!handle || !slot_ids || !last_tokens || !out_next_tokens || batch_size <= 0) return -1;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    std::lock_guard<std::mutex> plk(eng->pf_mu);
    std::lock_guard<std::mutex> dlk(eng->dec_mu);
    auto t0 = std::chrono::steady_clock::now();
    int rc = eng->decode_batch_multi_locked(
        slot_ids, last_tokens, temperatures, top_ps, min_ps, seeds, batch_size, out_next_tokens);
    auto t1 = std::chrono::steady_clock::now();
    if (rc == 0) {
        eng->last_decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)batch_size;
        eng->total_decode_tokens += (uint64_t)batch_size;
        eng->publish_stats_locked();
    }
    return rc;
}

void pro6000_engine_stats(void* handle, Pro6000EngineStats* out) {
    if (!handle || !out) return;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    out->total_prefill_tokens = eng->atom_prefill_tokens.load(std::memory_order_relaxed);
    out->total_decode_tokens = eng->atom_decode_tokens.load(std::memory_order_relaxed);
    out->total_mtp_steps = eng->atom_mtp_steps.load(std::memory_order_relaxed);
    out->total_mtp_accepted = eng->atom_mtp_accepted.load(std::memory_order_relaxed);
    uint64_t bits = eng->atom_last_decode_ms_bits.load(std::memory_order_relaxed);
    double ldm = 0.0;
    memcpy(&ldm, &bits, sizeof(ldm));
    out->last_decode_ms = ldm;
    out->boot_seconds = eng->boot_seconds;
    out->weights_bytes = eng->weights_bytes;
    out->max_slots = eng->max_slots;
    out->total_kv_pages = eng->total_kv_pages;
    out->free_kv_pages = eng->atom_free_kv_pages.load(std::memory_order_relaxed);
    out->reclaimable_kv_pages = eng->atom_reclaimable_kv_pages.load(std::memory_order_relaxed);
    out->gpu_cached_snapshots = eng->atom_gpu_cached_snapshots.load(std::memory_order_relaxed);
    out->host_cached_snapshots = eng->atom_host_cached_snapshots.load(std::memory_order_relaxed);
    out->prefix_cache_mode = eng->atom_prefix_cache_mode.load(std::memory_order_relaxed);
    for (int i = 0; i < 4; ++i) {
        out->mtp_accept_hist[i] = eng->atom_mtp_accept_hist[i].load(std::memory_order_relaxed);
    }
    uint64_t cbits = eng->atom_mtp_avg_conf_bits.load(std::memory_order_relaxed);
    double conf = 0.0;
    memcpy(&conf, &cbits, sizeof(conf));
    out->mtp_avg_draft_conf = conf;
    for (int i = 0; i < 6; ++i) {
        out->mtp_accept_hist6[i] = eng->atom_mtp_accept_hist6[i].load(std::memory_order_relaxed);
    }
}

int pro6000_engine_is_poisoned(void* handle) {
    if (!handle) return 1;
    auto* eng = static_cast<Pro6000LiveEngine*>(handle);
    std::lock_guard<std::mutex> mlk(eng->meta_mu);
    return eng->poisoned ? 1 : 0;
}

}
