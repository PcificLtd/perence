#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#error "muse-glimmer-5090 requires native Blackwell sm_120a"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "vision_sm120a.cuh"

#if defined(__linux__)
#include <fcntl.h>
#include <linux/magic.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#ifndef TMPFS_MAGIC
#define TMPFS_MAGIC 0x01021994
#endif
#ifndef RAMFS_MAGIC
#define RAMFS_MAGIC 0x858458f6
#endif
#endif

static constexpr int kLayers = 52;
static constexpr int kSwaLayers = 39;
static constexpr int kGlobalLayers = 13;
static constexpr int kDim = 6656;
static constexpr int kFfn = 19968;
static constexpr int kQHeads = 32;
static constexpr int kKvHeads = 2;
static constexpr int kHeadDim = 128;
static constexpr int kQDim = kQHeads * kHeadDim;
static constexpr int kKvDim = kKvHeads * kHeadDim;
static constexpr int kQkvgDim = kQDim + 2 * kKvDim + kQDim;
static constexpr int kSwaWin = 2048;
static constexpr int kVocab = 202048;
static constexpr int kPageTok = 64;
static constexpr float kRopeTheta = 500000.0f;
static constexpr float kRmsEps = 1e-5f;
static constexpr float kPostNormEps = 1e-8f;
static constexpr float kQkScale = 3.87f;
static constexpr float kAttnScale = 0.08838834764831845f;
static constexpr float kLog2e = 1.4426950408889634f;
static constexpr float kAttnScaleLog2e = kAttnScale * kLog2e;
static constexpr float kOutMult = 0.19611613513818404f;
static constexpr float kSoftcap = 20.0f;
static constexpr int kDfLayers = 5;
static constexpr int kDfKvHeads = 8;
static constexpr int kDfKvDim = kDfKvHeads * kHeadDim;
static constexpr int kDfQkvDim = kQDim + 2 * kDfKvDim;
static constexpr int kDfTapLayers[5] = {1, 13, 25, 37, 49};
static constexpr int kMaxTopK = 64;
static constexpr int kTopKCtas = 170;
static constexpr int kLmCtas = 680;
static constexpr int kMaxGraphT = 64;
static constexpr int kMaxBatchSlots = 64;
static constexpr int kMaxMxf4M = 64;
static constexpr int kMaxBatchSeen = 4096;
static constexpr int kMaxPrefillTok = 4096;
static constexpr int kSwaStageCap = (kSwaLayers * kMaxGraphT > kMaxPrefillTok) ? (kSwaLayers * kMaxGraphT) : kMaxPrefillTok;

__constant__ float c_rope_inv_freq[kHeadDim / 2];

static int g_use_pdl = 1;
static int g_use_h2 = 1;
static int g_use_rpw = 2;
static int g_use_ffn_rpw = 1;
static int g_use_graph = 1;
static int g_use_dflash2 = 1;
static int g_use_w4a4_pf = 1;
static int g_df_sel = 1;
static int g_df_conv = 1;
static int g_df_logit_cap = 0;
static int g_df_norm_emb = 0;
static int g_df_tap_shift = 0;
static int g_df_draft_k = 15;
static int g_df_leviathan = 1;
static int g_df_verify_tc = 1;
static int g_df_log = 0;
static int g_df_prof = 0;
static int g_df_fp4 = 1;
static int g_df_ctx_fp4 = 1;
static int g_df_graph = 1;
static int g_bdf_graph = 0;
static int g_lt_autotune = 1;
static int g_qkv_fp4 = 1;
static int g_lm_fp4 = 0;
static float g_dyn_act_s2 = 1.0f / 16.0f;
static int g_tc_min_tok = 4;
static int g_mxf4_m16 = 1;
static int g_m1_mxf4 = 0;
static int g_v_swa_splits = 16;
static int g_df_splits = 16;
static int g_prefill_tile_mode = 0;
static constexpr int kDfTopKSplits = 8;
static constexpr int kDecScratchTok = 64;

static inline bool mg5090_layer_is_global(int l) { return (l & 3) == 3; }
static inline int mg5090_global_idx(int l) { return l >> 2; }
static inline int mg5090_swa_idx(int l) { return l - (l >> 2); }
__host__ __device__ static inline int align_up_i(int x, int a) { return ((x + a - 1) / a) * a; }

static int detect_eff_cpus() {
    int hw = (int)std::thread::hardware_concurrency();
    if (hw < 1) hw = 1;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        int aff = CPU_COUNT(&set);
        if (aff >= 1 && aff < hw) hw = aff;
    }
    std::ifstream cg2("/sys/fs/cgroup/cpu.max");
    if (cg2.good()) {
        std::string qs, ps;
        if (cg2 >> qs >> ps && qs != "max") {
            long long q = atoll(qs.c_str());
            long long p = atoll(ps.c_str());
            if (q > 0 && p > 0) {
                int c = (int)((q + p - 1) / p);
                if (c < 1) c = 1;
                if (c < hw) hw = c;
            }
        }
    } else {
        std::ifstream fq("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
        std::ifstream fp("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
        long long q = -1, p = 0;
        if ((fq >> q) && (fp >> p) && q > 0 && p > 0) {
            int c = (int)((q + p - 1) / p);
            if (c < 1) c = 1;
            if (c < hw) hw = c;
        }
    }
#endif
    return hw;
}

static size_t detect_eff_ram_bytes() {
    size_t phys = 8ULL << 30;
#if defined(__linux__)
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) phys = (size_t)pages * (size_t)psize;
    const char* paths[2] = {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"};
    for (const char* path : paths) {
        std::ifstream f(path);
        std::string s;
        if (std::getline(f, s) && !s.empty() && s != "max") {
            unsigned long long lim = strtoull(s.c_str(), nullptr, 10);
            if (lim > 0 && lim < (1ULL << 50) && (size_t)lim < phys) phys = (size_t)lim;
        }
    }
#endif
    return phys;
}

static int get_gpu_numa_node() {
#if defined(__linux__)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        char bus[64] = {};
        snprintf(bus, sizeof(bus), "/sys/bus/pci/devices/%04x:%02x:%02x.0/numa_node",
                 prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        std::ifstream f(bus);
        int numa = -1;
        if (f >> numa && numa >= 0) return numa;
    }
#endif
    return -1;
}

static void pin_current_thread_to_numa(int numa) {
#if defined(__linux__)
    if (numa < 0) return;
    char cpupath[96];
    snprintf(cpupath, sizeof(cpupath), "/sys/devices/system/node/node%d/cpulist", numa);
    std::ifstream cf(cpupath);
    std::string line;
    if (!std::getline(cf, line)) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    size_t p = 0;
    while (p < line.size()) {
        size_t comma = line.find(',', p);
        std::string tok = line.substr(p, comma == std::string::npos ? std::string::npos : comma - p);
        size_t dash = tok.find('-');
        if (dash != std::string::npos) {
            int a = atoi(tok.substr(0, dash).c_str());
            int b = atoi(tok.substr(dash + 1).c_str());
            for (int c = a; c <= b && c < CPU_SETSIZE; ++c) CPU_SET(c, &set);
        } else if (!tok.empty()) {
            int c = atoi(tok.c_str());
            if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
        }
        if (comma == std::string::npos) break;
        p = comma + 1;
    }
    if (CPU_COUNT(&set) > 0) sched_setaffinity(0, sizeof(set), &set);
#else
    (void)numa;
#endif
}

template <typename KernelFn, typename... Args>
static inline void launch_pdl(cudaStream_t s, dim3 grid, dim3 block, size_t smem, KernelFn fn, Args... args) {
    if (g_use_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = s;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, fn, args...);
    } else {
        fn<<<grid, block, smem, s>>>(args...);
    }
}

__device__ __forceinline__ uint64_t l2_policy_evict_first() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ void pdl_wait_prior() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float2 unpack_fp8x2_f2(uint16_t pk) {
    __half2 h = __nv_cvt_fp8x2_to_halfraw2(pk, __NV_E4M3);
    return __half22float2(h);
}

__device__ __forceinline__ uint4 ld_nvfp4_v4_cs_p(const uint4* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
}

__device__ __forceinline__ uint4 ld_nvfp4_v4_l2_256b(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_nvfp4_v4_cs(const uint4* ptr) {
    return ld_nvfp4_v4_cs_p(ptr, l2_policy_evict_first());
}

__device__ __forceinline__ float fp8_e4m3_to_f32_dev(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return float(v);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_dev(float f) {
    return __nv_fp8_e4m3(fminf(fmaxf(f, -448.0f), 448.0f)).__x;
}

__device__ __forceinline__ float dot_nvfp4_u32_h2_pair(uint32_t pk0, uint32_t pk1, const __half2* xm) {
    __half2 s = __hmul2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(pk0), __NV_E2M1), xm[0]);
    s = __hfma2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(pk0 >> 8), __NV_E2M1), xm[1], s);
    s = __hfma2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(pk0 >> 16), __NV_E2M1), xm[2], s);
    s = __hfma2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(pk0 >> 24), __NV_E2M1), xm[3], s);
    s = __hfma2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(pk1), __NV_E2M1), xm[4], s);
    s = __hfma2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(pk1 >> 8), __NV_E2M1), xm[5], s);
    s = __hfma2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(pk1 >> 16), __NV_E2M1), xm[6], s);
    s = __hfma2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(pk1 >> 24), __NV_E2M1), xm[7], s);
    float2 f = __half22float2(s);
    return f.x + f.y;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float splitmix01(uint64_t seed, uint64_t salt) {
    uint64_t z = seed + salt * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    return (float)((z >> 40) * (1.0 / 16777216.0));
}

__device__ __forceinline__ uint8_t pack_e2m1x2_rn(float a, float b) {
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest));
}

__device__ __forceinline__ size_t swz_128x4_index(int r, int k_g, int kp_div4) {
    int r_tile = r >> 7;
    int r_in = r & 127;
    int r_div32 = r_in >> 5;
    int r_mod32 = r_in & 31;
    int k_tile = k_g >> 2;
    int k_mod4 = k_g & 3;
    return ((((((size_t)r_tile * (size_t)kp_div4) + (size_t)k_tile) << 5) + (size_t)r_mod32) << 4) + ((size_t)r_div32 << 2) + (size_t)k_mod4;
}

struct C1GraphArgs {
    uint32_t in_tok;
    int32_t pos;
    int32_t slot;
    float temp;
    float top_p;
    int32_t top_k;
    float min_p;
    uint64_t seed;
};

struct Nvfp4Ref {
    const uint8_t* w = nullptr;
    const uint8_t* s = nullptr;
    const uint8_t* s_swz = nullptr;
    float scale2 = 1.0f;
    float input_scale = 0.0f;
};

struct TargetLayerW {
    Nvfp4Ref qkvg, o, ffn_gu, ffn_down;
    const __nv_bfloat16* norm_in = nullptr;
    const __nv_bfloat16* norm_post_attn = nullptr;
    const __nv_bfloat16* norm_pre_ffn = nullptr;
    const __nv_bfloat16* norm_post_ffn = nullptr;
};

struct DfLayerW {
    Nvfp4Ref qkv, o, ffn_gu, ffn_down;
    const __nv_bfloat16* norm_in = nullptr;
    const __nv_bfloat16* norm_post_attn = nullptr;
    const __nv_bfloat16* q_norm = nullptr;
    const __nv_bfloat16* k_norm = nullptr;
    const __nv_bfloat16* attn_conv_base = nullptr;
    const __nv_bfloat16* attn_conv_proj = nullptr;
    const __nv_bfloat16* mlp_conv_base = nullptr;
    const __nv_bfloat16* mlp_conv_proj = nullptr;
};

__device__ __forceinline__ uint32_t pack_h2_f32(float a, float b) {
    __half2 h = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint16_t pack_fp8x2_e4m3_rn(float a, float b) {
    uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(a), "f"(b));
    return res;
}

__device__ __forceinline__ void mma_m16n8k32_f32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

#include "mxf4_m16_sm120a.cuh"
#include "dflash2_sm120a.cuh"

__global__ void mg5090_bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + i));
        *reinterpret_cast<__half2*>(dst + i) = __float22half2_rn(f);
    } else if (i < n) {
        dst[i] = __float2half_rn(__bfloat162float(src[i]));
    }
}

__global__ void mg5090_swizzle_scales_128x4_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int kg) {
    const int np = align_up_i(N, 128);
    const int kp = align_up_i(kg, 4);
    const int kp_div4 = kp >> 2;
    const size_t total = (size_t)np * kp;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        int r = (int)(idx / kp);
        int c = (int)(idx % kp);
        uint8_t val = (r < N && c < kg) ? src[(size_t)r * kg + c] : 0u;
        dst[swz_128x4_index(r, c, kp_div4)] = val;
    }
}

__global__ void mg5090_bf16_to_f32_logits_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int n_tok,
    int apply_softcap) {
    const size_t total = (size_t)n_tok * kVocab;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        float v = __bfloat162float(src[i]);
        if (apply_softcap) v = kSoftcap * tanhf((v * kOutMult) / kSoftcap);
        dst[i] = v;
    }
}

__global__ void mg5090_copy_draft_to_ids_kernel(
    const uint32_t* __restrict__ in_toks,
    const uint32_t* __restrict__ draft,
    uint32_t* __restrict__ out_ids,
    int draft_k) {
    pdl_wait_prior();
    int i = threadIdx.x;
    if (i == 0) out_ids[0] = in_toks[0];
    else if (i <= draft_k) out_ids[i] = draft[i - 1];
    pdl_launch_dependents();
}

__global__ void mg5090_quant_bf16_to_nvfp4_swz_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ x_fp4,
    uint8_t* __restrict__ x_swz,
    float input_scale,
    int M,
    int M_pad,
    int K) {
    pdl_wait_prior();
    (void)M_pad;
    const int kg = K >> 4;
    const int kp_div4 = align_up_i(kg, 4) >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * kg;
    if (idx < total) {
        const int m = idx / kg;
        const int g = idx % kg;
        const uint4* src4 = reinterpret_cast<const uint4*>(x + (size_t)m * K + (size_t)g * 16);
        uint4 p0 = src4[0];
        uint4 p1 = src4[1];
        const __nv_bfloat162* s0 = reinterpret_cast<const __nv_bfloat162*>(&p0);
        const __nv_bfloat162* s1 = reinterpret_cast<const __nv_bfloat162*>(&p1);
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa = __bfloat1622float2(s0[i]);
            float2 fb = __bfloat1622float2(s1[i]);
            vals[i * 2] = fa.x;
            vals[i * 2 + 1] = fa.y;
            vals[8 + i * 2] = fb.x;
            vals[8 + i * 2 + 1] = fb.y;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y))));
        }
        float sf = (amax > 0.0f) ? fminf(fmaxf(amax / (6.0f * input_scale), 1.0f / 512.0f), 448.0f) : 0.0f;
        uint8_t sb = __nv_fp8_e4m3(sf).__x;
        float s_rt = fp8_e4m3_to_f32_dev(sb) * input_scale;
        float inv_q = (s_rt > 1e-12f) ? (1.0f / s_rt) : 0.0f;
        uint8_t bytes[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) bytes[i] = pack_e2m1x2_rn(vals[i * 2] * inv_q, vals[i * 2 + 1] * inv_q);
        uint2 out_u2;
        memcpy(&out_u2, bytes, 8);
        *reinterpret_cast<uint2*>(x_fp4 + (size_t)m * (K >> 1) + (size_t)g * 8) = out_u2;
        x_swz[swz_128x4_index(m, g, kp_div4)] = sb;
    }
    pdl_launch_dependents();
}

__global__ void mg5090_swiglu_quant_nvfp4_swz_kernel(
    const __nv_bfloat16* __restrict__ gu_out,
    uint8_t* __restrict__ x_fp4,
    uint8_t* __restrict__ x_swz,
    uint8_t* __restrict__ x_pt,
    uint8_t* __restrict__ x_s_flat,
    float input_scale,
    int M,
    int M_pad) {
    pdl_wait_prior();
    (void)M_pad;
    const int kg = kFfn >> 4;
    const int kp_div4 = align_up_i(kg, 4) >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * kg;
    if (idx < total) {
        const int m = idx / kg;
        const int g = idx % kg;
        const uint4* g4 = reinterpret_cast<const uint4*>(gu_out + (size_t)m * (2 * kFfn) + (size_t)g * 16);
        const uint4* u4 = reinterpret_cast<const uint4*>(gu_out + (size_t)m * (2 * kFfn) + kFfn + (size_t)g * 16);
        uint4 gp0 = g4[0], gp1 = g4[1];
        uint4 up0 = u4[0], up1 = u4[1];
        const __nv_bfloat162* gs0 = reinterpret_cast<const __nv_bfloat162*>(&gp0);
        const __nv_bfloat162* gs1 = reinterpret_cast<const __nv_bfloat162*>(&gp1);
        const __nv_bfloat162* us0 = reinterpret_cast<const __nv_bfloat162*>(&up0);
        const __nv_bfloat162* us1 = reinterpret_cast<const __nv_bfloat162*>(&up1);
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 ga = __bfloat1622float2(gs0[i]), ua = __bfloat1622float2(us0[i]);
            float2 gb = __bfloat1622float2(gs1[i]), ub = __bfloat1622float2(us1[i]);
            float v0 = silu_f32(ga.x) * ua.x;
            float v1 = silu_f32(ga.y) * ua.y;
            float v2 = silu_f32(gb.x) * ub.x;
            float v3 = silu_f32(gb.y) * ub.y;
            vals[i * 2] = v0; vals[i * 2 + 1] = v1;
            vals[8 + i * 2] = v2; vals[8 + i * 2 + 1] = v3;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
        float sf = (amax > 0.0f) ? fminf(fmaxf(amax / (6.0f * input_scale), 1.0f / 512.0f), 448.0f) : 0.0f;
        uint8_t sb = __nv_fp8_e4m3(sf).__x;
        float s_rt = fp8_e4m3_to_f32_dev(sb) * input_scale;
        float inv_q = (s_rt > 1e-12f) ? (1.0f / s_rt) : 0.0f;
        uint8_t bytes[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) bytes[i] = pack_e2m1x2_rn(vals[i * 2] * inv_q, vals[i * 2 + 1] * inv_q);
        uint2 out_u2;
        memcpy(&out_u2, bytes, 8);
        if (x_pt && x_s_flat) {
            mg5090_store_mxf4_pt_u2(x_pt, x_s_flat, m, kFfn, g, out_u2, sb);
        } else {
            *reinterpret_cast<uint2*>(x_fp4 + (size_t)m * (kFfn >> 1) + (size_t)g * 8) = out_u2;
            x_swz[swz_128x4_index(m, g, kp_div4)] = sb;
        }
    }
    pdl_launch_dependents();
}

__global__ void mg5090_embed_nvfp4_args_kernel(
    const uint8_t* __restrict__ emb_w,
    const uint8_t* __restrict__ emb_s,
    float emb_scale2,
    const C1GraphArgs* __restrict__ args,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ norm_out,
    __half* __restrict__ norm_h16) {
    const uint32_t tid = args->in_tok;
    const uint8_t* rw = emb_w + (size_t)tid * (kDim / 2);
    const uint8_t* rs = emb_s + (size_t)tid * (kDim / 16);
    __shared__ float s_buf[kDim];
    __shared__ float sw[8];
    float ss = 0.0f;
    for (int g = threadIdx.x; g < kDim / 16; g += blockDim.x) {
        const float sc = fp8_e4m3_to_f32_dev(rs[g]) * emb_scale2;
        const uint2 pk = *reinterpret_cast<const uint2*>(rw + g * 8);
        const uint32_t words[2] = {pk.x, pk.y};
        #pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            uint32_t u = words[wi];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                __half2 h = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>((u >> (p * 8)) & 255u), __NV_E2M1);
                float2 f = __half22float2(h);
                float v0 = f.x * sc, v1 = f.y * sc;
                s_buf[g * 16 + wi * 8 + p * 2] = v0;
                s_buf[g * 16 + wi * 8 + p * 2 + 1] = v1;
                ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            }
        }
    }
    ss = warp_sum_f32(ss);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[w];
        sw[0] = rsqrtf(tot / (float)kDim + kRmsEps);
    }
    __syncthreads();
    const float emb_inv = sw[0];
    float ss2 = 0.0f;
    for (int i = threadIdx.x; i < kDim; i += blockDim.x) {
        float val = s_buf[i] * emb_inv;
        s_buf[i] = val;
        out[i] = __float2bfloat16_rn(val);
        ss2 = fmaf(val, val, ss2);
    }
    ss2 = warp_sum_f32(ss2);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss2;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[w];
        sw[0] = rsqrtf(tot / (float)kDim + kRmsEps);
    }
    __syncthreads();
    const float pre_inv = sw[0];
    for (int i = threadIdx.x; i < kDim; i += blockDim.x) {
        float yv = s_buf[i] * pre_inv * (1.0f + __bfloat162float(norm_w[i]));
        norm_out[i] = __float2bfloat16_rn(yv);
        if (norm_h16) norm_h16[i] = __float2half_rn(yv);
    }
}

__global__ void mg5090_embed_nvfp4_batch_kernel(
    const uint8_t* __restrict__ emb_w,
    const uint8_t* __restrict__ emb_s,
    float emb_scale2,
    const uint32_t* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ out,
    int n_tok,
    int apply_norm) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const uint32_t tid = tok_ids[t];
    const uint8_t* rw = emb_w + (size_t)tid * (kDim / 2);
    const uint8_t* rs = emb_s + (size_t)tid * (kDim / 16);
    __nv_bfloat16* dst = out + (size_t)t * kDim;
    __shared__ float s_buf[kDim];
    __shared__ float sw[8];
    float ss = 0.0f;
    for (int g = threadIdx.x; g < kDim / 16; g += blockDim.x) {
        const float sc = fp8_e4m3_to_f32_dev(rs[g]) * emb_scale2;
        const uint2 pk = *reinterpret_cast<const uint2*>(rw + g * 8);
        const uint32_t words[2] = {pk.x, pk.y};
        #pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            uint32_t u = words[wi];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                __half2 h = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>((u >> (p * 8)) & 255u), __NV_E2M1);
                float2 f = __half22float2(h);
                float v0 = f.x * sc, v1 = f.y * sc;
                s_buf[g * 16 + wi * 8 + p * 2] = v0;
                s_buf[g * 16 + wi * 8 + p * 2 + 1] = v1;
                ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            }
        }
    }
    if (!apply_norm) {
        __syncthreads();
        for (int i = threadIdx.x; i < kDim; i += blockDim.x) dst[i] = __float2bfloat16_rn(s_buf[i]);
        pdl_launch_dependents();
        return;
    }
    ss = warp_sum_f32(ss);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[w];
        sw[0] = rsqrtf(tot / (float)kDim + kRmsEps);
    }
    __syncthreads();
    const float inv = sw[0];
    for (int i = threadIdx.x; i < kDim; i += blockDim.x) dst[i] = __float2bfloat16_rn(s_buf[i] * inv);
    pdl_launch_dependents();
}

__global__ void mg5090_rmsnorm_quant_fp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_swz,
    uint8_t* __restrict__ act_pt,
    uint8_t* __restrict__ act_s_flat,
    float act_s2,
    int n_tok,
    int q_row_off,
    float eps,
    int centered) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    constexpr int kg = kDim >> 4;
    const int kp_div4 = align_up_i(kg, 4) >> 2;
    const int g = threadIdx.x;
    const bool active = (g < kg);
    __shared__ float sw[16];
    uint4 xp0 = make_uint4(0, 0, 0, 0), xp1 = make_uint4(0, 0, 0, 0);
    float ss = 0.0f;
    if (active) {
        const uint4* xu4 = reinterpret_cast<const uint4*>(x + (size_t)t * kDim);
        xp0 = xu4[g * 2];
        xp1 = xu4[g * 2 + 1];
        const __nv_bfloat162* s0 = reinterpret_cast<const __nv_bfloat162*>(&xp0);
        const __nv_bfloat162* s1 = reinterpret_cast<const __nv_bfloat162*>(&xp1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a = __bfloat1622float2(s0[i]);
            float2 b = __bfloat1622float2(s1[i]);
            ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, ss))));
        }
    }
    ss = warp_sum_f32(ss);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += sw[i];
        sw[0] = rsqrtf(tot / (float)kDim + eps);
    }
    __syncthreads();
    if (active) {
        const float inv = sw[0];
        const float bias = centered ? 1.0f : 0.0f;
        const int q_m = t - q_row_off;
        const uint4* wu4 = reinterpret_cast<const uint4*>(w);
        const uint4 wp0 = __ldg(wu4 + g * 2);
        const uint4 wp1 = __ldg(wu4 + g * 2 + 1);
        const __nv_bfloat162* s0 = reinterpret_cast<const __nv_bfloat162*>(&xp0);
        const __nv_bfloat162* s1 = reinterpret_cast<const __nv_bfloat162*>(&xp1);
        const __nv_bfloat162* w0 = reinterpret_cast<const __nv_bfloat162*>(&wp0);
        const __nv_bfloat162* w1 = reinterpret_cast<const __nv_bfloat162*>(&wp1);
        uint4 out0, out1;
        __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&out0);
        __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&out1);
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v0 = __bfloat1622float2(s0[i]), wt0 = __bfloat1622float2(w0[i]);
            float2 v1 = __bfloat1622float2(s1[i]), wt1 = __bfloat1622float2(w1[i]);
            float r0 = v0.x * inv * (bias + wt0.x);
            float r1 = v0.y * inv * (bias + wt0.y);
            float r2 = v1.x * inv * (bias + wt1.x);
            float r3 = v1.y * inv * (bias + wt1.y);
            vals[i * 2] = r0; vals[i * 2 + 1] = r1;
            vals[8 + i * 2] = r2; vals[8 + i * 2 + 1] = r3;
            o0[i] = __floats2bfloat162_rn(r0, r1);
            o1[i] = __floats2bfloat162_rn(r2, r3);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
        }
        if (out_bf16) {
            uint4* yu4 = reinterpret_cast<uint4*>(out_bf16 + (size_t)t * kDim);
            yu4[g * 2] = out0;
            yu4[g * 2 + 1] = out1;
        }
        if ((act_fp4 || act_pt) && q_m >= 0) {
            float sf = (amax > 0.0f) ? fminf(fmaxf(amax / (6.0f * act_s2), 1.0f / 512.0f), 448.0f) : 0.0f;
            uint8_t sb = __nv_fp8_e4m3(sf).__x;
            float s_rt = fp8_e4m3_to_f32_dev(sb) * act_s2;
            float inv_q = (s_rt > 1e-12f) ? (1.0f / s_rt) : 0.0f;
            uint8_t bytes[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) bytes[i] = pack_e2m1x2_rn(vals[i * 2] * inv_q, vals[i * 2 + 1] * inv_q);
            uint2 out_u2;
            memcpy(&out_u2, bytes, 8);
            if (act_pt && act_s_flat) {
                mg5090_store_mxf4_pt_u2(act_pt, act_s_flat, q_m, kDim, g, out_u2, sb);
            } else {
                *reinterpret_cast<uint2*>(act_fp4 + (size_t)q_m * (kDim >> 1) + (size_t)g * 8) = out_u2;
                act_swz[swz_128x4_index(q_m, g, kp_div4)] = sb;
            }
        }
    }
    pdl_launch_dependents();
}

__global__ void mg5090_post_norm_res_pre_norm_quant_fp4_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ branch_out,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ next_pre_w,
    __nv_bfloat16* __restrict__ next_norm_out,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_swz,
    uint8_t* __restrict__ act_pt,
    uint8_t* __restrict__ act_s_flat,
    __nv_bfloat16* __restrict__ taps_base,
    int tap_idx,
    float act_s2,
    int n_tok,
    float post_eps,
    float pre_eps,
    int pre_centered) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    constexpr int kg = kDim >> 4;
    const int kp_div4 = align_up_i(kg, 4) >> 2;
    const int g = threadIdx.x;
    const bool active = (g < kg);
    __shared__ float sw[16];
    uint4 bp0 = make_uint4(0, 0, 0, 0), bp1 = make_uint4(0, 0, 0, 0);
    float ss = 0.0f;
    if (active) {
        const uint4* br_u4 = reinterpret_cast<const uint4*>(branch_out + (size_t)t * kDim);
        bp0 = br_u4[g * 2];
        bp1 = br_u4[g * 2 + 1];
        const __nv_bfloat162* bs0 = reinterpret_cast<const __nv_bfloat162*>(&bp0);
        const __nv_bfloat162* bs1 = reinterpret_cast<const __nv_bfloat162*>(&bp1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a = __bfloat1622float2(bs0[i]);
            float2 b = __bfloat1622float2(bs1[i]);
            ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, ss))));
        }
    }
    ss = warp_sum_f32(ss);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += sw[i];
        sw[0] = rsqrtf(tot / (float)kDim + post_eps);
    }
    __syncthreads();
    const float post_inv = sw[0];

    uint4 rn0 = make_uint4(0, 0, 0, 0), rn1 = make_uint4(0, 0, 0, 0);
    float ss2 = 0.0f;
    if (active) {
        uint4* res_u4 = reinterpret_cast<uint4*>(residual + (size_t)t * kDim);
        const uint4* pw_u4 = reinterpret_cast<const uint4*>(post_w);
        uint4 rp0 = res_u4[g * 2], rp1 = res_u4[g * 2 + 1];
        uint4 pp0 = __ldg(pw_u4 + g * 2), pp1 = __ldg(pw_u4 + g * 2 + 1);
        const __nv_bfloat162* rs0 = reinterpret_cast<const __nv_bfloat162*>(&rp0);
        const __nv_bfloat162* rs1 = reinterpret_cast<const __nv_bfloat162*>(&rp1);
        const __nv_bfloat162* bs0 = reinterpret_cast<const __nv_bfloat162*>(&bp0);
        const __nv_bfloat162* bs1 = reinterpret_cast<const __nv_bfloat162*>(&bp1);
        const __nv_bfloat162* ps0 = reinterpret_cast<const __nv_bfloat162*>(&pp0);
        const __nv_bfloat162* ps1 = reinterpret_cast<const __nv_bfloat162*>(&pp1);
        __nv_bfloat162* ns0 = reinterpret_cast<__nv_bfloat162*>(&rn0);
        __nv_bfloat162* ns1 = reinterpret_cast<__nv_bfloat162*>(&rn1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 r0 = __bfloat1622float2(rs0[i]), b0 = __bfloat1622float2(bs0[i]), p0 = __bfloat1622float2(ps0[i]);
            float2 r1 = __bfloat1622float2(rs1[i]), b1 = __bfloat1622float2(bs1[i]), p1 = __bfloat1622float2(ps1[i]);
            float x0 = r0.x + b0.x * post_inv * (1.0f + p0.x);
            float x1 = r0.y + b0.y * post_inv * (1.0f + p0.y);
            float x2 = r1.x + b1.x * post_inv * (1.0f + p1.x);
            float x3 = r1.y + b1.y * post_inv * (1.0f + p1.y);
            ns0[i] = __floats2bfloat162_rn(x0, x1);
            ns1[i] = __floats2bfloat162_rn(x2, x3);
            ss2 = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, ss2))));
        }
        res_u4[g * 2] = rn0;
        res_u4[g * 2 + 1] = rn1;
        if (taps_base && tap_idx >= 0) {
            uint4* tap_u4 = reinterpret_cast<uint4*>(taps_base + ((size_t)t * 5 + (size_t)tap_idx) * kDim);
            tap_u4[g * 2] = rn0;
            tap_u4[g * 2 + 1] = rn1;
        }
    }
    if (!next_pre_w) { pdl_launch_dependents(); return; }

    ss2 = warp_sum_f32(ss2);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss2;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += sw[i];
        sw[0] = rsqrtf(tot / (float)kDim + pre_eps);
    }
    __syncthreads();
    if (active) {
        const float pre_inv = sw[0];
        const float bias = pre_centered ? 1.0f : 0.0f;
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(next_pre_w);
        const uint4 wp0 = __ldg(nw_u4 + g * 2), wp1 = __ldg(nw_u4 + g * 2 + 1);
        const __nv_bfloat162* rs0 = reinterpret_cast<const __nv_bfloat162*>(&rn0);
        const __nv_bfloat162* rs1 = reinterpret_cast<const __nv_bfloat162*>(&rn1);
        const __nv_bfloat162* ws0 = reinterpret_cast<const __nv_bfloat162*>(&wp0);
        const __nv_bfloat162* ws1 = reinterpret_cast<const __nv_bfloat162*>(&wp1);
        uint4 out0, out1;
        __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&out0);
        __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&out1);
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 r0 = __bfloat1622float2(rs0[i]), w0 = __bfloat1622float2(ws0[i]);
            float2 r1 = __bfloat1622float2(rs1[i]), w1 = __bfloat1622float2(ws1[i]);
            float y0 = r0.x * pre_inv * (bias + w0.x);
            float y1 = r0.y * pre_inv * (bias + w0.y);
            float y2 = r1.x * pre_inv * (bias + w1.x);
            float y3 = r1.y * pre_inv * (bias + w1.y);
            vals[i * 2] = y0; vals[i * 2 + 1] = y1;
            vals[8 + i * 2] = y2; vals[8 + i * 2 + 1] = y3;
            o0[i] = __floats2bfloat162_rn(y0, y1);
            o1[i] = __floats2bfloat162_rn(y2, y3);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        }
        if (next_norm_out) {
            uint4* out_u4 = reinterpret_cast<uint4*>(next_norm_out + (size_t)t * kDim);
            out_u4[g * 2] = out0;
            out_u4[g * 2 + 1] = out1;
        }
        if (act_fp4 || act_pt) {
            float sf = (amax > 0.0f) ? fminf(fmaxf(amax / (6.0f * act_s2), 1.0f / 512.0f), 448.0f) : 0.0f;
            uint8_t sb = __nv_fp8_e4m3(sf).__x;
            float s_rt = fp8_e4m3_to_f32_dev(sb) * act_s2;
            float inv_q = (s_rt > 1e-12f) ? (1.0f / s_rt) : 0.0f;
            uint8_t bytes[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) bytes[i] = pack_e2m1x2_rn(vals[i * 2] * inv_q, vals[i * 2 + 1] * inv_q);
            uint2 out_u2;
            memcpy(&out_u2, bytes, 8);
            if (act_pt && act_s_flat) {
                mg5090_store_mxf4_pt_u2(act_pt, act_s_flat, t, kDim, g, out_u2, sb);
            } else {
                *reinterpret_cast<uint2*>(act_fp4 + (size_t)t * (kDim >> 1) + (size_t)g * 8) = out_u2;
                act_swz[swz_128x4_index(t, g, kp_div4)] = sb;
            }
        }
    }
    pdl_launch_dependents();
}

__global__ void mg5090_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    __half* __restrict__ out_h16,
    int n_tok,
    int dim,
    float eps,
    int centered) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const __nv_bfloat162* xr = reinterpret_cast<const __nv_bfloat162*>(x + (size_t)t * dim);
    const __nv_bfloat162* wr = reinterpret_cast<const __nv_bfloat162*>(w);
    __nv_bfloat162* yr = reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * dim);
    __half2* yh = out_h16 ? reinterpret_cast<__half2*>(out_h16 + (size_t)t * dim) : nullptr;
    const int d2 = dim >> 1;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d2; i += blockDim.x) {
        float2 v = __bfloat1622float2(xr[i]);
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    ss = warp_sum_f32(ss);
    __shared__ float sw[8];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sw[i];
        sw[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    const float bias = centered ? 1.0f : 0.0f;
    for (int i = threadIdx.x; i < d2; i += blockDim.x) {
        float2 v = __bfloat1622float2(xr[i]);
        float2 wt = __bfloat1622float2(wr[i]);
        float2 r = make_float2(v.x * inv * (bias + wt.x), v.y * inv * (bias + wt.y));
        yr[i] = __floats2bfloat162_rn(r.x, r.y);
        if (yh) yh[i] = __float22half2_rn(r);
    }
}

__global__ void mg5090_post_norm_res_add_pre_norm_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ branch_out,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ next_pre_w,
    __nv_bfloat16* __restrict__ next_norm_out,
    __half* __restrict__ next_norm_h16,
    int n_tok,
    float post_eps,
    float pre_eps) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    __nv_bfloat162* res2 = reinterpret_cast<__nv_bfloat162*>(residual + (size_t)t * kDim);
    const __nv_bfloat162* br2 = reinterpret_cast<const __nv_bfloat162*>(branch_out + (size_t)t * kDim);
    const __nv_bfloat162* pw2 = reinterpret_cast<const __nv_bfloat162*>(post_w);
    const int d2 = kDim >> 1;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < d2; i += blockDim.x) {
        float2 b = __bfloat1622float2(br2[i]);
        ss = fmaf(b.x, b.x, fmaf(b.y, b.y, ss));
    }
    ss = warp_sum_f32(ss);
    __shared__ float sw[8];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sw[i];
        sw[0] = rsqrtf(tot / (float)kDim + post_eps);
    }
    __syncthreads();
    const float post_inv = sw[0];

    float ss2 = 0.0f;
    for (int i = threadIdx.x; i < d2; i += blockDim.x) {
        float2 r = __bfloat1622float2(res2[i]);
        float2 b = __bfloat1622float2(br2[i]);
        float2 p = __bfloat1622float2(pw2[i]);
        float nx = r.x + b.x * post_inv * (1.0f + p.x);
        float ny = r.y + b.y * post_inv * (1.0f + p.y);
        res2[i] = __floats2bfloat162_rn(nx, ny);
        ss2 = fmaf(nx, nx, fmaf(ny, ny, ss2));
    }
    if (!next_pre_w || !next_norm_out) return;

    ss2 = warp_sum_f32(ss2);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss2;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += sw[i];
        sw[0] = rsqrtf(tot / (float)kDim + pre_eps);
    }
    __syncthreads();
    const float pre_inv = sw[0];
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(next_pre_w);
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(next_norm_out + (size_t)t * kDim);
    __half2* oh2 = next_norm_h16 ? reinterpret_cast<__half2*>(next_norm_h16 + (size_t)t * kDim) : nullptr;
    for (int i = threadIdx.x; i < d2; i += blockDim.x) {
        float2 r = __bfloat1622float2(res2[i]);
        float2 w = __bfloat1622float2(nw2[i]);
        float2 y = make_float2(r.x * pre_inv * (1.0f + w.x), r.y * pre_inv * (1.0f + w.y));
        out2[i] = __floats2bfloat162_rn(y.x, y.y);
        if (oh2) oh2[i] = __float22half2_rn(y);
    }
}

template <int RPW, int K_DIM>
__global__ __launch_bounds__(128, (RPW >= 4) ? 4 : 6) void mg5090_w4a16_c1_kernel(
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_sc,
    float scale2,
    const __half* __restrict__ x_h16,
    __nv_bfloat16* __restrict__ y,
    int N) {
    pdl_wait_prior();
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * RPW;
    if (row0 >= N) { pdl_launch_dependents(); return; }

    constexpr int k_u4 = K_DIM >> 5;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_h16);
    const uint64_t pol = l2_policy_evict_first();

    const uint4* wr[RPW];
    const uint16_t* sr[RPW];
    float acc[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        int row = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = reinterpret_cast<const uint4*>(w_pk + (size_t)row * (K_DIM >> 1));
        sr[r] = reinterpret_cast<const uint16_t*>(w_sc + (size_t)row * (K_DIM >> 4));
        acc[r] = 0.0f;
    }

    int u = lane;
    if (u < k_u4) {
        uint4 wc[RPW];
        uint16_t sc[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            wc[r] = ld_nvfp4_v4_cs_p(wr[r] + u, pol);
            sc[r] = __ldg(sr[r] + u);
        }
        for (; u + 32 < k_u4; u += 32) {
            uint4 wn[RPW];
            uint16_t sn[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                wn[r] = ld_nvfp4_v4_cs_p(wr[r] + u + 32, pol);
                sn[r] = __ldg(sr[r] + u + 32);
            }
            const uint4 xa = __ldg(x4 + u * 2);
            const uint4 xb = __ldg(x4 + u * 2 + 1);
            const __half2* xm0 = reinterpret_cast<const __half2*>(&xa);
            const __half2* xm1 = reinterpret_cast<const __half2*>(&xb);
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const float a0 = fp8_e4m3_to_f32_dev(static_cast<uint8_t>(sc[r])) * scale2;
                const float a1 = fp8_e4m3_to_f32_dev(static_cast<uint8_t>(sc[r] >> 8)) * scale2;
                acc[r] = fmaf(dot_nvfp4_u32_h2_pair(wc[r].x, wc[r].y, xm0), a0, acc[r]);
                acc[r] = fmaf(dot_nvfp4_u32_h2_pair(wc[r].z, wc[r].w, xm1), a1, acc[r]);
                wc[r] = wn[r];
                sc[r] = sn[r];
            }
        }
        const uint4 xa = __ldg(x4 + u * 2);
        const uint4 xb = __ldg(x4 + u * 2 + 1);
        const __half2* xm0 = reinterpret_cast<const __half2*>(&xa);
        const __half2* xm1 = reinterpret_cast<const __half2*>(&xb);
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const float a0 = fp8_e4m3_to_f32_dev(static_cast<uint8_t>(sc[r])) * scale2;
            const float a1 = fp8_e4m3_to_f32_dev(static_cast<uint8_t>(sc[r] >> 8)) * scale2;
            acc[r] = fmaf(dot_nvfp4_u32_h2_pair(wc[r].x, wc[r].y, xm0), a0, acc[r]);
            acc[r] = fmaf(dot_nvfp4_u32_h2_pair(wc[r].z, wc[r].w, xm1), a1, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float sum = warp_sum_f32(acc[r]);
        if (lane == 0 && row0 + r < N) y[row0 + r] = __float2bfloat16_rn(sum);
    }
    pdl_launch_dependents();
}

template <int RPW>
__global__ __launch_bounds__(128, (RPW >= 2) ? 4 : 6) void mg5090_ffn_gu_swiglu_c1_kernel(
    const uint8_t* __restrict__ gu_w,
    const uint8_t* __restrict__ gu_sc,
    float scale2,
    const __half* __restrict__ x_h16,
    __nv_bfloat16* __restrict__ h_out,
    __half* __restrict__ h_out_h16) {
    pdl_wait_prior();
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * RPW;
    if (row0 >= kFfn) { pdl_launch_dependents(); return; }
    constexpr int k_u4 = kDim >> 5;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_h16);
    const uint64_t pol = l2_policy_evict_first();
    const uint4* gw[RPW];
    const uint4* uw[RPW];
    const uint16_t* gs2[RPW];
    const uint16_t* us2[RPW];
    float ag[RPW], au[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        int row = (row0 + r < kFfn) ? (row0 + r) : (kFfn - 1);
        gw[r] = reinterpret_cast<const uint4*>(gu_w + (size_t)row * (kDim >> 1));
        uw[r] = reinterpret_cast<const uint4*>(gu_w + (size_t)(row + kFfn) * (kDim >> 1));
        gs2[r] = reinterpret_cast<const uint16_t*>(gu_sc + (size_t)row * (kDim >> 4));
        us2[r] = reinterpret_cast<const uint16_t*>(gu_sc + (size_t)(row + kFfn) * (kDim >> 4));
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }

    int u = lane;
    if (u < k_u4) {
        uint4 wgc[RPW], wuc[RPW];
        uint16_t sgc[RPW], suc[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            wgc[r] = ld_nvfp4_v4_cs_p(gw[r] + u, pol);
            wuc[r] = ld_nvfp4_v4_cs_p(uw[r] + u, pol);
            sgc[r] = __ldg(gs2[r] + u);
            suc[r] = __ldg(us2[r] + u);
        }
        for (; u + 32 < k_u4; u += 32) {
            uint4 wgn[RPW], wun[RPW];
            uint16_t sgn[RPW], sun[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                wgn[r] = ld_nvfp4_v4_cs_p(gw[r] + u + 32, pol);
                wun[r] = ld_nvfp4_v4_cs_p(uw[r] + u + 32, pol);
                sgn[r] = __ldg(gs2[r] + u + 32);
                sun[r] = __ldg(us2[r] + u + 32);
            }
            const uint4 xa = __ldg(x4 + u * 2);
            const uint4 xb = __ldg(x4 + u * 2 + 1);
            const __half2* xm0 = reinterpret_cast<const __half2*>(&xa);
            const __half2* xm1 = reinterpret_cast<const __half2*>(&xb);
            #pragma unroll
            for (int r = 0; r < RPW; ++r) {
                ag[r] = fmaf(dot_nvfp4_u32_h2_pair(wgc[r].x, wgc[r].y, xm0), fp8_e4m3_to_f32_dev(sgc[r] & 255u) * scale2, ag[r]);
                ag[r] = fmaf(dot_nvfp4_u32_h2_pair(wgc[r].z, wgc[r].w, xm1), fp8_e4m3_to_f32_dev(sgc[r] >> 8) * scale2, ag[r]);
                au[r] = fmaf(dot_nvfp4_u32_h2_pair(wuc[r].x, wuc[r].y, xm0), fp8_e4m3_to_f32_dev(suc[r] & 255u) * scale2, au[r]);
                au[r] = fmaf(dot_nvfp4_u32_h2_pair(wuc[r].z, wuc[r].w, xm1), fp8_e4m3_to_f32_dev(suc[r] >> 8) * scale2, au[r]);
                wgc[r] = wgn[r];
                wuc[r] = wun[r];
                sgc[r] = sgn[r];
                suc[r] = sun[r];
            }
        }
        const uint4 xa = __ldg(x4 + u * 2);
        const uint4 xb = __ldg(x4 + u * 2 + 1);
        const __half2* xm0 = reinterpret_cast<const __half2*>(&xa);
        const __half2* xm1 = reinterpret_cast<const __half2*>(&xb);
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            ag[r] = fmaf(dot_nvfp4_u32_h2_pair(wgc[r].x, wgc[r].y, xm0), fp8_e4m3_to_f32_dev(sgc[r] & 255u) * scale2, ag[r]);
            ag[r] = fmaf(dot_nvfp4_u32_h2_pair(wgc[r].z, wgc[r].w, xm1), fp8_e4m3_to_f32_dev(sgc[r] >> 8) * scale2, ag[r]);
            au[r] = fmaf(dot_nvfp4_u32_h2_pair(wuc[r].x, wuc[r].y, xm0), fp8_e4m3_to_f32_dev(suc[r] & 255u) * scale2, au[r]);
            au[r] = fmaf(dot_nvfp4_u32_h2_pair(wuc[r].z, wuc[r].w, xm1), fp8_e4m3_to_f32_dev(suc[r] >> 8) * scale2, au[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float g = warp_sum_f32(ag[r]);
        float uv = warp_sum_f32(au[r]);
        if (lane == 0 && row0 + r < kFfn) {
            float res = silu_f32(g) * uv;
            if (h_out) h_out[row0 + r] = __float2bfloat16_rn(res);
            if (h_out_h16) h_out_h16[row0 + r] = __float2half_rn(res);
        }
    }
    pdl_launch_dependents();
}

template <int TILE_M, int MIN_BLK = 4>
__global__ __launch_bounds__(128, MIN_BLK) void mg5090_w4a16_batch_h2_kernel(
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_sc,
    float scale2,
    const __half* __restrict__ x_h16,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K) {
    pdl_wait_prior();
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * 4 + warp_id;
    const int m0 = blockIdx.y * TILE_M;
    if (m0 >= M) { pdl_launch_dependents(); return; }
    const int mc = min(TILE_M, M - m0);
    const int k_u4 = K >> 5;
    const bool valid_row = (row < N);
    const uint4* w_row = valid_row ? reinterpret_cast<const uint4*>(w_pk + (size_t)row * (K >> 1)) : nullptr;
    const uint16_t* s_row = valid_row ? reinterpret_cast<const uint16_t*>(w_sc + (size_t)row * (K >> 4)) : nullptr;
    __shared__ __align__(16) __half2 s_x[TILE_M][512];
    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    const uint64_t pol = l2_policy_evict_first();
    uint4 wv_cur = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s2_cur = 0u;
    if (valid_row && lane < k_u4) {
        wv_cur = ld_nvfp4_v4_cs_p(w_row + lane, pol);
        s2_cur = __ldg(s_row + lane);
    }
    for (int k_base = 0; k_base < K; k_base += 1024) {
        const int cols = min(1024, K - k_base);
        const int v_cols = cols >> 3;
        const int total_v = mc * v_cols;
        uint4* s_u4 = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int idx = tid; idx < total_v; idx += 128) {
            int m = idx / v_cols;
            int c = idx % v_cols;
            s_u4[m * 128 + c] = *reinterpret_cast<const uint4*>(x_h16 + (size_t)(m0 + m) * K + k_base + c * 8);
        }
        __syncthreads();
        const int u = (k_base >> 5) + lane;
        const int u_n = u + 32;
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint16_t s2_nxt = 0u;
        const bool has_nxt = (k_base + 1024 < K) && valid_row && (u_n < k_u4);
        if (has_nxt) {
            wv_nxt = ld_nvfp4_v4_cs_p(w_row + u_n, pol);
            s2_nxt = __ldg(s_row + u_n);
        }
        if (valid_row && u < k_u4) {
            const uint4 wv = wv_cur;
            const uint16_t s2 = s2_cur;
            const float sc0 = fp8_e4m3_to_f32_dev(static_cast<uint8_t>(s2)) * scale2;
            const float sc1 = fp8_e4m3_to_f32_dev(static_cast<uint8_t>(s2 >> 8)) * scale2;
            const __half2 h0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.x), __NV_E2M1);
            const __half2 h1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.x >> 8), __NV_E2M1);
            const __half2 h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.x >> 16), __NV_E2M1);
            const __half2 h3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.x >> 24), __NV_E2M1);
            const __half2 h4 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.y), __NV_E2M1);
            const __half2 h5 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.y >> 8), __NV_E2M1);
            const __half2 h6 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.y >> 16), __NV_E2M1);
            const __half2 h7 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.y >> 24), __NV_E2M1);
            const __half2 j0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.z), __NV_E2M1);
            const __half2 j1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.z >> 8), __NV_E2M1);
            const __half2 j2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.z >> 16), __NV_E2M1);
            const __half2 j3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.z >> 24), __NV_E2M1);
            const __half2 j4 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.w), __NV_E2M1);
            const __half2 j5 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.w >> 8), __NV_E2M1);
            const __half2 j6 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.w >> 16), __NV_E2M1);
            const __half2 j7 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.w >> 24), __NV_E2M1);
            const int l_off = lane * 16;
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m >= mc) break;
                const uint4* xm4 = reinterpret_cast<const uint4*>(&s_x[m][l_off]);
                uint4 xa = xm4[0], xb = xm4[1], xc = xm4[2], xd = xm4[3];
                const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
                const __half2* x1 = reinterpret_cast<const __half2*>(&xb);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xc);
                const __half2* x3 = reinterpret_cast<const __half2*>(&xd);
                __half2 s0 = __hmul2(h0, x0[0]);
                s0 = __hfma2(h1, x0[1], s0); s0 = __hfma2(h2, x0[2], s0); s0 = __hfma2(h3, x0[3], s0);
                s0 = __hfma2(h4, x1[0], s0); s0 = __hfma2(h5, x1[1], s0); s0 = __hfma2(h6, x1[2], s0);
                s0 = __hfma2(h7, x1[3], s0);
                __half2 s1 = __hmul2(j0, x2[0]);
                s1 = __hfma2(j1, x2[1], s1); s1 = __hfma2(j2, x2[2], s1); s1 = __hfma2(j3, x2[3], s1);
                s1 = __hfma2(j4, x3[0], s1); s1 = __hfma2(j5, x3[1], s1); s1 = __hfma2(j6, x3[2], s1);
                s1 = __hfma2(j7, x3[3], s1);
                float2 f0 = __half22float2(s0);
                float2 f1 = __half22float2(s1);
                acc[m] = fmaf(f0.x + f0.y, sc0, fmaf(f1.x + f1.y, sc1, acc[m]));
            }
        }
        wv_cur = wv_nxt;
        s2_cur = s2_nxt;
        __syncthreads();
    }
    if (!valid_row) { pdl_launch_dependents(); return; }
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m >= mc) break;
        float sum = warp_sum_f32(acc[m]);
        if (lane == 0) y[(size_t)(m0 + m) * N + row] = __float2bfloat16_rn(sum);
    }
    pdl_launch_dependents();
}

template <int TILE_M, int MIN_BLK = 3>
__global__ __launch_bounds__(128, MIN_BLK) void mg5090_ffn_gu_swiglu_batch_h2_kernel(
    const uint8_t* __restrict__ gu_w,
    const uint8_t* __restrict__ gu_sc,
    float scale2,
    const __half* __restrict__ x_h16,
    __nv_bfloat16* __restrict__ h_out,
    __half* __restrict__ h_out_h16,
    int M) {
    pdl_wait_prior();
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * 4 + warp_id;
    const int m0 = blockIdx.y * TILE_M;
    if (m0 >= M) { pdl_launch_dependents(); return; }
    const int mc = min(TILE_M, M - m0);
    const int k_u4 = kDim >> 5;
    const bool valid_row = (row < kFfn);
    const uint4* gw = valid_row ? reinterpret_cast<const uint4*>(gu_w + (size_t)row * (kDim >> 1)) : nullptr;
    const uint4* uw = valid_row ? reinterpret_cast<const uint4*>(gu_w + (size_t)(row + kFfn) * (kDim >> 1)) : nullptr;
    const uint16_t* gs2 = valid_row ? reinterpret_cast<const uint16_t*>(gu_sc + (size_t)row * (kDim >> 4)) : nullptr;
    const uint16_t* us2 = valid_row ? reinterpret_cast<const uint16_t*>(gu_sc + (size_t)(row + kFfn) * (kDim >> 4)) : nullptr;
    __shared__ __align__(16) __half2 s_x[TILE_M][512];
    float ag[TILE_M], au[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int k_base = 0; k_base < kDim; k_base += 1024) {
        const int cols = min(1024, kDim - k_base);
        const int v_cols = cols >> 3;
        const int total_v = mc * v_cols;
        uint4* s_u4 = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int idx = tid; idx < total_v; idx += 128) {
            int m = idx / v_cols;
            int c = idx % v_cols;
            s_u4[m * 128 + c] = *reinterpret_cast<const uint4*>(x_h16 + (size_t)(m0 + m) * kDim + k_base + c * 8);
        }
        __syncthreads();
        const int u = (k_base >> 5) + lane;
        if (valid_row && u < k_u4) {
            const uint4 wg = ld_nvfp4_v4_cs(gw + u);
            const uint4 wu = ld_nvfp4_v4_cs(uw + u);
            const uint16_t sg = __ldg(gs2 + u), su = __ldg(us2 + u);
            const float g0 = fp8_e4m3_to_f32_dev(sg & 255u) * scale2;
            const float g1 = fp8_e4m3_to_f32_dev(sg >> 8) * scale2;
            const float u0 = fp8_e4m3_to_f32_dev(su & 255u) * scale2;
            const float u1 = fp8_e4m3_to_f32_dev(su >> 8) * scale2;
            const int l_off = lane * 16;
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m >= mc) break;
                const __half2* xm = &s_x[m][l_off];
                ag[m] = fmaf(dot_nvfp4_u32_h2_pair(wg.x, wg.y, xm), g0, ag[m]);
                ag[m] = fmaf(dot_nvfp4_u32_h2_pair(wg.z, wg.w, xm + 8), g1, ag[m]);
                au[m] = fmaf(dot_nvfp4_u32_h2_pair(wu.x, wu.y, xm), u0, au[m]);
                au[m] = fmaf(dot_nvfp4_u32_h2_pair(wu.z, wu.w, xm + 8), u1, au[m]);
            }
        }
        __syncthreads();
    }
    if (!valid_row) { pdl_launch_dependents(); return; }
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m >= mc) break;
        float g = warp_sum_f32(ag[m]);
        float u = warp_sum_f32(au[m]);
        if (lane == 0) {
            float r = silu_f32(g) * u;
            h_out[(size_t)(m0 + m) * kFfn + row] = __float2bfloat16_rn(r);
            if (h_out_h16) h_out_h16[(size_t)(m0 + m) * kFfn + row] = __float2half_rn(r);
        }
    }
    pdl_launch_dependents();
}

__global__ void mg5090_qknorm_rope_kv_write_kernel(
    const __nv_bfloat16* __restrict__ qkvg,
    __nv_bfloat16* __restrict__ q_out,
    void* __restrict__ kv_pool,
    float* __restrict__ kv_scales,
    const int32_t* __restrict__ page_table,
    int max_logical_pages,
    const C1GraphArgs* __restrict__ args,
    const int32_t* __restrict__ batch_slots,
    const int32_t* __restrict__ batch_pos,
    int n_tok,
    int pos0_fixed,
    int slot_fixed,
    int is_global,
    int kv_bf16,
    int swa_layer_idx,
    int global_layer_idx,
    size_t swa_slot_stride_bytes,
    size_t swa_layer_bytes,
    void* __restrict__ swa_stage_kv = nullptr,
    float* __restrict__ swa_stage_sc = nullptr,
    int swa_stage_base = 0) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= n_tok) return;
    const int lane = threadIdx.x;
    const int pos = batch_pos ? batch_pos[t] : ((args ? args->pos : pos0_fixed) + t);
    const int slot = batch_slots ? batch_slots[t] : (args ? args->slot : slot_fixed);
    const __nv_bfloat16* row = qkvg + (size_t)t * kQkvgDim;

    if (h < kQHeads) {
        float v = __bfloat162float(row[h * kHeadDim + lane]);
        float ss = warp_sum_f32(v * v);
        __shared__ float sw[4];
        if ((lane & 31) == 0) sw[lane >> 5] = ss;
        __syncthreads();
        if (lane == 0) sw[0] = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) / (float)kHeadDim + kRmsEps);
        __syncthreads();
        __shared__ float qs[kHeadDim];
        qs[lane] = v * sw[0] * kQkScale;
        __syncthreads();
        if (!is_global && lane < kHeadDim / 2) {
            float s, c;
            __sincosf((float)pos * c_rope_inv_freq[lane], &s, &c);
            float x0 = qs[lane], x1 = qs[lane + kHeadDim / 2];
            qs[lane] = x0 * c - x1 * s;
            qs[lane + kHeadDim / 2] = x1 * c + x0 * s;
        }
        __syncthreads();
        q_out[(size_t)t * kQDim + h * kHeadDim + lane] = __float2bfloat16_rn(qs[lane]);
        return;
    }

    const int is_v = (h >= kQHeads + kKvHeads) ? 1 : 0;
    const int kvh = is_v ? (h - kQHeads - kKvHeads) : (h - kQHeads);
    float v = __bfloat162float(row[kQDim + (is_v ? kKvDim : 0) + kvh * kHeadDim + lane]);
    __shared__ float ks[kHeadDim];
    __shared__ float ksw[4];

    if (!is_v) {
        float ss = warp_sum_f32(v * v);
        if ((lane & 31) == 0) ksw[lane >> 5] = ss;
        __syncthreads();
        if (lane == 0) ksw[0] = rsqrtf((ksw[0] + ksw[1] + ksw[2] + ksw[3]) / (float)kHeadDim + kRmsEps);
        __syncthreads();
        ks[lane] = v * ksw[0];
        __syncthreads();
        if (!is_global && lane < kHeadDim / 2) {
            float s, c;
            __sincosf((float)pos * c_rope_inv_freq[lane], &s, &c);
            float x0 = ks[lane], x1 = ks[lane + kHeadDim / 2];
            ks[lane] = x0 * c - x1 * s;
            ks[lane + kHeadDim / 2] = x1 * c + x0 * s;
        }
        __syncthreads();
        v = ks[lane];
    }

    size_t tok_slot = is_global ? (size_t)pos : (size_t)(pos & (kSwaWin - 1));
    uint8_t* base = reinterpret_cast<uint8_t*>(kv_pool);
    size_t elem_off, sc_off;
    if (!is_global && swa_stage_kv) {
        base = reinterpret_cast<uint8_t*>(swa_stage_kv);
        const size_t sr = (size_t)(swa_stage_base + t);
        elem_off = ((sr * 2 + is_v) * kKvHeads + kvh) * kHeadDim + lane;
        sc_off = (sr * 2 + is_v) * kKvHeads + kvh;
    } else if (!is_global) {
        size_t b_off = (size_t)slot * swa_slot_stride_bytes + (size_t)swa_layer_idx * swa_layer_bytes;
        size_t plane_bytes = (size_t)kSwaWin * kKvHeads * kHeadDim * (kv_bf16 ? 2 : 1);
        base += b_off + (size_t)is_v * plane_bytes;
        elem_off = (tok_slot * kKvHeads + kvh) * kHeadDim + lane;
        sc_off = (((size_t)slot * kSwaLayers + swa_layer_idx) * 2 + is_v) * kSwaWin * kKvHeads + tok_slot * kKvHeads + kvh;
    } else {
        size_t lp = tok_slot / (size_t)kPageTok;
        size_t pg = page_table ? (size_t)__ldg(page_table + (size_t)slot * max_logical_pages + lp) : lp;
        size_t ti = tok_slot % (size_t)kPageTok;
        size_t page_elems = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads * kHeadDim;
        size_t layer_plane = (size_t)kPageTok * kKvHeads * kHeadDim;
        elem_off = pg * page_elems + ((size_t)global_layer_idx * 2 + is_v) * layer_plane + (ti * kKvHeads + kvh) * kHeadDim + lane;
        sc_off = pg * ((size_t)kGlobalLayers * 2 * kPageTok * kKvHeads) + ((size_t)global_layer_idx * 2 + is_v) * kPageTok * kKvHeads + ti * kKvHeads + kvh;
    }

    if (kv_bf16) {
        reinterpret_cast<__nv_bfloat16*>(base)[elem_off] = __float2bfloat16_rn(v);
    } else {
        float am = warp_max_f32(fabsf(v));
        if ((lane & 31) == 0) ksw[lane >> 5] = am;
        __syncthreads();
        if (lane == 0) {
            float m = fmaxf(fmaxf(ksw[0], ksw[1]), fmaxf(ksw[2], ksw[3]));
            ksw[0] = fmaxf(m / 448.0f, 1e-6f);
            float* sc_dst = (!is_global && swa_stage_sc) ? swa_stage_sc : kv_scales;
            sc_dst[sc_off] = ksw[0];
        }
        __syncthreads();
        base[elem_off] = f32_to_fp8_e4m3_dev(v / ksw[0]);
    }
    pdl_launch_dependents();
}

__global__ void mg5090_commit_swa_stage_single_kernel(
    const void* __restrict__ stage_kv,
    const float* __restrict__ stage_sc,
    void* __restrict__ swa_pool,
    float* __restrict__ swa_scales,
    const C1GraphArgs* __restrict__ args,
    const int32_t* __restrict__ n_acc_ptr,
    int max_t,
    int pos0_fixed,
    int slot_fixed,
    int fixed_si,
    int n_layers,
    int kv_bf16,
    size_t swa_slot_stride_bytes,
    size_t swa_layer_bytes) {
    pdl_wait_prior();
    const int t = blockIdx.y;
    const int count = n_acc_ptr ? (max(0, min(*n_acc_ptr, max_t - 1)) + 1) : max_t;
    if (t >= count) { pdl_launch_dependents(); return; }
    const int si = (n_layers == 1) ? fixed_si : blockIdx.x;
    const int stage_row = ((n_layers == 1) ? 0 : si * kMaxGraphT) + t;
    const int slot = args ? args->slot : slot_fixed;
    const int pos = (args ? args->pos : pos0_fixed) + t;
    const size_t tok_slot = (size_t)(pos & (kSwaWin - 1));
    const int tid = threadIdx.x;
    const int kvh = tid >> 7;
    const int d = tid & 127;
    const size_t bpe = kv_bf16 ? 2 : 1;
    const size_t plane_bytes = (size_t)kSwaWin * kKvHeads * kHeadDim * bpe;
    const size_t dst_b_off = (size_t)slot * swa_slot_stride_bytes + (size_t)si * swa_layer_bytes;
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(swa_pool) + dst_b_off;
    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(stage_kv);
    #pragma unroll
    for (int is_v = 0; is_v < 2; ++is_v) {
        const size_t s_off = (((size_t)stage_row * 2 + is_v) * kKvHeads + kvh) * kHeadDim + d;
        const size_t d_off = (tok_slot * kKvHeads + kvh) * kHeadDim + d;
        if (kv_bf16) {
            reinterpret_cast<__nv_bfloat16*>(dst_base + (size_t)is_v * plane_bytes)[d_off] =
                reinterpret_cast<const __nv_bfloat16*>(src_base)[s_off];
        } else {
            dst_base[(size_t)is_v * plane_bytes + d_off] = src_base[s_off];
            if (d == 0) {
                const size_t s_sc = ((size_t)stage_row * 2 + is_v) * kKvHeads + kvh;
                const size_t d_sc = (((size_t)slot * kSwaLayers + si) * 2 + is_v) * kSwaWin * kKvHeads + tok_slot * kKvHeads + kvh;
                swa_scales[d_sc] = stage_sc[s_sc];
            }
        }
    }
    pdl_launch_dependents();
}

__global__ void mg5090_commit_swa_stage_batch_kernel(
    const void* __restrict__ stage_kv,
    const float* __restrict__ stage_sc,
    void* __restrict__ swa_pool,
    float* __restrict__ swa_scales,
    const int32_t* __restrict__ b_slots,
    const int32_t* __restrict__ b_pos,
    const int32_t* __restrict__ n_acc_arr,
    int row_stride,
    int kv_bf16,
    size_t swa_slot_stride_bytes,
    size_t swa_layer_bytes) {
    pdl_wait_prior();
    const int si = blockIdx.x;
    const int idx = blockIdx.y;
    const int bi = idx / row_stride;
    const int t = idx % row_stride;
    const int count = max(0, min(n_acc_arr[bi], row_stride - 1)) + 1;
    if (t >= count) { pdl_launch_dependents(); return; }
    const int stage_row = si * kMaxGraphT + idx;
    const int slot = b_slots[idx];
    const int pos = b_pos[idx];
    const size_t tok_slot = (size_t)(pos & (kSwaWin - 1));
    const int tid = threadIdx.x;
    const int kvh = tid >> 7;
    const int d = tid & 127;
    const size_t bpe = kv_bf16 ? 2 : 1;
    const size_t plane_bytes = (size_t)kSwaWin * kKvHeads * kHeadDim * bpe;
    const size_t dst_b_off = (size_t)slot * swa_slot_stride_bytes + (size_t)si * swa_layer_bytes;
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(swa_pool) + dst_b_off;
    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(stage_kv);
    #pragma unroll
    for (int is_v = 0; is_v < 2; ++is_v) {
        const size_t s_off = (((size_t)stage_row * 2 + is_v) * kKvHeads + kvh) * kHeadDim + d;
        const size_t d_off = (tok_slot * kKvHeads + kvh) * kHeadDim + d;
        if (kv_bf16) {
            reinterpret_cast<__nv_bfloat16*>(dst_base + (size_t)is_v * plane_bytes)[d_off] =
                reinterpret_cast<const __nv_bfloat16*>(src_base)[s_off];
        } else {
            dst_base[(size_t)is_v * plane_bytes + d_off] = src_base[s_off];
            if (d == 0) {
                const size_t s_sc = ((size_t)stage_row * 2 + is_v) * kKvHeads + kvh;
                const size_t d_sc = (((size_t)slot * kSwaLayers + si) * 2 + is_v) * kSwaWin * kKvHeads + tok_slot * kKvHeads + kvh;
                swa_scales[d_sc] = stage_sc[s_sc];
            }
        }
    }
    pdl_launch_dependents();
}

template <int QPG>
__global__ __launch_bounds__(32, (QPG >= 16) ? 8 : 16) void mg5090_attn_splitkv_warp_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_pool,
    const float* __restrict__ kv_scales,
    const int32_t* __restrict__ page_table,
    int max_logical_pages,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const C1GraphArgs* __restrict__ args,
    const int32_t* __restrict__ batch_slots,
    const int32_t* __restrict__ batch_pos,
    int n_tok,
    int pos0_fixed,
    int slot_fixed,
    int is_global,
    int kv_bf16,
    int swa_layer_idx,
    int global_layer_idx,
    size_t swa_slot_stride_bytes,
    size_t swa_layer_bytes,
    int q_groups,
    int n_splits,
    const void* __restrict__ swa_stage_kv = nullptr,
    const float* __restrict__ swa_stage_sc = nullptr,
    int swa_stage_base = 0,
    int verify_row_stride = 0) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const int kvh_qg = blockIdx.y;
    const int sp = blockIdx.z;
    if (t >= n_tok) { pdl_launch_dependents(); return; }
    const int lane = threadIdx.x;
    const int d0 = lane * 4;
    const int kvh = kvh_qg / q_groups;
    const int qg = kvh_qg % q_groups;
    const int heads_per_kv = kQHeads / kKvHeads;
    const int q_start = kvh * heads_per_kv + qg * QPG;

    const int cur_pos = batch_pos ? batch_pos[t] : ((args ? args->pos : pos0_fixed) + t);
    const int slot = batch_slots ? batch_slots[t] : (args ? args->slot : slot_fixed);
    const int win_start = is_global ? 0 : max(0, cur_pos - kSwaWin + 1);
    const int seq_len = cur_pos - win_start + 1;
    const int chunk = (seq_len + n_splits - 1) / n_splits;
    const int s_begin = win_start + sp * chunk;
    const int s_end = min(cur_pos + 1, s_begin + chunk);

    if (s_begin >= s_end) {
        if (lane == 0) {
            #pragma unroll
            for (int qh = 0; qh < QPG; ++qh) {
                int gh = q_start + qh;
                size_t stat = ((size_t)t * kQHeads + gh) * n_splits + sp;
                partial_m[stat] = -1e30f;
                partial_l[stat] = 0.0f;
            }
        }
        pdl_launch_dependents();
        return;
    }

    float4 qf[QPG];
    float m_acc[QPG], l_acc[QPG];
    float4 o_acc[QPG];
    #pragma unroll
    for (int qh = 0; qh < QPG; ++qh) {
        int gh = q_start + qh;
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(q + (size_t)t * kQDim + gh * kHeadDim + d0);
        float2 qa = __bfloat1622float2(qp[0]);
        float2 qb = __bfloat1622float2(qp[1]);
        qf[qh] = make_float4(qa.x, qa.y, qb.x, qb.y);
        m_acc[qh] = -1e30f;
        l_acc[qh] = 0.0f;
        o_acc[qh] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const uint8_t* k_base = reinterpret_cast<const uint8_t*>(kv_pool);
    const uint8_t* v_base = k_base;
    const size_t bpe = kv_bf16 ? 2 : 1;
    size_t k_sc_base = 0, v_sc_base = 0;
    const size_t g_page_elems = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads * kHeadDim;
    const size_t g_layer_plane = (size_t)kPageTok * kKvHeads * kHeadDim;
    const size_t g_sc_page = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads;
    const size_t g_sc_plane = (size_t)kPageTok * kKvHeads;
    if (!is_global) {
        size_t b_off = (size_t)slot * swa_slot_stride_bytes + (size_t)swa_layer_idx * swa_layer_bytes;
        size_t plane_bytes = (size_t)kSwaWin * kKvHeads * kHeadDim * bpe;
        k_base += b_off;
        v_base += b_off + plane_bytes;
        k_sc_base = ((size_t)slot * kSwaLayers + swa_layer_idx) * 2 * kSwaWin * kKvHeads;
        v_sc_base = k_sc_base + kSwaWin * kKvHeads;
    }

    const int stage_t0 = (batch_slots && batch_pos && verify_row_stride > 0) ? ((t / verify_row_stride) * verify_row_stride) : 0;
    const int stage_pos0 = (batch_slots && batch_pos) ? batch_pos[stage_t0] : (args ? args->pos : pos0_fixed);
    for (int p = s_begin; p < s_end; ++p) {
        size_t k_off, v_off, ks_off, vs_off;
        const bool use_st = (!is_global && swa_stage_kv && p >= stage_pos0);
        const uint8_t* kp_src = use_st ? reinterpret_cast<const uint8_t*>(swa_stage_kv) : k_base;
        const uint8_t* vp_src = use_st ? reinterpret_cast<const uint8_t*>(swa_stage_kv) : v_base;
        const float* sc_src = use_st ? swa_stage_sc : kv_scales;
        if (use_st) {
            const size_t sr = (size_t)(swa_stage_base + stage_t0 + (p - stage_pos0));
            k_off = (sr * 2 * kKvHeads + kvh) * kHeadDim + d0;
            v_off = k_off + kKvHeads * kHeadDim;
            ks_off = (sr * 2) * kKvHeads + kvh;
            vs_off = ks_off + kKvHeads;
        } else if (!is_global) {
            const size_t t_idx = (size_t)(p & (kSwaWin - 1));
            k_off = (t_idx * kKvHeads + kvh) * kHeadDim + d0;
            v_off = k_off;
            ks_off = k_sc_base + t_idx * kKvHeads + kvh;
            vs_off = v_sc_base + t_idx * kKvHeads + kvh;
        } else {
            const size_t lp = (size_t)p / (size_t)kPageTok;
            const size_t pg = page_table ? (size_t)__ldg(page_table + (size_t)slot * max_logical_pages + lp) : lp;
            const size_t ti = (size_t)p % (size_t)kPageTok;
            k_off = pg * g_page_elems + ((size_t)global_layer_idx * 2) * g_layer_plane + (ti * kKvHeads + kvh) * kHeadDim + d0;
            v_off = k_off + g_layer_plane;
            ks_off = pg * g_sc_page + ((size_t)global_layer_idx * 2) * g_sc_plane + ti * kKvHeads + kvh;
            vs_off = ks_off + g_sc_plane;
        }

        float kv0, kv1, kv2, kv3, vv0, vv1, vv2, vv3;
        if (kv_bf16) {
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(kp_src) + (k_off >> 1);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(vp_src) + (v_off >> 1);
            float2 ka = __bfloat1622float2(kp[0]), kb = __bfloat1622float2(kp[1]);
            float2 va = __bfloat1622float2(vp[0]), vb = __bfloat1622float2(vp[1]);
            kv0 = ka.x; kv1 = ka.y; kv2 = kb.x; kv3 = kb.y;
            vv0 = va.x; vv1 = va.y; vv2 = vb.x; vv3 = vb.y;
        } else {
            const uint32_t kpk = *reinterpret_cast<const uint32_t*>(kp_src + k_off);
            const uint32_t vpk = *reinterpret_cast<const uint32_t*>(vp_src + v_off);
            const float ksc = sc_src[ks_off];
            const float vsc = sc_src[vs_off];
            float2 k01 = unpack_fp8x2_f2(static_cast<uint16_t>(kpk));
            float2 k23 = unpack_fp8x2_f2(static_cast<uint16_t>(kpk >> 16));
            float2 v01 = unpack_fp8x2_f2(static_cast<uint16_t>(vpk));
            float2 v23 = unpack_fp8x2_f2(static_cast<uint16_t>(vpk >> 16));
            kv0 = k01.x * ksc; kv1 = k01.y * ksc; kv2 = k23.x * ksc; kv3 = k23.y * ksc;
            vv0 = v01.x * vsc; vv1 = v01.y * vsc; vv2 = v23.x * vsc; vv3 = v23.y * vsc;
        }

        #pragma unroll
        for (int qh = 0; qh < QPG; ++qh) {
            float dot = fmaf(qf[qh].x, kv0, fmaf(qf[qh].y, kv1, fmaf(qf[qh].z, kv2, qf[qh].w * kv3)));
            float score = warp_sum_f32(dot) * kAttnScaleLog2e;
            float mn = fmaxf(m_acc[qh], score);
            float a = exp2f(m_acc[qh] - mn);
            float b = exp2f(score - mn);
            l_acc[qh] = l_acc[qh] * a + b;
            o_acc[qh].x = o_acc[qh].x * a + b * vv0;
            o_acc[qh].y = o_acc[qh].y * a + b * vv1;
            o_acc[qh].z = o_acc[qh].z * a + b * vv2;
            o_acc[qh].w = o_acc[qh].w * a + b * vv3;
            m_acc[qh] = mn;
        }
    }

    #pragma unroll
    for (int qh = 0; qh < QPG; ++qh) {
        int gh = q_start + qh;
        size_t stat = ((size_t)t * kQHeads + gh) * n_splits + sp;
        if (lane == 0) {
            partial_m[stat] = m_acc[qh];
            partial_l[stat] = l_acc[qh];
        }
        *reinterpret_cast<float4*>(partial_o + stat * kHeadDim + d0) = o_acc[qh];
    }
    pdl_launch_dependents();
}

__global__ void mg5090_attn_merge_gate_quant_fp4_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ qkvg,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_swz,
    uint8_t* __restrict__ act_pt,
    uint8_t* __restrict__ act_s_flat,
    float act_s2,
    int n_tok,
    int n_splits) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const int gh = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= n_tok || gh >= kQHeads) return;
    const int d0 = lane * 4;
    const size_t base = ((size_t)t * kQHeads + gh) * n_splits;
    float lm = -1e30f;
    for (int s = lane; s < n_splits; s += 32) {
        if (partial_l[base + s] > 0.0f) lm = fmaxf(lm, partial_m[base + s]);
    }
    const float gmax = warp_max_f32(lm);
    float lsum = 0.0f;
    float4 osum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < n_splits; ++s) {
        float l = partial_l[base + s];
        if (l > 0.0f) {
            float e = exp2f(partial_m[base + s] - gmax);
            lsum += l * e;
            float4 ov = *reinterpret_cast<const float4*>(partial_o + (base + s) * kHeadDim + d0);
            osum.x = fmaf(ov.x, e, osum.x);
            osum.y = fmaf(ov.y, e, osum.y);
            osum.z = fmaf(ov.z, e, osum.z);
            osum.w = fmaf(ov.w, e, osum.w);
        }
    }
    float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(qkvg + (size_t)t * kQkvgDim + kQDim + 2 * kKvDim + gh * kHeadDim + d0);
    float2 ga = __bfloat1622float2(gp[0]), gb = __bfloat1622float2(gp[1]);
    float r0 = osum.x * inv_l * sigmoid_f32(ga.x);
    float r1 = osum.y * inv_l * sigmoid_f32(ga.y);
    float r2 = osum.z * inv_l * sigmoid_f32(gb.x);
    float r3 = osum.w * inv_l * sigmoid_f32(gb.y);
    float am = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    float sf = (am > 0.0f) ? fminf(fmaxf(am / (6.0f * act_s2), 1.0f / 512.0f), 448.0f) : 0.0f;
    uint8_t sb = __nv_fp8_e4m3(sf).__x;
    float s_rt = fp8_e4m3_to_f32_dev(sb) * act_s2;
    float inv_q = (s_rt > 1e-12f) ? (1.0f / s_rt) : 0.0f;
    uint8_t b0 = pack_e2m1x2_rn(r0 * inv_q, r1 * inv_q);
    uint8_t b1 = pack_e2m1x2_rn(r2 * inv_q, r3 * inv_q);
    uint16_t pk = (uint16_t)b0 | ((uint16_t)b1 << 8);
    if (act_pt && act_s_flat) {
        mg5090_store_mxf4_pt_u16_warp(act_pt, act_s_flat, t, kQDim, gh, lane, pk, sb);
    } else {
        *reinterpret_cast<uint16_t*>(act_fp4 + (size_t)t * (kQDim >> 1) + (size_t)gh * 64 + (size_t)lane * 2) = pk;
        if ((lane & 3) == 0) {
            const int kp_div4_q = align_up_i(kQDim >> 4, 4) >> 2;
            act_swz[swz_128x4_index(t, gh * 8 + (lane >> 2), kp_div4_q)] = sb;
        }
    }
    pdl_launch_dependents();
}

__global__ void mg5090_attn_merge_gate_bf16_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ qkvg,
    __nv_bfloat16* __restrict__ out,
    __half* __restrict__ out_h16,
    int n_tok,
    int n_splits) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const int gh = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= n_tok || gh >= kQHeads) { pdl_launch_dependents(); return; }
    const size_t base = ((size_t)t * kQHeads + gh) * n_splits;
    float gmax = -1e30f;
    float lsum = 0.0f, osum = 0.0f;
    if (n_splits <= 340) {
        __shared__ float s_m[340];
        __shared__ float s_l[340];
        __shared__ float s_rmax[4];
        __shared__ float s_rsum[4];
        float lm = -1e30f;
        for (int s = lane; s < n_splits; s += 128) {
            float mv = partial_m[base + s];
            float lv = partial_l[base + s];
            s_m[s] = mv;
            s_l[s] = lv;
            if (lv > 0.0f) lm = fmaxf(lm, mv);
        }
        lm = warp_max_f32(lm);
        if ((lane & 31) == 0) s_rmax[lane >> 5] = lm;
        __syncthreads();
        if (lane == 0) {
            float gm = fmaxf(fmaxf(s_rmax[0], s_rmax[1]), fmaxf(s_rmax[2], s_rmax[3]));
            s_rmax[0] = gm;
        }
        __syncthreads();
        gmax = s_rmax[0];
        float ll = 0.0f;
        for (int s = lane; s < n_splits; s += 128) {
            float lv = s_l[s];
            float e = (lv > 0.0f) ? exp2f(s_m[s] - gmax) : 0.0f;
            s_m[s] = e;
            ll += lv * e;
        }
        ll = warp_sum_f32(ll);
        if ((lane & 31) == 0) s_rsum[lane >> 5] = ll;
        __syncthreads();
        lsum = s_rsum[0] + s_rsum[1] + s_rsum[2] + s_rsum[3];
        for (int s = 0; s < n_splits; ++s) {
            float ej = s_m[s];
            if (ej > 0.0f) osum = fmaf(partial_o[(base + s) * kHeadDim + lane], ej, osum);
        }
    } else {
        for (int s = 0; s < n_splits; ++s) gmax = fmaxf(gmax, partial_m[base + s]);
        for (int s = 0; s < n_splits; ++s) {
            float l = partial_l[base + s];
            if (l > 0.0f) {
                float e = exp2f(partial_m[base + s] - gmax);
                lsum += l * e;
                osum = fmaf(partial_o[(base + s) * kHeadDim + lane], e, osum);
            }
        }
    }
    float val = (lsum > 0.0f) ? (osum / lsum) : 0.0f;
    float gate = sigmoid_f32(__bfloat162float(qkvg[(size_t)t * kQkvgDim + kQDim + 2 * kKvDim + gh * kHeadDim + lane]));
    float res = val * gate;
    out[(size_t)t * kQDim + gh * kHeadDim + lane] = __float2bfloat16_rn(res);
    if (out_h16) out_h16[(size_t)t * kQDim + gh * kHeadDim + lane] = __float2half_rn(res);
    pdl_launch_dependents();
}

static constexpr int kVerifyAttnSplits = 16;

__device__ __forceinline__ void mg5090_cp_async_cg_16_l2_256b_z(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 16) {
        *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

template <int TILE_Q, int MIN_BLK>
__global__ __launch_bounds__(TILE_Q * 32, MIN_BLK) void mg5090_attn_verify_gqa16_tc_splitkv_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_pool,
    const float* __restrict__ kv_scales,
    const int32_t* __restrict__ page_table,
    int max_logical_pages,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const C1GraphArgs* __restrict__ args,
    int n_tok,
    int pos0_fixed,
    int slot_fixed,
    int is_global,
    int swa_layer_idx,
    int global_layer_idx,
    size_t swa_slot_stride_bytes,
    size_t swa_layer_bytes,
    int n_splits,
    const int32_t* __restrict__ b_slots = nullptr,
    const int32_t* __restrict__ b_pos = nullptr,
    const void* __restrict__ swa_stage_kv = nullptr,
    const float* __restrict__ swa_stage_sc = nullptr,
    int swa_stage_base = 0,
    int verify_row_stride = 0) {
    pdl_wait_prior();
    constexpr int BLOCK_THR = TILE_Q * 32;
    constexpr int TILE_KV = 32;
    constexpr int STR_FP8 = 144;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int blk_t0 = blockIdx.x * TILE_Q;
    const int blk_t1 = min(n_tok - 1, blk_t0 + TILE_Q - 1);
    const int kvh = blockIdx.y;
    const int sp = blockIdx.z;
    if (blk_t0 >= n_tok || kvh >= kKvHeads || sp >= n_splits) { pdl_launch_dependents(); return; }
    const int t = blk_t0 + wid;
    const bool valid_t = (t < n_tok);
    const int q_start = kvh * 16;
    const int pos0 = (b_slots && b_pos) ? (b_pos[blk_t0] - blk_t0) : (args ? args->pos : pos0_fixed);
    const int slot = (b_slots && b_pos) ? b_slots[blk_t0] : (args ? args->slot : slot_fixed);
    const int cur_pos = valid_t ? (pos0 + t) : (pos0 + blk_t1);
    const int blk_pos_min = pos0 + blk_t0;
    const int blk_pos_max = pos0 + blk_t1;
    const int win_min = is_global ? 0 : max(0, blk_pos_min - kSwaWin + 1);
    const int win_t = is_global ? 0 : max(0, cur_pos - kSwaWin + 1);
    const int seq_len = max(0, blk_pos_max - win_min + 1);
    const int chunk = (seq_len + n_splits - 1) / n_splits;
    const int s_begin = win_min + sp * chunk;
    const int s_end = min(blk_pos_max + 1, s_begin + chunk);
    const int gh0 = q_start + gid;
    const int gh1 = q_start + gid + 8;

    if (s_begin >= s_end) {
        if (valid_t && tid == 0) {
            size_t stat0 = ((size_t)t * kQHeads + gh0) * n_splits + sp;
            size_t stat1 = ((size_t)t * kQHeads + gh1) * n_splits + sp;
            partial_m[stat0] = -1e30f; partial_l[stat0] = 0.0f;
            partial_m[stat1] = -1e30f; partial_l[stat1] = 0.0f;
        }
        pdl_launch_dependents();
        return;
    }

    uint32_t q_frag[8][4];
    if (valid_t) {
        const __nv_bfloat16* qb = q + (size_t)t * kQDim + q_start * kHeadDim;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int c0 = ks * 16 + tid * 2;
            int c1 = c0 + 8;
            int r0 = gid, r1 = gid + 8;
            float2 a00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r0 * 128 + c0));
            float2 a10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r1 * 128 + c0));
            float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r0 * 128 + c1));
            float2 a11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r1 * 128 + c1));
            q_frag[ks][0] = pack_h2_f32(a00.x, a00.y);
            q_frag[ks][1] = pack_h2_f32(a10.x, a10.y);
            q_frag[ks][2] = pack_h2_f32(a01.x, a01.y);
            q_frag[ks][3] = pack_h2_f32(a11.x, a11.y);
        }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    float s_cur = 1.0f;

    __shared__ __align__(16) uint8_t s_k_fp8[2][TILE_KV][STR_FP8];
    __shared__ __align__(16) uint8_t s_v_fp8[2][TILE_KV][STR_FP8];
    __shared__ float s_k_sc[2][TILE_KV];
    __shared__ float s_v_sc[2][TILE_KV];

    const uint8_t* k_base = reinterpret_cast<const uint8_t*>(kv_pool);
    const uint8_t* v_base = k_base;
    size_t k_sc_base = 0, v_sc_base = 0;
    constexpr size_t g_page_elems = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads * kHeadDim;
    constexpr size_t g_layer_plane = (size_t)kPageTok * kKvHeads * kHeadDim;
    constexpr size_t g_sc_page = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads;
    constexpr size_t g_sc_plane = (size_t)kPageTok * kKvHeads;
    const size_t pt_row_off = (size_t)slot * max_logical_pages;
    if (!is_global) {
        size_t b_off = (size_t)slot * swa_slot_stride_bytes + (size_t)swa_layer_idx * swa_layer_bytes;
        size_t plane_bytes = (size_t)kSwaWin * kKvHeads * kHeadDim;
        k_base += b_off;
        v_base += b_off + plane_bytes;
        k_sc_base = ((size_t)slot * kSwaLayers + swa_layer_idx) * 2 * kSwaWin * kKvHeads;
        v_sc_base = k_sc_base + kSwaWin * kKvHeads;
    }

    const int stage_t0 = (b_slots && b_pos && verify_row_stride > 0) ? ((blk_t0 / verify_row_stride) * verify_row_stride) : 0;
    const int stage_pos0 = (b_slots && b_pos) ? b_pos[stage_t0] : (args ? args->pos : pos0_fixed);
    const int lane_grp0 = lane & ~7;

    auto load_tile = [&](int st, int pb, int cnt) {
        for (int idx = threadIdx.x; idx < TILE_KV * 8; idx += BLOCK_THR) {
            const int j = idx >> 3;
            const int g = idx & 7;
            const int dd = g << 4;
            const bool ok = (j < cnt);
            const int p = pb + j;
            int pg_l = 0;
            if (is_global && ok && g == 0) {
                const size_t lp = (size_t)p >> 6;
                pg_l = page_table ? __ldg(page_table + pt_row_off + lp) : (int)lp;
            }
            const size_t pg = (size_t)__shfl_sync(0xffffffffu, pg_l, lane_grp0);
            const uint8_t* k_ptr = k_base;
            const uint8_t* v_ptr = v_base;
            if (ok) {
                const bool use_st = (!is_global && swa_stage_kv && p >= stage_pos0);
                const float* sc_src = use_st ? swa_stage_sc : kv_scales;
                size_t k_off, v_off, ks_off, vs_off;
                if (use_st) {
                    k_ptr = reinterpret_cast<const uint8_t*>(swa_stage_kv);
                    v_ptr = k_ptr;
                    const size_t sr = (size_t)(swa_stage_base + stage_t0 + (p - stage_pos0));
                    k_off = (sr * 2 * kKvHeads + kvh) * kHeadDim + dd;
                    v_off = k_off + kKvHeads * kHeadDim;
                    ks_off = (sr * 2) * kKvHeads + kvh;
                    vs_off = ks_off + kKvHeads;
                } else if (!is_global) {
                    const size_t ti = (size_t)(p & (kSwaWin - 1));
                    k_off = (ti * kKvHeads + kvh) * kHeadDim + dd;
                    v_off = k_off;
                    ks_off = k_sc_base + ti * kKvHeads + kvh;
                    vs_off = v_sc_base + ti * kKvHeads + kvh;
                } else {
                    const size_t ti = (size_t)p & 63u;
                    k_off = pg * g_page_elems + ((size_t)global_layer_idx * 2) * g_layer_plane + (ti * kKvHeads + kvh) * kHeadDim + dd;
                    v_off = k_off + g_layer_plane;
                    ks_off = pg * g_sc_page + ((size_t)global_layer_idx * 2) * g_sc_plane + ti * kKvHeads + kvh;
                    vs_off = ks_off + g_sc_plane;
                }
                k_ptr += k_off;
                v_ptr += v_off;
                if (g == 0) {
                    s_k_sc[st][j] = __ldg(sc_src + ks_off);
                    s_v_sc[st][j] = __ldg(sc_src + vs_off);
                }
            } else if (g == 0) {
                s_k_sc[st][j] = 0.0f;
                s_v_sc[st][j] = 0.0f;
            }
            mg5090_cp_async_cg_16_l2_256b_z(&s_k_fp8[st][j][dd], k_ptr, ok ? 16 : 0);
            mg5090_cp_async_cg_16_l2_256b_z(&s_v_fp8[st][j][dd], v_ptr, ok ? 16 : 0);
        }
    };

    load_tile(0, s_begin, min(TILE_KV, s_end - s_begin));
    asm volatile("cp.async.commit_group;" ::: "memory");

    for (int pb = s_begin, st = 0; pb < s_end; pb += TILE_KV, st ^= 1) {
        const int cnt = min(TILE_KV, s_end - pb);
        const int pb_n = pb + TILE_KV;
        const bool has_next = (pb_n < s_end);
        if (has_next) {
            load_tile(st ^ 1, pb_n, min(TILE_KV, s_end - pb_n));
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        if (valid_t && pb <= cur_pos && pb + cnt > win_t) {
            float sc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) { sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f; }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int n_col = min(nt * 8 + gid, cnt - 1);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    int k_c0 = ks * 16 + tid * 2;
                    uint16_t k0_pk = *reinterpret_cast<const uint16_t*>(&s_k_fp8[st][n_col][k_c0]);
                    uint16_t k1_pk = *reinterpret_cast<const uint16_t*>(&s_k_fp8[st][n_col][k_c0 + 8]);
                    __half2 kh0 = __nv_cvt_fp8x2_to_halfraw2(k0_pk, __NV_E4M3);
                    __half2 kh1 = __nv_cvt_fp8x2_to_halfraw2(k1_pk, __NV_E4M3);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kh0);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kh1);
                    mma_m16n8k16_f32_f16(
                        sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0, b1,
                        sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
                }
            }
            float rm0 = -1e30f, rm1 = -1e30f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int loc0 = nt * 8 + tid * 2;
                int col0 = pb + loc0;
                int col1 = col0 + 1;
                bool ok0 = (col0 >= win_t && col0 < pb + cnt && col0 <= cur_pos);
                bool ok1 = (col1 >= win_t && col1 < pb + cnt && col1 <= cur_pos);
                float ks0 = s_k_sc[st][loc0] * kAttnScaleLog2e;
                float ks1 = s_k_sc[st][loc0 + 1] * kAttnScaleLog2e;
                sc[nt][0] = ok0 ? (sc[nt][0] * ks0) : -1e30f;
                sc[nt][1] = ok1 ? (sc[nt][1] * ks1) : -1e30f;
                sc[nt][2] = ok0 ? (sc[nt][2] * ks0) : -1e30f;
                sc[nt][3] = ok1 ? (sc[nt][3] * ks1) : -1e30f;
                rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
            float a0 = (m0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
            float a1 = (m1 > -1e29f) ? exp2f(m1 - mn1) : 0.0f;
            float v_lane = (lane < cnt) ? s_v_sc[st][lane] : 0.0f;
            v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 16));
            v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 8));
            v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 4));
            v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 2));
            v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 1));
            float s_new = (v_lane > 1e-12f) ? (v_lane * (1.0f / 256.0f)) : 1.0f;
            float s_next = (l0 > 0.0f || l1 > 0.0f) ? fmaxf(s_cur, s_new) : s_new;
            float inv_s = 1.0f / s_next;
            float o_mul0 = a0 * (s_cur * inv_s);
            float o_mul1 = a1 * (s_cur * inv_s);
            s_cur = s_next;
            float rl0 = 0.0f, rl1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] = (sc[nt][0] > -1e29f) ? exp2f(sc[nt][0] - mn0) : 0.0f;
                sc[nt][1] = (sc[nt][1] > -1e29f) ? exp2f(sc[nt][1] - mn0) : 0.0f;
                sc[nt][2] = (sc[nt][2] > -1e29f) ? exp2f(sc[nt][2] - mn1) : 0.0f;
                sc[nt][3] = (sc[nt][3] > -1e29f) ? exp2f(sc[nt][3] - mn1) : 0.0f;
                rl0 += sc[nt][0] + sc[nt][1];
                rl1 += sc[nt][2] + sc[nt][3];
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1); rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1); rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            l0 = l0 * a0 + rl0; l1 = l1 * a1 + rl1;
            m0 = mn0; m1 = mn1;
            if (o_mul0 != 1.0f) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] *= o_mul0; o_acc[dt][1] *= o_mul0; }
            }
            if (o_mul1 != 1.0f) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) { o_acc[dt][2] *= o_mul1; o_acc[dt][3] *= o_mul1; }
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int loc0_a = (ks * 2) * 8 + tid * 2;
                const int loc0_b = (ks * 2 + 1) * 8 + tid * 2;
                const float va0 = s_v_sc[st][loc0_a] * inv_s;
                const float va1 = s_v_sc[st][loc0_a + 1] * inv_s;
                const float vb0 = s_v_sc[st][loc0_b] * inv_s;
                const float vb1 = s_v_sc[st][loc0_b + 1] * inv_s;
                uint32_t pf0 = pack_h2_f32(sc[ks * 2][0] * va0, sc[ks * 2][1] * va1);
                uint32_t pf1 = pack_h2_f32(sc[ks * 2][2] * va0, sc[ks * 2][3] * va1);
                uint32_t pf2 = pack_h2_f32(sc[ks * 2 + 1][0] * vb0, sc[ks * 2 + 1][1] * vb1);
                uint32_t pf3 = pack_h2_f32(sc[ks * 2 + 1][2] * vb0, sc[ks * 2 + 1][3] * vb1);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int d_col = dt * 8 + gid;
                    int r0 = ks * 16 + tid * 2;
                    int r1 = r0 + 8;
                    uint16_t vp0 = static_cast<uint16_t>(s_v_fp8[st][r0][d_col]) | (static_cast<uint16_t>(s_v_fp8[st][r0 + 1][d_col]) << 8);
                    uint16_t vp1 = static_cast<uint16_t>(s_v_fp8[st][r1][d_col]) | (static_cast<uint16_t>(s_v_fp8[st][r1 + 1][d_col]) << 8);
                    __half2 vh0 = __nv_cvt_fp8x2_to_halfraw2(vp0, __NV_E4M3);
                    __half2 vh1 = __nv_cvt_fp8x2_to_halfraw2(vp1, __NV_E4M3);
                    uint32_t bv0 = *reinterpret_cast<const uint32_t*>(&vh0);
                    uint32_t bv1 = *reinterpret_cast<const uint32_t*>(&vh1);
                    mma_m16n8k16_f32_f16(
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                        pf0, pf1, pf2, pf3, bv0, bv1,
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                }
            }
        }
        if (has_next) __syncthreads();
    }

    if (valid_t) {
        size_t stat0 = ((size_t)t * kQHeads + gh0) * n_splits + sp;
        size_t stat1 = ((size_t)t * kQHeads + gh1) * n_splits + sp;
        if (tid == 0) {
            partial_m[stat0] = m0; partial_l[stat0] = l0;
            partial_m[stat1] = m1; partial_l[stat1] = l1;
        }
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d_col0 = dt * 8 + tid * 2;
            *reinterpret_cast<float2*>(partial_o + stat0 * kHeadDim + d_col0) = make_float2(o_acc[dt][0] * s_cur, o_acc[dt][1] * s_cur);
            *reinterpret_cast<float2*>(partial_o + stat1 * kHeadDim + d_col0) = make_float2(o_acc[dt][2] * s_cur, o_acc[dt][3] * s_cur);
        }
    }
    pdl_launch_dependents();
}

__global__ __launch_bounds__(128, 3) void mg5090_attn_verify_gqa16_tc_splitkv_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_pool,
    const float* __restrict__ kv_scales,
    const int32_t* __restrict__ page_table,
    int max_logical_pages,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const C1GraphArgs* __restrict__ args,
    int n_tok,
    int pos0_fixed,
    int slot_fixed,
    int is_global,
    int kv_bf16,
    int swa_layer_idx,
    int global_layer_idx,
    size_t swa_slot_stride_bytes,
    size_t swa_layer_bytes,
    int n_splits,
    const int32_t* __restrict__ b_slots = nullptr,
    const int32_t* __restrict__ b_pos = nullptr,
    const void* __restrict__ swa_stage_kv = nullptr,
    const float* __restrict__ swa_stage_sc = nullptr,
    int swa_stage_base = 0,
    int verify_row_stride = 0) {
    pdl_wait_prior();
    constexpr int TILE_Q = 4;
    constexpr int TILE_KV = 32;
    constexpr int STR = 136;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int blk_t0 = blockIdx.x * TILE_Q;
    const int blk_t1 = min(n_tok - 1, blk_t0 + TILE_Q - 1);
    const int kvh = blockIdx.y;
    const int sp = blockIdx.z;
    if (blk_t0 >= n_tok || kvh >= kKvHeads || sp >= n_splits) { pdl_launch_dependents(); return; }
    const int t = blk_t0 + wid;
    const bool valid_t = (t < n_tok);
    const int q_start = kvh * 16;
    const int pos0 = (b_slots && b_pos) ? (b_pos[blk_t0] - blk_t0) : (args ? args->pos : pos0_fixed);
    const int slot = (b_slots && b_pos) ? b_slots[blk_t0] : (args ? args->slot : slot_fixed);
    const int cur_pos = valid_t ? (pos0 + t) : (pos0 + blk_t1);
    const int blk_pos_min = pos0 + blk_t0;
    const int blk_pos_max = pos0 + blk_t1;
    const int win_min = is_global ? 0 : max(0, blk_pos_min - kSwaWin + 1);
    const int win_t = is_global ? 0 : max(0, cur_pos - kSwaWin + 1);
    const int seq_len = max(0, blk_pos_max - win_min + 1);
    const int chunk = (seq_len + n_splits - 1) / n_splits;
    const int s_begin = win_min + sp * chunk;
    const int s_end = min(blk_pos_max + 1, s_begin + chunk);

    const int gh0 = q_start + gid;
    const int gh1 = q_start + gid + 8;

    if (s_begin >= s_end) {
        if (valid_t && tid == 0) {
            size_t stat0 = ((size_t)t * kQHeads + gh0) * n_splits + sp;
            size_t stat1 = ((size_t)t * kQHeads + gh1) * n_splits + sp;
            partial_m[stat0] = -1e30f; partial_l[stat0] = 0.0f;
            partial_m[stat1] = -1e30f; partial_l[stat1] = 0.0f;
        }
        pdl_launch_dependents();
        return;
    }

    uint32_t q_frag[8][4];
    if (valid_t) {
        const __nv_bfloat16* qb = q + (size_t)t * kQDim + q_start * kHeadDim;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int c0 = ks * 16 + tid * 2;
            int c1 = c0 + 8;
            int r0 = gid, r1 = gid + 8;
            float2 a00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r0 * 128 + c0));
            float2 a10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r1 * 128 + c0));
            float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r0 * 128 + c1));
            float2 a11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r1 * 128 + c1));
            q_frag[ks][0] = pack_h2_f32(a00.x, a00.y);
            q_frag[ks][1] = pack_h2_f32(a10.x, a10.y);
            q_frag[ks][2] = pack_h2_f32(a01.x, a01.y);
            q_frag[ks][3] = pack_h2_f32(a11.x, a11.y);
        }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    __shared__ __align__(16) __half s_k[TILE_KV][STR];
    __shared__ __align__(16) __half s_v[TILE_KV][STR];

    const uint8_t* k_base = reinterpret_cast<const uint8_t*>(kv_pool);
    const uint8_t* v_base = k_base;
    const size_t bpe = kv_bf16 ? 2 : 1;
    size_t k_sc_base = 0, v_sc_base = 0;
    const size_t g_page_elems = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads * kHeadDim;
    const size_t g_layer_plane = (size_t)kPageTok * kKvHeads * kHeadDim;
    const size_t g_sc_page = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads;
    const size_t g_sc_plane = (size_t)kPageTok * kKvHeads;
    if (!is_global) {
        size_t b_off = (size_t)slot * swa_slot_stride_bytes + (size_t)swa_layer_idx * swa_layer_bytes;
        size_t plane_bytes = (size_t)kSwaWin * kKvHeads * kHeadDim * bpe;
        k_base += b_off;
        v_base += b_off + plane_bytes;
        k_sc_base = ((size_t)slot * kSwaLayers + swa_layer_idx) * 2 * kSwaWin * kKvHeads;
        v_sc_base = k_sc_base + kSwaWin * kKvHeads;
    }

    const int stage_t0 = (b_slots && b_pos && verify_row_stride > 0) ? ((blk_t0 / verify_row_stride) * verify_row_stride) : 0;
    const int stage_pos0 = (b_slots && b_pos) ? b_pos[stage_t0] : (args ? args->pos : pos0_fixed);
    for (int pb = s_begin; pb < s_end; pb += TILE_KV) {
        const int cnt = min(TILE_KV, s_end - pb);
        for (int idx = threadIdx.x; idx < cnt * 32; idx += 128) {
            int j = idx >> 5;
            int ln = idx & 31;
            int p = pb + j;
            int dd = ln * 4;
            size_t k_off, v_off, ks_off, vs_off;
            const bool use_st = (!is_global && swa_stage_kv && p >= stage_pos0);
            const uint8_t* kp_src = use_st ? reinterpret_cast<const uint8_t*>(swa_stage_kv) : k_base;
            const uint8_t* vp_src = use_st ? reinterpret_cast<const uint8_t*>(swa_stage_kv) : v_base;
            const float* sc_src = use_st ? swa_stage_sc : kv_scales;
            if (use_st) {
                const size_t sr = (size_t)(swa_stage_base + stage_t0 + (p - stage_pos0));
                k_off = (sr * 2 * kKvHeads + kvh) * kHeadDim + dd;
                v_off = k_off + kKvHeads * kHeadDim;
                ks_off = (sr * 2) * kKvHeads + kvh;
                vs_off = ks_off + kKvHeads;
            } else if (!is_global) {
                const size_t ti = (size_t)(p & (kSwaWin - 1));
                k_off = (ti * kKvHeads + kvh) * kHeadDim + dd;
                v_off = k_off;
                ks_off = k_sc_base + ti * kKvHeads + kvh;
                vs_off = v_sc_base + ti * kKvHeads + kvh;
            } else {
                const size_t lp = (size_t)p / (size_t)kPageTok;
                const size_t pg = page_table ? (size_t)__ldg(page_table + (size_t)slot * max_logical_pages + lp) : lp;
                const size_t ti = (size_t)p % (size_t)kPageTok;
                k_off = pg * g_page_elems + ((size_t)global_layer_idx * 2) * g_layer_plane + (ti * kKvHeads + kvh) * kHeadDim + dd;
                v_off = k_off + g_layer_plane;
                ks_off = pg * g_sc_page + ((size_t)global_layer_idx * 2) * g_sc_plane + ti * kKvHeads + kvh;
                vs_off = ks_off + g_sc_plane;
            }
            if (kv_bf16) {
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(kp_src) + (k_off >> 1);
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(vp_src) + (v_off >> 1);
                float2 ka = __bfloat1622float2(kp[0]), kb = __bfloat1622float2(kp[1]);
                float2 va = __bfloat1622float2(vp[0]), vb = __bfloat1622float2(vp[1]);
                s_k[j][dd + 0] = __float2half_rn(ka.x); s_k[j][dd + 1] = __float2half_rn(ka.y);
                s_k[j][dd + 2] = __float2half_rn(kb.x); s_k[j][dd + 3] = __float2half_rn(kb.y);
                s_v[j][dd + 0] = __float2half_rn(va.x); s_v[j][dd + 1] = __float2half_rn(va.y);
                s_v[j][dd + 2] = __float2half_rn(vb.x); s_v[j][dd + 3] = __float2half_rn(vb.y);
            } else {
                const uint32_t kpk = *reinterpret_cast<const uint32_t*>(kp_src + k_off);
                const uint32_t vpk = *reinterpret_cast<const uint32_t*>(vp_src + v_off);
                const float ksc = sc_src[ks_off];
                const float vsc = sc_src[vs_off];
                float2 k01 = unpack_fp8x2_f2(static_cast<uint16_t>(kpk));
                float2 k23 = unpack_fp8x2_f2(static_cast<uint16_t>(kpk >> 16));
                float2 v01 = unpack_fp8x2_f2(static_cast<uint16_t>(vpk));
                float2 v23 = unpack_fp8x2_f2(static_cast<uint16_t>(vpk >> 16));
                s_k[j][dd + 0] = __float2half_rn(k01.x * ksc); s_k[j][dd + 1] = __float2half_rn(k01.y * ksc);
                s_k[j][dd + 2] = __float2half_rn(k23.x * ksc); s_k[j][dd + 3] = __float2half_rn(k23.y * ksc);
                s_v[j][dd + 0] = __float2half_rn(v01.x * vsc); s_v[j][dd + 1] = __float2half_rn(v01.y * vsc);
                s_v[j][dd + 2] = __float2half_rn(v23.x * vsc); s_v[j][dd + 3] = __float2half_rn(v23.y * vsc);
            }
        }
        __syncthreads();
        if (valid_t && pb <= cur_pos && pb + cnt > win_t) {
            float sc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) { sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f; }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int n_col = min(nt * 8 + gid, cnt - 1);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    int k_c0 = ks * 16 + tid * 2;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[n_col][k_c0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[n_col][k_c0 + 8]);
                    mma_m16n8k16_f32_f16(
                        sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0, b1,
                        sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
                }
            }
            float rm0 = -1e30f, rm1 = -1e30f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int col0 = pb + nt * 8 + tid * 2;
                int col1 = col0 + 1;
                bool ok0 = (col0 >= win_t && col0 < pb + cnt && col0 <= cur_pos);
                bool ok1 = (col1 >= win_t && col1 < pb + cnt && col1 <= cur_pos);
                sc[nt][0] = ok0 ? (sc[nt][0] * kAttnScaleLog2e) : -1e30f;
                sc[nt][1] = ok1 ? (sc[nt][1] * kAttnScaleLog2e) : -1e30f;
                sc[nt][2] = ok0 ? (sc[nt][2] * kAttnScaleLog2e) : -1e30f;
                sc[nt][3] = ok1 ? (sc[nt][3] * kAttnScaleLog2e) : -1e30f;
                rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
            float a0 = (m0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
            float a1 = (m1 > -1e29f) ? exp2f(m1 - mn1) : 0.0f;
            float rl0 = 0.0f, rl1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] = (sc[nt][0] > -1e29f) ? exp2f(sc[nt][0] - mn0) : 0.0f;
                sc[nt][1] = (sc[nt][1] > -1e29f) ? exp2f(sc[nt][1] - mn0) : 0.0f;
                sc[nt][2] = (sc[nt][2] > -1e29f) ? exp2f(sc[nt][2] - mn1) : 0.0f;
                sc[nt][3] = (sc[nt][3] > -1e29f) ? exp2f(sc[nt][3] - mn1) : 0.0f;
                rl0 += sc[nt][0] + sc[nt][1];
                rl1 += sc[nt][2] + sc[nt][3];
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1); rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1); rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            l0 = l0 * a0 + rl0; l1 = l1 * a1 + rl1;
            m0 = mn0; m1 = mn1;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
                o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t pf0 = pack_h2_f32(sc[ks * 2][0], sc[ks * 2][1]);
                uint32_t pf1 = pack_h2_f32(sc[ks * 2][2], sc[ks * 2][3]);
                uint32_t pf2 = pack_h2_f32(sc[ks * 2 + 1][0], sc[ks * 2 + 1][1]);
                uint32_t pf3 = pack_h2_f32(sc[ks * 2 + 1][2], sc[ks * 2 + 1][3]);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int d_col = dt * 8 + gid;
                    int r0 = ks * 16 + tid * 2;
                    int r1 = r0 + 8;
                    float va = (r0 < cnt) ? __half2float(s_v[r0][d_col]) : 0.0f;
                    float vb = (r0 + 1 < cnt) ? __half2float(s_v[r0 + 1][d_col]) : 0.0f;
                    float vc = (r1 < cnt) ? __half2float(s_v[r1][d_col]) : 0.0f;
                    float vd = (r1 + 1 < cnt) ? __half2float(s_v[r1 + 1][d_col]) : 0.0f;
                    uint32_t bv0 = pack_h2_f32(va, vb);
                    uint32_t bv1 = pack_h2_f32(vc, vd);
                    mma_m16n8k16_f32_f16(
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                        pf0, pf1, pf2, pf3, bv0, bv1,
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                }
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        size_t stat0 = ((size_t)t * kQHeads + gh0) * n_splits + sp;
        size_t stat1 = ((size_t)t * kQHeads + gh1) * n_splits + sp;
        if (tid == 0) {
            partial_m[stat0] = m0; partial_l[stat0] = l0;
            partial_m[stat1] = m1; partial_l[stat1] = l1;
        }
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d_col0 = dt * 8 + tid * 2;
            *reinterpret_cast<float2*>(partial_o + stat0 * kHeadDim + d_col0) = make_float2(o_acc[dt][0], o_acc[dt][1]);
            *reinterpret_cast<float2*>(partial_o + stat1 * kHeadDim + d_col0) = make_float2(o_acc[dt][2], o_acc[dt][3]);
        }
    }
    pdl_launch_dependents();
}

__global__ __launch_bounds__(128, 3) void mg5090_attn_prefill_gqa16_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_pool,
    const float* __restrict__ kv_scales,
    const int32_t* __restrict__ page_table,
    int max_logical_pages,
    const __nv_bfloat16* __restrict__ qkvg,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_swz,
    float act_s2,
    int n_tok,
    int pos0,
    int slot,
    int is_global,
    int kv_bf16,
    int swa_layer_idx,
    int global_layer_idx,
    size_t swa_slot_stride_bytes,
    size_t swa_layer_bytes,
    const void* __restrict__ swa_stage_kv = nullptr,
    const float* __restrict__ swa_stage_sc = nullptr,
    int swa_stage_base = 0) {
    pdl_wait_prior();
    constexpr int TILE_Q = 4;
    constexpr int TILE_KV = 32;
    constexpr int STR = 136;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int t = blockIdx.x * TILE_Q + wid;
    const int kvh = blockIdx.y;
    const int q_start = kvh * 16;
    const bool valid_t = (t < n_tok);
    const int cur_pos = valid_t ? (pos0 + t) : (pos0 + n_tok - 1);
    const int blk_t0 = blockIdx.x * TILE_Q;
    const int blk_t1 = min(n_tok - 1, blk_t0 + TILE_Q - 1);
    const int blk_pos_min = pos0 + blk_t0;
    const int blk_pos_max = pos0 + blk_t1;
    const int win_min = is_global ? 0 : max(0, blk_pos_min - kSwaWin + 1);
    const int win_t = is_global ? 0 : max(0, cur_pos - kSwaWin + 1);

    uint32_t q_frag[8][4];
    if (valid_t) {
        const __nv_bfloat16* qb = q + (size_t)t * kQDim + q_start * kHeadDim;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int c0 = ks * 16 + tid * 2;
            int c1 = c0 + 8;
            int r0 = gid, r1 = gid + 8;
            float2 a00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r0 * 128 + c0));
            float2 a10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r1 * 128 + c0));
            float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r0 * 128 + c1));
            float2 a11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb + r1 * 128 + c1));
            q_frag[ks][0] = pack_h2_f32(a00.x, a00.y);
            q_frag[ks][1] = pack_h2_f32(a10.x, a10.y);
            q_frag[ks][2] = pack_h2_f32(a01.x, a01.y);
            q_frag[ks][3] = pack_h2_f32(a11.x, a11.y);
        }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    __shared__ __align__(16) __half s_k[TILE_KV][STR];
    __shared__ __align__(16) __half s_v[TILE_KV][STR];

    const uint8_t* k_base = reinterpret_cast<const uint8_t*>(kv_pool);
    const uint8_t* v_base = k_base;
    const size_t bpe = kv_bf16 ? 2 : 1;
    size_t k_sc_base = 0, v_sc_base = 0;
    const size_t g_page_elems = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads * kHeadDim;
    const size_t g_layer_plane = (size_t)kPageTok * kKvHeads * kHeadDim;
    const size_t g_sc_page = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads;
    const size_t g_sc_plane = (size_t)kPageTok * kKvHeads;
    if (!is_global) {
        size_t b_off = (size_t)slot * swa_slot_stride_bytes + (size_t)swa_layer_idx * swa_layer_bytes;
        size_t plane_bytes = (size_t)kSwaWin * kKvHeads * kHeadDim * bpe;
        k_base += b_off;
        v_base += b_off + plane_bytes;
        k_sc_base = ((size_t)slot * kSwaLayers + swa_layer_idx) * 2 * kSwaWin * kKvHeads;
        v_sc_base = k_sc_base + kSwaWin * kKvHeads;
    }

    for (int pb = win_min; pb <= blk_pos_max; pb += TILE_KV) {
        const int cnt = min(TILE_KV, blk_pos_max - pb + 1);
        for (int idx = threadIdx.x; idx < cnt * 32; idx += 128) {
            int j = idx >> 5;
            int ln = idx & 31;
            int p = pb + j;
            int dd = ln * 4;
            size_t k_off, v_off, ks_off, vs_off;
            const bool use_st = (!is_global && swa_stage_kv && p >= pos0);
            const uint8_t* kp_src = use_st ? reinterpret_cast<const uint8_t*>(swa_stage_kv) : k_base;
            const uint8_t* vp_src = use_st ? reinterpret_cast<const uint8_t*>(swa_stage_kv) : v_base;
            const float* sc_src = use_st ? swa_stage_sc : kv_scales;
            if (use_st) {
                const size_t sr = (size_t)(swa_stage_base + (p - pos0));
                k_off = (sr * 2 * kKvHeads + kvh) * kHeadDim + dd;
                v_off = k_off + kKvHeads * kHeadDim;
                ks_off = (sr * 2) * kKvHeads + kvh;
                vs_off = ks_off + kKvHeads;
            } else if (!is_global) {
                const size_t ti = (size_t)(p & (kSwaWin - 1));
                k_off = (ti * kKvHeads + kvh) * kHeadDim + dd;
                v_off = k_off;
                ks_off = k_sc_base + ti * kKvHeads + kvh;
                vs_off = v_sc_base + ti * kKvHeads + kvh;
            } else {
                const size_t lp = (size_t)p / (size_t)kPageTok;
                const size_t pg = page_table ? (size_t)__ldg(page_table + (size_t)slot * max_logical_pages + lp) : lp;
                const size_t ti = (size_t)p % (size_t)kPageTok;
                k_off = pg * g_page_elems + ((size_t)global_layer_idx * 2) * g_layer_plane + (ti * kKvHeads + kvh) * kHeadDim + dd;
                v_off = k_off + g_layer_plane;
                ks_off = pg * g_sc_page + ((size_t)global_layer_idx * 2) * g_sc_plane + ti * kKvHeads + kvh;
                vs_off = ks_off + g_sc_plane;
            }
            if (kv_bf16) {
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(kp_src) + (k_off >> 1);
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(vp_src) + (v_off >> 1);
                float2 ka = __bfloat1622float2(kp[0]), kb = __bfloat1622float2(kp[1]);
                float2 va = __bfloat1622float2(vp[0]), vb = __bfloat1622float2(vp[1]);
                s_k[j][dd + 0] = __float2half_rn(ka.x); s_k[j][dd + 1] = __float2half_rn(ka.y);
                s_k[j][dd + 2] = __float2half_rn(kb.x); s_k[j][dd + 3] = __float2half_rn(kb.y);
                s_v[j][dd + 0] = __float2half_rn(va.x); s_v[j][dd + 1] = __float2half_rn(va.y);
                s_v[j][dd + 2] = __float2half_rn(vb.x); s_v[j][dd + 3] = __float2half_rn(vb.y);
            } else {
                const uint32_t kpk = *reinterpret_cast<const uint32_t*>(kp_src + k_off);
                const uint32_t vpk = *reinterpret_cast<const uint32_t*>(vp_src + v_off);
                const float ksc = sc_src[ks_off];
                const float vsc = sc_src[vs_off];
                float2 k01 = unpack_fp8x2_f2(static_cast<uint16_t>(kpk));
                float2 k23 = unpack_fp8x2_f2(static_cast<uint16_t>(kpk >> 16));
                float2 v01 = unpack_fp8x2_f2(static_cast<uint16_t>(vpk));
                float2 v23 = unpack_fp8x2_f2(static_cast<uint16_t>(vpk >> 16));
                s_k[j][dd + 0] = __float2half_rn(k01.x * ksc); s_k[j][dd + 1] = __float2half_rn(k01.y * ksc);
                s_k[j][dd + 2] = __float2half_rn(k23.x * ksc); s_k[j][dd + 3] = __float2half_rn(k23.y * ksc);
                s_v[j][dd + 0] = __float2half_rn(v01.x * vsc); s_v[j][dd + 1] = __float2half_rn(v01.y * vsc);
                s_v[j][dd + 2] = __float2half_rn(v23.x * vsc); s_v[j][dd + 3] = __float2half_rn(v23.y * vsc);
            }
        }
        __syncthreads();
        if (valid_t && pb <= cur_pos && pb + cnt > win_t) {
            float sc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) { sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f; }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int n_col = min(nt * 8 + gid, cnt - 1);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    int k_c0 = ks * 16 + tid * 2;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[n_col][k_c0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[n_col][k_c0 + 8]);
                    mma_m16n8k16_f32_f16(
                        sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0, b1,
                        sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
                }
            }
            float rm0 = -1e30f, rm1 = -1e30f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int col0 = pb + nt * 8 + tid * 2;
                int col1 = col0 + 1;
                bool ok0 = (col0 >= win_t && col0 < pb + cnt && col0 <= cur_pos);
                bool ok1 = (col1 >= win_t && col1 < pb + cnt && col1 <= cur_pos);
                sc[nt][0] = ok0 ? (sc[nt][0] * kAttnScaleLog2e) : -1e30f;
                sc[nt][1] = ok1 ? (sc[nt][1] * kAttnScaleLog2e) : -1e30f;
                sc[nt][2] = ok0 ? (sc[nt][2] * kAttnScaleLog2e) : -1e30f;
                sc[nt][3] = ok1 ? (sc[nt][3] * kAttnScaleLog2e) : -1e30f;
                rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
            float a0 = exp2f(m0 - mn0), a1 = exp2f(m1 - mn1);
            float rl0 = 0.0f, rl1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] = (sc[nt][0] > -1e29f) ? exp2f(sc[nt][0] - mn0) : 0.0f;
                sc[nt][1] = (sc[nt][1] > -1e29f) ? exp2f(sc[nt][1] - mn0) : 0.0f;
                sc[nt][2] = (sc[nt][2] > -1e29f) ? exp2f(sc[nt][2] - mn1) : 0.0f;
                sc[nt][3] = (sc[nt][3] > -1e29f) ? exp2f(sc[nt][3] - mn1) : 0.0f;
                rl0 += sc[nt][0] + sc[nt][1];
                rl1 += sc[nt][2] + sc[nt][3];
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1); rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1); rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            l0 = l0 * a0 + rl0; l1 = l1 * a1 + rl1;
            m0 = mn0; m1 = mn1;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
                o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t pf0 = pack_h2_f32(sc[ks * 2][0], sc[ks * 2][1]);
                uint32_t pf1 = pack_h2_f32(sc[ks * 2][2], sc[ks * 2][3]);
                uint32_t pf2 = pack_h2_f32(sc[ks * 2 + 1][0], sc[ks * 2 + 1][1]);
                uint32_t pf3 = pack_h2_f32(sc[ks * 2 + 1][2], sc[ks * 2 + 1][3]);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int d_col = dt * 8 + gid;
                    int r0 = ks * 16 + tid * 2;
                    int r1 = r0 + 8;
                    float va = (r0 < cnt) ? __half2float(s_v[r0][d_col]) : 0.0f;
                    float vb = (r0 + 1 < cnt) ? __half2float(s_v[r0 + 1][d_col]) : 0.0f;
                    float vc = (r1 < cnt) ? __half2float(s_v[r1][d_col]) : 0.0f;
                    float vd = (r1 + 1 < cnt) ? __half2float(s_v[r1 + 1][d_col]) : 0.0f;
                    uint32_t bv0 = pack_h2_f32(va, vb);
                    uint32_t bv1 = pack_h2_f32(vc, vd);
                    mma_m16n8k16_f32_f16(
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                        pf0, pf1, pf2, pf3, bv0, bv1,
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                }
            }
        }
        __syncthreads();
    }

    if (!valid_t) { pdl_launch_dependents(); return; }
    const float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int gh0 = q_start + gid;
    const int gh1 = q_start + gid + 8;
    const __nv_bfloat16* gb0 = qkvg + (size_t)t * kQkvgDim + kQDim + 2 * kKvDim + gh0 * kHeadDim;
    const __nv_bfloat16* gb1 = qkvg + (size_t)t * kQkvgDim + kQDim + 2 * kKvDim + gh1 * kHeadDim;
    const int kp_div4_q = align_up_i(kQDim >> 4, 4) >> 2;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int d0 = g * 16 + tid * 2;
        int d1 = d0 + 8;
        float2 ga0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb0 + d0));
        float2 ga1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb0 + d1));
        float2 gb0v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb1 + d0));
        float2 gb1v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb1 + d1));
        float x00 = o_acc[g * 2][0] * il0 * sigmoid_f32(ga0.x);
        float x01 = o_acc[g * 2][1] * il0 * sigmoid_f32(ga0.y);
        float x10 = o_acc[g * 2 + 1][0] * il0 * sigmoid_f32(ga1.x);
        float x11 = o_acc[g * 2 + 1][1] * il0 * sigmoid_f32(ga1.y);
        float y00 = o_acc[g * 2][2] * il1 * sigmoid_f32(gb0v.x);
        float y01 = o_acc[g * 2][3] * il1 * sigmoid_f32(gb0v.y);
        float y10 = o_acc[g * 2 + 1][2] * il1 * sigmoid_f32(gb1v.x);
        float y11 = o_acc[g * 2 + 1][3] * il1 * sigmoid_f32(gb1v.y);
        if (act_fp4) {
            float am0 = fmaxf(fmaxf(fabsf(x00), fabsf(x01)), fmaxf(fabsf(x10), fabsf(x11)));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
            float sf0 = (am0 > 0.0f) ? fminf(fmaxf(am0 / (6.0f * act_s2), 1.0f / 512.0f), 448.0f) : 0.0f;
            uint8_t sb0 = __nv_fp8_e4m3(sf0).__x;
            float iq0 = (fp8_e4m3_to_f32_dev(sb0) * act_s2 > 1e-12f) ? (1.0f / (fp8_e4m3_to_f32_dev(sb0) * act_s2)) : 0.0f;
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh0 * 64 + g * 8 + tid] = pack_e2m1x2_rn(x00 * iq0, x01 * iq0);
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh0 * 64 + g * 8 + 4 + tid] = pack_e2m1x2_rn(x10 * iq0, x11 * iq0);
            if (tid == 0) act_swz[swz_128x4_index(t, gh0 * 8 + g, kp_div4_q)] = sb0;

            float am1 = fmaxf(fmaxf(fabsf(y00), fabsf(y01)), fmaxf(fabsf(y10), fabsf(y11)));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
            float sf1 = (am1 > 0.0f) ? fminf(fmaxf(am1 / (6.0f * act_s2), 1.0f / 512.0f), 448.0f) : 0.0f;
            uint8_t sb1 = __nv_fp8_e4m3(sf1).__x;
            float iq1 = (fp8_e4m3_to_f32_dev(sb1) * act_s2 > 1e-12f) ? (1.0f / (fp8_e4m3_to_f32_dev(sb1) * act_s2)) : 0.0f;
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh1 * 64 + g * 8 + tid] = pack_e2m1x2_rn(y00 * iq1, y01 * iq1);
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh1 * 64 + g * 8 + 4 + tid] = pack_e2m1x2_rn(y10 * iq1, y11 * iq1);
            if (tid == 0) act_swz[swz_128x4_index(t, gh1 * 8 + g, kp_div4_q)] = sb1;
        } else {
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh0 * kHeadDim + d0) = __floats2bfloat162_rn(x00, x01);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh0 * kHeadDim + d1) = __floats2bfloat162_rn(x10, x11);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh1 * kHeadDim + d0) = __floats2bfloat162_rn(y00, y01);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh1 * kHeadDim + d1) = __floats2bfloat162_rn(y10, y11);
        }
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ int svt_swz_col(int g, int w, int c, int j_grp) {
    return ((g * 4 + c) ^ (j_grp << 3) ^ ((w & 1) << 2)) & 31;
}

template <int NWARPS>
__global__ __launch_bounds__(NWARPS * 32, (NWARPS == 16) ? 1 : 2) void mg5090_attn_prefill_gqa16_tc_wide_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_pool,
    const float* __restrict__ kv_scales,
    const int32_t* __restrict__ page_table,
    int max_logical_pages,
    const __nv_bfloat16* __restrict__ qkvg,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_swz,
    float act_s2,
    int n_tok,
    int pos0,
    int slot,
    int is_global,
    int kv_bf16,
    int swa_layer_idx,
    int global_layer_idx,
    size_t swa_slot_stride_bytes,
    size_t swa_layer_bytes,
    const void* __restrict__ swa_stage_kv = nullptr,
    const float* __restrict__ swa_stage_sc = nullptr,
    int swa_stage_base = 0) {
    pdl_wait_prior();
    constexpr int TILE_Q = NWARPS;
    constexpr int BLOCK_THR = NWARPS * 32;
    constexpr int TILE_KV = 64;
    constexpr int STR_K = 136;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int t = blockIdx.x * TILE_Q + wid;
    const int kvh = blockIdx.y;
    const int q_start = kvh * 16;
    const bool valid_t = (t < n_tok);
    const int cur_pos = valid_t ? (pos0 + t) : (pos0 + n_tok - 1);
    const int blk_t0 = blockIdx.x * TILE_Q;
    const int blk_t1 = min(n_tok - 1, blk_t0 + TILE_Q - 1);
    const int blk_pos_min = pos0 + blk_t0;
    const int blk_pos_max = pos0 + blk_t1;
    const int win_min = is_global ? 0 : max(0, blk_pos_min - kSwaWin + 1);
    const int win_t = is_global ? 0 : max(0, cur_pos - kSwaWin + 1);

    extern __shared__ __align__(16) uint4 s_q_dyn[];
    __shared__ __align__(16) __half s_k[TILE_KV][STR_K];
    __shared__ __align__(16) uint32_t s_v_t[TILE_KV / 2][4][32];
    __shared__ struct {
        const uint8_t* k_base;
        const float* ks_base;
        const int32_t* pt_row;
        const uint8_t* st_kv;
        size_t v_delta;
        size_t sc_delta;
        size_t bpe;
    } s_meta_w;

    if (threadIdx.x == 0) {
        constexpr size_t g_layer_plane = (size_t)kPageTok * kKvHeads * kHeadDim;
        constexpr size_t g_sc_plane = (size_t)kPageTok * kKvHeads;
        const size_t bpe_l = kv_bf16 ? 2u : 1u;
        s_meta_w.bpe = bpe_l;
        s_meta_w.k_base = is_global
            ? (reinterpret_cast<const uint8_t*>(kv_pool) + (((size_t)global_layer_idx * 2) * g_layer_plane) * bpe_l)
            : (reinterpret_cast<const uint8_t*>(kv_pool) + (size_t)slot * swa_slot_stride_bytes + (size_t)swa_layer_idx * swa_layer_bytes);
        s_meta_w.v_delta = is_global ? (g_layer_plane * bpe_l) : ((size_t)kSwaWin * kKvHeads * kHeadDim * bpe_l);
        s_meta_w.ks_base = is_global
            ? (kv_scales + ((size_t)global_layer_idx * 2) * g_sc_plane)
            : (kv_scales + ((size_t)slot * kSwaLayers + swa_layer_idx) * 2 * kSwaWin * kKvHeads);
        s_meta_w.sc_delta = is_global ? g_sc_plane : (size_t)(kSwaWin * kKvHeads);
        s_meta_w.pt_row = (is_global && page_table) ? (page_table + (size_t)slot * max_logical_pages) : nullptr;
        s_meta_w.st_kv = reinterpret_cast<const uint8_t*>(swa_stage_kv);
    }

    if constexpr (NWARPS == 16) {
        if (valid_t) {
            const __nv_bfloat16* qb = q + (size_t)t * kQDim + q_start * kHeadDim;
            const int r0 = gid, r1 = gid + 8;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int c0 = ks * 16 + tid * 2;
                int c1 = c0 + 8;
                float2 a00 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qb + r0 * 128 + c0)));
                float2 a10 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qb + r1 * 128 + c0)));
                float2 a01 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qb + r0 * 128 + c1)));
                float2 a11 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qb + r1 * 128 + c1)));
                s_q_dyn[(wid * 8 + ks) * 32 + lane] = make_uint4(
                    pack_h2_f32(a00.x, a00.y), pack_h2_f32(a10.x, a10.y),
                    pack_h2_f32(a01.x, a01.y), pack_h2_f32(a11.x, a11.y));
            }
        }
    }
    __syncthreads();

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    constexpr size_t g_page_elems = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads * kHeadDim;
    constexpr size_t g_sc_page = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads;

    for (int pb = win_min; pb <= blk_pos_max; pb += TILE_KV) {
        const int cnt = min(TILE_KV, blk_pos_max - pb + 1);
        const size_t bpe = s_meta_w.bpe;
        const uint8_t* k_base = s_meta_w.k_base;
        const size_t v_delta = s_meta_w.v_delta;
        const float* ks_base = s_meta_w.ks_base;
        const size_t sc_delta = s_meta_w.sc_delta;
        const int32_t* pt_row = s_meta_w.pt_row;
        const uint8_t* st_kv = s_meta_w.st_kv;
        size_t pg = 0;
        if (is_global) {
            const int lp = pb >> 6;
            pg = pt_row ? (size_t)__ldg(pt_row + lp) : (size_t)lp;
        }
        const uint8_t* g_kp = k_base + pg * g_page_elems * bpe;
        const float* g_ksp = ks_base + pg * g_sc_page;
        for (int idx = threadIdx.x; idx < TILE_KV * 8; idx += BLOCK_THR) {
            int j = idx >> 3;
            int g = idx & 7;
            int dd = g << 4;
            int j_pair = j >> 1;
            int j_lo = j & 1;
            const bool valid_j = (j < cnt);
            const uint8_t* kp_row = nullptr;
            const uint8_t* vp_row = nullptr;
            float ksc = 1.0f, vsc = 1.0f;
            if (valid_j) {
                if (is_global) {
                    const size_t off = (((size_t)j * kKvHeads + kvh) * kHeadDim + dd) * bpe;
                    kp_row = g_kp + off;
                    vp_row = kp_row + v_delta;
                    if (!kv_bf16) {
                        const size_t so = (size_t)j * kKvHeads + kvh;
                        ksc = __ldg(g_ksp + so);
                        vsc = __ldg(g_ksp + so + sc_delta);
                    }
                } else {
                    int p = pb + j;
                    if (st_kv && p >= pos0) {
                        const size_t sr = (size_t)(swa_stage_base + (p - pos0));
                        kp_row = st_kv + (((sr * 2 * kKvHeads + kvh) * kHeadDim + dd) * bpe);
                        vp_row = kp_row + (size_t)kKvHeads * kHeadDim * bpe;
                        if (!kv_bf16) {
                            const size_t so = sr * 2 * kKvHeads + kvh;
                            ksc = __ldg(swa_stage_sc + so);
                            vsc = __ldg(swa_stage_sc + so + kKvHeads);
                        }
                    } else {
                        const size_t ti = (size_t)(p & (kSwaWin - 1));
                        kp_row = k_base + (((ti * kKvHeads + kvh) * kHeadDim + dd) * bpe);
                        vp_row = kp_row + v_delta;
                        if (!kv_bf16) {
                            const size_t so = ti * kKvHeads + kvh;
                            ksc = __ldg(ks_base + so);
                            vsc = __ldg(ks_base + so + sc_delta);
                        }
                    }
                }
            }
            #pragma unroll 1
            for (int w = 0; w < 4; ++w) {
                uint32_t vlo = 0u, vhi = 0u;
                if (valid_j) {
                    int db = dd + w * 4;
                    if (kv_bf16) {
                        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(kp_row) + w * 2;
                        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(vp_row) + w * 2;
                        float2 ka = __bfloat1622float2(kp[0]);
                        float2 kb = __bfloat1622float2(kp[1]);
                        float2 va = __bfloat1622float2(vp[0]);
                        float2 vb = __bfloat1622float2(vp[1]);
                        *reinterpret_cast<uint32_t*>(&s_k[j][db + 0]) = pack_h2_f32(ka.x, ka.y);
                        *reinterpret_cast<uint32_t*>(&s_k[j][db + 2]) = pack_h2_f32(kb.x, kb.y);
                        vlo = pack_h2_f32(va.x, va.y);
                        vhi = pack_h2_f32(vb.x, vb.y);
                    } else {
                        uint32_t kww = *reinterpret_cast<const uint32_t*>(kp_row + w * 4);
                        uint32_t vww = *reinterpret_cast<const uint32_t*>(vp_row + w * 4);
                        float2 k01 = unpack_fp8x2_f2(static_cast<uint16_t>(kww));
                        float2 k23 = unpack_fp8x2_f2(static_cast<uint16_t>(kww >> 16));
                        float2 v01 = unpack_fp8x2_f2(static_cast<uint16_t>(vww));
                        float2 v23 = unpack_fp8x2_f2(static_cast<uint16_t>(vww >> 16));
                        *reinterpret_cast<uint32_t*>(&s_k[j][db + 0]) = pack_h2_f32(k01.x * ksc, k01.y * ksc);
                        *reinterpret_cast<uint32_t*>(&s_k[j][db + 2]) = pack_h2_f32(k23.x * ksc, k23.y * ksc);
                        vlo = pack_h2_f32(v01.x * vsc, v01.y * vsc);
                        vhi = pack_h2_f32(v23.x * vsc, v23.y * vsc);
                    }
                }
                uint32_t p0 = __shfl_xor_sync(0xffffffffu, vlo, 8);
                uint32_t p1 = __shfl_xor_sync(0xffffffffu, vhi, 8);
                uint32_t pk01 = j_lo ? __byte_perm(p0, vlo, 0x7632u) : __byte_perm(vlo, p0, 0x5410u);
                uint32_t pk23 = j_lo ? __byte_perm(p1, vhi, 0x7632u) : __byte_perm(vhi, p1, 0x5410u);
                s_v_t[j_pair][w][svt_swz_col(g, w, j_lo, j_pair)] = pk01;
                s_v_t[j_pair][w][svt_swz_col(g, w, j_lo + 2, j_pair)] = pk23;
            }
        }
        __syncthreads();
        if (valid_t) {
            #pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int pb_s = pb + sub * 32;
                const int cnt_s = min(32, cnt - sub * 32);
                if (cnt_s > 0 && pb_s <= cur_pos && pb_s + cnt_s > win_t) {
                    const bool full_sub = (cnt_s == 32 && pb_s >= win_t && pb_s + 32 <= cur_pos);
                    float sc[4][4];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) { sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f; }
                    #pragma unroll 1
                    for (int ks = 0; ks < 8; ++ks) {
                        int c0 = ks * 16 + tid * 2;
                        int c1 = c0 + 8;
                        uint32_t qf0, qf1, qf2, qf3;
                        if constexpr (NWARPS == 16) {
                            uint4 qv = s_q_dyn[(wid * 8 + ks) * 32 + lane];
                            qf0 = qv.x; qf1 = qv.y; qf2 = qv.z; qf3 = qv.w;
                        } else {
                            const __nv_bfloat16* qb = q + (size_t)t * kQDim + q_start * kHeadDim;
                            int r0 = gid, r1 = gid + 8;
                            float2 a00 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qb + r0 * 128 + c0)));
                            float2 a10 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qb + r1 * 128 + c0)));
                            float2 a01 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qb + r0 * 128 + c1)));
                            float2 a11 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qb + r1 * 128 + c1)));
                            qf0 = pack_h2_f32(a00.x, a00.y);
                            qf1 = pack_h2_f32(a10.x, a10.y);
                            qf2 = pack_h2_f32(a01.x, a01.y);
                            qf3 = pack_h2_f32(a11.x, a11.y);
                        }
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            int n_col = sub * 32 + (full_sub ? (nt * 8 + gid) : min(nt * 8 + gid, cnt_s - 1));
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[n_col][c0]);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[n_col][c1]);
                            mma_m16n8k16_f32_f16(
                                sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                                qf0, qf1, qf2, qf3,
                                b0, b1,
                                sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
                        }
                    }
                    float rm0 = -1e30f, rm1 = -1e30f;
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (full_sub) {
                            sc[nt][0] *= kAttnScaleLog2e;
                            sc[nt][1] *= kAttnScaleLog2e;
                            sc[nt][2] *= kAttnScaleLog2e;
                            sc[nt][3] *= kAttnScaleLog2e;
                        } else {
                            int col0 = pb_s + nt * 8 + tid * 2;
                            int col1 = col0 + 1;
                            bool ok0 = (col0 >= win_t && col0 < pb_s + cnt_s && col0 <= cur_pos);
                            bool ok1 = (col1 >= win_t && col1 < pb_s + cnt_s && col1 <= cur_pos);
                            sc[nt][0] = ok0 ? (sc[nt][0] * kAttnScaleLog2e) : -1e30f;
                            sc[nt][1] = ok1 ? (sc[nt][1] * kAttnScaleLog2e) : -1e30f;
                            sc[nt][2] = ok0 ? (sc[nt][2] * kAttnScaleLog2e) : -1e30f;
                            sc[nt][3] = ok1 ? (sc[nt][3] * kAttnScaleLog2e) : -1e30f;
                        }
                        rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
                        rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
                    }
                    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
                    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
                    const bool chg_m0 = (rm0 > m0);
                    const bool chg_m1 = (rm1 > m1);
                    const float mn0 = chg_m0 ? rm0 : m0;
                    const float mn1 = chg_m1 ? rm1 : m1;
                    const float a0 = chg_m0 ? exp2f(m0 - mn0) : 1.0f;
                    const float a1 = chg_m1 ? exp2f(m1 - mn1) : 1.0f;
                    float rl0 = 0.0f, rl1 = 0.0f;
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        sc[nt][0] = full_sub ? exp2f(sc[nt][0] - mn0) : ((sc[nt][0] > -1e29f) ? exp2f(sc[nt][0] - mn0) : 0.0f);
                        sc[nt][1] = full_sub ? exp2f(sc[nt][1] - mn0) : ((sc[nt][1] > -1e29f) ? exp2f(sc[nt][1] - mn0) : 0.0f);
                        sc[nt][2] = full_sub ? exp2f(sc[nt][2] - mn1) : ((sc[nt][2] > -1e29f) ? exp2f(sc[nt][2] - mn1) : 0.0f);
                        sc[nt][3] = full_sub ? exp2f(sc[nt][3] - mn1) : ((sc[nt][3] > -1e29f) ? exp2f(sc[nt][3] - mn1) : 0.0f);
                        rl0 += sc[nt][0] + sc[nt][1];
                        rl1 += sc[nt][2] + sc[nt][3];
                    }
                    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1); rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
                    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1); rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
                    l0 = chg_m0 ? (l0 * a0 + rl0) : (l0 + rl0);
                    l1 = chg_m1 ? (l1 * a1 + rl1) : (l1 + rl1);
                    m0 = mn0; m1 = mn1;
                    if (__any_sync(0xffffffffu, chg_m0 || chg_m1)) {
                        #pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
                            o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
                        }
                    }
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        uint32_t pf0 = pack_h2_f32(sc[ks * 2][0], sc[ks * 2][1]);
                        uint32_t pf1 = pack_h2_f32(sc[ks * 2][2], sc[ks * 2][3]);
                        uint32_t pf2 = pack_h2_f32(sc[ks * 2 + 1][0], sc[ks * 2 + 1][1]);
                        uint32_t pf3 = pack_h2_f32(sc[ks * 2 + 1][2], sc[ks * 2 + 1][3]);
                        int jp0 = (sub * 32 + ks * 16 + tid * 2) >> 1;
                        int jp1 = jp0 + 4;
                        #pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            int d_col = dt * 8 + gid;
                            int g_r = d_col >> 4;
                            int w_r = (d_col >> 2) & 3;
                            int c_r = d_col & 3;
                            uint32_t bv0 = s_v_t[jp0][w_r][svt_swz_col(g_r, w_r, c_r, jp0)];
                            uint32_t bv1 = s_v_t[jp1][w_r][svt_swz_col(g_r, w_r, c_r, jp1)];
                            mma_m16n8k16_f32_f16(
                                o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                pf0, pf1, pf2, pf3, bv0, bv1,
                                o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!valid_t) { pdl_launch_dependents(); return; }
    const float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int gh0 = q_start + gid;
    const int gh1 = q_start + gid + 8;
    const __nv_bfloat16* gb0 = qkvg + (size_t)t * kQkvgDim + kQDim + 2 * kKvDim + gh0 * kHeadDim;
    const __nv_bfloat16* gb1 = qkvg + (size_t)t * kQkvgDim + kQDim + 2 * kKvDim + gh1 * kHeadDim;
    const int kp_div4_q = align_up_i(kQDim >> 4, 4) >> 2;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int d0 = g * 16 + tid * 2;
        int d1 = d0 + 8;
        float2 ga0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb0 + d0));
        float2 ga1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb0 + d1));
        float2 gb0v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb1 + d0));
        float2 gb1v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb1 + d1));
        float x00 = o_acc[g * 2][0] * il0 * sigmoid_f32(ga0.x);
        float x01 = o_acc[g * 2][1] * il0 * sigmoid_f32(ga0.y);
        float x10 = o_acc[g * 2 + 1][0] * il0 * sigmoid_f32(ga1.x);
        float x11 = o_acc[g * 2 + 1][1] * il0 * sigmoid_f32(ga1.y);
        float y00 = o_acc[g * 2][2] * il1 * sigmoid_f32(gb0v.x);
        float y01 = o_acc[g * 2][3] * il1 * sigmoid_f32(gb0v.y);
        float y10 = o_acc[g * 2 + 1][2] * il1 * sigmoid_f32(gb1v.x);
        float y11 = o_acc[g * 2 + 1][3] * il1 * sigmoid_f32(gb1v.y);
        if (act_fp4) {
            float am0 = fmaxf(fmaxf(fabsf(x00), fabsf(x01)), fmaxf(fabsf(x10), fabsf(x11)));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
            float sf0 = (am0 > 0.0f) ? fminf(fmaxf(am0 / (6.0f * act_s2), 1.0f / 512.0f), 448.0f) : 0.0f;
            uint8_t sb0 = __nv_fp8_e4m3(sf0).__x;
            float iq0 = (fp8_e4m3_to_f32_dev(sb0) * act_s2 > 1e-12f) ? (1.0f / (fp8_e4m3_to_f32_dev(sb0) * act_s2)) : 0.0f;
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh0 * 64 + g * 8 + tid] = pack_e2m1x2_rn(x00 * iq0, x01 * iq0);
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh0 * 64 + g * 8 + 4 + tid] = pack_e2m1x2_rn(x10 * iq0, x11 * iq0);
            if (tid == 0) act_swz[swz_128x4_index(t, gh0 * 8 + g, kp_div4_q)] = sb0;

            float am1 = fmaxf(fmaxf(fabsf(y00), fabsf(y01)), fmaxf(fabsf(y10), fabsf(y11)));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
            float sf1 = (am1 > 0.0f) ? fminf(fmaxf(am1 / (6.0f * act_s2), 1.0f / 512.0f), 448.0f) : 0.0f;
            uint8_t sb1 = __nv_fp8_e4m3(sf1).__x;
            float iq1 = (fp8_e4m3_to_f32_dev(sb1) * act_s2 > 1e-12f) ? (1.0f / (fp8_e4m3_to_f32_dev(sb1) * act_s2)) : 0.0f;
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh1 * 64 + g * 8 + tid] = pack_e2m1x2_rn(y00 * iq1, y01 * iq1);
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh1 * 64 + g * 8 + 4 + tid] = pack_e2m1x2_rn(y10 * iq1, y11 * iq1);
            if (tid == 0) act_swz[swz_128x4_index(t, gh1 * 8 + g, kp_div4_q)] = sb1;
        } else {
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh0 * kHeadDim + d0) = __floats2bfloat162_rn(x00, x01);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh0 * kHeadDim + d1) = __floats2bfloat162_rn(x10, x11);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh1 * kHeadDim + d0) = __floats2bfloat162_rn(y00, y01);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh1 * kHeadDim + d1) = __floats2bfloat162_rn(y10, y11);
        }
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ void mg5090_cp_async_16b_l2_256b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void mg5090_cp_async_4b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<float*>(smem_dst) = __ldg(reinterpret_cast<const float*>(gmem_src));
#endif
}

__device__ __forceinline__ void mg5090_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void mg5090_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

template <int NWARPS>
__global__ __launch_bounds__(NWARPS * 32, (NWARPS == 16) ? 1 : 2) void mg5090_attn_prefill_gqa16_fp8_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_pool,
    const float* __restrict__ kv_scales,
    const int32_t* __restrict__ page_table,
    int max_logical_pages,
    const __nv_bfloat16* __restrict__ qkvg,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_swz,
    float act_s2,
    int n_tok,
    int pos0,
    int slot,
    int is_global,
    int swa_layer_idx,
    int global_layer_idx,
    size_t swa_slot_stride_bytes,
    size_t swa_layer_bytes,
    const void* __restrict__ swa_stage_kv = nullptr,
    const float* __restrict__ swa_stage_sc = nullptr,
    int swa_stage_base = 0) {
    pdl_wait_prior();
    constexpr int TILE_Q = NWARPS;
    constexpr int BLOCK_THR = NWARPS * 32;
    constexpr int TILE_KV = 64;
    constexpr int STR_K = 144;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int t = blockIdx.x * TILE_Q + wid;
    const int kvh = blockIdx.y;
    const int q_start = kvh * 16;
    const bool valid_t = (t < n_tok);
    const int cur_pos = valid_t ? (pos0 + t) : (pos0 + n_tok - 1);
    const int blk_t0 = blockIdx.x * TILE_Q;
    const int blk_t1 = min(n_tok - 1, blk_t0 + TILE_Q - 1);
    const int blk_pos_min = pos0 + blk_t0;
    const int blk_pos_max = pos0 + blk_t1;
    const int win_min = is_global ? 0 : max(0, blk_pos_min - kSwaWin + 1);
    const int win_t = is_global ? 0 : max(0, cur_pos - kSwaWin + 1);

    extern __shared__ __align__(16) uint4 s_q_fp8_dyn[];
    uint32_t q_fp8[4][4];
    __shared__ __align__(16) uint8_t s_k[2][TILE_KV][STR_K];
    __shared__ __align__(16) uint8_t s_v_raw[2][TILE_KV][kHeadDim];
    __shared__ __align__(16) uint32_t s_v_t[TILE_KV / 4][4][32];
    __shared__ float s_k_sc[2][TILE_KV];
    __shared__ float s_v_sc[2][TILE_KV];
    __shared__ struct {
        const uint8_t* k_base;
        const uint8_t* v_base;
        const float* ks_base;
        const int32_t* pt_row;
        const uint8_t* st_kv;
    } s_meta_f;

    float qsc0 = 0.0f, qsc1 = 0.0f;
    if (valid_t) {
        const __nv_bfloat16* qb = q + (size_t)t * kQDim + q_start * kHeadDim;
        const int r0 = gid, r1 = gid + 8;
        uint32_t q_raw[4][8];
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + tid * 4;
            int c1 = c0 + 16;
            uint2 qa0 = __ldg(reinterpret_cast<const uint2*>(qb + r0 * 128 + c0));
            uint2 qa1 = __ldg(reinterpret_cast<const uint2*>(qb + r1 * 128 + c0));
            uint2 qb0 = __ldg(reinterpret_cast<const uint2*>(qb + r0 * 128 + c1));
            uint2 qb1 = __ldg(reinterpret_cast<const uint2*>(qb + r1 * 128 + c1));
            q_raw[ks][0] = qa0.x; q_raw[ks][1] = qa0.y;
            q_raw[ks][2] = qa1.x; q_raw[ks][3] = qa1.y;
            q_raw[ks][4] = qb0.x; q_raw[ks][5] = qb0.y;
            q_raw[ks][6] = qb1.x; q_raw[ks][7] = qb1.y;
            float2 a00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qa0.x));
            float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qa0.y));
            float2 a10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qa1.x));
            float2 a11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qa1.y));
            float2 b00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qb0.x));
            float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qb0.y));
            float2 b10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qb1.x));
            float2 b11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qb1.y));
            am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(a00.x), fabsf(a00.y)), fmaxf(fabsf(a01.x), fabsf(a01.y))));
            am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(b00.x), fabsf(b00.y)), fmaxf(fabsf(b01.x), fabsf(b01.y))));
            am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(a10.x), fabsf(a10.y)), fmaxf(fabsf(a11.x), fabsf(a11.y))));
            am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(b10.x), fabsf(b10.y)), fmaxf(fabsf(b11.x), fabsf(b11.y))));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        qsc0 = (am0 > 0.0f) ? (am0 * (1.0f / 448.0f)) : 0.0f;
        qsc1 = (am1 > 0.0f) ? (am1 * (1.0f / 448.0f)) : 0.0f;
        const float iq0 = (qsc0 > 0.0f) ? (1.0f / qsc0) : 0.0f;
        const float iq1 = (qsc1 > 0.0f) ? (1.0f / qsc1) : 0.0f;
        qsc0 *= kAttnScaleLog2e;
        qsc1 *= kAttnScaleLog2e;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float2 a00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw[ks][0]));
            float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw[ks][1]));
            float2 a10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw[ks][2]));
            float2 a11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw[ks][3]));
            float2 b00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw[ks][4]));
            float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw[ks][5]));
            float2 b10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw[ks][6]));
            float2 b11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw[ks][7]));
            uint32_t q0 = static_cast<uint32_t>(pack_fp8x2_e4m3_rn(a00.x * iq0, a00.y * iq0))
                        | (static_cast<uint32_t>(pack_fp8x2_e4m3_rn(a01.x * iq0, a01.y * iq0)) << 16);
            uint32_t q1 = static_cast<uint32_t>(pack_fp8x2_e4m3_rn(a10.x * iq1, a10.y * iq1))
                        | (static_cast<uint32_t>(pack_fp8x2_e4m3_rn(a11.x * iq1, a11.y * iq1)) << 16);
            uint32_t q2 = static_cast<uint32_t>(pack_fp8x2_e4m3_rn(b00.x * iq0, b00.y * iq0))
                        | (static_cast<uint32_t>(pack_fp8x2_e4m3_rn(b01.x * iq0, b01.y * iq0)) << 16);
            uint32_t q3 = static_cast<uint32_t>(pack_fp8x2_e4m3_rn(b10.x * iq1, b10.y * iq1))
                        | (static_cast<uint32_t>(pack_fp8x2_e4m3_rn(b11.x * iq1, b11.y * iq1)) << 16);
            if constexpr (NWARPS == 16) {
                s_q_fp8_dyn[(wid * 4 + ks) * 32 + lane] = make_uint4(q0, q1, q2, q3);
            } else {
                q_fp8[ks][0] = q0; q_fp8[ks][1] = q1; q_fp8[ks][2] = q2; q_fp8[ks][3] = q3;
            }
        }
    }

    constexpr size_t g_page_elems = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads * kHeadDim;
    constexpr size_t g_layer_plane = (size_t)kPageTok * kKvHeads * kHeadDim;
    constexpr size_t g_sc_page = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads;
    constexpr size_t g_sc_plane = (size_t)kPageTok * kKvHeads;
    if (threadIdx.x == 0) {
        const uint8_t* kb = is_global
            ? (reinterpret_cast<const uint8_t*>(kv_pool) + ((size_t)global_layer_idx * 2) * g_layer_plane)
            : (reinterpret_cast<const uint8_t*>(kv_pool) + (size_t)slot * swa_slot_stride_bytes + (size_t)swa_layer_idx * swa_layer_bytes);
        s_meta_f.k_base = kb;
        s_meta_f.v_base = is_global ? (kb + g_layer_plane) : (kb + (size_t)kSwaWin * kKvHeads * kHeadDim);
        s_meta_f.ks_base = is_global
            ? (kv_scales + ((size_t)global_layer_idx * 2) * g_sc_plane)
            : (kv_scales + ((size_t)slot * kSwaLayers + swa_layer_idx) * 2 * kSwaWin * kKvHeads);
        s_meta_f.pt_row = (is_global && page_table) ? (page_table + (size_t)slot * max_logical_pages) : nullptr;
        s_meta_f.st_kv = reinterpret_cast<const uint8_t*>(swa_stage_kv);
    }
    __syncthreads();

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    float s_cur = 0.0f, inv_s = 0.0f;

    auto issue_tile = [&](int pb_t, int cnt_t, int buf) {
        const uint8_t* k_base = s_meta_f.k_base;
        const uint8_t* v_base = s_meta_f.v_base;
        const float* ks_base = s_meta_f.ks_base;
        const int32_t* pt_row = s_meta_f.pt_row;
        const uint8_t* st_kv = s_meta_f.st_kv;
        size_t pg = 0;
        if (is_global) {
            const int lp = pb_t >> 6;
            pg = pt_row ? (size_t)__ldg(pt_row + lp) : (size_t)lp;
        }
        const uint8_t* g_kp = k_base + pg * g_page_elems;
        const uint8_t* g_vp = v_base + pg * g_page_elems;
        const float* g_ksp = ks_base + pg * g_sc_page;
        for (int idx = threadIdx.x; idx < TILE_KV * 8; idx += BLOCK_THR) {
            int j = idx >> 3;
            int g = idx & 7;
            if (j < cnt_t) {
                int dd = g << 4;
                if (is_global) {
                    const size_t kv_off = ((size_t)j * kKvHeads + kvh) * kHeadDim + dd;
                    mg5090_cp_async_16b_l2_256b(&s_k[buf][j][dd], g_kp + kv_off);
                    mg5090_cp_async_16b_l2_256b(&s_v_raw[buf][j][dd], g_vp + kv_off);
                    if (g == 0) {
                        const size_t sc_off = (size_t)j * kKvHeads + kvh;
                        mg5090_cp_async_4b(&s_k_sc[buf][j], g_ksp + sc_off);
                        mg5090_cp_async_4b(&s_v_sc[buf][j], g_ksp + sc_off + g_sc_plane);
                    }
                } else {
                    int p = pb_t + j;
                    if (st_kv && p >= pos0) {
                        const size_t sr = (size_t)(swa_stage_base + (p - pos0));
                        const size_t kv_off = (sr * 2 * kKvHeads + kvh) * kHeadDim + dd;
                        mg5090_cp_async_16b_l2_256b(&s_k[buf][j][dd], st_kv + kv_off);
                        mg5090_cp_async_16b_l2_256b(&s_v_raw[buf][j][dd], st_kv + kv_off + kKvHeads * kHeadDim);
                        if (g == 0) {
                            const size_t sc_off = sr * 2 * kKvHeads + kvh;
                            mg5090_cp_async_4b(&s_k_sc[buf][j], swa_stage_sc + sc_off);
                            mg5090_cp_async_4b(&s_v_sc[buf][j], swa_stage_sc + sc_off + kKvHeads);
                        }
                    } else {
                        const size_t ti = (size_t)(p & (kSwaWin - 1));
                        const size_t kv_off = (ti * kKvHeads + kvh) * kHeadDim + dd;
                        mg5090_cp_async_16b_l2_256b(&s_k[buf][j][dd], k_base + kv_off);
                        mg5090_cp_async_16b_l2_256b(&s_v_raw[buf][j][dd], v_base + kv_off);
                        if (g == 0) {
                            const size_t sc_off = ti * kKvHeads + kvh;
                            mg5090_cp_async_4b(&s_k_sc[buf][j], ks_base + sc_off);
                            mg5090_cp_async_4b(&s_v_sc[buf][j], ks_base + sc_off + kSwaWin * kKvHeads);
                        }
                    }
                }
            } else if (g == 0) {
                s_k_sc[buf][j] = 0.0f;
                s_v_sc[buf][j] = 0.0f;
            }
        }
    };

    const int n_tiles = (blk_pos_max >= win_min) ? (((blk_pos_max - win_min) / TILE_KV) + 1) : 0;
    if (n_tiles > 0) {
        issue_tile(win_min, min(TILE_KV, blk_pos_max - win_min + 1), 0);
        mg5090_cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        const int cur = it & 1;
        const int pb = win_min + it * TILE_KV;
        const int cnt = min(TILE_KV, blk_pos_max - pb + 1);
        if (it + 1 < n_tiles) {
            const int pb_n = pb + TILE_KV;
            issue_tile(pb_n, min(TILE_KV, blk_pos_max - pb_n + 1), cur ^ 1);
            mg5090_cp_async_commit();
            mg5090_cp_async_wait<1>();
        } else {
            mg5090_cp_async_wait<0>();
        }
        for (int idx = threadIdx.x; idx < TILE_KV * 8; idx += BLOCK_THR) {
            int j = idx >> 3;
            int g = idx & 7;
            int j_quad = j >> 2;
            int j_grp = j & 3;
            uint4 vpk = (j < cnt) ? *reinterpret_cast<const uint4*>(&s_v_raw[cur][j][g << 4]) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t vw[4] = {vpk.x, vpk.y, vpk.z, vpk.w};
            const uint32_t sel0 = (uint32_t)j_grp | ((uint32_t)(j_grp + 4) << 4);
            #pragma unroll 1
            for (int w = 0; w < 4; ++w) {
                uint32_t t0 = __shfl_sync(0xffffffffu, vw[w], g + 0);
                uint32_t t1 = __shfl_sync(0xffffffffu, vw[w], g + 8);
                uint32_t t2 = __shfl_sync(0xffffffffu, vw[w], g + 16);
                uint32_t t3 = __shfl_sync(0xffffffffu, vw[w], g + 24);
                uint32_t p01 = __byte_perm(t0, t1, sel0);
                uint32_t p23 = __byte_perm(t2, t3, sel0);
                s_v_t[j_quad][w][svt_swz_col(g, w, j_grp, j_quad)] = __byte_perm(p01, p23, 0x5410u);
            }
        }
        __syncthreads();
        if (valid_t) {
            #pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int pb_s = pb + sub * 32;
                const int cnt_s = min(32, cnt - sub * 32);
                if (cnt_s > 0 && pb_s <= cur_pos && pb_s + cnt_s > win_t) {
                    const bool full_sub = (cnt_s == 32 && pb_s >= win_t && pb_s + 32 <= cur_pos);
                    float v_lane = (lane < cnt_s) ? s_v_sc[cur][sub * 32 + lane] : 0.0f;
                    v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 16));
                    v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 8));
                    v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 4));
                    v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 2));
                    v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 1));
                    float s_new = (v_lane > 1e-12f) ? (v_lane * (1.0f / 256.0f)) : 1.0f;
                    float s_next = (l0 > 0.0f || l1 > 0.0f) ? fmaxf(s_cur, s_new) : s_new;
                    const bool chg_s = (s_next != s_cur);
                    float sr = 1.0f;
                    if (chg_s) {
                        inv_s = 1.0f / s_next;
                        sr = s_cur * inv_s;
                        s_cur = s_next;
                    }
                    float sc[4][4];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) { sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f; }
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        uint32_t qa0, qa1, qa2, qa3;
                        if constexpr (NWARPS == 16) {
                            uint4 qv = s_q_fp8_dyn[(wid * 4 + ks) * 32 + lane];
                            qa0 = qv.x; qa1 = qv.y; qa2 = qv.z; qa3 = qv.w;
                        } else {
                            qa0 = q_fp8[ks][0]; qa1 = q_fp8[ks][1]; qa2 = q_fp8[ks][2]; qa3 = q_fp8[ks][3];
                        }
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            int n_col = sub * 32 + (full_sub ? (nt * 8 + gid) : min(nt * 8 + gid, cnt_s - 1));
                            const uint8_t* sk_ptr = &s_k[cur][n_col][tid * 4];
                            uint32_t b0 = *reinterpret_cast<const uint32_t*>(sk_ptr + ks * 32);
                            uint32_t b1 = *reinterpret_cast<const uint32_t*>(sk_ptr + ks * 32 + 16);
                            mma_m16n8k32_f32_e4m3(
                                sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                                qa0, qa1, qa2, qa3,
                                b0, b1,
                                sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
                        }
                    }
                    float rm0 = -1e30f, rm1 = -1e30f;
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int loc0 = sub * 32 + nt * 8 + tid * 2;
                        float ks0 = s_k_sc[cur][loc0];
                        float ks1 = s_k_sc[cur][loc0 + 1];
                        if (full_sub) {
                            sc[nt][0] *= qsc0 * ks0;
                            sc[nt][1] *= qsc0 * ks1;
                            sc[nt][2] *= qsc1 * ks0;
                            sc[nt][3] *= qsc1 * ks1;
                        } else {
                            int col0 = pb_s + nt * 8 + tid * 2;
                            int col1 = col0 + 1;
                            bool ok0 = (col0 >= win_t && col0 < pb_s + cnt_s && col0 <= cur_pos);
                            bool ok1 = (col1 >= win_t && col1 < pb_s + cnt_s && col1 <= cur_pos);
                            sc[nt][0] = ok0 ? (sc[nt][0] * qsc0 * ks0) : -1e30f;
                            sc[nt][1] = ok1 ? (sc[nt][1] * qsc0 * ks1) : -1e30f;
                            sc[nt][2] = ok0 ? (sc[nt][2] * qsc1 * ks0) : -1e30f;
                            sc[nt][3] = ok1 ? (sc[nt][3] * qsc1 * ks1) : -1e30f;
                        }
                        rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
                        rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
                    }
                    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
                    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
                    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
                    const bool chg_m0 = (rm0 > m0);
                    const bool chg_m1 = (rm1 > m1);
                    const float mn0 = chg_m0 ? rm0 : m0;
                    const float mn1 = chg_m1 ? rm1 : m1;
                    const float a0 = chg_m0 ? exp2f(m0 - mn0) : 1.0f;
                    const float a1 = chg_m1 ? exp2f(m1 - mn1) : 1.0f;

                    float rl0 = 0.0f, rl1 = 0.0f;
                    uint32_t pl0 = 0u, pl1 = 0u, ph0 = 0u, ph1 = 0u;
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int loc0 = sub * 32 + nt * 8 + tid * 2;
                        float p00 = full_sub ? exp2f(sc[nt][0] - mn0) : ((sc[nt][0] > -1e29f) ? exp2f(sc[nt][0] - mn0) : 0.0f);
                        float p01 = full_sub ? exp2f(sc[nt][1] - mn0) : ((sc[nt][1] > -1e29f) ? exp2f(sc[nt][1] - mn0) : 0.0f);
                        float p10 = full_sub ? exp2f(sc[nt][2] - mn1) : ((sc[nt][2] > -1e29f) ? exp2f(sc[nt][2] - mn1) : 0.0f);
                        float p11 = full_sub ? exp2f(sc[nt][3] - mn1) : ((sc[nt][3] > -1e29f) ? exp2f(sc[nt][3] - mn1) : 0.0f);
                        rl0 += p00 + p01;
                        rl1 += p10 + p11;
                        float vg0 = s_v_sc[cur][loc0] * inv_s;
                        float vg1 = s_v_sc[cur][loc0 + 1] * inv_s;
                        uint32_t k0 = static_cast<uint32_t>(pack_fp8x2_e4m3_rn(p00 * vg0, p01 * vg1));
                        uint32_t k1 = static_cast<uint32_t>(pack_fp8x2_e4m3_rn(p10 * vg0, p11 * vg1));
                        if (nt == 0) { pl0 = k0; pl1 = k1; }
                        else if (nt == 1) { pl0 |= (k0 << 16); pl1 |= (k1 << 16); }
                        else if (nt == 2) { ph0 = k0; ph1 = k1; }
                        else { ph0 |= (k0 << 16); ph1 |= (k1 << 16); }
                    }
                    rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1); rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
                    rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1); rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
                    l0 = chg_m0 ? (l0 * a0 + rl0) : (l0 + rl0);
                    l1 = chg_m1 ? (l1 * a1 + rl1) : (l1 + rl1);
                    m0 = mn0; m1 = mn1;
                    if (__any_sync(0xffffffffu, chg_s || chg_m0 || chg_m1)) {
                        const float o_mul0 = a0 * sr;
                        const float o_mul1 = a1 * sr;
                        #pragma unroll
                        for (int dt = 0; dt < 16; ++dt) {
                            o_acc[dt][0] *= o_mul0; o_acc[dt][1] *= o_mul0;
                            o_acc[dt][2] *= o_mul1; o_acc[dt][3] *= o_mul1;
                        }
                    }
                    const int src_e = (gid << 2) | ((tid & 1) << 1);
                    const int src_o = src_e | 1;
                    uint32_t pa0, pa1, pa2, pa3;
                    {
                        uint32_t el = __shfl_sync(0xffffffffu, pl0, src_e);
                        uint32_t ol = __shfl_sync(0xffffffffu, pl0, src_o);
                        pa0 = (tid < 2) ? __byte_perm(el, ol, 0x5410u) : __byte_perm(el, ol, 0x7632u);
                    }
                    {
                        uint32_t el = __shfl_sync(0xffffffffu, pl1, src_e);
                        uint32_t ol = __shfl_sync(0xffffffffu, pl1, src_o);
                        pa1 = (tid < 2) ? __byte_perm(el, ol, 0x5410u) : __byte_perm(el, ol, 0x7632u);
                    }
                    {
                        uint32_t eh = __shfl_sync(0xffffffffu, ph0, src_e);
                        uint32_t oh = __shfl_sync(0xffffffffu, ph0, src_o);
                        pa2 = (tid < 2) ? __byte_perm(eh, oh, 0x5410u) : __byte_perm(eh, oh, 0x7632u);
                    }
                    {
                        uint32_t eh = __shfl_sync(0xffffffffu, ph1, src_e);
                        uint32_t oh = __shfl_sync(0xffffffffu, ph1, src_o);
                        pa3 = (tid < 2) ? __byte_perm(eh, oh, 0x5410u) : __byte_perm(eh, oh, 0x7632u);
                    }
                    const int jq0 = sub * 8 + tid;
                    const int jq1 = jq0 + 4;
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        int d_col = dt * 8 + gid;
                        int g_r = d_col >> 4;
                        int w_r = (d_col >> 2) & 3;
                        int c_r = d_col & 3;
                        uint32_t bv0 = s_v_t[jq0][w_r][svt_swz_col(g_r, w_r, c_r, jq0)];
                        uint32_t bv1 = s_v_t[jq1][w_r][svt_swz_col(g_r, w_r, c_r, jq1)];
                        mma_m16n8k32_f32_e4m3(
                            o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                            pa0, pa1, pa2, pa3, bv0, bv1,
                            o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!valid_t) { pdl_launch_dependents(); return; }
    const float il0 = (l0 > 0.0f) ? (s_cur / l0) : 0.0f;
    const float il1 = (l1 > 0.0f) ? (s_cur / l1) : 0.0f;
    const int gh0 = q_start + gid;
    const int gh1 = q_start + gid + 8;
    const __nv_bfloat16* gb0 = qkvg + (size_t)t * kQkvgDim + kQDim + 2 * kKvDim + gh0 * kHeadDim;
    const __nv_bfloat16* gb1 = qkvg + (size_t)t * kQkvgDim + kQDim + 2 * kKvDim + gh1 * kHeadDim;
    const int kp_div4_q = align_up_i(kQDim >> 4, 4) >> 2;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int d0 = g * 16 + tid * 2;
        int d1 = d0 + 8;
        float2 ga0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb0 + d0));
        float2 ga1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb0 + d1));
        float2 gb0v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb1 + d0));
        float2 gb1v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb1 + d1));
        float x00 = o_acc[g * 2][0] * il0 * sigmoid_f32(ga0.x);
        float x01 = o_acc[g * 2][1] * il0 * sigmoid_f32(ga0.y);
        float x10 = o_acc[g * 2 + 1][0] * il0 * sigmoid_f32(ga1.x);
        float x11 = o_acc[g * 2 + 1][1] * il0 * sigmoid_f32(ga1.y);
        float y00 = o_acc[g * 2][2] * il1 * sigmoid_f32(gb0v.x);
        float y01 = o_acc[g * 2][3] * il1 * sigmoid_f32(gb0v.y);
        float y10 = o_acc[g * 2 + 1][2] * il1 * sigmoid_f32(gb1v.x);
        float y11 = o_acc[g * 2 + 1][3] * il1 * sigmoid_f32(gb1v.y);
        if (act_fp4) {
            float am0 = fmaxf(fmaxf(fabsf(x00), fabsf(x01)), fmaxf(fabsf(x10), fabsf(x11)));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
            float sf0 = (am0 > 0.0f) ? fminf(fmaxf(am0 / (6.0f * act_s2), 1.0f / 512.0f), 448.0f) : 0.0f;
            uint8_t sb0 = __nv_fp8_e4m3(sf0).__x;
            float iq0 = (fp8_e4m3_to_f32_dev(sb0) * act_s2 > 1e-12f) ? (1.0f / (fp8_e4m3_to_f32_dev(sb0) * act_s2)) : 0.0f;
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh0 * 64 + g * 8 + tid] = pack_e2m1x2_rn(x00 * iq0, x01 * iq0);
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh0 * 64 + g * 8 + 4 + tid] = pack_e2m1x2_rn(x10 * iq0, x11 * iq0);
            if (tid == 0) act_swz[swz_128x4_index(t, gh0 * 8 + g, kp_div4_q)] = sb0;

            float am1 = fmaxf(fmaxf(fabsf(y00), fabsf(y01)), fmaxf(fabsf(y10), fabsf(y11)));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
            float sf1 = (am1 > 0.0f) ? fminf(fmaxf(am1 / (6.0f * act_s2), 1.0f / 512.0f), 448.0f) : 0.0f;
            uint8_t sb1 = __nv_fp8_e4m3(sf1).__x;
            float iq1 = (fp8_e4m3_to_f32_dev(sb1) * act_s2 > 1e-12f) ? (1.0f / (fp8_e4m3_to_f32_dev(sb1) * act_s2)) : 0.0f;
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh1 * 64 + g * 8 + tid] = pack_e2m1x2_rn(y00 * iq1, y01 * iq1);
            act_fp4[(size_t)t * (kQDim >> 1) + (size_t)gh1 * 64 + g * 8 + 4 + tid] = pack_e2m1x2_rn(y10 * iq1, y11 * iq1);
            if (tid == 0) act_swz[swz_128x4_index(t, gh1 * 8 + g, kp_div4_q)] = sb1;
        } else {
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh0 * kHeadDim + d0) = __floats2bfloat162_rn(x00, x01);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh0 * kHeadDim + d1) = __floats2bfloat162_rn(x10, x11);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh1 * kHeadDim + d0) = __floats2bfloat162_rn(y00, y01);
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh1 * kHeadDim + d1) = __floats2bfloat162_rn(y10, y11);
        }
    }
    pdl_launch_dependents();
}

__global__ __launch_bounds__(128, 6) void mg5090_lmhead_argmax_fused_c1_kernel(
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_sc,
    float scale2,
    const __half* __restrict__ x_h16,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx) {
    pdl_wait_prior();
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cta_id = blockIdx.x;
    const int num_warps = gridDim.x * 4;
    const int global_warp = cta_id * 4 + warp_id;
    const int k_u4 = kDim >> 5;
    const __half2* xh2 = reinterpret_cast<const __half2*>(x_h16);
    float best_v = -1e30f;
    uint32_t best_i = 0u;
    for (int row = global_warp; row < kVocab; row += num_warps) {
        const uint4* rw = reinterpret_cast<const uint4*>(w_pk + (size_t)row * (kDim >> 1));
        const uint16_t* rs2 = reinterpret_cast<const uint16_t*>(w_sc + (size_t)row * (kDim >> 4));
        float acc = 0.0f;
        int u = lane;
        for (; u + 32 < k_u4; u += 64) {
            const uint4 w0 = ld_nvfp4_v4_cs(rw + u);
            const uint4 w1 = ld_nvfp4_v4_cs(rw + u + 32);
            const uint16_t s0 = __ldg(rs2 + u), s1 = __ldg(rs2 + u + 32);
            const __half2* xm0 = xh2 + u * 16;
            const __half2* xm1 = xh2 + (u + 32) * 16;
            acc = fmaf(dot_nvfp4_u32_h2_pair(w0.x, w0.y, xm0), fp8_e4m3_to_f32_dev(s0 & 255u) * scale2, acc);
            acc = fmaf(dot_nvfp4_u32_h2_pair(w0.z, w0.w, xm0 + 8), fp8_e4m3_to_f32_dev(s0 >> 8) * scale2, acc);
            acc = fmaf(dot_nvfp4_u32_h2_pair(w1.x, w1.y, xm1), fp8_e4m3_to_f32_dev(s1 & 255u) * scale2, acc);
            acc = fmaf(dot_nvfp4_u32_h2_pair(w1.z, w1.w, xm1 + 8), fp8_e4m3_to_f32_dev(s1 >> 8) * scale2, acc);
        }
        for (; u < k_u4; u += 32) {
            const uint4 wv = ld_nvfp4_v4_cs(rw + u);
            const uint16_t sv = __ldg(rs2 + u);
            const __half2* xm = xh2 + u * 16;
            acc = fmaf(dot_nvfp4_u32_h2_pair(wv.x, wv.y, xm), fp8_e4m3_to_f32_dev(sv & 255u) * scale2, acc);
            acc = fmaf(dot_nvfp4_u32_h2_pair(wv.z, wv.w, xm + 8), fp8_e4m3_to_f32_dev(sv >> 8) * scale2, acc);
        }
        float sum = warp_sum_f32(acc);
        if (lane == 0 && (sum > best_v || (sum == best_v && (uint32_t)row < best_i))) {
            best_v = sum;
            best_i = (uint32_t)row;
        }
    }
    __shared__ float sv[4];
    __shared__ uint32_t si[4];
    if (lane == 0) { sv[warp_id] = best_v; si[warp_id] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mv = sv[0];
        uint32_t mi = si[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) { mv = sv[w]; mi = si[w]; }
        }
        part_val[cta_id] = mv;
        part_idx[cta_id] = mi;
    }
    pdl_launch_dependents();
}

__global__ void mg5090_argmax_reduce_final_kernel(
    const float* __restrict__ part_val,
    const uint32_t* __restrict__ part_idx,
    uint32_t* __restrict__ out_tok,
    int n_ctas) {
    float bv = -1e30f;
    uint32_t bi = 0u;
    for (int i = threadIdx.x; i < n_ctas; i += blockDim.x) {
        float v = part_val[i];
        uint32_t id = part_idx[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mv = sv[0]; uint32_t mi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) { mv = sv[w]; mi = si[w]; }
        }
        *out_tok = mi;
    }
}

__global__ __launch_bounds__(128, 4) void mg5090_lmhead_topk_stage1_kernel(
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_sc,
    float scale2,
    const __half* __restrict__ x_h16,
    float* __restrict__ cand_val,
    uint32_t* __restrict__ cand_idx,
    int eff_k) {
    pdl_wait_prior();
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cta_id = blockIdx.x;
    const int num_warps = gridDim.x * 4;
    const int global_warp = cta_id * 4 + warp_id;
    const int k_u4 = kDim >> 5;
    const __half2* xh2 = reinterpret_cast<const __half2*>(x_h16);
    __shared__ float wv_s[4][kMaxTopK];
    __shared__ uint32_t wi_s[4][kMaxTopK];
    const int K = min(max(eff_k, 1), kMaxTopK);
    if (lane == 0) {
        for (int j = 0; j < K; ++j) { wv_s[warp_id][j] = -1e30f; wi_s[warp_id][j] = 0u; }
    }
    __syncwarp();
    float thresh = -1e30f;
    for (int row = global_warp; row < kVocab; row += num_warps) {
        const uint4* rw = reinterpret_cast<const uint4*>(w_pk + (size_t)row * (kDim >> 1));
        const uint16_t* rs2 = reinterpret_cast<const uint16_t*>(w_sc + (size_t)row * (kDim >> 4));
        float acc = 0.0f;
        int u = lane;
        for (; u + 32 < k_u4; u += 64) {
            const uint4 w0 = ld_nvfp4_v4_cs(rw + u);
            const uint4 w1 = ld_nvfp4_v4_cs(rw + u + 32);
            const uint16_t s0 = __ldg(rs2 + u), s1 = __ldg(rs2 + u + 32);
            const __half2* xm0 = xh2 + u * 16;
            const __half2* xm1 = xh2 + (u + 32) * 16;
            acc = fmaf(dot_nvfp4_u32_h2_pair(w0.x, w0.y, xm0), fp8_e4m3_to_f32_dev(s0 & 255u) * scale2, acc);
            acc = fmaf(dot_nvfp4_u32_h2_pair(w0.z, w0.w, xm0 + 8), fp8_e4m3_to_f32_dev(s0 >> 8) * scale2, acc);
            acc = fmaf(dot_nvfp4_u32_h2_pair(w1.x, w1.y, xm1), fp8_e4m3_to_f32_dev(s1 & 255u) * scale2, acc);
            acc = fmaf(dot_nvfp4_u32_h2_pair(w1.z, w1.w, xm1 + 8), fp8_e4m3_to_f32_dev(s1 >> 8) * scale2, acc);
        }
        for (; u < k_u4; u += 32) {
            const uint4 wv = ld_nvfp4_v4_cs(rw + u);
            const uint16_t sv = __ldg(rs2 + u);
            const __half2* xm = xh2 + u * 16;
            acc = fmaf(dot_nvfp4_u32_h2_pair(wv.x, wv.y, xm), fp8_e4m3_to_f32_dev(sv & 255u) * scale2, acc);
            acc = fmaf(dot_nvfp4_u32_h2_pair(wv.z, wv.w, xm + 8), fp8_e4m3_to_f32_dev(sv >> 8) * scale2, acc);
        }
        float sum = warp_sum_f32(acc);
        if (lane == 0) {
            float sc_v = kSoftcap * tanhf((sum * kOutMult) / kSoftcap);
            if (sc_v > thresh) {
                int p = K - 1;
                while (p > 0 && sc_v > wv_s[warp_id][p - 1]) {
                    wv_s[warp_id][p] = wv_s[warp_id][p - 1];
                    wi_s[warp_id][p] = wi_s[warp_id][p - 1];
                    --p;
                }
                wv_s[warp_id][p] = sc_v;
                wi_s[warp_id][p] = (uint32_t)row;
                thresh = wv_s[warp_id][K - 1];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int ptr[4] = {0, 0, 0, 0};
        float* ov = cand_val + (size_t)cta_id * K;
        uint32_t* oi = cand_idx + (size_t)cta_id * K;
        for (int j = 0; j < K; ++j) {
            int bw = 0;
            float bv = -1e30f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (ptr[w] < K && wv_s[w][ptr[w]] > bv) { bv = wv_s[w][ptr[w]]; bw = w; }
            }
            ov[j] = bv;
            oi[j] = wi_s[bw][ptr[bw]];
            ptr[bw]++;
        }
    }
    pdl_launch_dependents();
}

__global__ void mg5090_topk_stage2_sample_kernel(
    const float* __restrict__ cand_val,
    const uint32_t* __restrict__ cand_idx,
    int n_ctas,
    int eff_k,
    const C1GraphArgs* __restrict__ args,
    float temp_fixed,
    float top_p_fixed,
    float min_p_fixed,
    uint64_t seed_fixed,
    uint32_t* __restrict__ out_tok) {
    const int K = min(max(eff_k, 1), kMaxTopK);
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total = n_ctas * K;

    __shared__ float wv[8][kMaxTopK];
    __shared__ uint32_t wi[8][kMaxTopK];
    if (lane == 0) {
        for (int j = 0; j < K; ++j) { wv[wid][j] = -1e30f; wi[wid][j] = 0u; }
    }
    __syncwarp();
    float thr = -1e30f;
    const int stride = blockDim.x;
    for (int base = 0; base < total; base += stride) {
        int i = base + tid;
        float v = (i < total) ? cand_val[i] : -1e30f;
        unsigned int mask = __ballot_sync(0xffffffffu, v > thr);
        while (mask) {
            int src = __ffs(mask) - 1;
            mask &= (mask - 1);
            float sv = __shfl_sync(0xffffffffu, v, src);
            uint32_t si = __shfl_sync(0xffffffffu, (i < total) ? cand_idx[i] : 0u, src);
            if (lane == 0 && sv > wv[wid][K - 1]) {
                int p = K - 1;
                while (p > 0 && sv > wv[wid][p - 1]) {
                    wv[wid][p] = wv[wid][p - 1];
                    wi[wid][p] = wi[wid][p - 1];
                    --p;
                }
                wv[wid][p] = sv;
                wi[wid][p] = si;
                thr = wv[wid][K - 1];
            }
            thr = __shfl_sync(0xffffffffu, thr, 0);
        }
    }
    __syncthreads();
    if (tid != 0) return;

    const float temp = args ? args->temp : temp_fixed;
    const float top_p = args ? args->top_p : top_p_fixed;
    const float min_p = args ? args->min_p : min_p_fixed;
    const uint64_t seed = args ? args->seed : seed_fixed;

    __shared__ float s_tv[kMaxTopK];
    __shared__ uint32_t s_ti[kMaxTopK];
    __shared__ float s_probs[kMaxTopK];
    float* tv = s_tv;
    uint32_t* ti = s_ti;
    int ptr[8] = {0};
    for (int j = 0; j < K; ++j) {
        int bw = 0;
        float bv = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (ptr[w] < K && wv[w][ptr[w]] > bv) { bv = wv[w][ptr[w]]; bw = w; }
        }
        tv[j] = bv;
        ti[j] = wi[bw][ptr[bw]];
        ptr[bw]++;
    }
    if (temp <= 1e-5f) {
        *out_tok = ti[0];
        return;
    }
    float inv_t = 1.0f / temp;
    float* probs = s_probs;
    float sum = 0.0f;
    for (int j = 0; j < K; ++j) {
        probs[j] = expf((tv[j] - tv[0]) * inv_t);
        sum += probs[j];
    }
    float inv_s = 1.0f / fmaxf(sum, 1e-12f);
    float max_p = probs[0] * inv_s;
    float p_floor = max_p * min_p;
    float keep_sum = 0.0f;
    int keep_n = 0;
    for (int j = 0; j < K; ++j) {
        float pj = probs[j] * inv_s;
        if (j > 0 && pj < p_floor) break;
        probs[j] = pj;
        keep_sum += pj;
        keep_n = j + 1;
        if (keep_sum >= top_p) break;
    }
    float u = splitmix01(seed, 1ULL) * keep_sum;
    float cdf = 0.0f;
    uint32_t chosen = ti[0];
    for (int j = 0; j < keep_n; ++j) {
        cdf += probs[j];
        if (u <= cdf) { chosen = ti[j]; break; }
    }
    *out_tok = chosen;
}

template <int TILE_M, int MIN_BLK = 4>
__global__ __launch_bounds__(128, MIN_BLK) void mg5090_lmhead_logits_batch_h2_kernel(
    const uint8_t* __restrict__ w_pk,
    const uint8_t* __restrict__ w_sc,
    float scale2,
    const __half* __restrict__ x_h16,
    float* __restrict__ logits,
    int n_tok,
    int apply_softcap) {
    pdl_wait_prior();
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * 4 + warp_id;
    const int m0 = blockIdx.y * TILE_M;
    const int mc = min(TILE_M, n_tok - m0);
    if (mc <= 0) { pdl_launch_dependents(); return; }
    const int k_u4 = kDim >> 5;
    const bool valid_row = (row < kVocab);
    const uint4* rw = valid_row ? reinterpret_cast<const uint4*>(w_pk + (size_t)row * (kDim >> 1)) : nullptr;
    const uint16_t* rs2 = valid_row ? reinterpret_cast<const uint16_t*>(w_sc + (size_t)row * (kDim >> 4)) : nullptr;
    __shared__ __align__(16) __half2 s_x[TILE_M][512];
    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;
    for (int k_base = 0; k_base < kDim; k_base += 1024) {
        const int cols = min(1024, kDim - k_base);
        const int v_cols = cols >> 3;
        const int total_v = mc * v_cols;
        uint4* s_u4 = reinterpret_cast<uint4*>(&s_x[0][0]);
        for (int idx = tid; idx < total_v; idx += 128) {
            int m = idx / v_cols;
            int c = idx % v_cols;
            s_u4[m * 128 + c] = *reinterpret_cast<const uint4*>(x_h16 + (size_t)(m0 + m) * kDim + k_base + c * 8);
        }
        __syncthreads();
        const int u = (k_base >> 5) + lane;
        if (valid_row && u < k_u4) {
            const uint4 wv = ld_nvfp4_v4_cs(rw + u);
            const uint16_t sv = __ldg(rs2 + u);
            const float sc0 = fp8_e4m3_to_f32_dev(sv & 255u) * scale2;
            const float sc1 = fp8_e4m3_to_f32_dev(sv >> 8) * scale2;
            const __half2 h0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.x), __NV_E2M1);
            const __half2 h1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.x >> 8), __NV_E2M1);
            const __half2 h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.x >> 16), __NV_E2M1);
            const __half2 h3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.x >> 24), __NV_E2M1);
            const __half2 h4 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.y), __NV_E2M1);
            const __half2 h5 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.y >> 8), __NV_E2M1);
            const __half2 h6 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.y >> 16), __NV_E2M1);
            const __half2 h7 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.y >> 24), __NV_E2M1);
            const __half2 j0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.z), __NV_E2M1);
            const __half2 j1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.z >> 8), __NV_E2M1);
            const __half2 j2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.z >> 16), __NV_E2M1);
            const __half2 j3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.z >> 24), __NV_E2M1);
            const __half2 j4 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.w), __NV_E2M1);
            const __half2 j5 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.w >> 8), __NV_E2M1);
            const __half2 j6 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.w >> 16), __NV_E2M1);
            const __half2 j7 = __nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(wv.w >> 24), __NV_E2M1);
            const int l_off = lane * 16;
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m >= mc) break;
                const uint4* xm4 = reinterpret_cast<const uint4*>(&s_x[m][l_off]);
                uint4 xa = xm4[0], xb = xm4[1], xc = xm4[2], xd = xm4[3];
                const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
                const __half2* x1 = reinterpret_cast<const __half2*>(&xb);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xc);
                const __half2* x3 = reinterpret_cast<const __half2*>(&xd);
                __half2 s0 = __hmul2(h0, x0[0]);
                s0 = __hfma2(h1, x0[1], s0); s0 = __hfma2(h2, x0[2], s0); s0 = __hfma2(h3, x0[3], s0);
                s0 = __hfma2(h4, x1[0], s0); s0 = __hfma2(h5, x1[1], s0); s0 = __hfma2(h6, x1[2], s0);
                s0 = __hfma2(h7, x1[3], s0);
                __half2 s1 = __hmul2(j0, x2[0]);
                s1 = __hfma2(j1, x2[1], s1); s1 = __hfma2(j2, x2[2], s1); s1 = __hfma2(j3, x2[3], s1);
                s1 = __hfma2(j4, x3[0], s1); s1 = __hfma2(j5, x3[1], s1); s1 = __hfma2(j6, x3[2], s1);
                s1 = __hfma2(j7, x3[3], s1);
                float2 f0 = __half22float2(s0);
                float2 f1 = __half22float2(s1);
                acc[m] = fmaf(f0.x + f0.y, sc0, fmaf(f1.x + f1.y, sc1, acc[m]));
            }
        }
        __syncthreads();
    }
    if (!valid_row) { pdl_launch_dependents(); return; }
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m >= mc) break;
        float sum = warp_sum_f32(acc[m]);
        if (lane == 0) {
            if (apply_softcap) {
                sum = kSoftcap * tanhf((sum * kOutMult) / kSoftcap);
            }
            logits[(size_t)(m0 + m) * kVocab + row] = sum;
        }
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ uint32_t mg5090_xpose_b4(uint32_t w, int tid) {
    uint32_t p = __shfl_xor_sync(0xffffffffu, w, 1);
    uint32_t r = __byte_perm(w, p, (tid & 1) ? 0x3715u : 0x6240u);
    uint32_t q = __shfl_xor_sync(0xffffffffu, r, 2);
    return __byte_perm(r, q, (tid & 2) ? 0x3276u : 0x5410u);
}

__device__ __forceinline__ uint32_t mg5090_fp4x2_sc_u32(uint8_t b, __half2 sc_h2) {
    __half2 h = __hmul2(__nv_cvt_fp4x2_to_halfraw2(b, __NV_E2M1), sc_h2);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int NT, int KW, int MINB, int HT>
__global__ __launch_bounds__((NT / 16) * KW * 32, MINB) void mg5090_lmhead_w4a16_tc_kernel(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ ws,
    const __half* __restrict__ x_h16,
    __nv_bfloat16* __restrict__ y,
    float alpha,
    int N,
    int K,
    int M) {
    pdl_wait_prior();
    constexpr int RW = NT / 16;
    const int wid = threadIdx.x >> 5;
    const int rw = wid / KW;
    const int kw = wid % KW;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int n_base = blockIdx.x * NT + rw * 16;
    if (n_base >= N) { pdl_launch_dependents(); return; }
    const int r0 = n_base + gid;
    const int r1 = n_base + gid + 8;
    const int k_half = K >> 1;
    const int k_sc = K >> 4;
    const int n_g = K >> 7;
    const int x_step_u4 = KW * 4;
    const int h_step_h = 8 * K;
    const uint4* wp0_c = reinterpret_cast<const uint4*>(w + (size_t)r0 * k_half) + kw * 4 + tid;
    const uint4* wp1_c = reinterpret_cast<const uint4*>(w + (size_t)r1 * k_half) + kw * 4 + tid;
    const uint2* wsp0_c = reinterpret_cast<const uint2*>(ws + (size_t)r0 * k_sc) + kw;
    const uint2* wsp1_c = reinterpret_cast<const uint2*>(ws + (size_t)r1 * k_sc) + kw;
    const __half* xp_c = x_h16 + (size_t)gid * K + kw * 128;
    const int x_step_h = KW * 128;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(pol));

    float acc[HT][4];
    #pragma unroll
    for (int ht = 0; ht < HT; ++ht) {
        acc[ht][0] = 0.0f; acc[ht][1] = 0.0f; acc[ht][2] = 0.0f; acc[ht][3] = 0.0f;
    }

    const __half2 h16 = __float2half2_rn(16.0f);
    auto body_step = [&](const uint4& wv0, const uint4& wv1, const uint2& s0, const uint2& s1, const __half* xp) {
        uint32_t u0 = mg5090_xpose_b4(wv0.x, tid);
        uint32_t u1 = mg5090_xpose_b4(wv0.y, tid);
        uint32_t u2 = mg5090_xpose_b4(wv0.z, tid);
        uint32_t u3 = mg5090_xpose_b4(wv0.w, tid);
        uint32_t v0 = mg5090_xpose_b4(wv1.x, tid);
        uint32_t v1 = mg5090_xpose_b4(wv1.y, tid);
        uint32_t v2 = mg5090_xpose_b4(wv1.z, tid);
        uint32_t v3 = mg5090_xpose_b4(wv1.w, tid);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t sw0 = (j < 2) ? s0.x : s0.y;
            const uint32_t sw1 = (j < 2) ? s1.x : s1.y;
            const int shb = (j & 1) ? 16 : 0;
            const int bsh = j * 8;
            const __half2 sc0p = __hmul2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>((sw0 >> shb) & 0xffffu), __NV_E4M3), h16);
            const __half2 sc1p = __hmul2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>((sw1 >> shb) & 0xffffu), __NV_E4M3), h16);
            const __half2 hsc0a = __half2half2(__low2half(sc0p));
            const __half2 hsc1a = __half2half2(__low2half(sc1p));
            const uint32_t wa0 = mg5090_fp4x2_sc_u32(static_cast<uint8_t>(u0 >> bsh), hsc0a);
            const uint32_t wa1 = mg5090_fp4x2_sc_u32(static_cast<uint8_t>(v0 >> bsh), hsc1a);
            const uint32_t wa2 = mg5090_fp4x2_sc_u32(static_cast<uint8_t>(u1 >> bsh), hsc0a);
            const uint32_t wa3 = mg5090_fp4x2_sc_u32(static_cast<uint8_t>(v1 >> bsh), hsc1a);
            const int ko_a = j * 32 + tid * 2;
            #pragma unroll
            for (int ht = 0; ht < HT; ++ht) {
                const bool ok = (ht * 8 + gid < M);
                const uint32_t* xr = reinterpret_cast<const uint32_t*>(xp + ht * h_step_h + ko_a);
                uint32_t b0 = ok ? __ldg(xr) : 0u;
                uint32_t b1 = ok ? __ldg(xr + 4) : 0u;
                mma_m16n8k16_f32_f16(acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3], wa0, wa1, wa2, wa3, b0, b1, acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3]);
            }
            const __half2 hsc0b = __half2half2(__high2half(sc0p));
            const __half2 hsc1b = __half2half2(__high2half(sc1p));
            const uint32_t wb0 = mg5090_fp4x2_sc_u32(static_cast<uint8_t>(u2 >> bsh), hsc0b);
            const uint32_t wb1 = mg5090_fp4x2_sc_u32(static_cast<uint8_t>(v2 >> bsh), hsc1b);
            const uint32_t wb2 = mg5090_fp4x2_sc_u32(static_cast<uint8_t>(u3 >> bsh), hsc0b);
            const uint32_t wb3 = mg5090_fp4x2_sc_u32(static_cast<uint8_t>(v3 >> bsh), hsc1b);
            const int ko_b = j * 32 + 16 + tid * 2;
            #pragma unroll
            for (int ht = 0; ht < HT; ++ht) {
                const bool ok = (ht * 8 + gid < M);
                const uint32_t* xr = reinterpret_cast<const uint32_t*>(xp + ht * h_step_h + ko_b);
                uint32_t b0 = ok ? __ldg(xr) : 0u;
                uint32_t b1 = ok ? __ldg(xr + 4) : 0u;
                mma_m16n8k16_f32_f16(acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3], wb0, wb1, wb2, wb3, b0, b1, acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3]);
            }
        }
    };

    if constexpr (HT <= 2) {
        if (kw < n_g) {
            uint4 wv0 = mg5090_ld_ef_u4(wp0_c, pol);
            uint4 wv1 = mg5090_ld_ef_u4(wp1_c, pol);
            uint2 s0 = __ldg(wsp0_c);
            uint2 s1 = __ldg(wsp1_c);
            for (int g = kw; g < n_g; g += KW) {
                const int gn = g + KW;
                uint4 wv0_n, wv1_n;
                uint2 s0_n, s1_n;
                if (gn < n_g) {
                    wp0_c += x_step_u4;
                    wp1_c += x_step_u4;
                    wsp0_c += KW;
                    wsp1_c += KW;
                    wv0_n = mg5090_ld_ef_u4(wp0_c, pol);
                    wv1_n = mg5090_ld_ef_u4(wp1_c, pol);
                    s0_n = __ldg(wsp0_c);
                    s1_n = __ldg(wsp1_c);
                }
                body_step(wv0, wv1, s0, s1, xp_c);
                xp_c += x_step_h;
                if (gn < n_g) {
                    wv0 = wv0_n; wv1 = wv1_n; s0 = s0_n; s1 = s1_n;
                }
            }
        }
    } else {
        for (int g = kw; g < n_g; g += KW) {
            uint4 wv0 = mg5090_ld_ef_u4(wp0_c, pol);
            uint4 wv1 = mg5090_ld_ef_u4(wp1_c, pol);
            uint2 s0 = __ldg(wsp0_c);
            uint2 s1 = __ldg(wsp1_c);
            body_step(wv0, wv1, s0, s1, xp_c);
            wp0_c += x_step_u4;
            wp1_c += x_step_u4;
            wsp0_c += KW;
            wsp1_c += KW;
            xp_c += x_step_h;
        }
    }

    __shared__ float sm[RW][KW][16][8];
    #pragma unroll
    for (int ht = 0; ht < HT; ++ht) {
        sm[rw][kw][gid][tid * 2] = acc[ht][0];
        sm[rw][kw][gid][tid * 2 + 1] = acc[ht][1];
        sm[rw][kw][gid + 8][tid * 2] = acc[ht][2];
        sm[rw][kw][gid + 8][tid * 2 + 1] = acc[ht][3];
        __syncthreads();
        if (kw == 0) {
            const int row_h = ht * 8;
            for (int i = lane; i < 128; i += 32) {
                int rn = i >> 3, m = i & 7;
                if (row_h + m < M && n_base + rn < N) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < KW; ++k) s += sm[rw][k][rn][m];
                    y[(size_t)(row_h + m) * N + n_base + rn] = __float2bfloat16_rn(s * alpha);
                }
            }
        }
        if (ht + 1 < HT) __syncthreads();
    }
    pdl_launch_dependents();
}

__global__ void mg5090_apply_penalties_kernel(
    float* __restrict__ logits,
    const uint32_t* __restrict__ seen_toks,
    int n_seen,
    float rep_pen,
    float freq_pen,
    float pres_pen) {
    pdl_wait_prior();
    static_assert(kVocab + 1 <= (1 << 18), "token id must fit in 18 bits");
    __shared__ uint32_t s_ht[8192];
    const int tid = threadIdx.x;
    for (int s = tid; s < 8192; s += blockDim.x) {
        s_ht[s] = 0u;
    }
    __syncthreads();
    const int lim = (n_seen > 4096) ? 4096 : n_seen;
    for (int idx = tid; idx < lim; idx += blockDim.x) {
        uint32_t tok = seen_toks[idx];
        if (tok >= kVocab) continue;
        uint32_t tag = (tok + 1u) << 14;
        uint32_t sl = ((tok * 2654435761u) >> 19) & 8191u;
        for (int probe = 0; probe < 8192; ++probe) {
            uint32_t cur = atomicCAS(&s_ht[sl], 0u, tag | 1u);
            if (cur == 0u) break;
            if ((cur & ~0x3fffu) == tag) {
                atomicAdd(&s_ht[sl], 1u);
                break;
            }
            sl = (sl + 1u) & 8191u;
        }
    }
    __syncthreads();
    for (int s = tid; s < 8192; s += blockDim.x) {
        uint32_t entry = s_ht[s];
        if (entry == 0u) continue;
        uint32_t tok = (entry >> 14) - 1u;
        int count = (int)(entry & 0x3fffu);
        float lv = logits[tok];
        if (rep_pen != 1.0f) lv = (lv > 0.0f) ? (lv / rep_pen) : (lv * rep_pen);
        lv -= freq_pen * (float)count + pres_pen;
        logits[tok] = lv;
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ uint32_t mg5090_warp_sample_sorted_topk(
    const float* fv,
    const uint32_t* fi,
    int use_k,
    float temp,
    float top_p,
    float min_p,
    uint64_t seed,
    int b,
    int lane) {
    const int j0 = lane;
    const int j1 = lane + 32;
    const float top_v = __shfl_sync(0xffffffffu, (lane == 0) ? fv[0] : 0.0f, 0);
    const uint32_t top_id = __shfl_sync(0xffffffffu, (lane == 0) ? fi[0] : 0u, 0);
    const float inv_t = 1.0f / temp;
    float p0 = (j0 < use_k) ? expf((fv[j0] - top_v) * inv_t) : 0.0f;
    float p1 = (j1 < use_k) ? expf((fv[j1] - top_v) * inv_t) : 0.0f;
    float sum = warp_sum_f32(p0 + p1);
    float inv_s = 1.0f / fmaxf(sum, 1e-12f);
    p0 *= inv_s;
    p1 *= inv_s;
    float p_floor = __shfl_sync(0xffffffffu, p0, 0) * min_p;
    uint32_t bad0 = __ballot_sync(0xffffffffu, j0 > 0 && j0 < use_k && p0 < p_floor);
    uint32_t bad1 = __ballot_sync(0xffffffffu, j1 < use_k && p1 < p_floor);
    int minp_lim = bad0 ? (__ffs(bad0) - 1) : (bad1 ? (32 + __ffs(bad1) - 1) : use_k);
    if (j0 >= minp_lim) p0 = 0.0f;
    if (j1 >= minp_lim) p1 = 0.0f;
    float pref0 = mg5090_warp_incl_sum_f32(p0, lane);
    float s0 = __shfl_sync(0xffffffffu, pref0, 31);
    float pref1 = s0 + mg5090_warp_incl_sum_f32(p1, lane);
    uint32_t tp0 = __ballot_sync(0xffffffffu, j0 < minp_lim && pref0 >= top_p);
    uint32_t tp1 = __ballot_sync(0xffffffffu, j1 < minp_lim && pref1 >= top_p);
    int keep_n = tp0 ? __ffs(tp0) : (tp1 ? (32 + __ffs(tp1)) : minp_lim);
    keep_n = max(1, min(keep_n, minp_lim));
    if (j0 >= keep_n) p0 = 0.0f;
    if (j1 >= keep_n) p1 = 0.0f;
    float keep_sum = warp_sum_f32(p0 + p1);
    float u = splitmix01(seed, (uint64_t)b + 1ULL) * keep_sum;
    float cp0 = mg5090_warp_incl_sum_f32(p0, lane);
    float cs0 = __shfl_sync(0xffffffffu, cp0, 31);
    float cp1 = cs0 + mg5090_warp_incl_sum_f32(p1, lane);
    uint32_t hm0 = __ballot_sync(0xffffffffu, j0 < keep_n && u <= cp0);
    uint32_t hm1 = __ballot_sync(0xffffffffu, j1 < keep_n && u <= cp1);
    uint32_t chosen = top_id;
    if (hm0) chosen = __shfl_sync(0xffffffffu, (j0 < keep_n) ? fi[j0] : top_id, __ffs(hm0) - 1);
    else if (hm1) chosen = __shfl_sync(0xffffffffu, (j1 < keep_n) ? fi[j1] : top_id, __ffs(hm1) - 1);
    return chosen;
}

__global__ void mg5090_sample_logits_f32_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    int n_tok,
    int n_splits,
    const float* __restrict__ temps,
    const int32_t* __restrict__ top_ks,
    float temp_f,
    int top_k_f) {
    pdl_wait_prior();
    const int b = blockIdx.x;
    const int sp = blockIdx.y;
    if (b >= n_tok || sp >= n_splits) { pdl_launch_dependents(); return; }
    const float temp = temps ? temps[b] : temp_f;
    const int raw_k = top_ks ? top_ks[b] : top_k_f;
    if (temp > 1e-5f && (raw_k <= 0 || raw_k > kMaxTopK)) { pdl_launch_dependents(); return; }
    const int kVocab4 = kVocab >> 2;
    const int chunk4 = (kVocab4 + n_splits - 1) / n_splits;
    const int v4_start = sp * chunk4;
    const int v4_end = min(kVocab4, v4_start + chunk4);
    const float4* row4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocab);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float* ov = part_val + ((size_t)b * n_splits + sp) * kMaxTopK;
    uint32_t* oi = part_idx + ((size_t)b * n_splits + sp) * kMaxTopK;

    if (temp <= 1e-5f) {
        float lm = -1e30f;
        uint32_t li = 0u;
        for (int v4 = v4_start + tid; v4 < v4_end; v4 += blockDim.x) {
            float4 lv = row4[v4];
            int bi = v4 << 2;
            if (lv.x > lm) { lm = lv.x; li = (uint32_t)(bi + 0); }
            if (lv.y > lm) { lm = lv.y; li = (uint32_t)(bi + 1); }
            if (lv.z > lm) { lm = lv.z; li = (uint32_t)(bi + 2); }
            if (lv.w > lm) { lm = lv.w; li = (uint32_t)(bi + 3); }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float mv = __shfl_xor_sync(0xffffffffu, lm, off);
            uint32_t mi = __shfl_xor_sync(0xffffffffu, li, off);
            if (mv > lm || (mv == lm && mi < li)) { lm = mv; li = mi; }
        }
        __shared__ float sm[8];
        __shared__ uint32_t si[8];
        if (lane == 0) { sm[wid] = lm; si[wid] = li; }
        __syncthreads();
        if (tid == 0) {
            float mv = sm[0]; uint32_t mi = si[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sm[w] > mv || (sm[w] == mv && si[w] < mi)) { mv = sm[w]; mi = si[w]; }
            }
            ov[0] = mv;
            oi[0] = mi;
        }
        pdl_launch_dependents();
        return;
    }

    const int use_k = raw_k;
    __shared__ float kvals[8][kMaxTopK];
    __shared__ uint32_t kidxs[8][kMaxTopK];
    if (lane == 0) {
        for (int j = 0; j < use_k; ++j) { kvals[wid][j] = -1e30f; kidxs[wid][j] = 0u; }
    }
    __syncwarp();
    float warp_thr = -1e30f;
    for (int v4b = v4_start; v4b < v4_end; v4b += blockDim.x) {
        int v4 = v4b + tid;
        bool ok = (v4 < v4_end);
        float4 lv = ok ? row4[v4] : make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        float vmax = fmaxf(fmaxf(lv.x, lv.y), fmaxf(lv.z, lv.w));
        unsigned int mask = __ballot_sync(0xffffffffu, ok && (vmax > warp_thr || (vmax == warp_thr && warp_thr > -1e30f)));
        if (mask) {
            float vals[4] = {lv.x, lv.y, lv.z, lv.w};
            int bi = v4 << 2;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float vc = vals[c];
                unsigned int cm = __ballot_sync(0xffffffffu, ok && (vc > warp_thr || (vc == warp_thr && warp_thr > -1e30f)));
                while (cm) {
                    int src = __ffs(cm) - 1;
                    cm &= (cm - 1);
                    float sv = __shfl_sync(0xffffffffu, vc, src);
                    uint32_t sid = __shfl_sync(0xffffffffu, (uint32_t)(bi + c), src);
                    if (lane == 0 && (sv > kvals[wid][use_k - 1] || (sv == kvals[wid][use_k - 1] && sid < kidxs[wid][use_k - 1]))) {
                        int p = use_k - 1;
                        while (p > 0 && (sv > kvals[wid][p - 1] || (sv == kvals[wid][p - 1] && sid < kidxs[wid][p - 1]))) {
                            kvals[wid][p] = kvals[wid][p - 1];
                            kidxs[wid][p] = kidxs[wid][p - 1];
                            --p;
                        }
                        kvals[wid][p] = sv;
                        kidxs[wid][p] = sid;
                        warp_thr = kvals[wid][use_k - 1];
                    }
                    warp_thr = __shfl_sync(0xffffffffu, warp_thr, 0);
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int ptr[8] = {0};
        for (int j = 0; j < use_k; ++j) {
            int bw = 0; float bv = -1e30f; uint32_t bid = 0xffffffffu;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (ptr[w] < use_k) {
                    float wv = kvals[w][ptr[w]];
                    uint32_t wi = kidxs[w][ptr[w]];
                    if (wv > bv || (wv == bv && wi < bid)) { bv = wv; bid = wi; bw = w; }
                }
            }
            ov[j] = bv;
            oi[j] = bid;
            ptr[bw]++;
        }
    }
    pdl_launch_dependents();
}

__global__ void mg5090_sample_parallel_logits_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_toks,
    int n_tok,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    const float* __restrict__ min_ps,
    const uint64_t* __restrict__ seeds,
    float temp_f,
    float top_p_f,
    int top_k_f,
    float min_p_f,
    uint64_t seed_f,
    const float* __restrict__ part_val = nullptr,
    const uint32_t* __restrict__ part_idx = nullptr,
    int n_splits = 0) {
    pdl_wait_prior();
    const int b = blockIdx.x;
    if (b >= n_tok) { pdl_launch_dependents(); return; }
    const float temp = temps ? temps[b] : temp_f;
    const float top_p = top_ps ? top_ps[b] : top_p_f;
    const int raw_k = top_ks ? top_ks[b] : top_k_f;
    const float min_p = min_ps ? min_ps[b] : min_p_f;
    const uint64_t seed = seeds ? seeds[b] : (seed_f + (uint64_t)b);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    if (part_val && part_idx && n_splits > 0 && (temp <= 1e-5f || (raw_k > 0 && raw_k <= kMaxTopK))) {
        const float* pv_b = part_val + (size_t)b * n_splits * kMaxTopK;
        const uint32_t* pi_b = part_idx + (size_t)b * n_splits * kMaxTopK;
        if (temp <= 1e-5f) {
            if (wid == 0) {
                float lm = -1e30f;
                uint32_t li = 0u;
                for (int sp = lane; sp < n_splits; sp += 32) {
                    float v = pv_b[(size_t)sp * kMaxTopK];
                    uint32_t id = pi_b[(size_t)sp * kMaxTopK];
                    if (v > lm || (v == lm && id < li)) { lm = v; li = id; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, lm, off);
                    uint32_t oi = __shfl_xor_sync(0xffffffffu, li, off);
                    if (ov > lm || (ov == lm && oi < li)) { lm = ov; li = oi; }
                }
                if (lane == 0) out_toks[b] = li;
            }
            pdl_launch_dependents();
            return;
        }
        const int use_k = raw_k;
        const int total = n_splits * use_k;
        __shared__ float kvals[8][kMaxTopK];
        __shared__ uint32_t kidxs[8][kMaxTopK];
        if (lane == 0) {
            for (int j = 0; j < use_k; ++j) { kvals[wid][j] = -1e30f; kidxs[wid][j] = 0u; }
        }
        __syncwarp();
        float warp_thr = -1e30f;
        for (int base = 0; base < total; base += blockDim.x) {
            int i = base + tid;
            bool ok = (i < total);
            float v = -1e30f;
            uint32_t id = 0u;
            if (ok) {
                int sp = i / use_k;
                int jj = i % use_k;
                v = pv_b[(size_t)sp * kMaxTopK + jj];
                id = pi_b[(size_t)sp * kMaxTopK + jj];
            }
            unsigned int mask = __ballot_sync(0xffffffffu, ok && (v > warp_thr || (v == warp_thr && warp_thr > -1e30f)));
            while (mask) {
                int src = __ffs(mask) - 1;
                mask &= (mask - 1);
                float sv = __shfl_sync(0xffffffffu, v, src);
                uint32_t sid = __shfl_sync(0xffffffffu, id, src);
                if (lane == 0 && (sv > kvals[wid][use_k - 1] || (sv == kvals[wid][use_k - 1] && sid < kidxs[wid][use_k - 1]))) {
                    int p = use_k - 1;
                    while (p > 0 && (sv > kvals[wid][p - 1] || (sv == kvals[wid][p - 1] && sid < kidxs[wid][p - 1]))) {
                        kvals[wid][p] = kvals[wid][p - 1];
                        kidxs[wid][p] = kidxs[wid][p - 1];
                        --p;
                    }
                    kvals[wid][p] = sv;
                    kidxs[wid][p] = sid;
                    warp_thr = kvals[wid][use_k - 1];
                }
                warp_thr = __shfl_sync(0xffffffffu, warp_thr, 0);
            }
        }
        __syncthreads();
        __shared__ float s_fv[kMaxTopK];
        __shared__ uint32_t s_fi[kMaxTopK];
        if (tid == 0) {
            int ptr[8] = {0};
            for (int j = 0; j < use_k; ++j) {
                int bw = 0; float bv = -1e30f; uint32_t bid = 0xffffffffu;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (ptr[w] < use_k) {
                        float wv = kvals[w][ptr[w]];
                        uint32_t wi = kidxs[w][ptr[w]];
                        if (wv > bv || (wv == bv && wi < bid)) { bv = wv; bid = wi; bw = w; }
                    }
                }
                s_fv[j] = bv;
                s_fi[j] = bid;
                ptr[bw]++;
            }
        }
        __syncthreads();
        if (wid == 0) {
            uint32_t chosen = mg5090_warp_sample_sorted_topk(s_fv, s_fi, use_k, temp, top_p, min_p, seed, b, lane);
            if (lane == 0) out_toks[b] = chosen;
        }
        pdl_launch_dependents();
        return;
    }

    const float* row = logits + (size_t)b * kVocab;
    __shared__ float sm_max[8];
    __shared__ uint32_t sm_idx[8];

    float local_m = -1e30f;
    uint32_t local_i = 0u;
    const int kVocab4 = kVocab >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int v4 = tid; v4 < kVocab4; v4 += blockDim.x) {
        float4 lv = row4[v4];
        int base_i = v4 << 2;
        if (lv.x > local_m) { local_m = lv.x; local_i = (uint32_t)(base_i + 0); }
        if (lv.y > local_m) { local_m = lv.y; local_i = (uint32_t)(base_i + 1); }
        if (lv.z > local_m) { local_m = lv.z; local_i = (uint32_t)(base_i + 2); }
        if (lv.w > local_m) { local_m = lv.w; local_i = (uint32_t)(base_i + 3); }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, local_m, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, local_i, off);
        if (ov > local_m || (ov == local_m && oi < local_i)) { local_m = ov; local_i = oi; }
    }
    if (lane == 0) { sm_max[wid] = local_m; sm_idx[wid] = local_i; }
    __syncthreads();
    if (tid == 0) {
        float mv = sm_max[0]; uint32_t mi = sm_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_max[w] > mv || (sm_max[w] == mv && sm_idx[w] < mi)) { mv = sm_max[w]; mi = sm_idx[w]; }
        }
        sm_max[0] = mv;
        sm_idx[0] = mi;
    }
    __syncthreads();
    if (temp <= 1e-5f) {
        if (tid == 0) out_toks[b] = sm_idx[0];
        pdl_launch_dependents();
        return;
    }

    const float gmax = sm_max[0];
    const float inv_t = 1.0f / temp;
    if (raw_k > 0 && raw_k <= kMaxTopK) {
        const int use_k = raw_k;
        __shared__ float kvals[8][kMaxTopK];
        __shared__ uint32_t kidxs[8][kMaxTopK];
        if (lane == 0) {
            for (int j = 0; j < use_k; ++j) { kvals[wid][j] = -1e30f; kidxs[wid][j] = 0u; }
        }
        __syncwarp();
        float warp_thr = -1e30f;
        for (int v4b = 0; v4b < kVocab4; v4b += blockDim.x) {
            int v4 = v4b + tid;
            bool ok = (v4 < kVocab4);
            float4 lv = ok ? row4[v4] : make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
            float vmax = fmaxf(fmaxf(lv.x, lv.y), fmaxf(lv.z, lv.w));
            unsigned int mask = __ballot_sync(0xffffffffu, ok && (vmax > warp_thr || (vmax == warp_thr && warp_thr > -1e30f)));
            if (mask) {
                float vals[4] = {lv.x, lv.y, lv.z, lv.w};
                int bi = v4 << 2;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float vc = vals[c];
                    unsigned int cm = __ballot_sync(0xffffffffu, ok && (vc > warp_thr || (vc == warp_thr && warp_thr > -1e30f)));
                    while (cm) {
                        int src = __ffs(cm) - 1;
                        cm &= (cm - 1);
                        float sv = __shfl_sync(0xffffffffu, vc, src);
                        uint32_t si = __shfl_sync(0xffffffffu, (uint32_t)(bi + c), src);
                        if (lane == 0 && (sv > kvals[wid][use_k - 1] || (sv == kvals[wid][use_k - 1] && si < kidxs[wid][use_k - 1]))) {
                            int p = use_k - 1;
                            while (p > 0 && (sv > kvals[wid][p - 1] || (sv == kvals[wid][p - 1] && si < kidxs[wid][p - 1]))) {
                                kvals[wid][p] = kvals[wid][p - 1];
                                kidxs[wid][p] = kidxs[wid][p - 1];
                                --p;
                            }
                            kvals[wid][p] = sv;
                            kidxs[wid][p] = si;
                            warp_thr = kvals[wid][use_k - 1];
                        }
                        warp_thr = __shfl_sync(0xffffffffu, warp_thr, 0);
                    }
                }
            }
        }
        __syncthreads();
        __shared__ float s_fv[kMaxTopK];
        __shared__ uint32_t s_fi[kMaxTopK];
        if (tid == 0) {
            int ptr[8] = {0};
            for (int j = 0; j < use_k; ++j) {
                int bw = 0; float bv = -1e30f; uint32_t bid = 0xffffffffu;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (ptr[w] < use_k) {
                        float wv = kvals[w][ptr[w]];
                        uint32_t wi = kidxs[w][ptr[w]];
                        if (wv > bv || (wv == bv && wi < bid)) { bv = wv; bid = wi; bw = w; }
                    }
                }
                s_fv[j] = bv;
                s_fi[j] = bid;
                ptr[bw]++;
            }
        }
        __syncthreads();
        if (wid == 0) {
            uint32_t chosen = mg5090_warp_sample_sorted_topk(s_fv, s_fi, use_k, temp, top_p, min_p, seed, b, lane);
            if (lane == 0) out_toks[b] = chosen;
        }
        pdl_launch_dependents();
        return;
    }

    const int chunks8 = kVocab4 >> 3;
    const int w4_start = ((chunks8 * wid) / 8) << 3;
    const int w4_end = (wid == 7) ? kVocab4 : (((chunks8 * (wid + 1)) / 8) << 3);
    float lsum = 0.0f;
    for (int v4 = w4_start + lane; v4 < w4_end; v4 += 32) {
        float4 lv = row4[v4];
        lsum += expf((lv.x - gmax) * inv_t) + expf((lv.y - gmax) * inv_t)
              + expf((lv.z - gmax) * inv_t) + expf((lv.w - gmax) * inv_t);
    }
    lsum = warp_sum_f32(lsum);
    if (lane == 0) sm_max[wid] = lsum;
    __syncthreads();
    __shared__ float s_wsum[8];
    __shared__ int s_win_w;
    __shared__ float s_win_u;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm_max[w];
        sm_max[0] = 1.0f / fmaxf(tot, 1e-12f);
    }
    __syncthreads();
    const float inv_s = sm_max[0];
    const float p_floor = inv_s * min_p;
    const float u = splitmix01(seed, (uint64_t)b + 1ULL);
    if (min_p <= 0.0f) {
        if (lane == 0) s_wsum[wid] = lsum * inv_s;
    } else {
        float fsum = 0.0f;
        for (int v4 = w4_start + lane; v4 < w4_end; v4 += 32) {
            float4 lv = row4[v4];
            float p0 = expf((lv.x - gmax) * inv_t) * inv_s;
            float p1 = expf((lv.y - gmax) * inv_t) * inv_s;
            float p2 = expf((lv.z - gmax) * inv_t) * inv_s;
            float p3 = expf((lv.w - gmax) * inv_t) * inv_s;
            if (p0 >= p_floor) fsum += p0;
            if (p1 >= p_floor) fsum += p1;
            if (p2 >= p_floor) fsum += p2;
            if (p3 >= p_floor) fsum += p3;
        }
        fsum = warp_sum_f32(fsum);
        if (lane == 0) s_wsum[wid] = fsum;
    }
    __syncthreads();
    if (tid == 0) {
        float pref = 0.0f;
        int win_w = -1;
        float win_u = u;
        for (int w = 0; w < 8; ++w) {
            float ws = s_wsum[w];
            if (u <= pref + ws) {
                win_w = w;
                win_u = u - pref;
                break;
            }
            pref += ws;
        }
        s_win_w = win_w;
        s_win_u = win_u;
        if (win_w < 0) out_toks[b] = sm_idx[0];
    }
    __syncthreads();
    if (wid == s_win_w) {
        const float target = s_win_u;
        float running = 0.0f;
        bool picked = false;
        for (int v4b = w4_start; v4b < w4_end; v4b += 32) {
            int v4 = v4b + lane;
            bool inb = (v4 < w4_end);
            float4 lv = inb ? row4[v4] : make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
            float p0 = inb ? (expf((lv.x - gmax) * inv_t) * inv_s) : 0.0f;
            float p1 = inb ? (expf((lv.y - gmax) * inv_t) * inv_s) : 0.0f;
            float p2 = inb ? (expf((lv.z - gmax) * inv_t) * inv_s) : 0.0f;
            float p3 = inb ? (expf((lv.w - gmax) * inv_t) * inv_s) : 0.0f;
            float q0 = (inb && p0 >= p_floor) ? p0 : 0.0f;
            float q1 = (inb && p1 >= p_floor) ? p1 : 0.0f;
            float q2 = (inb && p2 >= p_floor) ? p2 : 0.0f;
            float q3 = (inb && p3 >= p_floor) ? p3 : 0.0f;
            float qsum = q0 + q1 + q2 + q3;
            float incl = mg5090_warp_incl_sum_f32(qsum, lane);
            float wtot = __shfl_sync(0xffffffffu, incl, 31);
            uint32_t hit = __ballot_sync(0xffffffffu, inb && (running + incl) >= target);
            if (hit) {
                int wl = __ffs(hit) - 1;
                float prev_run = running + (__shfl_sync(0xffffffffu, incl, wl) - __shfl_sync(0xffffffffu, qsum, wl));
                if (lane == wl) {
                    int base_i = v4 << 2;
                    uint32_t ch = (uint32_t)(base_i + 3);
                    if (prev_run + q0 >= target && q0 > 0.0f) ch = (uint32_t)(base_i + 0);
                    else if (prev_run + q0 + q1 >= target && q1 > 0.0f) ch = (uint32_t)(base_i + 1);
                    else if (prev_run + q0 + q1 + q2 >= target && q2 > 0.0f) ch = (uint32_t)(base_i + 2);
                    out_toks[b] = ch;
                }
                picked = true;
                break;
            }
            running += wtot;
        }
        if (!picked && lane == 0) out_toks[b] = sm_idx[0];
    }
    pdl_launch_dependents();
}

struct Mxfp8Ref {
    const uint8_t* w = nullptr;
    const uint8_t* s_swz = nullptr;
    const __nv_bfloat16* b = nullptr;
};

struct VisLayerW {
    const __nv_bfloat16* norm1_w = nullptr;
    const __nv_bfloat16* norm1_b = nullptr;
    const __nv_bfloat16* norm2_w = nullptr;
    const __nv_bfloat16* norm2_b = nullptr;
    Mxfp8Ref qkv{};
    Mxfp8Ref o{};
    Nvfp4Ref fc1{};
    const __nv_bfloat16* fc1_b = nullptr;
    Mxfp8Ref fc2{};
};

struct LtCacheHeader {
    char magic[8];
    uint32_t version;
    uint32_t count;
    int32_t cuda_rt_ver;
    int32_t cublaslt_ver;
    int32_t sm_major;
    int32_t sm_minor;
    char gpu_name[64];
};

struct LtCacheRecord {
    int32_t m_pad;
    int32_t n;
    int32_t k;
    int32_t kind;
    cublasLtMatmulAlgo_t algo;
};

struct CachedLtPlan {
    int key_m = 0;
    int key_n = 0;
    int key_k = 0;
    int kind = 0;
    bool valid = false;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatmulDesc_t desc_dec = nullptr;
    cublasLtMatrixLayout_t lW = nullptr;
    cublasLtMatrixLayout_t lX = nullptr;
    cublasLtMatrixLayout_t lY = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct DfGraphEntry {
    cudaGraphExec_t exec = nullptr;
    int draft_k = 0;
    int cand_stride = 0;
    int v_stride = 0;
    int use_sel = 0;
    int use_lev = 0;
    int has_df_ctx = 0;
    uint64_t lru = 0;
};

struct BdfGraphEntry {
    cudaGraphExec_t exec = nullptr;
    int n_slots = 0;
    int draft_k = 0;
    int cand_stride = 0;
    int v_stride = 0;
    int use_sel = 0;
    int use_lev = 0;
    int any_samp = 0;
    uint64_t lru = 0;
};

struct Mg5090Engine {
    bool poisoned = false;
    int max_seq_len = 131072;
    int max_slots = 32;
    int kv_bf16 = 0;
    int swa_bf16 = 0;
    int enable_dflash2 = 1;
    int df_loaded = 0;

    cudaStream_t stream = nullptr;
    cudaStream_t snap_stream = nullptr;
    int green_ctx_ok = 0;
    static constexpr int kGreenRungs = 6;
    int active_green_profile = 0;
    CUgreenCtx gctx_pf[kGreenRungs] = {};
    CUgreenCtx gctx_dec[kGreenRungs] = {};
    cudaStream_t gctx_pf_stream[kGreenRungs] = {};
    cudaStream_t gctx_dec_stream[kGreenRungs] = {};
    int active_l2_slot = -1;
    int active_l2_profile = -1;

    uint8_t* d_weights = nullptr;
    uint64_t data_len = 0;
    Nvfp4Ref embed{}, lm_head{};
    const __nv_bfloat16* final_norm = nullptr;
    TargetLayerW layers[kLayers];
    Nvfp4Ref df_fc{};
    const __nv_bfloat16* df_hidden_norm = nullptr;
    const __nv_bfloat16* df_norm = nullptr;
    const __nv_bfloat16* df_sel_h_proj = nullptr;
    const __nv_bfloat16* df_sel_pred = nullptr;
    const __nv_bfloat16* df_sel_succ = nullptr;
    DfLayerW df_layers[kDfLayers];
    int vis_loaded = 0;
    const __nv_bfloat16* vis_patch_embed = nullptr;
    const __nv_bfloat16* vis_pos_embed = nullptr;
    const __nv_bfloat16* vis_ln_pre_w = nullptr;
    const __nv_bfloat16* vis_ln_pre_b = nullptr;
    const __nv_bfloat16* vis_ln_post_w = nullptr;
    const __nv_bfloat16* vis_ln_post_b = nullptr;
    const __nv_bfloat16* vis_adapter_fc1 = nullptr;
    const __nv_bfloat16* vis_adapter_fc2 = nullptr;
    const __nv_bfloat16* vis_proj = nullptr;
    VisLayerW vis_layers[kVisLayers];
    __nv_bfloat16* d_vis_patches = nullptr;
    __nv_bfloat16* d_vis_h = nullptr;
    __nv_bfloat16* d_vis_tmp = nullptr;
    __nv_bfloat16* d_vis_qkv = nullptr;
    __nv_bfloat16* d_vis_mlp = nullptr;
    __nv_bfloat16* d_vis_merge = nullptr;
    __nv_bfloat16* d_vis_ad1 = nullptr;
    __nv_bfloat16* d_vis_ad2 = nullptr;
    __nv_bfloat16* d_vis_out = nullptr;
    __half* d_vis_q = nullptr;
    __half* d_vis_k = nullptr;
    __half* d_vis_v = nullptr;
    uint8_t* d_vis_act_fp8 = nullptr;
    uint8_t* d_vis_act_swz = nullptr;
    uint8_t* d_vis_act_fp4 = nullptr;
    uint8_t* d_vis_act_fp4_swz = nullptr;
    int32_t* d_vis_win_idx = nullptr;
    int32_t* d_vis_rev_idx = nullptr;
    int32_t* d_vis_shuf_idx = nullptr;
    int32_t* d_vis_cu_seq = nullptr;
    int32_t* d_vis_cu_win = nullptr;
    int32_t* d_vis_pos_hw = nullptr;
    int32_t* d_vis_interp_idx = nullptr;
    float* d_vis_interp_w = nullptr;
    __nv_bfloat16* d_mm_splice = nullptr;
    int32_t* d_mm_pos_map = nullptr;
    size_t d_mm_splice_cap = 0;
    size_t d_mm_pos_map_cap = 0;
    bool mm_splice_active = false;
    size_t vis_cap_patches = 0;

    uint8_t* d_swa_arena = nullptr;
    float* d_target_swa_scales = nullptr;
    float* d_df_swa_scales = nullptr;
    uint8_t* d_swa_stage_kv = nullptr;
    float* d_swa_stage_sc = nullptr;
    size_t target_swa_bytes = 0;
    size_t draft_swa_bytes = 0;
    size_t swa_slot_stride_bytes = 0;
    size_t target_swa_layer_bytes = 0;
    size_t df_swa_layer_bytes = 0;

    bool used_vmm = false;
    CUdeviceptr vmm_va = 0;
    size_t vmm_reserved_bytes = 0;
    size_t vmm_mapped_bytes = 0;
    size_t global_page_bytes = 0;
    int max_logical_pages = 0;
    int max_phys_pages = 0;
    int next_new_phys = 0;
    uint8_t* d_global_kv = nullptr;
    float* d_global_kv_scales = nullptr;
    int32_t* d_page_table = nullptr;
    int32_t* h_pt_pin = nullptr;
    std::vector<int32_t> h_page_table;
    std::vector<int32_t> phys_refcount;
    std::vector<int32_t> free_phys_pages;
    std::vector<CUmemGenericAllocationHandle> vmm_handles;

    uint32_t* d_tok_ids = nullptr;
    int32_t* d_batch_slots = nullptr;
    int32_t* d_batch_pos = nullptr;
    float* d_b_temps = nullptr;
    float* d_b_top_ps = nullptr;
    int32_t* d_b_top_ks = nullptr;
    float* d_b_min_ps = nullptr;
    uint64_t* d_b_seeds = nullptr;
    uint32_t* d_seen_toks = nullptr;
    __nv_bfloat16* d_h = nullptr;
    __nv_bfloat16* d_x = nullptr;
    __half* d_x_h16 = nullptr;
    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    __half* d_attn_out_h16 = nullptr;
    __nv_bfloat16* d_ffn_mid = nullptr;
    __half* d_ffn_mid_h16 = nullptr;
    __nv_bfloat16* d_branch_out = nullptr;
    __nv_bfloat16* d_qkvg_bf16 = nullptr;
    __nv_bfloat16* d_ffn_gu_out = nullptr;
    uint8_t* d_act_fp4 = nullptr;
    uint8_t* d_act_swz = nullptr;
    uint8_t* d_act_pt = nullptr;
    uint8_t* d_act_s_flat = nullptr;
    uint8_t* d_scratch_slab = nullptr;
    float* d_part_o = nullptr;
    float* d_part_m = nullptr;
    float* d_part_l = nullptr;
    float* d_logits = nullptr;
    __nv_bfloat16* d_lm_bf16 = nullptr;
    uint8_t* d_extra_swz = nullptr;
    float* d_am_val = nullptr;
    uint32_t* d_am_idx = nullptr;
    float* d_topk_val = nullptr;
    uint32_t* d_topk_idx = nullptr;
    uint32_t* d_out_toks = nullptr;
    uint32_t* h_out_toks_pin = nullptr;
    C1GraphArgs* h_c1_args = nullptr;
    C1GraphArgs* d_c1_args = nullptr;
    cudaGraphExec_t c1_greedy_graph = nullptr;
    cudaGraphExec_t c1_sample_graphs[4] = {};
    int c1_sample_graph_ks[4] = {};
    int c1_sample_graph_lru[4] = {};
    uint64_t c1_sample_clock = 0;

    __nv_bfloat16* d_taps = nullptr;
    __half* d_df_taps_h16 = nullptr;
    __nv_bfloat16* d_df_ctx_h = nullptr;
    __half* d_df_ctx_h_h16 = nullptr;
    __nv_bfloat16* d_df_qkv = nullptr;
    __nv_bfloat16* d_df_q = nullptr;
    __nv_bfloat16* d_df_k_blk = nullptr;
    __nv_bfloat16* d_df_v_blk = nullptr;
    __nv_bfloat16* d_df_h = nullptr;
    float* d_df_conv_delta = nullptr;
    __nv_bfloat16* d_df_conv_delta_bf16 = nullptr;
    float* d_df_cand_val = nullptr;
    uint32_t* d_df_cand_idx = nullptr;
    __nv_bfloat16* d_df_h_proj_bf16 = nullptr;
    uint32_t* d_df_in_toks = nullptr;
    uint32_t* d_df_draft = nullptr;
    float* d_df_q_probs = nullptr;
    uint32_t* d_df_q_idx = nullptr;
    int32_t* d_df_q_n = nullptr;
    int32_t* d_df_n_emit = nullptr;
    int32_t* d_df_n_acc = nullptr;
    uint32_t* d_df_anchors = nullptr;
    int32_t* d_df_slot_ids = nullptr;
    int32_t* d_df_ctx_end = nullptr;
    int32_t* d_df_write_mask = nullptr;
    uint32_t* h_df_in_toks_pin = nullptr;
    int32_t* h_df_n_emit_pin = nullptr;
    int32_t* h_df_n_acc_pin = nullptr;
    uint32_t* h_df_anchors_pin = nullptr;
    int32_t* h_df_slot_ids_pin = nullptr;
    int32_t* h_df_ctx_end_pin = nullptr;
    int32_t* h_b_slots_pin = nullptr;
    int32_t* h_b_pos_pin = nullptr;
    float* h_b_temps_pin = nullptr;
    float* h_b_top_ps_pin = nullptr;
    int32_t* h_b_top_ks_pin = nullptr;
    float* h_b_min_ps_pin = nullptr;
    uint64_t* h_b_seeds_pin = nullptr;
    float* d_b_rep_pen = nullptr;
    float* d_b_freq_pen = nullptr;
    float* d_b_pres_pen = nullptr;
    uint32_t* d_b_seen_toks = nullptr;
    int32_t* d_b_n_seen = nullptr;
    float* h_b_rep_pen_pin = nullptr;
    float* h_b_freq_pen_pin = nullptr;
    float* h_b_pres_pen_pin = nullptr;
    uint32_t* h_b_seen_toks_pin = nullptr;
    int32_t* h_b_n_seen_pin = nullptr;
    cudaEvent_t ev_gctx_pf[kGreenRungs] = {};
    cudaEvent_t ev_gctx_dec[kGreenRungs] = {};
    cudaEvent_t ev_main_ready = nullptr;
    uint64_t df_graph_hits = 0;
    uint64_t df_graph_misses = 0;
    uint64_t bdf_fallbacks = 0;
    float* d_df_cand_part_val = nullptr;
    uint32_t* d_df_cand_part_idx = nullptr;
    float* d_df_verify_part_val = nullptr;
    uint32_t* d_df_verify_part_idx = nullptr;
    float* d_df_verify_val = nullptr;
    uint32_t* d_df_verify_idx = nullptr;
    int df_ctx_len[kMaxBatchSlots] = {};
    cublasLtHandle_t cublaslt = nullptr;
    void* d_lt_ws = nullptr;
    void* d_dec_lt_ws = nullptr;
    std::vector<CachedLtPlan> lt_plans;
    std::vector<LtCacheRecord> lt_cache_recs;
    std::string lt_cache_path;
    bool lt_cache_dirty = false;
    bool lt_boot_phase = true;
    int lt_cache_hits = 0;
    int lt_cache_misses = 0;
    std::mutex lt_mu;
    std::mutex cow_mu;

    cublasLtMatmulDesc_t g_desc_t[kLayers][4] = {};
    cublasLtMatmulDesc_t g_desc_df[kDfLayers][4] = {};
    cublasLtMatmulDesc_t g_desc_lm = nullptr;
    bool g_descs_ready = false;
    DfGraphEntry df_graphs[32];
    uint64_t df_graph_clock = 0;
    BdfGraphEntry bdf_graphs[32];
    uint64_t bdf_graph_clock = 0;

    uint32_t* d_dec_tok_ids = nullptr;
    int32_t* d_dec_batch_slots = nullptr;
    int32_t* d_dec_batch_pos = nullptr;
    float* d_dec_b_temps = nullptr;
    float* d_dec_b_top_ps = nullptr;
    int32_t* d_dec_b_top_ks = nullptr;
    float* d_dec_b_min_ps = nullptr;
    uint64_t* d_dec_b_seeds = nullptr;
    __nv_bfloat16* d_dec_h = nullptr;
    __nv_bfloat16* d_dec_x = nullptr;
    __half* d_dec_x_h16 = nullptr;
    __nv_bfloat16* d_dec_q = nullptr;
    __nv_bfloat16* d_dec_attn_out = nullptr;
    __half* d_dec_attn_out_h16 = nullptr;
    __nv_bfloat16* d_dec_ffn_mid = nullptr;
    __half* d_dec_ffn_mid_h16 = nullptr;
    __nv_bfloat16* d_dec_branch_out = nullptr;
    __nv_bfloat16* d_dec_qkvg_bf16 = nullptr;
    __nv_bfloat16* d_dec_ffn_gu_out = nullptr;
    uint8_t* d_dec_act_fp4 = nullptr;
    uint8_t* d_dec_act_swz = nullptr;
    uint8_t* d_dec_act_pt = nullptr;
    uint8_t* d_dec_act_s_flat = nullptr;
    float* d_dec_part_o = nullptr;
    float* d_dec_part_m = nullptr;
    float* d_dec_part_l = nullptr;
    float* d_dec_logits = nullptr;
    __nv_bfloat16* d_dec_lm_bf16 = nullptr;
    float* d_dec_am_val = nullptr;
    uint32_t* d_dec_am_idx = nullptr;
    float* d_dec_topk_val = nullptr;
    uint32_t* d_dec_topk_idx = nullptr;
    uint32_t* d_dec_out_toks = nullptr;
    uint32_t* h_dec_out_toks_pin = nullptr;

    struct HostSnap {
        bool valid = false;
        int seq_len = 0;
        uint8_t* swa_pin = nullptr;
        float* sc_pin = nullptr;
        std::vector<int32_t> global_pages;
    };
    std::vector<HostSnap> snaps;
    uint8_t* d_snap_bounce[2] = {};
    float* d_snap_sc_bounce[2] = {};
    cudaEvent_t ev_bounce_staged[2] = {};
    cudaEvent_t ev_bounce_done[2] = {};
    int snap_bounce_cursor = 0;
    size_t swa_scales_elems = 0;

    bool check_cuda(cudaError_t e, const char* tag) {
        if (e != cudaSuccess) {
            fprintf(stderr, "MG5090 CUDA ERROR at %s: %s\n", tag, cudaGetErrorString(e));
            poisoned = true;
            return false;
        }
        return true;
    }

    cublasLtMatmulDesc_t make_fp4_desc(const void* psW, const void* psX) {
        cublasLtMatmulDesc_t d = nullptr;
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return nullptr;
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &psW, sizeof(psW));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &psX, sizeof(psX));
        return d;
    }

    void init_fixed_graph_descs() {
        if (g_descs_ready || !df_loaded) return;
        for (int l = 0; l < kLayers; ++l) {
            g_desc_t[l][0] = make_fp4_desc(layers[l].qkvg.s_swz, d_act_swz);
            g_desc_t[l][1] = make_fp4_desc(layers[l].o.s_swz, d_act_swz);
            g_desc_t[l][2] = make_fp4_desc(layers[l].ffn_gu.s_swz, d_act_swz);
            g_desc_t[l][3] = make_fp4_desc(layers[l].ffn_down.s_swz, d_act_swz);
        }
        for (int dl = 0; dl < kDfLayers; ++dl) {
            g_desc_df[dl][0] = make_fp4_desc(df_layers[dl].qkv.s_swz, d_act_swz);
            g_desc_df[dl][1] = make_fp4_desc(df_layers[dl].o.s_swz, d_act_swz);
            g_desc_df[dl][2] = make_fp4_desc(df_layers[dl].ffn_gu.s_swz, d_act_swz);
            g_desc_df[dl][3] = make_fp4_desc(df_layers[dl].ffn_down.s_swz, d_act_swz);
        }
        g_desc_lm = make_fp4_desc(lm_head.s_swz, d_act_swz);
        g_descs_ready = true;
    }

    void load_lt_cache(const char* mgbin_path) {
        if (const char* envp = getenv("MG5090_LT_CACHE"); envp && envp[0]) {
            lt_cache_path = envp;
        } else {
            std::string p(mgbin_path ? mgbin_path : "");
            if (p.rfind("/dev/shm/", 0) == 0) {
                if (const char* home = getenv("HOME"); home && home[0]) {
                    std::string dir = std::string(home) + "/.cache/muse-glimmer-5090";
                    lt_cache_path = dir + "/lt_plan_cache.bin";
                }
            }
            if (lt_cache_path.empty() && !p.empty()) {
                size_t sl = p.find_last_of('/');
                lt_cache_path = (sl != std::string::npos ? p.substr(0, sl + 1) : std::string("./")) + "lt_plan_cache.bin";
            }
        }
        if (lt_cache_path.empty()) return;
        FILE* f = fopen(lt_cache_path.c_str(), "rb");
        if (!f) return;
        LtCacheHeader hdr{};
        cudaDeviceProp prop{};
        int rtv = 0;
        if (fread(&hdr, sizeof(hdr), 1, f) != 1 ||
            memcmp(hdr.magic, "MGLTC001", 8) != 0 ||
            hdr.version != 2 ||
            hdr.count > 4096 ||
            cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
            cudaRuntimeGetVersion(&rtv) != cudaSuccess ||
            hdr.cuda_rt_ver != rtv ||
            hdr.cublaslt_ver != (int32_t)cublasLtGetVersion() ||
            hdr.sm_major != prop.major ||
            hdr.sm_minor != prop.minor ||
            strncmp(hdr.gpu_name, prop.name, sizeof(hdr.gpu_name) - 1) != 0) {
            fclose(f);
            return;
        }
        lt_cache_recs.resize(hdr.count);
        if (hdr.count > 0 && fread(lt_cache_recs.data(), sizeof(LtCacheRecord), hdr.count, f) != hdr.count) {
            lt_cache_recs.clear();
        }
        fclose(f);
    }

    void save_lt_cache() {
        std::lock_guard<std::mutex> lk(lt_mu);
        if (!lt_cache_dirty || lt_cache_path.empty()) return;
#if defined(__linux__)
        size_t sl = lt_cache_path.find_last_of('/');
        if (sl != std::string::npos && sl > 0) {
            std::string dir = lt_cache_path.substr(0, sl);
            std::string cur;
            for (size_t i = 0; i < dir.size(); ++i) {
                cur.push_back(dir[i]);
                if (dir[i] == '/' && cur.size() > 1) mkdir(cur.c_str(), 0755);
            }
            mkdir(dir.c_str(), 0755);
        }
#endif
        cudaDeviceProp prop{};
        int rtv = 0;
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || cudaRuntimeGetVersion(&rtv) != cudaSuccess) return;
        LtCacheHeader hdr{};
        memcpy(hdr.magic, "MGLTC001", 8);
        hdr.version = 2;
        hdr.count = (uint32_t)lt_cache_recs.size();
        hdr.cuda_rt_ver = rtv;
        hdr.cublaslt_ver = (int32_t)cublasLtGetVersion();
        hdr.sm_major = prop.major;
        hdr.sm_minor = prop.minor;
        strncpy(hdr.gpu_name, prop.name, sizeof(hdr.gpu_name) - 1);
        std::string tmp = lt_cache_path + ".tmp";
        FILE* f = fopen(tmp.c_str(), "wb");
        if (!f) return;
        bool ok = fwrite(&hdr, sizeof(hdr), 1, f) == 1 &&
                  (lt_cache_recs.empty() || fwrite(lt_cache_recs.data(), sizeof(LtCacheRecord), lt_cache_recs.size(), f) == lt_cache_recs.size());
        fclose(f);
        if (ok) {
            rename(tmp.c_str(), lt_cache_path.c_str());
            lt_cache_dirty = false;
        } else {
            remove(tmp.c_str());
        }
    }

    CachedLtPlan* get_lt_plan(int M_pad, int N, int K, int kind) {
        std::lock_guard<std::mutex> lk(lt_mu);
        for (auto& p : lt_plans) {
            if (p.valid && p.key_m == M_pad && p.key_n == N && p.key_k == K && p.kind == kind) return &p;
        }
        CachedLtPlan cp;
        cp.key_m = M_pad; cp.key_n = N; cp.key_k = K; cp.kind = kind;
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&cp.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return nullptr;
        cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        if (kind == 1) {
            int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
            cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
            const void* dummy_ptr = d_act_swz ? d_act_swz : reinterpret_cast<const void*>(0x10000ULL);
            const void* dummy_dec = d_dec_act_swz ? d_dec_act_swz : dummy_ptr;
            cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr));
            cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr));
            cp.desc_dec = make_fp4_desc(dummy_ptr, dummy_dec);
            cublasLtMatrixLayoutCreate(&cp.lW, CUDA_R_4F_E2M1, K, N, K);
            cublasLtMatrixLayoutCreate(&cp.lX, CUDA_R_4F_E2M1, K, M_pad, K);
            cublasLtMatrixLayoutCreate(&cp.lY, CUDA_R_16BF, N, M_pad, N);
        } else if (kind == 2) {
            int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
            cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
            const void* dummy_ptr = d_vis_act_swz ? d_vis_act_swz : (d_act_swz ? d_act_swz : reinterpret_cast<const void*>(0x10000ULL));
            cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr));
            cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr));
            cublasLtMatmulDescCreate(&cp.desc_dec, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(cp.desc_dec, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(cp.desc_dec, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulDescSetAttribute(cp.desc_dec, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
            cublasLtMatmulDescSetAttribute(cp.desc_dec, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
            cublasLtMatmulDescSetAttribute(cp.desc_dec, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr));
            cublasLtMatmulDescSetAttribute(cp.desc_dec, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr));
            cublasLtMatrixLayoutCreate(&cp.lW, CUDA_R_8F_E4M3, K, N, K);
            cublasLtMatrixLayoutCreate(&cp.lX, CUDA_R_8F_E4M3, K, M_pad, K);
            cublasLtMatrixLayoutCreate(&cp.lY, CUDA_R_16BF, N, M_pad, N);
        } else {
            cublasLtMatmulDescCreate(&cp.desc_dec, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(cp.desc_dec, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(cp.desc_dec, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatrixLayoutCreate(&cp.lW, CUDA_R_16BF, K, N, K);
            cublasLtMatrixLayoutCreate(&cp.lX, CUDA_R_16BF, K, M_pad, K);
            cublasLtMatrixLayoutCreate(&cp.lY, CUDA_R_16BF, N, M_pad, N);
        }
        for (const auto& rec : lt_cache_recs) {
            if (rec.m_pad == M_pad && rec.n == N && rec.k == K && rec.kind == kind) {
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(cublaslt, cp.desc, cp.lW, cp.lX, cp.lY, cp.lY, &rec.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.workspaceSize <= (32ULL << 20)) {
                    cp.algo = rec.algo;
                    cp.valid = true;
                    lt_cache_hits++;
                    lt_plans.push_back(cp);
                    return &lt_plans.back();
                }
            }
        }
        lt_cache_misses++;
        int best_i = 0;
        cublasLtMatmulAlgo_t best_algo{};
        bool have_best_algo = false;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = 32ULL << 20;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        cublasLtMatmulHeuristicResult_t heur[32];
        int found = 0;
        const bool do_lt_tune = g_lt_autotune && lt_boot_phase;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(cublaslt, cp.desc, cp.lW, cp.lX, cp.lY, cp.lY, pref, do_lt_tune && (kind == 1 || kind == 0) ? 32 : 1, heur, &found);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs != CUBLAS_STATUS_SUCCESS || found == 0) {
            fprintf(stderr, "MG5090_LT_HEUR_FAIL kind=%d M=%d N=%d K=%d st=%d found=%d\n", kind, M_pad, N, K, (int)hs, found);
            cublasLtMatrixLayoutDestroy(cp.lW);
            cublasLtMatrixLayoutDestroy(cp.lX);
            cublasLtMatrixLayoutDestroy(cp.lY);
            cublasLtMatmulDescDestroy(cp.desc);
            if (cp.desc_dec) cublasLtMatmulDescDestroy(cp.desc_dec);
            return nullptr;
        }
        if (do_lt_tune && kind == 1 && found > 1 && d_weights && d_act_fp4 && d_extra_swz && d_lt_ws) {
            size_t need_y = (size_t)M_pad * N * sizeof(__nv_bfloat16);
            size_t cap_lm = (size_t)128 * kVocab * sizeof(__nv_bfloat16);
            size_t cap_gu = (size_t)kMaxPrefillTok * (2 * kFfn) * sizeof(__nv_bfloat16);
            __nv_bfloat16* tune_y = (d_lm_bf16 && need_y <= cap_lm)
                ? d_lm_bf16
                : ((d_ffn_gu_out && need_y <= cap_gu) ? d_ffn_gu_out : nullptr);
            size_t need_x = (size_t)M_pad * (K >> 1);
            size_t cap_x = (size_t)kMaxPrefillTok * (kFfn / 2);
            size_t need_w = (size_t)N * (K >> 1);
            size_t step_w = (need_w + 4095ULL) & ~4095ULL;
            int copies = (step_w > 0 && step_w <= data_len) ? (int)std::min<size_t>(16, data_len / step_w) : 1;
            if (tune_y && need_x <= cap_x && need_w <= data_len) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                float alpha = 1.0f, beta = 0.0f;
                const void* psw = d_extra_swz;
                const void* psx = d_act_swz;
                cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &psw, sizeof(psw));
                cublasLtMatmulDescSetAttribute(cp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &psx, sizeof(psx));
                float best_ms = 1e30f;
                float h0_ms = -1.0f;
                const int reps = (copies >= 8) ? 16 : 8;
                for (int i = 0; i < found; ++i) {
                    if (cublasLtMatmul(cublaslt, cp.desc, &alpha, d_weights, cp.lW, d_act_fp4, cp.lX, &beta,
                                       tune_y, cp.lY, tune_y, cp.lY, &heur[i].algo, d_lt_ws, ws, stream) != CUBLAS_STATUS_SUCCESS) continue;
                    cudaStreamSynchronize(stream);
                    cudaEventRecord(e0, stream);
                    for (int r = 0; r < reps; ++r) {
                        size_t off_w = (size_t)(r % copies) * step_w;
                        cublasLtMatmul(cublaslt, cp.desc, &alpha, d_weights + off_w, cp.lW, d_act_fp4, cp.lX, &beta,
                                       tune_y, cp.lY, tune_y, cp.lY, &heur[i].algo, d_lt_ws, ws, stream);
                    }
                    cudaEventRecord(e1, stream);
                    cudaEventSynchronize(e1);
                    float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                    if (i == 0) h0_ms = ms / (float)reps;
                    if (ms < best_ms) { best_ms = ms; best_i = i; best_algo = heur[i].algo; have_best_algo = true; }
                }
                cudaEventDestroy(e0); cudaEventDestroy(e1);
                if (best_i != 0) {
                    fprintf(stderr, "MG5090_LT_TUNE M=%d N=%d K=%d pick=%d/%d h0=%.4fms best=%.4fms gain=%.2fx\n",
                            M_pad, N, K, best_i, found, h0_ms, best_ms / (float)reps, (h0_ms > 0) ? (h0_ms / (best_ms / (float)reps)) : 1.0f);
                }
            }
        } else if (do_lt_tune && kind == 0 && d_weights && d_x && d_lm_bf16 && d_lt_ws) {
            size_t need_y = (size_t)M_pad * N * sizeof(__nv_bfloat16);
            size_t cap_y = (size_t)128 * kVocab * sizeof(__nv_bfloat16);
            size_t need_x = (size_t)M_pad * K * sizeof(__nv_bfloat16);
            size_t cap_x = (size_t)kMaxPrefillTok * kDim * sizeof(__nv_bfloat16);
            size_t need_w = (size_t)N * K * sizeof(__nv_bfloat16);
            size_t step_w = (need_w + 4095ULL) & ~4095ULL;
            if (need_y <= cap_y && need_x <= cap_x && need_w <= data_len) {
                std::vector<cublasLtMatmulAlgo_t> cands;
                for (int i = 0; i < found; ++i) cands.push_back(heur[i].algo);
                int ids[256]; int n_ids = 0;
                cublasLtMatmulAlgoGetIds(cublaslt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 256, ids, &n_ids);
                const int sk_list[4] = {1, 2, 4, 8};
                for (int ii = 0; ii < n_ids && cands.size() < 96; ++ii) {
                    cublasLtMatmulAlgo_t base{};
                    if (cublasLtMatmulAlgoInit(cublaslt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, ids[ii], &base) != CUBLAS_STATUS_SUCCESS) continue;
                    size_t ret = 0;
                    int tiles[32] = {0}; int nt = 0;
                    cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_TILE_IDS, tiles, sizeof(tiles), &ret);
                    nt = (int)(ret / sizeof(int));
                    if (nt == 0) nt = 1;
                    int stages[16] = {0}; int ns = 0;
                    cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_STAGES_IDS, stages, sizeof(stages), &ret);
                    ns = (int)(ret / sizeof(int));
                    if (ns == 0) ns = 1;
                    int spk_cap = 0;
                    cublasLtMatmulAlgoCapGetAttribute(&base, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &spk_cap, sizeof(spk_cap), &ret);
                    for (int ti = 0; ti < std::min(nt, 4) && cands.size() < 96; ++ti) {
                        for (int si = 0; si < std::min(ns, 2) && cands.size() < 96; ++si) {
                            for (int sk : sk_list) {
                                if (sk > 1 && !spk_cap) continue;
                                cublasLtMatmulAlgo_t a = base;
                                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tiles[ti], sizeof(tiles[ti]));
                                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages[si], sizeof(stages[si]));
                                if (sk > 1) {
                                    int rm = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                                    cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
                                    cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rm, sizeof(rm));
                                }
                                cublasLtMatmulHeuristicResult_t chk{};
                                if (cublasLtMatmulAlgoCheck(cublaslt, cp.desc, cp.lW, cp.lX, cp.lY, cp.lY, &a, &chk) == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws) {
                                    cands.push_back(a);
                                }
                            }
                        }
                    }
                }
                int copies = (step_w > 0 && step_w <= data_len) ? (int)std::min<size_t>(16, data_len / step_w) : 1;
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                float alpha = 1.0f, beta = 0.0f;
                float best_ms = 1e30f;
                float h0_ms = -1.0f;
                const int reps = (copies >= 8) ? 16 : 8;
                for (size_t i = 0; i < cands.size(); ++i) {
                    if (cublasLtMatmul(cublaslt, cp.desc, &alpha, d_weights, cp.lW, d_x, cp.lX, &beta,
                                       d_lm_bf16, cp.lY, d_lm_bf16, cp.lY, &cands[i], d_lt_ws, ws, stream) != CUBLAS_STATUS_SUCCESS) continue;
                    cudaStreamSynchronize(stream);
                    cudaEventRecord(e0, stream);
                    for (int r = 0; r < reps; ++r) {
                        size_t off_w = (size_t)(r % copies) * step_w;
                        cublasLtMatmul(cublaslt, cp.desc, &alpha, d_weights + off_w, cp.lW, d_x, cp.lX, &beta,
                                       d_lm_bf16, cp.lY, d_lm_bf16, cp.lY, &cands[i], d_lt_ws, ws, stream);
                    }
                    cudaEventRecord(e1, stream);
                    cudaEventSynchronize(e1);
                    float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                    if (i == 0) h0_ms = ms / (float)reps;
                    if (ms < best_ms) { best_ms = ms; best_i = (int)i; best_algo = cands[i]; have_best_algo = true; }
                }
                cudaEventDestroy(e0); cudaEventDestroy(e1);
                if (best_i != 0) {
                    fprintf(stderr, "MG5090_LT_TUNE_BF16 M=%d N=%d K=%d pick=%d/%zu h0=%.4fms best=%.4fms gain=%.2fx\n",
                            M_pad, N, K, best_i, cands.size(), h0_ms, best_ms / (float)reps, (h0_ms > 0) ? (h0_ms / (best_ms / (float)reps)) : 1.0f);
                }
            }
        }
        cp.algo = have_best_algo ? best_algo : heur[best_i].algo;
        cp.valid = true;
        bool updated = false;
        for (auto& rec : lt_cache_recs) {
            if (rec.m_pad == M_pad && rec.n == N && rec.k == K && rec.kind == kind) {
                rec.algo = cp.algo;
                updated = true;
                break;
            }
        }
        if (!updated) lt_cache_recs.push_back(LtCacheRecord{M_pad, N, K, kind, cp.algo});
        lt_cache_dirty = true;
        lt_plans.push_back(cp);
        return &lt_plans.back();
    }

    static inline float get_act_s2(const Nvfp4Ref& w) {
        return (w.input_scale > 0.0f) ? w.input_scale : g_dyn_act_s2;
    }

    bool run_lt_nvfp4_preq(cudaStream_t s, const Nvfp4Ref& w, const uint8_t* x_fp4, const uint8_t* x_swz,
                           __nv_bfloat16* y, int M_pad, int N, int K, float act_s2, bool use_dec = false,
                           cublasLtMatmulDesc_t fixed_desc = nullptr) {
        CachedLtPlan* p = get_lt_plan(M_pad, N, K, 1);
        if (!p || !w.s_swz) return false;
        cublasLtMatmulDesc_t d = fixed_desc ? fixed_desc : (use_dec ? p->desc_dec : p->desc);
        if (!fixed_desc) {
            const void* psW = w.s_swz;
            const void* psX = x_swz;
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &psW, sizeof(psW));
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &psX, sizeof(psX));
        }
        float alpha = w.scale2 * act_s2;
        float beta = 0.0f;
        void* ws_ptr = (use_dec && d_dec_lt_ws) ? d_dec_lt_ws : d_lt_ws;
        cublasStatus_t st = cublasLtMatmul(cublaslt, d, &alpha, w.w, p->lW, x_fp4, p->lX, &beta,
                                           y, p->lY, y, p->lY, &p->algo, ws_ptr, 32ULL << 20, s);
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool run_lt_nvfp4(cudaStream_t s, const Nvfp4Ref& w, const uint8_t* x_fp4, const uint8_t* x_swz,
                      __nv_bfloat16* y, int M_pad, int N, int K, bool use_dec = false,
                      cublasLtMatmulDesc_t fixed_desc = nullptr) {
        CachedLtPlan* p = get_lt_plan(M_pad, N, K, 1);
        if (!p || !w.s_swz || w.input_scale <= 0.0f) return false;
        cublasLtMatmulDesc_t d = fixed_desc ? fixed_desc : (use_dec ? p->desc_dec : p->desc);
        if (!fixed_desc) {
            const void* psW = w.s_swz;
            const void* psX = x_swz;
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &psW, sizeof(psW));
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &psX, sizeof(psX));
        }
        float alpha = w.scale2 * w.input_scale;
        float beta = 0.0f;
        void* ws_ptr = (use_dec && d_dec_lt_ws) ? d_dec_lt_ws : d_lt_ws;
        cublasStatus_t st = cublasLtMatmul(cublaslt, d, &alpha, w.w, p->lW, x_fp4, p->lX, &beta,
                                           y, p->lY, y, p->lY, &p->algo, ws_ptr, 32ULL << 20, s);
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool run_lt_nvfp4_dyn(cudaStream_t s, const Nvfp4Ref& w, const __nv_bfloat16* x,
                          __nv_bfloat16* y, int M, int M_pad, int N, int K,
                          bool use_dec = false, cublasLtMatmulDesc_t fixed_desc = nullptr,
                          float act_s2_override = 0.0f) {
        if (!w.s_swz) return false;
        uint8_t* afp4 = (use_dec && d_dec_act_fp4) ? d_dec_act_fp4 : d_act_fp4;
        uint8_t* aswz = (use_dec && d_dec_act_swz) ? d_dec_act_swz : d_act_swz;
        void* ws_ptr = (use_dec && d_dec_lt_ws) ? d_dec_lt_ws : d_lt_ws;
        float act_s2 = (act_s2_override > 0.0f) ? act_s2_override : ((w.input_scale > 0.0f) ? w.input_scale : g_dyn_act_s2);
        int q_blocks = (M * (K >> 4) + 255) / 256;
        launch_pdl(s, dim3(q_blocks), dim3(256), 0,
                   mg5090_quant_bf16_to_nvfp4_swz_kernel, x, afp4, aswz, act_s2, M, M_pad, K);
        CachedLtPlan* p = get_lt_plan(M_pad, N, K, 1);
        if (!p) return false;
        cublasLtMatmulDesc_t d = fixed_desc ? fixed_desc : (use_dec ? p->desc_dec : p->desc);
        if (!fixed_desc) {
            const void* psW = w.s_swz;
            const void* psX = aswz;
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &psW, sizeof(psW));
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &psX, sizeof(psX));
        }
        float alpha = w.scale2 * act_s2;
        float beta = 0.0f;
        cublasStatus_t st = cublasLtMatmul(cublaslt, d, &alpha, w.w, p->lW, afp4, p->lX, &beta,
                                           y, p->lY, y, p->lY, &p->algo, ws_ptr, 32ULL << 20, s);
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool run_lt_bf16_direct(cudaStream_t s, const __nv_bfloat16* w, const __nv_bfloat16* x,
                            __nv_bfloat16* y, int M, int N, int K, bool use_dec = false) {
        CachedLtPlan* p = get_lt_plan(M, N, K, 0);
        if (!p) return false;
        cublasLtMatmulDesc_t d = use_dec ? p->desc_dec : p->desc;
        void* ws_ptr = (use_dec && d_dec_lt_ws) ? d_dec_lt_ws : d_lt_ws;
        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasLtMatmul(cublaslt, d, &alpha, w, p->lW, x, p->lX, &beta,
                                           y, p->lY, y, p->lY, &p->algo, ws_ptr, 32ULL << 20, s);
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool run_lt_mxfp8_preq(cudaStream_t s, const Mxfp8Ref& w, const uint8_t* x_fp8, const uint8_t* x_swz,
                           __nv_bfloat16* y, int M_pad, int N, int K) {
        CachedLtPlan* p = get_lt_plan(M_pad, N, K, 2);
        if (!p || !w.w || !w.s_swz) return false;
        const void* psW = w.s_swz;
        const void* psX = x_swz;
        cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &psW, sizeof(psW));
        cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &psX, sizeof(psX));
        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasLtMatmul(cublaslt, p->desc, &alpha, w.w, p->lW, x_fp8, p->lX, &beta,
                                           y, p->lY, y, p->lY, &p->algo, d_lt_ws, 32ULL << 20, s);
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool ensure_vis_scratch(size_t need_patches) {
        if (need_patches <= vis_cap_patches && d_vis_h) return true;
        size_t cap = std::max<size_t>(align_up_i((int)need_patches, 128), 1024);
        size_t cap_m = (cap + 3) / 4;
        if (d_vis_patches) {
            cudaFree(d_vis_patches); cudaFree(d_vis_h); cudaFree(d_vis_tmp);
            cudaFree(d_vis_qkv); cudaFree(d_vis_mlp); cudaFree(d_vis_merge);
            cudaFree(d_vis_ad1); cudaFree(d_vis_ad2); cudaFree(d_vis_out);
            cudaFree(d_vis_q); cudaFree(d_vis_k); cudaFree(d_vis_v);
            cudaFree(d_vis_act_fp8); cudaFree(d_vis_act_swz);
            cudaFree(d_vis_act_fp4); cudaFree(d_vis_act_fp4_swz);
            cudaFree(d_vis_win_idx); cudaFree(d_vis_rev_idx); cudaFree(d_vis_shuf_idx);
            cudaFree(d_vis_cu_seq); cudaFree(d_vis_cu_win); cudaFree(d_vis_pos_hw);
            cudaFree(d_vis_interp_idx); cudaFree(d_vis_interp_w);
        }
        bool ok = true;
        ok &= check_cuda(cudaMalloc(&d_vis_patches, cap * kVisPatchDim * sizeof(__nv_bfloat16)), "vis_p");
        ok &= check_cuda(cudaMalloc(&d_vis_h, cap * kVisDim * sizeof(__nv_bfloat16)), "vis_h");
        ok &= check_cuda(cudaMalloc(&d_vis_tmp, cap * kVisDim * sizeof(__nv_bfloat16)), "vis_tmp");
        ok &= check_cuda(cudaMalloc(&d_vis_qkv, cap * kVisQkvDim * sizeof(__nv_bfloat16)), "vis_qkv");
        ok &= check_cuda(cudaMalloc(&d_vis_mlp, cap * kVisMlpDim * sizeof(__nv_bfloat16)), "vis_mlp");
        ok &= check_cuda(cudaMalloc(&d_vis_merge, cap_m * kVisMergeDim * sizeof(__nv_bfloat16)), "vis_m");
        ok &= check_cuda(cudaMalloc(&d_vis_ad1, cap_m * kVisAdapterDim * sizeof(__nv_bfloat16)), "vis_a1");
        ok &= check_cuda(cudaMalloc(&d_vis_ad2, cap_m * kVisAdapterDim * sizeof(__nv_bfloat16)), "vis_a2");
        ok &= check_cuda(cudaMalloc(&d_vis_out, cap_m * kDim * sizeof(__nv_bfloat16)), "vis_o");
        ok &= check_cuda(cudaMalloc(&d_vis_q, cap * kVisHeads * kVisHeadDim * sizeof(__half)), "vis_q");
        ok &= check_cuda(cudaMalloc(&d_vis_k, cap * kVisHeads * kVisHeadDim * sizeof(__half)), "vis_k");
        ok &= check_cuda(cudaMalloc(&d_vis_v, cap * kVisHeads * kVisHeadDim * sizeof(__half)), "vis_v");
        ok &= check_cuda(cudaMalloc(&d_vis_act_fp8, cap * kVisMlpDim), "vis_f8");
        ok &= check_cuda(cudaMalloc(&d_vis_act_swz, cap * (kVisMlpDim / 32) + 65536), "vis_f8s");
        ok &= check_cuda(cudaMalloc(&d_vis_act_fp4, cap * (kVisDim / 2)), "vis_f4");
        ok &= check_cuda(cudaMalloc(&d_vis_act_fp4_swz, cap * (kVisDim / 16) + 65536), "vis_f4s");
        ok &= check_cuda(cudaMalloc(&d_vis_win_idx, cap * sizeof(int32_t)), "vis_wi");
        ok &= check_cuda(cudaMalloc(&d_vis_rev_idx, cap * sizeof(int32_t)), "vis_ri");
        ok &= check_cuda(cudaMalloc(&d_vis_shuf_idx, cap * sizeof(int32_t)), "vis_si");
        ok &= check_cuda(cudaMalloc(&d_vis_cu_seq, 512 * sizeof(int32_t)), "vis_cs");
        ok &= check_cuda(cudaMalloc(&d_vis_cu_win, 4096 * sizeof(int32_t)), "vis_cw");
        ok &= check_cuda(cudaMalloc(&d_vis_pos_hw, cap * 2 * sizeof(int32_t)), "vis_phw");
        ok &= check_cuda(cudaMalloc(&d_vis_interp_idx, cap * 4 * sizeof(int32_t)), "vis_ii");
        ok &= check_cuda(cudaMalloc(&d_vis_interp_w, cap * 4 * sizeof(float)), "vis_iw");
        if (!ok) return false;
        cudaMemset(d_vis_act_fp8, 0, cap * kVisMlpDim);
        cudaMemset(d_vis_act_swz, 127, cap * (kVisMlpDim / 32) + 65536);
        cudaMemset(d_vis_act_fp4, 0, cap * (kVisDim / 2));
        cudaMemset(d_vis_act_fp4_swz, 0, cap * (kVisDim / 16) + 65536);
        vis_cap_patches = cap;
        return true;
    }

    int run_vision_encoder(
        cudaStream_t s, const float* patches_f32, int n_patches,
        const int32_t* win_idx, const int32_t* rev_idx, const int32_t* shuf_idx,
        const int32_t* cu_seq, int n_seq, const int32_t* cu_win, int n_win,
        const int32_t* pos_hw, const int32_t* interp_idx, const float* interp_w,
        uint16_t* out_bf16_host, int* out_merged_tokens) {
        if (!vis_loaded || n_patches <= 0 || (n_patches % 4) != 0) return -1;
        if (!ensure_vis_scratch((size_t)n_patches)) return -2;
        if (n_seq > 511 || n_win > 4095) return -3;
        int m_pad = align_up_i(n_patches, 128);
        int n_merged = n_patches / 4;
        std::vector<__nv_bfloat16> h_p((size_t)n_patches * kVisPatchDim);
        auto fail_vis = [&](int rc) -> int {
            cudaStreamSynchronize(s);
            return rc;
        };
        for (size_t i = 0; i < h_p.size(); ++i) h_p[i] = __float2bfloat16_rn(patches_f32[i]);
        cudaMemcpyAsync(d_vis_patches, h_p.data(), h_p.size() * 2, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_vis_win_idx, win_idx, (size_t)n_patches * 4, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_vis_rev_idx, rev_idx, (size_t)n_patches * 4, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_vis_shuf_idx, shuf_idx, (size_t)n_patches * 4, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_vis_cu_seq, cu_seq, (size_t)(n_seq + 1) * 4, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_vis_cu_win, cu_win, (size_t)(n_win + 1) * 4, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_vis_pos_hw, pos_hw, (size_t)n_patches * 8, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_vis_interp_idx, interp_idx, (size_t)n_patches * 16, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_vis_interp_w, interp_w, (size_t)n_patches * 16, cudaMemcpyHostToDevice, s);

        if (!run_lt_bf16_direct(s, vis_patch_embed, d_vis_patches, d_vis_tmp, n_patches, kVisDim, kVisPatchDim)) return fail_vis(-4);
        launch_pdl(s, dim3(n_patches), dim3(256), 0, mg5090_vis_add_pos_embed_kernel, d_vis_tmp, vis_pos_embed, d_vis_interp_idx, d_vis_interp_w, n_patches);
        launch_pdl(s, dim3(n_patches), dim3(256), 0, mg5090_vis_layernorm_mxfp8_kernel, d_vis_tmp, vis_ln_pre_w, vis_ln_pre_b, d_vis_tmp, (uint8_t*)nullptr, (uint8_t*)nullptr, n_patches, kVisDim, kVisEps);
        launch_pdl(s, dim3(n_patches), dim3(256), 0, mg5090_vis_gather_bf16_kernel, d_vis_tmp, d_vis_h, d_vis_win_idx, n_patches, kVisDim);

        int max_win_len = 0;
        for (int i = 0; i < n_win; ++i) max_win_len = std::max(max_win_len, cu_win[i + 1] - cu_win[i]);
        int max_full_len = 0;
        for (int i = 0; i < n_seq; ++i) max_full_len = std::max(max_full_len, cu_seq[i + 1] - cu_seq[i]);

        for (int vl = 0; vl < kVisLayers; ++vl) {
            const VisLayerW& vw = vis_layers[vl];
            bool is_full = (vl == 49) || ((vl & 3) == 3);
            launch_pdl(s, dim3(n_patches), dim3(256), 0, mg5090_vis_layernorm_mxfp8_kernel, d_vis_h, vw.norm1_w, vw.norm1_b, (__nv_bfloat16*)nullptr, d_vis_act_fp8, d_vis_act_swz, n_patches, kVisDim, kVisEps);
            if (!run_lt_mxfp8_preq(s, vw.qkv, d_vis_act_fp8, d_vis_act_swz, d_vis_qkv, m_pad, kVisQkvDim, kVisDim)) return fail_vis(-5);
            launch_pdl(s, dim3(n_patches, kVisHeads), dim3(kVisHeadDim), 0, mg5090_vis_qkv_bias_rope_kernel, d_vis_qkv, vw.qkv.b, d_vis_pos_hw, d_vis_q, d_vis_k, d_vis_v, n_patches);
            int n_segs = is_full ? n_seq : n_win;
            int max_len = is_full ? max_full_len : max_win_len;
            const int32_t* cu_ptr = is_full ? d_vis_cu_seq : d_vis_cu_win;
            launch_pdl(s, dim3((max_len + 63) / 64, kVisHeads, n_segs), dim3(128), 0, mg5090_vis_flash_attn_kernel, d_vis_q, d_vis_k, d_vis_v, cu_ptr, n_segs, d_vis_tmp);
            launch_pdl(s, dim3(n_patches), dim3(256), 0, mg5090_vis_quant_mxfp8_swz_kernel, d_vis_tmp, d_vis_act_fp8, d_vis_act_swz, n_patches, kVisDim);
            if (!run_lt_mxfp8_preq(s, vw.o, d_vis_act_fp8, d_vis_act_swz, d_vis_tmp, m_pad, kVisDim, kVisDim)) return fail_vis(-6);
            dim3 res_grid((unsigned)n_patches, (unsigned)(((kVisDim >> 1) + 255) / 256));
            launch_pdl(s, res_grid, dim3(256), 0, mg5090_vis_bias_add_res_kernel, d_vis_h, d_vis_tmp, vw.o.b, n_patches, kVisDim);

            launch_pdl(s, dim3(n_patches), dim3(256), 0, mg5090_vis_layernorm_mxfp8_kernel, d_vis_h, vw.norm2_w, vw.norm2_b, d_vis_tmp, (uint8_t*)nullptr, (uint8_t*)nullptr, n_patches, kVisDim, kVisEps);
            {
                float fs2 = g_dyn_act_s2;
                int q_blocks = (n_patches * (kVisDim >> 4) + 255) / 256;
                launch_pdl(s, dim3(q_blocks), dim3(256), 0,
                           mg5090_quant_bf16_to_nvfp4_swz_kernel, d_vis_tmp, d_vis_act_fp4, d_vis_act_fp4_swz, fs2, n_patches, m_pad, kVisDim);
                CachedLtPlan* fp = get_lt_plan(m_pad, kVisMlpDim, kVisDim, 1);
                if (!fp) return fail_vis(-7);
                const void* psW = vw.fc1.s_swz;
                const void* psX = d_vis_act_fp4_swz;
                cublasLtMatmulDescSetAttribute(fp->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &psW, sizeof(psW));
                cublasLtMatmulDescSetAttribute(fp->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &psX, sizeof(psX));
                float alpha = vw.fc1.scale2 * fs2, beta = 0.0f;
                if (cublasLtMatmul(cublaslt, fp->desc, &alpha, vw.fc1.w, fp->lW, d_vis_act_fp4, fp->lX, &beta,
                                   d_vis_mlp, fp->lY, d_vis_mlp, fp->lY, &fp->algo, d_lt_ws, 32ULL << 20, s) != CUBLAS_STATUS_SUCCESS) return fail_vis(-7);
            }
            launch_pdl(s, dim3(n_patches), dim3(256), 0, mg5090_vis_bias_gelu_mxfp8_kernel, d_vis_mlp, vw.fc1_b, d_vis_act_fp8, d_vis_act_swz, n_patches, kVisMlpDim);
            if (!run_lt_mxfp8_preq(s, vw.fc2, d_vis_act_fp8, d_vis_act_swz, d_vis_tmp, m_pad, kVisDim, kVisMlpDim)) return fail_vis(-8);
            launch_pdl(s, res_grid, dim3(256), 0, mg5090_vis_bias_add_res_kernel, d_vis_h, d_vis_tmp, vw.fc2.b, n_patches, kVisDim);
        }

        launch_pdl(s, dim3(n_patches), dim3(256), 0, mg5090_vis_gather_bf16_kernel, d_vis_h, d_vis_tmp, d_vis_rev_idx, n_patches, kVisDim);
        launch_pdl(s, dim3(n_patches), dim3(256), 0, mg5090_vis_layernorm_mxfp8_kernel, d_vis_tmp, vis_ln_post_w, vis_ln_post_b, d_vis_h, (uint8_t*)nullptr, (uint8_t*)nullptr, n_patches, kVisDim, kVisEps);
        launch_pdl(s, dim3(n_merged), dim3(256), 0, mg5090_vis_pixel_shuffle_kernel, d_vis_h, d_vis_shuf_idx, d_vis_merge, n_merged);
        if (!run_lt_bf16_direct(s, vis_adapter_fc1, d_vis_merge, d_vis_ad1, n_merged, kVisAdapterDim, kVisMergeDim)) return fail_vis(-9);
        size_t tot_ad = (size_t)n_merged * kVisAdapterDim;
        launch_pdl(s, dim3((unsigned)((tot_ad + 255) / 256)), dim3(256), 0, mg5090_vis_bias_gelu_bf16_kernel, d_vis_ad1, (const __nv_bfloat16*)nullptr, n_merged, kVisAdapterDim);
        if (!run_lt_bf16_direct(s, vis_adapter_fc2, d_vis_ad1, d_vis_ad2, n_merged, kVisAdapterDim, kVisAdapterDim)) return fail_vis(-10);
        launch_pdl(s, dim3((unsigned)((tot_ad + 255) / 256)), dim3(256), 0, mg5090_vis_bias_gelu_bf16_kernel, d_vis_ad2, (const __nv_bfloat16*)nullptr, n_merged, kVisAdapterDim);
        if (!run_lt_bf16_direct(s, vis_proj, d_vis_ad2, d_vis_out, n_merged, kDim, kVisAdapterDim)) return fail_vis(-11);
        launch_pdl(s, dim3(n_merged), dim3(256), 0, mg5090_vis_rmsnorm_noscale_kernel, d_vis_out, n_merged, kDim, kRmsEps);
        if (out_bf16_host) {
            cudaMemcpyAsync(out_bf16_host, d_vis_out, (size_t)n_merged * kDim * sizeof(uint16_t), cudaMemcpyDeviceToHost, s);
        }
        cudaError_t se = cudaStreamSynchronize(s);
        if (se != cudaSuccess) return -12;
        if (out_merged_tokens) *out_merged_tokens = n_merged;
        return 0;
    }

    bool ensure_vmm_mapped_for_phys(int need_phys) {
        if (!used_vmm) return need_phys <= max_phys_pages;
        size_t want = ((size_t)need_phys * global_page_bytes + ((2ULL << 20) - 1)) & ~((2ULL << 20) - 1);
        if (want > vmm_reserved_bytes) want = vmm_reserved_bytes;
        if (want <= vmm_mapped_bytes) return true;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        size_t chunk = want - vmm_mapped_bytes;
        CUmemGenericAllocationHandle h{};
        if (cuMemCreate(&h, chunk, &prop, 0) != CUDA_SUCCESS) return false;
        if (cuMemMap(vmm_va + vmm_mapped_bytes, chunk, 0, h, 0) != CUDA_SUCCESS) {
            cuMemRelease(h);
            return false;
        }
        CUmemAccessDesc ad{};
        ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        ad.location.id = 0;
        ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess(vmm_va + vmm_mapped_bytes, chunk, &ad, 1) != CUDA_SUCCESS) return false;
        vmm_handles.push_back(h);
        vmm_mapped_bytes = want;
        return true;
    }

    int alloc_phys_page() {
        if (!free_phys_pages.empty()) {
            int p = free_phys_pages.back();
            free_phys_pages.pop_back();
            phys_refcount[p] = 1;
            return p;
        }
        if (next_new_phys >= max_phys_pages) return -1;
        if (!ensure_vmm_mapped_for_phys(next_new_phys + 64)) {
            if (!ensure_vmm_mapped_for_phys(next_new_phys + 1)) return -1;
        }
        int p = next_new_phys++;
        phys_refcount[p] = 1;
        return p;
    }

    void release_phys_page(int p) {
        if (p < 0 || p >= max_phys_pages) return;
        if (phys_refcount[p] > 0) {
            phys_refcount[p]--;
            if (phys_refcount[p] == 0) free_phys_pages.push_back(p);
        }
    }

    void release_slot_pages(int slot) {
        if (slot < 0 || slot >= max_slots) return;
        int32_t* row = h_page_table.data() + (size_t)slot * max_logical_pages;
        for (int lp = 0; lp < max_logical_pages; ++lp) {
            if (row[lp] >= 0) {
                release_phys_page(row[lp]);
                row[lp] = -1;
            }
        }
    }

    bool cow_prepare_write(cudaStream_t s, int slot, int pos0, int n_tok) {
        std::lock_guard<std::mutex> lk(cow_mu);
        if (slot < 0 || slot >= max_slots || n_tok <= 0) return true;
        int lp0 = pos0 / kPageTok;
        int lp1 = (pos0 + n_tok - 1) / kPageTok;
        if (lp1 >= max_logical_pages) return false;
        int32_t* row = h_page_table.data() + (size_t)slot * max_logical_pages;
        size_t sc_page_bytes = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads * sizeof(float);
        bool dirty = false;
        for (int lp = lp0; lp <= lp1; ++lp) {
            int cur = row[lp];
            if (cur < 0) {
                int np = alloc_phys_page();
                if (np < 0) return false;
                row[lp] = np;
                dirty = true;
            } else if (phys_refcount[cur] > 1) {
                int np = alloc_phys_page();
                if (np < 0) return false;
                cudaMemcpyAsync(d_global_kv + (size_t)np * global_page_bytes,
                                d_global_kv + (size_t)cur * global_page_bytes,
                                global_page_bytes, cudaMemcpyDeviceToDevice, s);
                if (!kv_bf16 && d_global_kv_scales) {
                    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_global_kv_scales) + (size_t)np * sc_page_bytes,
                                    reinterpret_cast<const uint8_t*>(d_global_kv_scales) + (size_t)cur * sc_page_bytes,
                                    sc_page_bytes, cudaMemcpyDeviceToDevice, s);
                }
                release_phys_page(cur);
                row[lp] = np;
                dirty = true;
            }
        }
        if (dirty) {
            int cnt = lp1 - lp0 + 1;
            int32_t* h_dst = h_pt_pin + (size_t)slot * max_logical_pages + lp0;
            memcpy(h_dst, row + lp0, (size_t)cnt * sizeof(int32_t));
            cudaMemcpyAsync(d_page_table + (size_t)slot * max_logical_pages + lp0,
                            h_dst, (size_t)cnt * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        }
        return true;
    }

    bool ensure_vmm_mapped_for_tokens(int need_tokens) {
        int lp = (need_tokens + kPageTok - 1) / kPageTok;
        return ensure_vmm_mapped_for_phys(std::min(lp, max_phys_pages));
    }

    void bind_manifest_pointers(const std::string& json_str) {
        auto parse_str = [&](const std::string& s, size_t pos, std::string& out) -> size_t {
            size_t q0 = s.find('"', pos);
            size_t q1 = s.find('"', q0 + 1);
            out = s.substr(q0 + 1, q1 - q0 - 1);
            return q1 + 1;
        };
        auto parse_u64 = [&](const std::string& s, const char* key, size_t from, size_t lim) -> uint64_t {
            size_t k = s.find(key, from);
            if (k == std::string::npos || k >= lim) return 0;
            size_t c = s.find(':', k);
            return strtoull(s.c_str() + c + 1, nullptr, 10);
        };
        auto parse_f32 = [&](const std::string& s, const char* key, size_t from, size_t lim) -> float {
            size_t k = s.find(key, from);
            if (k == std::string::npos || k >= lim) return 0.0f;
            size_t c = s.find(':', k);
            return strtof(s.c_str() + c + 1, nullptr);
        };
        size_t epos = json_str.find("\"entries\":[");
        if (epos == std::string::npos) return;
        size_t p = epos;
        auto assign_nv = [&](Nvfp4Ref& r, const std::string& suf, uint64_t off, float s2, float ins) {
            if (suf == "w") { r.w = d_weights + off; r.scale2 = s2; r.input_scale = ins; }
            else if (suf == "s") { r.s = d_weights + off; }
            else if (suf == "s_swz") { r.s_swz = d_weights + off; }
        };
        while ((p = json_str.find("{\"name\":", p)) != std::string::npos) {
            size_t end_obj = json_str.find('}', p);
            if (end_obj == std::string::npos) break;
            std::string name;
            parse_str(json_str, p + 8, name);
            uint64_t off = parse_u64(json_str, "\"offset\"", p, end_obj);
            float s2 = parse_f32(json_str, "\"tensor_scale\"", p, end_obj);
            float ins = parse_f32(json_str, "\"input_scale\"", p, end_obj);
            p = end_obj + 1;

            if (name == "final_norm") final_norm = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            else if (name.rfind("embed.", 0) == 0) assign_nv(embed, name.substr(6), off, s2, ins);
            else if (name.rfind("lm_head.", 0) == 0) assign_nv(lm_head, name.substr(8), off, s2, ins);
            else if (name == "df.hidden_norm") df_hidden_norm = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            else if (name == "df.norm") df_norm = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            else if (name == "df.sel_h_proj") df_sel_h_proj = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            else if (name == "df.sel_pred") df_sel_pred = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            else if (name == "df.sel_succ") df_sel_succ = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            else if (name.rfind("df.fc.", 0) == 0) { assign_nv(df_fc, name.substr(6), off, s2, ins); df_loaded = 1; }
            else if (name.size() > 3 && name[0] == 'l' && name[1] >= '0' && name[1] <= '9') {
                size_t dot = name.find('.');
                int li = atoi(name.substr(1, dot - 1).c_str());
                if (li >= 0 && li < kLayers) {
                    std::string rest = name.substr(dot + 1);
                    if (rest == "norm_in") layers[li].norm_in = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "norm_post_attn") layers[li].norm_post_attn = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "norm_pre_ffn") layers[li].norm_pre_ffn = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "norm_post_ffn") layers[li].norm_post_ffn = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest.rfind("qkvg.", 0) == 0) assign_nv(layers[li].qkvg, rest.substr(5), off, s2, ins);
                    else if (rest.rfind("o.", 0) == 0) assign_nv(layers[li].o, rest.substr(2), off, s2, ins);
                    else if (rest.rfind("ffn_gu.", 0) == 0) assign_nv(layers[li].ffn_gu, rest.substr(7), off, s2, ins);
                    else if (rest.rfind("ffn_down.", 0) == 0) assign_nv(layers[li].ffn_down, rest.substr(9), off, s2, ins);
                }
            } else if (name.rfind("df", 0) == 0 && name.size() > 4 && name[2] >= '0' && name[2] <= '9') {
                size_t dot = name.find('.');
                int li = atoi(name.substr(2, dot - 2).c_str());
                if (li >= 0 && li < kDfLayers) {
                    std::string rest = name.substr(dot + 1);
                    if (rest == "norm_in") df_layers[li].norm_in = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "norm_post_attn") df_layers[li].norm_post_attn = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "q_norm") df_layers[li].q_norm = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "k_norm") df_layers[li].k_norm = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "attn_conv_base") df_layers[li].attn_conv_base = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "attn_conv_proj") df_layers[li].attn_conv_proj = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "mlp_conv_base") df_layers[li].mlp_conv_base = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "mlp_conv_proj") df_layers[li].mlp_conv_proj = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest.rfind("qkv.", 0) == 0) assign_nv(df_layers[li].qkv, rest.substr(4), off, s2, ins);
                    else if (rest.rfind("o.", 0) == 0) assign_nv(df_layers[li].o, rest.substr(2), off, s2, ins);
                    else if (rest.rfind("ffn_gu.", 0) == 0) assign_nv(df_layers[li].ffn_gu, rest.substr(7), off, s2, ins);
                    else if (rest.rfind("ffn_down.", 0) == 0) assign_nv(df_layers[li].ffn_down, rest.substr(9), off, s2, ins);
                }
            } else if (name == "vis.patch_embed.w") {
                vis_patch_embed = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            } else if (name == "vis.pos_embed.w") {
                vis_pos_embed = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            } else if (name == "vis.ln_pre.w") {
                vis_ln_pre_w = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            } else if (name == "vis.ln_pre.b") {
                vis_ln_pre_b = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            } else if (name == "vis.ln_post.w") {
                vis_ln_post_w = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            } else if (name == "vis.ln_post.b") {
                vis_ln_post_b = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            } else if (name == "vis.adapter.fc1.w") {
                vis_adapter_fc1 = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            } else if (name == "vis.adapter.fc2.w") {
                vis_adapter_fc2 = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            } else if (name == "vis.proj.w") {
                vis_proj = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
            } else if (name.rfind("vis", 0) == 0 && name.size() > 5 && name[3] >= '0' && name[3] <= '9') {
                size_t dot = name.find('.');
                int vi = atoi(name.substr(3, dot - 3).c_str());
                if (vi >= 0 && vi < kVisLayers) {
                    std::string rest = name.substr(dot + 1);
                    VisLayerW& vw = vis_layers[vi];
                    auto assign_mx = [&](Mxfp8Ref& r, const std::string& suf) {
                        if (suf == "w") r.w = d_weights + off;
                        else if (suf == "s_swz") r.s_swz = d_weights + off;
                        else if (suf == "b") r.b = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    };
                    if (rest == "norm1.w") vw.norm1_w = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "norm1.b") vw.norm1_b = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "norm2.w") vw.norm2_w = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "norm2.b") vw.norm2_b = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest == "fc1.b") vw.fc1_b = reinterpret_cast<const __nv_bfloat16*>(d_weights + off);
                    else if (rest.rfind("qkv.", 0) == 0) assign_mx(vw.qkv, rest.substr(4));
                    else if (rest.rfind("o.", 0) == 0) assign_mx(vw.o, rest.substr(2));
                    else if (rest.rfind("fc2.", 0) == 0) assign_mx(vw.fc2, rest.substr(4));
                    else if (rest.rfind("fc1.", 0) == 0) assign_nv(vw.fc1, rest.substr(4), off, s2, ins);
                }
            }
        }
        int bound = 0, vbound = 0;
        for (int li = 0; li < kLayers; ++li) {
            if (layers[li].qkvg.w && layers[li].o.w && layers[li].ffn_gu.w && layers[li].ffn_down.w && layers[li].norm_in) bound++;
        }
        for (int vi = 0; vi < kVisLayers; ++vi) {
            const VisLayerW& vw = vis_layers[vi];
            if (vw.qkv.w && vw.qkv.s_swz && vw.o.w && vw.fc1.w && vw.fc1.s_swz && vw.fc2.w && vw.fc2.s_swz) vbound++;
        }
        vis_loaded = (vbound == kVisLayers && vis_patch_embed && vis_pos_embed && vis_adapter_fc1 && vis_adapter_fc2 && vis_proj) ? 1 : 0;
        fprintf(stderr, "MG5090_BIND embed=%d lm_head=%d final_norm=%d target_layers=%d/52 df_loaded=%d vis_loaded=%d (%d/50)\n",
                embed.w != nullptr, lm_head.w != nullptr, final_norm != nullptr, bound, df_loaded, vis_loaded, vbound);
        if (bound != kLayers || !embed.w || !lm_head.w || !final_norm) poisoned = true;
    }

    template <int RPW, int K_DIM>
    void launch_w4a16_c1(cudaStream_t s, const Nvfp4Ref& r, const __half* x_h, __nv_bfloat16* y, int N) {
        dim3 grid((N + 4 * RPW - 1) / (4 * RPW));
        launch_pdl(s, grid, dim3(128), 0, mg5090_w4a16_c1_kernel<RPW, K_DIM>, r.w, r.s, r.scale2, x_h, y, N);
    }

    void emit_c1_transformer_body(cudaStream_t s) {
        launch_pdl(s, dim3(1), dim3(256), 0,
                   mg5090_embed_nvfp4_args_kernel, embed.w, embed.s, embed.scale2, d_c1_args, d_h, layers[0].norm_in, d_x, d_x_h16);
        const int rpw = (g_use_rpw >= 4) ? 4 : ((g_use_rpw == 2) ? 2 : 1);
        const int ffn_rpw = (g_use_ffn_rpw >= 2) ? 2 : 1;

        for (int l = 0; l < kLayers; ++l) {
            const TargetLayerW& lw = layers[l];
            const int is_g = mg5090_layer_is_global(l) ? 1 : 0;
            const int si = mg5090_swa_idx(l);
            const int gi = mg5090_global_idx(l);
            void* kv_ptr = is_g ? d_global_kv : d_swa_arena;
            float* kv_sc = is_g ? d_global_kv_scales : d_target_swa_scales;
            const int q_groups = is_g ? 1 : 4;
            const int n_splits = is_g ? 340 : 21;

            if (rpw == 4) launch_w4a16_c1<4, kDim>(s, lw.qkvg, d_x_h16, d_qkvg_bf16, kQkvgDim);
            else if (rpw == 2) launch_w4a16_c1<2, kDim>(s, lw.qkvg, d_x_h16, d_qkvg_bf16, kQkvgDim);
            else launch_w4a16_c1<1, kDim>(s, lw.qkvg, d_x_h16, d_qkvg_bf16, kQkvgDim);

            launch_pdl(s, dim3(1, kQHeads + 2 * kKvHeads), dim3(kHeadDim), 0,
                       mg5090_qknorm_rope_kv_write_kernel,
                       d_qkvg_bf16, d_q, kv_ptr, kv_sc, d_page_table, max_logical_pages, d_c1_args, (const int32_t*)nullptr, (const int32_t*)nullptr,
                       1, 0, 0, is_g, kv_bf16, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes,
                       (void*)nullptr, (float*)nullptr, 0);

            if (is_g) {
                launch_pdl(s, dim3(1, kKvHeads * q_groups, n_splits), dim3(32), 0,
                           mg5090_attn_splitkv_warp_kernel<16>,
                           d_q, kv_ptr, kv_sc, d_page_table, max_logical_pages, d_part_o, d_part_m, d_part_l,
                           d_c1_args, (const int32_t*)nullptr, (const int32_t*)nullptr,
                           1, 0, 0, is_g, kv_bf16, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes, q_groups, n_splits,
                           (const void*)nullptr, (const float*)nullptr, 0, 0);
            } else {
                launch_pdl(s, dim3(1, kKvHeads * q_groups, n_splits), dim3(32), 0,
                           mg5090_attn_splitkv_warp_kernel<4>,
                           d_q, kv_ptr, kv_sc, d_page_table, max_logical_pages, d_part_o, d_part_m, d_part_l,
                           d_c1_args, (const int32_t*)nullptr, (const int32_t*)nullptr,
                           1, 0, 0, is_g, kv_bf16, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes, q_groups, n_splits,
                           (const void*)nullptr, (const float*)nullptr, 0, 0);
            }

            launch_pdl(s, dim3(1, kQHeads), dim3(kHeadDim), 0,
                       mg5090_attn_merge_gate_bf16_kernel,
                       d_part_o, d_part_m, d_part_l, d_qkvg_bf16, d_attn_out, d_attn_out_h16, 1, n_splits);

            if (rpw == 4) launch_w4a16_c1<4, kQDim>(s, lw.o, d_attn_out_h16, d_branch_out, kDim);
            else if (rpw == 2) launch_w4a16_c1<2, kQDim>(s, lw.o, d_attn_out_h16, d_branch_out, kDim);
            else launch_w4a16_c1<1, kQDim>(s, lw.o, d_attn_out_h16, d_branch_out, kDim);

            launch_pdl(s, dim3(1), dim3(256), 0,
                       mg5090_post_norm_res_add_pre_norm_kernel,
                       d_h, d_branch_out, lw.norm_post_attn, lw.norm_pre_ffn, d_x, d_x_h16, 1, kPostNormEps, kRmsEps);

            if (ffn_rpw == 2) {
                launch_pdl(s, dim3((kFfn + 7) / 8), dim3(128), 0, mg5090_ffn_gu_swiglu_c1_kernel<2>, lw.ffn_gu.w, lw.ffn_gu.s, lw.ffn_gu.scale2, d_x_h16, nullptr, d_ffn_mid_h16);
            } else {
                launch_pdl(s, dim3(kFfn / 4), dim3(128), 0, mg5090_ffn_gu_swiglu_c1_kernel<1>, lw.ffn_gu.w, lw.ffn_gu.s, lw.ffn_gu.scale2, d_x_h16, nullptr, d_ffn_mid_h16);
            }

            if (rpw == 4) launch_w4a16_c1<4, kFfn>(s, lw.ffn_down, d_ffn_mid_h16, d_branch_out, kDim);
            else if (rpw == 2) launch_w4a16_c1<2, kFfn>(s, lw.ffn_down, d_ffn_mid_h16, d_branch_out, kDim);
            else launch_w4a16_c1<1, kFfn>(s, lw.ffn_down, d_ffn_mid_h16, d_branch_out, kDim);

            const __nv_bfloat16* next_pre = (l + 1 < kLayers) ? layers[l + 1].norm_in : nullptr;
            __nv_bfloat16* next_out = (l + 1 < kLayers) ? d_x : nullptr;
            __half* next_h16 = (l + 1 < kLayers) ? d_x_h16 : nullptr;
            launch_pdl(s, dim3(1), dim3(256), 0,
                       mg5090_post_norm_res_add_pre_norm_kernel,
                       d_h, d_branch_out, lw.norm_post_ffn, next_pre, next_out, next_h16, 1, kPostNormEps, kRmsEps);
        }

        launch_pdl(s, dim3(1), dim3(256), 0, mg5090_rmsnorm_kernel, d_h, final_norm, d_x, d_x_h16, 1, kDim, kRmsEps, 0);
    }

    void emit_c1_greedy_body(cudaStream_t s) {
        emit_c1_transformer_body(s);
        launch_pdl(s, dim3(kLmCtas), dim3(128), 0, mg5090_lmhead_argmax_fused_c1_kernel, lm_head.w, lm_head.s, lm_head.scale2, d_x_h16, d_am_val, d_am_idx);
        launch_pdl(s, dim3(1), dim3(256), 0, mg5090_argmax_reduce_final_kernel, d_am_val, d_am_idx, d_out_toks, kLmCtas);
    }

    void emit_c1_sample_body(cudaStream_t s, int eff_k) {
        emit_c1_transformer_body(s);
        launch_pdl(s, dim3(kTopKCtas), dim3(128), 0, mg5090_lmhead_topk_stage1_kernel, lm_head.w, lm_head.s, lm_head.scale2, d_x_h16, d_topk_val, d_topk_idx, eff_k);
        launch_pdl(s, dim3(1), dim3(256), 0, mg5090_topk_stage2_sample_kernel, d_topk_val, d_topk_idx, kTopKCtas, eff_k, d_c1_args, 1.0f, 0.95f, 0.0f, 42ULL, d_out_toks);
    }

    int ensure_c1_greedy_graph() {
        if (c1_greedy_graph) return 0;
        cudaGraph_t g = nullptr;
        if (!check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "c1_g_b")) return -1;
        emit_c1_greedy_body(stream);
        if (!check_cuda(cudaStreamEndCapture(stream, &g), "c1_g_e") || !g) return -1;
        cudaError_t ie = cudaGraphInstantiate(&c1_greedy_graph, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        if (!check_cuda(ie, "c1_g_i")) return -1;
        return 0;
    }

    cudaGraphExec_t ensure_c1_sample_graph(int eff_k) {
        c1_sample_clock++;
        for (int i = 0; i < 4; ++i) {
            if (c1_sample_graphs[i] && c1_sample_graph_ks[i] == eff_k) {
                c1_sample_graph_lru[i] = (int)c1_sample_clock;
                return c1_sample_graphs[i];
            }
        }
        int slot_i = 0;
        for (int i = 0; i < 4; ++i) {
            if (!c1_sample_graphs[i]) { slot_i = i; break; }
            if (c1_sample_graph_lru[i] < c1_sample_graph_lru[slot_i]) slot_i = i;
        }
        if (c1_sample_graphs[slot_i]) {
            cudaGraphExecDestroy(c1_sample_graphs[slot_i]);
            c1_sample_graphs[slot_i] = nullptr;
        }
        cudaGraph_t g = nullptr;
        if (!check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "c1_s_b")) return nullptr;
        emit_c1_sample_body(stream, eff_k);
        if (!check_cuda(cudaStreamEndCapture(stream, &g), "c1_s_e") || !g) return nullptr;
        cudaError_t ie = cudaGraphInstantiate(&c1_sample_graphs[slot_i], g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        if (!check_cuda(ie, "c1_s_i")) return nullptr;
        c1_sample_graph_ks[slot_i] = eff_k;
        c1_sample_graph_lru[slot_i] = (int)c1_sample_clock;
        return c1_sample_graphs[slot_i];
    }

    template <int NT, int KW, int MINB>
    void launch_mxf4_pt(
        cudaStream_t s, dim3 grid, dim3 block,
        const uint8_t* w, const uint8_t* ws, const uint8_t* x_pt, const uint8_t* xs,
        __nv_bfloat16* y, float alpha, int N, int K, int M) {
        switch ((M + 7) >> 3) {
            case 0:
            case 1: launch_pdl(s, grid, block, 0, mg5090_mxf4_m_pt_kernel<NT, KW, MINB, 1>, w, ws, x_pt, xs, y, alpha, N, K, M); break;
            case 2: launch_pdl(s, grid, block, 0, mg5090_mxf4_m_pt_kernel<NT, KW, MINB, 2>, w, ws, x_pt, xs, y, alpha, N, K, M); break;
            case 3: launch_pdl(s, grid, block, 0, mg5090_mxf4_m_pt_kernel<NT, KW, MINB, 3>, w, ws, x_pt, xs, y, alpha, N, K, M); break;
            case 4: launch_pdl(s, grid, block, 0, mg5090_mxf4_m_pt_kernel<NT, KW, MINB, 4>, w, ws, x_pt, xs, y, alpha, N, K, M); break;
            case 5: launch_pdl(s, grid, block, 0, mg5090_mxf4_m_pt_kernel<NT, KW, MINB, 5>, w, ws, x_pt, xs, y, alpha, N, K, M); break;
            case 6: launch_pdl(s, grid, block, 0, mg5090_mxf4_m_pt_kernel<NT, KW, MINB, 6>, w, ws, x_pt, xs, y, alpha, N, K, M); break;
            case 7: launch_pdl(s, grid, block, 0, mg5090_mxf4_m_pt_kernel<NT, KW, MINB, 7>, w, ws, x_pt, xs, y, alpha, N, K, M); break;
            default: launch_pdl(s, grid, block, 0, mg5090_mxf4_m_pt_kernel<NT, KW, MINB, 8>, w, ws, x_pt, xs, y, alpha, N, K, M); break;
        }
    }

    template <int NT, int KW, int MINB>
    void launch_lmhead_w4a16_tc(
        cudaStream_t s, dim3 grid, dim3 block,
        const uint8_t* w, const uint8_t* ws, const __half* x_h16,
        __nv_bfloat16* y, float alpha, int N, int K, int M) {
        switch ((M + 7) >> 3) {
            case 0:
            case 1: launch_pdl(s, grid, block, 0, mg5090_lmhead_w4a16_tc_kernel<NT, KW, MINB, 1>, w, ws, x_h16, y, alpha, N, K, M); break;
            case 2: launch_pdl(s, grid, block, 0, mg5090_lmhead_w4a16_tc_kernel<NT, KW, MINB, 2>, w, ws, x_h16, y, alpha, N, K, M); break;
            case 3: launch_pdl(s, grid, block, 0, mg5090_lmhead_w4a16_tc_kernel<NT, KW, MINB, 3>, w, ws, x_h16, y, alpha, N, K, M); break;
            case 4: launch_pdl(s, grid, block, 0, mg5090_lmhead_w4a16_tc_kernel<NT, KW, MINB, 4>, w, ws, x_h16, y, alpha, N, K, M); break;
            case 5: launch_pdl(s, grid, block, 0, mg5090_lmhead_w4a16_tc_kernel<NT, KW, MINB, 5>, w, ws, x_h16, y, alpha, N, K, M); break;
            case 6: launch_pdl(s, grid, block, 0, mg5090_lmhead_w4a16_tc_kernel<NT, KW, MINB, 6>, w, ws, x_h16, y, alpha, N, K, M); break;
            case 7: launch_pdl(s, grid, block, 0, mg5090_lmhead_w4a16_tc_kernel<NT, KW, MINB, 7>, w, ws, x_h16, y, alpha, N, K, M); break;
            default: launch_pdl(s, grid, block, 0, mg5090_lmhead_w4a16_tc_kernel<NT, KW, MINB, 8>, w, ws, x_h16, y, alpha, N, K, M); break;
        }
    }

    void project_and_cache_df_context(cudaStream_t s, int slot, int pos0, int n_tok) {
        if (!enable_dflash2 || !df_loaded || n_tok <= 0) return;
        const bool use_fc_fp4 = (g_df_ctx_fp4 && df_fc.s_swz && df_layers[0].qkv.s_swz);
        int done = 0;
        while (done < n_tok) {
            int max_step = use_fc_fp4 ? 256 : 16;
            int step = std::min(max_step, n_tok - done);
            int m_pad = align_up_i(step, 64);
            if (use_fc_fp4 && run_lt_nvfp4_dyn(s, df_fc, d_taps + (size_t)done * 5 * kDim, d_df_ctx_h, step, m_pad, kDim, 5 * kDim)) {
                launch_pdl(s, dim3(step), dim3(256), 0,
                           mg5090_rmsnorm_kernel, d_df_ctx_h, df_hidden_norm, d_df_ctx_h, nullptr, step, kDim, kRmsEps, 0);
                for (int dl = 0; dl < kDfLayers; ++dl) {
                    const DfLayerW& dw = df_layers[dl];
                    run_lt_nvfp4_dyn(s, dw.qkv, d_df_ctx_h, d_df_qkv, step, m_pad, kDfQkvDim, kDim);
                    launch_pdl(s, dim3(step, kQHeads + 2 * kDfKvHeads), dim3(kHeadDim), 0,
                               mg5090_df_qknorm_rope_kernel,
                               d_df_qkv, dw.q_norm, dw.k_norm,
                               (__nv_bfloat16*)nullptr, (__nv_bfloat16*)nullptr, (__nv_bfloat16*)nullptr,
                               d_swa_arena, d_df_swa_scales, (const int32_t*)nullptr,
                               step, pos0 + done, slot, dl, swa_bf16, 1,
                               swa_slot_stride_bytes, target_swa_bytes, df_swa_layer_bytes,
                               (const int32_t*)nullptr, (const int32_t*)nullptr, (const int32_t*)nullptr, (const int32_t*)nullptr);
                }
            } else {
                int wstep = std::min(16, step);
                step = wstep;
                int tot_t = step * 5 * kDim;
                launch_pdl(s, dim3(((tot_t + 1) / 2 + 255) / 256), dim3(256), 0,
                           mg5090_bf16_to_fp16_kernel, d_taps + (size_t)done * 5 * kDim, d_df_taps_h16, tot_t);
                dim3 gf((kDim + 3) / 4, 1);
                launch_pdl(s, gf, dim3(128), 0,
                           mg5090_w4a16_batch_h2_kernel<16, 2>,
                           df_fc.w, df_fc.s, df_fc.scale2, d_df_taps_h16, d_df_ctx_h, step, kDim, 5 * kDim);
                launch_pdl(s, dim3(step), dim3(256), 0,
                           mg5090_rmsnorm_kernel, d_df_ctx_h, df_hidden_norm, d_df_ctx_h, d_df_ctx_h_h16, step, kDim, kRmsEps, 0);
                for (int dl = 0; dl < kDfLayers; ++dl) {
                    const DfLayerW& dw = df_layers[dl];
                    dim3 gq((kDfQkvDim + 3) / 4, 1);
                    launch_pdl(s, gq, dim3(128), 0,
                               mg5090_w4a16_batch_h2_kernel<16, 2>,
                               dw.qkv.w, dw.qkv.s, dw.qkv.scale2, d_df_ctx_h_h16, d_df_qkv, step, kDfQkvDim, kDim);
                    launch_pdl(s, dim3(step, kQHeads + 2 * kDfKvHeads), dim3(kHeadDim), 0,
                               mg5090_df_qknorm_rope_kernel,
                               d_df_qkv, dw.q_norm, dw.k_norm,
                               (__nv_bfloat16*)nullptr, (__nv_bfloat16*)nullptr, (__nv_bfloat16*)nullptr,
                               d_swa_arena, d_df_swa_scales, (const int32_t*)nullptr,
                               step, pos0 + done, slot, dl, swa_bf16, 1,
                               swa_slot_stride_bytes, target_swa_bytes, df_swa_layer_bytes,
                               (const int32_t*)nullptr, (const int32_t*)nullptr, (const int32_t*)nullptr, (const int32_t*)nullptr);
                }
            }
            done += step;
        }
        df_ctx_len[slot] = pos0 + n_tok;
    }

    static inline int compute_global_decode_splits(int n_tok, bool use_dec) {
        const int cap_tok = use_dec ? kDecScratchTok : kMaxBatchSlots;
        const int max_safe = std::max(1, (cap_tok * 85) / std::max(1, n_tok));
        const int want = (n_tok <= 1) ? 340 : ((n_tok <= 2) ? 255 : ((n_tok <= 4) ? 170 : 85));
        return std::min(max_safe, want);
    }

    bool project_and_cache_df_context_batch(
        cudaStream_t s, int n_tot, const int32_t* b_slots, const int32_t* b_pos, const int32_t* b_write,
        const int32_t* pos0_ptr = nullptr, const int32_t* slot_ptr = nullptr) {
        if (!enable_dflash2 || !df_loaded || n_tot <= 0) return false;
        const bool use_fc_fp4 = (g_df_ctx_fp4 && df_fc.s_swz && df_layers[0].qkv.s_swz);
        int m_pad = align_up_i(n_tot, 64);
        if (!use_fc_fp4 || !run_lt_nvfp4_dyn(s, df_fc, d_taps, d_df_ctx_h, n_tot, m_pad, kDim, 5 * kDim)) {
            return false;
        }
        launch_pdl(s, dim3(n_tot), dim3(256), 0,
                   mg5090_rmsnorm_kernel, d_df_ctx_h, df_hidden_norm, d_df_ctx_h, nullptr, n_tot, kDim, kRmsEps, 0);
        for (int dl = 0; dl < kDfLayers; ++dl) {
            const DfLayerW& dw = df_layers[dl];
            if (!run_lt_nvfp4_dyn(s, dw.qkv, d_df_ctx_h, d_df_qkv, n_tot, m_pad, kDfQkvDim, kDim)) {
                return false;
            }
            launch_pdl(s, dim3(n_tot, kQHeads + 2 * kDfKvHeads), dim3(kHeadDim), 0,
                       mg5090_df_qknorm_rope_kernel,
                       d_df_qkv, dw.q_norm, dw.k_norm,
                       (__nv_bfloat16*)nullptr, (__nv_bfloat16*)nullptr, (__nv_bfloat16*)nullptr,
                       d_swa_arena, d_df_swa_scales, pos0_ptr,
                       n_tot, 0, 0, dl, swa_bf16, 1,
                       swa_slot_stride_bytes, target_swa_bytes, df_swa_layer_bytes,
                       b_slots, b_pos, b_write, slot_ptr);
        }
        return true;
    }

    void run_dflash2_draft_batch(
        cudaStream_t s, int b_slots_n, int draft_k, int cand_stride) {
        const int row_stride = draft_k + 1;
        const int n_tot = b_slots_n * row_stride;
        const int m_pad = align_up_i(n_tot, 64);
        launch_pdl(s, dim3(n_tot), dim3(256), 0,
                   mg5090_embed_nvfp4_batch_kernel, embed.w, embed.s, embed.scale2, d_df_in_toks, d_df_h, n_tot, g_df_norm_emb);
        const int tot_d = n_tot * kDim;
        const int blk_d2 = ((tot_d + 1) / 2 + 255) / 256;
        const bool use_df_fp4 = (g_df_fp4 && df_layers[0].qkv.s_swz && df_layers[0].ffn_gu.s_swz);
        const bool use_df_mxf4 = (use_df_fp4 && g_mxf4_m16 && n_tot <= kMaxMxf4M && d_act_pt && d_act_s_flat && df_layers[0].qkv.s && df_layers[0].o.s);
        const int df_splits = std::max(1, std::min(std::min(kDfAttnSplits, g_df_splits), (b_slots_n <= 1) ? 32 : (510 / (b_slots_n * kDfKvHeads))));

        for (int dl = 0; dl < kDfLayers; ++dl) {
            const DfLayerW& dw = df_layers[dl];
            bool do_ac = g_df_conv && dw.attn_conv_base && dw.attn_conv_proj;
            bool ac_lt = false;
            float qkv_s2 = get_act_s2(dw.qkv);
            float o_s2 = get_act_s2(dw.o);
            float gu_s2 = get_act_s2(dw.ffn_gu);
            if (!do_ac && use_df_fp4) {
                launch_pdl(s, dim3(n_tot), dim3(512), 0,
                           mg5090_rmsnorm_quant_fp4_kernel, d_df_h, dw.norm_in, nullptr, d_act_fp4, d_act_swz,
                           use_df_mxf4 ? d_act_pt : nullptr, use_df_mxf4 ? d_act_s_flat : nullptr,
                           qkv_s2, n_tot, 0, kRmsEps, 0);
            } else {
                launch_pdl(s, dim3(n_tot), dim3(256), 0,
                           mg5090_rmsnorm_kernel, d_df_h, dw.norm_in, d_x, (do_ac || use_df_fp4) ? nullptr : d_x_h16, n_tot, kDim, kRmsEps, 0);
            }
            if (do_ac && use_df_fp4 && run_lt_bf16_direct(s, dw.attn_conv_proj, d_x, d_df_conv_delta_bf16, n_tot, kDfConvOut, kDim)) {
                ac_lt = true;
                int c_blk = (n_tot * (kDim >> 4) + 127) / 128;
                launch_pdl(s, dim3(c_blk), dim3(128), 0,
                           mg5090_df_apply_dyn_conv2_bf16_quant_fp4_kernel, d_x, dw.attn_conv_base, d_df_conv_delta_bf16, d_act_fp4, d_act_swz,
                           use_df_mxf4 ? d_act_pt : nullptr, use_df_mxf4 ? d_act_s_flat : nullptr,
                           qkv_s2, n_tot, 0, row_stride);
            }
            if (use_df_mxf4 && (!do_ac || ac_lt)) {
                launch_mxf4_pt<16, 4, 4>(s, dim3(kDfQkvDim / 16), dim3(128),
                                         dw.qkv.w, dw.qkv.s, d_act_pt, d_act_s_flat, d_df_qkv, dw.qkv.scale2 * qkv_s2, kDfQkvDim, kDim, n_tot);
            } else if (use_df_fp4 && (!do_ac || ac_lt)) {
                run_lt_nvfp4_preq(s, dw.qkv, d_act_fp4, d_act_swz, d_df_qkv, m_pad, kDfQkvDim, kDim, qkv_s2, false, nullptr);
            } else {
                run_lt_nvfp4_dyn(s, dw.qkv, d_x, d_df_qkv, n_tot, m_pad, kDfQkvDim, kDim, false, nullptr);
            }
            launch_pdl(s, dim3(n_tot, kQHeads + 2 * kDfKvHeads), dim3(kHeadDim), 0,
                       mg5090_df_qknorm_rope_kernel,
                       d_df_qkv, dw.q_norm, dw.k_norm, d_df_q, d_df_k_blk, d_df_v_blk,
                       d_swa_arena, d_df_swa_scales, (const int32_t*)nullptr, n_tot, 0, 0, dl, swa_bf16, 0,
                       swa_slot_stride_bytes, target_swa_bytes, df_swa_layer_bytes,
                       d_batch_slots, d_batch_pos, (const int32_t*)nullptr, (const int32_t*)nullptr);
            launch_pdl(s, dim3(b_slots_n, kDfKvHeads, df_splits), dim3(128), 0,
                       mg5090_df_bidir_attn_tc_splitkv_kernel,
                       d_df_q, d_df_k_blk, d_df_v_blk, d_swa_arena, d_df_swa_scales,
                       d_part_o, d_part_m, d_part_l,
                       (const int32_t*)nullptr, row_stride, 0, 0, dl, swa_bf16,
                       swa_slot_stride_bytes, target_swa_bytes, df_swa_layer_bytes, df_splits,
                       d_df_slot_ids, d_df_ctx_end, row_stride, (const int32_t*)nullptr);
            launch_pdl(s, dim3(n_tot, kQHeads), dim3(32), 0,
                       mg5090_df_attn_merge_kernel,
                       d_part_o, d_part_m, d_part_l,
                       use_df_fp4 ? nullptr : d_attn_out,
                       use_df_fp4 ? d_act_fp4 : nullptr,
                       use_df_fp4 ? d_act_swz : nullptr,
                       use_df_mxf4 ? d_act_pt : nullptr,
                       use_df_mxf4 ? d_act_s_flat : nullptr,
                       o_s2, n_tot, df_splits);
            if (use_df_mxf4) {
                launch_mxf4_pt<16, 4, 4>(s, dim3(kDim / 16), dim3(128),
                                         dw.o.w, dw.o.s, d_act_pt, d_act_s_flat, d_branch_out, dw.o.scale2 * o_s2, kDim, kQDim, n_tot);
            } else {
                run_lt_nvfp4_preq(s, dw.o, d_act_fp4, d_act_swz, d_branch_out, m_pad, kDim, kQDim, o_s2, false, nullptr);
            }
            if (do_ac && ac_lt) {
                launch_pdl(s, dim3(((tot_d >> 3) + 255) / 256), dim3(256), 0,
                           mg5090_df_apply_dyn_conv2_bf16_kernel, d_branch_out, dw.attn_conv_base, d_df_conv_delta_bf16, d_df_h, d_df_h, n_tot, 1, row_stride);
            } else {
                launch_pdl(s, dim3(blk_d2), dim3(256), 0,
                           mg5090_add_bf16_inplace_kernel, d_df_h, d_branch_out, tot_d);
            }

            bool do_mc = g_df_conv && dw.mlp_conv_base && dw.mlp_conv_proj;
            bool mc_lt = false;
            if (!do_mc && use_df_fp4) {
                launch_pdl(s, dim3(n_tot), dim3(512), 0,
                           mg5090_rmsnorm_quant_fp4_kernel, d_df_h, dw.norm_post_attn, nullptr, d_act_fp4, d_act_swz,
                           use_df_mxf4 ? d_act_pt : nullptr, use_df_mxf4 ? d_act_s_flat : nullptr,
                           gu_s2, n_tot, 0, kRmsEps, 0);
            } else {
                launch_pdl(s, dim3(n_tot), dim3(256), 0,
                           mg5090_rmsnorm_kernel, d_df_h, dw.norm_post_attn, d_x, (do_mc || use_df_fp4) ? nullptr : d_x_h16, n_tot, kDim, kRmsEps, 0);
            }
            if (do_mc && use_df_fp4 && run_lt_bf16_direct(s, dw.mlp_conv_proj, d_x, d_df_conv_delta_bf16, n_tot, kDfConvOut, kDim)) {
                mc_lt = true;
                int c_blk = (n_tot * (kDim >> 4) + 127) / 128;
                launch_pdl(s, dim3(c_blk), dim3(128), 0,
                           mg5090_df_apply_dyn_conv2_bf16_quant_fp4_kernel, d_x, dw.mlp_conv_base, d_df_conv_delta_bf16, d_act_fp4, d_act_swz,
                           use_df_mxf4 ? d_act_pt : nullptr, use_df_mxf4 ? d_act_s_flat : nullptr,
                           gu_s2, n_tot, 0, row_stride);
            }
            if (use_df_mxf4 && (!do_mc || mc_lt) && dw.ffn_gu.s && dw.ffn_down.s) {
                launch_mxf4_pt<32, 4, 2>(s, dim3((2 * kFfn) / 32), dim3(256),
                                         dw.ffn_gu.w, dw.ffn_gu.s, d_act_pt, d_act_s_flat, d_ffn_gu_out, dw.ffn_gu.scale2 * gu_s2, 2 * kFfn, kDim, n_tot);
            } else if (use_df_fp4 && (!do_mc || mc_lt)) {
                run_lt_nvfp4_preq(s, dw.ffn_gu, d_act_fp4, d_act_swz, d_ffn_gu_out, m_pad, 2 * kFfn, kDim, gu_s2, false, nullptr);
            } else {
                run_lt_nvfp4_dyn(s, dw.ffn_gu, d_x, d_ffn_gu_out, n_tot, m_pad, 2 * kFfn, kDim, false, nullptr);
            }
            int q_blocks_mid = (n_tot * (kFfn >> 4) + 127) / 128;
            float mid_s2 = get_act_s2(dw.ffn_down);
            launch_pdl(s, dim3(q_blocks_mid), dim3(128), 0,
                       mg5090_swiglu_quant_nvfp4_swz_kernel, d_ffn_gu_out, d_act_fp4, d_act_swz,
                       use_df_mxf4 ? d_act_pt : nullptr, use_df_mxf4 ? d_act_s_flat : nullptr, mid_s2, n_tot, m_pad);
            if (use_df_mxf4 && dw.ffn_down.s) {
                launch_mxf4_pt<16, 4, 4>(s, dim3(kDim / 16), dim3(128),
                                         dw.ffn_down.w, dw.ffn_down.s, d_act_pt, d_act_s_flat, d_branch_out, dw.ffn_down.scale2 * mid_s2, kDim, kFfn, n_tot);
            } else {
                run_lt_nvfp4_preq(s, dw.ffn_down, d_act_fp4, d_act_swz, d_branch_out, m_pad, kDim, kFfn, mid_s2, false, nullptr);
            }
            if (do_mc && mc_lt) {
                launch_pdl(s, dim3(((tot_d >> 3) + 255) / 256), dim3(256), 0,
                           mg5090_df_apply_dyn_conv2_bf16_kernel, d_branch_out, dw.mlp_conv_base, d_df_conv_delta_bf16, d_df_h, d_df_h, n_tot, 1, row_stride);
            } else {
                launch_pdl(s, dim3(blk_d2), dim3(256), 0,
                           mg5090_add_bf16_inplace_kernel, d_df_h, d_branch_out, tot_d);
            }
        }

        int use_sel = (g_df_sel && df_sel_h_proj && df_sel_pred && df_sel_succ) ? 1 : 0;
        float lm_s2 = get_act_s2(lm_head);
        const bool use_df_lm_mxf4 = use_df_mxf4 && lm_head.s && n_tot <= kMaxMxf4M;
        launch_pdl(s, dim3(n_tot), dim3(512), 0,
                   mg5090_rmsnorm_quant_fp4_kernel, d_df_h, df_norm, use_sel ? d_x : nullptr, d_act_fp4, d_act_swz,
                   use_df_lm_mxf4 ? d_act_pt : nullptr, use_df_lm_mxf4 ? d_act_s_flat : nullptr, lm_s2, n_tot, 1, kRmsEps, 0);
        if (use_df_lm_mxf4) {
            launch_mxf4_pt<32, 4, 2>(s, dim3((kVocab + 31) / 32), dim3(256),
                                     lm_head.w, lm_head.s, d_act_pt, d_act_s_flat, d_lm_bf16, lm_head.scale2 * lm_s2, kVocab, kDim, n_tot);
        } else {
            run_lt_nvfp4_preq(s, lm_head, d_act_fp4, d_act_swz, d_lm_bf16, m_pad, kVocab, kDim, lm_s2, false, nullptr);
        }
        launch_pdl(s, dim3(n_tot, kDfTopKSplits), dim3(256), 0,
                   mg5090_extract_topk_bf16_stage1_kernel, d_lm_bf16, d_df_cand_part_val, d_df_cand_part_idx, n_tot, kDfTopKSplits, cand_stride, g_df_logit_cap);
        launch_pdl(s, dim3(n_tot), dim3(256), 0,
                   mg5090_extract_topk_stage2_kernel, d_df_cand_part_val, d_df_cand_part_idx, d_df_cand_val, d_df_cand_idx, n_tot, kDfTopKSplits, cand_stride);
        if (use_sel) {
            run_lt_bf16_direct(s, df_sel_h_proj, d_x, d_df_h_proj_bf16, n_tot, kDfSelRank, kDim);
        }
        launch_pdl(s, dim3(b_slots_n), dim3(512), 0,
                   mg5090_df_candidate_select_batch_kernel,
                   d_df_anchors, d_df_cand_val, d_df_cand_idx, d_df_h_proj_bf16,
                   df_sel_pred, df_sel_succ, d_df_draft,
                   d_df_q_probs, d_df_q_idx, d_df_q_n,
                   draft_k, row_stride, cand_stride, use_sel, g_df_leviathan,
                   d_b_temps, d_b_top_ps, d_b_top_ks, d_b_min_ps, d_b_seeds);
    }

    void run_dflash2_draft(
        cudaStream_t s, int slot, uint32_t anchor_tok, int ctx_end, int draft_k,
        float temp, float top_p, int top_k, float min_p, uint64_t seed,
        bool use_gargs = false, int cand_stride_override = 0) {
        const int n_blk = draft_k + 1;
        const int m_pad = align_up_i(n_blk, 64);
        if (!use_gargs) {
            h_df_in_toks_pin[0] = anchor_tok;
            for (int i = 1; i < n_blk; ++i) h_df_in_toks_pin[i] = kDfMaskTok;
            cudaMemcpyAsync(d_df_in_toks, h_df_in_toks_pin, (size_t)n_blk * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        }
        const int32_t* pos_ptr = use_gargs ? &d_c1_args->pos : nullptr;
        const int32_t* slot_ptr = use_gargs ? &d_c1_args->slot : nullptr;
        const uint32_t* anc_ptr = use_gargs ? d_df_in_toks : nullptr;
        const C1GraphArgs* gargs = use_gargs ? d_c1_args : nullptr;
        launch_pdl(s, dim3(n_blk), dim3(256), 0,
                   mg5090_embed_nvfp4_batch_kernel, embed.w, embed.s, embed.scale2, d_df_in_toks, d_df_h, n_blk, g_df_norm_emb);

        const int tot_d = n_blk * kDim;
        const int tot_q = n_blk * kQDim;
        const int blk_d = (tot_d + 255) / 256;
        const int blk_d2 = ((tot_d + 1) / 2 + 255) / 256;
        const int blk_q2 = ((tot_q + 1) / 2 + 255) / 256;
        const bool use_df_fp4 = (g_df_fp4 && df_layers[0].qkv.s_swz && df_layers[0].ffn_gu.s_swz);
        const bool use_df_mxf4 = (use_df_fp4 && g_mxf4_m16 && n_blk <= kMaxMxf4M && d_act_pt && d_act_s_flat && df_layers[0].qkv.s && df_layers[0].o.s);
        const int df_splits = std::max(1, std::min(kDfAttnSplits, g_df_splits));
        float pf_conv = 0, pf_qkv = 0, pf_attn = 0, pf_o = 0, pf_ffn = 0, pf_lm = 0, pf_tk = 0;
        cudaEvent_t pe[2] = {};
        if (g_df_prof && !use_gargs) { cudaEventCreate(&pe[0]); cudaEventCreate(&pe[1]); }
        auto tick = [&](float& acc) {
            if (!g_df_prof || use_gargs) return;
            cudaEventRecord(pe[1], s); cudaEventSynchronize(pe[1]);
            float ms = 0; cudaEventElapsedTime(&ms, pe[0], pe[1]); acc += ms;
            cudaEventRecord(pe[0], s);
        };
        if (g_df_prof && !use_gargs) cudaEventRecord(pe[0], s);

        for (int dl = 0; dl < kDfLayers; ++dl) {
            const DfLayerW& dw = df_layers[dl];
            bool do_ac = g_df_conv && dw.attn_conv_base && dw.attn_conv_proj;
            bool ac_lt = false;
            cublasLtMatmulDesc_t dqkv = (use_gargs && g_descs_ready) ? g_desc_df[dl][0] : nullptr;
            cublasLtMatmulDesc_t do_d = (use_gargs && g_descs_ready) ? g_desc_df[dl][1] : nullptr;
            cublasLtMatmulDesc_t dgu = (use_gargs && g_descs_ready) ? g_desc_df[dl][2] : nullptr;
            cublasLtMatmulDesc_t ddn = (use_gargs && g_descs_ready) ? g_desc_df[dl][3] : nullptr;
            float qkv_s2 = get_act_s2(dw.qkv);
            float o_s2 = get_act_s2(dw.o);
            float gu_s2 = get_act_s2(dw.ffn_gu);
            if (!do_ac && use_df_fp4) {
                launch_pdl(s, dim3(n_blk), dim3(512), 0,
                           mg5090_rmsnorm_quant_fp4_kernel, d_df_h, dw.norm_in, nullptr, d_act_fp4, d_act_swz,
                           use_df_mxf4 ? d_act_pt : nullptr, use_df_mxf4 ? d_act_s_flat : nullptr,
                           qkv_s2, n_blk, 0, kRmsEps, 0);
            } else {
                launch_pdl(s, dim3(n_blk), dim3(256), 0,
                           mg5090_rmsnorm_kernel, d_df_h, dw.norm_in, d_x, (do_ac || use_df_fp4) ? nullptr : d_x_h16, n_blk, kDim, kRmsEps, 0);
            }
            if (do_ac) {
                if (use_df_fp4 && run_lt_bf16_direct(s, dw.attn_conv_proj, d_x, d_df_conv_delta_bf16, n_blk, kDfConvOut, kDim)) {
                    ac_lt = true;
                    int c_blk = (n_blk * (kDim >> 4) + 127) / 128;
                    launch_pdl(s, dim3(c_blk), dim3(128), 0,
                               mg5090_df_apply_dyn_conv2_bf16_quant_fp4_kernel, d_x, dw.attn_conv_base, d_df_conv_delta_bf16, d_act_fp4, d_act_swz,
                               use_df_mxf4 ? d_act_pt : nullptr, use_df_mxf4 ? d_act_s_flat : nullptr,
                               qkv_s2, n_blk, 0, 0);
                } else {
                    launch_pdl(s, dim3((kDfConvOut + 3) / 4, 1), dim3(128), 0,
                               mg5090_df_conv_proj_tile_kernel<16>, d_x, dw.attn_conv_proj, d_df_conv_delta, n_blk);
                    launch_pdl(s, dim3(blk_d), dim3(256), 0,
                               mg5090_df_apply_dyn_conv2_kernel, d_x, dw.attn_conv_base, d_df_conv_delta, (const __nv_bfloat16*)nullptr, d_branch_out, n_blk, 0);
                    if (!use_df_fp4) {
                        launch_pdl(s, dim3(blk_d2), dim3(256), 0,
                                   mg5090_bf16_to_fp16_kernel, d_branch_out, d_x_h16, tot_d);
                    }
                }
            }
            tick(pf_conv);
            bool df_qkv_ok = false;
            if (use_df_mxf4 && (!do_ac || ac_lt)) {
                launch_mxf4_pt<16, 4, 4>(s, dim3(kDfQkvDim / 16), dim3(128),
                                         dw.qkv.w, dw.qkv.s, d_act_pt, d_act_s_flat, d_df_qkv, dw.qkv.scale2 * qkv_s2, kDfQkvDim, kDim, n_blk);
                df_qkv_ok = true;
            } else if (use_df_fp4 && (!do_ac || ac_lt)) {
                df_qkv_ok = run_lt_nvfp4_preq(s, dw.qkv, d_act_fp4, d_act_swz, d_df_qkv, m_pad, kDfQkvDim, kDim, qkv_s2, false, dqkv);
            } else if (use_df_fp4) {
                df_qkv_ok = run_lt_nvfp4_dyn(s, dw.qkv, do_ac ? d_branch_out : d_x, d_df_qkv, n_blk, m_pad, kDfQkvDim, kDim, false, dqkv);
            }
            if (!df_qkv_ok) {
                launch_pdl(s, dim3(blk_d2), dim3(256), 0, mg5090_bf16_to_fp16_kernel, do_ac ? d_branch_out : d_x, d_x_h16, tot_d);
                launch_pdl(s, dim3((kDfQkvDim + 3) / 4, 1), dim3(128), 0,
                           mg5090_w4a16_batch_h2_kernel<16, 2>, dw.qkv.w, dw.qkv.s, dw.qkv.scale2, d_x_h16, d_df_qkv, n_blk, kDfQkvDim, kDim);
            }
            tick(pf_qkv);
            launch_pdl(s, dim3(n_blk, kQHeads + 2 * kDfKvHeads), dim3(kHeadDim), 0,
                       mg5090_df_qknorm_rope_kernel,
                       d_df_qkv, dw.q_norm, dw.k_norm, d_df_q, d_df_k_blk, d_df_v_blk,
                       d_swa_arena, d_df_swa_scales, pos_ptr, n_blk, ctx_end, slot, dl, swa_bf16, 0,
                       swa_slot_stride_bytes, target_swa_bytes, df_swa_layer_bytes,
                       (const int32_t*)nullptr, (const int32_t*)nullptr, (const int32_t*)nullptr, slot_ptr);
            launch_pdl(s, dim3(1, kDfKvHeads, df_splits), dim3(128), 0,
                       mg5090_df_bidir_attn_tc_splitkv_kernel,
                       d_df_q, d_df_k_blk, d_df_v_blk, d_swa_arena, d_df_swa_scales,
                       d_part_o, d_part_m, d_part_l,
                       pos_ptr, n_blk, ctx_end, slot, dl, swa_bf16,
                       swa_slot_stride_bytes, target_swa_bytes, df_swa_layer_bytes, df_splits,
                       (const int32_t*)nullptr, (const int32_t*)nullptr, 0, slot_ptr);
            launch_pdl(s, dim3(n_blk, kQHeads), dim3(32), 0,
                       mg5090_df_attn_merge_kernel,
                       d_part_o, d_part_m, d_part_l,
                       use_df_fp4 ? nullptr : d_attn_out,
                       use_df_fp4 ? d_act_fp4 : nullptr,
                       use_df_fp4 ? d_act_swz : nullptr,
                       use_df_mxf4 ? d_act_pt : nullptr,
                       use_df_mxf4 ? d_act_s_flat : nullptr,
                       o_s2, n_blk, df_splits);
            if (!use_df_fp4) {
                launch_pdl(s, dim3(blk_q2), dim3(256), 0,
                           mg5090_bf16_to_fp16_kernel, d_attn_out, d_attn_out_h16, tot_q);
            }
            tick(pf_attn);
            if (use_df_mxf4) {
                launch_mxf4_pt<16, 4, 4>(s, dim3(kDim / 16), dim3(128),
                                         dw.o.w, dw.o.s, d_act_pt, d_act_s_flat, d_branch_out, dw.o.scale2 * o_s2, kDim, kQDim, n_blk);
            } else if (use_df_fp4 && run_lt_nvfp4_preq(s, dw.o, d_act_fp4, d_act_swz, d_branch_out, m_pad, kDim, kQDim, o_s2, false, do_d)) {
            } else {
                launch_pdl(s, dim3((kDim + 3) / 4, 1), dim3(128), 0,
                           mg5090_w4a16_batch_h2_kernel<16, 2>, dw.o.w, dw.o.s, dw.o.scale2, d_attn_out_h16, d_branch_out, n_blk, kDim, kQDim);
            }
            if (do_ac && ac_lt) {
                launch_pdl(s, dim3(((tot_d >> 3) + 255) / 256), dim3(256), 0,
                           mg5090_df_apply_dyn_conv2_bf16_kernel, d_branch_out, dw.attn_conv_base, d_df_conv_delta_bf16, d_df_h, d_df_h, n_blk, 1, 0);
            } else if (do_ac) {
                launch_pdl(s, dim3(blk_d), dim3(256), 0,
                           mg5090_df_apply_dyn_conv2_kernel, d_branch_out, dw.attn_conv_base, d_df_conv_delta, d_df_h, d_df_h, n_blk, 1);
            } else {
                launch_pdl(s, dim3(blk_d2), dim3(256), 0,
                           mg5090_add_bf16_inplace_kernel, d_df_h, d_branch_out, tot_d);
            }
            tick(pf_o);

            bool do_mc = g_df_conv && dw.mlp_conv_base && dw.mlp_conv_proj;
            bool mc_lt = false;
            if (!do_mc && use_df_fp4) {
                launch_pdl(s, dim3(n_blk), dim3(512), 0,
                           mg5090_rmsnorm_quant_fp4_kernel, d_df_h, dw.norm_post_attn, nullptr, d_act_fp4, d_act_swz,
                           use_df_mxf4 ? d_act_pt : nullptr, use_df_mxf4 ? d_act_s_flat : nullptr,
                           gu_s2, n_blk, 0, kRmsEps, 0);
            } else {
                launch_pdl(s, dim3(n_blk), dim3(256), 0,
                           mg5090_rmsnorm_kernel, d_df_h, dw.norm_post_attn, d_x, (do_mc || use_df_fp4) ? nullptr : d_x_h16, n_blk, kDim, kRmsEps, 0);
            }
            if (do_mc) {
                if (use_df_fp4 && run_lt_bf16_direct(s, dw.mlp_conv_proj, d_x, d_df_conv_delta_bf16, n_blk, kDfConvOut, kDim)) {
                    mc_lt = true;
                    int c_blk = (n_blk * (kDim >> 4) + 127) / 128;
                    launch_pdl(s, dim3(c_blk), dim3(128), 0,
                               mg5090_df_apply_dyn_conv2_bf16_quant_fp4_kernel, d_x, dw.mlp_conv_base, d_df_conv_delta_bf16, d_act_fp4, d_act_swz,
                               use_df_mxf4 ? d_act_pt : nullptr, use_df_mxf4 ? d_act_s_flat : nullptr,
                               gu_s2, n_blk, 0, 0);
                } else {
                    launch_pdl(s, dim3((kDfConvOut + 3) / 4, 1), dim3(128), 0,
                               mg5090_df_conv_proj_tile_kernel<16>, d_x, dw.mlp_conv_proj, d_df_conv_delta, n_blk);
                    launch_pdl(s, dim3(blk_d), dim3(256), 0,
                               mg5090_df_apply_dyn_conv2_kernel, d_x, dw.mlp_conv_base, d_df_conv_delta, (const __nv_bfloat16*)nullptr, d_branch_out, n_blk, 0);
                    if (!use_df_fp4) {
                        launch_pdl(s, dim3(blk_d2), dim3(256), 0,
                                   mg5090_bf16_to_fp16_kernel, d_branch_out, d_x_h16, tot_d);
                    }
                }
            }
            tick(pf_conv);
            bool df_fp4_mlp = false;
            bool df_gu_ok = false;
            if (use_df_mxf4 && (!do_mc || mc_lt) && dw.ffn_gu.s && dw.ffn_down.s) {
                launch_mxf4_pt<32, 4, 2>(s, dim3((2 * kFfn) / 32), dim3(256),
                                         dw.ffn_gu.w, dw.ffn_gu.s, d_act_pt, d_act_s_flat, d_ffn_gu_out, dw.ffn_gu.scale2 * gu_s2, 2 * kFfn, kDim, n_blk);
                df_gu_ok = true;
            } else if (use_df_fp4 && (!do_mc || mc_lt)) {
                df_gu_ok = run_lt_nvfp4_preq(s, dw.ffn_gu, d_act_fp4, d_act_swz, d_ffn_gu_out, m_pad, 2 * kFfn, kDim, gu_s2, false, dgu);
            } else if (use_df_fp4) {
                df_gu_ok = run_lt_nvfp4_dyn(s, dw.ffn_gu, do_mc ? d_branch_out : d_x, d_ffn_gu_out, n_blk, m_pad, 2 * kFfn, kDim, false, dgu);
            }
            if (df_gu_ok) {
                int q_blocks_mid = (n_blk * (kFfn >> 4) + 127) / 128;
                float mid_s2 = get_act_s2(dw.ffn_down);
                launch_pdl(s, dim3(q_blocks_mid), dim3(128), 0,
                           mg5090_swiglu_quant_nvfp4_swz_kernel, d_ffn_gu_out, d_act_fp4, d_act_swz,
                           use_df_mxf4 ? d_act_pt : nullptr, use_df_mxf4 ? d_act_s_flat : nullptr, mid_s2, n_blk, m_pad);
                if (use_df_mxf4 && dw.ffn_down.s) {
                    launch_mxf4_pt<16, 4, 4>(s, dim3(kDim / 16), dim3(128),
                                             dw.ffn_down.w, dw.ffn_down.s, d_act_pt, d_act_s_flat, d_branch_out, dw.ffn_down.scale2 * mid_s2, kDim, kFfn, n_blk);
                    df_fp4_mlp = true;
                } else if (run_lt_nvfp4_preq(s, dw.ffn_down, d_act_fp4, d_act_swz, d_branch_out, m_pad, kDim, kFfn, mid_s2, false, ddn)) {
                    df_fp4_mlp = true;
                }
            }
            if (!df_fp4_mlp) {
                if (use_df_fp4) launch_pdl(s, dim3(blk_d2), dim3(256), 0, mg5090_bf16_to_fp16_kernel, do_mc ? d_branch_out : d_x, d_x_h16, tot_d);
                launch_pdl(s, dim3((kFfn + 3) / 4, 1), dim3(128), 0,
                           mg5090_ffn_gu_swiglu_batch_h2_kernel<16, 2>, dw.ffn_gu.w, dw.ffn_gu.s, dw.ffn_gu.scale2, d_x_h16, d_ffn_mid, d_ffn_mid_h16, n_blk);
                launch_pdl(s, dim3((kDim + 3) / 4, 1), dim3(128), 0,
                           mg5090_w4a16_batch_h2_kernel<16, 2>, dw.ffn_down.w, dw.ffn_down.s, dw.ffn_down.scale2, d_ffn_mid_h16, d_branch_out, n_blk, kDim, kFfn);
            }
            if (do_mc && mc_lt) {
                launch_pdl(s, dim3(((tot_d >> 3) + 255) / 256), dim3(256), 0,
                           mg5090_df_apply_dyn_conv2_bf16_kernel, d_branch_out, dw.mlp_conv_base, d_df_conv_delta_bf16, d_df_h, d_df_h, n_blk, 1, 0);
            } else if (do_mc) {
                launch_pdl(s, dim3(blk_d), dim3(256), 0,
                           mg5090_df_apply_dyn_conv2_kernel, d_branch_out, dw.mlp_conv_base, d_df_conv_delta, d_df_h, d_df_h, n_blk, 1);
            } else {
                launch_pdl(s, dim3(blk_d2), dim3(256), 0,
                           mg5090_add_bf16_inplace_kernel, d_df_h, d_branch_out, tot_d);
            }
            tick(pf_ffn);
        }

        int use_sel = (g_df_sel && df_sel_h_proj && df_sel_pred && df_sel_succ) ? 1 : 0;
        int cand_stride = cand_stride_override > 0 ? cand_stride_override
            : ((g_df_leviathan && temp > 1e-5f) ? std::max(std::min(top_k > 0 ? top_k : kMaxTopK, kMaxTopK), kDfSelTopK) : kDfSelTopK);
        float lm_s2 = get_act_s2(lm_head);
        bool lm_ok = false;
        if (g_lm_fp4 && lm_head.s_swz) {
            const bool use_df_lm_mxf4 = use_df_mxf4 && lm_head.s && draft_k <= kMaxMxf4M;
            launch_pdl(s, dim3(n_blk), dim3(512), 0,
                       mg5090_rmsnorm_quant_fp4_kernel, d_df_h, df_norm, use_sel ? d_x : nullptr, d_act_fp4, d_act_swz,
                       use_df_lm_mxf4 ? d_act_pt : nullptr, use_df_lm_mxf4 ? d_act_s_flat : nullptr, lm_s2, n_blk, 1, kRmsEps, 0);
            if (use_df_lm_mxf4) {
                launch_mxf4_pt<32, 4, 2>(s, dim3((kVocab + 31) / 32), dim3(256),
                                         lm_head.w, lm_head.s, d_act_pt, d_act_s_flat, d_lm_bf16, lm_head.scale2 * lm_s2, kVocab, kDim, draft_k);
                lm_ok = true;
            } else {
                cublasLtMatmulDesc_t dlm = (use_gargs && g_descs_ready) ? g_desc_lm : nullptr;
                lm_ok = run_lt_nvfp4_preq(s, lm_head, d_act_fp4, d_act_swz, d_lm_bf16, m_pad, kVocab, kDim, lm_s2, false, dlm);
            }
        } else {
            launch_pdl(s, dim3(n_blk), dim3(256), 0,
                       mg5090_rmsnorm_kernel, d_df_h, df_norm, d_x, d_x_h16, n_blk, kDim, kRmsEps, 0);
            if (g_mxf4_m16 && lm_head.s && draft_k <= 64) {
                launch_lmhead_w4a16_tc<32, 4, 2>(s, dim3((kVocab + 31) / 32), dim3(256),
                                                 lm_head.w, lm_head.s, d_x_h16 + kDim, d_lm_bf16, lm_head.scale2 * (1.0f / 16.0f), kVocab, kDim, draft_k);
                lm_ok = true;
            }
        }
        if (lm_ok) {
            tick(pf_lm);
            launch_pdl(s, dim3(draft_k, kDfTopKSplits), dim3(256), 0,
                       mg5090_extract_topk_bf16_stage1_kernel, d_lm_bf16, d_df_cand_part_val, d_df_cand_part_idx, draft_k, kDfTopKSplits, cand_stride, g_df_logit_cap);
            launch_pdl(s, dim3(draft_k), dim3(256), 0,
                       mg5090_extract_topk_stage2_kernel, d_df_cand_part_val, d_df_cand_part_idx, d_df_cand_val, d_df_cand_idx, draft_k, kDfTopKSplits, cand_stride);
        } else {
            if (g_lm_fp4 && lm_head.s_swz) launch_pdl(s, dim3(blk_d2), dim3(256), 0, mg5090_bf16_to_fp16_kernel, d_x, d_x_h16, tot_d);
            launch_pdl(s, dim3((kVocab + 3) / 4, 1), dim3(128), 0,
                       mg5090_lmhead_logits_batch_h2_kernel<16, 2>, lm_head.w, lm_head.s, lm_head.scale2, d_x_h16 + kDim, d_logits, draft_k, g_df_logit_cap);
            tick(pf_lm);
            launch_pdl(s, dim3(draft_k), dim3(256), 0,
                       mg5090_extract_topk_kernel, d_logits, d_df_cand_val, d_df_cand_idx, draft_k, cand_stride);
        }
        if (use_sel) {
            run_lt_bf16_direct(s, df_sel_h_proj, d_x, d_df_h_proj_bf16, n_blk, kDfSelRank, kDim);
        }
        launch_pdl(s, dim3(1), dim3(512), 0,
                   mg5090_df_candidate_select_kernel,
                   anc_ptr, anchor_tok, d_df_cand_val, d_df_cand_idx, d_df_h_proj_bf16,
                   df_sel_pred, df_sel_succ, d_df_draft,
                   d_df_q_probs, d_df_q_idx, d_df_q_n,
                   draft_k, cand_stride, use_sel, g_df_leviathan, gargs, temp, top_p, top_k, min_p, seed);
        tick(pf_tk);
        if (g_df_prof && !use_gargs) {
            static int df_prof_cnt = 0;
            if (df_prof_cnt++ < 3) {
                fprintf(stderr, "MG5090_DF_PROF_DRAFT k=%d conv=%.2f qkv=%.2f attn=%.2f o=%.2f ffn=%.2f lm=%.2f tk_sel=%.2f\n",
                        draft_k, pf_conv, pf_qkv, pf_attn, pf_o, pf_ffn, pf_lm, pf_tk);
            }
            cudaEventDestroy(pe[0]); cudaEventDestroy(pe[1]);
        }
    }

    void run_target_batch(
        cudaStream_t s, int slot, const uint32_t* ids_ptr,
        const int32_t* b_slots, const int32_t* b_pos,
        int n_tok, int pos0, int sample_mode,
        float temp, float top_p, int top_k, float min_p,
        float rep_pen, float freq_pen, float pres_pen,
        const uint32_t* seen_toks, int n_seen, uint64_t seed,
        int capture_taps = 0, bool use_dec = false, bool use_gargs = false, int verify_stride_override = 0, int verify_row_stride = 0) {
        const bool is_verify = (sample_mode == 3);
        const bool is_prefill_tc = (g_use_w4a4_pf && ((is_verify && g_df_verify_tc) || (sample_mode == 2 && n_tok >= 1) || (!is_verify && n_tok >= g_tc_min_tok)));
        const bool is_prefill_attn = (!is_verify && b_slots == nullptr && b_pos == nullptr && n_tok >= 32);
        const int m_pad = is_prefill_tc ? ((n_tok <= 64) ? 64 : ((n_tok <= 128) ? 128 : ((n_tok <= 256) ? 256 : ((n_tok <= 512) ? 512 : ((n_tok <= 1024) ? 1024 : ((n_tok <= 2048) ? 2048 : 4096)))))) : n_tok;
        const bool use_t16 = (!is_prefill_tc && n_tok > 8 && n_tok <= 16);
        const C1GraphArgs* gargs = use_gargs ? d_c1_args : nullptr;

        __nv_bfloat16* sh = use_dec ? d_dec_h : d_h;
        __nv_bfloat16* sx = use_dec ? d_dec_x : d_x;
        __half* sx_h16 = use_dec ? d_dec_x_h16 : d_x_h16;
        __nv_bfloat16* sq = use_dec ? d_dec_q : d_q;
        __nv_bfloat16* sao = use_dec ? d_dec_attn_out : d_attn_out;
        __half* sao_h16 = use_dec ? d_dec_attn_out_h16 : d_attn_out_h16;
        __nv_bfloat16* sfmid = use_dec ? d_dec_ffn_mid : d_ffn_mid;
        __half* sfmid_h16 = use_dec ? d_dec_ffn_mid_h16 : d_ffn_mid_h16;
        __nv_bfloat16* sbr = use_dec ? d_dec_branch_out : d_branch_out;
        __nv_bfloat16* sqkvg = use_dec ? d_dec_qkvg_bf16 : d_qkvg_bf16;
        __nv_bfloat16* sfgu = use_dec ? d_dec_ffn_gu_out : d_ffn_gu_out;
        uint8_t* sfp4 = use_dec ? d_dec_act_fp4 : d_act_fp4;
        uint8_t* sswz = use_dec ? d_dec_act_swz : d_act_swz;
        uint8_t* spt = use_dec ? d_dec_act_pt : d_act_pt;
        uint8_t* ssflat = use_dec ? d_dec_act_s_flat : d_act_s_flat;
        const bool use_mxf4_qkv = is_prefill_tc && !is_prefill_attn && g_qkv_fp4 && g_mxf4_m16 && n_tok >= 1 && n_tok <= kMaxMxf4M && spt && ssflat && layers[0].qkvg.s && layers[0].o.s && layers[0].ffn_gu.s && layers[0].ffn_down.s;
        float* spo = use_dec ? d_dec_part_o : d_part_o;
        float* spm = use_dec ? d_dec_part_m : d_part_m;
        float* spl = use_dec ? d_dec_part_l : d_part_l;
        float* slogits = use_dec ? d_dec_logits : d_logits;
        __nv_bfloat16* slm = use_dec ? d_dec_lm_bf16 : d_lm_bf16;
        float* sam_v = use_dec ? d_dec_am_val : d_am_val;
        uint32_t* sam_i = use_dec ? d_dec_am_idx : d_am_idx;
        float* stk_v = use_dec ? d_dec_topk_val : d_topk_val;
        uint32_t* stk_i = use_dec ? d_dec_topk_idx : d_topk_idx;
        uint32_t* sout = use_dec ? d_dec_out_toks : d_out_toks;

        launch_pdl(s, dim3(n_tok), dim3(256), 0,
                   mg5090_embed_nvfp4_batch_kernel, embed.w, embed.s, embed.scale2, ids_ptr, sh, n_tok, 1);
        if (!use_dec && !is_verify && mm_splice_active && d_mm_splice && d_mm_pos_map && n_tok > 1) {
            launch_pdl(s, dim3(n_tok), dim3(256), 0,
                       mg5090_vis_splice_embeds_kernel, sh, reinterpret_cast<const int32_t*>(ids_ptr), d_mm_splice, d_mm_pos_map, n_tok, kDim, 200092, 200091);
        }
        const bool fuse_l0_fp4 = is_prefill_tc && g_qkv_fp4 && layers[0].qkvg.s_swz;
        if (fuse_l0_fp4) {
            launch_pdl(s, dim3(n_tok), dim3(512), 0,
                       mg5090_rmsnorm_quant_fp4_kernel, sh, layers[0].norm_in, nullptr, sfp4, sswz,
                       use_mxf4_qkv ? spt : nullptr, use_mxf4_qkv ? ssflat : nullptr,
                       get_act_s2(layers[0].qkvg), n_tok, 0, kRmsEps, 1);
        } else {
            launch_pdl(s, dim3(n_tok), dim3(256), 0,
                       mg5090_rmsnorm_kernel, sh, layers[0].norm_in, sx, (!is_prefill_tc) ? sx_h16 : nullptr, n_tok, kDim, kRmsEps, 1);
        }

        int tap_next = 0;
        float tv_qkvg = 0, tv_attn = 0, tv_o = 0, tv_ffn = 0, tv_lm = 0;
        cudaEvent_t ve[2] = {};
        if (g_df_prof && is_verify && !use_gargs) { cudaEventCreate(&ve[0]); cudaEventCreate(&ve[1]); cudaEventRecord(ve[0], s); }
        auto vtick = [&](float& acc) {
            if (!(g_df_prof && is_verify && !use_gargs)) return;
            cudaEventRecord(ve[1], s); cudaEventSynchronize(ve[1]);
            float ms = 0; cudaEventElapsedTime(&ms, ve[0], ve[1]); acc += ms;
            cudaEventRecord(ve[0], s);
        };
        const bool lm_tc_final = (is_verify && g_lm_fp4 && lm_head.s_swz && n_tok <= 64)
            || (sample_mode == 2 && g_lm_fp4 && lm_head.s_swz && n_tok >= 1 && n_tok <= 64);

        for (int l = 0; l < kLayers; ++l) {
            const TargetLayerW& lw = layers[l];
            const int is_g = mg5090_layer_is_global(l) ? 1 : 0;
            const int si = mg5090_swa_idx(l);
            const int gi = mg5090_global_idx(l);
            void* kv_ptr = is_g ? d_global_kv : d_swa_arena;
            float* kv_sc = is_g ? d_global_kv_scales : d_target_swa_scales;
            const int q_groups = is_g ? 1 : 4;
            const int n_splits = is_g ? compute_global_decode_splits(n_tok, use_dec) : 22;
            const bool use_fp4_qkv = is_prefill_tc && g_qkv_fp4 && lw.qkvg.s_swz && lw.o.s_swz;
            const bool use_fp4_mlp = is_prefill_tc && lw.ffn_gu.s_swz && lw.ffn_down.s_swz && lw.ffn_gu.input_scale > 0.0f && lw.ffn_down.input_scale > 0.0f;
            cublasLtMatmulDesc_t dqkv = (use_gargs && g_descs_ready) ? g_desc_t[l][0] : nullptr;
            cublasLtMatmulDesc_t do_d = (use_gargs && g_descs_ready) ? g_desc_t[l][1] : nullptr;
            cublasLtMatmulDesc_t dgu = (use_gargs && g_descs_ready) ? g_desc_t[l][2] : nullptr;
            cublasLtMatmulDesc_t ddn = (use_gargs && g_descs_ready) ? g_desc_t[l][3] : nullptr;

            if (use_mxf4_qkv) {
                launch_mxf4_pt<16, 4, 4>(s, dim3(kQkvgDim / 16), dim3(128),
                                         lw.qkvg.w, lw.qkvg.s, spt, ssflat, sqkvg, lw.qkvg.scale2 * get_act_s2(lw.qkvg), kQkvgDim, kDim, n_tok);
            } else if (use_fp4_qkv) {
                run_lt_nvfp4_preq(s, lw.qkvg, sfp4, sswz, sqkvg, m_pad, kQkvgDim, kDim, get_act_s2(lw.qkvg), use_dec, dqkv);
            } else if (use_t16) {
                dim3 gq((kQkvgDim + 3) / 4, 1);
                launch_pdl(s, gq, dim3(128), 0, mg5090_w4a16_batch_h2_kernel<16, 2>, lw.qkvg.w, lw.qkvg.s, lw.qkvg.scale2, sx_h16, sqkvg, n_tok, kQkvgDim, kDim);
            } else {
                dim3 gq((kQkvgDim + 3) / 4, (n_tok + 7) / 8);
                launch_pdl(s, gq, dim3(128), 0, mg5090_w4a16_batch_h2_kernel<8>, lw.qkvg.w, lw.qkvg.s, lw.qkvg.scale2, sx_h16, sqkvg, n_tok, kQkvgDim, kDim);
            }

            const bool use_swa_stage = (!is_g) && ((is_verify && n_tok <= kMaxGraphT) || (is_prefill_attn && n_tok > 1 && n_tok <= kMaxPrefillTok && b_slots == nullptr));
            const int swa_stage_base = is_verify ? (si * kMaxGraphT) : 0;
            launch_pdl(s, dim3(n_tok, kQHeads + 2 * kKvHeads), dim3(kHeadDim), 0,
                       mg5090_qknorm_rope_kv_write_kernel,
                       sqkvg, sq, kv_ptr, kv_sc, d_page_table, max_logical_pages, gargs, b_slots, b_pos,
                       n_tok, pos0, slot, is_g, kv_bf16, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes,
                       use_swa_stage ? d_swa_stage_kv : nullptr,
                       use_swa_stage ? d_swa_stage_sc : nullptr,
                       swa_stage_base);
            vtick(tv_qkvg);

            float o_s2 = get_act_s2(lw.o);
            if (is_prefill_attn) {
                int eff_tile = g_prefill_tile_mode;
                if (eff_tile == 0) {
                    eff_tile = (n_tok >= 128) ? 4 : 1;
                }
                if (eff_tile == 5 && !kv_bf16) {
                    static bool fp8_tc16_smem_ready = false;
                    if (!fp8_tc16_smem_ready) {
                        cudaFuncSetAttribute(mg5090_attn_prefill_gqa16_fp8_tc_kernel<16>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
                        fp8_tc16_smem_ready = true;
                    }
                    launch_pdl(s, dim3((n_tok + 15) / 16, kKvHeads), dim3(512), 32768,
                               mg5090_attn_prefill_gqa16_fp8_tc_kernel<16>,
                               sq, kv_ptr, kv_sc, d_page_table, max_logical_pages, sqkvg,
                               use_fp4_qkv ? nullptr : sao,
                               use_fp4_qkv ? sfp4 : nullptr,
                               use_fp4_qkv ? sswz : nullptr,
                               o_s2, n_tok, pos0, slot, is_g, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes,
                               use_swa_stage ? d_swa_stage_kv : nullptr,
                               use_swa_stage ? d_swa_stage_sc : nullptr,
                               swa_stage_base);
                } else if (eff_tile == 4 && !kv_bf16) {
                    launch_pdl(s, dim3((n_tok + 7) / 8, kKvHeads), dim3(256), 0,
                               mg5090_attn_prefill_gqa16_fp8_tc_kernel<8>,
                               sq, kv_ptr, kv_sc, d_page_table, max_logical_pages, sqkvg,
                               use_fp4_qkv ? nullptr : sao,
                               use_fp4_qkv ? sfp4 : nullptr,
                               use_fp4_qkv ? sswz : nullptr,
                               o_s2, n_tok, pos0, slot, is_g, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes,
                               use_swa_stage ? d_swa_stage_kv : nullptr,
                               use_swa_stage ? d_swa_stage_sc : nullptr,
                               swa_stage_base);
                } else if (eff_tile == 3 || eff_tile == 5) {
                    static bool tc_wide16_smem_ready = false;
                    if (!tc_wide16_smem_ready) {
                        cudaFuncSetAttribute(mg5090_attn_prefill_gqa16_tc_wide_kernel<16>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
                        tc_wide16_smem_ready = true;
                    }
                    launch_pdl(s, dim3((n_tok + 15) / 16, kKvHeads), dim3(512), 65536,
                               mg5090_attn_prefill_gqa16_tc_wide_kernel<16>,
                               sq, kv_ptr, kv_sc, d_page_table, max_logical_pages, sqkvg,
                               use_fp4_qkv ? nullptr : sao,
                               use_fp4_qkv ? sfp4 : nullptr,
                               use_fp4_qkv ? sswz : nullptr,
                               o_s2, n_tok, pos0, slot, is_g, kv_bf16, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes,
                               use_swa_stage ? d_swa_stage_kv : nullptr,
                               use_swa_stage ? d_swa_stage_sc : nullptr,
                               swa_stage_base);
                } else if (eff_tile == 2 || eff_tile == 4) {
                    launch_pdl(s, dim3((n_tok + 7) / 8, kKvHeads), dim3(256), 0,
                               mg5090_attn_prefill_gqa16_tc_wide_kernel<8>,
                               sq, kv_ptr, kv_sc, d_page_table, max_logical_pages, sqkvg,
                               use_fp4_qkv ? nullptr : sao,
                               use_fp4_qkv ? sfp4 : nullptr,
                               use_fp4_qkv ? sswz : nullptr,
                               o_s2, n_tok, pos0, slot, is_g, kv_bf16, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes,
                               use_swa_stage ? d_swa_stage_kv : nullptr,
                               use_swa_stage ? d_swa_stage_sc : nullptr,
                               swa_stage_base);
                } else {
                    launch_pdl(s, dim3((n_tok + 3) / 4, kKvHeads), dim3(128), 0,
                               mg5090_attn_prefill_gqa16_tc_kernel,
                               sq, kv_ptr, kv_sc, d_page_table, max_logical_pages, sqkvg,
                               use_fp4_qkv ? nullptr : sao,
                               use_fp4_qkv ? sfp4 : nullptr,
                               use_fp4_qkv ? sswz : nullptr,
                               o_s2, n_tok, pos0, slot, is_g, kv_bf16, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes,
                               use_swa_stage ? d_swa_stage_kv : nullptr,
                               use_swa_stage ? d_swa_stage_sc : nullptr,
                               swa_stage_base);
                }
                if (use_swa_stage) {
                    launch_pdl(s, dim3(1, n_tok), dim3(256), 0,
                               mg5090_commit_swa_stage_single_kernel,
                               d_swa_stage_kv, d_swa_stage_sc, d_swa_arena, d_target_swa_scales,
                               (const C1GraphArgs*)nullptr, (const int32_t*)nullptr,
                               n_tok, pos0, slot, si, 1, kv_bf16, swa_slot_stride_bytes, target_swa_layer_bytes);
                }
                if (!is_prefill_tc) {
                    int tot_a = n_tok * kQDim;
                    launch_pdl(s, dim3(((tot_a + 1) / 2 + 255) / 256), dim3(256), 0, mg5090_bf16_to_fp16_kernel, sao, sao_h16, tot_a);
                }
            } else if (is_verify && ((b_slots == nullptr && b_pos == nullptr) || (verify_row_stride >= 4 && (verify_row_stride % 4) == 0))) {
                const bool can_tile8 = false;
                int v_sp = is_g
                    ? (n_tok <= 4 ? 255 : (n_tok <= 8 ? 127 : (n_tok <= 16 ? 63 : (n_tok <= 32 ? 31 : (n_tok <= 48 ? 21 : 15)))))
                    : (n_tok >= 32 ? 4 : std::max(1, std::min(kVerifyAttnSplits, g_v_swa_splits)));
                if (can_tile8 && !kv_bf16) {
                    launch_pdl(s, dim3((n_tok + 3) / 4, kKvHeads, v_sp), dim3(128), 0,
                               mg5090_attn_verify_gqa16_tc_splitkv_fp8_kernel<4, 3>,
                               sq, kv_ptr, kv_sc, d_page_table, max_logical_pages, spo, spm, spl,
                               gargs, n_tok, pos0, slot, is_g, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes, v_sp,
                               b_slots, b_pos,
                               use_swa_stage ? d_swa_stage_kv : nullptr,
                               use_swa_stage ? d_swa_stage_sc : nullptr,
                               swa_stage_base, verify_row_stride);
                } else if (!kv_bf16) {
                    launch_pdl(s, dim3((n_tok + 3) / 4, kKvHeads, v_sp), dim3(128), 0,
                               mg5090_attn_verify_gqa16_tc_splitkv_fp8_kernel<4, 3>,
                               sq, kv_ptr, kv_sc, d_page_table, max_logical_pages, spo, spm, spl,
                               gargs, n_tok, pos0, slot, is_g, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes, v_sp,
                               b_slots, b_pos,
                               use_swa_stage ? d_swa_stage_kv : nullptr,
                               use_swa_stage ? d_swa_stage_sc : nullptr,
                               swa_stage_base, verify_row_stride);
                } else {
                    launch_pdl(s, dim3((n_tok + 3) / 4, kKvHeads, v_sp), dim3(128), 0,
                               mg5090_attn_verify_gqa16_tc_splitkv_kernel,
                               sq, kv_ptr, kv_sc, d_page_table, max_logical_pages, spo, spm, spl,
                               gargs, n_tok, pos0, slot, is_g, kv_bf16, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes, v_sp,
                               b_slots, b_pos,
                               use_swa_stage ? d_swa_stage_kv : nullptr,
                               use_swa_stage ? d_swa_stage_sc : nullptr,
                               swa_stage_base, verify_row_stride);
                }
                if (use_fp4_qkv) {
                    launch_pdl(s, dim3(n_tok, kQHeads), dim3(32), 0,
                               mg5090_attn_merge_gate_quant_fp4_kernel,
                               spo, spm, spl, sqkvg, sfp4, sswz,
                               use_mxf4_qkv ? spt : nullptr, use_mxf4_qkv ? ssflat : nullptr,
                               o_s2, n_tok, v_sp);
                } else {
                    launch_pdl(s, dim3(n_tok, kQHeads), dim3(kHeadDim), 0,
                               mg5090_attn_merge_gate_bf16_kernel,
                               spo, spm, spl, sqkvg, sao, (!is_prefill_tc) ? sao_h16 : nullptr, n_tok, v_sp);
                }
            } else {
                if (is_g) {
                    launch_pdl(s, dim3(n_tok, kKvHeads * q_groups, n_splits), dim3(32), 0,
                               mg5090_attn_splitkv_warp_kernel<16>,
                               sq, kv_ptr, kv_sc, d_page_table, max_logical_pages, spo, spm, spl,
                               gargs, b_slots, b_pos,
                               n_tok, pos0, slot, is_g, kv_bf16, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes, q_groups, n_splits,
                               (const void*)nullptr, (const float*)nullptr, 0, 0);
                } else {
                    launch_pdl(s, dim3(n_tok, kKvHeads * q_groups, n_splits), dim3(32), 0,
                               mg5090_attn_splitkv_warp_kernel<4>,
                               sq, kv_ptr, kv_sc, d_page_table, max_logical_pages, spo, spm, spl,
                               gargs, b_slots, b_pos,
                               n_tok, pos0, slot, is_g, kv_bf16, si, gi, swa_slot_stride_bytes, target_swa_layer_bytes, q_groups, n_splits,
                               use_swa_stage ? d_swa_stage_kv : nullptr,
                               use_swa_stage ? d_swa_stage_sc : nullptr,
                               swa_stage_base, verify_row_stride);
                }
                if (use_fp4_qkv) {
                    launch_pdl(s, dim3(n_tok, kQHeads), dim3(32), 0,
                               mg5090_attn_merge_gate_quant_fp4_kernel,
                               spo, spm, spl, sqkvg, sfp4, sswz,
                               use_mxf4_qkv ? spt : nullptr, use_mxf4_qkv ? ssflat : nullptr,
                               o_s2, n_tok, n_splits);
                } else {
                    launch_pdl(s, dim3(n_tok, kQHeads), dim3(kHeadDim), 0,
                               mg5090_attn_merge_gate_bf16_kernel,
                               spo, spm, spl, sqkvg, sao, (!is_prefill_tc) ? sao_h16 : nullptr, n_tok, n_splits);
                }
            }
            vtick(tv_attn);

            if (use_mxf4_qkv) {
                launch_mxf4_pt<16, 4, 4>(s, dim3(kDim / 16), dim3(128),
                                         lw.o.w, lw.o.s, spt, ssflat, sbr, lw.o.scale2 * o_s2, kDim, kQDim, n_tok);
            } else if (use_fp4_qkv) {
                run_lt_nvfp4_preq(s, lw.o, sfp4, sswz, sbr, m_pad, kDim, kQDim, o_s2, use_dec, do_d);
            } else if (use_t16) {
                dim3 go((kDim + 3) / 4, 1);
                launch_pdl(s, go, dim3(128), 0, mg5090_w4a16_batch_h2_kernel<16, 2>, lw.o.w, lw.o.s, lw.o.scale2, sao_h16, sbr, n_tok, kDim, kQDim);
            } else {
                dim3 go((kDim + 3) / 4, (n_tok + 7) / 8);
                launch_pdl(s, go, dim3(128), 0, mg5090_w4a16_batch_h2_kernel<8>, lw.o.w, lw.o.s, lw.o.scale2, sao_h16, sbr, n_tok, kDim, kQDim);
            }

            if (use_fp4_mlp) {
                launch_pdl(s, dim3(n_tok), dim3(512), 0,
                           mg5090_post_norm_res_pre_norm_quant_fp4_kernel,
                           sh, sbr, lw.norm_post_attn, lw.norm_pre_ffn, nullptr, sfp4, sswz,
                           use_mxf4_qkv ? spt : nullptr, use_mxf4_qkv ? ssflat : nullptr, (__nv_bfloat16*)nullptr, -1,
                           lw.ffn_gu.input_scale, n_tok, kPostNormEps, kRmsEps, 1);
            } else {
                launch_pdl(s, dim3(n_tok), dim3(256), 0,
                           mg5090_post_norm_res_add_pre_norm_kernel,
                           sh, sbr, lw.norm_post_attn, lw.norm_pre_ffn, sx, (!is_prefill_tc) ? sx_h16 : nullptr, n_tok, kPostNormEps, kRmsEps);
            }
            vtick(tv_o);

            if (use_fp4_mlp) {
                if (use_mxf4_qkv) {
                    launch_mxf4_pt<32, 4, 2>(s, dim3((2 * kFfn) / 32), dim3(256),
                                             lw.ffn_gu.w, lw.ffn_gu.s, spt, ssflat, sfgu, lw.ffn_gu.scale2 * lw.ffn_gu.input_scale, 2 * kFfn, kDim, n_tok);
                } else {
                    run_lt_nvfp4_preq(s, lw.ffn_gu, sfp4, sswz, sfgu, m_pad, 2 * kFfn, kDim, lw.ffn_gu.input_scale, use_dec, dgu);
                }
                int q_blocks_mid = (n_tok * (kFfn >> 4) + 127) / 128;
                launch_pdl(s, dim3(q_blocks_mid), dim3(128), 0,
                           mg5090_swiglu_quant_nvfp4_swz_kernel, sfgu, sfp4, sswz,
                           use_mxf4_qkv ? spt : nullptr, use_mxf4_qkv ? ssflat : nullptr, lw.ffn_down.input_scale, n_tok, m_pad);
                if (use_mxf4_qkv) {
                    launch_mxf4_pt<16, 4, 4>(s, dim3(kDim / 16), dim3(128),
                                             lw.ffn_down.w, lw.ffn_down.s, spt, ssflat, sbr, lw.ffn_down.scale2 * lw.ffn_down.input_scale, kDim, kFfn, n_tok);
                } else {
                    run_lt_nvfp4_preq(s, lw.ffn_down, sfp4, sswz, sbr, m_pad, kDim, kFfn, lw.ffn_down.input_scale, use_dec, ddn);
                }
            } else if (use_t16) {
                dim3 gf((kFfn + 3) / 4, 1);
                launch_pdl(s, gf, dim3(128), 0, mg5090_ffn_gu_swiglu_batch_h2_kernel<16, 2>, lw.ffn_gu.w, lw.ffn_gu.s, lw.ffn_gu.scale2, sx_h16, sfmid, sfmid_h16, n_tok);
                dim3 gd((kDim + 3) / 4, 1);
                launch_pdl(s, gd, dim3(128), 0, mg5090_w4a16_batch_h2_kernel<16, 2>, lw.ffn_down.w, lw.ffn_down.s, lw.ffn_down.scale2, sfmid_h16, sbr, n_tok, kDim, kFfn);
            } else {
                dim3 gf((kFfn + 3) / 4, (n_tok + 7) / 8);
                launch_pdl(s, gf, dim3(128), 0, mg5090_ffn_gu_swiglu_batch_h2_kernel<8>, lw.ffn_gu.w, lw.ffn_gu.s, lw.ffn_gu.scale2, sx_h16, sfmid, sfmid_h16, n_tok);
                dim3 gd((kDim + 3) / 4, (n_tok + 7) / 8);
                launch_pdl(s, gd, dim3(128), 0, mg5090_w4a16_batch_h2_kernel<8>, lw.ffn_down.w, lw.ffn_down.s, lw.ffn_down.scale2, sfmid_h16, sbr, n_tok, kDim, kFfn);
            }

            const bool take_tap = capture_taps && tap_next < 5 && l == kDfTapLayers[tap_next] + g_df_tap_shift;
            if (l + 1 < kLayers) {
                if (use_fp4_qkv) {
                    launch_pdl(s, dim3(n_tok), dim3(512), 0,
                               mg5090_post_norm_res_pre_norm_quant_fp4_kernel,
                               sh, sbr, lw.norm_post_ffn, layers[l + 1].norm_in, nullptr, sfp4, sswz,
                               use_mxf4_qkv ? spt : nullptr, use_mxf4_qkv ? ssflat : nullptr,
                               take_tap ? d_taps : (__nv_bfloat16*)nullptr, take_tap ? tap_next : -1,
                               get_act_s2(layers[l + 1].qkvg), n_tok, kPostNormEps, kRmsEps, 1);
                    if (take_tap) tap_next++;
                } else {
                    launch_pdl(s, dim3(n_tok), dim3(256), 0,
                               mg5090_post_norm_res_add_pre_norm_kernel,
                               sh, sbr, lw.norm_post_ffn, layers[l + 1].norm_in, sx, (!is_prefill_tc) ? sx_h16 : nullptr, n_tok, kPostNormEps, kRmsEps);
                    if (take_tap) {
                        int tot_v = n_tok * (kDim >> 3);
                        launch_pdl(s, dim3((tot_v + 255) / 256), dim3(256), 0,
                                   mg5090_copy_tap_kernel, sh, d_taps, tap_next, n_tok);
                        tap_next++;
                    }
                }
            } else if (lm_tc_final) {
                const bool use_mxf4_lm = use_mxf4_qkv && lm_head.s;
                launch_pdl(s, dim3(n_tok), dim3(512), 0,
                           mg5090_post_norm_res_pre_norm_quant_fp4_kernel,
                           sh, sbr, lw.norm_post_ffn, final_norm, nullptr, sfp4, sswz,
                           use_mxf4_lm ? spt : nullptr, use_mxf4_lm ? ssflat : nullptr, (__nv_bfloat16*)nullptr, -1,
                           get_act_s2(lm_head), n_tok, kPostNormEps, kRmsEps, 0);
            } else {
                launch_pdl(s, dim3(n_tok), dim3(256), 0,
                           mg5090_post_norm_res_add_pre_norm_kernel,
                           sh, sbr, lw.norm_post_ffn, nullptr, nullptr, nullptr, n_tok, kPostNormEps, kRmsEps);
            }
            vtick(tv_ffn);
        }

        if (sample_mode == 1) {
            const __nv_bfloat16* h_last = sh + (size_t)(n_tok - 1) * kDim;
            bool has_pen = (fabsf(rep_pen - 1.0f) > 1e-5f || fabsf(freq_pen) > 1e-5f || fabsf(pres_pen) > 1e-5f) && seen_toks && n_seen > 0;
            const int eff_k = (temp <= 1e-5f) ? 1 : top_k;
            const bool use_m1_mxf4 = g_m1_mxf4 && !has_pen && eff_k > 0 && eff_k <= kMaxTopK && g_lm_fp4 && g_mxf4_m16 && lm_head.s && spt && ssflat;
            if (use_m1_mxf4) {
                const float lm_s2 = get_act_s2(lm_head);
                constexpr int kLmM1Splits = 32;
                launch_pdl(s, dim3(1), dim3(512), 0, mg5090_rmsnorm_quant_fp4_kernel, h_last, final_norm, nullptr, sfp4, sswz, spt, ssflat, lm_s2, 1, 0, kRmsEps, 0);
                launch_mxf4_pt<32, 4, 2>(s, dim3((kVocab + 31) / 32), dim3(256),
                                         lm_head.w, lm_head.s, spt, ssflat, slm, lm_head.scale2 * lm_s2, kVocab, kDim, 1);
                launch_pdl(s, dim3(1, kLmM1Splits), dim3(256), 0, mg5090_extract_topk_bf16_stage1_kernel, slm, stk_v, stk_i, 1, kLmM1Splits, eff_k, 1);
                launch_pdl(s, dim3(1), dim3(256), 0, mg5090_topk_stage2_sample_kernel, stk_v, stk_i, kLmM1Splits, eff_k, (const C1GraphArgs*)nullptr, temp, top_p, min_p, seed, sout);
            } else {
                launch_pdl(s, dim3(1), dim3(256), 0, mg5090_rmsnorm_kernel, h_last, final_norm, sx, sx_h16, 1, kDim, kRmsEps, 0);
                if (!has_pen && temp <= 1e-5f) {
                    launch_pdl(s, dim3(kLmCtas), dim3(128), 0, mg5090_lmhead_argmax_fused_c1_kernel, lm_head.w, lm_head.s, lm_head.scale2, sx_h16, sam_v, sam_i);
                    launch_pdl(s, dim3(1), dim3(256), 0, mg5090_argmax_reduce_final_kernel, sam_v, sam_i, sout, kLmCtas);
                } else if (!has_pen && top_k > 0 && top_k <= kMaxTopK) {
                    launch_pdl(s, dim3(kTopKCtas), dim3(128), 0, mg5090_lmhead_topk_stage1_kernel, lm_head.w, lm_head.s, lm_head.scale2, sx_h16, stk_v, stk_i, top_k);
                    launch_pdl(s, dim3(1), dim3(256), 0, mg5090_topk_stage2_sample_kernel, stk_v, stk_i, kTopKCtas, top_k, (const C1GraphArgs*)nullptr, temp, top_p, min_p, seed, sout);
                } else {
                    launch_pdl(s, dim3((kVocab + 3) / 4, 1), dim3(128), 0, mg5090_lmhead_logits_batch_h2_kernel<8>, lm_head.w, lm_head.s, lm_head.scale2, sx_h16, slogits, 1, 1);
                    if (has_pen) {
                        int n_use = min(n_seen, 4096);
                        cudaMemcpyAsync(d_seen_toks, seen_toks, n_use * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
                        launch_pdl(s, dim3(1), dim3(512), 0, mg5090_apply_penalties_kernel, slogits, d_seen_toks, n_use, rep_pen, freq_pen, pres_pen);
                    }
                    const int s_sp1 = (temp <= 1e-5f || (top_k > 0 && top_k <= kMaxTopK)) ? 64 : 0;
                    if (s_sp1 > 0) {
                        launch_pdl(s, dim3(1, s_sp1), dim3(256), 0, mg5090_sample_logits_f32_stage1_kernel, slogits, stk_v, stk_i, 1, s_sp1, nullptr, nullptr, temp, top_k);
                    }
                    launch_pdl(s, dim3(1), dim3(256), 0, mg5090_sample_parallel_logits_kernel, slogits, sout, 1, nullptr, nullptr, nullptr, nullptr, nullptr, temp, top_p, top_k, min_p, seed, s_sp1 ? stk_v : nullptr, s_sp1 ? stk_i : nullptr, s_sp1);
                }
            }
        } else if (sample_mode == 2) {
            bool lm_m2_ok = false;
            if (lm_tc_final) {
                if (use_mxf4_qkv && lm_head.s) {
                    launch_mxf4_pt<32, 4, 2>(s, dim3((kVocab + 31) / 32), dim3(256),
                                             lm_head.w, lm_head.s, spt, ssflat, slm, lm_head.scale2 * get_act_s2(lm_head), kVocab, kDim, n_tok);
                    lm_m2_ok = true;
                } else {
                    lm_m2_ok = run_lt_nvfp4_preq(s, lm_head, sfp4, sswz, slm, 64, kVocab, kDim, get_act_s2(lm_head), use_dec);
                }
            }
            if (lm_m2_ok) {
                int l_blk = (int)(((size_t)n_tok * kVocab + 255) / 256);
                launch_pdl(s, dim3(std::min(l_blk, 4096)), dim3(256), 0,
                           mg5090_bf16_to_f32_logits_kernel, slm, slogits, n_tok, 1);
            } else {
                launch_pdl(s, dim3(n_tok), dim3(256), 0, mg5090_rmsnorm_kernel, sh, final_norm, sx, sx_h16, n_tok, kDim, kRmsEps, 0);
                if (n_tok > 8 && n_tok <= 16) {
                    launch_pdl(s, dim3((kVocab + 3) / 4, 1), dim3(128), 0, mg5090_lmhead_logits_batch_h2_kernel<16, 2>, lm_head.w, lm_head.s, lm_head.scale2, sx_h16, slogits, n_tok, 1);
                } else {
                    dim3 gl((kVocab + 3) / 4, (n_tok + 7) / 8);
                    launch_pdl(s, gl, dim3(128), 0, mg5090_lmhead_logits_batch_h2_kernel<8>, lm_head.w, lm_head.s, lm_head.scale2, sx_h16, slogits, n_tok, 1);
                }
            }
            const int s_sp2 = std::max(1, std::min(64, kTopKCtas / std::max(1, n_tok)));
            const float* b_tm = use_dec ? d_dec_b_temps : d_b_temps;
            const int32_t* b_tk = use_dec ? d_dec_b_top_ks : d_b_top_ks;
            launch_pdl(s, dim3(n_tok, s_sp2), dim3(256), 0, mg5090_sample_logits_f32_stage1_kernel, slogits, stk_v, stk_i, n_tok, s_sp2, b_tm, b_tk, temp, top_k);
            launch_pdl(s, dim3(n_tok), dim3(256), 0, mg5090_sample_parallel_logits_kernel, slogits, sout, n_tok,
                       b_tm,
                       use_dec ? d_dec_b_top_ps : d_b_top_ps,
                       b_tk,
                       use_dec ? d_dec_b_min_ps : d_b_min_ps,
                       use_dec ? d_dec_b_seeds : d_b_seeds,
                       temp, top_p, top_k, min_p, seed, stk_v, stk_i, s_sp2);
        } else if (sample_mode == 3) {
            cublasLtMatmulDesc_t dlm = (use_gargs && g_descs_ready) ? g_desc_lm : nullptr;
            int v_stride = verify_stride_override > 0 ? verify_stride_override
                : ((temp > 1e-5f) ? ((top_k > 0 && top_k <= kMaxTopK) ? top_k : kMaxTopK) : 1);
            bool lm_m3_ok = false;
            if (lm_tc_final) {
                if (use_mxf4_qkv && lm_head.s) {
                    launch_mxf4_pt<32, 4, 2>(s, dim3((kVocab + 31) / 32), dim3(256),
                                             lm_head.w, lm_head.s, spt, ssflat, slm, lm_head.scale2 * get_act_s2(lm_head), kVocab, kDim, n_tok);
                    lm_m3_ok = true;
                } else {
                    lm_m3_ok = run_lt_nvfp4_preq(s, lm_head, sfp4, sswz, slm, 64, kVocab, kDim, get_act_s2(lm_head), false, dlm);
                }
            }
            if (lm_m3_ok) {
                launch_pdl(s, dim3(n_tok, kDfTopKSplits), dim3(256), 0,
                           mg5090_extract_topk_bf16_stage1_kernel, slm, d_df_verify_part_val, d_df_verify_part_idx, n_tok, kDfTopKSplits, v_stride, 1);
                launch_pdl(s, dim3(n_tok), dim3(256), 0,
                           mg5090_extract_topk_stage2_kernel, d_df_verify_part_val, d_df_verify_part_idx, d_df_verify_val, d_df_verify_idx, n_tok, kDfTopKSplits, v_stride);
            } else {
                launch_pdl(s, dim3(n_tok), dim3(256), 0, mg5090_rmsnorm_kernel, sh, final_norm, sx, sx_h16, n_tok, kDim, kRmsEps, 0);
                if (g_mxf4_m16 && lm_head.s && n_tok <= 64) {
                    launch_lmhead_w4a16_tc<32, 4, 2>(s, dim3((kVocab + 31) / 32), dim3(256),
                                                     lm_head.w, lm_head.s, sx_h16, slm, lm_head.scale2 * (1.0f / 16.0f), kVocab, kDim, n_tok);
                    launch_pdl(s, dim3(n_tok, kDfTopKSplits), dim3(256), 0,
                               mg5090_extract_topk_bf16_stage1_kernel, slm, d_df_verify_part_val, d_df_verify_part_idx, n_tok, kDfTopKSplits, v_stride, 1);
                    launch_pdl(s, dim3(n_tok), dim3(256), 0,
                               mg5090_extract_topk_stage2_kernel, d_df_verify_part_val, d_df_verify_part_idx, d_df_verify_val, d_df_verify_idx, n_tok, kDfTopKSplits, v_stride);
                } else {
                    launch_pdl(s, dim3((kVocab + 3) / 4, (n_tok + 15) / 16), dim3(128), 0, mg5090_lmhead_logits_batch_h2_kernel<16, 2>, lm_head.w, lm_head.s, lm_head.scale2, sx_h16, slogits, n_tok, 1);
                    launch_pdl(s, dim3(n_tok), dim3(256), 0, mg5090_extract_topk_kernel, slogits, d_df_verify_val, d_df_verify_idx, n_tok, v_stride);
                }
            }
            vtick(tv_lm);
            if (g_df_prof && !use_gargs) {
                static int v_prof_cnt = 0;
                if (v_prof_cnt++ < 3) {
                    fprintf(stderr, "MG5090_DF_PROF_VERIFY n=%d tc=%d qkvg=%.2f attn=%.2f o=%.2f ffn=%.2f lm=%.2f\n",
                            n_tok, is_prefill_tc ? 1 : 0, tv_qkvg, tv_attn, tv_o, tv_ffn, tv_lm);
                }
                cudaEventDestroy(ve[0]); cudaEventDestroy(ve[1]);
            }
        }
    }

    cudaGraphExec_t ensure_df_round_graph(int draft_k, int cand_stride, int v_stride, int use_sel, int use_lev, bool* has_df_ctx_out = nullptr) {
        init_fixed_graph_descs();
        if (!g_descs_ready) return nullptr;
        const int want_df_ctx = (enable_dflash2 && df_loaded && g_df_ctx_fp4 && df_fc.s_swz && df_layers[0].qkv.s_swz) ? 1 : 0;
        df_graph_clock++;
        int pick = 0;
        for (int i = 0; i < 32; ++i) {
            DfGraphEntry& e = df_graphs[i];
            if (e.exec && e.draft_k == draft_k && e.cand_stride == cand_stride && e.v_stride == v_stride &&
                e.use_sel == use_sel && e.use_lev == use_lev && e.has_df_ctx == want_df_ctx) {
                e.lru = df_graph_clock;
                df_graph_hits++;
                if (has_df_ctx_out) *has_df_ctx_out = (e.has_df_ctx != 0);
                return e.exec;
            }
        }
        df_graph_misses++;
        get_lt_plan(draft_k + 1, kDfConvOut, kDim, 0);
        get_lt_plan(draft_k + 1, kDfSelRank, kDim, 0);
        get_lt_plan(64, 2 * kFfn, kDim, 1);
        get_lt_plan(64, kDim, kFfn, 1);
        get_lt_plan(64, kVocab, kDim, 1);
        if (want_df_ctx) {
            get_lt_plan(64, kDim, 5 * kDim, 1);
            get_lt_plan(64, kDfQkvDim, kDim, 1);
        }
        for (int i = 0; i < 32; ++i) {
            if (!df_graphs[i].exec) { pick = i; break; }
            if (df_graphs[i].lru < df_graphs[pick].lru) pick = i;
        }
        DfGraphEntry& e = df_graphs[pick];
        if (e.exec) { cudaGraphExecDestroy(e.exec); e.exec = nullptr; }
        cudaGraph_t g = nullptr;
        if (!check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "df_g_b")) return nullptr;
        run_dflash2_draft(stream, 0, 0, 0, draft_k, 1.0f, 0.95f, 64, 0.0f, 42ULL, true, cand_stride);
        cudaError_t ce1 = cudaGetLastError();
        if (ce1 != cudaSuccess) fprintf(stderr, "MG5090_DF_CAP_DRAFT_ERR k=%d: %s\n", draft_k, cudaGetErrorString(ce1));
        launch_pdl(stream, dim3(1), dim3(32), 0, mg5090_copy_draft_to_ids_kernel, d_df_in_toks, d_df_draft, d_tok_ids, draft_k);
        run_target_batch(stream, 0, d_tok_ids, nullptr, nullptr, draft_k + 1, 0, 3,
                         1.0f, 0.95f, 64, 0.0f, 1.0f, 0.0f, 0.0f, nullptr, 0, 42ULL, 1, false, true, v_stride);
        cudaError_t ce2 = cudaGetLastError();
        if (ce2 != cudaSuccess) fprintf(stderr, "MG5090_DF_CAP_VER_ERR k=%d: %s\n", draft_k, cudaGetErrorString(ce2));
        launch_pdl(stream, dim3(1), dim3(32), 0,
                   mg5090_df_verify_accept_topk_kernel,
                   d_df_verify_val, d_df_verify_idx, d_df_draft, d_df_q_probs, d_df_q_idx, d_df_q_n,
                   draft_k, v_stride, use_lev, d_c1_args, 1.0f, 0.95f, 64, 0.0f, 42ULL,
                   d_out_toks, d_df_n_emit, d_df_n_acc);
        launch_pdl(stream, dim3(kSwaLayers, draft_k + 1), dim3(256), 0,
                   mg5090_commit_swa_stage_single_kernel,
                   d_swa_stage_kv, d_swa_stage_sc, d_swa_arena, d_target_swa_scales,
                   d_c1_args, d_df_n_acc, draft_k + 1, 0, 0, 0, kSwaLayers, kv_bf16,
                   swa_slot_stride_bytes, target_swa_layer_bytes);
        if (want_df_ctx) {
            launch_pdl(stream, dim3(1), dim3(32), 0, mg5090_build_df_acc_mask_kernel, d_df_n_acc, d_df_write_mask, draft_k + 1);
            if (!project_and_cache_df_context_batch(stream, draft_k + 1, nullptr, nullptr, d_df_write_mask, &d_c1_args->pos, &d_c1_args->slot)) {
                cudaGraph_t tmp = nullptr;
                cudaStreamEndCapture(stream, &tmp);
                if (tmp) cudaGraphDestroy(tmp);
                return nullptr;
            }
        }
        if (!check_cuda(cudaStreamEndCapture(stream, &g), "df_g_e") || !g) return nullptr;
        cudaError_t ie = cudaGraphInstantiate(&e.exec, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        if (!check_cuda(ie, "df_g_i")) { e.exec = nullptr; return nullptr; }
        e.draft_k = draft_k; e.cand_stride = cand_stride; e.v_stride = v_stride; e.use_sel = use_sel; e.use_lev = use_lev; e.has_df_ctx = want_df_ctx; e.lru = df_graph_clock;
        if (has_df_ctx_out) *has_df_ctx_out = (want_df_ctx != 0);
        return e.exec;
    }

    cudaGraphExec_t ensure_bdf_round_graph(int n_slots, int draft_k, int cand_stride, int v_stride, int use_sel, int use_lev, int any_samp, int max_tk) {
        const int row_stride = draft_k + 1;
        const int n_tot = n_slots * row_stride;
        const int m_pad = align_up_i(n_tot, 64);
        bdf_graph_clock++;
        int pick = 0;
        for (int i = 0; i < 32; ++i) {
            BdfGraphEntry& e = bdf_graphs[i];
            if (e.exec && e.n_slots == n_slots && e.draft_k == draft_k && e.cand_stride == cand_stride &&
                e.v_stride == v_stride && e.use_sel == use_sel && e.use_lev == use_lev && e.any_samp == any_samp) {
                e.lru = bdf_graph_clock;
                return e.exec;
            }
        }
        get_lt_plan(n_tot, kDfConvOut, kDim, 0);
        get_lt_plan(n_tot, kDfSelRank, kDim, 0);
        get_lt_plan(m_pad, kDim, 5 * kDim, 1);
        get_lt_plan(m_pad, kDfQkvDim, kDim, 1);
        for (int i = 0; i < 32; ++i) {
            if (!bdf_graphs[i].exec) { pick = i; break; }
            if (bdf_graphs[i].lru < bdf_graphs[pick].lru) pick = i;
        }
        BdfGraphEntry& e = bdf_graphs[pick];
        if (e.exec) { cudaGraphExecDestroy(e.exec); e.exec = nullptr; }
        cudaGraph_t g = nullptr;
        if (!check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "bdf_g_b")) return nullptr;
        run_dflash2_draft_batch(stream, n_slots, draft_k, cand_stride);
        launch_pdl(stream, dim3(n_slots), dim3(32), 0, mg5090_copy_draft_to_ids_batch_kernel, d_df_anchors, d_df_draft, d_tok_ids, draft_k);
        run_target_batch(stream, 0, d_tok_ids, d_batch_slots, d_batch_pos, n_tot, 0, 3,
                         any_samp ? 1.0f : 0.0f, 0.95f, max_tk, 0.0f, 1.0f, 0.0f, 0.0f, nullptr, 0, 42ULL, 1, false, false, v_stride, row_stride);
        launch_pdl(stream, dim3(n_slots), dim3(256), 0,
                   mg5090_df_verify_accept_topk_batch_kernel,
                   d_df_verify_val, d_df_verify_idx, d_df_draft, d_df_q_probs, d_df_q_idx, d_df_q_n,
                   draft_k, row_stride, v_stride, use_lev,
                   d_b_temps, d_b_top_ps, d_b_top_ks, d_b_min_ps, d_b_seeds,
                   d_out_toks, d_df_n_emit, d_df_n_acc,
                   (const float*)nullptr, (const float*)nullptr, (const float*)nullptr,
                   (const uint32_t*)nullptr, (const int32_t*)nullptr, 0);
        launch_pdl(stream, dim3(n_slots), dim3(32), 0, mg5090_build_df_acc_mask_kernel, d_df_n_acc, d_df_write_mask, row_stride);
        launch_pdl(stream, dim3(kSwaLayers, n_tot), dim3(256), 0,
                   mg5090_commit_swa_stage_batch_kernel,
                   d_swa_stage_kv, d_swa_stage_sc, d_swa_arena, d_target_swa_scales,
                   d_batch_slots, d_batch_pos, d_df_n_acc, row_stride, kv_bf16,
                   swa_slot_stride_bytes, target_swa_layer_bytes);
        if (!project_and_cache_df_context_batch(stream, n_tot, d_batch_slots, d_batch_pos, d_df_write_mask)) {
            cudaGraph_t tmp = nullptr;
            cudaStreamEndCapture(stream, &tmp);
            if (tmp) cudaGraphDestroy(tmp);
            return nullptr;
        }
        if (!check_cuda(cudaStreamEndCapture(stream, &g), "bdf_g_e") || !g) return nullptr;
        cudaError_t ie = cudaGraphInstantiate(&e.exec, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        if (!check_cuda(ie, "bdf_g_i")) { e.exec = nullptr; return nullptr; }
        e.n_slots = n_slots; e.draft_k = draft_k; e.cand_stride = cand_stride; e.v_stride = v_stride;
        e.use_sel = use_sel; e.use_lev = use_lev; e.any_samp = any_samp; e.lru = bdf_graph_clock;
        return e.exec;
    }
};

extern "C" {

void mg5090_engine_destroy(void* ptr);

void* mg5090_engine_create(
    const char* mgbin_path,
    int max_seq_len,
    int max_slots,
    int kv_bf16,
    int swa_bf16,
    int enable_dflash2,
    double* boot_total_ms_out,
    double* boot_h2d_ms_out) {
    auto t_start = std::chrono::steady_clock::now();
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);
    if (const char* v = getenv("MG5090_PDL")) g_use_pdl = atoi(v);
    if (const char* v = getenv("MG5090_H2")) g_use_h2 = atoi(v);
    if (const char* v = getenv("MG5090_RPW")) g_use_rpw = atoi(v);
    if (const char* v = getenv("MG5090_FFN_RPW")) g_use_ffn_rpw = atoi(v);
    if (const char* v = getenv("MG5090_GRAPH")) g_use_graph = atoi(v);
    if (const char* v = getenv("MG5090_DFLASH2")) g_use_dflash2 = atoi(v);
    if (const char* v = getenv("MG5090_W4A4_PF")) g_use_w4a4_pf = atoi(v);
    if (const char* v = getenv("MG5090_DF_SEL")) g_df_sel = atoi(v);
    if (const char* v = getenv("MG5090_DF_CONV")) g_df_conv = atoi(v);
    if (const char* v = getenv("MG5090_DF_LOGIT_CAP")) g_df_logit_cap = atoi(v);
    if (const char* v = getenv("MG5090_DF_NORM_EMB")) g_df_norm_emb = atoi(v);
    if (const char* v = getenv("MG5090_DF_TAP_SHIFT")) g_df_tap_shift = atoi(v);
    if (const char* v = getenv("MG5090_DF_DRAFT_K")) g_df_draft_k = std::max(1, std::min(15, atoi(v)));
    if (const char* v = getenv("MG5090_DF_LEVIATHAN")) g_df_leviathan = atoi(v);
    if (const char* v = getenv("MG5090_DF_VERIFY_TC")) g_df_verify_tc = atoi(v);
    if (const char* v = getenv("MG5090_DF_LOG")) g_df_log = atoi(v);
    if (const char* v = getenv("MG5090_DF_PROF")) g_df_prof = atoi(v);
    if (const char* v = getenv("MG5090_DF_FP4")) g_df_fp4 = atoi(v);
    if (const char* v = getenv("MG5090_DF_CTX_FP4")) g_df_ctx_fp4 = atoi(v);
    if (const char* v = getenv("MG5090_DF_GRAPH")) g_df_graph = atoi(v);
    if (const char* v = getenv("MG5090_BDF_GRAPH")) g_bdf_graph = atoi(v);
    if (const char* v = getenv("MG5090_LT_AUTOTUNE")) g_lt_autotune = atoi(v);
    if (const char* v = getenv("MG5090_QKV_FP4")) g_qkv_fp4 = atoi(v);
    if (const char* v = getenv("MG5090_LM_FP4")) g_lm_fp4 = atoi(v);
    if (const char* v = getenv("MG5090_DYN_S2")) g_dyn_act_s2 = strtof(v, nullptr);
    if (const char* v = getenv("MG5090_TC_MIN_TOK")) g_tc_min_tok = std::max(2, atoi(v));
    if (const char* v = getenv("MG5090_MXF4_M16")) g_mxf4_m16 = atoi(v);
    if (const char* v = getenv("MG5090_M1_MXF4")) g_m1_mxf4 = atoi(v);
    if (const char* v = getenv("MG5090_V_SWA_SPLITS")) g_v_swa_splits = std::max(1, std::min(kVerifyAttnSplits, atoi(v)));
    if (const char* v = getenv("MG5090_DF_SPLITS")) g_df_splits = std::max(1, std::min(kDfAttnSplits, atoi(v)));
    if (const char* v = getenv("MG5090_PREFILL_TILE")) g_prefill_tile_mode = std::max(0, std::min(5, atoi(v)));

    auto* eng = new Mg5090Engine();
    eng->max_seq_len = max_seq_len;
    eng->max_slots = max_slots;
    eng->kv_bf16 = kv_bf16;
    eng->swa_bf16 = swa_bf16;
    eng->enable_dflash2 = enable_dflash2 && g_use_dflash2;

    auto t_hdr0 = std::chrono::steady_clock::now();
    if (!mgbin_path || !mgbin_path[0]) { delete eng; return nullptr; }
    int hfd = open(mgbin_path, O_RDONLY);
    if (hfd < 0) { delete eng; return nullptr; }
    uint8_t prefix[16];
    if (pread(hfd, prefix, 16, 0) != 16 || memcmp(prefix, "MGBIN001", 8) != 0) {
        close(hfd); delete eng; return nullptr;
    }
    uint64_t hdr_len = 0; memcpy(&hdr_len, prefix + 8, 8);
    std::string hdr_json(hdr_len, '\0');
    if (pread(hfd, hdr_json.data(), hdr_len, 16) != (ssize_t)hdr_len) {
        close(hfd); delete eng; return nullptr;
    }
    close(hfd);
    double hdr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hdr0).count();

    uint64_t data_offset = strtoull(hdr_json.c_str() + hdr_json.find("\"data_offset\":") + 14, nullptr, 10);
    uint64_t data_len = strtoull(hdr_json.c_str() + hdr_json.find("\"data_len\":") + 11, nullptr, 10);
    eng->data_len = data_len;

    auto t_ctx0 = std::chrono::steady_clock::now();
    float h_inv_freq[kHeadDim / 2];
    for (int i = 0; i < kHeadDim / 2; ++i) h_inv_freq[i] = 1.0f / powf(kRopeTheta, (float)(2 * i) / (float)kHeadDim);
    cudaMemcpyToSymbol(c_rope_inv_freq, h_inv_freq, sizeof(h_inv_freq));

    cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&eng->snap_stream, cudaStreamNonBlocking);
    double ctx_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ctx0).count();

    bool is_memfs = false;
#if defined(__linux__)
    struct statfs sfs{};
    is_memfs = (statfs(mgbin_path, &sfs) == 0) &&
        ((unsigned long)sfs.f_type == (unsigned long)TMPFS_MAGIC ||
         (unsigned long)sfs.f_type == (unsigned long)RAMFS_MAGIC);
#endif
    int eff_cpus = detect_eff_cpus();
    size_t eff_ram = detect_eff_ram_bytes();
    int gpu_numa = get_gpu_numa_node();

    size_t ring_budget = is_memfs
        ? std::max<size_t>(64ULL << 20, std::min<size_t>(128ULL << 20, eff_ram / 16))
        : std::max<size_t>(64ULL << 20, std::min<size_t>(512ULL << 20, eff_ram / 16));
    size_t CHUNK = is_memfs ? (32ULL << 20) : ((ring_budget >= (256ULL << 20)) ? (64ULL << 20) : (32ULL << 20));
    if (const char* cs = getenv("MG5090_CHUNK_MB")) CHUNK = (size_t)std::max(16, atoi(cs)) << 20;
    int n_slots = std::max(2, std::min(8, (int)(ring_budget / CHUNK)));
    if (const char* ns = getenv("MG5090_RING_SLOTS")) n_slots = std::max(2, std::min(16, atoi(ns)));
    int reader_threads = (eff_cpus <= 2) ? 1 : (is_memfs ? std::min(eff_cpus, 24) : std::max(2, std::min(16, eff_cpus / 2)));
    if (const char* rt_env = getenv("MG5090_BOOT_THREADS")) reader_threads = std::max(1, atoi(rt_env));
    unsigned int pin_flags = cudaHostAllocWriteCombined;
    if (const char* wc = getenv("MG5090_PIN_WC")) pin_flags = atoi(wc) ? cudaHostAllocWriteCombined : cudaHostAllocDefault;

    size_t swa_bpe = swa_bf16 ? 2 : 1;
    eng->target_swa_layer_bytes = 2ULL * kSwaWin * kKvHeads * kHeadDim * swa_bpe;
    eng->df_swa_layer_bytes = 2ULL * kSwaWin * kDfKvHeads * kHeadDim * swa_bpe;
    eng->target_swa_bytes = (size_t)kSwaLayers * eng->target_swa_layer_bytes;
    eng->draft_swa_bytes = eng->enable_dflash2 ? ((size_t)kDfLayers * eng->df_swa_layer_bytes) : 0;
    eng->swa_slot_stride_bytes = eng->target_swa_bytes + eng->draft_swa_bytes;
    size_t ts_sc_n = (size_t)kSwaLayers * 2 * kSwaWin * kKvHeads;
    size_t ds_sc_n = eng->enable_dflash2 ? ((size_t)kDfLayers * 2 * kSwaWin * kDfKvHeads) : 0;
    eng->swa_scales_elems = eng->swa_bf16 ? 0 : (ts_sc_n + ds_sc_n);

    double alloc_ms = 0.0;
    double pin_ms = 0.0;
    std::atomic<bool> alloc_ok{false};
    std::thread alloc_thr([&]() {
        auto ta0 = std::chrono::steady_clock::now();
        cudaError_t ae = cudaMalloc(&eng->d_weights, data_len);
        if (ae == cudaSuccess && eng->d_weights) {
            eng->check_cuda(cudaMalloc(&eng->d_swa_arena, (size_t)max_slots * eng->swa_slot_stride_bytes), "alloc_swa_arena");
            if (!swa_bf16) {
                eng->check_cuda(cudaMalloc(&eng->d_target_swa_scales, (size_t)max_slots * ts_sc_n * sizeof(float)), "alloc_t_swa_sc");
                if (eng->enable_dflash2)
                    eng->check_cuda(cudaMalloc(&eng->d_df_swa_scales, (size_t)max_slots * ds_sc_n * sizeof(float)), "alloc_df_swa_sc");
            }
            for (int bi = 0; bi < 2; ++bi) {
                eng->check_cuda(cudaMalloc(&eng->d_snap_bounce[bi], eng->swa_slot_stride_bytes), "snap_b");
                if (eng->swa_scales_elems) {
                    eng->check_cuda(cudaMalloc(&eng->d_snap_sc_bounce[bi], eng->swa_scales_elems * sizeof(float)), "snap_scb");
                }
            }
            alloc_ok.store(!eng->poisoned, std::memory_order_release);
        } else { fprintf(stderr, "MG5090 cudaMalloc(weights) failed: %s\n", cudaGetErrorString(ae)); eng->poisoned = true; }
        alloc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
    });
    auto t_lt_thr_start = std::chrono::steady_clock::now();
    std::atomic<bool> lt_warm_done{false};
    auto lt_shapes = std::vector<std::array<int, 4>>{
        {64, 2 * kFfn, kDim, 1}, {64, kDim, kFfn, 1}, {64, kQkvgDim, kDim, 1},
        {64, kDim, kQDim, 1}, {64, kDfQkvDim, kDim, 1}, {64, kDim, 5 * kDim, 1},
        {64, kVocab, kDim, 1},
        {128, 2 * kFfn, kDim, 1}, {128, kDim, kFfn, 1}, {128, kQkvgDim, kDim, 1},
        {128, kDim, kQDim, 1}, {128, kDfQkvDim, kDim, 1}, {128, kDim, 5 * kDim, 1},
        {192, kDim, 5 * kDim, 1}, {192, kDfQkvDim, kDim, 1},
        {5, kDfSelRank, kDim, 0}, {5, kDfConvOut, kDim, 0},
        {9, kDfSelRank, kDim, 0}, {9, kDfConvOut, kDim, 0},
        {13, kDfSelRank, kDim, 0}, {13, kDfConvOut, kDim, 0},
        {16, kDfSelRank, kDim, 0}, {16, kDfConvOut, kDim, 0},
        {24, kDfSelRank, kDim, 0}, {24, kDfConvOut, kDim, 0},
        {32, kDfSelRank, kDim, 0}, {32, kDfConvOut, kDim, 0},
        {48, kDfSelRank, kDim, 0}, {48, kDfConvOut, kDim, 0},
        {64, kDfSelRank, kDim, 0}, {64, kDfConvOut, kDim, 0},
        {256, 2 * kFfn, kDim, 1}, {256, kDim, kFfn, 1}, {256, kQkvgDim, kDim, 1},
        {256, kDim, kQDim, 1}, {256, kDim, 5 * kDim, 1}, {256, kDfQkvDim, kDim, 1},
        {512, 2 * kFfn, kDim, 1}, {512, kDim, kFfn, 1}, {512, kQkvgDim, kDim, 1},
        {512, kDim, kQDim, 1},
        {1024, 2 * kFfn, kDim, 1}, {1024, kDim, kFfn, 1}, {1024, kQkvgDim, kDim, 1},
        {1024, kDim, kQDim, 1},
        {2048, 2 * kFfn, kDim, 1}, {2048, kDim, kFfn, 1}, {2048, kQkvgDim, kDim, 1},
        {2048, kDim, kQDim, 1},
        {4096, 2 * kFfn, kDim, 1}, {4096, kDim, kFfn, 1}, {4096, kQkvgDim, kDim, 1},
        {4096, kDim, kQDim, 1},
    };
    std::thread lt_init_thr([&]() {
        cublasLtCreate(&eng->cublaslt);
        eng->load_lt_cache(mgbin_path);
        if (g_use_w4a4_pf && !eng->lt_cache_recs.empty()) {
            for (const auto& s4 : lt_shapes) {
                bool in_cache = false;
                for (const auto& rec : eng->lt_cache_recs) {
                    if (rec.m_pad == s4[0] && rec.n == s4[1] && rec.k == s4[2] && rec.kind == s4[3]) {
                        in_cache = true;
                        break;
                    }
                }
                if (in_cache) eng->get_lt_plan(s4[0], s4[1], s4[2], s4[3]);
            }
        }
        lt_warm_done.store(true, std::memory_order_release);
    });
    (void)t_lt_thr_start;

    auto t_h2d0 = std::chrono::steady_clock::now();
    const char* boot_mode = is_memfs ? "tmpfs-wc-ring" : "pread-wc-ring";
    std::vector<uint8_t*> h_stage(16, nullptr);
    std::vector<cudaEvent_t> ev(16, nullptr);
    std::vector<int> fds;
    std::thread free_thr;
    bool use_odirect = false;
    std::vector<std::thread> pool;
    {
        auto tp0 = std::chrono::steady_clock::now();
        for (int s = 0; s < n_slots; ++s) {
            cudaHostAlloc(&h_stage[s], CHUNK, pin_flags);
            cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming);
        }
        pin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        fds.assign(reader_threads, -1);
#if defined(__linux__) && defined(O_DIRECT)
        if (!is_memfs && (data_offset % 4096ULL) == 0) {
            fds[0] = open(mgbin_path, O_RDONLY | O_DIRECT);
            if (fds[0] >= 0) {
                use_odirect = true;
                for (int t = 1; t < reader_threads; ++t) {
                    fds[t] = open(mgbin_path, O_RDONLY | O_DIRECT);
                    if (fds[t] < 0) { use_odirect = false; break; }
                }
            }
        }
#endif
        if (!use_odirect) {
            for (int t = 0; t < reader_threads; ++t) {
                if (fds[t] >= 0) close(fds[t]);
                fds[t] = open(mgbin_path, O_RDONLY);
            }
        }
        boot_mode = is_memfs ? "tmpfs-wc-ring" : (use_odirect ? "ssd-odirect-ring" : "pread-wc-ring");
        const int num_chunks = (int)((data_len + CHUNK - 1) / CHUNK);
        int sub_max = (CHUNK >= (64ULL << 20)) ? 8 : 4;
        if (CHUNK <= (16ULL << 20)) sub_max = 2;
        const int sub_per_chunk = is_memfs ? std::min(reader_threads, sub_max) : std::min(reader_threads, 4);
        const int total_jobs = num_chunks * sub_per_chunk;
        std::vector<std::atomic<int>> chunk_done(num_chunks);
        for (int c = 0; c < num_chunks; ++c) chunk_done[c].store(0, std::memory_order_relaxed);
        std::atomic<int> slot_ready[16];
        for (int s = 0; s < n_slots; ++s) slot_ready[s].store(0, std::memory_order_relaxed);
        std::atomic<int> slot_gen_free[16];
        for (int s = 0; s < n_slots; ++s) slot_gen_free[s].store(0, std::memory_order_relaxed);
        std::atomic<int> next_job{0};
        std::atomic<bool> io_err{false};

        pool.reserve(reader_threads);
        for (int t = 0; t < reader_threads; ++t) {
            int fd = fds[t];
            pool.emplace_back([&, fd]() {
                if (!is_memfs && eff_cpus > 2) pin_current_thread_to_numa(gpu_numa);
                while (!io_err.load(std::memory_order_relaxed)) {
                    int j = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (j >= total_jobs) break;
                    int c_idx = j / sub_per_chunk;
                    int sub = j % sub_per_chunk;
                    int s = c_idx % n_slots;
                    int gen = c_idx / n_slots;
                    while (slot_gen_free[s].load(std::memory_order_acquire) < gen) {
                        if (io_err.load(std::memory_order_relaxed)) return;
                        std::this_thread::yield();
                    }
                    uint64_t off = (uint64_t)c_idx * CHUNK;
                    size_t len = (size_t)std::min<uint64_t>(CHUNK, data_len - off);
                    size_t stripe = ((len + sub_per_chunk - 1) / sub_per_chunk + 4095ULL) & ~4095ULL;
                    size_t lo = (size_t)sub * stripe;
                    if (lo < len) {
                        size_t hi = std::min(len, lo + stripe);
                        size_t done = 0, raw_need = hi - lo;
                        size_t aligned_need = use_odirect ? ((raw_need + 4095ULL) & ~4095ULL) : raw_need;
                        while (done < aligned_need) {
                            ssize_t r = pread(fd, h_stage[s] + lo + done, aligned_need - done, (off_t)(data_offset + off + lo + done));
                            if (r == 0 && use_odirect && done >= raw_need) break;
                            if (r <= 0) { io_err.store(true, std::memory_order_release); return; }
                            done += (size_t)r;
                        }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
                        if (!is_memfs && !use_odirect && eff_ram < (48ULL << 30)) {
                            posix_fadvise(fd, (off_t)(data_offset + off + lo), (off_t)raw_need, POSIX_FADV_DONTNEED);
                        }
#endif
                    }
                    if (chunk_done[c_idx].fetch_add(1, std::memory_order_acq_rel) + 1 == sub_per_chunk) {
                        slot_ready[s].store(c_idx + 1, std::memory_order_release);
                    }
                }
            });
        }

        alloc_thr.join();
        bool ev_rec[16] = {};
        int ev_gen[16] = {};
        if (alloc_ok.load(std::memory_order_acquire) && !eng->poisoned) {
            for (int c_idx = 0; c_idx < num_chunks; ++c_idx) {
                int s = c_idx % n_slots;
                int gen = c_idx / n_slots;
                while (slot_ready[s].load(std::memory_order_acquire) != c_idx + 1) {
                    if (io_err.load(std::memory_order_relaxed)) break;
                    std::this_thread::yield();
                }
                if (io_err.load(std::memory_order_relaxed)) break;
                if (ev_rec[s]) {
                    cudaEventSynchronize(ev[s]);
                    ev_rec[s] = false;
                    slot_gen_free[s].store(ev_gen[s], std::memory_order_release);
                }
                uint64_t off = (uint64_t)c_idx * CHUNK;
                size_t len = (size_t)std::min<uint64_t>(CHUNK, data_len - off);
                cudaMemcpyAsync(eng->d_weights + off, h_stage[s], len, cudaMemcpyHostToDevice, eng->stream);
                cudaEventRecord(ev[s], eng->stream);
                ev_rec[s] = true;
                ev_gen[s] = gen + 1;
                for (int k = 0; k < n_slots; ++k) {
                    if (ev_rec[k] && cudaEventQuery(ev[k]) == cudaSuccess) {
                        ev_rec[k] = false;
                        slot_gen_free[k].store(ev_gen[k], std::memory_order_release);
                    }
                }
                if (c_idx + 1 < num_chunks) {
                    int next_s = (c_idx + 1) % n_slots;
                    int next_gen = (c_idx + 1) / n_slots;
                    if (ev_rec[next_s] && ev_gen[next_s] == next_gen) {
                        cudaEventSynchronize(ev[next_s]);
                        ev_rec[next_s] = false;
                        slot_gen_free[next_s].store(ev_gen[next_s], std::memory_order_release);
                    }
                }
            }
            cudaStreamSynchronize(eng->stream);
        }
        for (int s = 0; s < n_slots; ++s) slot_gen_free[s].store(1 << 20, std::memory_order_release);
        for (auto& th : pool) th.join();
        free_thr = std::thread([h_mv = std::move(h_stage), e_mv = std::move(ev), f_mv = std::move(fds), n_slots]() {
            auto tfp0 = std::chrono::steady_clock::now();
            for (int s = 0; s < n_slots; ++s) {
                if (e_mv[s]) cudaEventDestroy(e_mv[s]);
                if (h_mv[s]) cudaFreeHost(h_mv[s]);
            }
            for (int fd : f_mv) if (fd >= 0) close(fd);
            double free_pin_ms_local = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tfp0).count();
            fprintf(stderr, "MG5090_BOOT_IO_FREE free_pin_ms=%.1f\n", free_pin_ms_local);
        });
    }
    double h2d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h2d0).count();

    if (eng->poisoned || !alloc_ok.load()) { if (free_thr.joinable()) free_thr.join(); lt_init_thr.join(); delete eng; return nullptr; }
    auto t_bind0 = std::chrono::steady_clock::now();
    eng->bind_manifest_pointers(hdr_json);
    double bind_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_bind0).count();

    auto t_swz0 = std::chrono::steady_clock::now();
    size_t swz_qkvg = (size_t)align_up_i(kQkvgDim, 128) * align_up_i(kDim >> 4, 4);
    size_t swz_o = (size_t)align_up_i(kDim, 128) * align_up_i(kQDim >> 4, 4);
    size_t swz_ffn_gu = (size_t)align_up_i(2 * kFfn, 128) * align_up_i(kDim >> 4, 4);
    size_t swz_ffn_dn = (size_t)align_up_i(kDim, 128) * align_up_i(kFfn >> 4, 4);
    size_t swz_lm = (size_t)align_up_i(kVocab, 128) * align_up_i(kDim >> 4, 4);
    size_t swz_df_qkv = (size_t)align_up_i(kDfQkvDim, 128) * align_up_i(kDim >> 4, 4);
    size_t swz_df_gu = (size_t)align_up_i(2 * kFfn, 128) * align_up_i(kDim >> 4, 4);
    size_t swz_df_dn = (size_t)align_up_i(kDim, 128) * align_up_i(kFfn >> 4, 4);
    size_t swz_df_fc = (size_t)align_up_i(kDim, 128) * align_up_i((5 * kDim) >> 4, 4);
    auto need_swz = [](const Nvfp4Ref& r, size_t sz) -> size_t {
        return (r.s && !r.s_swz) ? sz : 0;
    };
    size_t extra_swz_bytes = need_swz(eng->lm_head, swz_lm);
    for (int l = 0; l < kLayers; ++l) {
        extra_swz_bytes += need_swz(eng->layers[l].qkvg, swz_qkvg);
        extra_swz_bytes += need_swz(eng->layers[l].o, swz_o);
        extra_swz_bytes += need_swz(eng->layers[l].ffn_gu, swz_ffn_gu);
        extra_swz_bytes += need_swz(eng->layers[l].ffn_down, swz_ffn_dn);
    }
    if (eng->df_loaded) {
        extra_swz_bytes += need_swz(eng->df_fc, swz_df_fc);
        for (int dl = 0; dl < kDfLayers; ++dl) {
            extra_swz_bytes += need_swz(eng->df_layers[dl].qkv, swz_df_qkv);
            extra_swz_bytes += need_swz(eng->df_layers[dl].o, swz_o);
            extra_swz_bytes += need_swz(eng->df_layers[dl].ffn_gu, swz_df_gu);
            extra_swz_bytes += need_swz(eng->df_layers[dl].ffn_down, swz_df_dn);
        }
    }
    if (extra_swz_bytes > 0) {
        cudaError_t swz_ae = cudaMalloc(&eng->d_extra_swz, extra_swz_bytes);
        if (swz_ae != cudaSuccess || !eng->d_extra_swz) {
            fprintf(stderr, "MG5090 cudaMalloc(extra_swz) failed (%zu B): %s\n",
                    extra_swz_bytes, cudaGetErrorString(swz_ae));
            eng->d_extra_swz = nullptr;
            eng->poisoned = true;
            if (free_thr.joinable()) free_thr.join();
            lt_init_thr.join();
            mg5090_engine_destroy(eng);
            return nullptr;
        }
        size_t off = 0;
        auto swz_one = [&](Nvfp4Ref& r, int N, int K, size_t sz) {
            if (!r.s || r.s_swz) return;
            uint8_t* dst = eng->d_extra_swz + off;
            off += sz;
            int kg = K >> 4;
            int np = align_up_i(N, 128), kp = align_up_i(kg, 4);
            size_t tot = (size_t)np * kp;
            int blocks = (int)std::min<size_t>((tot + 255) / 256, 8192);
            mg5090_swizzle_scales_128x4_kernel<<<blocks, 256, 0, eng->stream>>>(r.s, dst, N, kg);
            r.s_swz = dst;
        };
        for (int l = 0; l < kLayers; ++l) {
            swz_one(eng->layers[l].qkvg, kQkvgDim, kDim, swz_qkvg);
            swz_one(eng->layers[l].o, kDim, kQDim, swz_o);
            swz_one(eng->layers[l].ffn_gu, 2 * kFfn, kDim, swz_ffn_gu);
            swz_one(eng->layers[l].ffn_down, kDim, kFfn, swz_ffn_dn);
        }
        swz_one(eng->lm_head, kVocab, kDim, swz_lm);
        if (eng->df_loaded) {
            swz_one(eng->df_fc, kDim, 5 * kDim, swz_df_fc);
            for (int dl = 0; dl < kDfLayers; ++dl) {
                swz_one(eng->df_layers[dl].qkv, kDfQkvDim, kDim, swz_df_qkv);
                swz_one(eng->df_layers[dl].o, kDim, kQDim, swz_o);
                swz_one(eng->df_layers[dl].ffn_gu, 2 * kFfn, kDim, swz_df_gu);
                swz_one(eng->df_layers[dl].ffn_down, kDim, kFfn, swz_df_dn);
            }
        }
        cudaStreamSynchronize(eng->stream);
    }
    double swz_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_swz0).count();

    size_t g_bpe = kv_bf16 ? 2 : 1;
    eng->global_page_bytes = (size_t)kGlobalLayers * 2 * kPageTok * kKvHeads * kHeadDim * g_bpe;
    eng->max_logical_pages = (max_seq_len + kPageTok - 1) / kPageTok;
    size_t free_vram = 0, total_vram = 0;
    cudaMemGetInfo(&free_vram, &total_vram);
    size_t slab_reserve = std::max<size_t>(1536ULL << 20, (size_t)kMaxPrefillTok * 360000ULL + (1024ULL << 20));
    size_t usable_kv = (free_vram > slab_reserve) ? (free_vram - slab_reserve) : eng->global_page_bytes * 256;
    int cap_phys = (int)(usable_kv / eng->global_page_bytes);
    eng->max_phys_pages = std::max(eng->max_logical_pages, std::min(cap_phys, eng->max_logical_pages * 3));
    if (eng->max_phys_pages > cap_phys && cap_phys >= 256) eng->max_phys_pages = cap_phys;
    size_t g_bytes = (size_t)eng->max_phys_pages * eng->global_page_bytes;
    size_t g_res = (g_bytes + ((2ULL << 20) - 1)) & ~((2ULL << 20) - 1);
    auto t_vmm0 = std::chrono::steady_clock::now();
    if (cuMemAddressReserve(&eng->vmm_va, g_res, 2ULL << 20, 0, 0) == CUDA_SUCCESS) {
        eng->used_vmm = true;
        eng->vmm_reserved_bytes = g_res;
        eng->d_global_kv = reinterpret_cast<uint8_t*>(eng->vmm_va);
        if (!eng->ensure_vmm_mapped_for_phys(std::min(eng->max_phys_pages, 512))) {
            cuMemAddressFree(eng->vmm_va, g_res);
            eng->used_vmm = false;
        }
    }
    if (!eng->used_vmm) eng->check_cuda(cudaMalloc(&eng->d_global_kv, std::min(g_bytes, usable_kv)), "alloc_g_kv");
    if (!kv_bf16) eng->check_cuda(cudaMalloc(&eng->d_global_kv_scales, (size_t)eng->max_phys_pages * kGlobalLayers * 2 * kPageTok * kKvHeads * sizeof(float)), "alloc_g_kv_sc");
    size_t pt_elems = (size_t)max_slots * eng->max_logical_pages;
    eng->h_page_table.assign(pt_elems, -1);
    eng->phys_refcount.assign(eng->max_phys_pages, 0);
    cudaMalloc(&eng->d_page_table, pt_elems * sizeof(int32_t));
    cudaMemset(eng->d_page_table, 0xff, pt_elems * sizeof(int32_t));
    cudaMallocHost(&eng->h_pt_pin, pt_elems * sizeof(int32_t));
    memset(eng->h_pt_pin, 0xff, pt_elems * sizeof(int32_t));
    double vmm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vmm0).count();

    int max_persist = 0;
    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, 0);
    if (max_persist > 0) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)max_persist);

    auto t_gc0 = std::chrono::steady_clock::now();
    CUdevResource sm_res{};
    if (cuDeviceGetDevResource(0, &sm_res, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
        const unsigned int pf_sms[Mg5090Engine::kGreenRungs] = {24, 40, 56, 64, 80, 96};
        bool all_ok = true;
        for (int p = 0; p < Mg5090Engine::kGreenRungs; ++p) {
            CUdevResource out_pf{}, rem{};
            CUdevResourceDesc dp{}, dd{};
            unsigned int nb = 1;
            if (cuDevSmResourceSplitByCount(&out_pf, &nb, &sm_res, &rem, 0, pf_sms[p]) != CUDA_SUCCESS ||
                cuDevResourceGenerateDesc(&dp, &out_pf, 1) != CUDA_SUCCESS ||
                cuDevResourceGenerateDesc(&dd, &rem, 1) != CUDA_SUCCESS ||
                cuGreenCtxCreate(&eng->gctx_pf[p], dp, 0, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS ||
                cuGreenCtxCreate(&eng->gctx_dec[p], dd, 0, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
                all_ok = false; break;
            }
            CUstream ps = nullptr, ds = nullptr;
            if (cuGreenCtxStreamCreate(&ps, eng->gctx_pf[p], CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS ||
                cuGreenCtxStreamCreate(&ds, eng->gctx_dec[p], CU_STREAM_NON_BLOCKING, -1) != CUDA_SUCCESS) {
                all_ok = false; break;
            }
            eng->gctx_pf_stream[p] = reinterpret_cast<cudaStream_t>(ps);
            eng->gctx_dec_stream[p] = reinterpret_cast<cudaStream_t>(ds);
        }
        eng->green_ctx_ok = all_ok ? 1 : 0;
    }
    double gc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gc0).count();

    auto t_slab0 = std::chrono::steady_clock::now();
    const int MB = kMaxPrefillTok;
    const int MD = kDecScratchTok;
    auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
    size_t slab_bytes = 0;
    auto reserve = [&](size_t bytes) -> size_t { size_t o = slab_bytes; slab_bytes += align256(bytes); return o; };
    size_t o_tok_ids = reserve(MB * sizeof(uint32_t));
    size_t o_batch_slots = reserve(kMaxBatchSlots * sizeof(int32_t));
    size_t o_batch_pos = reserve(kMaxBatchSlots * sizeof(int32_t));
    size_t o_b_temps = reserve(kMaxBatchSlots * sizeof(float));
    size_t o_b_top_ps = reserve(kMaxBatchSlots * sizeof(float));
    size_t o_b_top_ks = reserve(kMaxBatchSlots * sizeof(int32_t));
    size_t o_b_min_ps = reserve(kMaxBatchSlots * sizeof(float));
    size_t o_b_seeds = reserve(kMaxBatchSlots * sizeof(uint64_t));
    size_t o_b_rep_pen = reserve(kMaxBatchSlots * sizeof(float));
    size_t o_b_freq_pen = reserve(kMaxBatchSlots * sizeof(float));
    size_t o_b_pres_pen = reserve(kMaxBatchSlots * sizeof(float));
    size_t o_b_seen_toks = reserve((size_t)kMaxBatchSlots * kMaxBatchSeen * sizeof(uint32_t));
    size_t o_b_n_seen = reserve(kMaxBatchSlots * sizeof(int32_t));
    size_t o_seen_toks = reserve(4096 * sizeof(uint32_t));
    size_t o_h = reserve((size_t)MB * kDim * sizeof(__nv_bfloat16));
    size_t o_x = reserve((size_t)MB * kDim * sizeof(__nv_bfloat16));
    size_t o_x_h16 = reserve((size_t)MB * kDim * sizeof(__half));
    size_t o_q = reserve((size_t)MB * kQDim * sizeof(__nv_bfloat16));
    size_t o_attn_out = reserve((size_t)MB * kQDim * sizeof(__nv_bfloat16));
    size_t o_attn_out_h16 = reserve((size_t)MB * kQDim * sizeof(__half));
    size_t o_ffn_mid = reserve((size_t)MB * kFfn * sizeof(__nv_bfloat16));
    size_t o_ffn_mid_h16 = reserve((size_t)MB * kFfn * sizeof(__half));
    size_t o_branch_out = reserve((size_t)MB * kDim * sizeof(__nv_bfloat16));
    size_t o_qkvg_bf16 = reserve((size_t)MB * kQkvgDim * sizeof(__nv_bfloat16));
    size_t o_ffn_gu_out = reserve((size_t)MB * (2 * kFfn) * sizeof(__nv_bfloat16));
    size_t o_act_fp4 = reserve((size_t)MB * (kFfn / 2));
    size_t o_act_swz = reserve((size_t)MB * (kFfn / 16));
    size_t o_act_pt = reserve((size_t)kMaxMxf4M * (kFfn / 2));
    size_t o_act_s_flat = reserve((size_t)kMaxMxf4M * (kFfn / 16));
    size_t o_part_o = reserve((size_t)kMaxBatchSlots * kQHeads * 85 * kHeadDim * sizeof(float));
    size_t o_part_m = reserve((size_t)kMaxBatchSlots * kQHeads * 85 * sizeof(float));
    size_t o_part_l = reserve((size_t)kMaxBatchSlots * kQHeads * 85 * sizeof(float));
    size_t o_logits = reserve((size_t)kMaxBatchSlots * kVocab * sizeof(float));
    size_t o_lm_bf16 = reserve((size_t)128 * kVocab * sizeof(__nv_bfloat16));
    size_t o_am_val = reserve((size_t)kLmCtas * sizeof(float));
    size_t o_am_idx = reserve((size_t)kLmCtas * sizeof(uint32_t));
    size_t o_topk_val = reserve((size_t)kTopKCtas * kMaxTopK * sizeof(float));
    size_t o_topk_idx = reserve((size_t)kTopKCtas * kMaxTopK * sizeof(uint32_t));
    size_t o_out_toks = reserve(kMaxBatchSlots * sizeof(uint32_t));
    size_t o_c1_args = reserve(sizeof(C1GraphArgs));
    size_t o_taps = reserve((size_t)5 * MB * kDim * sizeof(__nv_bfloat16));
    size_t o_df_taps_h16 = reserve((size_t)16 * 5 * kDim * sizeof(__half));
    size_t o_df_ctx_h = reserve((size_t)256 * kDim * sizeof(__nv_bfloat16));
    size_t o_df_ctx_h_h16 = reserve((size_t)16 * kDim * sizeof(__half));
    size_t o_df_qkv = reserve((size_t)256 * kDfQkvDim * sizeof(__nv_bfloat16));
    size_t o_df_q = reserve((size_t)kMaxGraphT * kQDim * sizeof(__nv_bfloat16));
    size_t o_df_k_blk = reserve((size_t)kMaxGraphT * kDfKvDim * sizeof(__nv_bfloat16));
    size_t o_df_v_blk = reserve((size_t)kMaxGraphT * kDfKvDim * sizeof(__nv_bfloat16));
    size_t o_df_h = reserve((size_t)kMaxGraphT * kDim * sizeof(__nv_bfloat16));
    size_t o_df_conv_delta = reserve((size_t)kMaxGraphT * kDfConvOut * sizeof(float));
    size_t o_df_conv_delta_bf16 = reserve((size_t)128 * kDfConvOut * sizeof(__nv_bfloat16));
    size_t o_df_cand_val = reserve((size_t)kMaxGraphT * kMaxTopK * sizeof(float));
    size_t o_df_cand_idx = reserve((size_t)kMaxGraphT * kMaxTopK * sizeof(uint32_t));
    size_t o_df_cand_part_val = reserve((size_t)kMaxGraphT * kDfTopKSplits * kMaxTopK * sizeof(float));
    size_t o_df_cand_part_idx = reserve((size_t)kMaxGraphT * kDfTopKSplits * kMaxTopK * sizeof(uint32_t));
    size_t o_df_verify_part_val = reserve((size_t)kMaxGraphT * kDfTopKSplits * kMaxTopK * sizeof(float));
    size_t o_df_verify_part_idx = reserve((size_t)kMaxGraphT * kDfTopKSplits * kMaxTopK * sizeof(uint32_t));
    size_t o_df_verify_val = reserve((size_t)kMaxGraphT * kMaxTopK * sizeof(float));
    size_t o_df_verify_idx = reserve((size_t)kMaxGraphT * kMaxTopK * sizeof(uint32_t));
    size_t o_df_h_proj_bf16 = reserve((size_t)kMaxGraphT * kDfSelRank * sizeof(__nv_bfloat16));
    size_t o_df_in_toks = reserve((size_t)kMaxGraphT * sizeof(uint32_t));
    size_t o_df_draft = reserve((size_t)kMaxGraphT * sizeof(uint32_t));
    size_t o_df_q_probs = reserve((size_t)kMaxGraphT * kMaxTopK * sizeof(float));
    size_t o_df_q_idx = reserve((size_t)kMaxGraphT * kMaxTopK * sizeof(uint32_t));
    size_t o_df_q_n = reserve((size_t)kMaxGraphT * sizeof(int32_t));
    size_t o_df_n_emit = reserve(kMaxBatchSlots * sizeof(int32_t));
    size_t o_df_n_acc = reserve(kMaxBatchSlots * sizeof(int32_t));
    size_t o_df_anchors = reserve(kMaxBatchSlots * sizeof(uint32_t));
    size_t o_df_slot_ids = reserve(kMaxBatchSlots * sizeof(int32_t));
    size_t o_df_ctx_end = reserve(kMaxBatchSlots * sizeof(int32_t));
    size_t o_df_write_mask = reserve((size_t)kMaxGraphT * sizeof(int32_t));
    size_t o_swa_stage_kv = reserve((size_t)kSwaStageCap * 2 * kKvHeads * kHeadDim * (kv_bf16 ? 2 : 1));
    size_t o_swa_stage_sc = reserve((size_t)kSwaStageCap * 2 * kKvHeads * sizeof(float));
    size_t o_dec_tok_ids = reserve(MD * sizeof(uint32_t));
    size_t o_dec_batch_slots = reserve(MD * sizeof(int32_t));
    size_t o_dec_batch_pos = reserve(MD * sizeof(int32_t));
    size_t o_dec_b_temps = reserve(MD * sizeof(float));
    size_t o_dec_b_top_ps = reserve(MD * sizeof(float));
    size_t o_dec_b_top_ks = reserve(MD * sizeof(int32_t));
    size_t o_dec_b_min_ps = reserve(MD * sizeof(float));
    size_t o_dec_b_seeds = reserve(MD * sizeof(uint64_t));
    size_t o_dec_h = reserve((size_t)MD * kDim * sizeof(__nv_bfloat16));
    size_t o_dec_x = reserve((size_t)MD * kDim * sizeof(__nv_bfloat16));
    size_t o_dec_x_h16 = reserve((size_t)MD * kDim * sizeof(__half));
    size_t o_dec_q = reserve((size_t)MD * kQDim * sizeof(__nv_bfloat16));
    size_t o_dec_attn_out = reserve((size_t)MD * kQDim * sizeof(__nv_bfloat16));
    size_t o_dec_attn_out_h16 = reserve((size_t)MD * kQDim * sizeof(__half));
    size_t o_dec_ffn_mid = reserve((size_t)MD * kFfn * sizeof(__nv_bfloat16));
    size_t o_dec_ffn_mid_h16 = reserve((size_t)MD * kFfn * sizeof(__half));
    size_t o_dec_branch_out = reserve((size_t)MD * kDim * sizeof(__nv_bfloat16));
    size_t o_dec_qkvg_bf16 = reserve((size_t)MD * kQkvgDim * sizeof(__nv_bfloat16));
    size_t o_dec_ffn_gu_out = reserve((size_t)MD * (2 * kFfn) * sizeof(__nv_bfloat16));
    size_t o_dec_act_fp4 = reserve((size_t)MD * (kFfn / 2));
    size_t o_dec_act_swz = reserve((size_t)MD * (kFfn / 16));
    size_t o_dec_act_pt = reserve((size_t)kMaxMxf4M * (kFfn / 2));
    size_t o_dec_act_s_flat = reserve((size_t)kMaxMxf4M * (kFfn / 16));
    size_t o_dec_part_o = reserve((size_t)MD * kQHeads * 85 * kHeadDim * sizeof(float));
    size_t o_dec_part_m = reserve((size_t)MD * kQHeads * 85 * sizeof(float));
    size_t o_dec_part_l = reserve((size_t)MD * kQHeads * 85 * sizeof(float));
    size_t o_dec_logits = reserve((size_t)MD * kVocab * sizeof(float));
    size_t o_dec_lm_bf16 = reserve((size_t)MD * kVocab * sizeof(__nv_bfloat16));
    size_t o_dec_am_val = reserve((size_t)kLmCtas * sizeof(float));
    size_t o_dec_am_idx = reserve((size_t)kLmCtas * sizeof(uint32_t));
    size_t o_dec_topk_val = reserve((size_t)kTopKCtas * kMaxTopK * sizeof(float));
    size_t o_dec_topk_idx = reserve((size_t)kTopKCtas * kMaxTopK * sizeof(uint32_t));
    size_t o_dec_out_toks = reserve(MD * sizeof(uint32_t));
    size_t o_lt_ws = reserve(32ULL << 20);
    size_t o_dec_lt_ws = reserve(32ULL << 20);
    eng->check_cuda(cudaMalloc(&eng->d_scratch_slab, slab_bytes), "alloc_slab");
    uint8_t* sb = eng->d_scratch_slab;
    auto ptr_at = [&](size_t off) -> uint8_t* { return sb + off; };
    eng->d_tok_ids = reinterpret_cast<uint32_t*>(ptr_at(o_tok_ids));
    eng->d_batch_slots = reinterpret_cast<int32_t*>(ptr_at(o_batch_slots));
    eng->d_batch_pos = reinterpret_cast<int32_t*>(ptr_at(o_batch_pos));
    eng->d_b_temps = reinterpret_cast<float*>(ptr_at(o_b_temps));
    eng->d_b_top_ps = reinterpret_cast<float*>(ptr_at(o_b_top_ps));
    eng->d_b_top_ks = reinterpret_cast<int32_t*>(ptr_at(o_b_top_ks));
    eng->d_b_min_ps = reinterpret_cast<float*>(ptr_at(o_b_min_ps));
    eng->d_b_seeds = reinterpret_cast<uint64_t*>(ptr_at(o_b_seeds));
    eng->d_b_rep_pen = reinterpret_cast<float*>(ptr_at(o_b_rep_pen));
    eng->d_b_freq_pen = reinterpret_cast<float*>(ptr_at(o_b_freq_pen));
    eng->d_b_pres_pen = reinterpret_cast<float*>(ptr_at(o_b_pres_pen));
    eng->d_b_seen_toks = reinterpret_cast<uint32_t*>(ptr_at(o_b_seen_toks));
    eng->d_b_n_seen = reinterpret_cast<int32_t*>(ptr_at(o_b_n_seen));
    eng->d_seen_toks = reinterpret_cast<uint32_t*>(ptr_at(o_seen_toks));
    eng->d_h = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_h));
    eng->d_x = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_x));
    eng->d_x_h16 = reinterpret_cast<__half*>(ptr_at(o_x_h16));
    eng->d_q = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_q));
    eng->d_attn_out = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_attn_out));
    eng->d_attn_out_h16 = reinterpret_cast<__half*>(ptr_at(o_attn_out_h16));
    eng->d_ffn_mid = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_ffn_mid));
    eng->d_ffn_mid_h16 = reinterpret_cast<__half*>(ptr_at(o_ffn_mid_h16));
    eng->d_branch_out = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_branch_out));
    eng->d_qkvg_bf16 = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_qkvg_bf16));
    eng->d_ffn_gu_out = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_ffn_gu_out));
    eng->d_act_fp4 = ptr_at(o_act_fp4);
    eng->d_act_swz = ptr_at(o_act_swz);
    eng->d_act_pt = ptr_at(o_act_pt);
    eng->d_act_s_flat = ptr_at(o_act_s_flat);
    cudaMemsetAsync(eng->d_act_fp4, 0, (size_t)MB * (kFfn / 2), eng->stream);
    cudaMemsetAsync(eng->d_act_swz, 0, (size_t)MB * (kFfn / 16), eng->stream);
    cudaMemsetAsync(eng->d_act_pt, 0, (size_t)kMaxMxf4M * (kFfn / 2), eng->stream);
    cudaMemsetAsync(eng->d_act_s_flat, 0, (size_t)kMaxMxf4M * (kFfn / 16), eng->stream);
    eng->d_part_o = reinterpret_cast<float*>(ptr_at(o_part_o));
    eng->d_part_m = reinterpret_cast<float*>(ptr_at(o_part_m));
    eng->d_part_l = reinterpret_cast<float*>(ptr_at(o_part_l));
    eng->d_logits = reinterpret_cast<float*>(ptr_at(o_logits));
    eng->d_lm_bf16 = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_lm_bf16));
    eng->d_am_val = reinterpret_cast<float*>(ptr_at(o_am_val));
    eng->d_am_idx = reinterpret_cast<uint32_t*>(ptr_at(o_am_idx));
    eng->d_topk_val = reinterpret_cast<float*>(ptr_at(o_topk_val));
    eng->d_topk_idx = reinterpret_cast<uint32_t*>(ptr_at(o_topk_idx));
    eng->d_out_toks = reinterpret_cast<uint32_t*>(ptr_at(o_out_toks));
    eng->d_swa_stage_kv = ptr_at(o_swa_stage_kv);
    eng->d_swa_stage_sc = reinterpret_cast<float*>(ptr_at(o_swa_stage_sc));
    eng->d_c1_args = reinterpret_cast<C1GraphArgs*>(ptr_at(o_c1_args));
    eng->d_taps = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_taps));
    eng->d_df_taps_h16 = reinterpret_cast<__half*>(ptr_at(o_df_taps_h16));
    eng->d_df_ctx_h = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_df_ctx_h));
    eng->d_df_ctx_h_h16 = reinterpret_cast<__half*>(ptr_at(o_df_ctx_h_h16));
    eng->d_df_qkv = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_df_qkv));
    eng->d_df_q = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_df_q));
    eng->d_df_k_blk = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_df_k_blk));
    eng->d_df_v_blk = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_df_v_blk));
    eng->d_df_h = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_df_h));
    eng->d_df_conv_delta = reinterpret_cast<float*>(ptr_at(o_df_conv_delta));
    eng->d_df_conv_delta_bf16 = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_df_conv_delta_bf16));
    eng->d_df_cand_val = reinterpret_cast<float*>(ptr_at(o_df_cand_val));
    eng->d_df_cand_idx = reinterpret_cast<uint32_t*>(ptr_at(o_df_cand_idx));
    eng->d_df_cand_part_val = reinterpret_cast<float*>(ptr_at(o_df_cand_part_val));
    eng->d_df_cand_part_idx = reinterpret_cast<uint32_t*>(ptr_at(o_df_cand_part_idx));
    eng->d_df_verify_part_val = reinterpret_cast<float*>(ptr_at(o_df_verify_part_val));
    eng->d_df_verify_part_idx = reinterpret_cast<uint32_t*>(ptr_at(o_df_verify_part_idx));
    eng->d_df_verify_val = reinterpret_cast<float*>(ptr_at(o_df_verify_val));
    eng->d_df_verify_idx = reinterpret_cast<uint32_t*>(ptr_at(o_df_verify_idx));
    eng->d_df_h_proj_bf16 = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_df_h_proj_bf16));
    eng->d_df_in_toks = reinterpret_cast<uint32_t*>(ptr_at(o_df_in_toks));
    eng->d_df_draft = reinterpret_cast<uint32_t*>(ptr_at(o_df_draft));
    eng->d_df_q_probs = reinterpret_cast<float*>(ptr_at(o_df_q_probs));
    eng->d_df_q_idx = reinterpret_cast<uint32_t*>(ptr_at(o_df_q_idx));
    eng->d_df_q_n = reinterpret_cast<int32_t*>(ptr_at(o_df_q_n));
    eng->d_df_n_emit = reinterpret_cast<int32_t*>(ptr_at(o_df_n_emit));
    eng->d_df_n_acc = reinterpret_cast<int32_t*>(ptr_at(o_df_n_acc));
    eng->d_df_anchors = reinterpret_cast<uint32_t*>(ptr_at(o_df_anchors));
    eng->d_df_slot_ids = reinterpret_cast<int32_t*>(ptr_at(o_df_slot_ids));
    eng->d_df_ctx_end = reinterpret_cast<int32_t*>(ptr_at(o_df_ctx_end));
    eng->d_df_write_mask = reinterpret_cast<int32_t*>(ptr_at(o_df_write_mask));
    eng->d_dec_tok_ids = reinterpret_cast<uint32_t*>(ptr_at(o_dec_tok_ids));
    eng->d_dec_batch_slots = reinterpret_cast<int32_t*>(ptr_at(o_dec_batch_slots));
    eng->d_dec_batch_pos = reinterpret_cast<int32_t*>(ptr_at(o_dec_batch_pos));
    eng->d_dec_b_temps = reinterpret_cast<float*>(ptr_at(o_dec_b_temps));
    eng->d_dec_b_top_ps = reinterpret_cast<float*>(ptr_at(o_dec_b_top_ps));
    eng->d_dec_b_top_ks = reinterpret_cast<int32_t*>(ptr_at(o_dec_b_top_ks));
    eng->d_dec_b_min_ps = reinterpret_cast<float*>(ptr_at(o_dec_b_min_ps));
    eng->d_dec_b_seeds = reinterpret_cast<uint64_t*>(ptr_at(o_dec_b_seeds));
    eng->d_dec_h = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_dec_h));
    eng->d_dec_x = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_dec_x));
    eng->d_dec_x_h16 = reinterpret_cast<__half*>(ptr_at(o_dec_x_h16));
    eng->d_dec_q = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_dec_q));
    eng->d_dec_attn_out = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_dec_attn_out));
    eng->d_dec_attn_out_h16 = reinterpret_cast<__half*>(ptr_at(o_dec_attn_out_h16));
    eng->d_dec_ffn_mid = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_dec_ffn_mid));
    eng->d_dec_ffn_mid_h16 = reinterpret_cast<__half*>(ptr_at(o_dec_ffn_mid_h16));
    eng->d_dec_branch_out = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_dec_branch_out));
    eng->d_dec_qkvg_bf16 = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_dec_qkvg_bf16));
    eng->d_dec_ffn_gu_out = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_dec_ffn_gu_out));
    eng->d_dec_act_fp4 = ptr_at(o_dec_act_fp4);
    eng->d_dec_act_swz = ptr_at(o_dec_act_swz);
    eng->d_dec_act_pt = ptr_at(o_dec_act_pt);
    eng->d_dec_act_s_flat = ptr_at(o_dec_act_s_flat);
    cudaMemsetAsync(eng->d_dec_act_fp4, 0, (size_t)MD * (kFfn / 2), eng->stream);
    cudaMemsetAsync(eng->d_dec_act_swz, 0, (size_t)MD * (kFfn / 16), eng->stream);
    cudaMemsetAsync(eng->d_dec_act_pt, 0, (size_t)kMaxMxf4M * (kFfn / 2), eng->stream);
    cudaMemsetAsync(eng->d_dec_act_s_flat, 0, (size_t)kMaxMxf4M * (kFfn / 16), eng->stream);
    eng->d_dec_part_o = reinterpret_cast<float*>(ptr_at(o_dec_part_o));
    eng->d_dec_part_m = reinterpret_cast<float*>(ptr_at(o_dec_part_m));
    eng->d_dec_part_l = reinterpret_cast<float*>(ptr_at(o_dec_part_l));
    eng->d_dec_logits = reinterpret_cast<float*>(ptr_at(o_dec_logits));
    eng->d_dec_lm_bf16 = reinterpret_cast<__nv_bfloat16*>(ptr_at(o_dec_lm_bf16));
    eng->d_dec_am_val = reinterpret_cast<float*>(ptr_at(o_dec_am_val));
    eng->d_dec_am_idx = reinterpret_cast<uint32_t*>(ptr_at(o_dec_am_idx));
    eng->d_dec_topk_val = reinterpret_cast<float*>(ptr_at(o_dec_topk_val));
    eng->d_dec_topk_idx = reinterpret_cast<uint32_t*>(ptr_at(o_dec_topk_idx));
    eng->d_dec_out_toks = reinterpret_cast<uint32_t*>(ptr_at(o_dec_out_toks));
    eng->d_lt_ws = ptr_at(o_lt_ws);
    eng->d_dec_lt_ws = ptr_at(o_dec_lt_ws);
    cudaMallocHost(&eng->h_out_toks_pin, kMaxBatchSlots * sizeof(uint32_t));
    cudaMallocHost(&eng->h_c1_args, sizeof(C1GraphArgs));
    cudaMallocHost(&eng->h_df_in_toks_pin, (size_t)kMaxGraphT * sizeof(uint32_t));
    cudaMallocHost(&eng->h_df_n_emit_pin, kMaxBatchSlots * sizeof(int32_t));
    cudaMallocHost(&eng->h_df_n_acc_pin, kMaxBatchSlots * sizeof(int32_t));
    cudaMallocHost(&eng->h_df_anchors_pin, kMaxBatchSlots * sizeof(uint32_t));
    cudaMallocHost(&eng->h_df_slot_ids_pin, kMaxBatchSlots * sizeof(int32_t));
    cudaMallocHost(&eng->h_df_ctx_end_pin, kMaxBatchSlots * sizeof(int32_t));
    cudaMallocHost(&eng->h_b_slots_pin, kMaxBatchSlots * sizeof(int32_t));
    cudaMallocHost(&eng->h_b_pos_pin, kMaxBatchSlots * sizeof(int32_t));
    cudaMallocHost(&eng->h_b_temps_pin, kMaxBatchSlots * sizeof(float));
    cudaMallocHost(&eng->h_b_top_ps_pin, kMaxBatchSlots * sizeof(float));
    cudaMallocHost(&eng->h_b_top_ks_pin, kMaxBatchSlots * sizeof(int32_t));
    cudaMallocHost(&eng->h_b_min_ps_pin, kMaxBatchSlots * sizeof(float));
    cudaMallocHost(&eng->h_b_seeds_pin, kMaxBatchSlots * sizeof(uint64_t));
    cudaMallocHost(&eng->h_b_rep_pen_pin, kMaxBatchSlots * sizeof(float));
    cudaMallocHost(&eng->h_b_freq_pen_pin, kMaxBatchSlots * sizeof(float));
    cudaMallocHost(&eng->h_b_pres_pen_pin, kMaxBatchSlots * sizeof(float));
    cudaMallocHost(&eng->h_b_seen_toks_pin, (size_t)kMaxBatchSlots * kMaxBatchSeen * sizeof(uint32_t));
    cudaMallocHost(&eng->h_b_n_seen_pin, kMaxBatchSlots * sizeof(int32_t));
    cudaMallocHost(&eng->h_dec_out_toks_pin, MD * sizeof(uint32_t));
    double slab_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_slab0).count();

    auto t_lt0 = std::chrono::steady_clock::now();
    lt_init_thr.join();
    double lt_wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lt0).count();
    auto t_ltp0 = std::chrono::steady_clock::now();
    if (g_use_w4a4_pf) {
        for (const auto& s4 : lt_shapes) eng->get_lt_plan(s4[0], s4[1], s4[2], s4[3]);
        eng->save_lt_cache();
    }
    double lt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ltp0).count();
    eng->lt_boot_phase = false;

    for (int bi = 0; bi < 2; ++bi) {
        cudaEventCreateWithFlags(&eng->ev_bounce_staged[bi], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&eng->ev_bounce_done[bi], cudaEventDisableTiming);
        cudaEventRecord(eng->ev_bounce_done[bi], eng->snap_stream);
    }
    cudaEventCreateWithFlags(&eng->ev_main_ready, cudaEventDisableTiming);
    for (int gi = 0; gi < Mg5090Engine::kGreenRungs; ++gi) {
        cudaEventCreateWithFlags(&eng->ev_gctx_pf[gi], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&eng->ev_gctx_dec[gi], cudaEventDisableTiming);
    }
    size_t max_snaps = std::max<size_t>(4, std::min<size_t>(256, (eff_ram / 4) / std::max<size_t>(eng->swa_slot_stride_bytes, 1)));
    eng->snaps.resize(max_snaps);

    double graph_ms = 0.0;
    if (g_use_graph) {
        auto tg0 = std::chrono::steady_clock::now();
        eng->ensure_c1_greedy_graph();
        eng->ensure_c1_sample_graph(64);
        graph_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
    }

    if (free_thr.joinable()) free_thr.join();
    double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    if (boot_total_ms_out) *boot_total_ms_out = total_ms;
    if (boot_h2d_ms_out) *boot_h2d_ms_out = h2d_ms;

    fprintf(stderr,
            "MG5090_BOOT_PROFILE mode=%s data_gib=%.2f cpus=%d ram_gib=%.1f thr=%d slots=%d chunk_mb=%zu hdr_ms=%.1f ctx_ms=%.1f alloc_ms=%.1f pin_ms=%.1f h2d_ms=%.1f bw_gbs=%.2f bind_ms=%.1f slab_ms=%.1f swz_ms=%.1f vmm=%d vmm_ms=%.1f gctx=%d gc_ms=%.1f lt_wait_ms=%.1f lt_ms=%.1f lt_hit=%d lt_miss=%d graph_ms=%.1f persist_l2_mib=%.1f max_snaps=%zu total_ms=%.1f h2=%d rpw=%d ffn_rpw=%d pdl=%d graph=%d w4a4_pf=%d mxf4=%d\n",
            boot_mode, (double)data_len / (1024.0 * 1024.0 * 1024.0), eff_cpus, (double)eff_ram / (1024.0 * 1024.0 * 1024.0),
            reader_threads, n_slots, CHUNK >> 20, hdr_ms, ctx_ms, alloc_ms, pin_ms, h2d_ms,
            (double)data_len / (h2d_ms * 1e6), bind_ms, slab_ms, swz_ms, eng->used_vmm ? 1 : 0, vmm_ms,
            eng->green_ctx_ok, gc_ms, lt_wait_ms, lt_ms, eng->lt_cache_hits, eng->lt_cache_misses, graph_ms, (double)max_persist / (1024.0 * 1024.0), max_snaps, total_ms,
            g_use_h2, g_use_rpw, g_use_ffn_rpw, g_use_pdl, g_use_graph, g_use_w4a4_pf, g_mxf4_m16);
    return eng;
}

void mg5090_engine_destroy(void* ptr) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    if (!eng) return;
    cudaDeviceSynchronize();
    if (eng->c1_greedy_graph) cudaGraphExecDestroy(eng->c1_greedy_graph);
    eng->save_lt_cache();
    for (int i = 0; i < 4; ++i) if (eng->c1_sample_graphs[i]) cudaGraphExecDestroy(eng->c1_sample_graphs[i]);
    for (int i = 0; i < 32; ++i) if (eng->df_graphs[i].exec) cudaGraphExecDestroy(eng->df_graphs[i].exec);
    for (int i = 0; i < 32; ++i) if (eng->bdf_graphs[i].exec) cudaGraphExecDestroy(eng->bdf_graphs[i].exec);
    if (eng->ev_main_ready) cudaEventDestroy(eng->ev_main_ready);
    for (int gi = 0; gi < Mg5090Engine::kGreenRungs; ++gi) {
        if (eng->ev_gctx_pf[gi]) cudaEventDestroy(eng->ev_gctx_pf[gi]);
        if (eng->ev_gctx_dec[gi]) cudaEventDestroy(eng->ev_gctx_dec[gi]);
    }
    if (eng->h_b_rep_pen_pin) cudaFreeHost(eng->h_b_rep_pen_pin);
    if (eng->h_b_freq_pen_pin) cudaFreeHost(eng->h_b_freq_pen_pin);
    if (eng->h_b_pres_pen_pin) cudaFreeHost(eng->h_b_pres_pen_pin);
    if (eng->h_b_seen_toks_pin) cudaFreeHost(eng->h_b_seen_toks_pin);
    if (eng->h_b_n_seen_pin) cudaFreeHost(eng->h_b_n_seen_pin);
    for (int i = 0; i < 2; ++i) {
        if (eng->ev_bounce_staged[i]) cudaEventDestroy(eng->ev_bounce_staged[i]);
        if (eng->ev_bounce_done[i]) cudaEventDestroy(eng->ev_bounce_done[i]);
        cudaFree(eng->d_snap_bounce[i]);
        cudaFree(eng->d_snap_sc_bounce[i]);
    }
    for (auto& sn : eng->snaps) {
        if (sn.swa_pin) cudaFreeHost(sn.swa_pin);
        if (sn.sc_pin) cudaFreeHost(sn.sc_pin);
    }
    cudaFree(eng->d_vis_patches); cudaFree(eng->d_vis_h); cudaFree(eng->d_vis_tmp);
    cudaFree(eng->d_vis_qkv); cudaFree(eng->d_vis_mlp); cudaFree(eng->d_vis_merge);
    cudaFree(eng->d_vis_ad1); cudaFree(eng->d_vis_ad2); cudaFree(eng->d_vis_out);
    cudaFree(eng->d_vis_q); cudaFree(eng->d_vis_k); cudaFree(eng->d_vis_v);
    cudaFree(eng->d_vis_act_fp8); cudaFree(eng->d_vis_act_swz);
    cudaFree(eng->d_vis_act_fp4); cudaFree(eng->d_vis_act_fp4_swz);
    cudaFree(eng->d_vis_win_idx); cudaFree(eng->d_vis_rev_idx); cudaFree(eng->d_vis_shuf_idx);
    cudaFree(eng->d_vis_cu_seq); cudaFree(eng->d_vis_cu_win); cudaFree(eng->d_vis_pos_hw);
    cudaFree(eng->d_vis_interp_idx); cudaFree(eng->d_vis_interp_w);
    cudaFree(eng->d_mm_splice); cudaFree(eng->d_mm_pos_map);
    if (eng->g_descs_ready) {
        for (int l = 0; l < kLayers; ++l) for (int j = 0; j < 4; ++j) if (eng->g_desc_t[l][j]) cublasLtMatmulDescDestroy(eng->g_desc_t[l][j]);
        for (int l = 0; l < kDfLayers; ++l) for (int j = 0; j < 4; ++j) if (eng->g_desc_df[l][j]) cublasLtMatmulDescDestroy(eng->g_desc_df[l][j]);
        if (eng->g_desc_lm) cublasLtMatmulDescDestroy(eng->g_desc_lm);
    }
    for (auto& p : eng->lt_plans) {
        if (p.lW) cublasLtMatrixLayoutDestroy(p.lW);
        if (p.lX) cublasLtMatrixLayoutDestroy(p.lX);
        if (p.lY) cublasLtMatrixLayoutDestroy(p.lY);
        if (p.desc) cublasLtMatmulDescDestroy(p.desc);
        if (p.desc_dec) cublasLtMatmulDescDestroy(p.desc_dec);
    }
    if (eng->used_vmm) {
        cuMemUnmap(eng->vmm_va, eng->vmm_mapped_bytes);
        for (auto h : eng->vmm_handles) cuMemRelease(h);
        cuMemAddressFree(eng->vmm_va, eng->vmm_reserved_bytes);
    } else if (eng->d_global_kv) cudaFree(eng->d_global_kv);
    if (eng->cublaslt) cublasLtDestroy(eng->cublaslt);
    cudaFree(eng->d_weights);
    cudaFree(eng->d_swa_arena);
    cudaFree(eng->d_target_swa_scales);
    cudaFree(eng->d_df_swa_scales);
    cudaFree(eng->d_global_kv_scales);
    cudaFree(eng->d_page_table);
    cudaFreeHost(eng->h_pt_pin);
    cudaFree(eng->d_scratch_slab);
    cudaFree(eng->d_extra_swz);
    cudaFreeHost(eng->h_out_toks_pin); cudaFreeHost(eng->h_c1_args);
    cudaFreeHost(eng->h_df_in_toks_pin); cudaFreeHost(eng->h_df_n_emit_pin); cudaFreeHost(eng->h_df_n_acc_pin);
    cudaFreeHost(eng->h_df_anchors_pin); cudaFreeHost(eng->h_df_slot_ids_pin); cudaFreeHost(eng->h_df_ctx_end_pin);
    cudaFreeHost(eng->h_b_slots_pin); cudaFreeHost(eng->h_b_pos_pin);
    cudaFreeHost(eng->h_b_temps_pin); cudaFreeHost(eng->h_b_top_ps_pin); cudaFreeHost(eng->h_b_top_ks_pin); cudaFreeHost(eng->h_b_min_ps_pin); cudaFreeHost(eng->h_b_seeds_pin);
    cudaFreeHost(eng->h_dec_out_toks_pin);
    for (int p = 0; p < Mg5090Engine::kGreenRungs; ++p) {
        if (eng->gctx_pf_stream[p]) cudaStreamDestroy(eng->gctx_pf_stream[p]);
        if (eng->gctx_dec_stream[p]) cudaStreamDestroy(eng->gctx_dec_stream[p]);
        if (eng->gctx_pf[p]) cuGreenCtxDestroy(eng->gctx_pf[p]);
        if (eng->gctx_dec[p]) cuGreenCtxDestroy(eng->gctx_dec[p]);
    }
    cudaStreamDestroy(eng->stream);
    cudaStreamDestroy(eng->snap_stream);
    delete eng;
}

int mg5090_engine_pin_numa(void* ptr) {
    (void)ptr;
    int numa = get_gpu_numa_node();
    if (numa >= 0) pin_current_thread_to_numa(numa);
    return numa;
}

int mg5090_engine_green_ctx_ready(void* ptr) {
    return static_cast<Mg5090Engine*>(ptr)->green_ctx_ok;
}

void mg5090_engine_set_green_profile(void* ptr, int profile) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    int old = eng->active_green_profile;
    if (old == profile) return;
    if (old >= 1 && old <= Mg5090Engine::kGreenRungs && eng->green_ctx_ok) {
        cudaEventRecord(eng->ev_gctx_pf[old - 1], eng->gctx_pf_stream[old - 1]);
        cudaEventRecord(eng->ev_gctx_dec[old - 1], eng->gctx_dec_stream[old - 1]);
        cudaStreamWaitEvent(eng->stream, eng->ev_gctx_pf[old - 1], 0);
        cudaStreamWaitEvent(eng->stream, eng->ev_gctx_dec[old - 1], 0);
    }
    if (profile >= 1 && profile <= Mg5090Engine::kGreenRungs && eng->green_ctx_ok) {
        cudaEventRecord(eng->ev_main_ready, eng->stream);
        cudaStreamWaitEvent(eng->gctx_pf_stream[profile - 1], eng->ev_main_ready, 0);
        cudaStreamWaitEvent(eng->gctx_dec_stream[profile - 1], eng->ev_main_ready, 0);
    }
    eng->active_green_profile = profile;
    eng->active_l2_slot = -1;
    eng->active_l2_profile = -1;
}

void mg5090_engine_set_prefill_mode(void* ptr, int tile_mode) {
    (void)ptr;
    g_prefill_tile_mode = std::max(0, std::min(5, tile_mode));
}

int mg5090_engine_max_prefill_tok(void* ptr) {
    (void)ptr;
    return kMaxPrefillTok;
}

size_t mg5090_engine_free_vram_bytes(void* ptr) {
    (void)ptr;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

void mg5090_engine_stats(
    void* ptr, uint64_t* df_g_hits, uint64_t* df_g_misses, uint64_t* bdf_fallbacks_out) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    if (!eng) return;
    if (df_g_hits) *df_g_hits = eng->df_graph_hits;
    if (df_g_misses) *df_g_misses = eng->df_graph_misses;
    if (bdf_fallbacks_out) *bdf_fallbacks_out = eng->bdf_fallbacks;
}

int mg5090_engine_free_kv_pages(void* ptr) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    if (!eng) return 0;
    std::lock_guard<std::mutex> lk(eng->cow_mu);
    return std::max(0, eng->max_phys_pages - eng->next_new_phys) + (int)eng->free_phys_pages.size();
}

int mg5090_engine_sync_df_ctx(
    void* ptr, const int* slots, const uint32_t* toks, const int* positions, int n_tok) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    if (!eng || !eng->enable_dflash2 || !eng->df_loaded || !g_df_ctx_fp4 || !eng->df_fc.s_swz || n_tok <= 0) return 0;
    cudaStream_t s = eng->stream;
    int done = 0;
    while (done < n_tok) {
        int b = std::min(kMaxGraphT, n_tok - done);
        for (int i = 0; i < b; ++i) {
            eng->h_df_in_toks_pin[i] = toks[done + i];
            eng->h_b_slots_pin[i] = slots[done + i];
            eng->h_b_pos_pin[i] = positions[done + i];
        }
        cudaMemcpyAsync(eng->d_tok_ids, eng->h_df_in_toks_pin, (size_t)b * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(eng->d_batch_slots, eng->h_b_slots_pin, (size_t)b * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(eng->d_batch_pos, eng->h_b_pos_pin, (size_t)b * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        eng->run_target_batch(s, 0, eng->d_tok_ids, eng->d_batch_slots, eng->d_batch_pos, b, 0, 0,
                              0.0f, 1.0f, 1, 0.0f, 1.0f, 0.0f, 0.0f, nullptr, 0, 42ULL, 1, false, false, 0, 0);
        bool df_ctx_ok = eng->project_and_cache_df_context_batch(s, b, eng->d_batch_slots, eng->d_batch_pos, nullptr);
        cudaError_t le = cudaGetLastError();
        cudaError_t se = cudaStreamSynchronize(s);
        if (le != cudaSuccess || se != cudaSuccess) {
            fprintf(stderr, "MG5090_SYNC_DF_ERR b=%d launch=%s sync=%s\n", b, cudaGetErrorString(le), cudaGetErrorString(se));
            return -2;
        }
        if (!df_ctx_ok) {
            fprintf(stderr, "MG5090_SYNC_DF_ERR project_and_cache_df_context_batch failed b=%d\n", b);
            return -3;
        }
        for (int i = 0; i < b; ++i) {
            int sl = slots[done + i];
            int po = positions[done + i];
            if (sl >= 0 && sl < kMaxBatchSlots) eng->df_ctx_len[sl] = po + 1;
        }
        done += b;
    }
    return 0;
}

void mg5090_engine_set_l2_mode(void* ptr, int active_slots, int slot_idx, int pin_mode) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    const int prof = eng->active_green_profile;
    const bool has_gctx = (prof >= 1 && prof <= Mg5090Engine::kGreenRungs && eng->green_ctx_ok);
    const int p = prof - 1;
    auto apply_window = [&](const cudaStreamAttrValue& attr) {
        cudaStreamSetAttribute(eng->stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        if (has_gctx) {
            cudaStreamSetAttribute(eng->gctx_dec_stream[p], cudaStreamAttributeAccessPolicyWindow, &attr);
            cudaStreamAttrValue clr{};
            clr.accessPolicyWindow.num_bytes = 0;
            cudaStreamSetAttribute(eng->gctx_pf_stream[p], cudaStreamAttributeAccessPolicyWindow, &clr);
        }
    };
    if (pin_mode == 1 && active_slots == 1 && (eng->active_l2_slot != slot_idx || eng->active_l2_profile != prof)) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = eng->d_swa_arena + (size_t)slot_idx * eng->swa_slot_stride_bytes;
        attr.accessPolicyWindow.num_bytes = std::min<size_t>(eng->swa_slot_stride_bytes, 60ULL << 20);
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        apply_window(attr);
        eng->active_l2_slot = slot_idx;
        eng->active_l2_profile = prof;
    } else if (pin_mode == 2 && active_slots >= 2 && eng->d_global_kv && eng->vmm_mapped_bytes > 0) {
        int tag = 10000 + slot_idx;
        if (eng->active_l2_slot != tag || eng->active_l2_profile != prof) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = eng->d_global_kv;
            attr.accessPolicyWindow.num_bytes = std::min<size_t>(eng->vmm_mapped_bytes, 60ULL << 20);
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            apply_window(attr);
            eng->active_l2_slot = tag;
            eng->active_l2_profile = prof;
        }
    } else if (pin_mode == 0 && (eng->active_l2_slot != -1 || eng->active_l2_profile != prof)) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        apply_window(attr);
        eng->active_l2_slot = -1;
        eng->active_l2_profile = prof;
    }
}

size_t mg5090_engine_swa_slot_bytes(void* ptr) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    return eng ? eng->swa_slot_stride_bytes : 0;
}

int mg5090_engine_vis_loaded(void* ptr) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    return eng ? eng->vis_loaded : 0;
}

int mg5090_engine_encode_vision(
    void* ptr, int use_pf_stream, const float* patches_f32, int n_patches,
    const int32_t* win_idx, const int32_t* rev_idx, const int32_t* shuf_idx,
    const int32_t* cu_seq, int n_seq, const int32_t* cu_win, int n_win,
    const int32_t* pos_hw, const int32_t* interp_idx, const float* interp_w,
    uint16_t* out_bf16_host, int* out_merged_tokens) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    if (!eng || !eng->vis_loaded) return -1;
    cudaStream_t s = (use_pf_stream && eng->active_green_profile >= 1 && eng->active_green_profile <= Mg5090Engine::kGreenRungs && eng->green_ctx_ok)
        ? eng->gctx_pf_stream[eng->active_green_profile - 1]
        : eng->stream;
    return eng->run_vision_encoder(
        s, patches_f32, n_patches, win_idx, rev_idx, shuf_idx,
        cu_seq, n_seq, cu_win, n_win, pos_hw, interp_idx, interp_w,
        out_bf16_host, out_merged_tokens);
}

void mg5090_engine_reset_slot(void* ptr, int slot) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    std::lock_guard<std::mutex> lk(eng->cow_mu);
    if (slot >= 0 && slot < kMaxBatchSlots) eng->df_ctx_len[slot] = 0;
    eng->release_slot_pages(slot);
    cudaMemsetAsync(eng->d_swa_arena + (size_t)slot * eng->swa_slot_stride_bytes, 0, eng->swa_slot_stride_bytes, eng->stream);
}

int mg5090_engine_prefill_chunk(
    void* ptr, int slot, const uint32_t* tokens, int n_tok, int pos0,
    int use_pf_stream, int sample_last, float temp, float top_p, int top_k, float min_p,
    float rep_pen, float freq_pen, float pres_pen, const uint32_t* seen_toks, int n_seen,
    uint64_t seed, uint32_t* out_tok) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    if (n_tok <= 0) return 0;
    cudaStream_t s = (use_pf_stream && eng->active_green_profile >= 1 && eng->active_green_profile <= Mg5090Engine::kGreenRungs && eng->green_ctx_ok)
        ? eng->gctx_pf_stream[eng->active_green_profile - 1]
        : eng->stream;
    if (!eng->cow_prepare_write(s, slot, pos0, n_tok)) return -1;
    int done = 0;
    while (done < n_tok) {
        int step = std::min(kMaxPrefillTok, n_tok - done);
        int is_last = (done + step == n_tok) ? (sample_last ? 1 : 0) : 0;
        int want_df = (eng->enable_dflash2 && eng->df_loaded && (n_tok <= kSwaWin || done + step > n_tok - kSwaWin)) ? 1 : 0;
        cudaMemcpyAsync(eng->d_tok_ids, tokens + done, step * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        eng->run_target_batch(s, slot, eng->d_tok_ids, nullptr, nullptr, step, pos0 + done, is_last,
                              temp, top_p, top_k, min_p, rep_pen, freq_pen, pres_pen, seen_toks, n_seen, seed, want_df);
        if (want_df) eng->project_and_cache_df_context(s, slot, pos0 + done, step);
        done += step;
    }
    if (sample_last) cudaMemcpyAsync(eng->h_out_toks_pin, eng->d_out_toks, sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
    cudaError_t le = cudaGetLastError();
    cudaError_t se = cudaStreamSynchronize(s);
    if (le != cudaSuccess || se != cudaSuccess) {
        fprintf(stderr, "MG5090_PF_ERR launch=%s sync=%s\n", cudaGetErrorString(le), cudaGetErrorString(se));
        return -2;
    }
    if (sample_last && out_tok) *out_tok = eng->h_out_toks_pin[0];
    return 0;
}

int mg5090_engine_prefill_chunk_mm(
    void* ptr, int slot, const uint32_t* tokens, int n_tok, int pos0,
    const uint16_t* vis_embeds_bf16, int n_vis_tokens, const int32_t* mm_pos_map,
    int use_pf_stream, int sample_last, float temp, float top_p, int top_k, float min_p,
    float rep_pen, float freq_pen, float pres_pen, const uint32_t* seen_toks, int n_seen,
    uint64_t seed, uint32_t* out_tok) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    if (!eng || n_tok <= 0) return 0;
    cudaStream_t s = (use_pf_stream && eng->active_green_profile >= 1 && eng->active_green_profile <= Mg5090Engine::kGreenRungs && eng->green_ctx_ok)
        ? eng->gctx_pf_stream[eng->active_green_profile - 1]
        : eng->stream;
    eng->mm_splice_active = false;
    if (vis_embeds_bf16 && n_vis_tokens > 0 && mm_pos_map) {
        size_t need_splice = (size_t)n_vis_tokens * kDim * sizeof(uint16_t);
        size_t need_map = (size_t)n_tok * sizeof(int32_t);
        if (need_splice > eng->d_mm_splice_cap) {
            if (eng->d_mm_splice) { cudaFree(eng->d_mm_splice); eng->d_mm_splice = nullptr; eng->d_mm_splice_cap = 0; }
            if (cudaMalloc(&eng->d_mm_splice, need_splice) != cudaSuccess) return -3;
            eng->d_mm_splice_cap = need_splice;
        }
        if (need_map > eng->d_mm_pos_map_cap) {
            if (eng->d_mm_pos_map) { cudaFree(eng->d_mm_pos_map); eng->d_mm_pos_map = nullptr; eng->d_mm_pos_map_cap = 0; }
            if (cudaMalloc(&eng->d_mm_pos_map, need_map) != cudaSuccess) return -3;
            eng->d_mm_pos_map_cap = need_map;
        }
        cudaMemcpyAsync(eng->d_mm_splice, vis_embeds_bf16, need_splice, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(eng->d_mm_pos_map, mm_pos_map, need_map, cudaMemcpyHostToDevice, s);
        eng->mm_splice_active = true;
    }
    int rc = mg5090_engine_prefill_chunk(
        ptr, slot, tokens, n_tok, pos0, use_pf_stream, sample_last,
        temp, top_p, top_k, min_p, rep_pen, freq_pen, pres_pen, seen_toks, n_seen, seed, out_tok);
    eng->mm_splice_active = false;
    return rc;
}

int mg5090_engine_decode_step(
    void* ptr, int slot, uint32_t in_tok, int pos, int use_dec_stream,
    float temp, float top_p, int top_k, float min_p,
    float rep_pen, float freq_pen, float pres_pen, const uint32_t* seen_toks, int n_seen,
    uint64_t seed, uint32_t* out_tok) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    bool use_dec = (use_dec_stream && eng->active_green_profile >= 1 && eng->active_green_profile <= Mg5090Engine::kGreenRungs && eng->green_ctx_ok);
    cudaStream_t s = use_dec ? eng->gctx_dec_stream[eng->active_green_profile - 1] : eng->stream;
    if (!eng->cow_prepare_write(s, slot, pos, 1)) return -1;
    bool has_pen = (fabsf(rep_pen - 1.0f) > 1e-5f || fabsf(freq_pen) > 1e-5f || fabsf(pres_pen) > 1e-5f) && seen_toks && n_seen > 0;
    uint32_t* d_out = use_dec ? eng->d_dec_out_toks : eng->d_out_toks;
    uint32_t* h_out = use_dec ? eng->h_dec_out_toks_pin : eng->h_out_toks_pin;

    if (!use_dec && !has_pen && g_use_graph && temp <= 1e-5f && eng->c1_greedy_graph) {
        eng->h_c1_args->in_tok = in_tok;
        eng->h_c1_args->pos = pos;
        eng->h_c1_args->slot = slot;
        eng->h_c1_args->temp = temp;
        eng->h_c1_args->top_p = top_p;
        eng->h_c1_args->top_k = top_k;
        eng->h_c1_args->min_p = min_p;
        eng->h_c1_args->seed = seed;
        cudaMemcpyAsync(eng->d_c1_args, eng->h_c1_args, sizeof(C1GraphArgs), cudaMemcpyHostToDevice, s);
        cudaGraphLaunch(eng->c1_greedy_graph, s);
    } else if (!use_dec && !has_pen && g_use_graph && top_k > 0 && top_k <= kMaxTopK) {
        cudaGraphExec_t exec = eng->ensure_c1_sample_graph(top_k);
        if (exec) {
            eng->h_c1_args->in_tok = in_tok;
            eng->h_c1_args->pos = pos;
            eng->h_c1_args->slot = slot;
            eng->h_c1_args->temp = temp;
            eng->h_c1_args->top_p = top_p;
            eng->h_c1_args->top_k = top_k;
            eng->h_c1_args->min_p = min_p;
            eng->h_c1_args->seed = seed;
            cudaMemcpyAsync(eng->d_c1_args, eng->h_c1_args, sizeof(C1GraphArgs), cudaMemcpyHostToDevice, s);
            cudaGraphLaunch(exec, s);
        } else {
            uint32_t* d_ids = eng->d_tok_ids;
            eng->h_c1_args->in_tok = in_tok;
            cudaMemcpyAsync(d_ids, &eng->h_c1_args->in_tok, sizeof(uint32_t), cudaMemcpyHostToDevice, s);
            eng->run_target_batch(s, slot, d_ids, nullptr, nullptr, 1, pos, 1,
                                  temp, top_p, top_k, min_p, rep_pen, freq_pen, pres_pen, seen_toks, n_seen, seed, 0, false);
        }
    } else {
        uint32_t* d_ids = use_dec ? eng->d_dec_tok_ids : eng->d_tok_ids;
        eng->h_c1_args->in_tok = in_tok;
        cudaMemcpyAsync(d_ids, &eng->h_c1_args->in_tok, sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        eng->run_target_batch(s, slot, d_ids, nullptr, nullptr, 1, pos, 1,
                              temp, top_p, top_k, min_p, rep_pen, freq_pen, pres_pen, seen_toks, n_seen, seed, 0, use_dec);
    }
    cudaMemcpyAsync(h_out, d_out, sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
    cudaError_t le = cudaGetLastError();
    cudaError_t se = cudaStreamSynchronize(s);
    if (le != cudaSuccess || se != cudaSuccess) {
        fprintf(stderr, "MG5090_DEC_ERR pos=%d launch=%s sync=%s\n", pos, cudaGetErrorString(le), cudaGetErrorString(se));
        return -2;
    }
    if (out_tok) *out_tok = h_out[0];
    return 0;
}

int mg5090_engine_decode_dflash2_batch_round(
    void* ptr, const int* slots, const uint32_t* anchors, const int* positions,
    int n_slots, int draft_k_in,
    const float* temps, const float* top_ps, const int* top_ks, const float* min_ps, const uint64_t* seeds,
    const float* rep_pens, const float* freq_pens, const float* pres_pens,
    const uint32_t* seen_toks_flat, const int* n_seen_arr, int seen_stride,
    uint32_t* out_toks, int* n_emitted_out, int* n_accepted_out);

int mg5090_engine_decode_dflash2_round(
    void* ptr, int slot, uint32_t anchor_tok, int pos0, int max_draft,
    float temp, float top_p, int top_k, float min_p,
    float rep_pen, float freq_pen, float pres_pen, const uint32_t* seen_toks, int n_seen,
    uint64_t seed, uint32_t* out_toks, int* n_emitted_out, int* n_accepted_out) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    bool has_pen = (fabsf(rep_pen - 1.0f) > 1e-5f || fabsf(freq_pen) > 1e-5f || fabsf(pres_pen) > 1e-5f) && seen_toks && n_seen > 0;
    int draft_k_req = std::min(std::max(1, max_draft), std::min(g_df_draft_k, 15));
    if (has_pen && eng->enable_dflash2 && eng->df_loaded && g_df_fp4 && g_df_ctx_fp4 && eng->df_fc.s_swz &&
        slot >= 0 && slot < kMaxBatchSlots && eng->df_ctx_len[slot] == pos0 && pos0 >= 1 && (draft_k_req + 1) <= kMaxGraphT) {
        int n_use = std::min(n_seen, kMaxBatchSeen);
        const uint32_t* seen_tail = seen_toks + (n_seen - n_use);
        return mg5090_engine_decode_dflash2_batch_round(
            ptr, &slot, &anchor_tok, &pos0, 1, draft_k_req,
            &temp, &top_p, &top_k, &min_p, &seed,
            &rep_pen, &freq_pen, &pres_pen,
            seen_tail, &n_use, n_use,
            out_toks, n_emitted_out, n_accepted_out);
    }
    if (!eng->enable_dflash2 || !eng->df_loaded || has_pen || slot < 0 || slot >= kMaxBatchSlots || eng->df_ctx_len[slot] != pos0 || pos0 < 1) {
        uint32_t tok = 0;
        int rc = mg5090_engine_decode_step(ptr, slot, anchor_tok, pos0, 0, temp, top_p, top_k, min_p,
                                           rep_pen, freq_pen, pres_pen, seen_toks, n_seen, seed, &tok);
        if (rc != 0) return rc;
        if (eng->enable_dflash2 && eng->df_loaded && slot >= 0 && slot < kMaxBatchSlots && eng->df_ctx_len[slot] == pos0) {
            mg5090_engine_sync_df_ctx(ptr, &slot, &anchor_tok, &pos0, 1);
        }
        out_toks[0] = tok;
        *n_emitted_out = 1;
        *n_accepted_out = 0;
        return 0;
    }
    int draft_k = std::min(std::max(1, max_draft), std::min(g_df_draft_k, 15));
    cudaStream_t s = eng->stream;
    if (!eng->cow_prepare_write(s, slot, pos0, draft_k + 1)) return -1;
    auto t0 = std::chrono::steady_clock::now();
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
    if (g_df_log) {
        cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
        cudaEventRecord(ev0, s);
    }
    int use_sel = (g_df_sel && eng->df_sel_h_proj && eng->df_sel_pred && eng->df_sel_succ) ? 1 : 0;
    int cand_stride = (g_df_leviathan && temp > 1e-5f) ? std::max(std::min(top_k > 0 ? top_k : kMaxTopK, kMaxTopK), kDfSelTopK) : kDfSelTopK;
    int v_stride = (temp > 1e-5f) ? ((top_k > 0 && top_k <= kMaxTopK) ? top_k : kMaxTopK) : 1;
    bool launched_graph = false;
    bool df_ctx_in_graph = false;
    if (g_df_graph && !g_df_prof) {
        cudaGraphExec_t exec = eng->ensure_df_round_graph(draft_k, cand_stride, v_stride, use_sel, g_df_leviathan, &df_ctx_in_graph);
        if (exec) {
            eng->h_c1_args->in_tok = anchor_tok;
            eng->h_c1_args->pos = pos0;
            eng->h_c1_args->slot = slot;
            eng->h_c1_args->temp = temp;
            eng->h_c1_args->top_p = top_p;
            eng->h_c1_args->top_k = top_k;
            eng->h_c1_args->min_p = min_p;
            eng->h_c1_args->seed = seed;
            eng->h_df_in_toks_pin[0] = anchor_tok;
            for (int i = 1; i <= draft_k; ++i) eng->h_df_in_toks_pin[i] = kDfMaskTok;
            cudaMemcpyAsync(eng->d_c1_args, eng->h_c1_args, sizeof(C1GraphArgs), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(eng->d_df_in_toks, eng->h_df_in_toks_pin, (size_t)(draft_k + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
            cudaGraphLaunch(exec, s);
            launched_graph = true;
        }
    }
    if (!launched_graph) {
        eng->run_dflash2_draft(s, slot, anchor_tok, pos0, draft_k, temp, top_p, top_k, min_p, seed, false, cand_stride);
        if (g_df_log) cudaEventRecord(ev1, s);
        launch_pdl(s, dim3(1), dim3(32), 0, mg5090_copy_draft_to_ids_kernel, eng->d_df_in_toks, eng->d_df_draft, eng->d_tok_ids, draft_k);
        eng->run_target_batch(s, slot, eng->d_tok_ids, nullptr, nullptr, draft_k + 1, pos0, 3,
                              temp, top_p, top_k, min_p, 1.0f, 0.0f, 0.0f, nullptr, 0, seed, 1, false, false, v_stride);
        launch_pdl(s, dim3(1), dim3(32), 0,
                   mg5090_df_verify_accept_topk_kernel,
                   eng->d_df_verify_val, eng->d_df_verify_idx, eng->d_df_draft, eng->d_df_q_probs, eng->d_df_q_idx, eng->d_df_q_n,
                   draft_k, v_stride, g_df_leviathan, (const C1GraphArgs*)nullptr, temp, top_p, top_k, min_p, seed,
                   eng->d_out_toks, eng->d_df_n_emit, eng->d_df_n_acc);
        launch_pdl(s, dim3(kSwaLayers, draft_k + 1), dim3(256), 0,
                   mg5090_commit_swa_stage_single_kernel,
                   eng->d_swa_stage_kv, eng->d_swa_stage_sc, eng->d_swa_arena, eng->d_target_swa_scales,
                   (const C1GraphArgs*)nullptr, eng->d_df_n_acc, draft_k + 1, pos0, slot, 0, kSwaLayers, eng->kv_bf16,
                   eng->swa_slot_stride_bytes, eng->target_swa_layer_bytes);
    }
    if (g_df_log) cudaEventRecord(ev2, s);
    cudaMemcpyAsync(eng->h_out_toks_pin, eng->d_out_toks, (size_t)(draft_k + 1) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(eng->h_df_n_emit_pin, eng->d_df_n_emit, sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(eng->h_df_n_acc_pin, eng->d_df_n_acc, sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaError_t le = cudaGetLastError();
    cudaError_t se = cudaStreamSynchronize(s);
    if (le != cudaSuccess || se != cudaSuccess) {
        fprintf(stderr, "MG5090_DF_ERR pos=%d launch=%s sync=%s\n", pos0, cudaGetErrorString(le), cudaGetErrorString(se));
        if (ev0) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); }
        return -2;
    }
    int n_acc = std::max(0, std::min(draft_k, (int)*eng->h_df_n_acc_pin));
    int n_emit = n_acc + 1;
    memcpy(out_toks, eng->h_out_toks_pin, (size_t)n_emit * sizeof(uint32_t));
    *n_emitted_out = n_emit;
    *n_accepted_out = n_acc;
    if (df_ctx_in_graph) {
        eng->df_ctx_len[slot] = pos0 + n_acc + 1;
    } else {
        eng->project_and_cache_df_context(s, slot, pos0, n_acc + 1);
    }
    if (g_df_log) {
        float d_ms = 0.0f, v_ms = 0.0f;
        if (!launched_graph) {
            cudaEventElapsedTime(&d_ms, ev0, ev1);
            cudaEventElapsedTime(&v_ms, ev1, ev2);
        } else {
            cudaEventElapsedTime(&v_ms, ev0, ev2);
        }
        double w_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "MG5090_DF_ROUND pos=%d k=%d acc=%d emit=%d g=%d draft_ms=%.2f verify_ms=%.2f wall_ms=%.2f tps=%.1f\n",
                pos0, draft_k, n_acc, n_emit, launched_graph ? 1 : 0, d_ms, v_ms, w_ms, n_emit * 1000.0 / std::max(w_ms, 0.01));
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    }
    return 0;
}

int mg5090_engine_decode_batch_step(
    void* ptr, const int* slots, const uint32_t* in_toks, const int* positions,
    int n_slots, int use_dec_stream, const float* temps, const float* top_ps,
    const int* top_ks, const float* min_ps, const uint64_t* seeds, uint32_t* out_toks);

int mg5090_engine_decode_dflash2_batch_round(
    void* ptr, const int* slots, const uint32_t* anchors, const int* positions,
    int n_slots, int draft_k_in,
    const float* temps, const float* top_ps, const int* top_ks, const float* min_ps, const uint64_t* seeds,
    const float* rep_pens, const float* freq_pens, const float* pres_pens,
    const uint32_t* seen_toks_flat, const int* n_seen_arr, int seen_stride,
    uint32_t* out_toks, int* n_emitted_out, int* n_accepted_out) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    if (n_slots <= 0) return 0;
    if (n_slots == 1) {
        bool any_pen1 = (rep_pens && fabsf(rep_pens[0] - 1.0f) > 1e-5f)
            || (freq_pens && fabsf(freq_pens[0]) > 1e-5f)
            || (pres_pens && fabsf(pres_pens[0]) > 1e-5f);
        if (!any_pen1) {
            int ne = 0, na = 0;
            int rc = mg5090_engine_decode_dflash2_round(
                ptr, slots[0], anchors[0], positions[0], draft_k_in,
                temps[0], top_ps[0], top_ks[0], min_ps[0],
                1.0f, 0.0f, 0.0f,
                nullptr, 0, seeds[0], out_toks, &ne, &na);
            if (rc == 0) { n_emitted_out[0] = ne; n_accepted_out[0] = na; }
            return rc;
        }
    }
    int draft_k = std::min(std::max(1, draft_k_in), std::min(g_df_draft_k, 15));
    int row_stride = draft_k + 1;
    int n_tot = n_slots * row_stride;
    bool ok = eng->enable_dflash2 && eng->df_loaded && g_df_fp4 && g_df_ctx_fp4 && eng->df_fc.s_swz && n_tot <= kMaxGraphT && n_slots <= kMaxBatchSlots;
    if (ok) {
        for (int i = 0; i < n_slots; ++i) {
            if (slots[i] < 0 || slots[i] >= kMaxBatchSlots || eng->df_ctx_len[slots[i]] != positions[i] || positions[i] < 1) {
                eng->bdf_fallbacks++;
                static int warn_cnt = 0;
                if (warn_cnt++ < 8) {
                    fprintf(stderr, "MG5090_BDF_FALLBACK slot=%d df_ctx=%d pos=%d b=%d\n",
                            slots[i], (slots[i] >= 0 && slots[i] < kMaxBatchSlots) ? eng->df_ctx_len[slots[i]] : -1, positions[i], n_slots);
                }
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        std::vector<uint32_t> tmp(n_slots);
        int rc = mg5090_engine_decode_batch_step(ptr, slots, anchors, positions, n_slots, 0, temps, top_ps, top_ks, min_ps, seeds, tmp.data());
        if (rc != 0) return rc;
        for (int i = 0; i < n_slots; ++i) {
            out_toks[(size_t)i * row_stride] = tmp[i];
            n_emitted_out[i] = 1;
            n_accepted_out[i] = 0;
        }
        return 0;
    }
    cudaStream_t s = eng->stream;
    for (int i = 0; i < n_slots; ++i) {
        if (!eng->cow_prepare_write(s, slots[i], positions[i], row_stride)) return -1;
    }
    bool any_samp = false;
    bool any_pen = false;
    int max_tk = 1;
    int max_ns = 0;
    if (seen_toks_flat && n_seen_arr && seen_stride > 0) {
        for (int i = 0; i < n_slots; ++i) {
            int raw_ns = std::max(0, std::min(n_seen_arr[i], seen_stride));
            if (raw_ns > max_ns) max_ns = raw_ns;
        }
    }
    int eff_seen_stride = std::min(max_ns, kMaxBatchSeen);
    for (int i = 0; i < n_slots; ++i) {
        float rp = rep_pens ? rep_pens[i] : 1.0f;
        float fp = freq_pens ? freq_pens[i] : 0.0f;
        float pp = pres_pens ? pres_pens[i] : 0.0f;
        eng->h_df_anchors_pin[i] = anchors[i];
        eng->h_df_slot_ids_pin[i] = slots[i];
        eng->h_df_ctx_end_pin[i] = positions[i];
        eng->h_b_temps_pin[i] = temps[i];
        eng->h_b_top_ps_pin[i] = top_ps[i];
        eng->h_b_top_ks_pin[i] = top_ks[i];
        eng->h_b_min_ps_pin[i] = min_ps[i];
        eng->h_b_seeds_pin[i] = seeds[i];
        eng->h_b_rep_pen_pin[i] = rp;
        eng->h_b_freq_pen_pin[i] = fp;
        eng->h_b_pres_pen_pin[i] = pp;
        int raw_ns = (eff_seen_stride > 0) ? std::max(0, n_seen_arr[i]) : 0;
        int ns = std::min(raw_ns, eff_seen_stride);
        eng->h_b_n_seen_pin[i] = ns;
        if (ns > 0 && eff_seen_stride > 0) {
            int src_off = std::max(0, std::min(raw_ns, seen_stride) - ns);
            memcpy(eng->h_b_seen_toks_pin + (size_t)i * eff_seen_stride,
                   seen_toks_flat + (size_t)i * seen_stride + src_off,
                   (size_t)ns * sizeof(uint32_t));
        }
        if (fabsf(rp - 1.0f) > 1e-5f || fabsf(fp) > 1e-5f || fabsf(pp) > 1e-5f) {
            any_pen = true;
        }
        if (temps[i] > 1e-5f) {
            any_samp = true;
            int tk = (top_ks[i] > 0 && top_ks[i] <= kMaxTopK) ? top_ks[i] : kMaxTopK;
            if (tk > max_tk) max_tk = tk;
        }
        eng->h_df_in_toks_pin[(size_t)i * row_stride] = anchors[i];
        for (int t = 1; t < row_stride; ++t) eng->h_df_in_toks_pin[(size_t)i * row_stride + t] = kDfMaskTok;
        for (int t = 0; t < row_stride; ++t) {
            eng->h_b_slots_pin[(size_t)i * row_stride + t] = slots[i];
            eng->h_b_pos_pin[(size_t)i * row_stride + t] = positions[i] + t;
        }
    }
    int cand_stride = (g_df_leviathan && any_samp) ? std::max(max_tk, kDfSelTopK) : kDfSelTopK;
    int v_stride = any_samp ? max_tk : 1;
    if (any_pen) {
        v_stride = std::max(v_stride, 32);
        cand_stride = std::max(cand_stride, 32);
    }
    cudaMemcpyAsync(eng->d_df_in_toks, eng->h_df_in_toks_pin, (size_t)n_tot * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(eng->d_df_anchors, eng->h_df_anchors_pin, (size_t)n_slots * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(eng->d_df_slot_ids, eng->h_df_slot_ids_pin, (size_t)n_slots * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(eng->d_df_ctx_end, eng->h_df_ctx_end_pin, (size_t)n_slots * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(eng->d_batch_slots, eng->h_b_slots_pin, (size_t)n_tot * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(eng->d_batch_pos, eng->h_b_pos_pin, (size_t)n_tot * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(eng->d_b_temps, eng->h_b_temps_pin, (size_t)n_slots * sizeof(float), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(eng->d_b_top_ps, eng->h_b_top_ps_pin, (size_t)n_slots * sizeof(float), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(eng->d_b_top_ks, eng->h_b_top_ks_pin, (size_t)n_slots * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(eng->d_b_min_ps, eng->h_b_min_ps_pin, (size_t)n_slots * sizeof(float), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(eng->d_b_seeds, eng->h_b_seeds_pin, (size_t)n_slots * sizeof(uint64_t), cudaMemcpyHostToDevice, s);
    if (any_pen && eff_seen_stride > 0) {
        cudaMemcpyAsync(eng->d_b_rep_pen, eng->h_b_rep_pen_pin, (size_t)n_slots * sizeof(float), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(eng->d_b_freq_pen, eng->h_b_freq_pen_pin, (size_t)n_slots * sizeof(float), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(eng->d_b_pres_pen, eng->h_b_pres_pen_pin, (size_t)n_slots * sizeof(float), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(eng->d_b_n_seen, eng->h_b_n_seen_pin, (size_t)n_slots * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(eng->d_b_seen_toks, eng->h_b_seen_toks_pin, (size_t)n_slots * eff_seen_stride * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
    }
    int use_sel = (g_df_sel && eng->df_sel_h_proj && eng->df_sel_pred && eng->df_sel_succ) ? 1 : 0;
    int any_samp_i = any_samp ? 1 : 0;
    bool launched_bdf_graph = false;
    if (g_bdf_graph && !g_df_prof && !any_pen) {
        cudaGraphExec_t exec = eng->ensure_bdf_round_graph(n_slots, draft_k, cand_stride, v_stride, use_sel, g_df_leviathan, any_samp_i, max_tk);
        if (exec) {
            cudaGraphLaunch(exec, s);
            launched_bdf_graph = true;
        }
    }
    bool df_ctx_ok = true;
    if (!launched_bdf_graph) {
        eng->run_dflash2_draft_batch(s, n_slots, draft_k, cand_stride);
        launch_pdl(s, dim3(n_slots), dim3(32), 0, mg5090_copy_draft_to_ids_batch_kernel, eng->d_df_anchors, eng->d_df_draft, eng->d_tok_ids, draft_k);
        eng->run_target_batch(s, 0, eng->d_tok_ids, eng->d_batch_slots, eng->d_batch_pos, n_tot, 0, 3,
                              any_samp ? 1.0f : 0.0f, 0.95f, std::max(max_tk, v_stride), 0.0f, 1.0f, 0.0f, 0.0f, nullptr, 0, 42ULL, 1, false, false, v_stride, row_stride);
        launch_pdl(s, dim3(n_slots), dim3(256), 0,
                   mg5090_df_verify_accept_topk_batch_kernel,
                   eng->d_df_verify_val, eng->d_df_verify_idx, eng->d_df_draft, eng->d_df_q_probs, eng->d_df_q_idx, eng->d_df_q_n,
                   draft_k, row_stride, v_stride, g_df_leviathan,
                   eng->d_b_temps, eng->d_b_top_ps, eng->d_b_top_ks, eng->d_b_min_ps, eng->d_b_seeds,
                   eng->d_out_toks, eng->d_df_n_emit, eng->d_df_n_acc,
                   (any_pen && eff_seen_stride > 0) ? eng->d_b_rep_pen : (const float*)nullptr,
                   (any_pen && eff_seen_stride > 0) ? eng->d_b_freq_pen : (const float*)nullptr,
                   (any_pen && eff_seen_stride > 0) ? eng->d_b_pres_pen : (const float*)nullptr,
                   (any_pen && eff_seen_stride > 0) ? eng->d_b_seen_toks : (const uint32_t*)nullptr,
                   (any_pen && eff_seen_stride > 0) ? eng->d_b_n_seen : (const int32_t*)nullptr,
                   (any_pen && eff_seen_stride > 0) ? eff_seen_stride : 0);
        launch_pdl(s, dim3(n_slots), dim3(32), 0, mg5090_build_df_acc_mask_kernel, eng->d_df_n_acc, eng->d_df_write_mask, row_stride);
        launch_pdl(s, dim3(kSwaLayers, n_tot), dim3(256), 0,
                   mg5090_commit_swa_stage_batch_kernel,
                   eng->d_swa_stage_kv, eng->d_swa_stage_sc, eng->d_swa_arena, eng->d_target_swa_scales,
                   eng->d_batch_slots, eng->d_batch_pos, eng->d_df_n_acc, row_stride, eng->kv_bf16,
                   eng->swa_slot_stride_bytes, eng->target_swa_layer_bytes);
        df_ctx_ok = eng->project_and_cache_df_context_batch(s, n_tot, eng->d_batch_slots, eng->d_batch_pos, eng->d_df_write_mask);
    }
    cudaMemcpyAsync(eng->h_out_toks_pin, eng->d_out_toks, (size_t)n_tot * sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(eng->h_df_n_emit_pin, eng->d_df_n_emit, (size_t)n_slots * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(eng->h_df_n_acc_pin, eng->d_df_n_acc, (size_t)n_slots * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaError_t le = cudaGetLastError();
    cudaError_t se = cudaStreamSynchronize(s);
    if (le != cudaSuccess || se != cudaSuccess) {
        fprintf(stderr, "MG5090_BDF_ERR b=%d k=%d launch=%s sync=%s\n", n_slots, draft_k, cudaGetErrorString(le), cudaGetErrorString(se));
        return -2;
    }
    if (!df_ctx_ok) {
        fprintf(stderr, "MG5090_BDF_ERR project_and_cache_df_context_batch failed b=%d k=%d\n", n_slots, draft_k);
        return -3;
    }
    memcpy(out_toks, eng->h_out_toks_pin, (size_t)n_tot * sizeof(uint32_t));
    for (int i = 0; i < n_slots; ++i) {
        int na = std::max(0, std::min(draft_k, (int)eng->h_df_n_acc_pin[i]));
        n_accepted_out[i] = na;
        n_emitted_out[i] = na + 1;
        eng->df_ctx_len[slots[i]] = positions[i] + na + 1;
    }
    return 0;
}

int mg5090_engine_decode_batch_step(
    void* ptr, const int* slots, const uint32_t* in_toks, const int* positions,
    int n_slots, int use_dec_stream, const float* temps, const float* top_ps,
    const int* top_ks, const float* min_ps, const uint64_t* seeds, uint32_t* out_toks) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    if (n_slots <= 0) return 0;
    if (n_slots == 1) {
        return mg5090_engine_decode_step(ptr, slots[0], in_toks[0], positions[0], use_dec_stream,
                                         temps[0], top_ps[0], top_ks[0], min_ps[0],
                                         1.0f, 0.0f, 0.0f, nullptr, 0, seeds[0], &out_toks[0]);
    }
    bool use_dec = (use_dec_stream && eng->active_green_profile >= 1 && eng->active_green_profile <= Mg5090Engine::kGreenRungs && eng->green_ctx_ok);
    cudaStream_t s = use_dec ? eng->gctx_dec_stream[eng->active_green_profile - 1] : eng->stream;
    for (int i = 0; i < n_slots; ++i) {
        if (!eng->cow_prepare_write(s, slots[i], positions[i], 1)) return -1;
    }
    uint32_t* d_ids = use_dec ? eng->d_dec_tok_ids : eng->d_tok_ids;
    int32_t* d_sl = use_dec ? eng->d_dec_batch_slots : eng->d_batch_slots;
    int32_t* d_po = use_dec ? eng->d_dec_batch_pos : eng->d_batch_pos;
    float* d_tm = use_dec ? eng->d_dec_b_temps : eng->d_b_temps;
    float* d_tp = use_dec ? eng->d_dec_b_top_ps : eng->d_b_top_ps;
    int32_t* d_tk = use_dec ? eng->d_dec_b_top_ks : eng->d_b_top_ks;
    float* d_mp = use_dec ? eng->d_dec_b_min_ps : eng->d_b_min_ps;
    uint64_t* d_sd = use_dec ? eng->d_dec_b_seeds : eng->d_b_seeds;
    uint32_t* d_out = use_dec ? eng->d_dec_out_toks : eng->d_out_toks;
    uint32_t* h_out = use_dec ? eng->h_dec_out_toks_pin : eng->h_out_toks_pin;

    int done = 0;
    while (done < n_slots) {
        int b = std::min(kMaxBatchSlots, n_slots - done);
        cudaMemcpyAsync(d_ids, in_toks + done, b * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_sl, slots + done, b * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_po, positions + done, b * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_tm, temps + done, b * sizeof(float), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_tp, top_ps + done, b * sizeof(float), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_tk, top_ks + done, b * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_mp, min_ps + done, b * sizeof(float), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_sd, seeds + done, b * sizeof(uint64_t), cudaMemcpyHostToDevice, s);
        eng->run_target_batch(s, 0, d_ids, d_sl, d_po, b, 0, 2,
                              1.0f, 0.95f, 64, 0.0f, 1.0f, 0.0f, 0.0f, nullptr, 0, 42ULL, 0, use_dec);
        cudaMemcpyAsync(h_out, d_out, b * sizeof(uint32_t), cudaMemcpyDeviceToHost, s);
        cudaError_t le = cudaGetLastError();
        cudaError_t se = cudaStreamSynchronize(s);
        if (le != cudaSuccess || se != cudaSuccess) {
            fprintf(stderr, "MG5090_BATCH_ERR b=%d launch=%s sync=%s\n", b, cudaGetErrorString(le), cudaGetErrorString(se));
            return -2;
        }
        memcpy(out_toks + done, h_out, b * sizeof(uint32_t));
        done += b;
    }
    return 0;
}

int mg5090_engine_snapshot_slot(void* ptr, int slot, int seq_len) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    std::lock_guard<std::mutex> lk(eng->cow_mu);
    if (slot < 0 || slot >= eng->max_slots || seq_len <= 0) return -1;
    int id = -1;
    for (int i = 0; i < (int)eng->snaps.size(); ++i) if (!eng->snaps[i].valid) { id = i; break; }
    if (id < 0) return -1;
    auto& sn = eng->snaps[id];
    if (!sn.swa_pin) {
        if (cudaMallocHost(&sn.swa_pin, eng->swa_slot_stride_bytes) != cudaSuccess) return -1;
#if defined(__linux__)
        madvise(sn.swa_pin, eng->swa_slot_stride_bytes, MADV_HUGEPAGE);
#endif
    }
    if (eng->swa_scales_elems && !sn.sc_pin) {
        if (cudaMallocHost(&sn.sc_pin, eng->swa_scales_elems * sizeof(float)) != cudaSuccess) return -1;
    }
    sn.valid = true;
    sn.seq_len = seq_len;
    int n_pg = std::min(eng->max_logical_pages, (seq_len + kPageTok - 1) / kPageTok);
    sn.global_pages.resize(n_pg);
    const int32_t* row = eng->h_page_table.data() + (size_t)slot * eng->max_logical_pages;
    for (int lp = 0; lp < n_pg; ++lp) {
        int phys = row[lp];
        sn.global_pages[lp] = phys;
        if (phys >= 0) eng->phys_refcount[phys]++;
    }
    int bi = eng->snap_bounce_cursor & 1;
    eng->snap_bounce_cursor++;
    cudaStreamWaitEvent(eng->stream, eng->ev_bounce_done[bi], 0);
    cudaMemcpyAsync(eng->d_snap_bounce[bi], eng->d_swa_arena + (size_t)slot * eng->swa_slot_stride_bytes,
                    eng->swa_slot_stride_bytes, cudaMemcpyDeviceToDevice, eng->stream);
    if (eng->swa_scales_elems && eng->d_target_swa_scales) {
        size_t ts_n = (size_t)kSwaLayers * 2 * kSwaWin * kKvHeads;
        size_t ds_n = eng->swa_scales_elems - ts_n;
        cudaMemcpyAsync(eng->d_snap_sc_bounce[bi], eng->d_target_swa_scales + (size_t)slot * ts_n,
                        ts_n * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
        if (ds_n && eng->d_df_swa_scales)
            cudaMemcpyAsync(eng->d_snap_sc_bounce[bi] + ts_n, eng->d_df_swa_scales + (size_t)slot * ds_n,
                            ds_n * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
    }
    cudaEventRecord(eng->ev_bounce_staged[bi], eng->stream);
    cudaStreamWaitEvent(eng->snap_stream, eng->ev_bounce_staged[bi], 0);
    cudaMemcpyAsync(sn.swa_pin, eng->d_snap_bounce[bi], eng->swa_slot_stride_bytes, cudaMemcpyDeviceToHost, eng->snap_stream);
    if (eng->swa_scales_elems && sn.sc_pin) {
        cudaMemcpyAsync(sn.sc_pin, eng->d_snap_sc_bounce[bi], eng->swa_scales_elems * sizeof(float), cudaMemcpyDeviceToHost, eng->snap_stream);
    }
    cudaEventRecord(eng->ev_bounce_done[bi], eng->snap_stream);
    return id;
}

int mg5090_engine_restore_snapshot(void* ptr, int slot, int snap_id) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    std::lock_guard<std::mutex> lk(eng->cow_mu);
    if (slot < 0 || slot >= eng->max_slots) return -1;
    if (snap_id < 0 || snap_id >= (int)eng->snaps.size() || !eng->snaps[snap_id].valid || !eng->snaps[snap_id].swa_pin) return -1;
    cudaStreamSynchronize(eng->snap_stream);
    auto& sn = eng->snaps[snap_id];
    eng->release_slot_pages(slot);
    if (!sn.global_pages.empty()) {
        int n_pg = (int)sn.global_pages.size();
        int32_t* row = eng->h_page_table.data() + (size_t)slot * eng->max_logical_pages;
        int32_t* h_dst = eng->h_pt_pin + (size_t)slot * eng->max_logical_pages;
        for (int lp = 0; lp < n_pg; ++lp) {
            int phys = sn.global_pages[lp];
            row[lp] = phys;
            h_dst[lp] = phys;
            if (phys >= 0) eng->phys_refcount[phys]++;
        }
        cudaMemcpyAsync(eng->d_page_table + (size_t)slot * eng->max_logical_pages,
                        h_dst, (size_t)n_pg * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream);
    }
    cudaMemcpyAsync(eng->d_swa_arena + (size_t)slot * eng->swa_slot_stride_bytes,
                    sn.swa_pin, eng->swa_slot_stride_bytes, cudaMemcpyHostToDevice, eng->stream);
    if (eng->swa_scales_elems && eng->d_target_swa_scales && sn.sc_pin) {
        size_t ts_n = (size_t)kSwaLayers * 2 * kSwaWin * kKvHeads;
        size_t ds_n = eng->swa_scales_elems - ts_n;
        cudaMemcpyAsync(eng->d_target_swa_scales + (size_t)slot * ts_n, sn.sc_pin,
                        ts_n * sizeof(float), cudaMemcpyHostToDevice, eng->stream);
        if (ds_n && eng->d_df_swa_scales)
            cudaMemcpyAsync(eng->d_df_swa_scales + (size_t)slot * ds_n, sn.sc_pin + ts_n,
                            ds_n * sizeof(float), cudaMemcpyHostToDevice, eng->stream);
    }
    cudaStreamSynchronize(eng->stream);
    if (slot >= 0 && slot < kMaxBatchSlots) eng->df_ctx_len[slot] = sn.seq_len;
    return 0;
}

void mg5090_engine_free_snapshot(void* ptr, int snap_id) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    std::lock_guard<std::mutex> lk(eng->cow_mu);
    if (snap_id >= 0 && snap_id < (int)eng->snaps.size()) {
        for (int phys : eng->snaps[snap_id].global_pages) {
            if (phys >= 0) eng->release_phys_page(phys);
        }
        eng->snaps[snap_id].global_pages.clear();
        eng->snaps[snap_id].valid = false;
    }
}

void mg5090_engine_flush_snapshots(void* ptr) {
    auto* eng = static_cast<Mg5090Engine*>(ptr);
    if (eng) cudaStreamSynchronize(eng->snap_stream);
}

}
