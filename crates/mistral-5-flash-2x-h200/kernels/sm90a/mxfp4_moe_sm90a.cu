#include "h200_engine_api.h"
#include "common_sm90a.cuh"
#include "tensor_core_sm90a.cuh"
#include "cublaslt_sm90a.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

__device__ __forceinline__ float load_bf16(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

__device__ __forceinline__ uint16_t store_bf16(float value) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float load_e8m0(uint8_t value) {
    if (value == 255u) {
        return nanf("");
    }
    if (value == 0u) {
        return __uint_as_float(0x00400000u);
    }
    return __uint_as_float(static_cast<uint32_t>(value) << 23);
}

__device__ __forceinline__ float sigmoid(float value) {
    if (value >= 0.0f) {
        return 1.0f / (1.0f + expf(-value));
    }
    const float exponential = expf(value);
    return exponential / (1.0f + exponential);
}

__device__ __forceinline__ float round_pow2_scale(float amax) {
    if (amax == 0.0f) {
        return 1.0f;
    }
    if (!isfinite(amax)) {
        return nanf("");
    }
    const float normalized = amax * (1.0f / 448.0f);
    if (normalized == 0.0f) {
        return __uint_as_float(1u);
    }
    const uint32_t bits = __float_as_uint(normalized);
    if (bits < 0x00800000u) return __uint_as_float(1u << (32u - __clz(bits - 1u)));
    return __uint_as_float((bits + 0x007fffffu) & 0x7f800000u);
}

__device__ __forceinline__ float mxfp4_warp_abs_max(float value, uint32_t mask = 0xffffffffu) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t encoded = bits > 0x7f800000u ? 0u : bits + 1u;
    return __uint_as_float(__reduce_max_sync(mask, encoded) - 1u);
}

constexpr uint32_t kQuantizerWarps = 8;

__global__ void __launch_bounds__(32 * kQuantizerWarps) mxfp4_quantize_act_groups_kernel(
    const uint16_t* __restrict__ input, uint8_t* __restrict__ output, float* __restrict__ scales,
    uint32_t groups
) {
    const uint32_t group = blockIdx.x * (kQuantizerWarps * 2u) + (threadIdx.x >> 4);
    if (group >= groups) return;
    const uint32_t lane = threadIdx.x & 15u;
    const uint32_t col_base = group * 128;
    const uint32_t lane_col = col_base + lane * 8;
    const uint4 raw = h200_load_u4(input + lane_col);
    const uint32_t words[] = {raw.x, raw.y, raw.z, raw.w};
    float2 values[4];
    static_assert(sizeof(values) / sizeof(float) * 16 == 128);
    float peak = nanf("");
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&words[i]));
        peak = fmaxf(peak, fmaxf(fabsf(values[i].x), fabsf(values[i].y)));
    }
    const uint32_t mask = 0xffffu << (threadIdx.x & 16u);
    const float scale = round_pow2_scale(mxfp4_warp_abs_max(peak, mask));
    const bool valid = isfinite(scale) && scale > 0.0f;
    if (!lane) scales[group] = valid ? scale : 0.0f;
    uint32_t packed[2] = {};
    if (valid) {
        const float lift = scale < 0x1p-126f ? 0x1p64f : 1.0f;
        const float inv = __uint_as_float((254u << 23) - __float_as_uint(scale * lift));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t pair = h200_f32x2_to_fp8x2(values[i].x * lift, values[i].y * lift, inv);
            packed[i >> 1] |= static_cast<uint32_t>(pair) << ((i & 1) * 16);
        }
    }
    *reinterpret_cast<uint2*>(output + lane_col) = make_uint2(packed[0], packed[1]);
}

void mxfp4_quantize(const uint16_t* input, uint8_t* output, float* scales, uint32_t groups, cudaStream_t stream) {
    constexpr uint32_t per_block = kQuantizerWarps * 2;
    mxfp4_quantize_act_groups_kernel<<<(groups + per_block - 1u) / per_block,
        32 * kQuantizerWarps, 0, stream>>>(input, output, scales, groups);
}

__device__ __forceinline__ uint32_t route_order(float value) {
    const uint32_t bits = __float_as_uint(value);
    return value == 0.0f ? 0x80000000u : (value < 0.0f ? ~bits : bits | 0x80000000u);
}

__device__ __forceinline__ uint32_t mxfp4_route_ancestors(uint32_t lane) {
    uint32_t ancestors = 0;
    #pragma unroll
    for (int width = 1; width <= 32; width *= 2) ancestors |= 1u << (lane & (width - 1));
    return ancestors;
}

__device__ __forceinline__ uint32_t mxfp4_unordered_route(uint32_t (&keys)[16], uint32_t lane) {
    const uint32_t ancestors = mxfp4_route_ancestors(lane);
    uint32_t blocked = 0, winner = 0;
    #pragma unroll
    for (int group = 0; group < 8; ++group) {
        uint32_t invalid = __ballot_sync(0xffffffffu, keys[group] > 0xff800000u);
        if (group == 0) invalid &= ~1u;
        if (invalid & 1u) blocked |= 1u << group;
        if ((invalid & ancestors) || (blocked & mxfp4_route_ancestors(group))) {
            keys[group] = 0u;
            keys[group + 8] = 0u;
        } else if (keys[group + 8] > 0xff800000u) {
            keys[group + 8] = 0u;
        }
        winner = max(winner, max(keys[group], keys[group + 8]));
    }
    return __reduce_max_sync(0xffffffffu, winner);
}

__global__ void __launch_bounds__(128) router_kernel(
    const float* logits, const float* bias, uint32_t* ids, float* weights,
    int rows, int experts, int topk, float routed_scale
) {
    constexpr int Items = 16;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (row >= rows) return;
    const size_t row_off = static_cast<size_t>(row) * experts;
    uint32_t keys[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int id = lane + i * 32;
        keys[i] = id < experts ? route_order(logits[row_off + id] + bias[id]) : 0u;
    }
    int selected = experts;
    for (int step = 0; step < topk; ++step) {
        uint32_t key = keys[0];
        #pragma unroll
        for (int i = 1; i < Items; ++i) key = max(key, keys[i]);
        key = __reduce_max_sync(0xffffffffu, key);
        if (key > 0xff800000u) key = mxfp4_unordered_route(keys, lane);
        int winner = experts;
        #pragma unroll
        for (int i = Items - 1; i >= 0; --i) {
            if (keys[i] == key) winner = lane + i * 32;
        }
        winner = __reduce_min_sync(0xffffffffu, winner);
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            if (winner == lane + i * 32) keys[i] = 0x007fffffu;
        }
        if (lane == step) selected = winner;
    }
    const float w = selected < experts ? sigmoid(logits[row_off + selected]) : 0.0f;
    const float normalizer = h200_warp_reduce_sum(w);
    if (lane < topk) {
        const size_t dst = static_cast<size_t>(row) * topk + lane;
        ids[dst] = static_cast<uint32_t>(selected);
        weights[dst] = (normalizer > 0.0f && isfinite(normalizer))
            ? (w / normalizer * routed_scale)
            : 0.0f;
    }
}

__device__ __forceinline__ float clamped_relu2_scalar(
    float value, float clamp_scale, float inv_clamp
) {
    value = clamp_scale * tanhf(value * inv_clamp);
    value = load_bf16(store_bf16(value));
    value = fmaxf(value, 0.0f);
    return value * value;
}

__global__ void clamped_relu2_vec4_kernel(
    const float* input, float* output, size_t count, float clamp_scale, float inv_clamp
) {
    const size_t vec_count = count >> 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_count) {
        const float4 v = h200_load_f4(input + idx * 4u);
        const float4 out = make_float4(
            clamped_relu2_scalar(v.x, clamp_scale, inv_clamp),
            clamped_relu2_scalar(v.y, clamp_scale, inv_clamp),
            clamped_relu2_scalar(v.z, clamp_scale, inv_clamp),
            clamped_relu2_scalar(v.w, clamp_scale, inv_clamp));
        h200_store_f4(output + idx * 4u, out);
    } else if (idx == vec_count) {
        for (size_t tail = vec_count * 4u; tail < count; ++tail) {
            output[tail] = clamped_relu2_scalar(input[tail], clamp_scale, inv_clamp);
        }
    }
}

__global__ void clamped_relu2_scalar_kernel(
    const float* input, float* output, size_t count, float clamp_scale, float inv_clamp
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        output[idx] = clamped_relu2_scalar(input[idx], clamp_scale, inv_clamp);
    }
}

bool pointer_aligned(const void* pointer, size_t alignment) {
    return (reinterpret_cast<uintptr_t>(pointer) & (alignment - 1u)) == 0u;
}

H200Status last_error() {
    return cudaGetLastError() == cudaSuccess ? H200_OK : H200_ERR_CUDA;
}

struct H200ExpertPtrs {
    const uint8_t* w1_data;
    const uint8_t* w1_scales;
    const uint8_t* w2_data;
    const uint8_t* w2_scales;
};

}

extern "C" H200Status h200_shortcut_router(
    const float* logits, const float* bias, uint32_t* ids, float* weights,
    int rows, int experts, int topk, float routed_scale, void* stream
) {
    if (!logits || !bias || !ids || !weights || rows <= 0 || experts <= 0 ||
        experts > 512 || topk <= 0 || topk > 10 || topk > experts ||
        !isfinite(routed_scale)) {
        return H200_ERR_INVALID;
    }
    router_kernel<<<(static_cast<uint32_t>(rows) + 3u) / 4u, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, bias, ids, weights, rows, experts, topk, routed_scale);
    return last_error();
}

extern "C" H200Status h200_clamped_relu2(
    const float* input, float* output, size_t count, float clamp_scale, void* stream
) {
    if ((!input || !output) && count != 0) {
        return H200_ERR_INVALID;
    }
    if (!(clamp_scale > 0.0f) || !isfinite(clamp_scale)) {
        return H200_ERR_INVALID;
    }
    if (count == 0) {
        return H200_OK;
    }
    const float inv_clamp = 1.0f / clamp_scale;
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    if (pointer_aligned(input, 16) && pointer_aligned(output, 16) && count >= 4u) {
        const size_t items = (count >> 2) + ((count & 3u) ? 1u : 0u);
        const size_t blocks = (items + 255u) / 256u;
        if (blocks > 2147483647ull) {
            return H200_ERR_UNSUPPORTED;
        }
        clamped_relu2_vec4_kernel<<<static_cast<unsigned int>(blocks), 256, 0, cuda_stream>>>(
            input, output, count, clamp_scale, inv_clamp);
        return last_error();
    }
    const size_t blocks = 1u + (count - 1u) / 256u;
    if (blocks > 2147483647ull) {
        return H200_ERR_UNSUPPORTED;
    }
    clamped_relu2_scalar_kernel<<<static_cast<unsigned int>(blocks), 256, 0, cuda_stream>>>(
        input, output, count, clamp_scale, inv_clamp);
    return last_error();
}

__device__ __forceinline__ uint2 mxfp4_grouped_lookup(uint32_t shift) {
    if (shift < 12u) {
        return make_uint2(0x6C686000u - shift * 0x08080800u, 0x7C787470u - shift * 0x08080808u);
    }
    if (shift == 12u) return make_uint2(0x0C080400u, 0x1C181410u);
    if (shift == 13u) return make_uint2(0x06040200u, 0x14100C08u);
    return make_uint2(0x03020100u, 0x0C080604u);
}

__device__ __forceinline__ uint32_t mxfp4_expand_four(uint32_t packed, uint2 lut) {
    const uint32_t sign = __byte_perm(packed << 4, packed, 0x5140u);
    return __byte_perm(lut.x, lut.y, packed & 0x7777u) | (sign & 0x80808080u);
}

__device__ __forceinline__ float mxfp4_dot32_e4m3_bf16(uint4 pk, const uint16_t* act32) {
    const uint2 lut = mxfp4_grouped_lookup(0u);
    float bsum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = w == 0 ? pk.x : w == 1 ? pk.y : w == 2 ? pk.z : pk.w;
        const uint2 fp8x8 = make_uint2(mxfp4_expand_four(word, lut), mxfp4_expand_four(word >> 16, lut));
        const uint4 av = h200_load_u4(act32 + w * 8);
        const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
        const float2 w0 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(fp8x8.x & 0xffffu));
        const float2 w1 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(fp8x8.x >> 16));
        const float2 w2 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(fp8x8.y & 0xffffu));
        const float2 w3 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(fp8x8.y >> 16));
        const float2 x0 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&aw[0]));
        const float2 x1 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&aw[1]));
        const float2 x2 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&aw[2]));
        const float2 x3 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&aw[3]));
        bsum = fmaf(x0.x, w0.x, bsum);
        bsum = fmaf(x0.y, w0.y, bsum);
        bsum = fmaf(x1.x, w1.x, bsum);
        bsum = fmaf(x1.y, w1.y, bsum);
        bsum = fmaf(x2.x, w2.x, bsum);
        bsum = fmaf(x2.y, w2.y, bsum);
        bsum = fmaf(x3.x, w3.x, bsum);
        bsum = fmaf(x3.y, w3.y, bsum);
    }
    return bsum;
}

__device__ __forceinline__ int mxfp4_prescale_row(float amax, float& sc_out) {
    const uint32_t bits = __float_as_uint(amax);
    if (bits >= 0x3a800000u && bits < 0x7f000000u) {
        sc_out = __uint_as_float((bits & 0x7f800000u) - 0x01000000u);
        return 1;
    }
    sc_out = 1.0f;
    return 0;
}

__device__ __forceinline__ uint4 mxfp4_prescale_pack_swz_u4(uint4 val, float inv_s) {
    const uint32_t ws[4] = {val.x, val.y, val.z, val.w};
    const float2 f0 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&ws[0]));
    const float2 f1 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&ws[1]));
    const float2 f2 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&ws[2]));
    const float2 f3 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&ws[3]));
    const __half2 h0 = __floats2half2_rn(f0.x * inv_s, f2.x * inv_s);
    const __half2 h1 = __floats2half2_rn(f0.y * inv_s, f2.y * inv_s);
    const __half2 h2 = __floats2half2_rn(f1.x * inv_s, f3.x * inv_s);
    const __half2 h3 = __floats2half2_rn(f1.y * inv_s, f3.y * inv_s);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ float scale_block_dot_m6(float block_sum, uint8_t e8m0, float acc) {
    if (e8m0 == 255u) {
        return nanf("");
    }
    if (e8m0 >= 249u) {
        return acc + ldexpf(block_sum, static_cast<int>(e8m0) - 133);
    }
    return fmaf(block_sum, load_e8m0(e8m0) * (1.0f / 64.0f), acc);
}

constexpr float kMxfp4Clamp = 16.0f;

__device__ __forceinline__ uint16_t clamped_relu2_bf16(float value) {
    float clamped = kMxfp4Clamp * tanhf(value * (1.0f / kMxfp4Clamp));
    const uint16_t bits = store_bf16(clamped);
    clamped = load_bf16(bits);
    if (!(clamped > 0.0f)) {
        return 0u;
    }
    return store_bf16(clamped * clamped);
}

template <int K>
__device__ __forceinline__ void mxfp4_prescale_rows_h2(
    const uint16_t* input_bf16, __half2* out_h2, float* out_scales, int row
) {
    static_assert(K == 1536 || K == 3584);
    constexpr int vectors = K / 8;
    constexpr int iterations = (vectors + 127) / 128;
    __shared__ uint32_t warp_max[4];
    __shared__ float scale;
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* src = input_bf16 + row * K;
    __half2* dst = out_h2 + row * (K / 2);
    uint4 values[iterations] = {};
    __nv_bfloat162 peak = __floats2bfloat162_rn(0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < iterations; ++i) {
        const int v = tid + i * 128;
        if (v < vectors) {
            const uint4 x = h200_load_u4(src + v * 8);
            values[i] = x;
            const uint32_t words[4] = {x.x, x.y, x.z, x.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                peak = __hmax2(peak, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&words[p])));
            }
        }
    }
    const uint32_t bits = *reinterpret_cast<const uint32_t*>(&peak);
    const uint32_t high = __reduce_max_sync(0xffffffffu, max(bits >> 16, bits & 65535u));
    if ((tid & 31) == 0) warp_max[tid >> 5] = high;
    __syncthreads();
    if (!tid) {
        const uint32_t raw = max(max(high, warp_max[1]), max(warp_max[2], warp_max[3]));
        float sc;
        scale = mxfp4_prescale_row(__uint_as_float(raw << 16), sc) ? sc : 0.0f;
        out_scales[row] = scale;
    }
    __syncthreads();
    if (scale > 0.0f) {
        const float inv_s = __uint_as_float((265u << 23) - __float_as_uint(scale));
        #pragma unroll
        for (int i = 0; i < iterations; ++i) {
            const int v = tid + i * 128;
            if (v < vectors) {
                const int index = (v >> 2) + (v & 3) * (K / 32);
                h200_store_u4(dst + index * 4, mxfp4_prescale_pack_swz_u4(values[i], inv_s));
            }
        }
    }
}

struct alignas(16) Mxfp4Route {
    const uint8_t* w;
    const uint8_t* s;
    uint32_t route;
    uint32_t a;
    uint32_t b;
    uint32_t c;
};

static_assert(sizeof(Mxfp4Route) == 32);
static_assert(h200_gemm::kMoeMaxRoutes < 32768);
constexpr uint32_t kPairFollower = 1u << 31;

__device__ __forceinline__ uint32_t mxfp4_route_bound(
    const uint32_t* sorted, uint32_t lo, uint32_t hi, uint32_t key
) {
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (sorted[mid] < key) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

template <bool IsW1>
__device__ __forceinline__ void mxfp4_plan_routes(
    Mxfp4Route* plan, uint32_t first, uint32_t total, uint32_t groups,
    const H200ExpertPtrs* table, const uint32_t* experts, const uint32_t* offsets,
    const uint32_t* counts, const uint32_t* sorted, const h200_gemm::MoeRouteBoundaries& boundaries
) {
    __shared__ uint32_t owner[128];
    const uint32_t lane = threadIdx.x;
    owner[lane] = groups;
    __syncthreads();
    for (uint32_t i = lane; i < groups; i += 128u) {
        const uint32_t start = min(offsets[i], total);
        const uint32_t end = min(first + 128u, start + min(counts[i], total - start));
        for (uint32_t slot = max(first, start); slot < end; ++slot) {
            atomicMin(&owner[slot - first], i);
        }
    }
    __syncthreads();
    const uint32_t slot = first + lane;
    if (slot >= total) return;
    const uint32_t group = owner[lane];
    const uint32_t route = group < groups ? sorted[slot] : total;
    if (route >= total || experts[group] >= 512u) {
        plan[slot] = {nullptr, nullptr, min(total, route), 0u, 0u, 0u};
        return;
    }
    const H200ExpertPtrs ptrs = table[experts[group]];
    uint32_t start = offsets[group];
    uint32_t end = start + min(counts[group], total - start);
    constexpr uint32_t kReferenceRoutes = 256u * 10u;
    if (total > kReferenceRoutes || boundaries.ends[0]) {
        uint32_t lower = (route / kReferenceRoutes) * kReferenceRoutes;
        uint32_t upper = lower + kReferenceRoutes;
        if (boundaries.ends[0]) {
            lower = 0u;
            #pragma unroll 1
            for (uint32_t i = 0; i < h200_gemm::MoeRouteBoundaries::capacity; ++i) {
                upper = boundaries.ends[i];
                if (route < upper) break;
                lower = upper;
            }
        }
        start = mxfp4_route_bound(sorted, start, slot, lower);
        end = mxfp4_route_bound(sorted, slot + 1u, end, upper);
    }
    const uint32_t relative = slot - start;
    const uint32_t base = relative & ~3u;
    const uint32_t n = min(4u, end - start - base);
    uint32_t other[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const uint32_t adjacent = (relative + j + 1u) & 3u;
        const uint32_t neighbor = sorted[start + base + min(adjacent, n - 1u)];
        const uint32_t valid = neighbor < total ? neighbor : route;
        other[j] = IsW1 ? valid / 10u : valid;
        if (j == 0) {
            if (relative & 1u) {
                other[j] |= kPairFollower;
            } else if ((relative & 3u) + 1u < n && neighbor < total) {
                other[j] |= (neighbor + 1u) << 16;
            }
        }
    }
    plan[slot] = {IsW1 ? ptrs.w1_data : ptrs.w2_data, IsW1 ? ptrs.w1_scales : ptrs.w2_scales,
                  route, other[0], other[1], other[2] | (group << 16)};
}

template <bool IsW1>
__global__ void __launch_bounds__(128) mxfp4_prepare_routes_kernel(
    const uint16_t* input, __half2* h2, float* scales, Mxfp4Route* plan,
    uint32_t rows, uint32_t total, uint32_t groups, const H200ExpertPtrs* table,
    const uint32_t* experts, const uint32_t* offsets, const uint32_t* counts, const uint32_t* sorted,
    const __grid_constant__ h200_gemm::MoeRouteBoundaries boundaries
) {
    if (blockIdx.x < rows) {
        mxfp4_prescale_rows_h2<IsW1 ? 1536 : 3584>(input, h2, scales, blockIdx.x);
    } else {
        mxfp4_plan_routes<IsW1>(plan, (blockIdx.x - rows) * 128u, total, groups,
            table, experts, offsets, counts, sorted, boundaries);
    }
}

template <bool IsW1>
__global__ void __launch_bounds__(128) mxfp4_regroup_routes_kernel(
    Mxfp4Route* plan, const float* scales, uint32_t total
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    Mxfp4Route d = i < total ? plan[i] : Mxfp4Route{};
    const uint32_t group = d.c >> 16;
    float scale = 0.0f;
    bool eligible = false;
    if (d.w && d.route < total) {
        scale = scales[IsW1 ? d.route / 10u : d.route];
        const float sa = scales[d.a & 65535u], sb = scales[d.b], sc = scales[d.c & 65535u];
        eligible = scale > 0.0f && sa > 0.0f && sb > 0.0f && sc > 0.0f;
    }
    d.a = d.b = d.c = 0u;
    const uint32_t mask = __ballot_sync(0xffffffffu, eligible);
    if (eligible) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t peers = __match_any_sync(mask, group);
        const bool follower = __popc(peers & ((1u << lane) - 1u)) & 1;
        const int next = __ffs(peers & (0xfffffffeu << lane)) - 1;
        const int src = next >= 0 ? next : static_cast<int>(lane);
        const uint32_t route = __shfl_sync(mask, d.route, src);
        const float other = __shfl_sync(mask, scale, src);
        if (follower) d.route = total;
        if (next >= 0) d.a = ((route + 1u) << 16) | (IsW1 ? route / 10u : route);
        d.b = __float_as_uint(scale);
        d.c = __float_as_uint(other);
    }
    if (i < total) plan[i] = d;
}

__device__ __forceinline__ uint4 mxfp4_unpack_pairs(uint32_t word) {
    const uint32_t low = ((word << 1) & 0x0e0e0e0eu) | ((word << 4) & 0x80808080u);
    const uint32_t high = ((word >> 3) & 0x0e0e0e0eu) | (word & 0x80808080u);
    return make_uint4(__byte_perm(low, 0u, 0x2404u), __byte_perm(high, 0u, 0x2404u),
                      __byte_perm(low, 0u, 0x3414u), __byte_perm(high, 0u, 0x3414u));
}

__device__ __forceinline__ __half2 mxfp4_accumulate_pairs(__half2 acc, uint4 act, uint32_t pk) {
    const uint4 w = mxfp4_unpack_pairs(pk);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&w.x), *reinterpret_cast<const __half2*>(&act.x), acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&w.y), *reinterpret_cast<const __half2*>(&act.y), acc);
    acc = __hfma2(*reinterpret_cast<const __half2*>(&w.z), *reinterpret_cast<const __half2*>(&act.z), acc);
    return __hfma2(*reinterpret_cast<const __half2*>(&w.w), *reinterpret_cast<const __half2*>(&act.w), acc);
}

__device__ __forceinline__ float mxfp4_pair_factor(uint8_t e) {
    return __uint_as_float(max(static_cast<uint32_t>(e) << 23, 0x00400000u));
}

__device__ __forceinline__ float mxfp4_scale_pairs(float x, uint8_t e, float acc) {
    const float scale = mxfp4_pair_factor(e);
    if (e >= 249u) {
        return e == 255u ? nanf("") : __fadd_rn(acc, __fmul_rn(x, scale));
    }
    return fmaf(x, scale, acc);
}

__device__ __forceinline__ uint4 mxfp4_load_route_weights(const uint8_t* ptr) {
    uint4 value;
    asm volatile(
        "ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
        : "l"(ptr));
    return value;
}

template <bool IsW1, int Columns, int Rows>
__device__ __forceinline__ void mxfp4_project_prescaled(
    const uint8_t* w, const uint8_t* s, const __half2* h2,
    uint32_t sr, uint32_t other, float scale, float second_scale,
    float (&sum)[Rows][Columns]
) {
    constexpr int K = IsW1 ? 1536 : 3584;
    constexpr int Blocks = K / 32;
    const uint32_t lane = threadIdx.x & 15u;
    const __half2* row[Rows];
    w += lane * 16u;
    s += lane;
    #pragma unroll
    for (int r = 0; r < Rows; ++r) row[r] = h2 + (r ? other : sr) * (K / 2) + lane * 4u;
    #pragma unroll 1
    for (uint32_t offset = 0u; offset < Blocks; offset += 16u) {
        uint4 packed[Columns];
        uint8_t exp[Columns];
        uint32_t largest = 0u;
        __half2 dot[Rows][Columns];
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
            packed[c] = mxfp4_load_route_weights(w + c * (K / 2));
            exp[c] = __ldg(s + c * Blocks);
            largest = max(largest, static_cast<uint32_t>(exp[c]));
            #pragma unroll
            for (int r = 0; r < Rows; ++r) dot[r][c] = __float2half2_rn(0.0f);
        }
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            uint4 av[Rows];
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                av[r] = h200_load_u4(row[r] + part * Blocks * 4);
            }
            #pragma unroll
            for (int c = 0; c < Columns; ++c) {
                const uint4 p = packed[c];
                const uint32_t words[4] = {p.x, p.y, p.z, p.w};
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    dot[r][c] = mxfp4_accumulate_pairs(dot[r][c], av[r], words[part]);
                }
            }
        }
        w += 256u;
        s += 16u;
        #pragma unroll
        for (int r = 0; r < Rows; ++r) row[r] += 64u;
        if (largest < 249u) {
            #pragma unroll
            for (int c = 0; c < Columns; ++c) {
                const float factor = mxfp4_pair_factor(exp[c]);
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const float2 f = __half22float2(dot[r][c]);
                    sum[r][c] = fmaf(f.x + f.y, factor, sum[r][c]);
                }
            }
            continue;
        }
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float2 f = __half22float2(dot[r][c]);
                sum[r][c] = mxfp4_scale_pairs(f.x + f.y, exp[c], sum[r][c]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int c = 0; c < Columns; ++c) sum[r][c] *= (r ? second_scale : scale) * 8.0f;
    }
}

template <bool IsW1, int Columns>
__device__ __forceinline__ void mxfp4_finish_projection(
    float (&sum)[Columns], uint16_t* out, float* route_out, uint32_t route, uint32_t col
) {
    static_assert(Columns == 4);
    constexpr int N = IsW1 ? 3584 : 1536;
    const uint32_t lane = threadIdx.x & 15u;
    const bool upper = lane & 8u;
    const bool odd = lane & 4u;
    const float a = (upper ? sum[2] : sum[0]) +
        __shfl_xor_sync(0xffffffffu, upper ? sum[0] : sum[2], 8);
    const float b = (upper ? sum[3] : sum[1]) +
        __shfl_xor_sync(0xffffffffu, upper ? sum[1] : sum[3], 8);
    float value = (odd ? b : a) + __shfl_xor_sync(0xffffffffu, odd ? a : b, 4);
    value += __shfl_xor_sync(0xffffffffu, value, 2);
    value += __shfl_xor_sync(0xffffffffu, value, 1);
    if ((lane & 3u) == 0) {
        const uint32_t idx = route * N + col + (lane >> 2);
        if constexpr (IsW1) out[idx] = clamped_relu2_bf16(value);
        else route_out[idx] = value;
    }
}

template <bool IsW1, int Columns>
__device__ __forceinline__ void mxfp4_project_bf16(
    const uint8_t* w, const uint8_t* s, const uint16_t* row, float (&sum)[Columns]
) {
    constexpr int K = IsW1 ? 1536 : 3584;
    constexpr int Blocks = K / 32;
    #pragma unroll 1
    for (int blk = threadIdx.x & 15u; blk < Blocks; blk += 16) {
        #pragma unroll
        for (int c = 0; c < Columns; ++c) {
            const uint4 p = h200_load_u4(w + c * (K / 2) + blk * 16);
            sum[c] = scale_block_dot_m6(mxfp4_dot32_e4m3_bf16(p, row + blk * 32),
                                         s[c * Blocks + blk], sum[c]);
        }
    }
}

__global__ void __launch_bounds__(128) mxfp4_single_up_kernel(
    const H200ExpertPtrs* __restrict__ table, const uint32_t* __restrict__ ids,
    const uint16_t* __restrict__ input, uint16_t* __restrict__ out
) {
    constexpr int K = 1536;
    constexpr int Columns = 4;
    __shared__ __align__(16) __half2 h2[K / 2];
    __shared__ float scale;
    const uint32_t route = blockIdx.y;
    const uint32_t expert = ids[route];
    const uint32_t col = (blockIdx.x * 8u + (threadIdx.x >> 4)) * Columns;
    float sum[1][Columns] = {};
    if (expert < 512u) {
        const H200ExpertPtrs ptrs = table[expert];
        const uint8_t* w = ptrs.w1_data + col * (K / 2);
        const uint8_t* s = ptrs.w1_scales + col * (K / 32);
        mxfp4_prescale_rows_h2<K>(input, h2, &scale, 0);
        __syncthreads();
        if (scale > 0.0f) {
            mxfp4_project_prescaled<true, Columns, 1>(w, s, h2, 0u, 0u, scale, 0.0f, sum);
        } else {
            mxfp4_project_bf16<true>(w, s, input, sum[0]);
        }
    }
    mxfp4_finish_projection<true>(sum[0], out, nullptr, route, col);
}

__global__ void __launch_bounds__(128) mxfp4_single_down_prescale_kernel(
    const uint16_t* __restrict__ input, __half2* __restrict__ h2, float* __restrict__ scales
) {
    mxfp4_prescale_rows_h2<3584>(input, h2, scales, blockIdx.x);
}

__global__ void __launch_bounds__(160, 5) mxfp4_single_down_kernel(
    const H200ExpertPtrs* __restrict__ table, const uint32_t* __restrict__ ids,
    const uint16_t* __restrict__ input, const __half2* __restrict__ h2, const float* __restrict__ scales,
    const float* __restrict__ weights, float* __restrict__ output
) {
    constexpr int Columns = 2;
    constexpr int K = 3584;
    constexpr int Blocks = K / 32;
    __shared__ float partial[10][Columns + 1][16];
    const uint32_t route = threadIdx.x >> 4;
    const uint32_t lane = threadIdx.x & 15u;
    const uint32_t expert = ids[route];
    const uint32_t col = blockIdx.x * Columns;
    float sum[1][Columns] = {};
    if (expert < 512u) {
        const H200ExpertPtrs ptrs = table[expert];
        const uint8_t* w = ptrs.w2_data + col * (K / 2);
        const uint8_t* s = ptrs.w2_scales + col * Blocks;
        const float scale = scales[route];
        if (scale > 0.0f) {
            mxfp4_project_prescaled<false, Columns, 1>(w, s, h2, route, 0u, scale, 0.0f, sum);
        } else {
            mxfp4_project_bf16<false>(w, s, input + route * K, sum[0]);
        }
    }
    #pragma unroll
    for (int c = 0; c < Columns; ++c) partial[route][c][lane] = sum[0][c];
    __syncthreads();
    if (threadIdx.x < Columns * 16) {
        const int c = threadIdx.x >> 4;
        float a = 0.0f, b = 0.0f;
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            if (ids[r] < 512u) a = fmaf(partial[r][c][lane], weights[r], a);
            if (ids[r + 5] < 512u) b = fmaf(partial[r + 5][c][lane], weights[r + 5], b);
        }
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, offset);
            b += __shfl_xor_sync(0xffffffffu, b, offset);
        }
        if (!lane) output[col + c] = a + b;
    }
}

template <bool IsW1, int Columns>
__global__ void __launch_bounds__(128, 7) mxfp4_prescaled_routes_kernel(
    const Mxfp4Route* __restrict__ plan, const uint16_t* __restrict__ input,
    const __half2* __restrict__ h2, const float* __restrict__ scales,
    uint16_t* __restrict__ out, float* __restrict__ route_out
) {
    constexpr int K = IsW1 ? 1536 : 3584;
    constexpr int Blocks = K / 32;
    const uint32_t col = (blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4)) * Columns;
    const Mxfp4Route d = plan[blockIdx.y];
    if (d.route >= gridDim.y) return;
    const uint32_t sr = IsW1 ? d.route / 10u : d.route;
    float sum[1][Columns] = {};
    if (d.w) {
        const uint32_t other = d.a & 65535u;
        float scale = __uint_as_float(d.b);
        float sa = __uint_as_float(d.c);
        if (scales) {
            scale = scales[sr];
            sa = scales[other];
            if (!(sa > 0.0f && scales[d.b] > 0.0f && scales[d.c & 65535u] > 0.0f)) scale = 0.0f;
        }
        const uint8_t* w = d.w + col * (K / 2);
        const uint8_t* s = d.s + col * Blocks;
        if (scale > 0.0f) {
            if (d.a & kPairFollower) return;
            if (d.a >> 16) {
                float pair[2][Columns] = {};
                mxfp4_project_prescaled<IsW1, Columns, 2>(w, s, h2, sr, other, scale, sa, pair);
                mxfp4_finish_projection<IsW1>(pair[0], out, route_out, d.route, col);
                mxfp4_finish_projection<IsW1>(pair[1], out, route_out, (d.a >> 16) - 1u, col);
                return;
            }
            mxfp4_project_prescaled<IsW1, Columns, 1>(w, s, h2, sr, 0u, scale, 0.0f, sum);
        } else {
            mxfp4_project_bf16<IsW1>(w, s, input + sr * K, sum[0]);
        }
    }
    mxfp4_finish_projection<IsW1>(sum[0], out, route_out, d.route, col);
}

template <bool IsW1>
H200Status launch_mxfp4_prescaled_routes(
    const void* expert_table, const uint32_t* ids, const uint32_t* offsets,
    const uint32_t* counts, const uint32_t* sorted, const uint16_t* input, uint16_t* out,
    float* route_out, int groups, int total,
    cudaStream_t stream
) {
    constexpr int K = IsW1 ? 1536 : 3584;
    constexpr int N = IsW1 ? 3584 : 1536;
    const int rows = IsW1 ? total / 10 : total;
    const size_t activation_bytes = static_cast<size_t>(rows) * K * sizeof(uint16_t);
    void* activation = nullptr;
    void* workspace = nullptr;
    H200Status status = h200_gemm::acquire_scratch(h200_gemm::ScratchSlot::Mxfp4ActFp8,
        activation_bytes, stream, &activation);
    if (status != H200_OK) return status;
    status = h200_gemm::acquire_scratch(h200_gemm::ScratchSlot::Mxfp4ActScales,
        total * sizeof(Mxfp4Route) + rows * sizeof(float), stream, &workspace);
    if (status != H200_OK) return status;
    auto* plan = static_cast<Mxfp4Route*>(workspace);
    auto* scales = reinterpret_cast<float*>(plan + total);
    auto* h2 = static_cast<__half2*>(activation);
    const auto* scoped = h200_gemm::ScopedMoeWorkspace::current();
    mxfp4_prepare_routes_kernel<IsW1><<<rows + (total + 127) / 128, 128, 0, stream>>>(
        input, h2, scales, plan, rows, total, groups, static_cast<const H200ExpertPtrs*>(expert_table),
        ids, offsets, counts, sorted, scoped ? scoped->boundaries : h200_gemm::MoeRouteBoundaries{});
    status = last_error();
    if (status != H200_OK) return status;
    if (total >= 320 || (scoped && scoped->boundaries.ends[0])) {
        mxfp4_regroup_routes_kernel<IsW1><<<(total + 127) / 128, 128, 0, stream>>>(plan, scales, total);
        status = last_error();
        if (status != H200_OK) return status;
        scales = nullptr;
    }
    mxfp4_prescaled_routes_kernel<IsW1, 4><<<dim3(N / 32, total), 128, 0, stream>>>(
        plan, input, h2, scales, out, route_out);
    return last_error();
}

extern "C" H200Status h200_mxfp4_w1_act_fused(
    const void* expert_table, const uint32_t* route_ids, const uint16_t* latent,
    uint16_t* expert_bf16, float clamp_scale, void* stream
) {
    if (!expert_table || !route_ids || !latent || !expert_bf16 ||
        clamp_scale != kMxfp4Clamp ||
        !pointer_aligned(latent, 16) || !pointer_aligned(expert_bf16, 16)) return H200_ERR_INVALID;
    mxfp4_single_up_kernel<<<dim3(112, 10), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const H200ExpertPtrs*>(expert_table), route_ids, latent, expert_bf16);
    return last_error();
}

extern "C" H200Status h200_mxfp4_w2_row_fused(
    const void* expert_table, const uint32_t* route_ids, const float* route_weights,
    const uint16_t* expert_bf16, float* output, void* stream
) {
    if (!expert_table || !route_ids || !route_weights || !expert_bf16 || !output ||
        !pointer_aligned(expert_bf16, 16) || !pointer_aligned(output, 16)) return H200_ERR_INVALID;
    const auto cu_stream = static_cast<cudaStream_t>(stream);
    void* activation = nullptr;
    void* workspace = nullptr;
    H200Status status = h200_gemm::acquire_scratch(h200_gemm::ScratchSlot::Mxfp4ActFp8,
        10u * 3584u * sizeof(uint16_t), cu_stream, &activation);
    if (status != H200_OK) return status;
    status = h200_gemm::acquire_scratch(h200_gemm::ScratchSlot::Mxfp4ActScales,
        10u * sizeof(float), cu_stream, &workspace);
    if (status != H200_OK) return status;
    auto* h2 = static_cast<__half2*>(activation);
    auto* scales = static_cast<float*>(workspace);
    mxfp4_single_down_prescale_kernel<<<10, 128, 0, cu_stream>>>(expert_bf16, h2, scales);
    status = last_error();
    if (status != H200_OK) return status;
    mxfp4_single_down_kernel<<<768, 160, 0, cu_stream>>>(
        static_cast<const H200ExpertPtrs*>(expert_table), route_ids, expert_bf16,
        h2, scales, route_weights, output);
    return last_error();
}

constexpr bool mxfp4_valid_groups(int groups, int total_routes, bool split) {
    return total_routes > 0 && total_routes <= h200_gemm::kMoeMaxRoutes &&
        total_routes % 10 == 0 && groups > 0 && groups <= total_routes &&
        groups <= 513 + (split ? total_routes / 32 : 0);
}

extern "C" H200Status h200_mxfp4_w1_act_grouped_fused(
    const void* expert_table, const uint32_t* group_expert_ids, const uint32_t* group_offsets,
    const uint32_t* group_counts, const uint32_t* sorted_route_ids, const uint16_t* latent,
    uint16_t* expert_bf16, int max_groups, int total_routes, float clamp_scale, void* stream
) {
    if (!expert_table || !group_expert_ids || !group_offsets || !group_counts || !sorted_route_ids ||
        !latent || !expert_bf16 || !mxfp4_valid_groups(max_groups, total_routes, false) ||
        clamp_scale != kMxfp4Clamp ||
        !pointer_aligned(latent, 16) || !pointer_aligned(expert_bf16, 16)) return H200_ERR_INVALID;
    return launch_mxfp4_prescaled_routes<true>(expert_table, group_expert_ids, group_offsets,
        group_counts, sorted_route_ids, latent, expert_bf16, nullptr,
        max_groups, total_routes, static_cast<cudaStream_t>(stream));
}

extern "C" H200Status h200_mxfp4_w2_row_grouped_fused(
    const void* expert_table, const uint32_t* group_expert_ids, const uint32_t* group_offsets,
    const uint32_t* group_counts, const uint32_t* sorted_route_ids, const uint16_t* expert_bf16,
    float* route_output, int max_groups, int total_routes, void* stream
) {
    if (!expert_table || !group_expert_ids || !group_offsets || !group_counts || !sorted_route_ids ||
        !expert_bf16 || !route_output ||
        !mxfp4_valid_groups(max_groups, total_routes, false) ||
        !pointer_aligned(expert_bf16, 16) || !pointer_aligned(route_output, 16)) return H200_ERR_INVALID;
    return launch_mxfp4_prescaled_routes<false>(expert_table, group_expert_ids, group_offsets,
        group_counts, sorted_route_ids, expert_bf16, nullptr, route_output,
        max_groups, total_routes, static_cast<cudaStream_t>(stream));
}

template <bool Outlier>
__device__ __forceinline__ float mxfp4_wg_accum(float acc, float v, float gs, float ms) {
    if constexpr (Outlier) {
        return (v != 0.0f) ? fmaf(v * ms, gs, acc) : acc;
    } else {
        const float scaled = -__fmaf_rn(-v, ms, 0.0f);
        return fmaf(scaled, gs, acc);
    }
}

struct Mxfp4Group {
    const uint8_t* weights;
    const uint8_t* exponents;
    const uint32_t* routes;
    const uint8_t* input;
    const float* input_scales;
    uint16_t* out_bf16;
    float* out_f32;
    uint32_t count;
    uint32_t topk;
    int n;
    int k;
};

constexpr int kGroupedWeightRowBytes = 80;
constexpr int kGroupedWeightTileBytes = 64 * kGroupedWeightRowBytes;

template <int MaxRows>
struct Mxfp4GroupStorage {
    __align__(1024) uint8_t staging[3 * (kGroupedWeightTileBytes + MaxRows * 128)];
    uint32_t exponents[28 * 64];
    uint32_t outliers[28];
    float scales[4][MaxRows];
    uint32_t source[MaxRows];
    uint2 magnitude[15];
    uint32_t destination[MaxRows];
};

static_assert(sizeof(Mxfp4GroupStorage<64>) == 48u * 1024u);

__device__ __forceinline__ void mxfp4_cp_async_4(void* destination, const void* source) {
    const uint32_t ptr = static_cast<uint32_t>(__cvta_generic_to_shared(destination));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(ptr), "l"(source) : "memory");
}

template <int Width>
struct Mxfp4PrefetchOffsets {
    uint32_t act[(Width + 15) / 16];
    uint32_t exponent;
    uint32_t weight;
};

template <int Width, int K, int MaxRows>
__device__ __forceinline__ Mxfp4PrefetchOffsets<Width> mxfp4_offsets(Mxfp4GroupStorage<MaxRows>& sm) {
    const uint32_t tid = threadIdx.x;
    Mxfp4PrefetchOffsets<Width> offsets;
    #pragma unroll
    for (int chunk = 0; chunk < (Width + 15) / 16; ++chunk) {
        const uint32_t qr = Width == 8 ? ((tid >> 3) & 7u) : ((tid >> 3) + chunk * 16u);
        offsets.act[chunk] = sm.source[qr] + ((tid & 7u) << 4);
    }
    offsets.exponent = tid < Width ? sm.source[tid] >> 7 : 0u;
    offsets.weight = (tid >> 2) * (K / 2) + ((tid & 3u) << 4);
    return offsets;
}

template <int Width, int Stages, int K, int MaxRows>
__device__ __forceinline__ void mxfp4_grouped_prefetch(
    Mxfp4GroupStorage<MaxRows>& sm, const Mxfp4Group& g, const Mxfp4PrefetchOffsets<Width>& offsets,
    uint32_t iter, uint32_t stage
) {
    static_assert(Stages * (kGroupedWeightTileBytes + Width * 128) <= sizeof(sm.staging));
    const uint32_t tid = threadIdx.x;
    uint8_t* w = sm.staging + stage * kGroupedWeightTileBytes + (tid >> 2) * kGroupedWeightRowBytes +
                 (tid & 3u) * 16u;
    const uint8_t* row = g.weights + (offsets.weight + iter * 64u);
    h200_cp_async_cg_16(w, row);
    h200_cp_async_cg_16(w + 32 * kGroupedWeightRowBytes, row + 32 * (K / 2));
    if (tid < Width) mxfp4_cp_async_4(&sm.scales[stage][tid], g.input_scales + (offsets.exponent + iter));
    if (Width != 8 || tid < 64u) {
        const uint32_t qr = tid >> 3;
        const uint32_t pos = qr * 128u + ((qr ^ tid) & 7u) * 16u;
        uint8_t* dst = sm.staging + Stages * kGroupedWeightTileBytes + stage * Width * 128u + pos;
        #pragma unroll
        for (int chunk = 0; chunk < (Width + 15) / 16; ++chunk) {
            h200_cp_async_cg_16(dst + chunk * 2048, g.input + (offsets.act[chunk] + iter * 128u));
        }
    }
    h200_cp_async_commit();
}

__device__ __forceinline__ uint32_t mxfp4_peak(uint32_t packed) {
    return max(max(packed & 255u, (packed >> 8) & 255u),
               max((packed >> 16) & 255u, packed >> 24));
}

__device__ __forceinline__ uint2 mxfp4_grouped_unpack(
    const uint8_t* row, int step, uint2 lut
) {
    const uint8_t* p = row + step * 16;
    return make_uint2(mxfp4_expand_four(*reinterpret_cast<const uint16_t*>(p), lut),
        mxfp4_expand_four(*reinterpret_cast<const uint16_t*>(p + 8), lut));
}

__device__ __forceinline__ bool mxfp4_grouped_outlier(uint32_t peak, uint32_t shifts) {
    return peak == 255u || ((shifts | (shifts + 0x71717171u)) & 0x80808080u) != 0u;
}

__device__ __forceinline__ float mxfp4_grouped_scale(uint8_t e) {
    const uint32_t exponent = e;
    if (exponent == 255u) return nanf("");
    return __uint_as_float(exponent < 7u
        ? (0x00010000u << (exponent & 7u))
        : ((exponent - 6u) << 23));
}

template <int Width, int ScaleD>
__device__ __forceinline__ void mxfp4_grouped_mma(
    float (&partial)[Width / 2], uint2 w0, uint2 w1, uint64_t desc
) {
    if constexpr (Width == 8) {
        h200_tensor::mma_fp8_m64n8k32_rs<ScaleD>(partial, w0.x, w1.x, w0.y, w1.y, desc);
    } else if constexpr (Width == 16) {
        if constexpr (ScaleD == 0) {
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
                "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 0, 1, 1;"
                : "=f"(partial[0]), "=f"(partial[1]), "=f"(partial[2]), "=f"(partial[3]),
                  "=f"(partial[4]), "=f"(partial[5]), "=f"(partial[6]), "=f"(partial[7])
                : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "l"(desc) : "memory");
        } else {
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
                "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1;"
                : "+f"(partial[0]), "+f"(partial[1]), "+f"(partial[2]), "+f"(partial[3]),
                  "+f"(partial[4]), "+f"(partial[5]), "+f"(partial[6]), "+f"(partial[7])
                : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "l"(desc) : "memory");
        }
    } else if constexpr (Width == 48) {
        if constexpr (ScaleD == 0) {
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 0, 1, 1;"
                : "=f"(partial[0]), "=f"(partial[1]), "=f"(partial[2]), "=f"(partial[3]),
                  "=f"(partial[4]), "=f"(partial[5]), "=f"(partial[6]), "=f"(partial[7]),
                  "=f"(partial[8]), "=f"(partial[9]), "=f"(partial[10]), "=f"(partial[11]),
                  "=f"(partial[12]), "=f"(partial[13]), "=f"(partial[14]), "=f"(partial[15]),
                  "=f"(partial[16]), "=f"(partial[17]), "=f"(partial[18]), "=f"(partial[19]),
                  "=f"(partial[20]), "=f"(partial[21]), "=f"(partial[22]), "=f"(partial[23])
                : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "l"(desc) : "memory");
        } else {
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1;"
                : "+f"(partial[0]), "+f"(partial[1]), "+f"(partial[2]), "+f"(partial[3]),
                  "+f"(partial[4]), "+f"(partial[5]), "+f"(partial[6]), "+f"(partial[7]),
                  "+f"(partial[8]), "+f"(partial[9]), "+f"(partial[10]), "+f"(partial[11]),
                  "+f"(partial[12]), "+f"(partial[13]), "+f"(partial[14]), "+f"(partial[15]),
                  "+f"(partial[16]), "+f"(partial[17]), "+f"(partial[18]), "+f"(partial[19]),
                  "+f"(partial[20]), "+f"(partial[21]), "+f"(partial[22]), "+f"(partial[23])
                : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "l"(desc) : "memory");
        }
    } else if constexpr (Width == 64) {
        if constexpr (ScaleD == 0) {
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 0, 1, 1;"
                : "=f"(partial[0]), "=f"(partial[1]), "=f"(partial[2]), "=f"(partial[3]),
                  "=f"(partial[4]), "=f"(partial[5]), "=f"(partial[6]), "=f"(partial[7]),
                  "=f"(partial[8]), "=f"(partial[9]), "=f"(partial[10]), "=f"(partial[11]),
                  "=f"(partial[12]), "=f"(partial[13]), "=f"(partial[14]), "=f"(partial[15]),
                  "=f"(partial[16]), "=f"(partial[17]), "=f"(partial[18]), "=f"(partial[19]),
                  "=f"(partial[20]), "=f"(partial[21]), "=f"(partial[22]), "=f"(partial[23]),
                  "=f"(partial[24]), "=f"(partial[25]), "=f"(partial[26]), "=f"(partial[27]),
                  "=f"(partial[28]), "=f"(partial[29]), "=f"(partial[30]), "=f"(partial[31])
                : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "l"(desc) : "memory");
        } else {
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1;"
                : "+f"(partial[0]), "+f"(partial[1]), "+f"(partial[2]), "+f"(partial[3]),
                  "+f"(partial[4]), "+f"(partial[5]), "+f"(partial[6]), "+f"(partial[7]),
                  "+f"(partial[8]), "+f"(partial[9]), "+f"(partial[10]), "+f"(partial[11]),
                  "+f"(partial[12]), "+f"(partial[13]), "+f"(partial[14]), "+f"(partial[15]),
                  "+f"(partial[16]), "+f"(partial[17]), "+f"(partial[18]), "+f"(partial[19]),
                  "+f"(partial[20]), "+f"(partial[21]), "+f"(partial[22]), "+f"(partial[23]),
                  "+f"(partial[24]), "+f"(partial[25]), "+f"(partial[26]), "+f"(partial[27]),
                  "+f"(partial[28]), "+f"(partial[29]), "+f"(partial[30]), "+f"(partial[31])
                : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "l"(desc) : "memory");
        }
    } else {
        static_assert(Width == 32);
        h200_tensor::mma_fp8_m64n32k32_rs<ScaleD>(partial, w0.x, w1.x, w0.y, w1.y, desc);
    }
}

template <int Width, bool Outlier>
__device__ __forceinline__ void mxfp4_grouped_accumulate(
    float (&acc)[Width / 2], const float (&partial)[Width / 2],
    const float* scales, float gs0, float gs1, int quad
) {
    #pragma unroll
    for (int blk = 0; blk < Width / 8; ++blk) {
        const int m_c = blk * 8 + quad * 2;
        const float ms0 = scales[m_c];
        const float ms1 = scales[m_c + 1];
        acc[blk * 4] = mxfp4_wg_accum<Outlier>(acc[blk * 4], partial[blk * 4], gs0, ms0);
        acc[blk * 4 + 1] = mxfp4_wg_accum<Outlier>(acc[blk * 4 + 1], partial[blk * 4 + 1], gs0, ms1);
        acc[blk * 4 + 2] = mxfp4_wg_accum<Outlier>(acc[blk * 4 + 2], partial[blk * 4 + 2], gs1, ms0);
        acc[blk * 4 + 3] = mxfp4_wg_accum<Outlier>(acc[blk * 4 + 3], partial[blk * 4 + 3], gs1, ms1);
    }
}

template <int K, int MaxRows>
__device__ __forceinline__ void mxfp4_preload_exponents(Mxfp4GroupStorage<MaxRows>& sm, const uint8_t* exponents) {
    static_assert(K <= 3584 && K % 128 == 0);
    const int tid = static_cast<int>(threadIdx.x);
    if ((reinterpret_cast<uintptr_t>(exponents) & 15u) == 0u) {
        #pragma unroll
        for (int i = tid; i < (K >> 3); i += 128) {
            h200_cp_async_cg_16(sm.exponents + i * 4, exponents + i * 16);
        }
    } else {
        #pragma unroll 1
        for (int i = tid; i < (K >> 1); i += 128) {
            const uint8_t* src = exponents + i * 4;
            sm.exponents[i] = static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8) |
                (static_cast<uint32_t>(src[2]) << 16) | (static_cast<uint32_t>(src[3]) << 24);
        }
    }
    h200_cp_async_commit();
}

__device__ __forceinline__ uint32_t mxfp4_scale_bytes(uint32_t shifts, uint32_t peak) {
    const uint32_t scale = peak < 7u ? 0x00010000u << (peak & 7u) : (peak - 6u) << 23;
    return __byte_perm(shifts | (shifts >> 4), scale, 0x7620u);
}

template <int Tiles, int MaxRows>
__device__ __forceinline__ void mxfp4_classify_exponents(Mxfp4GroupStorage<MaxRows>& sm) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    constexpr int span = Tiles % 4 == 0 ? 4 : 1;
    #pragma unroll 1
    for (int first = (tid >> 5) * span; first < Tiles; first += 4 * span) {
        uint32_t* x = sm.exponents + lane * Tiles + first;
        uint4 a, b;
        if constexpr (Tiles % 4 == 0) {
            a = h200_load_u4(x);
            b = h200_load_u4(x + 32 * Tiles);
        } else {
            a = make_uint4(*x, 0u, 0u, 0u);
            b = make_uint4(x[32 * Tiles], 0u, 0u, 0u);
        }
        uint32_t p0[4] = {a.x, a.y, a.z, a.w};
        uint32_t p1[4] = {b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int i = 0; i < span; ++i) {
            const int tile = first + i;
            const uint32_t e0 = mxfp4_peak(p0[i]);
            const uint32_t e1 = mxfp4_peak(p1[i]);
            const uint32_t shifts0 = e0 * 0x01010101u - p0[i];
            const uint32_t shifts1 = e1 * 0x01010101u - p1[i];
            const uint32_t outlier = __any_sync(0xffffffffu, mxfp4_grouped_outlier(e0, shifts0) ||
                mxfp4_grouped_outlier(e1, shifts1));
            if (lane == 0) sm.outliers[tile] = outlier;
            if (!outlier) {
                p0[i] = mxfp4_scale_bytes(shifts0, e0);
                p1[i] = mxfp4_scale_bytes(shifts1, e1);
            }
        }
        if constexpr (Tiles % 4 == 0) {
            h200_store_u4(x, make_uint4(p0[0], p0[1], p0[2], p0[3]));
            h200_store_u4(x + 32 * Tiles, make_uint4(p1[0], p1[1], p1[2], p1[3]));
        } else {
            *x = p0[0];
            x[32 * Tiles] = p1[0];
        }
    }
}

template <bool IsW1, int Width, int K, int MaxRows>
__device__ __forceinline__ void mxfp4_grouped_tiles(
    Mxfp4GroupStorage<MaxRows>& sm, const Mxfp4Group& g
) {
    static_assert(Width <= MaxRows && Width % 8 == 0);
    constexpr int stages = Width == 8 ? 4 : 3;
    const int tid = static_cast<int>(threadIdx.x);
    const int quad = tid & 3;
    const int r0 = (tid >> 5) * 16 + ((tid >> 2) & 7);
    const int r1 = r0 + 8;
    const int col0 = r0 ^ (quad << 3);
    const int col1 = r1 ^ (quad << 3);
    constexpr int k_tiles = K >> 7;
    for (uint32_t base = 0u; base < g.count; base += Width) {
        const int tile = static_cast<int>(min(static_cast<uint32_t>(Width), g.count - base));
        if (base != 0u) {
            __syncthreads();
        }
        if (tid < Width) {
            const uint32_t slot = base + (tid < tile ? static_cast<uint32_t>(tid) : 0u);
            const uint32_t route = g.routes[slot];
            const uint32_t row = route / g.topk;
            sm.source[tid] = (IsW1 ? row : route) * g.k;
            sm.destination[tid] = route;
        }
        __syncthreads();
        const auto offsets = mxfp4_offsets<Width, K>(sm);
        #pragma unroll 1
        for (int p = 0; p < stages - 1; ++p) {
            if (p < k_tiles) {
                mxfp4_grouped_prefetch<Width, stages, K>(sm, g, offsets, p, p);
            } else {
                h200_cp_async_commit();
            }
        }
        if (!base) {
            h200_cp_async_wait<stages - 1>();
            __syncthreads();
            mxfp4_classify_exponents<k_tiles>(sm);
        }
        float acc[Width / 2] = {};
        uint32_t stage = 0u;
        #pragma unroll 1
        for (int iter = 0; iter < k_tiles; ++iter) {
            h200_cp_async_wait<stages - 2>();
            h200_tensor::proxy_fence();
            __syncthreads();
            const uint32_t pe0 = sm.exponents[r0 * k_tiles + iter];
            const uint32_t pe1 = sm.exponents[r1 * k_tiles + iter];
            const uint32_t outlier = sm.outliers[iter];
            const int pf = iter + stages - 1;
            if (pf < k_tiles) {
                const uint32_t dst = stage ? stage - 1u : stages - 1u;
                mxfp4_grouped_prefetch<Width, stages, K>(sm, g, offsets, pf, dst);
            } else {
                h200_cp_async_commit();
            }
            const uint8_t* w = sm.staging + stage * kGroupedWeightTileBytes + quad * 2;
            static_assert(kGroupedWeightTileBytes % 128 == 0 && alignof(Mxfp4GroupStorage<MaxRows>) >= 128);
            const uint8_t* activation = sm.staging + stages * kGroupedWeightTileBytes + stage * Width * 128;
            const uint64_t desc = h200_tensor::descriptor_sw128(activation, 16u, 1024u);
            if (!outlier) {
                const float gs0 = __uint_as_float(pe0 & 0xffff0000u);
                const float gs1 = __uint_as_float(pe1 & 0xffff0000u);
                uint2 w0[4], w1[4];
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    w0[step] = mxfp4_grouped_unpack(w + r0 * kGroupedWeightRowBytes, step,
                        sm.magnitude[(pe0 >> (step * 4)) & 15u]);
                    w1[step] = mxfp4_grouped_unpack(w + r1 * kGroupedWeightRowBytes, step,
                        sm.magnitude[(pe1 >> (step * 4)) & 15u]);
                }
                float partial[Width / 2];
                h200_tensor::fence();
                mxfp4_grouped_mma<Width, 0>(partial, w0[0], w1[0], desc);
                mxfp4_grouped_mma<Width, 1>(partial, w0[1], w1[1], desc | 2u);
                mxfp4_grouped_mma<Width, 1>(partial, w0[2], w1[2], desc | 4u);
                mxfp4_grouped_mma<Width, 1>(partial, w0[3], w1[3], desc | 6u);
                h200_tensor::commit();
                h200_tensor::wait<0>();
                mxfp4_grouped_accumulate<Width, false>(acc, partial, sm.scales[stage], gs0, gs1, quad);
            } else {
                #pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    const uint2 w0 = mxfp4_grouped_unpack(w + r0 * kGroupedWeightRowBytes, step,
                        mxfp4_grouped_lookup(0u));
                    const uint2 w1 = mxfp4_grouped_unpack(w + r1 * kGroupedWeightRowBytes, step,
                        mxfp4_grouped_lookup(0u));
                    float partial[Width / 2];
                    h200_tensor::fence();
                    mxfp4_grouped_mma<Width, 0>(partial, w0, w1, desc | static_cast<uint32_t>(step * 2));
                    h200_tensor::commit();
                    h200_tensor::wait<0>();
                    mxfp4_grouped_accumulate<Width, true>(acc, partial, sm.scales[stage],
                        mxfp4_grouped_scale(static_cast<uint8_t>(pe0 >> (step * 8))),
                        mxfp4_grouped_scale(static_cast<uint8_t>(pe1 >> (step * 8))), quad);
                }
            }
            stage = stage + 1u == stages ? 0u : stage + 1u;
        }
        __syncthreads();
        if constexpr (IsW1) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(sm.staging);
            #pragma unroll
            for (int blk = 0; blk < Width / 8; ++blk) {
                const int t = blk * 8 + quad * 2;
                dst[t * 64 + col0] = clamped_relu2_bf16(acc[blk * 4]);
                dst[(t + 1) * 64 + col0] = clamped_relu2_bf16(acc[blk * 4 + 1]);
                dst[t * 64 + col1] = clamped_relu2_bf16(acc[blk * 4 + 2]);
                dst[(t + 1) * 64 + col1] = clamped_relu2_bf16(acc[blk * 4 + 3]);
            }
            __syncthreads();
            for (int idx = tid; idx < tile * 8; idx += 128) {
                const int t = idx >> 3;
                const int c = (idx & 7) * 8;
                h200_store_u4(g.out_bf16 + sm.destination[t] * g.n + c,
                    h200_load_u4(dst + t * 64 + (c ^ ((t & 6) << 2))));
            }
        } else {
            float* dst = reinterpret_cast<float*>(sm.staging);
            #pragma unroll
            for (int blk = 0; blk < Width / 8; ++blk) {
                const int t = blk * 8 + quad * 2;
                dst[t * 64 + col0] = acc[blk * 4];
                dst[(t + 1) * 64 + col0] = acc[blk * 4 + 1];
                dst[t * 64 + col1] = acc[blk * 4 + 2];
                dst[(t + 1) * 64 + col1] = acc[blk * 4 + 3];
            }
            __syncthreads();
            for (int idx = tid; idx < tile * 32; idx += 128) {
                const int t = idx >> 5;
                const int c = (idx & 31) * 2;
                const float2 vals = *reinterpret_cast<const float2*>(dst + t * 64 + (c ^ ((t & 6) << 2)));
                float* output = g.out_f32 + sm.destination[t] * g.n + c;
                *reinterpret_cast<float2*>(output) = vals;
            }
        }
    }
}

template <bool IsW1, int n, int k, int MaxRows = 32>
__global__ void __launch_bounds__(128, MaxRows == 32 ? 6 : MaxRows == 48 ? 5 : 4) mxfp4_grouped_wgmma_m64_kernel(
    const H200ExpertPtrs* expert_table,
    const uint32_t* group_expert_ids,
    const uint32_t* group_offsets,
    const uint32_t* group_counts,
    const uint32_t* sorted_route_ids,
    const uint8_t* input_fp8,
    const float* input_scales,
    uint16_t* out_bf16,
    float* out_f32,
    int total_routes
) {
    static_assert(n % 64 == 0 && k % 128 == 0);
    static_assert(h200_gemm::kMoeMaxRoutes <= UINT32_MAX / k);
    static_assert(h200_gemm::kMoeMaxRoutes <= UINT32_MAX / n);
    constexpr uint32_t topk = IsW1 ? 10u : 1u;
    static_assert(MaxRows == 32 || MaxRows == 48 || MaxRows == 64);
    static_assert(sizeof(Mxfp4GroupStorage<MaxRows>) <= 48 * 1024);
    __shared__ Mxfp4GroupStorage<MaxRows> sm;
    const int g = static_cast<int>(blockIdx.y);
    const uint32_t count = group_counts[g];
    const uint32_t offset = group_offsets[g];
    if (count == 0u || offset >= static_cast<uint32_t>(total_routes)) {
        return;
    }
    const uint32_t clamped = min(count, static_cast<uint32_t>(total_routes) - offset);
    const uint32_t expert = group_expert_ids[g];
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    if (expert >= 512u) {
        if constexpr (IsW1) {
            for (uint32_t idx = threadIdx.x; idx < clamped * 8u; idx += 128u) {
                const uint32_t route = sorted_route_ids[offset + (idx >> 3)];
                if (route < static_cast<uint32_t>(total_routes)) {
                    h200_store_u4(out_bf16 + route * n + n0 + (idx & 7u) * 8u,
                        make_uint4(0u, 0u, 0u, 0u));
                }
            }
        } else {
            for (uint32_t idx = threadIdx.x; idx < clamped * 16u; idx += 128u) {
                const uint32_t route = sorted_route_ids[offset + (idx >> 4)];
                if (route < static_cast<uint32_t>(total_routes)) {
                    h200_store_f4(out_f32 + route * n + n0 + (idx & 15u) * 4u,
                        make_float4(0.0f, 0.0f, 0.0f, 0.0f));
                }
            }
        }
        return;
    }
    const H200ExpertPtrs ptrs = expert_table[expert];
    const Mxfp4Group group = {
        (IsW1 ? ptrs.w1_data : ptrs.w2_data) + n0 * (k >> 1),
        (IsW1 ? ptrs.w1_scales : ptrs.w2_scales) + n0 * (k >> 5),
        sorted_route_ids + offset,
        input_fp8, input_scales, IsW1 ? out_bf16 + n0 : nullptr, IsW1 ? nullptr : out_f32 + n0,
        clamped, topk, n, k
    };
    mxfp4_preload_exponents<k>(sm, group.exponents);
    if (threadIdx.x < 15u) {
        sm.magnitude[threadIdx.x] = mxfp4_grouped_lookup(threadIdx.x);
    }
    if (clamped <= 8u) {
        mxfp4_grouped_tiles<IsW1, 8, k>(sm, group);
    } else if (clamped <= 16u) {
        mxfp4_grouped_tiles<IsW1, 16, k>(sm, group);
    } else if (MaxRows == 32 || clamped <= 32u) {
        mxfp4_grouped_tiles<IsW1, 32, k>(sm, group);
    } else if constexpr (MaxRows >= 48) {
        if (MaxRows == 48 || clamped <= 48u) {
            mxfp4_grouped_tiles<IsW1, 48, k>(sm, group);
        } else if constexpr (MaxRows == 64) {
            mxfp4_grouped_tiles<IsW1, 64, k>(sm, group);
        }
    }
}

template <bool IsW1, int n = IsW1 ? 3584 : 1536, int k = IsW1 ? 1536 : 3584>
H200Status launch_mxfp4_grouped_packed(
    const void* expert_table, const uint32_t* group_expert_ids, const uint32_t* group_offsets,
    const uint32_t* group_counts, const uint32_t* sorted_route_ids,
    const uint16_t* input, uint16_t* out_bf16, float* out_f32, int max_groups,
    int total_routes, cudaStream_t stream
) {
    const int rows = IsW1 ? total_routes / 10 : total_routes;
    const int k_tiles = k >> 7;
    void* act = nullptr;
    void* scales = nullptr;
    H200Status status = h200_gemm::acquire_scratch(h200_gemm::ScratchSlot::Mxfp4ActFp8,
        static_cast<size_t>(rows) * k, stream, &act);
    if (status != H200_OK) {
        return status;
    }
    status = h200_gemm::acquire_scratch(h200_gemm::ScratchSlot::Mxfp4ActScales,
        static_cast<size_t>(rows) * k_tiles * sizeof(float), stream, &scales);
    if (status != H200_OK) {
        return status;
    }
    mxfp4_quantize(input, static_cast<uint8_t*>(act), static_cast<float*>(scales),
        static_cast<uint32_t>(rows * k_tiles), stream);
    status = last_error();
    if (status != H200_OK) {
        return status;
    }
    const dim3 grid(n >> 6, max_groups);
    const auto* table = static_cast<const H200ExpertPtrs*>(expert_table);
    const auto* packed = static_cast<const uint8_t*>(act);
    const auto* factors = static_cast<const float*>(scales);
    if (h200_expert_tile_rows(total_routes) == 64u) {
        mxfp4_grouped_wgmma_m64_kernel<IsW1, n, k, 64><<<grid, 128, 0, stream>>>(
            table, group_expert_ids, group_offsets,
            group_counts, sorted_route_ids,
            packed, factors, out_bf16, out_f32, total_routes);
    } else if (h200_expert_tile_rows(total_routes) == 48u) {
        mxfp4_grouped_wgmma_m64_kernel<IsW1, n, k, 48><<<grid, 128, 0, stream>>>(
            table, group_expert_ids, group_offsets,
            group_counts, sorted_route_ids,
            packed, factors, out_bf16, out_f32, total_routes);
    } else {
        mxfp4_grouped_wgmma_m64_kernel<IsW1, n, k><<<grid, 128, 0, stream>>>(
            table, group_expert_ids, group_offsets,
            group_counts, sorted_route_ids,
            packed, factors, out_bf16, out_f32, total_routes);
    }
    return last_error();
}

extern "C" H200Status h200_mxfp4_w1_act_grouped_wgmma(
    const void* expert_table,
    const uint32_t* group_expert_ids,
    const uint32_t* group_offsets,
    const uint32_t* group_counts,
    const uint32_t* sorted_route_ids,
    const uint16_t* latent,
    uint16_t* expert_bf16,
    int max_groups,
    int total_routes,
    int topk,
    int n,
    int k,
    float clamp_scale,
    void* stream
) {
    if (!expert_table || !group_expert_ids || !group_offsets || !group_counts ||
        !sorted_route_ids || !latent || !expert_bf16 ||
        !mxfp4_valid_groups(max_groups, total_routes, true) ||
        topk != 10 || n != 3584 || k != 1536 || clamp_scale != kMxfp4Clamp || !pointer_aligned(latent, 16) ||
        !pointer_aligned(expert_bf16, 16)) {
        return H200_ERR_INVALID;
    }
    return launch_mxfp4_grouped_packed<true>(
        expert_table, group_expert_ids, group_offsets, group_counts, sorted_route_ids,
        latent, expert_bf16, nullptr, max_groups, total_routes,
        static_cast<cudaStream_t>(stream));
}

extern "C" H200Status h200_mxfp4_w2_routes_wgmma(
    const void* expert_table, const uint32_t* group_expert_ids,
    const uint32_t* group_offsets, const uint32_t* group_counts,
    const uint32_t* sorted_route_ids, const uint16_t* expert_bf16,
    float* route_output, int max_groups, int total_routes, int n, int k, void* stream
) {
    if (!expert_table || !group_expert_ids || !group_offsets || !group_counts ||
        !sorted_route_ids || !expert_bf16 || !route_output ||
        !mxfp4_valid_groups(max_groups, total_routes, true) || n != 1536 || k != 3584 ||
        !pointer_aligned(expert_bf16, 16) || !pointer_aligned(route_output, 16)) {
        return H200_ERR_INVALID;
    }
    return launch_mxfp4_grouped_packed<false>(
        expert_table, group_expert_ids, group_offsets, group_counts, sorted_route_ids,
        expert_bf16, nullptr, route_output, max_groups, total_routes, static_cast<cudaStream_t>(stream));
}
