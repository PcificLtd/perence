#pragma once

#include "common_sm90a.cuh"
#include "flash422b_api.h"
#include "h200_engine_api.h"
#include "gdp_batch_sm90a.cuh"
#include "peer_layout_sm90a.cuh"
#include "sparse_pages_sm90a.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

extern "C" {
H200Status h200_tp2_init_p2p(int rank, int peer_id);
H200Status h200_tp2_alloc_barriers(void **out);
H200Status h200_tp2_reset_barriers(void *ptr);
H200Status h200_tp2_free_barriers(void *ptr);
H200Status h200_tp2_exchange_p2p_ctx(
    const float *input, const float *residual, float *output, const H200PeerView *peer,
    size_t peer_bytes, size_t row_elems, int rows, int rank, int peer_id,
    uint32_t *local_doorbell, int max_blocks, bool gather, void *stream);
H200Status h200_tp2_all_reduce_p2p_ctx(const float *input, float *output,
                                       const H200PeerView *peer, size_t count,
                                       int rank, int peer_id, uint32_t *local_doorbell,
                                       void *barrier_state, int max_blocks, void *stream);
H200Status h200_tp2_all_gather_p2p_ctx(const float *input, float *output,
                                       const H200PeerView *peer, size_t count,
                                       int rank, int peer_id, uint32_t *local_doorbell,
                                       void *barrier_state, int max_blocks, void *stream);
H200Status h200_mxfp4_w1_act_fused(
    const void *expert_table, const uint32_t *route_ids, const uint16_t *latent,
    uint16_t *expert_bf16, float clamp_scale, void *stream);
H200Status h200_mxfp4_w1_act_grouped_fused(
    const void *expert_table, const uint32_t *group_expert_ids,
    const uint32_t *group_offsets, const uint32_t *group_counts,
    const uint32_t *sorted_route_ids, const uint16_t *latent,
    uint16_t *expert_bf16, int max_groups, int total_routes, float clamp_scale, void *stream);
H200Status h200_mxfp4_w2_row_fused(
    const void *expert_table, const uint32_t *route_ids, const float *route_weights,
    const uint16_t *expert_bf16, float *output, void *stream);
H200Status h200_mxfp4_w2_row_grouped_fused(
    const void *expert_table, const uint32_t *group_expert_ids,
    const uint32_t *group_offsets, const uint32_t *group_counts,
    const uint32_t *sorted_route_ids, const uint16_t *expert_bf16, float *route_output,
    int max_groups, int total_routes, void *stream);
H200Status h200_mxfp4_w1_act_grouped_wgmma(
    const void *expert_table, const uint32_t *group_expert_ids,
    const uint32_t *group_offsets, const uint32_t *group_counts,
    const uint32_t *sorted_route_ids, const uint16_t *latent,
    uint16_t *expert_bf16, int max_groups, int total_routes, int topk,
    int n, int k, float clamp_scale, void *stream);
H200Status h200_mxfp4_w2_routes_wgmma(
    const void* expert_table, const uint32_t* group_expert_ids,
    const uint32_t* group_offsets, const uint32_t* group_counts,
    const uint32_t* sorted_route_ids, const uint16_t* expert_bf16,
    float* route_output, int max_groups, int total_routes, int n, int k, void* stream
);
H200Status h200_fp8_matmul_scaled(
    const uint8_t *weights, const float *weight_scales, int scale_mode,
    const uint16_t *input, float *output, int m, int n, int k, void *stream);
H200Status h200_fp8_matmul_scaled_workspace(
    const uint8_t *weights, const float *weight_scales, int scale_mode,
    const uint16_t *input, float *output, int m, int n, int k, void *stream,
    void *workspace, size_t workspace_bytes);
H200Status h200_fp8_prefill_head(
    const uint8_t *weights, const float *scales, const uint16_t *hidden, float *logits, int rows,
    void *stream, void *workspace, size_t bytes);
H200Status h200_fp8_gdp_project(
    const uint8_t *const *weights, const float *const *scales, const uint16_t *input,
    uint16_t *const *outputs, int rows, void *stream, void *workspace, size_t bytes);
H200Status h200_fp8_grouped_inputs(
    const uint8_t *const *weights, const float *const *scales, const uint16_t *input, const uint16_t *other,
    float *const *outputs, int count, int rows, void *stream, void *workspace, size_t bytes);
H200Status h200_fp8_matmul_from_blocks(
    const uint8_t *weights, const float *weight_scales, float *output, int m, int n, int k,
    void *stream, void *workspace, size_t bytes);
H200Status h200_gdp_prefill_prepared(
    const uint16_t *q, const uint16_t *k, const uint16_t *v,
    const uint16_t *gate, const float *decay, const float *beta_logits,
    const float *a_log, const float *dt_bias,
    const float *output_norm_weight, const float *conv_weight,
    const H200GdpPrompt *prompts, int sequences, float *output, int tokens, int heads,
    int key_dim, int value_dim, int conv_channels, int conv_len,
    void *workspace, size_t workspace_bytes, void *stream);
H200Status h200_gdp_decode_steps_snap(
    const uint16_t *q, const uint16_t *k, const uint16_t *v,
    const uint16_t *gate, const float *decay, const float *beta_logits,
    const float *a_log, const float *dt_bias,
    const float *output_norm_weight, const float *conv_weight,
    float *recurrent, uint16_t *conv, float *output,
    const int32_t *step_snap_ids,
    float *recurrent_snaps, uint16_t *conv_snaps,
    size_t recurrent_snap_stride_floats, size_t conv_snap_stride_u16,
    int max_snaps, int steps, int heads, int key_dim,
    int value_dim, int conv_channels, int conv_len, void *stream);
H200Status h200_gdp_decode_batch_snap(
    const uint16_t *q, const uint16_t *k, const uint16_t *v,
    const uint16_t *gate, const float *decay, const float *beta_logits,
    const float *a_log, const float *dt_bias,
    const float *output_norm_weight, const float *conv_weight,
    H200GdpLayer layer, float *output,
    float *recurrent_snaps, uint16_t *conv_snaps,
    size_t recurrent_snap_stride_floats, size_t conv_snap_stride_u16,
    int max_snaps, int num_seqs, int max_steps, int heads, int key_dim,
    int value_dim, int conv_channels, int conv_len, void *stream);
H200Status h200_dcp2_topk_merge_sorted(
    const uint32_t *index0, const float *scores0, const uint32_t *index1, const float *scores1,
    uint32_t *indices, float *scores, int *total, uint32_t owner, uint32_t *owned, int *count, void *stream
);
H200Status h200_indexer_topk_shared_paged(
    const H200PageGroup &pages, const uint8_t *page_pool, const uint32_t *contexts,
    uint32_t page_tokens, uint32_t page_bytes, uint32_t row_bytes, uint32_t indexer_offset,
    const uint8_t *query, const float *query_scales, const float *head_weights,
    uint32_t limit, int rows, bool step_order, int query_group_rows,
    void *workspace, size_t workspace_bytes,
    uint32_t *indices, float *selected_scores, int *counts, void *stream);
H200Status h200_sparse_mqa_split_paged(
    const uint16_t *query, const uint8_t *page_pool, const H200PageGroup &pages,
    const uint32_t *indices, const int *count_per_row, int max_count,
    uint32_t page_tokens, uint32_t page_bytes, uint32_t token_bytes,
    uint32_t kv_offset, int mode_dcp2,
    float *output, float *max_logits, float *log_sum_exps,
    int rows, int heads, int dim, void *workspace, size_t workspace_bytes, void *stream);
}

namespace flash422b {

constexpr uint32_t kHidden = 5632;
constexpr uint32_t kVocab = 262144;
constexpr uint32_t kLocalVocab = kVocab / 2;
constexpr uint32_t kGdpLayers = 40;
constexpr uint32_t kSparseLayers = 12;
constexpr uint32_t kMoeLayers = 36;
constexpr uint32_t kBlocks = kGdpLayers + kSparseLayers;
constexpr uint32_t kExperts = 512;
constexpr uint32_t kTopk = 10;
constexpr uint32_t kAttentionTopk = 2048;
constexpr uint32_t kIndexerHeads = 8;
constexpr uint32_t kIndexerDim = 128;
constexpr uint32_t kIndexerRowBytes = 132;
constexpr uint32_t kFp8KvRowBytes = 528;
constexpr uint32_t kBf16KvRowBytes = 1024;
constexpr uint32_t kGdpHeads = 20;
constexpr uint32_t kGdpKeyDim = 128;
constexpr uint32_t kGdpValueDim = 64;
constexpr uint32_t kGdpQueryWidth = 2560;
constexpr uint32_t kGdpKeyWidth = 7680;
constexpr uint32_t kGdpValueWidth = 3840;
constexpr uint32_t kGdpOutputWidth = 1280;
constexpr uint32_t kGdpConvChannels = 14080;
constexpr uint32_t kSparseLocalHeads = 16;
constexpr uint32_t kSparseHeads = 32;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kVisionLayers = 30;
constexpr uint32_t kVisionHidden = 2048;
constexpr uint32_t kVisionLocalHidden = 1024;
constexpr uint32_t kVisionHeads = 8;
constexpr uint32_t kVisionHeadDim = 128;
constexpr uint32_t kVisionInter = 3072;
constexpr uint32_t kMaxPatches = 12100;
constexpr uint32_t kWorkspaceBytes = 256u * 1024u * 1024u;
constexpr uint32_t kPeerExchangeBytes = h200_peer::kExchangeBytes;
static_assert(kLocalVocab * sizeof(float) <= h200_peer::kHeaderOffset);
constexpr float kRoutedScale = 3.16f;
constexpr float kClampScale = 16.0f;
constexpr float kNormEps = 1e-5f;
constexpr float kIndexerEps = 1e-6f;

struct PageRef {
    uint64_t logical;
    uint64_t generation;
    uint32_t physical;
    uint32_t tokens;
};

struct BatchRow {
    uint64_t position;
    uint64_t logical_page;
    uint32_t physical;
    uint32_t within;
    uint32_t token;
    uint32_t sequence;
    uint32_t time;
    uint32_t owner;
};

struct alignas(16) StepState {
    uint32_t token;
    uint32_t position;
    uint32_t local_context;
    uint32_t page_ordinal;
    uint32_t physical;
    uint32_t within;
    uint32_t owner;
    uint32_t reserved;
};

struct E8m0Range {
    const uint8_t *ptr;
    uint64_t bytes;
};

struct ExpertDevicePtrs {
    const uint8_t *w1_data;
    const uint8_t *w1_scales;
    const uint8_t *w2_data;
    const uint8_t *w2_scales;
};

__device__ __forceinline__ float bf16_value(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

__device__ __forceinline__ uint16_t bf16_bits(float value) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float fp8_value(uint8_t value) {
    const uint32_t sign = static_cast<uint32_t>(value & 0x80u) << 24;
    const uint32_t exponent = (value >> 3) & 15u;
    const uint32_t mantissa = value & 7u;
    if (exponent == 0u) {
        const float magnitude = static_cast<float>(mantissa) * (1.0f / 512.0f);
        return __uint_as_float(sign | __float_as_uint(magnitude));
    }
    if (exponent == 15u && mantissa == 7u) {
        return __uint_as_float(sign | 0x7fffffffu);
    }
    const uint32_t bits = sign | ((exponent + 120u) << 23) | (mantissa << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float e8m0_value(uint8_t value) {
    if (value == 0u) {
        return __uint_as_float(0x00400000u);
    }
    return __uint_as_float(static_cast<uint32_t>(value) << 23);
}

__device__ __forceinline__ float e2m1_value(uint8_t value) {
    const uint32_t exponent = (value >> 1u) & 3u;
    const uint32_t mantissa = value & 1u;
    const float magnitude = exponent == 0u
        ? static_cast<float>(mantissa) * 0.5f
        : (1.0f + static_cast<float>(mantissa) * 0.5f) *
            static_cast<float>(1u << (exponent - 1u));
    return (value & 8u) ? -magnitude : magnitude;
}

__device__ __forceinline__ float sigmoid(float value) {
    if (value >= 0.0f) {
        return 1.0f / (1.0f + expf(-value));
    }
    const float exponential = expf(value);
    return exponential / (1.0f + exponential);
}

__device__ __forceinline__ float clamped_relu2(float value, float clamp_scale) {
    float clamped = clamp_scale * tanhf(value / clamp_scale);
    clamped = bf16_value(bf16_bits(clamped));
    if (!(clamped > 0.0f)) {
        return 0.0f;
    }
    return clamped * clamped;
}

__device__ __forceinline__ float read_scalar(const void *data, uint32_t dtype,
                                              const void *scales, size_t index) {
    if (dtype == FLASH422B_F32) {
        return static_cast<const float *>(data)[index];
    }
    if (dtype == FLASH422B_FP8_E4M3) {
        const float scale = scales ? static_cast<const float *>(scales)[0] : 1.0f;
        return fp8_value(static_cast<const uint8_t *>(data)[index]) * scale;
    }
    return bf16_value(static_cast<const uint16_t *>(data)[index]);
}

__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float block_sum(float value) {
    __shared__ float partial[32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    value = warp_sum(value);
    if (lane == 0u) {
        partial[warp] = value;
    }
    __syncthreads();
    if (warp == 0u) {
        value = lane < (blockDim.x >> 5) ? partial[lane] : 0.0f;
        value = warp_sum(value);
        if (lane == 0u) {
            partial[0] = value;
        }
    }
    __syncthreads();
    return partial[0];
}

__device__ __forceinline__ float flash422b_block_max(float value) {
    __shared__ float partial[32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    if (lane == 0u) {
        partial[warp] = value;
    }
    __syncthreads();
    if (warp == 0u) {
        value = lane < (blockDim.x >> 5) ? partial[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
        }
        if (lane == 0u) {
            partial[0] = value;
        }
    }
    __syncthreads();
    return partial[0];
}

__device__ __forceinline__ float block_max(float value) {
    __shared__ float partial[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    if (lane == 0u) {
        partial[warp] = value;
    }
    __syncthreads();
    if (warp == 0u) {
        value = lane < (blockDim.x >> 5) ? partial[lane] : -CUDART_INF_F;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
        }
        if (lane == 0u) {
            partial[0] = value;
        }
    }
    __syncthreads();
    return partial[0];
}

__global__ void validate_e8m0_ranges_kernel(const E8m0Range *ranges, size_t range_count,
                                            uint32_t *invalid_flag) {
    for (size_t idx = blockIdx.x; idx < range_count; idx += gridDim.x) {
        const uint8_t *ptr = ranges[idx].ptr;
        const uint64_t bytes = ranges[idx].bytes;
        uint32_t found = 0u;
        for (uint64_t offset = threadIdx.x; offset < bytes; offset += blockDim.x) {
            if (ptr[offset] == 0xffu) {
                found = 1u;
                break;
            }
        }
        if (found != 0u) {
            atomicOr(invalid_flag, 1u);
        }
    }
}

__global__ void convert_float_kernel(const void *input, uint32_t dtype, const void *scales,
                                     float *output, size_t count) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = read_scalar(input, dtype, scales, index);
    }
}

__global__ void convert_bf16_kernel(const float *input, uint16_t *output, size_t count,
                                    int pdl = 0) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = bf16_bits(input[index]);
    }
    if (pdl) {
        h200_pdl_trigger();
    }
}

__global__ void add_float_kernel(const float *left, const float *right, float *output,
                                 size_t count, float right_scale) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = left[index] + right[index] * right_scale;
    }
}

__global__ void flash422b_add2_float_kernel(float *dst, const float *a, const float *b,
                                            size_t count) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        dst[index] += a[index] + b[index];
    }
}

__global__ void rms_norm_bf16_kernel(const uint16_t *input, const void *weight,
                                     uint32_t dtype, const void *scales, uint16_t *output,
                                     int rows, int count, float epsilon) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const size_t offset = static_cast<size_t>(row) * count;
    float sum = 0.0f;
    for (int index = threadIdx.x; index < count; index += blockDim.x) {
        const float value = bf16_value(input[offset + index]);
        sum = fmaf(value, value, sum);
    }
    const float mean = block_sum(sum) / static_cast<float>(count);
    __shared__ float inverse;
    if (threadIdx.x == 0u) {
        inverse = 1.0f / sqrtf(mean + epsilon);
    }
    __syncthreads();
    for (int index = threadIdx.x; index < count; index += blockDim.x) {
        const float scale = read_scalar(weight, dtype, scales, index);
        output[offset + index] = bf16_bits(bf16_value(input[offset + index]) * inverse * scale);
    }
}

__global__ void rms_norm_float_kernel(const float *input, const void *weight,
                                      uint32_t dtype, const void *scales, uint16_t *output,
                                      int rows, int count, float epsilon) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const size_t offset = static_cast<size_t>(row) * count;
    float sum = 0.0f;
    for (int index = threadIdx.x; index < count; index += blockDim.x) {
        sum = fmaf(input[offset + index], input[offset + index], sum);
    }
    const float mean = block_sum(sum) / static_cast<float>(count);
    __shared__ float inverse;
    if (threadIdx.x == 0u) {
        inverse = 1.0f / sqrtf(mean + epsilon);
    }
    __syncthreads();
    for (int index = threadIdx.x; index < count; index += blockDim.x) {
        const float scale = read_scalar(weight, dtype, scales, index);
        output[offset + index] = bf16_bits(input[offset + index] * inverse * scale);
    }
}

__global__ void layer_norm_bf16_kernel(const uint16_t *input, const void *weight,
                                       const void *bias, uint16_t *output, int rows,
                                       int count, float epsilon) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const size_t offset = static_cast<size_t>(row) * count;
    float sum = 0.0f;
    for (int index = threadIdx.x; index < count; index += blockDim.x) {
        sum += bf16_value(input[offset + index]);
    }
    const float mean = block_sum(sum) / static_cast<float>(count);
    __shared__ float shared_mean;
    if (threadIdx.x == 0u) {
        shared_mean = mean;
    }
    __syncthreads();
    float variance = 0.0f;
    for (int index = threadIdx.x; index < count; index += blockDim.x) {
        const float difference = bf16_value(input[offset + index]) - shared_mean;
        variance = fmaf(difference, difference, variance);
    }
    variance = block_sum(variance) / static_cast<float>(count);
    __shared__ float inverse;
    if (threadIdx.x == 0u) {
        inverse = 1.0f / sqrtf(variance + epsilon);
    }
    __syncthreads();
    for (int index = threadIdx.x; index < count; index += blockDim.x) {
        const float value = (bf16_value(input[offset + index]) - shared_mean) * inverse;
        const float scale = read_scalar(weight, FLASH422B_BF16, nullptr, index);
        const float shift = read_scalar(bias, FLASH422B_BF16, nullptr, index);
        output[offset + index] = bf16_bits(value * scale + shift);
    }
}

__device__ __forceinline__ uint2 flash422b_pack_bf16x4(float x, float y, float z, float w) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(x, y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(z, w);
    return make_uint2(*reinterpret_cast<const uint32_t *>(&lo),
        *reinterpret_cast<const uint32_t *>(&hi));
}

__global__ void wide_read_kernel(const float *streams, const void *read_logits,
                                 const void *norm_weight, uint16_t *output, int hidden) {
    __shared__ float inverse;
    const float r0 = sigmoid(read_scalar(read_logits, FLASH422B_BF16, nullptr, 0));
    const float r1 = sigmoid(read_scalar(read_logits, FLASH422B_BF16, nullptr, 1));
    const float r2 = sigmoid(read_scalar(read_logits, FLASH422B_BF16, nullptr, 2));
    const int vec_count = hidden >> 2;
    const bool fast_vec = (hidden & 3) == 0 && vec_count <= 3 * static_cast<int>(blockDim.x) &&
        ((reinterpret_cast<uintptr_t>(streams) | reinterpret_cast<uintptr_t>(output)) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(norm_weight) & 7u) == 0;
    if (fast_vec) {
        const float4 *s0 = reinterpret_cast<const float4 *>(streams);
        const float4 *s1 = reinterpret_cast<const float4 *>(streams + hidden);
        const float4 *s2 = reinterpret_cast<const float4 *>(streams + 2 * hidden);
        const uint2 *nw = reinterpret_cast<const uint2 *>(norm_weight);
        uint2 *out = reinterpret_cast<uint2 *>(output);
        float4 reg[3];
        float sum = 0.0f;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = it * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            if (idx < vec_count) {
                const float4 a = s0[idx];
                const float4 b = s1[idx];
                const float4 c = s2[idx];
                const float4 m = make_float4(
                    fmaf(r2, c.x, fmaf(r1, b.x, r0 * a.x)),
                    fmaf(r2, c.y, fmaf(r1, b.y, r0 * a.y)),
                    fmaf(r2, c.z, fmaf(r1, b.z, r0 * a.z)),
                    fmaf(r2, c.w, fmaf(r1, b.w, r0 * a.w)));
                reg[it] = m;
                sum = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sum))));
            }
        }
        const float mean = block_sum(sum) / static_cast<float>(hidden);
        if (threadIdx.x == 0u) {
            inverse = 1.0f / sqrtf(mean + kNormEps);
        }
        __syncthreads();
        const float inv = inverse;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = it * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            if (idx < vec_count) {
                const uint2 w = nw[idx];
                const float4 m = reg[it];
                out[idx] = flash422b_pack_bf16x4(
                    m.x * inv * bf16_value(static_cast<uint16_t>(w.x & 0xffffu)),
                    m.y * inv * bf16_value(static_cast<uint16_t>(w.x >> 16u)),
                    m.z * inv * bf16_value(static_cast<uint16_t>(w.y & 0xffffu)),
                    m.w * inv * bf16_value(static_cast<uint16_t>(w.y >> 16u)));
            }
        }
        return;
    }
    float sum = 0.0f;
    for (int current = threadIdx.x; current < hidden; current += blockDim.x) {
        const float mixed = fmaf(r2, streams[2 * hidden + current],
            fmaf(r1, streams[hidden + current], r0 * streams[current]));
        sum = fmaf(mixed, mixed, sum);
    }
    const float mean = block_sum(sum) / static_cast<float>(hidden);
    if (threadIdx.x == 0u) {
        inverse = 1.0f / sqrtf(mean + kNormEps);
    }
    __syncthreads();
    const float inv = inverse;
    for (int current = threadIdx.x; current < hidden; current += blockDim.x) {
        const float mixed = fmaf(r2, streams[2 * hidden + current],
            fmaf(r1, streams[hidden + current], r0 * streams[current]));
        const float scale = read_scalar(norm_weight, FLASH422B_BF16, nullptr, current);
        output[current] = bf16_bits(mixed * inv * scale);
    }
}

__global__ void flash422b_wide_read_rows_kernel(const float *streams,
                                                const void *read_logits,
                                                const void *norm_weight,
                                                uint16_t *output, int rows, int hidden) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    __shared__ float inverse;
    const float r0 = sigmoid(read_scalar(read_logits, FLASH422B_BF16, nullptr, 0));
    const float r1 = sigmoid(read_scalar(read_logits, FLASH422B_BF16, nullptr, 1));
    const float r2 = sigmoid(read_scalar(read_logits, FLASH422B_BF16, nullptr, 2));
    const int vec_count = hidden >> 2;
    const bool fast_vec = (hidden & 3) == 0 && vec_count <= 3 * static_cast<int>(blockDim.x) &&
        ((reinterpret_cast<uintptr_t>(streams) | reinterpret_cast<uintptr_t>(output)) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(norm_weight) & 7u) == 0;
    if (fast_vec) {
        const float4 *s0 = reinterpret_cast<const float4 *>(streams + static_cast<size_t>(row) * hidden);
        const float4 *s1 = reinterpret_cast<const float4 *>(
            streams + (static_cast<size_t>(rows) + row) * hidden);
        const float4 *s2 = reinterpret_cast<const float4 *>(
            streams + (static_cast<size_t>(2 * rows) + row) * hidden);
        const uint2 *nw = reinterpret_cast<const uint2 *>(norm_weight);
        uint2 *out = reinterpret_cast<uint2 *>(output + static_cast<size_t>(row) * hidden);
        float4 reg[3];
        float sum = 0.0f;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = it * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            if (idx < vec_count) {
                const float4 a = s0[idx];
                const float4 b = s1[idx];
                const float4 c = s2[idx];
                const float4 m = make_float4(
                    fmaf(r2, c.x, fmaf(r1, b.x, r0 * a.x)),
                    fmaf(r2, c.y, fmaf(r1, b.y, r0 * a.y)),
                    fmaf(r2, c.z, fmaf(r1, b.z, r0 * a.z)),
                    fmaf(r2, c.w, fmaf(r1, b.w, r0 * a.w)));
                reg[it] = m;
                sum = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sum))));
            }
        }
        const float mean = block_sum(sum) / static_cast<float>(hidden);
        if (threadIdx.x == 0u) {
            inverse = 1.0f / sqrtf(mean + kNormEps);
        }
        __syncthreads();
        const float inv = inverse;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = it * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            if (idx < vec_count) {
                const uint2 w = nw[idx];
                const float4 m = reg[it];
                out[idx] = flash422b_pack_bf16x4(
                    m.x * inv * bf16_value(static_cast<uint16_t>(w.x & 0xffffu)),
                    m.y * inv * bf16_value(static_cast<uint16_t>(w.x >> 16u)),
                    m.z * inv * bf16_value(static_cast<uint16_t>(w.y & 0xffffu)),
                    m.w * inv * bf16_value(static_cast<uint16_t>(w.y >> 16u)));
            }
        }
        return;
    }
    float sum = 0.0f;
    for (int current = threadIdx.x; current < hidden; current += blockDim.x) {
        const float v0 = streams[static_cast<size_t>(row) * hidden + current];
        const float v1 = streams[(static_cast<size_t>(rows) + row) * hidden + current];
        const float v2 = streams[(static_cast<size_t>(2 * rows) + row) * hidden + current];
        const float mixed = fmaf(r2, v2, fmaf(r1, v1, r0 * v0));
        sum = fmaf(mixed, mixed, sum);
    }
    const float mean = block_sum(sum) / static_cast<float>(hidden);
    if (threadIdx.x == 0u) {
        inverse = 1.0f / sqrtf(mean + kNormEps);
    }
    __syncthreads();
    const float inv = inverse;
    for (int current = threadIdx.x; current < hidden; current += blockDim.x) {
        const float v0 = streams[static_cast<size_t>(row) * hidden + current];
        const float v1 = streams[(static_cast<size_t>(rows) + row) * hidden + current];
        const float v2 = streams[(static_cast<size_t>(2 * rows) + row) * hidden + current];
        const float mixed = fmaf(r2, v2, fmaf(r1, v1, r0 * v0));
        const float scale = read_scalar(norm_weight, FLASH422B_BF16, nullptr, current);
        output[static_cast<size_t>(row) * hidden + current] =
            bf16_bits(mixed * inv * scale);
    }
}

__device__ __forceinline__ void wide_done(int pdl) {
    if (pdl) {
        __syncthreads();
        if (threadIdx.x == 0u) h200_pdl_trigger();
    }
}

template<bool Early, bool Plain = false>
__global__ void __launch_bounds__(512, Early ? 1 : 2) flash422b_wide_write_read_rows_kernel(
        float *streams, const float *update, const float *extra,
        const void *write_logits, const void *retention_logits,
        const void *read_logits, const void *norm_weight, uint16_t *output,
        const void *shortcut_read_logits, const void *shortcut_norm_weight,
        uint16_t *shortcut_output, int rows, int pdl) {
    if constexpr (Plain) {
        extra = nullptr;
        shortcut_output = nullptr;
        shortcut_norm_weight = nullptr;
        shortcut_read_logits = nullptr;
    }
    static_assert(kHidden == 5632 && kHidden % 4u == 0u);
    constexpr int hidden = kHidden;
    const uint32_t lane = threadIdx.x & 31u;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    __shared__ float inverse;
    __shared__ float sc_inverse;
    const void *values = lane < 3u ? write_logits : lane < 6u ? retention_logits :
        lane < 9u || !shortcut_output ? read_logits : shortcut_read_logits;
    const float logit = read_scalar(values, FLASH422B_BF16, nullptr, lane % 3u);
    const float gate = sigmoid(lane >= 3u && lane < 6u ? -logit : logit);
    const float write0 = 2.0f * __shfl_sync(0xffffffffu, gate, 0);
    const float write1 = 2.0f * __shfl_sync(0xffffffffu, gate, 1);
    const float write2 = 2.0f * __shfl_sync(0xffffffffu, gate, 2);
    const float ret0 = 1.0f - 0.1f * __shfl_sync(0xffffffffu, gate, 3);
    const float ret1 = 1.0f - 0.1f * __shfl_sync(0xffffffffu, gate, 4);
    const float ret2 = 1.0f - 0.1f * __shfl_sync(0xffffffffu, gate, 5);
    const float read0 = __shfl_sync(0xffffffffu, gate, 6);
    const float read1 = __shfl_sync(0xffffffffu, gate, 7);
    const float read2 = __shfl_sync(0xffffffffu, gate, 8);
    const float sc0 = __shfl_sync(0xffffffffu, gate, 9);
    const float sc1 = __shfl_sync(0xffffffffu, gate, 10);
    const float sc2 = __shfl_sync(0xffffffffu, gate, 11);
    const size_t row_off = static_cast<size_t>(row) * hidden;
    const int vec_count = hidden >> 2;
    const bool fast_vec =
        ((reinterpret_cast<uintptr_t>(streams) | reinterpret_cast<uintptr_t>(update) |
          reinterpret_cast<uintptr_t>(extra) | reinterpret_cast<uintptr_t>(output) |
          reinterpret_cast<uintptr_t>(shortcut_output)) & 15u) == 0 &&
        ((reinterpret_cast<uintptr_t>(norm_weight) |
          reinterpret_cast<uintptr_t>(shortcut_norm_weight)) & 7u) == 0;
    if (fast_vec) {
        float4 *s0 = reinterpret_cast<float4 *>(streams + row_off);
        float4 *s1 = reinterpret_cast<float4 *>(streams + (static_cast<size_t>(rows) + row) * hidden);
        float4 *s2 = reinterpret_cast<float4 *>(streams + (static_cast<size_t>(2 * rows) + row) * hidden);
        const float4 *upd = reinterpret_cast<const float4 *>(update + row_off);
        const float4 *ext = extra ? reinterpret_cast<const float4 *>(extra + row_off) : nullptr;
        const uint2 *nw = reinterpret_cast<const uint2 *>(norm_weight);
        uint2 *out = reinterpret_cast<uint2 *>(output + row_off);
        const uint2 *sc_nw = reinterpret_cast<const uint2 *>(shortcut_norm_weight);
        uint2 *sc_out = shortcut_output ? reinterpret_cast<uint2 *>(shortcut_output + row_off) : nullptr;
        uint2 early[3], early_sc[3];
        float4 reg[3];
        float4 sc_reg[3];
        float sum = 0.0f;
        float sc_sum = 0.0f;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = it * 512 + static_cast<int>(threadIdx.x);
            if (idx < vec_count) {
                if constexpr (Early) {
                    early[it] = nw[idx];
                    if (sc_out) early_sc[it] = sc_nw[idx];
                }
                const float4 u = upd[idx];
                const float4 d = ext
                    ? make_float4(u.x + ext[idx].x, u.y + ext[idx].y,
                        u.z + ext[idx].z, u.w + ext[idx].w)
                    : u;
                const float4 p0 = s0[idx];
                const float4 p1 = s1[idx];
                const float4 p2 = s2[idx];
                const float4 v0 = make_float4(
                    fmaf(d.x, write0, p0.x * ret0), fmaf(d.y, write0, p0.y * ret0),
                    fmaf(d.z, write0, p0.z * ret0), fmaf(d.w, write0, p0.w * ret0));
                const float4 v1 = make_float4(
                    fmaf(d.x, write1, p1.x * ret1), fmaf(d.y, write1, p1.y * ret1),
                    fmaf(d.z, write1, p1.z * ret1), fmaf(d.w, write1, p1.w * ret1));
                const float4 v2 = make_float4(
                    fmaf(d.x, write2, p2.x * ret2), fmaf(d.y, write2, p2.y * ret2),
                    fmaf(d.z, write2, p2.z * ret2), fmaf(d.w, write2, p2.w * ret2));
                s0[idx] = v0;
                s1[idx] = v1;
                s2[idx] = v2;
                const float4 m = make_float4(
                    fmaf(read2, v2.x, fmaf(read1, v1.x, read0 * v0.x)),
                    fmaf(read2, v2.y, fmaf(read1, v1.y, read0 * v0.y)),
                    fmaf(read2, v2.z, fmaf(read1, v1.z, read0 * v0.z)),
                    fmaf(read2, v2.w, fmaf(read1, v1.w, read0 * v0.w)));
                reg[it] = m;
                sum = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sum))));
                if (sc_out) {
                    const float4 sm = make_float4(
                        fmaf(sc2, v2.x, fmaf(sc1, v1.x, sc0 * v0.x)),
                        fmaf(sc2, v2.y, fmaf(sc1, v1.y, sc0 * v0.y)),
                        fmaf(sc2, v2.z, fmaf(sc1, v1.z, sc0 * v0.z)),
                        fmaf(sc2, v2.w, fmaf(sc1, v1.w, sc0 * v0.w)));
                    sc_reg[it] = sm;
                    sc_sum = fmaf(sm.x, sm.x, fmaf(sm.y, sm.y,
                        fmaf(sm.z, sm.z, fmaf(sm.w, sm.w, sc_sum))));
                }
            }
        }
        __shared__ float2 partial[16];
        const uint32_t warp = threadIdx.x >> 5;
        const float primary = warp_sum(sum);
        const float secondary = sc_out ? warp_sum(sc_sum) : 0.0f;
        if (lane == 0u) partial[warp] = make_float2(primary, secondary);
        __syncthreads();
        if (warp == 0u) {
            const float2 pair = lane < 16u ? partial[lane] : make_float2(0.0f, 0.0f);
            const float mean = warp_sum(pair.x) / static_cast<float>(hidden);
            const float sc_mean = sc_out ? warp_sum(pair.y) / static_cast<float>(hidden) : 0.0f;
            if (lane == 0u) {
                inverse = 1.0f / sqrtf(mean + kNormEps);
                if (sc_out) sc_inverse = 1.0f / sqrtf(sc_mean + kNormEps);
            }
        }
        __syncthreads();
        const float inv = inverse;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = it * 512 + static_cast<int>(threadIdx.x);
            if (idx < vec_count) {
                const uint2 w = Early ? early[it] : nw[idx];
                const float4 m = reg[it];
                out[idx] = flash422b_pack_bf16x4(
                    m.x * inv * bf16_value(static_cast<uint16_t>(w.x & 0xffffu)),
                    m.y * inv * bf16_value(static_cast<uint16_t>(w.x >> 16u)),
                    m.z * inv * bf16_value(static_cast<uint16_t>(w.y & 0xffffu)),
                    m.w * inv * bf16_value(static_cast<uint16_t>(w.y >> 16u)));
            }
        }
        if (sc_out) {
            const float sc_inv = sc_inverse;
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                const int idx = it * 512 + static_cast<int>(threadIdx.x);
                if (idx < vec_count) {
                    const uint2 w = Early ? early_sc[it] : sc_nw[idx];
                    const float4 sm = sc_reg[it];
                    sc_out[idx] = flash422b_pack_bf16x4(
                        sm.x * sc_inv * bf16_value(static_cast<uint16_t>(w.x & 0xffffu)),
                        sm.y * sc_inv * bf16_value(static_cast<uint16_t>(w.x >> 16u)),
                        sm.z * sc_inv * bf16_value(static_cast<uint16_t>(w.y & 0xffffu)),
                        sm.w * sc_inv * bf16_value(static_cast<uint16_t>(w.y >> 16u)));
                }
            }
        }
        if constexpr (Early) wide_done(pdl);
        return;
    }
    float *t0 = streams + row_off;
    float *t1 = streams + (static_cast<size_t>(rows) + row) * hidden;
    float *t2 = streams + (static_cast<size_t>(2 * rows) + row) * hidden;
    const float *upd = update + row_off;
    const float *ext = extra ? extra + row_off : nullptr;
    float sum = 0.0f;
    float sc_sum = 0.0f;
    for (int current = static_cast<int>(threadIdx.x); current < hidden;
         current += static_cast<int>(blockDim.x)) {
        const float delta = ext ? (upd[current] + ext[current]) : upd[current];
        const float v0 = fmaf(delta, write0, t0[current] * ret0);
        const float v1 = fmaf(delta, write1, t1[current] * ret1);
        const float v2 = fmaf(delta, write2, t2[current] * ret2);
        t0[current] = v0;
        t1[current] = v1;
        t2[current] = v2;
        const float m = fmaf(read2, v2, fmaf(read1, v1, read0 * v0));
        sum = fmaf(m, m, sum);
        if (shortcut_output) {
            const float sm = fmaf(sc2, v2, fmaf(sc1, v1, sc0 * v0));
            sc_sum = fmaf(sm, sm, sc_sum);
        }
    }
    const float mean = block_sum(sum) / static_cast<float>(hidden);
    if (threadIdx.x == 0u) {
        inverse = 1.0f / sqrtf(mean + kNormEps);
    }
    __syncthreads();
    const float inv = inverse;
    uint16_t *out = output + row_off;
    for (int current = static_cast<int>(threadIdx.x); current < hidden;
         current += static_cast<int>(blockDim.x)) {
        const float m = fmaf(read2, t2[current], fmaf(read1, t1[current], read0 * t0[current]));
        const float w = read_scalar(norm_weight, FLASH422B_BF16, nullptr, current);
        out[current] = bf16_bits(m * inv * w);
    }
    if (shortcut_output) {
        const float sc_mean = block_sum(sc_sum) / static_cast<float>(hidden);
        if (threadIdx.x == 0u) {
            sc_inverse = 1.0f / sqrtf(sc_mean + kNormEps);
        }
        __syncthreads();
        const float sc_inv = sc_inverse;
        uint16_t *sc_out = shortcut_output + row_off;
        for (int current = static_cast<int>(threadIdx.x); current < hidden;
             current += static_cast<int>(blockDim.x)) {
            const float sm = fmaf(sc2, t2[current], fmaf(sc1, t1[current], sc0 * t0[current]));
            const float w = read_scalar(shortcut_norm_weight, FLASH422B_BF16, nullptr, current);
            sc_out[current] = bf16_bits(sm * sc_inv * w);
        }
    }
    if constexpr (Early) wide_done(pdl);
}

__global__ void residual_init_kernel(const float *embedding, float *streams, int hidden) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < hidden) {
        for (int stream = 0; stream < 3; ++stream) {
            streams[stream * hidden + index] = embedding[index];
        }
    }
}

__global__ void flash422b_residual_init_rows_kernel(const float *embedding, float *streams,
                                                    int rows, int hidden) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    const int stream = blockIdx.z;
    if (row >= rows || stream >= 3 || index >= hidden) {
        return;
    }
    streams[(static_cast<size_t>(stream) * rows + row) * hidden + index] =
        embedding[static_cast<size_t>(row) * hidden + index];
}

__global__ void flash422b_embedding_rows_kernel(const uint16_t *table,
        const BatchRow *rows, float *output, int row_count, int local_vocab, int hidden,
        int rank, StepState *steps, uint32_t page_tokens, bool split) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    const int width = hidden / 4;
    if (row >= row_count || index >= width) return;
    if (index == 0) {
        const uint32_t position = static_cast<uint32_t>(rows[row].position);
        const uint32_t context = split ? (position + 2u - rank) / 2u : position + 1u;
        steps[row] = {0u, position, context, position / page_tokens,
            rows[row].physical, rows[row].within, rows[row].owner, 0u};
    }
    const uint32_t local = rows[row].token - static_cast<uint32_t>(rank * local_vocab);
    uint4 result{};
    if (local < static_cast<uint32_t>(local_vocab)) {
        const uint2 words = reinterpret_cast<const uint2 *>(table)[static_cast<size_t>(local) * width + index];
        result = {words.x << 16, words.x & 0xffff0000u, words.y << 16, words.y & 0xffff0000u};
    }
    reinterpret_cast<uint4 *>(output)[static_cast<size_t>(row) * width + index] = result;
}

__global__ void flash422b_embedding_override_rows_kernel(
        float *output, const uint32_t *positions, const uint16_t *values,
        size_t count, size_t base, int rows, int hidden) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t override_index = blockIdx.y;
    if (override_index >= count || index >= hidden) {
        return;
    }
    const size_t position = positions[override_index];
    if (position < base || position >= base + static_cast<size_t>(rows)) {
        return;
    }
    const size_t row = position - base;
    output[row * hidden + index] = bf16_value(values[override_index * hidden + index]);
}

__global__ void embedding_shard_kernel(const uint16_t *table, const uint32_t *token_ptr,
                                       float *output, int rank, int local_vocab, int hidden) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= hidden) {
        return;
    }
    const uint32_t token = *token_ptr;
    const uint32_t owner = token / static_cast<uint32_t>(local_vocab);
    float value = 0.0f;
    if (owner == static_cast<uint32_t>(rank) && token < static_cast<uint32_t>(local_vocab * 2)) {
        const uint32_t local = token - static_cast<uint32_t>(rank * local_vocab);
        value = bf16_value(table[static_cast<size_t>(local) * hidden + index]);
    }
    output[index] = value;
}

__device__ __forceinline__ uint16_t flash422b_pack_fp8x2_safe(
        float x, float y, float scale) {
    if (scale >= 1e-30f) {
        return h200_f32x2_to_fp8x2(x, y, 1.0f / scale);
    }
    if (scale > 0.0f) {
        return h200_f32x2_to_fp8x2(x / scale, y / scale, 1.0f);
    }
    return 0u;
}

__device__ __forceinline__ uint32_t kv_row_bytes(uint32_t dtype) {
    return dtype == FLASH422B_BF16 ? kBf16KvRowBytes : kFp8KvRowBytes;
}

__device__ __forceinline__ uint32_t kv_offset(uint32_t layer, uint32_t dtype) {
    return layer * kv_row_bytes(dtype);
}

__device__ __forceinline__ uint32_t indexer_offset(uint32_t layer, uint32_t dtype) {
    return 12u * kv_row_bytes(dtype) + layer * kIndexerRowBytes;
}

__device__ __forceinline__ uint32_t draft_kv_offset(uint32_t dtype) {
    return 12u * kv_row_bytes(dtype) + 12u * kIndexerRowBytes;
}

__device__ __forceinline__ uint32_t draft_indexer_offset(uint32_t dtype, uint32_t draft_dtype) {
    return draft_kv_offset(dtype) + kv_row_bytes(draft_dtype);
}

__global__ void flash422b_fill_topk_counts_batch_kernel(const StepState *steps, int *counts,
                                                        int rows, uint32_t cap) {
    for (int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         row < rows; row += static_cast<int>(gridDim.x * blockDim.x)) {
        const uint32_t ctx = steps[row].local_context;
        counts[row] = static_cast<int>(ctx < cap ? ctx : cap);
    }
}

__global__ void flash422b_copy_topk_contexts_kernel(const StepState *steps,
                                                      uint32_t *contexts, int rows) {
    for (int row = static_cast<int>(threadIdx.x); row < rows; row += static_cast<int>(blockDim.x)) {
        contexts[row] = steps[row].local_context;
    }
}

__global__ void flash422b_bump_page_tokens_step_kernel(const StepState *step, PageRef *pages) {
    if (blockIdx.x == 0u && threadIdx.x == 0u && step->owner != 0u) {
        PageRef &ref = pages[step->page_ordinal];
        const uint32_t next_tokens = step->within + 1u;
        if (next_tokens > ref.tokens) {
            ref.tokens = next_tokens;
        }
    }
}

__device__ __forceinline__ uint32_t sparse_pack_warp(float4 x, float *scale_out) {
    const float a = fmaxf(fabsf(x.x), fabsf(x.y));
    const float b = fmaxf(fabsf(x.z), fabsf(x.w));
    const float local = fmaxf(0.0f, fmaxf(a, b));
    const float peak = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(local)));
    const float scale = peak > 0.0f ? exp2f(ceilf(log2f(peak / 448.0f))) : 0.0f;
    if ((threadIdx.x & 31u) == 0u) *scale_out = scale;
    return static_cast<uint32_t>(flash422b_pack_fp8x2_safe(x.x, x.y, scale)) |
        (static_cast<uint32_t>(flash422b_pack_fp8x2_safe(x.z, x.w, scale)) << 16);
}

__device__ __forceinline__ float sparse_sum_128(const float (&values)[4]) {
    float sum[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] = warp_sum(values[i]);
    return __shfl_sync(0xffffffffu, (sum[0] + sum[2]) + (sum[1] + sum[3]), 0);
}

__device__ __forceinline__ void sparse_store_key(const float *key, const uint16_t *weight,
                                                  const uint16_t *bias, uint8_t *dst) {
    const int lane = threadIdx.x & 31u;
    float x[4], square[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = __fadd_rn(0.0f, key[lane + i * 32]);
    const float mean = sparse_sum_128(x) * (1.0f / 128.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] -= mean;
        square[i] = fmaf(x[i], x[i], 0.0f);
    }
    const float variance = sparse_sum_128(square) * (1.0f / 128.0f);
    const float inv = 1.0f / sqrtf(variance + kIndexerEps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        x[i] = fmaf(x[i] * inv, bf16_value(weight[d]), bf16_value(bias[d]));
    }
    const uint32_t word = sparse_pack_warp(make_float4(x[0], x[1], x[2], x[3]),
        reinterpret_cast<float *>(dst + 128));
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane + i * 32] = static_cast<uint8_t>(word >> (i * 8));
}

template<class Row>
__global__ void store_sparse_rows_kernel(
        const Row *items, PageRef *pages, uint8_t *pool, const float *key, const float *value,
        const float *indexer_key, const uint16_t *weight, const uint16_t *bias,
        const float *query, uint8_t *query_fp8, float *query_scales,
        uint32_t page_bytes, uint32_t token_bytes, uint32_t kv_dtype, uint32_t draft_dtype,
        bool draft, uint32_t layer) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31u;
    if (warp >= 5) {
        const int head = row * 8 + warp - 5;
        const float4 x = h200_load_f4(query + head * 128 + lane * 4);
        reinterpret_cast<uint32_t *>(query_fp8)[head * 32 + lane] = sparse_pack_warp(x, query_scales + head);
        return;
    }
    const Row &item = items[row];
    if (!item.owner) return;
    uint8_t *dst = pool + static_cast<size_t>(item.physical) * page_bytes +
        static_cast<size_t>(item.within) * token_bytes;
    if (warp == 4) {
        const uint32_t offset = draft ? draft_indexer_offset(kv_dtype, draft_dtype)
            : indexer_offset(layer, kv_dtype);
        sparse_store_key(indexer_key + row * 128, weight, bias, dst + offset);
        return;
    }
    dst += draft ? draft_kv_offset(kv_dtype) : kv_offset(layer, kv_dtype);
    const float *source = warp < 2 ? key : value;
    const float4 x = h200_load_f4(source + row * 256 + (warp & 1) * 128 + lane * 4);
    if ((draft ? draft_dtype : kv_dtype) == FLASH422B_BF16) {
        const uint2 pair = flash422b_pack_bf16x4(x.x, x.y, x.z, x.w);
        auto *out = reinterpret_cast<uint32_t *>(dst) + warp * 64 + lane * 2;
        out[0] = pair.x;
        out[1] = pair.y;
    } else {
        auto *scales = reinterpret_cast<float *>(dst + 512);
        reinterpret_cast<uint32_t *>(dst)[warp * 32 + lane] = sparse_pack_warp(x, scales + warp);
    }
    if constexpr (std::is_same_v<Row, StepState>) {
        if (pages && !warp && !lane) {
            PageRef &page = pages[item.page_ordinal];
            page.tokens = max(page.tokens, item.within + 1u);
        }
    }
}

template<class Row>
inline void store_sparse_rows(
        const Row *items, PageRef *pages, uint8_t *pool, const float *key, const float *value,
        const float *indexer_key, const void *weight, const void *bias,
        const float *query, uint8_t *query_fp8, float *query_scales,
        int rows, uint32_t page_bytes, uint32_t token_bytes, uint32_t kv_dtype, uint32_t draft_dtype,
        bool draft, uint32_t layer, cudaStream_t stream) {
    const int warps = query ? 13 : 5;
    store_sparse_rows_kernel<<<rows, 32 * warps, 0, stream>>>(
        items, pages, pool, key, value, indexer_key, static_cast<const uint16_t *>(weight),
        static_cast<const uint16_t *>(bias), query, query_fp8, query_scales, page_bytes,
        token_bytes, kv_dtype, draft_dtype, draft, layer);
}

__global__ void select_heads_kernel(const float *input, float *output, int rank,
                                    int local_heads, int dim) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = local_heads * dim;
    if (index < count) {
        const int head = index / dim;
        const int column = index - head * dim;
        output[index] = input[(rank * local_heads + head) * dim + column];
    }
}

__global__ void add_bf16_float_kernel(const uint16_t *residual, const float *update,
                                      uint16_t *output, size_t count) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = bf16_bits(bf16_value(residual[index]) + update[index]);
    }
}

__global__ void silu_mul_kernel(const float *gate, const float *up, uint16_t *output,
                                size_t count) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = bf16_bits(gate[index] * sigmoid(gate[index]) * up[index]);
    }
}

__global__ void gelu_kernel(float *values, size_t count) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        const float value = values[index];
        const float cube = value * value * value;
        values[index] = 0.5f * value * (1.0f + tanhf(0.7978845608f * (value + 0.044715f * cube)));
    }
}

__device__ __forceinline__ float flash422b_fp8_weight_scale(
        const float *weight_scales, uint32_t scale_mode,
        int row, int col, int full_k) {
    if (scale_mode == FLASH422B_FP8_SCALE_BLK128X128) {
        const int col_blocks = (full_k + 127) / 128;
        return weight_scales[static_cast<size_t>(row / 128) * col_blocks + (col / 128)];
    }
    if (scale_mode == FLASH422B_FP8_SCALE_BLK32K) {
        const int col_blocks = (full_k + 31) / 32;
        return weight_scales[static_cast<size_t>(row) * col_blocks + (col / 32)];
    }
    return weight_scales[row];
}

__global__ void tiled_gemm_kernel(const uint16_t *weights, const uint16_t *input, float *output,
                                  int m, int n, int k, int full_k, int column_offset) {
    constexpr int kTile = 16;
    __shared__ float s_a[kTile][kTile];
    __shared__ float s_b[kTile][kTile];
    const int ty = threadIdx.y;
    const int tx = threadIdx.x;
    const int row = blockIdx.y * kTile + ty;
    const int col = blockIdx.x * kTile + tx;
    float sum = 0.0f;
    for (int base = 0; base < k; base += kTile) {
        const int a_col = base + tx;
        const int b_k = base + ty;
        if (row < m && a_col < k) {
            s_a[ty][tx] = bf16_value(input[static_cast<size_t>(row) * k + a_col]);
        } else {
            s_a[ty][tx] = 0.0f;
        }
        const int w_col = blockIdx.x * kTile + tx;
        if (w_col < n && b_k < k) {
            const size_t w_idx = static_cast<size_t>(w_col) * full_k + column_offset + b_k;
            s_b[ty][tx] = bf16_value(weights[w_idx]);
        } else {
            s_b[ty][tx] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int inner = 0; inner < kTile; ++inner) {
            sum = fmaf(s_a[ty][inner], s_b[inner][tx], sum);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        output[static_cast<size_t>(row) * n + col] = sum;
    }
}

__device__ __forceinline__ void flash422b_words(uint4 value, uint32_t *words) {
    words[0] = value.x;
    words[1] = value.y;
    words[2] = value.z;
    words[3] = value.w;
}

__device__ __forceinline__ void flash422b_accumulate_bf16_16(
        uint4 weight0, uint4 weight1, uint4 input0, uint4 input1, float &sum) {
    uint32_t weights[8];
    uint32_t inputs[8];
    flash422b_words(weight0, weights);
    flash422b_words(weight1, weights + 4);
    flash422b_words(input0, inputs);
    flash422b_words(input1, inputs + 4);
    #pragma unroll
    for (int index = 0; index < 8; ++index) {
        sum = fmaf(bf16_value(weights[index] & 0xffffu),
            bf16_value(inputs[index] & 0xffffu), sum);
        sum = fmaf(bf16_value(weights[index] >> 16u),
            bf16_value(inputs[index] >> 16u), sum);
    }
}

__global__ void flash422b_quantize_rows_kernel(const uint16_t *input, uint8_t *output,
                                               float *scales, int rows, int k, int pdl = 0) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    if (pdl) {
        h200_pdl_wait();
    }
    const uint16_t *source = input + static_cast<size_t>(row) * k;
    uint8_t *destination = output + static_cast<size_t>(row) * k;
    const bool fast_vec = (k & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(source) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(destination) & 7u) == 0;
    float amax = 0.0f;
    if (fast_vec) {
        const int vecs = k >> 3;
        const uint4 *src4 = reinterpret_cast<const uint4 *>(source);
        for (int v = threadIdx.x; v < vecs; v += blockDim.x) {
            const uint4 w = src4[v];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.w));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                fmaxf(fabsf(f1.x), fabsf(f1.y))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)),
                fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
    } else {
        for (int index = threadIdx.x; index < k; index += blockDim.x) {
            amax = fmaxf(amax, fabsf(bf16_value(source[index])));
        }
    }
    amax = flash422b_block_max(amax);
    __shared__ float scale;
    __shared__ float inv_scale;
    if (threadIdx.x == 0u) {
        scale = amax > 0.0f ? exp2f(ceilf(log2f(amax / 448.0f))) : 0.0f;
        inv_scale = scale >= 1e-30f ? (1.0f / scale) : 0.0f;
        scales[row] = scale;
    }
    __syncthreads();
    if (fast_vec && (scale == 0.0f || scale >= 1e-30f)) {
        const int vecs = k >> 3;
        const uint4 *src4 = reinterpret_cast<const uint4 *>(source);
        uint2 *dst2 = reinterpret_cast<uint2 *>(destination);
        const float inv = inv_scale;
        for (int v = threadIdx.x; v < vecs; v += blockDim.x) {
            const uint4 w = src4[v];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w.w));
            const uint32_t lo = static_cast<uint32_t>(h200_f32x2_to_fp8x2(f0.x, f0.y, inv)) |
                (static_cast<uint32_t>(h200_f32x2_to_fp8x2(f1.x, f1.y, inv)) << 16u);
            const uint32_t hi = static_cast<uint32_t>(h200_f32x2_to_fp8x2(f2.x, f2.y, inv)) |
                (static_cast<uint32_t>(h200_f32x2_to_fp8x2(f3.x, f3.y, inv)) << 16u);
            dst2[v] = make_uint2(lo, hi);
        }
        if (pdl) {
            __syncthreads();
            if (threadIdx.x == 0u) {
                h200_pdl_trigger();
            }
        }
        return;
    }
    for (int index = threadIdx.x * 2; index < k; index += blockDim.x * 2) {
        const float x = bf16_value(source[index]);
        const float y = index + 1 < k ? bf16_value(source[index + 1]) : 0.0f;
        const uint16_t packed = flash422b_pack_fp8x2_safe(x, y, scale);
        if (index + 1 < k) {
            *reinterpret_cast<uint16_t *>(destination + index) = packed;
        } else {
            destination[index] = static_cast<uint8_t>(packed & 0xffu);
        }
    }
    if (pdl) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            h200_pdl_trigger();
        }
    }
}

__global__ void flash422b_dense_gemv_kernel(const uint16_t *weights, const uint16_t *input,
                                            float *output, int m, int n, int k,
                                            int full_k, int column_offset) {
    const int column = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= m || column >= n) {
        return;
    }
    const uint16_t *weight_row = weights + static_cast<size_t>(column) * full_k + column_offset;
    const uint16_t *input_row = input + static_cast<size_t>(row) * k;
    float sum = 0.0f;
    const bool vectorized = (k & 15) == 0 && (full_k & 15) == 0 &&
        (column_offset & 15) == 0 &&
        reinterpret_cast<uintptr_t>(weight_row) % 16u == 0 &&
        reinterpret_cast<uintptr_t>(input_row) % 16u == 0;
    if (vectorized) {
        for (int index = threadIdx.x * 16; index < k; index += blockDim.x * 16) {
            const uint4 input0 = *reinterpret_cast<const uint4 *>(input_row + index);
            const uint4 input1 = *reinterpret_cast<const uint4 *>(input_row + index + 8);
            const uint4 weight0 = *reinterpret_cast<const uint4 *>(weight_row + index);
            const uint4 weight1 = *reinterpret_cast<const uint4 *>(weight_row + index + 8);
            flash422b_accumulate_bf16_16(weight0, weight1, input0, input1, sum);
        }
    } else {
        for (int index = threadIdx.x; index < k; index += blockDim.x) {
            sum = fmaf(bf16_value(input_row[index]), bf16_value(weight_row[index]), sum);
        }
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0u) {
        output[static_cast<size_t>(row) * n + column] = sum;
    }
}

__device__ __forceinline__ float flash422b_dot_fp8_u4_fast(uint4 weight, uint4 input) {
    float2 w0 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(weight.x & 0xffffu));
    float2 a0 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(input.x & 0xffffu));
    float sum = fmaf(w0.x, a0.x, w0.y * a0.y);
    float2 w1 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(weight.x >> 16u));
    float2 a1 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(input.x >> 16u));
    sum = fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, sum));
    float2 w2 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(weight.y & 0xffffu));
    float2 a2 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(input.y & 0xffffu));
    sum = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, sum));
    float2 w3 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(weight.y >> 16u));
    float2 a3 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(input.y >> 16u));
    sum = fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, sum));
    float2 w4 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(weight.z & 0xffffu));
    float2 a4 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(input.z & 0xffffu));
    sum = fmaf(w4.x, a4.x, fmaf(w4.y, a4.y, sum));
    float2 w5 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(weight.z >> 16u));
    float2 a5 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(input.z >> 16u));
    sum = fmaf(w5.x, a5.x, fmaf(w5.y, a5.y, sum));
    float2 w6 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(weight.w & 0xffffu));
    float2 a6 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(input.w & 0xffffu));
    sum = fmaf(w6.x, a6.x, fmaf(w6.y, a6.y, sum));
    float2 w7 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(weight.w >> 16u));
    float2 a7 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(input.w >> 16u));
    return fmaf(w7.x, a7.x, fmaf(w7.y, a7.y, sum));
}

__global__ void flash422b_fp8_gemv_kernel(const uint8_t *weights,
                                          const float *weight_scales,
                                          uint32_t scale_mode,
                                          const uint8_t *input,
                                          const float *input_scales, float *output,
                                          int m, int n, int k, int full_k,
                                          int column_offset, int split_k, int pdl) {
    if (pdl) {
        h200_pdl_wait();
    }
    constexpr int kOutPerWarp = 4;
    constexpr int kWarpsPerCta = 4;
    constexpr int kOutPerCta = kOutPerWarp * kWarpsPerCta;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const int col_tiles = (n + kOutPerCta - 1) / kOutPerCta;
    const int total_tasks = col_tiles * m * split_k;
    const bool vec_aligned = (k & 15) == 0 && (full_k & 15) == 0 &&
        (column_offset & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(weights) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(input) & 15u) == 0;
    const int k_vecs = vec_aligned ? (k >> 4) : 0;
    for (int task = static_cast<int>(blockIdx.x); task < total_tasks;
         task += static_cast<int>(gridDim.x)) {
        const int split = task % split_k;
        const int tile_and_row = task / split_k;
        const int col_tile = tile_and_row % col_tiles;
        const int row = tile_and_row / col_tiles;
        const int col_base = col_tile * kOutPerCta + static_cast<int>(warp) * kOutPerWarp;
        if (col_base >= n) {
            continue;
        }
        const uint8_t *input_row = input + static_cast<size_t>(row) * k;
        float acc[kOutPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (vec_aligned) {
            const int chunk = (k_vecs + split_k - 1) / split_k;
            const int v_start = split * chunk;
            const int v_end = min(k_vecs, v_start + chunk);
            const uint8_t *w0 = weights + static_cast<size_t>(col_base) * full_k + column_offset;
            const uint8_t *w1 = w0 + static_cast<size_t>(full_k);
            const uint8_t *w2 = w1 + static_cast<size_t>(full_k);
            const uint8_t *w3 = w2 + static_cast<size_t>(full_k);
            const bool full_tile = (col_base + 3) < n;
            const int active_cols = n - col_base;
            for (int v = v_start + static_cast<int>(lane); v < v_end; v += 32) {
                const int byte_off = v << 4;
                const uint4 a = *reinterpret_cast<const uint4 *>(input_row + byte_off);
                if (scale_mode == FLASH422B_FP8_SCALE_ROW) {
                    if (full_tile) {
                        acc[0] += flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w0 + byte_off), a);
                        acc[1] += flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w1 + byte_off), a);
                        acc[2] += flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w2 + byte_off), a);
                        acc[3] += flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w3 + byte_off), a);
                    } else {
                        acc[0] += flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w0 + byte_off), a);
                        if (active_cols > 1) acc[1] += flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w1 + byte_off), a);
                        if (active_cols > 2) acc[2] += flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w2 + byte_off), a);
                    }
                } else if (scale_mode == FLASH422B_FP8_SCALE_BLK128X128) {
                    const float ws = flash422b_fp8_weight_scale(
                        weight_scales, scale_mode, col_base, column_offset + byte_off, full_k);
                    acc[0] = fmaf(flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w0 + byte_off), a), ws, acc[0]);
                    if (active_cols > 1) acc[1] = fmaf(flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w1 + byte_off), a), ws, acc[1]);
                    if (active_cols > 2) acc[2] = fmaf(flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w2 + byte_off), a), ws, acc[2]);
                    if (active_cols > 3) acc[3] = fmaf(flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w3 + byte_off), a), ws, acc[3]);
                } else {
                    const int col_off = column_offset + byte_off;
                    acc[0] = fmaf(flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w0 + byte_off), a),
                        flash422b_fp8_weight_scale(weight_scales, scale_mode, col_base, col_off, full_k), acc[0]);
                    if (active_cols > 1) {
                        acc[1] = fmaf(flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w1 + byte_off), a),
                            flash422b_fp8_weight_scale(weight_scales, scale_mode, col_base + 1, col_off, full_k), acc[1]);
                    }
                    if (active_cols > 2) {
                        acc[2] = fmaf(flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w2 + byte_off), a),
                            flash422b_fp8_weight_scale(weight_scales, scale_mode, col_base + 2, col_off, full_k), acc[2]);
                    }
                    if (active_cols > 3) {
                        acc[3] = fmaf(flash422b_dot_fp8_u4_fast(h200_ld_l2_256b_evict_first_u4(w3 + byte_off), a),
                            flash422b_fp8_weight_scale(weight_scales, scale_mode, col_base + 3, col_off, full_k), acc[3]);
                    }
                }
            }
        } else {
            const int chunk = (k + split_k - 1) / split_k;
            const int k_start = split * chunk;
            const int k_end = min(k, k_start + chunk);
            for (int r = 0; r < kOutPerWarp; ++r) {
                const int col = col_base + r;
                if (col >= n) {
                    break;
                }
                const uint8_t *weight_row = weights + static_cast<size_t>(col) * full_k + column_offset;
                for (int index = k_start + static_cast<int>(lane); index < k_end; index += 32) {
                    const float prod = fp8_value(weight_row[index]) * fp8_value(input_row[index]);
                    if (scale_mode == FLASH422B_FP8_SCALE_ROW) {
                        acc[r] += prod;
                    } else {
                        const float ws = flash422b_fp8_weight_scale(
                            weight_scales, scale_mode, col, column_offset + index, full_k);
                        acc[r] = fmaf(prod, ws, acc[r]);
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < kOutPerWarp; ++r) {
            acc[r] = warp_sum(acc[r]);
        }
        if (lane == 0u) {
            const float in_scale = input_scales[row];
            float *out_row = output + ((static_cast<size_t>(split) * m + row) * n + col_base);
            const int count = min(kOutPerWarp, n - col_base);
            #pragma unroll
            for (int r = 0; r < kOutPerWarp; ++r) {
                if (r < count) {
                    const float s = scale_mode == FLASH422B_FP8_SCALE_ROW
                        ? (weight_scales[col_base + r] * in_scale) : in_scale;
                    out_row[r] = acc[r] * s;
                }
            }
        }
    }
}

__global__ void flash422b_reduce_split_k_kernel(const float *partials, float *output,
                                                int elems, int split_k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < elems) {
        float acc = partials[idx];
        for (int s = 1; s < split_k; ++s) {
            acc += partials[static_cast<size_t>(s) * elems + idx];
        }
        output[idx] = acc;
    }
}

__global__ void flash422b_scale_fp8_output_kernel(float *output,
                                                  const float *weight_scales,
                                                  const float *input_scales, int m, int n) {
    const int row = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && column < n) {
        const size_t index = static_cast<size_t>(row) * n + column;
        output[index] *= weight_scales[column] * input_scales[row];
    }
}

__device__ __constant__ float kE2m1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float flash422b_mxfp4_dot32_u4(uint4 packed_words, const float *a32) {
    uint32_t words[4];
    flash422b_words(packed_words, words);
    float acc = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t w = words[wi];
        const int base = wi * 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc = fmaf(a32[base + ni], kE2m1Lut[(w >> (ni * 4)) & 15u], acc);
        }
    }
    return acc;
}

__global__ void flash422b_moe_w1_act_device_kernel(const ExpertDevicePtrs *table,
                                                   const uint32_t *route_ids,
                                                   const uint16_t *latent,
                                                   uint16_t *expert_bf16,
                                                   int total_routes, int n, int k,
                                                   float clamp_scale, int pdl = 0) {
    constexpr int kOutPerWarp = 4;
    const int warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const int col_base = (blockIdx.x * 4 + warp) * kOutPerWarp;
    const int route = blockIdx.y;
    if (route >= total_routes || col_base >= n) {
        return;
    }
    if (pdl) {
        h200_pdl_wait();
    }
    const uint32_t expert = route_ids[route];
    const int active_cols = min(kOutPerWarp, n - col_base);
    if (expert >= kExperts) {
        if (lane == 0u) {
            for (int r = 0; r < active_cols; ++r) {
                expert_bf16[static_cast<size_t>(route) * n + col_base + r] = 0u;
            }
        }
        return;
    }
    const int row = route / static_cast<int>(kTopk);
    const int blocks = k / 32;
    const int half_k = k / 2;
    const ExpertDevicePtrs ptrs = table[expert];
    const uint8_t *w_base = ptrs.w1_data + static_cast<size_t>(col_base) * half_k;
    const uint8_t *s_base = ptrs.w1_scales + static_cast<size_t>(col_base) * blocks;
    const uint16_t *input_row = latent + static_cast<size_t>(row) * k;
    float sums[kOutPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int current = static_cast<int>(lane); current < blocks; current += 32) {
        const uint4 input0 = *reinterpret_cast<const uint4 *>(input_row + current * 32);
        const uint4 input1 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 8);
        const uint4 input2 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 16);
        const uint4 input3 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 24);
        const uint4 raw_in[4] = {input0, input1, input2, input3};
        float a32[32];
        #pragma unroll
        for (int vi = 0; vi < 4; ++vi) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw_in[vi].x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw_in[vi].y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw_in[vi].z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw_in[vi].w));
            a32[vi * 8 + 0] = f0.x;
            a32[vi * 8 + 1] = f0.y;
            a32[vi * 8 + 2] = f1.x;
            a32[vi * 8 + 3] = f1.y;
            a32[vi * 8 + 4] = f2.x;
            a32[vi * 8 + 5] = f2.y;
            a32[vi * 8 + 6] = f3.x;
            a32[vi * 8 + 7] = f3.y;
        }
        const int off_pk = current * 16;
        if (active_cols == kOutPerWarp) {
            #pragma unroll
            for (int r = 0; r < kOutPerWarp; ++r) {
                const uint4 pk = h200_ld_l2_256b_evict_first_u4(w_base + static_cast<size_t>(r) * half_k + off_pk);
                const float sc = e8m0_value(s_base[static_cast<size_t>(r) * blocks + current]);
                sums[r] = fmaf(flash422b_mxfp4_dot32_u4(pk, a32), sc, sums[r]);
            }
        } else {
            for (int r = 0; r < active_cols; ++r) {
                const uint4 pk = h200_ld_l2_256b_evict_first_u4(w_base + static_cast<size_t>(r) * half_k + off_pk);
                const float sc = e8m0_value(s_base[static_cast<size_t>(r) * blocks + current]);
                sums[r] = fmaf(flash422b_mxfp4_dot32_u4(pk, a32), sc, sums[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < kOutPerWarp; ++r) {
        sums[r] = warp_sum(sums[r]);
    }
    if (lane == 0u) {
        uint16_t *dst = expert_bf16 + static_cast<size_t>(route) * n + col_base;
        for (int r = 0; r < active_cols; ++r) {
            dst[r] = bf16_bits(clamped_relu2(sums[r], clamp_scale));
        }
    }
    if (pdl) {
        h200_pdl_trigger();
    }
}

__global__ void flash422b_moe_w2_device_kernel(const ExpertDevicePtrs *table,
                                               const uint32_t *route_ids,
                                               const uint16_t *expert_bf16,
                                               float *route_output,
                                               int total_routes, int n, int k) {
    constexpr int kOutPerWarp = 4;
    const int warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const int col_base = (blockIdx.x * 4 + warp) * kOutPerWarp;
    const int route = blockIdx.y;
    if (route >= total_routes || col_base >= n) {
        return;
    }
    const uint32_t expert = route_ids[route];
    const int active_cols = min(kOutPerWarp, n - col_base);
    if (expert >= kExperts) {
        if (lane == 0u) {
            for (int r = 0; r < active_cols; ++r) {
                route_output[static_cast<size_t>(route) * n + col_base + r] = 0.0f;
            }
        }
        return;
    }
    const int blocks = k / 32;
    const int half_k = k / 2;
    const ExpertDevicePtrs ptrs = table[expert];
    const uint8_t *w_base = ptrs.w2_data + static_cast<size_t>(col_base) * half_k;
    const uint8_t *s_base = ptrs.w2_scales + static_cast<size_t>(col_base) * blocks;
    const uint16_t *input_row = expert_bf16 + static_cast<size_t>(route) * k;
    float sums[kOutPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int current = static_cast<int>(lane); current < blocks; current += 32) {
        const uint4 input0 = *reinterpret_cast<const uint4 *>(input_row + current * 32);
        const uint4 input1 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 8);
        const uint4 input2 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 16);
        const uint4 input3 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 24);
        const uint4 raw_in[4] = {input0, input1, input2, input3};
        float a32[32];
        #pragma unroll
        for (int vi = 0; vi < 4; ++vi) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw_in[vi].x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw_in[vi].y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw_in[vi].z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw_in[vi].w));
            a32[vi * 8 + 0] = f0.x;
            a32[vi * 8 + 1] = f0.y;
            a32[vi * 8 + 2] = f1.x;
            a32[vi * 8 + 3] = f1.y;
            a32[vi * 8 + 4] = f2.x;
            a32[vi * 8 + 5] = f2.y;
            a32[vi * 8 + 6] = f3.x;
            a32[vi * 8 + 7] = f3.y;
        }
        const int off_pk = current * 16;
        if (active_cols == kOutPerWarp) {
            #pragma unroll
            for (int r = 0; r < kOutPerWarp; ++r) {
                const uint4 pk = h200_ld_l2_256b_evict_first_u4(w_base + static_cast<size_t>(r) * half_k + off_pk);
                const float sc = e8m0_value(s_base[static_cast<size_t>(r) * blocks + current]);
                sums[r] = fmaf(flash422b_mxfp4_dot32_u4(pk, a32), sc, sums[r]);
            }
        } else {
            for (int r = 0; r < active_cols; ++r) {
                const uint4 pk = h200_ld_l2_256b_evict_first_u4(w_base + static_cast<size_t>(r) * half_k + off_pk);
                const float sc = e8m0_value(s_base[static_cast<size_t>(r) * blocks + current]);
                sums[r] = fmaf(flash422b_mxfp4_dot32_u4(pk, a32), sc, sums[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < kOutPerWarp; ++r) {
        sums[r] = warp_sum(sums[r]);
    }
    if (lane == 0u) {
        float *dst = route_output + static_cast<size_t>(route) * n + col_base;
        for (int r = 0; r < active_cols; ++r) {
            dst[r] = sums[r];
        }
    }
}

__device__ __forceinline__ void flash422b_cp_async_prefetch_l2(const void *ptr, uint32_t bytes) {
    const uint32_t aligned = bytes & ~15u;
    if (aligned != 0u) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ptr), "r"(aligned));
    }
}

__global__ void flash422b_prefetch_experts_l2_kernel(
        const ExpertDevicePtrs *table, const uint32_t *route_ids, int route_count,
        uint32_t w1_bytes, uint32_t w2_bytes, uint32_t max_bytes_per_expert,
        bool include_w2) {
    const int r = blockIdx.x;
    if (r >= route_count || threadIdx.x != 0u) {
        return;
    }
    const uint32_t expert = route_ids[r];
    if (expert >= kExperts) {
        return;
    }
    const ExpertDevicePtrs ptrs = table[expert];
    const uint32_t p1 = w1_bytes < max_bytes_per_expert ? w1_bytes : max_bytes_per_expert;
    flash422b_cp_async_prefetch_l2(ptrs.w1_data, p1);
    if (include_w2) {
        const uint32_t p2 = w2_bytes < max_bytes_per_expert ? w2_bytes : max_bytes_per_expert;
        flash422b_cp_async_prefetch_l2(ptrs.w2_data, p2);
    }
}

__global__ void flash422b_sparsity_probe_bf16_kernel(
        const uint16_t *values, size_t count,
        unsigned long long *zeros_out, unsigned long long *total_out) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_zeros = 0ull;
    unsigned long long local_total = 0ull;
    for (size_t i = tid; i < count; i += stride) {
        if ((values[i] & 0x7fffu) == 0u) {
            ++local_zeros;
        }
        ++local_total;
    }
    const uint32_t lane = threadIdx.x & 31u;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_zeros += __shfl_xor_sync(0xffffffffu, local_zeros, offset);
        local_total += __shfl_xor_sync(0xffffffffu, local_total, offset);
    }
    if (lane == 0u && local_total != 0ull) {
        atomicAdd(zeros_out, local_zeros);
        atomicAdd(total_out, local_total);
    }
}

__global__ void flash422b_sparsity_probe_f32_kernel(
        const float *values, size_t count,
        unsigned long long *zeros_out, unsigned long long *total_out) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long local_zeros = 0ull;
    unsigned long long local_total = 0ull;
    for (size_t i = tid; i < count; i += stride) {
        if (values[i] == 0.0f) {
            ++local_zeros;
        }
        ++local_total;
    }
    const uint32_t lane = threadIdx.x & 31u;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_zeros += __shfl_xor_sync(0xffffffffu, local_zeros, offset);
        local_total += __shfl_xor_sync(0xffffffffu, local_total, offset);
    }
    if (lane == 0u && local_total != 0ull) {
        atomicAdd(zeros_out, local_zeros);
        atomicAdd(total_out, local_total);
    }
}

constexpr uint32_t kExpertTileRows = 32u;

constexpr uint32_t flash422b_route_groups(uint32_t routes, bool split, uint32_t tile_rows = kExpertTileRows) {
    const uint32_t bins = routes < kExperts + 1u ? routes : kExperts + 1u;
    return bins + (split ? (routes - bins) / tile_rows : 0u);
}

template<int Items>
__global__ void __launch_bounds__(512) flash422b_group_routes_kernel(
        const uint32_t *route_ids, int total_routes, uint32_t max_groups, bool split,
        uint32_t *sorted_routes, uint32_t *expert_offsets, uint32_t *active_experts,
        uint32_t *active_count, uint32_t *group_offsets, uint32_t *group_counts) {
    constexpr int kRouteBits = 15;
    constexpr uint32_t kRouteMask = (1u << kRouteBits) - 1u;
    static_assert(kExperts == 512 && Items * kExperts <= kRouteMask);
    constexpr bool wide = Items > 20;
    constexpr bool third = Items == 60;
    constexpr int passes = third ? 3 : wide ? 2 : 1;
    constexpr int stripe = Items / passes;
    constexpr uint32_t midpoint = kExperts * stripe;
    static_assert(!wide || (Items == 40 || third));
    using Sort = cub::BlockRadixSort<uint32_t, kExperts, stripe>;
    using Scan = cub::BlockScan<uint32_t, kExperts>;
    __shared__ union {
        typename Sort::TempStorage radix;
        typename Scan::TempStorage scan;
    } scratch;
    __shared__ uint32_t counts[kExperts + 1];
    __shared__ uint32_t first_end[wide ? kExperts + 1u : 1u];
    __shared__ uint32_t second_end[third ? kExperts + 1u : 1u];
    static_assert(sizeof(scratch) + sizeof(counts) + sizeof(first_end) + sizeof(second_end) <= 48u * 1024u);
    const uint32_t tid = threadIdx.x;
    counts[tid] = 0u;
    if constexpr (third) first_end[tid] = 0u;
    if (tid == 0u) {
        counts[kExperts] = 0u;
        if constexpr (third) first_end[kExperts] = 0u;
    }
    __syncthreads();
    if constexpr (wide) {
        for (uint32_t route = tid; route < static_cast<uint32_t>(total_routes); route += kExperts) {
            const uint32_t expert = min(kExperts, route_ids[route]);
            atomicAdd(&counts[expert], route < midpoint ? (1u << kRouteBits) + 1u : 1u);
            if constexpr (third) {
                if (route >= midpoint && route < midpoint * 2u) atomicAdd(&first_end[expert], 1u);
            }
        }
    } else {
        uint32_t routes[Items];
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const uint32_t route = tid * Items + i;
            const bool present = route < static_cast<uint32_t>(total_routes);
            const uint32_t expert = present ? min(kExperts, route_ids[route]) : kExperts + 1u;
            routes[i] = (expert << kRouteBits) | route;
            if (present) {
                atomicAdd(&counts[expert], 1u);
            }
        }
        Sort(scratch.radix).SortBlockedToStriped(routes, kRouteBits, kRouteBits + 10);
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const uint32_t pos = tid + i * kExperts;
            if (pos < static_cast<uint32_t>(total_routes)) {
                sorted_routes[pos] = routes[i] & kRouteMask;
            }
        }
    }
    __syncthreads();
    const uint32_t n = counts[tid] & kRouteMask;
    uint32_t before, total;
    constexpr uint32_t tile_rows = h200_expert_tile_rows(Items * kExperts);
    static_assert(tile_rows >= kExpertTileRows);
    const uint32_t tiles = split ? (n + tile_rows - 1u) / tile_rows : n != 0u;
    Scan(scratch.scan).ExclusiveSum(n | (tiles << kRouteBits), before, total);
    const uint32_t offset = before & kRouteMask;
    const uint32_t index = before >> kRouteBits;
    const uint32_t active = total >> kRouteBits;
    const uint32_t valid = total & kRouteMask;
    const uint32_t extra = counts[kExperts] & kRouteMask;
    const uint32_t groups = active + (extra != 0u);
    expert_offsets[tid] = offset;
    for (uint32_t tile = 0u; tile < tiles; ++tile) {
        const uint32_t base = tile * tile_rows;
        active_experts[index + tile] = tid;
        group_offsets[index + tile] = offset + base;
        group_counts[index + tile] = split ? min(tile_rows, n - base) : n;
    }
    if (tid == 0u) {
        expert_offsets[kExperts] = valid;
        expert_offsets[kExperts + 1u] = static_cast<uint32_t>(total_routes);
        *active_count = groups;
        if (extra != 0u) {
            active_experts[active] = kExperts;
            group_offsets[active] = valid;
            group_counts[active] = extra;
        }
    }
    for (uint32_t i = groups + tid; i < max_groups; i += kExperts) {
        active_experts[i] = kExperts;
        group_offsets[i] = 0u;
        group_counts[i] = 0u;
    }
    if constexpr (wide) {
        __syncthreads();
        const uint32_t first = counts[tid] >> kRouteBits;
        const uint32_t second = third ? first_end[tid] : 0u;
        uint32_t starts, totals;
        Scan(scratch.scan).ExclusiveSum(first | (second << kRouteBits), starts, totals);
        const uint32_t left = starts & kRouteMask;
        counts[tid] = offset - left;
        if constexpr (third) {
            const uint32_t middle = starts >> kRouteBits;
            first_end[tid] = offset + first - middle;
            second_end[tid] = left + first + middle + second;
        } else {
            first_end[tid] = left + first;
        }
        if (!tid) {
            counts[kExperts] = valid - (totals & kRouteMask);
            if constexpr (third) {
                first_end[kExperts] = counts[kExperts] + midpoint - (totals >> kRouteBits);
                second_end[kExperts] = midpoint * 2u;
            } else {
                first_end[kExperts] = midpoint;
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (uint32_t base = 0; base < midpoint * passes; base += midpoint) {
            uint32_t routes[stripe];
            #pragma unroll
            for (int i = 0; i < stripe; ++i) {
                const uint32_t route = base + tid * stripe + i;
                const uint32_t expert = route < static_cast<uint32_t>(total_routes)
                    ? min(kExperts, route_ids[route]) : kExperts + 1u;
                routes[i] = (expert << kRouteBits) | route;
            }
            Sort(scratch.radix).SortBlockedToStriped(routes, kRouteBits, kRouteBits + 10);
            #pragma unroll
            for (int i = 0; i < stripe; ++i) {
                const uint32_t pos = tid + i * kExperts;
                if (base + pos < static_cast<uint32_t>(total_routes)) {
                    const uint32_t expert = routes[i] >> kRouteBits;
                    const uint32_t shift = third && base == midpoint * 2u ? second_end[expert]
                        : base ? first_end[expert] : counts[expert];
                    sorted_routes[pos + shift] = routes[i] & kRouteMask;
                }
            }
            __syncthreads();
        }
    }
}

inline void flash422b_group_routes(
        const uint32_t *route_ids, int total_routes, uint32_t max_groups, bool split,
        uint32_t *sorted_routes, uint32_t *expert_offsets, uint32_t *active_experts,
        uint32_t *active_count, uint32_t *group_offsets, uint32_t *group_counts, cudaStream_t stream) {
    const auto launch = [&](auto items) {
        flash422b_group_routes_kernel<decltype(items)::value><<<1, 512, 0, stream>>>(
            route_ids, total_routes, max_groups, split, sorted_routes, expert_offsets, active_experts,
            active_count, group_offsets, group_counts);
    };
    if (total_routes <= 512) {
        launch(std::integral_constant<int, 1>{});
    } else if (total_routes <= 2560) {
        launch(std::integral_constant<int, 5>{});
    } else if (total_routes <= 5120) {
        launch(std::integral_constant<int, 10>{});
    } else if (total_routes <= 10240) {
        launch(std::integral_constant<int, 20>{});
    } else if (total_routes <= 20480) {
        launch(std::integral_constant<int, 40>{});
    } else {
        launch(std::integral_constant<int, 60>{});
    }
}

__global__ void flash422b_copy_u32_kernel(const uint32_t *src, uint32_t *dst) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        *dst = *src;
    }
}

__global__ void flash422b_patch_batch_tokens_kernel(
        const uint32_t *draft_tokens, BatchRow *rows, uint32_t count) {
    const uint32_t idx = threadIdx.x;
    if (idx < count) {
        rows[idx].token = draft_tokens[idx];
    }
}

__global__ void flash422b_gather_u32_kernel(
        const uint32_t *src, const uint32_t *offsets, uint32_t *dst, uint32_t count) {
    const uint32_t idx = threadIdx.x;
    if (idx < count) {
        dst[idx] = src[offsets[idx]];
    }
}

__global__ void flash422b_moe_w1_act_grouped_kernel(
        const ExpertDevicePtrs *table, const uint32_t *sorted_routes,
        const uint32_t *expert_offsets, const uint32_t *active_experts,
        const uint32_t *active_count, const uint16_t *latent,
        uint16_t *expert_bf16, int n, int k, float clamp_scale) {
    const uint32_t active_idx = blockIdx.y;
    if (active_idx >= *active_count) {
        return;
    }
    const int warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const int column = blockIdx.x * 4 + warp;
    if (column >= n) {
        return;
    }
    const uint32_t expert = active_experts[active_idx];
    const uint32_t start = expert_offsets[expert];
    const uint32_t end = expert_offsets[expert + 1u];
    if (expert >= kExperts) {
        if (lane == 0u) {
            for (uint32_t idx = start; idx < end; ++idx) {
                expert_bf16[static_cast<size_t>(sorted_routes[idx]) * n + column] = 0u;
            }
        }
        return;
    }
    const int blocks = k / 32;
    const ExpertDevicePtrs ptrs = table[expert];
    const uint8_t *weight_row = ptrs.w1_data + static_cast<size_t>(column) * (k / 2);
    const uint8_t *scale_row = ptrs.w1_scales + static_cast<size_t>(column) * blocks;
    constexpr uint32_t kTile = 4u;
    for (uint32_t base = start; base < end; base += kTile) {
        const uint32_t tile = min(kTile, end - base);
        uint32_t routes[kTile];
        const uint16_t *inputs[kTile];
        float sums[kTile];
        #pragma unroll
        for (uint32_t t = 0u; t < kTile; ++t) {
            sums[t] = 0.0f;
            if (t < tile) {
                routes[t] = sorted_routes[base + t];
                inputs[t] = latent + static_cast<size_t>(routes[t] / kTopk) * k;
            } else {
                routes[t] = 0u;
                inputs[t] = nullptr;
            }
        }
        for (int current = static_cast<int>(lane); current < blocks; current += 32) {
            const uint4 packed_words = h200_ld_l2_256b_evict_first_u4(weight_row + current * 16);
            uint32_t words[4];
            flash422b_words(packed_words, words);
            const float scale = e8m0_value(scale_row[current]);
            #pragma unroll
            for (uint32_t t = 0u; t < kTile; ++t) {
                if (t >= tile) continue;
                const uint16_t *input_row = inputs[t];
                const uint4 input0 = *reinterpret_cast<const uint4 *>(input_row + current * 32);
                const uint4 input1 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 8);
                const uint4 input2 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 16);
                const uint4 input3 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 24);
                uint32_t in_words[16];
                flash422b_words(input0, in_words);
                flash422b_words(input1, in_words + 4);
                flash422b_words(input2, in_words + 8);
                flash422b_words(input3, in_words + 12);
                float local_sum = 0.0f;
                #pragma unroll
                for (int index = 0; index < 32; ++index) {
                    const uint8_t value = static_cast<uint8_t>(
                        (words[index / 8] >> ((index & 7) * 4)) & 15u);
                    const uint32_t input_word = in_words[index / 2];
                    const uint16_t activation = static_cast<uint16_t>(
                        (index & 1) ? (input_word >> 16u) : (input_word & 0xffffu));
                    local_sum = fmaf(bf16_value(activation), e2m1_value(value), local_sum);
                }
                sums[t] = fmaf(local_sum, scale, sums[t]);
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < kTile; ++t) {
            if (t >= tile) continue;
            const float total = warp_sum(sums[t]);
            if (lane == 0u) {
                expert_bf16[static_cast<size_t>(routes[t]) * n + column] =
                    bf16_bits(clamped_relu2(total, clamp_scale));
            }
        }
    }
}

__global__ void flash422b_moe_w2_grouped_kernel(
        const ExpertDevicePtrs *table, const uint32_t *sorted_routes,
        const uint32_t *expert_offsets, const uint32_t *active_experts,
        const uint32_t *active_count, const uint16_t *expert_bf16,
        float *route_output, int n, int k) {
    const uint32_t active_idx = blockIdx.y;
    if (active_idx >= *active_count) {
        return;
    }
    const int warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const int column = blockIdx.x * 4 + warp;
    if (column >= n) {
        return;
    }
    const uint32_t expert = active_experts[active_idx];
    const uint32_t start = expert_offsets[expert];
    const uint32_t end = expert_offsets[expert + 1u];
    if (expert >= kExperts) {
        if (lane == 0u) {
            for (uint32_t idx = start; idx < end; ++idx) {
                route_output[static_cast<size_t>(sorted_routes[idx]) * n + column] = 0.0f;
            }
        }
        return;
    }
    const int blocks = k / 32;
    const ExpertDevicePtrs ptrs = table[expert];
    const uint8_t *weight_row = ptrs.w2_data + static_cast<size_t>(column) * (k / 2);
    const uint8_t *scale_row = ptrs.w2_scales + static_cast<size_t>(column) * blocks;
    constexpr uint32_t kTile = 4u;
    for (uint32_t base = start; base < end; base += kTile) {
        const uint32_t tile = min(kTile, end - base);
        uint32_t routes[kTile];
        const uint16_t *inputs[kTile];
        float sums[kTile];
        #pragma unroll
        for (uint32_t t = 0u; t < kTile; ++t) {
            sums[t] = 0.0f;
            if (t < tile) {
                routes[t] = sorted_routes[base + t];
                inputs[t] = expert_bf16 + static_cast<size_t>(routes[t]) * k;
            } else {
                routes[t] = 0u;
                inputs[t] = nullptr;
            }
        }
        for (int current = static_cast<int>(lane); current < blocks; current += 32) {
            const uint4 packed_words = h200_ld_l2_256b_evict_first_u4(weight_row + current * 16);
            uint32_t words[4];
            flash422b_words(packed_words, words);
            const float scale = e8m0_value(scale_row[current]);
            #pragma unroll
            for (uint32_t t = 0u; t < kTile; ++t) {
                if (t >= tile) continue;
                const uint16_t *input_row = inputs[t];
                const uint4 input0 = *reinterpret_cast<const uint4 *>(input_row + current * 32);
                const uint4 input1 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 8);
                const uint4 input2 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 16);
                const uint4 input3 = *reinterpret_cast<const uint4 *>(input_row + current * 32 + 24);
                uint32_t in_words[16];
                flash422b_words(input0, in_words);
                flash422b_words(input1, in_words + 4);
                flash422b_words(input2, in_words + 8);
                flash422b_words(input3, in_words + 12);
                float local_sum = 0.0f;
                #pragma unroll
                for (int index = 0; index < 32; ++index) {
                    const uint8_t value = static_cast<uint8_t>(
                        (words[index / 8] >> ((index & 7) * 4)) & 15u);
                    const uint32_t input_word = in_words[index / 2];
                    const uint16_t activation = static_cast<uint16_t>(
                        (index & 1) ? (input_word >> 16u) : (input_word & 0xffffu));
                    local_sum = fmaf(bf16_value(activation), e2m1_value(value), local_sum);
                }
                sums[t] = fmaf(local_sum, scale, sums[t]);
            }
        }
        #pragma unroll
        for (uint32_t t = 0u; t < kTile; ++t) {
            if (t >= tile) continue;
            const float total = warp_sum(sums[t]);
            if (lane == 0u) {
                route_output[static_cast<size_t>(routes[t]) * n + column] = total;
            }
        }
    }
}

__global__ void flash422b_reduce_routes_kernel(const float *route_output,
                                               const float *weights, float *output,
                                               int rows, int dim) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * dim) {
        return;
    }
    const int row = index / dim;
    const int column = index - row * dim;
    float sum = 0.0f;
    for (uint32_t route = 0; route < kTopk; ++route) {
        const uint32_t ordinal = static_cast<uint32_t>(row) * kTopk + route;
        sum = fmaf(route_output[static_cast<size_t>(ordinal) * dim + column],
            weights[ordinal], sum);
    }
    output[index] = sum;
}

__global__ void rope_kernel(uint16_t *values, const uint32_t *positions, int patches,
                            int local_hidden) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairs = patches * local_hidden / 2;
    if (pair >= pairs) {
        return;
    }
    const int patch = pair / (local_hidden / 2);
    const int column_pair = pair - patch * (local_hidden / 2);
    const int column = column_pair * 2;
    const int head_column = column % kVisionHeadDim;
    const int rotary_pair = head_column / 2;
    const uint32_t position = positions[patch * 2 + (rotary_pair >= 32 ? 1 : 0)];
    const int frequency_index = rotary_pair >= 32 ? 2 + (rotary_pair - 32) * 4 : rotary_pair * 4;
    const float angle = static_cast<float>(position) *
        powf(10000.0f, -static_cast<float>(frequency_index) / 128.0f);
    const int quadrant = __float2int_rn(angle * 0.63661977236758134308f);
    const float reduced = static_cast<float>(fma(-static_cast<double>(quadrant),
        1.57079632679489661923, static_cast<double>(angle)));
    float cr, sr;
    __sincosf(reduced, &sr, &cr);
    const float cosine = ((quadrant + 1) & 2 ? -1.0f : 1.0f) * (quadrant & 1 ? sr : cr);
    const float sine = (quadrant & 2 ? -1.0f : 1.0f) * (quadrant & 1 ? cr : sr);
    const size_t offset = static_cast<size_t>(patch) * local_hidden + column;
    const float first = bf16_value(values[offset]);
    const float second = bf16_value(values[offset + 1]);
    values[offset] = bf16_bits(first * cosine - second * sine);
    values[offset + 1] = bf16_bits(first * sine + second * cosine);
}

constexpr int kVisionRows = 8;

__global__ void __launch_bounds__(kVisionRows * 32) vision_attention_tiled(
        const uint16_t *__restrict__ query, const uint16_t *__restrict__ key,
        const uint16_t *__restrict__ value, float *__restrict__ output, int patches) {
    constexpr int Rows = kVisionRows;
    static_assert(kVisionHeadDim == 128);
    __shared__ __align__(16) uint16_t keys[32][136];
    __shared__ __align__(16) uint16_t values[32][128];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int patch = blockIdx.x * Rows + warp;
    const int head = blockIdx.y;
    const int base = (patch * kVisionHeads + head) * 128 + lane;
    float q[16] = {};
    float acc[4] = {};
    if (patch < patches) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = bf16_value(query[base - lane + (lane & 7) + i * 8]);
    }
    float maximum = -CUDART_INF_F;
    float denom = 0.0f;
    const float scale = 1.0f / sqrtf(128.0f);
    for (int start = 0; start < patches; start += 32) {
        const int count = min(32, patches - start);
        #pragma unroll
        for (int j = 0; j < 512; j += Rows * 32) {
            const int k = j + threadIdx.x;
            const int r = k >> 4;
            const int col = (k & 15) * 8;
            if (r < count) {
                const int p = ((start + r) * kVisionHeads + head) * 128 + col;
                *reinterpret_cast<uint4 *>(&keys[r][col]) = *reinterpret_cast<const uint4 *>(key + p);
                *reinterpret_cast<uint4 *>(&values[r][col]) = *reinterpret_cast<const uint4 *>(value + p);
            }
        }
        __syncthreads();
        if (patch < patches) {
            float score = -CUDART_INF_F;
            #pragma unroll 1
            for (int j = 0; j < count; j += 4) {
                const int r = j + (lane >> 3);
                const int row = min(r, count - 1);
                float partial[4] = {};
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int qi = d + i * 4;
                        partial[d] = fmaf(q[qi], bf16_value(keys[row][(lane & 7) + qi * 8]), partial[d]);
                    }
                }
                float dot = (partial[0] + partial[2]) + (partial[1] + partial[3]);
                #pragma unroll
                for (int offset = 4; offset; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                }
                if (r < count && (lane & 7) == (j >> 2)) score = dot * scale;
            }
            float next = fmaxf(maximum, score);
            #pragma unroll
            for (int offset = 16; offset; offset >>= 1) {
                next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, offset));
            }
            const float keep = isfinite(maximum) ? expf(maximum - next) : 0.0f;
            denom *= keep;
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] *= keep;
            const float probability = expf(score - next);
            #pragma unroll 4
            for (int j = 0; j < count; ++j) {
                const float factor = __shfl_sync(0xffffffffu, probability, (j & 3) * 8 + (j >> 2));
                denom += factor;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i] = fmaf(factor, bf16_value(values[j][lane + i * 32]), acc[i]);
                }
            }
            maximum = next;
        }
        __syncthreads();
    }
    if (patch < patches) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) output[base + i * 32] = denom > 0.0f ? acc[i] / denom : 0.0f;
    }
}

__global__ void patch_merge_kernel(const uint16_t *input, uint16_t *output,
                                   int merged_patches, int grid_width) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = merged_patches * 8192;
    if (index >= count) {
        return;
    }
    const int merged = index / 8192;
    const int column = index - merged * 8192;
    const int channel = column / 4;
    const int corner = column % 4;
    const int merged_width = grid_width / 2;
    const int row = merged / merged_width;
    const int column_grid = merged - row * merged_width;
    const int source_row = row * 2 + corner / 2;
    const int source_column = column_grid * 2 + corner % 2;
    const int source = source_row * grid_width + source_column;
    output[index] = input[source * 2048 + channel];
}

__global__ void sequence_lse_kernel(const float *logits, int vocab, float *output) {
    float maximum = -CUDART_INF_F;
    const bool aligned = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0;
    const int vectors = aligned ? vocab / 4 : 0;
    const float4 *vec = reinterpret_cast<const float4 *>(logits);
    for (int i = threadIdx.x; i < vectors; i += blockDim.x) {
        const float4 v = vec[i];
        maximum = fmaxf(maximum, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int i = vectors * 4 + threadIdx.x; i < vocab; i += blockDim.x) {
        maximum = fmaxf(maximum, logits[i]);
    }
    maximum = block_max(maximum);
    __shared__ float shared_maximum;
    if (threadIdx.x == 0u) {
        shared_maximum = maximum;
    }
    __syncthreads();
    float sum = 0.0f;
    if (isfinite(shared_maximum)) {
        for (int i = threadIdx.x; i < vectors; i += blockDim.x) {
            const float4 v = vec[i];
            sum += expf(v.x - shared_maximum) + expf(v.y - shared_maximum) +
                   expf(v.z - shared_maximum) + expf(v.w - shared_maximum);
        }
        for (int i = vectors * 4 + threadIdx.x; i < vocab; i += blockDim.x) {
            sum += expf(logits[i] - shared_maximum);
        }
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0u) {
        *output = sum > 0.0f ? shared_maximum + logf(sum) : -CUDART_INF_F;
    }
}

__global__ void selected_logprob_kernel(const float *logits, const float *lse,
                                        const uint32_t *token, uint32_t vocab,
                                        float *output) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint32_t tok = *token;
        *output = tok < vocab ? (logits[tok] - *lse) : CUDART_NAN_F;
    }
}

__global__ void flash422b_apply_grammar_mask_kernel(float *logits, const uint64_t *mask,
        size_t mask_words, int vocab) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= vocab) {
        return;
    }
    const size_t word = static_cast<size_t>(index) / 64u;
    const bool allowed = word < mask_words &&
        (mask[word] & (1ull << (static_cast<unsigned int>(index) % 64u))) != 0;
    if (!allowed) {
        logits[index] = -CUDART_INF_F;
    }
}

__global__ void flash422b_sequence_lse_max_kernel(const float *logits, int vocab,
                                                  float *part_max) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float maximum = -CUDART_INF_F;
    const bool aligned = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0;
    const int vectors = aligned ? vocab / 4 : 0;
    const float4 *vec = reinterpret_cast<const float4 *>(logits);
    for (int i = tid; i < vectors; i += stride) {
        const float4 v = vec[i];
        maximum = fmaxf(maximum, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int i = vectors * 4 + tid; i < vocab; i += stride) {
        maximum = fmaxf(maximum, logits[i]);
    }
    maximum = block_max(maximum);
    if (threadIdx.x == 0u) {
        part_max[blockIdx.x] = maximum;
    }
}

__global__ void flash422b_sequence_lse_sum_kernel(const float *logits, int vocab,
                                                  const float *part_max, int num_parts,
                                                  float *part_sum, float *out_max) {
    __shared__ float s_max;
    if (threadIdx.x == 0u) {
        float m = -CUDART_INF_F;
        for (int p = 0; p < num_parts; ++p) {
            m = fmaxf(m, part_max[p]);
        }
        s_max = m;
        if (blockIdx.x == 0u) {
            *out_max = m;
        }
    }
    __syncthreads();
    const float maximum = s_max;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float sum = 0.0f;
    if (isfinite(maximum)) {
        const bool aligned = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0;
        const int vectors = aligned ? vocab / 4 : 0;
        const float4 *vec = reinterpret_cast<const float4 *>(logits);
        for (int i = tid; i < vectors; i += stride) {
            const float4 v = vec[i];
            sum += expf(v.x - maximum) + expf(v.y - maximum) +
                   expf(v.z - maximum) + expf(v.w - maximum);
        }
        for (int i = vectors * 4 + tid; i < vocab; i += stride) {
            sum += expf(logits[i] - maximum);
        }
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0u) {
        part_sum[blockIdx.x] = sum;
    }
}

__global__ void flash422b_sequence_lse_finalize_kernel(const float *part_sum, int num_parts,
                                                       const float *max_ptr, float *output) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }
    float total = 0.0f;
    for (int p = 0; p < num_parts; ++p) {
        total += part_sum[p];
    }
    *output = total > 0.0f ? (*max_ptr + logf(total)) : -CUDART_INF_F;
}

__global__ void flash422b_dcp2_combine_logits_kernel(
        const float *left, const float *right, float *output, int vocab) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= vocab) {
        return;
    }
    const float a = left[index];
    const float b = right[index];
    if (a == -CUDART_INF_F) {
        output[index] = b;
        return;
    }
    if (b == -CUDART_INF_F) {
        output[index] = a;
        return;
    }
    const float maximum = fmaxf(a, b);
    output[index] = maximum + logf(expf(a - maximum) + expf(b - maximum));
}

__global__ void flash422b_barrier_kernel(uint32_t *local_doorbell, uint32_t *remote_doorbell) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        asm volatile("membar.sys;" ::: "memory");
        const uint32_t ticket = atomicAdd_system(local_doorbell, 1u) + 1u;
        while (static_cast<int32_t>(atomicAdd_system(remote_doorbell, 0u) - ticket) < 0) {
            __nanosleep(32);
        }
        asm volatile("membar.sys;" ::: "memory");
    }
    __syncthreads();
}

__global__ void flash422b_sample_rows_kernel(const float *logits, uint32_t *tokens,
                                             float *logprobs, int rows, int vocab) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float *row_logits = logits + static_cast<size_t>(row) * vocab;
    float best = -CUDART_INF_F;
    uint32_t best_index = static_cast<uint32_t>(vocab);
    for (int index = threadIdx.x; index < vocab; index += blockDim.x) {
        const float value = row_logits[index];
        if (value > best || (value == best && static_cast<uint32_t>(index) < best_index)) {
            best = value;
            best_index = static_cast<uint32_t>(index);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, best, offset);
        const uint32_t other_index = __shfl_xor_sync(0xffffffffu, best_index, offset);
        if (other > best || (other == best && other_index < best_index)) {
            best = other;
            best_index = other_index;
        }
    }
    __shared__ float warp_values[8];
    __shared__ uint32_t warp_indices[8];
    __shared__ float maximum;
    __shared__ uint32_t selected;
    const int lane = threadIdx.x & 31u;
    const int warp = threadIdx.x >> 5;
    if (lane == 0u) {
        warp_values[warp] = best;
        warp_indices[warp] = best_index;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        best = warp_values[0];
        best_index = warp_indices[0];
        for (int index = 1; index < 8; ++index) {
            if (warp_values[index] > best ||
                (warp_values[index] == best && warp_indices[index] < best_index)) {
                best = warp_values[index];
                best_index = warp_indices[index];
            }
        }
        maximum = best;
        selected = best_index;
    }
    __syncthreads();
    float sum = 0.0f;
    for (int index = threadIdx.x; index < vocab; index += blockDim.x) {
        sum += expf(row_logits[index] - maximum);
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0u) {
        const float sequence_lse = maximum + logf(sum);
        tokens[row] = selected;
        logprobs[row] = row_logits[selected] - sequence_lse;
    }
}

__global__ void token_doorbell_device_kernel(uint32_t *mapped, const uint32_t *token,
        const float *logprob, uint32_t vocab) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint32_t value = *token;
        if (value < vocab && isfinite(*logprob)) {
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(mapped), "r"(value) : "memory");
        }
    }
}

}
