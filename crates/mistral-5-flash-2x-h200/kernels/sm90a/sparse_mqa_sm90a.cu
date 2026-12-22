#include "h200_engine_api.h"
#include "sparse_pages_sm90a.cuh"
#include "common_sm90a.cuh"
#include "bulk_copy_sm90a.cuh"
#include "tensor_core_sm90a.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

namespace {

constexpr uint64_t kWorkspaceCap = 256ull * 1024ull * 1024ull;
constexpr int kIndexerRow = 132;
constexpr int kKvRow = 528;
constexpr int kMaxTopk = 2048;
constexpr int kRadixThreads = 512;
constexpr int kTileTokens = 8;
constexpr int kMaxSplits = 128;
constexpr int kMinTokPerSplit = 32;
constexpr int kTargetTokPerSplit = 64;

__device__ __forceinline__ float load_scale(const uint8_t* row, int offset) {
    return *reinterpret_cast<const float*>(row + offset);
}

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr float kInvSqrt256Log2e = 0.0625f * kLog2e;

__device__ __forceinline__ float sp_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void find_radix_bucket(
    const uint32_t* hist, int buckets, uint32_t remaining,
    uint32_t* warp_totals, uint32_t* warp_offsets,
    uint32_t* chosen_bucket, uint32_t* chosen_excl
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base = tid * 4;
    const uint32_t h0 = base < buckets ? hist[base] : 0u;
    const uint32_t h1 = (base + 1) < buckets ? hist[base + 1] : 0u;
    const uint32_t h2 = (base + 2) < buckets ? hist[base + 2] : 0u;
    const uint32_t h3 = (base + 3) < buckets ? hist[base + 3] : 0u;
    const uint32_t s0 = h0;
    const uint32_t s1 = s0 + h1;
    const uint32_t s2 = s1 + h2;
    const uint32_t s3 = s2 + h3;

    uint32_t warp_incl = s3;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, warp_incl, offset);
        if (lane >= offset) {
            warp_incl += prev;
        }
    }
    if (lane == 31) {
        warp_totals[warp] = warp_incl;
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t wt = lane < 16 ? warp_totals[lane] : 0u;
        const uint32_t total_check = h200_warp_reduce_add_u32(wt);
        uint32_t scan = wt;
        #pragma unroll
        for (int offset = 1; offset < 16; offset <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, scan, offset);
            if (lane >= offset) {
                scan += prev;
            }
        }
        if (lane < 16) {
            warp_offsets[lane] = scan - wt;
        }
        if (lane == 0) {
            *chosen_bucket = 0u;
            *chosen_excl = total_check;
        }
    }
    __syncthreads();

    const uint32_t thread_excl = warp_offsets[warp] + (warp_incl - s3);
    const uint32_t vals[4] = {s0, s1, s2, s3};
    const uint32_t hs[4] = {h0, h1, h2, h3};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int b = base + j;
        if (b < buckets) {
            const uint32_t incl = thread_excl + vals[j];
            const uint32_t excl = incl - hs[j];
            if (excl < remaining && incl >= remaining) {
                *chosen_bucket = static_cast<uint32_t>(b);
                *chosen_excl = excl;
            }
        }
    }
    __syncthreads();
}

H200Status launch_status() {
    return cudaGetLastError() == cudaSuccess ? H200_OK : H200_ERR_CUDA;
}

bool pointer_aligned(const void* pointer, size_t alignment) {
    return (reinterpret_cast<uintptr_t>(pointer) & (alignment - 1u)) == 0u;
}

struct H200PageRef {
    uint64_t logical;
    uint64_t generation;
    uint32_t physical;
    uint32_t tokens;
};

__device__ __forceinline__ const H200PageRef* sparse_page_table(const H200PageGroup& pages, int row) {
    const int table = pages.count == 1 ? 0 : (pages.width == 1 ? row : row / pages.width);
    return static_cast<const H200PageRef*>(pages.tables[table]);
}

__device__ __forceinline__ void issue_aligned_tile(
    uint8_t* kv, float4* scale, const uint8_t* pool, const H200PageRef* pages,
    const uint32_t* indices, int begin, int end, uint32_t page_tokens,
    uint32_t shift, uint32_t page_bytes, uint32_t token_bytes, uint32_t offset, int dcp
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int token = begin + warp;
    if (token < end) {
        const uint32_t pos = (indices ? indices[token] : static_cast<uint32_t>(token)) >> dcp;
        const uint32_t page = shift < 32u ? pos >> shift : pos / page_tokens;
        const uint32_t within = pos - page * page_tokens;
        const uint8_t* src = pool + static_cast<size_t>(pages[page].physical) * page_bytes +
            static_cast<size_t>(within) * token_bytes + offset;
        h200_cp_async_cg_16(kv + warp * 512 + lane * 16, src + lane * 16);
        if (!lane) h200_cp_async_cg_16(scale + warp, src + 512);
    }
    h200_cp_async_commit();
}

__device__ __forceinline__ float4 aligned_unpack(uint32_t word) {
    const float2 a = h200_fp8x2_to_f32x2(static_cast<uint16_t>(word));
    const float2 b = h200_fp8x2_to_f32x2(static_cast<uint16_t>(word >> 16));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float aligned_update(float sum, float v, float old, float weight) {
    return old == 1.0f ? fmaf(weight, v, sum) : fmaf(sum, old, weight * v);
}

template <int HeadsPerBlock>
__global__ void __launch_bounds__(256, 2) sparse_attention_paged_d256_kernel(
    const uint16_t* query, const uint8_t* pool, const __grid_constant__ H200PageGroup tables,
    const uint32_t* indices, const int* count_per_row, int max_count,
    uint32_t page_tokens, uint32_t shift, uint32_t page_bytes, uint32_t token_bytes,
    uint32_t offset, int dcp, float* output, float* max_logits, float* log_sum_exps,
    int heads, int splits
) {
    static_assert(HeadsPerBlock == 8 || HeadsPerBlock == 16);
    constexpr int nheads = HeadsPerBlock / 8;
    constexpr int grain = HeadsPerBlock == 8 ? 16 : kMinTokPerSplit;
    __shared__ __align__(16) uint8_t kv_tiles[2][kTileTokens * 512];
    __shared__ float4 sc_tiles[2][kTileTokens];
    __shared__ float4 expanded[2][kTileTokens * 128];
    __shared__ float4 factors[2][kTileTokens];
    const int split = blockIdx.x;
    const int groups = heads / HeadsPerBlock;
    const int row = blockIdx.y / groups;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head = (blockIdx.y - row * groups) * HeadsPerBlock + warp;
    const size_t stat = (static_cast<size_t>(row) * splits + split) * heads + head;
    const int raw = count_per_row ? count_per_row[row] : max_count;
    const int count = min(max_count, max(0, raw));
    const int active = min(splits, (count + grain - 1) / grain);
    if (split >= active && split != 0) return;
    const int stride = active ? (count + active - 1) / active : 0;
    const int begin = split * stride;
    const int end = min(count, begin + stride);
    if (begin >= end) {
        #pragma unroll
        for (int h = 0; h < nheads; ++h) {
            const size_t idx = stat + h * 8;
            if (!split) {
                const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                h200_store_f4(output + idx * 256 + lane * 8, zero);
                h200_store_f4(output + idx * 256 + lane * 8 + 4, zero);
            }
            if (!lane) {
                max_logits[idx] = -INFINITY;
                log_sum_exps[idx] = -INFINITY;
            }
        }
        return;
    }
    const H200PageRef* pages = sparse_page_table(tables, row);
    const uint32_t* selected = indices ? indices + static_cast<size_t>(row) * max_count : nullptr;
    issue_aligned_tile(kv_tiles[0], sc_tiles[0], pool, pages, selected, begin, end,
        page_tokens, shift, page_bytes, token_bytes, offset, dcp);
    float4 q[nheads][2];
    float4 acc[nheads][2];
    float peak[nheads], sum[nheads];
    #pragma unroll
    for (int h = 0; h < nheads; ++h) {
        const size_t index = static_cast<size_t>(row) * heads + head + h * 8;
        const auto* src = reinterpret_cast<const __nv_bfloat162*>(query + index * 256 + lane * 8);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 x = h200_bf16x2_to_f32x2(src[2 * j]);
            const float2 y = h200_bf16x2_to_f32x2(src[2 * j + 1]);
            q[h][j] = make_float4(x.x, x.y, y.x, y.y);
            acc[h][j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        peak[h] = -INFINITY;
        sum[h] = 0.0f;
    }
    int cur = 0;
    for (int t = begin; t < end; t += kTileTokens) {
        const int next = t + kTileTokens;
        if (next < end) {
            issue_aligned_tile(kv_tiles[cur ^ 1], sc_tiles[cur ^ 1], pool, pages, selected,
                next, end, page_tokens, shift, page_bytes, token_bytes, offset, dcp);
            h200_cp_async_wait<1>();
        } else {
            h200_cp_async_wait<0>();
        }
        __syncwarp();
        const int len = min(kTileTokens, end - t);
        if (warp < len) {
            const uint2* src = reinterpret_cast<const uint2*>(kv_tiles[cur] + warp * 512) + lane;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint2 raw = src[j * 32];
                expanded[cur][warp * 128 + j * 64 + lane] = aligned_unpack(raw.x);
                expanded[cur][warp * 128 + j * 64 + 32 + lane] = aligned_unpack(raw.y);
            }
            if (!lane) {
                const float4 s = sc_tiles[cur][warp];
                factors[cur][warp] = make_float4(s.x * kInvSqrt256Log2e, s.y * kInvSqrt256Log2e, s.z, s.w);
            }
        }
        __syncthreads();
        #pragma unroll 2
        for (int slot = 0; slot < len; ++slot) {
            const float4 s = factors[cur][slot];
            const float ks = lane < 16 ? s.x : s.y;
            const float vs = lane < 16 ? s.z : s.w;
            float dot[nheads] = {};
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float4 k = expanded[cur][slot * 128 + j * 32 + lane];
                #pragma unroll
                for (int h = 0; h < nheads; ++h) {
                    dot[h] = fmaf(q[h][j].x, k.x, dot[h]);
                    dot[h] = fmaf(q[h][j].y, k.y, dot[h]);
                    dot[h] = fmaf(q[h][j].z, k.z, dot[h]);
                    dot[h] = fmaf(q[h][j].w, k.w, dot[h]);
                }
            }
            bool valid[nheads];
            float old[nheads], weight[nheads];
            #pragma unroll
            for (int h = 0; h < nheads; ++h) {
                const float logit = h200_warp_reduce_sum(dot[h] * ks);
                const bool higher = logit > peak[h];
                valid[h] = isfinite(logit);
                const float factor = sp_ex2_approx(-fabsf(logit - peak[h]));
                old[h] = higher ? factor : 1.0f;
                weight[h] = higher ? vs : factor * vs;
                if (valid[h]) {
                    if (higher) peak[h] = logit;
                    sum[h] = fmaf(sum[h], old[h], higher ? 1.0f : factor);
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float4 v = expanded[cur][slot * 128 + 64 + j * 32 + lane];
                #pragma unroll
                for (int h = 0; h < nheads; ++h) {
                    if (valid[h]) {
                        float4& value = acc[h][j];
                        value.x = aligned_update(value.x, v.x, old[h], weight[h]);
                        value.y = aligned_update(value.y, v.y, old[h], weight[h]);
                        value.z = aligned_update(value.z, v.z, old[h], weight[h]);
                        value.w = aligned_update(value.w, v.w, old[h], weight[h]);
                    }
                }
            }
        }
        cur ^= 1;
    }
    #pragma unroll
    for (int h = 0; h < nheads; ++h) {
        const size_t idx = stat + h * 8;
        const bool positive = sum[h] > 0.0f;
        const float inv = positive ? 1.0f / sum[h] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float4 v = acc[h][j];
            h200_store_f4(output + idx * 256 + lane * 8 + j * 4,
                make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv));
        }
        if (!lane) {
            const float m = peak[h] * kLn2;
            max_logits[idx] = positive ? m : -INFINITY;
            log_sum_exps[idx] = positive ? m + logf(sum[h]) : -INFINITY;
        }
    }
}

__global__ void __launch_bounds__(256) sparse_mqa_combine_paged_d256_kernel(
    const float* partial_out, const float* partial_max, const float* partial_lse,
    const int* count_per_row, int max_count,
    float* output, float* max_logits, float* log_sum_exps,
    int rows, int heads, int splits, int min_tok_per_split
) {
    __shared__ float warp_stats[4];
    __shared__ float s_lse[kMaxSplits];
    __shared__ float s_weights[kMaxSplits];
    __shared__ float4 s_part[4][64];

    const int head = static_cast<int>(blockIdx.x);
    const int row_id = static_cast<int>(blockIdx.y);
    if (row_id >= rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int raw_count = count_per_row ? count_per_row[row_id] : max_count;
    const int count = raw_count < 0 ? 0 : (raw_count > max_count ? max_count : raw_count);
    const int eff_splits = count > 0 ? min(splits, (count + min_tok_per_split - 1) / min_tok_per_split) : 0;
    const size_t row_stat_base = static_cast<size_t>(row_id) * splits * heads;
    const size_t out_stat_idx = static_cast<size_t>(row_id) * heads + head;
    const size_t out_base = out_stat_idx * 256u;

    if (warp < 4) {
        float local_m = -INFINITY;
        float lse_s = -INFINITY;
        if (tid < eff_splits) {
            const size_t idx = row_stat_base + static_cast<size_t>(tid) * heads + head;
            local_m = partial_max[idx];
            lse_s = partial_lse[idx];
            s_lse[tid] = lse_s;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_m = fmaxf(local_m, __shfl_xor_sync(0xffffffffu, local_m, offset));
        }
        if (lane == 0) {
            warp_stats[warp] = local_m;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float wm = lane < 4 ? warp_stats[lane] : -INFINITY;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1) {
            wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, offset));
        }
        if (lane == 0) {
            warp_stats[0] = wm;
        }
    }
    __syncthreads();
    const float max_m = warp_stats[0];
    __syncthreads();
    if (!isfinite(max_m)) {
        if (tid == 0) {
            max_logits[out_stat_idx] = -INFINITY;
            log_sum_exps[out_stat_idx] = -INFINITY;
        }
        if (tid < 64) {
            h200_store_f4(output + out_base + tid * 4, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
        return;
    }

    if (warp < 4) {
        float w = 0.0f;
        if (tid < eff_splits) {
            const float lse_s = s_lse[tid];
            if (isfinite(lse_s)) {
                w = expf(lse_s - max_m);
            }
            s_weights[tid] = w;
        }
        w = h200_warp_reduce_sum(w);
        if (lane == 0) {
            warp_stats[warp] = w;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float ww = lane < 4 ? warp_stats[lane] : 0.0f;
        ww += __shfl_xor_sync(0xffffffffu, ww, 2);
        ww += __shfl_xor_sync(0xffffffffu, ww, 1);
        if (lane == 0) {
            warp_stats[0] = ww;
        }
    }
    __syncthreads();
    const float total_w = warp_stats[0];
    if (!(total_w > 0.0f) || !isfinite(total_w)) {
        if (tid == 0) {
            max_logits[out_stat_idx] = -INFINITY;
            log_sum_exps[out_stat_idx] = -INFINITY;
        }
        if (tid < 64) {
            h200_store_f4(output + out_base + tid * 4, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
        return;
    }
    const float inv_total_w = 1.0f / total_w;
    if (tid == 0) {
        max_logits[out_stat_idx] = max_m;
        log_sum_exps[out_stat_idx] = max_m + logf(total_w);
    }
    if (tid < eff_splits) {
        s_weights[tid] *= inv_total_w;
    }
    __syncthreads();

    const int g = tid >> 6;
    const int d_idx = tid & 63;
    const int d4 = d_idx * 4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = g; s < eff_splits; s += 4) {
        const float ws = s_weights[s];
        if (ws != 0.0f) {
            const size_t idx = row_stat_base + static_cast<size_t>(s) * heads + head;
            const float4 pv = h200_load_f4(partial_out + idx * 256u + d4);
            acc.x = fmaf(ws, pv.x, acc.x);
            acc.y = fmaf(ws, pv.y, acc.y);
            acc.z = fmaf(ws, pv.z, acc.z);
            acc.w = fmaf(ws, pv.w, acc.w);
        }
    }
    s_part[g][d_idx] = acc;
    __syncthreads();
    if (g == 0) {
        const float4 p1 = s_part[1][d_idx];
        const float4 p2 = s_part[2][d_idx];
        const float4 p3 = s_part[3][d_idx];
        h200_store_f4(
            output + out_base + d4,
            make_float4(
                acc.x + p1.x + p2.x + p3.x,
                acc.y + p1.y + p2.y + p3.y,
                acc.z + p1.z + p2.z + p3.z,
                acc.w + p1.w + p2.w + p3.w));
    }
}

#include "sparse_attention_packed_sm90a.cuh"
#include "sparse_attention_ordered_sm90a.cuh"

__device__ __forceinline__ uint32_t sp_order_score(float score) {
    const uint32_t bits = __float_as_uint(score);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ int dcp_peer_rank(const uint64_t* peer, uint64_t key) {
    static_assert(kMaxTopk == 2048);
    int rank = 0;
    #pragma unroll
    for (int stride = kMaxTopk >> 1; stride; stride >>= 1) {
        if (peer[rank + stride - 1] > key) rank += stride;
    }
    return peer[kMaxTopk - 1] > key ? kMaxTopk : rank;
}

__global__ void __launch_bounds__(256) merge_sorted_dcp_kernel(
    const uint32_t* index0, const float* scores0, const uint32_t* index1, const float* scores1,
    uint32_t* indices, float* scores, int* total, uint32_t owner, uint32_t* owned, int* count
) {
    __shared__ uint64_t sorted[2][kMaxTopk];
    __shared__ uint32_t counts[8];
    const int tid = threadIdx.x;
    #pragma unroll
    for (int rank = 0; rank < 2; ++rank) {
        const uint32_t* positions = rank ? index1 : index0;
        const float* values = rank ? scores1 : scores0;
        #pragma unroll
        for (int i = tid; i < kMaxTopk; i += 256) {
            const uint32_t pos = positions[i];
            const float score = values[i];
            const uint32_t global = pos * 2u + rank;
            sorted[rank][i] = pos == UINT32_MAX || isnan(score) ? 0u :
                (static_cast<uint64_t>(sp_order_score(score)) << 32) | ~global;
        }
    }
    __syncthreads();
    uint32_t hits = 0;
    #pragma unroll
    for (int rank = 0; rank < 2; ++rank) {
        #pragma unroll 2
        for (int i = tid; i < kMaxTopk; i += 256) {
            const uint64_t key = sorted[rank][i];
            if (key) {
                const int slot = i + dcp_peer_rank(sorted[rank ^ 1], key);
                if (slot < kMaxTopk) {
                    const uint32_t pos = ~static_cast<uint32_t>(key);
                    const uint32_t code = static_cast<uint32_t>(key >> 32);
                    indices[slot] = pos;
                    scores[slot] = __uint_as_float((code >> 31) ? code ^ 0x80000000u : ~code);
                    if (rank == owner) owned[i] = pos;
                    hits += 1u + (static_cast<uint32_t>(rank == owner) << 12);
                }
            }
        }
    }
    hits = h200_warp_reduce_add_u32(hits);
    if (!(tid & 31)) counts[tid >> 5] = hits;
    __syncthreads();
    if (tid < 32) {
        const uint32_t sums = h200_warp_reduce_add_u32(tid < 8 ? counts[tid] : 0u);
        if (!tid) {
            *total = static_cast<int>(sums & 4095u);
            *count = static_cast<int>(sums >> 12);
        }
    }
}

constexpr int kIndexerQueries = 4;
constexpr int kIndexerPositions = 128;
constexpr int kIndexerHistTile = 8192;
constexpr int kIndexerTile = 2048;
constexpr int kIndexerLimit = 1048576;
static_assert(kIndexerLimit == kIndexerTile * kRadixThreads);

__global__ void indexer_max_context_kernel(
    const uint32_t* contexts, int rows, uint32_t limit, uint32_t* result
) {
    __shared__ uint32_t maxima[8];
    uint32_t n = 0;
    for (int row = threadIdx.x; row < rows; row += 256) {
        n = max(n, contexts[row]);
    }
    n = __reduce_max_sync(0xffffffffu, n);
    if ((threadIdx.x & 31) == 0) {
        maxima[threadIdx.x >> 5] = n;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        n = __reduce_max_sync(0xffffffffu, threadIdx.x < 8 ? maxima[threadIdx.x] : 0u);
        if (threadIdx.x == 0) {
            *result = min(limit, n);
        }
    }
}

template <bool Step>
__device__ __forceinline__ uint32_t indexer_load_lane(const uint8_t* input, int lane) {
    if constexpr (Step) {
        const int index = ((lane & 3) << 3) | ((lane >> 1) & 6) | (lane >> 4);
        const uint32_t raw = reinterpret_cast<const uint32_t*>(input)[index];
        const uint32_t pair = __byte_perm(raw, __shfl_xor_sync(0xffffffffu, raw, 4),
            (lane & 4) ? 0x3715 : 0x6240);
        return __byte_perm(pair, __shfl_xor_sync(0xffffffffu, pair, 8),
            (lane & 8) ? 0x3276 : 0x5410);
    }
    return reinterpret_cast<const uint32_t*>(input)[lane];
}

template <bool Step>
__global__ void __launch_bounds__(256) indexer_gather_pages_kernel(
    const H200PageRef* pages, const uint8_t* pool, uint32_t page_tokens,
    uint32_t page_bytes, uint32_t row_bytes, uint32_t offset,
    const uint32_t* max_context, uint32_t* packed, float* scales
) {
    const uint32_t position = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (position >= *max_context) {
        return;
    }
    const uint32_t page = position / page_tokens;
    const size_t within = position - page * page_tokens;
    const uint8_t* key = pool + static_cast<size_t>(pages[page].physical) * page_bytes +
        within * row_bytes + offset;
    const int lane = threadIdx.x & 31;
    packed[position * 32u + lane] = indexer_load_lane<Step>(key, lane);
    if (!lane) {
        scales[position] = load_scale(key, 128);
    }
}

template <bool Step>
__device__ __forceinline__ float4 indexer_unpack_lane(uint32_t word, float scale) {
    const float2 a = h200_fp8x2_to_f32x2(static_cast<uint16_t>(word));
    const float2 b = h200_fp8x2_to_f32x2(static_cast<uint16_t>(word >> 16));
    if constexpr (Step) {
        return make_float4(a.x * scale, a.y * scale, b.x * scale, b.y * scale);
    }
    return make_float4(a.x, a.y, b.x, b.y);
}

template <bool Step>
__device__ __forceinline__ float4 indexer_query_lane(uint32_t word, float scale, bool prescaled) {
    return Step || prescaled ? indexer_unpack_lane<true>(word, scale)
                             : indexer_unpack_lane<false>(word, 1.0f);
}

template <bool Step>
__device__ __forceinline__ float indexer_local_dot(float4 q, float4 k) {
    float dot;
    if constexpr (Step) {
        dot = (__fmul_rn(q.x, k.x) + __fmul_rn(q.z, k.z)) +
              (__fmul_rn(q.y, k.y) + __fmul_rn(q.w, k.w));
    } else {
        dot = fmaf(q.x, k.x, 0.0f);
        dot = fmaf(q.y, k.y, dot);
        dot = fmaf(q.z, k.z, dot);
        dot = fmaf(q.w, k.w, dot);
    }
    return dot;
}

template <bool Step>
__device__ __forceinline__ float indexer_dot_lane(float4 q, float4 k) {
    return h200_warp_reduce_sum(indexer_local_dot<Step>(q, k));
}

struct IndexerGatheredKeys {
    static constexpr bool kPaged = false;
    const uint32_t* packed;
    const float* scales;
};

struct IndexerPagedKeys {
    static constexpr bool kPaged = true;
    H200PageGroup tables;
    const uint8_t* pool;
    uint32_t page_tokens;
    uint32_t page_bytes;
    uint32_t row_bytes;
    uint32_t offset;
    int first_row;
    int first_panel;
    int panels;
    uint32_t positions;
};

template <bool Step, class Keys>
__global__ void __launch_bounds__(256) indexer_score_shared_kernel(
    const __grid_constant__ Keys source,
    const uint32_t* contexts, const uint8_t* query,
    const float* query_scales, const float* head_weights,
    uint32_t limit, int rows, uint32_t pitch, uint32_t* scores, int prescaled_rows
) {
    __shared__ float4 q[kIndexerQueries][8][32];
    __shared__ float2 weights[kIndexerQueries][8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    int row = blockIdx.y * kIndexerQueries;
    int row_end = min(rows, row + kIndexerQueries);
    const H200PageRef* pages = nullptr;
    uint32_t positions = kIndexerPositions;
    if constexpr (Keys::kPaged) {
        const int panel = source.first_panel + blockIdx.y;
        const int sequence = panel / source.panels;
        const int width = source.tables.width;
        const int first = sequence * width + (panel - sequence * source.panels) * kIndexerQueries;
        row = max(0, first - source.first_row);
        row_end = min(rows, min(first + kIndexerQueries, (sequence + 1) * width) - source.first_row);
        prescaled_rows += sequence * width - source.first_row;
        pages = sparse_page_table(source.tables, source.first_row + row);
        positions = source.positions;
    }
    const int n = row_end - row;
    const uint32_t base = blockIdx.x * positions;
    uint32_t end = 0;
    #pragma unroll
    for (int r = 0; r < kIndexerQueries; ++r) {
        if (r < n) {
            end = max(end, contexts[row + r]);
        }
    }
    end = min(limit, end);
    if (base >= end) {
        return;
    }
    if (tid < n * 8) {
        weights[tid >> 3][tid & 7] =
            make_float2(query_scales[row * 8 + tid], head_weights[row * 8 + tid]);
    }
    const int head = tid >> 5;
    for (int r = 0; r < n; ++r) {
        const int i = (row + r) * 8 + head;
        const uint32_t word = indexer_load_lane<Step>(query + i * 128, lane);
        q[r][head][lane] = indexer_query_lane<Step>(word, query_scales[i], row + r < prescaled_rows);
    }
    __syncthreads();
    #pragma unroll 1
    for (uint32_t first = base + head * 4u; first < min(end, base + positions);
         first += 32u) {
        float4 keys[4];
        float scales[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t position = min(first + i, end - 1u);
            uint32_t word;
            if constexpr (Keys::kPaged) {
                const uint32_t page = position / source.page_tokens;
                const size_t within = position - page * source.page_tokens;
                const uint8_t* k = source.pool + static_cast<size_t>(pages[page].physical) * source.page_bytes +
                    within * source.row_bytes + source.offset;
                word = indexer_load_lane<Step>(k, lane);
                scales[i] = load_scale(k, 128);
            } else {
                word = source.packed[position * 32u + lane];
                scales[i] = source.scales[position];
            }
            keys[i] = indexer_unpack_lane<Step>(word, scales[i]);
        }
        #pragma unroll 1
        for (int r = 0; r < n; ++r) {
            float result[4] = {};
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float4 qv = q[r][h][lane];
                const float2 weight = weights[r][h];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float dot = indexer_dot_lane<Step>(qv, keys[i]);
                    if constexpr (!Step) {
                        dot *= row + r < prescaled_rows ? scales[i] : weight.x * scales[i];
                    }
                    result[i] = fmaf(fmaxf(dot, 0.0f), weight.y, result[i]);
                }
            }
            if (!lane) {
                uint32_t bits[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float scaled = result[i] * 0.03125f;
                    if constexpr (Step) {
                        scaled = scaled == 0.0f ? 0.0f : scaled;
                    }
                    bits[i] = isnan(scaled) ? 0u : sp_order_score(scaled);
                }
                uint32_t* dst = scores + static_cast<size_t>(row + r) * pitch + first;
                *reinterpret_cast<uint4*>(dst) = make_uint4(bits[0], bits[1], bits[2], bits[3]);
            }
        }
    }
}

constexpr uint32_t kCompactPosition = 0x80000000u;

__device__ __forceinline__ uint32_t indexer_segment_size(
    const uint32_t* sizes, uint32_t row, uint32_t start, uint32_t pitch
) {
    return sizes ? sizes[row * ((pitch + 1023u) >> 10) + (start >> 10)] : 1024u;
}

template <int Shift>
__global__ void __launch_bounds__(256) indexer_histogram_kernel(
    const uint32_t* scores, const uint32_t* contexts, uint32_t limit, uint32_t pitch,
    const uint2* cut, uint32_t* histogram, const uint32_t* sizes
) {
    constexpr uint32_t buckets = Shift ? 2048u : 1024u;
    constexpr uint32_t mask = ~((buckets - 1u) << Shift) & ~(static_cast<uint32_t>(1u << Shift) - 1u);
    __shared__ uint32_t hist[buckets];
    const uint32_t row = blockIdx.y;
    const uint32_t start = blockIdx.x * kIndexerHistTile;
    const uint32_t end = min(min(contexts[row], limit), start + kIndexerHistTile);
    if (start >= end) {
        return;
    }
    const uint32_t prefix = Shift == 21 ? 0u : cut[row].x;
    for (int i = threadIdx.x; i < static_cast<int>(buckets); i += 256) {
        hist[i] = 0;
    }
    __syncthreads();
    const uint32_t* src = scores + static_cast<size_t>(row) * pitch;
    static_assert(kIndexerHistTile == 8 * 1024);
    const uint32_t part = start + (threadIdx.x >> 5) * 1024u;
    const uint32_t lane = threadIdx.x & 31;
    if (part < end) {
        const uint32_t live = min(1024u, end - part);
        const uint32_t n = min(live, indexer_segment_size(sizes, row, part, pitch));
        for (uint32_t i = lane; i < n; i += 32) {
            const uint32_t key = ~src[part + i];
            if ((key & mask) == prefix) {
                atomicAdd(hist + ((key >> Shift) & (buckets - 1u)), 1u);
            }
        }
        if (!lane && live > n && prefix == mask) atomicAdd(hist + buckets - 1u, live - n);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < static_cast<int>(buckets); i += 256) {
        if (hist[i]) {
            atomicAdd(histogram + row * 2048u + i, hist[i]);
        }
    }
}

template <int Shift>
__global__ void __launch_bounds__(kRadixThreads) indexer_cut_kernel(
    uint32_t* histogram, uint2* cut, const uint32_t* contexts
) {
    __shared__ uint32_t totals[16], offsets[16], bucket, below;
    const uint32_t row = blockIdx.x;
    uint32_t* hist = histogram + row * 2048u;
    const uint2 prior = Shift == 21
        ? make_uint2(0, min(contexts[row], static_cast<uint32_t>(kMaxTopk))) : cut[row];
    find_radix_bucket(hist, Shift ? 2048 : 1024, prior.y, totals, offsets, &bucket, &below);
    if (!threadIdx.x) {
        cut[row] = make_uint2(prior.x | (bucket << Shift), prior.y - below);
    }
    if constexpr (Shift != 0) {
        reinterpret_cast<uint4*>(hist)[threadIdx.x] = make_uint4(0, 0, 0, 0);
    }
}

__device__ const uint16_t kIndexerErrorUnits[128] = {
    0, 225, 449, 673, 897, 1121, 1345, 1569, 1793, 1569, 1345, 1121, 897, 673, 449, 225,
    17, 449, 897, 1345, 1793, 1345, 897, 449, 33, 897, 1793, 897, 49, 897, 1793, 897,
    65, 1793, 81, 1793, 97, 1793, 113, 1793, 129, 145, 161, 177, 193, 209, 225, 241,
    257, 289, 321, 353, 385, 417, 449, 481, 513, 577, 641, 705, 769, 833, 897, 961,
    1025, 897, 769, 641, 513, 385, 257, 129, 17, 257, 513, 769, 1025, 769, 513, 257,
    33, 513, 1025, 513, 49, 513, 1025, 513, 65, 1026, 81, 1026, 97, 1026, 113, 1026,
    129, 145, 161, 177, 193, 209, 225, 241, 257, 289, 321, 353, 385, 417, 449, 481,
    513, 577, 641, 705, 769, 833, 897, 961, 1025, 1153, 1281, 1409, 1537, 1665, 1793, 0,
};

struct alignas(16) IndexerScreenQuery {
    float factor[8];
    float radius;
};

constexpr size_t kScreenQueryBytes = sizeof(IndexerScreenQuery) + 2048u;

__device__ __forceinline__ bool indexer_safe_scale(float scale) {
    const uint32_t bits = __float_as_uint(scale);
    return bits >= (95u << 23) && bits <= (159u << 23) && !(bits & 0x7fffffu);
}

__device__ __forceinline__ uint32_t indexer_coarse_pair(float x) {
    if ((__float_as_uint(x) & 0x7fffffffu) >= 0x7f800000u) {
        return 0x10000u;
    }
    const int hi = __float2int_rn(x * 0.25f);
    const int lo = __float2int_rn((x - 4.0f * hi) * 32.0f);
    return (hi & 255) | ((lo & 255) << 8);
}

__device__ __forceinline__ uint2 indexer_pack_split(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const uint32_t x = __byte_perm(a, b, 0x5410);
    const uint32_t y = __byte_perm(c, d, 0x5410);
    return make_uint2(__byte_perm(x, y, 0x6420), __byte_perm(x, y, 0x7531));
}

template <bool Step>
__global__ void __launch_bounds__(256) indexer_prepare_screen_kernel(
    const uint8_t* query, const float* scales, const float* weights,
    IndexerScreenQuery* prepared
) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const int h = row * 8 + (tid >> 5);
    const int lane = tid & 31;
    const uint32_t word = indexer_load_lane<Step>(query + h * 128, lane);
    const float4 q = indexer_unpack_lane<false>(word, 1.0f);
    const uint32_t a = indexer_coarse_pair(q.x);
    const uint32_t b = indexer_coarse_pair(q.y);
    const uint32_t c = indexer_coarse_pair(q.z);
    const uint32_t d = indexer_coarse_pair(q.w);
    const uint2 split = indexer_pack_split(a, b, c, d);
    const int dst = tid ^ ((tid >> 3) & 28);
    uint32_t* panels = reinterpret_cast<uint32_t*>(prepared + gridDim.x);
    const int packed_row = (row | 3) < static_cast<int>(gridDim.x) ? row ^ (tid >> 6) : row;
    panels[packed_row * 256 + dst] = split.x;
    panels[(gridDim.x + packed_row) * 256 + dst] = split.y;
    const float weight = weights[h];
    const uint32_t magnitude = __float_as_uint(weight) & 0x7fffffffu;
    const bool finite_weight = magnitude == 0u ||
        (magnitude >= (111u << 23) && magnitude <= (143u << 23));
    const bool unsafe = __syncthreads_or(((a | b | c | d) >> 16) ||
        !indexer_safe_scale(scales[h]) || !finite_weight);
    const unsigned units = kIndexerErrorUnits[word & 127u] + kIndexerErrorUnits[(word >> 8) & 127u] +
        kIndexerErrorUnits[(word >> 16) & 127u] + kIndexerErrorUnits[(word >> 24) & 127u];
    const unsigned bound = __reduce_add_sync(0xffffffffu, units);
    __shared__ float head_radius[8];
    const float factor = unsafe ? 0.0f : weight * scales[h];
    if (!lane) {
        prepared[packed_row].factor[tid >> 5] = factor * 0.125f;
        head_radius[tid >> 5] = fabsf(factor) * (bound * (1.0f / 256.0f));
    }
    __syncthreads();
    if (tid < 32) {
        const float total = h200_warp_reduce_sum(tid < 8 ? head_radius[tid] : 0.0f);
        if (!tid) {
            prepared[row].radius = unsafe ? INFINITY : total;
        }
    }
}

template <int Add>
__device__ __forceinline__ void indexer_mma_s8(
    int (&acc)[32], uint64_t a_desc, uint64_t b_desc
) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34;"
        : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3]),
          "+r"(acc[4]), "+r"(acc[5]), "+r"(acc[6]), "+r"(acc[7]),
          "+r"(acc[8]), "+r"(acc[9]), "+r"(acc[10]), "+r"(acc[11]),
          "+r"(acc[12]), "+r"(acc[13]), "+r"(acc[14]), "+r"(acc[15]),
          "+r"(acc[16]), "+r"(acc[17]), "+r"(acc[18]), "+r"(acc[19]),
          "+r"(acc[20]), "+r"(acc[21]), "+r"(acc[22]), "+r"(acc[23]),
          "+r"(acc[24]), "+r"(acc[25]), "+r"(acc[26]), "+r"(acc[27]),
          "+r"(acc[28]), "+r"(acc[29]), "+r"(acc[30]), "+r"(acc[31])
        : "l"(a_desc), "l"(b_desc), "n"(Add) : "memory");
}

template <int Add>
__device__ __forceinline__ void indexer_mma_dot(
    int (&acc)[32], const uint32_t* a, const uint32_t* b
) {
    indexer_mma_s8<Add>(acc,
        h200_tensor::descriptor_sw128(a, 16, 1024),
        h200_tensor::descriptor_sw128(b, 16, 1024));
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        indexer_mma_s8<1>(acc,
            h200_tensor::descriptor_sw128(a + 8 * i, 16, 1024),
            h200_tensor::descriptor_sw128(b + 8 * i, 16, 1024));
    }
}

__device__ __forceinline__ float indexer_scatter_quad(float a, float b, float c, float d, int quad, bool packed) {
    if (packed) {
        const float x = a + __shfl_xor_sync(0xffffffffu, b, 1);
        const float y = c + __shfl_xor_sync(0xffffffffu, d, 1);
        return x + __shfl_xor_sync(0xffffffffu, y, 2);
    }
    const bool odd = (quad & 1) != 0;
    const float x = (odd ? b : a) + __shfl_xor_sync(0xffffffffu, odd ? a : b, 1);
    const float y = (odd ? d : c) + __shfl_xor_sync(0xffffffffu, odd ? c : d, 1);
    return (quad < 2 ? x : y) + __shfl_xor_sync(0xffffffffu, quad < 2 ? y : x, 2);
}

__device__ __forceinline__ void indexer_issue_queries(
    uint32_t* qh, uint32_t* ql, const IndexerScreenQuery* prepared,
    int rows, int row, int n, uint64_t* ready
) {
    const uint32_t* panels = reinterpret_cast<const uint32_t*>(prepared + rows);
    h200_mbarrier_expect_tx(ready, n * 2048u);
    h200_bulk_to_shared(qh, panels + row * 256, n * 1024u, ready);
    h200_bulk_to_shared(ql, panels + (rows + row) * 256, n * 1024u, ready);
}

constexpr int kScreenRows = 64;

constexpr bool indexer_screen_wins(int n, uint32_t limit) {
    return n >= 8 && (limit > 8192u || (n >= 64 && limit >= 5120u) ||
        (n >= 128 && limit >= 3584u));
}

__device__ __forceinline__ int indexer_bucket_base(float radius) {
    const int exponent = static_cast<int>(__float_as_uint(radius) >> 23);
    return min(240, max(0, exponent - 13)) << 6;
}

__device__ __forceinline__ uint32_t indexer_lower_bucket(uint32_t order, float radius) {
    const uint32_t positive = 0u - (order >> 31);
    const int magnitude = static_cast<int>(((order ^ ~positive) >> 17) & 16383u);
    const uint32_t slot = min(1023, max(0, magnitude - indexer_bucket_base(radius)));
    return (1024u + slot) ^ (positive & 2047u);
}

__device__ __forceinline__ uint32_t indexer_lower_edge(uint32_t bucket, float radius) {
    const uint32_t base = indexer_bucket_base(radius);
    if (bucket == 2047u) return 0u;
    if (bucket == 1023u) return 0x80000000u;
    return bucket < 1023u ? (16384u + base + 1023u - bucket) << 17
                           : (16383u - (base + bucket - 1024u)) << 17;
}

__host__ __device__ constexpr uint32_t indexer_screen_pair_word(uint32_t position) {
    return (position & ~1023u) + ((position >> 1) & 504u) + (position & 7u);
}

__device__ __forceinline__ uint32_t indexer_screen_flags(const uint32_t* data, uint32_t lower) {
    const uint4 a = h200_load_u4(data);
    const uint4 b = h200_load_u4(data + 4);
    const uint32_t items[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t bits = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t item = items[i];
        bits |= static_cast<uint32_t>((item << 16) >= lower) << i;
        bits |= static_cast<uint32_t>(item >= lower) << (i + 8);
    }
    return bits;
}

template <bool PairBounds>
__global__ void __launch_bounds__(128) indexer_screen_kernel(
    const uint32_t* packed, const float* key_scales, const uint32_t* contexts,
    const IndexerScreenQuery* prepared, uint32_t limit, int rows, uint32_t pitch,
    uint32_t* scores, uint32_t* hist
) {
    __shared__ __align__(16) uint32_t smem[4 * 2048 + 256];
    __shared__ uint32_t split[256];
    __shared__ uint64_t ready;
    __shared__ __align__(16) float factors[kScreenRows][8];
    __shared__ float radii[kScreenRows], scales[64];
    __shared__ uint32_t visible_rows[kScreenRows];
    const uint32_t start = blockIdx.x * 64u;
    const int first_row = blockIdx.y * kScreenRows;
    const int last_row = min(rows, first_row + kScreenRows);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    uint32_t longest = 0;
    #pragma unroll
    for (int i = 0; i < kScreenRows; i += 32) {
        const int r = first_row + i + lane;
        if (r < last_row) longest = max(longest, contexts[r]);
    }
    const uint32_t end = min(limit, __reduce_max_sync(0xffffffffu, longest));
    if (start >= end) return;
    const int quad = lane & 3;
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    uint32_t* kh = smem + (((1024u - addr) & 1023u) >> 2);
    uint32_t* kl = kh + 2048;
    uint32_t* qh = kl + 2048;
    uint32_t* ql = qh + 2048;
    if (!tid) {
        h200_mbarrier_init(&ready, 1u);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        indexer_issue_queries(qh, ql, prepared, rows, first_row, min(8, last_row - first_row), &ready);
    }
    static_assert(kScreenRows == 64);
    const int item = tid >> 1;
    const int side = (tid & 1) * 4;
    const auto& params = prepared[min(first_row + item, last_row - 1)];
    h200_store_f4(factors[item] + side, h200_load_f4(params.factor + side));
    if (tid < kScreenRows) {
        const int row = first_row + tid;
        radii[tid] = prepared[min(row, last_row - 1)].radius;
        visible_rows[tid] = row < last_row ? min(end, contexts[row]) : 0u;
        scales[tid] = key_scales[min(start + tid, end - 1u)];
    }
    const float magnitude = h200_fp8x2_to_f32x2(static_cast<uint16_t>(tid)).x;
    split[tid] = indexer_coarse_pair(magnitude);
    split[tid + 128] = indexer_coarse_pair(-magnitude);
    __syncthreads();
    uint32_t invalid = 0u;
    #pragma unroll 4
    for (int i = tid; i < 2048; i += 128) {
        const uint32_t pos = min(start + (i >> 5), end - 1u);
        const uint32_t word = packed[pos * 32 + lane];
        const uint32_t a = split[word & 255u];
        const uint32_t b = split[(word >> 8) & 255u];
        const uint32_t c = split[(word >> 16) & 255u];
        const uint32_t d = split[word >> 24];
        invalid |= a | b | c | d;
        const uint2 pair = indexer_pack_split(a, b, c, d);
        const int dst = i ^ ((i >> 3) & 28);
        kh[dst] = pair.x;
        kl[dst] = pair.y;
    }
    h200_tensor::proxy_fence();
    const bool unsafe = __syncthreads_or(invalid >> 16);
    #pragma unroll 1
    for (int row = first_row; row < last_row; row += 8) {
        const int n = min(8, last_row - row);
        const int phase = ((row - first_row) >> 3) & 1;
        if (n < 8) {
            for (int i = n * 256 + tid; i < 2048; i += 128) {
                qh[i] = 0;
                ql[i] = 0;
            }
        }
        const int local = row - first_row;
        h200_mbarrier_wait(&ready, phase);
        h200_tensor::proxy_fence();
        __syncthreads();
        int high[32] = {};
        int cross[32] = {};
        h200_tensor::fence();
        indexer_mma_dot<0>(high, kh, qh);
        indexer_mma_dot<0>(cross, kh, ql);
        indexer_mma_dot<1>(cross, kl, qh);
        h200_tensor::commit();
        h200_tensor::wait<0>();
        if (row + 8 < last_row) {
            __syncthreads();
            if (!tid) {
                indexer_issue_queries(qh, ql, prepared, rows, row + 8, min(8, last_row - row - 8), &ready);
            }
        }
        uint32_t first_upper[2] = {}, first_lower[2] = {};
        const bool grouped = PairBounds && start >= kMaxTopk;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t position = start + (tid >> 5) * 16 + (lane >> 2) + t * 8;
            const float scale = scales[position - start];
            #pragma unroll
            for (int base = 0; base < 8; base += 4) {
                float sum[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int reg = (base + i) * 4 + t * 2;
                    const float x = max(0, high[reg] * 128 + cross[reg]);
                    const float y = max(0, high[reg + 1] * 128 + cross[reg + 1]);
                    sum[i] = x * factors[local + base + i][2 * quad] +
                        y * factors[local + base + i][2 * quad + 1];
                }
                const float center = indexer_scatter_quad(
                    sum[0], sum[1], sum[2], sum[3], quad, row + base + 4 <= last_row);
                const int r = base + quad;
                const int dst = row + r;
                const uint32_t visible = visible_rows[local + r];
                const bool active = position < visible;
                const float radius = radii[local + r];
                uint32_t upper = 0, lower = 0;
                if (active) {
                    const bool ok = !unsafe && __float_as_uint(radius) < 0x7f800000u && indexer_safe_scale(scale);
                    const float lo = (center - radius) * (scale * 0.03125f);
                    const float hi = (center + radius) * (scale * 0.03125f);
                    lower = ok ? (lo == 0.0f ? 0x7fffffffu : sp_order_score(lo)) : 0u;
                    upper = ok ? (hi == 0.0f ? 0x80000000u : sp_order_score(hi)) : 0xffffffffu;
                    if (!grouped) {
                        atomicAdd(hist + dst * 2048u + indexer_lower_bucket(lower, radius), 1u);
                    }
                }
                if constexpr (PairBounds) {
                    if (!t) {
                        first_lower[base / 4] = lower;
                        first_upper[base / 4] = upper >> 16;
                    } else if (r < n && (position & ~15u) < end) {
                        if (grouped && position - 8u < visible) {
                            const uint32_t witness = max(first_lower[base / 4], lower);
                            atomicAdd(hist + dst * 2048u + indexer_lower_bucket(witness, radius), 1u);
                        }
                        const uint32_t word = indexer_screen_pair_word(position);
                        scores[static_cast<size_t>(dst) * pitch + word] =
                            first_upper[base / 4] | (upper & 0xffff0000u);
                    }
                } else if (active) {
                    scores[static_cast<size_t>(dst) * pitch + position] = upper;
                }
            }
        }
    }
    __syncthreads();
    if (!tid) h200_mbarrier_inval(&ready);
}

__host__ __device__ constexpr uint32_t indexer_recheck_slot(uint32_t position, uint32_t rank) {
    static_assert(kIndexerLimit == 1 << 20);
    return position | ((rank + 1u) << 20);
}

__host__ __device__ constexpr uint32_t indexer_recheck_position(uint32_t item) {
    return item & (kIndexerLimit - 1u);
}

template <bool Step, int Parts>
__global__ void __launch_bounds__(256, Parts == 1 ? 4 : 3) indexer_exact_candidates_kernel(
    const uint32_t* packed, const float* key_scales,
    const uint32_t* contexts, const uint8_t* query,
    const float* query_scales, const float* head_weights,
    uint32_t limit, uint32_t pitch, uint32_t* scores, const uint2* cut,
    const IndexerScreenQuery* prepared, int prescaled_rows, uint32_t* histogram, uint32_t* sizes
) {
    static_assert(Parts == 1 || Parts == 4);
    constexpr int kThreads = 256 / Parts;
    constexpr int kItems = 1024 / kThreads;
    __shared__ uint32_t slots[Parts * 1024], prefix[Parts];
    const int row = blockIdx.y;
    const uint32_t first = blockIdx.x * Parts * 1024u;
    const uint32_t end = min(contexts[row], limit);
    if (first >= end) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int part = tid / kThreads;
    const int local = Parts == 1 ? tid : tid & (kThreads - 1);
    const uint32_t start = first + part * 1024u;
    const uint32_t lower = indexer_lower_edge(cut[row].x >> 21, prepared[row].radius);
    uint32_t* dst = scores + static_cast<size_t>(row) * pitch;
    const uint32_t base = start + local * kItems;
    uint32_t bits = 0;
    if constexpr (Parts == 4) {
        if (base < end) {
            bits = indexer_screen_flags(dst + indexer_screen_pair_word(base), lower);
            bits &= (1u << min(16u, end - base)) - 1u;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const uint32_t pos = base + i;
            if (pos < end) {
                if (dst[pos] >= lower) bits |= 1u << i;
            }
        }
    }
    using Scan = cub::BlockScan<uint32_t, 256>;
    __shared__ typename Scan::TempStorage storage;
    uint32_t rank, total;
    Scan(storage).ExclusiveSum(static_cast<uint32_t>(__popc(bits)), rank, total);
    uint32_t* positions = slots;
    uint32_t count = total;
    if constexpr (Parts > 1) {
        if (!local) prefix[part] = rank;
        __syncthreads();
        positions += prefix[part];
        rank -= prefix[part];
        count = (part + 1 == Parts ? total : prefix[part + 1]) - prefix[part];
    }
    const bool compact = count <= 512u && start + 1024u <= pitch;
    if constexpr (Parts == 1) {
        if (!tid) sizes[row * gridDim.x + blockIdx.x] = compact ? count : 1024u;
    } else if (!local && start < end) {
        const uint32_t tile = row * ((pitch + 1023u) >> 10) + (start >> 10);
        sizes[tile] = compact ? count : 1024u;
    }
    if (Parts > 1 && compact) {
        while (bits) {
            positions[rank] = indexer_recheck_slot(base + __ffs(bits) - 1, rank);
            ++rank;
            bits &= bits - 1;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const uint32_t pos = base + i;
            if (bits & (1u << i)) positions[rank++] = pos;
            else if (!compact && pos < end) dst[pos] = 0;
        }
    }
    constexpr int kRecheckHeads = 4;
    constexpr int width = 32 / kRecheckHeads;
    __shared__ float4 query_tile[8][32];
    __shared__ float weights[8], scales[8];
    if (tid < 8) {
        weights[tid] = head_weights[row * 8 + tid];
        if constexpr (!Step) scales[tid] = query_scales[row * 8 + tid];
    }
    const int head = tid >> 5;
    const int q_idx = row * 8 + head;
    const uint32_t qword = indexer_load_lane<Step>(query + q_idx * 128, lane);
    query_tile[head][lane] = indexer_query_lane<Step>(qword, query_scales[q_idx], row < prescaled_rows);
    __syncthreads();
    histogram += row * 2048u;
    const uint32_t live = start < end ? min(end - start, 1024u) : 0u;
    if (!local && count < live) atomicAdd(histogram + 2047u, live - count);
    const uint32_t worker = head;
    if (worker >= total) return;
    constexpr bool Prefetch = Parts > 1;
    uint32_t pending = Prefetch ? slots[worker] : 0u;
    const uint32_t first_pos = indexer_recheck_position(pending);
    uint32_t pending_word = Prefetch ? packed[first_pos * 32 + lane] : 0u;
    float pending_scale = Prefetch ? key_scales[first_pos] : 0.f;
    const int group = lane / width;
    const int delta = lane % width;
    float4 q[8];
    #pragma unroll
    for (int h = 0; h < 8; h += kRecheckHeads) {
        #pragma unroll
        for (int j = 0; j < kRecheckHeads; ++j) {
            q[h + j] = query_tile[h + group][delta + j * width];
        }
    }
    #pragma unroll 1
    for (uint32_t index = worker; index < total; index += 8) {
        const uint32_t item = Prefetch ? pending : slots[index];
        const uint32_t pos = Parts == 1 ? item : indexer_recheck_position(item);
        const float scale = Prefetch ? pending_scale : key_scales[pos];
        const uint32_t word = Prefetch ? pending_word : packed[pos * 32 + lane];
        if (Prefetch && index + 8 < total) {
            pending = slots[index + 8];
            const uint32_t next = indexer_recheck_position(pending);
            pending_word = packed[next * 32 + lane];
            pending_scale = key_scales[next];
        }
        float4 keys[kRecheckHeads];
        #pragma unroll
        for (int j = 0; j < kRecheckHeads; ++j) {
            const uint32_t packed_key = __shfl_sync(0xffffffffu, word, delta + j * width);
            keys[j] = indexer_unpack_lane<Step>(packed_key, scale);
        }
        float result = 0.0f;
        #pragma unroll
        for (int h = 0; h < 8; h += kRecheckHeads) {
            float part[kRecheckHeads];
            #pragma unroll
            for (int j = 0; j < kRecheckHeads; ++j) {
                part[j] = indexer_local_dot<Step>(q[h + j], keys[j]);
            }
            #pragma unroll
            for (int d = kRecheckHeads / 2; d; d /= 2) {
                #pragma unroll
                for (int j = 0; j < d; ++j) part[j] += part[j + d];
            }
            float dot = part[0];
            #pragma unroll
            for (int d = width / 2; d; d /= 2) dot += __shfl_xor_sync(0xffffffffu, dot, d);
            if constexpr (!Step) {
                dot *= row < prescaled_rows ? scale : scales[h + group] * scale;
            }
            #pragma unroll
            for (int j = 0; j < kRecheckHeads; ++j) {
                const float value = __shfl_sync(0xffffffffu, dot, j * width);
                result = fmaf(fmaxf(value, 0.0f), weights[h + j], result);
            }
        }
        if (!lane) {
            float scaled = result * 0.03125f;
            if constexpr (Step) {
                scaled = scaled == 0.0f ? 0.0f : scaled;
            }
            const uint32_t code = isnan(scaled) ? 0u : sp_order_score(scaled);
            if constexpr (Parts == 1) {
                if (compact) {
                    dst[start + index] = code;
                    dst[start + 512u + index] = pos;
                } else {
                    dst[pos] = code;
                }
            } else {
                const uint32_t slot = item >> 20;
                const uint32_t out = slot ? (pos & ~1023u) + slot - 1u : pos;
                dst[out] = code;
                if (slot) dst[out + 512u] = pos;
            }
            atomicAdd(histogram + (~code >> 21), 1u);
        }
    }
}

template <bool Step>
H200Status indexer_screen_shared(
    const uint32_t* packed, const float* key_scales, const uint32_t* contexts,
    const uint8_t* query, const float* scales, const float* weights,
    uint32_t limit, int rows, uint32_t pitch, uint32_t* scores, uint32_t* histogram,
    uint2* cut, IndexerScreenQuery* prepared, int prescaled_rows, uint32_t* sizes, cudaStream_t stream
) {
    if (cudaMemsetAsync(histogram, 0, rows * 2048u * sizeof(uint32_t), stream) != cudaSuccess) {
        return H200_ERR_CUDA;
    }
    indexer_prepare_screen_kernel<Step><<<rows, 256, 0, stream>>>(query, scales, weights, prepared);
    if (launch_status() != H200_OK) {
        return H200_ERR_CUDA;
    }
    const dim3 grid((limit + 63u) / 64u, (rows + kScreenRows - 1) / kScreenRows);
    const bool paired = limit >= 65536u || (rows >= 128 && limit >= 32768u);
    const auto screen = paired ? indexer_screen_kernel<true> : indexer_screen_kernel<false>;
    screen<<<grid, 128, 0, stream>>>(
        packed, key_scales, contexts, prepared, limit, rows, pitch, scores, histogram);
    if (launch_status() != H200_OK) {
        return H200_ERR_CUDA;
    }
    indexer_cut_kernel<21><<<rows, kRadixThreads, 0, stream>>>(histogram, cut, contexts);
    if (launch_status() != H200_OK) {
        return H200_ERR_CUDA;
    }
    const uint32_t span = paired ? 4096u : 1024u;
    const dim3 exact((limit + span - 1u) / span, rows);
    const auto recheck = paired ? indexer_exact_candidates_kernel<Step, 4>
                                : indexer_exact_candidates_kernel<Step, 1>;
    recheck<<<exact, 256, 0, stream>>>(
        packed, key_scales, contexts, query, scales, weights, limit, pitch, scores, cut,
        prepared, prescaled_rows, histogram, sizes);
    if (launch_status() != H200_OK) {
        return H200_ERR_CUDA;
    }
    indexer_cut_kernel<21><<<rows, kRadixThreads, 0, stream>>>(histogram, cut, contexts);
    return launch_status();
}

__global__ void __launch_bounds__(256) indexer_tile_counts_kernel(
    const uint32_t* scores, const uint32_t* contexts, uint32_t limit,
    uint32_t pitch, const uint2* cut, uint64_t* counts, const uint32_t* sizes
) {
    __shared__ uint32_t partial[8];
    const uint32_t row = blockIdx.y;
    const uint32_t start = blockIdx.x * kIndexerTile;
    const uint32_t end = min(min(contexts[row], limit), start + kIndexerTile);
    const uint32_t pivot = ~cut[row].x;
    const uint32_t* src = scores + static_cast<size_t>(row) * pitch;
    uint32_t n = 0;
    const uint32_t part = start + (threadIdx.x >> 7) * 1024u;
    const uint32_t stop = part < end ? min(end, part + indexer_segment_size(sizes, row, part, pitch)) : part;
    for (uint32_t pos = part + (threadIdx.x & 127u); pos < stop; pos += 128) {
        const uint32_t key = src[pos];
        n += (key > pivot) + ((key == pivot && key != 0u) << 12);
    }
    n = h200_warp_reduce_add_u32(n);
    if ((threadIdx.x & 31) == 0) {
        partial[threadIdx.x >> 5] = n;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        n = h200_warp_reduce_add_u32(threadIdx.x < 8 ? partial[threadIdx.x] : 0u);
        if (threadIdx.x == 0) {
            counts[row * gridDim.x + blockIdx.x] =
                static_cast<uint64_t>(n & 4095u) | (static_cast<uint64_t>(n >> 12) << 32);
        }
    }
}

__global__ void __launch_bounds__(kRadixThreads) indexer_tile_offsets_kernel(
    uint64_t* counts, int tiles, int* valid
) {
    using Scan = cub::BlockScan<uint64_t, kRadixThreads>;
    __shared__ typename Scan::TempStorage storage;
    const int i = threadIdx.x;
    uint64_t* row = counts + blockIdx.x * tiles;
    const uint64_t n = i < tiles ? row[i] : 0;
    uint64_t offset, total;
    Scan(storage).ExclusiveSum(n, offset, total);
    const uint32_t wins = static_cast<uint32_t>(total);
    if (i < tiles) {
        row[i] = offset + (static_cast<uint64_t>(wins) << 32);
    }
    if (i == 0) {
        valid[blockIdx.x] = min(wins + static_cast<uint32_t>(total >> 32),
                                static_cast<uint32_t>(kMaxTopk));
    }
}

__global__ void __launch_bounds__(256) indexer_collect_kernel(
    const uint32_t* scores, const uint32_t* contexts, uint32_t limit, uint32_t pitch,
    const uint2* cut, const uint64_t* counts, uint32_t* ids, const uint32_t* sizes
) {
    using Scan = cub::BlockScan<uint32_t, 256>;
    __shared__ typename Scan::TempStorage storage;
    const uint32_t row = blockIdx.y;
    const uint32_t tile = blockIdx.x * kIndexerTile;
    const uint32_t end = min(contexts[row], limit);
    if (tile >= end) {
        return;
    }
    const uint32_t pivot = ~cut[row].x;
    const uint32_t start = tile + threadIdx.x * 8u;
    const uint32_t part = start & ~1023u;
    const uint32_t size = part < end ? indexer_segment_size(sizes, row, part, pitch) : 0u;
    const uint32_t stop = min(end, part + size);
    const uint32_t* src = scores + static_cast<size_t>(row) * pitch;
    const uint64_t before = counts[row * gridDim.x + blockIdx.x];
    uint32_t flags[8];
    uint32_t n = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t key = start + j < stop ? src[start + j] : 0u;
        flags[j] = (key > pivot) + ((key == pivot && key != 0u) << 12);
        n += flags[j];
    }
    uint32_t local;
    Scan(storage).ExclusiveSum(n, local);
    uint32_t better = static_cast<uint32_t>(before) + (local & 4095u);
    uint32_t tied = static_cast<uint32_t>(before >> 32) + (local >> 12);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (flags[j] != 0u) {
            const uint32_t slot = flags[j] == 1u ? better++ : tied++;
            if (slot < kMaxTopk) {
                ids[row * kMaxTopk + slot] = (start + j) | (size < 1024u ? kCompactPosition : 0u);
            }
        }
    }
}

__global__ void __launch_bounds__(256) indexer_sort_selected_kernel(
    const uint32_t* scores, uint32_t pitch, const int* valid, uint32_t* ids, float* out
) {
    using Sort = cub::BlockRadixSort<uint32_t, 256, 8, uint32_t>;
    __shared__ typename Sort::TempStorage storage;
    const uint32_t row = blockIdx.x;
    const int base = threadIdx.x * 8;
    const int count = valid[row];
    const uint32_t* src = scores + static_cast<size_t>(row) * pitch;
    uint32_t keys[8], positions[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool keep = base + i < count;
        const uint32_t encoded = keep ? ids[row * kMaxTopk + base + i] : 0u;
        const uint32_t location = encoded & ~kCompactPosition;
        positions[i] = !keep ? 0xffffffffu :
            (encoded & kCompactPosition ? src[location + 512u] : location);
        keys[i] = keep ? src[location] : 0u;
    }
    __syncthreads();
    Sort(storage).SortDescendingBlockedToStriped(keys, positions);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t idx = row * kMaxTopk + i * 256 + threadIdx.x;
        const uint32_t ordered = keys[i];
        const uint32_t bits = (ordered >> 31) ? ordered ^ 0x80000000u : ~ordered;
        ids[idx] = positions[i];
        out[idx] = ordered ? __uint_as_float(bits) : -INFINITY;
    }
}

template <int Shift>
H200Status indexer_refine_cut(
    const uint32_t* scores, const uint32_t* contexts, uint32_t limit,
    uint32_t pitch, int rows, uint32_t* histogram, uint2* cut, const uint32_t* sizes, cudaStream_t stream
) {
    const dim3 grid((limit + kIndexerHistTile - 1u) / kIndexerHistTile, rows);
    indexer_histogram_kernel<Shift><<<grid, 256, 0, stream>>>(
        scores, contexts, limit, pitch, cut, histogram, sizes);
    if (launch_status() != H200_OK) {
        return H200_ERR_CUDA;
    }
    indexer_cut_kernel<Shift><<<rows, kRadixThreads, 0, stream>>>(histogram, cut, contexts);
    return launch_status();
}

H200Status indexer_select_shared(
    const uint32_t* scores, const uint32_t* contexts, uint32_t limit,
    uint32_t pitch, int rows, uint32_t* histogram, uint2* cut,
    uint64_t* offsets, uint32_t* ids, float* out, int* valid,
    const uint32_t* sizes, cudaStream_t stream
) {
    const bool first_cut_ready = sizes != nullptr;
    if (!first_cut_ready &&
        (cudaMemsetAsync(histogram, 0, rows * 2048u * sizeof(uint32_t), stream) != cudaSuccess ||
         indexer_refine_cut<21>(scores, contexts, limit, pitch, rows, histogram, cut, sizes, stream) != H200_OK)) {
        return H200_ERR_CUDA;
    }
    if (indexer_refine_cut<10>(scores, contexts, limit, pitch, rows, histogram, cut, sizes, stream) != H200_OK ||
        indexer_refine_cut<0>(scores, contexts, limit, pitch, rows, histogram, cut, sizes, stream) != H200_OK) {
        return H200_ERR_CUDA;
    }
    const dim3 grid((limit + kIndexerTile - 1u) / kIndexerTile, rows);
    indexer_tile_counts_kernel<<<grid, 256, 0, stream>>>(
        scores, contexts, limit, pitch, cut, offsets, sizes);
    if (launch_status() != H200_OK) {
        return H200_ERR_CUDA;
    }
    indexer_tile_offsets_kernel<<<rows, kRadixThreads, 0, stream>>>(offsets, grid.x, valid);
    if (launch_status() != H200_OK) {
        return H200_ERR_CUDA;
    }
    indexer_collect_kernel<<<grid, 256, 0, stream>>>(
        scores, contexts, limit, pitch, cut, offsets, ids, sizes);
    if (launch_status() != H200_OK) {
        return H200_ERR_CUDA;
    }
    indexer_sort_selected_kernel<<<rows, 256, 0, stream>>>(scores, pitch, valid, ids, out);
    return launch_status();
}

}

extern "C" H200Status h200_dcp2_topk_merge_sorted(
    const uint32_t* index0, const float* scores0, const uint32_t* index1, const float* scores1,
    uint32_t* indices, float* scores, int* total, uint32_t owner, uint32_t* owned, int* count, void* stream
) {
    if (!index0 || !scores0 || !index1 || !scores1 || !indices || !scores || !total ||
        owner > 1 || !owned || !count) return H200_ERR_INVALID;
    merge_sorted_dcp_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        index0, scores0, index1, scores1, indices, scores, total, owner, owned, count);
    return launch_status();
}

extern "C" H200Status h200_indexer_topk_shared_paged(
    const H200PageGroup& pages, const uint8_t* page_pool, const uint32_t* contexts,
    uint32_t page_tokens, uint32_t page_bytes, uint32_t row_bytes, uint32_t indexer_offset,
    const uint8_t* query, const float* query_scales, const float* head_weights,
    uint32_t limit, int rows, bool step_order, int query_group_rows,
    void* workspace, size_t workspace_bytes,
    uint32_t* indices, float* selected_scores, int* counts, void* stream
) {
    if (!pages.valid(rows) || pages.identity || !page_pool || !contexts || !page_tokens || !query || !query_scales ||
        !head_weights || !workspace || !indices || !selected_scores || !counts ||
        !pointer_aligned(query, 4) || !pointer_aligned(page_pool, 4) ||
        !pointer_aligned(workspace, 16) || rows < 1 || rows > 65535 ||
        !limit || limit > kIndexerLimit ||
        static_cast<uint64_t>(page_tokens) * row_bytes > page_bytes ||
        static_cast<uint64_t>(indexer_offset) + kIndexerRow > row_bytes ||
        ((indexer_offset | row_bytes | page_bytes) & 3u) != 0u) {
        return H200_ERR_INVALID;
    }
    workspace_bytes = std::min<size_t>(workspace_bytes, kWorkspaceCap);
    const int sequence_rows = pages.width;
    const int prescaled = !step_order && query_group_rows > 1
        ? sequence_rows - static_cast<int>(sequence_rows % query_group_rows == 1) : 0;
    const uint32_t pitch = (limit + 31u) & ~31u;
    const uint32_t tiles = (limit + kIndexerTile - 1u) / kIndexerTile;
    const uint32_t shared_pitch = pages.count > 1 ? 0u : pitch;
    const size_t fixed = 128u + static_cast<size_t>(shared_pitch) * kIndexerRow;
    const size_t metadata = 2048u * sizeof(uint32_t) + sizeof(uint2) + tiles * sizeof(uint64_t) +
        kScreenQueryBytes + ((shared_pitch + 1023u) >> 10) * sizeof(uint32_t);
    const size_t scores_per_row = pitch * sizeof(uint32_t);
    const bool borrow = pages.packed && shared_pitch && rows <= 256 &&
        fixed + (metadata + scores_per_row) * rows > workspace_bytes;
    if (borrow) {
        const uintptr_t dst = reinterpret_cast<uintptr_t>(pages.packed);
        const uintptr_t src = reinterpret_cast<uintptr_t>(workspace);
        if (fixed + metadata * rows > pages.packed_bytes || !pointer_aligned(pages.packed, 16) ||
            (dst < src ? src - dst < pages.packed_bytes : dst - src < workspace_bytes)) {
            return H200_ERR_INVALID;
        }
    }
    const size_t reserved = borrow ? 0u : fixed;
    const size_t per_row = scores_per_row + (borrow ? 0u : metadata);
    if (workspace_bytes < reserved + per_row) return H200_ERR_INVALID;
    int chunk = static_cast<int>(std::min(static_cast<size_t>(rows), (workspace_bytes - reserved) / per_row));
    if (chunk < rows && chunk >= 8) {
        chunk -= chunk % 8;
    }
    uint32_t* max_context = static_cast<uint32_t*>(borrow ? pages.packed : workspace);
    uint32_t* packed = max_context + 32;
    float* scales = reinterpret_cast<float*>(packed + shared_pitch * 32u);
    uint32_t* tail = reinterpret_cast<uint32_t*>(scales + shared_pitch);
    uint32_t* scores = borrow ? static_cast<uint32_t*>(workspace) : tail;
    uint32_t* histogram = borrow ? tail : scores + static_cast<size_t>(pitch) * chunk;
    auto* prepared = reinterpret_cast<IndexerScreenQuery*>(histogram + 2048u * chunk);
    uint2* cut = reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(prepared) + chunk * kScreenQueryBytes);
    uint64_t* offsets = reinterpret_cast<uint64_t*>(cut + chunk);
    uint32_t* segment_sizes = reinterpret_cast<uint32_t*>(offsets + static_cast<size_t>(chunk) * tiles);
    const auto* refs = static_cast<const H200PageRef*>(pages.tables[0]);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (shared_pitch) {
        indexer_max_context_kernel<<<1, 256, 0, s>>>(contexts, rows, limit, max_context);
        if (launch_status() != H200_OK) {
            return H200_ERR_CUDA;
        }
        if (step_order) {
            indexer_gather_pages_kernel<true><<<(limit + 7u) / 8u, 256, 0, s>>>(
                refs, page_pool, page_tokens, page_bytes, row_bytes, indexer_offset,
                max_context, packed, scales);
        } else {
            indexer_gather_pages_kernel<false><<<(limit + 7u) / 8u, 256, 0, s>>>(
                refs, page_pool, page_tokens, page_bytes, row_bytes, indexer_offset,
                max_context, packed, scales);
        }
        if (launch_status() != H200_OK) {
            return H200_ERR_CUDA;
        }
    }
    for (int start = 0; start < rows; start += chunk) {
        const int n = std::min(chunk, rows - start);
        const int prescaled_rows = prescaled - start;
        const dim3 grid((limit + kIndexerPositions - 1u) / kIndexerPositions,
                        (n + kIndexerQueries - 1) / kIndexerQueries);
        uint32_t* sizes = nullptr;
        if (pages.count > 1) {
            const int panels = (pages.width + kIndexerQueries - 1) / kIndexerQueries;
            const auto panel = [&](int row) {
                return (row / pages.width) * panels + (row % pages.width) / kIndexerQueries;
            };
            const int first_panel = panel(start);
            const int groups = panel(start + n - 1) - first_panel + 1;
            const uint32_t positions = limit <= 8192u && groups < 16 ? 32u : kIndexerPositions;
            const IndexerPagedKeys source{pages, page_pool, page_tokens, page_bytes, row_bytes,
                indexer_offset, start, first_panel, panels, positions};
            const auto direct = step_order ? indexer_score_shared_kernel<true, IndexerPagedKeys>
                                           : indexer_score_shared_kernel<false, IndexerPagedKeys>;
            direct<<<dim3((limit + positions - 1u) / positions, groups), 256, 0, s>>>(
                source, contexts + start, query + start * 1024, query_scales + start * 8,
                head_weights + start * 8, limit, n, pitch, scores, prescaled);
        } else if (indexer_screen_wins(n, limit)) {
            sizes = segment_sizes;
            const auto screen = step_order ? indexer_screen_shared<true> : indexer_screen_shared<false>;
            if (screen(packed, scales, contexts + start, query + start * 1024,
                       query_scales + start * 8, head_weights + start * 8, limit,
                       n, pitch, scores, histogram, cut, prepared, prescaled_rows, sizes, s) != H200_OK) {
                return H200_ERR_CUDA;
            }
        } else if (step_order) {
            indexer_score_shared_kernel<true, IndexerGatheredKeys><<<grid, 256, 0, s>>>(
                {packed, scales}, contexts + start, query + start * 1024, query_scales + start * 8,
                head_weights + start * 8, limit, n, pitch, scores, prescaled_rows);
        } else {
            indexer_score_shared_kernel<false, IndexerGatheredKeys><<<grid, 256, 0, s>>>(
                {packed, scales}, contexts + start, query + start * 1024, query_scales + start * 8,
                head_weights + start * 8, limit, n, pitch, scores, prescaled_rows);
        }
        if (launch_status() != H200_OK ||
            indexer_select_shared(scores, contexts + start, limit, pitch, n, histogram,
                cut, offsets, indices + start * kMaxTopk, selected_scores + start * kMaxTopk,
                counts + start, sizes, s) != H200_OK) {
            return H200_ERR_CUDA;
        }
    }
    return H200_OK;
}

namespace {

bool attention_partials(void* workspace, size_t workspace_bytes, int rows, int splits,
                        int heads, int dim, float*& output, float*& maximum, float*& lse) {
    const size_t stats = static_cast<size_t>(rows) * splits * heads;
    if (!workspace || !pointer_aligned(workspace, 16) ||
        stats > workspace_bytes / (sizeof(float) * (dim + 2))) {
        return false;
    }
    output = static_cast<float*>(workspace);
    maximum = output + stats * dim;
    lse = maximum + stats;
    return true;
}

}

extern "C" H200Status h200_sparse_mqa_split_paged(
    const uint16_t* query, const uint8_t* page_pool, const H200PageGroup& pages,
    const uint32_t* indices, const int* count_per_row, int max_count,
    uint32_t page_tokens, uint32_t page_bytes, uint32_t token_bytes,
    uint32_t kv_offset, int mode_dcp2,
    float* output, float* max_logits, float* log_sum_exps,
    int rows, int heads, int dim, void* workspace, size_t workspace_bytes, void* stream
) {
    const uint32_t kv_bytes = pages.mode == H200AttentionMode::OrderedBf16 ? 1024u : kKvRow;
    if (!query || !page_pool || !pages.valid(rows) || mode_dcp2 < 0 || mode_dcp2 > 1 ||
        (!indices && max_count > 0 && !pages.identity) ||
        (pages.identity && (indices || mode_dcp2 || max_count > kMaxTopk)) ||
        !output || !max_logits || !log_sum_exps ||
        rows <= 0 || rows > 256 || (heads != 16 && heads != 32) || dim != 256 ||
        !pointer_aligned(query, 4) || !pointer_aligned(output, 8) ||
        max_count < 0 || max_count > kMaxTopk || page_tokens == 0u ||
        static_cast<uint64_t>(page_tokens) * token_bytes > page_bytes ||
        static_cast<uint64_t>(kv_offset) + kv_bytes > token_bytes ||
        ((kv_offset | token_bytes | page_bytes) & 3u) != 0u ||
        !pointer_aligned(page_pool, 4)) {
        return H200_ERR_INVALID;
    }
    static_assert(kMaxTopk <= kTargetTokPerSplit * 32);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    if (pages.mode != H200AttentionMode::SplitFp8) {
        return ordered_attention(query, page_pool, pages, indices, count_per_row, max_count,
            page_tokens, page_bytes, token_bytes, kv_offset, mode_dcp2, output, max_logits,
            log_sum_exps, rows, heads, workspace, workspace_bytes, cuda_stream);
    }
    const bool aligned = pointer_aligned(page_pool, 16) &&
        ((kv_offset | token_bytes | page_bytes) & 15u) == 0u &&
        pointer_aligned(query, 16) && pointer_aligned(output, 16);
    const int sequence_rows = pages.width;
    const bool narrow = aligned && sequence_rows <= 4;
    const int head_groups = aligned ? heads / (narrow ? 8 : 16) : 1;
    const int row_groups = sequence_rows * head_groups;
    const int target = narrow ? 16 : kTargetTokPerSplit;
    const int min_tok = narrow ? 16 : kMinTokPerSplit;
    const int cap = (aligned && !narrow ? 2 * kMaxSplits : kMaxSplits) / row_groups;
    const int floor = aligned && !narrow ? (row_groups >= 64 ? 4 : 8) : 16;
    const int splits = max_count > 64
        ? std::min((max_count + target - 1) / target, std::max(cap, floor)) : 1;
    float* part_out = output;
    float* part_max = max_logits;
    float* part_lse = log_sum_exps;
    if (splits > 1 && !attention_partials(workspace, workspace_bytes, rows, splits, heads,
            dim, part_out, part_max, part_lse)) {
        return H200_ERR_INVALID;
    }
    const uint32_t shift = (page_tokens & (page_tokens - 1u)) == 0u
        ? static_cast<uint32_t>(__builtin_ctz(page_tokens)) : 32u;
    const int dcp = mode_dcp2 ? 1 : 0;
    if (aligned) {
        const auto kernel = narrow ? sparse_attention_paged_d256_kernel<8>
                                   : sparse_attention_paged_d256_kernel<16>;
        kernel<<<dim3(splits, rows * head_groups), 256, 0, cuda_stream>>>(
            query, page_pool, pages, indices, count_per_row, max_count,
            page_tokens, shift, page_bytes, token_bytes, kv_offset, dcp,
            part_out, part_max, part_lse, heads, splits);
    } else if (rows == 1 && heads == 16 && max_count >= kMinTokPerSplit && max_count <= splits * 64) {
        packed_split64_kernel<<<dim3(splits, 4), 256, 0, cuda_stream>>>(
            query, page_pool, pages, indices, count_per_row, max_count,
            page_tokens, shift, page_bytes, token_bytes, kv_offset, dcp,
            part_out, part_max, part_lse, splits);
    } else {
        const int work = rows * splits * (heads / 16);
        const bool separate = work <= 64;
        const bool grouped = work >= 512;
        const int packed_groups = heads / (separate ? 8 : 16);
        const auto kernel = separate ? packed_attention_d256_kernel<8>
            : grouped ? packed_attention_d256_kernel<16, 4> : packed_attention_d256_kernel<16>;
        const dim3 grid = separate ? dim3(splits, rows * packed_groups) : dim3(rows * packed_groups, splits);
        kernel<<<grid, grouped ? 128 : 256, 0, cuda_stream>>>(
            query, page_pool, pages, indices, count_per_row, max_count,
            page_tokens, shift, page_bytes, token_bytes, kv_offset, dcp,
            part_out, part_max, part_lse, heads, splits);
    }
    const H200Status status = launch_status();
    if (status != H200_OK || splits == 1) return status;
    if (aligned) {
        sparse_mqa_combine_paged_d256_kernel<<<dim3(heads, rows), 256, 0, cuda_stream>>>(
            part_out, part_max, part_lse, count_per_row, max_count,
            output, max_logits, log_sum_exps, rows, heads, splits, min_tok);
    } else {
        const bool bounded = splits <= 16;
        const auto merge = bounded ? packed_combine_kernel<16> : packed_combine_kernel<32>;
        merge<<<dim3(heads, rows, bounded ? 2 : 4), 32, 0, cuda_stream>>>(
            part_out, part_max, part_lse, count_per_row, max_count,
            output, max_logits, log_sum_exps, heads, splits);
    }
    return launch_status();
}
