#pragma once

__device__ __forceinline__ uintptr_t packed_row_address(
    const uint8_t* pool, const H200PageRef* pages, const uint32_t* indices, int tok, int end,
    uint32_t page_tokens, uint32_t shift, uint32_t page_bytes, uint32_t token_bytes,
    uint32_t offset, int dcp
) {
    if (tok >= end) return 0;
    const uint32_t pos = (indices ? indices[tok] : static_cast<uint32_t>(tok)) >> dcp;
    const uint32_t page = shift < 32u ? pos >> shift : pos / page_tokens;
    const uint32_t within = pos - page * page_tokens;
    return reinterpret_cast<uintptr_t>(pool + static_cast<size_t>(pages[page].physical) * page_bytes +
        static_cast<size_t>(within) * token_bytes + offset);
}

struct packed_prefetch_data {
    uint32_t words[4];
    float scale;
};

__device__ __forceinline__ packed_prefetch_data packed_prefetch_row(uintptr_t address, int lane) {
    packed_prefetch_data row{};
    if (address) {
        const auto* words = reinterpret_cast<const uint32_t*>(address);
        #pragma unroll
        for (int j = 0; j < 4; ++j) row.words[j] = words[32 * j + lane];
        row.scale = __uint_as_float(words[128 + (lane & 3)]);
    }
    return row;
}

__device__ __forceinline__ float4 packed_prefetch_quad(const packed_prefetch_data& row, int j) {
    const float scale = __shfl_sync(0xffffffffu, row.scale, j);
    const float4 x = aligned_unpack(row.words[j]);
    return make_float4(x.x * scale, x.y * scale, x.z * scale, x.w * scale);
}

template <int Delta>
__device__ __forceinline__ float packed_butterfly(float x, float y) {
    return x + __shfl_xor_sync(0xffffffffu, y, Delta);
}

__device__ __forceinline__ float packed_pair_factor(float logit, float before, int lane, int live) {
    const float p = expf(-fabsf(logit - before));
    const bool weight = (lane & 1) != 0;
    const bool higher = logit > before;
    const float term = weight == higher ? 1.0f : p;
    const bool valid = (lane < live) & isfinite(fmaxf(logit, before));
    const float result = weight && !isfinite(logit) ? 0.0f : term;
    return valid ? result : -2.0f;
}

template <int Tokens>
__device__ __forceinline__ int packed_key_slot(int warp, int lane) {
    return warp ^ ((lane >> (Tokens == 4 ? 2 : 1)) & (Tokens - 1));
}

__device__ __forceinline__ int packed_value_pair(int j, int lane) {
    return (j >> 1) * 64 + lane * 2 + (j & 1);
}

template <int Heads>
__device__ __forceinline__ float packed_score(float (&dot)[Heads == 1 ? 8 : 16]) {
    constexpr int Half = Heads == 1 ? 4 : 8;
    #pragma unroll
    for (int i = 0; i < Half; ++i) {
        dot[i] = packed_butterfly<16>(dot[i], dot[i + Half]);
    }
    #pragma unroll
    for (int i = 0; i < Half / 2; ++i) {
        dot[i] = packed_butterfly<8>(dot[i], dot[i + Half / 2]);
    }
    #pragma unroll
    for (int i = 0; i < Half / 4; ++i) {
        dot[i] = packed_butterfly<4>(dot[i], dot[i + Half / 4]);
    }
    float part;
    if constexpr (Heads > 1) {
        part = packed_butterfly<2>(dot[0], dot[1]);
    } else {
        part = dot[0] + __shfl_xor_sync(0xffffffffu, dot[0], 2);
    }
    return (part + __shfl_xor_sync(0xffffffffu, part, 1)) * 0.0625f;
}

template <int Heads>
__device__ __forceinline__ void packed_tile_factors(
    float (&factors)[Heads == 4 ? 2 : 1], float (&peak)[Heads], int lane, int len
) {
    constexpr int Step = 4;
    float score = factors[0];
    float initial = peak[0];
    if constexpr (Heads == 4) {
        const int src = 2 * (lane & 15);
        const float left = __shfl_sync(0xffffffffu, factors[0], src);
        const float right = __shfl_sync(0xffffffffu, factors[1], src);
        score = lane < 16 ? left : right;
        initial = lane & 2 ? (lane & 1 ? peak[3] : peak[2]) : (lane & 1 ? peak[1] : peak[0]);
    } else if constexpr (Heads == 2) {
        initial = lane & 2 ? peak[1] : peak[0];
    }
    const float logit = lane < len * Step ? score : -INFINITY;
    float m = fmaxf(initial, isfinite(logit) ? logit : -INFINITY);
    #pragma unroll
    for (int i = Step; i <= 16; i <<= 1) m = fmaxf(m, __shfl_up_sync(0xffffffffu, m, i));
    const float prev = __shfl_up_sync(0xffffffffu, m, Step);
    const float before = lane < Step ? initial : prev;
    #pragma unroll
    for (int h = 0; h < Heads; ++h) {
        peak[h] = __shfl_sync(0xffffffffu, m, 32 - Step + (Heads == 4 ? h : 2 * h));
    }
    if constexpr (Heads == 4) {
        const float old = packed_pair_factor(logit, before, 2 * lane, len * 8);
        const float weight = packed_pair_factor(logit, before, 2 * lane + 1, len * 8);
        #pragma unroll
        for (int panel = 0; panel < 2; ++panel) {
            const int owner = panel * 16 + (lane >> 1);
            const float a = __shfl_sync(0xffffffffu, old, owner);
            const float b = __shfl_sync(0xffffffffu, weight, owner);
            factors[panel] = lane & 1 ? b : a;
        }
    } else {
        factors[0] = packed_pair_factor(logit, before, lane, len * Step);
    }
}

template <bool Fast, int kHeadsPerWarp>
__device__ __forceinline__ void packed_accumulate(
    float factor, const float2* values, int lane, float (&sum)[kHeadsPerWarp],
    float2 (&acc)[kHeadsPerWarp][4]
) {
    constexpr int Tokens = kHeadsPerWarp == 4 ? 4 : 8;
    #pragma unroll
    for (int slot = 0; slot < Tokens; ++slot) {
        bool valid[kHeadsPerWarp];
        float old[kHeadsPerWarp], weight[kHeadsPerWarp];
        #pragma unroll
        for (int h = 0; h < kHeadsPerWarp; ++h) {
            const int owner = slot * (32 / Tokens) + h * 2;
            old[h] = Fast && kHeadsPerWarp > 1 ? 1.0f : __shfl_sync(0xffffffffu, factor, owner);
            weight[h] = __shfl_sync(0xffffffffu, factor, owner + 1);
            valid[h] = Fast || old[h] >= 0.0f;
            if (valid[h]) sum[h] = fmaf(sum[h], old[h], weight[h]);
        }
        #pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const int pair = 128 + packed_value_pair(j, lane);
            const float4 v = *reinterpret_cast<const float4*>(&values[slot * 256 + pair]);
            const float2 pairs[2] = {make_float2(v.x, v.y), make_float2(v.z, v.w)};
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                #pragma unroll
                for (int h = 0; h < kHeadsPerWarp; ++h) {
                    if (valid[h]) {
                        float2& a = acc[h][j + k];
                        a.x = fmaf(a.x, old[h], __fmul_rn(weight[h], pairs[k].x));
                        a.y = fmaf(a.y, old[h], __fmul_rn(weight[h], pairs[k].y));
                    }
                }
            }
        }
    }
}

template <int Span, int Tokens = 8>
__global__ void __launch_bounds__(Tokens * 32, Tokens == 4 ? 4 : Span == 16 ? 3 : 2) packed_attention_d256_kernel(
    const uint16_t* query, const uint8_t* pool, const __grid_constant__ H200PageGroup tables,
    const uint32_t* indices, const int* count_per_row, int max_count,
    uint32_t page_tokens, uint32_t shift, uint32_t page_bytes, uint32_t token_bytes,
    uint32_t offset, int dcp, float* output, float* max_logits, float* log_sum_exps,
    int heads, int splits
) {
    static_assert((Span == 8 && Tokens == 8) || (Span == 16 && (Tokens == 4 || Tokens == 8)));
    static_assert(kKvRow == 528);
    constexpr int Panels = Tokens == 4 ? 2 : 1;
    __shared__ __align__(16) float2 expanded[2][Panels][Tokens * 256];
    const int split = Span == 8 ? blockIdx.x : blockIdx.y;
    const int group = Span == 8 ? blockIdx.y : blockIdx.x;
    constexpr int kHeadsPerWarp = Span / Tokens;
    const int row = group / (heads / Span);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head = (group % (heads / Span)) * Span + warp;
    const size_t stat = (static_cast<size_t>(row) * splits + split) * heads + head;
    const int raw = count_per_row ? count_per_row[row] : max_count;
    const int count = min(max_count, max(0, raw));
    const int active = min(splits, (count + kMinTokPerSplit - 1) / kMinTokPerSplit);
    if (split >= active) {
        if (split == 0) {
            #pragma unroll
            for (int h = 0; h < kHeadsPerWarp; ++h) {
                const size_t idx = stat + h * Tokens;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    reinterpret_cast<float2*>(output)[idx * 128 + j * 32 + lane] = make_float2(0.0f, 0.0f);
                }
                if (lane == 0) {
                    max_logits[idx] = -INFINITY;
                    log_sum_exps[idx] = -INFINITY;
                }
            }
        }
        return;
    }
    const int stride = (count + active - 1) / active;
    const int begin = split * stride;
    const int end = min(count, begin + stride);
    if (begin >= end) {
        return;
    }
    const H200PageRef* pages = sparse_page_table(tables, row);
    const uint32_t* selected = indices ? indices + static_cast<size_t>(row) * max_count : nullptr;
    static_assert(kMaxTopk <= 16 * Tokens * 32);
    const uintptr_t address = packed_row_address(pool, pages, selected, begin + lane * Tokens + warp,
        end, page_tokens, shift, page_bytes, token_bytes, offset, dcp);
    packed_prefetch_data pending[Panels];
    #pragma unroll
    for (int panel = 0; panel < Panels; ++panel) {
        pending[panel] = packed_prefetch_row(__shfl_sync(0xffffffffu, address, panel), lane);
    }
    const size_t q_head = static_cast<size_t>(row) * heads + head;
    float2 q[kHeadsPerWarp][4];
    float2 acc[kHeadsPerWarp][4];
    float peak[kHeadsPerWarp];
    float sum[kHeadsPerWarp] = {};
    #pragma unroll
    for (int h = 0; h < kHeadsPerWarp; ++h) {
        peak[h] = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int qhead = h ^ ((lane >> 1) & (kHeadsPerWarp - 1));
            const size_t ix = (q_head + qhead * Tokens) * 128 + j * 32 + lane;
            q[h][j] = h200_bf16x2_to_f32x2(reinterpret_cast<const __nv_bfloat162*>(query)[ix]);
            acc[h][j] = make_float2(0.0f, 0.0f);
        }
    }
    int cur = 0;
    const int length = end - begin;
    for (int t = 0; t < length; t += Panels * Tokens) {
        #pragma unroll
        for (int panel = 0; panel < Panels; ++panel) {
            packed_prefetch_data& current = pending[panel];
            const int next = t + (Panels + panel) * Tokens;
            packed_prefetch_data incoming{};
            if (Tokens == 8 || next < length) {
                const int tile = next >> (Tokens == 4 ? 2 : 3);
                const uintptr_t next_address = __shfl_sync(0xffffffffu, address, tile);
                incoming = packed_prefetch_row(next_address, lane);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int quad = j * 32 + lane;
                const int pair = quad * 2;
                const int position = j < 2 ? packed_key_slot<Tokens>(warp, lane) : warp;
                *reinterpret_cast<float4*>(&expanded[cur][panel][position * 256 + pair]) =
                    packed_prefetch_quad(current, j);
            }
            current = incoming;
        }
        __syncthreads();
        float factors[Panels] = {};
        #pragma unroll
        for (int panel = 0; panel < Panels; ++panel) {
            const int len = min(Tokens, length - t - panel * Tokens);
            if (Panels > 1 && len <= 0) break;
            float dot[Span] = {};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int pair = j * 32 + lane;
                #pragma unroll
                for (int index = 0; index < Tokens; ++index) {
                    const float2 key = expanded[cur][panel][index * 256 + pair];
                    #pragma unroll
                    for (int h = 0; h < kHeadsPerWarp; ++h) {
                        float& partial = dot[kHeadsPerWarp * index + h];
                        partial = fmaf(q[h][j].x, key.x, partial);
                        partial = fmaf(q[h][j].y, key.y, partial);
                    }
                }
            }
            factors[panel] = packed_score<kHeadsPerWarp>(dot);
        }
        packed_tile_factors(factors, peak, lane, min(length - t, Panels * Tokens));
        #pragma unroll
        for (int panel = 0; panel < Panels; ++panel) {
            if (Panels > 1 && t + panel * Tokens >= length) break;
            const float factor = factors[panel];
            const bool eligible = Span == 8 ? factor >= 0.0f : (lane & 1) || factor == 1.0f;
            if (__all_sync(0xffffffffu, eligible)) {
                packed_accumulate<true>(factor, expanded[cur][panel], lane, sum, acc);
            } else {
                packed_accumulate<false>(factor, expanded[cur][panel], lane, sum, acc);
            }
        }
        cur ^= 1;
    }
    #pragma unroll
    for (int h = 0; h < kHeadsPerWarp; ++h) {
        const size_t idx = stat + h * Tokens;
        const bool positive = sum[h] > 0.0f;
        const float inv = positive ? 1.0f / sum[h] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = acc[h][j];
            const float2 result = positive ? make_float2(v.x * inv, v.y * inv) : make_float2(0.0f, 0.0f);
            reinterpret_cast<float2*>(output)[idx * 128 + packed_value_pair(j, lane)] = result;
        }
        if (lane == 0) {
            max_logits[idx] = positive ? peak[h] : -INFINITY;
            log_sum_exps[idx] = positive ? peak[h] + logf(sum[h]) : -INFINITY;
        }
    }
}

__device__ __forceinline__ void packed_zero_word(uint32_t* dst, const uint32_t* src, uint32_t bytes) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(addr), "l"(src), "r"(bytes) : "memory");
}

__global__ void __launch_bounds__(256, 2) packed_split64_kernel(
    const uint16_t* query, const uint8_t* pool, const __grid_constant__ H200PageGroup tables,
    const uint32_t* indices, const int* count_per_row, int max_count,
    uint32_t page_tokens, uint32_t shift, uint32_t page_bytes, uint32_t token_bytes,
    uint32_t offset, int dcp, float* output, float* max_logits, float* log_sum_exps,
    int splits
) {
    constexpr int kHeads = 4;
    static_assert(kMaxTopk <= 64 * 32);
    static_assert(kKvRow == 132 * 4);
    __shared__ __align__(16) uint32_t words[64][136];
    __shared__ float scores[kHeads][64];
    __shared__ __align__(16) float scales[64][kHeads];
    __shared__ __align__(16) float weights[64][kHeads];
    __shared__ float peaks[kHeads];
    const int split = blockIdx.x;
    const int head0 = blockIdx.y * kHeads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t stat = static_cast<size_t>(split) * 16 + head0;
    const int raw = count_per_row ? count_per_row[0] : max_count;
    const int count = min(max_count, max(0, raw));
    const int active = min(splits, (count + kMinTokPerSplit - 1) / kMinTokPerSplit);
    if (split >= active) {
        if (split == 0) {
            #pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                output[(stat + h) * 256 + threadIdx.x] = 0.0f;
                if (threadIdx.x == 0) {
                    max_logits[stat + h] = -INFINITY;
                    log_sum_exps[stat + h] = -INFINITY;
                }
            }
        }
        return;
    }
    const int stride = (count + active - 1) / active;
    const int begin = split * stride;
    const int end = min(count, begin + stride);
    const int length = end - begin;
    if (length < 1) return;
    const H200PageRef* pages = sparse_page_table(tables, 0);
    const uintptr_t address = lane < 8 ? packed_row_address(pool, pages, indices, begin + warp * 8 + lane,
        end, page_tokens, shift, page_bytes, token_bytes, offset, dcp) : 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto* src = reinterpret_cast<const uint32_t*>(__shfl_sync(0xffffffffu, address, i));
        uint32_t* dst = words[8 * warp + i];
        const uint32_t bytes = src ? 4u : 0u;
        const auto* word = src ? src : reinterpret_cast<const uint32_t*>(pool);
        #pragma unroll
        for (int j = 0; j < 4; ++j) packed_zero_word(dst + lane + 32 * j, word + lane + 32 * j, bytes);
        if (lane < 4) packed_zero_word(dst + 128 + lane, word + 128 + lane, bytes);
        h200_cp_async_commit();
    }
    float2 q[kHeads][4];
    #pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        const int qhead = h ^ ((lane >> 1) & (kHeads - 1));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const size_t ix = (head0 + qhead) * 128 + j * 32 + lane;
            q[h][j] = h200_bf16x2_to_f32x2(reinterpret_cast<const __nv_bfloat162*>(query)[ix]);
        }
    }
    constexpr int Group = 16 / kHeads;
    const int mine = lane / (2 * kHeads);
    #pragma unroll
    for (int first = 0; first < 8; first += Group) {
        if (first == 0) h200_cp_async_wait<4>();
        else h200_cp_async_wait<0>();
        __syncwarp();
        float dot[16]{};
        #pragma unroll
        for (int i = 0; i < Group; ++i) {
            const int token = 8 * warp + first + (i ^ mine);
            const auto* pairs = reinterpret_cast<const uint16_t*>(words[token]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 k = h200_fp8x2_to_f32x2(pairs[j * 32 + lane]);
                const float scale = __uint_as_float(words[token][128 + (j >> 1)]);
                const float2 key = make_float2(k.x * scale, k.y * scale);
                #pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                    float& partial = dot[kHeads * i + h];
                    partial = fmaf(q[h][j].x, key.x, partial);
                    partial = fmaf(q[h][j].y, key.y, partial);
                }
            }
        }
        const float logit = packed_score<4>(dot);
        const int slot = 8 * warp + first + mine;
        if (!(lane & 1)) scores[(lane >> 1) & (kHeads - 1)][slot] = slot < length ? logit : -INFINITY;
    }
    __syncthreads();
    {
        const int side = warp / kHeads;
        const int head = warp & (kHeads - 1);
        const int token = lane + side * 32;
        const float left = scores[head][lane];
        const float right = scores[head][lane + 32];
        float a = isfinite(left) ? left : -INFINITY;
        float b = isfinite(right) ? right : -INFINITY;
        #pragma unroll
        for (int i = 1; i < 32; i <<= 1) {
            a = fmaxf(a, __shfl_up_sync(0xffffffffu, a, i));
            b = fmaxf(b, __shfl_up_sync(0xffffffffu, b, i));
        }
        const float initial = __shfl_sync(0xffffffffu, a, 31);
        const float prefix = side ? fmaxf(initial, b) : a;
        const float prior = __shfl_up_sync(0xffffffffu, prefix, 1);
        const float before = lane ? prior : side ? initial : -INFINITY;
        const float logit = side ? right : left;
        const float p = expf(-fabsf(logit - before));
        const bool higher = logit > before;
        scales[token][head] = isfinite(fmaxf(logit, before)) ? (higher ? p : 1.0f) : -2.0f;
        weights[token][head] = higher ? 1.0f : isfinite(logit) ? p : 0.0f;
        if (lane == 31 && side) peaks[head] = prefix;
    }
    __syncthreads();
    const int d = (threadIdx.x & 127) * 2;
    const int head = (threadIdx.x >> 7) * 2;
    float2 acc[2]{};
    float mass[2]{};
    #pragma unroll 8
    for (int token = 0; token < length; ++token) {
        const auto* pairs = reinterpret_cast<const uint16_t*>(words[token]);
        const float scale = __uint_as_float(words[token][130 + (d >> 7)]);
        const float2 v = h200_fp8x2_to_f32x2(pairs[128 + d / 2]);
        const float2 value = make_float2(v.x * scale, v.y * scale);
        const float2 a = *reinterpret_cast<const float2*>(scales[token] + head);
        const float2 w = *reinterpret_cast<const float2*>(weights[token] + head);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float old = h ? a.y : a.x;
            const float weight = h ? w.y : w.x;
            if (old >= 0.0f) {
                acc[h].x = fmaf(acc[h].x, old, __fmul_rn(weight, value.x));
                acc[h].y = fmaf(acc[h].y, old, __fmul_rn(weight, value.y));
                mass[h] = fmaf(mass[h], old, weight);
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const bool positive = mass[h] > 0.0f;
        const float inv = positive ? 1.0f / mass[h] : 0.0f;
        const size_t pos = stat + head + h;
        auto* dst = reinterpret_cast<float2*>(output + pos * 256 + d);
        *dst = positive ? make_float2(acc[h].x * inv, acc[h].y * inv) : make_float2(0.0f, 0.0f);
        if (d == 0) {
            max_logits[pos] = positive ? peaks[head + h] : -INFINITY;
            log_sum_exps[pos] = positive ? peaks[head + h] + logf(mass[h]) : -INFINITY;
        }
    }
}

template <int Limit>
__global__ void __launch_bounds__(32) packed_combine_kernel(
    const float* partial_out, const float* partial_max, const float* partial_lse,
    const int* count_per_row, int max_count, float* output, float* max_logits,
    float* log_sum_exps, int heads, int splits
) {
    const int lane = threadIdx.x & 31;
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int raw = count_per_row ? count_per_row[row] : max_count;
    const int count = min(max_count, max(0, raw));
    const int active = min(splits, (count + kMinTokPerSplit - 1) / kMinTokPerSplit);
    const size_t idx = static_cast<size_t>(row) * heads + head;
    const size_t source = static_cast<size_t>(row) * splits * heads + head;
    const size_t split_id = source + lane * heads;
    float top = lane < active ? partial_max[split_id] : -INFINITY;
    const float local = lane < active ? partial_lse[split_id] : -INFINITY;
    static_assert(Limit == 16 || Limit == 32);
    constexpr int Pairs = 32 / Limit;
    const int d = (blockIdx.z * 32 + threadIdx.x) * (2 * Pairs);
    float2 values[Limit][Pairs]{};
    #pragma unroll
    for (int s = 0; s < Limit; ++s) {
        if (s < active) {
            const size_t base = (source + static_cast<size_t>(s) * heads) * 256u + d;
            if constexpr (Pairs == 2) {
                const float4 v = h200_load_f4(partial_out + base);
                values[s][0] = make_float2(v.x, v.y);
                values[s][1] = make_float2(v.z, v.w);
            } else {
                values[s][0] = *reinterpret_cast<const float2*>(partial_out + base);
            }
        }
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, delta));
    }
    const bool finite = isfinite(local) && isfinite(top);
    const float w = finite ? expf(local - top) : 0.0f;
    const float total = h200_warp_reduce_sum(w);
    const bool valid = isfinite(top) && total > 0.0f && isfinite(total);
    const float normalizer = valid ? top + logf(total) : -INFINITY;
    if (threadIdx.x == 0 && blockIdx.z == 0) {
        max_logits[idx] = valid ? top : -INFINITY;
        log_sum_exps[idx] = normalizer;
    }
    const float weight = finite ? expf(local - normalizer) : -1.0f;
    float2 acc[Pairs]{};
    if (valid) {
        #pragma unroll
        for (int s = 0; s < Limit; ++s) {
            const float x = __shfl_sync(0xffffffffu, weight, s);
            if (x >= 0.0f) {
                #pragma unroll
                for (int j = 0; j < Pairs; ++j) {
                    acc[j].x = fmaf(x, values[s][j].x, acc[j].x);
                    acc[j].y = fmaf(x, values[s][j].y, acc[j].y);
                }
            }
        }
    }
    auto* dst = reinterpret_cast<float2*>(output + idx * 256u + d);
    #pragma unroll
    for (int j = 0; j < Pairs; ++j) dst[j] = acc[j];
}
