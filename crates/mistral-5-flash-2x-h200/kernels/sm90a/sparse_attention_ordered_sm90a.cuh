#pragma once

__device__ __forceinline__ const uint8_t* ordered_cache_row(
    const uint8_t* pool, const H200PageRef* pages, const uint32_t* ids, int token, int dcp,
    uint32_t page_tokens, uint32_t shift, uint32_t page_bytes, uint32_t token_bytes, uint32_t offset
) {
    const uint32_t pos = (ids ? ids[token] : static_cast<uint32_t>(token)) >> dcp;
    const uint32_t page = shift < 32 ? pos >> shift : pos / page_tokens;
    const uint32_t within = pos - page * page_tokens;
    return pool + static_cast<size_t>(pages[page].physical) * page_bytes +
        static_cast<size_t>(within) * token_bytes + offset;
}

template <bool Bf16>
__device__ __forceinline__ float ordered_element(const uint8_t* cache, int d) {
    if constexpr (Bf16) {
        return __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(cache)[d]) << 16);
    } else {
        const auto bits = reinterpret_cast<const __nv_fp8_e4m3*>(cache)[d];
        return static_cast<float>(bits) * load_scale(cache, 512 + (d >> 7) * 4);
    }
}

__device__ __forceinline__ float ordered_dot(float (&partial)[8]) {
    #pragma unroll
    for (int n = 4; n; n >>= 1) {
        #pragma unroll
        for (int j = 0; j < n; ++j) partial[j] += partial[j + n];
    }
    float dot = partial[0];
    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
    dot = __fadd_rn(dot, 0.0f);
    #pragma unroll
    for (int d = 4; d; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
    return dot * 0.0625f;
}

template <bool Bf16>
__global__ void __launch_bounds__(256, 2) ordered_logits_kernel(
    const uint16_t* query, const uint8_t* pool, const __grid_constant__ H200PageGroup tables,
    const uint32_t* ids, const int* counts, int maximum,
    uint32_t page_tokens, uint32_t shift, uint32_t page_bytes, uint32_t token_bytes,
    uint32_t offset, int dcp, float* scores, int heads
) {
    const int row = blockIdx.z;
    const int head = (blockIdx.y << 3) + (threadIdx.x >> 5);
    const int begin = blockIdx.x * 8;
    const int count = counts ? min(maximum, counts[row]) : maximum;
    const int stop = min(count, begin + 8);
    if (begin >= stop) return;
    const int lane = threadIdx.x & 31;
    const int d = (lane & 7) * 32 + (lane >> 3);
    const int stat = row * heads + head;
    const H200PageRef* pages = sparse_page_table(tables, row);
    const uint32_t* selected = ids ? ids + row * maximum : nullptr;
    float q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = __uint_as_float(static_cast<uint32_t>(query[stat * 256 + d + 4 * i]) << 16);
    }
    #pragma unroll 2
    for (int token = begin; token < stop; ++token) {
        const uint8_t* cache = ordered_cache_row(pool, pages, selected, token, dcp, page_tokens,
            shift, page_bytes, token_bytes, offset);
        float partial[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            partial[i] = __fmul_rn(q[i], ordered_element<Bf16>(cache, d + 4 * i));
        }
        const float dot = ordered_dot(partial);
        if (!lane) scores[stat * maximum + token] = dot;
    }
}

template <bool Bf16>
__global__ void __launch_bounds__(256, 2) ordered_values_kernel(
    const float* scores, const uint8_t* pool, const __grid_constant__ H200PageGroup tables,
    const uint32_t* ids, const int* counts, int maximum,
    uint32_t page_tokens, uint32_t shift, uint32_t page_bytes, uint32_t token_bytes,
    uint32_t offset, int dcp, float* output, float* max_logits, float* log_sum_exps
) {
    const int row = blockIdx.y;
    const int stat = row * gridDim.x + blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int count = counts ? min(maximum, counts[row]) : maximum;
    const H200PageRef* pages = sparse_page_table(tables, row);
    const uint32_t* selected = ids ? ids + row * maximum : nullptr;
    float peak = -INFINITY;
    float total = 0.0f;
    float acc = 0.0f;
    for (int base = 0; base < count; base += 32) {
        const int token = base + lane;
        const float score = token < count ? scores[stat * maximum + token] : -INFINITY;
        float next = fmaxf(peak, score);
        #pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            const float earlier = __shfl_up_sync(0xffffffffu, next, delta);
            if (lane >= delta) next = fmaxf(next, earlier);
        }
        float last = __shfl_up_sync(0xffffffffu, next, 1);
        if (lane == 0) last = peak;
        peak = __shfl_sync(0xffffffffu, next, 31);
        const float old = isfinite(last) ? expf(last - next) : 0.0f;
        const float weight = expf(score - next);
        const auto* cache = token < count ? ordered_cache_row(pool, pages, selected, token, dcp,
            page_tokens, shift, page_bytes, token_bytes, offset) : nullptr;
        const int len = min(32, count - base);
        #pragma unroll 8
        for (int i = 0; i < len; ++i) {
            const uintptr_t addr = __shfl_sync(0xffffffffu, reinterpret_cast<uintptr_t>(cache), i);
            const float v = ordered_element<Bf16>(reinterpret_cast<const uint8_t*>(addr), 256 + threadIdx.x);
            const float a = __shfl_sync(0xffffffffu, old, i);
            const float w = __shfl_sync(0xffffffffu, weight, i);
            total = fmaf(total, a, w);
            if constexpr (Bf16) acc = fmaf(acc, a, __fmul_rn(w, v));
            else acc = fmaf(w, v, __fmul_rn(acc, a));
        }
    }
    output[stat * 256 + threadIdx.x] = total > 0.0f ? acc / total : 0.0f;
    if (threadIdx.x == 0) {
        max_logits[stat] = total > 0.0f ? peak : -INFINITY;
        log_sum_exps[stat] = total > 0.0f ? peak + logf(total) : -INFINITY;
    }
}

H200Status ordered_attention(
    const uint16_t* query, const uint8_t* pool, const H200PageGroup& pages,
    const uint32_t* ids, const int* counts, int maximum,
    uint32_t page_tokens, uint32_t page_bytes, uint32_t token_bytes, uint32_t offset, int dcp,
    float* output, float* max_logits, float* log_sum_exps, int rows, int heads,
    void* workspace, size_t workspace_bytes, cudaStream_t stream
) {
    const bool bf16 = pages.mode == H200AttentionMode::OrderedBf16;
    if ((!bf16 && pages.mode != H200AttentionMode::OrderedFp8) ||
        !workspace || !pointer_aligned(workspace, 4) ||
        static_cast<size_t>(rows) * heads * maximum * sizeof(float) > workspace_bytes) {
        return H200_ERR_INVALID;
    }
    const uint32_t shift = (page_tokens & (page_tokens - 1u)) == 0 ? __builtin_ctz(page_tokens) : 32u;
    float* scores = static_cast<float*>(workspace);
    if (maximum) {
        const auto logits = bf16 ? ordered_logits_kernel<true> : ordered_logits_kernel<false>;
        logits<<<dim3((maximum + 7) / 8, heads / 8, rows), 256, 0, stream>>>(
            query, pool, pages, ids, counts, maximum, page_tokens, shift, page_bytes, token_bytes, offset,
            dcp, scores, heads);
        if (launch_status() != H200_OK) return H200_ERR_CUDA;
    }
    const auto values = bf16 ? ordered_values_kernel<true> : ordered_values_kernel<false>;
    values<<<dim3(heads, rows), 256, 0, stream>>>(
        scores, pool, pages, ids, counts, maximum, page_tokens, shift, page_bytes, token_bytes, offset,
        dcp, output, max_logits, log_sum_exps);
    return launch_status();
}
