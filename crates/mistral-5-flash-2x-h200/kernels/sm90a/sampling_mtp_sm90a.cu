#include "sample_rows_sm90a.cuh"
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>

namespace {

constexpr int kThreads = 256;
constexpr int kArgmaxBlocks = h200_sampling::kMaxima;
constexpr int kCompactBlocks = h200_sampling::kPartials;
constexpr int kMaxDevices = 16;
constexpr int kMaxMtpRows = 6;
constexpr int kMtpParts = 32;
constexpr int kMaxBatchSeqs = 64;
constexpr int kSmemCandCap = 2048;
constexpr int kMtpCandCap = 128;
constexpr int kBatchCandCap = 128;
constexpr int kFinalizeCap = 2048;

struct DeviceSamplingScratch {
    uint8_t *storage;
    size_t storage_bytes;
    int vocab_cap;
    void *temp;
    size_t temp_bytes;
    float *argmax_values;
    uint32_t *argmax_indices;
    float *part_sums;
    size_t mtp_bytes;
    size_t batch_bytes;
    float *mtp_row_max;
    float *mtp_row_sum;
    float *mtp_draft_lp;
    uint32_t *mtp_tok;
    float *mtp_lp;
    int *mtp_acc_flag;
    float *mtp_part_max;
    float *mtp_part_sum;
    float *mtp_part_rej_max;
    uint32_t *mtp_part_idx;
    int *mtp_part_cand_count;
    uint32_t *mtp_part_cand_idx;
    float *mtp_part_cand_val;
    uint32_t *mtp_part_done;
    uint32_t *mtp_row_done;
    float *mtp_row_probs;
    float *mtp_masked_logits;
    int mtp_vocab_cap;
    float *batch_row_max;
    float *batch_row_sum;
    float *batch_draft_lp;
    float *batch_lp;
    uint32_t *batch_tok;
    int *batch_acc_flag;
    float *batch_part_max;
    float *batch_part_sum;
    float *batch_part_rej_max;
    uint32_t *batch_part_idx;
    int *batch_part_cand_count;
    uint32_t *batch_part_cand_idx;
    float *batch_part_cand_val;
    uint32_t *batch_part_done;
    uint32_t *batch_row_done;
};

std::mutex g_sampling_mutex[kMaxDevices];
constexpr size_t kScalarBytes = kArgmaxBlocks * (sizeof(float) + sizeof(uint32_t)) +
    kCompactBlocks * sizeof(float);
std::map<cudaStream_t, DeviceSamplingScratch> g_sampling[kMaxDevices];

H200Status cuda_status(cudaError_t status) {
    return status == cudaSuccess ? H200_OK : H200_ERR_CUDA;
}

H200Status launch_status() {
    return cuda_status(cudaGetLastError());
}

H200Status check_growth_allowed(cudaStream_t active) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(active, &capture) != cudaSuccess) {
        return H200_ERR_CUDA;
    }
    return capture == cudaStreamCaptureStatusNone ? H200_OK : H200_ERR_UNSUPPORTED;
}

H200Status erase_allocation(void *ptr, size_t bytes, cudaStream_t active) {
    if (cudaMemsetAsync(ptr, 0, bytes, active) != cudaSuccess ||
        cudaStreamSynchronize(active) != cudaSuccess) {
        return H200_ERR_CUDA;
    }
    return cuda_status(cudaFree(ptr));
}

size_t sampling_views(const DeviceSamplingScratch &s, H200BufferView *views) {
    size_t count = 0;
    const auto add = [&](void *ptr, size_t bytes) {
        if (ptr && bytes) {
            views[count++] = H200BufferView{ptr, bytes};
        }
    };
    add(s.argmax_values, kScalarBytes);
    add(s.storage, s.storage_bytes);
    add(s.temp, s.temp_bytes);
    add(s.mtp_row_max, s.mtp_bytes);
    add(s.batch_row_max, s.batch_bytes);
    const size_t row_bytes = static_cast<size_t>(s.mtp_vocab_cap) * sizeof(float);
    add(s.mtp_row_probs, kMaxMtpRows * row_bytes);
    add(s.mtp_masked_logits, row_bytes);
    return count;
}

H200Status ensure_min_p_scratch(int device, cudaStream_t active, int vocab, size_t temp_needed,
                                DeviceSamplingScratch **out) {
    if (device < 0 || device >= kMaxDevices || vocab <= 0) {
        return H200_ERR_INVALID;
    }
    DeviceSamplingScratch &s = g_sampling[device][active];
    if (s.vocab_cap < vocab) {
        H200Status allow = check_growth_allowed(active);
        if (allow != H200_OK) {
            return allow;
        }
        const int cap = vocab;
        const size_t entries = static_cast<size_t>(cap);
        const size_t needed = 64u + entries * sizeof(unsigned long long) * 2u +
            ((entries + kThreads - 1) / kThreads) * sizeof(double);
        if (s.storage) {
            if (erase_allocation(s.storage, s.storage_bytes, active) != H200_OK) {
                return H200_ERR_CUDA;
            }
            s.storage = nullptr;
            s.storage_bytes = 0;
            s.vocab_cap = 0;
        }
        cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&s.storage), needed);
        if (err != cudaSuccess) {
            return H200_ERR_CUDA;
        }
        s.storage_bytes = needed;
        s.vocab_cap = cap;
    }
    if (temp_needed > s.temp_bytes) {
        H200Status allow = check_growth_allowed(active);
        if (allow != H200_OK) {
            return allow;
        }
        if (s.temp) {
            if (erase_allocation(s.temp, s.temp_bytes, active) != H200_OK) {
                return H200_ERR_CUDA;
            }
            s.temp = nullptr;
            s.temp_bytes = 0;
        }
        cudaError_t err = cudaMalloc(&s.temp, temp_needed);
        if (err != cudaSuccess) {
            return H200_ERR_CUDA;
        }
        s.temp_bytes = temp_needed;
    }
    *out = &s;
    return H200_OK;
}

H200Status ensure_scalar_scratch(int device, cudaStream_t active, DeviceSamplingScratch **out) {
    if (device < 0 || device >= kMaxDevices) {
        return H200_ERR_INVALID;
    }
    DeviceSamplingScratch &s = g_sampling[device][active];
    if (!s.argmax_values) {
        H200Status allow = check_growth_allowed(active);
        if (allow != H200_OK) {
            return allow;
        }
        void *block = nullptr;
        if (cudaMalloc(&block, kScalarBytes) != cudaSuccess) {
            return H200_ERR_CUDA;
        }
        s.argmax_values = static_cast<float *>(block);
        s.argmax_indices = reinterpret_cast<uint32_t *>(s.argmax_values + kArgmaxBlocks);
        s.part_sums = reinterpret_cast<float *>(s.argmax_indices + kArgmaxBlocks);
    }
    *out = &s;
    return H200_OK;
}

H200Status ensure_mtp_scratch(int device, cudaStream_t active, int vocab, bool need_probs,
                              DeviceSamplingScratch **out) {
    if (device < 0 || device >= kMaxDevices || vocab <= 0) {
        return H200_ERR_INVALID;
    }
    DeviceSamplingScratch &s = g_sampling[device][active];
    if (!s.mtp_row_max) {
        H200Status allow = check_growth_allowed(active);
        if (allow != H200_OK) {
            return allow;
        }
        const size_t part_elems = static_cast<size_t>(kMaxMtpRows) * kMtpParts;
        const size_t cand_elems = part_elems * kMtpCandCap;
        const size_t bytes = kMaxMtpRows * (sizeof(float) * 4u + sizeof(uint32_t) * 2u + sizeof(int)) +
            sizeof(uint32_t) + part_elems * (sizeof(float) * 3u + sizeof(uint32_t) + sizeof(int)) +
            cand_elems * (sizeof(uint32_t) + sizeof(float));
        void *block = nullptr;
        if (cudaMalloc(&block, bytes) != cudaSuccess) {
            return H200_ERR_CUDA;
        }
        uint8_t *cur = static_cast<uint8_t *>(block);
        float *row_max = reinterpret_cast<float *>(cur);
        float *row_sum = row_max + kMaxMtpRows;
        float *draft_lp = row_sum + kMaxMtpRows;
        float *lp = draft_lp + kMaxMtpRows;
        float *part_max = lp + kMaxMtpRows;
        float *part_sum = part_max + part_elems;
        float *part_rej_max = part_sum + part_elems;
        float *part_cand_val = part_rej_max + part_elems;
        uint32_t *tok = reinterpret_cast<uint32_t *>(part_cand_val + cand_elems);
        uint32_t *part_idx = tok + kMaxMtpRows;
        uint32_t *part_cand_idx = part_idx + part_elems;
        uint32_t *part_done = part_cand_idx + cand_elems;
        uint32_t *row_done = part_done + kMaxMtpRows;
        int *acc_flag = reinterpret_cast<int *>(row_done + 1);
        int *part_cand_count = acc_flag + kMaxMtpRows;
        cudaError_t err = cudaMemsetAsync(
            part_done, 0, static_cast<size_t>(kMaxMtpRows + 1) * sizeof(uint32_t), active);
        if (err != cudaSuccess) {
            cudaFree(block);
            return H200_ERR_CUDA;
        }
        s.mtp_bytes = bytes;
        s.mtp_row_max = row_max;
        s.mtp_row_sum = row_sum;
        s.mtp_draft_lp = draft_lp;
        s.mtp_lp = lp;
        s.mtp_part_max = part_max;
        s.mtp_part_sum = part_sum;
        s.mtp_part_rej_max = part_rej_max;
        s.mtp_part_cand_val = part_cand_val;
        s.mtp_tok = tok;
        s.mtp_part_idx = part_idx;
        s.mtp_part_cand_idx = part_cand_idx;
        s.mtp_part_done = part_done;
        s.mtp_row_done = row_done;
        s.mtp_acc_flag = acc_flag;
        s.mtp_part_cand_count = part_cand_count;
    }
    if (need_probs && s.mtp_vocab_cap < vocab) {
        H200Status allow = check_growth_allowed(active);
        if (allow != H200_OK) {
            return allow;
        }
        const int cap = vocab;
        if (s.mtp_row_probs) {
            if (erase_allocation(s.mtp_row_probs, static_cast<size_t>(s.mtp_vocab_cap) * kMaxMtpRows * sizeof(float), active) != H200_OK) {
                return H200_ERR_CUDA;
            }
            s.mtp_row_probs = nullptr;
        }
        if (s.mtp_masked_logits) {
            if (erase_allocation(s.mtp_masked_logits, static_cast<size_t>(s.mtp_vocab_cap) * sizeof(float), active) != H200_OK) {
                return H200_ERR_CUDA;
            }
            s.mtp_masked_logits = nullptr;
        }
        s.mtp_vocab_cap = 0;
        const size_t prob_bytes = static_cast<size_t>(kMaxMtpRows) * cap * sizeof(float);
        if (cudaMalloc(reinterpret_cast<void **>(&s.mtp_row_probs), prob_bytes) != cudaSuccess) {
            return H200_ERR_CUDA;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&s.mtp_masked_logits),
                       static_cast<size_t>(cap) * sizeof(float)) != cudaSuccess) {
            cudaFree(s.mtp_row_probs);
            s.mtp_row_probs = nullptr;
            return H200_ERR_CUDA;
        }
        s.mtp_vocab_cap = cap;
    }
    *out = &s;
    return H200_OK;
}

H200Status ensure_mtp_batch_scratch(int device, cudaStream_t active,
                                    DeviceSamplingScratch **out) {
    if (device < 0 || device >= kMaxDevices) {
        return H200_ERR_INVALID;
    }
    DeviceSamplingScratch &s = g_sampling[device][active];
    if (!s.batch_row_max) {
        H200Status allow = check_growth_allowed(active);
        if (allow != H200_OK) {
            return allow;
        }
        const size_t total_rows = static_cast<size_t>(kMaxBatchSeqs) * kMaxMtpRows;
        const size_t total_parts = total_rows * kMtpParts;
        const size_t total_cands = total_parts * kBatchCandCap;
        const size_t bytes = total_rows * (sizeof(float) * 4u + sizeof(uint32_t) * 2u + sizeof(int)) +
            kMaxBatchSeqs * sizeof(uint32_t) +
            total_parts * (sizeof(float) * 3u + sizeof(uint32_t) + sizeof(int)) +
            total_cands * (sizeof(uint32_t) + sizeof(float));
        void *block = nullptr;
        if (cudaMalloc(&block, bytes) != cudaSuccess) {
            return H200_ERR_CUDA;
        }
        uint8_t *cur = static_cast<uint8_t *>(block);
        float *row_max = reinterpret_cast<float *>(cur);
        float *row_sum = row_max + total_rows;
        float *draft_lp = row_sum + total_rows;
        float *lp = draft_lp + total_rows;
        float *part_max = lp + total_rows;
        float *part_sum = part_max + total_parts;
        float *part_rej_max = part_sum + total_parts;
        float *part_cand_val = part_rej_max + total_parts;
        uint32_t *tok = reinterpret_cast<uint32_t *>(part_cand_val + total_cands);
        uint32_t *part_idx = tok + total_rows;
        uint32_t *part_cand_idx = part_idx + total_parts;
        uint32_t *part_done = part_cand_idx + total_cands;
        uint32_t *row_done = part_done + total_rows;
        int *acc_flag = reinterpret_cast<int *>(row_done + kMaxBatchSeqs);
        int *part_cand_count = acc_flag + total_rows;
        cudaError_t err = cudaMemsetAsync(
            part_done, 0, (total_rows + kMaxBatchSeqs) * sizeof(uint32_t), active);
        if (err != cudaSuccess) {
            cudaFree(block);
            return H200_ERR_CUDA;
        }
        s.batch_bytes = bytes;
        s.batch_row_max = row_max;
        s.batch_row_sum = row_sum;
        s.batch_draft_lp = draft_lp;
        s.batch_lp = lp;
        s.batch_part_max = part_max;
        s.batch_part_sum = part_sum;
        s.batch_part_rej_max = part_rej_max;
        s.batch_part_cand_val = part_cand_val;
        s.batch_tok = tok;
        s.batch_part_idx = part_idx;
        s.batch_part_cand_idx = part_cand_idx;
        s.batch_part_done = part_done;
        s.batch_row_done = row_done;
        s.batch_acc_flag = acc_flag;
        s.batch_part_cand_count = part_cand_count;
    }
    *out = &s;
    return H200_OK;
}

__device__ __forceinline__ float4 ldg_ef_f4(const float4 *ptr) {
    float4 out;
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm("ld.global.L1::evict_first.L2::256B.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
        : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
        : "l"(ptr), "l"(policy));
    return out;
}

__device__ __forceinline__ void st_cs_f4(float4 *ptr, float4 val) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w));
}

__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t *ptr) {
    uint32_t out;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(out) : "l"(ptr));
    return out;
}

__device__ __forceinline__ int ld_cg_i32(const int *ptr) {
    int out;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(out) : "l"(ptr));
    return out;
}

__device__ __forceinline__ float ld_cg_f32(const float *ptr) {
    float out;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(out) : "l"(ptr));
    return out;
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t *ptr) {
    uint32_t old;
    asm volatile("atom.global.gpu.acq_rel.add.u32 %0, [%1], 1;"
                 : "=r"(old)
                 : "l"(ptr)
                 : "memory");
    return old;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t *ptr, uint32_t val) {
    asm volatile("st.global.relaxed.gpu.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ float better_value(float value, float best) {
    return isnan(value) ? best : fmaxf(value, best);
}

__device__ __forceinline__ bool token_allowed(int index, const uint64_t *mask, size_t mask_words) {
    if (!mask) {
        return true;
    }
    const size_t word = static_cast<size_t>(index) >> 6;
    return word < mask_words &&
        (mask[word] & (1ull << (static_cast<unsigned int>(index) & 63u))) != 0ull;
}

__device__ __forceinline__ unsigned int mask_nibble_aligned4(
    int base, const uint64_t *mask, size_t mask_words) {
    const size_t word = static_cast<size_t>(base) >> 6;
    if (word >= mask_words) {
        return 0u;
    }
    return static_cast<unsigned int>((mask[word] >> (static_cast<unsigned int>(base) & 63u)) & 0xfu);
}

__device__ __forceinline__ double uniform01(uint64_t seed, uint64_t step, uint64_t domain) {
    uint64_t value = seed ^ (step * 0x9e3779b97f4a7c15ull) ^
        (domain * 0xd1b54a32d192ed03ull);
    value += 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    value ^= value >> 31;
    return static_cast<double>(value >> 11) * (1.0 / 9007199254740992.0);
}

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float warp_reduce_max(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
    }
    return value;
}

__device__ __forceinline__ uint32_t warp_reduce_max_u32(uint32_t value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xffffffffu, value, offset);
        if (other > value) {
            value = other;
        }
    }
    return value;
}

__device__ __forceinline__ float block_reduce_sum(float value) {
    __shared__ float shared[kThreads / 32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    value = warp_reduce_sum(value);
    if (lane == 0u) {
        shared[warp] = value;
    }
    __syncthreads();
    if (warp == 0u) {
        value = lane < (blockDim.x >> 5u) ? shared[lane] : 0.0f;
        value = warp_reduce_sum(value);
        if (lane == 0u) {
            shared[0] = value;
        }
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ float block_reduce_max(float value) {
    __shared__ float shared[kThreads / 32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    value = warp_reduce_max(value);
    if (lane == 0u) {
        shared[warp] = value;
    }
    __syncthreads();
    if (warp == 0u) {
        value = lane < (blockDim.x >> 5u) ? shared[lane] : -CUDART_INF_F;
        value = warp_reduce_max(value);
        if (lane == 0u) {
            shared[0] = value;
        }
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ int block_reduce_sum_i32(int value) {
    __shared__ int shared[kThreads / 32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    if (lane == 0u) {
        shared[warp] = value;
    }
    __syncthreads();
    if (warp == 0u) {
        value = lane < (blockDim.x >> 5u) ? shared[lane] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_xor_sync(0xffffffffu, value, offset);
        }
        if (lane == 0u) {
            shared[0] = value;
        }
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ uint32_t block_reduce_max_u32(uint32_t value) {
    __shared__ uint32_t shared[kThreads / 32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    value = warp_reduce_max_u32(value);
    if (lane == 0u) {
        shared[warp] = value;
    }
    __syncthreads();
    if (warp == 0u) {
        value = lane < (blockDim.x >> 5u) ? shared[lane] : 0u;
        value = warp_reduce_max_u32(value);
        if (lane == 0u) {
            shared[0] = value;
        }
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ void online_argmax_sum_update(
    float value, uint32_t index, float &best, uint32_t &best_index, float &sum) {
    if (isnan(value)) {
        return;
    }
    const bool better = value > best || (value == best && index < best_index);
    if (isfinite(value)) {
        if (value > best) {
            sum = isfinite(best) ? (sum * expf(best - value) + 1.0f) : 1.0f;
            best = value;
            best_index = index;
        } else {
            if (better) {
                best_index = index;
            }
            if (isfinite(best)) {
                sum += expf(value - best);
            }
        }
    } else if (better) {
        best = value;
        best_index = index;
        sum = 0.0f;
    }
}

__device__ __forceinline__ void online_argmax_sum_merge(
    float other_best, uint32_t other_idx, float other_sum,
    float &best, uint32_t &best_index, float &sum) {
    const bool win_other = other_best > best || (other_best == best && other_idx < best_index);
    const float new_best = win_other ? other_best : best;
    const uint32_t new_idx = win_other ? other_idx : best_index;
    float new_sum = 0.0f;
    if (isfinite(new_best)) {
        if (isfinite(best)) {
            new_sum += sum * expf(best - new_best);
        }
        if (isfinite(other_best)) {
            new_sum += other_sum * expf(other_best - new_best);
        }
    }
    best = new_best;
    best_index = new_idx;
    sum = new_sum;
}

__device__ __forceinline__ void online_softmax_update(float scaled, float &best, float &sum) {
    if (!isfinite(scaled)) {
        return;
    }
    if (scaled > best) {
        sum = isfinite(best) ? (sum * expf(best - scaled) + 1.0f) : 1.0f;
        best = scaled;
    } else if (isfinite(best)) {
        sum += expf(scaled - best);
    }
}

__device__ __forceinline__ void online_softmax_merge(
    float other_best, float other_sum, float &best, float &sum) {
    const float new_best = fmaxf(best, other_best);
    float new_sum = 0.0f;
    if (isfinite(new_best)) {
        if (isfinite(best)) {
            new_sum += sum * expf(best - new_best);
        }
        if (isfinite(other_best)) {
            new_sum += other_sum * expf(other_best - new_best);
        }
    }
    best = new_best;
    sum = new_sum;
}

__device__ __forceinline__ float block_inclusive_scan_256(float val, float *s_buf) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const float n = __shfl_up_sync(0xffffffffu, val, offset);
        if (lane >= static_cast<uint32_t>(offset)) {
            val += n;
        }
    }
    if (lane == 31u) {
        s_buf[warp] = val;
    }
    __syncthreads();
    if (warp == 0u) {
        float w = lane < 8u ? s_buf[lane] : 0.0f;
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            const float n = __shfl_up_sync(0xffffffffu, w, offset);
            if (lane >= static_cast<uint32_t>(offset)) {
                w += n;
            }
        }
        if (lane < 8u) {
            s_buf[lane] = w;
        }
    }
    __syncthreads();
    return warp > 0u ? val + s_buf[warp - 1u] : val;
}

__device__ __forceinline__ void block_sort_pairs_by_idx(
    uint32_t *s_idx, float *s_val, int kept) {
    if (kept <= 1) {
        return;
    }
    if (kept <= 32) {
        if (threadIdx.x < 32u) {
            const int lane = static_cast<int>(threadIdx.x);
            uint32_t my_idx = lane < kept ? s_idx[lane] : 0xffffffffu;
            float my_val = lane < kept ? s_val[lane] : 0.0f;
            int rank = 0;
            if (lane < kept) {
                for (int j = 0; j < kept; ++j) {
                    if (s_idx[j] < my_idx) {
                        ++rank;
                    }
                }
            }
            __syncwarp();
            if (lane < kept) {
                s_idx[rank] = my_idx;
                s_val[rank] = my_val;
            }
        }
        __syncthreads();
        return;
    }
    int pow2 = 1;
    while (pow2 < kept) {
        pow2 <<= 1;
    }
    for (int i = kept + static_cast<int>(threadIdx.x); i < pow2; i += kThreads) {
        s_idx[i] = 0xffffffffu;
        s_val[i] = 0.0f;
    }
    __syncthreads();
    for (int k = 2; k <= pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = static_cast<int>(threadIdx.x); i < pow2; i += kThreads) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t ai = s_idx[i];
                    const uint32_t bi = s_idx[ixj];
                    const bool asc = (i & k) == 0;
                    if ((asc && ai > bi) || (!asc && ai < bi)) {
                        const float av = s_val[i];
                        s_idx[i] = bi;
                        s_idx[ixj] = ai;
                        s_val[i] = s_val[ixj];
                        s_val[ixj] = av;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ int warp_select_from_smem(
    const uint32_t *s_idx, const float *s_val, int kept, float draw) {
    const uint32_t lane = threadIdx.x;
    const float rv = lane < static_cast<uint32_t>(kept) ? s_val[lane] : 0.0f;
    float pref = rv;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float n = __shfl_up_sync(0xffffffffu, pref, off);
        if (lane >= static_cast<uint32_t>(off)) {
            pref += n;
        }
    }
    const float prev = pref - rv;
    const bool hit = rv > 0.0f && draw >= prev && draw < pref;
    const unsigned int ballot = __ballot_sync(0xffffffffu, hit);
    if (ballot == 0u) {
        return -1;
    }
    return static_cast<int>(s_idx[__ffs(static_cast<int>(ballot)) - 1]);
}

__device__ __forceinline__ uint32_t block_select_from_smem(
    const uint32_t *s_idx, const float *s_val, int kept, float draw,
    uint32_t vocab, float *s_scan, float *s_block_total, uint32_t *s_selected) {
    if (threadIdx.x == 0u) {
        *s_selected = vocab;
    }
    __syncthreads();
    if (kept <= 32) {
        if (threadIdx.x < 32u) {
            const int chosen = warp_select_from_smem(s_idx, s_val, kept, draw);
            if (threadIdx.x == 0u && chosen >= 0) {
                *s_selected = static_cast<uint32_t>(chosen);
            }
        }
        __syncthreads();
        return *s_selected;
    }
    float running = 0.0f;
    for (int base = 0; base < kept; base += kThreads) {
        const int i = base + static_cast<int>(threadIdx.x);
        const float rv = i < kept ? s_val[i] : 0.0f;
        const float pref = block_inclusive_scan_256(rv, s_scan);
        if (threadIdx.x == kThreads - 1u) {
            *s_block_total = pref;
        }
        if (rv > 0.0f) {
            const float prev = running + pref - rv;
            const float cur = running + pref;
            if (*s_selected == vocab && draw >= prev && draw < cur) {
                *s_selected = s_idx[i];
            }
        }
        __syncthreads();
        if (*s_selected != vocab) {
            break;
        }
        running += *s_block_total;
        __syncthreads();
    }
    return *s_selected;
}

__device__ __forceinline__ void emit_cand_warp(
    unsigned int my_bits, uint32_t base_idx,
    float s0, float s1, float s2, float s3,
    uint32_t *s_cand_idx, float *s_cand_val, uint32_t *s_cand_count, int *s_overflow) {
    if (!__any_sync(0xffffffffu, my_bits != 0u)) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const int my_n = __popc(my_bits);
    int pref = my_n;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, pref, off);
        if (lane >= static_cast<uint32_t>(off)) {
            pref += n;
        }
    }
    const int warp_total = __shfl_sync(0xffffffffu, pref, 31);
    uint32_t slot_base = 0u;
    if (lane == 31u) {
        slot_base = atomicAdd(s_cand_count, static_cast<uint32_t>(warp_total));
    }
    slot_base = __shfl_sync(0xffffffffu, slot_base, 31);
    if (slot_base >= static_cast<uint32_t>(kSmemCandCap) ||
        static_cast<uint32_t>(warp_total) > static_cast<uint32_t>(kSmemCandCap) - slot_base) {
        if (lane == 31u) {
            atomicExch(s_overflow, 1);
        }
        return;
    }
    uint32_t dst = slot_base + static_cast<uint32_t>(pref - my_n);
    if (my_bits & 1u) {
        s_cand_idx[dst] = base_idx;
        s_cand_val[dst] = s0;
        ++dst;
    }
    if (my_bits & 2u) {
        s_cand_idx[dst] = base_idx + 1u;
        s_cand_val[dst] = s1;
        ++dst;
    }
    if (my_bits & 4u) {
        s_cand_idx[dst] = base_idx + 2u;
        s_cand_val[dst] = s2;
        ++dst;
    }
    if (my_bits & 8u) {
        s_cand_idx[dst] = base_idx + 3u;
        s_cand_val[dst] = s3;
    }
}

template <int CandCap>
__device__ __forceinline__ void collect_part_minp(
    const float *logits, float *out_probs_zero, const uint64_t *mask, size_t mask_words,
    int vocab, int part, float inv_t, float min_log, bool has_min_p,
    float *part_max_out, float *part_sum_out, float *part_rej_max_out, int *part_cand_count_out,
    uint32_t *part_cand_idx_out, float *part_cand_val_out) {
    const bool has_mask = mask != nullptr;
    const bool zero_probs = out_probs_zero != nullptr && out_probs_zero != logits;
    const bool logits_aligned = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    const bool probs_aligned = zero_probs && ((reinterpret_cast<uintptr_t>(out_probs_zero) & 15u) == 0u);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (!has_min_p) {
        float local_max = -CUDART_INF_F;
        float local_sum = 0.0f;
        if (logits_aligned) {
            const int vec_count = vocab >> 2;
            const int vec_chunk = (vec_count + kMtpParts - 1) / kMtpParts;
            const int vbegin = part * vec_chunk;
            const int vend = vbegin + vec_chunk < vec_count ? vbegin + vec_chunk : vec_count;
            const float4 *lv = reinterpret_cast<const float4 *>(logits);
            float4 *pv = probs_aligned ? reinterpret_cast<float4 *>(out_probs_zero) : nullptr;
            for (int vi = vbegin + static_cast<int>(threadIdx.x); vi < vend; vi += kThreads) {
                const float4 v = ldg_ef_f4(lv + vi);
                const int base = vi << 2;
                if (zero_probs) {
                    if (probs_aligned) {
                        st_cs_f4(pv + vi, z4);
                    } else {
                        out_probs_zero[base] = 0.0f;
                        out_probs_zero[base + 1] = 0.0f;
                        out_probs_zero[base + 2] = 0.0f;
                        out_probs_zero[base + 3] = 0.0f;
                    }
                }
                if (!has_mask) {
                    online_softmax_update(v.x * inv_t, local_max, local_sum);
                    online_softmax_update(v.y * inv_t, local_max, local_sum);
                    online_softmax_update(v.z * inv_t, local_max, local_sum);
                    online_softmax_update(v.w * inv_t, local_max, local_sum);
                } else {
                    const unsigned int nib = mask_nibble_aligned4(base, mask, mask_words);
                    if (nib & 1u) {
                        online_softmax_update(v.x * inv_t, local_max, local_sum);
                    }
                    if (nib & 2u) {
                        online_softmax_update(v.y * inv_t, local_max, local_sum);
                    }
                    if (nib & 4u) {
                        online_softmax_update(v.z * inv_t, local_max, local_sum);
                    }
                    if (nib & 8u) {
                        online_softmax_update(v.w * inv_t, local_max, local_sum);
                    }
                }
            }
            if (part == kMtpParts - 1) {
                const int tail = (vec_count << 2) + static_cast<int>(threadIdx.x);
                if (tail < vocab) {
                    const float val = logits[tail];
                    if (zero_probs) {
                        out_probs_zero[tail] = 0.0f;
                    }
                    if (!has_mask || token_allowed(tail, mask, mask_words)) {
                        online_softmax_update(val * inv_t, local_max, local_sum);
                    }
                }
            }
        } else {
            const int chunk = (vocab + kMtpParts - 1) / kMtpParts;
            const int begin = part * chunk;
            const int end = begin + chunk < vocab ? begin + chunk : vocab;
            for (int i = begin + static_cast<int>(threadIdx.x); i < end; i += kThreads) {
                const float val = logits[i];
                if (zero_probs) {
                    out_probs_zero[i] = 0.0f;
                }
                if (!has_mask || token_allowed(i, mask, mask_words)) {
                    online_softmax_update(val * inv_t, local_max, local_sum);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, local_max, off);
            const float os = __shfl_xor_sync(0xffffffffu, local_sum, off);
            online_softmax_merge(om, os, local_max, local_sum);
        }
        __shared__ float s_m[kThreads / 32];
        __shared__ float s_d[kThreads / 32];
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        if (lane == 0u) {
            s_m[warp] = local_max;
            s_d[warp] = local_sum;
        }
        __syncthreads();
        if (warp == 0u) {
            float bm = lane < (kThreads / 32) ? s_m[lane] : -CUDART_INF_F;
            float bd = lane < (kThreads / 32) ? s_d[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, bm, off);
                const float os = __shfl_xor_sync(0xffffffffu, bd, off);
                online_softmax_merge(om, os, bm, bd);
            }
            if (lane == 0u) {
                *part_max_out = bm;
                *part_sum_out = bd;
                *part_rej_max_out = bm;
                *part_cand_count_out = -1;
            }
        }
        return;
    }

    __shared__ uint32_t s_cand_idx[kSmemCandCap];
    __shared__ float s_cand_val[kSmemCandCap];
    __shared__ uint32_t s_cand_count;
    __shared__ uint32_t s_out_count;
    __shared__ int s_overflow;
    __shared__ float s_lo;
    __shared__ float s_hi;
    if (threadIdx.x == 0u) {
        s_cand_count = 0u;
        s_out_count = 0u;
        s_overflow = 0;
    }
    __syncthreads();

    float w_max = -CUDART_INF_F;
    if (logits_aligned) {
        const int vec_count = vocab >> 2;
        const int vec_chunk = (vec_count + kMtpParts - 1) / kMtpParts;
        const int vbegin = part * vec_chunk;
        const int vend = vbegin + vec_chunk < vec_count ? vbegin + vec_chunk : vec_count;
        const float4 *lv = reinterpret_cast<const float4 *>(logits);
        float4 *pv = probs_aligned ? reinterpret_cast<float4 *>(out_probs_zero) : nullptr;
        const int lane = static_cast<int>(threadIdx.x & 31u);
        const int warp_off = static_cast<int>(threadIdx.x & ~31u);
        const bool sync_after_first = (vbegin + kThreads * 2) < vend;
        for (int iter = 0; vbegin + iter * (kThreads * 2) < vend; ++iter) {
            const int base_v = vbegin + iter * (kThreads * 2) + warp_off;
            const int v0 = base_v + lane;
            const int v1 = base_v + kThreads + lane;
            float a0 = -CUDART_INF_F, a1 = -CUDART_INF_F, a2 = -CUDART_INF_F, a3 = -CUDART_INF_F;
            float b0 = -CUDART_INF_F, b1 = -CUDART_INF_F, b2 = -CUDART_INF_F, b3 = -CUDART_INF_F;
            float it_max = -CUDART_INF_F;
            if (v0 < vend) {
                const float4 raw0 = ldg_ef_f4(lv + v0);
                const int bidx0 = v0 << 2;
                if (zero_probs) {
                    if (probs_aligned) {
                        st_cs_f4(pv + v0, z4);
                    } else {
                        out_probs_zero[bidx0] = 0.0f;
                        out_probs_zero[bidx0 + 1] = 0.0f;
                        out_probs_zero[bidx0 + 2] = 0.0f;
                        out_probs_zero[bidx0 + 3] = 0.0f;
                    }
                }
                const unsigned int nib0 = has_mask ? mask_nibble_aligned4(bidx0, mask, mask_words) : 0xfu;
                a0 = (nib0 & 1u) ? raw0.x * inv_t : -CUDART_INF_F;
                a1 = (nib0 & 2u) ? raw0.y * inv_t : -CUDART_INF_F;
                a2 = (nib0 & 4u) ? raw0.z * inv_t : -CUDART_INF_F;
                a3 = (nib0 & 8u) ? raw0.w * inv_t : -CUDART_INF_F;
                it_max = better_value(a0, it_max);
                it_max = better_value(a1, it_max);
                it_max = better_value(a2, it_max);
                it_max = better_value(a3, it_max);
            }
            if (v1 < vend) {
                const float4 raw1 = ldg_ef_f4(lv + v1);
                const int bidx1 = v1 << 2;
                if (zero_probs) {
                    if (probs_aligned) {
                        st_cs_f4(pv + v1, z4);
                    } else {
                        out_probs_zero[bidx1] = 0.0f;
                        out_probs_zero[bidx1 + 1] = 0.0f;
                        out_probs_zero[bidx1 + 2] = 0.0f;
                        out_probs_zero[bidx1 + 3] = 0.0f;
                    }
                }
                const unsigned int nib1 = has_mask ? mask_nibble_aligned4(bidx1, mask, mask_words) : 0xfu;
                b0 = (nib1 & 1u) ? raw1.x * inv_t : -CUDART_INF_F;
                b1 = (nib1 & 2u) ? raw1.y * inv_t : -CUDART_INF_F;
                b2 = (nib1 & 4u) ? raw1.z * inv_t : -CUDART_INF_F;
                b3 = (nib1 & 8u) ? raw1.w * inv_t : -CUDART_INF_F;
                it_max = better_value(b0, it_max);
                it_max = better_value(b1, it_max);
                it_max = better_value(b2, it_max);
                it_max = better_value(b3, it_max);
            }
            const float w_it = warp_reduce_max(it_max);
            w_max = fmaxf(w_max, w_it);
            if (iter == 0 && sync_after_first) {
                w_max = block_reduce_max(w_max);
                __syncthreads();
            }
            const float w_thresh = isfinite(w_max) ? (w_max + min_log) : CUDART_INF_F;
            unsigned int bits0 = 0u;
            if (v0 < vend) {
                if (isfinite(a0) && a0 >= w_thresh) bits0 |= 1u;
                if (isfinite(a1) && a1 >= w_thresh) bits0 |= 2u;
                if (isfinite(a2) && a2 >= w_thresh) bits0 |= 4u;
                if (isfinite(a3) && a3 >= w_thresh) bits0 |= 8u;
            }
            emit_cand_warp(bits0, static_cast<uint32_t>(v0 << 2), a0, a1, a2, a3,
                           s_cand_idx, s_cand_val, &s_cand_count, &s_overflow);
            unsigned int bits1 = 0u;
            if (v1 < vend) {
                if (isfinite(b0) && b0 >= w_thresh) bits1 |= 1u;
                if (isfinite(b1) && b1 >= w_thresh) bits1 |= 2u;
                if (isfinite(b2) && b2 >= w_thresh) bits1 |= 4u;
                if (isfinite(b3) && b3 >= w_thresh) bits1 |= 8u;
            }
            emit_cand_warp(bits1, static_cast<uint32_t>(v1 << 2), b0, b1, b2, b3,
                           s_cand_idx, s_cand_val, &s_cand_count, &s_overflow);
        }
        if (part == kMtpParts - 1) {
            const int tail_base = vec_count << 2;
            const int tail_i = tail_base + static_cast<int>(threadIdx.x);
            float t_val = -CUDART_INF_F;
            if (tail_i < vocab) {
                const float raw = logits[tail_i];
                if (zero_probs) {
                    out_probs_zero[tail_i] = 0.0f;
                }
                if (!has_mask || token_allowed(tail_i, mask, mask_words)) {
                    t_val = raw * inv_t;
                }
            }
            if (threadIdx.x < 32u && tail_base < vocab) {
                const float w_it = warp_reduce_max(isnan(t_val) ? -CUDART_INF_F : t_val);
                w_max = fmaxf(w_max, w_it);
                const float w_thresh = isfinite(w_max) ? (w_max + min_log) : CUDART_INF_F;
                const unsigned int tbit = (tail_i < vocab && isfinite(t_val) && t_val >= w_thresh) ? 1u : 0u;
                emit_cand_warp(tbit, static_cast<uint32_t>(tail_i), t_val, -CUDART_INF_F,
                               -CUDART_INF_F, -CUDART_INF_F,
                               s_cand_idx, s_cand_val, &s_cand_count, &s_overflow);
            }
        }
    } else {
        const int chunk = (vocab + kMtpParts - 1) / kMtpParts;
        const int begin = part * chunk;
        const int end = begin + chunk < vocab ? begin + chunk : vocab;
        const int lane = static_cast<int>(threadIdx.x & 31u);
        for (int base = begin + static_cast<int>(threadIdx.x & ~31u); base < end; base += kThreads) {
            const int i = base + lane;
            float s0 = -CUDART_INF_F;
            if (i < end) {
                const float raw = logits[i];
                if (zero_probs) {
                    out_probs_zero[i] = 0.0f;
                }
                if (!has_mask || token_allowed(i, mask, mask_words)) {
                    s0 = raw * inv_t;
                }
            }
            const float w_it = warp_reduce_max(isnan(s0) ? -CUDART_INF_F : s0);
            w_max = fmaxf(w_max, w_it);
            const float w_thresh = isfinite(w_max) ? (w_max + min_log) : CUDART_INF_F;
            const unsigned int bit = (i < end && isfinite(s0) && s0 >= w_thresh) ? 1u : 0u;
            emit_cand_warp(bit, static_cast<uint32_t>(i), s0, -CUDART_INF_F,
                           -CUDART_INF_F, -CUDART_INF_F,
                           s_cand_idx, s_cand_val, &s_cand_count, &s_overflow);
        }
    }

    const float part_max = block_reduce_max(w_max);
    if (s_overflow != 0) {
        if (threadIdx.x == 0u) {
            *part_max_out = part_max;
            *part_sum_out = 0.0f;
            *part_rej_max_out = part_max;
            *part_cand_count_out = -1;
        }
        return;
    }
    if (!isfinite(part_max)) {
        if (threadIdx.x == 0u) {
            *part_max_out = part_max;
            *part_sum_out = 0.0f;
            *part_rej_max_out = -CUDART_INF_F;
            *part_cand_count_out = 0;
        }
        return;
    }
    const float part_thresh = part_max + min_log;
    const uint32_t raw_count = s_cand_count;
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base_j = (threadIdx.x & ~31u); base_j < raw_count; base_j += kThreads) {
        const uint32_t j = base_j + lane;
        const float cv = j < raw_count ? s_cand_val[j] : -CUDART_INF_F;
        const bool keep = isfinite(cv) && cv >= part_thresh;
        const unsigned int ballot = __ballot_sync(0xffffffffu, keep);
        const int warp_n = __popc(ballot);
        uint32_t base = 0u;
        if (lane == 0u && warp_n > 0) {
            base = atomicAdd(&s_out_count, static_cast<uint32_t>(warp_n));
        }
        base = __shfl_sync(0xffffffffu, base, 0);
        if (keep) {
            const uint32_t dst = base + static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
            if (dst < static_cast<uint32_t>(CandCap)) {
                part_cand_idx_out[dst] = s_cand_idx[j];
                part_cand_val_out[dst] = cv;
            }
        }
    }
    __syncthreads();
    if (s_out_count <= static_cast<uint32_t>(CandCap)) {
        if (threadIdx.x == 0u) {
            *part_max_out = part_max;
            *part_sum_out = 0.0f;
            *part_rej_max_out = -CUDART_INF_F;
            *part_cand_count_out = static_cast<int>(s_out_count);
        }
        return;
    }
    if (threadIdx.x == 0u) {
        s_lo = part_thresh;
        s_hi = part_max;
    }
    __syncthreads();
    for (int it = 0; it < 16; ++it) {
        const float lo = s_lo;
        const float hi = s_hi;
        const float mid = (0.5f * lo) + (0.5f * hi);
        if (!(mid > lo && mid < hi)) {
            break;
        }
        int local_cnt = 0;
        for (uint32_t j = threadIdx.x; j < raw_count; j += kThreads) {
            const float cv = s_cand_val[j];
            if (isfinite(cv) && cv >= mid) {
                ++local_cnt;
            }
        }
        const int total_cnt = block_reduce_sum_i32(local_cnt);
        if (threadIdx.x == 0u) {
            if (total_cnt > CandCap) {
                s_lo = mid;
            } else {
                s_hi = mid;
            }
        }
        __syncthreads();
    }
    const float cut = s_hi;
    if (threadIdx.x == 0u) {
        s_out_count = 0u;
    }
    __syncthreads();
    float local_rej = -CUDART_INF_F;
    for (uint32_t base_j = (threadIdx.x & ~31u); base_j < raw_count; base_j += kThreads) {
        const uint32_t j = base_j + lane;
        const float cv = j < raw_count ? s_cand_val[j] : -CUDART_INF_F;
        const bool keep = isfinite(cv) && cv >= cut;
        if (j < raw_count && isfinite(cv) && cv >= part_thresh && cv < cut) {
            local_rej = fmaxf(local_rej, cv);
        }
        const unsigned int ballot = __ballot_sync(0xffffffffu, keep);
        const int warp_n = __popc(ballot);
        uint32_t base = 0u;
        if (lane == 0u && warp_n > 0) {
            base = atomicAdd(&s_out_count, static_cast<uint32_t>(warp_n));
        }
        base = __shfl_sync(0xffffffffu, base, 0);
        if (keep) {
            const uint32_t dst = base + static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
            if (dst < static_cast<uint32_t>(CandCap)) {
                part_cand_idx_out[dst] = s_cand_idx[j];
                part_cand_val_out[dst] = cv;
            }
        }
    }
    const float block_rej = block_reduce_max(local_rej);
    if (threadIdx.x == 0u) {
        *part_max_out = part_max;
        *part_sum_out = 0.0f;
        if (s_out_count <= static_cast<uint32_t>(CandCap)) {
            *part_rej_max_out = block_rej;
            *part_cand_count_out = static_cast<int>(s_out_count);
        } else {
            *part_rej_max_out = part_max;
            *part_cand_count_out = -1;
        }
    }
}

__device__ __forceinline__ float compute_row_sum_f4(
    const float *logits, const uint64_t *mask, size_t mask_words,
    int vocab, float inv_t, float row_max, float threshold) {
    float local_sum = 0.0f;
    if (isfinite(row_max)) {
        const bool has_mask = mask != nullptr;
        const bool aligned = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
        if (aligned) {
            const int vec_count = vocab >> 2;
            const float4 *lv = reinterpret_cast<const float4 *>(logits);
            for (int vi = static_cast<int>(threadIdx.x); vi < vec_count; vi += kThreads) {
                const float4 v = ldg_ef_f4(lv + vi);
                const unsigned int nib = has_mask
                    ? mask_nibble_aligned4(vi << 2, mask, mask_words) : 0xfu;
                const float s0 = v.x * inv_t;
                const float s1 = v.y * inv_t;
                const float s2 = v.z * inv_t;
                const float s3 = v.w * inv_t;
                if ((nib & 1u) && isfinite(s0) && s0 >= threshold) local_sum += expf(s0 - row_max);
                if ((nib & 2u) && isfinite(s1) && s1 >= threshold) local_sum += expf(s1 - row_max);
                if ((nib & 4u) && isfinite(s2) && s2 >= threshold) local_sum += expf(s2 - row_max);
                if ((nib & 8u) && isfinite(s3) && s3 >= threshold) local_sum += expf(s3 - row_max);
            }
            const int tail = (vec_count << 2) + static_cast<int>(threadIdx.x);
            if (tail < vocab && (!has_mask || token_allowed(tail, mask, mask_words))) {
                const float s = logits[tail] * inv_t;
                if (isfinite(s) && s >= threshold) local_sum += expf(s - row_max);
            }
        } else {
            for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) {
                if (!has_mask || token_allowed(i, mask, mask_words)) {
                    const float s = logits[i] * inv_t;
                    if (isfinite(s) && s >= threshold) local_sum += expf(s - row_max);
                }
            }
        }
    }
    return block_reduce_sum(local_sum);
}

__device__ __forceinline__ float merge_online_row_sum(
    const float *part_max, const float *part_sum, float row_max) {
    float val = 0.0f;
    if (isfinite(row_max) && threadIdx.x < 32u) {
        const float pm = part_max[threadIdx.x];
        if (isfinite(pm)) {
            val = part_sum[threadIdx.x] * expf(pm - row_max);
        }
    }
    return block_reduce_sum(val);
}

__device__ __forceinline__ float eval_single_prob(
    const float *logits, const uint64_t *mask, size_t mask_words,
    int vocab, uint32_t idx, float inv_t, float row_max, float threshold, float inv_sum) {
    if (idx < static_cast<uint32_t>(vocab) && isfinite(row_max) &&
        token_allowed(static_cast<int>(idx), mask, mask_words)) {
        const float scaled = logits[idx] * inv_t;
        if (isfinite(scaled) && scaled >= threshold) {
            return expf(scaled - row_max) * inv_sum;
        }
    }
    return 0.0f;
}

template <int CandCap>
__device__ __forceinline__ float ordered_candidates(
    const float *part_max, const int *part_cand_count, const uint32_t *part_cand_idx,
    const float *part_cand_val, float row_max, float threshold,
    uint32_t *s_kept_idx, float *s_kept_val, uint32_t *s_kept_count) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    for (int p = static_cast<int>(warp); p < kMtpParts; p += (kThreads / 32)) {
        if (part_max[p] < threshold) {
            continue;
        }
        const int cnt = part_cand_count[p];
        const uint32_t *cidx = part_cand_idx + static_cast<size_t>(p) * CandCap;
        const float *cval = part_cand_val + static_cast<size_t>(p) * CandCap;
        for (int base = 0; base < cnt; base += 32) {
            const int j = base + static_cast<int>(lane);
            bool keep = false;
            uint32_t idx = 0u;
            float val = -CUDART_INF_F;
            if (j < cnt) {
                val = cval[j];
                if (isfinite(val) && val >= threshold) {
                    idx = cidx[j];
                    keep = true;
                }
            }
            const unsigned int ballot = __ballot_sync(0xffffffffu, keep);
            const int wn = __popc(ballot);
            uint32_t slot_base = 0u;
            if (lane == 0u && wn > 0) {
                slot_base = atomicAdd(s_kept_count, static_cast<uint32_t>(wn));
            }
            slot_base = __shfl_sync(0xffffffffu, slot_base, 0);
            if (keep) {
                const uint32_t dst = slot_base + static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
                if (dst < static_cast<uint32_t>(kFinalizeCap)) {
                    s_kept_idx[dst] = idx;
                    s_kept_val[dst] = val;
                }
            }
        }
    }
    __syncthreads();
    const int kept = static_cast<int>(*s_kept_count);
    if (kept > kFinalizeCap) {
        return 0.0f;
    }
    block_sort_pairs_by_idx(s_kept_idx, s_kept_val, kept);
    float local_sum = 0.0f;
    for (int j = static_cast<int>(threadIdx.x); j < kept; j += kThreads) {
        const float weight = expf(s_kept_val[j] - row_max);
        s_kept_val[j] = weight;
        local_sum += weight;
    }
    return block_reduce_sum(local_sum);
}

template <int CandCap>
__device__ __forceinline__ void device_verify_row_minp(
    int row, int depth, uint32_t draft, const float *logits, const float *row_q,
    const uint64_t *mask, size_t mask_words, int vocab,
    float inv_t, float min_log, uint64_t seed, uint64_t step,
    const float *part_max, const float *part_sum, const float *part_rej_max,
    const int *part_cand_count, const uint32_t *part_cand_idx, const float *part_cand_val,
    float *row_max_out, float *row_sum_out, int *acc_flag_out, float *draft_lp_out,
    uint32_t *row_tok_out, float *row_lp_out) {
    __shared__ uint32_t s_kept_idx[kFinalizeCap];
    __shared__ float s_kept_val[kFinalizeCap];
    __shared__ float s_scan[8];
    __shared__ float s_block_total;
    __shared__ float s_row_max;
    __shared__ float s_target_draw;
    __shared__ uint32_t s_kept_count;
    __shared__ uint32_t s_selected;
    __shared__ int s_fallback;
    __shared__ int s_accepted;

    if (threadIdx.x == 0u) {
        s_kept_count = 0u;
        s_fallback = 0;
        s_accepted = 0;
        s_selected = static_cast<uint32_t>(vocab);
    }
    __syncthreads();

    if (threadIdx.x < 32u) {
        const uint32_t lane = threadIdx.x;
        const float pm = part_max[lane];
        const float rm = warp_reduce_max(pm);
        const float thresh = isfinite(rm) ? (rm + min_log) : CUDART_INF_F;
        const int cnt = part_cand_count[lane];
        const bool bad = isfinite(rm) && (part_rej_max[lane] >= thresh || (pm >= thresh && cnt < 0));
        const bool any_bad = __any_sync(0xffffffffu, bad);
        if (lane == 0u) {
            s_row_max = rm;
            if (any_bad || !(min_log > -CUDART_INF_F)) {
                s_fallback = 1;
            }
        }
    }
    __syncthreads();

    const float row_max = s_row_max;
    const float threshold = isfinite(row_max) ? (row_max + min_log) : CUDART_INF_F;
    float sum = 0.0f;

    bool fallback = s_fallback != 0;
    if (!fallback && isfinite(row_max)) {
        sum = ordered_candidates<CandCap>(
            part_max, part_cand_count, part_cand_idx, part_cand_val, row_max, threshold,
            s_kept_idx, s_kept_val, &s_kept_count);
        fallback = s_kept_count > kFinalizeCap;
    }

    if (fallback) {
        sum = !(min_log > -CUDART_INF_F)
            ? merge_online_row_sum(part_max, part_sum, row_max)
            : compute_row_sum_f4(logits, mask, mask_words, vocab, inv_t, row_max, threshold);
    }

    const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
    if (threadIdx.x == 0u) {
        float p_draft = 0.0f;
        if (row < depth) {
            p_draft = eval_single_prob(
                logits, mask, mask_words, vocab, draft, inv_t, row_max, threshold, inv_sum);
        }
        float q_draft = (row_q && draft < static_cast<uint32_t>(vocab))
            ? row_q[draft] : (row_q ? 0.0f : 1.0f);
        if (!isfinite(q_draft) || q_draft < 0.0f) {
            q_draft = 0.0f;
        }
        int accept = 0;
        if (row < depth && p_draft > 0.0f) {
            const float ratio = q_draft > 0.0f ? fminf(1.0f, p_draft / q_draft) : 1.0f;
            const double u = uniform01(seed, step + static_cast<uint64_t>(row), 1001ull);
            accept = u < static_cast<double>(ratio) ? 1 : 0;
        }
        const float dlp = p_draft > 0.0f ? logf(p_draft) : -CUDART_INF_F;
        s_accepted = accept;
        *row_max_out = row_max;
        *row_sum_out = sum;
        *acc_flag_out = accept;
        *draft_lp_out = dlp;
        if (accept != 0) {
            *row_tok_out = draft;
            *row_lp_out = dlp;
        }
    }
    __syncthreads();
    if (s_accepted != 0) {
        return;
    }

    if (!fallback && isfinite(row_max)) {
        const int kept = static_cast<int>(s_kept_count);
        float local_res = 0.0f;
        uint32_t local_last = 0u;
        for (int j = static_cast<int>(threadIdx.x); j < kept; j += kThreads) {
            const uint32_t idx = s_kept_idx[j];
            const float p_val = s_kept_val[j] * inv_sum;
            float q_val = 0.0f;
            if (row < depth) {
                q_val = row_q ? row_q[idx] : (idx == draft ? 1.0f : 0.0f);
            }
            const float r_val = p_val - q_val;
            if (r_val > 0.0f) {
                s_kept_val[j] = r_val;
                local_res += r_val;
                if (idx > local_last) {
                    local_last = idx;
                }
            } else {
                s_kept_val[j] = 0.0f;
            }
        }
        const float total_res = block_reduce_sum(local_res);
        const uint32_t global_last = block_reduce_max_u32(local_last);
        if (threadIdx.x == 0u) {
            if (total_res > 0.0f) {
                const double u = uniform01(seed, step + static_cast<uint64_t>(row), 2002ull);
                s_target_draw = static_cast<float>(u * static_cast<double>(total_res));
            } else {
                s_target_draw = -1.0f;
            }
        }
        __syncthreads();
        uint32_t selected = static_cast<uint32_t>(vocab);
        if (total_res > 0.0f) {
            selected = block_select_from_smem(
                s_kept_idx, s_kept_val, kept, s_target_draw, static_cast<uint32_t>(vocab),
                s_scan, &s_block_total, &s_selected);
        }
        if (threadIdx.x == 0u) {
            if (selected == static_cast<uint32_t>(vocab)) {
                selected = global_last < static_cast<uint32_t>(vocab) ? global_last : 0u;
            }
            float sp = eval_single_prob(
                logits, mask, mask_words, vocab, selected, inv_t, row_max, threshold, inv_sum);
            if (!(sp > 0.0f) && row < depth) {
                sp = eval_single_prob(
                    logits, mask, mask_words, vocab, draft, inv_t, row_max, threshold, inv_sum);
            }
            *row_tok_out = selected;
            *row_lp_out = sp > 0.0f ? logf(sp) : -CUDART_INF_F;
        }
        return;
    }

    const bool has_mask = mask != nullptr;
    const bool aligned = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u &&
        (!row_q || (reinterpret_cast<uintptr_t>(row_q) & 15u) == 0u);
    float local_res = 0.0f;
    uint32_t local_last = 0u;
    if (isfinite(row_max)) {
        if (aligned) {
            const int vec_count = vocab >> 2;
            const float4 *lv = reinterpret_cast<const float4 *>(logits);
            for (int vi = static_cast<int>(threadIdx.x); vi < vec_count; vi += kThreads) {
                const float4 v = ldg_ef_f4(lv + vi);
                const int base = vi << 2;
                const unsigned int nib = has_mask
                    ? mask_nibble_aligned4(base, mask, mask_words) : 0xfu;
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                const float s0 = v.x * inv_t;
                const float s1 = v.y * inv_t;
                const float s2 = v.z * inv_t;
                const float s3 = v.w * inv_t;
                if ((nib & 1u) && isfinite(s0) && s0 >= threshold) p0 = expf(s0 - row_max) * inv_sum;
                if ((nib & 2u) && isfinite(s1) && s1 >= threshold) p1 = expf(s1 - row_max) * inv_sum;
                if ((nib & 4u) && isfinite(s2) && s2 >= threshold) p2 = expf(s2 - row_max) * inv_sum;
                if ((nib & 8u) && isfinite(s3) && s3 >= threshold) p3 = expf(s3 - row_max) * inv_sum;
                if (p0 > 0.0f || p1 > 0.0f || p2 > 0.0f || p3 > 0.0f) {
                    if (p0 > 0.0f) {
                        const float q0 = row < depth
                            ? (row_q ? row_q[base] : (static_cast<uint32_t>(base) == draft ? 1.0f : 0.0f)) : 0.0f;
                        const float r0 = p0 - q0;
                        if (r0 > 0.0f) { local_res += r0; local_last = static_cast<uint32_t>(base); }
                    }
                    if (p1 > 0.0f) {
                        const float q1 = row < depth
                            ? (row_q ? row_q[base + 1] : (static_cast<uint32_t>(base + 1) == draft ? 1.0f : 0.0f)) : 0.0f;
                        const float r1 = p1 - q1;
                        if (r1 > 0.0f) { local_res += r1; local_last = static_cast<uint32_t>(base + 1); }
                    }
                    if (p2 > 0.0f) {
                        const float q2 = row < depth
                            ? (row_q ? row_q[base + 2] : (static_cast<uint32_t>(base + 2) == draft ? 1.0f : 0.0f)) : 0.0f;
                        const float r2 = p2 - q2;
                        if (r2 > 0.0f) { local_res += r2; local_last = static_cast<uint32_t>(base + 2); }
                    }
                    if (p3 > 0.0f) {
                        const float q3 = row < depth
                            ? (row_q ? row_q[base + 3] : (static_cast<uint32_t>(base + 3) == draft ? 1.0f : 0.0f)) : 0.0f;
                        const float r3 = p3 - q3;
                        if (r3 > 0.0f) { local_res += r3; local_last = static_cast<uint32_t>(base + 3); }
                    }
                }
            }
            const int tail = (vec_count << 2) + static_cast<int>(threadIdx.x);
            if (tail < vocab) {
                const float pt = eval_single_prob(
                    logits, mask, mask_words, vocab, static_cast<uint32_t>(tail),
                    inv_t, row_max, threshold, inv_sum);
                if (pt > 0.0f) {
                    const float qt = row < depth
                        ? (row_q ? row_q[tail] : (static_cast<uint32_t>(tail) == draft ? 1.0f : 0.0f)) : 0.0f;
                    const float rt = pt - qt;
                    if (rt > 0.0f) { local_res += rt; local_last = static_cast<uint32_t>(tail); }
                }
            }
        } else {
            for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) {
                const float pv = eval_single_prob(
                    logits, mask, mask_words, vocab, static_cast<uint32_t>(i),
                    inv_t, row_max, threshold, inv_sum);
                if (pv > 0.0f) {
                    const float qv = row < depth
                        ? (row_q ? row_q[i] : (static_cast<uint32_t>(i) == draft ? 1.0f : 0.0f)) : 0.0f;
                    const float rv = pv - qv;
                    if (rv > 0.0f) { local_res += rv; local_last = static_cast<uint32_t>(i); }
                }
            }
        }
    }
    const float total_res = block_reduce_sum(local_res);
    const uint32_t global_last = block_reduce_max_u32(local_last);
    if (threadIdx.x == 0u) {
        if (total_res > 0.0f) {
            const double u = uniform01(seed, step + static_cast<uint64_t>(row), 2002ull);
            s_target_draw = static_cast<float>(u * static_cast<double>(total_res));
        } else {
            s_target_draw = -1.0f;
        }
    }
    __syncthreads();

    if (total_res > 0.0f && isfinite(row_max)) {
        float running = 0.0f;
        const int vec_count = aligned ? (vocab >> 2) : 0;
        const float4 *lv = reinterpret_cast<const float4 *>(logits);
        for (int base_v = 0; base_v < vec_count; base_v += kThreads) {
            const int vi = base_v + static_cast<int>(threadIdx.x);
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            const int bidx = vi << 2;
            if (vi < vec_count) {
                const float4 v = ldg_ef_f4(lv + vi);
                const unsigned int nib = has_mask
                    ? mask_nibble_aligned4(bidx, mask, mask_words) : 0xfu;
                const float s0 = v.x * inv_t;
                const float s1 = v.y * inv_t;
                const float s2 = v.z * inv_t;
                const float s3 = v.w * inv_t;
                if ((nib & 1u) && isfinite(s0) && s0 >= threshold) {
                    const float p0 = expf(s0 - row_max) * inv_sum;
                    const float q0 = row < depth
                        ? (row_q ? row_q[bidx] : (static_cast<uint32_t>(bidx) == draft ? 1.0f : 0.0f)) : 0.0f;
                    const float d0 = p0 - q0;
                    if (d0 > 0.0f) r0 = d0;
                }
                if ((nib & 2u) && isfinite(s1) && s1 >= threshold) {
                    const float p1 = expf(s1 - row_max) * inv_sum;
                    const float q1 = row < depth
                        ? (row_q ? row_q[bidx + 1] : (static_cast<uint32_t>(bidx + 1) == draft ? 1.0f : 0.0f)) : 0.0f;
                    const float d1 = p1 - q1;
                    if (d1 > 0.0f) r1 = d1;
                }
                if ((nib & 4u) && isfinite(s2) && s2 >= threshold) {
                    const float p2 = expf(s2 - row_max) * inv_sum;
                    const float q2 = row < depth
                        ? (row_q ? row_q[bidx + 2] : (static_cast<uint32_t>(bidx + 2) == draft ? 1.0f : 0.0f)) : 0.0f;
                    const float d2 = p2 - q2;
                    if (d2 > 0.0f) r2 = d2;
                }
                if ((nib & 8u) && isfinite(s3) && s3 >= threshold) {
                    const float p3 = expf(s3 - row_max) * inv_sum;
                    const float q3 = row < depth
                        ? (row_q ? row_q[bidx + 3] : (static_cast<uint32_t>(bidx + 3) == draft ? 1.0f : 0.0f)) : 0.0f;
                    const float d3 = p3 - q3;
                    if (d3 > 0.0f) r3 = d3;
                }
            }
            const float rsum = (r0 + r1) + (r2 + r3);
            const float pref = block_inclusive_scan_256(rsum, s_scan);
            if (threadIdx.x == kThreads - 1u) {
                s_block_total = pref;
            }
            if (rsum > 0.0f && s_selected == static_cast<uint32_t>(vocab)) {
                const float next = running + pref;
                const float cur = next - rsum;
                const float draw = s_target_draw;
                if (draw >= cur && draw < next) {
                    const float c1 = cur + r0;
                    const float c2 = c1 + r1;
                    const float c3 = c2 + r2;
                    if (r0 > 0.0f && draw < c1) {
                        s_selected = static_cast<uint32_t>(bidx);
                    } else if (r1 > 0.0f && draw < c2) {
                        s_selected = static_cast<uint32_t>(bidx + 1);
                    } else if (r2 > 0.0f && draw < c3) {
                        s_selected = static_cast<uint32_t>(bidx + 2);
                    } else if (r3 > 0.0f) {
                        s_selected = static_cast<uint32_t>(bidx + 3);
                    } else if (r2 > 0.0f) {
                        s_selected = static_cast<uint32_t>(bidx + 2);
                    } else if (r1 > 0.0f) {
                        s_selected = static_cast<uint32_t>(bidx + 1);
                    } else {
                        s_selected = static_cast<uint32_t>(bidx);
                    }
                }
            }
            __syncthreads();
            if (s_selected != static_cast<uint32_t>(vocab)) {
                break;
            }
            running += s_block_total;
            __syncthreads();
        }
        if (s_selected == static_cast<uint32_t>(vocab)) {
            const int start = aligned ? (vec_count << 2) : 0;
            for (int base = start; base < vocab; base += kThreads) {
                const int i = base + static_cast<int>(threadIdx.x);
                float rv = 0.0f;
                if (i < vocab) {
                    const float pv = eval_single_prob(
                        logits, mask, mask_words, vocab, static_cast<uint32_t>(i),
                        inv_t, row_max, threshold, inv_sum);
                    if (pv > 0.0f) {
                        const float qv = row < depth
                            ? (row_q ? row_q[i] : (static_cast<uint32_t>(i) == draft ? 1.0f : 0.0f)) : 0.0f;
                        const float dv = pv - qv;
                        if (dv > 0.0f) rv = dv;
                    }
                }
                const float pref = block_inclusive_scan_256(rv, s_scan);
                if (threadIdx.x == kThreads - 1u) {
                    s_block_total = pref;
                }
                if (rv > 0.0f && s_selected == static_cast<uint32_t>(vocab)) {
                    const float prev = running + pref - rv;
                    const float cur = running + pref;
                    if (s_target_draw >= prev && s_target_draw < cur) {
                        s_selected = static_cast<uint32_t>(i);
                    }
                }
                __syncthreads();
                if (s_selected != static_cast<uint32_t>(vocab)) {
                    break;
                }
                running += s_block_total;
                __syncthreads();
            }
        }
    }

    if (threadIdx.x == 0u) {
        uint32_t selected = s_selected;
        if (selected == static_cast<uint32_t>(vocab)) {
            selected = global_last < static_cast<uint32_t>(vocab) ? global_last : 0u;
        }
        float sp = eval_single_prob(
            logits, mask, mask_words, vocab, selected, inv_t, row_max, threshold, inv_sum);
        if (!(sp > 0.0f) && row < depth) {
            sp = eval_single_prob(
                logits, mask, mask_words, vocab, draft, inv_t, row_max, threshold, inv_sum);
        }
        *row_tok_out = selected;
        *row_lp_out = sp > 0.0f ? logf(sp) : -CUDART_INF_F;
    }
}

__device__ __forceinline__ void device_verify_commit_if_last(
    const uint32_t *drafts, const int *acc_flag, const uint32_t *row_tok,
    const float *row_lp, const float *draft_lp, int depth,
    uint32_t *row_done, int *accepted, uint32_t *output, float *out_logprobs) {
    fence_acq_rel_gpu();
    if (atomic_add_acq_rel_gpu(row_done) != static_cast<uint32_t>(depth)) {
        return;
    }
    st_relaxed_gpu_u32(row_done, 0u);
    int count = 0;
    for (int r = 0; r <= depth; ++r) {
        if (r < depth && ld_cg_i32(acc_flag + r) != 0) {
            output[r] = drafts[r];
            if (out_logprobs) {
                out_logprobs[r] = ld_cg_f32(draft_lp + r);
            }
            ++count;
            continue;
        }
        output[count] = ld_cg_u32(row_tok + r);
        if (out_logprobs) {
            out_logprobs[count] = ld_cg_f32(row_lp + r);
        }
        *accepted = count;
        return;
    }
    *accepted = count;
}

template <int CandCap>
__device__ __forceinline__ void device_draft_finalize(
    const float *logits, float *out_probs, const uint64_t *mask, size_t mask_words,
    int vocab, float inv_t, float min_log, uint64_t seed, uint64_t step,
    const float *part_max, const float *part_sum, const float *part_rej_max,
    const int *part_cand_count, const uint32_t *part_cand_idx, const float *part_cand_val,
    float *row_max_out, float *row_sum_out, uint32_t *out_token) {
    __shared__ uint32_t s_kept_idx[kFinalizeCap];
    __shared__ float s_kept_val[kFinalizeCap];
    __shared__ float s_scan[8];
    __shared__ float s_block_total;
    __shared__ float s_row_max;
    __shared__ float s_target_draw;
    __shared__ uint32_t s_kept_count;
    __shared__ uint32_t s_selected;
    __shared__ int s_fallback;

    const bool alias = out_probs != nullptr && out_probs == logits;
    if (threadIdx.x == 0u) {
        s_kept_count = 0u;
        s_fallback = alias ? 1 : 0;
        s_selected = static_cast<uint32_t>(vocab);
    }
    __syncthreads();

    if (threadIdx.x < 32u) {
        const uint32_t lane = threadIdx.x;
        const float pm = part_max[lane];
        const float rm = warp_reduce_max(pm);
        const float thresh = isfinite(rm) ? (rm + min_log) : CUDART_INF_F;
        const int cnt = part_cand_count[lane];
        const bool bad = isfinite(rm) && (part_rej_max[lane] >= thresh || (pm >= thresh && cnt < 0));
        const bool any_bad = __any_sync(0xffffffffu, bad);
        if (lane == 0u) {
            s_row_max = rm;
            if (any_bad || !(min_log > -CUDART_INF_F)) {
                s_fallback = 1;
            }
        }
    }
    __syncthreads();

    const float row_max = s_row_max;
    const float threshold = isfinite(row_max) ? (row_max + min_log) : CUDART_INF_F;
    float sum = 0.0f;

    bool fallback = s_fallback != 0;
    if (!fallback && isfinite(row_max)) {
        sum = ordered_candidates<CandCap>(
            part_max, part_cand_count, part_cand_idx, part_cand_val, row_max, threshold,
            s_kept_idx, s_kept_val, &s_kept_count);
        fallback = s_kept_count > kFinalizeCap;
    }

    if (!fallback) {
        const int kept = static_cast<int>(s_kept_count);
        const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
        if (threadIdx.x == 0u) {
            *row_max_out = row_max;
            *row_sum_out = sum;
        }
        if (!isfinite(row_max) || kept <= 0 || !(sum > 0.0f)) {
            if (threadIdx.x == 0u) {
                *out_token = 0u;
            }
            return;
        }
        if (kept == 1) {
            const uint32_t only_idx = s_kept_idx[0];
            if (threadIdx.x == 0u) {
                if (out_probs) {
                    out_probs[only_idx] = 1.0f;
                }
                *out_token = only_idx;
            }
            return;
        }
        float local_p = 0.0f;
        uint32_t local_last = 0u;
        for (int j = static_cast<int>(threadIdx.x); j < kept; j += kThreads) {
            const uint32_t idx = s_kept_idx[j];
            const float pv = s_kept_val[j] * inv_sum;
            s_kept_val[j] = pv;
            if (out_probs) {
                out_probs[idx] = pv;
            }
            if (pv > 0.0f) {
                local_p += pv;
                if (idx > local_last) {
                    local_last = idx;
                }
            }
        }
        const float total_p = block_reduce_sum(local_p);
        const uint32_t global_last = block_reduce_max_u32(local_last);
        if (threadIdx.x == 0u) {
            if (total_p > 0.0f) {
                const double u = uniform01(seed, step, 3003ull);
                s_target_draw = static_cast<float>(u * static_cast<double>(total_p));
            } else {
                s_target_draw = -1.0f;
            }
        }
        __syncthreads();
        uint32_t selected = static_cast<uint32_t>(vocab);
        if (total_p > 0.0f) {
            selected = block_select_from_smem(
                s_kept_idx, s_kept_val, kept, s_target_draw, static_cast<uint32_t>(vocab),
                s_scan, &s_block_total, &s_selected);
        }
        if (threadIdx.x == 0u) {
            if (selected == static_cast<uint32_t>(vocab)) {
                selected = global_last < static_cast<uint32_t>(vocab) ? global_last : 0u;
            }
            *out_token = selected;
        }
        return;
    }

    sum = !(min_log > -CUDART_INF_F)
        ? merge_online_row_sum(part_max, part_sum, row_max)
        : compute_row_sum_f4(logits, mask, mask_words, vocab, inv_t, row_max, threshold);
    const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
    if (threadIdx.x == 0u) {
        *row_max_out = row_max;
        *row_sum_out = sum;
    }

    const bool has_mask = mask != nullptr;
    const bool logits_aligned = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    const bool probs_aligned = out_probs && ((reinterpret_cast<uintptr_t>(out_probs) & 15u) == 0u);
    float local_p = 0.0f;
    uint32_t local_last = 0u;
    if (isfinite(row_max)) {
        if (logits_aligned) {
            const int vec_count = vocab >> 2;
            const float4 *lv = reinterpret_cast<const float4 *>(logits);
            float4 *pv = probs_aligned ? reinterpret_cast<float4 *>(out_probs) : nullptr;
            for (int vi = static_cast<int>(threadIdx.x); vi < vec_count; vi += kThreads) {
                const float4 v = ldg_ef_f4(lv + vi);
                const int base = vi << 2;
                const unsigned int nib = has_mask
                    ? mask_nibble_aligned4(base, mask, mask_words) : 0xfu;
                const float s0 = v.x * inv_t;
                const float s1 = v.y * inv_t;
                const float s2 = v.z * inv_t;
                const float s3 = v.w * inv_t;
                const float p0 = ((nib & 1u) && isfinite(s0) && s0 >= threshold)
                    ? expf(s0 - row_max) * inv_sum : 0.0f;
                const float p1 = ((nib & 2u) && isfinite(s1) && s1 >= threshold)
                    ? expf(s1 - row_max) * inv_sum : 0.0f;
                const float p2 = ((nib & 4u) && isfinite(s2) && s2 >= threshold)
                    ? expf(s2 - row_max) * inv_sum : 0.0f;
                const float p3 = ((nib & 8u) && isfinite(s3) && s3 >= threshold)
                    ? expf(s3 - row_max) * inv_sum : 0.0f;
                if (out_probs && (alias || p0 > 0.0f || p1 > 0.0f || p2 > 0.0f || p3 > 0.0f)) {
                    if (probs_aligned) {
                        st_cs_f4(pv + vi, make_float4(p0, p1, p2, p3));
                    } else {
                        out_probs[base] = p0;
                        out_probs[base + 1] = p1;
                        out_probs[base + 2] = p2;
                        out_probs[base + 3] = p3;
                    }
                }
                if (p0 > 0.0f) { local_p += p0; local_last = static_cast<uint32_t>(base); }
                if (p1 > 0.0f) { local_p += p1; local_last = static_cast<uint32_t>(base + 1); }
                if (p2 > 0.0f) { local_p += p2; local_last = static_cast<uint32_t>(base + 2); }
                if (p3 > 0.0f) { local_p += p3; local_last = static_cast<uint32_t>(base + 3); }
            }
            const int tail = (vec_count << 2) + static_cast<int>(threadIdx.x);
            if (tail < vocab) {
                const float pt = eval_single_prob(
                    logits, mask, mask_words, vocab, static_cast<uint32_t>(tail),
                    inv_t, row_max, threshold, inv_sum);
                if (out_probs && (alias || pt > 0.0f)) {
                    out_probs[tail] = pt;
                }
                if (pt > 0.0f) { local_p += pt; local_last = static_cast<uint32_t>(tail); }
            }
        } else {
            for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) {
                const float pv = eval_single_prob(
                    logits, mask, mask_words, vocab, static_cast<uint32_t>(i),
                    inv_t, row_max, threshold, inv_sum);
                if (out_probs && (alias || pv > 0.0f)) {
                    out_probs[i] = pv;
                }
                if (pv > 0.0f) { local_p += pv; local_last = static_cast<uint32_t>(i); }
            }
        }
    } else if (alias) {
        for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) {
            out_probs[i] = 0.0f;
        }
    }
    const float total_p = block_reduce_sum(local_p);
    const uint32_t global_last = block_reduce_max_u32(local_last);
    if (threadIdx.x == 0u) {
        if (total_p > 0.0f) {
            const double u = uniform01(seed, step, 3003ull);
            s_target_draw = static_cast<float>(u * static_cast<double>(total_p));
        } else {
            s_target_draw = -1.0f;
        }
    }
    __syncthreads();

    if (total_p > 0.0f && isfinite(row_max)) {
        float running = 0.0f;
        const bool use_probs_vec = probs_aligned;
        const bool use_vec = use_probs_vec || (!out_probs && logits_aligned);
        const int vec_count = use_vec ? (vocab >> 2) : 0;
        const float4 *src_v = reinterpret_cast<const float4 *>(out_probs ? out_probs : logits);
        for (int base_v = 0; base_v < vec_count; base_v += kThreads) {
            const int vi = base_v + static_cast<int>(threadIdx.x);
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            const int bidx = vi << 2;
            if (vi < vec_count) {
                const float4 v = ldg_ef_f4(src_v + vi);
                if (out_probs) {
                    p0 = v.x;
                    p1 = v.y;
                    p2 = v.z;
                    p3 = v.w;
                } else {
                    const unsigned int nib = has_mask
                        ? mask_nibble_aligned4(bidx, mask, mask_words) : 0xfu;
                    const float s0 = v.x * inv_t;
                    const float s1 = v.y * inv_t;
                    const float s2 = v.z * inv_t;
                    const float s3 = v.w * inv_t;
                    if ((nib & 1u) && isfinite(s0) && s0 >= threshold) p0 = expf(s0 - row_max) * inv_sum;
                    if ((nib & 2u) && isfinite(s1) && s1 >= threshold) p1 = expf(s1 - row_max) * inv_sum;
                    if ((nib & 4u) && isfinite(s2) && s2 >= threshold) p2 = expf(s2 - row_max) * inv_sum;
                    if ((nib & 8u) && isfinite(s3) && s3 >= threshold) p3 = expf(s3 - row_max) * inv_sum;
                }
            }
            const float psum = (p0 + p1) + (p2 + p3);
            const float pref = block_inclusive_scan_256(psum, s_scan);
            if (threadIdx.x == kThreads - 1u) {
                s_block_total = pref;
            }
            if (psum > 0.0f && s_selected == static_cast<uint32_t>(vocab)) {
                const float next = running + pref;
                const float cur = next - psum;
                const float draw = s_target_draw;
                if (draw >= cur && draw < next) {
                    const float c1 = cur + p0;
                    const float c2 = c1 + p1;
                    const float c3 = c2 + p2;
                    if (p0 > 0.0f && draw < c1) {
                        s_selected = static_cast<uint32_t>(bidx);
                    } else if (p1 > 0.0f && draw < c2) {
                        s_selected = static_cast<uint32_t>(bidx + 1);
                    } else if (p2 > 0.0f && draw < c3) {
                        s_selected = static_cast<uint32_t>(bidx + 2);
                    } else if (p3 > 0.0f) {
                        s_selected = static_cast<uint32_t>(bidx + 3);
                    } else if (p2 > 0.0f) {
                        s_selected = static_cast<uint32_t>(bidx + 2);
                    } else if (p1 > 0.0f) {
                        s_selected = static_cast<uint32_t>(bidx + 1);
                    } else {
                        s_selected = static_cast<uint32_t>(bidx);
                    }
                }
            }
            __syncthreads();
            if (s_selected != static_cast<uint32_t>(vocab)) {
                break;
            }
            running += s_block_total;
            __syncthreads();
        }
        if (s_selected == static_cast<uint32_t>(vocab)) {
            const int start = use_vec ? (vec_count << 2) : 0;
            for (int base = start; base < vocab; base += kThreads) {
                const int i = base + static_cast<int>(threadIdx.x);
                float pv = 0.0f;
                if (i < vocab) {
                    pv = out_probs ? out_probs[i] : eval_single_prob(
                        logits, mask, mask_words, vocab, static_cast<uint32_t>(i),
                        inv_t, row_max, threshold, inv_sum);
                }
                const float pref = block_inclusive_scan_256(pv, s_scan);
                if (threadIdx.x == kThreads - 1u) {
                    s_block_total = pref;
                }
                if (pv > 0.0f && s_selected == static_cast<uint32_t>(vocab)) {
                    const float prev = running + pref - pv;
                    const float cur = running + pref;
                    if (s_target_draw >= prev && s_target_draw < cur) {
                        s_selected = static_cast<uint32_t>(i);
                    }
                }
                __syncthreads();
                if (s_selected != static_cast<uint32_t>(vocab)) {
                    break;
                }
                running += s_block_total;
                __syncthreads();
            }
        }
    }

    if (threadIdx.x == 0u) {
        if (s_selected == static_cast<uint32_t>(vocab)) {
            s_selected = global_last < static_cast<uint32_t>(vocab) ? global_last : 0u;
        }
        *out_token = s_selected;
    }
}

__device__ __forceinline__ void device_greedy_verify_part(
    const uint32_t *drafts, const float *logits, const uint64_t *mask, size_t mask_words,
    int row, int depth, int vocab, int part,
    float *part_max_row, uint32_t *part_idx_row, float *part_sum_row,
    uint32_t *part_done, uint32_t *row_done,
    int *acc_flag_row, uint32_t *row_tok_row, float *row_lp_row, float *draft_lp_row,
    int *accepted, uint32_t *output, float *out_logprobs,
    int *acc_flag_base, uint32_t *row_tok_base, float *row_lp_base, float *draft_lp_base) {
    float best = -CUDART_INF_F;
    uint32_t best_idx = 0u;
    float sum = 0.0f;
    const bool has_mask = mask != nullptr;
    const bool aligned = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    if (aligned) {
        const int vec_count = vocab >> 2;
        const int vec_chunk = (vec_count + kMtpParts - 1) / kMtpParts;
        const int vbegin = part * vec_chunk;
        const int vend = vbegin + vec_chunk < vec_count ? vbegin + vec_chunk : vec_count;
        const float4 *lv = reinterpret_cast<const float4 *>(logits);
        for (int vi = vbegin + static_cast<int>(threadIdx.x); vi < vend; vi += kThreads) {
            const float4 v = ldg_ef_f4(lv + vi);
            const int base = vi << 2;
            const unsigned int nib = has_mask
                ? mask_nibble_aligned4(base, mask, mask_words) : 0xfu;
            if (nib & 1u) online_argmax_sum_update(v.x, static_cast<uint32_t>(base), best, best_idx, sum);
            if (nib & 2u) online_argmax_sum_update(v.y, static_cast<uint32_t>(base + 1), best, best_idx, sum);
            if (nib & 4u) online_argmax_sum_update(v.z, static_cast<uint32_t>(base + 2), best, best_idx, sum);
            if (nib & 8u) online_argmax_sum_update(v.w, static_cast<uint32_t>(base + 3), best, best_idx, sum);
        }
        if (part == kMtpParts - 1) {
            const int tail = (vec_count << 2) + static_cast<int>(threadIdx.x);
            if (tail < vocab && (!has_mask || token_allowed(tail, mask, mask_words))) {
                online_argmax_sum_update(logits[tail], static_cast<uint32_t>(tail), best, best_idx, sum);
            }
        }
    } else {
        const int chunk = (vocab + kMtpParts - 1) / kMtpParts;
        const int begin = part * chunk;
        const int end = begin + chunk < vocab ? begin + chunk : vocab;
        for (int i = begin + static_cast<int>(threadIdx.x); i < end; i += kThreads) {
            if (!has_mask || token_allowed(i, mask, mask_words)) {
                online_argmax_sum_update(logits[i], static_cast<uint32_t>(i), best, best_idx, sum);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, best, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
        const float os = __shfl_xor_sync(0xffffffffu, sum, off);
        online_argmax_sum_merge(om, oi, os, best, best_idx, sum);
    }
    __shared__ float s_m[kThreads / 32];
    __shared__ uint32_t s_i[kThreads / 32];
    __shared__ float s_s[kThreads / 32];
    __shared__ int s_is_last;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (lane == 0u) {
        s_m[warp] = best;
        s_i[warp] = best_idx;
        s_s[warp] = sum;
    }
    __syncthreads();
    if (warp == 0u) {
        float bm = lane < (kThreads / 32) ? s_m[lane] : -CUDART_INF_F;
        uint32_t bi = lane < (kThreads / 32) ? s_i[lane] : 0u;
        float bs = lane < (kThreads / 32) ? s_s[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const float os = __shfl_xor_sync(0xffffffffu, bs, off);
            online_argmax_sum_merge(om, oi, os, bm, bi, bs);
        }
        if (lane == 0u) {
            part_max_row[part] = bm;
            part_idx_row[part] = bi;
            part_sum_row[part] = bs;
            fence_acq_rel_gpu();
            const bool is_last = atomic_add_acq_rel_gpu(part_done) == static_cast<uint32_t>(kMtpParts - 1);
            s_is_last = is_last ? 1 : 0;
            if (is_last) {
                st_relaxed_gpu_u32(part_done, 0u);
            }
        }
        __syncwarp();
        if (s_is_last != 0) {
            float rm = ld_cg_f32(part_max_row + lane);
            uint32_t ri = ld_cg_u32(part_idx_row + lane);
            float rs = ld_cg_f32(part_sum_row + lane);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, rm, off);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, ri, off);
                const float os = __shfl_xor_sync(0xffffffffu, rs, off);
                online_argmax_sum_merge(om, oi, os, rm, ri, rs);
            }
            if (lane == 0u) {
                const float lp = rs > 0.0f ? -logf(rs) : -CUDART_INF_F;
                *row_tok_row = ri;
                *row_lp_row = lp;
                *acc_flag_row = (row < depth && ri == drafts[row]) ? 1 : 0;
                *draft_lp_row = lp;
                device_verify_commit_if_last(
                    drafts, acc_flag_base, row_tok_base, row_lp_base, draft_lp_base,
                    depth, row_done, accepted, output, out_logprobs);
            }
        }
    }
}

template <bool Batched = false>
__global__ void block_max_scaled(const float *logits, int vocab, float inverse_temperature,
                                 float *maximum, const h200_sampling::Row *options = nullptr,
                                 h200_sampling::Workspace *workspace = nullptr) {
    if constexpr (Batched) {
        const int row = blockIdx.y;
        logits += static_cast<size_t>(row) * vocab;
        inverse_temperature = options[row].inverse_temperature;
        maximum = workspace[row].maximum;
    }
    float best = -CUDART_INF_F;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool aligned = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    const int vector_count = aligned ? (vocab >> 2) : 0;
    const float4 *vectors = reinterpret_cast<const float4 *>(logits);
    for (int i = tid; i < vector_count; i += stride) {
        const float4 v = ldg_ef_f4(vectors + i);
        best = better_value(v.x * inverse_temperature, best);
        best = better_value(v.y * inverse_temperature, best);
        best = better_value(v.z * inverse_temperature, best);
        best = better_value(v.w * inverse_temperature, best);
    }
    for (int i = (vector_count << 2) + tid; i < vocab; i += stride) {
        best = better_value(logits[i] * inverse_temperature, best);
    }
    const float block_best = block_reduce_max(best);
    if (threadIdx.x == 0u) {
        maximum[blockIdx.x] = block_best;
    }
}

enum class WeightOutput { Direct, Sort, Sum, Batched };

template <WeightOutput Output>
__global__ void filtered_weights(const float *logits, int vocab, float inv, float min_log,
                                  const float *maxima, float *part_sums, float *probabilities,
                                  unsigned long long *keys, const h200_sampling::Row *options = nullptr,
                                  h200_sampling::Workspace *workspace = nullptr) {
    if constexpr (Output == WeightOutput::Batched) {
        const int row = blockIdx.y;
        logits += static_cast<size_t>(row) * vocab;
        probabilities += static_cast<size_t>(row) * vocab;
        inv = options[row].inverse_temperature;
        min_log = options[row].min_log;
        maxima = workspace[row].maximum;
        part_sums = workspace[row].sums;
    }
    const float peak = block_reduce_max(threadIdx.x < kArgmaxBlocks ? maxima[threadIdx.x] : -CUDART_INF_F);
    const float threshold = peak + min_log;
    const int stride = gridDim.x * blockDim.x;
    float local = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += stride) {
        const float scaled = logits[i] * inv;
        const float weight = isfinite(scaled) && scaled >= threshold ? expf(scaled - peak) : 0.0f;
        if constexpr (Output == WeightOutput::Sort) {
            keys[i] = (static_cast<unsigned long long>(__float_as_uint(weight)) << 32) |
                (0xffffffffu - static_cast<uint32_t>(i));
        } else {
            local += weight;
            if constexpr (Output == WeightOutput::Direct || Output == WeightOutput::Batched) {
                probabilities[i] = weight;
            }
        }
    }
    if constexpr (Output != WeightOutput::Sort) {
        const float total = block_reduce_sum(local);
        if (threadIdx.x == 0) {
            part_sums[blockIdx.x] = total;
        }
    }
}

template <bool Batched>
__global__ void draw_parts(const float *probabilities, int vocab, double *totals, uint32_t *last,
                            h200_sampling::Workspace *workspace, float *normalized, int parts) {
    float inverse = 1.0f;
    if constexpr (Batched) {
        const int row = blockIdx.y;
        auto &scratch = workspace[row];
        const float mass = block_reduce_sum(threadIdx.x < parts ? scratch.sums[threadIdx.x] : 0.0f);
        inverse = mass > 0.0f ? 1.0f / mass : 0.0f;
        probabilities += static_cast<size_t>(row) * vocab;
        normalized += static_cast<size_t>(row) * vocab;
        totals = scratch.totals;
        last = scratch.last;
    }
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    double local_total = 0.0;
    uint32_t local_last = 0u;
    for (int index = tid; index < vocab; index += stride) {
        const float probability = probabilities[index] * inverse;
        if constexpr (Batched) {
            normalized[index] = probability;
        }
        if (isfinite(probability) && probability > 0.0f) {
            local_total += static_cast<double>(probability);
            local_last = static_cast<uint32_t>(index);
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    __shared__ double partial[kThreads / 32];
    local_total = warp_reduce_sum(local_total);
    if (lane == 0u) {
        partial[warp] = local_total;
    }
    const uint32_t tail = block_reduce_max_u32(local_last);
    if (warp == 0u) {
        const double sum = warp_reduce_sum(lane < kThreads / 32 ? partial[lane] : 0.0);
        if (lane == 0u) {
            totals[blockIdx.x] = sum;
            last[blockIdx.x] = tail;
        }
    }
}

template <bool Batched>
__global__ void draw_select(const float *probabilities, int vocab, const double *part_sums,
                            const uint32_t *part_last, h200_sampling::Row cfg,
                            const h200_sampling::Row *options, const h200_sampling::Workspace *workspace,
                            uint32_t *token, float *logprob) {
    constexpr int num_parts = h200_sampling::kDrawParts;
    if constexpr (Batched) {
        const int row = blockIdx.x;
        probabilities += static_cast<size_t>(row) * vocab;
        cfg = options[row];
        part_sums = workspace[row].totals;
        part_last = workspace[row].last;
        token += row;
        logprob += row;
    }
    __shared__ double s_warp[8];
    __shared__ double s_target;
    __shared__ int s_win_part;
    __shared__ uint32_t s_last;
    __shared__ uint32_t s_selected;
    if (threadIdx.x == 0u) {
        double total = 0.0;
        uint32_t max_last = 0u;
        for (int p = 0; p < num_parts; ++p) {
            total += part_sums[p];
            if (part_last[p] > max_last) {
                max_last = part_last[p];
            }
        }
        s_last = max_last;
        s_selected = static_cast<uint32_t>(vocab);
        s_win_part = -1;
        s_target = -1.0;
        if (isfinite(total) && total > 0.0) {
            const double draw = uniform01(cfg.seed, cfg.step, cfg.domain) * total;
            double run = 0.0;
            for (int p = 0; p < num_parts; ++p) {
                const double next = run + part_sums[p];
                if (draw >= run && draw < next) {
                    s_win_part = p;
                    s_target = draw - run;
                    break;
                }
                run = next;
            }
        }
    }
    __syncthreads();
    const int win = s_win_part;
    if (win >= 0) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5u;
        const int stride = num_parts * static_cast<int>(blockDim.x);
        double running = 0.0;
        for (int base = win * static_cast<int>(blockDim.x); base < vocab; base += stride) {
            const int index = base + static_cast<int>(threadIdx.x);
            double value = 0.0;
            if (index < vocab) {
                const float probability = probabilities[index];
                if (isfinite(probability) && probability > 0.0f) {
                    value = static_cast<double>(probability);
                }
            }
            double scan = value;
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const double other = __shfl_up_sync(0xffffffffu, scan, offset);
                if (lane >= static_cast<uint32_t>(offset)) {
                    scan += other;
                }
            }
            if (lane == 31u) {
                s_warp[warp] = scan;
            }
            __syncthreads();
            if (warp == 0u) {
                double w = lane < 8u ? s_warp[lane] : 0.0;
                #pragma unroll
                for (int offset = 1; offset < 8; offset <<= 1) {
                    const double other = __shfl_up_sync(0xffffffffu, w, offset);
                    if (lane >= static_cast<uint32_t>(offset)) {
                        w += other;
                    }
                }
                if (lane < 8u) {
                    s_warp[lane] = w;
                }
            }
            __syncthreads();
            const double pref = warp > 0u ? scan + s_warp[warp - 1u] : scan;
            if (value > 0.0) {
                const double prev = running + pref - value;
                const double cur = running + pref;
                if (s_target >= prev && s_target < cur) {
                    atomicMin(&s_selected, static_cast<uint32_t>(index));
                }
            }
            __syncthreads();
            if (s_selected != static_cast<uint32_t>(vocab)) {
                break;
            }
            running += s_warp[7];
            __syncthreads();
        }
    }
    if (threadIdx.x == 0u) {
        uint32_t selected = s_selected;
        if (selected == static_cast<uint32_t>(vocab)) {
            selected = s_last < static_cast<uint32_t>(vocab) ? s_last : 0u;
        }
        *token = selected;
        if (logprob) {
            *logprob = selected < static_cast<uint32_t>(vocab) && probabilities[selected] > 0.0f
                ? logf(probabilities[selected]) : -CUDART_INF_F;
        }
    }
}

__global__ void normalize_weights(float *weights, int vocab, const float *part_sums,
                                    int parts, float *sum) {
    const float total = block_reduce_sum(threadIdx.x < parts ? part_sums[threadIdx.x] : 0.0f);
    if (sum) {
        if (threadIdx.x == 0) {
            *sum = total;
        }
        return;
    }
    const float inverse = total > 0.0f ? 1.0f / total : 0.0f;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += stride) {
        weights[i] *= inverse;
    }
}

__device__ __forceinline__ float sorted_weight(unsigned long long key) {
    return __uint_as_float(static_cast<uint32_t>(key >> 32));
}

__global__ void sorted_sums(const unsigned long long *keys, int vocab, double *sums) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    using Reduce = cub::BlockReduce<double, kThreads, cub::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY>;
    __shared__ typename Reduce::TempStorage temp;
    const double mass = Reduce(temp).Sum(i < vocab ? static_cast<double>(sorted_weight(keys[i])) : 0.0);
    if (threadIdx.x == 0) {
        sums[blockIdx.x] = mass;
    }
}

struct SortedCutoff {
    int count;
    float inverse;
};

__global__ void top_p_cutoff(const unsigned long long *keys, int vocab, const double *sums,
                              int blocks, float top_p, SortedCutoff *out) {
    using Scan = cub::BlockScan<double, kThreads, cub::BLOCK_SCAN_RAKING>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ int block;
    __shared__ int selected;
    __shared__ double preceding;
    double local = 0.0;
    for (int j = threadIdx.x; j < blocks; j += kThreads) {
        local += sums[j];
    }
    double total, prefix;
    Scan(temp).InclusiveSum(local, prefix, total);
    if (threadIdx.x == 0) {
        block = blocks;
        selected = vocab;
        *out = SortedCutoff{vocab, total > 0.0 ? static_cast<float>(1.0 / total) : 0.0f};
    }
    __syncthreads();
    const double target = top_p * total;
    if (!(target > 0.0)) {
        return;
    }
    double carried = 0.0;
    for (int base = 0; base < blocks; base += kThreads) {
        const int i = base + threadIdx.x;
        const double mass = i < blocks ? sums[i] : 0.0;
        double tile;
        Scan(temp).InclusiveSum(mass, prefix, tile);
        if (mass > 0.0 && carried + prefix >= target) {
            atomicMin(&block, i);
        }
        __syncthreads();
        if (block < blocks) {
            if (i == block) {
                preceding = carried + (prefix - mass);
            }
            break;
        }
        carried += tile;
        __syncthreads();
    }
    __syncthreads();
    if (block >= blocks) {
        return;
    }
    const int index = block * kThreads + threadIdx.x;
    const double weight = index < vocab ? sorted_weight(keys[index]) : 0.0;
    Scan(temp).InclusiveSum(weight, prefix);
    const double inclusive = preceding + prefix;
    if (weight > 0.0 && inclusive >= target) {
        atomicMin(&selected, index);
    }
    __syncthreads();
    if (selected == index && index < vocab) {
        *out = SortedCutoff{index + 1, static_cast<float>(1.0 / inclusive)};
    }
}

__global__ void normalize_sorted(const unsigned long long *keys, int vocab, const SortedCutoff *cutoff,
                                  float *probabilities) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < vocab) {
        const unsigned long long key = keys[index];
        const uint32_t id = 0xffffffffu - static_cast<uint32_t>(key);
        probabilities[id] = index < cutoff->count ? sorted_weight(key) * cutoff->inverse : 0.0f;
    }
}

__global__ void argmax_partial(const float *logits, int vocab, float *values,
                               uint32_t *indices) {
    float best = -CUDART_INF_F;
    uint32_t best_index = 0xffffffffu;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const bool aligned = (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u;
    const int vector_count = aligned ? (vocab >> 2) : 0;
    const float4 *vectors = reinterpret_cast<const float4 *>(logits);
    for (int vi = tid; vi < vector_count; vi += stride) {
        const float4 v = ldg_ef_f4(vectors + vi);
        const uint32_t base = static_cast<uint32_t>(vi << 2);
        if (!isnan(v.x) && (v.x > best || (v.x == best && base < best_index))) {
            best = v.x;
            best_index = base;
        }
        if (!isnan(v.y) && (v.y > best || (v.y == best && base + 1u < best_index))) {
            best = v.y;
            best_index = base + 1u;
        }
        if (!isnan(v.z) && (v.z > best || (v.z == best && base + 2u < best_index))) {
            best = v.z;
            best_index = base + 2u;
        }
        if (!isnan(v.w) && (v.w > best || (v.w == best && base + 3u < best_index))) {
            best = v.w;
            best_index = base + 3u;
        }
    }
    for (int i = (vector_count << 2) + tid; i < vocab; i += stride) {
        const float value = logits[i];
        if (!isnan(value) && (value > best || (value == best && static_cast<uint32_t>(i) < best_index))) {
            best = value;
            best_index = static_cast<uint32_t>(i);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_index, off);
        if (ov > best || (ov == best && oi < best_index)) {
            best = ov;
            best_index = oi;
        }
    }
    __shared__ float shared_values[kThreads / 32];
    __shared__ uint32_t shared_indices[kThreads / 32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (lane == 0u) {
        shared_values[warp] = best;
        shared_indices[warp] = best_index;
    }
    __syncthreads();
    if (warp == 0u) {
        best = lane < (kThreads / 32) ? shared_values[lane] : -CUDART_INF_F;
        best_index = lane < (kThreads / 32) ? shared_indices[lane] : 0xffffffffu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_index, off);
            if (ov > best || (ov == best && oi < best_index)) {
                best = ov;
                best_index = oi;
            }
        }
        if (lane == 0u) {
            values[blockIdx.x] = best;
            indices[blockIdx.x] = best_index;
        }
    }
}

__global__ void argmax_final(const float *values, const uint32_t *indices, uint32_t *output) {
    float best = values[0];
    uint32_t best_index = indices[0];
    for (int i = 1; i < kArgmaxBlocks; ++i) {
        if (values[i] > best || (values[i] == best && indices[i] < best_index)) {
            best = values[i];
            best_index = indices[i];
        }
    }
    *output = best_index;
}

__global__ void apply_mask_copy_kernel(const float *src, float *dst, const uint64_t *mask,
                                       size_t mask_words, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab) {
        dst[i] = token_allowed(i, mask, mask_words) ? src[i] : -CUDART_INF_F;
    }
}

__global__ void mtp_greedy_part_commit_kernel(
    const uint32_t *drafts, const float *target_logits, const uint64_t *mask,
    size_t mask_words, int depth, int vocab,
    float *part_max, uint32_t *part_idx, float *part_sum,
    uint32_t *part_done, uint32_t *row_done,
    int *acc_flag, uint32_t *row_tok, float *row_lp, float *draft_lp,
    int *accepted, uint32_t *output, float *out_logprobs) {
    const int row = static_cast<int>(blockIdx.y);
    const int part = static_cast<int>(blockIdx.x);
    const float *logits = target_logits + static_cast<size_t>(row) * vocab;
    device_greedy_verify_part(
        drafts, logits, mask, mask_words, row, depth, vocab, part,
        part_max + row * kMtpParts, part_idx + row * kMtpParts, part_sum + row * kMtpParts,
        part_done + row, row_done,
        acc_flag + row, row_tok + row, row_lp + row, draft_lp + row,
        accepted, output, out_logprobs,
        acc_flag, row_tok, row_lp, draft_lp);
}

__global__ void mtp_minp_collect_part_kernel(
    const float *target_logits, const uint64_t *mask, size_t mask_words,
    int vocab, float inverse_temperature, float minimum_log, bool has_min_p,
    float *part_max, float *part_sum, float *part_rej_max, int *part_cand_count,
    uint32_t *part_cand_idx, float *part_cand_val) {
    const int row = static_cast<int>(blockIdx.y);
    const int part = static_cast<int>(blockIdx.x);
    const int flat_part = row * kMtpParts + part;
    collect_part_minp<kMtpCandCap>(
        target_logits + static_cast<size_t>(row) * vocab, nullptr, mask, mask_words,
        vocab, part, inverse_temperature, minimum_log, has_min_p,
        part_max + flat_part, part_sum + flat_part, part_rej_max + flat_part,
        part_cand_count + flat_part,
        part_cand_idx + static_cast<size_t>(flat_part) * kMtpCandCap,
        part_cand_val + static_cast<size_t>(flat_part) * kMtpCandCap);
}

__global__ void mtp_minp_finalize_commit_kernel(
    const uint32_t *drafts, const float *target_logits, const float *draft_probs,
    const uint64_t *mask, size_t mask_words, int depth, int vocab,
    float inverse_temperature, float minimum_log, uint64_t seed, uint64_t step,
    const float *part_max, const float *part_sum, const float *part_rej_max,
    const int *part_cand_count, const uint32_t *part_cand_idx, const float *part_cand_val,
    float *row_max_out, float *row_sum_out, int *acc_flag, float *draft_lp,
    uint32_t *row_tok, float *row_lp, uint32_t *row_done,
    int *accepted, uint32_t *output, float *out_logprobs) {
    const int row = static_cast<int>(blockIdx.x);
    const float *logits = target_logits + static_cast<size_t>(row) * vocab;
    const float *row_q = (draft_probs && row < depth)
        ? draft_probs + static_cast<size_t>(row) * vocab : nullptr;
    const uint32_t draft = row < depth ? drafts[row] : static_cast<uint32_t>(vocab);
    const int part_base = row * kMtpParts;
    device_verify_row_minp<kMtpCandCap>(
        row, depth, draft, logits, row_q, mask, mask_words, vocab,
        inverse_temperature, minimum_log, seed, step,
        part_max + part_base, part_sum + part_base, part_rej_max + part_base,
        part_cand_count + part_base,
        part_cand_idx + static_cast<size_t>(part_base) * kMtpCandCap,
        part_cand_val + static_cast<size_t>(part_base) * kMtpCandCap,
        row_max_out + row, row_sum_out + row, acc_flag + row, draft_lp + row,
        row_tok + row, row_lp + row);
    if (threadIdx.x == 0u) {
        device_verify_commit_if_last(
            drafts, acc_flag, row_tok, row_lp, draft_lp,
            depth, row_done, accepted, output, out_logprobs);
    }
}

__global__ void mtp_row_leviathan_probs_kernel(
    const uint32_t *drafts, const float *target_probs, const float *draft_probs,
    int depth, int vocab, uint64_t seed, uint64_t step,
    uint32_t *row_done, int *acc_flag, uint32_t *row_tok, float *row_lp, float *draft_lp,
    int *accepted, uint32_t *output, float *out_logprobs) {
    const int row = static_cast<int>(blockIdx.x);
    const float *probs = target_probs + static_cast<size_t>(row) * vocab;
    const float *row_q = (draft_probs && row < depth)
        ? draft_probs + static_cast<size_t>(row) * vocab : nullptr;
    const uint32_t draft = row < depth ? drafts[row] : static_cast<uint32_t>(vocab);
    __shared__ float s_scan[8];
    __shared__ float s_block_total;
    __shared__ uint32_t s_selected;
    __shared__ float s_selected_p;
    __shared__ int s_accepted;
    __shared__ float s_target_draw;
    if (threadIdx.x == 0u) {
        const float p_draft = (row < depth && draft < static_cast<uint32_t>(vocab))
            ? probs[draft] : 0.0f;
        float q_draft = (row_q && draft < static_cast<uint32_t>(vocab))
            ? row_q[draft] : (row_q ? 0.0f : 1.0f);
        if (!isfinite(q_draft) || q_draft < 0.0f) {
            q_draft = 0.0f;
        }
        int accept = 0;
        if (row < depth && p_draft > 0.0f) {
            const float ratio = q_draft > 0.0f ? fminf(1.0f, p_draft / q_draft) : 1.0f;
            const double u = uniform01(seed, step + static_cast<uint64_t>(row), 1001ull);
            accept = u < static_cast<double>(ratio) ? 1 : 0;
        }
        const float dlp = p_draft > 0.0f ? logf(p_draft) : -CUDART_INF_F;
        s_accepted = accept;
        acc_flag[row] = accept;
        draft_lp[row] = dlp;
        s_selected = static_cast<uint32_t>(vocab);
        s_selected_p = 0.0f;
        if (accept != 0) {
            row_tok[row] = draft;
            row_lp[row] = dlp;
        }
    }
    __syncthreads();
    if (s_accepted != 0) {
        if (threadIdx.x == 0u) {
            device_verify_commit_if_last(
                drafts, acc_flag, row_tok, row_lp, draft_lp,
                depth, row_done, accepted, output, out_logprobs);
        }
        return;
    }
    const bool aligned = (reinterpret_cast<uintptr_t>(probs) & 15u) == 0u &&
        (!row_q || (reinterpret_cast<uintptr_t>(row_q) & 15u) == 0u);
    float local_res = 0.0f;
    uint32_t local_last = 0u;
    if (aligned) {
        const int vec_count = vocab >> 2;
        const float4 *pv = reinterpret_cast<const float4 *>(probs);
        for (int vi = static_cast<int>(threadIdx.x); vi < vec_count; vi += kThreads) {
            const float4 p = ldg_ef_f4(pv + vi);
            const int base = vi << 2;
            if (p.x > 0.0f || p.y > 0.0f || p.z > 0.0f || p.w > 0.0f) {
                if (p.x > 0.0f) {
                    const float q0 = row < depth
                        ? (row_q ? row_q[base] : (static_cast<uint32_t>(base) == draft ? 1.0f : 0.0f)) : 0.0f;
                    const float r0 = p.x - q0;
                    if (r0 > 0.0f) { local_res += r0; local_last = static_cast<uint32_t>(base); }
                }
                if (p.y > 0.0f) {
                    const float q1 = row < depth
                        ? (row_q ? row_q[base + 1] : (static_cast<uint32_t>(base + 1) == draft ? 1.0f : 0.0f)) : 0.0f;
                    const float r1 = p.y - q1;
                    if (r1 > 0.0f) { local_res += r1; local_last = static_cast<uint32_t>(base + 1); }
                }
                if (p.z > 0.0f) {
                    const float q2 = row < depth
                        ? (row_q ? row_q[base + 2] : (static_cast<uint32_t>(base + 2) == draft ? 1.0f : 0.0f)) : 0.0f;
                    const float r2 = p.z - q2;
                    if (r2 > 0.0f) { local_res += r2; local_last = static_cast<uint32_t>(base + 2); }
                }
                if (p.w > 0.0f) {
                    const float q3 = row < depth
                        ? (row_q ? row_q[base + 3] : (static_cast<uint32_t>(base + 3) == draft ? 1.0f : 0.0f)) : 0.0f;
                    const float r3 = p.w - q3;
                    if (r3 > 0.0f) { local_res += r3; local_last = static_cast<uint32_t>(base + 3); }
                }
            }
        }
        const int tail = (vec_count << 2) + static_cast<int>(threadIdx.x);
        if (tail < vocab) {
            const float pt = probs[tail];
            if (pt > 0.0f) {
                const float qt = row < depth
                    ? (row_q ? row_q[tail] : (static_cast<uint32_t>(tail) == draft ? 1.0f : 0.0f)) : 0.0f;
                const float rt = pt - qt;
                if (rt > 0.0f) { local_res += rt; local_last = static_cast<uint32_t>(tail); }
            }
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) {
            const float pv = probs[i];
            if (pv > 0.0f) {
                const float qv = row < depth
                    ? (row_q ? row_q[i] : (static_cast<uint32_t>(i) == draft ? 1.0f : 0.0f)) : 0.0f;
                const float rv = pv - qv;
                if (rv > 0.0f) { local_res += rv; local_last = static_cast<uint32_t>(i); }
            }
        }
    }
    const float total_res = block_reduce_sum(local_res);
    const uint32_t global_last = block_reduce_max_u32(local_last);
    if (threadIdx.x == 0u) {
        if (total_res > 0.0f) {
            const double u = uniform01(seed, step + static_cast<uint64_t>(row), 2002ull);
            s_target_draw = static_cast<float>(u * static_cast<double>(total_res));
        } else {
            s_target_draw = -1.0f;
        }
    }
    __syncthreads();
    if (total_res > 0.0f) {
        float running = 0.0f;
        for (int base = 0; base < vocab; base += kThreads) {
            const int i = base + static_cast<int>(threadIdx.x);
            float p_val = 0.0f;
            float r_val = 0.0f;
            if (i < vocab) {
                p_val = probs[i];
                if (p_val > 0.0f) {
                    const float q_val = row < depth
                        ? (row_q ? row_q[i] : (static_cast<uint32_t>(i) == draft ? 1.0f : 0.0f)) : 0.0f;
                    const float diff = p_val - q_val;
                    if (diff > 0.0f) {
                        r_val = diff;
                    }
                }
            }
            const float pref = block_inclusive_scan_256(r_val, s_scan);
            if (threadIdx.x == kThreads - 1u) {
                s_block_total = pref;
            }
            if (r_val > 0.0f && s_selected == static_cast<uint32_t>(vocab)) {
                const float prev = running + pref - r_val;
                const float cur = running + pref;
                if (s_target_draw >= prev && s_target_draw < cur) {
                    s_selected = static_cast<uint32_t>(i);
                    s_selected_p = p_val;
                }
            }
            __syncthreads();
            if (s_selected != static_cast<uint32_t>(vocab)) {
                break;
            }
            running += s_block_total;
            __syncthreads();
        }
    }
    if (threadIdx.x == 0u) {
        if (s_selected == static_cast<uint32_t>(vocab)) {
            s_selected = global_last < static_cast<uint32_t>(vocab) ? global_last : 0u;
            s_selected_p = probs[s_selected];
        }
        row_tok[row] = s_selected;
        row_lp[row] = s_selected_p > 0.0f ? logf(s_selected_p) : -CUDART_INF_F;
        device_verify_commit_if_last(
            drafts, acc_flag, row_tok, row_lp, draft_lp,
            depth, row_done, accepted, output, out_logprobs);
    }
}

__device__ __forceinline__ const float *verify_row_ptr(const H200MtpVerifyDesc &d,
                                                       int row, int vocab) {
    return row == 0 ? d.row0_logits : (d.row1_logits + static_cast<size_t>(row - 1) * vocab);
}

__global__ void draft_argmax_batch_1cta_kernel(const H200DraftSampleDesc *descs, int vocab) {
    const H200DraftSampleDesc &d = descs[blockIdx.x];
    const bool has_mask = d.grammar_mask != nullptr;
    const bool aligned = (reinterpret_cast<uintptr_t>(d.logits) & 15u) == 0u;
    float best = -CUDART_INF_F;
    uint32_t best_index = 0u;
    if (aligned) {
        const int vec_count = vocab >> 2;
        const float4 *lv = reinterpret_cast<const float4 *>(d.logits);
        for (int vi = static_cast<int>(threadIdx.x); vi < vec_count; vi += kThreads) {
            const float4 v = ldg_ef_f4(lv + vi);
            const int base = vi << 2;
            const unsigned int nib = has_mask
                ? mask_nibble_aligned4(base, d.grammar_mask, d.mask_words) : 0xfu;
            if ((nib & 1u) && !isnan(v.x) && (v.x > best || (v.x == best && static_cast<uint32_t>(base) < best_index))) {
                best = v.x; best_index = static_cast<uint32_t>(base);
            }
            if ((nib & 2u) && !isnan(v.y) && (v.y > best || (v.y == best && static_cast<uint32_t>(base + 1) < best_index))) {
                best = v.y; best_index = static_cast<uint32_t>(base + 1);
            }
            if ((nib & 4u) && !isnan(v.z) && (v.z > best || (v.z == best && static_cast<uint32_t>(base + 2) < best_index))) {
                best = v.z; best_index = static_cast<uint32_t>(base + 2);
            }
            if ((nib & 8u) && !isnan(v.w) && (v.w > best || (v.w == best && static_cast<uint32_t>(base + 3) < best_index))) {
                best = v.w; best_index = static_cast<uint32_t>(base + 3);
            }
        }
        const int tail = (vec_count << 2) + static_cast<int>(threadIdx.x);
        if (tail < vocab && (!has_mask || token_allowed(tail, d.grammar_mask, d.mask_words))) {
            const float value = d.logits[tail];
            if (!isnan(value) && (value > best || (value == best && static_cast<uint32_t>(tail) < best_index))) {
                best = value; best_index = static_cast<uint32_t>(tail);
            }
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) {
            if (!has_mask || token_allowed(i, d.grammar_mask, d.mask_words)) {
                const float value = d.logits[i];
                if (!isnan(value) && (value > best || (value == best && static_cast<uint32_t>(i) < best_index))) {
                    best = value; best_index = static_cast<uint32_t>(i);
                }
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_index, off);
        if (ov > best || (ov == best && oi < best_index)) {
            best = ov; best_index = oi;
        }
    }
    __shared__ float s_val[kThreads / 32];
    __shared__ uint32_t s_idx[kThreads / 32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (lane == 0u) {
        s_val[warp] = best;
        s_idx[warp] = best_index;
    }
    __syncthreads();
    if (warp == 0u) {
        best = lane < (kThreads / 32) ? s_val[lane] : -CUDART_INF_F;
        best_index = lane < (kThreads / 32) ? s_idx[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_index, off);
            if (ov > best || (ov == best && oi < best_index)) {
                best = ov; best_index = oi;
            }
        }
        if (lane == 0u) {
            *d.out_token = best_index;
        }
    }
}

__global__ void draft_argmax_batch_part_kernel(
    const H200DraftSampleDesc *descs, int vocab,
    float *part_max, uint32_t *part_idx, uint32_t *part_done) {
    const int seq = static_cast<int>(blockIdx.y);
    const int part = static_cast<int>(blockIdx.x);
    const H200DraftSampleDesc &d = descs[seq];
    const bool has_mask = d.grammar_mask != nullptr;
    const bool aligned = (reinterpret_cast<uintptr_t>(d.logits) & 15u) == 0u;
    float best = -CUDART_INF_F;
    uint32_t best_index = 0u;
    if (aligned) {
        const int vec_count = vocab >> 2;
        const int vec_chunk = (vec_count + kMtpParts - 1) / kMtpParts;
        const int vbegin = part * vec_chunk;
        const int vend = vbegin + vec_chunk < vec_count ? vbegin + vec_chunk : vec_count;
        const float4 *lv = reinterpret_cast<const float4 *>(d.logits);
        for (int vi = vbegin + static_cast<int>(threadIdx.x); vi < vend; vi += kThreads) {
            const float4 v = ldg_ef_f4(lv + vi);
            const int base = vi << 2;
            const unsigned int nib = has_mask
                ? mask_nibble_aligned4(base, d.grammar_mask, d.mask_words) : 0xfu;
            if ((nib & 1u) && !isnan(v.x) && (v.x > best || (v.x == best && static_cast<uint32_t>(base) < best_index))) {
                best = v.x; best_index = static_cast<uint32_t>(base);
            }
            if ((nib & 2u) && !isnan(v.y) && (v.y > best || (v.y == best && static_cast<uint32_t>(base + 1) < best_index))) {
                best = v.y; best_index = static_cast<uint32_t>(base + 1);
            }
            if ((nib & 4u) && !isnan(v.z) && (v.z > best || (v.z == best && static_cast<uint32_t>(base + 2) < best_index))) {
                best = v.z; best_index = static_cast<uint32_t>(base + 2);
            }
            if ((nib & 8u) && !isnan(v.w) && (v.w > best || (v.w == best && static_cast<uint32_t>(base + 3) < best_index))) {
                best = v.w; best_index = static_cast<uint32_t>(base + 3);
            }
        }
        if (part == kMtpParts - 1) {
            const int tail = (vec_count << 2) + static_cast<int>(threadIdx.x);
            if (tail < vocab && (!has_mask || token_allowed(tail, d.grammar_mask, d.mask_words))) {
                const float value = d.logits[tail];
                if (!isnan(value) && (value > best || (value == best && static_cast<uint32_t>(tail) < best_index))) {
                    best = value; best_index = static_cast<uint32_t>(tail);
                }
            }
        }
    } else {
        const int chunk = (vocab + kMtpParts - 1) / kMtpParts;
        const int begin = part * chunk;
        const int end = begin + chunk < vocab ? begin + chunk : vocab;
        for (int i = begin + static_cast<int>(threadIdx.x); i < end; i += kThreads) {
            if (!has_mask || token_allowed(i, d.grammar_mask, d.mask_words)) {
                const float value = d.logits[i];
                if (!isnan(value) && (value > best || (value == best && static_cast<uint32_t>(i) < best_index))) {
                    best = value; best_index = static_cast<uint32_t>(i);
                }
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_index, off);
        if (ov > best || (ov == best && oi < best_index)) {
            best = ov; best_index = oi;
        }
    }
    __shared__ float s_val[kThreads / 32];
    __shared__ uint32_t s_idx[kThreads / 32];
    __shared__ int s_is_last;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (lane == 0u) {
        s_val[warp] = best;
        s_idx[warp] = best_index;
    }
    __syncthreads();
    if (warp == 0u) {
        best = lane < (kThreads / 32) ? s_val[lane] : -CUDART_INF_F;
        best_index = lane < (kThreads / 32) ? s_idx[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_index, off);
            if (ov > best || (ov == best && oi < best_index)) {
                best = ov; best_index = oi;
            }
        }
        const int base = seq * kMtpParts;
        if (lane == 0u) {
            part_max[base + part] = best;
            part_idx[base + part] = best_index;
            fence_acq_rel_gpu();
            const bool is_last = atomic_add_acq_rel_gpu(part_done + seq) == static_cast<uint32_t>(kMtpParts - 1);
            s_is_last = is_last ? 1 : 0;
            if (is_last) {
                st_relaxed_gpu_u32(part_done + seq, 0u);
            }
        }
        __syncwarp();
        if (s_is_last != 0) {
            float rm = ld_cg_f32(part_max + base + lane);
            uint32_t ri = ld_cg_u32(part_idx + base + lane);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, rm, off);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, ri, off);
                if (om > rm || (om == rm && oi < ri)) {
                    rm = om; ri = oi;
                }
            }
            if (lane == 0u) {
                *d.out_token = ri;
            }
        }
    }
}

__global__ void draft_minp_collect_part_batch_kernel(
    const H200DraftSampleDesc *descs, int vocab,
    float *part_max, float *part_sum, float *part_rej_max, int *part_cand_count,
    uint32_t *part_cand_idx, float *part_cand_val) {
    const int seq = static_cast<int>(blockIdx.y);
    const int part = static_cast<int>(blockIdx.x);
    const H200DraftSampleDesc &d = descs[seq];
    const float inv_t = 1.0f / d.temperature;
    const bool has_min_p = d.min_p > 0.0f;
    const float min_log = has_min_p ? logf(d.min_p) : -CUDART_INF_F;
    const int flat_part = seq * kMtpParts + part;
    collect_part_minp<kBatchCandCap>(
        d.logits, d.out_probs, d.grammar_mask, d.mask_words,
        vocab, part, inv_t, min_log, has_min_p,
        part_max + flat_part, part_sum + flat_part, part_rej_max + flat_part,
        part_cand_count + flat_part,
        part_cand_idx + static_cast<size_t>(flat_part) * kBatchCandCap,
        part_cand_val + static_cast<size_t>(flat_part) * kBatchCandCap);
}

__global__ void draft_minp_finalize_batch_kernel(
    const H200DraftSampleDesc *descs, int vocab,
    const float *part_max, const float *part_sum, const float *part_rej_max,
    const int *part_cand_count, const uint32_t *part_cand_idx, const float *part_cand_val,
    float *row_max_out, float *row_sum_out) {
    const int seq = static_cast<int>(blockIdx.x);
    const H200DraftSampleDesc &d = descs[seq];
    const float inv_t = 1.0f / d.temperature;
    const float min_log = d.min_p > 0.0f ? logf(d.min_p) : -CUDART_INF_F;
    const int part_base = seq * kMtpParts;
    device_draft_finalize<kBatchCandCap>(
        d.logits, d.out_probs, d.grammar_mask, d.mask_words,
        vocab, inv_t, min_log, d.seed, d.step,
        part_max + part_base, part_sum + part_base, part_rej_max + part_base,
        part_cand_count + part_base,
        part_cand_idx + static_cast<size_t>(part_base) * kBatchCandCap,
        part_cand_val + static_cast<size_t>(part_base) * kBatchCandCap,
        row_max_out + seq, row_sum_out + seq, d.out_token);
}

__global__ void mtp_greedy_part_commit_batch_kernel(
    const H200MtpVerifyDesc *descs, int max_depth, int vocab,
    float *part_max, uint32_t *part_idx, float *part_sum,
    uint32_t *part_done, uint32_t *row_done,
    int *acc_flag, uint32_t *row_tok, float *row_lp, float *draft_lp) {
    const int seq = static_cast<int>(blockIdx.y) / (max_depth + 1);
    const int row = static_cast<int>(blockIdx.y) - seq * (max_depth + 1);
    const H200MtpVerifyDesc &d = descs[seq];
    if (row > d.depth) {
        return;
    }
    const int part = static_cast<int>(blockIdx.x);
    const int base = seq * kMaxMtpRows;
    const int flat = base + row;
    const int part_base = flat * kMtpParts;
    device_greedy_verify_part(
        d.drafts, verify_row_ptr(d, row, vocab), d.grammar_mask, d.mask_words,
        row, d.depth, vocab, part,
        part_max + part_base, part_idx + part_base, part_sum + part_base,
        part_done + flat, row_done + seq,
        acc_flag + flat, row_tok + flat, row_lp + flat, draft_lp + flat,
        d.accepted, d.output, d.out_logprobs,
        acc_flag + base, row_tok + base, row_lp + base, draft_lp + base);
}

__global__ void mtp_minp_collect_part_batch_kernel(
    const H200MtpVerifyDesc *descs, int max_depth, int vocab,
    float *part_max, float *part_sum, float *part_rej_max, int *part_cand_count,
    uint32_t *part_cand_idx, float *part_cand_val) {
    const int seq = static_cast<int>(blockIdx.y) / (max_depth + 1);
    const int row = static_cast<int>(blockIdx.y) - seq * (max_depth + 1);
    const H200MtpVerifyDesc &d = descs[seq];
    if (row > d.depth) {
        return;
    }
    const int part = static_cast<int>(blockIdx.x);
    const int flat = seq * kMaxMtpRows + row;
    const int flat_part = flat * kMtpParts + part;
    const float inv_t = 1.0f / d.temperature;
    const bool has_min_p = d.min_p > 0.0f;
    const float min_log = has_min_p ? logf(d.min_p) : -CUDART_INF_F;
    collect_part_minp<kBatchCandCap>(
        verify_row_ptr(d, row, vocab), nullptr, d.grammar_mask, d.mask_words,
        vocab, part, inv_t, min_log, has_min_p,
        part_max + flat_part, part_sum + flat_part, part_rej_max + flat_part,
        part_cand_count + flat_part,
        part_cand_idx + static_cast<size_t>(flat_part) * kBatchCandCap,
        part_cand_val + static_cast<size_t>(flat_part) * kBatchCandCap);
}

__global__ void mtp_minp_finalize_commit_batch_kernel(
    const H200MtpVerifyDesc *descs, int max_depth, int vocab,
    const float *part_max, const float *part_sum, const float *part_rej_max,
    const int *part_cand_count, const uint32_t *part_cand_idx, const float *part_cand_val,
    float *row_max_out, float *row_sum_out, int *acc_flag, float *draft_lp,
    uint32_t *row_tok, float *row_lp, uint32_t *row_done) {
    const int seq = static_cast<int>(blockIdx.x) / (max_depth + 1);
    const int row = static_cast<int>(blockIdx.x) - seq * (max_depth + 1);
    const H200MtpVerifyDesc &d = descs[seq];
    if (row > d.depth) {
        return;
    }
    const int base = seq * kMaxMtpRows;
    const int flat = base + row;
    const int part_base = flat * kMtpParts;
    const float inv_t = 1.0f / d.temperature;
    const float min_log = d.min_p > 0.0f ? logf(d.min_p) : -CUDART_INF_F;
    const float *row_q = (d.draft_probs && row < d.depth)
        ? d.draft_probs + static_cast<size_t>(row) * vocab : nullptr;
    const uint32_t draft = row < d.depth ? d.drafts[row] : static_cast<uint32_t>(vocab);
    device_verify_row_minp<kBatchCandCap>(
        row, d.depth, draft, verify_row_ptr(d, row, vocab), row_q,
        d.grammar_mask, d.mask_words, vocab, inv_t, min_log, d.seed, d.step,
        part_max + part_base, part_sum + part_base, part_rej_max + part_base,
        part_cand_count + part_base,
        part_cand_idx + static_cast<size_t>(part_base) * kBatchCandCap,
        part_cand_val + static_cast<size_t>(part_base) * kBatchCandCap,
        row_max_out + flat, row_sum_out + flat, acc_flag + flat, draft_lp + flat,
        row_tok + flat, row_lp + flat);
    if (threadIdx.x == 0u) {
        device_verify_commit_if_last(
            d.drafts, acc_flag + base, row_tok + base, row_lp + base, draft_lp + base,
            d.depth, row_done + seq, d.accepted, d.output, d.out_logprobs);
    }
}

__global__ void scrub_kernel(uint8_t *data, size_t bytes) {
    const size_t vectors = bytes / sizeof(uint4);
    uint4 *words = reinterpret_cast<uint4 *>(data);
    const uint4 zero = make_uint4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        words[i] = zero;
    }
    const size_t remainder = bytes - vectors * sizeof(uint4);
    const size_t tail = vectors * sizeof(uint4) + blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x == 0 && threadIdx.x < remainder) {
        data[tail] = 0;
    }
}

__global__ void doorbell_kernel(uint32_t *mapped_ptr, uint32_t token) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(mapped_ptr), "r"(token) : "memory");
    }
}

int grid_for(size_t count) {
    const size_t blocks = (count + kThreads - 1) / kThreads;
    if (blocks < 1) {
        return 1;
    }
    return static_cast<int>(blocks > 65535 ? 65535 : blocks);
}

}

H200Status h200_sampling::draw(const float *probabilities, int vocab, uint64_t seed, uint64_t step,
                              uint64_t domain, double *totals, uint32_t *last, uint32_t *token,
                              float *score, void *stream) {
    if (!probabilities || !totals || !last || !token || vocab <= 0) {
        return H200_ERR_INVALID;
    }
    cudaStream_t active = static_cast<cudaStream_t>(stream);
    draw_parts<false><<<kDrawParts, kThreads, 0, active>>>(
        probabilities, vocab, totals, last, nullptr, nullptr, 0);
    H200Status status = launch_status();
    if (status == H200_OK) {
        draw_select<false><<<1, kThreads, 0, active>>>(
            probabilities, vocab, totals, last, Row{0.0f, 0.0f, seed, step, domain},
            nullptr, nullptr, token, score);
        status = launch_status();
    }
    return status;
}

H200Status h200_sampling::sample_rows(const float *logits, float *probabilities, int vocab,
                                     const Row *options, int rows, Workspace *workspace,
                                     uint32_t *tokens, float *scores, void *stream) {
    if (!logits || !probabilities || !options || !workspace || !tokens || !scores ||
        vocab <= 0 || rows < 1 || rows > 256) {
        return H200_ERR_INVALID;
    }
    cudaStream_t active = static_cast<cudaStream_t>(stream);
    const int blocks = 1 + (vocab - 1) / kThreads;
    const int parts = blocks < kCompactBlocks ? blocks : kCompactBlocks;
    block_max_scaled<true><<<dim3(kArgmaxBlocks, rows), kThreads, 0, active>>>(
        logits, vocab, 0.0f, nullptr, options, workspace);
    H200Status status = launch_status();
    if (status == H200_OK) {
        filtered_weights<WeightOutput::Batched><<<dim3(parts, rows), kThreads, 0, active>>>(
            logits, vocab, 0.0f, 0.0f, nullptr, nullptr, probabilities, nullptr, options, workspace);
        status = launch_status();
    }
    if (status == H200_OK) {
        draw_parts<true><<<dim3(kDrawParts, rows), kThreads, 0, active>>>(
            probabilities, vocab, nullptr, nullptr, workspace, probabilities, parts);
        status = launch_status();
    }
    if (status == H200_OK) {
        draw_select<true><<<rows, kThreads, 0, active>>>(
            probabilities, vocab, nullptr, nullptr, Row{}, options, workspace, tokens, scores);
        status = launch_status();
    }
    return status;
}
H200Status h200_min_p(const float *logits, float *probabilities, int vocab,
                      float temperature, float top_p, float min_p, void *stream) {
    if (!logits || !probabilities || vocab <= 0 || !(temperature > 0.0f) ||
        !std::isfinite(temperature) || !(top_p > 0.0f) || top_p > 1.0f ||
        !(min_p >= 0.0f) || min_p > 1.0f || !std::isfinite(top_p) || !std::isfinite(min_p)) {
        return H200_ERR_INVALID;
    }
    cudaStream_t active = static_cast<cudaStream_t>(stream);
    int device = 0;
    H200Status status = cuda_status(cudaGetDevice(&device));
    if (status != H200_OK) {
        return status;
    }
    if (device < 0 || device >= kMaxDevices) {
        return H200_ERR_INVALID;
    }
    std::lock_guard<std::mutex> lock(g_sampling_mutex[device]);
    DeviceSamplingScratch *s = nullptr;
    status = ensure_scalar_scratch(device, active, &s);
    if (status != H200_OK) {
        return status;
    }
    const int blocks = 1 + (vocab - 1) / kThreads;
    const int parts = blocks < kCompactBlocks ? blocks : kCompactBlocks;
    const float inv = 1.0f / temperature;
    const float min_log = min_p > 0.0f ? logf(min_p) : -std::numeric_limits<float>::infinity();
    block_max_scaled<<<kArgmaxBlocks, kThreads, 0, active>>>(logits, vocab, inv, s->argmax_values);
    status = launch_status();
    if (status != H200_OK) {
        return status;
    }
    if (top_p == 1.0f) {
        filtered_weights<WeightOutput::Direct><<<parts, kThreads, 0, active>>>(
            logits, vocab, inv, min_log, s->argmax_values, s->part_sums, probabilities, nullptr);
        status = launch_status();
        if (status == H200_OK) {
            normalize_weights<<<parts, kThreads, 0, active>>>(probabilities, vocab, s->part_sums, parts, nullptr);
            status = launch_status();
        }
        return status;
    }
    size_t sort_bytes = 0;
    auto *dummy = static_cast<unsigned long long *>(nullptr);
    cudaError_t err = cub::DeviceRadixSort::SortKeysDescending(
        nullptr, sort_bytes, dummy, dummy, vocab, 32, 63, active);
    if (err != cudaSuccess) {
        return cuda_status(err);
    }
    status = ensure_min_p_scratch(device, active, vocab, sort_bytes, &s);
    if (status != H200_OK) {
        return status;
    }
    auto *cutoff = reinterpret_cast<SortedCutoff *>(s->storage);
    auto *keys = reinterpret_cast<unsigned long long *>(s->storage + 64u);
    auto *sorted = keys + s->vocab_cap;
    auto *sums = reinterpret_cast<double *>(sorted + s->vocab_cap);
    filtered_weights<WeightOutput::Sort><<<parts, kThreads, 0, active>>>(
        logits, vocab, inv, min_log, s->argmax_values, nullptr, nullptr, keys);
    status = launch_status();
    if (status == H200_OK) {
        status = cuda_status(cub::DeviceRadixSort::SortKeysDescending(
            s->temp, sort_bytes, keys, sorted, vocab, 32, 63, active));
    }
    if (status == H200_OK) {
        sorted_sums<<<blocks, kThreads, 0, active>>>(sorted, vocab, sums);
        status = launch_status();
    }
    if (status == H200_OK) {
        top_p_cutoff<<<1, kThreads, 0, active>>>(sorted, vocab, sums, blocks, top_p, cutoff);
        status = launch_status();
    }
    if (status == H200_OK) {
        normalize_sorted<<<blocks, kThreads, 0, active>>>(sorted, vocab, cutoff, probabilities);
        status = launch_status();
    }
    return status;
}

H200Status h200_sampling_views(void *stream, H200BufferView *views, size_t capacity, size_t *count) {
    if (!views || !count) {
        return H200_ERR_INVALID;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
        return H200_ERR_CUDA;
    }
    std::lock_guard<std::mutex> lock(g_sampling_mutex[device]);
    const auto &pool = g_sampling[device];
    const auto entry = pool.find(static_cast<cudaStream_t>(stream));
    H200BufferView ranges[H200_SAMPLING_VIEWS];
    *count = entry == pool.end() ? 0 : sampling_views(entry->second, ranges);
    if (capacity < *count) {
        return H200_ERR_INVALID;
    }
    for (size_t i = 0; i < *count; ++i) {
        views[i] = ranges[i];
    }
    return H200_OK;
}

H200Status h200_sampling_release(void *stream) {
    auto active = static_cast<cudaStream_t>(stream);
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
        return H200_ERR_CUDA;
    }
    std::lock_guard<std::mutex> lock(g_sampling_mutex[device]);
    auto &pool = g_sampling[device];
    const auto entry = pool.find(active);
    if (entry == pool.end()) {
        return H200_OK;
    }
    H200BufferView ranges[H200_SAMPLING_VIEWS];
    const size_t count = sampling_views(entry->second, ranges);
    if (h200_zdr_scrub(ranges, count, stream) != H200_OK ||
        cudaStreamSynchronize(active) != cudaSuccess) {
        return H200_ERR_CUDA;
    }
    H200Status status = H200_OK;
    for (size_t i = 0; i < count; ++i) {
        if (cudaFree(ranges[i].ptr) != cudaSuccess) {
            status = H200_ERR_CUDA;
        }
    }
    pool.erase(entry);
    return status;
}

extern "C" H200Status h200_sampling_prewarm(int vocab, void *stream) {
    if (vocab <= 0) {
        return H200_ERR_INVALID;
    }
    cudaStream_t active = static_cast<cudaStream_t>(stream);
    int device = 0;
    H200Status status = cuda_status(cudaGetDevice(&device));
    if (status != H200_OK) {
        return status;
    }
    if (device < 0 || device >= kMaxDevices) {
        return H200_ERR_INVALID;
    }
    std::lock_guard<std::mutex> lock(g_sampling_mutex[device]);
    DeviceSamplingScratch *s = nullptr;
    status = ensure_scalar_scratch(device, active, &s);
    if (status == H200_OK) {
        status = ensure_mtp_scratch(device, active, vocab, false, &s);
    }
    if (status == H200_OK) {
        status = ensure_mtp_batch_scratch(device, active, &s);
    }
    return status;
}

H200Status h200_argmax(const float *logits, int vocab, uint32_t *index, void *stream) {
    if (!logits || !index || vocab <= 0) {
        return H200_ERR_INVALID;
    }
    cudaStream_t active = static_cast<cudaStream_t>(stream);
    int device = 0;
    H200Status status = cuda_status(cudaGetDevice(&device));
    if (status != H200_OK) {
        return status;
    }
    if (device < 0 || device >= kMaxDevices) {
        return H200_ERR_INVALID;
    }
    std::lock_guard<std::mutex> lock(g_sampling_mutex[device]);
    DeviceSamplingScratch *s = nullptr;
    status = ensure_scalar_scratch(device, active, &s);
    if (status != H200_OK) {
        return status;
    }
    argmax_partial<<<kArgmaxBlocks, kThreads, 0, active>>>(
        logits, vocab, s->argmax_values, s->argmax_indices);
    status = launch_status();
    if (status == H200_OK) {
        argmax_final<<<1, 1, 0, active>>>(s->argmax_values, s->argmax_indices, index);
        status = launch_status();
    }
    return status;
}

H200Status h200_sum_exp(const float *values, int count, float *sum, void *stream) {
    if (!values || !sum || count <= 0) {
        return H200_ERR_INVALID;
    }
    cudaStream_t active = static_cast<cudaStream_t>(stream);
    int device = 0;
    H200Status status = cuda_status(cudaGetDevice(&device));
    if (status != H200_OK) {
        return status;
    }
    if (device < 0 || device >= kMaxDevices) {
        return H200_ERR_INVALID;
    }
    std::lock_guard<std::mutex> lock(g_sampling_mutex[device]);
    DeviceSamplingScratch *s = nullptr;
    status = ensure_scalar_scratch(device, active, &s);
    if (status != H200_OK) {
        return status;
    }
    const int blocks = grid_for(static_cast<size_t>(count));
    const int parts = blocks < kCompactBlocks ? blocks : kCompactBlocks;
    block_max_scaled<<<kArgmaxBlocks, kThreads, 0, active>>>(values, count, 1.0f, s->argmax_values);
    status = launch_status();
    if (status == H200_OK) {
        filtered_weights<WeightOutput::Sum><<<parts, kThreads, 0, active>>>(
            values, count, 1.0f, -std::numeric_limits<float>::infinity(),
            s->argmax_values, s->part_sums, nullptr, nullptr);
        status = launch_status();
    }
    if (status == H200_OK) {
        normalize_weights<<<1, kThreads, 0, active>>>(nullptr, 0, s->part_sums, parts, sum);
        status = launch_status();
    }
    return status;
}

extern "C" H200Status h200_mtp_verify_leviathan(
    const uint32_t *drafts, const float *target_logits, const float *draft_probs,
    const uint64_t *grammar_mask, size_t mask_words, int depth, int vocab,
    float temperature, float top_p, float min_p, int greedy,
    uint64_t seed, uint64_t step, int *accepted, uint32_t *output,
    float *out_logprobs, void *stream) {
    if (!drafts || !target_logits || !accepted || !output ||
        depth < 1 || depth > 5 || vocab <= 0 || (greedy != 0 && greedy != 1)) {
        return H200_ERR_INVALID;
    }
    if ((grammar_mask == nullptr) != (mask_words == 0u)) {
        return H200_ERR_INVALID;
    }
    if (grammar_mask && mask_words != (static_cast<size_t>(vocab) + 63u) / 64u) {
        return H200_ERR_INVALID;
    }
    if (!greedy && (!(temperature > 0.0f) || !std::isfinite(temperature) ||
                    !(top_p > 0.0f) || top_p > 1.0f || !std::isfinite(top_p) ||
                    !(min_p >= 0.0f) || min_p > 1.0f || !std::isfinite(min_p))) {
        return H200_ERR_INVALID;
    }
    cudaStream_t active = static_cast<cudaStream_t>(stream);
    int device = 0;
    H200Status status = cuda_status(cudaGetDevice(&device));
    if (status != H200_OK) {
        return status;
    }
    if (device < 0 || device >= kMaxDevices) {
        return H200_ERR_INVALID;
    }
    const bool need_probs = (!greedy && top_p < 1.0f);
    DeviceSamplingScratch *s = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_sampling_mutex[device]);
        status = ensure_mtp_scratch(device, active, vocab, need_probs, &s);
    }
    if (status != H200_OK) {
        return status;
    }
    if (greedy) {
        const dim3 part_grid(kMtpParts, depth + 1);
        mtp_greedy_part_commit_kernel<<<part_grid, kThreads, 0, active>>>(
            drafts, target_logits, grammar_mask, mask_words, depth, vocab,
            s->mtp_part_max, s->mtp_part_idx, s->mtp_part_sum,
            s->mtp_part_done, s->mtp_row_done,
            s->mtp_acc_flag, s->mtp_tok, s->mtp_lp, s->mtp_draft_lp,
            accepted, output, out_logprobs);
        status = launch_status();
    } else if (top_p == 1.0f) {
        const float inv_t = 1.0f / temperature;
        const bool has_min_p = min_p > 0.0f;
        const float min_log = has_min_p ? logf(min_p) : -std::numeric_limits<float>::infinity();
        const dim3 part_grid(kMtpParts, depth + 1);
        mtp_minp_collect_part_kernel<<<part_grid, kThreads, 0, active>>>(
            target_logits, grammar_mask, mask_words, vocab, inv_t, min_log, has_min_p,
            s->mtp_part_max, s->mtp_part_sum, s->mtp_part_rej_max, s->mtp_part_cand_count,
            s->mtp_part_cand_idx, s->mtp_part_cand_val);
        status = launch_status();
        if (status == H200_OK) {
            mtp_minp_finalize_commit_kernel<<<depth + 1, kThreads, 0, active>>>(
                drafts, target_logits, draft_probs, grammar_mask, mask_words, depth, vocab,
                inv_t, min_log, seed, step,
                s->mtp_part_max, s->mtp_part_sum, s->mtp_part_rej_max, s->mtp_part_cand_count,
                s->mtp_part_cand_idx, s->mtp_part_cand_val,
                s->mtp_row_max, s->mtp_row_sum, s->mtp_acc_flag, s->mtp_draft_lp,
                s->mtp_tok, s->mtp_lp, s->mtp_row_done,
                accepted, output, out_logprobs);
            status = launch_status();
        }
    } else {
        const int blocks = grid_for(static_cast<size_t>(vocab));
        for (int row = 0; row <= depth && status == H200_OK; ++row) {
            const float *src_logits = target_logits + static_cast<size_t>(row) * vocab;
            const float *logits_for_min_p = src_logits;
            if (grammar_mask) {
                apply_mask_copy_kernel<<<blocks, kThreads, 0, active>>>(
                    src_logits, s->mtp_masked_logits, grammar_mask, mask_words, vocab);
                status = launch_status();
                logits_for_min_p = s->mtp_masked_logits;
            }
            if (status == H200_OK) {
                status = h200_min_p(
                    logits_for_min_p, s->mtp_row_probs + static_cast<size_t>(row) * vocab,
                    vocab, temperature, top_p, min_p, stream);
            }
        }
        if (status == H200_OK) {
            mtp_row_leviathan_probs_kernel<<<depth + 1, kThreads, 0, active>>>(
                drafts, s->mtp_row_probs, draft_probs, depth, vocab, seed, step,
                s->mtp_row_done, s->mtp_acc_flag, s->mtp_tok, s->mtp_lp, s->mtp_draft_lp,
                accepted, output, out_logprobs);
            status = launch_status();
        }
    }
    return status;
}

extern "C" H200Status h200_draft_sample_batch(
    const H200DraftSampleDesc *descs_dev, int num_seqs, int vocab, int mode, void *stream) {
    if (!descs_dev || num_seqs <= 0 || num_seqs > kMaxBatchSeqs || vocab <= 0 ||
        (mode != 1 && mode != 2)) {
        return H200_ERR_INVALID;
    }
    cudaStream_t active = static_cast<cudaStream_t>(stream);
    int device = 0;
    H200Status status = cuda_status(cudaGetDevice(&device));
    if (status != H200_OK) {
        return status;
    }
    if (device < 0 || device >= kMaxDevices) {
        return H200_ERR_INVALID;
    }
    DeviceSamplingScratch *s = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_sampling_mutex[device]);
        status = ensure_mtp_batch_scratch(device, active, &s);
    }
    if (mode == 1) {
        if (status == H200_ERR_UNSUPPORTED) {
            draft_argmax_batch_1cta_kernel<<<num_seqs, kThreads, 0, active>>>(descs_dev, vocab);
            return launch_status();
        }
        if (status != H200_OK) {
            return status;
        }
        const dim3 part_grid(kMtpParts, num_seqs);
        draft_argmax_batch_part_kernel<<<part_grid, kThreads, 0, active>>>(
            descs_dev, vocab, s->batch_part_max, s->batch_part_idx, s->batch_part_done);
        return launch_status();
    }
    if (status != H200_OK) {
        return status;
    }
    const dim3 part_grid(kMtpParts, num_seqs);
    draft_minp_collect_part_batch_kernel<<<part_grid, kThreads, 0, active>>>(
        descs_dev, vocab, s->batch_part_max, s->batch_part_sum, s->batch_part_rej_max,
        s->batch_part_cand_count, s->batch_part_cand_idx, s->batch_part_cand_val);
    status = launch_status();
    if (status == H200_OK) {
        draft_minp_finalize_batch_kernel<<<num_seqs, kThreads, 0, active>>>(
            descs_dev, vocab, s->batch_part_max, s->batch_part_sum, s->batch_part_rej_max,
            s->batch_part_cand_count, s->batch_part_cand_idx, s->batch_part_cand_val,
            s->batch_row_max, s->batch_row_sum);
        status = launch_status();
    }
    return status;
}

extern "C" H200Status h200_mtp_verify_leviathan_batch(
    const H200MtpVerifyDesc *descs_dev, int num_seqs, int max_depth, int vocab,
    int mode, void *stream) {
    if (!descs_dev || num_seqs <= 0 || num_seqs > kMaxBatchSeqs ||
        max_depth < 1 || max_depth > 5 || vocab <= 0 || (mode != 1 && mode != 2)) {
        return H200_ERR_INVALID;
    }
    cudaStream_t active = static_cast<cudaStream_t>(stream);
    int device = 0;
    H200Status status = cuda_status(cudaGetDevice(&device));
    if (status != H200_OK) {
        return status;
    }
    if (device < 0 || device >= kMaxDevices) {
        return H200_ERR_INVALID;
    }
    DeviceSamplingScratch *s = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_sampling_mutex[device]);
        status = ensure_mtp_batch_scratch(device, active, &s);
    }
    if (status != H200_OK) {
        return status;
    }
    const int total_rows = num_seqs * (max_depth + 1);
    const dim3 part_grid(kMtpParts, total_rows);
    if (mode == 1) {
        mtp_greedy_part_commit_batch_kernel<<<part_grid, kThreads, 0, active>>>(
            descs_dev, max_depth, vocab,
            s->batch_part_max, s->batch_part_idx, s->batch_part_sum,
            s->batch_part_done, s->batch_row_done,
            s->batch_acc_flag, s->batch_tok, s->batch_lp, s->batch_draft_lp);
        return launch_status();
    }
    mtp_minp_collect_part_batch_kernel<<<part_grid, kThreads, 0, active>>>(
        descs_dev, max_depth, vocab,
        s->batch_part_max, s->batch_part_sum, s->batch_part_rej_max, s->batch_part_cand_count,
        s->batch_part_cand_idx, s->batch_part_cand_val);
    status = launch_status();
    if (status == H200_OK) {
        mtp_minp_finalize_commit_batch_kernel<<<total_rows, kThreads, 0, active>>>(
            descs_dev, max_depth, vocab,
            s->batch_part_max, s->batch_part_sum, s->batch_part_rej_max, s->batch_part_cand_count,
            s->batch_part_cand_idx, s->batch_part_cand_val,
            s->batch_row_max, s->batch_row_sum, s->batch_acc_flag, s->batch_draft_lp,
            s->batch_tok, s->batch_lp, s->batch_row_done);
        status = launch_status();
    }
    return status;
}

H200Status h200_zdr_scrub(const H200BufferView *views, size_t count, void *stream) {
    if (!views && count != 0) {
        return H200_ERR_INVALID;
    }
    cudaStream_t active = static_cast<cudaStream_t>(stream);
    for (size_t i = 0; i < count; ++i) {
        if (!views[i].ptr && views[i].bytes != 0) {
            return H200_ERR_INVALID;
        }
        if (views[i].bytes == 0) {
            continue;
        }
        H200Status status = H200_OK;
        if ((reinterpret_cast<uintptr_t>(views[i].ptr) & 15u) != 0) {
            status = cuda_status(cudaMemsetAsync(views[i].ptr, 0, views[i].bytes, active));
        } else {
            const size_t vectors = views[i].bytes / sizeof(uint4);
            scrub_kernel<<<grid_for(vectors + 1), kThreads, 0, active>>>(
                static_cast<uint8_t *>(views[i].ptr), views[i].bytes);
            status = launch_status();
        }
        if (status != H200_OK) {
            return status;
        }
    }
    return H200_OK;
}

H200Status h200_token_doorbell(uint32_t *mapped_ptr, uint32_t token, void *stream) {
    if (!mapped_ptr) {
        return H200_ERR_INVALID;
    }
    doorbell_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(mapped_ptr, token);
    return launch_status();
}
