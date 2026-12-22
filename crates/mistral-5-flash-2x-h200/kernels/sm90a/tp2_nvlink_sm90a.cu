#include "peer_layout_sm90a.cuh"
#include "h200_engine_api.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <nccl.h>
#include <math_constants.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

extern "C" {
H200Status h200_tp2_init_p2p(int rank, int peer_id);
H200Status h200_tp2_alloc_barriers(void **out);
H200Status h200_tp2_reset_barriers(void *ptr);
H200Status h200_tp2_free_barriers(void *ptr);
H200Status h200_tp2_all_reduce_p2p_ctx(const float *input, float *output,
                                       const H200PeerView *peer, size_t count,
                                       int rank, int peer_id, uint32_t *local_doorbell,
                                       void *barrier_state, int max_blocks, void *stream);
H200Status h200_tp2_all_gather_p2p_ctx(const float *input, float *output,
                                       const H200PeerView *peer, size_t count,
                                       int rank, int peer_id, uint32_t *local_doorbell,
                                       void *barrier_state, int max_blocks, void *stream);
}

namespace {

constexpr int kThreads = 256;
constexpr int kMergeThreads = 512;
constexpr int kSharedMergeLimit = 4096;
constexpr int kP2pBlocks = 64;
constexpr int kMaxDevices = 16;
constexpr int kBarrierSlots = 2;
constexpr uint32_t kDoorbellTightSpins = 64u;
constexpr uint32_t kEpochTightSpins = 64u;

struct P2pBarrierState {
    uint32_t arrived;
    uint32_t epoch;
};

struct alignas(16) BarrierBlock {
    P2pBarrierState slots[kBarrierSlots];
};


std::atomic<int> g_p2p_validated[2][2] = {
    {-1, -1},
    {-1, -1}
};
std::atomic<int> g_p2p_coop_cap[kMaxDevices] = {};

H200Status cuda_status(cudaError_t status) {
    return status == cudaSuccess ? H200_OK : H200_ERR_CUDA;
}

H200Status launch_status() {
    return cuda_status(cudaGetLastError());
}

H200Status nccl_status(ncclResult_t status) {
    return status == ncclSuccess ? H200_OK : H200_ERR_CUDA;
}

__device__ __forceinline__ void wait_doorbell_sys(uint32_t *remote_doorbell, uint32_t sys_ticket) {
    uint32_t seen = 0u;
    uint32_t spins = 0u;
    do {
        asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                     : "=r"(seen) : "l"(remote_doorbell) : "memory");
        if (static_cast<int32_t>(seen - sys_ticket) < 0) {
            if (++spins >= kDoorbellTightSpins) {
                __nanosleep(16);
                spins = 0u;
            }
        }
    } while (static_cast<int32_t>(seen - sys_ticket) < 0);
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ void wait_epoch_gpu(uint32_t *epoch, uint32_t target) {
    uint32_t seen = 0u;
    uint32_t spins = 0u;
    do {
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                     : "=r"(seen) : "l"(epoch) : "memory");
        if (static_cast<int32_t>(seen - target) < 0) {
            if (++spins >= kEpochTightSpins) {
                __nanosleep(16);
                spins = 0u;
            }
        }
    } while (static_cast<int32_t>(seen - target) < 0);
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                 : "=r"(seen) : "l"(epoch) : "memory");
}

__device__ __forceinline__ void sync_p2p_multi(P2pBarrierState *state,
                                               uint32_t *local_doorbell,
                                               uint32_t *remote_doorbell) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (gridDim.x == 1u) {
            uint32_t sys_ticket = 0u;
            asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], 1;"
                         : "=r"(sys_ticket) : "l"(local_doorbell) : "memory");
            wait_doorbell_sys(remote_doorbell, sys_ticket + 1u);
        } else {
            uint32_t target = 0u;
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                         : "=r"(target) : "l"(&state->epoch) : "memory");
            target += 1u;
            uint32_t prev = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(&state->arrived) : "memory");
            if (prev == gridDim.x - 1u) {
                const uint32_t zero = 0u;
                asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                             :: "l"(&state->arrived), "r"(zero) : "memory");
                asm volatile("fence.acq_rel.sys;" ::: "memory");
                uint32_t sys_ticket = 0u;
                asm volatile("atom.relaxed.sys.global.add.u32 %0, [%1], 1;"
                             : "=r"(sys_ticket) : "l"(local_doorbell) : "memory");
                wait_doorbell_sys(remote_doorbell, sys_ticket + 1u);
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(&state->epoch), "r"(target) : "memory");
            } else {
                wait_epoch_gpu(&state->epoch, target);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float4 load_remote_word(const float *pointer) {
    float4 value;
    asm volatile("ld.relaxed.sys.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(value.x), "=f"(value.y), "=f"(value.z), "=f"(value.w)
                 : "l"(pointer) : "memory");
    return value;
}

__device__ __forceinline__ float4 add_float4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ void reduce_float4_ilp(const float4 *local_words,
                                                  const float *remote_base,
                                                  float4 *out_words,
                                                  size_t vectors, size_t tid, size_t stride) {
    size_t i = tid;
    while (i < vectors && vectors - i > 3u * stride) {
        const float4 r0 = load_remote_word(remote_base + (i << 2u));
        const float4 r1 = load_remote_word(remote_base + ((i + stride) << 2u));
        const float4 r2 = load_remote_word(remote_base + ((i + 2u * stride) << 2u));
        const float4 r3 = load_remote_word(remote_base + ((i + 3u * stride) << 2u));
        const float4 l0 = local_words[i];
        const float4 l1 = local_words[i + stride];
        const float4 l2 = local_words[i + 2u * stride];
        const float4 l3 = local_words[i + 3u * stride];
        out_words[i] = add_float4(l0, r0);
        out_words[i + stride] = add_float4(l1, r1);
        out_words[i + 2u * stride] = add_float4(l2, r2);
        out_words[i + 3u * stride] = add_float4(l3, r3);
        i += 4u * stride;
    }
    for (; i < vectors; i += stride) {
        const float4 local = local_words[i];
        const float4 remote = load_remote_word(remote_base + (i << 2u));
        out_words[i] = add_float4(local, remote);
    }
}

__global__ void all_reduce_p2p_kernel(const float *input, float *output,
                                      H200PeerView peer, size_t count,
                                      uint32_t *local_doorbell,
                                      P2pBarrierState *barriers) {
    sync_p2p_multi(barriers + 0, local_doorbell, peer.doorbell);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool misaligned = (reinterpret_cast<uintptr_t>(input) |
                             reinterpret_cast<uintptr_t>(output) |
                             reinterpret_cast<uintptr_t>(peer.input)) & 15u;
    const size_t vectors = misaligned ? 0u : count / 4u;
    reduce_float4_ilp(reinterpret_cast<const float4 *>(input), peer.input,
                      reinterpret_cast<float4 *>(output), vectors, tid, stride);
    for (size_t i = vectors * 4u + tid; i < count; i += stride) {
        output[i] = input[i] + reinterpret_cast<const volatile float *>(peer.input)[i];
    }
    sync_p2p_multi(barriers + 1, local_doorbell, peer.doorbell);
}

__global__ void all_gather_p2p_kernel(const float *input, float *output,
                                      H200PeerView peer, size_t count,
                                      int rank, uint32_t *local_doorbell,
                                      P2pBarrierState *barriers) {
    sync_p2p_multi(barriers + 0, local_doorbell, peer.doorbell);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool misaligned = (reinterpret_cast<uintptr_t>(input) |
                             reinterpret_cast<uintptr_t>(output) |
                             reinterpret_cast<uintptr_t>(peer.input)) & 15u;
    const size_t vectors = misaligned ? 0u : count / 4u;
    float *own_dst = output + static_cast<size_t>(rank) * count;
    float *peer_dst = output + static_cast<size_t>(1 - rank) * count;
    const float4 *local_words = reinterpret_cast<const float4 *>(input);
    float4 *own_words = reinterpret_cast<float4 *>(own_dst);
    float4 *peer_words = reinterpret_cast<float4 *>(peer_dst);
    size_t i = tid;
    while (i < vectors && vectors - i > 3u * stride) {
        const float4 r0 = load_remote_word(peer.input + (i << 2u));
        const float4 r1 = load_remote_word(peer.input + ((i + stride) << 2u));
        const float4 r2 = load_remote_word(peer.input + ((i + 2u * stride) << 2u));
        const float4 r3 = load_remote_word(peer.input + ((i + 3u * stride) << 2u));
        own_words[i] = local_words[i];
        own_words[i + stride] = local_words[i + stride];
        own_words[i + 2u * stride] = local_words[i + 2u * stride];
        own_words[i + 3u * stride] = local_words[i + 3u * stride];
        peer_words[i] = r0;
        peer_words[i + stride] = r1;
        peer_words[i + 2u * stride] = r2;
        peer_words[i + 3u * stride] = r3;
        i += 4u * stride;
    }
    for (; i < vectors; i += stride) {
        own_words[i] = local_words[i];
        peer_words[i] = load_remote_word(peer.input + (i << 2u));
    }
    for (size_t j = vectors * 4u + tid; j < count; j += stride) {
        own_dst[j] = input[j];
        peer_dst[j] = reinterpret_cast<const volatile float *>(peer.input)[j];
    }
    sync_p2p_multi(barriers + 1, local_doorbell, peer.doorbell);
}

using h200_peer::kExchangeStripes;
using h200_peer::kExchangeBankBytes;
using h200_peer::kExchangeDataOffset;
using h200_peer::kExchangeControlOffset;

__device__ __forceinline__ void exchange_write(float4 *dst, float4 value) {
    asm volatile("st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "f"(value.x), "f"(value.y), "f"(value.z), "f"(value.w) : "memory");
}

__device__ __forceinline__ void exchange_ready(
    uint32_t *sent, const uint32_t *incoming, uint32_t *remote, uint32_t seq
) {
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(sent), "r"(seq) : "memory");
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(remote), "r"(seq) : "memory");
        uint32_t seen;
        uint32_t spins = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                         : "=r"(seen) : "l"(incoming) : "memory");
            if (static_cast<int32_t>(seen - seq) < 0 && ++spins == 64) {
                __nanosleep(16);
                spins = 0;
            }
        } while (static_cast<int32_t>(seen - seq) < 0);
    }
    __syncthreads();
}

template <bool Gather>
__device__ __forceinline__ void exchange_publish(
    float4 *remote, float4 *output, float4 local, uint32_t i, int rank, uint32_t row_shift
) {
    exchange_write(remote + i, local);
    if constexpr (Gather) {
        const uint32_t base = i + ((i >> row_shift) << row_shift);
        output[base + (static_cast<uint32_t>(rank) << row_shift)] = local;
    }
}

template <bool Gather, bool Residual>
__device__ __forceinline__ void exchange_finish(
    const float4 *residual, float4 *output, const float4 *received, float4 local,
    uint32_t i, int rank, uint32_t row_shift
) {
    const float4 incoming = __ldcg(received + i);
    if constexpr (Gather) {
        const uint32_t base = i + ((i >> row_shift) << row_shift);
        output[base + (static_cast<uint32_t>(1 - rank) << row_shift)] = incoming;
    } else {
        const float4 sum = add_float4(local, incoming);
        if constexpr (Residual) {
            output[i] = add_float4(sum, residual[i]);
        } else {
            output[i] = sum;
        }
    }
}

template <bool Gather, bool Residual, bool Tiled = false>
__global__ void __launch_bounds__(256) exchange_stripes_p2p_kernel(
    const float4 *input, const float4 *residual, float4 *output,
    uint8_t *local_base, uint8_t *remote_base, uint32_t n, uint32_t stripes,
    int rank, uint32_t row_shift
) {
    constexpr uint32_t width = kExchangeStripes / 2;
    constexpr uint32_t stride = width * kThreads;
    auto *mine = reinterpret_cast<uint32_t *>(local_base + kExchangeControlOffset);
    auto *peer = reinterpret_cast<uint32_t *>(remote_base + kExchangeControlOffset);
    for (uint32_t stripe = blockIdx.x; stripe < stripes; stripe += gridDim.x) {
        uint32_t seq;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                     : "=r"(seq) : "l"(mine + stripe) : "memory");
        constexpr uint32_t step = kExchangeBankBytes / sizeof(float4);
        static_assert(step % (2 * stride) == 0);
        const uint32_t start = Tiled ? (stripe / width) * (step / 2) : 0;
        const uint32_t first_vector = Tiled ? start + (stripe % width) * kThreads : stripe * kThreads;
        uint32_t offset = 0;
        do {
            const uint32_t count = Tiled ? min(n - offset, start + step / 2) : n;
            if constexpr (Tiled) {
                if (first_vector >= count) break;
            }
            const float4 *src = input + offset;
            const float4 *addend = Residual ? residual + offset : nullptr;
            float4 *dst = output + (Gather ? offset * 2u : offset);
            ++seq;
            const uint32_t base = kExchangeDataOffset + (seq & 1u) * kExchangeBankBytes;
            float4 *remote = reinterpret_cast<float4 *>(remote_base + base);
            const float4 *received = reinterpret_cast<const float4 *>(local_base + base);
            const uint32_t i0 = first_vector + threadIdx.x;
            float4 first = {};
            if (i0 < count) {
                first = src[i0];
                exchange_publish<Gather>(remote, dst, first, i0, rank, row_shift);
            }
            #pragma unroll 4
            for (uint32_t i = i0 + stride; i < count; i += stride) {
                exchange_publish<Gather>(remote, dst, src[i], i, rank, row_shift);
            }
            exchange_ready(mine + stripe, mine + kExchangeStripes + stripe,
                           peer + kExchangeStripes + stripe, seq);
            if (i0 < count) {
                exchange_finish<Gather, Residual>(addend, dst, received, first, i0, rank, row_shift);
            }
            #pragma unroll 4
            for (uint32_t i = i0 + stride; i < count; i += stride) {
                const float4 local = Gather ? float4{} : src[i];
                exchange_finish<Gather, Residual>(addend, dst, received, local, i, rank, row_shift);
            }
            offset += step;
        } while (Tiled && offset < n);
    }
}

template <bool Tiled>
const void *exchange_kernel(bool gather, bool residual) {
    if (gather) {
        return reinterpret_cast<const void *>(exchange_stripes_p2p_kernel<true, false, Tiled>);
    }
    return residual
        ? reinterpret_cast<const void *>(exchange_stripes_p2p_kernel<false, true, Tiled>)
        : reinterpret_cast<const void *>(exchange_stripes_p2p_kernel<false, false, Tiled>);
}

int p2p_blocks(size_t count, int device, int max_blocks) {
    const size_t needed = (count + 4u * kThreads - 1u) / (4u * kThreads);
    int cap = max_blocks > 0 ? std::min(max_blocks, kP2pBlocks) : kP2pBlocks;
    if (device >= 0 && device < kMaxDevices) {
        const int resident = g_p2p_coop_cap[device].load(std::memory_order_relaxed);
        if (resident > 0) cap = std::min(cap, resident);
    }
    return static_cast<int>(std::min<size_t>(needed, cap));
}

H200Status launch_p2p_coop(const void *kernel, int blocks, void **args, cudaStream_t stream) {
    if (blocks <= 1) {
        return cuda_status(cudaLaunchKernel(kernel, dim3(1), dim3(kThreads), args, 0, stream));
    }
    return cuda_status(cudaLaunchCooperativeKernel(kernel, dim3(blocks), dim3(kThreads), args, 0, stream));
}

P2pBarrierState *resolve_barriers(void *barrier_state) {
    BarrierBlock *block = static_cast<BarrierBlock *>(barrier_state);
    return block ? block->slots : nullptr;
}

H200Status validate_p2p(const float *input, float *output, const H200PeerView *peer,
                        size_t count, int rank, int peer_id, uint32_t *local_doorbell) {
    if (!input || !output || !peer || !peer->input || !peer->output || !peer->doorbell ||
        !local_doorbell || count == 0 || count > SIZE_MAX / sizeof(float) ||
        input == output || peer->input == peer->output ||
        rank < 0 || rank > 1 || peer_id < 0 || peer_id > 1 || rank == peer_id) {
        return H200_ERR_INVALID;
    }
    const uintptr_t alignment = reinterpret_cast<uintptr_t>(input) |
                                reinterpret_cast<uintptr_t>(output) |
                                reinterpret_cast<uintptr_t>(peer->input) |
                                reinterpret_cast<uintptr_t>(peer->output) |
                                reinterpret_cast<uintptr_t>(peer->doorbell) |
                                reinterpret_cast<uintptr_t>(local_doorbell);
    if ((alignment & 3u) != 0) {
        return H200_ERR_INVALID;
    }
    const int cached = g_p2p_validated[rank][peer_id].load(std::memory_order_relaxed);
    if (cached == 1) {
        return H200_OK;
    }
    if (cached == 0) {
        return H200_ERR_UNSUPPORTED;
    }
    return h200_tp2_init_p2p(rank, peer_id);
}

__global__ void lse_combine_kernel(const float *out0, const float *out1,
                                   const float *max0, const float *max1,
                                   const float *lse0, const float *lse1,
                                   float *output, float *max_out, float *lse_out,
                                   int dim) {
    const int head = blockIdx.x;
    __shared__ float weight0;
    __shared__ float weight1;
    if (threadIdx.x == 0) {
        const float s0 = lse0[head];
        const float s1 = lse1[head];
        const float base = fmaxf(s0, s1);
        float a = 0.0f;
        float b = 0.0f;
        if (isfinite(base)) {
            a = expf(s0 - base);
            b = expf(s1 - base);
        }
        const float total = a + b;
        weight0 = total > 0.0f ? a / total : 0.0f;
        weight1 = total > 0.0f ? b / total : 0.0f;
        max_out[head] = fmaxf(max0[head], max1[head]);
        lse_out[head] = total > 0.0f ? base + logf(total) : -CUDART_INF_F;
    }
    __syncthreads();
    const size_t offset = static_cast<size_t>(head) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        output[offset + i] = out0[offset + i] * weight0 + out1[offset + i] * weight1;
    }
}

__device__ __forceinline__ uint32_t order_score(float score) {
    if (score == 0.0f) {
        score = 0.0f;
    }
    const uint32_t bits = __float_as_uint(score);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float unorder_score(uint32_t ordered) {
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}

__device__ __forceinline__ void bitonic_sort_u64(uint64_t *data, uint32_t size, bool ascending) {
    for (uint32_t k = 2u; k <= size; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint32_t i = threadIdx.x; i < size; i += blockDim.x) {
                const uint32_t ixj = i ^ j;
                if (ixj > i) {
                    const bool dir_asc = ((i & k) == 0u) ? ascending : !ascending;
                    const uint64_t a = data[i];
                    const uint64_t b = data[ixj];
                    const bool do_swap = dir_asc ? (a > b) : (a < b);
                    if (do_swap) {
                        data[i] = b;
                        data[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(kMergeThreads) topk_merge_shared_kernel(
    const uint32_t *indices0, const float *scores0, int count0,
    const uint32_t *indices1, const float *scores1, int count1,
    uint32_t *indices, float *scores, int capacity, int *merged_count,
    uint32_t padded_size) {
    __shared__ uint64_t s_keys[kSharedMergeLimit];
    __shared__ uint32_t s_counts[kMergeThreads / 32];
    const uint32_t total = static_cast<uint32_t>(count0 + count1);
    for (uint32_t i = threadIdx.x; i < padded_size; i += kMergeThreads) {
        uint64_t key = UINT64_MAX;
        if (i < total) {
            const bool first = i < static_cast<uint32_t>(count0);
            const uint32_t src_idx = first ? i : (i - static_cast<uint32_t>(count0));
            const uint32_t index = first ? indices0[src_idx] : indices1[src_idx];
            const float score = first ? scores0[src_idx] : scores1[src_idx];
            if (!isnan(score)) {
                const uint32_t ord = order_score(score);
                key = (static_cast<uint64_t>(index) << 32u) |
                      static_cast<uint64_t>(0xffffffffu - ord);
            }
        }
        s_keys[i] = key;
    }
    __syncthreads();
    bitonic_sort_u64(s_keys, padded_size, true);
    uint64_t next_keys[kSharedMergeLimit / kMergeThreads];
    uint32_t local_valid = 0u;
    #pragma unroll
    for (uint32_t slot = 0u; slot < kSharedMergeLimit / kMergeThreads; ++slot) {
        const uint32_t idx = threadIdx.x + slot * kMergeThreads;
        if (idx >= padded_size) continue;
        const uint64_t cur = s_keys[idx];
        const bool keep = (cur != UINT64_MAX) &&
            (idx == 0u || (cur >> 32u) != (s_keys[idx - 1u] >> 32u));
        if (keep) {
            const uint32_t orig_index = static_cast<uint32_t>(cur >> 32u);
            const uint32_t ord = 0xffffffffu - static_cast<uint32_t>(cur);
            next_keys[slot] = (static_cast<uint64_t>(ord) << 32u) |
                              static_cast<uint64_t>(0xffffffffu - orig_index);
            ++local_valid;
        } else {
            next_keys[slot] = 0ull;
        }
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t slot = 0u; slot < kSharedMergeLimit / kMergeThreads; ++slot) {
        const uint32_t idx = threadIdx.x + slot * kMergeThreads;
        if (idx >= padded_size) continue;
        s_keys[idx] = next_keys[slot];
    }
    __syncthreads();
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_valid += __shfl_xor_sync(0xffffffffu, local_valid, offset);
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (lane == 0u) {
        s_counts[warp] = local_valid;
    }
    __syncthreads();
    uint32_t total_valid = 0u;
    if (warp == 0u) {
        uint32_t value = lane < (kMergeThreads / 32) ? s_counts[lane] : 0u;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_xor_sync(0xffffffffu, value, offset);
        }
        if (lane == 0u) {
            s_counts[0] = value;
        }
    }
    __syncthreads();
    total_valid = s_counts[0];
    bitonic_sort_u64(s_keys, padded_size, false);
    const uint32_t emit = total_valid < static_cast<uint32_t>(capacity)
        ? total_valid : static_cast<uint32_t>(capacity);
    for (uint32_t i = threadIdx.x; i < emit; i += kMergeThreads) {
        const uint64_t key = s_keys[i];
        indices[i] = 0xffffffffu - static_cast<uint32_t>(key);
        scores[i] = unorder_score(static_cast<uint32_t>(key >> 32u));
    }
    if (threadIdx.x == 0u) {
        *merged_count = static_cast<int>(emit);
    }
}

H200Status validate_collective(const float *input, float *output, size_t count,
                               int rank, int peer, const void *collective) {
    if (!input || !output || count == 0 || rank < 0 || rank > 1 ||
        peer < 0 || peer > 1 || rank == peer) {
        return H200_ERR_INVALID;
    }
    return collective ? H200_OK : H200_ERR_UNSUPPORTED;
}

uint32_t next_power_of_two(uint32_t value) {
    uint32_t power = 1u;
    while (power < value) {
        power <<= 1u;
    }
    return power;
}

}

extern "C" H200Status h200_tp2_init_p2p(int rank, int peer_id) {
    if (rank < 0 || rank > 1 || peer_id < 0 || peer_id > 1 || rank == peer_id) {
        return H200_ERR_INVALID;
    }
    int device = -1;
    H200Status status = cuda_status(cudaGetDevice(&device));
    if (status != H200_OK) {
        return status;
    }
    if (device != rank) {
        return H200_ERR_INVALID;
    }
    int device_count = 0;
    status = cuda_status(cudaGetDeviceCount(&device_count));
    if (status != H200_OK) {
        return status;
    }
    if (peer_id >= device_count) {
        g_p2p_validated[rank][peer_id].store(0, std::memory_order_relaxed);
        return H200_ERR_UNSUPPORTED;
    }
    int can_access_ab = 0;
    int can_access_ba = 0;
    status = cuda_status(cudaDeviceCanAccessPeer(&can_access_ab, device, peer_id));
    if (status != H200_OK) {
        return status;
    }
    status = cuda_status(cudaDeviceCanAccessPeer(&can_access_ba, peer_id, device));
    if (status != H200_OK) {
        return status;
    }
    if (!can_access_ab || !can_access_ba) {
        g_p2p_validated[rank][peer_id].store(0, std::memory_order_relaxed);
        return H200_ERR_UNSUPPORTED;
    }
    cudaError_t enable = cudaDeviceEnablePeerAccess(peer_id, 0);
    if (enable == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
    } else if (enable != cudaSuccess) {
        return cuda_status(enable);
    }
    int sm_count = 0;
    int max_active_ar = 0;
    int max_active_ag = 0;
    int max_reduce = 0;
    int max_residual = 0;
    int max_gather = 0;
    int tiled_reduce = 0;
    int tiled_residual = 0;
    int tiled_gather = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_active_ar, all_reduce_p2p_kernel, kThreads, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_active_ag, all_gather_p2p_kernel, kThreads, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_reduce, exchange_stripes_p2p_kernel<false, false>, kThreads, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_residual, exchange_stripes_p2p_kernel<false, true>, kThreads, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&tiled_reduce, exchange_stripes_p2p_kernel<false, false, true>, kThreads, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&tiled_residual, exchange_stripes_p2p_kernel<false, true, true>, kThreads, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&tiled_gather, exchange_stripes_p2p_kernel<true, false, true>, kThreads, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_gather, exchange_stripes_p2p_kernel<true, false>, kThreads, 0) != cudaSuccess) {
        return H200_ERR_CUDA;
    }
    const int per_sm = std::min({max_active_ar, max_active_ag,
        max_reduce, max_residual, max_gather, tiled_reduce, tiled_residual, tiled_gather});
    if (per_sm < 1 || sm_count < 1) {
        return H200_ERR_UNSUPPORTED;
    }
    g_p2p_coop_cap[device].store(sm_count * per_sm, std::memory_order_relaxed);
    g_p2p_validated[rank][peer_id].store(1, std::memory_order_relaxed);
    return H200_OK;
}

extern "C" H200Status h200_tp2_reset_barriers(void *ptr) {
    if (!ptr) {
        return H200_OK;
    }
    BarrierBlock init = {};
    return cuda_status(cudaMemcpy(ptr, &init, sizeof(init), cudaMemcpyHostToDevice));
}

extern "C" H200Status h200_tp2_alloc_barriers(void **out) {
    if (!out) {
        return H200_ERR_INVALID;
    }
    *out = nullptr;
    void *ptr = nullptr;
    H200Status status = cuda_status(cudaMalloc(&ptr, sizeof(BarrierBlock)));
    if (status != H200_OK) {
        return status;
    }
    status = h200_tp2_reset_barriers(ptr);
    if (status != H200_OK) {
        (void)cudaFree(ptr);
        return status;
    }
    *out = ptr;
    return H200_OK;
}

extern "C" H200Status h200_tp2_free_barriers(void *ptr) {
    if (!ptr) {
        return H200_OK;
    }
    return cuda_status(cudaFree(ptr));
}

H200Status h200_tp2_all_reduce(const float *input, float *output, size_t count,
                               int rank, int peer, void *stream, void *collective) {
    H200Status valid = validate_collective(input, output, count, rank, peer, collective);
    if (valid != H200_OK) {
        return valid;
    }
    return nccl_status(ncclAllReduce(input, output, count, ncclFloat, ncclSum,
                                     static_cast<ncclComm_t>(collective),
                                     static_cast<cudaStream_t>(stream)));
}

H200Status h200_dcp2_lse_combine(const float *out0, const float *out1,
                                 const float *max0, const float *max1,
                                 const float *lse0, const float *lse1,
                                 float *output, float *max_out, float *lse_out,
                                 int heads, int dim, void *stream) {
    if (!out0 || !out1 || !max0 || !max1 || !lse0 || !lse1 || !output ||
        !max_out || !lse_out || heads <= 0 || dim <= 0) {
        return H200_ERR_INVALID;
    }
    lse_combine_kernel<<<heads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        out0, out1, max0, max1, lse0, lse1, output, max_out, lse_out, dim);
    return launch_status();
}

H200Status h200_dcp2_topk_merge(const uint32_t *indices0, const float *scores0,
                                int count0, const uint32_t *indices1,
                                const float *scores1, int count1,
                                uint32_t *indices, float *scores, int capacity,
                                int *merged_count, void *stream) {
    if (count0 < 0 || count1 < 0 || capacity < 0 || !merged_count ||
        (count0 && (!indices0 || !scores0)) || (count1 && (!indices1 || !scores1)) ||
        (capacity && (!indices || !scores))) {
        return H200_ERR_INVALID;
    }
    cudaStream_t active = static_cast<cudaStream_t>(stream);
    const size_t total = static_cast<size_t>(count0) + static_cast<size_t>(count1);
    if (capacity == 0 || total == 0u) {
        return cuda_status(cudaMemsetAsync(merged_count, 0, sizeof(int), active));
    }
    if (total <= static_cast<size_t>(kSharedMergeLimit)) {
        const uint32_t padded = next_power_of_two(static_cast<uint32_t>(total));
        topk_merge_shared_kernel<<<1, kMergeThreads, 0, active>>>(
            indices0, scores0, count0, indices1, scores1, count1,
            indices, scores, capacity, merged_count, padded);
        return launch_status();
    }
    return H200_ERR_UNSUPPORTED;
}

extern "C" H200Status h200_tp2_all_reduce_p2p_ctx(const float *input, float *output,
                                                  const H200PeerView *peer, size_t count,
                                                  int rank, int peer_id,
                                                  uint32_t *local_doorbell,
                                                  void *barrier_state, int max_blocks,
                                                  void *stream) {
    H200Status status = validate_p2p(input, output, peer, count, rank, peer_id, local_doorbell);
    if (status != H200_OK) {
        return status;
    }
    H200PeerView remote = *peer;
    P2pBarrierState *barriers = resolve_barriers(barrier_state);
    if (!barriers) {
        return H200_ERR_CUDA;
    }
    const int blocks = p2p_blocks(count, rank, max_blocks);
    void *args[] = {&input, &output, &remote, &count, &local_doorbell, &barriers};
    return launch_p2p_coop(reinterpret_cast<const void *>(all_reduce_p2p_kernel),
                           blocks, args, static_cast<cudaStream_t>(stream));
}

extern "C" H200Status h200_tp2_all_gather_p2p_ctx(const float *input, float *output,
                                                  const H200PeerView *peer, size_t count,
                                                  int rank, int peer_id,
                                                  uint32_t *local_doorbell,
                                                  void *barrier_state, int max_blocks,
                                                  void *stream) {
    H200Status status = validate_p2p(input, output, peer, count, rank, peer_id, local_doorbell);
    if (status != H200_OK) {
        return status;
    }
    H200PeerView remote = *peer;
    P2pBarrierState *barriers = resolve_barriers(barrier_state);
    if (!barriers) {
        return H200_ERR_CUDA;
    }
    const int blocks = p2p_blocks(count, rank, max_blocks);
    void *args[] = {&input, &output, &remote, &count, &rank, &local_doorbell, &barriers};
    return launch_p2p_coop(reinterpret_cast<const void *>(all_gather_p2p_kernel),
                           blocks, args, static_cast<cudaStream_t>(stream));
}

extern "C" H200Status h200_tp2_exchange_p2p_ctx(
    const float *input, const float *residual, float *output, const H200PeerView *peer,
    size_t peer_bytes, size_t row_elems, int rows, int rank, int peer_id,
    uint32_t *local_doorbell, int max_blocks, bool gather, void *stream
) {
    constexpr size_t bank_floats = kExchangeBankBytes / sizeof(float);
    if (peer_bytes < kExchangeDataOffset + 2u * kExchangeBankBytes || rows < 1 ||
        row_elems == 0 || (row_elems & 3u) ||
        (gather && (residual || row_elems > bank_floats || (row_elems & (row_elems - 1u)))) ||
        (!gather && (rows != 1 || row_elems / 4u > 0x7fffffffu)) || max_blocks < 0) {
        return H200_ERR_INVALID;
    }
    const H200Status status = validate_p2p(input, output, peer, row_elems * rows,
                                           rank, peer_id, local_doorbell);
    if (status != H200_OK) {
        return status;
    }
    const uintptr_t align = reinterpret_cast<uintptr_t>(input) |
        reinterpret_cast<uintptr_t>(residual) | reinterpret_cast<uintptr_t>(output) |
        reinterpret_cast<uintptr_t>(peer->input) | reinterpret_cast<uintptr_t>(peer->output);
    if (align & 15u) {
        return H200_ERR_INVALID;
    }
    auto *local_base = reinterpret_cast<uint8_t *>(peer->output);
    auto *remote_base = reinterpret_cast<uint8_t *>(const_cast<float *>(peer->input));
    uint32_t row_shift = gather ? __builtin_ctz(static_cast<uint32_t>(row_elems >> 2u)) : 0u;
    const int items = gather ? rows : static_cast<int>(row_elems / 4u);
    const size_t unit = gather ? row_elems : 4u;
    const int cap = static_cast<int>(32u * bank_floats / unit);
    const int resident = g_p2p_coop_cap[rank].load(std::memory_order_relaxed);
    const int width = std::min(resident, max_blocks > 0 ? max_blocks : kExchangeStripes);
    if (width < 1) {
        return H200_ERR_UNSUPPORTED;
    }
    for (int row = 0; row < items;) {
        const int chunk = std::min(items - row, cap);
        const size_t offset = static_cast<size_t>(row) * unit;
        const float *src = input + offset;
        const float *addend = residual ? residual + offset : nullptr;
        float *dst = output + (gather ? 2u : 1u) * offset;
        uint32_t vectors = static_cast<uint32_t>(unit * chunk / 4u);
        const bool tiled = vectors > kExchangeBankBytes / (2 * sizeof(float4));
        const void *kernel = tiled ? exchange_kernel<true>(gather, residual != nullptr)
                                   : exchange_kernel<false>(gather, residual != nullptr);
        uint32_t stripes = std::min<uint32_t>(tiled ? kExchangeStripes : kExchangeStripes / 2,
                                               (vectors + kThreads - 1u) / kThreads);
        const int blocks = std::min<int>(width, static_cast<int>(stripes));
        void *args[] = {&src, &addend, &dst, &local_base, &remote_base,
                        &vectors, &stripes, &rank, &row_shift};
        if (launch_p2p_coop(kernel, blocks, args, static_cast<cudaStream_t>(stream)) != H200_OK) {
            return H200_ERR_CUDA;
        }
        row += chunk;
    }
    return H200_OK;
}
