#pragma once

#include "h200_engine_api.h"

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace h200_gemm {

enum class ScratchSlot : uint32_t {
    Mxfp4ActFp8 = 0u,
    Mxfp4ActScales = 1u,
    Fp8ActFp8 = 2u,
    Fp8ActScales = 3u
};

inline H200Status map_cuda_status(cudaError_t status) {
    if (status == cudaSuccess) {
        return H200_OK;
    }
    if (status == cudaErrorInvalidValue) {
        return H200_ERR_INVALID;
    }
    if (status == cudaErrorNotSupported) {
        return H200_ERR_UNSUPPORTED;
    }
    return H200_ERR_CUDA;
}

inline H200Status map_cublas_status(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS: return H200_OK;
        case CUBLAS_STATUS_INVALID_VALUE: return H200_ERR_INVALID;
        case CUBLAS_STATUS_NOT_SUPPORTED:
        case CUBLAS_STATUS_ARCH_MISMATCH: return H200_ERR_UNSUPPORTED;
        default: return H200_ERR_CUDA;
    }
}

namespace detail {

inline bool aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

inline bool aligned_256(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 255u) == 0;
}

inline uint64_t mix_hash(uint64_t seed, uint64_t value) {
    value += 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    value = value ^ (value >> 31);
    return seed ^ (value + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2));
}

struct PlanKey {
    int device;
    int sm_count;
    int64_t m_bucket;
    int64_t n;
    int64_t k;
    uintptr_t stream;

    bool operator==(const PlanKey& other) const {
        return device == other.device &&
            sm_count == other.sm_count &&
            m_bucket == other.m_bucket &&
            n == other.n &&
            k == other.k &&
            stream == other.stream;
    }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& key) const {
        uint64_t h = mix_hash(0u, static_cast<uint64_t>(key.device));
        h = mix_hash(h, static_cast<uint64_t>(key.sm_count));
        h = mix_hash(h, static_cast<uint64_t>(key.m_bucket));
        h = mix_hash(h, static_cast<uint64_t>(key.n));
        h = mix_hash(h, static_cast<uint64_t>(key.k));
        h = mix_hash(h, static_cast<uint64_t>(key.stream));
        return static_cast<size_t>(h);
    }
};

struct CachedPlan {
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t layout_a = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr;
    cublasLtMatrixLayout_t layout_d = nullptr;
    cublasLtMatmulAlgo_t algo = {};
    size_t workspace_size = 0;
    uint64_t last_use = 0;
};

struct ScratchKey {
    int device;
    uint32_t slot;
    uintptr_t stream;

    bool operator==(const ScratchKey& other) const {
        return device == other.device && slot == other.slot && stream == other.stream;
    }
};

struct ScratchKeyHash {
    size_t operator()(const ScratchKey& key) const {
        uint64_t h = mix_hash(0u, static_cast<uint64_t>(key.device));
        h = mix_hash(h, static_cast<uint64_t>(key.slot));
        h = mix_hash(h, static_cast<uint64_t>(key.stream));
        return static_cast<size_t>(h);
    }
};

struct ScratchBuffer {
    void* ptr = nullptr;
    size_t capacity = 0;
    bool captured = false;
};

struct RetiredBuffer {
    uintptr_t stream;
    ScratchBuffer buffer;
};

struct DeviceState {
    cublasLtHandle_t handle = nullptr;
    int sm_count = 0;
};

inline void destroy_plan(CachedPlan& plan) {
    if (plan.layout_d != nullptr) {
        (void)cublasLtMatrixLayoutDestroy(plan.layout_d);
        plan.layout_d = nullptr;
    }
    if (plan.layout_b != nullptr) {
        (void)cublasLtMatrixLayoutDestroy(plan.layout_b);
        plan.layout_b = nullptr;
    }
    if (plan.layout_a != nullptr) {
        (void)cublasLtMatrixLayoutDestroy(plan.layout_a);
        plan.layout_a = nullptr;
    }
    if (plan.operation != nullptr) {
        (void)cublasLtMatmulDescDestroy(plan.operation);
        plan.operation = nullptr;
    }
}

struct DeviceShard {
    static constexpr size_t kMaxPlans = 512u;
    static constexpr size_t kMaxScratchEntries = 256u;
    static constexpr uint64_t kDefaultWorkspaceBytes = 32ull * 1024ull * 1024ull;

    std::mutex mutex;
    uint64_t clock = 0;
    DeviceState state;
    std::unordered_map<PlanKey, CachedPlan, PlanKeyHash> plans;
    std::unordered_map<ScratchKey, ScratchBuffer, ScratchKeyHash> scratch;
    std::unordered_map<uintptr_t, ScratchBuffer> workspaces;
    std::vector<RetiredBuffer> retired;
};

inline constexpr int kMaxDeviceShards = 64;

inline DeviceShard& device_shard(int device) {
    static std::once_flag once;
    static DeviceShard* shards = nullptr;
    std::call_once(once, []() {
        shards = new DeviceShard[kMaxDeviceShards];
    });
    const int idx = (device >= 0 && device < kMaxDeviceShards) ? device : 0;
    return shards[idx];
}

inline H200Status ensure_device_state(
    DeviceShard& shard, int device, cublasLtHandle_t* out_handle, int* out_sm_count
) {
    {
        std::lock_guard<std::mutex> lock(shard.mutex);
        if (shard.state.handle != nullptr) {
            *out_handle = shard.state.handle;
            *out_sm_count = shard.state.sm_count;
            return H200_OK;
        }
    }
    cudaDeviceProp props = {};
    H200Status status = map_cuda_status(cudaGetDeviceProperties(&props, device));
    if (status != H200_OK) {
        return status;
    }
    cublasLtHandle_t created = nullptr;
    status = map_cublas_status(cublasLtCreate(&created));
    if (status != H200_OK) {
        return status;
    }
    cublasLtHandle_t redundant = nullptr;
    {
        std::lock_guard<std::mutex> lock(shard.mutex);
        if (shard.state.handle == nullptr) {
            shard.state.handle = created;
            shard.state.sm_count = props.multiProcessorCount;
            *out_handle = created;
            *out_sm_count = props.multiProcessorCount;
        } else {
            redundant = created;
            *out_handle = shard.state.handle;
            *out_sm_count = shard.state.sm_count;
        }
    }
    if (redundant != nullptr) {
        (void)cublasLtDestroy(redundant);
    }
    return H200_OK;
}

inline H200Status capture_state(cudaStream_t stream, bool* captured) {
    cudaStreamCaptureStatus state = cudaStreamCaptureStatusNone;
    const auto status = cudaStreamIsCapturing(stream, &state);
    if (status != cudaSuccess) {
        return map_cuda_status(status);
    }
    if (state == cudaStreamCaptureStatusInvalidated) {
        return H200_ERR_CUDA;
    }
    *captured = state == cudaStreamCaptureStatusActive;
    return H200_OK;
}

inline H200Status release_retired(DeviceShard& shard, cudaStream_t stream, bool release_graphs) {
    const uintptr_t id = reinterpret_cast<uintptr_t>(stream);
    for (auto it = shard.retired.begin(); it != shard.retired.end();) {
        if (it->stream != id || (it->buffer.captured && !release_graphs)) {
            ++it;
            continue;
        }
        const auto status = cudaFreeAsync(it->buffer.ptr, stream);
        if (status != cudaSuccess) return map_cuda_status(status);
        it = shard.retired.erase(it);
    }
    return H200_OK;
}

template <typename Map, typename Key>
inline H200Status acquire_buffer(
    DeviceShard& shard, Map& buffers, const Key& key, size_t needed, size_t minimum,
    cudaStream_t stream, void** out
) {
    if (!out) return H200_ERR_INVALID;
    *out = nullptr;
    if (!needed) return H200_OK;
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto found = buffers.find(key);
    const bool fits = found != buffers.end() && found->second.capacity >= needed;
    if (fits && found->second.captured) {
        *out = found->second.ptr;
        return H200_OK;
    }
    bool capturing = false;
    H200Status status = capture_state(stream, &capturing);
    if (status != H200_OK) return status;
    if (fits) {
        found->second.captured = capturing;
        *out = found->second.ptr;
        return H200_OK;
    }
    if (capturing || (found == buffers.end() && buffers.size() >= DeviceShard::kMaxScratchEntries)) {
        return H200_ERR_UNSUPPORTED;
    }
    status = release_retired(shard, stream, false);
    if (status != H200_OK) return status;
    size_t capacity = needed < minimum ? minimum : needed;
    if (found != buffers.end()) {
        const auto& previous = found->second;
        if (previous.capacity <= SIZE_MAX / 2 && capacity < previous.capacity * 2) {
            capacity = previous.capacity * 2;
        }
        status = map_cuda_status(cudaMemsetAsync(previous.ptr, 0, previous.capacity, stream));
        if (status != H200_OK) return status;
    }
    void* fresh = nullptr;
    status = map_cuda_status(cudaMalloc(&fresh, capacity));
    if (status != H200_OK) return status;
    if (found != buffers.end()) {
        shard.retired.push_back(RetiredBuffer{reinterpret_cast<uintptr_t>(stream), found->second});
        found->second = ScratchBuffer{fresh, capacity, false};
    } else {
        buffers.emplace(key, ScratchBuffer{fresh, capacity, false});
    }
    *out = fresh;
    return H200_OK;
}

inline H200Status ensure_workspace(
    DeviceShard& shard, size_t needed, cudaStream_t stream, void** out
) {
    return acquire_buffer(shard, shard.workspaces, reinterpret_cast<uintptr_t>(stream),
        needed, DeviceShard::kDefaultWorkspaceBytes, stream, out);
}

inline H200Status create_plan(
    cublasLtHandle_t handle,
    int64_t m,
    int64_t n,
    int64_t k,
    CachedPlan* out
) {
    CachedPlan plan;
    H200Status status = map_cublas_status(cublasLtMatmulDescCreate(
        &plan.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    if (status != H200_OK) {
        destroy_plan(plan);
        return status;
    }
    cublasOperation_t transa = CUBLAS_OP_T;
    status = map_cublas_status(cublasLtMatmulDescSetAttribute(
        plan.operation, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
    if (status != H200_OK) {
        destroy_plan(plan);
        return status;
    }
    cublasOperation_t transb = CUBLAS_OP_N;
    status = map_cublas_status(cublasLtMatmulDescSetAttribute(
        plan.operation, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));
    if (status != H200_OK) {
        destroy_plan(plan);
        return status;
    }
    status = map_cublas_status(cublasLtMatrixLayoutCreate(
        &plan.layout_a, CUDA_R_8F_E4M3, static_cast<uint64_t>(k), static_cast<uint64_t>(n), k));
    if (status != H200_OK) {
        destroy_plan(plan);
        return status;
    }
    status = map_cublas_status(cublasLtMatrixLayoutCreate(
        &plan.layout_b, CUDA_R_8F_E4M3, static_cast<uint64_t>(k), static_cast<uint64_t>(m), k));
    if (status != H200_OK) {
        destroy_plan(plan);
        return status;
    }
    status = map_cublas_status(cublasLtMatrixLayoutCreate(
        &plan.layout_d, CUDA_R_32F, static_cast<uint64_t>(n), static_cast<uint64_t>(m), n));
    if (status != H200_OK) {
        destroy_plan(plan);
        return status;
    }

    const int32_t order = CUBLASLT_ORDER_COL;
    const cublasLtMatrixLayout_t layouts[3] = {plan.layout_a, plan.layout_b, plan.layout_d};
    for (cublasLtMatrixLayout_t layout : layouts) {
        status = map_cublas_status(cublasLtMatrixLayoutSetAttribute(
            layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
        if (status != H200_OK) {
            destroy_plan(plan);
            return status;
        }
    }

    cublasLtMatmulPreference_t preference = nullptr;
    status = map_cublas_status(cublasLtMatmulPreferenceCreate(&preference));
    if (status != H200_OK) {
        destroy_plan(plan);
        return status;
    }
    const uint64_t workspace_limit = DeviceShard::kDefaultWorkspaceBytes;
    status = map_cublas_status(cublasLtMatmulPreferenceSetAttribute(
        preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &workspace_limit, sizeof(workspace_limit)));
    const uint32_t alignment = 16u;
    const cublasLtMatmulPreferenceAttributes_t align_attrs[4] = {
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES
    };
    for (cublasLtMatmulPreferenceAttributes_t attr : align_attrs) {
        if (status != H200_OK) {
            break;
        }
        status = map_cublas_status(cublasLtMatmulPreferenceSetAttribute(
            preference, attr, &alignment, sizeof(alignment)));
    }
    cublasLtMatmulHeuristicResult_t heuristic = {};
    int heuristic_count = 0;
    if (status == H200_OK) {
        const cublasStatus_t h_rc = cublasLtMatmulAlgoGetHeuristic(
            handle, plan.operation, plan.layout_a, plan.layout_b,
            plan.layout_d, plan.layout_d, preference, 1, &heuristic, &heuristic_count);
        if (h_rc == CUBLAS_STATUS_INVALID_VALUE || h_rc == CUBLAS_STATUS_NOT_SUPPORTED) {
            status = H200_ERR_UNSUPPORTED;
        } else {
            status = map_cublas_status(h_rc);
        }
    }
    (void)cublasLtMatmulPreferenceDestroy(preference);
    if (status != H200_OK) {
        destroy_plan(plan);
        return status;
    }
    if (heuristic_count == 0 || heuristic.state != CUBLAS_STATUS_SUCCESS ||
        heuristic.workspaceSize > workspace_limit) {
        destroy_plan(plan);
        return H200_ERR_UNSUPPORTED;
    }
    plan.algo = heuristic.algo;
    plan.workspace_size = heuristic.workspaceSize;
    *out = plan;
    return H200_OK;
}

}

inline H200Status scrub_stream(cudaStream_t stream, bool release) {
    int device = -1;
    auto status = map_cuda_status(cudaGetDevice(&device));
    if (status != H200_OK) return status;
    bool capturing = false;
    status = detail::capture_state(stream, &capturing);
    if (status != H200_OK) return status;
    if (capturing) return H200_ERR_UNSUPPORTED;
    auto& shard = detail::device_shard(device);
    const auto id = reinterpret_cast<uintptr_t>(stream);
    const auto clear = [stream](const detail::ScratchBuffer& buffer) {
        return map_cuda_status(cudaMemsetAsync(buffer.ptr, 0, buffer.capacity, stream));
    };
    std::lock_guard<std::mutex> lock(shard.mutex);
    for (const auto& entry : shard.scratch) {
        if (entry.first.stream != id) continue;
        status = clear(entry.second);
        if (status != H200_OK) return status;
    }
    auto workspace = shard.workspaces.find(id);
    if (workspace != shard.workspaces.end()) {
        status = clear(workspace->second);
        if (status != H200_OK) return status;
    }
    for (const auto& prior : shard.retired) {
        if (prior.stream != id || !prior.buffer.captured) continue;
        status = clear(prior.buffer);
        if (status != H200_OK) return status;
    }
    status = detail::release_retired(shard, stream, release);
    if (status != H200_OK) return status;
    if (release) {
        for (auto it = shard.scratch.begin(); it != shard.scratch.end();) {
            if (it->first.stream != id) {
                ++it;
                continue;
            }
            status = map_cuda_status(cudaFreeAsync(it->second.ptr, stream));
            if (status != H200_OK) return status;
            it = shard.scratch.erase(it);
        }
        if (workspace != shard.workspaces.end()) {
            status = map_cuda_status(cudaFreeAsync(workspace->second.ptr, stream));
            if (status != H200_OK) return status;
            shard.workspaces.erase(workspace);
        }
    }
    status = map_cuda_status(cudaStreamSynchronize(stream));
    if (status != H200_OK) return status;
    if (release) {
        for (auto it = shard.plans.begin(); it != shard.plans.end();) {
            if (it->first.stream == id) {
                detail::destroy_plan(it->second);
                it = shard.plans.erase(it);
            } else {
                ++it;
            }
        }
    }
    return H200_OK;
}

inline constexpr int kMoeMaxRows = 3072;
inline constexpr int kMoeMaxRoutes = kMoeMaxRows * 10;

struct MoeRouteBoundaries {
    static constexpr size_t capacity = 16u;
    uint16_t ends[capacity];
};

class ScopedMoeWorkspace {
    static constexpr size_t kScaleBytes = kMoeMaxRoutes * (3584u / 128u) * sizeof(float);
    inline static thread_local ScopedMoeWorkspace* current_ = nullptr;
    ScopedMoeWorkspace* previous_;
    uint8_t* ptr_;
    size_t bytes_;
    cudaStream_t stream_;
public:
    MoeRouteBoundaries boundaries{};
    ScopedMoeWorkspace(void* ptr, size_t bytes, cudaStream_t stream)
        : previous_(current_), ptr_(static_cast<uint8_t*>(ptr)), bytes_(bytes), stream_(stream) {
        current_ = this;
    }
    ScopedMoeWorkspace(const ScopedMoeWorkspace&) = delete;
    ScopedMoeWorkspace& operator=(const ScopedMoeWorkspace&) = delete;
    ~ScopedMoeWorkspace() {
        current_ = previous_;
        volatile uint16_t* ends = boundaries.ends;
        for (size_t i = 0; i < MoeRouteBoundaries::capacity; ++i) ends[i] = 0u;
    }
    static ScopedMoeWorkspace* current() { return current_; }
    H200Status get(ScratchSlot slot, size_t bytes, cudaStream_t stream, void** out) const {
        if (!ptr_ || stream != stream_ || bytes_ < kScaleBytes) return H200_ERR_INVALID;
        const bool scales = slot == ScratchSlot::Mxfp4ActScales;
        if (bytes > (scales ? kScaleBytes : bytes_ - kScaleBytes)) return H200_ERR_INVALID;
        *out = ptr_ + (scales ? 0u : kScaleBytes);
        return H200_OK;
    }
};

inline H200Status acquire_scratch(
    ScratchSlot slot, size_t bytes, cudaStream_t stream, void** out
) {
    if (!out) return H200_ERR_INVALID;
    *out = nullptr;
    if (!bytes) return H200_OK;
    if (slot == ScratchSlot::Mxfp4ActFp8 || slot == ScratchSlot::Mxfp4ActScales) {
        if (auto* workspace = ScopedMoeWorkspace::current()) {
            return workspace->get(slot, bytes, stream, out);
        }
    }
    int device = -1;
    const auto status = map_cuda_status(cudaGetDevice(&device));
    if (status != H200_OK) return status;
    auto& shard = detail::device_shard(device);
    const detail::ScratchKey key{
        device, static_cast<uint32_t>(slot), reinterpret_cast<uintptr_t>(stream)};
    return detail::acquire_buffer(shard, shard.scratch, key, bytes, 4096u, stream, out);
}

inline H200Status matmul_fp8(
    const uint8_t* weights,
    const uint8_t* input,
    float* output,
    int64_t m,
    int64_t n,
    int64_t k,
    cudaStream_t stream
) {
    if (m <= 0 || n <= 0 || k <= 0 || n % 4 != 0 || k % 16 != 0) {
        return H200_ERR_INVALID;
    }
    if (weights == nullptr || input == nullptr || output == nullptr) {
        return H200_ERR_INVALID;
    }
    if (!detail::aligned_16(weights) || !detail::aligned_16(input) ||
        !detail::aligned_16(output)) {
        return H200_ERR_INVALID;
    }
    int device = -1;
    H200Status status = map_cuda_status(cudaGetDevice(&device));
    if (status != H200_OK) {
        return status;
    }

    detail::DeviceShard& shard = detail::device_shard(device);
    cublasLtHandle_t handle = nullptr;
    int sm_count = 0;
    status = detail::ensure_device_state(shard, device, &handle, &sm_count);
    if (status != H200_OK) {
        return status;
    }
    const detail::PlanKey key{
        device,
        sm_count,
        m,
        n,
        k,
        reinterpret_cast<uintptr_t>(stream)
    };
    detail::CachedPlan plan;
    bool have_plan = false;
    {
        std::lock_guard<std::mutex> lock(shard.mutex);
        ++shard.clock;
        auto found = shard.plans.find(key);
        if (found != shard.plans.end()) {
            found->second.last_use = shard.clock;
            plan = found->second;
            have_plan = true;
        }
    }
    if (!have_plan) {
        detail::CachedPlan created;
        status = detail::create_plan(
            handle, m, n, k, &created);
        if (status != H200_OK) {
            return status;
        }
        detail::CachedPlan evicted;
        bool has_evicted = false;
        detail::CachedPlan redundant;
        bool has_redundant = false;
        {
            std::lock_guard<std::mutex> lock(shard.mutex);
            ++shard.clock;
            auto found = shard.plans.find(key);
            if (found != shard.plans.end()) {
                found->second.last_use = shard.clock;
                plan = found->second;
                redundant = created;
                has_redundant = true;
            } else {
                if (shard.plans.size() >= detail::DeviceShard::kMaxPlans) {
                    auto victim = shard.plans.begin();
                    for (auto it = shard.plans.begin(); it != shard.plans.end(); ++it) {
                        if (it->second.last_use < victim->second.last_use) {
                            victim = it;
                        }
                    }
                    evicted = victim->second;
                    has_evicted = true;
                    shard.plans.erase(victim);
                }
                created.last_use = shard.clock;
                shard.plans.emplace(key, created);
                plan = created;
            }
        }
        if (has_evicted) {
            detail::destroy_plan(evicted);
        }
        if (has_redundant) {
            detail::destroy_plan(redundant);
        }
    }
    void* workspace = nullptr;
    status = detail::ensure_workspace(shard, plan.workspace_size, stream, &workspace);
    if (status != H200_OK) {
        return status;
    }
    if (workspace != nullptr && !detail::aligned_256(workspace)) {
        return H200_ERR_INVALID;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t exec_rc = cublasLtMatmul(
        handle, plan.operation, &alpha,
        weights, plan.layout_a, input, plan.layout_b, &beta,
        output, plan.layout_d, output, plan.layout_d, &plan.algo,
        workspace, plan.workspace_size, stream);
    if (exec_rc == CUBLAS_STATUS_INVALID_VALUE || exec_rc == CUBLAS_STATUS_NOT_SUPPORTED) {
        return H200_ERR_UNSUPPORTED;
    }
    return map_cublas_status(exec_rc);
}

}
