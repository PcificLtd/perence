#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

struct H200GdpDecode {
    float *recurrent;
    uint16_t *conv;
    uint16_t first_row;
    uint16_t steps;
    int16_t snaps[5];
    uint16_t reserved;
};

static_assert(sizeof(H200GdpDecode) == 32);

struct H200GdpLayer {
    const H200GdpDecode *sequences;
    size_t recurrent_offset;
    size_t conv_offset;
};

namespace flash422b {

struct GdpBatchResetGuard {
    bool &ready;
    bool reset = true;
    ~GdpBatchResetGuard() {
        if (reset) ready = false;
    }
};

struct GdpUploads {
    static constexpr int capacity = 256;
    static constexpr int slots = 4;
    static constexpr size_t device_bytes = capacity * sizeof(H200GdpDecode);
    static constexpr size_t host_bytes = slots * device_bytes;

    H200GdpDecode *pinned = nullptr;
    cudaEvent_t copied[slots]{};
    bool pending[slots]{};
    int cursor = 0;
    int previous_count = 0;
    cudaStream_t previous_stream = nullptr;

    cudaError_t initialize() {
        cudaError_t status = cudaHostAlloc(reinterpret_cast<void **>(&pinned), host_bytes, cudaHostAllocDefault);
        if (status != cudaSuccess) return status;
        for (auto &event : copied) {
            status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
            if (status != cudaSuccess) return status;
        }
        return cudaSuccess;
    }

    cudaError_t reserve(H200GdpDecode *&rows) {
        if (pending[cursor]) {
            cudaError_t status = cudaEventQuery(copied[cursor]);
            if (status == cudaErrorNotReady) status = cudaEventSynchronize(copied[cursor]);
            if (status != cudaSuccess) return status;
            pending[cursor] = false;
        }
        rows = pinned + cursor * capacity;
        return cudaSuccess;
    }

    cudaError_t order_on(cudaStream_t stream) {
        if (!previous_count || previous_stream == stream) return cudaSuccess;
        const int previous = (cursor + slots - 1) % slots;
        cudaError_t status = cudaEventRecord(copied[previous], previous_stream);
        if (status != cudaSuccess) return status;
        return cudaStreamWaitEvent(stream, copied[previous], 0u);
    }

    cudaError_t publish(void *device, int count, cudaStream_t stream) {
        if (count < 1 || count > capacity) return cudaErrorInvalidValue;
        const size_t bytes = count * sizeof(H200GdpDecode);
        const auto *source = pinned + cursor * capacity;
        const auto *previous = pinned + ((cursor + slots - 1) % slots) * capacity;
        if (count == previous_count && stream == previous_stream && std::memcmp(source, previous, bytes) == 0) {
            return cudaSuccess;
        }
        cudaError_t status = order_on(stream);
        if (status != cudaSuccess) return status;
        previous_count = 0;
        status = cudaMemcpyAsync(device, source, bytes, cudaMemcpyHostToDevice, stream);
        if (status != cudaSuccess) return status;
        status = cudaEventRecord(copied[cursor], stream);
        if (status != cudaSuccess) {
            const cudaError_t drained = cudaStreamSynchronize(stream);
            return drained == cudaSuccess ? status : drained;
        }
        pending[cursor] = true;
        previous_count = count;
        previous_stream = stream;
        cursor = (cursor + 1) % slots;
        return cudaSuccess;
    }

    cudaError_t readback(const void *device, cudaStream_t stream) {
        return cudaMemcpyAsync(pinned, device, device_bytes, cudaMemcpyDeviceToHost, stream);
    }

    template<class Erase>
    bool clear(Erase erase, bool check_device) {
        if (!pinned) return !check_device;
        const volatile uint8_t *bytes = reinterpret_cast<const volatile uint8_t *>(pinned);
        uint32_t dirty = 0;
        if (check_device) {
            for (size_t i = 0; i < device_bytes; ++i) dirty |= bytes[i];
        }
        erase(pinned, host_bytes);
        for (size_t i = 0; i < host_bytes; ++i) dirty |= bytes[i];
        previous_count = 0;
        previous_stream = nullptr;
        cursor = 0;
        for (bool &slot : pending) slot = false;
        return !dirty;
    }
};

}
