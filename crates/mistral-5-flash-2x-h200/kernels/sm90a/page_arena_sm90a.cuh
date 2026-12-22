#pragma once

namespace flash422b {

struct PageArena {
    void *ptr;
    size_t bytes;
    size_t capacity;
    size_t reserved;
    size_t chunk;
    CUmemAllocationProp prop;

    bool reserve(size_t limit, int device) {
        if (ptr || !limit) return false;
        prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        size_t unit = 0;
        if (cuMemGetAllocationGranularity(&unit, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)
                != CUDA_SUCCESS || !unit || limit > SIZE_MAX - (unit - 1)) return false;
        chunk = std::max<size_t>(1, (128u << 20) / unit) * unit;
        reserved = ((limit + unit - 1) / unit) * unit;
        CUdeviceptr base = 0;
        if (cuMemAddressReserve(&base, reserved, 0, 0, 0) != CUDA_SUCCESS) return false;
        ptr = reinterpret_cast<void *>(base);
        capacity = limit;
        bytes = 0;
        return true;
    }

    bool ensure(size_t end, CUstream stream) {
        if (!ptr || end > capacity) return false;
        while (bytes < end) {
            CUmemGenericAllocationHandle handle{};
            const size_t size = std::min(chunk, reserved - bytes);
            const CUdeviceptr dst = reinterpret_cast<CUdeviceptr>(ptr) + bytes;
            if (cuMemCreate(&handle, size, &prop, 0) != CUDA_SUCCESS) return false;
            const auto mapped = cuMemMap(dst, size, 0, handle, 0);
            const auto released = cuMemRelease(handle);
            if (mapped != CUDA_SUCCESS) return false;
            CUmemAccessDesc access{};
            access.location = prop.location;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (released != CUDA_SUCCESS ||
                cuMemSetAccess(dst, size, &access, 1) != CUDA_SUCCESS ||
                cuMemsetD8Async(dst, 0, size, stream) != CUDA_SUCCESS) {
                cuMemUnmap(dst, size);
                return false;
            }
            bytes += size;
        }
        return true;
    }

    bool close(CUstream stream) {
        if (!ptr) return true;
        const CUdeviceptr base = reinterpret_cast<CUdeviceptr>(ptr);
        if (bytes && (cuMemsetD8Async(base, 0, bytes, stream) != CUDA_SUCCESS ||
            cuStreamSynchronize(stream) != CUDA_SUCCESS)) return false;
        while (bytes) {
            const size_t start = ((bytes - 1) / chunk) * chunk;
            if (cuMemUnmap(base + start, bytes - start) != CUDA_SUCCESS) return false;
            bytes = start;
        }
        if (cuMemAddressFree(base, reserved) != CUDA_SUCCESS) return false;
        *this = {};
        return true;
    }
};

}
