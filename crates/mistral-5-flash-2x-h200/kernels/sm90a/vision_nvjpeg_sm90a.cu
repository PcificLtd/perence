#include "h200_engine_api.h"
#include "common_sm90a.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nvjpeg.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace {

constexpr size_t kMaxHwBatch = 7;

enum class BlockState { Idle, Borrowed, Returned, Quarantined };

struct PoolBlock {
    void* ptr;
    size_t bytes;
    int device;
    unsigned int flags;
    BlockState state;
};

struct AllocPool {
    static constexpr size_t kMaxPoolBytes = 256ull * 1024ull * 1024ull;
    static constexpr size_t kMaxPoolBlocks = 64u;
    std::mutex decode_mutex;
    std::mutex mutex;
    PoolBlock dev_blocks[kMaxPoolBlocks] = {};
    PoolBlock pin_blocks[kMaxPoolBlocks] = {};
    size_t dev_bytes = 0;
    size_t pin_bytes = 0;
};

AllocPool& alloc_pool() {
    static AllocPool pool;
    return pool;
}

int pooled_alloc(void** ptr, size_t size, unsigned int flags, bool gpu) {
    if (!ptr) return 1;
    *ptr = nullptr;
    if (size > AllocPool::kMaxPoolBytes) return 1;
    if (size == 0) {
        return 0;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return 1;
    }
    AllocPool& pool = alloc_pool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    auto& blocks = gpu ? pool.dev_blocks : pool.pin_blocks;
    auto& total = gpu ? pool.dev_bytes : pool.pin_bytes;
    PoolBlock* best = nullptr;
    PoolBlock* slot = nullptr;
    for (auto& block : blocks) {
        if (!block.ptr) {
            if (!slot) slot = &block;
        } else if (block.state == BlockState::Idle && block.device == device && block.flags == flags &&
            block.bytes >= size && (!best || block.bytes < best->bytes)) {
            best = &block;
        }
    }
    if (best) {
        best->state = BlockState::Borrowed;
        *ptr = best->ptr;
        return 0;
    }
    const size_t available = AllocPool::kMaxPoolBytes - size;
    for (auto& block : blocks) {
        if (slot && total <= available) break;
        if (!block.ptr || block.state != BlockState::Idle) continue;
        const bool change_device = block.device != device;
        if (change_device && cudaSetDevice(block.device) != cudaSuccess) return 1;
        const auto freed = gpu ? cudaFree(block.ptr) : cudaFreeHost(block.ptr);
        const bool restored = !change_device || cudaSetDevice(device) == cudaSuccess;
        if (freed != cudaSuccess) {
            block.state = BlockState::Quarantined;
            return 1;
        }
        total -= block.bytes;
        block = {};
        slot = &block;
        if (!restored) return 1;
    }
    if (!slot || total > available) return 1;
    const auto status = gpu ? cudaMalloc(ptr, size) : cudaHostAlloc(ptr, size, flags);
    if (status != cudaSuccess || !*ptr) return 1;
    *slot = {*ptr, size, device, flags, BlockState::Borrowed};
    total += size;
    return 0;
}

int pooled_release(void* ptr, bool gpu) {
    if (!ptr) {
        return 0;
    }
    AllocPool& pool = alloc_pool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    for (auto& block : gpu ? pool.dev_blocks : pool.pin_blocks) {
        if (block.ptr == ptr && block.state == BlockState::Borrowed) {
            block.state = BlockState::Returned;
            return 0;
        }
    }
    return 1;
}

int pooled_dev_malloc(void** ptr, size_t size) {
    return pooled_alloc(ptr, size, 0, true);
}

int pooled_dev_free(void* ptr) {
    return pooled_release(ptr, true);
}

int pooled_pin_malloc(void** ptr, size_t size, unsigned int flags) {
    return pooled_alloc(ptr, size, flags, false);
}

int pooled_pin_free(void* ptr) {
    return pooled_release(ptr, false);
}

bool scrub_pool(int device, cudaStream_t stream, bool drained, bool closed) {
    AllocPool& pool = alloc_pool();
    std::lock_guard<std::mutex> lock(pool.mutex);
    bool clean = drained;
    for (auto& block : pool.dev_blocks) {
        if (block.device != device || block.state == BlockState::Idle ||
            block.state == BlockState::Quarantined) {
            continue;
        }
        if (!drained || block.state != BlockState::Returned ||
            cudaMemsetAsync(block.ptr, 0, block.bytes, stream) != cudaSuccess) {
            block.state = BlockState::Quarantined;
            clean = false;
        }
    }
    for (auto& block : pool.pin_blocks) {
        if (block.device != device || block.state == BlockState::Idle ||
            block.state == BlockState::Quarantined) {
            continue;
        }
        if (!drained || block.state != BlockState::Returned) {
            block.state = BlockState::Quarantined;
            clean = false;
            continue;
        }
        auto* volatile wipe = &std::memset;
        wipe(block.ptr, 0, block.bytes);
        block.state = closed ? BlockState::Idle : BlockState::Quarantined;
    }
    const bool done = cudaStreamSynchronize(stream) == cudaSuccess;
    for (auto& block : pool.dev_blocks) {
        if (block.device == device && block.state == BlockState::Returned) {
            block.state = done && closed ? BlockState::Idle : BlockState::Quarantined;
        }
    }
    return clean && done && closed;
}

struct NvjpegDeviceContext {
    nvjpegDevAllocator_t dev_alloc = {pooled_dev_malloc, pooled_dev_free};
    nvjpegPinnedAllocator_t pin_alloc = {pooled_pin_malloc, pooled_pin_free};
    nvjpegHandle_t hardware = nullptr;
    nvjpegHandle_t hybrid = nullptr;
    nvjpegJpegState_t hardware_state = nullptr;
    nvjpegJpegState_t hybrid_state = nullptr;
    nvjpegJpegStream_t streams[kMaxHwBatch] = {};
    int hw_batch_init = 0;
    int hyb_batch_init = 0;
};

bool close_context(NvjpegDeviceContext& ctx) {
    bool ok = true;
    for (auto stream : ctx.streams) {
        if (stream && nvjpegJpegStreamDestroy(stream) != NVJPEG_STATUS_SUCCESS) {
            ok = false;
        }
    }
    if (ctx.hardware_state && nvjpegJpegStateDestroy(ctx.hardware_state) != NVJPEG_STATUS_SUCCESS) {
        ok = false;
    }
    if (ctx.hybrid_state && nvjpegJpegStateDestroy(ctx.hybrid_state) != NVJPEG_STATUS_SUCCESS) {
        ok = false;
    }
    if (ctx.hardware && nvjpegDestroy(ctx.hardware) != NVJPEG_STATUS_SUCCESS) {
        ok = false;
    }
    if (ctx.hybrid && nvjpegDestroy(ctx.hybrid) != NVJPEG_STATUS_SUCCESS) {
        ok = false;
    }
    return ok;
}

H200Status launch_status() {
    return cudaGetLastError() == cudaSuccess ? H200_OK : H200_ERR_CUDA;
}

bool open_decoder(NvjpegDeviceContext& ctx, bool hardware) {
    auto& handle = hardware ? ctx.hardware : ctx.hybrid;
    const auto backend = hardware ? NVJPEG_BACKEND_HARDWARE : NVJPEG_BACKEND_HYBRID;
    if (nvjpegCreateEx(backend, &ctx.dev_alloc, &ctx.pin_alloc, NVJPEG_FLAGS_DEFAULT, &handle) != NVJPEG_STATUS_SUCCESS) {
        handle = nullptr;
    }
    return handle != nullptr;
}

bool prepare_decoder(nvjpegHandle_t handle, nvjpegJpegState_t& state) {
    if (!state && nvjpegJpegStateCreate(handle, &state) != NVJPEG_STATUS_SUCCESS) state = nullptr;
    return state != nullptr;
}

H200Status create_context(NvjpegDeviceContext& ctx, size_t count) {
    if (!open_decoder(ctx, true) && !open_decoder(ctx, false)) return H200_ERR_CUDA;
    nvjpegHandle_t stream_handle = ctx.hardware ? ctx.hardware : ctx.hybrid;
    for (size_t i = 0; i < count && i < kMaxHwBatch; ++i) {
        if (nvjpegJpegStreamCreate(stream_handle, &ctx.streams[i]) != NVJPEG_STATUS_SUCCESS) {
            ctx.streams[i] = nullptr;
            return H200_ERR_CUDA;
        }
    }
    return H200_OK;
}

H200Status prepare_and_classify(
    nvjpegHandle_t parse_handle, nvjpegHandle_t hw_handle, nvjpegJpegStream_t jpeg_stream,
    const H200JpegView& image, H200ImageView& output,
    nvjpegImage_t& destination, bool& use_hardware
) {
    use_hardware = false;
    if (nvjpegJpegStreamParseHeader(
            parse_handle, image.data, image.bytes, jpeg_stream) != NVJPEG_STATUS_SUCCESS) {
        return H200_ERR_INVALID;
    }
    unsigned int components = 0u;
    if (nvjpegJpegStreamGetComponentsNum(jpeg_stream, &components) != NVJPEG_STATUS_SUCCESS ||
        components != 3u) {
        return H200_ERR_INVALID;
    }
    unsigned int width = 0u;
    unsigned int height = 0u;
    if (nvjpegJpegStreamGetComponentDimensions(
            jpeg_stream, 0u, &width, &height) != NVJPEG_STATUS_SUCCESS ||
        width == 0u || height == 0u ||
        (image.width != 0u && image.width != width) ||
        (image.height != 0u && image.height != height)) {
        return H200_ERR_INVALID;
    }
    const size_t pitch = static_cast<size_t>(width) * 3u;
    if (pitch > UINT32_MAX || !output.rgb ||
        (output.stride != 0u && output.stride < pitch)) {
        return H200_ERR_INVALID;
    }
    output.width = width;
    output.height = height;
    output.stride = output.stride == 0u ? static_cast<uint32_t>(pitch) : output.stride;
    output.used_hardware = 0;
    destination.channel[0] = output.rgb;
    destination.pitch[0] = output.stride;
    if (hw_handle != nullptr) {
        int unsupported = 1;
        if (nvjpegDecodeBatchedSupported(hw_handle, jpeg_stream, &unsupported) ==
                NVJPEG_STATUS_SUCCESS && unsupported == 0) {
            use_hardware = true;
        }
    }
    return H200_OK;
}

H200Status decode_group(
    nvjpegHandle_t handle, nvjpegJpegState_t state, int& init_count,
    const unsigned char* const* data, const size_t* lengths,
    nvjpegImage_t* destinations, int count, cudaStream_t active
) {
    if (init_count != count) {
        if (nvjpegDecodeBatchedInitialize(
                handle, state, count, 1, NVJPEG_OUTPUT_RGBI) != NVJPEG_STATUS_SUCCESS) {
            init_count = 0;
            return H200_ERR_CUDA;
        }
        init_count = count;
    }
    if (nvjpegDecodeBatched(
            handle, state, data, lengths, destinations, active) != NVJPEG_STATUS_SUCCESS) {
        init_count = 0;
        return H200_ERR_CUDA;
    }
    return launch_status();
}

H200Status decode_batch(
    NvjpegDeviceContext& ctx, const H200JpegView* images, size_t count,
    H200ImageView* outputs, cudaStream_t active
) {
    H200Status status = create_context(ctx, count);
    if (status != H200_OK) {
        return status;
    }
    nvjpegHandle_t parse_handle = ctx.hardware ? ctx.hardware : ctx.hybrid;
    nvjpegHandle_t hardware = ctx.hardware;

    for (size_t offset = 0; offset < count; offset += kMaxHwBatch) {
        if (offset > 0 && cudaStreamSynchronize(active) != cudaSuccess) {
            return H200_ERR_CUDA;
        }
        const size_t chunk = (count - offset) < kMaxHwBatch ? (count - offset) : kMaxHwBatch;
        const unsigned char* hw_data[kMaxHwBatch] = {};
        const unsigned char* hyb_data[kMaxHwBatch] = {};
        size_t hw_lengths[kMaxHwBatch] = {};
        size_t hyb_lengths[kMaxHwBatch] = {};
        nvjpegImage_t hw_dst[kMaxHwBatch] = {};
        nvjpegImage_t hyb_dst[kMaxHwBatch] = {};
        size_t hw_indices[kMaxHwBatch] = {};
        int hw_count = 0;
        int hyb_count = 0;

        for (size_t i = 0; i < chunk; ++i) {
            nvjpegImage_t dst = {};
            bool use_hw = false;
            status = prepare_and_classify(
                parse_handle, hardware, ctx.streams[i],
                images[offset + i], outputs[offset + i], dst, use_hw);
            if (status != H200_OK) {
                return status;
            }
            if (use_hw && !prepare_decoder(hardware, ctx.hardware_state)) {
                hardware = nullptr;
                use_hw = false;
            }
            if (use_hw) {
                const int slot = hw_count++;
                hw_data[slot] = images[offset + i].data;
                hw_lengths[slot] = images[offset + i].bytes;
                hw_dst[slot] = dst;
                hw_indices[slot] = offset + i;
            } else {
                const int slot = hyb_count++;
                hyb_data[slot] = images[offset + i].data;
                hyb_lengths[slot] = images[offset + i].bytes;
                hyb_dst[slot] = dst;
            }
        }
        if (hw_count > 0) {
            status = decode_group(
                ctx.hardware, ctx.hardware_state, ctx.hw_batch_init,
                hw_data, hw_lengths, hw_dst, hw_count, active);
            if (status != H200_OK) {
                return status;
            }
            for (int i = 0; i < hw_count; ++i) {
                outputs[hw_indices[i]].used_hardware = 1;
            }
        }
        if (hyb_count > 0) {
            if ((!ctx.hybrid && !open_decoder(ctx, false)) ||
                !prepare_decoder(ctx.hybrid, ctx.hybrid_state)) return H200_ERR_CUDA;
            status = decode_group(
                ctx.hybrid, ctx.hybrid_state, ctx.hyb_batch_init,
                hyb_data, hyb_lengths, hyb_dst, hyb_count, active);
            if (status != H200_OK) {
                return status;
            }
        }
    }
    return H200_OK;
}

__device__ __forceinline__ float norm_channel(float value, int channel) {
    const float mean = channel == 0 ? 0.48145466f : (channel == 1 ? 0.45782750f : 0.40821073f);
    const float stddev = channel == 0 ? 0.26862954f : (channel == 1 ? 0.26130258f : 0.27577711f);
    return (value / 255.0f - mean) / stddev;
}

struct CubicWeights {
    float a, b, c, d;
};

__device__ __forceinline__ CubicWeights cubic_weights(float x) {
    constexpr float k = -0.75f;
    const float t = x + 1.0f;
    const float u = 1.0f - x;
    const float a = ((k * t - 5.0f * k) * t + 8.0f * k) * t - 4.0f * k;
    const float b = ((k + 2.0f) * x - (k + 3.0f)) * x * x + 1.0f;
    const float c = ((k + 2.0f) * u - (k + 3.0f)) * u * u + 1.0f;
    return {a, b, c, 1.0f - a - b - c};
}

__device__ __forceinline__ int edge_index(int index, int size) {
    return index < 0 ? 0 : (index < size ? index : size - 1);
}

__device__ __forceinline__ float cubic_row(
    const uint8_t* input, size_t input_stride, int x, int y0, int width, CubicWeights weights
) {
    const uint8_t* row = input + static_cast<size_t>(y0) * input_stride;
    return weights.a * row[static_cast<size_t>(edge_index(x - 1, width)) * 3u] +
           weights.b * row[static_cast<size_t>(edge_index(x, width)) * 3u] +
           weights.c * row[static_cast<size_t>(edge_index(x + 1, width)) * 3u] +
           weights.d * row[static_cast<size_t>(edge_index(x + 2, width)) * 3u];
}

__device__ __forceinline__ float sample_bicubic(
    const uint8_t* input, int width, int height, size_t input_stride,
    int x, int y, int channel, double scale_x, double scale_y
) {
    const float sx = static_cast<float>((x + 0.5) * scale_x - 0.5);
    const float sy = static_cast<float>((y + 0.5) * scale_y - 0.5);
    const int ix = static_cast<int>(floorf(sx));
    const int iy = static_cast<int>(floorf(sy));
    const CubicWeights wx = cubic_weights(sx - static_cast<float>(ix));
    const CubicWeights wy = cubic_weights(sy - static_cast<float>(iy));
    const uint8_t* plane = input + channel;
    const float value =
        wy.a * cubic_row(plane, input_stride, ix, edge_index(iy - 1, height), width, wx) +
        wy.b * cubic_row(plane, input_stride, ix, edge_index(iy, height), width, wx) +
        wy.c * cubic_row(plane, input_stride, ix, edge_index(iy + 1, height), width, wx) +
        wy.d * cubic_row(plane, input_stride, ix, edge_index(iy + 2, height), width, wx);
    return norm_channel(value, channel);
}

constexpr bool valid_rgb_input(int width, int height, size_t stride) {
    constexpr int max_dimension = INT32_MAX - 64;
    if (width <= 0 || height <= 0 || width > max_dimension || height > max_dimension) return false;
    const size_t row = static_cast<size_t>(width) * 3u;
    return stride >= row && (height == 1 || stride <= (SIZE_MAX - row) / (height - 1u));
}

__global__ void cubic_patchify_kernel(
    const uint8_t* input, int width, int height, size_t input_stride,
    __nv_bfloat16* output, int output_width, int output_height, int patch,
    int direct, int out_aligned4
) {
    const int patch_x = static_cast<int>(blockIdx.x);
    const int patch_y = static_cast<int>(blockIdx.y);
    const int channel = static_cast<int>(blockIdx.z);
    const int patches_x = static_cast<int>(gridDim.x);
    const int patch_area = patch * patch;
    const size_t base_out =
        (static_cast<size_t>(patch_y) * patches_x + patch_x) * (3u * patch_area) +
        static_cast<size_t>(channel) * patch_area;
    const int x_base = patch_x * patch;
    const int y_base = patch_y * patch;
    const double scale_x = static_cast<double>(width) / output_width;
    const double scale_y = static_cast<double>(height) / output_height;

    if ((patch & 1) == 0 && out_aligned4) {
        const int half_patch = patch >> 1;
        const int pair_count = patch * half_patch;
        for (int idx = static_cast<int>(threadIdx.x); idx < pair_count; idx += blockDim.x) {
            const int wy = idx / half_patch;
            const int wx = (idx - wy * half_patch) * 2;
            const int x = x_base + wx;
            const int y = y_base + wy;
            float v0;
            float v1;
            if (direct) {
                const size_t row_off = static_cast<size_t>(y) * input_stride + static_cast<size_t>(x) * 3u + channel;
                v0 = norm_channel(input[row_off], channel);
                v1 = norm_channel(input[row_off + 3], channel);
            } else {
                v0 = sample_bicubic(input, width, height, input_stride,
                                     x, y, channel, scale_x, scale_y);
                v1 = sample_bicubic(input, width, height, input_stride,
                                     x + 1, y, channel, scale_x, scale_y);
            }
            *reinterpret_cast<__nv_bfloat162*>(output + base_out + wy * patch + wx) =
                h200_f32x2_to_bf16x2(v0, v1);
        }
        return;
    }

    for (int idx = static_cast<int>(threadIdx.x); idx < patch_area; idx += blockDim.x) {
        const int wy = idx / patch;
        const int wx = idx - wy * patch;
        const int x = x_base + wx;
        const int y = y_base + wy;
        const float val = direct
            ? norm_channel(input[static_cast<size_t>(y) * input_stride + static_cast<size_t>(x) * 3u + channel], channel)
            : sample_bicubic(input, width, height, input_stride,
                              x, y, channel, scale_x, scale_y);
        output[base_out + idx] = __float2bfloat16_rn(val);
    }
}

}

extern "C" H200Status h200_nvjpeg_decode_batch(
    const H200JpegView* images, size_t count, H200ImageView* outputs, void* stream
) {
    if (!images || !outputs || count == 0 || count > SIZE_MAX / sizeof(*images) ||
        count > SIZE_MAX / sizeof(*outputs)) {
        return H200_ERR_INVALID;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!images[i].data || images[i].bytes == 0 || !outputs[i].rgb) {
            return H200_ERR_INVALID;
        }
        outputs[i].used_hardware = 0;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return H200_ERR_CUDA;
    }
    std::lock_guard<std::mutex> lock(alloc_pool().decode_mutex);
    const cudaStream_t active = static_cast<cudaStream_t>(stream);
    NvjpegDeviceContext ctx;
    const H200Status result = decode_batch(ctx, images, count, outputs, active);
    const bool drained = cudaStreamSynchronize(active) == cudaSuccess;
    const bool closed = close_context(ctx);
    return scrub_pool(device, active, drained, closed) ? result : H200_ERR_CUDA;
}

extern "C" H200Status h200_bilinear_patchify(
    const uint8_t* input, int width, int height, size_t input_stride,
    uint16_t* output, int output_width, int output_height, int patch, void* stream
) {
    if (!input || !output || !valid_rgb_input(width, height, input_stride) || output_width <= 0 ||
        output_height <= 0 || patch <= 0 || output_width % patch != 0 || output_height % patch != 0) {
        return H200_ERR_INVALID;
    }
    const size_t values = static_cast<size_t>(output_width) * output_height * 3u;
    if (values > static_cast<size_t>(INT32_MAX)) {
        return H200_ERR_INVALID;
    }
    const int patches_x = output_width / patch;
    const int patches_y = output_height / patch;
    if (patches_x > 65535 || patches_y > 65535) {
        return H200_ERR_UNSUPPORTED;
    }
    const int direct = (width == output_width && height == output_height) ? 1 : 0;
    const int out_aligned4 = (reinterpret_cast<uintptr_t>(output) & 3u) == 0u ? 1 : 0;
    const int area = ((patch & 1) == 0 && out_aligned4) ? (patch * (patch >> 1)) : (patch * patch);
    const int threads = area <= 32 ? 32 : (area <= 64 ? 64 : (area <= 128 ? 128 : 256));
    const dim3 grid(static_cast<unsigned int>(patches_x), static_cast<unsigned int>(patches_y), 3u);
    cubic_patchify_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        input, width, height, input_stride, reinterpret_cast<__nv_bfloat16*>(output),
        output_width, output_height, patch, direct, out_aligned4);
    return launch_status();
}
