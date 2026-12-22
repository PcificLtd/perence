#include "h200_engine_api.h"
#include <cuda.h>

#if !defined(CUDA_VERSION) || CUDA_VERSION < 12040
#error Hopper runtime requires CUDA 12.4 or newer
#endif

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace {

H200Status cuda_status(cudaError_t status) {
    return status == cudaSuccess ? H200_OK : H200_ERR_CUDA;
}

H200Status driver_status(CUresult status) {
    return status == CUDA_SUCCESS ? H200_OK : H200_ERR_CUDA;
}

#if defined(__linux__)
std::mutex nvml_mutex;

struct NvmlAttributes {
    uint32_t multiprocessor_count;
    uint32_t shared_copy_count;
    uint32_t shared_decoder_count;
    uint32_t shared_encoder_count;
    uint32_t shared_jpeg_count;
    uint32_t shared_ofa_count;
    uint32_t gpu_instance_slice_count;
    uint32_t compute_instance_slice_count;
    unsigned long long memory_size_mb;
};

struct NvmlPciInfo {
    char busIdLegacy[16];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pciDeviceId;
    unsigned int pciSubSystemId;
    char busId[32];
};

static_assert(sizeof(NvmlPciInfo) == 68, "nvmlPciInfo ABI mismatch");

bool same_pci_device(const char *bus_id, const NvmlPciInfo &information) {
    unsigned int domain = 0;
    unsigned int bus = 0;
    unsigned int device = 0;
    unsigned int function = 0;
    return std::sscanf(bus_id, "%x:%x:%x.%x", &domain, &bus, &device, &function) == 4 &&
        domain == information.domain && bus == information.bus &&
        device == information.device && function == 0;
}

bool is_nvswitch_pci(const NvmlPciInfo &information) {
    char path[96] = {};
    std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.0/class",
                  information.domain, information.bus, information.device);
    FILE *class_file = std::fopen(path, "r");
    if (!class_file) {
        return false;
    }
    unsigned int pci_class = 0;
    const int class_read = std::fscanf(class_file, "%x", &pci_class);
    std::fclose(class_file);
    if (class_read != 1 || (pci_class >> 8u) != 0x0680u) {
        return false;
    }
    std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.0/vendor",
                  information.domain, information.bus, information.device);
    FILE *vendor_file = std::fopen(path, "r");
    if (!vendor_file) {
        return false;
    }
    unsigned int vendor = 0;
    const int vendor_read = std::fscanf(vendor_file, "%x", &vendor);
    std::fclose(vendor_file);
    return vendor_read == 1 && vendor == 0x10deu;
}

template <typename T>
T nvml_symbol(void *library, const char *name) {
    return reinterpret_cast<T>(dlsym(library, name));
}

bool has_active_nvswitch_link(
    void *device_handle,
    int (*link_state)(void *, unsigned int, unsigned int *),
    int (*remote_info)(void *, unsigned int, NvmlPciInfo *),
    int (*remote_type)(void *, unsigned int, unsigned int *),
    int (*link_capability)(void *, unsigned int, unsigned int, unsigned int *)) {
    for (unsigned int link = 0; link < 36; ++link) {
        unsigned int active = 0;
        if (link_state(device_handle, link, &active) != 0 || active == 0) {
            continue;
        }
        bool is_switch = false;
        if (remote_type) {
            unsigned int dev_type = 0;
            if (remote_type(device_handle, link, &dev_type) == 0 && dev_type == 1u) {
                is_switch = true;
            }
        }
        if (!is_switch) {
            NvmlPciInfo information = {};
            if (remote_info(device_handle, link, &information) == 0 &&
                is_nvswitch_pci(information)) {
                is_switch = true;
            }
        }
        if (!is_switch) {
            continue;
        }
        if (link_capability) {
            unsigned int p2p_supported = 0;
            if (link_capability(device_handle, link, 0u, &p2p_supported) == 0 &&
                p2p_supported == 0u) {
                continue;
            }
        }
        return true;
    }
    return false;
}
#endif

void query_nvml(int device, H200DeviceInfo *out) {
#if defined(__linux__)
    char bus_id[32] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device) != cudaSuccess) {
        return;
    }
    std::lock_guard<std::mutex> lock(nvml_mutex);
    void *library = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!library) {
        return;
    }
    using Init = int (*)();
    using Shutdown = int (*)();
    using Handle = int (*)(const char *, void **);
    using Power = int (*)(void *, uint32_t *);
    using Attributes = int (*)(void *, NvmlAttributes *);
    Init initialize = nvml_symbol<Init>(library, "nvmlInit_v2");
    if (!initialize) initialize = nvml_symbol<Init>(library, "nvmlInit");
    Shutdown shutdown = nvml_symbol<Shutdown>(library, "nvmlShutdown");
    Handle handle_by_bus = nvml_symbol<Handle>(library, "nvmlDeviceGetHandleByPciBusId_v2");
    if (!handle_by_bus) handle_by_bus = nvml_symbol<Handle>(library, "nvmlDeviceGetHandleByPciBusId");
    Power power = nvml_symbol<Power>(library, "nvmlDeviceGetPowerUsage");
    Attributes attributes = nvml_symbol<Attributes>(library, "nvmlDeviceGetAttributes_v2");
    if (!attributes) attributes = nvml_symbol<Attributes>(library, "nvmlDeviceGetAttributes");
    if (initialize && shutdown && handle_by_bus && power && initialize() == 0) {
        void *nvml_device = nullptr;
        if (handle_by_bus(bus_id, &nvml_device) == 0) {
            uint32_t milliwatts = 0;
            if (power(nvml_device, &milliwatts) == 0) {
                out->nvml_power_mw = milliwatts;
                out->nvml_power_valid = 1;
            }
            if (attributes) {
                NvmlAttributes value = {};
                if (attributes(nvml_device, &value) == 0) {
                    out->jpeg_engine_count = value.shared_jpeg_count;
                }
            }
        }
        shutdown();
    }
    dlclose(library);
#else
    (void)device;
    (void)out;
#endif
}

uint32_t query_green_granularity(CUdevice device, const cudaDeviceProp &properties) {
    uint32_t granularity = 0;
    CUdevResource input = {};
    CUdevResource remaining = {};
    if (cuDeviceGetDevResource(device, &input, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
        properties.multiProcessorCount > 0) {
        std::vector<CUdevResource> groups(properties.multiProcessorCount);
        unsigned int count = static_cast<unsigned int>(groups.size());
        if (cuDevSmResourceSplitByCount(
                groups.data(), &count, &input, &remaining, 0, 1) == CUDA_SUCCESS && count > 0) {
            granularity = groups[0].sm.smCount;
        }
    }
    if (granularity == 0 && properties.major >= 9) {
        granularity = 8;
    }
    return granularity;
}

H200Status set_device(int device) {
    return cuda_status(cudaSetDevice(device));
}

}

extern "C" H200Status h200_query_device_info(int device, H200DeviceInfo *out) {
    if (!out || device < 0) {
        return H200_ERR_INVALID;
    }
    std::memset(out, 0, sizeof(*out));
    int count = 0;
    H200Status status = cuda_status(cudaGetDeviceCount(&count));
    if (status != H200_OK) {
        return status;
    }
    if (device >= count) {
        return H200_ERR_INVALID;
    }
    status = set_device(device);
    cudaDeviceProp properties = {};
    if (status == H200_OK) status = cuda_status(cudaGetDeviceProperties(&properties, device));
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (status == H200_OK) status = cuda_status(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (status != H200_OK) {
        return status;
    }
    status = driver_status(cuInit(0));
    CUdevice driver_device = 0;
    if (status == H200_OK) status = driver_status(cuDeviceGet(&driver_device, device));
    if (status != H200_OK) {
        return status;
    }
    std::strncpy(out->name, properties.name, sizeof(out->name) - 1);
    out->compute_major = static_cast<uint32_t>(properties.major);
    out->compute_minor = static_cast<uint32_t>(properties.minor);
    out->sm_count = static_cast<uint32_t>(properties.multiProcessorCount);
    out->total_memory_bytes = total_bytes;
    out->free_memory_bytes = free_bytes;
    out->physical_l2_bytes = properties.l2CacheSize;
    int persisting = 0;
    if (cuDeviceGetAttribute(&persisting, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
                             driver_device) == CUDA_SUCCESS && persisting > 0) {
        out->persisting_l2_max = static_cast<uint64_t>(persisting);
    }
    int access_policy = 0;
    if (cudaDeviceGetAttribute(&access_policy, cudaDevAttrMaxAccessPolicyWindowSize,
                               device) == cudaSuccess && access_policy > 0) {
        out->access_policy_max_window_bytes = static_cast<uint64_t>(access_policy);
    }
    size_t persisting_limit = 0;
    if (cudaDeviceGetLimit(&persisting_limit, cudaLimitPersistingL2CacheSize) == cudaSuccess) {
        out->persisting_l2_limit_bytes = persisting_limit;
    }
    out->green_ctx_sm_granularity = query_green_granularity(driver_device, properties);
    int multicast = 0;
    if (cuDeviceGetAttribute(&multicast, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
                             driver_device) == CUDA_SUCCESS) {
        out->nvlink_multicast_capable = multicast != 0 ? 1 : 0;
    }
    for (int peer = 0; peer < count; ++peer) {
        if (peer == device) {
            continue;
        }
        int nvlink_accessible = 0;
        if (h200_query_nvlink_peer(device, peer, &nvlink_accessible) == H200_OK &&
            nvlink_accessible != 0) {
            out->nvlink_peer_access = 1;
            break;
        }
    }
    query_nvml(device, out);
    return H200_OK;
}

extern "C" H200Status h200_query_nvlink_peer(int device, int peer, int *can_access) {
    if (!can_access || device < 0 || peer < 0 || device == peer) {
        return H200_ERR_INVALID;
    }
    *can_access = 0;
    int forward = 0;
    int reverse = 0;
    H200Status status = cuda_status(
        cudaDeviceCanAccessPeer(&forward, device, peer));
    if (status == H200_OK) {
        status = cuda_status(
            cudaDeviceCanAccessPeer(&reverse, peer, device));
    }
    if (status != H200_OK || !forward || !reverse) {
        return status;
    }
#if defined(__linux__)
    char local_bus[32] = {};
    char peer_bus[32] = {};
    if (cudaDeviceGetPCIBusId(local_bus, sizeof(local_bus), device) != cudaSuccess ||
        cudaDeviceGetPCIBusId(peer_bus, sizeof(peer_bus), peer) != cudaSuccess) {
        return H200_ERR_CUDA;
    }
    std::lock_guard<std::mutex> lock(nvml_mutex);
    void *library = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!library) {
        return H200_ERR_UNSUPPORTED;
    }
    using Init = int (*)();
    using Shutdown = int (*)();
    using Handle = int (*)(const char *, void **);
    using NvlinkState = int (*)(void *, unsigned int, unsigned int *);
    using NvlinkRemote = int (*)(void *, unsigned int, NvmlPciInfo *);
    using NvlinkRemoteType = int (*)(void *, unsigned int, unsigned int *);
    using NvlinkCap = int (*)(void *, unsigned int, unsigned int, unsigned int *);
    Init initialize = nvml_symbol<Init>(library, "nvmlInit_v2");
    if (!initialize) initialize = nvml_symbol<Init>(library, "nvmlInit");
    Shutdown shutdown = nvml_symbol<Shutdown>(library, "nvmlShutdown");
    Handle handle_by_bus = nvml_symbol<Handle>(library, "nvmlDeviceGetHandleByPciBusId_v2");
    if (!handle_by_bus) {
        handle_by_bus = nvml_symbol<Handle>(library, "nvmlDeviceGetHandleByPciBusId");
    }
    NvlinkState link_state = nvml_symbol<NvlinkState>(library, "nvmlDeviceGetNvLinkState");
    NvlinkRemote remote_info = nvml_symbol<NvlinkRemote>(
        library, "nvmlDeviceGetNvLinkRemotePciInfo_v2");
    if (!remote_info) {
        remote_info = nvml_symbol<NvlinkRemote>(
            library, "nvmlDeviceGetNvLinkRemotePciInfo");
    }
    NvlinkRemoteType remote_type = nvml_symbol<NvlinkRemoteType>(
        library, "nvmlDeviceGetNvLinkRemoteDeviceType");
    NvlinkCap link_capability = nvml_symbol<NvlinkCap>(
        library, "nvmlDeviceGetNvLinkCapability");
    if (!initialize || !shutdown || !handle_by_bus || !link_state || !remote_info) {
        dlclose(library);
        return H200_ERR_UNSUPPORTED;
    }
    if (initialize() != 0) {
        dlclose(library);
        return H200_ERR_CUDA;
    }
    void *local = nullptr;
    void *remote = nullptr;
    if (handle_by_bus(local_bus, &local) != 0 || !local ||
        handle_by_bus(peer_bus, &remote) != 0 || !remote) {
        shutdown();
        dlclose(library);
        return H200_ERR_CUDA;
    }
    for (unsigned int link = 0; link < 36; ++link) {
        unsigned int active = 0;
        if (link_state(local, link, &active) != 0 || active == 0) {
            continue;
        }
        NvmlPciInfo information = {};
        if (remote_info(local, link, &information) == 0 &&
            same_pci_device(peer_bus, information)) {
            if (!link_capability) {
                *can_access = 1;
                break;
            }
            unsigned int p2p_supported = 0;
            if (link_capability(local, link, 0u, &p2p_supported) != 0 || p2p_supported != 0u) {
                *can_access = 1;
                break;
            }
        }
    }
    if (*can_access == 0 &&
        has_active_nvswitch_link(local, link_state, remote_info, remote_type, link_capability) &&
        has_active_nvswitch_link(remote, link_state, remote_info, remote_type, link_capability)) {
        *can_access = 1;
    }
    shutdown();
    dlclose(library);
    return H200_OK;
#else
    return H200_ERR_UNSUPPORTED;
#endif
}

extern "C" H200Status h200_ipc_export(const void *ptr, H200IpcHandle *out) {
    if (!ptr || !out) {
        return H200_ERR_INVALID;
    }
    cudaIpcMemHandle_t native = {};
    H200Status status = cuda_status(cudaIpcGetMemHandle(&native, const_cast<void *>(ptr)));
    if (status == H200_OK) {
        static_assert(sizeof(native) == sizeof(out->bytes), "IPC handle size mismatch");
        std::memcpy(out->bytes, &native, sizeof(native));
    }
    return status;
}

extern "C" H200Status h200_ipc_open(const H200IpcHandle *handle, void **ptr) {
    if (!handle || !ptr) {
        return H200_ERR_INVALID;
    }
    *ptr = nullptr;
    cudaIpcMemHandle_t native = {};
    std::memcpy(&native, handle->bytes, sizeof(native));
    H200Status status = cuda_status(cudaIpcOpenMemHandle(
        ptr, native, cudaIpcMemLazyEnablePeerAccess));
    if (status != H200_OK || !*ptr) {
        return status;
    }
    int current_device = -1;
    if (cudaGetDevice(&current_device) == cudaSuccess && current_device >= 0) {
        cudaPointerAttributes attrs = {};
        if (cudaPointerGetAttributes(&attrs, *ptr) == cudaSuccess &&
            attrs.device >= 0 && attrs.device != current_device) {
            int can_access = 0;
            cudaError_t query = cudaDeviceCanAccessPeer(&can_access, current_device, attrs.device);
            if (query != cudaSuccess || !can_access) {
                (void)cudaIpcCloseMemHandle(*ptr);
                *ptr = nullptr;
                return query != cudaSuccess ? cuda_status(query) : H200_ERR_UNSUPPORTED;
            }
            cudaError_t enable = cudaDeviceEnablePeerAccess(attrs.device, 0);
            if (enable == cudaErrorPeerAccessAlreadyEnabled) {
                (void)cudaGetLastError();
            } else if (enable != cudaSuccess) {
                (void)cudaIpcCloseMemHandle(*ptr);
                *ptr = nullptr;
                return cuda_status(enable);
            }
        }
    }
    return H200_OK;
}
