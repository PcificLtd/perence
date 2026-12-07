// ============================================================================
// Cache & Memory Transfer Kernels (Blackwell sm_120a / sm_121)
//
// 1. kv_fp8_scatter_gather_all_layers_sm120:
//    Replaces up to 57,862 tiny cuMemcpyDtoDAsync_v2 calls in
//    copy_prefill_state_to_slot / copy_slot_state_to_single_stream with a
//    single vectorized 128-bit GPU launch across all 10 full-attention layers.
// 2. ssm_conv_copy_all_layers_sm120:
//    Replaces 61 SSM/conv/PLE cuMemcpyDtoDAsync_v2 calls with 1 launch.
// 3. qsa_pooled_k_f32_to_bf16_sm120 / qsa_pooled_k_bf16_to_f32_sm120:
//    Packs/unpacks compact BF16 QSA indexer pooled-K cache (640 B/tok) for
//    snapshot/prefix persistence without dense O(N^2) fallback on restore.
// 4. copy_mapped_slices_sm120:
//    Scatters N packed control slices from one zero-copy PinnedMappedBuffer
//    (CU_MEMHOSTALLOC_DEVICEMAP) into device buffers in 1 GPU launch,
//    eliminating 20+ pageable cuMemcpyHtoDAsync_v2 stalls per decode step.
// ============================================================================

extern "C" __global__ void kv_fp8_scatter_gather_all_layers_sm120(
    const uint64_t* __restrict__ contig_k_ptrs,
    const uint64_t* __restrict__ contig_v_ptrs,
    const uint64_t* __restrict__ contig_ks_ptrs,
    const uint64_t* __restrict__ contig_vs_ptrs,
    const uint64_t* __restrict__ paged_k_ptrs,
    const uint64_t* __restrict__ paged_v_ptrs,
    const uint64_t* __restrict__ paged_ks_ptrs,
    const uint64_t* __restrict__ paged_vs_ptrs,
    const uint32_t* __restrict__ copy_descs,
    int num_descs,
    int direction
) {
    const int desc_idx = (int)blockIdx.x;
    const int layer = (int)blockIdx.y;
    if (desc_idx >= num_descs) return;

    const uint32_t src_row_base = copy_descs[desc_idx * 4 + 0];
    const uint32_t dst_row_base = copy_descs[desc_idx * 4 + 1];
    const uint32_t rows = copy_descs[desc_idx * 4 + 2];

    uint8_t* ck = (uint8_t*)contig_k_ptrs[layer];
    uint8_t* cv = (uint8_t*)contig_v_ptrs[layer];
    uint8_t* cks = (uint8_t*)contig_ks_ptrs[layer];
    uint8_t* cvs = (uint8_t*)contig_vs_ptrs[layer];

    uint8_t* pk = (uint8_t*)paged_k_ptrs[layer];
    uint8_t* pv = (uint8_t*)paged_v_ptrs[layer];
    uint8_t* pks = (uint8_t*)paged_ks_ptrs[layer];
    uint8_t* pvs = (uint8_t*)paged_vs_ptrs[layer];

    // 256 threads = 16 rows x 16 lanes. Each KV row is 2 * 256 = 512 bytes = 32 uint4s.
    // Each scale row is 2 * 4 = 8 bytes = 1 uint2.
    const uint32_t row_in_tile = threadIdx.x >> 4;
    const uint32_t lane = threadIdx.x & 15u;

    for (uint32_t r_base = 0; r_base < rows; r_base += 16u) {
        const uint32_t r = r_base + row_in_tile;
        if (r >= rows) continue;

        const uint64_t crow = (uint64_t)(src_row_base + r);
        const uint64_t prow = (uint64_t)(dst_row_base + r);

        const uint4* src_k = (const uint4*)((direction == 0 ? ck : pk) + (direction == 0 ? crow : prow) * 512ull);
        uint4* dst_k = (uint4*)((direction == 0 ? pk : ck) + (direction == 0 ? prow : crow) * 512ull);
        const uint4* src_v = (const uint4*)((direction == 0 ? cv : pv) + (direction == 0 ? crow : prow) * 512ull);
        uint4* dst_v = (uint4*)((direction == 0 ? pv : cv) + (direction == 0 ? prow : crow) * 512ull);

        dst_k[lane] = src_k[lane];
        dst_k[lane + 16u] = src_k[lane + 16u];
        dst_v[lane] = src_v[lane];
        dst_v[lane + 16u] = src_v[lane + 16u];

        if (lane == 0u) {
            const uint2* src_ks = (const uint2*)((direction == 0 ? cks : pks) + (direction == 0 ? crow : prow) * 8ull);
            uint2* dst_ks = (uint2*)((direction == 0 ? pks : cks) + (direction == 0 ? prow : crow) * 8ull);
            const uint2* src_vs = (const uint2*)((direction == 0 ? cvs : pvs) + (direction == 0 ? crow : prow) * 8ull);
            uint2* dst_vs = (uint2*)((direction == 0 ? pvs : cvs) + (direction == 0 ? prow : crow) * 8ull);
            *dst_ks = *src_ks;
            *dst_vs = *src_vs;
        }
    }
}

extern "C" __global__ void ssm_conv_copy_all_layers_sm120(
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst_ptrs,
    const uint32_t* __restrict__ byte_lens,
    int num_regions,
    int blocks_per_region
) {
    const int region = (int)blockIdx.x / blocks_per_region;
    const int sub = (int)blockIdx.x % blocks_per_region;
    if (region >= num_regions) return;

    const uint32_t nbytes = byte_lens[region];
    const uint32_t nvec = nbytes >> 4;
    const uint4* src = (const uint4*)src_ptrs[region];
    uint4* dst = (uint4*)dst_ptrs[region];

    const uint32_t stride = (uint32_t)(blocks_per_region * blockDim.x);
    for (uint32_t i = (uint32_t)(sub * blockDim.x + threadIdx.x); i < nvec; i += stride) {
        dst[i] = src[i];
    }
}

extern "C" __global__ void qsa_pooled_k_f32_to_bf16_sm120(
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int num_layers,
    int src_layer_stride_blocks,
    int valid_blocks
) {
    const int layer = (int)blockIdx.y;
    if (layer >= num_layers) return;

    const uint64_t total_elems = (uint64_t)valid_blocks * 128ull;
    const float* src_layer = src_f32 + (uint64_t)layer * (uint64_t)src_layer_stride_blocks * 128ull;
    uint16_t* dst_layer = dst_bf16 + (uint64_t)layer * total_elems;

    const uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = idx; i < total_elems; i += stride) {
        __nv_bfloat16 bf = __float2bfloat16_rn(src_layer[i]);
        dst_layer[i] = *reinterpret_cast<const uint16_t*>(&bf);
    }
}

extern "C" __global__ void qsa_pooled_k_bf16_to_f32_sm120(
    const uint16_t* __restrict__ src_bf16,
    float* __restrict__ dst_f32,
    int num_layers,
    int dst_layer_stride_blocks,
    int valid_blocks
) {
    const int layer = (int)blockIdx.y;
    if (layer >= num_layers) return;

    const uint64_t total_elems = (uint64_t)valid_blocks * 128ull;
    const uint16_t* src_layer = src_bf16 + (uint64_t)layer * total_elems;
    float* dst_layer = dst_f32 + (uint64_t)layer * (uint64_t)dst_layer_stride_blocks * 128ull;

    const uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = idx; i < total_elems; i += stride) {
        uint16_t bits = src_layer[i];
        __nv_bfloat16 bf = *reinterpret_cast<const __nv_bfloat16*>(&bits);
        dst_layer[i] = __bfloat162float(bf);
    }
}

extern "C" __global__ void copy_mapped_slices_sm120(
    const uint8_t* __restrict__ mapped_base,
    const uint64_t* __restrict__ dst_ptrs,
    const uint32_t* __restrict__ src_offs,
    const uint32_t* __restrict__ byte_lens,
    int num_slices
) {
    const int slice_idx = (int)blockIdx.x;
    if (slice_idx >= num_slices) return;

    const uint8_t* src = mapped_base + (uint64_t)src_offs[slice_idx];
    uint8_t* dst = (uint8_t*)dst_ptrs[slice_idx];
    const uint32_t len = byte_lens[slice_idx];

    const uint32_t n4 = len >> 2;
    const uint32_t* src4 = (const uint32_t*)src;
    uint32_t* dst4 = (uint32_t*)dst;
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        dst4[i] = src4[i];
    }
    const uint32_t tail_base = n4 << 2;
    for (uint32_t i = tail_base + threadIdx.x; i < len; i += blockDim.x) {
        dst[i] = src[i];
    }
}
