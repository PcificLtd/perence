#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

static constexpr int EPILOGUE_CLAMPED_RELU2 = 1;

struct __align__(32) uint4x2_sm120 {
    uint4 lo;
    uint4 hi;
};

__device__ __forceinline__ uint64_t l2_policy_evict_first() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void pdl_wait_prior() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void prefetch_l2_evict_first(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ void prefetch_l1(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ uint4x2_sm120 ld_cs_u8_v8(const void* ptr) {
    uint4x2_sm120 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)
    const uint64_t pol = l2_policy_evict_first();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr), "l"(pol));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = l2_policy_evict_first();
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w)
        : "l"(p4), "l"(pol));
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(p4 + 1), "l"(pol));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    v.lo = p4[0];
    v.hi = p4[1];
#endif
    return v;
}

__device__ __forceinline__ uint4 ld_cs_uint4(const uint4* ptr) {
    uint4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = l2_policy_evict_first();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr), "l"(pol));
#else
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr));
#endif
    return out;
}

__device__ __forceinline__ uint4 ld_ca_uint4(const uint4* ptr) {
    uint4 out;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr));
    return out;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = l2_policy_evict_first();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    v = *ptr;
#endif
    return v;
}

__device__ __forceinline__ int smem_pad_u4(int u) {
    return u + (u >> 3);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float squared_relu_clamped_f32(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    const float c = clamp_scale * tanhf(x / clamp_scale);
    return c * c;
}

__device__ __forceinline__ __half2 unpack_e2m1x2_h2(uint8_t byte_pair) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    return __half2(__nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(byte_pair), __NV_E2M1));
#else
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t n0 = byte_pair & 0xFu;
    uint8_t n1 = (byte_pair >> 4) & 0xFu;
    float v0 = (n0 & 0x8u) ? -kMag[n0 & 0x7u] : kMag[n0 & 0x7u];
    float v1 = (n1 & 0x8u) ? -kMag[n1 & 0x7u] : kMag[n1 & 0x7u];
    return __floats2half2_rn(v0, v1);
#endif
}

__device__ __forceinline__ __half2 unpack_fp8x2_h2(uint16_t pair) {
    return __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair), __NV_E4M3));
}

__device__ __forceinline__ float dot32_nvfp4_smem_h2(
    const uint4& raw,
    uint16_t sc_raw,
    const uint4& xr0,
    const uint4& xr1,
    const uint4& xr2,
    const uint4& xr3) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = __half22float2(unpack_fp8x2_h2(sc_raw));

    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a0 = __hmul2(unpack_e2m1x2_h2(bytes[0]), x0[0]);
    a0 = __hfma2(unpack_e2m1x2_h2(bytes[1]), x0[1], a0);
    a0 = __hfma2(unpack_e2m1x2_h2(bytes[2]), x0[2], a0);
    a0 = __hfma2(unpack_e2m1x2_h2(bytes[3]), x0[3], a0);
    a0 = __hfma2(unpack_e2m1x2_h2(bytes[4]), x1[0], a0);
    a0 = __hfma2(unpack_e2m1x2_h2(bytes[5]), x1[1], a0);
    a0 = __hfma2(unpack_e2m1x2_h2(bytes[6]), x1[2], a0);
    a0 = __hfma2(unpack_e2m1x2_h2(bytes[7]), x1[3], a0);
    const float2 f0 = __half22float2(a0);

    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
    __half2 a1 = __hmul2(unpack_e2m1x2_h2(bytes[8]), x2[0]);
    a1 = __hfma2(unpack_e2m1x2_h2(bytes[9]), x2[1], a1);
    a1 = __hfma2(unpack_e2m1x2_h2(bytes[10]), x2[2], a1);
    a1 = __hfma2(unpack_e2m1x2_h2(bytes[11]), x2[3], a1);
    a1 = __hfma2(unpack_e2m1x2_h2(bytes[12]), x3[0], a1);
    a1 = __hfma2(unpack_e2m1x2_h2(bytes[13]), x3[1], a1);
    a1 = __hfma2(unpack_e2m1x2_h2(bytes[14]), x3[2], a1);
    a1 = __hfma2(unpack_e2m1x2_h2(bytes[15]), x3[3], a1);
    const float2 f1 = __half22float2(a1);

    return fmaf(f0.x + f0.y, sc.x, (f1.x + f1.y) * sc.y);
}

}

extern "C" __global__ void __launch_bounds__(128, 6)
nemochonk_gemv_nvfp4_fulltile_sm120a(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float tensor_scale,
    const __half* __restrict__ x_fp16,
    __nv_bfloat16* __restrict__ y_out,
    __half* __restrict__ y_out_fp16,
    int n_rows,
    int k_dim,
    int epilogue_mode) {
    pdl_wait_prior();

    __shared__ __align__(16) uint4 s_x[432];
    const int tid = threadIdx.x;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_fp16);
    const int lanes_per_row = (k_dim <= 768) ? 4 : ((k_dim <= 1536) ? 8 : 16);
    const int rows_per_cta = 128 / lanes_per_row;
    const int local_row = tid / lanes_per_row;
    const int lane_r = tid & (lanes_per_row - 1);
    const int row_stride_cta = gridDim.x * rows_per_cta;

    if (k_dim <= 3072) {
        const int k_u4 = k_dim >> 3;
        for (int u = tid; u < k_u4; u += 128) {
            s_x[smem_pad_u4(u)] = x4[u];
        }
        __syncthreads();

        const int v8_per_row = k_dim >> 6;
        for (int row = blockIdx.x * rows_per_cta + local_row; row < n_rows; row += row_stride_cta) {
            const int next_row = row + row_stride_cta;
            if (next_row < n_rows && lane_r < v8_per_row) {
                prefetch_l2_evict_first(w_u8 + (size_t)next_row * (k_dim >> 1) + ((size_t)lane_r << 5));
                prefetch_l1(w_sc + (size_t)next_row * (k_dim >> 4) + ((size_t)lane_r << 2));
            }
            const uint4* w_row = reinterpret_cast<const uint4*>(w_u8 + (size_t)row * (k_dim >> 1));
            const uint32_t* s_row = reinterpret_cast<const uint32_t*>(w_sc + (size_t)row * (k_dim >> 4));

            float acc = 0.0f;
            if (lane_r < v8_per_row) {
                uint4x2_sm120 raw_cur = ld_cs_u8_v8(w_row + (lane_r << 1));
                uint32_t sc_cur = ld_cs_u32(s_row + lane_r);
                for (int c2 = lane_r; c2 < v8_per_row; c2 += lanes_per_row) {
                    const int next_c2 = c2 + lanes_per_row;
                    uint4x2_sm120 raw_next;
                    uint32_t sc_next = 0u;
                    if (next_c2 < v8_per_row) {
                        raw_next = ld_cs_u8_v8(w_row + (next_c2 << 1));
                        sc_next = ld_cs_u32(s_row + next_c2);
                    }
                    const int xb0 = c2 << 3;
                    const int xb1 = xb0 + 4;
                    acc += dot32_nvfp4_smem_h2(
                        raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu),
                        s_x[smem_pad_u4(xb0)], s_x[smem_pad_u4(xb0 + 1)],
                        s_x[smem_pad_u4(xb0 + 2)], s_x[smem_pad_u4(xb0 + 3)]);
                    acc += dot32_nvfp4_smem_h2(
                        raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16),
                        s_x[smem_pad_u4(xb1)], s_x[smem_pad_u4(xb1 + 1)],
                        s_x[smem_pad_u4(xb1 + 2)], s_x[smem_pad_u4(xb1 + 3)]);
                    raw_cur = raw_next;
                    sc_cur = sc_next;
                }
            }

            for (int off = lanes_per_row >> 1; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            }
            if (lane_r == 0) {
                float val = acc * tensor_scale;
                if (epilogue_mode == EPILOGUE_CLAMPED_RELU2) {
                    val = squared_relu_clamped_f32(val, 16.0f);
                }
                if (y_out != nullptr) y_out[row] = __float2bfloat16(val);
                if (y_out_fp16 != nullptr) y_out_fp16[row] = __float2half(val);
            }
        }
    } else {

        for (int row_base = blockIdx.x * rows_per_cta; row_base < n_rows; row_base += row_stride_cta) {
            const int row = row_base + local_row;
            float acc = 0.0f;
            for (int k0 = 0; k0 < k_dim; k0 += 3072) {
                const int k_tile = min(3072, k_dim - k0);
                const int ku4 = k_tile >> 3;
                for (int u = tid; u < ku4; u += 128) {
                    s_x[smem_pad_u4(u)] = x4[(k0 >> 3) + u];
                }
                __syncthreads();
                if (row < n_rows) {
                    const int v8_tile = k_tile >> 6;
                    const uint4* w_row = reinterpret_cast<const uint4*>(
                        w_u8 + (size_t)row * (k_dim >> 1) + (k0 >> 1));
                    const uint32_t* s_row = reinterpret_cast<const uint32_t*>(
                        w_sc + (size_t)row * (k_dim >> 4) + (k0 >> 4));
                    if (lane_r < v8_tile) {
                        uint4x2_sm120 raw_cur = ld_cs_u8_v8(w_row + (lane_r << 1));
                        uint32_t sc_cur = ld_cs_u32(s_row + lane_r);
                        for (int c2 = lane_r; c2 < v8_tile; c2 += lanes_per_row) {
                            const int nc2 = c2 + lanes_per_row;
                            uint4x2_sm120 raw_next;
                            uint32_t sc_next = 0u;
                            if (nc2 < v8_tile) {
                                raw_next = ld_cs_u8_v8(w_row + (nc2 << 1));
                                sc_next = ld_cs_u32(s_row + nc2);
                            }
                            const int xb0 = c2 << 3;
                            const int xb1 = xb0 + 4;
                            acc += dot32_nvfp4_smem_h2(
                                raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu),
                                s_x[smem_pad_u4(xb0)], s_x[smem_pad_u4(xb0 + 1)],
                                s_x[smem_pad_u4(xb0 + 2)], s_x[smem_pad_u4(xb0 + 3)]);
                            acc += dot32_nvfp4_smem_h2(
                                raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16),
                                s_x[smem_pad_u4(xb1)], s_x[smem_pad_u4(xb1 + 1)],
                                s_x[smem_pad_u4(xb1 + 2)], s_x[smem_pad_u4(xb1 + 3)]);
                            raw_cur = raw_next;
                            sc_cur = sc_next;
                        }
                    }
                }
                __syncthreads();
            }
            if (row < n_rows) {
                for (int off = lanes_per_row >> 1; off > 0; off >>= 1) {
                    acc += __shfl_down_sync(0xffffffffu, acc, off);
                }
                if (lane_r == 0) {
                    float val = acc * tensor_scale;
                    if (epilogue_mode == EPILOGUE_CLAMPED_RELU2) {
                        val = squared_relu_clamped_f32(val, 16.0f);
                    }
                    if (y_out != nullptr) y_out[row] = __float2bfloat16(val);
                    if (y_out_fp16 != nullptr) y_out_fp16[row] = __float2half(val);
                }
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void __launch_bounds__(128, 6)
nemochonk_wide_res_read_rmsnorm_gemv_nvfp4_sm120a(
    const __nv_bfloat16* __restrict__ wide_streams,
    const float* __restrict__ read_logits,
    const float* __restrict__ norm_w,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float tensor_scale,
    __nv_bfloat16* __restrict__ y_out_bf16,
    __half* __restrict__ y_out_fp16,
    __nv_bfloat16* __restrict__ save_x_bf16,
    const __nv_bfloat16* __restrict__ extra_bf16_w,
    float* __restrict__ extra_f32_out,
    int extra_rows,
    const float* __restrict__ short_read_logits,
    const float* __restrict__ short_norm_w,
    __half* __restrict__ out_short_fp16,
    int out_rows,
    int apply_relu2) {
    pdl_wait_prior();
    __shared__ __align__(16) uint4 s_x[432];
    __shared__ float s_w[3];
    __shared__ float s_warp_sq[4];
    __shared__ float s_inv_rms;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* st0 = reinterpret_cast<const uint4*>(wide_streams);
    const uint4* st1 = reinterpret_cast<const uint4*>(wide_streams + 3072);
    const uint4* st2 = reinterpret_cast<const uint4*>(wide_streams + 6144);

    if (blockIdx.x == gridDim.x - 1 && out_short_fp16 != nullptr && short_read_logits != nullptr && short_norm_w != nullptr) {
        if (tid == 0) {
            s_w[0] = sigmoid_f32(short_read_logits[0]);
            s_w[1] = sigmoid_f32(short_read_logits[1]);
            s_w[2] = sigmoid_f32(short_read_logits[2]);
        }
        __syncthreads();
        const float sw0 = s_w[0], sw1 = s_w[1], sw2 = s_w[2];
        float reg_m[3][8];
        float s_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int u = tid + k * 128;
            const uint4 r0 = st0[u], r1 = st1[u], r2 = st2[u];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __bfloat1622float2(b0[j]);
                const float2 f1 = __bfloat1622float2(b1[j]);
                const float2 f2 = __bfloat1622float2(b2[j]);
                const float mx = fmaf(sw0, f0.x, fmaf(sw1, f1.x, sw2 * f2.x));
                const float my = fmaf(sw0, f0.y, fmaf(sw1, f1.y, sw2 * f2.y));
                reg_m[k][j * 2] = mx;
                reg_m[k][j * 2 + 1] = my;
                s_sq = fmaf(mx, mx, fmaf(my, my, s_sq));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s_sq += __shfl_xor_sync(0xffffffffu, s_sq, off);
        if (lane == 0) s_warp_sq[warp] = s_sq;
        __syncthreads();
        if (tid == 0) {
            const float tot = s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3];
            s_inv_rms = rsqrtf(tot / 3072.0f + 1e-5f);
        }
        __syncthreads();
        const float sirms = s_inv_rms;
        const float4* snw4 = reinterpret_cast<const float4*>(short_norm_w);
        uint4* sh_dst = reinterpret_cast<uint4*>(out_short_fp16);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int u = tid + k * 128;
            const float4 n0 = snw4[u * 2];
            const float4 n1 = snw4[u * 2 + 1];
            uint4 v;
            __half2* h2 = reinterpret_cast<__half2*>(&v);
            h2[0] = __floats2half2_rn(reg_m[k][0] * sirms * n0.x, reg_m[k][1] * sirms * n0.y);
            h2[1] = __floats2half2_rn(reg_m[k][2] * sirms * n0.z, reg_m[k][3] * sirms * n0.w);
            h2[2] = __floats2half2_rn(reg_m[k][4] * sirms * n1.x, reg_m[k][5] * sirms * n1.y);
            h2[3] = __floats2half2_rn(reg_m[k][6] * sirms * n1.z, reg_m[k][7] * sirms * n1.w);
            sh_dst[u] = v;
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_w[0] = sigmoid_f32(read_logits[0]);
        s_w[1] = sigmoid_f32(read_logits[1]);
        s_w[2] = sigmoid_f32(read_logits[2]);
    }
    __syncthreads();

    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2];

    float reg_a[3][8];
    float local_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int u = tid + k * 128;
        const uint4 r0 = st0[u], r1 = st1[u], r2 = st2[u];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __bfloat1622float2(b0[j]);
            const float2 f1 = __bfloat1622float2(b1[j]);
            const float2 f2 = __bfloat1622float2(b2[j]);
            const float mx = fmaf(w0, f0.x, fmaf(w1, f1.x, w2 * f2.x));
            const float my = fmaf(w0, f0.y, fmaf(w1, f1.y, w2 * f2.y));
            reg_a[k][j * 2] = mx;
            reg_a[k][j * 2 + 1] = my;
            local_sq = fmaf(mx, mx, fmaf(my, my, local_sq));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
    if (lane == 0) s_warp_sq[warp] = local_sq;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3];
        s_inv_rms = rsqrtf(tot / 3072.0f + 1e-5f);
    }
    __syncthreads();

    const float irms = s_inv_rms;
    uint4* dst_bf16 = (blockIdx.x == gridDim.x - 1 && save_x_bf16 != nullptr) ? reinterpret_cast<uint4*>(save_x_bf16) : nullptr;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int u = tid + k * 128;
        const float4 n0 = nw4[u * 2];
        const float4 n1 = nw4[u * 2 + 1];
        const float v0x = reg_a[k][0] * irms * n0.x, v0y = reg_a[k][1] * irms * n0.y;
        const float v1x = reg_a[k][2] * irms * n0.z, v1y = reg_a[k][3] * irms * n0.w;
        const float v2x = reg_a[k][4] * irms * n1.x, v2y = reg_a[k][5] * irms * n1.y;
        const float v3x = reg_a[k][6] * irms * n1.z, v3y = reg_a[k][7] * irms * n1.w;
        uint4 v;
        __half2* h2 = reinterpret_cast<__half2*>(&v);
        h2[0] = __floats2half2_rn(v0x, v0y);
        h2[1] = __floats2half2_rn(v1x, v1y);
        h2[2] = __floats2half2_rn(v2x, v2y);
        h2[3] = __floats2half2_rn(v3x, v3y);
        s_x[smem_pad_u4(u)] = v;
        if (dst_bf16 != nullptr) {
            uint4 bv;
            __nv_bfloat162* bf2 = reinterpret_cast<__nv_bfloat162*>(&bv);
            bf2[0] = __floats2bfloat162_rn(v0x, v0y);
            bf2[1] = __floats2bfloat162_rn(v1x, v1y);
            bf2[2] = __floats2bfloat162_rn(v2x, v2y);
            bf2[3] = __floats2bfloat162_rn(v3x, v3y);
            dst_bf16[u] = bv;
        }
    }
    __syncthreads();

    const int local_row = tid >> 4;
    const int lane16 = tid & 15;
    const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int nv_tiles = (out_rows + 7) >> 3;
    const int extra_tiles = (extra_bf16_w != nullptr && extra_f32_out != nullptr && extra_rows > 0)
        ? ((extra_rows + 1) >> 1) : 0;
    const int total_tiles = nv_tiles + extra_tiles;
    for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        if (tile < nv_tiles) {
            const int row = tile * 8 + local_row;
            if (row >= out_rows) continue;
            const int next_tile = tile + gridDim.x;
            if (next_tile < nv_tiles) {
                const int nrow = next_tile * 8 + local_row;
                if (nrow < out_rows) {
                    prefetch_l2_evict_first(w_u8 + (size_t)nrow * 1536 + ((size_t)lane16 << 5));
                    prefetch_l1(w_sc + (size_t)nrow * 192 + ((size_t)lane16 << 2));
                }
            }
            const uint4* w_row = reinterpret_cast<const uint4*>(w_u8 + (size_t)row * 1536);
            const uint32_t* s_row = reinterpret_cast<const uint32_t*>(w_sc + (size_t)row * 192);
            uint4x2_sm120 raw_cur = ld_cs_u8_v8(w_row + (lane16 << 1));
            uint32_t sc_cur = ld_cs_u32(s_row + lane16);
            float acc = 0.0f;
            #pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                const int c2 = lane16 + iter * 16;
                uint4x2_sm120 raw_next;
                uint32_t sc_next = 0u;
                if (iter < 2) {
                    const int nc2 = c2 + 16;
                    raw_next = ld_cs_u8_v8(w_row + (nc2 << 1));
                    sc_next = ld_cs_u32(s_row + nc2);
                }
                const int xb0 = c2 << 3;
                const int xb1 = xb0 + 4;
                acc += dot32_nvfp4_smem_h2(
                    raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu),
                    s_x[smem_pad_u4(xb0)], s_x[smem_pad_u4(xb0 + 1)],
                    s_x[smem_pad_u4(xb0 + 2)], s_x[smem_pad_u4(xb0 + 3)]);
                acc += dot32_nvfp4_smem_h2(
                    raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16),
                    s_x[smem_pad_u4(xb1)], s_x[smem_pad_u4(xb1 + 1)],
                    s_x[smem_pad_u4(xb1 + 2)], s_x[smem_pad_u4(xb1 + 3)]);
                raw_cur = raw_next;
                sc_cur = sc_next;
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(half_mask, acc, off);
            if (lane16 == 0) {
                float val = acc * tensor_scale;
                if (apply_relu2) val = squared_relu_clamped_f32(val, 16.0f);
                if (y_out_bf16 != nullptr) y_out_bf16[row] = __float2bfloat16(val);
                if (y_out_fp16 != nullptr) y_out_fp16[row] = __float2half(val);
            }
        } else {
            const int etile = tile - nv_tiles;
            const int erow = etile * 2 + (tid >> 6);
            const int lane64 = tid & 63;
            if (erow < extra_rows) {
                const uint4* w_row = reinterpret_cast<const uint4*>(extra_bf16_w + (size_t)erow * 3072);
                float acc = 0.0f;
                #pragma unroll
                for (int iter = 0; iter < 3; ++iter) {
                    const int u2 = lane64 + iter * 64;
                    const uint4x2_sm120 raw2 = ld_cs_u8_v8(w_row + (u2 << 1));
                    const uint4 xlo = s_x[smem_pad_u4(u2 << 1)];
                    const uint4 xhi = s_x[smem_pad_u4((u2 << 1) + 1)];
                    const __nv_bfloat162* w0 = reinterpret_cast<const __nv_bfloat162*>(&raw2.lo);
                    const __nv_bfloat162* w1 = reinterpret_cast<const __nv_bfloat162*>(&raw2.hi);
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xlo);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xhi);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf0 = __bfloat1622float2(w0[j]);
                        const float2 xf0 = __half22float2(x0[j]);
                        acc = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc));
                        const float2 wf1 = __bfloat1622float2(w1[j]);
                        const float2 xf1 = __half22float2(x1[j]);
                        acc = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc));
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                if (lane == 0) s_warp_sq[warp] = acc;
            }
            __syncthreads();
            if (erow < extra_rows && lane64 == 0) {
                const int wpair = (tid >> 6) * 2;
                extra_f32_out[erow] = s_warp_sq[wpair] + s_warp_sq[wpair + 1];
            }
            __syncthreads();
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void __launch_bounds__(128, 8)
nemochonk_gemv_nvfp4_k1536_onorm_wide_write_bf16_sm120a(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float tensor_scale,
    const float* __restrict__ gout_f32,
    const float* __restrict__ o_norm,
    const float* __restrict__ write_logits,
    const float* __restrict__ ret_logits,
    __nv_bfloat16* __restrict__ wide_streams) {
    pdl_wait_prior();
    __shared__ __align__(16) uint4 s_x[216];
    __shared__ float s_ww[3];
    __shared__ float s_wr[3];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
        s_ww[0] = 2.0f * sigmoid_f32(write_logits[0]);
        s_ww[1] = 2.0f * sigmoid_f32(write_logits[1]);
        s_ww[2] = 2.0f * sigmoid_f32(write_logits[2]);
        s_wr[0] = 1.0f - 0.1f * sigmoid_f32(-ret_logits[0]);
        s_wr[1] = 1.0f - 0.1f * sigmoid_f32(-ret_logits[1]);
        s_wr[2] = 1.0f - 0.1f * sigmoid_f32(-ret_logits[2]);
    }
    __half* s_xh = reinterpret_cast<__half*>(s_x);
    #pragma unroll
    for (int hi = 0; hi < 6; ++hi) {
        const int h = warp + hi * 4;
        const int b = h * 64;
        const float v0 = gout_f32[b + lane];
        const float v1 = gout_f32[b + lane + 32];
        float sq = fmaf(v0, v0, v1 * v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        const float inv = rsqrtf(sq * (1.0f / 64.0f) + 1e-5f);
        const int u0 = (b + lane) >> 3;
        const int r0 = (b + lane) & 7;
        const int u1 = (b + lane + 32) >> 3;
        const int r1 = (b + lane + 32) & 7;
        s_xh[(smem_pad_u4(u0) << 3) + r0] = __float2half(v0 * inv * o_norm[b + lane]);
        s_xh[(smem_pad_u4(u1) << 3) + r1] = __float2half(v1 * inv * o_norm[b + lane + 32]);
    }
    __syncthreads();

    const int row = blockIdx.x * 4 + warp;
    if (row < 3072) {
        float acc = 0.0f;
        if (lane < 24) {
            const uint4* w_row = reinterpret_cast<const uint4*>(w_u8 + (size_t)row * 768);
            const uint32_t* s_row = reinterpret_cast<const uint32_t*>(w_sc + (size_t)row * 96);
            const uint4x2_sm120 raw = ld_cs_u8_v8(w_row + (lane << 1));
            const uint32_t sc = ld_cs_u32(s_row + lane);
            const int xb0 = lane << 3;
            const int xb1 = xb0 + 4;
            acc = dot32_nvfp4_smem_h2(
                raw.lo, static_cast<uint16_t>(sc & 0xFFFFu),
                s_x[smem_pad_u4(xb0)], s_x[smem_pad_u4(xb0 + 1)],
                s_x[smem_pad_u4(xb0 + 2)], s_x[smem_pad_u4(xb0 + 3)]);
            acc += dot32_nvfp4_smem_h2(
                raw.hi, static_cast<uint16_t>(sc >> 16),
                s_x[smem_pad_u4(xb1)], s_x[smem_pad_u4(xb1 + 1)],
                s_x[smem_pad_u4(xb1 + 2)], s_x[smem_pad_u4(xb1 + 3)]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            const float delta = acc * tensor_scale;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const float prev = __bfloat162float(wide_streams[s * 3072 + row]);
                wide_streams[s * 3072 + row] = __float2bfloat16(fmaf(s_wr[s], prev, s_ww[s] * delta));
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void __launch_bounds__(128, 6)
nemochonk_gemv_nvfp4_wide_write_bf16_sm120a(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sc,
    float tensor_scale,
    const __half* __restrict__ x_fp16,
    const float* __restrict__ write_logits,
    const float* __restrict__ ret_logits,
    __nv_bfloat16* __restrict__ wide_streams,
    int n_rows,
    int k_dim) {
    pdl_wait_prior();
    __shared__ __align__(16) uint4 s_x[576];
    __shared__ float s_ww[3];
    __shared__ float s_wr[3];
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_ww[0] = 2.0f * sigmoid_f32(write_logits[0]);
        s_ww[1] = 2.0f * sigmoid_f32(write_logits[1]);
        s_ww[2] = 2.0f * sigmoid_f32(write_logits[2]);
        s_wr[0] = 1.0f - 0.1f * sigmoid_f32(-ret_logits[0]);
        s_wr[1] = 1.0f - 0.1f * sigmoid_f32(-ret_logits[1]);
        s_wr[2] = 1.0f - 0.1f * sigmoid_f32(-ret_logits[2]);
    }
    const uint4* x4 = reinterpret_cast<const uint4*>(x_fp16);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_stride_cta = gridDim.x * 4;

    if (k_dim == 4096) {
        #pragma unroll
        for (int u = tid; u < 512; u += 128) s_x[smem_pad_u4(u)] = x4[u];
        __syncthreads();
        for (int row = blockIdx.x * 4 + warp; row < n_rows; row += row_stride_cta) {
            const uint4* w_row = reinterpret_cast<const uint4*>(w_u8 + (size_t)row * 2048);
            const uint32_t* s_row = reinterpret_cast<const uint32_t*>(w_sc + (size_t)row * 256);
            uint4x2_sm120 raw0 = ld_cs_u8_v8(w_row + (lane << 1));
            uint32_t sc0 = ld_cs_u32(s_row + lane);
            uint4x2_sm120 raw1 = ld_cs_u8_v8(w_row + ((lane + 32) << 1));
            uint32_t sc1 = ld_cs_u32(s_row + (lane + 32));
            const int xb0 = lane << 3;
            const int xb1 = xb0 + 4;
            float acc = dot32_nvfp4_smem_h2(
                raw0.lo, static_cast<uint16_t>(sc0 & 0xFFFFu),
                s_x[smem_pad_u4(xb0)], s_x[smem_pad_u4(xb0 + 1)],
                s_x[smem_pad_u4(xb0 + 2)], s_x[smem_pad_u4(xb0 + 3)]);
            acc += dot32_nvfp4_smem_h2(
                raw0.hi, static_cast<uint16_t>(sc0 >> 16),
                s_x[smem_pad_u4(xb1)], s_x[smem_pad_u4(xb1 + 1)],
                s_x[smem_pad_u4(xb1 + 2)], s_x[smem_pad_u4(xb1 + 3)]);
            const int xb2 = (lane + 32) << 3;
            const int xb3 = xb2 + 4;
            acc += dot32_nvfp4_smem_h2(
                raw1.lo, static_cast<uint16_t>(sc1 & 0xFFFFu),
                s_x[smem_pad_u4(xb2)], s_x[smem_pad_u4(xb2 + 1)],
                s_x[smem_pad_u4(xb2 + 2)], s_x[smem_pad_u4(xb2 + 3)]);
            acc += dot32_nvfp4_smem_h2(
                raw1.hi, static_cast<uint16_t>(sc1 >> 16),
                s_x[smem_pad_u4(xb3)], s_x[smem_pad_u4(xb3 + 1)],
                s_x[smem_pad_u4(xb3 + 2)], s_x[smem_pad_u4(xb3 + 3)]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                const float delta = acc * tensor_scale;
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const float prev = __bfloat162float(wide_streams[s * n_rows + row]);
                    wide_streams[s * n_rows + row] = __float2bfloat16(fmaf(s_wr[s], prev, s_ww[s] * delta));
                }
            }
        }
    } else {
        __syncthreads();
        for (int row_base = blockIdx.x * 4; row_base < n_rows; row_base += row_stride_cta) {
            const int row = row_base + warp;
            float acc = 0.0f;
            for (int k0 = 0; k0 < k_dim; k0 += 4096) {
                const int k_tile = min(4096, k_dim - k0);
                const int ku4 = k_tile >> 3;
                for (int u = tid; u < ku4; u += 128) s_x[smem_pad_u4(u)] = x4[(k0 >> 3) + u];
                __syncthreads();
                if (row < n_rows) {
                    const int v8_tile = k_tile >> 6;
                    const uint4* w_row = reinterpret_cast<const uint4*>(w_u8 + (size_t)row * (k_dim >> 1) + (k0 >> 1));
                    const uint32_t* s_row = reinterpret_cast<const uint32_t*>(w_sc + (size_t)row * (k_dim >> 4) + (k0 >> 4));
                    if (lane < v8_tile) {
                        uint4x2_sm120 raw_cur = ld_cs_u8_v8(w_row + (lane << 1));
                        uint32_t sc_cur = ld_cs_u32(s_row + lane);
                        for (int c2 = lane; c2 < v8_tile; c2 += 32) {
                            const int nc2 = c2 + 32;
                            uint4x2_sm120 raw_next;
                            uint32_t sc_next = 0u;
                            if (nc2 < v8_tile) {
                                raw_next = ld_cs_u8_v8(w_row + (nc2 << 1));
                                sc_next = ld_cs_u32(s_row + nc2);
                            }
                            const int xb0 = c2 << 3;
                            const int xb1 = xb0 + 4;
                            acc += dot32_nvfp4_smem_h2(
                                raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu),
                                s_x[smem_pad_u4(xb0)], s_x[smem_pad_u4(xb0 + 1)],
                                s_x[smem_pad_u4(xb0 + 2)], s_x[smem_pad_u4(xb0 + 3)]);
                            acc += dot32_nvfp4_smem_h2(
                                raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16),
                                s_x[smem_pad_u4(xb1)], s_x[smem_pad_u4(xb1 + 1)],
                                s_x[smem_pad_u4(xb1 + 2)], s_x[smem_pad_u4(xb1 + 3)]);
                            raw_cur = raw_next;
                            sc_cur = sc_next;
                        }
                    }
                }
                __syncthreads();
            }
            if (row < n_rows) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                if (lane == 0) {
                    const float delta = acc * tensor_scale;
                    #pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        const float prev = __bfloat162float(wide_streams[s * n_rows + row]);
                        wide_streams[s * n_rows + row] = __float2bfloat16(fmaf(s_wr[s], prev, s_ww[s] * delta));
                    }
                }
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void __launch_bounds__(128, 6)
nemochonk_moe_prologue_dual_input_sm120a(
    const __nv_bfloat16* __restrict__ wide_streams,
    const float* __restrict__ ffn_read_logits,
    const float* __restrict__ ffn_norm_w,
    const __half* __restrict__ short_fp16,
    const uint8_t* __restrict__ shared_w1_u8,
    const uint8_t* __restrict__ shared_w1_sc,
    float shared_w1_ts,
    const uint8_t* __restrict__ latent_down_u8,
    const uint8_t* __restrict__ latent_down_sc,
    float latent_down_ts,
    const __nv_bfloat16* __restrict__ router_bf16,
    __half* __restrict__ shared_mid_fp16,
    __half* __restrict__ latent_h_fp16,
    float* __restrict__ router_logits_out) {
    pdl_wait_prior();
    __shared__ __align__(16) uint4 s_ffn[432];
    __shared__ __align__(16) uint4 s_short[432];
    __shared__ float s_w[3];
    __shared__ float s_warp_sq[4];
    __shared__ float s_inv_rms;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        s_w[0] = sigmoid_f32(ffn_read_logits[0]);
        s_w[1] = sigmoid_f32(ffn_read_logits[1]);
        s_w[2] = sigmoid_f32(ffn_read_logits[2]);
    }
    const uint4* sh4 = reinterpret_cast<const uint4*>(short_fp16);
    #pragma unroll
    for (int u = tid; u < 384; u += 128) s_short[smem_pad_u4(u)] = sh4[u];
    __syncthreads();

    const uint4* st0 = reinterpret_cast<const uint4*>(wide_streams);
    const uint4* st1 = reinterpret_cast<const uint4*>(wide_streams + 3072);
    const uint4* st2 = reinterpret_cast<const uint4*>(wide_streams + 6144);
    const float4* nw4 = reinterpret_cast<const float4*>(ffn_norm_w);
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2];

    float reg_a[3][8];
    float local_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int u = tid + k * 128;
        const uint4 r0 = st0[u], r1 = st1[u], r2 = st2[u];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __bfloat1622float2(b0[j]);
            const float2 f1 = __bfloat1622float2(b1[j]);
            const float2 f2 = __bfloat1622float2(b2[j]);
            const float mx = fmaf(w0, f0.x, fmaf(w1, f1.x, w2 * f2.x));
            const float my = fmaf(w0, f0.y, fmaf(w1, f1.y, w2 * f2.y));
            reg_a[k][j * 2] = mx;
            reg_a[k][j * 2 + 1] = my;
            local_sq = fmaf(mx, mx, fmaf(my, my, local_sq));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
    if (lane == 0) s_warp_sq[warp] = local_sq;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3];
        s_inv_rms = rsqrtf(tot / 3072.0f + 1e-5f);
    }
    __syncthreads();

    const float irms = s_inv_rms;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int u = tid + k * 128;
        const float4 n0 = nw4[u * 2];
        const float4 n1 = nw4[u * 2 + 1];
        uint4 v;
        __half2* h2 = reinterpret_cast<__half2*>(&v);
        h2[0] = __floats2half2_rn(reg_a[k][0] * irms * n0.x, reg_a[k][1] * irms * n0.y);
        h2[1] = __floats2half2_rn(reg_a[k][2] * irms * n0.z, reg_a[k][3] * irms * n0.w);
        h2[2] = __floats2half2_rn(reg_a[k][4] * irms * n1.x, reg_a[k][5] * irms * n1.y);
        h2[3] = __floats2half2_rn(reg_a[k][6] * irms * n1.z, reg_a[k][7] * irms * n1.w);
        s_ffn[smem_pad_u4(u)] = v;
    }
    __syncthreads();

    const int local_row = tid >> 4;
    const int lane16 = tid & 15;
    const unsigned half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    for (int tile = blockIdx.x; tile < 864; tile += gridDim.x) {
        if (tile < 256) {
            const int lr = tile * 2 + (tid >> 6);
            const int lane64 = tid & 63;
            const uint4* w_row = reinterpret_cast<const uint4*>(router_bf16 + (size_t)lr * 3072);
            float acc = 0.0f;
            #pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                const int u2 = lane64 + iter * 64;
                const uint4x2_sm120 raw2 = ld_cs_u8_v8(w_row + (u2 << 1));
                const uint4 xlo = s_short[smem_pad_u4(u2 << 1)];
                const uint4 xhi = s_short[smem_pad_u4((u2 << 1) + 1)];
                const __nv_bfloat162* w0 = reinterpret_cast<const __nv_bfloat162*>(&raw2.lo);
                const __nv_bfloat162* w1 = reinterpret_cast<const __nv_bfloat162*>(&raw2.hi);
                const __half2* x0 = reinterpret_cast<const __half2*>(&xlo);
                const __half2* x1 = reinterpret_cast<const __half2*>(&xhi);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf0 = __bfloat1622float2(w0[j]);
                    const float2 xf0 = __half22float2(x0[j]);
                    acc = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc));
                    const float2 wf1 = __bfloat1622float2(w1[j]);
                    const float2 xf1 = __half22float2(x1[j]);
                    acc = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) s_warp_sq[warp] = acc;
            __syncthreads();
            if (lane64 == 0) {
                const int wpair = (tid >> 6) * 2;
                router_logits_out[lr] = s_warp_sq[wpair] + s_warp_sq[wpair + 1];
            }
            __syncthreads();
        } else {
            const int global_row = (tile - 256) * 8 + local_row;
            const bool is_shared = (global_row < 4096);
            const int lr = is_shared ? global_row : (global_row - 4096);
            const uint4* w_row = reinterpret_cast<const uint4*>((is_shared ? shared_w1_u8 : latent_down_u8) + (size_t)lr * 1536);
            const uint32_t* s_row = reinterpret_cast<const uint32_t*>((is_shared ? shared_w1_sc : latent_down_sc) + (size_t)lr * 192);
            const uint4* sx = is_shared ? s_ffn : s_short;
            uint4x2_sm120 raw_cur = ld_cs_u8_v8(w_row + (lane16 << 1));
            uint32_t sc_cur = ld_cs_u32(s_row + lane16);
            float acc = 0.0f;
            #pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                const int c2 = lane16 + iter * 16;
                uint4x2_sm120 raw_next;
                uint32_t sc_next = 0u;
                if (iter < 2) {
                    const int nc2 = c2 + 16;
                    raw_next = ld_cs_u8_v8(w_row + (nc2 << 1));
                    sc_next = ld_cs_u32(s_row + nc2);
                }
                const int xb0 = c2 << 3;
                const int xb1 = xb0 + 4;
                acc += dot32_nvfp4_smem_h2(
                    raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu),
                    sx[smem_pad_u4(xb0)], sx[smem_pad_u4(xb0 + 1)],
                    sx[smem_pad_u4(xb0 + 2)], sx[smem_pad_u4(xb0 + 3)]);
                acc += dot32_nvfp4_smem_h2(
                    raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16),
                    sx[smem_pad_u4(xb1)], sx[smem_pad_u4(xb1 + 1)],
                    sx[smem_pad_u4(xb1 + 2)], sx[smem_pad_u4(xb1 + 3)]);
                raw_cur = raw_next;
                sc_cur = sc_next;
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(half_mask, acc, off);
            if (lane16 == 0) {
                if (is_shared) {
                    shared_mid_fp16[lr] = __float2half(squared_relu_clamped_f32(acc * shared_w1_ts, 16.0f));
                } else {
                    latent_h_fp16[lr] = __float2half(acc * latent_down_ts);
                }
            }
        }
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ void mbarrier_init_cta(uint64_t* bar, uint32_t count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count));
#else
    *bar = count;
#endif
}

__device__ __forceinline__ void mbarrier_expect_tx_cta(uint64_t* bar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(tx_bytes));
#else
    (void)bar; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void tma_cp_async_bulk_global_to_smem(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(bar_addr) : "memory");
#else
    const uint8_t* s = reinterpret_cast<const uint8_t*>(gmem_src);
    uint8_t* d = reinterpret_cast<uint8_t*>(smem_dst);
    for (uint32_t i = 0; i < bytes; ++i) d[i] = s[i];
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity_cta(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "{\n"
        "  .reg .pred P1;\n"
        "LAB_WAIT:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "  @!P1 bra LAB_WAIT;\n"
        "}\n" :: "r"(addr), "r"(parity) : "memory");
#else
    (void)bar; (void)parity;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_cta(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    uint64_t state = 0;
    asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];" : "=l"(state) : "r"(addr) : "memory");
    if (state == 0xffffffffffffffffull) __threadfence_block();
#else
    (void)bar;
#endif
}

extern "C" __global__ void __launch_bounds__(128, 8)
nemochonk_gemv_bf16_sm120a(
    const __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ x_bf16,
    float* __restrict__ y_f32,
    __nv_bfloat16* __restrict__ y_bf16,
    int n_out,
    int k_dim,
    int m_tokens) {
    pdl_wait_prior();
    const int tok = blockIdx.y;
    if (tok >= m_tokens) {
        pdl_launch_dependents();
        return;
    }
    __shared__ __align__(16) uint4 s_x[432];
    const int tid = threadIdx.x;
    const int k_u4 = k_dim >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16 + (size_t)tok * k_dim);
    for (int u = tid; u < k_u4; u += 128) s_x[smem_pad_u4(u)] = x4[u];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_stride = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp; row < n_out; row += row_stride) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + (size_t)row * k_dim);
        float acc = 0.0f;
        for (int u2 = lane; u2 < (k_u4 >> 1); u2 += 32) {
            const uint4x2_sm120 raw2 = ld_cs_u8_v8(w4 + (u2 << 1));
            const uint4 xlo = s_x[smem_pad_u4(u2 << 1)];
            const uint4 xhi = s_x[smem_pad_u4((u2 << 1) + 1)];
            const __nv_bfloat162* w0 = reinterpret_cast<const __nv_bfloat162*>(&raw2.lo);
            const __nv_bfloat162* w1 = reinterpret_cast<const __nv_bfloat162*>(&raw2.hi);
            const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&xlo);
            const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&xhi);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf0 = __bfloat1622float2(w0[j]);
                const float2 xf0 = __bfloat1622float2(xv0[j]);
                acc = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc));
                const float2 wf1 = __bfloat1622float2(w1[j]);
                const float2 xf1 = __bfloat1622float2(xv1[j]);
                acc = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            if (y_f32 != nullptr) y_f32[(size_t)tok * n_out + row] = acc;
            if (y_bf16 != nullptr) y_bf16[(size_t)tok * n_out + row] = __float2bfloat16(acc);
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void __launch_bounds__(128, 8)
nemochonk_moe_w2_c1_sm120a(
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_sc,
    const float* __restrict__ w2_ts,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_w,
    const __half* __restrict__ mid_fp16,
    float* __restrict__ lat_acc_f32) {
    pdl_wait_prior();
    const int slot = blockIdx.y;
    __shared__ __align__(16) uint4 s_x[576];
    const int tid = threadIdx.x;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(mid_fp16 + (size_t)slot * 4096);
    #pragma unroll
    for (int u = tid; u < 512; u += 128) s_x[smem_pad_u4(u)] = x_u4[u];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int eid = top_ids[slot];
    const float coeff = top_w[slot] * w2_ts[eid];

    const int row = blockIdx.x * 4 + warp;
    const uint4* w_row = reinterpret_cast<const uint4*>(w2_u8 + ((size_t)eid * 768 + row) * 2048);
    const uint32_t* s_row = reinterpret_cast<const uint32_t*>(w2_sc + ((size_t)eid * 768 + row) * 256);

    uint4x2_sm120 raw0 = ld_cs_u8_v8(w_row + (lane << 1));
    uint32_t sc0 = ld_cs_u32(s_row + lane);
    uint4x2_sm120 raw1 = ld_cs_u8_v8(w_row + ((lane + 32) << 1));
    uint32_t sc1 = ld_cs_u32(s_row + (lane + 32));

    const int xb0 = lane << 3;
    const int xb1 = xb0 + 4;
    float acc = dot32_nvfp4_smem_h2(
        raw0.lo, static_cast<uint16_t>(sc0 & 0xFFFFu),
        s_x[smem_pad_u4(xb0)], s_x[smem_pad_u4(xb0 + 1)],
        s_x[smem_pad_u4(xb0 + 2)], s_x[smem_pad_u4(xb0 + 3)]);
    acc += dot32_nvfp4_smem_h2(
        raw0.hi, static_cast<uint16_t>(sc0 >> 16),
        s_x[smem_pad_u4(xb1)], s_x[smem_pad_u4(xb1 + 1)],
        s_x[smem_pad_u4(xb1 + 2)], s_x[smem_pad_u4(xb1 + 3)]);

    const int xb2 = (lane + 32) << 3;
    const int xb3 = xb2 + 4;
    acc += dot32_nvfp4_smem_h2(
        raw1.lo, static_cast<uint16_t>(sc1 & 0xFFFFu),
        s_x[smem_pad_u4(xb2)], s_x[smem_pad_u4(xb2 + 1)],
        s_x[smem_pad_u4(xb2 + 2)], s_x[smem_pad_u4(xb2 + 3)]);
    acc += dot32_nvfp4_smem_h2(
        raw1.hi, static_cast<uint16_t>(sc1 >> 16),
        s_x[smem_pad_u4(xb3)], s_x[smem_pad_u4(xb3 + 1)],
        s_x[smem_pad_u4(xb3 + 2)], s_x[smem_pad_u4(xb3 + 3)]);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        lat_acc_f32[(size_t)slot * 768 + row] = acc * coeff;
    }
    pdl_launch_dependents();
}

extern "C" __global__ void __launch_bounds__(128, 8)
nemochonk_moe_w1_c1_sm120a(
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ w1_sc,
    const float* __restrict__ w1_ts,
    const int32_t* __restrict__ top_ids,
    const __half* __restrict__ lat_fp16,
    __half* __restrict__ mid_fp16,
    float* __restrict__ lat_acc_to_zero) {
    pdl_wait_prior();
    (void)lat_acc_to_zero;
    __shared__ __align__(16) uint4 s_x[108];
    const int tid = threadIdx.x;
    const uint4* x4 = reinterpret_cast<const uint4*>(lat_fp16);
    if (tid < 96) s_x[smem_pad_u4(tid)] = x4[tid];
    __syncthreads();

    const int sub_row = tid >> 2;
    const int lane4 = tid & 3;
    const int tile = blockIdx.x;
    const int slot = tile >> 7;
    const int row = ((tile & 127) << 5) + sub_row;
    const int eid = top_ids[slot];

    const uint4* w_row = reinterpret_cast<const uint4*>(w1_u8 + ((size_t)eid * 4096 + row) * 384);
    const uint32_t* s_row = reinterpret_cast<const uint32_t*>(w1_sc + ((size_t)eid * 4096 + row) * 48);
    uint4x2_sm120 raw_cur = ld_cs_u8_v8(w_row + (lane4 << 1));
    uint32_t sc_cur = ld_cs_u32(s_row + lane4);
    float acc = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int blk = lane4 + iter * 4;
        uint4x2_sm120 raw_next;
        uint32_t sc_next = 0u;
        if (iter < 2) {
            const int nblk = blk + 4;
            raw_next = ld_cs_u8_v8(w_row + (nblk << 1));
            sc_next = ld_cs_u32(s_row + nblk);
        }
        const int xb0 = blk << 3;
        const int xb1 = xb0 + 4;
        acc += dot32_nvfp4_smem_h2(
            raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu),
            s_x[smem_pad_u4(xb0)], s_x[smem_pad_u4(xb0 + 1)],
            s_x[smem_pad_u4(xb0 + 2)], s_x[smem_pad_u4(xb0 + 3)]);
        acc += dot32_nvfp4_smem_h2(
            raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16),
            s_x[smem_pad_u4(xb1)], s_x[smem_pad_u4(xb1 + 1)],
            s_x[smem_pad_u4(xb1 + 2)], s_x[smem_pad_u4(xb1 + 3)]);
        raw_cur = raw_next;
        sc_cur = sc_next;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane4 == 0) {
        mid_fp16[(size_t)slot * 4096 + row] = __float2half(squared_relu_clamped_f32(acc * w1_ts[eid], 16.0f));
    }
    pdl_launch_dependents();
}

extern "C" __global__ void __launch_bounds__(128, 8)
nemochonk_moe_epilogue_reduce10_latent_up_wide_write_sm120a(
    const float* __restrict__ lat_acc_f32,
    const float* __restrict__ latent_norm_w,
    const __half* __restrict__ shared_mid_fp16,
    const uint8_t* __restrict__ latent_up_u8,
    const uint8_t* __restrict__ latent_up_sc,
    float latent_up_ts,
    const uint8_t* __restrict__ shared_w2_u8,
    const uint8_t* __restrict__ shared_w2_sc,
    float shared_w2_ts,
    const float* __restrict__ write_logits,
    const float* __restrict__ ret_logits,
    __nv_bfloat16* __restrict__ wide_streams) {
    pdl_wait_prior();
    __shared__ __align__(16) uint4 s_lat[108];
    __shared__ __align__(16) uint4 s_sh[576];
    __shared__ float s_ww[3];
    __shared__ float s_wr[3];
    __shared__ float s_wsq[4];
    __shared__ float s_inv;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        s_ww[0] = 2.0f * sigmoid_f32(write_logits[0]);
        s_ww[1] = 2.0f * sigmoid_f32(write_logits[1]);
        s_ww[2] = 2.0f * sigmoid_f32(write_logits[2]);
        s_wr[0] = 1.0f - 0.1f * sigmoid_f32(-ret_logits[0]);
        s_wr[1] = 1.0f - 0.1f * sigmoid_f32(-ret_logits[1]);
        s_wr[2] = 1.0f - 0.1f * sigmoid_f32(-ret_logits[2]);
    }

    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float local_sq = 0.0f;
    if (tid < 96) {
        #pragma unroll
        for (int e = 0; e < 10; ++e) {
            const float4* p4 = reinterpret_cast<const float4*>(lat_acc_f32 + e * 768);
            const float4 v0 = p4[tid * 2];
            const float4 v1 = p4[tid * 2 + 1];
            a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
            a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
        }
        local_sq = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w,
                   fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, a1.w * a1.w)))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
    if (lane == 0) s_wsq[warp] = local_sq;
    const uint4* sh4 = reinterpret_cast<const uint4*>(shared_mid_fp16);
    #pragma unroll
    for (int u = tid; u < 512; u += 128) s_sh[smem_pad_u4(u)] = sh4[u];
    __syncthreads();

    if (tid == 0) {
        s_inv = rsqrtf((s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]) * (1.0f / 768.0f) + 1e-5f);
    }
    __syncthreads();

    if (tid < 96) {
        const float inv = (latent_norm_w != nullptr) ? s_inv : 1.0f;
        const float4 nw0 = (latent_norm_w != nullptr) ? reinterpret_cast<const float4*>(latent_norm_w)[tid * 2] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 nw1 = (latent_norm_w != nullptr) ? reinterpret_cast<const float4*>(latent_norm_w)[tid * 2 + 1] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        uint4 out_h;
        __half2* h2 = reinterpret_cast<__half2*>(&out_h);
        h2[0] = __floats2half2_rn(a0.x * inv * nw0.x, a0.y * inv * nw0.y);
        h2[1] = __floats2half2_rn(a0.z * inv * nw0.z, a0.w * inv * nw0.w);
        h2[2] = __floats2half2_rn(a1.x * inv * nw1.x, a1.y * inv * nw1.y);
        h2[3] = __floats2half2_rn(a1.z * inv * nw1.z, a1.w * inv * nw1.w);
        s_lat[smem_pad_u4(tid)] = out_h;
    }
    __syncthreads();

    const int row = blockIdx.x * 4 + warp;
    if (row < 3072) {
        const uint4* lu_row = reinterpret_cast<const uint4*>(latent_up_u8 + (size_t)row * 384);
        const uint32_t* lu_sc = reinterpret_cast<const uint32_t*>(latent_up_sc + (size_t)row * 48);
        const uint4* sw_row = reinterpret_cast<const uint4*>(shared_w2_u8 + (size_t)row * 2048);
        const uint32_t* sw_sc = reinterpret_cast<const uint32_t*>(shared_w2_sc + (size_t)row * 256);

        uint4x2_sm120 sw0 = ld_cs_u8_v8(sw_row + (lane << 1));
        uint32_t sc0 = ld_cs_u32(sw_sc + lane);
        uint4x2_sm120 sw1 = ld_cs_u8_v8(sw_row + ((lane + 32) << 1));
        uint32_t sc1 = ld_cs_u32(sw_sc + (lane + 32));

        float acc_lat = 0.0f;
        if (lane < 12) {
            const uint4x2_sm120 raw2 = ld_cs_u8_v8(lu_row + (lane << 1));
            const uint32_t sc_u32 = ld_cs_u32(lu_sc + lane);
            const int xb0 = lane << 3;
            const int xb1 = xb0 + 4;
            acc_lat = dot32_nvfp4_smem_h2(
                raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu),
                s_lat[smem_pad_u4(xb0)], s_lat[smem_pad_u4(xb0 + 1)],
                s_lat[smem_pad_u4(xb0 + 2)], s_lat[smem_pad_u4(xb0 + 3)]);
            acc_lat += dot32_nvfp4_smem_h2(
                raw2.hi, static_cast<uint16_t>(sc_u32 >> 16),
                s_lat[smem_pad_u4(xb1)], s_lat[smem_pad_u4(xb1 + 1)],
                s_lat[smem_pad_u4(xb1 + 2)], s_lat[smem_pad_u4(xb1 + 3)]);
        }

        const int sxb0 = lane << 3;
        const int sxb1 = sxb0 + 4;
        float acc_sh = dot32_nvfp4_smem_h2(
            sw0.lo, static_cast<uint16_t>(sc0 & 0xFFFFu),
            s_sh[smem_pad_u4(sxb0)], s_sh[smem_pad_u4(sxb0 + 1)],
            s_sh[smem_pad_u4(sxb0 + 2)], s_sh[smem_pad_u4(sxb0 + 3)]);
        acc_sh += dot32_nvfp4_smem_h2(
            sw0.hi, static_cast<uint16_t>(sc0 >> 16),
            s_sh[smem_pad_u4(sxb1)], s_sh[smem_pad_u4(sxb1 + 1)],
            s_sh[smem_pad_u4(sxb1 + 2)], s_sh[smem_pad_u4(sxb1 + 3)]);

        const int sxb2 = (lane + 32) << 3;
        const int sxb3 = sxb2 + 4;
        acc_sh += dot32_nvfp4_smem_h2(
            sw1.lo, static_cast<uint16_t>(sc1 & 0xFFFFu),
            s_sh[smem_pad_u4(sxb2)], s_sh[smem_pad_u4(sxb2 + 1)],
            s_sh[smem_pad_u4(sxb2 + 2)], s_sh[smem_pad_u4(sxb2 + 3)]);
        acc_sh += dot32_nvfp4_smem_h2(
            sw1.hi, static_cast<uint16_t>(sc1 >> 16),
            s_sh[smem_pad_u4(sxb3)], s_sh[smem_pad_u4(sxb3 + 1)],
            s_sh[smem_pad_u4(sxb3 + 2)], s_sh[smem_pad_u4(sxb3 + 3)]);

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc_lat += __shfl_xor_sync(0xffffffffu, acc_lat, off);
            acc_sh += __shfl_xor_sync(0xffffffffu, acc_sh, off);
        }
        if (lane == 0) {
            const float delta = fmaf(acc_lat, latent_up_ts, acc_sh * shared_w2_ts);
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const float prev = __bfloat162float(wide_streams[s * 3072 + row]);
                wide_streams[s * 3072 + row] = __float2bfloat16(fmaf(s_wr[s], prev, s_ww[s] * delta));
            }
        }
    }
    pdl_launch_dependents();
}
