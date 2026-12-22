#include "h200_engine_api.h"
#include "gdp_batch_sm90a.cuh"
#include "prefill_plan_sm90a.cuh"
#include "common_sm90a.cuh"
#include "bulk_copy_sm90a.cuh"
#include "tensor_core_sm90a.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <atomic>

namespace {

constexpr int kMaxKey = 128;
constexpr int kMaxValue = 64;
constexpr int kChunk = 32;
constexpr int kUpdates = 3 * kChunk;
constexpr int kThreads = 128;
constexpr int kGramStride = 97;
constexpr int kKqStride = 33;
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr uint32_t kBf16TileBytes = 64u * 64u * static_cast<uint32_t>(sizeof(uint16_t));

__device__ __forceinline__ float bf16_value(const uint16_t* ptr, size_t index) {
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[index]);
}

__device__ __forceinline__ float bf16_bits(uint16_t bits) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
}

__device__ __forceinline__ float norm_weight_value(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float sigmoid(float x) {
    const float e = expf(-fabsf(x));
    const float num = x >= 0.0f ? 1.0f : e;
    return num / (1.0f + e);
}

__device__ __forceinline__ float silu(float x) {
    return x * sigmoid(x);
}

__device__ __forceinline__ float log_decay(float decay, float a_log, float dt_bias) {
    const float x = decay + dt_bias;
    const float softplus = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
    return fmaxf(-20.0f, -expf(a_log) * softplus);
}

__device__ __forceinline__ int fast_div3_u96(int u) {
    return (u * 21846) >> 16;
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 0f3F800000;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ float4 ld_f4(const float* ptr) {
    float4 v;
    asm("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_nc_f4(const float* ptr) {
    float4 v;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_nc_u2(const uint16_t* ptr) {
    uint2 v;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_nc_u32(const uint16_t* ptr) {
    uint32_t v;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_f4(float* ptr, float4 v) {
    asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory");
}

__device__ __forceinline__ void st_f2(float* ptr, float2 v) {
    asm volatile("st.global.v2.f32 [%0], {%1, %2};"
        :: "l"(ptr), "f"(v.x), "f"(v.y)
        : "memory");
}

__device__ __forceinline__ void st_f4_evict_first(float* ptr, float4 v, uint64_t policy) {
    asm volatile(
        "st.global.L1::no_allocate.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;"
        :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(policy)
        : "memory");
}

__device__ __forceinline__ float4 ld_sh_f4(const float* ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    float4 v;
    asm("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "r"(addr));
    return v;
}

__device__ __forceinline__ void st_sh_f4(float* ptr, float4 v) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "r"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
        : "memory");
}

__device__ __forceinline__ float4 load_conv_w(const float* weight, size_t ch, int aligned_w) {
    if (aligned_w) {
        return ld_nc_f4(weight + ch * 4u);
    }
    const float* p = weight + ch * 4u;
    return make_float4(__ldg(p), __ldg(p + 1u), __ldg(p + 2u), __ldg(p + 3u));
}

template <bool AddZero = false>
__device__ __forceinline__ float conv4_silu(
    float4 w, uint16_t x0, uint16_t x1, uint16_t x2, uint16_t x3
) {
    float acc = AddZero ? fmaf(w.x, bf16_bits(x0), 0.0f) : w.x * bf16_bits(x0);
    acc = fmaf(w.y, bf16_bits(x1), acc);
    acc = fmaf(w.z, bf16_bits(x2), acc);
    acc = fmaf(w.w, bf16_bits(x3), acc);
    return silu(acc);
}

__device__ __forceinline__ float conv4_silu_f(
    float4 w, float x0, float x1, float x2, float x3
) {
    float acc = w.x * x0;
    acc = fmaf(w.y, x1, acc);
    acc = fmaf(w.z, x2, acc);
    acc = fmaf(w.w, x3, acc);
    return silu(acc);
}

__device__ __forceinline__ uint16_t raw_bits(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    int heads, int key_dim, int value_dim, int token, int channel
) {
    const int q_stride = heads * key_dim;
    const int v_stride = heads * value_dim;
    if (channel < q_stride) {
        return q[static_cast<size_t>(token) * q_stride + channel];
    }
    if (channel < 4 * q_stride) {
        return k[static_cast<size_t>(token) * 3 * q_stride + channel - q_stride];
    }
    return v[static_cast<size_t>(token) * 3 * v_stride + channel - 4 * q_stride];
}

__device__ __forceinline__ float conv_value(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const float* weight, const uint16_t* history, int heads,
    int key_dim, int value_dim, int conv_len, int token, int channel
) {
    float acc = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int source = token - 3 + tap;
        const float x = source >= 0
            ? bf16_bits(raw_bits(q, k, v, heads, key_dim, value_dim, source, channel))
            : bf16_value(history, static_cast<size_t>(channel) * conv_len + conv_len + source);
        acc = fmaf(weight[static_cast<size_t>(channel) * 4u + tap], x, acc);
    }
    return silu(acc);
}

template <int Rows>
__device__ __forceinline__ void warp_reduce_sum_multi(float (&vals)[Rows]) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int j = 0; j < Rows; ++j) {
            vals[j] += __shfl_xor_sync(0xffffffffu, vals[j], offset);
        }
    }
}

template <int Stride>
__device__ __forceinline__ void pack_f32_to_bf16_sw128_stride(
    const float* src, uint8_t* dst_tile, int rows, int key_dim, int k_off
) {
    for (int chunk_idx = static_cast<int>(threadIdx.x); chunk_idx < 64 * 8; chunk_idx += Stride) {
        const int row = chunk_idx >> 3;
        const int c = chunk_idx & 7;
        const int sw_c = c ^ (row & 7);
        uint32_t words[4] = {0u, 0u, 0u, 0u};
        if (row < rows) {
            const float* src_row = src + row * kMaxKey + k_off + c * 8;
            if (key_dim == 128) {
                const float4 a = ld_sh_f4(src_row);
                const float4 b = ld_sh_f4(src_row + 4);
                const __nv_bfloat162 p0 = h200_f32x2_to_bf16x2(a.x, a.y);
                const __nv_bfloat162 p1 = h200_f32x2_to_bf16x2(a.z, a.w);
                const __nv_bfloat162 p2 = h200_f32x2_to_bf16x2(b.x, b.y);
                const __nv_bfloat162 p3 = h200_f32x2_to_bf16x2(b.z, b.w);
                words[0] = *reinterpret_cast<const uint32_t*>(&p0);
                words[1] = *reinterpret_cast<const uint32_t*>(&p1);
                words[2] = *reinterpret_cast<const uint32_t*>(&p2);
                words[3] = *reinterpret_cast<const uint32_t*>(&p3);
            } else {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int col = k_off + c * 8 + p * 2;
                    const float x = col < key_dim ? src_row[p * 2] : 0.0f;
                    const float y = (col + 1) < key_dim ? src_row[p * 2 + 1] : 0.0f;
                    const __nv_bfloat162 packed = h200_f32x2_to_bf16x2(x, y);
                    words[p] = *reinterpret_cast<const uint32_t*>(&packed);
                }
            }
        }
        const uint32_t byte_off = static_cast<uint32_t>(
            (row >> 3) * 1024 + (row & 7) * 128 + sw_c * 16);
        h200_store_u4(dst_tile + byte_off, make_uint4(words[0], words[1], words[2], words[3]));
    }
}

struct GdpSnapIds {
    int32_t id[5];
};

template <bool Strided>
__device__ __forceinline__ uint2 gdp_load_qk(const uint16_t* p) {
    if constexpr (Strided) {
        return make_uint2(static_cast<uint32_t>(__ldg(p)) | (static_cast<uint32_t>(__ldg(p + 32)) << 16),
            static_cast<uint32_t>(__ldg(p + 64)) | (static_cast<uint32_t>(__ldg(p + 96)) << 16));
    }
    return ld_nc_u2(p);
}

__device__ __forceinline__ void gdp_store_scalar(float* dst, float4 v) {
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
}

template <int RowsPerWarp, bool Strided = false>
__global__ void __launch_bounds__(kThreads) gdp_decode_steps_snap_128x64_kernel(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* gate,
    const float* decay, const float* beta_logits, const float* a_log, const float* dt_bias,
    const float* weight, float* recurrent, const uint16_t* history, float* output,
    const __grid_constant__ GdpSnapIds snaps, float* recurrent_snaps, size_t recurrent_snap_stride_floats,
    int max_snaps, int steps, int heads, int conv_len, H200GdpLayer layer
) {
    constexpr int kVTile = RowsPerWarp * 4;
    const H200GdpDecode* request = nullptr;
    if constexpr (Strided) {
        if (layer.sequences) {
            request = layer.sequences + blockIdx.z;
            steps = min(static_cast<int>(request->steps), steps);
            if (!steps || !request->recurrent || !request->conv) return;
            recurrent = request->recurrent + layer.recurrent_offset;
            history = request->conv + layer.conv_offset;
            const size_t first = static_cast<size_t>(request->first_row) * heads;
            q += first * 128;
            k += first * 384;
            v += first * 192;
            gate += first * 64;
            output += first * 64;
            decay += first;
            beta_logits += first * 3;
        }
    }
    const bool rec_aligned = !Strided || ((reinterpret_cast<uintptr_t>(recurrent) & 15u) == 0u);
    const bool snap_aligned = !Strided || ((recurrent_snap_stride_floats & 3u) == 0u);
    const bool weight_aligned = !Strided || ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u);

    __shared__ __align__(16) float sq_sk[2][4][128];
    __shared__ float sv[2][3 * kVTile];

    const int head = static_cast<int>(blockIdx.x);
    const int v_tile_base = static_cast<int>(blockIdx.y) * kVTile;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_stride = heads * 128;
    const int k_stride = q_stride * 3;
    const int v_stride = heads * 192;
    const int v_local_base = warp * RowsPerWarp;
    const size_t head_state_base = static_cast<size_t>(head) * 64u * 128u;
    const uint64_t evict_policy = make_evict_first_policy();

    float4 st[RowsPerWarp];
    #pragma unroll
    for (int j = 0; j < RowsPerWarp; ++j) {
        const int v_row = v_tile_base + v_local_base + j;
        if (v_row < 64) {
            const float* src = recurrent + head_state_base + static_cast<size_t>(v_row) * 128u + lane * 4;
            st[j] = rec_aligned ? ld_f4(src) : make_float4(src[0], src[1], src[2], src[3]);
        } else {
            st[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const int col = Strided ? lane : lane * 4;
    const int qk_ch_base = warp == 0
        ? (head * 128 + col)
        : (q_stride + (head * 3 + (warp - 1)) * 128 + col);
    const uint16_t* qk_raw_base = warp == 0
        ? (q + head * 128 + col)
        : (k + (head * 3 + (warp - 1)) * 128 + col);
    const int qk_raw_stride = warp == 0 ? q_stride : k_stride;

    const int h_off = conv_len - 3;
    float4 w_qk[4];
    uint16_t h0[4];
    uint16_t h1[4];
    uint16_t h2[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const size_t ch = static_cast<size_t>(qk_ch_base + c * (Strided ? 32 : 1));
        w_qk[c] = load_conv_w(weight, ch, weight_aligned);
        const uint16_t* hp = history + ch * conv_len + h_off;
        h0[c] = __ldg(hp);
        h1[c] = __ldg(hp + 1);
        h2[c] = __ldg(hp + 2);
    }

    const bool active_v_load = tid < 3 * kVTile;
    int vr_load = 0;
    int vd_load = 0;
    float4 w_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint16_t vh0 = 0u;
    uint16_t vh1 = 0u;
    uint16_t vh2 = 0u;
    if (active_v_load) {
        vr_load = tid < kVTile ? 0 : (tid < 2 * kVTile ? 1 : 2);
        const int vl = tid - vr_load * kVTile;
        vd_load = v_tile_base + vl;
        if (vd_load < 64) {
            const size_t ch = static_cast<size_t>(4 * q_stride + (head * 3 + vr_load) * 64 + vd_load);
            w_v = load_conv_w(weight, ch, weight_aligned);
            const uint16_t* hp = history + ch * conv_len + h_off;
            vh0 = __ldg(hp);
            vh1 = __ldg(hp + 1);
            vh2 = __ldg(hp + 2);
        }
    }

    const float a_log_h = __ldg(a_log + head);
    const float dt_bias_h = __ldg(dt_bias + head);

    uint2 raw_pair_cur = gdp_load_qk<Strided>(qk_raw_base);
    uint16_t vx_cur = 0u;
    if (active_v_load && vd_load < 64) {
        vx_cur = __ldg(v + (head * 3 + vr_load) * 64 + vd_load);
    }
    float decay_cur = __ldg(decay + head);
    float b0_cur = __ldg(beta_logits + head * 3);
    float b1_cur = __ldg(beta_logits + head * 3 + 1);
    float b2_cur = __ldg(beta_logits + head * 3 + 2);

    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        uint2 raw_pair_nxt = raw_pair_cur;
        uint16_t vx_nxt = vx_cur;
        float decay_nxt = decay_cur;
        float b0_nxt = b0_cur;
        float b1_nxt = b1_cur;
        float b2_nxt = b2_cur;
        if (s + 1 < steps) {
            const size_t sn = static_cast<size_t>(s + 1);
            raw_pair_nxt = gdp_load_qk<Strided>(qk_raw_base + sn * qk_raw_stride);
            if (active_v_load && vd_load < 64) {
                vx_nxt = __ldg(v + sn * v_stride + (head * 3 + vr_load) * 64 + vd_load);
            }
            const size_t db_nxt = sn * heads + head;
            decay_nxt = __ldg(decay + db_nxt);
            const size_t beta_nxt = db_nxt * 3u;
            b0_nxt = __ldg(beta_logits + beta_nxt);
            b1_nxt = __ldg(beta_logits + beta_nxt + 1u);
            b2_nxt = __ldg(beta_logits + beta_nxt + 2u);
        }

        const uint16_t xr[4] = {
            static_cast<uint16_t>(raw_pair_cur.x & 0xffffu),
            static_cast<uint16_t>(raw_pair_cur.x >> 16),
            static_cast<uint16_t>(raw_pair_cur.y & 0xffffu),
            static_cast<uint16_t>(raw_pair_cur.y >> 16)
        };
        float xf[4];
        float norm_sq = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float val = conv4_silu<Strided>(w_qk[c], h0[c], h1[c], h2[c], xr[c]);
            xf[c] = val;
            norm_sq = fmaf(val, val, norm_sq);
            h0[c] = h1[c];
            h1[c] = h2[c];
            h2[c] = xr[c];
        }
        norm_sq = h200_warp_reduce_sum(norm_sq);
        const float scale = (1.0f / sqrtf(fmaxf(norm_sq, 1e-12f))) * (warp == 0 ? kInvSqrt128 : 1.0f);
        if constexpr (Strided) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                sq_sk[buf][warp][lane + 32 * c] = xf[c] * scale;
            }
        } else {
            st_sh_f4(&sq_sk[buf][warp][lane * 4],
                make_float4(xf[0] * scale, xf[1] * scale, xf[2] * scale, xf[3] * scale));
        }

        if (active_v_load) {
            float sval = 0.0f;
            if (vd_load < 64) {
                sval = conv4_silu<Strided>(w_v, vh0, vh1, vh2, vx_cur);
                vh0 = vh1;
                vh1 = vh2;
                vh2 = vx_cur;
            }
            sv[buf][tid] = sval;
        }

        const float dval = expf(log_decay(decay_cur, a_log_h, dt_bias_h));
        const float bs[3] = {sigmoid(b0_cur), sigmoid(b1_cur), sigmoid(b2_cur)};
        const size_t out_step_base = (static_cast<size_t>(s) * heads + head) * 64u;
        uint16_t gate_cur[RowsPerWarp];
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < RowsPerWarp; ++j) {
                const int v_row = v_tile_base + v_local_base + j;
                gate_cur[j] = v_row < 64 ? __ldg(gate + out_step_base + v_row) : 0u;
            }
        }
        __syncthreads();

        const float4 qv = ld_sh_f4(&sq_sk[buf][0][lane * 4]);
        float4 kv[3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            kv[r] = ld_sh_f4(&sq_sk[buf][r + 1][lane * 4]);
        }

        #pragma unroll
        for (int j = 0; j < RowsPerWarp; ++j) {
            st[j].x *= dval;
            st[j].y *= dval;
            st[j].z *= dval;
            st[j].w *= dval;
        }

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            float dots[RowsPerWarp];
            #pragma unroll
            for (int j = 0; j < RowsPerWarp; ++j) {
                dots[j] = fmaf(
                    st[j].x, kv[r].x,
                    fmaf(st[j].y, kv[r].y, fmaf(st[j].z, kv[r].z, st[j].w * kv[r].w)));
            }
            warp_reduce_sum_multi(dots);
            #pragma unroll
            for (int j = 0; j < RowsPerWarp; ++j) {
                const float delta = bs[r] * (sv[buf][r * kVTile + v_local_base + j] - dots[j]);
                st[j].x = fmaf(delta, kv[r].x, st[j].x);
                st[j].y = fmaf(delta, kv[r].y, st[j].y);
                st[j].z = fmaf(delta, kv[r].z, st[j].z);
                st[j].w = fmaf(delta, kv[r].w, st[j].w);
            }
        }

        float out_dots[RowsPerWarp];
        #pragma unroll
        for (int j = 0; j < RowsPerWarp; ++j) {
            out_dots[j] = fmaf(
                st[j].x, qv.x,
                fmaf(st[j].y, qv.y, fmaf(st[j].z, qv.z, st[j].w * qv.w)));
        }
        warp_reduce_sum_multi(out_dots);

        const int snap = request ? request->snaps[s] : snaps.id[s];
        const bool write_snap = (recurrent_snaps != nullptr && snap >= 0 && snap < max_snaps);
        const size_t snap_base = write_snap
            ? static_cast<size_t>(snap) * recurrent_snap_stride_floats
            : 0u;

        #pragma unroll
        for (int j = 0; j < RowsPerWarp; ++j) {
            const int v_row = v_tile_base + v_local_base + j;
            if (v_row < 64) {
                if (lane == 0) {
                    output[out_step_base + v_row] = out_dots[j] * silu(bf16_bits(gate_cur[j]));
                }
                if (write_snap) {
                    float* dst = recurrent_snaps + snap_base + head_state_base +
                        static_cast<size_t>(v_row) * 128u + lane * 4;
                    if (snap_aligned) st_f4_evict_first(dst, st[j], evict_policy);
                    else gdp_store_scalar(dst, st[j]);
                }
            }
        }

        raw_pair_cur = raw_pair_nxt;
        vx_cur = vx_nxt;
        decay_cur = decay_nxt;
        b0_cur = b0_nxt;
        b1_cur = b1_nxt;
        b2_cur = b2_nxt;
    }

    #pragma unroll
    for (int j = 0; j < RowsPerWarp; ++j) {
        const int v_row = v_tile_base + v_local_base + j;
        if (v_row < 64) {
            float* dst = recurrent + head_state_base + static_cast<size_t>(v_row) * 128u + lane * 4;
            if (rec_aligned) st_f4(dst, st[j]);
            else gdp_store_scalar(dst, st[j]);
        }
    }
}

__device__ __forceinline__ void gdp_publish_channel(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* history,
    uint16_t* conv_snaps, size_t conv_snap_stride_u16, const H200GdpDecode* request,
    const GdpSnapIds* snaps, int max_snaps, int channel, int steps, int heads, int conv_len
) {
    const int q_stride = heads * 128;
    const int k_stride = 3 * q_stride;
    const int v_stride = 3 * heads * 64;
    const uint16_t* raw_ptr = channel < q_stride
        ? (q + channel)
        : (channel < 4 * q_stride
            ? (k + (channel - q_stride))
            : (v + (channel - 4 * q_stride)));
    const int raw_stride = channel < q_stride
        ? q_stride
        : (channel < 4 * q_stride ? k_stride : v_stride);
    const size_t ch_base = static_cast<size_t>(channel) * conv_len;
    if (conv_len == 6 && (reinterpret_cast<uintptr_t>(history) & 3u) == 0u &&
        (!conv_snaps || ((reinterpret_cast<uintptr_t>(conv_snaps) & 3u) == 0u && !(conv_snap_stride_u16 & 1u)))) {
        auto* words = reinterpret_cast<uint32_t*>(history + ch_base);
        uint32_t a = words[0], b = words[1], c = words[2];
        for (int s = 0; s < steps; ++s) {
            const uint32_t x = __ldg(raw_ptr + static_cast<size_t>(s) * raw_stride);
            a = __funnelshift_r(a, b, 16);
            b = __funnelshift_r(b, c, 16);
            c = __funnelshift_r(c, x, 16);
            if (conv_snaps) {
                const int snap = request ? request->snaps[s] : snaps->id[s];
                if (snap >= 0 && snap < max_snaps) {
                    auto* dst = reinterpret_cast<uint32_t*>(conv_snaps + static_cast<size_t>(snap) * conv_snap_stride_u16 + ch_base);
                    dst[0] = a;
                    dst[1] = b;
                    dst[2] = c;
                }
            }
        }
        words[0] = a;
        words[1] = b;
        words[2] = c;
        return;
    }
    uint16_t window[8] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < conv_len) window[i] = history[ch_base + conv_len - i - 1];
    }
    for (int s = 0; s < steps; ++s) {
        #pragma unroll
        for (int i = 7; i > 0; --i) window[i] = window[i - 1];
        window[0] = __ldg(raw_ptr + static_cast<size_t>(s) * raw_stride);
        if (conv_snaps) {
            const int snap = request ? request->snaps[s] : snaps->id[s];
            if (snap >= 0 && snap < max_snaps) {
                uint16_t* dst = conv_snaps + static_cast<size_t>(snap) * conv_snap_stride_u16 + ch_base;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < conv_len) dst[conv_len - i - 1] = window[i];
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < conv_len) history[ch_base + conv_len - i - 1] = window[i];
    }
}

template <bool Batched>
__global__ void __launch_bounds__(256) gdp_norm_conv_snap_kernel(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const float* output_norm_weight, float* output, uint16_t* history,
    const __grid_constant__ GdpSnapIds snaps, uint16_t* conv_snaps, size_t conv_snap_stride_u16,
    int max_snaps, int steps, int heads, int channels, int conv_len, int conv_ctas, H200GdpLayer layer
) {
    constexpr int value_dim = 64;
    const H200GdpDecode* request = nullptr;
    if constexpr (Batched) {
        request = layer.sequences + blockIdx.y;
        steps = min(static_cast<int>(request->steps), steps);
        if (!steps || !request->recurrent || !request->conv) return;
        history = request->conv + layer.conv_offset;
        const size_t first = static_cast<size_t>(request->first_row) * heads;
        q += first * 128;
        k += first * 384;
        v += first * 192;
        output += first * 64;
    }
    if (static_cast<int>(blockIdx.x) < conv_ctas) {
        const int channel = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
        if (channel >= channels) {
            return;
        }
        gdp_publish_channel(q, k, v, history, conv_snaps, conv_snap_stride_u16, request,
            &snaps, max_snaps, channel, steps, heads, conv_len);
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int item = (static_cast<int>(blockIdx.x) - conv_ctas) * 8 + warp;
    if (item >= steps * heads) {
        return;
    }
    const int s = item / heads;
    const int head = item - s * heads;
    const size_t out_base = (static_cast<size_t>(s) * heads + head) * value_dim;
    const size_t norm_base = static_cast<size_t>(head) * value_dim;
    if ((reinterpret_cast<uintptr_t>(output) & 7u) == 0u) {
        const float2 x = *reinterpret_cast<const float2*>(output + out_base + lane * 2);
        const float sq_sum = h200_warp_reduce_sum(fmaf(x.x, x.x, x.y * x.y));
        const float ni = 1.0f / sqrtf(sq_sum * (1.0f / 64.0f) + 1e-5f);
        const float w0 = norm_weight_value(__ldg(output_norm_weight + norm_base + lane * 2));
        const float w1 = norm_weight_value(__ldg(output_norm_weight + norm_base + lane * 2 + 1));
        st_f2(output + out_base + lane * 2, make_float2(x.x * ni * w0, x.y * ni * w1));
        return;
    }
    float vals[2] = {0.0f, 0.0f};
    float sq_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int d = lane + j * 32;
        if (d < value_dim) {
            const float x = output[out_base + d];
            vals[j] = x;
            sq_sum = fmaf(x, x, sq_sum);
        }
    }
    sq_sum = h200_warp_reduce_sum(sq_sum);
    const float ni = 1.0f / sqrtf(sq_sum / static_cast<float>(value_dim) + 1e-5f);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int d = lane + j * 32;
        if (d < value_dim) {
            output[out_base + d] = vals[j] * ni *
                norm_weight_value(__ldg(output_norm_weight + norm_base + d));
        }
    }
}

__global__ void __launch_bounds__(kThreads) gdp_decode_scalar_kernel(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* gate,
    const float* decay, const float* beta_logits, const float* a_log, const float* dt_bias,
    const float* output_norm_weight, const float* weight, float* recurrent,
    const uint16_t* history, float* output,
    int heads, int key_dim, int value_dim, int conv_len
) {
    __shared__ float sq[kMaxKey];
    __shared__ float sk[3 * kMaxKey];
    __shared__ float sv[3 * kMaxValue];
    __shared__ float raw[kMaxValue];
    __shared__ float inv[4];
    __shared__ float beta[3];
    __shared__ float decay_value;
    __shared__ float norm_inv;

    const int head = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_stride = heads * key_dim;

    for (int i = tid; i < key_dim; i += kThreads) {
        sq[i] = conv_value(q, k, v, weight, history, heads, key_dim, value_dim, conv_len,
                           0, head * key_dim + i);
    }
    for (int i = tid; i < 3 * key_dim; i += kThreads) {
        const int r = i / key_dim;
        const int d = i - r * key_dim;
        sk[i] = conv_value(q, k, v, weight, history, heads, key_dim, value_dim, conv_len,
                           0, q_stride + (head * 3 + r) * key_dim + d);
    }
    for (int i = tid; i < 3 * value_dim; i += kThreads) {
        const int r = i / value_dim;
        const int d = i - r * value_dim;
        sv[i] = conv_value(q, k, v, weight, history, heads, key_dim, value_dim, conv_len,
                           0, 4 * q_stride + (head * 3 + r) * value_dim + d);
    }
    __syncthreads();

    {
        const float* ptr = warp == 0 ? sq : sk + (warp - 1) * kMaxKey;
        float sum = 0.0f;
        for (int i = lane; i < key_dim; i += 32) {
            sum = fmaf(ptr[i], ptr[i], sum);
        }
        sum = h200_warp_reduce_sum(sum);
        if (lane == 0) {
            inv[warp] = 1.0f / sqrtf(fmaxf(sum, 1e-12f));
        }
    }
    if (tid == 0) {
        decay_value = expf(log_decay(decay[head], a_log[head], dt_bias[head]));
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            beta[r] = sigmoid(beta_logits[head * 3 + r]);
        }
    }
    __syncthreads();

    const float q_scale = inv[0] * (1.0f / sqrtf(static_cast<float>(key_dim)));
    for (int i = tid; i < key_dim; i += kThreads) {
        sq[i] *= q_scale;
    }
    for (int i = tid; i < 3 * key_dim; i += kThreads) {
        sk[i] *= inv[1 + i / key_dim];
    }
    __syncthreads();

    for (int v_row = warp; v_row < value_dim; v_row += 4) {
        const size_t base = (static_cast<size_t>(head) * value_dim + v_row) * key_dim;
        float st[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = lane + j * 32;
            if (i < key_dim) {
                st[j] = recurrent[base + i] * decay_value;
            }
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = lane + j * 32;
                if (i < key_dim) {
                    dot = fmaf(st[j], sk[r * kMaxKey + i], dot);
                }
            }
            dot = h200_warp_reduce_sum(dot);
            const float delta = beta[r] * (sv[r * kMaxValue + v_row] - dot);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = lane + j * 32;
                if (i < key_dim) {
                    st[j] = fmaf(delta, sk[r * kMaxKey + i], st[j]);
                }
            }
        }
        float out_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = lane + j * 32;
            if (i < key_dim) {
                out_dot = fmaf(st[j], sq[i], out_dot);
                recurrent[base + i] = st[j];
            }
        }
        out_dot = h200_warp_reduce_sum(out_dot);
        if (lane == 0) {
            raw[v_row] = out_dot;
        }
    }
    __syncthreads();

    for (int v_row = tid; v_row < value_dim; v_row += kThreads) {
        const size_t output_index = static_cast<size_t>(head) * value_dim + v_row;
        raw[v_row] *= silu(bf16_value(gate, output_index));
    }
    __syncthreads();

    if (warp == 0) {
        float sq_sum = 0.0f;
        for (int i = lane; i < value_dim; i += 32) {
            sq_sum = fmaf(raw[i], raw[i], sq_sum);
        }
        sq_sum = h200_warp_reduce_sum(sq_sum);
        if (lane == 0) {
            norm_inv = 1.0f / sqrtf(sq_sum / static_cast<float>(value_dim) + 1e-5f);
        }
    }
    __syncthreads();

    const float ni = norm_inv;
    for (int v_row = tid; v_row < value_dim; v_row += kThreads) {
        const size_t output_index = static_cast<size_t>(head) * value_dim + v_row;
        output[output_index] = raw[v_row] * ni *
            norm_weight_value(output_norm_weight[output_index]);
    }
}

__device__ __forceinline__ void store_wgmma_block(
    float (&acc)[32], float* dst, int dst_stride, int row_off, int col_off,
    int max_rows, int max_cols, int warp, int group, int quad
) {
    const int r0 = warp * 16 + group;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int block = 0; block < 8; ++block) {
        const int c0 = block * 8 + quad * 2;
        const int c1 = c0 + 1;
        if (r0 + row_off < max_rows) {
            if (c0 + col_off < max_cols) dst[(r0 + row_off) * dst_stride + c0 + col_off] = acc[block * 4];
            if (c1 + col_off < max_cols) dst[(r0 + row_off) * dst_stride + c1 + col_off] = acc[block * 4 + 1];
        }
        if (r1 + row_off < max_rows) {
            if (c0 + col_off < max_cols) dst[(r1 + row_off) * dst_stride + c0 + col_off] = acc[block * 4 + 2];
            if (c1 + col_off < max_cols) dst[(r1 + row_off) * dst_stride + c1 + col_off] = acc[block * 4 + 3];
        }
    }
}

template <int FirstScaleD>
__device__ __forceinline__ void wgmma_bf16_accum_tile_4(
    float (&acc)[32], const uint8_t* a_tile, const uint8_t* b_tile
) {
    h200_tensor::mma_bf16_m64n64k16_ss<FirstScaleD>(
        acc,
        h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
        h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
    h200_tensor::mma_bf16_m64n64k16_ss<1>(
        acc,
        h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
        h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
    h200_tensor::mma_bf16_m64n64k16_ss<1>(
        acc,
        h200_tensor::descriptor_sw128(a_tile + 64u, 16u, 1024u),
        h200_tensor::descriptor_sw128(b_tile + 64u, 16u, 1024u));
    h200_tensor::mma_bf16_m64n64k16_ss<1>(
        acc,
        h200_tensor::descriptor_sw128(a_tile + 96u, 16u, 1024u),
        h200_tensor::descriptor_sw128(b_tile + 96u, 16u, 1024u));
}

__device__ __forceinline__ float read_sw128_bf16(const uint8_t* tile, int row, int col) {
    const int box = col >> 6;
    const int c_in = col & 63;
    const int vec = c_in >> 3;
    const int elem = c_in & 7;
    const int sw_vec = vec ^ (row & 7);
    const uint32_t off = static_cast<uint32_t>(box * 4096 + (row >> 3) * 1024 + (row & 7) * 128 + sw_vec * 16 + elem * 2);
    return bf16_bits(*reinterpret_cast<const uint16_t*>(tile + off));
}

__device__ __forceinline__ void issue_vsplit_qkv_tma(
    uint8_t* tma_stage, uint64_t* tma_bar,
    const CUtensorMap* q_map, const CUtensorMap* k_map, const CUtensorMap* v_map,
    int head, int base_token
) {
    constexpr uint32_t kQkvTxBytes = 11u * 4096u;
    uint8_t* q_tile = tma_stage;
    uint8_t* k_tile = q_tile + 2u * 4096u;
    uint8_t* v_tile = k_tile + 6u * 4096u;
    h200_mbarrier_expect_tx(tma_bar, kQkvTxBytes);
    const uint32_t y = static_cast<uint32_t>(base_token);
    const uint32_t qx = static_cast<uint32_t>(head * 128);
    h200_tma_tensor_2d(q_tile, q_map, qx, y, tma_bar);
    h200_tma_tensor_2d(q_tile + 4096u, q_map, qx + 64u, y, tma_bar);
    const uint32_t kx = static_cast<uint32_t>(head * 384);
    #pragma unroll
    for (uint32_t b = 0u; b < 6u; ++b) {
        h200_tma_tensor_2d(k_tile + b * 4096u, k_map, kx + b * 64u, y, tma_bar);
    }
    const uint32_t vx = static_cast<uint32_t>(head * 192);
    #pragma unroll
    for (uint32_t b = 0u; b < 3u; ++b) {
        h200_tma_tensor_2d(v_tile + b * 4096u, v_map, vx + b * 64u, y, tma_bar);
    }
}

__device__ __forceinline__ float gdp_state_dot(
    float4 a, float4 b, const float* row, int lane
) {
    const float4 x = ld_sh_f4(row + lane * 4);
    const float4 y = ld_sh_f4(row + lane * 4 + 64);
    float dot = fmaf(a.x, x.x, fmaf(a.y, x.y, fmaf(a.z, x.z, a.w * x.w)));
    return fmaf(b.x, y.x, fmaf(b.y, y.y, fmaf(b.z, y.z, fmaf(b.w, y.w, dot))));
}

__device__ __forceinline__ void gdp_solve_updates(
    float (&owned)[6], float4 st0, float4 st1, int update_count, int lane, int value,
    const float* sk, const float* sv, const float* gram, const float* exp_lg_tok
) {
    #pragma unroll
    for (int slab = 0; slab < 6; ++slab) {
        float current = 0.0f;
        const int count = min(16, update_count - 16 * slab);
        #pragma unroll 4
        for (int col = 0; col < count; ++col) {
            const int n = slab * 16 + col;
            float dot = gdp_state_dot(st0, st1, sk + n * kMaxKey, lane);
            float sub = 0.0f;
            #pragma unroll
            for (int prior = 0; prior < slab; ++prior) {
                sub = fmaf(-owned[prior], gram[(prior * 16 + lane) * kGramStride + n], sub);
            }
            if (lane < col) {
                sub = fmaf(-current, gram[(slab * 16 + lane) * kGramStride + n], sub);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
                sub += __shfl_xor_sync(0xffffffffu, sub, off);
            }
            if (lane == col) {
                current = fmaf(-exp_lg_tok[fast_div3_u96(n)], dot, sv[n * 16 + value]) + sub;
            }
        }
        owned[slab] = current;
    }
}

__global__ void __launch_bounds__(256) gdp_prefill_vsplit_kernel(
    __grid_constant__ const CUtensorMap q_map,
    __grid_constant__ const CUtensorMap k_map,
    __grid_constant__ const CUtensorMap v_map,
    const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* gate,
    const float* decay, const float* beta_logits, const float* a_log, const float* dt_bias,
    const float* weight, float* recurrent,
    const uint16_t* history, float* output,
    int tokens, int heads, int conv_len, int aligned_f4, int aligned_w, int use_tma
) {
    constexpr int kVsThreads = 256;
    constexpr int kVTile = 16;
    constexpr int kKeyDim = 128;
    constexpr int kValDim = 64;

    extern __shared__ uint8_t raw_smem[];
    const uint32_t raw_addr = static_cast<uint32_t>(__cvta_generic_to_shared(raw_smem));
    const uint32_t pad = ((raw_addr + 1023u) & ~1023u) - raw_addr;
    uint8_t* aligned_smem = raw_smem + pad;

    uint8_t* sk_bf16_0 = aligned_smem;
    uint8_t* sk_bf16_1 = sk_bf16_0 + kBf16TileBytes;
    uint8_t* sq_bf16 = sk_bf16_1 + kBf16TileBytes;
    float* state_smem = reinterpret_cast<float*>(aligned_smem + 3u * kBf16TileBytes);
    float* sk = state_smem + kVTile * kMaxKey;
    float* sq = sk + kUpdates * kMaxKey;
    float* sv = sq + kChunk * kMaxKey;
    const uint32_t gram_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sv + kUpdates * kVTile));
    const uint32_t gram_pad = ((gram_addr + 1023u) & ~1023u) - gram_addr;
    float* gram = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sv + kUpdates * kVTile) + gram_pad);
    float* kq = gram + kUpdates * kGramStride;
    float* inv = kq + kUpdates * kKqStride;
    float* beta = inv + kChunk + kUpdates;
    float* lg_tok = beta + kUpdates;
    float* exp_diff = lg_tok + kChunk;
    float* tail_scale = exp_diff + kChunk * kChunk;
    float* exp_lg_tok = tail_scale + kUpdates;
    uint64_t* tma_bar = reinterpret_cast<uint64_t*>(exp_lg_tok + kChunk);
    uint8_t* tma_raw = reinterpret_cast<uint8_t*>(tma_bar + 1);
    const uint32_t tma_addr = static_cast<uint32_t>(__cvta_generic_to_shared(tma_raw));
    const uint32_t tma_pad = ((tma_addr + 1023u) & ~1023u) - tma_addr;
    uint8_t* tma_stage = tma_raw + tma_pad;

    const int head = static_cast<int>(blockIdx.x);
    if (use_tma && threadIdx.x == 0u) {
        h200_mbarrier_init(tma_bar, 1u);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        issue_vsplit_qkv_tma(tma_stage, tma_bar, &q_map, &k_map, &v_map, head, 0);
    }

    const int v_base = static_cast<int>(blockIdx.y) * kVTile;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int lv = tid >> 4;
    const int lv_lane = tid & 15;
    const int q_stride = heads * kKeyDim;
    const int k_stride = q_stride * 3;
    const int v_stride = heads * 192;
    const size_t head_base = static_cast<size_t>(head) * kValDim * kKeyDim;

    if (aligned_f4) {
        constexpr int kTotalVecs = kVTile * (kKeyDim >> 2);
        for (int idx = tid; idx < kTotalVecs; idx += kVsThreads) {
            const int v_loc = idx >> 5;
            const int k_vec = idx & 31;
            h200_cp_async_cg_16(
                state_smem + v_loc * kMaxKey + k_vec * 4,
                recurrent + head_base + static_cast<size_t>(v_base + v_loc) * kKeyDim + k_vec * 4);
        }
        h200_cp_async_commit();
        h200_cp_async_wait<0>();
    } else {
        for (int idx = tid; idx < kVTile * kKeyDim; idx += kVsThreads) {
            const int v_loc = idx >> 7;
            const int d = idx & 127;
            state_smem[v_loc * kMaxKey + d] =
                recurrent[head_base + static_cast<size_t>(v_base + v_loc) * kKeyDim + d];
        }
    }
    __syncthreads();

    const float head_a_log = __ldg(a_log + head);
    const float head_dt_bias = __ldg(dt_bias + head);
    uint32_t tma_phase = 0u;
    const float* st_row = state_smem + lv * kMaxKey;

    for (int base_token = 0; base_token < tokens; base_token += kChunk) {
        const int token_count = min(kChunk, tokens - base_token);
        const int update_count = 3 * token_count;

        if (use_tma) {
            uint8_t* q_tile = tma_stage;
            uint8_t* k_tile = q_tile + 2u * 4096u;
            uint8_t* v_tile = k_tile + 6u * 4096u;
            h200_mbarrier_wait(tma_bar, tma_phase);
            tma_phase ^= 1u;

            for (int c_idx = tid; c_idx < 560; c_idx += kVsThreads) {
                const bool is_q = c_idx < 128;
                const bool is_k = !is_q && c_idx < 512;
                int channel = 0;
                int local_col = 0;
                const uint8_t* src_tile = nullptr;
                const uint16_t* raw_ptr = nullptr;
                int raw_stride = 0;
                float* dst_ptr = nullptr;
                int dst_stride = 0;
                if (is_q) {
                    const int d = c_idx;
                    channel = head * 128 + d;
                    local_col = d;
                    src_tile = q_tile;
                    raw_ptr = q + channel;
                    raw_stride = q_stride;
                    dst_ptr = sq + d;
                    dst_stride = kMaxKey;
                } else if (is_k) {
                    const int kl = c_idx - 128;
                    const int r = kl >> 7;
                    const int d = kl & 127;
                    local_col = kl;
                    channel = q_stride + (head * 3 + r) * 128 + d;
                    src_tile = k_tile;
                    raw_ptr = k + (head * 3 + r) * 128 + d;
                    raw_stride = k_stride;
                    dst_ptr = sk + r * kMaxKey + d;
                    dst_stride = 3 * kMaxKey;
                } else {
                    const int vl_all = c_idx - 512;
                    const int r = vl_all < 16 ? 0 : (vl_all < 32 ? 1 : 2);
                    const int vl = vl_all - r * 16;
                    const int d = v_base + vl;
                    local_col = r * kValDim + d;
                    channel = 4 * q_stride + (head * 3 + r) * kValDim + d;
                    src_tile = v_tile;
                    raw_ptr = v + (head * 3 + r) * kValDim + d;
                    raw_stride = v_stride;
                    dst_ptr = sv + r * kVTile + vl;
                    dst_stride = 3 * kVTile;
                }
                const float4 w = load_conv_w(weight, static_cast<size_t>(channel), aligned_w);
                float prev[3];
                #pragma unroll
                for (int tap = 0; tap < 3; ++tap) {
                    const int tok = base_token - 3 + tap;
                    prev[tap] = tok >= 0
                        ? bf16_bits(__ldg(raw_ptr + static_cast<size_t>(tok) * raw_stride))
                        : bf16_value(history, static_cast<size_t>(channel) * conv_len + conv_len + tok);
                }
                float x0 = prev[0];
                float x1 = prev[1];
                float x2 = prev[2];
                #pragma unroll 4
                for (int t = 0; t < token_count; ++t) {
                    const float x3 = read_sw128_bf16(src_tile, t, local_col);
                    dst_ptr[t * dst_stride] = conv4_silu_f(w, x0, x1, x2, x3);
                    x0 = x1;
                    x1 = x2;
                    x2 = x3;
                }
            }
        } else {
            for (int c_idx = tid; c_idx < 560; c_idx += kVsThreads) {
                const bool is_q = c_idx < 128;
                const bool is_k = !is_q && c_idx < 512;
                int channel = 0;
                const uint16_t* raw_ptr = nullptr;
                int raw_stride = 0;
                float* dst_ptr = nullptr;
                int dst_stride = 0;
                if (is_q) {
                    const int d = c_idx;
                    channel = head * 128 + d;
                    raw_ptr = q + channel;
                    raw_stride = q_stride;
                    dst_ptr = sq + d;
                    dst_stride = kMaxKey;
                } else if (is_k) {
                    const int kl = c_idx - 128;
                    const int r = kl >> 7;
                    const int d = kl & 127;
                    channel = q_stride + (head * 3 + r) * 128 + d;
                    raw_ptr = k + (head * 3 + r) * 128 + d;
                    raw_stride = k_stride;
                    dst_ptr = sk + r * kMaxKey + d;
                    dst_stride = 3 * kMaxKey;
                } else {
                    const int vl_all = c_idx - 512;
                    const int r = vl_all < 16 ? 0 : (vl_all < 32 ? 1 : 2);
                    const int vl = vl_all - r * 16;
                    const int d = v_base + vl;
                    channel = 4 * q_stride + (head * 3 + r) * kValDim + d;
                    raw_ptr = v + (head * 3 + r) * kValDim + d;
                    raw_stride = v_stride;
                    dst_ptr = sv + r * kVTile + vl;
                    dst_stride = 3 * kVTile;
                }
                const float4 w = load_conv_w(weight, static_cast<size_t>(channel), aligned_w);
                float prev[3];
                #pragma unroll
                for (int tap = 0; tap < 3; ++tap) {
                    const int tok = base_token - 3 + tap;
                    prev[tap] = tok >= 0
                        ? bf16_bits(__ldg(raw_ptr + static_cast<size_t>(tok) * raw_stride))
                        : bf16_value(history, static_cast<size_t>(channel) * conv_len + conv_len + tok);
                }
                float x0 = prev[0];
                float x1 = prev[1];
                float x2 = prev[2];
                #pragma unroll 4
                for (int t = 0; t < token_count; ++t) {
                    const float x3 = bf16_bits(__ldg(raw_ptr + static_cast<size_t>(base_token + t) * raw_stride));
                    dst_ptr[t * dst_stride] = conv4_silu_f(w, x0, x1, x2, x3);
                    x0 = x1;
                    x1 = x2;
                    x2 = x3;
                }
            }
        }
        __syncthreads();
        if (use_tma && tid == 0 && base_token + kChunk < tokens) {
            issue_vsplit_qkv_tma(tma_stage, tma_bar, &q_map, &k_map, &v_map, head, base_token + kChunk);
        }

        for (int vec = warp; vec < token_count + update_count; vec += 8) {
            const float* ptr = vec < token_count
                ? sq + vec * kMaxKey
                : sk + (vec - token_count) * kMaxKey;
            const float4 v4 = ld_sh_f4(ptr + (lane << 2));
            float sum = fmaf(v4.x, v4.x, fmaf(v4.y, v4.y, fmaf(v4.z, v4.z, v4.w * v4.w)));
            sum = h200_warp_reduce_sum(sum);
            if (lane == 0) {
                inv[vec] = 1.0f / sqrtf(fmaxf(sum, 1e-12f));
            }
        }
        if (warp == 0) {
            float lg = 0.0f;
            if (lane < token_count) {
                const size_t token = static_cast<size_t>(base_token + lane);
                lg = log_decay(__ldg(decay + token * heads + head), head_a_log, head_dt_bias);
            }
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, lg, offset);
                if (lane >= offset) {
                    lg += prev;
                }
            }
            if (lane < token_count) {
                lg_tok[lane] = lg;
                const size_t token = static_cast<size_t>(base_token + lane);
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    beta[lane * 3 + r] = sigmoid(__ldg(beta_logits + (token * heads + head) * 3 + r));
                }
            }
        }
        __syncthreads();

        {
            const int total_q_vecs = token_count << 5;
            for (int idx = tid; idx < total_q_vecs; idx += kVsThreads) {
                const int t = idx >> 5;
                const int kv = (idx & 31) << 2;
                const float s_q = inv[t] * kInvSqrt128;
                float4 v4 = ld_sh_f4(sq + t * kMaxKey + kv);
                v4.x *= s_q;
                v4.y *= s_q;
                v4.z *= s_q;
                v4.w *= s_q;
                st_sh_f4(sq + t * kMaxKey + kv, v4);
            }
            const int total_k_vecs = update_count << 5;
            for (int idx = tid; idx < total_k_vecs; idx += kVsThreads) {
                const int n = idx >> 5;
                const int kv = (idx & 31) << 2;
                const float s_k = inv[token_count + n];
                float4 v4 = ld_sh_f4(sk + n * kMaxKey + kv);
                v4.x *= s_k;
                v4.y *= s_k;
                v4.z *= s_k;
                v4.w *= s_k;
                st_sh_f4(sk + n * kMaxKey + kv, v4);
            }
        }
        __syncthreads();

        const int last_tok = token_count - 1;
        const int first_rows = update_count < 64 ? update_count : 64;
        const int second_rows = update_count > 64 ? (update_count - 64) : 0;

        float g00[32];
        float g01[32];
        float g11[32];
        float kq0[32];
        float kq1[32];

        pack_f32_to_bf16_sw128_stride<kVsThreads>(sk, sk_bf16_0, first_rows, kKeyDim, 0);
        if (second_rows > 0) {
            pack_f32_to_bf16_sw128_stride<kVsThreads>(sk + 64 * kMaxKey, sk_bf16_1, second_rows, kKeyDim, 0);
        }
        pack_f32_to_bf16_sw128_stride<kVsThreads>(sq, sq_bf16, token_count, kKeyDim, 0);
        h200_tensor::proxy_fence();
        __syncthreads();

        if (warp < 4) {
            if (second_rows > 0) {
                h200_tensor::fence();
                wgmma_bf16_accum_tile_4<0>(g00, sk_bf16_0, sk_bf16_0);
                wgmma_bf16_accum_tile_4<0>(kq0, sk_bf16_0, sq_bf16);
                wgmma_bf16_accum_tile_4<0>(g01, sk_bf16_0, sk_bf16_1);
                wgmma_bf16_accum_tile_4<0>(g11, sk_bf16_1, sk_bf16_1);
                wgmma_bf16_accum_tile_4<0>(kq1, sk_bf16_1, sq_bf16);
                h200_tensor::commit();
                h200_tensor::wait<0>();
            } else {
                h200_tensor::fence();
                wgmma_bf16_accum_tile_4<0>(g00, sk_bf16_0, sk_bf16_0);
                wgmma_bf16_accum_tile_4<0>(kq0, sk_bf16_0, sq_bf16);
                h200_tensor::commit();
                h200_tensor::wait<0>();
            }
        } else {
            const int hi_tid = tid - 128;
            if (hi_tid < token_count) {
                exp_lg_tok[hi_tid] = expf(lg_tok[hi_tid]);
            }
            for (int tt = warp - 4; tt < token_count; tt += 4) {
                const float lg_tt = lg_tok[tt];
                for (int tu = lane; tu <= tt; tu += 32) {
                    exp_diff[tt * kChunk + tu] = expf(lg_tt - lg_tok[tu]);
                }
            }
            const float lg_last = lg_tok[last_tok];
            for (int u = hi_tid; u < update_count; u += 128) {
                tail_scale[u] = expf(lg_last - lg_tok[fast_div3_u96(u)]) * beta[u];
            }
        }
        __syncthreads();

        pack_f32_to_bf16_sw128_stride<kVsThreads>(sk, sk_bf16_0, first_rows, kKeyDim, 64);
        if (second_rows > 0) {
            pack_f32_to_bf16_sw128_stride<kVsThreads>(sk + 64 * kMaxKey, sk_bf16_1, second_rows, kKeyDim, 64);
        }
        pack_f32_to_bf16_sw128_stride<kVsThreads>(sq, sq_bf16, token_count, kKeyDim, 64);
        h200_tensor::proxy_fence();
        __syncthreads();

        if (warp < 4) {
            if (second_rows > 0) {
                h200_tensor::fence();
                wgmma_bf16_accum_tile_4<1>(g00, sk_bf16_0, sk_bf16_0);
                wgmma_bf16_accum_tile_4<1>(kq0, sk_bf16_0, sq_bf16);
                wgmma_bf16_accum_tile_4<1>(g01, sk_bf16_0, sk_bf16_1);
                wgmma_bf16_accum_tile_4<1>(g11, sk_bf16_1, sk_bf16_1);
                wgmma_bf16_accum_tile_4<1>(kq1, sk_bf16_1, sq_bf16);
                h200_tensor::commit();
                h200_tensor::wait<0>();
                store_wgmma_block(g00, gram, kGramStride, 0, 0, update_count, update_count, warp, group, quad);
                store_wgmma_block(kq0, kq, kKqStride, 0, 0, update_count, token_count, warp, group, quad);
                store_wgmma_block(g01, gram, kGramStride, 0, 64, update_count, update_count, warp, group, quad);
                store_wgmma_block(g11, gram, kGramStride, 64, 64, update_count, update_count, warp, group, quad);
                store_wgmma_block(kq1, kq, kKqStride, 64, 0, update_count, token_count, warp, group, quad);
            } else {
                h200_tensor::fence();
                wgmma_bf16_accum_tile_4<1>(g00, sk_bf16_0, sk_bf16_0);
                wgmma_bf16_accum_tile_4<1>(kq0, sk_bf16_0, sq_bf16);
                h200_tensor::commit();
                h200_tensor::wait<0>();
                store_wgmma_block(g00, gram, kGramStride, 0, 0, update_count, update_count, warp, group, quad);
                store_wgmma_block(kq0, kq, kKqStride, 0, 0, update_count, token_count, warp, group, quad);
            }
        }
        __syncthreads();

        float* gate_tile = reinterpret_cast<float*>(sk_bf16_0);
        const size_t gate_base = (static_cast<size_t>(base_token) * heads + head) * kValDim + v_base;
        for (int idx = tid; idx < token_count * kVTile; idx += kVsThreads) {
            const size_t pos = gate_base + static_cast<size_t>(idx >> 4) * heads * kValDim + (idx & 15);
            gate_tile[idx] = silu(bf16_bits(__ldg(gate + pos)));
        }
        for (int u = warp; u < update_count; u += 8) {
            const int u_tok = fast_div3_u96(u);
            const float bu = beta[u];
            float* gram_row = gram + u * kGramStride;
            for (int n = u + 1 + lane; n < update_count; n += 32) {
                gram_row[n] *= exp_diff[fast_div3_u96(n) * kChunk + u_tok] * bu;
            }
            float* kq_row = kq + u * kKqStride;
            for (int t = u_tok + lane; t < token_count; t += 32) {
                kq_row[t] *= exp_diff[t * kChunk + u_tok] * bu;
            }
        }
        __syncthreads();

        const float4 st0 = ld_sh_f4(st_row + (lv_lane << 2));
        const float4 st1 = ld_sh_f4(st_row + 64 + (lv_lane << 2));
        float owned[6];
        gdp_solve_updates(owned, st0, st1, update_count, lv_lane, lv,
                          sk, sv, gram, exp_lg_tok);

        #pragma unroll 4
        for (int t = 0; t < token_count; ++t) {
            float init_q = gdp_state_dot(st0, st1, sq + t * kMaxKey, lv_lane);
            const int end_u = 3 * t + 2;
            float acc_z = 0.0f;
            #pragma unroll
            for (int slab = 0; slab < 6; ++slab) {
                const int u = slab * 16 + lv_lane;
                if (u <= end_u) {
                    acc_z = fmaf(owned[slab], kq[u * kKqStride + t], acc_z);
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                init_q += __shfl_xor_sync(0xffffffffu, init_q, off);
                acc_z += __shfl_xor_sync(0xffffffffu, acc_z, off);
            }
            if (lv_lane == 0) {
                const float val = fmaf(exp_lg_tok[t], init_q, acc_z);
                gate_tile[t * kVTile + lv] *= val;
            }
        }

        __syncthreads();
        for (int idx = tid; idx < token_count * kVTile; idx += kVsThreads) {
            const size_t pos = gate_base + static_cast<size_t>(idx >> 4) * heads * kValDim + (idx & 15);
            output[pos] = gate_tile[idx];
        }
        const float g_last = exp_lg_tok[last_tok];
        const int vr = lv;
        const int kv0 = lv_lane << 2;
        const int kv1 = kv0 + 64;
        float4 s0 = make_float4(st0.x * g_last, st0.y * g_last, st0.z * g_last, st0.w * g_last);
        float4 s1 = make_float4(st1.x * g_last, st1.y * g_last, st1.z * g_last, st1.w * g_last);
        #pragma unroll
        for (int slab = 0; slab < 6; ++slab) {
            const int count = min(16, update_count - slab * 16);
            const float scaled = lv_lane < count ? tail_scale[slab * 16 + lv_lane] * owned[slab] : 0.0f;
            #pragma unroll 4
            for (int col = 0; col < count; ++col) {
                const int u = slab * 16 + col;
                const float coeff = __shfl_sync(0xffffffffu, scaled, col, 16);
                const float4 sk0 = ld_sh_f4(sk + u * kMaxKey + kv0);
                const float4 sk1 = ld_sh_f4(sk + u * kMaxKey + kv1);
                s0.x = fmaf(coeff, sk0.x, s0.x);
                s0.y = fmaf(coeff, sk0.y, s0.y);
                s0.z = fmaf(coeff, sk0.z, s0.z);
                s0.w = fmaf(coeff, sk0.w, s0.w);
                s1.x = fmaf(coeff, sk1.x, s1.x);
                s1.y = fmaf(coeff, sk1.y, s1.y);
                s1.z = fmaf(coeff, sk1.z, s1.z);
                s1.w = fmaf(coeff, sk1.w, s1.w);
            }
        }
        st_sh_f4(state_smem + vr * kMaxKey + kv0, s0);
        st_sh_f4(state_smem + vr * kMaxKey + kv1, s1);
        __syncthreads();
    }

    if (use_tma && tid == 0) {
        h200_mbarrier_inval(tma_bar);
    }
    __syncthreads();

    if (aligned_f4) {
        constexpr int kTotalVecs = kVTile * (kKeyDim >> 2);
        for (int idx = tid; idx < kTotalVecs; idx += kVsThreads) {
            const int v_loc = idx >> 5;
            const int k_vec = idx & 31;
            st_f4(
                recurrent + head_base + static_cast<size_t>(v_base + v_loc) * kKeyDim + k_vec * 4,
                ld_sh_f4(state_smem + v_loc * kMaxKey + k_vec * 4));
        }
    } else {
        for (int idx = tid; idx < kVTile * kKeyDim; idx += kVsThreads) {
            const int v_loc = idx >> 7;
            const int d = idx & 127;
            recurrent[head_base + static_cast<size_t>(v_base + v_loc) * kKeyDim + d] =
                state_smem[v_loc * kMaxKey + d];
        }
    }
}

__global__ void __launch_bounds__(128) gdp_prefill_norm_kernel(
    const float* output_norm_weight, float* output, int tokens, int heads, int value_dim
) {
    const int head = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int token = static_cast<int>(blockIdx.y) * 4 + warp;
    if (token >= tokens) {
        return;
    }
    float* row = output + (static_cast<size_t>(token) * heads + head) * value_dim;
    const float* nw = output_norm_weight + static_cast<size_t>(head) * value_dim;
    if (value_dim == 64 && ((reinterpret_cast<uintptr_t>(output) & 7u) == 0u)) {
        const float2 rv = *reinterpret_cast<const float2*>(row + lane * 2);
        const float sq_sum = h200_warp_reduce_sum(fmaf(rv.x, rv.x, rv.y * rv.y));
        const float ni = 1.0f / sqrtf(sq_sum * (1.0f / 64.0f) + 1e-5f);
        const float w0 = norm_weight_value(__ldg(nw + lane * 2));
        const float w1 = norm_weight_value(__ldg(nw + lane * 2 + 1));
        st_f2(row + lane * 2, make_float2(rv.x * ni * w0, rv.y * ni * w1));
        return;
    }
    float sq_sum = 0.0f;
    for (int d = lane; d < value_dim; d += 32) {
        const float rv = row[d];
        sq_sum = fmaf(rv, rv, sq_sum);
    }
    sq_sum = h200_warp_reduce_sum(sq_sum);
    const float ni = 1.0f / sqrtf(sq_sum / static_cast<float>(value_dim) + 1e-5f);
    for (int d = lane; d < value_dim; d += 32) {
        row[d] = row[d] * ni * norm_weight_value(__ldg(nw + d));
    }
}

__device__ __forceinline__ void gdp_advance_history(
    const uint16_t* raw, int stride, uint16_t* history, int tokens, int conv_len
) {
    if (conv_len == 6 && tokens >= 6 && !(reinterpret_cast<uintptr_t>(history) & 3u)) {
        const uint16_t* tail = raw + static_cast<size_t>(tokens - 6) * stride;
        #pragma unroll
        for (int p = 0; p < 6; p += 2) {
            reinterpret_cast<ushort2*>(history)[p >> 1] =
                make_ushort2(__ldg(tail + p * stride), __ldg(tail + (p + 1) * stride));
        }
        return;
    }
    for (int p = 0; p < conv_len; ++p) {
        const int source = tokens - conv_len + p;
        history[p] = source >= 0 ? __ldg(raw + static_cast<size_t>(source) * stride)
                                 : history[conv_len + source];
    }
}

__device__ __forceinline__ void gdp_shift_channels(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    uint16_t* history, int tokens, int heads, int key_dim,
    int value_dim, int channels, int conv_len
) {
    const int channel = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
        static_cast<int>(threadIdx.x);
    if (channel < channels) {
        const int q_stride = heads * key_dim;
        const int k_stride = 3 * q_stride;
        const int v_stride = 3 * heads * value_dim;
        const uint16_t* raw_ptr = channel < q_stride
            ? (q + channel)
            : (channel < 4 * q_stride
                ? (k + channel - q_stride)
                : (v + channel - 4 * q_stride));
        const int raw_stride = channel < q_stride
            ? q_stride
            : (channel < 4 * q_stride ? k_stride : v_stride);
        gdp_advance_history(raw_ptr, raw_stride, history + static_cast<size_t>(channel) * conv_len,
                            tokens, conv_len);
    }
}

__global__ void gdp_conv_shift_kernel(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    uint16_t* history, int tokens, int heads, int key_dim,
    int value_dim, int channels, int conv_len
) {
    gdp_shift_channels(q, k, v, history, tokens, heads, key_dim, value_dim, channels, conv_len);
}

__global__ void copy_u4_kernel(
    uint8_t* dst, const uint8_t* src, size_t bytes, int vec_aligned
) {
    const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    if (vec_aligned) {
        const size_t vec_count = bytes >> 4;
        for (size_t i = first; i < vec_count; i += stride) {
            h200_store_u4(dst + (i << 4), h200_load_u4(src + (i << 4)));
        }
        if (first == 0) {
            for (size_t tail = vec_count << 4; tail < bytes; ++tail) {
                dst[tail] = src[tail];
            }
        }
        return;
    }
    for (size_t i = first; i < bytes; i += stride) {
        dst[i] = src[i];
    }
}

bool pointer_aligned(const void* ptr, size_t alignment) {
    return (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1u)) == 0u;
}

bool gdp_overlaps(const void* a, size_t na, const void* b, size_t nb) {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a);
    const uintptr_t y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x < na : x - y < nb;
}

bool valid_gdp(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* gate,
    const float* decay, const float* beta, const float* a_log, const float* dt_bias,
    const float* output_norm_weight, const float* weight, float* recurrent,
    uint16_t* conv, float* output, int heads, int key_dim, int value_dim,
    int channels, int conv_len
) {
    return q && k && v && gate && decay && beta && a_log && dt_bias && output_norm_weight &&
        weight && recurrent && conv && output && heads > 0 && heads <= 65535 &&
        key_dim == kMaxKey && value_dim == kMaxValue &&
        conv_len >= 3 && conv_len <= 8 &&
        channels == heads * (4 * key_dim + 3 * value_dim);
}

H200Status launch_status() {
    return cudaGetLastError() == cudaSuccess ? H200_OK : H200_ERR_CUDA;
}

H200Status ensure_prefill_vsplit_smem(int smem_bytes) {
    static std::atomic<uint64_t> mask{0u};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
        return cudaFuncSetAttribute(
            gdp_prefill_vsplit_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) == cudaSuccess
            ? H200_OK : H200_ERR_CUDA;
    }
    const uint64_t bit = 1ull << static_cast<uint32_t>(device);
    if ((mask.load(std::memory_order_acquire) & bit) != 0u) {
        return H200_OK;
    }
    if (cudaFuncSetAttribute(
            gdp_prefill_vsplit_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) != cudaSuccess) {
        return H200_ERR_CUDA;
    }
    mask.fetch_or(bit, std::memory_order_release);
    return H200_OK;
}

H200Status launch_copy_bytes(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    if (bytes == 0 || dst == src) {
        return H200_OK;
    }
    const int vec_aligned = (pointer_aligned(dst, 16) && pointer_aligned(src, 16)) ? 1 : 0;
    const size_t items = vec_aligned ? ((bytes >> 4) + ((bytes & 15u) ? 1u : 0u)) : bytes;
    size_t blocks = (items + 255u) / 256u;
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    copy_u4_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes, vec_aligned);
    return launch_status();
}

}

__device__ __forceinline__ float gdp_decode_owned_dot(const float4 (&st)[8], float4 k) {
    float part[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float4 x = st[j];
        part[j] = fmaf(x.x, k.x, fmaf(x.y, k.y, fmaf(x.z, k.z, x.w * k.w)));
    }
    #pragma unroll
    for (int n = 4; n > 0; n >>= 1) {
        #pragma unroll
        for (int j = 0; j < n; ++j) {
            part[j] += __shfl_xor_sync(0xffffffffu, part[j + n], n * 4);
        }
    }
    part[0] += __shfl_xor_sync(0xffffffffu, part[0], 2);
    return part[0] + __shfl_xor_sync(0xffffffffu, part[0], 1);
}

__global__ void __launch_bounds__(256, 2) gdp_decode_batch_fused_kernel(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* gate,
    const float* decay, const float* beta_logits, const float* a_log, const float* dt_bias,
    const float* output_norm_weight, const float* weight,
    H200GdpLayer layer,
    float* output, float* recurrent_snaps, uint16_t* conv_snaps,
    size_t recurrent_snap_stride_floats, size_t conv_snap_stride_u16,
    int max_snaps, int max_steps, int heads, int conv_len
) {
    __shared__ __align__(16) float sq_sk[2][4][128];
    __shared__ float sv[2][3 * 64];
    __shared__ __align__(8) float out_smem[5][64];

    const int seq = static_cast<int>(blockIdx.y);
    const H200GdpDecode& request = layer.sequences[seq];
    const int off = request.first_row;
    const int steps = min(static_cast<int>(request.steps), max_steps);
    if (!steps || !request.recurrent || !request.conv) {
        return;
    }
    float* recurrent = request.recurrent + layer.recurrent_offset;
    uint16_t* history = request.conv + layer.conv_offset;

    const int head = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_stride = heads * 128;
    const int k_stride = q_stride * 3;
    const int v_stride = heads * 192;
    const int g_stride = heads * 64;
    const size_t head_state_base = static_cast<size_t>(head) * 64u * 128u;
    const bool rec_aligned = ((reinterpret_cast<uintptr_t>(recurrent) & 15u) == 0u);
    const uint64_t evict_policy = make_evict_first_policy();

    q += static_cast<size_t>(off) * q_stride;
    k += static_cast<size_t>(off) * k_stride;
    v += static_cast<size_t>(off) * v_stride;
    gate += static_cast<size_t>(off) * g_stride;
    output += static_cast<size_t>(off) * g_stride;
    decay += static_cast<size_t>(off) * heads;
    beta_logits += static_cast<size_t>(off) * heads * 3u;

    const int owner = warp * 8 + (lane >> 2);
    float4 st[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float* ptr = recurrent + head_state_base + static_cast<size_t>(owner ^ j) * 128u + lane * 4;
        if (rec_aligned) {
            st[j] = ld_f4(ptr);
        } else {
            st[j] = make_float4(ptr[0], ptr[1], ptr[2], ptr[3]);
        }
    }

    const int channel = warp == 0 ? head * 128 + lane * 4 :
        warp < 4 ? q_stride + (head * 3 + warp - 1) * 128 + lane * 4 :
        4 * q_stride + (head * 3 + warp - 4) * 64 + lane * 2;
    const int stride = warp == 0 ? q_stride : (warp < 4 ? k_stride : v_stride);
    const uint16_t* raw = warp == 0 ? q + channel : warp < 4 ? k + (channel - q_stride) :
        warp < 7 ? v + (channel - 4 * q_stride) : nullptr;
    uint16_t taps[4][3];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (warp < (c < 2 ? 7 : 4)) {
            const uint16_t* hp = history + static_cast<size_t>(channel + c + 1) * conv_len - 3;
            #pragma unroll
            for (int p = 0; p < 3; ++p) taps[c][p] = __ldg(hp + p);
        }
    }

    const float a_log_h = __ldg(a_log + head);
    const float dt_bias_h = __ldg(dt_bias + head);

    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        const size_t db_idx = static_cast<size_t>(s) * heads + head;
        const float decay_raw = __ldg(decay + db_idx);
        const size_t beta_base = db_idx * 3u;
        const float b0_raw = __ldg(beta_logits + beta_base);
        const float b1_raw = __ldg(beta_logits + beta_base + 1u);
        const float b2_raw = __ldg(beta_logits + beta_base + 2u);
        const int raw_snap = request.snaps[s];
        const bool valid_snap = raw_snap >= 0 && raw_snap < max_snaps;
        if (warp < 7) {
            const uint16_t* src = raw + static_cast<size_t>(s) * stride;
            const uint2 pair = warp < 4 ? ld_nc_u2(src) : make_uint2(ld_nc_u32(src), 0);
            const uint16_t xr[4] = {static_cast<uint16_t>(pair.x), static_cast<uint16_t>(pair.x >> 16),
                static_cast<uint16_t>(pair.y), static_cast<uint16_t>(pair.y >> 16)};
            float xf[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < 2 || warp < 4) {
                    const float4 w = ld_nc_f4(weight + static_cast<size_t>(channel + c) * 4);
                    xf[c] = conv4_silu(w, taps[c][0], taps[c][1], taps[c][2], xr[c]);
                    taps[c][0] = taps[c][1];
                    taps[c][1] = taps[c][2];
                    taps[c][2] = xr[c];
                }
            }
            if (warp < 4) {
                float norm_sq = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) norm_sq = fmaf(xf[c], xf[c], norm_sq);
                norm_sq = h200_warp_reduce_sum(norm_sq);
                const float scale = (1.0f / sqrtf(fmaxf(norm_sq, 1e-12f))) * (warp == 0 ? kInvSqrt128 : 1.0f);
                st_sh_f4(&sq_sk[buf][warp][lane * 4],
                    make_float4(xf[0] * scale, xf[1] * scale, xf[2] * scale, xf[3] * scale));
            } else {
                sv[buf][(warp - 4) * 64 + lane * 2] = xf[0];
                sv[buf][(warp - 4) * 64 + lane * 2 + 1] = xf[1];
            }
        }
        if (warp == 7) {
            const size_t pos = db_idx * 64u + lane * 2u;
            const float x = silu(bf16_bits(__ldg(gate + pos)));
            const float y = silu(bf16_bits(__ldg(gate + pos + 1u)));
            *reinterpret_cast<float2*>(&out_smem[s][2 * lane]) = make_float2(x, y);
        }
        const float dval = expf(log_decay(decay_raw, a_log_h, dt_bias_h));
        const float bs[3] = {sigmoid(b0_raw), sigmoid(b1_raw), sigmoid(b2_raw)};
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            st[j].x *= dval;
            st[j].y *= dval;
            st[j].z *= dval;
            st[j].w *= dval;
        }

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float4 kvr = ld_sh_f4(&sq_sk[buf][r + 1][lane * 4]);
            const float result = gdp_decode_owned_dot(st, kvr);
            const float delta = bs[r] * (sv[buf][r * 64 + owner] - result);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float coeff = j ? __shfl_xor_sync(0xffffffffu, delta, j * 4) : delta;
                st[j].x = fmaf(coeff, kvr.x, st[j].x);
                st[j].y = fmaf(coeff, kvr.y, st[j].y);
                st[j].z = fmaf(coeff, kvr.z, st[j].z);
                st[j].w = fmaf(coeff, kvr.w, st[j].w);
            }
        }
        const float4 qv = ld_sh_f4(&sq_sk[buf][0][lane * 4]);
        const float o = gdp_decode_owned_dot(st, qv);
        if (!(lane & 3)) out_smem[s][owner] = o * out_smem[s][owner];

        const bool write_rec_snap = recurrent_snaps != nullptr && valid_snap;
        const size_t rec_snap_base = write_rec_snap
            ? static_cast<size_t>(raw_snap) * recurrent_snap_stride_floats
            : 0u;
        if (write_rec_snap) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int v_row = owner ^ j;
                st_f4_evict_first(
                    recurrent_snaps + rec_snap_base + head_state_base + static_cast<size_t>(v_row) * 128u + lane * 4,
                    st[j], evict_policy);
            }
        }
    }

    __syncthreads();

    if (warp < steps) {
        const float2 ov = *reinterpret_cast<const float2*>(&out_smem[warp][lane * 2]);
        const float sq_sum = h200_warp_reduce_sum(fmaf(ov.x, ov.x, ov.y * ov.y));
        const float ni = 1.0f / sqrtf(sq_sum * (1.0f / 64.0f) + 1e-5f);
        const size_t nw_idx = static_cast<size_t>(head) * 64u + lane * 2u;
        const size_t out_idx = (static_cast<size_t>(warp) * heads + head) * 64u + lane * 2u;
        const float w0 = norm_weight_value(__ldg(output_norm_weight + nw_idx));
        const float w1 = norm_weight_value(__ldg(output_norm_weight + nw_idx + 1u));
        st_f2(output + out_idx, make_float2(ov.x * ni * w0, ov.y * ni * w1));
    }

    for (int local = tid; local < 704; local += 256) {
        const int ch = local < 128 ? head * 128 + local :
            local < 512 ? q_stride + head * 384 + local - 128 :
            4 * q_stride + head * 192 + local - 512;
        gdp_publish_channel(q, k, v, history, conv_snaps, conv_snap_stride_u16, &request,
            nullptr, max_snaps, ch, steps, heads, conv_len);
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float* ptr = recurrent + head_state_base + static_cast<size_t>(owner ^ j) * 128u + lane * 4;
        if (rec_aligned) {
            st_f4(ptr, st[j]);
        } else {
            ptr[0] = st[j].x;
            ptr[1] = st[j].y;
            ptr[2] = st[j].z;
            ptr[3] = st[j].w;
        }
    }
}

extern "C" H200Status h200_gdp_decode_batch_snap(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* gate, const float* decay, const float* beta_logits,
    const float* a_log, const float* dt_bias,
    const float* output_norm_weight, const float* conv_weight,
    H200GdpLayer layer, float* output,
    float* recurrent_snaps, uint16_t* conv_snaps,
    size_t recurrent_snap_stride_floats, size_t conv_snap_stride_u16,
    int max_snaps, int num_seqs, int max_steps, int heads, int key_dim,
    int value_dim, int conv_channels, int conv_len, void* stream
) {
    if (!q || !k || !v || !gate || !decay || !beta_logits || !a_log || !dt_bias ||
        !output_norm_weight || !conv_weight || !layer.sequences || !output ||
        num_seqs < 1 || num_seqs > flash422b::GdpUploads::capacity ||
        max_steps < 1 || max_steps > 5 || max_snaps < 0 || max_snaps > INT16_MAX ||
        heads <= 0 || heads > 65535 || key_dim != kMaxKey || value_dim != kMaxValue ||
        conv_len < 3 || conv_len > 8 ||
        conv_channels != heads * (4 * key_dim + 3 * value_dim) ||
        (recurrent_snaps && !pointer_aligned(recurrent_snaps, 16))) {
        return H200_ERR_INVALID;
    }
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    if (num_seqs >= 4 && pointer_aligned(conv_weight, 16) &&
        pointer_aligned(q, 8) && pointer_aligned(k, 8) && pointer_aligned(v, 8) &&
        pointer_aligned(output, 16) &&
        (!recurrent_snaps || (recurrent_snap_stride_floats & 3u) == 0u)) {
        const int remainder = num_seqs % 64;
        const int tail = remainder < 4 ? remainder : 0;
        const int fused = num_seqs - tail;
        gdp_decode_batch_fused_kernel<<<dim3(heads, fused), 256, 0, cuda_stream>>>(
            q, k, v, gate, decay, beta_logits, a_log, dt_bias, output_norm_weight, conv_weight,
            layer, output,
            recurrent_snaps, conv_snaps, recurrent_snap_stride_floats, conv_snap_stride_u16,
            max_snaps, max_steps, heads, conv_len);
        const H200Status status = launch_status();
        if (status != H200_OK || !tail) return status;
        layer.sequences += fused;
        num_seqs = tail;
    }
    gdp_decode_steps_snap_128x64_kernel<4, true><<<dim3(heads, 4, num_seqs), kThreads, 0, cuda_stream>>>(
        q, k, v, gate, decay, beta_logits, a_log, dt_bias, conv_weight,
        nullptr, nullptr, output, {}, recurrent_snaps,
        recurrent_snap_stride_floats, max_snaps, max_steps, heads, conv_len, layer);
    H200Status status = launch_status();
    if (status != H200_OK) {
        return status;
    }
    const int conv_ctas = (conv_channels + 255) / 256;
    const int norm_ctas = (max_steps * heads + 7) / 8;
    gdp_norm_conv_snap_kernel<true><<<dim3(conv_ctas + norm_ctas, num_seqs), 256, 0, cuda_stream>>>(
        q, k, v, output_norm_weight, output, nullptr, {}, conv_snaps,
        conv_snap_stride_u16, max_snaps, max_steps, heads, conv_channels, conv_len, conv_ctas, layer);
    return launch_status();
}

extern "C" H200Status h200_gdp_decode_steps_snap(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* gate, const float* decay, const float* beta_logits,
    const float* a_log, const float* dt_bias,
    const float* output_norm_weight, const float* conv_weight,
    float* recurrent, uint16_t* conv, float* output,
    const int32_t* step_snap_ids,
    float* recurrent_snaps, uint16_t* conv_snaps,
    size_t recurrent_snap_stride_floats, size_t conv_snap_stride_u16,
    int max_snaps, int steps, int heads, int key_dim,
    int value_dim, int conv_channels, int conv_len, void* stream
) {
    if (steps < 1 || steps > 5 || max_snaps < 0 ||
        !valid_gdp(q, k, v, gate, decay, beta_logits, a_log, dt_bias, output_norm_weight,
                   conv_weight, recurrent, conv, output, heads, key_dim, value_dim,
                   conv_channels, conv_len) ||
        !pointer_aligned(recurrent, 16) ||
        (recurrent_snaps && !pointer_aligned(recurrent_snaps, 16))) {
        return H200_ERR_INVALID;
    }
    GdpSnapIds snaps = {{-1, -1, -1, -1, -1}};
    if (step_snap_ids && max_snaps > 0) {
        for (int s = 0; s < steps; ++s) {
            snaps.id[s] = step_snap_ids[s];
        }
    }
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    if (pointer_aligned(conv_weight, 16) &&
        pointer_aligned(q, 8) && pointer_aligned(k, 8) && pointer_aligned(v, 8) &&
        (!recurrent_snaps || (recurrent_snap_stride_floats & 3u) == 0u)) {
        if (heads == 20) {
            gdp_decode_steps_snap_128x64_kernel<3><<<dim3(heads, 6), kThreads, 0, cuda_stream>>>(
                q, k, v, gate, decay, beta_logits, a_log, dt_bias, conv_weight,
                recurrent, conv, output, snaps, recurrent_snaps,
                recurrent_snap_stride_floats, max_snaps, steps, heads, conv_len, {});
        } else {
            gdp_decode_steps_snap_128x64_kernel<4><<<dim3(heads, 4), kThreads, 0, cuda_stream>>>(
                q, k, v, gate, decay, beta_logits, a_log, dt_bias, conv_weight,
                recurrent, conv, output, snaps, recurrent_snaps,
                recurrent_snap_stride_floats, max_snaps, steps, heads, conv_len, {});
        }
    } else {
        gdp_decode_steps_snap_128x64_kernel<4, true><<<dim3(heads, 4), kThreads, 0, cuda_stream>>>(
            q, k, v, gate, decay, beta_logits, a_log, dt_bias, conv_weight,
            recurrent, conv, output, snaps, recurrent_snaps,
            recurrent_snap_stride_floats, max_snaps, steps, heads, conv_len, {});
    }
    H200Status status = launch_status();
    if (status != H200_OK) {
        return status;
    }
    const int conv_ctas = (conv_channels + 255) / 256;
    const int norm_ctas = (steps * heads + 7) / 8;
    gdp_norm_conv_snap_kernel<false><<<conv_ctas + norm_ctas, 256, 0, cuda_stream>>>(
        q, k, v, output_norm_weight, output, conv, snaps, conv_snaps,
        conv_snap_stride_u16, max_snaps, steps, heads, conv_channels, conv_len, conv_ctas, {});
    return launch_status();
}

extern "C" H200Status h200_gdp_decode(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* gate, const float* decay, const float* beta_logits,
    const float* a_log, const float* dt_bias,
    const float* output_norm_weight, const float* conv_weight,
    float* recurrent, uint16_t* conv, float* output, int heads, int key_dim,
    int value_dim, int conv_channels, int conv_len, void* stream
) {
    if (!valid_gdp(q, k, v, gate, decay, beta_logits, a_log, dt_bias, output_norm_weight,
                   conv_weight, recurrent, conv, output, heads, key_dim, value_dim,
                   conv_channels, conv_len)) {
        return H200_ERR_INVALID;
    }
    if (pointer_aligned(recurrent, 16)) {
        return h200_gdp_decode_steps_snap(
            q, k, v, gate, decay, beta_logits, a_log, dt_bias, output_norm_weight, conv_weight,
            recurrent, conv, output, nullptr, nullptr, nullptr, 0u, 0u, 0, 1,
            heads, key_dim, value_dim, conv_channels, conv_len, stream);
    }
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    gdp_decode_scalar_kernel<<<heads, kThreads, 0, cuda_stream>>>(
        q, k, v, gate, decay, beta_logits, a_log, dt_bias, output_norm_weight, conv_weight,
        recurrent, conv, output, heads, key_dim, value_dim, conv_len);
    H200Status status = launch_status();
    if (status != H200_OK) {
        return status;
    }
    gdp_conv_shift_kernel<<<(conv_channels + 255) / 256, 256, 0, cuda_stream>>>(
        q, k, v, conv, 1, heads, key_dim, value_dim, conv_channels, conv_len);
    return launch_status();
}

extern "C" H200Status h200_gdp_prefill(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* gate, const float* decay, const float* beta_logits,
    const float* a_log, const float* dt_bias,
    const float* output_norm_weight, const float* conv_weight,
    float* recurrent, uint16_t* conv, float* output, int tokens, int heads,
    int key_dim, int value_dim, int conv_channels, int conv_len, void* stream
) {
    if (tokens <= 0 || tokens > 65504 || !valid_gdp(q, k, v, gate, decay, beta_logits, a_log, dt_bias,
                                  output_norm_weight, conv_weight, recurrent, conv, output,
                                  heads, key_dim, value_dim, conv_channels, conv_len)) {
        return H200_ERR_INVALID;
    }
    if (tokens == 1) {
        return h200_gdp_decode(
            q, k, v, gate, decay, beta_logits, a_log, dt_bias, output_norm_weight, conv_weight,
            recurrent, conv, output, heads, key_dim, value_dim, conv_channels, conv_len, stream);
    }
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    CUtensorMap q_map = {};
    CUtensorMap k_map = {};
    CUtensorMap v_map = {};
    int use_tma = 0;
    const uint64_t q_cols = static_cast<uint64_t>(heads) * key_dim;
    const uint64_t k_cols = 3u * q_cols;
    const uint64_t v_cols = static_cast<uint64_t>(heads) * 3u * value_dim;
    if (pointer_aligned(q, 16) && pointer_aligned(k, 16) && pointer_aligned(v, 16)) {
        if (h200_tensor::encode_tma_2d(
                &q_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, q, q_cols,
                static_cast<uint64_t>(tokens), q_cols * sizeof(uint16_t),
                64u, 32u, CU_TENSOR_MAP_SWIZZLE_128B) == H200_OK &&
            h200_tensor::encode_tma_2d(
                &k_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, k, k_cols,
                static_cast<uint64_t>(tokens), k_cols * sizeof(uint16_t),
                64u, 32u, CU_TENSOR_MAP_SWIZZLE_128B) == H200_OK &&
            h200_tensor::encode_tma_2d(
                &v_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, v, v_cols,
                static_cast<uint64_t>(tokens), v_cols * sizeof(uint16_t),
                64u, 32u, CU_TENSOR_MAP_SWIZZLE_128B) == H200_OK) {
            use_tma = 1;
        }
    }
    const int aligned_f4 = pointer_aligned(recurrent, 16) ? 1 : 0;
    const int aligned_w = pointer_aligned(conv_weight, 16) ? 1 : 0;
    const int vs_smem_bytes = static_cast<int>(
        3u * kBf16TileBytes +
        (16 * kMaxKey + kUpdates * kMaxKey + kChunk * kMaxKey +
         kUpdates * 16 + kUpdates * kGramStride + kUpdates * kKqStride +
         kChunk + 3 * kUpdates + 2 * kChunk + kChunk * kChunk) * sizeof(float) +
        sizeof(uint64_t) + 11u * 4096u + 3072u);
    H200Status status = ensure_prefill_vsplit_smem(vs_smem_bytes);
    if (status != H200_OK) {
        return status;
    }
    gdp_prefill_vsplit_kernel<<<dim3(heads, 4), 256, vs_smem_bytes, cuda_stream>>>(
        q_map, k_map, v_map,
        q, k, v, gate, decay, beta_logits, a_log, dt_bias, conv_weight,
        recurrent, conv, output, tokens, heads, conv_len, aligned_f4, aligned_w, use_tma);
    status = launch_status();
    if (status != H200_OK) {
        return status;
    }
    gdp_prefill_norm_kernel<<<dim3(heads, (tokens + 3) / 4), 128, 0, cuda_stream>>>(
        output_norm_weight, output, tokens, heads, value_dim);
    status = launch_status();
    if (status != H200_OK) {
        return status;
    }
    gdp_conv_shift_kernel<<<(conv_channels + 255) / 256, 256, 0, cuda_stream>>>(
        q, k, v, conv, tokens, heads, key_dim, value_dim, conv_channels, conv_len);
    return launch_status();
}

extern "C" H200Status h200_gdp_rollback(
    float* recurrent, uint16_t* conv, const float* recurrent_snapshot,
    const uint16_t* conv_snapshot, size_t recurrent_count,
    size_t conv_count, int accepted, void* stream
) {
    if (accepted < 0 || accepted > 5 ||
        (recurrent_count && (!recurrent || !recurrent_snapshot)) ||
        (conv_count && (!conv || !conv_snapshot))) {
        return H200_ERR_INVALID;
    }
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    H200Status status = launch_copy_bytes(
        recurrent, recurrent_snapshot, recurrent_count * sizeof(float), cuda_stream);
    if (status != H200_OK) {
        return status;
    }
    return launch_copy_bytes(
        conv, conv_snapshot, conv_count * sizeof(uint16_t), cuda_stream);
}

namespace {

struct GdpSequence {
    float* recurrent;
    uint16_t* history;
    int tokens;
    int first_row;
    int first_chunk;
};

struct GdpPrefillPlan {
    GdpSequence sequences[H200_GDP_MAX_PROMPTS];
    int rows;
};

struct alignas(128) GdpPreparedCore {
    float key[96][128];
    float query[32][128];
    float gram[5376];
    float kq[32][96];
    float tail[96];
    float gain[32];
};

template<int Columns>
struct alignas(128) GdpValueTile {
    float value[96][Columns];
    float gate[32][Columns];
};

struct alignas(128) GdpPrepared {
    GdpPreparedCore core;
    GdpValueTile<16> values[4];
};

template<int Columns>
struct alignas(128) GdpStage {
    GdpPreparedCore core;
    GdpValueTile<Columns> data;
};

using GdpTile = GdpStage<16>;
using GdpThinTile = GdpStage<12>;
static_assert(sizeof(GdpThinTile) == 105984);
constexpr int kPreparedBytes = 2 * sizeof(GdpTile) + 128;
static_assert(sizeof(GdpPreparedCore) == 99840 && sizeof(GdpTile) == 108032);
static_assert(kPreparedBytes + 16 < 227 * 1024);
static_assert(flash422b::kBatchRows % kChunk == 0);
constexpr int kSingleChunks = flash422b::kPrefillRows / kChunk;
constexpr int kGroupedChunks = flash422b::kBatchRows / kChunk + H200_GDP_MAX_PROMPTS - 1;
static_assert(sizeof(GdpPrepared) * 20 * std::max(kSingleChunks, kGroupedChunks) <= 256 * 1024 * 1024);

__device__ __forceinline__ int gdp_column_offset(int n) {
    const int slab = n >> 4;
    return 128 * slab * (slab + 1) + (n & 15) * 16 * (slab + 1);
}

template<int Rows>
__device__ __forceinline__ void gdp_window_convolve(
    const uint16_t* input, int token, int stride, int channel, int conv_len,
    const uint16_t* history, const float* weights, int aligned_w, int tokens, float (&out)[Rows]
) {
    const float4 w = load_conv_w(weights, static_cast<size_t>(channel), aligned_w);
    float x[Rows + 3];
    if (token >= 3 && token + Rows <= tokens) {
        const uint16_t* begin = input + static_cast<size_t>(token - 3) * stride;
        #pragma unroll
        for (int t = 0; t < Rows + 3; ++t) x[t] = bf16_bits(__ldg(begin + t * stride));
    } else {
        #pragma unroll
        for (int t = 0; t < Rows + 3; ++t) {
            const int row = token - 3 + t;
            x[t] = row < 0 ? bf16_value(history, static_cast<size_t>(channel + 1) * conv_len + row)
                : row < tokens ? bf16_bits(__ldg(input + static_cast<size_t>(row) * stride)) : 0.f;
        }
    }
    #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        out[t] = token + t < tokens ? conv4_silu_f(w, x[t], x[t + 1], x[t + 2], x[t + 3]) : 0.f;
    }
}

template<int Rows>
__global__ void __launch_bounds__(128) gdp_prepare_channels_kernel(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* gate,
    const float* weight, const __grid_constant__ GdpPrefillPlan plan, int heads,
    int conv_len, int aligned_w, GdpPrepared* prepared
) {
    static_assert(Rows == 4 || Rows == 8);
    const GdpSequence& sequence = plan.sequences[blockIdx.z];
    const int token = blockIdx.y / 6 * Rows;
    const int tokens = sequence.tokens;
    if (token >= ((tokens + 31) & ~31)) return;
    const int part = blockIdx.y % 6;
    const int tid = threadIdx.x;
    const int head = blockIdx.x;
    const int t = token & 31;
    const size_t first = static_cast<size_t>(sequence.first_row) * heads;
    GdpPrepared& out = prepared[(sequence.first_chunk + (token >> 5)) * heads + head];
    const int channel = part * 128 + tid;
    if (channel >= 704) {
        const int d = channel - 704;
        const size_t offset = (first + head) * 64 + d;
        #pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const size_t idx = offset + static_cast<size_t>(token + i) * heads * 64;
            out.values[d >> 4].gate[t + i][d & 15] =
                token + i < tokens ? silu(bf16_bits(__ldg(gate + idx))) : 0.0f;
        }
        return;
    }
    const int width = part == 0 ? 128 : part < 4 ? 384 : 192;
    const int offset = head * width + (part == 0 ? tid : part < 4 ? channel - 128 : channel - 512);
    const int base = part == 0 ? 0 : part < 4 ? heads * 128 : heads * 512;
    const uint16_t* src = (part == 0 ? q : part < 4 ? k : v) + first * width + offset;
    float x[Rows];
    gdp_window_convolve(src, token, heads * width, base + offset, conv_len,
                        sequence.history, weight, aligned_w, tokens, x);
    if (!token) {
        gdp_advance_history(src, heads * width, sequence.history + static_cast<size_t>(base + offset) * conv_len,
                            tokens, conv_len);
    }
    if (part >= 4) {
        const int d = channel - 512;
        #pragma unroll
        for (int i = 0; i < Rows; ++i) {
            out.values[(d >> 4) & 3].value[3 * (t + i) + (d >> 6)][d & 15] = x[i];
        }
        return;
    }
    __shared__ __align__(16) float channels[Rows][128];
    #pragma unroll
    for (int i = 0; i < Rows; ++i) channels[i][tid] = x[i];
    __syncthreads();
    const int lane = tid & 31;
    #pragma unroll
    for (int i = 0; i < Rows; i += 4) {
        const int row = i + (tid >> 5);
        const float4 a = ld_sh_f4(channels[row] + 4 * lane);
        float sum = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, a.w * a.w)));
        sum = h200_warp_reduce_sum(sum);
        const float inv = 1.0f / sqrtf(fmaxf(sum, 1e-12f));
        const float scale = part != 0 ? inv : inv * kInvSqrt128;
        float* dst = part != 0 ? out.core.key[3 * (t + row) + part - 1] : out.core.query[t + row];
        st_f4(dst + 4 * lane, make_float4(a.x * scale, a.y * scale, a.z * scale, a.w * scale));
    }
}

__device__ __forceinline__ int gdp_tree_index(int n, int u) {
    return gdp_column_offset(n & ~15) + 16 * u + (n & 15);
}

constexpr int kDecayStride = 36;

__device__ __forceinline__ void gdp_store_gram(
    GdpPreparedCore& out, int u, int n, float x, float y, const float* decay, const float* beta
) {
    if ((u >> 4) <= (n >> 4)) {
        const int tu = fast_div3_u96(u);
        const float fx = decay[fast_div3_u96(n) * kDecayStride + tu] * beta[u];
        const float fy = decay[fast_div3_u96(n + 1) * kDecayStride + tu] * beta[u];
        *reinterpret_cast<float2*>(out.gram + gdp_tree_index(n, u)) =
            make_float2(u < n ? x * fx : 0.0f, u < n + 1 ? y * fy : 0.0f);
    }
}

__device__ __forceinline__ void gdp_store_kq(
    GdpPreparedCore& out, int u, int t, float raw, const float* decay, const float* beta
) {
    const int tu = fast_div3_u96(u);
    out.kq[t][u] = tu <= t ? raw * (decay[t * kDecayStride + tu] * beta[u]) : 0.0f;
}

__global__ void __launch_bounds__(128) gdp_prepare_correlations_kernel(
    const float* decay, const float* beta_logits, const float* a_log, const float* dt_bias,
    int heads, const __grid_constant__ GdpPrefillPlan plan, GdpPrepared* prepared
) {
    const GdpSequence& sequence = plan.sequences[blockIdx.z];
    const int tokens = sequence.tokens;
    if (blockIdx.y * 32 >= static_cast<unsigned>(tokens)) {
        return;
    }
    const size_t first = static_cast<size_t>(sequence.first_row) * heads;
    decay += first;
    beta_logits += first * 3;
    prepared += sequence.first_chunk * heads;
    __shared__ __align__(16) uint8_t storage[4 * 8192 + 1024];
    __shared__ float lg[32], beta[96], exp_diff[32 * kDecayStride];
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(storage));
    uint8_t* a = storage + ((1024u - addr) & 1023u);
    uint8_t* b = a + 16384;
    const int head = blockIdx.x;
    const int chunk = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int count = min(32, tokens - chunk * 32);
    GdpPreparedCore& out = prepared[chunk * heads + head].core;
    #pragma unroll 4
    for (int i = tid; i < 2048; i += 128) {
        const int row = i >> 4;
        const int c = i & 7;
        const float* src = (row < 96 ? out.key[row] : out.query[row - 96]) + (i & 15) * 8;
        const float4 x = ld_nc_f4(src);
        const float4 y = ld_nc_f4(src + 4);
        const __nv_bfloat162 p0 = h200_f32x2_to_bf16x2(x.x, x.y);
        const __nv_bfloat162 p1 = h200_f32x2_to_bf16x2(x.z, x.w);
        const __nv_bfloat162 p2 = h200_f32x2_to_bf16x2(y.x, y.y);
        const __nv_bfloat162 p3 = h200_f32x2_to_bf16x2(y.z, y.w);
        const int tile = (row >> 6) * 2 + ((i >> 3) & 1);
        const int dst = tile * 8192 + (row & 63) * 128 + (c ^ (row & 7)) * 16;
        h200_store_u4(a + dst, make_uint4(*reinterpret_cast<const uint32_t*>(&p0),
            *reinterpret_cast<const uint32_t*>(&p1), *reinterpret_cast<const uint32_t*>(&p2),
            *reinterpret_cast<const uint32_t*>(&p3)));
    }
    h200_tensor::proxy_fence();
    __syncthreads();
    float aa[32], ab[32], bb[32];
    h200_tensor::fence();
    wgmma_bf16_accum_tile_4<0>(aa, a, a);
    wgmma_bf16_accum_tile_4<0>(ab, a, b);
    wgmma_bf16_accum_tile_4<0>(bb, b, b);
    wgmma_bf16_accum_tile_4<1>(aa, a + 8192, a + 8192);
    wgmma_bf16_accum_tile_4<1>(ab, a + 8192, b + 8192);
    wgmma_bf16_accum_tile_4<1>(bb, b + 8192, b + 8192);
    h200_tensor::commit();
    if (warp == 0) {
        const size_t token = static_cast<size_t>(chunk * 32 + lane);
        const size_t idx = token * heads + head;
        float x = lane < count ? log_decay(__ldg(decay + idx), __ldg(a_log + head),
                                              __ldg(dt_bias + head)) : 0.0f;
        #pragma unroll
        for (int shift = 1; shift < 32; shift <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, x, shift);
            if (lane >= shift) {
                x += prev;
            }
        }
        lg[lane] = x;
        out.gain[lane] = expf(x);
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            beta[lane * 3 + r] = lane < count ? sigmoid(__ldg(beta_logits + idx * 3 + r)) : 0.0f;
        }
    }
    __syncthreads();
    if (tid < 96) {
        out.tail[tid] = expf(lg[count - 1] - lg[fast_div3_u96(tid)]) * beta[tid];
    }
    #pragma unroll
    for (int t = warp; t < 32; t += 4) {
        exp_diff[t * kDecayStride + lane] = lane <= t ? expf(lg[t] - lg[lane]) : 0.0f;
    }
    __syncthreads();
    h200_tensor::wait<0>();
    #pragma unroll
    for (int i = 0; i < 32; i += 2) {
        const int u = warp * 16 + group + ((i & 2) << 2);
        const int col = (i >> 2) * 8 + quad * 2;
        gdp_store_gram(out, u, col, aa[i], aa[i + 1], exp_diff, beta);
        if (col < 32) {
            gdp_store_gram(out, u, col + 64, ab[i], ab[i + 1], exp_diff, beta);
            if (u < 32) {
                gdp_store_gram(out, u + 64, col + 64, bb[i], bb[i + 1], exp_diff, beta);
            }
        } else {
            gdp_store_kq(out, u, col - 32, ab[i], exp_diff, beta);
            gdp_store_kq(out, u, col - 31, ab[i + 1], exp_diff, beta);
            if (u < 32) {
                gdp_store_kq(out, u + 64, col - 32, bb[i], exp_diff, beta);
                gdp_store_kq(out, u + 64, col - 31, bb[i + 1], exp_diff, beta);
            }
        }
    }
}

__device__ __forceinline__ int gdp_thin_first(int part) {
    return (part / 3) * 32 + (part % 3) * 12;
}

__device__ __forceinline__ int gdp_thin_columns(int part) {
    return part % 3 == 2 ? 8 : 12;
}

__device__ __forceinline__ int gdp_thin_source(int part, int index) {
    const int local = index % 3;
    if (local * 4 >= gdp_thin_columns(part)) return -1;
    const int vector = gdp_thin_first(part) / 4 + local;
    return (vector >> 2) * 512 + (index / 3) * 4 + (vector & 3);
}

template<int Columns>
__device__ __forceinline__ void gdp_issue_tile(
    GdpStage<Columns>* tile, const GdpPrepared* src, int part, uint64_t* ready
) {
    static_assert(Columns == 12 || Columns == 16);
    if (!threadIdx.x) {
        constexpr int bytes = Columns == 12 ? sizeof(GdpPreparedCore) : sizeof(GdpTile);
        h200_mbarrier_expect_tx(ready, bytes);
        h200_bulk_to_shared(&tile->core, &src->core, sizeof(GdpPreparedCore), ready);
        if constexpr (Columns == 16) {
            h200_bulk_to_shared(&tile->data, &src->values[part], sizeof(tile->data), ready);
        }
    }
    if constexpr (Columns == 12) {
        const uint8_t* from = reinterpret_cast<const uint8_t*>(src->values);
        uint8_t* to = reinterpret_cast<uint8_t*>(&tile->data);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int index = j * 192 + threadIdx.x;
            const int vector = gdp_thin_source(part, index);
            if (vector >= 0) h200_cp_async_cg_16(to + 16 * index, from + 16 * vector);
        }
        h200_cp_async_commit();
    }
}

__device__ __forceinline__ float gdp_register_dot(float4 a, float4 b, float4 x, float4 y) {
    float dot = fmaf(a.x, x.x, fmaf(a.y, x.y, fmaf(a.z, x.z, a.w * x.w)));
    return fmaf(b.x, y.x, fmaf(b.y, y.y, fmaf(b.z, y.z, fmaf(b.w, y.w, dot))));
}

__device__ __forceinline__ float gdp_tree_keep(float current, float x, int lane, int i) {
    asm("{ .reg .pred chosen; setp.eq.s32 chosen, %1, %2; @chosen mov.b32 %0, %3; }"
        : "+f"(current) : "r"(lane), "r"(i), "f"(x));
    return current;
}

__device__ __forceinline__ int gdp_tree_reverse(int x) {
    return ((x & 1) << 3) | ((x & 2) << 1) | ((x & 4) >> 1) | ((x & 8) >> 3);
}

template<int Width>
__device__ __forceinline__ float gdp_reduce_rows(float (&rows)[Width], int lane) {
    #pragma unroll
    for (int step = 1; step < Width; step <<= 1) {
        const int off = 8 / step;
        #pragma unroll
        for (int i = 0; i < Width; i += 2 * step) {
            const float a = rows[i];
            const float b = rows[i + step];
            const float self = lane & off ? b : a;
            const float cross = lane & off ? a : b;
            rows[i] = self + __shfl_xor_sync(0xffffffffu, cross, off);
        }
    }
    #pragma unroll
    for (int off = 8 / Width; off > 0; off >>= 1) {
        rows[0] += __shfl_xor_sync(0xffffffffu, rows[0], off);
    }
    return rows[0];
}

template<int Width, int Columns>
__device__ __forceinline__ float gdp_reuse_dot(
    const GdpStage<Columns>& tile, int base, int lane, int value, float4 st0, float4 st1,
    float4 (&x)[Width], float4 (&y)[Width]
) {
    float dot[Width];
    #pragma unroll
    for (int i = 0; i < Width; ++i) {
        const float* row = tile.core.key[base + i] + lane * 4;
        x[i] = ld_sh_f4(row);
        y[i] = ld_sh_f4(row + 64);
        dot[i] = gdp_register_dot(st0, st1, x[i], y[i]);
    }
    const float total = gdp_reduce_rows(dot, lane);
    const int n = base + (gdp_tree_reverse(lane) & (Width - 1));
    return fmaf(-tile.core.gain[fast_div3_u96(n)], total, tile.data.value[n][value]);
}

__device__ __forceinline__ void gdp_masked_fma(float& c, float a, float b, int n, int updates) {
    asm("{ .reg .pred valid; setp.lt.s32 valid, %1, %2; @valid fma.rn.f32 %0, %3, %4, %0; }"
        : "+f"(c) : "r"(n), "r"(updates), "f"(a), "f"(b));
}

__device__ __forceinline__ void gdp_reuse_update(
    float4& next0, float4& next1, float4 a, float4 b, float coeff, int n, int updates
) {
    gdp_masked_fma(next0.x, coeff, a.x, n, updates);
    gdp_masked_fma(next0.y, coeff, a.y, n, updates);
    gdp_masked_fma(next0.z, coeff, a.z, n, updates);
    gdp_masked_fma(next0.w, coeff, a.w, n, updates);
    gdp_masked_fma(next1.x, coeff, b.x, n, updates);
    gdp_masked_fma(next1.y, coeff, b.y, n, updates);
    gdp_masked_fma(next1.z, coeff, b.z, n, updates);
    gdp_masked_fma(next1.w, coeff, b.w, n, updates);
}

template<int Slab = 0, int Columns>
__device__ __forceinline__ void gdp_reuse_solve(
    float (&owned)[6], float (&future)[5][16], float4 st0, float4 st1,
    float4& next0, float4& next1, int updates, int lane, int value, const GdpStage<Columns>& tile
) {
    constexpr int Width = 4;
    if constexpr (!Slab) {
        const float gain = tile.core.gain[updates / 3 - 1];
        next0 = make_float4(st0.x * gain, st0.y * gain, st0.z * gain, st0.w * gain);
        next1 = make_float4(st1.x * gain, st1.y * gain, st1.z * gain, st1.w * gain);
    }
    owned[Slab] = 0.0f;
    if (updates > 16 * Slab) {
        const float* gram = tile.core.gram + gdp_tree_index(16 * Slab, 0) + gdp_tree_reverse(lane);
        float leaf[16] = {};
        if constexpr (Slab > 0) {
            #pragma unroll 16
            for (int i = 0; i < 16; ++i) leaf[i] = future[Slab - 1][i];
        }
        float pair[8], quad[4], oct[2];
        #pragma unroll 8
        for (int i = 0; i < 8; ++i) pair[i] = leaf[i] + leaf[i + 8];
        #pragma unroll 4
        for (int i = 0; i < 4; ++i) quad[i] = pair[i] + pair[i + 4];
        #pragma unroll 2
        for (int i = 0; i < 2; ++i) oct[i] = quad[i] + quad[i + 2];
        float current = 0.0f;
        #pragma unroll
        for (int base = 0; base < 16; base += Width) {
            float4 x[Width], y[Width];
            const float rhs = gdp_reuse_dot(tile, Slab * 16 + base, lane, value, st0, st1, x, y);
            #pragma unroll
            for (int j = 0; j < Width; ++j) {
                const int i = base + j;
                const int n = 16 * Slab + i;
                const float solution = rhs + (oct[0] + oct[1]);
                const float solved = __shfl_sync(0xffffffffu, solution, gdp_tree_reverse(i), 16);
                current = gdp_tree_keep(current, solved, lane, i);
                if constexpr (Slab < 5) {
                    #pragma unroll
                    for (int later = Slab + 1; later < 6; ++later) {
                        const int column = later * 16 + gdp_tree_reverse(lane);
                        const float weight = tile.core.gram[gdp_tree_index(column, n)];
                        const float previous = Slab ? future[later - 1][i] : 0.f;
                        future[later - 1][i] = fmaf(-solved, weight, previous);
                    }
                }
                leaf[i] = fmaf(-solved, gram[Slab * 256 + i * 16], leaf[i]);
                pair[i & 7] = leaf[i & 7] + leaf[(i & 7) + 8];
                quad[i & 3] = pair[i & 3] + pair[(i & 3) + 4];
                oct[i & 1] = quad[i & 1] + quad[(i & 1) + 2];
                gdp_reuse_update(next0, next1, x[j], y[j], tile.core.tail[n] * solved, n, updates);
            }
        }
        owned[Slab] = current;
    }
    if constexpr (Slab < 5) {
        gdp_reuse_solve<Slab + 1>(owned, future, st0, st1, next0, next1, updates, lane, value, tile);
    }
}

template<int Width, int Columns>
__device__ __forceinline__ void gdp_query_groups(
    GdpStage<Columns>& tile, float4 st0, float4 st1, const float (&owned)[6], int lane, int value, int count
) {
    const int local = gdp_tree_reverse(lane);
    #pragma unroll
    for (int base = 0; base < 32; base += Width) {
        if (base >= count) continue;
        float dots[Width], results[Width] = {};
        #pragma unroll
        for (int i = 0; i < Width; ++i) {
            const int t = base + i;
            const float* row = tile.core.query[t] + 4 * lane;
            dots[i] = gdp_register_dot(st0, st1, ld_sh_f4(row), ld_sh_f4(row + 64));
            #pragma unroll
            for (int slab = 0; slab < 6; ++slab) {
                const int u = 16 * slab + lane;
                if (u <= 3 * t + 2) {
                    results[i] = fmaf(owned[slab], tile.core.kq[t][u], results[i]);
                }
            }
        }
        const float dot = gdp_reduce_rows(dots, lane);
        const float result = gdp_reduce_rows(results, lane);
        const int t = base + local;
        if (local < Width && t < count) {
            tile.data.gate[t][value] *= fmaf(tile.core.gain[t], dot, result);
        }
    }
}

template<int Columns>
__global__ void __launch_bounds__(16 * Columns, 1) gdp_apply_chunks_kernel(
    const GdpPrepared* prepared, const __grid_constant__ GdpPrefillPlan plan, float* output, int heads
) {
    const GdpSequence& sequence = plan.sequences[blockIdx.z];
    const int tokens = sequence.tokens;
    prepared += sequence.first_chunk * heads;
    output += static_cast<size_t>(sequence.first_row) * heads * 64;
    extern __shared__ uint8_t raw_smem[];
    __shared__ uint64_t ready[2];
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(raw_smem));
    auto* tiles = reinterpret_cast<GdpStage<Columns>*>(raw_smem + ((128u - addr) & 127u));
    const int head = blockIdx.x;
    const int part = blockIdx.y;
    const int first = Columns == 12 ? gdp_thin_first(part) : part * 16;
    const int columns = Columns == 12 ? gdp_thin_columns(part) : 16;
    const int tid = threadIdx.x;
    const int value = tid >> 4;
    const int lane = tid & 15;
    if (!tid) {
        h200_mbarrier_init(ready, 1u);
        h200_mbarrier_init(ready + 1, 1u);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    gdp_issue_tile(tiles, prepared + head, part, ready);
    float* state = sequence.recurrent + (static_cast<size_t>(head) * 64 + first) * 128 + lane * 4;
    float4 st0{}, st1{};
    if (Columns == 16 || value < columns) {
        st0 = ld_f4(state + value * 128);
        st1 = ld_f4(state + value * 128 + 64);
    }
    __syncthreads();
    const int chunks = (tokens + 31) / 32;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int stage = chunk & 1;
        GdpStage<Columns>& tile = tiles[stage];
        const int count = min(32, tokens - chunk * 32);
        if constexpr (Columns == 12) h200_cp_async_wait<0>();
        h200_mbarrier_wait(ready + stage, (chunk >> 1) & 1);
        __syncthreads();
        if ((Columns == 12 || !tid) && chunk + 1 < chunks) {
            h200_tensor::proxy_fence();
            gdp_issue_tile(tiles + (stage ^ 1), prepared + (chunk + 1) * heads + head, part,
                           ready + (stage ^ 1));
        }
        if (Columns == 16 || value < columns) {
            float owned[6];
            float future[5][16];
            float4 next0, next1;
            gdp_reuse_solve(owned, future, st0, st1, next0, next1, count * 3, lane, value, tile);
            gdp_query_groups<8>(tile, st0, st1, owned, lane, value, count);
            st0 = next0;
            st1 = next1;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = tid / Columns + j * 16;
            const int col = tid % Columns;
            if (t < count && col < columns) {
                const size_t row = static_cast<size_t>(chunk * 32 + t) * heads + head;
                output[row * 64 + first + col] = tile.data.gate[t][col];
            }
        }
    }
    __syncthreads();
    if (!tid) {
        h200_mbarrier_inval(ready);
        h200_mbarrier_inval(ready + 1);
    }
    if (Columns == 16 || value < columns) {
        st_f4(state + value * 128, st0);
        st_f4(state + value * 128 + 64, st1);
    }
}

H200Status ensure_gdp_prepared_smem() {
    static std::atomic<uint64_t> mask{0u};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
        return H200_ERR_CUDA;
    }
    const uint64_t bit = 1ull << device;
    if (!(mask.load(std::memory_order_acquire) & bit)) {
        if (cudaFuncSetAttribute(gdp_apply_chunks_kernel<12>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 2 * sizeof(GdpThinTile) + 128) != cudaSuccess ||
            cudaFuncSetAttribute(gdp_apply_chunks_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kPreparedBytes) != cudaSuccess) {
            return H200_ERR_CUDA;
        }
        mask.fetch_or(bit, std::memory_order_release);
    }
    return H200_OK;
}

}

extern "C" H200Status h200_gdp_prefill_prepared(
    const uint16_t* q, const uint16_t* k, const uint16_t* v,
    const uint16_t* gate, const float* decay, const float* beta_logits,
    const float* a_log, const float* dt_bias,
    const float* output_norm_weight, const float* conv_weight,
    const H200GdpPrompt* prompts, int sequences, float* output, int tokens, int heads,
    int key_dim, int value_dim, int conv_channels, int conv_len,
    void* workspace, size_t workspace_bytes, void* stream
) {
    if (!prompts || sequences < 1 || sequences > H200_GDP_MAX_PROMPTS || tokens < 1 ||
        tokens > 65504 || heads < 1 || heads > 65535) {
        return H200_ERR_INVALID;
    }
    if (sequences == 1 && prompts->tokens == tokens &&
        (tokens <= 16 || !pointer_aligned(prompts->recurrent, 16))) {
        return h200_gdp_prefill(q, k, v, gate, decay, beta_logits, a_log, dt_bias, output_norm_weight,
            conv_weight, prompts->recurrent, prompts->conv, output, tokens, heads, key_dim,
            value_dim, conv_channels, conv_len, stream);
    }
    if (!workspace || !pointer_aligned(workspace, 128) ||
        !valid_gdp(q, k, v, gate, decay, beta_logits, a_log, dt_bias, output_norm_weight,
            conv_weight, prompts->recurrent, prompts->conv, output, heads, key_dim, value_dim,
            conv_channels, conv_len)) {
        return H200_ERR_INVALID;
    }
    const size_t state_bytes = static_cast<size_t>(heads) * kMaxKey * kMaxValue * sizeof(float);
    const size_t history_bytes = static_cast<size_t>(conv_channels) * conv_len * sizeof(uint16_t);
    GdpPrefillPlan plan{};
    int chunks = 0;
    int longest = 0;
    for (int i = 0; i < sequences; ++i) {
        const H200GdpPrompt& prompt = prompts[i];
        if (prompt.tokens < 2 || prompt.tokens > tokens - plan.rows || !prompt.recurrent ||
            !prompt.conv || !pointer_aligned(prompt.recurrent, 16)) {
            return H200_ERR_INVALID;
        }
        if (gdp_overlaps(prompt.recurrent, state_bytes, prompt.conv, history_bytes)) {
            return H200_ERR_INVALID;
        }
        for (int j = 0; j < i; ++j) {
            if (gdp_overlaps(prompt.recurrent, state_bytes, prompts[j].recurrent, state_bytes) ||
                gdp_overlaps(prompt.recurrent, state_bytes, prompts[j].conv, history_bytes) ||
                gdp_overlaps(prompt.conv, history_bytes, prompts[j].recurrent, state_bytes) ||
                gdp_overlaps(prompt.conv, history_bytes, prompts[j].conv, history_bytes)) {
                return H200_ERR_INVALID;
            }
        }
        plan.sequences[i] = {prompt.recurrent, prompt.conv, prompt.tokens, plan.rows, chunks};
        plan.rows += prompt.tokens;
        const int count = (prompt.tokens + 31) / 32;
        chunks += count;
        longest = count > longest ? count : longest;
    }
    if (plan.rows != tokens || static_cast<size_t>(chunks) * heads * sizeof(GdpPrepared) > workspace_bytes) {
        return H200_ERR_INVALID;
    }
    if (sequences > 1) {
        std::sort(plan.sequences, plan.sequences + sequences,
            [](const GdpSequence& a, const GdpSequence& b) { return a.tokens > b.tokens; });
    }
    if (ensure_gdp_prepared_smem() != H200_OK) {
        return H200_ERR_CUDA;
    }
    GdpPrepared* prepared = static_cast<GdpPrepared*>(workspace);
    const auto s = static_cast<cudaStream_t>(stream);
    const int aligned_w = pointer_aligned(conv_weight, 16);
    if (longest <= 4) {
        gdp_prepare_channels_kernel<4><<<dim3(heads, longest * 48, sequences), 128, 0, s>>>(
            q, k, v, gate, conv_weight, plan, heads, conv_len, aligned_w, prepared);
    } else {
        gdp_prepare_channels_kernel<8><<<dim3(heads, longest * 24, sequences), 128, 0, s>>>(
            q, k, v, gate, conv_weight, plan, heads, conv_len, aligned_w, prepared);
    }
    if (launch_status() != H200_OK) {
        return H200_ERR_CUDA;
    }
    gdp_prepare_correlations_kernel<<<dim3(heads, longest, sequences), 128, 0, s>>>(
        decay, beta_logits, a_log, dt_bias, heads, plan, prepared);
    if (launch_status() != H200_OK) {
        return H200_ERR_CUDA;
    }
    if (sequences == 1 && heads == 20) {
        const int bytes = (longest == 1 ? 1 : 2) * sizeof(GdpThinTile) + 128;
        gdp_apply_chunks_kernel<12><<<dim3(heads, 6, sequences), 192, bytes, s>>>(
            prepared, plan, output, heads);
    } else {
        const int bytes = longest == 1 ? sizeof(GdpTile) + 128 : kPreparedBytes;
        gdp_apply_chunks_kernel<16><<<dim3(heads, 4, sequences), 256, bytes, s>>>(
            prepared, plan, output, heads);
    }
    if (launch_status() != H200_OK) {
        return H200_ERR_CUDA;
    }
    gdp_prefill_norm_kernel<<<dim3(heads, (tokens + 3) / 4), 128, 0, s>>>(
        output_norm_weight, output, tokens, heads, value_dim);
    return launch_status();
}
