#pragma once

extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ topk_ids,
    const __half* __restrict__ X_fp16,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    const int slot = blockIdx.y;
    const int tok = blockIdx.z;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= 512) return;

    topk_ids += (size_t)tok * 8;
    X_fp16 += (size_t)tok * 2048;
    mid_out_bf += (size_t)tok * 4096;

    pdl_wait_primary();

    const int e = topk_ids[slot];
    const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
    const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int i = lane + iter * 32;
        const __half* xh = X_fp16 + (i << 5);

        const uint4 gr = ld_cs_u4(g_ptr + i);
        const uint4 ur = ld_cs_u4(u_ptr + i);
        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gr);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ur);
        const float2 gs = fp8x2_to_f2(ld_cs_u16_sm120(gs_ptr + i));
        const float2 us = fp8x2_to_f2(ld_cs_u16_sm120(us_ptr + i));

        {
            const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
            const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);

            __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(gb[0]), x0[0]);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[1]), x0[1], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[2]), x0[2], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[3]), x0[3], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[4]), x1[0], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[5]), x1[1], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[6]), x1[2], a0);
            a0 = __hfma2(decode_fp4x2_to_h2_sm120(gb[7]), x1[3], a0);
            const float2 fg = __half22float2(a0);
            g_acc = fmaf(fg.x + fg.y, gs.x, g_acc);

            __half2 b0 = __hmul2(decode_fp4x2_to_h2_sm120(ub[0]), x0[0]);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[1]), x0[1], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[2]), x0[2], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[3]), x0[3], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[4]), x1[0], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[5]), x1[1], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[6]), x1[2], b0);
            b0 = __hfma2(decode_fp4x2_to_h2_sm120(ub[7]), x1[3], b0);
            const float2 fu = __half22float2(b0);
            u_acc = fmaf(fu.x + fu.y, us.x, u_acc);
        }
        {
            const uint4 xr2 = *reinterpret_cast<const uint4*>(xh + 16);
            const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 24);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);

            __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(gb[8]),  x2[0]);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[9]),  x2[1], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[10]), x2[2], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[11]), x2[3], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[12]), x3[0], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[13]), x3[1], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[14]), x3[2], a1);
            a1 = __hfma2(decode_fp4x2_to_h2_sm120(gb[15]), x3[3], a1);
            const float2 fg = __half22float2(a1);
            g_acc = fmaf(fg.x + fg.y, gs.y, g_acc);

            __half2 b1 = __hmul2(decode_fp4x2_to_h2_sm120(ub[8]),  x2[0]);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[9]),  x2[1], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[10]), x2[2], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[11]), x2[3], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[12]), x3[0], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[13]), x3[1], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[14]), x3[2], b1);
            b1 = __hfma2(decode_fp4x2_to_h2_sm120(ub[15]), x3[3], b1);
            const float2 fu = __half22float2(b1);
            u_acc = fmaf(fu.x + fu.y, us.y, u_acc);
        }
    }

    const float g_sum = warp_reduce_sum(g_acc) * gate_ts[e];
    const float u_sum = warp_reduce_sum(u_acc) * up_ts[e];
    if (lane == 0) {
        mid_out_bf[(size_t)slot * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
    }
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 6) void moe_nvfp4_down_reduce_b1_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    float* __restrict__ out
) {
    const int tok = blockIdx.y;
    topk_ids += (size_t)tok * 8;
    topk_weights += (size_t)tok * 8;
    mid_in_bf += (size_t)tok * 4096;
    shared_out += (size_t)tok * 2048;
    if (shared_gate != nullptr) {
        shared_gate += tok;
    }
    out += (size_t)tok * 2048;

    __shared__ int32_t s_ids[8];
    __shared__ float s_rw[8];
    __shared__ float s_sg;

    pdl_wait_primary();

    if (threadIdx.x < 8) {
        const int e = topk_ids[threadIdx.x];
        s_ids[threadIdx.x] = e;
        s_rw[threadIdx.x] = topk_weights[threadIdx.x] * down_ts[e];
    }
    if (threadIdx.x == 8) {
        s_sg = (shared_gate != nullptr) ? sigmoid_f(shared_gate[0]) : 1.0f;
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;
    const int hlane = lane & 15;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= 2048) return;

    float total_acc = 0.0f;

    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int slot = pair * 2 + half;
        const int e = s_ids[slot];
        const float rw = s_rw[slot];

        const size_t row_off_u8 = ((size_t)e * 2048 + row) * 256;
        const size_t row_off_sc = ((size_t)e * 2048 + row) * 32;
        const uint4 raw = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + row_off_u8) + hlane);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(__ldg(reinterpret_cast<const uint16_t*>(down_sc + row_off_sc) + hlane));

        const __nv_bfloat16* mh = mid_in_bf + (size_t)slot * 512 + (hlane << 5);
        float v;
        {
            const uint4 mr0 = *reinterpret_cast<const uint4*>(mh);
            const uint4 mr1 = *reinterpret_cast<const uint4*>(mh + 8);
            const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
            const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
            __nv_bfloat162 a0 = __hmul2(decode_fp4x2_to_bf16x2_sm120(bytes[0]), m0[0]);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[1]), m0[1], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[2]), m0[2], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[3]), m0[3], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[4]), m1[0], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[5]), m1[1], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[6]), m1[2], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[7]), m1[3], a0);
            const float2 f0 = __bfloat1622float2(a0);
            v = (f0.x + f0.y) * sc.x;
        }
        {
            const uint4 mr2 = *reinterpret_cast<const uint4*>(mh + 16);
            const uint4 mr3 = *reinterpret_cast<const uint4*>(mh + 24);
            const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
            const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);
            __nv_bfloat162 a1 = __hmul2(decode_fp4x2_to_bf16x2_sm120(bytes[8]),  m2[0]);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[9]),  m2[1], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[10]), m2[2], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[11]), m2[3], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[12]), m3[0], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[13]), m3[1], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[14]), m3[2], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(bytes[15]), m3[3], a1);
            const float2 f1 = __bfloat1622float2(a1);
            v = fmaf(f1.x + f1.y, sc.y, v);
        }

        total_acc = fmaf(v, rw, total_acc);
    }

    const float sum = warp_reduce_sum(total_acc);
    if (lane == 0) {
        out[row] = fmaf(s_sg, shared_out[row], sum);
    }
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 3) void fused_router_and_shared_gate_up_v7_sm120(
    const __nv_bfloat16* __restrict__ W_router_bf16,
    const uint8_t* __restrict__ W_sh_gate_u8,
    const uint8_t* __restrict__ W_sh_gate_sc,
    float sh_gate_ts,
    const uint8_t* __restrict__ W_sh_up_u8,
    const uint8_t* __restrict__ W_sh_up_sc,
    float sh_up_ts,
    const float* __restrict__ x_f32,
    const __half* __restrict__ x_fp16,
    float* __restrict__ router_logits,
    float* __restrict__ sh_mid,
    int N_sh,
    int K,
    int B
) {
    if (B <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) uint4 s_x[8][256];
    __shared__ float s_red[8][8];

    pdl_wait_primary();

    const bool v9_balanced = (gridDim.x == static_cast<unsigned>(128 + ((N_sh + 3) >> 2)));
    const int router_blocks = v9_balanced ? 128 : 256;

    if (static_cast<int>(blockIdx.x) < router_blocks) {
        if (v9_balanced) {
            const int half_b = warp_id >> 2;
            const int sub_warp = warp_id & 3;
            const int sub_tid = tid & 127;
            const int row = static_cast<int>(blockIdx.x) * 2 + half_b;
            const uint4* w_row = reinterpret_cast<const uint4*>(W_router_bf16 + (size_t)row * K);
            const int k_vec = K >> 3;

            for (int b0 = 0; b0 < B; b0 += 8) {
                const int tile = min(8, B - b0);
                float acc[8];
                #pragma unroll
                for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

                for (int i = sub_tid; i < k_vec; i += 128) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + i);
                    const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 w0 = __bfloat1622float2(bf2[0]);
                    const float2 w1 = __bfloat1622float2(bf2[1]);
                    const float2 w2 = __bfloat1622float2(bf2[2]);
                    const float2 w3 = __bfloat1622float2(bf2[3]);
                    const int x_off = i << 3;

                    for (int bi = 0; bi < tile; ++bi) {
                        const float* xb = x_f32 + (size_t)(b0 + bi) * K + x_off;
                        const float4 x0 = *reinterpret_cast<const float4*>(xb);
                        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                        acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
                        acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
                    }
                }

                for (int bi = 0; bi < tile; ++bi) {
                    const float ws = warp_reduce_sum(acc[bi]);
                    if (lane == 0) s_red[bi][warp_id] = ws;
                }
                __syncthreads();

                if (sub_warp == 0 && lane < tile) {
                    const int base_w = half_b << 2;
                    router_logits[(size_t)(b0 + lane) * 256 + row] =
                        s_red[lane][base_w] + s_red[lane][base_w + 1]
                        + s_red[lane][base_w + 2] + s_red[lane][base_w + 3];
                }
                __syncthreads();
            }
        } else {
            const int row = blockIdx.x;
            const uint4* w_row = reinterpret_cast<const uint4*>(W_router_bf16 + (size_t)row * K);

            for (int b0 = 0; b0 < B; b0 += 8) {
                const int tile = min(8, B - b0);
                float acc[8];
                #pragma unroll
                for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

                if (K == 2048) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + tid);
                    const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 w0 = __bfloat1622float2(bf2[0]);
                    const float2 w1 = __bfloat1622float2(bf2[1]);
                    const float2 w2 = __bfloat1622float2(bf2[2]);
                    const float2 w3 = __bfloat1622float2(bf2[3]);
                    const int x_off = tid << 3;

                    for (int bi = 0; bi < tile; ++bi) {
                        const float* xb = x_f32 + (size_t)(b0 + bi) * 2048 + x_off;
                        const float4 x0 = *reinterpret_cast<const float4*>(xb);
                        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                        acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
                        acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
                    }
                } else {
                    const int k_vec = K >> 3;
                    for (int i = tid; i < k_vec; i += 256) {
                        const uint4 raw = ld_cs_u4_sm120(w_row + i);
                        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                        const float2 w0 = __bfloat1622float2(bf2[0]);
                        const float2 w1 = __bfloat1622float2(bf2[1]);
                        const float2 w2 = __bfloat1622float2(bf2[2]);
                        const float2 w3 = __bfloat1622float2(bf2[3]);
                        const int x_off = i << 3;

                        for (int bi = 0; bi < tile; ++bi) {
                            const float* xb = x_f32 + (size_t)(b0 + bi) * K + x_off;
                            const float4 x0 = *reinterpret_cast<const float4*>(xb);
                            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                            acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
                            acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
                        }
                    }
                }

                for (int bi = 0; bi < tile; ++bi) {
                    const float ws = warp_reduce_sum(acc[bi]);
                    if (lane == 0) s_red[bi][warp_id] = ws;
                }
                __syncthreads();

                if (tid < 32) {
                    for (int bi = 0; bi < tile; ++bi) {
                        float tot = (tid < 8) ? s_red[bi][tid] : 0.0f;
                        tot = warp_reduce_sum(tot);
                        if (tid == 0) {
                            router_logits[(size_t)(b0 + bi) * 256 + row] = tot;
                        }
                    }
                }
                __syncthreads();
            }
        }
    } else {
        const int sub = static_cast<int>(blockIdx.x) - router_blocks;
        const int row = v9_balanced ? (sub * 4 + (warp_id >> 1)) : (sub * 8 + warp_id);
        const int k_start_lane = v9_balanced ? (((warp_id & 1) << 5) + lane) : lane;
        const int k_stride = v9_balanced ? 64 : 32;
        const int scales_per_row = K >> 4;
        const uint4* wg_row = (row < N_sh) ? reinterpret_cast<const uint4*>(W_sh_gate_u8 + (size_t)row * (K >> 1)) : nullptr;
        const uint16_t* gs_row = (row < N_sh) ? reinterpret_cast<const uint16_t*>(W_sh_gate_sc + (size_t)row * scales_per_row) : nullptr;
        const uint4* wu_row = (row < N_sh) ? reinterpret_cast<const uint4*>(W_sh_up_u8 + (size_t)row * (K >> 1)) : nullptr;
        const uint16_t* us_row = (row < N_sh) ? reinterpret_cast<const uint16_t*>(W_sh_up_sc + (size_t)row * scales_per_row) : nullptr;
        const int swiz_tid = smem_x_swiz_u4_sm120(tid >> 2, tid & 3);

        for (int b0 = 0; b0 < B; b0 += 8) {
            const int tile = min(8, B - b0);
            float acc[8];

            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

            if (K <= 2048) {
                const int tile_u4 = K >> 3;
                const int tile_vec = K >> 5;
                if (tid < tile_u4) {
                    for (int bi = 0; bi < tile; ++bi) {
                        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_fp16 + (size_t)(b0 + bi) * K);
                        s_x[bi][swiz_tid] = x_u4[tid];
                    }
                }
                __syncthreads();

                if (row < N_sh) {
                    for (int c = k_start_lane; c < tile_vec; c += k_stride) {
                        const uint4 raw = ld_cs_u4_sm120(wg_row + c);
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                        const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(gs_row + c));
                        const int s0 = smem_x_swiz_u4_sm120(c, 0);
                        const int s1 = smem_x_swiz_u4_sm120(c, 1);
                        const int s2 = smem_x_swiz_u4_sm120(c, 2);
                        const int s3 = smem_x_swiz_u4_sm120(c, 3);
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr0 = s_x[bi][s0];
                                const uint4 xr1 = s_x[bi][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
                            }
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr2 = s_x[bi][s2];
                                const uint4 xr3 = s_x[bi][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
                            }
                        }
                    }
                    for (int bi = 0; bi < tile; ++bi) {
                        const float gs = warp_reduce_sum(acc[bi]) * sh_gate_ts;
                        if (lane == 0) s_red[warp_id][bi] = gs;
                    }

                    #pragma unroll
                    for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;
                    for (int c = k_start_lane; c < tile_vec; c += k_stride) {
                        const uint4 raw = ld_cs_u4_sm120(wu_row + c);
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                        const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(us_row + c));
                        const int s0 = smem_x_swiz_u4_sm120(c, 0);
                        const int s1 = smem_x_swiz_u4_sm120(c, 1);
                        const int s2 = smem_x_swiz_u4_sm120(c, 2);
                        const int s3 = smem_x_swiz_u4_sm120(c, 3);
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr0 = s_x[bi][s0];
                                const uint4 xr1 = s_x[bi][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
                            }
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr2 = s_x[bi][s2];
                                const uint4 xr3 = s_x[bi][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
                            }
                        }
                    }
                    if (!v9_balanced) {
                        for (int bi = 0; bi < tile; ++bi) {
                            const float u_sum = warp_reduce_sum(acc[bi]) * sh_up_ts;
                            if (lane == 0) {
                                sh_mid[(size_t)(b0 + bi) * N_sh + row] = silu_f(s_red[warp_id][bi]) * u_sum;
                            }
                        }
                    }
                }
                if (v9_balanced) {
                    __shared__ float s_up[8][8];
                    if (row < N_sh) {
                        for (int bi = 0; bi < tile; ++bi) {
                            const float u_part = warp_reduce_sum(acc[bi]) * sh_up_ts;
                            if (lane == 0) s_up[warp_id][bi] = u_part;
                        }
                    }
                    __syncthreads();
                    if (row < N_sh && ((warp_id & 1) == 0) && lane < tile) {
                        const float g_sum = s_red[warp_id][lane] + s_red[warp_id + 1][lane];
                        const float u_sum = s_up[warp_id][lane] + s_up[warp_id + 1][lane];
                        sh_mid[(size_t)(b0 + lane) * N_sh + row] = silu_f(g_sum) * u_sum;
                    }
                }
                __syncthreads();
            } else {
                for (int k0 = 0; k0 < K; k0 += 2048) {
                    const int tile_k = min(2048, K - k0);
                    const int tile_u4 = tile_k >> 3;
                    const int tile_vec = tile_k >> 5;
                    const int vec_base = k0 >> 5;
                    if (tid < tile_u4) {
                        for (int bi = 0; bi < tile; ++bi) {
                            const uint4* x_u4 = reinterpret_cast<const uint4*>(x_fp16 + (size_t)(b0 + bi) * K + k0);
                            s_x[bi][swiz_tid] = x_u4[tid];
                        }
                    }
                    __syncthreads();

                    if (row < N_sh) {
                        for (int c = k_start_lane; c < tile_vec; c += k_stride) {
                            const uint4 raw = ld_cs_u4_sm120(wg_row + vec_base + c);
                            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                            const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(gs_row + vec_base + c));
                            const int s0 = smem_x_swiz_u4_sm120(c, 0);
                            const int s1 = smem_x_swiz_u4_sm120(c, 1);
                            const int s2 = smem_x_swiz_u4_sm120(c, 2);
                            const int s3 = smem_x_swiz_u4_sm120(c, 3);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr0 = s_x[bi][s0];
                                const uint4 xr1 = s_x[bi][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), x0[0]);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), x0[1], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), x0[2], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), x0[3], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), x1[0], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), x1[1], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), x1[2], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);

                                const uint4 xr2 = s_x[bi][s2];
                                const uint4 xr3 = s_x[bi][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[8]), x2[0]);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[9]), x2[1], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[10]), x2[2], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[11]), x2[3], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[12]), x3[0], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[13]), x3[1], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[14]), x3[2], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[15]), x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
                            }
                        }
                    }
                    __syncthreads();
                }
                if (row < N_sh) {
                    for (int bi = 0; bi < tile; ++bi) {
                        const float gs = warp_reduce_sum(acc[bi]) * sh_gate_ts;
                        if (lane == 0) s_red[warp_id][bi] = gs;
                    }
                }
                #pragma unroll
                for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;
                for (int k0 = 0; k0 < K; k0 += 2048) {
                    const int tile_k = min(2048, K - k0);
                    const int tile_u4 = tile_k >> 3;
                    const int tile_vec = tile_k >> 5;
                    const int vec_base = k0 >> 5;
                    if (tid < tile_u4) {
                        for (int bi = 0; bi < tile; ++bi) {
                            const uint4* x_u4 = reinterpret_cast<const uint4*>(x_fp16 + (size_t)(b0 + bi) * K + k0);
                            s_x[bi][swiz_tid] = x_u4[tid];
                        }
                    }
                    __syncthreads();
                    if (row < N_sh) {
                        for (int c = k_start_lane; c < tile_vec; c += k_stride) {
                            const uint4 raw = ld_cs_u4_sm120(wu_row + vec_base + c);
                            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                            const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(us_row + vec_base + c));
                            const int s0 = smem_x_swiz_u4_sm120(c, 0);
                            const int s1 = smem_x_swiz_u4_sm120(c, 1);
                            const int s2 = smem_x_swiz_u4_sm120(c, 2);
                            const int s3 = smem_x_swiz_u4_sm120(c, 3);
                            for (int bi = 0; bi < tile; ++bi) {
                                const uint4 xr0 = s_x[bi][s0];
                                const uint4 xr1 = s_x[bi][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), x0[0]);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), x0[1], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), x0[2], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), x0[3], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), x1[0], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), x1[1], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), x1[2], a0);
                                a0 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);

                                const uint4 xr2 = s_x[bi][s2];
                                const uint4 xr3 = s_x[bi][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(decode_fp4x2_to_h2_sm120(bytes[8]), x2[0]);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[9]), x2[1], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[10]), x2[2], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[11]), x2[3], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[12]), x3[0], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[13]), x3[1], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[14]), x3[2], a1);
                                a1 = __hfma2(decode_fp4x2_to_h2_sm120(bytes[15]), x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
                            }
                        }
                    }
                    __syncthreads();
                }
                if (v9_balanced) {
                    __shared__ float s_up2[8][8];
                    if (row < N_sh) {
                        for (int bi = 0; bi < tile; ++bi) {
                            const float u_part = warp_reduce_sum(acc[bi]) * sh_up_ts;
                            if (lane == 0) s_up2[warp_id][bi] = u_part;
                        }
                    }
                    __syncthreads();
                    if (row < N_sh && ((warp_id & 1) == 0) && lane < tile) {
                        const float g_sum = s_red[warp_id][lane] + s_red[warp_id + 1][lane];
                        const float u_sum = s_up2[warp_id][lane] + s_up2[warp_id + 1][lane];
                        sh_mid[(size_t)(b0 + lane) * N_sh + row] = silu_f(g_sum) * u_sum;
                    }
                    __syncthreads();
                } else if (row < N_sh) {
                    for (int bi = 0; bi < tile; ++bi) {
                        const float u_sum = warp_reduce_sum(acc[bi]) * sh_up_ts;
                        if (lane == 0) {
                            sh_mid[(size_t)(b0 + bi) * N_sh + row] = silu_f(s_red[warp_id][bi]) * u_sum;
                        }
                    }
                }
            }
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void fused_top8_and_shared_down_v7_sm120(
    const float* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    float down_ts,
    const __nv_bfloat16* __restrict__ gate_w,
    const float* __restrict__ x_in,
    const float* __restrict__ sh_mid,
    float* __restrict__ shared_out,
    int B
) {
    if (B <= 0) return;
    const int down_blocks = static_cast<int>(gridDim.x) - B;
    if (down_blocks <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) uint4 s_mid_u4[8][64];
    __shared__ float s_red[8][8];
    __shared__ float s_mmax[8][8];
    __shared__ float s_max;
    __shared__ float s_inv_sum;
    __shared__ float s_eff_scale[8];
    __shared__ float s_inv_mid_sc[8];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];
    __shared__ int32_t s_win_i;

    pdl_wait_primary();

    if (static_cast<int>(blockIdx.x) < B) {
        const int tok = blockIdx.x;
        const float v = router_logits[(size_t)tok * 256 + tid];
        const float wmax = warp_reduce_max_sm120(v);
        if (lane == 0) s_red[0][warp_id] = wmax;
        __syncthreads();

        if (tid < 32) {
            float m = (tid < 8) ? s_red[0][tid] : -__int_as_float(0x7f800000);
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
            }
            if (tid == 0) s_max = m;
        }
        __syncthreads();

        const float p = __expf(v - s_max);
        const float wsum = warp_reduce_sum(p);
        if (lane == 0) s_red[0][warp_id] = wsum;
        __syncthreads();

        if (tid < 32) {
            float s = (tid < 8) ? s_red[0][tid] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }
            if (tid == 0) s_inv_sum = 1.0f / fmaxf(s, 1e-12f);
        }
        __syncthreads();

        float prob = p * s_inv_sum;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = prob;
            int32_t bi = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
            }
            __syncthreads();

            if (tid < 32) {
                float wv = (tid < 8) ? s_wv[tid] : -2.0f;
                int32_t wi = (tid < 8) ? s_wi[tid] : 0x7fffffff;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    argmax_update_sm120(wv, wi, ov, oi);
                }
                if (tid == 0) {
                    s_sel_v[k] = wv;
                    s_sel_i[k] = wi;
                    s_win_i = wi;
                }
            }
            __syncthreads();

            if (tid == s_win_i) {
                prob = -2.0f;
            }
        }

        if (tid < 32) {
            const float my_v = (tid < 8) ? s_sel_v[tid] : 0.0f;
            float norm_sum = my_v;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
            }
            if (tid < 8) {
                const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
                topk_ids[(size_t)tok * 8 + tid] = s_sel_i[tid];
                topk_weights[(size_t)tok * 8 + tid] = my_v * inv;
            }
        }
    } else {
        const int sub = static_cast<int>(blockIdx.x) - B;
        const int row_stride = down_blocks * 8;
        const int u0 = lane << 1;
        const int u1 = u0 + 1;
        const int sw0 = (u0 & ~7) | ((u0 & 7) ^ ((u0 >> 3) & 1));
        const int sw1 = (u1 & ~7) | ((u1 & 7) ^ ((u1 >> 3) & 1));

        const uint4 raw_g = reinterpret_cast<const uint4*>(gate_w)[tid];
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw_g);
        const float2 gw0 = __bfloat1622float2(bf2[0]);
        const float2 gw1 = __bfloat1622float2(bf2[1]);
        const float2 gw2 = __bfloat1622float2(bf2[2]);
        const float2 gw3 = __bfloat1622float2(bf2[3]);

        for (int b0 = 0; b0 < B; b0 += 8) {
            const int tile = min(8, B - b0);

            for (int bi = 0; bi < tile; ++bi) {
                const int tok = b0 + bi;
                const float2 m2 = *reinterpret_cast<const float2*>(sh_mid + (size_t)tok * 512 + (tid << 1));
                const float wm = warp_reduce_max_sm120(fmaxf(fabsf(m2.x), fabsf(m2.y)));
                if (lane == 0) s_mmax[bi][warp_id] = wm;

                const float* xb = x_in + (size_t)tok * 2048 + (tid << 3);
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                float gdot = fmaf(gw0.x, x0.x, fmaf(gw0.y, x0.y, fmaf(gw1.x, x0.z, gw1.y * x0.w)));
                gdot = fmaf(gw2.x, x1.x, fmaf(gw2.y, x1.y, fmaf(gw3.x, x1.z, fmaf(gw3.y, x1.w, gdot))));
                const float wg = warp_reduce_sum(gdot);
                if (lane == 0) s_red[bi][warp_id] = wg;
            }
            __syncthreads();

            if (tid < 32) {
                for (int bi = 0; bi < tile; ++bi) {
                    float tot_g = (tid < 8) ? s_red[bi][tid] : 0.0f;
                    tot_g = warp_reduce_sum(tot_g);
                    float max_m = (tid < 8) ? s_mmax[bi][tid] : 0.0f;
                    max_m = warp_reduce_max_sm120(max_m);
                    if (tid == 0) {
                        const float mid_sc = (max_m > 16384.0f) ? (max_m * (1.0f / 16384.0f)) : 1.0f;
                        s_inv_mid_sc[bi] = (max_m > 16384.0f) ? (16384.0f / max_m) : 1.0f;
                        s_eff_scale[bi] = sigmoid_f(tot_g) * down_ts * mid_sc;
                    }
                }
            }
            __syncthreads();

            if (tid < 64) {
                const int sw_t = (tid & ~7) | ((tid & 7) ^ ((tid >> 3) & 1));
                for (int bi = 0; bi < tile; ++bi) {
                    const int tok = b0 + bi;
                    const float inv_m = s_inv_mid_sc[bi];
                    const float* mp = sh_mid + (size_t)tok * 512 + (tid << 3);
                    const float4 m0 = *reinterpret_cast<const float4*>(mp);
                    const float4 m1 = *reinterpret_cast<const float4*>(mp + 4);
                    uint4 packed;
                    __half2* hp = reinterpret_cast<__half2*>(&packed);
                    hp[0] = __floats2half2_rn(m0.x * inv_m, m0.y * inv_m);
                    hp[1] = __floats2half2_rn(m0.z * inv_m, m0.w * inv_m);
                    hp[2] = __floats2half2_rn(m1.x * inv_m, m1.y * inv_m);
                    hp[3] = __floats2half2_rn(m1.z * inv_m, m1.w * inv_m);
                    s_mid_u4[bi][sw_t] = packed;
                }
            }
            __syncthreads();

            for (int row = sub * 8 + warp_id; row < 2048; row += row_stride) {
                const uint4 raw_pair = ld_cs_u4_sm120(
                    reinterpret_cast<const uint4*>(down_u8 + (size_t)row * 256) + (lane >> 1)
                );
                const uint32_t* raw_u32 = reinterpret_cast<const uint32_t*>(&raw_pair);
                const uint32_t w_lo = ((lane & 1) == 0) ? raw_u32[0] : raw_u32[2];
                const uint32_t w_hi = ((lane & 1) == 0) ? raw_u32[1] : raw_u32[3];
                const uint2 raw_w = make_uint2(w_lo, w_hi);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw_w);

                const uint16_t sc_pair = ld_cs_u16_sm120(
                    reinterpret_cast<const uint16_t*>(down_sc + (size_t)row * 32) + (lane >> 1)
                );
                const float2 sc2 = fp8x2_to_f2(sc_pair);
                const float sc_d = ((lane & 1) == 0) ? sc2.x : sc2.y;

                const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);

                for (int bi = 0; bi < tile; ++bi) {
                    const uint4 xr0 = s_mid_u4[bi][sw0];
                    const uint4 xr1 = s_mid_u4[bi][sw1];
                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                    __half2 a = __hmul2(w0, x0[0]);
                    a = __hfma2(w1, x0[1], a);
                    a = __hfma2(w2, x0[2], a);
                    a = __hfma2(w3, x0[3], a);
                    a = __hfma2(w4, x1[0], a);
                    a = __hfma2(w5, x1[1], a);
                    a = __hfma2(w6, x1[2], a);
                    a = __hfma2(w7, x1[3], a);
                    const float2 f = __half22float2(a);
                    const float partial = (f.x + f.y) * sc_d;
                    const float sum = warp_reduce_sum(partial);
                    if (lane == 0) {
                        shared_out[(size_t)(b0 + bi) * 2048 + row] = sum * s_eff_scale[bi];
                    }
                }
            }
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}

__device__ __forceinline__ Fp4GroupH2V15 moe_direct_weights(uint32_t w_lo, uint32_t w_hi) {
#if defined(QWEN4_PRO6000_SM120A) && !defined(QWEN4_FP4_USE_REG_DECODE)
    Fp4GroupH2V15 g;
    auto unpack = [](uint32_t word, __half2* pairs) {
        uint4 values;
        asm("{ .reg .b8 a, b, c, d;\n\t"
            "mov.b32 {a, b, c, d}, %4;\n\t"
            "cvt.rn.f16x2.e2m1x2 %0, a;\n\t"
            "cvt.rn.f16x2.e2m1x2 %1, b;\n\t"
            "cvt.rn.f16x2.e2m1x2 %2, c;\n\t"
            "cvt.rn.f16x2.e2m1x2 %3, d;\n\t}"
            : "=r"(values.x), "=r"(values.y), "=r"(values.z), "=r"(values.w) : "r"(word));
        pairs[0] = *reinterpret_cast<const __half2*>(&values.x);
        pairs[1] = *reinterpret_cast<const __half2*>(&values.y);
        pairs[2] = *reinterpret_cast<const __half2*>(&values.z);
        pairs[3] = *reinterpret_cast<const __half2*>(&values.w);
    };
    unpack(w_lo, g.w);
    unpack(w_hi, g.w + 4);
    return g;
#else
    return decode_fp4_group_h2_v15_sm120(w_lo, w_hi);
#endif
}

extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ topk_ids,
    const __half* __restrict__ X_fp16,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    if (blockIdx.x * 4 >= 512) return;

    const int slot = blockIdx.y & 7;
    const int tok = (gridDim.z > 1) ? blockIdx.z : (blockIdx.y >> 3);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    topk_ids += (size_t)tok * 8;
    X_fp16 += (size_t)tok * 2048;
    mid_out_bf += (size_t)tok * 4096;

    pdl_wait_primary();
    pdl_launch_dependents();

#if defined(QWEN4_PRO6000_SM120A)
    const int e = topk_ids[slot];
    const float gts = gate_ts[e];
    const float uts = up_ts[e];
#endif
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16);
    __shared__ __align__(16) uint4 s_x[256];
    const int u0 = tid;
    const int u1 = tid + 128;
    s_x[smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3)] = x_u4[u0];
    s_x[smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3)] = x_u4[u1];
    __syncthreads();
    auto input = [&](int chunk, int part) { return s_x[smem_x_swiz_u4_sm120(chunk, part)]; };

    if (row < 512) {
#if !defined(QWEN4_PRO6000_SM120A)
        const int e = topk_ids[slot];
#endif
        const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
        const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
        const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
        const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
        const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
        const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);

        float g_acc = 0.0f;
        float u_acc = 0.0f;

        auto consume = [&](int c, const uint4& gr, const uint4& ur, uint16_t gate_pair, uint16_t up_pair) {
            const float2 gs = fp8x2_to_f2(gate_pair);
            const float2 us = fp8x2_to_f2(up_pair);
            const uint4 x0 = input(c, 0);
            const uint4 x1 = input(c, 1);
            g_acc = fmaf(dot16_pre_h2_v15_sm120(moe_direct_weights(gr.x, gr.y), x0, x1), gs.x, g_acc);
            u_acc = fmaf(dot16_pre_h2_v15_sm120(moe_direct_weights(ur.x, ur.y), x0, x1), us.x, u_acc);
            const uint4 x2 = input(c, 2);
            const uint4 x3 = input(c, 3);
            g_acc = fmaf(dot16_pre_h2_v15_sm120(moe_direct_weights(gr.z, gr.w), x2, x3), gs.y, g_acc);
            u_acc = fmaf(dot16_pre_h2_v15_sm120(moe_direct_weights(ur.z, ur.w), x2, x3), us.y, u_acc);
        };
        const bool aligned_32 =
            ((reinterpret_cast<uintptr_t>(gate_u8) & 31u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(up_u8) & 31u) == 0u);
        if (aligned_32) {
            const uint4x2_sm120 gr2 = ld_l2_normal_u8_v8_sm120(g_ptr + (lane << 1));
            const uint4x2_sm120 ur2 = ld_l2_normal_u8_v8_sm120(u_ptr + (lane << 1));
            const uint32_t gs32 = ld_l2_normal_u32_sm120(reinterpret_cast<const uint32_t*>(gs_ptr) + lane);
            const uint32_t us32 = ld_l2_normal_u32_sm120(reinterpret_cast<const uint32_t*>(us_ptr) + lane);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                consume((lane << 1) + h, h == 0 ? gr2.lo : gr2.hi, h == 0 ? ur2.lo : ur2.hi,
                        static_cast<uint16_t>(gs32 >> (16 * h)), static_cast<uint16_t>(us32 >> (16 * h)));
            }
        } else {
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int i = lane + iter * 32;
                const uint4 gr = ld_l2_normal_u4_sm120(g_ptr + i);
                const uint4 ur = ld_l2_normal_u4_sm120(u_ptr + i);
                consume(i, gr, ur, ld_l2_normal_u16_sm120(gs_ptr + i), ld_l2_normal_u16_sm120(us_ptr + i));
            }
        }

#if !defined(QWEN4_PRO6000_SM120A)
        const float gts = gate_ts[e];
        const float uts = up_ts[e];
#endif
        const float g_sum = warp_reduce_sum(g_acc) * gts;
        const float u_sum = warp_reduce_sum(u_acc) * uts;
        if (lane == 0) {
            mid_out_bf[(size_t)slot * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void moe_group_experts_sm120(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_tok_slot,
    int32_t* __restrict__ active_experts,
    int B
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_w_off[8];
    __shared__ int32_t s_w_act[8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total = B * 8;

    pdl_wait_primary();

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        atomicAdd(&s_cnt[topk_ids[i]], 1);
    }
    __syncthreads();

    const int32_t c = s_cnt[tid];
    const int32_t is_act = (c > 0) ? 1 : 0;
    int32_t off_in = c;
    int32_t act_in = is_act;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t po = __shfl_up_sync(0xffffffffu, off_in, d);
        const int32_t pa = __shfl_up_sync(0xffffffffu, act_in, d);
        if (lane >= d) {
            off_in += po;
            act_in += pa;
        }
    }
    if (lane == 31) {
        s_w_off[warp_id] = off_in;
        s_w_act[warp_id] = act_in;
    }
    __syncthreads();

    if (tid < 32) {
        int32_t wo = (tid < 8) ? s_w_off[tid] : 0;
        int32_t wa = (tid < 8) ? s_w_act[tid] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int32_t po = __shfl_up_sync(0xffffffffu, wo, d);
            const int32_t pa = __shfl_up_sync(0xffffffffu, wa, d);
            if (tid >= d) {
                wo += po;
                wa += pa;
            }
        }
        if (tid < 8) {
            s_w_off[tid] = wo;
            s_w_act[tid] = wa;
        }
        if (tid == 7) {
            expert_offsets[256] = wo;
            active_experts[256] = wa;
        }
    }
    __syncthreads();

    const int32_t base_off = (warp_id > 0) ? s_w_off[warp_id - 1] : 0;
    const int32_t base_act = (warp_id > 0) ? s_w_act[warp_id - 1] : 0;
    const int32_t my_off = base_off + (off_in - c);
    const int32_t my_act = base_act + (act_in - is_act);

    expert_counts[tid] = c;
    expert_offsets[tid] = my_off;
    s_cur[tid] = my_off;
    if (c > 0) {
        active_experts[my_act] = tid;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        const int e = topk_ids[i];
        const int pos = atomicAdd(&s_cur[e], 1);
        sorted_tok_slot[pos] = i;
    }

    pdl_launch_dependents();
}

#if defined(QWEN4_PRO6000_SM120A)
__device__ __forceinline__ int3 moe_decode_rank(int e, int tid, int32_t* warp_totals) {
    __shared__ __align__(8) uint32_t by_expert[256];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool valid = (unsigned)e < 256u;
    const unsigned match = __match_any_sync(0xffffffffu, e);
    const unsigned within = __popc(match & ((1u << lane) - 1));
    reinterpret_cast<uint2*>(by_expert)[tid] = make_uint2(0, 0);
    __syncthreads();
    if (valid && within == 0) {
        reinterpret_cast<uint8_t*>(&by_expert[e])[warp] = (uint8_t)__popc(match);
    }
    __syncthreads();
    const unsigned earlier = valid ? by_expert[e] & ((1u << (8 * warp)) - 1) : 0;
    const unsigned rank = __dp4a(earlier, 0x01010101u, within);
    const uint2 counts = reinterpret_cast<const uint2*>(by_expert)[tid];
    const unsigned first = __dp4a(counts.x, 0x01010101u, counts.x ? 65536u : 0u);
    const unsigned pair = __dp4a(counts.y, 0x01010101u, counts.y ? 65536u : 0u) + first;
    unsigned prefix = pair;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const unsigned up = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d) prefix += up;
    }
    if (lane == 31) warp_totals[warp] = prefix;
    __syncthreads();
    prefix -= pair;
    #pragma unroll
    for (int w = 0; w < 3; ++w) {
        if (w < warp) prefix += warp_totals[w];
    }
    reinterpret_cast<uint2*>(by_expert)[tid] = make_uint2(prefix, prefix + first);
    __syncthreads();
    const unsigned start = valid ? by_expert[e] : 0;
    return make_int3(rank, start & 65535u, start >> 16);
}
#endif

extern "C" __global__ __launch_bounds__(128, 1) void moe_build_expert_groups_v13_sm120(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ num_active_out,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ group_offsets,
    int32_t* __restrict__ group_entries,
    int B
) {
    const int i = threadIdx.x;
    const int total = (B > 0 && B <= 16) ? B * 8 : 0;

    pdl_wait_primary();

    const int32_t e = (i < total) ? topk_ids[i] : 0x7fffffff;
#if defined(QWEN4_PRO6000_SM120A)
    __shared__ int32_t warp_totals[4];
    const int3 pos = moe_decode_rank(e, i, warp_totals);
    const int rank = pos.x;
    const int before = pos.y;
    const int gidx = pos.z;
    const bool first = (i < total) && (rank == 0);
    const int n_act = __syncthreads_count(first);
#else
    __shared__ int32_t s_ids[128];
    __shared__ int32_t s_first[128];
    s_ids[i] = e;
    __syncthreads();

    int rank = 0;
    int before = 0;
    for (int j = 0; j < total; ++j) {
        const int32_t o = s_ids[j];
        rank += (j < i && o == e) ? 1 : 0;
        before += (o < e) ? 1 : 0;
    }
    const bool first = (i < total) && (rank == 0);
    s_first[i] = first ? 1 : 0;
    const int n_act = __syncthreads_count(first);

    int gidx = 0;
    for (int j = 0; j < total; ++j) {
        gidx += (s_first[j] != 0 && s_ids[j] < e) ? 1 : 0;
    }
#endif
    if (i < total) {
        group_entries[before + rank] = i;
        if (first) {
            active_experts[gidx] = e;
            group_offsets[gidx] = before;
        }
    } else {
        group_entries[i] = -1;
    }
    if (i >= n_act) {
        active_experts[i] = -1;
        group_offsets[i] = total;
    }
    if (i == 0) {
        group_offsets[128] = total;
        num_active_out[0] = n_act;
    }
    pdl_launch_dependents();
}

#if defined(QWEN4_PRO6000_SM120A)
__device__ __forceinline__ void moe_warp_top8(
    float (&p)[8], int lane, float& selected, int32_t& index
) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        auto leaf = [&](int j) { return make_int2(__float_as_int(p[j]), j * 32 + lane); };
        auto better = [](int2 a, int2 b) {
            return make_int2(max(a.x, b.x), a.x >= b.x ? a.y : b.y);
        };
        const int2 a = better(leaf(0), leaf(1));
        const int2 b = better(leaf(2), leaf(3));
        const int2 c = better(leaf(4), leaf(5));
        const int2 d = better(leaf(6), leaf(7));
        const int2 candidate = better(better(a, b), better(c, d));
        const int best = __reduce_max_sync(0xffffffffu, candidate.x);
        int bi = candidate.x == best ? candidate.y : 0x7fffffff;
        bi = __reduce_min_sync(0xffffffffu, bi);
        if (lane == k) {
            selected = __int_as_float(best);
            index = bi;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j * 32 + lane == bi) p[j] = -2.0f;
        }
    }
}

template <int Groups = 4>
__device__ __forceinline__ void moe_decode_warp_top8(
    const float* row, int lane, int32_t* ids, float* weights, int32_t* shared_ids, uint32_t* hist_layer = nullptr
) {
    float p[8];
    float peak = -__int_as_float(0x7f800000);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p[j] = row[j * 32 + lane];
        peak = fmaxf(peak, p[j]);
    }
    if constexpr (Groups == 8) pdl_launch_dependents();
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) p[j] = __expf(p[j] - peak);
    static_assert(Groups == 4 || Groups == 8);
    float sum[Groups];
    #pragma unroll
    for (int j = 0; j < Groups; ++j) {
        if constexpr (Groups == 4) sum[j] = p[j] + p[j + 4];
        else sum[j] = p[j];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int j = 0; j < Groups; ++j) sum[j] += __shfl_xor_sync(0xffffffffu, sum[j], off);
    }
    float total = ((sum[0] + sum[1]) + sum[2]) + sum[3];
    if constexpr (Groups == 8) {
        #pragma unroll
        for (int j = 4; j < 8; ++j) total += sum[j];
    }
    const float inv = 1.0f / fmaxf(total, 1e-12f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) p[j] *= inv;

    float selected = 0.0f;
    int32_t index = 0;
    moe_warp_top8(p, lane, selected, index);
    float norm = selected;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        norm += __shfl_xor_sync(0xffffffffu, norm, off);
    }
    if (lane < 8) {
        ids[lane] = index;
        if constexpr (Groups == 4) {
            shared_ids[lane] = index;
        } else if (hist_layer != nullptr) {
            asm volatile("red.global.add.u32 [%0], 1;" :: "l"(hist_layer + index) : "memory");
        }
        weights[lane] = selected * (1.0f / fmaxf(norm, 1e-12f));
    }
}
#endif

__device__ __forceinline__ const float* moe_shared_gate_partials(uint4 gw, const float* row, int tid) {
    __shared__ float partial[8];
    const float4* xr = reinterpret_cast<const float4*>(row) + (tid << 1);
    const float4 x0 = xr[0];
    const float4 x1 = xr[1];
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gw);
    const float2 g01 = __bfloat1622float2(g2[0]);
    const float2 g23 = __bfloat1622float2(g2[1]);
    const float2 g45 = __bfloat1622float2(g2[2]);
    const float2 g67 = __bfloat1622float2(g2[3]);
    float d = g01.x * x0.x;
    d = fmaf(g01.y, x0.y, d);
    d = fmaf(g23.x, x0.z, d);
    d = fmaf(g23.y, x0.w, d);
    d = fmaf(g45.x, x1.x, d);
    d = fmaf(g45.y, x1.y, d);
    d = fmaf(g67.x, x1.z, d);
    d = fmaf(g67.y, x1.w, d);
    const float sum = warp_reduce_sum(d);
    if ((tid & 31) == 0) partial[tid >> 5] = sum;
    return partial;
}

__device__ __forceinline__ float moe_shared_gate_sum(const float* partial) {
    float dot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) dot += partial[w];
    return sigmoid_f(dot);
}

#if defined(QWEN4_PRO6000_SM120A)
extern "C" __global__ __launch_bounds__(288, 4) void moe_router_top8_projected_pro6000_sm120a(
    const float* logits,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_weights,
    uint32_t* __restrict__ hist_layer,
    int B,
    const __nv_bfloat16* __restrict__ shared_gate_w,
    const float* x_in,
    float* __restrict__ projected
) {
    pdl_wait_primary();
    const int b = blockIdx.x;
    if (b >= B) return;
    const int lane = threadIdx.x & 31;
    if (threadIdx.x < 32) {
        moe_decode_warp_top8<8>(logits + (size_t)b * 256, lane, top_idx + (size_t)b * 8,
                                top_weights + (size_t)b * 8, nullptr, hist_layer);
    } else {
        pdl_launch_dependents();
        const int tid = threadIdx.x - 32;
        const uint4 gw = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(shared_gate_w) + tid);
        const float* partial = moe_shared_gate_partials(gw, x_in + (size_t)b * 2048, tid);
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (threadIdx.x == 32) projected[b] = moe_shared_gate_sum(partial);
    }
}
#endif

extern "C" __global__ __launch_bounds__(256, 4) void moe_router_top8_256_fast_hist_v13_sm120(
    const float* __restrict__ logits,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_weights,
    uint32_t* __restrict__ hist_layer,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;

    const int e = threadIdx.x;
    const int warp_id = e >> 5;
    const int lane = e & 31;

    pdl_wait_primary();

#if defined(QWEN4_PRO6000_SM120A)
    if (warp_id != 0) return;
    moe_decode_warp_top8<8>(logits + (size_t)b * 256, lane, top_idx + (size_t)b * 8,
                            top_weights + (size_t)b * 8, nullptr, hist_layer);
#else
    __shared__ float s_red[8];
    __shared__ float s_cand_v[64];
    __shared__ int32_t s_cand_i[64];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];

    const float v = logits[(size_t)b * 256 + e];
    pdl_launch_dependents();
    const float wmax = warp_reduce_max_sm120(v);
    if (lane == 0) s_red[warp_id] = wmax;
    __syncthreads();

    float bmax = s_red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) bmax = fmaxf(bmax, s_red[w]);

    const float p = __expf(v - bmax);
    const float wsum = warp_reduce_sum(p);
    if (lane == 0) s_red[warp_id] = wsum;
    __syncthreads();

    float bsum = s_red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) bsum += s_red[w];
    float prob = p * (1.0f / fmaxf(bsum, 1e-12f));

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = prob;
        int32_t bi = e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            argmax_update_sm120(bv, bi, ov, oi);
        }
        const int32_t win_i = __shfl_sync(0xffffffffu, bi, 0);
        if (lane == 0) {
            s_cand_v[warp_id * 8 + k] = bv;
            s_cand_i[warp_id * 8 + k] = bi;
        }
        if (e == win_i) prob = -2.0f;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v0 = s_cand_v[lane];
        int32_t i0 = s_cand_i[lane];
        float v1 = s_cand_v[lane + 32];
        int32_t i1 = s_cand_i[lane + 32];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = v0;
            int32_t bi = i0;
            argmax_update_sm120(bv, bi, v1, i1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            const int32_t win_i = __shfl_sync(0xffffffffu, bi, 0);
            if (lane == 0) {
                s_sel_v[k] = bv;
                s_sel_i[k] = bi;
            }
            if (i0 == win_i) v0 = -2.0f;
            if (i1 == win_i) v1 = -2.0f;
        }
        const float my_v = (lane < 8) ? s_sel_v[lane] : 0.0f;
        const int my_i = (lane < 8) ? s_sel_i[lane] : 0;
        float norm_sum = my_v;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
        }
        if (lane < 8) {
            const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
            top_idx[(size_t)b * 8 + lane] = my_i;
            top_weights[(size_t)b * 8 + lane] = my_v * inv;
            if (hist_layer != nullptr) {
                asm volatile("red.global.add.u32 [%0], 1;" :: "l"(hist_layer + my_i) : "memory");
            }
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(64, 8) void moe_reduce_8slots_shared_sm120(
    const __nv_bfloat16* __restrict__ slot_out_bf,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    float* __restrict__ out,
    int B
) {
    v9p_pdl_wait_primary();

    const int col = blockIdx.x * 64 + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || col >= 2048) return;

    float sum = (shared_out != nullptr && shared_gate != nullptr)
        ? (v9p_sigmoid_f(shared_gate[b]) * shared_out[(size_t)b * 2048 + col])
        : 0.0f;

    const size_t base = (size_t)b * 8 * 2048 + col;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        sum += __bfloat162float(slot_out_bf[base + (size_t)slot * 2048]);
    }
    out[(size_t)b * 2048 + col] = sum;

    v9p_pdl_launch_dependents();
}

template <bool Projected>
__device__ __forceinline__ void moe_direct_down(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* mid_in_bf,
    const uint8_t* __restrict__ shared_down_u8,
    const uint8_t* __restrict__ shared_down_sc,
    float shared_down_ts,
    const float* shared_mid,
    const __nv_bfloat16* __restrict__ shared_gate_w,
    const float* x_in,
    const float* projected,
    float* __restrict__ out
) {
    pdl_wait_primary();

    const int tok = blockIdx.y;
    const float gate_scalar = Projected ? projected[tok] : 0.0f;
    topk_ids += (size_t)tok * 8;
    topk_weights += (size_t)tok * 8;
    mid_in_bf += (size_t)tok * 4096;
    shared_mid += (size_t)tok * 512;
    out += (size_t)tok * 2048;

    __shared__ __align__(16) uint4 s_mid[512];
#if defined(QWEN4_PRO6000_SM120A)
    constexpr int shared_stride = 36;
#else
    __shared__ __nv_bfloat162 s_fp4_bf16_lut[256];
    constexpr int shared_stride = 32;
#endif
    __shared__ __align__(16) float s_sh_mid[16 * shared_stride];
    __shared__ float s_part[8][8];
    __shared__ float s_sh[8];

    const int tid = threadIdx.x;
    const int slot = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int hl = lane & 15;
    const int row0 = blockIdx.x * 8;
    const bool has_gate = !Projected && shared_gate_w != nullptr && x_in != nullptr;

#if !defined(QWEN4_PRO6000_SM120A)
    s_fp4_bf16_lut[tid] = decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(tid));
#endif

    const bool sh_warp = slot < 4;
    const int sh_row = row0 + ((slot & 3) << 1) + hw;
    uint4 sh_w = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sh_c = 0;
    if (sh_warp) {
        sh_w = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(shared_down_u8 + (size_t)sh_row * 256) + hl);
        sh_c = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(shared_down_sc + (size_t)sh_row * 32) + hl);
    }
    uint4 gw = make_uint4(0u, 0u, 0u, 0u);
    if (has_gate) {
        gw = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(shared_gate_w) + tid);
    }

    const int e = topk_ids[slot];
    const float rw = topk_weights[slot] * down_ts[e];
    const uint8_t* w_base = down_u8 + ((size_t)e * 2048 + row0 + hw) * 256;
    const uint8_t* s_base = down_sc + ((size_t)e * 2048 + row0 + hw) * 32;
    const uint4 r0 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base) + hl);
    const uint4 r1 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 2 * 256) + hl);
    const uint4 r2 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 4 * 256) + hl);
    const uint4 r3 = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(w_base + 6 * 256) + hl);
    const uint16_t c0 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base) + hl);
    const uint16_t c1 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 2 * 32) + hl);
    const uint16_t c2 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 4 * 32) + hl);
    const uint16_t c3 = ld_l2_normal_u16_sm120(reinterpret_cast<const uint16_t*>(s_base + 6 * 32) + hl);

    {
        const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid_in_bf);
        const int shared_chunk = (tid >> 3) * (shared_stride >> 2) + (tid & 7);
        s_mid[mid_swz_v13_sm120(tid)] = mid_u4[tid];
        s_mid[mid_swz_v13_sm120(tid + 256)] = mid_u4[tid + 256];
        if (tid < 128) {
            reinterpret_cast<float4*>(s_sh_mid)[shared_chunk] = reinterpret_cast<const float4*>(shared_mid)[tid];
        }
    }
    const float* s_gate_red = has_gate
        ? moe_shared_gate_partials(gw, x_in + (size_t)tok * 2048, tid) : nullptr;
    __syncthreads();
    pdl_launch_dependents();

    const int mc = (slot << 6) + (hl << 2);
    const uint4 m0r = s_mid[mid_swz_v13_sm120(mc)];
    const uint4 m1r = s_mid[mid_swz_v13_sm120(mc + 1)];
    const uint4 m2r = s_mid[mid_swz_v13_sm120(mc + 2)];
    const uint4 m3r = s_mid[mid_swz_v13_sm120(mc + 3)];
    auto dot16 = [&](uint32_t lo, uint32_t hi, const uint4& first, const uint4& second) {
        const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&first);
        const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&second);
#if defined(QWEN4_PRO6000_SM120A)
        const Fp4GroupH2V15 weights = moe_direct_weights(lo, hi);
        auto pair = [&](int i) {
            const float2 values = __half22float2(weights.w[i]);
            return __floats2bfloat162_rn(values.x, values.y);
        };
#else
        auto pair = [&](int i) {
            return s_fp4_bf16_lut[uint8_t((i < 4 ? lo : hi) >> (8 * (i & 3)))];
        };
#endif
        __nv_bfloat162 acc = __hmul2(pair(0), m0[0]);
        acc = __hfma2(pair(1), m0[1], acc);
        acc = __hfma2(pair(2), m0[2], acc);
        acc = __hfma2(pair(3), m0[3], acc);
        acc = __hfma2(pair(4), m1[0], acc);
        acc = __hfma2(pair(5), m1[1], acc);
        acc = __hfma2(pair(6), m1[2], acc);
        acc = __hfma2(pair(7), m1[3], acc);
        return __bfloat1622float2(acc);
    };

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const uint4 raw = (it == 0) ? r0 : ((it == 1) ? r1 : ((it == 2) ? r2 : r3));
        const uint16_t scp = (it == 0) ? c0 : ((it == 1) ? c1 : ((it == 2) ? c2 : c3));
        const float2 sc = fp8x2_to_f2(scp);
        const float2 f0 = dot16(raw.x, raw.y, m0r, m1r);
        const float2 f1 = dot16(raw.z, raw.w, m2r, m3r);

        float v = (f0.x + f0.y) * sc.x;
        v = fmaf(f1.x + f1.y, sc.y, v);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (hl == 0) {
            s_part[slot][(it << 1) + hw] = v * rw;
        }
    }

    if (sh_warp) {
        const Fp4GroupH2V15 low = moe_direct_weights(sh_w.x, sh_w.y);
        const Fp4GroupH2V15 high = moe_direct_weights(sh_w.z, sh_w.w);
        const float* m = s_sh_mid + hl * shared_stride;
        float d0 = 0.0f;
        float d1 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 wa = __half22float2(low.w[p]);
            const float2 wb = __half22float2(high.w[p]);
            d0 = fmaf(wa.y, m[(p << 1) + 1], fmaf(wa.x, m[p << 1], d0));
            d1 = fmaf(wb.y, m[16 + (p << 1) + 1], fmaf(wb.x, m[16 + (p << 1)], d1));
        }
        const float2 sc = fp8x2_to_f2(sh_c);
        float v = fmaf(d1, sc.y, d0 * sc.x);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (hl == 0) {
            s_sh[sh_row - row0] = v * shared_down_ts;
        }
    }
    __syncthreads();

    if (tid < 8) {
        const float s_sg = Projected ? gate_scalar : (has_gate ? moe_shared_gate_sum(s_gate_red) : 1.0f);
        float total = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            total += s_part[s][tid];
        }
        out[row0 + tid] = fmaf(s_sg, s_sh[tid], total);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_shared_gated_reduce_v14_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* mid_in_bf,
    const uint8_t* __restrict__ shared_down_u8,
    const uint8_t* __restrict__ shared_down_sc,
    float shared_down_ts,
    const float* shared_mid,
    const __nv_bfloat16* __restrict__ shared_gate_w,
    const float* x_in,
    float* __restrict__ out
) {
    moe_direct_down<false>(down_u8, down_sc, down_ts, topk_ids, topk_weights, mid_in_bf,
                           shared_down_u8, shared_down_sc, shared_down_ts, shared_mid,
                           shared_gate_w, x_in, nullptr, out);
}

#if defined(QWEN4_PRO6000_SM120A)
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_projected_pro6000_sm120a(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* mid_in_bf,
    const uint8_t* __restrict__ shared_down_u8,
    const uint8_t* __restrict__ shared_down_sc,
    float shared_down_ts,
    const float* shared_mid,
    const float* projected,
    float* __restrict__ out
) {
    moe_direct_down<true>(down_u8, down_sc, down_ts, topk_ids, topk_weights, mid_in_bf,
                          shared_down_u8, shared_down_sc, shared_down_ts, shared_mid,
                          nullptr, nullptr, projected, out);
}
#endif

extern "C" __global__ __launch_bounds__(256, 4) void moe_reduce_8slots_shared_bf16_v16_sm120(
    const __nv_bfloat16* __restrict__ slot_out_bf,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    float* __restrict__ out,
    int B
) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || col >= 2048) return;

    pdl_wait_primary();

    const __nv_bfloat16* src = slot_out_bf + (size_t)b * 8 * 2048 + col;
    float sum = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        sum += __bfloat162float(src[(size_t)slot * 2048]);
    }
    const float sg = (shared_gate != nullptr) ? sigmoid_f(shared_gate[b]) : 1.0f;
    out[(size_t)b * 2048 + col] = fmaf(sg, shared_out[(size_t)b * 2048 + col], sum);
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_router_and_shared_gate_up_tc_b8_v18_sm120(
    const __nv_bfloat16* __restrict__ W_router_bf16,
    const uint8_t* __restrict__ W_sh_gate_u8,
    const uint8_t* __restrict__ W_sh_gate_sc,
    float sh_gate_ts,
    const uint8_t* __restrict__ W_sh_up_u8,
    const uint8_t* __restrict__ W_sh_up_sc,
    float sh_up_ts,
    const __nv_bfloat16* __restrict__ sh_gate_w,
    const float* __restrict__ x_f32,
    const __half* __restrict__ x_fp16,
    float* __restrict__ router_logits,
    float* __restrict__ sh_mid,
    float* __restrict__ sh_gate_scalar,
    int N_sh,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int sh_blocks = (N_sh + 15) >> 4;
    if (blk > 16 + sh_blocks || B < 1 || B > 8) return;

    __shared__ __align__(16) float s_red[2][4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (blk == 16 + sh_blocks) {
        __shared__ float s_g[8][4];
        pdl_wait_primary();
        for (int b = 0; b < B; ++b) {
            float gdot = 0.0f;
            for (int i = tid; i < (K >> 4); i += 128) {
                const uint4 graw0 = reinterpret_cast<const uint4*>(sh_gate_w)[i * 2];
                const uint4 graw1 = reinterpret_cast<const uint4*>(sh_gate_w)[i * 2 + 1];
                const float4* xp = reinterpret_cast<const float4*>(x_f32 + (size_t)b * K + (i << 4));
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 gr = (h == 0) ? graw0 : graw1;
                    const float4 xa = xp[2 * h];
                    const float4 xc = xp[2 * h + 1];
                    const float2 g0 = bf16x2_bits_to_f2_v15_sm120(gr.x);
                    const float2 g1 = bf16x2_bits_to_f2_v15_sm120(gr.y);
                    const float2 g2 = bf16x2_bits_to_f2_v15_sm120(gr.z);
                    const float2 g3 = bf16x2_bits_to_f2_v15_sm120(gr.w);
                    gdot = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, gdot))));
                    gdot = fmaf(g2.x, xc.x, fmaf(g2.y, xc.y, fmaf(g3.x, xc.z, fmaf(g3.y, xc.w, gdot))));
                }
            }
            const float wg = warp_reduce_sum(gdot);
            if (lane == 0) s_g[b][warp_id] = wg;
        }
        __syncthreads();
        pdl_launch_dependents();
        if (tid < B) {
            sh_gate_scalar[tid] = sigmoid_f(((s_g[tid][0] + s_g[tid][1]) + s_g[tid][2]) + s_g[tid][3]);
        }
        return;
    }

    if (blk >= 16) {
        const int row_base = (blk - 16) * 16;
        Nvfp4TcStreamV17Sm120 sg = nvfp4_tc_begin_v17_sm120(W_sh_gate_u8, W_sh_gate_sc, N_sh, K, row_base, warp_id, lane);
        Nvfp4TcStreamV17Sm120 su = nvfp4_tc_begin_v17_sm120(W_sh_up_u8, W_sh_up_sc, N_sh, K, row_base, warp_id, lane);
        pdl_wait_primary();
        float acc[4];
        nvfp4_tc_accum_v17_sm120(sg, x_fp16, K, K, B, warp_id, lane, acc);
        tc_tile_stash_v17_sm120(s_red[0], acc, tid);
        nvfp4_tc_accum_v17_sm120(su, x_fp16, K, K, B, warp_id, lane, acc);
        tc_tile_stash_v17_sm120(s_red[1], acc, tid);
        __syncthreads();
        pdl_launch_dependents();
        const int l = tid >> 2;
        const int j = tid & 3;
        const int col = ((l & 3) << 1) | (j & 1);
        const int row = row_base + (l >> 2) + ((j >> 1) << 3);
        if (col < B && row < N_sh) {
            const float g = tc_tile_sum_v17_sm120(s_red[0], l, j) * sh_gate_ts;
            const float u = tc_tile_sum_v17_sm120(s_red[1], l, j) * sh_up_ts;
            sh_mid[(size_t)col * N_sh + row] = silu_f(g) * u;
        }
        return;
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = blk * 16;
    const __nv_bfloat16* w_lo = W_router_bf16 + (size_t)(row_base + g) * K + (t << 4);
    const __nv_bfloat16* w_hi = W_router_bf16 + (size_t)(row_base + g + 8) * K + (t << 4);
    const bool tok = g < B;
    const float* xg = x_f32 + (size_t)(tok ? g : 0) * K + (t << 4);
    const int n_chunks = K >> 6;

    uint4 wl0 = make_uint4(0u, 0u, 0u, 0u), wl1 = wl0, wh0 = wl0, wh1 = wl0;
    if (warp_id < n_chunks) {
        wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6)));
        wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6)) + 1);
        wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6)));
        wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6)) + 1);
    }
    pdl_wait_primary();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        if (c + 4 < n_chunks) {
            wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6)));
            wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6)) + 1);
            wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6)));
            wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6)) + 1);
        }
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const float4 xv = tok ? reinterpret_cast<const float4*>(xg + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
            bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, b0_hi, b0_lo);
            bf16_hi_lo_bits_v18_sm120(xv.z, xv.w, b1_hi, b1_lo);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc);
        }
    }
    pdl_launch_dependents();
    tc_tile_store_f32_v17_sm120(s_red[0], acc, router_logits, 1.0f, 256, B, row_base, tid);
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_top8_groups_and_shared_down_v20_sm120(
    const float* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ num_active_out,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ group_offsets,
    int32_t* __restrict__ group_entries,
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    float down_ts,
    const float* __restrict__ sh_gate_scalar,
    const float* __restrict__ sh_mid,
    float* __restrict__ block_out,
    uint32_t* __restrict__ router_done,
    int B
) {
    if (B < 1 || B > 8) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __half s_mid[8][528];
    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ float s_wmax[8][4];
    __shared__ float s_eff[8];
    __shared__ float s_inv[8];
    __shared__ int32_t s_ids[128];
#if !defined(QWEN4_PRO6000_SM120A)
    __shared__ float s_wred[4];
    __shared__ float s_wv[4];
    __shared__ int32_t s_wi[4];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];
    __shared__ int32_t s_first[128];
    __shared__ int32_t s_win_i;
    __shared__ float s_max;
    __shared__ float s_inv_sum;
    __shared__ uint32_t s_arrived;
#endif

    if (static_cast<int>(blockIdx.x) < B) {
#if defined(QWEN4_PRO6000_SM120A)
        pdl_wait_primary();
        if (blockIdx.x != 0) {
            pdl_launch_dependents();
            return;
        }
        #pragma unroll 1
        for (int tok = warp_id; tok < B; tok += 4) {
            moe_decode_warp_top8(router_logits + tok * 256, lane, topk_ids + tok * 8,
                                 topk_weights + tok * 8, s_ids + tok * 8);
        }
        if (tid >= B * 8) s_ids[tid] = 0x7fffffff;
        __syncthreads();
#else
        const int tok = blockIdx.x;
        pdl_wait_primary();
        const float v0 = router_logits[(size_t)tok * 256 + tid];
        const float v1 = router_logits[(size_t)tok * 256 + tid + 128];
        const float wmax = warp_reduce_max_sm120(fmaxf(v0, v1));
        if (lane == 0) s_wred[warp_id] = wmax;
        __syncthreads();
        if (tid == 0) s_max = fmaxf(fmaxf(s_wred[0], s_wred[1]), fmaxf(s_wred[2], s_wred[3]));
        __syncthreads();

        const float p0 = __expf(v0 - s_max);
        const float p1 = __expf(v1 - s_max);
        const float wsum = warp_reduce_sum(p0 + p1);
        if (lane == 0) s_wred[warp_id] = wsum;
        __syncthreads();
        if (tid == 0) {
            s_inv_sum = 1.0f / fmaxf(((s_wred[0] + s_wred[1]) + s_wred[2]) + s_wred[3], 1e-12f);
        }
        __syncthreads();

        float prob0 = p0 * s_inv_sum;
        float prob1 = p1 * s_inv_sum;
        #pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            float bv = prob0;
            int32_t bi = tid;
            argmax_update_sm120(bv, bi, prob1, tid + 128);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                float wv = s_wv[0];
                int32_t wi = s_wi[0];
                #pragma unroll
                for (int w = 1; w < 4; ++w) argmax_update_sm120(wv, wi, s_wv[w], s_wi[w]);
                s_sel_v[k] = wv;
                s_sel_i[k] = wi;
                s_win_i = wi;
            }
            __syncthreads();
            if (s_win_i == tid) prob0 = -2.0f;
            if (s_win_i == tid + 128) prob1 = -2.0f;
        }

        if (tid < 32) {
            const float my_v = (tid < 8) ? s_sel_v[tid] : 0.0f;
            float norm_sum = my_v;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
            }
            if (tid < 8) {
                const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
                topk_ids[(size_t)tok * 8 + tid] = s_sel_i[tid];
                topk_weights[(size_t)tok * 8 + tid] = my_v * inv;
            }
        }
        __syncthreads();
        __threadfence();
        if (tid == 0) { s_arrived = atomicAdd(router_done, 1u); }
        __syncthreads();

        if (s_arrived == static_cast<uint32_t>(B - 1))
#endif
        {
#if !defined(QWEN4_PRO6000_SM120A)
            if (tid == 0) { *router_done = 0u; }
            __threadfence();
            s_ids[tid] = (tid < B * 8) ? __ldcg(&topk_ids[tid]) : 0x7fffffff;
            __syncthreads();
#endif
            const int i = tid;
            const int total = B * 8;
            const int32_t e = s_ids[i];

#if defined(QWEN4_PRO6000_SM120A)
            const int3 pos = moe_decode_rank(e, i, s_ids);
            const int rank = pos.x;
            const int before = pos.y;
            const int gidx = pos.z;
            const bool first = (i < total) && (rank == 0);
            const int n_act = __syncthreads_count(first);
#else
            int rank = 0;
            int before = 0;
            for (int j = 0; j < total; ++j) {
                const int32_t o = s_ids[j];
                rank += (j < i && o == e) ? 1 : 0;
                before += (o < e) ? 1 : 0;
            }
            const bool first = (i < total) && (rank == 0);
            s_first[i] = first ? 1 : 0;
            const int n_act = __syncthreads_count(first);

            int gidx = 0;
            for (int j = 0; j < total; ++j) {
                gidx += (s_first[j] != 0 && s_ids[j] < e) ? 1 : 0;
            }

#endif
            if (i < total) {
                group_entries[before + rank] = i;
                if (first) {
                    active_experts[gidx] = e;
                    group_offsets[gidx] = before;
                }
            } else {
                group_entries[i] = -1;
            }
            if (i >= n_act) {
                active_experts[i] = -1;
                group_offsets[i] = total;
            }
            if (i == 0) {
                group_offsets[128] = total;
                num_active_out[0] = n_act;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const int row_base = (static_cast<int>(blockIdx.x) - B) * 16;
    if (row_base >= 2048) return;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(down_u8, down_sc, 2048, 512, row_base, warp_id, lane);

    pdl_wait_primary();

    for (int b = 0; b < B; ++b) {
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const float wm = warp_reduce_max_sm120(fmaxf(fmaxf(fabsf(m.x), fabsf(m.y)), fmaxf(fabsf(m.z), fabsf(m.w))));
        if (lane == 0) s_wmax[b][warp_id] = wm;
    }
    __syncthreads();

    if (tid < B) {
        const float max_m = fmaxf(fmaxf(s_wmax[tid][0], s_wmax[tid][1]), fmaxf(s_wmax[tid][2], s_wmax[tid][3]));
        const float mid_sc = (max_m > 16384.0f) ? (max_m * (1.0f / 16384.0f)) : 1.0f;
        s_inv[tid] = (max_m > 16384.0f) ? (16384.0f / max_m) : 1.0f;
        s_eff[tid] = sh_gate_scalar[tid] * down_ts * mid_sc;
    }
    __syncthreads();

    for (int b = 0; b < B; ++b) {
        const float inv = s_inv[b];
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const __half2_raw h01 = __floats2half2_rn(m.x * inv, m.y * inv);
        const __half2_raw h23 = __floats2half2_rn(m.z * inv, m.w * inv);
        *reinterpret_cast<uint2*>(&s_mid[b][tid << 2]) = make_uint2(
            static_cast<uint32_t>(h01.x) | (static_cast<uint32_t>(h01.y) << 16),
            static_cast<uint32_t>(h23.x) | (static_cast<uint32_t>(h23.y) << 16)
        );
    }
    __syncthreads();

    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, &s_mid[0][0], 528, 512, B, warp_id, lane, acc);
    pdl_launch_dependents();

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    if (col < B) {
        const int row = row_base + (l >> 2) + ((j >> 1) << 3);
        block_out[(size_t)col * 2048 + row] = tc_tile_sum_v17_sm120(s_red, l, j) * s_eff[col];
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void moe_plan_tiles_v26_sm120(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ tile_offsets
) {
    __shared__ int32_t s_wsum[8];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t tiles = (expert_counts[tid] + V26_MOE_BM - 1) / V26_MOE_BM;
    int32_t incl = tiles;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += up;
    }
    if (lane == 31) s_wsum[warp] = incl;
    __syncthreads();
    int32_t base = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) base += (w < warp) ? s_wsum[w] : 0;
    tile_offsets[tid] = base + incl - tiles;
    if (tid == 255) tile_offsets[256] = base + incl;

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 4) void moe_nvfp4_w4a4_gate_up_swiglu_tc_v26_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const uint8_t* __restrict__ act_packed,
    const uint8_t* __restrict__ act_scales,
    const float* __restrict__ act_gs,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    __shared__ __align__(16) uint8_t s_a[2][V26_MOE_BM][V26_MOE_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_wg[2][64][V26_MOE_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_wu[2][64][V26_MOE_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[2][V26_MOE_BM][8];
    __shared__ __align__(16) uint8_t s_sg[2][64][8];
    __shared__ __align__(16) uint8_t s_su[2][64][8];
    __shared__ int32_t s_ts[V26_MOE_BM];
    __shared__ int32_t s_tok[V26_MOE_BM];
    __shared__ float s_gs[V26_MOE_BM];

    pdl_wait_primary();

    const int t_glob = blockIdx.y;
    if (t_glob >= tile_offsets[256]) return;
    const int e = moe_tile_expert_v26(tile_offsets, t_glob);
    const int m0 = (t_glob - tile_offsets[e]) * V26_MOE_BM;
    const int tile_m = min(V26_MOE_BM, expert_counts[e] - m0);
    const int start = expert_offsets[e] + m0;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int n_blk = blockIdx.x * 64;

    if (tid < V26_MOE_BM) {
        const bool valid = tid < tile_m;
        const int id = valid ? sorted_tok_slot[start + tid] : 0;
        s_ts[tid] = valid ? id : -1;
        s_tok[tid] = id >> 3;
        s_gs[tid] = valid ? act_gs[id >> 3] : 0.0f;
    }
    __syncthreads();

    const size_t w_base = ((size_t)e * 512 + n_blk) * 1024;
    const size_t ws_base = ((size_t)e * 512 + n_blk) * 128;
    const uint64_t policy = v9p_make_evict_first_policy();
    const int a_r = tid >> 2;
    const int a_c = (tid & 3) << 4;

    auto issue_stage = [&](int stage, int kt) {
        v9p_cp_async_ca_16(
            &s_a[stage][a_r][v26_swz64(a_r, a_c)], act_packed + (size_t)s_tok[a_r] * 1024 + kt * 64 + a_c,
            (a_r < tile_m) ? 16u : 0u
        );
        if (tid < V26_MOE_BM) {
            cp_async_8_zfill_v26(
                &s_sa[stage][tid][0], act_scales + (size_t)s_tok[tid] * 128 + kt * 8, (tid < tile_m) ? 8u : 0u
            );
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 128;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            const int cs = v26_swz64(r, c);
            const size_t off = w_base + (size_t)r * 1024 + kt * 64 + c;
            v9p_cp_async_ca_16_evict_first(&s_wg[stage][r][cs], gate_u8 + off, policy);
            v9p_cp_async_ca_16_evict_first(&s_wu[stage][r][cs], up_u8 + off, policy);
        }
        if (tid < 64) {
            cp_async_8_zfill_v26(&s_sg[stage][tid][0], gate_sc + ws_base + (size_t)tid * 128 + kt * 8, 8u);
        } else {
            cp_async_8_zfill_v26(&s_su[stage][tid - 64][0], up_sc + ws_base + (size_t)(tid - 64) * 128 + kt * 8, 8u);
        }
    };

    float acc_g[2][2][4];
    float acc_u[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc_g[mt][nt][i] = 0.0f;
                acc_u[mt][nt][i] = 0.0f;
            }
        }
    }

    constexpr int NUM_K_TILES = 2048 / 128;
    issue_stage(0, 0);
    v9p_cp_async_commit();

    #pragma unroll 1
    for (int kt = 0; kt < NUM_K_TILES; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < NUM_K_TILES) {
            issue_stage(cur ^ 1, kt + 1);
            v9p_cp_async_commit();
            v9p_cp_async_wait<1>();
        } else {
            v9p_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int bo = (kk << 5) + (tq << 2);
            uint32_t af[2][4];
            uint32_t sfa[2];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r = mt * 16 + g;
                af[mt][0] = lds_b32_v26(&s_a[cur][r][v26_swz64(r, bo)]);
                af[mt][1] = lds_b32_v26(&s_a[cur][r + 8][v26_swz64(r + 8, bo)]);
                af[mt][2] = lds_b32_v26(&s_a[cur][r][v26_swz64(r, bo + 16)]);
                af[mt][3] = lds_b32_v26(&s_a[cur][r + 8][v26_swz64(r + 8, bo + 16)]);
                sfa[mt] = lds_b32_v26(&s_sa[cur][r + ((tq & 1) << 3)][kk << 2]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n = warp * 16 + nt * 8 + g;
                const int c0 = v26_swz64(n, bo);
                const int c1 = v26_swz64(n, bo + 16);
                const uint32_t g0 = lds_b32_v26(&s_wg[cur][n][c0]);
                const uint32_t g1 = lds_b32_v26(&s_wg[cur][n][c1]);
                const uint32_t sg = lds_b32_v26(&s_sg[cur][n][kk << 2]);
                const uint32_t u0 = lds_b32_v26(&s_wu[cur][n][c0]);
                const uint32_t u1 = lds_b32_v26(&s_wu[cur][n][c1]);
                const uint32_t su = lds_b32_v26(&s_su[cur][n][kk << 2]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_nvfp4_m16n8k64_v26(af[mt][0], af[mt][1], af[mt][2], af[mt][3], g0, g1, sfa[mt], sg, acc_g[mt][nt]);
                    mma_nvfp4_m16n8k64_v26(af[mt][0], af[mt][1], af[mt][2], af[mt][3], u0, u1, sfa[mt], su, acc_u[mt][nt]);
                }
            }
        }
        __syncthreads();
    }

    const float gts = gate_ts[e];
    const float uts = up_ts[e];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = mt * 16 + g;
        const int r_hi = r_lo + 8;
        const int ts_lo = s_ts[r_lo];
        const int ts_hi = s_ts[r_hi];
        const float gg_lo = s_gs[r_lo] * gts;
        const float gu_lo = s_gs[r_lo] * uts;
        const float gg_hi = s_gs[r_hi] * gts;
        const float gu_hi = s_gs[r_hi] * uts;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = n_blk + warp * 16 + nt * 8 + tq * 2;
            if (ts_lo >= 0) {
                const float y0 = silu_f(acc_g[mt][nt][0] * gg_lo) * (acc_u[mt][nt][0] * gu_lo);
                const float y1 = silu_f(acc_g[mt][nt][1] * gg_lo) * (acc_u[mt][nt][1] * gu_lo);
                *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts_lo * 512 + col) =
                    __floats2bfloat162_rn(y0, y1);
            }
            if (ts_hi >= 0) {
                const float y2 = silu_f(acc_g[mt][nt][2] * gg_hi) * (acc_u[mt][nt][2] * gu_hi);
                const float y3 = silu_f(acc_g[mt][nt][3] * gg_hi) * (acc_u[mt][nt][3] * gu_hi);
                *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts_hi * 512 + col) =
                    __floats2bfloat162_rn(y2, y3);
            }
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 6) void moe_nvfp4_w4a4_down_tc_v26_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ mid_packed,
    const uint8_t* __restrict__ mid_scales,
    const float* __restrict__ mid_gs,
    __nv_bfloat16* __restrict__ slot_out_bf
) {
    __shared__ __align__(16) uint8_t s_a[2][V26_MOE_BM][V26_MOE_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_w[2][64][V26_MOE_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[2][V26_MOE_BM][8];
    __shared__ __align__(16) uint8_t s_sw_all[64][48];
    __shared__ int32_t s_ts[V26_MOE_BM];
    __shared__ float s_rw[V26_MOE_BM];

    pdl_wait_primary();

    const int t_glob = blockIdx.y;
    if (t_glob >= tile_offsets[256]) return;
    const int e = moe_tile_expert_v26(tile_offsets, t_glob);
    const int m0 = (t_glob - tile_offsets[e]) * V26_MOE_BM;
    const int tile_m = min(V26_MOE_BM, expert_counts[e] - m0);
    const int start = expert_offsets[e] + m0;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int n_blk = blockIdx.x * 64;
    const float dts = down_ts[e];

    if (tid < V26_MOE_BM) {
        const bool valid = tid < tile_m;
        const int id = valid ? sorted_tok_slot[start + tid] : 0;
        s_ts[tid] = valid ? id : -1;
        s_rw[tid] = valid ? (topk_weights[id] * mid_gs[id] * dts) : 0.0f;
    }
    __syncthreads();

    const size_t w_base = ((size_t)e * 2048 + n_blk) * 256;
    const size_t ws_base = ((size_t)e * 2048 + n_blk) * 32;
    const uint64_t policy = v9p_make_evict_first_policy();
    const int a_r = tid >> 2;
    const int a_c = (tid & 3) << 4;
    const int a_row = (s_ts[a_r] >= 0) ? s_ts[a_r] : 0;
    const int sa_row = (tid < V26_MOE_BM && s_ts[tid] >= 0) ? s_ts[tid] : 0;

    *reinterpret_cast<uint4*>(&s_sw_all[tid >> 1][(tid & 1) << 4]) =
        ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_sc + ws_base) + tid);

    auto issue_stage = [&](int stage, int kt) {
        v9p_cp_async_ca_16(
            &s_a[stage][a_r][v26_swz64(a_r, a_c)], mid_packed + (size_t)a_row * 256 + kt * 64 + a_c, (a_r < tile_m) ? 16u : 0u
        );
        if (tid < V26_MOE_BM) {
            cp_async_8_zfill_v26(
                &s_sa[stage][tid][0], mid_scales + (size_t)sa_row * 32 + kt * 8, (tid < tile_m) ? 8u : 0u
            );
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 128;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            v9p_cp_async_ca_16_evict_first(
                &s_w[stage][r][v26_swz64(r, c)], down_u8 + w_base + (size_t)r * 256 + kt * 64 + c, policy
            );
        }
    };

    float acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
        }
    }

    constexpr int NUM_K_TILES = 512 / 128;
    issue_stage(0, 0);
    v9p_cp_async_commit();

    #pragma unroll 1
    for (int kt = 0; kt < NUM_K_TILES; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < NUM_K_TILES) {
            issue_stage(cur ^ 1, kt + 1);
            v9p_cp_async_commit();
            v9p_cp_async_wait<1>();
        } else {
            v9p_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int bo = (kk << 5) + (tq << 2);
            uint32_t af[2][4];
            uint32_t sfa[2];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r = mt * 16 + g;
                af[mt][0] = lds_b32_v26(&s_a[cur][r][v26_swz64(r, bo)]);
                af[mt][1] = lds_b32_v26(&s_a[cur][r + 8][v26_swz64(r + 8, bo)]);
                af[mt][2] = lds_b32_v26(&s_a[cur][r][v26_swz64(r, bo + 16)]);
                af[mt][3] = lds_b32_v26(&s_a[cur][r + 8][v26_swz64(r + 8, bo + 16)]);
                sfa[mt] = lds_b32_v26(&s_sa[cur][r + ((tq & 1) << 3)][kk << 2]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n = warp * 16 + nt * 8 + g;
                const uint32_t b0 = lds_b32_v26(&s_w[cur][n][v26_swz64(n, bo)]);
                const uint32_t b1 = lds_b32_v26(&s_w[cur][n][v26_swz64(n, bo + 16)]);
                const uint32_t sb = lds_b32_v26(&s_sw_all[n][kt * 8 + (kk << 2)]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_nvfp4_m16n8k64_v26(af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, sfa[mt], sb, acc[mt][nt]);
                }
            }
        }
        if (kt + 1 < NUM_K_TILES) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = mt * 16 + g;
        const int r_hi = r_lo + 8;
        const int ts_lo = s_ts[r_lo];
        const int ts_hi = s_ts[r_hi];
        const float rw_lo = s_rw[r_lo];
        const float rw_hi = s_rw[r_hi];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = n_blk + warp * 16 + nt * 8 + tq * 2;
            if (ts_lo >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts_lo * 2048 + col) =
                    __floats2bfloat162_rn(acc[mt][nt][0] * rw_lo, acc[mt][nt][1] * rw_lo);
            }
            if (ts_hi >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts_hi * 2048 + col) =
                    __floats2bfloat162_rn(acc[mt][nt][2] * rw_hi, acc[mt][nt][3] * rw_hi);
            }
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 8) void shared_gate_bf16_dot_v29_sm120(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int B,
    int K
) {
    pdl_wait_primary();

    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row < B && K > 0 && (K & 3) == 0) {
        const float* x_row = x_f32 + (size_t)row * K;
        float acc = 0.0f;
        #pragma unroll 2
        for (int k = lane * 4; k < K; k += 128) {
            const float4 xv = *reinterpret_cast<const float4*>(x_row + k);
            const uint2 wr = *reinterpret_cast<const uint2*>(w_bf16 + k);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
            const float2 w01 = __bfloat1622float2(w2[0]);
            const float2 w23 = __bfloat1622float2(w2[1]);
            acc = fmaf(bf16_round_v29(xv.x), w01.x, acc);
            acc = fmaf(bf16_round_v29(xv.y), w01.y, acc);
            acc = fmaf(bf16_round_v29(xv.z), w23.x, acc);
            acc = fmaf(bf16_round_v29(xv.w), w23.y, acc);
        }
        acc = warp_reduce_sum_all_sm120(acc);
        if (lane == 0) y_f32[row] = acc;
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_reduce_bf16slot_v32_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    __nv_bfloat16* __restrict__ slot_out_bf
) {
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int row_base = blockIdx.x * 64 + hw * 4;

    pdl_wait_primary();
    if (g >= num_active[0] || blockIdx.x >= 32) return;

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    if (beg >= end) {
        pdl_launch_dependents();
        return;
    }

    __shared__ __align__(16) uint4 s_w[4][256];
    const size_t base_row_off = (size_t)e * 2048 + row_base;
    const uint4 w0_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 0) * 256) + hl);
    const uint4 w1_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 1) * 256) + hl);
    const uint4 w2_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 2) * 256) + hl);
    const uint4 w3_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 3) * 256) + hl);
    const uint32_t sc01 = static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 0) * 32) + hl))
        | (static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 1) * 32) + hl)) << 16);
    const uint32_t sc23 = static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 2) * 32) + hl))
        | (static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 3) * 32) + hl)) << 16);
    s_w[0][tid] = w0_raw;
    s_w[1][tid] = w1_raw;
    s_w[2][tid] = w2_raw;
    s_w[3][tid] = w3_raw;
    const float dts = down_ts[e];
    pdl_launch_dependents();

    __shared__ __align__(16) uint4 s_mid[4][64];
    __shared__ int32_t s_ent[4];
    __shared__ float s_wscale[4];

    const int m_r = tid >> 6;
    const int m_c = tid & 63;
    const int m_j = m_c & 3;
    const int m_hl = m_c >> 2;
    const int sm_idx = (m_j << 4) | (m_hl ^ (m_j << 1));

    for (int base = beg; base < end; base += 4) {
        const int chunk_n = min(4, end - base);
        if (tid < chunk_n) {
            const int ent = group_entries[base + tid];
            s_ent[tid] = ent;
            s_wscale[tid] = topk_weights[ent] * dts;
        }
        if (m_r < chunk_n) {
            const int ent = group_entries[base + m_r];
            s_mid[m_r][sm_idx] = reinterpret_cast<const uint4*>(mid_in_bf + (size_t)ent * 512)[m_c];
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const uint4 wr = lds_u4_volatile_v15_sm120(&s_w[r][tid]);
            const uint32_t w0 = wr.x;
            const uint32_t w1 = wr.y;
            const uint32_t w2 = wr.z;
            const uint32_t w3 = wr.w;
            const uint16_t sc_u16 = (r == 0) ? static_cast<uint16_t>(sc01)
                : (r == 1) ? static_cast<uint16_t>(sc01 >> 16)
                : (r == 2) ? static_cast<uint16_t>(sc23)
                : static_cast<uint16_t>(sc23 >> 16);
            const float2 scf = fp8x2_to_f2(sc_u16);
            const int row = row_base + r;

            for (int k = 0; k < chunk_n; ++k) {
                const uint4 mr0 = s_mid[k][hl ^ (0 << 1)];
                const uint4 mr1 = s_mid[k][16 + (hl ^ (1 << 1))];
                const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
                const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
                __nv_bfloat162 a0 = __hmul2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0)), m0[0]);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 8)), m0[1], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 16)), m0[2], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 24)), m0[3], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1)), m1[0], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 8)), m1[1], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 16)), m1[2], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 24)), m1[3], a0);
                const float2 f0 = __bfloat1622float2(a0);

                const uint4 mr2 = s_mid[k][32 + (hl ^ (2 << 1))];
                const uint4 mr3 = s_mid[k][48 + (hl ^ (3 << 1))];
                const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
                const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);
                __nv_bfloat162 a1 = __hmul2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2)), m2[0]);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 8)), m2[1], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 16)), m2[2], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 24)), m2[3], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3)), m3[0], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 8)), m3[1], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 16)), m3[2], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 24)), m3[3], a1);
                const float2 f1 = __bfloat1622float2(a1);

                float sum = fmaf(f0.x + f0.y, scf.x, (f1.x + f1.y) * scf.y);
                sum += __shfl_xor_sync(0xffffffffu, sum, 8);
                sum += __shfl_xor_sync(0xffffffffu, sum, 4);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                if (hl == 0) {
                    slot_out_bf[(size_t)s_ent[k] * 2048 + row] = __float2bfloat16(sum * s_wscale[k]);
                }
            }
        }
        if (base + 4 < end) {
            __syncthreads();
        }
    }
}

template <int BYTES>
__device__ __forceinline__ uint16_t moe_decode_scale(const uint16_t* ptr) {
#if defined(QWEN4_PRO6000_SM120A)
    uint16_t value;
    if constexpr (BYTES == 64) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::64B.u16 %0, [%1];" : "=h"(value) : "l"(ptr));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::128B.u16 %0, [%1];" : "=h"(value) : "l"(ptr));
    }
    return value;
#else
    return __ldg(ptr);
#endif
}

#if defined(QWEN4_PRO6000_SM120A)
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_atomic_pair_pro6000_sm120a(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    float* __restrict__ block_out
)
#else
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_atomic_v32_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    float* __restrict__ block_out
)
#endif
{
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hl = tid & 15;
#if defined(QWEN4_PRO6000_SM120A)
    const int row_base = blockIdx.x * 32 + hw * 2;
#else
    const int row_base = blockIdx.x * 64 + hw * 4;
#endif

    pdl_wait_primary();
    const int g = blockIdx.y;
#if defined(QWEN4_PRO6000_SM120A)
    if (g >= 128 || row_base >= 2048) return;
#else
    if (g >= num_active[0] || blockIdx.x >= 32) return;
#endif

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
#if defined(QWEN4_PRO6000_SM120A)
    if ((beg >= end) | (e < 0))
#else
    if (beg >= end)
#endif
    {
        pdl_launch_dependents();
        return;
    }

    __shared__ __align__(16) uint4 s_mid[4][64];
    __shared__ int32_t s_ent[4];
    __shared__ float s_wscale[4];

    const int m_r = tid >> 6;
    const int m_c = tid & 63;
    const int m_j = m_c & 3;
    const int m_hl = m_c >> 2;
    const int sm_idx = (m_j << 4) | (m_hl ^ (m_j << 1));

#if defined(QWEN4_PRO6000_SM120A)
    auto stage_mid = [&](int base) {
        if (base + m_r < end)
        {
            const int ent = group_entries[base + m_r];
            const uint4* src = reinterpret_cast<const uint4*>(mid_in_bf + (size_t)ent * 512);
            v9p_cp_async_ca_16(&s_mid[m_r][sm_idx], src + m_c, 16);
        }
        v9p_cp_async_commit();
    };
    stage_mid(beg);
#endif

    const size_t base_row_off = (size_t)e * 2048 + row_base;
#if defined(QWEN4_PRO6000_SM120A) || (defined(QWEN4_WIDE_L2_SM120A) && !defined(QWEN4_L2_96MB_STREAM_EXPERTS))
    const uint4 w0_raw = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 0) * 256) + hl);
    const uint4 w1_raw = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 1) * 256) + hl);
    const uint32_t sc01 = static_cast<uint32_t>(moe_decode_scale<64>(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 0) * 32) + hl))
        | (static_cast<uint32_t>(moe_decode_scale<64>(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 1) * 32) + hl)) << 16);
#if !defined(QWEN4_PRO6000_SM120A)
    const uint4 w2_raw = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 2) * 256) + hl);
    const uint4 w3_raw = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 3) * 256) + hl);
    const uint32_t sc23 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 2) * 32) + hl))
        | (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 3) * 32) + hl)) << 16);
#endif
#else
    const bool reuse_w = (beg + 4 < end);
    const uint4 w0_raw = reuse_w
        ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 0) * 256) + hl)
        : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 0) * 256) + hl);
    const uint4 w1_raw = reuse_w
        ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 1) * 256) + hl)
        : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 1) * 256) + hl);
    const uint4 w2_raw = reuse_w
        ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 2) * 256) + hl)
        : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 2) * 256) + hl);
    const uint4 w3_raw = reuse_w
        ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 3) * 256) + hl)
        : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 3) * 256) + hl);
    const uint32_t sc01 = static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 0) * 32) + hl))
        | (static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 1) * 32) + hl)) << 16);
    const uint32_t sc23 = static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 2) * 32) + hl))
        | (static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 3) * 32) + hl)) << 16);
#endif
    const float dts = down_ts[e];
    pdl_launch_dependents();

    for (int base = beg; base < end; base += 4) {
        const int chunk_n = min(4, end - base);
        if (tid < chunk_n) {
            const int ent = group_entries[base + tid];
            s_ent[tid] = ent;
            s_wscale[tid] = topk_weights[ent] * dts;
        }
#if defined(QWEN4_PRO6000_SM120A)
        v9p_cp_async_wait<0>();
#else
        if (m_r < chunk_n) {
            const int ent = group_entries[base + m_r];
            s_mid[m_r][sm_idx] = reinterpret_cast<const uint4*>(mid_in_bf + (size_t)ent * 512)[m_c];
        }
#endif
        __syncthreads();

        auto dot = [&](uint4 wr, float2 scf, int k) {
            const uint32_t w0 = wr.x;
            const uint32_t w1 = wr.y;
            const uint32_t w2 = wr.z;
            const uint32_t w3 = wr.w;
            const uint4 mr0 = s_mid[k][hl ^ (0 << 1)];
            const uint4 mr1 = s_mid[k][16 + (hl ^ (1 << 1))];
            const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
            const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
            __nv_bfloat162 a0 = __hmul2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0)), m0[0]);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 8)), m0[1], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 16)), m0[2], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 24)), m0[3], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1)), m1[0], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 8)), m1[1], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 16)), m1[2], a0);
            a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 24)), m1[3], a0);
            const float2 f0 = __bfloat1622float2(a0);

            const uint4 mr2 = s_mid[k][32 + (hl ^ (2 << 1))];
            const uint4 mr3 = s_mid[k][48 + (hl ^ (3 << 1))];
            const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
            const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);
            __nv_bfloat162 a1 = __hmul2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2)), m2[0]);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 8)), m2[1], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 16)), m2[2], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 24)), m2[3], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3)), m3[0], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 8)), m3[1], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 16)), m3[2], a1);
            a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 24)), m3[3], a1);
            const float2 f1 = __bfloat1622float2(a1);

            float sum = fmaf(f0.x + f0.y, scf.x, (f1.x + f1.y) * scf.y);
            sum += __shfl_xor_sync(0xffffffffu, sum, 8);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            return sum;
        };

#if defined(QWEN4_PRO6000_SM120A)
        constexpr int outputs = 2;
        if (chunk_n == 1) {
            const float2 sc0 = fp8x2_to_f2(static_cast<uint16_t>(sc01));
            const float2 sc1 = fp8x2_to_f2(static_cast<uint16_t>(sc01 >> 16));
            const float sum0 = dot(w0_raw, sc0, 0);
            const float sum1 = dot(w1_raw, sc1, 0);
            if (hl == 0) {
                const float weight = s_wscale[0];
                float* dst = block_out + (size_t)(s_ent[0] >> 3) * 2048 + row_base;
                asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(dst), "f"(sum0 * weight), "f"(sum1 * weight) : "memory");
            }
            break;
        }
#else
        constexpr int outputs = 4;
#endif
        #pragma unroll 1
        for (int r = 0; r < outputs; ++r) {
#if defined(QWEN4_PRO6000_SM120A)
            const uint4 wr = r == 0 ? w0_raw : w1_raw;
            const uint16_t sc_u16 = static_cast<uint16_t>(sc01 >> (r * 16));
#else
            const uint4 wr = (r == 0) ? w0_raw : (r == 1) ? w1_raw : (r == 2) ? w2_raw : w3_raw;
            const uint16_t sc_u16 = (r == 0) ? static_cast<uint16_t>(sc01)
                : (r == 1) ? static_cast<uint16_t>(sc01 >> 16)
                : (r == 2) ? static_cast<uint16_t>(sc23)
                : static_cast<uint16_t>(sc23 >> 16);
#endif
            const float2 scf = fp8x2_to_f2(sc_u16);
            const int row = row_base + r;

            for (int k = 0; k < chunk_n; ++k) {
                const float sum = dot(wr, scf, k);
                if (hl == 0) {
                    const int tok = s_ent[k] >> 3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(block_out + (size_t)tok * 2048 + row), "f"(sum * s_wscale[k]) : "memory");
#else
                    atomicAdd(&block_out[(size_t)tok * 2048 + row], sum * s_wscale[k]);
#endif
                }
            }
        }
        if (base + 4 < end) {
            __syncthreads();
#if defined(QWEN4_PRO6000_SM120A)
            stage_mid(base + 4);
#endif
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_gate_up_swiglu_v33_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const __half* __restrict__ X_fp16,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    __shared__ __align__(16) uint4 s_x[4][256];
#if !defined(QWEN4_PRO6000_SM120A)
    __shared__ int32_t s_ent[4];
#endif

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;

    pdl_wait_primary();
    const int g = blockIdx.y;
#if defined(QWEN4_PRO6000_SM120A)
    if (g >= 128 || row >= 512) return;
#else
    if (g >= num_active[0] || row >= 512) return;
#endif

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
#if defined(QWEN4_PRO6000_SM120A)
    if ((beg >= end) | (e < 0))
#else
    if (beg >= end)
#endif
    {
        pdl_launch_dependents();
        return;
    }

    const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
    const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);
    const float gts = gate_ts[e];
    const float uts = up_ts[e];
    const int sm_store_idx = ((tid & 3) << 6) | (tid >> 2);

    pdl_launch_dependents();

    for (int base = beg; base < end; base += 4) {
        const int n = min(4, end - base);
#if defined(QWEN4_PRO6000_SM120A)
        uint32_t slots = 0;
        constexpr int load_count = 4;
        #pragma unroll
#else
        if (tid < n) {
            s_ent[tid] = group_entries[base + tid];
        }
        const int load_count = n;
#endif
        for (int t = 0; t < load_count; ++t) {
#if defined(QWEN4_PRO6000_SM120A)
            if (t != 0 && t >= n) continue;
#endif
            const int ent_t = group_entries[base + t];
#if defined(QWEN4_PRO6000_SM120A)
            slots |= uint32_t(ent_t) << (8 * t);
#endif
            const uint4* x = reinterpret_cast<const uint4*>(X_fp16 + (size_t)(ent_t >> 3) * 2048);
#if defined(QWEN4_PRO6000_SM120A)
            v9p_cp_async_ca_16(&s_x[t][sm_store_idx], x + tid, 16);
#else
            s_x[t][sm_store_idx] = x[tid];
#endif
        }
#if defined(QWEN4_PRO6000_SM120A)
        v9p_cp_async_commit();
#else
        __syncthreads();
#endif

#if defined(QWEN4_WIDE_L2_SM120A) && !defined(QWEN4_L2_96MB_STREAM_EXPERTS)
        const uint4 gw0 = ld_l2_256b_u4_sm120(g_ptr + lane);
        const uint4 uw0 = ld_l2_256b_u4_sm120(u_ptr + lane);
        const uint16_t gs0_u16 = moe_decode_scale<128>(gs_ptr + lane);
        const uint16_t us0_u16 = moe_decode_scale<128>(us_ptr + lane);
        const uint4 gw1 = ld_l2_256b_u4_sm120(g_ptr + lane + 32);
        const uint4 uw1 = ld_l2_256b_u4_sm120(u_ptr + lane + 32);
        const uint16_t gs1_u16 = moe_decode_scale<128>(gs_ptr + lane + 32);
        const uint16_t us1_u16 = moe_decode_scale<128>(us_ptr + lane + 32);
#else
        const bool more_chunks = (base + 4 < end);
        const uint4 gw0 = more_chunks ? ld_l2_256b_u4_sm120(g_ptr + lane) : ld_cs_u4_sm120(g_ptr + lane);
        const uint4 uw0 = more_chunks ? ld_l2_256b_u4_sm120(u_ptr + lane) : ld_cs_u4_sm120(u_ptr + lane);
        const uint16_t gs0_u16 = more_chunks ? __ldg(gs_ptr + lane) : ld_cs_u16_sm120(gs_ptr + lane);
        const uint16_t us0_u16 = more_chunks ? __ldg(us_ptr + lane) : ld_cs_u16_sm120(us_ptr + lane);
        const uint4 gw1 = more_chunks ? ld_l2_256b_u4_sm120(g_ptr + lane + 32) : ld_cs_u4_sm120(g_ptr + lane + 32);
        const uint4 uw1 = more_chunks ? ld_l2_256b_u4_sm120(u_ptr + lane + 32) : ld_cs_u4_sm120(u_ptr + lane + 32);
        const uint16_t gs1_u16 = more_chunks ? __ldg(gs_ptr + lane + 32) : ld_cs_u16_sm120(gs_ptr + lane + 32);
        const uint16_t us1_u16 = more_chunks ? __ldg(us_ptr + lane + 32) : ld_cs_u16_sm120(us_ptr + lane + 32);
#endif

#if defined(QWEN4_PRO6000_SM120A)
        v9p_cp_async_wait<0>();
        __syncthreads();
#endif
        float g_acc[4] = {};
        float u_acc[4] = {};
        {
            const float2 gs = fp8x2_to_f2(gs0_u16);
            const float2 us = fp8x2_to_f2(us0_u16);
            moe_gate_up_group_chunk_smem_v33_sm120<4>(gw0.x, gw0.y, gs.x, uw0.x, uw0.y, us.x, s_x, n, 0, lane, g_acc, u_acc);
            moe_gate_up_group_chunk_smem_v33_sm120<4>(gw0.z, gw0.w, gs.y, uw0.z, uw0.w, us.y, s_x, n, 128, lane, g_acc, u_acc);
        }
        {
            const float2 gs = fp8x2_to_f2(gs1_u16);
            const float2 us = fp8x2_to_f2(us1_u16);
            moe_gate_up_group_chunk_smem_v33_sm120<4>(gw1.x, gw1.y, gs.x, uw1.x, uw1.y, us.x, s_x, n, 0, 32 + lane, g_acc, u_acc);
            moe_gate_up_group_chunk_smem_v33_sm120<4>(gw1.z, gw1.w, gs.y, uw1.z, uw1.w, us.y, s_x, n, 128, 32 + lane, g_acc, u_acc);
        }

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
#if defined(QWEN4_PRO6000_SM120A)
            if (t == 0 || t < n)
#else
            if (t < n)
#endif
            {
                const float g_sum = warp_reduce_sum(g_acc[t]) * gts;
                const float u_sum = warp_reduce_sum(u_acc[t]) * uts;
                if (lane == 0) {
#if defined(QWEN4_PRO6000_SM120A)
                    const int slot = (slots >> (8 * t)) & 255;
#else
                    const int slot = s_ent[t];
#endif
                    mid_out_bf[(size_t)slot * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
                }
            }
        }
        if (base + 4 < end) {
            __syncthreads();
        }
    }
}

#if defined(QWEN4_PRO6000_SM120A)
template <bool SCATTER>
__device__ __forceinline__ void moe_route_four(
    const int32_t* __restrict__ ids, int slots, int32_t* counts, int32_t* __restrict__ sorted,
    int first, int32_t* earlier
) {
    const int start = SCATTER ? first : 0;
    for (int i = start + threadIdx.x; i < slots / 4; i += 256) {
        int32_t* buckets = i < first ? earlier : counts;
        const int4 group = reinterpret_cast<const int4*>(ids)[i];
        const int experts[4] = {group.x, group.y, group.z, group.w};
        int dst[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = experts[j];
            dst[j] = (unsigned)e < 256u ? atomicAdd(&buckets[e], 1) : -1;
        }
        if (SCATTER) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (dst[j] >= 0) sorted[dst[j]] = i * 4 + j;
            }
        }
    }
}
#endif

#if defined(QWEN4_PRO6000_SM120A)
extern "C" __global__ __launch_bounds__(256, 1) void moe_plan_two_widths_pro6000_sm120a(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_tok_slot,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ tile_offsets,
    int B
)
#else
extern "C" __global__ __launch_bounds__(256, 1) void moe_group_and_plan_tiles_v34_sm120(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_tok_slot,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ tile_offsets,
    int B
)
#endif
{
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_twsum[8];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    s_cnt[tid] = 0;
    const int total_slots = B * 8;
#if defined(QWEN4_PRO6000_SM120A)
    s_cur[tid] = 0;
    const int span = ((B + (int)gridDim.x - 1) / (int)gridDim.x) * 8;
    const int begin = min(total_slots, (int)blockIdx.x * span);
    const int end = min(total_slots, begin + span);
#endif
    __syncthreads();

#if defined(QWEN4_PRO6000_SM120A)
    moe_route_four<false>(topk_ids, total_slots, s_cnt, nullptr, begin / 4, s_cur);
#else
    for (int i = tid; i < total_slots; i += 256) {
        const int e = topk_ids[i];
        if ((unsigned)e < 256u) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
#endif
    __syncthreads();

#if defined(QWEN4_PRO6000_SM120A)
    const int32_t previous = s_cur[tid];
#else
    constexpr int32_t previous = 0;
#endif
    const int32_t cnt = s_cnt[tid] + previous;
#if defined(QWEN4_PRO6000_SM120A)
    const bool mixed = B <= 2048;
    const int32_t n_tiles = ((cnt + 63) >> 6) + (mixed ? ((cnt + 15) >> 4) << 16 : 0);
#else
    const int32_t n_tiles = (cnt + 63) >> 6;
#endif
    int32_t incl = cnt;
    int32_t tincl = n_tiles;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, incl, d);
        const int32_t tup = __shfl_up_sync(0xffffffffu, tincl, d);
        if (lane >= d) {
            incl += up;
            tincl += tup;
        }
    }
    if (lane == 31) {
        s_wsum[warp] = incl;
        s_twsum[warp] = tincl;
    }
    __syncthreads();

    int32_t base = 0;
    int32_t tbase = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        base += (w < warp) ? s_wsum[w] : 0;
        tbase += (w < warp) ? s_twsum[w] : 0;
    }
    const int32_t off = base + incl - cnt;
    const int32_t toff = tbase + tincl - n_tiles;
    s_cur[tid] = off + previous;
#if defined(QWEN4_PRO6000_SM120A)
    if (blockIdx.x == 0)
#endif
    {
        expert_counts[tid] = cnt;
        expert_offsets[tid] = off;
#if defined(QWEN4_PRO6000_SM120A)
        active_experts[tid] = mixed ? toff & 65535 : toff;
        tile_offsets[tid] = toff >> 16;
        if (tid == 255) {
            active_experts[256] = mixed ? (tbase + tincl) & 65535 : tbase + tincl;
            tile_offsets[256] = (tbase + tincl) >> 16;
        }
#else
        active_experts[tid] = (cnt > 0) ? tid : -1;
        tile_offsets[tid] = toff;
        if (tid == 255) tile_offsets[256] = tbase + tincl;
#endif
        if (tid == 255) {
            tile_offsets[257] = 0;
            tile_offsets[258] = 0;
        }
    }
    __syncthreads();

#if defined(QWEN4_PRO6000_SM120A)
    moe_route_four<true>(topk_ids, end, s_cur, sorted_tok_slot, begin / 4, nullptr);
#else
    for (int i = tid; i < total_slots; i += 256) {
        const int e = topk_ids[i];
        if ((unsigned)e < 256u) {
            const int dst = atomicAdd(&s_cur[e], 1);
            sorted_tok_slot[dst] = i;
        }
    }
#endif

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 2) void moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const uint8_t* __restrict__ act_packed,
    const uint8_t* __restrict__ act_scales,
    const float* __restrict__ act_gs,
    uint8_t* __restrict__ mid_packed,
    uint8_t* __restrict__ mid_scales,
    float* __restrict__ mid_gs,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_scalar,
    float* __restrict__ block_out,
    int B
) {
#if defined(QWEN4_PRO6000_SM120A)
    __shared__ __align__(128) uint8_t act_stages[2][64][64];
    __shared__ __align__(128) uint8_t gate_stages[2][64][64];
    __shared__ __align__(128) uint8_t up_stages[2][64][64];
    __shared__ __align__(16) uint8_t s_asc[64][128];
    __shared__ __align__(16) uint8_t s_gsc[64][128];
    __shared__ __align__(16) uint8_t s_usc[64][128];
    auto moe_scale_offset = [](int row, int group) {
        return (group ^ ((row & 3) << 2) ^ ((row >> 2) & 3)) << 3;
    };
#else
    __shared__ __align__(128) uint8_t s_a[64][64];
    __shared__ __align__(128) uint8_t s_wg[64][64];
    __shared__ __align__(128) uint8_t s_wu[64][64];
    __shared__ __align__(16) uint8_t s_asc[64][8];
    __shared__ __align__(16) uint8_t s_gsc[64][8];
    __shared__ __align__(16) uint8_t s_usc[64][8];
    __shared__ __align__(16) int32_t s_tok[64];
    __shared__ __align__(16) int32_t s_ts[64];
    __shared__ __align__(16) float s_ags[64];
#endif

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mg = warp >> 2;
    const int nw = warp & 3;
    const int ar = tid >> 2;
    const int ac = (tid & 3) << 4;
    const int sw_ac = v26_swz64(ar, ac);

    if (sh_out != nullptr && block_out != nullptr) {
        const size_t total_f4 = (size_t)B * 512;
        const size_t stride_f4 = (size_t)gridDim.x * 256;
        for (size_t idx = (size_t)blockIdx.x * 256 + tid; idx < total_f4; idx += stride_f4) {
            const int b_row = (int)(idx >> 9);
            const float gs = (sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[b_row]) : 1.0f;
            const float4 sv = reinterpret_cast<const float4*>(sh_out)[idx];
            reinterpret_cast<float4*>(block_out)[idx] = make_float4(sv.x * gs, sv.y * gs, sv.z * gs, sv.w * gs);
        }
    }

    const int total_tiles = tile_offsets[256];
    const int total_work = total_tiles * 8;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        const int tile_id = work >> 3;
        const int nb = work & 7;
        const int n_base = nb << 6;
        const int e = v34_bsearch_expert(tile_offsets, tile_id);
        const int e_cnt = expert_counts[e];
        const int e_off = expert_offsets[e];
        const int local_tile = tile_id - tile_offsets[e];
        const int row0 = local_tile * 64;
        const int tile_m = min(64, e_cnt - row0);
        if (tile_m <= 0) continue;

        const size_t w_row_off = ((size_t)e * 512 + n_base + ar) * 1024 + ac;
        const size_t sc_row_off = ((size_t)e * 512 + n_base + ar) * 128;
#if defined(QWEN4_PRO6000_SM120A)
        auto stage_gate_weights = [&](int kt) {
            const int stage = kt & 1;
            const size_t offset = w_row_off + (kt << 6);
            cp_async_cg_16b_l2_256b_zero_sm120a(&gate_stages[stage][ar][sw_ac], gate_u8 + offset, true);
            cp_async_cg_16b_l2_256b_zero_sm120a(&up_stages[stage][ar][sw_ac], up_u8 + offset, true);
        };
        stage_gate_weights(0);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int group = q * 4 + t;
            const int src = group * 8;
            const int dst = moe_scale_offset(ar, group);
            cp_async_8_zfill_v26(&s_gsc[ar][dst], gate_sc + sc_row_off + src, 8);
            cp_async_8_zfill_v26(&s_usc[ar][dst], up_sc + sc_row_off + src, 8);
        }
        const int source_row = (mg << 5) + lane;
        const int lane_slot = source_row < tile_m ? sorted_tok_slot[e_off + row0 + source_row] : -1;
        const float lane_scale = lane_slot >= 0 ? act_gs[lane_slot >> 3] : 0.0f;
        const int tok_ar = max(__shfl_sync(0xffffffffu, lane_slot, ar & 31), 0) >> 3;
#else
        if (tid < 64) {
            const bool valid = (tid < tile_m);
            const int ts = valid ? sorted_tok_slot[e_off + row0 + tid] : -1;
            const int tok = valid ? (ts >> 3) : 0;
            s_ts[tid] = ts;
            s_tok[tid] = tok;
            s_ags[tid] = valid ? act_gs[tok] : 0.0f;
        }
        __syncthreads();
        const int tok_ar = s_tok[ar];
#endif
        const float g_ts = gate_ts[e];
        const float u_ts = up_ts[e];
        const bool live_ar = (ar < tile_m);

        float g_acc[2][2][4];
        float u_acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    g_acc[mt][nt][k] = 0.0f;
                    u_acc[mt][nt][k] = 0.0f;
                }
            }
        }

        const size_t a_row_off = (size_t)tok_ar * 1024 + ac;
        const size_t asc_row_off = (size_t)tok_ar * 128;
#if defined(QWEN4_PRO6000_SM120A)
        auto stage_activation = [&](int kt) {
            uint8_t* dst = &act_stages[kt & 1][ar][sw_ac];
            const uint8_t* src = act_packed + a_row_off + (kt << 6);
            cp_async_cg_16b_l2_256b_zero_sm120a(dst, src, live_ar);
        };
        stage_activation(0);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int group = q * 4 + t;
            const int src = group * 8;
            const int dst = moe_scale_offset(ar, group);
            cp_async_8_zfill_v26(&s_asc[ar][dst], act_scales + asc_row_off + src, live_ar ? 8 : 0);
        }
        v9p_cp_async_commit();
#elif defined(QWEN4_WIDE_L2_SM120A) && !defined(QWEN4_L2_96MB_STREAM_EXPERTS)
        uint4 p_wg = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off));
        uint4 p_wu = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off));
#else
        const bool cache_w = (e_cnt > 64);
        uint4 p_wg = cache_w
            ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off))
            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off));
        uint4 p_wu = cache_w
            ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off))
            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off));
#endif
#if !defined(QWEN4_PRO6000_SM120A)
        uint4 p_a = live_ar
            ? *reinterpret_cast<const uint4*>(act_packed + a_row_off)
            : make_uint4(0u, 0u, 0u, 0u);
        uint2 p_asc = (ac == 0 && live_ar)
            ? *reinterpret_cast<const uint2*>(act_scales + asc_row_off)
            : make_uint2(0u, 0u);
        uint2 p_gsc = (ac == 0)
            ? *reinterpret_cast<const uint2*>(gate_sc + sc_row_off)
            : make_uint2(0u, 0u);
        uint2 p_usc = (ac == 0)
            ? *reinterpret_cast<const uint2*>(up_sc + sc_row_off)
            : make_uint2(0u, 0u);
#endif

#if defined(QWEN4_PRO6000_SM120A)
        #pragma unroll 2
#else
        #pragma unroll 1
#endif
        for (int kt = 0; kt < 16; ++kt) {
#if defined(QWEN4_PRO6000_SM120A)
            auto& s_wg = gate_stages[kt & 1];
            auto& s_wu = up_stages[kt & 1];
            auto& s_a = act_stages[kt & 1];
#else
            *reinterpret_cast<uint4*>(&s_wg[ar][sw_ac]) = p_wg;
            *reinterpret_cast<uint4*>(&s_wu[ar][sw_ac]) = p_wu;
            *reinterpret_cast<uint4*>(&s_a[ar][sw_ac]) = p_a;
            if (ac == 0) {
                *reinterpret_cast<uint2*>(&s_asc[ar][0]) = p_asc;
                *reinterpret_cast<uint2*>(&s_gsc[ar][0]) = p_gsc;
                *reinterpret_cast<uint2*>(&s_usc[ar][0]) = p_usc;
            }
            __syncthreads();
#endif

            if (kt + 1 < 16) {
#if !defined(QWEN4_PRO6000_SM120A)
                const size_t nk = (size_t)(kt + 1) * 64;
                const size_t nks = (size_t)(kt + 1) * 8;
#endif
#if defined(QWEN4_PRO6000_SM120A)
                stage_gate_weights(kt + 1);
                stage_activation(kt + 1);
                v9p_cp_async_commit();
#elif defined(QWEN4_WIDE_L2_SM120A) && !defined(QWEN4_L2_96MB_STREAM_EXPERTS)
                p_wg = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off + nk));
                p_wu = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off + nk));
#else
                p_wg = cache_w
                    ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off + nk))
                    : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off + nk));
                p_wu = cache_w
                    ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off + nk))
                    : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off + nk));
#endif
#if !defined(QWEN4_PRO6000_SM120A)
                p_a = live_ar
                    ? *reinterpret_cast<const uint4*>(act_packed + a_row_off + nk)
                    : make_uint4(0u, 0u, 0u, 0u);
                if (ac == 0) {
                    p_asc = live_ar
                        ? *reinterpret_cast<const uint2*>(act_scales + asc_row_off + nks)
                        : make_uint2(0u, 0u);
                    p_gsc = *reinterpret_cast<const uint2*>(gate_sc + sc_row_off + nks);
                    p_usc = *reinterpret_cast<const uint2*>(up_sc + sc_row_off + nks);
                }
#endif
            }

#if defined(QWEN4_PRO6000_SM120A)
            if (kt + 1 < 16) {
                v9p_cp_async_wait<1>();
            } else {
                v9p_cp_async_wait<0>();
            }
            __syncthreads();
#endif
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#if !defined(QWEN4_PRO6000_SM120A)
                const int bo = (ks << 5) + (t << 2);
#endif
                const int so = ks << 2;
                uint32_t af[2][4];
                uint32_t sfa[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int r = (mg << 5) + (mt << 4) + g;
#if defined(QWEN4_PRO6000_SM120A)
                    const int mr = (mg << 5) + (mt << 4) + (lane & 15);
                    const int mc = (ks << 5) + (lane & 16);
                    ldmatrix_m8n8_x4_bf16_v36(&s_a[mr][v26_swz64(mr, mc)],
                        af[mt][0], af[mt][1], af[mt][2], af[mt][3]);
                    const int sr = r + ((t & 1) << 3);
                    sfa[mt] = *reinterpret_cast<const uint32_t*>(&s_asc[sr][moe_scale_offset(sr, kt) + so]);
#else
                    af[mt][0] = lds_b32_v26(&s_a[r][v26_swz64(r, bo)]);
                    af[mt][1] = lds_b32_v26(&s_a[r + 8][v26_swz64(r + 8, bo)]);
                    af[mt][2] = lds_b32_v26(&s_a[r][v26_swz64(r, bo + 16)]);
                    af[mt][3] = lds_b32_v26(&s_a[r + 8][v26_swz64(r + 8, bo + 16)]);
                    sfa[mt] = *reinterpret_cast<const uint32_t*>(&s_asc[r + ((t & 1) << 3)][so]);
#endif
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n = (nw << 4) + (nt << 3) + g;
#if defined(QWEN4_PRO6000_SM120A)
                    const int wr = (nw << 4) + (nt << 3) + (lane & 7);
                    const int wc = v26_swz64(wr, (ks << 5) + ((lane & 8) << 1));
                    const uint8_t* src = (lane & 16) ? &s_wu[wr][wc] : &s_wg[wr][wc];
                    uint32_t gb0, gb1, ub0, ub1;
                    ldmatrix_m8n8_x4_bf16_v36(src, gb0, gb1, ub0, ub1);
                    const int wso = moe_scale_offset(n, kt) + so;
#else
                    const uint32_t gb0 = lds_b32_v26(&s_wg[n][v26_swz64(n, bo)]);
                    const uint32_t gb1 = lds_b32_v26(&s_wg[n][v26_swz64(n, bo + 16)]);
                    const uint32_t ub0 = lds_b32_v26(&s_wu[n][v26_swz64(n, bo)]);
                    const uint32_t ub1 = lds_b32_v26(&s_wu[n][v26_swz64(n, bo + 16)]);
                    const int wso = so;
#endif
                    const uint32_t sfg = *reinterpret_cast<const uint32_t*>(&s_gsc[n][wso]);
                    const uint32_t sfu = *reinterpret_cast<const uint32_t*>(&s_usc[n][wso]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_nvfp4_m16n8k64_v26(
                            af[mt][0], af[mt][1], af[mt][2], af[mt][3], gb0, gb1, sfa[mt], sfg, g_acc[mt][nt]
                        );
                        mma_nvfp4_m16n8k64_v26(
                            af[mt][0], af[mt][1], af[mt][2], af[mt][3], ub0, ub1, sfa[mt], sfu, u_acc[mt][nt]
                        );
                    }
                }
            }
            __syncthreads();
        }

        const int blk_idx = (n_base >> 4) + nw;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int r = (mg << 5) + (mt << 4) + (half << 3) + g;
#if defined(QWEN4_PRO6000_SM120A)
                const int ts = __shfl_sync(0xffffffffu, lane_slot, r & 31);
                const float ag = __shfl_sync(0xffffffffu, lane_scale, r & 31);
                const bool live_r = (ts >= 0);
#else
                const int ts = s_ts[r];
                const bool live_r = (ts >= 0);
                const float ag = live_r ? s_ags[r] : 0.0f;
#endif
                const float sg = g_ts * ag;
                const float su = u_ts * ag;
                const int i0 = (half == 0) ? 0 : 2;
                const int i1 = i0 + 1;
                const float sw0 = live_r ? (silu_f(g_acc[mt][0][i0] * sg) * (u_acc[mt][0][i0] * su)) : 0.0f;
                const float sw1 = live_r ? (silu_f(g_acc[mt][0][i1] * sg) * (u_acc[mt][0][i1] * su)) : 0.0f;
                const float sw2 = live_r ? (silu_f(g_acc[mt][1][i0] * sg) * (u_acc[mt][1][i0] * su)) : 0.0f;
                const float sw3 = live_r ? (silu_f(g_acc[mt][1][i1] * sg) * (u_acc[mt][1][i1] * su)) : 0.0f;

                float bmax = fmaxf(fmaxf(fabsf(sw0), fabsf(sw1)), fmaxf(fabsf(sw2), fabsf(sw3)));
                bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
                bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
                const uint8_t sc_u8 = live_r ? f32_to_fp8_e4m3_sm120(bmax * V26_INV_6) : 0u;
                const float sc_f = live_r ? fp8x2_to_f2((uint16_t)sc_u8).x : 0.0f;
                const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                const uint8_t b0 = live_r ? encode_e2m1x2_hw_sm120(sw0 * inv_sc, sw1 * inv_sc) : 0u;
                const uint8_t b1 = live_r ? encode_e2m1x2_hw_sm120(sw2 * inv_sc, sw3 * inv_sc) : 0u;
                const int qbase = lane & ~3;
                const uint32_t w0 = ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 0))
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 1) << 8)
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 2) << 16)
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 3) << 24);
                const uint32_t w1 = ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 0))
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 1) << 8)
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 2) << 16)
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 3) << 24);
                if (live_r && t == 0) {
                    const size_t dst_pk = (size_t)ts * 256 + (size_t)blk_idx * 8;
                    *reinterpret_cast<uint2*>(mid_packed + dst_pk) = make_uint2(w0, w1);
                    mid_scales[(size_t)ts * 32 + blk_idx] = sc_u8;
                    if (blk_idx == 0) {
                        mid_gs[ts] = 1.0f;
                    }
                }
            }
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 3) void moe_w4a4_tma_down_reduce_v34_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ mid_packed,
    const uint8_t* __restrict__ mid_scales,
    const float* __restrict__ mid_gs,
    float* __restrict__ block_out
) {
    __shared__ __align__(128) uint8_t s_a[64][64];
    __shared__ __align__(128) uint8_t s_w[64][64];
    __shared__ __align__(16) uint8_t s_asc[64][8];
    __shared__ __align__(16) uint8_t s_wsc[64][8];
    __shared__ __align__(16) int32_t s_tok[64];
    __shared__ __align__(16) int32_t s_ts[64];
    __shared__ __align__(16) float s_scale[64];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mg = warp >> 2;
    const int nw = warp & 3;
    const int ar = tid >> 2;
    const int ac = (tid & 3) << 4;
    const int sw_ac = v26_swz64(ar, ac);

    const int total_tiles = tile_offsets[256];
    const int strip_work = total_tiles * 4;

    for (int strip = 0; strip < 8; ++strip) {
        const int nb_base = strip << 2;
        for (int work = blockIdx.x; work < strip_work; work += gridDim.x) {
            const int tile_id = work >> 2;
            const int nb = nb_base + (work & 3);
        const int n_base = nb << 6;
        const int e = v34_bsearch_expert(tile_offsets, tile_id);
        const int e_cnt = expert_counts[e];
        const int e_off = expert_offsets[e];
        const int local_tile = tile_id - tile_offsets[e];
        const int row0 = local_tile * 64;
        const int tile_m = min(64, e_cnt - row0);
        if (tile_m <= 0) continue;
        const bool cache_w = (e_cnt > 64);

        const float d_ts = down_ts[e];
        if (tid < 64) {
            const bool valid = (tid < tile_m);
            const int ts = valid ? sorted_tok_slot[e_off + row0 + tid] : -1;
            s_ts[tid] = ts;
            s_tok[tid] = valid ? (ts >> 3) : -1;
            s_scale[tid] = valid ? (mid_gs[ts] * d_ts * topk_weights[ts]) : 0.0f;
        }
        __syncthreads();

        float acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) acc[mt][nt][k] = 0.0f;
            }
        }

        const size_t w_row_off = ((size_t)e * 2048 + n_base + ar) * 256 + ac;
        const size_t sc_row_off = ((size_t)e * 2048 + n_base + ar) * 32;
        const int ts_ar = s_ts[ar];
        const bool live_ar = (ts_ar >= 0);
        const size_t a_row_off = (live_ar ? (size_t)ts_ar * 256 : 0u) + ac;
        const size_t asc_row_off = live_ar ? (size_t)ts_ar * 32 : 0u;

#ifdef QWEN4_WIDE_L2_SM120A
        (void)cache_w;
        uint4 p_w = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off));
#else
        uint4 p_w = cache_w
            ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off))
            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off));
#endif
        uint4 p_a = live_ar
            ? *reinterpret_cast<const uint4*>(mid_packed + a_row_off)
            : make_uint4(0u, 0u, 0u, 0u);
        uint2 p_asc = (ac == 0 && live_ar)
            ? *reinterpret_cast<const uint2*>(mid_scales + asc_row_off)
            : make_uint2(0u, 0u);
        uint2 p_wsc = (ac == 0)
            ? *reinterpret_cast<const uint2*>(down_sc + sc_row_off)
            : make_uint2(0u, 0u);

        #pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            *reinterpret_cast<uint4*>(&s_w[ar][sw_ac]) = p_w;
            *reinterpret_cast<uint4*>(&s_a[ar][sw_ac]) = p_a;
            if (ac == 0) {
                *reinterpret_cast<uint2*>(&s_asc[ar][0]) = p_asc;
                *reinterpret_cast<uint2*>(&s_wsc[ar][0]) = p_wsc;
            }
            __syncthreads();

            if (kt + 1 < 4) {
                const size_t nk = (size_t)(kt + 1) * 64;
                const size_t nks = (size_t)(kt + 1) * 8;
#ifdef QWEN4_WIDE_L2_SM120A
                p_w = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off + nk));
#else
                p_w = cache_w
                    ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off + nk))
                    : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off + nk));
#endif
                p_a = live_ar
                    ? *reinterpret_cast<const uint4*>(mid_packed + a_row_off + nk)
                    : make_uint4(0u, 0u, 0u, 0u);
                if (ac == 0) {
                    p_asc = live_ar
                        ? *reinterpret_cast<const uint2*>(mid_scales + asc_row_off + nks)
                        : make_uint2(0u, 0u);
                    p_wsc = *reinterpret_cast<const uint2*>(down_sc + sc_row_off + nks);
                }
            }

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bo = (ks << 5) + (t << 2);
                const int so = ks << 2;
                uint32_t af[2][4];
                uint32_t sfa[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int r = (mg << 5) + (mt << 4) + g;
                    af[mt][0] = lds_b32_v26(&s_a[r][v26_swz64(r, bo)]);
                    af[mt][1] = lds_b32_v26(&s_a[r + 8][v26_swz64(r + 8, bo)]);
                    af[mt][2] = lds_b32_v26(&s_a[r][v26_swz64(r, bo + 16)]);
                    af[mt][3] = lds_b32_v26(&s_a[r + 8][v26_swz64(r + 8, bo + 16)]);
                    sfa[mt] = *reinterpret_cast<const uint32_t*>(&s_asc[r + ((t & 1) << 3)][so]);
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n = (nw << 4) + (nt << 3) + g;
                    const uint32_t b0 = lds_b32_v26(&s_w[n][v26_swz64(n, bo)]);
                    const uint32_t b1 = lds_b32_v26(&s_w[n][v26_swz64(n, bo + 16)]);
                    const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_wsc[n][so]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_nvfp4_m16n8k64_v26(
                            af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, sfa[mt], sfb, acc[mt][nt]
                        );
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r_lo = (mg << 5) + (mt << 4) + g;
            const int r_hi = r_lo + 8;
            const int tok_lo = s_tok[r_lo];
            const int tok_hi = s_tok[r_hi];
            const float sc_lo = s_scale[r_lo];
            const float sc_hi = s_scale[r_hi];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col = n_base + (nw << 4) + (nt << 3) + (t << 1);
                if (tok_lo >= 0) {
                    atomicAdd(&block_out[(size_t)tok_lo * 2048 + col], acc[mt][nt][0] * sc_lo);
                    atomicAdd(&block_out[(size_t)tok_lo * 2048 + col + 1], acc[mt][nt][1] * sc_lo);
                }
                if (tok_hi >= 0) {
                    atomicAdd(&block_out[(size_t)tok_hi * 2048 + col], acc[mt][nt][2] * sc_hi);
                    atomicAdd(&block_out[(size_t)tok_hi * 2048 + col + 1], acc[mt][nt][3] * sc_hi);
                }
            }
        }
        __syncthreads();
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 8) void moe_router_top8_256_prefill_warp_v34_sm120(
    const float* __restrict__ logits,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_weights,
    int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp_id;

    pdl_wait_primary();

    if (b >= B) {
        pdl_launch_dependents();
        return;
    }

    const float* row = logits + (size_t)b * 256;
    float p[8];
    float rmax = -__int_as_float(0x7f800000);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = row[j * 32 + lane];
        p[j] = v;
        rmax = fmaxf(rmax, v);
    }
    pdl_launch_dependents();

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    }

    float rsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p[j] = __expf(p[j] - rmax);
        rsum += p[j];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
    }
    const float inv_sum = 1.0f / fmaxf(rsum, 1e-12f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p[j] *= inv_sum;
    }

    float my_sel_v = 0.0f;
    int32_t my_sel_i = 0;

#if defined(QWEN4_PRO6000_SM120A)
    moe_warp_top8(p, lane, my_sel_v, my_sel_i);
#else
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = -2.0f;
        int32_t bi = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            argmax_update_sm120(bv, bi, p[j], j * 32 + lane);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            argmax_update_sm120(bv, bi, ov, oi);
        }
        if (lane == k) {
            my_sel_v = bv;
            my_sel_i = bi;
        }
        if ((bi & 31) == lane) {
            p[bi >> 5] = -2.0f;
        }
    }
#endif

    float norm_sum = (lane < 8) ? my_sel_v : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
    }
    if (lane < 8) {
        top_idx[(size_t)b * 8 + lane] = my_sel_i;
        top_weights[(size_t)b * 8 + lane] = my_sel_v / fmaxf(norm_sum, 1e-12f);
    }
}

struct __align__(16) MoeSharedTile {
    __nv_bfloat16 x[32][V28_X_LD];
    uint8_t weights[128][V28_W_LD];
    uint8_t scales[128][4];
};

template <int N_TILE>
__device__ __forceinline__ void shared_down_projection(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    float tensor_scale,
    const float* __restrict__ X,
    const float* __restrict__ sh_gate_scalar,
    float* __restrict__ Y,
    int M,
    int N,
    int K,
    MoeSharedTile& tile
) {
    auto& s_x = tile.x;
    auto& s_w = tile.weights;
    auto& s_wsc = tile.scales;

    const bool wide_n = N_TILE == 128 || (N_TILE == 0 && gridDim.x * 128u == (unsigned)N);
    const int n_tile = wide_n ? 128 : 64;
    const int m_blk = blockIdx.y * 32;
    const int n_blk = blockIdx.x * n_tile;
    if (m_blk >= M || n_blk >= N) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
#if defined(QWEN4_PRO6000_SM120A)
    constexpr bool two_m = true;
#else
    const bool two_m = m_blk + 16 < M;
#endif
    const int num_k_tiles = K >> 6;

    const int w_r = tid >> 1;
    const int w_c = (tid & 1) << 4;
    const int n_glob0 = n_blk + w_r;
    const int n_glob1 = n_blk + 64 + w_r;
    const uint8_t* w_src0 = w_packed + (size_t)min(n_glob0, N - 1) * (size_t)(K >> 1) + w_c;
    const uint8_t* w_src1 = w_packed + (size_t)min(n_glob1, N - 1) * (size_t)(K >> 1) + w_c;
    const uint8_t* sc_src = w_scales + (size_t)min(n_blk + (wide_n ? tid : (tid & 63)), N - 1) * (size_t)(K >> 4);
    const bool share_w_l2 = (gridDim.y > 1u);

    float4 xr[4];
    uint4 p_w0, p_w1;
    uint32_t p_sc = 0u;
    auto prefetch_tile = [&](int kt) {
        const uint4* wp0 = reinterpret_cast<const uint4*>(w_src0 + kt * 32);
        p_w0 = share_w_l2 ? ld_l2_256b_u4_sm120(wp0) : ld_cs_u4_sm120(wp0);
        if (wide_n) {
            const uint4* wp1 = reinterpret_cast<const uint4*>(w_src1 + kt * 32);
            p_w1 = share_w_l2 ? ld_l2_256b_u4_sm120(wp1) : ld_cs_u4_sm120(wp1);
            p_sc = *reinterpret_cast<const uint32_t*>(sc_src + kt * 4);
        } else if (tid < 64) {
            p_sc = *reinterpret_cast<const uint32_t*>(sc_src + kt * 4);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int r = m_blk + (idx >> 4);
            xr[i] = (r < M)
                ? *(reinterpret_cast<const float4*>(X + (size_t)r * K + kt * 64) + (idx & 15))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto commit_tile = [&]() {
        *reinterpret_cast<uint4*>(&s_w[w_r][w_c]) = p_w0;
        if (wide_n) {
            *reinterpret_cast<uint4*>(&s_w[64 + w_r][w_c]) = p_w1;
            *reinterpret_cast<uint32_t*>(&s_wsc[tid][0]) = p_sc;
        } else if (tid < 64) {
            *reinterpret_cast<uint32_t*>(&s_wsc[tid][0]) = p_sc;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const float4 v = xr[i];
            uint2 packed;
            packed.x = v9p_pack_bf2_u32(__floats2bfloat162_rn(v.x, v.y));
            packed.y = v9p_pack_bf2_u32(__floats2bfloat162_rn(v.z, v.w));
            *reinterpret_cast<uint2*>(&s_x[idx >> 4][(idx & 15) << 2]) = packed;
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
        }
    }

    prefetch_tile(0);

    const int n_tiles_per_warp = wide_n ? 4 : 2;
    const int warp_n_stride = wide_n ? 32 : 16;

    #pragma unroll 1
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        commit_tile();
        __syncthreads();
        if (kt + 1 < num_k_tiles) {
            prefetch_tile(kt + 1);
        }

        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int b_off = (kb << 3) + tq;
#if defined(QWEN4_PRO6000_SM120A)
            const int mr = lane & 15;
            const int mc = (kb << 4) + ((lane & 16) >> 1);
            uint32_t a0_0, a0_1, a0_2, a0_3;
            uint32_t a1_0, a1_1, a1_2, a1_3;
            ldmatrix_m8n8_x4_bf16_v36(&s_x[mr][mc], a0_0, a0_1, a0_2, a0_3);
            ldmatrix_m8n8_x4_bf16_v36(&s_x[mr + 16][mc], a1_0, a1_1, a1_2, a1_3);
#else
            const int k_off = (kb << 4) + 2 * tq;
            const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&s_x[g][k_off]);
            const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8][k_off]);
            const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&s_x[g][k_off + 8]);
            const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8][k_off + 8]);
            uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
            if (two_m) {
                a1_0 = *reinterpret_cast<const uint32_t*>(&s_x[16 + g][k_off]);
                a1_1 = *reinterpret_cast<const uint32_t*>(&s_x[24 + g][k_off]);
                a1_2 = *reinterpret_cast<const uint32_t*>(&s_x[16 + g][k_off + 8]);
                a1_3 = *reinterpret_cast<const uint32_t*>(&s_x[24 + g][k_off + 8]);
            }
#endif
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt >= n_tiles_per_warp) break;
                const int nr = warp * warp_n_stride + nt * 8 + g;
                const __nv_bfloat162 sc = ue4m3_to_bf16x2_v28(s_wsc[nr][kb]);
                const uint32_t b0 = fp4x2_scaled_bf16x2_v28(s_w[nr][b_off], sc);
                const uint32_t b1 = fp4x2_scaled_bf16x2_v28(s_w[nr][b_off + 4], sc);
                v9p_mma_m16n8k16_bf16(
                    a0_0, a0_1, a0_2, a0_3, b0, b1,
                    acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3]
                );
                if (two_m) {
                    v9p_mma_m16n8k16_bf16(
                        a1_0, a1_1, a1_2, a1_3, b0, b1,
                        acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3]
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = m_blk + mt * 16 + g;
        const int r_hi = r_lo + 8;
        const float sc_lo = (r_lo < M)
            ? (tensor_scale * ((sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[r_lo]) : 1.0f))
            : 0.0f;
        const float sc_hi = (r_hi < M)
            ? (tensor_scale * ((sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[r_hi]) : 1.0f))
            : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (nt >= n_tiles_per_warp) break;
            const int col0 = n_blk + warp * warp_n_stride + nt * 8 + 2 * tq;
            if (col0 < N) {
                if (r_lo < M) {
                    *reinterpret_cast<float2*>(Y + (size_t)r_lo * N + col0) =
                        make_float2(acc[mt][nt][0] * sc_lo, acc[mt][nt][1] * sc_lo);
                }
                if (r_hi < M) {
                    *reinterpret_cast<float2*>(Y + (size_t)r_hi * N + col0) =
                        make_float2(acc[mt][nt][2] * sc_hi, acc[mt][nt][3] * sc_hi);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void shared_down_bf16_tc_gated_v34_sm120(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    float tensor_scale,
    const float* __restrict__ X,
    const float* __restrict__ sh_gate_scalar,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ MoeSharedTile tile;
    pdl_wait_primary();

    if (M <= 0 || K <= 0 || (K & 63) != 0 || (N & 15) != 0) return;
#if defined(QWEN4_PRO6000_SM120A)
    if (gridDim.x * 128u == (unsigned)N) {
        shared_down_projection<128>(w_packed, w_scales, tensor_scale, X, sh_gate_scalar, Y, M, N, K, tile);
    } else {
        shared_down_projection<64>(w_packed, w_scales, tensor_scale, X, sh_gate_scalar, Y, M, N, K, tile);
    }
#else
    shared_down_projection<0>(w_packed, w_scales, tensor_scale, X, sh_gate_scalar, Y, M, N, K, tile);
#endif
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 1) void moe_w4a4_group_and_plan_m16_v34_sm120(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_tok_slot,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ tile_offsets,
    int B
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_twsum[8];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    s_cnt[tid] = 0;
    __syncthreads();

    const int total_slots = B * 8;
    for (int i = tid; i < total_slots; i += 256) {
        const int e = topk_ids[i];
        if ((unsigned)e < 256u) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    const int32_t cnt = s_cnt[tid];
    const int32_t n_tiles = (cnt + 15) >> 4;
    int32_t incl = cnt;
    int32_t tincl = n_tiles;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, incl, d);
        const int32_t tup = __shfl_up_sync(0xffffffffu, tincl, d);
        if (lane >= d) {
            incl += up;
            tincl += tup;
        }
    }
    if (lane == 31) {
        s_wsum[warp] = incl;
        s_twsum[warp] = tincl;
    }
    __syncthreads();

    int32_t base = 0;
    int32_t tbase = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        base += (w < warp) ? s_wsum[w] : 0;
        tbase += (w < warp) ? s_twsum[w] : 0;
    }
    const int32_t off = base + incl - cnt;
    const int32_t toff = tbase + tincl - n_tiles;
    s_cur[tid] = off;
    expert_counts[tid] = cnt;
    expert_offsets[tid] = off;
    active_experts[tid] = (cnt > 0) ? tid : -1;
#if defined(QWEN4_PRO6000_SM120A)
    const bool compact = (unsigned)B <= 512u;
    if (compact) {
        auto* tiles = reinterpret_cast<uint16_t*>(tile_offsets);
        for (int t = 0; t < n_tiles; ++t) {
            tiles[toff + t] = (uint16_t)((t << 8) | tid);
        }
    } else {
        tile_offsets[tid] = toff;
    }
#else
    constexpr bool compact = false;
    tile_offsets[tid] = toff;
#endif
    if (tid == 255) {
        tile_offsets[256] = tbase + tincl;
        tile_offsets[257] = compact;
        tile_offsets[258] = 0;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        const int e = topk_ids[i];
        if ((unsigned)e < 256u) {
            const int dst = atomicAdd(&s_cur[e], 1);
            sorted_tok_slot[dst] = i;
        }
    }

    pdl_launch_dependents();
}

__device__ __forceinline__ int2 moe_m16_tile(const int32_t* __restrict__ tile_offsets, int tile_id) {
#if defined(QWEN4_PRO6000_SM120A)
    if (tile_offsets[257]) {
        const uint16_t packed = reinterpret_cast<const uint16_t*>(tile_offsets)[tile_id];
        return make_int2(packed & 255, packed >> 8);
    }
#endif
    const int e = v34_bsearch_expert(tile_offsets, tile_id);
    return make_int2(e, tile_id - tile_offsets[e]);
}

extern "C" __global__ __launch_bounds__(128, 4) void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ tile_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const uint8_t* __restrict__ act_packed,
    const uint8_t* __restrict__ act_scales,
    const float* __restrict__ act_gs,
    uint8_t* __restrict__ mid_packed,
    uint8_t* __restrict__ mid_scales,
    float* __restrict__ mid_gs,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_scalar,
    float* __restrict__ block_out,
    int B
) {
    __shared__ __align__(128) uint8_t s_a[2][16][64];
    __shared__ __align__(128) uint8_t s_wg[2][64][64];
    __shared__ __align__(128) uint8_t s_wu[2][64][64];
#if defined(QWEN4_PRO6000_SM120A)
    __shared__ __align__(16) uint8_t s_asc[5][16][8];
    __shared__ __align__(16) uint8_t s_gsc[5][64][8];
    __shared__ __align__(16) uint8_t s_usc[5][64][8];
#else
    __shared__ __align__(16) uint8_t s_asc[2][16][8];
    __shared__ __align__(16) uint8_t s_gsc[2][64][8];
    __shared__ __align__(16) uint8_t s_usc[2][64][8];
#endif
    __shared__ __align__(16) int32_t s_tok[16];
    __shared__ __align__(16) int32_t s_ts[16];
    __shared__ __align__(16) float s_ags[16];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wr0 = tid >> 2;
    const int wc = (tid & 3) << 4;
    const int sw_wc0 = v26_swz64(wr0, wc);
    const int sw_wc1 = v26_swz64(wr0 + 32, wc);

    if (sh_out != nullptr && block_out != nullptr) {
        const size_t total_f4 = (size_t)B * 512;
        const size_t stride_f4 = (size_t)gridDim.x * 128;
        for (size_t idx = (size_t)blockIdx.x * 128 + tid; idx < total_f4; idx += stride_f4) {
            const int b_row = (int)(idx >> 9);
            const float gs = (sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[b_row]) : 1.0f;
            const float4 sv = reinterpret_cast<const float4*>(sh_out)[idx];
            reinterpret_cast<float4*>(block_out)[idx] = make_float4(sv.x * gs, sv.y * gs, sv.z * gs, sv.w * gs);
        }
    }

    const int total_tiles = tile_offsets[256];
    const int total_work = total_tiles * 8;

    for (int work = (int)blockIdx.x; work < total_work; work += (int)gridDim.x) {
        const int tile_id = work >> 3;
        const int nb = work & 7;
        const int n_base = nb << 6;
        const int2 tile = moe_m16_tile(tile_offsets, tile_id);
        const int e = tile.x;
        const int e_cnt = expert_counts[e];
        const int e_off = expert_offsets[e];
        const int row0 = tile.y * 16;
        const int tile_m = min(16, e_cnt - row0);
        if (tile_m <= 0) continue;

        const size_t w0_row_off = ((size_t)e * 512 + n_base + wr0) * 1024 + wc;
        const size_t w1_row_off = ((size_t)e * 512 + n_base + wr0 + 32) * 1024 + wc;
        auto stage_weight = [&](int kt) {
            const int stage = kt & 1;
            const int k = kt * 64;
            auto copy_weight = [](void* dst, const uint8_t* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1210)
                *reinterpret_cast<uint4*>(dst) =
                    ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(src));
#else
                asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                    :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
#endif
            };
            copy_weight(&s_wg[stage][wr0][sw_wc0], gate_u8 + w0_row_off + k);
            copy_weight(&s_wg[stage][wr0 + 32][sw_wc1], gate_u8 + w1_row_off + k);
            copy_weight(&s_wu[stage][wr0][sw_wc0], up_u8 + w0_row_off + k);
            copy_weight(&s_wu[stage][wr0 + 32][sw_wc1], up_u8 + w1_row_off + k);
        };
#if defined(QWEN4_PRO6000_SM120A)
        stage_weight(0);
#endif

        if (tid < 16) {
            const bool valid = (tid < tile_m);
            const int ts = valid ? sorted_tok_slot[e_off + row0 + tid] : -1;
            const int tok = valid ? (ts >> 3) : 0;
            s_ts[tid] = ts;
            s_tok[tid] = tok;
            s_ags[tid] = valid ? act_gs[tok] : 0.0f;
        }
        __syncthreads();

        const float g_ts = gate_ts[e];
        const float u_ts = up_ts[e];
        const bool load_a = (tid < 64) && (wr0 < tile_m);
        const int tok_a = load_a ? s_tok[wr0] : 0;
        const size_t a_row_off = (size_t)tok_a * 1024 + wc;
#if defined(QWEN4_PRO6000_SM120A)
        const size_t asc_row_off = (size_t)tok_a * 128;
#else
        const bool load_asc = (tid < 16) && (tid < tile_m);
        const size_t asc_row_off = load_asc ? (size_t)s_tok[tid] * 128 : 0u;
#endif

#if defined(QWEN4_PRO6000_SM120A)
        const size_t sc_row_off = ((size_t)e * 512 + n_base + wr0) * 128;
#else
        const size_t sc_row_off = (tid < 64) ? (((size_t)e * 512 + n_base + tid) * 128) : 0u;
#endif

        float g_acc[2][4];
        float u_acc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                g_acc[nt][k] = 0.0f;
                u_acc[nt][k] = 0.0f;
            }
        }

        auto stage_tile = [&](int kt) {
            const int stage = kt & 1;
            const int k = kt * 64;
            const int scale = kt * 8;
#if defined(QWEN4_PRO6000_SM120A)
            if (kt != 0)
#endif
            stage_weight(kt);
            if (tid < 64) {
                v9p_cp_async_ca_16(&s_a[stage][wr0][sw_wc0], act_packed + a_row_off + k, load_a ? 16 : 0);
            }
#if defined(QWEN4_PRO6000_SM120A)
            if ((kt & 3) == 0) {
                const int dst = (kt + t) % 5;
                const int wr = wr0 ^ (t << 2);
                const int col = scale + t * 8;
                cp_async_8_zfill_v26(&s_gsc[dst][wr][0], gate_sc + sc_row_off + col, 8);
                cp_async_8_zfill_v26(&s_usc[dst][wr][0], up_sc + sc_row_off + col, 8);
                cp_async_8_zfill_v26(&s_gsc[dst][wr + 32][0], gate_sc + sc_row_off + 4096 + col, 8);
                cp_async_8_zfill_v26(&s_usc[dst][wr + 32][0], up_sc + sc_row_off + 4096 + col, 8);
                if (tid < 64) {
                    cp_async_8_zfill_v26(&s_asc[dst][wr][0], act_scales + asc_row_off + col, load_a ? 8 : 0);
                }
            }
#else
            if (tid < 64) {
                cp_async_8_zfill_v26(&s_gsc[stage][tid][0], gate_sc + sc_row_off + scale, 8);
                cp_async_8_zfill_v26(&s_usc[stage][tid][0], up_sc + sc_row_off + scale, 8);
            }
            if (tid < 16) {
                cp_async_8_zfill_v26(&s_asc[stage][tid][0], act_scales + asc_row_off + scale, load_asc ? 8 : 0);
            }
#endif
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        stage_tile(0);
#if defined(QWEN4_PRO6000_SM120A)
        #pragma unroll 4
#else
        #pragma unroll 1
#endif
        for (int kt = 0; kt < 16; ++kt) {
            const int stage = kt & 1;
            if (kt < 15) {
                stage_tile(kt + 1);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

#if defined(QWEN4_PRO6000_SM120A)
            const int sc_stage = kt % 5;
            const int sc_mask = (kt & 3) << 2;
#else
            const int sc_stage = stage;
            constexpr int sc_mask = 0;
#endif
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int so = ks << 2;
#if defined(QWEN4_PRO6000_SM120A)
                const int mr = lane & 15;
                const int mc = (ks << 5) + (lane & 16);
                uint32_t af0, af1, af2, af3;
                ldmatrix_m8n8_x4_bf16_v36(&s_a[stage][mr][v26_swz64(mr, mc)], af0, af1, af2, af3);
#else
                const int bo = (ks << 5) + (t << 2);
                const uint32_t af0 = lds_b32_v26(&s_a[stage][g][v26_swz64(g, bo)]);
                const uint32_t af1 = lds_b32_v26(&s_a[stage][g + 8][v26_swz64(g + 8, bo)]);
                const uint32_t af2 = lds_b32_v26(&s_a[stage][g][v26_swz64(g, bo + 16)]);
                const uint32_t af3 = lds_b32_v26(&s_a[stage][g + 8][v26_swz64(g + 8, bo + 16)]);
#endif
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_asc[sc_stage][(g + ((t & 1) << 3)) ^ sc_mask][so]);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n = (warp << 4) + (nt << 3) + g;
#if defined(QWEN4_PRO6000_SM120A)
                    const int wr = (warp << 4) + (nt << 3) + (lane & 7);
                    const int col = v26_swz64(wr, (ks << 5) + ((lane & 8) << 1));
                    const uint8_t* src = (lane & 16) ? &s_wu[stage][wr][col] : &s_wg[stage][wr][col];
                    uint32_t gb0, gb1, ub0, ub1;
                    ldmatrix_m8n8_x4_bf16_v36(src, gb0, gb1, ub0, ub1);
#else
                    const uint32_t gb0 = lds_b32_v26(&s_wg[stage][n][v26_swz64(n, bo)]);
                    const uint32_t gb1 = lds_b32_v26(&s_wg[stage][n][v26_swz64(n, bo + 16)]);
                    const uint32_t ub0 = lds_b32_v26(&s_wu[stage][n][v26_swz64(n, bo)]);
                    const uint32_t ub1 = lds_b32_v26(&s_wu[stage][n][v26_swz64(n, bo + 16)]);
#endif
                    const uint32_t sfg = *reinterpret_cast<const uint32_t*>(&s_gsc[sc_stage][n ^ sc_mask][so]);
                    const uint32_t sfu = *reinterpret_cast<const uint32_t*>(&s_usc[sc_stage][n ^ sc_mask][so]);
                    mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, gb0, gb1, sfa, sfg, g_acc[nt]);
                    mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, ub0, ub1, sfa, sfu, u_acc[nt]);
                }
            }
            __syncthreads();
        }

        const int blk_idx = (n_base >> 4) + warp;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = (half << 3) + g;
            const int ts = s_ts[r];
            const bool live_r = (ts >= 0);
            const float ag = live_r ? s_ags[r] : 0.0f;
            const float sg = g_ts * ag;
            const float su = u_ts * ag;
            const int i0 = (half == 0) ? 0 : 2;
            const int i1 = i0 + 1;
            const float sw0 = live_r ? (silu_f(g_acc[0][i0] * sg) * (u_acc[0][i0] * su)) : 0.0f;
            const float sw1 = live_r ? (silu_f(g_acc[0][i1] * sg) * (u_acc[0][i1] * su)) : 0.0f;
            const float sw2 = live_r ? (silu_f(g_acc[1][i0] * sg) * (u_acc[1][i0] * su)) : 0.0f;
            const float sw3 = live_r ? (silu_f(g_acc[1][i1] * sg) * (u_acc[1][i1] * su)) : 0.0f;

            float bmax = fmaxf(fmaxf(fabsf(sw0), fabsf(sw1)), fmaxf(fabsf(sw2), fabsf(sw3)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
            const uint8_t sc_u8 = live_r ? f32_to_fp8_e4m3_sm120(bmax * V26_INV_6) : 0u;
            const float sc_f = live_r ? fp8x2_to_f2((uint16_t)sc_u8).x : 0.0f;
            const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            const uint8_t b0 = live_r ? encode_e2m1x2_hw_sm120(sw0 * inv_sc, sw1 * inv_sc) : 0u;
            const uint8_t b1 = live_r ? encode_e2m1x2_hw_sm120(sw2 * inv_sc, sw3 * inv_sc) : 0u;
            const uint32_t both = uint32_t(b0) | (uint32_t(b1) << 8);
            const uint32_t pair = both | (__shfl_xor_sync(0xffffffffu, both, 1) << 16);
            const uint32_t other = __shfl_xor_sync(0xffffffffu, pair, 2);
            const uint32_t w0 = __byte_perm(pair, other, 0x6420);
            const uint32_t w1 = __byte_perm(pair, other, 0x7531);
            if (live_r && t == 0) {
                const size_t dst_pk = (size_t)ts * 256 + (size_t)blk_idx * 8;
                *reinterpret_cast<uint2*>(mid_packed + dst_pk) = make_uint2(w0, w1);
                mid_scales[(size_t)ts * 32 + blk_idx] = sc_u8;
#if defined(QWEN4_PRO6000_SM120A)
                if (blk_idx == 0) mid_gs[ts] = 1.0f;
#endif
            }
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 6) void moe_w4a4_tma_down_reduce_m16_v34_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ tile_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ mid_packed,
    const uint8_t* __restrict__ mid_scales,
    const float* __restrict__ mid_gs,
    float* __restrict__ block_out
)
{
    __shared__ __align__(128) uint8_t s_a[2][16][64];
    __shared__ __align__(128) uint8_t s_w[2][64][64];
#if defined(QWEN4_PRO6000_SM120A)
    __shared__ __align__(16) uint8_t s_asc[4][16][8];
    __shared__ __align__(16) uint8_t s_wsc[4][64][8];
#else
    __shared__ __align__(16) uint8_t s_asc[2][16][8];
    __shared__ __align__(16) uint8_t s_wsc[2][64][8];
#endif
    __shared__ __align__(16) int32_t s_tok[16];
    __shared__ __align__(16) int32_t s_ts[16];
    __shared__ __align__(16) float s_scale[16];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wr0 = tid >> 2;
    const int wc = (tid & 3) << 4;
    const int sw_wc0 = v26_swz64(wr0, wc);
    const int sw_wc1 = v26_swz64(wr0 + 32, wc);

    const int total_tiles = tile_offsets[256];
    const int total_work = total_tiles * 32;

    for (int work = (int)blockIdx.x; work < total_work; work += (int)gridDim.x) {
        const int tile_id = work >> 5;
        const int nb = work & 31;
        const int n_base = nb << 6;
        const int2 tile = moe_m16_tile(tile_offsets, tile_id);
        const int e = tile.x;
        const int e_cnt = expert_counts[e];
        const int e_off = expert_offsets[e];
        const int row0 = tile.y * 16;
        const int tile_m = min(16, e_cnt - row0);
        if (tile_m <= 0) continue;

        const float d_ts = down_ts[e];
        const size_t w0_row_off = ((size_t)e * 2048 + n_base + wr0) * 256 + wc;
        const size_t w1_row_off = ((size_t)e * 2048 + n_base + wr0 + 32) * 256 + wc;
        auto stage_weight = [&](int kt) {
            const int st = kt & 1;
            const size_t k = (size_t)kt * 64;
            auto copy_w = [&](void* dst, const uint8_t* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1210)
                *reinterpret_cast<uint4*>(dst) = ld_l2_normal_u4_sm120(reinterpret_cast<const uint4*>(src));
#elif defined(QWEN4_L2_96MB_STREAM_EXPERTS)
                if (e_cnt > 16) {
                    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                        :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
                } else {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                        :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
                }
#else
                asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
                    :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
#endif
            };
            copy_w(&s_w[st][wr0][sw_wc0], down_u8 + w0_row_off + k);
            copy_w(&s_w[st][wr0 + 32][sw_wc1], down_u8 + w1_row_off + k);
        };
#if defined(QWEN4_PRO6000_SM120A)
        stage_weight(0);
#endif

        if (tid < 16) {
            const bool valid = (tid < tile_m);
            const int ts = valid ? sorted_tok_slot[e_off + row0 + tid] : -1;
            s_ts[tid] = ts;
            s_tok[tid] = valid ? (ts >> 3) : -1;
            s_scale[tid] = valid ? (d_ts * topk_weights[ts]) : 0.0f;
        }
        __syncthreads();

        float acc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;
        }

#if defined(QWEN4_PRO6000_SM120A)
        const size_t sc_row_off = ((size_t)e * 2048 + n_base + wr0) * 32;
#else
        const size_t sc_row_off = (tid < 64) ? (((size_t)e * 2048 + n_base + tid) * 32) : 0u;
#endif
        const bool load_a = (tid < 64) && (wr0 < tile_m);
        const int ts_a = load_a ? s_ts[wr0] : -1;
        const size_t a_row_off = (ts_a >= 0) ? ((size_t)ts_a * 256 + wc) : 0u;
#if defined(QWEN4_PRO6000_SM120A)
        const size_t asc_row_off = ts_a >= 0 ? (size_t)ts_a * 32 : 0u;
#else
        const bool load_asc = (tid < 16) && (tid < tile_m);
        const int ts_asc = load_asc ? s_ts[tid] : -1;
        const size_t asc_row_off = (ts_asc >= 0) ? ((size_t)ts_asc * 32) : 0u;
#endif

        auto stage_tile = [&](int kt) {
            const int st = kt & 1;
            const size_t k = (size_t)kt * 64;
#if !defined(QWEN4_PRO6000_SM120A)
            const size_t sc = (size_t)kt * 8;
#endif
#if defined(QWEN4_PRO6000_SM120A)
            if (kt != 0)
#endif
            stage_weight(kt);
            if (tid < 64) {
                v9p_cp_async_ca_16(&s_a[st][wr0][sw_wc0], mid_packed + a_row_off + k, (ts_a >= 0) ? 16 : 0);
            }
#if defined(QWEN4_PRO6000_SM120A)
            if (kt == 0) {
                const int wr = wr0 ^ (t << 2);
                cp_async_8_zfill_v26(&s_wsc[t][wr][0], down_sc + sc_row_off + t * 8, 8);
                cp_async_8_zfill_v26(&s_wsc[t][wr + 32][0], down_sc + sc_row_off + 1024 + t * 8, 8);
                if (tid < 64) {
                    cp_async_8_zfill_v26(&s_asc[t][wr][0], mid_scales + asc_row_off + t * 8, ts_a >= 0 ? 8 : 0);
                }
            }
#else
            if (tid < 64) {
                cp_async_8_zfill_v26(&s_wsc[st][tid][0], down_sc + sc_row_off + sc, 8);
            }
            if (tid < 16) {
                cp_async_8_zfill_v26(&s_asc[st][tid][0], mid_scales + asc_row_off + sc, (ts_asc >= 0) ? 8 : 0);
            }
#endif
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        stage_tile(0);
#if defined(QWEN4_PRO6000_SM120A)
        #pragma unroll 4
#else
        #pragma unroll 1
#endif
        for (int kt = 0; kt < 4; ++kt) {
            const int st = kt & 1;
            if (kt < 3) {
                stage_tile(kt + 1);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

#if defined(QWEN4_PRO6000_SM120A)
            const int sc_stage = kt;
            const int sc_mask = (kt & 3) << 2;
#else
            const int sc_stage = st;
            constexpr int sc_mask = 0;
#endif
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int so = ks << 2;
#if defined(QWEN4_PRO6000_SM120A)
                const int mr = lane & 15;
                const int mc = (ks << 5) + (lane & 16);
                uint32_t af0, af1, af2, af3;
                ldmatrix_m8n8_x4_bf16_v36(&s_a[st][mr][v26_swz64(mr, mc)], af0, af1, af2, af3);
                const int wr = (warp << 4) + ((lane & 16) >> 1) + (lane & 7);
                const int col = v26_swz64(wr, (ks << 5) + ((lane & 8) << 1));
                uint32_t bf[2][2];
                ldmatrix_m8n8_x4_bf16_v36(&s_w[st][wr][col], bf[0][0], bf[0][1], bf[1][0], bf[1][1]);
#else
                const int bo = (ks << 5) + (t << 2);
                const uint32_t af0 = lds_b32_v26(&s_a[st][g][v26_swz64(g, bo)]);
                const uint32_t af1 = lds_b32_v26(&s_a[st][g + 8][v26_swz64(g + 8, bo)]);
                const uint32_t af2 = lds_b32_v26(&s_a[st][g][v26_swz64(g, bo + 16)]);
                const uint32_t af3 = lds_b32_v26(&s_a[st][g + 8][v26_swz64(g + 8, bo + 16)]);
#endif
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_asc[sc_stage][(g + ((t & 1) << 3)) ^ sc_mask][so]);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n = (warp << 4) + (nt << 3) + g;
#if defined(QWEN4_PRO6000_SM120A)
                    const uint32_t b0 = bf[nt][0];
                    const uint32_t b1 = bf[nt][1];
#else
                    const uint32_t b0 = lds_b32_v26(&s_w[st][n][v26_swz64(n, bo)]);
                    const uint32_t b1 = lds_b32_v26(&s_w[st][n][v26_swz64(n, bo + 16)]);
#endif
                    const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_wsc[sc_stage][n ^ sc_mask][so]);
                    mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, b0, b1, sfa, sfb, acc[nt]);
                }
            }
            __syncthreads();
        }

        const int r_lo = g;
        const int r_hi = g + 8;
        const int tok_lo = s_tok[r_lo];
        const int tok_hi = s_tok[r_hi];
        const float sc_lo = s_scale[r_lo];
        const float sc_hi = s_scale[r_hi];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n_base + (warp << 4) + (nt << 3) + (t << 1);
            if (tok_lo >= 0) {
                float* dst_lo = &block_out[(size_t)tok_lo * 2048 + col0];
                const float v0 = acc[nt][0] * sc_lo;
                const float v1 = acc[nt][1] * sc_lo;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(dst_lo), "f"(v0), "f"(v1) : "memory");
#else
                atomicAdd(dst_lo, v0);
                atomicAdd(dst_lo + 1, v1);
#endif
            }
            if (tok_hi >= 0) {
                float* dst_hi = &block_out[(size_t)tok_hi * 2048 + col0];
                const float v2 = acc[nt][2] * sc_hi;
                const float v3 = acc[nt][3] * sc_hi;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(dst_hi), "f"(v2), "f"(v3) : "memory");
#else
                atomicAdd(dst_hi, v2);
                atomicAdd(dst_hi + 1, v3);
#endif
            }
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_shared_gu_swiglu_w4a4_v36_sm120(
    const uint8_t* __restrict__ wg_u8,
    const uint8_t* __restrict__ wg_sc,
    float gate_alpha,
    const uint8_t* __restrict__ wu_u8,
    const uint8_t* __restrict__ wu_sc,
    float up_alpha,
    const uint8_t* __restrict__ x_packed,
    const uint8_t* __restrict__ x_scales_128x4,
    float* __restrict__ y_f32,
    int N,
    int K,
    int B
) {
    __shared__ __align__(128) uint8_t s_a[4][2][16][64];
    __shared__ __align__(128) uint8_t s_wg[4][2][8][64];
    __shared__ __align__(128) uint8_t s_wu[4][2][8][64];
    __shared__ __align__(16) uint8_t s_asc[4][2][16][8];
    __shared__ __align__(16) uint8_t s_wsg[4][2][8][8];
    __shared__ __align__(16) uint8_t s_wsu[4][2][8][8];
    __shared__ __align__(16) float s_red[2][4][32][4];

    pdl_wait_primary();

    const int n0 = (int)blockIdx.x << 3;
    const int m0 = (int)blockIdx.y << 4;
    if (n0 >= N || m0 >= B) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c = t << 4;

    const int k_bytes = K >> 1;
    const int k_sc = K >> 4;
    const int k_tiles_64 = K >> 6;
    const int num_k128 = K >> 7;
    const int gn_w = n0 + g;
    const int gn_sc = n0 + lane;
    const int gr_sc = m0 + lane;
    const size_t xsc_row_base = (lane < 16 && gr_sc < B)
        ? (((size_t)(gr_sc >> 7) * (size_t)k_tiles_64) * 512
            + (size_t)(gr_sc & 31) * 16
            + (size_t)((gr_sc & 127) >> 5) * 4)
        : 0u;

    auto stage_tile = [&](int kt, int st) {
        const size_t kb = (size_t)(kt << 6);
        const size_t ks_off = (size_t)(kt << 3);
        const size_t tk0 = (size_t)(kt << 1);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = (p << 3) + g;
            const int gr = m0 + r;
            const bool ok_a = (gr < B);
            cp_async_cg_16b_l2_256b_zero_sm120a(
                &s_a[warp][st][r][v26_swz64(r, c)],
                ok_a ? (x_packed + (size_t)gr * (size_t)k_bytes + kb + (size_t)c) : x_packed,
                ok_a
            );
        }
        if (lane < 16) {
            uint32_t sc0 = 0u, sc1 = 0u;
            if (gr_sc < B) {
                sc0 = *reinterpret_cast<const uint32_t*>(x_scales_128x4 + xsc_row_base + tk0 * 512u);
                sc1 = *reinterpret_cast<const uint32_t*>(x_scales_128x4 + xsc_row_base + (tk0 + 1u) * 512u);
            }
            *reinterpret_cast<uint32_t*>(&s_asc[warp][st][lane][0]) = sc0;
            *reinterpret_cast<uint32_t*>(&s_asc[warp][st][lane][4]) = sc1;
        }
        {
            const bool ok_w = (gn_w < N);
            const size_t w_off = ok_w ? ((size_t)gn_w * (size_t)k_bytes + kb + (size_t)c) : 0u;
            const int sw = v26_swz64(g, c);
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_wg[warp][st][g][sw], wg_u8 + w_off, ok_w);
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_wu[warp][st][g][sw], wu_u8 + w_off, ok_w);
        }
        if (lane < 8) {
            const bool ok_ws = (gn_sc < N);
            const size_t ws_off = ok_ws ? ((size_t)gn_sc * (size_t)k_sc + ks_off) : 0u;
            cp_async_8_zfill_v26(&s_wsg[warp][st][lane][0], wg_sc + ws_off, ok_ws ? 8u : 0u);
            cp_async_8_zfill_v26(&s_wsu[warp][st][lane][0], wu_sc + ws_off, ok_ws ? 8u : 0u);
        }
    };

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    if (warp < num_k128) {
        stage_tile(warp, 0);
        v9p_cp_async_commit();
    }

    int stage = 0;
    #pragma unroll 1
    for (int kt = warp; kt < num_k128; kt += 4) {
        const bool has_next = (kt + 4 < num_k128);
        if (has_next) {
            stage_tile(kt + 4, stage ^ 1);
            v9p_cp_async_commit();
            v9p_cp_async_wait<1>();
        } else {
            v9p_cp_async_wait<0>();
        }
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int bo = (ks << 5) + (t << 2);
            const int so = ks << 2;
            const uint32_t af0 = lds_b32_v26(&s_a[warp][stage][g][v26_swz64(g, bo)]);
            const uint32_t af1 = lds_b32_v26(&s_a[warp][stage][g + 8][v26_swz64(g + 8, bo)]);
            const uint32_t af2 = lds_b32_v26(&s_a[warp][stage][g][v26_swz64(g, bo + 16)]);
            const uint32_t af3 = lds_b32_v26(&s_a[warp][stage][g + 8][v26_swz64(g + 8, bo + 16)]);
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_asc[warp][stage][g + ((t & 1) << 3)][so]);
            const int sw0 = v26_swz64(g, bo);
            const int sw1 = v26_swz64(g, bo + 16);
            const uint32_t bg0 = lds_b32_v26(&s_wg[warp][stage][g][sw0]);
            const uint32_t bg1 = lds_b32_v26(&s_wg[warp][stage][g][sw1]);
            const uint32_t sfg = *reinterpret_cast<const uint32_t*>(&s_wsg[warp][stage][g][so]);
            const uint32_t bu0 = lds_b32_v26(&s_wu[warp][stage][g][sw0]);
            const uint32_t bu1 = lds_b32_v26(&s_wu[warp][stage][g][sw1]);
            const uint32_t sfu = *reinterpret_cast<const uint32_t*>(&s_wsu[warp][stage][g][so]);
            mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, bg0, bg1, sfa, sfg, acc_g);
            mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, bu0, bu1, sfa, sfu, acc_u);
        }
        __syncwarp();
        stage ^= 1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_red[0][warp][lane][i] = acc_g[i];
        s_red[1][warp][lane][i] = acc_u[i];
    }
    __syncthreads();

    if (warp == 0) {
        float yv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float gv = (s_red[0][0][lane][i] + s_red[0][1][lane][i] + s_red[0][2][lane][i] + s_red[0][3][lane][i]) * gate_alpha;
            const float uv = (s_red[1][0][lane][i] + s_red[1][1][lane][i] + s_red[1][2][lane][i] + s_red[1][3][lane][i]) * up_alpha;
            yv[i] = silu_f(gv) * uv;
        }
        const int r_lo = m0 + g;
        const int r_hi = r_lo + 8;
        const int c0 = n0 + (t << 1);
        if (r_lo < B) {
            if (c0 < N) y_f32[(size_t)r_lo * (size_t)N + c0] = yv[0];
            if (c0 + 1 < N) y_f32[(size_t)r_lo * (size_t)N + c0 + 1] = yv[1];
        }
        if (r_hi < B) {
            if (c0 < N) y_f32[(size_t)r_hi * (size_t)N + c0] = yv[2];
            if (c0 + 1 < N) y_f32[(size_t)r_hi * (size_t)N + c0 + 1] = yv[3];
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 4) void shared_down_w4a4_gated_v36_sm120(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    float tensor_scale,
    const float* __restrict__ X,
    const float* __restrict__ sh_gate_scalar,
    float* __restrict__ Y,
    int M,
    int N,
    int K
) {
    __shared__ __align__(128) uint8_t s_a[4][16][64];
    __shared__ __align__(128) uint8_t s_w[4][8][64];
    __shared__ __align__(16) uint8_t s_asc[4][16][8];
    __shared__ __align__(16) uint8_t s_wsc[4][8][8];
    __shared__ __align__(16) float s_rgs[4][16];
    __shared__ __align__(16) float s_red[4][32][4];

    pdl_wait_primary();

    const int n0 = (int)blockIdx.x << 3;
    const int m0 = (int)blockIdx.y << 4;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 127) != 0 || (N & 7) != 0) {
        pdl_launch_dependents();
        return;
    }

    const int m_tiles = (gridDim.y == 1u) ? min(4, (M + 15) >> 4) : 1;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c = t << 4;
    const int q_r0 = lane >> 3;
    const int q_blk = lane & 7;

    const int k_bytes = K >> 1;
    const int k_sc = K >> 4;
    const int num_k128 = K >> 7;
    const int gn_w = n0 + g;
    const int gn_sc = n0 + lane;

    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    uint4 p_w = make_uint4(0u, 0u, 0u, 0u);
    uint2 p_wsc = make_uint2(0u, 0u);
    if (warp < num_k128) {
        const size_t kb0 = (size_t)(warp << 6);
        const size_t ks0 = (size_t)(warp << 3);
        const uint4* wp = reinterpret_cast<const uint4*>(w_packed + (size_t)gn_w * (size_t)k_bytes + kb0 + (size_t)c);
#ifdef QWEN4_WIDE_L2_SM120A
        p_w = (gn_w < N) ? ld_l2_256b_u4_sm120(wp) : make_uint4(0u, 0u, 0u, 0u);
#else
        p_w = (gn_w < N) ? __ldg(wp) : make_uint4(0u, 0u, 0u, 0u);
#endif
        if (lane < 8) {
            p_wsc = (gn_sc < N)
                ? *reinterpret_cast<const uint2*>(w_scales + (size_t)gn_sc * (size_t)k_sc + ks0)
                : make_uint2(0u, 0u);
        }
    }

    #pragma unroll 1
    for (int kt = warp; kt < num_k128; kt += 4) {
        *reinterpret_cast<uint4*>(&s_w[warp][g][v26_swz64(g, c)]) = p_w;
        if (lane < 8) {
            *reinterpret_cast<uint2*>(&s_wsc[warp][lane][0]) = p_wsc;
        }
        __syncwarp();

        if (kt + 4 < num_k128) {
            const int nkt = kt + 4;
            const size_t nkb = (size_t)(nkt << 6);
            const size_t nks = (size_t)(nkt << 3);
            const uint4* nwp = reinterpret_cast<const uint4*>(w_packed + (size_t)gn_w * (size_t)k_bytes + nkb + (size_t)c);
#ifdef QWEN4_WIDE_L2_SM120A
            p_w = (gn_w < N) ? ld_l2_256b_u4_sm120(nwp) : make_uint4(0u, 0u, 0u, 0u);
#else
            p_w = (gn_w < N) ? __ldg(nwp) : make_uint4(0u, 0u, 0u, 0u);
#endif
            if (lane < 8) {
                p_wsc = (gn_sc < N)
                    ? *reinterpret_cast<const uint2*>(w_scales + (size_t)gn_sc * (size_t)k_sc + nks)
                    : make_uint2(0u, 0u);
            }
        }

        uint32_t b0_reg[2], b1_reg[2], sfb_reg[2];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int bo = (ks << 5) + (t << 2);
            const int so = ks << 2;
            b0_reg[ks] = lds_b32_v26(&s_w[warp][g][v26_swz64(g, bo)]);
            b1_reg[ks] = lds_b32_v26(&s_w[warp][g][v26_swz64(g, bo + 16)]);
            sfb_reg[ks] = *reinterpret_cast<const uint32_t*>(&s_wsc[warp][g][so]);
        }

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt >= m_tiles) break;
            const int m_base = m0 + (mt << 4);
            #pragma unroll
            for (int rp = 0; rp < 4; ++rp) {
                const int r = (rp << 2) + q_r0;
                const int gr = m_base + r;
                float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 f2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 f3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float bmax = 0.0f;
                if (gr < M) {
                    const float4* xp = reinterpret_cast<const float4*>(
                        X + (size_t)gr * (size_t)K + (size_t)(kt << 7) + (size_t)(q_blk << 4)
                    );
                    f0 = xp[0];
                    f1 = xp[1];
                    f2 = xp[2];
                    f3 = xp[3];
                    bmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
                    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
                    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
                    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
                }
                float rmax = bmax;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                if (gr < M) {
                    const float g_row = (rmax > 2688.0f) ? __fmul_rn(rmax, V26_NVFP4_INV_GS) : 1.0f;
                    const float inv_g = (g_row > 1.0f) ? __frcp_rn(g_row) : 1.0f;
                    const uint8_t sc = f32_to_fp8_e4m3_sm120(__fmul_rn(__fmul_rn(bmax, V26_INV_6), inv_g));
                    const float eff = __fmul_rn(fp8x2_to_f2((uint16_t)sc).x, g_row);
                    const float inv_eff = (eff > 1e-30f) ? __frcp_rn(eff) : 0.0f;
                    const uint32_t lo =
                        (uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f0.x, inv_eff), __fmul_rn(f0.y, inv_eff))
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f0.z, inv_eff), __fmul_rn(f0.w, inv_eff)) << 8)
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f1.x, inv_eff), __fmul_rn(f1.y, inv_eff)) << 16)
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f1.z, inv_eff), __fmul_rn(f1.w, inv_eff)) << 24);
                    const uint32_t hi =
                        (uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f2.x, inv_eff), __fmul_rn(f2.y, inv_eff))
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f2.z, inv_eff), __fmul_rn(f2.w, inv_eff)) << 8)
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f3.x, inv_eff), __fmul_rn(f3.y, inv_eff)) << 16)
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f3.z, inv_eff), __fmul_rn(f3.w, inv_eff)) << 24);
                    *reinterpret_cast<uint2*>(&s_a[warp][r][v26_swz64(r, q_blk << 3)]) = make_uint2(lo, hi);
                    s_asc[warp][r][q_blk] = sc;
                    if (q_blk == 0) s_rgs[warp][r] = g_row;
                } else {
                    *reinterpret_cast<uint2*>(&s_a[warp][r][v26_swz64(r, q_blk << 3)]) = make_uint2(0u, 0u);
                    s_asc[warp][r][q_blk] = 0u;
                    if (q_blk == 0) s_rgs[warp][r] = 0.0f;
                }
            }
            __syncwarp();

            float m_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bo = (ks << 5) + (t << 2);
                const int so = ks << 2;
                const uint32_t af0 = lds_b32_v26(&s_a[warp][g][v26_swz64(g, bo)]);
                const uint32_t af1 = lds_b32_v26(&s_a[warp][g + 8][v26_swz64(g + 8, bo)]);
                const uint32_t af2 = lds_b32_v26(&s_a[warp][g][v26_swz64(g, bo + 16)]);
                const uint32_t af3 = lds_b32_v26(&s_a[warp][g + 8][v26_swz64(g + 8, bo + 16)]);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_asc[warp][g + ((t & 1) << 3)][so]);
                mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, b0_reg[ks], b1_reg[ks], sfa, sfb_reg[ks], m_acc);
            }
            const float gs_lo = s_rgs[warp][g];
            const float gs_hi = s_rgs[warp][g + 8];
            acc[mt][0] += m_acc[0] * gs_lo;
            acc[mt][1] += m_acc[1] * gs_lo;
            acc[mt][2] += m_acc[2] * gs_hi;
            acc[mt][3] += m_acc[3] * gs_hi;
            __syncwarp();
        }
    }

    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt >= m_tiles) break;
        s_red[warp][lane][0] = acc[mt][0];
        s_red[warp][lane][1] = acc[mt][1];
        s_red[warp][lane][2] = acc[mt][2];
        s_red[warp][lane][3] = acc[mt][3];
        __syncthreads();

        if (warp == 0) {
            const int r_lo = m0 + (mt << 4) + g;
            const int r_hi = r_lo + 8;
            const int c0 = n0 + (t << 1);
            const float sc_lo = (r_lo < M)
                ? (tensor_scale * ((sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[r_lo]) : 1.0f))
                : 0.0f;
            const float sc_hi = (r_hi < M)
                ? (tensor_scale * ((sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[r_hi]) : 1.0f))
                : 0.0f;
            if (r_lo < M && c0 < N) {
                const float d0 = (s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0]) * sc_lo;
                const float d1 = (s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1]) * sc_lo;
                *reinterpret_cast<float2*>(Y + (size_t)r_lo * (size_t)N + c0) = make_float2(d0, d1);
            }
            if (r_hi < M && c0 < N) {
                const float d2 = (s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2]) * sc_hi;
                const float d3 = (s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3]) * sc_hi;
                *reinterpret_cast<float2*>(Y + (size_t)r_hi * (size_t)N + c0) = make_float2(d2, d3);
            }
        }
        if (mt + 1 < m_tiles) {
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}
