#pragma once

__device__ __forceinline__ uint4 mg5090_ld_ef_u4(const void* p, uint64_t pol) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ void mg5090_mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, "
        "{%14}, {0, 0}, {%15}, {0, 0};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ void mg5090_mxf4_xpose4(uint4& v, int tid) {
    uint32_t r1 = __shfl_xor_sync(0xffffffffu, (tid & 1) ? v.x : v.y, 1);
    if (tid & 1) v.x = r1; else v.y = r1;
    uint32_t r2 = __shfl_xor_sync(0xffffffffu, (tid & 1) ? v.z : v.w, 1);
    if (tid & 1) v.z = r2; else v.w = r2;
    uint32_t r3 = __shfl_xor_sync(0xffffffffu, (tid & 2) ? v.x : v.z, 2);
    if (tid & 2) v.x = r3; else v.z = r3;
    uint32_t r4 = __shfl_xor_sync(0xffffffffu, (tid & 2) ? v.y : v.w, 2);
    if (tid & 2) v.y = r4; else v.w = r4;
}

__device__ __forceinline__ void mg5090_store_mxf4_pt_u2(
    uint8_t* __restrict__ act_pt,
    uint8_t* __restrict__ act_s_flat,
    int row,
    int k_dim,
    int g16,
    uint2 out_u2,
    uint8_t sb) {
    uint32_t* pt32 = reinterpret_cast<uint32_t*>(act_pt + (size_t)row * (k_dim >> 1));
    const int kw0 = g16 << 1;
    const int kw1 = kw0 | 1;
    pt32[(kw0 >> 4) * 16 + (kw0 & 3) * 4 + ((kw0 >> 2) & 3)] = out_u2.x;
    pt32[(kw1 >> 4) * 16 + (kw1 & 3) * 4 + ((kw1 >> 2) & 3)] = out_u2.y;
    act_s_flat[(size_t)row * (k_dim >> 4) + g16] = sb;
}

__device__ __forceinline__ void mg5090_store_mxf4_pt_u16_warp(
    uint8_t* __restrict__ act_pt,
    uint8_t* __restrict__ act_s_flat,
    int row,
    int k_dim,
    int gh,
    int lane,
    uint16_t pk,
    uint8_t sb) {
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, (uint32_t)pk, 1);
    if ((lane & 1) == 0) {
        const uint32_t w32 = (uint32_t)pk | (partner << 16);
        const int kw = gh * 16 + (lane >> 1);
        uint32_t* pt32 = reinterpret_cast<uint32_t*>(act_pt + (size_t)row * (k_dim >> 1));
        pt32[(kw >> 4) * 16 + (kw & 3) * 4 + ((kw >> 2) & 3)] = w32;
    }
    if ((lane & 3) == 0) {
        act_s_flat[(size_t)row * (k_dim >> 4) + gh * 8 + (lane >> 2)] = sb;
    }
}

template <int NT, int KW, int MINB, int HT>
__global__ __launch_bounds__((NT / 16) * KW * 32, MINB) void mg5090_mxf4_m_pt_kernel(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ ws,
    const uint8_t* __restrict__ x_pt,
    const uint8_t* __restrict__ xs,
    __nv_bfloat16* __restrict__ y,
    float alpha,
    int N,
    int K,
    int M) {
    pdl_wait_prior();
    constexpr int RW = NT / 16;
    const int wid = threadIdx.x >> 5;
    const int rw = wid / KW;
    const int kw = wid % KW;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int n_base = blockIdx.x * NT + rw * 16;
    if (n_base >= N) { pdl_launch_dependents(); return; }
    const int r0 = n_base + gid;
    const int r1 = n_base + gid + 8;
    const int k_half = K >> 1;
    const int k_sc = K >> 4;
    const int n_g = K >> 7;
    const int x_ru4 = k_half >> 4;
    const int xs_ru2 = k_sc >> 3;
    const int h_step_u4 = 8 * x_ru4;
    const int h_step_u2 = 8 * xs_ru2;
    const uint4* wp0_c = reinterpret_cast<const uint4*>(w + (size_t)r0 * k_half) + kw * 4 + tid;
    const uint4* wp1_c = reinterpret_cast<const uint4*>(w + (size_t)r1 * k_half) + kw * 4 + tid;
    const uint2* wsp_c = reinterpret_cast<const uint2*>(ws + (size_t)(n_base + gid + ((tid & 1) << 3)) * k_sc) + kw;
    const uint4* xp_c = reinterpret_cast<const uint4*>(x_pt + (size_t)gid * k_half) + kw * 4 + tid;
    const uint2* xsp_c = reinterpret_cast<const uint2*>(xs + (size_t)gid * k_sc) + kw;
    const int x_step_u4 = KW * 4;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(pol));

    float acc[HT][4];
    #pragma unroll
    for (int ht = 0; ht < HT; ++ht) {
        acc[ht][0] = 0.0f; acc[ht][1] = 0.0f; acc[ht][2] = 0.0f; acc[ht][3] = 0.0f;
    }

    if constexpr (HT <= 7) {
        if (kw < n_g) {
            uint4 wv0 = mg5090_ld_ef_u4(wp0_c, pol);
            uint4 wv1 = mg5090_ld_ef_u4(wp1_c, pol);
            uint2 sfa = __ldg(wsp_c);
            for (int g = kw; g < n_g; g += KW) {
                const int gn = g + KW;
                uint4 wv0_n, wv1_n;
                uint2 sfa_n;
                if (gn < n_g) {
                    wp0_c += x_step_u4;
                    wp1_c += x_step_u4;
                    wsp_c += KW;
                    wv0_n = mg5090_ld_ef_u4(wp0_c, pol);
                    wv1_n = mg5090_ld_ef_u4(wp1_c, pol);
                    sfa_n = __ldg(wsp_c);
                }
                mg5090_mxf4_xpose4(wv0, tid);
                mg5090_mxf4_xpose4(wv1, tid);
                #pragma unroll
                for (int ht = 0; ht < HT; ++ht) {
                    uint4 xv = xp_c[ht * h_step_u4];
                    uint2 sfb = xsp_c[ht * h_step_u2];
                    mg5090_mma_m16n8k64_nvfp4(acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3], wv0.x, wv1.x, wv0.y, wv1.y, xv.x, xv.y, sfa.x, sfb.x, acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3]);
                    mg5090_mma_m16n8k64_nvfp4(acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3], wv0.z, wv1.z, wv0.w, wv1.w, xv.z, xv.w, sfa.y, sfb.y, acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3]);
                }
                xp_c += x_step_u4;
                xsp_c += KW;
                if (gn < n_g) {
                    wv0 = wv0_n;
                    wv1 = wv1_n;
                    sfa = sfa_n;
                }
            }
        }
    } else {
        for (int g = kw; g < n_g; g += KW) {
            uint4 wv0 = mg5090_ld_ef_u4(wp0_c, pol);
            uint4 wv1 = mg5090_ld_ef_u4(wp1_c, pol);
            uint2 sfa = __ldg(wsp_c);
            mg5090_mxf4_xpose4(wv0, tid);
            mg5090_mxf4_xpose4(wv1, tid);
            #pragma unroll
            for (int ht = 0; ht < HT; ++ht) {
                uint4 xv = xp_c[ht * h_step_u4];
                uint2 sfb = xsp_c[ht * h_step_u2];
                mg5090_mma_m16n8k64_nvfp4(acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3], wv0.x, wv1.x, wv0.y, wv1.y, xv.x, xv.y, sfa.x, sfb.x, acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3]);
                mg5090_mma_m16n8k64_nvfp4(acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3], wv0.z, wv1.z, wv0.w, wv1.w, xv.z, xv.w, sfa.y, sfb.y, acc[ht][0], acc[ht][1], acc[ht][2], acc[ht][3]);
            }
            wp0_c += x_step_u4;
            wp1_c += x_step_u4;
            wsp_c += KW;
            xp_c += x_step_u4;
            xsp_c += KW;
        }
    }
    __shared__ float sm[RW][KW][16][8];
    #pragma unroll
    for (int ht = 0; ht < HT; ++ht) {
        sm[rw][kw][gid][tid * 2] = acc[ht][0];
        sm[rw][kw][gid][tid * 2 + 1] = acc[ht][1];
        sm[rw][kw][gid + 8][tid * 2] = acc[ht][2];
        sm[rw][kw][gid + 8][tid * 2 + 1] = acc[ht][3];
        __syncthreads();
        if (kw == 0) {
            const int row_h = ht * 8;
            for (int i = lane; i < 128; i += 32) {
                int rn = i >> 3, m = i & 7;
                if (row_h + m < M && n_base + rn < N) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < KW; ++k) s += sm[rw][k][rn][m];
                    y[(size_t)(row_h + m) * N + n_base + rn] = __float2bfloat16_rn(s * alpha);
                }
            }
        }
        if (ht + 1 < HT) __syncthreads();
    }
    pdl_launch_dependents();
}
