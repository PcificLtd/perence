__device__ __forceinline__ float4 gdn_replay_read(const __nv_bfloat16* x) {
    const uint2 data = *reinterpret_cast<const uint2*>(x);
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&data);
    const float2 lo = __bfloat1622float2(pairs[0]);
    const float2 hi = __bfloat1622float2(pairs[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void gdn_replay_store(__nv_bfloat16* ptr, float4 x) {
    uint2 data;
    __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&data);
    pairs[0] = __floats2bfloat162_rn(x.x, x.y);
    pairs[1] = __floats2bfloat162_rn(x.z, x.w);
    *reinterpret_cast<uint2*>(ptr) = data;
}

__device__ __forceinline__ float4 gdn_replay_scale(float4 a, float s) {
    return make_float4(a.x*s, a.y*s, a.z*s, a.w*s);
}

__device__ __forceinline__ float4 gdn_replay_muladd(float4 a, float s, float4 b) {
    return make_float4(fmaf(a.x,s,b.x), fmaf(a.y,s,b.y), fmaf(a.z,s,b.z), fmaf(a.w,s,b.w));
}

__device__ __forceinline__ float4 gdn_replay_sum(float4 a, float4 b) {
    return make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
}

__device__ __forceinline__ float4 gdn_replay_delta(float4 v, float4 p, float beta) {
    return make_float4((v.x-p.x)*beta,(v.y-p.y)*beta,(v.z-p.z)*beta,(v.w-p.w)*beta);
}

__device__ __forceinline__ float4 gdn_replay_fold(float4 a[][32], int i) {
    return gdn_replay_sum(gdn_replay_sum(gdn_replay_sum(a[0][i],a[1][i]),gdn_replay_sum(a[2][i],a[3][i])),
                   gdn_replay_sum(gdn_replay_sum(a[4][i],a[5][i]),gdn_replay_sum(a[6][i],a[7][i])));
}

extern "C" __global__ __launch_bounds__(256, 1)
void gdn_verify_deferred_replay_pro6000_sm120a(
    const float* __restrict__ qkv_post_conv,
    const float* __restrict__ a_proj,
    const float* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* const* __restrict__ ssm_in_ptrs,
    __nv_bfloat16* const* __restrict__ ssm_out_ptrs,
    const __nv_bfloat16* const* __restrict__ prev_replay_kv_ptrs,
    const float* const* __restrict__ prev_replay_gb_ptrs,
    const int32_t* __restrict__ prev_adv,
    __nv_bfloat16* const* __restrict__ replay_kv_out_ptrs,
    float* const* __restrict__ replay_gb_out_ptrs,
    const float* __restrict__ z_buf,
    const __nv_bfloat16* __restrict__ norm_w,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    uint32_t* __restrict__ head_done,
    int C,
    int K,
    int max_log_steps
) {
    const int vh = blockIdx.x;
    const int c = blockIdx.z;
    if (vh >= 32 || c >= C || K < 1 || K > V25_MAX_K) return;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = lane * 4;
    __shared__ float q[128], key[128], sq[4], sk[4];
    __shared__ float4 pred[8][32];
    __shared__ float4 proj[8][32];
    __shared__ float sy[V25_MAX_K][128], ss[V25_MAX_K][4];
    pdl_wait_primary();
    const int prev = (prev_adv && prev_replay_kv_ptrs && prev_replay_gb_ptrs)
        ? min(max(prev_adv[c],0),max_log_steps) : 0;
    const __nv_bfloat16* kv = prev ? prev_replay_kv_ptrs[c] : nullptr;
    const float* gb = prev ? prev_replay_gb_ptrs[c] : nullptr;
    __nv_bfloat16* head = ssm_in_ptrs[c] + vh * 16384 + warp * 128 + col;
    float4 state[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) state[r] = gdn_replay_read(head + r * 1024);
    if (prev && kv && gb) {
        for (int step = 0; step < prev; ++step) {
            const __nv_bfloat16* row = kv + step * 6144;
            const float decay = gb[step * 64 + vh];
            const float beta = gb[step * 64 + vh + 32];
            const float4 v = gdn_replay_read(row + (16+vh) * 128 + col);
            if (tid < 128) key[tid] = __bfloat162float(row[kh * 128 + tid]);
            __syncthreads();
            float4 pv = {};
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                state[r] = gdn_replay_scale(state[r],decay);
                pv = gdn_replay_muladd(state[r],key[warp+8*r],pv);
            }
            pred[warp][lane] = pv;
            __syncthreads();
            const float4 delta = gdn_replay_delta(v,gdn_replay_fold(pred,lane),beta);
            #pragma unroll
            for (int r = 0; r < 16; ++r) state[r] = gdn_replay_muladd(delta,key[warp+8*r],state[r]);
            __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float4 t = state[r];
            gdn_replay_store(head + r*1024,t);
            state[r] = make_float4(__bfloat162float(__float2bfloat16(t.x)), __bfloat162float(__float2bfloat16(t.y)),
                                   __bfloat162float(__float2bfloat16(t.z)), __bfloat162float(__float2bfloat16(t.w)));
        }
    }
    __nv_bfloat16* log_kv = replay_kv_out_ptrs[c];
    float* log_gb = replay_gb_out_ptrs[c];
    const float a_exp = -__expf(__bfloat162float(a_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    for (int step = 0; step < K; ++step) {
        const int row = c*K + step;
        const float* x = qkv_post_conv + row * 8192;
        const float4 v = *reinterpret_cast<const float4*>(x + (32+vh)*128+col);
        const float a_in = a_proj[row*32+vh]+dt_b;
        const float sp = a_in > 20.0f ? a_in : __logf(1.0f + __expf(a_in));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[row*32+vh]);
        if (tid < 128) {
            const float qr = x[kh*128+tid];
            const float kr = x[(16+kh)*128+tid];
            q[tid] = qr;
            key[tid] = kr;
            const float a = warp_reduce_sum(qr*qr);
            const float b = warp_reduce_sum(kr*kr);
            if (!lane) { sq[warp] = a; sk[warp] = b; }
        }
        __syncthreads();
        if (tid < 128) {
            const float qi = rsqrtf(sq[0] + sq[1] + sq[2] + sq[3] + 1e-6f) * rsqrtf(128.0f);
            const float ki = rsqrtf(sk[0] + sk[1] + sk[2] + sk[3] + 1e-6f);
            q[tid] *= qi;
            key[tid] *= ki;
            if (step < max_log_steps && log_kv) {
                if (!(vh & 1)) log_kv[step*6144+kh*128+tid] = __float2bfloat16(key[tid]);
                log_kv[step*6144+(16+vh)*128+tid] = __float2bfloat16(x[(32+vh)*128+tid]);
            }
            if (!tid && step < max_log_steps && log_gb) {
                log_gb[step*64+vh] = decay;
                log_gb[step*64+32+vh] = beta;
            }
        }
        __syncthreads();
        float4 pv = {};
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            state[r] = gdn_replay_scale(state[r],decay);
            pv = gdn_replay_muladd(state[r],key[warp+8*r],pv);
        }
        pred[warp][lane] = pv;
        __syncthreads();
        const float4 delta = gdn_replay_delta(v,gdn_replay_fold(pred,lane),beta);
        float4 y = {};
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            state[r] = gdn_replay_muladd(delta,key[warp+8*r],state[r]);
            y = gdn_replay_muladd(state[r],q[warp+8*r],y);
        }
        proj[warp][lane] = y;
        __syncthreads();
        if (tid < 128) {
            const float* all = reinterpret_cast<const float*>(proj);
            const float val = ((all[tid]+all[128+tid])+(all[256+tid]+all[384+tid])) +
                              ((all[512+tid]+all[640+tid])+(all[768+tid]+all[896+tid]));
            sy[step][tid] = val;
            const float psq = warp_reduce_sum(val*val);
            if (!lane) ss[step][warp] = psq;
        }
        __syncthreads();
    }
    if (ssm_out_ptrs) {
        __nv_bfloat16* target = ssm_out_ptrs[c] + vh * 16384 + warp * 128 + col;
        #pragma unroll
        for (int r = 0; r < 16; ++r) gdn_replay_store(target + r * 1024, state[r]);
    }
    for (int pos = tid; pos < K*128; pos += 256) {
        const int i = pos / 128, d = pos % 128;
        const float inv = rsqrtf(((ss[i][0]+ss[i][1]) + (ss[i][2]+ss[i][3])) * (1.0f/128.0f) + 1e-6f);
        const int idx = (c*K+i)*4096 + vh*128 + d;
        const float gated = (sy[i][d] * inv * __bfloat162float(norm_w[d])) * sigmoid_f(z_buf[idx]);
        if (out) out[idx] = gated;
        if (out_fp16) out_fp16[idx] = __float2half_rn(gated);
    }
    pdl_launch_dependents();
}
