#pragma once
#include "primitives.cuh"
#include "linear.cuh"

inline dim3 a100_route_grid(int m) {
    return dim3(m,m<=32?2:1);
}

__global__ void router(const float *__restrict__ logits,int *__restrict__ ids,float *__restrict__ scores,
                       const float *__restrict__ x,const BF *__restrict__ w,float *__restrict__ raw,
                       int8_t *__restrict__ q,float *__restrict__ scales) {
    int t=threadIdx.x,b=blockIdx.x;
    if(!blockIdx.y) {
        __shared__ float sums[8];
        float shared=0,peak=0,a[8];
        #pragma unroll
        for(int j=0;j<8;j++){
            a[j]=x[b*2048+t+j*256];
            peak=fmaxf(peak,fabsf(a[j]));
            shared=fmaf(a[j],float(w[t+j*256]),shared);
        }
        shared=warp_sum(shared);
        if(t%32==0) sums[t/32]=shared;
        float scale=a100_dense::peak_scale(a100_dense::block_peak(peak));
        if(t==0) scales[b]=scale;
        float inv=__frcp_rn(scale);
        #pragma unroll
        for(int j=0;j<8;j++) q[b*2048+t+j*256]=a100_dense::quant_byte(a[j],inv);
        if(t>=32) return;
        float total=warp_sum(t<8?sums[t]:0.f);
        if(!t) raw[b]=total;
        if(gridDim.y>1) return;
    } else if(t>=32) return;
    unsigned keys[8];
    #pragma unroll
    for(int j=0;j<8;j++){
        float v=logits[b*256+t+j*32];
        unsigned bits=__float_as_uint(v);
        keys[j]=v==0?0x80000000u:(bits>>31?~bits:bits^0x80000000u);
    }
    float top=0.f;
    #pragma unroll
    for(int r=0;r<8;r++) {
        unsigned k=keys[0];
        int id=t;
        #pragma unroll
        for(int j=1;j<8;j++){
            id=keys[j]>k?t+j*32:id;
            k=max(k,keys[j]);
        }
        unsigned high=__reduce_max_sync(0xffffffff,k);
        int best=__reduce_min_sync(0xffffffff,k==high?id:256);
        if(t==r) {
            ids[b*8+r]=best;
            top=__uint_as_float(high>>31?high^0x80000000u:~high);
        }
        #pragma unroll
        for(int j=0;j<8;j++) if(t+32*j==best) keys[j]=0;
    }
    float highest=__shfl_sync(0xffffffff,top,0);
    float prob=t<8?__expf(top-highest):0.f;
    float sum=warp_sum(prob);
    if(t<8) scores[b*8+t]=prob/sum;
}
