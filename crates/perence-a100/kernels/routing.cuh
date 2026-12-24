#pragma once
#include "primitives.cuh"
#include "target.cuh"

inline dim3 a100_route_grid(int m) {
    return dim3(m,m<=32?2:1);
}

__device__ __forceinline__ void best_eight(const float *logits,int *ids,float *scores,int t,int b) {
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
__device__ __forceinline__ void shared_gate(int b,int t,const float *x,const BF *w,float *raw,int8_t *q,float *scales) {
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
    float scale=q4::dense::peak_scale(q4::dense::block_peak(peak));
    if(t==0) scales[b]=scale;
    float inv=__frcp_rn(scale);
    #pragma unroll
    for(int j=0;j<8;j++) q[b*2048+t+j*256]=q4::dense::quant_byte(a[j],inv);
    if(t>=32) return;
    float total=warp_sum(t<8?sums[t]:0.f);
    if(!t) raw[b]=total;
}

__global__ void router(const float *__restrict__ logits,int *__restrict__ ids,float *__restrict__ scores,
                       const float *__restrict__ x,const BF *__restrict__ w,float *__restrict__ raw,
                       int8_t *__restrict__ q,float *__restrict__ scales) {
    int t=threadIdx.x,b=blockIdx.x;
    if(!blockIdx.y) shared_gate(b,t,x,w,raw,q,scales);
    if(t<32 && (blockIdx.y || gridDim.y==1)) best_eight(logits,ids,scores,t,b);
}

#ifdef PERENCE_HOPPER
namespace hopper {
__global__ void route_eight(const float *__restrict__ logits,float *__restrict__ scores,
                       const float *__restrict__ x,const BF *__restrict__ w,float *__restrict__ raw,
                       int8_t *__restrict__ q,float *__restrict__ scales,int *sorted,int4 *tiles,int m) {
    int t=threadIdx.x,b=blockIdx.x;
    if(b<m) return shared_gate(b,t,x,w,raw,q,scales);
    __shared__ int index[64],counts[256];
    __shared__ int2 prefixes[8];
    int lane=t%32,warp=t/32;
    counts[t]=0;
    __syncthreads();
    if(warp<m) {
        best_eight(logits,index,scores,lane,warp);
        if(lane<8) {
            int pos=warp*8+lane;
            int id=index[pos];
            atomicAdd(&counts[id],1);
        }
    }
    __syncthreads();
    int count=counts[t],offset=count;
    unsigned mask=__ballot_sync(0xffffffff,count>0);
    int group=__popc(mask&((1u<<lane)-1));
    #pragma unroll
    for(int i=1;i<32;i*=2) {
        int left=__shfl_up_sync(0xffffffff,offset,i);
        if(lane>=i) offset+=left;
    }
    if(lane==31) prefixes[warp]=make_int2(offset,__popc(mask));
    __syncthreads();
    #pragma unroll
    for(int i=0;i<7;i++) if(i<warp) {
        group+=prefixes[i].y;
        offset+=prefixes[i].x;
    }
    if(t==255)tiles[0]=make_int4(group+(count!=0),0,0,0);
    if(count) {
        offset-=count;
        counts[t]=offset;
        tiles[1+group]=make_int4(t,offset,count,0);
    }
    __syncthreads();
    if(t<m*8)sorted[atomicAdd(&counts[index[t]],1)]=t;
}

inline bool route_plan(cudaStream_t s,const float *logits,float *scores,const float *x,const BF *w,float *raw,
                       int8_t *q,float *scales,experts::Workspace ws) {
    if(ws.m<1 || ws.m>8) return false;
    route_eight<<<ws.m+1,256,0,s>>>(logits,scores,x,w,raw,q,scales,ws.sorted,ws.tiles,ws.m);
    return true;
}
}
#endif
