#pragma once
#include "../kernels/block.cuh"

__global__ void hc_norm(const float *input,const BF *w,float *out) {
    const int j=blockIdx.x*2048+threadIdx.x, base=blockIdx.y*8192+j;
    __shared__ float partial[8];
    float x[8],sq=0;
    #pragma unroll
    for(int v=0;v<8;v++){
        x[v]=input[base+256*v];
        sq=fmaf(x[v],x[v],sq);
    }
    float inv=rsqrtf(block_total(sq,partial)/2048.f+1e-6f);
    #pragma unroll
    for(int v=0;v<8;v++) out[base+256*v]=x[v]*inv*(1.f+float(w[j+256*v]));
}

__global__ void hc_mix(const float *norm,const float *up,float *out) {
    int c=blockIdx.x*256+threadIdx.x, row=blockIdx.y;
    float value=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        int j=row*8192+i*2048+c;
        value=fmaf(norm[j],logistic(up[j]),value);
    }
    out[row*2048+c]=value*.25f;
}

__global__ void hc_silu(float *x) {
    int j=blockIdx.x*256+threadIdx.x;
    x[j]=swish(x[j]*.25f);
}

template<int B>
__global__ void bf_matvec(const float *x,const BF *w,float *y,int m,int n,int k) {
    int r=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if(r>=n) return;
    int b0=blockIdx.y*B;
    float sums[B]={};
    for(int col=lane*4;col<k;col+=128) {
        float4 a=unpack4(w+size_t(r)*k+col);
        #pragma unroll
        for(int j=0;j<B;j++) if(b0+j<m) {
            float4 u=load4(x+(b0+j)*k+col);
            float2 v=__bfloat1622float2(__floats2bfloat162_rn(u.x,u.y));
            float2 z=__bfloat1622float2(__floats2bfloat162_rn(u.z,u.w));
            sums[j]+=dot4(a,{v.x,v.y,z.x,z.y});
        }
    }
    #pragma unroll
    for(int j=0;j<B;j++){
        float a=warp_sum(sums[j]);
        if(lane==0 && b0+j<m) y[(b0+j)*n+r]=a;
    }
}
