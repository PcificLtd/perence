#pragma once
#include "primitives.cuh"

namespace hc80 {

__device__ __forceinline__ float sigmoid(float x) {
    float e,r;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(e) : "f"(x*-1.4426950408889634f));
    float den=1.f+e;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(den*.0625f));
    r*=.0625f;
    return fmaf(r,fmaf(-fminf(den,0x1.fffffep127f),r,1.f),r);
}

}

__device__ __forceinline__ float block_total(float a,float *temp) {
    int t=threadIdx.x;
    a=warp_sum(a);
    if(!(t%32)) temp[t/32]=a;
    __syncthreads();
    float v=warp_sum(t%32<8 ? temp[t%32] : 0.f);
    __syncthreads();
    return v;
}

__global__ void hc_add(float *x,const float *y,const float *inj) {
    int c=blockIdx.x*256+threadIdx.x,b=blockIdx.y;
    float v=y[b*2048+c];
    #pragma unroll
    for(int i=0;i<4;i++){
        int j=b*8192+i*2048+c;
        x[j]=fmaf(v,2.f*logistic(inj[b*4+i]*.25f),x[j]);
    }
}

__global__ void embeddings(const Row *rows,const BF *weight,const float *vision,float *x) {
    int c=blockIdx.x*256+threadIdx.x,b=blockIdx.y;
    Row r=rows[b];
    float v=r.vision<0?float(weight[size_t(r.token)*2048+c]):vision[size_t(r.vision)*2048+c];
    #pragma unroll
    for(int i=0;i<4;i++) x[b*8192+i*2048+c]=v;
}

__global__ void ple_gate(const float *input,const float *key,const float *value,const BF *q_norm,
                         const BF *k_norm,const BF *v_norm,float *normalized,float *temp) {
    __shared__ float partial[8];
    int col=blockIdx.x*2048+threadIdx.x, base=blockIdx.y*8192+col;
    float ssq=0,ssk=0,dot=0,ssv=0;
    float v[8];
    #pragma unroll
    for(int t=0;t<8;t++){
        int j=base+t*256,c=col+t*256;
        float q=input[j],k=key[j];
        v[t]=value[blockIdx.y*2048+threadIdx.x+256*t];
        ssq=fmaf(q,q,ssq);
        ssk=fmaf(k,k,ssk);
        dot=fmaf(q*(1.f+float(q_norm[c])),k*(1.f+float(k_norm[c])),dot);
        ssv=fmaf(v[t],v[t],ssv);
    }
    float qinv=rsqrtf(block_total(ssq,partial)/2048.f+1e-6f);
    float kinv=rsqrtf(block_total(ssk,partial)/2048.f+1e-6f);
    float a=block_total(dot,partial)*qinv*kinv*.02209708691207961f;
    float gate=logistic(a==0.f ? 0.f:copysignf(sqrtf(fmaxf(fabsf(a),1e-6f)),a));
    float vinv=rsqrtf(block_total(ssv,partial)*gate*gate/2048.f+1e-6f);
    #pragma unroll
    for(int t=0;t<8;t++){
        float f=v[t]*gate;
        normalized[base+t*256]=f*vinv*(1.f+float(v_norm[col+256*t]));
        temp[base+t*256]=f;
    }
}

template<bool Packed=false,bool Parallel=false>
__global__ void ple_conv(const Row *__restrict__ rows,int len,const float *__restrict__ v,
                         const float *__restrict__ gated,const BF *__restrict__ w,float *__restrict__ history,
                         float *__restrict__ input,float *trace=nullptr,const int2 *spans=nullptr,int count=0) {
    int ch=blockIdx.x*256+threadIdx.x,start=blockIdx.y*len;
    int tile=blockIdx.z/3;
    if constexpr(Packed) {
        int seq=blockIdx.y;
        if constexpr(Parallel) {
            seq=-1;
            for(int j=0;j<count;j+=32) {
                int i=j+int(threadIdx.x%32);
                bool before=i<count && i+spans[i].x/12<=tile;
                seq+=__popc(__ballot_sync(0xffffffff,before));
            }
        }
        int2 span=spans[seq];
        start=span.x;
        len=span.y;
        tile-=seq+start/12;
    }
    float *p=history+size_t(rows[start].slot)*8192*9+ch;
    float4 weight=unpack4(w+ch*4);
    if constexpr(Parallel) {
        int phase=blockIdx.z%3,first=tile*12+phase;
        if(first>=len) return;
        if(!Packed || len>=9) {
            int base=(start+first)*8192+ch;
            float a,b,c;
            if(first<3) {
                p+=phase*8192;
                a=p[0];b=p[3*8192];c=p[6*8192];
                const float *last=v+base+(len-9)*8192;
                p[0]=last[0];p[3*8192]=last[3*8192];p[6*8192]=last[6*8192];
            } else {
                a=v[base-9*8192];b=v[base-6*8192];c=v[base-3*8192];
            }
            #pragma unroll
            for(int j=0;j<4;j++) {
                if(first+3*j<len) {
                    int i=base+3*j*8192;
                    float y=v[i];
                    float z=fmaf(a,weight.x,fmaf(b,weight.y,fmaf(c,weight.z,y*weight.w)));
                    input[i]+=fmaf(z,hc80::sigmoid(z),gated[i]);
                    a=b;b=c;c=y;
                }
            }
            return;
        }
        if(first) return;
    }
    float a=p[0],b=p[8192],c=p[2*8192],d=p[3*8192],e=p[4*8192],f=p[5*8192];
    float g=p[6*8192],h=p[7*8192],i=p[8*8192];
    for(int j=start;j<start+len;j++){
        int index=j*8192+ch;
        float y=v[index];
        if(trace) trace[index]=y;
        float z=fmaf(a,weight.x,fmaf(d,weight.y,fmaf(g,weight.z,y*weight.w)));
        input[index]+=gated[index]+swish(z);
        a=b;b=c;c=d;d=e;e=f;f=g;g=h;h=i;i=y;
    }
    if(trace) return;
    p[0]=a;p[8192]=b;p[2*8192]=c;p[3*8192]=d;p[4*8192]=e;
    p[5*8192]=f;p[6*8192]=g;p[7*8192]=h;p[8*8192]=i;
}

inline void launch_ple(cudaStream_t stream,const Row *rows,int batch,int len,const float *v,const float *gated,
                       const BF *w,float *history,float *input,float *trace=nullptr,const int2 *spans=nullptr,int width=0) {
    if((spans?width:len)<9 || trace) {
        dim3 grid(32,batch);
        if(spans) ple_conv<true><<<grid,256,0,stream>>>(rows,len,v,gated,w,history,input,trace,spans);
        else ple_conv<<<grid,256,0,stream>>>(rows,len,v,gated,w,history,input,trace);
    } else if(spans) {
        dim3 grid(32,1,3*(batch+len/12));
        ple_conv<true,true><<<grid,256,0,stream>>>(rows,len,v,gated,w,history,input,nullptr,spans,batch);
    } else {
        dim3 grid(32,batch,3*((len+11)/12));
        ple_conv<false,true><<<grid,256,0,stream>>>(rows,len,v,gated,w,history,input);
    }
}

__global__ void to_bf16(const float *x,BF *out,int elements) {
    int t=(blockIdx.x*256+threadIdx.x)*4;
    if(t<elements) {
        float4 a=load4(x+t);
        __nv_bfloat162 *p=reinterpret_cast<__nv_bfloat162*>(out+t);
        p[0]=__floats2bfloat162_rn(a.x,a.y);
        p[1]=__floats2bfloat162_rn(a.z,a.w);
    }
}
