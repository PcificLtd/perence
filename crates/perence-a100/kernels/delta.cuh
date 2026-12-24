#pragma once
#include "primitives.cuh"

namespace a100_delta {

template<int V,bool Single,bool Packed,int Layers>
__global__ void step(const Row *__restrict__ rows,int len,const float *__restrict__ qkv,
                     const float *__restrict__ ab,const BF *__restrict__ a_log,
                     const BF *__restrict__ bias,float *__restrict__ state,float *__restrict__ out,
                     const int2 *spans=nullptr) {
    constexpr int U=Single?1:(V==2?4:2);
    int head=blockIdx.y,base=blockIdx.z*len,lane=threadIdx.x&31;
    if constexpr(Packed) {
        base=spans[blockIdx.z].x;
        len=spans[blockIdx.z].y;
        if(!(len&15)) return;
    }
    base+=len&~15;
    len=Single?1:len&15;

    const int value=(blockIdx.x*4+threadIdx.x/32)*V;
    float *p=state+((size_t(rows[base].slot)*Layers*32+head)*128+value)*128+lane*4;
    float4 h[V];
    #pragma unroll
    for(int v=0;v<V;v++) h[v]=load4(p+128*v);
    float a=-__expf(float(a_log[head])),d=float(bias[head]);
    __shared__ float4 qb[Single?1:15][32],kb[Single?1:15][32];
    __shared__ float gate[15],b0[15];
    if constexpr(!Single) {
        int t=threadIdx.x;
        if(t<len) {
            float z=ab[64*(base+t)+head]+d;
            gate[t]=__expf(a*(fmaxf(z,0.f)+log1pf(__expf(-fabsf(z)))));
            b0[t]=logistic(ab[64*(base+t)+32+head]);
        }
        #pragma unroll 2
        for(int t=threadIdx.x/32;t<len;t+=4) {
            const float *qk=qkv+(base+t)*8192+(head/2)*128+lane*4;
            float4 q=load4(qk),k=load4(qk+2048);
            qb[t][lane]=scaled(q,rsqrtf(warp_sum(dot4(q,q))+1e-6f)*0.08838834764831845f);
            kb[t][lane]=scaled(k,rsqrtf(warp_sum(dot4(k,k))+1e-6f));
        }
        __syncthreads();
    }
    #pragma unroll U
    for(int t=0;t<len;t++) {
        const int i=base+t;
        const float *x=qkv+i*8192;
        float4 q,k;
        float g,beta;
        if constexpr(!Single) { q=qb[t][lane];k=kb[t][lane]; }
        else {
            const float *qk=x+(head/2)*128+lane*4;
            q=load4(qk);k=load4(qk+2048);
            q=scaled(q,rsqrtf(warp_sum(dot4(q,q))+1e-6f)*0.08838834764831845f);
            k=scaled(k,rsqrtf(warp_sum(dot4(k,k))+1e-6f));
        }
        if constexpr(!Single) { g=gate[t];beta=b0[t]; }
        else {
            float z=ab[64*i+head]+d;
            g=__expf(a*(fmaxf(z,0.f)+log1pf(__expf(-fabsf(z)))));
            beta=logistic(ab[64*i+32+head]);
        }
        float2 result[V/2];
        #pragma unroll
        for(int v=0;v<V;v+=2) {
            float2 val=*reinterpret_cast<const float2*>(x+4096+head*128+value+v);
            float p0=warp_sum(dot4(h[v],k)),p1=warp_sum(dot4(h[v+1],k));
            h[v]=accum(scaled(h[v],g),k,(val.x-g*p0)*beta);
            h[v+1]=accum(scaled(h[v+1],g),k,(val.y-g*p1)*beta);
            result[v/2]={warp_sum(dot4(h[v],q)),warp_sum(dot4(h[v+1],q))};
        }
        if(!lane) {
            #pragma unroll
            for(int v=0;v<V;v+=2) *reinterpret_cast<float2*>(out+i*4096+head*128+value+v)=result[v/2];
        }
    }
    #pragma unroll
    for(int v=0;v<V;v++) *reinterpret_cast<float4*>(p+128*v)=h[v];
}

template<int Layers>
inline void tail(cudaStream_t stream,const Row* rows,int batch,int len,const float* qkv,
                 const float* ab,const BF* a_log,const BF* bias,float* state,float *y) {
    if(len%16==1) {
        if(batch<4) step<2,true,false,Layers><<<dim3(16,32,batch),128,0,stream>>>(rows,len,qkv,ab,a_log,bias,state,y);
        else step<4,true,false,Layers><<<dim3(8,32,batch),128,0,stream>>>(rows,len,qkv,ab,a_log,bias,state,y);
    } else if(batch==1) step<2,false,false,Layers><<<dim3(16,32,batch),128,0,stream>>>(rows,len,qkv,ab,a_log,bias,state,y);
    else step<4,false,false,Layers><<<dim3(8,32,batch),128,0,stream>>>(rows,len,qkv,ab,a_log,bias,state,y);
}

template<int Span,bool Full,int Stride>
__device__ __forceinline__ void window(const Row *rows,int len,const float *x,const BF *filter,
                                        float *history,float *dest,int channel,int base) {
    int first=blockIdx.y*Span;
    const float *src=x+base*12288+channel;
    float4 w=unpack4(filter+channel*4);
    float a,b,c;
    if(!first) {
        float *slot=history+size_t(rows[base].slot)*24576+channel;
        a=slot[0];b=slot[8192];c=slot[16384];
        if(Full || len>=3) {
            const float *last=src+(len-3)*12288;
            slot[0]=last[0];slot[8192]=last[12288];slot[16384]=last[24576];
        } else {
            slot[0]=len==1?b:c;
            slot[8192]=len==1?c:src[0];
            slot[16384]=src[(len-1)*12288];
        }
    } else {
        a=src[-36864];b=src[-24576];c=src[-12288];
    }
    #pragma unroll
    for(int t=0;t<Span;t++) {
        if(Full || t+first<len) {
            float v=src[t*12288];
            dest[t*Stride]=swish(fmaf(a,w.x,fmaf(b,w.y,fmaf(c,w.z,v*w.w))));
            a=b;b=c;c=v;
        }
    }
}

template<int Span,bool Full,bool Packed=false>
__global__ void convolve(const Row *__restrict__ rows,int len,const float *__restrict__ x,
                         const BF *__restrict__ filter,float *__restrict__ history,float *__restrict__ y,
                         const int2 *__restrict__ spans=nullptr) {
    int channel=blockIdx.x*128+threadIdx.x,first=blockIdx.y*Span,base=blockIdx.z*len;
    if constexpr(Packed) {
        int2 span=spans[blockIdx.z];
        if(first>=span.y)return;
        base=span.x;
        len=span.y;
    }
    base+=first;
    window<Span,Full,8192>(rows,len,x,filter,history,y+base*8192+channel,channel,base);
}

struct Keys {
    uint4 q[8][2][32],k[8][2][32];
};

struct Gates {
    uint4 t[2][32],r[2][32];
    float pre[16],suf[16];
};

struct Tile {
    Keys keys[16];
    Gates gates[32];
};

static_assert(sizeof(Tile)==16*20736);

__device__ __forceinline__ uint2 split(float a,float b) {
    __nv_bfloat162 hi=__floats2bfloat162_rn(a,b);
    float2 x=__bfloat1622float2(hi);
    __nv_bfloat162 lo=__floats2bfloat162_rn(a-x.x,b-x.y);
    return {*reinterpret_cast<unsigned*>(&hi),*reinterpret_cast<unsigned*>(&lo)};
}

__device__ __forceinline__ uint4 split(float a,float b,float c,float d) {
    uint2 p=split(a,b),q=split(c,d);
    return {p.x,q.x,p.y,q.y};
}

__device__ __forceinline__ uint4 pack(const float *x) {
    return split(x[0],x[1],x[8],x[9]);
}

template<bool Packed=false,bool Filter=false>
__global__ void factors(int len,const float *__restrict__ qkv,const float *__restrict__ ab,
                        const BF *__restrict__ a_log,const BF *__restrict__ bias,Tile *__restrict__ tiles,
                        const int2 *spans=nullptr,const Row *rows=nullptr,const BF *filter=nullptr,
                        float *history=nullptr,float *values=nullptr) {
    __shared__ float q[16*132],k[16*132];
    __shared__ float gate[2][16],beta[2][16],l[2][16][17],r[2][16][17];
    const int id=threadIdx.x,lane=id&31,warp=id>>5;
    int kh=blockIdx.x,base=blockIdx.z*len,offset=blockIdx.z*(len/16);
    if(Packed) {
        int2 span=spans[blockIdx.z];
        if(int(blockIdx.y)>=span.y/16) return;
        base=span.x;
        offset=base/16;
    }
    base+=blockIdx.y*16;
    auto &tile=tiles[offset+blockIdx.y];
    auto &keys=tile.keys[kh];
    if(id<32) {
        int h=id/16,m=id%16,head=2*kh+h;
        float a=-__expf(float(a_log[head])),z=ab[64*(base+m)+head]+float(bias[head]);
        gate[h][m]=__expf(a*(fmaxf(z,0.f)+log1pf(__expf(-fabsf(z)))));
        beta[h][m]=logistic(ab[64*(base+m)+32+head]);
    }
    if constexpr(Filter) {
        int channel=kh*128+(id&127)+(id/128)*2048;
        window<16,true,132>(rows,len,qkv,filter,history,(id<128?q:k)+(id&127),channel,base);
        __syncthreads();
    }
    #pragma unroll
    for(int t=warp;t<16;t+=8) {
        const float *x=qkv+(base+t)*8192+kh*128+4*lane;
        float4 a=load4(Filter ? q+132*t+lane*4 : x);
        float4 b=load4(Filter ? k+132*t+lane*4 : x+2048);
        *reinterpret_cast<float4*>(&q[132*t+lane*4])=scaled(a,rsqrtf(warp_sum(dot4(a,a))+1.e-6f)*0.08838834764831845f);
        *reinterpret_cast<float4*>(&k[132*t+lane*4])=scaled(b,rsqrtf(warp_sum(dot4(b,b))+1.e-6f));
    }
    __syncthreads();
    int i=id/16,j=id%16;
    float kk=0.f,qk=0.f;
    #pragma unroll 4
    for(int t=0;t<128;t+=4) {
        float4 u=load4(&k[132*j+t]);
        kk+=dot4(load4(&k[132*i+t]),u);
        qk+=dot4(load4(&q[132*i+t]),u);
    }
    #pragma unroll
    for(int h=0;h<2;h++) {
        float g=1.f;
        #pragma unroll
        for(int t=1;t<16;t++) if(j<t && i>=t) g*=gate[h][t];
        if(!j) tile.gates[2*kh+h].pre[i]=gate[h][0]*g;
        if(i==15) tile.gates[2*kh+h].suf[j]=g;
        l[h][i][j]=i>j?-g*kk*beta[h][i]:0.f;
        r[h][i][j]=i>=j?g*qk:0.f;
    }
    if constexpr(Filter) {
        int channel=4096+kh*256+id;
        window<16,true,8192>(rows,len,qkv,filter,history,values+base*8192+channel,channel,base);
    }
    __syncthreads();
    if(id<32) {
        int h=id/16;
        float x[16];
        #pragma unroll
        for(int t=0;t<16;t++) {
            float v=t==j?beta[h][j]:0.f;
            #pragma unroll
            for(int u=0;u<t;u++) v=fmaf(l[h][t][u],x[u],v);
            x[t]=v;
        }
        __syncwarp();
        #pragma unroll
        for(int t=0;t<16;t++) l[h][t][j]=x[t];
    }
    int row=lane/4,col=2*(lane%4);
    #pragma unroll
    for(int b=0;b<2;b++) {
        int t=row+8*b,d=warp*16+col;
        keys.q[warp][b][lane]=pack(&q[132*t+d]);
        keys.k[warp][b][lane]=pack(&k[132*t+d]);
    }
    __syncthreads();
    if(warp<4) {
        int h=warp/2,b=warp%2;
        auto &gates=tile.gates[kh*2+h];
        gates.t[b][lane]=pack(&l[h][row+8*b][col]);
        gates.r[b][lane]=pack(&r[h][row+8*b][col]);
    }
}

struct Left {
    uint4 hi,lo;
};

__device__ __forceinline__ Left left(float4 a,float4 b) {
    uint4 x=split(a.x,a.y,a.z,a.w),y=split(b.x,b.y,b.z,b.w);
    return {{x.x,x.y,y.x,y.y},{x.z,x.w,y.z,y.w}};
}

__device__ __forceinline__ void mma(float4& x,uint4 a,unsigned b,unsigned c) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(x.x),"+f"(x.y),"+f"(x.z),"+f"(x.w):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b),"r"(c));
}

__device__ __forceinline__ void product(float4& x,Left a,uint4 b) {
    mma(x,a.hi,b.x,b.y);
    mma(x,a.lo,b.x,b.y);
    mma(x,a.hi,b.z,b.w);
}

__device__ __forceinline__ float4 pair_scale(float4 x,float2 s) {
    return {x.x*s.x,x.y*s.y,x.z*s.x,x.w*s.y};
}

__device__ __forceinline__ float4 add(float4 x,float4 y) {
    return {x.x+y.x,x.y+y.y,x.z+y.z,x.w+y.w};
}

struct Buffer {
    uint4 q[2][2],k[2][2],t[2],r;
    float4 v[2];
    float2 pre[2],suf[2];
    float end;
};

__device__ __forceinline__ unsigned swap8(unsigned v) {
    unsigned y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;":"=r"(y):"r"(v));
    return y;
}

__device__ __forceinline__ uint4 transpose(uint4 a,uint4 b,int half) {
    return {swap8(half?a.y:a.x),swap8(half?b.y:b.x),swap8(half?a.w:a.z),swap8(half?b.w:b.z)};
}

struct Page {
    Keys keys;
    Gates gate;
    float values[16][20];
};

__device__ __forceinline__ void copy16(void *dst,const void *src) {
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src):"memory");
}

__device__ __forceinline__ void queue(Page &page,const Tile &tile,const float *v,int head) {
    int tid=threadIdx.x;
    const auto *source=reinterpret_cast<const uint4*>(&tile.keys[head/2]);
    auto *dest=reinterpret_cast<uint4*>(&page.keys);
    #pragma unroll
    for(int i=0;i<8;i++) copy16(dest+tid+128*i,source+tid+128*i);
    const auto *gate=reinterpret_cast<const uint4*>(&tile.gates[head]);
    auto *p=reinterpret_cast<uint4*>(&page.gate);
    copy16(p+tid,gate+tid);
    if(tid<8) copy16(p+128+tid,gate+128+tid);
    if(tid<64) copy16(&page.values[tid/4][(tid%4)*4],v+(tid/4)*8192+(tid%4)*4);
    asm volatile("cp.async.commit_group;":::"memory");
}

__device__ __forceinline__ void consume(Buffer &reg,const Page &page) {
    int lane=threadIdx.x&31,warp=threadIdx.x>>5,col=2*(lane%4);
    #pragma unroll
    for(int i=0;i<2;i++) {
        #pragma unroll
        for(int b=0;b<2;b++) {
            reg.k[i][b]=page.keys.k[warp*2+i][b][lane];
            reg.q[i][b]=page.keys.q[warp*2+i][b][lane];
        }
    }
    #pragma unroll
    for(int b=0;b<2;b++) {
        reg.t[b]=page.gate.t[b][lane];
        int t=col+b*8,x=lane/4;
        reg.v[b]=make_float4(page.values[t][x],page.values[t+1][x],page.values[t][x+8],page.values[t+1][x+8]);
        reg.pre[b]=*reinterpret_cast<const float2*>(page.gate.pre+t);
        reg.suf[b]=*reinterpret_cast<const float2*>(page.gate.suf+t);
    }
    reg.r=page.gate.r[warp%2][lane];
    reg.end=page.gate.pre[15];
}

template<bool Packed=false,int Layers=1>
__global__ void propagate(const Row *__restrict__ rows,int len,const float *__restrict__ qkv,
                          float *__restrict__ state,float *__restrict__ out,const Tile *__restrict__ tiles,
                          const int2 *spans=nullptr) {
    constexpr int Steps=2,Parts=4;
    __shared__ float4 partial[Parts][2][2][32];
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,row=lane/4,col=2*(lane%4);
    int seq=blockIdx.z,head=blockIdx.y,base=seq*len,v=blockIdx.x*16+row;
    if(Packed) {
        base=spans[seq].x;
        len=spans[seq].y;
        if(len<16) return;
    }
    const int first=warp*Steps;
    float *p=state+((size_t(rows[base].slot)*Layers*32+head)*128+v)*128+first*16+col;
    float4 h[Steps][2];
    #pragma unroll
    for(int i=0;i<Steps;i++) {
        #pragma unroll
        for(int b=0;b<2;b++) {
            float *u=p+i*16+b*8;
            float2 a=*reinterpret_cast<const float2*>(u),d=*reinterpret_cast<const float2*>(u+1024);
            h[i][b]=make_float4(a.x,a.y,d.x,d.y);
        }
    }
    const int at=head*128+v,blocks=len/16;
    tiles+=Packed?base/16:seq*blocks;
    __shared__ Page pages[2];
    static_assert(sizeof(pages)+sizeof(partial)<=48*1024);
    const float *raw=qkv+base*8192+4096+head*128+blockIdx.x*16;
    queue(pages[0],tiles[0],raw,head);
    for(int pair=0;pair<blocks;pair+=2) {
        #pragma unroll
        for(int page=0;page<2;page++) {
            int t=pair+page;
            if(page && t>=blocks) break;
            const int time=base+t*16+col;
            if(t+1<blocks) {
                queue(pages[1-page],tiles[t+1],raw+(t+1)*131072,head);
                asm volatile("cp.async.wait_group 1;":::"memory");
            } else asm volatile("cp.async.wait_group 0;":::"memory");
            __syncthreads();
            Buffer args;
            consume(args,pages[page]);
            float4 pred[2]={},y[2]={};
            #pragma unroll
            for(int i=0;i<Steps;i++) {
                Left s=left(h[i][0],h[i][1]);
                #pragma unroll
                for(int b=0;b<2;b++) {
                    product(pred[b],s,args.k[i][b]);
                    product(y[b],s,args.q[i][b]);
                }
            }
            #pragma unroll
            for(int b=0;b<2;b++) {
                partial[warp][0][b][lane]=pred[b];
                partial[warp][1][b][lane]=y[b];
            }
            __syncthreads();
            int side=warp/2,part=warp%2;
            auto sum=add(add(partial[0][side][part][lane],partial[1][side][part][lane]),
                         add(partial[2][side][part][lane],partial[3][side][part][lane]));
            partial[0][side][part][lane]=sum;
            __syncthreads();
            float4 err[2];
            #pragma unroll
            for(int b=0;b<2;b++) {
                float4 a=partial[0][0][b][lane];
                float4 x=args.v[b];
                float2 g=args.pre[b];
                err[b]={x.x-g.x*a.x,x.y-g.y*a.y,x.z-g.x*a.z,x.w-g.y*a.w};
            }
            Left e=left(err[0],err[1]);
            float4 d[2]={};
            #pragma unroll
            for(int b=0;b<2;b++) product(d[b],e,args.t[b]);
            if(warp<2) {
                Left change=left(d[0],d[1]);
                float4 a=partial[0][1][warp][lane];
                float2 g=warp?args.pre[1]:args.pre[0];
                a=pair_scale(a,g);
                product(a,change,args.r);
                float *dest=out+(time+8*warp)*4096+at;
                dest[0]=a.x;dest[4096]=a.y;dest[8]=a.z;dest[4104]=a.w;
            }
            Left update=left(pair_scale(d[0],args.suf[0]),pair_scale(d[1],args.suf[1]));
            #pragma unroll
            for(int i=0;i<Steps;i++) {
                #pragma unroll
                for(int b=0;b<2;b++) {
                    h[i][b]=scaled(h[i][b],args.end);
                    product(h[i][b],update,transpose(args.k[i][0],args.k[i][1],b));
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<Steps;i++) {
        #pragma unroll
        for(int b=0;b<2;b++) {
            float *u=p+i*16+b*8;
            float4 w=h[i][b];
            *reinterpret_cast<float2*>(u)={w.x,w.y};
            *reinterpret_cast<float2*>(u+1024)={w.z,w.w};
        }
    }
}

inline void prepare(cudaStream_t stream,int batch,int len,const float *qkv,const float *ab,
                    const BF *a_log,const BF *bias,void *workspace) {
    factors<<<dim3(16,len/16,batch),256,0,stream>>>(len,qkv,ab,a_log,bias,static_cast<Tile*>(workspace));
}

template<int Layers=1>
inline void recur(cudaStream_t stream,const Row *rows,int batch,int len,const float *qkv,
                  float *state,float *y,void *workspace) {
    propagate<false,Layers><<<dim3(8,32,batch),128,0,stream>>>(rows,len,qkv,state,y,static_cast<const Tile*>(workspace));
}

}

inline void fast_conv(cudaStream_t stream,const Row *rows,int batch,int len,const float *x,
                      const BF *filter,float *history,float *y) {
    using namespace a100_delta;
    if(len<=8) launch_conv(stream,rows,batch,len,x,filter,history,y);
    else if(len%16) convolve<8,false><<<dim3(64,(len+7)/8,batch),128,0,stream>>>(rows,len,x,filter,history,y);
    else convolve<16,true><<<dim3(64,len/16,batch),128,0,stream>>>(rows,len,x,filter,history,y);
}

inline void packed_conv(cudaStream_t stream,const Row *rows,const int2 *spans,int batch,int width,
                        const float *x,const BF *filter,float *history,float *y) {
    a100_delta::convolve<16,false,true><<<dim3(64,(width+15)/16,batch),128,0,stream>>>(
        rows,0,x,filter,history,y,spans);
}

inline size_t delta_bytes(int m) {
    return m<16?0:size_t(m/16)*sizeof(a100_delta::Tile);
}

template<int Layers=1>
inline void packed_delta(cudaStream_t stream,const Row *rows,const int2 *spans,int batch,int width,
                         const float *qkv,const float *ab,const BF *a_log,const BF *bias,
                         float *state,float *y,void *workspace) {
    using namespace a100_delta;
    if(width>=16) {
        Tile *tiles=static_cast<Tile*>(workspace);
        factors<true><<<dim3(16,width/16,batch),256,0,stream>>>(0,qkv,ab,a_log,bias,tiles,spans);
        propagate<true,Layers><<<dim3(8,32,batch),128,0,stream>>>(rows,0,qkv,state,y,tiles,spans);
    }
    step<4,false,true,Layers><<<dim3(8,32,batch),128,0,stream>>>(rows,0,qkv,ab,a_log,bias,state,y,spans);
}

template<int Layers=1>
inline void fast_delta(cudaStream_t stream,const Row* rows,int batch,int len,const float* qkv,
                       const float* ab,const BF* a_log,const BF* bias,float* state,float *y,void* workspace) {
    using namespace a100_delta;
    if(len>=16) {
        if(!workspace) {
            launch_delta<Layers>(stream,rows,batch,len,qkv,ab,a_log,bias,state,y);
            return;
        }
        prepare(stream,batch,len,qkv,ab,a_log,bias,workspace);
        recur<Layers>(stream,rows,batch,len,qkv,state,y,workspace);
    }
    if(len%16) tail<Layers>(stream,rows,batch,len,qkv,ab,a_log,bias,state,y);
}

template<int Layers=1>
inline void fast_gdn(cudaStream_t stream,const Row* rows,int batch,int len,const float* raw,
                     const BF* filter,float* history,float* qkv,const float* ab,const BF* a_log,
                     const BF* bias,float* state,float *y,void* workspace) {
    using namespace a100_delta;
    if(batch*len<256 || !workspace || (len%16 && (batch>1 || len<512))) {
        fast_conv(stream,rows,batch,len,raw,filter,history,qkv);
        fast_delta<Layers>(stream,rows,batch,len,qkv,ab,a_log,bias,state,y,workspace);
        return;
    }
    int bulk=len&~15;
    factors<false,true><<<dim3(16,bulk/16,batch),256,0,stream>>>(bulk,raw,ab,a_log,bias,
        static_cast<Tile*>(workspace),nullptr,rows,filter,history,qkv);
    recur<Layers>(stream,rows,batch,bulk,qkv,state,y,workspace);
    if(bulk!=len) {
        fast_conv(stream,rows+bulk,1,len-bulk,raw+bulk*12288,filter,history,qkv+bulk*8192);
        tail<Layers>(stream,rows,batch,len,qkv,ab,a_log,bias,state,y);
    }
}
