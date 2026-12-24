#pragma once
#include "block.cuh"
#include "pages.cuh"
#include <stdexcept>

constexpr int state_words=32*128*128;
constexpr int conv_words=3*8192;
constexpr int ple_words=9*8192;

namespace verification {

struct alignas(16) Transition {
    float keys[16][128];
    float errors[32][128];
    float2 gates[32];
};

__device__ __forceinline__ float filter4(const BF *weights,float a,float b,float c,float x) {
    float4 w=unpack4(weights);
    float z=fmaf(a,w.x,fmaf(b,w.y,fmaf(c,w.z,x*w.w)));
    return z*hc80::sigmoid(z);
}

__device__ __forceinline__ float2 parameters(const float *ab,const BF *decay,const BF *bias,int row,int h) {
    float a=-__expf(float(decay[h]));
    float z=ab[row*64+h]+float(bias[h]);
    float g=__expf(a*(fmaxf(z,0.f)+log1pf(__expf(-fabsf(z)))));
    return {g,hc80::sigmoid(ab[row*64+32+h])};
}

__device__ __forceinline__ float4 filtered(const float *x,const float *history,const BF *filter,float *saved,
                                           int row,int t,int col,bool save=true) {
    const float *src=x+row*12288+col;
    const float *prev=history+col;
    float4 p0=load4(t<3?prev+t*8192:src-36864);
    float4 p1=load4(t<2?prev+(t+1)*8192:src-24576);
    float4 p2=load4(t<1?prev+16384:src-12288);
    float4 p3=load4(src);
    if(save) *reinterpret_cast<float4*>(saved+row*8192+col)=p3;
    const BF *w=filter+col*4;
    return {filter4(w,p0.x,p1.x,p2.x,p3.x),filter4(w+4,p0.y,p1.y,p2.y,p3.y),
            filter4(w+8,p0.z,p1.z,p2.z,p3.z),filter4(w+12,p0.w,p1.w,p2.w,p3.w)};
}

__device__ __forceinline__ float group_dot(float4 (&h)[4],float4 (&x)[4]) {
    float a=dot4(h[0],x[0])+dot4(h[2],x[2]);
    float b=dot4(h[1],x[1])+dot4(h[3],x[3]);
    float z=a+b;
    #pragma unroll
    for(int bit=4;bit;bit/=2) z+=__shfl_xor_sync(0xffffffff,z,bit);
    return z;
}

struct Schedule {
    int base,width;
    int2 take[64];
};

template<int Layers>
__device__ __forceinline__ int offset(int base,int layer,int width) {
    int pos=base+layer;
    return (pos>Layers?pos-(Layers+1):pos)*width;
}

#if __CUDA_ARCH__ >= 900
constexpr int single_blocks=2;
#else
constexpr int single_blocks=3;
#endif

template<int Layers>
__global__ __launch_bounds__(320,single_blocks) void single(const Row *__restrict__ rows,int len,
            const float *__restrict__ x,const BF *__restrict__ filter,const float *__restrict__ history,
            float *__restrict__ saved,const float *__restrict__ ab,const BF *__restrict__ decay,
            const BF *__restrict__ bias,float *__restrict__ state,float *__restrict__ output,
            Transition *__restrict__ trace,const Schedule *plan,int layer) {
    __shared__ float4 qk[2][8][32];
    __shared__ __align__(16) float values[8][16];
    __shared__ float2 gates[8];
    int head=blockIdx.y,base=blockIdx.x*16,w=threadIdx.x/32,lane=threadIdx.x&31;
    int col=lane%8,v=base+w*4+lane/8,slot=rows[0].slot;
    const float *prev=history+slot*conv_words;
    float4 h[4];
    int2 span=plan->take[0];
    auto *old=trace+offset<Layers>(plan->base,layer+1,plan->width)+span.x;
    trace+=offset<Layers>(plan->base,layer,plan->width);
    if(w<4) {
        float *p=state+((size_t(slot)*Layers*32+head)*128+v)*128+col*4;
        #pragma unroll
        for(int i=0;i<4;i++) h[i]=__ldcs(reinterpret_cast<float4*>(p+i*32));
        if(span.y) {
            #pragma unroll 1
            for(int t=0;t<span.y;t++) {
                float g=__ldg(&old[t].gates[head].x);
                float e=__ldg(&old[t].errors[head][v]);
                #pragma unroll
                for(int i=0;i<4;i++) {
                    float4 k=__ldg(reinterpret_cast<const float4*>(old[t].keys[head/2])+col+i*8);
                    h[i]=accum(scaled(h[i],g),k,e);
                }
            }
            #pragma unroll
            for(int i=0;i<4;i++) __stcs(reinterpret_cast<float4*>(p+i*32),h[i]);
        }
    }
    if(w==8 && lane<len) {
        float2 gb=parameters(ab,decay,bias,lane,head);
        gates[lane]=gb;
        if(!base) trace[lane].gates[head]=gb;
    }
    if(w==9 && lane<len*4) {
        int t=lane/4,j=(lane%4)*4;
        *reinterpret_cast<float4*>(values[t]+j)=filtered(x,prev,filter,saved,t,t,4096+head*128+base+j);
    }
    if(w>=4 && w<8) {
        int kind=w%2,c=(head/2)*128+lane*4+kind*2048;
        bool save=!base && !(head&1);
        #pragma unroll 2
        for(int t=(w-4)/2;t<len;t+=2) {
            float4 vec=filtered(x,prev,filter,saved,t,t,c,save);
            float inv=rsqrtf(warp_sum(dot4(vec,vec))+1.e-6f);
            vec=scaled(vec,kind?inv:inv*0.08838834764831845f);
            qk[kind][t][lane]=vec;
            if(save && kind) *reinterpret_cast<float4*>(trace[t].keys[head/2]+lane*4)=vec;
        }
    }
    __syncthreads();
    if(w>=4) return;
    #pragma unroll 2
    for(int t=0;t<len;t++) {
        float2 gb=gates[t];
        float4 q[4],k[4];
        #pragma unroll
        for(int i=0;i<4;i++) {
            q[i]=qk[0][t][col+i*8];
            k[i]=qk[1][t][col+i*8];
        }
        float e=(values[t][v-base]-gb.x*group_dot(h,k))*gb.y;
        #pragma unroll
        for(int i=0;i<4;i++) h[i]=accum(scaled(h[i],gb.x),k[i],e);
        float z=group_dot(h,q);
        if(!col) {
            trace[t].errors[head][v]=e;
            output[t*4096+head*128+v]=z;
        }
    }
}

template<int Layers=0>
__global__ void prepare(const Row *__restrict__ rows,int len,const float *__restrict__ x,
                        const BF *__restrict__ filter,const float *__restrict__ history,
                        float *__restrict__ qv,float *__restrict__ saved,const float *__restrict__ ab,
                        const BF *__restrict__ decay,const BF *__restrict__ bias,Transition *__restrict__ trace,
                        const Schedule *__restrict__ plan=nullptr,int layer=0) {
    if constexpr(Layers) trace+=offset<Layers>(plan->base,layer,plan->width);
    int t=blockIdx.y,row=blockIdx.z*len+t,c=blockIdx.x*2+threadIdx.x/32,lane=threadIdx.x&31;
    if(c>=64) {
        if(c==64) trace[row].gates[lane]=parameters(ab,decay,bias,row,lane);
        return;
    }
    int col=c*128+lane*4,j=row*8192+col;
    const float *prev=history+rows[row-t].slot*conv_words;
    float4 v=filtered(x,prev,filter,saved,row,t,col);
    if(c<32) {
        float inv=rsqrtf(warp_sum(dot4(v,v))+1.e-6f);
        if(c>=16) {
            *reinterpret_cast<float4*>(trace[row].keys[c-16]+lane*4)=scaled(v,inv);
            return;
        }
        v=scaled(v,inv*0.08838834764831845f);
    }
    *reinterpret_cast<float4*>(qv+j)=v;
}

template<int V>
__device__ __forceinline__ float reduce(float (&v)[V],int lane) {
    #pragma unroll
    for(int n=V/2;n;n/=2) {
        int mask=32*n/V;
        #pragma unroll
        for(int i=0;i<n;i++) {
            float lo=(lane&mask)?v[i+n]:v[i];
            float hi=(lane&mask)?v[i]:v[i+n];
            v[i]=lo+__shfl_xor_sync(0xffffffff,hi,mask);
        }
    }
    float s=v[0];
    #pragma unroll
    for(int bit=16/V;bit>0;bit/=2) s+=__shfl_xor_sync(0xffffffff,s,bit);
    return s;
}

template<int V,int rounds>
__device__ __forceinline__ void advance(float4 (&h)[V],int lane,int head,int v,const Transition *r,int n) {
    #pragma unroll rounds
    for(int i=0;i<n;i++,r++) {
        float4 k=load4(r->keys[head/2]+lane*4);
        float g=r->gates[head].x;
        #pragma unroll
        for(int j=0;j<V;j+=4) {
            float4 e=load4(r->errors[head]+v+j);
            h[j]=accum(scaled(h[j],g),k,e.x);
            h[j+1]=accum(scaled(h[j+1],g),k,e.y);
            h[j+2]=accum(scaled(h[j+2],g),k,e.z);
            h[j+3]=accum(scaled(h[j+3],g),k,e.w);
        }
    }
}

template<int Layers,int V,int Unroll,int Warps=4,bool Rolling=false,int Pending=1>
__global__ __launch_bounds__(Warps*32,1) void predict(const Row *__restrict__ rows,int len,const float *__restrict__ qv,
                        float *__restrict__ state,float *__restrict__ output,Transition *__restrict__ trace,
                        const Schedule *__restrict__ plan=nullptr,int layer=0) {
    int head=blockIdx.y,start=blockIdx.z*len,lane=threadIdx.x&31;
    int v=(blockIdx.x*Warps+threadIdx.x/32)*V;
    float *p=state+((size_t(rows[start].slot)*Layers*32+head)*128+v)*128+lane*4;
    float4 h[V];
    #pragma unroll
    for(int j=0;j<V;j++) h[j]=Rolling?__ldcs(reinterpret_cast<float4*>(p+j*128)):load4(p+j*128);
    if constexpr(Rolling) {
        int2 span=plan->take[blockIdx.z];
        auto *old=trace+offset<Layers>(plan->base,layer+1,plan->width)+span.x;
        trace+=offset<Layers>(plan->base,layer,plan->width);
        if(span.y) {
            advance<V,Pending>(h,lane,head,v,old,span.y);
            #pragma unroll
            for(int j=0;j<V;j++) __stcs(reinterpret_cast<float4*>(p+j*128),h[j]);
        }
    }
    #pragma unroll Unroll
    for(int t=0;t<len;++t) {
        int i=start+t;
        Transition &r=trace[i];
        float4 q=load4(qv+i*8192+(head/2)*128+lane*4);
        float4 k=load4(r.keys[head/2]+lane*4);
        float2 gb=r.gates[head];
        const float *values=qv+i*8192+4096+head*128+v;
        int index=lane/(32/V);
        float a=values[index],prod[V];
        #pragma unroll
        for(int j=0;j<V;++j) prod[j]=dot4(h[j],k);
        float d=reduce(prod,lane),e=(a-gb.x*d)*gb.y;
        #pragma unroll
        for(int j=0;j<V;++j) {
            float err=__shfl_sync(0xffffffff,e,j*(32/V));
            h[j]=accum(scaled(h[j],gb.x),k,err);
            prod[j]=dot4(h[j],q);
        }
        float z=reduce(prod,lane);
        if(!(lane&(32/V-1))) {
            r.errors[head][v+index]=e;
            output[i*4096+head*128+v+index]=z;
        }
    }
}

__device__ __forceinline__ void apply_one(float *state,const Transition *r,int n) {
    int head=blockIdx.y%32,lane=threadIdx.x%32;
    int v=(blockIdx.x*8+threadIdx.x/32)*8;
    auto *out=reinterpret_cast<float4*>(state+(head*128+v)*128+4*lane);
    float4 h[8];
    #pragma unroll
    for(int j=0;j<8;j++) h[j]=out[32*j];
    advance<8,4>(h,lane,head,v,r,n);
    #pragma unroll
    for(int j=0;j<8;j++) out[32*j]=h[j];
}

template<int Layers>
__global__ void drain(float *state,const Transition *trace,int slot,int base,int width,int2 span) {
    int layer=blockIdx.y/32;
    apply_one(state+size_t(slot*Layers+layer)*state_words,
              trace+offset<Layers>(base,layer,width)+span.x,span.y);
}

template<int Layers>
class History {
    static constexpr size_t bytes=(Layers+1)*sizeof(Transition);
    GrowingMemory<8ull<<20,48> store;
    Transition *data{};
    Schedule host{},*device{};
    int slots{},limit{},current[64]{};
    int2 pending[128]{};

    void flush(cudaStream_t s,float *state,int slot) {
        auto span=pending[slot];
        if(!span.y) return;
        drain<Layers><<<dim3(2,Layers*32),256,0,s>>>(state,data,slot,host.base,host.width,span);
        pending[slot]={};
    }

public:
    template<class D>
    Transition *init(D &d,int max_batch) {
        slots=d.slots;
        if(slots<1 || slots>128 || max_batch<1 || max_batch>64 || max_batch>slots)
            throw std::invalid_argument("invalid verification capacity");
        limit=max_batch*8;
        host.width=std::min(limit,64);
        device=d.template alloc<Schedule>(1);
        data=static_cast<Transition*>(store.init(bytes*limit));
        store.grow(bytes*host.width);
        return data;
    }

    size_t mapped() const {return store.mapped();}
    size_t reserved() const {return store.reserved();}

    cudaError_t begin(cudaStream_t s,const Row *rows,int batch,int len,float *state) {
        if(batch<0 || batch>limit/8 || (batch && (!rows || len<2 || len>8)))
            return cudaErrorInvalidValue;
        for(int i=0;i<batch;i++) {
            int slot=rows[i*len].slot;
            if(unsigned(slot)>=unsigned(slots)) return cudaErrorInvalidValue;
            current[i]=slot;
        }
        if(batch*len>host.width) {
            int next=std::min(limit,(batch*len+63)&~63);
            store.grow(bytes*next);
            for(int slot=0;slot<slots;slot++) flush(s,state,slot);
            host.width=next;
        }
        for(int i=0;i<batch;i++) {
            host.take[i]=pending[current[i]];
            pending[current[i]]={};
        }
        for(int slot=0;slot<slots;slot++) flush(s,state,slot);
        if(!batch) return cudaSuccess;
        host.base=host.base?host.base-1:Layers;
        return cudaMemcpyAsync(device,&host,sizeof(host),cudaMemcpyHostToDevice,s);
    }

    void trace(cudaStream_t s,const Row *rows,int batch,int len,const float *x,const BF *filter,
               const float *history,float *qv,float *saved,const float *ab,
               const BF *decay,const BF *bias,float *state,float *out,int layer) {
        if(batch==1) {
            single<Layers><<<dim3(8,32),320,0,s>>>(rows,len,x,filter,history,saved,ab,decay,bias,
                                                    state,out,data,device,layer);
            return;
        }
        prepare<Layers><<<dim3(33,len,batch),64,0,s>>>(rows,len,x,filter,history,qv,saved,ab,decay,bias,
                                                        data,device,layer);
        if(batch<12) {
#ifdef PERENCE_HOPPER
            predict<Layers,8,2,2,true,2><<<dim3(8,32,batch),64,0,s>>>(rows,len,qv,state,out,data,device,layer);
#else
            predict<Layers,4,4,2,true><<<dim3(16,32,batch),64,0,s>>>(rows,len,qv,state,out,data,device,layer);
#endif
        } else
            predict<Layers,8,1,4,true><<<dim3(4,32,batch),128,0,s>>>(rows,len,qv,state,out,data,device,layer);
    }

    void commit(int len,int batch,const int *accepted) {
        for(int i=0;i<batch;i++) pending[current[i]]={i*len,accepted[i]};
    }

    void fork(cudaStream_t s,float *state,int src,int dst) {
        if(src>=0) flush(s,state,src);
        pending[dst]={};
    }
};

}

__global__ void commit_history(const Row *rows,const int *take,int len,int slots,int m,
                               float *conv,float *ple,const float *trace,const float *lex) {
    int ch=blockIdx.x*256+threadIdx.x,layer=blockIdx.y-1,b=blockIdx.z;
    int start=b*len,slot=rows[start].slot;
    int history=layer<0?9:3,n=take[b];
    const float *src=layer<0?lex:trace+size_t(layer)*m*8192;
    float *dst=(layer<0?ple+slot*ple_words:conv+size_t(layer*slots+slot)*conv_words)+ch;
    for(int i=0;i<history;i++){
        int j=i+n-history;
        dst[i*8192]=j<0 ? dst[(n+i)*8192] : src[(start+j)*8192+ch];
    }
}

__global__ void save_tap(const float *x,BF *taps,int layer) {
    int j=(blockIdx.x*256+threadIdx.x)*4,i=blockIdx.y;
    float4 v=load4(x+i*2048+j);
    auto *p=reinterpret_cast<__nv_bfloat162*>(taps+i*10240+layer*2048+j);
    p[0]=__floats2bfloat162_rn(v.x,v.y);
    p[1]=__floats2bfloat162_rn(v.z,v.w);
}

__global__ void compact_taps(const Row *rows,const int *map,const BF *taps,Row *committed,BF *out) {
    int i=blockIdx.y,src=map[i],t=(blockIdx.x*256+threadIdx.x)*8;
    if(!t) committed[i]=rows[src];
    *reinterpret_cast<uint4*>(out+i*10240+t)=*reinterpret_cast<const uint4*>(taps+src*10240+t);
}
