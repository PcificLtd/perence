#pragma once
#include "fp8.cuh"
#include "panel.cuh"
#include <type_traits>
#include "../../perence-a100/kernels/expert_plan.cuh"

namespace hopper::experts {

constexpr int hidden=2048;
constexpr int width=512;
constexpr int routes=8;
constexpr int total=routes+1;

inline int tile_height(int m) {
    if(m<=192) return m<=112?8:16;
    if(m<1536) return m<992?32:48;
    return m<7680?64:96;
}

inline int capacity(int m) {
    return m*routes<=256?m*routes:256+(m*routes-256)/tile_height(m);
}

inline size_t bytes(int m) {
    if(m<1 || m>8192) return 0;
    constexpr size_t per_token=total*(hidden*sizeof(float)+width+sizeof(float))+routes*sizeof(int);
    return size_t(m)*per_token+(1+capacity(m))*sizeof(int4);
}

struct Panel {
    const int8_t *gu;
    const float *gs;
    const int8_t *down;
    const float *ds;
};

struct Routes {
    const int *ids;
    bool prepared=false;
};

struct Workspace {
    int4 *tiles;
    int *sorted;
    float *terms;
    int8_t *hq;
    float *hs;
    int m;
};

inline Workspace layout(void *base,int m) {
    auto tiles=static_cast<int4*>(base);
    auto sorted=reinterpret_cast<int*>(tiles+capacity(m)+1);
    auto terms=reinterpret_cast<float*>(sorted+m*routes);
    auto hq=reinterpret_cast<int8_t*>(terms+m*total*hidden);
    auto hs=reinterpret_cast<float*>(hq+m*total*width);
    return {tiles,sorted,terms,hq,hs,m};
}

__device__ __forceinline__ float sigmoid(float x) {
    return __frcp_rn(1.f+expf(-x));
}

struct Reduction {
    const float4 *terms;
    const float *scores;
    const float *gate;

    template<bool Packed=false>
    __device__ __forceinline__ float4 sum_at(int token,int row,int m) const {
        float4 sum={};
        #pragma unroll
        for(int r=0;r<total;r++) {
            int i=r==routes?m*routes+token:token*routes+r;
            const float4 v=terms[i*(hidden/4)+row];
            float s=r==routes?sigmoid(gate[token]):scores[i];
            sum.x=fmaf(s,v.x,sum.x);
            sum.y=fmaf(s,v.y,sum.y);
            sum.z=fmaf(s,v.z,sum.z);
            sum.w=fmaf(s,v.w,sum.w);
        }
        return sum;
    }
};

__global__ void reduce(Reduction pending,float4 *y,int m) {
    int t=blockIdx.x*256+threadIdx.x;
    y[t]=pending.sum_at(t/(hidden/4),t%(hidden/4),m);
}

template<bool Gate,int Rows>
__device__ __forceinline__ void stage(unsigned dst,const int8_t *matrix,
                                      const int8_t *const (&src)[(Rows+15)/16],int p) {
    constexpr int K=Gate?hidden:width;
    const int row=threadIdx.x/8,seg=threadIdx.x%8;
    const int offset=p+seg*16;
    #pragma unroll
    for(int i=0;i<64;i+=16) {
        int channel=Gate?i/2+row%8+(row/8)*width:i+row;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
            :: "r"(dst+swizzle(i+row,seg)),"l"(matrix+channel*K+offset) : "memory");
    }
    #pragma unroll
    for(int i=0;i<Rows;i+=16) {
        if(Rows>=16 || row<Rows)
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                :: "r"(dst+8192+swizzle(i+row,seg)),"l"(src[i/16]+offset) : "memory");
    }
}

struct Views {
    CUtensorMap x,routed,shared;
};

struct Simple {};

template<bool Gate,int Rows>
using Feed=std::conditional_t<!Gate && Rows>=16,Views,Simple>;

template<bool Gate,int Rows>
__global__ __launch_bounds__(128)
void grouped(const int8_t *__restrict__ x,const float *__restrict__ xs,Panel experts,
             Panel shared,Workspace ws,const __grid_constant__ Feed<Gate,Rows> maps) {
    constexpr int K=Gate?hidden:width;
    constexpr int Outputs=Gate?2*width:hidden;
    constexpr int Size=(64+Rows)*128;
    if constexpr(Gate && Rows<=16) cudaTriggerProgrammaticLaunchCompletion();
    const int routed=ws.tiles[0].x;
    const bool common=int(blockIdx.y)>=routed;
    const int start=(int(blockIdx.y)-routed)*Rows;
    if(common && start>=ws.m) return;
    const int4 tile=common?make_int4(0,0,min(Rows,ws.m-start),0):ws.tiles[blockIdx.y+1];
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    auto sorted=[&](int row) {
        return common?ws.m*routes+start+row:tile.y+row;
    };
    auto input=[&](int row) {
        if constexpr(Gate) return common?start+row:ws.sorted[tile.y+row]/routes;
        return sorted(row);
    };
    auto output=[&](int row) {
        if constexpr(Gate) return sorted(row);
        return common?ws.m*routes+start+row:ws.sorted[tile.y+row];
    };
    const int8_t *src[(Rows+15)/16];
    #pragma unroll
    for(int j=0;j<Rows;j+=16) src[j/16]=x+input(min(j+int(threadIdx.x/8),tile.z-1))*K;
    const Panel weights=common?shared:experts;
    const int offset=tile.x*Outputs+blockIdx.x*(Gate?32:64);
    const int8_t *w=(Gate?weights.gu:weights.down)+size_t(offset)*K;
    const float *scale=(Gate?weights.gs:weights.ds)+offset;
    const int local=warp*(Gate?8:16)+lane/4;
    const int col=blockIdx.x*(Gate?32:64)+local;
    float sg=scale[local],su=scale[local+(Gate?width:8)];
    extern __shared__ __align__(1024) int8_t storage[];
    auto base=static_cast<unsigned>(__cvta_generic_to_shared(storage));
    float d[Rows/2]={};
    if constexpr(!Gate && Rows<=16) cudaGridDependencySynchronize();
    int2 destinations[(Rows+31)/32];
    #pragma unroll
    for(int k=0;k<Rows;k+=32) {
        int r=min(k+lane,tile.z-1);
        destinations[k/32]={output(r),__float_as_int(xs[input(r)])};
    }
    if constexpr(!Gate && Rows>=16) {
        constexpr int Steps=3;
        __shared__ uint64_t ready[Steps];
        unsigned bar=unsigned(__cvta_generic_to_shared(ready));
        auto load=[&](int slot,int p) {
            unsigned dst=base+Size*slot,addr=bar+slot*8;
            expect(addr,Size);
            tile_fetch(dst,common?&maps.shared:&maps.routed,p,offset,addr);
            tile_fetch(dst+8192,&maps.x,p,common?ws.m*routes+start:tile.y,addr);
        };
        if(!threadIdx.x) {
            #pragma unroll
            for(int i=0;i<Steps;i++)
                asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar+i*8):"memory");
            asm volatile("fence.proxy.async.shared::cta;" :::"memory");
            #pragma unroll
            for(int i=0;i<Steps-1;i++) load(i,128*i);
        }
        __syncthreads();
        #pragma unroll 1
        for(int p=0;p<4;p++) {
            int read=p%Steps;
            if(p+(Steps-1)<4 && !threadIdx.x) load((p+Steps-1)%Steps,(p+Steps-1)*128);
            await_tile(bar+read*8,(p/Steps)&1);
            unsigned addr=base+read*Size;
            float product[Rows/2]={};
            multiply_tile(product,addr,addr+8192);
            if(p<4-Steps) __syncthreads();
            #pragma unroll
            for(int i=0;i<Rows/2;i++) d[i]+=product[i];
        }
    } else {
        #pragma unroll
        for(int j=0;j<2;j++) {
            stage<Gate,Rows>(base+j*Size,w,src,j*128);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        unsigned read=0,write=2*Size;
        #pragma unroll 1
        for(int p=0;p<K;p+=128) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            if(p+256<K) stage<Gate,Rows>(base+write,w,src,p+256);
            asm volatile("cp.async.commit_group;" ::: "memory");
            float product[Rows/2]={};
            multiply_tile(product,base+read,base+read+8192);
            #pragma unroll
            for(int i=0;i<Rows/2;i++) d[i]+=product[i];
            write=read;
            read=read==2*Size?0:read+Size;
        }
    }
    #pragma unroll
    for(int i=0;i<Rows/8;i++) {
        #pragma unroll
        for(int r=0;r<2;r++) {
            int row=i*8+(lane%4)*2+r;
            int index=__shfl_sync(0xffffffff,destinations[i/4].x,row&31);
            float s=__int_as_float(__shfl_sync(0xffffffff,destinations[i/4].y,row&31));
            if(row>=tile.z) continue;
            float g=(d[4*i+r]*sg)*s,u=(d[4*i+2+r]*su)*s;
            if constexpr(Gate) {
                ws.terms[index*width+col]=__fdiv_rn(g,1.f+expf(-g))*u;
            } else {
                ws.terms[index*hidden+col]=g;
                ws.terms[index*hidden+col+8]=u;
            }
        }
    }
}

template<int Rows>
inline cudaError_t launch(cudaStream_t stream,const int8_t *x,const float *xs,const int *ids,
                   Panel routed,Panel common,Workspace ws) {
    constexpr int size=3*(64+Rows)*128;
    if constexpr(size>=48*1024) {
        static const auto up=cudaFuncSetAttribute(grouped<true,Rows>,cudaFuncAttributeMaxDynamicSharedMemorySize,size);
        if(up!=cudaSuccess)return up;
        static const auto down=cudaFuncSetAttribute(grouped<false,Rows>,cudaFuncAttributeMaxDynamicSharedMemorySize,size);
        if(down!=cudaSuccess)return down;
    }
    Feed<false,Rows> maps{};
    if constexpr(Rows>=16) {
        if(describe(maps.x,ws.hq,ws.m*total,width,Rows)!=CUDA_SUCCESS ||
           describe(maps.routed,routed.down,256*hidden,width,64)!=CUDA_SUCCESS ||
           describe(maps.shared,common.down,hidden,width,64)!=CUDA_SUCCESS) return cudaErrorInvalidValue;
    }
    int groups=capacity(ws.m)+(ws.m+Rows-1)/Rows;
    if(ids) q4_plan::plan<Rows><<<q4_plan::partitions<Rows>,q4_plan::workers<Rows>,0,stream>>>(
        ids,ws.sorted,ws.tiles,ws.m*routes);
    grouped<true,Rows><<<dim3(width/32,groups),128,size,stream>>>(x,xs,routed,common,ws,{});
    auto values=reinterpret_cast<float4*>(ws.terms);
    auto quant=reinterpret_cast<int*>(ws.hq);
    if constexpr(Rows<=16) {
        auto status=dependent(stream,ws.m*total,128,0,quant_vec<1,true>,values,quant,ws.hs);
        if(status!=cudaSuccess) return status;
        return dependent(stream,dim3(hidden/64,groups),128,size,grouped<false,Rows>,ws.hq,ws.hs,routed,common,ws,maps);
    }
    quant_vec<1><<<ws.m*total,128,0,stream>>>(values,quant,ws.hs);
    grouped<false,Rows><<<dim3(hidden/64,groups),128,size,stream>>>(ws.hq,ws.hs,routed,common,ws,maps);
    return cudaGetLastError();
}

inline cudaError_t execute(cudaStream_t stream,const int8_t *x,const float *xs,Routes plan,
                            const float *scores,const int8_t *gu,const float *gs,
                            const int8_t *down,const float *ds,float *y,int m,void *workspace,
                            const int8_t *shared_gu,const float *shared_gs,
                            const int8_t *shared_down,const float *shared_ds,const float *gate,
                            Reduction *pending) {
    if(!bytes(m) || !x || !xs || !plan.ids || (plan.prepared && m>8) || !scores || !gu || !gs || !down || !ds || !y ||
       !workspace || !shared_gu || !shared_gs || !shared_down || !shared_ds || !gate)
        return cudaErrorInvalidValue;
    const Panel expert{gu,gs,down,ds},shared{shared_gu,shared_gs,shared_down,shared_ds};
    Workspace ws=layout(workspace,m);
    const int *ids=plan.prepared?nullptr:plan.ids;
    cudaError_t status;
    switch(tile_height(m)) {
        case 8: status=launch<8>(stream,x,xs,ids,expert,shared,ws); break;
        case 16: status=launch<16>(stream,x,xs,ids,expert,shared,ws); break;
        case 32: status=launch<32>(stream,x,xs,ids,expert,shared,ws); break;
        case 48: status=launch<48>(stream,x,xs,ids,expert,shared,ws); break;
        case 96: status=launch<96>(stream,x,xs,ids,expert,shared,ws); break;
        default: status=launch<64>(stream,x,xs,ids,expert,shared,ws);
    }
    if(status!=cudaSuccess)return status;
    Reduction result{reinterpret_cast<const float4*>(ws.terms),scores,gate};
    if(pending) *pending=result;
    else reduce<<<m*2,256,0,stream>>>(result,reinterpret_cast<float4*>(y),m);
    return cudaGetLastError();
}

}
