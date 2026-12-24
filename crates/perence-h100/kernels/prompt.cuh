#pragma once
#include "linear.cuh"
#include <cuda_bf16.h>
#include <future>

namespace hopper {
constexpr int history_limit=832;

template<bool Full,class Layers>
__global__ __launch_bounds__(128) void history_project(const __nv_bfloat16 *__restrict__ inputs,
        const __grid_constant__ Layers weights,float *__restrict__ out,int m) {
    auto *x=reinterpret_cast<const int8_t*>(inputs);
    auto *w=reinterpret_cast<const int8_t*>(weights.p[blockIdx.z]);
    product_tile<Full,true>(x,nullptr,w,nullptr,out+blockIdx.z*m*512,m,512,4096);
}

template<class Layers>
inline void map_history(cudaStream_t s,const __nv_bfloat16 *x,Layers weights,float *out,int m) {
    dim3 grid((m+63)/64,8,5);
    if(m%64==0) history_project<true><<<grid,128,0,s>>>(x,weights,out,m);
    else history_project<false><<<grid,128,0,s>>>(x,weights,out,m);
}

template<class Engine,class Math>
inline void projection_batch(const Engine &e,Math &ctx,int lane) {
    int next=0;
    auto gemm=[&](auto... args) {
        if(next++%3==lane)ctx.gemm_bf(args...);
    };
    if(e.drafting) {
        auto &d=e.draft;
        auto &l=d.layers[0];
        for(int m=40;m<=d.max_batch*8;m+=8) {
            gemm(d.norm,l.attn_proj,d.coeff,m,512,2048);
            gemm(d.block,l.qkv,d.work,m,2560,2048);
            gemm(d.block,l.out,d.work,m,2048,2048);
            gemm(d.block,l.gate_up,d.work,m,12288,2048);
            gemm(d.norm,l.down,d.work,m,2048,6144);
        }
        int frequent=d.max_batch<=8?64:d.max_batch<=32?128:192;
        for(int m=33;m<=d.max_ingest;m+=m<frequent?1:m<512?32:16) {
            gemm(e.embedding,d.fc,d.work,m,2048,10240);
            if(m>history_limit) gemm(d.norm,d.kv.p[0],d.work,m,512,2048);
        }
    }
    auto v=e.vision;
    auto &l=v.layers[0];
    for(int n=64;n<=1024;n+=64) {
        v.layout(n);
        gemm(v.work,v.patch.weight,v.output,n,1152,1536);
        gemm(v.hidden,l.qkv.weight,v.output,n,3456,1152);
        gemm(v.hidden,l.project.weight,v.output,n,1152,1152);
        gemm(v.hidden,l.up.weight,v.output,n,4304,1152);
        gemm(v.work,l.down.weight,v.output,n,1152,4304);
        gemm(v.hidden,v.up.weight,v.output,n/4,4608,4608);
        gemm(v.work,v.down.weight,v.output,n/4,2048,4608);
    }
}

template<class Math,class Engine>
inline void prepare_projections(Engine &e) {
    Math workers[2];
    for(auto &ctx:workers)ctx.init_math();
    auto batch=[&](int lane) {
        Math &ctx=lane?workers[lane-1]:static_cast<Math &>(e);
        e.target_plans.prime(ctx.stream,[&]{projection_batch(e,ctx,lane);});
    };
    auto one=std::async(std::launch::async,batch,1);
    auto two=std::async(std::launch::async,batch,2);
    batch(0);
    one.get();
    two.get();
}
}
