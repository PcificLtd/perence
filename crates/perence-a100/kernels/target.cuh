#pragma once

#ifdef PERENCE_HOPPER
namespace q4 {
namespace dense=hopper;
namespace experts=hopper::experts;
using Fragment=float4;
using Routes=experts::Routes;
using hopper::linear_q;
using hopper::quantize;
constexpr auto run_experts=experts::execute;
constexpr int weight_kind=4;
}
#else
#include "linear.cuh"
#include "experts.cuh"
namespace q4 {
namespace dense=a100_dense;
namespace experts=perence_a100_experts;
using Fragment=int4;
using Routes=const int*;
constexpr auto quantize=a100_quantize;
constexpr auto run_experts=a100_experts_shared_q;
constexpr int weight_kind=0;
inline cudaError_t linear_q(cudaStream_t stream,const int8_t *x,const float *xs,const int8_t *w,
                            const float *ws,float *y,int m,int n,int k) {
    return a100_linear_q(stream,x,xs,w,ws,y,m,n,k,nullptr);
}
}
#endif
