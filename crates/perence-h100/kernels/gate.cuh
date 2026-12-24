#pragma once
#include "fp8.cuh"
#include "../../perence-a100/kernels/primitives.cuh"

namespace hopper {
__global__ __launch_bounds__(1024)
void gate_quant(const float *__restrict__ raw,const float *__restrict__ x,const BF *__restrict__ norm,
                int8_t *__restrict__ q,float *__restrict__ xs) {
    cudaTriggerProgrammaticLaunchCompletion();
    int row=blockIdx.x,t=threadIdx.x;
    float4 v=delta_values(raw,x,norm,row,4*t);
    float s=peak_scale(block_peak<1024>(peak4(v)));
    if(!t) xs[row]=s;
    reinterpret_cast<int*>(q)[row*1024+t]=pack4(v,__frcp_rn(s));
}
}
