// Perence Blackwell (sm_120a / sm_121a) native CUDA kernel manifest.
//
// Compile for DGX Spark GB10 (sm_121a):
//   nvcc -O3 -gencode arch=compute_121a,code=sm_121a --use_fast_math -DQWEN4_ENABLE_PDL -cubin \
//     crates/qwen4-kernels/kernels/qwen4_sm120.cu -o target/qwen4_sm121a.cubin
//
// For discrete RTX 5090 / RTX PRO 6000 (sm_120a), compile:
//   crates/perence-5090/kernels/qwen4_rtx5090_sm120a.cu
#ifndef QWEN4_SM120_CU_INCLUDED
#define QWEN4_SM120_CU_INCLUDED

#include "sm120/common.cuh"
#include "sm120/gemv_gemm.cuh"
#include "sm120/hc_and_norms.cuh"
#include "sm120/gdn.cuh"
#include "sm120/attention.cuh"
#include "sm120/qsa.cuh"
#include "sm120/moe.cuh"
#include "sm120/lmhead.cuh"
#include "sm120/dflash2.cuh"
#include "sm120/vision_and_ple.cuh"

#endif // QWEN4_SM120_CU_INCLUDED
