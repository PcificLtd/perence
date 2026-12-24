#define PERENCE_HOPPER
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/machine.cuh"
static_assert(Device::upload_step*Device::upload_lanes>=15u<<20);
static_assert(Device::upload_step<=2u<<20);
static_assert(Device::staging_bytes<=32u<<20);
#include "../../perence-a100/tests/loading.cu"
