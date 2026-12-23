#include "../kernels/hyper.cuh"
#include <cstdio>

struct Result {
    unsigned mismatches,peak,first,finite;
};

__global__ void exhaustive(Result *result) {
    unsigned fail=0,worst=0,first=0xffffffffu,finite=0;
    unsigned base=threadIdx.x+blockIdx.x*256;
    #pragma unroll 1
    for(unsigned j=0;j<2048;j++) {
        unsigned raw=base+(j<<21);
        float x=__uint_as_float(raw);
        if(!isfinite(x)) continue;
        ++finite;
        int ref=__float_as_int(logistic(x)),actual=__float_as_int(hc80::sigmoid(x));
        if(ref!=actual){
            ++fail;
            worst=max(worst,unsigned(abs(ref-actual)));
            first=min(first,raw);
        }
    }
    fail=__reduce_add_sync(0xffffffff,fail);
    finite=__reduce_add_sync(0xffffffff,finite);
    worst=__reduce_max_sync(0xffffffff,worst);
    first=__reduce_min_sync(0xffffffff,first);
    if(!(threadIdx.x%32)) {
        atomicAdd(&result->finite,finite);
        atomicAdd(&result->mismatches,fail);
        atomicMax(&result->peak,worst);
        atomicMin(&result->first,first);
    }
}

int main(){
    Result *r;
    if(cudaMallocManaged(&r,sizeof(Result))!=cudaSuccess) return 1;
    *r=Result{0,0,0xffffffffu,0};
    exhaustive<<<8192,256>>>(r);
    if(cudaDeviceSynchronize()!=cudaSuccess) return 2;
    printf("{\"finite\":%u,\"mismatches\":%u,\"max_ulp\":%u,\"first_bits\":%u}\n",r->finite,r->mismatches,r->peak,r->first);
    bool ok=r->finite==0xff000000u && !r->mismatches;
    cudaFree(r);
    return ok?0:3;
}
