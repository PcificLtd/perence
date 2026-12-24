#define PERENCE_HOPPER
#define PERENCE_REFERENCE
#include "check.cuh"
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/hyper.cuh"
#include <cstring>

int main() {
    Buffer<BF> x(8192*8192),w(264*8192);
    for(size_t i=0;i<x.n;i++) x[i]=BF(sample(i+713)*.063f);
    for(size_t i=0;i<w.n;i++) w[i]=BF(sample(i+301)*.081f);
    check_cuda(cudaFuncSetAttribute(hc80::compress_rows,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    hc80::compression_scratch));
    for(int m:{1793,2048,2304,3073,4096,4608,7424,7425,8101,8192}) {
        int parts=hc80::compression_parts(m);
        if(parts<1) return 1;
        Buffer<float> a(m*(parts>1?parts*264:132)+32),b(a.n);
        check_cuda(cudaMemset(a.p,0x55,a.n*sizeof(float)));
        check_cuda(cudaMemset(b.p,0x55,b.n*sizeof(float)));
        hc80::compress_rows<<<dim3(3,(m+255)/256,parts),256,hc80::compression_scratch>>>(
            x.p,w.p,a.p,reinterpret_cast<BF*>(a.p),a.p+m*128,m,128/parts);
        check_cuda(cudaGetLastError());
        check_cuda(hopper::launch_compress(nullptr,x.p,w.p+5*8192,w.p,b.p,reinterpret_cast<BF*>(b.p),
                                           b.p+m*128,m,parts));
        check_cuda(cudaDeviceSynchronize());
        if(std::memcmp(a.p,b.p,a.n*sizeof(float))) {
            std::fprintf(stderr,"compression mismatch m=%d parts=%d\n",m,parts);
            return 1;
        }
        std::printf("exact compression m=%d parts=%d\n",m,parts);
    }
}
