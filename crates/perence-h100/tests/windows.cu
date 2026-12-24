#include "check.cuh"
#include "../../perence-a100/kernels/delta.cuh"
#include <cstring>

int main() {
    constexpr int sizes[]={1,2,3,7,8,9,15,16,17,33,128,513};
    constexpr int count=sizeof(sizes)/sizeof(int);
    Buffer<int2> spans(count);
    int m=0;
    for(int i=0;i<count;i++) {
        spans[i]={m,sizes[i]};
        m+=sizes[i];
    }
    Buffer<Row> rows(m);
    Buffer<float> x(m*12288),a((m+1)*8192),b(a.n),state((count*2+1)*24576),test(state.n);
    Buffer<BF> filter(8192*4);
    for(int i=0;i<count;i++) for(int j=0;j<sizes[i];j++)
        rows[spans[i].x+j]={2*(count-i),j,j,0,0,0,0,0};
    for(size_t i=0;i<filter.n;i++) filter[i]=sample(i*7);
    for(size_t i=0;i<x.n;i++) x[i]=sample(i+89);
    for(size_t i=0;i<state.n;i++) state[i]=test[i]=sample(i+161);
    check_cuda(cudaMemset(a.p,0xff,a.n*sizeof(float)));
    check_cuda(cudaMemset(b.p,0xff,b.n*sizeof(float)));
    for(int pass=0;pass<3;pass++) {
        int base=0;
        for(int len:sizes) {
            launch_conv(nullptr,rows.p+base,1,len,x.p+base*12288,filter.p,state.p,a.p+base*8192);
            base+=len;
        }
        packed_conv(nullptr,rows.p,spans.p,count,513,x.p,filter.p,test.p,b.p);
        check_cuda(cudaDeviceSynchronize());
        if(std::memcmp(a.p,b.p,a.n*sizeof(float)))return 1;
        if(std::memcmp(state.p,test.p,state.n*sizeof(float)))return 2;
    }
    std::printf("Exact outputs and resumed states for %d mixed lengths up to 513\n",count);
}
