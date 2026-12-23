#include "hyper_ref.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <algorithm>

template<typename T>
T* buf(size_t n,float value) {
    T *x=nullptr;
    assert(cudaMallocManaged(&x,n*sizeof(T))==cudaSuccess);
    std::fill_n(x,n,T(value));
    return x;
}

int main(){
    BF *w=buf<BF>(8192,0.f);
    float *input=buf<float>(8192,2.f),*normalized=buf<float>(8192,0.f);
    float *up=buf<float>(8192,0.f), *mixed=buf<float>(2048,0.f);
    float *inj=buf<float>(4,0.f),*g=buf<float>(2048,0.f);
    float *history=buf<float>(9*8192,0.f);
    float *temp=buf<float>(8192,0.f);
    BF *conv=buf<BF>(4*8192,0.f);
    Row *r=nullptr;
    assert(cudaMallocManaged(&r,sizeof(Row))==cudaSuccess);
    r[0]={};
    for(int j=0;j<8192;j++) input[j]*=j/2048+1;
    hc_norm<<<dim3(4,1),256>>>(input,w,normalized);
    hc_mix<<<dim3(8,1),256>>>(normalized,up,mixed);
    hc_add<<<dim3(8,1),256>>>(input,mixed,inj);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    for(int j=0;j<8192;j++){
        assert(fabsf(normalized[j]-1.f)<1e-6f);
        assert(fabsf(mixed[j%2048]-0.5f)<1e-6f);
        assert(fabsf(input[j]-(2.f*(j/2048+1)+0.5f))<1e-6f);
    }
    std::fill_n(g,2048,1.f);
    ple_gate<<<dim3(4,1),256>>>(input,up,g,w,w,w,normalized,temp);
    ple_conv<<<dim3(32,1),256>>>(r,1,normalized,temp,conv,history,input);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    for(int j=0;j<8192;j++){
        assert(fabsf(input[j]-(2.f*(j/2048+1)+1.f))<1e-6f);
        assert(fabsf(history[j+8*8192]-1.f)<1e-5f);
    }
    puts("PASS grouped RMS normalization, four stream mixing, PLE neutral gate and history");
    cudaFree(input);cudaFree(normalized);cudaFree(up);cudaFree(mixed);cudaFree(inj);cudaFree(g);
    cudaFree(history);cudaFree(temp);cudaFree(conv);cudaFree(r);cudaFree(w);
}
