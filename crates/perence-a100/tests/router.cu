#include "../kernels/routing.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

template<class T> T *managed(size_t n) {
    T *p;
    assert(cudaMallocManaged(&p,n*sizeof(T))==cudaSuccess);
    return p;
}

float sum(float *p) {
    for(int i=16;i;i/=2)
        for(int j=0;j<i;j++) p[j]+=p[j+i];
    return p[0];
}

int main() {
    constexpr int n=2048;
    float *x=managed<float>(n*2048),*logits=managed<float>(n*256),*scores=managed<float>(n*8);
    float *raw=managed<float>(n),*xs=managed<float>(n),*ref=managed<float>(n);
    int *ids=managed<int>(n*8);
    int8_t *xq=managed<int8_t>(n*2048),*q=managed<int8_t>(n*2048);
    BF *w=managed<BF>(2048);
    std::mt19937 rng(911);
    std::normal_distribution<float> value;
    for(int i=0;i<2048;i++) w[i]=value(rng);
    for(int i=0;i<n*2048;i++) x[i]=i<2048?0.f:value(rng);
    for(int i=0;i<n*256;i++) logits[i]=(i<256)?0.f:((i/256)%3?value(rng):std::floor(value(rng)));
    logits[0]=-0.f;
    assert(a100_quantize(nullptr,x,q,ref,n,2048)==cudaSuccess);
    cudaFuncAttributes attr;
    assert(cudaFuncGetAttributes(&attr,router)==cudaSuccess && !attr.localSizeBytes);
    auto run=[&](int m){
        auto grid=a100_route_grid(m);
        assert(grid.x==unsigned(m) && grid.y==(m<=32?2u:1u) && grid.z==1);
        router<<<grid,256>>>(logits,ids,scores,x,w,raw,xq,xs);
    };
    run(n);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    for(int i=0;i<n;i++){
        assert(ref[i]==xs[i]);
        int order[256];
        std::iota(order,order+256,0);
        auto a=logits+i*256;
        std::partial_sort(order,order+8,order+256,[&](int l,int r){
            return a[l]>a[r]||(a[l]==a[r]&&l<r);
        });
        float denom=0;
        for(int j=0;j<8;j++) denom+=expf(a[order[j]]-a[order[0]]);
        for(int j=0;j<8;j++){
            assert(ids[i*8+j]==order[j]);
            float prob=expf(a[order[j]]-a[order[0]])/denom;
            assert(fabsf(prob-scores[i*8+j])<1.e-6f);
        }
        float partial[256]={},g[32]={};
        for(int j=0;j<2048;j++){
            assert(xq[i*2048+j]==q[i*2048+j]);
            partial[j%256]=fmaf(x[i*2048+j],float(w[j]),partial[j%256]);
        }
        for(int j=0;j<8;j++) g[j]=sum(partial+j*32);
        assert(raw[i]==sum(g));
    }
    std::vector<float> expected_scores(scores,scores+32*8),expected_raw(raw,raw+32);
    std::vector<int> expected_ids(ids,ids+32*8);
    for(int m=1;m<=32;m++) {
        assert(cudaMemset(ids,0xff,m*8*sizeof(int))==cudaSuccess);
        assert(cudaMemset(scores,0xff,m*8*sizeof(float))==cudaSuccess);
        assert(cudaMemset(raw,0xff,m*sizeof(float))==cudaSuccess);
        assert(cudaMemset(xs,0xff,m*sizeof(float))==cudaSuccess);
        assert(cudaMemset(xq,0x80,m*2048)==cudaSuccess);
        run(m);
        assert(cudaDeviceSynchronize()==cudaSuccess);
        assert(!std::memcmp(ids,expected_ids.data(),m*8*sizeof(int)));
        assert(!std::memcmp(scores,expected_scores.data(),m*8*sizeof(float)));
        assert(!std::memcmp(raw,expected_raw.data(),m*sizeof(float)));
        assert(!std::memcmp(xs,ref,m*sizeof(float)));
        assert(!std::memcmp(xq,q,m*2048));
    }
    cudaEvent_t a,b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for(int m:{1,4,8,16,32,64,128,256,512,2048}){
        for(int j=0;j<5;j++) run(m);
        float times[7];
        for(float &t:times) {
            cudaEventRecord(a);
            for(int j=0;j<100;j++) run(m);
            cudaEventRecord(b);
            assert(cudaEventSynchronize(b)==cudaSuccess);
            cudaEventElapsedTime(&t,a,b);
        }
        std::sort(times,times+7);
        printf("{\"m\":%d,\"us\":%.5f}\n",m,times[3]*10.f);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(x);cudaFree(w);cudaFree(xq);cudaFree(q);cudaFree(xs);cudaFree(ref);
    cudaFree(scores);cudaFree(raw);cudaFree(ids);cudaFree(logits);
}
