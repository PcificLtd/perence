#include "../kernels/sampling.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

template<class T> T *managed(size_t n) {
    T *v;
    if(cudaMallocManaged(&v,n*sizeof(T))!=cudaSuccess) std::abort();
    return v;
}

int main(int argc,char **) {
    constexpr int size=draft80::vocabulary,words=size/32,batch=18;
    auto *scores=managed<float>(size*batch);
    auto *masks=managed<unsigned>(words*batch);
    auto *rules=managed<Filter>(batch);
    auto *partial=managed<draft80::Key>(batch*draft80::partitions*32);
    auto *output=managed<Ranked>(batch);
    std::mt19937 rng(3164);
    for(int i=0;i<batch;i++){
        rules[i]={i%3==0?1.f:1.f/.7f,i%3==1?-1:i*words};
        for(int j=0;j<size;j++) scores[i*size+j]=float(int(rng()%20000)-9000)*.001f;
        for(int j=0;j<words;j++) masks[i*words+j]=i==0?0u:rng();
        for(int j=0;j<64;j++) scores[i*size+(i+1)*1024+j]=10;
        if(!i){masks[5]=0x2000u;masks[17]=0x10u;}
    }
    rank_target(nullptr,scores,rules,masks,partial,output,batch);
    if(cudaDeviceSynchronize()!=cudaSuccess)return 1;
    for(int i=0;i<batch;i++){
        auto score=[&](int j){
            int at=rules[i].offset;
            if(at>=0 && !(masks[at+j/32]&(1u<<(j%32))))return -INFINITY;
            return scores[i*size+j]*rules[i].scale;
        };
        std::vector<int> order(size);
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+32,order.end(),[&](int a,int b){
            return score(a)==score(b)?a<b:score(a)>score(b);
        });
        for(int j=0;j<32;j++) {
            const Ranked &row=output[i];
            if(row.ids[j]!=order[j] || row.scores[j]!=score(order[j])) {
                printf("rank error %d %d %d %d %f %f\n",i,j,row.ids[j],order[j],row.scores[j],score(order[j]));
                return 2;
            }
        }
    }
    if(argc>1){
        cudaEvent_t a,b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        for(int rows:{1,8,18}){
            for(int j=0;j<8;j++) rank_target(nullptr,scores,rules,masks,partial,output,rows);
            cudaEventRecord(a);
            for(int j=0;j<512;j++) rank_target(nullptr,scores,rules,masks,partial,output,rows);
            cudaEventRecord(b);
            if(cudaEventSynchronize(b)!=cudaSuccess) return 3;
            float ms=0;
            cudaEventElapsedTime(&ms,a,b);
            printf("rows=%d rank_us=%.3f\n",rows,ms*1000/512);
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    puts("PASS exact top 32 IDs and scaled logits, ties, tiny and random masks, mixed greedy and stochastic");
}
