#define PERENCE_HOPPER
#include "check.cuh"
#include <cstring>
#include "../kernels/fp8.cuh"
#include "../../perence-a100/kernels/attention.cuh"

__global__ void set_query(float *ix) {
    int i=blockIdx.x*640+blockIdx.y*128;
    int c=threadIdx.x;
    sparse80::pack_query(ix+i,c,ix[i+c]);
}

int main() {
    for(auto kernel:{sparse80::group_scores<false>,sparse80::group_scores<true>}) {
        cudaFuncAttributes info{};
        int blocks=0;
        check_cuda(cudaFuncGetAttributes(&info,kernel));
        check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,256,0));
        if(info.maxThreadsPerBlock!=256 || blocks<2 || info.localSizeBytes || info.numRegs>128) {
            fprintf(stderr,"index block bound=%d active=%d local=%zu regs=%d\n",info.maxThreadsPerBlock,blocks,
                    info.localSizeBytes,info.numRegs);
            return 1;
        }
    }
    for(int chunk:{1,7,128,255,256,511,513,1024,1505,2048,4096,8192}) {
        size_t previous=0;
        for(int stride=64;stride<=262144;stride+=64) {
            auto capacity=attention_words(stride*4,chunk);
            int r=std::min(chunk,score_panel(stride));
            if(capacity<previous || capacity>size_t(624)<<18 || r<std::min(chunk,512) ||
               size_t(r)*stride+selection_words(r,stride)>capacity) return 7;
            previous=capacity;
        }
    }
    if(score_panel(32768)<3840 || score_panel(65536)<2048) return 8;
    constexpr int stride=262144,tiles=stride/4096,m=65;
    constexpr size_t values=size_t(m)*(stride+tiles*256);
    size_t count=size_t(m)*stride+selection_words(m,stride)+64;
    Buffer<int> selected(m*512),expected(m*512);
    Buffer<int> pages(4096);
    Buffer<Row> rows(m);
    Buffer<float> q(m*640),reference(count),actual(count);
    Buffer<BF> keys(stride*128);
    for(int i=0;i<4096;i++) pages[i]=(i*37+21)%4096;
    for(size_t i=0;i<keys.n;i++) keys[i]=sample(i*13+1);
    for(size_t i=0;i<q.n;i++) q[i]=sample(i*7);
    set_query<<<dim3(m,4),128>>>(q.p);
    check_cuda(cudaDeviceSynchronize());
    auto marks=score_summary(actual.p,m,m,stride);
    if(!marks || score_summary(actual.p,m,13,stride) || score_summary(actual.p,m,m,16384)) return 6;
    for(int n:{16449,17215,17216,17217,17472,32777,524301,1000053,1048576,1048575}) {
        for(int i=0;i<m;i++) rows[i]={0,n-m+i,n-m+i,0,0,0,0,0};
        if(n==524301) check_cuda(cudaMemset(q.p,0,640*16*sizeof(float)));
        if(n==1048575) std::fill(keys.p,keys.p+keys.n,BF(.5f));
        check_cuda(cudaMemset(reference.p,0x3c,count*sizeof(float)));
        check_cuda(cudaMemset(actual.p,0x3c,count*sizeof(float)));
        auto hist=reinterpret_cast<int*>(reference.p+stride*m);
        sparse80::matrix_scores<16,2,2,true><<<dim3((m+15)/16,tiles),256>>>(
            rows.p,pages.p,keys.p,q.p,m,stride,reference.p,hist);
        if(!launch_scores(nullptr,rows.p,pages.p,keys.p,q.p,m,m,stride,actual.p,true,marks)) return 2;
        check_cuda(cudaDeviceSynchronize());
        for(size_t j=0;j<values;j++)
            if(memcmp(&actual[j],&reference[j],sizeof(float))!=0) {
                fprintf(stderr,"index position=%d offset=%zu\n",n,j);
                return 3;
            }
        launch_select(nullptr,rows.p,reference.p,m,stride,expected.p,true);
        launch_select(nullptr,rows.p,actual.p,m,stride,selected.p,true,marks);
        check_cuda(cudaDeviceSynchronize());
        for(int j=0;j<m*512;j++) if(selected[j]!=expected[j]) {
            fprintf(stderr,"selection position=%d offset=%d got=%d expected=%d\n",n,j,selected[j],expected[j]);
            return 4;
        }
        constexpr unsigned guard=0x3c3c3c3c;
        for(size_t j=count-64;j<count;j++)
            if(memcmp(&actual[j],&reference[j],sizeof(float)) || memcmp(&actual[j],&guard,sizeof(float))) return 5;
        printf("position=%d scores, cumulative counts, group IDs and padding exact\n",n);
    }
}
