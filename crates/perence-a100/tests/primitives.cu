#include "../kernels/routing.cuh"
#include <cassert>
#include <cstdio>
#include <cmath>
#include <vector>

template<class T> T *managed(size_t count) {
    T *ptr = nullptr;
    assert(cudaMallocManaged(&ptr, count * sizeof(T)) == cudaSuccess);
    return ptr;
}

int main() {
    auto *seq = managed<Row>(6);
    auto *conv = managed<float>(3 * 8192 * 3);
    auto *w = managed<BF>(8192 * 4);
    auto *x = managed<float>(6 * 12288);
    auto *qkv = managed<float>(6 * 8192);
    auto *s = managed<float>(3 * 32 * 128 * 128);
    auto *ab = managed<float>(6 * 64);
    auto *params = managed<BF>(128);
    auto *y = managed<float>(6 * 4096);
    for (int i=0;i<6;i++) {
        seq[i] = {};
        seq[i].slot = i < 3 ? 2 : 0;
        seq[i].pos = i%3;
        for(int c=0;c<12288;c++) x[12288*i+c]=float(i+1);
    }
    for (int i=0;i<8192*4;i++) w[i]=float(i%4+1)/16;
    std::fill_n(conv,3*8192*3,0.f);
    std::fill_n(s,3*32*128*128,0.f);
    std::fill_n(ab,6*64,0.f);
    std::fill_n(params,128,BF(0.f));
    launch_conv(nullptr,seq,2,3,x,w,conv,qkv);
    launch_delta(nullptr,seq,2,3,qkv,ab,params,params,s,y);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    for(int b=0;b<2;b++) {
        float acc=0;
        for (int t=0;t<3;t++) {
            float f=0.f;
            for (int j=0;j<=t;j++) f+=(4-j)*(b*3+t+1-j)/16.f;
            float v=f/(1+std::exp(-f));
            int i=b*3+t;
            assert(std::abs(qkv[i*8192+455]-v)<1e-5f);
            float kn=v/std::sqrt(v*v*128+1e-6f);
            acc=0.5f*acc+kn*0.5f*(v-0.5f*128*kn*acc);
            float expected=128*kn*acc/std::sqrt(128.f);
            for(int d=0;d<4096;d++) assert(std::abs(y[i*4096+d]-expected)<2e-5f);
        }
    }
    assert(conv[8192*3]==0);
    assert(conv[2*8192*3]==1 && conv[2*8192*3+8192*2]==3);
    assert(conv[0]==4 && conv[8192*2]==6);
    assert(s[32*128*128]==0);
    auto *logits = managed<float>(2*256);
    auto *scores = managed<float>(16);
    auto *ids = managed<int>(16);
    for (int i=0;i<512;i++) logits[i]=(i%256)*0.25f;
    auto *sg=managed<BF>(2048);
    auto *raw_gate=managed<float>(2);
    std::fill_n(sg,2048,BF(.125f));
    auto *q=managed<int8_t>(4096);
    auto *scale=managed<float>(2);
    router<<<2,256>>>(logits,ids,scores,x,sg,raw_gate,q,scale);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    for(int row=0; row<2; row++){
        assert(raw_gate[row]==256.f);
        float total=0;
        for(int j=0;j<8;j++){
            assert(ids[8*row+j]==255-j);
            total+=scores[8*row+j];
        }
        assert(std::abs(total-1)<1e-5f);
    }
    puts("PASS gdn recurrent, convolution history, slot isolation, expert routing");
    cudaFree(q);cudaFree(scale);cudaFree(raw_gate);cudaFree(sg);cudaFree(seq); cudaFree(conv); cudaFree(w); cudaFree(x); cudaFree(qkv); cudaFree(s);
    cudaFree(ab); cudaFree(params); cudaFree(y); cudaFree(logits); cudaFree(scores); cudaFree(ids);
}
