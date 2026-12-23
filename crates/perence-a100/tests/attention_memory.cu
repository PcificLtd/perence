#include "../kernels/attention.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>

template<class T> T *alloc(int n) {
    T *p=nullptr;
    assert(cudaMallocManaged(&p,size_t(n)*sizeof(T))==cudaSuccess);
    return p;
}

float feature(int slot,int pos,int j) {
    return 1.f+float((slot*5+pos*11+j*13)%47)/32.f;
}

void check_packed_memory() {
    constexpr int slots=3,pages=9,capacity=slots*pages*256,max_rows=2048;
    constexpr int start[slots]={1281,1538,1795},end[slots]={2045,2046,2047};
    Row *rows=alloc<Row>(max_rows);
    int *map=alloc<int>(slots*4096);
    std::fill_n(map,slots*4096,-1);
    for(int b=0;b<slots;b++) for(int j=0;j<pages;j++) map[b*4096+j]=slots*(pages-1-j)+b;
    float *ix=alloc<float>(max_rows*640),*scores=alloc<float>(slots*8*576);
    BF *w=alloc<BF>(128),*raw=alloc<BF>(2*capacity*raw_width),*blocks=alloc<BF>(2*capacity*32);
    int *top=alloc<int>(2*slots*8*512);
    std::fill_n(w,128,BF(0));
    std::fill_n(raw,2*capacity*raw_width,BF(-1));
    std::fill_n(blocks,2*capacity*32,BF(-1));
    std::fill_n(top,2*slots*8*512,-1);
    auto append=[&](int which,int first,int last,int phase,int len) {
        int m=0;
        for(int b=first;b<last;b++) {
            int from=phase==0?0:phase==1?start[b]:end[b];
            int until=phase==0?start[b]:phase==1?end[b]:end[b]+8;
            for(int t=from;t<until;t++) {
                assert(m<max_rows);
                rows[m]={};
                rows[m].slot=b;
                rows[m].pos=t;
                rows[m].rope=t+b*211;
                rows[m].reserved=(1<<16)|(t%9);
                for(int j=0;j<640;j++) ix[m*640+j]=feature(b,t,j);
                m++;
            }
        }
        launch_index(nullptr,rows,map,ix,w,w,raw+which*capacity*raw_width,blocks+which*capacity*32,
                     m,len,phase==2?576:512,scores,top+which*slots*8*512);
        assert(cudaDeviceSynchronize()==cudaSuccess);
    };
    for(int b=0;b<slots;b++) {
        append(0,b,b+1,0,start[b]);
        append(1,b,b+1,0,start[b]);
        append(0,b,b+1,1,end[b]-start[b]);
    }
    append(1,0,slots,1,0);
    auto errors=[&](const BF *buf,int n) {
        int wrong=0;
        for(int j=0;j<n;j++) wrong+=std::memcmp(buf+j,buf+n+j,sizeof(BF))!=0;
        return wrong;
    };
    int ring=errors(raw,capacity*raw_width),before=errors(blocks,capacity*32);
    for(int i=0;i<2;i++) append(i,0,slots,2,8);
    int after=errors(blocks,capacity*32);
    bool same=std::equal(top,top+slots*8*512,top+slots*8*512);
    printf("packed index ring errors=%d compressed=%d past_2048=%d selected=%d\n",ring,before,after,!same);
    assert(!ring && !before && !after && same);
    cudaFree(rows);cudaFree(map);cudaFree(ix);cudaFree(scores);cudaFree(w);
    cudaFree(raw);cudaFree(blocks);cudaFree(top);
}

int main() {
    setbuf(stdout,nullptr);
    check_packed_memory();
    constexpr int slots=2,capacity=(slots+1)*512,max_len=251;
    Row *rows=alloc<Row>(slots*max_len);
    int *map=alloc<int>(slots*4096);
    std::fill_n(map,slots*4096,-1);
    for(int b=0;b<slots;b++) {
        map[b*4096]=3-b;
        map[b*4096+1]=1-b;
    }
    float *ix=alloc<float>(slots*max_len*640);
    BF *w=alloc<BF>(128),*raw=alloc<BF>(capacity*128),*blocks=alloc<BF>(capacity*32);
    std::fill_n(w,128,BF(0));
    std::fill_n(raw,capacity*128,BF(-1));
    std::fill_n(blocks,capacity*32,BF(-1));
    auto append=[&](int pos,int len,int accepted) {
        for(int i=0;i<slots*len;i++) {
            int b=i/len,t=pos+i%len;
            bool rejected=i%len>=accepted;
            rows[i]={};
            rows[i].slot=b;
            rows[i].pos=t;
            rows[i].rope=rejected?1024:t+211*b;
            rows[i].reserved=(1<<16)|(t%9);
            std::fill_n(ix+i*640,512,0.f);
            for(int j=0;j<128;j++) ix[i*640+512+j]=rejected?-2.f:feature(b,t,j);
        }
        launch_index(nullptr,rows,map,ix,w,w,raw,blocks,slots*len,len,512,nullptr,nullptr);
        assert(cudaDeviceSynchronize()==cudaSuccess);
    };
    auto fork_page=[&](int slot,int page,int dest) {
        int from=map[slot*4096+page];
        std::copy_n(raw+from*256*8,256*8,raw+dest*256*8);
        std::copy_n(blocks+from*256*32,256*32,blocks+dest*256*32);
        std::fill_n(raw+from*256*8,256*8,BF(-1));
        std::fill_n(blocks+from*256*32,256*32,BF(-1));
        map[slot*4096+page]=dest;
    };
    append(0,251,251);
    fork_page(0,0,4);
    append(251,8,1);
    append(252,8,2);
    append(254,8,3);
    fork_page(1,1,5);
    append(257,8,4);
    append(261,8,1);
    append(262,8,8);
    append(270,120,120);
    append(390,2,2);
    double max_error=0;
    for(int b=0;b<slots;b++) for(int t=0;t<392;t+=4) {
        double x[128]={},ssq=0;
        for(int j=0;j<128;j++) {
            for(int k=0;k<4;k++) x[j]+=.25*feature(b,t+k,j);
            ssq+=x[j]*x[j];
        }
        double norm=1./sqrt(ssq/128.+1.e-6);
        int first=map[b*4096+t/256]*256+t%256;
        for(int j=0;j<128;j++) {
            double target=x[j]*norm;
            if(j<64) {
                int axis=(j%32)%3,pos=t+211*b+(axis==1?1:axis==2?t%9:0);
                double angle=pos*pow(1.e7,-(j%32)/32.);
                target=target*cos(angle)+(j>=32?1.:-1.)*norm*x[j^32]*sin(angle);
            }
            double actual=float(blocks[key_column(first/4*128+j)]);
            assert(std::isfinite(actual));
            max_error=std::max(max_error,std::abs(actual-target));
        }
    }
    int overflow=0;
    for(int i=capacity*8;i<capacity*128;i++) overflow+=float(raw[i])!=-1.f;
    printf("index ring peak=%g guard_writes=%d\n",max_error,overflow);
    assert(max_error<.008 && overflow==0);
    cudaFree(rows);cudaFree(map);cudaFree(ix);cudaFree(w);cudaFree(raw);cudaFree(blocks);
}
