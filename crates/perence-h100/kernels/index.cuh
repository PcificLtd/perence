#pragma once

namespace sparse80 {
__device__ __forceinline__ void group_mma(float4 (&a)[8],uint4 keys,uint64_t addr) {
    float *d=reinterpret_cast<float*>(a);
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,"
        "%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,"
        "%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36,1,1,1,0;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
        : "r"(keys.x),"r"(keys.y),"r"(keys.z),"r"(keys.w),"l"(addr) : "memory");
}

template<bool Summary>
__global__ __launch_bounds__(256,2) void group_scores(const Row *__restrict__ rows,const int *__restrict__ pages,
                              const BF *__restrict__ keys,const float *__restrict__ ix,
                              int len,int stride,float *__restrict__ scores,int *__restrict__ hist,
                              unsigned *__restrict__ marks) {
    constexpr int Rows=16,Teams=2;
    static_assert(Rows%Teams==0);
    __shared__ __align__(1024) unsigned char sm[2048*Rows];
    __shared__ unsigned bins[Rows][129];
    int t=threadIdx.x,w=t/32,lane=t%32,g=lane/4,x=lane%4;
    int first=blockIdx.z*len+blockIdx.x*Rows;
    int last=min(first+Rows,(int(blockIdx.z)+1)*len)-1;
    Row r=rows[last];
    int limit=(r.pos+1)/4;
    int base=blockIdx.y*4096;
    if(limit<=512) return;
    if(base>=limit) {
        for(int i=first;i<=last;i++) hist[(i*gridDim.y+blockIdx.y)*256+t]=0;
        return;
    }
    #pragma unroll
    for(int start=0;start<Rows*128;start+=Teams*128) bins[(start+t)/128][t%128]=0;
    constexpr int Heads=Rows*4;
    unsigned addr=unsigned(__cvta_generic_to_shared(sm));
    #pragma unroll
    for(int j=0;j<Heads*32;j+=Teams*128) {
        int id=j+t;
        int row=id/32;
        int part=id%32;
        int pos=min(first+row/4,last);
        uint4 q=*reinterpret_cast<const uint4*>(ix+pos*640+(row%4)*128+part*4);
        int panel=(part/16)*2;
        int offset=part%16/4*2;
        int dst=panel*Heads*128+row*128+((offset^((row&7)))*16)+(part%4)*4;
        auto *p=reinterpret_cast<unsigned*>(sm+dst);
        p[0]=q.x;
        p[(row&1)?-4:4]=q.y;
        p[Heads*32]=q.z;
        p[Heads*32+((row&1)?-4:4)]=q.w;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    int start=base+(w/4)*64;
    int all=first+15==last?min(base+4096,(r.pos+1+first-last)/4):0;
    auto multiply=[&](const uint4 (&v)[8],float4 (&acc)[8]) {
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for(int k=0;k<8;k++) {
            unsigned q=addr+(k/4)*2*Heads*128+(k%4)*32;
            group_mma(acc,v[k],hopper::descriptor(q));
            group_mma(acc,v[k],hopper::descriptor(q+Heads*128));
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    };
    constexpr int Step=Teams*64, Count=2;
    #pragma unroll 1
    for(;start+(Count-1)*Step+64<=all;start+=Count*Step) {
        float4 sums[Count][8]={};
        #pragma unroll
        for(int u=0;u<Count;u++) {
            int offset=start+u*Step;
            auto *src=keys+size_t(pages[r.slot*4096+(offset>>6)])*8192+(w%4)*2048+g*256+x*8;
            uint4 v[8];
            #pragma unroll
            for(int k=0;k<8;k++) v[k]=*reinterpret_cast<const uint4*>(src+32*k);
            multiply(v,sums[u]);
        }
        #pragma unroll
        for(int u=0;u<Count;u++)
            write_scores<8,true,true,Summary>(sums[u],start+u*Step+(w%4)*16,first,last,r.pos,stride,scores,bins,marks);
    }
    #pragma unroll 1
    for(;start<base+4096 && start<limit;start+=Step) {
        int warp=start+(w%4)*16;
        const BF *src=keys+size_t(pages[r.slot*4096+(start>>6)])*8192;
        const BF *p=src+(w%4)*2048+g*256+x*8;
        uint4 v[8];
        if(start+64<=limit) {
            #pragma unroll
            for(int k=0;k<8;k++) v[k]=*reinterpret_cast<const uint4*>(p+32*k);
        } else {
            int used=max(0,limit-warp-1);
            const BF *tail=warp>=limit?src:src+(w%4)*2048+min(g,used)*256+x*8;
            #pragma unroll 1
            for(int k=0;k<8;k++) v[k]=key_tile(tail+32*k,used,g);
        }
        float4 acc[Rows/2]={};
        multiply(v,acc);
        if(warp<limit)
            write_scores<8,true>(acc,warp,first,last,r.pos,stride,scores,bins);
    }
    save_bins(bins,first,last,w,hist);
}

}
