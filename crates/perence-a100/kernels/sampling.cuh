#pragma once
#include "draft.cuh"

struct Filter {
    float scale;
    int offset;
};

struct Ranked {
    int ids[32];
    float scores[32];
};

namespace target80 {

using draft80::Key;

__global__ void rank(const float *scores,const Filter *filters,const unsigned *masks,Key *partial) {
    const int r=blockIdx.y,lane=threadIdx.x%32,warp=threadIdx.x/32;
    int start=blockIdx.x*2048+threadIdx.x;
    auto f=filters[r];
    Key a[8];
    #pragma unroll
    for(int i=0;i<8;i++){
        int id=start+256*i;
        a[i]=0;
        if(id<draft80::vocabulary){
            float x=scores[r*draft80::vocabulary+id];
            bool allow=f.offset<0 || (masks[f.offset+id/32]&(1u<<(id%32)));
            float value=allow && isfinite(x)?__fmul_rn(x,f.scale):-CUDART_INF_F;
            unsigned bits=__float_as_uint(value);
            bits^=(bits>>31)?0xffffffffu:0x80000000u;
            a[i]=(Key(bits)<<32)|~unsigned(id);
        }
    }
    auto best=draft80::select_block(a,warp,lane);
    if(!warp) partial[(r*gridDim.x+blockIdx.x)*32+lane]=best;
}

__global__ void finish(const Key *partial,Ranked *out){
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    constexpr int parts=draft80::partitions;
    const Key *row=partial+blockIdx.x*parts*32;
    Key a=row[warp*32+lane];
    for(int p=warp+16;p<parts;p+=16) a=draft80::merge(a,row[p*32+31-lane],lane);
    a=draft80::reduce<16>(a,warp,lane);
    if(!warp) {
        unsigned bits=a>>32;
        out[blockIdx.x].scores[lane]=__uint_as_float(bits^((bits>>31)?0x80000000u:0xffffffffu));
        out[blockIdx.x].ids[lane]=~unsigned(a);
    }
}

}

inline void rank_target(cudaStream_t s,const float *scores,const Filter *rules,const unsigned *masks,
                        draft80::Key *partial,Ranked *result,int count) {
    target80::rank<<<dim3(draft80::partitions,count),256,0,s>>>(scores,rules,masks,partial);
    target80::finish<<<count,512,0,s>>>(partial,result);
}
