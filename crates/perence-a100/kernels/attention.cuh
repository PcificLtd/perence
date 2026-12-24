#pragma once
#include "primitives.cuh"
#include <cuda_pipeline.h>
#include <algorithm>
#include <type_traits>

__device__ __forceinline__ int physical(const int *pages,int slot,int pos) {
    return pages[slot*4096+(pos>>8)]*256+(pos&255);
}

__device__ __forceinline__ float norm_inv(float x,int dim) {
    __shared__ float sums[4];
    int t=threadIdx.x;
    x=warp_sum(x);
    if(t%32==0) sums[t/32]=x;
    __syncthreads();
    return rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/dim+1e-6f);
}

__device__ __forceinline__ float rotation(float a,float other,Row r,int col) {
    if(col>=64) return a;
    int pair=col%32,axis=pair%3;
    int pos=r.rope+(axis==1?short(unsigned(r.reserved)>>16):axis==2?short(r.reserved):0);
    constexpr double tau=6.283185307179586476925286766559;
    double v=double(pos)*exp2((-23.253496664211536/32.)*pair);
    float angle=float(fma(-nearbyint(v*(1./tau)),tau,v));
    float s,c;
    __sincosf(angle,&s,&c);
    return fmaf(a,c,col>=32?other*s:-other*s);
}

template<class Cache>
__device__ __forceinline__ void write_qkv(const Row *rows,const int *pages,const float *qkv,
                          const BF *qn,const BF *kn,float *query,Cache cache) {
    int head=blockIdx.x,i=blockIdx.y,c=threadIdx.x;
    Row r=rows[i];
    int offset=head<16?head*512:8192+(head-16)*256;
    const float *p=qkv+i*9216+offset;
    const BF *w=head<16?qn:kn;
    float a=p[c], b=p[c+128];
    float inv=norm_inv(a*a+b*b,256);
    float y=a*inv*(1.f+float(w[c]));
    float z=b*inv*(1.f+float(w[c+128]));
    if(c<64) y=rotation(y,p[c^32]*inv*(1.f+float(w[c^32])),r,c);
    if(head<16) {
        float *dst=query+i*4096+head*256;
        dst[c]=y;
        dst[c+128]=z;
    } else if constexpr(std::is_pointer_v<Cache>) {
        BF *dst=cache+size_t(physical(pages,r.slot,r.pos))*1024+(head-16)*256;
        dst[c]=y;
        dst[c+128]=z;
        dst[c+512]=p[512+c];
        dst[c+640]=p[640+c];
    } else {
        cache.store(physical(pages,r.slot,r.pos),head-16,c,y,z,p[512+c],p[640+c]);
    }
}

template<class Cache>
__global__ void qkv_store(const Row *rows,const int *pages,const float *qkv,
                          const BF *qn,const BF *kn,float *query,Cache cache) {
    write_qkv(rows,pages,qkv,qn,kn,query,cache);
}

namespace sparse80 {

__device__ __forceinline__ uint2 packed(float a,float b) {
    auto high=__floats2bfloat162_rn(a,b);
    float2 pair=__bfloat1622float2(high);
    auto low=__floats2bfloat162_rn(a-pair.x,b-pair.y);
    return {*reinterpret_cast<unsigned*>(&high),*reinterpret_cast<unsigned*>(&low)};
}

__device__ __forceinline__ uint2 parts(const float *x) {
    float2 a=*reinterpret_cast<const float2*>(x);
    return packed(a.x,a.y);
}

__host__ __device__ constexpr int query_column(int c) {
    return (c&~15)+(c&6)*2;
}

__device__ __forceinline__ void pack_query(float *x,int c,float value) {
    float next=__shfl_xor_sync(0xffffffff,value,1);
    uint2 a=packed(value,next);
    unsigned h=__shfl_xor_sync(0xffffffff,a.x,8);
    unsigned l=__shfl_xor_sync(0xffffffff,a.y,8);
    if(!(c&9)) *reinterpret_cast<uint4*>(x+query_column(c))={a.x,h,a.y,l};
}

}

constexpr int raw_width=8;

__host__ __device__ constexpr int key_column(int c) {
    return (c&~2047)+((c&1008)<<1)+((c&6)<<2)+((c&8)>>1)+((c&1024)>>9)+(c&1);
}

__device__ __forceinline__ size_t raw_at(int token) {
    return size_t((token/256)*16+(token&15))*128;
}

__device__ __forceinline__ void compress_at(const Row *rows,const int *pages,const BF *raw,
                                            const BF *w,BF *keys,const float *ix,int len,int width,int i) {
    Row r=rows[i];
    if(r.pos%4!=3) return;
    int c=threadIdx.x;
    int start=physical(pages,r.slot,r.pos-3);
    __shared__ float pool[128];
    int within=len?i%len:
        i>=3 && rows[i-3].slot==r.slot?3:
        i>=2 && rows[i-2].slot==r.slot?2:
        i>=1 && rows[i-1].slot==r.slot;
    float sum=0;
    #pragma unroll
    for(int j=0;j<4;j++) {
        BF x=within+j>=3?BF(ix[(i+j-2)*width-128+c]):raw[raw_at(start+j)+c];
        sum+=float(x);
    }
    if(within>=3) r=rows[i-3];
    else {
        int2 meta=*reinterpret_cast<const int2*>(raw+raw_at(start+3));
        r.rope=meta.x;
        r.reserved=meta.y;
    }
    float v=sum*.25f;
    pool[c]=v;
    float inv=norm_inv(v*v,128);
    keys[key_column(start/4*128+c)]=rotation(v*inv*(1.f+float(w[c])),
            pool[c^32]*inv*(1.f+float(w[c^32])),r,c);
}

__global__ void compress_keys(const Row *rows,const int *pages,const BF *raw,const BF *w,
                              BF *keys,const float *ix,int len,int width) {
    compress_at(rows,pages,raw,w,keys,ix,len,width,blockIdx.x);
}

__device__ __forceinline__ void store_raw(Row r,const int *pages,const float *x,BF *raw) {
    int c=threadIdx.x;
    BF *target=raw+raw_at(physical(pages,r.slot,r.pos));
    if((r.pos&3)!=3) target[c]=x[c];
    if((r.pos&3)==0 && !c) *reinterpret_cast<int2*>(target+384)={r.rope,r.reserved};
}

template<class Cache>
__global__ void save_heads(const Row *rows,const int *pages,const float *qkv,const BF *qn,const BF *kn,
                           float *query,Cache cache,const float *ix,const BF *key_norm,BF *raw,BF *keys,int len) {
    if(blockIdx.x<18) return write_qkv(rows,pages,qkv,qn,kn,query,cache);
    int i=blockIdx.y;
    compress_at(rows,pages,raw,key_norm,keys,ix,len,128,i);
    store_raw(rows[i],pages,ix+i*128,raw);
}

__global__ void index_store(const Row *rows,const int *pages,float *ix,const BF *w,const BF *kn,
                            BF *raw,BF *keys,int len,int width) {
    int h=blockIdx.x,i=blockIdx.y,c=threadIdx.x;
    Row r=rows[i];
    if(h==gridDim.x-1) {
        const float *x=ix+(i+1)*width-128;
        if(len && len<=8) compress_at(rows,pages,raw,kn,keys,ix,len,width,i);
        if(len?(i%len)+12<len:i+12<int(gridDim.y) && rows[i+12].slot==r.slot) return;
        store_raw(r,pages,x,raw);
        return;
    }
    float *x=ix+i*width+h*128;
    float v=x[c], other=x[c^32];
    float inv=norm_inv(v*v,128);
    float value=rotation(v*inv*(1.f+float(w[c])),other*inv*(1.f+float(w[c^32])),r,c);
    sparse80::pack_query(x,c,value);
}

__device__ __forceinline__ int inclusive_count(int n) {
    #pragma unroll
    for(int step=1;step<32;step*=2) {
        int other=__shfl_up_sync(0xffffffff,n,step);
        if((threadIdx.x&31)>=step) n+=other;
    }
    return n;
}

namespace sparse80 {

__device__ __forceinline__ unsigned magnitude(float value) {
    return __float_as_uint(value)&0x7fffffffu;
}

__device__ __forceinline__ int score_bin(float value) {
    unsigned u=magnitude(value);
    return u?min(254,max(0,4351-int(u>>18))):255;
}

__device__ __forceinline__ uint4 key_tile(const BF *p,int used,int g) {
    if(used>=15) return *reinterpret_cast<const uint4*>(p);
    const unsigned *r=reinterpret_cast<const unsigned*>(p);
    int second=g+8<=used;
    return {r[0],r[second],r[2],r[2+second]};
}

__device__ __forceinline__ void mma(float4 &acc,uint4 a,unsigned b0,unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(acc.x),"+f"(acc.y),"+f"(acc.z),"+f"(acc.w)
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}

template<int N,bool Counted=false,bool Complete=false,bool Summary=false>
__device__ __forceinline__ void write_scores(const float4 (&acc)[N],int warp,int first,
                                              int last,int end,int stride,float *scores,unsigned (*bins)[129]=nullptr,
                                              unsigned *marks=nullptr) {
    unsigned best=255,bits=0;
    int lane=threadIdx.x&31;
    int key=warp+(lane>>2)+(lane&1)*8;
    int odd=(lane>>1)&1;
    size_t dst=size_t(first+(Counted?odd:0))*stride+key;
    #pragma unroll
    for(int j=0;j<N;j++) {
        int row=2*j+odd;
        float left=fmaxf(acc[j].x,0.f)+fmaxf(acc[j].y,0.f);
        float right=fmaxf(acc[j].z,0.f)+fmaxf(acc[j].w,0.f);
        float other=__shfl_xor_sync(0xffffffff,lane&1?left:right,1);
        float sum=(lane&1?right:left)+other;
        if(Complete || (first+row<=last && (key+1)*4<=end+first+row-last+1)) {
            if constexpr(Counted) {
                int bin=score_bin(sum);
                atomicAdd(bins[row]+(bin>>1),1u<<((bin&1)*16));
                if constexpr(Summary) {
                    static_assert(N==8 && Complete);
                    best=min(best,unsigned(bin));
                    if(j&1) {
                        bits|=__reduce_min_sync(0xffffffff,best)<<(4*(j-1));
                        best=255;
                    }
                }
            }
            scores[dst+(Counted?2*j:row)*stride]=sum;
        }
    }
    if constexpr(Summary)
        if(!lane) marks[(size_t(first/16)*gridDim.y+blockIdx.y)*256+warp%4096/16]=bits;
}

template<int Tile>
__global__ void tensor_scores(const Row *__restrict__ rows,const int *__restrict__ pages,
                              const BF *__restrict__ keys,const float *__restrict__ ix,
                              int len,int stride,float *__restrict__ scores) {
    const int lane=threadIdx.x&31,x=lane&3,g=lane>>2;
    const int first=blockIdx.z*len+blockIdx.x*Tile,last=min(first+Tile,(int(blockIdx.z)+1)*len)-1;
    const int start=blockIdx.y*64,warp=start+(threadIdx.x>>5)*16;
    Row r=rows[last];
    int limit=(r.pos+1)/4;
    if(warp>=limit || limit<=512) return;
    const BF *key=keys+size_t(pages[r.slot*4096+blockIdx.y])*64*128;
    int used=limit-1-warp;
    const BF *p=key+(warp-start)*128+min(g,used)*256+8*x;
    float4 acc[Tile/2]={};
    constexpr int steps=Tile==2?2:4;
    #pragma unroll steps
    for(int k=0;k<128;k+=16){
        uint4 v=key_tile(p+2*k,used,g);
        #pragma unroll
        for(int j=0;j<Tile/2;j++) {
            int row=min(first+2*j+(g>>2),last);
            const float *u=ix+row*640+(g&3)*128+k+4*x;
            uint4 qv=*reinterpret_cast<const uint4*>(u);
            mma(acc[j],v,qv.x,qv.y);
            mma(acc[j],v,qv.z,qv.w);
        }
    }
    write_scores(acc,warp,first,last,r.pos,stride,scores);
}

__device__ __forceinline__ void save_bins(unsigned (*bins)[129],int first,int last,int w,int *hist) {
    int lane=threadIdx.x&31;
    __syncthreads();
    #pragma unroll 1
    for(int j=w;first+j<=last;j+=8) {
        int carry=0;
        int *dst=hist+((first+j)*gridDim.y+blockIdx.y)*256;
        #pragma unroll
        for(int k=0;k<8;k++) {
            unsigned bits=bins[j][16*k+lane/2];
            int cnt=lane%2?bits>>16:bits&65535u;
            int value=carry+inclusive_count(cnt);
            dst[k*32+lane]=value;
            carry=__shfl_sync(0xffffffff,value,31);
        }
    }
}

template<int Repeat,int Parallel,int Unroll,bool Counted=false>
__global__ void matrix_scores(const Row *__restrict__ rows,const int *__restrict__ pages,
                       const BF *__restrict__ keys,const float *__restrict__ ix,
                       int len,int stride,float *__restrict__ scores,int *__restrict__ hist=nullptr) {
    __shared__ __align__(16) float sm[64][144];
    __shared__ unsigned bins[Counted?16:1][129];
    int lane=threadIdx.x&31,x=lane&3,g=lane>>2,w=threadIdx.x>>5;
    int first=blockIdx.z*len+blockIdx.x*16,last=min(first+16,(int(blockIdx.z)+1)*len)-1;
    constexpr int extent=128*Repeat*Parallel;
    int base=blockIdx.y*extent;
    Row r=rows[last];
    int limit=(r.pos+1)/4;
    if(limit<=512) return;
    if(base>=limit) {
        if constexpr(Counted)
            for(int j=first;j<=last;j++) hist[(j*gridDim.y+blockIdx.y)*256+threadIdx.x]=0;
        return;
    }
    if constexpr(Counted) {
        static_assert(extent==4096);
        #pragma unroll
        for(int k=0;k<8;k++) bins[2*k+int(threadIdx.x/128)][threadIdx.x%128]=0;
    }
    const float *src=ix+(w&3)*128+lane*4;
    #pragma unroll
    for(int j=0;j<8;j++) {
        int row=min(first+(w>>2)+2*j,last);
        __pipeline_memcpy_async(sm[w+j*8]+lane*4,src+row*640,16);
    }
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();
    #pragma unroll 1
    for(int rep=0;rep<Repeat;rep++){
        int warp=base+(w+rep*8)*16*Parallel;
        if(warp>=limit) break;
        int offset=pages[r.slot*4096+(warp>>6)]*64+(warp&63);
        const BF *panel=keys+size_t(offset)*128+8*x;
        if(warp+Parallel*16<=limit){
            const BF *p=panel+g*256;
            float4 acc[Parallel][8]={};
            #pragma unroll Unroll
            for(int k=0;k<128;k+=16) {
                uint4 v[Parallel];
                #pragma unroll
                for(int b=0;b<Parallel;b++) v[b]=*reinterpret_cast<const uint4*>(p+2048*b+2*k);
                #pragma unroll
                for(int j=0;j<8;j++){
                    uint4 qv=*reinterpret_cast<const uint4*>(sm[8*j+g]+k+x*4);
                    #pragma unroll
                    for(int b=0;b<Parallel;b++) {
                        mma(acc[b][j],v[b],qv.x,qv.y);
                        mma(acc[b][j],v[b],qv.z,qv.w);
                    }
                }
            }
            if(Counted && first+15==last && (warp+Parallel*16)*4<=r.pos+1+first-last) {
                #pragma unroll
                for(int b=0;b<Parallel;b++) write_scores<8,Counted,true>(acc[b],warp+b*16,first,last,r.pos,stride,scores,bins);
            } else {
                #pragma unroll
                for(int b=0;b<Parallel;b++) write_scores<8,Counted>(acc[b],warp+b*16,first,last,r.pos,stride,scores,bins);
            }
        } else {
            #pragma unroll 1
            for(int b=0;b<Parallel && warp+b*16<limit;b++) {
                int used=limit-1-warp-b*16;
                const BF *p=panel+2048*b+min(g,used)*256;
                float4 acc[8]={};
                #pragma unroll 1
                for(int k=0;k<128;k+=16) {
                    uint4 v=key_tile(p+2*k,used,g);
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        uint4 qv=*reinterpret_cast<const uint4*>(sm[8*j+g]+k+x*4);
                        mma(acc[j],v,qv.x,qv.y);
                        mma(acc[j],v,qv.z,qv.w);
                    }
                }
                write_scores<8,Counted>(acc,warp+b*16,first,last,r.pos,stride,scores,bins);
            }
        }
    }
    if constexpr(Counted) {
        save_bins(bins,first,last,w,hist);
    }
}

}

#ifdef PERENCE_HOPPER
#include "../../perence-h100/kernels/index.cuh"
#endif

inline bool launch_scores(cudaStream_t stream,const Row *rows,const int *pages,const BF *keys,
                          const float *ix,int m,int len,int stride,float *scores,bool classify=false,
                          unsigned *marks=nullptr) {
    if(len>=16) {
        dim3 grid((len+15)/16,1,m/len);
        size_t threshold=stride<16384?3u<<23:1u<<24;
        if(classify && stride>4096 && size_t(m)*stride>=threshold) {
            int *hist=reinterpret_cast<int*>(scores+size_t(stride)*m);
            grid.y=(stride+4095)/4096;
#ifdef PERENCE_HOPPER
            if(marks) sparse80::group_scores<true><<<grid,256,0,stream>>>(rows,pages,keys,ix,len,stride,scores,hist,marks);
            else sparse80::group_scores<false><<<grid,256,0,stream>>>(rows,pages,keys,ix,len,stride,scores,hist,nullptr);
#else
            sparse80::matrix_scores<16,2,2,true><<<grid,256,0,stream>>>(rows,pages,keys,ix,len,stride,scores,hist);
#endif
            return true;
        }
        if(m>=256 && stride>=65536) {
            grid.y=(stride+1023)/1024;
            sparse80::matrix_scores<8,1,4><<<grid,256,0,stream>>>(rows,pages,keys,ix,len,stride,scores);
        } else if(size_t(m)*stride>=(1<<20)) {
            grid.y=(stride+255)/256;
            sparse80::matrix_scores<1,2,2><<<grid,256,0,stream>>>(rows,pages,keys,ix,len,stride,scores);
        } else {
            grid.y=(stride+127)/128;
            sparse80::matrix_scores<1,1,4><<<grid,256,0,stream>>>(rows,pages,keys,ix,len,stride,scores);
        }
    } else if(len>=4)
        sparse80::tensor_scores<8><<<dim3((len+7)/8,stride/64,m/len),128,0,stream>>>(rows,pages,keys,ix,len,stride,scores);
    else
        sparse80::tensor_scores<2><<<dim3((len+1)/2,stride/64,m/len),128,0,stream>>>(rows,pages,keys,ix,len,stride,scores);
    return false;
}

namespace sparse80 {

constexpr int candidate_limit=2048;

__device__ __forceinline__ void add_bin(int *counts,float value) {
    atomicAdd(counts+score_bin(value),1);
}

struct alignas(16) Candidates {
    int count;
    unsigned cut;
    int starts[64];
    int rank;
    alignas(16) int ids[candidate_limit];
    float values[candidate_limit];
};

__global__ void histograms(const Row *rows,const float *scores,int stride,int *histogram) {
    __shared__ int bins[8][256],sums[8];
    int t=threadIdx.x,lane=t%32,warp=t/32;
    int row=blockIdx.y,base=blockIdx.x*4096,n=(rows[row].pos+1)/4;
    if(n<=512) return;
    int *dst=histogram+(row*gridDim.x+blockIdx.x)*256;
    if(base>=n){ dst[t]=0; return; }
    #pragma unroll
    for(int j=0;j<8;j++) bins[j][t]=0;
    __syncthreads();
    const float4 *s=reinterpret_cast<const float4*>(scores+size_t(row)*stride+base);
    if(base+4096<=n) {
        #pragma unroll
        for(int k=0;k<4;k++) {
            float4 v=s[t+256*k];
            add_bin(bins[warp],v.x);
            add_bin(bins[warp],v.y);
            add_bin(bins[warp],v.z);
            add_bin(bins[warp],v.w);
        }
    } else {
        for(int p=base+t;p<n;p+=256) add_bin(bins[warp],scores[size_t(row)*stride+p]);
    }
    __syncthreads();
    int count=0;
    #pragma unroll
    for(int j=0;j<8;j++) count+=bins[j][t];
    int running=inclusive_count(count);
    if(lane==31) sums[warp]=running;
    __syncthreads();
    int scan=inclusive_count(lane<8?sums[lane]:0);
    int before=__shfl_sync(0xffffffff,scan,max(0,warp-1));
    dst[t]=running+(warp?before:0);
}

__global__ void cutoffs(const Row *rows,const int *histogram,int tiles,Candidates *sets) {
    int row=blockIdx.x,t=threadIdx.x;
    if((rows[row].pos+1)/4<=512) return;
    __shared__ int sums[256],which;
    const int *src=histogram+row*tiles*256;
    int count=0;
    #pragma unroll 8
    for(int j=0;j<tiles;j++) count+=src[j*256+t];
    sums[t]=count;
    __syncthreads();
    Candidates &set=sets[row];
    if(count>=512 && (!t || sums[t-1]<512)) {
        which=t;
        set.rank=t>0 && t<254?512-sums[t-1]:0;
        set.count=!sums[254]?0:count;
        set.cut=t==255?0u:t==254?1u:unsigned(4351-t)<<18;
    }
    __syncthreads();
    if(t<32) {
        int lo=t<tiles?src[t*256+which]:0;
        int hi=t+32<tiles?src[(t+32)*256+which]:0;
        int a=inclusive_count(lo),b=inclusive_count(hi)+__shfl_sync(0xffffffff,a,31);
        if(t<tiles) set.starts[t]=a-lo;
        if(t+32<tiles) set.starts[t+32]=b-hi;
    }
}

__device__ __forceinline__ int exclusive(int value,int *sums) {
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    int prefix=inclusive_count(value);
    if(lane==31) sums[warp]=prefix;
    __syncthreads();
    int total=inclusive_count(lane<8?sums[lane]:0);
    int prior=__shfl_sync(0xffffffff,total,max(0,warp-1));
    return (warp?prior:0)+prefix-value;
}

__global__ void compact(const Row *rows,const float *scores,int stride,Candidates *sets,
                        const unsigned *marks=nullptr) {
    constexpr int Slots=16;
    int row=blockIdx.y,n=(rows[row].pos+1)/4;
    int base=blockIdx.x*4096;
    if(n<=512 || base>=n) return;
    Candidates &set=sets[row];
    int count=set.count;
    if(!count || count>candidate_limit) return;
    int start=set.starts[blockIdx.x];
    if(start==((blockIdx.x+1<gridDim.x)?set.starts[blockIdx.x+1]:count)) return;
    int t=threadIdx.x;
    const float *s=scores+size_t(row)*stride;
    int first=base+t*Slots;
    unsigned selected=0,cut=set.cut;
    bool read=true;
#ifdef PERENCE_HOPPER
    if(marks && n>=base+4100 && row/16*16+16<=gridDim.y) {
        unsigned packed=marks[(size_t(row/16)*gridDim.x+blockIdx.x)*256+t];
        read=((packed>>(row%16/4*8))&255)<=(4351-(cut>>18));
    }
#endif
    if(read && first+Slots<=n) {
        #pragma unroll
        for(int j=0;j<Slots;j+=4) {
            float4 v=*reinterpret_cast<const float4*>(s+first+j);
            selected|=unsigned(magnitude(v.x)>=cut)<<j;
            selected|=unsigned(magnitude(v.y)>=cut)<<(j+1);
            selected|=unsigned(magnitude(v.z)>=cut)<<(j+2);
            selected|=unsigned(magnitude(v.w)>=cut)<<(j+3);
        }
    } else if(read) {
        #pragma unroll 1
        for(int j=0;first+j<n;j++) selected|=unsigned(magnitude(s[first+j])>=cut)<<j;
    }
    __shared__ int sums[8];
    int dst=start+exclusive(__popc(selected),sums);
    while(selected) {
        int p=first+__ffs(selected)-1;
        set.ids[dst]=p;
        set.values[dst]=s[p];
        selected&=selected-1;
        dst++;
    }
}

template<int Slots,int Bits=8>
__device__ __forceinline__ void rank_local(const float *scores,int n,int *out,
                                           const int *ids=nullptr,unsigned cut=0,int rank=512) {
    constexpr int Count=1<<Bits;
    int t=threadIdx.x,first=t*Slots;
    unsigned data[Slots]={};
    if(first+Slots<=n) {
        #pragma unroll
        for(int j=0;j<Slots;j+=4) {
            float4 v=*reinterpret_cast<const float4*>(scores+first+j);
            data[j]=magnitude(v.x);
            data[j+1]=magnitude(v.y);
            data[j+2]=magnitude(v.z);
            data[j+3]=magnitude(v.w);
        }
    } else {
        #pragma unroll
        for(int j=0;j<Slots;j++) if(first+j<n) data[j]=magnitude(scores[first+j]);
    }
    __shared__ int bins[Count],sums[8],target;
    __shared__ unsigned prefix;
    unsigned mask=Bits==6?0xfffc0000u:0;
    #pragma unroll
    for(int bit=Bits==6?12:24;bit>=0;bit-=Bits) {
        if(t<Count) bins[t]=0;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<Slots;j++) if((data[j]&mask)==cut)
            atomicAdd(bins+((data[j]>>bit)&(Count-1)),1);
        __syncthreads();
        if constexpr(Bits==6) {
            if(t<32) {
                int hi=63-t*2,a=bins[hi],sum=a+bins[hi-1];
                int left=rank-inclusive_count(sum)+sum;
                if(left>0 && left<=sum) {
                    prefix=cut|(unsigned(hi-(left>a))<<bit);
                    target=left>a?left-a:left;
                }
            }
        } else {
            int total=bins[255-t],left=rank-exclusive(total,sums);
            if(left>0 && left<=total) {
                prefix=cut|(unsigned(255-t)<<bit);
                target=left;
            }
        }
        __syncthreads();
        mask|=unsigned(Count-1)<<bit;
        cut=prefix;
        rank=target;
    }
    int count=0;
    #pragma unroll
    for(int j=0;j<Slots;j++) count+=data[j]>cut?65536:int(data[j]==cut);
    int before=exclusive(count,sums);
    int greater=before>>16,tied=before&65535;
    #pragma unroll
    for(int j=0;j<Slots;j++) {
        if(data[j]>cut || (data[j]==cut && tied<rank))
            out[greater+min(tied,rank)]=ids?ids[first+j]:first+j;
        greater+=data[j]>cut;
        tied+=data[j]==cut;
    }
}

__device__ __forceinline__ bool rank_repeated(const float *scores,int n,unsigned cut,int *out) {
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    int span=(n+1023)/1024*128,first=warp*span,last=min(n,first+span);
    __shared__ unsigned maxima[8];
    __shared__ int larger[8],same[8];
    unsigned upper=!cut?1u:cut==1?4098u<<18:cut==4351u<<18?0x80000000u:cut+(1u<<18);
    #pragma unroll 1
    for(int step=0;step<2;step++) {
        int greater=0,count[4]={};
        unsigned best[4]={};
        #pragma unroll 4
        for(int j=first+4*lane;j<last;j+=128) {
            float4 v=*reinterpret_cast<const float4*>(scores+j);
            unsigned val[]={magnitude(v.x),magnitude(v.y),magnitude(v.z),magnitude(v.w)};
            #pragma unroll
            for(int k=0;k<4;k++) if(j+k<last) {
                unsigned u=val[k];
                greater+=u>=upper;
                u=u<upper?u:0u;
                count[k]=u>best[k]?1:count[k]+int(val[k]==best[k]);
                best[k]=max(best[k],u);
            }
        }
        unsigned value=__reduce_max_sync(0xffffffff,max(max(best[0],best[1]),max(best[2],best[3])));
        int hits=0;
        #pragma unroll
        for(int k=0;k<4;k++) if(best[k]==value) hits+=count[k];
        hits=__reduce_add_sync(0xffffffff,hits);
        greater=__reduce_add_sync(0xffffffff,greater);
        if(!lane) {maxima[warp]=value;larger[warp]=greater;same[warp]=hits;}
        __syncthreads();
        unsigned u=lane<8?maxima[lane]:0;
        unsigned threshold=__reduce_max_sync(0xffffffff,u);
        int a=lane<8?larger[lane]:0,b=lane<8 && u==threshold?same[lane]:0;
        int g=inclusive_count(a),e=inclusive_count(b);
        int rank=512-__shfl_sync(0xffffffff,g,7);
        if(rank<=__shfl_sync(0xffffffff,e,7)) {
            int ties=__shfl_sync(0xffffffff,e-b,warp);
            int offset=__shfl_sync(0xffffffff,g-a,warp)+min(ties,rank);
            int stop=__shfl_sync(0xffffffff,g+min(e,rank),warp);
            int higher=offset-min(ties,rank);
            for(int j=first;j<last && offset<stop;j+=512) {
                float4 batch[4];
                #pragma unroll
                for(int r=0;r<4;r++) {
                    int p=j+128*r+lane*4;
                    batch[r]=p<last?*reinterpret_cast<const float4*>(scores+p):float4{};
                }
                #pragma unroll
                for(int r=0;r<4;r++) {
                    int p=j+128*r+lane*4;
                    float4 v=batch[r];
                    unsigned val[]={magnitude(v.x),magnitude(v.y),magnitude(v.z),magnitude(v.w)};
                    int take=0;
                    #pragma unroll
                    for(int k=0;k<4;k++) if(p+k<last)
                        take+=val[k]>threshold?256:int(val[k]==threshold);
                    if(!__any_sync(0xffffffff,take>(ties>=rank?4:0))) continue;
                    int scan=inclusive_count(take);
                    int before=scan-take;
                    int a0=higher+(before>>8),b0=ties+(before&255);
                    #pragma unroll
                    for(int k=0;k<4;k++) if(p+k<last) {
                        if(val[k]>threshold || (val[k]==threshold && b0<rank))
                            out[a0+min(b0,rank)]=p+k;
                        a0+=val[k]>threshold;
                        b0+=val[k]==threshold;
                    }
                    int total=__shfl_sync(0xffffffff,scan,31);
                    higher+=total>>8;
                    ties+=total&255;
                    offset=higher+min(ties,rank);
                }
            }
            return true;
        }
        upper=threshold;
        __syncthreads();
    }
    return false;
}

}

__global__ void select_groups(const Row *rows,const float *scores,int stride,int *top,
                              const sparse80::Candidates *sets=nullptr) {
    using namespace sparse80;
    int i=blockIdx.x,t=threadIdx.x,n=(rows[i].pos+1)/4;
    if(n<=512) return;
    const float *s=scores+size_t(i)*stride;
    int *dst=top+i*512;
    if(sets && sets[i].count<=candidate_limit) {
        const Candidates &set=sets[i];
        if(!set.count || set.count==512) {
            dst[t]=set.count?set.ids[t]:t;
            dst[t+256]=set.count?set.ids[t+256]:t+256;
        } else if(set.rank) rank_local<8,6>(set.values,set.count,dst,set.ids,set.cut,set.rank);
        else rank_local<8>(set.values,set.count,dst,set.ids);
        return;
    }
    if(n<=4096) {
        if(n<=1024) rank_local<4>(s,n,dst);
        else if(n<=2048) rank_local<8>(s,n,dst);
        else rank_local<16>(s,n,dst);
        return;
    }
    if(sets && rank_repeated(s,n,sets[i].cut,dst)) return;
    __shared__ int bins[256],target;
    __shared__ unsigned prefix;
    bool known=sets && sets[i].rank;
    unsigned mask=known?0xfffc0000u:0,threshold=known?sets[i].cut:0;
    int rank=known?sets[i].rank:512;
    #pragma unroll 1
    for(int bit=known?16:24;bit>=0;bit-=8) {
        bins[t]=0;
        __syncthreads();
        for(int j=t;j<n;j+=256) {
            unsigned u=sparse80::magnitude(s[j]);
            if((u&mask)==threshold) {
                unsigned digit=(u>>bit)&255;
                unsigned peers=__match_any_sync(__activemask(),digit);
                if(__ffs(peers)==1+(t&31)) atomicAdd(bins+digit,__popc(peers));
            }
        }
        __syncthreads();
        if(t<32){
            int base=255-8*t,total=0;
            #pragma unroll
            for(int j=0;j<8;j++) total+=bins[base-j];
            int left=rank-(inclusive_count(total)-total);
            if(left>0 && left<=total) {
                #pragma unroll
                for(int j=0;j<8;j++){
                    int count=bins[base-j];
                    if(left>0 && left<=count) {
                        prefix=threshold | (unsigned(base-j)<<bit);
                        target=left;
                    }
                    left-=count;
                }
            }
        }
        mask|=255u<<bit;
        __syncthreads();
        threshold=prefix;
        rank=target;
    }
    int lane=t&31,warp=t/32;
    int size=(n+255)/256*32;
    int lo=warp*size,hi=min(lo+size,n);
    int greater=0,equal=0;
    for(int j=lo+lane;j<hi;j+=32) {
        unsigned u=sparse80::magnitude(s[j]);
        greater+=u>threshold;
        equal+=u==threshold;
    }
    greater=inclusive_count(greater);
    equal=inclusive_count(equal);
    if(lane==31){bins[warp]=greater;bins[warp+8]=equal;}
    __syncthreads();
    if(t<32){
        int a=t<8?bins[t]:0,b=t<8?bins[t+8]:0;
        int before=inclusive_count(a)-a,tied=inclusive_count(b)-b;
        if(t<8) { bins[t]=before+min(tied,rank);bins[t+8]=tied; }
    }
    __syncthreads();
    int offset=bins[warp],ties=bins[warp+8];
    unsigned lower=(1u<<lane)-1;
    for(int j=lo;j<hi;j+=32){
        int col=j+lane;
        unsigned u=col<hi?sparse80::magnitude(s[col]):0;
        unsigned tied=__ballot_sync(0xffffffff,col<hi && u==threshold);
        bool select=col<hi && (u>threshold || (u==threshold && ties+__popc(tied&lower)<rank));
        unsigned take=__ballot_sync(0xffffffff,select);
        if(select) dst[offset+__popc(take&lower)]=col;
        offset+=__popc(take);
        ties+=__popc(tied);
    }
}

inline constexpr int summary_words(int stride) {
#ifdef PERENCE_HOPPER
    return stride>=32768?16:0;
#else
    return 0;
#endif
}

inline constexpr size_t selection_words(int m,int stride) {
    if(stride<=4096) return 0;
    return size_t(m)*(((stride+4095)/4096)*(256+summary_words(stride))+sizeof(sparse80::Candidates)/4);
}

inline unsigned *score_summary(float *scores,int m,int len,int stride) {
    int width=summary_words(stride);
    if(!width || m!=len || m<16 || size_t(m)*stride<(1u<<24)) return nullptr;
    auto end=scores+size_t(m)*stride+selection_words(m,stride);
    return reinterpret_cast<unsigned*>(end)-size_t(m)*((stride+4095)/4096)*width;
}

#ifdef PERENCE_HOPPER
inline constexpr size_t score_budget=612ull<<18;

inline constexpr int score_panel(int stride) {
    int align=stride<=16384?512:128;
    return std::min(8192,int(score_budget/(stride+selection_words(1,stride)))/align*align);
}

inline size_t attention_words(int capacity,int chunk) {
    int stride=capacity/4;
    return std::max(size_t(2<<20),std::min(score_budget,size_t(chunk)*(stride+selection_words(1,stride))));
}
#else
inline constexpr int score_panel(int stride) {
    if(stride<=8192) return 8192;
    if(stride<=16384) return 4096;
    if(stride<=32768) return 2048;
    if(stride<=131072) return 1024;
    return 512;
}

inline size_t attention_words(int capacity,int chunk) {
    size_t peak=2<<20;
    for(int end:{8192,16384,32768,131072,262144}) {
        int stride=std::min(capacity/4,end);
        int panel=std::min(chunk,score_panel(stride));
        peak=std::max(peak,size_t(panel)*stride+selection_words(panel,stride));
        if(stride==capacity/4) break;
    }
    return peak;
}
#endif

inline void launch_select(cudaStream_t stream,const Row *rows,float *scores,int m,int stride,int *top,
                          bool counted=false,const unsigned *marks=nullptr) {
    using namespace sparse80;
    Candidates *sets=nullptr;
    if(stride>4096) {
        int tiles=(stride+4095)/4096;
        int *histogram=reinterpret_cast<int*>(scores+size_t(stride)*m);
        sets=reinterpret_cast<Candidates*>(histogram+size_t(m)*tiles*256);
        if(!counted) histograms<<<dim3(tiles,m),256,0,stream>>>(rows,scores,stride,histogram);
        cutoffs<<<m,256,0,stream>>>(rows,histogram,tiles,sets);
        compact<<<dim3(tiles,m),256,0,stream>>>(rows,scores,stride,sets,counted?marks:nullptr);
    }
    select_groups<<<m,256,0,stream>>>(rows,scores,stride,top,sets);
}

inline int index_width(int m,int stride) {
    return m<=1024 && stride<=512?128:640;
}

inline void launch_index(cudaStream_t stream,const Row *rows,const int *pages,float *ix,
                         const BF *qn,const BF *kn,BF *raw,BF *blocks,int m,int len,
                         int stride,float *scores,int *top,int width=640) {
    if(!len || len>8) compress_keys<<<m,128,0,stream>>>(rows,pages,raw,kn,blocks,ix,len,width);
    index_store<<<dim3(stride>512?5:1,m),128,0,stream>>>(rows,pages,ix,qn,kn,raw,blocks,len,width);
    if(stride<=512 || !len) return;
    int panel=score_panel(stride);
    for(int i=0;i<m;) {
        int count=len>panel?std::min(panel,len-i%len):std::min((panel/len)*len,m-i);
        int extent=std::min(count,len);
        auto marks=score_summary(scores,count,extent,stride);
        bool counted=launch_scores(stream,rows+i,pages,blocks,ix+i*640,count,extent,stride,scores,true,marks);
        launch_select(stream,rows+i,scores,count,stride,top+i*512,counted,marks);
        i+=count;
    }
}

namespace sparse80 {

__device__ __forceinline__ unsigned transpose8(unsigned x) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0,%1;":"=r"(v):"r"(x));
    return v;
}

template<bool Transpose>
__device__ __forceinline__ uint4 load16(const BF *s,int k) {
    int lane=threadIdx.x%32;
    int row=Transpose ? (lane%8+lane/16*8) : lane%16;
    int col=Transpose ? (lane%16)/8 : lane/16;
    const BF *p=s+row*256+((2*k+col)^(lane%8))*8;
    unsigned ptr=unsigned(__cvta_generic_to_shared(p));
    uint4 x;
    if constexpr(Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                     :"=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w):"r"(ptr));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     :"=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w):"r"(ptr));
    return x;
}

__device__ __forceinline__ int group_start(const int *pages,const int *selected,int slot,
                                            int begin,int groups,int n) {
    int j=begin+(threadIdx.x%4)*4;
    int logical=j>=n?0:(groups<=512?j:(j<2048?selected[j/4]*4:groups*4));
    return physical(pages,slot,logical);
}

template<class Cache>
__device__ __forceinline__ void read_kv(BF *to,Cache cache,int pos,int lane) {
    if constexpr(std::is_pointer_v<Cache>)
        __pipeline_memcpy_async(to,cache+size_t(pos)*1024+lane*8,16);
    else cache.copy(to,pos,lane);
}

template<bool Contiguous,class Cache>
__device__ __forceinline__ void stage16(BF *to,Cache cache,int group,int count) {
    int lane=threadIdx.x%32;
    #if __CUDA_ARCH__ >= 900
    #pragma unroll 2
    #else
    #pragma unroll
    #endif
    for(int g=0;g<4;g++) {
        int start=Contiguous?group:__shfl_sync(0xffffffff,group,g);
        #pragma unroll
        for(int j=0;j<4;j++){
            int row=4*g+j;
            int pos=start+(row<count?(Contiguous?row:j):0);
            read_kv(to+row*256+(lane^(row%8))*8,cache,pos,lane);
        }
    }
    __pipeline_commit();
}

template<int Warps,class Cache>
__device__ __forceinline__ void fetch_dense(BF *tile,Cache cache,int token,int valid) {
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    #pragma unroll
    for(int j=0;j<16;j+=Warps) {
        int row=j+warp;
        BF *dst=tile+row*256+(lane^(row&7))*8;
        int pos=token+(row<valid?row:0);
        read_kv(dst,cache,pos,lane);
        read_kv(dst+4096,cache+512,pos,lane);
    }
    __pipeline_commit();
}

template<bool Staged>
__device__ __forceinline__ void finish_short(float *tile,const float4 (&out)[16],float2 a,float2 b,
                                             const float *gate,float *dst,int n) {
    __shared__ float2 summary[8][4];
    __shared__ float scales[8][4];
    int t=threadIdx.x,part=t/32,head=t%4*2,g=t%32/4;
    if(!g) {
        summary[head][part]=a;
        summary[head+1][part]=b;
    }
    constexpr int step=Staged?1:8;
    float *partial=tile+part*4096+head*260+(Staged?2*g:g);
    #pragma unroll
    for(int j=0;j<16;j++) {
        auto v=out[j];
        partial[j*16]=v.x;
        partial[j*16+260]=v.y;
        partial[j*16+step]=v.z;
        partial[j*16+260+step]=v.w;
    }
    __syncthreads();
    if(t<32) {
        int h=t/4,p=t%4;
        float2 v=summary[h][p];
        float best=v.x;
        #pragma unroll
        for(int j=2;j;j/=2) best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,j));
        float s=__expf(v.x-best),total=s*v.y;
        #pragma unroll
        for(int j=2;j;j/=2) total+=__shfl_xor_sync(0xffffffff,total,j);
        scales[h][p]=s/total;
    }
    __syncthreads();
    #pragma unroll
    for(int j=t;j<512;j+=128) {
        int h=j/64,c=j%64;
        auto *values=reinterpret_cast<const float4*>(tile)+h*65+c;
        float4 v{};
        #pragma unroll
        for(int p=0;p<4;p++) if(p*16<n) {
            auto z=values[p*1024];
            float s=scales[h][p];
            v.x=fmaf(s,z.x,v.x);
            v.y=fmaf(s,z.y,v.y);
            v.z=fmaf(s,z.z,v.z);
            v.w=fmaf(s,z.w,v.w);
        }
        auto w=load4(gate+h*512+c*4);
        *reinterpret_cast<float4*>(dst+j*4)={v.x*logistic(w.x),v.y*logistic(w.y),v.z*logistic(w.z),v.w*logistic(w.w)};
    }
}

__device__ __forceinline__ int split_count(int count,int parts) {
    return count/4<=512?min(4,parts):parts;
}

template<bool Split,int Warps=1,class Cache=const BF*>
__global__ void grouped(const Row *__restrict__ rows,const int *__restrict__ pages,
                        const float *__restrict__ qkv,const float *__restrict__ query,
                        Cache cache,const int *__restrict__ top,
                        float *__restrict__ output,float2 *__restrict__ stats,int len=1) {
    constexpr bool fused=Split && Warps>1,dense=!Split && Warps>1;
    constexpr bool staged=!dense && !std::is_pointer_v<Cache>;
    constexpr int width=dense?8192:4096;
    BF (*tile)[width];
    extern __shared__ __align__(16) unsigned short short_tiles[];
    if constexpr(fused) tile=reinterpret_cast<BF (*)[width]>(short_tiles)+(threadIdx.x/32)*2;
    else {
        __shared__ __align__(128) BF local[2][width];
        tile=local;
    }
    int lane=threadIdx.x&31,g=lane/4,x=lane%4;
    int b=blockIdx.x/2,h=blockIdx.x%2,limit=0;
    bool valid=true;
    if constexpr(dense) {
        int first=blockIdx.y*len+((gridDim.x-1-blockIdx.x)/2)*Warps;
        int last=min(int((blockIdx.y+1)*len),first+Warps)-1;
        int row=first+int(threadIdx.x>>5);
        b=min(row,last);
        limit=rows[last].pos+1;
        valid=row<=last;
    } else if(!Split && gridDim.z==2) {
        b=blockIdx.x;
        h=blockIdx.z;
    }
    Row r=rows[b];
    int count=r.pos+1,groups=count/4,n=min(groups,512)*4+count%4;
    auto kv=cache+h*256;
    const int *selected=top+b*512;
    int start=fused?threadIdx.x/32*16:Split?blockIdx.y*16:0;
    int slices=split_count(count,gridDim.y);
    if constexpr(Split && !fused) if(int(blockIdx.y)>=slices) return;
    int step=fused?Warps*16:Split?slices*16:16,group=0;
    float2 scales{};
    if constexpr(dense) fetch_dense<Warps>(tile[0],kv,physical(pages,r.slot,0),limit);
    else {
        if(start<n) {
            limit=n;
            group=fused?physical(pages,r.slot,start):group_start(pages,selected,r.slot,start,groups,n);
            if constexpr(staged) scales=kv.template stage<fused>(reinterpret_cast<int8_t*>(tile[0]),group,n-start);
            else stage16<fused>(tile[0],kv,group,n-start);
        } else if constexpr(!fused) return;
    }
    const float *q=query+b*4096+(h*8+g)*256+2*x;
    constexpr int Saved=fused && staged?4:0;
    uint4 data[16];
    auto local=reinterpret_cast<uint4*>(short_tiles);
    if constexpr(Saved) local+=4096+threadIdx.x;
    float4 out[16]={};
    #pragma unroll
    for(int j=0;j<16;j++){
        uint2 a=parts(q+j*16),v=parts(q+j*16+8);
        if(j<Saved) {
            unsigned addr=unsigned(__cvta_generic_to_shared(local+128*j));
            asm volatile("st.shared.v4.b32 [%0],{%1,%2,%3,%4};"
                ::"r"(addr),"r"(a.x),"r"(v.x),"r"(a.y),"r"(v.y):"memory");
        } else data[j]={a.x,v.x,a.y,v.y};
    }
    float z0=0,z1=0,p0=-CUDART_INF_F,p1=-CUDART_INF_F;
    for(int i=start;i<limit;i+=step) {
        BF *kt=tile[0],*vt=tile[1];
        float k0=0,k1=0,va=0,vb=0,vc=0,vd=0;
        if constexpr(staged) {
            int t=((i-start)/step)&1;
            kt=tile[t];
            k0=__shfl_sync(0xffffffff,scales.x,g);
            k1=__shfl_sync(0xffffffff,scales.x,g+8);
            va=__shfl_sync(0xffffffff,scales.y,2*x);
            vb=__shfl_sync(0xffffffff,scales.y,2*x+1);
            vc=__shfl_sync(0xffffffff,scales.y,2*x+8);
            vd=__shfl_sync(0xffffffff,scales.y,2*x+9);
            if(i+step<n) {
                group=fused?physical(pages,r.slot,i+step):group_start(pages,selected,r.slot,i+step,groups,n);
                scales=kv.template stage<fused>(reinterpret_cast<int8_t*>(tile[1-t]),group,n-i-step);
                __pipeline_wait_prior(1);
            } else __pipeline_wait_prior(0);
            __syncwarp();
        } else if constexpr(dense) {
            kt=tile[(i/16)&1];
            vt=kt+4096;
            if(i+16<limit) {
                int token=physical(pages,r.slot,i+16);
                fetch_dense<Warps>(tile[((i/16)&1)^1],kv,token,limit-i-16);
                __pipeline_wait_prior(1);
            } else __pipeline_wait_prior(0);
            __syncthreads();
        } else {
            stage16<fused>(vt,kv+512,group,n-i);
            __pipeline_wait_prior(1);
            __syncwarp();
        }
        float4 score={};
        #pragma unroll
        for(int j=0;j<16;j++){
            uint4 keys;
            if constexpr(staged) keys=Cache::get_key(reinterpret_cast<int8_t*>(kt),j,k0,k1);
            else keys=load16<false>(kt,j);
            uint4 packed;
            if(j<Saved) {
                unsigned addr=unsigned(__cvta_generic_to_shared(local+128*j));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];"
                    :"=r"(packed.x),"=r"(packed.y),"=r"(packed.z),"=r"(packed.w):"r"(addr):"memory");
            } else packed=data[j];
            mma(score,keys,packed.x,packed.y);
            mma(score,keys,packed.z,packed.w);
        }
        if constexpr(!dense && !staged) {
            __syncwarp();
            if(i+step<n) {
                group=fused?physical(pages,r.slot,i+step):group_start(pages,selected,r.slot,i+step,groups,n);
                stage16<fused>(kt,kv,group,n-i-step);
            }
        }
        score=scaled(score,0.0625f);
        if(i+g>=n) score.x=score.y=-CUDART_INF_F;
        if(i+g+8>=n) score.z=score.w=-CUDART_INF_F;
        float m0=fmaxf(p0,fmaxf(score.x,score.z));
        float m1=fmaxf(p1,fmaxf(score.y,score.w));
        #pragma unroll
        for(int d=16;d>=4;d/=2) {
            m0=fmaxf(m0,__shfl_xor_sync(0xffffffff,m0,d));
            m1=fmaxf(m1,__shfl_xor_sync(0xffffffff,m1,d));
        }
        float f0=__expf(p0-m0),f1=__expf(p1-m1);
        float a=__expf(score.x-m0),b0=__expf(score.y-m1);
        float c=__expf(score.z-m0),d=__expf(score.w-m1);
        z0=fmaf(z0,f0,a+c);
        z1=fmaf(z1,f1,b0+d);
        p0=m0;
        p1=m1;
        uint2 a0=packed(a,b0),a1=packed(c,d);
        uint4 weights={transpose8(a0.x),transpose8(a1.x),transpose8(a0.y),transpose8(a1.y)};
        if constexpr(!dense && !staged) {
            if(i+step<n) __pipeline_wait_prior(1);
            else __pipeline_wait_prior(0);
            __syncwarp();
        }
        #pragma unroll
        for(int j=0;j<16;j++) {
            uint4 values;
            if constexpr(staged) values=Cache::get_value(reinterpret_cast<int8_t*>(kt),j,va,vb,vc,vd);
            else values=load16<true>(vt,j);
            float4 &o=out[j];
            o.x*=f0;
            o.y*=f1;
            o.z*=f0;
            o.w*=f1;
            mma(o,values,weights.x,weights.y);
            mma(o,values,weights.z,weights.w);
        }
        if constexpr(dense) __syncthreads();
        else __syncwarp();
    }
    if(!valid) return;
    #pragma unroll
    for(int d=16;d>=4;d/=2){
        z0+=__shfl_xor_sync(0xffffffff,z0,d);
        z1+=__shfl_xor_sync(0xffffffff,z1,d);
    }
    int head=h*8+x*2;
    if constexpr(fused) {
        finish_short<staged>(reinterpret_cast<float*>(short_tiles),out,{p0,z0},{p1,z1},
                     qkv+b*9216+h*4096+256,output+b*4096+h*2048,n);
        return;
    } else if constexpr(Split) {
        int first=(b*16+head)*gridDim.y+blockIdx.y,second=first+gridDim.y;
        if(!g) {
            stats[first]={p0,z0};
            stats[second]={p1,z1};
        }
        #pragma unroll
        for(int j=0;j<16;j++) {
            float4 o=out[j];
            constexpr int shift=staged?1:8;
            int k=16*j+(staged?2*g:g);
            output[first*256+k]=o.x;
            output[second*256+k]=o.y;
            output[first*256+k+shift]=o.z;
            output[second*256+k+shift]=o.w;
        }
        return;
    }
    constexpr int gap=staged?1:8;
    int offset=staged?2*g:g;
    const float *gate=qkv+b*9216+head*512+256+offset;
    float *dst=output+b*4096+head*256+offset;
    #pragma unroll
    for(int j=0;j<16;j++) {
        float4 o=out[j];
        int k=16*j;
        dst[k]=o.x/z0*logistic(gate[k]);
        dst[k+256]=o.y/z1*logistic(gate[k+512]);
        dst[k+gap]=o.z/z0*logistic(gate[k+gap]);
        dst[k+256+gap]=o.w/z1*logistic(gate[k+512+gap]);
    }
}

__global__ void merge(const Row *rows,const float *qkv,const float *partial,
                      const float2 *stats,float *out,int parts) {
    int t=threadIdx.x,r=blockIdx.x;
    int count=rows[r/16].pos+1,n=min(split_count(count,parts),(count+15)/16);
    __shared__ float scales[32];
    if(t<32) {
        float2 v=t<n?stats[r*parts+t]:float2{-CUDART_INF_F,0.f};
        float best=v.x;
        #pragma unroll
        for(int j=16;j>0;j>>=1) best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,j));
        float s=__expf(v.x-best);
        float d=warp_sum(s*v.y);
        if(t<parts) scales[t]=s/d;
    }
    __syncthreads();
    float x=0;
    #pragma unroll 8
    for(int j=0;j<n;j++) x=fmaf(scales[j],partial[(r*parts+j)*256+t],x);
    out[r*256+t]=x*logistic(qkv[(r/16)*9216+(r%16)*512+256+t]);
}

template<class Cache>
inline void split_grouped(cudaStream_t stream,const Row *rows,const int *pages,const float *qkv,
                          const float *query,Cache cache,const int *top,float *out,int m,float *scratch,int parts=0) {
    if(!parts) parts=std::min(32,480/m);
    float2 *stats=reinterpret_cast<float2*>(scratch+m*16*parts*256);
    grouped<true><<<dim3(m*2,parts),32,0,stream>>>(rows,pages,qkv,query,cache,top,scratch,stats);
    merge<<<m*16,256,0,stream>>>(rows,qkv,scratch,stats,out,parts);
}

template<class Cache>
inline void short_attention(cudaStream_t stream,const Row *rows,const int *pages,const float *qkv,
                            const float *query,Cache cache,const int *top,float *out,int m,float *scratch) {
    constexpr int bytes=4*16384+(std::is_pointer_v<Cache> ? 0 : 4*2048);
    static const auto setup=cudaFuncSetAttribute(grouped<true,4,Cache>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    int full=setup==cudaSuccess && m>96?m:0;
    if(full) grouped<true,4><<<full*2,128,bytes,stream>>>(rows,pages,qkv,query,cache,top,out,nullptr);
    for(int i=full;i<m;i+=120) split_grouped(stream,rows+i,pages,qkv+i*9216,query+i*4096,cache,
        top+i*512,out+i*4096,std::min(m-i,120),scratch,4);
}

}

template<class Cache>
inline void launch_attention(cudaStream_t stream,const Row *rows,const int *pages,const float *qkv,
                             const float *query,Cache cache,const int *top,float *out,
                             int m,int len,int stride,float *scratch) {
    if(m<=240) {
        for(int i=0;i<m;i+=120) sparse80::split_grouped(stream,rows+i,pages,qkv+i*9216,query+i*4096,cache,
            top+i*512,out+i*4096,std::min(m-i,120),scratch);
    } else if(stride<=512 && len>=2) {
        if(m>=768 && len>=4 && (len>=16 || len%4==0))
            sparse80::grouped<false,4><<<dim3((len+3)/4*2,m/len),128,0,stream>>>(
                rows,pages,qkv,query,cache,top,out,nullptr,len);
        else
            sparse80::grouped<false,2><<<dim3((len+1)/2*2,m/len),64,0,stream>>>(
                rows,pages,qkv,query,cache,top,out,nullptr,len);
    } else {
        dim3 grid=stride>8192?dim3(m,1,2):dim3(m*2);
        sparse80::grouped<false><<<grid,32,0,stream>>>(rows,pages,qkv,query,cache,top,out,nullptr);
    }
}
