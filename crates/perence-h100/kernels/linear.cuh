#pragma once
#include "fp8.cuh"
#include "panel.cuh"

namespace hopper {

template<int Rows>
__device__ __forceinline__ void stage_small(unsigned dest,const int8_t *x,const int8_t *w,
                                            int m,int n,int k,int p) {
    int row=threadIdx.x/8,seg=threadIdx.x%8;
    int offset=p+seg*16;
    #pragma unroll
    for(int j=0;j<64;j+=16) {
        int c=blockIdx.x*64+j+row;
        copy16(dest+swizzle(j+row,seg),w+size_t(c<n?c:0)*k+offset,c<n);
    }
    #pragma unroll
    for(int j=0;j<Rows;j+=16) {
        if(Rows>=16 || row<Rows) {
            int r=row+j;
            copy16(dest+8192+swizzle(r,seg),x+(r<m?r:0)*k+offset,r<m);
        }
    }
}

template<int Rows>
__global__ __launch_bounds__(128)
void skinny(const int8_t *__restrict__ x,const float *__restrict__ xs,
            const int8_t *__restrict__ w,const float *__restrict__ ws,
            float *__restrict__ y,int m,int n,int k) {
    constexpr int Size=(64+Rows)*128;
    __shared__ __align__(1024) int8_t tile[3][Size];
    auto base=static_cast<unsigned>(__cvta_generic_to_shared(tile));
    float d[Rows/2]={};
    #pragma unroll
    for(int i=0;i<2;i++) {
        stage_small<Rows>(base+i*Size,x,w,m,n,k,i*128);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    unsigned read=0,write=2*Size;
    #pragma unroll 1
    for(int p=0;p<k;p+=128) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if(p+256<k) stage_small<Rows>(base+write,x,w,m,n,k,p+256);
        asm volatile("cp.async.commit_group;" ::: "memory");
        float product[Rows/2]={};
        multiply_tile(product,base+read,base+read+8192);
        #pragma unroll
        for(int j=0;j<Rows/2;j++) d[j]+=product[j];
        write=read;
        read=read==2*Size?0:read+Size;
    }
    int c0=blockIdx.x*64+(threadIdx.x>>5)*16+(threadIdx.x%32)/4;
    #pragma unroll
    for(int j=0;j<2;j++) {
        int c=c0+j*8;
        if(c>=n) continue;
        float weight=ws[c];
        #pragma unroll
        for(int i=0;i<Rows/8;i++) {
            #pragma unroll
            for(int t=0;t<2;t++) {
                int r=i*8+(threadIdx.x&3)*2+t;
                if(r<m) y[size_t(r)*n+c]=d[i*4+j*2+t]*(weight*xs[r]);
            }
        }
    }
}

template<bool Full>
__device__ __forceinline__ void stage64(unsigned dest,const int8_t *x,const int8_t *w,
                                        int m,int n,int k,int p) {
    int row=threadIdx.x/8,seg=threadIdx.x%8;
    #pragma unroll
    for(int i=0;i<64;i+=16) {
        int a=blockIdx.x*64+row+i,b=blockIdx.y*64+row+i;
        unsigned tile=dest+swizzle(row+i,seg);
        copy16(tile,x+size_t(Full || a<m?a:0)*k+p+seg*16,Full || a<m);
        copy16(tile+8192,w+size_t(Full || b<n?b:0)*k+p+seg*16,Full || b<n);
    }
}

__device__ __forceinline__ void bfmma(float (&d)[32],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32,%33,1,1,1,0,0;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
        : "l"(a),"l"(b) : "memory");
}

template<bool Full,bool Bfloat>
__device__ __forceinline__ void product_tile(const int8_t *x,const float *xs,const int8_t *w,const float *ws,
                                             float *y,int m,int n,int k) {
    __shared__ __align__(1024) int8_t tile[3][16384];
    auto base=static_cast<unsigned>(__cvta_generic_to_shared(tile));
    float d[32]={};
    #pragma unroll
    for(int i=0;i<2;i++) {
        stage64<Full>(base+i*16384,x,w,m,n,k,i*128);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    unsigned read=0,write=32768;
    #pragma unroll 1
    for(int p=0;p<k;p+=128) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if(p+256<k) stage64<Full>(base+write,x,w,m,n,k,p+256);
        asm volatile("cp.async.commit_group;" ::: "memory");
        if constexpr(Bfloat) {
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            #pragma unroll
            for(int j=0;j<4;j++) bfmma(d,descriptor(base+read+32*j),descriptor(base+read+8192+32*j));
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        } else {
            float product[32]={};
            multiply_tile(product,base+read,base+read+8192);
            #pragma unroll
            for(int j=0;j<32;j++) d[j]+=product[j];
        }
        write=read;
        read=read==32768?0:read+16384;
    }
    const int row0=blockIdx.x*64+(threadIdx.x>>5)*16+((threadIdx.x&31)>>2);
    const int col0=blockIdx.y*64+(threadIdx.x&3)*2;
    #pragma unroll
    for(int i=0;i<8;i++) {
        int c=col0+i*8;
        if(!Full && c>=n) continue;
        float2 s=Bfloat?make_float2(1.f,1.f):*reinterpret_cast<const float2*>(ws+c);
        #pragma unroll
        for(int j=0;j<2;j++) {
            int r=row0+8*j;
            if(!Full && r>=m) continue;
            float scale=Bfloat?1.f:xs[r];
            *reinterpret_cast<float2*>(y+size_t(r)*n+c)={d[i*4+2*j]*(scale*s.x),d[i*4+2*j+1]*(scale*s.y)};
        }
    }
}

template<bool Full>
__global__ __launch_bounds__(128)
void matrix_product(const int8_t *__restrict__ x,const float *__restrict__ xs,
                    const int8_t *__restrict__ w,const float *__restrict__ ws,
                    float *__restrict__ y,int m,int n,int k) {
    product_tile<Full,false>(x,xs,w,ws,y,m,n,k);
}

template<int Rows>
__device__ __forceinline__ void write_column(const float (&d)[Rows/4],const float *xs,const float *ws,
                                             float *y,int m,int n,int col) {
    float s=ws[col];
    #pragma unroll
    for(int i=0;i<Rows/8;i++) {
        #pragma unroll
        for(int j=0;j<2;j++) {
            int r=i*8+(threadIdx.x&3)*2+j;
            if(r<m) y[size_t(r)*n+col]=d[i*2+j]*(xs[r]*s);
        }
    }
}

template<int Rows>
__device__ __forceinline__ void gather_pair(unsigned base,const int8_t *x,const int8_t *w,int m,int k,int p) {
    const int row=threadIdx.x/8,seg=threadIdx.x&7;
    #pragma unroll
    for(int j=0;j<64;j+=16) {
        int t=row+j;
        int c=blockIdx.x*32+(t/16)*8+t%8;
        int part=t/8%2;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
             :: "r"(base+swizzle(t,seg)),"l"(w+size_t(c)*k+p+part*128+seg*16) : "memory");
    }
    if(!p) cudaGridDependencySynchronize();
    #pragma unroll
    for(int j=0;j<Rows*2;j+=16) {
        int t=row+j;
        int r=t%Rows;
        int part=t/Rows;
        copy16(base+8192+swizzle(t,seg),x+(r<m?r:0)*k+p+part*128+seg*16,r<m);
    }
}

template<int Rows>
__global__ __launch_bounds__(128)
void slice_product(const int8_t *__restrict__ x,const float *__restrict__ xs,const int8_t *__restrict__ w,
                   const float *__restrict__ ws,float *__restrict__ y,int m,int n,int k) {
    constexpr int Size=(64+Rows*2)*128;
    unsigned base;
    if constexpr(Rows<32) {
        __shared__ __align__(1024) int8_t tile[3][Size];
        base=unsigned(__cvta_generic_to_shared(tile));
    } else {
        extern __shared__ __align__(1024) int8_t tiles[];
        base=unsigned(__cvta_generic_to_shared(tiles));
        int row=blockIdx.y*Rows;
        x+=row*k;
        xs+=row;
        y+=row*n;
        m=min(Rows,m-row);
    }
    constexpr int Step=256;
    #pragma unroll
    for(int i=0;i<2;i++) {
        gather_pair<Rows>(base+i*Size,x,w,m,k,i*Step);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    int group=threadIdx.x%32/4;
    int col=blockIdx.x*32+(threadIdx.x>>5)*8+group;
    float d[Rows/4]={};
    int read=0,write=Size*2;
    #pragma unroll 1
    for(int p=0;p<k;p+=Step) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if(p+2*Step<k) gather_pair<Rows>(base+write,x,w,m,k,p+2*Step);
        asm volatile("cp.async.commit_group;" ::: "memory");
        float slice[Rows]={};
        multiply_tile(slice,base+read,base+read+8192);
        #pragma unroll
        for(int i=0;i<Rows/8;i++) {
            #pragma unroll
            for(int j=0;j<2;j++) {
                int at=i*4+j;
                d[i*2+j]=(d[i*2+j]+slice[at])+slice[Rows/2+at+2];
            }
        }
        write=read;
        read=read==Size*2?0:read+Size;
    }
    write_column<Rows>(d,xs,ws,y,m,n,col);
}

template<int Rows>
inline cudaError_t slices(cudaStream_t stream,const int8_t *x,const float *xs,const int8_t *w,
                          const float *ws,float *y,int m,int n,int k) {
    constexpr int bytes=Rows<32?0:3*(64+Rows*2)*128;
    if constexpr(bytes>49152) {
        static const auto status=cudaFuncSetAttribute(slice_product<Rows>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(status!=cudaSuccess) return status;
    }
    return dependent(stream,dim3(n/32,(m+Rows-1)/Rows),128,bytes,slice_product<Rows>,x,xs,w,ws,y,m,n,k);
}

template<int Rows>
__global__ __launch_bounds__(128)
void quarter_product(const __grid_constant__ CUtensorMap x,const float *__restrict__ xs,
                     const __grid_constant__ CUtensorMap w,const float *__restrict__ ws,
                     float *__restrict__ y,int m,int n,int k) {
    constexpr int Size=(64+Rows*4)*128,Step=512,Depth=4;
    extern __shared__ __align__(1024) int8_t tiles[];
    __shared__ uint64_t ready[Depth];
    unsigned base=unsigned(__cvta_generic_to_shared(tiles)),bar=unsigned(__cvta_generic_to_shared(ready));
    auto fetch_w=[&](int slot,int p) {
        unsigned dst=base+Size*slot,addr=bar+slot*8;
        expect(addr,Size);
        asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1,{%2,0,0,%3}], [%4];"
            ::"r"(dst),"l"(&w),"r"(p),"r"(blockIdx.x*4),"r"(addr):"memory");
    };
    auto fetch_x=[&](int slot,int p) {
        unsigned dst=base+Size*slot,addr=bar+slot*8;
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1,{%2,0,0}], [%3];"
            ::"r"(dst+8192),"l"(&x),"r"(p),"r"(addr):"memory");
    };
    if(!threadIdx.x) {
        #pragma unroll
        for(int i=0;i<Depth;i++) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(bar+i*8):"memory");
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
        #pragma unroll
        for(int i=0;i<Depth-1;i++) if(i*Step<k) fetch_w(i,i*Step);
    }
    cudaGridDependencySynchronize();
    if(!threadIdx.x) {
        #pragma unroll
        for(int i=0;i<Depth-1;i++) if(i*Step<k) fetch_x(i,i*Step);
    }
    __syncthreads();
    float d[Rows/4]={};
    int read=0,write=Depth-1,phase=0;
    #pragma unroll 4
    for(int p=0;p<k;p+=Step) {
        if(p+(Depth-1)*Step<k && !threadIdx.x) {
            fetch_w(write,p+(Depth-1)*Step);
            fetch_x(write,p+(Depth-1)*Step);
        }
        await_tile(bar+read*8,phase);
        float slice[Rows*2]={};
        multiply_tile(slice,base+read*Size,base+read*Size+8192);
        __syncthreads();
        #pragma unroll
        for(int i=0;i<Rows/8;i++) {
            #pragma unroll
            for(int j=0;j<2;j++) {
                int lo=i*4+j,hi=lo+Rows+2;
                float u=__shfl_xor_sync(0xffffffff,slice[lo+Rows/2],16);
                float v=__shfl_xor_sync(0xffffffff,slice[hi+Rows/2],16);
                d[i*2+j]=(((d[i*2+j]+slice[lo])+u)+slice[hi])+v;
            }
        }
        write=read;
        if(++read==Depth) {phase^=1;read=0;}
    }
    if(threadIdx.x&16) return;
    int col=blockIdx.x*16+(threadIdx.x>>5)*4+(threadIdx.x%16)/4;
    write_column<Rows>(d,xs,ws,y,m,n,col);
}

template<int Rows>
inline cudaError_t quarter(cudaStream_t stream,const int8_t *x,const float *xs,const int8_t *w,
                           const float *ws,float *y,int m,int n,int k) {
    constexpr int bytes=4*(64+Rows*4)*128;
    static const auto status=cudaFuncSetAttribute(quarter_product<Rows>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(status!=cudaSuccess) return status;
    CUtensorMap a,b;
    cuuint64_t shape_x[3]={cuuint64_t(k),cuuint64_t(m),4},shape_w[4]={cuuint64_t(k),4,4,cuuint64_t(n/4)};
    cuuint64_t stride[3]={cuuint64_t(k),128,cuuint64_t(k)*4};
    cuuint32_t tile_x[3]={128,Rows,4},tile_w[4]={128,4,4,4},step[4]={1,1,1,1};
    auto map=[&](CUtensorMap &v,const int8_t *ptr,int dim,const cuuint64_t *shape,const cuuint32_t *tile) {
        return cuTensorMapEncodeTiled(&v,CU_TENSOR_MAP_DATA_TYPE_UINT8,dim,const_cast<int8_t*>(ptr),
            shape,stride,tile,step,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    };
    if(map(a,x,3,shape_x,tile_x)!=CUDA_SUCCESS || map(b,w,4,shape_w,tile_w)!=CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    return dependent(stream,n/16,128,bytes,quarter_product<Rows>,a,xs,b,ws,y,m,n,k);
}

inline bool wide_panel(int m,int n,int k) {
    if(n%128 || n<2048 || n>12288 || k<1024) return false;
    if(m>1024) return true;
    constexpr int sms=132;
    int panels=((m+63)/64)*(n/128);
    return (panels+3*sms-1)/(3*sms)<(2*panels+4*sms-1)/(4*sms);
}

inline cudaError_t linear_q(cudaStream_t stream,const int8_t *x,const float *xs,const int8_t *w,
                            const float *ws,float *y,int m,int n,int k) {
    if(!x || !xs || !w || !ws || !y || m<1 || n<8 || n%8 || k<256 || k%128
        || ((uintptr_t(x)|uintptr_t(w))&15) || ((uintptr_t(ws)|uintptr_t(y))&7)) return cudaErrorInvalidValue;
    if(wide_panel(m,n,k))return wide_product(stream,x,xs,w,ws,y,m,n,k);
    if(n<=12288 && n%64==0 && k>=1024 && k%512==0) {
        if(n<=2048 && m<=8) return quarter<8>(stream,x,xs,w,ws,y,m,n,k);
        if(n<=2048 && m<=16) return quarter<16>(stream,x,xs,w,ws,y,m,n,k);
        if(n<=2048 && m<=32) return quarter<32>(stream,x,xs,w,ws,y,m,n,k);
        if(m<=8) return slices<8>(stream,x,xs,w,ws,y,m,n,k);
        if(m<=16) return slices<16>(stream,x,xs,w,ws,y,m,n,k);
        if(m<=32 || (n==2048 && m<=128)) return slices<32>(stream,x,xs,w,ws,y,m,n,k);
        if((n==2048 && m<=288) || (n>=9216 && m<=48)) return slices<48>(stream,x,xs,w,ws,y,m,n,k);
        if((n==2048 && m<=384) || (n>=9216 && m<=64)) return slices<64>(stream,x,xs,w,ws,y,m,n,k);
    }
    if(m<=8)
        skinny<8><<<(n+63)/64,128,0,stream>>>(x,xs,w,ws,y,m,n,k);
    else if(m<=32)
        skinny<32><<<(n+63)/64,128,0,stream>>>(x,xs,w,ws,y,m,n,k);
    else if(m%64==0 && n%64==0)
        matrix_product<true><<<dim3(m/64,n/64),128,0,stream>>>(x,xs,w,ws,y,m,n,k);
    else
        matrix_product<false><<<dim3((m+63)/64,(n+63)/64),128,0,stream>>>(x,xs,w,ws,y,m,n,k);
    return cudaGetLastError();
}

}
