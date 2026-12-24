#pragma once
#include "machine.cuh"
#include "tiles.cuh"
#include <cmath>
#include <cuda_pipeline.h>

namespace a100_vision {

constexpr int max_patches=4096;

struct Frame {
    const uint8_t *rgb;
    int height,width;
};

__global__ void position(const float *patches,const BF *table,const BF *bias,BF *res,float2 *angles,int h,int w) {
    int i=blockIdx.x,t=threadIdx.x,p=i%(h*w);
    int y=(p/(w*2))*2+(p/2)%2,x=(p/4%(w/2))*2+p%2;
    if(t<36){
        double phase=(t<18?y:x)*exp2(-13.287712379549449*(t%18)/18.);
        float angle=float(fma(nearbyint(phase*.15915494309189535),-6.283185307179586,phase));
        float2 cs;
        __sincosf(angle,&cs.y,&cs.x);
        angles[i*36+t]=cs;
    }
    int y0=y*47/(h-1),x0=x*47/(w-1),y1=min(y0+1,47),x1=min(x0+1,47);
    float fy=float(y*47%(h-1))/(h-1),fx=float(x*47%(w-1))/(w-1);
    for(int c=t;c<1152;c+=256){
        float a=float(table[(y0*48+x0)*1152+c])*(1.f-fx)+float(table[(y0*48+x1)*1152+c])*fx;
        float b=float(table[(y1*48+x0)*1152+c])*(1.f-fx)+float(table[(y1*48+x1)*1152+c])*fx;
        float pos=float(BF(a*(1.f-fy)+b*fy));
        res[i*1152+c]=float(BF(patches[i*1152+c]+float(bias[c])))+pos;
    }
}

__device__ __forceinline__ float2 unpack(const BF *p) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}

__device__ __forceinline__ __nv_bfloat162 biased(const float *x,const BF *bias) {
    auto a=*reinterpret_cast<const float2*>(x),b=unpack(bias);
    return __floats2bfloat162_rn(a.x+b.x,a.y+b.y);
}

__device__ __forceinline__ float row_sum(float2 u,float *temp) {
    int t=threadIdx.x;
    #pragma unroll
    for(int step=8;step;step/=2) {
        u.x+=__shfl_xor_sync(0xffffffff,u.x,step);
        u.y+=__shfl_xor_sync(0xffffffff,u.y,step);
    }
    if(!(t%16)) temp[t/16]=u.x+u.y;
    __syncthreads();
    return warp_sum(t%32<8?temp[t%32]:0.f);
}

__global__ void residual_norm(BF *res,const float *update,const BF *bias,
                              const BF *weight,const BF *offset,BF *norm) {
    int start=blockIdx.x*1152;
    __shared__ float temp[16];
    float2 x[5],sum{},sq{};
    #pragma unroll
    for(int j=0;j<5;j++){
        int c=threadIdx.x*2+j*256;
        float2 v{};
        if(c<1152){
            v=unpack(res+start+c);
            if(update){
                auto u=__bfloat1622float2(biased(update+start+c,bias+c));
                auto next=__floats2bfloat162_rn(v.x+u.x,v.y+u.y);
                *reinterpret_cast<__nv_bfloat162*>(res+start+c)=next;
                v=__bfloat1622float2(next);
            }
        }
        x[j]=v;
        sum.x+=v.x;
        sum.y+=v.y;
    }
    float mean=row_sum(sum,temp)/1152.f;
    #pragma unroll
    for(int j=0;j<5;j++){
        x[j].x-=mean;x[j].y-=mean;
        if(threadIdx.x*2+j*256<1152){
            sq.x=fmaf(x[j].x,x[j].x,sq.x);
            sq.y=fmaf(x[j].y,x[j].y,sq.y);
        }
    }
    float inv=rsqrtf(row_sum(sq,temp+8)/1152.f+1e-6f);
    #pragma unroll
    for(int j=0;j<5;j++){
        int c=threadIdx.x*2+j*256;
        if(c<1152){
            auto w=unpack(weight+c),b=unpack(offset+c);
            *reinterpret_cast<__nv_bfloat162*>(norm+start+c)=__floats2bfloat162_rn(
                fmaf(x[j].x*inv,w.x,b.x),fmaf(x[j].y*inv,w.y,b.y));
        }
    }
}

__global__ void rotate(const float *projection,const BF *bias,const float2 *angles,BF *qkv) {
    int i=blockIdx.x,p=threadIdx.x*2,c=p/36*72+p%36;
    float4 cs=*reinterpret_cast<const float4*>(angles+i*36+p%36);
    #pragma unroll
    for(int part=0;part<3;part++){
        int k=part*1152+c,idx=i*3456+k;
        auto pa=biased(projection+idx,bias+k);
        auto pb=biased(projection+idx+36,bias+k+36);
        if(part!=2){
            auto a=__bfloat1622float2(pa),b=__bfloat1622float2(pb);
            pa=__floats2bfloat162_rn(a.x*cs.x-b.x*cs.y,a.y*cs.z-b.y*cs.w);
            pb=__floats2bfloat162_rn(b.x*cs.x+a.x*cs.y,b.y*cs.z+a.y*cs.w);
        }
        *reinterpret_cast<__nv_bfloat162*>(qkv+idx)=pa;
        *reinterpret_cast<__nv_bfloat162*>(qkv+idx+36)=pb;
    }
}

__device__ __forceinline__ unsigned regs(const BF *p){
    return *reinterpret_cast<const unsigned*>(p);
}

__device__ __forceinline__ void stage(BF *dst,const BF *frame,int start,int n) {
    #pragma unroll
    for(int i=threadIdx.x;i<32*9;i+=128) {
        const BF *key=frame+min(start+i/9,n-1)*3456+1152+(i%9)*8;
        __pipeline_memcpy_async(dst+i*8,key,16);
        __pipeline_memcpy_async(dst+32*72+i*8,key+1152,16);
    }
    __pipeline_commit();
}

__device__ __forceinline__ float quad_max(float a) {
    a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,1));
    return fmaxf(a,__shfl_xor_sync(0xffffffff,a,2));
}

__device__ __forceinline__ float quad_sum(float a) {
    a+=__shfl_xor_sync(0xffffffff,a,1);
    return a+__shfl_xor_sync(0xffffffff,a,2);
}

__global__ void attend_tiles(const BF *qkv,BF *out,int n) {
    __shared__ __align__(16) BF banks[2][2*32*72];
    const int lane=threadIdx.x%32,g=lane/4,j=lane%4*2;
    const int q=blockIdx.y*64+(threadIdx.x/32)*16+g;
    const BF *frame=qkv+blockIdx.z*n*3456+blockIdx.x*72;
    stage(banks[0],frame,0,n);
    uint4 rows[5];
    const BF *qa=frame+min(q,n-1)*3456+j,*qb=frame+min(q+8,n-1)*3456+j;
    #pragma unroll
    for(int k=0;k<5;k++) {
        rows[k]={regs(qa+16*k),regs(qb+16*k),k<4?regs(qa+16*k+8):0,k<4?regs(qb+16*k+8):0};
    }
    float4 accum[9]={};
    float m0=-CUDART_INF_F,m1=-CUDART_INF_F,z0=0,z1=0;
    for(int start=0;start<n;start+=32) {
        int index=(start/32)%2;
        if(start+32<n) {
            stage(banks[index^1],frame,start+32,n);
            __pipeline_wait_prior(1);
        } else __pipeline_wait_prior(0);
        __syncthreads();
        float4 scores[4]={};
        #pragma unroll
        for(int k=0;k<5;k++){
            #pragma unroll
            for(int col=0;col<4;col++) {
                const BF *key=banks[index]+(col*8+g)*72+j+16*k;
                hc80::mma(scores[col],rows[k],regs(key),k<4?regs(key+8):0);
            }
        }
        float a0=m0,a1=m1;
        constexpr float inv=.11785113019775793f;
        #pragma unroll
        for(int col=0;col<4;col++) {
            float4 &a=scores[col];
            a=scaled(a,inv);
            if(start+col*8+j>=n) a.x=a.y=a.z=a.w=-CUDART_INF_F;
            a0=fmaxf(a0,fmaxf(a.x,a.y)); a1=fmaxf(a1,fmaxf(a.z,a.w));
        }
        a0=quad_max(a0);a1=quad_max(a1);
        float dx=__expf(m0-a0),dy=__expf(m1-a1);
        m0=a0;m1=a1;
        unsigned p0[4],p1[4];
        float sum0=0,sum1=0;
        #pragma unroll
        for(int col=0;col<4;col++) {
            float4 a=scores[col];
            float x=__expf(a.x-m0),y=__expf(a.y-m0),z=__expf(a.z-m1),w=__expf(a.w-m1);
            p0[col]=hc80::pair(x,y);p1[col]=hc80::pair(z,w);
            sum0+=x+y;sum1+=z+w;
        }
        z0=fmaf(z0,dx,quad_sum(sum0));z1=fmaf(z1,dy,quad_sum(sum1));
        #pragma unroll
        for(int col=0;col<9;col++) {
            float4 &o=accum[col];
            o.x*=dx;o.y*=dx;o.z*=dy;o.w*=dy;
            #pragma unroll
            for(int k=0;k<2;k++) {
                auto v=banks[index]+32*72+(k*16+lane%16)*72+col*8;
                unsigned b0,b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
                             :"=r"(b0),"=r"(b1):"r"(unsigned(__cvta_generic_to_shared(v))));
                hc80::mma(o,{p0[k*2],p1[k*2],p0[k*2+1],p1[k*2+1]},b0,b1);
            }
        }
        __syncthreads();
    }
    BF *base=out+blockIdx.z*n*1152+blockIdx.x*72+j;
    #pragma unroll
    for(int k=0;k<9;k++) {
        const float4 &o=accum[k];
        if(q<n) *reinterpret_cast<__nv_bfloat162*>(base+q*1152+k*8)=__floats2bfloat162_rn(o.x/z0,o.y/z0);
        if(q+8<n) *reinterpret_cast<__nv_bfloat162*>(base+(q+8)*1152+k*8)=__floats2bfloat162_rn(o.z/z1,o.w/z1);
    }
}

inline void attention(Device &d,const BF *qkv,BF *out,int t,int n) {
    attend_tiles<<<dim3(16,(n+63)/64,t),128,0,d.stream>>>(qkv,out,n);
}

template<int Width>
__device__ __forceinline__ float gelu(float v) {
    if constexpr(Width==4304) return .5f*v*(1.f+tanhf(.7978845608028654f*v*(1.f+.044715f*v*v)));
    else return .5f*v*(1.f+erff(v*.7071067811865476f));
}

template<int Width,int V>
__global__ void activation(const float *x,const BF *bias,BF *out,int count) {
    int i=(blockIdx.x*256+threadIdx.x)*V;
    if(i>=count) return;
    #pragma unroll
    for(int j=0;j<V;j+=2) {
        auto v=__bfloat1622float2(biased(x+i+j,bias+i%Width+j));
        *reinterpret_cast<unsigned*>(out+i+j)=hc80::pair(gelu<Width>(v.x),gelu<Width>(v.y));
    }
}

template<int Width>
inline void activate(cudaStream_t stream,const float *x,const BF *bias,BF *out,int n) {
    if(n<1536*1024) activation<Width,2><<<(n+511)/512,256,0,stream>>>(x,bias,out,n);
    else activation<Width,4><<<(n+1023)/1024,256,0,stream>>>(x,bias,out,n);
}

#ifndef PERENCE_HOPPER
template<int M,int N>
__global__ __launch_bounds__(128,3)
void project_up(const BF *__restrict__ x,const BF *__restrict__ w,const BF *__restrict__ bias,
                BF *__restrict__ out,int n) {
    constexpr int K=1152,F=4304,Depth=64,Size=(M+N)*Depth,S=4;
    constexpr int Rows=M/32,Cols=N/32;
    __shared__ __align__(16) int8_t tile[S*Size];
    const unsigned sm=unsigned(__cvta_generic_to_shared(tile));
    int t=threadIdx.x,lane=t%32,rb=blockIdx.x*M,cb=blockIdx.y*N;
    int mr=(t>>6)*Rows*16,nr=(t/32%2)*Cols*16;
    auto issue=[&](int step,int pos){
        q4_tiles::stage<M,Depth,false>(sm+pos,reinterpret_cast<const int8_t*>(x),rb,n,2*K,step);
        q4_tiles::stage<N,Depth,false>(sm+pos+M*Depth,reinterpret_cast<const int8_t*>(w),cb,F,2*K,step);
    };
    #pragma unroll
    for(int j=0;j<S-1;j++){
        issue(j*Depth,j*Size);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    float4 acc[Rows][Cols][2]={};
    int read=0,write=Size*(S-1);
    #pragma unroll 1
    for(int p=0;p<2*K;p+=Depth){
        asm volatile("cp.async.wait_group %0;" ::"n"(S-2): "memory");
        __syncthreads();
        if(p+(S-1)*Depth<2*K) issue(p+(S-1)*Depth,write);
        asm volatile("cp.async.commit_group;" ::: "memory");
        #pragma unroll
        for(int k=0;k<Depth/16;k+=2) {
            uint4 a[Rows];
            int4 b[Cols];
            unsigned xa=sm+read+q4_tiles::address<Depth>(mr+lane%16,k+lane/16);
            unsigned wa=sm+read+M*Depth+q4_tiles::address<Depth>(nr+lane%8+(lane/16)*8,k+(lane/8)%2);
            #pragma unroll
            for(int i=0;i<Rows;i++){
                int4 q=q4_tiles::matrix(xa+i*16*Depth);
                a[i]={unsigned(q.x),unsigned(q.y),unsigned(q.z),unsigned(q.w)};
            }
            #pragma unroll
            for(int j=0;j<Cols;j++) b[j]=q4_tiles::matrix(wa+j*16*Depth);
            #pragma unroll
            for(int i=0;i<Rows;i++){
                #pragma unroll
                for(int j=0;j<Cols;j++) {
                    hc80::mma(acc[i][j][0],a[i],b[j].x,b[j].y);
                    hc80::mma(acc[i][j][1],a[i],b[j].z,b[j].w);
                }
            }
        }
        write=read;
        read=read==(S-1)*Size?0:read+Size;
    }
    const int r0=rb+mr+lane/4,c0=cb+nr+lane%4*2;
    #pragma unroll
    for(int j=0;j<2*Cols;j++){
        int col=c0+j*8;
        if(col>=F) continue;
        float2 b=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias+col));
        #pragma unroll
        for(int i=0;i<2*Rows;i++){
            float4 u=acc[i/2][j/2][j%2];
            int row=r0+i*8;
            if(row>=n) continue;
            float a=float(BF((i%2?u.z:u.x)+b.x));
            float v=float(BF((i%2?u.w:u.y)+b.y));
            *reinterpret_cast<unsigned*>(out+row*F+col)=hc80::pair(gelu<4304>(a),gelu<4304>(v));
        }
    }
}

#endif

__global__ void add_bias(float *x,const BF *bias) {
    int i=blockIdx.x*256+threadIdx.x;
    x[i]=float(BF(x[i]+float(bias[i%2048])));
}

struct Axis {
    int start,size;
    float taps[13];
};

__global__ void filter_axes(Axis *axes,int sh,int sw,int rows,int cols) {
    int t=blockIdx.x*128+threadIdx.x;
    if(t>=rows+cols) return;
    int i=t<rows?t:t-rows,source=t<rows?sh:sw,target=t<rows?rows:cols;
    float ratio=__fdiv_rn(float(source),float(target));
    float scale=fmaxf(1.f,ratio),center=__fmul_rn(i+.5f,ratio);
    int left=max(0,__float2int_rd(center-2.f*scale));
    int right=min(source,__float2int_ru(center+2.f*scale));
    Axis &axis=axes[t];
    axis.start=left;
    axis.size=right-left;
    float total=0;
    for(int j=left;j<right;j++){
        float x=fabsf(__fdiv_rn(j-(center-.5f),scale));
        float u=__fmul_rn(x,x),v=__fmul_rn(u,x);
        float a=x<1.f?__fmul_rn(9.f,v)-__fmul_rn(15.f,u)+6.f:
                x<2.f?__fmul_rn(-3.f,v)+__fmul_rn(15.f,u)-__fmul_rn(24.f,x)+12.f:0.f;
        float value=__fdiv_rn(a,6.f);
        axis.taps[j-left]=value;
        total+=value;
    }
    for(int j=0;j<right-left;j++) axis.taps[j]=__fdiv_rn(axis.taps[j],total);
}

__global__ void vertical_resize(const uint8_t *rgb,const Axis *ys,float *tmp,int stride) {
    int col=blockIdx.x*256+threadIdx.x;
    if(col>=stride) return;
    int y=blockIdx.y;
    const Axis &filter=ys[y];
    const uint8_t *p=rgb+filter.start*stride+col;
    float sum=0;
    for(int j=0;j<filter.size;j++) sum+=__fmul_rn(float(p[j*stride]),filter.taps[j]);
    tmp[y*stride+col]=sum;
}

__global__ void horizontal_patches(const float *tmp,const Axis *xs,BF *patches,int sw,int w) {
    int p=blockIdx.x,c=blockIdx.y,t=threadIdx.x;
    int y=(p/(2*w)*2+p/2%2)*16+t/16;
    int x=(p/4%(w/2)*2+p%2)*16+t%16;
    const Axis &filter=xs[x];
    const float *row=tmp+(y*sw+filter.start)*3+c;
    float sum=0;
    for(int j=0;j<filter.size;j++) sum+=__fmul_rn(row[3*j],filter.taps[j]);
    float pixel=roundf(fminf(255.f,fmaxf(0.f,sum)));
    BF value=BF((__fdiv_rn(pixel,255.f)-.5f)*2.f);
    int dst=p*1536+c*512+t;
    patches[dst]=patches[dst+256]=value;
}

struct Pair {
    const BF *weight,*bias;
    void bind(Device &d,const std::string &stem,int out,int in=1) {
        weight=d.bf(stem+".weight",out*in);
        bias=d.bf(stem+".bias",out);
    }
};

inline void expand(Device &d,const BF *x,Pair up,float *tmp,BF *out,int n) {
#ifndef PERENCE_HOPPER
    if(n>384 && n<=448) {
        project_up<64,96><<<dim3((n+63)/64,45),128,0,d.stream>>>(x,up.weight,up.bias,out,n);
        return;
    }
    if(n>768 || (n>448 && n<=576) || (n>192 && n<=288)) {
        project_up<96,64><<<dim3((n+95)/96,68),128,0,d.stream>>>(x,up.weight,up.bias,out,n);
        return;
    }
#endif
    d.gemm_bf(x,up.weight,tmp,n,4304,1152);
    activate<4304>(d.stream,tmp,up.bias,out,n*4304);
}

struct Block {Pair first,qkv,project,second,up,down;};

}

struct A100Vision {
    static constexpr size_t words_per_patch=4304+1152+4304/2+36*2;
    static constexpr size_t scratch_words=a100_vision::max_patches*words_per_patch;
    float *output{};
    a100_vision::Pair patch,norm,up,down;
    a100_vision::Block layers[27];
    const BF *table{};
    BF *res{},*hidden{},*work{};
    float2 *angles{};
    int used{};

    void init(Device &d,float *scratch) {
        std::string name="model.visual.";
        patch.bind(d,name+"patch_embed.proj",1152,1536);
        table=d.bf(name+"pos_embed.weight",2304*1152);
        norm.bind(d,name+"merger.norm",1152);
        up.bind(d,name+"merger.linear_fc1",4608,4608);
        down.bind(d,name+"merger.linear_fc2",2048,4608);
        for(int i=0;i<27;i++){
            std::string stem=name+"blocks."+std::to_string(i)+".";
            auto &l=layers[i];
            l.first.bind(d,stem+"norm1",1152);
            l.qkv.bind(d,stem+"attn.qkv",3456,1152);
            l.project.bind(d,stem+"attn.proj",1152,1152);
            l.second.bind(d,stem+"norm2",1152);
            l.up.bind(d,stem+"mlp.linear_fc1",4304,1152);
            l.down.bind(d,stem+"mlp.linear_fc2",1152,4304);
        }
        output=scratch;
    }

    void layout(int n) {
        used=std::max(used,n);
        res=reinterpret_cast<BF*>(output+n*4304);
        hidden=res+n*1152;
        work=hidden+n*1152;
        angles=reinterpret_cast<float2*>(work+n*4304);
    }

    void prepare_rgb(Device &d,const uint8_t *rgb,int sh,int sw,int h,int w,int count=1,int frame=0) {
        using namespace a100_vision;
        if(!rgb || count<1 || frame<0 || frame>=count || h<2 || w<2 || h%2 || w%2 || h>max_patches/w/count ||
           sh<1 || sw<1 || sh>48*h || sw>48*w)
            throw std::invalid_argument("invalid image dimensions");
        int n=h*w,rows=h*16,cols=w*16;
        static_assert(48*48*3<=4304*sizeof(BF));
        static_assert(16*48*3<=4304);
        static_assert(16*sizeof(Axis)<=1152*sizeof(BF));
        layout(n*count);
        auto stream=d.stream;
        auto *patches=work+frame*n*1536;
        auto *src=reinterpret_cast<uint8_t*>(patches);
        auto *axes=reinterpret_cast<Axis*>(res);
        check(cudaMemcpyAsync(src,rgb,sh*sw*3,cudaMemcpyHostToDevice,stream));
        filter_axes<<<(rows+cols+127)/128,128,0,stream>>>(axes,sh,sw,rows,cols);
        vertical_resize<<<dim3((sw*3+255)/256,rows),256,0,stream>>>(src,axes,output,sw*3);
        horizontal_patches<<<dim3(n,3),256,0,stream>>>(output,axes+rows,patches,sw,w);
        check(cudaGetLastError());
    }

    void encode_rgb(Device &d,const a100_vision::Frame *frames,int count,int h,int w) {
        if(!frames || count<1 || count>4) throw std::invalid_argument("invalid image count");
        for(int i=0;i<count;i++) {
            const auto &f=frames[i];
            prepare_rgb(d,f.rgb,f.height,f.width,h,w,count,i);
        }
        forward(d,count,h,w);
    }

    void forward(Device &d,int t,int h,int w) {
        using namespace a100_vision;
        auto stream=d.stream;
        int n=t*h*w;
        d.gemm_bf(work,patch.weight,output,n,1152,1536);
        position<<<n,256,0,stream>>>(output,table,patch.bias,res,angles,h,w);
        residual_norm<<<n,128,0,stream>>>(res,nullptr,nullptr,layers[0].first.weight,layers[0].first.bias,hidden);
        for(int i=0;i<27;i++) {
            const auto &l=layers[i];
            d.gemm_bf(hidden,l.qkv.weight,output,n,3456,1152);
            rotate<<<n,288,0,stream>>>(output,l.qkv.bias,angles,work);
            attention(d,work,hidden,t,h*w);
            d.gemm_bf(hidden,l.project.weight,output,n,1152,1152);
            residual_norm<<<n,128,0,stream>>>(res,output,l.project.bias,l.second.weight,l.second.bias,hidden);
            expand(d,hidden,l.up,output,work,n);
            d.gemm_bf(work,l.down.weight,output,n,1152,4304);
            const auto &next=i==26?norm:layers[i+1].first;
            residual_norm<<<n,128,0,stream>>>(res,output,l.down.bias,next.weight,next.bias,hidden);
        }
        d.gemm_bf(hidden,up.weight,output,n/4,4608,4608);
        activate<4608>(stream,output,up.bias,work,n*1152);
        int frame=h*w;
        for(int i=0;i<t;i++)
            d.gemm_bf(work+i*frame*1152,down.weight,output+i*frame*512,frame/4,2048,4608);
        add_bias<<<n*2,256,0,stream>>>(output,down.bias);
        check(cudaGetLastError());
    }

    void scrub(Device &d) {
        if(!used) return;
        check(cudaMemsetAsync(output,0,used*words_per_patch*sizeof(float),d.stream));
        used=0;
    }
};
