#include "../kernels/machine.cuh"
#include "hyper_ref.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>

template<class T>
__global__ void random_values(T *out,int count,unsigned seed,float amplitude) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    if(i<count) {
        unsigned v=(i+1)*0x9e3779b9u+seed;
        v=(v^(v>>16))*0x7feb352du;
        v=(v^(v>>15))*0x846ca68bu;
        out[i]=T(int(v^(v>>16))*(amplitude*0x1p-31f));
    }
}

static constexpr int blocks=12,plane=256*8192,step=2*plane+5*8192;

__global__ void expand_reference(const BF *low,const BF *w,float *out,int m) {
    int lane=threadIdx.x,group=lane/4,r=blockIdx.y*16+group,c=blockIdx.x*8;
    auto x=reinterpret_cast<const unsigned*>(low)+lane%4;
    auto a=x+min(r,m-1)*128,b=x+min(r+8,m-1)*128;
    auto p=reinterpret_cast<const unsigned*>(w)+(c+group)*128+lane%4;
    float4 sum{};
    #pragma unroll
    for(int k=0;k<128;k+=8) hc80::mma(sum,{a[k],b[k],a[k+4],b[k+4]},p[k],p[k+4]);
    if(r<m) *reinterpret_cast<float2*>(out+r*8192+c+2*(lane%4))={sum.x,sum.y};
    if(r+8<m) *reinterpret_cast<float2*>(out+(r+8)*8192+c+2*(lane%4))={sum.z,sum.w};
}

template<class F> static float timing(cudaStream_t s,F func) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t start,end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    for(int i=0;i<blocks;i++) func(i);
    check(cudaStreamEndCapture(s,&graph));
    check(cudaGraphInstantiate(&exec,graph,0));
    float times[9];
    for(int i=-2;i<9;i++) {
        check(cudaEventRecord(start,s));
        check(cudaGraphLaunch(exec,s));
        check(cudaEventRecord(end,s));
        check(cudaEventSynchronize(end));
        if(i>=0) check(cudaEventElapsedTime(times+i,start,end));
    }
    std::sort(times,times+9);
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    return times[4]*1000/blocks;
}

static double diff(const float *a,const float *b,int n) {
    std::vector<float> ref(n),got(n);
    check(cudaMemcpy(ref.data(),a,n*sizeof(float),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(got.data(),b,n*sizeof(float),cudaMemcpyDeviceToHost));
    double e=0,d=0;
    for(int j=0;j<n;j++) {
        double delta=double(ref[j])-got[j];
        e+=delta*delta;
        d+=double(ref[j])*ref[j];
    }
    return std::sqrt(e/std::max(1.e-24,d));
}

static void check_bits(const float *a,const float *b,int n) {
    std::vector<unsigned> ref(n),got(n);
    check(cudaMemcpy(ref.data(),a,n*sizeof(float),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(got.data(),b,n*sizeof(float),cudaMemcpyDeviceToHost));
    auto p=std::mismatch(ref.begin(),ref.end(),got.begin());
    if(p.first!=ref.end()) {
        fprintf(stderr,"Element %td/%d expected %08x got %08x\n",p.first-ref.begin(),n,*p.first,*p.second);
        std::exit(4);
    }
}

template<int T,class F> static void check_layout(F kernel,int scratch=0,int blocks=T==128?4:2) {
    cudaFuncAttributes attr;
    int resident;
    check(cudaFuncGetAttributes(&attr,kernel));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,kernel,T,scratch));
    if(attr.localSizeBytes || resident<(scratch?1:blocks)) {
        fprintf(stderr,"Unexpected layout for %d threads, %zu local bytes and %d resident blocks\n",T,attr.localSizeBytes,resident);
        std::exit(5);
    }
}

struct Prompt: Device {
    int m;
    BF *w;
    float *res,*aux,*low,*buf,*inj,*out,*y;
    float *ref_res,*ref_inj,*ref_out;
    Prompt(int rows):m(rows) {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cublasCreate(&handle));
        check(cublasSetStream(handle,stream));
        check(cublasSetWorkspace(handle,alloc<uint8_t>(32<<20),32<<20));
        w=alloc<BF>(blocks*step);
        random_values<<<blocks*step/256,256,0,stream>>>(w,blocks*step,103,0.031f);
        bf_input=alloc<BF>(m*10240);
        res=alloc<float>(m*8192);
        ref_res=alloc<float>(m*8192);
        aux=alloc<float>(m*8192);
        low=alloc<float>(m*256);
        buf=alloc<float>(m*12288);
        inj=alloc<float>(m*4);
        ref_inj=alloc<float>(m*4);
        out=alloc<float>(m*2048);
        ref_out=alloc<float>(m*2048);
        y=alloc<float>(m*2048);
        random_values<<<m*8,256,0,stream>>>(y,m*2048,939,.86f);
    }
    HC group(int i,bool inject=true) {
        auto *norm=w+i*step+4*8192,*down=norm+8192;
        return {norm,down,down+plane,inject?norm-4*8192:nullptr};
    }
    void prepare() {
        random_values<<<m*32,256,0,stream>>>(res,m*8192,853,1.1f);
        random_values<<<(m+63)/64,256,0,stream>>>(inj,m*4,917,5.f);
        check(cudaMemcpyAsync(ref_res,res,m*8192*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        check(cudaMemcpyAsync(ref_inj,inj,m*4*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        check(cudaMemsetAsync(out,0xff,m*2048*sizeof(float),stream));
    }
    void old(const HC& h,const float *previous) {
        if(previous) hc_add<<<dim3(8,m),256,0,stream>>>(ref_res,previous,ref_inj);
        hc_norm<<<dim3(4,m),256,0,stream>>>(ref_res,h.norm,aux);
        gemm(aux,h.down,low,m,256,8192);
        if(h.inject) gemm(aux,h.inject,ref_inj,m,4,8192);
        hc_silu<<<m,256,0,stream>>>(low);
        gemm(low,h.up,buf,m,8192,256);
        hc_mix<<<dim3(8,m),256,0,stream>>>(aux,buf,ref_out);
    }
    void fast(const HC& h,const float *previous) {
        a100_mix_prompt(*this,res,h.norm,h.down,h.up,h.inject,aux,low,buf,inj,out,m,previous);
    }
    void check_reduced() {
        namespace e=perence_a100_experts;
        auto h=group(0);
        auto *terms=alloc<float>(m*9*2048),*scores=alloc<float>(m*8),*gates=alloc<float>(m);
        random_values<<<m*72,256,0,stream>>>(terms,m*9*2048,961,.5f);
        random_values<<<(m+31)/32,256,0,stream>>>(scores,m*8,503,.25f);
        random_values<<<(m+255)/256,256,0,stream>>>(gates,m,607,16.f);
        e::Reduction reduction{reinterpret_cast<float4*>(terms),scores,gates};
        e::combine<<<m*2,256,0,stream>>>(scores,reduction.terms,reinterpret_cast<float4*>(y),gates,m);
        prepare();
        a100_mix_prompt(*this,ref_res,h.norm,h.down,h.up,h.inject,aux,low,buf,ref_inj,ref_out,m,y);
        auto *copy=buf+m*8192;
        check(cudaMemcpyAsync(copy,bf_input,m*2304*sizeof(BF),cudaMemcpyDeviceToDevice,stream));
        check(cudaMemsetAsync(bf_input,0xff,m*8192*sizeof(BF),stream));
        a100_mix_prompt(*this,res,h.norm,h.down,h.up,h.inject,aux,low,buf,inj,out,m,nullptr,reduction);
        check(cudaStreamSynchronize(stream));
        check_bits(ref_res,res,m*8192);
        check_bits(ref_inj,inj,m*4);
        check_bits(ref_out,out,m*2048);
        check_bits(copy,reinterpret_cast<float*>(bf_input),m*1152);
    }
    void compare(bool inject,bool add) {
        prepare();
        auto h=group(0,inject);
        old(h,add?y:nullptr);
        fast(h,add?y:nullptr);
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpyAsync(buf+m*8192,out,m*2048*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        prepare();
        old(h,add?y:nullptr);
        auto *ref_low=buf+10240*m;
        if(inject && add && m>1024) {
            hc80::norm<false,true><<<dim3(4,m),512,0,stream>>>(ref_res,h.norm,aux,bf_input,nullptr,nullptr);
            gemm_bf(bf_input,h.inject,buf,m,264,8192);
            hc80::activate<<<m,256,0,stream>>>(buf,reinterpret_cast<BF*>(ref_low),ref_low+128*m,264);
        }
        check(cudaStreamSynchronize(stream));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        fast(h,add?y:nullptr);
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiate(&exec,graph,0));
        check(cudaGraphLaunch(exec,stream));
        check(cudaStreamSynchronize(stream));
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        check_bits(buf+8192*m,out,m*2048);
        if(inject && add && m>1024) {
            check_bits(ref_low,reinterpret_cast<float*>(bf_input),m*128);
            check_bits(ref_low+m*128,inj,m*4);
            if(hc80::compression_parts(m)) check_layout<256>(hc80::compress_rows,hc80::compression_scratch);
        }
        auto *copy=buf+8192*m;
        to_bf16<<<m*2,256,0,stream>>>(out,reinterpret_cast<BF*>(copy),m*2048);
        check(cudaStreamSynchronize(stream));
        check_bits(copy,reinterpret_cast<float*>(bf_input+256*m),m*1024);
        if(add && inject) {
            for(int n:{64,128,256,640}) {
                if(m<=1024) hc80::run<2048,16>(stream,out,h.down,buf,m,n);
                else gemm_bf(reinterpret_cast<BF*>(copy),h.down,buf,m,n,2048);
                a100_project(*this,out,h.down,buf+m*2048,m,n);
                check(cudaStreamSynchronize(stream));
                check_bits(buf,buf+m*2048,m*n);
            }
        }
        check(cudaMemsetAsync(copy,0xff,m*2048*sizeof(float),stream));
        if(m<=1024) {
            hc80::norm<false><<<dim3(4,m),512,0,stream>>>(res,h.norm,aux,bf_input,nullptr,nullptr);
            hc80::apply<true>(stream,h.down,h.up,h.inject,aux,buf,buf+m*4224,copy,m,bf_input);
            check(cudaStreamSynchronize(stream));
            if(inject) check_bits(buf+m*4224,inj,4*m);
        } else {
            hc80::norm<false><<<dim3(4,m),512,0,stream>>>(res,h.norm,aux,reinterpret_cast<BF*>(buf),nullptr,nullptr);
            expand_reference<<<dim3(1024,(m+15)/16),32,0,stream>>>(bf_input,h.up,buf,m);
            hc_mix<<<dim3(8,m),256,0,stream>>>(aux,buf,copy);
        }
        check(cudaStreamSynchronize(stream));
        check_bits(buf+8192*m,out,m*2048);
        double err=diff(ref_out,out,m*2048),ei=diff(ref_inj,inj,4*m),er=diff(ref_res,res,8192*m);
        printf("{\"m\":%d,\"inject\":%d,\"add\":%d,\"out_rel\":%.7g,\"inj_rel\":%.7g,\"res_rel\":%.7g}\n",
               m,int(inject),int(add),err,ei,er);
        std::fflush(stdout);
        if(!(err<0.00015 && ei<0.00015 && er==0)) std::exit(2);
    }
    void check_medium() {
        if(m>1024) return;
        auto *input=bf_input+m*256;
        random_values<<<m*8,256,0,stream>>>(input,m*2048,347,.72f);
        for(int n:{64,128,256,640,2048,8192}) {
            int copies=blocks*step/(n*2048);
            auto weight=[&](int i) {return w+(i%copies)*n*2048;};
            auto direct=[&](int i) {
                if(n==8192) hc80::run<2048,8>(stream,input,weight(i),res,m,n);
                else hc80::run<2048,16>(stream,input,weight(i),res,m,n);
            };
            auto run=[&](int i) {
                if(n<2048) a100_project(*this,nullptr,weight(i),buf,m,n);
                else if(!a100_bf_packed(stream,input,weight(i),buf,m,n,2048)) std::exit(7);
            };
            check(cudaMemsetAsync(buf,0xff,m*n*sizeof(float),stream));
            direct(0);
            run(0);
            check(cudaStreamSynchronize(stream));
            check_bits(res,buf,m*n);
            if(hc80::narrow(stream,input,weight(0),buf,m,n)!=(m*n>6144)) {
                fprintf(stderr,"Unexpected dispatch m=%d n=%d\n",m,n);
                std::exit(7);
            }
            check(cudaStreamSynchronize(stream));
            check_bits(res,buf,m*n);
            float before=timing(stream,direct),after=timing(stream,run);
            printf("{\"m\":%d,\"n\":%d,\"direct_us\":%.3f,\"panel_us\":%.3f}\n",m,n,before,after);
        }
    }
    void run() {
        check_medium();
        if(int parts=hc80::compression_parts(m)) {
            cudaGraph_t graph;
            size_t count;
            check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            fast(group(0),y);
            check(cudaStreamEndCapture(stream,&graph));
            check(cudaGraphGetNodes(graph,nullptr,&count));
            check(cudaGraphDestroy(graph));
            if(count!=(parts==1?3u:4u)) std::exit(6);
        }
        compare(true,true);
        compare(false,true);
        compare(true,false);
        prepare();
        old(group(0),y);
        check(cudaStreamSynchronize(stream));
        float base=timing(stream,[&](int i){old(group(i),y);});
        prepare();
        auto total=timing(stream,[&](int i){fast(group(i),y);});
        printf("{\"m\":%d,\"base_us\":%.3f,\"fast_us\":%.3f}\n",m,base,total);
        std::fflush(stdout);
        check_reduced();
    }
};

int main(int argc,char **argv) {
    check_layout<512>(hc80::panel<32,false,BF>,0,1);
    check_layout<256>(hc80::panel<32,false,BF,8>);
    check_layout<128>(hc80::mix_rows<128,true>);
    check_layout<256>(hc80::mix_rows<256,true>);
    check_layout<256>(hc80::mix_rows<256,false>);
    check_layout<512>(hc80::norm<true,true>);
    check_layout<512>(hc80::norm<true,true,4>,0,4);
    check_layout<512>(hc80::norm<true,true,4,true>,0,3);
    for(int i=1;i<argc;i++) {
        int m=std::atoi(argv[i]);
        if(m<33 || m>8192) return 1;
        Prompt p(m);
        p.run();
    }
    return argc<2;
}
