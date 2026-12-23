#include "../kernels/hyper.cuh"
#include "hyper_ref.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t rc,int line) {
    if(rc!=cudaSuccess) {
        fprintf(stderr,"line %d %s\n",line,cudaGetErrorString(rc));
        std::exit(1);
    }
}
#define OK(x) check((x),__LINE__)
#define TEST(x) do {if(!(x)){fprintf(stderr,"line %d %s\n",__LINE__,#x);std::exit(2);}} while(0)

template<typename T> struct Buffer {
    T *ptr;
    explicit Buffer(size_t n) {OK(cudaMalloc(&ptr,n*sizeof(T)));}
    ~Buffer(){OK(cudaFree(ptr));}
    std::vector<T> get(size_t count) const {
        std::vector<T> out(count);
        if(count) OK(cudaMemcpy(out.data(),ptr,count*sizeof(T),cudaMemcpyDeviceToHost));
        return out;
    }
    bool matches(const std::vector<T>& expected) const {
        auto actual=get(expected.size());
        return !std::memcmp(actual.data(),expected.data(),expected.size()*sizeof(T));
    }
};

template<class T> __global__ void init(T *p,int n,unsigned seed,float scale) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        unsigned v=i*0x9e3779b9u+seed;
        v=(v^(v>>16))*0x7feb352du;
        v=(v^(v>>15))*0x846ca68bu;
        p[i]=T(int(v^(v>>16))*(scale*0x1p-31f));
    }
}

static double relative(const std::vector<float>& ref,const std::vector<float>& test) {
    double a=0,b=0;
    TEST(test.size()==ref.size());
    for(size_t i=0;i<test.size();i++){
        double e=double(ref[i])-test[i];
        a+=e*e;
        b+=double(ref[i])*ref[i];
    }
    return std::sqrt(a/std::max(1.e-24,b));
}

static void old_gemm(cudaStream_t s,const float *x,const BF *w,float *y,int m,int n,int k) {
    dim3 grid((n+3)/4,(m+3)/4);
    if(m==1) bf_matvec<1><<<grid,128,0,s>>>(x,w,y,m,n,k);
    else bf_matvec<4><<<grid,128,0,s>>>(x,w,y,m,n,k);
}

template<typename F> static float time_graph(cudaStream_t s,int copies,F launch,int limit=0) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t a,b;
    OK(cudaEventCreate(&a));
    OK(cudaEventCreate(&b));
    OK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    for(int i=0;i<copies;i++) launch(i);
    OK(cudaStreamEndCapture(s,&graph));
    if(limit) {
        size_t nodes;
        OK(cudaGraphGetNodes(graph,nullptr,&nodes));
        TEST(nodes<=size_t(limit)*copies);
    }
    OK(cudaGraphInstantiate(&exec,graph,0));
    std::vector<float> times;
    for(int i=-4;i<17;i++){
        OK(cudaEventRecord(a,s));
        OK(cudaGraphLaunch(exec,s));
        OK(cudaEventRecord(b,s));
        OK(cudaEventSynchronize(b));
        float ms;
        OK(cudaEventElapsedTime(&ms,a,b));
        if(i>=0) times.push_back(ms*1000/copies);
    }
    OK(cudaGraphExecDestroy(exec));
    OK(cudaGraphDestroy(graph));
    OK(cudaEventDestroy(a));
    OK(cudaEventDestroy(b));
    std::sort(times.begin(),times.end());
    return times[times.size()/2];
}

static constexpr int max_m=32,plane=256*8192,images=16,step=2*plane+8192*5;
static constexpr size_t elements=step*images;
struct Trial {
    cudaStream_t s{};
    Buffer<BF> weights{elements},scratch{max_m*10240};
    Buffer<float> res{max_m*10240},aux{max_m*8192},low{max_m*256},buf{max_m*12288};
    Buffer<float> inj{max_m*4},out{max_m*2048};
    Trial() {
        OK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
        init<<<(elements+255)/256,256,0,s>>>(weights.ptr,elements,97,0.043f);
        init<<<max_m*40,256,0,s>>>(res.ptr,max_m*10240,603,1.1f);
        OK(cudaStreamSynchronize(s));
    }
    ~Trial() {OK(cudaStreamDestroy(s));}
    void check_panels() {
        Buffer<float> x(512*2048);
        init<<<512*8,256,0,s>>>(x.ptr,512*2048,497,1.1f);
        for(int n:{64,128,256,640}) {
            int rows=n==640?64:32768/n;
            for(int r=0;r<rows;r++)
                TEST(a100_bf_small(s,x.ptr+r*2048,weights.ptr,buf.ptr+r*n,1,n,2048,scratch.ptr));
            OK(cudaStreamSynchronize(s));
            auto ref=buf.get(rows*n);
            for(int m:{9,15,16,17,31,32,33,47,48,63,64,65,95,127,128,129,255,256,257,511,512}) {
                if(m>rows) break;
                OK(cudaMemsetAsync(aux.ptr,0xff,m*n*sizeof(float),s));
                TEST(a100_bf_small(s,x.ptr,weights.ptr,aux.ptr,m,n,2048,scratch.ptr));
                OK(cudaStreamSynchronize(s));
                TEST(!std::memcmp(ref.data(),aux.get(m*n).data(),m*n*sizeof(float)));
            }
        }
    }
    void check_residual(int m) {
        Buffer<float> ref_res(m*8192),new_res(m*8192),ref_inj(m*4),new_inj(m*4),prev(m*2048);
        init<<<(m*4+255)/256,256,0,s>>>(ref_inj.ptr,m*4,66,31.f);
        init<<<m*8,256,0,s>>>(prev.ptr,m*2048,609,0.97f);
        OK(cudaMemcpyAsync(new_inj.ptr,ref_inj.ptr,m*4*sizeof(float),cudaMemcpyDeviceToDevice,s));
        OK(cudaMemcpyAsync(ref_res.ptr,res.ptr,m*8192*sizeof(float),cudaMemcpyDeviceToDevice,s));
        OK(cudaMemcpyAsync(new_res.ptr,res.ptr,m*8192*sizeof(float),cudaMemcpyDeviceToDevice,s));
        auto *w=weights.ptr;
        auto *down=w+8192,*up=down+plane,*inject=up+plane;
        auto baseline=[&](int i) {
            hc_add<<<dim3(8,m),256,0,s>>>(ref_res.ptr,prev.ptr,ref_inj.ptr);
            TEST(a100_mix(s,ref_res.ptr,w+i*step,down+i*step,up+i*step,inject+i*step,
                aux.ptr,low.ptr,buf.ptr,ref_inj.ptr,out.ptr,m,scratch.ptr));
        };
        auto fused=[&](int i) {
            TEST(a100_mix(s,new_res.ptr,w+i*step,down+i*step,up+i*step,inject+i*step,
                aux.ptr,low.ptr,buf.ptr,new_inj.ptr,out.ptr,m,scratch.ptr,prev.ptr));
        };
        baseline(0);
        OK(cudaStreamSynchronize(s));
        auto ref=out.get(m*2048);
        fused(0);
        OK(cudaStreamSynchronize(s));
        TEST(new_res.matches(ref_res.get(m*8192)));
        TEST(new_inj.matches(ref_inj.get(m*4)));
        TEST(out.matches(ref));
        float a=time_graph(s,images,baseline);
        float b=time_graph(s,images,fused,m==1?3:4);
        TEST(new_res.matches(ref_res.get(m*8192)));
        TEST(new_inj.matches(ref_inj.get(m*4)));
        hc_add<<<dim3(8,m),256,0,s>>>(ref_res.ptr,prev.ptr,ref_inj.ptr);
        TEST(a100_mix(s,ref_res.ptr,w,down,up,nullptr,aux.ptr,low.ptr,buf.ptr,ref_inj.ptr,out.ptr,m,scratch.ptr));
        OK(cudaStreamSynchronize(s));
        auto final_ref=out.get(m*2048);
        TEST(a100_mix(s,new_res.ptr,w,down,up,nullptr,aux.ptr,low.ptr,buf.ptr,new_inj.ptr,out.ptr,m,scratch.ptr,prev.ptr));
        OK(cudaStreamSynchronize(s));
        TEST(new_res.matches(ref_res.get(m*8192)));
        TEST(new_inj.matches(ref_inj.get(m*4)));
        TEST(out.matches(final_ref));
        printf("{\"op\":\"inject_norm\",\"m\":%d,\"baseline_us\":%.3f,\"fused_us\":%.3f}\n",m,a,b);
    }
    void cpu_mix(const std::vector<float>& dst,const std::vector<float> &coeff) {
        auto w=weights.get(step);
        auto input=res.get(8192);
        std::vector<float> norm(8192),norm_b(8192),low_b(256),expected(2048);
        for(int j=0;j<4;j++) {
            double z=0;
            for(int k=0;k<2048;k++) {
                double v=input[j*2048+k];
                z+=v*v;
            }
            for(int k=0;k<2048;k++) {
                int i=j*2048+k;
                norm[i]=input[i]*(1.+double(float(w[i])))/std::sqrt(z/2048.+1.e-6);
                norm_b[i]=float(BF(norm[i]));
            }
        }
        auto prod=[&](int start,const std::vector<float>& x) {
            double a=0;
            for(size_t i=0;i<x.size();i++) a+=double(x[i])*float(w[start+i]);
            return a;
        };
        for(int i=0;i<256;i++) {
            double a=.25*prod(8192+i*8192,norm_b);
            low_b[i]=float(BF(float(a/(1.+std::exp(-a)))));
        }
        for(int i=0;i<8192;i++) {
            double a=prod(8192+plane+i*256,low_b);
            expected[i%2048]+=.25*norm[i]/(1.+std::exp(-a));
        }
        for(int j=0;j<4;j++) {
            double a=prod(8192+2*plane+j*8192,norm_b);
            TEST(std::abs(a-coeff[j])<0.0001);
        }
        double err=relative(expected,dst);
        printf("{\"op\":\"mix_cpu\",\"relative\":%.6g}\n",err);
        TEST(err<0.00015);
    }
    void mix(int m,bool add,bool fast,int i,float *input) {
        auto *w=weights.ptr+i*step;
        auto *down=w+8192,*up=down+plane,*inject=add?up+plane:nullptr;
        if(fast) {
            TEST(a100_mix(s,input,w,down,up,inject,aux.ptr,low.ptr,buf.ptr,inj.ptr,out.ptr,m,scratch.ptr));
        } else {
            hc_norm<<<dim3(4,m),256,0,s>>>(input,w,aux.ptr);
            old_gemm(s,aux.ptr,down,low.ptr,m,256,8192);
            if(add) old_gemm(s,aux.ptr,inject,inj.ptr,m,4,8192);
            hc_silu<<<m,256,0,s>>>(low.ptr);
            old_gemm(s,low.ptr,up,buf.ptr,m,8192,256);
            hc_mix<<<dim3(8,m),256,0,s>>>(aux.ptr,buf.ptr,out.ptr);
        }
    }
    void check_quant(int m,const std::vector<BF> &packed) {
        Buffer<int8_t> q(m*2048);
        Buffer<float> scales(m);
        Buffer<BF> taps(m*10240);
        for(int n:{64,128,640}) {
            int slot=m%5;
            auto tap=n==64?taps.ptr+slot*2048:nullptr;
            OK(a100_quantize(s,out.ptr,q.ptr,scales.ptr,m,2048));
            hc80::run<2048,16>(s,out.ptr,weights.ptr+(images-1)*step,aux.ptr,m,n);
            auto fused=[&](int i) {
                hc80::project_quant(s,out.ptr,scratch.ptr+m*256,weights.ptr+i*step,aux.ptr,q.ptr,scales.ptr,tap,m,n);
            };
            OK(cudaStreamSynchronize(s));
            auto expected=q.get(m*2048);
            auto values=scales.get(m),projection=aux.get(m*n);
            OK(cudaMemsetAsync(q.ptr,0x80,m*2048,s));
            OK(cudaMemsetAsync(scales.ptr,0xff,m*sizeof(float),s));
            OK(cudaMemsetAsync(aux.ptr,0xff,m*n*sizeof(float),s));
            OK(cudaMemsetAsync(taps.ptr,0,m*10240*sizeof(BF),s));
            time_graph(s,images,fused,1);
            TEST(q.matches(expected));TEST(scales.matches(values));TEST(aux.matches(projection));
            std::vector<BF> saved(m*10240,BF(0.f));
            if(tap) for(int row=0;row<m;row++)
                std::copy_n(packed.data()+m*256+row*2048,2048,saved.data()+row*10240+slot*2048);
            TEST(taps.matches(saved));
        }
    }
    void check_mix(int m,bool add,bool bench) {
        mix(m,add,false,0,res.ptr);
        OK(cudaStreamSynchronize(s));
        auto ref=out.get(m*2048),ref_i=inj.get(add?m*4:0);
        OK(cudaMemsetAsync(out.ptr,0xff,ref.size()*4,s));
        OK(cudaMemsetAsync(inj.ptr,0xff,m*16,s));
        mix(m,add,true,0,res.ptr);
        OK(cudaStreamSynchronize(s));
        auto dst=out.get(m*2048),dst_i=inj.get(add?m*4:0);
        auto packed=scratch.get(m*2304);
        for(int i=0;i<m*2048;i++) TEST(float(packed[m*256+i])==float(BF(dst[i])));
        if(add) check_quant(m,packed);
        if(add && m==1) cpu_mix(dst,dst_i);
        double er=relative(ref,dst),ei=relative(ref_i,dst_i);
        if(!(er<0.00015 && ei<0.00001)) fprintf(stderr,"mix m=%d relative=%.9g inj=%.9g\n",m,er,ei);
        TEST(er<0.00015 && ei<0.00001);
        for(int i=0;i<m;i++) {
            mix(1,add,true,0,res.ptr+i*8192);
            OK(cudaStreamSynchronize(s));
            auto one=out.get(2048);
            TEST(!std::memcmp(one.data(),dst.data()+i*2048,2048*sizeof(float)));
            if(add) TEST(!std::memcmp(inj.get(4).data(),dst_i.data()+i*4,4*sizeof(float)));
        }
        float base=0,fast=0;
        if(bench){
            base=time_graph(s,images,[&](int i){mix(m,add,false,i,res.ptr);});
            fast=time_graph(s,images,[&](int i){mix(m,add,true,i,res.ptr);});
        }
        printf("{\"op\":\"mix\",\"m\":%d,\"inject\":%d,\"relative\":%.4g,\"inj_relative\":%.4g,\"base_us\":%.3f,\"fast_us\":%.3f}\n",m,int(add),er,ei,base,fast);
    }
    void check_gemm(int m,int n,int k) {
        const int copies=std::min(int(elements/(n*k)),256);
        auto fast_op=[&](int i) {
            TEST(a100_bf_small(s,res.ptr,weights.ptr+i*n*k,buf.ptr,m,n,k,scratch.ptr));
        };
        auto old=[&](int i) { old_gemm(s,res.ptr,weights.ptr+i*n*k,buf.ptr,m,n,k); };
        old(0);
        OK(cudaStreamSynchronize(s));
        auto ref=buf.get(m*n);
        OK(cudaMemsetAsync(buf.ptr,0xff,m*n*4,s));
        fast_op(0);
        OK(cudaStreamSynchronize(s));
        auto dst=buf.get(m*n);
        double er=relative(ref,dst);
        if(!(er<0.00001)) fprintf(stderr,"gemm m=%d n=%d k=%d relative=%.9g\n",m,n,k,er);
        TEST(er<0.00001);
        for(int i=0;i<m;i++) {
            TEST(a100_bf_small(s,res.ptr+i*k,weights.ptr,buf.ptr,1,n,k,scratch.ptr));
            OK(cudaStreamSynchronize(s));
            TEST(!std::memcmp(buf.get(n).data(),dst.data()+i*n,n*sizeof(float)));
        }
        if(k==2048 && (n==2048 || n==8192)) {
            to_bf16<<<m*k/1024,256,0,s>>>(res.ptr,scratch.ptr,m*k);
            OK(cudaMemsetAsync(buf.ptr,0xff,m*n*4,s));
            auto packed=[&](int i) {
                TEST(a100_bf_packed(s,scratch.ptr,weights.ptr+i*n*k,buf.ptr,m,n,k));
            };
            packed(0);
            OK(cudaStreamSynchronize(s));
            TEST(buf.matches(dst));
            printf("{\"op\":\"lexical\",\"m\":%d,\"n\":%d,\"fast_us\":%.3f}\n",m,n,time_graph(s,copies,packed));
        }
        auto x=res.get(m*k);
        std::vector<BF> w(k);
        double a=0,b=0;
        for(int j=0;j<8;j++) {
            int r=(j*2131+31)%n;
            OK(cudaMemcpy(w.data(),weights.ptr+r*k,k*sizeof(BF),cudaMemcpyDeviceToHost));
            for(int i=0;i<m;i++){
                double sum=0;
                for(int c=0;c<k;c++) sum+=double(float(BF(x[i*k+c])))*float(w[c]);
                double v=sum-dst[i*n+r];
                a+=v*v;
                b+=sum*sum;
            }
        }
        TEST(std::sqrt(a/b)<0.00001);
        float base=time_graph(s,copies,old);
        float fast=time_graph(s,copies,fast_op);
        printf("{\"op\":\"gemm\",\"m\":%d,\"n\":%d,\"k\":%d,\"relative\":%.4g,\"cpu_relative\":%.4g,\"copies\":%d,\"base_us\":%.3f,\"fast_us\":%.3f}\n",m,n,k,er,std::sqrt(a/b),copies,base,fast);
    }
};

static void check_deferred(cudaStream_t s,int m) {
    namespace e=perence_a100_experts;
    int n=m*8192,kept=m<=32?n:4*m;
    Buffer<float> terms(m*9*2048),scores(m*8),gate(m),inj(m*4),prev(m*2048);
    Buffer<float> a(n),b(n),out(kept),ref(kept);
    Buffer<BF> w(8192),rounded(n),packed(n);
    init<<<m*72,256,0,s>>>(terms.ptr,m*9*2048,4921,.25f);
    init<<<(m+31)/32,256,0,s>>>(scores.ptr,m*8,99,.2f);
    init<<<(m+255)/256,256,0,s>>>(gate.ptr,m,12,128.f);
    init<<<(m+63)/64,256,0,s>>>(inj.ptr,m*4,879,2.f);
    init<<<32,256,0,s>>>(w.ptr,8192,984,.6f);
    init<<<m*32,256,0,s>>>(a.ptr,n,239,2.f);
    OK(cudaMemcpyAsync(b.ptr,a.ptr,4*n,cudaMemcpyDeviceToDevice,s));
    e::Reduction r{reinterpret_cast<float4*>(terms.ptr),scores.ptr,gate.ptr};
    auto baseline=[&](int) {
        e::combine<<<2*m,256,0,s>>>(r.scores,r.terms,reinterpret_cast<float4*>(prev.ptr),r.gate,m);
        if(m<=32) hc80::norm<true><<<dim3(4,m),512,0,s>>>(a.ptr,w.ptr,ref.ptr,packed.ptr,prev.ptr,inj.ptr);
        else hc80::norm<true,true><<<dim3(4,m),512,0,s>>>(a.ptr,w.ptr,ref.ptr,packed.ptr,prev.ptr,inj.ptr);
    };
    auto fused=[&](int) {hc80::apply_experts(s,b.ptr,w.ptr,out.ptr,rounded.ptr,inj.ptr,r,m);};
    auto verify=[&] {
        OK(cudaStreamSynchronize(s));
        TEST(b.matches(a.get(n)));
        TEST(out.matches(ref.get(kept)));
        TEST(rounded.matches(packed.get(n)));
    };
    baseline(0);
    fused(0);
    verify();
    float split=time_graph(s,4,baseline,2),joined=time_graph(s,4,fused,1);
    verify();
    printf("{\"op\":\"deferred\",\"m\":%d,\"base_us\":%.3f,\"fast_us\":%.3f}\n",m,split,joined);
}

template<class F> static void check_storage(F kernel) {
    cudaFuncAttributes attr;
    OK(cudaFuncGetAttributes(&attr,kernel));
    TEST(!attr.localSizeBytes);
}

int main(int argc,char **argv) {
    check_storage(hc80::norm<true>);
    check_storage(hc80::norm<false>);
    check_storage(hc80::norm<true,false,1>);
    check_storage(hc80::norm<true,false,2>);
    check_storage(hc80::norm<true,true,2>);
    check_storage(hc80::norm<true,true,4>);
    check_storage(hc80::down<false>);
    check_storage(hc80::down<true>);
    check_storage(hc80::side_quant<false>);
    check_storage(hc80::side_quant<true>);
    check_storage(hc80::side_quant<true,2>);
    check_storage(hc80::up<false,true,true>);
    check_storage(hc80::up<false,false,true>);
    check_storage(hc80::up<true,false,true>);
    check_storage(hc80::finish);
    check_storage(hc80::panel<32,true,BF>);
    check_storage(hc80::panel<16,false,float>);
    check_storage(hc80::panel<32,false,float>);
    check_storage(hc80::panel<16,false,BF>);
    check_storage(hc80::panel<32,false,BF>);
    Trial t;
    t.check_panels();
    for(int m:{4,8,16,20,21,24,32,33,48,49,64,96,127,128,256,512,1024,2048}) check_deferred(t.s,m);
    for(int i=1;i<argc;i++) {
        int m=std::atoi(argv[i]);
        TEST(m>0 && m<=max_m);
        t.check_mix(m,true,true);
        t.check_mix(m,false,false);
        t.check_residual(m);
        for(int n:{64,256,512,640,2048,2560,8192,12288}) t.check_gemm(m,n,2048);
        t.check_gemm(m,2048,6144);
        t.check_gemm(m,2048,10240);
        std::fflush(stdout);
    }
    TEST(argc>1);
    return 0;
}
