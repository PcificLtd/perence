#define PERENCE_HOPPER
#include "check.cuh"
#include "../kernels/linear.cuh"
#include "../kernels/experts.cuh"
#include "../../perence-a100/kernels/hyper.cuh"

#include <cstring>

static void projection_order(const BF *down,const BF *weights) {
    cudaStream_t stream;
    check_cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    Buffer<BF> up(256*8192),source(32*8192),packed(source.n),expected(source.n);
    Buffer<float> x(source.n),res(source.n),partial(source.n),a(32*2052),b(a.n);
    for(size_t i=0;i<up.n;i++) up[i]=BF(sample(i+917));
    for(size_t i=0;i<x.n;i++) x[i]=sample(i+113);
    for(int m:{1,2,4,7,8,9,12,16,17,23,24,32}) {
        for(bool active:{false,true}) {
            auto *inj=active?weights:nullptr;
            auto norm=[&](BF *dst) {
                hc80::norm<false><<<dim3(4,m),512,0,stream>>>(res.p,down,x.p,dst,nullptr,nullptr);
            };
            auto run=[&]{
                if(m<=8) norm(packed.p);
                else check_cuda(cudaMemcpyAsync(packed.p,source.p,m*8192*sizeof(BF),cudaMemcpyDeviceToDevice,stream));
                auto call=[&](auto launch) {
                    launch(stream,down,up.p,inj,x.p,partial.p,b.p+2048*m,b.p,m,packed.p);
                };
                if(m<=8) call(hc80::apply<false>);
                else if(m<24) call(hc80::apply<true>);
                else call(hc80::apply<true,true>);
            };
            cudaGraph_t graph;
            cudaGraphExec_t plan;
            check_cuda(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            run();
            check_cuda(cudaStreamEndCapture(stream,&graph));
            check_cuda(cudaGraphInstantiate(&plan,graph,0));
            check_cuda(cudaGraphDestroy(graph));
            for(int test=0;test<3;test++) {
                for(int i=0;i<m*8192;i++) {
                    if(m<=8) res[i]=sample(i+347*test+m);
                    else source[i]=BF(sample(i+347*test+m));
                }
                if(m<=8) norm(source.p);
                auto serial=[&](auto wide) {
                    constexpr bool both=decltype(wide)::value;
                    int tiles=both?(m+15)/16:1;
                    hc80::down<both><<<dim3(inj?33:32,16,tiles),128,0,stream>>>(source.p,down,inj,partial.p,m);
                    hc80::finish<<<dim3(inj?5:4,m),64,0,stream>>>(partial.p,expected.p,inj?a.p+2048*m:nullptr);
                    hc80::up<both,false,true><<<dim3(256,tiles),256,0,stream>>>(x.p,expected.p,up.p,a.p,m,expected.p+256*m);
                };
                if(m<=8) serial(std::false_type{});
                else serial(std::true_type{});
                check_cuda(cudaMemsetAsync(partial.p,0xff,partial.n*sizeof(float),stream));
                if(test) check_cuda(cudaGraphLaunch(plan,stream));
                else run();
                check_cuda(cudaStreamSynchronize(stream));
                int skip=m==1?256:0;
                if(std::memcmp(a.p,b.p,m*(2048+4*active)*sizeof(float)) ||
                   std::memcmp(packed.p+skip,expected.p+skip,(m*2304-skip)*sizeof(BF))) {
                    std::fprintf(stderr,"Dependent projection mismatch m=%d injection=%d pass=%d\n",m,active,test);
                    std::exit(1);
                }
            }
            check_cuda(cudaGraphExecDestroy(plan));
        }
    }
    check_cuda(cudaStreamDestroy(stream));
}

static void check_side() {
    Buffer<BF> weights(640*2048),packed(512*2048),taps(512*10240);
    Buffer<float> x(packed.n),a(512*640),b(a.n),s(512),t(s.n);
    Buffer<int8_t> ref(packed.n),q(ref.n);
    for(size_t i=0;i<weights.n;i++) weights[i]=BF(sample(i+719));
    for(size_t i=0;i<packed.n;i++) packed[i]=BF(x[i]=i<2048?0:sample(i+431));
    for(int n:{64,128,640}) {
        for(int m:{32,33,39,63,64,65,96,127,128,129,192,255,256,257,384,511,512,513}) {
            int limit=n==640?128:n==128?256:512;
            if(hc80::combined_projection(m,n)!=(m<=limit)) std::exit(2);
            if(m>limit) continue;
            int layer=(m%5)*2048;
            check_cuda(cudaMemset(taps.p,0,m*10240*sizeof(BF)));
            check_cuda(hopper::quantize(nullptr,x.p,ref.p,s.p,m,2048));
            if(!hc80::narrow(nullptr,packed.p,weights.p,a.p,m,n))
                hc80::run<2048,16>(nullptr,packed.p,weights.p,a.p,m,n);
            hc80::project_quant(nullptr,x.p,packed.p,weights.p,b.p,q.p,t.p,taps.p+layer,m,n);
            check_cuda(cudaDeviceSynchronize());
            if(std::memcmp(a.p,b.p,m*n*sizeof(float)) || std::memcmp(s.p,t.p,m*sizeof(float)) ||
               std::memcmp(ref.p,q.p,m*2048)) {
                std::fprintf(stderr,"combined projection mismatch m=%d n=%d\n",m,n);
                std::exit(1);
            }
            for(int i=0;i<m;i++) {
                auto src=packed.p+i*2048,dst=taps.p+i*10240;
                for(int j=0;j<10240;j+=2048)
                    if(j==layer?std::memcmp(src,dst+j,2048*sizeof(BF)):std::any_of(dst+j,dst+j+2048,[](BF x){return float(x)!=0;}))
                        std::exit(3);
            }
        }
    }
}

int main() {
    check_side();
    constexpr int k=8192;
    Buffer<BF> x(1024*k),w(256*k),injection(4*k);
    for(size_t i=0;i<x.n;i++) x[i]=BF(sample(i+799));
    for(size_t i=0;i<w.n;i++) w[i]=BF(sample(i+601));
    for(size_t i=0;i<injection.n;i++) injection[i]=BF(sample(i+207));
    projection_order(w.p,injection.p);
    for(int m:{24,31,32,33,63,64,65,127,128,129,354,885,1024}) {
        Buffer<float> reference(m*16*264),result(reference.n);
        for(bool active:{false,true}) {
            const BF *inj=active?injection.p:nullptr;
            check_cuda(cudaMemset(reference.p,0,reference.n*sizeof(float)));
            check_cuda(cudaMemset(result.p,0,result.n*sizeof(float)));
            hc80::panel<32,true><<<dim3(active?9:8,16,(m+31)/32),128>>>(x.p,w.p,reference.p,m,264,inj);
            hopper::project_links(nullptr,x.p,w.p,inj,result.p,m);
            check_cuda(cudaDeviceSynchronize());
            for(size_t i=0;i<reference.n;i++) {
                if(!std::isfinite(result[i]) || reference[i]!=result[i]) {
                    std::fprintf(stderr,"Link mismatch %d %d %zu %.9g %.9g\n",m,active,i,result[i],reference[i]);
                    return 1;
                }
            }
        }
        std::printf("Matched all 16 parts for %d rows\n",m);
    }
}
