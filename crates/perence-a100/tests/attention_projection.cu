#include "../kernels/machine.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>

template<typename T>
T *upload(Device &d,const std::vector<T> &v) {
    T *p=d.alloc<T>(v.size());
    check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    return p;
}

template<typename T>
std::vector<T> copy(const T *p,int n) {
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
    return v;
}

template<typename F>
float measure(Device &d,F f) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t start,stop;
    f();
    check(cudaStreamSynchronize(d.stream));
    check(cudaStreamBeginCapture(d.stream,cudaStreamCaptureModeThreadLocal));
    f();
    check(cudaStreamEndCapture(d.stream,&graph));
    check(cudaGraphInstantiate(&exec,graph,0));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaGraphLaunch(exec,d.stream));
    check(cudaEventRecord(start,d.stream));
    for(int i=0;i<100;i++) check(cudaGraphLaunch(exec,d.stream));
    check(cudaEventRecord(stop,d.stream));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms,start,stop));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    return ms*10.f;
}

int main() {
    setbuf(stdout,nullptr);
    Device d;
    check(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    check(cublasCreate(&d.handle));
    check(cublasSetStream(d.handle,d.stream));
    check(cublasSetWorkspace(d.handle,d.alloc<uint8_t>(32<<20),32<<20));
    constexpr int m=2048,n=2304,split=2046;
    d.bf_input=d.alloc<BF>(m*(2048+256));
    std::vector<float> input((m+16)*2048);
    std::vector<BF> weights(640*2048);
    std::vector<Row> rows(m+16);
    std::vector<int> pages(4096,-1);
    for(int j=0;j<9;j++) pages[j]=8-j;
    for(int j=0;j<int(rows.size());j++){
        rows[j].pos=j;
        rows[j].rope=j;
    }
    for(unsigned j=0;j<input.size();j++) input[j]=float(int((j*0x9e3779b9u)>>15)-65536)/65536.f;
    for(unsigned j=0;j<weights.size();j++) weights[j]=BF(float(int((j*0x85ebca77u)>>16)-32768)/32768.f);
    auto *x=upload(d,input);
    auto *w=upload(d,weights);
    auto *r=upload(d,rows);
    auto *map=upload(d,pages);
    auto *zero=upload(d,std::vector<BF>(128,BF(0)));
    auto *full=d.alloc<float>(m*640);
    auto *small=d.alloc<float>(m*640);
    auto *scores=d.alloc<float>(attention_words(n,m));
    auto *raw1=d.alloc<BF>(n*raw_width);
    auto *raw2=d.alloc<BF>(n*raw_width);
    auto *k1=d.alloc<BF>(n*32);
    auto *k2=d.alloc<BF>(n*32);
    auto *t1=d.alloc<int>(16*512);
    auto *t2=d.alloc<int>(16*512);
    auto stage=[&](int count,int start=0){
        to_bf16<<<count*2,256,0,d.stream>>>(x+start*2048,d.bf_input+count*256,count*2048);
    };
    auto run=[&](int count,bool short_keys,int start=0){
        float *q=short_keys?small:full;
        int width=short_keys?index_width(count,512):640;
        a100_project(d,x+start*2048,w+(640-width)*2048,q,count,width);
        launch_index(d.stream,r+start,map,q,zero,zero,short_keys?raw2:raw1,short_keys?k2:k1,
                     count,count,512,scores,nullptr,width);
    };
    check(cudaMemset(small,0,m*640*sizeof(float)));
    assert(index_width(1025,512)==640 && index_width(1,576)==640);
    std::vector<int> counts(64);
    std::iota(counts.begin(),counts.end(),1);
    for(int n:{65,77,96,127,128,129,192,240,256,512,513,768,1024}) counts.push_back(n);
    for(int count:counts){
        assert(index_width(count,512)==128 && index_width(count,576)==640);
        stage(count);
        float a=measure(d,[&]{run(count,false);});
        float b=measure(d,[&]{run(count,true);});
        double delta=0,norm=0;
        auto large=copy(full,count*640);
        auto thin=copy(small,count*128);
        for(int i=0;i<count;i++) for(int j=0;j<128;j++){
            double target=large[i*640+512+j],q=thin[i*128+j];
            norm+=target*target;
            delta+=(q-target)*(q-target);
        }
        printf("m=%d full_us=%.4f narrow_us=%.4f projection_error=%g\n",count,a,b,sqrt(delta/norm));
        assert(delta==0.);
    }
    for(int tail:{30,33,47,63,64,65,97,255,513,1024}) {
        for(bool short_keys:{false,true}) {
            stage(split-tail);
            run(split-tail,short_keys);
            stage(tail,split-tail);
            run(tail,short_keys,split-tail);
        }
        for(int j=0;j<2;j++) {
            stage(16,split);
            a100_project(d,x+split*2048,w,full,16,640);
            launch_index(d.stream,r+split,map,full,zero,zero,j?raw2:raw1,j?k2:k1,16,16,576,scores,j?t2:t1);
        }
        check(cudaStreamSynchronize(d.stream));
        auto a=copy(k1,n*32),b=copy(k2,n*32);
        double norm=0,delta=0;
        for(int g=0;g<(split+16)/4;g++) for(int j=0;j<128;j++){
            int p=key_column((pages[g/64]*64+g%64)*128+j);
            double target=float(a[p]),q=float(b[p]);
            norm+=target*target;
            delta+=(q-target)*(q-target);
        }
        auto ta=copy(t1+5*512,11*512),tb=copy(t2+5*512,11*512);
        int mismatch=std::inner_product(ta.begin(),ta.end(),tb.begin(),0,std::plus<int>(),std::not_equal_to<int>());
        printf("crossing 2048 tokens tail=%d compressed_error=%g selection_mismatch=%d\n",tail,sqrt(delta/norm),mismatch);
        assert(delta==0. && mismatch==0);
    }
}
