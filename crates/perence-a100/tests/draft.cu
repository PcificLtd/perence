#include "../kernels/draft.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

static void expect(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "draft mismatch at line %d\n", line);
        std::exit(1);
    }
}

#define REQUIRE(x) expect((x),__LINE__)

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(rc));
        std::exit(2);
    }
}

template<class T>
static std::vector<T> readback(const T *device, size_t count) {
    std::vector<T> values(count);
    check(cudaMemcpy(values.data(),device,count*sizeof(T),cudaMemcpyDeviceToHost));
    return values;
}

template<class T>
static void put(T *device, const std::vector<T> &values) {
    check(cudaMemcpy(device,values.data(),values.size()*sizeof(T),cudaMemcpyHostToDevice));
    check(cudaStreamSynchronize(nullptr));
}

struct TestDevice {
    int slots=64, chunk=2048, largest=0;
    cudaStream_t stream;
    cublasHandle_t handle;
    BF *converted;
    std::vector<void *> memory;
    std::map<std::string,std::pair<BF*,size_t>> weights;

    template<class T> T *alloc(size_t count) {
        T *p;
        check(cudaMalloc(&p,count*sizeof(T)));
        memory.push_back(p);
        check(cudaMemsetAsync(p,0,count*sizeof(T),stream));
        return p;
    }

    TestDevice() {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        REQUIRE(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS);
        REQUIRE(cublasSetStream(handle,stream)==CUBLAS_STATUS_SUCCESS);
        converted=alloc<BF>(size_t(chunk)*10240);
        BF *ones=alloc<BF>(2048);
        BF *fused=alloc<BF>(12288*2048);
        BF *fc=alloc<BF>(2048*10240);
        BF *codes=alloc<BF>(248320*256);
        BF *kernel=alloc<BF>(4*2048);
        BF *selector=alloc<BF>(256*2048);
        check(cudaStreamSynchronize(stream));
        put(ones,std::vector<BF>(2048,BF(1.f)));
        put(kernel,std::vector<BF>(2048,BF(1.f)));
        put(kernel+4096,std::vector<BF>(2048,BF(1.f)));
        put(fc,std::vector<BF>{BF(1.f)});
        put(fused+2048*2048,std::vector<BF>{BF(1.f)});
        put(fused+2304*2048,std::vector<BF>{BF(1.f)});
        weights["fc.weight"]={fc,2048*10240};
        weights["hidden_norm.weight"]={ones,2048};
        weights["norm.weight"]={ones,2048};
        weights["candidate_selector.predecessor_codebook"]={codes,248320*256};
        weights["candidate_selector.successor_codebook"]={codes,248320*256};
        weights["candidate_selector.hidden_projection.weight"]={selector,256*2048};
        weights["input_layernorm.weight"]={ones,2048};
        weights["post_attention_layernorm.weight"]={ones,2048};
        weights["attention_conv.kernel_projection.weight"]={fused,512*2048};
        weights["attention_conv.base_kernel"]={kernel,4*2048};
        weights["mlp_conv.kernel_projection.weight"]={fused,512*2048};
        weights["mlp_conv.base_kernel"]={kernel,4*2048};
        weights["self_attn.q_norm.weight"]={ones,128};
        weights["self_attn.k_norm.weight"]={ones,128};
        weights["self_attn.q_proj.weight"]={fused,2048*2048};
        weights["self_attn.k_proj.weight"]={fused+2048*2048,256*2048};
        weights["self_attn.v_proj.weight"]={fused+2304*2048,256*2048};
        weights["self_attn.o_proj.weight"]={fused,2048*2048};
        weights["mlp.gate_proj.weight"]={fused,6144*2048};
        weights["mlp.up_proj.weight"]={fused+6144*2048,6144*2048};
        weights["mlp.down_proj.weight"]={fused,2048*6144};
    }

    const BF *bf(const std::string &name,size_t elements) {
        REQUIRE(name.rfind("draft.",0)==0);
        std::string key=name.substr(6);
        if(key.rfind("layers.",0)==0) {
            REQUIRE(key[7]>='0' && key[7]<='4');
            key=key.substr(9);
        }
        auto it=weights.find(key);
        REQUIRE(it!=weights.end() && it->second.second==elements);
        return it->second.first;
    }

    void gemm(const float *x,const BF *w,float *out,int m,int n,int k) {
        REQUIRE(m>0 && m<=chunk && k<=10240);
        largest=std::max(largest,m);
        if(a100_bf_small(stream,x,w,out,m,n,k,converted)) return;
        to_bf16<<<(m*k+1023)/1024,256,0,stream>>>(x,converted,m*k);
        gemm_bf(converted,w,out,m,n,k);
    }

    void gemm_bf(const BF *x,const BF *w,float *out,int m,int n,int k) {
        REQUIRE(m>0 && m<=chunk && k<=10240);
        largest=std::max(largest,m);
        const float alpha=1, beta=0;
        REQUIRE(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,w,CUDA_R_16BF,k,
                            x,CUDA_R_16BF,k,&beta,out,CUDA_R_32F,n,
                            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP)==CUBLAS_STATUS_SUCCESS);
    }

    ~TestDevice() {
        check(cudaStreamSynchronize(stream));
        REQUIRE(cublasDestroy(handle)==CUBLAS_STATUS_SUCCESS);
        for(void *ptr: memory) check(cudaFree(ptr));
        check(cudaStreamDestroy(stream));
    }
};

static_assert(std::is_same_v<decltype(A100Draft::norm),BF*>);
static_assert(std::is_same_v<decltype(A100Draft::residual),BF*>);
static_assert(std::is_same_v<decltype(A100Draft::block),BF*>);

static int8_t head_weight(int value) {
#ifdef PERENCE_HOPPER
    return int8_t(__nv_fp8_e4m3(float(value)).__x);
#else
    return int8_t(value);
#endif
}

static void mapped_head(TestDevice &d,A100Draft draft,Row *anchors,int8_t *head) {
    constexpr int prefix=65536,count=prefix+276;
    std::vector<int> labels(count);
    std::iota(labels.begin(),labels.end(),0);
    for(int i=prefix;i<count;i++) labels[i]=draft80::vocabulary-1-97*(i-prefix);
    auto before=d.memory.size();
    check(draft.set_shortlist(d,labels.data(),count));
    REQUIRE(d.memory.size()==before+1);
    int ids[]={labels.back(),labels[prefix+144],labels[prefix]};
    for(int id:ids) put(head+id*2048,std::vector<int8_t>{head_weight(63)});
    put(head+(prefix+3)*2048,std::vector<int8_t>{head_weight(127)});
    for(int batch:{1,2,9,64}) for(int steps:{1,7}) {
        int m=batch*steps;
        check(draft.propose(d,anchors,batch,steps,nullptr,nullptr,true));
        check(cudaStreamSynchronize(d.stream));
        REQUIRE(readback(draft.tokens,m)==std::vector<int>(m,ids[0]));
        auto chosen=readback(draft.ids,m*16);
        for(int i=0;i<m;i++) for(int j=0;j<16;j++)
            REQUIRE(chosen[i*16+j]==(j<3?ids[j]:j-3));
        auto tail=readback(draft.logits+prefix,count-prefix);
        for(int j=0;j<count-prefix;j++)
            REQUIRE((tail[j]>0)==(j==0 || j==144 || j==275));
    }
    for(int id:ids) put(head+id*2048,std::vector<int8_t>{0});
    put(head+(prefix+3)*2048,std::vector<int8_t>{0});
}

static void proposal_prefix(TestDevice &d,A100Draft &draft,const Row *anchors,
                            const float *temperatures,const float *uniforms) {
    for(bool shortlist:{false,true}) for(int batch:{2,9,64}) {
        check(draft.propose(d,anchors,batch,7,temperatures,uniforms,shortlist));
        check(cudaStreamSynchronize(d.stream));
        auto angles=readback(draft.phase,batch*8*64);
        auto tokens=readback(draft.tokens,batch*7),ids=readback(draft.ids,batch*7*16);
        auto scores=readback(draft.values,batch*7*16),probs=readback(draft.probs,batch*7*16);
        check(cudaMemsetAsync(draft.phase,0xff,batch*8*64*sizeof(float2),d.stream));
        check(cudaMemsetAsync(draft.tokens,0xff,batch*7*sizeof(int),d.stream));
        check(draft.propose(d,anchors,batch,3,temperatures,uniforms,shortlist));
        check(cudaStreamSynchronize(d.stream));
        auto actual=readback(draft.phase,batch*8*64);
        auto t=readback(draft.tokens,batch*7),k=readback(draft.ids,batch*3*16);
        auto v=readback(draft.values,batch*3*16),p=readback(draft.probs,batch*3*16);
        REQUIRE(!std::memcmp(actual.data(),angles.data(),angles.size()*sizeof(float2)));
        for(int b=0;b<batch;b++) {
            REQUIRE(!std::memcmp(t.data()+b*3,tokens.data()+b*7,3*sizeof(int)));
            REQUIRE(!std::memcmp(k.data()+b*48,ids.data()+b*112,48*sizeof(int)));
            REQUIRE(!std::memcmp(v.data()+b*48,scores.data()+b*112,48*sizeof(float)));
            REQUIRE(!std::memcmp(p.data()+b*48,probs.data()+b*112,48*sizeof(float)));
        }
        for(int i=batch*3;i<batch*7;i++) REQUIRE(t[i]==-1);
    }
}

static void full(TestDevice &d) {
    A100Draft draft{};
    BF *embed=d.alloc<BF>(248320*2048);
    int8_t *head=d.alloc<int8_t>(248320*2048);
    float *scales=d.alloc<float>(248320);
    BF *taps=d.alloc<BF>(2*10240);
    auto *rows=d.alloc<Row>(2), *anchors=d.alloc<Row>(64);
    auto *temperatures=d.alloc<float>(64), *uniforms=d.alloc<float>(64*7);
    auto *scratch=d.alloc<float>(512*draft80::vocabulary);
    auto *parts=d.alloc<draft80::Key>(512*draft80::partitions*32);
    bool rejected=false;
    auto *ring=d.alloc<BF>(d.slots*A100Draft::slot_values);
    try { draft.init(d,embed,head,scales,ring,scratch,parts,447); }
    catch(const std::exception &) { rejected=true; }
    REQUIRE(rejected);
    draft.init(d,embed,head,scales,ring,scratch,parts,512);
    REQUIRE(draft.ring==ring);
    REQUIRE(draft.logits==scratch && draft.work==scratch && draft.partial==parts);
    check(cudaStreamSynchronize(d.stream));
    put(embed+248077*2048,std::vector<BF>{BF(1.f)});
    put(anchors,std::vector<Row>{{1,1,1,42,0,0,-1,0},{0,1,1,10,0,0,-1,0}});
    put(rows,std::vector<Row>{{1,0,0,27,0,0,-1,0},{0,0,0,7,0,0,-1,0}});
    put(taps,std::vector<BF>{BF(1.f)});
    put(taps+10240,std::vector<BF>{BF(-1.f)});
    put(scales,std::vector<float>(248320,1.f/128.f));
    for (int j=0;j<16;++j) put(head+2048*j,std::vector<int8_t>{head_weight(16-j)});
    put(temperatures,std::vector<float>{0.f,1.f});
    put(uniforms,std::vector<float>(14,.875f));
    REQUIRE(draft.ingest(d,rows,taps,0)==cudaErrorInvalidValue);
    REQUIRE(draft.propose(d,anchors,1,8)==cudaErrorInvalidValue);
    REQUIRE(draft.propose(d,anchors,65,7)==cudaErrorInvalidValue);
    REQUIRE(draft.propose(d,anchors,1,7,temperatures,nullptr)==cudaErrorInvalidValue);
    auto run=[&] {
        check(draft.ingest(d,rows,taps,2));
        check(draft.propose(d,anchors,2,7,temperatures,uniforms));
    };
    run();
    check(cudaStreamSynchronize(d.stream));
    auto eager=readback(draft.tokens,14);
    auto ids=readback(draft.ids,14*16);
    auto probs=readback(draft.probs,14*16);
    for(int s=0;s<2;++s) {
        for(int layer=0;layer<5;++layer) {
            const BF *k=draft.ring+((s*5+layer)*2)*2048*256;
            REQUIRE(float(readback(k,1)[0])==(s?1.f:-1.f)*float(BF(std::sqrt(128.f))));
            REQUIRE(float(readback(k+2048*256,1)[0])==(s?1.f:-1.f)*float(BF(std::sqrt(2048.f))));
        }
        for(int b=0;b<7;++b) {
            int row=s*7+b;
            float sum=0;
            for (int j=0;j<16;++j) {
                REQUIRE(ids[row*16+j]==j);
                float p=probs[row*16+j];
                float ref=s ? std::exp(-j*float(BF(std::sqrt(2048.f)))/128.f) : float(j==0);
                REQUIRE(std::abs(p/probs[row*16]-ref)<.00002f);
                sum+=p;
            }
            REQUIRE(std::abs(sum-1.f)<.00001f);
            REQUIRE(eager[row]==(s?5:0));
        }
    }
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(d.stream,cudaStreamCaptureModeGlobal));
    run();
    check(cudaStreamEndCapture(d.stream,&graph));
    check(cudaGraphInstantiate(&exec,graph,0));
    check(cudaMemsetAsync(draft.tokens,0xff,14*sizeof(int),d.stream));
    check(cudaGraphLaunch(exec,d.stream));
    check(cudaStreamSynchronize(d.stream));
    REQUIRE(eager==readback(draft.tokens,14));
    put(uniforms,std::vector<float>(14,0.f));
    check(cudaGraphLaunch(exec,d.stream));
    check(cudaStreamSynchronize(d.stream));
    REQUIRE(readback(draft.tokens,14)==std::vector<int>(14,0));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    A100Draft wide=draft;
    std::vector<int> subset(2049,1);
    REQUIRE(draft.propose(d,anchors,1,1,nullptr,nullptr,true)==cudaErrorInvalidValue);
    REQUIRE(draft.set_shortlist(d,subset.data(),int(subset.size()))==cudaErrorInvalidValue);
    for(int i=0;i<2049;++i) subset[i]=2049-i;
    subset[0]=248320;
    REQUIRE(draft.set_shortlist(d,subset.data(),int(subset.size()))==cudaErrorInvalidValue);
    subset[0]=2049;
    check(draft.set_shortlist(d,subset.data(),int(subset.size())));
    check(cudaStreamBeginCapture(d.stream,cudaStreamCaptureModeGlobal));
    check(draft.propose(d,anchors,2,7,nullptr,nullptr,true));
    check(cudaStreamEndCapture(d.stream,&graph));
    size_t nodes=0;
    check(cudaGraphGetNodes(graph,nullptr,&nodes));
    REQUIRE(nodes>0 && nodes<=62);
    check(cudaGraphInstantiate(&exec,graph,0));
    check(cudaGraphLaunch(exec,d.stream));
    check(cudaStreamSynchronize(d.stream));
    REQUIRE(readback(draft.tokens,14)==std::vector<int>(14,1));
    ids=readback(draft.ids,14*16);
    for(int i=0;i<14*16;++i) REQUIRE(ids[i]==1+i%16);
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    std::vector<Row> group(64);
    std::vector<float> temperatures_host(64);
    for(int i=0;i<64;i++) {
        group[i]={63-i,1,1,42,0,0,-1,0};
        temperatures_host[i]=i%2?.875f:0.f;
    }
    put(anchors,group);
    put(temperatures,temperatures_host);
    put(uniforms,std::vector<float>(64*7,.875f));
    proposal_prefix(d,draft,anchors,temperatures,uniforms);
    put(uniforms,std::vector<float>(64*7,0.f));
    for(int batch:{1,2,9,10,32,64}) for(int steps=1;steps<=7;++steps) {
        d.largest=0;
        int n=batch*steps;
        check(draft.propose(d,anchors,batch,steps,temperatures,uniforms));
        check(cudaStreamSynchronize(d.stream));
        REQUIRE(d.largest==(batch*8>32 ? batch*8 : n));
        REQUIRE(readback(draft.tokens,n)==std::vector<int>(n,0));
        auto order=readback(draft.ids,n*16);
        for(int i=0;i<n*16;i++) REQUIRE(order[i]==i%16);
        check(draft.propose(d,anchors,batch,steps,nullptr,nullptr,true));
        check(cudaStreamSynchronize(d.stream));
        REQUIRE(readback(draft.tokens,n)==std::vector<int>(n,1));
    }
    mapped_head(d,wide,anchors,head);
    REQUIRE(draft80::attention_space(1)==32*128*130);
    d.slots=2;
    d.chunk=8;
    A100Draft small{};
    small.init(d,embed,head,scales,ring);
    REQUIRE(small.max_batch==1 && small.max_ingest==8 && small.work==small.logits);
    put(anchors,std::vector<Row>{{0,1000021,1000021,42,0,0,-1,0}});
    check(small.propose(d,anchors,1,7));
    check(cudaStreamSynchronize(d.stream));
    REQUIRE(readback(small.tokens,7)==std::vector<int>(7,0));
    auto angles=readback(small.phase,8*64);
    for(int i=0;i<8;i++) for(int j=0;j<64;j++) {
        double a=(1000021+i)*std::pow(1.e7,-double(j)/64);
        REQUIRE(std::abs(angles[i*64+j].x-std::cos(a))<1.e-5);
        REQUIRE(std::abs(angles[i*64+j].y-std::sin(a))<1.e-5);
    }
    std::printf("{\"draft_graph\":true,\"slots\":64,\"steps\":7,\"pair_graph_nodes\":%zu}\n",nodes);
}

static void kernels(TestDevice &d) {
    constexpr int prefix=1000021;
    auto *anchors=d.alloc<Row>(2);
    auto *ring=d.alloc<BF>(2*A100Draft::slot_values);
    auto *qkv=d.alloc<BF>(16*2560);
    auto *out=d.alloc<BF>(16*2048);
    auto *scratch=d.alloc<float>(draft80::attention_space(2));
    auto *logits=d.alloc<float>(248320);
    auto *partial=d.alloc<unsigned long long>(122*32);
    auto *ids=d.alloc<int>(16);
    auto *probs=d.alloc<float>(16);
    auto *selected=d.alloc<int>(1);
    auto *codes=d.alloc<BF>(16*256);
    auto *projection=d.alloc<float>(256);
    auto *candidate=d.alloc<float>(16);
    auto *current=d.alloc<BF>(16*2048);
    auto *coeff=d.alloc<float>(16*512);
    auto *base=d.alloc<BF>(4*2048);
    auto *angles=d.alloc<float2>(16*64);
    auto *positions=d.alloc<Row>(16);
    check(cudaStreamSynchronize(d.stream));
    put(anchors,std::vector<Row>{{1,prefix,prefix,2,0,0,-1,0},{0,0,0,1,0,0,-1,0}});
    std::vector<BF> data(2*2048*256);
    for(int p=prefix-2048;p<prefix;++p) {
        int at=(p&2047)*256;
        data[at]=float(p%11)*.25f;
        data[at+2048*256]=float(p%17-8);
        data[at+2048*256+128]=float((p+1)%19);
    }
    put(ring+A100Draft::slot_values+4*2048*256,data);
    std::vector<BF> block(16*2560);
    for(int i=0;i<16;++i) {
        block[i*2560]=2.f;
        block[i*2560+2048]=float(i)*.5f;
        block[i*2560+2304]=float(i*4);
        block[i*2560+2432]=float(1+i);
    }
    std::vector<Row> meta(16);
    for(int i=0;i<16;i++) meta[i].pos=(i<8?prefix:0)+i%8;
    put(positions,meta);
    put(qkv,block);
    draft80::attention(d.stream,anchors,qkv,ring,2,out,scratch,2);
    draft80::entry<false><<<20,256,0,d.stream>>>(logits,base,current,nullptr,positions,nullptr,angles,16);
    check(cudaStreamSynchronize(d.stream));
    auto values=readback(out,16*2048);
    auto phases=readback(angles,16*64);
    for(int i=0;i<16;++i) {
        int p0=i<8?prefix:0, end=p0+(i%8)+1;
        double sum=0, val=0, other=0;
        for(int p=std::max(0,end-2048);p<end;++p) {
            int j=p-p0+(i/8)*8;
            double k=p<p0?double(p%11)*.25:j*.5;
            double v=p<p0?double(p%17-8):double(j*4);
            double w=std::exp(2*k/std::sqrt(128.));
            val+=w*v;
            sum+=w;
            other+=p<p0?double((p+1)%19):1+j;
        }
        REQUIRE(std::abs(float(values[i*2048])-float(BF(float(val/sum))))<.0005);
        REQUIRE(float(values[i*2048+1024])==float(BF(float(other/std::min(2048,end)))));
        for(int j=0;j<64;++j) {
            double phase=(end-1)*std::pow(1.e7,-double(j)/64);
            REQUIRE(std::abs(phases[i*64+j].x-std::cos(phase))<1.e-5);
            REQUIRE(std::abs(phases[i*64+j].y-std::sin(phase))<1.e-5);
        }
    }
    auto fill_data=[](std::vector<BF> &x,unsigned seed) {
        for(auto &v:x) {
            seed=seed*1664525u+1013904223u;
            v=(int(seed>>24)-128)/128.f;
        }
    };
    fill_data(data,19);
    fill_data(block,37);
    put(ring+A100Draft::slot_values+4*2048*256,data);
    put(qkv,block);
    for(int n:{0,1,15,16,33,127,2041,2048,prefix}) {
        put(anchors,std::vector<Row>{{1,n,n,2,0,0,-1,0}});
        draft80::attention(d.stream,anchors,qkv,ring,2,out,scratch,1);
        check(cudaStreamSynchronize(d.stream));
        values=readback(out,8*2048);
        double residual=0, reference=0;
        for(int r=0;r<8;++r) for(int h=0;h<16;++h) {
            int base=r*2048+h*128;
            std::array<double,128> sum{};
            double z=0;
            for(int p=std::max(0,n+r-2047);p<=n+r;++p) {
                const BF *key=(p<n ? data.data()+(p&2047)*256 : block.data()+(p-n)*2560+2048)+(h/8)*128;
                const BF *value=key+(p<n?2048*256:256);
                double dot=0;
                for(int j=0;j<128;++j) dot+=double(float(block[r*2560+h*128+j]))*float(key[j]);
                double w=std::exp(dot/std::sqrt(128.));
                z+=w;
                for(int j=0;j<128;++j) sum[j]+=w*float(value[j]);
            }
            for(int j=0;j<128;++j) {
                double expected=sum[j]/z, error=float(values[base+j])-expected;
                REQUIRE(std::abs(error)<.005);
                residual+=error*error;
                reference+=expected*expected;
            }
        }
        REQUIRE(std::sqrt(residual/reference)<.003);
    }
    std::vector<float> scores(248320,-500.f);
    for(int i=0;i<18;++i) scores[i]=3.f;
    scores[248319]=10;
    scores[3641]=9;
    put(logits,scores);
    draft80::select(d.stream,logits,nullptr,partial,candidate,ids,1,248320,248320);
    check(cudaStreamSynchronize(d.stream));
    auto ranked=readback(ids,16);
    REQUIRE(ranked[0]==248319 && ranked[1]==3641);
    for(int i=2;i<16;++i) REQUIRE(ranked[i]==i-2);
    auto *map=d.alloc<int>(248320);
    check(cudaStreamSynchronize(d.stream));
    for(int count:{32,33,255,256,257,2047,2048,2049,32768,65812,248320}) {
        int stride=(count+7)&~7;
        std::vector<int> mapped(count),sorted(count);
        std::vector<float> raw(stride,1000.f);
        for(int j=0;j<count;++j) {
            mapped[j]=248319-j;
            sorted[j]=j;
            unsigned a=j*0x9e3779b9u;
            raw[j]=(int((a^(a>>16))&4095)-2048)*(1.f/256.f);
        }
        if (count==33) for (int j=0;j<count;++j) raw[j]=j%2 ? 0.f : -0.f;
        if (count==248320) for (int j=0;j<32;++j) raw[j*32]=10.f+j*.125f;
        std::partial_sort(sorted.begin(),sorted.begin()+32,sorted.end(),[&](int a,int b) {
            return raw[a]==raw[b] ? mapped[a]<mapped[b] : raw[a]>raw[b];
        });
        put(logits,raw);
        put(map,mapped);
        draft80::select(d.stream,logits,map,partial,candidate,ids,1,stride,count);
        check(cudaStreamSynchronize(d.stream));
        auto top=readback(ids,16);
        auto unary=readback(candidate,16);
        double z=0;
        for(int i=0;i<32;++i) z+=std::exp(double(raw[sorted[i]]));
        for(int i=0;i<16;++i) {
            if(top[i]!=mapped[sorted[i]])
                std::fprintf(stderr,"selector count=%d index=%d actual=%d expected=%d score=%.9g expected_score=%.9g\n",
                             count,i,top[i],mapped[sorted[i]],unary[i],raw[sorted[i]]-std::log(z));
            REQUIRE(top[i]==mapped[sorted[i]]);
            REQUIRE(std::abs(unary[i]-(raw[sorted[i]]-std::log(z)))<.00001);
        }
    }
    std::vector<int> order(16);
    for(int i=0;i<16;++i) order[i]=i;
    put(ids,order);
    put(candidate,std::vector<float>(16,-1.f));
    put(codes+2*256,std::vector<BF>{BF(1.f)});
    put(codes+7*256,std::vector<BF>{BF(2.f)});
    put(projection,std::vector<float>{1.f});
    draft80::choose<<<1,256,0,d.stream>>>(anchors,projection,codes,codes,candidate,ids,nullptr,nullptr,
                                          selected,probs,1);
    check(cudaStreamSynchronize(d.stream));
    REQUIRE(readback(selected,1)[0]==7 && readback(probs,16)[7]==1.f);
    std::fill(scores.begin(),scores.end(),-500.f);
    scores[0]=0.f;
    for(int j=1;j<32;++j) scores[j]=-75.f;
    put(logits,scores);
    put(codes+7*256,std::vector<BF>{BF(70.f)});
    draft80::select(d.stream,logits,nullptr,partial,candidate,ids,1,248320,248320);
    draft80::choose<<<1,256,0,d.stream>>>(anchors,projection,codes,codes,candidate,ids,nullptr,nullptr,
                                          selected,probs,1);
    check(cudaStreamSynchronize(d.stream));
    REQUIRE(readback(selected,1)[0]==7);
    put(current,std::vector<BF>(16*2048,BF(2.f)));
    put(coeff,std::vector<float>(16*512,.25f));
    put(base,std::vector<BF>(4*2048,BF(1.f)));
    draft80::convolve<<<dim3(4,8,2),128,0,d.stream>>>(current,coeff,base,out);
    check(cudaStreamSynchronize(d.stream));
    values=readback(out,16*2048);
    for(int i=0;i<16*2048;++i) REQUIRE(float(values[i])==(i/2048%8?5.f:2.5f));
}

template<class F>
static void measure(cudaStream_t stream,const char *name,int n,int batch,F f) {
    f();
    check(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t replay;
    cudaEvent_t begin,end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    for (int i=0;i<12;++i) f();
    check(cudaStreamEndCapture(stream,&graph));
    check(cudaGraphInstantiate(&replay,graph,0));
    for (int i=0;i<3;++i) check(cudaGraphLaunch(replay,stream));
    std::array<float,31> samples;
    for(auto &us:samples) {
        check(cudaEventRecord(begin,stream));
        check(cudaGraphLaunch(replay,stream));
        check(cudaEventRecord(end,stream));
        check(cudaEventSynchronize(end));
        check(cudaEventElapsedTime(&us,begin,end));
        us*=1000.f/12.f;
    }
    std::sort(samples.begin(),samples.end());
    std::printf("{\"kernel\":\"%s\",\"n\":%d,\"batch\":%d,\"p50_us\":%.3f,\"p95_us\":%.3f}\n",
                name,n,batch,samples[15],samples[29]);
    check(cudaGraphExecDestroy(replay));
    check(cudaGraphDestroy(graph));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
}

static __global__ void fill(BF *x,int n,unsigned seed=0) {
    for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256) {
        unsigned a=i*0x9e3779b9u+seed;
        x[i]=BF((int((a^(a>>16))&1023)-512)/256.f);
    }
}

static __global__ void widen(const BF *input,float *out) {
    int i=blockIdx.x*256+threadIdx.x;
    out[i]=float(input[i]);
}

static void tap_projection(TestDevice &d) {
    constexpr int n=2048*10240;
    BF *weights=d.alloc<BF>(n),*packed=d.alloc<BF>(n);
    float *original=d.alloc<float>(n),*ref=d.alloc<float>(2048*2048),*actual=d.alloc<float>(2048*2048);
    fill<<<4096,256,0,d.stream>>>(weights,n);
    fill<<<4096,256,0,d.stream>>>(packed,n,12347);
    widen<<<n/256,256,0,d.stream>>>(packed,original);
    for(int m:{1,2,7,8,31,32,33,127,511,512,2047,2048}) {
        d.gemm(original,weights,ref,m,2048,10240);
        draft80::project(d,packed,weights,actual,m,2048,10240);
        check(cudaStreamSynchronize(d.stream));
        auto a=readback(ref,m*2048),b=readback(actual,m*2048);
        REQUIRE(!std::memcmp(a.data(),b.data(),a.size()*sizeof(float)));
    }
}

static void dense(TestDevice &d) {
    auto s=d.stream;
    const int rows=32;
    auto *x=d.alloc<BF>(rows*6144),*weights=d.alloc<BF>(12288*2048);
    auto *work=d.alloc<float>(rows*12288),*out=d.alloc<float>(rows*5*512);
    auto *reference=d.alloc<BF>(rows*6144),*actual=d.alloc<BF>(rows*6144);
    auto *meta=d.alloc<Row>(rows);
    auto *angles=d.alloc<float2>(rows*64);
    auto *ring=d.alloc<BF>(A100Draft::slot_values),*single=d.alloc<BF>(A100Draft::slot_values);
    fill<<<256,256,0,s>>>(x,rows*6144);
    fill<<<4096,256,0,s>>>(weights,12288*2048);
    check(cudaStreamSynchronize(s));
    std::vector<Row> anchors;
    for(int i=0;i<rows;i++) anchors.push_back({0,2041+i,2041+i,0,0,0,-1,0});
    put(meta,anchors);
    draft80::entry<false><<<rows+(rows+3)/4,256,0,s>>>(work,weights,reference,nullptr,meta,nullptr,angles,rows);
    for(int m:{33,64,96}) {
        d.largest=0;
        draft80::project(d,x,weights,work,m,2048,2048);
        REQUIRE(d.largest==m);
        d.gemm_bf(x,weights,work+m*2048,m,2048,2048);
        check(cudaStreamSynchronize(s));
        REQUIRE(readback(work,m*2048)==readback(work+m*2048,m*2048));
    }
    draft80::Pointers projections{},norms{};
    for(int i=0;i<5;i++) {
        projections.p[i]=weights+((i*3)%5)*512*2048;
        norms.p[i]=weights+128*i;
    }
    for(int m=1;m<=rows;m++) {
        REQUIRE(a100_bf_packed(s,x,weights,work,m,12288,2048));
        draft80::activation<<<dim3(12,m),256,0,s>>>(work,reference);
        draft80::feed_gate(s,x,weights,actual,m);
        check(cudaStreamSynchronize(s));
        auto a=readback(reference,m*6144),b=readback(actual,m*6144);
        REQUIRE(!std::memcmp(a.data(),b.data(),a.size()*sizeof(BF)));
        REQUIRE(a100_bf_packed(s,x,weights,work,m,2048,6144));
        draft80::project(d,x,weights,out,m,2048,6144);
        check(cudaStreamSynchronize(s));
        auto y=readback(work,m*2048),z=readback(out,m*2048);
        REQUIRE(!std::memcmp(y.data(),z.data(),y.size()*sizeof(float)));
        for(int i=0;i<5;i++) {
            float *layer=work+i*m*512;
            REQUIRE(a100_bf_packed(s,x,projections.p[i],layer,m,512,2048));
            draft80::rotate<true><<<(m+1)/2,128,0,s>>>(meta,angles,layer,nullptr,norms,single,m,i);
        }
        draft80::history(s,x,projections,out,m);
        draft80::rotate<true><<<dim3((m+1)/2,5),128,0,s>>>(meta,angles,out,nullptr,norms,ring,m,0);
        check(cudaStreamSynchronize(s));
        REQUIRE(readback(work,m*5*512)==readback(out,m*5*512));
        if(m==1 || m==17 || m==32) {
            auto a=readback(single,A100Draft::slot_values),b=readback(ring,A100Draft::slot_values);
            REQUIRE(!std::memcmp(a.data(),b.data(),a.size()*sizeof(BF)));
        }
    }
}

static void walk(TestDevice &d) {
    constexpr int steps=7,rows=2*steps;
    auto *anchors=d.alloc<Row>(2);
    auto *codes=d.alloc<BF>(16*256);
    auto *projected=d.alloc<float>(rows*256),*scores=d.alloc<float>(rows*16);
    auto *ids=d.alloc<int>(rows*16),*tokens=d.alloc<int>(rows);
    auto *temperatures=d.alloc<float>(2),*samples=d.alloc<float>(rows),*probs=d.alloc<float>(rows*16);
    check(cudaStreamSynchronize(d.stream));
    std::vector<BF> w(16*256);
    std::vector<float> h(rows*256),u(rows*16),draw(rows);
    std::vector<int> candidates(rows*16);
    std::mt19937 rng(849);
    for(auto &v:w) v=(int(rng()%9)-4)/16.f;
    for(auto &v:h) v=(int(rng()%17)-8)/8.f;
    for(auto &v:u) v=(int(rng()%17)-8)/16.f;
    for(auto &v:draw) v=(rng()%8192)/8192.f;
    for(int i=0;i<rows*16;i++) candidates[i]=(i*7+i/16)%16;
    put(anchors,std::vector<Row>{{1,0,0,3,0,0,-1,0},{0,0,0,5,0,0,-1,0}});
    put(codes,w);
    put(projected,h);
    put(scores,u);
    put(ids,candidates);
    put(temperatures,std::vector<float>{0.f,.75f});
    put(samples,draw);
    draft80::choose<<<2,256,0,d.stream>>>(anchors,projected,codes,codes,scores,ids,temperatures,samples,tokens,probs,steps);
    check(cudaStreamSynchronize(d.stream));
    auto selected=readback(tokens,rows);
    auto p=readback(probs,rows*16);
    int previous=3;
    for(int r=0;r<rows;r++) {
        if(r==steps) previous=5;
        double z[16],total=0;
        for(int j=0;j<16;j++) {
            int id=candidates[r*16+j];
            z[j]=u[r*16+j];
            for(int k=0;k<256;k++) z[j]+=float(w[previous*256+k])*h[r*256+k]*float(w[id*256+k]);
            total+=std::exp(z[j]/.75);
        }
        int best=int(std::max_element(z,z+16)-z),pick=15;
        double cdf=0;
        for(int j=0;j<16;j++) {
            double want=r<steps?double(j==best):std::exp(z[j]/.75)/total;
            REQUIRE(std::abs(p[r*16+j]-want)<.000002);
            if(cdf<=draw[r] && draw[r]<cdf+want) pick=j;
            cdf+=want;
        }
        previous=candidates[r*16+pick];
        REQUIRE(selected[r]==previous);
    }
}

__global__ void scalar_convolution(const BF *__restrict__ x,const float *__restrict__ coeff,
                                   const BF *__restrict__ kernel,BF *__restrict__ out) {
    const int j=blockIdx.x*256+threadIdx.x,r=blockIdx.y+blockIdx.z*gridDim.y;
    const int offset=r*512+j/16,at=r*2048+j;
    float a=(float(kernel[j])+float(BF(coeff[offset])))*float(x[at]);
    if(blockIdx.y) a=fmaf(float(kernel[j+2048])+float(BF(coeff[offset+128])),float(x[at-2048]),a);
    out[at]=a;
}

static void projected_convolution(TestDevice &d) {
    auto s=d.stream;
    auto *weight=d.alloc<BF>(512*2048),*kernel=d.alloc<BF>(8192),*x=d.alloc<BF>(32*2048);
    auto *coeff=d.alloc<float>(32*512),*c=d.alloc<float>(32*512);
    auto *conv=d.alloc<BF>(32*2048),*y=d.alloc<BF>(32*2048);
    fill<<<2048,256,0,s>>>(weight,512*2048,103311);
    fill<<<32,256,0,s>>>(kernel,8192,77317);
    fill<<<256,256,0,s>>>(x,32*2048,89828);
    cudaFuncAttributes attr;
    check(cudaFuncGetAttributes(&attr,draft80::project_conv));
    REQUIRE(!attr.localSizeBytes && attr.numRegs<=64);
    for(int n=2;n<=8;n++) for(int m=n;m<=32;m+=n) {
        draft80::project(d,x,weight,coeff,m,512,2048);
        scalar_convolution<<<dim3(8,n,m/n),256,0,s>>>(x,coeff,kernel,conv);
        draft80::convolve<<<dim3(4,n,m/n),128,0,s>>>(x,coeff,kernel,y);
        check(cudaStreamSynchronize(s));
        auto a=readback(conv,m*2048),packed=readback(y,m*2048);
        REQUIRE(!std::memcmp(a.data(),packed.data(),a.size()*sizeof(BF)));
        check(cudaMemsetAsync(c,0xff,m*512*4,s));
        check(cudaMemsetAsync(y,0xff,m*2048*2,s));
        draft80::prepare(d,x,weight,kernel,c,y,m,n);
        check(cudaStreamSynchronize(s));
        auto b=readback(y,m*2048);
        REQUIRE(!std::memcmp(a.data(),b.data(),a.size()*sizeof(BF)));
        auto u=readback(coeff,m*512),v=readback(c,m*512);
        for(int j=0;j<m;j++) REQUIRE(!std::memcmp(&u[j*512+256],&v[j*512+256],256*sizeof(float)));
    }
}

__global__ void scalar_post(const float *x,const BF *weight,BF *out,BF *state,
                            const float *coeff,const BF *kernel) {
    __shared__ float temp[8];
    int row=blockIdx.y*gridDim.x+blockIdx.x;
    float a[8],sum=0;
    for(int i=0;i<8;i++) {
        int j=threadIdx.x+256*i,k=row*2048+j,c=row*512+256+j/16;
        float v=(float(kernel[4096+j])+float(BF(coeff[c])))*float(BF(x[k]));
        if(blockIdx.x) v=fmaf(float(kernel[6144+j])+float(BF(coeff[c+128])),float(BF(x[k-2048])),v);
        a[i]=float(BF(v))+float(state[k]);
        state[k]=a[i];
        sum=fmaf(a[i],a[i],sum);
    }
    float inv=rsqrtf(block_total(sum,temp)/2048.f+1.e-6f);
    for(int i=0;i<8;i++) {
        int j=threadIdx.x+256*i;
        out[row*2048+j]=a[i]*inv*float(weight[j]);
    }
}

static void compressed_norm(TestDevice &d) {
    constexpr int max_batch=64,n=max_batch*8*2048;
    auto *weight=d.alloc<BF>(2048),*kernel=d.alloc<BF>(4*2048);
    auto *state=d.alloc<BF>(n),*full=d.alloc<BF>(n),*ref=d.alloc<BF>(n),*prev=d.alloc<BF>(n);
    auto *x=d.alloc<float>(n),*coeff=d.alloc<float>(n/4),*tail=d.alloc<float>(n);
    std::mt19937 rng(501);
    std::vector<float> input(n);
    std::vector<BF> initial(n);
    for(int j=0;j<n;j++) {
        input[j]=(int(rng()%100000)-50000)*.00001341f;
        initial[j]=float(int(rng()%512)-256)/128.f;
    }
    fill<<<64,256,0,d.stream>>>(weight,2048);
    fill<<<64,256,0,d.stream>>>(kernel,4*2048);
    check(cudaStreamSynchronize(d.stream));
    put(x,input);
    put(coeff,std::vector<float>(input.begin(),input.begin()+n/4));
    for(int batch:{3,64}) for(int length=2;length<=8;length++) {
        put(state,initial);
        put(prev,initial);
        dim3 grid(length,batch);
        check(cudaMemsetAsync(tail,0xff,n*sizeof(float),d.stream));
        draft80::post_norm(d.stream,grid,x,weight,state,coeff,kernel,tail);
        check(cudaStreamSynchronize(d.stream));
        auto retained=readback(state,n);
        REQUIRE(!std::memcmp(initial.data(),retained.data(),n*sizeof(BF)));
        draft80::post_norm(d.stream,grid,x,weight,state,coeff,kernel,full);
        scalar_post<<<grid,256,0,d.stream>>>(x,weight,ref,prev,coeff,kernel);
        check(cudaStreamSynchronize(d.stream));
        auto compact=readback(tail,n);
        auto all=readback(full,n);
        auto reference=readback(ref,n),expected=readback(prev,n),after=readback(state,n);
        REQUIRE(!std::memcmp(expected.data(),after.data(),n*sizeof(BF)));
        REQUIRE(!std::memcmp(reference.data(),all.data(),batch*length*2048*sizeof(BF)));
        for(int i=0;i<n;i++) {
            int slot=i/((length-1)*2048);
            if(slot<batch) REQUIRE(compact[i]==float(all[i+(slot+1)*2048]));
            else REQUIRE(std::isnan(compact[i]));
        }
    }
}

static void causal_blocks(TestDevice &d) {
    constexpr int batch=64;
    auto *anchors=d.alloc<Row>(batch);
    auto *qkv=d.alloc<BF>(batch*8*2560);
    auto *ring=d.alloc<BF>(batch*A100Draft::slot_values);
    auto *out=d.alloc<BF>(batch*8*2048);
    auto *scratch=d.alloc<float>(draft80::attention_space(batch));
    check(cudaStreamSynchronize(d.stream));
    std::vector<Row> rows(batch);
    std::vector<BF> history(2*2048*256);
    constexpr int contexts[]={0,1,15,16,31,32,63,64,65,128,255,512,2040,2047,2048,1000021};
    for(int b=0;b<batch;b++) {
        int p=contexts[b%16];
        rows[b]={batch-1-b,p,p,7,0,0,-1,0};
        for(int i=0;i<2048;i++)
            for(int h=0;h<2;h++)
                history[2048*256+i*256+h*128]=float((i%23)-11+h+b);
        put(ring+(batch-1-b)*A100Draft::slot_values+8*2048*256,history);
    }
    put(anchors,rows);
    for(int count:{1,2,3,8,17,64}) for(int block=2;block<=8;block++) {
        std::vector<BF> fresh(count*block*2560);
        for(int b=0;b<count;b++) for(int j=0;j<block;j++) for(int h=0;h<2;h++)
            fresh[(b*block+j)*2560+2304+h*128]=float(128+j*5+h-b);
        put(qkv,fresh);
        check(cudaMemsetAsync(out,0xff,batch*8*2048*sizeof(BF),d.stream));
        draft80::attention(d.stream,anchors,qkv,ring,4,out,scratch,count,block);
        check(cudaStreamSynchronize(d.stream));
        auto results=readback(out,batch*8*2048);
        for(int b=0;b<count;b++) for(int j=0;j<block;j++) for(int h=0;h<2;h++){
            int end=rows[b].pos+j+1;
            float sum=0.f;
            for(int i=std::max(0,end-2048);i<rows[b].pos;i++) sum+=(i&2047)%23-11+h+b;
            for(int i=0;i<=j;i++) sum+=128+i*5+h-b;
            float want=float(BF(sum/std::min(end,2048)));
            for(int head=h*8;head<h*8+8;head++) {
                int start=(b*block+j)*2048+head*128;
                REQUIRE(float(results[start])==want);
                for(int k=1;k<128;k++) REQUIRE(float(results[start+k])==0.f);
            }
        }
        for(size_t i=count*block*2048;i<results.size();i++) REQUIRE(std::isnan(float(results[i])));
    }
}

static void ranking(TestDevice &d) {
    using draft80::Key;
    constexpr int n=512;
    auto *scores=d.alloc<float>(n*2048);
    auto *best=d.alloc<Key>(n*32);
    auto *map=d.alloc<int>(2048);
    check(cudaStreamSynchronize(d.stream));
    std::vector<int> ids(2048);
    std::iota(ids.rbegin(),ids.rend(),0);
    put(map,ids);
    std::vector<float> input(n*2048);
    std::vector<Key> expected(n*32);
    std::mt19937 rng(137);
    for(int i=0;i<n;i++) for(int j=0;j<2048;j++) {
        float x=float(int(rng()%4096)-2048);
        if(i%9==0) x=(j%256)<31?x:0;
        if(i%9==1) x=j%2?0.f:-0.f;
        if(i%9==2) x=j%32?1.f:10.f;
        if(i%9==3) x=j>300?-INFINITY:x;
        if(i%9==4) x=float(j);
        if(i%9==5) x=j%32?1.f:float(2048-j);
        if(i%9==6) x=j%4?x:-INFINITY;
        if(i%9==7) x=j%5?NAN:x;
        input[i*2048+j]=x;
    }
    put(scores,input);
    for(int count:{0,1,3,31,32,33,255,256,257,511,521,1023,2047,2048}) {
        for(int i=0;i<n;i++) {
            std::array<Key,2048> a{};
            for(int j=0;j<count;j++) {
                float x=input[i*2048+j];
                if(std::isnan(x)) continue;
                if(x==0.f) x=0.f;
                unsigned bits;
                std::memcpy(&bits,&x,sizeof(bits));
                unsigned score=bits^((bits>>31)?0xffffffffu:0x80000000u);
                a[j]=(Key(score)<<32)|~unsigned(ids[j]);
            }
            std::partial_sort(a.begin(),a.begin()+32,a.end(),std::greater<Key>());
            std::copy_n(a.begin(),32,expected.begin()+i*32);
        }
        draft80::rank<<<dim3(1,n),256,0,d.stream>>>(scores,map,best,2048,count);
        check(cudaStreamSynchronize(d.stream));
        REQUIRE(readback(best,n*32)==expected);
    }
}

static void full_ranking(TestDevice &d) {
    constexpr int width=draft80::vocabulary,rows=11;
    auto *x=d.alloc<float>(width*rows),*values=d.alloc<float>(16*rows);
    auto *parts=d.alloc<draft80::Key>(draft80::partitions*rows*32);
    auto *ids=d.alloc<int>(16*rows);
    std::vector<float> data(width*rows);
    std::mt19937 rng(897);
    for(int i=0;i<rows;++i) for(int j=0;j<width;++j) {
        float score=float(int(rng()%8192)-4096)/1024.f;
        if(i==1) score=0.f;
        if(i==2) score=float(j);
        if(i==3) score=-float(j);
        if(i==4) score=j%2048<1024?-INFINITY:score;
        if(i==5) score=j%4096<2048?-1.f:1.f;
        if(i==6) score=1.f+float(rng()%32)*0x1p-23f;
        if(i==7) score=j%5?NAN:score;
        if(i==8) score=j>width-512?score:-INFINITY;
        if(i==9) score=j<1024 && j%4==0 && j%128<16?float(1+j/128*4+j%128/4):0.f;
        if(i==10) score=j?0.f:200.f;
        data[i*width+j]=score;
    }
    check(cudaStreamSynchronize(d.stream));
    put(x,data);
    draft80::bounds<false><<<1,256,0,d.stream>>>(x+9*width,nullptr,parts,width,width);
    check(cudaStreamSynchronize(d.stream));
    REQUIRE(readback(parts,1)[0]==0xbf800000ffffffffULL);
    draft80::select(d.stream,x,nullptr,parts,values,ids,rows,width,width);
    check(cudaStreamSynchronize(d.stream));
    auto actual=readback(ids,rows*16);
    auto scores=readback(values,rows*16);
    std::vector<int> order(width);
    for(int i=0;i<rows;i++) {
        const float *p=data.data()+i*width;
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+32,order.end(),[&](int a,int b) {
            if(std::isnan(p[a])) return false;
            if(std::isnan(p[b])) return true;
            return p[a]==p[b]?a<b:p[a]>p[b];
        });
        double z=0;
        for(int j=0;j<32;j++) z+=std::exp(double(p[order[j]])-p[order[0]]);
        for(int j=0;j<16;j++) {
            REQUIRE(actual[i*16+j]==order[j]);
            double unary=std::exp(double(p[order[j]])-p[order[0]])/z;
            REQUIRE(std::abs(scores[i*16+j]-std::log(std::max(1.e-30,unary)))<.00001);
        }
    }
}

static void benchmark(TestDevice &d) {
    constexpr int max_batch=64;
    auto s=d.stream;
    auto *anchors=d.alloc<Row>(max_batch);
    auto *qkv=d.alloc<BF>(max_batch*8*2560);
    auto *ring=d.alloc<BF>(max_batch*A100Draft::slot_values);
    auto *out=d.alloc<BF>(max_batch*8*2048);
    auto *scratch=d.alloc<float>(draft80::attention_space(max_batch));
    auto *logits=d.alloc<float>(max_batch*7*draft80::vocabulary);
    auto *tmp=d.alloc<unsigned long long>(max_batch*7*122*32);
    auto *ids=d.alloc<int>(max_batch*7*16);
    auto *unary=d.alloc<float>(max_batch*7*16);
    fill<<<256,256,0,s>>>(qkv,max_batch*8*2560);
    fill<<<2048,256,0,s>>>(ring,max_batch*A100Draft::slot_values);
    check(cudaStreamSynchronize(s));
    std::vector<float> scores(max_batch*7*draft80::vocabulary);
    for(size_t i=0;i<scores.size();++i) scores[i]=std::sin(float(i)*.042f);
    put(logits,scores);
    for(int batch:{1,2,4,8,16,32,64}) {
        for(int n:{0,64,512,2048,1000021}) {
            std::vector<Row> data;
            for(int b=0;b<batch;++b) data.push_back({b,n,n,42,0,0,-1,0});
            put(anchors,data);
            measure(s,"attention",n,batch,[&]{
                draft80::attention(s,anchors,qkv,ring,0,out,scratch,batch);
            });
        }
        for(int n:{32768,65812,248320}) {
            measure(s,"selector",n,batch,[&]{
                draft80::select(s,logits,nullptr,tmp,unary,ids,batch*7,n,n);
            });
        }
    }
}

int main(int argc,char **argv) {
    TestDevice d;
    if (argc>1 && std::strcmp(argv[1],"--bench")==0) benchmark(d);
    else {
        kernels(d);
        dense(d);
        tap_projection(d);
        walk(d);
        projected_convolution(d);
        compressed_norm(d);
        causal_blocks(d);
        ranking(d);
        full_ranking(d);
        full(d);
#ifdef PERENCE_HOPPER
        int blocks=0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,draft80::gate,256,0));
        REQUIRE(blocks>=6);
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,draft80::wide_gate<2>,256,0));
        REQUIRE(blocks>=6);
#endif
    }
    return 0;
}
