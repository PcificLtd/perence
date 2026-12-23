#include "../kernels/verify.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t code) {
    if(code==cudaSuccess) return;
    std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(code));
    std::exit(1);
}

template<class T>
__global__ void fill(T *data,int words,unsigned seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=words) return;
    unsigned u=i+seed;
    u^=u>>16;
    u*=0x7feb352d;
    u^=u>>15;
    u*=0x846ca68b;
    u^=u>>16;
    data[i]=T(float(int(u>>8)-8388608)*0x1.3p-23f);
}

template<class T=float>
T *make(int n,unsigned seed) {
    T *d=nullptr;
    check(cudaMalloc(&d,size_t(n)*sizeof(T)));
    fill<<<(n+255)/256,256>>>(d,n,seed*0xfde4a039);
    check(cudaGetLastError());
    return d;
}

__global__ void match(const float *a,const float *b,int n,int stride,int valid,int *first) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n && i%stride<valid && __float_as_int(a[i])!=__float_as_int(b[i])) atomicMin(first,i);
}

static void compare(const char *label,const float *ref,const float *alt,int n,int stride=1,int valid=1) {
    int d=n,*p=nullptr;
    check(cudaMalloc(&p,4));
    check(cudaMemcpy(p,&d,4,cudaMemcpyHostToDevice));
    match<<<(n+255)/256,256>>>(ref,alt,n,stride,valid,p);
    check(cudaMemcpy(&d,p,4,cudaMemcpyDeviceToHost));
    check(cudaFree(p));
    if(d==n) return;
    float a,b;
    check(cudaMemcpy(&a,ref+d,4,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(&b,alt+d,4,cudaMemcpyDeviceToHost));
    std::fprintf(stderr,"Mismatch %s at %d (stride %d offset %d): %.10g vs %.10g\n",label,d,stride,d%stride,a,b);
    std::exit(3);
}

static_assert(sizeof(verification::Transition)==6208*sizeof(float));

__global__ void expand_trace(const verification::Transition *trace,float *legacy) {
    int h=blockIdx.x,i=blockIdx.y,j=threadIdx.x;
    float *r=legacy+i*transition_words+h*260;
    r[j]=trace[i].keys[h/2][j];
    r[j+128]=trace[i].errors[h][j];
    if(!j) r[256]=trace[i].gates[h].x;
}

constexpr int capacity=64,width=capacity*8;

template<int Layers>
inline void trace_block(cudaStream_t s,const Row *rows,int batch,int len,const float *x,const BF *filter,
                        const float *history,float *qv,float *saved,const float *ab,
                        const BF *decay,const BF *bias,float *state,float *out,verification::Transition *trace) {
    verification::prepare<<<dim3(33,len,batch),64,0,s>>>(rows,len,x,filter,history,qv,saved,ab,decay,bias,trace);
    if(batch==1)
        verification::predict<Layers,2,4><<<dim3(16,32),128,0,s>>>(rows,len,qv,state,out,trace);
    else if(batch>=32 || (batch>=12 && len>=5))
        verification::predict<Layers,8,1><<<dim3(4,32,batch),128,0,s>>>(rows,len,qv,state,out,trace);
    else
        verification::predict<Layers,4,4,2><<<dim3(16,32,batch),64,0,s>>>(rows,len,qv,state,out,trace);
}

template<int Layers>
__global__ void apply_now(const Row *rows,const int *take,int len,int batch,float *state,
                          const verification::Transition *trace) {
    int b=blockIdx.z,layer=blockIdx.y/32;
    size_t offset=size_t(rows[b*len].slot*Layers+layer)*state_words;
    verification::apply_one(state+offset,trace+(layer*batch+b)*len,take[b]);
}

struct Verification {
    Row *rows;
    int *take;
    float *state=make(capacity*state_words,1),*direct=make(capacity*state_words,1);
    float *conv=make(capacity*conv_words,2),*conv_ref=make(capacity*conv_words,2);
    float *history=make(capacity*ple_words,3),*hist_ref=make(capacity*ple_words,3);
    float *x=make(width*12288,4),*ab=make(width*64,5),*lex=make(width*8192,6);
    verification::Transition *record=nullptr;
    float *expanded=make(width*transition_words,7),*tr=make(width*8192,8);
    float *lt=make(width*8192,9),*res=make(width*8192,10);
    float *aux=make(width*8192,11),*qkv=make(width*8192,12);
    float *out=make(width*4096,13),*ref=make(width*4096,14);
    float *trace_ref=make(width*transition_words,15),*saved=make(width*8192,16);
    BF *g=make<BF>(32,17),*d=make<BF>(32,18),*w=make<BF>(4*8192,19);

    Verification() {
        check(cudaMalloc(&rows,width*sizeof(Row)));
        check(cudaMalloc(&record,width*sizeof(verification::Transition)));
        check(cudaMalloc(&take,capacity*sizeof(int)));
    }

    template<int Layers=1>
    void verify(int batch,int len,int fixed=0) {
        int m=batch*len;
        std::vector<Row> input(m);
        std::vector<int> accepted(batch);
        for(int j=0;j<m;++j) input[j]={batch-1-j/len,255+j%len,0,0,0,0,-1,0};
        for(int i=0;i<batch;++i) accepted[i]=fixed?fixed:1+(3*i+len/2)%len;
        check(cudaMemcpy(rows,input.data(),m*sizeof(Row),cudaMemcpyHostToDevice));
        check(cudaMemcpy(take,accepted.data(),batch*sizeof(int),cudaMemcpyHostToDevice));
        for(int j=0;j<Layers;j++) {
            auto *cv=conv+j*batch*conv_words,*cv_ref=conv_ref+j*batch*conv_words;
            auto *raw=tr+j*m*8192;
            auto *changes=record+j*m;
            trace_block<Layers>(nullptr,rows,batch,len,x,w,cv,aux,raw,ab,g,d,state+j*state_words,out,changes);
            conv_gate<<<dim3(32,batch),256>>>(rows,len,x,w,cv_ref,qkv,saved);
            delta<4,true,Layers><<<dim3(8,32,batch),128>>>(rows,len,qkv,ab,g,d,direct+j*state_words,ref,trace_ref);
            compare("input history",saved,raw,m*8192);
            expand_trace<<<dim3(32,m),128>>>(changes,expanded);
            compare("transition",trace_ref,expanded,m*transition_words,260,257);
            compare("predictions",ref,out,m*4096);
        }
        ple_conv<<<dim3(32,batch),256>>>(rows,len,lex,qkv,w,history,res,lt);
        compare("speculative state",direct,state,capacity*state_words);
        compare("speculative convolution",conv_ref,conv,capacity*conv_words);
        compare("speculative lexical history",hist_ref,history,capacity*ple_words);
        for(int b=0;b<batch;b++) {
            int offset=b*len,n=accepted[b];
            for(int j=0;j<Layers;j++) {
                launch_conv(nullptr,rows+offset,1,n,x+offset*12288,w,conv_ref+j*batch*conv_words,qkv);
                launch_delta<Layers>(nullptr,rows+offset,1,n,qkv,ab+offset*64,g,d,direct+j*state_words,ref);
            }
            ple_conv<<<32,256>>>(rows+offset,n,lex+offset*8192,qkv,w,hist_ref,res);
        }
        apply_now<Layers><<<dim3(2,Layers*32,batch),256>>>(rows,take,len,batch,state,record);
        commit_history<<<dim3(32,Layers+1,batch),256>>>(rows,take,len,batch,m,conv,history,tr,lt);
        compare("accepted state",direct,state,capacity*state_words);
        compare("accepted convolution",conv_ref,conv,capacity*conv_words);
        compare("accepted lexical history",hist_ref,history,capacity*ple_words);
    }
};

static void tap_storage() {
    constexpr int n=512,kept=257;
    Row *rows=nullptr,*committed=nullptr;
    int *map=nullptr;
    check(cudaMalloc(&rows,n*sizeof(Row)));
    check(cudaMalloc(&committed,kept*sizeof(Row)));
    check(cudaMalloc(&map,kept*sizeof(int)));
    BF *taps=make<BF>(n*10240,91),*compact=make<BF>(kept*10240,92);
    float *input=make(n*2048,93);
    std::vector<int> order(kept);
    std::vector<Row> ids(n),saved(kept);
    std::vector<float> values(n*2048);
    std::vector<BF> expected(n*10240),all(n*10240),subset(kept*10240);
    for(int i=0;i<n;i++) ids[i]={63-i/8,999700+i,83+i,i%19,2*i,3*i,-1,0};
    for(int i=0;i<kept;i++) order[i]=(i*5+19)%n;
    check(cudaMemcpy(rows,ids.data(),n*sizeof(Row),cudaMemcpyHostToDevice));
    check(cudaMemcpy(map,order.data(),kept*sizeof(int),cudaMemcpyHostToDevice));
    for(int layer=0;layer<5;layer++) {
        fill<<<n*8,256>>>(input,n*2048,97*layer);
        check(cudaMemcpy(values.data(),input,values.size()*4,cudaMemcpyDeviceToHost));
        for(int i=0;i<n*2048;i++) expected[(i/2048*5+layer)*2048+i%2048]=BF(values[i]);
        save_tap<<<dim3(2,n),256>>>(input,taps,layer);
    }
    compact_taps<<<dim3(5,kept),256>>>(rows,map,taps,committed,compact);
    check(cudaMemcpy(all.data(),taps,all.size()*sizeof(BF),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(subset.data(),compact,subset.size()*sizeof(BF),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(saved.data(),committed,saved.size()*sizeof(Row),cudaMemcpyDeviceToHost));
    if(std::memcmp(all.data(),expected.data(),all.size()*sizeof(BF))) std::exit(4);
    for(int i=0;i<kept;i++) {
        if(std::memcmp(&saved[i],&ids[order[i]],sizeof(Row)) ||
           std::memcmp(subset.data()+i*10240,expected.data()+order[i]*10240,10240*sizeof(BF))) std::exit(5);
    }
}

struct TraceStorage {
    int slots;
    template<class T> T *alloc(size_t n) {
        T *d=nullptr;
        check(cudaMalloc(&d,n*sizeof(T)));
        return d;
    }
};

static void mapping() {
    TraceStorage pool{128};
    verification::History<30> history;
    history.init(pool,capacity);
    constexpr size_t MiB=1ull<<20,bytes=31*sizeof(verification::Transition);
    auto initial=history.mapped();
    if(initial>64*MiB || initial<64*bytes || history.reserved()<width*bytes || history.reserved()>376*MiB)
        std::exit(10);
    Row rows[width]{};
    for(int i=0;i<width;i++) rows[i].slot=i/8;
    size_t high=initial;
    for(int batch:{1,8,9,16,17,32,33,64,7,1}) {
        check(history.begin(nullptr,rows,batch,8,nullptr));
        auto mapped=history.mapped();
        if(mapped<high || mapped<batch*8*bytes || mapped>history.reserved() ||
           (batch<=8 && high==initial && mapped!=initial)) std::exit(11);
        high=mapped;
    }
    check(cudaDeviceSynchronize());
    std::printf("{\"history_start\":%zu,\"history_peak\":%zu,\"history_reserved\":%zu}\n",
                initial,history.mapped(),history.reserved());
}

static void check_history(Verification &v) {
    constexpr int n=3,slots=128,words=state_words*n;
    TraceStorage pool{slots};
    using Trace=verification::Transition;
    verification::History<n> history;
    history.init(pool,capacity);
    float *state=make(slots*words,81),*direct=make(slots*words,81),*conv=make(slots*conv_words,82);
    auto *changes=pool.alloc<Trace>(width*n);
    float *actual=make(width*4096*n,83),*target=make(width*4096*n,84);
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    check(cudaDeviceSynchronize());
    cudaGraphExec_t many=nullptr,single=nullptr;
    int turn=0;
    auto step=[&](int batch,int len,int first,bool captured=false) {
        int m=batch*len;
        std::vector<Row> rows(m);
        std::vector<int> accepted(batch);
        for(int b=0;b<batch;b++) {
            int index=(turn&1)?batch-b-1:b;
            int slot=(first+index)%slots;
            for(int i=0;i<len;i++) rows[b*len+i]={slot,13+turn*8+i,0,1,i,i,-1,0};
            accepted[b]=1+((turn*3+b*5)%len);
        }
        turn++;
        check(cudaMemcpyAsync(v.rows,rows.data(),m*sizeof(Row),cudaMemcpyHostToDevice,s));
        check(cudaMemcpyAsync(v.take,accepted.data(),batch*sizeof(int),cudaMemcpyHostToDevice,s));
        check(history.begin(s,rows.data(),batch,len,state));
        auto run=[&](){
            for(int j=0;j<n;j++) {
                history.trace(s,v.rows,batch,len,v.x,v.w,conv,v.aux,v.saved,v.ab,v.g,v.d,
                    state+j*state_words,actual+j*m*4096,j);
            }
        };
        if(captured) {
            auto &replay=batch==1?single:many;
            if(!replay) {
                cudaGraph_t graph;
                check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
                run();
                check(cudaStreamEndCapture(s,&graph));
                if(batch==1) {
                    size_t nodes=0;
                    check(cudaGraphGetNodes(graph,nullptr,&nodes));
                    if(nodes!=n) {
                        std::fprintf(stderr,"Expected one prediction per layer, got %zu nodes for %d layers\n",nodes,n);
                        std::exit(9);
                    }
                }
                check(cudaGraphInstantiate(&replay,graph,0));
                check(cudaGraphDestroy(graph));
            }
            check(cudaGraphLaunch(replay,s));
        } else run();
        for(int j=0;j<n;j++) {
            trace_block<n>(s,v.rows,batch,len,v.x,v.w,conv,v.aux,v.tr,v.ab,v.g,v.d,
                direct+j*state_words,target+j*m*4096,changes+j*m);
        }
        check(cudaStreamSynchronize(s));
        compare("saved convolution",v.tr,v.saved,m*8192);
        compare("next projection",target,actual,n*m*4096);
        compare("state before commit",direct,state,slots*words);
        history.commit(len,batch,accepted.data());
        check(cudaStreamSynchronize(s));
        compare("deferred state",direct,state,slots*words);
        apply_now<n><<<dim3(2,n*32,batch),256,0,s>>>(v.rows,v.take,len,batch,direct,changes);
        check(cudaStreamSynchronize(s));
    };
    auto fork=[&](int src,int dst){
        history.fork(s,state,src,dst);
        for(auto *p:{direct,state}){
            if(src<0) check(cudaMemsetAsync(p+dst*words,0,words*sizeof(float),s));
            else check(cudaMemcpyAsync(p+dst*words,p+src*words,words*sizeof(float),cudaMemcpyDeviceToDevice,s));
        }
        check(cudaStreamSynchronize(s));
        if(src>=0) compare("forked source",direct+src*words,state+src*words,words);
        compare("forked destination",direct+dst*words,state+dst*words,words);
    };
    step(1,3,127,true);
    step(8,8,124);
    step(17,4,119);
    step(1,3,127,true);
    for(int i=0;i<9;i++) step(32,4,117+i%3,true);
    fork(124,5);
    fork(-1,4);
    step(24,8,120);
    step(32,4,117,true);
    step(29,8,121);
    step(41,7,123);
    step(48,8,117);
    step(57,7,115);
    step(64,8,121);
    step(57,4,62);
    step(16,7,106);
    step(8,2,120);
    step(7,5,123);
    step(4,4,126);
    step(3,8,127);
    step(2,2,127);
    step(2,7,127);
    for(int len=2;len<=8;len++) step(1,len,127);
    step(1,3,126,true);
    step(1,3,127,true);
    step(32,4,117,true);
    fork(0,117);
    step(32,4,117,true);
    check(history.begin(s,nullptr,0,0,state));
    check(history.begin(s,nullptr,0,0,state));
    check(cudaStreamSynchronize(s));
    compare("final state",direct,state,slots*words);
    check(cudaGraphExecDestroy(single));
    check(cudaGraphExecDestroy(many));
    check(cudaStreamDestroy(s));
}

template<int Layers=1>
static void short_history(Verification &v,int slots,int chunk) {
    int batch=std::min({slots,chunk/8,64});
    TraceStorage pool{slots};
    verification::History<Layers> h;
    auto *buffer=h.init(pool,batch);
    int count=(Layers+1)*batch*8;
    if(!buffer || h.reserved()<(count+1)*sizeof(*buffer)) std::exit(6);
    std::vector<Row> input(batch*8);
    std::vector<int> lengths(batch,8);
    auto invalid=[&](int n,int len) {
        if(h.begin(nullptr,input.data(),n,len,v.state)!=cudaErrorInvalidValue) {
            std::fprintf(stderr,"Accepted invalid history shape %d by %d\n",n,len);
            std::exit(7);
        }
    };
    invalid(batch+1,8);
    invalid(batch,9);
    invalid(batch,0);
    invalid(batch,1);
    input.front().slot=slots;
    invalid(batch,8);
    for(int i=0;i<batch*8;i++) input[i]={slots-1-i/8,25+i%8,0,1,0,1,-1,0};
    check(cudaMemcpy(v.rows,input.data(),batch*8*sizeof(Row),cudaMemcpyHostToDevice));
    for(int i=0;i<4;i++) {
        check(h.begin(nullptr,input.data(),batch,8,v.state));
        if(!i) check(cudaMemset(buffer+count,0x57,sizeof(*buffer)));
        for(int j=0;j<Layers;j++)
            h.trace(nullptr,v.rows,batch,8,v.x,v.w,v.conv+j*slots*conv_words,v.aux,v.saved,v.ab,v.g,v.d,
                    v.state+j*state_words,v.out,j);
        h.commit(8,batch,lengths.data());
    }
    check(h.begin(nullptr,nullptr,0,0,v.state));
    unsigned char marker[sizeof(verification::Transition)];
    check(cudaMemcpy(marker,buffer+count,sizeof(marker),cudaMemcpyDeviceToHost));
    for(auto x:marker) if(x!=0x57) std::exit(8);
}

int main() {
    mapping();
    tap_storage();
    Verification v;
    for(int slots:{1,2,3,4,8,16,32,64}) for(int len=1;len<=8;len++) v.verify(slots,len);
    for(int n=1;n<=8;n++) v.verify<30>(2,8,n);
    v.verify<30>(2,7);
    short_history<30>(v,1,8);
    short_history(v,2,16);
    short_history(v,11,71);
    short_history(v,33,200);
    short_history(v,23,512);
    check_history(v);
    check(cudaDeviceReset());
    std::puts("PASS draft taps, verification histories, traces and partial commit across 73 shapes, replay, fork, release and reuse");
    return 0;
}
